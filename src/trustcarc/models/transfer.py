"""Small-data regressors for cross-laboratory transfer in log1p yield space."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from catboost import CatBoostRegressor

from .baselines import FAMILIES


def classical(name, params, seed, x, y, test):
    """One response per estimator. No target imputation or test-time fitting."""
    columns = []
    for col in y.T:
        mask = np.isfinite(col)
        if not mask.any():
            raise ValueError("No training labels for a requested outcome")
        if name == "Ridge":
            model = Ridge(**params)
        elif name == "GaussianProcess":
            model = GaussianProcessRegressor(kernel=Matern(params["length_scale"], nu=1.5),
                normalize_y=True, optimizer=None, alpha=params["alpha"])
        elif name == "CatBoost":
            model = CatBoostRegressor(**params, verbose=False, thread_count=1, random_seed=seed,
                                      allow_writing_files=False, allow_const_label=True)
        else:
            jobs = {} if name == "GradientBoosting" else {"n_jobs":1}
            model = FAMILIES[name](**params, **jobs, random_state=seed)
        columns.append(model.fit(x[mask], col[mask]).predict(test))
    return np.maximum(0., np.column_stack(columns))


def same_group(values):
    codes = np.unique(np.asarray(values),return_inverse=True)[1]
    return torch.as_tensor(codes[:,None] == codes[None,:],dtype=torch.float32)


def covariance_blocks(frame):
    # Random intercepts for labs, protocols within lab/study and repeated products.
    lab = frame.lab.astype(str)
    study = lab + "|" + frame.source_id.astype(str)
    return torch.stack([same_group(lab), same_group(study+"|"+frame.protocol),
                        same_group(study+"|"+frame.device_id.astype(str))])


def marginal_loss(mu, noise, y, blocks=None, variance=None):
    """Observed-data Gaussian NLL, averaged per observed task.

    For each task, integrate out mean-zero random intercepts. The diagonal
    noise is heteroscedastic. A missing label deletes its row AND column.
    A new lab has prior-mean intercept zero and retains the prior variance.
    """
    losses=[]
    for j in range(y.shape[1]):
        keep = torch.isfinite(y[:,j])
        if not keep.any():
            continue
        residual = y[keep,j] - mu[keep,j]
        diag = noise[keep,j]
        if blocks is None:
            losses.append((residual.square()/diag + diag.log()).mean())
        else:
            kernel = (variance[j,:,None,None]*blocks).sum(0)
            cov = kernel[keep][:,keep] + torch.diag(diag)
            L = torch.linalg.cholesky(cov)
            z = torch.linalg.solve_triangular(L,residual[:,None],upper=False)
            losses.append((z.square().sum()+2*L.diagonal().log().sum())/len(z))
    if not losses:
        raise ValueError("No observed targets")
    return .5*torch.stack(losses).mean()


class TransferNet(nn.Module):
    """Multi-task MLP or token-based Transformer, with optional random effects."""
    def __init__(self, inputs, outputs, width, hierarchical=False, transformer=False):
        super().__init__()
        self.transformer = transformer
        if transformer:
            # Feature tokenizer and CLS readout following Gorishniy et al., NeurIPS 2021.
            self.slope = nn.Parameter(torch.randn(inputs,width)*.1)
            self.offset = nn.Parameter(torch.randn(inputs,width)*.1)
            self.cls = nn.Parameter(torch.randn(1,1,width)*.1)
            layer = nn.TransformerEncoderLayer(width,4,2*width,dropout=.1,
                batch_first=True,activation="gelu",norm_first=True)
            self.encoder = nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        else:
            self.encoder = nn.Sequential(nn.Linear(inputs,width), nn.LayerNorm(width), nn.GELU(),
                nn.Dropout(.1),nn.Linear(width,width),nn.GELU())
        self.head = nn.Linear(width, 2*outputs)
        self.raw_variance = nn.Parameter(torch.full((outputs,3),-2.)) if hierarchical else None

    def forward(self,x):
        if self.transformer:
            tokens=x[:,:,None]*self.slope+self.offset
            h=self.encoder(torch.cat([self.cls.expand(len(x),-1,-1),tokens],dim=1))[:,0]
        else:
            h=self.encoder(x)
        mean, raw=self.head(h).chunk(2,dim=1)
        return F.softplus(mean), F.softplus(raw)+1e-3

    def effects(self):
        return F.softplus(self.raw_variance) if self.raw_variance is not None else None


def neural(name, params, seed, train, x, y, test, power_pair):
    """Fit on train only. Epoch budget is selected by grouped inner CV."""
    torch.manual_seed(seed)
    hierarchical=name.startswith("Hierarchical")
    blocks=covariance_blocks(train) if hierarchical else None
    scale=np.maximum(np.sqrt(np.nanmean(y**2,axis=0)),1.e-4)
    if not np.isfinite(scale).all():
        raise ValueError("Training split lacks an outcome")
    X,Y,T=[torch.as_tensor(v,dtype=torch.float32) for v in (x,y/scale,test)]
    net=TransferNet(x.shape[1],y.shape[1],params["width"],hierarchical,name=="FTTransformer")
    opt=torch.optim.AdamW(net.parameters(),lr=params["lr"],weight_decay=.01)
    penalty=name=="HierarchicalPower" and power_pair is not None
    for _ in range(params["epochs"]):
        net.train()
        mu,noise=net(X)
        loss=marginal_loss(mu,noise,Y,blocks,net.effects())
        if penalty:
            # A soft, local shape prior only. Power trends depend on operating regime.
            # Son et al. doi:10.3390/ijerph17165650, table S4.
            net.eval()
            lo,hi=power_pair
            loss=loss+params["penalty"]*F.relu(net(lo)[0]-net(hi)[0]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
    net.eval()
    with torch.no_grad():
        pred,var=net(T)
        effects=net.effects()
        if effects is not None:
            var=var+effects.sum(1)
        return pred.numpy()*scale, var.numpy()*scale**2, (
            effects.numpy()*scale[:,None]**2 if effects is not None else None)

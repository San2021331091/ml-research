import math
import torch

def masked_nll(mu,lv,y,limit,censor,weights=None):
    obs=torch.isfinite(y)
    valid=obs|censor
    # Replace missing operands before arithmetic so autograd never sees NaN branches.
    residual=torch.where(obs,y,mu.detach())-mu
    exact=.5*(math.log(2*math.pi)+lv+residual.square()*(-lv).exp())
    z=(torch.where(censor,limit,mu.detach())-mu)*(-.5*lv).exp()
    left=-torch.special.log_ndtr(z)
    per=torch.where(obs,exact,torch.where(censor,left,torch.zeros_like(mu))).sum(0)/valid.sum(0).clamp_min(1)
    if weights is not None:
        per=per*(-weights).exp()+weights
    return (per*valid.any(0)).sum()/valid.any(0).sum().clamp_min(1)

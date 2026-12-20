from copy import deepcopy
import numpy as np
import torch
from ..data.loading import target_arrays
from ..models.mtl import Trust
from ..physics.constraints import prior_inputs,terms
from ..uncertainty.heteroscedastic import masked_nll
from .losses import objective

def tensor_x(prep,f):
    return tuple(torch.from_numpy(a) for a in prep.transform(f))

def tensor_y(f,policy,ids):
    y,lim,cen=target_arrays(f,policy)
    return tuple(torch.as_tensor(a[:,ids],dtype=d) for a,d in zip((y,lim,cen),(torch.float32,torch.float32,torch.bool)))

def fit(prep,train,tune,task_ids,cfg,policy,seed):
    x,c=tensor_x(prep,train)
    v,vc=tensor_x(prep,tune)
    y=tensor_y(train,policy,task_ids)
    z=tensor_y(tune,policy,task_ids)
    scales=[]
    for i in range(len(task_ids)):
        obs=y[0][:,i]
        vals=obs[obs>0]
        scales.append(vals.median().item() if len(vals) else 1.)
    priors=prior_inputs(train,prep,cfg["monotone_steps"])
    active=any(cfg["lambda_"+k] for k in ["nonnegative","mass","monotone"])
    best=None
    score=float("inf")
    tuned=bool(torch.isfinite(z[0]).any() or z[2].any())
    for lr in (cfg["learning_rates"] if tuned else cfg["learning_rates"][:1]):
        torch.manual_seed(seed)
        net=Trust(x.shape[1],prep.sizes,scales,cfg)
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=cfg["weight_decay"])
        stale=0
        local=float("inf")
        for epoch in range(cfg["epochs"]):
            net.train()
            prior=terms(net,x,c,priors,task_ids,cfg) if active else {}
            inputs=x+cfg["input_noise"]*torch.randn_like(x) if cfg["input_noise"] else x
            loss=objective(net,inputs,c,y,cfg,prior)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5)
            opt.step()
            net.eval()
            with torch.no_grad():
                value=masked_nll(*net(v,vc),*z).item() if tuned else -epoch
            if value<score:
                best,score=deepcopy(net),value
                best.fit_info=dict(lr=lr,epoch=epoch+1,validation_nll=value if tuned else None)
            stale=0 if value<local else stale+1
            local=min(local,value)
            if stale>=cfg["patience"]:
                break
    if best is None:
        raise ValueError("Nonfinite training/validation objective")
    best.supported=np.array([bool(torch.isfinite(y[0][:,i]).any() or y[2][:,i].any()) for i in range(len(task_ids))])
    return best

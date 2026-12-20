import numpy as np
from sklearn.metrics import roc_auc_score

def point(y, pred):
    good=np.isfinite(y)&np.isfinite(pred)
    y,pred=y[good],pred[good]
    if not len(y):
        return dict(n=0,rmse=np.nan,mae=np.nan,r2=np.nan)
    residual=y-pred
    den=((y-y.mean())**2).sum()
    return dict(n=len(y),rmse=np.sqrt(np.mean(residual**2)),mae=np.abs(residual).mean(),
                r2=1-(residual**2).sum()/den if den>0 else np.nan)

def on_scales(y,mu):
    return {"log":point(y,mu),"original":point(np.expm1(y),np.expm1(mu))}

def selective(y,mu,sd,threshold):
    valid=np.isfinite(y+mu+sd)
    error=np.abs(y[valid]-mu[valid])
    sd=sd[valid]
    order=np.argsort(sd,kind="stable")
    curve={f:np.mean(error[order[:max(1,int(np.ceil(f*len(error))))]]) if len(error) else np.nan
           for f in [.25,.5,.75,1.]}
    large=error>threshold
    auc=roc_auc_score(large,sd) if np.isfinite(threshold) and len(np.unique(large))==2 else np.nan
    return curve,auc

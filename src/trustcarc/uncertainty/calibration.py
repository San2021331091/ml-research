import numpy as np
from scipy.stats import norm
from .conformal import radius

LEVELS=np.arange(1,10)/10

def assess(y,mu,sd,cal,method="gaussian"):
    """ECE = mean absolute gap between central nominal and observed coverage at 0.1,...,0.9.
    NLL is Gaussian log-space NLL. Widths are reported on log and original scales.
    """
    good=np.isfinite(y+mu+sd)
    y,mu,sd=y[good],mu[good],np.maximum(sd[good],1e-12)
    cy,cm,cs=cal
    if method=="posthoc":
        residual=(cy-cm)/np.maximum(cs,1e-12)
        residual=residual[np.isfinite(residual)]
        sd=sd*np.maximum(np.sqrt(np.mean(residual**2)),1e-8) if len(residual) else sd*np.nan
    gaps=[]
    for level in LEVELS:
        if method.startswith("conformal"):
            normal=method=="conformal_normalised"
            r=radius(cy,cm,cs if normal else np.ones_like(cs),level)
            half=r*(sd if normal else np.ones_like(sd))
        else:
            half=norm.ppf((1+level)/2)*sd
        lower,upper=mu-half,mu+half
        valid=~np.isnan(lower+0.) & ~np.isnan(upper+0.)
        cov=np.mean((y[valid]>=lower[valid])&(y[valid]<=upper[valid])) if valid.any() else np.nan
        gaps.append(cov)
    with np.errstate(over="ignore",invalid="ignore"):
        width=np.expm1(upper)-np.maximum(0,np.expm1(lower))
        nll=.5*(np.log(2*np.pi*sd**2)+((y-mu)/sd)**2)
    return dict(ece=np.abs(np.array(gaps)-LEVELS).mean(),picp90=gaps[-1],
                width90=width.mean() if len(y) else np.nan,log_width90=(2*half).mean() if len(y) else np.nan,
                nll=nll.mean() if len(y) and not method.startswith("conformal") else np.nan,n=len(y)),gaps

def display(mu,sd,train_y,cfg):
    """Illustrative confidence 100 exp(-sd/scale); bands use per-target training quantiles."""
    thresholds=np.nanquantile(train_y,cfg["risk_quantiles"],axis=0)
    risk=np.where(mu<=thresholds[0],"Low",np.where(mu<=thresholds[1],"Medium","High"))
    risk=np.where(np.isfinite(mu+thresholds[0]),risk,"Unavailable")
    return 100*np.exp(-sd/cfg["confidence_scale_log"]),risk

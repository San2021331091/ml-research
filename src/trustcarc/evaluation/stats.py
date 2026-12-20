import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

def summary(frame,keys,values,seed=0):
    """Average CV folds within seed before resampling paired seed-level estimates."""
    rng=np.random.default_rng(seed)
    means=frame.groupby(keys+["seed"],dropna=False)[values].mean()
    rows=[]
    for key,group in means.reset_index().groupby(keys,dropna=False):
        for col in values:
            a=group[col].dropna().to_numpy()
            if not len(a):
                continue
            ci=np.quantile(rng.choice(a,(2000,len(a))).mean(1),[.025,.975])
            rows.append({**dict(zip(keys,key if isinstance(key,tuple) else [key])), "metric":col,
                         "seeds":len(a),"mean":a.mean(),"std":a.std(ddof=1) if len(a)>1 else np.nan,
                         "lo95":ci[0],"hi95":ci[1]})
    return pd.DataFrame(rows)

def paired(frame, reference="TRUST"):
    rows=[]
    keys=["split","design","target","scale"]
    for key,g in frame.groupby(keys):
        p=g.pivot_table(index="seed",columns="model",values="rmse")
        if reference not in p:
            continue
        for other in p.columns.drop(reference):
            dif=(p[other]-p[reference]).dropna()
            if len(dif)<5:
                continue
            pv=1. if (dif==0).all() else wilcoxon(dif).pvalue
            rows.append({**dict(zip(keys,key)),"against":other,"seeds":len(dif),"mean_other_minus_trust":dif.mean(),"p":pv})
    out=pd.DataFrame(rows)
    if len(out):
        order=out.p.sort_values().index
        out.loc[order,"p_holm"]=np.minimum(1,np.maximum.accumulate(out.loc[order,"p"].to_numpy()*np.arange(len(order),0,-1)))
    return out

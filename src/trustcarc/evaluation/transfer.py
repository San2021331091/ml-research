"""Nested cross-lab validation. Each method uses the same split and input features."""
from pathlib import Path
import json
import os
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from ..data.loading import config, load_real, target_arrays
from ..data.preprocessing import Preprocessor
from ..data.schema import TARGETS
from ..data.splits import groups
from ..models.transfer import neural, classical
from ..physics.features import Physics
from ..uncertainty.calibration import assess
from .metrics import on_scales

NEURAL = {"FTTransformer","Multitask","Hierarchical","HierarchicalPower"}


def read_cohort(cfg, role):
    dc=config("configs/data.yaml")
    f=load_real(dict(dc,input=cfg[role]))
    if f.protocol.isna().any():
        raise ValueError("Missing protocol")
    if cfg["targets"] != TARGETS[2:]:
        raise ValueError("Power experiment is defined only for the three carbonyls")
    return f


def outcomes(frame):
    return target_arrays(frame, config("configs/data.yaml")["censor_policy"])[0][:,2:]


def prepare(train):
    return Preprocessor(Physics(config("configs/data.yaml")["physics"]),
        extra_numeric=("flavour_mg_ml","label_nicotine_pct"),
        extra_categories=("block_stage",)).fit(train)


def design(prep,frame):
    # Cap extreme standardized extrapolations from training scales for all models.
    return np.clip(prep.tree(frame),-5,5).astype("float32")


def power_pair(prep,frame,step,max_power):
    if "power_w" not in prep.numeric:
        return None
    p=Physics.power(frame)
    ok=p.notna() & (p+step<=max_power) & (p>=0) & frame.device_type.ne("HTP")
    if not ok.any():
        return None
    low=frame.loc[ok]
    high=low.assign(power_w=p.loc[ok]+step)
    a,b=design(prep,low),design(prep,high)
    changed=(a!=b).any(1)
    if not changed.any():
        return None
    return torch.from_numpy(a[changed]),torch.from_numpy(b[changed])


def matrices(train,test,cfg,diagnostic=False):
    prep=prepare(train)
    x,y=design(prep,train),outcomes(train)
    query=design(prep,test)
    top=Physics.power(train).max()
    pair=power_pair(prep,train,cfg["step_w"],top)
    check=power_pair(prep,test,cfg["step_w"],top) if diagnostic else None
    if check is not None:
        query=np.concatenate([query,*[a.numpy() for a in check]])
    return train,x,y,query,pair


def predict(name,params,seed,mats):
    train,x,y,test,pair=mats
    if name in NEURAL:
        return neural(name,params,seed,train,x,y,test,pair)
    return classical(name,params,seed,x,y,test),None,None


def splits(frame,seed,k):
    g=groups(frame,"group_source")
    if len(set(g))<k:
        raise ValueError("Insufficient independent labs for inner folds")
    for a,b in GroupKFold(n_splits=k,shuffle=True,random_state=seed).split(frame,groups=g):
        yield frame.iloc[a],frame.iloc[b]


def check_separation(train,test):
    for column in ["lab","source_id","measurement_id"]:
        if set(train[column]) & set(test[column]):
            raise ValueError("Data overlap in "+column)


def validation_data(train,cfg,seed):
    batches=[]
    for a,b in splits(train,seed,cfg["inner_folds"]):
        check_separation(a,b)
        batches.append((matrices(a,b,cfg),outcomes(b),b.lab.to_numpy()))
    return batches


def select(name,candidates,batches,seed):
    scores=[]
    for params in candidates:
        losses=[]
        for m,y,labs in batches:
            pred,_,_=predict(name,params,seed,m)
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite validation output for "+name)
            for lab in np.unique(labs):
                err=(pred-y)[labs==lab]
                # Every lab has measured formaldehyde and acetaldehyde.
                losses.append(np.nanmean(np.sqrt(np.nanmean(err[:,:2]**2,axis=0))))
        scores.append(float(np.mean(losses)))
    return int(np.argmin(scores)),scores


def fold(frame,test,cfg,seed,folder,*,locked=None):
    """Tune only on frame. With locked settings the test fold cannot trigger tuning."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    check_separation(frame,test)
    batches=validation_data(frame,cfg,seed) if locked is None else []
    mat=matrices(frame,test,cfg,diagnostic=True)
    n=len(test)
    y=outcomes(test)
    score_rows,pred_rows,effects,diagnostics,params_log=[],[],[],[],{}
    support=dict(train_n=len(frame),train_inputs=len(np.unique(mat[1],axis=0)),
                 test_n=n,test_inputs=len(np.unique(mat[3][:n],axis=0)),
                 train_labs=sorted(frame.lab.unique()),test_labs=sorted(test.lab.unique()),
                 train_sources=sorted(frame.source_id.unique()),test_sources=sorted(test.source_id.unique()))
    for name,candidates in cfg["candidates"].items():
        start=perf_counter()
        if locked is None:
            best,losses=select(name,candidates,batches,seed)
            params_log[name]=dict(best=best,inner_log_rmse=losses,params=candidates[best])
        else:
            params_log[name]=locked[name]
        params=params_log[name]["params"]
        for s in range(seed,seed+cfg["seed_count"]):
            mu,var,eff=predict(name,params,s,mat)
            if not np.isfinite(mu).all():
                raise ValueError("Invalid prediction")
            original=np.expm1(mu[:n])
            if not np.isfinite(original).all():
                raise ValueError("Back-transformation overflow")
            for j,t in enumerate(cfg["targets"]):
                if eff is not None:
                    effects.append(dict(model=name,seed=s,target=t,lab_var=eff[j,0],
                        protocol_var=eff[j,1],device_var=eff[j,2]))
                if len(mu)>n:
                    low,high=np.split(mu[n:,j],2)
                    diagnostics.append(dict(model=name,seed=s,target=t,
                        eligible=len(low),decreases=int((high<low-1e-7).sum()),
                        flat=int((abs(high-low)<=1e-7).sum())))
                for lab in test.lab.unique():
                    ids=test.lab.eq(lab).to_numpy()
                    a,b=y[ids,j],mu[:n,j][ids]
                    for scale,metrics in on_scales(a,b).items():
                        score_rows.append(dict(model=name,seed=s,lab=lab,target=t,scale=scale,**metrics))
                pred_rows.append(pd.DataFrame(dict(model=name,seed=s,measurement_id=test.measurement_id.values,
                    source_id=test.source_id.values,lab=test.lab.values,target=t,
                    log_y=y[:,j],log_pred=mu[:n,j],log_var=var[:n,j] if var is not None else np.nan)))
        print(folder.name,name,round(perf_counter()-start,1),"seconds",flush=True)
    for fname,rows in [("metrics",score_rows),("variance",effects),("power",diagnostics)]:
        if rows:
            pd.DataFrame(rows).to_csv(folder/(fname+".csv"),index=False)
    pd.concat(pred_rows).to_csv(folder/"predictions.csv",index=False)
    (folder/"audit.json").write_text(json.dumps(dict(support=support,settings=params_log),indent=2),encoding="utf8")


@threadpool_limits.wrap(limits=1)
def run_fold(index,cfg,seed,dest):
    f=read_cohort(cfg,"development")
    group=groups(f,"group_source")
    val=group==sorted(set(group))[index]
    fold(f.loc[~val],f.loc[val],cfg,seed,Path(dest)/f"fold_{index:02d}")
    return index

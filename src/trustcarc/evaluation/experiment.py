"""One independently reproducible split/run. Only the final predictors score the outer test."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import hashlib
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
from ..data.loading import config,load_real,target_arrays
from ..data.schema import TARGETS
from ..data.splits import groups,folds,partitions
from ..data.preprocessing import Preprocessor
from ..models.baselines import FAMILIES,fit_heads,predict,tune
from ..physics.features import Physics
from ..physics.constraints import prior_inputs,terms,violation_rates
from ..training.train import fit,tensor_x
from ..uncertainty.mc_dropout import draws
from ..uncertainty.ensemble import decompose
from ..uncertainty.calibration import assess,LEVELS
from .metrics import on_scales,selective
from .ablations import variants

def prep_for(train,dc,use=True):
    return Preprocessor(Physics(dc["physics"]),use).fit(train)

def point_rows(y,p,model):
    rows=[]
    for j,t in enumerate(TARGETS):
        for scale,metrics in on_scales(y[:,j],p[:,j]).items():
            rows.append(dict(model=model,target=t,scale=scale,**metrics))
    for scale in ["original","log"]:
        r=pd.DataFrame([a for a in rows if a["scale"]==scale])
        rows.append(dict(model=model,target="macro",scale=scale,n=r.n.sum(),
                         **r[["rmse","mae","r2"]].mean().to_dict()))
    return rows

def tuning_batches(train,val,dc,bc,kind,seed,pre):
    y=lambda f:target_arrays(f,dc["censor_policy"])[0]
    batches=[(pre.tree(train),y(train),pre.tree(val),y(val))]
    gs=groups(train,kind)
    if gs is not None and len(set(gs))<2:
        return batches
    for a,b in folds(train,kind,seed,bc["inner_folds"]):
        sub,test=train.iloc[a],train.iloc[b]
        inner=prep_for(sub,dc)
        batches.append((inner.tree(sub),y(sub),inner.tree(test),y(test)))
    return batches

def aggregate(models,x,passes,seed):
    pairs=[draws(m,*x,passes,seed+i) for i,m in enumerate(models)]
    out=decompose(*[np.concatenate(a,axis=0) for a in zip(*pairs)])
    for v in out.values():
        v[:,~models[0].supported]=np.nan
    return out

def uncertainty(records,methods,y,z,tune_y,cfg):
    for name,(cal,test,tuning) in methods.items():
        for j,t in enumerate(TARGETS):
            a=(z[:,j],cal["mu"][:,j],cal["total_sd"][:,j])
            m,s=test["mu"][:,j],test["total_sd"][:,j]
            error=np.abs(tune_y[:,j]-tuning["mu"][:,j])
            threshold=np.quantile(error[np.isfinite(error)],cfg["large_error_quantile"]) if np.isfinite(error).any() else np.nan
            mode=name if name in {"conformal","conformal_normalised","posthoc"} else "gaussian"
            metrics,covs=assess(y[:,j],m,s,a,mode)
            curve,auc=selective(y[:,j],m,s,threshold)
            records["uncertainty"].append(dict(method=name,target=t,auroc_large_error=auc,**metrics))
            records["reliability"].extend(dict(method=name,target=t,nominal=l,coverage=c) for l,c in zip(LEVELS,covs))
            records["selective"].extend(dict(method=name,target=t,retained=f,mae_log=v) for f,v in curve.items())

def execute(f,s,kind,design,seed,cfg,dc,bc,mode,dest):
    train,val,cal,test=[f.iloc[idx] for idx in asdict(s).values()]
    policy=dc["censor_policy"]
    labels=lambda part:target_arrays(part,policy)[0]
    y,z,tune_y=map(labels,[test,cal,val])
    records={k:[] for k in ["point","violations","uncertainty","reliability","selective","ood","runtime"]}
    checkpoint={"indices":asdict(s),"models":{}}
    p=prep_for(train,dc)
    if mode in {"baselines","ablations"}:
        batches=tuning_batches(train,val,dc,bc,kind,seed,p)
        for family in FAMILIES:
            start=perf_counter()
            params,history=tune(family,batches,bc,seed)
            models=fit_heads(family,params,seed,p.tree(train),labels(train))
            records["point"]+=point_rows(y,predict(models,p.tree(test)),family)
            checkpoint["models"][family]=(p,models,history)
            records["runtime"].append(dict(model=family,seconds=perf_counter()-start))
    if mode in {"trust","ablations"}:
        matrix=variants(cfg) if mode=="ablations" and design=="fixed" else {"TRUST":{}}
        for name,overrides in matrix.items():
            start=perf_counter()
            settings=cfg|overrides
            sub=train
            if "fraction" in settings:
                # One permutation per split makes all learning-curve subsets nested.
                order=np.random.default_rng(seed).permutation(len(train))
                sub=train.iloc[order[:max(1,round(len(train)*settings["fraction"]))]]
            pre=prep_for(sub,dc,settings["features"])
            tasks=[[j] for j in range(5)] if name=="single_task" else [list(range(5))]
            first=[fit(pre,sub,val,ids,settings,policy,seed) for ids in tasks]
            views=[tensor_x(pre,part) for part in (cal,test,val)]
            full_fixed=name=="TRUST" and design=="fixed"
            preds=[aggregate([m],views[1],1,seed)["mu"] for m in first]
            records["point"]+=point_rows(y,np.column_stack(preds),name)
            if name!="single_task":
                with torch.no_grad():
                    for subset,part,x in [("validation",val,views[2]),("test",test,views[1])]:
                        priors=prior_inputs(part,pre,settings["monotone_steps"])
                        rates=violation_rates(terms(first[0],*x,priors,tasks[0],settings))
                        records["violations"].extend(dict(model=name,partition=subset,prior=k,rate=v[0],n=v[1]) for k,v in rates.items())
            members=first
            if full_fixed:
                members=first+[fit(pre,sub,val,tasks[0],settings,policy,seed+1009*i) for i in range(1,cfg["ensemble_members"])]
                methods={}
                for method,ensemble,passes in [("aleatoric",first,1),("dropout",first,cfg["mc_passes"]),
                    ("ensemble",members,1),("both",members,cfg["mc_passes"])]:
                    methods[method]=[aggregate(ensemble,v,passes,seed+137*i) for i,v in enumerate(views)]
                for m in ["conformal","conformal_normalised"]+(["posthoc"] if cfg["posthoc"] else []):
                    methods[m]=methods["both"]
                uncertainty(records,methods,y,z,tune_y,cfg)
                if kind=="group_device":
                    # Compare a completely held device with held rows from devices represented in fit.
                    rng=np.random.default_rng(seed)
                    keep=[]; ref=[]
                    for _,dev in train.groupby("device_id"):
                        ids=rng.permutation(dev.index)
                        cnt=max(1,len(ids)//5) if len(ids)>1 else 0
                        ref.extend(ids[:cnt]);keep.extend(ids[cnt:])
                    if ref:
                        ip=prep_for(f.loc[keep],dc)
                        ens=[fit(ip,f.loc[keep],val,tasks[0],cfg,policy,seed+1009*i) for i in range(cfg["ensemble_members"])]
                        for label,part in [("seen_device",f.loc[ref]),("held_device",test)]:
                            epi=aggregate(ens,tensor_x(ip,part),1,seed)["epistemic_sd"]
                            for j,t in enumerate(TARGETS):
                                records["ood"].append(dict(population=label,target=t,n=len(part),mean_epistemic_sd=pd.Series(epi[:,j]).mean()))
            checkpoint["models"][name]=(pre,members,settings)
            records["runtime"].append(dict(model=name,seconds=perf_counter()-start))
    for rows in records.values():
        for row in rows:
            row.update(seed=seed,split=kind,design="cv" if design!="fixed" else design,fold=design)
    joblib.dump(checkpoint,dest/"checkpoint.joblib",compress=2)
    return records

def run_job(mode,cfgfile,seed,kind,design,fold,root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=config(cfgfile)
    dc=config(cfg["data_config"])
    bc=config(cfg.get("baseline_config",cfgfile))
    f=load_real(dc)
    run_id=f"{mode}_{kind}_{design}{fold}_s{seed}"
    dest=Path(root)/"logs"/run_id
    dest.mkdir(parents=True,exist_ok=True)
    meta={"config":cfg,"data":dc,"baseline":bc,"seed":seed,"mode":mode,
          "sha256":hashlib.sha256(Path(dc["input"]).read_bytes()).hexdigest()}
    snapshot=dest/"config.json"
    done=dest/"records.joblib"
    if done.exists() and snapshot.exists() and json.loads(snapshot.read_text())==meta:
        return run_id
    snapshot.write_text(json.dumps(meta,indent=2),encoding="utf8")
    parts=list(partitions(f,kind,seed,dc["cv_folds"] if design=="cv" else 0))
    record=execute(f,parts[fold],kind,design+str(fold) if design=="cv" else "fixed",seed,cfg,dc,bc,mode,dest)
    tmp=dest/"pending.joblib"
    joblib.dump(record,tmp)
    tmp.replace(done)
    return run_id

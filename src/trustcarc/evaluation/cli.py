import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from ..data.loading import config,load_real
from ..data.schema import TARGETS
from .experiment import run_job
from .stats import summary,paired

def save_table(df,path,n):
    if df.empty:
        return
    df=df.copy()
    df["dataset_note"]=f"{n} usable real records; small sample (<150)" if n<150 else f"{n} usable real records"
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path.with_suffix(".csv"),index=False)
    path.with_suffix(".tex").write_text(df.to_latex(index=False,escape=True,float_format="%.5g"),encoding="utf8")

def report(ids,root,mode,dc,seed):
    records=[joblib.load(root/"logs"/i/"records.joblib") for i in ids]
    f=load_real(dc)
    tables=root/"tables"
    prefix="" if mode=="ablations" else mode+"_"
    for key in records[0]:
        df=pd.DataFrame([r for rec in records for r in rec[key]])
        save_table(df,tables/(prefix+key),len(f))
        if key=="point":
            keys=["split","design","target","scale","model"]
            save_table(summary(df,keys,["rmse","mae","r2"],seed),tables/(prefix+"estimates"),len(f))
            save_table(paired(df),tables/(prefix+"paired_tests"),len(f))
        if key=="uncertainty" and not df.empty:
            save_table(summary(df,["split","design","method","target"],["ece","picp90","auroc_large_error","nll"],seed),
                       tables/(prefix+"calibration_estimates"),len(f))
    allrows=pd.read_csv(dc["input"])
    counts=pd.DataFrame([dict(source_id=source,target=t,raw_rows=len(g),quantified=g[t].count(),
                      censored=g[t+"_censored"].sum()) for source,g in allrows.groupby("source_id") for t in TARGETS])
    save_table(counts,tables/"data_counts",len(f))
    (root/"logs"/(mode+"_manifest.json")).write_text(json.dumps(ids,indent=2),encoding="utf8")

def main(mode):
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/"+("baseline" if mode=="baselines" else "trust")+".yaml")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--jobs",type=int,default=1)
    args=p.parse_args()
    seeds=args.seeds or (list(range(args.seed,args.seed+5)) if mode=="ablations" else [args.seed])
    if mode=="ablations" and len(set(seeds))<5:
        p.error("Five distinct seeds required for the ablation report")
    dc=config(config(args.config)["data_config"])
    load_real(dc)
    root=Path("results")
    jobs=[(mode,args.config,s,k,d,i,root) for s in seeds for k in dc["splits"]
          for d,n in ([("fixed",1)] if k=="random" else [("fixed",1),("cv",dc["cv_folds"])]) for i in range(n)]
    ids=[]
    if args.jobs==1:
        for job in jobs:
            ids.append(run_job(*job))
            print(ids[-1],flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for future in as_completed([pool.submit(run_job,*job) for job in jobs]):
                ids.append(future.result())
                print(ids[-1],flush=True)
    report(sorted(ids),root,mode,dc,args.seed)

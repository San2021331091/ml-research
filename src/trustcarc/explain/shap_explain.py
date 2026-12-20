"""Training-background SHAP of log yield and ensemble predictive SD."""
import itertools
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr
from ..data.schema import CATEGORICAL,TARGETS
from ..models.baselines import FAMILIES
from ..evaluation.cli import save_table
from ..evaluation.experiment import aggregate
from .tree_shap import python_tree

def neural_matrix(pre,f):
    return np.column_stack(pre.transform(f))

def neural_function(members,numeric,columns):
    def predict(x):
        n=torch.as_tensor(x[:,:numeric],dtype=torch.float32)
        c=torch.as_tensor(x[:,numeric:],dtype=torch.long)
        d=aggregate(members,(n,c),1,0)
        return np.column_stack([d["mu"][:,columns],d["total_sd"][:,columns]])
    return predict

def kernel(pre,members,bg,x,cfg,seed):
    idx=np.flatnonzero(members[0].supported)
    if not len(idx):
        return []
    fun=neural_function(members,len(pre.names),idx)
    expl=shap.KernelExplainer(fun,bg)
    state=np.random.get_state()
    try:
        np.random.seed(seed)
        values=np.asarray(expl.shap_values(x,nsamples=cfg["shap_samples"],silent=True,l1_reg="num_features(8)"))
    finally:
        np.random.set_state(state)
    labels=[(kind,TARGETS[i]) for kind in ["mean","total_sd"] for i in idx]
    return [(kind,t,values[:,:,j],float(expl.expected_value[j])) for j,(kind,t) in enumerate(labels)]

def rank(a,b):
    return spearmanr(a,b).statistic if len(a)>1 and np.unique(a).size>1 and np.unique(b).size>1 else np.nan

def explain_runs(root,f,cfg,seed):
    torch.set_num_threads(1)
    try:
        from shap import _cext
        compiled=True
    except ImportError:
        compiled=False
    root=Path(root)
    ids=json.loads((root/"logs/ablations_manifest.json").read_text())
    importance=[];samples=[]
    for run in ids:
        if "_fixed" not in run:
            continue
        obj=joblib.load(root/"logs"/run/"checkpoint.joblib")
        train=f.iloc[obj["indices"]["train"]]
        test=f.iloc[obj["indices"]["test"]]
        rs=int(run.rsplit("_s",1)[1])
        split=run.split("ablations_")[1].split("_fixed")[0]
        bg=train.sample(min(len(train),cfg["shap_background"]),random_state=rs)
        examples=test.sample(min(len(test),cfg["shap_rows"]),random_state=rs)
        for model in ["TRUST",*FAMILIES]:
            pre,heads,_=obj["models"][model]
            if model=="TRUST":
                x=neural_matrix(pre,examples)
                names=pre.names+CATEGORICAL
                results=kernel(pre,heads,neural_matrix(pre,bg),x,cfg,rs)
            else:
                x=pre.tree(examples)
                names=pre.tree_names
                results=[]
                for j,head in enumerate(heads):
                    if head is not None:
                        if compiled:
                            e=shap.TreeExplainer(head,data=pre.tree(bg))
                            val=e.shap_values(x,check_additivity=True)
                            base=float(np.asarray(e.expected_value).item())
                        else:
                            val,base=python_tree(head,pre.tree(bg),x)
                        results.append(("mean",TARGETS[j],np.asarray(val),base))
            for output,target,sh,base in results:
                for i,name in enumerate(names):
                    meta=dict(seed=rs,split=split,model=model,target=target,output=output,feature=name)
                    importance.append(dict(**meta,importance=np.abs(sh[:,i]).mean(),direction=rank(x[:,i],sh[:,i])))
                    if rs==seed and split=="group_device":
                        for row,(v,s) in enumerate(zip(x[:,i],sh[:,i])):
                            samples.append(dict(**meta,measurement=examples.measurement_id.iloc[row],value=v,attribution=s,base=base))
    imp=pd.DataFrame(importance)
    save_table(imp,root/"tables/shap_importance",len(f))
    save_table(pd.DataFrame(samples),root/"tables/shap_examples",len(f))
    comparisons=[]
    for key,frame in imp.groupby(["model","target","output"]):
        series={(s,k):g.set_index("feature").importance for (s,k),g in frame.groupby(["seed","split"])}
        for (a,va),(b,vb) in itertools.combinations(series.items(),2):
            if a[0]!=b[0] and a[1]!=b[1]:
                continue
            vals=pd.concat([va,vb],axis=1,join="inner")
            comparisons.append(dict(model=key[0],target=key[1],output=key[2],
                seed_a=a[0],seed_b=b[0],split_a=a[1],split_b=b[1],features=len(vals),
                axis="split" if a[0]==b[0] else "seed",spearman=rank(vals.iloc[:,0],vals.iloc[:,1])))
    save_table(pd.DataFrame(comparisons),root/"tables/shap_stability",len(f))
    prior=imp[imp.feature.isin(["power_w","temp_est_c"]) & imp.target.isin(TARGETS[2:]) & imp.output.eq("mean")].copy()
    prior["association"]=np.select([prior.direction<0,prior.direction>0],["opposes prior","agrees in sign"],default="undetermined")
    save_table(prior,root/"tables/shap_plausibility",len(f))
    return pd.DataFrame(samples)

"""Lab-level inference, uncertainty, and data support for the transfer benchmark."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trustcarc.evaluation.transfer import read_cohort, prepare, design, outcomes, check_separation
from trustcarc.uncertainty.calibration import assess

PRIMARY=["formaldehyde","acetaldehyde"]


def comparisons(scores,seed):
    # CV training sets overlap. Treat the paired sign-flip and percentile
    # bootstrap as descriptive sensitivity checks across held-out lab groups.
    table=scores.groupby(["lab","model"]).rmse.mean().unstack()
    rng=np.random.default_rng(seed)
    indices=rng.integers(len(table),size=(10000,len(table)))
    signs=np.array(list(itertools.product((-1,1),repeat=len(table))))
    rows=[]
    for name in table.columns.drop("Hierarchical"):
        x=(table[name]-table.Hierarchical).to_numpy()
        if not np.isfinite(x).all():
            raise ValueError("Unpaired lab scores")
        lo,hi=np.quantile(x[indices].mean(1),[.025,.975])
        p=np.mean(np.abs((signs*x).mean(1))>=abs(x.mean())-1.e-12)
        rows.append(dict(model=name,groups=len(x),other_minus_hierarchical=x.mean(),
                         lo95=lo,hi95=hi,positive_groups=int((x>0).sum()),p=p))
    df=pd.DataFrame(rows).sort_values("p")
    df["p_holm"]=np.minimum(1,np.maximum.accumulate(df.p.to_numpy()*np.arange(len(df),0,-1)))
    return df


def uncertainty(pred):
    rows=[]
    nn=pred[pred.log_var.notna()].copy()
    nn["second"]=nn.log_var+nn.log_pred**2
    keys=["lab","model","target"]
    agg=nn.groupby(keys+["measurement_id"]).agg(y=("log_y","first"),mu=("log_pred","mean"),
        second=("second","mean")).reset_index()
    agg=agg.dropna(subset=["y"])
    for key,g in agg.groupby(keys):
        sd=np.sqrt(np.maximum(g.second-g.mu**2,0))
        scores,_=assess(g.y.to_numpy(),g.mu.to_numpy(),sd.to_numpy(),(np.array([]),)*3)
        rows.append(dict(zip(keys,key),**scores))
    return pd.DataFrame(rows)


def data_audit(d,cfg,train):
    prep=prepare(train)
    x=design(prep,d)
    codes=np.unique(x,axis=0,return_inverse=True)[1]
    full=prep.physics.transform(d)
    counts=[]
    for sid,g in d.groupby("source_id"):
        z=full.loc[g.index]
        row=dict(source_id=sid,lab=g.lab.iloc[0],rows=len(g),devices=g.device_id.nunique(),
            unique_inputs=len(set(codes[g.index])),power_reported=g.power_w.count(),
            power_available=z.power_w.count(),resistance=g.coil_resistance_ohm.count(),
            nicotine_mg_ml=g.nicotine_mg_ml.count(),
            measured_coil_temp=z.coil_temp_c.count(),pg_vg=z[["pg_fraction","vg_fraction"]].notna().all(axis=1).sum(),
            puff_conditions=z[["puff_volume_ml","puff_duration_s","puff_interval_s"]].notna().all(axis=1).sum())
        counts.append(dict(row,**g[["nnk","nnn",*cfg["targets"]]].count().to_dict()))
    # Diagnostic only. Never fit new categories on the reserved labs.
    y=pd.DataFrame(np.expm1(outcomes(d)),columns=cfg["targets"])
    within=y-y.groupby(codes).transform("mean")
    diag=pd.DataFrame({"target":cfg["targets"],"observed":y.count().values,
        "unique_vectors":len(set(codes)),"within_vector_rmse":np.sqrt((within**2).mean()).values})
    return pd.DataFrame(counts),diag


def physical(d,targets):
    # Adjacent reported settings, holding liquid and apparatus fixed.
    # Avoid pooling temperature proxies or comparing unmatched products.
    rows=[]
    g=d[d.source_id.isin(["son5650","fazeli2026"])]
    for key,b in g.groupby(["source_id","device_id","flavour_id","pg_fraction","vg_fraction"]):
        b=b.sort_values("power_w")
        for t in targets:
            for a,h in zip(b.iloc[:-1].itertuples(),b.iloc[1:].itertuples()):
                if np.isfinite(getattr(a,t)) and np.isfinite(getattr(h,t)) and a.power_w<h.power_w:
                    rows.append(dict(source_id=key[0],target=t,low=a.measurement_id,high=h.measurement_id,
                        low_w=a.power_w,high_w=h.power_w,delta_ug_puff=getattr(h,t)-getattr(a,t)))
    return pd.DataFrame(rows)


def sensitivity(pred,frame,train,output):
    # Re-score saved predictions only, with no model selection or refitting.
    data=frame.copy()
    data["condition"]=data.measurement_id
    if "condition_id" in data:
        has_condition=data.condition_id.notna()
        data.loc[has_condition,"condition"]=(data.source_id+"/"+data.condition_id)[has_condition]
    mask=data.source_id.eq("davigo2024")
    # Preserve flavor and puff regime, average the three assay rows for each outcome.
    data.loc[mask,"condition"]=data.loc[mask,["flavour_id","puff_volume_ml",
        "puff_interval_s","puff_duration_s"]].astype(str).agg("|".join,axis=1)
    flags=data.set_index("measurement_id")[[t+"_censored" for t in PRIMARY]]
    flags.columns=PRIMARY
    meta=["measurement_id","device_id","condition"]
    p=pred[pred.target.isin(PRIMARY)].dropna(subset=["log_y"]).merge(
        data[meta],on="measurement_id",validate="many_to_one")
    p=p.merge(flags.stack().rename_axis(["measurement_id","target"]).rename("censored").reset_index(),
              on=["measurement_id","target"],validate="many_to_one")
    keys=["model","seed","lab","source_id","target"]
    cond=p.groupby(keys+["condition"])[["log_y","log_pred"]].agg(
        lambda s:np.log1p(np.expm1(s).mean())).reset_index()
    scenarios={"all":p,"quantified_only":p[~p.censored],"condition_means":cond}
    if train is not None:
        seen=train.device_id.str.casefold().unique()
        scenarios["new_device_name"]=p[~p.device_id.str.casefold().isin(seen)]
    rows=[]
    for scenario,x in scenarios.items():
        residual=(x.log_pred-x.log_y)**2
        means=residual.groupby([x[c] for c in ["model","seed","lab","target"]]).mean().pow(.5)
        labs=means.groupby(level=["model","seed","lab"]).mean()
        for omitted in [None]+(sorted(x.lab.unique()) if scenario=="all" else []):
            keep=labs[labs.index.get_level_values("lab")!=omitted]
            scores=keep.groupby(level=["model","seed"]).mean()
            summary=scores.groupby(level="model").agg(["mean","std"])
            summary["omitted_lab"]=omitted
            summary["scenario"]=scenario
            summary["groups"]=keep.index.get_level_values("lab").nunique()
            rows.append(summary)
    pd.concat(rows).to_csv(output/"sensitivity.csv")
    full=p.assign(sq=(p.log_pred-p.log_y)**2)
    per_paper=full.groupby(keys).sq.agg(["size","mean"])
    per_paper["rmse"]=np.sqrt(per_paper["mean"])
    per_paper.groupby(level=["model","lab","source_id","target"]).agg(
        observed=("size","first"),rmse=("rmse","mean"),seed_sd=("rmse","std")
        ).to_csv(output/"paper_scores.csv")


def scores(folders,output,seed,frame,train=None):
    def combine(key):
        return pd.concat([pd.read_csv(f/(key+".csv")).assign(fold=f.name)
            for f in folders if (f/(key+".csv")).exists()],ignore_index=True)
    metrics=combine("metrics")
    pred=combine("predictions")
    cols=["measurement_id","target","model","seed"]
    if pred.duplicated(cols).any():
        raise ValueError("Repeated test predictions")
    if set(pred.measurement_id)!=set(frame.measurement_id):
        raise ValueError("Predictions do not cover the evaluation cohort")
    prim=metrics[(metrics.scale=="log") & metrics.target.isin(PRIMARY)]
    if prim.rmse.isna().any() or (prim.groupby(["model","seed","lab"]).size()!=len(PRIMARY)).any():
        raise ValueError("Unsupported primary comparison")
    groups=prim.groupby(["model","seed","lab"]).rmse.mean().reset_index()
    overall=groups.groupby(["model","seed"]).rmse.mean().groupby("model").agg(
        mean="mean",seed_sd="std",seeds="size").sort_values("mean")
    per_lab=groups.groupby(["model","lab"]).rmse.mean().unstack().loc[overall.index]
    overall["groups"]=len(per_lab.columns)
    overall["worst_lab"]=per_lab.max(axis=1)
    overall.to_csv(output/"leaderboard.csv")
    per_lab.to_csv(output/"lab_scores.csv")
    by_target=metrics.groupby(["model","lab","target","scale"]).agg(n=("n","first"),
        rmse=("rmse","mean"),seed_sd=("rmse","std"),mae=("mae","mean"),r2=("r2","mean"))
    by_target.to_csv(output/"by_target.csv")
    intervals=uncertainty(pred)
    intervals.to_csv(output/"intervals.csv",index=False)
    intervals[intervals.target.isin(PRIMARY)].groupby("model")[
        ["picp90","width90","log_width90","ece","nll"]].mean().to_csv(output/"interval_summary.csv")
    comparisons(groups,seed).to_csv(output/"paired_labs.csv",index=False)
    power=combine("power")
    power.to_csv(output/"power_checks.csv",index=False)
    checks=power.groupby("model")[["eligible","decreases","flat"]].sum()
    checks["decline_rate"]=checks.decreases/checks.eligible
    checks["flat_rate"]=checks.flat/checks.eligible
    checks.to_csv(output/"power_summary.csv")
    combine("variance").to_csv(output/"variance_components.csv",index=False)
    sensitivity(pred,frame,train,output)
    print(output,overall.round(5).to_string())
    return per_lab


def plot(per_lab,intervals,output):
    fig,(a,b)=plt.subplots(1,2,figsize=(14,6),gridspec_kw={"width_ratios":[1.3,1]})
    im=a.imshow(per_lab,aspect="auto",cmap="Blues",vmin=0)
    a.set_xticks(range(len(per_lab.columns)),[s.replace(" study","") for s in per_lab.columns],rotation=32,ha="right")
    a.set_yticks(range(len(per_lab)),per_lab.index)
    a.set_title("A    Error on each held-out lab group",loc="left",fontweight="bold",pad=16)
    for i,row in enumerate(per_lab.values):
        for j,n in enumerate(row):
            a.text(j,i,f"{n:.2f}",ha="center",va="center",fontsize=9,
                   color="white" if n>im.norm.vmax*.57 else "#17344b")
    a.set_xlabel("Mean log1p RMSE for formaldehyde and acetaldehyde")
    sub=intervals[intervals.target.isin(PRIMARY)]
    for i,(name,g) in enumerate(sub.groupby("model")):
        s=g.groupby("lab").picp90.mean()
        b.scatter(s, i+np.linspace(-.16,.16,len(s)),s=36,alpha=.82,color="#157e80")
        b.scatter(s.mean(),i,marker="D",s=65,color="#172f4a",zorder=5)
    b.set_yticks(range(sub.model.nunique()),sorted(sub.model.unique()))
    b.axvline(.9,ls="--",color="#bb552b",label="Nominal 90%")
    b.set(xlim=(-.03,1.03),ylim=(-.55,sub.model.nunique()-.25),xlabel="Coverage across lab groups   •   diamond = mean")
    b.legend(frameon=False,loc="upper left")
    b.set_title("B    Coverage of 90% prediction intervals",loc="left",fontweight="bold",pad=16)
    b.spines[["top","right"]].set_visible(False)
    fig.tight_layout(pad=1.8)
    for ext in ("png","pdf"):
        fig.savefig(output/("transfer."+ext),dpi=160,bbox_inches="tight")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--out",type=Path,default=Path("results/transfer"))
    args=p.parse_args()
    root=args.out
    lock=json.loads((root/"frozen.json").read_text())
    cfg=lock["config"]
    if (root/"external/audit.json").exists():
        from check_transfer import check
        check(root,args.seed)
    d=read_cohort(cfg,"development")
    folds=sorted(root.glob("fold_*"))
    counts,diag=data_audit(d,cfg,d)
    counts.to_csv(root/"support.csv",index=False)
    diag.to_csv(root/"input_collisions.csv",index=False)
    physical(d,cfg["targets"]).to_csv(root/"measured_power.csv",index=False)
    per_lab=scores(folds,root,args.seed,d)
    plot(per_lab,pd.read_csv(root/"intervals.csv"),root)
    if (root/"external/audit.json").exists():
        out=root/"external"
        test=read_cohort(cfg,"external")
        check_separation(d,test)
        counts,diag=data_audit(test,cfg,d)
        counts.to_csv(out/"support.csv",index=False)
        diag.to_csv(out/"input_collisions.csv",index=False)
        external=scores([out],out,args.seed,test,d)
        plot(external,pd.read_csv(out/"intervals.csv"),out)


if __name__=="__main__":
    main()

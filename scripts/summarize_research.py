"""Summarize already saved forecasts. No fitting or model choices occur here."""
import argparse
import json
from pathlib import Path
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from check_transfer import check
from trustcarc.data.schema import TARGETS
from trustcarc.data.loading import config, load_real

PRIMARY=["formaldehyde","acetaldehyde"]


def original_case_mix(base,variants):
    keys=["measurement_id","model","seed","target","lab","source_id"]
    audits={}
    combined=None
    for name,root in {"original":base,**variants}.items():
        data=[]
        for fold in sorted(root.glob("fold_*")):
            audit=json.loads((fold/"audit.json").read_text())
            held=tuple(audit["support"]["test_labs"])
            if name=="original":
                audits[held]=audit["settings"]
            elif audit["settings"]!=audits[held]:
                raise ValueError("Hyperparameters changed")
            p=pd.read_csv(fold/"predictions.csv")
            if set(held)!=set(p.lab):
                raise ValueError("Wrong lab")
            data.append(p[p.target.isin(PRIMARY)])
        p=pd.concat(data,ignore_index=True).set_index(keys,verify_integrity=True)
        if name=="original":
            combined=p[["log_y"]].copy()
        if not combined.index.isin(p.index).all():
            raise ValueError("Original records missing")
        p=p.reindex(combined.index)
        if not np.allclose(p.log_y,combined.log_y,equal_nan=True):
            raise ValueError("Outcomes changed")
        combined[name]=(p.log_pred-p.log_y)**2
    # Same target mask, same seeds and same labs across experiments.
    scores=combined.drop(columns="log_y").groupby(level=["lab","model","seed","target"]).mean().pow(.5)
    scores=scores.groupby(level=["lab","model","seed"]).mean()
    summary=scores.groupby(level=["model","seed"]).mean().groupby(level="model").mean()
    for name in variants:
        summary[name+"_minus_original"]=summary[name]-summary.original
    return summary.sort_values("original"),scores.groupby(level=["lab","model"]).mean()


def support(dev,ext):
    rows=[]
    for role,df in [("development",dev),("external",ext)]:
        for source,g in df.groupby("source_id"):
            rows.append(dict(role=role,source_id=source,lab=g.lab.iloc[0],records=len(g),
                pg_vg=g[["pg_fraction","vg_fraction"]].notna().all(axis=1).sum(),
                complete_puff=g[["puff_volume_ml","puff_duration_s","puff_interval_s"]].notna().all(axis=1).sum(),
                reported_power=g.power_w.count(),resistance=g.coil_resistance_ohm.count(),
                **g[TARGETS].count().to_dict()))
    return pd.DataFrame(rows)


def hierarchy(dev):
    # Sharing at multiple levels can be indistinguishable when designs are nested.
    lab=dev.lab.astype(str)
    sid=lab+"/"+dev.source_id
    keys=[lab,sid+"/"+dev.protocol,sid+"/"+dev.device_id]
    names=["lab","protocol","device"]
    i,j=np.triu_indices(len(dev),1)
    indicators=pd.DataFrame({name:(s.to_numpy()[i]==s.to_numpy()[j]).astype(int)
                             for name,s in zip(names,keys)})
    counts=indicators.value_counts().rename("pairs").reset_index()
    return counts,indicators.corr()


def visualize(scores,base,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                        "axes.spines.top":False,"axes.spines.right":False,
                        "axes.spines.left":False,"axes.edgecolor":"#b2c0c7",
                        "text.color":"#162d40","axes.labelcolor":"#162d40",
                        "xtick.color":"#3f5869","ytick.color":"#233846"})
    fig,(a,b)=plt.subplots(1,2,figsize=(12.2,6.3),gridspec_kw={"width_ratios":[1.13,1]})
    left=scores.sort_values("original",ascending=False)
    right=pd.read_csv(base/"external"/"leaderboard.csv").set_index("model").loc[left.index]
    labels={"FTTransformer":"Feature Transformer","Multitask":"Multitask MLP",
            "HierarchicalPower":"Hierarchical + power","GaussianProcess":"Gaussian process",
            "GradientBoosting":"Gradient boosting","RandomForest":"Random forest"}
    y=np.arange(len(left))
    for ax in [a,b]:
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e1e8ec")
        ax.set_yticks(y,[labels.get(s,s) for s in left.index])
        ax.tick_params(axis="y",length=0,pad=8)
        ax.set_ylim(-.65,len(left)-.20)
        ax.set_xlabel("Mean log1p RMSE    (lower is better)",labelpad=12)
    a.hlines(y,left[["original","expanded","expanded_raw"]].min(axis=1),
             left[["original","expanded","expanded_raw"]].max(axis=1),color="#bfcbd3",lw=2)
    for tag,color,style,title in [("original","#385473","o","Original"),
            ("expanded","#008271","D","Assay means"),("expanded_raw","#ce632d","^","All assays")]:
        a.scatter(left[tag],y,s=50,marker=style,color=color,label=title,zorder=4,edgecolors="white",linewidths=.55)
    a.legend(loc="lower left",bbox_to_anchor=(-.04,1.006),frameon=False,ncol=3,fontsize=9,
             columnspacing=.9,handletextpad=.25)
    a.set_title("A    Same 306 development records",loc="left",fontsize=12,fontweight="bold",pad=36)
    b.set_title("B    Reserved studies, original fit",loc="left",fontsize=12,fontweight="bold",pad=36)
    b.errorbar(right["mean"],y,xerr=right.seed_sd,fmt="o",color="#385473",capsize=3,lw=1.4)
    score_edge=(right["mean"]+right.seed_sd).max()
    b.set_xlim(right["mean"].min()-.09,score_edge+.095)
    for i,v in enumerate(right["mean"]):
        b.text(score_edge+.082,i,f"{v:.3f}",ha="right",va="center",fontsize=9,
               bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    b.text(0,1.03,"Mean ± one seed SD across five refits",transform=b.transAxes,color="#3f5869")
    fig.subplots_adjust(left=.162,right=.975,bottom=.18,top=.785,wspace=.56)
    fig.suptitle("Carbonyl prediction across laboratory groups",fontweight="bold",
                 x=.027,y=.975,ha="left",fontsize=16)
    fig.text(.027,.028,"Averages weight labs and the two primary analytes equally. Panel A uses seven groups. Panel B uses six separate groups.",fontsize=9)
    for ext in ["png","pdf"]:
        fig.savefig(out/("comparison."+ext),dpi=150,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--base",type=Path,default=Path("results/transfer"))
    parser.add_argument("--extensions",type=Path,default=Path("results/extension"))
    parser.add_argument("--out",type=Path,default=Path("results/research"))
    args=parser.parse_args()
    check(args.base,args.seed)
    args.out.mkdir(exist_ok=True,parents=True)
    variants={k:args.extensions/k for k in ("expanded","expanded_raw")}
    for root in variants.values():
        lock=json.loads((root/"frozen.json").read_text())
        file=lock["config"]["development"]
        if hashlib.sha256(Path(file).read_bytes()).hexdigest()!=lock["hashes"][file]:
            raise ValueError("Changed extension data")
    scores,per_lab=original_case_mix(args.base,variants)
    scores.to_csv(args.out/"matched_scores.csv")
    per_lab.to_csv(args.out/"matched_by_lab.csv")
    dev,ext=[load_real(dict(config("configs/data.yaml"),input="data/processed/"+f+".csv"))
             for f in ("expanded_raw","external")]
    for c in ["lab","measurement_id","source_id"]:
        if set(dev[c])&set(ext[c]):
            raise ValueError(c+" overlap")
    counts=support(dev,ext)
    counts.to_csv(args.out/"sources.csv",index=False)
    counts.groupby("role").sum(numeric_only=True).to_csv(args.out/"totals.csv")
    levels,cor=hierarchy(dev)
    levels.to_csv(args.out/"shared_effects.csv",index=False)
    cor.to_csv(args.out/"group_correlations.csv")
    visualize(scores,args.base,args.out)
    print(scores.round(4).to_string())


if __name__=="__main__":
    main()

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def save(fig,directory,name):
    fig.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(directory/f"{name}.{ext}",dpi=160,bbox_inches="tight")
    plt.close(fig)

def draw(root,seed):
    root=Path(root)
    dst=root/"figures"
    dst.mkdir(parents=True,exist_ok=True)
    read=lambda k:pd.read_csv(root/"tables"/(k+".csv"))
    p=read("point")
    chosen=p.query("design=='fixed' and split=='group_device' and scale=='original' and target=='macro'")
    fig,ax=plt.subplots(figsize=(8,4))
    g=chosen.groupby("model").rmse.agg(["mean","std"]).sort_values("mean")
    ax.errorbar(g["mean"],range(len(g)),xerr=g["std"],fmt="o",color="#226566")
    ax.set(yticks=range(len(g)),yticklabels=g.index,xlabel="Macro RMSE (µg/puff), seed mean ± SD",title="Held-out devices")
    save(fig,dst,"device_rmse")
    for table,x,y,title in [("reliability","nominal","coverage","Predictive interval coverage"),
                               ("selective","retained","mae_log","Selective prediction")]:
        d=read(table).query("split=='group_device'")
        fig,axes=plt.subplots(1,5,figsize=(16,3.4),sharex=True)
        for (target,t),ax in zip(d.groupby("target"),axes):
            for method,z in t.groupby("method"):
                a=z.groupby(x)[y].mean()
                ax.plot(a.index,a.values,marker=".",label=method)
            if table=="reliability":
                ax.plot([0,1],[0,1],":",color="black")
            ax.set(title=target,xlabel=x,ylabel=y)
        axes[-1].legend(fontsize=7)
        fig.suptitle(title+" on held-out devices")
        save(fig,dst,table)
    e=read("shap_examples")
    rng=np.random.default_rng(seed)
    for (model,target,output),g in e.groupby(["model","target","output"]):
        feats=g.groupby("feature").attribution.apply(lambda s:s.abs().mean()).nlargest(8).sort_values()
        fig,(bar,swarm)=plt.subplots(1,2,figsize=(10,3.5),sharey=True)
        bar.barh(feats.index,feats,color="#257c79")
        for j,name in enumerate(feats.index):
            z=g[g.feature.eq(name)]
            swarm.scatter(z.attribution,j+rng.uniform(-.2,.2,len(z)),c=z.value.rank(pct=True),vmin=0,vmax=1,cmap="coolwarm",s=15)
        bar.set_xlabel("Mean absolute SHAP value")
        swarm.set_xlabel("SHAP contribution (blue to red: low to high feature)")
        fig.suptitle(f"{model} · {target} · {output} on log-yield scale")
        save(fig,dst,f"shap_{model}_{target}_{output}")
    g=e.query("model=='TRUST' and target=='formaldehyde' and output=='mean'")
    for i,(row,local) in enumerate(g.groupby("measurement")):
        if i>=4: break
        local=local.nlargest(8,"attribution",keep="first") if len(local)<=8 else local.loc[local.attribution.abs().nlargest(8).index]
        fig,ax=plt.subplots(figsize=(7,3.5))
        ax.barh(local.feature,local.attribution,color=np.where(local.attribution<0,"#a66435","#237674"))
        ax.set(xlabel="Contribution to predicted log1p yield",title=row)
        save(fig,dst,f"local_formaldehyde_{i+1}")

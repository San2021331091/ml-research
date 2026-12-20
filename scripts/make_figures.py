import argparse
from pathlib import Path
from trustcarc.data.loading import config,load_real
from trustcarc.explain.shap_explain import explain_runs
from trustcarc.viz.plots import draw

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    cfg=config("configs/trust.yaml")
    explain_runs(a.results,load_real(config(cfg["data_config"])),cfg,a.seed)
    draw(a.results,a.seed)

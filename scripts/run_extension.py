"""Post-freeze development sensitivity. No access to the external cohort."""
import os
for lib in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[lib]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json

from run_transfer import signature
from trustcarc.evaluation.transfer import fold, read_cohort


def evaluate(task):
    folder,dev,seed,cfg,prior=task
    lab=prior["support"]["test_labs"]
    mask=dev.lab.isin(lab)
    if len(lab)!=1 or set(dev.loc[~mask,"lab"])!=set(prior["support"]["train_labs"]):
        raise ValueError("Unexpected source group")
    if (folder/"audit.json").exists():
        raise ValueError("Use a fresh destination")
    fold(dev[~mask],dev[mask],cfg,seed,folder,locked=prior["settings"])
    return str(folder)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--base",type=Path,default=Path("results/transfer"))
    p.add_argument("--out",type=Path,default=Path("results/extension"))
    p.add_argument("--raw",action="store_true",help="Retain individual assay rows")
    args=p.parse_args()
    prior=json.loads((args.base/"frozen.json").read_text(encoding="utf8"))
    if prior["seed"]!=args.seed or signature(prior["config"])!=prior["hashes"]:
        raise ValueError("Original development run differs")
    name="expanded_raw" if args.raw else "expanded"
    cfg=dict(prior["config"],development=f"data/processed/{name}.csv")
    cfg.pop("external")
    dev=read_cohort(cfg,"development")
    dest=args.out/name
    if (dest/"frozen.json").exists():
        raise ValueError("Results exist. Choose a new destination.")
    tasks=[]
    for f in sorted(args.base.glob("fold_*")):
        saved=json.loads((f/"audit.json").read_text(encoding="utf8"))
        tasks.append((dest/f.name,dev,args.seed,cfg,saved))
    if sorted(t[-1]["support"]["test_labs"][0] for t in tasks)!=sorted(dev.lab.unique()):
        raise ValueError("Incomplete outer folds")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(evaluate,t) for t in tasks]
        for future in as_completed(futures):
            print("Done",future.result(),flush=True)
    # Report-only manifest. There is deliberately no external evaluation path.
    meta=dict(config=cfg,seed=args.seed,hashes=signature(cfg),
              selection="Fixed original development hyperparameters per held-out lab",
              base=str(args.base),variant=name)
    (dest/"frozen.json").write_text(json.dumps(meta,indent=2),encoding="utf8")


if __name__=="__main__":
    main()

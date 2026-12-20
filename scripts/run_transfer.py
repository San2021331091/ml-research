"""Reproduce development estimates, freeze settings, then evaluate external data once."""
import os
for lib in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[lib]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

from trustcarc.evaluation.transfer import config, groups, read_cohort, run_fold, validation_data, select, fold, torch


def signature(cfg):
    paths=[Path(cfg["development"]), Path("configs/data.yaml"),Path(__file__)]
    paths+=sorted(Path("src/trustcarc").rglob("*.py"))
    return {p.name if p.is_absolute() else p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--config",default="configs/transfer.yaml")
    parser.add_argument("--out",type=Path,default=Path("results/transfer"))
    parser.add_argument("--external",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=config(args.config)
    if cfg["seed_count"]<5:
        parser.error("At least five seeds are needed")
    dev=read_cohort(cfg,"development")
    args.out.mkdir(exist_ok=True,parents=True)
    lock=args.out/"frozen.json"
    metadata=dict(config=cfg,seed=args.seed,hashes=signature(cfg))
    if args.external:
        frozen=json.loads(lock.read_text(encoding="utf8"))
        if any(frozen[k]!=v for k,v in metadata.items()):
            raise ValueError("Frozen development model, data, seed or configuration differs")
        dest=args.out/"external"
        if (dest/"audit.json").exists():
            parser.error("External results already saved. Use a fresh output folder to reproduce.")
        test=read_cohort(cfg,"external")
        fold(dev,test,cfg,args.seed,dest,locked=frozen["settings"])
        return
    if lock.exists():
        parser.error("Use a fresh --out directory to preserve frozen development results")
    k=len(set(groups(dev,"group_source")))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs=[pool.submit(run_fold,i,cfg,args.seed,args.out) for i in range(k)]
        for future in as_completed(runs):
            print("Completed",future.result(),flush=True)
    batches=validation_data(dev,cfg,args.seed)
    settings={}
    for name,candidates in cfg["candidates"].items():
        best,scores=select(name,candidates,batches,args.seed)
        settings[name]=dict(best=best,inner_log_rmse=scores,params=candidates[best])
    lock.write_text(json.dumps(dict(**metadata,settings=settings),indent=2),encoding="utf8")
    print("Development settings frozen. No external measurements were used.")


if __name__=="__main__":
    main()

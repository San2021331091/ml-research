"""Check the second reading, cohort boundaries and the external evaluation lock."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from trustcarc.data.schema import TARGETS


def check_sample(dev, test, seed=0):
    original = set(pd.read_csv("data/raw/measurements.csv").measurement_id)
    ref = pd.read_csv("data/extraction/transfer_qc.csv", dtype=str).set_index("measurement_id")
    records = {}
    for frame in [dev, test]:
        for _, group in frame[~frame.measurement_id.isin(original)].groupby("source_id"):
            sampled = group.sample(n=int(np.ceil(.1*len(group))), random_state=seed)
            records.update(sampled.set_index("measurement_id").to_dict("index"))
    if set(records)!=set(ref.index) or not ref.index.is_unique:
        raise ValueError("The second reading does not match the stratified sample")
    differences = []
    for key,row in records.items():
        for t in TARGETS:
            raw = ref.at[key,t]
            reported = row.get(t+"_reported")
            unit,divisor = ref.at[key,"unit"],float(ref.at[key,"divisor"])
            if key.startswith("son5650/S4") and t=="acrolein":
                unit,divisor="ng/puff",1000
            if pd.isna(raw):
                ok=pd.isna(reported) and pd.isna(row[t])
            else:
                try:
                    val=float(raw)
                except ValueError:
                    ok=(reported==raw and row[t+"_censored"] and pd.isna(row[t]))
                else:
                    ok=(np.isclose(float(reported),val,rtol=1e-9,atol=1e-12)
                        and np.isclose(row[t],val/divisor,rtol=1e-9,atol=1e-12)
                        and not row[t+"_censored"])
                ok=ok and row.get(t+"_reported_unit")==unit and row[t+"_unit"]=="ug/puff"
            if not ok:
                differences.append((key,t,raw,reported))
    if differences:
        raise ValueError(differences)
    print(f"Verified {len(records)} sampled records and {len(records)*len(TARGETS)} analyte positions")


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def check(root, seed):
    path=root/"frozen.json"
    lock=json.loads(path.read_text(encoding="utf8"))
    cfg=lock["config"]
    if digest(cfg["development"])!=lock["hashes"][cfg["development"]]:
        raise ValueError("Development cohort changed")
    dev,test=[pd.read_csv(cfg[k]) for k in ("development","external")]
    for field in ["lab","source_id","measurement_id"]:
        if set(dev[field]) & set(test[field]):
            raise ValueError("Overlap in "+field)
    check_sample(dev,test,seed)
    manifest=dict(frozen_sha256=digest(path),external_sha256=digest(cfg["external"]),
        labs=sorted(test.lab.unique()),papers=test.source_id.value_counts().sort_index().to_dict())
    dest=root/"external_manifest.json"
    audit=root/"external/audit.json"
    if dest.exists():
        if manifest!=json.loads(dest.read_text(encoding="utf8")):
            raise ValueError("Evaluation manifest mismatch")
    elif audit.exists():
        raise ValueError("Cannot register an evaluation after scoring")
    else:
        dest.write_text(json.dumps(manifest,indent=2),encoding="utf8")
    if audit.exists():
        result=json.loads(audit.read_text(encoding="utf8"))
        if result["settings"]!=lock["settings"] or result["support"]["test_labs"]!=manifest["labs"]:
            raise ValueError("Evaluation differs from the frozen design")
        print("Frozen evaluation verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=0,help="Second reading was drawn with seed 0")
    parser.add_argument("--out",type=Path,default=Path("results/transfer"))
    args=parser.parse_args()
    check(args.out,args.seed)

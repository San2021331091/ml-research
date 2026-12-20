"""Independent transcription of selected source cells, including original-unit conversion."""
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
from trustcarc.data.schema import TARGETS

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=0)
    args=p.parse_args()
    f=pd.read_csv("data/raw/measurements.csv").set_index("locator")
    audit=pd.read_csv("data/extraction/qc_sample.csv",dtype=str,keep_default_na=False).set_index("locator")
    selected=f.sample(n=math.ceil(.1*len(f)),random_state=args.seed)
    if set(audit.index)!=set(selected.index):
        raise ValueError("This seed/data version requires a new independent source transcription")
    bad=[]; cells=0
    for loc in selected.index:
        r=f.loc[loc]
        for t in TARGETS:
            raw=audit.at[loc,t]
            got=r[t+"_reported"]
            cells+=1
            if not raw:
                ok=pd.isna(got) and pd.isna(r[t])
            elif raw in {"n.d.","ND","BLOD","BLOQ"}:
                ok=raw==got and r[t+"_censored"] and pd.isna(r[t])
            else:
                factor=(.001 if r.source_id in {"bel2020","chen2021"} or (r.source_id=="gon2014" and t in TARGETS[:2]) else 1.)
                value=float(raw)*factor/(150 if r.source_id=="gon2014" else 1)
                ok=np.isclose(float(got),float(raw),rtol=1e-10) and np.isclose(r[t],value,atol=1e-14)
            if not ok:
                bad.append((loc,t))
    failed=len({r for r,_ in bad})
    report=f"""# Source audit

Checked {len(selected)} of {len(f)} raw records ({100*len(selected)/len(f):.1f}%) drawn without replacement with pandas random_state={args.seed}. Sample selection preceded the second read. The audit compares each target position, source row identifier, reported mean or censor code, unit and independent per-puff conversion. The reference cells were transcribed separately from the PDFs and the publisher's tables. The same analyst performed both readings. Independent personnel review remains pending.

| Audit measure | Result |
|---|---:|
| Target positions checked, including unreported entries | {cells} |
| Discrepant cells | {len(bad)} |
| Discrepant records | {failed} |
| Observed record discrepancy rate | {100*failed/len(selected):.1f}% |

The sample and source locators are in data/extraction/qc_sample.csv. This sample cannot establish a zero error rate in the remaining records.
"""
    Path("docs/data_qc.md").write_text(report,encoding="utf8")
    print(report)
    if bad:
        raise ValueError(bad)

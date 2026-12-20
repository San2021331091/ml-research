"""Second extraction pass using PDF text order, without layout or panel parsing."""
import argparse
from collections import Counter
import re

import numpy as np
import pandas as pd
from pypdf import PdfReader

from collect_extension import FILES, TABLES, CARB, asset


def compare(raw):
    total=0
    for kind,(filename,key,sha) in FILES.items():
        pdf=PdfReader(asset("figshare/"+filename,f"https://ndownloader.figshare.com/files/{key}",sha))
        if kind=="designed":
            sid,first,last,nums="harris_design",16,26,[4,5,6]
        else:
            sid,first,last,nums="harris_market",18,23,[12,13,15]
        text="\n".join(pg.extract_text() for pg in pdf.pages[first:last])
        for i in nums:
            t=TABLES[i]
            part=text.split(f"Table S{i}.",1)[1].split(f"Table S{i+1}.",1)[0]
            # Match numeric (yield, mass, normalized yield) triples in the text.
            # Check multiplicity as well as values. No inferred yield from mass.
            found=Counter()
            for line in part.splitlines():
                tokens=line.replace("*","").split()
                if len(tokens) not in {3,6} or not all(re.fullmatch(r"\d+(?:\.\d+)?",x) for x in tokens):
                    continue
                triples=np.asarray(tokens,float).reshape(-1,3)
                for v in triples:
                    found[tuple(v)]+=1
            cols=[t,"acm_audit_mg_puff",t+"_reported_ng_mg"]
            subset=raw[raw.source_id.eq(sid)&raw[t].notna()]
            given=Counter(map(tuple,subset[cols].to_numpy()))
            if given!=found or not found:
                raise ValueError((sid,i,len(found),len(given),list((found-given).items())[:2],
                                  list((given-found).items())[:2]))
            if not subset.locator.str.contains(f"S{i}c").all():
                raise ValueError(f"Wrong table reference S{i}")
            total+=sum(found.values())
    return total


def audit():
    raw=pd.read_csv("data/processed/replicates.csv")
    if raw.measurement_id.duplicated().any() or raw.duplicated(
        ["condition_id","source_id","acm_audit_mg_puff",*CARB]).any():
        raise ValueError("Duplicate record within condition")
    verified=compare(raw)
    index=["source_id","condition_id"]
    calc=raw.groupby(index)[CARB].mean()
    d=pd.read_csv("data/processed/expanded.csv").dropna(subset=["condition_id"])
    assert np.allclose(calc.values,d.set_index(index)[CARB].sort_index().values,equal_nan=True)
    print(f"Matched {verified} yield/mass/normalized triples in {len(raw)} records, {len(calc)} conditions")
    print("Mass ties within condition",raw.duplicated(index+["acm_audit_mg_puff"]).sum())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=0,help="Deterministic full check")
    p.parse_args()
    audit()

"""Extract individual AM-244 assay rows, retaining all reported values and flags."""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from pypdf import PdfReader

from collect_transfer import record, CARB
from transfer_sources import asset
from trustcarc.data.schema import validate

FILES={
    "designed":("tx4c00073_si_001.pdf",48018879,
        "6afaacca9fdc5394a4e0bddb13abb000f9a615c9c4466992a3ff5d9523ea8530"),
    "commercial":("tx4c00315_si_001.pdf",51074094,
        "6dfd977cd84df6abfcd5a2fb2c967de1372e8d9fd5566daea74133f3cc054100"),
}
# 10.1021/acs.chemrestox.4c00315 Tables 1 and 2. PG:VG ratio, label % nicotine.
PRODUCTS=[
    ("JUUL","mint",5,32),("JUUL","cucumber",5,33),("JUUL","menthol",5,32),
    ("JUUL","créme",5,33),("JUUL","fruit medley",5,33),("NJOY Ace","tobacco",5,44),
    ("Vuse Alto","tobacco",5,46),("myBlu","tobacco chill",2.5,37),
    ("myBlu","tobacco chill",4,38),("myBlu","tobacco",1.2,30),("myBlu","tobacco",2.4,39),
    ("NJOY Daily","tobacco",6,50),("Suorin Air","American Patriot Tobacco",3.5,50),
    ("Suorin Air","American Patriot Tobacco",5,50),("SMOK INFINIX","American Patriot Tobacco",5,50)]
# Column order across left and right panels of the indicated tables.
COMMERCIAL={12:[0,1,4,5,6,7,8,9,10,11,12,13,14],13:[5,6,8,9,11],
            15:[0,1,2,3,4,6,7,8,9,10,11,12,13,14]}
HEADER=re.compile(r"(Nicotine \w+|Freebase nicotine)\s+([\d.]+)%\s*\((\d+):(\d+) PG:VG\)")
TABLES={4:"acetaldehyde",5:"acrolein",6:"formaldehyde",
        12:"acetaldehyde",13:"acrolein",15:"formaldehyde"}


def panels(kind):
    file,key,sha=FILES[kind]
    pdf=PdfReader(asset("figshare/"+file,f"https://ndownloader.figshare.com/files/{key}",sha))
    page_ids=range(16,26) if kind=="designed" else range(17,23)
    text="\n".join(pdf.pages[i].extract_text(extraction_mode="layout") for i in page_ids)
    parts=re.split(r"Table S(\d+)\.",text)
    for num,section in zip(parts[1::2],parts[2::2],strict=True):
        table=int(num)
        if table not in TABLES:
            continue
        cols=HEADER.findall(section) if kind=="designed" else COMMERCIAL[table]
        lines=[l.split() for l in section.splitlines() if re.match(r"^\s*\d+\.\d+\s+\d",l)]
        ncol=0
        if len(lines)%6 or "µg/puff" not in section or TABLES[table] not in section.lower():
            raise ValueError(f"Check table S{table}")
        for start in range(0,len(lines),6):
            chunk=lines[start:start+6]
            width=len(chunk[0])
            if width not in (3,6) or any(len(line)!=width for line in chunk):
                raise ValueError((table,start,chunk))
            for offset in range(0,width,3):
                col=cols[ncol]
                ncol+=1
                for i,line in enumerate(chunk,1):
                    value,mass,normalized=line[offset:offset+3]
                    # Raw mass is used only to audit and align parallel analyte tables.
                    item=dict(table=table,column=ncol,rep=i,reported=value,acm=mass,
                        normalized=normalized.strip("*"),outlier="**" in normalized)
                    yield col,item
        if ncol!=len(cols):
            raise ValueError(f"Unmatched columns S{table}")


def assays(kind):
    data={}
    for col,item in panels(kind):
        table,rep=item["table"],item["rep"]
        key=(col,rep)
        target=TABLES[table]
        slot=data.setdefault(key,{})
        if target in slot:
            raise ValueError("Duplicate assay")
        slot[target]=item
    for (col,rep),slot in data.items():
        masses=[float(item["acm"]) for item in slot.values()]
        if max(masses)!=min(masses):
            raise ValueError(("ACM mismatch",col,rep,slot))
        if kind=="designed":
            # 10.1021/acs.chemrestox.4c00073 Methods and S4–S6.
            form,pct,pg,vg=col
            if int(pg)+int(vg)!=100:
                raise ValueError(col)
            condition=f"{form} {pct}% {pg}:{vg}"
            info=dict(source_id="harris_design",year=2024,device_id="JUUL with BLANKZ!",
                coil_resistance_ohm=1.4,flavour_id=condition,acid_form=form,
                nicotine_form="freebase" if form.startswith("Freebase") else "salt",
                regime_note="PG:VG by volume. Cotton wick. Labeled resistance. 45 degree position.")
        else:
            device,flavor,pct,pg=PRODUCTS[col]
            condition=f"{device} {flavor} {pct}%"
            info=dict(source_id="harris_market",year=2025,device_id=device,flavour_id=condition,
                flavour_class=flavor,nicotine_form="freebase" if col in [9,10] else "salt",
                regime_note="E-liquid PG:VG ratio from Table 2. Retain values flagged in ANOVA.")
        suorin=info["device_id"]=="Suorin Air"
        loc=" ".join(f"S{v['table']}c{v['column']}" for v in slot.values())+f" rep{rep}"
        info.update(lab="Enthalpy Analytical",device_type="pod",label_nicotine_pct=float(pct),
            pg_fraction=float(pg)/100,vg_fraction=(100-float(pg))/100,
            n_puffs=50,n_replicates=1,protocol="AM-244",puff_duration_s=5 if suorin else 3,
            puff_volume_ml=200 if suorin else 55,puff_interval_s=30,puff_profile="square",
            condition_id=condition,assay_ordinal=rep,locator=loc,
            acm_audit_mg_puff=masses[0])
        row=record(info,[slot.get(t,{}).get("reported") for t in CARB],["ug/puff"]*3)
        for t,item in slot.items():
            row[t+"_reported_ng_mg"]=float(item["normalized"])
            row[t+"_outlier"]=item["outlier"]
        yield row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=0)
    p.parse_args()
    rows=validate(pd.DataFrame([*assays("designed"),*assays("commercial")]))
    if rows.measurement_id.duplicated().any() or not rows.groupby(["source_id","condition_id"]).size().eq(6).all():
        raise ValueError("Unexpected replicate structure")
    for t in CARB:
        err=(rows[t]*1000/rows.acm_audit_mg_puff/rows[t+"_reported_ng_mg"]-1).abs()
        print(t,err.describe().round(4).to_dict())
        if err.gt(.005).any() or not err.notna().equals(rows[t].notna()):
            raise ValueError("Check mass normalization and yield transcription for "+t)
    print(rows.groupby("source_id")[CARB].count())
    print(rows.groupby("source_id").size())
    rows.to_csv("data/processed/replicates.csv",index=False)
    # Preserve the acquisition data separately. Condition means prevent a study
    # with available raw assays receiving six times the weight of published means.
    means=[]
    for (sid,condition),g in rows.groupby(["source_id","condition_id"]):
        if not g[CARB].count().isin([0,6]).all():
            raise ValueError("Partial replicate series")
        item=g.iloc[0].to_dict()
        item["locator"]=item["locator"].split(" rep")[0]+" mean of reps 1-6"
        item["measurement_id"]=sid+"/"+item["locator"]
        item["n_replicates"]=len(g)
        for t in CARB:
            item[t]=g[t].mean()
            if pd.notna(item[t]):
                item[t+"_reported"]=None
                item[t+"_conversion"]="arithmetic mean of six ug/puff assays in replicates.csv"
        means.append(item)
    conditions=pd.DataFrame(means)
    base=pd.read_csv("data/processed/transfer.csv")
    for name,frame in [("expanded",conditions),("expanded_raw",rows)]:
        # Exclude all same-assay mass, normalized outcomes, ordinal and outlier flags.
        add=frame.reindex(columns=list(base.columns)+["condition_id","acid_form"])
        both=pd.concat([base,add],ignore_index=True)
        if both.measurement_id.duplicated().any():
            raise ValueError("Duplicate extension record")
        both.to_csv("data/processed/"+name+".csv",index=False)


if __name__=="__main__":
    main()

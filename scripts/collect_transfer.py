"""Build a separate, versioned analysis cohort. No edits to the original raw data."""
import argparse
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from pypdf import PdfReader

from trustcarc.data.schema import TARGETS, NUMERIC, CATEGORICAL, validate
from transfer_sources import smith, aub, davigo, lu, ogunwale, labstat, talih_juul, mallock

PDF = {
    "fazeli": ("PMC12997250", "tx5c00404_si_001.pdf",
               "048c27f2aa7808fbe6476a4fb2fd8232683e53645bd67d012badd608af8cffca"),
    "son": ("PMC7460324", "ijerph-17-05650-s001.pdf",
            "202d377d17d02c2d7bb6b8df239773b055aef2be97637d7eb8a20f6f8f845073"),
}
CARB = TARGETS[2:]


def supplement(key):
    pmc, filename, checksum = PDF[key]
    path = Path(".cache")/pmc/filename
    if (Path(".cache")/filename).is_file():
        path = Path(".cache")/filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{filename}"
        with urlopen(url,timeout=90) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest()!=checksum:
            raise ValueError(f"Source changed. Recheck {filename}.")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:
        raise ValueError(f"Invalid source file {path}")
    return PdfReader(path)


def record(info, values, units):
    row = dict.fromkeys(NUMERIC + CATEGORICAL + TARGETS)
    row.update(info, source="paper", extraction_method="table")
    row["measurement_id"] = row["source_id"]+"/"+row["locator"]
    for target, raw, unit in zip(CARB, values, units, strict=True):
        if raw is None:
            continue
        censored = raw in {"ND", "<LOQ", "<LOD", "BLOQ", "BLOD", "BDL", "NQ"}
        row[target+"_reported"] = str(raw)
        row[target+"_reported_unit"] = row[target+"_unit"] = unit
        row[target+"_conversion"] = {"ng/puff":"divide by 1000","ug/puff":"identity",
            "ug/session":"divide by n_puffs","ng/session":"divide by 1000 and n_puffs"}[unit]
        row[target+"_censored"] = censored
        if not censored:
            row[target] = float(raw)
    return row


def fazeli():
    # 10.1021/acs.chemrestox.5c00404, sections 2.2-2.3, Table 1 and Tables S2-S7.
    pdf = supplement("fazeli")
    text = "\n".join(pdf.pages[i].extract_text(extraction_mode="layout") for i in range(2,6))
    sections = re.split(r"Table S[2-7]\.",text)[1:]
    if len(sections)!=6:
        raise ValueError("Expected six condition tables")
    flavors = ["Unflavored","Ethyl acetate","Ethyl butyrate","Menthol","Ethyl maltol",
               "Benzaldehyde","Vanillin","Limonene","Linalool"]
    for number, section in enumerate(sections,2):
        pg, vg, power = map(int, re.search(r"ratio of (\d+):(\d+) and power of (\d+) W",section).groups())
        body = [s.strip() for s in section.splitlines() if s.count("±")>=4]
        if len(body)!=17 or "ng/puff" not in section:
            raise ValueError(f"Check Table S{number} format")
        for i,(line,name) in enumerate(zip(body,flavors+flavors[1:],strict=True)):
            dose = 0 if i==0 else 1 if i<=8 else 5
            if not line.startswith(name) or len(re.findall(r"[\d.]+\s*±",line))<5:
                raise ValueError(line)
            vals=re.findall(r"(\d+(?:\.\d+)?)\s*±",line)
            info=dict(source_id="fazeli2026", lab="DRI", year=2026, device_type="tank",
                device_id="Fazeli dual mesh", coil_resistance_ohm=.15, power_w=power,
                pg_fraction=pg/100,vg_fraction=vg/100,flavour_id=f"{name} {dose} mg/mL",
                flavour_class=name.lower(), flavour_mg_ml=dose,
                # 1.5 L/min for 4 s, as reported in the Table 1 footnote.
                puff_volume_ml=100, puff_duration_s=4, puff_interval_s=30,n_puffs=5,
                n_replicates=4 if (pg,power,i)==(50,90,0) else 6,
                locator=f"S{number} {name} {dose} mg/mL", protocol="DNPH cartridge",
                regime_note="Ten warm-up puffs before collection, 1.5 L/min. PG/VG are base ratios.")
            yield record(info,[vals[0],vals[1],vals[3]],["ng/puff"]*3)


def son():
    # Different paper from the unresolved 10.3390/ijerph17082767.
    # 10.3390/ijerph17165650 Tables S4, S5, methods and footnotes.
    pdf=supplement("son")
    for page,table in [(3,4),(5,5)]:
        text=" ".join(pdf.pages[page].extract_text().split())
        n=9 if table==4 else 8
        values=[]
        units=[]
        for name,following in zip(CARB,["acetaldehyde","acetone" if table==4 else "diacetyl","propionaldehyde" if table==4 else "vanillin"]):
            body=text.lower().split(name+" ",1)[1].split(following+" ",1)[0]
            units.append("ug/puff" if body.startswith("µg/") else "ng/puff")
            values.append(re.findall(r"(\d+(?:\.\d+)?)(?=\s*±)|(<loq|<lod|nd)",body))
            if len(values[-1])!=n:
                raise ValueError((name,body))
        for i,triplet in enumerate(zip(*values,strict=True)):
            pg=[0,.5,1][i//3] if table==4 else None
            flavor="unflavored" if table==4 else ["strawberry","dragon fruit","menthol","cinnamon",
                "bavarian cream","sweet cream","bubble gum","graham cracker"][i]
            info=dict(source_id="son5650",lab="DRI",year=2020,device_type="tank",
                device_id="Council of Vapor dual bottom",coil_resistance_ohm=.8,
                flavour_id=f"Son {flavor} {pg}",flavour_class=flavor,pg_fraction=pg,
                vg_fraction=1-pg if table==4 else .99 if flavor=="cinnamon" else .90,
                puff_volume_ml=90,puff_duration_s=3.8,puff_interval_s=24,n_puffs=30,n_replicates=5,
                nicotine_mg_ml=12 if table==4 else None,power_w=[6.4,14.7,31.3][i%3] if table==4 else 6.4,
                locator=f"S{table} condition {i+1}",protocol="DNPH cartridge",
                regime_note="1.5 mm air hole. Flavor carrier PG fraction unspecified. Shared investigator grouped conservatively.")
            yield record(info,[x or y.upper() for x,y in triplet],units)


def martinez():
    # 10.3389/fchem.2025.1694858 Table 1, full-aerosol collections, methods 2.2-2.3.
    # Preserve table entries where the prose differs. No separated gas/particle fractions.
    for method,fa,aa in [("I-I",[.04,.05,.10,.08],[.05,.09,.05,.027]),
                         ("C",[.11,.12,.2,.15],[.09,.08,.06,.06]),
                         ("DF-C",[.11,.10,.08,.10],[.14,.09,.04,.07])]:
        for i,(f,a) in enumerate(zip(fa,aa)):
            mod=i<2
            volume=[67,100][i%2]
            device="SMOK SCAR-18" if mod else "JUUL"
            info=dict(source_id="martinez2025",lab="DRI",year=2025,device_type="tank" if mod else "pod",
                device_id=device,flavour_id="Candy King strawberry-watermelon" if mod else "JUUL Tobacco",
                flavour_class="strawberry-watermelon" if mod else "Tobacco",
                coil_resistance_ohm=.4 if mod else None,power_w=50 if mod else None,
                pg_fraction=.3,vg_fraction=.7,puff_volume_ml=volume,puff_duration_s=4,puff_interval_s=30,
                n_puffs=30 if method=="I-I" else 5,n_replicates=5,locator=f"T1 {method} {device} {volume} mL",
                protocol={"C":"DNPH cartridge","I-I":"impingers","DF-C":"coated filter + cartridge"}[method],
                regime_note="Table 1 mean. Nominal nicotine 0.3% for mod, 5% for pod. Basis unavailable.")
            yield record(info,[f,a,None],["ug/puff"]*3)


def original():
    # Reproduce the cohort used at the time of the frozen evaluation.
    f=pd.read_csv("data/raw/archive/measurements_v1.csv")
    # 10.3389/fchem.2023.1223967 sections 2.1-2.2. No conversion from % to mg/mL.
    pods=f.source_id.eq("pods2023")
    f.loc[pods,"lab"]="Enthalpy Analytical"
    f.loc[pods,"block_stage"]=f.loc[pods,"locator"].str.split().str[-1]
    f.loc[pods,"label_nicotine_pct"]=np.where(f.loc[pods,"device_id"].eq("myBlu"),2.4,5.)
    f.loc[pods,"n_replicates"]=5
    # Chen et al. section 2. Flow x duration is the nominal volume, not a measured value.
    f.loc[f.source_id.eq("chen2021"),"puff_volume_ml"]=.46*1000*4/60
    f["protocol"]=f.source_id.map(dict(uchi2018="serial puff",pods2023="pod block",
        bel2020="lifetime",chen2021="DNPH cartridge",gon2014="cartridge session",rankin2026="short session"))
    return f


def collect():
    extra=validate(pd.DataFrame([*fazeli(),*son(),*martinez(),*smith(record)]))
    return pd.concat([original(),extra],ignore_index=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    data=collect()
    if data.measurement_id.duplicated().any():
        raise ValueError("Duplicate source locator")
    path=Path("data/processed/transfer.csv")
    path.parent.mkdir(exist_ok=True)
    data.to_csv(path,index=False)
    print(data.groupby("source_id")[TARGETS].count())
    locked=validate(pd.DataFrame([*aub(record),*davigo(record),*lu(record),
        *ogunwale(record),*labstat(record),*talih_juul(record),*mallock(record)]))
    locked["block_stage"]=None
    if (locked.measurement_id.duplicated().any() or set(locked.lab) & set(data.lab)
            or set(locked.source_id) & set(data.source_id)):
        raise ValueError("Check external source separation")
    locked.to_csv(path.with_name("external.csv"),index=False)
    print("Reserved",locked.groupby("source_id").size().to_dict())

"""Supporting experimental checks. Excluded from fitting and external selection."""
import argparse
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pypdf import PdfReader

from transfer_sources import asset

CHEM = ["formaldehyde", "acetaldehyde", "acrolein"]
PMC="https://pmc-oa-opendata.s3.amazonaws.com/PMC5908153.1/"


def temperatures():
    # Chen et al. 2018, doi:10.1371/journal.pone.0195925 Table 2.
    # Maxima over activation cycles. These assays have no matched yield targets.
    name="PMC5908153.1.txt"
    path=asset("PMC5908153/"+name,PMC+name,
        "9ad172c55d3da56257d5493ae780fb8cb80583ddcdc3b96275245bb90cf101d4")
    values=[]
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith(("full-wet\t","wet-through-wick\t")):
            cells=line.strip().split("\t")
            if len(cells)==8 and cells[1] in {"PG","PG/GL","PG/GLc"}:
                values.append([cells[0],cells[1].removesuffix("c"),*map(float,cells[2:7])])
    q=pd.DataFrame(values,columns=["wetness","base","voltage_v","thermocouple_c",
                                   "ir_mean_c","ir_min_c","ir_max_c"])
    if len(q)!=16 or q.duplicated(["wetness","base","voltage_v"]).any():
        raise ValueError("Recheck Chen Table 2")
    q["source_id"]="chen_temp2018"
    q["locator"]="Table 2 "+q.wetness+" "+q.base+" "+q.voltage_v.astype(str)+" V"
    return q


def heated_tobacco():
    # Uchiyama et al. 2018, doi:10.1021/acs.chemrestox.8b00024.s001 S2
    # Preserve the reported temperature channel separately from coil_temp_c.
    path=asset("uchiyama.pdf","https://ndownloader.figshare.com/files/12103322",
        "5e98df07f890048f2724b173aef353127df439aabce925cb86b0ad05ca475567")
    pdf=PdfReader(path)
    records=[]
    for i in [6,7]:
        for line in pdf.pages[i].extract_text().splitlines():
            if line.strip() in ["iQOS","glo","PloomTech"]:
                device=line.strip()
            elif line.startswith("temperature "):
                values=list(map(float,line.split()[1:]))
                if len(values)!=20:
                    raise ValueError("Check temperature sequence")
                for j,temp in enumerate(values,1):
                    records.append((f"uchi2018/S2 {device} puff {j}",temp))
    df=pd.DataFrame(records,columns=["measurement_id","htp_temperature_c"])
    raw=pd.read_csv("data/raw/measurements.csv").query("source_id=='uchi2018'")
    paired=raw.merge(df,on="measurement_id",validate="one_to_one")
    if len(paired)!=len(raw) or len(df)!=len(raw):
        raise ValueError("Unaligned temperature and yield rows")
    return paired[["measurement_id","device_id","puff_index","htp_temperature_c",*CHEM]]


def secondary():
    # Chen et al. 2018 S1 Table is a secondary compilation, not a new experiment.
    name="pone.0195925.s002.docx"
    path=asset("PMC5908153/"+name,PMC+name,
        "c418196cfc4c2171fcd46d1ab62917f6f68ae5ce608842c74f2078f2c94a1e81")
    with ZipFile(path) as file:
        tree=ElementTree.fromstring(file.read("word/document.xml"))
    rows=[]
    for i,r in enumerate(tree.findall(".//{*}tr")[1:],2):
        ref,coil,res,v,w,*values=["".join(t.text or "" for t in c.findall(".//{*}t")).strip()
                                  for c in r.findall("{*}tc")]
        if ref:
            study=ref.split()[0]+re.search(r"20\d\d",ref)[0]
        item=dict(study=study,coil=coil,coil_resistance_ohm=res,voltage_v=v,power_w=float(w),
                  locator=f"Chen S1 row {i}")
        for chem,reported in zip(CHEM,values,strict=True):
            m=re.fullmatch(r"([\d.]+)\s*µg/(?:(\d+) )?puffs?",reported)
            if m is None:
                raise ValueError(reported)
            item[chem+"_reported"]=reported
            item[chem]=float(m[1])/int(m[2] or 1)
        rows.append(item)
    if len(rows)!=35:
        raise ValueError("Check S1 row count")
    return pd.DataFrame(rows)


def li_temperature():
    # Li et al. 2021 doi:10.1021/acs.chemrestox.1c00070.s001 Tables S1–S3.
    # At the common nominal setting the three tables report different means.
    # Only compare conditions within each series. Do not pool this with the folds.
    path=asset("tx1c00070_si_001.pdf","https://ndownloader.figshare.com/files/27899170",
        "6d7a481d00d4a7a01a165766d5b0e2992d1d49f9f63d76e47e72a0119e45018f")
    pdf=PdfReader(path)
    sections=pdf.pages[5].extract_text().split("Table S2")+[pdf.pages[6].extract_text()]
    rows=[]
    for number,(text,settings) in enumerate(zip(sections,[
            [(temp,.3,3) for temp in [315,375,420,475,510]],
            [(375,pg,3) for pg in [1.,.7,.5,.3,0.]],
            [(375,.3,duration) for duration in [2,3,4]]],strict=True),1):
        for j,(temp,pg,seconds) in enumerate(settings):
            row=dict(source_id="li2021",lab="UC Davis",locator=f"S{number} condition {j+1}",
                     series=number,coil_temp_f=temp,coil_temp_c=(temp-32)*5/9,
                     pg_fraction=pg,vg_fraction=1-pg,puff_duration_s=seconds,nicotine_mg_ml=3)
            for t in CHEM:
                line=next(l for l in text.splitlines() if l.startswith(t.title()+" "))
                matches=re.findall(r"N\.D\.|\d+(?:\.\d+)?\s*±\s*\d+(?:\.\d+)?",line)
                if len(matches)!=len(settings):
                    raise ValueError(line)
                row[t+"_reported"]=matches[j]
                row[t+"_unit"]="ug/puff"
                row[t]=np.nan if matches[j]=="N.D." else float(matches[j].split("±")[0])
            rows.append(row)
    return pd.DataFrame(rows)


def gillman():
    # Gillman et al. 2016, doi:10.1016/j.yrtph.2015.12.019, Table 2 p.61.
    # The PDF text extractor decodes the Greek micro symbol as m. In Table 2,
    # aldehydes are µg/puff, aerosol mass is mg/puff. Check against Table 3
    # (mg/g) and the 25-puff observations reproduced in Chen S1.
    path=asset("gillman.pdf","https://oag.ca.gov/system/files/prop65/judgments/2015-01184J3586.pdf",
        "e83b1a082ac1cd64994edcb981fed13b327bcce8606538ffbf46ca02d399d5a3")
    text=PdfReader(path).pages[20].extract_text().split("Table 2")[-1]
    rows=[]
    for line in text.splitlines():
        if line.startswith("Device "):
            device=int(line[7])
        elif line.startswith("Average "):
            _,power,mass,*values=line.split()
            item=dict(study="Gillman2016",coil=f"Device {device}",power_w=float(power),
                aerosol_mass_mg_puff=float(mass),coil_resistance_ohm=[2.8,2.7,2.8,2.2,.72][device-1],
                pg_fraction=.48,puff_duration_s=4,puff_interval_s=30,puff_volume_ml=55,
                puff_profile="square",n_puffs=25,n_replicates=6,
                locator=f"Table 2 device {device} at {power} W")
            for chem,reported in zip(CHEM,values,strict=True):
                item[chem+"_reported"]=reported
                item[chem]=np.nan if reported.startswith("<") else float(reported)
            rows.append(item)
    if len(rows)!=20:
        raise ValueError("Check Gillman Table 2")
    return pd.DataFrame(rows)


def trends(frame,by,setting,measures):
    # Only compare like equipment and liquid settings. Replicates share a mean.
    agg=frame.groupby(by+[setting])[measures].mean().reset_index()
    changes=agg.sort_values(by+[setting]).groupby(by)[measures].diff()
    return pd.DataFrame(dict(comparisons=changes.count(),declines=(changes<0).sum(),
                             ties=(changes==0).sum(),rises=(changes>0).sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=0,help="Deterministic extraction")
    parser.add_argument("--out",type=Path,default=Path("results/transfer"))
    out=parser.parse_args().out/"physical"
    out.mkdir(parents=True,exist_ok=True)
    t=temperatures()
    t.to_csv(out/"coil_temperatures.csv",index=False)
    h=heated_tobacco()
    h.to_csv(out/"htp_temperatures.csv",index=False)
    h.groupby("device_id")[CHEM+["htp_temperature_c"]].apply(
        lambda b:b[CHEM].corrwith(b.htp_temperature_c,method="spearman")
        ).to_csv(out/"htp_rank_correlations.csv")
    secondary_data=secondary()
    secondary_data.to_csv(out/"secondary.csv",index=False)
    g=gillman()
    g.to_csv(out/"gillman.csv",index=False)
    li=li_temperature()
    li.to_csv(out/"paired_temperature_yield.csv",index=False)
    # Multiple transcriptions of Gillman Device 1 must never count twice.
    other=secondary_data.query("study!='Gillman2016'")
    checks={"temperature":trends(t,["base","wetness"],"voltage_v",
                                 ["thermocouple_c","ir_mean_c","ir_max_c"]),
            "Gillman primary means":trends(g,["coil"],"power_w",CHEM)}
    for i,x in enumerate(["coil_temp_c","pg_fraction","puff_duration_s"],1):
        checks["Li "+x]=trends(li[li.series.eq(i)],["series"],x,CHEM)
    for study,sub in other.groupby("study"):
        checks[study+" secondary"]=trends(sub,["coil"],"power_w",CHEM)
    summary=pd.concat(checks,names=["series","outcome"])
    summary.to_csv(out/"trend_counts.csv")
    print(summary)


if __name__=="__main__":
    main()

"""Rebuild measurement records from the cited factual transcriptions and ACS table."""
import argparse
import re
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
from pypdf import PdfReader
from trustcarc.data.schema import CATEGORICAL, IDS, NUMERIC, TARGETS, validate

BASE = Path("data/extraction")
RAW = Path("data/raw/measurements.csv")
CARB = TARGETS[2:]

def add(rows, fields, reported, units, lod=None):
    row = dict.fromkeys(NUMERIC + CATEGORICAL + IDS + TARGETS)
    row.update(fields, source="paper", extraction_method="table")
    for t, raw in reported.items():
        raw = str(raw)
        row[t+"_reported"] = raw
        row[t+"_unit"] = units[t] if isinstance(units, dict) else units
        if raw not in {"ND", "BLOD", "BLOQ", "n.d.", "<20"}:
            row[t] = float(raw)
        else:
            row[t+"_censored"] = True
            row[t+"_lod"] = (lod or {}).get(t)
    rows.append(row)

def extract(pdf):
    rows = []
    for r in pd.read_csv(BASE/"cartridges.csv", dtype=str).to_dict("records"):
        f = r["flavour"]
        add(rows, dict(source_id="gon2014", lab="Goniewicz study", year=2014, locator="T2/T3 "+r["code"],
            device_type="cig-a-like", device_id=r["device"], flavour_id=f, flavour_class=f,
            puff_volume_ml=70, puff_duration_s=1.8, puff_interval_s=10, n_puffs=150,
            regime_note="10 blocks of 15; 5 min between blocks"),
            {t:r[t] for t in TARGETS}, {t:("ng/session" if t in TARGETS[:2] else "ug/session") for t in TARGETS})
    for r in pd.read_csv(BASE/"flavour_pen.csv", dtype=str).to_dict("records"):
        f = r["flavour"]
        neat = f == "PG-VG"
        add(rows, dict(source_id="chen2021", lab="UC Riverside", year=2021, locator="Sec 3.2 "+f,
            device_type="tank", device_id="Vapros Spinner II/CCell TH2", flavour_id=f, flavour_class=f,
            pg_fraction=.7 if neat else .63, vg_fraction=.3 if neat else .27, voltage_v=3.8,
            coil_resistance_ohm=2.1, nicotine_mg_ml=0, puff_duration_s=4, puff_interval_s=25,
            n_puffs=25, regime_note="0.46 L/min nominal flow; DNPH collection"),
            {t:r[t] for t in CARB}, "ng/puff")
        rows[-1]["extraction_method"] = "text"
    for r in pd.read_csv(BASE/"pod_blocks.csv", dtype=str).to_dict("records"):
        device, flavour = r["product"].rsplit(" ", 1)
        add(rows, dict(source_id="pods2023", lab="Pod collections study", year=2023,
            locator="S14 "+r["product"]+" "+r["block"], device_type="pod", device_id=device,
            flavour_id=r["product"], flavour_class=flavour, puff_volume_ml=55, puff_duration_s=3,
            puff_interval_s=30, n_puffs=50, regime_note=r["block"]+" 50-puff block"),
            {t:r[t] for t in CARB}, "ug/puff")
    for f, a, b in [("EV", .14, "ND"), ("EVnic", .88, .24), ("HTP", .96, 6.0)]:
        heated = f == "HTP"
        fields = dict(source_id="rankin2026", lab="Rankin study", year=2026, locator="Table 2 "+f,
            device_type="HTP" if heated else "tank", device_id="IQOS Duo" if heated else "Joyetech eVic VT",
            flavour_id="Sienna Selection" if heated else "flavour-free", flavour_class="tobacco" if heated else "unflavoured",
            n_puffs=3, regime_note="Three puffs for chemical characterization")
        if not heated:
            fields.update(power_w=35, coil_resistance_ohm=.2, voltage_v=2.65,
                          pg_fraction=.5, vg_fraction=.45, nicotine_mg_ml=0 if f=="EV" else 19)
        add(rows, fields, {"formaldehyde":a,"acetaldehyde":b}, "ug/puff", {"acetaldehyde":.08})
    reader = PdfReader(pdf)
    pages = "\n".join(reader.pages[i].extract_text(extraction_mode="layout") for i in (6,7))
    for name, block in zip(["iQOS","glo","PloomTech"], re.split(r"(?m)^\s*(?:iQOS|glo|PloomTech)\s*$", pages)[1:], strict=True):
        values = {t:re.search(r"(?m)^\s*"+t+r"\s+([^\n]+)",block)[1].split() for t in CARB}
        mass = re.search(r"(?m)^\s*TGPM \(mg/puff\)\s+([^\n]+)",block)[1].split()
        assert all(len(v)==20 for v in values.values())
        for i in range(20):
            add(rows, dict(source_id="uchi2018", lab="Uchiyama study", year=2018, locator=f"S2 {name} puff {i+1}",
                device_type="HTP", device_id=name, flavour_id="unreported", flavour_class=None,
                n_puffs=1, puff_volume_ml=55, puff_duration_s=2, puff_interval_s=30,
                regime_note=f"HCI serial puff {i+1}; heater-off phase included in source",
                puff_index=i+1, aerosol_mass_mg_puff=float(mass[i])), {t:v[i] for t,v in values.items()}, "ug/puff")
    for r in pd.read_csv(BASE/"mod_lifetime.csv",dtype=str).to_dict("records"):
        add(rows, dict(source_id="bel2020",lab="PMI Neuchatel",year=2020,
            locator="Table S2 Mod reference / "+r["liquid"], device_type="tank",
            device_id="Belushkin reference mod",flavour_id="Belushkin "+r["liquid"],
            flavour_class=None,regime_note="Lifetime average yield; coded formulation"),
            {t:r[t] for t in CARB},"ng/puff")
    df = pd.DataFrame(rows)
    # Keep unknown-limit censor flags. Only known assay limits can contribute a censored label.
    df["measurement_id"] = df.source_id+"/"+df.locator
    for t in TARGETS:
        df[t+"_reported_unit"] = df[t+"_unit"]
        df[t+"_conversion"] = df[t+"_unit"].map({"ug/puff":"identity","ng/puff":"divide by 1000",
            "ug/session":"divide by n_puffs","ng/session":"divide by 1000 and n_puffs"})
    return validate(recover_fields(df))


def recover_fields(df):
    """Add published method details without modifying any reported yield."""
    # Chen 2021 §§2.2–2.4. A nominal volume from the stated flow and puff time.
    chen = df.source_id.eq("chen2021")
    df.loc[chen, "puff_volume_ml"] = .46 * 1000 * df.loc[chen, "puff_duration_s"] / 60
    df.loc[chen, "regime_note"] += ". Nominal volume from flow × duration (Chen §§2.3–2.4)."
    # The separate thermocouple experiment used only the PG-VG base.
    base = chen & df.flavour_id.eq("PG-VG")
    df.loc[base, "coil_temp_c"] = 149
    df.loc[base, "regime_note"] += " Coil peak 149 ± 32 °C in separate PG-VG characterization (§2.2)."

    # 10.3389/fchem.2023.1223967 §§2.1–2.2 and ISO 20768:2018 §4.5.
    pods = df.source_id.eq("pods2023")
    df.loc[pods, "puff_profile"] = "square"
    # Table S3 reports method averages. Keep them separate from individual
    # censoring limits, particularly for results marked BLOQ rather than BLOD.
    df.loc[pods, "regime_note"] += (
        ". Nominal rectangular profile per ISO 20768:2018. Five replicates."
        " S3 mean LOD per block (ug) formaldehyde 0.25, acetaldehyde 0.17, acrolein 0.11."
        " Mean LOQ 1.13 ug per block for each."
    )

    # Rankin 2026 Table 2 has per-puff detection limits for all three products.
    # The combined acrolein/acetone limit cannot be assigned to acrolein.
    rankin = df.source_id.eq("rankin2026")
    df.loc[rankin, "formaldehyde_lod"] = .05
    df.loc[rankin, "acetaldehyde_lod"] = .08
    df.loc[rankin, "regime_note"] += ". Table 2, n=3. Acrolein and acetone reported together."
    return df


def write_raw(data, path=RAW):
    # NA is visible in spreadsheets and read as missing by the modelling pipeline.
    data.to_csv(path, index=False, na_rep="NA", encoding="utf-8")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--pdf",type=Path,default=Path(".cache/uchiyama.pdf"))
    args = p.parse_args()
    if not args.pdf.exists():
        args.pdf.parent.mkdir(parents=True,exist_ok=True)
        urlretrieve("https://ndownloader.figshare.com/files/12103322",args.pdf)
    data = extract(args.pdf)
    write_raw(data)
    print(data.groupby("source_id")[TARGETS].count())

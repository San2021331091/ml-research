"""Create readable development data views. Never modify the frozen model inputs."""
import argparse
from pathlib import Path

import pandas as pd

from collect_extension import PRODUCTS
from transfer_sources import asset
from trustcarc.data.schema import TARGETS

INPUT = Path("data/processed")
OUTPUT = Path("data/curated")
CARBON = ["formaldehyde", "acetaldehyde", "acrolein"]
PUFF = ["puff_volume_ml", "puff_duration_s", "puff_interval_s", "n_puffs"]
DEVICE = ["power_w", "coil_resistance_ohm", "pg_fraction", "vg_fraction"]
KEYS = ["measurement_id", "source_id", "lab", "year", "device_type", "device_id",
        "flavour_id", "protocol", "locator"]
FIELDS = DEVICE + ["voltage_v", "nicotine_mg_ml", "label_nicotine_pct", "nicotine_mg_g",
                   "nicotine_per_cartridge_mg", "htp_temperature_c", "n_replicates",
                   "flavour_mg_ml", "puff_profile", "nicotine_form", "flavour_class",
                   "acid_form", "puff_index", "aerosol_mass_mg_puff", "acm_audit_mg_puff"]
MISSING = "Unavailable"
MARKERS = {"n.d.", "ND", "BLOD", "BLOQ", "<LOQ", "<20 ng/puff", "Combined only"}

# Published product abbreviations, in the same order as the supplementary data reader.
MARKET_KEYS = [
    "JUUL Mint 5%", "JUUL Cucumber 5%", "JUUL Menthol 5%", "JUUL Créme 5%",
    "JUUL FM 5%", "NJOY Ace CT 5%", "VUSE Alto Orig. 5%", "myblu TCI 2.5%",
    "myblu TCI 4%", "myblu CT 1.2%", "myblu CT 2.4%", "NJOY Daily ERT 6%",
    "Suorin Air + APT 3.5%", "Suorin Air + APT 5%", "SMOK INFINIX + APT 5%",
]


def manuscript(pmc, sha):
    name = pmc + ".txt"
    url = f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}/{name}"
    return asset(name, url, sha).read_text("utf8").replace("\xa0", " ")


def harris_tables():
    """Extract group limits separately from the supplementary individual assays."""
    design = manuscript("PMC11337207.1", "94dc222f1d1a0c5c8b9e9eb2c51c47894511421377948a9b3e77333fb4ac6423")
    market = manuscript("PMC11752517.1", "6270fb9421a13268b03e398e408b1dc89561802971b7df5fa5fac7c9b13967af")
    limits, nicotine = {}, {}
    table = design.split("Table 2 Carbonyl Yieldsa")[1].split("a Average carbonyl")[0]
    for line in table.splitlines():
        cells = line.strip().split("\t")
        if cells[0].endswith(" 2.4%/5%"):
            form = cells.pop(0).removesuffix(" 2.4%/5%")
        if len(cells) == 4 and ":" in cells[0]:
            for i, pct in enumerate(["2.4", "5"]):
                key = f"{form} {pct}% {cells[0]}"
                limits[key] = [cell.split("/")[i] for cell in cells[1:]]
    names = {abbr: f"{dev} {flav} {pct}%" for abbr, (dev, flav, pct, _)
             in zip(MARKET_KEYS, PRODUCTS, strict=True)}
    for line in market.split("Table 2 E-Liquid Chemical Analysisa")[1].split("a Standard deviations")[0].splitlines():
        cells = line.strip().split("\t")
        if cells[0] in names:
            nicotine[names[cells[0]]] = float(cells[2].split()[0])
    for line in market.split("Table 4 Normalized Carbonyl Yieldsa")[1].splitlines():
        cells = line.strip().split("\t")
        if len(cells) == 6 and cells[0] in names and cells[1].startswith("ng/mg aerosol"):
            limits[names[cells[0]]] = [cells[i] for i in (2, 3, 5)]
    if set(nicotine) != set(names.values()):
        raise ValueError("Incomplete product match in Harris Table 2")
    groups = pd.DataFrame.from_dict(limits, orient="index", columns=["acetaldehyde", "acrolein", "formaldehyde"])
    return groups, nicotine


def read_data(name):
    return pd.read_csv(INPUT / name, float_precision="round_trip").set_index("measurement_id", verify_integrity=True)


def enrich(raw):
    d = raw.copy()
    groups, nicotine = harris_tables()
    assays = read_data("replicates.csv")
    harris = d.source_id.isin(["harris_market", "harris_design"])
    if set(assays.index) != set(d.index[harris]):
        raise ValueError("Replicate IDs no longer match the development file")
    d["acm_audit_mg_puff"] = assays.acm_audit_mg_puff
    d["nicotine_mg_g"] = d.condition_id.map(nicotine)
    # Goniewicz Table 2, measured mass per cartridge or cartomizer, EC01 to EC12.
    mass = {f"EC{i:02}": v for i, v in enumerate([4, 5, 5, 9, 2, 5, 19, 11, 12, 5, 18, 8], 1)}
    gon = d.source_id.eq("gon2014")
    d["nicotine_per_cartridge_mg"] = d.locator.where(gon).str[-4:].map(mass)
    htp = pd.read_csv("results/transfer/physical/htp_temperatures.csv").set_index(
        "measurement_id", verify_integrity=True)
    d["htp_temperature_c"] = htp.htp_temperature_c
    smith = d.source_id.eq("smith2024")
    rankin = d.source_id.eq("rankin2026")
    martinez = d.source_id.eq("martinez2025")
    d.loc[smith, "n_replicates"] = 5
    d.loc[rankin, "n_replicates"] = 3
    d.loc[martinez, "label_nicotine_pct"] = d.loc[martinez, "device_id"].map({"SMOK SCAR-18": 0.3, "JUUL": 5})
    expected = {"nicotine_per_cartridge_mg": gon, "nicotine_mg_g": d.source_id.eq("harris_market"),
                "htp_temperature_c": d.source_id.eq("uchi2018"), "acm_audit_mg_puff": harris,
                "label_nicotine_pct": martinez, "n_replicates": smith | rankin}
    for col, mask in expected.items():
        if d.loc[mask, col].isna().any() or (col not in raw and d.loc[~mask, col].notna().any()):
            raise ValueError(f"Check source match for {col}")
        if col in raw and raw.loc[mask, col].notna().any():
            raise ValueError(f"Refusing to overwrite existing {col}")

    # Preserve numerical outcomes exactly. Limit codes belong to a display copy only.
    display = d[["source_id", "device_id"] + CARBON + TARGETS[:2] + PUFF + FIELDS +
                ["lab", "year", "device_type", "flavour_id", "protocol", "locator", "regime_note"]].astype(object)
    for t in TARGETS:
        codes = d[t + "_reported"].where(d[t].isna()).dropna().copy()
        if not d.loc[codes.index[codes.eq("<20")], t + "_reported_unit"].eq("ng/puff").all():
            raise ValueError("Check censoring units")
        codes = codes.replace({"<20": "<20 ng/puff"})
        if set(codes) - MARKERS:
            raise ValueError(f"Unrecognized marker for {t}")
        display.loc[codes.index, t] = codes
    if not display.loc[rankin, "acrolein"].isna().all():
        raise ValueError("Check Rankin Table 2 for a separate acrolein result")
    display.loc[rankin, "acrolein"] = "Combined only"
    for t in CARBON:
        values = d.loc[harris, "condition_id"].map(groups[t])
        below = values.isin(["BLOD", "BLOQ"])
        if values.isna().any() or not below.equals(d.loc[harris, t].isna()):
            raise ValueError(f"Review group and individual coverage for {t}")
        display.loc[values.index[below], t] = "Group " + values[below]
    return display.where(display.notna(), MISSING), expected


def supplementary(review, added):
    """One numeric entry per available supplementary field, without sparse columns."""
    fields = [review.loc[mask, ["source_id", field]].rename(columns={field: "value"}).assign(field=field)
              for field, mask in added.items()]
    # Rankin §2.1 gives a device setting and formulation for the two e-cigarettes only.
    mask = review.source_id.eq("rankin2026") & review.device_id.eq("Joyetech eVic VT")
    for field, value in [("device_setting_c", 315), ("ethanol_fraction", 0.05)]:
        fields.append(review.loc[mask, ["source_id"]].assign(field=field, value=value))
    result = pd.concat(fields).reset_index()
    return result[["measurement_id", "source_id", "field", "value"]]


def coverage(review, added):
    rows = []
    for field in TARGETS + PUFF + FIELDS + ["coil_temp_c", "water_fraction"]:
        col = review[field] if field in review else pd.Series(MISSING, index=review.index)
        unavailable = int(col.eq(MISSING).sum())
        marked = int(col.isin(MARKERS).sum())
        group = int(col.isin(["Group BLOD", "Group BLOQ"]).sum())
        rows.append([field, len(col) - marked - group - unavailable,
                     int(added[field].sum()) if field in added else 0, marked, group, unavailable])
    return pd.DataFrame(rows, columns=["field", "available", "of_which_added", "source_marker",
                                       "group_limit", "unavailable"])


def build_tables():
    raw = read_data("expanded_raw.csv")
    review, added = enrich(raw)
    d = raw.reset_index()
    core = KEYS + PUFF + CARBON
    full = d[core].dropna()
    power = d[core + DEVICE].dropna()
    five = d[core + TARGETS[:2]].dropna()
    long = d.melt(id_vars=KEYS, value_vars=TARGETS, var_name="analyte",
                  value_name="yield_ug_per_puff").dropna(subset=["yield_ug_per_puff"])
    counts = d.groupby("source_id")[TARGETS].count()
    counts.insert(0, "records", d.groupby("source_id").size())
    counts["complete_carbonyl"] = full.groupby("source_id").size().reindex(counts.index, fill_value=0)
    ledger = pd.read_csv("docs/data_provenance.csv").set_index("source_id", verify_integrity=True)
    counts["source_url"] = ledger.url
    overview = [
        ("Development data", f"{len(d)} records from {len(counts)} papers. The external studies are excluded."),
        ("All records", "Every development row, including repeated assays, serial puffs and records without a numerical yield."),
        ("Yield units", "Numeric yields in all sheets are µg/puff. Zero is retained only where the input records a numeric zero."),
        ("Observed yields", f"{len(long)} numeric yields across {long.measurement_id.nunique()} records. Each row here is one analyte result."),
        ("Carbonyls", f"{len(full)} rows with three numeric carbonyls plus puff volume, duration, interval and count."),
        ("Power and mix", f"{len(power)} of those rows also have power, resistance, PG and VG fractions."),
        ("All five", f"{len(five)} rows include both NNK and NNN alongside all three carbonyls and puff fields."),
        ("Selection bias", "Complete subsets omit unquantified outcomes and some studies. Use the original benchmark for modelling."),
        ("Overlapping sheets", "Views share measurement IDs. Never append the sheets or treat assay replicates as independent studies."),
        ("Unavailable", "No supported value in the extraction. A field may be unreported, inapplicable or absent from the available table."),
        ("ND or n.d.", "The source gives a nonnumeric code. No numeric yield was assigned."),
        ("BLOD", "Reported below the limit of detection."),
        ("BLOQ or <LOQ", "Reported below the limit of quantification."),
        ("<20 ng/puff", "Upper bound as reported by Chen. Equivalent to <0.020 µg/puff."),
        ("Group BLOD or BLOQ", "The paper flags the condition mean in a normalized table. The individual yield remains unavailable."),
        ("Combined only", "Rankin reports acrolein and acetone together. An acrolein-only yield cannot be recovered."),
        ("Green cells", "Supplementary data in All records. See Recovery for the source and units."),
        ("Supplementary", "Numeric additions by ID. Two Rankin device settings and ethanol fractions appear here only."),
        ("Coverage", "Available counts include additions. Source markers and group limits are separate from numeric yields."),
        ("Coil and water", "No direct coil temperature or water fraction is available. These fields appear only in Coverage."),
        ("Mass variables", "Aerosol mass and ACM are same-assay audit variables. Exclude both from predictors."),
        ("Provenance", "Use measurement_id and locator to find the original record. Papers links to the study or supplement."),
    ]
    recovery = [
        ("gon2014", "nicotine_per_cartridge_mg", "Table 2, EC01–12. Measured mg per cartridge or cartomizer.",
         "https://pmc.ncbi.nlm.nih.gov/articles/PMC4154473/"),
        ("smith2024", "n_replicates", "Methods and Table 4. Each result summarizes five replicates.", ledger.at["smith2024", "url"]),
        ("rankin2026", "n_replicates", "Table 2. Three replicates per product. Acrolein and acetone share a single result.", ledger.at["rankin2026", "url"]),
        ("rankin2026", "device_setting_c", "Section 2.1. Temperature setting of the two e-cigarettes in °C. Actual coil temperature is unknown.", ledger.at["rankin2026", "url"]),
        ("rankin2026", "ethanol_fraction", "Section 2.1. The e-liquids contained 5% ethanol.", ledger.at["rankin2026", "url"]),
        ("martinez2025", "label_nicotine_pct", "Table 1 protocol note. Nominal percentage only. The concentration basis is unknown.",
         ledger.at["martinez2025", "url"]),
        ("uchi2018", "htp_temperature_c", "Table S2. Heated tobacco temperature by product and puff. Keep distinct from coil temperature.",
         ledger.at["uchi2018", "url"]),
        ("harris_market", "nicotine_mg_g", "Table 2. Measured e-liquid nicotine in mg/g. Values repeated across matching assays.",
         "https://doi.org/10.1021/acs.chemrestox.4c00315"),
        ("harris_design", "Group flags", "Table 2. Limits by formulation, concentration and PG to VG ratio.",
         "https://doi.org/10.1021/acs.chemrestox.4c00073"),
        ("harris_market", "Group flags", "Table 4. Limits by product from the ng/mg aerosol panel.",
         "https://doi.org/10.1021/acs.chemrestox.4c00315"),
        ("harris_design", "acm_audit_mg_puff", "Tables S4–S6. Collected aerosol mass in mg/puff.", ledger.at["harris_design", "url"]),
        ("harris_market", "acm_audit_mg_puff", "Tables S12, S13 and S15. Collected aerosol mass in mg/puff.", ledger.at["harris_market", "url"]),
    ]
    frames = {
        "Guide": pd.DataFrame(overview, columns=["Reading the workbook", "Development measurements"]),
        "Carbonyls": full, "Power and mix": power, "All five": five,
        "All records": review.reset_index(), "Observed yields": long, "Supplementary": supplementary(review, added),
        "Coverage": coverage(review, added), "Papers": counts.reset_index(),
        "Recovery": pd.DataFrame(recovery, columns=["source_id", "field", "source_detail", "source_url"]),
    }
    for name, frame in frames.items():
        if frame.isna().any().any() or frame.eq("").any().any():
            raise ValueError(f"Unexpected empty cells in {name}")
    return frames, added


def write_workbook(frames, added, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    book.remove(book.active)
    navy, teal = "173650", "006B67"
    slate = "45596B"
    fills = {c: PatternFill("solid", fgColor=c) for c in
             [navy, teal, "F1F6FA", "EDF0F3", "FFF0CC", "E1F6EE", "F8E3D2"]}
    regular = Font(name="Calibri", size=11, color="203448")
    muted = Font(name="Calibri", size=10, color=slate)
    heading = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    emphasis = Font(name="Calibri", size=11, bold=True, color=teal)
    for title, frame in frames.items():
        ws = book.create_sheet(title)
        ws.sheet_view.showGridLines = False
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.sheet_properties.tabColor = teal if title in {"Guide", "Carbonyls", "Power and mix", "All five"} else navy
        ws.freeze_panes = "B2" if "measurement_id" in frame else "A2"
        ws.append(frame.columns.tolist())
        ws.row_dimensions[1].height = 30
        for cell in ws[1]:
            cell.fill = fills[teal if cell.value in TARGETS or cell.value == "yield_ug_per_puff" else navy]
            cell.font = heading
            cell.alignment = Alignment(vertical="center", indent=1)
        for j, col in enumerate(frame, 1):
            width = min(50, max(15, len(col) + 6, int(frame[col].astype(str).str.len().max()) + 4))
            if title == "Guide":
                width = 29 if j == 1 else 92
            elif col in ("source_detail", "regime_note"):
                width = 68
            elif col == "source_url":
                width = 65
            elif col in TARGETS:
                width = max(20, len(col) + 6)
            ws.column_dimensions[get_column_letter(j)].width = width
        for i, values in enumerate(frame.itertuples(index=False, name=None), 2):
            ws.append(values)
            ws.row_dimensions[i].height = 40 if title in ("Guide", "Recovery", "All records") else 21
            for j, (field, value) in enumerate(zip(frame, values, strict=True), 1):
                cell = ws.cell(i, j)
                cell.font = regular
                cell.alignment = Alignment(vertical="center", wrap_text=isinstance(value, str))
                if i % 2 == 0:
                    cell.fill = fills["F1F6FA"]
                if value == MISSING:
                    cell.fill, cell.font = fills["EDF0F3"], muted
                elif value in MARKERS:
                    cell.fill = fills["FFF0CC"]
                elif value in ("Group BLOQ", "Group BLOD"):
                    cell.fill = fills["F8E3D2"]
                elif title == "All records" and field in added and added[field].at[values[0]]:
                    cell.fill = fills["E1F6EE"]
                elif field == "source_url":
                    cell.hyperlink, cell.font = value, emphasis
                elif title == "Guide" and j == 1:
                    cell.font = emphasis
        if title != "Guide":
            ws.auto_filter.ref = ws.dimensions
    book.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="No sampling is performed.")
    parser.parse_args()
    frames, added = build_tables()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for key, filename in [("Carbonyls", "carbonyl_complete"), ("Power and mix", "power_complete"),
                          ("Observed yields", "observed_yields"), ("Supplementary", "supplementary_fields")]:
        frames[key].to_csv(OUTPUT / f"{filename}.csv", index=False)
    write_workbook(frames, added, OUTPUT / "measurements.xlsx")
    print({key: len(frame) for key, frame in frames.items()})
    print(frames["Coverage"].head(len(TARGETS)).to_string(index=False))


if __name__ == "__main__":
    main()

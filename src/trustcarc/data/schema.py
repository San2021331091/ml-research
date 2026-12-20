"""Measurement contract. Unknown values stay missing through unit conversion."""
import numpy as np
import pandas as pd

TARGETS = ["nnk", "nnn", "formaldehyde", "acetaldehyde", "acrolein"]
NUMERIC = ["power_w", "coil_resistance_ohm", "coil_temp_c", "voltage_v", "pg_fraction",
           "vg_fraction", "nicotine_mg_ml", "water_fraction", "puff_volume_ml",
           "puff_duration_s", "puff_interval_s", "n_puffs"]
CATEGORICAL = ["device_type", "nicotine_form", "flavour_class", "puff_profile"]
IDS = ["device_id", "flavour_id", "source", "source_id", "lab", "year"]
DEVICE_TYPES = {"cig-a-like", "tank", "pod", "HTP", "pouch"}
# Optional measured covariates; their units appear in their names.
OPTIONAL = ["ambient_temp_c", "aerosol_mass_mg_puff", "liquid_loss_mg_puff",
            "density_mg_ml", "coil_age_puffs", "wick_length_mm", "coil_area_mm2",
            "air_inlet_mm2", "humidity_fraction", "liquid_volume_ml"]

def normalize_units(values, units, n_puffs):
    """Convert explicit per-puff or session measurements to µg/puff."""
    units = units.fillna("ug/puff").str.strip().str.replace("µ", "u").str.replace("μ", "u")
    parsed = units.str.extract(r"^(ng|ug|mg)/(puff|session)$")
    if parsed.isna().any(axis=None):
        raise ValueError("Unsupported yield unit. Curate an explicit per-puff conversion.")
    session = parsed[1].eq("session")
    if (session & ~(n_puffs > 0)).any():
        raise ValueError("Session units need a positive puff count")
    return values * parsed[0].map({"ng": .001, "ug": 1., "mg": 1000.}) / n_puffs.where(session, 1.)

def validate(frame, tolerance=.03):
    df = frame.copy()
    required = NUMERIC + CATEGORICAL + IDS + TARGETS
    missing = sorted(set(required) - set(df))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.empty or df[IDS + ["device_type"]].isna().any(axis=None):
        raise ValueError("A measurement needs device, grouping and provenance identifiers")
    if not set(df.device_type) <= DEVICE_TYPES or not set(df.source) <= {"PMTA", "paper"}:
        raise ValueError("Unknown device_type or source")
    for col in NUMERIC + ["year"] + [c for c in OPTIONAL if c in df]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if np.isinf(df[col]).any():
            raise ValueError(f"Nonfinite input: {col}")
        if col.endswith("fraction") and not df[col].dropna().between(0, 1).all():
            raise ValueError(f"Fraction outside [0,1]: {col}")
        if not col.endswith("_c") and (df[col].dropna() < 0).any():
            raise ValueError(f"Negative input: {col}")
    total = df[["pg_fraction", "vg_fraction", "water_fraction"]].sum(axis=1, min_count=3)
    if ((total - 1).abs() > tolerance + 1e-12).any():
        raise ValueError("PG, VG and water fractions must sum to one within tolerance")
    if ((df.n_puffs.dropna() % 1 != 0) | (df.n_puffs.dropna() == 0)).any():
        raise ValueError("n_puffs must be a positive integer")
    for t in TARGETS:
        flag, limit, unit = t+"_censored", t+"_lod", t+"_unit"
        raw = df.get(flag, pd.Series(False, index=df.index)).astype("string").fillna("false").str.lower()
        if not raw.isin(["true", "false", "1", "0"]).all():
            raise ValueError(f"Invalid {flag}")
        df[flag] = raw.isin(["true", "1"])
        units = df.get(unit, pd.Series("ug/puff", index=df.index))
        for col in [t, limit]:
            val = pd.to_numeric(df.get(col, pd.Series(np.nan, index=df.index)), errors="raise")
            if np.isinf(val).any() or (val < 0).any():
                raise ValueError(f"Invalid concentration: {col}")
            df[col] = normalize_units(val, units, df.n_puffs)
        if (df[flag] & df[limit].notna() & ~(df[limit] > 0)).any():
            raise ValueError(f"Positive detection limit needed for {t}")
        df[unit] = "ug/puff"
    return df.reset_index(drop=True)

from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from .schema import TARGETS, validate

def config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))

def target_arrays(frame, policy):
    """Return log observations, left-censor upper limits, and an indicator for likelihood terms."""
    if policy not in {"drop", "lod_half", "likelihood"}:
        raise ValueError("Unknown censor policy")
    y = frame[TARGETS].to_numpy(float, copy=True)
    c = frame[[t+"_censored" for t in TARGETS]].to_numpy(bool)
    lim = frame[[t+"_lod" for t in TARGETS]].to_numpy(float)
    y[c] = np.nan
    if policy == "lod_half":
        y[c] = lim[c] / 2
    return np.log1p(y), np.log1p(lim), c & np.isfinite(lim) & (policy == "likelihood")

def load_real(cfg):
    p = Path(cfg["input"])
    df = pd.read_csv(p)
    if "synthetic" in str(p).lower() or df.astype(str).apply(lambda col: col.str.contains("SYNTHETIC", case=False)).any(axis=None) or ("synthetic" in df and df.synthetic.astype(str).str.lower().isin(["true","1"]).any()):
        raise ValueError("Synthetic fixtures cannot enter research results")
    df = validate(df, cfg["fraction_tolerance"])
    ledger = pd.read_csv(cfg["provenance"])
    if not set(df.source_id) <= set(ledger.loc[ledger.usable.eq("yes"), "source_id"]):
        raise ValueError("Missing verified source")
    if df.measurement_id.isna().any() or df.measurement_id.duplicated().any() or df.locator.isna().any():
        raise ValueError("Row-level identifiers and source locators must be unique and complete")
    df = df[df.extraction_method.isin(["table","text"])].copy()
    y, _, censored = target_arrays(df, cfg["censor_policy"])
    return df[np.isfinite(y).any(1) | censored.any(1)].reset_index(drop=True)

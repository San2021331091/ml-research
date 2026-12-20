"""Guard the raw CSV's missing-value codes and historical measurement identity."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from trustcarc.data.loading import target_arrays
from trustcarc.data.schema import TARGETS, validate

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CURRENT = RAW / "measurements.csv"
ORIGINAL = RAW / "archive" / "measurements_v1.csv"


def test_raw_codes_round_trip_without_changing_observations():
    assert hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() == (
        "15a5f370ed26e2fcb1a5f962a8e2b0b883b36d9f05c132bf32d0facf3ff883d8"
    )
    with CURRENT.open(encoding="utf8", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        assert all(len(row) == len(header) and all(s.strip() for s in row) for row in rows)
    old = pd.read_csv(ORIGINAL, float_precision="round_trip")
    new = pd.read_csv(CURRENT, float_precision="round_trip")
    literal = pd.read_csv(CURRENT, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(literal.eq("NA"), new.isna())
    pd.testing.assert_index_equal(old.columns, new.columns)
    updated = ["puff_volume_ml", "coil_temp_c", "puff_profile", "formaldehyde_lod", "acetaldehyde_lod"]
    unchanged = old.columns.difference(updated + ["regime_note"])
    pd.testing.assert_frame_equal(old[unchanged], new[unchanged], check_exact=True)
    for col in updated:
        known = old[col].notna()
        if known.any():
            pd.testing.assert_series_equal(old.loc[known, col], new.loc[known, col], check_exact=True)
    assert not set(updated).intersection(TARGETS)
    for policy in ("drop", "lod_half", "likelihood"):
        before = target_arrays(validate(old), policy)
        after = target_arrays(validate(new), policy)
        np.testing.assert_equal(before[0], after[0])
        np.testing.assert_equal(before[2], after[2])


def test_recoveries_match_their_protocols():
    raw = pd.read_csv(CURRENT)
    chen = raw[raw.source_id == "chen2021"]
    np.testing.assert_allclose(chen.puff_volume_ml, 460 * chen.puff_duration_s / 60)
    assert chen.set_index("flavour_id").coil_temp_c.dropna().to_dict() == {"PG-VG": 149}
    pods = raw[raw.source_id == "pods2023"]
    assert pods.puff_profile.eq("square").all()
    assert pods.filter(regex="_lod$").isna().all().all()
    rankin = raw[raw.source_id == "rankin2026"]
    assert rankin.formaldehyde_lod.eq(.05).all()
    assert rankin.acetaldehyde_lod.eq(.08).all()
    assert rankin.acrolein.isna().all()

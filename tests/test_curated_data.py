"""Cross-check published views against the authoritative development rows."""
from pathlib import Path

import pandas as pd
import pytest

from trustcarc.data.schema import TARGETS


ROOT = Path(__file__).resolve().parents[1] / "data"
CURATED = ROOT / "curated"
DEV = ROOT / "processed" / "expanded_raw.csv"
pytestmark = pytest.mark.skipif(not DEV.exists(), reason="Build development data before checking its exports")


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def test_complete_exports_are_exact_subsets():
    raw = read(DEV)
    for file in ["carbonyl_complete.csv", "power_complete.csv"]:
        data = read(CURATED / file)
        assert not data.isna().any().any()
        assert data.measurement_id.is_unique
        assert set(TARGETS[2:] + ["n_puffs", "puff_duration_s", "puff_volume_ml", "puff_interval_s"]) <= set(data)
        if file == "power_complete.csv":
            assert {"power_w", "coil_resistance_ohm", "pg_fraction", "vg_fraction"} <= set(data)
        pd.testing.assert_frame_equal(data, raw[data.columns].dropna().reset_index(drop=True), check_exact=True)


def test_observed_csv_preserves_every_numeric_yield():
    expected = read(DEV).set_index("measurement_id")[TARGETS].stack().sort_index()
    long = read(CURATED / "observed_yields.csv")
    assert not long.isna().any().any()
    measured = long.set_index(["measurement_id", "analyte"], verify_integrity=True).yield_ug_per_puff
    pd.testing.assert_series_equal(measured.sort_index(), expected, check_names=False, check_exact=True)


def test_workbook_gaps_and_supplementary_values():
    openpyxl = pytest.importorskip("openpyxl")
    raw = read(DEV).set_index("measurement_id")
    book = openpyxl.load_workbook(CURATED / "measurements.xlsx", read_only=True)
    try:
        for sheet in book:
            for row in sheet.values:
                assert all(cell is not None and str(cell).strip() for cell in row), sheet.title
        rows = book["All records"].values
        display = pd.DataFrame(rows, columns=next(rows)).set_index("measurement_id", verify_integrity=True)
        pd.testing.assert_index_equal(display.index, raw.index)
        for target in TARGETS:
            values = pd.to_numeric(display[target], errors="coerce")
            pd.testing.assert_series_equal(values, raw[target], check_exact=False, rtol=1e-14, atol=0)
        for target in TARGETS[2:]:
            flagged = display[target].isin(["Group BLOQ", "Group BLOD"])
            assert flagged.equals(raw.source_id.str.startswith("harris") & raw[target].isna())
        assert display.loc[raw.source_id.eq("rankin2026"), "acrolein"].eq("Combined only").all()
        assert display.loc[raw.acetaldehyde_reported.eq("<20"), "acetaldehyde"].eq("<20 ng/puff").all()
        extra = read(CURATED / "supplementary_fields.csv")
        assert not extra.isna().any().any()
        assert not extra.duplicated(["measurement_id", "field"]).any()
        assert set(extra.field).isdisjoint(TARGETS)
        for record in extra.itertuples(index=False):
            assert raw.at[record.measurement_id, "source_id"] == record.source_id
            if record.field in display:
                assert display.at[record.measurement_id, record.field] == pytest.approx(record.value)
        assert display.loc["gon2014/T2/T3 EC08", "nicotine_per_cartridge_mg"] == 11
        assert display.loc[raw.condition_id.eq("JUUL mint 5%"), "nicotine_mg_g"].unique().tolist() == [49.8]
        assert display.loc[raw.source_id.eq("smith2024"), "n_replicates"].eq(5).all()
    finally:
        book.close()

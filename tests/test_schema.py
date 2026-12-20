import numpy as np
import pytest
from trustcarc.data.schema import validate
from trustcarc.data.synthetic import fixture, write_fixture

def test_units_and_limits():
    df = fixture(6)
    df["nnk"] = 100.
    df["nnk_unit"] = ["ng/puff","ug/puff","mg/puff","ng/session","µg/session","mg/session"]
    result = validate(df)
    np.testing.assert_allclose(result.nnk, [.1,100,100000,.01,10,10000])
    assert result.nnk_lod.iloc[3] == pytest.approx(.00002)
    df.loc[0, "pg_fraction"] = 2
    with pytest.raises(ValueError, match="Fraction"):
        validate(df)

def test_reject_incompatible_units_and_fixture_location(tmp_path):
    df = fixture()
    df["acrolein_unit"] = "ug/pouch"
    with pytest.raises(ValueError, match="unit"):
        validate(df)
    with pytest.raises(ValueError, match="synthetic"):
        write_fixture(tmp_path, 0)

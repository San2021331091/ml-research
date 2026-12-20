"""Arbitrary independent numbers for software tests. No scientific meaning."""
from pathlib import Path
import numpy as np
import pandas as pd
from .schema import TARGETS

def fixture(n=160, seed=0):
    r = np.random.default_rng(seed)
    i = np.arange(n)
    pg = r.uniform(.2, .8, n)
    df = pd.DataFrame(dict(device_type="pod", device_id=["dev"+str(j%17) for j in i],
        power_w=r.uniform(3, 12, n), coil_resistance_ohm=1., coil_temp_c=r.uniform(30, 60, n),
        voltage_v=3., pg_fraction=pg, vg_fraction=1-pg, water_fraction=0.,
        nicotine_mg_ml=1., nicotine_form="salt", flavour_class=["class"+str(j%6) for j in i],
        flavour_id=["fl"+str(j%13) for j in i], puff_volume_ml=40., puff_duration_s=2.,
        puff_interval_s=30., puff_profile="square", n_puffs=10, year=2020,
        source=np.where(i%2,"paper","PMTA"), source_id=["SYNTHETIC"+str(j%14) for j in i],
        lab=["lab"+str(j%14) for j in i], aerosol_mass_mg_puff=r.uniform(1, 3, n),
        density_mg_ml=1000., synthetic=True))
    df.loc[i%4 == 0, "coil_temp_c"] = np.nan
    for t in TARGETS:
        df[t] = r.lognormal(-1, .5, n)
        df.loc[r.random(n)<.15, t] = np.nan
        df[t+"_lod"] = .2
        df[t+"_censored"] = df[t] < .2
        df.loc[df[t+"_censored"], t] = np.nan
    return df

def write_fixture(directory, seed, n=160):
    base = Path("data/synthetic").resolve()
    dest = Path(directory).resolve()
    if not dest.is_relative_to(base):
        raise ValueError("Use data/synthetic/ for smoke-test fixtures")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"SYNTHETIC_measurements_{seed}.csv"
    fixture(n, seed).to_csv(path, index=False)
    return path

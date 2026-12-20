"""Screening proxies motivated by Talih et al., doi:10.1080/02786826.2016.1257853.
Fits use measured training covariates. Underdetermined proxies remain missing.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

class Physics:
    names=["temp_est_c","energy_j","mass_est_mg","power_per_flow","boiling_index_c",
           "temp_pg","nicotine_input_ug"]
    def __init__(self,cfg):
        self.cfg=cfg

    @staticmethod
    def power(f):
        # P=V²/R, resistive coil model. Chen et al., doi:10.3390/toxics9120345 (operating V/R).
        return f.power_w.fillna(f.voltage_v**2/f.coil_resistance_ohm.where(f.coil_resistance_ohm>0))

    def fit(self,f):
        p=self.power(f)
        self.slope=self.cfg["temp_c_per_w"]
        self.intercept=self.cfg["temp_intercept_c"]
        pair=pd.concat([p.rename("p"),f.coil_temp_c],axis=1).dropna()
        if self.slope is None and pair.p.nunique()>=2:
            model=LinearRegression(positive=True).fit(pair[["p"]],pair.coil_temp_c)
            self.slope,self.intercept=model.coef_[0],model.intercept_
        self.factor=self.cfg["mass_mg_per_j"]
        mass=f.get("liquid_loss_mg_puff",pd.Series(np.nan,index=f.index))
        energy=p*f.puff_duration_s
        if self.factor is None and (mass.notna() & (energy>0)).any():
            self.factor=(mass/energy.where(energy>0)).median()
        return self

    def transform(self,f):
        g=f.copy()
        p=self.power(f)
        g["power_w"]=p
        # Local monotone surrogate motivated by measured coil temperatures, doi:10.1371/journal.pone.0195925.
        est=p*self.slope+self.intercept if self.slope is not None and self.intercept is not None else np.nan
        g["temp_est_c"]=f.coil_temp_c.fillna(est)
        # Energy and mass proxies follow the puff energy budget, Talih et al., doi:10.1080/02786826.2016.1257853.
        g["energy_j"]=p*f.puff_duration_s
        g["mass_est_mg"]=g.energy_j*(self.factor if self.factor is not None else np.nan)
        g["power_per_flow"]=g.energy_j / f.puff_volume_ml.where(f.puff_volume_ml>0)
        # Pure-component index only; real mixtures are nonlinear. doi:10.1038/s41598-021-89685-4.
        g["boiling_index_c"]=(f.pg_fraction*self.cfg["pg_boiling_c"]+f.vg_fraction*self.cfg["vg_boiling_c"])/(f.pg_fraction+f.vg_fraction).replace(0,np.nan)
        g["temp_pg"]=g.temp_est_c*f.pg_fraction
        density=f.get("density_mg_ml",pd.Series(np.nan,index=f.index)).fillna(self.cfg["density_mg_ml"] or np.nan)
        # Unfractionated nicotine inventory in consumed liquid (µg), Talih et al., doi:10.1080/02786826.2016.1257853.
        g["nicotine_input_ug"]=1000*g.mass_est_mg*f.nicotine_mg_ml/density.where(density>0)
        return g

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .schema import NUMERIC, CATEGORICAL, OPTIONAL

class Preprocessor:
    """One fitted representation per training fold. Category zero denotes unknown."""
    def __init__(self, physics=None, use_features=True, *, extra_numeric=(), extra_categories=()):
        self.physics = physics
        self.use_features = use_features
        self.extra_numeric = list(extra_numeric)
        self.extra_categories = list(extra_categories)

    def expanded(self, frame):
        if self.physics is None:
            return frame
        augmented = self.physics.transform(frame)
        if self.use_features:
            return augmented
        return frame

    def fit(self, frame):
        if self.physics is not None:
            self.physics.fit(frame)
        f = self.expanded(frame)
        derived = self.physics.names if self.physics and self.use_features else []
        candidates = NUMERIC + [c for c in OPTIONAL if c not in {"aerosol_mass_mg_puff","liquid_loss_mg_puff"}] + ["puff_index"] + derived
        self.numeric = [c for c in candidates+self.extra_numeric if c in f and f[c].notna().any()]
        self.medians = f[self.numeric].median()
        self.scaler = StandardScaler().fit(f[self.numeric].fillna(self.medians)) if self.numeric else None
        self.categories = [{s:i+1 for i,s in enumerate(sorted(f[c].dropna().astype(str).unique()))} for c in CATEGORICAL+self.extra_categories]
        self.sizes = [1+len(m) for m in self.categories]
        return self

    def transform(self, frame):
        f = self.expanded(frame)
        vals = f.reindex(columns=self.numeric)
        x = self.scaler.transform(vals.fillna(self.medians)) if self.scaler else np.empty((len(f),0))
        x = np.concatenate([x,vals.isna().to_numpy()],axis=1).astype("float32")
        cols = CATEGORICAL + getattr(self, "extra_categories", [])
        cats = np.stack([f[c].map(m).fillna(0).to_numpy("int64") for c,m in zip(cols,self.categories)],axis=1)
        return x,cats

    def tree(self, frame):
        x,c = self.transform(frame)
        return np.column_stack([x]+[np.eye(n,dtype="float32")[c[:,j]] for j,n in enumerate(self.sizes)])

    @property
    def names(self):
        return self.numeric+[s+"_missing" for s in self.numeric]

    @property
    def tree_names(self):
        cols = CATEGORICAL + getattr(self, "extra_categories", [])
        return self.names+[f"{c}={s}" for c,m in zip(cols,self.categories) for s in ["unknown",*m]]

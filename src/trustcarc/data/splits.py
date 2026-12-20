from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split

@dataclass
class Split:
    train: np.ndarray
    tune: np.ndarray
    cal: np.ndarray
    test: np.ndarray

def groups(frame, kind):
    if kind == "random":
        return None
    if kind == "group_source":
        # Connected components prevent a shared lab OR a shared document crossing partitions.
        roots = {}
        def root(key):
            while roots.get(key, key) != key:
                key = roots[key]
            return key
        for source, lab in zip(frame.source_id,frame.lab):
            roots[root(("lab",lab))] = root(("doc",source))
        return np.array([str(root(("doc",s))) for s in frame.source_id])
    col = {"group_device":"device_id","group_flavour":"flavour_id","ood":"flavour_class"}[kind]
    return frame[col].fillna("unreported").astype(str).to_numpy()

def hold(indices, fraction, seed, g, strata):
    if g is None:
        return train_test_split(indices,test_size=fraction,random_state=seed,stratify=strata[indices])
    a,b = next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed).split(indices,groups=g[indices]))
    return indices[a], indices[b]

def folds(frame, kind, seed, n):
    g = groups(frame,kind)
    if g is None:
        cv = StratifiedKFold(n_splits=n,shuffle=True,random_state=seed)
        return list(cv.split(frame,frame.source))
    cv = GroupKFold(n_splits=min(n,len(set(g))),shuffle=True,random_state=seed)
    return list(cv.split(frame,groups=g))

def partitions(frame, kind, seed, cv=0):
    ids = np.arange(len(frame))
    g, strata = groups(frame,kind), frame.source.to_numpy()
    outer = folds(frame,kind,seed,cv) if cv else [hold(ids,.15,seed,g,strata)]
    for pool,test in outer:
        # Random fixed split: train 70%, validation 15% (tuning + calibration), test 15%.
        # Grouped sizes are approximate. Reserve a separate group for each validation use.
        if g is None:
            train,val = hold(pool,.15/.85,seed+1,g,strata)
            tune,cal = hold(val,.5,seed+2,g,strata)
        else:
            rest,cal = hold(pool,.075/.85,seed+1,g,strata)
            train,tune = hold(rest,.075/.775,seed+2,g,strata)
        yield Split(*[np.asarray(x) for x in (train,tune,cal,test)])

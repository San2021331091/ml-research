import numpy as np

def radius(y,mu,sd,level):
    """Per-target split-conformal order statistic. Small samples can require an infinite interval."""
    scores=np.abs(y-mu)/np.maximum(sd,1e-12)
    scores=np.sort(scores[np.isfinite(scores)])
    if not len(scores):
        return np.nan
    k=int(np.ceil((len(scores)+1)*level))
    return scores[k-1] if k<=len(scores) else np.inf

import numpy as np

def decompose(means,variances):
    """Law of total variance on the log1p target scale."""
    ale=variances.mean(0)
    epi=means.var(0)
    return dict(mu=means.mean(0),aleatoric_sd=np.sqrt(ale),epistemic_sd=np.sqrt(epi),total_sd=np.sqrt(ale+epi))

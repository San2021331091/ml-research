import numpy as np
import pytest
import torch
from trustcarc.uncertainty.heteroscedastic import masked_nll
from trustcarc.uncertainty.ensemble import decompose
from trustcarc.uncertainty.conformal import radius
from trustcarc.uncertainty.calibration import assess

def test_masked_gradients():
    m=torch.zeros(2,2,requires_grad=True)
    v=torch.zeros_like(m,requires_grad=True)
    y=torch.tensor([[1.,float("nan")],[float("nan"),2.]])
    masked_nll(m,v,y,y,torch.zeros_like(m,dtype=torch.bool)).backward()
    assert torch.equal(m.grad[y.isnan()],torch.zeros(2)) and torch.equal(v.grad[y.isnan()],torch.zeros(2))

def test_variance_and_intervals():
    d=decompose(np.array([0.,2.]),np.array([4.,4.]))
    assert d["total_sd"]**2==pytest.approx(5)
    y=np.zeros(12)
    metrics,cov=assess(y,y,y+1,(y,y,y+1))
    assert cov==[1.]*9 and metrics["ece"]==pytest.approx(.5) and metrics["picp90"]==1
    assert metrics["log_width90"]==pytest.approx(3.289707,rel=1e-5)
    assert metrics["nll"]==pytest.approx(np.log(2*np.pi)/2)
    r=np.random.default_rng(3)
    c=r.normal(size=2000)
    q=radius(c,c*0,c*0+1,.9)
    assert .87 < np.mean(np.abs(r.normal(size=5000))<=q) < .93
    assert radius(np.ones(3),np.zeros(3),np.ones(3),.9)==np.inf

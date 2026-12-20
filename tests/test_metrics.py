import numpy as np
import pytest
from trustcarc.evaluation.metrics import point,on_scales,selective

def test_point():
    y=np.array([0.,2.,np.nan])
    m=np.array([1.,2.,100.])
    p=point(y,m)
    assert p["n"]==2 and p["mae"]==.5 and p["r2"]==.5
    assert p["rmse"]==pytest.approx(2**-.5)
    assert on_scales(np.log1p(y),np.log1p(m))["original"]["mae"]==pytest.approx(.5)
    curve,auc=selective(y,m,np.array([1.,0.,0.]),.5)
    assert auc==1 and curve[.5]==0

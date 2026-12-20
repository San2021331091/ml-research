from time import monotonic
import numpy as np
import torch
from trustcarc.data.loading import config
from trustcarc.data.preprocessing import Preprocessor
from trustcarc.data.schema import validate
from trustcarc.data.synthetic import fixture
from trustcarc.data.splits import partitions
from trustcarc.physics.features import Physics
from trustcarc.physics.constraints import hinge,violation_rates
from trustcarc.training.train import fit,tensor_x
from trustcarc.uncertainty.mc_dropout import draws
from trustcarc.uncertainty.ensemble import decompose

def test_priors():
    a=torch.tensor([0.,1.])
    assert hinge(a,a+1).sum()==0 and hinge(a,a-1).sum()==2
    assert violation_rates({"toy":a})["toy"]==(.5,2)

def test_e2e_cpu():
    start=monotonic()
    torch.set_num_threads(1)
    f=validate(fixture())
    s=next(partitions(f,"group_device",0))
    p=Preprocessor(Physics(config("configs/data.yaml")["physics"])).fit(f.iloc[s.train])
    cfg=config("configs/trust.yaml")|{"epochs":2,"learning_rates":[.001]}
    model=fit(p,f.iloc[s.train],f.iloc[s.tune],list(range(5)),cfg,"lod_half",0)
    d=decompose(*draws(model,*tensor_x(p,f.iloc[s.test]),3,0))
    assert d["mu"].shape==(len(s.test),5) and np.isfinite(d["total_sd"]).all()
    assert monotonic()-start<120

import numpy as np
import pytest
from trustcarc.data.schema import validate
from trustcarc.data.loading import target_arrays
from trustcarc.data.synthetic import fixture
from trustcarc.data.splits import partitions
from trustcarc.data.preprocessing import Preprocessor

@pytest.mark.parametrize("kind,cols",[("group_device",["device_id"]),("group_flavour",["flavour_id"]),("group_source",["lab","source_id"])])
def test_disjoint(kind,cols):
    f = fixture()
    f.loc[f.lab.eq("lab1"),"source_id"]="SYNTHETIC0"
    for cv in [0,3]:
        for s in partitions(f,kind,5,cv):
            for col in cols:
                seen=set()
                for ids in vars(s).values():
                    v=set(f[col].iloc[ids])
                    assert v.isdisjoint(seen)
                    seen.update(v)

def test_train_only_preprocessing():
    f=fixture()
    f.loc[0,"power_w"]=np.nan
    p=Preprocessor().fit(f.iloc[:50])
    val=f.iloc[50:].copy()
    val["power_w"]=1e6
    val["device_type"]="unseen"
    a,c=p.transform(val)
    assert p.medians.power_w == f.power_w.iloc[:50].median()
    assert p.scaler.mean_[0] < 12 and a[0,0] > 100 and c[0,0]==0

def test_censor_policies():
    f=validate(fixture())
    f.loc[0,["nnk","nnk_lod","nnk_censored"]]=[np.nan,.4,True]
    assert np.expm1(target_arrays(f,"lod_half")[0][0,0]) == pytest.approx(.2)
    assert np.isnan(target_arrays(f,"drop")[0][0,0])
    assert target_arrays(f,"likelihood")[2][0,0]

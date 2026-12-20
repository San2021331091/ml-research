"""Mathematical and validation invariants of the transfer experiment."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("catboost")
from trustcarc.models.transfer import covariance_blocks, marginal_loss, TransferNet
from trustcarc.evaluation import transfer as ev
from trustcarc.data.synthetic import fixture


def test_lab_protocol_device_effects_and_missing_likelihood():
    meta=pd.DataFrame(dict(lab=["a","a","a","b"],source_id=["s","s","t","u"],
                           protocol=["p","p","p","p"],device_id=["1","2","1","1"]))
    b=covariance_blocks(meta)
    assert b[:,0,1].tolist()==[1,1,0]
    assert b[:,0,2].tolist()==[1,0,0]
    assert b[:,0,3].tolist()==[0,0,0]
    y=torch.tensor([[1.],[2.],[float("nan")],[4.]])
    mu=torch.zeros_like(y,requires_grad=True)
    noise=torch.full_like(y,.2)
    v=torch.tensor([[.4,.3,.1]],requires_grad=True)
    loss=marginal_loss(mu,noise,y,b,v)
    mat=np.array([[1,.7,0],[.7,1,0],[0,0,1]])
    r=np.array([1,2,4])
    expected=(np.linalg.slogdet(mat)[1]+r@np.linalg.solve(mat,r))/6
    assert loss.item()==pytest.approx(expected,abs=1e-5)
    loss.backward()
    assert torch.isfinite(v.grad).all() and mu.grad[2].item()==0
    with pytest.raises(ValueError,match="No observed"):
        marginal_loss(mu,noise,torch.full_like(y,float("nan")))


@pytest.mark.parametrize("transformer,random",[(True,False),(False,False),(False,True)])
def test_network_shapes_and_variances(transformer,random):
    net=TransferNet(4,3,16,hierarchical=random,transformer=transformer)
    mu,var=net(torch.ones((5,4)))
    assert mu.shape==var.shape==(5,3)
    assert (mu>=0).all() and (var>0).all()
    if random:
        assert (net.effects()>0).all()
    else:
        assert net.effects() is None


@pytest.mark.parametrize("field",["lab","source_id","measurement_id"])
def test_leakage_guards(field):
    a=pd.DataFrame(dict(lab=["A"],source_id=["AA"],measurement_id=["AA/1"]))
    b=pd.DataFrame(dict(lab=["B"],source_id=["BB"],measurement_id=["BB/1"]))
    ev.check_separation(a,b)
    b[field]=a[field]
    with pytest.raises(ValueError,match=field):
        ev.check_separation(a,b)


def test_external_locked_path_never_selects(monkeypatch,tmp_path):
    def forbidden(*args,**kwargs):
        pytest.fail("Tuning called during external evaluation")
    monkeypatch.setattr(ev,"select",forbidden)
    monkeypatch.setattr(ev,"validation_data",forbidden)
    data=fixture().assign(protocol="p",block_stage=None)
    data["measurement_id"]=[f"SYNTHETIC{i}" for i in range(len(data))]
    train=data.iloc[:60].copy()
    test=data.iloc[60:].copy().assign(lab="new",source_id="new",block_stage="unseen")
    cfg=dict(targets=["formaldehyde","acetaldehyde","acrolein"],step_w=1.,
             candidates={"Ridge":[{"alpha":1.}]},seed_count=1)
    locked={"Ridge":{"best":0,"params":{"alpha":1.}}}
    ev.fold(train,test,cfg,0,tmp_path,locked=locked)
    audit=json.loads((tmp_path/"audit.json").read_text())
    assert audit["settings"]==locked
    assert audit["support"]["test_labs"]==["new"]
    assert len(pd.read_csv(tmp_path/"predictions.csv"))==3*len(test)


def test_power_checks_preserve_conditions_and_cap():
    d=fixture().assign(protocol="p",block_stage=None,device_type="tank")
    d["power_w"]=np.linspace(5,20,len(d))
    prep=ev.prepare(d)
    lo,hi=ev.power_pair(prep,d.iloc[[0,-1]],1,20)
    assert len(lo)==len(hi)==1
    assert hi[0,prep.numeric.index("power_w")]>lo[0,prep.numeric.index("power_w")]
    assert ev.power_pair(prep,d.assign(device_type="HTP"),1,20) is None


@pytest.mark.skipif(not Path("results/transfer/external/audit.json").exists(),reason="No saved run")
def test_benchmark_integrity():
    root=Path("results/transfer")
    lock=json.loads((root/"frozen.json").read_text())
    cfg=lock["config"]
    labs=set()
    for folder in sorted(root.glob("fold_*"))+[root/"external"]:
        audit=json.loads((folder/"audit.json").read_text())
        support=audit["support"]
        assert set(support["test_labs"]).isdisjoint(labs)
        labs.update(support["test_labs"])
        for k in ["labs","sources"]:
            assert set(support["train_"+k]).isdisjoint(support["test_"+k])
        if folder.name=="external":
            assert audit["settings"]==lock["settings"]
        p=pd.read_csv(folder/"predictions.csv")
        assert len(p)==support["test_n"]*len(cfg["targets"])*len(cfg["candidates"])*cfg["seed_count"]
        assert not p.duplicated(["measurement_id","model","target","seed"]).any()
        assert np.isfinite(p.log_pred).all()
        assert set(p.model)==set(cfg["candidates"])
        assert (p.log_var.dropna()>0).all()


@pytest.mark.skipif(not Path("data/processed/expanded.csv").exists(),reason="Cohorts not built")
def test_enlarged_cohort_has_no_external_or_audit_features():
    cfg=ev.config("configs/transfer.yaml")
    raw=ev.read_cohort(dict(cfg,development="data/processed/expanded_raw.csv"),"development")
    means=ev.read_cohort(dict(cfg,development="data/processed/expanded.csv"),"development")
    test=ev.read_cohort(cfg,"external")
    ev.check_separation(raw,test)
    ev.check_separation(means,test)
    added=raw.dropna(subset=["condition_id"])
    assert added.lab.nunique()==1
    assert added.groupby(["source_id","condition_id"]).size().eq(6).all()
    assert not {"acm_audit_mg_puff","assay_ordinal","formaldehyde_reported_ng_mg"} & set(raw)
    pre=ev.prepare(raw)
    assert all(c not in pre.numeric for c in ["aerosol_mass_mg_puff","liquid_loss_mg_puff",*cfg["targets"]])
    assert np.isfinite(ev.design(pre,test)).all()
    key=["source_id","condition_id"]
    expected=added.groupby(key)[cfg["targets"]].mean()
    actual=means.dropna(subset=["condition_id"]).set_index(key)[cfg["targets"]].sort_index()
    pd.testing.assert_frame_equal(expected,actual)


def test_review_uses_unique_records_and_decisions():
    root=Path("docs/review")
    q=json.loads((root/"search.json").read_text())
    df=pd.read_csv(root/"screened.csv",dtype={"pmid":str})
    assert df.pmid.is_unique and len(df)==q["unique"]
    ids=set().union(*(set(group["pmids"]) for group in q["queries"].values()))
    assert ids==set(df.pmid)
    assert not df.query("method_flag").reason.isna().any()


@pytest.mark.skipif(not Path("results/transfer/physical/paired_temperature_yield.csv").exists(),
                    reason="Physical evidence not yet extracted")
def test_matched_thermal_measurements():
    q=pd.read_csv("results/transfer/physical/paired_temperature_yield.csv")
    assert q.locator.is_unique
    assert np.allclose(q.coil_temp_c*1.8+32,q.coil_temp_f)
    assert q.query("series==1").puff_duration_s.nunique()==1
    assert q.query("series==1").pg_fraction.nunique()==1
    assert q.query("series==2").coil_temp_f.nunique()==1
    assert q.query("series==3").puff_duration_s.nunique()==3

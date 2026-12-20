"""Exact interventional TreeSHAP with a finite empirical training background.
Lundberg et al., doi:10.1038/s42256-019-0138-9. For each leaf, conditioning on
one background row reduces reachability to a conjunction over distinct features.
A required feature adds Beta(p,n+1), a forbidden one subtracts Beta(p+1,n)
in the Shapley permutation average. Bias is the mean background prediction.
"""
import json
import numpy as np
from scipy.special import beta
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor

def sklearn_paths(tree,node=0,path=()):
    left=tree.children_left[node]
    if left<0:
        yield path,tree.value[node].item()
        return
    k=tree.feature[node]
    cut=tree.threshold[node]
    yield from sklearn_paths(tree,left,path+((k,cut,True,False),))
    yield from sklearn_paths(tree,tree.children_right[node],path+((k,cut,False,False),))

def xgb_paths(node,path=()):
    if "leaf" in node:
        yield path,node["leaf"]
        return
    k=int(node["split"].removeprefix("f"))
    for child in node["children"]:
        left=child["nodeid"]==node["yes"]
        yield from xgb_paths(child,path+((k,np.float32(node["split_condition"]),left,True),))

def leaves(model):
    if isinstance(model,RandomForestRegressor):
        for tree in model.estimators_:
            for path,val in sklearn_paths(tree.tree_):
                yield path,val/len(model.estimators_)
    elif isinstance(model,GradientBoostingRegressor):
        for tree in model.estimators_.ravel():
            for path,val in sklearn_paths(tree.tree_):
                yield path,val*model.learning_rate
    else:
        for tree in model.get_booster().get_dump(dump_format="json"):
            yield from xgb_paths(json.loads(tree))

def python_tree(model,bg,x):
    bg,x=np.asarray(bg,dtype=np.float32),np.asarray(x,dtype=np.float32)
    xx=np.vstack([x,bg])
    ans=np.zeros_like(x,dtype=float)
    size=x.shape[1]+1
    a,b=np.indices((size,size))
    pos=beta(np.maximum(1,a),b+1)
    neg=beta(a+1,np.maximum(1,b))
    for path,val in leaves(model):
        conditions={}
        for k,cut,left,strict in path:
            gate=(xx[:,k]<cut) if strict else (xx[:,k].astype(float)<=cut)
            conditions[k]=conditions.get(k,True)&(gate if left else ~gate)
        if not conditions:
            continue
        passed=np.stack(list(conditions.values()),axis=-1)
        fg=passed[:len(x),None,:]
        back=passed[None,len(x):,:]
        valid=(fg|back).all(-1)
        if not valid.any():
            continue
        plus=fg & ~back
        minus=~fg & back
        p,n=plus.sum(-1),minus.sum(-1)
        weights=valid*val/len(bg)
        for j,k in enumerate(conditions):
            ans[:,k]+=((plus[:,:,j]*pos[p,n]-minus[:,:,j]*neg[p,n])*weights).sum(1)
    base=float(np.mean(model.predict(bg)))
    np.testing.assert_allclose(ans.sum(1)+base,model.predict(x),rtol=2e-5,atol=1e-6)
    return ans,base

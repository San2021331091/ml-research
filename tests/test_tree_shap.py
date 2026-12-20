import numpy as np
from sklearn.ensemble import RandomForestRegressor
from trustcarc.explain.tree_shap import python_tree

def test_two_feature_shapley_definition():
    b=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=float)
    m=RandomForestRegressor(n_estimators=1,bootstrap=False,random_state=1).fit(b,[1,2,0,5])
    v,base=python_tree(m,b,b)
    for i,x in enumerate(b):
        a=b.copy(); a[:,0]=x[0]
        c=b.copy(); c[:,1]=x[1]
        expected=.5*(m.predict(a).mean()-base+m.predict(x[None])[0]-m.predict(c).mean())
        np.testing.assert_allclose(v[i,0],expected)

"""Which attribute does each library pick when two samples are separated equally well by all attributes?"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import fugaxml.regressor as rr
from fugaxml.stream import NumpyStream as RS
rng=np.random.default_rng(0)
X=rng.uniform(size=(2,5)); y=np.array([1.0,0.0])
for rs in [1234,1,2,3]:
    t=DecisionTreeRegressor(random_state=rs).fit(X,y); print("sklearn random_state",rs,"feature",t.tree_.feature[0])

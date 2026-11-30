"""With one attribute there are no ties between attributes: the port must match the patched CapyMOA."""
import sys; sys.path.insert(0,"results")
import numpy as np
from shrubs_reference import FixedShrubsRegressor
from capymoa.stream import NumpyStream
from capymoa.evaluation import prequential_evaluation
import fugaxml.regressor as rr
from fugaxml.stream import NumpyStream as RS
from fugaxml.evaluation import prequential_evaluation as rp
rng=np.random.default_rng(0); n=3000
for name, X, y in [("sin", rng.uniform(-3,3,size=(n,1)), None), ("step", rng.uniform(size=(n,1)), None)]:
    y = np.sin(2*X[:,0])*5 + rng.normal(size=n)*0.3 if name=="sin" else np.where(X[:,0]>0.5, 4.0, 1.0)+rng.normal(size=n)*0.1
    s=NumpyStream(X,y,target_type="numeric"); r=prequential_evaluation(s, FixedShrubsRegressor(s.get_schema()), store_predictions=True)
    s2=RS(X,y,target_type="numeric"); o=rp(s2, rr.ShrubsRegressor(s2.get_schema()), store_predictions=True)
    pr=np.array(r.predictions(),float); po=np.array(o.predictions(),float); d=np.abs(pr-po); tol=1e-5*np.maximum(1,np.abs(pr))
    print(name, "rmse ref",r.cumulative.rmse(),"ours",o.cumulative.rmse(),"equal share",np.mean(d<=tol),"first diff",np.argmax(d>tol) if (d>tol).any() else -1, "max",d.max())

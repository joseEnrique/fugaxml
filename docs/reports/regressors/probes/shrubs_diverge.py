import sys; sys.path.insert(0,"results")
import numpy as np, streams
from shrubs_reference import FixedShrubsRegressor
from capymoa.stream import NumpyStream
import fugaxml.regressor as rr
from fugaxml.stream import NumpyStream as RS
from sklearn.tree import export_text
X,y=streams.get("abrupt")
s=NumpyStream(X,y,target_type="numeric"); m=FixedShrubsRegressor(s.get_schema())
s2=RS(X,y,target_type="numeric"); o=rr.ShrubsRegressor(s2.get_schema())
for t in range(4):
    i=s.next_instance(); j=s2.next_instance()
    print(t, "y",i.y_value, "ref",m.predict(i),"ours",o.predict(j))
    m.train(i); o.train(j); print("   ref w", m.estimator_weights_)
for e in m.estimators_:
    print(export_text(e) if hasattr(e,"tree_") else e)
print(X[:4])

"""Shapes inside CapyMOA's ShrubsRegressor gradient step (patched reference)."""
import sys; sys.path.insert(0,"results")
import numpy as np, streams
from shrubs_reference import FixedShrubsRegressor
from capymoa.stream import NumpyStream
X,y=streams.get("abrupt")
s=NumpyStream(X,y,target_type="numeric"); m=FixedShrubsRegressor(s.get_schema())
for t in range(5): m.train(s.next_instance())
data=m.buffer_data[:m.current_index]; target=m.buffer_target[:m.current_index]
ap=m._individual_proba(data)
out=np.array([w*p for w,p in zip(ap,m.estimator_weights_)]).sum(axis=0)
print("all_proba",ap.shape,"output",out.shape,"target",target.shape,"loss_deriv",(2*(out-target)).shape, "product", (ap*(2*(out-target))).shape)

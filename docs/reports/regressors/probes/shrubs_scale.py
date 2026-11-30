"""Is Shrubs (CapyMOA code, three defects patched) sensitive to the scale of the target?
Runs the same stream with y and with y / c (predictions scaled back)."""
import sys; sys.path.insert(0,"results")
import numpy as np, streams
from shrubs_reference import FixedShrubsRegressor
from capymoa.stream import NumpyStream
from capymoa.evaluation import prequential_evaluation
for name in ["linear","friedman","nonlinear","abrupt"]:
    X,y=streams.get(name); X,y=X[:3000],y[:3000]
    for c in [1.0, y.std(), 10*y.std()]:
        s=NumpyStream(X,y/c,target_type="numeric"); r=prequential_evaluation(s, FixedShrubsRegressor(s.get_schema()), store_predictions=True)
        p=np.array(r.predictions(),float)*c
        print(name, "scale 1/%g"%c, "rmse", np.sqrt(np.mean((p-y)**2)), "std y", y.std())

"""Our ShrubsRegressor (weights optimised on min-max scaled targets) on the eight streams."""
import sys; sys.path.insert(0,"results")
import numpy as np, streams
import fugaxml.regressor as rr
from fugaxml.stream import NumpyStream as RS
from fugaxml.evaluation import prequential_evaluation as rp
for name in streams.ALL:
    X,y=streams.get(name)
    s=RS(X,y,target_type="numeric"); r=rp(s, rr.ShrubsRegressor(s.get_schema()))
    print(name, f"rmse {r.cumulative.rmse():.3f} r2 {r.cumulative.r2():.3f}", flush=True)

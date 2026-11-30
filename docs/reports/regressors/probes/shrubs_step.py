import sys; sys.path.insert(0,"results")
import numpy as np
from shrubs_reference import FixedShrubsRegressor
from capymoa.regressor import ShrubsRegressor
from capymoa.stream import NumpyStream
from capymoa.evaluation import prequential_evaluation
import fugaxml.regressor as rr
from fugaxml.stream import NumpyStream as RS
from fugaxml.evaluation import prequential_evaluation as rp
rng=np.random.default_rng(1); X=rng.uniform(size=(3000,2)); y=np.where(X[:,0]>0.5,10.5,-3.25)
for cls in (ShrubsRegressor, FixedShrubsRegressor):
    s=NumpyStream(X,y,target_type="numeric"); r=prequential_evaluation(s, cls(s.get_schema(), l_ensemble_reg=8), store_predictions=True)
    p=np.array(r.predictions(),dtype=float); print(cls.__name__, "MAE last1000", np.mean(np.abs(p[2000:]-y[2000:])))
s=NumpyStream(X,y,target_type="numeric"); m=FixedShrubsRegressor(s.get_schema(), l_ensemble_reg=8)
for t in range(300):
    i=s.next_instance()
    if t>290: print(t, m.predict(i), i.y_value, len(m.estimators_), np.round(m.estimator_weights_,3))
    m.train(i)

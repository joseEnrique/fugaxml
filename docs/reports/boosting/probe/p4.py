import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.classifier import StochasticGradientTree as C
rng=np.random.default_rng(0)
X=rng.uniform(size=(3000,2)); y=(X[:,0]>0.5).astype(int)
s=NumpyStream(X,y,target_type="categorical")
m=C(s.get_schema(), warm_start=10, grace_period=5)
ml=m.moa_learner
for i in range(40):
    inst=s.next_instance()
    p=m.predict_proba(inst)
    m.train(inst)
    r=node(get(ml,"root"))
    print(i, y[i], p, int(get(ml,"numObservations")), r["values"], r["att"], r["thr"], None if r["total"] is None else (r["total"]["n"], np.round(r["total"]["g"],3), r["children"] is not None))

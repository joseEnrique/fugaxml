import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.regressor import StochasticGradientTree as R
rng=np.random.default_rng(0)
X=rng.uniform(size=(400,2)); y=10+X[:,0]
s=NumpyStream(X,y,target_type="numeric")
m=R(s.get_schema(), warm_start=10, grace_period=20)
ml=m.moa_learner
for i in range(400):
    inst=s.next_instance(); m.train(inst)
    r=node(get(ml,"root"))
    if r["children"] is not None: print(i, r["att"], r["thr"], [c["values"] for c in r["children"]], r["total"]["n"], r["total"]["g"], r["total"]["h"]); break
print(m.predict(inst))

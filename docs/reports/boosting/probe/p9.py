import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.classifier import StochasticGradientTree as C
rng=np.random.default_rng(1)
N=400
X=rng.uniform(size=(N,2)); X[300:,1]*=5; y=((X[:,0]>0.5)^(rng.uniform(size=N)<0.2)).astype(int)
s=NumpyStream(X,y,target_type="categorical")
m=C(s.get_schema(), warm_start=100, grace_period=50)
ml=m.moa_learner
for i in range(N): m.train(s.next_instance())
print([(float(get(dz,"min")),float(get(dz,"max"))) for dz in get(ml,"discretizers")[:2]], X[:100].min(0), X[:100].max(0), X[:101].max(0), X.max(0))
r=node(get(ml,"root")); print(r["values"], [c["values"] for c in r["children"]], r["total"]["n"])

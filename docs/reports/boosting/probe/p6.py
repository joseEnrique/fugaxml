import sys; sys.path.insert(0,sys.path[0])
from h import *
import json
from capymoa.classifier import StochasticGradientTree as C
rng=np.random.default_rng(0)
X=rng.uniform(size=(3000,2)); y=(X[:,0]>0.5).astype(int)
s=NumpyStream(X,y,target_type="categorical")
m=C(s.get_schema(), warm_start=100, grace_period=50)
ml=m.moa_learner
prev=None; events=[]
for i in range(1500):
    inst=s.next_instance()
    r=get(ml,"root")
    before=None if r is None else node(r,True)
    bs=None
    if r is not None and get(r,"children") is None and get(r,"totalStats") is not None:
        bs=split(r.findBestSplit())
    m.train(inst)
    r=get(ml,"root"); d=node(r)
    sig=json.dumps([d["values"],d["att"],d["thr"], d["children"] is not None])
    if sig!=prev:
        events.append(dict(i=i,before=before,after=node(r,True),best=bs)); prev=sig
        print(i, sig[:200])
print("disc", get(ml,"discretizers"))
json.dump(events,open("ev6.json","w"))

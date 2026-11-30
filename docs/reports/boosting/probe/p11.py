import sys; sys.path.insert(0,sys.path[0])
from h import *
import json
from capymoa.classifier import StochasticGradientTree as C
rng=np.random.default_rng(1)
N=6000
X=rng.uniform(size=(N,3)); y=np.where(np.arange(N)<2000, X[:,0]>0.5, X[:,1]>0.3).astype(int)
s=NumpyStream(X,y,target_type="categorical")
m=C(s.get_schema(), warm_start=100, grace_period=50)
ml=m.moa_learner; prev=None
for i in range(N):
    r=get(ml,"root")
    bs=None; bef=None
    if r is not None and get(r,"children") is not None:
        bs=split(r.findBestSplit()); bef=node(r)
    m.train(s.next_instance())
    r=get(ml,"root"); d=node(r)
    sig=(d["att"],d["thr"],id(get(r,"children")), str([c["values"] for c in d["children"]]) if d["children"] else None)
    sig=(d["att"],d["thr"], str([c["values"] for c in d["children"]]) if d["children"] else None)
    if sig!=prev:
        print(i, "n",d["total"] and d["total"]["n"], sig, "BEST", bs and {k:(round(v,4) if isinstance(v,float) else v) for k,v in bs.items() if k!="dv"}, bs and np.round(bs["dv"],3).tolist(), "childn", bef and [c["total"] and c["total"]["n"] for c in bef["children"]])
        prev=sig

import sys; sys.path.insert(0,sys.path[0])
from h import *
import json
from capymoa.classifier import StochasticGradientTree as C
rng=np.random.default_rng(0)
X=rng.uniform(size=(3000,2)); y=(X[:,0]>0.5).astype(int)
s=NumpyStream(X,y,target_type="categorical")
m=C(s.get_schema(), warm_start=100, grace_period=50)
ml=m.moa_learner
prev=None
for i in range(1200):
    inst=s.next_instance()
    m.train(inst)
    r=get(ml,"root")
    if r is None: continue
    d=node(r)
    sig=json.dumps([d["values"],d["att"],d["thr"], d["children"] is not None])
    if sig!=prev:
        print(i, sig, d["total"]["n"] if d["total"] else None); prev=sig
    if i==148 or i==149:
        dd=node(r,full=True); t=dd["total"]; print("TOTAL",i, t)
        print([(get(r,"attributeStats") is None)])
        sp=r.findBestSplit()
        print("SPLIT", sp and dict(att=get(sp,"attributeIndex"),thr=get(sp,"threshold"),nom=get(sp,"isNominal"),dl=get(sp,"deltaLoss"),dlv=get(sp,"deltaLossVar"),dv=[list(x) for x in get(sp,"deltaValues")],bl=get(sp,"baselineLoss"),bv=get(sp,"baselineVar")))
        json.dump(dd, open(f"node{i}.json","w"))
print([ (get(d,"min"),get(d,"max")) for d in get(ml,"discretizers")], X[:100].min(0), X[:100].max(0), X[:101].max(0))

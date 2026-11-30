import sys; sys.path.insert(0,sys.path[0])
from h import *
import json
from capymoa.classifier import StochasticGradientTree as C
from scipy import stats as st
seed=int(sys.argv[1]); conf=float(sys.argv[2])
rng=np.random.default_rng(seed)
N=6000
X=rng.uniform(size=(N,3)); y=np.where(np.arange(N)<800, X[:,0]>0.5, X[:,1]>0.3).astype(int)
y^= (rng.uniform(size=N)<0.1)
s=NumpyStream(X,y,target_type="categorical")
m=C(s.get_schema(), warm_start=100, grace_period=1, confidence=conf)
ml=m.moa_learner; prev=None; hist=[]
for i in range(N):
    r=get(ml,"root")
    m.train(s.next_instance())
    r=get(ml,"root"); d=node(r)
    sig=(d["att"],d["thr"])
    if d["children"] is not None and get(r,"totalStats") is not None:
        bs=split(r.findBestSplit()); hist.append((d["total"]["n"],bs))
    if sig!=prev:
        print(i, "n",d["total"] and d["total"]["n"], sig, "after childn", d["children"] and [c["total"] and c["total"]["n"] for c in d["children"]])
        for n,b in hist[-4:-1]:
            dd=b["dl"]-b["bl"]
            print("   ", n, b["att"],b["thr"], "dl",b["dl"],"dlv",b["dlv"],"bl",b["bl"],"bv",b["bv"], "pnorm(sum var)", st.norm.cdf(dd/np.sqrt((b["dlv"]+b["bv"])/n)))
        prev=sig
        if len([1 for _ in hist])>0 and d["att"]==1: 
            json.dump(node(r,True),open("root12.json","w")); break

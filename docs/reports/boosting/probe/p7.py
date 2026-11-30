import sys; sys.path.insert(0,sys.path[0])
from h import *
import json
from capymoa.classifier import StochasticGradientTree as C
rng=np.random.default_rng(1)
N=int(sys.argv[2]) if len(sys.argv)>2 else 3000
X=rng.uniform(size=(N,2)); y=((X[:,0]>0.5)^(rng.uniform(size=N)<0.2)).astype(int)
s=NumpyStream(X,y,target_type="categorical")
m=C(s.get_schema(), warm_start=100, grace_period=50)
ml=m.moa_learner
events=[]
for i in range(N):
    inst=s.next_instance()
    r=get(ml,"root"); leaf=None
    if r is not None:
        leaf=r.findLeaf(inst.java_instance.getData())
        before=node(leaf,True)
        bs=split(leaf.findBestSplit()) if get(leaf,"totalStats") is not None and int(get(get(leaf,"totalStats"),"count"))>0 else None
    m.train(inst)
    if leaf is not None:
        after=node(leaf,True)
        if after["values"]!=before["values"] or after["children"] is not None or (after["total"] and before["total"] and after["total"]["n"]<before["total"]["n"]):
            events.append(dict(i=i,before=before,after=after,best=bs))
json.dump(events,open(sys.argv[1],"w"))
print(len(events))

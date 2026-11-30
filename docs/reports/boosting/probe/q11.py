import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.classifier import StreamingGradientBoostedTrees as S
from capymoa.stream import stream_from_file
from math import comb
for nf in [3,4,5,6,8,10,12,15,20,25,30]:
    X=np.random.default_rng(0).normal(size=(20,nf)); y=np.arange(20)%2
    s=NumpyStream(X,y,target_type="categorical")
    m=S(s.get_schema(), boosting_iterations=12, random_seed=1)
    m.train(s.next_instance())
    sg=get(m.moa_learner,"SGBTCommittee")[0]
    ss=get(sg,"subspaces"); it=[tuple(x) for x in get(sg,"subSpacesForEachBoostingIteration")]
    k=len(it[0])
    allsub=[tuple(x) for x in ss] if ss is not None else None
    print(nf, k, "C", comb(nf,k), "subspaces", None if ss is None else ss.size(), "distinct iters", len(set(it)), "first iters == subspaces order?", None if allsub is None else [allsub.index(t) if t in allsub else -1 for t in it])

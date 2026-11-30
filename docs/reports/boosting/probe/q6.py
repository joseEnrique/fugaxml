import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.classifier import StreamingGradientBoostedTrees as S
from capymoa.stream import stream_from_file
for nf,pct in []:
    X=np.random.default_rng(0).normal(size=(20,nf)); y=np.arange(20)%2
    s=NumpyStream(X,y,target_type="categorical")
    m=S(s.get_schema(), boosting_iterations=4, percentage_of_features=pct)
    m.train(s.next_instance())
    sg=get(m.moa_learner,"SGBTCommittee")[0]
    print(nf,pct,[list(x) for x in get(sg,"subSpacesForEachBoostingIteration")])
st=stream_from_file("benchmarks/data/real/airlines.arff")
m=S(st.get_schema(), boosting_iterations=3, skip_training=4)
for i in range(400): m.train(st.next_instance())
sg=get(m.moa_learner,"SGBTCommittee")[0]
print("airlines",[list(x) for x in get(sg,"subSpacesForEachBoostingIteration")], [get(bc,"mInstances") for bc in get(sg,"booster")])

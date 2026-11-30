import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.classifier import StreamingGradientBoostedTrees as S
from capymoa.stream import stream_from_file
for seed in range(1,31):
    st=stream_from_file("benchmarks/data/sea.arff")
    m=S(st.get_schema(), boosting_iterations=10, random_seed=seed)
    m.train(st.next_instance())
    sg=get(m.moa_learner,"SGBTCommittee")[0]
    print(seed, sum(list(x)==[0,1] for x in get(sg,"subSpacesForEachBoostingIteration")))

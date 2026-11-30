import sys; sys.path.insert(0,sys.path[0])
from h import *
import jpype
from capymoa.classifier import StreamingGradientBoostedTrees as S
from capymoa.stream import stream_from_file
st=stream_from_file("benchmarks/data/real/covtype.arff")
m=S(st.get_schema(), boosting_iterations=2, percentage_of_features=100, random_seed=1)
insts=[st.next_instance() for _ in range(2000)]
for i in insts: m.train(i)
com=get(m.moa_learner,"SGBTCommittee")
tc=get(get(com[0],"booster").get(0),"treeCommittee"); t=get(tc,"treesCommittee")[0]
sb=jpype.JClass("java.lang.StringBuilder")(); t.getModelDescription(sb,0); print(str(sb.toString())[:1500])
SG=jpype.JClass("moa.classifiers.meta.StreamingGradientBoostedTrees")
sub=list(get(com[0],"subSpacesForEachBoostingIteration")[0]); print("subspace", sub[:60], len(sub))
for name in ["subspaces"]:
    ss=get(com[0],name); print(name, ss.size(), [list(x) for x in ss][:2])

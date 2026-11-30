import sys; sys.path.insert(0,sys.path[0])
from h import *
import jpype
from capymoa.classifier import StreamingGradientBoostedTrees as S
K=int(sys.argv[1])
rng=np.random.default_rng(0)
X=rng.normal(size=(50,4)); y=np.array([0,1,0,1,0]*10)%K
s=NumpyStream(X,y,target_type="categorical")
m=S(s.get_schema(), boosting_iterations=3, percentage_of_features=50); ml=m.moa_learner
for t in range(int(sys.argv[2])):
    inst=s.next_instance(); print("proba before", m.predict_proba(inst)); m.train(inst)
com=get(ml,"SGBTCommittee"); print("nSGBT", len(com), "numberClasses", get(ml,"numberClasses"))
for sg in com:
    b=get(sg,"booster"); print(" booster", b.size(), "committeeSize", get(sg,"committeeSize"), "obj", get(sg,"mObjective").getClass().getSimpleName(), "subspaces", [list(x) for x in get(sg,"subSpacesForEachBoostingIteration")] if get(sg,"subSpacesForEachBoostingIteration") is not None else None, "subspaces2", get(sg,"subspaces") and get(sg,"subspaces").size())
    for bc in b:
        tc=get(bc,"treeCommittee"); trees=get(tc,"treesCommittee")
        print("   bc mInstances", get(bc,"mInstances"), "ntrees", len(trees), [str(t.getClass().getSimpleName()) for t in trees])

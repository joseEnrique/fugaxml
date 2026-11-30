import sys; sys.path.insert(0,sys.path[0])
from h import *
import jpype
from capymoa.classifier import StreamingGradientBoostedTrees as S
K=int(sys.argv[1]); B=int(sys.argv[3]); lr=float(sys.argv[4])
rng=np.random.default_rng(0)
X=rng.normal(size=(50,4)); y=np.arange(50)%K
s=NumpyStream(X,y,target_type="categorical")
m=S(s.get_schema(), boosting_iterations=B, percentage_of_features=100, learning_rate=lr); ml=m.moa_learner
insts=[s.next_instance() for _ in range(10)]
for t in range(int(sys.argv[2])):
    inst=insts[t]; m.train(inst)
com=get(ml,"SGBTCommittee"); print("nSGBT", len(com))
for inst in insts[:3]:
    print("proba", m.predict_proba(inst), "raw", [list(sg.getRawScoreForInstance(inst.java_instance.getData()).getArrayRef()) for sg in com])

import sys; sys.path.insert(0,sys.path[0])
from h import *
import jpype
from capymoa.classifier import StreamingGradientBoostedTrees as S
B=int(sys.argv[2]); lr=float(sys.argv[3]); labels=[int(c) for c in sys.argv[1]]
rng=np.random.default_rng(0)
X=np.zeros((len(labels)+2,4)); X[:,0]=np.arange(len(labels)+2); y=np.array(labels+[0,1])
s=NumpyStream(X,y,target_type="categorical")
m=S(s.get_schema(), boosting_iterations=B, percentage_of_features=100, learning_rate=lr); ml=m.moa_learner
insts=[s.next_instance() for _ in range(len(labels))]
for inst in insts: m.train(inst)
com=get(ml,"SGBTCommittee")
print(sys.argv[1:], "raw", [list(sg.getRawScoreForInstance(insts[0].java_instance.getData()).getArrayRef()) for sg in com])
print("proba", m.predict_proba(insts[0]), 1/(1+np.exp(-np.array(list(com[0].getRawScoreForInstance(insts[0].java_instance.getData()).getArrayRef())))))

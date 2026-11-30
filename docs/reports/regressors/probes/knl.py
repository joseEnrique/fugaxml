import numpy as np
from capymoa.stream import NumpyStream
from capymoa.regressor import SOKNL
def get(o, name):
    c = o.getClass()
    while c is not None:
        try:
            f = c.getDeclaredField(name); f.setAccessible(True); return f.get(o)
        except Exception: c = c.getSuperclass()
def call(o, name, *args):
    c=o.getClass()
    while c is not None:
        for mm in c.getDeclaredMethods():
            if str(mm.getName())==name and len(mm.getParameterTypes())==len(args):
                mm.setAccessible(True); return mm.invoke(o, *args)
        c=c.getSuperclass()
rng=np.random.default_rng(0); n=600; X=rng.uniform(size=(n,4))*[1,10,100,1]; y=X[:,0]*10+X[:,1]+rng.normal(size=n)
s=NumpyStream(X,y,target_type="numeric")
m=SOKNL(s.get_schema(), ensemble_size=5)
for i in range(n-1):
    inst=s.next_instance(); m.predict(inst); m.train(inst)
ml=m.moa_learner
inst=s.next_instance(); j=inst.java_instance; print(j.getClass().getName()); j = j.getData() if "Example" in str(j.getClass().getName()) else j
p=m.predict(inst); prev=list(get(ml,"previousPrediction"))
print("pred",p,"prev",prev)
ens=get(ml,"ensemble")
leaves=[];D=[]
for b in ens:
    tree=get(b,"classifier"); root=get(tree,"treeRoot")
    leaf=call(tree,"getLeafForInstance", j, root)
    sums=list(get(leaf,"sumsForAllAttrs")); li=get(leaf,"learntInstances")
    print("leaf pred",leaf.getPrediction(j), "mean",leaf.getPredictionTargetMean(j),"tree votes",list(tree.getVotesForInstance(j)),
          "n",get(leaf,"examplesSeen"),"li",li,"sums",sums, "sumvals/n", get(leaf,"sumOfValues")/max(get(leaf,"examplesSeen"),1e-9), "attrs", list(get(leaf,"listAttributes")))
    c=np.array(sums)/li
    D.append(float(call(ml,"getDistanceFromCentroid", j, c.tolist() if False else __import__("jpype").JArray(__import__("jpype").JDouble)(c.tolist()))))
    print("  myeuclid(all 4)", np.linalg.norm(X[-1]-c[:4]), "moa dist", D[-1])
sev=get(ml,"selfOptimisingEvaluators")
print("SE",[e.getSquareError() for e in sev]); print("ME",[e.getMeanError() for e in sev])
print("x",X[-1])

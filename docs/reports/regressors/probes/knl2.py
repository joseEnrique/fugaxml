exec(open("results/probes/dist.py").read().split("for arr in")[0])
from java.util import ArrayList
ens=get(ml,"ensemble"); L=ArrayList(); preds=[]; cents=[]
for b in ens:
    tree=get(b,"classifier"); root=get(tree,"treeRoot")
    leaf=call(tree,"getLeafForInstance", j, root); L.add(leaf); preds.append(float(tree.getVotesForInstance(j)[0]))
    s_=get(leaf,"sumsForAllAttrs"); li=get(leaf,"learntInstances")
    cents.append(None if s_ is None else (np.array(list(s_))/li))
print("preds",preds)
d_true=[np.inf if c is None else np.linalg.norm(x-c[:4]) for c in cents]
print("true euclid dists",d_true)
for k in range(1,6):
    v=float(call(ml,"getKNLPrediction", j, jpype.JInt(k), L, JD(preds)))
    order=np.argsort(d_true,kind="stable")
    print(k, v, "prev",prev[k-1], "mean first k",np.mean(preds[:k]), "mean nearest k", np.mean(np.array(preds)[order[:k]]))
print("leafpreds",[float(L.get(i).getPrediction(j)) for i in range(5)])
for arr in [[0]*5,[1,2,3,4,5],[100,0,0,0,0]]:
    print(arr,[float(call(ml,"getKNLPrediction", j, jpype.JInt(k), L, JD(arr))) for k in range(1,6)])

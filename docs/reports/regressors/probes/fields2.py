exec(open("results/probes/fields.py").read().split("ml=m.moa_learner")[0])
ml=m.moa_learner
def get(o, name):
    c = o.getClass()
    while c is not None:
        try:
            f = c.getDeclaredField(name); f.setAccessible(True); return f.get(o)
        except Exception: c = c.getSuperclass()
for o in ["ensembleSizeOption","kOption","mFeaturesModeOption","mFeaturesPerTreeSizeOption","lambdaOption","disableSelfOptimisingOption"]:
    op=get(ml,o); print(o, op.getValueAsCLIString())
print("subspaceSize", get(ml,"subspaceSize"), "prev", list(get(ml,"previousPrediction")))
ens=get(ml,"ensemble"); tree=get(ens[0],"classifier")
for o in ["subspaceSizeOption","gracePeriodOption","splitConfidenceOption","tieThresholdOption","learningRatioOption"]:
    print(o, get(tree,o).getValueAsCLIString())
print("seen",get(tree,"examplesSeen"), "leafNodes", get(tree,"leafNodes").size(), get(tree,"leafNodeCount"))
root=get(tree,"treeRoot"); print(root.getClass().getName())
def fields(o):
    c=o.getClass(); out=[]
    while c is not None:
        out.append((str(c.getName()), [(str(f.getName()), str(f.getType().getSimpleName())) for f in c.getDeclaredFields()]))
        c=c.getSuperclass()
    return out
for n,f in fields(root): print(n,f)
ln=get(tree,"leafNodes").get(0)
print(ln.getClass().getName())
for n,f in fields(ln): print(n,f)
sev=get(ml,"selfOptimisingEvaluators"); print(len(sev))

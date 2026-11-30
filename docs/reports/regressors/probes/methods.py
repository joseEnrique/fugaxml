exec(open("results/probes/fields.py").read().split("ml=m.moa_learner")[0])
ml=m.moa_learner
def get(o, name):
    c = o.getClass()
    while c is not None:
        try:
            f = c.getDeclaredField(name); f.setAccessible(True); return f.get(o)
        except Exception: c = c.getSuperclass()
def methods(o):
    return sorted({str(mm.getName())+"("+",".join(str(p.getSimpleName()) for p in mm.getParameterTypes())+")" for mm in o.getClass().getDeclaredMethods()})
print("SOKNL", methods(ml))
ens=get(ml,"ensemble"); print("BL", methods(ens[0]))
tree=get(ens[0],"classifier"); print("TREE", methods(tree))
ln=get(tree,"leafNodes").get(0); print("LEAF", methods(ln))
sev=get(ml,"selfOptimisingEvaluators"); print("EV", sev[0].getClass().getName(), methods(sev[0]))

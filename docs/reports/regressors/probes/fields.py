import numpy as np
from capymoa.stream import NumpyStream
from capymoa.regressor import SOKNL, SOKNLBT
rng=np.random.default_rng(0); X=rng.uniform(size=(300,3)); y=X[:,0]*10+X[:,1]
s=NumpyStream(X,y,target_type="numeric")
m=SOKNL(s.get_schema(), ensemble_size=3)
def fields(o):
    c=o.getClass(); out=[]
    while c is not None:
        out.append((str(c.getName()), [(str(f.getName()), str(f.getType().getSimpleName())) for f in c.getDeclaredFields()]))
        c=c.getSuperclass()
    return out
for i in range(300):
    inst=s.next_instance(); m.predict(inst); m.train(inst)
ml=m.moa_learner
for n,f in fields(ml)[:2]: print(n,f)
def get(o, name):
    c = o.getClass()
    while c is not None:
        try:
            f = c.getDeclaredField(name); f.setAccessible(True); return f.get(o)
        except Exception: c = c.getSuperclass()
ens=get(ml,"ensemble")
print(type(ens), len(ens))
mem=ens[0]
for n,f in fields(mem)[:1]: print(n,f)
tree=get(mem,"classifier")
for n,f in fields(tree)[:3]: print(n,f)
print(str(ml.getOptions().getAsCLIString()))
print(str(tree.getOptions().getAsCLIString()))

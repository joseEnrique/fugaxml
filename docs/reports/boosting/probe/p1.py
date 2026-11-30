import numpy as np
from capymoa.stream import NumpyStream
from capymoa.classifier import StochasticGradientTree as C
rng=np.random.default_rng(0)
X=rng.normal(size=(50,3)); y=(X[:,0]>0).astype(int)
s=NumpyStream(X,y,target_type="categorical")
m=C(s.get_schema())
ml=m.moa_learner
def fields(o):
    c=o.getClass(); out=[]
    while c is not None:
        out.append((str(c.getName()),[(str(f.getName()),str(f.getType().getSimpleName())) for f in c.getDeclaredFields()]))
        c=c.getSuperclass()
        if str(c.getName()).startswith("moa.classifiers.AbstractClassifier"): break
    return out
for c,f in fields(ml): print(c,f)
print([str(x.getName()) for x in ml.getClass().getDeclaredClasses()])
print([str(x) for x in ml.getClass().getDeclaredMethods()])

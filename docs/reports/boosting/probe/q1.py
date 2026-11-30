import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.classifier import StreamingGradientBoostedTrees as S
from capymoa.regressor import FIMTDD
rng=np.random.default_rng(0)
X=rng.normal(size=(50,3)); y=(X[:,0]>0).astype(int)
s=NumpyStream(X,y,target_type="categorical")
m=S(s.get_schema()); ml=m.moa_learner
def dump(o):
    c=o.getClass()
    while c is not None and not str(c.getName()).startswith("moa.classifiers.Abstract"):
        print(c.getName())
        for f in c.getDeclaredFields(): print("   F", f.getType().getSimpleName(), f.getName())
        for mm in c.getDeclaredMethods(): print("   M", str(mm.toString()).replace("moa.classifiers.meta.",""))
        c=c.getSuperclass()
dump(ml)
for o in ml.getOptions().getOptionArray(): print(o.getName(), o.getCLIChar(), o.getValueAsCLIString(), "|", o.getPurpose())
for c in ml.getClass().getDeclaredClasses(): print("inner", c.getName())
f=jpype.JClass("moa.classifiers.trees.FIMTDD")()
for o in f.getOptions().getOptionArray(): print("FIMTDD", o.getName(), o.getCLIChar(), o.getValueAsCLIString(), "|", o.getPurpose())

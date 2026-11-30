import jpype
from capymoa.stream import NumpyStream
from capymoa.classifier import StochasticGradientTree as C
import numpy as np
rng=np.random.default_rng(0)
X=rng.normal(size=(50,3)); y=(X[:,0]>0).astype(int)
m=C(NumpyStream(X,y,target_type="categorical").get_schema())
ml=m.moa_learner
for c in ml.getClass().getDeclaredClasses():
    print(c.getName(), "super", c.getSuperclass().getName() if c.getSuperclass() else None)
    for f in c.getDeclaredFields(): print("   F", f.getType().getSimpleName(), f.getName())
    for mm in c.getDeclaredMethods(): print("   M", mm.toString().replace("moa.classifiers.trees.StochasticGradientTree$",""))
    for k in c.getDeclaredConstructors(): print("   K", k.toString().replace("moa.classifiers.trees.StochasticGradientTree$",""))
print(ml.getOptions().getAsCLIString())
for o in ml.getOptions().getOptionArray(): print(o.getName(), o.getCLIChar(), o.getValueAsCLIString(), "|", o.getPurpose())

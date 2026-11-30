import sys; sys.path.insert(0,sys.path[0])
from h import *
import jpype
from capymoa.classifier import StreamingGradientBoostedTrees as S
X=np.zeros((5,3)); y=np.array([0,1,0,1,0])
m=S(NumpyStream(X,y,target_type="categorical").get_schema()); ml=m.moa_learner
def dumpc(c):
    print(c.getName(), "super", c.getSuperclass() and c.getSuperclass().getName())
    for f in c.getDeclaredFields(): print("   F", f.getType().getSimpleName(), f.getName())
    for mm in c.getDeclaredMethods(): print("   M", str(mm.toString()).replace("moa.classifiers.meta.StreamingGradientBoostedTrees$","").replace("com.yahoo.labs.samoa.instances.",""))
    for k in c.getDeclaredConstructors(): print("   K", str(k.toString()).replace("moa.classifiers.meta.StreamingGradientBoostedTrees$",""))
    for ic in c.getDeclaredClasses(): dumpc(ic)
dumpc(jpype.JClass("moa.classifiers.meta.StreamingGradientBoostedTrees$SGBT").class_)
dumpc(jpype.JClass("moa.classifiers.meta.StreamingGradientBoostedRegression").class_)

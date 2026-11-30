import jpype, numpy as np
from capymoa.stream import NumpyStream
from capymoa.classifier import StochasticGradientTree as C
m=C(NumpyStream(np.zeros((5,2)),np.array([0,1,0,1,0]),target_type="categorical").get_schema())
ml=m.moa_learner
def get(o, name):
    c = o.getClass()
    while c is not None:
        try:
            f = c.getDeclaredField(name); f.setAccessible(True); return f.get(o)
        except Exception: c = c.getSuperclass()
D=jpype.JClass("moa.classifiers.trees.StochasticGradientTree$EqualWidthDiscretizer")
d=D(); d.prepareForUse()
print("bins", get(d,"binsOption").getValue())
for v in [0.0, 10.0, 3.0]: d.observe(v)
print("min max", get(d,"min"), get(d,"max"))
for v in [-5,-0.01,0,0.1,0.15,0.16,0.3125,1,5,9.99,9.999,10,10.1,100,float('nan')]:
    print(v, d.getBin(jpype.JDouble(v)))
d2=D(); d2.prepareForUse()
print("uninit", [d2.getBin(jpype.JDouble(v)) for v in [-1,0,1]])
d2.observe(2.0); print("single", [d2.getBin(jpype.JDouble(v)) for v in [1,2,3]])

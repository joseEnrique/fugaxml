import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.classifier import StochasticGradientTree as C
X=np.zeros((5,2)); y=np.array([0,1,0,1,0])
m=C(NumpyStream(X,y,target_type="categorical").get_schema(), warm_start=0)
ml=m.moa_learner
P="moa.classifiers.trees.StochasticGradientTree$"
G=jpype.JClass(P+"Gradients"); GS=jpype.JClass(P+"GradientStats"); N=jpype.JClass(P+"Node")
def grad(g,h):
    x=G(len(g)); get(x,"gradients")[:]=g; get(x,"hessians")[:]=h; return x
def gs(rows):
    s=GS(len(rows[0][0]))
    for g,h in rows: s.add(grad(g,h))
    return s
def meth(cls,name):
    for mm in cls.class_.getDeclaredMethods():
        if mm.getName()==name: mm.setAccessible(True); return mm
JD=jpype.JArray(jpype.JDouble)
node0=N(ml, JD([0.0,0.0]))
lm=meth(N,"computeLossMean"); lv=meth(N,"computeLossVar"); cm=meth(N,"combineMean"); cv=meth(N,"combineVariance"); dp=meth(N,"computeDeltaPreds")
def t(rows):
    s=gs(rows); d=dp.invoke(node0,s)
    print("stats",stats(s),"delta",list(d),"mean",lm.invoke(node0,s,d),"var",lv.invoke(node0,s,d))
t([([-0.5],[0.25])]*22)
t([([-0.5,0.5],[0.25,0.25])]*22)
t([([-0.5],[0.25])]*10+[([0.5],[0.25])]*5)
t([([-0.5],[0.25]),([0.3],[0.1]),([0.7],[0.2]),([-0.1],[0.3])])
t([([1.0],[1.0]),([2.0],[1.0])])
t([([1.0],[1.0])]*3)
for args in [(1.0,10,1.0,10),(1.0,10,3.0,5),(-1.,22,-1.,27)]:
    print("cmean",args,cm.invoke(node0,*[jpype.JDouble(a) if isinstance(a,float) else jpype.JInt(a) for a in args]))
for args in [(1.0,0.0,10,1.0,0.0,10),(1.0,2.0,10,3.0,1.0,5),(0.,0.,22,0.,0.,27),(1.,0.,22,1.,0.,27)]:
    print("cvar",args,cv.invoke(node0,*[jpype.JDouble(a) if isinstance(a,float) else jpype.JInt(a) for a in args]))
print("----")
for args in [(0.,0.,10,1.,0.,5),(0.,0.,10,2.,0.,5),(0.,0.,10,1.,0.,10),(0.,0.,5,1.,0.,10),(0.,1.,10,0.,0.,5),(0.,0.,10,0.,1.,5),(5.,0.,10,6.,0.,5),(0.,0.,1,1.,0.,1)]:
    print("cvar",args,cv.invoke(node0,*[jpype.JDouble(a) if isinstance(a,float) else jpype.JInt(a) for a in args]))

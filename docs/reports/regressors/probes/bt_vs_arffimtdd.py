"""Is CapyMOA's SOKNLBT the same tree as its ARFFIMTDD? And which metric picks k in SOKNL?"""
import numpy as np, sys
sys.path.insert(0, "python/tests")
from test_regtree import make_stream
from capymoa.stream import NumpyStream
from capymoa.regressor import SOKNLBT, ARFFIMTDD, SOKNL
from capymoa.evaluation import prequential_evaluation
for name in ["linear","nonlinear","abrupt","recurring"]:
    X,y=make_stream(name,5000,0)
    P=[]
    for cls in (SOKNLBT, ARFFIMTDD):
        s=NumpyStream(X,y,target_type="numeric")
        r=prequential_evaluation(s, cls(s.get_schema(), random_seed=1), window_size=1000, store_predictions=True)
        P.append(np.array(r.predictions(),dtype=float))
    print(name, "max |diff|", np.max(np.abs(P[0]-P[1])), "rmse", np.sqrt(np.mean((P[0]-y)**2)))
exec(open("results/probes/knl.py").read().split("ens=get(ml")[0].replace("print(\"pred\"","pass#"))
sev=get(ml,"selfOptimisingEvaluators")
se=[float(e.getSquareError()) for e in sev]; print("chosen k index (prev==p):", [i for i,v in enumerate(prev) if v==p], "argmin SE", int(np.argmin(se)), se, "ME", [float(e.getMeanError()) for e in sev])

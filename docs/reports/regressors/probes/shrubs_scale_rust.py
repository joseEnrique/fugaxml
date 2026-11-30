"""Our (correct-gradient) ShrubsRegressor on y / c, predictions scaled back:
how the effective step size (scale of the target) changes the RMSE."""
import sys; sys.path.insert(0,"results")
import numpy as np, streams
import fugaxml.regressor as rr
from fugaxml.stream import NumpyStream as RS
from fugaxml.evaluation import prequential_evaluation as rp
for name in streams.ALL:
    X,y=streams.get(name); sd=y.std(); rg=y.max()-y.min()
    out=[]
    for lab,c in [("sd",sd),("range",rg),("10sd",10*sd),("30sd",30*sd),("100sd",100*sd)]:
        s=RS(X,y/c,target_type="numeric"); r=rp(s, rr.ShrubsRegressor(s.get_schema()), store_predictions=True)
        p=np.array(r.predictions(),float)*c; out.append(f"{lab}:{np.sqrt(np.mean((p-y)**2)):.3f}")
    print(name, f"sd={sd:.2f}", " ".join(out), flush=True)

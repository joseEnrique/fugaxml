import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.classifier import StochasticGradientTree as C
from scipy import stats as st
def run(seed, noise, conf):
    rng=np.random.default_rng(seed)
    N=1500
    X=rng.uniform(size=(N,2)); y=((X[:,0]>0.5)^(rng.uniform(size=N)<noise)).astype(int)
    s=NumpyStream(X,y,target_type="categorical")
    m=C(s.get_schema(), warm_start=10, grace_period=1, confidence=conf)
    ml=m.moa_learner; rows=[]
    for i in range(N):
        m.train(s.next_instance())
        r=get(ml,"root")
        if r is None or get(r,"totalStats") is None: continue
        sp=split(r.findBestSplit()); n=int(get(get(r,"totalStats"),"count"))
        rows.append((n, sp["dl"], sp["dlv"]))
        if get(r,"children") is not None: return rows
    return rows
for seed,noise,conf in [(1,0.2,1e-6),(2,0.3,1e-6),(3,0.3,1e-3),(4,0.1,1e-2),(5,0.35,0.05)]:
    rows=run(seed,noise,conf)
    out=[]
    for n,dl,dlv in rows[-3:]:
        t=dl/np.sqrt(dlv/n)
        out.append((n, round(t,3), "p_t1", st.t.cdf(t,n-1), "p_norm",st.norm.cdf(t)))
    print(conf, out)

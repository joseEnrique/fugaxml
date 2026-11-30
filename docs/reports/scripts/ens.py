import numpy as np, fugaxml as rs
cap={("covtype","oza"):0.8395,("airlines","oza"):0.6494,("airlines","arf"):0.6605,("covtype","arf"):0.9480}
D={"covtype":("benchmarks/data/real/covtype.arff",581012),"airlines":("benchmarks/data/real/airlines.arff",539383)}
for (name,model),c in cap.items():
    path,n=D[name]
    if model=="arf": n=50000 if name=="airlines" else 581012
    if (name,model)==("covtype","arf"): continue
    X,y,i=rs.read_arff(path); X,y=X[:n],y[:n]; a=(i["n_features"],i["n_classes"],i["categorical"])
    res={}
    for mode in ("default","moa"):
        accs=[]
        for sd in (1,2,3):
            moa=mode=="moa"
            tree=dict(grace_period=200.0,split_confidence=1e-7,tie_threshold=0.05,nb_zero_fallback=not moa,missing_split="stop" if moa else "weighted")
            if model=="oza": m=rs.OzaBag(*a,n_models=10,seed=sd,n_jobs=4,**tree)
            else: m=rs.AdaptiveRandomForest(*a,n_models=100,seed=sd,n_jobs=8,moa_shared_subspace_rng=moa,nb_zero_fallback=not moa,missing_split="stop" if moa else "weighted")
            accs.append(m.prequential(X,y)["accuracy"])
        res[mode]=accs
    print(f"{name:9s} {model}: capymoa {c:.4f} | default {np.mean(res['default']):.4f} {np.round(res['default'],4)} | moa-mode {np.mean(res['moa']):.4f} {np.round(res['moa'],4)}",flush=True)

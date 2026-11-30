import numpy as np, fugaxml as rs, os
tag="moa-smooth" if os.environ.get("RS_MOA_SMOOTH") else "ours"
for name,path,n in (("airlines","benchmarks/data/real/airlines.arff",539383),("covtype","benchmarks/data/real/covtype.arff",581012),("electricity","benchmarks/data/real/electricity.arff",45312),("mixed","benchmarks/data/mixed.arff",200000)):
    X,y,i=rs.read_arff(path); X,y=X[:n],y[:n]; a=(i["n_features"],i["n_classes"],i["categorical"])
    nb=rs.NaiveBayes(*a).prequential(X,y)["accuracy"]
    d=rs.HoeffdingTree(*a).prequential(X,y)["accuracy"]
    m=rs.HoeffdingTree(*a,missing_split="stop",nb_zero_fallback=False).prequential(X,y)["accuracy"]
    print(f"{tag:10s} {name:12s} NB {nb:.4f} HT default {d:.4f} HT moa-mode {m:.4f}",flush=True)

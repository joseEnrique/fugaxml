import sys; sys.path.insert(0,sys.path[0])
from h import *
from capymoa.stream import stream_from_file
from capymoa.classifier import StochasticGradientTree as C
from capymoa.evaluation import prequential_evaluation
R="benchmarks/data/"
for d in ["real/airlines.arff","real/covtype.arff"]:
    st=stream_from_file(R+d); m=C(st.get_schema())
    r=prequential_evaluation(st,m,max_instances=50000)
    root=get(m.moa_learner,"root")
    def depth(n):
        ch=get(n,"children"); return 1 if ch is None else 1+max(depth(c) for c in ch)
    def atts(n,acc):
        ch=get(n,"children")
        if ch is not None:
            acc.append(int(get(n,"splitAttributeIndex"))); [atts(c,acc) for c in ch]
        return acc
    print(d, r.cumulative.accuracy(), root.getNumNodes(), root.getNumLeafNodes(), depth(root), atts(root,[])[:30])

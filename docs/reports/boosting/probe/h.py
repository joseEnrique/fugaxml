import jpype, numpy as np
from capymoa.stream import NumpyStream
def get(o, name):
    c = o.getClass()
    while c is not None:
        try:
            f = c.getDeclaredField(name); f.setAccessible(True); return f.get(o)
        except Exception: c = c.getSuperclass()
def stats(gs):
    if gs is None: return None
    s=get(gs,"sum"); v=get(gs,"scaledVariance")
    return dict(n=int(get(gs,"count")), g=list(get(s,"gradients")), h=list(get(s,"hessians")),
                vg=list(get(v,"gradients")), vh=list(get(v,"hessians")), cov=list(get(gs,"scaledCovariance")))
def node(n, full=False):
    ch=get(n,"children")
    d=dict(values=list(get(n,"values")), att=int(get(n,"splitAttributeIndex")), thr=int(get(n,"splitThreshold")), total=stats(get(n,"totalStats")))
    if full:
        a=get(n,"attributeStats")
        d["attr"]=None if a is None else [None if row is None else [stats(x) for x in row] for row in a]
    d["children"]=None if ch is None else [node(c,full) for c in ch]
    return d
def split(sp):
    if sp is None: return None
    return dict(att=int(get(sp,"attributeIndex")),thr=int(get(sp,"threshold")),nom=bool(get(sp,"isNominal")),dl=float(get(sp,"deltaLoss")),dlv=float(get(sp,"deltaLossVar")),dv=None if get(sp,"deltaValues") is None else [list(x) for x in get(sp,"deltaValues")],bl=float(get(sp,"baselineLoss")),bv=float(get(sp,"baselineVar")))

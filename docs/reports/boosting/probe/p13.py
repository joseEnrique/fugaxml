import sys; sys.path.insert(0,sys.path[0])
exec(open("p12.py").read().split("ml=m.moa_learner")[0])
ml=m.moa_learner
def struct(d):
    if d["children"] is None: return "L%d"%(d["total"]["n"] if d["total"] else 0)
    return "(%d:%d n%d %s)"%(d["att"],d["thr"],d["total"]["n"]," ".join(struct(c) for c in d["children"]))
prev=None
for i in range(260):
    m.train(s.next_instance())
    r=get(ml,"root"); d=node(r)
    st_=struct(d)
    import re
    sh=re.sub(r"[nL]\d+","",st_)
    if sh!=prev or i in (205,206,207,208): print(i, st_); prev=sh

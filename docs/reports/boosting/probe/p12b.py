import sys; sys.path.insert(0,sys.path[0])
exec(open("p12.py").read().split("ml=m.moa_learner")[0])
ml=m.moa_learner; prev=None; hist=[]; res=[]
for i in range(N):
    r=get(ml,"root")
    if r is not None and get(r,"children") is not None:
        bs=split(r.findBestSplit()); hist.append((int(get(get(r,"totalStats"),"count")),bs))
    m.train(s.next_instance())
    r=get(ml,"root"); d=node(r)
    sig=(d["att"],d["thr"])
    if sig!=prev and prev is not None and prev[0]!=-1:
        res.append(hist[-8:])
        print(i, sig)
    prev=sig
    if len(res)>=3: break
json.dump(res,open(f"res12_{seed}.json","w"))

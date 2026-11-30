exec(open("results/probes/dist.py").read().split("for arr in")[0])
for arr in [[1,0,0,0],[0,1,0,0],[0,0,60,0],[0.9,1.4,60.8,0.5],[0.9,1.4,60.8,0.5,7,7]]:
    d=float(call(ml,"getDistanceFromCentroid", j, JD(arr))); print(arr, d, np.linalg.norm(x-np.array(arr[:4])))
c=ml.getClass()
for mm in c.getDeclaredMethods():
    print(mm.toGenericString())

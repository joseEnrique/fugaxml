exec(open("results/probes/knl.py").read().split("ens=get(ml")[0])
import jpype
JD=lambda a: jpype.JArray(jpype.JDouble)(list(map(float,a)))
x=X[-1]; print("x",x,"y",y[-1], "classIndex", j.classIndex(), "numAttributes", j.numAttributes())
for arr in [[0,0,0,0,0],[1,0,0,0,0],[0,1,0,0,0],[0,0,0,0,1],[0,0,0,1,0],[0,0,1,0,0],[1,1,1,1,1],[0,0,0,0],[2,0,0,0,0]]:
    print(arr, float(call(ml,"getDistanceFromCentroid", j, JD(arr))))

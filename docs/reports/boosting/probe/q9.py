import sys; sys.path.insert(0,sys.path[0])
from h import *
import jpype
from capymoa.classifier import StreamingGradientBoostedTrees as S
from capymoa.stream import stream_from_file
st=stream_from_file("benchmarks/data/real/covtype.arff")
inst=st.next_instance().java_instance.getData()
SG=jpype.JClass("moa.classifiers.meta.StreamingGradientBoostedTrees")
AL=jpype.JClass("java.util.ArrayList")
sub=AL()
for i in [0,1,10,11,12]: sub.add(jpype.JInt(i))
for oh in [True, False]:
  for last in [True, False]:
    try:
        s=SG.getSubInstance(inst, 1.0, sub, oh, 0.5, last)
        print("oneHot",oh,"flag2",last,"numAttr",s.numAttributes(), [(str(s.attribute(j).name()), "nom" if s.attribute(j).isNominal() else "num", s.value(j)) for j in range(s.numAttributes())])
    except Exception as e: print(oh,last,"ERR",e)
print([(str(inst.attribute(j).name()), inst.value(j)) for j in [0,1,10,11,12]])

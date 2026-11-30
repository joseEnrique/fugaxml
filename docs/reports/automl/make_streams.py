"""Generates the drift streams of the notebook once, with CapyMOA, and writes
them as ARFF files (results/data/) so that both libraries read identical rows.

* sea_drift.arff: DriftStream([SEA(function=1), AbruptDrift(3000), SEA(function=3),
  GradualDrift(position=6000, width=2000), SEA(function=1)]), 8000 rows.
* agrawal_drift.arff: MOA ConceptDriftStream Agrawal f1 -> f2 (10000) -> f3 (20000)
  -> f4 (30000), abrupt (w 0), 40000 rows (the notebook's CLI).
"""
from capymoa.stream.drift import AbruptDrift, DriftStream, GradualDrift
from capymoa.stream.generator import SEA
from moa.streams import ConceptDriftStream

from common import AGRAWAL_DRIFT, SEA_DRIFT


def dump(stream, n, path):
    header = str(stream.get_schema().get_moa_header().toString()).strip()
    with open(path, "w") as f:
        f.write(header.split("@data")[0].replace("\r", "") + "@data\n")
        for _ in range(n):
            f.write(str(stream.next_instance().java_instance.toString()).rstrip(",") + "\n")


sea = DriftStream(stream=[SEA(function=1), AbruptDrift(position=3000), SEA(function=3),
                          GradualDrift(position=6000, width=2000), SEA(function=1)])
dump(sea, 8000, SEA_DRIFT)
agrawal = DriftStream(moa_stream=ConceptDriftStream(), CLI=" ".join("""
    -s (generators.AgrawalGenerator -f 1)
    -d (ConceptDriftStream
        -s (generators.AgrawalGenerator -f 2)
        -d (ConceptDriftStream -s (generators.AgrawalGenerator -f 3)
        -d (generators.AgrawalGenerator -f 4) -p 30000 -w 0)
        -p 20000 -w 0)
    -p 10000
    -w 0
""".split()))
dump(agrawal, 40000, AGRAWAL_DRIFT)
print("ok")

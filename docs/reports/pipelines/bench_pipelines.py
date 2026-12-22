"""Phase B: what the transforms, the pipeline and the chunked reader cost."""
import json, os, resource, sys, tempfile, time
import numpy as np
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.preprocessing import EntityFeatures, Imputer, OneHotEncoder, Pipeline, StandardScaler
from fugaxml.regressor import FIMTDD
from fugaxml.stream import CSVChunkStream, CSVStream, IterableStream, NumpyStream, Schema


def best(f, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter(); f(); times.append(time.perf_counter() - start)
    return min(times)


mode = sys.argv[1]
rng = np.random.default_rng(0)
out = {}
if mode == "transforms":
    n = 200_000
    X = np.column_stack([rng.integers(0, 1000, n), np.cumsum(rng.random(n)), rng.integers(0, 3, n), rng.normal(size=(n, 7))])
    names = ["machine", "t", "kind"] + [f"v{i}" for i in range(7)]
    schema = Schema(names, ["a", "b"], {"kind": ["x", "y", "z"]})
    y = (X[:, 3] > 0).astype(int)
    for name, build in [("Imputer", Imputer), ("StandardScaler", StandardScaler), ("OneHotEncoder", OneHotEncoder),
                        ("EntityFeatures, 1,000 machines, 7 values", lambda s: EntityFeatures(s, values=names[3:], entity="machine", time="t",
                                                                                               lags=[1, 5], differences=[1], windows=[10], ewma=[0.3], elapsed=True))]:
        def run():
            t = build(schema)
            for x in X:
                t.update(x)
        out[name + ": microseconds per update"] = round(best(run) / n * 1e6, 2)
    m = 50_000
    plain = IterableStream(schema, [(X[:m], y[:m])])
    out["HoeffdingTree alone, Python loop, 50,000: seconds"] = round(best(lambda: prequential_evaluation(plain, HoeffdingTree(schema), optimise=False)), 3)
    out["Pipeline(Imputer, StandardScaler, OneHotEncoder, HoeffdingTree), 50,000: seconds"] = round(best(
        lambda: prequential_evaluation(plain, Pipeline(schema, Imputer, StandardScaler, OneHotEncoder, HoeffdingTree))), 3)
    out["HoeffdingTree alone, native loop, 50,000: seconds"] = round(best(lambda: prequential_evaluation(NumpyStream(X[:m], y[:m]), HoeffdingTree(NumpyStream(X[:m], y[:m]).get_schema()))), 4)
else:
    path, rows = sys.argv[2], int(sys.argv[3])
    schema = Schema([f"v{i}" for i in range(10)], ["a", "b"], target_name="state")
    if mode == "write":
        with open(path, "w") as f:
            f.write(",".join(schema.feature_names) + ",state\n")
            for start in range(0, rows, 100_000):
                block = rng.normal(size=(min(100_000, rows - start), 10))
                f.write("\n".join(",".join(f"{v:.5f}" for v in row) + "," + "ab"[int(row[0] > 0)] for row in block) + "\n")
        out["megabytes"] = round(os.path.getsize(path) / 1e6, 1)
    else:
        start = time.perf_counter()
        stream = CSVChunkStream(path, schema, chunk_size=10_000) if mode == "chunks" else CSVStream(path)
        seen = sum(1 for _ in stream)
        out = {"mode": mode, "rows": seen, "seconds": round(time.perf_counter() - start, 2),
               "peak resident megabytes": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
print(json.dumps(out, indent=1))

"""Probes what every learner accepts, by running it, and writes the capability tables.

    python docs/reports/capabilities/probe.py     # prints the tables of docs/capabilities.md

Each cell is the result of a run on a small stream, not a declaration:
- missing: 10 % of the numeric values are NaN;
- new category: a nominal value outside the ones declared in the schema, after 200 instances without it;
- blocks: `prequential_evaluation(..., batch_size=64)` (predict a block, then learn it);
- late labels: a `DelayedLabels` session with labels 30 instances late;
- persistence: pickled after 200 instances; the copy must then give the same predictions as the original for 100 more;
- weights: whether `train` takes a weight, or only the native object (`learner.native.learn_one(x, y, weight)`).
"""
import inspect
import pickle
import sys
import warnings

import numpy as np

from fugaxml import anomaly, classifier, multilabel, regressor
from fugaxml.core import Instance, LabeledInstance, RegressionInstance
from fugaxml.evaluation import DelayedLabels, prequential_evaluation
from fugaxml.stream import MultiLabelNumpyStream, MultiLabelSchema, NumpyStream, Schema

warnings.filterwarnings("ignore")
N = 300
rng = np.random.default_rng(0)
X = rng.normal(size=(N, 5))
X[:, 4] = rng.integers(0, 3, N)                      # a nominal feature with 3 values
NAMES = ["a", "b", "c", "d", "kind"]
NOMINAL = {"kind": ["x", "y", "z"]}
YC = (X[:, 0] + (X[:, 4] == 1) > 0.3).astype(int)
YR = X[:, 0] * 2 + X[:, 1] + (X[:, 4] == 2)
YM = np.stack([X[:, 0] > 0, X[:, 1] > 0.5], axis=1).astype(int)
HOLES = X.copy()
HOLES[rng.random((N, 5)) < 0.1] = np.nan
HOLES[:, 4] = X[:, 4]
NEW = X.copy()
NEW[200:, 4] = 3                                      # a value the schema does not declare


def schemas():
    c = Schema(NAMES, ["0", "1"], NOMINAL)
    r = Schema(NAMES, None, NOMINAL, target_name="target")
    m = MultiLabelSchema(NAMES, ["hot", "leak"], NOMINAL)
    return c, r, m


CS, RS, MS = schemas()


def instance(kind, schema, x, i):
    if kind == "classifier":
        return LabeledInstance.from_array(schema, x, int(YC[i]))
    if kind == "regressor":
        return RegressionInstance.from_array(schema, x, float(YR[i]))
    if kind == "multilabel":
        from fugaxml.core import MultiLabelInstance
        return MultiLabelInstance(schema, x, YM[i])
    return Instance.from_array(schema, x)


def answer(kind, learner, inst):
    return learner.score_instance(inst) if kind == "anomaly" else learner.predict(inst)


def run(kind, make, schema, data, n=N):
    learner = make()
    out = []
    for i in range(n):
        inst = instance(kind, schema, data[i], i)
        out.append(answer(kind, learner, inst))
        learner.train(inst)
    return learner, out


def cell(f):
    try:
        return f()
    except Exception as error:  # the cell says what happened
        return f"no ({type(error).__name__})"


def same(a, b):
    return all(np.array_equal(np.asarray(x, dtype=float), np.asarray(y, dtype=float), equal_nan=True) if x is not None and y is not None else x is y
               for x, y in zip(a, b))


def probe(kind, name, make, schema):
    def missing():
        _, out = run(kind, make, schema, HOLES)
        last = [o for o in out[-50:]]
        if any(o is None or not np.all(np.isfinite(np.asarray(o, dtype=float))) for o in last):
            return "runs, no answer"
        return "yes"

    def new_category():
        run(kind, make, schema, NEW)
        return "read as a number" if kind == "anomaly" else "yes"

    def blocks():
        if kind == "anomaly":
            from fugaxml.evaluation import prequential_evaluation_anomaly
            prequential_evaluation_anomaly(NumpyStream(X, YC, feature_names=NAMES), make(), window_size=100)
            return "yes"
        stream = {"classifier": lambda: NumpyStream(X[:, :4], YC, feature_names=NAMES[:4]), "regressor": lambda: NumpyStream(X[:, :4], YR, target_type="numeric", feature_names=NAMES[:4]),
                  "multilabel": lambda: MultiLabelNumpyStream(X, YM, feature_names=NAMES)}[kind]()
        learner = make_for(kind, name, stream.get_schema())
        prequential_evaluation(stream, learner, window_size=100, batch_size=64)
        return "yes"

    def late():
        if kind == "anomaly":
            return "no labels"
        learner = make()
        session = DelayedLabels(learner, schema, max_pending=100)
        for i in range(N):
            session.predict(i, instance(kind, schema, X[i], i))
            if i >= 30:
                j = i - 30
                session.label(j, YM[j] if kind == "multilabel" else float(YR[j]) if kind == "regressor" else int(YC[j]))
        return "yes" if session.labelled == N - 30 else "no"

    def persistence():
        learner, _ = run(kind, make, schema, X, 200)
        copy = pickle.loads(pickle.dumps(learner))
        a, b = [], []
        for i in range(200, N):
            inst = instance(kind, schema, X[i], i)
            a.append(answer(kind, learner, inst)); b.append(answer(kind, copy, inst))
            learner.train(inst); copy.train(inst)
        return "yes" if same(a, b) else "differs after loading"

    def weights():
        learner = make()
        inst = instance(kind, schema, X[0], 0)
        if "weight" in inspect.signature(learner.train).parameters:
            return "yes"
        native = getattr(getattr(learner, "native", None), "learn_one", None)
        return "native only" if "weight" in (getattr(native, "__text_signature__", "") or "") else "no"

    return [name, cell(missing), cell(new_category), cell(weights), cell(blocks), cell(late), cell(persistence)]


def make_for(kind, name, schema):
    module = {"classifier": classifier, "regressor": regressor, "anomaly": anomaly}.get(kind)
    if kind == "multilabel":
        base = lambda s: classifier.HoeffdingTree(s)  # noqa: E731
        if name == "OnlineThresholds":
            return multilabel.OnlineThresholds(multilabel.BinaryRelevance(schema, base))
        return getattr(multilabel, name)(schema, base)
    if name == "AdaptiveInterval":
        return regressor.AdaptiveInterval(regressor.FIMTDD(schema))
    return getattr(module, name)(schema)


def table(title, kind, names, schema):
    print(f"\n### {title}\n")
    print("| Learner | Missing values | New category | Weights in `train` | Blocks | Late labels | Persistence |")
    print("|---|---|---|---|---|---|---|")
    for name in names:
        row = probe(kind, name, lambda name=name: make_for(kind, name, schema), schema)
        print("| `" + row[0] + "` | " + " | ".join(row[1:]) + " |", flush=True)


def public(module, base):
    return [n for n, c in vars(module).items() if inspect.isclass(c) and c.__module__ == module.__name__ and not n.startswith("_") and n != base]


if __name__ == "__main__":
    table("Classifiers", "classifier", public(classifier, "Classifier"), CS)
    table("Regressors", "regressor", public(regressor, "Regressor"), RS)
    table("Multi-label", "multilabel", ["BinaryRelevance", "ClassifierChain", "EnsembleOfChains", "OnlineThresholds"], MS)
    table("Anomaly detectors", "anomaly", public(anomaly, "AnomalyDetector"), CS)

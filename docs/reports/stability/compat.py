"""Models saved by one version of FugaxML, read by another.

    <old python> docs/reports/stability/compat.py write DIR    # with the old version installed
    <new python> docs/reports/stability/compat.py check DIR    # with the new one

`write` trains every classifier, regressor, multi-label wrapper and anomaly detector of the installed
version on 200 instances, pickles it, and records its answers to the next 100 (learning each after
answering). `check` loads each pickle with the installed version and repeats those 100: the answers
must be the same to the last bit.
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "capabilities"))
import probe as P  # noqa: E402

import fugaxml  # noqa: E402
from fugaxml import anomaly, classifier, regressor  # noqa: E402

FAMILIES = [("classifier", lambda: P.public(classifier, "Classifier"), P.CS), ("regressor", lambda: P.public(regressor, "Regressor"), P.RS),
            ("multilabel", lambda: ["BinaryRelevance", "ClassifierChain", "EnsembleOfChains", "OnlineThresholds"], P.MS),
            ("anomaly", lambda: P.public(anomaly, "AnomalyDetector"), P.CS)]


def replay(kind, learner, schema):
    out = []
    for i in range(200, P.N):
        inst = P.instance(kind, schema, P.X[i], i)
        out.append(P.answer(kind, learner, inst))
        learner.train(inst)
    return out


def write(folder):
    os.makedirs(folder, exist_ok=True)
    saved = {}
    for kind, names, schema in FAMILIES:
        for name in names():
            try:
                learner, _ = P.run(kind, lambda: P.make_for(kind, name, schema), schema, P.X, 200)
                blob = pickle.dumps(learner)
                saved[(kind, name)] = (blob, replay(kind, learner, schema))
            except Exception as error:  # a learner this version cannot build or pickle is not part of the comparison
                print(f"not written: {kind} {name}: {type(error).__name__}: {error}")
    with open(os.path.join(folder, "models.pkl"), "wb") as f:
        pickle.dump({"version": fugaxml.__version__, "models": saved}, f)
    print(f"{len(saved)} models written by fugaxml {fugaxml.__version__}")


def check(folder):
    with open(os.path.join(folder, "models.pkl"), "rb") as f:
        data = pickle.load(f)
    schemas = {kind: schema for kind, _, schema in FAMILIES}
    bad = []
    for (kind, name), (blob, expected) in data["models"].items():
        try:
            if not P.same(replay(kind, pickle.loads(blob), schemas[kind]), expected):
                bad.append((kind, name, "different answers"))
        except Exception as error:
            bad.append((kind, name, f"{type(error).__name__}: {error}"))
    print(f"{len(data['models'])} models written by fugaxml {data['version']}, read by {fugaxml.__version__}: {len(data['models']) - len(bad)} the same, {len(bad)} not")
    for line in bad:
        print("  ", *line)
    return not bad


if __name__ == "__main__":
    sys.exit(0 if (write if sys.argv[1] == "write" else check)(sys.argv[2]) in (None, True) else 1)

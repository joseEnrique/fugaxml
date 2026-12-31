"""Memory of a long run: resident memory of the process every tenth of the stream.

    python docs/reports/stability/memory.py                    # every case, 2,000,000 instances each, writes memory.json
    python docs/reports/stability/memory.py --n 50000 session  # one case, shorter
    python docs/reports/stability/memory.py --all --n 1000000  # every classifier, regressor and anomaly detector with its
                                                               # defaults, three at a time; writes memory_all.json

Each case runs in a process of its own and makes its data as it goes (nothing is kept but what the
component keeps), with a change of concept every 250,000 instances. The figure to read is the growth
over the second half of the run: a component with bounded memory stops growing.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

FEATURES = ["machine", "t", "a", "b", "c", "d"]


def rss() -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmRSS"))


def cases(every=False):
    from fugaxml import anomaly, classifier, regressor
    from fugaxml.core import Instance, LabeledInstance, RegressionInstance
    from fugaxml.evaluation import DelayedLabels
    from fugaxml.preprocessing import EntityFeatures, Pipeline
    from fugaxml.stream import Schema

    c, r = Schema(FEATURES, ["ok", "fail"]), Schema(FEATURES, None, target_name="target")

    def learner(make, schema=c, instance=LabeledInstance):
        def build():
            model = make(schema)

            def step(i, x, y):
                inst = instance.from_array(schema, x, y if instance is LabeledInstance else float(x[2] + y))
                model.predict(inst)
                model.train(inst)
            return step, lambda: getattr(getattr(model, "native", None), "model_bytes", None)
        return build

    def detector(make):
        def build():
            model = make(c)

            def step(i, x, y):
                inst = Instance.from_array(c, x)
                model.score_instance(inst)
                model.train(inst)
            return step, lambda: None
        return build

    def session(make, watched):
        """Labels 500 instances late, one in seven never, one in thirty twice; readings repeated one in fifty."""
        def build():
            seen = [0]
            model = make(c)
            s = DelayedLabels(model, c, max_pending=2000, deduplicate=5000, on_metric=(lambda name, value: seen.__setitem__(0, seen[0] + 1)) if watched else None)
            late = {}

            def step(i, x, y):
                inst = Instance.from_array(c, x)
                s.predict(i, inst, timestamp=float(i))
                if i % 50 == 0:
                    s.predict(i, inst, timestamp=float(i))
                late[i] = y
                j = i - 500
                if j >= 0:
                    label = late.pop(j)
                    if j % 7:
                        s.label(j, label, timestamp=float(i))
                        if j % 30 == 0:
                            s.label(j, label, timestamp=float(i))
            return step, lambda: s.gauges()["pending_bytes"]
        return build

    pipeline = lambda schema: Pipeline(schema, lambda s: EntityFeatures(s, values=["a", "b"], entity="machine", time="t", differences=[1], windows=[6, 36],  # noqa: E731
                                                                        ewma=[0.05], max_entities=1000), classifier.HoeffdingTree)
    if every:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "capabilities"))
        import probe as P
        out = {f"classifier {n}": learner(lambda s, n=n: P.make_for("classifier", n, s)) for n in P.public(classifier, "Classifier")}
        out.update({f"regressor {n}": learner(lambda s, n=n: P.make_for("regressor", n, s), r, RegressionInstance) for n in P.public(regressor, "Regressor")})
        out.update({f"anomaly {n}": detector(lambda s, n=n: P.make_for("anomaly", n, s)) for n in P.public(anomaly, "AnomalyDetector")})
        return out
    return {
        "NaiveBayes": learner(classifier.NaiveBayes),
        "HoeffdingTree": learner(classifier.HoeffdingTree),
        "HoeffdingAdaptiveTree": learner(classifier.HoeffdingAdaptiveTree),
        "AdaptiveRandomForestClassifier (30)": learner(lambda s: classifier.AdaptiveRandomForestClassifier(s, ensemble_size=30)),
        "KNN": learner(classifier.KNN),
        "SGDClassifier": learner(classifier.SGDClassifier),
        "FIMTDD": learner(regressor.FIMTDD, r, RegressionInstance),
        "AdaptiveRandomForestRegressor (30)": learner(lambda s: regressor.AdaptiveRandomForestRegressor(s, ensemble_size=30), r, RegressionInstance),
        "HalfSpaceTrees": detector(anomaly.HalfSpaceTrees),
        "RobustRandomCutForest": detector(anomaly.RobustRandomCutForest),
        "StreamingIsolationForest": detector(anomaly.StreamingIsolationForest),
        "session: DelayedLabels + NaiveBayes": session(classifier.NaiveBayes, False),
        "session: DelayedLabels + pipeline (EntityFeatures, 5,000 machines over a limit of 1,000) + HoeffdingTree, with a callback": session(pipeline, True),
    }


def one(name: str, n: int, every: bool = False) -> dict:
    step, size = cases(every)[name]()
    rng = np.random.default_rng(0)
    points, block = [], 1000
    for start in range(0, n, block):
        concept = (start // 250_000) % 4
        X = rng.normal(size=(block, 6))
        X[:, 0] = rng.integers(0, 5000, block)
        X[:, 1] = np.arange(start, start + block)
        Y = ((X[:, 2 + concept] + 0.3 * X[:, 2 + (concept + 1) % 4]) > 0).astype(int)
        for k in range(block):
            step(start + k, X[k], int(Y[k]))
        if (start + block) % (n // 10) == 0:
            points.append(rss())
    return {"case": name, "instances": n, "rss_bytes": points, "component_bytes": size()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2_000_000)
    parser.add_argument("--one")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("match", nargs="?", default="")
    arguments = parser.parse_args()
    if arguments.one:
        print(json.dumps(one(arguments.one, arguments.n, arguments.all)))
        sys.exit()

    def measured(name):
        command = [sys.executable, os.path.abspath(__file__), "--n", str(arguments.n), "--one", name] + ["--all"] * arguments.all
        out = subprocess.run(command, capture_output=True, text=True)
        if out.returncode:
            # A process the system kills (out of memory) leaves no message, only its exit code.
            result = {"case": name, "instances": arguments.n, "error": (out.stderr.strip().splitlines() or [f"exit code {out.returncode}"])[-1]}
        else:
            result = json.loads(out.stdout.strip().splitlines()[-1])
        print(json.dumps(result), file=sys.stderr, flush=True)  # kept even if a later case stops the run
        return result

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3 if arguments.all else 1) as pool:
        results = list(pool.map(measured, [name for name in cases(arguments.all) if arguments.match in name]))
    for result in results:
        p = result.get("rss_bytes")
        print(f"{result['case'][:60]:60s} " + (f"MB at 10 %: {p[0] / 1e6:7.1f}  50 %: {p[4] / 1e6:7.1f}  100 %: {p[9] / 1e6:7.1f}  "
                                               f"growth of the second half: {(p[9] - p[4]) / 1e6:+.1f}" if p else result["error"]), flush=True)
    if not arguments.match and (arguments.all or arguments.n == 2_000_000):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_all.json" if arguments.all else "memory.json"), "w") as f:
            json.dump(results, f, indent=1)

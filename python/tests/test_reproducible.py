"""The same data and the same parameters give the same answers: in another process, with another number of
threads, and in another version (the digests recorded in data/reproducible.txt, made on Linux x86-64).

    python python/tests/test_reproducible.py 4    # prints one digest per learner; those with `number_of_jobs` use 4 threads
    python python/tests/test_reproducible.py 1 > python/tests/data/reproducible.txt   # after a change of results that is meant
"""
import hashlib
import os
import platform
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def digests(jobs):
    sys.path.insert(0, os.path.join(ROOT, "docs", "reports", "capabilities"))
    import inspect

    import numpy as np
    import probe as P
    from fugaxml import anomaly, classifier, regressor

    kinds = [("classifier", P.public(classifier, "Classifier"), P.CS), ("regressor", P.public(regressor, "Regressor"), P.RS),
             ("multilabel", ["BinaryRelevance", "ClassifierChain", "EnsembleOfChains", "OnlineThresholds"], P.MS),
             ("anomaly", P.public(anomaly, "AnomalyDetector"), P.CS)]
    for kind, names, schema in kinds:
        for name in names:
            make = lambda: P.make_for(kind, name, schema)  # noqa: E731
            cls = getattr({"classifier": classifier, "regressor": regressor, "anomaly": anomaly}.get(kind), name, None)
            threads = next((p for p in ("number_of_jobs", "n_jobs") if cls and p in inspect.signature(cls).parameters), None)
            try:
                _, answers = P.run(kind, (lambda: cls(schema, **{threads: jobs})) if threads else make, schema, P.X)
            except NotImplementedError:   # a sequential ensemble: it has the parameter and takes one thread only
                threads = None
                _, answers = P.run(kind, make, schema, P.X)
            h = hashlib.sha256()
            for a in answers:   # every bit of every answer; None (no prediction yet) is NaN
                h.update(np.asarray(np.nan if a is None else a, dtype=float).tobytes())
            print(kind, name, h.hexdigest()[:16])
            if threads:
                print(name, file=sys.stderr)


def run(threads):
    done = subprocess.run([sys.executable, os.path.abspath(__file__), str(threads)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().split("\n"), done.stderr.split()


def test_every_learner_gives_the_same_answers_in_another_process_and_with_other_threads():
    (first, _), (again, _), (parallel, threaded) = run(1), run(1), run(4)
    assert len(first) > 45 and len(threaded) >= 5, threaded
    assert first == again, [a for a, b in zip(first, again) if a != b]
    assert first == parallel, [a for a, b in zip(first, parallel) if a != b]

    if sys.platform == "linux" and platform.machine() == "x86_64":   # other platforms: docs/reproducibility.md says what was seen
        recorded = open(os.path.join(ROOT, "python", "tests", "data", "reproducible.txt")).read().strip().split("\n")
        assert first == recorded, [a for a in first if a not in recorded]


if __name__ == "__main__":
    digests(int(sys.argv[1]))

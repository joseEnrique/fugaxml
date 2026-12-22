#!/usr/bin/env python
"""Run ONE library on ONE model over ONE ARFF file and print JSON lines.

Each invocation is a fresh process, so start-up time and peak RSS belong to
that library only. `compare.py` orchestrates the invocations.

Modes
-----
prequential  test-then-train over the stream (the headline number)
train        learning only
predict      prediction only, on a model trained on the same rows
latency      per-sample predict+learn latency through each library's
             single-sample Python API

Equalised configuration (see docs/DECISIONS.md and benchmarks/README.md):
  nb      Gaussian NB for numeric features
  ht      grace 200, delta 1e-7, tie 0.05, info gain, Gaussian observer with
          10 split points, NB-adaptive leaves, pre-pruning on, 32 MiB budget
  ozabag  10 x ht, Poisson(1)
  arf     N trees (grace 50, delta 0.01, NB-adaptive), round(0.6 M) features
          per leaf, Poisson(6), ADWIN 1e-3 (drift) / 1e-2 (warning), weighted
          vote, background learners
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

T_PROCESS_START = time.perf_counter()

# NumPy's BLAS starts one busy-waiting thread per core at import, which would
# be charged as CPU time to every library. None of the measured code uses BLAS.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HT = dict(grace_period=200, delta=1e-7, tau=0.05)
ARF_TREE = dict(grace_period=50, delta=0.01, tau=0.05)
OZA_MODELS = 10


def peak_rss_bytes() -> int:
    """Peak resident set size of *this* process (VmHWM).

    `ru_maxrss` is not used: on Linux a child starts with its parent's
    high-water mark, which would charge the orchestrator's memory to every
    run. VmHWM belongs to the address space created by exec.
    """
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def current_rss_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def metrics_from_predictions(y: np.ndarray, pred: np.ndarray, n_classes: int, n_windows: int = 10) -> dict:
    """Same definitions for every library (see fugaxml::eval docs)."""
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    present = denom > 0
    f1 = np.where(present, 2 * tp / np.maximum(denom, 1), 0.0)
    w = len(y) // n_windows
    windows = [float((pred[i * w:(i + 1) * w] == y[i * w:(i + 1) * w]).mean()) for i in range(n_windows)] if w else []
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "window_accuracy": windows,
        "confusion_matrix": cm.tolist(),
    }


def block_protocol(n: int, block: int, delay: int, predict, learn) -> np.ndarray:
    """Predicts the rows block by block and learns each block `delay` blocks after predicting it
    (0: right after). `predict(lo, hi)` returns the classes of rows lo..hi; `learn(lo, hi)` learns them.
    The labels of the last `delay` blocks never arrive."""
    pred = np.zeros(n, dtype=np.int64)
    bounds = [(lo, min(lo + block, n)) for lo in range(0, n, block)]
    for b, (lo, hi) in enumerate(bounds):
        pred[lo:hi] = predict(lo, hi)
        if b >= delay:
            learn(*bounds[b - delay])
    return pred


def timed_blocks(a, r: dict, y: np.ndarray, k: int, predict, learn) -> None:
    """Runs `block_protocol` for the mode of `a` and stores time, CPU and metrics in `r`."""
    delay = a.delay_blocks if a.mode == "delayed" else 0
    t, cpu0 = time.perf_counter(), time.process_time()
    pred = block_protocol(len(y), a.block, delay, predict, learn)
    r["seconds"], r["cpu_seconds"] = time.perf_counter() - t, time.process_time() - cpu0
    r.update(block=a.block, delay_blocks=delay, **metrics_from_predictions(y, pred, k))


def percentiles(ns: np.ndarray) -> dict:
    s = np.sort(ns)
    rank = lambda q: int(s[min(len(s) - 1, max(0, int(np.ceil(q / 100 * len(s))) - 1))])  # noqa: E731
    return {"p50": rank(50), "p95": rank(95), "p99": rank(99), "max": int(s[-1]), "mean": float(s.mean())}


# --------------------------------------------------------------------------- fugaxml
def run_fugaxml(a) -> list[dict]:
    t0 = time.perf_counter()
    import fugaxml as rs

    import_s = time.perf_counter() - t0
    t0, c0 = time.perf_counter(), time.process_time()
    X, y, info = rs.read_arff(a.data)
    load_s, load_cpu = time.perf_counter() - t0, time.process_time() - c0
    X, y = X[: a.max_instances], y[: a.max_instances]
    nf, k, cat = info["n_features"], info["n_classes"], info["categorical"]

    def make(seed):
        if a.model == "nb":
            return rs.NaiveBayes(nf, k, cat)
        tree = dict(grace_period=HT["grace_period"], split_confidence=HT["delta"], tie_threshold=HT["tau"], leaf_prediction="nba")
        if a.model == "ht":
            return rs.HoeffdingTree(nf, k, cat, **tree)
        if a.model == "ozabag":
            return rs.OzaBag(nf, k, cat, n_models=OZA_MODELS, lambda_=1.0, seed=seed, n_jobs=a.jobs, **tree)
        return rs.AdaptiveRandomForest(
            nf, k, cat, n_models=a.trees, max_features=0.6, lambda_=6.0, drift_delta=1e-3, warning_delta=1e-2,
            grace_period=ARF_TREE["grace_period"], split_confidence=ARF_TREE["delta"], tie_threshold=ARF_TREE["tau"],
            leaf_prediction="nba", seed=seed, n_jobs=a.jobs,
        )

    out = []
    for rep in range(a.reps):
        rss0 = current_rss_bytes()
        m = make(rep + 1)
        r = {"import_seconds": import_s, "load_seconds": load_s}
        if a.mode == "prequential":
            cpu0 = time.process_time()
            res = m.prequential(X, y, store_predictions=True)
            r["cpu_seconds"] = time.process_time() - cpu0
            r["end_to_end_cpu_seconds"] = r["cpu_seconds"] + load_cpu
            r.update(seconds=res["seconds"], log_loss=res["log_loss"], **metrics_from_predictions(y, res["predictions"], k))
            assert abs(r["accuracy"] - res["accuracy"]) < 1e-12 and abs(r["macro_f1"] - res["macro_f1"]) < 1e-9
            r["end_to_end_seconds"] = r["seconds"] + load_s
        elif a.mode == "train":
            t = time.perf_counter()
            cpu0 = time.process_time()
            m.learn(X, y)
            r["seconds"] = time.perf_counter() - t
            r["cpu_seconds"] = time.process_time() - cpu0
        elif a.mode == "predict":
            m.learn(X, y)
            t = time.perf_counter()
            cpu0 = time.process_time()
            pred = m.predict(X)
            r["seconds"] = time.perf_counter() - t
            r["cpu_seconds"] = time.process_time() - cpu0
            r["accuracy"] = float((pred == y).mean())
        elif a.mode == "latency":
            lat = np.empty(len(y), dtype=np.int64)
            clock = time.perf_counter_ns
            yl = y.tolist()
            t = time.perf_counter()
            cpu0 = time.process_time()
            for i in range(len(yl)):
                x = X[i]
                c0 = clock()
                m.predict_one(x)
                m.learn_one(x, yl[i])
                lat[i] = clock() - c0
            r["seconds"] = time.perf_counter() - t
            r["cpu_seconds"] = time.process_time() - cpu0
            r["latency_ns"] = percentiles(lat)
        else:  # blocks, delayed: the batch calls of the native model
            timed_blocks(a, r, y, k, lambda lo, hi: m.predict(X[lo:hi]), lambda lo, hi: m.learn(X[lo:hi], y[lo:hi]))
        r["model_bytes"] = m.model_bytes
        r["rss_delta_bytes"] = current_rss_bytes() - rss0
        if a.model == "arf":
            r["n_drifts"], r["n_warnings"] = m.n_drifts, m.n_warnings
        out.append(r)
    return out


# --------------------------------------------------------------------------- CapyMOA
def run_capymoa(a) -> list[dict]:
    t0 = time.perf_counter()
    from capymoa.classifier import AdaptiveRandomForestClassifier, HoeffdingTree, NaiveBayes, OnlineBagging
    from capymoa.evaluation import prequential_evaluation
    from capymoa.stream import stream_from_file

    import_s = time.perf_counter() - t0  # includes JVM start
    t0 = time.perf_counter()
    stream = stream_from_file(a.data)
    load_s = time.perf_counter() - t0  # header only: MOA parses rows lazily
    schema = stream.get_schema()
    k = schema.get_num_classes()

    def ht():
        return HoeffdingTree(
            schema, grace_period=HT["grace_period"], confidence=HT["delta"], tie_threshold=HT["tau"],
            leaf_prediction="NaiveBayesAdaptive", split_criterion="InfoGainSplitCriterion",
            numeric_attribute_observer="GaussianNumericAttributeClassObserver", binary_split=False,
            max_byte_size=33554432, stop_mem_management=False, remove_poor_attrs=False, disable_prepruning=False,
        )

    def make(seed):
        if a.model == "nb":
            return NaiveBayes(schema)
        if a.model == "ht":
            return ht()
        if a.model == "ozabag":
            return OnlineBagging(schema, random_seed=seed, base_learner=ht(), ensemble_size=OZA_MODELS)
        # MOA defaults already are: ARFHoeffdingTree -e 2000000 -g 50 -c 0.01,
        # ADWIN 1e-3 / 1e-2, percentage mode for max_features.
        return AdaptiveRandomForestClassifier(
            schema, random_seed=seed, ensemble_size=a.trees, max_features=0.6, lambda_param=6.0, number_of_jobs=a.jobs,
        )

    def cli(m):
        try:
            return str(m.moa_learner.getCLICreationString(m.moa_learner.getClass()))
        except Exception:  # noqa: BLE001
            return ""

    if a.mode == "prequential":
        # Read-only pass: how long MOA needs just to parse the same rows.
        # prequential "seconds" include this parsing; it is reported separately.
        from capymoa.classifier import NoChange

        stream.restart()
        t = time.perf_counter()
        cpu0 = time.process_time()
        prequential_evaluation(stream, NoChange(schema), max_instances=a.max_instances)
        first_read = time.perf_counter() - t
        read_s = first_read
        for _ in range(2):
            stream.restart()
            t = time.perf_counter()
            cpu0 = time.process_time()
            prequential_evaluation(stream, NoChange(schema), max_instances=a.max_instances)
            read_s = min(read_s, time.perf_counter() - t)
        # JVM warm-up of the model code itself (discarded).
        for _ in range(a.warmup):
            stream.restart()
            prequential_evaluation(stream, make(0), max_instances=a.max_instances)

    out = []
    for rep in range(a.reps):
        rss0 = current_rss_bytes()
        m = make(rep + 1)
        stream.restart()
        r = {"import_seconds": import_s, "load_seconds": load_s, "config": cli(m)}
        if a.mode == "prequential":
            cpu0 = time.process_time()
            res = prequential_evaluation(stream, m, max_instances=a.max_instances, store_predictions=True, store_y=True)
            cpu = time.process_time() - cpu0  # every thread of the process, JVM (JIT, GC) included
            y = np.asarray(res.ground_truth_y()).astype(np.int64)
            pred = np.asarray(res.predictions())
            pred = np.where(pred == None, 0, pred).astype(np.int64)  # noqa: E711  (no vote -> class 0)
            r.update(seconds=res.wallclock(), cpu_seconds=cpu, end_to_end_cpu_seconds=cpu, capymoa_cpu_time=res.cpu_time(), **metrics_from_predictions(y, pred, k))
            assert abs(r["accuracy"] * 100 - res.cumulative.accuracy()) < 1e-6, (r["accuracy"], res.cumulative.accuracy())
            r["read_only_seconds"] = read_s
            r["first_read_seconds"] = first_read
            r["end_to_end_seconds"] = r["seconds"]
            r["warmup_runs"] = a.warmup
        else:
            instances = []
            while stream.has_more_instances() and len(instances) < a.max_instances:
                instances.append(stream.next_instance())
            if a.mode == "train":
                t = time.perf_counter()
                cpu0 = time.process_time()
                for inst in instances:
                    m.train(inst)
                r["seconds"] = time.perf_counter() - t
                r["cpu_seconds"] = time.process_time() - cpu0
            elif a.mode == "predict":
                for inst in instances:
                    m.train(inst)
                t = time.perf_counter()
                cpu0 = time.process_time()
                correct = 0
                for inst in instances:
                    correct += m.predict(inst) == inst.y_index
                r["seconds"] = time.perf_counter() - t
                r["cpu_seconds"] = time.process_time() - cpu0
                r["accuracy"] = correct / len(instances)
            elif a.mode == "latency":
                w = make(0)  # JIT warm-up on a throwaway model
                for inst in instances[: min(2000, len(instances))]:
                    w.predict(inst)
                    w.train(inst)
                lat = np.empty(len(instances), dtype=np.int64)
                clock = time.perf_counter_ns
                t = time.perf_counter()
                cpu0 = time.process_time()
                for i, inst in enumerate(instances):
                    c0 = clock()
                    m.predict(inst)
                    m.train(inst)
                    lat[i] = clock() - c0
                r["seconds"] = time.perf_counter() - t
                r["cpu_seconds"] = time.process_time() - cpu0
                r["latency_ns"] = percentiles(lat)
            else:  # blocks, delayed
                def predict(lo, hi):
                    return [0 if p is None else p for p in (m.predict(inst) for inst in instances[lo:hi])]  # no vote -> class 0

                def learn(lo, hi):
                    for inst in instances[lo:hi]:
                        m.train(inst)

                w = make(0)  # JIT warm-up on a throwaway model
                for inst in instances[: min(2000, len(instances))]:
                    w.predict(inst)
                    w.train(inst)
                timed_blocks(a, r, np.array([inst.y_index for inst in instances], dtype=np.int64), k, predict, learn)
            r["note"] = "per-instance Python->JVM calls (JPype); not CapyMOA's optimised loop"
        try:
            b = int(m.moa_learner.measureByteSize())
            r["model_bytes"] = b if b > 0 else None  # 0 = MOA's SizeOf agent is not loaded
        except Exception:  # noqa: BLE001
            r["model_bytes"] = None
        r["rss_delta_bytes"] = current_rss_bytes() - rss0
        out.append(r)
    return out


# --------------------------------------------------------------------------- River
def run_river(a) -> list[dict]:
    t0 = time.perf_counter()
    from river import drift, ensemble, forest, naive_bayes, tree

    import fugaxml as rs  # only used to parse the ARFF into the same arrays

    import_s = time.perf_counter() - t0
    t0, c0 = time.perf_counter(), time.process_time()
    X, y, info = rs.read_arff(a.data)
    X, y = X[: a.max_instances], y[: a.max_instances]
    k, cat = info["n_classes"], info["categorical"]
    names = info["feature_names"]
    nominal = [n for n, c in zip(names, cat) if c > 0]
    # River consumes one dict per sample. Building them is not timed
    # (reported as load time), which favours River. Missing values (NaN) are
    # dropped from the dict, River's convention for "absent".
    rows = [{n: v for n, v in zip(names, row) if v == v} for row in X.tolist()]
    yl = y.tolist()
    load_s, load_cpu = time.perf_counter() - t0, time.process_time() - c0

    def ht(**kw):
        return tree.HoeffdingTreeClassifier(
            split_criterion="info_gain", leaf_prediction="nba", nb_threshold=0, nominal_attributes=nominal or None,
            splitter=tree.splitter.GaussianSplitter(n_splits=10), binary_split=False, max_size=32.0,
            stop_mem_management=False, remove_poor_attrs=False, merit_preprune=True, **kw,
        )

    def make(seed):
        if a.model == "nb":
            return naive_bayes.GaussianNB()
        if a.model == "ht":
            return ht(**HT)
        if a.model == "ozabag":
            return ensemble.BaggingClassifier(ht(**HT), n_models=OZA_MODELS, seed=seed)
        return forest.ARFClassifier(
            n_models=a.trees, max_features=max(1, round(0.6 * len(names))), lambda_value=6,
            drift_detector=drift.ADWIN(delta=1e-3), warning_detector=drift.ADWIN(delta=1e-2),
            split_criterion="info_gain", leaf_prediction="nba", nominal_attributes=nominal or None,
            splitter=tree.splitter.GaussianSplitter(n_splits=10), seed=seed, **ARF_TREE,
        )

    out = []
    for rep in range(a.reps):
        rss0 = current_rss_bytes()
        m = make(rep + 1)
        r = {"import_seconds": import_s, "load_seconds": load_s}
        if a.mode in ("prequential", "latency"):
            pred = np.zeros(len(yl), dtype=np.int64)
            lat = np.empty(len(yl), dtype=np.int64) if a.mode == "latency" else None
            clock = time.perf_counter_ns
            t = time.perf_counter()
            cpu0 = time.process_time()
            for i, (x, c) in enumerate(zip(rows, yl)):
                c0 = clock() if lat is not None else 0
                p = m.predict_one(x)
                m.learn_one(x, c)
                if lat is not None:
                    lat[i] = clock() - c0
                pred[i] = 0 if p is None else p  # no information yet -> class 0
            r["seconds"] = time.perf_counter() - t
            r["cpu_seconds"] = time.process_time() - cpu0
            if lat is not None:
                r["latency_ns"] = percentiles(lat)
            else:
                r.update(metrics_from_predictions(y, pred, k))
                r["end_to_end_seconds"] = r["seconds"] + load_s
                r["end_to_end_cpu_seconds"] = r["cpu_seconds"] + load_cpu
        elif a.mode == "train":
            t = time.perf_counter()
            cpu0 = time.process_time()
            for x, c in zip(rows, yl):
                m.learn_one(x, c)
            r["seconds"] = time.perf_counter() - t
            r["cpu_seconds"] = time.process_time() - cpu0
        elif a.mode == "predict":
            for x, c in zip(rows, yl):
                m.learn_one(x, c)
            t = time.perf_counter()
            cpu0 = time.process_time()
            correct = sum(m.predict_one(x) == c for x, c in zip(rows, yl))
            r["seconds"] = time.perf_counter() - t
            r["cpu_seconds"] = time.process_time() - cpu0
            r["accuracy"] = correct / len(yl)
        else:  # blocks, delayed
            def predict(lo, hi):
                return [0 if p is None else p for p in (m.predict_one(x) for x in rows[lo:hi])]  # no information yet -> class 0

            def learn(lo, hi):
                for x, c in zip(rows[lo:hi], yl[lo:hi]):
                    m.learn_one(x, c)

            timed_blocks(a, r, y, k, predict, learn)
        try:
            r["model_bytes"] = int(m._raw_memory_usage)
        except Exception:  # noqa: BLE001
            r["model_bytes"] = None
        r["rss_delta_bytes"] = current_rss_bytes() - rss0
        if a.model == "arf":
            r["n_drifts"], r["n_warnings"] = int(m.n_drifts_detected()), int(m.n_warnings_detected())
        out.append(r)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lib", required=True, choices=["fugaxml", "capymoa", "river"])
    p.add_argument("--model", required=True, choices=["nb", "ht", "ozabag", "arf"])
    p.add_argument("--data", required=True)
    p.add_argument("--mode", default="prequential", choices=["prequential", "train", "predict", "latency", "blocks", "delayed"])
    p.add_argument("--max-instances", type=int, default=10**12)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1, help="discarded JVM warm-up runs (CapyMOA prequential only)")
    p.add_argument("--trees", type=int, default=100, help="ARF ensemble size")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--block", type=int, default=256, help="rows per block (modes blocks and delayed)")
    p.add_argument("--delay-blocks", type=int, default=4, help="mode delayed: a block is learned this many blocks after it is predicted")
    a = p.parse_args()

    runs = {"fugaxml": run_fugaxml, "capymoa": run_capymoa, "river": run_river}[a.lib](a)
    n = None
    for rep, r in enumerate(runs):
        r.update(lib=a.lib, model=a.model, mode=a.mode, data=os.path.basename(a.data), rep=rep, jobs=a.jobs,
                 trees=a.trees if a.model == "arf" else (OZA_MODELS if a.model == "ozabag" else 1))
        if n is None:
            with open(a.data) as f:
                rows = sum(1 for line in f if line.strip() and line[0] not in "@%")
            n = min(rows, a.max_instances)
        r["instances"] = n
        r["instances_per_second"] = n / r["seconds"] if r.get("seconds") else None
        r["peak_rss_bytes"] = peak_rss_bytes()
        r["process_seconds"] = time.perf_counter() - T_PROCESS_START
        # CPU of the whole process so far (import, runtime start, data loading,
        # warm-up and every repetition), all threads.
        tm = os.times()
        r["process_cpu_user_seconds"], r["process_cpu_system_seconds"] = tm.user, tm.system
        print(json.dumps(r))
    sys.stdout.flush()
    # MOA's multi-threaded ARF leaves non-daemon executor threads behind that
    # keep the JVM (and this process) alive; everything is flushed, so leave.
    os._exit(0)


if __name__ == "__main__":
    main()

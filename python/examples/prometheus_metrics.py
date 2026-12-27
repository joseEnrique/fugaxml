"""A `DelayedLabels` session watched from Prometheus.

Needs `pip install prometheus-client` (not a dependency of FugaxML).

    python prometheus_metrics.py            # serves http://localhost:8000/metrics while a stream runs
    python prometheus_metrics.py once       # runs the stream and prints the metrics

`exporter()` returns the callback to give the session as `on_metric` and a
function that registers the session's levels (waiting observations, label
coverage, memory), read when Prometheus scrapes.

Labels of the series are fixed for the whole session (`labels={"partition":
"3"}`): what identifies the worker, never an event. A key of an observation
as a label would create one series per observation.
"""
import sys

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, start_http_server
from prometheus_client.core import GaugeMetricFamily

SECONDS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0)   # learners take from microseconds to seconds
DELAYS = (1, 10, 60, 600, 3600, 6 * 3600, 86400, 7 * 86400)                       # labels come from seconds to a week later
TIMES = {"predict_seconds": SECONDS, "train_seconds": SECONDS, "checkpoint_seconds": SECONDS, "restore_seconds": SECONDS,
         "label_delay": DELAYS}
LEVELS = ("checkpoint_bytes",)


def exporter(registry=None, labels=None, prefix="fugaxml_"):
    """`(on_metric, watch, registry)`: the callback for a session and `watch(session)` to export its
    `gauges()`. Call it once per session with the same registry and different values of the same labels
    (one per partition): the series share their metrics. `watch(None)` stops exporting the levels."""
    registry, labels = registry or CollectorRegistry(), labels or {}
    shared = registry.__dict__.setdefault("_fugaxml", {"metrics": {}, "watched": {}})   # one set of metrics per registry
    metrics, watched, key = shared["metrics"], shared["watched"], tuple(labels.values())

    def on_metric(name, value):
        if name not in metrics:
            if name in TIMES:
                unit = "" if name.endswith("_seconds") else "_seconds"
                metrics[name] = Histogram(prefix + name + unit, name, list(labels), buckets=TIMES[name], registry=registry)
            elif name in LEVELS:
                metrics[name] = Gauge(prefix + name, name, list(labels), registry=registry)
            else:
                metrics[name] = Counter(prefix + name, name, list(labels), registry=registry)
        metric = metrics[name].labels(**labels) if labels else metrics[name]
        metric.observe(value) if name in TIMES else metric.set(value) if name in LEVELS else metric.inc(value)

    if "collector" not in shared:
        class Levels:
            def collect(self):
                families = {}
                for values, session in list(watched.items()):
                    for name, value in session.gauges().items():
                        if value is not None:
                            family = families.setdefault(name, GaugeMetricFamily(prefix + name, name, labels=list(labels)))
                            family.add_metric(list(values), value)
                yield from families.values()

        shared["collector"] = Levels()
        registry.register(shared["collector"])

    def watch(session):
        watched.pop(key, None) if session is None else watched.__setitem__(key, session)

    return on_metric, watch, registry


def run(n=4000, registry=None):
    """A stream whose concept changes half way; one label in ten never comes, the rest 20 readings late."""
    from fugaxml.classifier import AdaptiveRandomForestClassifier
    from fugaxml.core import Instance
    from fugaxml.evaluation import DelayedLabels
    from fugaxml.stream import Schema

    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    y[n // 2:] = 1 - y[n // 2:]
    schema = Schema(["a", "b", "c", "d"], ["ok", "fail"])
    on_metric, watch, registry = exporter(registry, labels={"partition": "0"})
    session = DelayedLabels(AdaptiveRandomForestClassifier(schema, ensemble_size=10, random_seed=1), schema,
                            max_pending=50, on_metric=on_metric)
    watch(session)
    for i in range(n):
        session.predict(i, Instance.from_array(schema, X[i]), timestamp=float(i))
        if i >= 20 and (i - 20) % 10:
            session.label(i - 20, int(y[i - 20]), timestamp=float(i))
    return session, registry


if __name__ == "__main__":
    if sys.argv[1:] == ["once"]:
        session, registry = run()
        print("\n".join(line for line in generate_latest(registry).decode().split("\n")
                        if line and not line.startswith("#") and "_bucket" not in line and "_created" not in line))
    else:
        import time

        from prometheus_client import REGISTRY

        start_http_server(8000)
        print("metrics at http://localhost:8000/metrics; Ctrl-C to stop")
        while True:
            run(registry=REGISTRY)
            time.sleep(5)

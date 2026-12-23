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
    """`(on_metric, watch)`: the callback for a session and `watch(session)` to export its `gauges()`."""
    registry, labels = registry or CollectorRegistry(), labels or {}
    series = {}

    def on_metric(name, value):
        if name not in series:
            if name in TIMES:
                unit = "" if name.endswith("_seconds") else "_seconds"
                metric = Histogram(prefix + name + unit, name, list(labels), buckets=TIMES[name], registry=registry)
            elif name in LEVELS:
                metric = Gauge(prefix + name, name, list(labels), registry=registry)
            else:
                metric = Counter(prefix + name, name, list(labels), registry=registry)
            series[name] = metric.labels(**labels) if labels else metric
        metric = series[name]
        metric.observe(value) if name in TIMES else metric.set(value) if name in LEVELS else metric.inc(value)

    def watch(session):
        class Levels:
            def collect(self):
                for name, value in session.gauges().items():
                    if value is not None:
                        family = GaugeMetricFamily(prefix + name, name, labels=list(labels))
                        family.add_metric(list(labels.values()), value)
                        yield family

        registry.register(Levels())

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

"""Phase C: what a checkpoint of a session costs, and how fast the Kafka example works.

    python bench_session.py checkpoint
    python bench_session.py kafka localhost:9092      # needs a broker and confluent-kafka
"""
import importlib.util
import json
import os
import sys
import tempfile
import time
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("kafka_delayed_labels", os.path.join(HERE, "..", "..", "..", "python", "examples", "kafka_delayed_labels.py"))


def best(f, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter(); f(); times.append(time.perf_counter() - start)
    return min(times)


def size(folder):
    return sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(folder) for name in names)


if sys.argv[1] == "checkpoint":
    from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree
    from fugaxml.core import Instance
    from fugaxml.evaluation import DelayedLabels
    from fugaxml.preprocessing import EntityFeatures, Imputer, Pipeline, StandardScaler
    from fugaxml.stream import Schema

    schema = Schema(["machine", "t", "temperature", "pressure"], ["ok", "fail"])
    rng = np.random.default_rng(0)
    n = 20_000
    X = np.column_stack([rng.integers(0, 100, n), np.arange(n, dtype=float), rng.normal(70, 6, n), rng.normal(3, 1, n)])
    y = (X[:, 2] > 72).astype(int)
    past = lambda s: EntityFeatures(s, values=["temperature"], entity="machine", time="t", differences=[1, 3], windows=[5])  # noqa: E731
    out = {}
    for name, learner in [("HoeffdingTree", HoeffdingTree), ("AdaptiveRandomForest of 10", lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=10))]:
        for pending in (100, 5_000):
            session = DelayedLabels(Pipeline(schema, past, Imputer, StandardScaler, learner), schema, max_pending=pending, deduplicate=pending)
            for i in range(n):
                session.predict(i, Instance.from_array(schema, X[i]), timestamp=float(i))
                if i >= pending:
                    session.label(i - pending, y[i - pending], timestamp=float(i))
            with tempfile.TemporaryDirectory() as folder:
                target = os.path.join(folder, "session")
                save = best(lambda: session.save_checkpoint(target, position=n))
                load = best(lambda: DelayedLabels.from_checkpoint(target))
                out[f"{name}, {session.pending} waiting"] = {"save ms": round(save * 1e3, 1), "restore ms": round(load * 1e3, 1), "kilobytes": round(size(target) / 1e3)}
    plain = DelayedLabels(HoeffdingTree(schema), schema, max_pending=5_000)
    dedup = DelayedLabels(HoeffdingTree(schema), schema, max_pending=5_000, deduplicate=5_000, hold_labels=5_000)
    instances = [Instance.from_array(schema, x) for x in X]

    def loop(session):
        for i in range(n):
            session.predict((id(session), i), instances[i])
            if i >= 100:
                session.label((id(session), i - 100), y[i - 100])
    out["predict and label, microseconds per observation"] = {
        "without deduplication": round(best(lambda: loop(DelayedLabels(HoeffdingTree(schema), schema, max_pending=5_000)), 3) / n * 1e6, 2),
        "deduplicate=5000, hold_labels=5000": round(best(lambda: loop(DelayedLabels(HoeffdingTree(schema), schema, max_pending=5_000, deduplicate=5_000,
                                                                                    hold_labels=5_000)), 3) / n * 1e6, 2)}
    print(json.dumps(out, indent=1))
else:
    from confluent_kafka.admin import AdminClient, NewTopic

    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    bootstrap, prefix = sys.argv[2], f"fx-bench-{uuid.uuid4().hex[:8]}-"
    admin = AdminClient({"bootstrap.servers": bootstrap, "broker.address.family": "v4"})
    for future in admin.create_topics([NewTopic(prefix + name, num_partitions=3, replication_factor=1) for name in ("readings", "labels")]).values():
        future.result()
    try:
        sent = example.produce(bootstrap, example.messages(50_000), prefix)
        with tempfile.TemporaryDirectory() as state:
            worker = example.Worker(bootstrap, state, group=prefix, prefix=prefix, checkpoint_every=500)
            first = None
            while worker.handled < sent:
                message = worker.consumer.poll(1.0)
                if message is None or message.error():
                    continue
                first = first or time.perf_counter()
                worker.handle(message)
            seconds = time.perf_counter() - first
            worker.consumer.close()
        print(json.dumps({"messages": sent, "seconds": round(seconds, 2), "messages per second": round(sent / seconds),
                          "checkpoints": sent // 500}, indent=1))
    finally:
        admin.delete_topics([prefix + "readings", prefix + "labels"])

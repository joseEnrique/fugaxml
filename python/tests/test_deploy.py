"""The files of deploy/ agree with the code they are for."""
import json
import re
from pathlib import Path

from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import DelayedLabels
from fugaxml.preprocessing import Pipeline, StandardScaler
from fugaxml.stream.generator import SEA

ROOT = Path(__file__).parents[2]


def session():
    stream = SEA()
    schema = stream.get_schema()
    session = DelayedLabels(Pipeline(schema, StandardScaler, HoeffdingTree), schema, max_pending=100)
    for row in range(50):
        instance = stream.next_instance()
        session.predict(row, instance, timestamp=row)
        session.label(row, instance.y_index, timestamp=row + 1)
    return session


def test_gauges_report_the_model_inside_a_pipeline():
    assert session().gauges()["model_bytes"] > 0


def test_every_metric_of_the_dashboard_is_exported():
    dashboard = json.loads((ROOT / "deploy/grafana/fugaxml-worker.json").read_text())
    asked = set(re.findall(r"fugaxml_[a-z_]+", json.dumps(dashboard)))
    assert len(asked) > 20

    worker = (ROOT / "python/examples/kafka_delayed_labels.py").read_text()
    exporter = (ROOT / "python/examples/prometheus_metrics.py").read_text()
    times = set(re.findall(r'"([a-z_]+)": (?:SECONDS|DELAYS)', exporter))                     # histograms, in seconds
    assert times == {"predict_seconds", "train_seconds", "checkpoint_seconds", "restore_seconds", "label_delay"}
    counters = set(DelayedLabels._COUNTERS.values()) | {"predictions", "drifts", "model_changes"}
    exported = {f"fugaxml_{name}_total" for name in counters}
    exported |= {f"fugaxml_{name if name.endswith('_seconds') else name + '_seconds'}_bucket" for name in times}
    exported |= {"fugaxml_checkpoint_bytes"} | {f"fugaxml_{name}" for name in session().gauges()}
    assert '"accuracy": s.evaluator.accuracy()' in worker
    exported.add("fugaxml_accuracy")
    exported |= {name + "_total" for name in re.findall(r'CounterMetricFamily\("(fugaxml_worker_[a-z_]+)"', worker)}
    exported |= set(re.findall(r'GaugeMetricFamily\("(fugaxml_worker_[a-z_]+)"', worker))
    assert asked <= exported, sorted(asked - exported)


def test_the_manifests_run_the_image_as_the_dockerfile_builds_it():
    dockerfile = (ROOT / "deploy/kubernetes/Dockerfile").read_text()
    manifest = (ROOT / "deploy/kubernetes/worker.yaml").read_text()
    assert 'ENTRYPOINT ["python", "kafka_delayed_labels.py", "work"]' in dockerfile and "EXPOSE 8000" in dockerfile
    assert 'args: ["$(KAFKA_BOOTSTRAP)", "/state", "8000"]' in manifest and "containerPort: 8000" in manifest
    assert "runAsUser: 1000" in manifest and "USER 1000" in dockerfile
    assert "FUGAXML_RUN_FOREVER=1" in dockerfile                                               # a service, not the example that stops when idle
    replicas = int(re.search(r"replicas: (\d+)", manifest).group(1))
    partitions = int(re.search(r"kafka_delayed_labels.py topics kafka:9092 (\d+)", (ROOT / "deploy/kubernetes/kafka-dev.yaml").read_text()).group(1))
    assert replicas <= partitions

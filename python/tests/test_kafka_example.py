"""The Kafka example against a real broker: a crash, two workers and a rebalance.

Runs only with a broker: `FUGAXML_KAFKA=localhost:9092 pytest python/tests/test_kafka_example.py`.
With several brokers, `FUGAXML_KAFKA_REPLICAS=3` creates the topics with that many replicas."""
import importlib.util
import json
import os
import subprocess
import sys
import uuid

import pytest

BOOTSTRAP = os.environ.get("FUGAXML_KAFKA")
REPLICAS = int(os.environ.get("FUGAXML_KAFKA_REPLICAS", "1"))
pytestmark = pytest.mark.skipif(not BOOTSTRAP, reason="set FUGAXML_KAFKA=host:port to run against a broker")
EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "kafka_delayed_labels.py")


def load():
    spec = importlib.util.spec_from_file_location("kafka_delayed_labels", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker(prefix, state, tail):
    code = (f"import importlib.util, os; spec = importlib.util.spec_from_file_location('k', {EXAMPLE!r}); k = importlib.util.module_from_spec(spec); "
            f"spec.loader.exec_module(k); w = k.Worker({BOOTSTRAP!r}, {state!r}, group={prefix!r}, prefix={prefix!r}, checkpoint_every=40); {tail}")
    return subprocess.Popen([sys.executable, "-c", code])


def create(admin, prefix):
    from confluent_kafka.admin import NewTopic

    for future in admin.create_topics([NewTopic(prefix + name, num_partitions=3, replication_factor=REPLICAS)
                                       for name in ("readings", "labels", "predictions")]).values():
        future.result()


def published(prefix):
    """`{reading id: [every prediction published for it]}` from the predictions topic."""
    from confluent_kafka import Consumer, TopicPartition

    consumer = Consumer({"bootstrap.servers": BOOTSTRAP, "broker.address.family": "v4", "group.id": prefix + "check", "enable.auto.commit": False})
    found, parts = {}, [TopicPartition(prefix + "predictions", p, 0) for p in range(3)]
    ends = {p.partition: consumer.get_watermark_offsets(p, timeout=30)[1] for p in parts}
    consumer.assign(parts)
    while any(consumer.position([p])[0].offset < ends[p.partition] for p in parts if ends[p.partition]):
        message = consumer.poll(1.0)
        if message is not None and not message.error():
            data = json.loads(message.value())
            found.setdefault(data["id"], []).append(data["prediction"])
    consumer.close()
    return found


def check(example, prefix, state, sequence, repeated=0, same=True):
    """What must hold whatever happened to workers, brokers and checkpoints on the way."""
    from confluent_kafka import Consumer, TopicPartition

    from fugaxml.evaluation import DelayedLabels

    sessions = {int(name.split("-")[1]): DelayedLabels.from_checkpoint(os.path.join(state, name))
                for name in os.listdir(state) if name[len("partition-"):].isdigit()}
    assert sorted(sessions) == [0, 1, 2]
    readings = {m[2]["id"] for m in sequence if m[0] == "readings"}
    labels = {m[2]["id"] for m in sequence if m[0] == "labels"}
    assert sum(s.labelled for s in sessions.values()) == len(labels), "every label was used, once"
    assert sum(s.evaluator.get_instances_seen() for s in sessions.values()) == len(labels)
    assert sum(s.pending for s in sessions.values()) == len(readings) - len(labels), "the readings whose label never came are waiting"
    assert sum(s.held for s in sessions.values()) == 0 and sum(s.unknown for s in sessions.values()) == 0
    assert sum(s.duplicates + s.duplicate_labels for s in sessions.values()) == repeated
    assert all(s.evaluator.accuracy() > 75 for s in sessions.values()), [s.evaluator.accuracy() for s in sessions.values()]
    machines = [s.learner.transforms[0].entities for s in sessions.values()]
    assert sum(machines) == 12, f"each machine lives in one partition: {machines}"

    # the state says exactly where it is: at the end of every partition, and so does the group
    consumer = Consumer({"bootstrap.servers": BOOTSTRAP, "broker.address.family": "v4", "group.id": prefix})
    for partition, session in sessions.items():
        for topic, offset in session.position["offsets"].items():
            assert consumer.get_watermark_offsets(TopicPartition(topic, partition), timeout=30)[1] == offset
        committed = consumer.committed([TopicPartition(topic, partition) for topic in session.position["offsets"]], timeout=30)
        assert {c.topic: c.offset for c in committed} == session.position["offsets"]
    consumer.close()

    # every reading has its prediction in the topic, and one published more than once was published the same
    predictions = published(prefix)
    assert set(predictions) == readings, f"{len(readings - set(predictions))} readings without a published prediction"
    if same:
        assert all(len(set(values)) == 1 for values in predictions.values()), "a prediction published twice is the same prediction"
    return sessions, predictions


def test_a_crash_and_a_rebalance_lose_nothing_and_score_nothing_twice(tmp_path):
    from confluent_kafka.admin import AdminClient

    from fugaxml.evaluation import DelayedLabels

    example, prefix, state = load(), f"fx-{uuid.uuid4().hex[:8]}-", str(tmp_path / "state")
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP, "broker.address.family": "v4"})
    create(admin, prefix)
    sequence = list(example.messages(3_000))
    duplicated = sequence[:1_500] + sequence[100:160]               # sixty messages are produced twice
    try:
        example.produce(BOOTSTRAP, duplicated, prefix)
        # a worker that dies after 333 messages, without saving what it did since its last checkpoint
        assert worker(prefix, state, "w.run(stop_after=333); os._exit(0)").wait(timeout=120) == 0
        saved = {name: DelayedLabels.from_checkpoint(os.path.join(state, name)).position["offsets"]
                 for name in os.listdir(state) if name[len("partition-"):].isdigit()}
        assert saved and sum(sum(position.values()) for position in saved.values()) < 333, "it died with work that was not saved"
        # two workers take over; the second joins while the first works, which moves partitions between them
        counts = [str(tmp_path / "first.txt"), str(tmp_path / "second.txt")]
        first = worker(prefix, state, f"w.run(idle_seconds=15); open({counts[0]!r}, 'w').write(str(w.handled))")
        example.produce(BOOTSTRAP, sequence[1_500:2_200], prefix)
        second = worker(prefix, state, f"w.run(idle_seconds=15); open({counts[1]!r}, 'w').write(str(w.handled))")
        example.produce(BOOTSTRAP, sequence[2_200:], prefix)
        assert first.wait(timeout=180) == 0 and second.wait(timeout=180) == 0
        handled = [int(open(path).read()) for path in counts]
        assert min(handled) > 0, f"both workers had partitions: {handled}"

        check(example, prefix, state, sequence, repeated=60)
    finally:
        admin.delete_topics([prefix + "readings", prefix + "labels", prefix + "predictions"])

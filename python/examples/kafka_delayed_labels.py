"""Readings and their labels from two Kafka topics, with recovery.

Needs a broker and `pip install confluent-kafka` (not a dependency of
FugaxML). Guide: docs/streaming-kafka.md.

    python kafka_delayed_labels.py topics localhost:9092 3
    python kafka_delayed_labels.py produce localhost:9092 3000
    python kafka_delayed_labels.py work localhost:9092 ./state

The design, in short:

- Both topics are keyed by machine and have the same number of partitions,
  so the readings and the labels of a machine are in the partition with
  the same number of each topic, and the `range` assignor gives both to the
  same worker.
- A worker keeps one `DelayedLabels` session per partition number. All the
  state of a machine (its history of readings, the model, the readings
  that wait for a label) is in the session of its partition.
- A checkpoint of a session holds the offsets it has consumed. On
  assignment the worker restores the session and seeks to those offsets,
  so the state and the position always agree: after a crash, the messages
  since the last checkpoint are read again by a session that has not seen
  them. Offsets are also committed to the broker, after the checkpoint,
  for monitoring.
"""
import json
import os
import sys
import time

import numpy as np
from confluent_kafka import Consumer, Producer, TopicPartition

from fugaxml.classifier import HoeffdingTree
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels
from fugaxml.preprocessing import EntityFeatures, Imputer, Pipeline, StandardScaler
from fugaxml.stream import Schema

SCHEMA = Schema(["machine", "t", "temperature", "pressure"], ["ok", "fail"])


def build_session() -> DelayedLabels:
    def past(schema):
        return EntityFeatures(schema, values=["temperature"], entity="machine", time="t", differences=[1, 3], windows=[5], max_entities=10_000)

    model = Pipeline(SCHEMA, past, Imputer, StandardScaler, HoeffdingTree)
    # A reading or a label may be delivered twice, and a label may be read before its reading.
    return DelayedLabels(model, SCHEMA, max_pending=5_000, deduplicate=5_000, hold_labels=5_000)


def messages(n: int, machines: int = 12, seed: int = 0):
    """`(topic, machine, payload)` in the order they are produced: each
    reading, and for nine of ten its label some readings later."""
    rng = np.random.default_rng(seed)
    level, history, due = 60 + 2.0 * np.arange(machines), [[] for _ in range(machines)], []
    for i in range(n):
        machine = int(rng.integers(0, machines))
        level[machine] += rng.normal(0, 1.0) + 0.05 * (60 + 2.0 * machine - level[machine])
        past = history[machine]
        fail = int(len(past) >= 3 and level[machine] - past[-3] > 1.5)   # the temperature rose over the last three readings
        past.append(float(level[machine]))
        pressure = None if rng.random() < 0.1 else round(float(rng.normal(3, 0.5)), 3)
        yield "readings", machine, {"id": i, "machine": machine, "t": float(i), "temperature": round(float(level[machine]), 3), "pressure": pressure}
        if rng.random() < 0.9:
            due.append((i + int(rng.integers(1, 60)), machine, {"id": i, "fail": fail, "t": float(i) + 1.0}))
        for item in [d for d in due if d[0] <= i]:
            due.remove(item)
            yield "labels", item[1], item[2]
    for _, machine, payload in sorted(due, key=lambda d: d[0]):
        yield "labels", machine, payload


def produce(bootstrap: str, sequence, prefix: str = "") -> int:
    producer, sent = Producer({"bootstrap.servers": bootstrap, "broker.address.family": "v4"}), 0
    for topic, machine, payload in sequence:
        producer.produce(prefix + topic, key=str(machine), value=json.dumps(payload))   # the key decides the partition
        sent += 1
        if sent % 1_000 == 0:
            producer.poll(0)
    producer.flush()
    return sent


class Worker:
    """Consumes the two topics and keeps one session per partition under `state`."""

    def __init__(self, bootstrap: str, state: str, group: str = "fugaxml-example", prefix: str = "", checkpoint_every: int = 500):
        self.topics, self.state, self.checkpoint_every = (prefix + "readings", prefix + "labels"), state, checkpoint_every
        self.sessions, self.offsets, self.since, self.handled = {}, {}, {}, 0
        self.consumer = Consumer({
            "bootstrap.servers": bootstrap, "broker.address.family": "v4", "group.id": group,
            "enable.auto.commit": False,                     # offsets are committed after the state that reflects them is saved
            "auto.offset.reset": "earliest",
            "partition.assignment.strategy": "range",        # the same partition numbers of both topics go to the same worker
            "session.timeout.ms": 6_000,
        })
        self.consumer.subscribe(list(self.topics), on_assign=self._assigned, on_revoke=self._revoked, on_lost=self._lost)

    def _folder(self, partition: int) -> str:
        return os.path.join(self.state, f"partition-{partition}")

    def _assigned(self, consumer, partitions) -> None:
        for partition in sorted({p.partition for p in partitions}):
            folder = self._folder(partition)
            saved = os.path.exists(folder) or os.path.exists(folder + ".old")
            self.sessions[partition] = DelayedLabels.from_checkpoint(folder) if saved else build_session()
            self.offsets[partition], self.since[partition] = dict(self.sessions[partition].position or {}), 0
        for p in partitions:                                 # read from where the restored state stopped, whatever the group committed
            p.offset = self.offsets[p.partition].get(p.topic, 0)
        consumer.assign(partitions)

    def _revoked(self, consumer, partitions) -> None:      # a rebalance: hand the partitions over with their state saved
        for partition in sorted({p.partition for p in partitions}):
            self.checkpoint(partition)
            del self.sessions[partition], self.offsets[partition]

    def _lost(self, consumer, partitions) -> None:         # they are already someone else's: save nothing
        for partition in {p.partition for p in partitions}:
            self.sessions.pop(partition, None), self.offsets.pop(partition, None)

    def checkpoint(self, partition: int) -> None:
        self.sessions[partition].save_checkpoint(self._folder(partition), position=dict(self.offsets[partition]))
        if self.offsets[partition]:
            self.consumer.commit(offsets=[TopicPartition(topic, partition, offset) for topic, offset in self.offsets[partition].items()],
                                 asynchronous=False)
        self.since[partition] = 0

    def handle(self, message) -> None:
        partition, data = message.partition(), json.loads(message.value())
        session = self.sessions[partition]
        if message.topic() == self.topics[0]:
            pressure = float("nan") if data["pressure"] is None else data["pressure"]
            x = [data["machine"], data["t"], data["temperature"], pressure]
            session.predict(data["id"], Instance.from_array(SCHEMA, x), timestamp=data["t"])   # the prediction would be published here
        else:
            session.label(data["id"], data["fail"], timestamp=data["t"])
        self.offsets[partition][message.topic()] = message.offset() + 1
        self.since[partition] += 1
        self.handled += 1
        if self.since[partition] >= self.checkpoint_every:
            self.checkpoint(partition)

    def run(self, idle_seconds: float = 10.0, stop_after: int | None = None) -> None:
        """Works until nothing arrives for `idle_seconds` (then saves and leaves the group),
        or until `stop_after` messages (then returns at once, as a crash would)."""
        last = time.monotonic()
        while time.monotonic() - last < idle_seconds:
            message = self.consumer.poll(0.5)
            if message is None:
                continue
            if message.error():
                raise RuntimeError(message.error())
            self.handle(message)
            last = time.monotonic()
            if stop_after is not None and self.handled >= stop_after:
                return
        for partition in list(self.sessions):
            self.checkpoint(partition)
        self.consumer.close()


if __name__ == "__main__":
    command, bootstrap = sys.argv[1], sys.argv[2]
    if command == "topics":
        from confluent_kafka.admin import AdminClient, NewTopic

        admin = AdminClient({"bootstrap.servers": bootstrap, "broker.address.family": "v4"})
        for future in admin.create_topics([NewTopic(name, num_partitions=int(sys.argv[3]), replication_factor=1) for name in ("readings", "labels")]).values():
            future.result()
        print("topics readings and labels created with", sys.argv[3], "partitions each")
    elif command == "produce":
        print(produce(bootstrap, messages(int(sys.argv[3]))), "messages produced")
    else:
        worker = Worker(bootstrap, sys.argv[3])
        worker.run()
        for partition in sorted(os.listdir(sys.argv[3])):
            session = DelayedLabels.from_checkpoint(os.path.join(sys.argv[3], partition))
            print(f"{partition}: {session.labelled} labelled, accuracy {session.evaluator.accuracy():.1f}, {session.pending} waiting, offsets {session.position}")

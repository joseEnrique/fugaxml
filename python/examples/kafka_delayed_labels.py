"""Readings and their labels from two Kafka topics, with recovery.

Needs a broker and `pip install confluent-kafka` (not a dependency of
FugaxML). Guide: docs/streaming-kafka.md.

    python kafka_delayed_labels.py topics localhost:9092 3
    python kafka_delayed_labels.py produce localhost:9092 3000
    python kafka_delayed_labels.py work localhost:9092 ./state

`topics` takes the replication factor as a fourth argument, and `work` the
port to serve Prometheus metrics on (`pip install prometheus-client`).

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
- The state folder may be shared by workers on several machines. A worker
  claims each partition it is given (`fugaxml.checkpoints.claim`); a worker
  that lost a partition without noticing cannot write its checkpoint.
- Predictions are published to a third topic after the checkpoint that
  holds them, keyed by the id of the reading. Published again after a
  crash, they are the same predictions.
"""
import json
import os
import signal
import sys
import time

import numpy as np
from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition

from fugaxml.checkpoints import CheckpointDamaged, StaleOwner, claim
from fugaxml.classifier import HoeffdingTree
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels
from fugaxml.preprocessing import EntityFeatures, Imputer, Pipeline, StandardScaler
from fugaxml.stream import Schema

SCHEMA = Schema(["machine", "t", "temperature", "pressure"], ["ok", "fail"])


def build_session(on_metric=None) -> DelayedLabels:
    def past(schema):
        return EntityFeatures(schema, values=["temperature"], entity="machine", time="t", differences=[1, 3], windows=[5], max_entities=10_000)

    model = Pipeline(SCHEMA, past, Imputer, StandardScaler, HoeffdingTree)
    # A reading or a label may be delivered twice, and a label may be read before its reading.
    return DelayedLabels(model, SCHEMA, max_pending=5_000, deduplicate=5_000, hold_labels=5_000, on_metric=on_metric)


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
        del past[:-3]                                  # only the last three are looked at: an endless stream stays small
        pressure = None if rng.random() < 0.1 else round(float(rng.normal(3, 0.5)), 3)
        yield "readings", machine, {"id": i, "machine": machine, "t": float(i), "temperature": round(float(level[machine]), 3), "pressure": pressure}
        if rng.random() < 0.9:
            due.append((i + int(rng.integers(1, 60)), machine, {"id": i, "fail": fail, "t": float(i) + 1.0}))
        for item in [d for d in due if d[0] <= i]:
            due.remove(item)
            yield "labels", item[1], item[2]
    for _, machine, payload in sorted(due, key=lambda d: d[0]):
        yield "labels", machine, payload


def produce(bootstrap: str, sequence, prefix: str = "", rate: float | None = None) -> int:
    """Produces the sequence (at `rate` messages a second, if given). A message is not counted as sent
    until every replica in sync has it, and a retry cannot write it twice."""
    producer = Producer({"bootstrap.servers": bootstrap, "broker.address.family": "v4", "acks": "all", "enable.idempotence": True})
    sent, start = 0, time.monotonic()
    for topic, machine, payload in sequence:
        while True:
            try:
                producer.produce(prefix + topic, key=str(machine), value=json.dumps(payload))   # the key decides the partition
                break
            except BufferError:                        # the brokers are slow or away: wait for room
                producer.poll(0.5)
        sent += 1
        if sent % 1_000 == 0:
            producer.poll(0)
        if rate is not None and sent / rate > time.monotonic() - start:
            producer.poll(sent / rate - (time.monotonic() - start))
    while producer.flush(10):                          # until every message is acknowledged
        pass
    return sent


class Worker:
    """Consumes the two topics, keeps one session per partition under `state` and publishes the predictions."""

    def __init__(self, bootstrap: str, state: str, group: str = "fugaxml-example", prefix: str = "", checkpoint_every: int = 500,
                 checkpoint_seconds: float = 5.0, metrics_port: int | None = None):
        self.topics, self.predictions = (prefix + "readings", prefix + "labels"), prefix + "predictions"
        self.state, self.checkpoint_every, self.checkpoint_seconds = state, checkpoint_every, checkpoint_seconds
        self.sessions, self.offsets, self.since, self.saved_at, self.owners, self.unpublished = {}, {}, {}, {}, {}, {}
        self.handled, self.stale, self.recovered, self.restarted, self.failed, self.stopping = 0, 0, 0, 0, [], False
        self.levels, self.lag, self.levels_at = {}, {}, 0.0   # what the metrics show, read by this thread: the other gets copies
        self.metrics = self._serve_metrics(metrics_port) if metrics_port else None
        common = {"bootstrap.servers": bootstrap, "broker.address.family": "v4"}
        self.consumer = Consumer({
            **common, "group.id": group,
            "enable.auto.commit": False,                     # offsets are committed after the state that reflects them is saved
            "auto.offset.reset": "earliest",
            "partition.assignment.strategy": "range",        # the same partition numbers of both topics go to the same worker
            "session.timeout.ms": 6_000,
        })
        # acks from every replica in sync, and retries that cannot write a prediction twice in a row
        self.producer = Producer({**common, "acks": "all", "enable.idempotence": True})
        self.consumer.subscribe(list(self.topics), on_assign=self._assigned, on_revoke=self._revoked, on_lost=self._lost)

    def _folder(self, partition: int) -> str:
        return os.path.join(self.state, f"partition-{partition}")

    # -- partitions come and go ----------------------------------------------------------------------------
    def _restore(self, partition: int) -> DelayedLabels:
        folder, on_metric = self._folder(partition), None
        if self.metrics:
            on_metric = self.metrics["exporter"](self.metrics["registry"], labels={"partition": str(partition)})[0]
        if not (os.path.exists(folder) or os.path.exists(folder + ".old")):
            session = build_session(on_metric)
        else:
            try:
                session = DelayedLabels.from_checkpoint(folder, on_metric=on_metric)   # the previous checkpoint, if this one is damaged
                self.recovered += session.recovered is not None
            except CheckpointDamaged as damage:
                # Neither checkpoint can be used. Set them aside for whoever investigates and read the
                # partition again from the start of the topics: what the brokers still keep is learned again.
                for path in (folder, folder + ".old"):
                    if os.path.exists(path):
                        os.rename(path, f"{path}.damaged-{int(time.time())}")
                print(f"partition {partition}: {damage}; starting again from the topics", file=sys.stderr, flush=True)
                session, self.restarted = build_session(on_metric), self.restarted + 1
        return session

    def _assigned(self, consumer, partitions) -> None:
        for partition in sorted({p.partition for p in partitions}):
            os.makedirs(self.state, exist_ok=True)
            self.owners[partition] = claim(self._folder(partition))      # from now on, an older owner cannot write here
            session = self.sessions[partition] = self._restore(partition)
            position = session.position or {}
            self.offsets[partition], self.since[partition], self.saved_at[partition] = dict(position.get("offsets", {})), 0, time.monotonic()
            self.unpublished[partition] = []
            self._publish(position.get("predictions", []))               # they may not have gone out before the crash; the same ones again
        for p in partitions:                                 # read from where the restored state stopped, whatever the group committed
            p.offset = self.offsets[p.partition].get(p.topic, 0)
        consumer.assign(partitions)

    def _revoked(self, consumer, partitions) -> None:      # a rebalance: hand the partitions over with their state saved
        for partition in sorted({p.partition for p in partitions}):
            if partition in self.sessions:
                self.checkpoint(partition)
            self._drop(partition)

    def _lost(self, consumer, partitions) -> None:         # they are already someone else's: save nothing
        for partition in {p.partition for p in partitions}:
            self._drop(partition)

    def _drop(self, partition: int) -> None:
        for held in (self.sessions, self.offsets, self.owners, self.unpublished, self.levels):
            held.pop(partition, None)
        self.lag = {key: behind for key, behind in self.lag.items() if key[0] != partition}

    # -- saving and publishing -----------------------------------------------------------------------------
    def checkpoint(self, partition: int) -> None:
        """Saves the session with its offsets and the predictions made since the last checkpoint, then
        publishes those predictions. In that order: a prediction is published only when the state it
        came from can no longer be lost, so what is published twice is published the same."""
        position = {"offsets": dict(self.offsets[partition]), "predictions": self.unpublished[partition]}
        try:
            self.sessions[partition].save_checkpoint(self._folder(partition), position=position, owner=self.owners[partition])
        except StaleOwner:                                   # the partition went to another worker and this one had not noticed
            self.stale += 1
            self._drop(partition)
            return
        self._publish(self.unpublished[partition])
        self.unpublished[partition], self.since[partition], self.saved_at[partition] = [], 0, time.monotonic()
        if self.offsets[partition]:
            try:                                             # for monitoring only: nothing is restored from the group's offsets
                self.consumer.commit(offsets=[TopicPartition(topic, partition, offset) for topic, offset in self.offsets[partition].items()],
                                     asynchronous=False)
            except KafkaException:
                pass

    def _publish(self, predictions) -> None:
        """Returns when the brokers have every prediction: the next checkpoint must not replace this one before."""
        for key, prediction in predictions:
            self.producer.produce(self.predictions, key=str(key), value=json.dumps({"id": key, "prediction": prediction}),
                                  on_delivery=lambda error, message: error and self.failed.append(error))
        while self.producer.flush(10):                       # brokers away: wait; the group will take the partitions if it is long
            pass
        if self.failed:
            raise RuntimeError(f"{len(self.failed)} predictions could not be published: {self.failed[0]}")   # a restart publishes them again

    # -- the loop ------------------------------------------------------------------------------------------
    def handle(self, message) -> None:
        partition, data = message.partition(), json.loads(message.value())
        session = self.sessions.get(partition)
        if session is None:                                  # of a partition this worker just dropped
            return
        if message.topic() == self.topics[0]:
            pressure = float("nan") if data["pressure"] is None else data["pressure"]
            x = [data["machine"], data["t"], data["temperature"], pressure]
            prediction = session.predict(data["id"], Instance.from_array(SCHEMA, x), timestamp=data["t"])
            self.unpublished[partition].append((data["id"], None if prediction is None else int(prediction)))
        else:
            session.label(data["id"], data["fail"], timestamp=data["t"])
        self.offsets[partition][message.topic()] = message.offset() + 1
        self.since[partition] += 1
        self.handled += 1
        if self.since[partition] >= self.checkpoint_every:
            self.checkpoint(partition)

    def run(self, idle_seconds: float | None = 10.0, stop_after: int | None = None) -> None:
        """Works until nothing arrives for `idle_seconds` (None: for ever) or a SIGTERM or SIGINT comes, then
        saves and leaves the group; or until `stop_after` messages (then returns at once, as a crash would)."""
        for name in ("SIGTERM", "SIGINT"):
            signal.signal(getattr(signal, name), lambda *_: setattr(self, "stopping", True))
        last = time.monotonic()
        while not self.stopping and (idle_seconds is None or time.monotonic() - last < idle_seconds):
            message = self.consumer.poll(0.5)
            now = time.monotonic()
            for partition in [p for p in self.sessions if self.since[p] and now - self.saved_at[p] >= self.checkpoint_seconds]:
                self.checkpoint(partition)                   # a quiet partition still publishes its predictions in time
            if self.metrics and now - self.levels_at >= 2.0:  # the metrics are served by another thread, which must not touch
                self._measure(now)                           # the sessions or the consumer
            if message is None:
                continue
            if message.error():
                if message.error().fatal():
                    raise RuntimeError(message.error())
                continue                                     # a broker away, a leader that moved: the client retries
            self.handle(message)
            last = time.monotonic()
            if stop_after is not None and self.handled >= stop_after:
                return
        for partition in list(self.sessions):
            self.checkpoint(partition)
        self.consumer.close()

    # -- metrics -------------------------------------------------------------------------------------------
    def _measure(self, now: float) -> None:
        lag = {}
        for partition, offsets in self.offsets.items():
            for topic in self.topics:
                try:                                         # the end of the partition as the client last heard it: no request
                    end = self.consumer.get_watermark_offsets(TopicPartition(topic, partition), cached=True)[1]
                except KafkaException:
                    continue
                if end >= 0:
                    lag[partition, topic] = max(0, end - offsets.get(topic, 0))
        levels = {p: {**s.gauges(), "accuracy": s.evaluator.accuracy() if s.labelled else None} for p, s in self.sessions.items()}
        self.levels, self.lag, self.levels_at = levels, lag, now

    def _serve_metrics(self, port: int) -> dict:
        from prometheus_client import CollectorRegistry, start_http_server
        from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from prometheus_metrics import exporter              # the example next to this one

        worker, registry = self, CollectorRegistry()

        class Levels:
            def collect(self):
                yield GaugeMetricFamily("fugaxml_worker_partitions", "partitions this worker owns", len(worker.sessions))
                yield CounterMetricFamily("fugaxml_worker_messages", "messages handled", worker.handled)
                yield CounterMetricFamily("fugaxml_worker_stale_writes", "checkpoints refused because the partition had moved", worker.stale)
                yield CounterMetricFamily("fugaxml_worker_recovered_checkpoints", "damaged checkpoints replaced by the previous one", worker.recovered)
                yield CounterMetricFamily("fugaxml_worker_restarted_partitions", "partitions read again from the start: no checkpoint could be used", worker.restarted)
                lag = GaugeMetricFamily("fugaxml_worker_lag", "messages not yet handled", labels=["partition", "topic"])
                age = GaugeMetricFamily("fugaxml_worker_checkpoint_age_seconds", "time since the last checkpoint", labels=["partition"])
                for partition in list(worker.levels):
                    age.add_metric([str(partition)], time.monotonic() - worker.saved_at.get(partition, time.monotonic()))
                for (partition, topic), behind in list(worker.lag.items()):
                    lag.add_metric([str(partition), topic], behind)
                yield lag
                yield age
                families = {}
                for partition, levels in list(worker.levels.items()):
                    for name, value in levels.items():
                        if value is not None:
                            families.setdefault(name, GaugeMetricFamily("fugaxml_" + name, name, labels=["partition"])).add_metric([str(partition)], value)
                yield from families.values()

        registry.register(Levels())
        start_http_server(port, registry=registry)
        return {"exporter": exporter, "registry": registry}


if __name__ == "__main__":
    command, bootstrap = sys.argv[1], sys.argv[2]
    if command == "topics":
        from confluent_kafka.admin import AdminClient, NewTopic

        admin = AdminClient({"bootstrap.servers": bootstrap, "broker.address.family": "v4"})
        replicas = int(sys.argv[4]) if len(sys.argv) > 4 else 1
        new = [NewTopic(name, num_partitions=int(sys.argv[3]), replication_factor=replicas) for name in ("readings", "labels", "predictions")]
        for future in admin.create_topics(new).values():
            future.result()
        print("topics readings, labels and predictions created with", sys.argv[3], "partitions each")
    elif command == "produce":
        print(produce(bootstrap, messages(int(sys.argv[3]))), "messages produced")
    else:
        forever = os.environ.get("FUGAXML_RUN_FOREVER") == "1"          # a service: until SIGTERM
        worker = Worker(bootstrap, sys.argv[3], metrics_port=int(sys.argv[4]) if len(sys.argv) > 4 else None)
        worker.run(idle_seconds=None if forever else 10.0)
        for partition in sorted(name for name in os.listdir(sys.argv[3]) if name[len("partition-"):].isdigit()):
            session = DelayedLabels.from_checkpoint(os.path.join(sys.argv[3], partition))
            print(f"{partition}: {session.labelled} labelled, accuracy {session.evaluator.accuracy():.1f}, {session.pending} waiting, "
                  f"offsets {session.position['offsets']}")

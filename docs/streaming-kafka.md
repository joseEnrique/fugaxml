# Readings and labels from Kafka, with recovery

A complete worker that reads sensor readings from one Kafka topic and
their labels from another, predicts, publishes its predictions to a
third, learns when each label arrives, and continues after a crash, a
rebalance, a broker that goes away or a damaged checkpoint without losing
or repeating work. Several workers on several machines share the work.
It is an example to copy and adapt, in
[`python/examples/kafka_delayed_labels.py`](../python/examples/kafka_delayed_labels.py):
FugaxML has no dependency on Kafka. It needs a broker and
`pip install confluent-kafka`.

The pieces it is made of are in the library and work with any source:
[`DelayedLabels`](evaluation-protocols.md#labels-that-arrive-later) with
`deduplicate`, `hold_labels` and `save_checkpoint`, and a
[`Pipeline`](examples/pipelines.md) with the history of each machine.

## Run it

```bash
python python/examples/kafka_delayed_labels.py topics localhost:9092 3
python python/examples/kafka_delayed_labels.py produce localhost:9092 3000
python python/examples/kafka_delayed_labels.py work localhost:9092 ./state
```

<!-- output -->
```text
topics readings, labels and predictions created with 3 partitions each
5701 messages produced
partition-0: 871 labelled, accuracy 96.9, 89 waiting, offsets {'labels': 871, 'readings': 960}
partition-1: 1125 labelled, accuracy 95.2, 128 waiting, offsets {'labels': 1125, 'readings': 1253}
partition-2: 705 labelled, accuracy 97.3, 82 waiting, offsets {'labels': 705, 'readings': 787}
```

The worker stops when nothing arrives for ten seconds. Run it again and it
prints the same lines: it restores its state, finds nothing new and
changes nothing. The data is synthetic: twelve machines, a failure when
the temperature of a machine has risen over its last three readings, a
label for nine readings of ten, up to sixty readings later.

## How it is built

**Partitioning by machine.** Both topics are produced with the machine as
the key and have the same number of partitions. The readings and the
labels of a machine are then in the partition with the same number of
each topic. The consumer uses the `range` assignor, which gives the same
partition numbers of both topics to the same worker.

**One session per partition.** The worker keeps a `DelayedLabels` session
for each partition number it owns. Everything about a machine is in the
session of its partition: its history of readings (`EntityFeatures`), the
model, the readings waiting for a label, the metrics.

```python
def build_session() -> DelayedLabels:
    def past(schema):
        return EntityFeatures(schema, values=["temperature"], entity="machine", time="t", differences=[1, 3], windows=[5], max_entities=10_000)

    model = Pipeline(SCHEMA, past, Imputer, StandardScaler, HoeffdingTree)
    # A reading or a label may be delivered twice, and a label may be read before its reading.
    return DelayedLabels(model, SCHEMA, max_pending=5_000, deduplicate=5_000, hold_labels=5_000)
```

**Readings and labels are separate streams.** Kafka orders messages
within a partition of a topic, not between two topics: the label of a
reading can be consumed before the reading. `hold_labels` keeps such a
label until its reading is predicted and applies it then.

**The state holds its own position.** A checkpoint of a session stores
the offsets consumed so far, in the same step as the state:

```python
def checkpoint(self, partition: int) -> None:
    position = {"offsets": dict(self.offsets[partition]), "predictions": self.unpublished[partition]}
    try:
        self.sessions[partition].save_checkpoint(self._folder(partition), position=position, owner=self.owners[partition])
    except StaleOwner:                                   # the partition went to another worker and this one had not noticed
        self.stale += 1
        self._drop(partition)
        return
    self._publish(self.unpublished[partition])
    ...                                                  # then the offsets are committed to the group, for monitoring only
```

When partitions are assigned, the worker claims each one, restores its
session and seeks to the offsets in it, whatever the group has committed:

```python
def _assigned(self, consumer, partitions) -> None:
    for partition in sorted({p.partition for p in partitions}):
        self.owners[partition] = claim(self._folder(partition))      # from now on, an older owner cannot write here
        session = self.sessions[partition] = self._restore(partition)
        position = session.position or {}
        self.offsets[partition] = dict(position.get("offsets", {}))
        self._publish(position.get("predictions", []))               # they may not have gone out before the crash; the same ones again
    for p in partitions:                                 # read from where the restored state stopped, whatever the group committed
        p.offset = self.offsets[p.partition].get(p.topic, 0)
    consumer.assign(partitions)
```

So the state and the position always agree. After a crash, the messages
since the last checkpoint are read again by a session that has not seen
them, and the result is the one of a run without the crash. The offsets
committed to the broker are for monitoring (consumer lag); nothing is
restored from them.

**Rebalancing.** When a partition is revoked, the worker saves its session
before giving it up; the worker that receives it restores it. If a
partition is lost without notice, nothing is saved: the last checkpoint is
the truth.

**Predictions are published after the checkpoint that holds them.** The
predictions made since the last checkpoint wait in memory and are saved
inside the next one (`position["predictions"]`); only when that
checkpoint is on the disk are they produced to the `predictions` topic,
with the id of the reading as the key, by an idempotent producer that
waits for every in-sync replica. If the worker dies between the two
steps, the worker that restores the checkpoint publishes them again: the
same ids with the same values. A reading is never published with two
different predictions, which is what would happen if a prediction went
out first and the reading were predicted again, after a crash, by a model
that had learned something else in between.

**Several machines.** The state folder is shared by the workers (a
network file system; a `ReadWriteMany` volume in Kubernetes). A worker
that is given a partition claims it (`fugaxml.checkpoints.claim`), which
gives it a number higher than every earlier owner's; a worker that lost
the partition without noticing (it was frozen, or cut off from the
brokers) has an older number, and its checkpoint is refused
(`StaleOwner`): it drops the partition and saves nothing.

**A damaged checkpoint.** Every checkpoint carries a manifest with a hash
of each file. If the newest one of a partition is damaged, the previous
one is restored and the messages since it are read again. If both are
damaged, the worker sets them aside (`partition-N.damaged-<time>`) and
starts that partition from the beginning of the topics: what the brokers
still keep is learned again. Both cases are counted in the metrics.

**Brokers that go away.** The worker does not stop for an error that the
client can recover from: with three brokers, replication factor 3 and
`min.insync.replicas=2`, one broker can be killed at a time and the
workers carry on. Publishing waits until the brokers have the predictions.

**Duplicates.** A producer that retries can write a message twice.
`deduplicate` remembers the last keys: a repeated reading returns the
first prediction without asking the model, and a repeated label is
ignored.

## What is guaranteed, and what is not

- **Every label is learned once**, and every reading predicted once, also
  across a crash and a rebalance. The test below checks it against a
  broker.
- **A reading is published with one prediction.** After a crash,
  predictions may be published a second time, with the same value: a
  consumer of the `predictions` topic can keep the last message for each
  key (a compacted topic does it by itself). The tests read the whole
  topic after killing workers and brokers and find no reading with two
  values.
- **Results depend on the interleaving of the two topics.** Two runs over
  the same topics can consume labels and readings in a different order and
  learn in a different order. A single run, interrupted or not, is
  consistent with itself.
- **The state folder must reach the worker that gets the partition.** With
  several machines it has to be shared storage, or a worker that receives
  a partition without its folder starts that partition from the beginning
  of the topics. The claim of a partition needs a file system with atomic
  exclusive creation (see [checkpoints](examples/checkpoints.md#two-workers-one-checkpoint)).
- **The claim is a fence, not a lock.** A worker frozen exactly between
  the check and the rename of its checkpoint can still write it. The
  checkpoint holds its own offsets, so the worker that restores it reads
  again from there: work is redone, nothing is learned twice or skipped.
- **Duplicates are recognised within the last `deduplicate` labelled
  readings**, and labels wait for their reading up to `hold_labels`.
  Beyond those limits a repeated pair is a new observation and an early
  label is dropped (`unknown`).
- **Work since the last checkpoint is redone after a crash**: at most
  `checkpoint_every` messages per partition (500), or what arrived in
  `checkpoint_seconds` (5) if that is less.
- **Predictions reach the topic after their checkpoint**, so up to that
  much later than they were made. A consumer that needs each prediction
  at once must take it from the worker another way and accept that it can
  change after a crash.

## Test

`python/tests/test_kafka_example.py` runs against a real broker when
`FUGAXML_KAFKA=host:port` is set, and is skipped otherwise. It produces
3,000 readings and their labels for twelve machines on three partitions,
sixty messages twice; a worker dies after 333 messages without saving;
two workers take over, the second joining while the first works. It then
checks that every label was used exactly once, that the readings without
a label are waiting, that the sixty repetitions were recognised, that each
machine lives in one partition, and that the offsets in the state equal
the end of every partition and the offsets committed by the group.

```bash
docker run -d --rm --name kafka -p 127.0.0.1:9092:9092 apache/kafka:latest
FUGAXML_KAFKA=127.0.0.1:9092 pytest python/tests/test_kafka_example.py
```

### With three brokers, failures and several hosts

`python/examples/kafka_cluster.sh up` starts three brokers in Docker
(`kill N`, `start N` and `down` do the rest). With them,
`python/tests/test_kafka_reliability.py` kills each broker in turn while
two workers run; freezes a worker until the group gives its partitions to
another, and lets it wake up; damages the newest checkpoint of a
partition, and then both; and, when `FUGAXML_WORKER_IMAGE` names the
image of `deploy/kubernetes/Dockerfile`, runs the workers as containers
with their own host names that share only the state folder, kills one
and freezes another. After each, it checks the invariants above and
reads the `predictions` topic from the start.

```bash
python/examples/kafka_cluster.sh up
export FUGAXML_KAFKA=127.0.0.1:29092,127.0.0.1:29093,127.0.0.1:29094 FUGAXML_KAFKA_REPLICAS=3 FUGAXML_KAFKA_CLUSTER=1
pytest python/tests/test_kafka_example.py python/tests/test_kafka_reliability.py
```

## Run it as a service

- **Metrics.** `work <bootstrap> <state> 8000` serves Prometheus metrics on
  port 8000: partitions owned, messages handled, lag by partition, the age
  of each checkpoint, stale writes refused, checkpoints recovered and
  partitions restarted, and the gauges of each session (waiting, labelled,
  expired, checkpoint size and time).
- **Grafana.** [`deploy/grafana`](../deploy/grafana/README.md) has a
  dashboard for those metrics.
- **Kubernetes.** [`deploy/kubernetes`](../deploy/kubernetes/README.md) has
  the image and the manifests: three replicas on a shared volume, stopped
  one at a time.
- With `FUGAXML_RUN_FOREVER=1` the worker runs until SIGTERM, on which it
  saves its partitions and leaves the group; without it, it stops when
  nothing arrives for ten seconds, as in the example above.

Measurements are in the reports of the
[session](reports/2026-12-22-session.md) and of
[production reliability](reports/2026-12-28-production-reliability.md).

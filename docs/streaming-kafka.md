# Readings and labels from Kafka, with recovery

A complete worker that reads sensor readings from one Kafka topic and
their labels from another, predicts, learns when each label arrives, and
continues after a crash or a rebalance without losing or repeating work.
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
topics readings and labels created with 3 partitions each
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
    self.sessions[partition].save_checkpoint(self._folder(partition), position=dict(self.offsets[partition]))
    if self.offsets[partition]:
        self.consumer.commit(offsets=[TopicPartition(topic, partition, offset) for topic, offset in self.offsets[partition].items()],
                             asynchronous=False)
```

When partitions are assigned, the worker restores each session and seeks
to the offsets in it, whatever the group has committed:

```python
def _assigned(self, consumer, partitions) -> None:
    for partition in sorted({p.partition for p in partitions}):
        folder = self._folder(partition)
        saved = os.path.exists(folder) or os.path.exists(folder + ".old")
        self.sessions[partition] = DelayedLabels.from_checkpoint(folder) if saved else build_session()
        self.offsets[partition], self.since[partition] = dict(self.sessions[partition].position or {}), 0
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

**Duplicates.** A producer that retries can write a message twice.
`deduplicate` remembers the last keys: a repeated reading returns the
first prediction without asking the model, and a repeated label is
ignored.

## What is guaranteed, and what is not

- **Every label is learned once**, and every reading predicted once, also
  across a crash and a rebalance. The test below checks it against a
  broker.
- **Predictions that were published may be published again.** After a
  crash the readings since the last checkpoint are predicted again. They
  get the same predictions only if the same labels had been consumed
  before them, and the order between the two topics is not fixed. If you
  publish predictions, publish them with the reading's id so that a
  consumer can ignore the repetition.
- **Results depend on the interleaving of the two topics.** Two runs over
  the same topics can consume labels and readings in a different order and
  learn in a different order. A single run, interrupted or not, is
  consistent with itself.
- **The state folder must reach the worker that gets the partition.** With
  several machines it has to be shared storage, or a worker that receives
  a partition without its folder starts that partition from the beginning
  of the topics.
- **Duplicates are recognised within the last `deduplicate` labelled
  readings**, and labels wait for their reading up to `hold_labels`.
  Beyond those limits a repeated pair is a new observation and an early
  label is dropped (`unknown`).
- **Work since the last checkpoint is redone after a crash**: at most
  `checkpoint_every` messages per partition.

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

Measurements are in the
[report](reports/2026-12-22-session.md).

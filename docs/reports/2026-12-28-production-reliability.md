# Production reliability: checkpoints and the Kafka worker under failures (0.9.0)

What was asked for this part of 0.9.0, and where each item is answered:

| Item | Answer |
|---|---|
| Recovery between different hosts | workers as containers with their own host names that share only the state folder: [Hosts](#hosts) |
| Checkpoints on shared storage | an owner number taken by exclusive creation; the shared storage was a folder mounted in every container, not NFS |
| Compatibility and migration between versions | 0.9 reads the session checkpoints of 0.8.0 and continues with the same predictions; 0.8.0 refuses those of 0.9 by their number |
| Atomic writing of checkpoints | temporary folder, flush, rename; a writer killed at 40 moments |
| Recovery from corrupt checkpoints | a manifest with hashes; 71 kinds of damage; the previous checkpoint is restored |
| Broker failure tests | three brokers, each killed in turn; 127 broker kills in the long run |
| Preventing writes from old partition owners | `claim` and `StaleOwner`; a frozen worker |
| Idempotent publication of predictions | published after the checkpoint that holds them; no reading with two values in 44 million |
| 24-hour stability test | **20.4 hours**, not 24: [the long run](#the-long-run) |
| Kubernetes deployment example | `deploy/kubernetes`; valid against the schemas, image run with Docker, **not applied to a cluster** |
| Grafana dashboard | `deploy/grafana`; loaded in Grafana 13.4.1, its 38 queries run |

Guides: [`docs/examples/checkpoints.md`](../examples/checkpoints.md),
[`docs/streaming-kafka.md`](../streaming-kafka.md). Reasons:
`docs/DECISIONS.md`, section 16.

## Protocol

One machine: 16 virtual cores (QEMU, no AVX), 7.7 GiB, Linux 6.1. Python
3.11.2, confluent-kafka 2.16.2, `apache/kafka:latest` in Docker (KRaft):
three brokers, each a broker and a controller, 384 MiB of heap; topics
with replication factor 3 and `min.insync.replicas=2`
(`python/examples/kafka_cluster.sh`). Everything ran on this machine:
"hosts" are containers, and a broker "failure" is a container killed.

## Checkpoints (`python/tests/test_checkpoints.py`, 7 tests)

- **Damage.** A checkpoint is damaged in 71 ways (a bit flipped, a file
  cut short, a file removed; in each file and in the manifest). Each time
  `verify` refuses it and `from_checkpoint` restores the previous one with
  a warning. The first version of this test found a hole: a flip inside
  `MANIFEST.json` could go unnoticed. The manifest now carries a hash of
  itself.
- **A writer killed.** A process is killed with SIGKILL at 40 moments of a
  save: the folder is always the previous checkpoint or the new one,
  whole.
- **Owners.** 800 claims made at once from several processes get 800
  different numbers; a checkpoint saved with a number that is no longer
  the highest raises `StaleOwner` and writes nothing.
- **Versions.** A session saved by 0.8.0 (the fixture
  `python/tests/data/session_0.8`) is restored and gives, from there on,
  the predictions that 0.8.0 gives. 0.8.0 given a checkpoint of 0.9 says
  `checkpoint format 2 (written by fugaxml 0.9.0) is newer than this
  version reads (1)`.
- Model files are replaced in one step; `keep_previous`, `verify` and the
  command line do what the guide says.

## Against three brokers (`python/tests/test_kafka_reliability.py`)

- The test of the example (`test_kafka_example.py`) passes with
  replication factor 3.
- Each broker is killed in turn while two workers run, and started again.
- A worker is frozen until the group gives its partitions to the other,
  and then continued.
- The newest checkpoint of a partition is damaged (the previous one is
  used), and then both (the partition starts again from the topics).

After each: every label was learned once, every reading has a prediction,
and of 3,000 readings none was published with two different predictions.

The frozen-worker test was repeated five times: the frozen worker had 3,
3, 3, 3 and 0 checkpoints refused (in the fifth run it noticed the
rebalance before saving anything).

**What the fence is worth.** With the owner check disabled in the
library, the frozen-worker test still passes. A stale checkpoint carries
its own offsets, so the worst it does is take the new owner back to an
older, consistent point: work is done again, nothing is learned twice.
The fence prevents that lost work; it is the unit test above, not the
Kafka test, that shows it refuses.

## Hosts

The image of `deploy/kubernetes/Dockerfile` ran as two containers,
`host-a` and `host-b`, on the Docker network of the brokers, with the
state folder mounted in both. `host-a` was killed and `host-b` paused
until the group moved its partitions, then resumed: 2 stale writes
refused, and the same invariants hold. This ran with the code as it was
before the long run; it was not repeated after the worker's metrics were
extended.

Limit: the two "hosts" share a kernel and a local file system. NFS is not
available in this machine's kernel, so the claim of a partition was not
tried on a network file system.

## What a checkpoint costs

`docs/reports/reliability/bench_checkpoint.py`, medians, results in
`checkpoint_cost.jsonl`; 0.8.0 is the release from PyPI in another
environment. Measured while the long run below was active.

| Session | Save, 0.8.0 | Save, 0.9.0 | Save, 0.9.0 without the previous | Restore, 0.8.0 | Restore, 0.9.0 | Bytes | On disk, 0.9.0 |
|---|---|---|---|---|---|---|---|
| pipeline with a Hoeffding tree, 500 waiting | 2.36 ms | 7.34 ms | 7.14 ms | 1.59 ms | 2.34 ms | 161,189 | 322,377 |
| the same, 5,000 waiting | 30.01 ms | 36.12 ms | 34.60 ms | 11.92 ms | 23.56 ms | 1,223,341 | 2,446,683 |
| adaptive random forest of 10 trees, 5,000 waiting | 14.42 ms | 20.20 ms | 20.74 ms | 6.76 ms | 7.93 ms | 658,343 | 1,316,687 |

A save costs 5 to 6 ms more than in 0.8.0 (the flush to the disk and the
hashes), whatever the size. A restore reads every file twice (once to
check it). Keeping the previous checkpoint doubles the disk and costs no
time.

## The long run

`docs/reports/reliability/soak.py`: three workers on three partitions and
three brokers; a producer of readings and labels; a verifier that reads
the predictions topic all the time. Every 170 seconds one failure, chosen
with a seeded generator: a worker killed with SIGKILL and started again; a
worker stopped for 14 seconds and continued; a broker killed and started
after 20 seconds; a file of a current checkpoint changed and the workers
killed. Worker 0 is never killed or stopped by the script: its memory is
the measure of growth. At the end the producer stops, the workers finish
what is left, and the totals are compared.

**It ran 20.4 hours, not 24.** It was started on 2026-12-27 at 18:06 UTC
for 24 hours and was stopped by hand at 20.43 hours, to close the work
with the result so far. Its controller was killed and its ending was run
by hand with the same steps (`reliability/soak_finish.py`: producer
stopped, workers drained and stopped on SIGTERM, verification, summary),
so the numbers below are complete for those 20.4 hours. The exit status
of each worker could not be collected that way; "died by themselves"
below is what the controller recorded while it ran. A full 24 hours was
not run.

**The rate was 600 readings a second, not the 150 asked for.** The
producer's limiter waits with the Kafka client's `poll`, which returns as
soon as an acknowledgement arrives. The totals below are measured.

Results: `reliability/soak_summary.json`, `soak_events.jsonl` (every
failure, with its time) and `soak_samples.jsonl` (one sample of every ten:
one each ten minutes).

| | |
|---|---|
| Readings produced | 44,169,737 |
| Labels produced | 39,751,686 |
| Failures injected | 432: 162 workers killed, 101 frozen, 127 brokers killed, 42 checkpoints damaged |
| Workers that died by themselves | 0 |
| Labels learned | 39,751,686: each one once |
| Readings without a label | 4,418,051 = 4,403,062 expired + 14,989 still waiting |
| Labels for unknown readings, repeated readings | 0, 0 |
| Readings with a prediction in the topic | 44,169,737: none missing |
| Published more than once | 255,989 readings (0.58 %) |
| Published with two different values | **0** |
| Stale writes refused | at least 84 |
| Restores from the previous checkpoint | at least 26 |
| Partitions started again from the topics | 0 |

"At least": the counters live in the workers, and a worker that is killed
takes its count with it; these are the sums of what the samples saw.

Worker 0 (one process for the whole run), from the samples:

| | Hour 1 | Hours 5 to 6 | Hours 10 to 11 | Hours 15 to 16 | Last hour |
|---|---|---|---|---|---|
| Resident memory, median | 58.4 MB | 64.8 MB | 63.2 MB | 61.9 MB | 61.1 MB |
| Size of a checkpoint | 2.85 MB | 2.86 MB | 2.88 MB | 2.80 MB | 2.88 MB |
| State folder, all partitions | 6.3 MB | 6.6 MB | 5.7 MB | 5.7 MB | 6.7 MB |

Its memory went from 53.9 MB at the start to a maximum of 64.9 MB and was
lower in the last hour than in the sixth: no growth over 20 hours and 28
million messages. A checkpoint took 46.7 ms on average in the first hour,
45.4 in the eleventh and 46.1 in the last (57,000 checkpoints by worker
0). Its lag was 2 messages in the median sample and 1,211 in the worst.

Two defects were found while building this test, in short runs, and fixed
before the long one: the session's levels were read by the HTTP thread of
the metrics while the loop changed them (scrapes failed), and asking the
Kafka consumer for watermarks from that thread blocked it forever (found
with a stack dump). The loop now measures both itself.

After the long run the worker was changed to export its accuracy and the
size of a model inside a pipeline, and the branch was moved onto the
current `main`. With that code the tests against three brokers passed
again, and a run of 5 minutes (190,666 readings, one worker frozen) gave
the same three invariants and no reading with two values.

## Grafana

Grafana 13.4.1 loaded the dashboard provisioned from
`deploy/grafana/fugaxml-worker.json`, with Prometheus scraping the three
workers. During the long run its 38 queries were sent through Grafana's
data source proxy: 28 returned data, and the empty ones showed that the
accuracy and the size of the model were not exported. With the code that
exports them, the 38 queries were sent to Prometheus during the
5-minute run: 32 return data. The 6 that do not are counters of things
that did not happen in that run (labels for unknown readings, repeated
readings and labels, training errors) and the drifts and model changes,
which a Hoeffding tree does not report. `python/tests/test_deploy.py`
checks that every metric a panel asks for is one the code exports.

## Kubernetes

`kubeconform -strict` against the Kubernetes 1.31.0 schemas: 8 resources
valid. The image was built and run with Docker (the hosts test). The
manifests were not applied to a cluster: probes, rolling updates and the
shared volume have not been seen working in Kubernetes.

## Limits

- One physical machine. No network partition between real hosts, no clock
  differences, no disk that fails.
- No NFS or other network file system.
- The long run was 20.4 hours and at one rate.
- The claim of a partition is a fence against a late writer, not a lock
  (`docs/DECISIONS.md`, 16.3).
- Predictions reach their topic after the checkpoint that holds them: up
  to 500 messages or 5 seconds after they were made.
- Kubernetes: validated, not run.

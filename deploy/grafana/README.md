# A Grafana dashboard for the Kafka worker

`fugaxml-worker.json` is a dashboard for the metrics that
[`python/examples/kafka_delayed_labels.py`](../../python/examples/kafka_delayed_labels.py)
serves when it is given a port (the guide is
[`docs/streaming-kafka.md`](../../docs/streaming-kafka.md)).

## Use it

1. Start each worker with a metrics port, and have Prometheus scrape them.
   [`prometheus.yml`](prometheus.yml) is a configuration for workers on one
   machine.
2. In Grafana: *Dashboards*, *New*, *Import*, upload `fugaxml-worker.json`
   and choose your Prometheus data source. Or provision it: copy the file
   to a folder that a dashboard provider reads.
3. The dashboard has two variables: the data source, and the Prometheus
   job (`fugaxml-worker` in the configuration above).

## What it shows

| Row | Panels |
|---|---|
| Now | workers up, partitions owned, messages a second, messages behind, accuracy, labels received |
| Traffic | messages handled by worker; messages behind and predictions and labels by partition |
| Model quality and labels | accuracy by partition; observations waiting for a label; label delay; labels that found nothing, and repeats |
| Latency | predict, learn, save a checkpoint, restore a checkpoint |
| Checkpoints and recovery | checkpoints refused to an old owner; damaged checkpoints replaced by the previous one; partitions started again from the topics; time since the last checkpoint; size of a checkpoint; memory; drifts and model changes |

What to watch: *Messages behind* growing (the workers do not keep up, or
one is stopped); *Oldest checkpoint* well over the checkpoint interval (a
worker cannot save: disk, or it lost its partition); any of the three
recovery counters above zero (each is one event to look into: the worker's
log says which partition).

## The metrics

| Metric | Labels | Meaning |
|---|---|---|
| `fugaxml_worker_partitions` | | partitions this worker owns |
| `fugaxml_worker_messages_total` | | readings and labels handled |
| `fugaxml_worker_lag` | `partition`, `topic` | messages in the topic after the worker's position |
| `fugaxml_worker_checkpoint_age_seconds` | `partition` | time since the partition was last saved |
| `fugaxml_worker_stale_writes_total` | | checkpoints refused because another worker had claimed the partition |
| `fugaxml_worker_recovered_checkpoints_total` | | restores that used the previous checkpoint because the newest was damaged |
| `fugaxml_worker_restarted_partitions_total` | | partitions started again from the topics because no checkpoint could be used |
| the metrics of a session, by `partition` | `partition` | what [`prometheus_metrics.py`](../../python/examples/prometheus_metrics.py) exports for a `DelayedLabels` session: predictions, labels, waiting observations, label delay, latencies, checkpoint size and time |

`python/tests/test_deploy.py` checks that every metric a panel asks for is
one the worker exports.

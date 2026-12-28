# The Kafka worker on Kubernetes

Three replicas of the worker of
[`python/examples/kafka_delayed_labels.py`](../../python/examples/kafka_delayed_labels.py)
that share the partitions of the topics and one volume for their state.
The guide to the worker is [`docs/streaming-kafka.md`](../../docs/streaming-kafka.md).

| File | What it is |
|---|---|
| `Dockerfile` | the image: Python, FugaxML, the Kafka client, the worker; runs as user 1000 |
| `worker.yaml` | ConfigMap (the brokers), PersistentVolumeClaim (the state), Deployment (3 replicas), PodDisruptionBudget, headless Service for the metrics |
| `kafka-dev.yaml` | one broker without storage and a job that creates the topics and produces 30,000 readings: to try the rest in a test cluster, not for production |

## 1. Build the image

From the root of the repository:

```bash
docker build -f deploy/kubernetes/Dockerfile -t fugaxml-worker:0.9.0 .
```

The image installs FugaxML from PyPI. To use a build of your own, put its
wheel in `deploy/kubernetes/wheels/` first (`maturin build --release --out
deploy/kubernetes/wheels`); a wheel there is preferred.

Make the image reachable by the cluster: push it to your registry and
change `image:` in `worker.yaml`, or load it into a local cluster
(`kind load docker-image fugaxml-worker:0.9.0`).

## 2. Storage

Every replica mounts the same volume, so the claim asks for
`ReadWriteMany`: NFS, CephFS, EFS, Azure Files and the like. Set
`storageClassName` in `worker.yaml` to a class of your cluster that
provides it. With a class that only gives `ReadWriteOnce` the replicas
must all run on one node.

The volume needs room for two checkpoints of each partition (the newest
and the previous one). The file system must create files exclusively in
one step for every client (see
[the checkpoints guide](../../docs/examples/checkpoints.md#two-workers-one-checkpoint));
object stores mounted as a folder do not.

## 3. Deploy

```bash
kubectl apply -f deploy/kubernetes/kafka-dev.yaml      # only to try it: a broker and sample data
kubectl apply -f deploy/kubernetes/worker.yaml
kubectl rollout status deployment/fugaxml-worker
```

With your own Kafka, set `KAFKA_BOOTSTRAP` in the ConfigMap and create the
topics `readings`, `labels` and `predictions` with the same number of
partitions. Use no more replicas than partitions: the rest would wait
without work.

## 4. See it work

```bash
kubectl logs -l app=fugaxml-worker --prefix --tail=5
kubectl port-forward deployment/fugaxml-worker 8000 &
curl -s localhost:8000/metrics | grep fugaxml_worker
```

`fugaxml_worker_partitions` is the number of partitions the pod owns and
`fugaxml_worker_lag` what it has left to read. The pods carry the
`prometheus.io/scrape` annotations; the dashboard is in
[`deploy/grafana`](../grafana/README.md).

## 5. Failures to try

```bash
kubectl get pods -l app=fugaxml-worker
kubectl delete pod <one of them>                               # a clean stop
kubectl delete pod <another> --grace-period=0 --force          # as a crash
kubectl rollout restart deployment/fugaxml-worker              # one replica at a time
```

A pod that is deleted gets SIGTERM: it saves its partitions and leaves the
group, and the other replicas take them with their state
(`terminationGracePeriodSeconds: 60`). A pod that is killed saves nothing:
the replica that takes its partitions restores the last checkpoint and
reads again from its offsets. Afterwards `fugaxml_worker_lag` goes back to
zero and the three recovery counters say what happened:
`fugaxml_worker_stale_writes_total`,
`fugaxml_worker_recovered_checkpoints_total` and
`fugaxml_worker_restarted_partitions_total`.

## 6. Remove it

```bash
kubectl delete -f deploy/kubernetes/worker.yaml -f deploy/kubernetes/kafka-dev.yaml
```

This deletes the volume claim and, with most storage classes, the state.

## What was checked

- The manifests are valid against the Kubernetes 1.31 schemas
  (`kubeconform -strict`).
- The image was built and run with Docker: two containers with their own
  host names that share only the state folder, one killed and one frozen
  until its partitions moved (`python/tests/test_kafka_reliability.py`
  with `FUGAXML_WORKER_IMAGE`).
- The manifests were **not** applied to a cluster for this release: the
  probes, the rolling update and the volume have not been seen working in
  Kubernetes. Treat them as a starting point to try in your test cluster.

Choices in `worker.yaml` worth knowing: the liveness probe is the metrics
endpoint, served by a thread of the worker process; the update strategy
replaces one replica at a time and never adds one (`maxSurge: 0`), so
partitions move once per replica; the container has a read-only root file
system and no capabilities, and writes only to the volume.

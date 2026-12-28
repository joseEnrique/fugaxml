"""A long run of the Kafka example under failures; samples and events go to a folder.

    python/examples/kafka_cluster.sh up
    python docs/reports/reliability/soak.py OUT HOURS [READINGS_PER_SECOND]

Three workers read from three brokers. Worker 0 is never touched: its memory
over the whole run is the measurement of growth. Every `EVERY` seconds one
of these happens to the others (seeded, written to events.jsonl):

    kill      a worker is killed with SIGKILL and started again
    freeze    a worker is stopped for 14 s (the group gives its partitions away) and continued
    broker    a broker is killed and started again after 20 s
    damage    a file of a current checkpoint is changed, and the workers that can be killed are

A verifier reads the predictions topic all the time. At the end the
producer stops, the workers finish what is left and stop on SIGTERM, and
summary.json says whether every label was learned once and every reading
has one prediction.
"""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
EXAMPLE = os.path.join(ROOT, "python", "examples", "kafka_delayed_labels.py")
CLUSTER = os.path.join(ROOT, "python", "examples", "kafka_cluster.sh")
BOOTSTRAP = "127.0.0.1:29092,127.0.0.1:29093,127.0.0.1:29094"
PREFIX, PARTITIONS, WORKERS, PORT, EVERY = "soak-", 3, 3, 8101, 170


def example():
    spec = importlib.util.spec_from_file_location("kafka_delayed_labels", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# -- the processes -------------------------------------------------------------------------------------------
def producer(out, rate):
    """Readings at `rate` a second, and their labels, until SIGTERM; then the counts go to produced.json."""
    k, stop = example(), []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    from confluent_kafka import Producer

    out_producer = Producer({"bootstrap.servers": BOOTSTRAP, "broker.address.family": "v4", "acks": "all", "enable.idempotence": True})
    counts, start = {"readings": 0, "labels": 0}, time.monotonic()
    for topic, machine, payload in k.messages(10 ** 12):
        if stop:
            break
        while True:
            try:
                out_producer.produce(PREFIX + topic, key=str(machine), value=json.dumps(payload))
                break
            except BufferError:
                out_producer.poll(0.5)
        counts[topic] += 1
        if topic == "readings":
            ahead = counts["readings"] / rate - (time.monotonic() - start)
            out_producer.poll(max(0.0, ahead))
            if counts["readings"] % 5000 == 0:
                json.dump(counts, open(os.path.join(out, "produced.partial.json"), "w"))
    while out_producer.flush(10):
        pass
    json.dump(counts, open(os.path.join(out, "produced.json"), "w"))


def worker(out, index):
    k = example()
    k.Worker(BOOTSTRAP, os.path.join(out, "state"), group=PREFIX + "group", prefix=PREFIX, metrics_port=PORT + index).run(idle_seconds=None)


def verifier(out):
    """Counts, for every reading id, how often its prediction was published and whether always the same."""
    from confluent_kafka import Consumer, TopicPartition

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    consumer = Consumer({"bootstrap.servers": BOOTSTRAP, "broker.address.family": "v4", "group.id": PREFIX + "verifier", "enable.auto.commit": False})
    consumer.assign([TopicPartition(PREFIX + "predictions", p, 0) for p in range(PARTITIONS)])
    times, value, differing, messages, last, quiet = np.zeros(1 << 20, np.uint8), np.full(1 << 20, -2, np.int8), 0, 0, time.monotonic(), 0.0
    while not (stop and quiet > 20):                              # after SIGTERM, until nothing has come for 20 s
        message = consumer.poll(1.0)
        if message is None or message.error():
            quiet += 1.0
        else:
            quiet, data = 0.0, json.loads(message.value())
            key, prediction = data["id"], -1 if data["prediction"] is None else data["prediction"]
            while key >= len(times):
                times, value = np.concatenate([times, np.zeros_like(times)]), np.concatenate([value, np.full_like(value, -2)])
            if times[key] and value[key] != prediction:
                differing += 1
            times[key], value[key], messages = min(255, times[key] + 1), prediction, messages + 1
        if time.monotonic() - last > 60 or (stop and quiet > 20):
            last = time.monotonic()
            json.dump({"messages": messages, "ids": int((times > 0).sum()), "more_than_once": int((times > 1).sum()), "differing": differing,
                       "highest": int(np.flatnonzero(times)[-1]) if messages else -1,
                       "missing_below_highest": int((times[:int(np.flatnonzero(times)[-1]) + 1] == 0).sum()) if messages else 0},
                      open(os.path.join(out, "verifier.json"), "w"))


# -- the run -------------------------------------------------------------------------------------------------
def spawn(out, role, *args):
    log = open(os.path.join(out, f"{role}{''.join(map(str, args))}.log"), "a")
    return subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--" + role, out, *map(str, args)], stdout=log, stderr=log)


def scrape(index):
    """A few series of a worker's metrics, summed over its partitions."""
    try:
        text = urllib.request.urlopen(f"http://127.0.0.1:{PORT + index}/metrics", timeout=5).read().decode()
    except Exception:
        return None
    wanted = ("fugaxml_worker_messages_total", "fugaxml_worker_stale_writes_total", "fugaxml_worker_recovered_checkpoints_total",
              "fugaxml_worker_restarted_partitions_total", "fugaxml_worker_partitions", "fugaxml_worker_lag", "fugaxml_pending", "fugaxml_model_bytes",
              "fugaxml_checkpoint_seconds_sum", "fugaxml_checkpoint_seconds_count", "fugaxml_checkpoint_bytes", "fugaxml_labelled_total",
              "fugaxml_expired_total", "fugaxml_train_errors_total")
    found = {}
    for line in text.split("\n"):
        name = line.split("{")[0].split(" ")[0]
        if name in wanted:
            found[name[len("fugaxml_"):]] = found.get(name[len("fugaxml_"):], 0.0) + float(line.rsplit(" ", 1)[1])
    return found


def rss_mb(pid):
    try:
        return round(next(int(line.split()[1]) for line in open(f"/proc/{pid}/status") if line.startswith("VmRSS")) / 1024, 1)
    except (OSError, StopIteration):
        return None


def folder_mb(path):
    total = 0
    for root, _, names in os.walk(path):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return round(total / 1e6, 2)


def main(out, hours, rate):
    from confluent_kafka.admin import AdminClient, NewTopic

    os.makedirs(out)
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP, "broker.address.family": "v4"})
    config = {"retention.bytes": str(300_000_000), "segment.bytes": str(50_000_000)}     # the brokers keep a bounded log of an endless stream
    for future in admin.create_topics([NewTopic(PREFIX + name, num_partitions=PARTITIONS, replication_factor=3, config=config)
                                       for name in ("readings", "labels", "predictions")]).values():
        future.result()
    rng, state, events, samples = np.random.default_rng(0), os.path.join(out, "state"), os.path.join(out, "events.jsonl"), os.path.join(out, "samples.jsonl")
    workers = [spawn(out, "worker", i) for i in range(WORKERS)]
    check, source = spawn(out, "verifier"), spawn(out, "producer", rate)
    start, next_event, next_sample, resume = time.time(), time.time() + EVERY, time.time() + 60, []

    def restart(i):
        workers[i].send_signal(signal.SIGKILL)
        workers[i].wait()
        workers[i] = spawn(out, "worker", i)

    while time.time() - start < hours * 3600:
        time.sleep(1)
        now = time.time()
        for at, action in [r for r in resume if r[0] <= now]:
            resume.remove((at, action))
            action()
        if now >= next_sample:
            next_sample += 60
            write(samples, {"hours": round((now - start) / 3600, 4), "rss_mb": [rss_mb(w.pid) for w in workers], "pids": [w.pid for w in workers],
                            "state_mb": folder_mb(state), "workers": [scrape(i) for i in range(WORKERS)],
                            "verifier": json.load(open(os.path.join(out, "verifier.json"))) if os.path.exists(os.path.join(out, "verifier.json")) else None,
                            "source_alive": source.poll() is None, "workers_alive": [w.poll() is None for w in workers]})
            for i, w in enumerate(workers):                         # a worker that died by itself is an error to count, then it is started again
                if w.poll() is not None:
                    write(events, {"hours": round((now - start) / 3600, 4), "event": "died", "worker": i, "status": w.returncode})
                    workers[i] = spawn(out, "worker", i)
        if now >= next_event:
            next_event += EVERY
            event, i = str(rng.choice(["kill", "freeze", "broker", "damage"], p=[0.4, 0.25, 0.25, 0.1])), int(rng.integers(1, WORKERS))
            row = {"hours": round((now - start) / 3600, 4), "event": event}
            if event == "kill":
                restart(i)
                row["worker"] = i
            elif event == "freeze":
                workers[i].send_signal(signal.SIGSTOP)
                resume.append((now + 14, lambda w=workers[i]: w.poll() is None and w.send_signal(signal.SIGCONT)))
                row["worker"] = i
            elif event == "broker":
                broker = int(rng.integers(1, 4))
                subprocess.run([CLUSTER, "kill", str(broker)])
                resume.append((now + 20, lambda b=broker: subprocess.run([CLUSTER, "start", str(b)])))
                row["broker"] = broker
            else:
                partition = int(rng.integers(PARTITIONS))
                path = os.path.join(state, f"partition-{partition}", str(rng.choice(["session.pkl", "learner.ckpt", "MANIFEST.json"])))
                try:
                    data = bytearray(open(path, "rb").read())
                    data[int(rng.integers(len(data)))] ^= 1 << int(rng.integers(8))
                    open(path, "wb").write(bytes(data))
                    row["file"] = os.path.relpath(path, state)
                except OSError as error:                            # it was being replaced at that moment
                    row["missed"] = str(error)
                for j in range(1, WORKERS):                         # whoever owns it restores it now, or it is replaced by the next checkpoint
                    restart(j)
            write(events, row)

    # the end: no more readings; the workers finish what is left, save and leave
    source.send_signal(signal.SIGTERM)
    source.wait(timeout=600)
    for _, action in resume:
        action()
    quiet, handled, waited = 0, None, 0
    while quiet < 6 and waited < 180:                              # a minute without a message handled (half an hour at most)
        time.sleep(10)
        now_handled = [(scrape(i) or {}).get("worker_messages_total") for i in range(WORKERS)]
        quiet, handled, waited = (quiet + 1 if now_handled == handled and None not in now_handled else 0), now_handled, waited + 1
    final = [scrape(i) for i in range(WORKERS)]
    for w in workers:
        w.send_signal(signal.SIGTERM)
    statuses = [w.wait(timeout=300) for w in workers]
    check.send_signal(signal.SIGTERM)
    check.wait(timeout=600)

    from fugaxml.evaluation import DelayedLabels

    sessions = [DelayedLabels.from_checkpoint(os.path.join(state, f"partition-{p}")) for p in range(PARTITIONS)]
    produced, seen = json.load(open(os.path.join(out, "produced.json"))), json.load(open(os.path.join(out, "verifier.json")))
    counted = [json.loads(line) for line in open(events)]
    summary = {
        "hours": hours, "readings_per_second": rate, "produced": produced, "worker_exit_statuses": statuses,
        "labelled": sum(s.labelled for s in sessions), "pending": sum(s.pending for s in sessions), "expired": sum(s.expired for s in sessions),
        "unknown_labels": sum(s.unknown for s in sessions), "held": sum(s.held for s in sessions),
        "duplicates": sum(s.duplicates + s.duplicate_labels for s in sessions), "accuracy": [round(s.evaluator.accuracy(), 2) for s in sessions],
        "predictions": seen, "events": {name: sum(e["event"] == name for e in counted) for name in ("kill", "freeze", "broker", "damage", "died")},
        "final_metrics": final, "state_mb": folder_mb(state),
    }
    summary["every_label_learned_once"] = summary["labelled"] == produced["labels"] and summary["unknown_labels"] == 0
    summary["every_reading_accounted_for"] = summary["pending"] + summary["expired"] + summary["labelled"] == produced["readings"]
    summary["every_reading_has_a_prediction"] = seen["ids"] == produced["readings"] and seen["missing_below_highest"] == 0
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    admin.delete_topics([PREFIX + name for name in ("readings", "labels", "predictions")])


if __name__ == "__main__":
    if sys.argv[1] == "--producer":
        producer(sys.argv[2], float(sys.argv[3]))
    elif sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "--verifier":
        verifier(sys.argv[2])
    else:
        main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 150.0)

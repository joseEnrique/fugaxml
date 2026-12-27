"""The Kafka example when brokers fail, a worker is frozen, and checkpoints are damaged.

Starts and kills brokers itself with `python/examples/kafka_cluster.sh` (three brokers in Docker):

    python/examples/kafka_cluster.sh up
    FUGAXML_KAFKA_CLUSTER=1 pytest python/tests/test_kafka_reliability.py
    python/examples/kafka_cluster.sh down
"""
import os
import signal
import subprocess
import threading
import time
import uuid

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("FUGAXML_KAFKA_CLUSTER") != "1", reason="set FUGAXML_KAFKA_CLUSTER=1 with the three brokers of kafka_cluster.sh up")
BOOTSTRAP = "127.0.0.1:29092,127.0.0.1:29093,127.0.0.1:29094"
CLUSTER = os.path.join(os.path.dirname(__file__), "..", "examples", "kafka_cluster.sh")
os.environ.setdefault("FUGAXML_KAFKA", BOOTSTRAP)
os.environ.setdefault("FUGAXML_KAFKA_REPLICAS", "3")

import test_kafka_example as base  # noqa: E402  (reads the two variables above)


@pytest.fixture
def run(tmp_path):
    from confluent_kafka.admin import AdminClient

    example, prefix, state = base.load(), f"fx-{uuid.uuid4().hex[:8]}-", str(tmp_path / "state")
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP, "broker.address.family": "v4"})
    base.create(admin, prefix)
    sequence = list(example.messages(3_000))

    def worker(name, every=40, idle=20, seconds=5.0):
        tail = (f"w.checkpoint_seconds = {seconds}; w.run(idle_seconds={idle}); "
                f"open({str(tmp_path / name)!r}, 'w').write(f'{{w.handled}} {{w.stale}} {{w.recovered}} {{w.restarted}}')")
        code = (f"import importlib.util, os; spec = importlib.util.spec_from_file_location('k', {base.EXAMPLE!r}); k = importlib.util.module_from_spec(spec); "
                f"spec.loader.exec_module(k); w = k.Worker({BOOTSTRAP!r}, {state!r}, group={prefix!r}, prefix={prefix!r}, checkpoint_every={every}); {tail}")
        return subprocess.Popen([os.sys.executable, "-W", "ignore", "-c", code])

    def counts(name):
        return dict(zip(("handled", "stale", "recovered", "restarted"), map(int, open(tmp_path / name).read().split())))

    yield type("Run", (), dict(example=example, prefix=prefix, state=state, sequence=sequence, worker=staticmethod(worker), counts=staticmethod(counts)))
    admin.delete_topics([prefix + "readings", prefix + "labels", prefix + "predictions"])


def test_each_broker_killed_in_turn_while_two_workers_run(run):
    producer = threading.Thread(target=run.example.produce, args=(BOOTSTRAP, run.sequence, run.prefix), kwargs={"rate": 120})
    workers = [run.worker("a", idle=40), run.worker("b", idle=40)]
    producer.start()
    try:
        for broker in (2, 1, 3):                       # one of them is the active controller, and each leads some partitions
            time.sleep(6)
            subprocess.run([CLUSTER, "kill", str(broker)], check=True)
            time.sleep(8)
            subprocess.run([CLUSTER, "start", str(broker)], check=True)
        producer.join(timeout=300)
        assert not producer.is_alive() and all(w.wait(timeout=300) == 0 for w in workers)
    finally:
        for broker in (1, 2, 3):
            subprocess.run([CLUSTER, "start", str(broker)])
    assert min(run.counts("a")["handled"], run.counts("b")["handled"]) > 0
    base.check(run.example, run.prefix, run.state, run.sequence)


def test_a_worker_frozen_until_its_partitions_are_given_away(run):
    run.example.produce(BOOTSTRAP, run.sequence[:800], run.prefix)
    producer = threading.Thread(target=run.example.produce, args=(BOOTSTRAP, run.sequence[800:], run.prefix), kwargs={"rate": 150})
    frozen = run.worker("frozen", every=1000, idle=25, seconds=0.5)   # it nearly always holds work that is not saved
    time.sleep(10)
    producer.start()
    time.sleep(3)
    frozen.send_signal(signal.SIGSTOP)                 # no heartbeats: after six seconds the group gives its partitions away
    other = run.worker("other", idle=25)
    time.sleep(14)
    frozen.send_signal(signal.SIGCONT)                 # it wakes up believing the partitions are its own
    producer.join(timeout=300)
    assert frozen.wait(timeout=300) == 0 and other.wait(timeout=300) == 0
    assert run.counts("other")["handled"] > 0
    print("checkpoints refused to the frozen worker:", run.counts("frozen")["stale"])
    base.check(run.example, run.prefix, run.state, run.sequence)


def damage(path):
    data = bytearray(open(path, "rb").read())
    data[len(data) // 2] ^= 0x10
    open(path, "wb").write(bytes(data))


def test_a_damaged_checkpoint_gives_way_to_the_previous_one_and_two_to_the_topics(run):
    run.example.produce(BOOTSTRAP, run.sequence[:2_500], run.prefix)
    assert run.worker("first", idle=12).wait(timeout=300) == 0
    folder = os.path.join(run.state, "partition-1")
    assert os.path.isdir(folder + ".old")
    damage(os.path.join(folder, "learner.ckpt"))                         # the current checkpoint of partition 1
    run.example.produce(BOOTSTRAP, run.sequence[2_500:4_500], run.prefix)
    assert run.worker("second", idle=12).wait(timeout=300) == 0
    assert run.counts("second") | {"handled": 0} == {"handled": 0, "stale": 0, "recovered": 1, "restarted": 0}

    damage(os.path.join(folder, "session.pkl"))                          # partition 1 again, and both of partition 2: nothing to restore
    folder = os.path.join(run.state, "partition-2")
    damage(os.path.join(folder, "session.pkl"))
    damage(os.path.join(folder + ".old", "MANIFEST.json"))
    run.example.produce(BOOTSTRAP, run.sequence[4_500:], run.prefix)
    assert run.worker("third", idle=12).wait(timeout=300) == 0
    assert run.counts("third") | {"handled": 0} == {"handled": 0, "stale": 0, "recovered": 1, "restarted": 1}
    assert len([name for name in os.listdir(run.state) if name.startswith("partition-2") and ".damaged-" in name]) == 2
    # a prediction made again from an older state may differ from the one published before the damage
    _, predictions = base.check(run.example, run.prefix, run.state, run.sequence, same=False)
    print("readings whose prediction was published with two values:", sum(len(set(v)) > 1 for v in predictions.values()), "of", len(predictions))


IMAGE = os.environ.get("FUGAXML_WORKER_IMAGE")
INSIDE = "fx-kafka-1:19092,fx-kafka-2:19092,fx-kafka-3:19092"    # the brokers as containers of the network see them


@pytest.mark.skipif(not IMAGE, reason="set FUGAXML_WORKER_IMAGE to the image of deploy/kubernetes/Dockerfile")
def test_workers_on_different_hosts_that_share_only_the_state_folder(run):
    """Each worker is a container with its own hostname, network address and filesystem; the state folder
    is mounted in all of them. One is killed as a machine that loses power, one is frozen."""
    os.makedirs(run.state)
    hosts = []

    def host(name, every=40):
        code = (f"import kafka_delayed_labels as k; w = k.Worker({INSIDE!r}, '/state', group={run.prefix!r}, prefix={run.prefix!r}, "
                f"checkpoint_every={every}); w.checkpoint_seconds = 0.5; w.run(idle_seconds=25); "
                f"open('/state/{name}.txt', 'w').write(f'{{w.handled}} {{w.stale}} {{w.recovered}} {{w.restarted}}')")
        container = f"{run.prefix}{name}"
        subprocess.run(["docker", "run", "-d", "--name", container, "--hostname", name, "--network", "fx-kafka", "-v", f"{run.state}:/state",
                        "--entrypoint", "python", IMAGE, "-W", "ignore", "-c", code], check=True, capture_output=True)
        hosts.append(container)
        return container

    def wait(container):
        return int(subprocess.run(["docker", "wait", container], capture_output=True, text=True, timeout=300).stdout.strip())

    try:
        producer = threading.Thread(target=run.example.produce, args=(BOOTSTRAP, run.sequence, run.prefix), kwargs={"rate": 110})
        first = host("host-a", every=1000)
        producer.start()
        time.sleep(15)
        subprocess.run(["docker", "kill", first], check=True, capture_output=True)       # the machine is gone, with work it had not saved
        assert not os.path.exists(os.path.join(run.state, "host-a.txt"))
        second = host("host-b", every=1000)                                              # another machine takes the partitions from the shared folder
        time.sleep(12)
        third = host("host-c")
        time.sleep(8)
        subprocess.run(["docker", "pause", second], check=True, capture_output=True)     # frozen: its partitions go to host-c
        time.sleep(14)
        subprocess.run(["docker", "unpause", second], check=True, capture_output=True)
        producer.join(timeout=300)
        assert wait(second) == 0 and wait(third) == 0, subprocess.run(["docker", "logs", second], capture_output=True, text=True).stderr[-2000:]
        counts = {name: dict(zip(("handled", "stale", "recovered", "restarted"), map(int, open(os.path.join(run.state, name + ".txt")).read().split())))
                  for name in ("host-b", "host-c")}
        print("hosts:", counts)
        assert counts["host-b"]["handled"] > 0 and counts["host-c"]["handled"] > 0
        assert all(c["recovered"] == 0 and c["restarted"] == 0 for c in counts.values())
        base.check(run.example, run.prefix, run.state, run.sequence)
    finally:
        subprocess.run(["docker", "rm", "-f", *hosts], capture_output=True)

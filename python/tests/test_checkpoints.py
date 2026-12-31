"""Checkpoints on disk: one step, checked against their hashes, with a previous one to go back to, and one owner."""
import os
import pickle
import shutil
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

import fugaxml.classifier
from fugaxml import _checkpoint
from fugaxml.checkpoints import CheckpointDamaged, CheckpointError, StaleOwner, claim, verify
from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.core import Instance, LabeledInstance
from fugaxml.evaluation import DelayedLabels
from fugaxml.stream import Schema

SCHEMA = Schema(["a", "b"], ["ok", "fail"])


def session(n, seed=0):
    out, rng = DelayedLabels(HoeffdingTree(SCHEMA), SCHEMA, max_pending=500), np.random.default_rng(seed)
    for i in range(n):
        x = rng.normal(size=2)
        out.predict(i, Instance.from_array(SCHEMA, x))
        if i % 3:
            out.label(i, int(x[0] > 0))
    return out


def test_any_damage_to_any_file_is_found_and_the_previous_checkpoint_is_restored(tmp_path):
    directory = str(tmp_path / "s")
    session(100).save_checkpoint(directory, position=100)
    session(200).save_checkpoint(directory, position=200)
    assert sorted(os.listdir(tmp_path)) == ["s", "s.old"] and DelayedLabels.from_checkpoint(directory).position == 200
    good = tmp_path / "good"
    shutil.copytree(directory, good)
    rng = np.random.default_rng(0)

    def cut(path):
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) // 2)

    def flip(path):
        data = bytearray(open(path, "rb").read())
        data[int(rng.integers(len(data)))] ^= 1 << int(rng.integers(8))   # one bit: a pickle with it may still load, as something else
        open(path, "wb").write(bytes(data))

    def empty(path):
        open(path, "wb").close()

    cases = 0
    for name in ("session.pkl", "learner.ckpt", "MANIFEST.json"):
        for change in (cut, flip, empty, os.remove) + (flip,) * 20:
            shutil.rmtree(directory)
            shutil.copytree(good, directory)
            change(os.path.join(directory, name))
            if name == "MANIFEST.json" and change is os.remove:
                continue   # a checkpoint without manifest is one of before 0.9, read as it is
            with pytest.raises(CheckpointDamaged):
                verify(directory)
            with pytest.warns(RuntimeWarning, match="restoring the previous checkpoint"):
                restored = DelayedLabels.from_checkpoint(directory)
            assert restored.position == 100 and restored.labelled == session(100).labelled and "damaged or incomplete" in restored.recovered
            cases += 1
    assert cases == 71

    # the session that was restored from the previous checkpoint is the session that wrote it
    again = DelayedLabels.from_checkpoint(str(tmp_path / "s.old"))
    assert again.recovered is None and pickle.dumps(again.learner) == pickle.dumps(restored.learner)
    # with both damaged there is nothing to restore, and it says so instead of starting from something else
    cut(os.path.join(directory + ".old", "learner.ckpt"))
    with pytest.raises(CheckpointDamaged, match="the previous checkpoint cannot be used either"):
        DelayedLabels.from_checkpoint(directory)
    assert isinstance(CheckpointDamaged("x"), ValueError)

    # a checkpoint of a newer format is not a damaged one: the previous is not restored behind its back
    shutil.rmtree(directory)
    shutil.copytree(good, directory)
    shutil.rmtree(directory + ".old")
    shutil.copytree(good, directory + ".old")
    state = pickle.load(open(os.path.join(directory, "session.pkl"), "rb"))
    pickle.dump({**state, "format": 99}, open(os.path.join(directory, "session.pkl"), "wb"))
    os.remove(os.path.join(directory, "MANIFEST.json"))
    with pytest.raises(CheckpointError, match="newer than this version reads"):
        DelayedLabels.from_checkpoint(directory)


def test_keep_previous_false_and_what_verify_says(tmp_path):
    directory = str(tmp_path / "s")
    session(50).save_checkpoint(directory, keep_previous=False)
    session(60).save_checkpoint(directory, keep_previous=False)
    assert os.listdir(tmp_path) == ["s"]
    info = verify(directory)
    assert info["kind"] == "DelayedLabels" and info["format"] == DelayedLabels.CHECKPOINT_FORMAT and info["manifest"] and info["previous"] is None
    assert info["files"] == 3 and info["bytes"] == sum(os.path.getsize(os.path.join(directory, n)) for n in os.listdir(directory))
    assert abs(info["written"] - time.time()) < 60 and info["owner"] is None and info["claimed"] is None
    session(70).save_checkpoint(directory)
    assert verify(directory)["previous"]["kind"] == "DelayedLabels"
    done = subprocess.run([sys.executable, "-m", "fugaxml.checkpoints", directory], capture_output=True, text=True)
    assert done.returncode == 0 and ": ok - DelayedLabels format 2" in done.stdout and "previous: ok" in done.stdout
    with open(os.path.join(directory, "session.pkl"), "ab") as f:
        f.write(b"x")
    done = subprocess.run([sys.executable, "-m", "fugaxml.checkpoints", directory], capture_output=True, text=True)
    assert done.returncode == 1 and "cannot be used" in done.stdout


def test_a_worker_that_lost_the_checkpoint_cannot_write_it(tmp_path):
    directory = str(tmp_path / "partition-0")
    first = claim(directory)
    old = session(100)
    old.save_checkpoint(directory, position=100, owner=first)
    assert verify(directory)["owner"] == first == 1

    second = claim(directory)                      # the partition moved; the first worker has not noticed
    new = DelayedLabels.from_checkpoint(directory)
    assert second == 2 and new.position == 100
    before = {name: open(os.path.join(directory, name), "rb").read() for name in os.listdir(directory)}
    with pytest.raises(StaleOwner, match="claimed by owner 2"):
        old.save_checkpoint(directory, position=150, owner=first)
    assert {name: open(os.path.join(directory, name), "rb").read() for name in os.listdir(directory)} == before
    assert not [name for name in os.listdir(tmp_path) if ".new" in name], "nothing is left behind"
    new.save_checkpoint(directory, position=120, owner=second)
    assert DelayedLabels.from_checkpoint(directory).position == 120 and verify(directory)["claimed"] == 2

    # a claim made while the old owner is writing stops it before its files take the place
    with pytest.raises(StaleOwner):
        with _checkpoint.replacing(directory, owner=second) as folder:
            open(os.path.join(folder, "x"), "w").close()
            third = claim(directory)
    assert third == 3 and DelayedLabels.from_checkpoint(directory).position == 120
    # numbers only go up, and the folder of owners does not grow
    assert [claim(directory) for _ in range(20)][-1] == 23 and len(os.listdir(directory + ".owner")) <= 2


def test_claims_made_at_once_get_different_numbers(tmp_path):
    directory = str(tmp_path / "p")
    code = f"import sys; from fugaxml.checkpoints import claim; print(*[claim({directory!r}) for _ in range(200)])"
    workers = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(4)]
    numbers = [int(n) for w in workers for n in w.communicate()[0].split()]
    assert len(numbers) == 800 == len(set(numbers)) and max(numbers) >= 800


def test_a_claim_that_read_an_old_list_does_not_take_a_number_again(tmp_path, monkeypatch):
    # Owners 5 and 6 are in the folder (4 and the ones before were removed); a worker that listed the folder
    # when 3 was the last one must not get 4, a number that another worker had (seen on macOS in 0.9.0).
    directory = str(tmp_path / "p")
    os.makedirs(directory + ".owner")
    for number in (5, 6):
        open(os.path.join(directory + ".owner", str(number)), "w").close()
    real, calls = _checkpoint._owners, []
    monkeypatch.setattr(_checkpoint, "_owners", lambda d: [3] if not calls.append(1) and len(calls) == 1 else real(d))
    assert claim(directory) == 7 and "4" not in os.listdir(directory + ".owner")


WRITER = textwrap.dedent("""
    import sys
    import numpy as np
    from fugaxml.classifier import AdaptiveRandomForestClassifier
    from fugaxml.core import Instance
    from fugaxml.evaluation import DelayedLabels
    from fugaxml.stream import Schema

    schema, directory = Schema(["a", "b", "c", "d"], ["ok", "fail"]), sys.argv[1]
    try:
        session = DelayedLabels.from_checkpoint(directory)
    except FileNotFoundError:
        session = DelayedLabels(AdaptiveRandomForestClassifier(schema, ensemble_size=10, random_seed=1), schema, max_pending=2000)
    assert session.recovered is None, session.recovered
    i = session.position or 0
    assert session.labelled == i, (session.labelled, i)      # the state and the position it carries agree
    rng = np.random.default_rng(i)
    print("restored", i, flush=True)
    while True:
        for _ in range(25):
            x = rng.normal(size=4)
            session.predict(i, Instance.from_array(schema, x))
            session.label(i, int(x[0] + x[1] > 0))
            i += 1
        session.save_checkpoint(directory, position=i)
""")


@pytest.mark.skipif(sys.platform == "win32", reason="kills a process with SIGKILL")
def test_a_writer_killed_at_any_moment_leaves_a_checkpoint_that_restores(tmp_path):
    directory, positions = str(tmp_path / "s"), []
    rng = np.random.default_rng(0)
    for _ in range(40):
        writer = subprocess.Popen([sys.executable, "-c", WRITER, directory], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        line = writer.stdout.readline()
        assert line.startswith("restored"), writer.stderr.read()
        positions.append(int(line.split()[1]))
        time.sleep(float(rng.uniform(0.02, 0.4)))               # it is saving most of the time
        writer.send_signal(signal.SIGKILL)
        writer.wait()
    assert positions == sorted(positions) and positions[-1] > positions[1] > 0, positions
    assert verify(directory)["manifest"]


def test_model_files_are_replaced_in_one_step(tmp_path):
    path = tmp_path / "model.fx"
    learner = NaiveBayes(SCHEMA)
    learner.save(str(path))
    first = path.read_bytes()
    learner.train(LabeledInstance.from_array(SCHEMA, [1.0, 2.0], 1))
    learner.save(str(path))
    assert path.read_bytes() != first and os.listdir(tmp_path) == ["model.fx"], "no temporary file is left"
    assert fugaxml.classifier.load(str(path)).predict(Instance.from_array(SCHEMA, [1.0, 2.0])) == 1
    with pytest.raises(OSError):
        learner.save(str(tmp_path / "missing" / "model.fx"))


def test_a_session_saved_by_0_8_continues_as_it_did_there(tmp_path):
    """`data/session_0.8` was written by fugaxml 0.8.0 from PyPI after 400 readings of this stream;
    `session_0.8_expected.npy` holds what that session predicted for the next 200, and its counters."""
    data = os.path.join(os.path.dirname(__file__), "data")
    rng = np.random.default_rng(0)
    n, schema = 600, Schema(["machine", "t", "temperature", "pressure"], ["ok", "fail"])
    X = np.column_stack([rng.integers(0, 6, n), np.arange(n), rng.normal(60, 5, n), rng.normal(3, 0.5, n)]).astype(float)
    X[rng.random(n) < 0.1, 3] = np.nan
    y = (X[:, 2] > 61).astype(int)

    info = verify(os.path.join(data, "session_0.8"))
    assert info["fugaxml"] == "0.8.0" and info["format"] == 1 and not info["manifest"]
    restored = DelayedLabels.from_checkpoint(os.path.join(data, "session_0.8"))
    assert restored.position == {"readings": 400} and restored.recovered is None
    predicted = []
    for i in range(400, 600):
        prediction = restored.predict(i, Instance.from_array(schema, X[i]), timestamp=float(i))
        predicted.append(-1 if prediction is None else int(prediction))
        if i % 7:
            restored.label(i - 15, int(y[i - 15]), timestamp=float(i))
    assert predicted + [restored.labelled, restored.pending] == np.load(os.path.join(data, "session_0.8_expected.npy")).tolist()
    # saved again, it is a checkpoint of this version: format 2, which 0.8 refuses by its number instead of misreading
    restored.save_checkpoint(tmp_path / "now")
    assert verify(tmp_path / "now")["format"] == 2 and DelayedLabels.from_checkpoint(tmp_path / "now").labelled == restored.labelled

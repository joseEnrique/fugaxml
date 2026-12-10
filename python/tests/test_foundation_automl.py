"""FoundationAutoML: causal selection and budgets, with stand-in learners (no model needed)."""
import time

import numpy as np
import pytest

from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation.automl import FoundationAutoML
from fugaxml.stream import NumpyStream


def stream(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    return NumpyStream(X, (X[:, 0] > 0).astype(np.int64))


class Skilled:
    """Right with probability `skill` (decided from the features, before the label)."""
    alive = 0
    most_alive = 0

    def __init__(self, skill, seconds=0.0):
        self.skill, self.seconds, self.trained, self.rng = skill, seconds, 0, np.random.default_rng(1)
        Skilled.alive += 1
        Skilled.most_alive = max(Skilled.most_alive, Skilled.alive)

    def __del__(self):
        Skilled.alive -= 1

    def predict(self, instance):
        truth = int(instance.x[0] > 0)
        return truth if self.rng.random() < self.skill else 1 - truth

    def train(self, instance):
        self.trained += 1
        time.sleep(self.seconds)


@pytest.fixture(autouse=True)
def reset():
    Skilled.alive = Skilled.most_alive = 0


def test_selects_the_best_with_two_loaded_at_most():
    s = stream()
    automl = FoundationAutoML(s.get_schema(), {"60": lambda: Skilled(0.6), "90": lambda: Skilled(0.9), "75": lambda: Skilled(0.75), "50": lambda: Skilled(0.5)},
                              grace_period=150, warm_start=40)
    assert automl.incumbent == "60" and Skilled.alive == 2, "nothing beyond the incumbent and one challenger is built"
    results = prequential_evaluation(s, automl, optimise=False)
    assert automl.incumbent == "90" and Skilled.most_alive == 2
    outcomes = {h["candidate"]: h["outcome"] for h in automl.history}
    assert outcomes == {"60": "replaced", "90": "incumbent", "75": "lost", "50": "lost"}
    by_name = {h["candidate"]: h for h in automl.history}
    assert by_name["75"]["instances"] == 150 and 0.6 < by_name["75"]["score"] < 0.9
    assert automl.telemetry["switches"] == 1 and automl.telemetry["instances"] == 1000
    assert results.cumulative.accuracy() > 80, "after the first 150 instances the predictions are the best candidate's"
    assert automl.telemetry["selection_seconds"] > 0 and automl.telemetry["incumbent_seconds"] > 0


def test_a_challenger_is_warmed_up_on_the_recent_past_only():
    s = stream(300)
    built = {}

    def challenger():
        built["c"] = Skilled(0.7)
        return built["c"]

    automl = FoundationAutoML(s.get_schema(), {"a": lambda: Skilled(0.9), "b": lambda: Skilled(0.5), "c": challenger}, grace_period=100, warm_start=30)
    for i, instance in enumerate(s):
        automl.predict(instance)
        automl.train(instance)
        if i == 99:
            assert built["c"].trained == 30, "the 30 newest labelled instances, all seen before it was built"
    assert built["c"].trained == 130


def test_budgets():
    s = stream(400)
    schema = s.get_schema()
    limited = FoundationAutoML(schema, {"a": lambda: Skilled(0.6), "b": lambda: Skilled(0.9), "c": lambda: Skilled(0.95)}, grace_period=50, max_candidates=2)
    prequential_evaluation(s, limited, optimise=False)
    assert limited.incumbent == "b" and limited.history[-1]["outcome"] == "not tried: max_candidates"

    del limited
    Skilled.alive = Skilled.most_alive = 0
    slow = FoundationAutoML(schema, {"a": lambda: Skilled(0.6), "b": lambda: Skilled(0.9, seconds=0.01), "c": lambda: Skilled(0.95)},
                            grace_period=300, time_budget=0.2)
    prequential_evaluation(s, slow, optimise=False)
    assert slow.incumbent == "a" and [h["outcome"] for h in slow.history] == ["incumbent", "stopped: time budget", "not tried: time budget"]
    assert 0.2 <= slow.telemetry["selection_seconds"] < 0.5 and Skilled.alive <= 1, "the challenger was freed"

    Skilled.alive = Skilled.most_alive = 0
    memory = FoundationAutoML(schema, {"big": (lambda: Skilled(0.99), 900), "a": (lambda: Skilled(0.6), 300), "b": (lambda: Skilled(0.9), 500),
                                       "c": (lambda: Skilled(0.95), 200)}, grace_period=50, memory_budget=600)
    assert memory.history[0]["outcome"] == "not built: memory budget" and memory.incumbent == "a"
    prequential_evaluation(s, memory, optimise=False)
    assert {h["candidate"]: h["outcome"] for h in memory.history} == {
        "big": "not built: memory budget", "a": "replaced", "b": "not built: memory budget", "c": "incumbent"}
    with pytest.raises(ValueError, match="no candidate fits"):
        FoundationAutoML(schema, {"big": (lambda: Skilled(0.9), 900)}, memory_budget=600)
    with pytest.raises(ValueError):
        FoundationAutoML(schema, {})


def test_regression_score():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    s = NumpyStream(X, X[:, 0] * 3, target_type="numeric")

    class Linear:
        def __init__(self, slope):
            self.slope = slope

        def predict(self, instance):
            return self.slope * instance.x[0]

        def train(self, instance):
            pass

    automl = FoundationAutoML(s.get_schema(), {"1": lambda: Linear(1.0), "3": lambda: Linear(3.0), "2": lambda: Linear(2.0)}, grace_period=50)
    prequential_evaluation(s, automl, optimise=False)
    assert automl.incumbent == "3"


def test_cycles_try_the_losers_again_after_the_stream_changes():
    class Changing(Skilled):
        """Good before instance 500 of the stream and bad after it, or the reverse."""
        seen = 0

        def __init__(self, good_first):
            super().__init__(0.0)
            self.good_first = good_first

        def predict(self, instance):
            good = (Changing.seen < 500) == self.good_first
            truth = int(instance.x[0] > 0)
            return truth if good else 1 - truth

    s = stream(1500)
    make = lambda cycles: FoundationAutoML(s.get_schema(), {"early": lambda: Changing(True), "late": lambda: Changing(False)},  # noqa: E731
                                           grace_period=100, cycles=cycles)

    def run(automl):
        Changing.seen, hits = 0, []
        for instance in stream(1500):
            hits.append(automl.predict(instance) == instance.y_index)
            automl.train(instance)
            Changing.seen += 1
        return np.mean(hits[700:])

    once, forever, twice = make(1), make(None), make(2)
    assert run(once) == 0.0 and once.incumbent == "early", "chosen before the change, never questioned again"
    assert run(forever) == 1.0 and forever.incumbent == "late"
    assert len(once.history) == 2 and len(forever.history) > 10
    run(twice)
    assert len(twice.history) == 3, "the list is gone through twice: the loser gets one more try"


class WithCheckpoint(Skilled):
    """A candidate with its own checkpoint, like the foundation learners."""

    def save_checkpoint(self, path):
        with open(path, "w") as f:
            f.write(f"{self.skill} {self.trained} {self.rng.bit_generator.state['state']['state']} {self.rng.bit_generator.state['state']['inc']}")

    @classmethod
    def from_checkpoint(cls, path):
        skill, trained, state, inc = open(path).read().split()
        learner = cls(float(skill))
        learner.trained = int(trained)
        learner.rng.bit_generator.state = {**learner.rng.bit_generator.state, "state": {"state": int(state), "inc": int(inc)}}
        return learner


class NeedsMore(WithCheckpoint):
    @classmethod
    def from_checkpoint(cls, path, extra):
        return WithCheckpoint.from_checkpoint.__func__(cls, path)


def test_checkpoint_resumes_the_selection_exactly(tmp_path):
    def candidates():  # picklable (Skilled), with their own checkpoint, and one that needs help to be restored
        return {"60": lambda: Skilled(0.6), "90": lambda: WithCheckpoint(0.9), "75": lambda: NeedsMore(0.75), "95": lambda: Skilled(0.95), "50": lambda: Skilled(0.5)}

    def run(automl, instances):
        out = []
        for instance in instances:
            out.append(automl.predict(instance))
            automl.train(instance)
        return out

    instances = list(stream(900))
    whole = FoundationAutoML(instances[0].schema, candidates(), grace_period=100, warm_start=30, cycles=2)
    expected = run(whole, instances)

    for stop in (50, 130, 260, 470):  # with a challenger of each kind loaded, and in the second cycle
        first = FoundationAutoML(instances[0].schema, candidates(), grace_period=100, warm_start=30, cycles=2)
        got = run(first, instances[:stop])
        first.save_checkpoint(tmp_path / str(stop))
        loaded = [first._incumbent["name"]] + ([first._challenger["name"]] if first._challenger else [])
        restore = lambda name, path: NeedsMore.from_checkpoint(path, extra=1) if name == "75" else None  # noqa: E731
        resumed = FoundationAutoML.from_checkpoint(tmp_path / str(stop), candidates(), restore=restore)
        got += run(resumed, instances[stop:])
        assert got == expected, (stop, loaded)
        assert resumed.incumbent == whole.incumbent and resumed.telemetry["switches"] == whole.telemetry["switches"]
        key = lambda h: (h["candidate"], h["outcome"], h["instances"], h["score"])  # noqa: E731
        assert [key(h) for h in resumed.history] == [key(h) for h in whole.history]

    first = FoundationAutoML(instances[0].schema, candidates(), grace_period=100, warm_start=30)
    run(first, instances[:150])
    assert "75" in (first._incumbent["name"], first._challenger["name"])
    first.save_checkpoint(tmp_path / "plain")
    with pytest.raises(ValueError, match="needs more than its file"):
        FoundationAutoML.from_checkpoint(tmp_path / "plain", candidates())
    with pytest.raises(ValueError, match="in order"):
        FoundationAutoML.from_checkpoint(tmp_path / "plain", {"60": lambda: Skilled(0.6)})

    unsaveable = FoundationAutoML(instances[0].schema, {"a": lambda: type("Local", (Skilled,), {"__reduce__": lambda self: 1 / 0})(0.6)})
    with pytest.raises(ValueError, match="cannot be saved"):
        unsaveable.save_checkpoint(tmp_path / "bad")

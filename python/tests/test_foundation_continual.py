"""Continual adaptation (LoRA, microbatches, replay, drift-aware policies) on
the tiny fixture model. Needs the PyTorch backend."""

import os

import numpy as np
import pytest

pytest.importorskip("chronos", reason="needs chronos-forecasting (pip install 'fugaxml[foundation]')")
import torch  # noqa: E402

from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.foundation.adapters import inject  # noqa: E402
from fugaxml.foundation.replay import ClassBalancedReplay, FIFOReplay, PrioritizedReplay, ReservoirReplay  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

from test_foundation import FIXTURES, QUANTILE_MODELS, TINY, windows  # noqa: E402


def model():
    return FoundationModel.from_pretrained(TINY, backend="torch")


def run(learner, stream, limit=None):
    """Test-then-train; returns the 0/1 hits."""
    hits = []
    for i, instance in enumerate(stream):
        if limit is not None and i >= limit:
            break
        hits.append(learner.predict(instance) == instance.y_index)
        learner.train(instance)
    return np.array(hits)


# -- replay ------------------------------------------------------------------
@pytest.mark.parametrize("buffer", [FIFOReplay, ReservoirReplay, ClassBalancedReplay])
def test_replay_is_bounded_and_reproducible(buffer):
    def filled():
        b = buffer(50, seed=3)
        for i in range(1000):
            b.add(i, i % 3)
        return b

    a, b = filled(), filled()
    assert a.sample(20) == b.sample(20)
    assert len(a) == 50 and len(a.sample(500)) == 50
    assert len(set(a.sample(50))) == 50, "sampling is without replacement"
    a.clear()
    a.add(1, 1)
    assert len(a) == 1 and a.sample(5) == [(1, 1)]


def test_replay_contents():
    fifo, reservoir, balanced = FIFOReplay(10), ReservoirReplay(200, seed=1), ClassBalancedReplay(90, seed=1)
    for i in range(2000):
        fifo.add(i, 0)
        reservoir.add(i, 0)
        balanced.add(i, 0 if i % 10 else 1 + i % 20 // 10)  # class 0 is 90 % of the stream
    assert sorted(x for x, _ in fifo.sample(10)) == list(range(1990, 2000))
    old = sum(x < 1000 for x, _ in reservoir.sample(200))
    assert 70 < old < 130, "a reservoir keeps old and new alike"
    counts = np.bincount([y for _, y in balanced.sample(90)])
    assert counts.tolist() == [30, 30, 30]


# -- LoRA ----------------------------------------------------------------------
def test_lora_gradient_and_initial_identity():
    torch.manual_seed(0)
    block = torch.nn.Sequential()
    block.add_module("q", torch.nn.Linear(5, 4, dtype=torch.float64))
    reference = block.q
    (wrapper,) = inject(block, LoRA(rank=2, alpha=4, target_modules=("q",)), torch.Generator().manual_seed(1))
    wrapper.double()
    x = torch.randn(3, 5, dtype=torch.float64)
    assert torch.equal(block(x), reference(x)), "B starts at zero: the layer is unchanged"
    with torch.no_grad():
        wrapper.lora_b.normal_()
    expected = reference(x) + 2.0 * x @ wrapper.lora_a.T @ wrapper.lora_b.T
    torch.testing.assert_close(block(x), expected)
    assert torch.autograd.gradcheck(lambda a, b: torch.nn.functional.linear(x, reference.weight + 2.0 * b @ a), (wrapper.lora_a, wrapper.lora_b))
    assert torch.autograd.gradcheck(lambda inp: block(inp), (x.requires_grad_(),))
    with pytest.raises(ValueError, match="already has an adapter"):
        inject(block, LoRA(target_modules=("q",)), torch.Generator())
    with pytest.raises(ValueError):
        LoRA(rank=0)


def test_only_adapter_and_head_change():
    X, y = windows(200)
    stream = NumpyStream(X, y)
    m = model()
    before_embedding = m.embed(X[:5])
    base = {k: v.clone() for k, v in m.native._pipe.model.model.state_dict().items()}
    learner = OnlineAdapterLearner(stream.get_schema(), m, adapter=LoRA(rank=4), update_every=16)
    # 2 encoder blocks, q and v, rank 4 on 16x16 layers, plus the 16->2 head.
    assert learner.telemetry["trainable_parameters"] == 2 * 2 * (4 * 16 + 16 * 4) + (16 * 2 + 2)
    np.testing.assert_allclose(m.embed(X[:5]), before_embedding, atol=1e-6, err_msg="an untrained adapter changes nothing")
    run(learner, stream)

    after = m.native._pipe.model.model.state_dict()
    assert all(after[k].abs().sum() > 0 for k in after if "lora_b" in k), "every adapter was trained"
    renamed = {k.replace(".base.", "."): v for k, v in after.items() if "lora_" not in k}
    assert renamed.keys() == base.keys() and all(torch.equal(renamed[k], base[k]) for k in base), "pretrained weights are frozen"
    assert not np.allclose(m.embed(X[:5]), before_embedding, atol=1e-4), "the adapter did learn"


@pytest.mark.parametrize("fixture", QUANTILE_MODELS)
def test_quantile_models_adapt_with_lora(fixture):
    X, y = windows(400)
    stream = NumpyStream(X, y)
    m = FoundationModel.from_pretrained(os.path.join(FIXTURES, fixture))
    base = {k: v.clone() for k, v in m.native.module.state_dict().items()}
    learner = OnlineAdapterLearner(stream.get_schema(), m, adapter=LoRA(rank=4), learning_rate=1e-2, update_every=16)
    # 2 blocks, q and v of the attention over time (not of the attention over a group of series).
    assert learner.telemetry["trainable_parameters"] == 2 * 2 * (4 * 16 + 16 * 4) + (16 * 2 + 2)
    assert learner.telemetry["head_learning_rate"] is None, "set at the first step"
    hits = run(learner, stream)
    assert 0 < learner.telemetry["head_learning_rate"] < 10
    assert hits[200:].mean() > 0.8, hits[200:].mean()
    after = m.native.module.state_dict()
    assert all(after[k].abs().sum() > 0 for k in after if "lora_b" in k), "every adapter was trained"
    renamed = {k.replace(".base.", "."): v for k, v in after.items() if "lora_" not in k}
    assert renamed.keys() == base.keys() and all(torch.equal(renamed[k], base[k]) for k in base), "pretrained weights are frozen"


# -- any PyTorch model ---------------------------------------------------------------
class TinyEncoder(torch.nn.Module):
    """Not a Chronos model: a convolution over the series and one linear layer."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, 12, kernel_size=5, padding=2)
        self.proj = torch.nn.Linear(12, 12)

    def forward(self, x):  # (rows, length) -> (rows, positions, 12)
        x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)
        return self.proj(torch.relu(self.conv(x.unsqueeze(1))).transpose(1, 2))


def test_from_torch_runs_every_learner(tmp_path):
    torch.manual_seed(0)
    X, y = windows(400)
    stream = NumpyStream(X, y)

    def custom():
        torch.manual_seed(0)
        net = TinyEncoder()
        return FoundationModel.from_torch(net, net, embedding_dim=12, name="tiny-encoder")

    m = custom()
    assert m.info["architecture"] == "custom" and m.capabilities == ["embedding", "adaptation"] and m.info["n_parameters"] == 72 + 156
    assert m.embed(X).shape == (400, 12)
    np.testing.assert_allclose(m.embed(X[:5]), np.stack([m.embed(row) for row in X[:5]]), atol=1e-6)
    with pytest.raises(ValueError, match="no forecasting"):
        m.forecast(X[0], 4)
    with pytest.raises(ValueError, match="no forecasting"):
        m.forecast_quantiles(X[0], 4)
    with pytest.raises(ValueError, match="row 0"):
        m.embed(np.array([1.0, np.nan]))
    with pytest.raises(TypeError, match="cannot be pickled"):
        __import__("pickle").dumps(m)
    with pytest.raises(ValueError, match="encode returned shape"):
        wrong = torch.nn.Linear(24, 3)  # 3 outputs where 12 were declared
        FoundationModel.from_torch(wrong, wrong, embedding_dim=12).embed(X[:2])

    from fugaxml.classifier import NaiveBayes
    from fugaxml.foundation import OnlineTransferLearner

    assert run(OnlineTransferLearner(stream.get_schema(), m, NaiveBayes), stream)[200:].mean() > 0.8

    stream.restart()
    base = {k: v.clone() for k, v in m.native.module.state_dict().items()}
    learner = OnlineAdapterLearner(stream.get_schema(), m, adapter=LoRA(rank=2, target_modules=("proj",)), learning_rate=1e-2, update_every=16)
    assert learner.telemetry["trainable_parameters"] == (2 * 12 + 12 * 2) + (12 * 2 + 2)
    assert run(learner, stream)[200:].mean() > 0.8
    after = {k.replace(".base.", "."): v for k, v in m.native.module.state_dict().items() if "lora_" not in k}
    assert after.keys() == base.keys() and all(torch.equal(after[k], base[k]) for k in base), "the wrapped weights are frozen"
    with pytest.raises(ValueError, match="no linear layer named"):
        OnlineAdapterLearner(stream.get_schema(), custom(), adapter=LoRA())  # the default targets are T5's

    # A checkpoint goes into a learner on a freshly built model.
    learner.save_adapter(tmp_path / "adapter.pt")
    other = OnlineAdapterLearner(stream.get_schema(), custom(), adapter=LoRA(rank=2, target_modules=("proj",)))
    other.load_adapter(tmp_path / "adapter.pt")
    probe = list(NumpyStream(X[:20], y[:20]))
    np.testing.assert_allclose([other.predict_proba(i) for i in probe], [learner.predict_proba(i) for i in probe], atol=1e-6)

    stream.restart()
    aware = DriftAwareFoundationLearner(
        stream.get_schema(), custom(), ADWIN(), "continuous", adapter=LoRA(rank=2, target_modules=("proj",)), learning_rate=1e-2, update_every=16)
    assert run(aware, stream)[200:].mean() > 0.8 and aware.telemetry["updates"] == 25


# -- microbatches ----------------------------------------------------------------
def test_updates_happen_only_at_microbatch_boundaries_and_memory_is_bounded():
    X, y = windows(100)
    stream = NumpyStream(X, y)
    learner = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=2), update_every=8, replay_buffer_size=20, accumulate=2)
    instances = list(stream)
    for i, instance in enumerate(instances[:7]):
        learner.train(instance)
    assert learner.telemetry["updates"] == 0 and len(learner._pending) == 7
    assert learner.predict_proba(instances[0]).tolist() == [0.5, 0.5], "nothing has been learned yet"
    learner.train(instances[7])
    assert (learner.telemetry["updates"], learner.telemetry["weight_moves"]) == (1, 0), "gradients accumulate over 2 steps"
    for instance in instances[8:19]:
        learner.train(instance)
    assert (learner.telemetry["updates"], learner.telemetry["weight_moves"], len(learner._pending)) == (2, 1, 3)
    learner.flush()
    assert (learner.telemetry["updates"], learner.telemetry["weight_moves"], len(learner._pending)) == (3, 2, 0)
    for instance in instances[19:]:
        learner.train(instance)
        assert len(learner._pending) < 8 and len(learner.replay) <= 20
    t = learner.telemetry
    assert t["last_loss"] > 0 and 0 < t["last_gradient_norm"] and t["last_update_norm"] > 0 and t["update_seconds"] > 0


@pytest.mark.parametrize("adapter", [None, LoRA(rank=4)])
def test_learns_and_is_reproducible(adapter):
    X, y = windows(400)
    hits = [run(OnlineAdapterLearner(NumpyStream(X, y).get_schema(), model(), adapter=adapter, update_every=16), NumpyStream(X, y)) for _ in range(2)]
    assert hits[0][200:].mean() > 0.85, hits[0][200:].mean()
    np.testing.assert_array_equal(hits[0], hits[1])


def test_checkpoint_restores_predictions(tmp_path):
    X, y = windows(150)
    stream = NumpyStream(X, y)
    learner = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=4), update_every=16)
    run(learner, stream)
    learner.flush()
    learner.save_adapter(tmp_path / "adapter.pt")

    restored = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=4))
    restored.load_adapter(tmp_path / "adapter.pt")
    stream.restart()
    for instance in list(stream)[:20]:
        np.testing.assert_allclose(restored.predict_proba(instance), learner.predict_proba(instance), atol=1e-6)
    other = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=2))
    with pytest.raises(ValueError, match="checkpoint"):
        other.load_adapter(tmp_path / "adapter.pt")


def test_regression_and_errors():
    X, y = windows(400)
    stream = NumpyStream(X, 100 + 50 * y + X[:, 0] / X.mean(axis=1), target_type="numeric")
    learner = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=2), update_every=16)
    errors = []
    for instance in stream:
        errors.append(abs(learner.predict(instance) - instance.y_value))
        learner.train(instance)
    assert np.mean(errors[300:]) < 20, np.mean(errors[300:])  # a constant predictor is off by about 25

    with pytest.raises(ValueError, match="PyTorch backend"):
        OnlineAdapterLearner(stream.get_schema(), FoundationModel.from_pretrained(TINY, backend="candle"))
    with pytest.raises(ValueError, match="NaN"):
        learner.predict(type(instance)(stream.get_schema(), np.full(24, np.nan), 0.0))


# -- drift-aware -------------------------------------------------------------------
def drifting(n=900):
    X, y = windows(n)
    y[n // 2:] = 1 - y[n // 2:]  # abrupt drift: the classes swap
    return X, y


def test_shrink_head_scales_the_head_at_a_drift():
    class Once:  # a detector that fires at the 40th value
        seen = 0

        def add_element(self, value):
            self.seen += 1

        def detected_change(self):
            return self.seen == 40

    X, y = windows(40)
    stream = NumpyStream(X, y)
    learner = DriftAwareFoundationLearner(stream.get_schema(), model(), Once(), "continuous", on_drift=("shrink_head",), head_shrink=0.25, update_every=8)
    seen = {}
    for k, instance in enumerate(stream):
        if k == 39:
            learner.flush()
            seen["before"] = learner._head.weight.detach().clone()
            learner.update_every = 10 ** 9  # no step after the drift, so only the action changes the head
        learner.train(instance)
    assert learner.telemetry["drifts"] == 1 and seen["before"].abs().sum() > 0
    assert torch.allclose(learner._head.weight, 0.25 * seen["before"])
    with pytest.raises(ValueError, match="head_shrink"):
        DriftAwareFoundationLearner(stream.get_schema(), model(), Once(), head_shrink=2.0)


def test_drift_triggered_policy_adapts_only_when_needed():
    X, y = drifting()
    stream = NumpyStream(X, y)
    learner = DriftAwareFoundationLearner(
        stream.get_schema(), model(), ADWIN(), adaptation_policy="drift_triggered", on_drift=("reset_head", "boost_learning_rate", "extra_steps"),
        warmup=256, adaptation_window=256, update_every=16,
    )
    hits = run(learner, stream)
    t = learner.telemetry
    assert t["drifts"] >= 1 and t["skipped_updates"] > 10, t
    first = learner.events[0]
    assert 450 < first["instance"] < 650 and first["extra_steps"] == 4 and first["actions"][0] == "reset_head"
    assert hits[300:450].mean() > 0.8 and hits[-150:].mean() > 0.8, (hits[300:450].mean(), hits[-150:].mean())

    # Without the detector's help the same policy never recovers.
    X, y = drifting()
    frozen = DriftAwareFoundationLearner(
        NumpyStream(X, y).get_schema(), model(), ADWIN(delta=1e-300), warmup=256, update_every=16
    )
    assert run(frozen, NumpyStream(X, y))[-150:].mean() < 0.3


@pytest.mark.parametrize("policy,updates", [("continuous", 12), ("periodic", 3), ("hybrid", 3)])
def test_policies_schedule_updates(policy, updates):
    X, y = windows(192)
    stream = NumpyStream(X, y)
    learner = DriftAwareFoundationLearner(stream.get_schema(), model(), ADWIN(), adaptation_policy=policy, period=64, update_every=16, signal="confidence")
    run(learner, stream)
    assert learner.telemetry["updates"] == updates and learner.telemetry["updates"] + learner.telemetry["skipped_updates"] == 12
    assert len(learner.replay) == 192, "skipped instances still enter the replay buffer"


def test_drift_aware_arguments():
    schema = NumpyStream(*windows(10)).get_schema()
    for bad in ({"adaptation_policy": "sometimes"}, {"on_drift": ("retrain",)}, {"signal": "entropy"}):
        with pytest.raises(ValueError):
            DriftAwareFoundationLearner(schema, model(), ADWIN(), **bad)


# -- forgetting: prioritised replay, distillation, EWC ---------------------------------
def test_prioritized_replay_prefers_high_loss():
    buffer = PrioritizedReplay(100, seed=2)
    for i in range(300):
        buffer.add(i, i % 2)
    assert len(buffer) == 100
    first = buffer.sample(100)
    assert sorted(first) == sorted(buffer._data), "sampling is without replacement"
    buffer.update([10.0 if x % 2 else 0.001 for x, _ in first])  # odd items are the badly predicted ones
    odd = sum(x % 2 for x, _ in buffer.sample(20))
    assert odd >= 18, odd
    buffer.add(1000, 0)  # a new instance starts at the top priority, wherever the reservoir puts it
    assert max(buffer._priority) == pytest.approx(10.0, abs=1e-3) and len(buffer._priority) == len(buffer) == 100
    flat = PrioritizedReplay(100, seed=2, alpha=0.0)
    for i in range(100):
        flat.add(i, 0)
    flat.sample(100)
    flat.update([10.0 if i < 50 else 0.001 for i in range(100)])
    assert 2 <= sum(x % 2 for x, _ in flat.sample(20)) <= 18, "alpha=0 ignores the priorities"
    buffer.clear()
    assert len(buffer) == 0 and buffer.sample(5) == []
    with pytest.raises(ValueError):
        PrioritizedReplay(10, alpha=-1)


def test_prioritized_replay_in_a_learner():
    X, y = windows(200)
    stream = NumpyStream(X, y)
    buffer = PrioritizedReplay(64, seed=1)
    learner = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=2), learning_rate=1e-2, update_every=16, replay=buffer)
    hits = run(learner, stream)
    assert hits[100:].mean() > 0.8
    assert len(buffer) == 64 and len(set(round(p, 6) for p in buffer._priority)) > 5, "the losses reached the buffer"


def test_distillation_stores_outputs_and_pulls_towards_them():
    X, y = windows(200)
    stream = NumpyStream(X, y)
    learner = OnlineAdapterLearner(stream.get_schema(), model(), update_every=16, replay_buffer_size=64, distill=0.5)
    run(learner, stream)
    stored = [x.outputs for x, _ in learner.replay._data]
    assert all(o is not None and o.shape == (2,) for o in stored)
    # With an enormous weight on the stored outputs, the outputs for replayed instances stay where they were.
    def moved(distill):
        learner = OnlineAdapterLearner(stream.get_schema(), model(), update_every=16, replay_buffer_size=64, distill=distill, seed=3)
        instances = list(NumpyStream(X, y))
        for i in instances[:100]:
            learner.train(i)
        kept = list(learner.replay._data)
        for i in instances[100:]:  # the labels are swapped: without distillation the old outputs are overwritten
            i = type("I", (), {"x": i.x, "y_index": 1 - i.y_index})
            learner.train(i)
        with torch.no_grad():
            now = learner._outputs(np.stack([x for x, _ in kept])).cpu().numpy()
        return float(np.abs(now - np.stack([x.outputs for x, _ in kept])).mean())
    assert moved(1000.0) < 0.7 * moved(0.001)
    with pytest.raises(ValueError, match="replay"):
        OnlineAdapterLearner(stream.get_schema(), model(), replay_buffer_size=0, distill=1.0)
    with pytest.raises(ValueError):
        OnlineAdapterLearner(stream.get_schema(), model(), ewc=-1.0)


def test_ewc_keeps_the_weights_near_the_consolidated_ones():
    X, y = windows(300)
    instances = list(NumpyStream(X, y))
    schema = NumpyStream(X, y).get_schema()

    def distance(ewc):
        learner = OnlineAdapterLearner(schema, model(), adapter=LoRA(rank=2), learning_rate=1e-2, update_every=16, accumulate=2, ewc=ewc)
        learner.consolidate()
        assert learner.telemetry["consolidations"] == 0, "nothing to consolidate before any replayed instance"
        for i in instances[:150]:
            learner.train(i)
        pending = [p.grad.clone() for p in learner._trainable if p.grad is not None]
        learner.consolidate()
        assert all(torch.equal(a, p.grad) for a, p in zip(pending, [p for p in learner._trainable if p.grad is not None])), "accumulated gradients survive"
        assert learner.telemetry["consolidations"] == 1 and sum(float(f.sum()) for f in learner._ewc_fisher) > 0
        anchor = [p.detach().clone() for p in learner._trainable]
        for i in instances[150:]:  # another task: the labels are swapped
            learner.train(type("I", (), {"x": i.x, "y_index": 1 - i.y_index}))
        learner.flush()
        return sum(float(((p.detach() - a) ** 2).sum()) for p, a in zip(learner._trainable, anchor)) ** 0.5

    free, held = distance(0.0), distance(1e6)
    assert held < 0.8 * free, (held, free)  # weights the loss did not depend on stay free


# -- drift: adapters per concept, embedding signal ------------------------------------
def recurring(n=900):
    """Concept A, then the labels swapped (B), then A again."""
    X, y = windows(n)
    y = y.copy()
    y[n // 3: 2 * n // 3] = 1 - y[n // 3: 2 * n // 3]
    return X, y


def test_switch_adapter_recognises_a_concept_that_returns():
    X, y = recurring()
    stream = NumpyStream(X, y)

    def learner(actions, **kwargs):
        return DriftAwareFoundationLearner(
            stream.get_schema(), model(), ADWIN(), "continuous", on_drift=actions,
            adapter=LoRA(rank=2), learning_rate=1e-2, update_every=16, replay_buffer_size=64, **kwargs)

    switching = learner(("switch_adapter", "clear_replay", "boost_learning_rate"), max_adapters=2)
    hits = run(switching, stream)
    t = switching.telemetry
    assert t["drifts"] >= 2 and t["switches"] >= 1, t
    assert [e["switched"] for e in switching.events].count(True) == t["switches"] and switching.events[0]["switched"] is False
    assert len(switching._pool) <= 2
    stream.restart()
    plain = learner(("clear_replay", "boost_learning_rate"))
    plain_hits = run(plain, stream)
    assert all(e["switched"] is None for e in plain.events) and plain.telemetry["switches"] == 0
    assert hits[600:700].mean() >= plain_hits[600:700].mean(), "it is back on concept A at least as fast"
    with pytest.raises(ValueError):
        learner(("switch_adapter",), max_adapters=0)


def test_embedding_signal_sees_a_change_in_the_inputs_without_labels():
    X, y = windows(800)
    order = np.argsort(y[400:], kind="stable")  # second half: every trend window first, then every wave: the inputs change
    X2 = np.concatenate([X[:400][y[:400] == 0], X[400:][order]])
    constant = np.zeros(len(X2), dtype=np.int64)
    constant[::2] = 1  # labels unrelated to the inputs, so only the embedding can reveal the change
    stream = NumpyStream(X2, constant)
    learner = DriftAwareFoundationLearner(stream.get_schema(), model(), ADWIN(), "continuous", signal="embedding", update_every=16)
    run(learner, stream)
    assert learner.telemetry["drifts"] >= 1
    assert learner.events[0]["instance"] > (y[:400] == 0).sum() + (y[400:] == 0).sum() - 5, "no detection while the inputs are of one kind"
    with pytest.raises(ValueError, match="signal"):
        DriftAwareFoundationLearner(stream.get_schema(), model(), ADWIN(), signal="loss")


def test_consolidate_action_runs_on_drift():
    X, y = recurring(600)
    stream = NumpyStream(X, y)
    learner = DriftAwareFoundationLearner(
        stream.get_schema(), model(), ADWIN(), "continuous", on_drift=("consolidate", "boost_learning_rate"),
        adapter=LoRA(rank=2), learning_rate=1e-2, update_every=16, replay_buffer_size=64, ewc=10.0)
    run(learner, stream)
    assert learner.telemetry["drifts"] >= 1 and learner.telemetry["consolidations"] == learner.telemetry["drifts"]


# -- full checkpoints ------------------------------------------------------------------
def _rich_learner(stream, fresh):
    return DriftAwareFoundationLearner(
        stream.get_schema(), fresh, ADWIN(), "hybrid", on_drift=("consolidate", "switch_adapter", "clear_replay", "boost_learning_rate"),
        adapter=LoRA(rank=2, dropout=0.1), learning_rate=1e-2, update_every=16, accumulate=2, period=48,
        replay=PrioritizedReplay(64, seed=5), distill=0.5, ewc=1.0, seed=7)


@pytest.mark.parametrize("stop_at", [200, 437])  # on a step boundary, and with instances and gradients waiting
def test_checkpoint_resumes_as_if_never_stopped(tmp_path, stop_at):
    X, y = recurring(600)
    stream = NumpyStream(X, y)
    instances = list(stream)

    torch.manual_seed(0)
    whole = _rich_learner(stream, model())
    expected = []
    for i in instances:
        expected.append(whole.predict_proba(i))
        whole.train(i)

    torch.manual_seed(0)
    first = _rich_learner(stream, model())
    got = []
    for i in instances[:stop_at]:
        got.append(first.predict_proba(i))
        first.train(i)
    first.save_checkpoint(tmp_path / "learner.pt")
    torch.manual_seed(123)  # whatever happened to the generators in between must not matter
    resumed = DriftAwareFoundationLearner.from_checkpoint(tmp_path / "learner.pt")
    for i in instances[stop_at:]:
        got.append(resumed.predict_proba(i))
        resumed.train(i)

    assert whole.telemetry["drifts"] >= 1 and whole.telemetry["consolidations"] >= 1 and whole._pool, "the run exercises drift, EWC and the adapter pool"
    assert whole.events[0]["instance"] < 437, "one of the two stops is after the first detection"
    assert np.array_equal(np.stack(expected), np.stack(got)), "every prediction equals the uninterrupted run, bit for bit (CPU)"
    a, b = whole.adapter_state(), resumed.adapter_state()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert whole.events == resumed.events and len(whole.replay) == len(resumed.replay)
    for key in ("updates", "weight_moves", "drifts", "switches", "skipped_updates", "consolidations", "last_loss"):
        assert whole.telemetry[key] == resumed.telemetry[key], key


def test_checkpoint_contract_and_errors(tmp_path):
    X, y = windows(100)
    stream = NumpyStream(X, y)
    learner = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=2), update_every=8, distill=0.2)
    for i in list(stream)[:50]:
        learner.train(i)
    learner.save_checkpoint(tmp_path / "a.pt")
    learner.save_adapter(tmp_path / "weights.pt")

    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "a.pt")
    assert resumed.update_every == 8 and resumed.distill == 0.2 and len(resumed._pending) == len(learner._pending) == 2
    assert all(getattr(x, "outputs", None) is not None for x, _ in resumed.replay._data), "stored outputs survive"
    with pytest.raises(ValueError, match="DriftAwareFoundationLearner|OnlineAdapterLearner"):
        DriftAwareFoundationLearner.from_checkpoint(tmp_path / "a.pt")
    with pytest.raises(ValueError, match="load_adapter"):
        OnlineAdapterLearner.from_checkpoint(tmp_path / "weights.pt")
    other = FoundationModel.from_pretrained(os.path.join(FIXTURES, "tiny-chronos-bolt"), backend="torch")
    with pytest.raises(ValueError, match="another base model"):
        OnlineAdapterLearner.from_checkpoint(tmp_path / "a.pt", model=other)
    with pytest.raises(ValueError, match="already has an adapter"):
        OnlineAdapterLearner.from_checkpoint(tmp_path / "a.pt", model=learner.model)
    state = torch.load(tmp_path / "a.pt", weights_only=False)
    state["format"] = 99
    torch.save(state, tmp_path / "future.pt")
    with pytest.raises(ValueError, match="newer"):
        OnlineAdapterLearner.from_checkpoint(tmp_path / "future.pt")


def test_checkpoint_of_a_from_torch_model_needs_the_model(tmp_path):
    X, y = windows(80)
    stream = NumpyStream(X, y)

    def custom():
        torch.manual_seed(3)
        net = TinyEncoder()
        return FoundationModel.from_torch(net, net, embedding_dim=12, name="tiny-encoder")

    learner = OnlineAdapterLearner(stream.get_schema(), custom(), update_every=8)
    instances = list(stream)
    for i in instances[:40]:
        learner.train(i)
    learner.save_checkpoint(tmp_path / "custom.pt")
    with pytest.raises(ValueError, match="from_torch"):
        OnlineAdapterLearner.from_checkpoint(tmp_path / "custom.pt")
    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "custom.pt", model=custom())
    for i in instances[40:]:
        learner.train(i)
        resumed.train(i)
    assert np.array_equal(learner.predict_proba(instances[0]), resumed.predict_proba(instances[0]))


# -- blocks, delayed labels and observations without a label -----------------------
def test_batch_predictions_equal_single_ones():
    X, y = windows(60)
    stream = NumpyStream(X, y)
    learner = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=2), update_every=8)
    for i in list(stream)[:40]:
        learner.train(i)
    single = np.stack([learner.predict_proba(i) for i in NumpyStream(X, y)])
    assert np.allclose(learner.predict_proba_batch(X), single, atol=1e-6)
    assert learner.predict_batch(X).tolist() == single.argmax(axis=1).tolist()


def test_error_signal_uses_the_original_prediction():
    X, y = windows(40)
    stream = NumpyStream(X, y)
    instances = list(stream)

    class Recorder(ADWIN):
        def __init__(self):
            super().__init__()
            self.fed = []

        def add_element(self, value):
            self.fed.append(value)
            super().add_element(value)

    learner = DriftAwareFoundationLearner(stream.get_schema(), model(), Recorder(), update_every=8)
    for i in instances:
        wrong = 1 - i.y_index
        learner.train(i, prediction=wrong)  # as DelayedLabels does, long after predicting
    assert learner.detector.fed == [1.0] * 40, "the detector saw the errors that were made, not those of a new prediction"


def test_observe_feeds_label_free_signals_once():
    X, y = windows(800)
    X = np.concatenate([X[y == 0], X[y == 1]])  # the inputs change from one kind to the other; no label is ever given
    stream = NumpyStream(X, y)
    learner = DriftAwareFoundationLearner(stream.get_schema(), model(), ADWIN(), "continuous", signal="embedding", update_every=16)
    fed = []
    add = learner.detector.add_element
    learner.detector.add_element = lambda value: (fed.append(value), add(value))[1]
    instances = list(stream)
    for i in instances:
        learner.observe(i)
    assert len(fed) == 800 and learner.telemetry["updates"] == 0, "the signal moved without train"
    assert learner.telemetry["drifts"] >= 1 and learner.events[0]["event"]
    learner.train(instances[-1], observed=True)
    assert len(fed) == 800, "an observed instance is not counted again when its label arrives"
    learner.train(instances[-1])
    assert len(fed) == 801


def test_drift_boost_raises_the_head_rate_only():
    # Boosting the adapters' rate too made Chronos-3 unstable after a drift
    # (docs/reports/2026-12-10-foundation-chronos3.md, reproduced by bench_chronos3.py).
    X, y = recurring(600)
    stream = NumpyStream(X, y)
    learner = DriftAwareFoundationLearner(stream.get_schema(), model(), ADWIN(), "continuous", adapter=LoRA(rank=2),
                                          learning_rate=1e-3, head_learning_rate=1e-2, update_every=16, boost=5.0, adaptation_window=64)
    rates = []
    for i in stream:
        learner.predict(i)
        learner.train(i)
        rates.append(tuple(g["lr"] for g in learner._optimizer.param_groups))
    first = learner.events[0]["instance"]
    assert rates[first - 2] == (1e-2, 1e-3)
    assert rates[first - 1] == (5e-2, 1e-3), "the head is boosted, the adapters are not"
    assert {r[1] for r in rates} == {1e-3}
    assert (1e-2, 1e-3) in rates[first + 64:], "and the head's rate comes back after the window"


def test_automl_checkpoint_with_foundation_candidates(tmp_path):
    """The selector's checkpoint relies on its candidates' own: a transfer learner (save/load) and an adapter learner (save_checkpoint/from_checkpoint)."""
    from fugaxml.classifier import NaiveBayes
    from fugaxml.foundation import FoundationAutoML, OnlineTransferLearner

    X, y = windows(260)
    instances = list(NumpyStream(X, y))
    schema = instances[0].schema

    def candidates():
        return {"frozen + Naive Bayes": lambda: OnlineTransferLearner(schema, model(), NaiveBayes),
                "LoRA": lambda: OnlineAdapterLearner(schema, model(), adapter=LoRA(rank=2, dropout=0.1), update_every=8)}

    def feed(automl, part):
        out = []
        for instance in part:
            out.append(automl.predict(instance))
            automl.train(instance)
        return out

    torch.manual_seed(5)
    whole = FoundationAutoML(schema, candidates(), grace_period=200, warm_start=20)
    expected = feed(whole, instances)
    torch.manual_seed(5)
    first = FoundationAutoML(schema, candidates(), grace_period=200, warm_start=20)
    got = feed(first, instances[:101])  # both candidates loaded, the adapter learner between two steps
    first.save_checkpoint(tmp_path / "automl")
    del first
    torch.manual_seed(77)
    resumed = FoundationAutoML.from_checkpoint(tmp_path / "automl", candidates())
    got += feed(resumed, instances[101:])
    assert got == expected and resumed.incumbent == whole.incumbent
    assert [h["score"] for h in resumed.history] == [h["score"] for h in whole.history]

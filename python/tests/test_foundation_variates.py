"""Several variables per window in embeddings and in the classification learners."""
import os

import numpy as np
import pytest

pytest.importorskip("chronos")
torch = pytest.importorskip("torch")

from fugaxml.classifier import NaiveBayes  # noqa: E402
from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import (DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner,  # noqa: E402
                                OnlineTransferLearner)
from fugaxml.stream import NumpyStream  # noqa: E402

from test_foundation import FIXTURES, windows  # noqa: E402

FAMILIES = {"chronos-t5": "tiny-chronos", "chronos-bolt": "tiny-chronos-bolt", "chronos-2": "tiny-chronos-2", "chronos-3": "tiny-chronos-3"}


def load(kind):
    return FoundationModel.from_pretrained(os.path.join(FIXTURES, FAMILIES[kind]), backend="torch")


def two_variables(n=400, width=24):
    """The class is the shape of the second variable; the first one says nothing."""
    X, y = windows(n, width)
    noise, _ = windows(n, width, seed=5)
    return np.hstack([noise, X]), y


@pytest.mark.parametrize("kind", sorted(FAMILIES))
def test_variables_are_embedded_side_by_side(kind):
    model, (X, _) = load(kind), two_variables(70)
    d = model.embedding_dim
    E = model.embed(X, variates=2)
    assert E.shape == (70, 2 * d)
    assert np.allclose(E[:, :d], model.embed(X[:, :24]), atol=1e-5) and np.allclose(E[:, d:], model.embed(X[:, 24:]), atol=1e-5)
    assert np.allclose(model.embed(X[3], variates=2), E[3], atol=1e-5), "one instance, 1-D"
    with pytest.raises(ValueError, match="cannot be split"):
        model.embed(X[:, :47], variates=2)
    gaps = X[:4].copy()
    gaps[:, 30:40] = np.nan
    assert model.embed(gaps, missing="mask", variates=2).shape == (4, 2 * d)
    if kind in ("chronos-2", "chronos-3"):
        J = model.embed(X, variates=2, joint=True)
        assert J.shape == E.shape and not np.allclose(J, E, atol=1e-4), "the variables see each other"
        assert np.allclose(J[66:], model.embed(X[66:], variates=2, joint=True), atol=1e-5), "a group is never split between passes"
        assert np.isfinite(model.embed(gaps, missing="mask", variates=2, joint=True)).all()
        with pytest.raises(ValueError, match="different lengths"):
            model.embed(gaps, missing="ffill", variates=2, joint=True)
    else:
        with pytest.raises(ValueError, match="Chronos-2 or Chronos-3"):
            model.embed(X, variates=2, joint=True)


@pytest.mark.parametrize("kind,joint", [("chronos-t5", False), ("chronos-bolt", False), ("chronos-2", True), ("chronos-3", False)])
def test_learners_with_several_variables(kind, joint, tmp_path):
    X, y = two_variables()
    schema = NumpyStream(X, y).get_schema()
    transfer = OnlineTransferLearner(schema, load(kind), NaiveBayes, variates=2, joint=joint)
    assert transfer.embedding_schema.get_num_attributes() == 2 * transfer.encoder.embedding_dim
    learner = OnlineAdapterLearner(schema, load(kind), adapter=LoRA(rank=2), update_every=16, variates=2, joint=joint)
    assert learner._head.in_features == 2 * learner.model.embedding_dim
    hits = {"transfer": [], "adapter": []}
    instances = list(NumpyStream(X, y))
    for i, instance in enumerate(instances):
        hits["transfer"].append(transfer.predict(instance) == instance.y_index)
        transfer.train(instance)
        hits["adapter"].append(learner.predict(instance) == instance.y_index)
        learner.train(instance)
        if i == 199:
            learner.save_checkpoint(tmp_path / "v.ckpt")
    scores = {k: np.mean(v[200:]) for k, v in hits.items()}
    # The random test model of Chronos-3 does not learn this task with a head and one variable either (0.52).
    assert scores["transfer"] > 0.6 and (scores["adapter"] > 0.7 or kind == "chronos-3"), scores
    assert learner.telemetry["updates"] == 25 and np.isfinite(learner.telemetry["last_loss"])
    assert np.allclose(learner.predict_proba_batch(X[:5]), [learner.predict_proba(i) for i in instances[:5]], atol=1e-5)
    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "v.ckpt", model=load(kind))
    assert resumed.variates == 2 and resumed.joint == joint
    for instance in instances[200:]:
        resumed.train(instance)
    assert np.array_equal(resumed.predict_proba(instances[0]), learner.predict_proba(instances[0])), "resumes exactly"


def test_refusals_and_the_drift_aware_learner():
    X, y = two_variables(120)
    schema = NumpyStream(X, y).get_schema()
    with pytest.raises(ValueError, match="Chronos-2 or Chronos-3"):
        OnlineAdapterLearner(schema, load("chronos-bolt"), variates=2, joint=True)
    with pytest.raises(ValueError, match="cannot be split"):
        OnlineAdapterLearner(schema, load("chronos-bolt"), variates=5)
    with pytest.raises(ValueError, match="joint needs several"):
        OnlineTransferLearner(schema, load("chronos-2"), NaiveBayes, joint=True)
    learner = DriftAwareFoundationLearner(schema, load("chronos-3"), ADWIN(), "continuous", signal="embedding", update_every=16, variates=2)
    for instance in NumpyStream(X, y):
        learner.predict(instance)
        learner.train(instance)
    assert learner.telemetry["updates"] == 7


def test_values_of_a_slower_variable_are_repeated_up_to_the_rate_of_the_longest():
    from fugaxml.foundation import _on_grid

    assert np.array_equal(_on_grid(np.array([[1., 2, 3, 4, 5, 6, 7, 8]]), [4, 2, 2]), [[1, 2, 3, 4], [5, 5, 6, 6], [7, 7, 8, 8]])
    assert np.array_equal(_on_grid(np.arange(10.)[None], [6, 4]), [[0, 1, 2, 3, 4, 5], [6, 6, 7, 8, 8, 9]])
    assert np.array_equal(_on_grid(np.arange(8.).reshape(2, 4), [3, 1]), [[0, 1, 2], [3, 3, 3], [4, 5, 6], [7, 7, 7]])
    X = np.arange(15.)[None]
    assert np.array_equal(_on_grid(X, [12, 3]), np.vstack([X[:, :12], np.repeat(X[:, 12:], 4, axis=1)])), "a whole ratio is a plain repeat"


def uneven(n=400):
    """Two variables of 24 and 12 values: the second is sampled at half the rate and holds the class."""
    X, y = two_variables(n)
    return np.hstack([X[:, :24], X[:, 24::2]]), y


@pytest.mark.parametrize("kind", sorted(FAMILIES))
def test_variables_of_different_lengths(kind):
    model, (X, _) = load(kind), uneven(70)
    d = model.embedding_dim
    E = model.embed(X, variates=[24, 12])
    assert E.shape == (70, 2 * d)
    assert np.allclose(E[:, :d], model.embed(X[:, :24]), atol=1e-5) and np.allclose(E[:, d:], model.embed(X[:, 24:]), atol=1e-5), \
        "each variable is embedded as a series of its own length"
    assert np.allclose(model.embed(X[3], variates=[24, 12]), E[3], atol=1e-5), "one instance, 1-D"
    assert np.allclose(model.embed(X, variates=[18, 18]), model.embed(X, variates=2), atol=1e-6), "equal lengths are the plain case"
    three = model.embed(X, variates=[12, 12, 12])
    assert np.allclose(model.embed(X, variates=[12, 16, 8])[:, :d], three[:, :d], atol=1e-5)
    mixed = model.embed(X, variates=[8, 12, 16])  # lengths met in another order than they are grouped
    assert np.allclose(mixed[:, d:2 * d], model.embed(X[:, 8:20]), atol=1e-5) and np.allclose(mixed[:, 2 * d:], model.embed(X[:, 20:]), atol=1e-5)
    same = model.embed(X, variates=[12, 12, 6, 6])
    assert np.allclose(same[:, d:2 * d], model.embed(X[:, 12:24]), atol=1e-5) and np.allclose(same[:, 3 * d:], model.embed(X[:, 30:]), atol=1e-5), \
        "variables of one length go through together and keep their places"
    for bad, message in (([24, 11], "lengths"), ([36, 0], "at least 1"), ([], "at least 1")):
        with pytest.raises(ValueError, match=message):
            model.embed(X, variates=bad)
    gaps = X[:4].copy()
    gaps[:, 26:30] = np.nan
    assert np.isfinite(model.embed(gaps, missing="ffill", variates=[24, 12])).all()
    if kind in ("chronos-2", "chronos-3"):
        J = model.embed(X, variates=[24, 12], joint=True)
        assert J.shape == E.shape and np.isfinite(J).all() and not np.allclose(J, E, atol=1e-4), "the variables see each other"
        assert np.allclose(J[66:], model.embed(X[66:], variates=[24, 12], joint=True), atol=1e-5), "an instance does not depend on its batch"
        other = X.copy()
        other[:, :24] = other[:, 23::-1]  # another shape; a shift or a scale would be normalised away
        assert not np.allclose(model.embed(other, variates=[24, 12], joint=True)[:, d:], J[:, d:], atol=1e-4), "the short variable reads the long one"
        by_hand = np.hstack([X[:, :24], np.repeat(X[:, 24:], 2, axis=1)])
        assert np.allclose(J, model.embed(by_hand, variates=2, joint=True), atol=1e-6), "the same as repeating the values by hand"
        assert np.isfinite(model.embed(gaps, missing="mask", variates=[24, 12], joint=True)).all()
        with pytest.raises(ValueError, match="NaN"):
            model.embed(gaps, variates=[24, 12], joint=True)
    else:
        with pytest.raises(ValueError, match="Chronos-2 or Chronos-3"):
            model.embed(X, variates=[24, 12], joint=True)


@pytest.mark.parametrize("kind,joint", [("chronos-t5", False), ("chronos-bolt", False), ("chronos-2", True), ("chronos-2", False)])
def test_learners_with_variables_of_different_lengths(kind, joint, tmp_path):
    X, y = uneven()
    schema = NumpyStream(X, y).get_schema()
    transfer = OnlineTransferLearner(schema, load(kind), NaiveBayes, variates=[24, 12], joint=joint)
    learner = OnlineAdapterLearner(schema, load(kind), adapter=LoRA(rank=2), update_every=16, variates=[24, 12], joint=joint)
    assert learner._head.in_features == transfer.embedding_schema.get_num_attributes() == 2 * learner.model.embedding_dim
    hits = {"transfer": [], "adapter": []}
    instances = list(NumpyStream(X, y))
    for i, instance in enumerate(instances):
        hits["transfer"].append(transfer.predict(instance) == instance.y_index)
        transfer.train(instance)
        hits["adapter"].append(learner.predict(instance) == instance.y_index)
        learner.train(instance)
        if i == 199:
            learner.save_checkpoint(tmp_path / "u.ckpt")
    scores = {k: np.mean(v[200:]) for k, v in hits.items()}
    # The random test model of Chronos-2 reaches 0.675 with joint encoding here and 0.7 with equal lengths.
    assert scores["transfer"] > 0.6 and scores["adapter"] > 0.6, scores
    assert np.allclose(learner.predict_proba_batch(X[:5]), [learner.predict_proba(i) for i in instances[:5]], atol=1e-5)
    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "u.ckpt", model=load(kind))
    assert list(resumed.variates) == [24, 12] and resumed.joint == joint
    for instance in instances[200:]:
        resumed.train(instance)
    assert np.array_equal(resumed.predict_proba(instances[0]), learner.predict_proba(instances[0])), "resumes exactly"
    with pytest.raises(ValueError, match="lengths"):
        OnlineAdapterLearner(schema, load(kind), variates=[24, 13])
    with pytest.raises(ValueError, match="lengths"):
        OnlineTransferLearner(schema, load(kind), NaiveBayes, variates=[24, 13])


def test_adapters_in_the_layers_that_mix_the_variables():
    X, y = two_variables(64)
    schema = NumpyStream(X, y).get_schema()
    for kind in ("chronos-2", "chronos-3"):
        plain = OnlineAdapterLearner(schema, load(kind), adapter=LoRA(rank=2), update_every=16, variates=2, joint=True)
        mixing = OnlineAdapterLearner(schema, load(kind), adapter=LoRA(rank=2, mixing_layers=True), update_every=16, variates=2, joint=True)
        assert len(mixing._lora) > len(plain._lora), kind
        for instance in NumpyStream(X, y):
            mixing.train(instance)
        moved = [float(w.lora_b.abs().sum()) > 0 for w in mixing._lora]
        assert sum(moved) > len(plain._lora), f"{kind}: the adapters of the mixing layers learn"
    bolt = OnlineAdapterLearner(schema, load("chronos-bolt"), adapter=LoRA(rank=2, mixing_layers=True), variates=2)
    assert len(bolt._lora) == len(OnlineAdapterLearner(schema, load("chronos-bolt"), adapter=LoRA(rank=2), variates=2)._lora), "a model without such layers is unchanged"


def levels(n=400, width=24):
    """The class is the level of the second variable, which scaling each series removes; the shapes say nothing."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, 2 * width))
    X[:, width:] += np.where(y[:, None] == 1, 3.0, -3.0)
    return X, y


def test_statistics_give_the_learners_the_level_that_scaling_removes(tmp_path):
    from fugaxml.foundation import _statistics

    rows = np.array([[1.0, 2.0, 3.0, 5.0, 10.0, 20.0]])
    # two variables of lengths 4 and 2, each in 2 pieces: mean, deviation, minimum and maximum of each piece
    assert np.allclose(_statistics(rows, [4, 2], 2), [[1.5, 0.5, 1, 2, 4, 1, 3, 5, 10, 0, 10, 10, 20, 0, 20, 20]])

    X, y = levels()
    schema, instances = NumpyStream(X, y).get_schema(), list(NumpyStream(X, y))

    def accuracy(learner, checkpoint=None):
        hits = []
        for i, instance in enumerate(instances):
            hits.append(learner.predict(instance) == instance.y_index)
            learner.train(instance)
            if checkpoint and i == 199:
                learner.save_checkpoint(checkpoint)
        return np.mean(hits[200:])

    plain = OnlineTransferLearner(schema, load("chronos-bolt"), NaiveBayes, variates=2)
    with_statistics = OnlineTransferLearner(schema, load("chronos-bolt"), NaiveBayes, variates=2, statistics=2)
    assert with_statistics.embedding_schema.get_num_attributes() == plain.embedding_schema.get_num_attributes() + 4 * 2 * 2
    assert accuracy(plain) < 0.7 and accuracy(with_statistics) > 0.95
    with_statistics.save(tmp_path / "t.pkl")
    assert OnlineTransferLearner.load(tmp_path / "t.pkl").predict(instances[0]) == with_statistics.predict(instances[0])

    assert accuracy(OnlineAdapterLearner(schema, load("chronos-bolt"), adapter=LoRA(rank=2), update_every=16, variates=2)) < 0.7
    learner = OnlineAdapterLearner(schema, load("chronos-bolt"), adapter=LoRA(rank=2), update_every=16, variates=2, statistics=2)
    assert accuracy(learner, tmp_path / "s.ckpt") > 0.95
    assert np.allclose(learner.predict_proba_batch(X[:5]), [learner.predict_proba(i) for i in instances[:5]], atol=1e-5)
    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "s.ckpt", model=load("chronos-bolt"))
    assert resumed.statistics == 2
    for instance in instances[200:]:
        resumed.train(instance)
    assert np.array_equal(resumed.predict_proba(instances[0]), learner.predict_proba(instances[0])), "resumes exactly"

    # at a drift the last layer of the statistics network goes with the head
    aware = DriftAwareFoundationLearner(schema, load("chronos-bolt"), ADWIN(), on_drift=("reset_head",), update_every=16, variates=2, statistics=2)
    for instance in instances[:64]:
        aware.train(instance)
    assert float(aware._side[2].weight.abs().sum()) > 0
    aware._on_drift()
    assert float(aware._side[2].weight.abs().sum()) == 0 and float(aware._head.weight.abs().sum()) == 0

    with pytest.raises(ValueError, match="number of pieces"):
        OnlineTransferLearner(schema, load("chronos-bolt"), NaiveBayes, variates=2, statistics=25)
    with pytest.raises(ValueError, match="without missing values"):
        OnlineAdapterLearner(schema, load("chronos-bolt"), variates=2, statistics=2, missing="mask")

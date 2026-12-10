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

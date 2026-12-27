"""fugaxml.deep: any PyTorch module as an online learner."""
import functools
import subprocess
import sys

import numpy as np
import pytest

from fugaxml._checkpoint import load_learner, save_learner
from fugaxml.evaluation import MultiLabelProbabilisticEvaluator, continual_metrics, prequential_evaluation
from fugaxml.multilabel import OnlineThresholds
from fugaxml.stream import MultiLabelInstance, RegressionInstance
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream

torch = pytest.importorskip("torch")

from fugaxml.deep import AdaptiveFocalLoss, FocalLoss, TorchLearner  # noqa: E402
from fugaxml.foundation.replay import ClassBalancedReplay, PrioritizedReplay, ReservoirReplay  # noqa: E402


class Recurrent(torch.nn.Module):
    """An LSTM over `(steps, sensors)` with dropout, so that a step draws random numbers."""

    def __init__(self, sensors, outputs):
        super().__init__()
        self.lstm = torch.nn.LSTM(sensors, 12, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(12, outputs))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1])


def dense(inputs, outputs):
    return torch.nn.Sequential(torch.nn.Linear(inputs, 24), torch.nn.ReLU(), torch.nn.Linear(24, outputs))


def data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    return X, rng


def test_it_learns_classes_values_and_labels():
    X, rng = data()
    y = (X[:, 0] * X[:, 1] > 0).astype(int)  # not linear
    torch.manual_seed(0)
    stream = NumpyStream(X, y)
    learner = TorchLearner(stream.get_schema(), dense(8, 2), optimizer=functools.partial(torch.optim.Adam, lr=0.01), replay=ClassBalancedReplay(256))
    results = prequential_evaluation(stream, learner, window_size=500)
    assert results.windowed.accuracy()[-1] > 85
    assert learner.telemetry["updates"] == 1500 // 16 and len(learner._pending) == 1500 % 16
    learner.flush()
    assert not learner._pending and learner.telemetry["updates"] == 1500 // 16 + 1

    target = np.sin(X[:, 0]) + X[:, 1] ** 2
    torch.manual_seed(0)
    stream = NumpyStream(X, target, target_type="numeric")
    learner = TorchLearner(stream.get_schema(), dense(8, 1), optimizer=functools.partial(torch.optim.Adam, lr=0.01), update_every=8, gradient_clip=5.0)
    errors = []
    for instance in stream:
        errors.append(abs(learner.predict(instance) - instance.y_value))
        learner.train(instance)
    assert np.mean(errors[-300:]) < 0.5 * np.mean(errors[:300])

    Y = np.stack([X[:, 0] > 0, X[:, 1] * X[:, 2] > 0, X[:, 3] > 0.5], axis=1).astype(int)
    torch.manual_seed(0)
    stream = MultiLabelNumpyStream(X, Y)
    learner = TorchLearner(stream.get_schema(), dense(8, 3), optimizer=functools.partial(torch.optim.Adam, lr=0.01))
    results = prequential_evaluation(stream, learner, window_size=500)
    assert results.windowed.macro_f1()[-1] > 70
    instance = next(iter(MultiLabelNumpyStream(X, Y)))
    proba = learner.predict_proba(instance)
    assert proba.shape == (3,) and learner.predict(instance).tolist() == (proba >= 0.5).astype(int).tolist()
    learner.thresholds = np.array([0.0, 1.1, 0.5])
    assert learner.predict(instance)[:2].tolist() == [1, 0]
    with pytest.raises(ValueError, match="ClassBalancedReplay"):
        TorchLearner(stream.get_schema(), dense(8, 3), replay=ClassBalancedReplay(64))


def windows(n=420, steps=6, sensors=3):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, steps, sensors))
    Y = np.stack([X[:, -1, 0] > X[:, 0, 0], X[:, :, 1].mean(axis=1) > 0.3, X[:, :, 2].std(axis=1) > 1.3], axis=1).astype(int)
    return MultiLabelNumpyStream(X.reshape(n, -1), Y), (steps, sensors)


def recurrent_learner(schema, shape):
    torch.manual_seed(3)
    return TorchLearner(schema, Recurrent(shape[1], 3), loss=FocalLoss(), optimizer=functools.partial(torch.optim.Adam, lr=0.01),
                        update_every=16, replay=PrioritizedReplay(64), input_shape=shape)


def test_a_learner_stopped_in_the_middle_of_a_batch_continues_the_same(tmp_path):
    stream, shape = windows()
    instances = list(stream)
    whole = recurrent_learner(stream.get_schema(), shape)
    expected = []
    for instance in instances:
        expected.append(whole.predict_proba(instance))
        whole.train(instance)

    first = recurrent_learner(stream.get_schema(), shape)
    got = []
    for instance in instances[:203]:  # 203 = 12 batches and 11 instances waiting
        got.append(first.predict_proba(instance))
        first.train(instance)
    assert len(first._pending) == 11
    first.thresholds[1] = 0.3
    first.save_checkpoint(tmp_path / "learner.pt")
    del first
    torch.manual_seed(999)  # another process would not share the generator
    resumed = TorchLearner.from_checkpoint(tmp_path / "learner.pt")
    assert len(resumed._pending) == 11 and resumed.thresholds[1] == 0.3 and resumed.telemetry["updates"] == 12
    for instance in instances[203:]:
        got.append(resumed.predict_proba(instance))
        resumed.train(instance)
    assert np.array_equal(np.array(got), np.array(expected)), "bit for bit the predictions of the run that was not stopped"

    saved = save_learner(resumed, str(tmp_path / "inside-a-session"))  # what DelayedLabels.save_checkpoint does with its learner
    assert saved["how"] == "save_checkpoint"
    again = load_learner(saved, str(tmp_path / "inside-a-session"))
    assert np.array_equal(again.predict_proba(instances[0]), resumed.predict_proba(instances[0]))


def test_a_checkpoint_of_0_8_continues_the_same():
    # Format 1, written by FugaxML 0.8.0 after 104 instances; the expected probabilities are those of that
    # version after 60 more.
    import os

    folder = os.path.join(os.path.dirname(__file__), "data")
    learner = TorchLearner.from_checkpoint(os.path.join(folder, "torch_learner_0.8.pt"))
    assert len(learner._pending) == 104 % 16 and learner.thresholds[1] == 0.3 and not learner.normalize_targets
    X, _ = data(200)
    instances = list(MultiLabelNumpyStream(X, (X[:, :3] > 0).astype(int)))
    for instance in instances[104:164]:
        learner.train(instance)
    expected = np.load(os.path.join(folder, "torch_learner_0.8_expected.npy"))
    assert expected.shape == (36, 3) and np.allclose([learner.predict_proba(i) for i in instances[164:]], expected, atol=1e-6)


def test_what_cannot_be_pickled_is_asked_for():
    import os
    import tempfile

    X, _ = data(64)
    stream = NumpyStream(X, (X[:, 0] > 0).astype(int))
    make = lambda parameters: torch.optim.SGD(parameters, lr=0.1)  # noqa: E731
    learner = TorchLearner(stream.get_schema(), dense(8, 2), optimizer=make, replay=ReservoirReplay(16))
    instances = list(stream)
    for instance in instances:
        learner.train(instance)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "learner.pt")
        learner.save_checkpoint(path)
        with pytest.raises(ValueError, match="optimizer of this checkpoint could not be pickled"):
            TorchLearner.from_checkpoint(path)
        resumed = TorchLearner.from_checkpoint(path, optimizer=make, module=dense(8, 2))  # a new module gets the saved weights
        assert np.array_equal(resumed.predict_proba(instances[0]), learner.predict_proba(instances[0]))
        with pytest.raises(ValueError, match="not a TorchLearner checkpoint"):
            torch.save({"format": 1, "learner": "Other"}, path)
            TorchLearner.from_checkpoint(path)


def test_focal_loss():
    rng = torch.Generator().manual_seed(0)
    out, y = torch.randn(40, 3, generator=rng), (torch.rand(40, 3, generator=rng) < 0.3).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none")
    assert torch.allclose(FocalLoss(gamma=0)(out, y), bce)
    p = torch.sigmoid(out)
    p_true = torch.where(y == 1, p, 1 - p)
    by_hand = -torch.where(y == 1, 0.25, 0.75) * (1 - p_true) ** 2 * torch.log(p_true)  # the formula of the paper
    assert torch.allclose(FocalLoss(gamma=2, alpha=0.25)(out, y), by_hand, atol=1e-6)


def test_adaptive_focal_loss_follows_the_known_targets():
    loss = AdaptiveFocalLoss(gamma=0, decay=0.5, floor=0.05)
    rare = torch.zeros(100, 2)
    rare[:10, 0] = 1  # label 0 is positive one time in ten; label 1 never
    values = loss(torch.zeros(100, 2), rare)
    assert torch.allclose(loss.rate, torch.tensor([0.1, 0.0]))
    assert torch.allclose(values[0, 0] / values[99, 0], torch.tensor(9.0)), "positives of a label seen 1 in 10 weigh 9 times its negatives"
    assert torch.allclose(values[0, 1], 0.05 * torch.tensor(2.0).log()), "a label never positive keeps the floor, not zero"
    partial = torch.ones(100, 2)
    partial[:, 1] = -1  # label 1 is not known in this step
    values = loss(torch.zeros(100, 2), partial)
    assert torch.allclose(loss.rate, torch.tensor([0.55, 0.0])), "the rate follows the known targets; an unknown label keeps its rate"
    assert (values[:, 1] == 0).all()


def test_unknown_labels_give_no_loss_and_no_gradient():
    outputs = torch.tensor([[0.3, -1.2, 2.0]], requires_grad=True)
    targets = torch.tensor([[1.0, -1.0, 0.0]])
    for loss in (FocalLoss(), FocalLoss(gamma=0.5, alpha=0.25), AdaptiveFocalLoss()):
        values = loss(outputs, targets)
        assert values[0, 1] == 0 and (values[0, [0, 2]] > 0).all()
        gradient, = torch.autograd.grad(values.sum(), outputs)
        assert gradient[0, 1] == 0 and torch.isfinite(gradient).all()

    # The step is the one of the known labels alone: a module with one weight per label, unknown labels at random.
    X, rng = data(64)
    Y = (X[:, :3] > 0).astype(int)
    hidden = Y.copy()
    hidden[rng.random(Y.shape) < 0.5] = -1
    hidden[0] = -1  # an instance with nothing known
    schema = MultiLabelNumpyStream(X, Y).get_schema()

    def trained(loss):
        torch.manual_seed(0)
        learner = TorchLearner(schema, torch.nn.Linear(8, 3), loss=loss, optimizer=functools.partial(torch.optim.SGD, lr=0.5), update_every=64)
        assert learner.accepts_unknown_labels
        for x, y in zip(X, hidden):
            learner.train(MultiLabelInstance(schema, x, y))
        learner.flush()
        return learner

    learner = trained(None)
    assert learner.telemetry["updates"] == 1
    torch.manual_seed(0)
    reference = torch.nn.Linear(8, 3)
    rows, known = torch.tensor(X[1:], dtype=torch.float32), torch.tensor(hidden[1:] >= 0)
    each = torch.nn.functional.binary_cross_entropy_with_logits(reference(rows), torch.tensor(Y[1:], dtype=torch.float32), reduction="none")
    (each[known].mean()).backward()
    expected = reference.weight - 0.5 * reference.weight.grad
    assert torch.allclose(learner.module.weight, expected, atol=1e-6)
    # A loss of PyTorch that knows nothing of -1 gives the same step: the learner discards what it returns there.
    assert torch.allclose(trained(torch.nn.BCEWithLogitsLoss(reduction="none")).module.weight, expected, atol=1e-6)
    with pytest.raises(ValueError, match="one value per label"):
        trained(torch.nn.BCEWithLogitsLoss())

    wrapped = OnlineThresholds(trained(AdaptiveFocalLoss()))
    assert wrapped.accepts_unknown_labels
    wrapped.train(MultiLabelInstance(schema, X[1], hidden[1]))


def test_blocks_give_the_predictions_of_one_by_one():
    X, rng = data(300)
    for stream, outputs in ((NumpyStream(X, (X[:, 0] > 0).astype(int)), 2), (NumpyStream(X, X[:, 0], target_type="numeric"), 1),
                            (MultiLabelNumpyStream(X, (X[:, :3] > 0).astype(int)), 3)):
        torch.manual_seed(0)
        schema = stream.get_schema()
        learner = TorchLearner(schema, dense(8, outputs), normalize_targets=schema.is_regression())
        instances = list(stream)
        for instance in instances[:100]:
            learner.train(instance)
        one = np.array([learner.predict(i) for i in instances])
        assert np.allclose(learner.predict_batch(X, block=64), one, atol=1e-5)
        if not schema.is_regression():
            assert np.allclose(learner.predict_proba_batch(X, block=7), [learner.predict_proba(i) for i in instances], atol=1e-6)
        assert len(learner.predict_batch(X[:0])) == 0
    torch.manual_seed(0)
    stream = NumpyStream(X, (X[:, 0] > 0).astype(int))
    blocks = prequential_evaluation(stream, TorchLearner(stream.get_schema(), dense(8, 2)), batch_size=50)
    assert blocks.protocol == "blocks of 50" and blocks.cumulative.accuracy() > 50


def test_targets_are_normalised_and_predictions_come_back_in_their_units(tmp_path):
    X, rng = data(2000)
    y = 5000.0 + 300.0 * X[:, 0]  # far from what a fresh network gives
    stream = NumpyStream(X, y, target_type="numeric")
    schema = stream.get_schema()
    errors = {}
    for normalise in (False, True):
        torch.manual_seed(0)
        learner = TorchLearner(schema, dense(8, 1), optimizer=functools.partial(torch.optim.Adam, lr=0.01), normalize_targets=normalise)
        seen = []
        for i, (x, target) in enumerate(zip(X, y)):
            instance = RegressionInstance(schema, x, target)
            seen.append(abs(learner.predict(instance) - target))
            learner.train(instance)
            if normalise and i == 1000:
                learner.save_checkpoint(tmp_path / "learner.pt")
                assert TorchLearner.from_checkpoint(tmp_path / "learner.pt").predict(instance) == learner.predict(instance)
        errors[normalise] = np.mean(seen[-500:])
    assert learner._target[0] == 2000 and abs(learner._target[1] - y.mean()) < 1e-6
    assert abs((learner._target[2] / 2000) ** 0.5 - y.std()) < 1e-6
    assert errors[True] < 30 and errors[False] > 10 * errors[True]
    with pytest.raises(ValueError, match="regression"):
        TorchLearner(NumpyStream(X, (y > 5000).astype(int)).get_schema(), dense(8, 2), normalize_targets=True)


def test_mixed_precision_changes_nothing_on_a_cpu(tmp_path):
    # PyTorch has no half precision for every layer on a CPU (an LSTM fails), so the option is for GPUs:
    # test_on_a_gpu_with_mixed_precision. Here the learner has to work, and equal the float32 one.
    stream, shape = windows()
    instances, proba = list(stream)[:100], {}
    for mixed in (False, True):
        torch.manual_seed(3)
        learner = TorchLearner(stream.get_schema(), Recurrent(shape[1], 3), input_shape=shape, device="cpu", mixed_precision=mixed)
        for instance in instances:
            learner.train(instance)
        proba[mixed] = learner.predict_proba_batch(np.stack([i.x for i in instances]))
    assert learner.mixed_precision and learner._scaler is None and np.array_equal(proba[True], proba[False])
    learner.save_checkpoint(tmp_path / "learner.pt")
    assert TorchLearner.from_checkpoint(tmp_path / "learner.pt").mixed_precision


def test_probabilities_of_a_multilabel_learner_are_measured_label_by_label():
    from fugaxml.evaluation import ProbabilisticEvaluator

    rng = np.random.default_rng(0)
    whole, alone = MultiLabelProbabilisticEvaluator(), [ProbabilisticEvaluator() for _ in range(3)]
    for _ in range(400):
        y = (rng.random(3) < [0.5, 0.1, 0.0]).astype(int)  # the last label is never positive
        p = np.clip(0.5 * y + 0.6 * rng.random(3), 0, 1)
        if rng.random() < 0.3:
            y[0] = -1  # not known
        whole.update(y, p)
        for label in range(3):
            if y[label] >= 0:
                alone[label].update(int(y[label]), float(p[label]))
    table = whole.per_label()
    assert table["instances"].tolist() == [e.get_instances_seen() for e in alone] and table["instances"][0] < 400
    assert np.isnan(table["roc_auc"][2]) and np.isnan(table["pr_auc"][2])
    metrics = whole.metrics_dict()
    assert metrics["instances"] == 400
    assert metrics["macro_roc_auc"] == pytest.approx(np.mean([e.roc_auc() for e in alone[:2]]))
    assert metrics["macro_brier"] == pytest.approx(np.mean([e.brier() for e in alone]))
    with pytest.raises(ValueError):
        whole.update([0, 1], [0.5, 0.5])


def test_forgetting_and_plasticity_from_the_accuracy_matrix():
    matrix = [[0.9, 0.2, 0.1], [0.6, 0.8, 0.3], [0.5, 0.7, 0.9]]
    metrics = continual_metrics(matrix, baseline=[0.1, 0.1, 0.1], reference=[0.9, 0.9, 0.95])
    assert metrics == pytest.approx({
        "average_accuracy": 0.7,       # (0.5 + 0.7 + 0.9) / 3
        "backward_transfer": -0.25,    # ((0.5 - 0.9) + (0.7 - 0.8)) / 2
        "forgetting": 0.25,            # ((0.9 - 0.5) + (0.8 - 0.7)) / 2
        "learning_accuracy": 2.6 / 3,  # (0.9 + 0.8 + 0.9) / 3
        "forward_transfer": 0.15,      # ((0.2 - 0.1) + (0.3 - 0.1)) / 2
        "intransigence": 0.05,         # (0 + 0.1 + 0.05) / 3
    })
    # Forgetting takes the best earlier score, which backward transfer does not: a task that improved and then fell.
    late = continual_metrics([[0.5, 0.0, 0.0], [0.9, 0.5, 0.0], [0.6, 0.5, 0.5]])
    assert late["forgetting"] == pytest.approx(0.15) and late["backward_transfer"] == pytest.approx(0.05)
    assert set(late) == {"average_accuracy", "backward_transfer", "forgetting", "learning_accuracy"}
    for bad in ([[1.0]], [[1.0, 0.5]], [[1.0, float("nan")], [0.5, 0.5]]):
        with pytest.raises(ValueError):
            continual_metrics(bad)
    with pytest.raises(ValueError, match="baseline"):
        continual_metrics(matrix, baseline=[0.1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_on_a_gpu_with_mixed_precision(tmp_path):
    X, rng = data(1200)
    Y = (X[:, :3] > 0).astype(int)
    hidden = Y.copy()
    hidden[rng.random(Y.shape) < 0.3] = -1
    schema = MultiLabelNumpyStream(X, Y).get_schema()
    instances = [MultiLabelInstance(schema, x, y) for x, y in zip(X, hidden)]

    def learner():
        torch.manual_seed(0)
        return TorchLearner(schema, dense(8, 3), loss=AdaptiveFocalLoss(), optimizer=functools.partial(torch.optim.Adam, lr=0.01),
                            gradient_clip=5.0, device="cuda", mixed_precision=True)

    whole = learner()
    assert whole._scaler is not None
    for instance in instances:
        whole.train(instance)
    assert ((whole.predict_batch(X) == Y).mean()) > 0.9, "it learned from the known labels"
    assert np.allclose(whole.predict_proba_batch(X[:50], block=16), [whole.predict_proba(i) for i in instances[:50]], atol=2e-3)

    first = learner()
    for instance in instances[:603]:
        first.train(instance)
    first.save_checkpoint(tmp_path / "learner.pt")
    resumed = TorchLearner.from_checkpoint(tmp_path / "learner.pt")
    assert resumed._scaler.state_dict() == first._scaler.state_dict()
    for instance in instances[603:]:
        resumed.train(instance)
    assert np.array_equal(resumed.predict_proba_batch(X), whole.predict_proba_batch(X)), "bit for bit the run that was not stopped"

    target = 5000.0 + 300.0 * X[:, 0]
    stream = NumpyStream(X, target, target_type="numeric")
    torch.manual_seed(0)
    regressor = TorchLearner(stream.get_schema(), dense(8, 1), optimizer=functools.partial(torch.optim.Adam, lr=0.01), device="cuda",
                             normalize_targets=True, mixed_precision=True)
    for instance in stream:
        regressor.train(instance)
    assert np.abs(regressor.predict_batch(X) - target).mean() < 30


def test_fugaxml_works_without_pytorch():
    code = """
import sys
sys.modules["torch"] = None  # as if it were not installed
import numpy as np
import fugaxml, fugaxml.deep, fugaxml.foundation, fugaxml.evaluation
from fugaxml.classifier import HoeffdingTree
from fugaxml.stream import NumpyStream
X = np.random.default_rng(0).normal(size=(300, 4))
stream = NumpyStream(X, (X[:, 0] > 0).astype(int))
results = fugaxml.evaluation.prequential_evaluation(stream, HoeffdingTree(stream.get_schema()))
assert results.cumulative.accuracy() > 60
try:
    fugaxml.deep.TorchLearner(stream.get_schema(), None)
except ImportError as error:
    assert "pip install torch" in str(error)
else:
    raise SystemExit("no error without PyTorch")
print("fine")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "fine", done.stderr


def test_the_example_of_a_network_per_machine_runs():
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
    try:
        import lstm_per_machine as example
    finally:
        sys.path.pop(0)
    truth, given, learners = example.run(FocalLoss, machines=3, n=600, seed=1)
    assert truth.shape == given.shape == (600, 3) and len(learners) == 3
    assert sum(learner.telemetry["updates"] * 16 + len(learner._pending) for learner in learners.values()) == 600

"""Online learning with any PyTorch module.

`TorchLearner` gives a `torch.nn.Module` of your own the interface of the
other learners (`predict`, `predict_proba`, `train`), so it runs in the
evaluation loops, in `DelayedLabels` and in a pipeline. The module, the
optimiser and the loss are yours; the learner decides when the weights move:

- `predict` uses the weights as they are; it never learns.
- `train` only stores the instance. Every `update_every` instances (a
  micro-batch) one optimisation step runs on them plus, with a replay
  buffer, a sample of older instances; then they move into the buffer.
- `flush()` runs that step now on whatever is waiting.

A multi-label target may have -1 for the labels that are not known: they
give no loss and no gradient, and the step averages over the known ones.

Memory is bounded by `update_every` waiting instances plus the capacity of
the replay buffer. PyTorch is imported when a learner or a loss is used, not
when this module is: FugaxML installs and imports without it.
"""

from __future__ import annotations

import pickle
import time

import numpy as np

from ._checkpoint import writing
from .foundation.replay import ClassBalancedReplay

__all__ = ["TorchLearner", "FocalLoss", "AdaptiveFocalLoss"]

CHECKPOINT_FORMAT = 2  # of save_checkpoint; raised when an older reader could not resume from the file


def _torch():
    try:
        import torch
    except ImportError as error:
        raise ImportError("fugaxml.deep needs PyTorch, which FugaxML does not install: pip install torch") from error
    return torch


# The default losses and optimiser are functions of this module so that a checkpoint can name them.
def _cross_entropy(outputs, targets):
    return _torch().nn.functional.cross_entropy(outputs, targets, reduction="none")


def _binary_cross_entropy(outputs, targets):
    """Masked binary cross-entropy: 0 where the target is below 0 (a label that is not known)."""
    return _torch().nn.functional.binary_cross_entropy_with_logits(outputs, targets.clamp(min=0), reduction="none") * (targets >= 0)


def _squared_error(outputs, targets):
    return (outputs - targets) ** 2


def _adam(parameters):
    return _torch().optim.Adam(parameters, lr=1e-3)


class FocalLoss:
    """Focal loss on one logit per label (Lin et al., 2017, "Focal Loss for
    Dense Object Detection"): binary cross-entropy times `(1 - p) ** gamma`,
    where `p` is the probability the model gives to the true value, so what
    is already predicted well weighs less. `gamma=0` is binary
    cross-entropy. `alpha` (None: no weighting) multiplies the positives by
    `alpha` and the negatives by `1 - alpha`. Returns one loss per label; it
    is masked: 0 where the target is below 0 (a label that is not known)."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = None):
        if gamma < 0 or (alpha is not None and not 0 <= alpha <= 1):
            raise ValueError("gamma must be at least 0 and alpha between 0 and 1")
        self.gamma, self.alpha = gamma, alpha

    def _alpha(self, targets, known):
        return self.alpha

    def __call__(self, outputs, targets):
        known, targets = targets >= 0, targets.clamp(min=0)
        loss = _torch().nn.functional.binary_cross_entropy_with_logits(outputs, targets, reduction="none")
        loss = (1 - _torch().exp(-loss)) ** self.gamma * loss  # exp(-loss) is the probability of the true value
        alpha = self._alpha(targets, known)
        if alpha is not None:
            loss = (targets * alpha + (1 - targets) * (1 - alpha)) * loss
        return loss * known


class AdaptiveFocalLoss(FocalLoss):
    """A focal loss whose `alpha` follows the stream, label by label: the
    positives of a label weigh `1 - rate` and its negatives `rate`, where
    `rate` is an exponential average (`decay` per step) of the share of
    positives among the known targets the loss is given, kept inside
    `[floor, 1 - floor]`. A label that is rarely positive therefore gets
    its positives weighted up, and the weights move if its frequency does.

    It raises the probabilities of rare labels, so with a threshold of 0.5
    it predicts too many positives: use it with thresholds learned per
    label (`fugaxml.multilabel.OnlineThresholds`).

    This weighting is FugaxML's own combination of the focal loss with
    inverse-frequency weights; it is not a published method and it is not
    AdaFocal (which adapts `gamma` from calibration on held-out data). The
    rates are part of the loss object and are saved with a checkpoint."""

    def __init__(self, gamma: float = 2.0, decay: float = 0.99, floor: float = 0.05):
        super().__init__(gamma)
        if not 0 <= decay < 1 or not 0 < floor <= 0.5:
            raise ValueError("decay must be in [0, 1) and floor in (0, 0.5]")
        self.decay, self.floor, self.rate = decay, floor, None

    def _alpha(self, targets, known):
        count = known.detach().sum(dim=0).cpu()
        seen = (targets.detach() * known).sum(dim=0).cpu() / count.clamp(min=1)
        if self.rate is None:
            self.rate = seen
        else:  # a label with no known target in this step keeps its rate
            self.rate = _torch().where(count > 0, self.decay * self.rate + (1 - self.decay) * seen, self.rate)
        return 1 - self.rate.clamp(self.floor, 1 - self.floor).to(targets.device)



def _pickled(value):
    """`value` pickled, or None when it cannot be (a lambda, a class defined inside a function)."""
    try:
        return pickle.dumps(value)
    except Exception:
        return None


class TorchLearner:
    """A PyTorch module that learns from a stream.

        module = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 3))
        learner = TorchLearner(schema, module)
        for instance in stream:
            prediction = learner.predict(instance)
            learner.train(instance)
        learner.flush()

    `module` receives a float tensor `(batch, features)`, or
    `(batch, *input_shape)` when `input_shape` is given (for example
    `(steps, sensors)` for a recurrent network over a window stored flat in
    the instance), and returns one output per class (logits), one per label
    for a multi-label schema (logits), or one value for regression.

    `loss(outputs, targets)` returns a loss per instance, per output or a
    single number; its mean is minimised. Targets are class indices, float
    rows of 0 and 1, or float values. Default: cross-entropy, binary
    cross-entropy or squared error, by schema.

    Partial labels: a multi-label target may hold -1 for the labels that
    are not known. The loss must then return one value per label; those of
    the unknown labels are discarded and the mean is over the known ones
    (the default loss and the focal losses also return 0 there). An
    instance with no known label is not stored.

    `normalize_targets` (regression) trains the module on
    `(y - mean) / deviation` of the targets seen so far and gives
    predictions back in the units of `y`; without it targets are not
    rescaled. The mean and deviation move with every target, so early
    steps were scaled with early statistics.

    `mixed_precision` runs the module in half precision on a GPU
    (`torch.autocast` with float16, and gradient scaling); the loss is
    computed in float32. On a CPU it changes nothing: PyTorch does not run
    every layer in half precision there (an LSTM fails), so a learner saved
    on a GPU still loads on a machine without one.

    `optimizer(parameters)` builds the optimiser (default: Adam with a
    learning rate of 0.001), for example
    `functools.partial(torch.optim.SGD, lr=0.01, momentum=0.9)`.

    `replay` is a buffer of `fugaxml.foundation.replay` (default: none) and
    `replay_ratio` how many replayed instances join a step per new one.
    `gradient_clip` bounds the gradient norm (None: no clip).

    The module is in evaluation mode except during a step, so dropout and
    batch normalisation behave as in inference when predicting. For a
    multi-label schema `thresholds` holds one threshold per label (0.5;
    assign to change them). `telemetry` counts the steps and their time.

    `save_checkpoint(path)` and `from_checkpoint(path)` resume a learner in
    the middle of a micro-batch as if the process had not stopped.
    """

    def __init__(self, schema, module, loss=None, optimizer=None, update_every: int = 16, replay=None,
                 replay_ratio: float = 1.0, gradient_clip: float | None = None, input_shape=None, device: str | None = None,
                 normalize_targets: bool = False, mixed_precision: bool = False):
        torch = _torch()
        if update_every < 1 or replay_ratio < 0:
            raise ValueError("update_every must be at least 1 and replay_ratio at least 0")
        self._regression = schema.is_regression()
        self._multilabel = getattr(schema, "is_multilabel", lambda: False)()
        if normalize_targets and not self._regression:
            raise ValueError("normalize_targets is for a regression schema")
        self.accepts_unknown_labels = self._multilabel
        self.normalize_targets, self.mixed_precision = normalize_targets, mixed_precision
        self._target = [0, 0.0, 0.0]  # count, mean and sum of squared deviations of the targets seen
        if self._multilabel:
            if isinstance(replay, ClassBalancedReplay):
                raise ValueError("ClassBalancedReplay keeps instances per class; a multi-label target has no single class")
            self.thresholds = np.full(schema.get_num_labels(), 0.5)
        self.schema, self.update_every, self.replay, self.replay_ratio = schema, update_every, replay, replay_ratio
        self.gradient_clip, self.input_shape = gradient_clip, None if input_shape is None else tuple(input_shape)
        self._device = torch.device(device or "cpu")
        self.module = module.to(self._device).eval()
        self.loss = loss or (_squared_error if self._regression else _binary_cross_entropy if self._multilabel else _cross_entropy)
        self._optimizer_factory = optimizer or _adam
        self._optimizer = self._optimizer_factory(self.module.parameters())
        self._half = mixed_precision and self._device.type == "cuda"
        self._scaler = torch.amp.GradScaler("cuda") if self._half else None
        self._pending = []
        self.telemetry = {"updates": 0, "last_loss": None, "update_seconds": 0.0}

    # -- model ---------------------------------------------------------------
    def _outputs(self, X):
        torch = _torch()
        X = torch.tensor(np.asarray(X), dtype=torch.float32, device=self._device)
        with torch.autocast(self._device.type, dtype=torch.float16, enabled=self._half):
            out = self.module(X if self.input_shape is None else X.reshape(len(X), *self.input_shape))
        out = out.float()
        return out.reshape(len(X)) if self._regression else out

    def _target_scale(self):
        """Mean and deviation of the targets seen (0 and 1 until two different ones have been)."""
        n, mean, squares = self._target
        deviation = (squares / n) ** 0.5 if n > 1 else 0.0
        return (mean, deviation) if self.normalize_targets and deviation > 0 else (0.0, 1.0)

    def predict_proba_batch(self, X, block: int = 1024) -> np.ndarray:
        """`predict_proba` for the rows of `X`, `block` rows per pass of the module."""
        if self._regression:
            raise ValueError("predict_proba is for classification")
        torch = _torch()
        X = np.asarray(X, dtype=np.float64)
        with torch.no_grad():
            parts = [self._outputs(X[i:i + block]) for i in range(0, len(X), block)]
            out = torch.cat(parts) if parts else torch.zeros(0, 1)
            return (torch.sigmoid(out) if self._multilabel else torch.softmax(out, dim=-1)).double().cpu().numpy()

    def predict_batch(self, X, block: int = 1024) -> np.ndarray:
        """`predict` for the rows of `X`: class indices, 0/1 rows for a
        multi-label schema or values for regression, `block` rows per pass."""
        if self._multilabel:
            return (self.predict_proba_batch(X, block) >= self.thresholds).astype(np.int64)
        if not self._regression:
            return self.predict_proba_batch(X, block).argmax(axis=1)
        torch = _torch()
        X = np.asarray(X, dtype=np.float64)
        mean, deviation = self._target_scale()
        with torch.no_grad():
            parts = [self._outputs(X[i:i + block]) for i in range(0, len(X), block)]
            return (torch.cat(parts) if parts else torch.zeros(0)).double().cpu().numpy() * deviation + mean

    def predict_proba(self, instance):
        """Class probabilities; for a multi-label schema, the probability of
        each label on its own (they do not add up to 1)."""
        if self._regression:
            raise ValueError("predict_proba is for classification")
        torch = _torch()
        with torch.no_grad():
            out = self._outputs(instance.x[None, :])[0]
            return (torch.sigmoid(out) if self._multilabel else torch.softmax(out, dim=-1)).double().cpu().numpy()

    def predict(self, instance):
        """The class index; the value, for regression; for a multi-label
        schema, a 0/1 vector: label i is 1 when its probability reaches
        `thresholds[i]`."""
        if self._multilabel:
            return (self.predict_proba(instance) >= self.thresholds).astype(np.int64)
        if not self._regression:
            return int(np.argmax(self.predict_proba(instance)))
        mean, deviation = self._target_scale()
        with _torch().no_grad():
            return float(self._outputs(instance.x[None, :])[0]) * deviation + mean

    # -- learning --------------------------------------------------------------
    def train(self, instance) -> None:
        """Stores the instance; every `update_every` instances runs one step."""
        y = (np.asarray(instance.y_labels, dtype=np.float32) if self._multilabel
             else instance.y_value if self._regression else instance.y_index)
        if self._multilabel and not (y >= 0).any():
            return  # no label is known: nothing to learn from
        if self.normalize_targets:  # Welford
            self._target[0] += 1
            delta = y - self._target[1]
            self._target[1] += delta / self._target[0]
            self._target[2] += delta * (y - self._target[1])
        self._pending.append((np.array(instance.x, dtype=np.float64), y))
        if len(self._pending) >= self.update_every:
            self._step()

    def flush(self) -> None:
        """Learns now from the instances that are waiting."""
        if self._pending:
            self._step()

    def _step(self) -> None:
        torch = _torch()
        start = time.perf_counter()
        replayed = []
        if self.replay is not None and len(self.replay):
            replayed = self.replay.sample(round(self.replay_ratio * len(self._pending)))
        batch = self._pending + replayed
        targets = torch.as_tensor(np.stack([y for _, y in batch]), device=self._device,
                                  dtype=torch.float32 if self._regression or self._multilabel else torch.long)
        known = targets >= 0 if self._multilabel else None
        if self.normalize_targets:
            mean, deviation = self._target_scale()
            targets = (targets - mean) / deviation
        self.module.train()
        try:
            with torch.enable_grad():
                each = self.loss(self._outputs(np.stack([x for x, _ in batch])), targets)
                if known is not None and not bool(known.all()):
                    if each.shape != targets.shape:
                        raise ValueError("with unknown labels (-1) the loss must return one value per label")
                    each = each * known
                    loss = each.sum() / known.sum()
                else:
                    loss = each.mean()
                self._optimizer.zero_grad()
                (loss if self._scaler is None else self._scaler.scale(loss)).backward()
        finally:
            self.module.eval()
        if self._scaler is not None:
            self._scaler.unscale_(self._optimizer)  # the clip below is on the true gradients
        if self.gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.module.parameters(), self.gradient_clip)
        if self._scaler is None:
            self._optimizer.step()
        else:
            self._scaler.step(self._optimizer)
            self._scaler.update()
        if replayed and hasattr(self.replay, "update"):
            if each.dim() == 0:
                raise ValueError("this replay buffer needs a loss per instance, and the loss returned a single number")
            self.replay.update(each.detach().reshape(len(batch), -1).mean(dim=1)[-len(replayed):].tolist())
        if self.replay is not None:
            for x, y in self._pending:
                self.replay.add(x, y)
        self._pending = []
        self.telemetry["updates"] += 1
        self.telemetry["last_loss"] = float(loss.detach())
        self.telemetry["update_seconds"] += time.perf_counter() - start

    # -- checkpoints -----------------------------------------------------------
    def save_checkpoint(self, path) -> None:
        """Saves the whole learner, to resume with `from_checkpoint`: the
        weights and buffers of the module, the optimiser, the instances
        waiting for a step, the replay buffer, the loss (with its state, if
        it has one), the thresholds, the statistics of the targets, the
        gradient scaler and PyTorch's random generators.

        The module, the loss and the optimiser builder are also saved as
        objects when they can be pickled; one that cannot (a lambda, a class
        defined inside a function) has to be passed to `from_checkpoint`.

        The file holds pickled objects: load only checkpoints you trust."""
        torch = _torch()
        cuda = self._device.type == "cuda"
        state = {
            "format": CHECKPOINT_FORMAT, "learner": type(self).__name__, "schema": self.schema,
            "init": dict(update_every=self.update_every, replay_ratio=self.replay_ratio, gradient_clip=self.gradient_clip,
                         input_shape=self.input_shape, device=str(self._device), normalize_targets=self.normalize_targets,
                         mixed_precision=self.mixed_precision),
            "target": list(self._target), "scaler": None if self._scaler is None else self._scaler.state_dict(),
            "module": _pickled(self.module), "loss": _pickled(self.loss), "optimizer_factory": _pickled(self._optimizer_factory),
            "weights": {k: v.detach().cpu().clone() for k, v in self.module.state_dict().items()},
            "optimizer": self._optimizer.state_dict(), "pending": list(self._pending), "replay": self.replay,
            "thresholds": getattr(self, "thresholds", None), "telemetry": dict(self.telemetry),
            # Dropout draws from PyTorch's global generators.
            "rng": (torch.get_rng_state(), torch.cuda.get_rng_state(self._device) if cuda else None),
        }
        with writing(path) as f:   # a crash while writing leaves the previous file
            torch.save(state, f)

    @classmethod
    def from_checkpoint(cls, path, module=None, loss=None, optimizer=None, device: str | None = None):
        """The learner saved by `save_checkpoint`, ready to continue, on
        `device` (default: where it was). `module`, `loss` and `optimizer`
        are needed only if the saved ones could not be pickled: build them
        as before. A `module` passed here receives the saved weights; a
        `loss` passed here starts without the state of the saved one."""
        torch = _torch()
        state = torch.load(path, weights_only=False, map_location="cpu")
        if not isinstance(state, dict) or state.get("learner") != cls.__name__:
            raise ValueError(f"not a {cls.__name__} checkpoint")
        if state["format"] > CHECKPOINT_FORMAT:
            raise ValueError(f"checkpoint format {state['format']} is newer than this version of fugaxml reads ({CHECKPOINT_FORMAT})")

        def part(given, name):
            if given is not None:
                return given
            if state[name] is None:
                raise ValueError(f"the {name.replace('_factory', '')} of this checkpoint could not be pickled: pass it to from_checkpoint")
            return pickle.loads(state[name])

        module = part(module, "module")
        module.load_state_dict(state["weights"])
        learner = cls(state["schema"], module, part(loss, "loss"), part(optimizer, "optimizer_factory"), replay=state["replay"],
                      **{**state["init"], "device": device or state["init"]["device"]})
        learner._optimizer.load_state_dict(state["optimizer"])
        learner._pending, learner.telemetry = list(state["pending"]), dict(state["telemetry"])
        learner._target = list(state.get("target", learner._target))
        if learner._scaler is not None and state.get("scaler"):
            learner._scaler.load_state_dict(state["scaler"])
        if state["thresholds"] is not None:
            learner.thresholds = state["thresholds"]
        cpu_rng, cuda_rng = state["rng"]
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None and learner._device.type == "cuda":
            torch.cuda.set_rng_state(cuda_rng, learner._device)
        return learner

    def __str__(self) -> str:
        return f"TorchLearner({type(self.module).__name__})"

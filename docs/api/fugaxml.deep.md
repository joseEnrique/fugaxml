# `fugaxml.deep`

Online learning with any PyTorch module.

## `AdaptiveFocalLoss`

```python
AdaptiveFocalLoss(gamma: float = 2.0, decay: float = 0.99, floor: float = 0.05)
```

A focal loss whose `alpha` follows the stream, label by label: the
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
rates are part of the loss object and are saved with a checkpoint.

## `FocalLoss`

```python
FocalLoss(gamma: float = 2.0, alpha: float | None = None)
```

Focal loss on one logit per label (Lin et al., 2017, "Focal Loss for
Dense Object Detection"): binary cross-entropy times `(1 - p) ** gamma`,
where `p` is the probability the model gives to the true value, so what
is already predicted well weighs less. `gamma=0` is binary
cross-entropy. `alpha` (None: no weighting) multiplies the positives by
`alpha` and the negatives by `1 - alpha`. Returns one loss per label; it
is masked: 0 where the target is below 0 (a label that is not known).

## `TorchLearner`

```python
TorchLearner(schema, module, loss=None, optimizer=None, update_every: int = 16, replay=None, replay_ratio: float = 1.0, gradient_clip: float | None = None, input_shape=None, device: str | None = None, normalize_targets: bool = False, mixed_precision: bool = False)
```

A PyTorch module that learns from a stream.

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

| Method | What it does |
|---|---|
| `flush() -> None` | Learns now from the instances that are waiting. |
| `from_checkpoint(path, module=None, loss=None, optimizer=None, device: str \| None = None)` | The learner saved by `save_checkpoint`, ready to continue, on `device` (default: where it was). `module`, `loss` and `optimizer` are needed only if the saved ones could not be pickled: build them as before. A `module` passed here receives the saved weights; a `loss` passed here starts without the state of the saved one. |
| `predict(instance)` | The class index; the value, for regression; for a multi-label schema, a 0/1 vector: label i is 1 when its probability reaches `thresholds[i]`. |
| `predict_batch(X, block: int = 1024) -> np.ndarray` | `predict` for the rows of `X`: class indices, 0/1 rows for a multi-label schema or values for regression, `block` rows per pass. |
| `predict_proba(instance)` | Class probabilities; for a multi-label schema, the probability of each label on its own (they do not add up to 1). |
| `predict_proba_batch(X, block: int = 1024) -> np.ndarray` | `predict_proba` for the rows of `X`, `block` rows per pass of the module. |
| `save_checkpoint(path) -> None` | Saves the whole learner, to resume with `from_checkpoint`: the weights and buffers of the module, the optimiser, the instances waiting for a step, the replay buffer, the loss (with its state, if it has one), the thresholds, the statistics of the targets, the gradient scaler and PyTorch's random generators. |
| `train(instance) -> None` | Stores the instance; every `update_every` instances runs one step. |

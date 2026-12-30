# `fugaxml.foundation`

Pretrained foundation models as encoders for online learners.

## `DriftAwareFoundationLearner`

```python
DriftAwareFoundationLearner(schema, model, detector, adaptation_policy: str = 'drift_triggered', on_drift=('clear_replay', 'boost_learning_rate'), signal: str = 'error', period: int = 256, warmup: int = 256, adaptation_window: int = 256, extra_steps: int = 4, boost: float = 5.0, max_adapters: int = 4, recent: int = 64, head_shrink: float = 0.1, **kwargs)
```

An `OnlineAdapterLearner` whose steps are decided by a policy and a
drift detector.

`detector` is a FugaxML drift detector (for example `ADWIN()`); it is fed
one value per trained instance: the prediction error (`signal="error"`,
0 or 1; the absolute scaled error in regression) or one minus the top
class probability (`signal="confidence"`, which needs no label), or how
far the embedding of the instance is from the mean embedding so far
(`signal="embedding"`: half of one minus their cosine. It needs no label
and sees changes in the inputs, not in their labels. It is meant for a
head-only learner, because LoRA moves the embeddings by itself).

`adaptation_policy`:

- "continuous": a step every `update_every` instances (drift only
  triggers `on_drift`);
- "periodic": a step every `period` instances;
- "drift_triggered": steps for the first `warmup` instances and for
  `adaptation_window` instances after each drift, none otherwise;
- "hybrid": periodic, plus the window after each drift.

Instances always enter the replay buffer, whether or not a step runs.

`on_drift` lists what a detection does, in this order: "consolidate"
(calls `consolidate()`, for `ewc`); "switch_adapter" (below); "reset_head";
"shrink_head" (multiplies the head by `head_shrink`: it stops being
confidently wrong and still keeps its answers after a false alarm);
"clear_replay" (the buffer holds the old concept, whose labels may now be
wrong); "boost_learning_rate" (multiplies the head's learning rate by
`boost` during the adaptation window; the adapters keep theirs); "extra_steps" (`extra_steps` immediate
steps on replay samples, so it does nothing after "clear_replay").

"switch_adapter" keeps the trained weights (head and adapters) of up to
`max_adapters` past concepts. At a detection it stores the current ones
and tries every stored set on the newest `update_every` instances of the
last `recent`; if one has a lower loss than the current weights, it is
loaded: a concept that comes back is recognised instead of learned again.

`events` records every detection and what was done; `telemetry` also
counts the steps that the policy skipped.

| Method | What it does |
|---|---|
| `adapter_state() -> dict` | The trained weights only (head and LoRA), as CPU tensors. |
| `consolidate(samples: int = 256) -> None` | Marks what has been learned so far as worth keeping, for `ewc`: the current weights become the anchor, and the importance of each is estimated from up to `samples` instances of the replay buffer (the squared gradient of the loss over batches of 8, an approximation of the diagonal of the Fisher information). A second call averages the new importances with the old ones. Does nothing without replayed instances. |
| `flush() -> None` | Learns now from the instances that are waiting and applies any accumulated gradient. |
| `from_checkpoint(path, model: FoundationModel \| None = None, device: str \| None = None)` | The learner saved by `save_checkpoint`, ready to continue. |
| `load_adapter(path) -> None` | Load the weights saved with `save_adapter(path)` (see `load_adapter_state`). |
| `load_adapter_state(state: dict) -> None` | Copy into the model the weights of an `adapter_state()` dict. ValueError if its entries or their shapes are not those of this learner (another model, schema or adapter configuration). |
| `observe(instance)` | `predict`, for an instance whose label will come later or never. A signal that needs no label ("confidence", "embedding") is given to the detector now, and a detection acts now; pass `observed=True` to `train` when the label arrives so that it is not counted again. |
| `predict(instance)` | The predicted class index, the 0/1 vector of labels for a multi-label schema (probabilities against `thresholds`), or the value for regression; kept for the drift signal of the next `train`. |
| `predict_batch(X) -> np.ndarray` | Class indices, values for a regression schema or 0/1 rows for a multi-label one, for the rows of `X`. |
| `predict_proba(instance)` | The class (or label) probabilities for the instance; they are kept for the drift signal of the next `train`. |
| `predict_proba_batch(X) -> np.ndarray` | Class probabilities for the rows of `X` (one series per row), 64 rows per pass. |
| `save_adapter(path) -> None` | Saves the head and the adapters (not the pretrained model, the optimiser or the replay buffer). |
| `save_checkpoint(path) -> None` | Saves the whole learner, to resume with `from_checkpoint`: trained weights, optimiser, learning rates, replay buffer, instances waiting for a step, accumulated gradients, random generators, the scale of the target, the EWC anchor, the settings it was created with and (for a drift-aware learner) the detector, the policy's counters and the stored adapters. The pretrained model is saved as its id and revision, not its weights. |
| `train(instance, prediction=None, observed: bool = False) -> None` | Learns from a labelled instance. `prediction` is what `predict` (or `observe`) returned for it earlier, if that was not just now: the error signal then uses it instead of predicting again. `observed=True` says that `observe` already gave this instance to the detector. |

## `FoundationAutoML`

```python
FoundationAutoML(schema, candidates: dict, grace_period: int = 256, warm_start: int = 256, margin: float = 0.0, max_candidates: int | None = None, time_budget: float | None = None, memory_budget: float | None = None, cycles: int | None = 1, metric=None)
```

Picks the best of several learners on the stream itself.

    automl = FoundationAutoML(schema, {
        "bolt + tree": lambda: OnlineTransferLearner(schema, load("amazon/chronos-bolt-tiny"), HoeffdingTree),
        "t5 + LoRA": (lambda: OnlineAdapterLearner(schema, load("amazon/chronos-t5-tiny"), adapter=LoRA()), 35e6),
    }, grace_period=256, time_budget=600, memory_budget=2e9)

`candidates` maps a name to a function that builds a learner (anything
with `predict` and `train`: an encoder with a head, LoRA settings, a
replay or context strategy, a drift policy, an in-context tabular
model), or to `(function, bytes)` with an estimate of the memory it
needs. Nothing is built until its turn, in the order given.

The first candidate that fits is the incumbent. Each later one is built,
warmed up on the last `warm_start` labelled instances, and then runs
beside the incumbent for `grace_period` instances; it replaces the
incumbent if its score over them is higher by more than `margin`
(accuracy, in [0, 1]; for regression minus the mean absolute error; for
multi-label minus the Hamming loss). The loser is released before the
next one is built, so never more than two are loaded.

For a multi-label schema `metric` chooses what is compared: `"hamming"`
(the default), `"macro_f1"` (the mean F1 of the labels over the
comparison, in [0, 1], which does not let a rare label disappear among
the frequent ones), or a function `cost(y_true, y_pred)` returning the
cost of one prediction, lower being better (a missed failure can cost
more than a false alarm). Labels that are -1 in `y_true`, not known,
are left out of the first two; a cost function receives them as they
are. To save a checkpoint the function must be one pickle can find (a
module-level function, not a lambda).

`cycles` is how many times the list of candidates is gone through (1 by
default). A choice made on one stretch of the stream says nothing about
what happens after a later change, so with `cycles=None` the candidates
that lost are tried again, in order, for as long as the budgets allow:
selection then never ends, and neither does its cost.

Budgets, all optional:
- `max_candidates`: how many times a candidate may be built, the incumbent included;
- `time_budget`: seconds that challengers may cost in total (building,
  warming up, predicting and learning). When it runs out the current
  challenger is dropped and no other is tried;
- `memory_budget`: bytes. A candidate whose estimate, added to the
  incumbent's, exceeds it is not built. Without an estimate it is
  built, measured (4 bytes per pretrained parameter) and dropped at
  once if it does not fit.
If no candidate fits the memory budget, the constructor raises.

`history` has one entry per candidate (outcome, instances, score,
seconds); `telemetry` the totals; `incumbent` the current name.

Labels that arrive later: `predict_with_context(instance)` returns, as
the context, what every loaded candidate predicted, with the number of
the comparison under way; `train(instance, context=...)` scores those
predictions (`DelayedLabels` and `prequential_evaluation` do this).
Both candidates are scored on an instance only if both predicted it in
the comparison that is still running, so a comparison is always over
the same instances for both. A candidate that was loaded after the
prediction gets no score for it, and the prediction of a candidate
that has been dropped since is discarded; every loaded candidate still
learns from the instance. Without a context `train` scores what the
candidates predict at that moment, which is right when the label comes
right after the prediction.

| Method | What it does |
|---|---|
| `from_checkpoint(directory, candidates: dict, restore=None)` | The selector saved by `save_checkpoint`, ready to continue. |
| `predict(instance)` | The incumbent's prediction for the instance. A challenger that is loaded predicts it too, so that `train` can score both. |
| `predict_proba(instance)` | The incumbent's `predict_proba` for the instance. |
| `predict_with_context(instance)` | The incumbent's prediction, and as the context what each loaded candidate predicted (with its own context, if it has one) and the comparison it was predicted in. |
| `save_checkpoint(directory) -> None` | Saves the selection and the one or two loaded candidates into `directory` (created if needed; what was there is replaced in one step), to continue with `from_checkpoint`. |
| `train(instance, context=None) -> None` | Score what each loaded candidate predicted for the instance, then train them on it; when the challenger has `grace_period` scored instances, the better of the two stays. `context` is that of `predict_with_context`, for labels that arrive after the prediction. |

## `FoundationModel`

```python
FoundationModel(native, load_args: tuple)
```

A pretrained model. Build it with `from_pretrained`, or with
`from_torch` for a PyTorch encoder of your own.

| Method | What it does |
|---|---|
| `embed(x, missing: str = 'error', variates: int = 1, joint: bool = False) -> np.ndarray` | Embedding of one input (1-D, returns `(embedding_dim,)`) or of each row (2-D, or a list of series of different lengths; returns `(rows, embedding_dim)`). Deterministic, and each row is embedded on its own, so embedding a whole stream in one call gives exactly what embedding it instance by instance gives. |
| `forecast(context, prediction_length: int, num_samples: int = 20, seed: int = 1, missing: str = 'error') -> np.ndarray` | Sample paths `(num_samples, prediction_length)` of what follows `context` (past values, oldest first). Only `context` is read. `missing`: see `forecast_quantiles`. |
| `forecast_quantiles(context, prediction_length: int, quantile_levels=(0.1, 0.5, 0.9), num_samples: int = 20, seed: int = 1, past_covariates=None, future_covariates=None, missing: str = 'error') -> np.ndarray` | Quantiles `(len(quantile_levels), prediction_length)` of what follows `context`. Chronos-Bolt, Chronos-2 and Chronos-3 output them directly (levels within the range the model was trained on, 0.1 to 0.9 for Bolt; `num_samples` and `seed` are not used); for Chronos-T5 they are the quantiles of `forecast`'s sample paths. |
| `from_pretrained(model_id: str, revision: str \| None = None, sha256: str \| None = None, cache_dir: str \| None = None, offline: bool = False, backend: str = 'auto', device: str = 'cpu', frozen: bool = True) -> "'FoundationModel'"` | Loads a Hub model (`owner/name`) or a local directory holding `config.json` and `model.safetensors`. |
| `from_torch(module, encode, embedding_dim: int, name: str = 'custom', encoder=None, forecast=None, forecast_loss=None) -> "'FoundationModel'"` | Wraps any PyTorch encoder, so that every learner of this package works with it. |

## `LoRA`

```python
LoRA(rank: int = 8, alpha: float = 16.0, dropout: float = 0.0, target_modules: tuple = ('q', 'v'), mixing_layers: bool = False) -> None
```

Low-Rank Adaptation (Hu et al., 2021): every targeted linear layer `W`
gains a trainable update `(alpha / rank) * B @ A`, with `B` starting at
zero so that the model is unchanged until it learns. `W` stays frozen.

`target_modules` are the names of the linear layers inside each attention
block; for T5, "q", "k", "v" and "o". `dropout` is applied to the input
of the update while training (it uses PyTorch's global random generator).

`mixing_layers=True` (Chronos-2 and Chronos-3) also adapts the layers
in which the variables of one instance attend to each other. They only
do so with `joint=True` or when forecasting several variables.

## `OnlineAdapterLearner`

```python
OnlineAdapterLearner(schema, model: FoundationModel, adapter: LoRA | None = None, learning_rate: float = 0.0001, head_learning_rate: float | None = None, update_every: int = 32, replay=None, replay_buffer_size: int = 1024, replay_ratio: float = 1.0, gradient_clip: float | None = 1.0, accumulate: int = 1, ewc: float = 0.0, distill: float = 0.0, seed: int = 1, missing: str = 'error', variates=1, joint: bool = False, statistics: int = 0)
```

A pretrained encoder with a trainable head and optional LoRA adapters.

    learner = OnlineAdapterLearner(schema, model, adapter=LoRA(rank=8))
    for instance in stream:
        prediction = learner.predict(instance)
        learner.train(instance)
    learner.flush()

`adapter=None` trains the head only. `replay` is a buffer from
`fugaxml.foundation.replay` (default: a reservoir of `replay_buffer_size`;
0 disables replay) and `replay_ratio` is how many replayed instances join
a step per new instance. `accumulate` steps of gradients are summed before
the weights move. `gradient_clip` bounds the gradient norm (None: no clip).

`head_learning_rate=None` sets it at the first step to `1.5 / (1 + s)`,
where `s` is the mean sum of absolute values of the embeddings in that
step. Adam moves every weight, and the bias, by about the learning rate,
so this bounds the first change of a head output to about 1.5 whatever
the scale of the model's embeddings (which differs by a factor of 60
between Chronos-T5 and Chronos-3). It gives about 0.2 for Chronos-T5 tiny.

Against forgetting, besides replay:

- `distill > 0` adds, for every replayed instance, `distill` times the
  squared difference between the model's outputs now and those it gave
  when the instance was stored (Dark Experience Replay, Buzzega et al.,
  2020). It needs a replay buffer.
- `ewc > 0` adds an Elastic Weight Consolidation penalty (Kirkpatrick et
  al., 2017) that pulls the trained weights towards their values at the
  last `consolidate()`, each weighted by how much the loss depended on it.
  Nothing is penalised until `consolidate()` is called.
- `replay=PrioritizedReplay(...)` replays the worst-predicted instances
  more often.

`variates=n`: an instance holds `n` variables one after another
(`n * length` values). Each goes through the encoder and the head reads
their embeddings side by side. `joint=True` (Chronos-2 and Chronos-3)
lets the variables attend to each other inside the encoder.
`variates=[96, 24]`: the variables have these lengths (sensors sampled
at different rates). With `joint=True` they are taken to cover the same
span of time: each value of a shorter one is repeated up to the rate
of the longest.

`statistics=k` (0: none): the models scale every series, so the level
and the spread of the values do not reach the head. With `k`, each
variable is cut into `k` pieces; the mean, the standard deviation, the
minimum and the maximum of each piece (the absolute statistics of
arXiv 2510.26777), scaled by their running mean and deviation, go
through a small network (one hidden layer of 32) whose outputs are
added to the head's. Its last layer is reset or shrunk with the head.

`telemetry` reports the number of steps, the last loss and gradient norm,
the size of the last weight change and the time spent in steps.

`save_checkpoint(path)` writes everything needed to go on learning as if
the process had never stopped, and `from_checkpoint(path)` builds the
learner back; `save_adapter` and `load_adapter` handle the trained
weights only.

| Method | What it does |
|---|---|
| `adapter_state() -> dict` | The trained weights only (head and LoRA), as CPU tensors. |
| `consolidate(samples: int = 256) -> None` | Marks what has been learned so far as worth keeping, for `ewc`: the current weights become the anchor, and the importance of each is estimated from up to `samples` instances of the replay buffer (the squared gradient of the loss over batches of 8, an approximation of the diagonal of the Fisher information). A second call averages the new importances with the old ones. Does nothing without replayed instances. |
| `flush() -> None` | Learns now from the instances that are waiting and applies any accumulated gradient. |
| `from_checkpoint(path, model: FoundationModel \| None = None, device: str \| None = None)` | The learner saved by `save_checkpoint`, ready to continue. |
| `load_adapter(path) -> None` | Load the weights saved with `save_adapter(path)` (see `load_adapter_state`). |
| `load_adapter_state(state: dict) -> None` | Copy into the model the weights of an `adapter_state()` dict. ValueError if its entries or their shapes are not those of this learner (another model, schema or adapter configuration). |
| `predict(instance)` | The class index; the value, for regression; for a multi-label schema, a 0/1 vector: label i is 1 when its probability reaches `thresholds[i]` (0.5 unless changed). |
| `predict_batch(X) -> np.ndarray` | Class indices, values for a regression schema or 0/1 rows for a multi-label one, for the rows of `X`. |
| `predict_proba(instance)` | Class probabilities; for a multi-label schema, the probability of each label on its own (they do not add up to 1). |
| `predict_proba_batch(X) -> np.ndarray` | Class probabilities for the rows of `X` (one series per row), 64 rows per pass. |
| `save_adapter(path) -> None` | Saves the head and the adapters (not the pretrained model, the optimiser or the replay buffer). |
| `save_checkpoint(path) -> None` | Saves the whole learner, to resume with `from_checkpoint`: trained weights, optimiser, learning rates, replay buffer, instances waiting for a step, accumulated gradients, random generators, the scale of the target, the EWC anchor, the settings it was created with and (for a drift-aware learner) the detector, the policy's counters and the stored adapters. The pretrained model is saved as its id and revision, not its weights. |
| `train(instance) -> None` | Stores the instance; every `update_every` instances runs one step. |

## `OnlineForecaster`

```python
OnlineForecaster(model, prediction_length: int, context_length: int = 512, adapter: LoRA | None = None, learning_rate: float = 1e-05, update_every: int = 16, batch_size: int = 8, replay_buffer_size: int = 256, gradient_clip: float | None = 1.0, quantile_levels=(0.1, 0.5, 0.9), min_context: int = 32, seed: int = 1, variates: int = 1, past_covariates=(), future_covariates=(), frequency=None)
```

Quantile forecasts of one series, updated value by value.

    forecaster = OnlineForecaster(model, prediction_length=24, adapter=LoRA(rank=4))
    for value in series:
        quantiles = forecaster.forecast()     # (levels, 24), from the values so far
        forecaster.update(value)              # the next value is now known

`adapter=None` (default) leaves the model frozen: `update` only stores
the value. With a `LoRA` the encoder gets adapters and they are trained
online (PyTorch backend; the architectures in `ADAPTABLE`: Chronos-Bolt,
Chronos-2 and Chronos-3, and models that bring their own loss: TimesFM
through `load_timesfm`, or `from_torch(..., forecast_loss=...)`;
Chronos-T5 is refused).

Training never sees the future: a pair is the `prediction_length` newest
observed values as target and the values before them as context. Every
`update_every` values one step is taken on the newest pair plus up to
`batch_size - 1` earlier pairs from a reservoir of `replay_buffer_size`.

Several variables and covariates (Chronos-2 and Chronos-3, PyTorch):
`variates=n` makes the series a vector of `n` values per step, forecast
jointly: `update` takes the vector and `forecast` returns
`(variates, levels, prediction_length)`. `past_covariates` and
`future_covariates` are names of extra numeric series that help the
forecast and are not forecast themselves. `update(value, covariates)`
takes one value of each per step. The values of the `future_covariates`
are known ahead (the calendar, a plan): `forecast(future_covariates)`
needs their next `prediction_length` values. When adapting, the loss is
computed on the variables only; a pair carries the covariates of its own
steps, and the future values of a past covariate are never given to the
model.

Irregular sampling: the models read values at a fixed step, so with
`frequency` (the length of one step: a number, a `timedelta` or a
`numpy.timedelta64`) `update(value, timestamp=t)` puts each observation
on that grid, starting at the first timestamp. Observations that fall
in the same step are averaged, a step with none is a missing value, and
a timestamp before the step in progress raises. `forecast()` then
covers the steps after the one in progress; `forecast_timestamps()`
gives where each begins.

`context_length` bounds what is kept and read (steps; older ones are
dropped). A NaN value is a missing observation: the models mask it, in
the context and in the target. `telemetry` counts steps and their loss.
`save_checkpoint` and `from_checkpoint` stop and resume it.

| Method | What it does |
|---|---|
| `adapter_state() -> dict` | The trained LoRA weights, as CPU tensors. |
| `forecast(future_covariates: dict \| None = None) -> np.ndarray` | Quantiles `(len(quantile_levels), prediction_length)` of the next values, from the last `context_length` steps given to `update`; with `variates > 1`, `(variates, levels, prediction_length)`. `future_covariates`: name -> the next `prediction_length` values of each covariate declared as known ahead. |
| `forecast_timestamps()` | Where each forecast step begins (with `frequency`). |
| `from_checkpoint(path, model=None, device: str \| None = None)` | The forecaster saved by `save_checkpoint`, ready to continue. The base model is loaded again from its id and revision, on `device` (default: where it was); a `from_torch` model must be built again and passed as `model`. With an adapter the model must be freshly loaded. |
| `load_adapter_state(state: dict) -> None` | Copy into the model the LoRA weights of an `adapter_state()` dict. ValueError if its entries are not those of this adapter configuration. |
| `save_checkpoint(path) -> None` | Saves everything needed to continue with `from_checkpoint`: the steps kept, the counters, and with an adapter its weights, the optimiser, the stored pairs and the random generators. Not the pretrained weights. The file holds pickled objects: load only checkpoints you trust. |
| `update(value, covariates: dict \| None = None, timestamp=None) -> None` | The next step of the series: a number (or `variates` numbers), NaN where it was not observed, and one value of every covariate. With `frequency`, an observation made at `timestamp`. |

## `OnlineInContextLearner`

```python
OnlineInContextLearner(schema, estimator, context_size: int = 1000, context=None, refit_every: int = 32, detector=None, keep_on_drift: int = 64, seed: int = 1)
```

Keeps a bounded context of labelled instances and predicts with a
model that learns from it in context.

    from tabicl import TabICLClassifier
    learner = OnlineInContextLearner(schema, TabICLClassifier(), context_size=1000)

`estimator` is any object with `fit(X, y)` and `predict_proba(X)` (with
`classes_`), or `predict(X)` for a regression schema: `TabPFNClassifier`,
`TabICLClassifier`, their regressors, or a scikit-learn estimator.

`train` stores the instance in the context; nothing else is learned.
`context` chooses what the context keeps when it is full: by default the
newest `context_size` instances (`FIFOReplay`); `ReservoirReplay` keeps a
uniform sample of the whole stream, `ClassBalancedReplay` the same number
per class.

The model is given the context again (`fit`) at a prediction after
`refit_every` new instances, and more often while the context is smaller
than that or when a class appears that it has not seen, so predictions
use labels that are at most `refit_every` instances old. A lower value follows the stream more closely and costs a
`fit` more often.

With a `detector` (a FugaxML drift detector, classification only) each
trained instance feeds it the prediction error, and a detection empties
the context except for the newest `keep_on_drift` instances.

`telemetry` counts fits, predictions, detections and their seconds;
`events` lists the detections.

`save_checkpoint(path)` saves the context and everything else the
learner holds except the model; `from_checkpoint(path, estimator)` takes
a new estimator of the same kind and gives it the same rows again.

| Method | What it does |
|---|---|
| `from_checkpoint(path, estimator)` | The learner saved by `save_checkpoint`. `estimator` is a new model created as the saved one was (same class and options); it is fitted on the rows the saved model had, so predictions continue as they were, to the extent that the model's `fit` is deterministic. |
| `predict(instance)` | The predicted class index, or the value for a regression schema, for one instance. |
| `predict_batch(X) -> np.ndarray` | Class indices, or values for a regression schema, for the rows of `X`. |
| `predict_proba(instance)` | The class probabilities for one instance (`predict_proba_batch` on one row). |
| `predict_proba_batch(X) -> np.ndarray` | Class probabilities for the rows of `X`, one row per instance and one column per class of the schema, in one call to the model. |
| `save_checkpoint(path) -> None` | Saves the context, the detector, the counters and the rows the model was last given; not the model itself (pretrained weights). The file is a pickle: load only checkpoints you trust. |
| `train(instance, prediction=None, observed: bool = False) -> None` | Stores a labelled instance in the context. `prediction` is what the learner predicted for it earlier; the detector then uses it (otherwise the prediction remembered for these values, or one made now). `observed` is accepted for `DelayedLabels` and has no effect: the detector here only reads errors. |

## `OnlineTransferLearner`

```python
OnlineTransferLearner(schema: Schema, encoder: FoundationModel, estimator, normalize: bool = False, missing: str = 'error', variates=1, joint: bool = False, statistics: int = 0)
```

A frozen encoder followed by an online FugaxML model.

    learner = OnlineTransferLearner(schema, encoder, NaiveBayes)

`schema` describes the raw instances (for a time-series encoder each
instance is a window of the series). `estimator` is a FugaxML classifier
or regressor class, or any callable taking the schema of the embeddings.
The object has `train`, `predict` and `predict_proba`, so
`prequential_evaluation` takes it. Each instance is embedded once even
when it is predicted and then learned.

`normalize=True` scales each embedding to unit length. `missing` says
what to do with NaN in an instance, as in `FoundationModel.embed`:
"error" (default), "ffill" or "mask". `variates=n`: an instance holds
`n` variables one after another; the estimator gets their embeddings
side by side (`joint=True`: encoded together, Chronos-2 and Chronos-3).

`statistics=k` (0: none): the models scale every series, so the level
and the spread of the values do not reach the embedding. With `k`, each
variable is cut into `k` pieces and the mean, the standard deviation,
the minimum and the maximum of each piece go to the estimator next to
the embedding (arXiv 2510.26777, which uses 8).

| Method | What it does |
|---|---|
| `load(path) -> "'OnlineTransferLearner'"` | Only load files you trust: pickle can run code. |
| `predict(instance: Instance)` | The estimator's prediction for the embedding of the instance. |
| `predict_proba(instance: Instance)` | The estimator's `predict_proba` for the embedding of the instance. |
| `save(path) -> None` | Saves the learner: the online model in full, the encoder as its id, revision and weights hash (it is loaded again from the cache or Hub). |
| `train(instance: Instance) -> None` | Train the estimator on the embedding of the instance, with the instance's target. |

## `load_moment`

```python
load_moment(model_id: str = 'AutonLab/MOMENT-1-small', revision: str | None = None, device: str = 'cpu') -> FoundationModel
```

MOMENT (Auton Lab, MIT; the small one has 35 M parameters), from the
`momentfm` package (`pip install --no-deps momentfm`: it pins old
versions of its dependencies).

Embedding only: the model reads exactly 512 values with a mask (shorter
series are left-padded, longer ones keep their last 512) and returns the
mean of its patch states over the patches that hold real values. Its
forecasting head is not pretrained, so no forecast is offered. LoRA:
the default `LoRA()` names (it is built on T5).

## `load_text_encoder`

```python
load_text_encoder(model_id: str = 'sentence-transformers/all-MiniLM-L6-v2', revision: str | None = None, device: str = 'cpu', chunks: int = 1, pooling: str | None = None) -> FoundationModel
```

A text encoder from `transformers` (default: all-MiniLM-L6-v2, 23 M
parameters, Apache-2.0, 384 numbers per text).

An instance holds the token ids of a text, padded to a fixed length:
`model.tokenize(texts, max_length=128)` returns that array, one row per
text, and it is what a stream is made of. LoRA:
`LoRA(target_modules=("query", "value"))`.

Long texts: with `chunks=n` a text is cut into up to `n` pieces of
`max_length` tokens instead of being cut at the first; a row holds the
pieces one after another (`n * max_length` ids), each goes through the
encoder and the embedding is their mean, weighted by their number of
tokens. Time and memory grow with `n`.

The embedding of a piece is the mean of the last states over its real
tokens (`pooling="mean"`) or the state of its first token (`"cls"`);
the default is what each tested model was trained with. Tested:
all-MiniLM-L6-v2, paraphrase-multilingual-MiniLM-L12-v2 (50 languages),
BAAI/bge-small-en-v1.5 and intfloat/e5-small-v2 (whose texts are
prefixed with "query: ", as its authors ask). Other BERT-like models of
`transformers` work if their pad token id is not a token of the text.

## `load_timesfm`

```python
load_timesfm(model_id: str = 'google/timesfm-2.5-200m-transformers', revision: str | None = None, device: str = 'cpu') -> FoundationModel
```

TimesFM 2.5 (Google, 199 M parameters, Apache-2.0), from `transformers`.

Embedding: the mean of the decoder's states, one per patch of 32 values
(1,280 numbers); a series is left-padded to a multiple of 32, so at most
its first patch holds padding. Forecasting: up to 128 steps, quantiles
0.1 to 0.9 (other levels inside that range are interpolated). LoRA:
`LoRA(target_modules=("q_proj", "v_proj"))`, for a learner and for an
`OnlineForecaster`, which trains it on the model's own loss. It does
not accept NaN.

## `load_timestral`

```python
load_timestral(model_id: str = 'mistralai/Timestral-5M', revision: str | None = None, device: str = 'cpu') -> FoundationModel
```

Timestral (Mistral AI; 5, 28, 123 and 209 M parameters), from its
inference package (`pip install git+https://github.com/mistralai/timestral.git`,
Apache-2.0). The weights have their own licence (Modified MIT: read it
on the model's page before using them in a company).

Embedding: the mean of the states of the context patches, one per 32
values; a series is left-padded to a multiple of 32 and the padding is
given to the model as missing. Forecasting: quantiles 0.01 to 0.99
(levels in between are interpolated), any horizon; the package
forecasts beyond 1,024 steps block by block. LoRA:
`LoRA(target_modules=("wQKV", "wO"))` for a learner. An
`OnlineForecaster` uses it frozen: the package has no training loss.

## `rolling_origin_evaluation`

```python
rolling_origin_evaluation(forecaster, series, start: int, step: int | None = None, covariates: dict | None = None, timestamps=None) -> dict
```

Forecasts `series` from successive origins and scores each forecast
against the values that followed.

At each origin (`start`, `start + step`, ...; `step` defaults to the
forecaster's `prediction_length`) the forecaster has been given exactly
the values before the origin, through `update`; it forecasts, and only
then are the next values given to it. So a forecast, and any learning
behind it, never uses a value at or after its origin.

`series` is `(steps,)`, or `(variates, steps)` for a forecaster with
several variables. `covariates`: name -> `(steps,)` for every covariate
of the forecaster; of those it declared as known ahead, the values of
the steps being forecast are given to `forecast`, of the others never.

Returns `origins`, per-origin `mae` (of the level closest to 0.5), and
over all origins: `mase` (absolute error divided by the mean absolute
one-step change of the values before each origin), `wql` (weighted
quantile loss: twice the pinball loss summed over the levels' mean,
divided by the sum of absolute actual values) and `protocol`. Missing
actual values (NaN) are not scored. With several variables each is
scored on its own and the scores are averaged.

`timestamps` (one per value, in time order; a forecaster with
`frequency`, one variable, no covariates): `series` holds observations
made at those times. Origins, `start` and `step` then count steps of
the forecaster's grid, which begins at the first timestamp; at an origin
the forecaster has been given the observations made before that step
begins, and its forecast is scored against the mean of the observations
of each later step. Steps without observations are not scored, and an
origin at which the forecaster has no observation in its context (after
a silence longer than the context) is skipped and counted in
`skipped_origins`.

# Using your own pretrained model

How to plug a PyTorch model that FugaxML has no loader for (TimesFM, MOMENT,
PatchTST, one you trained yourself) into the foundation learners.

You write one function. In exchange the model gets everything the built-in
Chronos models have: embeddings, any FugaxML classifier or regressor on top,
online adaptation with a trainable head and LoRA, replay, and the drift-aware
policies.

Every code block on this page was run as written (GPU, `transformers` 5.27,
torch 2.11); the measured results are at the end.

## What you need

- `pip install "fugaxml[foundation]"` (brings PyTorch).
- A PyTorch module with pretrained weights.
- To know what input it expects. That is the only model-specific part.

## The idea

A foundation learner needs one thing from a model: a way to turn a batch of
series into vectors. You provide it as a function called `encode`:

```
encode(x)   x: float32 tensor (rows, length), already on the model's device
            returns (rows, embedding_dim)              one vector per series
                 or (rows, positions, embedding_dim)   one per patch or token;
                                                       FugaxML averages them
```

`FoundationModel.from_torch(module, encode, embedding_dim)` wraps it, and the
result is used exactly like a model from `from_pretrained`.

## Step by step

The example uses PatchTST from IBM Granite because it is a 2 MB download and
needs no extra package. The stream is 600 windows of 64 values; the class is
whether the window oscillates or trends.

```python
import numpy as np
import torch
from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
t = np.arange(64)
y = rng.integers(0, 2, 600)
level = rng.uniform(5, 50, (600, 1))
wave = level + level * 0.5 * np.sin(t / 3 + rng.uniform(0, 6, (600, 1)))
trend = level + level * 0.02 * t * rng.choice([-1, 1], (600, 1))
X = np.where(y[:, None] == 1, wave, trend) + rng.normal(0, 0.05, (600, 64))
stream = NumpyStream(X, y)
schema = stream.get_schema()
```

### 1. Load the model and put it on its device

Do this before wrapping: FugaxML reads the device from the module.

```python
from transformers import AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
net = AutoModel.from_pretrained("ibm-granite/granite-timeseries-patchtst").to(device)
```

### 2. Write `encode`

Most models do not take a bare `(rows, length)` tensor. This one wants
exactly 512 values, 7 channels, and a mask saying which values are real. The
helper below covers the most common need, a fixed input length:

```python
def left_pad(x, length):
    """The last `length` values, zero-padded on the left; the mask marks the real ones."""
    rows, n = x.shape
    out = torch.zeros(rows, length, dtype=x.dtype, device=x.device)
    mask = torch.zeros(rows, length, dtype=torch.bool, device=x.device)
    out[:, -n:], mask[:, -n:] = x[:, -length:], True
    return out, mask


def encode(x):
    values, mask = left_pad(x, 512)
    # The model treats its 7 channels independently: send the series in each and read one.
    out = net(past_values=values.unsqueeze(-1).repeat(1, 1, 7),
              past_observed_mask=mask.unsqueeze(-1).repeat(1, 1, 7))
    return out.last_hidden_state[:, 0]          # (rows, patches, 128)
```

Two rules for `encode`:

- Do not wrap it in `torch.no_grad()` and do not `detach()` its output.
  FugaxML turns gradients off itself when it only needs embeddings. If
  `encode` blocks them, adaptation with LoRA silently learns nothing.
- Each row must be encoded independently of the others in the batch.

### 3. Wrap it

```python
from fugaxml.foundation import FoundationModel

model = FoundationModel.from_torch(net, encode, embedding_dim=128, name="patchtst")
```

`embedding_dim` is the size of the last dimension that `encode` returns
(often `net.config.d_model` or `hidden_size`).

### 4. Check it

Three lines that catch nearly every mistake:

```python
print(model)                                   # FoundationModel('patchtst', backend='torch', device='cuda:0')
print(model.embed(X[0]).shape)                 # (128,)
batch, single = model.embed(X[:8]), np.stack([model.embed(row) for row in X[:8]])
print(np.abs(batch - single).max())            # about 1e-5: a row does not depend on its batch
```

If the last number is large, `encode` mixes the rows of a batch (for example
with batch normalisation in training mode, or a mask that is not applied).

### 5. Use it

Frozen, with any FugaxML model on top. Only the model on top learns:

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import OnlineTransferLearner

learner = OnlineTransferLearner(schema, model, AdaptiveRandomForestClassifier)
print(prequential_evaluation(stream, learner).cumulative.accuracy())
```

Adapted online, with a trainable head and LoRA adapters inside the model.
LoRA must be told the names of the linear layers to adapt (next section):

```python
from fugaxml.drift.detectors import ADWIN
from fugaxml.foundation import DriftAwareFoundationLearner, LoRA, OnlineAdapterLearner

adapter = LoRA(rank=8, alpha=16, target_modules=("q_proj", "v_proj"))
learner = OnlineAdapterLearner(schema, model, adapter=adapter)
stream.restart()
for instance in stream:
    prediction = learner.predict(instance)     # never learns
    learner.train(instance)                    # one optimisation step every 32 instances
learner.flush()
print(learner.telemetry["trainable_parameters"], learner.telemetry["updates"])
```

One learner per loaded model: adapters are written into the module, so a
second learner needs a freshly loaded one. With a drift detector:

```python
net = AutoModel.from_pretrained("ibm-granite/granite-timeseries-patchtst").to(device)   # a fresh copy
model = FoundationModel.from_torch(net, encode, embedding_dim=128, name="patchtst")
learner = DriftAwareFoundationLearner(schema, model, ADWIN(), "continuous", adapter=adapter)
```

To train the head only, leave `adapter` out. That needs no layer names and
works with any model.

## Finding the layer names for LoRA

LoRA wraps linear layers by name. The default, `("q", "v")`, is what T5 calls
the query and value projections of its attention; other models use other
names. List them on a freshly loaded module, before any learner has put
adapters in it:

```python
fresh = AutoModel.from_pretrained("ibm-granite/granite-timeseries-patchtst")
names = sorted({name.split(".")[-1] for name, layer in fresh.named_modules() if isinstance(layer, torch.nn.Linear)})
print(names)    # ['0', '3', 'input_embedding', 'k_proj', 'out_proj', 'q_proj', 'v_proj']
```

Pick the query and value projections of the attention (`q_proj` and `v_proj`
here). To restrict LoRA to a part of the model, pass that part as
`from_torch(..., encoder=net.some_part)`.

## Ready loaders: TimesFM, MOMENT and a text encoder

Three models have a loader, so you do not have to write `encode` for them:

```python
from fugaxml.foundation import load_moment, load_timesfm

timesfm = load_timesfm(device="cuda")     # google/timesfm-2.5-200m-transformers, needs transformers
moment = load_moment(device="cuda")       # AutonLab/MOMENT-1-small, needs: pip install --no-deps momentfm

print(timesfm.capabilities)               # ['embedding', 'forecasting', 'adaptation', 'forecast_adaptation']
print(moment.capabilities)                # ['embedding', 'adaptation']
quantiles = timesfm.forecast_quantiles(series, prediction_length=24)   # (3, 24)
```

| Loader | Model and pinned revision | Embedding | Forecasting | LoRA layer names | Input |
|---|---|---|---|---|---|
| `load_timesfm(model_id, revision, device)` | `google/timesfm-2.5-200m-transformers` at `5a9806b9` (Apache-2.0) | 1,280 | up to 128 steps, quantiles 0.1 to 0.9 (others in that range are interpolated) | `("q_proj", "v_proj")` | left-padded to a multiple of 32; no NaN |
| `load_moment(model_id, revision, device)` | `AutonLab/MOMENT-1-small` at `411e2882` (MIT) | 512 | none: its forecasting head is not pretrained | default `("q", "v")` | the last 512 values, left-padded, with a mask |
| `load_timestral(model_id, revision, device)` | `mistralai/Timestral-5M` at `bdd20cfc`, `-28M` at `49b26409`, `-209M` at `9874d252` (weights under Mistral's Modified MIT licence, which restricts large companies) | 192 for the 5 M model | any horizon, quantiles 0.01 to 0.99; frozen only (the package has no training loss) | `("wQKV", "wO")` | left-padded to a multiple of 32, the padding given as missing; needs `pip install git+https://github.com/mistralai/timestral.git` |
| `load_text_encoder(model_id, revision, device, chunks, pooling)` | `sentence-transformers/all-MiniLM-L6-v2` at `1110a243` (Apache-2.0), and [three more](#text) | 384 | none | `("query", "value")` | token ids from `model.tokenize(texts)`, padded |

Moirai has no loader on purpose: its weights are published under
CC BY-NC 4.0, which does not allow commercial use. Timestral's weights can
be used commercially with the restrictions of their licence; how it did
next to the Chronos models is in its
[report](reports/2026-12-21-foundation-timestral.md): ahead as a
forecaster on irregular sensor data, behind as an encoder for
classification.

What a loader adds to a plain `from_torch`:

- **Identification and revision.** `model.info` has the model id, the commit
  that was loaded and its licence. Without `revision=` the pinned commit is
  used; another commit loads but has no licence recorded, as a sign that it
  was not the tested one.
- **Reconstruction.** The model remembers how it was loaded, so it can be
  pickled (as its id and revision, not its weights) and
  `OnlineAdapterLearner.from_checkpoint(path)` rebuilds it without a
  `model=` argument.
- **Explicit capabilities.** `model.capabilities` lists what works:
  `"embedding"`; `"forecasting"` (`forecast_quantiles`, a frozen
  `OnlineForecaster`); `"adaptation"` (the encoder can be trained by
  `OnlineAdapterLearner`); and, for Chronos-Bolt, Chronos-2, Chronos-3 and
  TimesFM, `"forecast_adaptation"` (`OnlineForecaster` can train the
  forecasts).
- **Architecture particulars in one place.** Padding, masks and which output
  is the embedding live in `fugaxml/foundation/loaders.py`.

Verified on an RTX 4060 with torch 2.11, transformers 5.27 and momentfm
0.1.4: embeddings, TimesFM forecasts better than repeating the last value,
LoRA steps, pickling and checkpoint resumption for both, and online
adaptation of TimesFM's forecasts with a checkpoint
(`test_loaders_of_timesfm_and_moment`); for the text encoder, that texts on
the same subject are closer, that padding does not change an embedding,
LoRA steps, pickling and a checkpoint (`test_loader_of_a_text_encoder`,
`test_other_text_encoders`, `test_long_texts_in_pieces`). All run with
`FUGAXML_NETWORK_TESTS=1`. The text tests were also run on CPU; the TimesFM
and MOMENT test was not.

### Text

A text becomes an instance as its token ids, padded to a fixed length, so
streams, learners, evaluation and checkpoints work as with any other
numbers:

<!-- skip -->
```python
from fugaxml.foundation import LoRA, OnlineAdapterLearner, load_text_encoder
from fugaxml.stream import NumpyStream

encoder = load_text_encoder(device="cuda")
X = encoder.tokenize(texts, max_length=128)            # (len(texts), 128) token ids; longer texts are cut (see below)
stream = NumpyStream(X, labels)
learner = OnlineAdapterLearner(stream.get_schema(), encoder, adapter=LoRA(rank=8, alpha=16, target_modules=("query", "value")))
```

`encoder.embed(X)` gives the embeddings for a classical learner
(`OnlineTransferLearner`, or any classifier on the array).

Four encoders were tested; each is pinned to a commit and used as its
authors say (how a text becomes one vector, and a prefix where one is
asked for):

| `model_id` | Languages | Licence | Vector of a text |
|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` (default) | English | Apache-2.0 | mean of the token states |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 50 | Apache-2.0 | mean of the token states |
| `BAAI/bge-small-en-v1.5` | English | MIT | state of the first token |
| `intfloat/e5-small-v2` | English | MIT | mean of the token states; texts prefixed with "query: " |

All give 384 numbers per text and take `LoRA(target_modules=("query", "value"))`.
Another BERT-like model of `transformers` loads too (`pooling="mean"` or
`"cls"`), without a recorded licence, as a sign that it was not tested.

**Long texts.** `tokenize` cuts a text at `max_length` tokens. With
`load_text_encoder(chunks=n)` it cuts the text into up to `n` pieces of
`max_length` tokens instead; a row holds the pieces one after another, each
piece goes through the encoder, and the embedding is their mean weighted by
their number of tokens. A text that fits in one piece gets the embedding it
had. Time and memory grow with the pieces a text really has.

**Several labels per text.** Give the learner a multi-label stream of token
ids; nothing else changes ([multi-label guide](multi-label.md)).

The three, run as written (CPU, 40 seconds):

```python
import numpy as np

from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import LoRA, OnlineAdapterLearner, load_text_encoder
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream

# 1. Another encoder: a multilingual one. A sentence and its translation are close.
encoder = load_text_encoder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
E = encoder.embed(encoder.tokenize(["the central bank raised rates", "el banco central subió los tipos", "my cat sleeps all day"], max_length=32))
E /= np.linalg.norm(E, axis=1, keepdims=True)
print(f"{encoder.info['license']}, translation {E[0] @ E[1]:.2f}, other subject {E[0] @ E[2]:.2f}")

# 2. Long texts. Each begins with the same filler; what it is about comes after the first 16 tokens.
filler = "thank you all for coming today and welcome to this meeting, before we start here is the news: "
subjects = {"sport": "the team won the match with a late goal", "money": "the bank raised its interest rate again",
            "weather": "heavy rain and strong wind are expected tonight"}
names = list(subjects)
picks = np.random.default_rng(0).integers(0, 3, 120)
texts = [filler + subjects[names[k]] for k in picks]
for chunks in (1, 3):
    encoder = load_text_encoder(chunks=chunks)                       # up to `chunks` pieces of max_length tokens
    X = encoder.tokenize(texts, max_length=16)
    learner = OnlineAdapterLearner(NumpyStream(X, picks).get_schema(), encoder, update_every=8)
    accuracy = prequential_evaluation(NumpyStream(X, picks), learner).cumulative.accuracy()
    print(f"{chunks} piece(s) of 16 tokens: rows of {X.shape[1]} ids, accuracy {accuracy:.1f}")

# 3. Several labels per text: a 0/1 vector per text, the same learner.
both = [(a, b) for a in range(3) for b in range(3)]
pairs = [both[k] for k in np.random.default_rng(1).integers(0, 9, 160)]
texts = [subjects[names[a]] + ". " + subjects[names[b]] for a, b in pairs]
Y = np.zeros((len(pairs), 3), dtype=int)
for row, (a, b) in enumerate(pairs):
    Y[row, [a, b]] = 1
encoder = load_text_encoder()
X = encoder.tokenize(texts, max_length=32)
stream = MultiLabelNumpyStream(X, Y, label_names=names)
learner = OnlineAdapterLearner(stream.get_schema(), encoder, adapter=LoRA(rank=4, target_modules=("query", "value")), update_every=8)
result = prequential_evaluation(stream, learner)
print(f"multi-label: macro-F1 {result.cumulative.macro_f1():.1f}, exact match {result.cumulative.exact_match():.1f}")
```

```text
Apache-2.0, translation 0.87, other subject 0.01
1 piece(s) of 16 tokens: rows of 16 ids, accuracy 37.5
3 piece(s) of 16 tokens: rows of 48 ids, accuracy 89.2
multi-label: macro-F1 97.1, exact match 93.8
```

Measured (three seeds, RTX 4060; [report](reports/2026-12-11-foundation-text.md)):

- 5,000 posts of 20 Newsgroups as a stream, 20 classes, default encoder:
  Naive Bayes on the frozen embeddings 57.5 %, a linear head 63.7 %, LoRA
  rank 8 64.3 %, against 14.8 % for Naive Bayes on hashed word counts. With
  the labels renamed at the middle the drift-aware learner was the best,
  55.9 %.
- The other encoders on that stream: bge-small 66.1 % frozen with Naive
  Bayes and 65.7 % with LoRA; e5-small 64.6 % and 61.3 %; the multilingual
  one 59.5 % and 59.4 %. Training a head online helped only the default
  encoder.
- Long texts (half of those posts exceed 128 tokens): `chunks=4` raised
  LoRA from 64.3 to 65.9 %, the same as one pass of 512 tokens in half the
  time. It lowered Naive Bayes on frozen embeddings from 57.5 to 54.9 %.
- Several labels (10,000 comments of GoEmotions, 28 emotions): LoRA gave
  the best micro-F1 with every encoder (39 to 42) and the best macro-F1
  with three of four (24 to 27); Naive Bayes on frozen embeddings came
  close on macro-F1 (21 to 28) with many more wrong labels.

## A model that forecasts

A custom model can also forecast. Give `from_torch` a `forecast` function:

```
forecast(context, prediction_length, quantile_levels)
    context: float32 tensor (length,), on the model's device; never has NaN
    quantile_levels: list of numbers between 0 and 1
    returns (len(quantile_levels), prediction_length), a tensor or an array
```

It is called without gradients, with one series. A minimal example, a model
whose forecast repeats the last value:

```python
import numpy as np
import torch

from fugaxml.foundation import FoundationModel, OnlineForecaster, rolling_origin_evaluation


class LastValue(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(1, 8)

    def forward(self, x):                                  # (rows, length) -> (rows, length, 8)
        return self.proj(x.unsqueeze(-1))

    def forecast(self, context, prediction_length, quantile_levels):
        spread = context.diff().abs().mean()
        return torch.stack([context[-1] + (q - 0.5) * spread for q in quantile_levels]).unsqueeze(1).repeat(1, prediction_length)


net = LastValue()
model = FoundationModel.from_torch(net, net, embedding_dim=8, name="last-value", forecast=net.forecast)
print(model.capabilities)

series = 10 + np.sin(np.arange(300) / 5)
print(model.forecast_quantiles(series[:100], 4).round(2))
result = rolling_origin_evaluation(OnlineForecaster(model, prediction_length=4), series, start=100)
print(f"MASE {result['mase']:.2f} over {len(result['origins'])} origins")
```

With `forecast`, the model lists `"forecasting"`, and `forecast_quantiles`,
`rolling_origin_evaluation` and a frozen `OnlineForecaster` work with it. A
result of the wrong shape raises `ValueError`. Missing values never reach
your function: `missing="ffill"` imputes before the call and `"mask"` is
refused for custom models.

To let `OnlineForecaster` adapt the model's forecasts with LoRA, give
`from_torch` the model's training loss too:

```
forecast_loss(contexts, targets)
    contexts: list of float32 tensors (length,), of different lengths
    targets: float32 tensor (len(contexts), prediction_length), what followed each
    returns a scalar tensor, with gradients
```

```python
from fugaxml.foundation import LoRA


class Drift(torch.nn.Module):
    """Forecasts the last value plus a learned step for each horizon."""

    def __init__(self):
        super().__init__()
        self.proj, self.step = torch.nn.Linear(1, 8), torch.nn.Linear(1, 4, bias=False)

    def forward(self, x):
        return self.proj(x.unsqueeze(-1))

    def path(self, context):
        return context[-1] + self.step(torch.ones(1, device=context.device))

    def forecast(self, context, prediction_length, quantile_levels):
        return self.path(context)[:prediction_length].unsqueeze(0).repeat(len(quantile_levels), 1)

    def loss(self, contexts, targets):
        return ((torch.stack([self.path(c) for c in contexts]) - targets) ** 2).mean()


net = Drift()
with torch.no_grad():
    net.step.weight.zero_()                                # starts as "repeat the last value"
model = FoundationModel.from_torch(net, net, embedding_dim=8, forecast=net.forecast, forecast_loss=net.loss)
print(model.capabilities)

ramp = 0.5 * np.arange(400)                                # rises by 0.5 each step
forecaster = OnlineForecaster(model, prediction_length=4, context_length=16, adapter=LoRA(rank=1, target_modules=("step",)),
                              learning_rate=0.05, update_every=1, min_context=4)
for value in ramp[:300]:
    forecaster.update(value)
print(forecaster.forecast()[1].round(1), ramp[300:304])
```

```text
['embedding', 'forecasting', 'adaptation', 'forecast_adaptation']
[150.  150.5 151.  151.5] [150.  150.5 151.  151.5]
```

The model then lists `"forecast_adaptation"`. Pairs that contain a missing
value are not given to your loss, and the forecaster handles one variable.
`load_timesfm` passes TimesFM's own loss this way.

## Recipes

The same two models written by hand, as examples of what a loader does, and
a network of your own. They use `left_pad` from step 2.

### TimesFM 2.5 (Google, 199 M parameters, Apache-2.0)

Comes with `transformers`. It reads patches of 32 values, so the length must
be a multiple of 32.

```python
def timesfm(device):
    from transformers import AutoModel

    net = AutoModel.from_pretrained("google/timesfm-2.5-200m-transformers").to(device)

    def encode(x):
        values, mask = left_pad(x, -(-x.shape[1] // 32) * 32)       # round the length up to a multiple of 32
        return net(past_values=values, past_values_padding=(~mask).long()).last_hidden_state

    return FoundationModel.from_torch(net, encode, embedding_dim=1280, name="timesfm-2.5")

# LoRA(target_modules=("q_proj", "v_proj"))
```

### MOMENT (Auton Lab, small: 35 M parameters, MIT)

Needs its own package. It pins old versions of its dependencies, so install
it without them: `pip install --no-deps momentfm`. It reads exactly 512
values with a mask and already returns one vector per series.

```python
def moment(device):
    from momentfm import MOMENTPipeline

    net = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", model_kwargs={"task_name": "embedding"})
    net.init()
    net.to(device)

    def encode(x):
        values, mask = left_pad(x, 512)
        return net(x_enc=values.unsqueeze(1), input_mask=mask.long()).embeddings   # (rows, 512)

    return FoundationModel.from_torch(net, encode, embedding_dim=512, name="moment-small")

# LoRA(target_modules=("q", "v")): MOMENT is built on T5, so the default names work
```

### A network of your own

```python
class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, 32, kernel_size=5, padding=2)
        self.proj = torch.nn.Linear(32, 32)

    def forward(self, x):                                            # (rows, length) -> (rows, positions, 32)
        return self.proj(torch.relu(self.conv(x.unsqueeze(1))).transpose(1, 2))

own = Encoder()                                                      # load your weights here
own_model = FoundationModel.from_torch(own, encode=own, embedding_dim=32, name="my-encoder")

# LoRA(target_modules=("proj",))
```

## Common problems

| What you see | Cause | What to do |
|---|---|---|
| `ValueError: encode returned shape (8, 43, 128) ... expected (rows, 64) or (rows, positions, 64)` | `embedding_dim` is not the last dimension of what `encode` returns | Pass the right `embedding_dim`, or fix the output of `encode` |
| `ValueError: no linear layer named ('q', 'v') in the encoder` | The model does not use T5's layer names | List the names (section above) and pass `LoRA(target_modules=...)` |
| An error from the model about the sequence length or the number of channels | The model wants a fixed input | Pad with `left_pad` and pass the mask; repeat the series over the channels |
| LoRA runs but accuracy equals the head-only run | `encode` blocks gradients (`no_grad`, `detach`, or the model's own inference method) | Call the model's `forward` directly inside `encode` |
| `ValueError: this model already has an adapter` | Two learners on the same loaded module | Load the module again for the second learner |
| `RuntimeError: expected mat1 and mat2 to have the same dtype` | The model is in half precision | Load it in float32 (`dtype=torch.float32`) |
| `Expected all tensors to be on the same device` | The module was moved after wrapping, or `encode` creates tensors on the CPU | Move the module first; create tensors with `device=x.device` |
| `TypeError: a model built with from_torch cannot be pickled` | There is no id to load the model again from | Rebuild the model in code and use `save_adapter` / `load_adapter` for the trained weights |
| `ValueError: series is empty or has NaN or infinite values` | Missing values in the input | Impute them before the learner |
| Accuracy near chance from the first instances, loss growing | The adapter learning rate is too high for this model | Lower `learning_rate` (default 1e-4); the head rate adapts by itself |

To know whether the adapters are learning, check after some training that
their second matrix has left zero:

```python
trained = sum(bool(m.lora_b.abs().sum() > 0) for m in learner._lora)
print(trained, "of", len(learner._lora), "adapters have been trained")
```

## What we measured

The three models above through every learner, with no setting tuned for any
of them. Four synthetic streams of 3,000 windows of 64 values (three
waveforms; the labels or the shapes drift), seed 1, one run, RTX 4060.
`reports/foundation/bench_external.py`, raw output in
`reports/foundation/results_external.json`. Accuracy is prequential, in
percent; chance is 33.

| | PatchTST (Granite) | TimesFM 2.5 | MOMENT small |
|---|---|---|---|
| Parameters | 0.6 M | 198.5 M | 35.3 M |
| Embedding size | 128 | 1,280 | 512 |
| Frozen + Adaptive Random Forest, four streams | 55.0 to 58.2 | 81.5 to 84.4 | 88.1 to 90.0 |
| Head only, abrupt drift | 47.4 | 67.5 | 68.1 |
| Head only with drift detector | 49.8 | 73.5 | 77.4 |
| LoRA with drift detector | 52.7 | 88.1 | 78.2 |
| The same, last 500 instances | 52.2 | 98.4 | 98.8 |
| Adapters trained | 6 of 6 | 40 of 40 | 16 of 16 |
| Trainable parameters with LoRA | 12,675 | 823,043 | 116,227 |
| Embedding, one window | 2.3 ms | 21.3 ms | 7.5 ms |
| Embedding, batched, per window | 0.20 ms | 0.41 ms | 0.53 ms |
| Training step, per instance | 1.21 ms | 2.38 ms | 2.68 ms |

What this shows and what it does not:

- The structure is general: three models from three sources, each with a
  different input format, ran through embeddings, transfer learning, head
  and LoRA adaptation and drift handling without any change to FugaxML.
  Gradients reached every adapter.
- It is not a ranking of the models. Windows of 64 values are short for all
  of them (2 patches for TimesFM), nothing was tuned, and it is one seed.
- This PatchTST checkpoint is a small forecaster trained on one dataset, not
  a general-purpose model, and its embeddings separate these classes poorly.
  It is here because it is the cheapest way to try the mechanism.
- The built-in Chronos models reach 92 to 99 % on the same streams (see
  [foundation.md](foundation.md)).

## Limits

- Time series of one variable. `encode` receives `(rows, length)`.
- A wrapped model forecasts only if you give it a `forecast` function, and
  cannot be pickled; the models of the ready loaders can.
- Several variables, covariates and masks of missing values are for the
  Chronos families only.
- PyTorch only; the Rust backend runs Chronos-T5 and nothing else.
- Tested on GPU with the three models above, and on CPU with a small network
  of our own in the test suite. Moirai was not tried: its weights are
  licensed for non-commercial use.

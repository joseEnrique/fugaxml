"""Continual adaptation of a pretrained encoder (PyTorch backend).

`OnlineAdapterLearner` trains a linear head and, optionally, LoRA adapters
inside the encoder, from a stream. The pretrained weights never change.

When the weights change is explicit:

- `predict` uses the weights as they are; it never learns.
- `train` only stores the instance. Every `update_every` instances one
  optimisation step runs on those instances plus a sample of the replay
  buffer; then they move into the replay buffer.
- `flush()` runs that step now on whatever is waiting.

Memory is bounded by `update_every` waiting instances plus the replay
capacity. Use one learner per model and one thread per learner.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from . import FoundationModel, _by_length, _check_statistics, _lengths, _on_grid, _statistics
from .adapters import LoRA, inject
from .replay import ClassBalancedReplay, ReservoirReplay
from .._checkpoint import writing

__all__ = ["OnlineAdapterLearner", "DriftAwareFoundationLearner"]

CHECKPOINT_FORMAT = 1  # of save_checkpoint; raised when an older reader could not resume from the file


class _Stored(np.ndarray):
    """A replayed series that carries the outputs the model gave when it was stored."""

    outputs = None

    def __reduce__(self):  # ndarray's pickling drops attributes
        function, arguments, state = super().__reduce__()
        return function, arguments, state + (self.outputs,)

    def __setstate__(self, state):
        self.outputs = state[-1]
        super().__setstate__(state[:-1])


def _checkpoint_model(state: dict, model, device):
    """The base model a checkpoint was made with: `model` if given, else loaded again; checked against what was saved."""
    saved = state["model"]
    if model is None and state.get("model_rebuild"):  # a model of fugaxml.foundation.loaders
        loader, kwargs = state["model_rebuild"]
        model = loader(**{**kwargs, "device": device or kwargs["device"]})
    if model is None:
        if state["model_load_args"] is None:
            raise ValueError(f"the base model {saved['id']!r} was made with from_torch: build it again and pass it as model=")
        model_id, revision, _, cache_dir, backend, old_device = state["model_load_args"]
        model = FoundationModel.from_pretrained(model_id, saved["revision"] or revision, cache_dir=cache_dir,
                                                backend=state.get("backend", "torch"), device=device or old_device)
    mismatch = [k for k in saved if model.info[k] != saved[k]]
    if mismatch:
        raise ValueError("the checkpoint was made with another base model: " + ", ".join(f"{k} {saved[k]!r} != {model.info[k]!r}" for k in mismatch))
    return model


class OnlineAdapterLearner:
    """A pretrained encoder with a trainable head and optional LoRA adapters.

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
    """

    def __init__(
        self,
        schema,
        model: FoundationModel,
        adapter: LoRA | None = None,
        learning_rate: float = 1e-4,
        head_learning_rate: float | None = None,
        update_every: int = 32,
        replay=None,
        replay_buffer_size: int = 1024,
        replay_ratio: float = 1.0,
        gradient_clip: float | None = 1.0,
        accumulate: int = 1,
        ewc: float = 0.0,
        distill: float = 0.0,
        seed: int = 1,
        missing: str = "error",
        variates=1,
        joint: bool = False,
        statistics: int = 0,
    ):
        model._check_variates(variates, joint)
        self._lengths = _lengths(variates, schema.get_num_attributes())
        _check_statistics(statistics, self._lengths, missing)
        self.statistics = statistics
        self.variates, self.joint = variates, joint
        if model.info["backend"] != "torch":
            raise ValueError("training needs the PyTorch backend: FoundationModel.from_pretrained(..., backend='torch')")
        if missing not in ("error", "mask") or (missing == "mask" and not model._masks()):
            raise ValueError('missing must be "error" or "mask" (the Chronos models; a from_torch model must handle NaN in its encode)')
        self.missing = missing
        if update_every < 1 or accumulate < 1 or replay_ratio < 0:
            raise ValueError("update_every and accumulate must be at least 1 and replay_ratio at least 0")
        if ewc < 0 or distill < 0:
            raise ValueError("ewc and distill must be at least 0")
        if distill and replay is None and not replay_buffer_size:
            raise ValueError("distill needs a replay buffer")
        import torch

        self._init = dict(
            adapter=adapter, learning_rate=learning_rate, head_learning_rate=head_learning_rate, update_every=update_every,
            replay=replay, replay_buffer_size=replay_buffer_size, replay_ratio=replay_ratio, gradient_clip=gradient_clip,
            accumulate=accumulate, ewc=ewc, distill=distill, seed=seed, missing=missing, variates=variates, joint=joint, statistics=statistics)
        self._torch = torch
        self.schema, self.model, self.adapter = schema, model, adapter
        self.update_every, self.replay_ratio = update_every, replay_ratio
        self.gradient_clip, self.accumulate = gradient_clip, accumulate
        self.ewc, self.distill = ewc, distill
        self._ewc_fisher, self._ewc_anchor = None, None
        self.replay = replay if replay is not None else (ReservoirReplay(replay_buffer_size, seed) if replay_buffer_size else None)
        self._regression = schema.is_regression()
        # Several labels per instance: one output and one threshold per label (stream.MultiLabelSchema).
        self._multilabel = getattr(schema, "is_multilabel", lambda: False)()
        if self._multilabel:
            if isinstance(self.replay, ClassBalancedReplay):
                raise ValueError("ClassBalancedReplay keeps instances per class; a multi-label target has no single class")
            self.thresholds = np.full(schema.get_num_labels(), 0.5)  # per label; assign to change them
        self._native = model.native
        self._encoder, self._device = self._native.encoder, self._native.device

        self._native.module.eval()  # the base model's own dropout stays off
        for p in self._native.module.parameters():
            p.requires_grad_(False)
        generator = torch.Generator().manual_seed(seed)
        self._lora = inject(self._encoder, adapter, generator) if adapter else []
        outputs = 1 if self._regression else schema.get_num_labels() if self._multilabel else schema.get_num_classes()
        self._head = torch.nn.Linear(model.embedding_dim * len(self._lengths), outputs, device=self._device)
        self._reset_head()
        lora = [p for m in self._lora for p in (m.lora_a, m.lora_b)]
        self._auto_head_rate = head_learning_rate is None
        groups = [{"params": list(self._head.parameters()), "lr": head_learning_rate or 0.0}]
        if lora:
            groups.append({"params": lora, "lr": learning_rate})
        self._side = None
        if statistics:  # a small network on the statistics, whose outputs are added to the head's
            n = 4 * statistics * len(self._lengths)
            torch.manual_seed(seed)  # its layers start from the global generator
            self._side = torch.nn.Sequential(torch.nn.Linear(n, 32), torch.nn.ReLU(), torch.nn.Linear(32, outputs)).to(self._device)
            torch.nn.init.zeros_(self._side[2].weight)
            groups.append({"params": list(self._side.parameters()), "lr": 0.01})
            self._scale = torch.zeros(3, n, dtype=torch.float64)  # count, sum and sum of squares of the statistics seen in training
        self._trainable = [p for g in groups for p in g["params"]]
        self._optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
        self._base_lrs = [g["lr"] for g in groups]
        self._pending, self._steps_since_move = [], 0
        self._y_n, self._y_mean, self._y_m2 = 0, 0.0, 0.0  # running scale of a regression target
        self.telemetry = {
            "updates": 0, "weight_moves": 0, "last_loss": None, "last_gradient_norm": None,
            "last_update_norm": None, "update_seconds": 0.0,
            "trainable_parameters": sum(p.numel() for p in self._trainable),
            "head_learning_rate": head_learning_rate, "consolidations": 0,
        }

    # -- model ---------------------------------------------------------------
    def _reset_head(self) -> None:
        with self._torch.no_grad():
            self._head.weight.zero_()
            self._head.bias.zero_()
            if getattr(self, "_side", None) is not None:  # its last layer is part of the head
                self._side[2].weight.zero_()
                self._side[2].bias.zero_()

    def _outputs(self, X: np.ndarray):
        """Head outputs for the rows of `X`; gradients follow the caller's mode."""
        torch, lengths = self._torch, self._lengths
        n, even = len(lengths), len(set(lengths)) == 1
        groups = torch.arange(len(X)).repeat_interleave(n) if self.joint else None

        def encode(rows, groups=None, masked=self.missing == "mask"):
            if masked:
                if rows.shape[1] == 0 or np.isinf(rows).any() or np.isnan(rows).all(axis=1).any():
                    raise ValueError("series is empty, has infinite values or has no observed value")
                return self._native.pooled(torch.tensor(rows, dtype=torch.float32), groups)
            if rows.shape[1] == 0 or not np.isfinite(rows).all():
                raise ValueError('series is empty or has NaN or infinite values; impute them first, or pass missing="mask"')
            return self._native.states(torch.tensor(rows, dtype=torch.float32), groups).mean(dim=1)

        if even:
            pooled = encode(X.reshape(len(X) * n, -1), groups)  # one row per variable
        elif not self.joint:  # each variable as a series of its own length
            parts = [None] * n
            for length, variables, columns in _by_length(lengths):
                together = encode(X[:, columns].reshape(-1, length)).reshape(len(X), len(variables), -1)
                for position, k in enumerate(variables):
                    parts[k] = together[:, position]
            pooled = torch.stack(parts, dim=1)
        else:  # the values of the shorter ones repeated up to the rate of the longest
            pooled = encode(_on_grid(X, lengths), groups)
        pooled = pooled.reshape(len(X), -1)  # the variables' embeddings side by side
        if self._auto_head_rate and torch.is_grad_enabled():  # the first step
            self._auto_head_rate = False
            rate = 1.5 / (1.0 + float(pooled.detach().abs().sum(dim=1).mean()))
            self._base_lrs[0] = self._optimizer.param_groups[0]["lr"] = rate
            self.telemetry["head_learning_rate"] = rate
        self._pooled = pooled.detach()
        if self._side is None:
            return self._head(pooled)
        count, total, squares = self._scale
        mean = total / count.clamp(min=1)
        deviation = (squares / count.clamp(min=1) - mean ** 2).clamp(min=1e-12).sqrt()
        z = (torch.as_tensor(_statistics(X, lengths, self.statistics)) - mean) / deviation
        return self._head(pooled) + self._side(z.to(self._device, torch.float32))

    def _losses(self, batch):
        """Outputs and the loss of each `(x, y)` of `batch`."""
        torch = self._torch
        out = self._outputs(np.stack([x for x, _ in batch]))
        if self._regression:
            y = torch.tensor([(y - self._y_mean) / self._y_std() for _, y in batch], dtype=torch.float32, device=self._device)
            return out, (out[:, 0] - y) ** 2
        if self._multilabel:  # one binary problem per label; the loss of an instance is their mean
            y = torch.tensor(np.stack([y for _, y in batch]), dtype=torch.float32, device=self._device)
            return out, torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none").mean(dim=1)
        y = torch.tensor([y for _, y in batch], dtype=torch.long, device=self._device)
        return out, torch.nn.functional.cross_entropy(out, y, reduction="none")

    def _y_std(self) -> float:
        return (self._y_m2 / self._y_n) ** 0.5 if self._y_n > 1 and self._y_m2 > 0 else 1.0

    def _probabilities(self, out):
        return self._torch.sigmoid(out) if self._multilabel else self._torch.softmax(out, dim=-1)

    def predict_proba(self, instance):
        """Class probabilities; for a multi-label schema, the probability of
        each label on its own (they do not add up to 1)."""
        if self._regression:
            raise ValueError("predict_proba is for classification")
        with self._torch.no_grad():
            return self._probabilities(self._outputs(instance.x[None, :])[0]).double().cpu().numpy()

    def predict(self, instance):
        """The class index; the value, for regression; for a multi-label
        schema, a 0/1 vector: label i is 1 when its probability reaches
        `thresholds[i]` (0.5 unless changed)."""
        if self._multilabel:
            return (self.predict_proba(instance) >= self.thresholds).astype(np.int64)
        if not self._regression:
            return int(np.argmax(self.predict_proba(instance)))
        with self._torch.no_grad():
            return float(self._outputs(instance.x[None, :])[0, 0]) * self._y_std() + self._y_mean

    def predict_proba_batch(self, X) -> np.ndarray:
        """Class probabilities for the rows of `X` (one series per row), 64 rows per pass."""
        if self._regression:
            raise ValueError("predict_proba is for classification")
        X = np.asarray(X, dtype=np.float64)
        with self._torch.no_grad():
            parts = [self._probabilities(self._outputs(X[i:i + 64])) for i in range(0, len(X), 64)]
        return self._torch.cat(parts).double().cpu().numpy()

    def predict_batch(self, X) -> np.ndarray:
        """Class indices, values for a regression schema or 0/1 rows for a
        multi-label one, for the rows of `X`."""
        if self._multilabel:
            return (self.predict_proba_batch(X) >= self.thresholds).astype(np.int64)
        if not self._regression:
            return self.predict_proba_batch(X).argmax(axis=1)
        X = np.asarray(X, dtype=np.float64)
        with self._torch.no_grad():
            parts = [self._outputs(X[i:i + 64])[:, 0] for i in range(0, len(X), 64)]
        return self._torch.cat(parts).double().cpu().numpy() * self._y_std() + self._y_mean

    # -- learning --------------------------------------------------------------
    def train(self, instance) -> None:
        """Stores the instance; every `update_every` instances runs one step."""
        y = self._target(instance)
        if self._regression:
            self._y_n += 1
            delta = y - self._y_mean
            self._y_mean += delta / self._y_n
            self._y_m2 += delta * (y - self._y_mean)
        self._pending.append((np.array(instance.x, dtype=np.float64), y))
        if self._side is not None:  # the running scale of the statistics
            z = self._torch.as_tensor(_statistics(self._pending[-1][0][None, :], self._lengths, self.statistics)[0])
            self._scale += self._torch.stack([self._torch.ones_like(z), z, z ** 2])
        if len(self._pending) >= self.update_every:
            self._step_on_pending()

    def _target(self, instance):
        if self._multilabel:
            return np.asarray(instance.y_labels, dtype=np.float32)
        return instance.y_value if self._regression else instance.y_index

    def flush(self) -> None:
        """Learns now from the instances that are waiting and applies any
        accumulated gradient."""
        if self._pending:
            self._step_on_pending()
        if self._steps_since_move:
            self._move_weights()

    def _step_on_pending(self) -> None:
        replayed = []
        if self.replay is not None and len(self.replay):
            replayed = self.replay.sample(round(self.replay_ratio * len(self._pending)))
        outputs = self._step(list(self._pending) + replayed, replayed=len(replayed))
        if self.replay is not None:
            for (x, y), out in zip(self._pending, outputs):
                if self.distill:
                    x = x.view(_Stored)
                    x.outputs = out
                self.replay.add(x, y)
        self._pending.clear()

    def _step(self, batch, replayed: int = 0) -> np.ndarray:
        """One optimisation step on `batch`, whose last `replayed` items come
        from the replay buffer. Returns the outputs for the other items."""
        torch = self._torch
        start = time.perf_counter()
        for m in self._lora:
            m.active = True
        try:
            with torch.enable_grad():
                out, each = self._losses(batch)
                loss = each.mean()
                stored = [i for i, (x, _) in enumerate(batch) if getattr(x, "outputs", None) is not None]
                if self.distill and stored:
                    then = torch.tensor(np.stack([batch[i][0].outputs for i in stored]), device=self._device)
                    loss = loss + self.distill * torch.nn.functional.mse_loss(out[stored], then)
                if self.ewc and self._ewc_fisher is not None:
                    drift = sum((f * (p - a) ** 2).sum() for p, f, a in zip(self._trainable, self._ewc_fisher, self._ewc_anchor))
                    loss = loss + 0.5 * self.ewc * drift
                (loss / self.accumulate).backward()
        finally:
            for m in self._lora:
                m.active = False
        if replayed and hasattr(self.replay, "update"):
            self.replay.update(each.detach()[-replayed:].tolist())
        self._steps_since_move += 1
        if self._steps_since_move >= self.accumulate:
            self._move_weights()
        self.telemetry["updates"] += 1
        self.telemetry["last_loss"] = float(loss.detach())
        self.telemetry["update_seconds"] += time.perf_counter() - start
        return out.detach()[: len(batch) - replayed].cpu().numpy()

    def consolidate(self, samples: int = 256) -> None:
        """Marks what has been learned so far as worth keeping, for `ewc`:
        the current weights become the anchor, and the importance of each is
        estimated from up to `samples` instances of the replay buffer (the
        squared gradient of the loss over batches of 8, an approximation of
        the diagonal of the Fisher information). A second call averages the
        new importances with the old ones. Does nothing without replayed
        instances."""
        torch = self._torch
        if self.replay is None or not len(self.replay):
            return
        items = self.replay.sample(samples)
        fisher = [torch.zeros_like(p) for p in self._trainable]
        chunks = [items[i:i + 8] for i in range(0, len(items), 8)]
        for chunk in chunks:
            with torch.enable_grad():
                loss = self._losses(chunk)[1].mean()
                # Not `backward`: gradients being accumulated for the next move stay untouched.
                grads = torch.autograd.grad(loss, self._trainable, allow_unused=True)
            for f, g in zip(fisher, grads):
                if g is not None:
                    f += g.detach() ** 2 / len(chunks)
        if self._ewc_fisher is not None:
            fisher = [(old + new) / 2 for old, new in zip(self._ewc_fisher, fisher)]
        self._ewc_fisher, self._ewc_anchor = fisher, [p.detach().clone() for p in self._trainable]
        self.telemetry["consolidations"] += 1

    def _move_weights(self) -> None:
        torch = self._torch
        limit = self.gradient_clip if self.gradient_clip is not None else float("inf")
        self.telemetry["last_gradient_norm"] = float(torch.nn.utils.clip_grad_norm_(self._trainable, limit))
        before = [p.detach().clone() for p in self._trainable]
        self._optimizer.step()
        self._optimizer.zero_grad()
        change = sum(float(((p.detach() - b) ** 2).sum()) for p, b in zip(self._trainable, before))
        self.telemetry["last_update_norm"] = change**0.5
        self.telemetry["weight_moves"] += 1
        self._steps_since_move = 0

    # -- checkpoints -----------------------------------------------------------
    def adapter_state(self) -> dict:
        """The trained weights only (head and LoRA), as CPU tensors."""
        state = {"head.weight": self._head.weight, "head.bias": self._head.bias}
        for i, m in enumerate(self._lora):
            state[f"lora.{i}.a"], state[f"lora.{i}.b"] = m.lora_a, m.lora_b
        if self._side is not None:
            state.update({f"statistics.{name}": p for name, p in self._side.state_dict().items()}, **{"statistics.scale": self._scale})
        state = {k: v.detach().cpu().clone() for k, v in state.items()}
        state["target"] = self._torch.tensor([self._y_n, self._y_mean, self._y_m2], dtype=self._torch.float64)
        return state

    def load_adapter_state(self, state: dict) -> None:
        """Copy into the model the weights of an `adapter_state()` dict. ValueError if its entries or their
        shapes are not those of this learner (another model, schema or adapter configuration)."""
        own = self.adapter_state()
        if state.keys() != own.keys() or any(state[k].shape != own[k].shape for k in own):
            raise ValueError("the checkpoint was made with another model, schema or adapter configuration")
        with self._torch.no_grad():
            self._head.weight.copy_(state["head.weight"])
            self._head.bias.copy_(state["head.bias"])
            for i, m in enumerate(self._lora):
                m.lora_a.copy_(state[f"lora.{i}.a"])
                m.lora_b.copy_(state[f"lora.{i}.b"])
            if self._side is not None:
                self._side.load_state_dict({name: state[f"statistics.{name}"] for name in self._side.state_dict()})
                self._scale = state["statistics.scale"].clone()
        n, mean, m2 = state["target"].tolist()
        self._y_n, self._y_mean, self._y_m2 = int(n), mean, m2

    def save_adapter(self, path) -> None:
        """Saves the head and the adapters (not the pretrained model, the
        optimiser or the replay buffer)."""
        with writing(path) as f:
            self._torch.save(self.adapter_state(), f)

    def load_adapter(self, path) -> None:
        """Load the weights saved with `save_adapter(path)` (see `load_adapter_state`)."""
        self.load_adapter_state(self._torch.load(path, weights_only=True))

    def _checkpoint(self) -> dict:
        torch = self._torch
        cpu = lambda t: None if t is None else t.detach().cpu().clone()  # noqa: E731
        info = self.model.info
        return {
            "format": CHECKPOINT_FORMAT, "learner": type(self).__name__,
            "model": {k: info[k] for k in ("id", "revision", "architecture", "embedding_dim")},
            # How to load the base model again; both None for a from_torch model, which only its owner can rebuild.
            "model_load_args": self.model._load_args, "model_rebuild": self.model._rebuild,
            "schema": self.schema, "init": self._init,
            "adapter": self.adapter_state(), "optimizer": self._optimizer.state_dict(),
            "base_lrs": list(self._base_lrs), "auto_head_rate": self._auto_head_rate,
            "gradients": [cpu(p.grad) for p in self._trainable], "steps_since_move": self._steps_since_move,
            "pending": list(self._pending), "replay": self.replay,
            "ewc": None if self._ewc_fisher is None else ([cpu(f) for f in self._ewc_fisher], [cpu(a) for a in self._ewc_anchor]),
            "telemetry": dict(self.telemetry), "thresholds": getattr(self, "thresholds", None),
            # LoRA dropout draws from PyTorch's global generators.
            "rng": (torch.get_rng_state(), torch.cuda.get_rng_state(self._device) if self._device.type == "cuda" else None),
        }

    def _restore(self, state: dict) -> None:
        torch = self._torch
        self.load_adapter_state(state["adapter"])
        self._optimizer.load_state_dict(state["optimizer"])
        self._base_lrs, self._auto_head_rate = list(state["base_lrs"]), state["auto_head_rate"]
        for p, g in zip(self._trainable, state["gradients"]):
            p.grad = None if g is None else g.to(self._device)
        self._steps_since_move, self._pending, self.replay = state["steps_since_move"], list(state["pending"]), state["replay"]
        if state["ewc"] is not None:
            self._ewc_fisher, self._ewc_anchor = ([t.to(self._device) for t in part] for part in state["ewc"])
        self.telemetry = dict(state["telemetry"])
        if state.get("thresholds") is not None:
            self.thresholds = state["thresholds"]
        cpu_rng, cuda_rng = state["rng"]
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None and self._device.type == "cuda":
            torch.cuda.set_rng_state(cuda_rng, self._device)

    def save_checkpoint(self, path) -> None:
        """Saves the whole learner, to resume with `from_checkpoint`: trained
        weights, optimiser, learning rates, replay buffer, instances waiting
        for a step, accumulated gradients, random generators, the scale of
        the target, the EWC anchor, the settings it was created with and (for
        a drift-aware learner) the detector, the policy's counters and the
        stored adapters. The pretrained model is saved as its id and
        revision, not its weights.

        The file holds pickled objects: load only checkpoints you trust."""
        with writing(path) as f:
            self._torch.save(self._checkpoint(), f)

    @classmethod
    def from_checkpoint(cls, path, model: FoundationModel | None = None, device: str | None = None):
        """The learner saved by `save_checkpoint`, ready to continue.

        The base model is loaded again from its id and revision, on `device`
        (default: where it was). For a model made with
        `FoundationModel.from_torch`, build it again exactly as before and
        pass it as `model`. In both cases the model must be freshly loaded:
        one that already carries adapters is refused."""
        import torch

        state = torch.load(path, weights_only=False, map_location="cpu")
        if not isinstance(state, dict) or "format" not in state:
            raise ValueError("not a learner checkpoint (for trained weights only, use load_adapter)")
        if state["format"] > CHECKPOINT_FORMAT:
            raise ValueError(f"checkpoint format {state['format']} is newer than this version of fugaxml reads ({CHECKPOINT_FORMAT})")
        if state["learner"] != cls.__name__:
            raise ValueError(f"the checkpoint is of a {state['learner']}; load it with {state['learner']}.from_checkpoint")
        learner = cls(state["schema"], _checkpoint_model(state, model, device), **state["init"])
        learner._restore(state)
        return learner

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.model.info['id']}, adapter={self.adapter})"


class DriftAwareFoundationLearner(OnlineAdapterLearner):
    """An `OnlineAdapterLearner` whose steps are decided by a policy and a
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
    """

    POLICIES = ("continuous", "periodic", "drift_triggered", "hybrid")
    ACTIONS = ("consolidate", "switch_adapter", "reset_head", "shrink_head", "clear_replay", "boost_learning_rate", "extra_steps")

    def __init__(
        self,
        schema,
        model,
        detector,
        adaptation_policy: str = "drift_triggered",
        on_drift=("clear_replay", "boost_learning_rate"),
        signal: str = "error",
        period: int = 256,
        warmup: int = 256,
        adaptation_window: int = 256,
        extra_steps: int = 4,
        boost: float = 5.0,
        max_adapters: int = 4,
        recent: int = 64,
        head_shrink: float = 0.1,
        **kwargs,
    ):
        if adaptation_policy not in self.POLICIES:
            raise ValueError(f"adaptation_policy must be one of {self.POLICIES}")
        if any(a not in self.ACTIONS for a in on_drift):
            raise ValueError(f"on_drift actions must be among {self.ACTIONS}")
        if signal not in ("error", "confidence", "embedding"):
            raise ValueError("signal must be 'error', 'confidence' or 'embedding'")
        if max_adapters < 1 or recent < 1:
            raise ValueError("max_adapters and recent must be at least 1")
        if not 0.0 <= head_shrink <= 1.0:
            raise ValueError("head_shrink must be between 0 and 1")
        super().__init__(schema, model, **kwargs)
        self._init.update(
            detector=detector, adaptation_policy=adaptation_policy, on_drift=tuple(on_drift), signal=signal, period=period,
            warmup=warmup, adaptation_window=adaptation_window, extra_steps=extra_steps, boost=boost,
            max_adapters=max_adapters, recent=recent, head_shrink=head_shrink)
        if signal == "confidence" and self._regression:
            raise ValueError("signal='confidence' is for classification")
        self.detector, self.adaptation_policy, self.on_drift, self.signal = detector, adaptation_policy, tuple(on_drift), signal
        self.period, self.warmup, self.adaptation_window = period, warmup, adaptation_window
        self.extra_steps, self.boost, self.max_adapters, self.head_shrink = extra_steps, boost, max_adapters, head_shrink
        self._recent, self._pool = deque(maxlen=recent), []
        self._embedding_mean, self._embedding_n, self._last_pooled = None, 0, None
        self._seen, self._adapt_until, self._last_periodic = 0, 0, 0
        self._last_x, self._last_output = None, None
        self.events = []
        self.telemetry.update(drifts=0, skipped_updates=0, switches=0)

    def predict_proba(self, instance):
        """The class (or label) probabilities for the instance; they are kept for the drift signal of the
        next `train`."""
        proba = super().predict_proba(instance)
        self._last_x, self._last_output, self._last_pooled = instance.x, proba, self._pooled[0]
        return proba

    def predict(self, instance):
        """The predicted class index, the 0/1 vector of labels for a multi-label schema (probabilities
        against `thresholds`), or the value for regression; kept for the drift signal of the next `train`."""
        if self._multilabel:
            return (self.predict_proba(instance) >= self.thresholds).astype(np.int64)
        if not self._regression:
            return int(np.argmax(self.predict_proba(instance)))
        value = super().predict(instance)
        self._last_x, self._last_output, self._last_pooled = instance.x, value, self._pooled[0]
        return value

    def observe(self, instance):
        """`predict`, for an instance whose label will come later or never.
        A signal that needs no label ("confidence", "embedding") is given to
        the detector now, and a detection acts now; pass `observed=True` to
        `train` when the label arrives so that it is not counted again."""
        value = self.predict(instance)
        if self.signal != "error":
            self._feed(self._signal(instance))
        return value

    def _feed(self, value: float) -> None:
        self.detector.add_element(value)
        if self.detector.detected_change():
            self._on_drift()

    def _signal(self, instance, prediction=None) -> float:
        if prediction is not None and self.signal == "error":  # the prediction made when the instance was first seen
            if self._regression:
                return abs(prediction - instance.y_value) / self._y_std()
            if self._multilabel:  # the fraction of labels that were wrong (Hamming loss)
                return float(np.mean(np.asarray(prediction) != np.asarray(instance.y_labels)))
            return float(prediction != instance.y_index)
        # Test-then-train has just predicted this instance: reuse that output.
        if self._last_x is None or not np.array_equal(self._last_x, instance.x, equal_nan=True):
            self.predict(instance)
        out = self._last_output
        if self.signal == "embedding":
            e = self._last_pooled.double().cpu().numpy()
            self._embedding_n += 1
            if self._embedding_mean is None:
                self._embedding_mean = e.copy()
                return 0.0
            mean = self._embedding_mean
            value = 0.5 * (1.0 - float(e @ mean) / (float(np.linalg.norm(e) * np.linalg.norm(mean)) or 1.0))
            mean += (e - mean) / self._embedding_n
            return value
        if self._regression:
            return abs(out - instance.y_value) / self._y_std()
        if self._multilabel:
            if self.signal == "confidence":  # how far the labels are from a sure 0 or 1
                return float(1.0 - 2.0 * np.abs(out - 0.5).mean())
            return float(np.mean((out >= self.thresholds) != np.asarray(instance.y_labels)))
        if self.signal == "confidence":
            return 1.0 - float(out.max())
        return float(int(np.argmax(out)) != instance.y_index)

    def train(self, instance, prediction=None, observed: bool = False) -> None:
        """Learns from a labelled instance. `prediction` is what `predict`
        (or `observe`) returned for it earlier, if that was not just now: the
        error signal then uses it instead of predicting again. `observed=True`
        says that `observe` already gave this instance to the detector."""
        value = None if observed and self.signal != "error" else self._signal(instance, prediction)
        self._seen += 1
        y = self._target(instance)
        self._recent.append((np.array(instance.x, dtype=np.float64), y))
        if value is not None:
            self._feed(value)
        if self._seen == self._adapt_until:
            self._set_boost(1.0)
        super().train(instance)

    def _set_boost(self, factor: float) -> None:
        # The head only. Right after a drift the head is confidently wrong, and
        # the gradient it sends into the adapters is large and points at
        # undoing the representation; a boosted adapter rate follows it
        # (Chronos-3 lost 9 to 20 points of accuracy that way, see
        # docs/reports/2026-12-10-foundation-chronos3.md). The adapters keep their rate.
        self._optimizer.param_groups[0]["lr"] = self._base_lrs[0] * factor

    def _on_drift(self) -> None:
        self.telemetry["drifts"] += 1
        self._adapt_until = self._seen + self.adaptation_window
        if "consolidate" in self.on_drift:
            self.consolidate()
        switched = self._switch_adapter() if "switch_adapter" in self.on_drift else None
        if "reset_head" in self.on_drift:
            self._reset_head()
        if "shrink_head" in self.on_drift:
            with self._torch.no_grad():
                self._head.weight.mul_(self.head_shrink)
                self._head.bias.mul_(self.head_shrink)
                if self._side is not None:
                    self._side[2].weight.mul_(self.head_shrink)
                    self._side[2].bias.mul_(self.head_shrink)
        if "clear_replay" in self.on_drift and self.replay is not None:
            self.replay.clear()
        if "boost_learning_rate" in self.on_drift:
            self._set_boost(self.boost)
        steps = 0
        if "extra_steps" in self.on_drift and self.replay is not None and len(self.replay):
            for _ in range(self.extra_steps):
                batch = self.replay.sample(self.update_every)
                self._step(batch, replayed=len(batch))
                steps += 1
        self.events.append({"instance": self._seen, "event": "drift", "actions": list(self.on_drift), "extra_steps": steps, "switched": switched})

    def _switch_adapter(self) -> bool:
        """Stores the current weights and loads the stored set that fits the
        newest instances best, if any beats the current one."""
        torch = self._torch
        batch = list(self._recent)[-self.update_every:]
        current, target = self.adapter_state(), (self._y_n, self._y_mean, self._y_m2)

        def loss_with(state) -> float:
            self.load_adapter_state(state)
            self._y_n, self._y_mean, self._y_m2 = target  # the running scale of the target is not part of a concept
            with torch.no_grad():
                return float(self._losses(batch)[1].mean())

        best, best_loss = current, loss_with(current)
        for state in self._pool:
            loss = loss_with(state)
            if loss < best_loss:
                best, best_loss = state, loss
        self._pool = (self._pool + [current])[-self.max_adapters:]
        loss_with(best)  # leaves `best` loaded
        if best is not current:
            self._optimizer.state.clear()  # Adam's moments belonged to the other weights
            self.telemetry["switches"] += 1
        return best is not current

    _DRIFT_STATE = ("detector", "_recent", "_pool", "_embedding_mean", "_embedding_n", "_seen", "_adapt_until", "_last_periodic", "events")

    def _checkpoint(self) -> dict:
        state = super()._checkpoint()
        state["drift"] = {name: getattr(self, name) for name in self._DRIFT_STATE}
        return state

    def _restore(self, state: dict) -> None:
        super()._restore(state)
        for name, value in state["drift"].items():
            setattr(self, name, value)

    def _wants_step(self) -> bool:
        policy = self.adaptation_policy
        adapting = self._seen <= self._adapt_until
        if policy == "continuous":
            return True
        if policy == "drift_triggered":
            return adapting or self._seen <= self.warmup
        due = self._seen - self._last_periodic >= self.period or self._seen <= self.update_every
        if due:
            self._last_periodic = self._seen
        return due or (policy == "hybrid" and adapting)

    def _step_on_pending(self) -> None:
        if self._wants_step():
            return super()._step_on_pending()
        self.telemetry["skipped_updates"] += 1
        if self.replay is not None:
            for x, y in self._pending:
                self.replay.add(x, y)
        self._pending.clear()

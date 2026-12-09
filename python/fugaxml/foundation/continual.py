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

import numpy as np

from . import FoundationModel
from .adapters import LoRA, inject
from .replay import ReservoirReplay

__all__ = ["OnlineAdapterLearner", "DriftAwareFoundationLearner"]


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

    `telemetry` reports the number of steps, the last loss and gradient norm,
    the size of the last weight change and the time spent in steps.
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
        seed: int = 1,
    ):
        if model.info["backend"] != "torch":
            raise ValueError("training needs the PyTorch backend: FoundationModel.from_pretrained(..., backend='torch')")
        if update_every < 1 or accumulate < 1 or replay_ratio < 0:
            raise ValueError("update_every and accumulate must be at least 1 and replay_ratio at least 0")
        import torch

        self._torch = torch
        self.schema, self.model, self.adapter = schema, model, adapter
        self.update_every, self.replay_ratio = update_every, replay_ratio
        self.gradient_clip, self.accumulate = gradient_clip, accumulate
        self.replay = replay if replay is not None else (ReservoirReplay(replay_buffer_size, seed) if replay_buffer_size else None)
        self._regression = schema.is_regression()
        self._native = model.native
        self._encoder, self._device = self._native.encoder, self._native.device

        self._native.module.eval()  # the base model's own dropout stays off
        for p in self._native.module.parameters():
            p.requires_grad_(False)
        generator = torch.Generator().manual_seed(seed)
        self._lora = inject(self._encoder, adapter, generator) if adapter else []
        outputs = 1 if self._regression else schema.get_num_classes()
        self._head = torch.nn.Linear(model.embedding_dim, outputs, device=self._device)
        self._reset_head()
        lora = [p for m in self._lora for p in (m.lora_a, m.lora_b)]
        self._auto_head_rate = head_learning_rate is None
        groups = [{"params": list(self._head.parameters()), "lr": head_learning_rate or 0.0}]
        if lora:
            groups.append({"params": lora, "lr": learning_rate})
        self._trainable = [p for g in groups for p in g["params"]]
        self._optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
        self._base_lrs = [g["lr"] for g in groups]
        self._pending, self._steps_since_move = [], 0
        self._y_n, self._y_mean, self._y_m2 = 0, 0.0, 0.0  # running scale of a regression target
        self.telemetry = {
            "updates": 0, "weight_moves": 0, "last_loss": None, "last_gradient_norm": None,
            "last_update_norm": None, "update_seconds": 0.0,
            "trainable_parameters": sum(p.numel() for p in self._trainable),
            "head_learning_rate": head_learning_rate,
        }

    # -- model ---------------------------------------------------------------
    def _reset_head(self) -> None:
        with self._torch.no_grad():
            self._head.weight.zero_()
            self._head.bias.zero_()

    def _outputs(self, X: np.ndarray):
        """Head outputs for the rows of `X`; gradients follow the caller's mode."""
        torch = self._torch
        if X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("series is empty or has NaN or infinite values; impute them first")
        pooled = self._native.states(torch.tensor(X, dtype=torch.float32)).mean(dim=1)
        if self._auto_head_rate and torch.is_grad_enabled():  # the first step
            self._auto_head_rate = False
            rate = 1.5 / (1.0 + float(pooled.detach().abs().sum(dim=1).mean()))
            self._base_lrs[0] = self._optimizer.param_groups[0]["lr"] = rate
            self.telemetry["head_learning_rate"] = rate
        return self._head(pooled)

    def _y_std(self) -> float:
        return (self._y_m2 / self._y_n) ** 0.5 if self._y_n > 1 and self._y_m2 > 0 else 1.0

    def predict_proba(self, instance):
        """Class probabilities (classification only)."""
        if self._regression:
            raise ValueError("predict_proba is for classification")
        with self._torch.no_grad():
            return self._torch.softmax(self._outputs(instance.x[None, :])[0], dim=0).double().cpu().numpy()

    def predict(self, instance):
        if not self._regression:
            return int(np.argmax(self.predict_proba(instance)))
        with self._torch.no_grad():
            return float(self._outputs(instance.x[None, :])[0, 0]) * self._y_std() + self._y_mean

    # -- learning --------------------------------------------------------------
    def train(self, instance) -> None:
        """Stores the instance; every `update_every` instances runs one step."""
        y = instance.y_value if self._regression else instance.y_index
        if self._regression:
            self._y_n += 1
            delta = y - self._y_mean
            self._y_mean += delta / self._y_n
            self._y_m2 += delta * (y - self._y_mean)
        self._pending.append((np.array(instance.x, dtype=np.float64), y))
        if len(self._pending) >= self.update_every:
            self._step_on_pending()

    def flush(self) -> None:
        """Learns now from the instances that are waiting and applies any
        accumulated gradient."""
        if self._pending:
            self._step_on_pending()
        if self._steps_since_move:
            self._move_weights()

    def _step_on_pending(self) -> None:
        batch = list(self._pending)
        if self.replay is not None and len(self.replay):
            batch += self.replay.sample(round(self.replay_ratio * len(self._pending)))
        self._step(batch)
        if self.replay is not None:
            for x, y in self._pending:
                self.replay.add(x, y)
        self._pending.clear()

    def _step(self, batch) -> None:
        torch = self._torch
        start = time.perf_counter()
        X = np.stack([x for x, _ in batch])
        for m in self._lora:
            m.active = True
        try:
            with torch.enable_grad():
                out = self._outputs(X)
                if self._regression:
                    y = torch.tensor([(y - self._y_mean) / self._y_std() for _, y in batch], dtype=torch.float32, device=self._device)
                    loss = torch.nn.functional.mse_loss(out[:, 0], y)
                else:
                    y = torch.tensor([y for _, y in batch], dtype=torch.long, device=self._device)
                    loss = torch.nn.functional.cross_entropy(out, y)
                (loss / self.accumulate).backward()
        finally:
            for m in self._lora:
                m.active = False
        self._steps_since_move += 1
        if self._steps_since_move >= self.accumulate:
            self._move_weights()
        self.telemetry["updates"] += 1
        self.telemetry["last_loss"] = float(loss.detach())
        self.telemetry["update_seconds"] += time.perf_counter() - start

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
        state = {k: v.detach().cpu().clone() for k, v in state.items()}
        state["target"] = self._torch.tensor([self._y_n, self._y_mean, self._y_m2], dtype=self._torch.float64)
        return state

    def load_adapter_state(self, state: dict) -> None:
        own = self.adapter_state()
        if state.keys() != own.keys() or any(state[k].shape != own[k].shape for k in own):
            raise ValueError("the checkpoint was made with another model, schema or adapter configuration")
        with self._torch.no_grad():
            self._head.weight.copy_(state["head.weight"])
            self._head.bias.copy_(state["head.bias"])
            for i, m in enumerate(self._lora):
                m.lora_a.copy_(state[f"lora.{i}.a"])
                m.lora_b.copy_(state[f"lora.{i}.b"])
        n, mean, m2 = state["target"].tolist()
        self._y_n, self._y_mean, self._y_m2 = int(n), mean, m2

    def save_adapter(self, path) -> None:
        """Saves the head and the adapters (not the pretrained model, the
        optimiser or the replay buffer)."""
        self._torch.save(self.adapter_state(), path)

    def load_adapter(self, path) -> None:
        self.load_adapter_state(self._torch.load(path, weights_only=True))

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.model.info['id']}, adapter={self.adapter})"


class DriftAwareFoundationLearner(OnlineAdapterLearner):
    """An `OnlineAdapterLearner` whose steps are decided by a policy and a
    drift detector.

    `detector` is a FugaxML drift detector (for example `ADWIN()`); it is fed
    one value per trained instance: the prediction error (`signal="error"`,
    0 or 1; the absolute scaled error in regression) or one minus the top
    class probability (`signal="confidence"`, which needs no label).

    `adaptation_policy`:

    - "continuous": a step every `update_every` instances (drift only
      triggers `on_drift`);
    - "periodic": a step every `period` instances;
    - "drift_triggered": steps for the first `warmup` instances and for
      `adaptation_window` instances after each drift, none otherwise;
    - "hybrid": periodic, plus the window after each drift.

    Instances always enter the replay buffer, whether or not a step runs.

    `on_drift` lists what a detection does, in this order: "reset_head";
    "clear_replay" (the buffer holds the old concept, whose labels may now be
    wrong); "boost_learning_rate" (multiplies the learning rates by `boost`
    during the adaptation window); "extra_steps" (`extra_steps` immediate
    steps on replay samples, so it does nothing after "clear_replay").

    `events` records every detection and what was done; `telemetry` also
    counts the steps that the policy skipped.
    """

    POLICIES = ("continuous", "periodic", "drift_triggered", "hybrid")
    ACTIONS = ("reset_head", "clear_replay", "boost_learning_rate", "extra_steps")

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
        **kwargs,
    ):
        if adaptation_policy not in self.POLICIES:
            raise ValueError(f"adaptation_policy must be one of {self.POLICIES}")
        if any(a not in self.ACTIONS for a in on_drift):
            raise ValueError(f"on_drift actions must be among {self.ACTIONS}")
        if signal not in ("error", "confidence"):
            raise ValueError("signal must be 'error' or 'confidence'")
        super().__init__(schema, model, **kwargs)
        if signal == "confidence" and self._regression:
            raise ValueError("signal='confidence' is for classification")
        self.detector, self.adaptation_policy, self.on_drift, self.signal = detector, adaptation_policy, tuple(on_drift), signal
        self.period, self.warmup, self.adaptation_window = period, warmup, adaptation_window
        self.extra_steps, self.boost = extra_steps, boost
        self._seen, self._adapt_until, self._last_periodic = 0, 0, 0
        self._last_x, self._last_output = None, None
        self.events = []
        self.telemetry.update(drifts=0, skipped_updates=0)

    def predict_proba(self, instance):
        proba = super().predict_proba(instance)
        self._last_x, self._last_output = instance.x, proba
        return proba

    def predict(self, instance):
        if not self._regression:
            return int(np.argmax(self.predict_proba(instance)))
        value = super().predict(instance)
        self._last_x, self._last_output = instance.x, value
        return value

    def _signal(self, instance) -> float:
        # Test-then-train has just predicted this instance: reuse that output.
        if self._last_x is None or not np.array_equal(self._last_x, instance.x):
            self.predict(instance)
        out = self._last_output
        if self._regression:
            return abs(out - instance.y_value) / self._y_std()
        if self.signal == "confidence":
            return 1.0 - float(out.max())
        return float(int(np.argmax(out)) != instance.y_index)

    def train(self, instance) -> None:
        self.detector.add_element(self._signal(instance))
        self._seen += 1
        if self.detector.detected_change():
            self._on_drift()
        elif self._seen == self._adapt_until:
            self._set_boost(1.0)
        super().train(instance)

    def _set_boost(self, factor: float) -> None:
        for group, lr in zip(self._optimizer.param_groups, self._base_lrs):
            group["lr"] = lr * factor

    def _on_drift(self) -> None:
        self.telemetry["drifts"] += 1
        self._adapt_until = self._seen + self.adaptation_window
        if "reset_head" in self.on_drift:
            self._reset_head()
        if "clear_replay" in self.on_drift and self.replay is not None:
            self.replay.clear()
        if "boost_learning_rate" in self.on_drift:
            self._set_boost(self.boost)
        steps = 0
        if "extra_steps" in self.on_drift and self.replay is not None and len(self.replay):
            for _ in range(self.extra_steps):
                self._step(self.replay.sample(self.update_every))
                steps += 1
        self.events.append({"instance": self._seen, "event": "drift", "actions": list(self.on_drift), "extra_steps": steps})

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

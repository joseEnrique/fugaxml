"""Choosing among foundation-model configurations while the stream runs
(docs/foundation-automl.md).

`FoundationAutoML` is a learner. It holds at most two candidates in memory:
the incumbent, whose predictions it returns, and one challenger. Both
predict each instance before learning it; after `grace_period` instances
the one that predicted them better stays and the other is freed, and the
next candidate is built. Selection therefore uses only predictions made
before their labels were seen, and its whole cost is measured.
"""
from __future__ import annotations

import os
import pickle
import time
from collections import deque

import numpy as np

from .. import _checkpoint, _context, _core

__all__ = ["FoundationAutoML"]

CHECKPOINT_FORMAT = 1


def _memory(learner) -> int:
    """Bytes of the pretrained weights behind a learner (float32), 0 if it has none."""
    for name in ("model", "encoder"):
        info = getattr(getattr(learner, name, None), "info", None)
        if isinstance(info, dict) and info.get("n_parameters"):
            return 4 * int(info["n_parameters"])
    return 0


class FoundationAutoML:
    """Picks the best of several learners on the stream itself.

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
    """

    def __init__(self, schema, candidates: dict, grace_period: int = 256, warm_start: int = 256, margin: float = 0.0,
                 max_candidates: int | None = None, time_budget: float | None = None, memory_budget: float | None = None,
                 cycles: int | None = 1, metric=None):
        if metric is not None and not getattr(schema, "is_multilabel", lambda: False)():
            raise ValueError("metric chooses the multi-label score; this schema is not multi-label")
        if not (metric in (None, "hamming", "macro_f1") or callable(metric)):
            raise ValueError('metric is "hamming", "macro_f1" or a function cost(y_true, y_pred)')
        if not candidates:
            raise ValueError("at least one candidate is needed")
        if grace_period < 1 or warm_start < 0 or (cycles is not None and cycles < 1):
            raise ValueError("grace_period and cycles must be at least 1 and warm_start at least 0")
        self._configure(schema, candidates, dict(grace_period=grace_period, warm_start=warm_start, margin=margin, max_candidates=max_candidates,
                                                 time_budget=time_budget, memory_budget=memory_budget, cycles=cycles, metric=metric))
        self._queue, self._cycles_left, self._unfit = list(self._specs), None if cycles is None else cycles - 1, set()
        self.history, self._built, self._ids, self._round = [], 0, 0, 0
        self.telemetry = {"selection_seconds": 0.0, "incumbent_seconds": 0.0, "instances": 0, "switches": 0}
        self._incumbent = self._next(0, challenger=False)
        if self._incumbent is None:
            raise ValueError("no candidate fits the memory budget: " + "; ".join(f"{h['candidate']}: {h['outcome']}" for h in self.history))
        self._incumbent["entry"]["outcome"] = "incumbent"
        self._challenger = self._next(self._incumbent["memory"])

    def _configure(self, schema, candidates: dict, options: dict) -> None:
        self._options = options
        self.schema, self.grace_period, self.margin = schema, options["grace_period"], options["margin"]
        self.max_candidates, self.time_budget, self.memory_budget = options["max_candidates"], options["time_budget"], options["memory_budget"]
        self._specs = [(name, *(spec if isinstance(spec, tuple) else (spec, None))) for name, spec in candidates.items()]
        self._recent = deque(maxlen=options["warm_start"])
        self._multilabel = getattr(schema, "is_multilabel", lambda: False)()
        self.metric = options.get("metric")  # absent in checkpoints written before it existed
        self._challenger = self._last = self._incumbent = None

    @property
    def incumbent(self) -> str:
        return self._incumbent["name"]

    # -- candidates ------------------------------------------------------------
    def _next(self, used: int, challenger: bool = True):
        """Builds the next candidate that the budgets allow, or returns None."""
        while self._queue or self._refill():
            if self.max_candidates is not None and self._built >= self.max_candidates:
                return self._close("not tried: max_candidates")
            if self.time_budget is not None and self.telemetry["selection_seconds"] >= self.time_budget:
                return self._close("not tried: time budget")
            name, build, estimate = self._queue.pop(0)
            entry = {"candidate": name, "outcome": None, "instances": 0, "score": None, "seconds": 0.0, "memory": estimate}
            self.history.append(entry)
            if self.memory_budget is not None and estimate is not None and used + estimate > self.memory_budget:
                entry["outcome"] = "not built: memory budget"
                if not challenger or estimate > self.memory_budget:
                    self._unfit.add(name)  # it can never fit; beside another incumbent it might
                continue
            start = time.perf_counter()
            learner = build()
            self._built += 1
            memory = entry["memory"] = _memory(learner) if estimate is None else estimate
            if self.memory_budget is not None and used + memory > self.memory_budget:
                entry["outcome"] = "dropped after building: memory budget"
                if not challenger or memory > self.memory_budget:
                    self._unfit.add(name)
                self._spend(entry, start, challenger)
                self._release(learner)
                continue
            for instance in self._recent if challenger else ():  # a challenger starts from the recent past, not from nothing
                learner.train(instance)
            self._spend(entry, start, challenger)
            entry["outcome"] = "being compared"  # until the comparison ends, if the stream lasts that long
            self._ids += 1  # one per candidate built: a candidate rebuilt in a later cycle is another one
            return {"name": name, "learner": learner, "memory": memory, "entry": entry, "sum": 0.0, "n": 0, "id": self._ids,
                    "takes": _context.accepts(learner)}
        return None

    def _refill(self) -> bool:
        """Another pass over the candidates that are not the incumbent, if `cycles` allows one."""
        if self._incumbent is None or self._cycles_left == 0:
            return False
        if self._cycles_left is not None:
            self._cycles_left -= 1
        self._queue = [spec for spec in self._specs if spec[0] != self.incumbent and spec[0] not in self._unfit]
        return bool(self._queue)

    def _close(self, outcome: str):
        for name, _, estimate in self._queue:
            self.history.append({"candidate": name, "outcome": outcome, "instances": 0, "score": None, "seconds": 0.0, "memory": estimate})
        self._queue.clear()
        self._cycles_left = 0
        return None

    def _spend(self, entry: dict, start: float, selection: bool) -> None:
        seconds = time.perf_counter() - start
        entry["seconds"] += seconds
        self.telemetry["selection_seconds" if selection else "incumbent_seconds"] += seconds

    @staticmethod
    def _release(learner) -> None:
        del learner
        import gc
        import sys

        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- the learner -----------------------------------------------------------
    @property
    def accepts_unknown_labels(self) -> bool:
        """Whether every loaded candidate learns from targets with -1 for the labels that are not known."""
        return all(getattr(c["learner"], "accepts_unknown_labels", False) for c in (self._incumbent, self._challenger) if c is not None)

    def _score(self, prediction, instance, candidate=None) -> float:
        if self._multilabel:
            y = np.asarray(instance.y_labels)
            prediction = np.zeros_like(y) if prediction is None else np.asarray(prediction)
            if callable(self.metric):
                return -float(self.metric(y, prediction))
            if self.metric == "macro_f1":  # not a mean over instances: the counts decide at the end of the comparison
                if candidate.get("counts") is None:
                    candidate["counts"] = _core.MultiLabelCounts()
                candidate["counts"].add(y.astype(np.int64), prediction.astype(np.int64))
                return 0.0
            known = y >= 0
            return -float(np.mean(prediction[known] != y[known])) if known.any() else 0.0
        if self.schema.is_regression():
            return -abs((0.0 if prediction is None else float(prediction)) - instance.y_value)
        return float(prediction == instance.y_index)

    def _predictions(self, instance):
        """What each loaded candidate predicts for `instance` (once per instance)."""
        if self._last is None or self._last[0] is not instance:
            both = []
            for candidate in (self._incumbent, self._challenger):
                if candidate is None:
                    both.append(None)
                    continue
                start = time.perf_counter()
                both.append(candidate["learner"].predict(instance))
                self._spend(candidate["entry"], start, candidate is self._challenger)
            self._last = (instance, *both)
        return self._last[1:]

    def predict(self, instance):
        """The incumbent's prediction for the instance. A challenger that is loaded predicts it too, so that
        `train` can score both."""
        return self._predictions(instance)[0]

    def predict_with_context(self, instance):
        """The incumbent's prediction, and as the context what each loaded
        candidate predicted (with its own context, if it has one) and the
        comparison it was predicted in."""
        made = {}
        for candidate in (self._incumbent, self._challenger):
            if candidate is not None:
                start = time.perf_counter()
                made[candidate["id"]] = _context.predict(candidate["learner"], instance)
                self._spend(candidate["entry"], start, candidate is self._challenger)
        return made[self._incumbent["id"]][0], (self._round, made)

    def predict_proba(self, instance):
        """The incumbent's `predict_proba` for the instance."""
        return self._incumbent["learner"].predict_proba(instance)

    def train(self, instance, context=None) -> None:
        """Score what each loaded candidate predicted for the instance, then train them on it; when the
        challenger has `grace_period` scored instances, the better of the two stays. `context` is that of
        `predict_with_context`, for labels that arrive after the prediction."""
        live = [candidate for candidate in (self._incumbent, self._challenger) if candidate is not None]
        if context is None:  # the label comes right after the prediction
            made = {candidate["id"]: (prediction, None) for candidate, prediction in zip((self._incumbent, self._challenger), self._predictions(instance))
                    if candidate is not None}
            scored = True
        else:
            compared, made = context
            # Scored only if every loaded candidate predicted this instance in the comparison that is running.
            scored = compared == self._round and all(candidate["id"] in made for candidate in live)
        self._last = None
        self.telemetry["instances"] += 1
        for candidate in live:
            prediction, inner = made.get(candidate["id"], (None, None))
            if scored:
                candidate["sum"] += self._score(prediction, instance, candidate)
                candidate["n"] += 1
            start = time.perf_counter()
            if candidate["id"] in made:
                _context.train(candidate["learner"], candidate["takes"], instance, prediction, inner)
            else:  # loaded after the prediction: it learns, with nothing from before
                candidate["learner"].train(instance)
            self._spend(candidate["entry"], start, candidate is self._challenger)
            candidate["entry"]["instances"] += 1
        self._recent.append(instance)
        if self._challenger is None:
            return
        if self.time_budget is not None and self.telemetry["selection_seconds"] >= self.time_budget:
            self._challenger["entry"]["outcome"] = "stopped: time budget"
            self._release(self._challenger.pop("learner"))
            self._challenger = self._close("not tried: time budget")
            self._round += 1  # predictions made during the comparison that was stopped are not scored
        elif self._challenger["n"] >= self.grace_period:
            self._decide()

    def _decide(self) -> None:
        old, new = self._incumbent, self._challenger
        for candidate in (old, new):
            candidate["entry"]["score"] = self._macro_f1(candidate.pop("counts", None)) if self.metric == "macro_f1" else candidate["sum"] / candidate["n"]
        if new["entry"]["score"] > old["entry"]["score"] + self.margin:
            old["entry"]["outcome"], new["entry"]["outcome"] = "replaced", "incumbent"
            self._incumbent, loser = new, old
            self.telemetry["switches"] += 1
        else:
            new["entry"]["outcome"], loser = "lost", new
        self._release(loser.pop("learner"))
        self._incumbent["sum"], self._incumbent["n"] = 0.0, 0  # the next comparison is over the same instances for both
        self._round += 1  # predictions made during the comparison that has ended are not scored in the next
        self._challenger = self._next(self._incumbent["memory"])

    @staticmethod
    def _macro_f1(counts) -> float:
        """Mean F1 over the labels that occurred or were predicted, in [0, 1]; 0 when none did."""
        if counts is None:
            return 0.0
        tp, fp, fn = counts.tp, counts.fp, getattr(counts, "fn")
        seen = (2 * tp + fp + fn) > 0
        return float(np.mean(2 * tp[seen] / (2 * tp + fp + fn)[seen])) if seen.any() else 0.0

    # -- stopping and resuming ---------------------------------------------------
    def save_checkpoint(self, directory) -> None:
        """Saves the selection and the one or two loaded candidates into
        `directory` (created if needed; what was there is replaced in one
        step), to continue with `from_checkpoint`.

        Each loaded candidate is saved with its own `save_checkpoint(path)`
        if it has one, else its `save(path)`, else with pickle; a learner
        that offers none of the three makes this raise. The candidates that
        are not loaded need nothing: they are functions, given again on
        resuming. The files hold pickled objects: load only checkpoints you
        trust."""
        with _checkpoint.replacing(directory, keep_previous=False) as directory:   # the new files take the place of the old in one step
            live = {}
            for role, candidate in (("incumbent", self._incumbent), ("challenger", self._challenger)):
                if candidate is None:
                    continue
                learner, path = candidate["learner"], os.path.join(directory, role + ".ckpt")
                saved = _checkpoint.save_learner(learner, path, f"candidate {candidate['name']!r}")
                live[role] = {"name": candidate["name"], "memory": candidate["memory"], "entry": self.history.index(candidate["entry"]),
                              "sum": candidate["sum"], "n": candidate["n"], "id": candidate["id"], "counts": candidate.get("counts"), **saved}
            state = {"format": CHECKPOINT_FORMAT, "learner": type(self).__name__, "schema": self.schema, "options": self._options,
                     "candidates": [name for name, _, _ in self._specs], "queue": [name for name, _, _ in self._queue],
                     "cycles_left": self._cycles_left, "unfit": set(self._unfit), "recent": list(self._recent), "history": self.history,
                     "built": self._built, "ids": self._ids, "round": self._round, "telemetry": dict(self.telemetry), "live": live}
            with open(os.path.join(directory, "automl.pkl"), "wb") as f:
                pickle.dump(state, f)

    @classmethod
    def from_checkpoint(cls, directory, candidates: dict, restore=None):
        """The selector saved by `save_checkpoint`, ready to continue.

        `candidates` is the same dict as before (same names, in the same
        order). The loaded candidates are restored with their class's
        `from_checkpoint(path)` or `load(path)`, or with pickle, matching how
        they were saved. A learner that needs more than a path (an
        `OnlineInContextLearner` needs its estimator) is restored by you:
        `restore(name, path)` returns the learner, or None to use the
        default. Time and candidate budgets continue from what was spent."""
        with open(os.path.join(directory, "automl.pkl"), "rb") as f:
            state = pickle.load(f)
        if not isinstance(state, dict) or state.get("learner") != cls.__name__:
            raise ValueError("not a FoundationAutoML checkpoint")
        if state["format"] > CHECKPOINT_FORMAT:
            raise ValueError(f"checkpoint format {state['format']} is newer than this version of fugaxml reads ({CHECKPOINT_FORMAT})")
        if list(candidates) != state["candidates"]:
            raise ValueError(f"candidates must be the ones the checkpoint was made with, in order: {state['candidates']}")
        automl = cls.__new__(cls)
        automl._configure(state["schema"], candidates, state["options"])
        specs = {spec[0]: spec for spec in automl._specs}
        automl._queue, automl._cycles_left, automl._unfit = [specs[name] for name in state["queue"]], state["cycles_left"], set(state["unfit"])
        automl._recent.extend(state["recent"])
        automl.history, automl._built, automl.telemetry = state["history"], state["built"], dict(state["telemetry"])
        automl._ids, automl._round = state.get("ids", len(state["live"])), state.get("round", 0)  # absent in checkpoints of 0.6.0 and before
        for role, saved in state["live"].items():
            path = os.path.join(directory, role + ".ckpt")
            learner = restore(saved["name"], path) if restore is not None else None
            if learner is None:
                try:
                    if saved["how"] == "pickle":
                        with open(path, "rb") as f:
                            learner = pickle.load(f)
                    else:
                        learner = getattr(saved["class"], "from_checkpoint" if saved["how"] == "save_checkpoint" else "load")(path)
                except TypeError as error:
                    raise ValueError(f"candidate {saved['name']!r} needs more than its file to be restored ({error}); pass restore=") from error
            number = saved.get("id", 1 + list(state["live"]).index(role))
            setattr(automl, "_" + role, {"name": saved["name"], "learner": learner, "memory": saved["memory"], "id": number,
                                         "takes": _context.accepts(learner), "entry": automl.history[saved["entry"]], "sum": saved["sum"], "n": saved["n"], "counts": saved.get("counts")})
        return automl

    def __str__(self) -> str:
        return f"FoundationAutoML({self.incumbent})"

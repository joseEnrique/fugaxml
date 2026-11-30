"""Adaptive model selection (fugaxml's own selector; no CapyMOA counterpart).

Every candidate is tested then trained on every instance (in Rust, one
thread per candidate with `number_of_jobs`); the prediction comes from the
candidate with the best selection metric over a sliding window of recent
instances (or from a weighted vote of the `top_m` best), and an ADWIN on the
selector's own error shortens that window when the error rises, so that old
performance does not lock the choice. See `fugaxml::automl_adaptive` for
the exact rules.
"""

from __future__ import annotations

from typing import Any

from .. import _core
from ..classifier import Classifier, _jobs
from ..stream import Schema
from ._bandit_classifier import SELECTION_METRICS
from ._utils import build_pool, snapshot, unique_names


#: Default policies: every window size x every vote size.
DEFAULT_WINDOWS = (250, 500, 1000, 2000)
DEFAULT_TOP_M = (1, 3, 5)


def _as_list(v, name):
    vals = [int(v)] if isinstance(v, (int, float)) else [int(x) for x in v]
    if not vals or min(vals) < 1:
        raise ValueError(f"{name} must be >= 1 (an int or a non-empty sequence of ints)")
    return vals


def _check_common(window_size, top_m, drift_delta, min_window, reset_worst):
    windows, tops = _as_list(window_size, "window_size"), _as_list(top_m, "top_m")
    if drift_delta is not None and not 0.0 < float(drift_delta) < 1.0:
        raise ValueError("drift_delta must be in (0, 1) or None")
    if int(min_window) < 0 or int(reset_worst) < 0:
        raise ValueError("min_window and reset_worst must be >= 0")
    return windows, tops


class AdaptiveModelSelectionClassifier(Classifier):
    """Online model selection evaluating every candidate on every instance.

    Parameters
    ----------
    base_classifiers, config_file:
        the candidates, as in `SuccessiveHalvingClassifier` (classes or
        instances; copies are trained).
    window_size:
        longest horizon (instances) on which the candidates are ranked; an
        int or a sequence of ints.
    top_m:
        1 predicts with the best candidate; m > 1 averages the probabilities
        of the m best, weighted by their metric over the horizon; an int or a
        sequence of ints (values above the pool size are clamped).

    Every (window_size, top_m) pair is a *policy*; all policies run on the
    same candidate predictions and the selector predicts with the policy
    whose own predictions have the best metric over the last
    `max(window_size)` instances. The default (4 windows x 3 vote sizes)
    therefore also chooses the window and the vote size online; pass one
    int for each to get a fixed policy.
    metric:
        "accuracy", "kappa", "kappa_t", "kappa_m", "f1_score", "precision"
        or "recall" (over the horizon).
    drift_delta:
        confidence of the ADWIN on the selector's 0/1 error (None: no drift
        handling, plain sliding window). When it detects an increase of the
        error, the horizon is cut to the instances ADWIN kept (at least
        `min_window`).
    reset_worst:
        candidates reset to an untrained state at each detected drift (the
        worst on the new horizon; never one of the `top_m` best).
    number_of_jobs:
        threads (None/1 = one, -1 = all cores); results do not depend on it.
    """

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        base_classifiers: list | None = None,
        config_file: str | None = None,
        window_size=DEFAULT_WINDOWS,
        top_m=DEFAULT_TOP_M,
        metric: str = "accuracy",
        drift_delta: float | None = 0.002,
        min_window: int = 50,
        reset_worst: int = 0,
        number_of_jobs: int | None = None,
        verbose: bool = False,
    ):
        if metric not in SELECTION_METRICS:
            raise ValueError(f"unknown metric {metric!r}: use one of {SELECTION_METRICS}")
        self._windows, self._tops = _check_common(window_size, top_m, drift_delta, min_window, reset_worst)
        self.base_classifiers = base_classifiers
        self.config_file = config_file
        self.window_size = window_size
        self.top_m = top_m
        self.metric = metric
        self.drift_delta = None if drift_delta is None else float(drift_delta)
        self.min_window = int(min_window)
        self.reset_worst = int(reset_worst)
        self.number_of_jobs = number_of_jobs
        self.verbose = verbose
        super().__init__(schema, random_seed)

    def _build(self):
        self._templates = build_pool(self.base_classifiers, self.config_file, self.schema, self.verbose)
        self._names = unique_names(self._templates)
        return _core.AdaptiveModelSelection(
            [m.native for m in self._templates],
            window_size=self._windows,
            top_m=self._tops,
            metric=self.metric,
            drift_delta=self.drift_delta,
            min_window=self.min_window,
            reset_worst=self.reset_worst,
            n_jobs=_jobs(self.number_of_jobs),
        )

    @property
    def models(self) -> list:
        """Copies of all candidates with their current state."""
        return [snapshot(t, self.native.model(i)) for i, t in enumerate(self._templates)]

    @property
    def best_model(self):
        """Copy of the candidate that would predict the next instance."""
        i = self.native.state()["best_index"]
        return snapshot(self._templates[i], self.native.model(i))

    def __str__(self):
        return "AdaptiveModelSelectionClassifier"

    def get_model_info(self) -> dict[str, Any]:
        """State: scores over the horizon (percent, `metric`), accuracy over
        the whole stream per candidate, ranking, drifts handled."""
        st = self.native.state()
        rank = st["ranking"]
        return {
            "total_models": st["n_models"],
            "best_model_index": st["best_index"],
            "best_model": self._names[st["best_index"]],
            "metric": self.metric,
            "horizon": st["horizon"],
            "model_performances": dict(zip(self._names, st["scores"])),
            "model_accuracies": dict(zip(self._names, st["accuracies"])),
            "top_models": [{"model": self._names[i], self.metric: st["scores"][i]} for i in rank[: min(5, len(rank))]],
            "n_drifts": st["n_drifts"],
            "drift_points": st["drift_points"],
            "n_resets": st["n_resets"],
            "instances_seen": st["seen"],
            "accuracy": st["accuracy"],
            "policies": [tuple(p) for p in st["policies"]],
            "policy_scores": st["policy_scores"],
            "chosen_policy": tuple(st["policies"][st["chosen_policy"]]),
        }

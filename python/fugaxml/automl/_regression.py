"""AutoML for regression (CapyMOA has none).

`SuccessiveHalvingRegressor` and `BanditRegressor` apply the rules of
`SuccessiveHalvingClassifier` / `BanditClassifier` to regressors;
`AdaptiveModelSelectionRegressor` is the regression form of
`AdaptiveModelSelectionClassifier`. Selection metric: "rmse" (default) or
"mae" (lower is better) or "r2" (higher is better). All run in Rust over
copies of the candidates and use the fast path of `prequential_evaluation`.
"""

from __future__ import annotations

from typing import Any

from .. import _core
from .. import regressor as regressor_module
from ..classifier import _jobs
from ..stream import Schema
from ._adaptive import DEFAULT_TOP_M, DEFAULT_WINDOWS, _check_common
from ._bandit_classifier import EpsilonGreedy
from ._utils import snapshot, unique_names

#: Names accepted as regression selection metric.
REGRESSION_METRICS = ("rmse", "mae", "r2")


def build_regressor_pool(base_regressors, schema) -> list:
    """Candidate regressors: instances (built for `schema`) or classes."""
    if not base_regressors:
        raise ValueError("base_regressors must be a non-empty list")
    models = []
    for m in base_regressors:
        if isinstance(m, regressor_module.Regressor):
            if not schema.is_compatible_with(m.schema):
                raise ValueError(f"{m} was built for another schema")
            models.append(m)
        elif isinstance(m, type) and issubclass(m, regressor_module.Regressor):
            models.append(m(schema=schema))
        else:
            raise TypeError(f"base regressors must be fugaxml regressors (classes or instances), got {m!r}")
    return models


class _AutoMLRegressor(regressor_module.Regressor):
    """Common part: schema checks, pool, copies of the candidates."""

    def __init__(self, schema: Schema | None, random_seed: int, base_regressors, metric: str):
        if schema is None:
            raise ValueError("a schema is required (e.g. stream.get_schema())")
        if not isinstance(schema, Schema):
            raise TypeError(f"schema must be a fugaxml.stream.Schema, got {type(schema).__name__}")
        if not schema.is_regression():
            raise ValueError("the schema describes a classification problem; use the classifiers")
        if metric not in REGRESSION_METRICS:
            raise ValueError(f"unknown metric {metric!r}: use one of {REGRESSION_METRICS}")
        self.schema = schema
        self.random_seed = random_seed
        self.metric = metric
        self.base_regressors = base_regressors
        self._params = {}
        self._templates = build_regressor_pool(base_regressors, schema)
        self._names = unique_names(self._templates)
        self.native = self._build([m.native for m in self._templates])

    def _build(self, natives):
        raise NotImplementedError

    def _state(self) -> dict:
        return self.native.selector_state()

    @property
    def models(self) -> list:
        """Copies of all candidates with their current state."""
        return [snapshot(t, self.native.selector_model(i)) for i, t in enumerate(self._templates)]

    @property
    def best_model(self):
        """Copy of the current best candidate."""
        i = self._best_index()
        return snapshot(self._templates[i], self.native.selector_model(i))

    def _best_index(self) -> int:
        return self._state()["best_index"]

    def __str__(self) -> str:
        return type(self).__name__


class SuccessiveHalvingRegressor(_AutoMLRegressor):
    """Successive halving (Jamieson & Talwalkar 2016) over regressors, with
    the rules of `SuccessiveHalvingClassifier`: all active candidates predict
    then learn on each instance; at the end of each rung the worse
    `1 - 1/eta` are discarded by their prequential `metric`; predictions come
    from the candidate whose metric most recently became the best."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        base_regressors: list | None = None,
        max_instances: int | None = None,
        budget: int | None = None,
        eta: float = 2.0,
        min_models: int = 1,
        metric: str = "rmse",
        number_of_jobs: int | None = None,
    ):
        self.max_instances, self._budget_arg, self.eta = max_instances, budget, float(eta)
        self.min_models, self.number_of_jobs = int(min_models), number_of_jobs
        super().__init__(schema, random_seed, base_regressors, metric)

    def _build(self, natives):
        return _core.Regressor.successive_halving(
            natives, max_instances=self.max_instances, budget=self._budget_arg, eta=self.eta,
            min_models=self.min_models, n_jobs=_jobs(self.number_of_jobs), metric=self.metric,
        )

    @property
    def budget(self) -> int:
        return self._state()["budget"]

    def get_model_info(self) -> dict[str, Any]:
        """The state of the selection as a dict: models still active and in total, the current rung, the
        budget (total, used and left), the best model's index and score, the score of every model under
        `metric`, and the best active models (at most five)."""
        st = self._state()
        rank, s, score = st["rankings"], st["active_models"], st["scores"]
        return {
            "active_models": s,
            "total_models": st["n_models"],
            "current_rung": st["current_rung"],
            "total_budget": st["budget"],
            "budget_used": st["budget_used"],
            "budget_left": st["budget"] - st["budget_used"],
            "iterations_in_current_rung": st["iterations"],
            "best_model_index": st["best_index"],
            "metric": self.metric,
            "model_performances": dict(zip(self._names, score)),
            "best_model_score": score[st["best_index"]],
            "top_models": [{"model": self._names[i], self.metric: score[i]} for i in rank[: min(5, s)]],
        }


class _Owner:
    """Lets an `EpsilonGreedy` policy read the regressor's state."""

    def __init__(self, reg):
        self._reg = reg

    @property
    def native(self):
        return self

    def state(self):
        return self._reg.native.selector_state()


class BanditRegressor(_AutoMLRegressor):
    """Epsilon-greedy bandit over regressors, with the rules of
    `BanditClassifier` (burn-in counted in rounds, seeded). The reward of a
    pull is the arm's prequential metric as "higher is better" (-RMSE, -MAE
    or R²); predictions come from the pulled arm with the best mean reward."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        base_regressors: list | None = None,
        metric: str = "rmse",
        policy: EpsilonGreedy | None = None,
    ):
        if policy is not None and not isinstance(policy, EpsilonGreedy):
            raise NotImplementedError("only the EpsilonGreedy policy is implemented")
        self.policy = policy if policy is not None else EpsilonGreedy(epsilon=0.1, burn_in=100)
        super().__init__(schema, random_seed, base_regressors, metric)
        self.policy.initialize(len(self._templates), random_seed)
        self.policy._owner = _Owner(self)

    def _build(self, natives):
        return _core.Regressor.bandit(
            natives, epsilon=float(self.policy.epsilon), burn_in=int(self.policy.burn_in),
            seed=max(int(self.random_seed), 0), metric=self.metric,
        )

    def _best_index(self) -> int:
        return self._state()["best_arm"]

    def get_model_info(self) -> dict[str, Any]:
        """The state of the bandit as a dict: number of models, index of the best arm, `metric`, the score
        and the number of pulls of every model, and the total of pulls."""
        st = self._state()
        score = st["scores"]
        return {
            "total_models": st["n_models"],
            "best_model_index": st["best_arm"],
            "metric": self.metric,
            "model_performances": dict(zip(self._names, score)),
            "arm_counts": dict(zip(self._names, st["counts"])),
            "total_pulls": st["total_pulls"],
        }


class AdaptiveModelSelectionRegressor(_AutoMLRegressor):
    """Regression form of `AdaptiveModelSelectionClassifier`: every candidate
    predicts and learns on every instance; a policy (window, m) predicts with
    the candidate with the best `metric` over its drift-aware sliding window,
    or (m > 1) the mean of the m best weighted by inverse MSE / MAE (R²: by
    R² clamped at 0); the selector uses the policy with the best `metric`
    over the last `max(window_size)` instances. The ADWIN watches the selector's normalised
    absolute error |e| / (|e| + r), r = fading mean (0.999) of past |e|."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        base_regressors: list | None = None,
        window_size=DEFAULT_WINDOWS,
        top_m=DEFAULT_TOP_M,
        metric: str = "rmse",
        drift_delta: float | None = 0.002,
        min_window: int = 50,
        reset_worst: int = 0,
        number_of_jobs: int | None = None,
    ):
        self._windows, self._tops = _check_common(window_size, top_m, drift_delta, min_window, reset_worst)
        self.window_size, self.top_m = window_size, top_m
        self.drift_delta = None if drift_delta is None else float(drift_delta)
        self.min_window, self.reset_worst, self.number_of_jobs = int(min_window), int(reset_worst), number_of_jobs
        super().__init__(schema, random_seed, base_regressors, metric)

    def _build(self, natives):
        return _core.Regressor.adaptive_selection(
            natives, window_size=self._windows, top_m=self._tops, metric=self.metric,
            drift_delta=self.drift_delta, min_window=self.min_window, reset_worst=self.reset_worst,
            n_jobs=_jobs(self.number_of_jobs),
        )

    def get_model_info(self) -> dict[str, Any]:
        """The state of the selector as a dict: the best model (index and name), the score under `metric`
        and the RMSE of every model, the best five, the drifts found and the resets made, the instances seen,
        and the window policies with their scores and the one chosen."""
        st = self._state()
        rank = st["ranking"]
        return {
            "total_models": st["n_models"],
            "best_model_index": st["best_index"],
            "best_model": self._names[st["best_index"]],
            "metric": self.metric,
            "horizon": st["horizon"],
            "model_performances": dict(zip(self._names, st["scores"])),
            "model_rmse": dict(zip(self._names, st["rmses"])),
            "top_models": [{"model": self._names[i], self.metric: st["scores"][i]} for i in rank[: min(5, len(rank))]],
            "n_drifts": st["n_drifts"],
            "drift_points": st["drift_points"],
            "n_resets": st["n_resets"],
            "instances_seen": st["seen"],
            "policies": [tuple(p) for p in st["policies"]],
            "policy_scores": st["policy_scores"],
            "chosen_policy": tuple(st["policies"][st["chosen_policy"]]),
        }

"""Successive halving model selection (`capymoa.automl.SuccessiveHalvingClassifier`).

Ported from CapyMOA 0.15.1 (`capymoa/automl/_successive_halving_classifier.py`,
BSD-3-Clause, Copyright (c) the CapyMOA developers). The algorithm is
unchanged; the racing loop runs in Rust (`fugaxml._core.SuccessiveHalving`)
over copies of the candidate models.
"""

from __future__ import annotations

from typing import Any

from .. import _core
from ..classifier import Classifier, _jobs
from ..stream import Schema
from ._utils import build_pool, snapshot, unique_names


from ._bandit_classifier import SELECTION_METRICS  # noqa: E402

class SuccessiveHalvingClassifier(Classifier):
    """Successive Halving Classifier for model selection in streaming scenarios.

    Applies *Successive Halving* (Jamieson & Talwalkar, AISTATS 2016): all
    candidates are tested then trained on each instance; at the end of each
    rung the worst half (`1 - 1/eta`) is discarded and the remaining budget
    is spread over the remaining rungs. Predictions come from the best model.

    The candidates are copies of `base_classifiers` (classes are
    instantiated with `schema`); `best_model` and `active_models` return
    copies of the trained candidates. `number_of_jobs` (fugaxml only:
    None/1 = one thread, -1 = all cores) trains the active candidates in
    parallel; results do not depend on it. `verbose` prints the rung reports
    when the classifier is trained instance by instance (`train`).
    """

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        base_classifiers: list | None = None,
        config_file: str | None = None,
        max_instances: int | None = None,
        budget: int | None = None,
        eta: float = 2.0,
        min_models: int = 1,
        evaluation_metric: str = "accuracy",
        verbose: bool = False,
        number_of_jobs: int | None = None,
    ):
        if evaluation_metric not in SELECTION_METRICS:
            raise ValueError(f"unknown evaluation_metric {evaluation_metric!r}: use one of {SELECTION_METRICS}")
        self.config_file = config_file
        self.base_classifiers = base_classifiers
        self.max_instances = max_instances
        self.eta = eta
        self.min_models = min_models
        self.evaluation_metric = evaluation_metric
        self.verbose = verbose
        self.number_of_jobs = number_of_jobs
        self._budget_arg = budget
        super().__init__(schema, random_seed)
        if self.verbose:
            if max_instances is not None:
                print(f"Budget automatically calculated: {self.budget} total updates")
                print(f"Formula: (2 * {self._n} models * {self.max_instances} instances) / {self.eta}")
            elif budget is None:
                print(f"Using default budget: {self.budget}")

    def _build(self):
        self._templates = build_pool(self.base_classifiers, self.config_file, self.schema, self.verbose)
        self._names = unique_names(self._templates)
        self._n = len(self._templates)
        return _core.SuccessiveHalving(
            [m.native for m in self._templates],
            max_instances=self.max_instances,
            budget=self._budget_arg,
            eta=float(self.eta),
            min_models=int(self.min_models),
            n_jobs=_jobs(self.number_of_jobs),
            metric=self.evaluation_metric,
        )

    # -- state --------------------------------------------------------------
    @property
    def budget(self) -> int:
        return self.native.state()["budget"]

    @property
    def active_models(self) -> list:
        """Copies of all candidates (active or discarded) with their current state."""
        return [snapshot(t, self.native.model(i)) for i, t in enumerate(self._templates)]

    @property
    def best_model(self):
        """Copy of the current best model."""
        i = self.native.state()["best_index"]
        return snapshot(self._templates[i], self.native.model(i))

    def train(self, instance):
        """Train on one labelled instance. With `verbose`, reports when this instance ends a rung."""
        before = self.native.state()["current_rung"] if self.verbose else None
        super().train(instance)
        if self.verbose and self.native.state()["current_rung"] != before:
            self._report_rung()

    def _report_rung(self):
        st = self.native.state()
        score, rank = st["scores"], st["rankings"]
        print(
            "\t".join(
                (
                    f"[Rung {st['current_rung']}]",
                    f"{st['active_models']} models left",
                    f"{st['instances_per_rung']} instances per model",
                    f"budget used: {st['budget_used']}",
                    f"budget left: {st['budget'] - st['budget_used']}",
                    f"best {self.evaluation_metric}: {score[rank[0]]:.4f}",
                )
            )
        )

    def __str__(self):
        return "SuccessiveHalvingClassifier"

    def get_model_info(self) -> dict[str, Any]:
        """Information about the current state of the classifier (CapyMOA's keys).

        Unlike CapyMOA, `model_performances` keeps one entry per candidate
        (CapyMOA keys it by `str(model)`, which collapses configurations of
        the same class)."""
        st = self.native.state()
        acc, score, rank, s = st["accuracies"], st["scores"], st["rankings"], st["active_models"]
        top = [{"model": self._names[i], self.evaluation_metric: score[i]} for i in rank[: min(5, s)]]
        return {
            "active_models": s,
            "total_models": st["n_models"],
            "current_rung": st["current_rung"],
            "max_instances": self.max_instances,
            "total_budget": st["budget"],
            "budget_used": st["budget_used"],
            "budget_left": st["budget"] - st["budget_used"],
            "iterations_in_current_rung": st["iterations"],
            "best_model_index": st["best_index"],
            "metric": self.evaluation_metric,
            "model_performances": dict(zip(self._names, score)),
            "best_model_accuracy": acc[st["best_index"]],
            "best_model_score": score[st["best_index"]],
            "top_models": top,
        }

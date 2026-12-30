"""Bandit model selection (`capymoa.automl.BanditClassifier`, `EpsilonGreedy`).

Ported from CapyMOA 0.15.1 (`capymoa/automl/_bandit_classifier.py`,
BSD-3-Clause, Copyright (c) the CapyMOA developers). The selection loop runs
in Rust (`fugaxml._core.BanditClassifier`). Two defects are fixed (see
docs/DECISIONS.md):

* `burn_in` is a number of rounds (training calls), as documented; CapyMOA
  counts pulls, so with 75 models and `burn_in=150` its burn-in lasted two
  instances.
* exploration uses a generator seeded with `random_seed`; CapyMOA used
  Python's global `random`, so runs were not reproducible.
"""

from __future__ import annotations

import random
from typing import Any

from .. import _core
from ..classifier import Classifier
from ..stream import Schema
from ._utils import build_pool, snapshot, unique_names


#: Names accepted as selection metric (macro averages for F1, precision, recall).
SELECTION_METRICS = ("accuracy", "kappa", "kappa_t", "kappa_m", "f1_score", "precision", "recall")

class EpsilonGreedy:
    """Epsilon-Greedy bandit policy for model selection.

    Selects the best model with probability ``1 - epsilon`` and a random one
    with probability ``epsilon``. During the first ``burn_in`` rounds every
    model is trained.

    Used by `BanditClassifier`, which runs the policy in Rust; once attached,
    `arm_rewards`, `arm_counts`, `total_pulls` and `get_arm_stats()` report the
    classifier's state. The methods below also work standalone.
    """

    def __init__(self, epsilon: float = 0.1, burn_in: int = 100):
        self.epsilon = epsilon
        self.burn_in = burn_in
        self._owner = None
        self.initialize(0)

    def initialize(self, n_arms, seed: int | None = None):
        """Initialize the policy with a given number of arms."""
        self.n_arms = n_arms
        self._rewards = [0.0] * n_arms
        self._counts = [0] * n_arms
        self._total_pulls = 0
        self.rounds = 0
        self._random = random.Random(seed)

    def _state(self):
        return None if self._owner is None else self._owner.native.state()

    @property
    def arm_rewards(self) -> list:
        st = self._state()
        return list(st["rewards"]) if st else self._rewards

    @property
    def arm_counts(self) -> list:
        st = self._state()
        return list(st["counts"]) if st else self._counts

    @property
    def total_pulls(self) -> int:
        st = self._state()
        return st["total_pulls"] if st else self._total_pulls

    def get_best_arm_idx(self, available_arms):
        """Of `available_arms`, the arm with the highest mean reward so far (an arm never pulled has mean 0)."""
        rewards, counts = self.arm_rewards, self.arm_counts
        return max(available_arms, key=lambda arm: rewards[arm] / max(1, counts[arm]))

    def pull(self, available_arms):
        """Arms to pull this round (standalone use)."""
        available_arms = list(available_arms)
        in_burn_in = self.rounds < self.burn_in
        self.rounds += 1
        if in_burn_in:
            return available_arms
        if self._random.random() < self.epsilon:
            return [self._random.choice(available_arms)]
        return [self.get_best_arm_idx(available_arms)]

    def update(self, arm, reward):
        """Record the reward of a pulled arm (standalone use)."""
        self._rewards[arm] += reward
        self._counts[arm] += 1
        self._total_pulls += 1

    def get_arm_stats(self):
        """A dict with the lists "rewards" (sum per arm), "counts" (pulls per arm) and "means" (reward per pull)."""
        rewards, counts = self.arm_rewards, self.arm_counts
        return {
            "rewards": list(rewards),
            "counts": list(counts),
            "means": [r / max(1, c) for r, c in zip(rewards, counts)],
        }


class BanditClassifier(Classifier):
    """Bandit-based model selection for streaming classification.

    Each candidate is an arm; at each training step the policy chooses the
    arm(s) to train; the reward is the arm's cumulative accuracy after the
    pull, and predictions come from the arm with the best mean reward
    (Robbins 1952). The candidates are copies of `base_classifiers`;
    `best_model` returns a copy of the current best one. `verbose` prints the
    construction messages.
    """

    def __init__(
        self,
        schema: Schema = None,
        random_seed: int = 1,
        base_classifiers: list | None = None,
        config_file: str | None = None,
        metric: str = "accuracy",
        policy: EpsilonGreedy = None,
        verbose: bool = False,
    ):
        if metric not in SELECTION_METRICS:
            raise ValueError(f"unknown metric {metric!r}: use one of {SELECTION_METRICS}")
        if policy is not None and not isinstance(policy, EpsilonGreedy):
            raise NotImplementedError("only the EpsilonGreedy policy is implemented")
        self.config_file = config_file
        self.base_classifiers = base_classifiers
        self.metric = metric
        self.policy = policy if policy is not None else EpsilonGreedy(epsilon=0.1, burn_in=100)
        self.verbose = verbose
        super().__init__(schema, random_seed)

    def _build(self):
        self._templates = build_pool(self.base_classifiers, self.config_file, self.schema, self.verbose)
        self._names = unique_names(self._templates)
        native = _core.BanditClassifier(
            [m.native for m in self._templates],
            epsilon=float(self.policy.epsilon),
            burn_in=int(self.policy.burn_in),
            seed=max(int(self.random_seed), 0),
            metric=self.metric,
        )
        self.policy.initialize(len(self._templates), self.random_seed)
        self.policy._owner = self
        return native

    @property
    def active_models(self) -> list:
        """Copies of all candidates with their current state."""
        return [snapshot(t, self.native.model(i)) for i, t in enumerate(self._templates)]

    @property
    def best_model(self):
        """Copy of the current best model (best mean reward)."""
        i = self.native.state()["best_arm"]
        return snapshot(self._templates[i], self.native.model(i))

    def __str__(self):
        return "BanditClassifier"

    def get_model_info(self) -> dict[str, Any]:
        """Information about the current state (CapyMOA's keys; one
        `model_performances` entry per candidate). Performances are in the
        selection metric (`metric`, percent); `best_model_accuracy` is the
        accuracy of the best model whatever the metric."""
        st = self.native.state()
        acc, score = st["accuracies"], st["scores"]
        perf = dict(sorted(zip(self._names, score), key=lambda kv: kv[1], reverse=True))
        top = [{"model": k, self.metric: v} for k, v in list(perf.items())[: min(5, len(score))]]
        return {
            "total_models": st["n_models"],
            "best_model_index": st["best_index"],
            "metric": self.metric,
            "model_performances": perf,
            "best_model_accuracy": acc[st["best_index"]],
            "best_model_score": score[st["best_index"]],
            "top_models": top,
        }

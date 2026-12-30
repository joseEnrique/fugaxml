"""Anomaly detectors with CapyMOA's interface (`train`, `score_instance`).

Scores are higher for more anomalous instances. Detectors are unsupervised:
they never use the label of an instance.
"""
from __future__ import annotations

from . import _core
from .classifier import _jobs
from .core import Instance
from .stream import Schema


class AnomalyDetector:
    """Base class: `train(instance)`, `score_instance(instance)`, `predict(instance)`."""

    def __init__(self, schema: Schema | None, random_seed: int = 1):
        if schema is None:
            raise ValueError("a schema is required (e.g. stream.get_schema())")
        if not isinstance(schema, Schema):
            raise TypeError(f"schema must be a fugaxml.stream.Schema, got {type(schema).__name__}")
        self.schema = schema
        self.random_seed = random_seed

    def train(self, instance: Instance) -> None:
        """Update the detector with the features of one instance (the label is not used)."""
        self.native.learn_one(instance.x)

    def score_instance(self, instance: Instance) -> float:
        """Anomaly score of one instance, without learning from it (higher = more anomalous)."""
        return self.native.score_one(instance.x)

    def score_then_train(self, instance: Instance) -> float:
        """The score of `instance`, then learning from it: the same as
        `score_instance` followed by `train`, in one call that shares the
        work the two have in common."""
        return self.native.score_then_learn_one(instance.x)

    def predict(self, instance: Instance) -> int:
        """1 (anomaly) when the score exceeds 0.5, else 0."""
        return int(self.score_instance(instance) > 0.5)

    def __or__(self, other):
        """`detector | calibrator | threshold`: a pipeline (`fugaxml.alerts`)."""
        from .alerts import AnomalyPipeline
        return AnomalyPipeline(self, other)

    def __str__(self) -> str:
        return type(self).__name__


class HalfSpaceTrees(AnomalyDetector):
    """Half-Space Trees (`capymoa.anomaly.HalfSpaceTrees`). Features are
    expected in [0, 1]; the score is 0.5 during the first window.

    Two differences from MOA's implementation, on purpose (see
    docs/DECISIONS.md): MOA counts the class attribute as one more dimension
    (its trees can split on the true label of the instance being scored),
    which this class never does; and MOA builds the trees with a bound that
    leaks between subtrees, while here every subtree inherits the work space
    of its parent, as in the paper.
    """

    def __init__(
        self,
        schema: Schema | None = None,
        CLI: str | None = None,
        random_seed: int = 1,
        window_size: int = 250,
        number_of_trees: int = 25,
        max_depth: int = 15,
        anomaly_threshold: float = 0.5,
        size_limit: float = 0.1,
    ):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        super().__init__(schema, random_seed)
        self.window_size, self.number_of_trees, self.max_depth = int(window_size), int(number_of_trees), int(max_depth)
        self.anomaly_threshold, self.size_limit = float(anomaly_threshold), float(size_limit)
        self.native = _core.HalfSpaceTrees(
            schema.get_num_attributes(), window_size=self.window_size, n_trees=self.number_of_trees,
            max_depth=self.max_depth, anomaly_threshold=self.anomaly_threshold, size_limit=self.size_limit,
            seed=max(int(random_seed), 0),
        )

    def __str__(self) -> str:
        return "HalfSpaceTrees"


def _seed(seed) -> int:
    """CapyMOA lets some detectors run unseeded (`seed=None`); here that means seed 1,
    so that results are always reproducible."""
    return 1 if seed is None else max(int(seed), 0)


class _Native(AnomalyDetector):
    """Detectors backed by `fugaxml.AnomalyDetector(kind, ...)`."""

    _predict: str = "unsupported"

    def _build(self, schema, seed, kind: str, number_of_jobs: int | None = None, **params) -> None:
        super().__init__(schema, seed)
        self.native = _core.AnomalyDetector(kind, schema.get_num_attributes(), seed=_seed(seed), **params)
        self.number_of_jobs = number_of_jobs
        self.native.set_jobs(_jobs(number_of_jobs))

    def __setstate__(self, state) -> None:
        # The threads are not saved with the model: ask for them again.
        self.__dict__.update(state)
        self.native.set_jobs(_jobs(state.get("number_of_jobs")))

    def predict(self, instance: Instance):
        """Raises NotImplementedError: these detectors only score (use `score_instance`)."""
        # As in CapyMOA: these detectors only score.
        raise NotImplementedError(f"{type(self).__name__} does not implement predict. Use score_instance instead.")


class OnlineIsolationForest(_Native):
    """Online Isolation Forest (`capymoa.anomaly.OnlineIsolationForest`).

    Scores are in (0, 1], and 1.0 until the trees have their first split
    (more than `max_leaf_samples` instances). `window_size=None` (or 0)
    disables forgetting. Runs on one thread: `n_jobs` other than 1 is not
    supported. `predict` returns None, as in CapyMOA.
    """

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        num_trees: int = 32,
        max_leaf_samples: int = 32,
        growth_criterion: str = "adaptive",
        subsample: float = 1.0,
        window_size: int | None = 2048,
        branching_factor: int = 2,
        split: str = "axisparallel",
        n_jobs: int = 1,
    ):
        if split != "axisparallel":
            raise ValueError(f"Bad split {split}")
        if n_jobs != 1:
            raise NotImplementedError("n_jobs other than 1 is not supported (the detector runs on one thread)")
        self.num_trees, self.max_leaf_samples, self.growth_criterion = int(num_trees), int(max_leaf_samples), growth_criterion
        self.subsample, self.window_size, self.branching_factor = float(subsample), window_size, int(branching_factor)
        self.split, self.n_jobs = split, n_jobs
        self._build(
            schema, random_seed, "online_isolation_forest", num_trees=self.num_trees, max_leaf_samples=self.max_leaf_samples,
            growth_criterion=growth_criterion, subsample=self.subsample, window_size=int(window_size or 0),
            branching_factor=self.branching_factor,
        )

    def predict(self, instance: Instance):
        """Always None: this detector only scores (use `score_instance`)."""
        return None

    def __str__(self) -> str:
        return "Online Isolation Forest"


class StreamingIsolationForest(_Native):
    """Streaming Isolation Forest (`capymoa.anomaly.StreamingIsolationForest`).
    Scores in (0, 1); 0.5 until `window_size` instances have been seen.
    `seed=None` means seed 1 (CapyMOA then seeds from the system clock).

    `number_of_jobs` (as in the ensembles: None or 1 = one thread, -1 = all
    cores) is used by the block routes (`fugaxml.evaluation`); the scores
    do not depend on it."""

    def __init__(
        self, schema: Schema, window_size: int = 256, n_trees: int = 100, height: int | None = None, seed: int | None = None,
        number_of_jobs: int | None = None,
    ):
        self.window_size, self.n_trees = int(window_size), int(n_trees)
        self.height_limit = int(height) if height else None
        self._build(
            schema, seed, "streaming_isolation_forest", number_of_jobs,
            window_size=self.window_size, n_trees=self.n_trees, height=self.height_limit,
        )


class RSHash(_Native):
    """RS-Hash with a sliding window (`capymoa.anomaly.RSHash`). Scores are in
    [-log2(s + 1), 0], higher = more anomalous, and 0.0 until `s` instances
    have been seen. The default parameters need 48 MB (`m * w * p` counters)."""

    def __init__(self, schema: Schema, m: int = 300, s: int = 1000, w: int = 4, p: int = 10_000, seed: int = 42):
        self.m, self.s, self.w, self.p = int(m), int(s), int(w), int(p)
        self._build(schema, seed, "rs_hash", m=self.m, s=self.s, w=self.w, p=self.p)


class Loda(_Native):
    """Loda (`capymoa.anomaly.Loda`). Scores are average negative
    log-likelihoods (>= 0, unbounded), and 0.0 during the first window."""

    def __init__(
        self, schema: Schema, n_projections: int = 100, window_size: int = 256, max_bins: str | int = "auto", random_state: int = 42
    ):
        if isinstance(max_bins, str) and max_bins != "auto":
            raise ValueError(f"max_bins must be 'auto' or an integer, got {max_bins!r}")
        self.n_projections, self.window_size, self.max_bins, self.random_state = int(n_projections), int(window_size), max_bins, random_state
        self._build(
            schema, random_state, "loda", n_projections=self.n_projections, window_size=self.window_size,
            max_bins=None if max_bins == "auto" else int(max_bins),
        )


class RobustRandomCutForest(_Native):
    """Robust Random Cut Forest (`capymoa.anomaly.RobustRandomCutForest`).
    The score is the average collusive displacement (>= 0, up to
    `tree_size`), and 0.5 before any training. Unlike CapyMOA's, scoring
    does not modify the model (see docs/DECISIONS.md). `predict` returns
    None, as in CapyMOA.

    `number_of_jobs` (as in the ensembles: None or 1 = one thread, -1 = all
    cores) is used by the block routes (`fugaxml.evaluation`); the scores
    do not depend on it."""

    def __init__(
        self, schema: Schema, tree_size: int = 1000, n_trees: int = 100, random_state: int | None = 42,
        number_of_jobs: int | None = None,
    ):
        self.tree_size, self.n_trees = int(tree_size), int(n_trees)
        self._build(schema, random_state, "robust_random_cut_forest", number_of_jobs, tree_size=self.tree_size, n_trees=self.n_trees)

    def predict(self, instance: Instance):
        """Always None: this detector only scores (use `score_instance`)."""
        return None


class StreamRHF(_Native):
    """StreamRHF (`capymoa.anomaly.StreamRHF`). Scores in [0, 1].

    Two defects of CapyMOA's implementation are not reproduced: it recomputes the kurtosis from the incoming
    instance alone (so the split feature is always "revised" to the last
    one), and it inserts twice the instance that completes a window. Also,
    CapyMOA's `predict` is inverted (0 when the score is above 0.5); here
    `predict` returns 1 (anomaly) when the score is above 0.5.

    `number_of_jobs` (as in the ensembles: None or 1 = one thread, -1 = all
    cores) is used by the block routes (`fugaxml.evaluation`); the scores
    do not depend on it."""

    def __init__(
        self, schema: Schema, max_height: int = 5, num_trees: int = 100, window_size: int = 20, random_seed: int = 0,
        number_of_jobs: int | None = None,
    ):
        self.max_height, self.num_trees, self.window_size = int(max_height), int(num_trees), int(window_size)
        self._build(
            schema, random_seed, "stream_rhf", number_of_jobs,
            max_height=self.max_height, num_trees=self.num_trees, window_size=self.window_size,
        )

    def predict(self, instance: Instance) -> int:
        """1 if the score of the instance is above 0.5, otherwise 0."""
        return int(self.score_instance(instance) > 0.5)

    def __str__(self) -> str:
        return "StreamRHF Anomaly Detector"


class IForestASD(_Native):
    """iForestASD (`capymoa.anomaly.IForestASD`): an Isolation Forest rebuilt
    every `window_size` instances. Scores in (0, 1); 0.5 during the first
    window. `random_state=None` means seed 1. Unlike CapyMOA, the generator
    is not re-seeded at every rebuild (see docs/DECISIONS.md)."""

    def __init__(
        self, schema: Schema, window_size: int = 2048, n_trees: int = 100, sample_size: int = 256, height_limit: int | None = None,
        random_state: int | None = None,
    ):
        self.window_size, self.n_trees, self.sample_size = int(window_size), int(n_trees), int(sample_size)
        self.height_limit, self.random_state = height_limit, random_state
        self._build(
            schema, random_state, "iforest_asd", window_size=self.window_size, n_trees=self.n_trees, sample_size=self.sample_size,
            height=None if height_limit is None else int(height_limit),
        )


class AdaptiveIsolationForest(_Native):
    """Adaptive Isolation Forest (`capymoa.anomaly.AdaptiveIsolationForest`).
    Scores in (0, 1); 0.5 during the first window. `seed=None` means seed 1,
    as in CapyMOA."""

    def __init__(
        self, schema: Schema, window_size: int = 256, n_trees: int = 100, height: int | None = None, seed: int | None = None,
        m_trees: int = 10, weights: float = 0.5,
    ):
        self.window_size, self.n_trees, self.m_trees, self.weights = int(window_size), int(n_trees), int(m_trees), float(weights)
        self.height_limit = int(height) if height else None
        self._build(
            schema, seed, "adaptive_isolation_forest", window_size=self.window_size, n_trees=self.n_trees, height=self.height_limit,
            m_trees=self.m_trees, weights=self.weights,
        )


__all__ = [
    "AdaptiveIsolationForest",
    "AnomalyDetector",
    "HalfSpaceTrees",
    "IForestASD",
    "Loda",
    "OnlineIsolationForest",
    "RSHash",
    "RobustRandomCutForest",
    "StreamRHF",
    "StreamingIsolationForest",
]

"""Classifiers with CapyMOA's constructors and methods.

Each class wraps the corresponding native model (`learner.native`), so the
same object works instance by instance (`train`, `predict`,
`predict_proba`) and in the fast array paths (`prequential_evaluation`).

Defaults are CapyMOA's, which for `HoeffdingTree` differ from MOA's
(`confidence=1e-3`, pre-pruning disabled, `stop_mem_management=True`).
"""
from __future__ import annotations

import numpy as np

from . import _core
from .core import Instance
from .stream import Schema

_LEAF = {
    0: "mc", "MajorityClass": "mc", "mc": "mc",
    1: "nb", "NaiveBayes": "nb", "nb": "nb",
    2: "nba", "NaiveBayesAdaptive": "nba", "nba": "nba",
}
_CRITERION = {
    "InfoGainSplitCriterion": "info_gain", "info_gain": "info_gain",
    "GiniSplitCriterion": "gini", "gini": "gini",
}


def _require_schema(schema: Schema | None) -> Schema:
    if schema is None:
        raise ValueError("a schema is required (e.g. stream.get_schema())")
    if not isinstance(schema, Schema):
        raise TypeError(f"schema must be a fugaxml.stream.Schema, got {type(schema).__name__}")
    return schema


def _jobs(number_of_jobs: int | None) -> int:
    """CapyMOA: None/0/1 = single thread, -1 = all cores, n = n threads."""
    if number_of_jobs in (None, 0, 1):
        return 1
    if number_of_jobs == -1:
        return 0  # native convention for "all cores"
    if number_of_jobs < -1:
        raise ValueError(f"invalid number_of_jobs: {number_of_jobs}")
    return int(number_of_jobs)


class Classifier:
    """Base class: `train(instance)`, `predict(instance)`, `predict_proba(instance)`."""

    def __init__(self, schema: Schema | None, random_seed: int = 1):
        self.schema = _require_schema(schema)
        self.random_seed = random_seed
        self.native: _core.Classifier = self._build()

    def _build(self) -> _core.Classifier:
        raise NotImplementedError

    def _dims(self) -> tuple[int, int, list[int] | None]:
        s = self.schema
        cat = s.categorical
        return s.get_num_attributes(), s.get_num_classes(), (cat if any(cat) else None)

    # -- CapyMOA API ------------------------------------------------------
    def train(self, instance: Instance) -> None:
        """Update the model with one labelled instance (its features and its class index)."""
        self.native.learn_one(instance.x, instance.y_index)

    def predict(self, instance: Instance) -> int | None:
        """Predicted class index, or None when the model casts no vote
        (e.g. before any training), as CapyMOA does."""
        votes = self.native.vote_one(instance.x)
        return None if votes is None else int(np.argmax(votes))

    def predict_proba(self, instance: Instance) -> np.ndarray | None:
        """Normalised class probabilities, or None when there is no vote."""
        return self.native.vote_one(instance.x)

    # -- extras -------------------------------------------------------------
    def save(self, path) -> None:
        """Save the whole learner (schema, parameters and model); load it
        back with `fugaxml.classifier.load`."""
        import pickle

        from ._checkpoint import writing

        with writing(path) as f:   # the file that was there stays whole if this is interrupted
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    def __str__(self) -> str:
        return type(self).__name__

    def __repr__(self) -> str:
        return f"{type(self).__name__}(schema={self.schema.dataset_name!r})"


def load(path) -> Classifier:
    """Load a learner written by `Classifier.save`. Uses pickle: only load
    files you trust."""
    import pickle

    with open(path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, Classifier):
        raise TypeError(f"{path} does not contain a fugaxml classifier")
    return obj


class NaiveBayes(Classifier):
    def __init__(self, schema: Schema | None = None, random_seed: int = 0):
        super().__init__(schema, random_seed)

    def _build(self):
        nf, k, cat = self._dims()
        return _core.NaiveBayes(nf, k, cat)


class HoeffdingTree(Classifier):
    """Hoeffding Tree with `capymoa.classifier.HoeffdingTree`'s signature.

    Two parameters are specific to fugaxml (see docs/DECISIONS.md):

    * `nb_zero_fallback`: set it to False to reproduce MOA's behaviour when
      every class has zero likelihood in a Naive Bayes leaf.
    * `missing_split`: what happens when the feature tested by a split node is
      missing. "weighted" (default) averages the predictions of all branches
      and trains the heaviest one, "most_common" follows the heaviest branch,
      "stop" is MOA (predict with the split node's class counts, do not train).
    """

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        grace_period: int = 200,
        split_criterion: str = "InfoGainSplitCriterion",
        confidence: float = 1e-3,
        tie_threshold: float = 0.05,
        leaf_prediction: int | str = "NaiveBayesAdaptive",
        nb_threshold: int = 0,
        numeric_attribute_observer: str = "GaussianNumericAttributeClassObserver",
        binary_split: bool = False,
        max_byte_size: float = 33554433,
        memory_estimate_period: int = 1000000,
        stop_mem_management: bool = True,
        remove_poor_attrs: bool = False,
        disable_prepruning: bool = True,
        nb_zero_fallback: bool = True,
        missing_split: str = "weighted",
    ):
        if split_criterion not in _CRITERION:
            raise ValueError(f"unsupported split_criterion '{split_criterion}': use InfoGainSplitCriterion or GiniSplitCriterion")
        if leaf_prediction not in _LEAF:
            raise ValueError(f"unsupported leaf_prediction '{leaf_prediction}': use MajorityClass, NaiveBayes or NaiveBayesAdaptive")
        if numeric_attribute_observer != "GaussianNumericAttributeClassObserver":
            raise NotImplementedError("only GaussianNumericAttributeClassObserver is implemented")
        if remove_poor_attrs:
            raise NotImplementedError("remove_poor_attrs is not implemented")
        self._tree_params = dict(
            grace_period=float(grace_period),
            split_confidence=float(confidence),
            tie_threshold=float(tie_threshold),
            split_criterion=_CRITERION[split_criterion],
            leaf_prediction=_LEAF[leaf_prediction],
            nb_threshold=float(nb_threshold),
            binary_splits=bool(binary_split),
            no_pre_prune=bool(disable_prepruning),
            max_bytes=int(max_byte_size),
            memory_estimate_period=int(memory_estimate_period),
            stop_mem_management=bool(stop_mem_management),
            nb_zero_fallback=bool(nb_zero_fallback),
            missing_split=str(missing_split),
        )
        super().__init__(schema, random_seed)

    def _build(self):
        nf, k, cat = self._dims()
        return _core.HoeffdingTree(nf, k, cat, seed=max(int(self.random_seed), 0), **self._tree_params)


#: MOA defaults of `HoeffdingTree` (base learner of `OzaBag` when none is given).
_MOA_TREE = dict(grace_period=200.0, split_confidence=1e-7, tie_threshold=0.05)
#: MOA defaults of `ARFHoeffdingTree -e 2000000 -g 50 -c 0.01`.
_ARF_TREE = dict(grace_period=50.0, split_confidence=0.01, tie_threshold=0.05, memory_estimate_period=2_000_000)


def _base_tree_params(base_learner, defaults: dict) -> tuple[str, dict]:
    if base_learner is None:
        return "hoeffding_tree", dict(defaults)
    if isinstance(base_learner, HoeffdingTree):
        return "hoeffding_tree", dict(base_learner._tree_params)
    if isinstance(base_learner, NaiveBayes):
        return "naive_bayes", {}
    raise NotImplementedError(
        f"base_learner must be a fugaxml HoeffdingTree or NaiveBayes, got {type(base_learner).__name__}"
    )


class OnlineBagging(Classifier):
    """Online Bagging (OzaBag) with `capymoa.classifier.OnlineBagging`'s signature."""

    def __init__(
        self,
        schema: Schema | None = None,
        CLI: str | None = None,
        random_seed: int = 1,
        base_learner: Classifier | None = None,
        ensemble_size: int = 100,
        minibatch_size: int | None = None,
        number_of_jobs: int | None = None,
    ):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        if minibatch_size is not None:
            raise NotImplementedError("minibatch_size is not supported (block evaluation is already parallel)")
        self._base, self._tree_params = _base_tree_params(base_learner, _MOA_TREE)
        self.ensemble_size = int(ensemble_size)
        self.number_of_jobs = number_of_jobs
        super().__init__(schema, random_seed)

    def _build(self):
        nf, k, cat = self._dims()
        return _core.OzaBag(
            nf, k, cat, n_models=self.ensemble_size, base=self._base, lambda_=1.0,
            n_jobs=_jobs(self.number_of_jobs), seed=int(self.random_seed), **self._tree_params,
        )


class AdaptiveRandomForestClassifier(Classifier):
    """Adaptive Random Forest with CapyMOA's signature.

    `max_features`: float in [0, 1] = fraction of the features, int = exact
    number, "sqrt" = sqrt(M) + 1, None = 60 %.
    Detector arguments accept `fugaxml.drift.detectors.ADWIN` instances.
    `nb_zero_fallback` (False: a leaf without usable Naive Bayes information
    abstains) and `missing_split` are fugaxml-specific options (see
    docs/DECISIONS.md and `HoeffdingTree`).
    """

    def __init__(
        self,
        schema: Schema | None = None,
        CLI: str | None = None,
        random_seed: int = 1,
        base_learner: Classifier | None = None,
        ensemble_size: int = 100,
        max_features: float | int | str | None = 0.6,
        lambda_param: float = 6.0,
        minibatch_size: int | None = None,
        number_of_jobs: int | None = 1,
        drift_detection_method=None,
        warning_detection_method=None,
        disable_weighted_vote: bool = False,
        disable_drift_detection: bool = False,
        disable_background_learner: bool = False,
        nb_zero_fallback: bool = False,
        missing_split: str = "weighted",
    ):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        if minibatch_size is not None:
            raise NotImplementedError("minibatch_size is not supported (block evaluation is already parallel)")
        base, params = _base_tree_params(base_learner, _ARF_TREE)
        if base != "hoeffding_tree":
            raise NotImplementedError("the base learner of ARF must be a HoeffdingTree")
        if base_learner is None:
            params["nb_zero_fallback"] = bool(nb_zero_fallback)
            params["missing_split"] = str(missing_split)
        if max_features is None:
            max_features = 0.6
        elif isinstance(max_features, bool) or not (
            max_features == "sqrt"
            or isinstance(max_features, int)
            or (isinstance(max_features, float) and 0.0 <= max_features <= 1.0)
        ):
            raise ValueError(
                "Invalid value for max_features. Valid options: float between 0.0 and 1.0 "
                "representing percentage, integer specifying exact number, or 'sqrt' for "
                "square root of total features."
            )

        def delta(detector, default):
            if detector is None:
                return default
            if hasattr(detector, "delta"):
                return float(detector.delta)
            raise NotImplementedError("only ADWIN detectors are supported for ARF")

        self._tree_params = params
        self._arf_params = dict(
            n_models=int(ensemble_size),
            max_features=max_features,
            lambda_=float(lambda_param),
            drift_delta=delta(drift_detection_method, 1e-3),
            warning_delta=delta(warning_detection_method, 1e-2),
            weighted_vote=not disable_weighted_vote,
            drift_detection=not disable_drift_detection,
            background_learner=not disable_background_learner,
            n_jobs=_jobs(number_of_jobs),
        )
        super().__init__(schema, random_seed)

    def _build(self):
        nf, k, cat = self._dims()
        return _core.AdaptiveRandomForest(nf, k, cat, seed=int(self.random_seed), **self._arf_params, **self._tree_params)


class StreamingRandomPatches(AdaptiveRandomForestClassifier):
    """Streaming Random Patches (`capymoa.classifier.StreamingRandomPatches`).

    Each tree learns from its own random subset of the features (60 % by
    default) with Poisson(6) weights, and is replaced by a background tree,
    with a new subset, when ADWIN detects a drift in its error (delta 1e-5,
    warning 1e-4). Only `training_method="RandomPatches"` is implemented.
    """

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        base_learner: Classifier | None = None,
        ensemble_size: int = 100,
        max_features: float | int | str | None = 0.6,
        training_method: str = "RandomPatches",
        lambda_param: float = 6.0,
        minibatch_size: int | None = None,
        number_of_jobs: int | None = None,
        drift_detection_method=None,
        warning_detection_method=None,
        disable_weighted_vote: bool = False,
        disable_drift_detection: bool = False,
        disable_background_learner: bool = False,
    ):
        if training_method != "RandomPatches":
            raise NotImplementedError("only training_method='RandomPatches' is implemented")

        class _Delta:
            def __init__(self, delta):
                self.delta = delta

        super().__init__(
            schema=schema, random_seed=max(int(random_seed), 0), base_learner=base_learner, ensemble_size=ensemble_size,
            max_features=max_features, lambda_param=lambda_param, minibatch_size=minibatch_size,
            number_of_jobs=number_of_jobs,
            drift_detection_method=drift_detection_method or _Delta(1e-5),
            warning_detection_method=warning_detection_method or _Delta(1e-4),
            disable_weighted_vote=disable_weighted_vote, disable_drift_detection=disable_drift_detection,
            disable_background_learner=disable_background_learner,
        )

    def _build(self):
        nf, k, cat = self._dims()
        return _core.AdaptiveRandomForest(
            nf, k, cat, seed=int(self.random_seed), subspace_per_tree=True, **self._arf_params, **self._tree_params,
        )


class SGDClassifier(Classifier):
    """Linear classifier trained by SGD (`capymoa.classifier.SGDClassifier`,
    i.e. scikit-learn's `SGDClassifier.partial_fit` one instance at a time).

    Implemented: the classification losses (`hinge`, `log_loss`,
    `modified_huber`, `squared_hinge`, `perceptron`), `penalty` "l2" or None,
    and the `optimal`, `constant` and `invscaling` learning rates.
    """

    def __init__(
        self,
        schema: Schema | None = None,
        loss: str = "hinge",
        penalty: str | None = "l2",
        alpha: float = 0.0001,
        l1_ratio: float = 0.15,
        fit_intercept: bool = True,
        epsilon: float = 0.1,
        n_jobs: int | None = None,
        learning_rate: str = "optimal",
        eta0: float = 0.01,
        random_seed: int | None = None,
    ):
        if loss not in ("hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"):
            raise NotImplementedError(f"loss '{loss}' is not implemented (only the classification losses are)")
        if penalty not in ("l2", None):
            raise NotImplementedError("only penalty='l2' or None is implemented")
        if learning_rate not in ("optimal", "constant", "invscaling"):
            raise ValueError("learning_rate must be 'optimal', 'constant' or 'invscaling'")
        self._params = dict(loss=loss, penalty=penalty, alpha=float(alpha), learning_rate=learning_rate,
                            eta0=float(eta0), fit_intercept=bool(fit_intercept))
        super().__init__(schema, random_seed or 0)

    def _build(self):
        return _core.LinearClassifier(*self._dims(), **self._params)


class PassiveAggressiveClassifier(Classifier):
    """Passive-Aggressive classifier (`capymoa.classifier.PassiveAggressiveClassifier`):
    `loss="hinge"` is PA-I, `"squared_hinge"` is PA-II; `max_step_size` is C."""

    def __init__(
        self,
        schema: Schema | None = None,
        max_step_size: float = 1.0,
        fit_intercept: bool = True,
        loss: str = "hinge",
        n_jobs: int | None = None,
        class_weight=None,
        average: bool = False,
        random_seed: int = 1,
    ):
        if loss not in ("hinge", "squared_hinge"):
            raise ValueError(f"Unknown loss {loss!r}, expected one of ['hinge', 'squared_hinge'].")
        if class_weight is not None or average:
            raise NotImplementedError("class_weight and average are not implemented")
        self._params = dict(loss="hinge", penalty=None, alpha=1.0, eta0=float(max_step_size),
                            learning_rate="pa1" if loss == "hinge" else "pa2", fit_intercept=bool(fit_intercept))
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.LinearClassifier(*self._dims(), **self._params)


class EFDT(Classifier):
    """Extremely Fast Decision Tree (`capymoa.classifier.EFDT`).

    Memory management (`max_byte_size`, `stop_mem_management`) and
    `remove_poor_attrs` are not implemented; pre-pruning is always disabled
    (CapyMOA's default)."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        grace_period: int = 200,
        min_samples_reevaluate: int = 200,
        split_criterion: str = "InfoGainSplitCriterion",
        confidence: float = 1e-3,
        tie_threshold: float = 0.05,
        leaf_prediction: int | str = "NaiveBayesAdaptive",
        nb_threshold: int = 0,
        numeric_attribute_observer: str = "GaussianNumericAttributeClassObserver",
        binary_split: bool = False,
        max_byte_size: float = 33554433,
        memory_estimate_period: int = 1000000,
        stop_mem_management: bool = True,
        remove_poor_attrs: bool = False,
        disable_prepruning: bool = True,
        nb_zero_fallback: bool = True,
    ):
        if split_criterion not in _CRITERION:
            raise ValueError(f"unsupported split_criterion '{split_criterion}'")
        if leaf_prediction not in _LEAF:
            raise ValueError(f"unsupported leaf_prediction '{leaf_prediction}'")
        if numeric_attribute_observer != "GaussianNumericAttributeClassObserver":
            raise NotImplementedError("only GaussianNumericAttributeClassObserver is implemented")
        if remove_poor_attrs or not disable_prepruning:
            raise NotImplementedError("remove_poor_attrs and pre-pruning are not implemented for EFDT")
        self._params = dict(
            grace_period=float(grace_period), min_samples_reevaluate=int(min_samples_reevaluate),
            split_confidence=float(confidence), tie_threshold=float(tie_threshold),
            split_criterion=_CRITERION[split_criterion], leaf_prediction=_LEAF[leaf_prediction],
            nb_threshold=float(nb_threshold), binary_splits=bool(binary_split), nb_zero_fallback=bool(nb_zero_fallback),
        )
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.EFDT(*self._dims(), **self._params)


class HoeffdingAdaptiveTree(Classifier):
    """Hoeffding Adaptive Tree (`capymoa.classifier.HoeffdingAdaptiveTree`).

    Memory management and `remove_poor_attrs` are not implemented. Leaves
    train with Poisson(1) weights, so results depend on `random_seed`."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        grace_period: int = 200,
        split_criterion: str = "InfoGainSplitCriterion",
        confidence: float = 1e-3,
        tie_threshold: float = 0.05,
        leaf_prediction: int | str = "NaiveBayesAdaptive",
        nb_threshold: int = 0,
        numeric_attribute_observer: str = "GaussianNumericAttributeClassObserver",
        binary_split: bool = False,
        max_byte_size: float = 33554433,
        memory_estimate_period: int = 1000000,
        stop_mem_management: bool = True,
        remove_poor_attrs: bool = False,
        disable_prepruning: bool = True,
        nb_zero_fallback: bool = True,
    ):
        if split_criterion not in _CRITERION:
            raise ValueError(f"unsupported split_criterion '{split_criterion}'")
        if leaf_prediction not in _LEAF:
            raise ValueError(f"unsupported leaf_prediction '{leaf_prediction}'")
        if numeric_attribute_observer != "GaussianNumericAttributeClassObserver":
            raise NotImplementedError("only GaussianNumericAttributeClassObserver is implemented")
        if remove_poor_attrs:
            raise NotImplementedError("remove_poor_attrs is not implemented")
        self._params = dict(
            grace_period=float(grace_period), split_confidence=float(confidence), tie_threshold=float(tie_threshold),
            split_criterion=_CRITERION[split_criterion], leaf_prediction=_LEAF[leaf_prediction],
            nb_threshold=float(nb_threshold), binary_splits=bool(binary_split), no_pre_prune=bool(disable_prepruning),
            nb_zero_fallback=bool(nb_zero_fallback),
        )
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.HoeffdingAdaptiveTree(*self._dims(), seed=max(int(self.random_seed), 0) + 1, **self._params)


class StochasticGradientTree(Classifier):
    """Stochastic Gradient Tree (`capymoa.classifier.StochasticGradientTree`;
    Gouk, Pfahringer & Frank, ACML 2019): a decision tree grown from the
    gradients and Hessians of the logistic (two classes) or softmax loss.

    Follows the paper, not MOA's implementation, whose defects it does not
    reproduce (one discretiser shared by all attributes, a wrong pooled
    variance; see `docs/DECISIONS.md`). Deterministic."""

    def __init__(
        self,
        schema: Schema | None = None,
        grace_period: int = 200,
        lambda_: float = 0.1,
        warm_start: int = 1000,
        confidence: float = 1e-06,
        split_test: str = "TTest",
        disable_resplits: bool = False,
    ):
        if split_test != "TTest":
            raise NotImplementedError("only the 'TTest' split test exists")
        self._params = dict(
            grace_period=int(grace_period), lambda_=float(lambda_), warm_start=int(warm_start),
            confidence=float(confidence), disable_resplits=bool(disable_resplits),
        )
        super().__init__(schema, 0)

    def _build(self):
        return _core.StochasticGradientTree(*self._dims(), **self._params)


class StreamingGradientBoostedTrees(Classifier):
    """Streaming Gradient Boosted Trees (`capymoa.classifier.StreamingGradientBoostedTrees`;
    Gunasekara et al., Machine Learning 2024): gradient boosting of streaming
    regression trees with the logistic loss, one chain per class.

    `base_learner` is a MOA command line as in CapyMOA; supported:
    `trees.FIMTDD ...`, `meta.OzaBag -s N -l (trees.FIMTDD ...)` and
    `trees.StochasticGradientTree ...`. `use_squared_loss` is not
    implemented. Randomised (`random_seed`)."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        base_learner="trees.FIMTDD -s VarianceReductionSplitCriterion -g 25 -c 0.05 -e -p",
        boosting_iterations: int = 100,
        percentage_of_features: int = 75,
        learning_rate=0.0125,
        disable_one_hot: bool = False,
        multiply_hessian_by: int = 1,
        skip_training: int = 1,
        use_squared_loss: bool = False,
    ):
        from .regressor import _sgbt_params

        self._params = _sgbt_params(base_learner, boosting_iterations, percentage_of_features, learning_rate,
                                    disable_one_hot, multiply_hessian_by, skip_training, use_squared_loss, random_seed)
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.StreamingGradientBoostedTrees(*self._dims(), **self._params)


class MajorityClass(Classifier):
    """Predicts the most frequent class seen so far (`capymoa.classifier.MajorityClass`)."""

    def __init__(self, schema: Schema | None = None):
        super().__init__(schema, 0)

    def _build(self):
        return _core.MajorityClass(*self._dims())


class NoChange(Classifier):
    """Predicts the label of the previous instance (`capymoa.classifier.NoChange`)."""

    def __init__(self, schema: Schema | None = None):
        super().__init__(schema, 0)

    def _build(self):
        return _core.NoChange(*self._dims())


class KNN(Classifier):
    """k-nearest neighbours over a sliding window (`capymoa.classifier.KNN`).

    Numeric features are scaled by their range in the window. On numeric
    data the predictions match CapyMOA's almost exactly; with nominal
    features or missing values they can differ (see docs/DECISIONS.md).
    """

    def __init__(self, schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, k: int = 3, window_size: int = 1000):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        self.k, self.window_size = int(k), int(window_size)
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.KNN(*self._dims(), k=self.k, window_size=self.window_size)


class WeightedkNN(Classifier):
    """Weighted k-nearest neighbours of Bahri (`capymoa.classifier.WeightedkNN`).

    Not `KNN` with distance weights: the distance is the plain Euclidean one
    (no scaling of the features) and each of the `k` nearest instances votes
    with its *age* weight, from 1 (oldest instance of the window) to 2
    (newest). Predictions are identical to CapyMOA's.
    """

    def __init__(self, schema: Schema | None = None, k: int = 10, limit: int = 1000):
        self.k, self.limit = int(k), int(limit)
        super().__init__(schema, 0)

    def _build(self):
        return _core.WeightedKNN(*self._dims(), k=self.k, limit=self.limit)


class SAMkNN(Classifier):
    """Self-adjusting memory kNN (`capymoa.classifier.SAMkNN`; Losing et al., 2016).

    `random_seed` seeds the k-means++ initialisation of the LTM compression,
    so runs are reproducible (MOA uses an unseeded generator there).

    Differences with MOA:

    * `recalculate_stm_error=True` evaluates every candidate STM size from
      scratch, as documented. In MOA the flag *disables* the exact check that
      the default mode performs.
    * nominal features contribute 0/1 to the squared distance (MOA uses the
      number of the category as if it were a quantity).

    A missing value is ignored in the distance (MOA yields NaN distances).
    """

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        k: int = 5,
        limit: int = 5000,
        min_stm_size: int = 50,
        relative_ltm_size: float = 0.4,
        recalculate_stm_error: bool = False,
    ):
        self.k, self.limit, self.min_stm_size = int(k), int(limit), int(min_stm_size)
        self.relative_ltm_size = float(relative_ltm_size)
        self.recalculate_stm_error = bool(recalculate_stm_error)
        super().__init__(schema, random_seed)

    def _build(self):
        mode = "recalculate" if self.recalculate_stm_error else "incremental"
        return _core.SAMkNN(
            *self._dims(), k=self.k, limit=self.limit, min_stm_size=self.min_stm_size,
            relative_ltm_size=self.relative_ltm_size, stm_error=mode,
            seed=max(int(self.random_seed), 0),
        )


def _native_base(owner: Classifier, base_learner, defaults: dict):
    """An untrained native NaiveBayes / HoeffdingTree for an ensemble."""
    base, params = _base_tree_params(base_learner, defaults)
    nf, k, cat = owner._dims()
    if base == "naive_bayes":
        return _core.NaiveBayes(nf, k, cat)
    return _core.HoeffdingTree(nf, k, cat, **params)


class _AdwinBagging(Classifier):
    _lambda = 1.0

    def __init__(
        self,
        schema: Schema | None = None,
        CLI: str | None = None,
        random_seed: int = 1,
        base_learner: Classifier | None = None,
        ensemble_size: int = 100,
        minibatch_size: int | None = None,
        number_of_jobs: int | None = None,
    ):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        if minibatch_size is not None:
            raise NotImplementedError("minibatch_size is not supported")
        if number_of_jobs not in (None, 0, 1):
            raise NotImplementedError("this ensemble is sequential: its members depend on each other at every instance")
        self._base_learner = base_learner
        self.ensemble_size = int(ensemble_size)
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.AdwinBagging(
            _native_base(self, self._base_learner, _MOA_TREE), n_models=self.ensemble_size,
            lambda_=self._lambda, delta=0.002, seed=int(self.random_seed),
        )


class OnlineAdwinBagging(_AdwinBagging):
    """Online bagging with ADWIN (`capymoa.classifier.OnlineAdwinBagging`):
    Poisson(1) weights; when a member's error grows, the worst member is reset."""


class LeveragingBagging(_AdwinBagging):
    """Leveraging Bagging (`capymoa.classifier.LeveragingBagging`):
    Poisson(6) weights plus ADWIN, without output codes."""

    _lambda = 6.0


class OzaBoost(Classifier):
    """Online boosting (`capymoa.classifier.OzaBoost`). `base_learner` is a
    fugaxml HoeffdingTree (default) or NaiveBayes."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        base_learner: Classifier | None = None,
        boosting_iterations: int = 10,
        use_pure_boost: bool = False,
    ):
        self._base_learner = base_learner
        self.boosting_iterations = int(boosting_iterations)
        self.use_pure_boost = bool(use_pure_boost)
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.OzaBoost(
            _native_base(self, self._base_learner, _MOA_TREE), n_models=self.boosting_iterations,
            pure_boost=self.use_pure_boost, seed=max(int(self.random_seed), 0),
        )


class DynamicWeightedMajority(Classifier):
    """Dynamic Weighted Majority (`capymoa.classifier.DynamicWeightedMajority`).
    `base_learner` is a fugaxml NaiveBayes (default, as in MOA) or HoeffdingTree."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        base_learner: Classifier | None = None,
        period: int = 50,
        beta: float = 0.5,
        theta: float = 0.01,
        max_experts: int = 10000,
    ):
        self._base_learner = base_learner
        self.period, self.beta, self.theta, self.max_experts = int(period), float(beta), float(theta), int(max_experts)
        super().__init__(schema, random_seed)

    def _build(self):
        if self._base_learner is None:
            base = _core.NaiveBayes(*self._dims())
        else:
            base = _native_base(self, self._base_learner, _MOA_TREE)
        return _core.DynamicWeightedMajority(base, period=self.period, beta=self.beta, theta=self.theta, max_experts=self.max_experts)


class OnlineSmoothBoost(Classifier):
    """Online Smooth Boost (`capymoa.classifier.OnlineSmoothBoost`).
    `base_learner` is a fugaxml HoeffdingTree (default) or NaiveBayes."""

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        base_learner: Classifier | None = None,
        boosting_iterations: int = 100,
        gamma: float = 0.1,
    ):
        self._base_learner = base_learner
        self.boosting_iterations, self.gamma = int(boosting_iterations), float(gamma)
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.OnlineSmoothBoost(
            _native_base(self, self._base_learner, _MOA_TREE), n_models=self.boosting_iterations, gamma=self.gamma,
        )



class CSMOTE(Classifier):
    """Continuous SMOTE for imbalanced binary streams (`capymoa.classifier.CSMOTE`).

    `base_learner` is a fugaxml HoeffdingTree (default: a tree with MOA's
    defaults, as CapyMOA's ``"trees.HoeffdingTree"``) or NaiveBayes; MOA CLI
    strings are not supported.

    The drift detector resets the base learner when its error grows. In MOA
    the check is inverted (the learner is reset when its accuracy improves
    and never when it degrades).
    """

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        base_learner: Classifier | None = None,
        neighbors: int = 10,
        threshold: float = 0.5,
        min_size_allowed: int = 100,
        disable_drift_detection: bool = False,
    ):
        if isinstance(base_learner, str):
            raise NotImplementedError("MOA CLI strings are not supported: pass a fugaxml HoeffdingTree or NaiveBayes")
        self._base_learner = base_learner
        self.neighbors, self.threshold, self.min_size_allowed = int(neighbors), float(threshold), int(min_size_allowed)
        self.disable_drift_detection = bool(disable_drift_detection)
        super().__init__(schema, random_seed)

    def _build(self):
        return _core.CSMOTE(
            _native_base(self, self._base_learner, _MOA_TREE), neighbors=self.neighbors, threshold=self.threshold,
            min_size_allowed=self.min_size_allowed, drift_detection=not self.disable_drift_detection,
            seed=max(int(self.random_seed), 0),
        )

__all__ = [
    "Classifier", "NaiveBayes", "HoeffdingTree", "OnlineBagging", "AdaptiveRandomForestClassifier",
    "MajorityClass", "NoChange", "KNN", "WeightedkNN", "SAMkNN", "CSMOTE", "OnlineAdwinBagging", "LeveragingBagging", "OzaBoost",
    "DynamicWeightedMajority", "OnlineSmoothBoost", "StreamingRandomPatches", "SGDClassifier", "PassiveAggressiveClassifier", "EFDT", "HoeffdingAdaptiveTree", "StochasticGradientTree", "StreamingGradientBoostedTrees", "load",
]

"""Regressors with CapyMOA's constructors and methods.

Each class wraps a native `fugaxml.Regressor` (`learner.native`), so the
same object works instance by instance (`train`, `predict`) and in the fast
path of `prequential_evaluation`.
"""
from __future__ import annotations

from . import _core
from .core import Instance
from .stream import Schema


class Regressor:
    """Base class: `train(instance)` and `predict(instance)`."""

    _kind = ""

    def __init__(self, schema: Schema | None, random_seed: int = 1, **params):
        if schema is None:
            raise ValueError("a schema is required (e.g. stream.get_schema())")
        if not isinstance(schema, Schema):
            raise TypeError(f"schema must be a fugaxml.stream.Schema, got {type(schema).__name__}")
        if not schema.is_regression():
            raise ValueError("the schema describes a classification problem; use fugaxml.classifier")
        self.schema = schema
        self.random_seed = random_seed
        self._params = params
        cat = schema.categorical
        self.native = _core.Regressor(self._kind, schema.get_num_attributes(), cat if any(cat) else None, **params)

    def train(self, instance: Instance) -> None:
        """Update the model with one instance: its features and its target `y_value`."""
        self.native.learn_one(instance.x, instance.y_value)

    def predict(self, instance: Instance) -> float:
        """The predicted target of one instance, as a float."""
        return self.native.predict_one(instance.x)

    def save(self, path) -> None:
        """Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted."""
        import pickle

        from ._checkpoint import writing

        with writing(path) as f:   # the file that was there stays whole if this is interrupted
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    def __str__(self) -> str:
        return type(self).__name__

    def __repr__(self) -> str:
        return f"{type(self).__name__}(schema={self.schema.dataset_name!r})"


def load(path) -> Regressor:
    """Load a regressor written by `Regressor.save` (pickle: only load files you trust)."""
    import pickle

    with open(path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, Regressor):
        raise TypeError(f"{path} does not contain a fugaxml regressor")
    return obj


class TargetMean(Regressor):
    """Predicts the mean of the targets seen so far (`capymoa.regressor.TargetMean`)."""

    _kind = "target_mean"

    def __init__(self, schema: Schema | None = None):
        super().__init__(schema)


class FadingTargetMean(Regressor):
    """Mean of the targets with older ones discounted by `factor` per
    instance (`capymoa.regressor.FadingTargetMean`)."""

    _kind = "target_mean"

    def __init__(self, schema: Schema | None = None, factor: float = 0.99):
        self.factor = float(factor)
        super().__init__(schema, fading=self.factor)


class NoChange(Regressor):
    """Predicts the previous target, 0 before any data (`capymoa.regressor.NoChange`)."""

    _kind = "no_change"

    def __init__(self, schema: Schema | None = None):
        super().__init__(schema)


class KNNRegressor(Regressor):
    """Mean (or median) target of the k nearest instances of a sliding
    window (`capymoa.regressor.KNNRegressor`)."""

    _kind = "knn"

    def __init__(self, schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, k: int = 3,
                 median: bool = False, window_size: int = 1000):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        self.k, self.median, self.window_size = int(k), bool(median), int(window_size)
        super().__init__(schema, random_seed, k=self.k, median=self.median, window_size=self.window_size)

    def __str__(self) -> str:
        return "kNNRegressor"


class SGDRegressor(Regressor):
    """Linear regression by SGD (`capymoa.regressor.SGDRegressor`, i.e.
    scikit-learn's `SGDRegressor.partial_fit` one instance at a time).
    `penalty` must be "l2" or None."""

    _kind = "linear"

    def __init__(
        self,
        schema: Schema | None = None,
        loss: str = "squared_error",
        penalty: str | None = "l2",
        alpha: float = 0.0001,
        l1_ratio: float = 0.15,
        fit_intercept: bool = True,
        epsilon: float = 0.1,
        learning_rate: str = "invscaling",
        eta0: float = 0.01,
        random_seed: int | None = None,
    ):
        if penalty not in ("l2", None):
            raise NotImplementedError("only penalty='l2' or None is implemented")
        if learning_rate not in ("invscaling", "constant", "optimal"):
            raise ValueError("learning_rate must be 'invscaling', 'constant' or 'optimal'")
        super().__init__(schema, random_seed or 0, loss=loss, penalty=penalty, alpha=float(alpha), epsilon=float(epsilon),
                         learning_rate=learning_rate, eta0=float(eta0), fit_intercept=bool(fit_intercept))


class PassiveAggressiveRegressor(Regressor):
    """Passive-Aggressive regression (`capymoa.regressor.PassiveAggressiveRegressor`):
    `loss="epsilon_insensitive"` is PA-I, `"squared_epsilon_insensitive"` PA-II."""

    _kind = "linear"

    def __init__(
        self,
        schema: Schema | None = None,
        max_step_size: float = 1.0,
        fit_intercept: bool = True,
        loss: str = "epsilon_insensitive",
        average: bool = False,
        random_seed: int = 1,
    ):
        if loss not in ("epsilon_insensitive", "squared_epsilon_insensitive"):
            raise ValueError(f"Unknown loss {loss!r}, expected one of ['epsilon_insensitive', 'squared_epsilon_insensitive'].")
        if average:
            raise NotImplementedError("average is not implemented")
        super().__init__(schema, random_seed, loss="epsilon_insensitive", penalty=None, alpha=1.0,
                         eta0=float(max_step_size), fit_intercept=bool(fit_intercept),
                         learning_rate="pa1" if loss == "epsilon_insensitive" else "pa2")


def _fimtdd_params(split_criterion, random_seed, **params) -> dict:
    if split_criterion != "VarianceReductionSplitCriterion":
        raise NotImplementedError("only split_criterion='VarianceReductionSplitCriterion' is implemented")
    # CapyMOA leaves MOA's own seed (1) when random_seed is None.
    out = {"seed": 1 if random_seed is None else int(random_seed)}
    for name, value in params.items():
        kind = bool if name in ("regression_tree", "learning_ratio_const") else (
            int if name in ("grace_period", "alternate_tree_t_min", "alternate_tree_time") else float)
        out[name] = kind(value)
    return out


class FIMTDD(Regressor):
    """FIMT-DD model tree (`capymoa.regressor.FIMTDD`, i.e. MOA's `FIMTDD`):
    Hoeffding regression tree with perceptron leaves and Page-Hinkley based
    replacement of subtrees.

    Four defects of MOA's implementation are corrected (see
    `docs/DECISIONS.md`). Nominal attributes are ignored, as in MOA; missing
    values are handled (MOA fails on them).
    Only the variance-reduction split criterion exists."""

    _kind = "fimtdd"

    def __init__(
        self,
        schema: Schema | None = None,
        split_criterion: str = "VarianceReductionSplitCriterion",
        grace_period: int = 200,
        split_confidence: float = 1.0e-7,
        tie_threshold: float = 0.05,
        page_hinckley_alpha: float = 0.005,
        page_hinckley_threshold: int = 50,
        alternate_tree_fading_factor: float = 0.995,
        alternate_tree_t_min: int = 150,
        alternate_tree_time: int = 1500,
        regression_tree: bool = False,
        learning_ratio: float = 0.02,
        learning_ratio_decay_factor: float = 0.001,
        learning_ratio_const: bool = False,
        random_seed: int | None = None,
    ):
        params = _fimtdd_params(
            split_criterion, random_seed, grace_period=grace_period, split_confidence=split_confidence,
            tie_threshold=tie_threshold, page_hinckley_alpha=page_hinckley_alpha,
            page_hinckley_threshold=page_hinckley_threshold, alternate_tree_fading_factor=alternate_tree_fading_factor,
            alternate_tree_t_min=alternate_tree_t_min, alternate_tree_time=alternate_tree_time,
            regression_tree=regression_tree, learning_ratio=learning_ratio,
            learning_ratio_decay_factor=learning_ratio_decay_factor, learning_ratio_const=learning_ratio_const,
        )
        super().__init__(schema, params["seed"], **params)


class ORTO(Regressor):
    """Option tree for regression (`capymoa.regressor.ORTO`): a FIMT-DD tree
    that, when a split attempt cannot single out one attribute, keeps the
    ambiguous splits side by side in an option node and averages their
    predictions (`option_aggregation="best_tree"` follows the best option).

    Implements the paper (Ikonomovska et al., ICML 2011), not MOA's `ORTO`,
    whose output it does not reproduce: that implementation predicts 0 for
    every instance that reaches an option node (see `docs/DECISIONS.md`)."""

    _kind = "orto"

    def __init__(
        self,
        schema: Schema | None = None,
        max_trees: int = 10,
        max_option_level: int = 10,
        option_decay_factor: float = 0.9,
        option_fading_factor: float = 0.9995,
        split_criterion: str = "VarianceReductionSplitCriterion",
        grace_period: int = 200,
        split_confidence: float = 1.0e-7,
        tie_threshold: float = 0.05,
        page_hinckley_alpha: float = 0.005,
        page_hinckley_threshold: int = 50,
        alternate_tree_fading_factor: float = 0.995,
        alternate_tree_t_min: int = 150,
        alternate_tree_time: int = 1500,
        regression_tree: bool = False,
        learning_ratio: float = 0.02,
        learning_ratio_decay_factor: float = 0.001,
        learning_ratio_const: bool = False,
        random_seed: int | None = None,
        option_aggregation: str = "average",
    ):
        params = _fimtdd_params(
            split_criterion, random_seed, grace_period=grace_period, split_confidence=split_confidence,
            tie_threshold=tie_threshold, page_hinckley_alpha=page_hinckley_alpha,
            page_hinckley_threshold=page_hinckley_threshold, alternate_tree_fading_factor=alternate_tree_fading_factor,
            alternate_tree_t_min=alternate_tree_t_min, alternate_tree_time=alternate_tree_time,
            regression_tree=regression_tree, learning_ratio=learning_ratio,
            learning_ratio_decay_factor=learning_ratio_decay_factor, learning_ratio_const=learning_ratio_const,
        )
        super().__init__(
            schema, params["seed"], max_trees=int(max_trees), max_option_level=int(max_option_level),
            option_decay_factor=float(option_decay_factor), option_fading_factor=float(option_fading_factor),
            option_aggregation=str(option_aggregation), **params,
        )


class ARFFIMTDD(Regressor):
    """Base tree of the Adaptive Random Forest for regression
    (`capymoa.regressor.ARFFIMTDD`): a FIMT-DD regression tree (leaves
    predict their mean target) in which each leaf observes its own random
    `subspace_size_size` attributes.

    As in MOA, the `learning_ratio*` arguments have no effect (this tree has
    no perceptrons); they exist for signature compatibility."""

    _kind = "arf_fimtdd"

    def __init__(
        self,
        schema: Schema | None = None,
        subspace_size_size: int = 2,
        split_criterion: str = "VarianceReductionSplitCriterion",
        grace_period: int = 200,
        split_confidence: float = 1.0e-7,
        tie_threshold: float = 0.05,
        page_hinckley_alpha: float = 0.005,
        page_hinckley_threshold: int = 50,
        alternate_tree_fading_factor: float = 0.995,
        alternate_tree_t_min: int = 150,
        alternate_tree_time: int = 1500,
        learning_ratio: float = 0.02,
        learning_ratio_decay_factor: float = 0.001,
        learning_ratio_const: bool = False,
        random_seed: int | None = None,
    ):
        self._tree_params = _fimtdd_params(
            split_criterion, random_seed, grace_period=grace_period, split_confidence=split_confidence,
            tie_threshold=tie_threshold, page_hinckley_alpha=page_hinckley_alpha,
            page_hinckley_threshold=page_hinckley_threshold, alternate_tree_fading_factor=alternate_tree_fading_factor,
            alternate_tree_t_min=alternate_tree_t_min, alternate_tree_time=alternate_tree_time,
            learning_ratio=learning_ratio, learning_ratio_decay_factor=learning_ratio_decay_factor,
            learning_ratio_const=learning_ratio_const,
        )
        super().__init__(schema, self._tree_params["seed"], subspace_size=int(subspace_size_size), **self._tree_params)


class AdaptiveRandomForestRegressor(Regressor):
    """Adaptive Random Forest for regression
    (`capymoa.regressor.AdaptiveRandomForestRegressor`): `ensemble_size`
    ARFFIMTDD trees trained with Poisson(`lambda_param`) weights, each with
    ADWIN warning and drift detectors and a background tree.

    `tree_learner` is an `ARFFIMTDD` whose parameters are used for every
    tree (default: grace period 50, split confidence 0.01); the detector
    arguments accept `fugaxml.drift.detectors.ADWIN` instances.

    The detectors receive the error of each tree (MOA feeds them its
    predictions) and every tree has its own random state; see
    `docs/DECISIONS.md`."""

    _kind = "arf"

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 1,
        tree_learner=None,
        ensemble_size: int = 100,
        max_features: float | int | str | None = 0.6,
        lambda_param: float = 6.0,
        drift_detection_method=None,
        warning_detection_method=None,
        disable_drift_detection: bool = False,
        disable_background_learner: bool = False,
    ):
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
        if isinstance(max_features, float):
            max_features = int(max_features * 100) / 100  # CapyMOA passes a whole percentage to MOA
        if tree_learner is None:
            tree = {"grace_period": 50, "split_confidence": 0.01}
        elif isinstance(tree_learner, ARFFIMTDD):
            tree = {k: v for k, v in tree_learner._tree_params.items() if k != "seed"}
        else:
            raise NotImplementedError("tree_learner must be None or a fugaxml.regressor.ARFFIMTDD")

        def delta(detector, default):
            if detector is None:
                return default
            if hasattr(detector, "delta"):
                return float(detector.delta)
            raise NotImplementedError("only ADWIN detectors are supported for the ARF regressor")

        super().__init__(
            schema, int(random_seed), seed=int(random_seed), n_models=int(ensemble_size), max_features=max_features,
            lambda_param=float(lambda_param), drift_delta=delta(drift_detection_method, 1e-3),
            warning_delta=delta(warning_detection_method, 1e-2), drift_detection=not disable_drift_detection,
            background_learner=not disable_background_learner, **tree,
        )


__all__ = ["Regressor", "TargetMean", "FadingTargetMean", "NoChange", "KNNRegressor", "SGDRegressor",
           "PassiveAggressiveRegressor", "FIMTDD", "ORTO", "ARFFIMTDD",
           "AdaptiveRandomForestRegressor", "load"]


class StochasticGradientTree(Regressor):
    """Stochastic Gradient Tree regressor (`capymoa.regressor.StochasticGradientTree`;
    Gouk, Pfahringer & Frank, ACML 2019): a decision tree grown from the
    gradients of the squared error. Follows the paper, not MOA's
    implementation (see `fugaxml.classifier.StochasticGradientTree`).
    Deterministic."""

    _kind = "sgt"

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
        super().__init__(
            schema, 1, grace_period=int(grace_period), lambda_=float(lambda_), warm_start=int(warm_start),
            confidence=float(confidence), disable_resplits=bool(disable_resplits),
        )


# --------------------------------------------------------------- SGBT / SGBR
_FIMTDD_CLI = {
    "-g": ("grace_period", int), "-c": ("split_confidence", float), "-t": ("tie_threshold", float),
    "-a": ("page_hinckley_alpha", float), "-h": ("page_hinckley_threshold", float),
    "-f": ("alternate_tree_fading_factor", float), "-y": ("alternate_tree_t_min", int),
    "-u": ("alternate_tree_time", int), "-l": ("learning_ratio", float), "-d": ("learning_ratio_decay_factor", float),
}
_FIMTDD_FLAGS = {"-e": "regression_tree", "-p": "learning_ratio_const"}
_SGT_CLI = {"-G": ("grace_period", int), "-L": ("lambda_", float), "-W": ("warm_start", int), "-C": ("confidence", float)}


def _cli_tokens(s: str) -> list[str]:
    """Splits a MOA command line, keeping parenthesised groups as one token."""
    out, depth, cur = [], 0, ""
    for ch in s.strip():
        if ch == "(":
            depth += 1
            if depth == 1:
                continue
        elif ch == ")":
            depth -= 1
            if depth == 0:
                out.append(cur.strip())
                cur = ""
                continue
        if ch.isspace() and depth == 0:
            if cur:
                out.append(cur)
            cur = ""
        else:
            cur += ch
    if depth != 0:
        raise ValueError(f"unbalanced parentheses in {s!r}")
    if cur:
        out.append(cur)
    return out


def _parse_moa_learner(spec: str) -> tuple[str, dict, int | None]:
    """MOA CLI string of an SGBT base learner -> (native base kind, its
    parameters, bagging size). Supports trees.FIMTDD,
    meta.OzaBag -l (trees.FIMTDD ...) and trees.StochasticGradientTree."""
    if not isinstance(spec, str):
        raise TypeError("base_learner must be a MOA command-line string, as in CapyMOA")
    tok = _cli_tokens(spec)
    if not tok:
        raise ValueError("empty base_learner")
    name, args = tok[0].removeprefix("moa.classifiers."), tok[1:]
    if name == "trees.FIMTDD":
        params = {}
        i = 0
        while i < len(args):
            a = args[i]
            if a in _FIMTDD_FLAGS:
                params[_FIMTDD_FLAGS[a]] = True
                i += 1
            elif a == "-s":
                if args[i + 1] != "VarianceReductionSplitCriterion":
                    raise NotImplementedError("only VarianceReductionSplitCriterion is implemented")
                i += 2
            elif a in _FIMTDD_CLI:
                key, conv = _FIMTDD_CLI[a]
                params[key] = conv(float(args[i + 1])) if conv is int else conv(args[i + 1])
                i += 2
            else:
                raise NotImplementedError(f"FIMTDD option {a!r} is not supported")
        params.setdefault("regression_tree", False)
        params.setdefault("learning_ratio_const", False)
        return "fimtdd", params, None
    if name == "meta.OzaBag":
        size, inner = 10, None
        i = 0
        while i < len(args):
            if args[i] == "-s":
                size = int(args[i + 1])
            elif args[i] == "-l":
                inner = args[i + 1]
            else:
                raise NotImplementedError(f"OzaBag option {args[i]!r} is not supported")
            i += 2
        if inner is None:
            raise NotImplementedError("OzaBag needs -l (trees.FIMTDD ...) here (MOA's default, HoeffdingTree, is not a regressor)")
        kind, params, _ = _parse_moa_learner(inner)
        if kind != "fimtdd":
            raise NotImplementedError("only OzaBag of FIMTDD trees is supported")
        return "bagged_fimtdd", params, size
    if name == "trees.StochasticGradientTree":
        params = {}
        i = 0
        while i < len(args):
            a = args[i]
            if a == "-R":
                params["disable_resplits"] = True
                i += 1
            elif a == "-T":
                if args[i + 1].strip("'\"") != "TTest":
                    raise NotImplementedError("only the TTest split test exists")
                i += 2
            elif a in _SGT_CLI:
                key, conv = _SGT_CLI[a]
                params[key] = conv(float(args[i + 1])) if conv is int else conv(args[i + 1])
                i += 2
            else:
                raise NotImplementedError(f"StochasticGradientTree option {a!r} is not supported")
        return "sgt", params, None
    raise NotImplementedError(f"base learner {name!r} is not supported (FIMTDD, OzaBag of FIMTDD, StochasticGradientTree)")


def _sgbt_params(base_learner, boosting_iterations, percentage_of_features, learning_rate, disable_one_hot,
                 multiply_hessian_by, skip_training, use_squared_loss, random_seed) -> dict:
    if use_squared_loss:
        raise NotImplementedError("use_squared_loss is not implemented")
    base, base_params, bag = _parse_moa_learner(base_learner)
    p = dict(
        base=base, base_params=base_params, boosting_iterations=int(boosting_iterations),
        percentage_of_features=int(percentage_of_features), learning_rate=float(learning_rate),
        disable_one_hot=bool(disable_one_hot), multiply_hessian_by=int(multiply_hessian_by),
        skip_training=int(skip_training), seed=max(int(random_seed), 0),
    )
    if bag is not None:
        p["bag_size"] = bag
    return p


class StreamingGradientBoostedRegression(Regressor):
    """Streaming Gradient Boosted Regression (`capymoa.regressor.StreamingGradientBoostedRegression`;
    Gunasekara et al., DMKD 2025): boosting of streaming regressors (default:
    online bagging of 10 FIMT-DD regression trees) on the residuals.

    `base_learner` is a MOA command line as in CapyMOA; supported:
    `trees.FIMTDD ...`, `meta.OzaBag -s N -l (trees.FIMTDD ...)` and
    `trees.StochasticGradientTree ...`. Unlike MOA, the prediction includes
    the learning rate (MOA predicts the unscaled sum of the learners; see
    `docs/DECISIONS.md`). Randomised (`random_seed`)."""

    _kind = "sgbr"

    def __init__(
        self,
        schema: Schema | None = None,
        random_seed: int = 0,
        base_learner="meta.OzaBag -s 10 -l (trees.FIMTDD -s VarianceReductionSplitCriterion -g 50 -c 0.01 -e)",
        boosting_iterations: int = 10,
        percentage_of_features: int = 75,
        learning_rate=1.0,
        disable_one_hot: bool = False,
        multiply_hessian_by: int = 1,
        skip_training: int = 1,
        use_squared_loss: bool = False,
    ):
        params = _sgbt_params(base_learner, boosting_iterations, percentage_of_features, learning_rate,
                              disable_one_hot, multiply_hessian_by, skip_training, use_squared_loss, random_seed)
        super().__init__(schema, random_seed, **params)


class SOKNLBT(ARFFIMTDD):
    """Base tree of SOKNL (`capymoa.regressor.SOKNLBT`). In CapyMOA 0.15.1 it
    makes exactly the same predictions as `ARFFIMTDD` (measured on four
    streams of 5000 instances: largest difference 0.0), so it is the same
    tree here: a FIMT-DD regression tree whose leaves observe a random subset
    of `subspace_size_size` attributes. Inside `SOKNL` its leaves also keep
    centroids."""


class SOKNL(Regressor):
    """Self-Optimising k-Nearest Leaves (`capymoa.regressor.SOKNL`; Sun,
    Pfahringer, Gomes & Bifet, DMKD 2022): the Adaptive Random Forest for
    regression whose leaves keep the centroid of their instances; the
    prediction is the mean of the `k` trees whose leaf centroid is nearest to
    the instance, and `k` is the one with the lowest sum of squared errors so
    far (`k_value` fixed if `disable_self_optimising`).

    `tree_learner` is a `SOKNLBT` (or `ARFFIMTDD`) whose parameters are used
    for every tree; the default is grace period 50 and split confidence 0.01,
    as CapyMOA's signature says (CapyMOA 0.15.1 actually hands MOA the tree
    without those options, so its trees use 200 and 1e-7). Differences from
    MOA are listed in `docs/DECISIONS.md`."""

    _kind = "soknl"

    def __init__(
        self,
        schema: Schema | None = None,
        CLI: str | None = None,
        random_seed: int = 1,
        tree_learner=None,
        ensemble_size: int = 100,
        max_features: float | int | str | None = 0.6,
        lambda_param: float = 6.0,
        drift_detection_method=None,
        warning_detection_method=None,
        disable_drift_detection: bool = False,
        disable_background_learner: bool = False,
        disable_self_optimising: bool = False,
        k_value: int = 10,
    ):
        if CLI is not None:
            raise NotImplementedError("CLI strings are not supported; use the keyword arguments")
        if max_features is None:
            max_features = 0.6
        elif isinstance(max_features, bool) or not (
            max_features == "sqrt"
            or isinstance(max_features, int)
            or (isinstance(max_features, float) and 0.0 <= max_features <= 1.0)
        ):
            raise ValueError("Invalid value for max_features")
        if isinstance(max_features, float):
            max_features = int(max_features * 100) / 100  # CapyMOA passes a whole percentage to MOA
        if tree_learner is None:
            tree = {"grace_period": 50, "split_confidence": 0.01}
        elif isinstance(tree_learner, ARFFIMTDD):
            tree = {k: v for k, v in tree_learner._tree_params.items() if k != "seed"}
        else:
            raise NotImplementedError("tree_learner must be None or a fugaxml.regressor.SOKNLBT")

        def delta(detector, default):
            if detector is None:
                return default
            if hasattr(detector, "delta"):
                return float(detector.delta)
            raise NotImplementedError("only ADWIN detectors are supported for SOKNL")

        if int(k_value) < 1:
            raise ValueError("k_value must be >= 1")
        super().__init__(
            schema, int(random_seed), seed=int(random_seed), n_models=int(ensemble_size), max_features=max_features,
            lambda_param=float(lambda_param), drift_delta=delta(drift_detection_method, 1e-3),
            warning_delta=delta(warning_detection_method, 1e-2), drift_detection=not disable_drift_detection,
            background_learner=not disable_background_learner, self_optimising=not disable_self_optimising,
            k=int(k_value), **tree,
        )


__all__ += ["SOKNLBT", "SOKNL", "StochasticGradientTree", "StreamingGradientBoostedRegression"]


class ShrubsRegressor(Regressor):
    """Shrub Ensembles for regression (`capymoa.regressor.ShrubsRegressor`;
    Buschjäger, Hess & Morik, AAAI 2022), ported from CapyMOA's own Python
    (BSD-3): every instance adds a CART tree fitted on a sliding window of
    `batch_size` instances; the tree weights follow proximal gradient descent
    on the squared error and the ensemble keeps `l_ensemble_reg` trees
    (hard-L0). Deterministic for a given `sk_dt.random_state` (default
    1234), which seeds the random order in which the trees visit the
    attributes (it breaks ties between equally good cuts).

    `sk_dt` may be None or a `sklearn.tree.DecisionTreeRegressor` whose
    `max_depth`, `min_samples_split` (int) and `min_samples_leaf` (int) are
    used (other options must keep their defaults). CapyMOA's defects that are
    not reproduced (targets truncated to integers, ...) are listed in
    `docs/DECISIONS.md`."""

    _kind = "shrubs"

    def __init__(
        self,
        schema: Schema | None = None,
        step_size="adaptive",
        ensemble_regularizer: str = "hard-L0",
        l_ensemble_reg: float = 32,
        l_l2_reg: float = 0,
        l_tree_reg: float = 0,
        normalize_weights: bool = True,
        burnin_steps: int = 5,
        update_leaves: bool = False,
        batch_size: int = 32,
        sk_dt=None,
    ):
        if ensemble_regularizer is None:
            ensemble_regularizer = "none"
        if ensemble_regularizer not in ("hard-L0", "L0", "L1", "none"):
            raise ValueError(f"unknown ensemble_regularizer {ensemble_regularizer!r}")
        if isinstance(step_size, str):
            step_size = None if step_size == "adaptive" else float(step_size)
        if ensemble_regularizer == "none":
            l_ensemble_reg = 0
        tree = {}
        seed = 1234  # CapyMOA's default DecisionTreeRegressor(random_state=1234)
        if sk_dt is not None:
            p = sk_dt.get_params()
            supported = {"max_depth", "min_samples_split", "min_samples_leaf", "random_state"}
            defaults = {"criterion": "squared_error", "splitter": "best", "min_weight_fraction_leaf": 0.0,
                        "max_features": None, "max_leaf_nodes": None, "min_impurity_decrease": 0.0, "ccp_alpha": 0.0,
                        "monotonic_cst": None}
            for k, v in p.items():
                if k not in supported and k in defaults and v != defaults[k]:
                    raise NotImplementedError(f"sk_dt option {k}={v!r} is not supported")
            for k in ("min_samples_split", "min_samples_leaf"):
                if not isinstance(p[k], int):
                    raise NotImplementedError(f"sk_dt {k} must be an int")
                tree[k] = p[k]
            tree["max_depth"] = p["max_depth"]
            rs_ = p["random_state"]
            if rs_ is not None and not isinstance(rs_, int):
                raise NotImplementedError("sk_dt random_state must be an int or None")
            seed = 0 if rs_ is None else rs_
        super().__init__(
            schema, seed, seed=seed, step_size=step_size, ensemble_regularizer=ensemble_regularizer,
            l_ensemble_reg=float(l_ensemble_reg), l_l2_reg=float(l_l2_reg), l_tree_reg=float(l_tree_reg),
            normalize_weights=bool(normalize_weights), burnin_steps=int(burnin_steps),
            update_leaves=bool(update_leaves), batch_size=int(batch_size), **tree,
        )


__all__ += ["ShrubsRegressor"]


class AdaptiveInterval:
    """Prediction intervals around any regressor, kept at a target coverage
    while the stream changes.

        model = AdaptiveInterval(FIMTDD(schema), coverage=0.9)
        low, high = model.predict_interval(instance)
        model.train(instance)

    The interval is the prediction plus and minus a quantile of the
    regressor's last `window` absolute errors (conformal prediction on a
    sliding window), each error measured before the regressor learned from
    that instance. The quantile itself is adapted (adaptive conformal
    inference, Gibbs and Candes, 2021): after a target that fell outside,
    the next intervals are wider, and after one inside, slightly narrower,
    by steps of `gamma`. Over a long run the fraction covered then tends to
    `coverage` whatever happens to the data; `gamma=0` keeps the quantile
    fixed. Until the first error is known the interval is infinite.

    `predict` gives the regressor's prediction. With labels that arrive
    late, `predict_with_context` and `train(instance, context=...)` (what
    `DelayedLabels` uses) score the interval that was given at the time of
    the prediction, not a new one. `coverage_seen` and `mean_width` are
    over the intervals scored so far (infinite ones count as covered and
    are left out of the width).
    """

    def __init__(self, regressor, coverage: float = 0.9, window: int = 500, gamma: float = 0.005):
        self.regressor, self.schema = regressor, getattr(regressor, "schema", None)
        self.coverage, self.window, self.gamma = coverage, window, gamma
        self._conformal = _core.Conformal(coverage, window, gamma)
        self.intervals, self._covered, self._width, self._finite = 0, 0, 0.0, 0

    @property
    def half_width(self) -> float:
        return self._conformal.half_width

    def predict(self, instance) -> float:
        """The prediction of the wrapped regressor, without the interval."""
        return self.regressor.predict(instance)

    def predict_interval(self, instance) -> tuple[float, float]:
        """`(low, high)`: the regressor's prediction (0.0 if it gives None) minus and plus the current half
        width. Infinite until the first error is known."""
        prediction, half = self._point(instance), self.half_width
        return prediction - half, prediction + half

    def predict_with_context(self, instance):
        """`(prediction, context)`, where the context holds the prediction and the half width of this moment;
        pass it to `train(instance, context=...)` when the label arrives late."""
        prediction = self.regressor.predict(instance)
        return prediction, (prediction, self.half_width)

    def _point(self, instance) -> float:
        prediction = self.regressor.predict(instance)
        return 0.0 if prediction is None else float(prediction)

    def train(self, instance, context=None) -> None:
        """Score the interval against the target of `instance` (the interval of `context` if given, otherwise
        the current one), adapt the width with the error, then train the regressor on the instance."""
        prediction, half = (self._point(instance), self.half_width) if context is None else context
        error = abs(instance.y_value - (0.0 if prediction is None else float(prediction)))
        covered = error <= half
        self.intervals, self._covered = self.intervals + 1, self._covered + covered
        if half != float("inf"):
            self._width, self._finite = self._width + 2 * half, self._finite + 1
        self._conformal.update(error, covered)
        self.regressor.train(instance)

    @property
    def coverage_seen(self) -> float:
        return self._covered / self.intervals if self.intervals else float("nan")

    @property
    def mean_width(self) -> float:
        return self._width / self._finite if self._finite else float("nan")

    def __str__(self) -> str:
        return f"AdaptiveInterval({self.regressor}, coverage={self.coverage})"


__all__ += ["AdaptiveInterval"]

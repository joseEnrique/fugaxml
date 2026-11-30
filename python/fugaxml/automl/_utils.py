"""Configuration helpers of `capymoa.automl._utils`.

Ported from CapyMOA 0.15.1 (`capymoa/automl/_utils.py`, BSD-3-Clause,
Copyright (c) the CapyMOA developers). Differences, all fixes:

* MOA class names are mapped through an explicit table (`MOA_CLASSIFIERS`)
  instead of CapyMOA's suffix match, which maps `moa.classifiers.lazy.kNN`
  to `SAMkNN` and finds nothing for `AdaptiveRandomForest` or
  `LeveragingBag`. MOA option letters (`g`, `c`, `k`, `s`, ...) are
  translated to keyword arguments, so the same JSON file serves `AutoClass`,
  `BanditClassifier` and `SuccessiveHalvingClassifier`.
* A parameter the classifier does not accept raises `TypeError` (CapyMOA
  printed a warning and silently built the default configuration instead).
* An integer range with `min == max` gives that single value (CapyMOA
  divided by zero).
"""

from __future__ import annotations

import itertools

from .. import classifier as classifier_module

"""
Limit the number of automatically generated values per numeric range.
This keeps the total number of model configurations manageable.
"""
DEFAULT_RANGE_SAMPLES = 5


def _pct(v):
    return float(v) / 100.0


_TREE = {"g": "grace_period", "c": "confidence", "t": "tie_threshold", "b": "binary_split"}
_FOREST = {"s": "ensemble_size", "m": ("max_features", _pct), "a": "lambda_param"}

#: MOA class name -> (fugaxml class name, MOA option letter -> keyword).
#: A keyword may be `(name, conversion)`; MOA's `-m` of the forests is a percentage.
MOA_CLASSIFIERS = {
    "moa.classifiers.trees.HoeffdingTree": ("HoeffdingTree", _TREE),
    "moa.classifiers.trees.HoeffdingAdaptiveTree": ("HoeffdingAdaptiveTree", _TREE),
    "moa.classifiers.trees.EFDT": ("EFDT", _TREE),
    "moa.classifiers.lazy.kNN": ("KNN", {"k": "k", "w": "window_size"}),
    "moa.classifiers.lazy.SAMkNN": ("SAMkNN", {"k": "k", "w": "limit"}),
    "moa.classifiers.bayes.NaiveBayes": ("NaiveBayes", {}),
    "moa.classifiers.meta.AdaptiveRandomForest": ("AdaptiveRandomForestClassifier", _FOREST),
    "moa.classifiers.meta.StreamingRandomPatches": ("StreamingRandomPatches", _FOREST),
    "moa.classifiers.meta.LeveragingBag": ("LeveragingBagging", {"s": "ensemble_size"}),
    "moa.classifiers.meta.OzaBag": ("OnlineBagging", {"s": "ensemble_size"}),
    "moa.classifiers.meta.OzaBagAdwin": ("OnlineAdwinBagging", {"s": "ensemble_size"}),
    "moa.classifiers.functions.MajorityClass": ("MajorityClass", {}),
    "moa.classifiers.functions.NoChange": ("NoChange", {}),
}


def resolve_classifier(name: str):
    """`(class, option map)` for a fugaxml class name, a full MOA class
    name or a short one such as `"trees.HoeffdingTree"`; `None` if unknown."""
    cls = getattr(classifier_module, name, None)
    if isinstance(cls, type) and issubclass(cls, classifier_module.Classifier):
        return cls, {}
    full = name if name.startswith("moa.classifiers.") else "moa.classifiers." + name
    if full in MOA_CLASSIFIERS:
        cls_name, options = MOA_CLASSIFIERS[full]
        return getattr(classifier_module, cls_name), options
    return None


def translate_parameters(options: dict, params) -> dict:
    """Keyword arguments from `[{"parameter": ..., "value": ...}]`."""
    kwargs = {}
    for p in params:
        name, value = p["parameter"], p["value"]
        target = options.get(name, name)
        if isinstance(target, tuple):
            target, convert = target
            value = convert(value)
        kwargs[target] = value
    return kwargs


def generate_parameter_combinations(parameters):
    """Generate all parameter combinations based on the parameter configuration list."""
    param_space = []
    for param in parameters:
        name = param.get("parameter")
        ptype = param.get("type")
        prange = param.get("range", [])
        if prange and len(prange) == 2:
            min_val, max_val = prange
            if ptype == "integer":
                num_values = min(DEFAULT_RANGE_SAMPLES, max_val - min_val + 1)
                if num_values <= 1:
                    values = [min_val]
                else:
                    step = max(1, (max_val - min_val) // (num_values - 1))
                    values = list(range(min_val, max_val + 1, step))
            elif ptype == "float":
                num_values = DEFAULT_RANGE_SAMPLES
                values = [min_val + (max_val - min_val) * i / (num_values - 1) for i in range(num_values)]
            else:
                values = [param.get("value")]
        else:
            values = [param.get("value")]
        param_space.append([{"parameter": name, "value": val} for val in values])
    return list(itertools.product(*param_space))


def create_capymoa_classifier(algorithm_name, params, schema, random_seed: int | None = None):
    """Create a classifier of `algorithm_name` (fugaxml or MOA class name)
    with the given parameters; `None` (with a warning) if no class matches."""
    found = resolve_classifier(algorithm_name)
    if found is None:
        print(f"Warning: No matching fugaxml classifier found for {algorithm_name}")
        return None
    cls, options = found
    kwargs = translate_parameters(options, params)
    shown = dict(kwargs)
    if random_seed is not None:
        kwargs.setdefault("random_seed", random_seed)
    clf = cls(schema=schema, **kwargs)
    clf._automl_params = shown
    return clf


def load_configurations(config: dict, schema, verbose: bool = False):
    """Models of every parameter combination of every algorithm in a
    configuration dictionary (`{"algorithms": [...]}`)."""
    algorithms = config.get("algorithms", [])
    if not algorithms:
        raise ValueError("No algorithms defined in the configuration file")
    models = []
    for algo_config in algorithms:
        algorithm_name = algo_config.get("algorithm")
        parameters = algo_config.get("parameters", [])
        for params in generate_parameter_combinations(parameters):
            try:
                clf = create_capymoa_classifier(algorithm_name, params, schema)
            except Exception as e:  # noqa: BLE001 - skip one bad candidate configuration, as CapyMOA does
                print(f"Warning: Failed to create model {algorithm_name} with parameters {params}: {e!s}")
                continue
            if clf is not None:
                models.append(clf)
                if verbose:
                    param_str = ", ".join(f"{p['parameter']}={p['value']}" for p in params)
                    print(f"Added model: {algorithm_name} with parameters: {param_str}")
    return models


def describe(model) -> str:
    """`str(model)` plus its constructor arguments when they are known."""
    params = getattr(model, "_automl_params", None)
    if params:
        return f"{model}(" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")"
    return str(model)


def unique_names(models) -> list[str]:
    """Descriptions of the models, numbered where they would repeat."""
    names = [describe(m) for m in models]
    counts: dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    return [f"{n} #{i}" if counts[n] > 1 else n for i, n in enumerate(names)]


def build_pool(base_classifiers, config_file, schema, verbose: bool = False) -> list:
    """The candidate models of `BanditClassifier` / `SuccessiveHalvingClassifier`."""
    import json

    if base_classifiers is None and config_file is None:
        raise ValueError("Either base_classifiers or config_file must be provided")
    if config_file is not None:
        if verbose:
            print(f"Loading model configurations from {config_file}")
        try:
            with open(config_file, "r") as f:
                config = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            raise ValueError(f"Error loading configuration file: {e!s}")
        return load_configurations(config, schema, verbose)
    if verbose:
        print(f"Using {len(base_classifiers)} provided base classifiers")
    models = []
    for model in base_classifiers:
        if isinstance(model, classifier_module.Classifier):
            if not schema.is_compatible_with(model.schema):
                raise ValueError(f"{model} was built for another schema")
            models.append(model)
        elif isinstance(model, type) and issubclass(model, classifier_module.Classifier):
            models.append(model(schema=schema))
        else:
            raise TypeError(
                f"base classifiers must be fugaxml classifiers (classes or instances), got {model!r}"
            )
    if not models:
        raise ValueError("no base classifiers given")
    return models


def snapshot(template, native):
    """A copy of the wrapper `template` around the native model `native`."""
    import copy

    w = copy.copy(template)
    w.native = native
    return w

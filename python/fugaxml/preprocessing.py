"""Incremental transforms and their composition with a learner.

A transform turns the values of an instance into another representation
and keeps whatever it needs to do so (a running mean, the last readings of
a machine). Its contract is small:

- `schema`: the schema of what it returns;
- `update(x)`: called once per event. It takes the values into the state
  and returns their representation;
- `transform(x)`: the representation `update` would return, changing nothing.

`Pipeline(schema, *transforms, learner)` chains transforms in front of a
learner and is itself a learner. The state and the arithmetic of the
transforms are in the Rust core.

A transform that learns from the target (`SelectKBest`) also has
`learn_target(x, y)`; as a step of a `Pipeline` it is called when the
pipeline trains.

Categories that the schema does not declare are treated as missing values
by every transform: `Imputer` replaces them, `OneHotEncoder` and
`FeatureHasher` give them no column.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from . import _context, _core
from .core import Instance, LabeledInstance, MultiLabelInstance, RegressionInstance
from .stream import MultiLabelSchema, Schema

__all__ = ["Imputer", "StandardScaler", "RobustScaler", "MinMaxScaler", "OneHotEncoder", "FeatureHasher", "EntityFeatures",
           "RollingVariance", "RollingQuantiles", "VarianceThreshold", "SelectKBest", "Select", "Chain", "Union", "Pipeline"]


def _like(schema: Schema, names: Sequence[str], nominal: dict | None = None) -> Schema:
    """A schema with other features and the target of `schema`."""
    if schema.is_multilabel():
        return MultiLabelSchema(names, schema.label_names, nominal, schema.dataset_name)
    return Schema(names, None if schema.is_regression() else schema.get_label_values(), nominal, schema.target_name, schema.dataset_name)


def _cats(schema: Schema) -> list[int]:
    nominal = schema.get_nominal_attributes()
    return [len(nominal.get(name, ())) for name in schema.feature_names]


def _row(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float64)


class _Composable:
    def __or__(self, other):
        """`transform | detector | calibrator | threshold`: an anomaly pipeline (`fugaxml.alerts`)."""
        from .alerts import AnomalyPipeline
        return AnomalyPipeline(self, other)


class _Native(_Composable):
    """A transform whose state lives in the Rust core."""

    def update(self, x) -> np.ndarray:
        """Learn from the feature vector `x` and return it transformed, as a new array."""
        return self._native.update(_row(x))

    def transform(self, x) -> np.ndarray:
        """The feature vector `x` transformed with what has been learned so far; the state does not change."""
        return self._native.transform(_row(x))

    def __str__(self) -> str:
        return type(self).__name__


class Imputer(_Native):
    """Replaces missing values (NaN): in a numeric column by the mean of the
    values seen so far (0 before the first), in a nominal column by its most
    frequent category so far. In a nominal column a value that is not one
    of the categories of the schema is a missing value too."""

    def __init__(self, schema: Schema):
        self.schema = schema
        self._native = _core.Transform.columns("imputer", _cats(schema))


class StandardScaler(_Native):
    """Standardises numeric columns with the mean and the standard deviation
    of the values seen so far, the current one included. A column without
    spread yet gives 0; nominal columns and missing values pass unchanged."""

    def __init__(self, schema: Schema):
        self.schema = schema
        self._native = _core.Transform.columns("scaler", _cats(schema))


class RobustScaler(_Native):
    """Centres numeric columns on the median of their last `window_size`
    values, the current one included, and divides by the distance between
    two quantiles of them (`quantile_range`, the quartiles by default), so
    that a few extreme values do not set the scale. A column whose two
    quantiles are equal is only centred; nominal columns and missing values
    pass unchanged. Memory: `window_size` values per numeric column."""

    def __init__(self, schema: Schema, window_size: int = 1000, quantile_range: tuple[float, float] = (0.25, 0.75)):
        self.schema = schema
        self._native = _core.Transform.windowed("robust", _cats(schema), int(window_size), float(quantile_range[0]), float(quantile_range[1]))


class MinMaxScaler(_Native):
    """Puts numeric columns between 0 and 1 with the smallest and largest
    value seen so far, the current one included; with `window_size`, those
    of the last `window_size` values, so that one extreme value is forgotten.
    A column with a single distinct value gives 0; nominal columns and
    missing values pass unchanged."""

    def __init__(self, schema: Schema, window_size: int | None = None):
        self.schema = schema
        self._native = _core.Transform.windowed("minmax", _cats(schema), None if window_size is None else int(window_size))


class FeatureHasher(_Native):
    """The hashing trick: an instance becomes `n_features` columns
    (`hash_0`, `hash_1`, ...) whatever the number of columns or categories
    it has. A numeric column adds its value at the place given by the hash
    of its name; a nominal column adds 1 at the place of `name=category`.
    With `alternate_sign` the hash also decides whether it adds or
    subtracts, so that collisions tend to cancel. Missing values and
    categories the schema does not declare add nothing.

    The hash and the places are those of scikit-learn's `FeatureHasher`
    (MurmurHash3, 32 bits) on the record `{name: value or category}`.

    `transform_record(record)` hashes a record that needs no schema: a dict
    from names to numbers or strings (`{"user": "u81", "amount": 3.5}`).
    A category never seen before gets a place like any other, which is what
    the trick is for; build an instance with it for a learner whose schema
    is this transform's."""

    def __init__(self, schema: Schema, n_features: int = 1024, alternate_sign: bool = True):
        nominal = schema.get_nominal_attributes()
        tokens = [[f"{name}={value}" for value in nominal[name]] if name in nominal else [name] for name in schema.feature_names]
        self.n_features, self.alternate_sign = int(n_features), bool(alternate_sign)
        self._native = _core.Transform.hasher(tokens, [name in nominal for name in schema.feature_names], self.n_features, self.alternate_sign)
        self.schema = _like(schema, [f"hash_{i}" for i in range(self.n_features)])

    def transform_record(self, record) -> np.ndarray:
        """Hash a dict from names to values into a vector of `n_features` values. A string value is hashed
        as the token `name=value` with value 1; a number as the token `name` with its value; None and NaN are
        left out."""
        tokens, values = [], []
        for name, value in record.items():
            if isinstance(value, str):
                tokens.append(f"{name}={value}")
                values.append(1.0)
            elif value is not None and value == value:  # not missing
                tokens.append(str(name))
                values.append(float(value))
        return _core.hash_tokens(tokens, values, self.n_features, self.alternate_sign)


class OneHotEncoder(_Native):
    """One 0/1 column per category of every nominal column, named
    `column=value`. A value that is not one of the categories of the schema
    (unknown, or missing) gives zeros in all of them."""

    def __init__(self, schema: Schema):
        nominal = schema.get_nominal_attributes()
        names = [f"{name}={value}" for name in schema.feature_names for value in nominal.get(name, [None])]
        self.schema = _like(schema, [name.removesuffix("=None") for name in names])
        self._native = _core.Transform.columns("one_hot", _cats(schema))


class EntityFeatures(_Native):
    """Features from the earlier readings of the same entity (a machine, a
    user), added after the original columns:

    - `lags=[1, 2]`: the value 1 and 2 readings before (`v_lag1`, `v_lag2`);
    - `differences=[1]`: this value minus the one before (`v_diff1`);
    - `windows=[5]`: the mean of the last 5 readings, this one included (`v_mean5`);
    - `ewma=[0.3]`: the exponentially weighted mean, this one included (`v_ewma0.3`);
    - `elapsed=True`: the time since the previous reading (`<time>_elapsed`).

    `values` are the columns they are computed from; `entity` the column
    that says whose reading it is (None: all readings are of one entity);
    `time` the column with the time of the reading. What is not known yet
    is NaN.

    Memory is bounded: at most `max_entities` are remembered, each with the
    readings its features need; beyond that the entity seen longest ago is
    forgotten. With `max_idle`, an entity without readings for longer than
    that starts again from nothing. A reading older than the last one of
    its entity cannot be placed in a history that has moved on: with
    `late="missing"` its features are NaN and the state is left alone, with
    `late="error"` it raises. `entities`, `late_readings`, `evicted` and
    `expired` count what happened."""

    def __init__(self, schema: Schema, values: Sequence[str], entity: str | None = None, time: str | None = None,
                 lags: Sequence[int] = (), differences: Sequence[int] = (), windows: Sequence[int] = (), ewma: Sequence[float] = (),
                 elapsed: bool = False, max_entities: int = 10_000, max_idle: float | None = None, late: str = "missing"):
        if late not in ("missing", "error"):
            raise ValueError("late is 'missing' or 'error'")
        names = schema.feature_names
        unknown = [name for name in (*values, entity, time) if name is not None and name not in names]
        if unknown:
            raise ValueError(f"columns not in the schema: {unknown}")
        added = [f"{value}_{kind}{k:g}" for value in values
                 for kind, ks in (("lag", lags), ("diff", differences), ("mean", windows), ("ewma", ewma)) for k in ks]
        self.schema = _like(schema, names + added + ([f"{time}_elapsed"] if elapsed else []), schema.get_nominal_attributes())
        self._native = _core.Transform.entity(
            len(names), [names.index(value) for value in values], None if entity is None else names.index(entity),
            None if time is None else names.index(time), list(lags), list(differences), list(windows), list(ewma), elapsed,
            max_entities, max_idle, late == "error")

    entities, late_readings, evicted, expired = (property(lambda self, i=i: self._native.counters[i]) for i in range(4))


class _Rolling(_Native):
    def __init__(self, schema: Schema, values: Sequence[str], window_size: int, variance: bool, quantiles: Sequence[float]):
        names = schema.feature_names
        unknown = [name for name in values if name not in names]
        if unknown:
            raise ValueError(f"columns not in the schema: {unknown}")
        added = [f"{value}_{kind}_{window_size}" for value in values for kind in (["var"] if variance else []) + [f"q{q:g}" for q in quantiles]]
        self.schema = _like(schema, names + added, schema.get_nominal_attributes())
        self._native = _core.Transform.rolling(len(names), [names.index(v) for v in values], int(window_size), variance, [float(q) for q in quantiles])


class RollingVariance(_Rolling):
    """Adds, after the original columns, the variance (of the population)
    of the last `window_size` values of each of the columns `values`, the
    current one included (`v_var_50`). Missing values are not counted; NaN
    before the first value. For features per machine or user, see
    `EntityFeatures`."""

    def __init__(self, schema: Schema, values: Sequence[str], window_size: int):
        super().__init__(schema, values, window_size, True, ())


class RollingQuantiles(_Rolling):
    """Adds, after the original columns, quantiles of the last
    `window_size` values of each of the columns `values`, the current one
    included (`v_q0.5_50`), exact, with linear interpolation between the two
    nearest values (NumPy's default). Missing values are not counted; NaN
    before the first value. Memory: `window_size` values per column."""

    def __init__(self, schema: Schema, values: Sequence[str], window_size: int, quantiles: Sequence[float] = (0.25, 0.5, 0.75)):
        if not quantiles:
            raise ValueError("give at least one quantile")
        super().__init__(schema, values, window_size, False, quantiles)


class _Selector(_Native):
    @property
    def scores(self) -> dict:
        """The score of every numeric column so far (NaN before there is one)."""
        nominal = self.schema.get_nominal_attributes()
        return {name: score for name, score in zip(self.schema.feature_names, self._native.scores) if name not in nominal}

    @property
    def selected(self) -> list[str]:
        """The columns that pass now."""
        return [name for name, keep in zip(self.schema.feature_names, self._native.selected) if keep]


class VarianceThreshold(_Selector):
    """Incremental feature selection without a target: a numeric column
    passes while the variance of its values so far is above `threshold`;
    otherwise it is returned as a missing value (NaN). The width of the
    instance does not change, so the columns a learner sees keep their
    meaning. Nominal columns pass unchanged."""

    def __init__(self, schema: Schema, threshold: float = 0.0):
        self.schema = schema
        self._native = _core.Transform.selector("variance", _cats(schema), float(threshold))


class SelectKBest(_Selector):
    """Incremental feature selection with the target: the `k` numeric
    columns that score highest so far pass, and the others are returned as
    missing values (NaN). The score is the ANOVA F statistic for a classification schema and
    the squared Pearson correlation for a regression one, both kept up to
    date with every label, so the selection follows the stream.

    The width of the instance does not change: a learner would not survive
    its columns changing meaning, so a column that is not selected is
    missing rather than removed (and not 0, which a learner that keeps
    statistics per column would take for data). The learner behind has to
    accept missing values. Nominal columns pass unchanged and do not count
    towards `k`. Every column passes until the first label.

    As a step of a `Pipeline` it receives the target when the pipeline
    trains (with the values it had seen for that instance). Used alone,
    call `learn_target(x, y)` with a class index or a number."""

    def __init__(self, schema: Schema, k: int):
        if schema.is_multilabel():
            raise ValueError("SelectKBest scores against one target; a multi-label schema has several")
        if k < 1:
            raise ValueError("k must be at least 1")
        self.schema = schema
        self._native = _core.Transform.selector("kbest", _cats(schema), float(k), 0 if schema.is_regression() else schema.get_num_classes())

    def learn_target(self, x, y) -> None:
        """Give the selector the target `y` (a class index or a number) of the instance whose values, as the
        selector received them, are `x`."""
        self._native.learn_target(_row(x), float(y))


class Select(_Composable):
    """Keeps the named columns, in the order given."""

    def __init__(self, schema: Schema, columns: Sequence[str]):
        names, nominal = schema.feature_names, schema.get_nominal_attributes()
        unknown = [name for name in columns if name not in names]
        if unknown:
            raise ValueError(f"columns not in the schema: {unknown}")
        self._index = np.array([names.index(name) for name in columns], dtype=np.intp)
        self.schema = _like(schema, list(columns), {name: nominal[name] for name in columns if name in nominal})

    def update(self, x) -> np.ndarray:
        """The kept columns of `x`, in the order given at construction. `Select` has no state, so `update`
        and `transform` are the same function."""
        return _row(x)[self._index]

    transform = update

    def __str__(self) -> str:
        return "Select"


class Chain(_Composable):
    """Transforms one after another, as one transform: each of `steps` is a
    transform class or a function that takes the schema it will receive."""

    # What each transform that learns from the target received in the last update. Class defaults: a chain
    # saved before 0.9 has neither attribute.
    _supervised, inputs = (), ()

    def __init__(self, schema: Schema, *steps):
        self.transforms, self.schema = [], schema
        for step in steps:
            self.transforms.append(step(self.schema))
            self.schema = self.transforms[-1].schema
        self._supervised = [t for t in self.transforms if hasattr(t, "learn_target")]
        self.inputs = []

    def update(self, x) -> np.ndarray:
        """Update every transform with `x`, each one with the output of the one before, and return the last
        output. `inputs` keeps what the transforms that learn from the target received."""
        self.inputs = []
        for transform in self.transforms:
            if hasattr(transform, "learn_target"):
                self.inputs.append(_row(x))
            x = transform.update(x)
        return _row(x)

    def learn_target(self, inputs, y) -> None:
        """Gives the target to the transforms that learn from it, each with the values it received (`inputs`)."""
        for transform, received in zip(self._supervised, inputs):
            transform.learn_target(received, y)

    def transform(self, x) -> np.ndarray:
        """`x` through every transform in order, without changing their state."""
        for transform in self.transforms:
            x = transform.transform(x)
        return _row(x)

    def __str__(self) -> str:
        return ", ".join(map(str, self.transforms))


class Union(_Composable):
    """The outputs of several transforms of the same input, side by side.
    Each of `steps` is a transform class or a function that takes the input
    schema and returns a transform. Their column names must not repeat."""

    def __init__(self, schema: Schema, *steps):
        self.transforms = [step(schema) for step in steps]
        nominal = {name: values for t in self.transforms for name, values in t.schema.get_nominal_attributes().items()}
        self.schema = _like(schema, [name for t in self.transforms for name in t.schema.feature_names], nominal)

    def update(self, x) -> np.ndarray:
        """Update every transform with `x` and return their outputs joined in one vector."""
        return np.concatenate([t.update(x) for t in self.transforms])

    def transform(self, x) -> np.ndarray:
        """The outputs of every transform for `x`, joined in one vector, without changing their state."""
        return np.concatenate([t.transform(x) for t in self.transforms])

    def __str__(self) -> str:
        return "Union(" + ", ".join(map(str, self.transforms)) + ")"


def _labelled(schema: Schema, z: np.ndarray, instance):
    """`z` with the target of `instance`."""
    if isinstance(instance, MultiLabelInstance):
        return MultiLabelInstance(schema, z, instance.y_labels)
    if isinstance(instance, RegressionInstance):
        return RegressionInstance(schema, z, instance.y_value)
    if isinstance(instance, LabeledInstance):
        return LabeledInstance(schema, z, instance.y_index)
    return Instance(schema, z)


class Pipeline:
    """Transforms in front of a learner; a learner itself.

        model = Pipeline(schema, Imputer, StandardScaler, HoeffdingTree)

    Every step is a class or a function that takes the schema it will
    receive and returns the transform; the last one returns the learner,
    built with the schema the transforms produce (`output_schema`).

    Each event updates the transforms once, when it is first seen (at
    `predict`, or at `train` for an instance that was never predicted),
    and the learner predicts from the representation computed then. When
    the label arrives the learner trains on that same representation, not
    on one recomputed with a state that has moved on: `predict_with_context`
    returns it as the context, and `DelayedLabels` and
    `prequential_evaluation` hand it back (see `fugaxml._context`). In a
    loop of your own, `predict(instance)` followed by `train(instance)` on
    the same object does the same; with labels that come later, keep the
    context and pass it to `train`.
    """

    def __init__(self, schema: Schema, *steps):
        if not steps:
            raise ValueError("a pipeline needs at least a learner")
        self.schema, self._chain = schema, Chain(schema, *steps[:-1])
        self.transforms, self.output_schema = self._chain.transforms, self._chain.schema
        self.learner = steps[-1](self.output_schema)
        self._takes, self._last = _context.accepts(self.learner), None

    def _update(self, instance) -> np.ndarray:
        return self._chain.update(instance.x)

    def _seen(self, instance) -> np.ndarray:
        """The representation of an instance, updating the transforms only the first time it is asked for."""
        if self._last is None or self._last[0] is not instance:
            self._last = (instance, self._update(instance), self._chain.inputs)
        return self._last[1]

    def transform(self, instance) -> Instance:
        """The instance as the learner would see it now; changes nothing."""
        return _labelled(self.output_schema, self._chain.transform(instance.x), instance)

    @property
    def accepts_unknown_labels(self) -> bool:
        return getattr(self.learner, "accepts_unknown_labels", False)

    def predict_with_context(self, instance):
        """The prediction, and as the context the representation it was made from."""
        z = self._update(instance)
        prediction, inner = _context.predict(self.learner, Instance(self.output_schema, z))
        return prediction, (z, inner, self._chain.inputs)

    def predict(self, instance):
        """The learner's prediction for the instance as the transforms represent it. The transforms are
        updated with the instance the first time it is seen."""
        return self.learner.predict(Instance(self.output_schema, self._seen(instance)))

    def predict_proba(self, instance):
        """The learner's `predict_proba` for the instance as the transforms represent it. The transforms are
        updated with the instance the first time it is seen."""
        return self.learner.predict_proba(Instance(self.output_schema, self._seen(instance)))

    def train(self, instance, prediction=None, context=None) -> None:
        """Train the learner on the representation of the instance: that of `context` (from
        `predict_with_context`) if given, otherwise the one computed when the instance was first seen. The
        transforms that learn from the target receive it here. `prediction` is passed on to a learner that takes it."""
        if context is None:
            z, inner, inputs = self._seen(instance), None, self._last[2]
        else:
            z, inner, *rest = context  # a context saved before 0.9 has no inputs
            inputs = rest[0] if rest else []
        self._last = None
        if inputs and not isinstance(instance, MultiLabelInstance):
            self._chain.learn_target(inputs, instance.y_value if isinstance(instance, RegressionInstance) else instance.y_index)
        _context.train(self.learner, self._takes, _labelled(self.output_schema, z, instance), prediction, inner)

    def __getstate__(self):
        return {**self.__dict__, "_last": None}

    def __str__(self) -> str:
        return "Pipeline(" + ", ".join(map(str, (*self.transforms, self.learner))) + ")"

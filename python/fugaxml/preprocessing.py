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
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from . import _context, _core
from .core import Instance, LabeledInstance, MultiLabelInstance, RegressionInstance
from .stream import MultiLabelSchema, Schema

__all__ = ["Imputer", "StandardScaler", "OneHotEncoder", "EntityFeatures", "Select", "Chain", "Union", "Pipeline"]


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
        return self._native.update(_row(x))

    def transform(self, x) -> np.ndarray:
        return self._native.transform(_row(x))

    def __str__(self) -> str:
        return type(self).__name__


class Imputer(_Native):
    """Replaces missing values (NaN): in a numeric column by the mean of the
    values seen so far (0 before the first), in a nominal column by its most
    frequent category so far."""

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
        return _row(x)[self._index]

    transform = update

    def __str__(self) -> str:
        return "Select"


class Chain(_Composable):
    """Transforms one after another, as one transform: each of `steps` is a
    transform class or a function that takes the schema it will receive."""

    def __init__(self, schema: Schema, *steps):
        self.transforms, self.schema = [], schema
        for step in steps:
            self.transforms.append(step(self.schema))
            self.schema = self.transforms[-1].schema

    def update(self, x) -> np.ndarray:
        for transform in self.transforms:
            x = transform.update(x)
        return _row(x)

    def transform(self, x) -> np.ndarray:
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
        return np.concatenate([t.update(x) for t in self.transforms])

    def transform(self, x) -> np.ndarray:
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
            self._last = (instance, self._update(instance))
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
        return prediction, (z, inner)

    def predict(self, instance):
        return self.learner.predict(Instance(self.output_schema, self._seen(instance)))

    def predict_proba(self, instance):
        return self.learner.predict_proba(Instance(self.output_schema, self._seen(instance)))

    def train(self, instance, prediction=None, context=None) -> None:
        z, inner = context if context is not None else (self._seen(instance), None)
        self._last = None
        _context.train(self.learner, self._takes, _labelled(self.output_schema, z, instance), prediction, inner)

    def __getstate__(self):
        return {**self.__dict__, "_last": None}

    def __str__(self) -> str:
        return "Pipeline(" + ", ".join(map(str, (*self.transforms, self.learner))) + ")"

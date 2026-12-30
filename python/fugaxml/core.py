"""Instances, as in `capymoa.core`."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .stream import Schema


class Instance:
    """An unlabeled instance: a feature vector plus its schema."""

    __slots__ = ("schema", "x")

    def __init__(self, schema: "Schema", x: np.ndarray):
        self.schema = schema
        self.x = x

    @classmethod
    def from_array(cls, schema: "Schema", x) -> "Instance":
        """An instance of `schema` from a feature vector `x` (converted to float64). ValueError if `x` is not
        one value per feature."""
        return cls(schema, _as_row(schema, x))

    def __repr__(self) -> str:
        return f"Instance(\n    Schema({self.schema.dataset_name}),\n    x={self.x!r}\n)"


class LabeledInstance(Instance):
    """An instance with its class label (index and name)."""

    __slots__ = ("y_index",)

    def __init__(self, schema: "Schema", x: np.ndarray, y_index: int):
        super().__init__(schema, x)
        self.y_index = y_index

    @classmethod
    def from_array(cls, schema: "Schema", x, y_index: int) -> "LabeledInstance":
        """A labelled instance from a feature vector `x` and its class index. ValueError if `x` is not one
        value per feature or `y_index` is not a class of the schema."""
        y_index = int(y_index)
        if not schema.is_y_index_in_range(y_index):
            raise ValueError(f"y_index {y_index} is not a class index of the schema")
        return cls(schema, _as_row(schema, x), y_index)

    @property
    def y_label(self) -> str:
        return self.schema.get_value_for_index(self.y_index)

    def __repr__(self) -> str:
        return (
            f"LabeledInstance(\n    Schema({self.schema.dataset_name}),\n    x={self.x!r},\n"
            f"    y_index={self.y_index},\n    y_label={self.y_label!r}\n)"
        )


class MultiLabelInstance(Instance):
    """An instance with several labels at once: `y_labels` is a 0/1 vector
    with one position per label of the schema (`stream.MultiLabelSchema`)."""

    __slots__ = ("y_labels",)

    def __init__(self, schema: "Schema", x: np.ndarray, y_labels: np.ndarray):
        super().__init__(schema, x)
        self.y_labels = y_labels

    @classmethod
    def from_array(cls, schema: "Schema", x, y_labels) -> "MultiLabelInstance":
        """A multi-label instance from a feature vector `x` and its labels `y_labels`, which the schema
        checks (`schema.check_labels`). ValueError if `x` is not one value per feature."""
        return cls(schema, _as_row(schema, x), schema.check_labels(y_labels))

    def __repr__(self) -> str:
        return f"MultiLabelInstance(\n    Schema({self.schema.dataset_name}),\n    x={self.x!r},\n    y_labels={self.y_labels!r}\n)"


class RegressionInstance(Instance):
    """An instance with a numeric target."""

    __slots__ = ("y_value",)

    def __init__(self, schema: "Schema", x: np.ndarray, y_value: float):
        super().__init__(schema, x)
        self.y_value = y_value

    @classmethod
    def from_array(cls, schema: "Schema", x, y_value: float) -> "RegressionInstance":
        """A regression instance from a feature vector `x` and its target `y_value` (converted to float).
        ValueError if `x` is not one value per feature."""
        return cls(schema, _as_row(schema, x), float(y_value))

    def __repr__(self) -> str:
        return f"RegressionInstance(\n    Schema({self.schema.dataset_name}),\n    x={self.x!r},\n    y_value={self.y_value}\n)"


def _as_row(schema: "Schema", x) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 1 or x.shape[0] != schema.get_num_attributes():
        raise ValueError(f"x must have shape ({schema.get_num_attributes()},), got {x.shape}")
    return x

"""Synthetic stream generators (`capymoa.stream.generator`).

Same class names, constructor signatures and defaults as CapyMOA. The
generators are implemented in Rust (`fugaxml::generators`) from their
published definitions, not by wrapping MOA, so for the same seed they do not
produce MOA's instances: they produce streams with the same schema and the
same statistical properties (checked against CapyMOA in `docs/DECISIONS.md`).

Generator streams are infinite: `has_more_instances()` is always True, and
`prequential_evaluation` needs `max_instances`. With `optimise=True` the rows
are generated in Rust straight into arrays.
"""
from __future__ import annotations

import copy

import numpy as np

from .. import _core
from ..core import LabeledInstance, RegressionInstance
from ..stream import Schema, Stream

_SEED_MASK = (1 << 64) - 1
_CHUNK = 512


class _GeneratorStream(Stream):
    """An infinite stream backed by a native generator."""

    _kind: str = ""

    def _setup(self, init_locals: dict, **params) -> None:
        args = {k: v for k, v in init_locals.items() if k not in ("self", "__class__")}
        # Saved so that RecurrentConceptDriftStream can recreate the stream
        # with another seed (as in CapyMOA).
        self.__init_args_kwargs__ = copy.copy(args)
        for k, v in args.items():
            setattr(self, k, v)
        for k in ("seed", "model_seed", "tree_seed"):
            if k in params:
                params[k] = int(params[k]) & _SEED_MASK
        self._gen = _core.Generator(self._kind, params)
        h = self._gen.header()
        nominal = {f: c for f, c in zip(h["feature_names"], h["categories"]) if c}
        self._schema = Schema(h["feature_names"], h["class_names"], nominal, h["target_name"], h["relation"])
        self._regression = h["class_names"] is None
        self._buf_X = np.empty((0, len(h["feature_names"])))
        self._buf_y = np.empty(0)
        self._buf_pos = 0

    # -- Stream protocol --------------------------------------------------
    def has_more_instances(self) -> bool:
        """Always True: a generator does not end."""
        return True

    def next_instance(self):
        """The next instance: labeled, or with a number as target for a regression generator."""
        if self._buf_pos >= len(self._buf_y):
            self._buf_X, self._buf_y = self._gen.take(_CHUNK)
            self._buf_pos = 0
        i = self._buf_pos
        self._buf_pos = i + 1
        x = self._buf_X[i]
        if self._regression:
            return RegressionInstance(self._schema, x, float(self._buf_y[i]))
        return LabeledInstance(self._schema, x, int(self._buf_y[i]))

    def get_schema(self) -> Schema:
        """The schema of the instances the generator makes."""
        return self._schema

    def restart(self) -> None:
        """Go back to the first instance; the same sequence follows."""
        self._gen.restart()
        self._buf_y = self._buf_y[:0]
        self._buf_pos = 0

    def _take(self, max_instances: int | None) -> tuple[np.ndarray, np.ndarray]:
        """The next `max_instances` rows as arrays (fast evaluation path)."""
        if max_instances is None:
            raise ValueError(f"{type(self).__name__} is an infinite stream: pass max_instances")
        n = max(0, int(max_instances))
        rest = len(self._buf_y) - self._buf_pos
        k = min(rest, n)
        parts_X, parts_y = [self._buf_X[self._buf_pos:self._buf_pos + k]], [self._buf_y[self._buf_pos:self._buf_pos + k]]
        self._buf_pos += k
        if n > k:
            X, y = self._gen.take(n - k)
            parts_X.append(X)
            parts_y.append(y)
        X = parts_X[0] if len(parts_X) == 1 else np.concatenate(parts_X)
        y = parts_y[0] if len(parts_y) == 1 else np.concatenate(parts_y)
        X = np.ascontiguousarray(X)
        return X, (y if self._regression else y.astype(np.uint32))

    def __str__(self) -> str:
        import inspect

        sig = inspect.signature(type(self).__init__)
        changed = [
            f"{k}={getattr(self, k)!r}"
            for k, p in sig.parameters.items()
            if k != "self" and getattr(self, k) != p.default
        ]
        return f"{type(self).__name__}({', '.join(changed)})"


def _only_binary(number_of_classes: int, name: str) -> None:
    if number_of_classes != 2:
        raise NotImplementedError(
            f"{name}: the rotating hyperplane concept is binary; number_of_classes={number_of_classes} "
            "is not supported (MOA declares the extra classes but never generates them)"
        )


class SEA(_GeneratorStream):
    """SEA concepts (Street & Kim, 2001)."""

    _kind = "sea"

    def __init__(self, instance_random_seed: int = 1, function: int = 1, balance_classes: bool = False, noise_percentage: int = 10):
        self._setup(locals(), seed=instance_random_seed, function=int(function), balance=bool(balance_classes), noise=float(noise_percentage))


class AgrawalGenerator(_GeneratorStream):
    """Agrawal et al. (1993) loan functions."""

    _kind = "agrawal"

    def __init__(self, instance_random_seed: int = 1, classification_function: int = 1, peturbation: float = 0.05, balance_classes: bool = False):
        self._setup(
            locals(), seed=instance_random_seed, function=int(classification_function),
            perturbation=float(peturbation), balance=bool(balance_classes),
        )


class HyperPlaneClassification(_GeneratorStream):
    """Rotating hyperplane (Hulten et al., 2001), classification."""

    _kind = "hyperplane"

    def __init__(
        self,
        instance_random_seed: int = 1,
        number_of_classes: int = 2,
        number_of_attributes: int = 10,
        number_of_drifting_attributes: int = 2,
        magnitude_of_change: float = 0.0,
        noise_percentage: int = 5,
        sigma_percentage: int = 10,
    ):
        _only_binary(number_of_classes, type(self).__name__)
        self._setup(
            locals(), seed=instance_random_seed, n_attributes=int(number_of_attributes),
            n_drifting=int(number_of_drifting_attributes), magnitude=float(magnitude_of_change),
            noise=float(noise_percentage), sigma=float(sigma_percentage),
        )


class HyperPlaneRegression(_GeneratorStream):
    """Rotating hyperplane, regression: target `100 * sum(w_i x_i)`."""

    _kind = "hyperplane_regression"

    def __init__(
        self,
        instance_random_seed: int = 1,
        number_of_classes: int = 2,
        number_of_attributes: int = 10,
        number_of_drifting_attributes: int = 2,
        magnitude_of_change: float = 0.0,
        noise_percentage: int = 5,
        sigma_percentage: int = 10,
    ):
        if number_of_classes != 2:
            raise NotImplementedError("HyperPlaneRegression: number_of_classes has no meaning for a regression stream")
        self._setup(
            locals(), seed=instance_random_seed, n_attributes=int(number_of_attributes),
            n_drifting=int(number_of_drifting_attributes), magnitude=float(magnitude_of_change),
            noise=float(noise_percentage), sigma=float(sigma_percentage),
        )


class LEDGenerator(_GeneratorStream):
    """LED display digits (Breiman et al., 1984)."""

    _kind = "led"

    def __init__(self, instance_random_seed: int = 1, noise_percentage: int = 10, reduce_data: bool = False):
        self._setup(locals(), seed=instance_random_seed, noise=float(noise_percentage), reduce_data=bool(reduce_data), n_drift=None)


class LEDGeneratorDrift(_GeneratorStream):
    """LED digits with the first `number_of_attributes_with_drift` segments
    swapped onto irrelevant attributes."""

    _kind = "led"

    def __init__(
        self,
        instance_random_seed: int = 1,
        noise_percentage: int = 10,
        reduce_data: bool = False,
        number_of_attributes_with_drift: int = 7,
    ):
        self._setup(
            locals(), seed=instance_random_seed, noise=float(noise_percentage), reduce_data=bool(reduce_data),
            n_drift=int(number_of_attributes_with_drift),
        )


class RandomRBFGenerator(_GeneratorStream):
    """Random radial basis functions."""

    _kind = "rbf"

    def __init__(
        self,
        model_random_seed: int = 1,
        instance_random_seed: int = 1,
        number_of_classes: int = 2,
        number_of_attributes: int = 10,
        number_of_centroids: int = 50,
    ):
        self._setup(
            locals(), model_seed=model_random_seed, seed=instance_random_seed, n_classes=int(number_of_classes),
            n_attributes=int(number_of_attributes), n_centroids=int(number_of_centroids), drift=None,
        )


class RandomRBFGeneratorDrift(_GeneratorStream):
    """Random RBF with `number_of_drifting_centroids` centroids moving by
    `magnitude_of_change` per instance."""

    _kind = "rbf"

    def __init__(
        self,
        model_random_seed: int = 1,
        instance_random_seed: int = 1,
        number_of_classes: int = 2,
        number_of_attributes: int = 10,
        number_of_centroids: int = 50,
        number_of_drifting_centroids: int = 2,
        magnitude_of_change: float = 0.0,
    ):
        self._setup(
            locals(), model_seed=model_random_seed, seed=instance_random_seed, n_classes=int(number_of_classes),
            n_attributes=int(number_of_attributes), n_centroids=int(number_of_centroids),
            drift=(int(number_of_drifting_centroids), float(magnitude_of_change)),
        )


class RandomTreeGenerator(_GeneratorStream):
    """Random tree concept (Domingos & Hulten, 2000)."""

    _kind = "random_tree"

    def __init__(
        self,
        instance_random_seed: int = 1,
        tree_random_seed: int = 1,
        num_classes: int = 2,
        num_nominals: int = 5,
        num_numerics: int = 5,
        num_vals_per_nominal: int = 5,
        max_tree_depth: int = 5,
        first_leaf_level: int = 3,
        leaf_fraction: float = 0.15,
    ):
        self._setup(
            locals(), seed=instance_random_seed, tree_seed=tree_random_seed, n_classes=int(num_classes),
            n_nominal=int(num_nominals), n_numeric=int(num_numerics), n_values=int(num_vals_per_nominal),
            max_depth=int(max_tree_depth), first_leaf_level=int(first_leaf_level), leaf_fraction=float(leaf_fraction),
        )


class STAGGERGenerator(_GeneratorStream):
    """STAGGER concepts (Schlimmer & Granger, 1986)."""

    _kind = "stagger"

    def __init__(self, instance_random_seed: int = 1, classification_function: int = 1, balance_classes: bool = False):
        self._setup(locals(), seed=instance_random_seed, function=int(classification_function), balance=bool(balance_classes))


class SineGenerator(_GeneratorStream):
    """Sine concepts (Gama et al., 2004)."""

    _kind = "sine"

    def __init__(
        self,
        instance_random_seed: int = 1,
        classification_function: int = 1,
        suppress_irrelevant_attributes: bool = False,
        balance_classes: bool = False,
    ):
        self._setup(
            locals(), seed=instance_random_seed, function=int(classification_function),
            suppress_irrelevant=bool(suppress_irrelevant_attributes), balance=bool(balance_classes),
        )


class WaveformGenerator(_GeneratorStream):
    """Waveform (Breiman et al., 1984)."""

    _kind = "waveform"

    def __init__(self, instance_random_seed: int = 1, noise: bool = False):
        self._setup(locals(), seed=instance_random_seed, noise=bool(noise), n_drift=None)


class WaveformGeneratorDrift(_GeneratorStream):
    """Waveform with `number_of_attributes_with_drift` random swaps of
    attribute positions."""

    _kind = "waveform"

    def __init__(self, instance_random_seed: int = 1, noise: bool = False, number_of_attributes_with_drift: int = 10):
        self._setup(locals(), seed=instance_random_seed, noise=bool(noise), n_drift=int(number_of_attributes_with_drift))


class MixedGenerator(_GeneratorStream):
    """Mixed concept (Gama et al., 2004)."""

    _kind = "mixed"

    def __init__(self, instance_random_seed: int = 1, function: int = 1, balance_classes: bool = False):
        self._setup(locals(), seed=instance_random_seed, function=int(function), balance=bool(balance_classes))


__all__ = [
    "SEA",
    "AgrawalGenerator",
    "HyperPlaneClassification",
    "HyperPlaneRegression",
    "LEDGenerator",
    "LEDGeneratorDrift",
    "RandomRBFGenerator",
    "RandomRBFGeneratorDrift",
    "RandomTreeGenerator",
    "STAGGERGenerator",
    "SineGenerator",
    "WaveformGenerator",
    "WaveformGeneratorDrift",
    "MixedGenerator",
]

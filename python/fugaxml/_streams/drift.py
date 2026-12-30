"""Concept drift composition (`capymoa.stream.drift`).

Ported from CapyMOA's own Python module `capymoa/stream/drift.py`
(BSD-3-Clause, Copyright (c) CapyMOA developers), with these changes:

* the ``"sigmoid"`` ramp of :class:`GradualDrift` is the one defined in the
  literature (Bifet et al., *Data stream mining: a practical approach*,
  2011, §2.7.1): ``p(n) = 1 / (1 + exp(-4 (n - position) / width))``, so
  12% of the instances at ``start`` and 88% at ``end`` come from the new
  concept. CapyMOA 0.15.1 documents this ramp but implements a steeper one
  clipped at the window edges;
* ``position`` is the number of instances before the drift (as documented):
  across an :class:`AbruptDrift` the first instance of the new concept is
  number ``position + 1``. CapyMOA switches one instance early;
* concept routing is vectorised with NumPy, so ``_take(n)`` (the fast path
  of ``prequential_evaluation``) routes ``n`` instances at once and pulls
  each concept's rows in bulk; ``next_instance()`` makes the same choices;
* there is no MOA backend: ``CLI``/``moa_stream`` raise ``NotImplementedError``.
"""
from __future__ import annotations

import copy
import inspect
import math
from collections import OrderedDict
from itertools import cycle, pairwise

import numpy as np

from ..stream import Stream

#: Named transition ramps. Each maps the signed distance to the drift centre
#: in units of the width, ``(n - position) / width``, to the probability that
#: an instance is drawn from the new concept.
TRANSITION_FUNCTIONS = {
    # 1 / (1 + exp(-4z)) written with tanh, which cannot overflow.
    "sigmoid": lambda z: 0.5 * (1.0 + np.tanh(2.0 * z)),
    "linear": lambda z: np.clip(z + 0.5, 0.0, 1.0),
}


def _resolve_transition_function(transition_function):
    if callable(transition_function):
        return transition_function
    try:
        return TRANSITION_FUNCTIONS[transition_function]
    except KeyError:
        raise ValueError(
            f"Unknown transition_function {transition_function!r}. Use one of "
            f"{sorted(TRANSITION_FUNCTIONS)}, or pass a callable mapping "
            "progress through the window (0.0 to 1.0) to the probability of "
            "the new concept."
        ) from None


class _ConceptNode:
    """Leaf of the composition tree: draws from a single concept."""

    def __init__(self, stream, index):
        self.stream = stream
        self.index = index

    def restart(self):
        self.stream.restart()


class _Transition:
    """Mixes two nodes across a drift. Each transition has its own counter
    and its own random generator and only advances when it is drawn from."""

    def __init__(self, before, after, drift):
        self.before = before
        self.after = after
        self.drift = drift
        tf = getattr(drift, "transition_function", "sigmoid")
        self._named = not callable(tf)
        self.ramp = _resolve_transition_function(tf)
        self.restart()

    def restart(self):
        self._n = 0
        self._rng = np.random.Generator(np.random.PCG64(self.drift.random_seed))
        self.before.restart()
        self.after.restart()

    def probability_of_new_concept(self, n):
        """Probability that instance number ``n`` (1-based; scalar or array)
        is drawn from the new concept."""
        n = np.asarray(n, dtype=np.float64)
        drift = self.drift
        width = drift.width
        if not width:
            return (n > drift.position).astype(np.float64)
        z = (n - drift.position) / width
        if self._named:
            return np.asarray(self.ramp(z), dtype=np.float64)
        # A user ramp maps progress through the window to a probability; it
        # is confined to the window and clipped to [0, 1].
        progress = z + 0.5
        out = np.empty_like(progress)
        for i, p in enumerate(progress.flat):
            out.flat[i] = 0.0 if p <= 0.0 else 1.0 if p >= 1.0 else min(1.0, max(0.0, float(self.ramp(p))))
        return out

    def route(self, m):
        """Choose old (False) or new (True) concept for the next ``m`` draws."""
        n = np.arange(self._n + 1, self._n + m + 1)
        self._n += m
        return self._rng.random(m) < self.probability_of_new_concept(n)

    def has_more_instances(self):
        return _has_more(self.before) or _has_more(self.after)


def _has_more(node):
    if isinstance(node, _Transition):
        return node.has_more_instances()
    return node.stream.has_more_instances()


_ROUTE_CHUNK = 512


def _route(root, m):
    """Leaf index of each of the next ``m`` instances."""
    out = np.empty(m, dtype=np.int64)
    pending = np.arange(m)
    node = root
    while isinstance(node, _Transition) and len(pending):
        new = node.route(len(pending))
        out[pending[new]] = node.after.index
        pending = pending[~new]
        node = node.before
    if len(pending):
        out[pending] = node.index
    return out


def _pull(stream, k):
    """``k`` rows of a concept as arrays."""
    if hasattr(stream, "_take"):
        return stream._take(k)
    rows = [stream.next_instance() for _ in range(k)]
    X = np.array([r.x for r in rows], dtype=np.float64).reshape(k, -1)
    if stream.get_schema().is_regression():
        return X, np.array([r.y_value for r in rows], dtype=np.float64)
    return X, np.array([r.y_index for r in rows], dtype=np.uint32)


class DriftStream(Stream):
    """A stream composed of concepts separated by drifts.

    The definition is a list alternating concepts and drifts, starting and
    ending with a concept, in one of two forms:

    * **positions**: each drift says where it happens
      (``[SEA(function=1), AbruptDrift(position=5000), SEA(function=3)]``);
    * **ranges**: every concept is wrapped in :class:`Concept` with its
      length, drifts carry no position and a :class:`GradualDrift` gives its
      length with ``num_instances``.
    """

    def __init__(self, schema=None, CLI=None, moa_stream=None, stream=None):
        if CLI is not None or moa_stream is not None:
            raise NotImplementedError("DriftStream: there is no MOA backend; define the stream with `stream=[...]`")
        self.stream = stream
        self._validate_stream_definition(self.stream)
        components = list(self.stream)
        self.range_form = self._uses_range_form(components)
        if self.range_form:
            concepts, self.drifts = self._resolve_range_form(components)
        else:
            concepts = components[0::2]
            self.drifts = components[1::2]
            self._check_drifts_are_placed(self.drifts)
        self._leaves = [_ConceptNode(c, i) for i, c in enumerate(concepts)]
        root = self._leaves[0]
        for drift, leaf in zip(self.drifts, self._leaves[1:]):
            root = _Transition(root, leaf, drift)
        self._root = root
        self._concepts = list(concepts)
        self._length = self._declared_length() if self.range_form else None
        self._schema = schema or concepts[0].get_schema()
        self._check_concepts_agree(concepts)
        self._produced = 0
        self._routes = []  # routing decided ahead (it never depends on the data)
        self._route_pos = 0

    def _declared_length(self):
        return sum(c.num_instances for c in self.stream[0::2]) + sum(
            d.width for d in self.drifts if isinstance(d, GradualDrift)
        )

    @property
    def length(self):
        """Number of instances of a range definition; ``None`` for the
        position form (its last concept is open-ended)."""
        return self._length

    def _default_horizon(self):
        if self.range_form:
            return self._declared_length(), False
        positions = [d.position for d in self.drifts]
        if not positions:
            raise ValueError("This DriftStream has no drifts, so there is nothing to estimate a horizon from. Pass one explicitly.")
        gaps = [positions[0]] + [b - a for a, b in pairwise(positions)]
        return positions[-1] + sum(gaps) // len(gaps), True

    def _replay(self, horizon):
        """Concept of each of the first ``horizon`` instances, routed with
        fresh generators (no data is generated)."""
        saved = []

        def save(node):
            if isinstance(node, _Transition):
                saved.append((node, node._n, node._rng))
                node._n = 0
                node._rng = np.random.Generator(np.random.PCG64(node.drift.random_seed))
                save(node.before)

        save(self._root)
        try:
            return _route(self._root, horizon)
        finally:
            for node, n, rng in saved:
                node._n, node._rng = n, rng

    def get_concept_counts(self, horizon: int | None = None):
        """How many of the first ``horizon`` instances come from each concept."""
        if horizon is None:
            horizon, _ = self._default_horizon()
        if horizon < 0:
            raise ValueError(f"horizon must be zero or positive, got {horizon!r}.")
        leaves = self._replay(horizon)
        return np.bincount(leaves, minlength=len(self._leaves)).tolist()

    def describe(self, horizon: int | None = None) -> str:
        """A readable summary of where the first ``horizon`` instances come from."""
        estimated = False
        if horizon is None:
            horizon, estimated = self._default_horizon()
        leaves = self._replay(horizon)
        counts = np.bincount(leaves, minlength=len(self._leaves))
        windows = [(d.start, d.end) for d in self.drifts if isinstance(d, GradualDrift) and d.start is not None]
        pos = np.arange(1, horizon + 1)
        mixing = np.zeros(horizon, dtype=bool)
        for s, e in windows:
            mixing |= (pos > s) & (pos <= e)
        mixed = np.bincount(leaves[mixing], minlength=len(self._leaves))
        declared = [c.num_instances for c in self.stream[0::2]] if self.range_form else None
        form = "range form" if declared else "position form"
        how = "estimated, the final concept is open-ended" if estimated else "from the declared lengths" if declared else "given"
        lines = [f"DriftStream over {horizon} instances, {form}", f"  horizon: {how}", ""]
        header = f"  {'concept':<34}" + (f" {'declared':>9}" if declared else "")
        lines.append(header + f" {'drawn':>8} {'in drift':>9} {'share':>8}")
        for i, concept in enumerate(self._concepts):
            row = f"  {str(concept)[:34]:<34}" + (f" {declared[i]:>9}" if declared else "")
            share = counts[i] / horizon if horizon else 0.0
            lines.append(row + f" {counts[i]:>8} {mixed[i]:>9} {share:>7.1%}")
        lines += ["", "  drifts"] + [f"    {d}" for d in self.drifts]
        return "\n".join(lines)

    @staticmethod
    def _uses_range_form(components):
        wrapped = [isinstance(c, Concept) for c in components[0::2]]
        if all(wrapped):
            return True
        if not any(wrapped):
            return False
        raise ValueError(
            "DriftStream concepts must either all be wrapped in ``Concept`` (the range form) or none of them "
            f"(the position form). Got {sum(wrapped)} wrapped out of {len(wrapped)} concepts."
        )

    @staticmethod
    def _check_drifts_are_placed(drifts):
        for i, drift in enumerate(drifts):
            if drift.position is None:
                raise ValueError(
                    f"{type(drift).__name__} at drift {i} has no position. Give it one, or use the range form "
                    "by wrapping every concept in ``Concept(stream, num_instances=...)``."
                )

    @staticmethod
    def _resolve_range_form(components):
        concepts, drifts, cursor = [], [], 0
        for component in components:
            if isinstance(component, Concept):
                concepts.append(component.stream)
                cursor += component.num_instances
                continue
            if component.position is not None or (isinstance(component, GradualDrift) and component.num_instances is None):
                raise ValueError(
                    f"{type(component).__name__} cannot carry a position in a range definition. "
                    "Use ``AbruptDrift()`` or ``GradualDrift(num_instances=...)``."
                )
            if isinstance(component, GradualDrift):
                width = component.num_instances
                drifts.append(GradualDrift(
                    position=cursor + width // 2, width=width,
                    transition_function=component.transition_function, random_seed=component.random_seed,
                ))
                cursor += width
            else:
                drifts.append(AbruptDrift(position=cursor, random_seed=component.random_seed))
        return concepts, drifts

    @staticmethod
    def _check_concepts_agree(concepts):
        def describe(schema):
            task = "regression" if schema.is_regression() else "classification"
            return {
                "task": task,
                "attributes": schema.get_num_attributes(),
                "numeric attributes": schema.get_num_numeric_attributes(),
                "nominal attributes": schema.get_num_nominal_attributes(),
                "nominal attribute values": schema.get_nominal_attributes(),
                "classes": schema.get_num_classes() if task == "classification" else None,
                "labels": schema.get_label_values() if task == "classification" else None,
            }

        reference = describe(concepts[0].get_schema())
        for i, concept in enumerate(concepts[1:], start=1):
            other = describe(concept.get_schema())
            differences = [f"{k} ({reference[k]!r} vs {other[k]!r})" for k in reference if reference[k] != other[k]]
            if differences:
                raise ValueError(
                    "All concepts in a DriftStream must describe the same learning problem. "
                    f"Concept 0 and concept {i} differ in " + "; ".join(differences) + "."
                )

    @staticmethod
    def _validate_stream_definition(stream):
        if not stream:
            raise ValueError("DriftStream needs a non-empty list of concepts and drifts, e.g. [concept, drift, concept].")

        def kind(component):
            if isinstance(component, Drift):
                return "drift"
            if isinstance(component, (Stream, Concept)):
                return "concept"
            return None

        for i, component in enumerate(stream):
            actual = kind(component)
            if actual is None:
                raise ValueError(
                    f"DriftStream cannot use {type(component).__name__} as a component. Concepts must be "
                    "``Stream`` objects, or ``Concept`` when giving lengths, and drifts must be ``Drift`` objects."
                )
            expected = "concept" if i % 2 == 0 else "drift"
            if actual != expected:
                raise ValueError(
                    "DriftStream expects concepts and drifts to alternate, starting and ending with a concept. "
                    f"Position {i} is a {actual} where a {expected} was expected."
                )

    # -- Stream protocol --------------------------------------------------
    def next_instance(self):
        """The next instance, from the concept in force at this position; StopIteration when the stream has ended."""
        if not self.has_more_instances():
            raise StopIteration("the stream has no more instances")
        self._produced += 1
        if self._route_pos >= len(self._routes):
            self._routes = _route(self._root, _ROUTE_CHUNK).tolist()
            self._route_pos = 0
        leaf = self._leaves[self._routes[self._route_pos]]
        self._route_pos += 1
        return leaf.stream.next_instance()

    def has_more_instances(self):
        """False once the stream has given its length, or when its concepts have no more instances."""
        if self._length is not None and self._produced >= self._length:
            return False
        return _has_more(self._root)

    def get_schema(self):
        """The schema, shared by every concept of the stream."""
        return self._schema

    def restart(self):
        """Go back to the first instance; the same instances and the same transitions follow."""
        self._produced = 0
        self._routes, self._route_pos = [], 0
        self._root.restart()

    def get_moa_stream(self):
        """None: there is no MOA object behind this stream (kept for CapyMOA's interface)."""
        return None

    @property
    def moa_stream(self):
        return None

    def to_moa_stream(self):
        """Not available: raises NotImplementedError, as there is no MOA backend."""
        raise NotImplementedError("DriftStream: there is no MOA backend")

    def _take(self, max_instances):
        """The next rows as arrays: the concept of every row is chosen first,
        then each concept's rows are pulled in one block."""
        if max_instances is None:
            if self._length is None:
                raise ValueError("this DriftStream is infinite (position form): pass max_instances")
            max_instances = self._length
        n = max(0, int(max_instances))
        if self._length is not None:
            n = min(n, self._length - self._produced)
        ahead = np.asarray(self._routes[self._route_pos:self._route_pos + n], dtype=np.int64)
        self._route_pos += len(ahead)
        leaves = np.concatenate([ahead, _route(self._root, n - len(ahead))]) if len(ahead) else _route(self._root, n)
        self._produced += n
        nf = self._schema.get_num_attributes()
        X = np.empty((n, nf))
        y = np.empty(n, dtype=np.float64 if self._schema.is_regression() else np.uint32)
        for i, leaf in enumerate(self._leaves):
            rows = np.flatnonzero(leaves == i)
            if len(rows):
                Xi, yi = _pull(leaf.stream, len(rows))
                if len(yi) != len(rows):
                    raise ValueError(f"concept {i} ran out of instances")
                X[rows] = Xi
                y[rows] = yi
        return X, y

    def get_num_drifts(self):
        """How many drifts the stream has."""
        return len(self.drifts)

    def get_drifts(self):
        """The drifts of the stream, in order."""
        return self.drifts

    def __str__(self):
        return ",".join(str(component) for component in self.stream)


class Concept:
    """A concept and the number of instances it contributes (range form of
    :class:`DriftStream`)."""

    def __init__(self, stream, num_instances: int):
        if num_instances is None or num_instances <= 0:
            raise ValueError(f"Concept needs a positive ``num_instances``, got {num_instances!r}.")
        self.stream = stream
        self.num_instances = num_instances

    def get_schema(self):
        """The schema of the concept's stream."""
        return self.stream.get_schema()

    def __str__(self):
        return f"Concept({self.stream}, num_instances={self.num_instances})"


class Drift:
    """A concept drift in a DriftStream (Bifet et al., 2011, §2.7.1).

    :param position: number of instances before the drift.
    :param width: size of the window of change; 0 or 1 is abrupt.
    """

    def __init__(self, position, width=0, *, random_seed=1):
        self.width = width
        self.position = position
        self.random_seed = random_seed

    def __str__(self):
        kind = "AbruptDrift" if self.width in (0, 1) else "GradualDrift"
        attributes = [
            f"position={self.position}",
            f"width={self.width}" if self.width not in (0, 1) else None,
            f"random_seed={self.random_seed}" if self.random_seed != 1 else None,
        ]
        return f"{kind}({', '.join(a for a in attributes if a is not None)})"


class GradualDrift(Drift):
    """A drift where two concepts overlap.

    Located by ``position`` and ``width``, by ``start`` and ``end``, or (range
    form) by ``num_instances``. The default ``"sigmoid"`` ramp is
    ``1 / (1 + exp(-4 (n - position) / width))``; ``"linear"`` goes from 0 at
    ``start`` to 1 at ``end``; a callable maps progress through the window
    (0 at ``start``, 1 at ``end``) to the probability of the new concept and
    is clipped at the window edges.
    """

    def __init__(self, position=None, width=None, start=None, end=None, *, num_instances=None,
                 transition_function="sigmoid", random_seed=1):
        self.__init_args_kwargs__ = copy.copy(locals())
        styles = {
            "position and width": (position is not None, width is not None),
            "start and end": (start is not None, end is not None),
            "num_instances": (num_instances is not None,),
        }
        complete = [name for name, given in styles.items() if all(given)]
        partial = [name for name, given in styles.items() if any(given) and not all(given)]
        if len(complete) != 1 or partial:
            supplied = ", ".join(
                f"{name}={value!r}"
                for name, value in (("position", position), ("width", width), ("start", start), ("end", end), ("num_instances", num_instances))
                if value is not None
            )
            raise ValueError(
                "GradualDrift needs exactly one of ``position`` and ``width``, ``start`` and ``end``, or "
                f"``num_instances``, to locate the drift. Got {supplied if supplied else 'no arguments'}."
            )
        _resolve_transition_function(transition_function)
        self.transition_function = transition_function
        self.num_instances = num_instances
        if complete == ["num_instances"]:
            self.start = self.end = None
            super().__init__(position=None, width=num_instances, random_seed=random_seed)
            return
        if complete == ["position and width"]:
            self.start = int(position - width / 2)
            self.end = int(position + width / 2)
        else:
            self.start, self.end = start, end
            width = end - start
            position = int((start + end) / 2)
        super().__init__(position=position, width=width, random_seed=random_seed)

    def __str__(self):
        attributes = [
            f"position={self.position}", f"start={self.start}", f"end={self.end}", f"width={self.width}",
            f"random_seed={self.random_seed}" if self.random_seed != 1 else None,
        ]
        return f"GradualDrift({', '.join(a for a in attributes if a is not None)})"


class AbruptDrift(Drift):
    """An instantaneous change of concept after ``position`` instances."""

    def __init__(self, position: int | None = None, random_seed: int = 1):
        self.__init_args_kwargs__ = copy.copy(locals())
        super().__init__(position=position, random_seed=random_seed)

    def __str__(self):
        attributes = [
            f"position={self.position}" if self.position is not None else None,
            f"random_seed={self.random_seed}" if self.random_seed != 1 else None,
        ]
        return f"AbruptDrift({', '.join(a for a in attributes if a is not None)})"


class IndexedCycle:
    """Cycles through an iterable, returning ``(index, item)``."""

    def __init__(self, iterable):
        self._data = list(iterable)
        self._index = -1
        self._cycle = cycle(self._data)

    def __iter__(self):
        return self

    def __next__(self):
        self._index = self._index + 1 if self._index + 1 < len(self._data) else 0
        return self._index, next(self._cycle)


def get_class_and_init_attributes_with_values(obj):
    cls = type(obj)
    init_args = OrderedDict(inspect.signature(cls.__init__).parameters)
    init_args.pop("self")
    return cls, {attr: obj.__init_args_kwargs__[attr] for attr in init_args}


def get_recurrent_concept_drift_stream_list(
    concept_list: list,
    max_recurrences_per_concept: int = 3,
    transition_type_template: Drift | None = None,
    concept_name_list: list | None = None,
) -> list:
    """Concepts cycled ``max_recurrences_per_concept`` times, each recurrence
    with the next instance seed, separated by copies of the template drift
    at multiples of its position. Returns ``(concept_info, stream_list)``."""
    if transition_type_template is None:
        transition_type_template = AbruptDrift(position=5000)
    if not isinstance(transition_type_template, (AbruptDrift, GradualDrift)):
        raise TypeError(f"Unsupported drift transition type: {transition_type_template!s}")
    concept_cycle = IndexedCycle(list(concept_list))
    drift_stream, concept_info = [], []
    info = {i: {"count": 0, "instance_random_seed": None} for i in range(len(concept_list))}
    drift_cls, original_drift_args = get_class_and_init_attributes_with_values(transition_type_template)
    if isinstance(transition_type_template, GradualDrift):
        original_drift_args.update(position=transition_type_template.position, width=transition_type_template.width, start=None, end=None)
    start_of_concept = 0
    for i in range(0, len(concept_list) * max_recurrences_per_concept * 2, 2):
        idx, concept = next(concept_cycle)
        drift_args = copy.deepcopy(original_drift_args)
        drift_args["position"] = int(drift_args["position"] * ((i + 2) / 2))
        drift = drift_cls(**drift_args)
        if info[idx]["count"] >= max_recurrences_per_concept:
            continue
        stream_cls, stream_args = get_class_and_init_attributes_with_values(concept)
        stream_args = copy.deepcopy(stream_args)
        if info[idx]["instance_random_seed"] is None:
            if not isinstance(stream_args.get("instance_random_seed"), int):
                stream_args["instance_random_seed"] = 1
            info[idx]["instance_random_seed"] = stream_args["instance_random_seed"]
        else:
            info[idx]["instance_random_seed"] += 1
        stream_args["instance_random_seed"] = info[idx]["instance_random_seed"]
        info[idx]["count"] += 1
        drift_stream += [stream_cls(**stream_args), drift]
        name = f"concept {idx}" if concept_name_list is None else concept_name_list[idx]
        concept_info.append({"id": name, "start": start_of_concept, "end": drift_args["position"]})
        start_of_concept = drift_args["position"]
    drift_stream.pop()
    return concept_info, drift_stream


class RecurrentConceptDriftStream(DriftStream):
    """Concepts that recur: ``concept_list`` cycled ``max_recurrences_per_concept``
    times with drifts shaped like ``transition_type_template``."""

    def __init__(
        self,
        concept_list: list,
        max_recurrences_per_concept: int = 3,
        transition_type_template: Drift | None = None,
        concept_name_list: list | None = None,
    ):
        if transition_type_template is None:
            transition_type_template = AbruptDrift(position=5000)
        self.concept_info, stream_list = get_recurrent_concept_drift_stream_list(
            concept_list=concept_list,
            max_recurrences_per_concept=max_recurrences_per_concept,
            transition_type_template=transition_type_template,
            concept_name_list=concept_name_list,
        )
        super().__init__(stream=stream_list)


__all__ = [
    "TRANSITION_FUNCTIONS",
    "DriftStream",
    "Drift",
    "AbruptDrift",
    "GradualDrift",
    "Concept",
    "RecurrentConceptDriftStream",
]

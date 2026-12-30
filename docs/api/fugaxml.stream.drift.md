# `fugaxml.stream.drift`

Concept drift composition (`capymoa.stream.drift`).

## `AbruptDrift`

```python
AbruptDrift(position: int | None = None, random_seed: int = 1)
```

An instantaneous change of concept after ``position`` instances.

## `Concept`

```python
Concept(stream, num_instances: int)
```

A concept and the number of instances it contributes (range form of
:class:`DriftStream`).

| Method | What it does |
|---|---|
| `get_schema()` | The schema of the concept's stream. |

## `Drift`

```python
Drift(position, width=0, *, random_seed=1)
```

A concept drift in a DriftStream (Bifet et al., 2011, §2.7.1).

:param position: number of instances before the drift.
:param width: size of the window of change; 0 or 1 is abrupt.

## `DriftStream`

```python
DriftStream(schema=None, CLI=None, moa_stream=None, stream=None)
```

A stream composed of concepts separated by drifts.

The definition is a list alternating concepts and drifts, starting and
ending with a concept, in one of two forms:

* **positions**: each drift says where it happens
  (``[SEA(function=1), AbruptDrift(position=5000), SEA(function=3)]``);
* **ranges**: every concept is wrapped in :class:`Concept` with its
  length, drifts carry no position and a :class:`GradualDrift` gives its
  length with ``num_instances``.

| Method | What it does |
|---|---|
| `describe(horizon: int \| None = None) -> str` | A readable summary of where the first ``horizon`` instances come from. |
| `get_concept_counts(horizon: int \| None = None)` | How many of the first ``horizon`` instances come from each concept. |
| `get_drifts()` | The drifts of the stream, in order. |
| `get_moa_stream()` | None: there is no MOA object behind this stream (kept for CapyMOA's interface). |
| `get_num_drifts()` | How many drifts the stream has. |
| `get_schema()` | The schema, shared by every concept of the stream. |
| `has_more_instances()` | False once the stream has given its length, or when its concepts have no more instances. |
| `next_instance()` | The next instance, from the concept in force at this position; StopIteration when the stream has ended. |
| `restart()` | Go back to the first instance; the same instances and the same transitions follow. |
| `to_moa_stream()` | Not available: raises NotImplementedError, as there is no MOA backend. |

## `GradualDrift`

```python
GradualDrift(position=None, width=None, start=None, end=None, *, num_instances=None, transition_function='sigmoid', random_seed=1)
```

A drift where two concepts overlap.

Located by ``position`` and ``width``, by ``start`` and ``end``, or (range
form) by ``num_instances``. The default ``"sigmoid"`` ramp is
``1 / (1 + exp(-4 (n - position) / width))``; ``"linear"`` goes from 0 at
``start`` to 1 at ``end``; a callable maps progress through the window
(0 at ``start``, 1 at ``end``) to the probability of the new concept and
is clipped at the window edges.

## `RecurrentConceptDriftStream`

```python
RecurrentConceptDriftStream(concept_list: list, max_recurrences_per_concept: int = 3, transition_type_template: Drift | None = None, concept_name_list: list | None = None)
```

Concepts that recur: ``concept_list`` cycled ``max_recurrences_per_concept``
times with drifts shaped like ``transition_type_template``.

| Method | What it does |
|---|---|
| `describe(horizon: int \| None = None) -> str` | A readable summary of where the first ``horizon`` instances come from. |
| `get_concept_counts(horizon: int \| None = None)` | How many of the first ``horizon`` instances come from each concept. |
| `get_drifts()` | The drifts of the stream, in order. |
| `get_moa_stream()` | None: there is no MOA object behind this stream (kept for CapyMOA's interface). |
| `get_num_drifts()` | How many drifts the stream has. |
| `get_schema()` | The schema, shared by every concept of the stream. |
| `has_more_instances()` | False once the stream has given its length, or when its concepts have no more instances. |
| `next_instance()` | The next instance, from the concept in force at this position; StopIteration when the stream has ended. |
| `restart()` | Go back to the first instance; the same instances and the same transitions follow. |
| `to_moa_stream()` | Not available: raises NotImplementedError, as there is no MOA backend. |

## `TRANSITION_FUNCTIONS`

A value: a dict with the keys ['linear', 'sigmoid'].

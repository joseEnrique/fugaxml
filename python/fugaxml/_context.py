"""What a learner computed when it predicted, carried to the moment the label arrives.

Some learners need, at training time, something they produced at prediction
time: `OnlineThresholds` the probabilities it gave, `FoundationAutoML` what
each of its candidates predicted. When the label comes right after the
prediction they can keep it themselves, but with delayed labels or with
evaluation in blocks other predictions happen in between, and two
observations with the same values are different events.

The protocol is optional and has two parts:

- `learner.predict_with_context(instance)` returns `(prediction, context)`.
  The context is opaque to everyone but the learner.
- `learner.train(instance, context=context)` receives it back.

Whoever owns the event (a `DelayedLabels` session, an evaluation loop)
keeps the context next to the observation and drops it when the label
arrives or the observation expires. A learner with only `predict` and
`train` works as before: its context is None and nothing is passed.
"""
from __future__ import annotations

import inspect

_OPTIONAL = ("prediction", "context", "observed")


def accepts(learner) -> frozenset:
    """Which of the optional keywords `prediction`, `context` and `observed` the learner's `train` takes."""
    try:
        parameters = inspect.signature(learner.train).parameters
    except (TypeError, ValueError):
        return frozenset()
    return frozenset(name for name in _OPTIONAL if name in parameters)


def predict(learner, instance):
    """`(prediction, context)`; the context is None for a learner without `predict_with_context`."""
    if hasattr(learner, "predict_with_context"):
        return learner.predict_with_context(instance)
    return learner.predict(instance), None


def train(learner, takes: frozenset, instance, prediction=None, context=None, **extra) -> None:
    """`learner.train(instance)`, with the prediction and the context if its `train` takes them
    (`takes` is `accepts(learner)`, computed once by the caller)."""
    if "prediction" in takes:
        extra["prediction"] = prediction
    if "context" in takes and context is not None:
        extra["context"] = context
    learner.train(instance, **extra)

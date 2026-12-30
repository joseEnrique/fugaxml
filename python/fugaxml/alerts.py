"""From anomaly scores to alerts.

Detectors score on scales of their own. The stages of this module put a
score on one scale and decide when it is an alert:

    model = (
        StandardScaler(schema)
        | RobustRandomCutForest(schema)
        | ConformalScoreCalibrator(window_size=1000)
        | QuantileThreshold(0.995)
    )
    for instance in stream:
        result = model.update(instance)
        if result.alert:
            ...

- Calibrators give a number between 0 and 1, higher for more anomalous:
  `ConformalScoreCalibrator`, `RollingQuantileCalibrator`,
  `GaussianTailCalibrator`, `AnomalyLikelihood`, `SPOTProbabilityCalibrator`.
- Thresholds give an alert: `StaticThreshold`, `QuantileThreshold`,
  `AdaptiveThreshold`, `DynamicThreshold`.
- Rules shape a run of alerts: `Hysteresis`, `ConsecutiveAnomalies`,
  `AlertCooldown`.

Every stage answers for a score from the scores before it and learns it
afterwards, so a score never calibrates itself. The state of the stages
lives in the Rust core; they are saved with `pickle`, alone or inside a
pipeline, and continue where they were.

`AnomalyEnsemble` combines several detectors, `DriftAdaptiveDetector`
replaces a detector when its scores change, and `incident_metrics` counts
what a run of alerts did against labelled incidents.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _core
from .core import Instance

__all__ = [
    "ConformalScoreCalibrator", "RollingQuantileCalibrator", "GaussianTailCalibrator", "AnomalyLikelihood",
    "SPOTProbabilityCalibrator", "StaticThreshold", "QuantileThreshold", "AdaptiveThreshold", "DynamicThreshold",
    "Hysteresis", "ConsecutiveAnomalies", "AlertCooldown", "AnomalyPipeline", "AnomalyEnsemble",
    "DriftAdaptiveDetector", "Alert", "incident_metrics",
]


class Alert(NamedTuple):
    """What a pipeline says of one instance."""

    score: float  # of the detector
    value: float  # after the last calibrator; the score itself when there is none
    alert: bool | None  # None when the pipeline has no threshold


class _Composable:
    """`a | b` makes a pipeline of the two."""

    def __or__(self, other):
        return AnomalyPipeline(self, other)


class _Stage(_Composable):
    """One number in, one number out; the state is in the Rust core."""

    _kind: str

    def _build(self, *parameters) -> None:
        self.native = _core.ScoreStage(self._kind, [float(p) for p in parameters])

    def update(self, score: float) -> float:
        """The answer for `score` from the scores before it, then learning it."""
        return self.native.update(score)

    def transform(self, score: float) -> float:
        """The answer for `score`; changes nothing."""
        return self.native.transform(score)

    def learn(self, score: float) -> None:
        """Learns `score` without answering for it."""
        self.native.learn(score)

    def update_many(self, scores) -> np.ndarray:
        """`update` for each score of an array, in order."""
        return self.native.update_many(np.ascontiguousarray(scores, dtype=np.float64))

    def __str__(self) -> str:
        return type(self).__name__


class Calibrator(_Stage):
    """A stage that gives a number between 0 and 1, higher for more anomalous."""


class Threshold(_Stage):
    """A stage that gives 1.0 for an alert and 0.0 otherwise."""

    @property
    def threshold(self) -> float | None:
        """The score above which the stage alerts now (infinite while it
        cannot alert yet); None for a stage that has no single threshold."""
        return self.native.threshold


class ConformalScoreCalibrator(Calibrator):
    """One minus the conformal p-value of the score among the last
    `window_size` scores: the number of them below it, over their number
    plus one (Laxhammar and Falkman, 2013). If the scores are exchangeable,
    the output is at least `1 - a` for at most a share `a` of them, whatever
    their distribution: `StaticThreshold(0.99)` after it alerts on at most
    1 % of normal data."""

    _kind = "conformal"

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self._build(window_size)


class RollingQuantileCalibrator(Calibrator):
    """The level of the score in the last `window_size` scores: the share
    of them below it, with ties counted by half. Unlike
    `ConformalScoreCalibrator` it reaches 1 for a score above all of the
    window, and a run of equal scores gives 0.5, not 0."""

    _kind = "rolling_quantile"

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self._build(window_size)


class GaussianTailCalibrator(Calibrator):
    """The normal CDF of the score, standardised with the mean and the
    deviation of the last `window_size` scores (None: of all of them). It
    assumes the scores are about normal. With `short_window_size` above 1
    the mean of that many last scores is standardised in place of the score,
    as in Ahmad et al. (2017), which makes the output smoother and no longer
    the probability of one score."""

    _kind = "gaussian_tail"

    def __init__(self, window_size: int | None = None, short_window_size: int = 1):
        self.window_size, self.short_window_size = window_size, short_window_size
        self._build(0 if window_size is None else _positive(window_size, "window_size"), short_window_size)


class AnomalyLikelihood(Calibrator):
    """The anomaly likelihood of Numenta (Ahmad et al., 2017): how unusual
    the mean of the last `short_window_size` scores is under a normal
    distribution of such means, estimated over the last `window_size` scores
    every `reestimation_period` of them. It is 0.5 for the first
    `learning_period + estimation_samples` scores. An unusually low mean
    counts too, and after a score above 0.99999 the next ones are held at
    0.999 while the run lasts, as in NuPIC."""

    _kind = "likelihood"

    def __init__(self, learning_period: int = 288, estimation_samples: int = 100, window_size: int = 8640,
                 reestimation_period: int = 100, short_window_size: int = 10):
        self.learning_period, self.estimation_samples, self.window_size = learning_period, estimation_samples, window_size
        self.reestimation_period, self.short_window_size = reestimation_period, short_window_size
        self._build(learning_period, estimation_samples, window_size, reestimation_period, short_window_size)


class SPOTProbabilityCalibrator(Calibrator):
    """One minus the probability of a score this high, from a generalised
    Pareto tail fitted to the scores above the quantile `level` of the first
    `num_init` (SPOT, Siffer et al., 2017). The output is 0 for a score that
    is not in the tail and passes `1 - q` exactly when the score passes the
    threshold of SPOT for the risk `q`, which `threshold` gives. With
    `depth` above 0 the mean of the last `depth` normal scores is taken off
    first (DSPOT), for scores that drift. At most `max_peaks` scores of the
    tail are kept. Scores above the threshold are not learned."""

    _kind = "spot"

    def __init__(self, q: float = 1e-4, num_init: int = 1000, level: float = 0.98, depth: int = 0, max_peaks: int = 1000):
        self.q, self.num_init, self.level, self.depth, self.max_peaks = q, num_init, level, depth, max_peaks
        self._build(q, num_init, level, depth, max_peaks)

    @property
    def threshold(self) -> float:
        """The score above which SPOT alarms now; infinite during the first `num_init` scores."""
        return self.native.threshold


class StaticThreshold(Threshold):
    """An alert when the score is at least `threshold`."""

    _kind = "static"

    def __init__(self, threshold: float):
        self._threshold = threshold
        self._build(threshold)


class QuantileThreshold(Threshold):
    """An alert when the score is above the quantile `q` of the last
    `window_size` scores. The quantile is the conformal one (the value of
    rank `ceil(q (n + 1))` among `n`), so on exchangeable scores at most a
    share `1 - q` alert; there is no alert while the window is too short to
    have that rank (199 scores for `q=0.995`)."""

    _kind = "quantile"

    def __init__(self, q: float, window_size: int = 1000):
        self.q, self.window_size = q, window_size
        self._build(q, window_size)


class AdaptiveThreshold(Threshold):
    """An alert when the score is more than `k` standard deviations above
    the mean of the last `window_size` scores (None: of all of them), once
    `grace_period` scores have been seen."""

    _kind = "adaptive"

    def __init__(self, k: float = 3.0, window_size: int | None = 1000, grace_period: int = 100):
        self.k, self.window_size, self.grace_period = k, window_size, grace_period
        self._build(k, 0 if window_size is None else _positive(window_size, "window_size"), grace_period)


class DynamicThreshold(Threshold):
    """The nonparametric dynamic threshold of Hundman et al. (2018), one
    score at a time. The scores are smoothed with an exponential average of
    span `span`; over the last `window_size` smoothed scores, the threshold
    is the `mean + z std` (z from 2.5 to 10) that lowers the mean and the
    deviation of what stays below it most, per anomaly it makes; and an
    alert stands only if its run is clearly above the rest (a drop of more
    than `p` in the sorted maxima). Scores must not be negative (a negative
    one counts as 0). It is made for errors of a forecast; on a probability
    from a calibrator it has little to work with."""

    _kind = "dynamic"

    def __init__(self, window_size: int = 2100, span: float = 105.0, p: float = 0.13):
        self.window_size, self.span, self.p = window_size, span, p
        self._build(window_size, span, p)


class Hysteresis(Threshold):
    """An alert that starts when the score reaches `high` and lasts until it
    falls below `low`, so a score that hovers around one threshold does not
    switch the alert on and off."""

    _kind = "hysteresis"

    def __init__(self, high: float, low: float):
        self.high, self.low = high, low
        self._build(high, low)


class ConsecutiveAnomalies(Threshold):
    """After a threshold: an alert only once `count` alerts in a row have come in."""

    _kind = "consecutive"

    def __init__(self, count: int):
        self.count = count
        self._build(count)


class AlertCooldown(Threshold):
    """After a threshold: once an alert has gone out, none for the next `period` instances."""

    _kind = "cooldown"

    def __init__(self, period: int):
        self.period = period
        self._build(period)


def _positive(value, name: str):
    if value < 1:
        raise ValueError(f"{name} must be at least 1, or None")
    return value


def _is_detector(step) -> bool:
    return hasattr(step, "score_instance") and hasattr(step, "train")


class AnomalyPipeline(_Composable):
    """Transforms, a detector and stages, in that order; made with `|`.

    `update(instance)` is the call for a stream: it scores the instance,
    then everything learns from it, and it returns an `Alert`. The pipeline
    is also a detector (`score_instance`, `train`, `predict`,
    `score_then_train`), with the value after its last calibrator as the
    score, so it can be evaluated or put in an `AnomalyEnsemble`.

    Without a detector (`ConformalScoreCalibrator() | StaticThreshold(0.99)`)
    it takes scores in place of instances.
    """

    def __init__(self, *steps):
        flat = [s for step in steps for s in (step.steps if isinstance(step, AnomalyPipeline) else [step])]
        kinds = ["stage" if isinstance(s, _Stage) else "detector" if _is_detector(s) else "transform" if hasattr(s, "update") else None for s in flat]
        if None in kinds:
            raise TypeError(f"{type(flat[kinds.index(None)]).__name__} is not a transform, a detector or a stage")
        if kinds.count("detector") > 1 or kinds != sorted(kinds, key=("transform", "detector", "stage").index):
            raise ValueError("a pipeline is transforms, then one detector, then calibrators and thresholds")
        if "transform" in kinds and "detector" not in kinds:
            raise ValueError("transforms need a detector after them")
        self.steps = flat
        self.transforms = [s for s, k in zip(flat, kinds) if k == "transform"]
        self.detector = next((s for s, k in zip(flat, kinds) if k == "detector"), None)
        self.stages = [s for s in flat if isinstance(s, _Stage)]
        calibrators = [i for i, s in enumerate(self.stages) if isinstance(s, Calibrator)]
        self._value_at = calibrators[-1] + 1 if calibrators else 0  # how many stages make the value
        self.schema = getattr(flat[0], "schema", None)

    def _seen_by_detector(self, instance, learn: bool):
        x = instance.x
        for t in self.transforms:
            x = t.update(x) if learn or not hasattr(t, "transform") else t.transform(x)
        return Instance(self.detector.schema, x) if self.transforms else instance

    def update(self, instance) -> Alert:
        """Scores `instance` (a score, in a pipeline without a detector), learns from it, and says whether it is an alert."""
        score = value = instance if self.detector is None else self.detector.score_then_train(self._seen_by_detector(instance, True))
        out = score
        for i, stage in enumerate(self.stages):
            out = stage.update(out)
            if i + 1 == self._value_at:
                value = out
        return Alert(score, value, bool(out) if len(self.stages) > self._value_at else None)

    def update_many(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """`update` for each row of `X` (each score, without a detector): the scores, the values and the alerts as arrays."""
        if self.detector is None:
            scores = np.ascontiguousarray(X, dtype=np.float64)
        elif not self.transforms and hasattr(getattr(self.detector, "native", None), "score_then_learn"):
            scores = np.asarray(self.detector.native.score_then_learn(np.ascontiguousarray(X, dtype=np.float64)))
        else:
            schema = self.schema
            scores = np.array([self.detector.score_then_train(self._seen_by_detector(Instance(schema, x), True)) for x in np.asarray(X, dtype=np.float64)])
        out = value = scores
        for i, stage in enumerate(self.stages):
            out = stage.update_many(out)
            if i + 1 == self._value_at:
                value = out
        return scores, value, out.astype(bool) if len(self.stages) > self._value_at else None

    def _look(self, instance, upto: int) -> float:
        out = instance if self.detector is None else self.detector.score_instance(self._seen_by_detector(instance, False))
        for stage in self.stages[:upto]:
            out = stage.transform(out)
        return out

    def score_instance(self, instance) -> float:
        """The value `update` would give for `instance`; changes nothing."""
        return self._look(instance, self._value_at)

    def score_then_train(self, instance) -> float:
        """`update(instance)`, returning only its value: the score after the calibrators (the raw score if
        there is none)."""
        return self.update(instance).value

    def train(self, instance) -> None:
        """`update(instance)` without returning the alert: the pipeline scores the instance and learns from it."""
        self.update(instance)

    def predict(self, instance) -> int:
        """1 if `instance` would be an alert now, else 0; changes nothing. Without a threshold: whether the value is above 0.5."""
        if len(self.stages) > self._value_at:
            return int(self._look(instance, len(self.stages)) > 0)
        return int(self.score_instance(instance) > 0.5)

    def __str__(self) -> str:
        return " | ".join(str(s) for s in self.steps)


class AnomalyEnsemble(_Composable):
    """Several detectors as one: the mean, the maximum or the median of
    their scores. Scores of different detectors are on different scales, so
    give each member its calibrator:

        ensemble = AnomalyEnsemble([
            HalfSpaceTrees(schema) | ConformalScoreCalibrator(),
            RobustRandomCutForest(schema) | ConformalScoreCalibrator(),
        ], combine="max")
        model = ensemble | StaticThreshold(0.99)

    Note that the mean or the maximum of calibrated values is no longer
    calibrated itself: put a calibrator after the ensemble for that.
    """

    _COMBINE = {"mean": np.mean, "max": np.max, "median": np.median}

    def __init__(self, members, combine: str = "mean"):
        self.members = list(members)
        if not self.members or not all(_is_detector(m) for m in self.members):
            raise ValueError("an ensemble needs at least one detector, or pipelines that have one")
        if combine not in self._COMBINE:
            raise ValueError(f"combine must be one of {sorted(self._COMBINE)}")
        self.combine, self.schema = combine, self.members[0].schema

    def _combined(self, scores) -> float:
        return float(self._COMBINE[self.combine](scores))

    def score_instance(self, instance) -> float:
        """The scores of the members for the instance, combined (mean, maximum or median); changes nothing."""
        return self._combined([m.score_instance(instance) for m in self.members])

    def score_then_train(self, instance) -> float:
        """Each member scores the instance and then learns from it; returns the scores combined."""
        return self._combined([m.score_then_train(instance) for m in self.members])

    def train(self, instance) -> None:
        """Train every member on the instance."""
        for m in self.members:
            m.train(instance)

    def predict(self, instance) -> int:
        """1 if the combined score of the instance is above 0.5, otherwise 0."""
        return int(self.score_instance(instance) > 0.5)

    def __str__(self) -> str:
        return f"AnomalyEnsemble({self.combine}: {', '.join(str(m) for m in self.members)})"


class DriftAdaptiveDetector(_Composable):
    """A detector that is replaced when its scores change.

        detector = DriftAdaptiveDetector(schema, HalfSpaceTrees, warm_up=1000)

    `detector` is a class or a function that takes the schema and returns a
    detector (`functools.partial` to set parameters). A drift detector
    (`drift_detector`, ADWIN by default) reads the scores; when it reports a
    change, a new detector starts learning beside the current one, which
    keeps scoring for `warm_up` instances more, and then the new one takes
    its place. `drifts` counts the replacements. The first `warm_up` scores
    of the stream are not read: a detector that is starting changes its
    scores by itself.

    This scheme is FugaxML's own. A change in the scores is not always a
    change in the data: a long incident moves them too, and the detector is
    then replaced by one that has seen the incident as normal.
    """

    def __init__(self, schema, detector, drift_detector=None, warm_up: int = 1000, random_seed: int = 1):
        if warm_up < 1:
            raise ValueError("warm_up must be at least 1")
        if drift_detector is None:
            from .drift.detectors import ADWIN
            drift_detector = ADWIN()
        self.schema, self._make, self.drift_detector, self.warm_up = schema, detector, drift_detector, warm_up
        self.random_seed = random_seed
        self.detector, self._next, self._age, self.drifts = detector(schema), None, 0, 0
        self._start = warm_up  # scores of the first detector that are not read: it is still starting

    def score_instance(self, instance) -> float:
        """The score of the current detector for the instance; changes nothing."""
        return self.detector.score_instance(instance)

    def score_then_train(self, instance) -> float:
        """The current detector scores the instance and learns from it; returns the score. The score is
        also given to the drift detector (after the first `warm_up` instances, if it is finite), and a detector
        that is waiting to replace the current one learns from the instance too."""
        score = self.detector.score_then_train(instance)
        if self._next is not None:
            self._next.train(instance)
            self._age += 1
            if self._age >= self.warm_up:
                self.detector, self._next, self.drifts = self._next, None, self.drifts + 1
                self.drift_detector.reset()
        elif self._start:
            self._start -= 1
        elif np.isfinite(score):
            self.drift_detector.add_element(score)
            if self.drift_detector.detected_change():
                self._next, self._age = self._make(self.schema), 0
        return score

    def train(self, instance) -> None:
        """The same as `score_then_train`, without returning the score."""
        self.score_then_train(instance)

    def predict(self, instance) -> int:
        """The `predict` of the current detector for the instance."""
        return self.detector.predict(instance)

    def __str__(self) -> str:
        return f"DriftAdaptiveDetector({self.detector})"


def incident_metrics(alerts, labels, early: int = 0, late: int = 0) -> dict:
    """What a run of alerts did against the incidents of a labelled stream.

    An incident is a run of consecutive positive labels. It is detected when
    an alert falls inside it, or up to `early` instances before its start or
    `late` after its end. A false alarm is a run of consecutive alerts that
    touches no incident.

    Returns a dict with `incidents`, `detected`, `incident_recall`,
    `delays` (for each detected incident, the first alert minus its start,
    in instances), `mean_delay`, `median_delay`, `alert_instances`,
    `alert_episodes`, `false_alarm_episodes`, `false_alarm_instances`,
    `episode_precision` (the share of runs of alerts that touch an incident)
    and `false_alarms_per_1000` (false alarm episodes per 1,000 instances).
    A ratio without a denominator is None.

    The recall is the existence reward of Tatbul et al. (2018) and the
    criterion of the point-adjust protocol (Xu et al., 2018), without the
    rewriting of the labels that inflates point-adjusted F1; none of these
    numbers is comparable with a published point-adjusted F1 or NAB score.
    """
    alerts, labels = np.asarray(alerts).astype(bool), np.asarray(labels).astype(bool)
    incidents, detected, delays, alert_instances, episodes, false_episodes, false_instances = _core.incident_report(alerts, labels, early, late)
    return {
        "incidents": incidents,
        "detected": detected,
        "incident_recall": detected / incidents if incidents else None,
        "delays": delays,
        "mean_delay": float(np.mean(delays)) if delays else None,
        "median_delay": float(np.median(delays)) if delays else None,
        "alert_instances": alert_instances,
        "alert_episodes": episodes,
        "false_alarm_episodes": false_episodes,
        "false_alarm_instances": false_instances,
        "episode_precision": (episodes - false_episodes) / episodes if episodes else None,
        "false_alarms_per_1000": 1000 * false_episodes / len(labels) if len(labels) else None,
    }

"""Drift detectors with CapyMOA's interface."""
from __future__ import annotations

from .. import _core


class ADWIN:
    """ADWIN change detector (`capymoa.drift.detectors.ADWIN` interface).

    Feed values with `add_element`; `detected_change()` tells whether the
    last value triggered a detection. As in CapyMOA/MOA, only **increases**
    of the mean are reported (use `fugaxml.Adwin` to get changes in both
    directions). `detection_index` lists the positions
    (1-based count of elements seen) of all detections.
    """

    def __init__(self, delta: float = 0.002):
        self.delta = float(delta)
        self._adwin = _core.Adwin(delta=self.delta)
        self.reset()

    def reset(self, clean_history: bool = False) -> None:
        """Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count
        `idx`) is kept unless `clean_history` is True."""
        self._adwin.reset()
        self.in_concept_change = False
        self.in_warning_zone = False
        if clean_history or not hasattr(self, "idx"):
            self.detection_index: list[int] = []
            self.warning_index: list[int] = []
            self.data: list[float] = []
            self.idx = 0

    def add_element(self, element: float) -> None:
        """Add one value (for example 0/1 for a right/wrong prediction). A change is reported when the
        window shrinks and its mean went up, as in MOA; its position is then added to `detection_index`."""
        self.data.append(element)
        self.idx += 1
        # MOA's ADWINChangeDetector (what CapyMOA wraps) only reports a change
        # when the window shrinks *and* the estimated mean went up.
        before = self._adwin.mean
        shrunk = self._adwin.update(float(element))
        self.in_concept_change = shrunk and self._adwin.mean > before
        if self.in_concept_change:
            self.detection_index.append(self.idx)

    def detected_change(self) -> bool:
        """True if the last element added signalled a change."""
        return self.in_concept_change

    def detected_warning(self) -> bool:
        """ADWIN has no warning zone: always False."""
        return self.in_warning_zone

    @property
    def estimation(self) -> float:
        """Mean of the current window."""
        return self._adwin.mean

    @property
    def width(self) -> int:
        """Number of elements in the current window."""
        return self._adwin.width

    def get_params(self) -> dict:
        """The parameter of the detector: `{"delta": ...}`."""
        return {"delta": self.delta}

    def __str__(self) -> str:
        return f"ADWIN(delta={self.delta})"


class _NativeDetector:
    """CapyMOA's detector interface over a native `fugaxml.Detector`."""

    _kind = ""

    def __init__(self, **params):
        self._params = params
        self._det = _core.Detector(self._kind, **{k: float(v) for k, v in params.items()})
        self.reset(clean_history=True)

    def reset(self, clean_history: bool = False) -> None:
        """Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count
        `idx`) is kept unless `clean_history` is True."""
        self._det.reset()
        self.in_concept_change = False
        self.in_warning_zone = False
        if clean_history or not hasattr(self, "idx"):
            self.detection_index: list[int] = []
            self.warning_index: list[int] = []
            self.data: list[float] = []
            self.idx = 0

    def add_element(self, element: float) -> None:
        """Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning
        flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`."""
        self.data.append(element)
        self.idx += 1
        self.in_concept_change = self._det.update(float(element))
        self.in_warning_zone = self._det.warning_detected
        if self.in_concept_change:
            self.detection_index.append(self.idx)
        if self.in_warning_zone:
            self.warning_index.append(self.idx)

    def detected_change(self) -> bool:
        """True if the last element added signalled a change."""
        return self.in_concept_change

    def detected_warning(self) -> bool:
        """True if the detector is in its warning zone after the last element added."""
        return self.in_warning_zone

    @property
    def estimation(self) -> float:
        return self._det.estimation

    def get_params(self) -> dict:
        """The parameters given at construction, as a dict."""
        return dict(self._params)

    def __str__(self) -> str:
        return f"{type(self).__name__}({', '.join(f'{k}={v}' for k, v in self._params.items())})"


class DDM(_NativeDetector):
    """Drift Detection Method (`capymoa.drift.detectors.DDM`)."""

    _kind = "ddm"

    def __init__(self, min_n_instances: int = 30, warning_level: float = 2.0, out_control_level: float = 3.0):
        self.min_n_instances, self.warning_level, self.out_control_level = min_n_instances, warning_level, out_control_level
        super().__init__(min_instances=min_n_instances, warning_level=warning_level, drift_level=out_control_level)


class EDDM(_NativeDetector):
    """Early Drift Detection Method (`capymoa.drift.detectors.EDDM`)."""

    _kind = "eddm"

    def __init__(self):
        super().__init__()


class PageHinkley(_NativeDetector):
    """Page-Hinkley test (`capymoa.drift.detectors.PageHinkley`)."""

    _kind = "page_hinkley"

    def __init__(self, min_n_instances: int = 30, delta: float = 0.005, lambda_: float = 50.0, alpha: float = 0.9999):
        self.min_n_instances, self.delta, self.lambda_, self.alpha = min_n_instances, delta, lambda_, alpha
        super().__init__(min_instances=min_n_instances, delta=delta, lambda_=lambda_, alpha=alpha)


class CUSUM(_NativeDetector):
    """CUSUM (`capymoa.drift.detectors.CUSUM`)."""

    _kind = "cusum"

    def __init__(self, min_n_instances: int = 30, delta: float = 0.005, lambda_: float = 50):
        self.min_n_instances, self.delta, self.lambda_ = min_n_instances, delta, lambda_
        super().__init__(min_instances=min_n_instances, delta=delta, lambda_=lambda_)


class HDDMAverage(_NativeDetector):
    """HDDM-A (`capymoa.drift.detectors.HDDMAverage`)."""

    _kind = "hddm_a"

    def __init__(self, drift_confidence: float = 0.001, warning_confidence: float = 0.005, test_type: str = "Two-sided", CLI: str | None = None):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        if test_type not in ("Two-sided", "One-sided"):
            raise ValueError("test_type must be 'Two-sided' or 'One-sided'")
        self.drift_confidence, self.warning_confidence, self.test_type = drift_confidence, warning_confidence, test_type
        super().__init__(drift_confidence=drift_confidence, warning_confidence=warning_confidence, two_sided=test_type == "Two-sided")


class GeometricMovingAverage(_NativeDetector):
    """Geometric moving average chart (`capymoa.drift.detectors.GeometricMovingAverage`)."""

    _kind = "geometric_moving_average"

    def __init__(self, min_n_instances: int = 30, lambda_: float = 1.0, alpha: float = 0.99):
        self.min_n_instances, self.lambda_, self.alpha = min_n_instances, lambda_, alpha
        super().__init__(min_instances=min_n_instances, lambda_=lambda_, alpha=alpha)


class EWMAChart(_NativeDetector):
    """EWMA chart (`capymoa.drift.detectors.EWMAChart`)."""

    _kind = "ewma_chart"

    def __init__(self, min_n_instances: int = 30, lambda_: float = 0.2):
        self.min_n_instances, self.lambda_ = min_n_instances, lambda_
        super().__init__(min_instances=min_n_instances, lambda_=lambda_)


class STEPD(_NativeDetector):
    """STEPD (`capymoa.drift.detectors.STEPD`)."""

    _kind = "stepd"

    def __init__(self, window_size: int = 30, alpha_drift: float = 0.003, alpha_warning: float = 0.05):
        self.window_size, self.alpha_drift, self.alpha_warning = window_size, alpha_drift, alpha_warning
        super().__init__(window_size=window_size, alpha_drift=alpha_drift, alpha_warning=alpha_warning)


class HDDMWeighted(_NativeDetector):
    """HDDM-W (`capymoa.drift.detectors.HDDMWeighted`)."""

    _kind = "hddm_w"

    def __init__(self, drift_confidence: float = 0.001, warning_confidence: float = 0.005, lambda_: float = 0.05,
                 test_type: str = "Two-sided", CLI: str | None = None):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        if test_type not in ("Two-sided", "One-sided"):
            raise ValueError("test_type must be 'Two-sided' or 'One-sided'")
        self.drift_confidence, self.warning_confidence, self.lambda_, self.test_type = drift_confidence, warning_confidence, lambda_, test_type
        super().__init__(drift_confidence=drift_confidence, warning_confidence=warning_confidence, lambda_=lambda_,
                         two_sided=test_type == "Two-sided")


class RDDM(_NativeDetector):
    """Reactive Drift Detection Method (`capymoa.drift.detectors.RDDM`)."""

    _kind = "rddm"

    def __init__(self, min_n_instances: int = 129, warning_level: float = 1.773, drift_level: float = 2.258,
                 max_size_concept: int = 40000, min_size_concept: int = 7000, warning_limit: int = 1400):
        self.min_n_instances, self.warning_level, self.drift_level = min_n_instances, warning_level, drift_level
        self.max_size_concept, self.min_size_concept, self.warning_limit = max_size_concept, min_size_concept, warning_limit
        super().__init__(min_instances=min_n_instances, warning_level=warning_level, drift_level=drift_level,
                         max_size_concept=max_size_concept, min_size_concept=min_size_concept, warning_limit=warning_limit)


class SEED(_NativeDetector):
    """SEED (`capymoa.drift.detectors.SEED`): ADWIN-like test on block
    boundaries with compression of homogeneous blocks. No warning zone.

    MOA only accepts `block_size` in 32..256, `epsilon_prime` in
    0.0025..0.01, `alpha` in 0.2..0.8 and `compress_term` in 50..100; wider
    values work here but have no MOA counterpart to compare with.
    """

    _kind = "seed"

    def __init__(self, delta: float = 0.05, block_size: int = 32, epsilon_prime: float = 0.01, alpha: float = 0.8,
                 compress_term: int = 75):
        self.delta, self.block_size, self.epsilon_prime = delta, block_size, epsilon_prime
        self.alpha, self.compress_term = alpha, compress_term
        super().__init__(delta=delta, block_size=block_size, epsilon_prime=epsilon_prime, alpha=alpha,
                         compress_term=compress_term)


class OPTWIN(_NativeDetector):
    """OPTWIN, optimal sub-window drift detector (`capymoa.drift.detectors.OPTWIN`).

    Port of CapyMOA's Python implementation. Two differences, both
    documented in `docs/DECISIONS.md`:

    * When its window is full (`w_length_max` values without a drift)
      CapyMOA's running sums stop describing the window, because its
      circular list overwrites the oldest value before reading it. Here the
      sums are kept right.
    * The optimal cuts are the largest root of the test equation. CapyMOA's
      `fsolve` finds the same root when `w_length_min >= 30`; below that it
      can return a different cut.

    `empty_w=False` is not supported (CapyMOA accepts it and ignores it).
    `drift_type` lists, as in CapyMOA, the test ("t" or "f") behind every
    warning and drift.
    """

    _kind = "optwin"

    def __init__(self, rigor: float = 0.5, drift_confidence: float = 0.999, warning_confidence: float = 0.9,
                 empty_w: bool = True, w_length_max: int = 1_000, w_length_min: int = 30, minimum_noise: float = 1e-6):
        if not empty_w:
            raise NotImplementedError("empty_w=False is not supported (CapyMOA's OPTWIN ignores the option)")
        self.rigor, self.drift_confidence, self.confidence_warning = rigor, drift_confidence, warning_confidence
        self.w_length_max, self.w_length_min, self.minimum_noise = w_length_max, w_length_min, minimum_noise
        self.empty_w = empty_w
        self.drift_type: list[str] = []
        super().__init__(rigor=rigor, drift_confidence=drift_confidence, warning_confidence=warning_confidence,
                         w_length_max=w_length_max, w_length_min=w_length_min, minimum_noise=minimum_noise)

    def reset(self, clean_history: bool = False) -> None:
        """Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count
        `idx`) is kept unless `clean_history` is True. `drift_type` is emptied."""
        super().reset(clean_history)
        self.drift_type = []

    def add_element(self, element: float) -> None:
        """Add one value and update the change and warning flags. Each warning and each change recorded adds
        to `drift_type` the test that raised it (a warning is always from the t-test, "t")."""
        self.data.append(element)
        self.idx += 1
        self.in_concept_change = self._det.update(float(element))
        self.in_warning_zone = self._det.warning_detected
        # The t-test can raise a warning in the same step in which the
        # F-test signals the drift; CapyMOA records both.
        if self._det.warning_raised:
            self.warning_index.append(self.idx)
            self.drift_type.append("t")
        if self.in_concept_change:
            self.detection_index.append(self.idx)
            self.drift_type.append(self._det.drift_test)

    def get_params(self) -> dict:
        """The parameters of the detector: rigor, drift and warning confidence, and the window length limits."""
        return {"rigor": self.rigor, "drift_confidence": self.drift_confidence,
                "warning_confidence": self.confidence_warning, "w_length_max": self.w_length_max,
                "w_length_min": self.w_length_min}


class STUDD:
    """STUDD, student-teacher unsupervised drift detection
    (`capymoa.drift.detectors.STUDD`; port of CapyMOA's Python class).

    A student classifier learns to reproduce the predictions of the model
    being monitored (the teacher); a drift detector (ADWIN by default)
    watches the stream of agreements (1 = the student predicted what the
    teacher did). No true labels are needed.

    `student` is any classifier of `fugaxml.classifier`; `detector` any
    detector of this module fed with one number per element.
    """

    REQUIRES_FIT = False

    def __init__(self, student, min_n_instances: int = 500, detector=None):
        if detector is None:
            detector = ADWIN()
        self.min_n_instances = min_n_instances
        self.detector = detector
        self.student = student
        self.idx = 0
        self._sync()

    def _sync(self) -> None:
        self.in_concept_change = self.detector.in_concept_change
        self.in_warning_zone = self.detector.in_warning_zone
        self.detection_index = self.detector.detection_index
        self.warning_index = self.detector.warning_index
        self.data = self.detector.data

    def __str__(self) -> str:
        return "STUDD"

    def instance_from_arr(self, x, y):
        """A labelled instance of the student's schema with the teacher's
        prediction as its label."""
        from ..core import LabeledInstance

        return LabeledInstance.from_array(self.student.schema, x, y)

    def add_element(self, instance_x, teacher_prediction) -> None:
        """`instance_x`: an instance or a feature vector; `teacher_prediction`:
        the class index predicted by the monitored model (None = it
        abstained: the element is ignored)."""
        if teacher_prediction is None:
            return
        self.idx += 1
        x = instance_x.x if hasattr(instance_x, "x") else instance_x
        instance = self.instance_from_arr(x, teacher_prediction)
        # The student needs some instances before its agreement is monitored.
        if self.idx >= self.min_n_instances:
            self.detector.add_element(int(self.student.predict(instance) == teacher_prediction))
            self._sync()
        self.student.train(instance)

    def detected_change(self) -> bool:
        """True if the inner detector signalled a change at the last element monitored."""
        return self.in_concept_change

    def detected_warning(self) -> bool:
        """True if the inner detector is in its warning zone."""
        return self.in_warning_zone

    def reset(self, clean_history: bool = False) -> None:
        """Resets the detector (not the student, as in CapyMOA)."""
        self.detector.reset(clean_history=clean_history)
        self.in_concept_change = self.detector.in_concept_change
        self.in_warning_zone = self.detector.in_warning_zone
        if clean_history:
            self.detection_index = self.detector.detection_index
            self.warning_index = self.detector.warning_index
            self.data = self.detector.data
            self.idx = 0

    def get_params(self) -> dict:
        """`str()` of the student and of the inner detector, and `min_n_instances`."""
        return {"student": str(self.student), "min_n_instances": self.min_n_instances, "detector": str(self.detector)}


from .data_drift import (  # noqa: E402  (data-drift detectors, same namespace as in CapyMOA)
    BNDM,
    D3,
    MMD,
    PSI,
    AndersonDarling,
    BaseDataDriftDetector,
    ChiSquare,
    CramerVonMises,
    DataDriftResult,
    EnergyDistance,
    Hellinger,
    JensenShannon,
    KLDivergence,
    KolmogorovSmirnov,
    Wasserstein,
)

__all__ = ["ADWIN", "DDM", "EDDM", "RDDM", "PageHinkley", "CUSUM", "HDDMAverage", "HDDMWeighted", "GeometricMovingAverage",
           "EWMAChart", "STEPD", "SEED", "OPTWIN", "STUDD", "BaseDataDriftDetector", "DataDriftResult", "KolmogorovSmirnov",
           "CramerVonMises", "AndersonDarling", "ChiSquare", "PSI", "KLDivergence", "JensenShannon", "Hellinger",
           "Wasserstein", "EnergyDistance", "MMD", "BNDM", "D3"]

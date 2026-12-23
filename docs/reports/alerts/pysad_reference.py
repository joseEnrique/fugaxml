"""Outputs of PySAD's calibrators on a fixed series of scores, to compare FugaxML's with.

    python pysad_reference.py OUT.npz        (needs pysad; written with 0.10.1)

Each calibrator answers for a score before learning it. The series is noise
with three bursts. `python/tests/test_alerts.py` reads the file.
"""
import sys

import numpy as np
from pysad.transform.postprocessing import NonparametricDynamicThresholdPostprocessor
from pysad.transform.probability_calibration import (
    AnomalyLikelihoodProbabilityCalibrator,
    ConformalProbabilityCalibrator,
    GaussianTailProbabilityCalibrator,
    SPOTProbabilityCalibrator,
)


def scores(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.gamma(2.0, 0.1, size=n)
    for start in (900, 1400, 1800):
        x[start:start + 15] += 1.5
    return x


def before_then_fit(calibrator, xs):
    out = []
    for x in xs:
        out.append(calibrator.transform_partial(x))
        calibrator.fit_partial(x)
    return np.array(out)


def fit_then_decide(postprocessor, xs):
    return np.array([postprocessor.fit_partial(x).transform_partial() > 0 for x in xs])


if __name__ == "__main__":
    xs = scores()
    np.savez_compressed(
        sys.argv[1],
        scores=xs,
        conformal_300=before_then_fit(ConformalProbabilityCalibrator(window_size=300), xs),
        gaussian_tail_500_1=before_then_fit(GaussianTailProbabilityCalibrator(window_size=500, short_window_size=1), xs),
        gaussian_tail_all_10=before_then_fit(GaussianTailProbabilityCalibrator(window_size=None, short_window_size=10), xs),
        likelihood_50_20_500_10_5=before_then_fit(AnomalyLikelihoodProbabilityCalibrator(50, 20, 500, 10, 5), xs),
        likelihood_default=before_then_fit(AnomalyLikelihoodProbabilityCalibrator(), xs),
        spot_1e3_500_95_0_200=before_then_fit(SPOTProbabilityCalibrator(q=1e-3, num_init=500, level=0.95, depth=0, max_peaks=200), xs),
        spot_1e3_500_95_10_200=before_then_fit(SPOTProbabilityCalibrator(q=1e-3, num_init=500, level=0.95, depth=10, max_peaks=200), xs),
        dynamic_300_10=fit_then_decide(NonparametricDynamicThresholdPostprocessor(window_size=300, span=10.0, p=0.13), xs),
        dynamic_500_30=fit_then_decide(NonparametricDynamicThresholdPostprocessor(window_size=500, span=30.0, p=0.13), xs),
    )

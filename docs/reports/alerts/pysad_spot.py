"""PySAD's SPOT on the clean exponential scores of `experiment.py spot`, to compare the alarm rates.

    python pysad_spot.py 1e-4 1000 > pysad_spot.jsonl      (needs pysad; run with 0.10.1)
"""
import numpy as np, sys, json
from pysad.transform.probability_calibration import SPOTProbabilityCalibrator
q, init = float(sys.argv[1]), int(sys.argv[2])
for seed in range(10):
    x = np.random.default_rng(seed).exponential(size=200_000 + init)
    c = SPOTProbabilityCalibrator(q=q, num_init=init)
    p = np.array([c.fit_transform_partial(v) for v in x])
    print(json.dumps({"q": q, "init": init, "seed": seed, "rate_over_q": float((p[init:] > 1 - q).mean() / q), "gamma": c.gamma_, "sigma": c.sigma_, "z_q": c.z_q_, "head": p[init:init+2000].sum()}), flush=True)

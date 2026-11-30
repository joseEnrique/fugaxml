"""Drift streams: accuracy drop and recovery around the drift, fugaxml vs CapyMOA.

For each scenario and seed (1..5; generator instance seeds and drift
random_seed = seed) both libraries build the same DriftStream definition
with their own generators. The prequential predictions of fugaxml's
HoeffdingTree and CapyMOA's HoeffdingTree are taken on both streams, and
accuracy in windows of 500 instances is derived from them.

Outputs:
  drift_raw.csv     config, seed, learner, metric, ours, capymoa
                    metrics: acc_before (instances 8001-10000), acc_min_after
                    (worst window after the drift), drop, recovery (instances
                    after the drift position until a window is back within
                    2 points of acc_before; -1 = never), acc_end (18001-20000),
                    new_concept_share_<a>_<b> (share of instances a..b drawn
                    from the new concept; from the routing, ours vs CapyMOA's
                    get_concept_counts)
  drift_curves.csv  config, seed, learner, library, window_end, accuracy
"""
import csv
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from capymoa_sample import sample  # noqa: E402
from compare_generators import write_arff  # noqa: E402

import capymoa.stream.drift as CD  # noqa: E402
import capymoa.stream.generator as CG  # noqa: E402
from capymoa.classifier import HoeffdingTree as CapyHT  # noqa: E402
from capymoa.evaluation import prequential_evaluation as capy_preq  # noqa: E402
from capymoa.stream import stream_from_file as capy_from_file  # noqa: E402

import fugaxml.stream.drift as D  # noqa: E402
import fugaxml.stream.generator as G  # noqa: E402
from fugaxml.classifier import HoeffdingTree as RsHT  # noqa: E402
from fugaxml.evaluation import prequential_evaluation as rs_preq  # noqa: E402
from fugaxml.stream import _ArrayStream  # noqa: E402

N, POS, WIN = 20000, 10000, 500
SEEDS = [1, 2, 3, 4, 5]
HERE = os.path.dirname(__file__)
TMP = tempfile.mkdtemp(prefix="drift_cmp_")


def CAPY_RAMP(progress):
    """CapyMOA 0.15.1's "sigmoid": 0.01 at the window start, 0.99 at its end."""
    return 1.0 / (1.0 + math.exp(-2.0 * math.log(99.0) * (progress - 0.5)))


def scenario(name, gen, drift, seed):
    if name == "agrawal_f1_f2_abrupt":
        return [gen.AgrawalGenerator(instance_random_seed=seed, classification_function=1),
                drift.AbruptDrift(position=POS, random_seed=seed),
                gen.AgrawalGenerator(instance_random_seed=seed + 50, classification_function=2)]
    if name == "agrawal_f1_f2_gradual2000":
        return [gen.AgrawalGenerator(instance_random_seed=seed, classification_function=1),
                drift.GradualDrift(position=POS, width=2000, random_seed=seed),
                gen.AgrawalGenerator(instance_random_seed=seed + 50, classification_function=2)]
    if name == "agrawal_f1_f2_gradual2000_capyramp":
        # Both libraries with CapyMOA 0.15.1's ramp (passed to ours as a
        # callable), to separate the generators from the ramp shape.
        tf = CAPY_RAMP if gen is G else "sigmoid"
        return [gen.AgrawalGenerator(instance_random_seed=seed, classification_function=1),
                drift.GradualDrift(position=POS, width=2000, random_seed=seed, transition_function=tf),
                gen.AgrawalGenerator(instance_random_seed=seed + 50, classification_function=2)]
    if name == "agrawal_f1_f2_gradual2000_capyramp_p0":
        # Same, without perturbation (removes the effect of MOA's house-value clipping).
        tf = CAPY_RAMP if gen is G else "sigmoid"
        return [gen.AgrawalGenerator(instance_random_seed=seed, classification_function=1, peturbation=0.0),
                drift.GradualDrift(position=POS, width=2000, random_seed=seed, transition_function=tf),
                gen.AgrawalGenerator(instance_random_seed=seed + 50, classification_function=2, peturbation=0.0)]
    if name == "sea_f1_f3_abrupt":
        return [gen.SEA(instance_random_seed=seed, function=1), drift.AbruptDrift(position=POS, random_seed=seed),
                gen.SEA(instance_random_seed=seed + 50, function=3)]
    if name == "sine_f1_f2_gradual1000":
        return [gen.SineGenerator(instance_random_seed=seed, classification_function=1),
                drift.GradualDrift(position=POS, width=1000, random_seed=seed),
                gen.SineGenerator(instance_random_seed=seed + 50, classification_function=2)]
    if name == "stagger_1_2_3_abrupt":
        return [gen.STAGGERGenerator(instance_random_seed=seed, classification_function=1),
                drift.AbruptDrift(position=POS, random_seed=seed),
                gen.STAGGERGenerator(instance_random_seed=seed + 50, classification_function=2),
                drift.AbruptDrift(position=15000, random_seed=seed),
                gen.STAGGERGenerator(instance_random_seed=seed + 60, classification_function=3)]
    raise KeyError(name)


SCENARIOS = ["agrawal_f1_f2_abrupt", "agrawal_f1_f2_gradual2000", "agrawal_f1_f2_gradual2000_capyramp", "agrawal_f1_f2_gradual2000_capyramp_p0", "sea_f1_f3_abrupt", "sine_f1_f2_gradual1000", "stagger_1_2_3_abrupt"]


def windows(pred, y):
    ok = (np.asarray(pred) == np.asarray(y)).astype(float)
    return 100 * ok.reshape(-1, WIN).mean(1)


def curve_metrics(w):
    ends = np.arange(1, len(w) + 1) * WIN
    before = w[(ends > POS - 2000) & (ends <= POS)].mean()
    after = ends > POS
    i_min = np.argmin(np.where(after, w, np.inf))
    rec = -1
    for i in range(i_min, len(w)):
        if w[i] >= before - 2:
            rec = int(ends[i] - POS)
            break
    return {"acc_before": before, "acc_min_after": w[i_min], "drop": before - w[i_min], "recovery": rec,
            "acc_end": w[ends > N - 2000].mean()}


def main():
    raw, curves = [], []
    for name in SCENARIOS:
        for seed in SEEDS:
            ours = D.DriftStream(stream=scenario(name, G, D, seed))
            capy = CD.DriftStream(stream=scenario(name, CG, CD, seed))
            schema = ours.get_schema()
            Xo, yo = ours._take(N)
            Xc, yc = sample(capy, N)
            res = {}
            # fugaxml HT on both
            for lib, X, y in (("ours", Xo, yo), ("capymoa", Xc, yc)):
                r = rs_preq(_ArrayStream(X.copy(), y.astype(np.uint32), schema), RsHT(schema), max_instances=N, store_predictions=True)
                res[("rs_ht", lib)] = windows(r.predictions(), y)
            # CapyMOA HT on both
            path = os.path.join(TMP, f"{name}_{seed}.arff")
            write_arff(path, schema, Xo, yo)
            fo = capy_from_file(path)
            r = capy_preq(fo, CapyHT(fo.get_schema()), max_instances=N, store_predictions=True)
            res[("capy_ht", "ours")] = windows(r.predictions(), yo)
            capy.restart()
            r = capy_preq(capy, CapyHT(capy.get_schema()), max_instances=N, store_predictions=True, store_y=True)
            assert np.array_equal(r.ground_truth_y(), yc)
            res[("capy_ht", "capymoa")] = windows(r.predictions(), yc)
            os.remove(path)
            for learner in ("rs_ht", "capy_ht"):
                mo, mc = curve_metrics(res[(learner, "ours")]), curve_metrics(res[(learner, "capymoa")])
                for k in mo:
                    raw.append([name, seed, learner, k, mo[k], mc[k]])
                for lib in ("ours", "capymoa"):
                    for i, a in enumerate(res[(learner, lib)]):
                        curves.append([name, seed, learner, lib, (i + 1) * WIN, a])
            # Share of the new concept around the drift, from the routing.
            lo_o, lo_c = ours._replay(N), None
            cnt = []
            for a, b in ((POS - 1000, POS), (POS, POS + 1000), (POS + 1000, POS + 2000)):
                so = float((lo_o[a:b] >= 1).mean())
                sc = (capy.get_concept_counts(b)[0] - capy.get_concept_counts(a)[0])
                sc = 1 - sc / (b - a)
                raw.append([name, seed, "-", f"new_concept_share_{a + 1}_{b}", so, sc])
            print(name, seed, flush=True)
    with open(os.path.join(HERE, "drift_raw.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "learner", "metric", "ours", "capymoa"])
        w.writerows(raw)
    with open(os.path.join(HERE, "drift_curves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "learner", "library", "window_end", "accuracy"])
        w.writerows(curves)


if __name__ == "__main__":
    main()

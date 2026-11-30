"""Prequential comparison fugaxml vs CapyMOA 0.15.1 for the reg2 block.

usage: python results/compare.py <case> [<case> ...]    (cases: see CASES)
Appends one row per (case, stream, seed, metric) to results/raw.csv with both
libraries' values and wall-clock seconds; rows already present are skipped,
so an interrupted run can be resumed.
"""
import csv, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import streams  # noqa: E402

import fugaxml.regressor as rr  # noqa: E402
from fugaxml.evaluation import prequential_evaluation as rs_preq  # noqa: E402
from fugaxml.stream import NumpyStream as RsStream  # noqa: E402

RAW = os.path.join(HERE, os.environ.get("RAW", "raw.csv"))
FIELDS = ["case", "stream", "n", "seed", "metric", "ours", "capymoa", "secs_ours", "secs_capymoa", "note"]
SEEDS = [1, 2, 3, 4, 5]
SYNTH = ["linear", "nonlinear", "friedman", "abrupt", "abrupt_up", "recurring"]


def capy():
    import capymoa.evaluation, capymoa.regressor, capymoa.stream
    return capymoa


# case -> (stream list, seeds, ours factory(schema, seed), capymoa factory(schema, seed) or None)
def _cases():
    import capymoa.regressor as cr
    tree50 = "(SelfOptimisingBaseTree -g 50 -c 0.01)"
    return {
        # Defaults of both wrappers (CapyMOA's trees end up with grace 200 / confidence 1e-7).
        "SOKNL_default": (streams.ALL, SEEDS, lambda s, r: rr.SOKNL(s, random_seed=r),
                          lambda s, r: cr.SOKNL(s, random_seed=r)),
        # Same tree parameters on both sides: grace 50 / confidence 0.01 (the documented default).
        "SOKNL_g50": (streams.ALL, SEEDS, lambda s, r: rr.SOKNL(s, random_seed=r),
                      lambda s, r: cr.SOKNL(s, random_seed=r, tree_learner=tree50)),
        # Same tree parameters on both sides: grace 200 / confidence 1e-7 (what CapyMOA runs by default).
        "SOKNL_g200": (streams.ALL, SEEDS,
                       lambda s, r: rr.SOKNL(s, random_seed=r, tree_learner=rr.SOKNLBT(s, grace_period=200, split_confidence=1e-7)),
                       lambda s, r: cr.SOKNL(s, random_seed=r)),
        # Fixed k = 10 (self-optimising off), same trees.
        "SOKNL_fixed_k10": (SYNTH, SEEDS[:3], lambda s, r: rr.SOKNL(s, random_seed=r, disable_self_optimising=True),
                            lambda s, r: cr.SOKNL(s, random_seed=r, tree_learner=tree50, disable_self_optimising=True)),
        # Our SOKNL against our own ARF regressor (what the k nearest leaves add).
        "SOKNL_vs_our_ARFReg": (streams.ALL, SEEDS, lambda s, r: rr.SOKNL(s, random_seed=r),
                                None),
        "SOKNLBT": (streams.ALL, SEEDS, lambda s, r: rr.SOKNLBT(s, random_seed=r),
                    lambda s, r: cr.SOKNLBT(s, random_seed=r)),
        # The seed is the random_state of the scikit-learn tree template (ties between cuts).
        "ShrubsRegressor": (streams.ALL, SEEDS, lambda s, r: rr.ShrubsRegressor(s, sk_dt=_dt(r)),
                            lambda s, r: cr.ShrubsRegressor(s, sk_dt=_dt(r))),
        # Against CapyMOA's code with its two window defects patched (results/shrubs_reference.py).
        "ShrubsRegressor_vs_patched": (streams.ALL, SEEDS, lambda s, r: rr.ShrubsRegressor(s, sk_dt=_dt(r)),
                                       lambda s, r: _fixed()(s, sk_dt=_dt(r))),
    }


def _dt(seed):
    from sklearn.tree import DecisionTreeRegressor
    return DecisionTreeRegressor(splitter="best", max_depth=None, random_state=seed)


def _fixed():
    from shrubs_reference import FixedShrubsRegressor
    return FixedShrubsRegressor


def run_ours(make, X, y, seed):
    s = RsStream(X, y, target_type="numeric")
    learner = make(s.get_schema(), seed)
    t = time.perf_counter()
    res = rs_preq(s, learner, window_size=1000)
    return res.cumulative, time.perf_counter() - t


def run_capy(make, X, y, seed):
    c = capy()
    s = c.stream.NumpyStream(X, y, target_type="numeric")
    learner = make(s.get_schema(), seed)
    t = time.perf_counter()
    res = c.evaluation.prequential_evaluation(s, learner, window_size=1000)
    return res.cumulative, time.perf_counter() - t


def main(cases):
    done = set()
    if os.path.exists(RAW):
        with open(RAW) as f:
            done = {(r["case"], r["stream"], r["seed"]) for r in csv.DictReader(f)}
    new = not os.path.exists(RAW)
    table = _cases()
    with open(RAW, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for case in cases:
            names, seeds, ours, theirs = table[case]
            for name in names:
                X, y = streams.get(name)
                for seed in seeds:
                    if (case, name, str(seed)) in done:
                        continue
                    a, ta = run_ours(ours, X, y, seed)
                    if theirs is None:  # our ARF regressor as the reference
                        b, tb = run_ours(lambda s, r: rr.AdaptiveRandomForestRegressor(s, random_seed=r), X, y, seed)
                    else:
                        try:
                            b, tb = run_capy(theirs, X, y, seed)
                        except Exception as e:  # noqa: BLE001  (CapyMOA crashing is a result too)
                            b, tb = None, float("nan")
                            note = f"capymoa raised {type(e).__name__}: {e}"[:200]
                    for m in ("rmse", "r2"):
                        w.writerow(dict(case=case, stream=name, n=len(y), seed=seed, metric=m, ours=getattr(a, m)(),
                                        capymoa=float("nan") if b is None else getattr(b, m)(), secs_ours=round(ta, 3),
                                        secs_capymoa=round(tb, 3), note="" if b is not None else note))
                    f.flush()
                    ref = float("nan") if b is None else b.rmse()
                    print(case, name, seed, f"rmse ours {a.rmse():.4f} ref {ref:.4f}  {ta:.1f}s / {tb:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

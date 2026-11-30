# results/ of the reg2 block (SOKNL, SOKNLBT, ShrubsRegressor)

All runs: CapyMOA 0.15.1 (main venv), fugaxml from this copy, prequential
evaluation (test then train), cumulative RMSE and R² (the evaluators of both
libraries compute the same metrics). Times are wall-clock seconds of one run on
a shared 4-core machine with other jobs running: informal.

| file | what |
|---|---|
| `streams.py` | the 8 streams: `linear`, `nonlinear`, `abrupt` (mean target goes down), `abrupt_up` (goes up), `recurring` (from `python/tests/test_regtree.py`, 10,000 rows), `friedman` (Friedman #1, 10 features, 10,000 rows), `fried` (CapyMOA's Fried, first 20,000 of 40,768 rows) and `bike` (CapyMOA's Bike, 17,379 rows). `fried`/`bike` are downloaded by `capymoa.datasets` into `data/` and cached as `.npz`. |
| `compare.py` | runs one or more *cases* (see `_cases()`) over streams × seeds and appends to `raw.csv` (or `$RAW`). Resumable. |
| `raw.csv` | SOKNL and SOKNLBT: one row per case × stream × seed × metric with `ours`, `capymoa` (the reference), `secs_ours`, `secs_capymoa`. |
| `raw_shrubs.csv` | the same for ShrubsRegressor (column `note` records CapyMOA crashing). |
| `summarize.py` → `summary.md` | mean ± sd over seeds, ratio, verdict per case × stream. |
| `shrubs_reference.py` | CapyMOA's own ShrubsRegressor with three defects patched textually (int32 targets, window full one step early, (B,B) broadcasting of the gradient). |
| `shrubs_port_check.py` → `shrubs_port_check.csv`, `.log` | our port vs that reference: A) exact on one-attribute streams, B) 5-seed means on 8 streams. |
| `probes/` | the black-box probes of MOA's SOKNL (fields, methods, `getDistanceFromCentroid`, `getKNLPrediction`, evaluators) and of CapyMOA's Shrubs (shapes of the gradient, ties, scale of the target). |
| `compare_*.log` | console output of the comparison runs. |

Cases in `raw.csv`:
* `SOKNLBT`: tree alone, default parameters, seeds 1-5.
* `SOKNL_default`: both wrappers with their defaults (CapyMOA's trees then use grace 200 / confidence 1e-7 because its wrapper drops the options of the default SOKNLBT; ours use 50 / 0.01 as the signature documents).
* `SOKNL_g50`: both with grace 50 / confidence 0.01 (CapyMOA via `tree_learner="(SelfOptimisingBaseTree -g 50 -c 0.01)"`).
* `SOKNL_g200`: both with grace 200 / confidence 1e-7.
* `SOKNL_fixed_k10`: self-optimising off, k = 10, grace 50 (synthetic streams, seeds 1-3).
* `SOKNL_vs_our_ARFReg`: our SOKNL against our AdaptiveRandomForestRegressor (column `capymoa` holds the ARF).

Cases in `raw_shrubs.csv` (seed = `random_state` of the scikit-learn tree template on both sides):
* `ShrubsRegressor`: ours vs CapyMOA as shipped.
* `ShrubsRegressor_vs_patched`: ours vs `shrubs_reference.py` (CapyMOA with its defects fixed but raw-scale steps).

Regenerate (from the copy root, after `maturin develop --release`):

    python results/compare.py SOKNLBT SOKNL_g50 SOKNL_default SOKNL_vs_our_ARFReg SOKNL_g200 SOKNL_fixed_k10
    RAW=raw_shrubs.csv python results/compare.py ShrubsRegressor ShrubsRegressor_vs_patched
    python results/shrubs_port_check.py
    python results/summarize.py

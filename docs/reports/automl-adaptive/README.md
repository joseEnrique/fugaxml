# automl2: raw data and scripts

AdaptiveModelSelection (AMS, fugaxml's own online model selector) against
CapyMOA 0.15.1's `capymoa.automl` (SuccessiveHalving, Bandit, AutoClass), our
ports of them, and every single candidate; plus AutoML for regression
(fugaxml only: CapyMOA has none). All runs on this machine (16 cores,
7.7 GB RAM).

| File | What it is |
|---|---|
| `common.py` | paths, CSV writer (one row per experiment x method x library x seed x metric) |
| `make_streams.py` | generates `data/rbf_abrupt.arff` and `data/sine_gradual.arff` with fugaxml's generators and `DriftStream` |
| `data/sea_drift.arff`, `data/agrawal_drift.arff` | copies of `docs/reports/automl/data/` (generated with CapyMOA by the first AutoML block) |
| `data/rbf_abrupt.arff` | RandomRBF (10 attributes, 3 classes, 50 centroids), model seeds 1 -> 2 -> 3, abrupt drifts at 5000 and 10000, 15000 rows (md5 96213571...) |
| `data/sine_gradual.arff` | Sine functions 1 -> 3 -> 2, gradual drifts (width 2000) at 5000 and 10000, 15000 rows (md5 93c948c4...) |
| `configs/` | CapyMOA notebook's AutoClass JSON files (unchanged copies) |
| `run_cls.py` | one classification experiment with one library; appends to `raw/<exp>.csv` (docstring lists the experiments) |
| `run_reg.py` | one regression experiment (fugaxml); appends to `raw/reg_<exp>.csv` (rmse, mae, r2 rows) |
| `import_previous.py` | imports the CapyMOA rows already measured by the first AutoML block (`docs/reports/automl/raw/exp1-4.csv`, same files and settings) into `raw/` |
| `explore_ams.py` | AMS settings sweep (window sizes x vote sizes x ADWIN on/off) -> `raw/explore_ams.csv` |
| `run_capymoa.sh`, `run_capymoa_agrawal.sh`, `run_fugaxml.sh`, `rerun_reg_ams.sh` | the batches (CapyMOA ~3 h; fugaxml ~1 h). `rerun_reg_ams.sh` re-measured the regression AMS rows after the warm-up median was added (the earlier AMS rows were deleted) |
| `summarize.py` -> `summary.md` | all tables of the report |
| `raw/*.log` | console logs |

CSV columns: `experiment, stream, method, library, seed, instances, metric,
value, wall_s, cpu_s, n_jobs, note`. Accuracy in %, `wall_s`/`cpu_s` as
reported by each library's `prequential_evaluation` (stream reading +
test-then-train loop; model construction excluded).

Method names: `AMS` = `AdaptiveModelSelectionClassifier()` with its defaults
(window sizes 250/500/1000/2000 x vote sizes 1/3/5, chosen online; ADWIN
delta 0.002; no resets); `AMS_reset2` resets the 2 worst candidates at each
detected drift; `AMS_nodrift` disables the ADWIN; `AMS_w1000_m1`,
`AMS_w500_m3` are fixed policies. `_bs` suffix: candidates built with
`random_seed` 1..5 (both libraries); without it each library's default seeds.
`single:<candidate>` / `single_bs:<candidate>` = the candidate alone.
CapyMOA's Bandit and AutoClass ignore their seed (Python's global `random`,
MOA's unseeded generator): their 5 runs are repeats (`run0..run4`).

Regenerate: `python make_streams.py`, `python import_previous.py`,
`./run_capymoa.sh`, `./run_fugaxml.sh`, `python explore_ams.py`,
`python summarize.py`.

Load note: the CapyMOA batch (two JVM processes) and the fugaxml batch
ran at the same time on the 16 cores; one-thread fugaxml timings are
therefore slightly pessimistic, and the `16 threads` rows compete with the
JVMs for cores.

Agrawal / CapyMOA: the AutoClass process was killed three times (memory,
7.7 GB machine shared with other JVMs and the test suite), so CapyMOA's
AutoClass has 4 runs there (run0-run3; MOA ignores the seed, so they are
repeats). The CapyMOA single-candidate runs on Agrawal were stopped after the
first ones (context only; the "best single candidate" of the report is
fugaxml's).

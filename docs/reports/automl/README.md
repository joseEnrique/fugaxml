# AutoML comparison: raw data and scripts

Everything here compares `fugaxml.automl` with `capymoa.automl` (CapyMOA
0.15.1, installed in the main venv) on this machine, reproducing the
experiments of CapyMOA's AutoML notebook
(<https://capymoa.org/notebooks/automl/automl.html>).

| File | What it is |
|---|---|
| `common.py` | paths, the per-run measurement (`prequential_evaluation` of each library) and the CSV writer |
| `make_streams.py` | generates the notebook's drift streams once with CapyMOA and writes them to `data/` |
| `data/sea_drift.arff` | SEA f1 -> abrupt(3000) -> SEA f3 -> gradual(6000, width 2000) -> SEA f1, 8000 rows (md5 e5f33057...) |
| `data/agrawal_drift.arff` | Agrawal f1 -> f2 (10000) -> f3 (20000) -> f4 (30000), abrupt, 40000 rows (md5 f689a8b4...) |
| `configs/settings_autoclass.json`, `configs/enhanced_autoclass_config.json` | the notebook's AutoClass configuration files, unchanged |
| `automl_compare.py` | runs one experiment with one library and appends rows to `raw/<exp>.csv` |
| `run_capymoa.sh` | all experiments with CapyMOA, sequentially |
| `run_fugaxml.sh` | all experiments with fugaxml (one thread, then all cores) |
| `raw/exp*.csv` | one row per experiment x method x library x run: accuracy (%), wall and CPU seconds, n_jobs, note |
| `raw/capymoa_batch.log`, `raw/fugaxml_batch.log` | console logs of the runs |
| `diag_exp4_sh.py` -> `raw/diag_exp4_sh.txt` | which candidate each library's SH predicts with on exp4, and the candidates' accuracies |
| `summarize.py` -> `summary.md` | tables: mean (min-max) accuracy and mean time per method and library |

Experiments (see the docstring of `automl_compare.py`):

* `exp1`: Electricity, 20,000 rows, window 2500: AutoClass (`settings_autoclass.json`,
  base classifiers KNN, HAT, HT) and single HT/HAT/KNN/NB.
* `exp1b`: as exp1 but the configuration without `kNNwithPAWandADWIN` (which
  fugaxml does not have), so that both libraries search the same space.
* `exp2`: Electricity, 20,000 rows: SuccessiveHalving (budget 40,000, eta 2,
  min_models 1) and Bandit (epsilon 0.1, burn-in 150) over 75 HoeffdingTree
  configurations; default HT. `Bandit_burnin2` (fugaxml only) uses
  `burn_in=2`, which is what CapyMOA's 150 *pulls* amount to with 75 arms.
* `exp3`: Electricity, 8000 rows, window 2000, 14 mixed models: AutoClass
  (`enhanced_autoclass_config.json`), SH (budget 8000, min_models 2), Bandit
  (epsilon 0.3), and the default single models.
* `exp4`: the SEA drift stream, 8000 rows, window 500, the same 14 models,
  SH budget 24,000.
* `exp5`: the Agrawal drift stream, 40,000 rows, window 4000: AutoClass
  (`settings_autoclass.json`) and single HT/HAT/KNN/NB.

Seeds: fugaxml's randomised selectors use `random_seed` 0..4 (AutoClass)
and 1..5 (Bandit). CapyMOA's AutoClass and BanditClassifier ignore the seed
(MOA's AutoClass draws from an unseeded generator; the bandit uses Python's
global `random`), so CapyMOA's 5 runs are repeated runs with the same
arguments (`seed` = `run0`..`run4`). Base learners use each library's default
seeds.

Regenerate: `./run_capymoa.sh` (about 45 minutes) and `./run_fugaxml.sh`
(a few minutes), then `python summarize.py`. `make_streams.py` regenerates
the ARFF files (deterministic).

`SuccessiveHalving_baseseeds` (exp3, exp4): successive halving with the
randomised candidates (ARF, LB, SRP) built with `random_seed` 1..5 in both
libraries, to measure how much the selection depends on the candidates'
randomness (added after the first batch; both scripts include it).

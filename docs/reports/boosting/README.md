# results/ — gradient-based tree learners vs CapyMOA 0.15.1

All numbers in REPORT.md come from the files here.

| File | What |
|---|---|
| `compare.py` | The comparison driver. `python results/compare.py ALGO [--n N] [--seeds S] [--datasets a,b] [--libs fugaxml,capymoa]`. Runs CapyMOA's and fugaxml's learner (same class name, same defaults) through each library's `prequential_evaluation` on the same data and appends one CSV row per algorithm × data set × seed × metric: both values, both wall times (seconds, whole prequential run) and the fraction of identical predictions. Classification: the six ARFF files of the brief (`$R/benchmarks/data/...`, first N rows). Regression: synthetic streams generated in `synth()` (`linear`: 5 attributes, linear target + N(0, 0.1²) noise; `friedman`: Friedman #1 + N(0,1); `drift`: Friedman #1 on attributes 0–4, switching abruptly at N/2 to the same function of attributes 5–9). Regression data seeds are 1..S; randomised learners get `random_seed` = 1..S (same seed for both libraries; their random streams are of course unrelated). |
| `sgt.csv`, `sgt_reg.csv` | `StochasticGradientTree` classifier (50,000 rows, deterministic: one run) and regressor (20,000 rows, data seeds 1–5). Regenerate: `python results/compare.py sgt --n 50000` and `python results/compare.py sgt_reg --n 20000`. |
| `sgt_run.log` | Console output of that run (same rows, tab separated). |
| `sgbt.csv`, `sgbt_run.log` | `StreamingGradientBoostedTrees`, defaults (100 FIMT-DD trees per class chain), seeds 1–5: sea and electricity 20,000 rows, rbf20, covtype and airlines 3000 rows (CapyMOA's default SGBT is killed for lack of memory beyond ~4500 rows of rbf20 on this 7.7 GB machine). `for d in sea electricity; do python results/compare.py sgbt --n 20000 --seeds 5 --datasets $d; done; for d in rbf20 covtype airlines; do python results/compare.py sgbt --n 3000 --seeds 5 --datasets $d; done` |
| `sgbt10.csv`, `sgbt10_run.log`, `sgbt10_err.log` | SGBT with `boosting_iterations=10` (other defaults), 20,000 rows, seeds 1–10 (sea 1–30): `python results/compare.py sgbt10 --n 20000 --seeds 10` then `--seeds 20 --seed-start 11 --datasets sea`. The error log records CapyMOA failing on `mixed` (NullPointerException in MOA's FIMTDD, missing values). |
| `sgbr.csv`, `sgbr_run.log` | `StreamingGradientBoostedRegression`, defaults (10 × OzaBag of 10 FIMT-DD), 20,000 rows, data and learner seeds 1–5: `python results/compare.py sgbr --n 20000 --seeds 5`. |
| `summary.py`, `summary.md` | Aggregates the CSVs (mean ± std over seeds, per data set and metric): `python results/summary.py > results/summary.md`. |
| `probe/` | Black-box probes of MOA's objects through JPype reflection (no MOA source was read): `p*.py` StochasticGradientTree (discretiser `p3`/`p9`, loss mean/variance and the wrong pooled variance `p8`, split test `p10`, resplit timing `p11`–`p13`, regression `p14`, MOA tree shapes `p15`), `q*.py` StreamingGradientBoostedTrees (structure `q1`–`q3`, scores and learning rate `q4`/`q5`, subspace sizes and skipping `q6`, balanced subspaces `q7`/`q11`, one-hot encoding `q8`–`q10`); `*.json` are state dumps written by p6, p7, p12. Each prints what it found; `h.py` holds the reflection helpers. |

Timings are informal: one machine (16 cores), other jobs running at times.
CapyMOA's SGBT trains its class chains in parallel (about 6 cores busy,
measured with `time`: 94 s user for 15 s real on 3000 covtype rows); ours does
the same with rayon when there is more than one chain. SGT is single-threaded
in both.

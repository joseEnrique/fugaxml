# Stream clustering: fugaxml vs CapyMOA, result files

All files were produced in this copy (`.work/cluster`) with CapyMOA 0.15.1.
Run every command after `. env.sh && cd $W` (it sets `R` to the main repo
for the ARFF files and puts the right `python` on PATH).

| File | What it is |
|---|---|
| `compare_cluster.py` | The comparison harness (same file as `benchmarks/compare_cluster.py`). Streams, algorithms, metrics and the protocol are described in its docstring and in `REPORT.md`. |
| `cluster_raw.csv` | Every measurement: one row per data set (`stream`) × generated stream (`variant`, data seed 0-4 for the synthetic families, 0 for the ARFF files) × clusterer (`algo`) × k-means seed (`seed`, empty when there is none) × checkpoint (instances seen) × metric. Columns `ours`, `capymoa` (CapyMOA fed a constant label), `capymoa_label_leak` (CapyMOA fed the true label, not for the `+km` rows), `sec_ours`, `sec_capymoa` (training+snapshot time of that whole run), `common` (True when both libraries had at least one cluster at that checkpoint; only those rows enter the averages). Metrics: `ssq` (mean squared distance to the nearest center, lower is better), `purity`, `ari` (higher is better), `k` (clusters found), `k_true` (true classes in the window). |
| `cluster_summary.json` | Averages per data set × clusterer (mean over checkpoints, then over k-means seeds and generated streams), with spreads (`*_std`) and per-variant details. |
| `cluster_run.log` | One line per data set × clusterer printed by the run: ours/CapyMOA for each metric, checkpoints used, mean seconds. |
| `make_table.py`, `cluster_table.md` | The Markdown table of `REPORT.md`, generated from `cluster_summary.json` (`python results/make_table.py > results/cluster_table.md`). |
| `speed_cluster.py`, `speed_cluster.csv` | Informal speed: training time on 20,000 2-D points, one run each (fugaxml block, fugaxml instance by instance, CapyMOA instance by instance). |

Regenerate (about 15-25 minutes, dominated by CapyMOA):

    python results/compare_cluster.py --out results/cluster_summary.json --raw results/cluster_raw.csv | grep -v Warn > results/cluster_run.log
    python results/speed_cluster.py > results/speed_cluster.csv
    python results/make_table.py > results/cluster_table.md

`--quick` runs smaller streams (for a smoke test); `--algos` and `--streams`
select subsets; `--no-leak` skips the leaked-label CapyMOA runs.

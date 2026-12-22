# Benchmarks

Two levels:

* **Microbenchmarks (Criterion)**, Rust only: `cargo bench -p fugaxml`
  (source in `crates/fugaxml/benches/micro.rs`).
* **Comparison with CapyMOA (MOA/Java) and River** on the same files:
  `python benchmarks/compare.py`.

## Reproducing the comparison

```bash
# requirements: Rust toolchain, Python >= 3.9, a JDK >= 17 on PATH (JAVA_HOME)
cargo build --release -p fugaxml           # CLI: generates the datasets
pip install maturin numpy pytest psutil capymoa river   # capymoa needs torch (CPU is enough)
maturin develop --release                      # installs fugaxml into the environment
python benchmarks/compare.py                   # full suite (~1 h on the reference machine)
python benchmarks/compare.py --quick           # quick test (instances / 20, 10-tree ARF)
python benchmarks/compare.py --only arf        # filter by run name
python benchmarks/compare.py --summarise benchmarks/results/<tag>   # rebuilds summary.md
```

Output in `benchmarks/results/<tag>/`: `raw.jsonl` (one JSON line per
repetition, with everything measured), `environment.json` (CPU, memory, OS,
versions), `suite.json` (exact list of runs) and `summary.md`.

A single run:

```bash
python benchmarks/run_one.py --lib capymoa --model arf --data benchmarks/data/rbf20.arff \
    --max-instances 100000 --trees 100 --jobs 1 --reps 3
```

## Data

Generated deterministically by the CLI (`fugaxml gen ...`, arguments
in `compare.py::DATASETS`) and written as ARFF. **The three libraries read
the same file, in the same order**; when a run uses fewer instances, they are
the first N rows for all of them.

| File | Rows | Features | Classes | Characteristics |
|---|---:|---|---:|---|
| `rbf20.arff` | 200,000 | 20 numeric | 5 | 50 Gaussian centroids; all are redrawn every 50,000 rows (abrupt drift) |
| `sea.arff` | 200,000 | 3 numeric | 2 | SEA concepts, threshold change every 50,000 rows, 10 % noise |
| `mixed.arff` | 200,000 | 3 numeric + 3 nominal | 3 | 5 % missing values, 5 % noise |

Numbers are written with Rust's shortest round-trip format: re-reading the
ARFF yields bit-for-bit the same `f64` values.

## Matched configuration

| | fugaxml | CapyMOA 0.15 (MOA) | River 0.27 |
|---|---|---|---|
| NB | `NaiveBayes` | `NaiveBayes` | `GaussianNB` |
| HT | `grace_period=200, split_confidence=1e-7, tie_threshold=0.05`, info gain, Gaussian observer with 10 points, adaptive NB leaves, pre‑pruning on, 32 MiB | the same, set explicitly (CapyMOA's defaults differ from MOA's: `confidence=1e-3`, pre‑pruning off and `stop_mem_management=True`) | `delta=1e-7, tau=0.05, GaussianSplitter(10), nba, merit_preprune, max_size=32` |
| OzaBag | 10 × HT, Poisson(1) | `OnlineBagging(ensemble_size=10, base_learner=HT)` | `BaggingClassifier(HT, n_models=10)` |
| ARF | 100 trees (`grace_period=50, split_confidence=0.01`, NBA), 60 % of features per leaf, Poisson(6), ADWIN 1e‑3 / 1e‑2, weighted vote, background trees | `AdaptiveRandomForestClassifier(ensemble_size=100, max_features=0.6, lambda_param=6)` = MOA defaults | `ARFClassifier(n_models=100, max_features=round(0.6·M), lambda_value=6, ADWIN(1e-3), ADWIN(1e-2), grace_period=50, delta=0.01)` |
| Precision | `f64` | `double` | Python `float` |

## What is measured and how

* **One process per run.** Each combination (library, model, dataset,
  mode, threads) runs in a fresh process: startup and peak RSS
  (`VmHWM` from `/proc/self/status`) belong to that library only.
  `ru_maxrss` is not used because on Linux a child process inherits the
  parent's high-water mark.
* **Prequential** (`seconds`):
  * fugaxml: `model.prequential(X, y)`, full loop in Rust over the
    already loaded arrays; `end_to_end_seconds` adds reading the ARFF.
  * CapyMOA: `prequential_evaluation(stream, learner)` with the **optimised
    Java loop** (`optimise=True`, MOA ARFF stream). Its
    `wallclock()` **includes the lazy ARFF parsing**; that is why a
    read-only pass is measured separately (`read_only_seconds`, `NoChange`
    classifier). `end_to_end_seconds` = `seconds`. Before the measured
    repetitions there are three read passes and one discarded full
    evaluation to warm up the JVM.
  * River: Python loop `predict_one` → `learn_one`. The conversion of each row
    to a `dict` is done beforehand and **is not timed** (it counts as loading),
    which favours River.
* **Training and prediction separately** (`--mode train|predict`):
  fugaxml uses its batch calls; CapyMOA and River are called
  instance by instance from Python (CapyMOA offers no optimised loop
  for this, so those figures include the per-call JPype overhead).
* **Blocks with immediate learning** (`--mode blocks`): the rows are cut
  into blocks of 256 (`--block`); each block is predicted and then
  learned. **Blocks with delayed feedback** (`--mode delayed`): each block
  is predicted, and the block predicted 4 blocks earlier (`--delay-blocks`,
  1,024 rows) is learned; the last 4 blocks are never learned. They are
  separate tables in the summary: the second measures a model that is
  always 1,024 to 1,280 labels behind. fugaxml uses its batch calls;
  CapyMOA and River have none for these models and are called row by row
  from Python inside each block, after a JIT warm-up of 2,000 rows on a
  throwaway model for CapyMOA.
* **Repetitions and spread:** fugaxml 5, CapyMOA 3 (after one discarded
  warm-up evaluation), River 3. The summary has a table with the median,
  lowest and highest seconds of every run. Ensembles use seed 1, 2, ...
  in successive repetitions; one BLAS thread; `threads` is the model's
  thread budget.
* **p50/p95/p99 latency** (`--mode latency`): for each instance,
  `perf_counter_ns()` before predicting and after training, using each
  library's single-sample API **from Python** (it includes the cost of the
  Python→native call and of the two clock reads). Nearest-rank percentile.
  fugaxml's native latency is obtained with
  `fugaxml run --mode latency` (`Instant::now()` around
  `predict` + `learn`).
* **CPU used** (`cpu_seconds`, `end_to_end_cpu_seconds`): user + system CPU
  time of **all threads of the process**
  (`time.process_time()`, clock `CLOCK_PROCESS_CPUTIME_ID`) around the
  same region as the wall-clock time. In CapyMOA the JVM lives inside the
  process, so its JIT and garbage-collection threads are counted too.
  `end_to_end_cpu_seconds` adds the CPU spent reading the data in
  fugaxml and River (in CapyMOA it is already included). The summary also
  gives `cores` = CPU / wall clock (average busy cores) and the CPU per instance.
  `process_cpu_*_seconds` is the CPU of the whole process (startup,
  warm-up and all repetitions).
  `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1` is set for the three
  libraries: when NumPy is imported, its BLAS starts one busy-waiting thread
  per core (≈0.7 s of CPU on this machine) that belongs to none of them,
  and no measured code uses BLAS.
* **Memory**: peak RSS of the process, RSS growth during each
  repetition (`rss_delta_bytes`) and model memory when the
  library exposes it (`model_bytes` in fugaxml, `_raw_memory_usage` in
  River; MOA needs its `SizeOf` agent, which CapyMOA does not load, and returns 0).
  CapyMOA's RSS includes the JVM heap, whose maximum size is chosen by the
  JVM itself from the machine's RAM (it has not been limited with `-Xmx` here),
  and the warm-up evaluation.
* **Quality**: accuracy, macro‑F1 and accuracy over 10 consecutive windows,
  computed by the same Python function from the predictions that
  each library stores. Log loss is only reported for fugaxml (CapyMOA's
  fast loop does not expose probabilities).
* **Threads**: first one algorithm thread (`n_jobs=1` / `number_of_jobs=1`);
  then the same budget (4) for fugaxml and CapyMOA. River has no
  parallel ensembles. The JVM also uses its GC and JIT threads; CPU affinity
  is not pinned.
* **Steady state**: the Criterion microbenchmarks cycle over a stationary
  stream with a model pre-trained on 50,000 instances.

## Limitations of the comparison

* The same seed does not generate the same random numbers in Rust, Java and
  Python: ensembles are compared with means over seeds (1..reps).
* MOA and fugaxml differ in three documented behaviours
  (`docs/DECISIONS.md` §3, items 2, 3 and 7).
* River is an independent Python reimplementation, not a wrapper around
  MOA; it is included as a reference and its equivalence has not been audited.
* Shared virtual machine: absolute figures vary between runs;
  compare ratios, not microseconds.

## Note on the project name

The project was called `rustystream` until 2026-11-30, when it was renamed
FugaxML (`fugaxml`). The result folders in `benchmarks/results/` produced
before that date are kept as they were generated, so their files label the
library `rustystream` (and `rustystream-moa` for a MOA-compatibility mode that
no longer exists).

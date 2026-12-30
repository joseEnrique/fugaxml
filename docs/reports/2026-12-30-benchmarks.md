# Benchmarks of 1.0.0 against CapyMOA and River (2026-12-30)

The formal comparison (`benchmarks/compare.py`) run again for the stable
release, on synthetic and on real datasets. Every figure below comes from
these runs; the full tables, the spread of each run, CPU, memory and the
accuracy over time are in
`benchmarks/results/2026-12-30/summary.md`
and
`benchmarks/results/2026-12-30-real/summary.md`,
with one JSON line per repetition in the `raw.jsonl` next to each.

## Protocol

- Commands: `python benchmarks/compare.py --tag 2026-12-30` (64 runs, 236
  repetitions) and `python benchmarks/compare.py --suite real --tag
  2026-12-30-real` (42 runs, 153 repetitions). One process per repetition,
  one run at a time.
- Machine: 16 virtual cores (QEMU), 7.7 GiB, no GPU, Linux 6.1.
- Versions: FugaxML 0.9.0 built from the 1.0.0 branch before the version
  number changed (the branch changes no learner: documentation, tests and
  one fix in the checkpoint directory), CapyMOA 0.15.1 on OpenJDK
  21.0.13.1, River 0.27.0, Python 3.11.2, NumPy 2.4.6, rustc 1.100.0.
- Data: the three libraries read the same ARFF files. Synthetic: SEA,
  RBF with 20 features and a mixed numeric and nominal stream, written by
  the script with fixed seeds (`benchmarks/README.md`). Real: Electricity
  (45,312 instances), Covertype (581,012) and Airlines (539,383), whole
  for the single models and their first 50,000 or 100,000 instances for
  the ensembles, as the tables say.
- Repetitions: 5 for FugaxML, 3 for CapyMOA after one discarded run that
  warms the JVM, 3 for River; the figure is the median. Ensembles use a
  different seed in each repetition.
- Accuracy and macro-F1 are computed by one Python function from the
  predictions each library stored.
- CapyMOA's time includes parsing the file (MOA reads it inside the
  loop), so "end to end" below is FugaxML's reading plus evaluation
  against CapyMOA's seconds. River is single-threaded.

## Prequential evaluation, one thread

Seconds are those of the evaluation loop; the two last columns say how
many times less time FugaxML takes, end to end.

| Dataset | Model | Instances | FugaxML s | CapyMOA s | River s | vs CapyMOA | vs River | Accuracy FugaxML / CapyMOA / River |
|---|---|---:|---:|---:|---:|---:|---:|---|
| mixed | ht | 200,000 | 0.099 | 0.537 | 10.086 | 2.5 | 102.1 | 0.9190 / 0.9062 / 0.9090 |
| mixed | nb | 200,000 | 0.052 | 0.463 | 16.329 | 2.7 | 315.8 | 0.7831 / 0.7831 / 0.7951 |
| rbf20 | arf (100) | 100,000 | 23.805 | 114.458 | 120.902 | 4.7 | 5.1 | 0.9938 / 0.9878 / 0.9517 |
| rbf20 | ht | 200,000 | 0.161 | 3.002 | 17.448 | 5.1 | 108.6 | 0.8607 / 0.8603 / 0.8508 |
| rbf20 | nb | 200,000 | 0.112 | 2.305 | 22.258 | 4.1 | 199.3 | 0.4375 / 0.4375 / 0.4375 |
| rbf20 | ozabag (10) | 100,000 | 0.769 | 6.361 | 98.399 | 5.3 | 128.0 | 0.9183 / 0.9186 / 0.9212 |
| sea | arf (100) | 100,000 | 6.418 | 45.536 | 56.438 | 7.0 | 8.8 | 0.8925 / 0.8922 / 0.8920 |
| sea | ht | 200,000 | 0.036 | 1.980 | 4.485 | 16.4 | 124.4 | 0.8473 / 0.8472 / 0.8462 |
| sea | nb | 200,000 | 0.025 | 1.625 | 15.589 | 14.1 | 619.3 | 0.8368 / 0.8368 / 0.8368 |
| sea | ozabag (10) | 100,000 | 0.212 | 0.891 | 19.869 | 2.8 | 93.9 | 0.8754 / 0.8751 / 0.8736 |
| airlines | arf (100) | 50,000 | 11.851 | 179.905 | 935.756 | 14.7 | 79.0 | 0.6671 / 0.6605 / 0.6536 |
| airlines | ht | 539,383 | 0.222 | 7.319 | 16.453 | 12.4 | 74.0 | 0.6511 / 0.6508 / 0.6388 |
| airlines | nb | 539,383 | 0.116 | 8.058 | 40.594 | 16.3 | 351.2 | 0.6455 / 0.6455 / 0.6067 |
| airlines | ozabag (10) | 100,000 | 0.562 | 5.754 | 34.081 | 6.2 | 60.6 | 0.6647 / 0.6641 / 0.6439 |
| covtype | arf (100) | 50,000 | 13.178 | 98.748 | 898.220 | 6.9 | 68.2 | 0.9202 / 0.9150 / 0.9091 |
| covtype | ht | 581,012 | 1.099 | 7.020 | 69.089 | 3.3 | 62.9 | 0.8064 / 0.8058 / 0.7544 |
| covtype | nb | 581,012 | 1.648 | 5.427 | 113.471 | 2.0 | 68.9 | 0.6052 / 0.6052 / 0.4877 |
| covtype | ozabag (10) | 100,000 | 1.574 | 6.114 | 138.626 | 2.3 | 88.1 | 0.8462 / 0.8443 / 0.8210 |
| electricity | arf (100) | 45,312 | 3.142 | 45.125 | 363.379 | 14.2 | 115.6 | 0.9082 / 0.9009 / 0.9066 |
| electricity | ht | 45,312 | 0.011 | 0.158 | 1.308 | 4.3 | 114.3 | 0.7922 / 0.7920 / 0.7865 |
| electricity | nb | 45,312 | 0.008 | 0.126 | 3.463 | 3.4 | 407.5 | 0.7338 / 0.7336 / 0.7288 |
| electricity | ozabag (10) | 45,312 | 0.106 | 0.608 | 13.270 | 4.7 | 125.7 | 0.8271 / 0.8245 / 0.8181 |

## Adaptive random forest, four threads

River has no threads. "vs CapyMOA" compares both libraries with four.

| Dataset | Model | Instances | FugaxML s | CapyMOA s | River s | vs CapyMOA | vs River | Accuracy FugaxML / CapyMOA / River |
|---|---|---:|---:|---:|---:|---:|---:|---|
| rbf20 | arf (100) | 100,000 | 6.510 | 65.115 | not run | 9.4 | n/a | 0.9938 / 0.9878 / not run |
| sea | arf (100) | 100,000 | 1.898 | 29.512 | not run | 14.9 | n/a | 0.8925 / 0.8922 / not run |
| airlines | arf (100) | 50,000 | 4.515 | killed (see limits) | not run | n/a | n/a | 0.6671 / no result / not run |
| covtype | arf (100) | 50,000 | 3.756 | 61.219 | not run | 12.7 | n/a | 0.9202 / 0.9150 / not run |
| electricity | arf (100) | 45,312 | 0.915 | 23.535 | not run | 25.0 | n/a | 0.9082 / 0.9009 / not run |

## Other protocols (synthetic suite)

| Protocol | Dataset | Model | FugaxML | CapyMOA | River |
|---|---|---|---:|---:|---:|
| Training only, seconds for 50,000 | rbf20 | Hoeffding tree | 0.034 | 0.287 | 2.259 |
| Prediction only, seconds for 50,000 | rbf20 | Hoeffding tree | 0.021 | 0.636 | 1.418 |
| One instance at a time from Python, median microseconds (predict and learn) | rbf20 | Hoeffding tree | 1.18 | 13.60 | 69.07 |
| Same, 99th percentile | rbf20 | Hoeffding tree | 1.25 | 29.96 | 79.69 |
| One instance at a time, median microseconds | rbf20 | arf (100) | 325.75 | 1,453.55 | 1,184.83 |
| Blocks of 256 learned after they are predicted, seconds for 100,000 | sea | Hoeffding tree | 0.022 | 0.801 | 1.776 |
| Blocks of 256 learned after they are predicted, seconds for 20,000 | rbf20 | arf (100) | 6.225 | 26.230 | 23.820 |
| Blocks learned 1,024 rows later, seconds for 100,000 | sea | Hoeffding tree | 0.021 | 0.791 | 1.720 |
| Blocks learned 1,024 rows later, seconds for 20,000 | rbf20 | arf (100) | 6.040 | 25.148 | 22.625 |

In the block protocols FugaxML uses its batch calls; CapyMOA and River
have none for these models and are called row by row inside each block,
so their figures include the cost of that loop in Python.

## What the numbers say

- FugaxML takes less time in every run of both suites. End to end, the
  smallest margin over CapyMOA is 2.0 (Naive Bayes on Covertype) and the
  largest 25.0 (the forest with four threads on Electricity); over River,
  from 5.1 (the forest on RBF) to 619.3 (Naive Bayes on SEA).
- Accuracy is level with CapyMOA: the same to the third decimal for Naive
  Bayes, within 0.001 for the Hoeffding tree except on the mixed stream
  (0.919 against 0.906), and the forest 0.000 to 0.007 above. This is a
  description of these runs, not a claim that one implementation learns
  better.
- Memory: on Airlines, whose nominal features have hundreds of values,
  the forest of 100 trees holds 1,570 MiB in FugaxML (peak of the process
  2,579 MiB with one thread, 4,850 MiB with four), 4,616 MiB of process
  in CapyMOA and 5,906 MiB in River. It is the largest model of the
  suite in the three libraries; see `docs/memory.md` for what bounds it.

## Limits

- CapyMOA's forest with four threads on Airlines was killed by the
  operating system (exit code -9) both times it was run, the second with
  nothing else running: with one thread its process already takes 4.6 of
  the machine's 7.7 GiB. There is no figure for it, and so no ratio in
  that row (`benchmarks/results/2026-12-30-real/failures.log`).
- The machine was not idle during the first part of the synthetic suite:
  a memory measurement of one learner (one core) and two test runs of
  one to seven minutes overlapped with it. Each run uses one to four of
  the 16 cores, and the spread table of the summary shows what each run
  varied; ratios near 1 should not be read from this report, and there
  are none.
- One machine, a virtual one. The ratios are not a promise for other
  hardware.
- Four model families (Naive Bayes, Hoeffding tree, online bagging,
  adaptive random forest), which are those the three libraries share
  with the same parameters. The other learners are compared with CapyMOA
  one by one in the earlier reports of this folder.
- The speed comparison of the anomaly detectors with PySAD was not run
  again: its figures remain those of `2026-12-22-anomaly-speed.md`
  (PySAD 0.10.1), and the detectors have not changed since.

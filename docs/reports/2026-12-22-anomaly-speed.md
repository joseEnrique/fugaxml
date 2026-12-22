# Faster anomaly detectors with the same scores

Date: 2026-12-22. Scope: `HalfSpaceTrees`, `Loda`, `RSHash` and
`RobustRandomCutForest`, and the new call `score_then_train`.

A comparison with PySAD showed that its optional compiled engine was
faster than these four detectors, and that the time was in the Rust code,
not in the calls from Python. This report measures them before and after
the changes that followed.

Result: every score is bit for bit the same as before. Given a block of
instances, Half-Space Trees, LODA and RS-Hash now take 1.8 to 3.2 times
less and are faster than PySAD's engine; the Random Cut Forest takes 1.3
to 1.4 times less, level with PySAD on one dataset and 15 to 19 % slower
on the other two. Called instance by instance the gains are smaller, and
the Random Cut Forest has none.

## What changed

- **Half-Space Trees.** At the end of each window every node of every tree
  was visited to move its count (25 trees of 32,767 nodes each, every 250
  instances). Now only the nodes that were used are.
- **LODA.** The histograms are refitted every window by trying every
  number of bins. Each candidate assigned every value to its bin with a
  division; now the window is sorted once and each candidate's counts come
  from a search per edge. When scoring and learning together, an instance
  is projected once instead of twice.
- **RS-Hash.** An instance was hashed in every component three times: to
  score it, to add it to the window and to take it out later. Now once:
  the cells of the instances in the window are remembered.
- **Random Cut Forest.** The sides of a node's box are computed once
  instead of twice. Given a block, the work goes tree by tree instead of
  row by row: the trees do not depend on each other, and one tree fits in
  the processor's cache where the forest does not. Each row still adds
  its trees in the same order, so the sum is the same number.

- **Streaming isolation forest** (added after the measurements below).
  Taking an instance out of a tree rescanned the range of every node on
  its path; now only where the instance had the lowest or highest value of
  the node. Blocks go tree by tree. On 4,000 instances of synthetic data
  with the defaults, on the development machine: 30 / 156 / 101
  microseconds per instance before and 20 / 49 / 55 after, for 1 / 4 / 12
  features, with equal scores.

## Threads

`RobustRandomCutForest`, `StreamingIsolationForest` and `StreamRHF` take
`number_of_jobs`, as the ensembles of classifiers do (None or 1 = one
thread, the default; -1 = all cores). Only the block route uses it
(`score_then_learn` on an array, which is what `fugaxml.evaluation` calls):
each tree scores and learns a run of up to 4,096 rows on its own, and the
values of the trees are then added in the order of the trees, so the
scores are bit for bit those of one thread. `StreamRHF` got its block
route with this change. The threads are not saved with the model: the
Python object asks for them again when it is unpickled.

Microseconds per instance, block route, 4,000 instances of 10 uniform
features, defaults of each detector (100 trees), on megatron (4 cores, 8
threads, one other job running), `bench_threads.py`, two runs that agreed
within 3 % except where two values are given:

| Detector | main | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|---|
| RobustRandomCutForest | 421 | 194 | 97 | 68 | 45 |
| StreamingIsolationForest | 105 | 65 | 34 | 25 | 17 |
| StreamRHF | 568 | 536 | 270 | 169 to 192 | 127 |

Beyond the 4 physical cores the gain is small. One instance at a time
(`score_instance`, `train`, `score_then_train`) does not use threads: the
work of one instance per tree is too short to share out.

## KNN

`KNN` and `KNNRegressor` scanned the whole window at every prediction for
the range of each feature, which scales the distances. `learn` now keeps
the ranges, and scans a feature again only when the row that leaves the
window had its lowest or highest value. Predictions are bit for bit the
same (3,500 instances with missing values, a categorical and a constant
feature, a range that shrinks, and a pickle half way). The gain is small,
because the distances to the window are most of the time: with a window of
300 and 6 features, 13.7 to 12.3 microseconds per instance for `KNN` and
10.1 to 8.4 for `KNNRegressor` on megatron. `WeightedkNN` and `SAMkNN` do
not scale by range and were not changed.

The state added (cells, lists of used nodes) is derived from the model, is
not saved, and is rebuilt after loading: the model format is unchanged.

## That the scores are the same

- `python/tests/test_anomaly.py`: for each detector, the scores through
  two calls per instance, through `score_then_train`, through one block,
  and from a model pickled half way, are equal bit for bit.
- A Rust test checks the histogram counts found by searching against
  assigning value by value, on 200 random windows with ties and values on
  the edges.
- Scores recorded with the code before the change (4 detectors and 2
  variants, 4 widths of data, 2 seeds, 6,000 instances) are equal to those
  after it.
- In the measurements below, the checksum of the 20,000 scores of every
  run is the same in both builds and through every route (126 runs).
- The comparisons with CapyMOA in the test suite pass unchanged.

## Measurements

Machine: Intel Core i7-6700K, 8 threads, 22 GB; one run at a time. Data
and parameters as in the PySAD comparison: `http` (3 features),
`shuttle` (9) and `covtype` (10), 20,000 instances each, three seeds.
Microseconds per instance, to score and learn, as `http` / `shuttle` /
`covtype`. Script and raw results:
`docs/reports/anomaly-speed/bench_speed.py`, `results.jsonl`. PySAD
0.10.1 with pysad_kernels 0.2.1, timed in the same process.

One block (`native.score_then_learn(X)`, the route
`prequential_evaluation_anomaly` takes):

| Detector | Before | After | PySAD with its engine |
|---|---|---|---|
| HalfSpaceTrees | 8.2 / 7.1 / 9.3 | 3.4 / 2.2 / 4.5 | 5.4 / 5.1 / 5.7 |
| LODA | 6.6 / 10.3 / 10.6 | 2.8 / 4.8 / 4.7 | 4.2 / 5.0 / 5.0 |
| LODA, automatic bins | 27.7 / 41.8 / 42.0 | 10.9 / 14.9 / 15.0 | not in PySAD's engine |
| RSHash | 10.2 / 25.4 / 29.2 | 5.7 / 9.7 / 11.2 | 8.1 / 10.3 / 12.7 |
| RSHash, defaults | 51.5 / 111.0 / 128.2 | 39.3 / 59.2 / 71.4 | not in PySAD's engine |
| RobustRandomCutForest | 141.9 / 243.5 / 249.4 | 107.6 / 173.2 / 172.6 | 108.2 / 145.4 / 149.9 |
| IForestASD | 5.9 / 5.9 / 6.3 | 5.9 / 5.9 / 6.3 | not in PySAD's engine |

Instance by instance, through the public calls (an `Instance` is built
for each row; PySAD's column above is also instance by instance):

| Detector | Before, two calls | After, two calls | After, `score_then_train` |
|---|---|---|---|
| HalfSpaceTrees | 9.7 / 8.5 / 10.7 | 5.0 / 3.6 / 6.0 | 5.0 / 3.3 / 5.7 |
| LODA | 7.8 / 11.5 / 11.9 | 4.1 / 6.2 / 6.2 | 3.8 / 5.8 / 5.8 |
| LODA, automatic bins | 29.1 / 43.0 / 43.3 | 12.3 / 16.4 / 16.5 | 11.9 / 15.9 / 16.1 |
| RSHash | 11.5 / 27.1 / 31.0 | 9.6 / 19.1 / 21.7 | 6.9 / 10.9 / 12.4 |
| RSHash, defaults | 54.1 / 115.9 / 132.3 | 48.7 / 88.9 / 104.0 | 41.7 / 62.0 / 73.5 |
| RobustRandomCutForest | 144.6 / 247.4 / 253.0 | 151.3 / 248.6 / 254.3 | 149.3 / 247.9 / 253.3 |
| IForestASD | 7.3 / 7.2 / 7.7 | 7.4 / 7.4 / 7.8 | 7.2 / 7.1 / 7.5 |

- "LODA, automatic bins" and "RSHash, defaults" are this library's default
  parameters; the rows without that note use the parameters shared with
  PySAD.
- `IForestASD` was not changed and is there as a control.
- Instance by instance, the Random Cut Forest did not gain: its time is
  in walking one hundred trees that do not fit in the cache together,
  which only the block route avoids.

## Limits

- Three datasets and one machine.
- The Random Cut Forest is still behind PySAD's engine on two datasets.
- `StreamRHF` with one thread is as slow as before. It recomputes the
  kurtosis of a subtree at every insertion; keeping running moments
  instead would not round the same way, and the moments would have to be
  saved with the model (a new format version, which makes every model
  saved by 0.6.0 unreadable) or a restored model would stop giving exactly
  the scores of the one that was saved. A rewrite of the same computation
  without copying the rows measured no gain and was dropped. Threads are
  what makes it faster.
- The classifiers and regressors were profiled and not changed. Their
  ensembles already process blocks member by member and can use threads
  (`number_of_jobs`), and the time of the trees is spread over routines
  that were already tuned (attribute observers, the descent to the leaf,
  FIMTDD's search tree).
- Not done, because it would change the scores or the use of the machine:
  fixed bins in LODA, a decay instead of a window in RS-Hash, threads over
  the trees.

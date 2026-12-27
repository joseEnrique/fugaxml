# WebAssembly: the core in browsers and Node.js (0.9.0)

What `crates/fugaxml-wasm` is, how it was checked, and what it costs. The
guide is [`docs/javascript.md`](../javascript.md) and the playground
[`docs/playground.md`](../playground.md).

## What was built

- The core compiles for `wasm32-unknown-unknown` unchanged, with its
  `parallel` feature off (no rayon): no source file of `crates/fugaxml` was
  edited for this.
- `crates/fugaxml-wasm`: bindings written with `wasm-bindgen` for 12
  classifiers, 6 regressors, 3 anomaly detectors, 7 drift detectors and 11
  generators, built by name with an object of parameters; streams over CSV
  text and arrays; a drift between two streams; prequential evaluation that
  runs in slices.
- `build.sh` writes an npm package (`fugaxml`): a build for browsers and
  bundlers, one for Node.js (`import` and `require`), TypeScript
  definitions, and a worker with its client (`EvaluationWorker`) that is a
  Web Worker in a browser and a worker thread in Node.js.
- The playground of the documentation (`docs/playground/`), which uses that
  package and nothing else.

The package was built and packed (`npm pack`); it was not published to the
npm registry.

## Protocol

Machine: 16 virtual cores (QEMU, no AVX), 7.7 GiB, Linux 6.1. Rust 1.100.0,
wasm-bindgen 0.2.130, Node.js 24.22.3, Firefox 153.7.0 ESR, Python 3.11.2.
No `wasm-opt` pass (binaryen was not installed; `build.sh` runs it when it
is). A 24-hour test of another feature (Kafka brokers and three workers) was
running on the same machine during the speed measurements.

## Same results as the Python API

`crates/fugaxml-wasm/test/reference.py` runs, with the Python API, every
classifier of the package on SEA and Agrawal (20,000 instances, accuracy
and kappa), every regressor on HyperPlaneRegression (10,000 instances, MAE
and RMSE) and every anomaly detector on HyperPlaneClassification (the sum
of 3,000 scores), with default parameters and ensembles of 10. The Node.js
test asks the WebAssembly build for the same 33 results.

| | Results |
|---|---|
| Identical to the last bit | 32 of 33 |
| Different in the last digit (MAE of `SGDRegressor`: 18.540045503493563 and 18.540045503493555) | 1 |

For this, the defaults of the bindings had to be those of the Python API,
not those of the Rust structs: a single Hoeffding tree splits at confidence
0.001 with no pre-pruning in Python (CapyMOA's defaults) and at 1e-7 in
`HoeffdingTreeConfig::default()`. With the Rust defaults, 4 of the first 15
comparisons differed (HoeffdingTree on Agrawal: 92.07 % instead of 94.08 %).

**One generator is not bit-identical.** Of 30,000 values of `RandomRBF`,
1,281 (4.3 %) differ between the native and the WebAssembly build, by at
most 4·10⁻¹⁴ relative: its Gaussian draws use `ln`, `sin` and `cos`, which
the native build takes from the C library and the WebAssembly build from
Rust's own. SEA, Agrawal and HyperPlane were identical in all their values
(9,000, 27,000 and 30,000 compared). The difference is small, but a model
can amplify it: `RobustRandomCutForest` seeds the random cuts of a score
with the bits of the instance, and summed 23,073.77 over 3,000 instances of
the WebAssembly `RandomRBF` and 23,085.83 over the native one. Fed with the
native values, the WebAssembly forest gives 23,085.83272892559, the native
result to the last bit: the learner is the same, the stream is not.

## Tests

| Suite | What it checks | Result |
|---|---|---|
| `crates/fugaxml-wasm/test/test.mjs` (Node.js) | the 33 reference results; every name of the catalog has defaults and is built from them; every generator repeats after `restart()`; each drift detector signals a change of error rate from 10 % to 60 % within 600 values and not before; parameters (integers, unknown names, wrong kinds, `n_jobs`); learning instance by instance, missing values and unknown categories; the drift stream (a step is exact, a gradual one mixes around the position); CSV (quotes, CRLF, missing values, errors by row) and arrays; slices give what one run gives; the worker gives what this thread gives, reports in order, stops, and reports errors; `require()`; the example of the guide prints what the guide shows | 10 passed |
| `crates/fugaxml-wasm/test/browser.mjs` (Firefox, no window) | the playground, in the light and the dark theme: the default comparison (3 models, 50,000 instances, drift at 25,000) gives the metrics, windows and detected drifts that Node.js gives; a wrong parameter is reported in the table; a regression source changes the models and the table; the first comparison again gives the same numbers | passed in both themes |
| `python/tests/test_wasm_reference.py` | the reference file is what the Python API gives now | 1 passed |
| A clean project (`npm install` of the packed `.tgz`, TypeScript 5 with `strict` and without `skipLibCheck`) | the definitions compile, a wrong learner name is a compile error, the program and the worker run from `import "fugaxml"`, and `require("fugaxml")` loads | passed |

Two things the clean project found, both fixed: the generated definitions
used `Symbol.dispose`, which does not compile without TypeScript's
`esnext.disposable` library (those lines are removed from the definitions;
the method stays), and the parameters object was not optional in the
definitions.

## Size

| | Bytes |
|---|---|
| WebAssembly module | 857,344 (837 KiB) |
| The same, gzip -9 | 279,912 (273 KiB) |
| JavaScript glue (browser build) | 41,194 |
| Packed npm package (both builds) | 597,250 |

The package holds the module twice, once for each build, because the two
are loaded in different ways.

## Speed

Prequential evaluation of 200,000 instances, generator included, median of
5 runs after one to warm up; instances per second. Native is the Python API
(`prequential_evaluation`, whose loop is in Rust), one thread. Scripts and
results: [`wasm/bench.mjs`](wasm/bench.mjs), [`wasm/bench.py`](wasm/bench.py),
[`wasm/node.jsonl`](wasm/node.jsonl), [`wasm/native.jsonl`](wasm/native.jsonl).
The accuracy was identical in the ten cases.

| Learner | Stream | Native | WebAssembly in Node.js | WebAssembly / native |
|---|---|---|---|---|
| `NaiveBayes` | SEA | 6,043,001 | 4,820,177 | 80 % |
| `NaiveBayes` | Agrawal | 3,043,570 | 2,408,770 | 79 % |
| `HoeffdingTree` | SEA | 4,334,055 | 3,463,813 | 80 % |
| `HoeffdingTree` | Agrawal | 2,746,879 | 2,249,172 | 82 % |
| `HoeffdingAdaptiveTree` | SEA | 885,979 | 640,945 | 72 % |
| `HoeffdingAdaptiveTree` | Agrawal | 823,830 | 590,473 | 72 % |
| `SGDClassifier` | SEA | 9,843,364 | 9,716,553 | 99 % |
| `KNN` | SEA | 83,903 | 56,205 | 67 % |
| `AdaptiveRandomForestClassifier` (10 trees) | SEA | 98,997 | 58,588 | 59 % |
| `AdaptiveRandomForestClassifier` (10 trees) | Agrawal | 73,559 | 46,189 | 63 % |

In Firefox, the playground's default comparison (three workers at once, a
report to the page every 1,000 instances) showed 204,918 instances per
second for `HoeffdingTree`, 144,092 for `HoeffdingAdaptiveTree` and 212,766
for `NaiveBayes` in one run. These are not comparable with the table: they
include the worker's start, loading the module in it, and 50 messages to
the page, over a run of a quarter of a second. No longer run was measured
in a browser.

## Limits

- One thread inside a module; `n_jobs` other than 1 is refused.
- No saving or loading of models.
- A part of the library: the names listed in the guide. Boosting, SAM-kNN,
  clustering, AutoML, data-drift detectors, alerts, delayed labels and
  everything on PyTorch are not in it.
- `fromCsv` reads the whole text into memory.
- Browsers: tested in Firefox 153 only. Chromium and Safari were not
  installed on the machine and were not tested. Module workers are needed
  for `EvaluationWorker` (Firefox 114, Chrome 80, Safari 15).
- The playground draws up to six models and one drift in a stream.

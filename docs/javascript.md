# JavaScript and TypeScript

`fugaxml-wasm` is FugaxML's Rust core compiled to WebAssembly, with
JavaScript bindings and TypeScript definitions: the same trees, forests and
detectors, in a browser, in a Web Worker and in Node.js. The
[playground](playground.md) is built with it.

## 1. Get the package

The package is built from the repository; it is not on the npm registry yet.
You need Rust with the `wasm32-unknown-unknown` target and `wasm-bindgen-cli`
of the version the build asks for:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version "$(crates/fugaxml-wasm/build.sh --bindgen-version)"
crates/fugaxml-wasm/build.sh                      # writes crates/fugaxml-wasm/pkg
npm install /path/to/fugaxml/crates/fugaxml-wasm/pkg
```

`pkg` is a complete npm package named `fugaxml` (`npm pack` in it gives the
`.tgz`): the module for browsers and bundlers, the module for Node.js
(`import` and `require`), the worker, and the `.d.ts` files. It has no
dependencies and needs Node.js 18 or newer.

## 2. A first program

```js
import { init, Classifier, DriftDetector, Prequential, Schema, Stream, defaults, version } from "fugaxml";

await init();                       // in a browser this fetches the WebAssembly module; in Node.js it is already loaded
console.log("fugaxml", version());

// 1. A stream whose concept changes at instance 20,000, and two trees over it.
const stream = () => Stream.drift(Stream.generator("SEA", { function: 1 }), Stream.generator("SEA", { function: 3 }), 20_000, 500);
for (const name of ["HoeffdingTree", "HoeffdingAdaptiveTree"]) {
    const data = stream();
    const run = Prequential.classification(data, new Classifier(name, data.schema, { grace_period: 100 }), 10_000, new DriftDetector("ADWIN"));
    run.run(40_000);                // each instance is predicted, scored, and then learned
    const { accuracy, kappa } = run.metrics();
    console.log(`${name}: accuracy ${accuracy.toFixed(2)} %, kappa ${kappa.toFixed(2)} %, by window ${Array.from(run.windows(), (v) => v.toFixed(1)).join(" ")}, drift detected at ${run.drifts()}`);
}

// 2. The parameters of a learner and their defaults.
console.log("KNN:", JSON.stringify(defaults("KNN")));

// 3. Your own rows, one at a time.
const schema = Schema.classification(["temperature", { name: "weather", categories: ["sun", "rain"] }], ["stay", "go out"]);
const model = new Classifier("NaiveBayes", schema);
const rows = [[24, "sun", "go out"], [11, "rain", "stay"], [27, "sun", "go out"], [9, "rain", "stay"], [22, "sun", "go out"], [14, "rain", "stay"]];
for (const [temperature, weather, label] of rows) {
    model.learn(schema.encode([temperature, weather]), schema.classIndex(label));
}
const x = schema.encode([25, "sun"]);
console.log("25 degrees and sun:", schema.classNames[model.predict(x)], Array.from(model.predictProba(x), (p) => p.toFixed(3)).join(" "));
```

```
fugaxml 1.0.0
HoeffdingTree: accuracy 87.08 %, kappa 69.87 %, by window 86.4 88.3 85.9 87.7, drift detected at 23456,23616
HoeffdingAdaptiveTree: accuracy 87.27 %, kappa 70.25 %, by window 86.5 88.2 86.1 88.3, drift detected at 22848,22880,23456
KNN: {"k":3,"window_size":1000}
25 degrees and sun: go out 0.000 1.000
```

The same file runs in Node.js (`node quickstart.mjs`) and, loaded as a
module, in a browser. It is `crates/fugaxml-wasm/examples/quickstart.mjs`,
and the tests run it and compare its output with the one above.

## 3. In a browser

Without a bundler, serve the `pkg` folder and import its entry; `init()`
fetches the WebAssembly module (1,508 KiB, 490 KiB compressed with gzip) from
the file next to it:

```html
<script type="module">
  import { init, Stream, Classifier, Prequential } from "./pkg/index.js";
  await init();
  const stream = Stream.generator("SEA");
  const run = Prequential.classification(stream, new Classifier("HoeffdingTree", stream.schema));
  run.run(10_000);
  document.body.textContent = `accuracy ${run.metrics().accuracy.toFixed(2)} %`;
</script>
```

With a bundler, `import ... from "fugaxml"` and pass `init()` the URL your
bundler gives for `fugaxml/fugaxml_wasm_bg.wasm` if it does not resolve the
file by itself. The server must send `.wasm` files as `application/wasm`.

## 4. In a Web Worker

A long evaluation in the page's thread freezes the page. `EvaluationWorker`
runs it in a worker and reports as it goes; the stream and the learner are
described with plain objects, which is what can be sent to a worker:

```js
import { EvaluationWorker } from "fugaxml/worker";

const worker = new EvaluationWorker();
const result = await worker.run({
    stream: { drift: { before: { generator: "SEA", params: { function: 1 } }, after: { generator: "SEA", params: { function: 3 } }, position: 25_000, width: 1000 } },
    learner: { name: "AdaptiveRandomForestClassifier", params: { n_trees: 10 } },
    windowSize: 1000,
    detector: { name: "ADWIN" },
}, {
    limit: 50_000,                                  // a generator never ends: say how many instances
    chunk: 1000,                                    // instances between two reports
    onProgress: (report) => draw(report.windows),   // the windows completed since the last report
});
console.log(result.metrics, result.modelBytes, result.seconds);
worker.terminate();
```

`worker.stop()` ends the evaluation that is running, and its `run` resolves
with what was done. A worker runs one evaluation at a time: to compare
models side by side, use one worker for each, as the playground does. In
Node.js the same class starts a worker thread. A stream can also be
`{ csv: text, target: "column", classification: true }`.

If your bundler needs to create the worker itself, create it from
`fugaxml/worker.js` as a module worker and pass it: `new EvaluationWorker(worker)`.

## 5. Your own data

```js
// Rows as numbers, one after another, and the class index of each:
const schema = Schema.classification(["a", "b"], ["no", "yes"]);
const stream = Stream.fromArrays(schema, new Float64Array([1, 2, 3, 4, 5, 6]), [0, 1, 1]);

// Or the text of a CSV file with a header line:
const fromFile = Stream.fromCsv(text, "label");
```

`fromCsv` takes the target column by name (the last one if not given). A
column is numeric when every value in it is a number or empty; otherwise it
is nominal, and its values, sorted, are its categories. A target that is not
numeric makes a classification stream; pass `true` as the third argument
for a numeric target that is a class. Empty values and `?` are missing
values in a feature (NaN, which the learners take); a row without target is
an error. The whole text is read into memory first: this is for files that
fit in it.

`schema.encode(row)` turns one row of numbers and category names into the
numbers a learner takes, and `schema.classIndex(label)` a label into its
index. A category the schema does not declare becomes a missing value, as
in the Python API.

## 6. Parameters

Learners, detectors and generators are built by name, with an object of
parameters; the ones left out keep their default:

```js
defaults("HoeffdingTree");
// { grace_period: 200, split_confidence: 0.001, tie_threshold: 0.05, split_criterion: "InfoGain",
//   leaf_prediction: "NaiveBayesAdaptive", max_depth: null, ... }
new Classifier("HoeffdingTree", schema, { grace_period: 50, max_depth: 8, leaf_prediction: "MajorityClass" });
new Classifier("OnlineBagging", schema, { n_members: 10, tree: { grace_period: 50 } });
```

The ensembles that take a base learner in Python take its name here:
`base` is `"HoeffdingTree"` (with its parameters in `tree`) or
`"NaiveBayes"`. `NoChange` and `StochasticGradientTree` are a classifier
and a regressor: the class used decides.

The names are those of the Rust core (`grace_period`, `n_trees`), not the
ones of the Python API (`ensemble_size`). The defaults are the Python API's,
so the same stream gives the same results in both. A name that does not
exist is an error that lists the names that do; a value of the wrong kind is
an error that says what was expected. In TypeScript the names of learners,
detectors and generators are checked by the compiler; the parameters are
checked when the object is built.

## What is in the package

| | Names |
|---|---|
| Classifiers | `NaiveBayes`, `HoeffdingTree`, `HoeffdingAdaptiveTree`, `EFDT`, `KNN`, `WeightedkNN`, `SAMkNN`, `SGDClassifier`, `PassiveAggressiveClassifier`, `OnlineBagging`, `OnlineAdwinBagging`, `LeveragingBagging`, `OzaBoost`, `OnlineSmoothBoost`, `DynamicWeightedMajority`, `AdaptiveRandomForestClassifier`, `StreamingRandomPatches`, `StochasticGradientTree`, `StreamingGradientBoostedTrees`, `CSMOTE`, `MajorityClass`, `NoChange` |
| Regressors | `TargetMean`, `FadingTargetMean`, `NoChange`, `KNNRegressor`, `SGDRegressor`, `PassiveAggressiveRegressor`, `FIMTDD`, `ORTO`, `ARFFIMTDD`, `SOKNLBT`, `AdaptiveRandomForestRegressor`, `SOKNL`, `StochasticGradientTree`, `StreamingGradientBoostedRegression`, `ShrubsRegressor` |
| Anomaly detectors | `HalfSpaceTrees`, `OnlineIsolationForest`, `StreamingIsolationForest`, `IForestASD`, `AdaptiveIsolationForest`, `RobustRandomCutForest`, `RSHash`, `Loda`, `StreamRHF` |
| Clusterers | `Clustream`, `Clustream_with_kmeans`, `ClusTree`, `Denstream_with_dbscan` |
| Drift detectors | `ADWIN`, `DDM`, `EDDM`, `RDDM`, `STEPD`, `PageHinkley`, `CUSUM`, `GeometricMovingAverage`, `EWMAChart`, `HDDMAverage`, `HDDMWeighted`, `SEED`, `OPTWIN` |
| Transforms | `Imputer`, `StandardScaler`, `RobustScaler`, `MinMaxScaler`, `OneHotEncoder` |
| Generators | `SEA`, `Agrawal`, `HyperPlaneClassification`, `HyperPlaneRegression`, `LED`, `Waveform`, `RandomRBF`, `RandomTree`, `STAGGER`, `Sine`, `Mixed` |
| Streams | `Stream.generator`, `Stream.drift` (two streams joined by a sigmoid, as `DriftStream` in Python), `Stream.fromCsv`, `Stream.fromArrays`, `Stream.transformed` (the features through a transform that learns as the stream goes), `Stream.rare` (one class made rare) |
| Evaluation | `Prequential.classification` (accuracy, kappa, kappa temporal, kappa M, macro F1, precision and recall, in percent) and `Prequential.regression` (MAE, RMSE, R²), over the whole stream and by window; `Prequential.anomaly` (area under the ROC curve, one class of the stream being the anomaly) and `Prequential.clustering` (micro-clusters, clusters, SSQ, purity) |

The classes:

| Class | Methods |
|---|---|
| `Schema` | `Schema.classification(features, classes)`, `Schema.regression(features)`, `encode(row)`, `classIndex(label)`, `featureNames`, `classNames`, `categoriesOf(i)`, `nFeatures`, `isRegression` |
| `Classifier` | `new Classifier(name, schema, params)`, `predict(x)`, `predictProba(x)`, `learn(x, y, weight)`, `reset()`, `modelBytes` |
| `Regressor` | `new Regressor(name, schema, params)`, `predict(x)`, `learn(x, y, weight)`, `reset()`, `modelBytes` |
| `AnomalyDetector` | `new AnomalyDetector(name, schema, params)`, `score(x)`, `learn(x)`, `scoreThenLearn(x)`, `reset()`, `modelBytes` |
| `Clusterer` | `new Clusterer(name, schema, params)`, `learn(x, weight)`, `microClusters()` and `macroClusters()` (`{centers, weights, radii}`; no macro-clusters for `Clustream` and `ClusTree`), `instances`, `reset()`, `modelBytes` |
| `DriftDetector` | `new DriftDetector(name, params)`, `update(value)` (true at a drift), `estimation`, `reset()` |
| `Stream` | the six constructors above, `next(n)` (`{n, x, y}` with typed arrays), `restart()`, `schema` |
| `Prequential` | `run(n)`, `metrics()`, `windows()`, `drifts()`, `instances`, `modelBytes` |

Anomaly detection and clustering over a stream:

```js
// The instances of class 1 are the anomalies; 5 % of them are kept. The detector never sees the class.
const rare = Stream.rare(Stream.generator("RandomRBF"), 1, 0.05);
const detection = Prequential.anomaly(rare, new AnomalyDetector("HalfSpaceTrees", rare.schema), 1000, 1);
detection.run(20_000);
detection.metrics();        // { instances, anomalies, auc }; windows() has the AUC of each window, NaN without anomalies

const scaled = Stream.transformed(Stream.generator("RandomRBF"), "MinMaxScaler");
const groups = Prequential.clustering(scaled, new Clusterer("Clustream_with_kmeans", scaled.schema, { k: 5 }), 1000);
groups.run(20_000);
groups.metrics();           // { instances, microClusters, macroClusters, ssq, purity }
```

`Stream.transformed` updates the transform with each instance and gives the
instance transformed, as a `Pipeline` does in Python; `OneHotEncoder` changes
the schema (one numeric column for each category, named `column=category`),
so build the learner from the schema of the transformed stream. The
evaluation of anomalies keeps every score to rank them at the end: 12 bytes
for each instance. In a worker, the description takes `task: "anomaly"`
(with `anomalyClass`) or `task: "clustering"`, and a stream may be
`{ transform: { stream, name, params } }` or `{ rare: { stream, classIndex, keep } }`.

## What to know

- **Results are those of the Python API.** The tests run every classifier
  (on two streams), regressor, anomaly detector, clusterer, drift detector
  and transform on the same input as the Python API and compare: 88 of 90
  results are identical to the last bit. The two that are not: the MAE of
  `SGDRegressor` differs in its last digit, in a sum of many terms, and
  the scores of `StreamRHF` differ in their last digits (their sum by
  2·10⁻¹⁶, relative), which moves its area under the curve from 0.507866
  to 0.507867. `GeometricMovingAverage` with its defaults signals nothing
  on the test's change of error rate from 10 % to 60 %, here and in
  Python. The `RandomRBF` generator is the exception:
  about 4 % of its values differ from the native ones in the last digits
  (up to 4·10⁻¹⁴, relative), because `ln`, `sin` and `cos` come from another
  mathematical library than in the native build, so a
  model trained on it can take another path than in Python.
- **Speed.** In Node.js the WebAssembly build processes between 59 % and
  99 % of the instances per second of the native build
  ([measurements](reports/2026-12-27-webassembly.md)).
- **One thread.** There are no threads inside a WebAssembly module: the
  ensembles train their trees one after another (`n_jobs` other than 1 is
  refused). Use several workers to run several models at once.
- **Memory is yours to release.** An object built here lives in the
  WebAssembly memory until its `free()` is called; the garbage collector
  also releases it, later, where `FinalizationRegistry` exists (every
  current browser and Node.js). `Prequential` and `Stream.drift` take over
  the objects given to them: those cannot be used afterwards.
- **Not in the package**, and why:
    - Everything that needs PyTorch (`fugaxml.deep`, the foundation
      models), and the parts of the Python API written in Python over
      other libraries (the River and scikit-learn adapters, Kafka and
      Parquet sources).
    - Model selection and AutoML, `AdaptiveInterval`, the multi-label
      learners, calibrators and alerts, data-drift detectors, and the
      feature tools that work on named records (`FeatureHasher`,
      `EntityFeatures`, rolling features, selectors): each needs an
      interface of its own (pools of models, sets of labels, intervals,
      dictionaries), not the one of a learner built by name.
    - Saving and loading models, ARFF files and delayed labels.
    - Threads: see above.

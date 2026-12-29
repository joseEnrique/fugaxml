# FugaxML for JavaScript and TypeScript

Online machine learning for data streams, compiled from the Rust core of
[FugaxML](https://fugaxml.github.io/) to WebAssembly. It runs in a browser,
in a Web Worker and in Node.js (18 or newer), with no other dependency.

```js
import { init, Classifier, DriftDetector, Prequential, Stream } from "fugaxml";

await init();
const stream = Stream.drift(Stream.generator("SEA", { function: 1 }), Stream.generator("SEA", { function: 3 }), 20_000, 500);
const run = Prequential.classification(stream, new Classifier("HoeffdingAdaptiveTree", stream.schema), 1000, new DriftDetector("ADWIN"));
run.run(40_000);
console.log(run.metrics().accuracy, run.windows(), run.drifts());
```

What is in it: 22 classifiers, 15 regressors, 9 anomaly detectors, 4
clusterers, 13 drift detectors, 5 transforms, 11 stream generators, streams
over CSV text and arrays, concept drift between two streams, and prequential
evaluation of classification, regression, anomaly detection and clustering
in this thread or in a worker (`fugaxml/worker`). `catalog()` lists the names and `defaults(name)`
the parameters of each. The same stream and parameters give the same results
as FugaxML's Python API.

The guide, with every class and an interactive playground, is at
<https://fugaxml.github.io/javascript/>. Licence: GPL-3.0-or-later.

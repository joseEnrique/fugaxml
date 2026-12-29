// Node.js, `import`. The module is loaded when this file is: `init()` is
// here so that the same code runs in a browser and in Node.js.
import bindings from "./node/fugaxml_wasm.js";

export const { AnomalyDetector, Classifier, Clusterer, DriftDetector, Prequential, Regressor, Schema, Stream, catalog, defaults, version } = bindings;

export async function init() {}

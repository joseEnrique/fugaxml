export {
    AnomalyDetector, Classifier, Clusterer, DriftDetector, Prequential, Regressor, Schema, Stream, catalog, defaults, version,
    AnomalyDetectorName, AnomalyMetrics, Batch, Catalog, ClassificationMetrics, ClassifierName, ClustererName, ClusteringMetrics, Clusters, DriftDetectorName,
    Feature, GeneratorName, Params, RegressionMetrics, RegressorName, TransformName,
} from "./web/fugaxml_wasm.js";

/**
 * Loads the WebAssembly module; call it once before anything else. In a
 * browser it fetches the module (`input`: its URL, a Response or its bytes;
 * by default the file next to the package's entry). In Node.js the module is
 * already loaded and this does nothing.
 */
export function init(input?: string | URL | Request | Response | BufferSource | WebAssembly.Module): Promise<void>;

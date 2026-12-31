// Node.js, `require`.
const bindings = require("./node/fugaxml_wasm.js");

exports.AnomalyDetector = bindings.AnomalyDetector;
exports.Classifier = bindings.Classifier;
exports.Clusterer = bindings.Clusterer;
exports.DriftDetector = bindings.DriftDetector;
exports.Prequential = bindings.Prequential;
exports.Regressor = bindings.Regressor;
exports.Schema = bindings.Schema;
exports.Stream = bindings.Stream;
exports.catalog = bindings.catalog;
exports.defaults = bindings.defaults;
exports.version = bindings.version;
exports.init = async function init() {};

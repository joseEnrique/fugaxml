// Streams and evaluations described as plain objects, which can be sent to a
// Web Worker or kept in a URL.

/**
 * A stream from its description:
 *   {generator: "SEA", params: {function: 2}}
 *   {drift: {before: <stream>, after: <stream>, position: 5000, width: 500, seed: 1}}
 *   {csv: "a,b,y\n...", target: "y", classification: true, delimiter: ","}
 *   {transform: {stream: <stream>, name: "StandardScaler", params: {}}}
 *   {rare: {stream: <stream>, classIndex: 1, keep: 0.02, seed: 1}}
 */
export function buildStream(lib, spec) {
    if (spec.generator !== undefined) return lib.Stream.generator(spec.generator, spec.params);
    if (spec.drift !== undefined) {
        const { before, after, position, width = 0, seed } = spec.drift;
        return lib.Stream.drift(buildStream(lib, before), buildStream(lib, after), position, width, seed);
    }
    if (spec.csv !== undefined) return lib.Stream.fromCsv(spec.csv, spec.target, spec.classification, spec.delimiter);
    if (spec.transform !== undefined) return lib.Stream.transformed(buildStream(lib, spec.transform.stream), spec.transform.name, spec.transform.params);
    if (spec.rare !== undefined) return lib.Stream.rare(buildStream(lib, spec.rare.stream), spec.rare.classIndex, spec.rare.keep, spec.rare.seed);
    throw new Error("a stream is {generator}, {drift}, {csv}, {transform} or {rare}");
}

/**
 * A prequential evaluation from its description:
 *   {stream: <stream>, learner: {name: "HoeffdingTree", params: {}}, windowSize: 1000, detector: {name: "ADWIN", params: {}}}
 * The learner is a classifier or a regressor by the stream: one with classes
 * takes a classifier. `task: "anomaly"` (with `anomalyClass`, the index of
 * the class that is the anomaly) takes an anomaly detector, and
 * `task: "clustering"` a clusterer.
 */
export function buildEvaluation(lib, spec) {
    const stream = buildStream(lib, spec.stream);
    const { name, params } = spec.learner;
    if (spec.task === "anomaly") return lib.Prequential.anomaly(stream, new lib.AnomalyDetector(name, stream.schema, params), spec.windowSize, spec.anomalyClass);
    if (spec.task === "clustering") return lib.Prequential.clustering(stream, new lib.Clusterer(name, stream.schema, params), spec.windowSize);
    if (spec.task !== undefined && spec.task !== "supervised") throw new Error('task is "supervised", "anomaly" or "clustering"');
    if (stream.schema.isRegression) {
        return lib.Prequential.regression(stream, new lib.Regressor(name, stream.schema, params), spec.windowSize);
    }
    const detector = spec.detector ? new lib.DriftDetector(spec.detector.name, spec.detector.params) : undefined;
    return lib.Prequential.classification(stream, new lib.Classifier(name, stream.schema, params), spec.windowSize, detector);
}

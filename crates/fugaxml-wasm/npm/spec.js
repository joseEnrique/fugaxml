// Streams and evaluations described as plain objects, which can be sent to a
// Web Worker or kept in a URL.

/**
 * A stream from its description:
 *   {generator: "SEA", params: {function: 2}}
 *   {drift: {before: <stream>, after: <stream>, position: 5000, width: 500, seed: 1}}
 *   {csv: "a,b,y\n...", target: "y", classification: true, delimiter: ","}
 */
export function buildStream(lib, spec) {
    if (spec.generator !== undefined) return lib.Stream.generator(spec.generator, spec.params);
    if (spec.drift !== undefined) {
        const { before, after, position, width = 0, seed } = spec.drift;
        return lib.Stream.drift(buildStream(lib, before), buildStream(lib, after), position, width, seed);
    }
    if (spec.csv !== undefined) return lib.Stream.fromCsv(spec.csv, spec.target, spec.classification, spec.delimiter);
    throw new Error("a stream is {generator}, {drift} or {csv}");
}

/**
 * A prequential evaluation from its description:
 *   {stream: <stream>, learner: {name: "HoeffdingTree", params: {}}, windowSize: 1000, detector: {name: "ADWIN", params: {}}}
 * The learner is a classifier or a regressor by its name.
 */
export function buildEvaluation(lib, spec) {
    const stream = buildStream(lib, spec.stream);
    const { name, params } = spec.learner;
    if (lib.catalog().regressors.includes(name)) {
        return lib.Prequential.regression(stream, new lib.Regressor(name, stream.schema, params), spec.windowSize);
    }
    const detector = spec.detector ? new lib.DriftDetector(spec.detector.name, spec.detector.params) : undefined;
    return lib.Prequential.classification(stream, new lib.Classifier(name, stream.schema, params), spec.windowSize, detector);
}

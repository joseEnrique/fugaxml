// Tests of the built package (run ./build.sh first):  node --test test/test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, rmSync, symlinkSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

import * as fx from "../pkg/index.node.mjs";
import { EvaluationWorker } from "../pkg/evaluation-worker.js";
import { buildEvaluation } from "../pkg/spec.js";

const reference = JSON.parse(readFileSync(new URL("./reference.json", import.meta.url)));
// The parameters reference.py gives, by the names of the Rust core.
const small = {
    OnlineBagging: { n_members: 10 }, OnlineAdwinBagging: { n_members: 10 }, LeveragingBagging: { n_members: 10 }, OnlineSmoothBoost: { n_members: 10 },
    AdaptiveRandomForestClassifier: { n_trees: 10 }, StreamingRandomPatches: { n_trees: 10 }, StreamingGradientBoostedTrees: { boosting_iterations: 10 },
    AdaptiveRandomForestRegressor: { n_trees: 10 }, SOKNL: { forest: { n_trees: 10 } }, RobustRandomCutForest: { tree_size: 256, n_trees: 20 },
    StreamRHF: { n_trees: 20 }, Denstream_with_dbscan: { epsilon: 0.5 },
};
const catalog = fx.catalog();
/** What reference.py measured for `key`, here. */
function measured(key) {
    const [family, name, generator] = key.split("/");
    const stream = generator && fx.Stream.generator(generator);
    if (family === "classifier") {
        const run = fx.Prequential.classification(stream, new fx.Classifier(name, stream.schema, small[name]), 5000);
        assert.equal(run.run(20_000), 20_000);
        return [run.metrics().accuracy, run.metrics().kappa];
    }
    if (family === "regressor") {
        const run = fx.Prequential.regression(stream, new fx.Regressor(name, stream.schema, small[name]));
        run.run(10_000);
        return [run.metrics().mae, run.metrics().rmse];
    }
    if (family === "anomaly") {
        const batch = stream.next(3000), width = stream.schema.nFeatures, detector = new fx.AnomalyDetector(name, stream.schema, small[name]);
        let total = 0;
        for (let i = 0; i < batch.n; i++) total += detector.scoreThenLearn(batch.x.subarray(i * width, (i + 1) * width));
        stream.restart();
        const run = fx.Prequential.anomaly(stream, new fx.AnomalyDetector(name, stream.schema, small[name]), 1000, 1);
        run.run(3000);
        return [total, run.metrics().auc];
    }
    if (family === "clusterer") {
        const batch = stream.next(3000), width = stream.schema.nFeatures, clusterer = new fx.Clusterer(name, stream.schema, small[name]);
        for (let i = 0; i < batch.n; i++) clusterer.learn(batch.x.subarray(i * width, (i + 1) * width));
        const micro = clusterer.microClusters(), sum = (values) => values.reduce((a, b) => a + b, 0);
        return [micro.centers.length, sum(micro.weights), sum(micro.centers.flat())];
    }
    if (family === "detector") {
        const detector = new fx.DriftDetector(name), at = [];
        for (let i = 0; i < 4000; i++) if (detector.update((i * 7919) % 100 < (i < 2000 ? 10 : 60) ? 1 : 0)) at.push(i);
        return at;
    }
    const changed = fx.Stream.transformed(stream, name).next(2000).x;
    return [changed.reduce((a, b) => a + b, 0)];
}

test("the same results as the Python API on the same streams", () => {
    const families = { classifier: "classifiers", regressor: "regressors", anomaly: "anomalyDetectors", clusterer: "clusterers", detector: "driftDetectors", transform: "transforms" };
    for (const [family, list] of Object.entries(families)) {          // every name of the catalog is in the reference, and nothing else
        const names = new Set(Object.keys(reference).filter((key) => key.startsWith(family + "/")).map((key) => key.split("/")[1]));
        assert.deepEqual([...names].sort(), [...catalog[list]].sort(), family);
    }
    let identical = 0;
    const different = [];
    for (const [key, expected] of Object.entries(reference)) {
        const got = measured(key);
        assert.equal(got.length, expected.length, `${key}: ${got} instead of ${expected}`);
        // Sums of many floating-point terms may end in another last digit: exp and ln are not the same code on every platform.
        // An area under the curve is made of ranks: two scores that differ in that last digit may change places.
        const tolerance = (i) => (key.startsWith("anomaly/") && i === 1 ? 1e-5 : 1e-9);
        got.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) <= tolerance(i) * Math.abs(expected[i]), `${key}: ${got} instead of ${expected}`));
        if (got.every((value, i) => value === expected[i])) identical += 1;
        else different.push(key);
    }
    if (process.env.FUGAXML_SHOW) console.log(`${identical} of ${Object.keys(reference).length} results identical to the last bit; not: ${different.join(", ")}`);
    assert.ok(identical >= Object.keys(reference).length - 3, `only ${identical} results are identical to the last bit`);
});

test("every name of the catalog has defaults and is built from them", () => {
    for (const names of Object.values(catalog)) {
        for (const name of names) {
            assert.equal(typeof fx.defaults(name), "object", name);
        }
    }
    for (const name of catalog.generators) {
        const stream = fx.Stream.generator(name, fx.defaults(name));
        const batch = stream.next(50);
        assert.equal(batch.n, 50);
        assert.equal(batch.x.length, 50 * stream.schema.nFeatures);
        assert.equal(stream.schema.isRegression, name === "HyperPlaneRegression");
        stream.restart();
        assert.deepEqual(stream.next(50), batch, `${name} is not the same after restart()`);
    }
    for (const name of catalog.driftDetectors) {
        const detector = new fx.DriftDetector(name, fx.defaults(name));
        let at = -1;
        for (let i = 0; i < 4000 && at < 0; i++) {
            const wrong = (i * 7919) % 100 < (i < 2000 ? 10 : 60);          // the error rate goes from 10 % to 60 % at 2000
            if (detector.update(wrong ? 1 : 0)) at = i;
        }
        // With its default parameters GeometricMovingAverage signals nothing here, in the Python API either (reference.json).
        if (name !== "GeometricMovingAverage") assert.ok(at >= 2000 && at < 2600, `${name} signalled at ${at}`);
    }
    const schema = fx.Stream.generator("Agrawal").schema;
    for (const name of [...catalog.classifiers, ...catalog.anomalyDetectors, ...catalog.clusterers]) {
        const Kind = catalog.classifiers.includes(name) ? fx.Classifier : catalog.anomalyDetectors.includes(name) ? fx.AnomalyDetector : fx.Clusterer;
        assert.equal(new Kind(name, schema, fx.defaults(name)).name, name);
    }
    const regression = fx.Stream.generator("HyperPlaneRegression").schema;
    for (const name of catalog.regressors) assert.equal(new fx.Regressor(name, regression, fx.defaults(name)).name, name);
});

test("streams through a transform, and with a rare class", () => {
    // A scaler gives each numeric column a mean of 0 and leaves the nominal ones and the labels as they were.
    const plain = fx.Stream.generator("Agrawal").next(3000);
    const scaled = fx.Stream.transformed(fx.Stream.generator("Agrawal"), "StandardScaler");
    assert.deepEqual(scaled.schema.featureNames, fx.Stream.generator("Agrawal").schema.featureNames);
    const batch = scaled.next(3000), width = scaled.schema.nFeatures;
    assert.deepEqual(batch.y, plain.y);
    const column = (rows, c) => Array.from({ length: 3000 }, (_, i) => rows[i * width + c]);
    assert.deepEqual(column(batch.x, 3), column(plain.x, 3));                    // elevel, a nominal column
    assert.ok(column(batch.x, 0).slice(1000).every((value) => Math.abs(value) < 4) && column(plain.x, 0).every((value) => value > 1000));
    scaled.restart();                                                            // the transform starts again too
    assert.deepEqual(scaled.next(3000), batch);

    // One column for each category, named column=category; the learner is built for the new schema.
    const hot = fx.Stream.transformed(fx.Stream.generator("Agrawal"), "OneHotEncoder");
    assert.equal(hot.schema.nFeatures, 40);
    assert.ok(hot.schema.featureNames.includes("elevel=level0") && hot.schema.categoriesOf(3).length === 0, hot.schema.featureNames.join(" "));
    const chained = fx.Stream.transformed(fx.Stream.transformed(fx.Stream.generator("Agrawal"), "OneHotEncoder"), "MinMaxScaler", { window_size: 500 });
    const run = fx.Prequential.classification(chained, new fx.Classifier("SGDClassifier", chained.schema), 1000);
    run.run(5000);
    assert.deepEqual([run.metrics().instances, run.windows().length], [5000, 5]);
    assert.throws(() => fx.Prequential.classification(fx.Stream.transformed(fx.Stream.generator("Agrawal"), "OneHotEncoder"),
        new fx.Classifier("NaiveBayes", fx.Stream.generator("Agrawal").schema)), /another schema/);

    // Missing values are filled with the mean so far (numeric) or the most frequent category (nominal).
    const csv = "a,b,y\n1,x,0\n3,x,1\n,,0\n5,z,1\n";
    assert.deepEqual(Array.from(fx.Stream.transformed(fx.Stream.fromCsv(csv, "y", true), "Imputer").next(10).x), [1, 0, 3, 0, 2, 0, 5, 1]);
    assert.throws(() => fx.Stream.transformed(fx.Stream.generator("SEA"), "Scaler"), /is not a transform/);
    assert.throws(() => fx.Stream.transformed(fx.Stream.generator("SEA"), "RobustScaler", { lower: 0.9, upper: 0.1 }), /quantiles/);

    // A rare class: about `keep` of its instances stay, the rest of the stream is as it was.
    const rare = fx.Stream.rare(fx.Stream.generator("SEA"), 1, 0.05, 3), labels = Array.from(rare.next(5000).y);
    const share = labels.filter((label) => label === 1).length / labels.length;
    assert.ok(share > 0.05 && share < 0.12, `share of the rare class: ${share}`);   // 64 % of SEA is class 1: 0.64 * 0.05 / (0.36 + 0.64 * 0.05) = 8 %
    rare.restart();
    assert.deepEqual(Array.from(rare.next(5000).y), labels);
    assert.throws(() => fx.Stream.rare(fx.Stream.generator("SEA"), 2, 0.1), /no class 2/);
    assert.throws(() => fx.Stream.rare(fx.Stream.generator("SEA"), 1, 0), /keep/);
    assert.throws(() => fx.Stream.rare(fx.Stream.generator("HyperPlaneRegression"), 0, 0.1), /no class 0/);
});

test("anomaly detection and clustering are evaluated over a stream", () => {
    // Points of one class far from the others and rare: the detector never sees a label and still ranks them first.
    const rows = [], labels = [];
    for (let i = 0; i < 4000; i++) {
        const odd = i % 50 === 49, wave = (k) => Math.sin(i * k) * 0.5;
        rows.push(odd ? 6 + wave(1.7) : wave(0.37), odd ? -6 + wave(2.3) : wave(0.91));
        labels.push(odd ? 1 : 0);
    }
    const schema = fx.Schema.classification(["a", "b"], ["normal", "odd"]);
    const points = () => fx.Stream.fromArrays(schema, rows, labels);
    const run = fx.Prequential.anomaly(points(), new fx.AnomalyDetector("HalfSpaceTrees", schema), 1000);
    assert.equal(run.run(10_000), 4000);
    const { auc, anomalies, instances } = run.metrics();
    assert.deepEqual([anomalies, instances], [80, 4000]);
    assert.ok(auc > 0.9, `auc ${auc}`);
    assert.equal(run.windows().length, 4);
    assert.ok(run.windows().slice(1).every((value) => value > 0.95), `windows ${run.windows()}`);
    assert.ok(run.modelBytes > 0 && run.drifts().length === 0);
    // With the other class as the anomaly the curve is the mirror image.
    const mirror = fx.Prequential.anomaly(points(), new fx.AnomalyDetector("HalfSpaceTrees", schema), 1000, 0);
    mirror.run(10_000);
    assert.ok(Math.abs(mirror.metrics().auc + auc - 1) < 1e-12);
    // A window without anomalies has no curve.
    const quiet = fx.Prequential.anomaly(points(), new fx.AnomalyDetector("Loda", schema), 40);
    quiet.run(100);
    assert.ok(Number.isNaN(quiet.windows()[0]) && quiet.windows()[1] >= 0);
    assert.throws(() => fx.Prequential.anomaly(fx.Stream.generator("HyperPlaneRegression"), new fx.AnomalyDetector("Loda", schema)), /with classes/);
    assert.throws(() => fx.Prequential.anomaly(points(), new fx.AnomalyDetector("Loda", schema), 100, 2), /no class 2/);
    assert.throws(() => fx.Prequential.anomaly(fx.Stream.generator("SEA"), new fx.AnomalyDetector("Loda", schema)), /another schema/);

    // Two groups far apart: the clusters hold one group each, so every instance is near a centre and with its own kind.
    const groups = fx.Prequential.clustering(points(), new fx.Clusterer("Clustream_with_kmeans", schema, { k: 2, max_num_kernels: 20 }), 1000);
    groups.run(10_000);
    const metrics = groups.metrics();
    assert.equal(metrics.instances, 4000);
    assert.ok(metrics.microClusters > 1 && metrics.microClusters <= 20 && metrics.macroClusters === 2, JSON.stringify(metrics));
    assert.ok(metrics.purity === 100 && metrics.ssq < 0.2, JSON.stringify(metrics));
    assert.equal(groups.windows().length, 4);
    const alone = new fx.Clusterer("Clustream_with_kmeans", schema, { k: 2, max_num_kernels: 20 });
    for (let i = 0; i < 4000; i++) alone.learn(rows.slice(2 * i, 2 * i + 2));
    const centres = alone.macroClusters().centers.map(([a]) => Math.round(a)).sort();
    assert.deepEqual(centres, [0, 6]);
    assert.equal(alone.instances, 4000);
    assert.equal(alone.microClusters().radii.length, alone.microClusters().weights.length);
    assert.equal(new fx.Clusterer("ClusTree", schema).macroClusters(), undefined);
    assert.throws(() => alone.learn([1, NaN]), /finite/);
    assert.throws(() => alone.learn([1]), /built for 2/);
    assert.throws(() => new fx.Clusterer("KMeans", schema), /is not a clusterer/);
    // A stream without classes has no purity.
    const plain = fx.Stream.generator("HyperPlaneRegression");
    const loose = fx.Prequential.clustering(plain, new fx.Clusterer("ClusTree", plain.schema), 500);
    loose.run(1000);
    assert.ok(loose.metrics().purity === null && loose.metrics().ssq > 0 && loose.metrics().macroClusters === null);
});

test("parameters: integers stay integers, unknown names and wrong values are errors", () => {
    const schema = fx.Stream.generator("SEA").schema;
    const tree = new fx.Classifier("HoeffdingTree", schema, { grace_period: 50, max_depth: 3, leaf_prediction: "MajorityClass" });
    assert.equal(tree.name, "HoeffdingTree");
    assert.throws(() => new fx.Classifier("HoeffdingTree", schema, { grace: 50 }), /unknown parameter grace; it has: .*grace_period/);
    assert.throws(() => new fx.Classifier("OnlineBagging", schema, { tree: { depth: 3 } }), /unknown parameter tree\.depth/);
    assert.throws(() => new fx.Classifier("KNN", schema, { k: 2.5 }), /invalid type/);
    assert.throws(() => new fx.Classifier("KNN", schema, { k: 0 }));
    assert.throws(() => new fx.Classifier("AdaptiveRandomForestClassifier", schema, { n_jobs: 4 }), /no threads/);
    assert.throws(() => new fx.Classifier("FIMTDD", schema), /is not a classifier/);
    assert.throws(() => new fx.Regressor("FIMTDD", schema), /regression schema/);
    assert.throws(() => new fx.Classifier("OzaBoost", schema, { base: "KNN" }), /base must be "HoeffdingTree" or "NaiveBayes"/);
    assert.equal(new fx.Classifier("DynamicWeightedMajority", schema, { base: "HoeffdingTree", tree: { grace_period: 50 } }).name, "DynamicWeightedMajority");
    // The parameters of the tree and of its option nodes are side by side; two names are a classifier and a regressor.
    assert.deepEqual([fx.defaults("ORTO").max_trees, fx.defaults("ORTO").grace_period], [10, 200]);
    const numbers = fx.Stream.generator("HyperPlaneRegression").schema;
    assert.equal(new fx.Regressor("ORTO", numbers, { max_trees: 3, grace_period: 100 }).name, "ORTO");
    assert.equal(new fx.Regressor("NoChange", numbers).predict(new Float64Array(10)), 0);
    assert.equal(new fx.Regressor("StochasticGradientTree", numbers, { grace_period: 100 }).name, "StochasticGradientTree");
    assert.throws(() => fx.defaults("Nothing"), /unknown name/);
});

test("a learner used instance by instance", () => {
    const schema = fx.Schema.classification(["size", { name: "colour", categories: ["red", "blue"] }], ["no", "yes"]);
    assert.deepEqual(schema.featureNames, ["size", "colour"]);
    assert.deepEqual(schema.categoriesOf(1), ["red", "blue"]);
    assert.deepEqual(Array.from(schema.encode([1.5, "blue"])), [1.5, 1]);
    assert.deepEqual(Array.from(schema.encode(["2", null])), [2, NaN]);
    assert.deepEqual(Array.from(schema.encode([undefined, "green"])), [NaN, NaN]);          // an unknown category is a missing value
    assert.equal(schema.classIndex("yes"), 1);
    assert.throws(() => schema.classIndex("maybe"), /not a class/);
    assert.throws(() => schema.encode([1]), /2 features/);

    const model = new fx.Classifier("NaiveBayes", schema);
    for (let i = 0; i < 200; i++) {
        const blue = i % 2;
        model.learn(schema.encode([blue ? 5 + (i % 3) : 1 + (i % 3), blue ? "blue" : "red"]), blue);
    }
    assert.equal(model.predict(schema.encode([6, "blue"])), 1);
    assert.equal(model.predict(schema.encode([1, "red"])), 0);
    const proba = model.predictProba(schema.encode([6, null]));
    assert.equal(proba.length, 2);
    assert.ok(Math.abs(proba[0] + proba[1] - 1) < 1e-9 && proba[1] > 0.9);
    assert.ok(model.modelBytes > 0);
    assert.throws(() => model.learn([1, 0], 2));                                 // not a class
    assert.throws(() => model.learn([1, 5], 0));                                 // not a category
    assert.throws(() => model.predict([1]), /2 features/);
    model.reset();
    assert.deepEqual(Array.from(model.predictProba([1, 0])), [0.5, 0.5]);

    const regression = fx.Schema.regression(["a", "b"]);
    const line = new fx.Regressor("SGDRegressor", regression);
    for (let i = 0; i < 5000; i++) {
        const [a, b] = [(i % 17) / 17, (i % 5) / 5];
        line.learn([a, b], 3 * a - 2 * b + 1);
    }
    assert.ok(Math.abs(line.predict([0.5, 0.5]) - 1.5) < 0.1, `predicted ${line.predict([0.5, 0.5])}`);
    assert.throws(() => line.learn([0, 0], NaN), /finite/);
});

test("a drift joins two streams at the position given", () => {
    const sea = (f) => fx.Stream.generator("SEA", { function: f, noise_percentage: 0 });
    const width = 3, labels = (stream, n) => Array.from(stream.next(n).y);
    // A width of 0 is a step: the first 1000 instances are the first stream's, the rest the second's.
    const step = fx.Stream.drift(sea(1), sea(3), 1000, 0);
    const [first, second] = [sea(1), sea(3)];
    assert.deepEqual(labels(step, 1000), labels(first, 1000));
    assert.deepEqual(labels(step, 500), labels(second, 500));
    // A gradual one mixes them around the position, and is the same again after restart().
    const gradual = fx.Stream.drift(sea(1), sea(3), 1000, 400, 7);
    const before = gradual.next(2000);
    gradual.restart();
    assert.deepEqual(gradual.next(2000), before);
    const rule = (f) => (x) => (x[0] + x[1] <= [8, 9, 7, 9.5][f - 1] ? 0 : 1);
    const share = (from, to) => {
        let old = 0, told = 0;
        for (let i = from; i < to; i++) {
            const x = before.x.subarray(i * width, (i + 1) * width), [a, b] = [rule(1)(x), rule(3)(x)];
            if (a !== b) { told++; old += before.y[i] === a; }
        }
        return old / told;                  // of the instances the two concepts label differently, the share labelled by the old one
    };
    assert.equal(share(0, 400), 1);
    assert.ok(share(900, 1100) > 0.2 && share(900, 1100) < 0.8, `share at the position: ${share(900, 1100)}`);
    assert.equal(share(1600, 2000), 0);
    assert.throws(() => fx.Stream.drift(sea(1), fx.Stream.generator("Agrawal"), 10, 0), /same features/);

    // A learner that adapts recovers; the detector signals after the change and not before.
    const run = fx.Prequential.classification(fx.Stream.drift(sea(1), sea(3), 20_000, 0), new fx.Classifier("HoeffdingAdaptiveTree", step.schema), 2000,
        new fx.DriftDetector("ADWIN"));
    while (run.instances < 40_000) run.run(3000);
    assert.equal(run.instances, 42_000);
    assert.equal(run.windows().length, 21);
    assert.ok(run.drifts().length > 0 && run.drifts().every((at) => at > 20_000 && at < 23_000), `drifts at ${run.drifts()}`);
    assert.ok(run.windows().at(-1) > 97, `last window: ${run.windows().at(-1)}`);
});

test("rows of your own: CSV text and arrays", () => {
    const lines = ["size,colour,note,label"];
    for (let i = 0; i < 300; i++) lines.push(`${i % 10 === 3 ? "" : (i % 2 ? 5 : 1) + (i % 3) / 10},${i % 2 ? "blue" : "red"},"a, ""quoted"" note",${i % 2 ? "yes" : "no"}`);
    const csv = lines.join("\r\n") + "\n";
    const stream = fx.Stream.fromCsv(csv, "label");
    assert.deepEqual(stream.schema.featureNames, ["size", "colour", "note"]);
    assert.deepEqual(stream.schema.classNames, ["no", "yes"]);
    assert.deepEqual(stream.schema.categoriesOf(1), ["blue", "red"]);
    assert.deepEqual(stream.schema.categoriesOf(2), ['a, "quoted" note']);
    const batch = stream.next(1000);
    assert.equal(batch.n, 300);                                                  // the stream ends
    assert.deepEqual(Array.from(batch.x.subarray(0, 6)), [1, 1, 0, 5.1, 0, 0]);
    assert.ok(Number.isNaN(batch.x[9]));                                         // the empty value of row 3
    assert.equal(stream.next(10).n, 0);
    stream.restart();
    const run = fx.Prequential.classification(stream, new fx.Classifier("HoeffdingTree", stream.schema), 100);
    assert.equal(run.run(1000), 300);
    assert.equal(run.run(1000), 0);
    assert.ok(run.metrics().accuracy > 90);

    // A numeric target is a regression unless told otherwise; the last column is the target by default.
    const numbers = "a;b;y\n1;2;0\n2;1;1\n3;5;10\n4;4;2\n";
    assert.equal(fx.Stream.fromCsv(numbers, undefined, undefined, ";").schema.isRegression, true);
    assert.deepEqual(fx.Stream.fromCsv(numbers, undefined, true, ";").schema.classNames, ["0", "1", "2", "10"]);
    assert.deepEqual(fx.Stream.fromCsv(numbers, "a", undefined, ";").schema.featureNames, ["b", "y"]);
    assert.throws(() => fx.Stream.fromCsv("a,b,y\n1,2\n"), /row 2 has 2 values/);
    assert.throws(() => fx.Stream.fromCsv("a,y\n1,\n"), /row 2 has no target/);
    assert.throws(() => fx.Stream.fromCsv(numbers, "z", undefined, ";"), /no column "z"/);
    assert.throws(() => fx.Stream.fromCsv(""), /empty/);

    const schema = fx.Schema.classification(["a", "b"], ["x", "y"]);
    const arrays = fx.Stream.fromArrays(schema, new Float64Array([1, 2, 3, 4, 5, 6]), [0, 1, 1]);
    assert.deepEqual(Array.from(arrays.next(2).y), [0, 1]);
    assert.equal(arrays.next(2).n, 1);
    assert.throws(() => fx.Stream.fromArrays(schema, [1, 2, 3], [0, 1]), /2 values for each row/);
    assert.throws(() => fx.Stream.fromArrays(schema, [1, 2], [2]), /not the index of a class/);
});

test("an evaluation in slices is the same as in one go, and refuses another schema", () => {
    const make = () => {
        const stream = fx.Stream.generator("Agrawal");
        return fx.Prequential.classification(stream, new fx.Classifier("HoeffdingTree", stream.schema), 1000);
    };
    const [whole, sliced] = [make(), make()];
    whole.run(10_000);
    for (let i = 0; i < 40; i++) sliced.run(250);
    assert.deepEqual(sliced.metrics(), whole.metrics());
    assert.deepEqual(sliced.windows(), whole.windows());
    assert.equal(whole.metrics().instances, 10_000);
    assert.ok(whole.modelBytes > 0);
    const sea = fx.Stream.generator("SEA");
    assert.throws(() => fx.Prequential.classification(fx.Stream.generator("Agrawal"), new fx.Classifier("NaiveBayes", sea.schema)), /another schema/);
    assert.equal(make().metrics().instances, 0);
});

test("the worker gives the result of running in this thread, and stops when told", async () => {
    const spec = {
        stream: { drift: { before: { generator: "SEA", params: { function: 1 } }, after: { generator: "SEA", params: { function: 3 } }, position: 5000, width: 500 } },
        learner: { name: "AdaptiveRandomForestClassifier", params: { n_trees: 5 } }, windowSize: 1000, detector: { name: "ADWIN" },
    };
    const here = buildEvaluation(fx, spec);
    here.run(10_000);

    const worker = new EvaluationWorker();
    try {
    const windows = [], reports = [];
    const result = await worker.run(spec, { limit: 10_000, chunk: 1500, onProgress: (report) => { reports.push(report.instances); windows.push(...report.windows); } });
    assert.deepEqual(reports, [1500, 3000, 4500, 6000, 7500, 9000, 10_000]);
    assert.deepEqual(result.metrics, here.metrics());
    assert.deepEqual(windows, Array.from(here.windows()));
    assert.equal(result.type, "done");
    assert.ok(result.modelBytes > 0 && result.seconds > 0);

    // A CSV stream ends by itself; a generator runs until stopped.
    const csv = "a,y\n" + Array.from({ length: 50 }, (_, i) => `${i},${i % 2}`).join("\n");
    assert.equal((await worker.run({ stream: { csv, classification: true }, learner: { name: "NaiveBayes" } })).instances, 50);
    assert.equal((await worker.run({ stream: { csv }, learner: { name: "TargetMean" } })).metrics.mae > 0, true);
    const endless = worker.run({ stream: { generator: "SEA" }, learner: { name: "NaiveBayes" } }, { chunk: 500, onProgress: (report) => report.instances >= 2000 && worker.stop() });
    const stopped = await endless;
    assert.ok(stopped.instances >= 2000 && stopped.instances < 100_000, `stopped at ${stopped.instances}`);
    await assert.rejects(worker.run({ stream: { generator: "Nothing" }, learner: { name: "NaiveBayes" } }), /is not a generator/);

    // The other tasks, and streams made of streams, as plain objects.
    const rare = { rare: { stream: { transform: { stream: { generator: "RandomRBF" }, name: "MinMaxScaler" } }, classIndex: 1, keep: 0.05 } };
    const byWindow = [];
    const detected = await worker.run({ stream: rare, task: "anomaly", learner: { name: "HalfSpaceTrees" }, windowSize: 20, anomalyClass: 1 },
        { limit: 2000, chunk: 1000, onProgress: (report) => byWindow.push(...report.windows) });
    const direct = buildEvaluation(fx, { stream: rare, task: "anomaly", learner: { name: "HalfSpaceTrees" }, windowSize: 20, anomalyClass: 1 });
    direct.run(2000);
    assert.deepEqual(detected.metrics, direct.metrics());
    assert.ok(detected.metrics.auc > 0 && detected.metrics.anomalies > 20 && detected.metrics.anomalies < 200, JSON.stringify(detected.metrics));
    assert.ok(byWindow.length === 100 && byWindow.includes(null) && byWindow.some((value) => value > 0), "a window without anomalies is null");
    const grouped = await worker.run({ stream: { generator: "RandomRBF" }, task: "clustering", learner: { name: "Clustream", params: { max_num_kernels: 30 } } }, { limit: 3000 });
    assert.ok(grouped.metrics.microClusters === 30 && grouped.metrics.purity > 50 && grouped.instances === 3000, JSON.stringify(grouped.metrics));
    await assert.rejects(worker.run({ stream: { generator: "SEA" }, task: "ranking", learner: { name: "NaiveBayes" } }), /task is/);
    await assert.rejects(worker.run({ stream: { generator: "SEA" }, learner: { name: "FIMTDD" } }), /is not a classifier/);
    } finally {
        await worker.terminate();       // also when an assertion fails: a thread left running keeps the test run from ending
    }
});

test("require() loads the same library", () => {
    const required = createRequire(import.meta.url)("../pkg/index.node.cjs");
    assert.equal(required.version(), fx.version());
    assert.deepEqual(Object.keys(required).sort(), Object.keys(fx).sort());
    assert.equal(fx.version(), JSON.parse(readFileSync(new URL("../pkg/package.json", import.meta.url))).version);
});

test("the example of the guide prints what the guide says", () => {
    const here = (path) => fileURLToPath(new URL(path, import.meta.url));
    const folder = mkdtempSync(join(tmpdir(), "fugaxml-example-"));          // where "fugaxml" is the package just built
    try {
        mkdirSync(join(folder, "node_modules"));
        symlinkSync(here("../pkg"), join(folder, "node_modules", "fugaxml"), "dir");
        cpSync(here("../examples/quickstart.mjs"), join(folder, "quickstart.mjs"));
        const output = execFileSync(process.execPath, [join(folder, "quickstart.mjs")], { encoding: "utf8" });
        assert.equal(output, readFileSync(here("../examples/quickstart.out"), "utf8"));
        const guide = readFileSync(here("../../../docs/javascript.md"), "utf8");
        assert.ok(guide.includes(readFileSync(here("../examples/quickstart.mjs"), "utf8").trimEnd()), "the guide does not show the example as it is");
        assert.ok(guide.includes(output.trimEnd()), "the guide does not show the output of the example");
    } finally {
        rmSync(folder, { recursive: true, force: true });
    }
});

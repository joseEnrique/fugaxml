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

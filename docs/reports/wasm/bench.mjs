// Speed of the WebAssembly build in Node.js: instances per second of a prequential
// evaluation, median of 5 runs after one to warm up. One JSON line for each case.
//
//     crates/fugaxml-wasm/build.sh && node docs/reports/wasm/bench.mjs > docs/reports/wasm/node.jsonl
import * as fx from "../../../crates/fugaxml-wasm/pkg/index.node.mjs";
import { CASES, INSTANCES } from "./cases.mjs";

for (const [learner, generator, params] of CASES) {
    const seconds = [];
    let accuracy;
    for (let repeat = 0; repeat < 6; repeat++) {
        const stream = fx.Stream.generator(generator);
        const run = fx.Prequential.classification(stream, new fx.Classifier(learner, stream.schema, params), 1000);
        const started = performance.now();
        run.run(INSTANCES);
        seconds.push((performance.now() - started) / 1000);
        accuracy = run.metrics().accuracy;
        run.free();
    }
    const median = seconds.slice(1).sort((a, b) => a - b)[2];
    console.log(JSON.stringify({ platform: `node ${process.version} wasm`, learner, generator, instances: INSTANCES, seconds: median, per_second: Math.round(INSTANCES / median), accuracy }));
}

// A worker that runs prequential evaluations away from the page's thread.
// It is a module worker in a browser and a worker thread in Node.js; use it
// through EvaluationWorker (evaluation-worker.js).
//
// It receives  {type: "start", id, spec, chunk, limit}  and  {type: "stop"}
// and posts    {type: "progress" | "done", id, instances, metrics, windows, drifts, modelBytes, seconds}
//              {type: "error", id, message}
// `windows` and `drifts` hold only what is new since the last message.
const inNode = typeof self === "undefined";
const port = inNode ? (await import("node:worker_threads")).parentPort : self;
const lib = await import(inNode ? "./index.node.mjs" : "./index.js");
const { buildEvaluation } = await import("./spec.js");
await lib.init();

let stopped = false;

async function run({ id, spec, chunk = 1000, limit = Infinity }) {
    stopped = false;
    const evaluation = buildEvaluation(lib, spec);
    const started = performance.now();
    let windows = 0, drifts = 0, ended = false;
    const report = (type) => {
        const allWindows = evaluation.windows(), allDrifts = evaluation.drifts();
        port.postMessage({
            type, id, instances: evaluation.instances, metrics: evaluation.metrics(), windows: Array.from(allWindows.slice(windows), (value) => (Number.isNaN(value) ? null : value)),
            drifts: Array.from(allDrifts.slice(drifts)), modelBytes: evaluation.modelBytes, seconds: (performance.now() - started) / 1000,
        });
        windows = allWindows.length;
        drifts = allDrifts.length;
    };
    while (!stopped && !ended && evaluation.instances < limit) {
        const wanted = Math.min(chunk, limit - evaluation.instances);
        ended = evaluation.run(wanted) < wanted;
        report("progress");
        await new Promise((resolve) => setTimeout(resolve, 0));        // let a "stop" in
    }
    report("done");
    evaluation.free();
}

function receive(message) {
    if (message.type === "stop") {
        stopped = true;
    } else if (message.type === "start") {
        run(message).catch((error) => port.postMessage({ type: "error", id: message.id, message: String(error.message ?? error) }));
    }
}

if (inNode) port.on("message", receive);
else port.onmessage = (event) => receive(event.data);
port.postMessage({ type: "ready" });

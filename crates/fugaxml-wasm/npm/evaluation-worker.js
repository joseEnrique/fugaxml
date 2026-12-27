// Prequential evaluations in a worker, so that the page stays responsive
// (or, in Node.js, the event loop). One evaluation at a time per worker; use
// several workers to compare learners side by side.
//
//   const worker = new EvaluationWorker();
//   const result = await worker.run(spec, {limit: 100_000, onProgress: (p) => draw(p)});
//   worker.terminate();

export class EvaluationWorker {
    /** `worker`: a Worker of your own running this package's worker.js (a bundler may need you to create it). */
    constructor(worker) {
        this._next = 0;
        this._pending = new Map();
        this._ready = (worker ? Promise.resolve(worker) : createWorker()).then((created) => {
            this._worker = created;
            return new Promise((resolve, reject) => {
                const receive = (message) => {
                    if (message.type === "ready") return resolve();
                    const pending = this._pending.get(message.id);
                    if (!pending) return;
                    if (message.type === "progress") return pending.onProgress?.(message);
                    this._pending.delete(message.id);
                    message.type === "done" ? pending.resolve(message) : pending.reject(new Error(message.message));
                };
                if (typeof created.on === "function") {                // a worker thread of Node.js
                    created.on("message", receive);
                    created.on("error", reject);
                } else {
                    created.onmessage = (event) => receive(event.data);
                    created.onerror = (event) => reject(new Error(event.message ?? "the worker could not start"));
                }
            });
        });
    }

    /**
     * Runs the evaluation described by `spec` (see spec.js) and resolves with its last report.
     * `limit`: instances to process (the whole stream by default; a generator never ends, so give one).
     * `chunk`: instances between two reports. `onProgress`: called with each report.
     */
    async run(spec, { limit, chunk, onProgress } = {}) {
        await this._ready;
        const id = this._next++;
        return new Promise((resolve, reject) => {
            this._pending.set(id, { resolve, reject, onProgress });
            this._worker.postMessage({ type: "start", id, spec, chunk, limit });
        });
    }

    /** Ends the evaluation that is running: its `run` resolves with what was done. */
    stop() {
        this._worker?.postMessage({ type: "stop" });
    }

    terminate() {
        return this._ready.then(() => this._worker.terminate(), () => undefined);
    }
}

async function createWorker() {
    const url = new URL("./worker.js", import.meta.url);
    if (typeof Worker !== "undefined") return new Worker(url, { type: "module" });
    const { Worker: Thread } = await import("node:worker_threads");
    return new Thread(url);
}

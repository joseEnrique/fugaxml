// Browsers and bundlers. Call `await init()` once before anything else:
// it fetches and compiles the WebAssembly module.
import load from "./web/fugaxml_wasm.js";

export * from "./web/fugaxml_wasm.js";

let ready;

/** Loads the WebAssembly module. `input`: its URL, a Response or its bytes; by default the file next to this one. */
export function init(input) {
    ready ??= load(input === undefined ? undefined : { module_or_path: input }).then(() => undefined);
    return ready;
}

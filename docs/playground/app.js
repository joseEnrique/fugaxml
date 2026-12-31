// The playground: streams, drift and models chosen in the page; every model
// is evaluated (test, then train) in its own Web Worker and drawn as it goes.
import * as fx from "./pkg/index.js";
import { EvaluationWorker } from "./pkg/evaluation-worker.js";
import { buildStream } from "./pkg/spec.js";

const $ = (id) => document.getElementById(id);
const MAX_MODELS = 6;
// The values of the parameters that are one of a few names.
export const CHOICES = {
    split_criterion: ["InfoGain", "Gini"],
    leaf_prediction: ["MajorityClass", "NaiveBayes", "NaiveBayesAdaptive"],
    missing_split: ["Weighted", "Stop", "MostCommon"],
    base: ["HoeffdingTree", "NaiveBayes"],
    stm_error: ["Incremental", "Recalculate"],
    aggregation: ["Average", "BestTree"],
    ensemble_regularizer: ["HardL0", "L0", "L1", "None"],
};
// What is measured in each window, the columns of the table, and the models a task starts with.
const TASKS = {
    classification: { measure: "accuracy (%)", list: "classifiers", start: ["HoeffdingTree", "HoeffdingAdaptiveTree", "NaiveBayes"],
        columns: [["Accuracy (%)", "accuracy", 2], ["Kappa (%)", "kappa", 2], ["Macro F1 (%)", "macroF1", 2]],
        caption: "Accuracy inside each window of W instances, each instance predicted before it is learned" },
    regression: { measure: "RMSE", list: "regressors", start: ["FIMTDD", "SGDRegressor", "TargetMean"],
        columns: [["MAE", "mae", 2], ["RMSE", "rmse", 2], ["R²", "r2", 4]],
        caption: "RMSE inside each window of W instances, each instance predicted before it is learned" },
    anomaly: { measure: "AUC", list: "anomalyDetectors", start: ["HalfSpaceTrees", "OnlineIsolationForest", "Loda"],
        columns: [["AUC", "auc", 4], ["Anomalies", "anomalies", 0]],
        caption: "Area under the ROC curve inside each window of W instances, each instance scored before it is learned; a window without anomalies has no value" },
    clustering: { measure: "SSQ", list: "clusterers", start: ["Clustream", "ClusTree", "Denstream_with_dbscan"],
        columns: [["Micro-clusters", "microClusters", 0], ["Clusters", "macroClusters", 0], ["SSQ", "ssq", 4], ["Purity (%)", "purity", 2]],
        caption: "Mean squared distance from each instance of a window of W to the nearest micro-cluster at the end of the window (lower is tighter)" },
};
const HIDDEN = new Set(["n_jobs"]);            // there are no threads inside one WebAssembly module

// -- the theme of the documentation page this is shown in ------------------------------------------------------

function theme() {
    let scheme;
    try {
        scheme = parent !== window && parent.document.body.getAttribute("data-md-color-scheme");
    } catch { /* another origin */ }
    const dark = scheme ? scheme === "slate" : matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    draw();
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", theme);
try {
    if (parent !== window) new MutationObserver(theme).observe(parent.document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
} catch { /* another origin */ }

// -- parameter forms ---------------------------------------------------------------------------------------

/** Fills `box` with one field for each parameter of `values` (nested objects as `a.b`). */
function fields(box, values, prefix = "") {
    if (!prefix) box.replaceChildren();
    for (const [key, value] of Object.entries(values)) {
        if (HIDDEN.has(key)) continue;
        const path = prefix + key;
        const group = value !== null && typeof value === "object" && !Array.isArray(value);
        if (group && Object.keys(value).length > 2) {                 // a group of parameters, not a tagged value like {Fraction: 0.6}
            fields(box, value, path + ".");
            continue;
        }
        const label = document.createElement("label");
        let input;
        if (typeof value === "boolean") {
            input = Object.assign(document.createElement("input"), { type: "checkbox", checked: value });
            label.className = "check";
            label.append(input, path);
        } else {
            if (CHOICES[key] && typeof value === "string") {
                input = document.createElement("select");
                input.append(...CHOICES[key].map((choice) => new Option(choice, choice, false, choice === value)));
            } else if (typeof value === "number") {
                input = Object.assign(document.createElement("input"), { type: "number", step: "any", value });
            } else {                                                  // null, a tagged value or a name: written as JSON
                input = Object.assign(document.createElement("input"), { type: "text", value: JSON.stringify(value), title: "A JSON value" });
            }
            label.append(path, input);
        }
        input.dataset.path = path;
        input.dataset.kind = input.tagName === "SELECT" ? "choice" : typeof value === "number" || typeof value === "boolean" ? typeof value : "json";
        box.append(label);
    }
}

/** The parameters written in `box`; throws with the name of the field that cannot be read. */
function read(box) {
    const out = {};
    for (const input of box.querySelectorAll("[data-path]")) {
        let value;
        input.classList.remove("bad");
        try {
            if (input.dataset.kind === "boolean") value = input.checked;
            else if (input.dataset.kind === "choice") value = input.value;
            else if (input.dataset.kind === "number") {
                value = Number(input.value);
                if (input.value.trim() === "" || !Number.isFinite(value)) throw new Error("not a number");
            } else value = JSON.parse(input.value);
        } catch (error) {
            input.classList.add("bad");
            throw new Error(`${input.dataset.path}: ${error.message}`);
        }
        const keys = input.dataset.path.split(".");
        keys.slice(0, -1).reduce((at, key) => (at[key] ??= {}), out)[keys.at(-1)] = value;
    }
    return out;
}

// -- the stream --------------------------------------------------------------------------------------------

let csvText = null;
let task = "classification";

/** The source as it is, before a class is made rare and the features transformed. */
function sourceSpec() {
    if ($("source").value === "csv") {
        if (csvText === null) throw new Error("choose a CSV file");
        return { csv: csvText, target: $("target").value || undefined, classification: $("classes").checked || undefined };
    }
    const before = { generator: $("source").value, params: read($("stream-params")) };
    if (!$("drift").checked) return before;
    const after = { generator: $("source").value, params: read($("after-params")) };
    return { drift: { before, after, position: Number($("position").value), width: Number($("width").value) } };
}

function streamSpec() {
    let spec = sourceSpec();
    if (task === "anomaly") {
        const keep = Number($("keep").value);
        if (!(keep > 0 && keep <= 1)) throw new Error("the share kept is above 0 and at most 1");
        if (keep < 1) spec = { rare: { stream: spec, classIndex: Number($("anomaly-class").value), keep } };
    }
    if ($("transform").value) spec = { transform: { stream: spec, name: $("transform").value, params: read($("transform-params")) } };
    return spec;
}

/** The position of the drift of a stream description, through what wraps it. */
const driftOf = (spec) => spec.drift ?? (spec.rare ?? spec.transform ? driftOf((spec.rare ?? spec.transform).stream) : null);

/** After the source changes: its forms, and the models that fit its task. */
function sourceChanged() {
    const csv = $("source").value === "csv";
    $("csv").hidden = !csv;
    $("generator").hidden = $("drift-box").hidden = csv;
    if (!csv) {
        const defaults = fx.defaults($("source").value);
        fields($("stream-params"), defaults);
        // The concept after the drift starts as another one: another function, or another seed of what the generator draws its concept from.
        const concept = ["function", "model_seed", "tree_seed", "seed"].find((key) => key in defaults);
        fields($("after-params"), { ...defaults, [concept]: concept === "function" && $("source").value === "SEA" ? 3 : 2 });
    }
    refreshTask();
}

function refreshTask() {
    let now = task, classes = null;
    try {
        const stream = buildStream(fx, sourceSpec());
        classes = stream.schema.classNames ?? null;
        stream.free();
        say("");
    } catch (error) {
        if ($("source").value !== "csv" || csvText !== null) say(error.message, true);
        classes = task === "regression" ? null : [];                  // the source cannot be read yet: the task stays
    }
    $("task").options[1].disabled = classes === null;                 // an anomaly is a class of the stream
    if (classes === null && $("task").value === "anomaly") $("task").value = "supervised";
    now = $("task").value === "supervised" ? (classes === null ? "regression" : "classification") : $("task").value;
    if (classes && classes.join("\n") !== [...$("anomaly-class").options].map((option) => option.text).join("\n")) {
        $("anomaly-class").replaceChildren(...classes.map((name, i) => new Option(name, i, false, i === classes.length - 1)));
    }
    if (now !== task || !$("model-name").options.length) {
        task = now;
        $("model-name").replaceChildren(...fx.catalog()[TASKS[task].list].map((name) => new Option(name)));
        for (const model of [...models]) removeModel(model);
        for (const name of TASKS[task].start) addModel(name);
    }
    $("anomaly-fields").hidden = task !== "anomaly";
    $("detector-box").hidden = task !== "classification";
    $("drift-fields").hidden = !$("drift").checked;
}

/** Groups of points are what a detector of anomalies or a clusterer can find: the first time, the source becomes one that has them. */
function taskChosen() {
    if ($("task").value !== "supervised" && $("source").value === "SEA") {
        $("source").value = "RandomRBF";
        return sourceChanged();
    }
    refreshTask();
}

function transformChosen() {
    const name = $("transform").value;
    $("transform-params").replaceChildren();
    if (name) fields($("transform-params"), fx.defaults(name));
}

$("file").addEventListener("change", async () => {
    const file = $("file").files[0];
    if (!file) return;
    csvText = await file.text();
    const header = csvText.split(/\r?\n/, 1)[0].split(",").map((name) => name.trim().replace(/^"|"$/g, ""));
    $("target").replaceChildren(...header.map((name, i) => new Option(name, name, false, i === header.length - 1)));
    $("limit").value = Math.max(1, csvText.split("\n").filter((line) => line.trim()).length - 1);
    refreshTask();
});

// -- the models --------------------------------------------------------------------------------------------

const models = [];          // {slot, name, box, element, windows, drifts, report, error, worker}

function addModel(name) {
    if (models.length >= MAX_MODELS) return say(`At most ${MAX_MODELS} models: remove one first.`, true);
    const slot = [1, 2, 3, 4, 5, 6].find((s) => !models.some((model) => model.slot === s));        // a colour stays with its model
    const element = document.createElement("details");
    element.className = "model";
    const summary = document.createElement("summary");
    const swatch = Object.assign(document.createElement("span"), { className: "swatch" });
    swatch.style.background = `var(--s${slot})`;
    const remove = Object.assign(document.createElement("button"), { type: "button", className: "remove", textContent: "×", title: `Remove ${name}` });
    remove.setAttribute("aria-label", `Remove ${name}`);
    summary.append(swatch, Object.assign(document.createElement("span"), { className: "name", textContent: name }), remove);
    const box = Object.assign(document.createElement("div"), { className: "params" });
    fields(box, fx.defaults(name));
    if (!box.children.length) box.append(Object.assign(document.createElement("p"), { className: "hint", textContent: "No parameters." }));
    element.append(summary, box);
    const model = { slot, name, box, element, windows: [], drifts: [], report: null, error: null, worker: null };
    remove.addEventListener("click", (event) => { event.preventDefault(); removeModel(model); });
    models.push(model);
    $("models").append(element);
    table();
    draw();
}

function removeModel(model) {
    model.worker?.terminate();
    model.element.remove();
    models.splice(models.indexOf(model), 1);
    table();
    draw();
}

// -- running -----------------------------------------------------------------------------------------------

let running = 0;
let shown = { limit: 0, window: 1000, drift: null };       // what the chart on screen was run with

function say(message, error = false) {
    $("status").textContent = message;
    $("status").className = error ? "error" : "";
}

async function run() {
    let stream, limit, windowSize, specs;
    try {
        stream = streamSpec();
        limit = Math.floor(Number($("limit").value));
        windowSize = Math.floor(Number($("window").value));
        if (!(limit >= 1 && windowSize >= 1)) throw new Error("instances and window must be at least 1");
        if (!models.length) throw new Error("add a model");
        const detector = task === "classification" && $("detector").value ? { name: $("detector").value } : undefined;
        const kind = task === "anomaly" ? { task, anomalyClass: Number($("anomaly-class").value) } : task === "clustering" ? { task } : {};
        specs = models.map((model) => ({ stream, ...kind, learner: { name: model.name, params: read(model.box) }, windowSize, detector }));
    } catch (error) {
        return say(error.message, true);
    }
    const drift = driftOf(stream);
    // With a class made rare the stream is shorter than its source: the position of the drift is not where it is drawn.
    shown = { limit, window: windowSize, drift: drift && !stream.rare && !stream.transform?.stream.rare ? { position: drift.position, width: drift.width } : null };
    $("run").disabled = true;
    $("stop").disabled = false;
    say(`Running ${models.length} model${models.length > 1 ? "s" : ""}…`);
    running = models.length;
    const chunk = Math.max(windowSize, Math.ceil(limit / 200));
    await Promise.all(models.map(async (model, i) => {
        Object.assign(model, { windows: [], drifts: [], report: null, error: null, worker: new EvaluationWorker() });
        const progress = (report) => {
            model.windows.push(...report.windows);
            model.drifts.push(...report.drifts);
            model.report = report;
            schedule();
        };
        try {
            progress(await model.worker.run(specs[i], { limit, chunk, onProgress: progress }));
        } catch (error) {
            model.error = error.message;
            schedule();
        }
        model.worker?.terminate();
        model.worker = null;
        running -= 1;
    }));
    $("run").disabled = false;
    $("stop").disabled = true;
    say(models.some((model) => model.error) ? "Finished with errors." : "Finished.", models.some((model) => model.error));
    table();
    draw();
    windowsTable();
}

let pending = false;
function schedule() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; table(); draw(); });
}

// -- results: table and chart ------------------------------------------------------------------------------

const number = (value, digits = 2) => (value === null || value === undefined ? "–" : value.toLocaleString("en", { minimumFractionDigits: digits, maximumFractionDigits: digits }));
const bytes = (value) => (value >= 1 << 20 ? `${number(value / (1 << 20), 1)} MiB` : `${number(value / 1024, 1)} KiB`);
const measure = () => TASKS[task].measure;
const inWindow = (value) => number(value, task === "anomaly" || task === "clustering" ? 4 : 2);

function table() {
    const columns = TASKS[task].columns, detects = task === "classification";
    const head = ["Model", "Instances", ...columns.map(([title]) => title), ...(detects ? ["Drifts detected"] : []), "Model size", "Instances / s"];
    $("results").tHead.replaceChildren(row(head, "th"));
    $("results").tBodies[0].replaceChildren(...models.map((model) => {
        const name = document.createElement("span");
        const swatch = Object.assign(document.createElement("span"), { className: "swatch" });
        swatch.style.background = `var(--s${model.slot})`;
        name.append(swatch, model.name);
        if (model.error) {
            const tr = row([name, model.error]);
            tr.lastChild.className = "error";
            tr.lastChild.colSpan = head.length - 1;
            return tr;
        }
        const r = model.report;
        if (!r) return row([name, ...head.slice(1).map(() => "–")]);
        return row([name, number(r.instances, 0), ...columns.map(([, key, digits]) => number(r.metrics[key], digits)),
            ...(detects ? [number(model.drifts.length, 0)] : []), bytes(r.modelBytes), number(r.instances / r.seconds, 0)]);
    }));
    $("chart-caption").textContent = TASKS[task].caption.replace("W", number(shown.window, 0))
        + (shown.drift ? `; the dashed line is the concept drift at ${number(shown.drift.position, 0)}` : "") + (detects ? "; triangles are the drifts each detector signalled." : ".");
}

function row(cells, tag = "td") {
    const tr = document.createElement("tr");
    tr.append(...cells.map((cell) => { const element = document.createElement(tag); element.append(cell); return element; }));
    return tr;
}

function windowsTable() {
    const length = Math.max(0, ...models.map((model) => model.windows.length));
    const body = Array.from({ length }, (_, i) => row([number((i + 1) * shown.window, 0), ...models.map((model) => inWindow(model.windows[i]))]));
    $("windows").replaceChildren(row([`Instances`, ...models.map((model) => `${model.name}, ${measure()}`)], "th"), ...body);
}

const canvas = $("chart");
let hover = null;        // the window under the pointer
let geometry = null;

function draw() {
    if (!canvas.clientWidth) return;
    const css = getComputedStyle(document.documentElement), colour = (name) => css.getPropertyValue(name).trim();
    const ratio = devicePixelRatio || 1, [width, height] = [canvas.clientWidth, canvas.clientHeight];
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const c = canvas.getContext("2d");
    c.scale(ratio, ratio);
    c.font = "12px 'Fira Sans', system-ui, sans-serif";
    const values = models.flatMap((model) => model.windows).filter(Number.isFinite);
    const xMax = Math.max(shown.limit, shown.window, ...models.map((model) => model.windows.length * shown.window));
    // Accuracy keeps 100 at the top and opens downwards to the ten under the lowest value; an error starts at 0.
    // An area under the curve has its whole scale, with 0.5 (a detector that knows nothing) in the middle.
    const [yMin, yMax] = task === "classification" ? [Math.min(90, Math.floor(Math.min(100, ...values) / 10) * 10), 100]
        : task === "anomaly" ? [0, 1] : [0, nice(Math.max(1e-9, ...values))];
    const plot = { left: 46, right: width - 12, top: 10, bottom: height - 50 };
    const x = (instances) => plot.left + (plot.right - plot.left) * instances / xMax;
    const y = (value) => plot.bottom - (plot.bottom - plot.top) * (value - yMin) / (yMax - yMin);
    geometry = { plot, xMax, x, y };

    c.lineWidth = 1;
    c.textBaseline = "middle";
    for (let i = 0; i <= 5; i++) {                                    // recessive grid, labels in the muted ink
        const value = yMin + (yMax - yMin) * i / 5;
        c.strokeStyle = colour("--grid");
        c.beginPath(); c.moveTo(plot.left, Math.round(y(value)) + .5); c.lineTo(plot.right, Math.round(y(value)) + .5); c.stroke();
        c.fillStyle = colour("--muted");
        c.textAlign = "right";
        c.fillText(axis(value), plot.left - 6, y(value));
    }
    c.textBaseline = "top";
    for (let i = 0; i <= 5; i++) {
        c.textAlign = i === 0 ? "left" : i === 5 ? "right" : "center";
        c.fillText(number(xMax * i / 5, 0), x(xMax * i / 5), plot.bottom + 16);
    }
    c.textAlign = "center";
    c.fillText(`instances — ${measure()} by window`, (plot.left + plot.right) / 2, plot.bottom + 34);

    if (shown.drift && shown.drift.position <= xMax) {
        const { position, width: span } = shown.drift;
        c.fillStyle = colour("--grid");
        c.globalAlpha = .5;                                           // where the two concepts are mixed (5 % to 95 %)
        const half = span * Math.log(19) / 4;
        c.fillRect(x(Math.max(0, position - half)), plot.top, x(Math.min(xMax, position + half)) - x(Math.max(0, position - half)), plot.bottom - plot.top);
        c.globalAlpha = 1;
        c.strokeStyle = colour("--muted");
        c.setLineDash([4, 4]);
        c.beginPath(); c.moveTo(x(position), plot.top); c.lineTo(x(position), plot.bottom); c.stroke();
        c.setLineDash([]);
        c.fillStyle = colour("--muted");
        c.textAlign = x(position) > (plot.left + plot.right) / 2 ? "right" : "left";
        c.fillText("concept drift", x(position) + (c.textAlign === "left" ? 5 : -5), plot.top + 2);
    }
    models.forEach((model) => {
        c.strokeStyle = c.fillStyle = colour(`--s${model.slot}`);
        c.lineWidth = 2;
        c.lineJoin = "round";
        c.beginPath();
        const defined = model.windows.map((value, i) => [i, value]).filter(([, value]) => Number.isFinite(value));
        defined.forEach(([i, value]) => c.lineTo(x((i + 1) * shown.window), y(Math.max(yMin, Math.min(yMax, value)))));
        c.stroke();
        if (defined.length < model.windows.length) {                  // windows without a value break the line: a dot for each one that has it
            for (const [i, value] of defined) { c.beginPath(); c.arc(x((i + 1) * shown.window), y(Math.max(yMin, Math.min(yMax, value))), 2, 0, 7); c.fill(); }
        }
        if (model.windows.length === 1) { c.beginPath(); c.arc(x(shown.window), y(model.windows[0]), 4, 0, 7); c.fill(); }
        for (const at of model.drifts) {                              // triangles under the axis line
            const [px, py] = [x(at), plot.bottom + 3];
            c.beginPath(); c.moveTo(px, py); c.lineTo(px - 4.5, py + 9); c.lineTo(px + 4.5, py + 9); c.closePath(); c.fill();
            c.strokeStyle = colour("--surface"); c.lineWidth = 1; c.stroke();     // a ring, for where they overlap
            c.strokeStyle = colour(`--s${model.slot}`);
        }
    });
    if (hover !== null) {
        c.strokeStyle = colour("--muted");
        c.lineWidth = 1;
        c.beginPath(); c.moveTo(x((hover + 1) * shown.window), plot.top); c.lineTo(x((hover + 1) * shown.window), plot.bottom); c.stroke();
        for (const model of models) {
            if (!Number.isFinite(model.windows[hover])) continue;
            c.fillStyle = colour(`--s${model.slot}`);
            c.strokeStyle = colour("--surface");
            c.lineWidth = 2;
            c.beginPath(); c.arc(x((hover + 1) * shown.window), y(Math.max(yMin, model.windows[hover])), 4, 0, 7); c.fill(); c.stroke();
        }
    }
}

/** The top of an axis of five steps that holds `value`: 5 times 1, 2, 2.5 or 5 times a power of ten. */
const nice = (value) => {
    const power = 10 ** Math.floor(Math.log10(value / 5));
    return 5 * power * [1, 2, 2.5, 5, 10].find((step) => 5 * power * step >= value);
};
const axis = (value) => (Math.abs(value) >= 100 || Number.isInteger(value) ? number(value, 0) : value.toPrecision(3));

canvas.addEventListener("pointermove", (event) => {
    if (!geometry) return;
    const { plot, xMax } = geometry, box = canvas.getBoundingClientRect();
    const index = Math.round((event.clientX - box.left - plot.left) / (plot.right - plot.left) * xMax / shown.window) - 1;
    const length = Math.max(0, ...models.map((model) => model.windows.length));
    hover = index >= 0 && index < length ? index : null;
    const tip = $("tip");
    tip.hidden = hover === null;
    if (hover !== null) {
        const lines = [Object.assign(document.createElement("div"), { textContent: `instances ${number(hover * shown.window + 1, 0)} to ${number((hover + 1) * shown.window, 0)}` })];
        for (const model of models) {
            const line = document.createElement("div"), swatch = Object.assign(document.createElement("span"), { className: "swatch" });
            swatch.style.background = `var(--s${model.slot})`;
            const drifts = model.drifts.filter((at) => at > hover * shown.window && at <= (hover + 1) * shown.window).length;
            line.append(swatch, `${model.name}: ${inWindow(model.windows[hover])}${drifts ? ` — drift detected` : ""}`);
            lines.push(line);
        }
        tip.replaceChildren(...lines);
        const left = geometry.x((hover + 1) * shown.window);
        tip.style.left = `${left > box.width / 2 ? left - tip.offsetWidth - 10 : left + 10}px`;
        tip.style.top = `${plot.top + 4}px`;
    }
    draw();
});
canvas.addEventListener("pointerleave", () => { hover = null; $("tip").hidden = true; draw(); });
new ResizeObserver(draw).observe(canvas);

// -- start -------------------------------------------------------------------------------------------------

try {
    await fx.init();
    $("source").append(...fx.catalog().generators.map((name) => new Option(name)), new Option("A CSV file of yours", "csv"));
    $("detector").append(new Option("none", ""), ...fx.catalog().driftDetectors.map((name) => new Option(name, name, false, name === "ADWIN")));
    $("transform").append(new Option("none", ""), ...fx.catalog().transforms.map((name) => new Option(name)));
    $("source").addEventListener("change", sourceChanged);
    $("task").addEventListener("change", taskChosen);
    $("transform").addEventListener("change", transformChosen);
    for (const id of ["drift", "target", "classes"]) $(id).addEventListener("change", refreshTask);
    $("add").addEventListener("click", () => addModel($("model-name").value));
    $("run").addEventListener("click", run);
    $("stop").addEventListener("click", () => models.forEach((model) => model.worker?.stop()));
    shown.limit = Number($("limit").value);
    theme();
    sourceChanged();
    $("run").disabled = false;
    say(`FugaxML ${fx.version()} loaded: it runs in this page, nothing is sent anywhere.`);
} catch (error) {
    say(`The library could not be loaded: ${error.message}`, true);
}
// For the tests of the page.
window.playgroundFields = fields;
window.playgroundRead = read;
window.playground = { run, models, fx, CHOICES, TASKS, streamSpec, done: () => running === 0 && !$("run").disabled };

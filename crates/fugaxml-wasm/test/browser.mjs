// Runs the playground of the documentation in a real browser, without a window:
//
//     ./build.sh ../../docs/playground/pkg && node test/browser.mjs [folder for the pictures]
//
// It serves docs/playground, opens it in Firefox (FIREFOX=path, default "firefox"),
// runs the default comparison, a regression, an anomaly detection and a clustering,
// and checks what the page reports against the same evaluations run here in
// Node.js. Exit code 0 if all is right.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../../docs/playground/", import.meta.url));
const fx = await import(join(root, "pkg/index.node.mjs"));
const { buildEvaluation } = await import(join(root, "pkg/spec.js"));
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".json": "application/json" };

// The page under test in a frame, as the documentation shows it; this drives it and posts what it sees.
const driver = `<!doctype html><meta charset="utf-8"><body data-md-color-scheme="THEME" style="margin:0">
<iframe id="app" src="app.html" style="width:1000px;height:1300px;border:0"></iframe><img src="/hold" alt="" hidden>
<script type="module">
const post = (path, body) => fetch(path, { method: "POST", body: typeof body === "string" ? body : JSON.stringify(body) });
window.onerror = (message) => post("/result", { failed: String(message) });
try {
    const frame = document.getElementById("app");
    const until = async (test) => { for (let i = 0; i < 1200 && !test(); i++) await new Promise((r) => setTimeout(r, 100)); if (!test()) throw new Error("timed out: " + test); };
    await until(() => frame.contentWindow.playground);
    const win = frame.contentWindow, doc = frame.contentDocument, play = win.playground;
    const state = () => ({
        theme: doc.documentElement.dataset.theme, status: doc.getElementById("status").textContent,
        models: play.models.map((m) => ({ name: m.name, error: m.error, windows: m.windows, drifts: m.drifts, metrics: m.report?.metrics, instances: m.report?.instances })),
        table: [...doc.querySelectorAll("#results tr")].map((tr) => [...tr.children].map((td) => td.textContent)),
        windowRows: doc.querySelectorAll("#windows tr").length, caption: doc.getElementById("chart-caption").textContent,
    });
    const out = { choices: {} };
    // Every choice the page offers for a parameter is one the library takes.
    const schema = play.fx.Stream.generator("SEA").schema;
    const owner = { base: "OzaBoost", stm_error: "SAMkNN" };
    const numbers = play.fx.Stream.generator("HyperPlaneRegression").schema;
    for (const [key, values] of Object.entries(play.CHOICES)) out.choices[key] = values.map((value) => {
        if (key === "aggregation" || key === "ensemble_regularizer") new play.fx.Regressor(key === "aggregation" ? "ORTO" : "ShrubsRegressor", numbers, { [key]: value });
        else new play.fx.Classifier(owner[key] ?? "HoeffdingTree", schema, { [key]: value });
        return value;
    });
    // Every model of every task has a form whose values, read back, build it.
    out.forms = 0;
    for (const [task, { list }] of Object.entries(play.TASKS)) {
        for (const name of play.fx.catalog()[list]) {
            const box = doc.createElement("div");
            win.playgroundFields(box, play.fx.defaults(name));
            const Kind = { classifiers: "Classifier", regressors: "Regressor", anomalyDetectors: "AnomalyDetector", clusterers: "Clusterer" }[list];
            new play.fx[Kind](name, task === "regression" ? numbers : schema, win.playgroundRead(box));
            out.forms += 1;
        }
    }
    await play.run();
    out.classification = state();
    await post("/picture/classification-THEME.png", doc.getElementById("chart").toDataURL("image/png"));
    // A wrong parameter is reported in the page, not thrown away.
    const first = doc.querySelector(".model [data-path='grace_period']");
    first.value = "-5";
    await play.run();
    out.wrong = state();
    first.value = "200";
    // Another source changes the task and the models offered.
    const source = doc.getElementById("source");
    source.value = "HyperPlaneRegression";
    source.dispatchEvent(new Event("change"));
    doc.getElementById("limit").value = 10000;
    doc.getElementById("drift").click();
    await play.run();
    out.regression = state();
    await post("/picture/regression-THEME.png", doc.getElementById("chart").toDataURL("image/png"));
    // Back to the first source: the same comparison gives the same numbers again.
    source.value = "SEA";
    source.dispatchEvent(new Event("change"));
    doc.getElementById("limit").value = 50000;
    doc.getElementById("drift").click();
    await play.run();
    out.again = state();
    // The other tasks: anomalies (a class made rare, features scaled) and clusters.
    const choose = (id, value) => { doc.getElementById(id).value = value; doc.getElementById(id).dispatchEvent(new Event("change")); };
    choose("task", "anomaly");
    out.anomalySource = source.value;
    out.anomalyShown = !doc.getElementById("anomaly-fields").hidden && doc.getElementById("detector-box").hidden
        && win.getComputedStyle(doc.getElementById("detector-box")).display === "none";
    choose("transform", "MinMaxScaler");
    doc.getElementById("limit").value = 20000;
    await play.run();
    out.anomaly = state();
    out.anomalySpec = play.streamSpec();
    await post("/picture/anomaly-THEME.png", doc.getElementById("chart").toDataURL("image/png"));
    choose("transform", "");
    choose("task", "clustering");
    await play.run();
    out.clustering = state();
    out.clusteringSpec = play.streamSpec();
    await post("/picture/clustering-THEME.png", doc.getElementById("chart").toDataURL("image/png"));
    await new Promise((r) => win.requestAnimationFrame(() => win.requestAnimationFrame(r)));
    await post("/result", out);
} catch (error) {
    await post("/result", { failed: String(error.stack ?? error) });
}
</script>`;

async function browse(theme, pictures) {
    let finish;
    const held = [];                 // the page's load event (and with it Firefox's picture of the page) waits for these
    const result = new Promise((resolve) => { finish = (value) => { resolve(value); held.forEach((response) => response.end()); }; });
    const server = createServer((request, response) => {
        const path = decodeURIComponent(new URL(request.url, "http://x").pathname);
        if (request.method === "POST") {
            const parts = [];
            request.on("data", (part) => parts.push(part));
            request.on("end", () => {
                const body = Buffer.concat(parts).toString();
                if (path === "/result") finish(JSON.parse(body));
                else if (pictures) writeFileSync(join(pictures, path.split("/").pop()), Buffer.from(body.split(",")[1], "base64"));
                response.end();
            });
        } else if (path === "/hold") {
            held.push(response);
        } else if (path === "/driver.html") {
            response.writeHead(200, { "content-type": "text/html" }).end(driver.replaceAll("THEME", theme));
        } else {
            try {
                const file = normalize(join(root, path));
                if (!file.startsWith(root)) throw new Error("outside");
                const content = readFileSync(file);
                response.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" }).end(content);
            } catch {
                response.writeHead(404).end();
            }
        }
    });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    const profile = mkdtempSync(join(tmpdir(), "fugaxml-playground-"));
    const picture = pictures ? ["--window-size=1000,1300", "--screenshot", join(pictures, `page-${theme}.png`)] : [];
    const browser = spawn(process.env.FIREFOX ?? "firefox", ["--headless", "--no-remote", "--profile", profile, ...picture, `http://127.0.0.1:${server.address().port}/driver.html`],
        { stdio: "ignore" });
    const timeout = setTimeout(() => finish({ failed: "no answer from the browser in 3 minutes" }), 180_000);
    const out = await result;
    clearTimeout(timeout);
    const exited = new Promise((resolve) => browser.once("exit", resolve));
    if (pictures && !out.failed) await Promise.race([exited, new Promise((resolve) => setTimeout(resolve, 30_000))]);        // it leaves after taking the picture
    browser.kill();
    await exited;
    server.close();
    rmSync(profile, { recursive: true, force: true });
    return out;
}

const pictures = process.argv[2];
for (const theme of ["default", "slate"]) {
    const out = await browse(theme, pictures);
    assert.equal(out.failed, undefined, out.failed);
    assert.deepEqual(Object.keys(out.choices), ["split_criterion", "leaf_prediction", "missing_split", "base", "stm_error", "aggregation", "ensemble_regularizer"]);
    const catalog = fx.catalog();
    assert.equal(out.forms, catalog.classifiers.length + catalog.regressors.length + catalog.anomalyDetectors.length + catalog.clusterers.length);

    // The default comparison: three classifiers over SEA with a drift at 25,000.
    const c = out.classification;
    assert.equal(c.theme, theme === "slate" ? "dark" : "light");
    assert.equal(c.status, "Finished.");
    assert.deepEqual(c.models.map((m) => m.name), ["HoeffdingTree", "HoeffdingAdaptiveTree", "NaiveBayes"]);
    const stream = { drift: { before: { generator: "SEA", params: fx.defaults("SEA") }, after: { generator: "SEA", params: { ...fx.defaults("SEA"), function: 3 } }, position: 25000, width: 1000 } };
    for (const model of c.models) {
        const here = buildEvaluation(fx, { stream, learner: { name: model.name, params: fx.defaults(model.name) }, windowSize: 1000, detector: { name: "ADWIN" } });
        here.run(50_000);
        assert.equal(model.instances, 50_000);
        assert.deepEqual(model.metrics, here.metrics(), `${model.name}: the page and Node.js differ`);
        assert.deepEqual(model.windows, Array.from(here.windows()));
        assert.deepEqual(model.drifts, Array.from(here.drifts()));
    }
    assert.equal(c.table.length, 4);
    assert.match(c.table[1].join("|"), /^HoeffdingTree\|50,000\|\d\d\.\d\d\|/);
    assert.equal(c.windowRows, 51);
    assert.match(c.caption, /concept drift at 25,000/);

    assert.equal(out.wrong.status, "Finished with errors.");
    assert.match(out.wrong.models[0].error, /grace_period/);
    assert.equal(out.wrong.models[1].error, null);

    assert.deepEqual(out.again.models, c.models);
    const r = out.regression;
    assert.equal(r.status, "Finished.");
    assert.deepEqual(r.models.map((m) => m.name), ["FIMTDD", "SGDRegressor", "TargetMean"]);
    assert.ok(r.models.every((m) => m.instances === 10_000 && m.windows.length === 10 && m.metrics.rmse > 0));
    assert.deepEqual(r.table[0], ["Model", "Instances", "MAE", "RMSE", "R²", "Model size", "Instances / s"]);
    // Anomalies: choosing the task moved the source to one with groups of points; the page ran what its description says.
    const a = out.anomaly;
    assert.equal(out.anomalySource, "RandomRBF");
    assert.ok(out.anomalyShown, "the fields of the anomaly are shown and the drift detector hidden");
    assert.equal(a.status, "Finished.");
    assert.deepEqual(a.models.map((m) => m.name), ["HalfSpaceTrees", "OnlineIsolationForest", "Loda"]);
    assert.deepEqual(Object.keys(out.anomalySpec), ["transform"]);
    assert.deepEqual([out.anomalySpec.transform.name, out.anomalySpec.transform.stream.rare.classIndex, out.anomalySpec.transform.stream.rare.keep], ["MinMaxScaler", 1, 0.05]);
    assert.deepEqual(a.table[0], ["Model", "Instances", "AUC", "Anomalies", "Model size", "Instances / s"]);
    assert.doesNotMatch(a.caption, /concept drift at/);
    const nulls = (values) => values.map((value) => (Number.isNaN(value) ? null : value));
    for (const [state, spec, task] of [[a, out.anomalySpec, { task: "anomaly", anomalyClass: 1 }], [out.clustering, out.clusteringSpec, { task: "clustering" }]]) {
        for (const model of state.models) {
            const here = buildEvaluation(fx, { stream: spec, ...task, learner: { name: model.name, params: fx.defaults(model.name) }, windowSize: 1000 });
            here.run(20_000);
            assert.equal(model.instances, 20_000);
            assert.deepEqual(model.metrics, here.metrics(), `${model.name}: the page and Node.js differ`);
            assert.deepEqual(model.windows, nulls(Array.from(here.windows())));
        }
    }
    assert.ok(a.models.every((m) => m.metrics.anomalies > 1000 && m.metrics.anomalies < 2000 && m.metrics.auc > 0 && m.metrics.auc < 1), JSON.stringify(a.models.map((m) => m.metrics)));
    const k = out.clustering;
    assert.equal(k.status, "Finished.");
    assert.deepEqual(k.models.map((m) => m.name), ["Clustream", "ClusTree", "Denstream_with_dbscan"]);
    assert.deepEqual(k.table[0], ["Model", "Instances", "Micro-clusters", "Clusters", "SSQ", "Purity (%)", "Model size", "Instances / s"]);
    assert.ok(k.models.every((m) => m.metrics.microClusters > 0 && m.metrics.purity > 50), JSON.stringify(k.models.map((m) => m.metrics)));
    assert.ok(out.clusteringSpec.drift, "without a transform or a rare class the description is the source's");
    console.log(`${theme}: the playground runs in the browser and gives what Node.js gives`,
        c.models.map((m) => `${m.name} ${m.metrics.accuracy.toFixed(2)} %`).join(", "), "|", a.models.map((m) => `${m.name} AUC ${m.metrics.auc.toFixed(4)}`).join(", "), "|",
        k.models.map((m) => `${m.name} SSQ ${m.metrics.ssq.toFixed(4)}`).join(", "));
}

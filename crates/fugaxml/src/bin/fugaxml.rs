//! Command-line driver for reproducible experiments.
//!
//! ```text
//! fugaxml gen <sea|rbf|mixed> --out FILE.arff [--n N] [--seed S] ...
//! fugaxml run --data FILE.(arff|csv) --model <nb|ht|ozabag|arf> [options]
//! ```
//! `run` prints one JSON object per repetition (and writes them to `--json`).

use std::collections::BTreeMap;
use std::process::exit;
use std::sync::Arc;
use std::time::Instant;

use fugaxml::data::{self, Dataset};
use fugaxml::eval::{per_sample_latencies, percentile};
use fugaxml::{
    AdaptiveRandomForest, ArfConfig, Classifier, HoeffdingTree, HoeffdingTreeConfig, LeafPrediction, MaxFeatures,
    MissingSplit, NaiveBayes, OzaBag, PrequentialEvaluator, SplitCriterion,
};

const USAGE: &str = "\
fugaxml gen <sea|rbf|mixed> --out FILE.arff
    [--n 100000] [--seed 1]
    sea:   [--concept-len 25000] [--noise 0.1]
    rbf:   [--features 20] [--classes 5] [--centroids 50] [--concept-len 0]
    mixed: [--missing 0.05]

fugaxml run --data FILE.(arff|csv) --model <nb|ht|ozabag|arf>
    [--mode prequential|train|predict|latency]   what to time (default prequential)
    [--repeat 1]            repetitions (fresh model each time)
    [--window 1000]         tumbling window for windowed metrics (0 = off)
    [--max-instances N]     use only the first N rows
    [--seed 1]
    tree:     [--grace 200] [--confidence 1e-7] [--tie 0.05] [--leaf mc|nb|nba]
              [--criterion infogain|gini] [--binary-splits] [--bins 10] [--max-bytes N]
              [--nb-abstain]      NB leaves cast no vote on all-zero likelihood
              [--missing-split weighted|most_common|stop]   routing of missing split values
    ensemble: [--trees 10|100] [--lambda 1|6] [--jobs 1] (0 = all cores)
    arf:      [--max-features 0.6|sqrt|all|<int>] [--drift-delta 1e-3] [--warning-delta 1e-2]
              [--no-drift] [--no-background] [--no-weighted-vote]
    [--json FILE]           also append the JSON lines to FILE
";

fn die(msg: &str) -> ! {
    eprintln!("error: {msg}\n\n{USAGE}");
    exit(2)
}

struct Args {
    positional: Vec<String>,
    opts: BTreeMap<String, String>,
}

impl Args {
    fn parse() -> Self {
        const FLAGS: [&str; 5] = ["binary-splits", "no-drift", "no-background", "no-weighted-vote", "nb-abstain"];
        let mut positional = Vec::new();
        let mut opts = BTreeMap::new();
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            if let Some(name) = a.strip_prefix("--") {
                if FLAGS.contains(&name) {
                    opts.insert(name.to_string(), "true".to_string());
                } else {
                    let v = it.next().unwrap_or_else(|| die(&format!("--{name} needs a value")));
                    opts.insert(name.to_string(), v);
                }
            } else {
                positional.push(a);
            }
        }
        Self { positional, opts }
    }

    fn get<T: std::str::FromStr>(&self, name: &str, default: T) -> T {
        match self.opts.get(name) {
            None => default,
            Some(v) => v.parse().unwrap_or_else(|_| die(&format!("bad value for --{name}: {v}"))),
        }
    }

    fn str(&self, name: &str) -> Option<&str> {
        self.opts.get(name).map(|s| s.as_str())
    }

    fn flag(&self, name: &str) -> bool {
        self.opts.contains_key(name)
    }
}

/// `(VmRSS, VmHWM)` of this process in bytes (Linux only; zeros elsewhere).
fn rss_bytes() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status
            .lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(0, |kb| kb * 1024)
    };
    (field("VmRSS:"), field("VmHWM:"))
}

fn tree_config(a: &Args, defaults: HoeffdingTreeConfig) -> HoeffdingTreeConfig {
    HoeffdingTreeConfig {
        grace_period: a.get("grace", defaults.grace_period),
        split_confidence: a.get("confidence", defaults.split_confidence),
        tie_threshold: a.get("tie", defaults.tie_threshold),
        leaf_prediction: match a.str("leaf") {
            None => defaults.leaf_prediction,
            Some("mc") => LeafPrediction::MajorityClass,
            Some("nb") => LeafPrediction::NaiveBayes,
            Some("nba") => LeafPrediction::NaiveBayesAdaptive,
            Some(o) => die(&format!("unknown --leaf {o}")),
        },
        split_criterion: match a.str("criterion") {
            None | Some("infogain") => SplitCriterion::InfoGain,
            Some("gini") => SplitCriterion::Gini,
            Some(o) => die(&format!("unknown --criterion {o}")),
        },
        binary_splits: a.flag("binary-splits"),
        numeric_bins: a.get("bins", defaults.numeric_bins),
        nb_zero_fallback: defaults.nb_zero_fallback && !a.flag("nb-abstain"),
        missing_split: match a.str("missing-split") {
            None => defaults.missing_split,
            Some("weighted") => MissingSplit::Weighted,
            Some("most_common") => MissingSplit::MostCommon,
            Some("stop") => MissingSplit::Stop,
            Some(o) => die(&format!("unknown --missing-split {o}")),
        },
        max_bytes: match a.str("max-bytes") {
            None => defaults.max_bytes,
            Some(_) => Some(a.get("max-bytes", 0usize)),
        },
        ..defaults
    }
}

fn build_model(a: &Args, d: &Dataset) -> Box<dyn Classifier> {
    let schema = Arc::new(d.schema.clone());
    let seed: u64 = a.get("seed", 1);
    let model = a.str("model").unwrap_or_else(|| die("--model is required"));
    let r: fugaxml::Result<Box<dyn Classifier>> = match model {
        "nb" => Ok(Box::new(NaiveBayes::new(schema))),
        "ht" => HoeffdingTree::new(schema, tree_config(a, HoeffdingTreeConfig::default()))
            .map(|m| Box::new(m) as Box<dyn Classifier>),
        "ozabag" => HoeffdingTree::new(schema.clone(), tree_config(a, HoeffdingTreeConfig::default())).and_then(|t| {
            OzaBag::with_jobs(schema, t, a.get("trees", 10), a.get("lambda", 1.0), seed, a.get("jobs", 1))
                .map(|m| Box::new(m) as Box<dyn Classifier>)
        }),
        "arf" => {
            let def = ArfConfig::default();
            let cfg = ArfConfig {
                n_trees: a.get("trees", def.n_trees),
                lambda: a.get("lambda", def.lambda),
                max_features: match a.str("max-features") {
                    None => def.max_features,
                    Some("sqrt") => MaxFeatures::Sqrt,
                    Some("all") => MaxFeatures::All,
                    Some(v) if v.contains('.') => MaxFeatures::Fraction(a.get("max-features", 0.6)),
                    Some(_) => MaxFeatures::Fixed(a.get("max-features", 1usize)),
                },
                drift_delta: a.get("drift-delta", def.drift_delta),
                warning_delta: a.get("warning-delta", def.warning_delta),
                weighted_vote: !a.flag("no-weighted-vote"),
                drift_detection: !a.flag("no-drift"),
                background_learner: !a.flag("no-background"),
                tree: tree_config(a, def.tree.clone()),
                n_jobs: a.get("jobs", 1),
                seed,
                subspace_per_tree: false,
            };
            AdaptiveRandomForest::new(schema, cfg).map(|m| Box::new(m) as Box<dyn Classifier>)
        }
        o => die(&format!("unknown --model {o}")),
    };
    r.unwrap_or_else(|e| die(&e.to_string()))
}

fn json_f(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".into()
    }
}

fn cmd_gen(a: &Args) {
    let kind = a.positional.get(1).map(|s| s.as_str()).unwrap_or_else(|| die("gen needs a generator name"));
    let out = a.str("out").unwrap_or_else(|| die("--out is required"));
    let n: usize = a.get("n", 100_000);
    let seed: u64 = a.get("seed", 1);
    let d = match kind {
        "sea" => data::sea(n, a.get("concept-len", 25_000), a.get("noise", 0.1), seed),
        "rbf" => data::rbf(n, a.get("features", 20), a.get("classes", 5), a.get("centroids", 50), a.get("concept-len", 0), seed),
        "mixed" => data::mixed(n, a.get("missing", 0.05), seed),
        o => die(&format!("unknown generator {o}")),
    };
    d.write_arff(out, kind).unwrap_or_else(|e| die(&e.to_string()));
    eprintln!("wrote {out}: {} rows, {} features, {} classes", d.n_rows(), d.schema.n_features(), d.schema.n_classes());
}

fn cmd_run(a: &Args) {
    let path = a.str("data").unwrap_or_else(|| die("--data is required"));
    let mode = a.str("mode").unwrap_or("prequential").to_string();
    let t0 = Instant::now();
    let mut d = if path.ends_with(".csv") { data::read_csv(path) } else { data::read_arff(path) }
        .unwrap_or_else(|e| die(&e.to_string()));
    let load_s = t0.elapsed().as_secs_f64();
    let max: usize = a.get("max-instances", usize::MAX);
    if max < d.n_rows() {
        d.y.truncate(max);
        d.x.truncate(max * d.schema.n_features());
    }
    let (n, nf, k) = (d.n_rows(), d.schema.n_features(), d.schema.n_classes());
    let window: u64 = a.get("window", 1000);
    let mut lines = Vec::new();
    for rep in 0..a.get("repeat", 1usize) {
        let (rss_before, _) = rss_bytes();
        let t_build = Instant::now();
        let mut model = build_model(a, &d);
        let build_s = t_build.elapsed().as_secs_f64();
        let mut extra = String::new();
        let (seconds, accuracy);
        match mode.as_str() {
            "prequential" => {
                let mut e = PrequentialEvaluator::new(k, window);
                e.process(model.as_mut(), &d.x, &d.y, None).unwrap_or_else(|err| die(&err.to_string()));
                seconds = e.elapsed().as_secs_f64();
                accuracy = e.cumulative().accuracy();
                let w: Vec<String> = e.windows().iter().map(|w| json_f(w.accuracy)).collect();
                let cm: Vec<String> = e.cumulative().confusion_matrix().iter().map(|c| c.to_string()).collect();
                extra = format!(
                    ",\"macro_f1\":{},\"log_loss\":{},\"window_size\":{window},\"window_accuracy\":[{}],\"confusion_matrix\":[{}]",
                    json_f(e.cumulative().macro_f1()),
                    json_f(e.cumulative().log_loss()),
                    w.join(","),
                    cm.join(",")
                );
            }
            "train" => {
                d.schema.validate_block(&d.x, &d.y, None).unwrap_or_else(|err| die(&err.to_string()));
                let t = Instant::now();
                for (x, &y) in d.x.chunks_exact(nf).zip(&d.y) {
                    model.learn(x, y as usize, 1.0);
                }
                seconds = t.elapsed().as_secs_f64();
                accuracy = f64::NAN;
            }
            "predict" => {
                // Train on everything (untimed), then time prediction of every row.
                d.schema.validate_block(&d.x, &d.y, None).unwrap_or_else(|err| die(&err.to_string()));
                for (x, &y) in d.x.chunks_exact(nf).zip(&d.y) {
                    model.learn(x, y as usize, 1.0);
                }
                let t = Instant::now();
                let mut correct = 0usize;
                for (x, &y) in d.x.chunks_exact(nf).zip(&d.y) {
                    correct += (model.predict(x) == y as usize) as usize;
                }
                seconds = t.elapsed().as_secs_f64();
                accuracy = correct as f64 / n as f64;
            }
            "latency" => {
                d.schema.validate_block(&d.x, &d.y, None).unwrap_or_else(|err| die(&err.to_string()));
                let t = Instant::now();
                let (mut lat, correct) = per_sample_latencies(model.as_mut(), &d.x, &d.y);
                seconds = t.elapsed().as_secs_f64();
                accuracy = correct as f64 / n as f64;
                lat.sort_unstable();
                extra = format!(
                    ",\"latency_ns\":{{\"p50\":{},\"p95\":{},\"p99\":{},\"max\":{},\"mean\":{}}}",
                    percentile(&lat, 50.0),
                    percentile(&lat, 95.0),
                    percentile(&lat, 99.0),
                    lat.last().copied().unwrap_or(0),
                    json_f(lat.iter().sum::<u64>() as f64 / n.max(1) as f64)
                );
            }
            o => die(&format!("unknown --mode {o}")),
        }
        let (rss, hwm) = rss_bytes();
        let line = format!(
            "{{\"library\":\"fugaxml\",\"version\":\"{}\",\"model\":\"{}\",\"mode\":\"{mode}\",\"rep\":{rep},\"data\":\"{path}\",\"instances\":{n},\"features\":{nf},\"classes\":{k},\"jobs\":{},\"load_seconds\":{},\"build_seconds\":{},\"seconds\":{},\"instances_per_second\":{},\"accuracy\":{},\"model_bytes\":{},\"rss_bytes\":{rss},\"rss_delta_bytes\":{},\"rss_peak_bytes\":{hwm}{extra}}}",
            env!("CARGO_PKG_VERSION"),
            a.str("model").unwrap_or(""),
            a.get("jobs", 1usize),
            json_f(load_s),
            json_f(build_s),
            json_f(seconds),
            json_f(n as f64 / seconds),
            json_f(accuracy),
            model.model_bytes(),
            rss as i64 - rss_before as i64,
        );
        println!("{line}");
        lines.push(line);
    }
    if let Some(out) = a.str("json") {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap_or_else(|e| die(&e.to_string()));
        for l in &lines {
            writeln!(f, "{l}").unwrap_or_else(|e| die(&e.to_string()));
        }
    }
}

fn main() {
    let a = Args::parse();
    match a.positional.first().map(|s| s.as_str()) {
        Some("gen") => cmd_gen(&a),
        Some("run") => cmd_run(&a),
        Some("help") | None => println!("{USAGE}"),
        Some(o) => die(&format!("unknown command {o}")),
    }
}

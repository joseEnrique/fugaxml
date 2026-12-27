//! FugaxML for JavaScript and TypeScript.
//!
//! A subset of the Rust core behind a small API: schemas, classifiers,
//! regressors, anomaly detectors, drift detectors, synthetic streams (with
//! concept drift), streams over your own rows, and prequential evaluation
//! that runs in slices so that a page can draw while it works.
//!
//! Learners and generators are built by name with an object of parameters;
//! `defaults(name)` returns the parameters of a name with their default
//! values, and `catalog()` the names. Parameters have the names of the Rust
//! core (`grace_period`, `n_trees`).
//!
//! Nothing here uses threads, files or a clock: it runs in a browser, in a
//! Web Worker and in Node.js.
use std::sync::Arc;

use fugaxml::generators::{self, Generator};
use fugaxml::schema::FeatureKind;
use fugaxml::tree::HoeffdingTreeConfig;
use fugaxml::{drift::DriftDetector as CoreDetector, AnomalyDetector as CoreAnomaly, Classifier as CoreClassifier, Schema as CoreSchema};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use wasm_bindgen::prelude::*;

type Res<T> = Result<T, JsError>;

fn err(message: impl std::fmt::Display) -> JsError {
    JsError::new(&message.to_string())
}

// -- parameters --------------------------------------------------------------------------------------------

/// `defaults` with the fields of `given` over them. A name that `defaults`
/// does not have is an error that lists the names it has.
fn overlay(defaults: &mut Value, given: &Value, path: &str) -> Result<(), String> {
    match (defaults, given) {
        (Value::Object(base), Value::Object(new)) => {
            for (name, value) in new {
                let known = base.keys().cloned().collect::<Vec<_>>().join(", ");
                let slot = base.get_mut(name).ok_or_else(|| format!("unknown parameter {path}{name}; it has: {known}"))?;
                if slot.is_object() && value.is_object() {
                    overlay(slot, value, &format!("{path}{name}."))?;
                } else {
                    *slot = value.clone();
                }
            }
            Ok(())
        }
        _ => Err("parameters must be an object".into()),
    }
}

fn given(params: &JsValue) -> Res<Value> {
    if params.is_undefined() || params.is_null() {
        return Ok(Value::Object(Map::new()));
    }
    // Through JSON text, so that 200 is an integer where one is expected.
    let text = js_sys::JSON::stringify(params).map_err(|_| err("parameters must be a plain object"))?;
    serde_json::from_str(&String::from(text)).map_err(err)
}

fn configure<T: Serialize + DeserializeOwned>(defaults: T, params: &Value) -> Res<T> {
    let mut merged = serde_json::to_value(defaults).map_err(err)?;
    overlay(&mut merged, params, "").map_err(err)?;
    serde_json::from_value(merged).map_err(err)
}

fn to_js(value: &Value) -> Res<JsValue> {
    js_sys::JSON::parse(&value.to_string()).map_err(|_| err("cannot convert to a JavaScript value"))
}

macro_rules! params {
    ($name:ident { $($field:ident : $kind:ty = $default:expr),* $(,)? }) => {
        #[derive(Serialize, Deserialize)]
        struct $name { $($field: $kind),* }
        impl Default for $name {
            fn default() -> Self { Self { $($field: $default),* } }
        }
    };
}

params!(SmoothingParams { smoothing: f64 = 1.0 });
params!(KnnParams { k: usize = 3, window_size: usize = 1000 });
params!(BaggingParams { n_members: usize = 100, lambda: f64 = 1.0, seed: u64 = 1, tree: HoeffdingTreeConfig = HoeffdingTreeConfig::default() });
params!(EfdtParams { min_samples_reevaluate: u64 = 200, tree: HoeffdingTreeConfig = single_tree(0) });
params!(KnnRegressorParams { k: usize = 3, window_size: usize = 1000, median: bool = false });
params!(HalfSpaceTreesParams { window_size: u32 = 250, n_trees: usize = 25, max_depth: u32 = 15, anomaly_threshold: f64 = 0.5, size_limit: f64 = 0.1, seed: u64 = 1 });
params!(OnlineIsolationForestParams { n_trees: usize = 32, max_leaf_samples: u32 = 32, adaptive: bool = true, subsample: f64 = 1.0, window_size: usize = 2048,
                                      branching_factor: u32 = 2, seed: u64 = 1 });
params!(RrcfParams { tree_size: usize = 1000, n_trees: usize = 100, seed: u64 = 42 });
params!(AdwinParams { delta: f64 = 0.002 });
params!(DdmParams { min_instances: u32 = 30, warning_level: f64 = 2.0, drift_level: f64 = 3.0 });
params!(NoParams {});
params!(PageHinkleyParams { min_instances: u32 = 30, delta: f64 = 0.005, lambda: f64 = 50.0, alpha: f64 = 0.9999 });
params!(CusumParams { min_instances: u32 = 30, delta: f64 = 0.005, lambda: f64 = 50.0 });
params!(HddmAParams { drift_confidence: f64 = 0.001, warning_confidence: f64 = 0.005, two_sided: bool = true });
params!(HddmWParams { drift_confidence: f64 = 0.001, warning_confidence: f64 = 0.005, lambda: f64 = 0.05, two_sided: bool = true });
params!(SeaParams { seed: u64 = 1, function: u32 = 1, balance: bool = false, noise_percentage: f64 = 10.0 });
params!(AgrawalParams { seed: u64 = 1, function: u32 = 1, perturbation: f64 = 0.05, balance: bool = false });
params!(HyperplaneParams { seed: u64 = 1, n_attributes: usize = 10, n_drifting: usize = 2, magnitude: f64 = 0.0, noise_percentage: f64 = 5.0,
                           sigma_percentage: f64 = 10.0 });
params!(LedParams { seed: u64 = 1, noise_percentage: f64 = 10.0, reduce_data: bool = false, n_drifting: Option<usize> = None });
params!(WaveformParams { seed: u64 = 1, noise: bool = false, n_drifting: Option<usize> = None });
params!(RbfParams { model_seed: u64 = 1, seed: u64 = 1, n_classes: usize = 2, n_attributes: usize = 10, n_centroids: usize = 50, n_drifting: usize = 0,
                    speed: f64 = 0.0 });
params!(RandomTreeParams { seed: u64 = 1, tree_seed: u64 = 1, n_classes: usize = 2, n_nominal: usize = 5, n_numeric: usize = 5, n_values: usize = 5,
                           max_depth: usize = 5, first_leaf_level: usize = 3, leaf_fraction: f64 = 0.15 });
params!(FunctionParams { seed: u64 = 1, function: u32 = 1, balance: bool = false });
params!(SineParams { seed: u64 = 1, function: u32 = 1, suppress_irrelevant: bool = false, balance: bool = false });

const CLASSIFIERS: &[&str] = &["NaiveBayes", "HoeffdingTree", "HoeffdingAdaptiveTree", "EFDT", "KNN", "SGDClassifier", "PassiveAggressiveClassifier",
                               "OnlineBagging", "AdaptiveRandomForestClassifier", "StreamingRandomPatches", "MajorityClass", "NoChange"];
const REGRESSORS: &[&str] = &["TargetMean", "KNNRegressor", "SGDRegressor", "PassiveAggressiveRegressor", "FIMTDD", "AdaptiveRandomForestRegressor"];
const ANOMALY: &[&str] = &["HalfSpaceTrees", "OnlineIsolationForest", "RobustRandomCutForest"];
const DETECTORS: &[&str] = &["ADWIN", "DDM", "EDDM", "PageHinkley", "CUSUM", "HDDMAverage", "HDDMWeighted"];
const GENERATORS: &[&str] = &["SEA", "Agrawal", "HyperPlaneClassification", "HyperPlaneRegression", "LED", "Waveform", "RandomRBF", "RandomTree", "STAGGER",
                              "Sine", "Mixed"];

/// The parameters of a tree on its own, as the Python API's `HoeffdingTree` has them. Every default
/// here is the Python API's, so that the same stream gives the same results in both.
fn single_tree(seed: u64) -> HoeffdingTreeConfig {
    HoeffdingTreeConfig { split_confidence: 1e-3, max_bytes: Some(33_554_433), stop_mem_management: true, no_pre_prune: true, seed, ..Default::default() }
}

fn forest_defaults(patches: bool) -> fugaxml::ArfConfig {
    if patches {
        fugaxml::ArfConfig { seed: 0, ..fugaxml::ArfConfig::streaming_random_patches() }
    } else {
        fugaxml::ArfConfig::default()
    }
}

/// The default parameters of `name`, or what was built from them and `params`.
enum Built {
    Defaults(Value),
    Classifier(Box<dyn CoreClassifier>),
    Regressor(Box<dyn fugaxml::regression::Regressor>),
    Anomaly(Box<dyn CoreAnomaly>),
    Detector(Box<dyn CoreDetector>),
    Generator(Box<dyn Generator>),
}

/// Builds `name` (with `schema` where it needs one), or returns its defaults when `params` is None.
fn build(name: &str, schema: Option<&Arc<CoreSchema>>, params: Option<&Value>) -> Res<Built> {
    // `$defaults` is the parameter object; `$make` turns the merged one into the thing.
    macro_rules! with {
        ($defaults:expr, $variant:ident, |$p:ident| $make:expr) => {{
            let defaults = $defaults;
            match params {
                None => Ok(Built::Defaults(serde_json::to_value(defaults).map_err(err)?)),
                Some(given) => {
                    let $p = configure(defaults, given)?;
                    Ok(Built::$variant(Box::new($make.map_err(err)?)))
                }
            }
        }};
    }
    let schema = || schema.cloned().ok_or_else(|| err(format!("{name} needs a schema")));
    match name {
        "NaiveBayes" => with!(SmoothingParams::default(), Classifier, |p| fugaxml::NaiveBayes::with_smoothing(schema()?, p.smoothing)),
        "HoeffdingTree" => with!(single_tree(0), Classifier, |p| fugaxml::tree::HoeffdingTree::new(schema()?, p)),
        "HoeffdingAdaptiveTree" => with!(single_tree(1), Classifier, |p| fugaxml::HoeffdingAdaptiveTree::new(schema()?, p)),
        "EFDT" => with!(EfdtParams::default(), Classifier, |p| fugaxml::Efdt::new(schema()?, p.tree, p.min_samples_reevaluate)),
        "KNN" => with!(KnnParams::default(), Classifier, |p| fugaxml::Knn::new(schema()?, p.k, p.window_size)),
        "SGDClassifier" => with!(fugaxml::LinearConfig::sgd(), Classifier, |p| fugaxml::LinearClassifier::new(schema()?, p)),
        "PassiveAggressiveClassifier" => {
            with!(fugaxml::LinearConfig::passive_aggressive(), Classifier, |p| fugaxml::LinearClassifier::new(schema()?, p))
        }
        "OnlineBagging" => with!(BaggingParams::default(), Classifier, |p| {
            let schema = schema()?;
            fugaxml::tree::HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig { seed: p.seed, ..p.tree }).and_then(|base| fugaxml::OzaBag::new(schema, base, p.n_members, p.lambda, p.seed))
        }),
        "AdaptiveRandomForestClassifier" | "StreamingRandomPatches" => {
            with!(forest_defaults(name == "StreamingRandomPatches"), Classifier, |p| {
                if p.n_jobs != 1 {
                    return Err(err("n_jobs must be 1: there are no threads in WebAssembly"));
                }
                fugaxml::AdaptiveRandomForest::new(schema()?, p)
            })
        }
        "MajorityClass" => with!(NoParams::default(), Classifier, |_p| Ok::<_, fugaxml::Error>(fugaxml::MajorityClass::new(schema()?))),
        "NoChange" => with!(NoParams::default(), Classifier, |_p| Ok::<_, fugaxml::Error>(fugaxml::NoChange::new(schema()?))),

        "TargetMean" => with!(NoParams::default(), Regressor, |_p| Ok::<_, fugaxml::Error>(fugaxml::regression::TargetMean::new(schema()?))),
        "KNNRegressor" => with!(KnnRegressorParams::default(), Regressor, |p| fugaxml::regression::KnnRegressor::new(schema()?, p.k, p.window_size, p.median)),
        "SGDRegressor" => with!(fugaxml::regression::LinearRegressorConfig::sgd(), Regressor, |p| fugaxml::regression::LinearRegressor::new(schema()?, p)),
        "PassiveAggressiveRegressor" => {
            with!(fugaxml::regression::LinearRegressorConfig::passive_aggressive(), Regressor, |p| fugaxml::regression::LinearRegressor::new(schema()?, p))
        }
        "FIMTDD" => with!(fugaxml::FimtddConfig::default(), Regressor, |p| fugaxml::Fimtdd::new(schema()?, p)),
        "AdaptiveRandomForestRegressor" => with!(fugaxml::ArfRegConfig::default(), Regressor, |p| fugaxml::AdaptiveRandomForestRegressor::new(schema()?, p)),

        "HalfSpaceTrees" => with!(HalfSpaceTreesParams::default(), Anomaly, |p| {
            fugaxml::HalfSpaceTrees::new(schema()?, p.window_size, p.n_trees, p.max_depth, p.anomaly_threshold, p.size_limit, p.seed)
        }),
        "OnlineIsolationForest" => with!(OnlineIsolationForestParams::default(), Anomaly, |p| {
            fugaxml::OnlineIsolationForest::new(schema()?, p.n_trees, p.max_leaf_samples, p.adaptive, p.subsample, p.window_size, p.branching_factor, p.seed)
        }),
        "RobustRandomCutForest" => with!(RrcfParams::default(), Anomaly, |p| fugaxml::RobustRandomCutForest::new(schema()?, p.tree_size, p.n_trees, p.seed)),

        "ADWIN" => with!(AdwinParams::default(), Detector, |p| fugaxml::AdwinChangeDetector::new(p.delta)),
        "DDM" => with!(DdmParams::default(), Detector, |p| fugaxml::Ddm::new(p.min_instances, p.warning_level, p.drift_level)),
        "EDDM" => with!(NoParams::default(), Detector, |_p| Ok::<_, fugaxml::Error>(fugaxml::Eddm::new())),
        "PageHinkley" => with!(PageHinkleyParams::default(), Detector, |p| fugaxml::PageHinkley::new(p.min_instances, p.delta, p.lambda, p.alpha)),
        "CUSUM" => with!(CusumParams::default(), Detector, |p| fugaxml::Cusum::new(p.min_instances, p.delta, p.lambda)),
        "HDDMAverage" => with!(HddmAParams::default(), Detector, |p| fugaxml::HddmA::new(p.drift_confidence, p.warning_confidence, p.two_sided)),
        "HDDMWeighted" => with!(HddmWParams::default(), Detector, |p| fugaxml::HddmW::new(p.drift_confidence, p.warning_confidence, p.lambda, p.two_sided)),

        "SEA" => with!(SeaParams::default(), Generator, |p| generators::Sea::new(p.seed, p.function, p.balance, p.noise_percentage)),
        "Agrawal" => with!(AgrawalParams::default(), Generator, |p| generators::Agrawal::new(p.seed, p.function, p.perturbation, p.balance)),
        "HyperPlaneClassification" | "HyperPlaneRegression" => with!(HyperplaneParams::default(), Generator, |p| {
            generators::Hyperplane::new(p.seed, name == "HyperPlaneRegression", p.n_attributes, p.n_drifting, p.magnitude, p.noise_percentage, p.sigma_percentage)
        }),
        "LED" => with!(LedParams::default(), Generator, |p| generators::Led::new(p.seed, p.noise_percentage, p.reduce_data, p.n_drifting)),
        "Waveform" => with!(WaveformParams::default(), Generator, |p| generators::Waveform::new(p.seed, p.noise, p.n_drifting)),
        "RandomRBF" => with!(RbfParams::default(), Generator, |p| {
            let drift = (p.n_drifting > 0).then_some((p.n_drifting, p.speed));
            generators::RandomRbf::new(p.model_seed, p.seed, p.n_classes, p.n_attributes, p.n_centroids, drift)
        }),
        "RandomTree" => with!(RandomTreeParams::default(), Generator, |p| {
            generators::RandomTree::new(p.seed, p.tree_seed, p.n_classes, p.n_nominal, p.n_numeric, p.n_values, p.max_depth, p.first_leaf_level, p.leaf_fraction)
        }),
        "STAGGER" => with!(FunctionParams::default(), Generator, |p| generators::Stagger::new(p.seed, p.function, p.balance)),
        "Sine" => with!(SineParams::default(), Generator, |p| generators::Sine::new(p.seed, p.function, p.suppress_irrelevant, p.balance)),
        "Mixed" => with!(FunctionParams::default(), Generator, |p| generators::Mixed::new(p.seed, p.function, p.balance)),
        _ => Err(err(format!("unknown name {name:?}; see catalog()"))),
    }
}

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
export type ClassifierName = "NaiveBayes" | "HoeffdingTree" | "HoeffdingAdaptiveTree" | "EFDT" | "KNN" | "SGDClassifier" | "PassiveAggressiveClassifier"
    | "OnlineBagging" | "AdaptiveRandomForestClassifier" | "StreamingRandomPatches" | "MajorityClass" | "NoChange";
export type RegressorName = "TargetMean" | "KNNRegressor" | "SGDRegressor" | "PassiveAggressiveRegressor" | "FIMTDD" | "AdaptiveRandomForestRegressor";
export type AnomalyDetectorName = "HalfSpaceTrees" | "OnlineIsolationForest" | "RobustRandomCutForest";
export type DriftDetectorName = "ADWIN" | "DDM" | "EDDM" | "PageHinkley" | "CUSUM" | "HDDMAverage" | "HDDMWeighted";
export type GeneratorName = "SEA" | "Agrawal" | "HyperPlaneClassification" | "HyperPlaneRegression" | "LED" | "Waveform" | "RandomRBF" | "RandomTree"
    | "STAGGER" | "Sine" | "Mixed";
/** Parameters by the names of `defaults(name)`; the ones left out keep their default. */
export type Params = Record<string, unknown>;
/** A numeric feature by its name, or a nominal one with its categories. */
export type Feature = string | { name: string; categories?: string[] };
export interface Catalog {
    classifiers: ClassifierName[];
    regressors: RegressorName[];
    anomalyDetectors: AnomalyDetectorName[];
    driftDetectors: DriftDetectorName[];
    generators: GeneratorName[];
}
/** `n` rows: `x` holds them one after another, `y` the class index or target of each. */
export interface Batch { n: number; x: Float64Array; y: Float64Array }
/** In percent; null while not defined. */
export interface ClassificationMetrics {
    instances: number; accuracy: number | null; kappa: number | null; kappaTemporal: number | null; kappaM: number | null;
    macroF1: number | null; macroPrecision: number | null; macroRecall: number | null;
}
export interface RegressionMetrics { instances: number; mae: number | null; rmse: number | null; r2: number | null }
"#;

/// The version of the library.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// The names that can be built: `classifiers`, `regressors`, `anomalyDetectors`, `driftDetectors`, `generators`.
#[wasm_bindgen(unchecked_return_type = "Catalog")]
pub fn catalog() -> Res<JsValue> {
    to_js(&json!({"classifiers": CLASSIFIERS, "regressors": REGRESSORS, "anomalyDetectors": ANOMALY, "driftDetectors": DETECTORS, "generators": GENERATORS}))
}

/// The parameters of a name of `catalog()` with their default values.
#[wasm_bindgen(unchecked_return_type = "Params")]
pub fn defaults(name: &str) -> Res<JsValue> {
    let placeholder = Arc::new(CoreSchema::numeric(1, 2).map_err(err)?);
    match build(name, Some(&placeholder), None)? {
        Built::Defaults(value) => to_js(&value),
        _ => unreachable!("without parameters only the defaults are returned"),
    }
}

// -- schema ------------------------------------------------------------------------------------------------

/// The columns of a stream: features (numeric, or nominal with their
/// categories) and the target (classes, or a number).
#[wasm_bindgen]
#[derive(Clone)]
pub struct Schema {
    core: Arc<CoreSchema>,
    features: Vec<String>,
    categories: Vec<Vec<String>>,
    classes: Option<Vec<String>>,
}

impl Schema {
    fn build(features: Vec<String>, categories: Vec<Vec<String>>, classes: Option<Vec<String>>) -> Res<Schema> {
        let kinds = categories.iter().map(|c| if c.is_empty() { FeatureKind::Numeric } else { FeatureKind::Categorical(c.len() as u32) }).collect();
        let core = match &classes {
            Some(names) => CoreSchema::new(kinds, names.len()),
            None => CoreSchema::regression(kinds),
        };
        Ok(Schema { core: Arc::new(core.map_err(err)?), features, categories, classes })
    }

    fn from_header(header: generators::Header) -> Res<Schema> {
        Schema::build(header.feature_names, header.categories, header.class_names)
    }

    /// `[{name, categories?}]` from JavaScript.
    fn columns(features: &JsValue) -> Res<(Vec<String>, Vec<Vec<String>>)> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Column {
            Name(String),
            Full { name: String, #[serde(default)] categories: Vec<String> },
        }
        let columns: Vec<Column> = serde_json::from_value(given(features)?).map_err(|_| err("features: an array of names or of {name, categories}"))?;
        Ok(columns.into_iter().map(|c| match c { Column::Name(name) => (name, Vec::new()), Column::Full { name, categories } => (name, categories) }).unzip())
    }
}

#[wasm_bindgen]
impl Schema {
    /// A classification schema. `features`: an array of names (numeric
    /// columns) or of `{name, categories}` (nominal ones); `classes`: the
    /// class labels.
    pub fn classification(#[wasm_bindgen(unchecked_param_type = "Feature[]")] features: JsValue, classes: Vec<String>) -> Res<Schema> {
        let (names, categories) = Schema::columns(&features)?;
        Schema::build(names, categories, Some(classes))
    }

    /// A regression schema (the target is a number).
    pub fn regression(#[wasm_bindgen(unchecked_param_type = "Feature[]")] features: JsValue) -> Res<Schema> {
        let (names, categories) = Schema::columns(&features)?;
        Schema::build(names, categories, None)
    }

    #[wasm_bindgen(getter, js_name = featureNames)]
    pub fn feature_names(&self) -> Vec<String> {
        self.features.clone()
    }

    /// The class labels; undefined for a regression schema.
    #[wasm_bindgen(getter, js_name = classNames)]
    pub fn class_names(&self) -> Option<Vec<String>> {
        self.classes.clone()
    }

    #[wasm_bindgen(getter, js_name = nFeatures)]
    pub fn n_features(&self) -> usize {
        self.features.len()
    }

    #[wasm_bindgen(getter, js_name = isRegression)]
    pub fn is_regression(&self) -> bool {
        self.classes.is_none()
    }

    /// The categories of feature `index`; empty for a numeric one.
    #[wasm_bindgen(js_name = categoriesOf)]
    pub fn categories_of(&self, index: usize) -> Res<Vec<String>> {
        self.categories.get(index).cloned().ok_or_else(|| err(format!("there is no feature {index}")))
    }

    /// A row of numbers and category names as the numbers a learner takes:
    /// a category becomes its index; null, undefined, an empty string and a
    /// category the schema does not declare become NaN (a missing value).
    pub fn encode(&self, #[wasm_bindgen(unchecked_param_type = "(number | string | null | undefined)[]")] row: Vec<JsValue>) -> Res<Vec<f64>> {
        if row.len() != self.features.len() {
            return Err(err(format!("a row has {} values; the schema has {} features", row.len(), self.features.len())));
        }
        Ok(row.iter().zip(&self.categories).map(|(value, categories)| encode_cell(value, categories)).collect())
    }

    /// The index of a class label, or of a number given as the index.
    #[wasm_bindgen(js_name = classIndex)]
    pub fn class_index(&self, #[wasm_bindgen(unchecked_param_type = "string | number")] label: JsValue) -> Res<usize> {
        let classes = self.classes.as_ref().ok_or_else(|| err("a regression schema has no classes"))?;
        let text = label.as_string().or_else(|| label.as_f64().map(|v| v.to_string())).ok_or_else(|| err("a class is a string or a number"))?;
        classes.iter().position(|c| *c == text).ok_or_else(|| err(format!("{text:?} is not a class of the schema: {classes:?}")))
    }
}

fn encode_cell(value: &JsValue, categories: &[String]) -> f64 {
    if categories.is_empty() {
        return match value.as_string() {
            Some(text) if text.trim().is_empty() || text.trim() == "?" => f64::NAN,
            Some(text) => text.trim().parse().unwrap_or(f64::NAN),
            None => value.as_f64().unwrap_or(f64::NAN),
        };
    }
    let text = value.as_string().or_else(|| value.as_f64().map(|v| v.to_string()));
    text.and_then(|t| categories.iter().position(|c| *c == t.trim())).map_or(f64::NAN, |i| i as f64)
}

fn check_row(schema: &CoreSchema, x: &[f64]) -> Res<()> {
    if x.len() != schema.n_features() {
        return Err(err(format!("an instance has {} values; the schema has {} features", x.len(), schema.n_features())));
    }
    schema.validate_features(x).map_err(err)
}

// -- learners ----------------------------------------------------------------------------------------------

/// An online classifier. `new Classifier(name, schema, params)`.
#[wasm_bindgen]
pub struct Classifier {
    name: String,
    model: Box<dyn CoreClassifier>,
}

#[wasm_bindgen]
impl Classifier {
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "ClassifierName")] name: &str,
        schema: &Schema,
        #[wasm_bindgen(unchecked_optional_param_type = "Params")] params: Option<js_sys::Object>,
    ) -> Res<Classifier> {
        if schema.is_regression() {
            return Err(err("a classifier needs a classification schema"));
        }
        if !CLASSIFIERS.contains(&name) {
            return Err(err(format!("{name:?} is not a classifier; classifiers: {CLASSIFIERS:?}")));
        }
        match build(name, Some(&schema.core), Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?))? {
            Built::Classifier(model) => Ok(Classifier { name: name.into(), model }),
            _ => unreachable!(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    /// The index of the most probable class.
    pub fn predict(&self, x: &[f64]) -> Res<usize> {
        check_row(self.model.schema(), x)?;
        Ok(self.model.predict(x))
    }

    /// The probability of each class.
    #[wasm_bindgen(js_name = predictProba)]
    pub fn predict_proba(&self, x: &[f64]) -> Res<Vec<f64>> {
        check_row(self.model.schema(), x)?;
        let mut out = vec![0.0; self.model.schema().n_classes()];
        self.model.predict_proba_into(x, &mut out);
        Ok(out)
    }

    /// Learns one instance: its features and the index of its class.
    pub fn learn(&mut self, x: &[f64], y: usize, weight: Option<f64>) -> Res<()> {
        check_row(self.model.schema(), x)?;
        self.model.schema().validate_instance(x, y).map_err(err)?;
        self.model.learn(x, y, weight.unwrap_or(1.0));
        Ok(())
    }

    /// Forgets what it learned; the parameters stay.
    pub fn reset(&mut self) {
        self.model.reset()
    }

    /// Approximate bytes of the model.
    #[wasm_bindgen(getter, js_name = modelBytes)]
    pub fn model_bytes(&self) -> usize {
        self.model.model_bytes()
    }
}

/// An online regressor. `new Regressor(name, schema, params)`.
#[wasm_bindgen]
pub struct Regressor {
    name: String,
    model: Box<dyn fugaxml::regression::Regressor>,
}

#[wasm_bindgen]
impl Regressor {
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "RegressorName")] name: &str,
        schema: &Schema,
        #[wasm_bindgen(unchecked_optional_param_type = "Params")] params: Option<js_sys::Object>,
    ) -> Res<Regressor> {
        if !schema.is_regression() {
            return Err(err("a regressor needs a regression schema"));
        }
        if !REGRESSORS.contains(&name) {
            return Err(err(format!("{name:?} is not a regressor; regressors: {REGRESSORS:?}")));
        }
        match build(name, Some(&schema.core), Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?))? {
            Built::Regressor(model) => Ok(Regressor { name: name.into(), model }),
            _ => unreachable!(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    pub fn predict(&self, x: &[f64]) -> Res<f64> {
        check_row(self.model.schema(), x)?;
        Ok(self.model.predict(x))
    }

    pub fn learn(&mut self, x: &[f64], y: f64, weight: Option<f64>) -> Res<()> {
        check_row(self.model.schema(), x)?;
        if !y.is_finite() {
            return Err(err("the target must be a finite number"));
        }
        self.model.learn(x, y, weight.unwrap_or(1.0));
        Ok(())
    }

    pub fn reset(&mut self) {
        self.model.reset()
    }

    #[wasm_bindgen(getter, js_name = modelBytes)]
    pub fn model_bytes(&self) -> usize {
        self.model.model_bytes()
    }
}

/// An online anomaly detector: higher scores are more anomalous.
/// `new AnomalyDetector(name, schema, params)`; the target of the schema is not used.
#[wasm_bindgen]
pub struct AnomalyDetector {
    name: String,
    model: Box<dyn CoreAnomaly>,
}

#[wasm_bindgen]
impl AnomalyDetector {
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "AnomalyDetectorName")] name: &str,
        schema: &Schema,
        #[wasm_bindgen(unchecked_optional_param_type = "Params")] params: Option<js_sys::Object>,
    ) -> Res<AnomalyDetector> {
        if !ANOMALY.contains(&name) {
            return Err(err(format!("{name:?} is not an anomaly detector; anomaly detectors: {ANOMALY:?}")));
        }
        match build(name, Some(&schema.core), Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?))? {
            Built::Anomaly(model) => Ok(AnomalyDetector { name: name.into(), model }),
            _ => unreachable!(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    pub fn score(&self, x: &[f64]) -> Res<f64> {
        check_row(self.model.schema(), x)?;
        Ok(self.model.score(x))
    }

    pub fn learn(&mut self, x: &[f64]) -> Res<()> {
        check_row(self.model.schema(), x)?;
        self.model.learn(x);
        Ok(())
    }

    /// The score of `x`, then learning from it.
    #[wasm_bindgen(js_name = scoreThenLearn)]
    pub fn score_then_learn(&mut self, x: &[f64]) -> Res<f64> {
        check_row(self.model.schema(), x)?;
        Ok(self.model.score_then_learn(x))
    }

    pub fn reset(&mut self) {
        self.model.reset()
    }

    #[wasm_bindgen(getter, js_name = modelBytes)]
    pub fn model_bytes(&self) -> usize {
        self.model.model_bytes()
    }
}

/// A drift detector over a stream of numbers (usually 0 for a right
/// prediction and 1 for a wrong one). `new DriftDetector(name, params)`.
#[wasm_bindgen]
pub struct DriftDetector {
    name: String,
    detector: Box<dyn CoreDetector>,
}

#[wasm_bindgen]
impl DriftDetector {
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "DriftDetectorName")] name: &str,
        #[wasm_bindgen(unchecked_optional_param_type = "Params")] params: Option<js_sys::Object>,
    ) -> Res<DriftDetector> {
        if !DETECTORS.contains(&name) {
            return Err(err(format!("{name:?} is not a drift detector; drift detectors: {DETECTORS:?}")));
        }
        match build(name, None, Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?))? {
            Built::Detector(detector) => Ok(DriftDetector { name: name.into(), detector }),
            _ => unreachable!(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    /// Takes one value; true if a drift is signalled at it.
    pub fn update(&mut self, value: f64) -> bool {
        self.detector.update(value)
    }

    /// The current estimate of the mean of the values.
    #[wasm_bindgen(getter)]
    pub fn estimation(&self) -> f64 {
        self.detector.estimation()
    }

    pub fn reset(&mut self) {
        self.detector.reset()
    }
}

// -- streams -----------------------------------------------------------------------------------------------

enum Source {
    Generator(Box<dyn Generator>),
    /// Two streams and the instance around which the second takes over.
    Drift { before: Box<Source>, after: Box<Source>, position: f64, width: f64, seed: u64, rng: fugaxml::rng::Rng, drawn: u64 },
    /// Rows in memory, row after row.
    Rows { x: Vec<f64>, y: Vec<f64>, n_features: usize, at: usize },
}

impl Source {
    /// The next instance into `x`; None at the end of rows in memory.
    fn next_into(&mut self, x: &mut [f64]) -> Option<f64> {
        match self {
            Source::Generator(generator) => Some(generator.next_into(x)),
            Source::Drift { before, after, position, width, rng, drawn, .. } => {
                *drawn += 1;
                let z = *drawn as f64 - *position;
                // MOA's ConceptDriftStream: a sigmoid of slope 4/width at `position`; a width of 0 is a step.
                let new = if *width > 0.0 { rng.next_f64() < 1.0 / (1.0 + (-4.0 * z / *width).exp()) } else { z > 0.0 };
                if new { after.next_into(x) } else { before.next_into(x) }
            }
            Source::Rows { x: rows, y, n_features, at } => {
                let target = *y.get(*at)?;
                x.copy_from_slice(&rows[*at * *n_features..(*at + 1) * *n_features]);
                *at += 1;
                Some(target)
            }
        }
    }

    fn restart(&mut self) {
        match self {
            Source::Generator(generator) => generator.restart(),
            Source::Drift { before, after, seed, rng, drawn, .. } => {
                before.restart();
                after.restart();
                *rng = fugaxml::rng::Rng::new(*seed);
                *drawn = 0;
            }
            Source::Rows { at, .. } => *at = 0,
        }
    }
}

/// A stream of instances: a synthetic generator, two streams joined by a
/// concept drift, or rows of your own.
#[wasm_bindgen]
pub struct Stream {
    schema: Schema,
    source: Source,
    row: Vec<f64>,
}

impl Stream {
    fn over(schema: Schema, source: Source) -> Stream {
        let row = vec![0.0; schema.features.len()];
        Stream { schema, source, row }
    }
}

#[wasm_bindgen]
impl Stream {
    /// A synthetic stream: a name of `catalog().generators` and its parameters.
    pub fn generator(
        #[wasm_bindgen(unchecked_param_type = "GeneratorName")] name: &str,
        #[wasm_bindgen(unchecked_optional_param_type = "Params")] params: Option<js_sys::Object>,
    ) -> Res<Stream> {
        if !GENERATORS.contains(&name) {
            return Err(err(format!("{name:?} is not a generator; generators: {GENERATORS:?}")));
        }
        match build(name, None, Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?))? {
            Built::Generator(generator) => Ok(Stream::over(Schema::from_header(generator.header())?, Source::Generator(generator))),
            _ => unreachable!(),
        }
    }

    /// `before` until around instance `position`, then `after`: instance
    /// `t` comes from `after` with probability `1 / (1 + exp(-4 (t - position) / width))`.
    /// A `width` of 0 changes at once. Both streams are consumed: they
    /// cannot be used afterwards. They must have the same columns.
    pub fn drift(before: Stream, after: Stream, position: f64, width: f64, seed: Option<f64>) -> Res<Stream> {
        if before.schema.features.len() != after.schema.features.len() || before.schema.core.kinds() != after.schema.core.kinds()
            || before.schema.classes.as_ref().map(Vec::len) != after.schema.classes.as_ref().map(Vec::len)
        {
            return Err(err("the two streams of a drift must have the same features and the same number of classes"));
        }
        if !(position >= 0.0 && width >= 0.0) {
            return Err(err("position and width must be 0 or more"));
        }
        let seed = seed.unwrap_or(1.0) as u64;
        let source = Source::Drift { before: Box::new(before.source), after: Box::new(after.source), position, width, seed, rng: fugaxml::rng::Rng::new(seed), drawn: 0 };
        Ok(Stream::over(before.schema, source))
    }

    /// A stream over rows of your own, already as numbers (see
    /// `Schema.encode`): `x` holds the rows one after another, `y` the class
    /// index or the target of each.
    #[wasm_bindgen(js_name = fromArrays)]
    pub fn from_arrays(schema: &Schema, x: Vec<f64>, y: Vec<f64>) -> Res<Stream> {
        let n_features = schema.features.len();
        if n_features == 0 || x.len() != y.len() * n_features {
            return Err(err(format!("x has {} values and y {}: x must hold {} values for each row", x.len(), y.len(), n_features)));
        }
        schema.core.validate_features(&x).map_err(err)?;
        match &schema.classes {
            Some(classes) => {
                if let Some(bad) = y.iter().find(|v| !(v.fract() == 0.0 && **v >= 0.0 && (**v as usize) < classes.len())) {
                    return Err(err(format!("{bad} is not the index of a class (0 to {})", classes.len() - 1)));
                }
            }
            None => {
                if y.iter().any(|v| !v.is_finite()) {
                    return Err(err("the targets must be finite numbers"));
                }
            }
        }
        Ok(Stream::over(schema.clone(), Source::Rows { x, y, n_features, at: 0 }))
    }

    /// A stream over the text of a CSV file with a header line. The target
    /// is the column named `target` (the last one if not given). A column
    /// is numeric when every value of it is a number or empty; otherwise it
    /// is nominal, with its values sorted as categories. A target that is
    /// not numeric, or `classification: true`, makes it a classification
    /// stream. Empty values and `?` are missing values in a feature; a row
    /// without target is an error.
    #[wasm_bindgen(js_name = fromCsv)]
    pub fn from_csv(text: &str, target: Option<String>, classification: Option<bool>, delimiter: Option<String>) -> Res<Stream> {
        let delimiter = delimiter.as_deref().unwrap_or(",").chars().next().ok_or_else(|| err("the delimiter is one character"))?;
        let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
        let header = split_csv(lines.next().ok_or_else(|| err("the text is empty"))?, delimiter);
        let rows: Vec<Vec<String>> = lines.map(|line| split_csv(line, delimiter)).collect();
        if let Some((i, row)) = rows.iter().enumerate().find(|(_, row)| row.len() != header.len()) {
            return Err(err(format!("row {} has {} values; the header has {}", i + 2, row.len(), header.len())));
        }
        let target = match target {
            Some(name) => header.iter().position(|h| *h == name).ok_or_else(|| err(format!("there is no column {name:?}; columns: {header:?}")))?,
            None => header.len() - 1,
        };
        let missing = |v: &str| v.is_empty() || v == "?";
        let numeric = |c: usize| rows.iter().all(|row| missing(&row[c]) || row[c].parse::<f64>().is_ok_and(f64::is_finite));
        let distinct = |c: usize| {
            let mut values: Vec<String> = rows.iter().map(|row| row[c].clone()).filter(|v| !missing(v)).collect();
            values.sort();
            values.dedup();
            values
        };
        if let Some(i) = rows.iter().position(|row| missing(&row[target])) {
            return Err(err(format!("row {} has no target", i + 2)));
        }
        let classes = (classification.unwrap_or(false) || !numeric(target)).then(|| {
            let mut values = distinct(target);
            if numeric(target) {
                values.sort_by(|a, b| a.parse::<f64>().unwrap_or(0.0).total_cmp(&b.parse::<f64>().unwrap_or(0.0)));   // 2 before 10
            }
            values
        });
        let columns: Vec<usize> = (0..header.len()).filter(|c| *c != target).collect();
        let categories: Vec<Vec<String>> = columns.iter().map(|&c| if numeric(c) { Vec::new() } else { distinct(c) }).collect();
        let mut x = Vec::with_capacity(rows.len() * columns.len());
        for row in &rows {
            for (&c, values) in columns.iter().zip(&categories) {
                x.push(if missing(&row[c]) {
                    f64::NAN
                } else if values.is_empty() {
                    row[c].parse().unwrap_or(f64::NAN)
                } else {
                    values.iter().position(|v| *v == row[c]).map_or(f64::NAN, |i| i as f64)
                });
            }
        }
        let y: Vec<f64> = rows.iter().map(|row| match &classes {
            Some(values) => values.iter().position(|v| *v == row[target]).unwrap_or(0) as f64,
            None => row[target].parse().unwrap_or(f64::NAN),
        }).collect();
        let schema = Schema::build(columns.iter().map(|&c| header[c].clone()).collect(), categories, classes)?;
        let n_features = columns.len();
        if n_features == 0 {
            return Err(err("the file needs at least one feature column and the target"));
        }
        Ok(Stream::over(schema, Source::Rows { x, y, n_features, at: 0 }))
    }

    #[wasm_bindgen(getter)]
    pub fn schema(&self) -> Schema {
        self.schema.clone()
    }

    /// Up to `n` instances: `{x, y, n}` where `x` is a Float64Array with the
    /// rows one after another and `y` one with the class index or target of
    /// each. `n` is smaller than asked at the end of rows in memory.
    #[wasm_bindgen(unchecked_return_type = "Batch")]
    pub fn next(&mut self, n: usize) -> Res<JsValue> {
        let width = self.row.len();
        let (mut x, mut y) = (Vec::with_capacity(n * width), Vec::with_capacity(n));
        for _ in 0..n {
            match self.source.next_into(&mut self.row) {
                Some(target) => {
                    x.extend_from_slice(&self.row);
                    y.push(target);
                }
                None => break,
            }
        }
        let out = js_sys::Object::new();
        let set = |key: &str, value: JsValue| js_sys::Reflect::set(&out, &key.into(), &value).map_err(|_| err("cannot build the result"));
        set("n", (y.len() as u32).into())?;
        set("x", js_sys::Float64Array::from(x.as_slice()).into())?;
        set("y", js_sys::Float64Array::from(y.as_slice()).into())?;
        Ok(out.into())
    }

    /// Back to the first instance: the same sequence again.
    pub fn restart(&mut self) {
        self.source.restart()
    }
}

/// The fields of one CSV line; a field in double quotes may hold the delimiter and `""` for a quote.
fn split_csv(line: &str, delimiter: char) -> Vec<String> {
    let (mut fields, mut field, mut quoted, mut chars) = (Vec::new(), String::new(), false, line.chars().peekable());
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            c if c == delimiter && !quoted => fields.push(std::mem::take(&mut field).trim().to_string()),
            c => field.push(c),
        }
    }
    fields.push(field.trim().to_string());
    fields
}

// -- prequential evaluation ----------------------------------------------------------------------------------

enum Learner {
    Classifier(Box<dyn CoreClassifier>, fugaxml::Metrics, fugaxml::Metrics),
    Regressor(Box<dyn fugaxml::regression::Regressor>, fugaxml::regression::RegressionMetrics, fugaxml::regression::RegressionMetrics),
}

/// Test-then-train over a stream, a slice at a time: each instance is
/// predicted, scored, and then learned. Call `run(n)` again and again; in
/// between, a page can draw `metrics()` and `windows()`.
///
/// `new Prequential(stream, learner, windowSize, detector)`: the stream and
/// the learner (a Classifier or a Regressor) are consumed. With a
/// `detector`, it is fed 1 for each wrong prediction and 0 for each right
/// one, and `drifts()` holds the instances at which it signalled.
#[wasm_bindgen]
pub struct Prequential {
    stream: Stream,
    learner: Learner,
    window_size: usize,
    windows: Vec<f64>,
    seen: u64,
    detector: Option<Box<dyn CoreDetector>>,
    drifts: Vec<f64>,
    proba: Vec<f64>,
}

#[wasm_bindgen]
impl Prequential {
    /// Evaluates a classifier.
    pub fn classification(stream: Stream, classifier: Classifier, window_size: Option<usize>, detector: Option<DriftDetector>) -> Res<Prequential> {
        let (ours, theirs) = (&stream.schema.core, classifier.model.schema());
        if ours.kinds() != theirs.kinds() || ours.n_classes() != theirs.n_classes() || stream.schema.is_regression() {
            return Err(err("the classifier was built for another schema than the stream's"));
        }
        let k = ours.n_classes();
        let learner = Learner::Classifier(classifier.model, fugaxml::Metrics::new(k), fugaxml::Metrics::new(k));
        Prequential::over(stream, learner, window_size, detector, k)
    }

    /// Evaluates a regressor.
    pub fn regression(stream: Stream, regressor: Regressor, window_size: Option<usize>) -> Res<Prequential> {
        if stream.schema.core.kinds() != regressor.model.schema().kinds() || !stream.schema.is_regression() {
            return Err(err("the regressor was built for another schema than the stream's"));
        }
        let metrics = fugaxml::regression::RegressionMetrics::new;
        Prequential::over(stream, Learner::Regressor(regressor.model, metrics(), metrics()), window_size, None, 0)
    }

    /// Processes up to `n` instances and returns how many it did: fewer
    /// than `n` (0 in the end) when the stream has no more.
    pub fn run(&mut self, n: usize) -> usize {
        let mut done = 0;
        while done < n {
            let Some(target) = self.stream.source.next_into(&mut self.stream.row) else { break };
            let x = &self.stream.row;
            match &mut self.learner {
                Learner::Classifier(model, total, window) => {
                    let y = target as usize;
                    if !model.test_then_train(x, y, 1.0, &mut self.proba) {
                        let uniform = 1.0 / self.proba.len() as f64;
                        self.proba.fill(uniform);
                    }
                    let predicted = fugaxml::argmax(&self.proba);
                    total.update(y, predicted, self.proba[y]);
                    window.update(y, predicted, self.proba[y]);
                    if let Some(detector) = &mut self.detector {
                        if detector.update(if predicted == y { 0.0 } else { 1.0 }) {
                            self.drifts.push(self.seen as f64 + 1.0);
                        }
                    }
                }
                Learner::Regressor(model, total, window) => {
                    let predicted = model.predict(x);
                    model.learn(x, target, 1.0);
                    total.update(target, predicted);
                    window.update(target, predicted);
                }
            }
            self.seen += 1;
            done += 1;
            if self.seen % self.window_size as u64 == 0 {
                match &mut self.learner {
                    Learner::Classifier(_, _, window) => {
                        self.windows.push(100.0 * window.accuracy());
                        window.clear();
                    }
                    Learner::Regressor(_, _, window) => {
                        self.windows.push(window.rmse());
                        *window = fugaxml::regression::RegressionMetrics::new();
                    }
                }
            }
        }
        done
    }

    /// Instances processed so far.
    #[wasm_bindgen(getter)]
    pub fn instances(&self) -> f64 {
        self.seen as f64
    }

    /// Over everything so far. Classification: `accuracy`, `kappa`,
    /// `kappaTemporal`, `kappaM`, `macroF1`, `macroPrecision` and
    /// `macroRecall`, all in percent as in the Python API. Regression:
    /// `mae`, `rmse`, `r2`. A metric that is not defined yet is null.
    #[wasm_bindgen(unchecked_return_type = "ClassificationMetrics | RegressionMetrics")]
    pub fn metrics(&self) -> Res<JsValue> {
        to_js(&match &self.learner {
            Learner::Classifier(_, total, _) => json!({
                "instances": total.n(), "accuracy": percent(total.accuracy()), "kappa": percent(total.kappa()), "kappaTemporal": percent(total.kappa_temporal()),
                "kappaM": percent(total.kappa_m()), "macroF1": percent(total.macro_f1()), "macroPrecision": percent(total.macro_precision()),
                "macroRecall": percent(total.macro_recall()),
            }),
            Learner::Regressor(_, total, _) => json!({"instances": total.instances(), "mae": finite(total.mae()), "rmse": finite(total.rmse()), "r2": finite(total.r2())}),
        })
    }

    /// One value for each window of `windowSize` instances completed:
    /// the accuracy in percent (classification) or the RMSE (regression) inside it.
    pub fn windows(&self) -> Vec<f64> {
        self.windows.clone()
    }

    /// The instances (counted from 1) at which the detector signalled a drift.
    pub fn drifts(&self) -> Vec<f64> {
        self.drifts.clone()
    }

    /// Approximate bytes of the model now.
    #[wasm_bindgen(getter, js_name = modelBytes)]
    pub fn model_bytes(&self) -> usize {
        match &self.learner {
            Learner::Classifier(model, ..) => model.model_bytes(),
            Learner::Regressor(model, ..) => model.model_bytes(),
        }
    }
}

impl Prequential {
    fn over(stream: Stream, learner: Learner, window_size: Option<usize>, detector: Option<DriftDetector>, classes: usize) -> Res<Prequential> {
        let window_size = window_size.unwrap_or(1000);
        if window_size == 0 {
            return Err(err("windowSize must be at least 1"));
        }
        Ok(Prequential { stream, learner, window_size, windows: Vec::new(), seen: 0, detector: detector.map(|d| d.detector), drifts: Vec::new(), proba: vec![0.0; classes] })
    }
}

/// NaN (a metric that is not defined yet) as null, which JSON can carry.
fn finite(value: f64) -> Value {
    if value.is_finite() { json!(value) } else { Value::Null }
}

fn percent(fraction: f64) -> Value {
    finite(100.0 * fraction)
}

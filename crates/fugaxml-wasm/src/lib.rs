//! FugaxML for JavaScript and TypeScript.
//!
//! The Rust core behind a small API: schemas, classifiers, regressors,
//! anomaly detectors, clusterers, drift detectors, transforms, synthetic
//! streams (with concept drift), streams over your own rows, and
//! prequential evaluation that runs in slices so that a page can draw
//! while it works.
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
use fugaxml::transform::{self, Transform};
use fugaxml::tree::HoeffdingTreeConfig;
use fugaxml::{
    drift::DriftDetector as CoreDetector, AnomalyDetector as CoreAnomaly,
    Classifier as CoreClassifier, Schema as CoreSchema,
};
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
                let slot = base
                    .get_mut(name)
                    .ok_or_else(|| format!("unknown parameter {path}{name}; it has: {known}"))?;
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
    let text =
        js_sys::JSON::stringify(params).map_err(|_| err("parameters must be a plain object"))?;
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

params!(SmoothingParams {
    smoothing: f64 = 1.0
});
params!(KnnParams {
    k: usize = 3,
    window_size: usize = 1000
});
params!(BaggingParams {
    n_members: usize = 100,
    lambda: f64 = 1.0,
    seed: u64 = 1,
    tree: HoeffdingTreeConfig = HoeffdingTreeConfig::default()
});
params!(EfdtParams {
    min_samples_reevaluate: u64 = 200,
    tree: HoeffdingTreeConfig = single_tree(0)
});
params!(KnnRegressorParams {
    k: usize = 3,
    window_size: usize = 1000,
    median: bool = false
});
params!(HalfSpaceTreesParams {
    window_size: u32 = 250,
    n_trees: usize = 25,
    max_depth: u32 = 15,
    anomaly_threshold: f64 = 0.5,
    size_limit: f64 = 0.1,
    seed: u64 = 1
});
params!(OnlineIsolationForestParams {
    n_trees: usize = 32,
    max_leaf_samples: u32 = 32,
    adaptive: bool = true,
    subsample: f64 = 1.0,
    window_size: usize = 2048,
    branching_factor: u32 = 2,
    seed: u64 = 1
});
params!(RrcfParams {
    tree_size: usize = 1000,
    n_trees: usize = 100,
    seed: u64 = 42
});
params!(AdwinParams { delta: f64 = 0.002 });
params!(DdmParams {
    min_instances: u32 = 30,
    warning_level: f64 = 2.0,
    drift_level: f64 = 3.0
});
params!(NoParams {});
params!(PageHinkleyParams {
    min_instances: u32 = 30,
    delta: f64 = 0.005,
    lambda: f64 = 50.0,
    alpha: f64 = 0.9999
});
params!(CusumParams {
    min_instances: u32 = 30,
    delta: f64 = 0.005,
    lambda: f64 = 50.0
});
params!(HddmAParams {
    drift_confidence: f64 = 0.001,
    warning_confidence: f64 = 0.005,
    two_sided: bool = true
});
params!(HddmWParams {
    drift_confidence: f64 = 0.001,
    warning_confidence: f64 = 0.005,
    lambda: f64 = 0.05,
    two_sided: bool = true
});
params!(WeightedKnnParams {
    k: usize = 10,
    limit: usize = 1000
});
params!(AdwinBaggingParams {
    n_members: usize = 100,
    lambda: f64 = 1.0,
    delta: f64 = 0.002,
    seed: u64 = 1,
    base: String = "HoeffdingTree".into(),
    tree: HoeffdingTreeConfig = HoeffdingTreeConfig::default()
});
params!(OzaBoostParams {
    n_members: usize = 10,
    pure_boost: bool = false,
    seed: u64 = 0,
    base: String = "HoeffdingTree".into(),
    tree: HoeffdingTreeConfig = HoeffdingTreeConfig::default()
});
params!(DwmParams {
    period: u64 = 50,
    beta: f64 = 0.5,
    theta: f64 = 0.01,
    max_experts: usize = 10_000,
    base: String = "NaiveBayes".into(),
    tree: HoeffdingTreeConfig = HoeffdingTreeConfig::default()
});
params!(SmoothBoostParams {
    n_members: usize = 100,
    gamma: f64 = 0.1,
    base: String = "HoeffdingTree".into(),
    tree: HoeffdingTreeConfig = HoeffdingTreeConfig::default()
});
params!(CsmoteParams {
    neighbors: usize = 10,
    threshold: f64 = 0.5,
    min_size_allowed: usize = 100,
    drift_detection: bool = true,
    seed: u64 = 0,
    base: String = "HoeffdingTree".into(),
    tree: HoeffdingTreeConfig = HoeffdingTreeConfig::default()
});
params!(FadingParams { factor: f64 = 0.99 });
params!(IsolationParams { window_size: usize = 256, n_trees: usize = 100, height: Option<u32> = None, seed: u64 = 1 });
params!(IForestAsdParams { window_size: usize = 2048, n_trees: usize = 100, sample_size: usize = 256, height: Option<u32> = None, seed: u64 = 1 });
params!(AdaptiveIsolationParams { window_size: usize = 256, n_trees: usize = 100, height: Option<u32> = None, m_trees: usize = 10, weights: f64 = 0.5, seed: u64 = 1 });
params!(RsHashParams {
    m: usize = 300,
    s: usize = 1000,
    w: usize = 4,
    p: usize = 10_000,
    seed: u64 = 42
});
params!(LodaParams { n_projections: usize = 100, window_size: usize = 256, max_bins: Option<usize> = None, seed: u64 = 42 });
params!(StreamRhfParams {
    max_height: u32 = 5,
    n_trees: usize = 100,
    window_size: usize = 20,
    seed: u64 = 0
});
params!(GmaParams {
    min_instances: u32 = 30,
    lambda: f64 = 1.0,
    alpha: f64 = 0.99
});
params!(EwmaParams {
    min_instances: u32 = 30,
    lambda: f64 = 0.2
});
params!(StepdParams {
    window_size: usize = 30,
    alpha_drift: f64 = 0.003,
    alpha_warning: f64 = 0.05
});
params!(RddmParams {
    min_instances: u32 = 129,
    warning_level: f64 = 1.773,
    drift_level: f64 = 2.258,
    max_size_concept: u32 = 40_000,
    min_size_concept: usize = 7_000,
    warning_limit: u32 = 1_400
});
params!(SeedParams {
    delta: f64 = 0.05,
    block_size: u32 = 32,
    epsilon_prime: f64 = 0.01,
    alpha: f64 = 0.8,
    compress_term: u32 = 75
});
params!(OptwinParams {
    rigor: f64 = 0.5,
    drift_confidence: f64 = 0.999,
    warning_confidence: f64 = 0.9,
    w_length_max: usize = 1000,
    w_length_min: usize = 30,
    minimum_noise: f64 = 1e-6
});
params!(RobustParams {
    window_size: usize = 1000,
    lower: f64 = 0.25,
    upper: f64 = 0.75
});
params!(MinMaxParams { window_size: Option<usize> = None });
params!(SeaParams {
    seed: u64 = 1,
    function: u32 = 1,
    balance: bool = false,
    noise_percentage: f64 = 10.0
});
params!(AgrawalParams {
    seed: u64 = 1,
    function: u32 = 1,
    perturbation: f64 = 0.05,
    balance: bool = false
});
params!(HyperplaneParams {
    seed: u64 = 1,
    n_attributes: usize = 10,
    n_drifting: usize = 2,
    magnitude: f64 = 0.0,
    noise_percentage: f64 = 5.0,
    sigma_percentage: f64 = 10.0
});
params!(LedParams { seed: u64 = 1, noise_percentage: f64 = 10.0, reduce_data: bool = false, n_drifting: Option<usize> = None });
params!(WaveformParams { seed: u64 = 1, noise: bool = false, n_drifting: Option<usize> = None });
params!(RbfParams {
    model_seed: u64 = 1,
    seed: u64 = 1,
    n_classes: usize = 2,
    n_attributes: usize = 10,
    n_centroids: usize = 50,
    n_drifting: usize = 0,
    speed: f64 = 0.0
});
params!(RandomTreeParams {
    seed: u64 = 1,
    tree_seed: u64 = 1,
    n_classes: usize = 2,
    n_nominal: usize = 5,
    n_numeric: usize = 5,
    n_values: usize = 5,
    max_depth: usize = 5,
    first_leaf_level: usize = 3,
    leaf_fraction: f64 = 0.15
});
params!(FunctionParams {
    seed: u64 = 1,
    function: u32 = 1,
    balance: bool = false
});
params!(SineParams {
    seed: u64 = 1,
    function: u32 = 1,
    suppress_irrelevant: bool = false,
    balance: bool = false
});

/// The parameters of ORTO: those of its option nodes and those of the tree, side by side.
#[derive(Serialize, Deserialize, Default)]
struct OrtoParams {
    #[serde(flatten)]
    options: fugaxml::OrtoConfig,
    #[serde(flatten)]
    tree: fugaxml::FimtddConfig,
}

/// The parameters of the tree of a random forest for regression, on its own.
#[derive(Serialize, Deserialize)]
struct ArfFimtddParams {
    subspace_size: usize,
    #[serde(flatten)]
    tree: fugaxml::FimtddConfig,
}

impl Default for ArfFimtddParams {
    fn default() -> Self {
        Self {
            subspace_size: 2,
            tree: fugaxml::FimtddConfig::default(),
        }
    }
}

const CLASSIFIERS: &[&str] = &[
    "NaiveBayes",
    "HoeffdingTree",
    "HoeffdingAdaptiveTree",
    "EFDT",
    "KNN",
    "WeightedkNN",
    "SAMkNN",
    "SGDClassifier",
    "PassiveAggressiveClassifier",
    "OnlineBagging",
    "OnlineAdwinBagging",
    "LeveragingBagging",
    "OzaBoost",
    "OnlineSmoothBoost",
    "DynamicWeightedMajority",
    "AdaptiveRandomForestClassifier",
    "StreamingRandomPatches",
    "StochasticGradientTree",
    "StreamingGradientBoostedTrees",
    "CSMOTE",
    "MajorityClass",
    "NoChange",
];
const REGRESSORS: &[&str] = &[
    "TargetMean",
    "FadingTargetMean",
    "NoChange",
    "KNNRegressor",
    "SGDRegressor",
    "PassiveAggressiveRegressor",
    "FIMTDD",
    "ORTO",
    "ARFFIMTDD",
    "SOKNLBT",
    "AdaptiveRandomForestRegressor",
    "SOKNL",
    "StochasticGradientTree",
    "StreamingGradientBoostedRegression",
    "ShrubsRegressor",
];
const ANOMALY: &[&str] = &[
    "HalfSpaceTrees",
    "OnlineIsolationForest",
    "StreamingIsolationForest",
    "IForestASD",
    "AdaptiveIsolationForest",
    "RobustRandomCutForest",
    "RSHash",
    "Loda",
    "StreamRHF",
];
const CLUSTERERS: &[&str] = &[
    "Clustream",
    "Clustream_with_kmeans",
    "ClusTree",
    "Denstream_with_dbscan",
];
const DETECTORS: &[&str] = &[
    "ADWIN",
    "DDM",
    "EDDM",
    "RDDM",
    "STEPD",
    "PageHinkley",
    "CUSUM",
    "GeometricMovingAverage",
    "EWMAChart",
    "HDDMAverage",
    "HDDMWeighted",
    "SEED",
    "OPTWIN",
];
const TRANSFORMS: &[&str] = &[
    "Imputer",
    "StandardScaler",
    "RobustScaler",
    "MinMaxScaler",
    "OneHotEncoder",
];
/// A regressor that has the name of a classifier is built under its name with this in front.
const REGRESSOR: &str = "regressor:";
const GENERATORS: &[&str] = &[
    "SEA",
    "Agrawal",
    "HyperPlaneClassification",
    "HyperPlaneRegression",
    "LED",
    "Waveform",
    "RandomRBF",
    "RandomTree",
    "STAGGER",
    "Sine",
    "Mixed",
];

/// The parameters of a tree on its own, as the Python API's `HoeffdingTree` has them. Every default
/// here is the Python API's, so that the same stream gives the same results in both.
fn single_tree(seed: u64) -> HoeffdingTreeConfig {
    HoeffdingTreeConfig {
        split_confidence: 1e-3,
        max_bytes: Some(33_554_433),
        stop_mem_management: true,
        no_pre_prune: true,
        seed,
        ..Default::default()
    }
}

fn forest_defaults(patches: bool) -> fugaxml::ArfConfig {
    if patches {
        fugaxml::ArfConfig {
            seed: 0,
            ..fugaxml::ArfConfig::streaming_random_patches()
        }
    } else {
        fugaxml::ArfConfig::default()
    }
}

/// The learner inside an ensemble: a Hoeffding tree or Naive Bayes.
#[derive(Clone)]
enum Base {
    Nb(fugaxml::NaiveBayes),
    Ht(fugaxml::HoeffdingTree),
}

impl Base {
    fn new(
        schema: Arc<CoreSchema>,
        name: &str,
        tree: HoeffdingTreeConfig,
    ) -> fugaxml::Result<Base> {
        match name {
            "HoeffdingTree" => fugaxml::HoeffdingTree::new(schema, tree).map(Base::Ht),
            "NaiveBayes" => Ok(Base::Nb(fugaxml::NaiveBayes::new(schema))),
            other => Err(fugaxml::Error::InvalidConfig(format!(
                "base must be \"HoeffdingTree\" or \"NaiveBayes\", not {other:?}"
            ))),
        }
    }
}

macro_rules! each_base {
    ($self:ident, $m:ident => $call:expr) => {
        match $self {
            Base::Nb($m) => $call,
            Base::Ht($m) => $call,
        }
    };
}

impl CoreClassifier for Base {
    fn schema(&self) -> &CoreSchema {
        each_base!(self, m => m.schema())
    }
    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        each_base!(self, m => m.learn(x, y, weight))
    }
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        each_base!(self, m => m.votes_into(x, out))
    }
    fn test_then_train(&mut self, x: &[f64], y: usize, weight: f64, out: &mut [f64]) -> bool {
        each_base!(self, m => m.test_then_train(x, y, weight, out))
    }
    fn reset(&mut self) {
        each_base!(self, m => m.reset())
    }
    fn model_bytes(&self) -> usize {
        each_base!(self, m => m.model_bytes())
    }
}

/// How many categories each column has (0 for a numeric one), as the transforms take them.
fn cats(schema: &CoreSchema) -> Vec<u32> {
    schema
        .kinds()
        .iter()
        .map(|kind| {
            if let FeatureKind::Categorical(n) = kind {
                *n
            } else {
                0
            }
        })
        .collect()
}

/// The default parameters of `name`, or what was built from them and `params`.
enum Built {
    Defaults(Value),
    Classifier(Box<dyn CoreClassifier>),
    Regressor(Box<dyn fugaxml::regression::Regressor>),
    Anomaly(Box<dyn CoreAnomaly>),
    Clusterer(Box<dyn fugaxml::Clusterer>),
    Detector(Box<dyn CoreDetector>),
    Transform(Box<fugaxml::transform::Transform>),
    Generator(Box<dyn Generator>),
}

/// Builds `name` (with `schema` where it needs one), or returns its defaults when `params` is None.
fn build(name: &str, schema: Option<&Arc<CoreSchema>>, params: Option<&Value>) -> Res<Built> {
    // `$defaults` is the parameter object; `$make` turns the merged one into the thing.
    macro_rules! with {
        ($defaults:expr, $variant:ident, |$p:ident| $make:expr) => {{
            let defaults = $defaults;
            match params {
                None => Ok(Built::Defaults(
                    serde_json::to_value(defaults).map_err(err)?,
                )),
                Some(given) => {
                    let $p = configure(defaults, given)?;
                    Ok(Built::$variant(Box::new($make.map_err(err)?)))
                }
            }
        }};
    }
    let schema = || {
        schema
            .cloned()
            .ok_or_else(|| err(format!("{name} needs a schema")))
    };
    match name {
        "NaiveBayes" => with!(SmoothingParams::default(), Classifier, |p| {
            fugaxml::NaiveBayes::with_smoothing(schema()?, p.smoothing)
        }),
        "HoeffdingTree" => with!(single_tree(0), Classifier, |p| {
            fugaxml::tree::HoeffdingTree::new(schema()?, p)
        }),
        "HoeffdingAdaptiveTree" => with!(single_tree(1), Classifier, |p| {
            fugaxml::HoeffdingAdaptiveTree::new(schema()?, p)
        }),
        "EFDT" => with!(EfdtParams::default(), Classifier, |p| fugaxml::Efdt::new(
            schema()?,
            p.tree,
            p.min_samples_reevaluate
        )),
        "KNN" => with!(KnnParams::default(), Classifier, |p| fugaxml::Knn::new(
            schema()?,
            p.k,
            p.window_size
        )),
        "WeightedkNN" => with!(WeightedKnnParams::default(), Classifier, |p| {
            fugaxml::WeightedKnn::new(schema()?, p.k, p.limit)
        }),
        "SAMkNN" => with!(fugaxml::SamKnnConfig::default(), Classifier, |p| {
            fugaxml::SamKnn::new(schema()?, p)
        }),
        "OnlineAdwinBagging" | "LeveragingBagging" => {
            with!(
                AdwinBaggingParams {
                    lambda: if name == "LeveragingBagging" {
                        6.0
                    } else {
                        1.0
                    },
                    ..Default::default()
                },
                Classifier,
                |p| {
                    let schema = schema()?;
                    Base::new(schema.clone(), &p.base, p.tree).and_then(|base| {
                        fugaxml::AdwinBagging::new(
                            schema,
                            base,
                            p.n_members,
                            p.lambda,
                            p.delta,
                            p.seed,
                        )
                    })
                }
            )
        }
        "OzaBoost" => with!(OzaBoostParams::default(), Classifier, |p| {
            let schema = schema()?;
            Base::new(schema.clone(), &p.base, p.tree)
                .and_then(|base| fugaxml::OzaBoost::new(schema, base, p.n_members, p.seed))
                .map(|m| m.pure_boost(p.pure_boost))
        }),
        "OnlineSmoothBoost" => with!(SmoothBoostParams::default(), Classifier, |p| {
            let schema = schema()?;
            Base::new(schema.clone(), &p.base, p.tree).and_then(|base| {
                fugaxml::OnlineSmoothBoost::new(schema, base, p.n_members, p.gamma)
            })
        }),
        "DynamicWeightedMajority" => with!(DwmParams::default(), Classifier, |p| {
            let schema = schema()?;
            Base::new(schema.clone(), &p.base, p.tree).and_then(|base| {
                fugaxml::DynamicWeightedMajority::new(
                    schema,
                    base,
                    p.period,
                    p.beta,
                    p.theta,
                    p.max_experts,
                )
            })
        }),
        "CSMOTE" => with!(CsmoteParams::default(), Classifier, |p| {
            let schema = schema()?;
            let config = fugaxml::CsmoteConfig {
                neighbors: p.neighbors,
                threshold: p.threshold,
                min_size_allowed: p.min_size_allowed,
                drift_detection: p.drift_detection,
                seed: p.seed,
            };
            Base::new(schema.clone(), &p.base, p.tree)
                .and_then(|base| fugaxml::Csmote::new(schema, base, config))
        }),
        "StochasticGradientTree" => with!(fugaxml::SgtConfig::default(), Classifier, |p| {
            fugaxml::StochasticGradientTree::new(schema()?, p)
        }),
        "StreamingGradientBoostedTrees" => {
            with!(fugaxml::SgbtConfig::classification(), Classifier, |p| {
                fugaxml::StreamingGradientBoostedTrees::new(schema()?, p)
            })
        }
        "SGDClassifier" => with!(fugaxml::LinearConfig::sgd(), Classifier, |p| {
            fugaxml::LinearClassifier::new(schema()?, p)
        }),
        "PassiveAggressiveClassifier" => {
            with!(
                fugaxml::LinearConfig::passive_aggressive(),
                Classifier,
                |p| fugaxml::LinearClassifier::new(schema()?, p)
            )
        }
        "OnlineBagging" => with!(BaggingParams::default(), Classifier, |p| {
            let schema = schema()?;
            fugaxml::tree::HoeffdingTree::new(
                schema.clone(),
                HoeffdingTreeConfig {
                    seed: p.seed,
                    ..p.tree
                },
            )
            .and_then(|base| fugaxml::OzaBag::new(schema, base, p.n_members, p.lambda, p.seed))
        }),
        "AdaptiveRandomForestClassifier" | "StreamingRandomPatches" => {
            with!(
                forest_defaults(name == "StreamingRandomPatches"),
                Classifier,
                |p| {
                    if p.n_jobs != 1 {
                        return Err(err("n_jobs must be 1: there are no threads in WebAssembly"));
                    }
                    fugaxml::AdaptiveRandomForest::new(schema()?, p)
                }
            )
        }
        "MajorityClass" => with!(
            NoParams::default(),
            Classifier,
            |_p| Ok::<_, fugaxml::Error>(fugaxml::MajorityClass::new(schema()?))
        ),
        "NoChange" => with!(
            NoParams::default(),
            Classifier,
            |_p| Ok::<_, fugaxml::Error>(fugaxml::NoChange::new(schema()?))
        ),

        "TargetMean" => with!(
            NoParams::default(),
            Regressor,
            |_p| Ok::<_, fugaxml::Error>(fugaxml::regression::TargetMean::new(schema()?))
        ),
        "FadingTargetMean" => with!(FadingParams::default(), Regressor, |p| {
            fugaxml::regression::TargetMean::fading(schema()?, p.factor)
        }),
        "regressor:NoChange" => with!(
            NoParams::default(),
            Regressor,
            |_p| Ok::<_, fugaxml::Error>(fugaxml::regression::NoChangeRegressor::new(schema()?))
        ),
        "ORTO" => with!(OrtoParams::default(), Regressor, |p| fugaxml::Orto::new(
            schema()?,
            p.tree,
            p.options
        )),
        "ARFFIMTDD" | "SOKNLBT" => with!(ArfFimtddParams::default(), Regressor, |p| {
            fugaxml::ArfFimtdd::new(schema()?, p.tree, p.subspace_size)
        }),
        "SOKNL" => with!(fugaxml::SoknlConfig::default(), Regressor, |p| {
            fugaxml::Soknl::new(schema()?, p)
        }),
        "regressor:StochasticGradientTree" => {
            with!(fugaxml::SgtConfig::default(), Regressor, |p| {
                fugaxml::SgtRegressor::new(schema()?, p)
            })
        }
        "StreamingGradientBoostedRegression" => {
            with!(fugaxml::SgbtConfig::regression(), Regressor, |p| {
                fugaxml::StreamingGradientBoostedRegression::new(schema()?, p)
            })
        }
        "ShrubsRegressor" => with!(fugaxml::ShrubsConfig::default(), Regressor, |p| {
            fugaxml::ShrubsRegressor::new(schema()?, p)
        }),
        "KNNRegressor" => with!(KnnRegressorParams::default(), Regressor, |p| {
            fugaxml::regression::KnnRegressor::new(schema()?, p.k, p.window_size, p.median)
        }),
        "SGDRegressor" => with!(
            fugaxml::regression::LinearRegressorConfig::sgd(),
            Regressor,
            |p| fugaxml::regression::LinearRegressor::new(schema()?, p)
        ),
        "PassiveAggressiveRegressor" => {
            with!(
                fugaxml::regression::LinearRegressorConfig::passive_aggressive(),
                Regressor,
                |p| fugaxml::regression::LinearRegressor::new(schema()?, p)
            )
        }
        "FIMTDD" => with!(fugaxml::FimtddConfig::default(), Regressor, |p| {
            fugaxml::Fimtdd::new(schema()?, p)
        }),
        "AdaptiveRandomForestRegressor" => {
            with!(fugaxml::ArfRegConfig::default(), Regressor, |p| {
                fugaxml::AdaptiveRandomForestRegressor::new(schema()?, p)
            })
        }

        "HalfSpaceTrees" => with!(HalfSpaceTreesParams::default(), Anomaly, |p| {
            fugaxml::HalfSpaceTrees::new(
                schema()?,
                p.window_size,
                p.n_trees,
                p.max_depth,
                p.anomaly_threshold,
                p.size_limit,
                p.seed,
            )
        }),
        "OnlineIsolationForest" => with!(OnlineIsolationForestParams::default(), Anomaly, |p| {
            fugaxml::OnlineIsolationForest::new(
                schema()?,
                p.n_trees,
                p.max_leaf_samples,
                p.adaptive,
                p.subsample,
                p.window_size,
                p.branching_factor,
                p.seed,
            )
        }),
        "RobustRandomCutForest" => with!(RrcfParams::default(), Anomaly, |p| {
            fugaxml::RobustRandomCutForest::new(schema()?, p.tree_size, p.n_trees, p.seed)
        }),

        "StreamingIsolationForest" => {
            with!(IsolationParams::default(), Anomaly, |p| {
                fugaxml::StreamingIsolationForest::new(
                    schema()?,
                    p.window_size,
                    p.n_trees,
                    p.height,
                    p.seed,
                )
            })
        }
        "IForestASD" => {
            with!(IForestAsdParams::default(), Anomaly, |p| {
                fugaxml::IForestAsd::new(
                    schema()?,
                    p.window_size,
                    p.n_trees,
                    p.sample_size,
                    p.height,
                    p.seed,
                )
            })
        }
        "AdaptiveIsolationForest" => with!(AdaptiveIsolationParams::default(), Anomaly, |p| {
            fugaxml::AdaptiveIsolationForest::new(
                schema()?,
                p.window_size,
                p.n_trees,
                p.height,
                p.m_trees,
                p.weights,
                p.seed,
            )
        }),
        "RSHash" => with!(RsHashParams::default(), Anomaly, |p| fugaxml::RsHash::new(
            schema()?,
            p.m,
            p.s,
            p.w,
            p.p,
            p.seed
        )),
        "Loda" => with!(LodaParams::default(), Anomaly, |p| fugaxml::Loda::new(
            schema()?,
            p.n_projections,
            p.window_size,
            p.max_bins,
            p.seed
        )),
        "StreamRHF" => with!(StreamRhfParams::default(), Anomaly, |p| {
            fugaxml::StreamRhf::new(schema()?, p.max_height, p.n_trees, p.window_size, p.seed)
        }),

        "Clustream" | "Clustream_with_kmeans" => {
            let k = (name == "Clustream_with_kmeans").then_some(5);
            with!(
                fugaxml::CluStreamConfig {
                    k,
                    ..Default::default()
                },
                Clusterer,
                |p| fugaxml::CluStream::new(schema()?.n_features(), p)
            )
        }
        "ClusTree" => with!(fugaxml::ClusTreeConfig::default(), Clusterer, |p| {
            fugaxml::ClusTree::new(schema()?.n_features(), p)
        }),
        "Denstream_with_dbscan" => with!(fugaxml::DenStreamConfig::default(), Clusterer, |p| {
            fugaxml::DenStream::new(schema()?.n_features(), p)
        }),

        "Imputer" => with!(
            NoParams::default(),
            Transform,
            |_p| Ok::<_, fugaxml::Error>(Transform::Imputer(transform::Imputer::new(cats(
                &*schema()?
            ))))
        ),
        "StandardScaler" => with!(
            NoParams::default(),
            Transform,
            |_p| Ok::<_, fugaxml::Error>(Transform::Scaler(transform::Scaler::new(cats(
                &*schema()?
            ))))
        ),
        "OneHotEncoder" => with!(
            NoParams::default(),
            Transform,
            |_p| Ok::<_, fugaxml::Error>(Transform::OneHot(transform::OneHot::new(cats(
                &*schema()?
            ))))
        ),
        "RobustScaler" => {
            with!(RobustParams::default(), Transform, |p| {
                transform::Robust::new(cats(&*schema()?), p.window_size, p.lower, p.upper)
                    .map(Transform::Robust)
            })
        }
        "MinMaxScaler" => with!(MinMaxParams::default(), Transform, |p| {
            transform::MinMax::new(cats(&*schema()?), p.window_size).map(Transform::MinMax)
        }),

        "RDDM" => with!(RddmParams::default(), Detector, |p| {
            fugaxml::Rddm::new(
                p.min_instances,
                p.warning_level,
                p.drift_level,
                p.max_size_concept,
                p.min_size_concept,
                p.warning_limit,
            )
        }),
        "STEPD" => with!(StepdParams::default(), Detector, |p| fugaxml::Stepd::new(
            p.window_size,
            p.alpha_drift,
            p.alpha_warning
        )),
        "GeometricMovingAverage" => with!(GmaParams::default(), Detector, |p| {
            fugaxml::GeometricMovingAverage::new(p.min_instances, p.lambda, p.alpha)
        }),
        "EWMAChart" => with!(
            EwmaParams::default(),
            Detector,
            |p| fugaxml::EwmaChart::new(p.min_instances, p.lambda)
        ),
        "SEED" => with!(SeedParams::default(), Detector, |p| fugaxml::Seed::new(
            p.delta,
            p.block_size,
            p.epsilon_prime,
            p.alpha,
            p.compress_term
        )),
        "OPTWIN" => with!(OptwinParams::default(), Detector, |p| {
            fugaxml::Optwin::new(
                p.rigor,
                p.drift_confidence,
                p.warning_confidence,
                p.w_length_max,
                p.w_length_min,
                p.minimum_noise,
            )
        }),
        "ADWIN" => with!(AdwinParams::default(), Detector, |p| {
            fugaxml::AdwinChangeDetector::new(p.delta)
        }),
        "DDM" => with!(DdmParams::default(), Detector, |p| fugaxml::Ddm::new(
            p.min_instances,
            p.warning_level,
            p.drift_level
        )),
        "EDDM" => with!(NoParams::default(), Detector, |_p| Ok::<_, fugaxml::Error>(
            fugaxml::Eddm::new()
        )),
        "PageHinkley" => with!(PageHinkleyParams::default(), Detector, |p| {
            fugaxml::PageHinkley::new(p.min_instances, p.delta, p.lambda, p.alpha)
        }),
        "CUSUM" => with!(CusumParams::default(), Detector, |p| fugaxml::Cusum::new(
            p.min_instances,
            p.delta,
            p.lambda
        )),
        "HDDMAverage" => with!(HddmAParams::default(), Detector, |p| fugaxml::HddmA::new(
            p.drift_confidence,
            p.warning_confidence,
            p.two_sided
        )),
        "HDDMWeighted" => with!(HddmWParams::default(), Detector, |p| fugaxml::HddmW::new(
            p.drift_confidence,
            p.warning_confidence,
            p.lambda,
            p.two_sided
        )),

        "SEA" => with!(SeaParams::default(), Generator, |p| generators::Sea::new(
            p.seed,
            p.function,
            p.balance,
            p.noise_percentage
        )),
        "Agrawal" => with!(AgrawalParams::default(), Generator, |p| {
            generators::Agrawal::new(p.seed, p.function, p.perturbation, p.balance)
        }),
        "HyperPlaneClassification" | "HyperPlaneRegression" => {
            with!(HyperplaneParams::default(), Generator, |p| {
                generators::Hyperplane::new(
                    p.seed,
                    name == "HyperPlaneRegression",
                    p.n_attributes,
                    p.n_drifting,
                    p.magnitude,
                    p.noise_percentage,
                    p.sigma_percentage,
                )
            })
        }
        "LED" => with!(LedParams::default(), Generator, |p| generators::Led::new(
            p.seed,
            p.noise_percentage,
            p.reduce_data,
            p.n_drifting
        )),
        "Waveform" => with!(WaveformParams::default(), Generator, |p| {
            generators::Waveform::new(p.seed, p.noise, p.n_drifting)
        }),
        "RandomRBF" => with!(RbfParams::default(), Generator, |p| {
            let drift = (p.n_drifting > 0).then_some((p.n_drifting, p.speed));
            generators::RandomRbf::new(
                p.model_seed,
                p.seed,
                p.n_classes,
                p.n_attributes,
                p.n_centroids,
                drift,
            )
        }),
        "RandomTree" => with!(RandomTreeParams::default(), Generator, |p| {
            generators::RandomTree::new(
                p.seed,
                p.tree_seed,
                p.n_classes,
                p.n_nominal,
                p.n_numeric,
                p.n_values,
                p.max_depth,
                p.first_leaf_level,
                p.leaf_fraction,
            )
        }),
        "STAGGER" => with!(FunctionParams::default(), Generator, |p| {
            generators::Stagger::new(p.seed, p.function, p.balance)
        }),
        "Sine" => with!(SineParams::default(), Generator, |p| generators::Sine::new(
            p.seed,
            p.function,
            p.suppress_irrelevant,
            p.balance
        )),
        "Mixed" => with!(FunctionParams::default(), Generator, |p| {
            generators::Mixed::new(p.seed, p.function, p.balance)
        }),
        _ => Err(err(format!("unknown name {name:?}; see catalog()"))),
    }
}

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
export type ClassifierName = "NaiveBayes" | "HoeffdingTree" | "HoeffdingAdaptiveTree" | "EFDT" | "KNN" | "WeightedkNN" | "SAMkNN" | "SGDClassifier"
    | "PassiveAggressiveClassifier" | "OnlineBagging" | "OnlineAdwinBagging" | "LeveragingBagging" | "OzaBoost" | "OnlineSmoothBoost"
    | "DynamicWeightedMajority" | "AdaptiveRandomForestClassifier" | "StreamingRandomPatches" | "StochasticGradientTree"
    | "StreamingGradientBoostedTrees" | "CSMOTE" | "MajorityClass" | "NoChange";
export type RegressorName = "TargetMean" | "FadingTargetMean" | "NoChange" | "KNNRegressor" | "SGDRegressor" | "PassiveAggressiveRegressor" | "FIMTDD" | "ORTO"
    | "ARFFIMTDD" | "SOKNLBT" | "AdaptiveRandomForestRegressor" | "SOKNL" | "StochasticGradientTree" | "StreamingGradientBoostedRegression"
    | "ShrubsRegressor";
export type AnomalyDetectorName = "HalfSpaceTrees" | "OnlineIsolationForest" | "StreamingIsolationForest" | "IForestASD" | "AdaptiveIsolationForest"
    | "RobustRandomCutForest" | "RSHash" | "Loda" | "StreamRHF";
export type ClustererName = "Clustream" | "Clustream_with_kmeans" | "ClusTree" | "Denstream_with_dbscan";
export type DriftDetectorName = "ADWIN" | "DDM" | "EDDM" | "RDDM" | "STEPD" | "PageHinkley" | "CUSUM" | "GeometricMovingAverage" | "EWMAChart" | "HDDMAverage"
    | "HDDMWeighted" | "SEED" | "OPTWIN";
export type TransformName = "Imputer" | "StandardScaler" | "RobustScaler" | "MinMaxScaler" | "OneHotEncoder";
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
    clusterers: ClustererName[];
    driftDetectors: DriftDetectorName[];
    transforms: TransformName[];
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
/** `auc`: the area under the ROC curve of the scores, 0 to 1; `anomalies`: instances of the anomalous class. */
export interface AnomalyMetrics { instances: number; anomalies: number; auc: number | null }
/**
 * `ssq`: mean squared distance from an instance to the nearest micro-cluster, each window measured against the
 * clusters at its end. `purity`: share of the instances whose class is the most frequent one of their cluster,
 * in percent; null for a stream without classes.
 */
export interface ClusteringMetrics { instances: number; microClusters: number; macroClusters: number | null; ssq: number | null; purity: number | null }
/** One centre (a row of `centers`), radius and weight for each cluster. */
export interface Clusters { centers: number[][]; radii: number[]; weights: number[] }
"#;

/// The version of the library.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// The names that can be built: `classifiers`, `regressors`, `anomalyDetectors`, `clusterers`, `driftDetectors`, `transforms`, `generators`.
#[wasm_bindgen(unchecked_return_type = "Catalog")]
pub fn catalog() -> Res<JsValue> {
    to_js(
        &json!({"classifiers": CLASSIFIERS, "regressors": REGRESSORS, "anomalyDetectors": ANOMALY, "clusterers": CLUSTERERS, "driftDetectors": DETECTORS,
                   "transforms": TRANSFORMS, "generators": GENERATORS}),
    )
}

/// The parameters of a name of `catalog()` with their default values. `NoChange` and `StochasticGradientTree` are
/// a classifier and a regressor: both have the same parameters.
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
    fn build(
        features: Vec<String>,
        categories: Vec<Vec<String>>,
        classes: Option<Vec<String>>,
    ) -> Res<Schema> {
        let kinds = categories
            .iter()
            .map(|c| {
                if c.is_empty() {
                    FeatureKind::Numeric
                } else {
                    FeatureKind::Categorical(c.len() as u32)
                }
            })
            .collect();
        let core = match &classes {
            Some(names) => CoreSchema::new(kinds, names.len()),
            None => CoreSchema::regression(kinds),
        };
        Ok(Schema {
            core: Arc::new(core.map_err(err)?),
            features,
            categories,
            classes,
        })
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
            Full {
                name: String,
                #[serde(default)]
                categories: Vec<String>,
            },
        }
        let columns: Vec<Column> = serde_json::from_value(given(features)?)
            .map_err(|_| err("features: an array of names or of {name, categories}"))?;
        Ok(columns
            .into_iter()
            .map(|c| match c {
                Column::Name(name) => (name, Vec::new()),
                Column::Full { name, categories } => (name, categories),
            })
            .unzip())
    }
}

#[wasm_bindgen]
impl Schema {
    /// A classification schema. `features`: an array of names (numeric
    /// columns) or of `{name, categories}` (nominal ones); `classes`: the
    /// class labels.
    pub fn classification(
        #[wasm_bindgen(unchecked_param_type = "Feature[]")] features: JsValue,
        classes: Vec<String>,
    ) -> Res<Schema> {
        let (names, categories) = Schema::columns(&features)?;
        Schema::build(names, categories, Some(classes))
    }

    /// A regression schema (the target is a number).
    pub fn regression(
        #[wasm_bindgen(unchecked_param_type = "Feature[]")] features: JsValue,
    ) -> Res<Schema> {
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
        self.categories
            .get(index)
            .cloned()
            .ok_or_else(|| err(format!("there is no feature {index}")))
    }

    /// A row of numbers and category names as the numbers a learner takes:
    /// a category becomes its index; null, undefined, an empty string and a
    /// category the schema does not declare become NaN (a missing value).
    pub fn encode(
        &self,
        #[wasm_bindgen(unchecked_param_type = "(number | string | null | undefined)[]")] row: Vec<
            JsValue,
        >,
    ) -> Res<Vec<f64>> {
        if row.len() != self.features.len() {
            return Err(err(format!(
                "a row has {} values; the schema has {} features",
                row.len(),
                self.features.len()
            )));
        }
        Ok(row
            .iter()
            .zip(&self.categories)
            .map(|(value, categories)| encode_cell(value, categories))
            .collect())
    }

    /// The index of a class label, or of a number given as the index.
    #[wasm_bindgen(js_name = classIndex)]
    pub fn class_index(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string | number")] label: JsValue,
    ) -> Res<usize> {
        let classes = self
            .classes
            .as_ref()
            .ok_or_else(|| err("a regression schema has no classes"))?;
        let text = label
            .as_string()
            .or_else(|| label.as_f64().map(|v| v.to_string()))
            .ok_or_else(|| err("a class is a string or a number"))?;
        classes.iter().position(|c| *c == text).ok_or_else(|| {
            err(format!(
                "{text:?} is not a class of the schema: {classes:?}"
            ))
        })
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
    let text = value
        .as_string()
        .or_else(|| value.as_f64().map(|v| v.to_string()));
    text.and_then(|t| categories.iter().position(|c| *c == t.trim()))
        .map_or(f64::NAN, |i| i as f64)
}

fn check_row(schema: &CoreSchema, x: &[f64]) -> Res<()> {
    if x.len() != schema.n_features() {
        return Err(err(format!(
            "an instance has {} values; the schema has {} features",
            x.len(),
            schema.n_features()
        )));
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
            return Err(err(format!(
                "{name:?} is not a classifier; classifiers: {CLASSIFIERS:?}"
            )));
        }
        match build(
            name,
            Some(&schema.core),
            Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?),
        )? {
            Built::Classifier(model) => Ok(Classifier {
                name: name.into(),
                model,
            }),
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
            return Err(err(format!(
                "{name:?} is not a regressor; regressors: {REGRESSORS:?}"
            )));
        }
        let key = if CLASSIFIERS.contains(&name) {
            format!("{REGRESSOR}{name}")
        } else {
            name.to_string()
        };
        match build(
            &key,
            Some(&schema.core),
            Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?),
        )? {
            Built::Regressor(model) => Ok(Regressor {
                name: name.into(),
                model,
            }),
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
            return Err(err(format!(
                "{name:?} is not an anomaly detector; anomaly detectors: {ANOMALY:?}"
            )));
        }
        match build(
            name,
            Some(&schema.core),
            Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?),
        )? {
            Built::Anomaly(model) => Ok(AnomalyDetector {
                name: name.into(),
                model,
            }),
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

/// An online clusterer of instances without labels. `new Clusterer(name, schema, params)`;
/// the target of the schema is not used, and a nominal feature counts as the number of its category.
#[wasm_bindgen]
pub struct Clusterer {
    name: String,
    model: Box<dyn fugaxml::Clusterer>,
}

fn clusters(clustering: &fugaxml::Clustering) -> Res<JsValue> {
    to_js(&serde_json::to_value(clustering).map_err(err)?)
}

#[wasm_bindgen]
impl Clusterer {
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "ClustererName")] name: &str,
        schema: &Schema,
        #[wasm_bindgen(unchecked_optional_param_type = "Params")] params: Option<js_sys::Object>,
    ) -> Res<Clusterer> {
        if !CLUSTERERS.contains(&name) {
            return Err(err(format!(
                "{name:?} is not a clusterer; clusterers: {CLUSTERERS:?}"
            )));
        }
        match build(
            name,
            Some(&schema.core),
            Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?),
        )? {
            Built::Clusterer(model) => Ok(Clusterer {
                name: name.into(),
                model,
            }),
            _ => unreachable!(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    /// Learns one instance; every value must be a finite number.
    pub fn learn(&mut self, x: &[f64]) -> Res<()> {
        if x.len() != self.model.n_features() {
            return Err(err(format!(
                "an instance has {} values; the clusterer was built for {}",
                x.len(),
                self.model.n_features()
            )));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(err("a clusterer takes finite numbers only"));
        }
        self.model.learn(x);
        Ok(())
    }

    /// The micro-clusters now: empty until the algorithm has seen enough instances.
    #[wasm_bindgen(js_name = microClusters, unchecked_return_type = "Clusters")]
    pub fn micro_clusters(&self) -> Res<JsValue> {
        clusters(&self.model.micro_clusters())
    }

    /// The clusters of the offline step over the micro-clusters; undefined for an algorithm without one.
    #[wasm_bindgen(js_name = macroClusters, unchecked_return_type = "Clusters | undefined")]
    pub fn macro_clusters(&self) -> Res<JsValue> {
        self.model
            .macro_clusters()
            .map_or(Ok(JsValue::UNDEFINED), |c| clusters(&c))
    }

    /// Instances learned.
    #[wasm_bindgen(getter)]
    pub fn instances(&self) -> f64 {
        self.model.n_seen() as f64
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
            return Err(err(format!(
                "{name:?} is not a drift detector; drift detectors: {DETECTORS:?}"
            )));
        }
        match build(
            name,
            None,
            Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?),
        )? {
            Built::Detector(detector) => Ok(DriftDetector {
                name: name.into(),
                detector,
            }),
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
    Drift {
        before: Box<Source>,
        after: Box<Source>,
        position: f64,
        width: f64,
        seed: u64,
        rng: fugaxml::rng::Rng,
        drawn: u64,
    },
    /// Rows in memory, row after row.
    Rows {
        x: Vec<f64>,
        y: Vec<f64>,
        n_features: usize,
        at: usize,
    },
    /// A stream seen through a transform, which learns from each row before it changes it.
    Transformed {
        inner: Box<Source>,
        transform: Transform,
        fresh: Transform,
        row: Vec<f64>,
    },
    /// A stream of which the instances of one class are kept only with probability `keep`.
    Rare {
        inner: Box<Source>,
        class: f64,
        keep: f64,
        seed: u64,
        rng: fugaxml::rng::Rng,
    },
}

impl Source {
    /// The next instance into `x`; None at the end of rows in memory.
    fn next_into(&mut self, x: &mut [f64]) -> Option<f64> {
        match self {
            Source::Generator(generator) => Some(generator.next_into(x)),
            Source::Drift {
                before,
                after,
                position,
                width,
                rng,
                drawn,
                ..
            } => {
                *drawn += 1;
                let z = *drawn as f64 - *position;
                // MOA's ConceptDriftStream: a sigmoid of slope 4/width at `position`; a width of 0 is a step.
                let new = if *width > 0.0 {
                    rng.next_f64() < 1.0 / (1.0 + (-4.0 * z / *width).exp())
                } else {
                    z > 0.0
                };
                if new {
                    after.next_into(x)
                } else {
                    before.next_into(x)
                }
            }
            Source::Rows {
                x: rows,
                y,
                n_features,
                at,
            } => {
                let target = *y.get(*at)?;
                x.copy_from_slice(&rows[*at * *n_features..(*at + 1) * *n_features]);
                *at += 1;
                Some(target)
            }
            Source::Transformed {
                inner,
                transform,
                row,
                ..
            } => {
                let target = inner.next_into(row)?;
                x.copy_from_slice(
                    &transform
                        .update(row)
                        .expect("the row has the columns the transform was built for"),
                );
                Some(target)
            }
            Source::Rare {
                inner,
                class,
                keep,
                rng,
                ..
            } => loop {
                let target = inner.next_into(x)?;
                if target != *class || rng.next_f64() < *keep {
                    return Some(target);
                }
            },
        }
    }

    fn restart(&mut self) {
        match self {
            Source::Generator(generator) => generator.restart(),
            Source::Drift {
                before,
                after,
                seed,
                rng,
                drawn,
                ..
            } => {
                before.restart();
                after.restart();
                *rng = fugaxml::rng::Rng::new(*seed);
                *drawn = 0;
            }
            Source::Rows { at, .. } => *at = 0,
            Source::Transformed {
                inner,
                transform,
                fresh,
                ..
            } => {
                inner.restart();
                *transform = fresh.clone();
            }
            Source::Rare {
                inner, seed, rng, ..
            } => {
                inner.restart();
                *rng = fugaxml::rng::Rng::new(*seed);
            }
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
        Stream {
            schema,
            source,
            row,
        }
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
            return Err(err(format!(
                "{name:?} is not a generator; generators: {GENERATORS:?}"
            )));
        }
        match build(
            name,
            None,
            Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?),
        )? {
            Built::Generator(generator) => Ok(Stream::over(
                Schema::from_header(generator.header())?,
                Source::Generator(generator),
            )),
            _ => unreachable!(),
        }
    }

    /// `before` until around instance `position`, then `after`: instance
    /// `t` comes from `after` with probability `1 / (1 + exp(-4 (t - position) / width))`.
    /// A `width` of 0 changes at once. Both streams are consumed: they
    /// cannot be used afterwards. They must have the same columns.
    pub fn drift(
        before: Stream,
        after: Stream,
        position: f64,
        width: f64,
        seed: Option<f64>,
    ) -> Res<Stream> {
        if before.schema.features.len() != after.schema.features.len()
            || before.schema.core.kinds() != after.schema.core.kinds()
            || before.schema.classes.as_ref().map(Vec::len)
                != after.schema.classes.as_ref().map(Vec::len)
        {
            return Err(err("the two streams of a drift must have the same features and the same number of classes"));
        }
        if !(position >= 0.0 && width >= 0.0) {
            return Err(err("position and width must be 0 or more"));
        }
        let seed = seed.unwrap_or(1.0) as u64;
        let source = Source::Drift {
            before: Box::new(before.source),
            after: Box::new(after.source),
            position,
            width,
            seed,
            rng: fugaxml::rng::Rng::new(seed),
            drawn: 0,
        };
        Ok(Stream::over(before.schema, source))
    }

    /// `stream` seen through a transform (a name of `catalog().transforms`):
    /// each row updates the transform and comes out changed, so a learner
    /// predicts and learns from the same representation. `OneHotEncoder`
    /// changes the columns (`column=category`, all numeric): build the
    /// learner with the `schema` of the new stream. The stream given is
    /// consumed; call it again on the result for a second transform.
    pub fn transformed(
        stream: Stream,
        #[wasm_bindgen(unchecked_param_type = "TransformName")] name: &str,
        #[wasm_bindgen(unchecked_optional_param_type = "Params")] params: Option<js_sys::Object>,
    ) -> Res<Stream> {
        if !TRANSFORMS.contains(&name) {
            return Err(err(format!(
                "{name:?} is not a transform; transforms: {TRANSFORMS:?}"
            )));
        }
        let Built::Transform(transform) = build(
            name,
            Some(&stream.schema.core),
            Some(&given(&params.map_or(JsValue::UNDEFINED, JsValue::from))?),
        )?
        else {
            unreachable!()
        };
        let schema = if name == "OneHotEncoder" {
            let names = stream
                .schema
                .features
                .iter()
                .zip(&stream.schema.categories)
                .flat_map(|(feature, categories)| {
                    if categories.is_empty() {
                        vec![feature.clone()]
                    } else {
                        categories
                            .iter()
                            .map(|c| format!("{feature}={c}"))
                            .collect()
                    }
                })
                .collect::<Vec<_>>();
            Schema::build(
                names.clone(),
                vec![Vec::new(); names.len()],
                stream.schema.classes.clone(),
            )?
        } else {
            stream.schema.clone()
        };
        let row = vec![0.0; stream.schema.features.len()];
        Ok(Stream::over(
            schema,
            Source::Transformed {
                inner: Box::new(stream.source),
                fresh: (*transform).clone(),
                transform: *transform,
                row,
            },
        ))
    }

    /// `stream` with one class made rare: an instance of the class with
    /// index `classIndex` is kept with probability `keep`, the others
    /// always. For anomaly detection on a stream with classes. The stream
    /// given is consumed.
    pub fn rare(stream: Stream, class_index: usize, keep: f64, seed: Option<f64>) -> Res<Stream> {
        let classes = stream.schema.classes.as_ref().map_or(0, Vec::len);
        if class_index >= classes {
            return Err(err(format!(
                "there is no class {class_index}: the stream has {classes} classes"
            )));
        }
        if !(keep > 0.0 && keep <= 1.0) {
            return Err(err("keep must be above 0 and at most 1"));
        }
        let seed = seed.unwrap_or(1.0) as u64;
        let source = Source::Rare {
            inner: Box::new(stream.source),
            class: class_index as f64,
            keep,
            seed,
            rng: fugaxml::rng::Rng::new(seed),
        };
        Ok(Stream::over(stream.schema, source))
    }

    /// A stream over rows of your own, already as numbers (see
    /// `Schema.encode`): `x` holds the rows one after another, `y` the class
    /// index or the target of each.
    #[wasm_bindgen(js_name = fromArrays)]
    pub fn from_arrays(schema: &Schema, x: Vec<f64>, y: Vec<f64>) -> Res<Stream> {
        let n_features = schema.features.len();
        if n_features == 0 || x.len() != y.len() * n_features {
            return Err(err(format!(
                "x has {} values and y {}: x must hold {} values for each row",
                x.len(),
                y.len(),
                n_features
            )));
        }
        schema.core.validate_features(&x).map_err(err)?;
        match &schema.classes {
            Some(classes) => {
                if let Some(bad) = y
                    .iter()
                    .find(|v| !(v.fract() == 0.0 && **v >= 0.0 && (**v as usize) < classes.len()))
                {
                    return Err(err(format!(
                        "{bad} is not the index of a class (0 to {})",
                        classes.len() - 1
                    )));
                }
            }
            None => {
                if y.iter().any(|v| !v.is_finite()) {
                    return Err(err("the targets must be finite numbers"));
                }
            }
        }
        Ok(Stream::over(
            schema.clone(),
            Source::Rows {
                x,
                y,
                n_features,
                at: 0,
            },
        ))
    }

    /// A stream over the text of a CSV file with a header line. The target
    /// is the column named `target` (the last one if not given). A column
    /// is numeric when every value of it is a number or empty; otherwise it
    /// is nominal, with its values sorted as categories. A target that is
    /// not numeric, or `classification: true`, makes it a classification
    /// stream. Empty values and `?` are missing values in a feature; a row
    /// without target is an error.
    #[wasm_bindgen(js_name = fromCsv)]
    pub fn from_csv(
        text: &str,
        target: Option<String>,
        classification: Option<bool>,
        delimiter: Option<String>,
    ) -> Res<Stream> {
        let delimiter = delimiter
            .as_deref()
            .unwrap_or(",")
            .chars()
            .next()
            .ok_or_else(|| err("the delimiter is one character"))?;
        let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
        let header = split_csv(
            lines.next().ok_or_else(|| err("the text is empty"))?,
            delimiter,
        );
        let rows: Vec<Vec<String>> = lines.map(|line| split_csv(line, delimiter)).collect();
        if let Some((i, row)) = rows
            .iter()
            .enumerate()
            .find(|(_, row)| row.len() != header.len())
        {
            return Err(err(format!(
                "row {} has {} values; the header has {}",
                i + 2,
                row.len(),
                header.len()
            )));
        }
        let target = match target {
            Some(name) => header
                .iter()
                .position(|h| *h == name)
                .ok_or_else(|| err(format!("there is no column {name:?}; columns: {header:?}")))?,
            None => header.len() - 1,
        };
        let missing = |v: &str| v.is_empty() || v == "?";
        let numeric = |c: usize| {
            rows.iter()
                .all(|row| missing(&row[c]) || row[c].parse::<f64>().is_ok_and(f64::is_finite))
        };
        let distinct = |c: usize| {
            let mut values: Vec<String> = rows
                .iter()
                .map(|row| row[c].clone())
                .filter(|v| !missing(v))
                .collect();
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
                values.sort_by(|a, b| {
                    a.parse::<f64>()
                        .unwrap_or(0.0)
                        .total_cmp(&b.parse::<f64>().unwrap_or(0.0))
                }); // 2 before 10
            }
            values
        });
        let columns: Vec<usize> = (0..header.len()).filter(|c| *c != target).collect();
        let categories: Vec<Vec<String>> = columns
            .iter()
            .map(|&c| if numeric(c) { Vec::new() } else { distinct(c) })
            .collect();
        let mut x = Vec::with_capacity(rows.len() * columns.len());
        for row in &rows {
            for (&c, values) in columns.iter().zip(&categories) {
                x.push(if missing(&row[c]) {
                    f64::NAN
                } else if values.is_empty() {
                    row[c].parse().unwrap_or(f64::NAN)
                } else {
                    values
                        .iter()
                        .position(|v| *v == row[c])
                        .map_or(f64::NAN, |i| i as f64)
                });
            }
        }
        let y: Vec<f64> = rows
            .iter()
            .map(|row| match &classes {
                Some(values) => values.iter().position(|v| *v == row[target]).unwrap_or(0) as f64,
                None => row[target].parse().unwrap_or(f64::NAN),
            })
            .collect();
        let schema = Schema::build(
            columns.iter().map(|&c| header[c].clone()).collect(),
            categories,
            classes,
        )?;
        let n_features = columns.len();
        if n_features == 0 {
            return Err(err(
                "the file needs at least one feature column and the target",
            ));
        }
        Ok(Stream::over(
            schema,
            Source::Rows {
                x,
                y,
                n_features,
                at: 0,
            },
        ))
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
        let set = |key: &str, value: JsValue| {
            js_sys::Reflect::set(&out, &key.into(), &value)
                .map_err(|_| err("cannot build the result"))
        };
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
    let (mut fields, mut field, mut quoted, mut chars) =
        (Vec::new(), String::new(), false, line.chars().peekable());
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            c if c == delimiter && !quoted => {
                fields.push(std::mem::take(&mut field).trim().to_string())
            }
            c => field.push(c),
        }
    }
    fields.push(field.trim().to_string());
    fields
}

// -- prequential evaluation ----------------------------------------------------------------------------------

enum Learner {
    Classifier(Box<dyn CoreClassifier>, fugaxml::Metrics, fugaxml::Metrics),
    Regressor(
        Box<dyn fugaxml::regression::Regressor>,
        fugaxml::regression::RegressionMetrics,
        fugaxml::regression::RegressionMetrics,
    ),
    /// The detector, the class that is the anomaly, and every score with whether its instance was one.
    Anomaly {
        model: Box<dyn CoreAnomaly>,
        class: f64,
        scores: Vec<f64>,
        labels: Vec<u32>,
    },
    /// The clusterer; the rows and classes of the window that is open; the sums over the windows measured.
    Clusterer {
        model: Box<dyn fugaxml::Clusterer>,
        rows: Vec<f64>,
        classes: Vec<usize>,
        measured: f64,
        squared: f64,
        pure: f64,
    },
}

/// Of `rows` against the centres: the sum of squared distances to the nearest one, and how many rows have the most frequent class of their cluster.
fn against(centers: &[Vec<f64>], rows: &[f64], classes: &[usize], n_classes: usize) -> (f64, f64) {
    let width = centers[0].len();
    let mut counts = vec![0.0; centers.len() * n_classes.max(1)];
    let mut squared = 0.0;
    for (i, row) in rows.chunks_exact(width).enumerate() {
        let distance = |center: &Vec<f64>| {
            row.iter()
                .zip(center)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
        };
        let (nearest, d) =
            centers
                .iter()
                .map(distance)
                .enumerate()
                .fold(
                    (0, f64::INFINITY),
                    |best, (c, d)| if d < best.1 { (c, d) } else { best },
                );
        squared += d;
        if n_classes > 0 {
            counts[nearest * n_classes + classes[i]] += 1.0;
        }
    }
    let pure = if n_classes > 0 {
        counts
            .chunks_exact(n_classes)
            .map(|c| c.iter().fold(0.0, |a: f64, b| a.max(*b)))
            .sum()
    } else {
        0.0
    };
    (squared, pure)
}

/// Test-then-train over a stream, a slice at a time: each instance is
/// predicted, scored, and then learned. Call `run(n)` again and again; in
/// between, a page can draw `metrics()` and `windows()`.
///
/// `Prequential.classification(stream, classifier, windowSize, detector)`,
/// `.regression(stream, regressor, windowSize)`, `.anomaly(stream, detector,
/// windowSize, anomalyClass)` and `.clustering(stream, clusterer,
/// windowSize)`: the stream and the learner are consumed. With a drift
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
    pub fn classification(
        stream: Stream,
        classifier: Classifier,
        window_size: Option<usize>,
        detector: Option<DriftDetector>,
    ) -> Res<Prequential> {
        let (ours, theirs) = (&stream.schema.core, classifier.model.schema());
        if ours.kinds() != theirs.kinds()
            || ours.n_classes() != theirs.n_classes()
            || stream.schema.is_regression()
        {
            return Err(err(
                "the classifier was built for another schema than the stream's",
            ));
        }
        let k = ours.n_classes();
        let learner = Learner::Classifier(
            classifier.model,
            fugaxml::Metrics::new(k),
            fugaxml::Metrics::new(k),
        );
        Prequential::over(stream, learner, window_size, detector, k)
    }

    /// Evaluates a regressor.
    pub fn regression(
        stream: Stream,
        regressor: Regressor,
        window_size: Option<usize>,
    ) -> Res<Prequential> {
        if stream.schema.core.kinds() != regressor.model.schema().kinds()
            || !stream.schema.is_regression()
        {
            return Err(err(
                "the regressor was built for another schema than the stream's",
            ));
        }
        let metrics = fugaxml::regression::RegressionMetrics::new;
        Prequential::over(
            stream,
            Learner::Regressor(regressor.model, metrics(), metrics()),
            window_size,
            None,
            0,
        )
    }

    /// Evaluates an anomaly detector on a stream with classes: each
    /// instance is scored and then learned, and the scores are compared
    /// with whether the instance was of the class `anomalyClass` (its
    /// index; the last class by default). The labels are never shown to the
    /// detector. Every score is kept until the end, 12 bytes an instance.
    pub fn anomaly(
        stream: Stream,
        detector: AnomalyDetector,
        window_size: Option<usize>,
        anomaly_class: Option<usize>,
    ) -> Res<Prequential> {
        let classes = stream.schema.classes.as_ref().map_or(0, Vec::len);
        if classes == 0 {
            return Err(err("an anomaly detector is evaluated on a stream with classes: one of them is the anomaly"));
        }
        let class = anomaly_class.unwrap_or(classes - 1);
        if class >= classes {
            return Err(err(format!(
                "there is no class {class}: the stream has {classes} classes"
            )));
        }
        if stream.schema.core.kinds() != detector.model.schema().kinds() {
            return Err(err(
                "the detector was built for another schema than the stream's",
            ));
        }
        Prequential::over(
            stream,
            Learner::Anomaly {
                model: detector.model,
                class: class as f64,
                scores: Vec::new(),
                labels: Vec::new(),
            },
            window_size,
            None,
            0,
        )
    }

    /// Evaluates a clusterer: each window of instances is learned, and then
    /// measured against the micro-clusters at its end (`metrics()`). An
    /// instance with a missing value is neither learned nor measured.
    pub fn clustering(
        stream: Stream,
        clusterer: Clusterer,
        window_size: Option<usize>,
    ) -> Res<Prequential> {
        if stream.schema.features.len() != clusterer.model.n_features() {
            return Err(err(
                "the clusterer was built for another schema than the stream's",
            ));
        }
        let learner = Learner::Clusterer {
            model: clusterer.model,
            rows: Vec::new(),
            classes: Vec::new(),
            measured: 0.0,
            squared: 0.0,
            pure: 0.0,
        };
        Prequential::over(stream, learner, window_size, None, 0)
    }

    /// Processes up to `n` instances and returns how many it did: fewer
    /// than `n` (0 in the end) when the stream has no more.
    pub fn run(&mut self, n: usize) -> usize {
        let mut done = 0;
        while done < n {
            let Some(target) = self.stream.source.next_into(&mut self.stream.row) else {
                break;
            };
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
                Learner::Anomaly {
                    model,
                    class,
                    scores,
                    labels,
                } => {
                    scores.push(model.score_then_learn(x));
                    labels.push((target == *class) as u32);
                }
                Learner::Clusterer {
                    model,
                    rows,
                    classes,
                    ..
                } => {
                    if x.iter().all(|v| v.is_finite()) {
                        model.learn(x);
                        rows.extend_from_slice(x);
                        classes.push(target as usize);
                    }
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
                    Learner::Anomaly { scores, labels, .. } => {
                        let from = scores.len() - self.window_size;
                        let anomalies = labels[from..].iter().sum::<u32>() as usize;
                        // Without both kinds of instance in the window there is no curve.
                        self.windows
                            .push(if anomalies == 0 || anomalies == self.window_size {
                                f64::NAN
                            } else {
                                fugaxml::anomaly::auc(&scores[from..], &labels[from..])
                            });
                    }
                    Learner::Clusterer {
                        model,
                        rows,
                        classes,
                        measured,
                        squared,
                        pure,
                    } => {
                        let centers = model.micro_clusters().centers;
                        if centers.is_empty() || classes.is_empty() {
                            self.windows.push(f64::NAN);
                        } else {
                            let (s, p) = against(
                                &centers,
                                rows,
                                classes,
                                self.stream.schema.classes.as_ref().map_or(0, Vec::len),
                            );
                            self.windows.push(s / classes.len() as f64);
                            *measured += classes.len() as f64;
                            *squared += s;
                            *pure += p;
                        }
                        rows.clear();
                        classes.clear();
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
    /// `mae`, `rmse`, `r2`. Anomaly detection: `auc` (0 to 1) and
    /// `anomalies`. Clustering: `microClusters`, `macroClusters`, `ssq` and
    /// `purity` over the windows completed. A metric that is not defined
    /// yet is null.
    #[wasm_bindgen(
        unchecked_return_type = "ClassificationMetrics | RegressionMetrics | AnomalyMetrics | ClusteringMetrics"
    )]
    pub fn metrics(&self) -> Res<JsValue> {
        to_js(&match &self.learner {
            Learner::Classifier(_, total, _) => json!({
                "instances": total.n(), "accuracy": percent(total.accuracy()), "kappa": percent(total.kappa()), "kappaTemporal": percent(total.kappa_temporal()),
                "kappaM": percent(total.kappa_m()), "macroF1": percent(total.macro_f1()), "macroPrecision": percent(total.macro_precision()),
                "macroRecall": percent(total.macro_recall()),
            }),
            Learner::Regressor(_, total, _) => {
                json!({"instances": total.instances(), "mae": finite(total.mae()), "rmse": finite(total.rmse()), "r2": finite(total.r2())})
            }
            Learner::Anomaly { scores, labels, .. } => {
                let anomalies = labels.iter().sum::<u32>() as usize;
                let auc = if anomalies == 0 || anomalies == labels.len() {
                    f64::NAN
                } else {
                    fugaxml::anomaly::auc(scores, labels)
                };
                json!({"instances": self.seen, "anomalies": anomalies, "auc": finite(auc)})
            }
            Learner::Clusterer {
                model,
                measured,
                squared,
                pure,
                ..
            } => json!({
                "instances": self.seen, "microClusters": model.micro_clusters().len(), "macroClusters": model.macro_clusters().map(|c| c.len()),
                "ssq": finite(squared / measured), "purity": if self.stream.schema.classes.is_some() { percent(pure / measured) } else { Value::Null },
            }),
        })
    }

    /// One value for each window of `windowSize` instances completed: the
    /// accuracy in percent (classification), the RMSE (regression), the AUC
    /// (anomaly detection) or the mean squared distance to the nearest
    /// micro-cluster (clustering) inside it; NaN where it is not defined.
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
            Learner::Anomaly { model, .. } => model.model_bytes(),
            Learner::Clusterer { model, .. } => model.model_bytes(),
        }
    }
}

impl Prequential {
    fn over(
        stream: Stream,
        learner: Learner,
        window_size: Option<usize>,
        detector: Option<DriftDetector>,
        classes: usize,
    ) -> Res<Prequential> {
        let window_size = window_size.unwrap_or(1000);
        if window_size == 0 {
            return Err(err("windowSize must be at least 1"));
        }
        Ok(Prequential {
            stream,
            learner,
            window_size,
            windows: Vec::new(),
            seen: 0,
            detector: detector.map(|d| d.detector),
            drifts: Vec::new(),
            proba: vec![0.0; classes],
        })
    }
}

/// NaN (a metric that is not defined yet) as null, which JSON can carry.
fn finite(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

fn percent(fraction: f64) -> Value {
    finite(100.0 * fraction)
}

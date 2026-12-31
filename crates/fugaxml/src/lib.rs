//! # fugaxml
//!
//! Online (streaming) machine learning with a small, allocation-free hot path.
//!
//! | Component | Type |
//! |---|---|
//! | Incremental Naive Bayes | [`NaiveBayes`] |
//! | Hoeffding Tree / VFDT | [`HoeffdingTree`] |
//! | ADWIN drift detector | [`Adwin`], [`AdwinChangeDetector`] |
//! | Online Bagging | [`OzaBag`] |
//! | Adaptive Random Forest | [`AdaptiveRandomForest`] |
//! | Bagging with ADWIN, Leveraging Bagging | [`AdwinBagging`] |
//! | Online boosting | [`OzaBoost`] |
//! | Sliding-window kNN | [`Knn`] |
//! | Age-weighted kNN (Bahri 2022) | [`WeightedKnn`] |
//! | Self-adjusting memory kNN | [`SamKnn`] |
//! | C-SMOTE (imbalanced streams) | [`Csmote`] |
//! | Baselines | [`MajorityClass`], [`NoChange`] |
//! | DDM, EDDM, Page-Hinkley, CUSUM, HDDM-A | [`Ddm`], [`Eddm`], [`PageHinkley`], [`Cusum`], [`HddmA`] |
//! | Stream clustering: CluStream, DenStream, ClusTree | [`CluStream`], [`DenStream`], [`ClusTree`] |
//! | Prequential evaluation | [`PrequentialEvaluator`] |
//!
//! Algorithms are implemented from their published papers; design decisions
//! and measured comparisons are listed in `docs/DECISIONS.md`.
//!
//! ```
//! use std::sync::Arc;
//! use fugaxml::{Classifier, HoeffdingTree, HoeffdingTreeConfig, PrequentialEvaluator};
//!
//! let data = fugaxml::data::sea(5_000, 2_500, 0.0, 42);
//! let schema = Arc::new(data.schema.clone());
//! let mut tree = HoeffdingTree::new(schema, HoeffdingTreeConfig::default()).unwrap();
//! let mut eval = PrequentialEvaluator::new(2, 1_000);
//! eval.process(&mut tree, &data.x, &data.y, None).unwrap();
//! assert!(eval.cumulative().accuracy() > 0.8);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod alerts;
pub mod anomaly;
pub mod arf_reg;
pub mod automl;
pub mod automl_adaptive;
pub mod automl_reg;
pub mod soknl;
pub mod cart;
pub mod shrubs;
pub mod baseline;
pub mod classifier;
pub mod cluster;
pub mod clustree;
pub mod csmote;
pub mod data;
pub mod denstream;
pub mod detectors;
pub mod drift;
pub mod efdt;
pub mod generators;
pub mod ensemble;
pub mod error;
pub mod eval;
pub mod fimtdd;
pub mod hat;
pub mod iforest;
pub mod knn;
pub mod linear;
pub mod loda;
pub mod meta;
pub mod naive_bayes;
pub mod observers;
pub mod oifor;
pub mod optwin;
pub mod persist;
pub mod regression;
pub mod rhf;
pub mod rng;
pub mod rrcf;
pub mod rshash;
pub mod samknn;
pub mod schema;
pub mod seed;
pub mod sgbt;
pub mod sgt;
pub mod stats;
pub mod transform;
pub mod tree;

pub use anomaly::{AnomalyDetector, HalfSpaceTrees};
pub use automl::{SelectionMetric, AlgorithmSpec, AutoClass, AutoClassConfig, BanditClassifier, ModelFactory, ParamKind, ParamSpec, SuccessiveHalving};
pub use automl_adaptive::{AdaptiveModelSelection, AdaptiveSelectionConfig};
pub use automl_reg::{AdaptiveModelSelectionRegressor, AdaptiveRegressionConfig, BanditRegressor, RegressionSelectionMetric, SuccessiveHalvingRegressor};
pub use arf_reg::{AdaptiveRandomForestRegressor, ArfRegConfig};
pub use soknl::{Soknl, SoknlConfig};
pub use cart::{CartConfig, CartTree};
pub use shrubs::{EnsembleRegularizer, ShrubsConfig, ShrubsRegressor};
pub use iforest::{AdaptiveIsolationForest, IForestAsd, StreamingIsolationForest};
pub use loda::Loda;
pub use oifor::OnlineIsolationForest;
pub use rhf::StreamRhf;
pub use rrcf::RobustRandomCutForest;
pub use rshash::RsHash;
pub use baseline::{MajorityClass, NoChange};
pub use csmote::{Csmote, CsmoteConfig};
pub use classifier::{argmax, Classifier};
pub use cluster::{CluStream, CluStreamConfig, Clusterer, Clustering};
pub use clustree::{ClusTree, ClusTreeConfig};
pub use denstream::{DenStream, DenStreamConfig};
pub use detectors::{Cusum, Ddm, Eddm, EwmaChart, GeometricMovingAverage, HddmA, HddmW, PageHinkley, Rddm, Stepd};
pub use drift::{Adwin, AdwinChangeDetector, DriftDetector};
pub use ensemble::{AdaptiveRandomForest, ArfConfig, ArfTreeInfo, MaxFeatures, OzaBag};
pub use error::{Error, Result};
pub use efdt::Efdt;
pub use fimtdd::{ArfFimtdd, Fimtdd, FimtddConfig, NodeCounts, OptionAggregation, Orto, OrtoConfig};
pub use hat::{HatCounters, HoeffdingAdaptiveTree};
pub use knn::{Knn, WeightedKnn};
pub use linear::{LearningRate, LinearClassifier, LinearConfig, Loss};
pub use meta::{AdwinBagging, DynamicWeightedMajority, OnlineSmoothBoost, OzaBoost};
pub use eval::{Metrics, PrequentialEvaluator, SlidingMetrics, WindowResult};
pub use persist::Persist;
pub use regression::{
    KnnRegressor, LinearRegressor, LinearRegressorConfig, NoChangeRegressor, RegressionEvaluator, RegressionLoss,
    RegressionMetrics, Regressor, TargetMean,
};
pub use naive_bayes::NaiveBayes;
pub use rng::Rng;
pub use samknn::{SamKnn, SamKnnConfig, StmError};
pub use schema::{FeatureKind, Schema};
pub use optwin::{Optwin, OptwinTables, OptwinTest};
pub use seed::Seed;
pub use sgbt::{SgbtBase, SgbtConfig, StreamingGradientBoostedRegression, StreamingGradientBoostedTrees};
pub use sgt::{SgtConfig, SgtRegressor, StochasticGradientTree};
pub use tree::{HoeffdingTree, HoeffdingTreeConfig, LeafPrediction, MissingSplit, SplitCriterion};

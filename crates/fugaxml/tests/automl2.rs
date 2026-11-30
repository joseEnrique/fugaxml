//! Adaptive model selection (classification and regression) and AutoML for
//! regression: block API == per-instance API, thread invariance,
//! persistence, drift handling.
use std::sync::Arc;

use fugaxml::{
    data, AdaptiveModelSelection, AdaptiveModelSelectionRegressor, AdaptiveRegressionConfig, AdaptiveSelectionConfig,
    BanditRegressor, Classifier, FeatureKind, Fimtdd, FimtddConfig, HoeffdingTree, HoeffdingTreeConfig, KnnRegressor,
    NaiveBayes, Persist, RegressionSelectionMetric, Regressor, Rng, Schema, SelectionMetric, SuccessiveHalvingRegressor,
};

#[derive(serde::Serialize, serde::Deserialize)]
enum Model {
    Ht(HoeffdingTree),
    Nb(NaiveBayes),
}

impl Classifier for Model {
    fn schema(&self) -> &Schema {
        match self {
            Model::Ht(m) => m.schema(),
            Model::Nb(m) => m.schema(),
        }
    }
    fn learn(&mut self, x: &[f64], y: usize, w: f64) {
        match self {
            Model::Ht(m) => m.learn(x, y, w),
            Model::Nb(m) => m.learn(x, y, w),
        }
    }
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        match self {
            Model::Ht(m) => m.votes_into(x, out),
            Model::Nb(m) => m.votes_into(x, out),
        }
    }
    fn reset(&mut self) {
        match self {
            Model::Ht(m) => m.reset(),
            Model::Nb(m) => m.reset(),
        }
    }
    fn model_bytes(&self) -> usize {
        0
    }
}

impl Persist for Model {
    fn kind() -> String {
        "test_model".into()
    }
}

fn pool(schema: &Arc<Schema>) -> Vec<Model> {
    let mut v = vec![Model::Nb(NaiveBayes::new(schema.clone()))];
    for g in [50.0, 200.0, 400.0] {
        for c in [1e-3, 0.1] {
            let cfg = HoeffdingTreeConfig { grace_period: g, split_confidence: c, ..HoeffdingTreeConfig::default() };
            v.push(Model::Ht(HoeffdingTree::new(schema.clone(), cfg).unwrap()));
        }
    }
    v
}

fn per_instance<M: Classifier>(m: &mut M, xs: &[f64], ys: &[u32]) -> Vec<f64> {
    let nf = m.schema().n_features();
    let k = m.schema().n_classes();
    let mut out = vec![0.0; ys.len() * k];
    for (i, (x, &y)) in xs.chunks_exact(nf).zip(ys).enumerate() {
        m.predict_proba_into(x, &mut out[i * k..(i + 1) * k]);
        m.learn(x, y as usize, 1.0);
    }
    out
}

fn block<M: Classifier>(m: &mut M, xs: &[f64], ys: &[u32]) -> Vec<f64> {
    let k = m.schema().n_classes();
    let nf = m.schema().n_features();
    let mut out = vec![0.0; ys.len() * k];
    let mut start = 0;
    for len in [1usize, 7, 300, 1, 999, 2500].iter().cycle() {
        if start >= ys.len() {
            break;
        }
        let end = (start + len).min(ys.len());
        m.prequential_block(&xs[start * nf..end * nf], &ys[start..end], None, &mut out[start * k..end * k]);
        start = end;
    }
    out
}

fn accuracy(proba: &[f64], ys: &[u32]) -> f64 {
    let k = proba.len() / ys.len();
    let ok = proba.chunks_exact(k).zip(ys).filter(|(p, &y)| fugaxml::argmax(p) == y as usize).count();
    ok as f64 / ys.len() as f64
}

#[test]
fn adaptive_selection_block_equals_per_instance_and_threads() {
    // SEA with a concept change every 2500 rows: drifts are detected and
    // candidates are reset, so the reset replay path is exercised.
    let d = data::sea(10_000, 2_500, 0.1, 3);
    let s = Arc::new(d.schema.clone());
    let configs = [
        AdaptiveSelectionConfig::default(),
        AdaptiveSelectionConfig::fixed(1000, 1),
        AdaptiveSelectionConfig { reset_worst: 2, ..AdaptiveSelectionConfig::default() },
        AdaptiveSelectionConfig { reset_worst: 2, metric: SelectionMetric::Kappa, ..AdaptiveSelectionConfig::fixed(300, 3) },
        AdaptiveSelectionConfig { metric: SelectionMetric::F1, drift_delta: None, ..AdaptiveSelectionConfig::fixed(1000, 2) },
    ];
    for cfg in configs {
        let mut a = AdaptiveModelSelection::new(pool(&s), cfg.clone(), 1).unwrap();
        let mut b = AdaptiveModelSelection::new(pool(&s), cfg.clone(), 1).unwrap();
        let mut c = AdaptiveModelSelection::new(pool(&s), cfg.clone(), 4).unwrap();
        let pa = per_instance(&mut a, &d.x, &d.y);
        let pb = block(&mut b, &d.x, &d.y);
        let pc = block(&mut c, &d.x, &d.y);
        assert_eq!(pa, pb, "{cfg:?}");
        assert_eq!(pa, pc, "{cfg:?}");
        assert_eq!(a.drift_points(), c.drift_points());
        assert_eq!(a.scores(), b.scores());
        if cfg.drift_delta.is_some() {
            assert!(a.n_drifts() >= 1, "{cfg:?}: no drift detected");
        }
        assert_eq!(a.n_resets(), a.n_drifts() * cfg.reset_worst as u64);
        assert_eq!(a.policy_scores(), c.policy_scores());
        // The selector's own running accuracy matches its predictions.
        assert!((a.accuracy() / 100.0 - accuracy(&pa, &d.y)).abs() < 1e-12);
        let back = AdaptiveModelSelection::<Model>::from_bytes(&a.to_bytes().unwrap()).unwrap();
        assert_eq!(back.scores(), a.scores());
        assert_eq!(back.ranking(), a.ranking());
    }
}

#[test]
fn adaptive_selection_rejects_bad_settings() {
    let d = data::sea(10, 0, 0.0, 1);
    let s = Arc::new(d.schema.clone());
    let bad = [
        AdaptiveSelectionConfig::fixed(1000, 0),
        AdaptiveSelectionConfig::fixed(0, 1),
        AdaptiveSelectionConfig { top_ms: vec![], ..AdaptiveSelectionConfig::default() },
        AdaptiveSelectionConfig { reset_worst: 3, ..AdaptiveSelectionConfig::default() },
        AdaptiveSelectionConfig { drift_delta: Some(1.5), ..AdaptiveSelectionConfig::default() },
    ];
    for cfg in bad {
        assert!(AdaptiveModelSelection::new(pool(&s), cfg, 1).is_err());
    }
    // Vote sizes larger than the pool are clamped (7 models).
    let m = AdaptiveModelSelection::new(pool(&s), AdaptiveSelectionConfig { top_ms: vec![1, 9, 7], ..AdaptiveSelectionConfig::default() }, 1).unwrap();
    assert_eq!(m.policies().iter().map(|p| p.1).take(2).collect::<Vec<_>>(), vec![1, 7]);
    assert_eq!(m.policies().len(), 8);
}

/// Random RBF whose centroids are all redrawn at 4000: the ADWIN must fire
/// shortly after the change, and the drift-aware horizon must not be worse
/// than a plain sliding window after it.
#[test]
fn adaptive_selection_switches_after_drift() {
    let d = data::rbf(8_000, 5, 3, 20, 4_000, 11);
    let s = Arc::new(d.schema.clone());
    let cfg = AdaptiveSelectionConfig::fixed(4000, 1);
    let no_drift = AdaptiveSelectionConfig { drift_delta: None, ..cfg.clone() };
    let mut a = AdaptiveModelSelection::new(pool(&s), cfg, 1).unwrap();
    let mut b = AdaptiveModelSelection::new(pool(&s), no_drift, 1).unwrap();
    let pa = block(&mut a, &d.x, &d.y);
    let pb = block(&mut b, &d.x, &d.y);
    assert!(a.drift_points().iter().any(|&p| (4_000..4_300).contains(&p)), "{:?}", a.drift_points());
    let after = 4_000 * 3..8_000 * 3;
    let (acc_a, acc_b) = (accuracy(&pa[after.clone()], &d.y[4_000..]), accuracy(&pb[after], &d.y[4_000..]));
    assert!(acc_a >= acc_b, "{acc_a} < {acc_b}");
}

// ---------------------------------------------------------------------------
// Regression
// ---------------------------------------------------------------------------

fn reg_data(n: usize, seed: u64) -> (Arc<Schema>, Vec<f64>, Vec<f64>) {
    let mut r = Rng::new(seed);
    let mut xs = Vec::with_capacity(n * 3);
    let mut ys = Vec::with_capacity(n);
    for t in 0..n {
        let x = [r.next_f64(), r.next_f64(), r.next_f64()];
        // Abrupt change of the function at n / 2.
        let y = if t < n / 2 { 10.0 * x[0] - 5.0 * x[1] + 2.0 } else { -4.0 * x[0] + 8.0 * (x[2] * 3.0).sin() };
        xs.extend_from_slice(&x);
        ys.push(y + 0.1 * r.gaussian());
    }
    (Arc::new(Schema::regression(vec![FeatureKind::Numeric; 3]).unwrap()), xs, ys)
}

#[derive(serde::Serialize, serde::Deserialize)]
enum RModel {
    Knn(KnnRegressor),
    Tree(Fimtdd),
}

impl Regressor for RModel {
    fn schema(&self) -> &Schema {
        match self {
            RModel::Knn(m) => m.schema(),
            RModel::Tree(m) => m.schema(),
        }
    }
    fn learn(&mut self, x: &[f64], y: f64, w: f64) {
        match self {
            RModel::Knn(m) => m.learn(x, y, w),
            RModel::Tree(m) => m.learn(x, y, w),
        }
    }
    fn predict(&self, x: &[f64]) -> f64 {
        match self {
            RModel::Knn(m) => m.predict(x),
            RModel::Tree(m) => m.predict(x),
        }
    }
    fn reset(&mut self) {
        match self {
            RModel::Knn(m) => m.reset(),
            RModel::Tree(m) => m.reset(),
        }
    }
    fn model_bytes(&self) -> usize {
        0
    }
}

impl Persist for RModel {
    fn kind() -> String {
        "test_rmodel".into()
    }
}

fn rpool(s: &Arc<Schema>) -> Vec<RModel> {
    let mut v = Vec::new();
    for k in [1, 5, 20] {
        v.push(RModel::Knn(KnnRegressor::new(s.clone(), k, 500, false).unwrap()));
    }
    for g in [50, 200] {
        let cfg = FimtddConfig { grace_period: g, ..FimtddConfig::default() };
        v.push(RModel::Tree(Fimtdd::new(s.clone(), cfg).unwrap()));
    }
    v
}

fn r_per_instance<M: Regressor>(m: &mut M, xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let nf = m.schema().n_features();
    xs.chunks_exact(nf)
        .zip(ys)
        .map(|(x, &y)| {
            let p = m.predict(x);
            m.learn(x, y, 1.0);
            p
        })
        .collect()
}

fn r_block<M: Regressor>(m: &mut M, xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let nf = m.schema().n_features();
    let mut out = vec![0.0; ys.len()];
    let mut start = 0;
    for len in [1usize, 7, 300, 1, 999, 2500].iter().cycle() {
        if start >= ys.len() {
            break;
        }
        let end = (start + len).min(ys.len());
        m.prequential_block(&xs[start * nf..end * nf], &ys[start..end], None, &mut out[start..end]);
        start = end;
    }
    out
}

fn rmse(p: &[f64], y: &[f64]) -> f64 {
    (p.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / y.len() as f64).sqrt()
}

#[test]
fn regression_selectors_block_equals_per_instance_and_threads() {
    let (s, xs, ys) = reg_data(6_000, 5);
    for metric in [RegressionSelectionMetric::Rmse, RegressionSelectionMetric::Mae, RegressionSelectionMetric::R2] {
        let mk = |j| SuccessiveHalvingRegressor::new(rpool(&s), None, Some(12_000), 2.0, 1, j, metric).unwrap();
        let (mut a, mut b, mut c) = (mk(1), mk(1), mk(3));
        let pa = r_per_instance(&mut a, &xs, &ys);
        assert_eq!(pa, r_block(&mut b, &xs, &ys));
        assert_eq!(pa, r_block(&mut c, &xs, &ys));
        assert_eq!(a.n_active(), 1);
        assert_eq!(a.rankings(), c.rankings());
        let back = SuccessiveHalvingRegressor::<RModel>::from_bytes(&a.to_bytes().unwrap()).unwrap();
        assert_eq!(back.scores(), a.scores());

        let mk = || BanditRegressor::new(rpool(&s), 0.2, 20, 7, metric).unwrap();
        let (mut a, mut b) = (mk(), mk());
        let pa = r_per_instance(&mut a, &xs, &ys);
        assert_eq!(pa, r_block(&mut b, &xs, &ys));
        assert_eq!(a.counts(), b.counts());
        assert_eq!(a.total_pulls(), 20 * 5 + (6_000 - 20));

        for cfg in [
            AdaptiveRegressionConfig { metric, ..AdaptiveRegressionConfig::default() },
            AdaptiveRegressionConfig { metric, reset_worst: 2, ..AdaptiveRegressionConfig::fixed(400, 3) },
        ] {
            let mk = |j| AdaptiveModelSelectionRegressor::new(rpool(&s), cfg.clone(), j).unwrap();
            let (mut a, mut b, mut c) = (mk(1), mk(1), mk(4));
            let pa = r_per_instance(&mut a, &xs, &ys);
            assert_eq!(pa, r_block(&mut b, &xs, &ys), "{cfg:?}");
            assert_eq!(pa, r_block(&mut c, &xs, &ys), "{cfg:?}");
            assert!(a.n_drifts() >= 1, "{cfg:?}");
            assert_eq!(a.n_resets(), a.n_drifts() * cfg.reset_worst as u64);
            let back = AdaptiveModelSelectionRegressor::<RModel>::from_bytes(&a.to_bytes().unwrap()).unwrap();
            assert_eq!(back.ranking(), a.ranking());
        }
    }
}

/// RMSE ranking: lower is better. The selector must not be worse than the
/// worst candidate and SH must keep the candidate with the lowest RMSE on
/// its last rung.
#[test]
fn regression_selection_prefers_lower_error() {
    let (s, xs, ys) = reg_data(4_000, 9);
    let mut singles = rpool(&s);
    let errs: Vec<f64> = singles.iter_mut().map(|m| rmse(&r_per_instance(m, &xs, &ys)[500..], &ys[500..])).collect();
    let worst = errs.iter().cloned().fold(f64::MIN, f64::max);
    let best = errs.iter().cloned().fold(f64::MAX, f64::min);
    let mut ams = AdaptiveModelSelectionRegressor::new(rpool(&s), AdaptiveRegressionConfig::default(), 1).unwrap();
    // Compared after a warm-up of 500 rows (early rows say little about any
    // candidate; the selector predicts the candidates' median for 50 rows).
    let e = rmse(&r_block(&mut ams, &xs, &ys)[500..], &ys[500..]);
    assert!(e < worst && e < best * 1.1, "selector {e}, candidates {errs:?}");
    let mut sh = SuccessiveHalvingRegressor::new(rpool(&s), None, Some(8_000), 2.0, 1, 1, RegressionSelectionMetric::Rmse).unwrap();
    r_block(&mut sh, &xs, &ys);
    let mut r2 = SuccessiveHalvingRegressor::new(rpool(&s), None, Some(8_000), 2.0, 1, 1, RegressionSelectionMetric::R2).unwrap();
    r_block(&mut r2, &xs, &ys);
    // All candidates of a rung see the same rows, so R² ranks like RMSE.
    assert_eq!(sh.rankings(), r2.rankings());
}

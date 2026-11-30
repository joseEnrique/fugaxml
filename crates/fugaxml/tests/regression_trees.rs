//! FIMT-DD, ORTO, ARFFIMTDD and the Adaptive Random Forest regressor on
//! synthetic streams. (Agreement with CapyMOA is tested from Python, in
//! `python/tests/test_regtree.py`.)

use std::sync::Arc;

use fugaxml::{
    AdaptiveRandomForestRegressor, ArfFimtdd, ArfRegConfig, FeatureKind, Fimtdd, FimtddConfig, OptionAggregation, Orto,
    OrtoConfig, Persist, RegressionEvaluator, RegressionMetrics, Regressor, Rng, Schema, TargetMean,
};

fn schema(nf: usize) -> Arc<Schema> {
    Arc::new(Schema::regression(vec![FeatureKind::Numeric; nf]).unwrap())
}

/// Piecewise-linear target on 5 uniform features; from `drift_at` on, a
/// different function with a lower mean.
fn stream(n: usize, drift_at: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng::new(seed);
    let (mut xs, mut ys) = (Vec::with_capacity(n * 5), Vec::with_capacity(n));
    for i in 0..n {
        let x: Vec<f64> = (0..5).map(|_| r.next_f64() * 2.0 - 1.0).collect();
        let y = if i < drift_at {
            (if x[0] > 0.0 { 10.0 } else { -10.0 }) + 3.0 * x[1] + if x[2] > 0.3 { 6.0 * x[3] } else { 0.0 } + 40.0
        } else {
            (if x[0] > 0.0 { -12.0 } else { 9.0 }) + 5.0 * x[2] - 4.0 * x[1] + 20.0
        } + r.gaussian() * 0.5;
        xs.extend_from_slice(&x);
        ys.push(y);
    }
    (xs, ys)
}

/// Prequential metrics over the whole stream and over its last `tail` instances.
fn run(model: &mut dyn Regressor, xs: &[f64], ys: &[f64], tail: usize) -> (RegressionMetrics, RegressionMetrics) {
    let nf = model.schema().n_features();
    let (mut all, mut last) = (RegressionMetrics::new(), RegressionMetrics::new());
    for (i, (x, &y)) in xs.chunks_exact(nf).zip(ys).enumerate() {
        let p = model.predict(x);
        assert!(p.is_finite(), "prediction {p} at {i}");
        all.update(y, p);
        if i + tail >= ys.len() {
            last.update(y, p);
        }
        model.learn(x, y, 1.0);
    }
    (all, last)
}

#[test]
fn fimtdd_grows_a_model_tree_that_beats_the_mean() {
    let (xs, ys) = stream(20_000, usize::MAX, 1);
    for (name, cfg) in [
        ("model tree", FimtddConfig::default()),
        ("regression tree", FimtddConfig { regression_tree: true, ..FimtddConfig::default() }),
    ] {
        let mut tree = Fimtdd::new(schema(5), cfg).unwrap();
        let (all, last) = run(&mut tree, &xs, &ys, 5000);
        let counts = tree.node_counts();
        println!("{name}: rmse {:.4} r2 {:.4}; last 5000: rmse {:.4} r2 {:.4}; {counts:?}", all.rmse(), all.r2(), last.rmse(), last.r2());
        // Measured: model tree r2 0.885 / last 5000 0.953; regression tree
        // 0.965 / 0.985.
        assert!(all.r2() > 0.8, "{name}: r2 {}", all.r2());
        assert!(last.r2() > 0.9, "{name}: r2 of the last 5000 {}", last.r2());
        assert!(counts.splits >= 5 && counts.leaves == counts.splits + 1 + counts.alternates && counts.options == 0, "{name}: {counts:?}");
        assert!(tree.model_bytes() > 10_000);
        tree.reset();
        assert_eq!(tree.node_counts().leaves, 0);
        assert_eq!(tree.predict(&[0.0; 5]), 0.0);
    }
}

#[test]
fn fimtdd_replaces_subtrees_after_a_change() {
    let (xs, ys) = stream(30_000, 15_000, 2);
    let mut adaptive = Fimtdd::new(schema(5), FimtddConfig::default()).unwrap();
    // Same tree without change detection (the alarm threshold is never reached).
    let mut fixed = Fimtdd::new(schema(5), FimtddConfig { page_hinckley_threshold: 1e12, ..FimtddConfig::default() }).unwrap();
    let (_, a) = run(&mut adaptive, &xs, &ys, 10_000);
    let (_, f) = run(&mut fixed, &xs, &ys, 10_000);
    println!("after the change: adaptive rmse {:.4}, without detection {:.4}", a.rmse(), f.rmse());
    // Measured: 2.54 against 3.66.
    assert!(a.rmse() < 0.85 * f.rmse(), "adaptive {} fixed {}", a.rmse(), f.rmse());
}

#[test]
fn orto_keeps_ambiguous_splits_as_options() {
    let (xs, ys) = stream(20_000, usize::MAX, 3);
    let mut plain = Fimtdd::new(schema(5), FimtddConfig::default()).unwrap();
    let (p_all, _) = run(&mut plain, &xs, &ys, 1);
    for aggregation in [OptionAggregation::Average, OptionAggregation::BestTree] {
        let mut orto = Orto::new(schema(5), FimtddConfig::default(), OrtoConfig { aggregation, ..OrtoConfig::default() }).unwrap();
        let (all, last) = run(&mut orto, &xs, &ys, 5000);
        let counts = orto.node_counts();
        println!("{aggregation:?}: rmse {:.4} (FIMT-DD {:.4}) last {:.4}; trees {} {counts:?}", all.rmse(), p_all.rmse(), last.rmse(), orto.n_trees());
        assert!(counts.options >= 1, "{counts:?}");
        assert!(orto.n_trees() >= 2 && orto.n_trees() <= 10, "{}", orto.n_trees());
        // Measured: 3.83 (average) and 3.84 (best tree) against 3.78 for
        // FIMT-DD, with 5 option nodes and 7 trees: on this stream the
        // options do not help; the test only bounds the damage.
        assert!(all.rmse() < 1.1 * p_all.rmse(), "{aggregation:?}: {} vs {}", all.rmse(), p_all.rmse());
    }
    // One tree allowed = FIMT-DD exactly.
    let mut single = Orto::new(schema(5), FimtddConfig::default(), OrtoConfig { max_trees: 1, ..OrtoConfig::default() }).unwrap();
    let mut plain = Fimtdd::new(schema(5), FimtddConfig::default()).unwrap();
    for (x, &y) in xs.chunks_exact(5).zip(&ys) {
        assert_eq!(single.predict(x), plain.predict(x));
        single.learn(x, y, 1.0);
        plain.learn(x, y, 1.0);
    }
    assert_eq!((single.n_trees(), single.node_counts().options), (1, 0));
    assert!(Orto::new(schema(5), FimtddConfig::default(), OrtoConfig { max_trees: 0, ..OrtoConfig::default() }).is_err());
}

#[test]
fn forest_beats_its_base_tree_and_adapts() {
    let (xs, ys) = stream(20_000, 10_000, 4);
    let tree_cfg = FimtddConfig { grace_period: 50, split_confidence: 0.01, ..FimtddConfig::default() };
    let mut tree = ArfFimtdd::new(schema(5), tree_cfg, 3).unwrap();
    let (t_all, _) = run(&mut tree, &xs, &ys, 1);
    assert!(tree.describe().contains("attrs=[") && ArfFimtdd::new(schema(5), FimtddConfig::default(), 0).is_err());

    let cfg = ArfRegConfig { n_trees: 20, ..ArfRegConfig::default() };
    let mut forest = AdaptiveRandomForestRegressor::new(schema(5), cfg.clone()).unwrap();
    let (f_all, f_last) = run(&mut forest, &xs, &ys, 5000);
    let (drifts, warnings) = forest.n_drifts_and_warnings();
    let mut still = AdaptiveRandomForestRegressor::new(schema(5), ArfRegConfig { drift_detection: false, ..cfg.clone() }).unwrap();
    let (_, s_last) = run(&mut still, &xs, &ys, 5000);
    let mut mean = TargetMean::new(schema(5));
    let (m_all, _) = run(&mut mean, &xs, &ys, 1);
    println!(
        "forest rmse {:.4} (tree {:.4}, mean {:.4}); last 5000: {:.4}, without detection {:.4}; drifts {drifts} warnings {warnings}",
        f_all.rmse(), t_all.rmse(), m_all.rmse(), f_last.rmse(), s_last.rmse()
    );
    assert_eq!(forest.subspace_size(), 3);
    // Measured: forest 2.25, single tree 3.83, mean 15.2; 20 drifts (one
    // per tree). Last 5000: 1.25 with detection against 1.23 without: the
    // trees also adapt by themselves (Page-Hinkley), so replacing them
    // does not pay here; the test only checks that it does not hurt.
    assert!(f_all.rmse() < t_all.rmse() && t_all.rmse() < m_all.rmse());
    assert!(drifts >= 10, "drifts {drifts}");
    assert!(f_last.rmse() < 1.1 * s_last.rmse(), "{} vs {}", f_last.rmse(), s_last.rmse());
    assert_eq!(still.n_drifts_and_warnings(), (0, 0));

    // Same seed, same forest; another seed, another forest.
    let predictions = |seed: u64| {
        let mut f = AdaptiveRandomForestRegressor::new(schema(5), ArfRegConfig { n_trees: 5, seed, ..ArfRegConfig::default() }).unwrap();
        let mut e = RegressionEvaluator::new(0).store_predictions(true);
        e.process(&mut f, &xs[..5 * 3000], &ys[..3000], None).unwrap();
        e.predictions().unwrap().to_vec()
    };
    assert_eq!(predictions(7), predictions(7));
    assert_ne!(predictions(7), predictions(8));
    assert!(AdaptiveRandomForestRegressor::new(schema(5), ArfRegConfig { n_trees: 0, ..ArfRegConfig::default() }).is_err());
}

#[test]
fn missing_values_nominal_attributes_and_weights() {
    let kinds = vec![FeatureKind::Numeric, FeatureKind::Categorical(3), FeatureKind::Numeric, FeatureKind::Numeric];
    let schema = Arc::new(Schema::regression(kinds).unwrap());
    let mut r = Rng::new(5);
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for _ in 0..8000 {
        let mut x = [r.gaussian(), r.below(3) as f64, r.gaussian(), r.gaussian()];
        let y = if x[0] > 0.0 { 5.0 } else { -5.0 } + 2.0 * x[2] + r.gaussian() * 0.2;
        for v in x.iter_mut() {
            if r.next_f64() < 0.1 {
                *v = f64::NAN;
            }
        }
        xs.extend_from_slice(&x);
        ys.push(y);
    }
    let mut models: Vec<(&str, Box<dyn Regressor>)> = vec![
        ("fimtdd", Box::new(Fimtdd::new(schema.clone(), FimtddConfig::default()).unwrap())),
        ("orto", Box::new(Orto::new(schema.clone(), FimtddConfig::default(), OrtoConfig::default()).unwrap())),
        ("arf_fimtdd", Box::new(ArfFimtdd::new(schema.clone(), FimtddConfig::default(), 2).unwrap())),
        (
            "forest",
            Box::new(AdaptiveRandomForestRegressor::new(schema.clone(), ArfRegConfig { n_trees: 10, ..ArfRegConfig::default() }).unwrap()),
        ),
    ];
    for (name, m) in models.iter_mut() {
        let (all, _) = run(m.as_mut(), &xs, &ys, 1);
        println!("{name}: r2 {:.4} with 10% missing values", all.r2());
        // Measured: fimtdd 0.663, orto 0.663, arf_fimtdd 0.739, forest 0.799.
        assert!(all.r2() > 0.5, "{name}: r2 {}", all.r2());
    }
    // The nominal attribute is never used to split.
    let tree = Fimtdd::new(schema.clone(), FimtddConfig::default()).unwrap();
    let mut tree = tree;
    for (x, &y) in xs.chunks_exact(4).zip(&ys) {
        tree.learn(x, y, 1.0);
    }
    assert!(tree.node_counts().splits > 0 && !tree.describe().contains("att=1;"));

    // An instance of weight 2 counts as two instances of weight 1 for a
    // regression tree (by default; MOA's E-BST ignores the weight).
    let cfg = FimtddConfig { regression_tree: true, ..FimtddConfig::default() };
    let mut twice = Fimtdd::new(schema.clone(), cfg.clone()).unwrap();
    let mut weighted = Fimtdd::new(schema, cfg).unwrap();
    for (x, &y) in xs.chunks_exact(4).zip(&ys).take(3000) {
        twice.learn(x, y, 1.0);
        twice.learn(x, y, 1.0);
        weighted.learn(x, y, 2.0);
        weighted.learn(x, y, 0.0);
    }
    assert_eq!(twice.node_counts(), weighted.node_counts());
    for x in xs.chunks_exact(4).skip(3000).take(200) {
        assert!((twice.predict(x) - weighted.predict(x)).abs() < 1e-9);
    }
}

#[test]
fn models_round_trip_through_bytes() {
    fn check<M: Regressor + Persist>(mut model: M, xs: &[f64], ys: &[f64]) {
        let nf = model.schema().n_features();
        let half = ys.len() / 2;
        for (x, &y) in xs.chunks_exact(nf).zip(ys).take(half) {
            model.learn(x, y, 1.0);
        }
        let bytes = model.to_bytes().unwrap();
        let mut restored = M::from_bytes(&bytes).unwrap();
        assert_eq!(restored.to_bytes().unwrap(), bytes, "{}", M::kind());
        for (x, &y) in xs.chunks_exact(nf).zip(ys).skip(half) {
            assert_eq!(model.predict(x).to_bits(), restored.predict(x).to_bits(), "{}", M::kind());
            model.learn(x, y, 1.0);
            restored.learn(x, y, 1.0);
        }
    }
    let (xs, ys) = stream(8000, 3000, 6);
    // A low alarm threshold so that alternate subtrees exist when saving.
    let cfg = FimtddConfig { page_hinckley_threshold: 5.0, grace_period: 100, ..FimtddConfig::default() };
    check(Fimtdd::new(schema(5), cfg.clone()).unwrap(), &xs, &ys);
    check(Orto::new(schema(5), cfg.clone(), OrtoConfig::default()).unwrap(), &xs, &ys);
    check(ArfFimtdd::new(schema(5), cfg, 3).unwrap(), &xs, &ys);
    check(AdaptiveRandomForestRegressor::new(schema(5), ArfRegConfig { n_trees: 6, ..ArfRegConfig::default() }).unwrap(), &xs, &ys);
}

#[test]
fn invalid_configurations_are_rejected() {
    let bad = [
        FimtddConfig { grace_period: 0, ..FimtddConfig::default() },
        FimtddConfig { split_confidence: 0.0, ..FimtddConfig::default() },
        FimtddConfig { tie_threshold: -0.1, ..FimtddConfig::default() },
        FimtddConfig { alternate_tree_fading_factor: 1.5, ..FimtddConfig::default() },
        FimtddConfig { learning_ratio: f64::NAN, ..FimtddConfig::default() },
    ];
    for cfg in bad {
        assert!(Fimtdd::new(schema(2), cfg).is_err());
    }
}

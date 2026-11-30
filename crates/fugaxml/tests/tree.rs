//! Behaviour of the Hoeffding Tree on small problems with known answers.

use std::sync::Arc;

use fugaxml::data::{mixed, rbf};
use fugaxml::{
    Classifier, FeatureKind, HoeffdingTree, HoeffdingTreeConfig, LeafPrediction, MissingSplit, PrequentialEvaluator, Rng,
    Schema, SplitCriterion,
};

fn threshold_stream(n: usize, seed: u64) -> (Vec<f64>, Vec<u32>) {
    // Feature 1 decides the class at 0.5; features 0 and 2 are noise.
    let mut r = Rng::new(seed);
    let mut x = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let v = [r.next_f64(), r.next_f64(), r.next_f64()];
        x.extend_from_slice(&v);
        y.push((v[1] > 0.5) as u32);
    }
    (x, y)
}

fn tree(schema: Schema, cfg: HoeffdingTreeConfig) -> HoeffdingTree {
    HoeffdingTree::new(Arc::new(schema), cfg).unwrap()
}

fn prequential_accuracy(model: &mut dyn Classifier, x: &[f64], y: &[u32]) -> f64 {
    let mut e = PrequentialEvaluator::new(model.schema().n_classes(), 0);
    e.process(model, x, y, None).unwrap();
    e.cumulative().accuracy()
}

#[test]
fn untrained_tree_is_uniform() {
    let t = tree(Schema::numeric(3, 4).unwrap(), HoeffdingTreeConfig::default());
    let mut p = [0.0; 4];
    t.predict_proba_into(&[0.1, 0.2, 0.3], &mut p);
    assert_eq!(p, [0.25; 4]);
    assert_eq!(t.predict(&[0.1, 0.2, 0.3]), 0);
    assert_eq!((t.n_nodes(), t.depth()), (1, 0));
}

#[test]
fn rejects_invalid_configuration() {
    let s = Arc::new(Schema::numeric(2, 2).unwrap());
    for cfg in [
        HoeffdingTreeConfig { split_confidence: 0.0, ..Default::default() },
        HoeffdingTreeConfig { grace_period: -1.0, ..Default::default() },
        HoeffdingTreeConfig { numeric_bins: 0, ..Default::default() },
        HoeffdingTreeConfig { subspace_size: Some(0), ..Default::default() },
        HoeffdingTreeConfig { tie_threshold: f64::NAN, ..Default::default() },
    ] {
        assert!(HoeffdingTree::new(s.clone(), cfg).is_err());
    }
}

/// The root must split on the only informative feature, near the true
/// threshold. The Gaussian observer proposes 10 equally spaced candidates in
/// the observed range [~0, ~1], i.e. multiples of 1/11, so the best reachable
/// thresholds are 5/11 = 0.4545 or 6/11 = 0.5455.
#[test]
fn splits_on_the_informative_numeric_feature() {
    for criterion in [SplitCriterion::InfoGain, SplitCriterion::Gini] {
        for seed in 0..10u64 {
            let (x, y) = threshold_stream(5000, seed);
            let mut t = tree(
                Schema::numeric(3, 2).unwrap(),
                HoeffdingTreeConfig { split_criterion: criterion, ..Default::default() },
            );
            let acc = prequential_accuracy(&mut t, &x, &y);
            let (feature, thr) = t.root_numeric_split().expect("root must be a numeric split");
            assert_eq!(feature, 1, "{criterion:?} seed {seed}");
            assert!((thr - 0.5).abs() < 0.06, "{criterion:?} seed {seed}: threshold {thr}");
            // First 200 instances are predicted by a single NB-adaptive leaf;
            // afterwards errors only come from the band between the chosen
            // threshold and 0.5 until deeper splits refine it.
            assert!(acc > 0.95, "{criterion:?} seed {seed}: accuracy {acc}");
        }
    }
}

#[test]
fn splits_on_the_informative_categorical_feature() {
    for binary in [false, true] {
        for seed in 0..5u64 {
            let schema = Schema::new(vec![FeatureKind::Categorical(5), FeatureKind::Categorical(4), FeatureKind::Numeric], 2).unwrap();
            let mut r = Rng::new(seed);
            let (mut x, mut y) = (Vec::new(), Vec::new());
            for _ in 0..4000 {
                let v = [r.below(5) as f64, r.below(4) as f64, r.gaussian()];
                x.extend_from_slice(&v);
                y.push((v[1] == 2.0 || v[1] == 3.0) as u32);
            }
            let mut t = tree(
                schema,
                HoeffdingTreeConfig { binary_splits: binary, leaf_prediction: LeafPrediction::MajorityClass, ..Default::default() },
            );
            let acc = prequential_accuracy(&mut t, &x, &y);
            assert_eq!(t.split_features()[0], 1, "binary={binary} seed {seed}");
            assert!(t.split_features().iter().all(|f| *f == 1), "only feature 1 carries information");
            // Majority-class leaves: errors are confined to the period before
            // the splits (a few hundred of 4000 instances).
            assert!(acc > 0.9, "binary={binary} seed {seed}: accuracy {acc}");
            // After training, the concept is represented exactly.
            for v in 0..4 {
                assert_eq!(t.predict(&[0.0, v as f64, 0.0]), (v >= 2) as usize);
            }
        }
    }
}

/// On Gaussian blobs, Naive Bayes leaves model the class boundary inside a
/// leaf, majority-class leaves cannot. NB-adaptive must not be worse than
/// the better of the two by more than noise.
#[test]
fn leaf_prediction_modes_rank_as_expected() {
    for seed in 0..5u64 {
        let d = rbf(20_000, 5, 3, 6, 0, 40 + seed);
        let acc = |lp| {
            let mut t = tree(d.schema.clone(), HoeffdingTreeConfig { leaf_prediction: lp, ..Default::default() });
            prequential_accuracy(&mut t, &d.x, &d.y)
        };
        let (mc, nb, nba) = (acc(LeafPrediction::MajorityClass), acc(LeafPrediction::NaiveBayes), acc(LeafPrediction::NaiveBayesAdaptive));
        assert!(nb > mc + 0.02, "seed {seed}: mc {mc} nb {nb}");
        assert!(nba > mc + 0.02, "seed {seed}: mc {mc} nba {nba}");
        assert!(nba > nb - 0.02, "seed {seed}: nb {nb} nba {nba}");
        assert!(nba > 0.8, "seed {seed}: nba {nba}");
    }
}

/// A weight of 2 must act like presenting the instance twice: the split
/// attempts happen at the same accumulated weight with the same statistics
/// (up to rounding), so the trees have the same shape.
#[test]
fn weights_act_like_repetition() {
    let (x, y) = threshold_stream(3000, 7);
    let mut a = tree(Schema::numeric(3, 2).unwrap(), HoeffdingTreeConfig::default());
    let mut b = tree(Schema::numeric(3, 2).unwrap(), HoeffdingTreeConfig::default());
    for (row, &c) in x.chunks_exact(3).zip(&y) {
        a.learn(row, c as usize, 2.0);
        b.learn(row, c as usize, 1.0);
        b.learn(row, c as usize, 1.0);
    }
    assert_eq!(a.n_nodes(), b.n_nodes());
    assert_eq!(a.split_features(), b.split_features());
    let (tx, _) = threshold_stream(2000, 8);
    let agree = tx.chunks_exact(3).filter(|r| a.predict(r) == b.predict(r)).count();
    assert!(agree >= 1990, "agreement {agree}/2000");
    // Zero or negative weights are ignored.
    let nodes = a.n_nodes();
    let seen = a.instances_seen();
    a.learn(&[0.1, 0.1, 0.1], 1, 0.0);
    assert_eq!((a.n_nodes(), a.instances_seen()), (nodes, seen));
}

#[test]
fn missing_values_are_handled_everywhere() {
    let (x, y) = threshold_stream(3000, 3);
    // MOA mode (`MissingSplit::Stop`).
    let stop = HoeffdingTreeConfig { missing_split: MissingSplit::Stop, ..Default::default() };
    let mut t = tree(Schema::numeric(3, 2).unwrap(), stop);
    for (row, &c) in x.chunks_exact(3).zip(&y) {
        t.learn(row, c as usize, 1.0);
    }
    assert_eq!(t.root_numeric_split().unwrap().0, 1);
    // Missing split feature: answered with the split node's class
    // distribution (roughly balanced here), and normalised.
    let mut p = [0.0; 2];
    t.predict_proba_into(&[0.5, f64::NAN, 0.5], &mut p);
    assert!((p[0] + p[1] - 1.0).abs() < 1e-12 && (p[0] - 0.5).abs() < 0.1, "{p:?}");
    // Training on it must not change the tree.
    let before = (t.n_nodes(), t.predict(&[0.2, 0.9, 0.2]));
    for _ in 0..500 {
        t.learn(&[0.5, f64::NAN, 0.5], 0, 1.0);
    }
    assert_eq!(before, (t.n_nodes(), t.predict(&[0.2, 0.9, 0.2])));
    // Missing non-split features are fine for NB leaves.
    t.predict_proba_into(&[f64::NAN, 0.9, f64::NAN], &mut p);
    assert!(p[1] > 0.9, "{p:?}");

    // A stream with 20% missing cells still learns well above the majority baseline.
    let d = mixed(20_000, 0.2, 5);
    let mut t = tree(d.schema.clone(), HoeffdingTreeConfig::default());
    let acc = prequential_accuracy(&mut t, &d.x, &d.y);
    let majority = (0..3).map(|c| d.y.iter().filter(|v| **v == c).count()).max().unwrap() as f64 / d.y.len() as f64;
    assert!(acc > majority + 0.1, "accuracy {acc} vs majority {majority}");
}

/// The default handling of a missing split value: the prediction mixes the
/// branches, training follows the heaviest branch; `MostCommon` predicts with
/// the heaviest branch only.
#[test]
fn missing_split_values_use_the_branches() {
    // Class 1 iff feature 1 > 0.7, so the "<=" branch is the heaviest one.
    let mut r = Rng::new(8);
    let build = |mode| {
        let cfg = HoeffdingTreeConfig {
            missing_split: mode,
            leaf_prediction: LeafPrediction::MajorityClass,
            max_depth: Some(1),
            ..Default::default()
        };
        tree(Schema::numeric(2, 2).unwrap(), cfg)
    };
    let mut trees = [build(MissingSplit::Weighted), build(MissingSplit::MostCommon), build(MissingSplit::Stop)];
    for _ in 0..3000 {
        let v = [r.next_f64(), r.next_f64()];
        for t in trees.iter_mut() {
            t.learn(&v, (v[1] > 0.7) as usize, 1.0);
        }
    }
    let proba = |t: &HoeffdingTree, x: [f64; 2]| {
        let mut p = [0.0; 2];
        t.predict_proba_into(&x, &mut p);
        p
    };
    let [weighted, common, stop] = &mut trees;
    assert_eq!(weighted.root_numeric_split().unwrap().0, 1);
    let (lo, hi, nan) = ([0.5, 0.1], [0.5, 0.95], [0.5, f64::NAN]);
    let (p_lo, p_hi) = (proba(weighted, lo), proba(weighted, hi));
    assert!(p_lo[0] > 0.95 && p_hi[1] > 0.95, "{p_lo:?} {p_hi:?}");

    // Weighted: a proper mixture of both leaves, closer to the heavy branch (~70/30).
    let p = proba(weighted, nan);
    assert!((p[0] + p[1] - 1.0).abs() < 1e-12);
    assert!(p[0] > 0.6 && p[0] < 0.8, "{p:?}");
    // MostCommon: exactly the heavy branch's leaf.
    assert_eq!(proba(common, nan), proba(common, lo));

    // Training on missing-split instances reaches the heavy leaf, and only it.
    for _ in 0..2000 {
        weighted.learn(&nan, 1, 1.0);
        common.learn(&nan, 1, 1.0);
        stop.learn(&nan, 1, 1.0);
    }
    assert!(proba(weighted, lo)[1] > 0.3 && proba(common, lo)[1] > 0.3);
    assert_eq!(proba(weighted, hi), p_hi);
    assert!(proba(stop, lo)[0] > 0.95, "MOA mode must not train on them");
}

/// Using instances with a missing split value (instead of dropping them, as
/// MOA does) must pay off when values are missing at random. Measured gaps at
/// these settings are 0.02-0.04; the test asks for 0.01.
#[test]
fn missing_split_handling_improves_accuracy() {
    for (seed, missing) in [(5u64, 0.1), (6, 0.2), (7, 0.3)] {
        let d = mixed(60_000, missing, seed);
        let acc = |mode| {
            let mut t = tree(d.schema.clone(), HoeffdingTreeConfig { missing_split: mode, ..Default::default() });
            prequential_accuracy(&mut t, &d.x, &d.y)
        };
        let (stop, common, weighted) = (acc(MissingSplit::Stop), acc(MissingSplit::MostCommon), acc(MissingSplit::Weighted));
        println!("seed {seed} missing {missing}: stop {stop:.4} most_common {common:.4} weighted {weighted:.4}");
        assert!(weighted > stop + 0.01, "weighted {weighted} vs stop {stop}");
        assert!(weighted >= common, "weighted {weighted} vs most_common {common}");
    }
}

#[test]
fn same_configuration_gives_identical_model() {
    let d = rbf(10_000, 8, 4, 12, 0, 9);
    let run = |seed| {
        let mut t = tree(d.schema.clone(), HoeffdingTreeConfig { subspace_size: Some(3), seed, ..Default::default() });
        let mut e = PrequentialEvaluator::new(4, 0).store_predictions(true);
        e.process(&mut t, &d.x, &d.y, None).unwrap();
        (e.predictions().unwrap().to_vec(), t.split_features())
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1).0, run(2).0, "different subspace seeds must change the model");
}

#[test]
fn growth_controls() {
    let d = rbf(30_000, 6, 4, 16, 0, 21);
    let free = {
        let mut t = tree(d.schema.clone(), HoeffdingTreeConfig { grace_period: 50.0, split_confidence: 0.05, ..Default::default() });
        prequential_accuracy(&mut t, &d.x, &d.y);
        t
    };
    assert!(free.depth() > 2 && free.n_nodes() > 9, "unrestricted tree should grow: depth {}", free.depth());

    let mut shallow = tree(
        d.schema.clone(),
        HoeffdingTreeConfig { grace_period: 50.0, split_confidence: 0.05, max_depth: Some(2), ..Default::default() },
    );
    prequential_accuracy(&mut shallow, &d.x, &d.y);
    assert_eq!(shallow.depth(), 2);
    assert!(shallow.n_nodes() <= 7);
}

#[test]
fn memory_budget_deactivates_leaves_and_bounds_the_model() {
    let d = rbf(60_000, 20, 4, 30, 0, 33);
    let cfg = HoeffdingTreeConfig { grace_period: 50.0, split_confidence: 0.05, memory_estimate_period: 1000, ..Default::default() };
    let unlimited = {
        let mut t = tree(d.schema.clone(), HoeffdingTreeConfig { max_bytes: None, ..cfg.clone() });
        prequential_accuracy(&mut t, &d.x, &d.y);
        t
    };
    assert_eq!(unlimited.n_inactive_leaves(), 0);
    let budget = unlimited.model_bytes() / 4;

    let mut limited = tree(d.schema.clone(), HoeffdingTreeConfig { max_bytes: Some(budget), ..cfg.clone() });
    let acc = prequential_accuracy(&mut limited, &d.x, &d.y);
    assert!(limited.n_inactive_leaves() > 0, "some leaves must have been deactivated");
    // The check runs every 1000 instances, so the model may overshoot by
    // what it can grow in between; 1.5x is a loose bound for that.
    assert!(limited.model_bytes() < budget * 3 / 2, "{} vs budget {budget}", limited.model_bytes());
    assert!(acc > 0.5, "the budgeted tree must still be useful: {acc}");

    let mut frozen = tree(d.schema.clone(), HoeffdingTreeConfig { max_bytes: Some(budget), stop_mem_management: true, ..cfg });
    prequential_accuracy(&mut frozen, &d.x, &d.y);
    assert!(!frozen.growth_allowed());
    assert_eq!(frozen.n_inactive_leaves(), 0);
    assert!(frozen.n_nodes() < unlimited.n_nodes());
}

#[test]
fn subspace_leaves_only_split_on_their_features() {
    // With one random feature per leaf, different seeds must explore
    // different root features, and an uninformative-only leaf cannot split
    // on the informative feature.
    let (x, y) = threshold_stream(6000, 11);
    let mut roots = std::collections::BTreeSet::new();
    for seed in 0..12u64 {
        let mut t = tree(
            Schema::numeric(3, 2).unwrap(),
            HoeffdingTreeConfig { subspace_size: Some(1), seed, grace_period: 50.0, ..Default::default() },
        );
        prequential_accuracy(&mut t, &x, &y);
        if let Some(f) = t.split_features().first() {
            roots.insert(*f);
        }
    }
    assert!(roots.contains(&1));
    assert!(roots.len() >= 2, "roots seen: {roots:?}");
}

/// `test_then_train` shares one leaf evaluation between the vote and the
/// update; it must be bit-identical to `votes_into` followed by `learn` in
/// every leaf mode, with categorical features, missing values, weights
/// (including zero) and both zero-likelihood policies.
#[test]
fn test_then_train_equals_vote_followed_by_learn() {
    let d = mixed(12_000, 0.15, 77);
    let k = d.schema.n_classes();
    let mut r = Rng::new(5);
    let weights: Vec<f64> = (0..d.n_rows()).map(|_| r.below(4) as f64).collect();
    for lp in [LeafPrediction::MajorityClass, LeafPrediction::NaiveBayes, LeafPrediction::NaiveBayesAdaptive] {
        for (fallback, missing_split) in [
            (true, MissingSplit::Weighted),
            (false, MissingSplit::Stop),
            (true, MissingSplit::MostCommon),
            (false, MissingSplit::Weighted),
        ] {
            let cfg = HoeffdingTreeConfig {
                leaf_prediction: lp,
                nb_zero_fallback: fallback,
                missing_split,
                grace_period: 50.0,
                nb_threshold: 30.0,
                subspace_size: Some(4),
                ..Default::default()
            };
            let mut a = tree(d.schema.clone(), cfg.clone());
            let mut b = tree(d.schema.clone(), cfg);
            let (mut pa, mut pb) = (vec![0.0; k], vec![0.0; k]);
            for i in 0..d.n_rows() {
                let (x, y, w) = (d.row(i), d.y[i] as usize, weights[i]);
                let ha = a.test_then_train(x, y, w, &mut pa);
                let hb = b.votes_into(x, &mut pb);
                b.learn(x, y, w);
                assert_eq!(ha, hb, "{lp:?} fallback={fallback} row {i}");
                if ha {
                    assert_eq!(
                        pa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        pb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{lp:?} fallback={fallback} row {i}"
                    );
                }
            }
            assert_eq!(a.n_nodes(), b.n_nodes());
            assert_eq!(a.instances_seen(), b.instances_seen());
            assert!(a.n_nodes() > 1, "the comparison must cover splits");
        }
    }
}

/// MOA's zero-likelihood policy: a Naive Bayes leaf whose estimators all
/// have zero variance casts no vote for a value it has not seen.
#[test]
fn zero_likelihood_policy() {
    let schema = Schema::numeric(1, 2).unwrap();
    for (fallback, expect_vote) in [(true, true), (false, false)] {
        let mut t = tree(
            schema.clone(),
            HoeffdingTreeConfig { leaf_prediction: LeafPrediction::NaiveBayes, nb_zero_fallback: fallback, ..Default::default() },
        );
        for _ in 0..3 {
            t.learn(&[1.0], 0, 1.0);
        }
        t.learn(&[5.0], 1, 1.0);
        let mut p = [0.0; 2];
        // 3.0 has zero density under both (zero-variance) estimators.
        assert_eq!(t.votes_into(&[3.0], &mut p), expect_vote);
        if expect_vote {
            assert_eq!(p, [0.75, 0.25], "falls back to the class distribution");
        } else {
            assert_eq!(t.predict(&[3.0]), 0);
        }
        // A value with non-zero density is answered by Naive Bayes in both modes.
        assert!(t.votes_into(&[5.0], &mut p));
        assert_eq!(p, [0.0, 1.0]);
    }
}

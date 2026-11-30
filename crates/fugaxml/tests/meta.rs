//! Bagging with ADWIN, online boosting, kNN and the baselines on streams.

use std::sync::Arc;

use fugaxml::data::{rbf, sea};
use fugaxml::{
    AdwinBagging, Classifier, DynamicWeightedMajority, HoeffdingTree, HoeffdingTreeConfig, Knn, MajorityClass, NaiveBayes, NoChange, OnlineSmoothBoost, OzaBag,
    OzaBoost, Persist, PrequentialEvaluator,
};

fn accuracy(model: &mut dyn Classifier, x: &[f64], y: &[u32]) -> f64 {
    let mut e = PrequentialEvaluator::new(model.schema().n_classes(), 0);
    e.process(model, x, y, None).unwrap();
    e.cumulative().accuracy()
}

#[test]
fn rejects_bad_configuration() {
    let s2 = Arc::new(fugaxml::Schema::numeric(2, 2).unwrap());
    let s3 = Arc::new(fugaxml::Schema::numeric(3, 2).unwrap());
    let nb = NaiveBayes::new(s2.clone());
    assert!(AdwinBagging::new(s2.clone(), nb.clone(), 0, 1.0, 0.002, 1).is_err());
    assert!(AdwinBagging::new(s2.clone(), nb.clone(), 3, 0.0, 0.002, 1).is_err());
    assert!(AdwinBagging::new(s2.clone(), nb.clone(), 3, 1.0, 2.0, 1).is_err());
    assert!(AdwinBagging::new(s3.clone(), nb.clone(), 3, 1.0, 0.002, 1).is_err());
    assert!(OzaBoost::new(s2, nb.clone(), 0, 1).is_err());
    assert!(OzaBoost::new(s3, nb, 3, 1).is_err());
}

/// SEA with an abrupt concept change every 5000 instances: bagging with
/// ADWIN must adapt better than plain bagging, and reset members.
/// Measured over seeds 1-5: OzaBag 0.931-0.934, OzaBagAdwin 0.957-0.959,
/// Leveraging Bagging 0.971-0.973, with 48-75 member resets. The test asks
/// for a gain of 0.015 (measured: at least 0.023).
#[test]
fn adwin_bagging_adapts_to_drift() {
    let d = sea(40_000, 5_000, 0.0, 11);
    let schema = Arc::new(d.schema.clone());
    let tree = || HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
    for seed in 1..=5 {
        let plain = accuracy(&mut OzaBag::new(schema.clone(), tree(), 10, 1.0, seed).unwrap(), &d.x, &d.y);
        let mut oba = AdwinBagging::oza_bag_adwin(schema.clone(), tree(), 10, seed).unwrap();
        let mut lev = AdwinBagging::leveraging(schema.clone(), tree(), 10, seed).unwrap();
        let (a_oba, a_lev) = (accuracy(&mut oba, &d.x, &d.y), accuracy(&mut lev, &d.x, &d.y));
        println!("seed {seed}: ozabag {plain:.4} ozabag-adwin {a_oba:.4} leveraging {a_lev:.4} changes {} {}", oba.n_changes(), lev.n_changes());
        assert!(oba.n_changes() > 0 && lev.n_changes() > 0);
        assert!(a_oba > plain + 0.015, "seed {seed}: {a_oba} vs {plain}");
        assert!(a_lev > a_oba, "seed {seed}: {a_lev} vs {plain}");
    }
}

/// Boosting Hoeffding trees against a single tree. Measured over seeds 1-5:
/// single tree 0.762, bagging x10 0.792-0.798, boosting x10 0.804-0.816. The
/// test asks for 0.02 over the single tree (measured: at least 0.042).
#[test]
fn boosting_improves_on_a_single_tree() {
    let d = rbf(30_000, 6, 3, 30, 0, 4);
    let schema = Arc::new(d.schema.clone());
    let tree = || HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
    let single = accuracy(&mut tree(), &d.x, &d.y);
    for seed in 1..=5 {
        let mut b = OzaBoost::new(schema.clone(), tree(), 10, seed).unwrap();
        let acc = accuracy(&mut b, &d.x, &d.y);
        let bag = accuracy(&mut OzaBag::new(schema.clone(), tree(), 10, 1.0, seed).unwrap(), &d.x, &d.y);
        println!("seed {seed}: tree {single:.4} bag {bag:.4} boost {acc:.4} weights {:?}", (0..10).map(|i| (b.member_weight(i) * 100.0).round() / 100.0).collect::<Vec<_>>());
        assert!(acc > single + 0.02, "seed {seed}: {acc} vs {single}");
        assert!((0..10).all(|i| b.member_weight(i) >= 0.0 && b.member_weight(i).is_finite()));
        assert!(b.member_weight(0) > 0.0, "the first member sees unweighted data and must vote");
    }
}

#[test]
fn same_seed_same_results_and_models_survive_a_round_trip() {
    let d = sea(6_000, 2_000, 0.05, 3);
    let schema = Arc::new(d.schema.clone());
    let tree = || HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig { grace_period: 50.0, ..Default::default() }).unwrap();
    let probe = |m: &dyn Classifier| -> Vec<u64> {
        let mut p = [0.0; 2];
        (0..200)
            .flat_map(|i| {
                m.predict_proba_into(d.row(i), &mut p);
                p.map(f64::to_bits)
            })
            .collect()
    };
    let half = d.n_rows() / 2;
    let feed = |m: &mut dyn Classifier, range: std::ops::Range<usize>| {
        for i in range {
            m.learn(d.row(i), d.y[i] as usize, 1.0);
        }
    };

    let mut a = AdwinBagging::leveraging(schema.clone(), tree(), 5, 7).unwrap();
    let mut b = AdwinBagging::leveraging(schema.clone(), tree(), 5, 7).unwrap();
    let mut c = AdwinBagging::leveraging(schema.clone(), tree(), 5, 8).unwrap();
    feed(&mut a, 0..half);
    feed(&mut b, 0..half);
    feed(&mut c, 0..half);
    assert_eq!(probe(&a), probe(&b));
    assert_ne!(probe(&a), probe(&c));
    let mut a2 = AdwinBagging::<HoeffdingTree>::from_bytes(&a.to_bytes().unwrap()).unwrap();
    feed(&mut a, half..d.n_rows());
    feed(&mut a2, half..d.n_rows());
    assert_eq!(probe(&a), probe(&a2), "a reloaded model must continue identically");
    a.reset();
    feed(&mut a, 0..half);
    assert_eq!(probe(&a), probe(&b), "reset must restore the initial state");

    let mut a = OzaBoost::new(schema.clone(), tree(), 5, 7).unwrap();
    let mut b = OzaBoost::new(schema.clone(), tree(), 5, 7).unwrap();
    feed(&mut a, 0..half);
    feed(&mut b, 0..half);
    assert_eq!(probe(&a), probe(&b));
    let mut a2 = OzaBoost::<HoeffdingTree>::from_bytes(&a.to_bytes().unwrap()).unwrap();
    feed(&mut a, half..d.n_rows());
    feed(&mut a2, half..d.n_rows());
    assert_eq!(probe(&a), probe(&a2));

    let mut k = Knn::new(schema.clone(), 3, 300).unwrap();
    feed(&mut k, 0..half);
    let mut k2 = Knn::from_bytes(&k.to_bytes().unwrap()).unwrap();
    feed(&mut k, half..d.n_rows());
    feed(&mut k2, half..d.n_rows());
    assert_eq!(probe(&k), probe(&k2));
    for bytes in [MajorityClass::new(schema.clone()).to_bytes().unwrap(), NoChange::new(schema.clone()).to_bytes().unwrap()] {
        assert!(Knn::from_bytes(&bytes).is_err(), "loading as the wrong type must fail");
    }
}

/// Probabilities are normalised and the baselines give the expected accuracy.
#[test]
fn probabilities_and_baselines() {
    let d = sea(5_000, 5_000, 0.0, 5);
    let schema = Arc::new(d.schema.clone());
    let tree = HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
    let mut models: Vec<Box<dyn Classifier>> = vec![
        Box::new(AdwinBagging::oza_bag_adwin(schema.clone(), tree.clone(), 4, 1).unwrap()),
        Box::new(OzaBoost::new(schema.clone(), tree, 4, 1).unwrap()),
        Box::new(Knn::new(schema.clone(), 5, 200).unwrap()),
        Box::new(MajorityClass::new(schema.clone())),
        Box::new(NoChange::new(schema.clone())),
    ];
    let mut p = [0.0; 2];
    for m in models.iter_mut() {
        m.predict_proba_into(d.row(0), &mut p);
        assert_eq!(p, [0.5, 0.5], "uniform before training");
        for i in 0..d.n_rows() {
            m.predict_proba_into(d.row(i), &mut p);
            assert!((p[0] + p[1] - 1.0).abs() < 1e-9 && p.iter().all(|v| (0.0..=1.0).contains(v)), "{p:?}");
            m.learn(d.row(i), d.y[i] as usize, 1.0);
        }
    }
    let majority = d.y.iter().filter(|v| **v == 1).count().max(d.y.iter().filter(|v| **v == 0).count()) as f64 / d.y.len() as f64;
    let mc = accuracy(&mut MajorityClass::new(schema.clone()), &d.x, &d.y);
    assert!((mc - majority).abs() < 0.01, "{mc} vs {majority}");
    let same_as_previous = d.y.windows(2).filter(|w| w[0] == w[1]).count() as f64 / d.y.len() as f64;
    let nc = accuracy(&mut NoChange::new(schema), &d.x, &d.y);
    assert!((nc - same_as_previous).abs() < 0.01, "{nc} vs {same_as_previous}");
}

#[test]
fn dwm_and_smooth_boost_reject_bad_configuration() {
    let s = Arc::new(fugaxml::Schema::numeric(2, 2).unwrap());
    let nb = NaiveBayes::new(s.clone());
    assert!(DynamicWeightedMajority::new(s.clone(), nb.clone(), 0, 0.5, 0.01, 0).is_err());
    assert!(DynamicWeightedMajority::new(s.clone(), nb.clone(), 50, 1.0, 0.01, 0).is_err());
    assert!(DynamicWeightedMajority::new(s.clone(), nb.clone(), 50, 0.5, 1.0, 0).is_err());
    assert!(OnlineSmoothBoost::new(s.clone(), nb.clone(), 0, 0.1).is_err());
    assert!(OnlineSmoothBoost::new(s, nb, 5, 0.0).is_err());
}

/// DWM adds experts after mistakes and drops the ones that keep failing:
/// on a stream whose labels flip every 2000 instances it must beat a single
/// Naive Bayes (which averages both concepts) and respect `max_experts`.
#[test]
fn dwm_tracks_concept_changes() {
    let mut r = fugaxml::Rng::new(21);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for i in 0..12_000 {
        let v = [r.next_f64(), r.next_f64()];
        let flipped = (i / 2000) % 2 == 1;
        x.extend_from_slice(&v);
        y.push(((v[0] > 0.5) != flipped) as u32);
    }
    let schema = Arc::new(fugaxml::Schema::numeric(2, 2).unwrap());
    let nb = accuracy(&mut NaiveBayes::new(schema.clone()), &x, &y);
    let mut dwm = DynamicWeightedMajority::new(schema.clone(), NaiveBayes::new(schema.clone()), 50, 0.5, 0.01, 0).unwrap();
    let acc = accuracy(&mut dwm, &x, &y);
    let mut capped = DynamicWeightedMajority::new(schema.clone(), NaiveBayes::new(schema.clone()), 50, 0.5, 0.01, 3).unwrap();
    let acc_capped = accuracy(&mut capped, &x, &y);
    println!("nb {nb:.4} dwm {acc:.4} ({} experts) capped {acc_capped:.4} ({} experts)", dwm.n_experts(), capped.n_experts());
    assert!(acc > nb + 0.1, "{acc} vs {nb}");
    assert!(capped.n_experts() <= 3 && dwm.n_experts() >= 1);
    assert!(dwm.weights().iter().all(|w| *w > 0.0 && *w <= 1.0));
    let mut again = DynamicWeightedMajority::<NaiveBayes>::from_bytes(&dwm.to_bytes().unwrap()).unwrap();
    let mut p = [[0.0; 2]; 2];
    dwm.predict_proba_into(&[0.2, 0.2], &mut p[0]);
    again.predict_proba_into(&[0.2, 0.2], &mut p[1]);
    assert_eq!(p[0], p[1]);
    again.reset();
    assert_eq!(again.n_experts(), 1);
}

/// Smooth boosting of Hoeffding trees must not be worse than a single tree.
#[test]
fn smooth_boost_is_at_least_as_good_as_one_tree() {
    let d = rbf(30_000, 6, 3, 30, 0, 4);
    let schema = Arc::new(d.schema.clone());
    let tree = || HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
    let single = accuracy(&mut tree(), &d.x, &d.y);
    let mut b = OnlineSmoothBoost::new(schema.clone(), tree(), 10, 0.1).unwrap();
    let acc = accuracy(&mut b, &d.x, &d.y);
    println!("tree {single:.4} smooth boost {acc:.4}");
    assert!(acc > single, "{acc} vs {single}");
    let mut again = OnlineSmoothBoost::<HoeffdingTree>::from_bytes(&b.to_bytes().unwrap()).unwrap();
    let mut p = [[0.0; 3]; 2];
    b.predict_proba_into(d.row(5), &mut p[0]);
    again.predict_proba_into(d.row(5), &mut p[1]);
    assert_eq!(p[0], p[1]);
    again.reset();
    again.predict_proba_into(d.row(5), &mut p[1]);
    assert!(p[1].iter().all(|v| (*v - 1.0 / 3.0).abs() < 1e-12));
}

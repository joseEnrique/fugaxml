//! Extremely Fast Decision Tree on problems with known answers.

use std::sync::Arc;

use fugaxml::data::{mixed, rbf};
use fugaxml::{Classifier, Efdt, HoeffdingTree, HoeffdingTreeConfig, Persist, PrequentialEvaluator, Rng, Schema};

fn cfg() -> HoeffdingTreeConfig {
    // CapyMOA's EFDT defaults.
    HoeffdingTreeConfig { split_confidence: 1e-3, no_pre_prune: true, ..Default::default() }
}

fn accuracy(model: &mut dyn Classifier, x: &[f64], y: &[u32]) -> f64 {
    let mut e = PrequentialEvaluator::new(model.schema().n_classes(), 0);
    e.process(model, x, y, None).unwrap();
    e.cumulative().accuracy()
}

#[test]
fn rejects_bad_configuration() {
    let s = Arc::new(Schema::numeric(2, 2).unwrap());
    assert!(Efdt::new(s.clone(), cfg(), 0).is_err());
    assert!(Efdt::new(s, HoeffdingTreeConfig { split_confidence: 0.0, ..cfg() }, 200).is_err());
}

/// EFDT splits when the best attribute beats *not splitting*, so on a clear
/// threshold problem it must split on the right feature and do it no later
/// than the Hoeffding Tree with the same parameters.
#[test]
fn splits_on_the_informative_feature_and_earlier_than_the_hoeffding_tree() {
    let schema = Arc::new(Schema::numeric(3, 2).unwrap());
    let mut r = Rng::new(2);
    let mut efdt = Efdt::new(schema.clone(), cfg(), 200).unwrap();
    let mut ht = HoeffdingTree::new(schema, cfg()).unwrap();
    let (mut first_efdt, mut first_ht) = (None, None);
    for i in 0..4000 {
        let x = [r.next_f64(), r.next_f64(), r.next_f64()];
        let y = (x[1] > 0.5) as usize;
        efdt.learn(&x, y, 1.0);
        ht.learn(&x, y, 1.0);
        if first_efdt.is_none() && efdt.shape().0 > 1 {
            first_efdt = Some(i);
        }
        if first_ht.is_none() && ht.n_nodes() > 1 {
            first_ht = Some(i);
        }
    }
    assert_eq!(efdt.split_features()[0], 1);
    let (a, b) = (first_efdt.expect("EFDT must split"), first_ht.expect("the Hoeffding tree must split"));
    assert!(a <= b, "EFDT split at {a}, Hoeffding tree at {b}");
    assert_eq!(efdt.predict(&[0.5, 0.9, 0.5]), 1);
    assert_eq!(efdt.predict(&[0.5, 0.1, 0.5]), 0);
    // A missing value on the root's feature is answered with the root's class counts.
    let mut p = [0.0; 2];
    efdt.predict_proba_into(&[0.5, f64::NAN, 0.5], &mut p);
    assert!((p[0] + p[1] - 1.0).abs() < 1e-12 && (p[0] - 0.5).abs() < 0.1, "{p:?}");
}

/// The feature that decides the class changes from 0 to 2: the root must be
/// re-evaluated and replaced by a split on the new feature.
#[test]
fn replaces_the_root_when_another_feature_becomes_better() {
    let schema = Arc::new(Schema::numeric(3, 2).unwrap());
    let mut r = Rng::new(4);
    let mut t = Efdt::new(schema, cfg(), 200).unwrap();
    for _ in 0..5000 {
        let x = [r.next_f64(), r.next_f64(), r.next_f64()];
        t.learn(&x, (x[0] > 0.5) as usize, 1.0);
    }
    assert_eq!(t.split_features()[0], 0);
    assert_eq!(t.n_replacements(), 0);
    let mut switched_at = None;
    for i in 0..60_000 {
        let x = [r.next_f64(), r.next_f64(), r.next_f64()];
        t.learn(&x, (x[2] > 0.5) as usize, 1.0);
        if switched_at.is_none() && t.split_features()[0] == 2 {
            switched_at = Some(i);
        }
    }
    println!("root switched after {switched_at:?} instances of the new concept, {} replacements", t.n_replacements());
    assert!(switched_at.is_some(), "the root never moved to the new feature");
    assert!(t.n_replacements() >= 1);
    let mut ok = 0;
    for _ in 0..2000 {
        let x = [r.next_f64(), r.next_f64(), r.next_f64()];
        ok += (t.predict(&x) == (x[2] > 0.5) as usize) as usize;
    }
    assert!(ok > 1900, "accuracy on the new concept: {}", ok as f64 / 2000.0);
}

/// On stationary data EFDT must not be worse than the Hoeffding Tree with
/// the same parameters (it only splits earlier). Measured: see the output.
#[test]
fn is_at_least_as_accurate_as_the_hoeffding_tree_on_stationary_data() {
    let d = rbf(40_000, 8, 4, 30, 0, 6);
    let schema = Arc::new(d.schema.clone());
    let efdt = accuracy(&mut Efdt::new(schema.clone(), cfg(), 200).unwrap(), &d.x, &d.y);
    let ht = accuracy(&mut HoeffdingTree::new(schema, cfg()).unwrap(), &d.x, &d.y);
    println!("rbf: efdt {efdt:.4} ht {ht:.4}");
    assert!(efdt > ht, "{efdt} vs {ht}");
}

#[test]
fn handles_mixed_data_and_survives_a_round_trip() {
    let d = mixed(15_000, 0.1, 8);
    let schema = Arc::new(d.schema.clone());
    let mut a = Efdt::new(schema.clone(), cfg(), 200).unwrap();
    let mut p = [0.0; 3];
    a.predict_proba_into(d.row(0), &mut p);
    assert!(p.iter().all(|v| (*v - 1.0 / 3.0).abs() < 1e-12));
    let half = d.n_rows() / 2;
    for i in 0..half {
        a.predict_proba_into(d.row(i), &mut p);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9 && p.iter().all(|v| (0.0..=1.0).contains(v)));
        a.learn(d.row(i), d.y[i] as usize, 1.0);
    }
    let mut b = Efdt::from_bytes(&a.to_bytes().unwrap()).unwrap();
    for i in half..d.n_rows() {
        a.learn(d.row(i), d.y[i] as usize, 1.0);
        b.learn(d.row(i), d.y[i] as usize, 1.0);
    }
    assert_eq!(a.shape(), b.shape());
    let mut q = [0.0; 3];
    for i in 0..300 {
        a.predict_proba_into(d.row(i), &mut p);
        b.predict_proba_into(d.row(i), &mut q);
        assert_eq!(p, q);
    }
    assert!(a.shape().0 > 1 && a.model_bytes() > 0);
    a.reset();
    assert_eq!(a.shape(), (1, 1, 0));
    assert!(HoeffdingTree::from_bytes(&b.to_bytes().unwrap()).is_err());
}

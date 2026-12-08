//! Online transfer learning with the tiny fixture model: the wrappers are
//! ordinary FugaxML models, learn from embeddings only, and can be restored.

use fugaxml::rng::Rng;
use fugaxml::{Classifier, NaiveBayes, Persist, Regressor};
use fugaxml_foundation::{from_pretrained, FoundationModel, LoadOptions, TransferClassifier, TransferRegressor};
use std::sync::Arc;

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny-chronos");
const WIDTH: usize = 24;

fn encoder() -> Arc<dyn FoundationModel> {
    Arc::from(from_pretrained(TINY, &LoadOptions::default()).unwrap())
}

/// Class 1 oscillates, class 0 trends; the level is random, so only the shape tells them apart.
fn window(rng: &mut Rng) -> (Vec<f64>, usize) {
    let y = rng.below(2) as usize;
    let level = 5.0 + 45.0 * rng.next_f64();
    let (phase, sign) = (6.0 * rng.next_f64(), if rng.below(2) == 0 { -1.0 } else { 1.0 });
    let x = (0..WIDTH)
        .map(|t| {
            let t = t as f64;
            let shape = if y == 1 { 0.5 * (t / 1.5 + phase).sin() } else { 0.04 * t * sign };
            level * (1.0 + shape) + 0.05 * rng.gaussian()
        })
        .collect();
    (x, y)
}

#[test]
fn classifier_learns_online_and_restores() {
    let new = |head: Option<NaiveBayes>| {
        TransferClassifier::new(encoder(), WIDTH, 2, false, |schema| Ok(head.unwrap_or_else(|| NaiveBayes::new(schema)))).unwrap()
    };
    let mut model = new(None);
    assert_eq!((model.schema().n_features(), model.head().schema().n_features()), (WIDTH, 16));

    let mut rng = Rng::new(1);
    let (mut correct, mut proba) = (0, [0.0; 2]);
    for _ in 0..600 {
        let (x, y) = window(&mut rng);
        // Test-then-train through the trait, as the evaluators do.
        if model.test_then_train(&x, y, 1.0, &mut proba) && fugaxml::argmax(&proba) == y {
            correct += 1;
        }
    }
    assert!(correct > 510, "prequential accuracy {correct}/600");

    let mut restored = new(Some(NaiveBayes::from_bytes(&model.head().to_bytes().unwrap()).unwrap()));
    for _ in 0..50 {
        let (x, y) = window(&mut rng);
        assert_eq!(restored.predict(&x), model.predict(&x));
        restored.learn(&x, y, 1.0);
        model.learn(&x, y, 1.0);
    }
    assert_eq!(model.skipped(), 0);
}

#[test]
fn rejected_inputs_are_counted_not_learned() {
    let mut model = TransferClassifier::new(encoder(), 3, 2, true, |schema| Ok(NaiveBayes::new(schema))).unwrap();
    let mut proba = [0.0; 2];
    assert!(!model.votes_into(&[1.0, f64::NAN, 2.0], &mut proba));
    model.learn(&[1.0, f64::NAN, 2.0], 1, 1.0);
    assert_eq!(model.skipped(), 2);
    assert!(!model.votes_into(&[1.0, 2.0, 3.0], &mut proba), "nothing was learned");
}

#[test]
fn regressor_predicts_through_the_embedding() {
    let mut model =
        TransferRegressor::new(encoder(), WIDTH, false, |schema| Ok(fugaxml::regression::TargetMean::new(schema))).unwrap();
    let mut rng = Rng::new(2);
    for _ in 0..20 {
        let (x, y) = window(&mut rng);
        model.learn(&x, 10.0 + y as f64, 1.0);
    }
    let p = model.predict(&window(&mut rng).0);
    assert!((10.0..=11.0).contains(&p), "{p}");
    model.reset();
    assert_eq!(model.predict(&window(&mut rng).0), 0.0);
}

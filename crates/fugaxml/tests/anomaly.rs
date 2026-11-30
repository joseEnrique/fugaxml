//! Anomaly detectors through the public API: persistence round trip, reset
//! and reproducibility for every detector.

use std::sync::Arc;

use fugaxml::{
    AdaptiveIsolationForest, AnomalyDetector, FeatureKind, IForestAsd, Loda, OnlineIsolationForest, Persist, Rng, RobustRandomCutForest,
    RsHash, Schema, StreamRhf, StreamingIsolationForest,
};

fn stream(n: usize, nf: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut r = Rng::new(seed);
    (0..n)
        .map(|_| {
            let outlier = r.next_f64() < 0.05;
            (0..nf).map(|_| if outlier { r.next_f64() } else { (0.4 + 0.05 * r.gaussian()).clamp(0.0, 1.0) }).collect()
        })
        .collect()
}

fn run(m: &mut dyn AnomalyDetector, xs: &[Vec<f64>]) -> Vec<u64> {
    xs.iter()
        .map(|x| {
            let s = m.score(x);
            m.learn(x);
            s.to_bits()
        })
        .collect()
}

fn check<M: AnomalyDetector + Persist + Clone>(make: impl Fn(u64) -> M) {
    let xs = stream(700, 3, 11);
    let (head, tail) = xs.split_at(500);
    let mut m = make(1);
    let first = run(&mut m, head);
    assert_eq!(first, run(&mut make(1), head), "same seed, same scores");
    assert_ne!(first, run(&mut make(2), head), "another seed, other scores");
    // Scoring twice gives the same value and does not change the model.
    let before = m.to_bytes().unwrap();
    assert_eq!(m.score(&tail[0]).to_bits(), m.score(&tail[0]).to_bits());
    assert_eq!(before, m.to_bytes().unwrap());
    // A saved copy continues exactly like the original.
    let mut copy = M::from_bytes(&before).unwrap();
    assert!(M::from_bytes(&before[..before.len() - 1]).is_err());
    assert!(m.model_bytes() > 0 && m.schema().n_features() == 3);
    assert_eq!(run(&mut m, tail), run(&mut copy, tail));
    m.reset();
    assert_eq!(run(&mut m, head), first, "reset returns to the initial state");
}

#[test]
fn every_detector_is_reproducible_and_persistent() {
    let schema = || Arc::new(Schema::regression(vec![FeatureKind::Numeric; 3]).unwrap());
    check(|seed| OnlineIsolationForest::new(schema(), 8, 16, true, 1.0, 128, 2, seed).unwrap());
    check(|seed| OnlineIsolationForest::new(schema(), 8, 16, false, 0.7, 0, 3, seed).unwrap());
    check(|seed| StreamingIsolationForest::new(schema(), 64, 10, None, seed).unwrap());
    check(|seed| IForestAsd::new(schema(), 128, 10, 64, None, seed).unwrap());
    check(|seed| AdaptiveIsolationForest::new(schema(), 64, 10, Some(5), 4, 0.5, seed).unwrap());
    check(|seed| RsHash::new(schema(), 10, 100, 2, 500, seed).unwrap());
    check(|seed| Loda::new(schema(), 10, 64, None, seed).unwrap());
    check(|seed| Loda::new(schema(), 10, 64, Some(6), seed).unwrap());
    check(|seed| RobustRandomCutForest::new(schema(), 64, 8, seed).unwrap());
    check(|seed| StreamRhf::new(schema(), 4, 8, 16, seed).unwrap());
}

/// Loading a file as another detector is reported, not misread.
#[test]
fn kinds_are_checked() {
    let schema = Arc::new(Schema::regression(vec![FeatureKind::Numeric; 2]).unwrap());
    let bytes = Loda::new(schema, 5, 16, None, 1).unwrap().to_bytes().unwrap();
    assert!(Loda::from_bytes(&bytes).is_ok());
    assert!(RsHash::from_bytes(&bytes).is_err());
    assert_eq!(fugaxml::persist::peek_kind(&bytes).unwrap(), "loda");
}

//! Saving and loading models: exact round trips and rejection of bad files.

use std::sync::Arc;

use fugaxml::data::{mixed, rbf, sea, Dataset};
use fugaxml::persist::{decode, encode, peek_kind};
use fugaxml::{
    AdaptiveRandomForest, Adwin, ArfConfig, Classifier, DriftDetector, Error, HoeffdingTree, HoeffdingTreeConfig,
    NaiveBayes, OzaBag, Persist, Rng,
};

fn train(model: &mut dyn Classifier, d: &Dataset, range: std::ops::Range<usize>) -> Vec<u64> {
    let (nf, k) = (d.schema.n_features(), d.schema.n_classes());
    let mut p = vec![0.0; range.len() * k];
    model.prequential_block(&d.x[range.start * nf..range.end * nf], &d.y[range], None, &mut p);
    p.iter().map(|v| v.to_bits()).collect()
}

/// Train on the first half, save, load, and continue on the second half:
/// the restored model must behave bit for bit like the original.
fn round_trip<M: Classifier + Persist>(mut model: M, d: &Dataset) {
    let half = d.n_rows() / 2;
    train(&mut model, d, 0..half);
    let bytes = model.to_bytes().unwrap();
    let mut restored = M::from_bytes(&bytes).unwrap();
    assert_eq!(peek_kind(&bytes).unwrap(), M::kind());
    // Serialising the restored model gives the same bytes (stable format).
    assert_eq!(restored.to_bytes().unwrap(), bytes, "{}", M::kind());
    let a = train(&mut model, d, half..d.n_rows());
    let b = train(&mut restored, d, half..d.n_rows());
    assert_eq!(a, b, "{}: restored model diverged", M::kind());
    assert_eq!(restored.schema(), model.schema());
}

#[test]
fn every_model_round_trips_exactly() {
    for d in [mixed(6000, 0.1, 1), rbf(6000, 8, 4, 12, 2500, 2), sea(8000, 2000, 0.05, 3)] {
        let schema = Arc::new(d.schema.clone());
        round_trip(NaiveBayes::new(schema.clone()), &d);
        let tree = HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig { grace_period: 50.0, subspace_size: Some(2), ..Default::default() }).unwrap();
        round_trip(tree.clone(), &d);
        round_trip(OzaBag::new(schema.clone(), tree, 5, 1.0, 9).unwrap(), &d);
        round_trip(OzaBag::new(schema.clone(), NaiveBayes::new(schema.clone()), 3, 1.0, 9).unwrap(), &d);
        // Drift detectors, background trees and the thread pool all survive.
        for jobs in [1, 3] {
            let arf = AdaptiveRandomForest::new(schema.clone(), ArfConfig { n_trees: 8, n_jobs: jobs, ..Default::default() }).unwrap();
            round_trip(arf, &d);
        }
    }
}

#[test]
fn arf_round_trip_keeps_counters_and_thread_budget() {
    let d = sea(12_000, 3000, 0.0, 7);
    let mut arf = AdaptiveRandomForest::new(Arc::new(d.schema.clone()), ArfConfig { n_trees: 6, n_jobs: 2, ..Default::default() }).unwrap();
    train(&mut arf, &d, 0..d.n_rows());
    assert!(arf.n_drifts() > 0);
    let back = AdaptiveRandomForest::from_bytes(&arf.to_bytes().unwrap()).unwrap();
    assert_eq!((back.n_drifts(), back.n_warnings(), back.instances_seen(), back.n_jobs()), (arf.n_drifts(), arf.n_warnings(), arf.instances_seen(), 2));
    assert_eq!(back.config(), arf.config());
    for i in 0..6 {
        assert_eq!(back.tree_info(i), arf.tree_info(i));
    }
}

#[test]
fn adwin_round_trip() {
    let mut r = Rng::new(1);
    let mut a = Adwin::new(0.002).unwrap();
    for t in 0..7000 {
        a.add(((r.next_f64() < if t < 4000 { 0.2 } else { 0.6 }) as u8) as f64);
    }
    let mut b = Adwin::from_bytes(&a.to_bytes().unwrap()).unwrap();
    assert_eq!((b.width(), b.total(), b.n_detections(), b.variance().to_bits()), (a.width(), a.total(), a.n_detections(), a.variance().to_bits()));
    for _ in 0..3000 {
        let v = (r.next_f64() < 0.1) as u8 as f64;
        assert_eq!(a.add(v), b.add(v));
    }
    assert_eq!(a.estimation().to_bits(), b.estimation().to_bits());
}

#[test]
fn files_and_error_reporting() {
    let d = sea(2000, 1000, 0.0, 1);
    let schema = Arc::new(d.schema.clone());
    let mut tree = HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
    train(&mut tree, &d, 0..2000);
    let dir = std::env::temp_dir().join(format!("fugaxml-persist-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tree.fxm");
    tree.save(&path).unwrap();
    let back = HoeffdingTree::load(&path).unwrap();
    assert_eq!(back.n_nodes(), tree.n_nodes());
    assert_eq!(back.predict(d.row(5)), tree.predict(d.row(5)));

    let bytes = std::fs::read(&path).unwrap();
    // Wrong type.
    let e = NaiveBayes::from_bytes(&bytes).unwrap_err();
    assert!(matches!(&e, Error::Format(m) if m.contains("hoeffding_tree") && m.contains("naive_bayes")), "{e}");
    assert!(OzaBag::<NaiveBayes>::from_bytes(&OzaBag::new(schema.clone(), tree.clone(), 2, 1.0, 1).unwrap().to_bytes().unwrap()).is_err());
    // Not a model file, truncated file, flipped payload byte, other version.
    assert!(matches!(HoeffdingTree::from_bytes(b"hello world, not a model"), Err(Error::Format(_))));
    assert!(matches!(HoeffdingTree::from_bytes(&bytes[..10]), Err(Error::Format(_))));
    let e = HoeffdingTree::from_bytes(&bytes[..bytes.len() - 7]).unwrap_err();
    assert!(matches!(&e, Error::Format(m) if m.contains("checksum")), "{e}");
    let mut flipped = bytes.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x40;
    assert!(matches!(HoeffdingTree::from_bytes(&flipped), Err(Error::Format(m)) if m.contains("checksum")));
    let mut versioned = bytes.clone();
    versioned[8] = 0xff;
    assert!(matches!(HoeffdingTree::from_bytes(&versioned), Err(Error::Format(m)) if m.contains("version")));
    assert!(matches!(HoeffdingTree::load(dir.join("missing.fxm")), Err(Error::Io(_))));
    // The generic helpers work for any serde type.
    let raw = encode("pair", &(1u32, 2.5f64)).unwrap();
    assert_eq!(decode::<(u32, f64)>("pair", &raw).unwrap(), (1, 2.5));
    assert!(decode::<(u32, f64)>("other", &raw).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// Custom detectors cannot be serialised: saving must fail cleanly.
#[test]
fn custom_detectors_are_reported_as_not_serialisable() {
    #[derive(Clone)]
    struct Never;
    impl DriftDetector for Never {
        fn update(&mut self, _: f64) -> bool {
            false
        }
        fn drift_detected(&self) -> bool {
            false
        }
        fn estimation(&self) -> f64 {
            0.0
        }
        fn reset(&mut self) {}
        fn fresh(&self) -> Box<dyn DriftDetector> {
            Box::new(Never)
        }
        fn bytes(&self) -> usize {
            0
        }
    }
    let d = sea(100, 100, 0.0, 1);
    let arf = AdaptiveRandomForest::with_detectors(
        Arc::new(d.schema.clone()),
        ArfConfig { n_trees: 2, ..Default::default() },
        Box::new(Never),
        Box::new(Never),
    )
    .unwrap();
    let e = arf.to_bytes().unwrap_err();
    assert!(matches!(&e, Error::Format(m) if m.contains("custom drift detectors")), "{e}");
}

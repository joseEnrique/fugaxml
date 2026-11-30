//! Stream clustering: persistence and the common interface.

use fugaxml::{ClusTree, ClusTreeConfig, CluStream, CluStreamConfig, Clusterer, DenStream, DenStreamConfig, Persist, Rng};

fn data(n: usize) -> Vec<[f64; 2]> {
    let mut rng = Rng::new(9);
    (0..n).map(|i| if i % 2 == 0 { [0.3 + 0.02 * rng.gaussian(), 0.3 + 0.02 * rng.gaussian()] } else { [0.7 + 0.02 * rng.gaussian(), 0.6 + 0.02 * rng.gaussian()] }).collect()
}

fn round_trip<C: Clusterer + Persist>(mut a: C) {
    let x = data(4000);
    for p in &x[..2000] {
        a.learn(p);
    }
    let mut b = C::from_bytes(&a.to_bytes().unwrap()).unwrap();
    for p in &x[2000..] {
        a.learn(p);
        b.learn(p);
    }
    assert_eq!(a.micro_clusters(), b.micro_clusters());
    assert_eq!(a.macro_clusters(), b.macro_clusters());
    assert_eq!(a.n_seen(), 4000);
    a.reset();
    assert_eq!(a.n_seen(), 0);
    assert!(a.micro_clusters().is_empty());
}

#[test]
fn clusterers_persist_and_continue_identically() {
    round_trip(CluStream::new(2, CluStreamConfig { k: Some(2), ..Default::default() }).unwrap());
    round_trip(DenStream::new(2, DenStreamConfig::default()).unwrap());
    round_trip(ClusTree::new(2, ClusTreeConfig::default()).unwrap());
}

#[test]
fn invalid_configurations_are_rejected() {
    assert!(CluStream::new(0, CluStreamConfig::default()).is_err());
    assert!(CluStream::new(2, CluStreamConfig { k: Some(0), ..Default::default() }).is_err());
    assert!(DenStream::new(2, DenStreamConfig { epsilon: 0.0, ..Default::default() }).is_err());
    assert!(DenStream::new(2, DenStreamConfig { speed: 0, ..Default::default() }).is_err());
    assert!(ClusTree::new(2, ClusTreeConfig { max_height: 0, ..Default::default() }).is_err());
}

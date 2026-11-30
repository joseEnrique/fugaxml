//! Hoeffding Adaptive Tree: adaptation to drift, reproducibility, persistence.

use std::sync::Arc;

use fugaxml::{Classifier, HoeffdingAdaptiveTree, HoeffdingTree, HoeffdingTreeConfig, Persist, Rng, Schema};

fn cfg(seed: u64) -> HoeffdingTreeConfig {
    HoeffdingTreeConfig { split_confidence: 1e-3, no_pre_prune: true, seed, ..Default::default() }
}

/// Class = (feature 0 > 0.5), reversed after `flip_at`.
fn stream(n: usize, flip_at: usize, seed: u64) -> (Vec<[f64; 3]>, Vec<usize>) {
    let mut r = Rng::new(seed);
    (0..n)
        .map(|i| {
            let x = [r.next_f64(), r.next_f64(), r.next_f64()];
            (x, ((x[0] > 0.5) != (i >= flip_at)) as usize)
        })
        .unzip()
}

/// After the labels are reversed, the adaptive tree must grow an alternate
/// subtree, switch to it and recover faster than the plain Hoeffding tree
/// (which only recovers by growing new splits under its old root). Accuracy
/// over the 10 000 instances after the change, measured over seeds 1-5:
/// HAT 0.966-0.979 with exactly one switch, Hoeffding tree 0.939. The test
/// asks for 0.95 and a gain of 0.02.
#[test]
fn adapts_to_a_reversed_concept() {
    let (xs, ys) = stream(30_000, 20_000, 5);
    let schema = Arc::new(Schema::numeric(3, 2).unwrap());
    let mut plain = HoeffdingTree::new(schema.clone(), cfg(1)).unwrap();
    let mut plain_ok = 0;
    for (i, (x, y)) in xs.iter().zip(&ys).enumerate() {
        if i >= 20_000 {
            plain_ok += (plain.predict(x) == *y) as usize;
        }
        plain.learn(x, *y, 1.0);
    }
    for seed in 1..=5 {
        let mut hat = HoeffdingAdaptiveTree::new(schema.clone(), cfg(seed)).unwrap();
        let mut ok = 0;
        for (i, (x, y)) in xs.iter().zip(&ys).enumerate() {
            if i >= 20_000 {
                ok += (hat.predict(x) == *y) as usize;
            }
            hat.learn(x, *y, 1.0);
        }
        let c = hat.counters();
        println!("seed {seed}: hat {:.4} plain {:.4} counters {c:?} shape {:?}", ok as f64 / 1e4, plain_ok as f64 / 1e4, hat.shape());
        assert!(c.alternates >= 1 && c.switched >= 1, "{c:?}");
        assert!(ok as f64 / 1e4 > 0.95, "seed {seed}: {}", ok as f64 / 1e4);
        assert!(ok > plain_ok + 200, "seed {seed}: {ok} vs {plain_ok}");
    }
}

/// On a stationary stream no alternate may replace the tree, and accuracy
/// must match the plain tree's closely (measured difference below 0.01).
#[test]
fn stationary_data_behaves_like_a_hoeffding_tree() {
    let (xs, ys) = stream(20_000, usize::MAX, 9);
    let schema = Arc::new(Schema::numeric(3, 2).unwrap());
    let mut hat = HoeffdingAdaptiveTree::new(schema.clone(), cfg(3)).unwrap();
    let mut plain = HoeffdingTree::new(schema, cfg(3)).unwrap();
    let (mut a, mut b) = (0, 0);
    let mut p = [0.0; 2];
    for (x, y) in xs.iter().zip(&ys) {
        a += (hat.predict(x) == *y) as usize;
        b += (plain.predict(x) == *y) as usize;
        hat.predict_proba_into(x, &mut p);
        assert!((p[0] + p[1] - 1.0).abs() < 1e-9);
        hat.learn(x, *y, 1.0);
        plain.learn(x, *y, 1.0);
    }
    println!("stationary: hat {:.4} plain {:.4} counters {:?}", a as f64 / 2e4, b as f64 / 2e4, hat.counters());
    assert_eq!(hat.counters().switched, 0);
    assert!((a as f64 - b as f64).abs() / 2e4 < 0.02);
}

#[test]
fn same_seed_same_model_and_round_trip() {
    let (xs, ys) = stream(12_000, 6_000, 2);
    let schema = Arc::new(Schema::numeric(3, 2).unwrap());
    let run = |seed: u64, upto: usize| {
        let mut t = HoeffdingAdaptiveTree::new(schema.clone(), cfg(seed)).unwrap();
        for (x, y) in xs.iter().zip(&ys).take(upto) {
            t.learn(x, *y, 1.0);
        }
        t
    };
    let probe = |t: &HoeffdingAdaptiveTree| -> Vec<u64> {
        let mut p = [0.0; 2];
        xs.iter()
            .take(200)
            .flat_map(|x| {
                t.predict_proba_into(x, &mut p);
                p.map(f64::to_bits)
            })
            .collect()
    };
    let (a, b, c) = (run(1, 12_000), run(1, 12_000), run(2, 12_000));
    assert_eq!(probe(&a), probe(&b));
    assert_eq!(a.counters(), b.counters());
    assert_ne!(probe(&a), probe(&c), "the seed must matter");
    // Save in the middle (alternates may be alive), reload, continue.
    let mut half = run(1, 7_000);
    let mut again = HoeffdingAdaptiveTree::from_bytes(&half.to_bytes().unwrap()).unwrap();
    for (x, y) in xs.iter().zip(&ys).skip(7_000) {
        half.learn(x, *y, 1.0);
        again.learn(x, *y, 1.0);
    }
    assert_eq!(probe(&half), probe(&again));
    assert_eq!(probe(&half), probe(&a));
    half.reset();
    assert_eq!(half.shape(), (1, 1, 0, 0));
    assert!(half.model_bytes() > 0);
}

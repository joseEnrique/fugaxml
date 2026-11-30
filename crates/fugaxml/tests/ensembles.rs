//! Online Bagging and Adaptive Random Forest: reproducibility, drift
//! handling and equivalence of the execution modes.

use std::sync::Arc;

use fugaxml::data::{rbf, sea, Dataset};
use fugaxml::{
    AdaptiveRandomForest, ArfConfig, Classifier, HoeffdingTree, HoeffdingTreeConfig, MaxFeatures, NaiveBayes, OzaBag,
    PrequentialEvaluator, Schema,
};

fn arf(d: &Dataset, cfg: ArfConfig) -> AdaptiveRandomForest {
    AdaptiveRandomForest::new(Arc::new(d.schema.clone()), cfg).unwrap()
}

fn small_arf() -> ArfConfig {
    ArfConfig { n_trees: 10, ..ArfConfig::default() }
}

/// Probabilities of a full prequential run through the block API.
fn block_probas(model: &mut dyn Classifier, d: &Dataset) -> Vec<f64> {
    let mut p = vec![0.0; d.n_rows() * d.schema.n_classes()];
    model.prequential_block(&d.x, &d.y, None, &mut p);
    p
}

/// Same run through the per-sample API (predict, then learn).
fn sample_probas(model: &mut dyn Classifier, d: &Dataset) -> Vec<f64> {
    let k = d.schema.n_classes();
    let mut p = vec![0.0; d.n_rows() * k];
    for i in 0..d.n_rows() {
        model.predict_proba_into(d.row(i), &mut p[i * k..(i + 1) * k]);
        model.learn(d.row(i), d.y[i] as usize, 1.0);
    }
    p
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn accuracy(model: &mut dyn Classifier, d: &Dataset) -> f64 {
    let mut e = PrequentialEvaluator::new(d.schema.n_classes(), 0);
    e.process(model, &d.x, &d.y, None).unwrap();
    e.cumulative().accuracy()
}

#[test]
fn ozabag_is_reproducible_and_seed_sensitive() {
    let d = rbf(6000, 6, 3, 9, 0, 1);
    let schema = Arc::new(d.schema.clone());
    let make = |seed| {
        let base = HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
        OzaBag::new(schema.clone(), base, 8, 1.0, seed).unwrap()
    };
    let a = block_probas(&mut make(5), &d);
    let b = block_probas(&mut make(5), &d);
    let c = block_probas(&mut make(6), &d);
    assert_eq!(bits(&a), bits(&b));
    assert_ne!(bits(&a), bits(&c));
    for p in a.chunks_exact(3) {
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
}

#[test]
fn ozabag_block_api_equals_per_sample_api_and_is_thread_independent() {
    let d = rbf(5000, 6, 3, 9, 0, 2);
    let schema = Arc::new(d.schema.clone());
    let make = |jobs| {
        let base = HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
        OzaBag::with_jobs(schema.clone(), base, 6, 1.0, 3, jobs).unwrap()
    };
    let per_sample = sample_probas(&mut make(1), &d);
    assert_eq!(bits(&per_sample), bits(&block_probas(&mut make(1), &d)));
    assert_eq!(bits(&per_sample), bits(&block_probas(&mut make(3), &d)));
}

#[test]
fn ozabag_reuses_any_base_learner_and_helps_trees() {
    // Bagging identical deterministic NB models with integer weights changes
    // little; bagging trees should not hurt on a stationary problem.
    // Averaged over seeds; tolerance 2 points for run-to-run variation.
    let mut gain = 0.0;
    for seed in 0..5u64 {
        let d = rbf(15_000, 8, 4, 16, 0, 60 + seed);
        let schema = Arc::new(d.schema.clone());
        let mut nb_bag = OzaBag::new(schema.clone(), NaiveBayes::new(schema.clone()), 5, 1.0, seed).unwrap();
        let nb_acc = accuracy(&mut nb_bag, &d);
        let single_nb = accuracy(&mut NaiveBayes::new(schema.clone()), &d);
        assert!((nb_acc - single_nb).abs() < 0.03, "nb {single_nb} bag {nb_acc}");

        let tree = HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
        let single = accuracy(&mut tree.clone(), &d);
        let mut bag = OzaBag::new(schema.clone(), tree, 10, 1.0, seed).unwrap();
        gain += accuracy(&mut bag, &d) - single;
        assert_eq!(bag.n_members(), 10);
    }
    assert!(gain / 5.0 > -0.02, "mean gain of bagging over a single tree: {}", gain / 5.0);
}

#[test]
fn ozabag_rejects_bad_arguments() {
    let schema = Arc::new(Schema::numeric(2, 2).unwrap());
    let other = Arc::new(Schema::numeric(3, 2).unwrap());
    let nb = NaiveBayes::new(schema.clone());
    assert!(OzaBag::new(schema.clone(), nb.clone(), 0, 1.0, 1).is_err());
    assert!(OzaBag::new(schema.clone(), nb.clone(), 3, 0.0, 1).is_err());
    assert!(OzaBag::new(other, nb, 3, 1.0, 1).is_err());
}

#[test]
fn arf_is_reproducible_and_seed_sensitive() {
    let d = sea(6000, 2000, 0.05, 4);
    let run = |seed| bits(&block_probas(&mut arf(&d, ArfConfig { seed, ..small_arf() }), &d));
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
}

/// The three execution modes must agree bit for bit: per-sample API, block
/// API on one thread, block API on several threads — including drifts,
/// warnings and tree replacements along the way.
#[test]
fn arf_sequential_parallel_and_per_sample_are_identical() {
    let d = sea(12_000, 3000, 0.05, 9);
    let reference = {
        let mut m = arf(&d, small_arf());
        let p = sample_probas(&mut m, &d);
        assert!(m.n_drifts() > 0, "the comparison must cover tree replacements");
        (bits(&p), m.n_drifts(), m.n_warnings())
    };
    for jobs in [1usize, 2, 4] {
        let mut m = arf(&d, ArfConfig { n_jobs: jobs, ..small_arf() });
        assert_eq!(m.n_jobs(), jobs);
        let p = block_probas(&mut m, &d);
        assert_eq!(bits(&p), reference.0, "n_jobs = {jobs}");
        assert_eq!((m.n_drifts(), m.n_warnings()), (reference.1, reference.2));
        assert_eq!(m.instances_seen(), d.n_rows() as u64);
    }
    // Cutting the stream into uneven blocks changes nothing either.
    let mut m = arf(&d, ArfConfig { n_jobs: 2, ..small_arf() });
    let k = 2;
    let mut p = vec![0.0; d.n_rows() * k];
    let mut start = 0usize;
    for len in [1usize, 7, 255, 256, 257, 1000, 5000, usize::MAX] {
        let end = (start.saturating_add(len)).min(d.n_rows());
        m.prequential_block(&d.x[start * 3..end * 3], &d.y[start..end], None, &mut p[start * k..end * k]);
        start = end;
    }
    assert_eq!(bits(&p), reference.0);
}

/// Walk an abrupt-drift stream one instance at a time and check the ARF
/// life cycle on every tree: a warning starts a background tree, the
/// background tree is trained while it waits, and a drift swaps it in.
#[test]
fn arf_trains_background_trees_and_replaces_on_drift() {
    let d = sea(16_000, 4000, 0.0, 12);
    let mut m = arf(&d, small_arf());
    let n = m.n_trees();
    let mut prev: Vec<_> = (0..n).map(|i| m.tree_info(i)).collect();
    let (mut warnings, mut swaps, mut resets, mut bkg_grew) = (0, 0, 0, 0);
    for i in 0..d.n_rows() {
        m.learn(d.row(i), d.y[i] as usize, 1.0);
        for t in 0..n {
            let now = m.tree_info(t);
            let before = prev[t];
            if now.n_warnings > before.n_warnings {
                warnings += 1;
                assert_eq!(now.last_warning_on, i as u64 + 1);
                if now.n_drifts == before.n_drifts {
                    assert!(now.has_background, "a warning must leave a background tree");
                    assert_eq!(now.background_instances, 0, "background tree starts empty");
                }
            }
            if before.has_background && now.has_background && now.background_instances > before.background_instances {
                bkg_grew += 1;
            }
            if now.n_drifts > before.n_drifts {
                assert_eq!(now.created_on, i as u64 + 1);
                assert_eq!(now.last_drift_on, i as u64 + 1);
                assert!(!now.has_background, "the background tree is consumed by the swap");
                assert_eq!(now.accuracy, 0.0, "the tree's evaluator restarts");
                if before.has_background {
                    swaps += 1;
                    // The promoted tree is the background tree: it keeps what
                    // it learned (this instance included). If a warning fired
                    // at this same step, it first replaced the background tree
                    // by a new, empty one, which is what gets promoted.
                    let expected = if now.n_warnings > before.n_warnings { 0 } else { before.background_instances + 1 };
                    assert_eq!(now.tree_instances, expected);
                } else {
                    resets += 1;
                    assert_eq!(now.tree_instances, 0);
                }
                assert!(now.tree_instances < before.tree_instances);
            }
            prev[t] = now;
        }
    }
    assert!(warnings > 0 && swaps > 0, "warnings {warnings} swaps {swaps} resets {resets}");
    assert!(bkg_grew > 100, "background trees must be trained while waiting: {bkg_grew}");
    assert_eq!(m.n_drifts(), (swaps + resets) as u64);
}

#[test]
fn arf_options_change_behaviour_as_documented() {
    let d = sea(12_000, 3000, 0.0, 14);
    // No drift detection: no drifts, no warnings, no background trees.
    let mut plain = arf(&d, ArfConfig { drift_detection: false, ..small_arf() });
    accuracy(&mut plain, &d);
    assert_eq!((plain.n_drifts(), plain.n_warnings()), (0, 0));
    // No background learner: drifts reset trees, warnings are not tracked.
    let mut no_bkg = arf(&d, ArfConfig { background_learner: false, ..small_arf() });
    accuracy(&mut no_bkg, &d);
    assert!(no_bkg.n_drifts() > 0);
    assert_eq!(no_bkg.n_warnings(), 0);
    assert!((0..no_bkg.n_trees()).all(|i| !no_bkg.tree_info(i).has_background));

    // Subspace size follows MOA's rounding rules.
    let wide = rbf(10, 10, 2, 4, 0, 1);
    let sub = |mf| arf(&wide, ArfConfig { max_features: mf, n_trees: 1, ..ArfConfig::default() }).subspace_size();
    assert_eq!(sub(MaxFeatures::Fraction(0.6)), 6);
    assert_eq!(sub(MaxFeatures::Sqrt), 4); // round(sqrt(10)) + 1
    assert_eq!(sub(MaxFeatures::Fixed(3)), 3);
    assert_eq!(sub(MaxFeatures::Fixed(99)), 10);
    assert_eq!(sub(MaxFeatures::All), 10);
    assert!(AdaptiveRandomForest::new(Arc::new(wide.schema.clone()), ArfConfig { n_trees: 0, ..ArfConfig::default() }).is_err());
    assert!(AdaptiveRandomForest::new(
        Arc::new(wide.schema.clone()),
        ArfConfig { max_features: MaxFeatures::Fraction(1.5), ..ArfConfig::default() }
    )
    .is_err());
}

/// After an abrupt concept change, ARF must recover while a forest without
/// drift handling keeps voting with stale statistics. The drift is a label
/// reversal at t = 10_000 (the hardest case for a static model: everything
/// it knows is now wrong). Measured on the 4000 instances that follow,
/// averaged over 5 seeds.
#[test]
fn arf_adapts_to_abrupt_drift_better_than_a_static_forest() {
    let (mut adaptive, mut frozen) = (0.0, 0.0);
    for seed in 0..5u64 {
        let mut d = sea(14_000, usize::MAX, 0.0, 200 + seed);
        d.y[10_000..].iter_mut().for_each(|c| *c ^= 1);
        let post = |cfg: ArfConfig| {
            let mut m = arf(&d, cfg);
            let mut e = PrequentialEvaluator::new(2, 2000);
            e.process(&mut m, &d.x, &d.y, None).unwrap();
            // windows end at 2000, ..., 14000; the last two follow the drift
            let w = e.windows();
            assert!(w[4].accuracy > 0.9, "pre-drift accuracy {}", w[4].accuracy);
            (w[5].accuracy + w[6].accuracy) / 2.0
        };
        adaptive += post(ArfConfig { seed, ..small_arf() });
        frozen += post(ArfConfig { seed, drift_detection: false, ..small_arf() });
    }
    let (adaptive, frozen) = (adaptive / 5.0, frozen / 5.0);
    println!("post-drift accuracy: adaptive {adaptive:.4}, static {frozen:.4}");
    // Measured: adaptive 0.969 vs static 0.889 (the static forest partly
    // recovers because its leaves keep learning); require a 5-point gap.
    assert!(adaptive > frozen + 0.05, "adaptive {adaptive} vs static {frozen}");
    assert!(adaptive > 0.85, "adaptive {adaptive}");
}

/// Every tree draws its own feature subspaces, so the roots of the forest
/// split on many different features.
#[test]
fn arf_trees_have_independent_subspaces() {
    let d = rbf(3000, 20, 4, 12, 0, 5);
    let mut m = arf(&d, ArfConfig { n_trees: 12, max_features: MaxFeatures::Fixed(2), drift_detection: false, ..ArfConfig::default() });
    accuracy(&mut m, &d);
    let roots = (0..12).filter_map(|i| m.tree(i).split_features().first().copied()).collect::<std::collections::BTreeSet<_>>();
    assert!(roots.len() > 4, "independent subspaces: {roots:?}");
}

#[test]
fn ensembles_before_training_are_uniform() {
    let d = sea(10, 10, 0.0, 1);
    let m = arf(&d, small_arf());
    let mut p = [0.0; 2];
    assert!(!m.votes_into(d.row(0), &mut p));
    m.predict_proba_into(d.row(0), &mut p);
    assert_eq!(p, [0.5, 0.5]);
    assert_eq!(m.predict(d.row(0)), 0);
    let mut m = arf(&d, small_arf());
    accuracy(&mut m, &d);
    m.reset();
    assert_eq!(m.instances_seen(), 0);
    assert!(!m.votes_into(d.row(0), &mut p));
}

/// Streaming Random Patches: one feature subset per tree, dealt so that all
/// subsets are used equally when they can be enumerated.
#[test]
fn streaming_random_patches_uses_one_balanced_subset_per_tree() {
    use fugaxml::Persist;
    let d = fugaxml::data::mixed(6_000, 0.0, 9);
    let schema = Arc::new(d.schema.clone());
    let cfg = ArfConfig { n_trees: 30, ..ArfConfig::streaming_random_patches() };
    assert!(cfg.subspace_per_tree && cfg.drift_delta == 1e-5 && cfg.warning_delta == 1e-4);
    let mut srp = AdaptiveRandomForest::new(schema.clone(), cfg.clone()).unwrap();
    let mut arf = AdaptiveRandomForest::new(schema, ArfConfig { n_trees: 30, ..Default::default() }).unwrap();
    for i in 0..d.n_rows() {
        srp.learn(d.row(i), d.y[i] as usize, 1.0);
        arf.learn(d.row(i), d.y[i] as usize, 1.0);
    }
    // 6 features, 60 % -> 4 per tree: C(6,4) = 15 subsets, 30 trees -> each twice.
    assert_eq!(srp.subspace_size(), 4);
    let mut counts = std::collections::BTreeMap::new();
    for t in 0..30 {
        let f = srp.tree(t).tree_features().expect("every tree has its own subset").to_vec();
        assert_eq!(f.len(), 4);
        assert!(f.windows(2).all(|w| w[0] < w[1]));
        // No split may use a feature outside the tree's subset.
        assert!(srp.tree(t).split_features().iter().all(|s| f.contains(&(*s as u32))), "tree {t}");
        *counts.entry(f).or_insert(0) += 1;
        assert!(arf.tree(t).tree_features().is_none());
    }
    if srp.n_drifts() == 0 {
        assert_eq!(counts.len(), 15);
        assert!(counts.values().all(|c| *c == 2), "{counts:?}");
    }
    // The subsets survive a save/load round trip.
    let again = AdaptiveRandomForest::from_bytes(&srp.to_bytes().unwrap()).unwrap();
    for t in 0..30 {
        assert_eq!(again.tree(t).tree_features(), srp.tree(t).tree_features());
    }
    let mut p = [[0.0; 3]; 2];
    srp.predict_proba_into(d.row(0), &mut p[0]);
    again.predict_proba_into(d.row(0), &mut p[1]);
    assert_eq!(p[0], p[1]);
}

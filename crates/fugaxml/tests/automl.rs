//! Online AutoML: block API == per-instance API, thread invariance,
//! persistence and basic behaviour.
use std::sync::Arc;

use fugaxml::{
    data, AlgorithmSpec, AutoClass, AutoClassConfig, BanditClassifier, Classifier, HoeffdingTree, HoeffdingTreeConfig,
    Knn, ModelFactory, NaiveBayes, ParamKind, ParamSpec, Persist, Schema, SuccessiveHalving,
};

fn ht(schema: &Arc<Schema>, grace: f64, conf: f64) -> HoeffdingTree {
    let cfg = HoeffdingTreeConfig { grace_period: grace, split_confidence: conf, ..HoeffdingTreeConfig::default() };
    HoeffdingTree::new(schema.clone(), cfg).unwrap()
}

fn pool(schema: &Arc<Schema>) -> Vec<HoeffdingTree> {
    let mut v = Vec::new();
    for g in [50.0, 200.0, 400.0] {
        for c in [1e-3, 0.1, 0.5] {
            v.push(ht(schema, g, c));
        }
    }
    v
}

/// Per-instance prequential loop through the public per-sample API.
fn per_instance<M: Classifier>(m: &mut M, xs: &[f64], ys: &[u32]) -> Vec<f64> {
    let nf = m.schema().n_features();
    let k = m.schema().n_classes();
    let mut out = vec![0.0; ys.len() * k];
    for (i, (x, &y)) in xs.chunks_exact(nf).zip(ys).enumerate() {
        m.predict_proba_into(x, &mut out[i * k..(i + 1) * k]);
        m.learn(x, y as usize, 1.0);
    }
    out
}

fn block<M: Classifier>(m: &mut M, xs: &[f64], ys: &[u32]) -> Vec<f64> {
    let k = m.schema().n_classes();
    let mut out = vec![0.0; ys.len() * k];
    // Uneven calls, to cross the internal boundaries at arbitrary places.
    let nf = m.schema().n_features();
    let mut start = 0;
    for len in [1usize, 7, 300, 1, 999, 2500].iter().cycle() {
        if start >= ys.len() {
            break;
        }
        let end = (start + len).min(ys.len());
        m.prequential_block(&xs[start * nf..end * nf], &ys[start..end], None, &mut out[start * k..end * k]);
        start = end;
    }
    out
}

fn accuracy(proba: &[f64], ys: &[u32]) -> f64 {
    let k = proba.len() / ys.len();
    let ok = proba.chunks_exact(k).zip(ys).filter(|(p, &y)| fugaxml::argmax(p) == y as usize).count();
    ok as f64 / ys.len() as f64
}

#[test]
fn successive_halving_block_equals_per_instance_and_threads() {
    let d = data::sea(6_000, 2_000, 0.1, 7);
    let s = Arc::new(d.schema.clone());
    let mut a = SuccessiveHalving::new(pool(&s), None, Some(12_000), 2.0, 1, 1).unwrap();
    let mut b = SuccessiveHalving::new(pool(&s), None, Some(12_000), 2.0, 1, 1).unwrap();
    let mut c = SuccessiveHalving::new(pool(&s), None, Some(12_000), 2.0, 1, 4).unwrap();
    let pa = per_instance(&mut a, &d.x, &d.y);
    let pb = block(&mut b, &d.x, &d.y);
    let pc = block(&mut c, &d.x, &d.y);
    assert_eq!(pa, pb);
    assert_eq!(pa, pc);
    assert_eq!(a.best_index(), b.best_index());
    assert_eq!(a.rankings(), c.rankings());
    assert_eq!(a.n_active(), 1);
    // 9 models, eta 2: ceil(log2 9) = 4 rungs, r0 = floor(12000 / (9 * 4)) = 333.
    assert_eq!(a.n_rungs(), 4);
    assert!(a.budget_used() <= 12_000);
    let bytes = a.to_bytes().unwrap();
    let back = SuccessiveHalving::<HoeffdingTree>::from_bytes(&bytes).unwrap();
    assert_eq!(back.accuracies(), a.accuracies());
}

#[test]
fn successive_halving_budget_from_max_instances() {
    let d = data::sea(10, 10, 0.0, 1);
    let s = Arc::new(d.schema.clone());
    let sh = SuccessiveHalving::new(pool(&s), Some(1000), Some(5), 2.0, 1, 1).unwrap();
    assert_eq!(sh.budget(), 9000); // ceil(2 * 9 * 1000 / 2)
    assert!(SuccessiveHalving::new(pool(&s), None, None, 1.0, 1, 1).is_err());
}

#[test]
fn bandit_block_equals_per_instance_and_is_seeded() {
    let d = data::sea(5_000, 2_000, 0.1, 3);
    let s = Arc::new(d.schema.clone());
    let mut a = BanditClassifier::new(pool(&s), 0.2, 50, 11).unwrap();
    let mut b = BanditClassifier::new(pool(&s), 0.2, 50, 11).unwrap();
    let pa = per_instance(&mut a, &d.x, &d.y);
    let pb = block(&mut b, &d.x, &d.y);
    assert_eq!(pa, pb);
    assert_eq!(a.counts(), b.counts());
    // Burn-in = 50 rounds over all 9 arms, then one pull per round.
    assert_eq!(a.total_pulls(), 50 * 9 + (5_000 - 50));
    let mut c = BanditClassifier::new(pool(&s), 0.2, 50, 12).unwrap();
    block(&mut c, &d.x, &d.y);
    assert_ne!(a.counts(), c.counts());
    let back = BanditClassifier::<HoeffdingTree>::from_bytes(&a.to_bytes().unwrap()).unwrap();
    assert_eq!(back.rewards(), a.rewards());
}

#[test]
fn bandit_without_exploration_pulls_the_best_arm() {
    let d = data::sea(2_000, 2_000, 0.0, 5);
    let s = Arc::new(d.schema.clone());
    let mut a = BanditClassifier::new(pool(&s), 0.0, 10, 1).unwrap();
    per_instance(&mut a, &d.x, &d.y);
    let best = a.best_arm();
    // After the burn-in only the leading arm is pulled.
    assert!(a.counts()[best] > 1_000);
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Factory {
    schema: Arc<Schema>,
}

#[derive(serde::Serialize, serde::Deserialize)]
enum Model {
    Ht(HoeffdingTree),
    Knn(Knn),
    Nb(NaiveBayes),
}

impl Classifier for Model {
    fn schema(&self) -> &Schema {
        match self {
            Model::Ht(m) => m.schema(),
            Model::Knn(m) => m.schema(),
            Model::Nb(m) => m.schema(),
        }
    }
    fn learn(&mut self, x: &[f64], y: usize, w: f64) {
        match self {
            Model::Ht(m) => m.learn(x, y, w),
            Model::Knn(m) => m.learn(x, y, w),
            Model::Nb(m) => m.learn(x, y, w),
        }
    }
    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        match self {
            Model::Ht(m) => m.votes_into(x, out),
            Model::Knn(m) => m.votes_into(x, out),
            Model::Nb(m) => m.votes_into(x, out),
        }
    }
    fn reset(&mut self) {
        match self {
            Model::Ht(m) => m.reset(),
            Model::Knn(m) => m.reset(),
            Model::Nb(m) => m.reset(),
        }
    }
    fn model_bytes(&self) -> usize {
        0
    }
}

impl Persist for Model {
    fn kind() -> String {
        "test_model".into()
    }
}

impl ModelFactory<Model> for Factory {
    fn build(&mut self, algorithm: usize, p: &[f64]) -> Option<Model> {
        Some(match algorithm {
            0 => Model::Ht(ht(&self.schema, p[0], p[1])),
            1 => Model::Knn(Knn::new(self.schema.clone(), p[0] as usize, 1000).ok()?),
            _ => Model::Nb(NaiveBayes::new(self.schema.clone())),
        })
    }
}

fn specs() -> Vec<AlgorithmSpec> {
    vec![
        AlgorithmSpec {
            params: vec![
                ParamSpec { kind: ParamKind::Integer, default: 200.0, lo: 10.0, hi: 200.0 },
                ParamSpec { kind: ParamKind::Float, default: 0.01, lo: 1e-4, hi: 1.0 },
            ],
        },
        AlgorithmSpec { params: vec![ParamSpec { kind: ParamKind::Integer, default: 10.0, lo: 2.0, hi: 30.0 }] },
        AlgorithmSpec { params: vec![] },
    ]
}

fn autoclass(s: &Arc<Schema>, cfg: AutoClassConfig) -> AutoClass<Model, Factory> {
    AutoClass::new(specs(), cfg, Factory { schema: s.clone() }).unwrap()
}

#[test]
fn autoclass_block_equals_per_instance_threads_and_persistence() {
    let d = data::sea(6_000, 2_000, 0.1, 9);
    let s = Arc::new(d.schema.clone());
    for (use_test, active) in [(true, 1), (false, 1), (true, 3)] {
        let cfg = AutoClassConfig {
            window_size: 500,
            use_test_ensemble: use_test,
            active_classifiers: active,
            weight_classifiers: active > 1,
            ..AutoClassConfig::default()
        };
        let mut a = autoclass(&s, cfg.clone());
        let mut b = autoclass(&s, cfg.clone());
        let mut c = autoclass(&s, AutoClassConfig { n_jobs: 4, ..cfg.clone() });
        let pa = per_instance(&mut a, &d.x, &d.y);
        let pb = block(&mut b, &d.x, &d.y);
        let pc = block(&mut c, &d.x, &d.y);
        assert_eq!(pa, pb, "use_test={use_test} active={active}");
        assert_eq!(pa, pc);
        assert_eq!(a.windows(), 12);
        assert!(a.ensemble().len() <= 10);
        let params: Vec<_> = a.ensemble().iter().map(|m| m.params().to_vec()).collect();
        let back = AutoClass::<Model, Factory>::from_bytes(&a.to_bytes().unwrap()).unwrap();
        assert_eq!(params, back.ensemble().iter().map(|m| m.params().to_vec()).collect::<Vec<_>>());
    }
}

#[test]
fn autoclass_keeps_protected_members_and_beats_its_worst_default() {
    let d = data::sea(10_000, 10_000, 0.1, 4);
    let s = Arc::new(d.schema.clone());
    let mut a = autoclass(&s, AutoClassConfig { window_size: 500, ..AutoClassConfig::default() });
    let pa = block(&mut a, &d.x, &d.y);
    // The three defaults are kept (keep_initial_configurations).
    assert_eq!(a.ensemble().iter().filter(|m| m.is_default()).count(), 3);
    assert_eq!(a.ensemble().len(), 10);
    let mut nb = NaiveBayes::new(s.clone());
    let pn = block(&mut nb, &d.x, &d.y);
    let mut knn = Knn::new(s.clone(), 10, 1000).unwrap();
    let pk = block(&mut knn, &d.x, &d.y);
    let worst = accuracy(&pn, &d.y).min(accuracy(&pk, &d.y));
    assert!(accuracy(&pa, &d.y) > worst, "{} vs {}", accuracy(&pa, &d.y), worst);
    // Same seed, same run; another seed, other configurations.
    let mut b = autoclass(&s, AutoClassConfig { window_size: 500, ..AutoClassConfig::default() });
    assert_eq!(block(&mut b, &d.x, &d.y), pa);
    // (Tunable algorithms only: children of Naive Bayes are all identical.)
    let tunable = |seed| {
        let cfg = AutoClassConfig { window_size: 500, seed, ..AutoClassConfig::default() };
        let mut m = AutoClass::new(specs()[..2].to_vec(), cfg, Factory { schema: s.clone() }).unwrap();
        block(&mut m, &d.x, &d.y);
        m.ensemble().iter().map(|m| m.params().to_vec()).collect::<Vec<_>>()
    };
    assert_eq!(tunable(0), tunable(0));
    assert_ne!(tunable(0), tunable(5));
}

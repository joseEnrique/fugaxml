//! Criterion microbenchmarks.
//!
//! Stream benchmarks walk a 200k-row stationary RBF stream cyclically with a
//! model pre-trained on the first 50k rows, so they measure steady-state
//! cost per instance (throughput is reported in elements = instances).
//!
//! Run: `cargo bench -p fugaxml` (add `-- <filter>` to select).

use std::hint::black_box;
use std::sync::Arc;

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use fugaxml::data::{rbf, read_arff, Dataset};
use fugaxml::observers::GaussCell;
use fugaxml::{
    AdaptiveRandomForest, Adwin, ArfConfig, Classifier, HoeffdingTree, HoeffdingTreeConfig, LeafPrediction, NaiveBayes,
    OzaBag, Rng,
};

const BATCH: usize = 1000;
const PRETRAIN: usize = 50_000;

fn dataset() -> Dataset {
    rbf(200_000, 20, 5, 50, 0, 1)
}

/// Cyclic cursor over the rows after the pre-training prefix.
struct Cursor {
    pos: usize,
}

impl Cursor {
    fn next(&mut self, d: &Dataset) -> std::ops::Range<usize> {
        if self.pos + BATCH > d.n_rows() {
            self.pos = PRETRAIN;
        }
        let r = self.pos..self.pos + BATCH;
        self.pos += BATCH;
        r
    }
}

fn pretrain(model: &mut dyn Classifier, d: &Dataset) {
    for i in 0..PRETRAIN {
        model.learn(d.row(i), d.y[i] as usize, 1.0);
    }
}

fn bench_model(c: &mut Criterion, name: &str, d: &Dataset, mut make: impl FnMut() -> Box<dyn Classifier>) {
    let nf = d.schema.n_features();
    let k = d.schema.n_classes();
    let mut g = c.benchmark_group(name);
    g.throughput(Throughput::Elements(BATCH as u64));

    let mut model = make();
    pretrain(model.as_mut(), d);
    let mut cur = Cursor { pos: PRETRAIN };
    g.bench_function("predict", |b| {
        b.iter(|| {
            let r = cur.next(d);
            let mut acc = 0usize;
            for i in r {
                acc += model.predict(black_box(d.row(i)));
            }
            acc
        })
    });

    let mut model = make();
    pretrain(model.as_mut(), d);
    let mut cur = Cursor { pos: PRETRAIN };
    g.bench_function("learn", |b| {
        b.iter(|| {
            for i in cur.next(d) {
                model.learn(black_box(d.row(i)), d.y[i] as usize, 1.0);
            }
        })
    });

    let mut model = make();
    pretrain(model.as_mut(), d);
    let mut cur = Cursor { pos: PRETRAIN };
    let mut proba = vec![0.0; BATCH * k];
    g.bench_function("prequential", |b| {
        b.iter(|| {
            let r = cur.next(d);
            model.prequential_block(&d.x[r.start * nf..r.end * nf], &d.y[r.clone()], None, &mut proba);
            black_box(proba[0])
        })
    });
    g.finish();
}

fn models(c: &mut Criterion) {
    let d = dataset();
    let schema = Arc::new(d.schema.clone());

    let s = schema.clone();
    bench_model(c, "naive_bayes", &d, || Box::new(NaiveBayes::new(s.clone())));

    for (name, lp) in [
        ("hoeffding_tree_nba", LeafPrediction::NaiveBayesAdaptive),
        ("hoeffding_tree_mc", LeafPrediction::MajorityClass),
    ] {
        let s = schema.clone();
        bench_model(c, name, &d, || {
            Box::new(HoeffdingTree::new(s.clone(), HoeffdingTreeConfig { leaf_prediction: lp, ..Default::default() }).unwrap())
        });
    }

    let s = schema.clone();
    bench_model(c, "ozabag_10", &d, || {
        let t = HoeffdingTree::new(s.clone(), HoeffdingTreeConfig::default()).unwrap();
        Box::new(OzaBag::new(s.clone(), t, 10, 1.0, 1).unwrap())
    });

    let s = schema.clone();
    bench_model(c, "arf_10", &d, || {
        Box::new(AdaptiveRandomForest::new(s.clone(), ArfConfig { n_trees: 10, ..Default::default() }).unwrap())
    });
}

fn primitives(c: &mut Criterion) {
    let mut r = Rng::new(1);
    let vals: Vec<f64> = (0..BATCH).map(|_| r.gaussian()).collect();

    let mut g = c.benchmark_group("primitives");
    g.throughput(Throughput::Elements(BATCH as u64));
    g.bench_function("gauss_cell_add", |b| {
        let mut cell = GaussCell::default();
        b.iter(|| {
            for &v in &vals {
                cell.add(black_box(v), 1.0);
            }
            cell.mean
        })
    });
    g.bench_function("rng_poisson_6", |b| {
        let mut r = Rng::new(2);
        b.iter(|| (0..BATCH).map(|_| r.poisson(6.0)).sum::<u32>())
    });
    let errs: Vec<f64> = (0..BATCH).map(|_| (r.next_f64() < 0.2) as u8 as f64).collect();
    g.bench_function("adwin_update", |b| {
        let mut a = Adwin::new(0.002).unwrap();
        b.iter(|| {
            let mut n = 0;
            for &e in &errs {
                n += a.add(black_box(e)) as u32;
            }
            n
        })
    });
    g.finish();
}

fn io(c: &mut Criterion) {
    // Reading + parsing + conversion to the dense f64 layout.
    let d = rbf(20_000, 20, 5, 50, 0, 1);
    let dir = std::env::temp_dir().join(format!("fugaxml-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rbf.arff");
    d.write_arff(&path, "rbf").unwrap();
    let mut g = c.benchmark_group("io");
    g.throughput(Throughput::Elements(d.n_rows() as u64));
    g.sample_size(20);
    g.bench_function("read_arff_20k_x_20", |b| b.iter(|| read_arff(&path).unwrap().y.len()));
    g.bench_function("validate_block", |b| {
        b.iter_batched(|| (), |_| d.schema.validate_block(&d.x, &d.y, None).unwrap(), BatchSize::SmallInput)
    });
    g.finish();
    std::fs::remove_dir_all(&dir).ok();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(30).measurement_time(std::time::Duration::from_secs(3)).warm_up_time(std::time::Duration::from_secs(1));
    targets = primitives, models, io
}
criterion_main!(benches);

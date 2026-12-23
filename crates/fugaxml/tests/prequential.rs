//! The prequential protocol: order of operations, absence of label leakage,
//! independence from block boundaries, and input validation.

use std::sync::Arc;

use fugaxml::data::{mixed, rbf};
use fugaxml::{Classifier, Error, HoeffdingTree, HoeffdingTreeConfig, NaiveBayes, PrequentialEvaluator, Rng, Schema};

/// Predicts the label it learned last and logs every call. If the evaluator
/// trained before predicting, this model would score 100%.
struct LastLabel {
    schema: Schema,
    last: usize,
    log: Vec<(char, u64)>,
}

impl Classifier for LastLabel {
    fn schema(&self) -> &Schema {
        &self.schema
    }
    fn learn(&mut self, x: &[f64], y: usize, _w: f64) {
        self.last = y;
        self.log.push(('L', x[0] as u64));
    }
    fn votes_into(&self, _x: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        out[self.last] = 1.0;
        true
    }
    fn predict_proba_into(&self, x: &[f64], out: &mut [f64]) {
        self.votes_into(x, out);
    }
    fn reset(&mut self) {}
    fn model_bytes(&self) -> usize {
        0
    }
    // Uses the default `prequential_block`, logging through `learn` only;
    // predictions are checked through the stored outputs.
}

#[test]
fn no_label_leakage_and_strict_test_then_train_order() {
    let n = 5000;
    let mut r = Rng::new(17);
    // Features carry only the row index; labels are pure noise.
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y: Vec<u32> = (0..n).map(|_| r.below(4)).collect();
    let mut m = LastLabel { schema: Schema::numeric(1, 4).unwrap(), last: 0, log: Vec::new() };
    let mut e = PrequentialEvaluator::new(4, 0).store_predictions(true);
    e.process(&mut m, &x, &y, None).unwrap();

    // Prediction i must be label i-1 (and class 0 for the very first one).
    let preds = e.predictions().unwrap();
    assert_eq!(preds[0], 0);
    for i in 1..n {
        assert_eq!(preds[i], y[i - 1], "prediction {i} saw a label it should not have");
    }
    let expected = (0..n).filter(|&i| if i == 0 { y[0] == 0 } else { y[i] == y[i - 1] }).count() as f64 / n as f64;
    assert_eq!(e.cumulative().accuracy(), expected);
    assert!(expected < 0.3, "noise labels: accuracy must stay near 1/4, got {expected}");
    // Every instance was learned exactly once, in stream order.
    assert_eq!(m.log.len(), n);
    assert!(m.log.iter().enumerate().all(|(i, (op, row))| *op == 'L' && *row == i as u64));
}

/// A real learner on noise labels cannot beat the majority rate either.
#[test]
fn real_models_do_not_beat_chance_on_noise() {
    for seed in 0..5u64 {
        let mut r = Rng::new(seed);
        let n = 20_000;
        let x: Vec<f64> = (0..n * 4).map(|_| r.gaussian()).collect();
        let y: Vec<u32> = (0..n).map(|_| r.below(2)).collect();
        let schema = Arc::new(Schema::numeric(4, 2).unwrap());
        let mut models: Vec<Box<dyn Classifier>> = vec![
            Box::new(NaiveBayes::new(schema.clone())),
            Box::new(HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig { grace_period: 50.0, ..Default::default() }).unwrap()),
        ];
        for m in models.iter_mut() {
            let mut e = PrequentialEvaluator::new(2, 0);
            e.process(m.as_mut(), &x, &y, None).unwrap();
            // Binomial(20000, 0.5): sd = 0.0035, so 0.52 is > 5 sd above chance.
            let acc = e.cumulative().accuracy();
            assert!(acc < 0.52, "seed {seed}: accuracy {acc} on pure noise");
            // Log loss cannot be meaningfully below ln 2 either.
            assert!(e.cumulative().log_loss() > 0.69, "log loss {}", e.cumulative().log_loss());
        }
    }
}

#[test]
fn results_do_not_depend_on_block_boundaries() {
    let d = rbf(7000, 5, 3, 8, 3000, 8);
    let schema = Arc::new(d.schema.clone());
    let whole = {
        let mut t = HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default()).unwrap();
        let mut e = PrequentialEvaluator::new(3, 500).store_predictions(true);
        e.process(&mut t, &d.x, &d.y, None).unwrap();
        e
    };
    let mut t = HoeffdingTree::new(schema, HoeffdingTreeConfig::default()).unwrap();
    let mut e = PrequentialEvaluator::new(3, 500).store_predictions(true);
    let mut start = 0usize;
    for len in [1usize, 2, 499, 1, 1024, 1025, 13, usize::MAX] {
        let end = start.saturating_add(len).min(d.n_rows());
        e.process(&mut t, &d.x[start * 5..end * 5], &d.y[start..end], None).unwrap();
        start = end;
    }
    assert_eq!(e.predictions(), whole.predictions());
    assert_eq!(e.cumulative(), whole.cumulative());
    assert_eq!(e.windows(), whole.windows());
}

#[test]
fn windows_partition_the_stream() {
    let d = rbf(4500, 5, 3, 8, 0, 3);
    let mut m = NaiveBayes::new(Arc::new(d.schema.clone()));
    let mut e = PrequentialEvaluator::new(3, 1000);
    e.process(&mut m, &d.x, &d.y, None).unwrap();
    assert_eq!(e.windows().len(), 4);
    assert_eq!(e.partial_window().n(), 500);
    assert_eq!(e.windows().iter().map(|w| w.end).collect::<Vec<_>>(), vec![1000, 2000, 3000, 4000]);
    let correct: f64 = e.windows().iter().map(|w| w.accuracy * w.n as f64).sum::<f64>()
        + e.partial_window().accuracy() * 500.0;
    assert!((correct / 4500.0 - e.cumulative().accuracy()).abs() < 1e-12);
    assert_eq!(e.cumulative().confusion_matrix().iter().sum::<u64>(), 4500);
    assert!(e.elapsed().as_nanos() > 0 && e.instances_per_second() > 0.0);
    // The first prediction comes from an untrained model: uniform, class 0.
    let mut fresh = NaiveBayes::new(Arc::new(d.schema.clone()));
    let mut e1 = PrequentialEvaluator::new(3, 0).store_predictions(true);
    e1.process(&mut fresh, &d.x[..5], &d.y[..1], None).unwrap();
    assert_eq!(e1.predictions().unwrap(), &[0]);
    assert!((e1.cumulative().log_loss() - 3.0f64.ln()).abs() < 1e-12);
}

#[test]
fn invalid_input_is_rejected_before_touching_the_model() {
    let d = mixed(100, 0.0, 1);
    let schema = Arc::new(d.schema.clone());
    let mut m = NaiveBayes::new(schema);
    let mut e = PrequentialEvaluator::new(3, 0);
    // Wrong number of feature values.
    assert!(matches!(e.process(&mut m, &d.x[..7], &d.y[..1], None), Err(Error::Shape { .. })));
    // Label out of range.
    let mut y = d.y.clone();
    y[40] = 3;
    assert!(matches!(e.process(&mut m, &d.x, &y, None), Err(Error::InvalidLabel { index: 40, label: 3, .. })));
    // Categorical value out of range / not an integer (feature 1 has 4 values).
    for bad in [4.0, -1.0, 1.5] {
        let mut x = d.x.clone();
        x[6 * 10 + 1] = bad;
        assert!(matches!(e.process(&mut m, &x, &d.y, None), Err(Error::InvalidCategory { row: 10, feature: 1, .. })));
    }
    // An infinite value, in a categorical feature or a numeric one.
    for feature in [1, 0] {
        let mut x = d.x.clone();
        x[6 * 10 + feature] = f64::NEG_INFINITY;
        assert_eq!(e.process(&mut m, &x, &d.y, None).unwrap_err(), Error::InfiniteValue { row: 10, feature });
    }
    // Bad weights.
    let mut w = vec![1.0; 100];
    w[3] = -1.0;
    assert!(matches!(e.process(&mut m, &d.x, &d.y, Some(&w)), Err(Error::InvalidWeight { index: 3, .. })));
    assert!(matches!(e.process(&mut m, &d.x, &d.y, Some(&w[..5])), Err(Error::Shape { .. })));
    // Evaluator / model class-count mismatch.
    let mut e2 = PrequentialEvaluator::new(5, 0);
    assert!(e2.process(&mut m, &d.x, &d.y, None).is_err());
    // Nothing was learned or counted by the failed calls.
    assert_eq!(e.cumulative().n(), 0);
    assert!(m.class_weights().iter().all(|w| *w == 0.0));
    // Missing values are valid input.
    let mut x = d.x.clone();
    x[1] = f64::NAN;
    e.process(&mut m, &x, &d.y, None).unwrap();
    assert_eq!(e.cumulative().n(), 100);
}

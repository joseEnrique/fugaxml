//! Online transfer learning: a frozen Chronos encoder and a Naive Bayes that
//! learns on its embeddings, evaluated test-then-train.
//!
//!     cargo run --release -p fugaxml-foundation --example transfer
//!
//! Downloads `amazon/chronos-t5-tiny` (33 MB) on the first run.

use fugaxml::rng::Rng;
use fugaxml::{Classifier, NaiveBayes};
use fugaxml_foundation::{from_pretrained, FoundationModel, LoadOptions, TransferClassifier};
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let encoder: Arc<dyn FoundationModel> = Arc::from(from_pretrained("amazon/chronos-t5-tiny", &LoadOptions::default())?);
    let info = encoder.info();
    println!("{} ({} parameters, licence {:?})", info.id, info.n_parameters, info.license);

    // What comes next in a series, from its past only.
    let past: Vec<f64> = (0..96).map(|t| 20.0 + 5.0 * (t as f64 / 6.0).sin()).collect();
    let forecast = encoder.as_forecaster().unwrap().forecast(&past, 6, 20, 1)?;
    println!("median forecast: {:.1?}", forecast.quantile(0.5));

    // Windows of 32 values: a sine wave (class 1) or a noisy line (class 0).
    let mut model = TransferClassifier::new(encoder, 32, 2, false, |schema| Ok(NaiveBayes::new(schema)))?;
    let (mut rng, mut correct, mut proba) = (Rng::new(1), 0, [0.0; 2]);
    for i in 1..=500 {
        let y = rng.below(2) as usize;
        let phase = 6.0 * rng.next_f64();
        let x: Vec<f64> = (0..32)
            .map(|t| 10.0 + if y == 1 { 3.0 * (t as f64 / 2.0 + phase).sin() } else { 0.1 * t as f64 } + 0.3 * rng.gaussian())
            .collect();
        if model.test_then_train(&x, y, 1.0, &mut proba) && fugaxml::argmax(&proba) == y {
            correct += 1;
        }
        if i % 100 == 0 {
            println!("{i} windows, accuracy so far {:.1} %", 100.0 * correct as f64 / i as f64);
        }
    }
    Ok(())
}

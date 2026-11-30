//! Minimal end-to-end example of the Rust API.
//!
//!     cargo run --release -p fugaxml --example quickstart

use std::sync::Arc;

use fugaxml::data::sea;
use fugaxml::{
    AdaptiveRandomForest, ArfConfig, Classifier, HoeffdingTree, HoeffdingTreeConfig, NaiveBayes, OzaBag,
    PrequentialEvaluator,
};

fn main() -> fugaxml::Result<()> {
    // 100k instances, the concept changes every 25k, 10% label noise.
    let data = sea(100_000, 25_000, 0.1, 42);
    let schema = Arc::new(data.schema.clone());

    let tree = HoeffdingTree::new(schema.clone(), HoeffdingTreeConfig::default())?;
    let mut models: Vec<(&str, Box<dyn Classifier>)> = vec![
        ("naive bayes", Box::new(NaiveBayes::new(schema.clone()))),
        ("hoeffding tree", Box::new(tree.clone())),
        ("ozabag x10", Box::new(OzaBag::new(schema.clone(), tree, 10, 1.0, 1)?)),
        ("arf x30", Box::new(AdaptiveRandomForest::new(schema.clone(), ArfConfig { n_trees: 30, ..Default::default() })?)),
    ];

    for (name, model) in models.iter_mut() {
        let mut eval = PrequentialEvaluator::new(schema.n_classes(), 25_000);
        eval.process(model.as_mut(), &data.x, &data.y, None)?;
        let m = eval.cumulative();
        let windows: Vec<String> = eval.windows().iter().map(|w| format!("{:.3}", w.accuracy)).collect();
        println!(
            "{name:<15} acc {:.4}  macro-F1 {:.4}  logloss {:.4}  {:>9.0} inst/s  {:>8} bytes  windows [{}]",
            m.accuracy(),
            m.macro_f1(),
            m.log_loss(),
            eval.instances_per_second(),
            model.model_bytes(),
            windows.join(", ")
        );
    }

    // Single-sample API.
    let mut nb = NaiveBayes::new(schema);
    let mut proba = [0.0; 2];
    nb.predict_proba_into(data.row(0), &mut proba);
    println!("before training: {proba:?}, predicted class {}", nb.predict(data.row(0)));
    for i in 0..1000 {
        nb.learn(data.row(i), data.y[i] as usize, 1.0);
    }
    nb.predict_proba_into(data.row(0), &mut proba);
    println!("after 1000 rows: {proba:?}");
    Ok(())
}

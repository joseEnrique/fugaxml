//! Diagnostic: per-tree vs ensemble accuracy and tree agreement early in a stream.
use std::sync::Arc;
use fugaxml::{data, AdaptiveRandomForest, ArfConfig, Classifier};

fn main() {
    let path = std::env::args().nth(1).expect("arff path");
    let n: usize = std::env::args().nth(2).map_or(2000, |v| v.parse().unwrap());
    let d = data::read_arff(path).unwrap();
    let mut m = AdaptiveRandomForest::new(Arc::new(d.schema.clone()), ArfConfig { n_trees: 10, ..Default::default() }).unwrap();
    let (mut ens, mut tree_ok, mut agree) = (0usize, vec![0usize; 10], 0usize);
    for i in 0..n {
        let (x, y) = (d.row(i), d.y[i] as usize);
        ens += (m.predict(x) == y) as usize;
        let p0 = m.tree(0).predict(x);
        for t in 0..10 {
            let p = m.tree(t).predict(x);
            tree_ok[t] += (p == y) as usize;
            agree += (p == p0) as usize;
        }
        m.learn(x, y, 1.0);
    }
    println!("fugaxml: ensemble {:.3}  trees {:?}  agreement with tree 0: {:.3}  nodes {:?}",
        ens as f64 / n as f64, tree_ok.iter().map(|c| (*c as f64 / n as f64 * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
        agree as f64 / (n * 10) as f64, (0..10).map(|t| m.tree(t).n_nodes()).collect::<Vec<_>>());
}

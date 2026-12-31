//! Trivial baselines every stream evaluation should be compared against.

use std::sync::Arc;

use crate::classifier::{normalize, Classifier};
use crate::schema::Schema;

/// Predicts the class distribution seen so far (argmax = majority class).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MajorityClass {
    schema: Arc<Schema>,
    counts: Vec<f64>,
}

impl MajorityClass {
    /// A model with no instance seen: all class counts are zero.
    pub fn new(schema: Arc<Schema>) -> Self {
        let k = schema.n_classes();
        Self { schema, counts: vec![0.0; k] }
    }
}

impl Classifier for MajorityClass {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, _x: &[f64], y: usize, weight: f64) {
        if weight > 0.0 {
            self.counts[y] += weight;
        }
    }

    fn votes_into(&self, _x: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&self.counts);
        normalize(out)
    }

    fn reset(&mut self) {
        self.counts.fill(0.0);
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.counts.capacity() * 8
    }
}

/// Predicts the label of the previous instance. On streams with temporal
/// dependence this baseline is hard to beat; it is what kappa-temporal
/// compares against.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NoChange {
    schema: Arc<Schema>,
    last: Option<u32>,
}

impl NoChange {
    /// A model with no label seen yet.
    pub fn new(schema: Arc<Schema>) -> Self {
        Self { schema, last: None }
    }
}

impl Classifier for NoChange {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, _x: &[f64], y: usize, weight: f64) {
        if weight > 0.0 {
            self.last = Some(y as u32);
        }
    }

    fn votes_into(&self, _x: &[f64], out: &mut [f64]) -> bool {
        match self.last {
            Some(y) => {
                out.fill(0.0);
                out[y as usize] = 1.0;
                true
            }
            None => false,
        }
    }

    fn reset(&mut self) {
        self.last = None;
    }

    fn model_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baselines_behave_as_defined() {
        let schema = Arc::new(Schema::numeric(1, 3).unwrap());
        let mut mc = MajorityClass::new(schema.clone());
        let mut nc = NoChange::new(schema);
        let mut p = [0.0; 3];
        assert!(!mc.votes_into(&[0.0], &mut p) && !nc.votes_into(&[0.0], &mut p));
        assert_eq!((mc.predict(&[0.0]), nc.predict(&[0.0])), (0, 0));
        for y in [2, 2, 1, 2, 0, 1] {
            mc.learn(&[0.0], y, 1.0);
            nc.learn(&[0.0], y, 1.0);
        }
        mc.predict_proba_into(&[0.0], &mut p);
        assert_eq!(p, [1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0]);
        assert_eq!((mc.predict(&[0.0]), nc.predict(&[0.0])), (2, 1));
        mc.learn(&[0.0], 0, 5.0);
        nc.learn(&[0.0], 0, 0.0); // zero weight is ignored
        assert_eq!((mc.predict(&[0.0]), nc.predict(&[0.0])), (0, 1));
        mc.reset();
        nc.reset();
        assert!(!mc.votes_into(&[0.0], &mut p) && !nc.votes_into(&[0.0], &mut p));
    }
}

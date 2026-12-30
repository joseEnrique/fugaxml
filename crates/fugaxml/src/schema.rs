//! Explicit description of the feature space and the label space.

use crate::error::{Error, Result};

/// Kind of one input feature.
///
/// Categorical values are encoded as `f64` holding an integer index in
/// `0..cardinality`. `NaN` means "missing" for both kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FeatureKind {
    /// A real number.
    Numeric,
    /// A category index in `0..n`, `n` being the number of categories held here.
    Categorical(u32),
}

/// Feature kinds plus the number of classes. Immutable once built.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Schema {
    kinds: Vec<FeatureKind>,
    n_classes: usize,
    has_categorical: bool,
}

impl Schema {
    /// Classification schema; fails with no feature, fewer than two classes, a categorical
    /// feature of cardinality 0 or more features or classes than fit in 31 bits.
    pub fn new(kinds: Vec<FeatureKind>, n_classes: usize) -> Result<Self> {
        if kinds.is_empty() {
            return Err(Error::InvalidConfig("schema needs at least one feature".into()));
        }
        if n_classes < 2 {
            return Err(Error::InvalidConfig("schema needs at least two classes".into()));
        }
        if kinds.len() > u32::MAX as usize / 2 || n_classes > u32::MAX as usize / 2 {
            return Err(Error::InvalidConfig("schema too large".into()));
        }
        for (i, k) in kinds.iter().enumerate() {
            if let FeatureKind::Categorical(c) = k {
                if *c == 0 {
                    return Err(Error::InvalidConfig(format!(
                        "categorical feature {i} has cardinality 0"
                    )));
                }
            }
        }
        let has_categorical = kinds.iter().any(|k| matches!(k, FeatureKind::Categorical(_)));
        Ok(Self { kinds, n_classes, has_categorical })
    }

    /// Feature schema of a regression problem (no classes).
    pub fn regression(kinds: Vec<FeatureKind>) -> Result<Self> {
        let mut s = Self::new(kinds, 2)?;
        s.n_classes = 0;
        Ok(s)
    }

    /// Schema with `n_features` numeric features.
    pub fn numeric(n_features: usize, n_classes: usize) -> Result<Self> {
        Self::new(vec![FeatureKind::Numeric; n_features], n_classes)
    }

    /// Number of input features.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.kinds.len()
    }

    /// Number of classes (0 for a regression schema).
    #[inline]
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// Kind of every feature, in order.
    #[inline]
    pub fn kinds(&self) -> &[FeatureKind] {
        &self.kinds
    }

    /// Kind of feature `feature`; panics when out of range.
    #[inline]
    pub fn kind(&self, feature: usize) -> FeatureKind {
        self.kinds[feature]
    }

    /// `true` when at least one feature is categorical.
    pub fn has_categorical(&self) -> bool {
        self.has_categorical
    }

    /// Validates one instance (length, categorical ranges, label).
    pub fn validate_instance(&self, x: &[f64], y: usize) -> Result<()> {
        if x.len() != self.kinds.len() {
            return Err(Error::Shape { what: "x", expected: self.kinds.len(), got: x.len() });
        }
        if y >= self.n_classes {
            return Err(Error::InvalidLabel { index: 0, label: y as u64, n_classes: self.n_classes });
        }
        self.validate_features(x)
    }

    /// Validates a row-major block of features (length, no infinite value, categorical ranges).
    pub fn validate_features(&self, xs: &[f64]) -> Result<()> {
        let nf = self.kinds.len();
        if xs.len() % nf != 0 {
            return Err(Error::Shape { what: "X", expected: (xs.len() / nf + 1) * nf, got: xs.len() });
        }
        // One infinite value is enough to leave a linear model or a distance without a finite answer for good.
        if let Some(at) = first_infinite(xs) {
            return Err(Error::InfiniteValue { row: at / nf, feature: at % nf });
        }
        if !self.has_categorical {
            return Ok(());
        }
        for (f, k) in self.kinds.iter().enumerate() {
            if let FeatureKind::Categorical(card) = *k {
                for (row, r) in xs.chunks_exact(nf).enumerate() {
                    let v = r[f];
                    // NaN is "missing"; everything else must be an in-range integer.
                    if !v.is_nan() && !(v >= 0.0 && v < card as f64 && v == v.trunc()) {
                        return Err(Error::InvalidCategory { row, feature: f, value: v, cardinality: card });
                    }
                }
            }
        }
        Ok(())
    }

    /// Validates labels of a block.
    pub fn validate_labels(&self, ys: &[u32]) -> Result<()> {
        for (i, &y) in ys.iter().enumerate() {
            if y as usize >= self.n_classes {
                return Err(Error::InvalidLabel { index: i, label: y as u64, n_classes: self.n_classes });
            }
        }
        Ok(())
    }

    /// Validates a full block: shapes, categorical values, labels and weights.
    pub fn validate_block(&self, xs: &[f64], ys: &[u32], weights: Option<&[f64]>) -> Result<()> {
        let nf = self.kinds.len();
        if xs.len() != ys.len() * nf {
            return Err(Error::Shape { what: "X", expected: ys.len() * nf, got: xs.len() });
        }
        self.validate_features(xs)?;
        self.validate_labels(ys)?;
        if let Some(w) = weights {
            if w.len() != ys.len() {
                return Err(Error::Shape { what: "weights", expected: ys.len(), got: w.len() });
            }
            for (i, &v) in w.iter().enumerate() {
                if !(v.is_finite() && v >= 0.0) {
                    return Err(Error::InvalidWeight { index: i, weight: v });
                }
            }
        }
        Ok(())
    }
}

/// The position of the first infinite value. Looked for in pieces without an early exit, which the
/// compiler turns into vector code, and kept out of line so that the callers' code stays as it was.
#[inline(never)]
fn first_infinite(xs: &[f64]) -> Option<usize> {
    if xs.chunks(64).any(|piece| piece.iter().fold(false, |found, v| found | v.is_infinite())) {
        xs.iter().position(|v| v.is_infinite())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infinite_values_are_refused_and_missing_ones_are_not() {
        let schema = Schema::numeric(3, 2).unwrap();
        assert!(schema.validate_features(&[1.0, f64::NAN, 2.0]).is_ok());
        let block = [1.0, 2.0, 3.0, 4.0, f64::NEG_INFINITY, 6.0];
        assert_eq!(schema.validate_features(&block), Err(Error::InfiniteValue { row: 1, feature: 1 }));
        assert_eq!(schema.validate_instance(&[f64::INFINITY, 0.0, 0.0], 1), Err(Error::InfiniteValue { row: 0, feature: 0 }));
    }
}

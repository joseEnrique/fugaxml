//! Error type shared by the whole crate.

use std::fmt;

/// Errors reported by validation, configuration and data loading.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A configuration value is out of its valid range.
    InvalidConfig(String),
    /// A buffer does not have the length implied by the schema.
    Shape { what: &'static str, expected: usize, got: usize },
    /// A class label is not in `0..n_classes`.
    InvalidLabel { index: usize, label: u64, n_classes: usize },
    /// A categorical value is not an integer in `0..cardinality` (NaN = missing is allowed).
    InvalidCategory { row: usize, feature: usize, value: f64, cardinality: u32 },
    /// A feature value is infinite (NaN = missing is allowed).
    InfiniteValue { row: usize, feature: usize },
    /// A sample weight is negative or not finite.
    InvalidWeight { index: usize, weight: f64 },
    /// I/O failure while reading or writing a dataset.
    Io(String),
    /// A saved model cannot be read (wrong type, version, or corrupted).
    Format(String),
    /// Malformed dataset file.
    Parse { line: usize, message: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidConfig(m) => write!(f, "invalid configuration: {m}"),
            Error::Shape { what, expected, got } => {
                write!(f, "shape mismatch for {what}: expected {expected}, got {got}")
            }
            Error::InvalidLabel { index, label, n_classes } => write!(
                f,
                "label {label} at index {index} is outside 0..{n_classes}"
            ),
            Error::InvalidCategory { row, feature, value, cardinality } => write!(
                f,
                "categorical feature {feature} at row {row} has value {value}, expected an integer in 0..{cardinality} or NaN (missing)"
            ),
            Error::InfiniteValue { row, feature } => write!(
                f,
                "feature {feature} at row {row} is infinite; use NaN for a missing value"
            ),
            Error::InvalidWeight { index, weight } => {
                write!(f, "weight {weight} at index {index} must be finite and >= 0")
            }
            Error::Io(m) => write!(f, "I/O error: {m}"),
            Error::Format(m) => write!(f, "model format error: {m}"),
            Error::Parse { line, message } => write!(f, "parse error at line {line}: {message}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

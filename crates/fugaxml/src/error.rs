//! Error type shared by the whole crate.

use std::fmt;

/// Errors reported by validation, configuration and data loading.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A configuration value is out of its valid range.
    InvalidConfig(String),
    /// A buffer does not have the length implied by the schema.
    Shape {
        /// Name of the buffer or argument with the wrong length.
        what: &'static str,
        /// Length the schema or the other buffers imply.
        expected: usize,
        /// Length that was received.
        got: usize,
    },
    /// A class label is not in `0..n_classes`.
    InvalidLabel {
        /// Position of the label in the label buffer.
        index: usize,
        /// The label that was found.
        label: u64,
        /// Number of classes of the schema.
        n_classes: usize,
    },
    /// A categorical value is not an integer in `0..cardinality` (NaN = missing is allowed).
    InvalidCategory {
        /// Row of the instance in the block.
        row: usize,
        /// Index of the categorical feature.
        feature: usize,
        /// The value that was found.
        value: f64,
        /// Number of categories the schema declares for the feature.
        cardinality: u32,
    },
    /// A feature value is infinite (NaN = missing is allowed).
    InfiniteValue {
        /// Row of the instance in the block.
        row: usize,
        /// Index of the feature.
        feature: usize,
    },
    /// A sample weight is negative or not finite.
    InvalidWeight {
        /// Position of the value in its buffer.
        index: usize,
        /// The value that was found.
        weight: f64,
    },
    /// I/O failure while reading or writing a dataset.
    Io(String),
    /// A saved model cannot be read (wrong type, version, or corrupted).
    Format(String),
    /// Malformed dataset file.
    Parse {
        /// Line of the file where the problem was found.
        line: usize,
        /// What is wrong with that line.
        message: String,
    },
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

/// Result type of the crate: the error is always [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

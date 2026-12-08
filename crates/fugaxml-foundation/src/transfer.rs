//! Online transfer learning: a frozen pretrained encoder turns each input
//! into an embedding and an ordinary FugaxML online model learns on the
//! embeddings. Only the head learns; the encoder never changes.
//!
//! The wrappers implement [`Classifier`] and [`Regressor`], so everything
//! that takes an online model (prequential evaluation, ensembles) takes them.
//!
//! An input the encoder rejects (for Chronos: NaN or infinite values) is not
//! learned from and gets "no information" as prediction; `skipped()` counts
//! these calls so they are not silent.

use crate::{Error, FoundationModel, Result};
use fugaxml::classifier::Classifier;
use fugaxml::regression::Regressor;
use fugaxml::schema::Schema;
use std::cell::{Cell, RefCell};
use std::sync::Arc;

struct Encoder {
    model: Arc<dyn FoundationModel>,
    normalize: bool,
    // Last input and its embedding: test-then-train embeds each instance once.
    last: RefCell<(Vec<f64>, Vec<f64>)>,
    skipped: Cell<u64>,
}

impl Encoder {
    fn new(model: Arc<dyn FoundationModel>, normalize: bool) -> Result<(Self, usize)> {
        let dim = model
            .as_embedder()
            .ok_or_else(|| Error::Config(format!("{} does not produce embeddings", model.info().id)))?
            .embedding_dim();
        Ok((Self { model, normalize, last: RefCell::new((Vec::new(), vec![0.0; dim])), skipped: Cell::new(0) }, dim))
    }

    fn with<R>(&self, x: &[f64], f: impl FnOnce(&[f64]) -> R) -> Option<R> {
        let mut last = self.last.borrow_mut();
        let (key, emb) = &mut *last;
        // Bit comparison: the encoder is deterministic, so equal bits give an equal embedding.
        if key.len() != x.len() || key.iter().zip(x).any(|(a, b)| a.to_bits() != b.to_bits()) {
            key.clear();
            if self.model.as_embedder().unwrap().embed_into(x, emb).is_err() {
                self.skipped.set(self.skipped.get() + 1);
                return None;
            }
            if self.normalize {
                let norm = emb.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm > 0.0 {
                    emb.iter_mut().for_each(|v| *v /= norm);
                }
            }
            key.extend_from_slice(x);
        }
        Some(f(emb))
    }
}

macro_rules! common {
    () => {
        /// Calls where the encoder rejected the input.
        pub fn skipped(&self) -> u64 {
            self.encoder.skipped.get()
        }

        pub fn encoder(&self) -> &Arc<dyn FoundationModel> {
            &self.encoder.model
        }

        /// The online model. To save the learner, save this (`Persist`); to
        /// restore it, build the learner again with a closure that loads it.
        pub fn head(&self) -> &H {
            &self.head
        }
    };
}

/// A frozen encoder followed by an online classifier.
pub struct TransferClassifier<H: Classifier> {
    encoder: Encoder,
    head: H,
    schema: Schema,
}

impl<H: Classifier> TransferClassifier<H> {
    /// `n_inputs` is the length of each input (for a time-series encoder, the
    /// window). `head` receives the schema of the embeddings and builds the
    /// online model. `normalize` scales each embedding to unit length.
    pub fn new(
        encoder: Arc<dyn FoundationModel>,
        n_inputs: usize,
        n_classes: usize,
        normalize: bool,
        head: impl FnOnce(Arc<Schema>) -> fugaxml::Result<H>,
    ) -> Result<Self> {
        let bad = |e: fugaxml::Error| Error::Config(e.to_string());
        let (encoder, dim) = Encoder::new(encoder, normalize)?;
        let head = head(Arc::new(Schema::numeric(dim, n_classes).map_err(bad)?)).map_err(bad)?;
        Ok(Self { encoder, head, schema: Schema::numeric(n_inputs, n_classes).map_err(bad)? })
    }

    common!();
}

impl<H: Classifier> Classifier for TransferClassifier<H> {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: usize, weight: f64) {
        let head = &mut self.head;
        self.encoder.with(x, |e| head.learn(e, y, weight));
    }

    fn votes_into(&self, x: &[f64], out: &mut [f64]) -> bool {
        self.encoder.with(x, |e| self.head.votes_into(e, out)).unwrap_or(false)
    }

    fn reset(&mut self) {
        self.head.reset();
    }

    /// Bytes of the head only: the encoder is shared and never grows.
    fn model_bytes(&self) -> usize {
        self.head.model_bytes()
    }
}

/// A frozen encoder followed by an online regressor.
pub struct TransferRegressor<H: Regressor> {
    encoder: Encoder,
    head: H,
    schema: Schema,
}

impl<H: Regressor> TransferRegressor<H> {
    /// See [`TransferClassifier::new`].
    pub fn new(
        encoder: Arc<dyn FoundationModel>,
        n_inputs: usize,
        normalize: bool,
        head: impl FnOnce(Arc<Schema>) -> fugaxml::Result<H>,
    ) -> Result<Self> {
        let bad = |e: fugaxml::Error| Error::Config(e.to_string());
        let numeric = |n| Schema::regression(vec![fugaxml::schema::FeatureKind::Numeric; n]).map_err(bad);
        let (encoder, dim) = Encoder::new(encoder, normalize)?;
        let head = head(Arc::new(numeric(dim)?)).map_err(bad)?;
        Ok(Self { encoder, head, schema: numeric(n_inputs)? })
    }

    common!();
}

impl<H: Regressor> Regressor for TransferRegressor<H> {
    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn learn(&mut self, x: &[f64], y: f64, weight: f64) {
        let head = &mut self.head;
        self.encoder.with(x, |e| head.learn(e, y, weight));
    }

    fn predict(&self, x: &[f64]) -> f64 {
        self.encoder.with(x, |e| self.head.predict(e)).unwrap_or(0.0)
    }

    fn reset(&mut self) {
        self.head.reset();
    }

    fn model_bytes(&self) -> usize {
        self.head.model_bytes()
    }
}

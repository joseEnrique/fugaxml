//! Saving and loading models.
//!
//! File layout: `MAGIC` (8 bytes) · format version (u16 LE) · kind length
//! (u16 LE) · kind (UTF-8) · FNV-1a 64 checksum of the payload (u64 LE) ·
//! payload ([postcard](https://docs.rs/postcard) encoding of the model).
//!
//! The *kind* string names the concrete type (`"hoeffding_tree"`,
//! `"ozabag<naive_bayes>"`, ...), so loading a file as the wrong type is
//! reported instead of producing garbage. The checksum detects truncated or
//! corrupted files. It is **not** a security feature: only load files you
//! trust, a crafted file can make later calls panic (never undefined
//! behaviour, the crate has no `unsafe`).
//!
//! The format version changes whenever the layout of any persisted struct
//! changes; files written by a different version are rejected.

use std::path::Path;

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::error::{Error, Result};

const MAGIC: &[u8; 8] = b"FUGAXML\0";
/// Bump on any change to a persisted struct.
pub const FORMAT_VERSION: u16 = 12;

fn fnv1a(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Writes `bytes` at `path` so that a crash leaves either the file that was
/// there or the new one, never a part of it: a sibling file is written and
/// flushed to disk, then renamed over `path`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}", std::process::id()));
    let temporary = path.with_file_name(name);
    let written = (|| {
        let mut file = std::fs::File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        std::fs::rename(&temporary, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    written
}

fn format_err(m: impl Into<String>) -> Error {
    Error::Format(m.into())
}

/// Serialises `value` with a header naming its `kind`.
pub fn encode<T: Serialize>(kind: &str, value: &T) -> Result<Vec<u8>> {
    let payload = postcard::to_stdvec(value).map_err(|e| format_err(format!("cannot serialise {kind}: {e}")))?;
    let mut out = Vec::with_capacity(payload.len() + 32 + kind.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(kind.len() as u16).to_le_bytes());
    out.extend_from_slice(kind.as_bytes());
    out.extend_from_slice(&fnv1a(&payload).to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Splits a serialised model into `(kind, payload)` after checking the
/// magic number, the format version and the checksum.
fn split(bytes: &[u8]) -> Result<(&str, &[u8])> {
    if bytes.len() < 12 || &bytes[..8] != MAGIC {
        return Err(format_err("not a fugaxml model file"));
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != FORMAT_VERSION {
        return Err(format_err(format!(
            "model format version {version} is not supported (this build reads version {FORMAT_VERSION})"
        )));
    }
    let kind_len = u16::from_le_bytes([bytes[10], bytes[11]]) as usize;
    let rest = &bytes[12..];
    if rest.len() < kind_len + 8 {
        return Err(format_err("truncated model file"));
    }
    let kind = std::str::from_utf8(&rest[..kind_len]).map_err(|_| format_err("corrupted model header"))?;
    let sum = u64::from_le_bytes(rest[kind_len..kind_len + 8].try_into().expect("8 bytes"));
    let payload = &rest[kind_len + 8..];
    if fnv1a(payload) != sum {
        return Err(format_err("model file is corrupted (checksum mismatch)"));
    }
    Ok((kind, payload))
}

/// Kind recorded in a serialised model.
pub fn peek_kind(bytes: &[u8]) -> Result<&str> {
    split(bytes).map(|(k, _)| k)
}

/// Deserialises a value written by [`encode`] with the same `kind`.
pub fn decode<T: DeserializeOwned>(kind: &str, bytes: &[u8]) -> Result<T> {
    let (found, payload) = split(bytes)?;
    if found != kind {
        return Err(format_err(format!("file contains a `{found}` model, expected `{kind}`")));
    }
    postcard::from_bytes(payload).map_err(|e| format_err(format!("cannot decode {kind}: {e}")))
}

/// Types that can be saved to and loaded from bytes or files.
pub trait Persist: Serialize + DeserializeOwned {
    /// Name of the concrete type, stored in the file header.
    fn kind() -> String;

    /// The value serialised with a header that names its kind and carries a checksum.
    fn to_bytes(&self) -> Result<Vec<u8>> {
        encode(&Self::kind(), self)
    }

    /// Reads a value written by `to_bytes`; fails when the header, the version, the
    /// checksum or the kind does not match.
    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        decode(&Self::kind(), bytes)
    }

    /// Writes the value to `path` atomically (a sibling file renamed over it).
    fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        write_atomic(path.as_ref(), &self.to_bytes()?)?;
        Ok(())
    }

    /// Reads a value saved with `save`.
    fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }
}

impl Persist for crate::NaiveBayes {
    fn kind() -> String {
        "naive_bayes".into()
    }
}

impl Persist for crate::HoeffdingTree {
    fn kind() -> String {
        "hoeffding_tree".into()
    }
}

impl<C: Persist + crate::Classifier + Clone> Persist for crate::OzaBag<C> {
    fn kind() -> String {
        format!("ozabag<{}>", C::kind())
    }
}

impl Persist for crate::AdaptiveRandomForest {
    fn kind() -> String {
        "adaptive_random_forest".into()
    }

    fn to_bytes(&self) -> Result<Vec<u8>> {
        if !self.detectors_are_serialisable() {
            return Err(format_err("custom drift detectors cannot be serialised"));
        }
        encode(&Self::kind(), self)
    }
}

impl Persist for crate::MajorityClass {
    fn kind() -> String {
        "majority_class".into()
    }
}

impl Persist for crate::NoChange {
    fn kind() -> String {
        "no_change".into()
    }
}

impl Persist for crate::LinearClassifier {
    fn kind() -> String {
        "linear_classifier".into()
    }
}

impl Persist for crate::Efdt {
    fn kind() -> String {
        "efdt".into()
    }
}

impl Persist for crate::HoeffdingAdaptiveTree {
    fn kind() -> String {
        "hoeffding_adaptive_tree".into()
    }
}

macro_rules! persist_regressor {
    ($($ty:ident => $kind:literal),*) => {$(
        impl Persist for crate::$ty {
            fn kind() -> String {
                $kind.into()
            }
        }
    )*};
}
persist_regressor!(
    TargetMean => "target_mean", NoChangeRegressor => "no_change_regressor", KnnRegressor => "knn_regressor",
    LinearRegressor => "linear_regressor", Fimtdd => "fimtdd", Orto => "orto", ArfFimtdd => "arf_fimtdd",
    AdaptiveRandomForestRegressor => "adaptive_random_forest_regressor", Soknl => "soknl",
    ShrubsRegressor => "shrubs_regressor",
    SgtRegressor => "sgt_regressor", StreamingGradientBoostedRegression => "sgbr"
);

impl Persist for crate::StochasticGradientTree {
    fn kind() -> String {
        "stochastic_gradient_tree".into()
    }
}

impl Persist for crate::StreamingGradientBoostedTrees {
    fn kind() -> String {
        "sgbt".into()
    }
}

impl Persist for crate::HalfSpaceTrees {
    fn kind() -> String {
        "half_space_trees".into()
    }
}

macro_rules! persist_anomaly {
    ($($ty:ident => $kind:literal),*) => {$(
        impl Persist for crate::$ty {
            fn kind() -> String {
                $kind.into()
            }
        }
    )*};
}
persist_anomaly!(
    OnlineIsolationForest => "online_isolation_forest", StreamingIsolationForest => "streaming_isolation_forest",
    IForestAsd => "iforest_asd", AdaptiveIsolationForest => "adaptive_isolation_forest", RsHash => "rs_hash", Loda => "loda",
    RobustRandomCutForest => "robust_random_cut_forest", StreamRhf => "stream_rhf"
);

impl Persist for crate::Knn {
    fn kind() -> String {
        "knn".into()
    }
}

impl Persist for crate::WeightedKnn {
    fn kind() -> String {
        "weighted_knn".into()
    }
}

impl Persist for crate::SamKnn {
    fn kind() -> String {
        "sam_knn".into()
    }
}

impl<C: Persist + crate::Classifier + Clone> Persist for crate::Csmote<C> {
    fn kind() -> String {
        format!("csmote<{}>", C::kind())
    }
}

impl<C: Persist + crate::Classifier + Clone> Persist for crate::AdwinBagging<C> {
    fn kind() -> String {
        format!("adwin_bagging<{}>", C::kind())
    }
}

impl<C: Persist + crate::Classifier + Clone> Persist for crate::OzaBoost<C> {
    fn kind() -> String {
        format!("oza_boost<{}>", C::kind())
    }
}

macro_rules! persist_detector {
    ($($ty:ident => $kind:literal),*) => {$(
        impl Persist for crate::$ty {
            fn kind() -> String {
                $kind.into()
            }
        }
    )*};
}
persist_detector!(
    Ddm => "ddm", Eddm => "eddm", PageHinkley => "page_hinkley", Cusum => "cusum", HddmA => "hddm_a",
    GeometricMovingAverage => "geometric_moving_average", EwmaChart => "ewma_chart", Stepd => "stepd", HddmW => "hddm_w", Rddm => "rddm",
    Seed => "seed", Optwin => "optwin"
);

impl<C: Persist + crate::Classifier + Clone> Persist for crate::DynamicWeightedMajority<C> {
    fn kind() -> String {
        format!("dynamic_weighted_majority<{}>", C::kind())
    }
}

impl<C: Persist + crate::Classifier + Clone> Persist for crate::OnlineSmoothBoost<C> {
    fn kind() -> String {
        format!("online_smooth_boost<{}>", C::kind())
    }
}

impl Persist for crate::Adwin {
    fn kind() -> String {
        "adwin".into()
    }
}

macro_rules! persist_clusterer {
    ($($ty:ident => $kind:literal),*) => {$(
        impl Persist for crate::$ty {
            fn kind() -> String {
                $kind.into()
            }
        }
    )*};
}
persist_clusterer!(CluStream => "clustream", DenStream => "denstream", ClusTree => "clustree");

impl<C: Persist + crate::Classifier> Persist for crate::SuccessiveHalving<C> {
    fn kind() -> String {
        format!("successive_halving<{}>", C::kind())
    }
}

impl<C: Persist + crate::Classifier> Persist for crate::BanditClassifier<C> {
    fn kind() -> String {
        format!("bandit<{}>", C::kind())
    }
}

impl<C: Persist + crate::Classifier> Persist for crate::AdaptiveModelSelection<C> {
    fn kind() -> String {
        format!("adaptive_model_selection<{}>", C::kind())
    }
}

impl<R: Persist + crate::Regressor> Persist for crate::SuccessiveHalvingRegressor<R> {
    fn kind() -> String {
        format!("successive_halving_regressor<{}>", R::kind())
    }
}

impl<R: Persist + crate::Regressor> Persist for crate::BanditRegressor<R> {
    fn kind() -> String {
        format!("bandit_regressor<{}>", R::kind())
    }
}

impl<R: Persist + crate::Regressor> Persist for crate::AdaptiveModelSelectionRegressor<R> {
    fn kind() -> String {
        format!("adaptive_model_selection_regressor<{}>", R::kind())
    }
}

impl<C, F> Persist for crate::AutoClass<C, F>
where
    C: Persist + crate::Classifier,
    F: crate::ModelFactory<C> + Serialize + DeserializeOwned,
{
    fn kind() -> String {
        format!("autoclass<{}>", C::kind())
    }
}

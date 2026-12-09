//! Finds a model's files (local directory or Hugging Face Hub), checks them
//! and hands them to the architecture that claims the configuration.
//!
//! Adding an architecture means adding one [`Architecture`] entry to
//! [`ARCHITECTURES`]; nothing else in the crate changes.

use crate::{Error, FoundationModel, Result};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// A model whose revision, weights hash and licence were checked by hand.
/// Loading its id without options is reproducible: the revision is pinned.
pub struct KnownModel {
    pub id: &'static str,
    pub revision: &'static str,
    pub sha256: &'static str,
    pub license: &'static str,
}

/// Models with an integration test against their reference implementation.
pub const KNOWN_MODELS: &[KnownModel] = &[
    KnownModel {
        id: "amazon/chronos-t5-tiny",
        revision: "29d808298f1a62493e7b9a5e08529d0d930fa189",
        sha256: "eed458758bd8165d80f496a90bcd2cfed9f1bf7d7b08677acd64e0f7d72bdcf2",
        license: "Apache-2.0",
    },
    // The two below are checked against PyTorch by the Python network tests.
    KnownModel {
        id: "amazon/chronos-t5-mini",
        revision: "bd6a4fde8403b8469acd0abd52852b29dbe61c7b",
        sha256: "5cf49253460171e8dfc3a75cfd5e3796091352ec48df16baeb8a1bfeacef769c",
        license: "Apache-2.0",
    },
    KnownModel {
        id: "amazon/chronos-t5-small",
        revision: "a971ba21945c4f1796b17a91fe69214b5f4ad472",
        sha256: "9c8b6fde5300f72b01c173153bf9288fa0a200614275bf0585071ad71a6a3d43",
        license: "Apache-2.0",
    },
];

#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Hub commit or branch. Default: the pinned revision of a known model,
    /// otherwise `main` (not reproducible: pin a commit hash).
    pub revision: Option<String>,
    /// Expected SHA-256 (hex, a prefix is enough) of `model.safetensors`.
    /// Default: the hash of a known model at its pinned revision.
    pub sha256: Option<String>,
    /// Default: `$FUGAXML_CACHE`, else `$XDG_CACHE_HOME/fugaxml`, else `~/.cache/fugaxml`.
    pub cache_dir: Option<PathBuf>,
    /// Never touch the network. Also set by `HF_HUB_OFFLINE=1`.
    pub offline: bool,
}

/// The checked files of one model, ready for an architecture to load.
pub struct ModelFiles {
    pub id: String,
    pub revision: Option<String>,
    pub license: Option<String>,
    pub config: serde_json::Value,
    /// Content of `model.safetensors`.
    pub weights: Vec<u8>,
    pub sha256: String,
}

pub struct Architecture {
    pub name: &'static str,
    /// Whether this architecture reads the given `config.json`.
    pub matches: fn(&serde_json::Value) -> bool,
    pub load: fn(ModelFiles) -> Result<Box<dyn FoundationModel>>,
}

pub const ARCHITECTURES: &[Architecture] = &[Architecture {
    name: crate::chronos::ARCHITECTURE,
    matches: crate::chronos::matches,
    load: |files| Ok(Box::new(crate::chronos::Chronos::load(files)?)),
}];

/// Loads a model from a local directory (holding `config.json` and
/// `model.safetensors`) or, if `source` is not a directory, from the Hub id
/// `owner/name`.
pub fn from_pretrained(source: &str, options: &LoadOptions) -> Result<Box<dyn FoundationModel>> {
    let files = resolve(source, options)?;
    let arch = ARCHITECTURES.iter().find(|a| (a.matches)(&files.config)).ok_or_else(|| {
        let names: Vec<_> = ARCHITECTURES.iter().map(|a| a.name).collect();
        Error::Config(format!("{source}: no supported architecture reads this config.json (supported: {names:?})"))
    })?;
    (arch.load)(files)
}

/// `None` for a local directory; otherwise the requested revision, the
/// pinned one of a known model, or `main`.
fn revision_of(source: &str, options: &LoadOptions) -> Option<String> {
    if Path::new(source).is_dir() {
        return None;
    }
    let pinned = KNOWN_MODELS.iter().find(|k| k.id == source).map(|k| k.revision);
    Some(options.revision.clone().unwrap_or_else(|| pinned.unwrap_or("main").to_string()))
}

/// Locates, downloads if needed, and verifies the files of `source`.
pub fn resolve(source: &str, options: &LoadOptions) -> Result<ModelFiles> {
    let known = KNOWN_MODELS.iter().find(|k| k.id == source);
    let revision = revision_of(source, options);
    let dir = match &revision {
        None => PathBuf::from(source),
        Some(rev) => fetch(source, rev, options)?,
    };
    let read = |name: &str| {
        std::fs::read(dir.join(name)).map_err(|e| Error::Io(format!("{}: {e}", dir.join(name).display())))
    };
    let config = serde_json::from_slice(&read("config.json")?).map_err(|e| Error::Config(format!("config.json: {e}")))?;
    let weights = read("model.safetensors")?;
    let sha256: String = Sha256::digest(&weights).iter().map(|b| format!("{b:02x}")).collect();
    // The built-in hash only applies to the revision it was taken from.
    let pinned = known.filter(|k| revision.as_deref() == Some(k.revision));
    if let Some(expected) = options.sha256.as_deref().or(pinned.map(|k| k.sha256)) {
        if expected.is_empty() || !sha256.starts_with(&expected.to_lowercase()) {
            return Err(Error::Integrity { expected: expected.to_string(), got: sha256 });
        }
    }
    Ok(ModelFiles {
        id: source.to_string(),
        revision,
        license: pinned.map(|k| k.license.to_string()),
        config,
        weights,
        sha256,
    })
}

fn cache_root(options: &LoadOptions) -> Result<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    options
        .cache_dir
        .clone()
        .or_else(|| env("FUGAXML_CACHE"))
        .or_else(|| env("XDG_CACHE_HOME").map(|p| p.join("fugaxml")))
        .or_else(|| env("HOME").or_else(|| env("USERPROFILE")).map(|p| p.join(".cache").join("fugaxml")))
        .ok_or_else(|| Error::Io("no cache directory: set FUGAXML_CACHE".into()))
}

const FILES: [&str; 2] = ["config.json", "model.safetensors"];

/// Cache directory of the Hub model `id` at `revision`.
fn cache_dir(id: &str, revision: &str, options: &LoadOptions) -> Result<PathBuf> {
    // The id and revision become path and URL segments: accept only the Hub's alphabet.
    let ok = |s: &str| !s.is_empty() && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    let parts: Vec<&str> = id.split('/').collect();
    if parts.len() != 2 || !parts.iter().all(|p| ok(p)) || !ok(revision) {
        return Err(Error::Io(format!("'{id}' is neither a directory nor a Hub id 'owner/name' (revision '{revision}')")));
    }
    Ok(cache_root(options)?.join("hub").join(parts[0]).join(parts[1]).join(revision))
}

/// `(url, destination)` of every file of `source` that is not in the cache
/// yet; empty for a local directory. For callers that download themselves
/// (the Python package does, with its standard library).
pub fn missing_files(source: &str, options: &LoadOptions) -> Result<Vec<(String, PathBuf)>> {
    let Some(revision) = revision_of(source, options) else { return Ok(Vec::new()) };
    let dir = cache_dir(source, &revision, options)?;
    let url = |name: &str| format!("https://huggingface.co/{source}/resolve/{revision}/{name}");
    Ok(FILES.iter().map(|n| (url(n), dir.join(n))).filter(|(_, path)| !path.is_file()).collect())
}

/// Returns the cache directory of `id` at `revision`, downloading what is missing.
fn fetch(id: &str, revision: &str, options: &LoadOptions) -> Result<PathBuf> {
    let offline = options.offline || std::env::var("HF_HUB_OFFLINE").is_ok_and(|v| v == "1");
    for (url, path) in missing_files(id, options)? {
        if offline {
            return Err(Error::Io(format!("offline and not in the cache: {}", path.display())));
        }
        download(&url, &path)?;
    }
    cache_dir(id, revision, options)
}

#[cfg(not(feature = "hub"))]
fn download(url: &str, _path: &Path) -> Result<()> {
    Err(Error::Io(format!("built without the `hub` feature, cannot download {url}")))
}

#[cfg(feature = "hub")]
fn download(url: &str, path: &Path) -> Result<()> {
    let io = |e: &dyn std::fmt::Display| Error::Io(format!("{url}: {e}"));
    let mut request = ureq::get(url);
    // Private and gated models need the user's token; the Hub ignores it otherwise.
    if let Ok(token) = std::env::var("HF_TOKEN") {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let mut response = request.call().map_err(|e| io(&e))?;
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| io(&e))?;
    // Write to a temporary name so an interrupted download is never taken for a file.
    let tmp = path.with_extension(format!("part{}", std::process::id()));
    let mut out = std::fs::File::create(&tmp).map_err(|e| io(&e))?;
    std::io::copy(&mut response.body_mut().as_reader(), &mut out).map_err(|e| io(&e))?;
    std::fs::rename(&tmp, path).map_err(|e| io(&e))
}

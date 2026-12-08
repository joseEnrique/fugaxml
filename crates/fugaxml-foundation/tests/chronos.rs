//! Chronos against the official implementation. The reference values come
//! from `tests/fixtures/make_reference.py` (PyTorch + chronos-forecasting).

use fugaxml_foundation::chronos::Chronos;
use fugaxml_foundation::registry::{resolve, LoadOptions};
use fugaxml_foundation::{from_pretrained, Embedder, Error, FoundationModel};

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny-chronos");

fn floats(v: &serde_json::Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn assert_close(what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(worst <= tol, "{what}: largest difference {worst} > {tol}");
}

/// Every stage (tokens, encoder, decoder with its cache) must match the reference.
fn check_against_reference(source: &str, reference: &str) {
    let r: serde_json::Value = serde_json::from_str(reference).unwrap();
    let model = Chronos::load(resolve(source, &LoadOptions::default()).unwrap()).unwrap();
    let series = floats(&r["series"]);

    let (ids, scale) = model.tokenize(&series).unwrap();
    let want_ids: Vec<u32> = r["token_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    assert_eq!(ids, want_ids, "token ids");
    assert!((scale - r["scale"].as_f64().unwrap()).abs() < 1e-5, "scale {scale}");
    assert_eq!(model.info().n_parameters as u64, r["n_parameters"].as_u64().unwrap(), "parameter count");

    let dim = model.embedding_dim();
    assert_close("pooled embedding", &model.embed(&series).unwrap(), &floats(&r["pooled_embedding"]), 1e-4);
    let tokens = model.token_embeddings(&series).unwrap();
    assert_eq!(tokens.len(), ids.len() * dim);
    assert_close("first token embedding", &tokens[..dim], &floats(&r["first_token_embedding"]), 1e-4);

    let picks: Vec<usize> = r["logit_indices"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let greedy: Vec<u32> = r["greedy_tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    for (name, prefix) in [("logits_step0", &greedy[..0]), ("logits_step3", &greedy[..3])] {
        let logits = model.next_token_logits(&series, prefix).unwrap();
        let got: Vec<f64> = picks.iter().map(|&i| logits[i] as f64).collect();
        assert_close(name, &got, &floats(&r[name]), 2e-3);
    }
}

#[test]
fn tiny_model_matches_reference() {
    check_against_reference(TINY, include_str!("fixtures/tiny-chronos.json"));
}

/// Downloads 33 MB from the Hugging Face Hub: `FUGAXML_NETWORK_TESTS=1 cargo test`.
#[test]
fn pretrained_chronos_t5_tiny_matches_reference() {
    if std::env::var("FUGAXML_NETWORK_TESTS").is_err() {
        eprintln!("skipped: set FUGAXML_NETWORK_TESTS=1");
        return;
    }
    check_against_reference("amazon/chronos-t5-tiny", include_str!("fixtures/chronos-t5-tiny.json"));
    let model = from_pretrained("amazon/chronos-t5-tiny", &LoadOptions::default()).unwrap();
    assert_eq!(model.info().license.as_deref(), Some("Apache-2.0"));
    // A rising line must be forecast to keep rising.
    let line: Vec<f64> = (0..100).map(|t| 50.0 + t as f64).collect();
    let median = model.as_forecaster().unwrap().forecast(&line, 12, 20, 1).unwrap().quantile(0.5);
    assert!(median[0] > 140.0 && median[11] > median[0] && median[11] < 175.0, "{median:?}");
}

#[test]
fn capabilities_and_metadata() {
    let model = from_pretrained(TINY, &LoadOptions::default()).unwrap();
    let info = model.info();
    assert_eq!((info.architecture, info.backend, info.device), ("chronos-t5", "candle", "cpu"));
    assert_eq!((info.embedding_dim, info.context_length, info.prediction_length), (16, 48, 8));
    assert_eq!((info.revision.as_deref(), info.license.as_deref()), (None, None));
    assert!(model.as_embedder().is_some() && model.as_forecaster().is_some());
}

#[test]
fn forecast_is_reproducible_and_bounded() {
    let model = from_pretrained(TINY, &LoadOptions::default()).unwrap();
    let f = model.as_forecaster().unwrap();
    let series: Vec<f64> = (0..60).map(|t| (t as f64 / 5.0).sin() + 2.0).collect();
    let a = f.forecast(&series, 8, 5, 42).unwrap();
    assert_eq!((a.horizon, a.n_samples()), (8, 5));
    assert_eq!(a.samples, f.forecast(&series, 8, 5, 42).unwrap().samples, "same seed");
    assert_ne!(a.samples, f.forecast(&series, 8, 5, 43).unwrap().samples, "another seed");
    let (lo, hi) = (a.quantile(0.1), a.quantile(0.9));
    assert!(lo.iter().zip(&hi).all(|(l, h)| l <= h && l.is_finite() && h.is_finite()));
    assert!(matches!(f.forecast(&series, 9, 5, 1), Err(Error::Input(_))), "horizon over the model's limit");
}

#[test]
fn only_the_last_context_length_values_are_read() {
    let model = from_pretrained(TINY, &LoadOptions::default()).unwrap();
    let e = model.as_embedder().unwrap();
    let series: Vec<f64> = (0..200).map(|t| ((t * t) % 17) as f64 + 1.0).collect();
    assert_eq!(e.embed(&series).unwrap(), e.embed(&series[200 - 48..]).unwrap());
}

#[test]
fn bad_inputs_and_sources_are_errors() {
    let model = from_pretrained(TINY, &LoadOptions::default()).unwrap();
    let e = model.as_embedder().unwrap();
    assert!(matches!(e.embed(&[]), Err(Error::Input(_))));
    assert!(matches!(e.embed(&[1.0, f64::NAN]), Err(Error::Input(_))));
    assert!(matches!(e.embed_into(&[1.0], &mut [0.0; 3]), Err(Error::Input(_))));

    let wrong_hash = LoadOptions { sha256: Some("00".into()), ..Default::default() };
    assert!(matches!(from_pretrained(TINY, &wrong_hash), Err(Error::Integrity { .. })));

    let cache = std::env::temp_dir().join(format!("fugaxml-empty-cache-{}", std::process::id()));
    let offline = LoadOptions { offline: true, cache_dir: Some(cache), ..Default::default() };
    assert!(matches!(from_pretrained("amazon/chronos-t5-tiny", &offline), Err(Error::Io(_))));
    assert!(matches!(from_pretrained("../etc/passwd", &offline), Err(Error::Io(_))));
}

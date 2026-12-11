"""Chronos-T5 tiny embeddings on a GPU: PyTorch against Rust called from
Python (docs/reports/2026-12-08-foundation.md, "On a GPU"). Same 300 windows
of 64 values as bench_torch.py. Each part runs in its own process:

    python bench_gpu_rust.py pytorch WORK OUT.json            # also exports the encoder and the reference embeddings to WORK
    python bench_gpu_rust.py candle  WORK OUT.json LIB.so     # gpu_rust built with --features candle
    python bench_gpu_rust.py tch     WORK OUT.json LIB.so     # gpu_rust built with --features tch

- pytorch: `ChronosPipeline.embed` on cuda:0 (what a user calls), and the
  exported encoder called from Python with the tokenizer of the package.
- candle: Candle 0.11 with CUDA; tokenizer and network in Rust.
- tch: tokenizer in Rust, the exported encoder run by libtorch through tch.

Every call takes float windows on the host and ends with the embeddings on
the host. One window per call (300 calls) and 64 windows per call (60
calls), after 20 calls of warm-up, three passes; the embeddings of the Rust
parts are compared with those of the package.
"""
import ctypes
import json
import os
import sys
import time

import numpy as np
import torch
from chronos import ChronosPipeline
from huggingface_hub import hf_hub_download

MODEL, REVISION = "amazon/chronos-t5-tiny", "29d808298f1a62493e7b9a5e08529d0d930fa189"
N, WIDTH, BATCH = 300, 64, 64
PART, WORK, OUT = sys.argv[1:4]


def windows():
    # As bench_torch.windows (importing that file would run it).
    rng = np.random.default_rng(1)
    t = np.arange(WIDTH)
    X = np.empty((N, WIDTH))
    for i in range(N):
        kind = int(rng.integers(3))
        level, period, phase = rng.uniform(5, 50), rng.uniform(8, 20), rng.uniform()
        u = (t / period + phase) % 1.0
        wave = [np.sin(2 * np.pi * u), 2 * u - 1, np.where(u < 0.5, 1.0, -1.0)][kind]
        X[i] = level * (1 + rng.uniform(0.2, 0.5) * wave) + rng.normal(0, 0.02 * level, WIDTH)
    return X


def measure(call):
    """`call(rows)` embeds a 2-D array. Median and 95th percentile per call, in ms, for each of three passes."""
    X = windows()
    batches = [X[(i * 7) % (N - BATCH):][:BATCH] for i in range(60)]
    result = {}
    for name, inputs in (("one window per call", [row[None, :] for row in X]), (f"{BATCH} windows per call", batches)):
        for rows in inputs[:20]:
            call(rows)
        passes = []
        for _ in range(3):
            times = []
            for rows in inputs:
                start = time.perf_counter()
                call(rows)
                times.append(time.perf_counter() - start)
            passes.append({"median_ms": 1e3 * float(np.median(times)), "p95_ms": 1e3 * float(np.percentile(times, 95))})
        result[name] = passes
    return result


def save(name, value):
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    results[name] = value
    json.dump(results, open(OUT, "w"), indent=1)
    print(name, json.dumps(value)[:300], flush=True)


class Encoder(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, ids):
        return self.encoder(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state


if PART == "pytorch":
    os.makedirs(WORK, exist_ok=True)
    pipe = ChronosPipeline.from_pretrained(MODEL, revision=REVISION, device_map="cuda:0", torch_dtype=torch.float32)
    X = windows()
    reference = pipe.embed(torch.tensor(X[:BATCH], dtype=torch.float32))[0].numpy()
    np.save(os.path.join(WORK, "reference.npy"), reference)
    tok = pipe.tokenizer
    np.save(os.path.join(WORK, "boundaries.npy"), tok.boundaries.cpu().numpy().astype(np.float32))
    json.dump({"special": tok.config.n_special_tokens, "n_tokens": tok.config.n_tokens, "eos": tok.config.eos_token_id},
              open(os.path.join(WORK, "tokenizer.json"), "w"))
    encoder = Encoder(pipe.model.model.encoder).eval()
    scripts = {}
    for rows in (1, BATCH):  # one export per batch size: a trace can fix the shapes it saw
        ids = tok.context_input_transform(torch.tensor(X[:rows], dtype=torch.float32))[0].to("cuda:0")
        scripts[rows] = torch.jit.trace(encoder, ids)
        scripts[rows].save(os.path.join(WORK, f"encoder_{rows}.pt"))
        with torch.no_grad():
            assert np.abs(scripts[rows](ids).float().cpu().numpy() - reference[:rows]).max() < 1e-4

    def exported(rows):
        ids = tok.context_input_transform(torch.tensor(rows, dtype=torch.float32))[0].to("cuda:0")
        with torch.no_grad():
            return scripts[len(rows)](ids).cpu().numpy()

    save("environment", {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                         "chronos-forecasting": __import__("importlib.metadata").metadata.version("chronos-forecasting")})
    save("PyTorch, ChronosPipeline.embed", measure(lambda rows: pipe.embed(torch.tensor(rows, dtype=torch.float32))[0].numpy()))
    save("PyTorch, exported encoder called from Python", measure(exported))
else:
    lib = ctypes.CDLL(sys.argv[4])
    lib.load.restype = ctypes.c_void_p
    lib.load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.embed.restype = ctypes.c_int64
    lib.embed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    boundaries = np.load(os.path.join(WORK, "boundaries.npy"))
    tok = json.load(open(os.path.join(WORK, "tokenizer.json")))
    reference = np.load(os.path.join(WORK, "reference.npy"))
    out = np.empty(reference.size, dtype=np.float32)

    def load(rows):
        if PART == "candle":
            config, weights = (hf_hub_download(MODEL, f, revision=REVISION) for f in ("config.json", "model.safetensors"))
        else:
            config, weights = "", os.path.join(WORK, f"encoder_{rows}.pt")
        model = lib.load(config.encode(), weights.encode(), 1, boundaries.ctypes.data, len(boundaries), tok["special"], tok["n_tokens"], tok["eos"])
        assert model, "the model did not load"
        return model

    models = {1: load(1), BATCH: load(BATCH)}

    def call(rows):
        rows = np.ascontiguousarray(rows, dtype=np.float64)
        n = lib.embed(models[len(rows)], rows.ctypes.data, len(rows), WIDTH, out.ctypes.data, out.size)
        assert n > 0, "embed failed"
        return out[:n]

    X = windows()
    difference = max(float(np.abs(call(X[:BATCH]) - reference.ravel()).max()), float(np.abs(call(X[:1]) - reference[:1].ravel()).max()))
    name = {"candle": "Rust, Candle with CUDA, called from Python", "tch": "Rust, tch (libtorch), called from Python"}[PART]
    save(name, {**measure(call), "max_difference_with_the_package": difference})

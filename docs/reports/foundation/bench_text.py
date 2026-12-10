"""A text encoder on a stream of news posts (docs/reports/2026-12-11-foundation-text.md):

    python docs/reports/foundation/bench_text.py DEVICE OUT.json

20 Newsgroups through scikit-learn (training part, headers, footers and
quotes removed, empty posts dropped), shuffled with the seed, the first
5,000 posts, 20 classes. Test-then-train, instance by instance.
"stationary" is that stream; in "label_swap" class k is labelled k + 1 from
the middle on. Baseline without a pretrained model: 1,024 hashed word
counts. Seeds 1 to 3.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import HashingVectorizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_adapt  # noqa: E402
from bench import online  # noqa: E402

from fugaxml.classifier import AdaptiveRandomForestClassifier, NaiveBayes  # noqa: E402
from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, LoRA, OnlineAdapterLearner, load_text_encoder  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DEVICE, OUT = sys.argv[1], sys.argv[2]
N, RECOVERY, LENGTH = 5000, 500, 128
LORA = dict(adapter=LoRA(rank=8, alpha=16, target_modules=("query", "value")))

if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__, "n": N, "tokens": LENGTH}
    encoder = load_text_encoder(device=DEVICE)
    for seed in (1, 2, 3):
        data = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"), shuffle=True, random_state=seed)
        keep = [i for i, text in enumerate(data.data) if text.strip()][:N]
        texts, labels = [data.data[i] for i in keep], np.asarray(data.target)[keep]
        X = encoder.tokenize(texts, LENGTH)
        results["real_tokens_mean"] = float((X != 0).sum(1).mean())
        E = encoder.embed(X)
        words = HashingVectorizer(n_features=1024, alternate_sign=False, norm=None, stop_words="english").transform(texts).toarray().astype(np.float64)
        for scenario in ("stationary", "label_swap"):
            y = labels.copy()
            if scenario == "label_swap":
                y[N // 2:] = (y[N // 2:] + 1) % 20
            schema = NumpyStream(X, y).get_schema()

            def record(name, hits, started, **extra):
                key = f"{scenario} | {name} | {seed}"
                results[key] = {"accuracy": 100 * float(np.mean(hits)), "seconds": time.perf_counter() - started, **extra}
                if scenario == "label_swap":
                    results[key]["after_drift"] = 100 * float(np.mean(hits[N // 2:N // 2 + RECOVERY]))
                print(key, {k: round(v, 1) for k, v in results[key].items() if v is not None}, flush=True)
                json.dump(results, open(OUT, "w"), indent=1)

            record("majority class so far", [np.bincount(y[:i], minlength=20).argmax() == y[i] for i in range(N)], time.perf_counter())
            for name, features, learner, params in [
                ("hashed word counts + Naive Bayes", words, NaiveBayes, {}),
                ("hashed word counts + ARF of 10", words, AdaptiveRandomForestClassifier, {"ensemble_size": 10}),
                ("frozen encoder + Naive Bayes", E, NaiveBayes, {}),
                ("frozen encoder + ARF of 10", E, AdaptiveRandomForestClassifier, {"ensemble_size": 10}),
            ]:
                started = time.perf_counter()
                record(name, online(features, y, learner, **params)[0] == y, started)
            for name, build in [
                ("linear head", lambda: OnlineAdapterLearner(schema, load_text_encoder(device=DEVICE), seed=seed)),
                ("LoRA rank 8", lambda: OnlineAdapterLearner(schema, load_text_encoder(device=DEVICE), seed=seed, **LORA)),
                ("drift-aware LoRA, continuous", lambda: DriftAwareFoundationLearner(schema, load_text_encoder(device=DEVICE), ADWIN(), "continuous", seed=seed, **LORA)),
            ]:
                if f"{scenario} | {name} | {seed}" in results:
                    continue
                learner, started = build(), time.perf_counter()
                record(name, bench_adapt.prequential(learner, X, y)[0], started, drifts=learner.telemetry.get("drifts"))

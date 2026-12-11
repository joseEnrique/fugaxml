"""More on text (docs/reports/2026-12-11-foundation-text.md): other encoders,
long texts and several labels per text.

    python docs/reports/foundation/bench_text_more.py DEVICE CACHE_DIR OUT.json PART

PART is one of:

- encoders: the four tested encoders on the 20 Newsgroups stream of
  bench_text.py (5,000 posts, 128 tokens, stationary).
- long: the default encoder on that stream with posts cut at 128, 256 or
  512 tokens, or read in pieces (4 of 128, 2 of 256). "accuracy_long" is
  the accuracy on the posts of more than 128 tokens.
- multilabel: GoEmotions (Google Research, the published training part,
  downloaded into CACHE_DIR): Reddit comments with one or more of 28
  emotions; shuffled with the seed, the first 10,000, 64 tokens.

Test-then-train, instance by instance. Seeds 1 to 3. A run that does not
fit in the memory of the device is recorded as such.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_adapt  # noqa: E402
from bench import online  # noqa: E402

from fugaxml.classifier import NaiveBayes  # noqa: E402
from fugaxml.evaluation import prequential_evaluation  # noqa: E402
from fugaxml.foundation import LoRA, OnlineAdapterLearner, load_text_encoder  # noqa: E402
from fugaxml.multilabel import BinaryRelevance, ClassifierChain  # noqa: E402
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream  # noqa: E402

DEVICE, CACHE, OUT, PART = sys.argv[1:5]
ENCODERS = ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2"]
GOEMOTIONS = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
SEEDS = (1, 2, 3)


def lora():
    return LoRA(rank=8, alpha=16, target_modules=("query", "value"))


def embed(model, X):
    return np.concatenate([model.embed(X[i:i + 64]) for i in range(0, len(X), 64)])


def newsgroups(seed, n=5000):
    from sklearn.datasets import fetch_20newsgroups

    data = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"), shuffle=True, random_state=seed)
    keep = [i for i, text in enumerate(data.data) if text.strip()][:n]
    return [data.data[i] for i in keep], np.asarray(data.target)[keep]


def goemotions(seed, n=10000):
    os.makedirs(CACHE, exist_ok=True)
    for name in ("train.tsv", "emotions.txt"):
        if not os.path.exists(os.path.join(CACHE, name)):
            urllib.request.urlretrieve(GOEMOTIONS + name, os.path.join(CACHE, name))
    labels = open(os.path.join(CACHE, "emotions.txt")).read().split()
    rows = [line.rstrip("\n").split("\t") for line in open(os.path.join(CACHE, "train.tsv"), encoding="utf-8")]
    rows = [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))[:n]]
    Y = np.zeros((len(rows), len(labels)), dtype=int)
    for i, row in enumerate(rows):
        Y[i, [int(k) for k in row[1].split(",")]] = 1
    return [row[0] for row in rows], Y, labels


class NoLabels:
    def __init__(self, schema):
        self.n = schema.get_num_labels()

    def predict(self, instance):
        return np.zeros(self.n, dtype=np.int64)

    def train(self, instance):
        pass


def attempt(results, key, run):
    """Run and record `run()` under `key`, unless it is there already."""
    if key in results["runs"]:
        return
    started = time.perf_counter()
    try:
        results["runs"][key] = {**run(), "seconds": time.perf_counter() - started}
    except torch.OutOfMemoryError:
        results["runs"][key] = {"out_of_memory": 1.0}
        torch.cuda.empty_cache()
    print(key, {k: round(v, 1) for k, v in results["runs"][key].items() if isinstance(v, float)}, flush=True)
    json.dump(results, open(OUT, "w"), indent=1)


def single_label(results, prefix, seed, X, y, build_model, long=None):
    """Naive Bayes on frozen embeddings, a linear head and LoRA on one stream of token ids."""
    schema = NumpyStream(X, y).get_schema()

    def scores(hits):
        return {"accuracy": 100 * float(np.mean(hits)), **({"accuracy_long": 100 * float(np.mean(hits[long]))} if long is not None else {})}

    attempt(results, f"{prefix} | frozen encoder + Naive Bayes | {seed}", lambda: scores(online(embed(build_model(), X), y, NaiveBayes)[0] == y))
    for name, adapter in (("linear head", None), ("LoRA rank 8", lora())):
        attempt(results, f"{prefix} | {name} | {seed}",
                lambda: scores(bench_adapt.prequential(OnlineAdapterLearner(schema, build_model(), adapter=adapter, seed=seed), X, y)[0]))


def multi_label(stream, learner):
    r = prequential_evaluation(stream, learner)
    return {**r.cumulative.metrics_dict(), "per_label_f1": r.cumulative.per_label_f1().tolist()}


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__, "runs": {}}
    for seed in SEEDS:
        if PART == "encoders":
            texts, y = newsgroups(seed)
            for model_id in ENCODERS:
                single_label(results, f"encoders | {model_id}", seed, load_text_encoder(model_id).tokenize(texts, 128), y,
                             lambda: load_text_encoder(model_id, device=DEVICE))
        elif PART == "long":
            texts, y = newsgroups(seed)
            tokens = (load_text_encoder(chunks=64).tokenize(texts, 128) != 0).sum(1)  # every token of every post
            results.update(tokens_mean=float(tokens.mean()), share_over_128=float((tokens > 128).mean()), share_over_256=float((tokens > 256).mean()),
                           share_over_512=float((tokens > 512).mean()))
            for length, chunks in ((128, 1), (256, 1), (512, 1), (128, 4), (256, 2)):
                single_label(results, f"long | {chunks} of {length} tokens", seed, load_text_encoder(chunks=chunks).tokenize(texts, length), y,
                             lambda: load_text_encoder(device=DEVICE, chunks=chunks), long=tokens > 128)
        elif PART == "multilabel":
            texts, Y, labels = goemotions(seed)
            results.update(labels=labels, share_with_each_label=Y.mean(0).tolist(), labels_per_instance=float(Y.sum(1).mean()))
            schema = MultiLabelNumpyStream(np.zeros((len(Y), 1)), Y).get_schema()
            words = HashingVectorizer(n_features=1024, alternate_sign=False, norm=None, stop_words="english").transform(texts).toarray().astype(np.float64)
            attempt(results, f"multilabel | no labels | {seed}", lambda: multi_label(MultiLabelNumpyStream(words, Y), NoLabels(schema)))
            attempt(results, f"multilabel | hashed word counts, binary relevance, Naive Bayes | {seed}",
                    lambda: multi_label(MultiLabelNumpyStream(words, Y), BinaryRelevance(MultiLabelNumpyStream(words, Y).get_schema(), NaiveBayes)))
            for model_id in ENCODERS:
                X = load_text_encoder(model_id).tokenize(texts, 64)
                for name, method in (("binary relevance", BinaryRelevance), ("classifier chain", ClassifierChain)):
                    def frozen(method=method):
                        E = embed(load_text_encoder(model_id, device=DEVICE), X)
                        return multi_label(MultiLabelNumpyStream(E, Y), method(MultiLabelNumpyStream(E, Y).get_schema(), NaiveBayes))

                    attempt(results, f"multilabel | {model_id}, frozen, {name}, Naive Bayes | {seed}", frozen)
                for name, adapter in (("linear head", None), ("LoRA rank 8", lora())):
                    attempt(results, f"multilabel | {model_id}, {name} | {seed}", lambda: multi_label(
                        MultiLabelNumpyStream(X, Y),
                        OnlineAdapterLearner(MultiLabelNumpyStream(X, Y).get_schema(), load_text_encoder(model_id, device=DEVICE), adapter=adapter, seed=seed)))
        else:
            raise SystemExit(f"unknown part {PART}")

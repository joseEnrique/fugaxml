"""Thresholds learned online against 0.5 for every label
(docs/reports/2026-12-11-multilabel.md, section "Thresholds learned online"):

    python docs/reports/multilabel/bench_thresholds.py DEVICE DATA_DIR OUT.json PART

PART is one of:

- classical: the five MEKA files of bench_multilabel.py in DATA_DIR; binary
  relevance, a classifier chain and an ensemble of 10 chains of Naive
  Bayes, and binary relevance of Hoeffding trees. DEVICE is not used.
- text: GoEmotions as in docs/reports/foundation/bench_text_more.py
  (downloaded into DATA_DIR; 10,000 comments, 28 labels, 64 tokens), the
  default text encoder with a linear head and with LoRA rank 8, seeds 1 to 3.

Each learner runs twice on the same stream, test-then-train: as it is, and
inside `OnlineThresholds` with its defaults.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "foundation"))

from fugaxml.classifier import HoeffdingTree, NaiveBayes  # noqa: E402
from fugaxml.evaluation import prequential_evaluation  # noqa: E402
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, EnsembleOfChains, OnlineThresholds, multilabel_stream_from_file  # noqa: E402

DEVICE, DATA, OUT, PART = sys.argv[1:5]
DATASETS = {"Yeast": ("Yeast.arff", 14), "Scene": ("Scene.arff", 6), "Music": ("Music.arff", 6),
            "TMC2007-500": ("A-TMC7-REDU-X2-500.arff", 22), "20NG": ("20NG-F.arff", 20)}
CLASSICAL = {"binary relevance, Naive Bayes": lambda s: BinaryRelevance(s, NaiveBayes),
             "classifier chain, Naive Bayes": lambda s: ClassifierChain(s, NaiveBayes),
             "ensemble of 10 chains, Naive Bayes": lambda s: EnsembleOfChains(s, NaiveBayes, 10),
             "binary relevance, Hoeffding tree": lambda s: BinaryRelevance(s, HoeffdingTree)}


def record(results, key, stream, build):
    """Run `build(schema)` plain and inside OnlineThresholds on `stream`."""
    for variant, wrap in (("0.5", lambda learner: learner), ("online thresholds", OnlineThresholds)):
        name = f"{key} | {variant}"
        if name in results["runs"]:
            continue
        stream.restart()
        learner, started = wrap(build(stream.get_schema())), time.perf_counter()
        r = prequential_evaluation(stream, learner)
        f1 = r.cumulative.per_label_f1()
        results["runs"][name] = {**r.cumulative.metrics_dict(), "labels_with_f1_above_0": int(np.nansum(f1 > 0)), "seconds": time.perf_counter() - started,
                                 **({"thresholds": learner.thresholds.tolist()} if variant != "0.5" else {})}
        print(name, {k: round(v, 2) for k, v in results["runs"][name].items() if isinstance(v, float)}, flush=True)
        json.dump(results, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
    if PART == "classical":
        for dataset, (file, n_labels) in DATASETS.items():
            stream = multilabel_stream_from_file(os.path.join(DATA, file), labels=-n_labels)
            for name, build in CLASSICAL.items():
                record(results, f"{dataset} | {name}", stream, build)
    elif PART == "text":
        import bench_text_more as text  # its arguments are these: DEVICE, cache folder, OUT, PART

        from fugaxml.foundation import OnlineAdapterLearner, load_text_encoder
        from fugaxml.stream import MultiLabelNumpyStream

        for seed in (1, 2, 3):
            texts, Y, labels = text.goemotions(seed)
            X = load_text_encoder().tokenize(texts, 64)
            for name, adapter in (("linear head", None), ("LoRA rank 8", text.lora())):
                record(results, f"GoEmotions | all-MiniLM-L6-v2, {name} | {seed}", MultiLabelNumpyStream(X, Y),
                       lambda schema: OnlineAdapterLearner(schema, load_text_encoder(device=DEVICE), adapter=adapter, seed=seed))
    else:
        raise SystemExit(f"unknown part {PART}")

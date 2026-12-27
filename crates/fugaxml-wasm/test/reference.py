"""Writes reference.json: what the Python API gives for each learner of the
JavaScript catalog on a synthetic stream, with default parameters (small
ensembles). test.mjs asks the WebAssembly build for the same.

    python crates/fugaxml-wasm/test/reference.py [another file to write]
"""
import json
import sys
from pathlib import Path

import fugaxml.anomaly as anomaly
import fugaxml.classifier as classifier
import fugaxml.regressor as regressor
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.generator import SEA, AgrawalGenerator, HyperPlaneClassification, HyperPlaneRegression

#: The same in test.mjs, by the names of the Rust core.
SMALL = dict(ensemble_size=10)
out = {}

for name in ("NaiveBayes", "HoeffdingTree", "HoeffdingAdaptiveTree", "EFDT", "KNN", "SGDClassifier", "PassiveAggressiveClassifier", "OnlineBagging",
             "AdaptiveRandomForestClassifier", "StreamingRandomPatches", "MajorityClass", "NoChange"):
    ensemble = name in ("OnlineBagging", "AdaptiveRandomForestClassifier", "StreamingRandomPatches")
    for stream in (SEA(), AgrawalGenerator()):
        learner = getattr(classifier, name)(stream.get_schema(), **(SMALL if ensemble else {}))
        result = prequential_evaluation(stream, learner, max_instances=20_000, window_size=5_000)
        out[f"{name}/{type(stream).__name__.removesuffix('Generator')}"] = [result.cumulative.accuracy(), result.cumulative.kappa()]

for name in ("TargetMean", "KNNRegressor", "SGDRegressor", "PassiveAggressiveRegressor", "FIMTDD", "AdaptiveRandomForestRegressor"):
    stream = HyperPlaneRegression()
    learner = getattr(regressor, name)(stream.get_schema(), **(SMALL if name.startswith("Adaptive") else {}))
    result = prequential_evaluation(stream, learner, max_instances=10_000)
    out[f"{name}/HyperPlaneRegression"] = [result.cumulative.mae(), result.cumulative.rmse()]

for name, params in (("HalfSpaceTrees", {}), ("OnlineIsolationForest", {}), ("RobustRandomCutForest", dict(tree_size=256, n_trees=20))):
    stream = HyperPlaneClassification()
    detector, total = getattr(anomaly, name)(stream.get_schema(), **params), 0.0
    for _ in range(3_000):
        instance = stream.next_instance()
        total += detector.score_instance(instance)
        detector.train(instance)
    out[f"{name}/HyperPlaneClassification"] = [total]

Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("reference.json")).write_text(json.dumps(out, indent=1) + "\n")
print(len(out), "results")

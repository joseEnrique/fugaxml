"""Writes reference.json: what the Python API gives for each learner,
clusterer, drift detector and transform of the JavaScript catalog on a
synthetic stream, with default parameters (small ensembles). test.mjs asks
the WebAssembly build for the same.

    python crates/fugaxml-wasm/test/reference.py [another file to write]
"""
import json
import sys
from pathlib import Path

import numpy as np

import fugaxml
import fugaxml.anomaly as anomaly
import fugaxml.classifier as classifier
import fugaxml.cluster as cluster
import fugaxml.preprocessing as preprocessing
import fugaxml.regressor as regressor
from fugaxml.drift import detectors
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.generator import SEA, AgrawalGenerator, HyperPlaneClassification, HyperPlaneRegression

#: The same in test.mjs, by the names of the Rust core.
SMALL = {name: dict(ensemble_size=10) for name in ("OnlineBagging", "OnlineAdwinBagging", "LeveragingBagging", "AdaptiveRandomForestClassifier",
                                                   "StreamingRandomPatches", "AdaptiveRandomForestRegressor", "SOKNL")}
SMALL |= {name: dict(boosting_iterations=10) for name in ("OnlineSmoothBoost", "StreamingGradientBoostedTrees")}
SMALL |= {"RobustRandomCutForest": dict(tree_size=256, n_trees=20), "StreamRHF": dict(num_trees=20)}
SMALL |= {"Denstream_with_dbscan": dict(epsilon=0.5)}       # with the default radius it forms no micro-cluster on this stream
out = {}


def total(values) -> float:
    """The values added one after another, as test.mjs adds them (numpy adds in pairs)."""
    return float(sum(float(v) for v in values))


for name in ("NaiveBayes", "HoeffdingTree", "HoeffdingAdaptiveTree", "EFDT", "KNN", "WeightedkNN", "SAMkNN", "SGDClassifier", "PassiveAggressiveClassifier",
             "OnlineBagging", "OnlineAdwinBagging", "LeveragingBagging", "OzaBoost", "OnlineSmoothBoost", "DynamicWeightedMajority",
             "AdaptiveRandomForestClassifier", "StreamingRandomPatches", "StochasticGradientTree", "StreamingGradientBoostedTrees", "CSMOTE", "MajorityClass",
             "NoChange"):
    for stream in (SEA(), AgrawalGenerator()):
        learner = getattr(classifier, name)(stream.get_schema(), **SMALL.get(name, {}))
        result = prequential_evaluation(stream, learner, max_instances=20_000, window_size=5_000)
        out[f"classifier/{name}/{type(stream).__name__.removesuffix('Generator')}"] = [result.cumulative.accuracy(), result.cumulative.kappa()]

for name in ("TargetMean", "FadingTargetMean", "NoChange", "KNNRegressor", "SGDRegressor", "PassiveAggressiveRegressor", "FIMTDD", "ORTO", "ARFFIMTDD",
             "SOKNLBT", "AdaptiveRandomForestRegressor", "SOKNL", "StochasticGradientTree", "StreamingGradientBoostedRegression", "ShrubsRegressor"):
    stream = HyperPlaneRegression()
    learner = getattr(regressor, name)(stream.get_schema(), **SMALL.get(name, {}))
    result = prequential_evaluation(stream, learner, max_instances=10_000)
    out[f"regressor/{name}/HyperPlaneRegression"] = [result.cumulative.mae(), result.cumulative.rmse()]

# The sum of the scores, and the area under the curve with class 1 as the anomaly.
for name in ("HalfSpaceTrees", "OnlineIsolationForest", "StreamingIsolationForest", "IForestASD", "AdaptiveIsolationForest", "RobustRandomCutForest", "RSHash",
             "Loda", "StreamRHF"):
    stream = HyperPlaneClassification()
    detector, scores, labels = getattr(anomaly, name)(stream.get_schema(), **SMALL.get(name, {})), [], []
    for _ in range(3_000):
        instance = stream.next_instance()
        scores.append(detector.score_instance(instance))
        labels.append(instance.y_index)
        detector.train(instance)
    out[f"anomaly/{name}/HyperPlaneClassification"] = [sum(scores), fugaxml.auc(np.array(scores, dtype=np.float64), np.array(labels, dtype=np.uint32))]

# The micro-clusters after 3,000 instances: how many, their weight, and the sum of their centres.
for name in ("Clustream", "Clustream_with_kmeans", "ClusTree", "Denstream_with_dbscan"):
    stream = HyperPlaneClassification()
    clusterer = getattr(cluster, name)(stream.get_schema(), **SMALL.get(name, {}))
    for _ in range(3_000):
        clusterer.train(stream.next_instance())
    micro = clusterer.get_micro_clustering_result()
    out[f"clusterer/{name}/HyperPlaneClassification"] = [len(micro.get_centers()), total(micro.get_weights()), total(v for center in micro.get_centers() for v in center)]

# Where each detector signals over errors whose rate goes from 10 % to 60 % at 2,000.
for name in ("ADWIN", "DDM", "EDDM", "RDDM", "STEPD", "PageHinkley", "CUSUM", "GeometricMovingAverage", "EWMAChart", "HDDMAverage", "HDDMWeighted", "SEED", "OPTWIN"):
    detector, at = getattr(detectors, name)(), []
    for i in range(4_000):
        detector.add_element(float((i * 7919) % 100 < (10 if i < 2_000 else 60)))
        if detector.detected_change():
            at.append(i)
    out[f"detector/{name}"] = at

# The sum of what each transform gives for 2,000 instances with numeric and nominal columns.
for name in ("Imputer", "StandardScaler", "RobustScaler", "MinMaxScaler", "OneHotEncoder"):
    stream = AgrawalGenerator()
    transform = getattr(preprocessing, name)(stream.get_schema())
    out[f"transform/{name}/Agrawal"] = [total(v for _ in range(2_000) for v in transform.update(stream.next_instance().x))]

Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("reference.json")).write_text(json.dumps(out, indent=1) + "\n")
print(len(out), "results")

"""fugaxml: online machine learning with a Rust core.

Inspired by CapyMOA (https://capymoa.org), whose Python API it reproduces;
see the README for acknowledgements.

Two ways to use it:

* **Array API** (this module): models take NumPy arrays and run whole
  loops in Rust::

      import fugaxml as rs
      model = rs.HoeffdingTree(n_features=20, n_classes=5)
      result = model.prequential(X, y, window_size=1000)

* **CapyMOA-style API** (`fugaxml.stream`, `fugaxml.classifier`,
  `fugaxml.evaluation`, `fugaxml.drift.detectors`): schemas, streams
  of instances, `train`/`predict`, `prequential_evaluation`, same names and
  parameters as CapyMOA::

      from fugaxml.stream import stream_from_file
      from fugaxml.classifier import HoeffdingTree
      from fugaxml.evaluation import prequential_evaluation

      stream = stream_from_file("data.arff")
      learner = HoeffdingTree(stream.get_schema())
      results = prequential_evaluation(stream, learner, window_size=1000)
      print(results.cumulative.accuracy())
"""
from ._core import (
    AdaptiveModelSelection,
    AutoClass,
    BanditClassifier,
    SuccessiveHalving,
    EFDT,
    HalfSpaceTrees,
    HoeffdingAdaptiveTree,
    KNN,
    WeightedKNN,
    SAMkNN,
    CSMOTE,
    LinearClassifier,
    AdaptiveRandomForest,
    Adwin,
    AnomalyDetector,
    AdwinBagging,
    Classifier,
    Clusterer,
    Detector,
    DynamicWeightedMajority,
    MajorityClass,
    NoChange,
    OnlineSmoothBoost,
    OzaBoost,
    HoeffdingTree,
    Metrics,
    NaiveBayes,
    OzaBag,
    PrequentialEvaluator,
    Regressor,
    SlidingMetrics,
    StochasticGradientTree,
    StreamingGradientBoostedTrees,
    __version__,
    auc,
    from_bytes,
    load,
    read_arff,
    read_csv,
)

__all__ = [
    "AdaptiveModelSelection",
    "AutoClass",
    "BanditClassifier",
    "SuccessiveHalving",
    "EFDT",
    "HalfSpaceTrees",
    "HoeffdingAdaptiveTree",
    "KNN",
    "WeightedKNN",
    "SAMkNN",
    "CSMOTE",
    "LinearClassifier",
    "AdaptiveRandomForest",
    "Adwin",
    "AnomalyDetector",
    "AdwinBagging",
    "Classifier",
    "Clusterer",
    "Detector",
    "DynamicWeightedMajority",
    "MajorityClass",
    "NoChange",
    "OnlineSmoothBoost",
    "OzaBoost",
    "HoeffdingTree",
    "Metrics",
    "NaiveBayes",
    "OzaBag",
    "PrequentialEvaluator",
    "Regressor",
    "SlidingMetrics",
    "StochasticGradientTree",
    "StreamingGradientBoostedTrees",
    "__version__",
    "auc",
    "from_bytes",
    "load",
    "read_arff",
    "read_csv",
]

"""The CapyMOA-style API of fugaxml.

    python python/examples/capymoa_style.py

Every import below has the same name in CapyMOA: replace `fugaxml` by
`capymoa` and this script runs on CapyMOA (except `learner.save` / `load`).
"""
import tempfile

import numpy as np

from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree, NaiveBayes, OnlineBagging, load
from fugaxml.drift.detectors import ADWIN
from fugaxml.evaluation import ClassificationEvaluator, prequential_evaluation
from fugaxml.stream import NumpyStream, Schema

rng = np.random.default_rng(0)

# A stream with an abrupt concept drift half-way: 3 features, 2 classes.
n = 40_000
X = rng.uniform(0, 10, size=(n, 3))
y = np.where(X[:, 0] + X[:, 1] <= 8, "low", "high")
y[n // 2:] = np.where(y[n // 2:] == "low", "high", "low")

stream = NumpyStream(X, y, dataset_name="sea-like", feature_names=["a", "b", "c"], target_name="level")
schema = stream.get_schema()
print(schema, "\n")

learners = {
    "NaiveBayes": NaiveBayes(schema),
    "HoeffdingTree": HoeffdingTree(schema, grace_period=200, confidence=1e-3),
    "OnlineBagging": OnlineBagging(schema, ensemble_size=10),
    "ARF": AdaptiveRandomForestClassifier(schema, ensemble_size=30, number_of_jobs=1),
}
print(f"{'learner':<14} {'accuracy':>8} {'kappa':>7} {'kappa_t':>8} {'kappa_m':>8} {'seconds':>8}  accuracy per window")
results = {}
for name, learner in learners.items():
    r = prequential_evaluation(stream, learner, window_size=5_000)
    results[name] = r
    windows = " ".join(f"{a:5.1f}" for a in r.windowed.accuracy())
    print(f"{name:<14} {r.cumulative.accuracy():8.2f} {r.cumulative.kappa():7.2f} {r.cumulative.kappa_t():8.2f} "
          f"{r.cumulative.kappa_m():8.2f} {r.wallclock():8.3f}  {windows}")

print("\nPer-class recall of ARF:", {schema.get_value_for_index(i): round(results["ARF"][f"recall_{i}"], 2) for i in schema.get_label_indexes()})

# Instance-by-instance loop with a manual evaluator and a drift detector on the errors.
stream.restart()
learner = HoeffdingTree(schema)
evaluator = ClassificationEvaluator(schema=schema)
detector = ADWIN(delta=0.002)
for instance in stream:
    prediction = learner.predict(instance)          # None until the model can vote
    evaluator.update(instance.y_index, prediction)
    detector.add_element(float(prediction != instance.y_index))
    learner.train(instance)
print(f"\nManual loop: accuracy {evaluator.accuracy():.2f} %, ADWIN detected error increases at {detector.detection_index}")

# Save a trained learner and load it back.
with tempfile.TemporaryDirectory() as d:
    learners["ARF"].save(f"{d}/arf.bin")
    restored = load(f"{d}/arf.bin")
    stream.restart()
    instance = stream.next_instance()
    same = Schema.is_compatible_with(restored.schema, schema)
    print("Restored ARF predicts", restored.schema.get_value_for_index(restored.predict(instance)), "| schema preserved:", same)

try:
    from fugaxml.evaluation.visualization import plot_windowed_results

    path = plot_windowed_results(*results.values(), metric="accuracy", figure_path=tempfile.gettempdir(), figure_name="fugaxml_accuracy")
    print("Plot written to", path)
except ImportError as e:
    print("Plot skipped:", e)

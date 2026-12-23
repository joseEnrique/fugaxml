"""Basic use of an installed wheel; run by the release workflow on each
platform it can execute, from outside the source tree:

    pip install <the wheel> && python smoke_wheel.py <repository root>

Checks that every module imports with NumPy as the only other package,
that the native module loads and that the main paths work: a model on
a stream, the evaluation loop in Rust, the array API, saving and loading, and
the built-in foundation backend on the tiny model stored in the repository
(no download)."""
import importlib
import os
import pkgutil
import sys
import tempfile

import numpy as np

import fugaxml
from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree
from fugaxml.classifier import load as load_classifier
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import FoundationModel, OnlineTransferLearner
from fugaxml.stream import NumpyStream
from fugaxml.stream.generator import SEA

root = sys.argv[1]
assert os.path.abspath(root) not in os.path.abspath(fugaxml.__file__), "this must test the installed wheel, not the source tree"

for module in pkgutil.walk_packages(fugaxml.__path__, "fugaxml."):
    importlib.import_module(module.name)  # an optional package is asked for when it is used, not when its module is imported

stream = SEA()
results = prequential_evaluation(stream, AdaptiveRandomForestClassifier(stream.get_schema(), ensemble_size=5), max_instances=5_000)
assert results.cumulative.accuracy() > 80, results.cumulative.accuracy()

rng = np.random.default_rng(0)
X = rng.uniform(0, 10, size=(5_000, 3))
y = (X[:, 0] + X[:, 1] <= 8).astype(np.uint32)
assert fugaxml.HoeffdingTree(3, 2).prequential(X, y)["accuracy"] > 0.9

tree = HoeffdingTree(stream.get_schema())
for _ in range(1_000):
    tree.train(stream.next_instance())
with tempfile.TemporaryDirectory() as folder:
    tree.save(os.path.join(folder, "tree.fxm"))
    restored = load_classifier(os.path.join(folder, "tree.fxm"))
instance = stream.next_instance()
assert restored.predict(instance) == tree.predict(instance)

encoder = FoundationModel.from_pretrained(os.path.join(root, "crates", "fugaxml-foundation", "tests", "fixtures", "tiny-chronos"), backend="candle")
windows = rng.normal(10, 2, size=(40, 24))
assert encoder.embed(windows).shape == (40, encoder.embedding_dim)
labels = (windows.mean(axis=1) > 10).astype(np.int64)
learner = OnlineTransferLearner(NumpyStream(windows, labels).get_schema(), encoder, HoeffdingTree)
for item in NumpyStream(windows, labels):
    learner.predict(item)
    learner.train(item)
assert encoder.forecast(windows[0], prediction_length=4, num_samples=3).shape == (3, 4)

print("wheel ok:", os.path.dirname(fugaxml.__file__))

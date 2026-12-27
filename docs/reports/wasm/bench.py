"""Speed of the native build through the Python API, for the cases of cases.mjs:
instances per second of a prequential evaluation, median of 5 runs after one to
warm up. One JSON line for each case.

    python docs/reports/wasm/bench.py > docs/reports/wasm/native.jsonl
"""
import json
import platform
import time

import fugaxml
import fugaxml.classifier as classifier
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.generator import SEA, AgrawalGenerator

INSTANCES = 200_000
CASES = [("NaiveBayes", SEA, {}), ("NaiveBayes", AgrawalGenerator, {}), ("HoeffdingTree", SEA, {}), ("HoeffdingTree", AgrawalGenerator, {}),
         ("HoeffdingAdaptiveTree", SEA, {}), ("HoeffdingAdaptiveTree", AgrawalGenerator, {}), ("SGDClassifier", SEA, {}), ("KNN", SEA, {}),
         ("AdaptiveRandomForestClassifier", SEA, dict(ensemble_size=10)), ("AdaptiveRandomForestClassifier", AgrawalGenerator, dict(ensemble_size=10))]

for name, generator, params in CASES:
    seconds = []
    for _ in range(6):
        stream = generator()
        learner = getattr(classifier, name)(stream.get_schema(), **params)
        started = time.perf_counter()
        result = prequential_evaluation(stream, learner, max_instances=INSTANCES, window_size=1000)
        seconds.append(time.perf_counter() - started)
    median = sorted(seconds[1:])[2]
    print(json.dumps({"platform": f"python {platform.python_version()} native, fugaxml {fugaxml.__version__}", "learner": name,
                      "generator": generator.__name__.removesuffix("Generator"), "instances": INSTANCES, "seconds": median,
                      "per_second": round(INSTANCES / median), "accuracy": result.cumulative.accuracy()}), flush=True)

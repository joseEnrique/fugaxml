"""Generates the two extra classification drift streams with fugaxml's
generators and DriftStream, and writes them as ARFF files in data/ so that
CapyMOA and fugaxml read identical rows.

* rbf_abrupt.arff: RandomRBFGenerator (10 numeric attributes, 3 classes,
  50 centroids) with model seeds 1 -> 2 -> 3, AbruptDrift at 5000 and 10000,
  15000 rows (every concept change redraws all centroids).
* sine_gradual.arff: SineGenerator functions 1 -> 3 -> 2 (4 attributes, 2
  irrelevant), GradualDrift(position 5000, width 2000) and
  GradualDrift(position 10000, width 2000), 15000 rows.
"""
from pathlib import Path

from fugaxml.stream.drift import AbruptDrift, DriftStream, GradualDrift
from fugaxml.stream.generator import RandomRBFGenerator, SineGenerator

HERE = Path(__file__).resolve().parent
N = 15000


def write_arff(stream, n, path, relation):
    sc = stream.get_schema()
    X, y = stream._take(n)
    assert not any(sc.categorical), "numeric attributes only"
    labels = sc.get_label_values()
    with open(path, "w") as f:
        f.write(f"@relation {relation}\n\n")
        for name in sc.feature_names:
            f.write(f"@attribute {name} numeric\n")
        f.write("@attribute class {" + ",".join(labels) + "}\n\n@data\n")
        for row, c in zip(X.tolist(), y.tolist()):
            f.write(",".join(repr(float(v)) for v in row) + "," + labels[int(c)] + "\n")


def rbf(seed):
    return RandomRBFGenerator(model_random_seed=seed, instance_random_seed=seed, number_of_classes=3,
                              number_of_attributes=10, number_of_centroids=50)


if __name__ == "__main__":
    abrupt = DriftStream(stream=[rbf(1), AbruptDrift(position=5000), rbf(2), AbruptDrift(position=10000), rbf(3)])
    write_arff(abrupt, N, HERE / "data/rbf_abrupt.arff", "rbf_abrupt")
    gradual = DriftStream(stream=[SineGenerator(classification_function=1), GradualDrift(position=5000, width=2000),
                                  SineGenerator(classification_function=3), GradualDrift(position=10000, width=2000),
                                  SineGenerator(classification_function=2)])
    write_arff(gradual, N, HERE / "data/sine_gradual.arff", "sine_gradual")
    print("ok")

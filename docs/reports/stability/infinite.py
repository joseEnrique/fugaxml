"""What 20 instances with an infinite value do to every classifier and regressor.

    python docs/reports/stability/infinite.py

Each learner sees 200 clean instances, then 20 with one infinite feature, then 80 clean ones; a second
copy sees the same 300 with no infinite value. Printed: whether the infinite values were refused, and
the quality on the last 80 of both copies (accuracy for classifiers, mean absolute error for regressors).
A learner that refuses them ends as the clean copy would if those 20 instances were left out.
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "capabilities"))
import probe as P  # noqa: E402

from fugaxml import classifier, regressor  # noqa: E402

warnings.filterwarnings("ignore")


def run(kind, name, schema, dirty):
    learner, answers, refused = P.make_for(kind, name, schema), [], 0
    for i in range(P.N):
        x = P.X[i].copy()
        if dirty and 200 <= i < 220:
            x[i % 4] = np.inf if i % 2 else -np.inf
        inst = P.instance(kind, schema, x, i)
        try:
            answer = learner.predict(inst)
            learner.train(inst)
        except ValueError:
            answer, refused = None, refused + 1
        answers.append(answer)
    tail = answers[220:]
    if kind == "classifier":
        return refused, float(np.mean([a == P.YC[220 + i] for i, a in enumerate(tail)]))
    return refused, float(np.mean([abs(float(a) - P.YR[220 + i]) if a is not None else np.nan for i, a in enumerate(tail)]))


if __name__ == "__main__":
    print("| Learner | Infinite values | Last 80, clean stream | Last 80, after the infinite values |")
    print("|---|---|---:|---:|")
    for kind, module, base, schema in (("classifier", classifier, "Classifier", P.CS), ("regressor", regressor, "Regressor", P.RS)):
        for name in P.public(module, base):
            _, clean = run(kind, name, schema, False)
            refused, dirty = run(kind, name, schema, True)
            print(f"| `{name}` | {'refused' if refused == 20 else 'computed with' if refused == 0 else f'{refused} of 20 refused'} | {clean:.3f} | {dirty:.3f} |")

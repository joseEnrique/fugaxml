# Whole arrays at once

When the data is already in NumPy arrays, the classes at the top level of
`fugaxml` process whole arrays inside Rust in one call. There is no schema
and no instance object: a model is created from the number of attributes and
classes. This is the fastest way to use the library.

```python
import numpy as np

import fugaxml as fx

rng = np.random.default_rng(0)
n = 100_000
X = rng.uniform(0, 10, size=(n, 3))                 # float64
y = (X[:, 0] + X[:, 1] <= 8).astype(np.uint32)      # class indices
y[n // 2:] ^= 1                                     # the labels swap half-way: a drift
```

## Test-then-train over an array

```python
model = fx.HoeffdingTree(3, 2)
result = model.prequential(X, y, window_size=20_000)

print(f"accuracy {result['accuracy']:.3f}, {result['instances_per_second']:,.0f} instances per second")
print("per window:", " ".join(f"{w['accuracy']:.2f}" for w in result["windows"]))
```

<!-- output -->
```text
accuracy 0.899, 5,985,286 instances per second
per window: 0.97 0.99 0.83 0.76 0.94
```

## Comparing models

```python
models = {
    "Naive Bayes": fx.NaiveBayes(3, 2),
    "Hoeffding Tree": fx.HoeffdingTree(3, 2),
    "Adaptive Random Forest": fx.AdaptiveRandomForest(3, 2, n_models=10, seed=1),
}
for name, model in models.items():
    r = model.prequential(X, y, window_size=20_000)
    print(f"{name:<24} accuracy {r['accuracy']:.3f}   macro F1 {r['macro_f1']:.3f}   {r['instances_per_second']:>10,.0f} instances per second")
```

<!-- output -->
```text
Naive Bayes              accuracy 0.492   macro F1 0.465    8,238,291 instances per second
Hoeffding Tree           accuracy 0.899   macro F1 0.899    6,057,749 instances per second
Adaptive Random Forest   accuracy 0.994   macro F1 0.994      330,819 instances per second
```

## Learning and predicting in blocks

`learn` and `predict` take arrays; `learn_one` and `predict_one` take one
row:

```python
tree = fx.HoeffdingTree(3, 2)
tree.learn(X[:10_000], y[:10_000])

print("predict:", tree.predict(X[10_000:10_008]))
print("true:   ", y[10_000:10_008])
print("probabilities of one row:", tree.predict_proba_one(X[10_000]).round(3))

tree.learn_one(X[10_000], int(y[10_000]))
print(tree.n_nodes, "nodes,", tree.model_bytes, "bytes")
```

<!-- output -->
```text
predict: [0 0 0 0 0 1 0 0]
true:    [0 0 0 0 0 1 0 0]
probabilities of one row: [1. 0.]
9 nodes, 4016 bytes
```

## Feeding blocks as they arrive

One evaluator fed block by block gives the same result as one call over the
whole array:

```python
evaluator = fx.PrequentialEvaluator(n_classes=2, window_size=20_000)
model = fx.HoeffdingTree(3, 2)
for start in range(0, n, 4_096):
    evaluator.process(model, X[start:start + 4_096], y[start:start + 4_096])
print(f"accuracy {evaluator.accuracy:.3f} over {evaluator.instances:,} instances")
```

<!-- output -->
```text
accuracy 0.899 over 100,000 instances
```

## Drift detection on an array

```python
detector = fx.Adwin(delta=0.002)
errors = np.concatenate([rng.random(3_000) < 0.1, rng.random(3_000) < 0.5]).astype(np.float64)
print("detections at:", detector.update_many(errors).tolist())
```

<!-- output -->
```text
detections at: [3039, 3071, 3103]
```

## Saving

```python
tree.save("tree.fxm")
restored = fx.load("tree.fxm")
print("same predictions:", bool((restored.predict(X[:1_000]) == tree.predict(X[:1_000])).all()))
```

<!-- output -->
```text
same predictions: True
```

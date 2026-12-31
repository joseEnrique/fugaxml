# Playground

Online learning in this page: choose a stream, put a concept drift in it,
choose the models and their parameters, and watch them learn side by side.
It is FugaxML's Rust core compiled to WebAssembly ([the JavaScript
package](javascript.md)); every model runs in its own Web Worker, and nothing
is sent anywhere.

<iframe src="playground/app.html" title="FugaxML playground" loading="lazy" style="width: 100%; height: 1500px; border: 0;"></iframe>

[Open the playground in its own tab](playground/app.html)

## What to try

- **A drift and a tree that adapts.** The page starts with SEA changing from
  function 1 to function 3 at instance 25,000. Press *Run*: the three lines
  dip at the dashed line, and the triangles under the axis are where each
  model's ADWIN detector signalled the change.
- **A sharper change.** Set *width* to 0 (the concept changes at once) or
  *function* after the drift to 2, and run again.
- **Parameters.** Open a model and change `grace_period` or
  `leaf_prediction`; add the same model twice with different values to
  compare them. A value the library refuses is reported in the table.
- **An ensemble.** Add `AdaptiveRandomForestClassifier`; with its 100 trees
  it is the slowest line to advance. `n_trees` set to 10 is ten times faster.
- **Regression.** Choose `HyperPlaneRegression` as the source: the models
  offered change to regressors, and the chart to the error (RMSE) by window.
- **Anomalies.** Choose the task *Detect anomalies*: the source becomes
  `RandomRBF`, one of its classes is made rare (5 % of its instances are
  kept) and the models change to anomaly detectors, which never see the
  class. The chart is the area under the ROC curve by window: 0.5 is a
  detector that knows nothing, 1 one that ranks every anomaly first.
- **Clusters.** Choose the task *Cluster*: the models change to clusterers,
  the chart to the mean squared distance from each instance to the nearest
  micro-cluster, and the table adds the number of clusters and their purity
  (how much each cluster holds one class).
- **A transform.** *Transform the features first* puts a scaler, an imputer
  or a one-hot encoder before every model; it learns from the stream as the
  models do.
- **Your own data.** Choose *A CSV file of yours*: the file is read in the
  page, the target is the column you choose, columns that are not numbers
  become categories, and empty cells are missing values.

## How to read it

Each instance is predicted first and learned afterwards (test, then train),
so every number is on data the model had not seen. The chart shows the
accuracy (or the RMSE, the area under the curve, or the distance to the
clusters) inside each window; the table shows it over the whole
stream, with the size of the model and the instances it processed per
second in your browser. The numbers are the ones the Python API gives for
the same stream and parameters.

Limits: up to six models at a time; one drift in a stream, and its dashed
line is not drawn when a class is made rare (the stream is then shorter than
its source); the generators, models, detectors and transforms are those of
the JavaScript package, a part of what the Python API has ([what is included](javascript.md#what-is-in-the-package)).

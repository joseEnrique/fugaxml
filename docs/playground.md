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
- **Your own data.** Choose *A CSV file of yours*: the file is read in the
  page, the target is the column you choose, columns that are not numbers
  become categories, and empty cells are missing values.

## How to read it

Each instance is predicted first and learned afterwards (test, then train),
so every number is on data the model had not seen. The chart shows the
accuracy (or the RMSE) inside each window; the table shows it over the whole
stream, with the size of the model and the instances it processed per
second in your browser. The numbers are the ones the Python API gives for
the same stream and parameters.

Limits: up to six models at a time; one drift in a stream; the generators,
models and detectors are those of the JavaScript package, a part of what
the Python API has ([what is included](javascript.md#what-is-in-the-package)).

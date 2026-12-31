# `fugaxml.evaluation.visualization`

Plots of evaluation results (`capymoa.evaluation.visualization`). Needs matplotlib.

## `plot_windowed_results`

```python
plot_windowed_results(*results, metric: str = 'accuracy', plot_title: str | None = None, xlabel: str | None = None, ylabel: str | None = None, figure_path: str = './', figure_name: str | None = None, save_only: bool = True, prevent_plotting_drifts: bool = False, ymin: float | None = None, ymax: float | None = None)
```

Plot one windowed metric for one or more `PrequentialResults`.

With `save_only=True` (default) the figure is written to
`figure_path/figure_name.pdf` (name derived from the metric when omitted)
and the path is returned; otherwise it is shown and the matplotlib
figure is returned. `prevent_plotting_drifts` is accepted for
compatibility (these streams carry no drift annotations).

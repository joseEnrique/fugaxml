"""Plots of evaluation results (`capymoa.evaluation.visualization`). Needs matplotlib."""
from __future__ import annotations

import os
from warnings import warn

import numpy as np

from . import PrequentialResults


def plot_windowed_results(
    *results,
    metric: str = "accuracy",
    plot_title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    figure_path: str = "./",
    figure_name: str | None = None,
    save_only: bool = True,
    prevent_plotting_drifts: bool = False,
    ymin: float | None = None,
    ymax: float | None = None,
):
    """Plot one windowed metric for one or more `PrequentialResults`.

    With `save_only=True` (default) the figure is written to
    `figure_path/figure_name.pdf` (name derived from the metric when omitted)
    and the path is returned; otherwise it is shown and the matplotlib
    figure is returned. `prevent_plotting_drifts` is accepted for
    compatibility (these streams carry no drift annotations).
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("plot_windowed_results needs matplotlib: pip install matplotlib") from e

    for result in results:
        if not isinstance(result, PrequentialResults):
            raise TypeError("Only PrequentialResults class are valid")
    if not results:
        raise ValueError("at least one PrequentialResults is required")

    series = []
    for result in results:
        if result.windowed is None:
            print(f"No windowed results for {result.learner} (window_size=None). Skipping.")
            continue
        header = result.windowed.metrics_header()
        if metric not in header:
            print(f"Column '{metric}' not found in metrics DataFrame for {result.learner}. Skipping.")
            continue
        rows = result.windowed.result_windows
        col = header.index(metric)
        series.append((result.learner, [r[0] for r in rows], np.array([r[col] for r in rows], dtype=float)))
    if not series:
        print("No valid DataFrames to plot.")
        return None

    values = np.concatenate([v for _, _, v in series])
    lo = np.nanmin(values) if ymin is None else ymin
    hi = np.nanmax(values) if ymax is None else ymax
    padding = 0.05 * (hi - lo)
    fig = plt.figure(figsize=(12, 5))
    for label, x, v in series:
        plt.plot(x, v, label=label, marker="o", linestyle="-", markersize=5)
        if np.isnan(v).any():
            warn(f"Results for '{label}' contains NaNs.")
    plt.xlabel(xlabel if xlabel is not None else "# Instances")
    plt.ylabel(ylabel if ylabel is not None else metric)
    plt.title(plot_title if plot_title is not None else metric)
    plt.ylim(lo - 2 * padding, hi + 2 * padding)
    plt.grid(True)
    plt.legend()
    if not save_only:
        plt.show()
        return fig
    name = figure_name or (metric.replace(" ", "_").replace("(", "").replace(")", "").lower() + "_windowed")
    out = os.path.join(figure_path, name if name.endswith((".pdf", ".png", ".svg")) else name + ".pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


__all__ = ["plot_windowed_results"]

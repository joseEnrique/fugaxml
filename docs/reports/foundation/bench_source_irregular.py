"""Forecasting a series that is irregular at its source
(docs/reports/2026-12-10-foundation-forecasting.md, "Irregular at the source"):

    python docs/reports/foundation/bench_source_irregular.py DEVICE DATA_DIR OUT.json

Data: the Intel Berkeley Research Lab sensor data
(http://db.csail.mit.edu/labdata/labdata.html; data.txt.gz, 34 MB, saved as
DATA_DIR/intel.txt.gz). 54 motes reported their temperature about every 31
seconds, with many reports lost and gaps of up to a day. The first 21 days
are used (later the batteries fail and the readings drift), readings
between 0 and 45 degrees, and the four motes with most readings.

Each mote is one stream: its readings go to an `OnlineForecaster` with
their timestamps, on a grid of 2, 5 or 15 minutes. Every 2 hours from the
third day it forecasts the next 2 hours. A forecast is scored against the
means of the readings of the four half hours that follow (a half hour
without readings is not scored): mean absolute error of the median, in
degrees, which is comparable between grids. "Last reading" is the same
score for repeating the last reading before the origin. On the 5-minute
grid the forecaster is also adapted online with LoRA.
"""
import gzip
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

from fugaxml.foundation import FoundationModel, LoRA, OnlineForecaster, rolling_origin_evaluation

DEVICE, DATA, OUT = sys.argv[1:4]
MODELS = os.environ.get("MODELS", "amazon/chronos-bolt-tiny;autogluon/chronos-2-small;amazon/chronos-3-tiny").split(";")
DAYS, FIRST_DAY, EVERY, BLOCK, CONTEXT = 21, 3, 120, 30, 512  # minutes for EVERY (also the horizon) and BLOCK


def motes():
    """mote -> (minutes since the first reading of all, degrees), in time order, for the four motes with most readings."""
    rows = defaultdict(list)
    with gzip.open(os.path.join(DATA, "intel.txt.gz"), "rt") as f:
        for line in f:
            p = line.split()
            if len(p) != 8:
                continue
            try:
                rows[int(p[3])].append((np.datetime64(f"{p[0]}T{p[1]}").astype("datetime64[ms]").astype(np.int64) / 60000.0, float(p[4])))
            except ValueError:
                continue
    start = min(t for readings in rows.values() for t, _ in readings)
    out = {}
    for mote, readings in rows.items():
        a = np.array(sorted(readings))
        a = a[(a[:, 0] < start + DAYS * 1440) & (a[:, 1] > 0) & (a[:, 1] < 45)]
        out[mote] = (a[:, 0] - start, a[:, 1])
    return {mote: out[mote] for mote in sorted(out, key=lambda m: -len(out[m][0]))[:4]}


class Recording(OnlineForecaster):
    made = None

    def forecast(self, *args, **kwargs):
        quantiles = super().forecast(*args, **kwargs)
        self.made.append(np.array(quantiles))
        return quantiles


def blocks(times, values, origin):
    """Mean of the readings of each half hour after `origin` (minutes); NaN where there is none."""
    out = np.full(EVERY // BLOCK, np.nan)
    for b in range(len(out)):
        inside = (times >= origin + b * BLOCK) & (times < origin + (b + 1) * BLOCK)
        if inside.any():
            out[b] = values[inside].mean()
    return out


def run(model_id, times, values, grid, rate, seed=1):
    horizon = EVERY // grid
    if "Timestral" in model_id:
        from fugaxml.foundation import load_timestral

        model = load_timestral(model_id, device=DEVICE)
    else:
        model = FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)
    forecaster = Recording(model, horizon, CONTEXT, adapter=None if rate is None else LoRA(rank=4, alpha=8), learning_rate=rate or 0.0,
                           seed=seed, batch_size=8, frequency=float(grid))
    forecaster.made = []
    first, started = FIRST_DAY * 1440 // grid, time.perf_counter()
    scores = rolling_origin_evaluation(forecaster, values, first, horizon, timestamps=times)
    steps = int(np.floor((times[-1] - times[0]) / grid)) + 1
    cells = np.floor((times - times[0]) / grid).astype(int)
    # an origin after a silence longer than the context has nothing to forecast from, and is skipped by the evaluation
    origins = [o for o in range(first, steps - horizon + 1, horizon) if ((cells >= o - CONTEXT) & (cells < o)).any()]
    assert len(origins) == len(forecaster.made), (len(origins), len(forecaster.made))
    errors, naive = [], []
    for origin, quantiles in zip(origins, forecaster.made):
        minute = times[0] + origin * grid
        truth = blocks(times, values, minute)
        before = values[times < minute]
        if np.isnan(truth).all() or not len(before):
            continue
        median = quantiles[len(quantiles) // 2].reshape(-1, BLOCK // grid).mean(axis=1)
        errors.append(np.nanmean(np.abs(median - truth)))
        naive.append(np.nanmean(np.abs(before[-1] - truth)))
    return {"mae": float(np.mean(errors)), "mae_last_reading": float(np.mean(naive)), "origins": len(errors), "skipped_origins": scores["skipped_origins"], "readings": len(times),
            "empty_steps": float(1 - len(np.unique(cells)) / steps), "updates": forecaster.telemetry["updates"] if rate else 0,
            "seconds": time.perf_counter() - started}


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__}
    data = motes()
    for mote, (times, values) in data.items():
        gaps = np.diff(times) * 60
        results[f"mote {mote}"] = {"readings": len(times), "median_gap_seconds": float(np.median(gaps)), "p99_gap_seconds": float(np.percentile(gaps, 99)),
                                   "longest_gap_hours": float(gaps.max() / 3600), "gaps_over_10_minutes": int((gaps > 600).sum())}
        print(f"mote {mote}", results[f"mote {mote}"], flush=True)
    todo = [(grid, None) for grid in (5, 2, 15)] + [(5, 1e-4), (5, 1e-5)]
    for grid, rate in todo:
        for model_id in MODELS:
            for mote, (times, values) in data.items():
                if rate is not None and "Timestral" in model_id:  # frozen only
                    continue
                key = f"{model_id} | grid of {grid} minutes | {'frozen' if rate is None else f'LoRA {rate:g}'} | mote {mote}"
                if key not in results:
                    results[key] = run(model_id, times, values, grid, rate)
                    print(key, {k: round(v, 3) for k, v in results[key].items()}, flush=True)
                    json.dump(results, open(OUT, "w"), indent=1)

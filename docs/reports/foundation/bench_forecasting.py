"""Online forecasting measurements (docs/reports/2026-12-10-foundation-forecasting.md).

    python docs/reports/foundation/bench_forecasting.py DEVICE OUT.json [part ...]

Parts: "adapt" (a frozen forecaster against the same one adapted online with
LoRA, rolling origin), "covariates" (one variable, with past covariates, with
known-future ones, several variables jointly) and "missing" (masking against
forward filling). Data: ETTh1 (hourly oil temperature of a transformer and six
load variables; downloaded once to .scratch/ETTh1.csv) and a synthetic series
whose period changes half way.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import torch

from fugaxml.foundation import FoundationModel, LoRA, OnlineForecaster, rolling_origin_evaluation

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE, OUT = sys.argv[1], sys.argv[2]
PARTS = sys.argv[3:] or ["adapt", "covariates", "missing"]
MODELS = os.environ.get("MODELS", "amazon/chronos-bolt-tiny;autogluon/chronos-2-small;amazon/chronos-3-tiny").split(";")
HORIZON, CONTEXT, START, N = 24, 512, 1024, 6000
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"


def etth1():
    path = os.path.join(HERE, ".scratch", "ETTh1.csv")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    data = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=range(1, 8))[:N]
    return dict(zip(("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"), data.T))


def synthetic(seed=0):
    """A wave whose period goes from 24 to 37 steps, and whose level rises, at the middle."""
    t, rng = np.arange(N), np.random.default_rng(seed)
    first = 10 + 3 * np.sin(2 * np.pi * t / 24) + np.sin(2 * np.pi * t / 168)
    second = 14 + 2 * np.sign(np.sin(2 * np.pi * t / 37)) + 0.002 * (t - N // 2)
    return np.where(t < N // 2, first, second) + rng.normal(0, 0.3, N)


def load(model_id):
    if "timesfm" in model_id:
        from fugaxml.foundation import load_timesfm

        return load_timesfm(model_id, device=DEVICE)
    return FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)


def lora(model_id):
    return LoRA(rank=4, alpha=8, target_modules=("q_proj", "v_proj")) if "timesfm" in model_id else LoRA(rank=4, alpha=8)


def halves(result):
    """MAE before and after the middle of the series, where the synthetic one changes."""
    origins, mae = np.array(result["origins"]), np.array(result["mae"])
    return float(mae[origins < N // 2].mean()), float(mae[origins >= N // 2].mean())


def adapt(results):
    data = {"ETTh1 OT": etth1()["OT"], "synthetic": synthetic()}
    variants = {"frozen": None, "LoRA 1e-4": 1e-4, "LoRA 1e-5": 1e-5}
    for model_id in MODELS:
        for name, values in data.items():
            for variant, rate in variants.items():
                for seed in ((1,) if rate is None else (1, 2, 3)):
                    key = f"adapt | {model_id} | {name} | {variant} | {seed}"
                    if key in results:
                        continue
                    forecaster = OnlineForecaster(load(model_id), HORIZON, CONTEXT, adapter=None if rate is None else lora(model_id),
                                                  learning_rate=rate or 0.0, seed=seed,
                                                  batch_size=2 if "timesfm" in model_id else 8)  # TimesFM with 8 does not fit in 8 GB
                    start = time.perf_counter()
                    r = rolling_origin_evaluation(forecaster, values, START)
                    first, second = halves(r)
                    results[key] = {"mase": r["mase"], "wql": r["wql"], "mae_first_half": first, "mae_second_half": second,
                                    "seconds": time.perf_counter() - start, "updates": forecaster.telemetry["updates"], "origins": len(r["origins"])}
                    print(key, results[key], flush=True)
                    json.dump(results, open(OUT, "w"), indent=1)


def driven(seed=0):
    """A series that follows a signal known ahead (a plan): 10 + gain x plan + noise. The
    plan holds a random level for 12 steps; the gain goes from 2 to -2 at the middle."""
    rng = np.random.default_rng(seed)
    plan = np.repeat(rng.uniform(-1, 1, N // 12 + 1), 12)[:N]
    gain = np.where(np.arange(N) < N // 2, 2.0, -2.0)
    return 10 + gain * plan + rng.normal(0, 0.1, N), plan


def joint(results):
    """Adapting the forecaster when it also reads covariates or forecasts several variables."""
    columns = etth1()
    loads = {name: values for name, values in columns.items() if name != "OT"}
    hour = (np.arange(N) % 24).astype(float)
    series, plan = driven()
    tasks = {
        "ETTh1 OT, alone": (columns["OT"], {}, (), ()),
        "ETTh1 OT, six loads (past) and the hour (known ahead)": (columns["OT"], {**loads, "hour": hour}, tuple(loads), ("hour",)),
        "ETTh1, seven variables jointly": (np.stack([columns["OT"]] + list(loads.values())), {}, (), ()),
        "driven series, alone": (series, {}, (), ()),
        "driven series, its plan known ahead": (series, {"plan": plan}, (), ("plan",)),
    }
    for model_id in MODELS:
        if "bolt" in model_id:
            continue
        for task, (values, covariates, past, known) in tasks.items():
            for variant, rate in {"frozen": None, "LoRA 1e-5": 1e-5, "LoRA 1e-4": 1e-4}.items():
                for seed in ((1,) if rate is None else (1, 2, 3)):
                    key = f"joint | {model_id} | {task} | {variant} | {seed}"
                    if key in results:
                        continue
                    forecaster = OnlineForecaster(load(model_id), HORIZON, CONTEXT, adapter=None if rate is None else lora(model_id),
                                                  learning_rate=rate or 0.0, seed=seed, variates=np.ndim(values) and len(np.atleast_2d(values)),
                                                  past_covariates=past, future_covariates=known)
                    start = time.perf_counter()
                    r = rolling_origin_evaluation(forecaster, values, START, covariates=covariates or None)
                    first, second = halves(r)
                    results[key] = {"mase": r["mase"], "wql": r["wql"], "mae_first_half": first, "mae_second_half": second,
                                    "seconds": time.perf_counter() - start, "updates": forecaster.telemetry["updates"], "origins": len(r["origins"])}
                    print(key, results[key], flush=True)
                    json.dump(results, open(OUT, "w"), indent=1)


def score(forecast, actual, past, levels):
    diff = actual[None, :] - forecast
    pinball = np.maximum(levels[:, None] * diff, (levels[:, None] - 1) * diff).mean(axis=0).sum()
    return np.abs(forecast[1] - actual).mean() / np.abs(np.diff(past)).mean(), pinball, np.abs(actual).sum()


def over_origins(forecast_at):
    """MASE and WQL of `forecast_at(origin)` (levels 0.1, 0.5, 0.9) on ETTh1's OT."""
    ot, levels, rows = etth1()["OT"], np.array([0.1, 0.5, 0.9]), []
    for origin in range(START, N - HORIZON + 1, HORIZON):
        rows.append(score(forecast_at(origin), ot[origin:origin + HORIZON], ot[:origin], levels))
    mase, pinball, total = np.array(rows).T
    return {"mase": float(mase.mean()), "wql": float(2 * pinball.sum() / total.sum()), "origins": len(rows)}


def covariates(results):
    columns = etth1()
    ot, hour = columns["OT"], np.arange(N + HORIZON) % 24
    loads = {name: values for name, values in columns.items() if name != "OT"}
    for model_id in MODELS:
        model = load(model_id)
        if model.info["architecture"] not in ("chronos-2", "chronos-3"):
            continue
        past = lambda o: slice(o - CONTEXT, o)  # noqa: E731
        variants = {
            "the variable alone": lambda o: model.forecast_quantiles(ot[past(o)], HORIZON),
            "with six past covariates": lambda o: model.forecast_quantiles(ot[past(o)], HORIZON, past_covariates={k: v[past(o)] for k, v in loads.items()}),
            "with the hour, known ahead": lambda o: model.forecast_quantiles(
                ot[past(o)], HORIZON, past_covariates={"hour": hour[past(o)]}, future_covariates={"hour": hour[o:o + HORIZON]}),
            "with both": lambda o: model.forecast_quantiles(
                ot[past(o)], HORIZON, past_covariates={"hour": hour[past(o)], **{k: v[past(o)] for k, v in loads.items()}},
                future_covariates={"hour": hour[o:o + HORIZON]}),
            "seven variables jointly": lambda o: model.forecast_quantiles(np.stack([ot[past(o)]] + [v[past(o)] for v in loads.values()]), HORIZON)[0],
        }
        for name, forecast_at in variants.items():
            key = f"covariates | {model_id} | {name}"
            if key not in results:
                start = time.perf_counter()
                results[key] = {**over_origins(forecast_at), "seconds": time.perf_counter() - start}
                print(key, results[key], flush=True)
                json.dump(results, open(OUT, "w"), indent=1)


def missing(results):
    ot = etth1()["OT"]
    rng = np.random.default_rng(0)
    holes = {"10 % of the values, at random": rng.random(N) < 0.1, "runs of 48 values, 10 % in total": np.zeros(N, dtype=bool)}
    for start in rng.choice(N - 48, size=N // 480, replace=False):
        holes["runs of 48 values, 10 % in total"][start:start + 48] = True
    for model_id in MODELS + ["amazon/chronos-t5-tiny"]:
        model = load(model_id)
        for name, hole in holes.items():
            gaps = np.where(hole, np.nan, ot)
            for how in ("complete data", "mask", "ffill"):
                key = f"missing | {model_id} | {name} | {how}"
                if key in results:
                    continue
                source = ot if how == "complete data" else gaps
                option = "error" if how == "complete data" else how

                def forecast_at(o):
                    context = source[o - CONTEXT:o]
                    return model.forecast_quantiles(context, HORIZON, missing=option if np.isnan(context).any() else "error")

                results[key] = over_origins(forecast_at)  # always scored against the complete data
                print(key, results[key], flush=True)
                json.dump(results, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__}
    for part in PARTS:
        {"adapt": adapt, "covariates": covariates, "missing": missing, "joint": joint}[part](results)

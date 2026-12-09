"""GPU validation of fugaxml.foundation (docs/reports/2026-12-09-foundation-gpu.md).

    python docs/reports/foundation/validate_gpu.py [device] [--quick]

`device` defaults to "cuda". Every check runs on that device and is compared
with the CPU of the same machine. `--quick` skips the accuracy benchmark (J).
Prints OK or FAIL per check and writes results_gpu.json (results_gpu_quick.json
with --quick). Needs the PyTorch backend and a CUDA build of torch.
"""
import json
import os
import pickle
import sys
import tempfile
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_adapt  # noqa: E402  (sets 4 CPU threads, as in the CPU report)
from bench import make_stream  # noqa: E402

from fugaxml.classifier import NaiveBayes  # noqa: E402
from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import (  # noqa: E402
    DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner, OnlineTransferLearner,
)
from fugaxml.stream import NumpyStream  # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
DEVICE = ARGS[0] if ARGS else "cuda"
QUICK = "--quick" in sys.argv
MODEL = "amazon/chronos-t5-tiny"
RESULTS, FAILED = {}, []


def load(device=DEVICE):
    return FoundationModel.from_pretrained(MODEL, backend="torch", device=device)


def check(name):
    def run(fn):
        start = time.perf_counter()
        try:
            RESULTS[name] = {"ok": True, **(fn() or {})}
        except Exception as error:  # a failure is a result: record it and go on
            RESULTS[name] = {"ok": False, "error": repr(error), "traceback": traceback.format_exc()}
            FAILED.append(name)
        RESULTS[name]["seconds"] = round(time.perf_counter() - start, 1)
        shown = {k: v for k, v in RESULTS[name].items() if k not in ("ok", "traceback")}
        print(f"{'OK  ' if RESULTS[name]['ok'] else 'FAIL'} {name}: {json.dumps(shown, default=str)}", flush=True)
    return run


def on_device(tensor):
    return tensor.device.type == torch.device(DEVICE).type


def lora_learner(schema, device=DEVICE, **kwargs):
    return OnlineAdapterLearner(schema, load(device), adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3, **kwargs)


@check("A load")
def _():
    m = load()
    assert m.info["device"] == DEVICE and m.info["backend"] == "torch"
    assert all(on_device(p) for p in m.native._pipe.model.parameters()), "a parameter is not on the device"
    try:
        FoundationModel.from_pretrained(MODEL, backend="candle", device=DEVICE)
        raise AssertionError("candle accepted a GPU device")
    except ValueError:
        pass
    return {"n_parameters": m.info["n_parameters"], "gpu": torch.cuda.get_device_name(torch.device(DEVICE))}


@check("B embedding parity with CPU")
def _():
    rng = np.random.default_rng(0)
    gpu, cpu, out = load(), load("cpu"), {}
    for length in (8, 64, 512, 600):
        X = rng.normal(10, 3, (200 if length == 64 else 20, length))
        a, b = gpu.embed(X), cpu.embed(X)
        assert a.shape == (len(X), 256) and np.isfinite(a).all()
        out[f"max_abs_diff_len{length}"] = float(np.abs(a - b).max())
        out[f"mean_abs_diff_len{length}"] = float(np.abs(a - b).mean())
        out[f"mean_abs_value_len{length}"] = float(np.abs(b).mean())
        one = np.stack([gpu.embed(row) for row in X[:5]])
        out[f"row_vs_batch_len{length}"] = float(np.abs(one - a[:5]).max())
    worst = max(v for k, v in out.items() if k.startswith(("max_abs", "row_vs")))
    assert worst < 1e-3, f"largest difference {worst}"
    return out


@check("C forecast")
def _():
    gpu, cpu = load(), load("cpu")
    context = 100 + 10 * np.sin(np.arange(128) / 5)
    a, again = gpu.forecast(context, 8, 20, seed=1), gpu.forecast(context, 8, 20, seed=1)
    assert a.shape == (20, 8) and np.isfinite(a).all()
    assert np.array_equal(a, again), "same seed gave another forecast on the device"
    b = cpu.forecast(context, 8, 20, seed=1)
    ramp = np.median(gpu.forecast(np.arange(100.0), 8, 20, seed=1), axis=0)
    assert ramp[-1] > ramp[0] and ramp[0] > 95, f"ramp forecast {ramp}"
    return {
        "median_gpu": np.median(a, axis=0).round(2).tolist(), "median_cpu": np.median(b, axis=0).round(2).tolist(),
        "same_samples_as_cpu": bool(np.array_equal(a, b)), "max_median_diff": float(np.abs(np.median(a, 0) - np.median(b, 0)).max()),
        "ramp_median": ramp.round(1).tolist(),
    }


@check("D invalid input")
def _():
    gpu, messages = load(), []
    for bad in (np.array([1.0, np.nan, 3.0]), np.array([1.0, np.inf, 3.0]), np.array([])):
        for call in (gpu.embed, lambda x: gpu.forecast(x, 4)):
            try:
                call(bad)
                raise AssertionError(f"accepted {bad}")
            except ValueError as error:
                messages.append(str(error))
    return {"message": sorted(set(messages))}


@check("E OnlineTransferLearner")
def _():
    X, y, _ = make_stream("abrupt", seed=1)
    X, y = X[:1000], y[:1000]
    schema, accuracy = NumpyStream(X, y).get_schema(), {}
    for device in ("cpu", DEVICE):
        learner, hits = OnlineTransferLearner(schema, load(device), NaiveBayes), 0
        for instance in NumpyStream(X, y):
            hits += learner.predict(instance) == instance.y_index
            learner.train(instance)
        accuracy[device] = 100 * hits / len(y)
    assert abs(accuracy["cpu"] - accuracy[DEVICE]) < 1.0, accuracy
    with tempfile.TemporaryDirectory() as folder:
        learner.save(os.path.join(folder, "learner.pkl"))
        restored = OnlineTransferLearner.load(os.path.join(folder, "learner.pkl"))
    assert restored.encoder.info["device"] == DEVICE
    probe = list(NumpyStream(X[:50], y[:50]))
    assert [learner.predict(i) for i in probe] == [restored.predict(i) for i in probe]
    assert np.allclose(learner.predict_proba(probe[0]), restored.predict_proba(probe[0]))
    return {"accuracy": accuracy}


@check("F OnlineAdapterLearner (LoRA + reservoir replay)")
def _():
    X, y, _ = make_stream("abrupt", seed=1)
    schema = NumpyStream(X, y).get_schema()
    learner = lora_learner(schema)
    t5 = learner.model.native._pipe.model.model
    base = {k: v.detach().clone() for k, v in t5.state_dict().items() if "lora_" not in k}
    trainable = [n for n, p in list(t5.named_parameters()) + list(learner._head.named_parameters()) if p.requires_grad]
    assert all("lora_" in n or n in ("weight", "bias") for n in trainable), trainable
    assert all(on_device(p) for p in learner._trainable), "a trainable tensor is not on the device"
    assert learner.telemetry["trainable_parameters"] == 33539, learner.telemetry["trainable_parameters"]

    torch.cuda.reset_peak_memory_stats(torch.device(DEVICE))
    losses, memory, hits = [], [], 0
    instances = list(NumpyStream(X, y)) + list(NumpyStream(*make_stream("gradual", seed=2)[:2]))
    for i, instance in enumerate(instances[:5000]):
        hits += learner.predict(instance) == instance.y_index
        learner.train(instance)
        if (i + 1) % 32 == 0:
            losses.append(learner.telemetry["last_loss"])
        if (i + 1) % 1000 == 0:
            memory.append(torch.cuda.max_memory_allocated(torch.device(DEVICE)) / 2**20)
    assert np.isfinite(losses).all() and np.mean(losses[20:40]) < losses[0], (losses[0], np.mean(losses[20:40]))
    assert memory[-1] <= memory[1] * 1.01, f"GPU memory keeps growing: {memory}"
    now = t5.state_dict()
    assert all(torch.equal(v, now[k]) for k, v in base.items()), "a pretrained weight changed"

    for instance in instances[5000:5010]:  # 10 pending instances, fewer than update_every
        learner.train(instance)
    updates = learner.telemetry["updates"]
    learner.flush()
    assert learner.telemetry["updates"] == updates + 1 and not learner._pending

    probe, drift = instances[:40], {}
    reference = np.stack([learner.predict_proba(i) for i in probe])
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "adapter.pt")
        learner.save_adapter(path)
        for device in (DEVICE, "cpu"):  # same device, then GPU checkpoint into a CPU learner
            other = lora_learner(schema, device)
            other.load_adapter(path)
            drift[f"{DEVICE}_to_{device}"] = float(np.abs(np.stack([other.predict_proba(i) for i in probe]) - reference).max())
        other.save_adapter(path)  # and back: CPU checkpoint into a GPU learner
        back = lora_learner(schema)
        back.load_adapter(path)
        drift[f"cpu_to_{DEVICE}"] = float(np.abs(np.stack([back.predict_proba(i) for i in probe]) - reference).max())
    assert max(drift.values()) < 1e-3, drift
    t = learner.telemetry
    return {
        "accuracy_5000": 100 * hits / 5000, "first_loss": losses[0], "mean_loss_updates_21_40": float(np.mean(losses[20:40])),
        "peak_gpu_mib_per_1000": [round(m, 1) for m in memory], "updates": t["updates"],
        "update_ms_per_instance": 1e3 * t["update_seconds"] / 5010, "checkpoint_max_probability_diff": drift,
    }


@check("G DriftAwareFoundationLearner policies")
def _():
    X, y, _ = make_stream("abrupt", seed=1)
    schema, out = NumpyStream(X, y).get_schema(), {}
    for policy in DriftAwareFoundationLearner.POLICIES:
        learner = DriftAwareFoundationLearner(schema, load(), ADWIN(), policy, adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3)
        hits, _ = bench_adapt.prequential(learner, X, y)
        t = learner.telemetry
        assert t["drifts"] >= 1 and len(learner.events) == t["drifts"], f"{policy}: no drift recorded"
        out[policy] = {"accuracy": 100 * hits.mean(), "drifts": t["drifts"], "updates": t["updates"], "skipped": t["skipped_updates"],
                       "first_drift_at": learner.events[0]["instance"]}
    return out


@check("H pickle")
def _():
    m = load()
    again = pickle.loads(pickle.dumps(m))
    x = np.random.default_rng(3).normal(10, 3, 64)
    assert again.info["device"] == DEVICE and np.array_equal(m.embed(x), again.embed(x))
    assert all(on_device(p) for p in again.native._pipe.model.parameters())


@check("I latency")
def _():
    rng, out = np.random.default_rng(4), {}
    for device in ("cpu", DEVICE):
        m = load(device)
        for batch in (1, 64, 512):
            X, times = rng.normal(10, 3, (batch, 64)), []
            for i in range(25 if batch < 512 else 8):
                if device != "cpu":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                m.embed(X)  # returns a NumPy array, so the GPU work is finished on return
                times.append(time.perf_counter() - start)
            out[f"{device}_batch{batch}_ms_per_window"] = 1e3 * float(np.median(times[5:])) / batch
    out["cpu_threads"] = torch.get_num_threads()
    return out


if not QUICK:
    @check("J accuracy on the four drifting streams")
    def _():
        keep = ("3.", "4.", "5.", "6a.")
        out = {}
        for device in (DEVICE, "cpu"):
            bench_adapt.model = lambda device=device: load(device)
            for drift in ("abrupt", "gradual", "recurring", "incremental"):
                X, y, changes = make_stream(drift, seed=1)
                schema = NumpyStream(X, y).get_schema()
                for name, build in bench_adapt.strategies(schema).items():
                    if name.startswith(keep):
                        learner = build()
                        hits, seconds = bench_adapt.prequential(learner, X, y)
                        row = bench_adapt.row(learner, hits, seconds, changes)
                        out.setdefault(name, {}).setdefault(device, {})[drift] = {
                            k: row[k] for k in ("accuracy", "after_drift", "updates", "drifts", "predict_ms", "update_ms_per_instance")}
                        print(f"     {device:5s} {drift:11s} {name:36s} acc {row['accuracy']:5.1f}  predict {row['predict_ms']:.2f} ms"
                              f"  update {row['update_ms_per_instance']:.2f} ms/inst", flush=True)
        return out


RESULTS["environment"] = {
    "device": DEVICE, "gpu": torch.cuda.get_device_name(torch.device(DEVICE)), "torch": torch.__version__, "cuda": torch.version.cuda,
    "fugaxml": __import__("importlib.metadata").metadata.version("fugaxml"),
    "chronos": __import__("importlib.metadata").metadata.version("chronos-forecasting"),
}
name = "results_gpu_quick.json" if QUICK else "results_gpu.json"
json.dump(RESULTS, open(os.path.join(HERE, name), "w"), indent=1, default=str)
print(f"\n{len(RESULTS) - 1 - len(FAILED)} passed, {len(FAILED)} failed: {FAILED}")
sys.exit(1 if FAILED else 0)

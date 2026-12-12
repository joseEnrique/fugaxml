"""Sensors that report at different rates at their source
(docs/reports/2026-12-11-foundation-variates.md, "Different rates at the source"):

    python docs/reports/foundation/bench_source_rates.py DEVICE PAMAP2_DIR OUT.json [model ...]

Data: PAMAP2 (https://archive.ics.uci.edu/dataset/231; PAMAP2_DIR holds the
unpacked `Protocol` folder). Nine people did twelve activities wearing three
inertial units at 100 values per second and a heart-rate monitor at about 9.
A window is 2.56 seconds of one activity (256 values of each of six
variables: the three axes of the accelerometers of the hand and of the
chest; lost values, 0.4 %, hold the value before), without overlap, and the
class is the activity. Windows are shuffled (seeds 1 and 2) and the first
5,000 used, test-then-train; LoRA rank 8 as in bench_variates_more.py.

- "motion only": the six accelerometer variables.
- "heart rate at its own rate": plus the 20 heart-rate readings before the
  end of the window, as a seventh variable of length 20 (`variates=[256] * 6 + [20]`).
- "heart rate held up to 100 per second": plus the last heart-rate reading
  at each of the 256 moments, the usual preparation (`variates=7`).
Each variable on its own, and jointly for Chronos-2 and Chronos-3.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_variates_more as more  # noqa: E402  (DEVICE, OUT and MODELS from the same arguments, through bench_variates)

base = more.base
WINDOW, BEATS, N = 256, 20, 5000


def pamap2(folder):
    """(motion (windows, 6, 256), heart at its rate (windows, 20), heart held (windows, 256), class)."""
    cache = os.path.join(folder, "windows.npz")
    if os.path.exists(cache):
        return tuple(np.load(cache).values())
    motion, beats, held, labels = [], [], [], []
    for subject in range(101, 110):
        a = np.loadtxt(os.path.join(folder, "Protocol", f"subject{subject}.dat"), usecols=(1, 2, 4, 5, 6, 21, 22, 23))
        activity, heart, acc = a[:, 0].astype(int), a[:, 1], a[:, 2:]
        for column in acc.T:  # a lost value holds the one before
            seen = np.maximum.accumulate(np.where(np.isnan(column), 0, np.arange(len(column))))
            column[:] = column[seen]
        read = np.flatnonzero(~np.isnan(heart))                                       # the rows with a heart-rate reading
        last = read[np.maximum(np.searchsorted(read, np.arange(len(heart)), side="right") - 1, 0)]  # row of the last reading at each row
        edges = np.flatnonzero(np.diff(activity)) + 1
        for start, end in zip(np.r_[0, edges], np.r_[edges, len(activity)]):
            if activity[start] == 0:                                                  # between activities
                continue
            for w in range(start, end - WINDOW + 1, WINDOW):
                before = np.searchsorted(read, w + WINDOW)                            # readings before the end of the window
                if before < BEATS or np.isnan(acc[w:w + WINDOW]).any():
                    continue
                motion.append(acc[w:w + WINDOW].T)
                beats.append(heart[read[before - BEATS:before]])
                held.append(heart[last[w:w + WINDOW]])
                labels.append(activity[start])
    out = (np.array(motion), np.array(beats), np.array(held), np.unique(labels, return_inverse=True)[1].astype(np.int64))
    np.savez(cache, *out)
    return out


if __name__ == "__main__":
    results = json.load(open(base.OUT)) if os.path.exists(base.OUT) else {"device": base.DEVICE, "torch": torch.__version__}
    motion, beats, held, y_all = pamap2(sys.argv[2])
    results["data"] = {"windows": len(y_all), "classes": int(y_all.max()) + 1, "largest_class_share": float(np.bincount(y_all).max() / len(y_all))}
    print(results["data"], flush=True)
    flat = motion.reshape(len(motion), -1)
    variants = {"motion only": (flat, [WINDOW] * 6),
                "heart rate at its own rate": (np.hstack([flat, beats]), [WINDOW] * 6 + [BEATS]),
                "heart rate held up to 100 per second": (np.hstack([flat, held]), [WINDOW] * 7)}
    for seed in (1, 2):
        order = np.random.default_rng(seed).permutation(len(y_all))[:N]
        for model_id in base.MODELS:
            for name, (X, lengths) in variants.items():
                for joint in ([False, True] if "bolt" not in model_id else [False]):
                    key = f"{name} | {model_id} | {'joint' if joint else 'each on its own'} | {seed}"
                    if key in results:
                        continue
                    results[key] = more.score(np.ascontiguousarray(X[order]), y_all[order], False,
                                              lambda schema: more.learner(schema, model_id, lengths, joint, False, seed))
                    print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
                    json.dump(results, open(base.OUT, "w"), indent=1)

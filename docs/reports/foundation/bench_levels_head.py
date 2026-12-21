"""The level of each variable given to the head of an adapted model
(docs/reports/2026-12-11-foundation-variates.md, "The level of each variable"):

    python docs/reports/foundation/bench_levels_head.py DEVICE PAMAP2_DIR OUT.json [model ...]

Data, windows, order and learner (LoRA rank 8, each variable on its own) as
in bench_source_rates.py. The learner is patched here, not in the library:
the mean and the standard deviation of each variable of the window, scaled
by their running mean and deviation over the stream, go through a small
network (one hidden layer of 32) whose outputs are added to those of the
head. Its last layer starts at zero and trains with a rate of 0.01.
"levels alone" is the control: the same network with the outputs of the
model's head multiplied by zero (run with the first model given only).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_source_rates as source  # noqa: E402  (DEVICE, OUT and MODELS from the same arguments)

from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402

base, more = source.base, source.more
PATCHES = 8


class WithLevels(OnlineAdapterLearner):
    alone, patches = False, 0  # patches > 0: mean, deviation, minimum and maximum of each of that many patches (arXiv 2510.26777)

    def __init__(self, schema, model, in_patches=False, **kwargs):
        super().__init__(schema, model, **kwargs)
        torch.manual_seed(kwargs["seed"])
        self.patches = PATCHES if in_patches else 0
        n = (4 * PATCHES if in_patches else 2) * len(self._lengths)
        self._side = torch.nn.Sequential(torch.nn.Linear(n, 32), torch.nn.ReLU(), torch.nn.Linear(32, schema.get_num_classes())).to(self._device)
        torch.nn.init.zeros_(self._side[2].weight)
        self._optimizer.add_param_group({"params": list(self._side.parameters()), "lr": 0.01})
        self._base_lrs.append(0.01)
        self._trainable += list(self._side.parameters())
        self._seen, self._sum, self._squares = 0, np.zeros(n), np.zeros(n)

    def _outputs(self, X):
        ends = np.cumsum(self._lengths)
        parts = [X[:, end - length:end] for length, end in zip(self._lengths, ends)]
        if self.patches:
            z = np.stack([f(piece, axis=1) for p in parts for piece in np.array_split(p, self.patches, axis=1) for f in (np.mean, np.std, np.min, np.max)], axis=1)
        else:
            z = np.hstack([np.stack([p.mean(axis=1) for p in parts], axis=1), np.stack([p.std(axis=1) for p in parts], axis=1)])
        if torch.is_grad_enabled():  # training: the running scale learns from these rows (replayed ones count again)
            self._seen += len(z)
            self._sum += z.sum(axis=0)
            self._squares += (z ** 2).sum(axis=0)
        mean = self._sum / max(self._seen, 1)
        deviation = np.sqrt(np.maximum(self._squares / max(self._seen, 1) - mean ** 2, 1e-12))
        return super()._outputs(X) * (0.0 if self.alone else 1.0) + self._side(torch.tensor((z - mean) / deviation, dtype=torch.float32, device=self._device))


if __name__ == "__main__":
    results = json.load(open(base.OUT)) if os.path.exists(base.OUT) else {"device": base.DEVICE, "torch": torch.__version__}
    motion, beats, held, y_all = source.pamap2(sys.argv[2])
    flat = motion.reshape(len(motion), -1)
    variants = {"motion, with its levels": (flat, 6), "motion and heart rate, with their levels": (np.hstack([flat, beats]), [source.WINDOW] * 6 + [source.BEATS])}
    for seed in (1, 2):
        order = np.random.default_rng(seed).permutation(len(y_all))[:source.N]
        for model_id in base.MODELS:
            for name, (X, variates) in variants.items():
                key = f"{name} | {model_id} | each on its own | {seed}"
                if key in results:
                    continue
                build = lambda schema: WithLevels(schema, FoundationModel.from_pretrained(model_id, backend="torch", device=base.DEVICE),  # noqa: E731
                                                  adapter=LoRA(rank=8, alpha=16), seed=seed, variates=variates)
                results[key] = more.score(np.ascontiguousarray(X[order]), y_all[order], False, build)
                print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
                json.dump(results, open(base.OUT, "w"), indent=1)
        for model_id in base.MODELS:
            for name, (X, variates) in variants.items():
                key = f"{name.replace('levels', 'statistics in 8 patches')} | {model_id} | each on its own | {seed}"
                if key in results:
                    continue
                build = lambda schema: WithLevels(schema, FoundationModel.from_pretrained(model_id, backend="torch", device=base.DEVICE),  # noqa: E731
                                                  in_patches=True, adapter=LoRA(rank=8, alpha=16), seed=seed, variates=variates)
                results[key] = more.score(np.ascontiguousarray(X[order]), y_all[order], False, build)
                print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
                json.dump(results, open(base.OUT, "w"), indent=1)
        for name, (X, variates) in variants.items():
            key = f"{name.replace('motion', 'levels of motion', 1).split(', with')[0]} alone, no model | {seed}"
            if key not in results:
                def build(schema, variates=variates):
                    learner = WithLevels(schema, FoundationModel.from_pretrained(base.MODELS[0], backend="torch", device=base.DEVICE), adapter=None, seed=seed, variates=variates)
                    learner.alone = True
                    return learner
                results[key] = more.score(np.ascontiguousarray(X[order]), y_all[order], False, build)
                print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
                json.dump(results, open(base.OUT, "w"), indent=1)

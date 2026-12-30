"""AutoClass (`capymoa.automl.AutoClass`).

Maroua Bahri, Nikolaos Georgantas. AutoClass: AutoML for data stream
classification. IEEE BigData 2023.

CapyMOA wraps MOA's implementation; this one is written from the paper and
from confStream (Carnein et al., LION 2020), on which it builds, and runs in
Rust (`fugaxml._core.AutoClass`, whose documentation lists the exact
rules). The constructor and the JSON configuration file are CapyMOA's/MOA's.
"""

from __future__ import annotations

import json
import os

from .. import _core
from ..classifier import Classifier
from ..stream import Schema
from ._utils import resolve_classifier, translate_parameters

#: MOA's values for keys missing from the configuration file (read from a
#: live MOA object loaded with a file that only lists `algorithms`).
_DEFAULTS = {
    "windowSize": 1000,
    "ensembleSize": 10,
    "newConfigurations": 4,
    "keepCurrentModel": True,
    "lambda": 0.05,
    "preventAlgorithmDeath": True,
    "keepGlobalIncumbent": True,
    "keepAlgorithmIncumbents": True,
    "keepInitialConfigurations": True,
    "useTestEnsemble": True,
    "resetProbability": 0.01,
    "numberOfCores": 1,
    "performanceMeasureMaximisation": True,
}


def _class_of(entry):
    """Classifier class of a `base_classifiers` entry (class or MOA name)."""
    if isinstance(entry, str):
        found = resolve_classifier(entry)
        if found is None:
            raise ValueError(f"unknown classifier '{entry}'")
        return found[0]
    if isinstance(entry, type) and issubclass(entry, Classifier):
        return entry
    raise ValueError("base_classifiers must be either a list of strings or a list of Classifier objects")


class AutoClass(Classifier):
    """AutoClass automl algorithm by Bahri and Georgantas.

    An evolving ensemble of configurations of the algorithms listed in
    `configuration_json` (MOA class names, MOA option letters such as `g`,
    `c` for trees and `k` for kNN, or fugaxml class and parameter names).
    Every `windowSize` instances new configurations are derived from the best
    ones; the configuration with the best accuracy over the last window
    predicts (`number_active_classifiers` > 1: the best ones vote, weighted by
    their accuracy with `weight_classifiers`).

    `base_classifiers` selects which algorithms of the file are used
    (default: kNN, HoeffdingTree, HoeffdingAdaptiveTree); algorithms of the
    file without a fugaxml implementation (e.g. `kNNwithPAWandADWIN`)
    are skipped with a warning. Unlike CapyMOA, runs are reproducible
    (`random_seed`) and `numberOfCores` trains the members in parallel
    without changing the results.
    """

    def __init__(
        self,
        schema: Schema = None,
        random_seed: int = 0,
        configuration_json: str = "../../data/settings_autoclass.json",
        base_classifiers: list | None = None,
        number_active_classifiers: int = 1,
        weight_classifiers: bool = False,
    ):
        if base_classifiers is None:
            base_classifiers = ["lazy.kNN", "trees.HoeffdingTree", "trees.HoeffdingAdaptiveTree"]
        if not os.path.exists(configuration_json):
            raise FileNotFoundError(f"The configuration json file was not found: {configuration_json}")
        self.configuration_json = configuration_json
        self.base_classifiers = base_classifiers
        self.number_active_classifiers = int(number_active_classifiers)
        self.weight_classifiers = bool(weight_classifiers)
        with open(configuration_json, "r") as f:
            config = json.load(f)
        self.settings = {**_DEFAULTS, **{k: v for k, v in config.items() if k != "algorithms"}}
        if not self.settings["performanceMeasureMaximisation"]:
            raise NotImplementedError("AutoClass maximises accuracy; performanceMeasureMaximisation=false is not supported")
        allowed = {_class_of(b) for b in base_classifiers}
        self._algorithms = []  # (class, option map, [parameter dicts])
        for algo in config.get("algorithms", []):
            name = algo.get("algorithm")
            found = resolve_classifier(name)
            if found is None:
                print(f"Warning: no fugaxml implementation of {name}; it is not used")
                continue
            if found[0] not in allowed:
                continue
            self._algorithms.append((found[0], found[1], list(algo.get("parameters", []))))
        if not self._algorithms:
            raise ValueError("no usable algorithm in the configuration file")
        super().__init__(schema, random_seed)

    @staticmethod
    def _spec(param: dict):
        ptype, value, prange = param.get("type"), param.get("value"), param.get("range")
        if prange and len(prange) == 2:
            if ptype not in ("integer", "float"):
                raise NotImplementedError(f"ranges of '{ptype}' parameters are not supported")
            lo, hi = float(prange[0]), float(prange[1])
            return (ptype, float(value), lo, hi)
        return ("fixed", 0.0, 0.0, 0.0)

    def _factory(self, algorithm: int, values: list) -> _core.Classifier:
        cls, options, params = self._algorithms[algorithm]
        chosen = []
        for p, v in zip(params, values):
            ptype = p.get("type")
            if p.get("range") and len(p["range"]) == 2:
                v = int(round(v)) if ptype == "integer" else float(v)
            else:
                v = p.get("value")
            chosen.append({"parameter": p["parameter"], "value": v})
        try:
            model = cls(schema=self.schema, random_seed=self.random_seed, **translate_parameters(options, chosen))
        except Exception as e:  # noqa: BLE001 - reported, and the configuration is skipped
            print(f"Warning: cannot build {cls.__name__} with {chosen}: {e!s}")
            raise
        return model.native

    def _build(self):
        s = self.settings
        cores = int(s["numberOfCores"])
        return _core.AutoClass(
            [[self._spec(p) for p in params] for _, _, params in self._algorithms],
            self._factory,
            window_size=int(s["windowSize"]),
            ensemble_size=int(s["ensembleSize"]),
            new_configurations=int(s["newConfigurations"]),
            keep_current_model=bool(s["keepCurrentModel"]),
            lambda_=float(s["lambda"]),
            prevent_algorithm_death=bool(s["preventAlgorithmDeath"]),
            keep_global_incumbent=bool(s["keepGlobalIncumbent"]),
            keep_algorithm_incumbents=bool(s["keepAlgorithmIncumbents"]),
            keep_initial_configurations=bool(s["keepInitialConfigurations"]),
            use_test_ensemble=bool(s["useTestEnsemble"]),
            reset_probability=float(s["resetProbability"]),
            active_classifiers=self.number_active_classifiers,
            weight_classifiers=self.weight_classifiers,
            seed=max(int(self.random_seed), 0),
            n_jobs=0 if cores <= 0 else cores,
        )

    def train(self, instance):
        """Train on one labelled instance. RuntimeError if the factory failed to build a configuration
        while doing so."""
        super().train(instance)
        err = self.native.take_factory_error()
        if err is not None:
            raise RuntimeError(f"AutoClass could not build a configuration: {err}")

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.native.set_factory(self._factory)

    def _describe(self, member: dict) -> dict:
        cls, _, params = self._algorithms[member["algorithm"]]
        values = {}
        for p, v in zip(params, member["params"]):
            if p.get("range") and len(p["range"]) == 2:
                values[p["parameter"]] = int(round(v)) if p.get("type") == "integer" else v
            else:
                values[p["parameter"]] = p.get("value")
        return {
            "algorithm": cls.__name__,
            "parameters": values,
            "window_accuracy": member["performance"],
            "is_default": member["is_default"],
        }

    @property
    def best_model(self):
        """Copy of the current incumbent (best accuracy over the last window)."""
        st = self.native.state()
        i = st["incumbent"]
        cls = self._algorithms[st["ensemble"][i]["algorithm"]][0]
        w = cls.__new__(cls)
        w.schema, w.random_seed, w.native = self.schema, self.random_seed, self.native.model(i)
        return w

    def get_model_info(self) -> dict:
        """Ensemble, test ensemble and incumbent (fugaxml addition)."""
        st = self.native.state()
        return {
            "instances_seen": st["instances_seen"],
            "windows": st["windows"],
            "incumbent": st["incumbent"],
            "ensemble": [self._describe(m) for m in st["ensemble"]],
            "candidates": [self._describe(m) for m in st["candidates"]],
        }

    def __str__(self):
        return "AutoClass"

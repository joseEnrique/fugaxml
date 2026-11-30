"""Automatic machine learning (`capymoa.automl`).

Online model selection and configuration: `SuccessiveHalvingClassifier`,
`BanditClassifier` with the `EpsilonGreedy` policy, and `AutoClass`. The
selection logic runs in Rust over all candidates (one thread per candidate
when `number_of_jobs` asks for it); the candidates are copies of the given
models, owned by the selector.
"""

from ._adaptive import AdaptiveModelSelectionClassifier
from ._autoclass import AutoClass
from ._bandit_classifier import BanditClassifier, EpsilonGreedy
from ._regression import AdaptiveModelSelectionRegressor, BanditRegressor, SuccessiveHalvingRegressor
from ._successive_halving_classifier import SuccessiveHalvingClassifier

__all__ = [
    "AdaptiveModelSelectionClassifier",
    "AdaptiveModelSelectionRegressor",
    "BanditRegressor",
    "SuccessiveHalvingRegressor",
    "AutoClass",
    "BanditClassifier",
    "EpsilonGreedy",
    "SuccessiveHalvingClassifier",
]

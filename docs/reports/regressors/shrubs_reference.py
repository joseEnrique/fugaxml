"""Reference for validating the Rust ShrubsRegressor: CapyMOA 0.15.1's own
ShrubsRegressor (BSD-3) with only three defects patched:
targets stored as float64 instead of int32; the window counted as full
after `batch_size` instances instead of `batch_size - 1`; and the squared
error derivative computed per instance (`output` has shape (B, 1) and
`target` (B,), so `output - target` broadcasts to a (B, B) matrix and the
gradient uses the mean target of the window instead of each target). The
patched `train` is CapyMOA's source with those textual replacements (asserted),
so everything else (scikit-learn DecisionTreeRegressor(random_state=1234),
gradient steps, prox, simplex) is CapyMOA's code path."""
import inspect, textwrap
import numpy as np
from capymoa.regressor import ShrubsRegressor
from capymoa.classifier import _shrubs_ensemble as se

_src = textwrap.dedent(inspect.getsource(se._ShrubEnsembles.train))
_old = "if self.current_index == self.batch_size - 1:"
assert _src.count(_old) == 1
_src = _src.replace(_old, "if self.current_index == 0:")
_old = "loss_deriv = 2 * (output - target)\n"
assert _src.count(_old) == 1
_src = _src.replace(_old, "loss_deriv = 2 * (output - target[:, np.newaxis])\n")
_ns = dict(vars(se))
exec(_src, _ns)


class FixedShrubsRegressor(ShrubsRegressor):
    def __init__(self, schema, **kw):
        super().__init__(schema, **kw)
        self.buffer_target = np.zeros(self.batch_size, dtype=float)

    train = _ns["train"]

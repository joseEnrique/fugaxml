# Stability: what will not change, and how the rest changes

From 1.0.0, FugaxML follows [semantic versioning](https://semver.org): a
release `1.y.z` does not break code written for an earlier `1.x`. This
page says what that covers, how something is retired, and what is promised
about saved models. Each promise names the test that holds it.

## The public API

**Python.** Public is every name that does not start with an underscore
in these modules: `fugaxml`, `fugaxml.core`, `fugaxml.stream`,
`fugaxml.classifier`, `fugaxml.regressor`, `fugaxml.anomaly`,
`fugaxml.cluster`, `fugaxml.multilabel`, `fugaxml.preprocessing`,
`fugaxml.evaluation`, `fugaxml.drift.detectors`,
`fugaxml.drift.data_drift`, `fugaxml.automl`, `fugaxml.alerts`,
`fugaxml.checkpoints`, `fugaxml.adapters`, `fugaxml.deep` and
`fugaxml.foundation`; where a module has `__all__`, that list.

For those names, within a major version:

- a class, function or method is not removed or renamed;
- a parameter is not removed, renamed or moved, and its default does not
  change;
- a new parameter has a default.

The API is recorded in `python/tests/data/api_surface.json` (251 names and
their methods, with every parameter and default), and
`python/tests/test_api_stable.py` fails when the code no longer offers
something recorded there. Additions do not fail it.

Not public, and free to change in any release: names that start with an
underscore (`fugaxml._core`, `learner.native` objects and their methods),
the text of error messages and warnings, the `repr` of objects, and the
scripts under `docs/reports` and `benchmarks`.

**Results.** With the same data, parameters and seed, a learner gives the
same predictions in every `1.y` release on the same platform, unless a
release fixes a defect in that learner; the changelog then says so under
"Fixed" and names the learner. Results can differ in the last digits
between platforms (the mathematical functions of each system differ).

**Rust.** The crate `fugaxml` follows Cargo's rules for semantic
versioning: every `pub` item reachable from the crate root is public.
`fugaxml-py` and `fugaxml-wasm` are not libraries to depend on; their
interfaces are the Python package and the npm package.

**JavaScript.** The exports and TypeScript definitions of the npm package
`fugaxml` follow the same rules as the Python API.

## Retiring something

1. The release that retires a name keeps it working and makes it raise a
   `DeprecationWarning` that says what to use instead and the version
   that deprecated it. The changelog lists it under "Deprecated".
2. It keeps working for every later release of that major version.
3. It can be removed in the next major version (2.0.0), and the changelog
   lists it under "Removed".

So code that runs without a `DeprecationWarning` on the last `1.y` runs on
2.0. To find them, run your tests with
`python -W error::DeprecationWarning`.

A default that must change follows the same path: a warning when the
parameter is left to its default, for the rest of the major version, and
the new default in the next.

## Saved models

| Saved with | How | Read by later versions |
|---|---|---|
| `pickle`, `learner.save(path)` | classifiers, regressors, multi-label wrappers, anomaly detectors | every later release of the same major version, from 1.0.0 on |
| `DelayedLabels.save_checkpoint` | a session: the learner, the waiting observations, the metrics | the same |
| `TorchLearner.save_checkpoint` | the module, the optimiser and the scaling | the same |

A restored model answers as the saved one would have: the same
predictions for the same instances, and it keeps learning.

The promise starts with 1.0.0. Files written by a release before it
(0.6.0 to 0.9.0) are not covered: nobody depended on them, and checking
four old releases on every change cost more than it protected.

How this is tested:

- `docs/reports/stability/compat.py` trains every classifier, regressor,
  multi-label wrapper and anomaly detector with a release installed from
  PyPI, pickles it and records 100 answers; the current code loads each
  pickle and must give the same answers to the last bit. It is run by
  hand against 1.0.0 before each later release
  (`compat.py write DIR` with the old release, `compat.py check DIR` with
  the new one); it is not part of CI.
- `python/tests/test_checkpoints.py` and `python/tests/test_deep.py` save
  and restore a session and a `TorchLearner` checkpoint with the current
  code and compare the predictions. They also restore a fixture written
  by 0.8.0, kept as a regression test and not as a promise.

What is not promised:

- **Older reads newer.** A file written by a later release may be refused
  by an earlier one; it is refused with an error that names both formats,
  never read wrongly.
- **Other Python or platform.** The tests write and read on Linux x86-64
  with the same Python version. Pickles depend on Python's own rules
  between versions.
- **Third-party models.** A pickle of an adapter (`fugaxml.adapters`) or
  of a `TorchLearner` holds an object of River, scikit-learn, PySAD, PyOD
  or PyTorch, and can be read only where that library reads it.
- Pickle runs code when it loads: read only files that you wrote.

## Memory

See [memory guarantees](memory.md).

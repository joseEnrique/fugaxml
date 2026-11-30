# REPORT: synthetic stream generators and drift streams (agent `gen`)

## What was implemented

* **Rust core** `crates/fugaxml/src/generators.rs` (new; `pub mod generators;` in `lib.rs`):
  trait `Generator` (`header()`, `n_features()`, `next_into(&mut [f64]) -> f64`,
  `take(n) -> (x, y)`, `restart()`) and the structs `Sea`, `Agrawal`, `Hyperplane`
  (classification + regression), `Led` (± drift), `Waveform` (± drift), `RandomRbf`
  (± drift), `RandomTree`, `Stagger`, `Sine`, `Mixed`, which cover CapyMOA's 14 classes.
  Each one follows its published definition (Street & Kim 2001; Agrawal et al. 1993;
  Hulten et al. 2001; Breiman et al. 1984; Bifet et al. 2009; Domingos & Hulten 2000;
  Schlimmer & Granger 1986; Gama et al. 2004). The papers leave some conventions open
  (attribute names and order, label order, which class a rule maps to, the Waveform
  class-to-wave-pair labels, which attributes LEDDrift swaps). I took those from CapyMOA
  as a black box, by sampling it and checking rules. MOA's source was not used.
  8 Rust unit tests.
* **Binding** `_core.Generator(kind, params)`: `take(n)` (releases the GIL), `header()`
  and `restart()`.
* **`fugaxml.stream.generator`** (file `python/fugaxml/_streams/generator.py`):
  the 14 CapyMOA classes with the same constructor parameters, defaults and kinds (a test
  checks them against CapyMOA). Each is a `Stream` that is never exhausted:
  `next_instance()` serves rows from 512-row native chunks; `_take(n)` is the
  `prequential_evaluation` fast path and generates `n` rows in Rust; `_take(None)`
  raises. Schemas match CapyMOA's (feature names, nominal values, labels), and this is
  tested. Options I do not support raise `NotImplementedError` (hyperplane with
  `number_of_classes != 2`).
* **`fugaxml.stream.drift`** (file `python/fugaxml/_streams/drift.py`), ported
  from CapyMOA's own BSD-3 Python (noted in the module header):
  * `DriftStream` in both forms (positions and ranges), `Drift`, `AbruptDrift`,
    `GradualDrift` (sigmoid, linear or callable ramp), `Concept`,
    `RecurrentConceptDriftStream`, `get_concept_counts`, `describe`, `length`.
  * Routing is decided ahead in NumPy, because it never depends on the data. `_take(n)`
    routes `n` rows and pulls each concept's rows in one block, so drift streams also
    use the fast evaluation path. `next_instance()` makes exactly the same choices
    (tested).
* `python/fugaxml/stream.py`: one `__path__` line, so the module gets the
  submodules `generator` and `drift` like `capymoa.stream`. No file was moved.
* Tests: `python/tests/test_generators.py`, 37 tests (signatures, schemas,
  take/next/restart, generator rules, fast/slow paths, drift semantics, statistics
  against CapyMOA with tolerances taken from measurements).

## Comparison with CapyMOA

The two libraries use different random streams, so they cannot match row by row. The
reference for "equivalent" is CapyMOA against itself: its stream for `seed` compared
with its stream for `seed+100` (the *baseline* column).

* Seeds: 1..10 per configuration. Generator, model and tree seeds are all set to the
  seed.
* Data: 20,000 rows from each library per seed.
* KS: maximum over features of the two-sample KS statistic.
* Class-mean gap: maximum over class × feature of |Δmean| / feature standard deviation.
* Accuracy: prequential accuracy (%) on 20,000 rows, mean over the 10 seeds, with the
  Welch p-value.

The schema is equal in all 25 configurations. Full table with standard deviations:
`results/generators_summary.md`. Raw data: `results/generators_raw.csv`.

| config | KS ours-capy / capy-capy | class-mean gap ours / baseline | prior class 0 ours / capy | rs NB acc ours / capy (p) | rs HT acc (p) | CapyMOA HT acc (p) | verdict |
|---|---|---|---|---|---|---|---|
| SEA f1 | 0.012 / 0.011 | 0.022 / 0.023 | 0.355 / 0.356 | 87.82 / 87.92 (0.32) | 87.31 / 87.41 (0.40) | 87.24 / 87.32 (0.54) | equivalent |
| SEA f3 balanced | 0.010 / 0.010 | 0.024 / 0.020 | 0.500 / 0.500 | 85.35 / 85.37 (0.90) | 87.21 / 87.03 (0.25) | 87.16 / 86.95 (0.18) | equivalent |
| Agrawal f1, p=0.05 | 0.891 (0.011 without hvalue) / 0.012 | 1.31 / 0.034 | 0.672 / 0.672 | 87.93 / 87.25 (0.00) | 92.99 / 93.21 (0.71) | 93.18 / 93.20 (0.98) | equivalent except hvalue (MOA defect, not copied) |
| Agrawal f2, p=0.05 | 0.891 (0.011) / 0.012 | 1.31 / 0.031 | 0.384 / 0.384 | 64.35 / 63.94 (0.04) | 67.17 / 66.74 (0.71) | 67.10 / 66.69 (0.72) | same |
| Agrawal f5, p=0.05 | 0.891 (0.011) / 0.012 | 1.30 / 0.031 | 0.401 / 0.400 | 65.44 / 65.02 (0.02) | 64.58 / 63.52 (0.39) | 64.57 / 63.51 (0.38) | same |
| Agrawal f1, p=0 | 0.010 / 0.010 | 0.031 / 0.031 | 0.673 / 0.671 | 87.88 / 87.92 (0.76) | 99.01 / 99.15 (0.22) | 98.99 / 99.13 (0.21) | equivalent |
| Agrawal f7, p=0 | 0.010 / 0.010 | 0.027 / 0.025 | 0.490 / 0.484 | 88.45 / 88.64 (0.03) | 94.43 / 94.53 (0.69) | 94.29 / 94.38 (0.73) | equivalent (0.67 vs MOA's 2/3, see below) |
| Agrawal f10, p=0 | 0.010 / 0.010 | 0.367 / 0.330 | 0.998 / 0.998 | 99.83 / 99.82 (0.84) | 99.79 / 99.81 (0.24) | 99.79 / 99.81 (0.26) | equivalent |
| HyperPlaneClassification | 0.012 / 0.013 | 0.277 / 0.244 | 0.501 / 0.500 | 92.37 / 92.72 (0.04) | 86.90 / 86.55 (0.07) | 86.82 / 86.44 (0.06) | equivalent within ±0.4 points; MOA's weights are biased (below) |
| HyperPlane, drift t=0.001 | 0.013 / 0.013 | 0.272 / 0.259 | 0.499 / 0.500 | 90.97 / 91.62 (0.10) | 86.56 / 86.48 (0.62) | 86.51 / 86.41 (0.54) | equivalent |
| HyperPlaneRegression | features 0.012 / 0.013; target 0.311 / 0.249 | - | target mean 247.9 / 295.0 (p=0.00) | FIMTDD RMSE 23.64 / 23.43 (0.94) | FIMTDD R² 0.80 / 0.84 (0.33) | CapyMOA FIMTDD: identical to ours | difficulty equivalent; target level differs because of MOA's weight bias |
| LEDGenerator | 0.011 / 0.011 | 0.095 / 0.092 | 0.101 / 0.100 | 73.73 / 73.54 (0.28) | 72.51 / 72.31 (0.29) | 72.51 / 72.31 (0.29) | equivalent |
| LEDGeneratorDrift | 0.011 / 0.011 | 0.095 / 0.092 | 0.101 / 0.100 | 73.73 / 73.54 (0.28) | 72.51 / 72.31 (0.29) | 72.51 / 72.31 (0.29) | equivalent |
| RandomRBFGenerator | 0.213 / 0.208 | 0.535 / 0.581 | 0.505 / 0.511 | 69.42 / 71.80 (0.18) | 81.19 / 82.23 (0.24) | 81.05 / 82.10 (0.23) | equivalent |
| RBF, 5 classes, 20 attributes | 0.252 / 0.264 | 1.32 / 1.42 | 0.208 / 0.210 | 77.33 / 75.95 (0.54) | 83.42 / 82.72 (0.64) | 83.37 / 82.69 (0.64) | equivalent |
| RandomRBFGeneratorDrift, 50 drifting, 0.001 | **0.091 / 0.058** | 0.235 / 0.169 | 0.505 / 0.511 | 58.27 / 56.60 (0.16) | 67.96 / 66.87 (0.16) | 67.96 / 67.48 (0.55) | same difficulty; marginals a bit further apart than the baseline |
| RandomTreeGenerator | 0.012 / 0.013 | 0.281 / 0.305 | 0.506 / 0.486 | 66.51 / 66.32 (0.92) | 80.85 / 78.26 (0.24) | 80.71 / 78.12 (0.24) | equivalent |
| STAGGER f1 | 0.007 / 0.008 | 0.025 / 0.020 | 0.889 / 0.890 | 99.96 / 99.95 | 99.94 / 99.93 | 99.94 / 99.94 | equivalent |
| STAGGER f2 | 0.007 / 0.008 | 0.018 / 0.019 | 0.443 / 0.443 | 99.97 / 99.97 | 99.96 / 99.95 | 99.95 / 99.95 | equivalent |
| STAGGER f3 balanced | 0.006 / 0.006 | 0.022 / 0.023 | 0.500 / 0.500 | 99.98 / 99.98 | 99.98 / 99.98 | 99.98 / 99.98 | equivalent |
| Sine f1 | 0.011 / 0.012 | 0.023 / 0.025 | 0.460 / 0.460 | 93.65 / 93.40 (0.33) | 97.62 / 97.63 (0.72) | 97.49 / 97.51 (0.64) | equivalent |
| Sine f4 | 0.011 / 0.012 | 0.026 / 0.026 | 0.437 / 0.437 | 83.27 / 83.38 (0.21) | 90.95 / 91.14 (0.64) | 90.83 / 91.04 (0.61) | equivalent |
| WaveformGenerator | 0.014 / 0.013 | 0.037 / 0.040 | 0.334 / 0.332 | 80.47 / 80.40 (0.66) | 80.00 / 79.77 (0.26) | 79.94 / 79.71 (0.25) | equivalent |
| WaveformGeneratorDrift | 0.71 / 0.74 | 2.21 / 2.21 | 0.334 / 0.332 | 80.47 / 80.40 (0.66) | 80.00 / 79.77 (0.26) | 79.94 / 79.71 (0.25) | equivalent (the swaps depend on the seed in both libraries) |
| Mixed f1 | 0.009 / 0.011 | 0.020 / 0.023 | 0.531 / 0.533 | 92.02 / 91.96 (0.33) | 93.55 / 93.75 (0.24) | 93.50 / 93.69 (0.27) | equivalent |
| Mixed f2 balanced | 0.010 / 0.009 | 0.020 / 0.022 | 0.500 / 0.500 | 91.78 / 91.77 (0.86) | 93.77 / 93.68 (0.44) | 93.68 / 93.58 (0.35) | equivalent |

### Drift streams

Source: `results/drift_summary.md` (raw data in `drift_raw.csv`, curves in
`drift_curves.csv`). 5 seeds, fugaxml HT, windows of 500 rows, drift at 10,000.
CapyMOA's HT gives the same picture.

| scenario | acc before ours / capy | drop ours / capy | acc end ours / capy | new-concept share 9001-10000 and 10001-11000: ours ; capy |
|---|---|---|---|---|
| Agrawal f1→f2, abrupt | 94.2 / 94.5 | 41.0 / 39.9 | 84.2 / 82.0 | 0.000, 1.000 ; 0.001, 1.000 |
| Agrawal f1→f2, gradual w=2000 (each library's own sigmoid) | 85.5 / 90.7 | 28.2 / 35.3 | 76.8 / 79.0 | 0.285, 0.723 ; 0.149, 0.855 |
| same, our stream given CapyMOA's ramp as a callable | 90.6 / 90.7 | 29.5 / 35.3 | 82.0 / 79.0 | 0.147, 0.859 ; 0.149, 0.855 |
| same with CapyMOA's ramp, perturbation 0 | 95.7 / 95.9 | 33.9 / 33.6 | 85.3 / 83.8 | 0.147, 0.859 ; 0.149, 0.855 |
| SEA f1→f3, abrupt | 88.1 / 87.6 | 4.1 / 4.2 | 88.6 / 88.5 | 0, 1 ; 0.001, 1 |
| Sine f1→f2, gradual w=1000 | 89.8 / 94.5 | 78.5 / 70.5 | 92.3 / 92.7 | 0.169, 0.835 ; 0.078, 0.923 |
| STAGGER 1→2→3, abrupt | 100 / 100 | 59.2 / 58.6 | 71.9 / 71.0 | 0, 1 ; 0.001, 1 |

Reading the table:

* **Abrupt drifts:** equivalent.
* **Gradual drifts:** they differ only through the shape of the ramp. When our stream
  is given CapyMOA's ramp, the routing shares agree to within 0.004.
* **Remaining gap:** with CapyMOA's ramp, the perturbed-Agrawal case still differs
  (drop 29.5 vs 35.3). It disappears with perturbation 0 (33.9 vs 33.6), so it comes
  from MOA's house-value defect, not from the drift code.

## What differs and why (all deliberate: the correct algorithm is the only behaviour)

1. **`GradualDrift("sigmoid")`** uses the ramp from the literature,
   `1/(1+exp(-4(n-position)/width))` (Bifet et al. 2011 §2.7.1). CapyMOA's own docstring
   describes this ramp too.
   * CapyMOA 0.15.1 actually implements a steeper ramp that goes from 0.01 to 0.99
     inside the window and is clipped at its edges.
   * Measured effect at width 2000: in the 1000 rows before the centre, 0.285 of the
     rows come from the new concept with our ramp and 0.149 with CapyMOA's.
   * CapyMOA's shape can still be passed as a callable. No compatibility option was
     added.
2. **Abrupt position.** `position` is the number of instances before the drift, as
   documented. CapyMOA switches one instance early: 0.001 of the 1000 rows before the
   drift (exactly 1 row) come from the new concept.
3. **Agrawal.**
   * Functions 7-10 use the paper's 0.67; MOA uses 2/3. This changes the label of 0.37%
     of F7 rows (measured on 50,000 rows).
   * A perturbed house value stays within its range [50,000, 1,350,000]. MOA clips it
     to 135,000, so with p=0.05, 88.3% of MOA's hvalues are exactly 135,000.
   * Consequences: KS on hvalue is 0.89, and NB is 0.4-0.7 points higher on our
     stream. With p=0 everything matches.
   * Perturbation size: `r` is uniform in [-1, 1] (displacement up to ±p·range). I set
     this from MOA's measured behaviour, not from the paper text. Agreement of the F1
     labels with the perturbed ages: 95.16% ours vs 95.07% MOA. Salaries clipped at
     150,000: 1.19% vs 1.21%.
4. **Hyperplane weights.** MOA's weights are not independent of the seed.
   * For instance seeds 1..30, the first weight is 0.731 every time and the last is
     ≥ 0.92 (`results/hyperplane_moa_weights.csv`). This is an artefact of seeding
     `java.util.Random` with small integers.
   * Ours are independent U[0,1] draws.
   * This is why the HyperPlaneRegression target mean is 295.0 for MOA and 247.9 for
     us; the expected value is 100·Σw/2 = 250. FIMTDD error is the same (RMSE
     23.64 vs 23.43, p=0.94).
5. **HyperPlaneRegression noise.** The target is 100·Σwᵢxᵢ, which matches MOA: a linear
   fit has R²=1 and intercept 0.
   * MOA's noise multiplies a noisy row's target by the constant 1 + 1/Σw, the same for
     every noisy row (1.1552 for seed 1). That is a systematic bias, not noise.
   * Ours multiplies each noisy row by its own 1+u, with u ~ U[0, 0.4).
6. **`HyperPlane*(number_of_classes != 2)`** raises `NotImplementedError`. MOA declares
   the extra classes but generates only classes 0 and 1 (measured on 3- and 4-class
   streams).
7. **`LEDGeneratorDrift(reduce_data=True)`** raises `ValueError`, because there are no
   irrelevant attributes to swap with. The default `number_of_attributes_with_drift=7`
   always hits this.
8. **WaveformGeneratorDrift** applies `d` random transpositions drawn from the seed.
   MOA's swaps also depend on the seed but follow a rule I do not know. So this config
   is judged against CapyMOA's own variation between seeds (KS 0.71 vs 0.74).
9. **RandomRBF / RandomTree.** The model seed and the instance seed drive independent
   RNG streams (`Rng::derive`). Equal seeds, which is the default, therefore do not
   correlate the model with the instances.

## Speed (informal, `results/speed.csv`; rows/s, default parameters)

The numbers vary from run to run: SEA bulk measured 57.6 M in a first run and 20.3 M in
the second, shown here.

| generator | ours `_take` (Rust, bulk) | ours `next_instance` loop | CapyMOA `next_instance` loop | MOA `nextInstance` via JPype |
|---|---|---|---|---|
| SEA | 20.3 M | 1.70 M | 0.30 M | 0.64 M |
| Agrawal | 14.3 M | 2.06 M | 0.45 M | 0.64 M |
| HyperPlaneClassification | 27.4 M | 2.16 M | 0.49 M | 0.65 M |
| HyperPlaneRegression | 27.3 M | 2.21 M | 0.34 M | 0.55 M |
| LED / LEDDrift | 11.4 M | 2.04 M | 0.41 M | 0.56-0.61 M |
| RandomRBF / Drift | 3.2 M | 1.3 M | 0.37-0.40 M | 0.62 M |
| RandomTree | 15.8 M | 1.84 M | 0.41 M | 0.64 M |
| STAGGER | 64.3 M | 2.25 M | 0.43 M | 0.66 M |
| Sine | 36.6 M | 2.18 M | 0.51 M | 0.67 M |
| Waveform / Drift | 1.67 M | 0.98 M | 0.33 M | 0.25-0.48 M |
| Mixed | 14.3 M | 1.08 M | 0.50 M | 0.66 M |
| DriftStream(SEA, GradualDrift, SEA) | 21.4 M | 1.25 M | 0.36 M | - |

## Not done / limits

* No `Persist` impl: generators are streams, not models.
* `DriftStream(CLI=..., moa_stream=...)` and `to_moa_stream()` raise
  `NotImplementedError`, since there is no MOA backend.
* RandomRBFGeneratorDrift: same difficulty as CapyMOA, but its marginals are further
  apart than the baseline (KS 0.091 vs 0.058, class-mean gap 0.235 vs 0.169).
  * The drift speed is identical: a centroid moves 0.2 per 2000 rows at 0.0001 in both
    libraries.
  * Share of values outside [0,1]: 0.102 ours vs 0.110 CapyMOA, which may point to a
    difference in how centroids bounce off the cube faces.
  * Not investigated further.
* WaveformDrift does not reproduce MOA's (unknown) swap rule.

## For the integrator

* New files:
  * `crates/fugaxml/src/generators.rs`
  * `python/fugaxml/_streams/{generator,drift}.py`
  * `python/tests/test_generators.py`
  * `results/*`
* Shared files, small local edits:
  * `crates/fugaxml/src/lib.rs`: `pub mod generators;` after `pub mod efdt;`.
  * `crates/fugaxml-py/src/lib.rs`: the "Synthetic stream generators" block before
    `from_bytes`, and `m.add_class::<PyGenerator>()?;` after `PyAnomalyDetector`.
  * `python/fugaxml/stream.py`: a 3-line `__path__` block after the imports.
* No new dependencies (scipy is used only by the scripts in `results/` and by one test,
  and is already in the venv).
* `data.rs` (`sea`, `rbf`, `mixed`) is unchanged.
* Tests: `cargo test --release -p fugaxml`: 187 passed. `python -m pytest python/tests -q`: 273 passed.

## For docs/DECISIONS.md

### Synthetic generators and drifting streams (`fugaxml.stream.generator`, `fugaxml.stream.drift`)

- **Generators.** CapyMOA's 14 generators (SEA, Agrawal, classification and regression
  HyperPlane, LED ± drift, Waveform ± drift, RandomRBF ± drift, RandomTree, STAGGER,
  Sine, Mixed) are in Rust (`generators.rs`), implemented from their papers. The Python
  classes have CapyMOA's name, signature and default values. They are infinite streams
  and `_take(n)` generates `n` rows in Rust; that is the fast path of
  `prequential_evaluation`.
- **Conventions.** What the papers do not pin down (attribute names and order, label
  order, which class corresponds to the rule, Waveform labelling, which attributes
  LEDDrift swaps) was observed in CapyMOA as a black box. No MOA code was used.
- **Statistical validation.**
  - Method: 10 seeds, 20,000 rows per seed. As the reference for "equivalent" we use
    CapyMOA's variation against itself (seed s versus s+100).
  - Identical schema in all 25 configurations.
  - Maximum per-attribute KS equal to the reference (e.g. SEA 0.012 versus 0.011;
    Waveform 0.014 versus 0.013).
  - NaiveBayes and HoeffdingTree accuracy (ours and CapyMOA's HT) with no significant
    difference almost everywhere (e.g. SEA HT 87.31 versus 87.41; LED 72.51 versus
    72.31; RTG 80.85 versus 78.26 with p=0.24).
  - Documented exceptions:
    - Agrawal with perturbation: hvalue differs because of a MOA defect.
    - Hyperplane: differences of ±0.4 points because of MOA's biased weights.
    - RBFDrift: same difficulty, but KS 0.091 versus 0.058.
- **MOA defects that are not copied** (measured):
  - Agrawal clips the perturbed hvalue at 135,000 (88 % of values with p=0.05) and
    uses 2/3 instead of the paper's 0.67.
  - HyperPlane: the first weight is 0.731 for every seed 1..30 (`java.util.Random`
    seeding), and `number_of_classes>2` declares classes it never generates (here it
    raises `NotImplementedError`).
  - The "noise" of HyperPlaneRegression multiplies the target by the constant
    1+1/Σw. Here a random per-row factor is used.
  - The size of Agrawal's perturbation (±p·range) was fitted to MOA's measured
    behaviour: F1 agreement 95.16 % versus 95.07 %.
- **Drift.**
  - `DriftStream`, `AbruptDrift`, `GradualDrift`, `Concept` and
    `RecurrentConceptDriftStream` were ported from CapyMOA's BSD-3 Python.
  - The "sigmoid" ramp is the one from the literature, `1/(1+e^{-4(n-p)/w})`; CapyMOA
    0.15.1 implements a different, steeper one clipped to the window. Effect measured
    with w=2000: 0.285 versus 0.149 of instances from the new concept in the 1000
    before the centre. With CapyMOA's ramp passed as a function, the proportions match
    (0.147 versus 0.149).
  - `position` is the number of instances before the drift; CapyMOA switches one
    instance earlier.
  - Routing is decided in advance and vectorised (it does not depend on the data), so
    drifting streams also use the fast path.
  - Abrupt drift: equivalent drop and recovery (Agrawal f1→f2: drop 41.0 versus 39.9;
    STAGGER: 59.2 versus 58.6).
- **Speed (informal).** Between 1.7 and 64 M rows/s in batch, versus
  0.3-0.5 M rows/s for CapyMOA instance by instance.

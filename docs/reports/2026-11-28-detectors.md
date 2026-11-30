# REPORT — drift detectors (sandbox `detectors`)

All numbers were measured in this copy against CapyMOA 0.15.1 (SciPy 1.17.1 behind
its data-drift detectors). The scripts that produced them are in `.scratch/`
(`seed_compare.py`, `optwin_tables_cmp.py`, `optwin_compare.py`, `optwin_quality.py`,
`stats_grid.py`, `dd_compare.py`, `mmd_measure.py`, `studd_compare.py`);
`python/tests/test_detectors.py` repeats a subset of each comparison.

Final state: `cargo test --release -p fugaxml` all green (66 unit tests plus the
integration suites); `python -m pytest python/tests -q`: 171 passed (141 before + 30 new).

## What was implemented

| CapyMOA class | Where | How |
|---|---|---|
| `SEED` | `crates/fugaxml/src/seed.rs` (`Seed`), kind `"seed"` | From the paper; MOA observed as a black box through reflection |
| `OPTWIN` | `crates/fugaxml/src/optwin.rs` (`Optwin`, `OptwinTables`), kind `"optwin"` | Port of CapyMOA's Python; own Student-t / F quantiles and root finder |
| `KolmogorovSmirnov`, `CramerVonMises`, `AndersonDarling`, `ChiSquare`, `Wasserstein`, `EnergyDistance` | `python/fugaxml/drift/data_drift.py` + `crates/fugaxml/src/stats.rs` | Interface ported from CapyMOA; statistic and p-value in **Rust** |
| `PSI`, `KLDivergence`, `JensenShannon`, `Hellinger`, `MMD`, `BNDM` | `python/fugaxml/drift/data_drift.py` | Ported, **NumPy only** (plus `math`/`statistics` from the standard library) |
| `D3` | same file | Ported; calls scikit-learn like CapyMOA (imported lazily, not a dependency) |
| `BaseDataDriftDetector`, `DataDriftResult` | same file | Ported |
| `STUDD` | `python/fugaxml/drift/detectors.py` | Ported (Python wrapper over a student classifier and a detector) |

No SciPy anywhere. `stats.rs` contains: regularised incomplete beta and its inverse,
Student-t and F quantiles (non-integer degrees of freedom), regularised incomplete
gamma, scaled Bessel K, `ks_2samp` (exact, all three alternatives; one-sided
asymptotic), `cramervonmises_2samp` (exact and asymptotic), `anderson_2samp`
(mid-rank), `chi2_two_rows` (with Yates' correction), `wasserstein_distance`,
`energy_distance`.

## Comparison with CapyMOA

### Error-stream detectors

Streams: "segments" = the four 12,000-value streams of `test_compat.py`
(`_error_streams`); "long" = 164,205 / 166,770 / 170,276 values with abrupt changes
every 500–30,000 values; "gradual" = 32,792 / 37,011 / 40,000 values with linear
transitions and a sinusoidal error rate; "real-valued" = 11,000 Gaussian values with
changes of mean and spread; "stationary" = 160,000 values with one small change at
the end.

| Detector | Compared | Streams × configurations | Result |
|---|---|---|---|
| `SEED` | detection positions (it has no warnings) | 10 streams × 6 configurations = 60 (script); the test uses 12 streams (2 long, plus 2 real-valued and the stationary one) × 6 = 72 | **identical in all** (4–28 detections per stream in the script) |
| `OPTWIN`, `capymoa_window_bug=True` | detection positions, warning positions, test behind each (`drift_type`) | 13 streams × 5 configurations = 65 (script); test: 11 × 3 = 33 | **identical in all** (up to 199 detections and 11,627 warnings per stream) |
| `OPTWIN`, default (window sums kept right) | detections and warnings | 65 | **identical in 0**: every stream fills the window at some point, and from there CapyMOA's sums are wrong (see below) |
| `OPTWIN` tables | optimal cut, F threshold, t thresholds for every window length | 8 configurations (301–3001 window lengths each) | 7 configurations: **all cuts identical**, thresholds within 2.1e-12 relative. 1 configuration (`w_length_min=10`): 14 of 301 cuts differ (see below) |
| `STUDD`, student = same Python stub in both | agreement signal, detections, warnings | 3 data sets × 2 seeds × 3 detectors (ADWIN, DDM, HDDM-A) × 2 `min_n_instances` = 36 | **identical in all** |
| `STUDD`, student = Naive Bayes | same | 36 | **identical in all** |
| `STUDD`, student = Hoeffding Tree | same | 36 | **identical in 0**: the students differ (agreement signal equal in 99.4–99.8 % of the elements), i.e. the known difference between the two Hoeffding Trees, not STUDD |

SEED configurations: default; `delta=0.01`; `delta=0.2, block_size=64`;
`block_size=256, compress_term=50`; `epsilon_prime=0.0025, alpha=0.2,
compress_term=100`; `delta=0.001, block_size=100, epsilon_prime=0.005, alpha=0.5,
compress_term=60`. MOA rejects values outside `block_size` 32..256, `epsilon_prime`
0.0025..0.01, `alpha` 0.2..0.8, `compress_term` 50..100, so nothing outside those
ranges could be compared (fugaxml accepts them).

OPTWIN configurations: default; `rigor=0.1, drift_confidence=0.9`; `rigor=1.0`;
`rigor=0.25, drift_confidence=0.99, warning_confidence=0.95`; `w_length_min=50,
w_length_max=500, rigor=0.8`; tables also for `w_length_max=3000`, `rigor=0.05,
drift_confidence=0.95, w_length_max=1500` and `rigor=2.0, w_length_max=300,
w_length_min=10`.

Time (three "long" streams, 501,251 values, default parameters, through the
CapyMOA-style `add_element` loop): SEED 0.33 s vs 2.51 s; OPTWIN 0.29 s vs 3.96 s.
OPTWIN table construction (default): 1.95 s vs 6.6 s.

### Data-drift detectors

8 scenarios (reference of 37–1000 rows, 1–3 features; no change, shift, small shift,
scale, ties, gradual, heavy tails; a 260-row stream each) × 3–6 configurations per
detector; every `result` after every `add_element` is compared.

| Detector | Results compared | Max abs. diff. statistic | Max abs. diff. p-value | Decisions equal (overall; per feature) | `detection_index` equal | Time ours / CapyMOA |
|---|---|---|---|---|---|---|
| `KolmogorovSmirnov` | 9,968 | 0 | 8.7e-13 | 9,968/9,968; 16,198/16,198 | 48/48 runs | 2.0 s / 23.3 s |
| `CramerVonMises` | 8,595 | 0 | 3.3e-15 | 8,595/8,595; 13,810/13,810 | 41/41 | 60.8 s / 86.0 s (*) |
| `AndersonDarling` | 6,752 | 2.1e-13 | 1.8e-15 | 6,752/6,752; 10,972/10,972 | 32/32 | 0.43 s / 2.69 s |
| `ChiSquare` | 6,752 | 2.8e-14 | 1.2e-15 | 6,752/6,752; 10,972/10,972 | 32/32 | 0.66 s / 4.85 s |
| `PSI` | 8,040 | 0 | – | 8,040/8,040; 13,065/13,065 | 40/40 | 1.54 s / 1.45 s |
| `KLDivergence` | 8,040 | 1.4e-14 | – | 8,040/8,040; 13,065/13,065 | 40/40 | 1.36 s / 1.25 s |
| `JensenShannon` | 8,040 | 1.3e-15 | – | 8,040/8,040; 13,065/13,065 | 40/40 | 1.97 s / 1.97 s |
| `Hellinger` | 8,040 | 0 | – | 8,040/8,040; 13,065/13,065 | 40/40 | 2.09 s / 2.04 s |
| `Wasserstein` | 6,592 | 3.8e-15 | – | 6,592/6,592; 10,712/10,712 | 32/32 | 0.32 s / 0.72 s |
| `EnergyDistance` | 6,592 | 1.1e-15 | – | 6,592/6,592; 10,712/10,712 | 32/32 | 0.30 s / 0.70 s |
| `BNDM` | 6,592 | 1.2e-12 | – | 6,592/6,592; 10,712/10,712 | 32/32 | 8.9 s / 139 s |
| `D3` | 7,880 | 0 | – | 7,880/7,880 | 40/40 | 59.1 s / 55.7 s |
| `MMD` | 4,944 | 0 | random: mean 0.00015, max 0.228 | 4,859/4,944 | not comparable | 151 s / 152 s |

(*) almost all of it is the exact p-value with a window of 10 and a reference of 37
(an enumeration that is just as slow in SciPy).

`MMD`: the statistic is deterministic and identical. The p-value is a permutation
estimate that CapyMOA does not seed (`np.random.default_rng()`), so two runs of
CapyMOA do not agree with each other either; only its level can be compared
(100–200 permutations: mean difference 0.00015 over 4,944 results, largest 0.228,
98.3 % of the decisions equal). `seed=` (extra parameter) makes ours reproducible.

Direct comparison of the Rust statistics with SciPy on a grid (`stats_grid.py`):
KS, equal sizes, 216 pairs: p-values **bit-identical**; KS, unequal sizes, 360
pairs: relative difference ≤ 1.8e-15 (two-sided) and ≤ 3.6e-13 (one-sided, where
SciPy itself counts paths in floating point), including p-values of 1e-72; Cramér-von
Mises exact: identical on three size pairs; asymptotic, 168 pairs: ≤ 2.7e-15
absolute (4e-4 relative only where p is tiny and both are rounding noise of
`1 - cdf`); Anderson-Darling ≤ 3.3e-14 relative; chi-square ≤ 2.9e-14; Wasserstein
and energy distance ≤ 1.3e-15.

## What differs and why

1. **OPTWIN, full window (a bug in CapyMOA).** When the window holds `w_length_max`
   values, CapyMOA's circular list writes the new value over the oldest one *before*
   reading it, so the running sums subtract the value that has just arrived instead
   of the one leaving, and the element moved from the "new" to the "historical" part
   is one position off. Measured on the default configuration: after 3,000 values
   `summation_h` was 117 where the window really held 101. fugaxml keeps the
   sums right by default; `capymoa_window_bug=True` (`Optwin::capymoa_window_bug`)
   reproduces CapyMOA's arithmetic and is what gives the 65/65 identity above.
   Effect, on 20 streams (600,379 values, 140 changes of at least 0.15 in the error
   rate, 78 of them increases; OPTWIN only signals increases): changes found within
   500 values **62 with the sums right vs 29 with the bug**; detections elsewhere 51
   vs 14; median delay 55 vs 70 values. The fix finds twice as many changes and
   also raises more alarms outside the 500-value horizon.
2. **OPTWIN, optimal cuts with `w_length_min < 30`.** CapyMOA starts `fsolve` at
   `(L - 30) / L`. When that point is to the right of the maximum of the test
   function it converges to the largest root, which is what fugaxml computes
   directly (golden-section search of the maximum, then bracketing): identical cuts
   in the 7 configurations with `w_length_min >= 30`. With `w_length_min=10,
   rigor=2.0` the start is to the left and `fsolve` returns the lower root or fails
   (then CapyMOA uses the middle of the window): 14 of 301 cuts differ. With
   CapyMOA's tables injected (`Optwin::with_tables`, `Detector("optwin",
   tables=...)`) the detections are identical again (test
   `test_optwin_with_capymoa_tables_when_fsolve_takes_another_root`, 4 streams).
3. **OPTWIN, other.** `empty_w=False` raises `NotImplementedError` (CapyMOA accepts
   and ignores it). A negative radicand from rounding is clamped to 0 (CapyMOA
   would raise `ValueError`; not observed in the comparisons). The test statistic
   divides by standard deviations, not variances, as in CapyMOA (kept, not judged).
4. **SEED.** MOA's `getEstimation()` stayed at 0 in what was observed; ours returns
   the window mean. Details found by reflection that the paper does not fix: the
   variance increment uses a mean that already includes the new value; a block's
   variance is the sum of the window increments made while it was the newest block,
   and merging or dropping blocks adds or subtracts those sums; compression runs
   when a new block is opened, more than `compress_term` blocks have been opened
   since the last one and the window has at least two blocks; the merge tolerance
   for the k-th pair from the newest end is `epsilon_prime * alpha * k`.
5. **KolmogorovSmirnov.** The asymptotic two-sided p-value (SciPy's `kstwo`, used
   by `method="auto"` only when a sample exceeds 10,000 observations) is not
   implemented: `NotImplementedError`. For one-sided tests with unequal sizes SciPy
   falls back to the asymptotic formula when its path count overflows; ours stays
   exact (no such case occurred in the comparisons).
6. **KLDivergence.** With an empty bin (smallest positive float) `p / q` overflows;
   the logarithms are subtracted there, which is what SciPy's `rel_entr` returns.
7. **D3** needs scikit-learn at run time (so does CapyMOA's); it is imported lazily
   and is not added as a dependency.

## Not done

* `ABCD`: its encoder-decoder is a PyTorch model; not attempted.
* SEED outside MOA's parameter ranges, and OPTWIN with `w_length_max` above 3000,
  were not compared.
* No Rust port of the histogram/kernel detectors (a few NumPy calls; same time as
  CapyMOA's, see the table).

## For the integrator

* New files: `crates/fugaxml/src/{seed,optwin,stats}.rs`,
  `python/fugaxml/drift/data_drift.py`, `python/tests/test_detectors.py`.
* Shared files touched (small, local additions):
  * `crates/fugaxml/src/drift.rs`: `DetectorSnapshot::Seed` and `::Optwin`
    appended at the end of the enum and of `into_detector` (appended, so existing
    serialised detectors keep their variant index; `FORMAT_VERSION` unchanged). If
    another agent also appends variants, the order must be fixed once at merge;
  * `crates/fugaxml/src/lib.rs`: `pub mod optwin; pub mod seed; pub mod stats;`
    and two `pub use` lines;
  * `crates/fugaxml/src/persist.rs`: `Seed => "seed", Optwin => "optwin"` in
    `persist_detector!`;
  * `crates/fugaxml-py/src/lib.rs`: `PyDetector` (two arms in `with`, kinds
    `"seed"` and `"optwin"` in `new`, an arm in `warning_detected`, new getters
    `warning_raised` and `drift_test`, method `optwin_tables`), six `stats_*`
    functions before the "Drift detection" section and their registration after
    `auc`;
  * `python/fugaxml/drift/detectors.py`: classes `SEED`, `OPTWIN`, `STUDD`,
    the import of the data-drift classes and `__all__`.
* No new dependencies (Rust or Python). `.scratch/` holds only measurement scripts
  and outputs and can be dropped.
* `python/tests/test_detectors.py` takes about 3.5 minutes, most of it CapyMOA
  (OPTWIN table construction, MMD permutations, BNDM).

## For docs/DECISIONS.md

### Drift detectors: SEED, OPTWIN, STUDD and data-based detectors

* **`Seed`** (`seed.rs`). Written from the paper (Huang et al. 2014) and validated
  against MOA as a black box. What the paper does not pin down and had to be worked out
  by reflection: the variance increment uses a mean that already includes the new value;
  a block's variance is the sum of the window's increments while it was the most recent
  block (merging or dropping blocks adds or subtracts those amounts); compression runs
  when a new block is opened if more than `compress_term` blocks have been opened since
  the previous one and the window has at least two blocks; the tolerance for merging the
  k‑th pair counting from the most recent is `epsilon_prime · alpha · k`. Same detection
  positions as CapyMOA in 72 combinations (12 streams of up to 166,770 values, with abrupt
  and gradual changes, real values and a stationary stream of 160,000, times 6
  configurations). MOA only accepts `block_size` 32–256, `epsilon_prime` 0.0025–0.01,
  `alpha` 0.2–0.8 and `compress_term` 50–100; outside that there is nothing to compare
  against. Time on 501,251 values: 0.33 s versus 2.51 s.
* **`Optwin`** (`optwin.rs`), a port of CapyMOA's Python (BSD‑3) with our own t and F
  quantiles (`stats.rs`). The precomputed tables match: identical cuts in 7
  configurations (501–3001 window lengths) and thresholds within 2.1e‑12 relative; they
  are built in 1.95 s versus 6.6 s. Two deliberate differences:
  1. **CapyMOA defect with a full window.** Its circular list writes the new value over
     the oldest before reading it, so the sums subtract the value that has just come in
     and move the wrong element between sub-windows; from then on its statistics do not
     describe the window (measured: historical sum 117 against a real 101 after 3000
     values). Here the sums are correct by default and `capymoa_window_bug=True`
     reproduces CapyMOA's arithmetic: with that switch, detections, warnings and test
     type are identical in 65 of 65 combinations (13 streams × 5 configurations); without
     it, in 0 of 65, because every stream fills the window. Effect measured on 20 streams
     (600,379 values, 78 error increases): changes found within 500 values, 62 with the
     correct sums versus 29 with the defect; detections outside that band, 51 versus 14;
     median delay 55 versus 70.
  2. **Optimal cut.** We take the largest root of the test equation, found by bracketing.
     `fsolve` in CapyMOA starts from `(L − 30)/L` and gives that same root when
     `w_length_min ≥ 30`; with `w_length_min = 10` it lands on the smaller root or does
     not converge (14 of 301 cuts differ). `Optwin::with_tables` accepts external tables;
     with CapyMOA's, the detections match again.
  `empty_w=False` raises `NotImplementedError` (CapyMOA accepts and ignores it).
* **`STUDD`**: a Python wrapper (student + detector). Agreement signal, detections and
  warnings identical to CapyMOA in 72 of 72 runs with the same student (a test classifier
  in Python and Naive Bayes). With Hoeffding Tree as the student, 0 of 36: the two trees
  are not identical (the signal matches on 99.4–99.8 % of the elements).
* **Data-based detectors** (`fugaxml.drift.detectors`, implemented in
  `drift/data_drift.py`): same interface as CapyMOA (`fit`, `auto_fit_samples`,
  `add_element`, `compare`, `DataDriftResult`, Bonferroni correction). No SciPy: KS,
  Cramér‑von Mises, Anderson‑Darling, chi-square, Wasserstein and energy distance are
  computed in Rust (`stats.rs`); PSI, KL, Jensen‑Shannon, Hellinger, MMD and BNDM with
  NumPy only; D3 uses scikit‑learn like CapyMOA's (lazy import, not a dependency).
  Comparing every result of every step (6,592–9,968 per detector): statistic within
  1.2e‑12 and p-value within 8.7e‑13 in absolute value, and **all** decisions (global and
  per feature) and detection positions equal. Against SciPy directly, the exact KS
  p-values are bit-for-bit identical with samples of the same size and differ by at most
  3.6e‑13 relative with different sizes, including p-values of 1e‑72. Times: KS 2.0 s
  versus 23.3 s, BNDM 8.9 s versus 139 s, Anderson‑Darling 0.43 s versus 2.69 s; the
  histogram-based ones take the same time. In MMD the statistic is identical and the
  p-value is a permutation estimate that CapyMOA does not seed (over 4944 results: mean
  difference 0.00015, maximum 0.228, 98.3 % of decisions equal); `seed=` makes it
  reproducible. The two-sided asymptotic KS p-value (samples of more than 10,000
  observations) is not available: `NotImplementedError`.
* **`ABCD` is not done**: its encoder is a PyTorch model.

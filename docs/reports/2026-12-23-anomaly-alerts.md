# From anomaly scores to alerts: calibrators, thresholds, rules and pipelines

Date: 2026-12-23. Scope: `fugaxml.alerts` (core in
`crates/fugaxml/src/alerts.rs`). Guide:
[From anomaly scores to alerts](../examples/anomaly-alerts.md). Scripts and
raw results in `docs/reports/alerts/`: `experiment.py` (results in
`results.jsonl`), `pysad_reference.py` and `pysad_spot.py` (run with
PySAD; outputs in `python/tests/data/pysad_alerts_reference.npz` and
`pysad_spot.jsonl`). Tests: `python/tests/test_alerts.py` (34) and 13 unit
tests in the core.

Machine for `experiment.py`: 16 virtual cores (QEMU), 7.7 GB, no GPU;
Python 3.11.2, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1; one thread.
The PySAD runs: Core i7-6700K, Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1,
PySAD 0.10.1.

## Summary

- Five calibrators, four thresholds and three rules on runs of alerts,
  composed with `|` into a pipeline that is itself a detector; ensembles
  of calibrated detectors; metrics per incident. All state is in the Rust
  core and every stage, pipeline and ensemble continues identically after
  being saved in the middle of a stream (tested).
- Checked against an independent implementation where one exists (section
  1), the outputs are equal: conformal,
  Gaussian tail and anomaly likelihood to 1e-12, SPOT and DSPOT to 1e-8,
  and the dynamic threshold decision by decision. The Pareto fit equals
  SciPy's to 2e-3.
- A conformal calibrator does what it is for: at a threshold of 0.99,
  between 0.0 % and 1.0 % of normal instances alert for four detectors
  whose raw scores differ by three orders of magnitude, on three real
  datasets. The Gaussian tail, the anomaly likelihood and SPOT give
  between 0.0 % and 4.7 % at the same nominal level.
- SPOT alarms more often than its risk `q` on clean data: 1.7 to 33 times
  `q` over ten seeds with the defaults. The reference implementation does the same on the same
  data, to the alarm in nine seeds of ten.
- Against 120 synthetic incidents, a threshold alone found 95 % or more
  of them with 670 to 1,600 false alarms; three alerts in a row after a
  conformal threshold left 23 false alarms and found 66 %; the anomaly
  likelihood found 92 % with 36. Hysteresis kept 95 % with 292. The
  dynamic threshold found 43 % and the ensembles did not beat one
  detector.
- `DriftAdaptiveDetector` did not help any of the four detectors tried.
- A conformal calibrator with a window of 1,000 costs 0.24 microseconds
  per score; a calibrator, a threshold and two rules add 0.26
  microseconds per instance to a pipeline run over an array. SPOT is the
  expensive one, 19 microseconds per score.

## 1. Internal check against reference implementations

`pysad_reference.py` runs PySAD's calibrators over 2,000 scores (gamma
noise with three bursts), each answering for a score before learning it;
`test_calibrators_and_the_dynamic_threshold_match_pysad` compares.

| Stage | PySAD class | Largest difference |
|---|---|---|
| `ConformalScoreCalibrator(300)` | `ConformalProbabilityCalibrator` | 1e-16, after multiplying ours by `(n + 1) / n` |
| `GaussianTailCalibrator(500, 1)` and `(None, 10)` | `GaussianTailProbabilityCalibrator` | 1e-15 |
| `AnomalyLikelihood`, defaults and `(50, 20, 500, 10, 5)` | `AnomalyLikelihoodProbabilityCalibrator` | 8e-15 |
| `SPOTProbabilityCalibrator(1e-3, 500, 0.95, 0, 200)` | `SPOTProbabilityCalibrator` | 1e-15 |
| the same with `depth=10` (DSPOT) | `SPOTProbabilityCalibrator` | 5e-10 |
| `DynamicThreshold(300, 10)` and `(500, 30)` | `NonparametricDynamicThresholdPostprocessor` | none: 52 of 52 and 37 of 37 alerts on the same scores |

The conformal calibrators differ by design: PySAD divides the rank by
`n`, ours by `n + 1` (the conformal p-value; see `docs/DECISIONS.md`
12.2).

The Pareto fit behind SPOT (`fugaxml._core.gpd_fit`) against
`scipy.stats.genpareto.fit` on 400 excesses with shape 0.3, 0 and -0.2:
shape within 2e-3 and scale within 0.2 % (tested).

The thresholds and rules that have no counterpart in the same
form (`QuantileThreshold`, `AdaptiveThreshold`, `Hysteresis`,
`ConsecutiveAnomalies`, `AlertCooldown`) are checked against values
worked by hand in the unit tests. CapyMOA has no calibrators or
thresholds to compare with.

## 2. One scale for every detector

`experiment.py scales`: HTTP (KDD Cup 99, 3.8 % anomalies), Shuttle
(7.2 %) and Covertype classes 2 and 4 (0.9 %), 50,000 instances each in
random order, scaled to [0, 1] as in the earlier anomaly reports. Each
detector with its defaults scores the stream; each calibrator reads those
scores; an alert is a calibrated value of 0.99 or more. The first 2,000
instances are not counted. SPOT is set for the same level (`q=0.01`,
`level=0.95`).

Raw scores of normal instances:

| Dataset | Detector | AUC | Median | 99th percentile | Highest |
|---|---|---:|---:|---:|---:|
| HTTP | `HalfSpaceTrees` | 0.985 | 0.72 | 0.96 | 1.00 |
| HTTP | `RobustRandomCutForest` | 0.959 | 4.85 | 94.15 | 901.51 |
| HTTP | `Loda` | 0.918 | 1.05 | 2.48 | 5.12 |
| HTTP | `OnlineIsolationForest` | 0.998 | 0.25 | 0.32 | 1.00 |
| Shuttle | `HalfSpaceTrees` | 0.989 | 0.33 | 0.65 | 1.00 |
| Shuttle | `RobustRandomCutForest` | 0.960 | 5.49 | 33.86 | 816.93 |
| Shuttle | `Loda` | 0.984 | 1.75 | 3.05 | 4.53 |
| Shuttle | `OnlineIsolationForest` | 0.996 | 0.25 | 0.31 | 1.00 |
| Covertype | `HalfSpaceTrees` | 0.945 | 0.87 | 0.99 | 1.00 |
| Covertype | `RobustRandomCutForest` | 0.972 | 6.10 | 39.26 | 307.57 |
| Covertype | `Loda` | 0.867 | 1.60 | 2.44 | 3.07 |
| Covertype | `OnlineIsolationForest` | 0.806 | 0.26 | 0.34 | 1.00 |

Share of normal instances that alert at 0.99, in percent (the nominal
level is 1 %):

| Dataset | Detector | Conformal | Rolling quantile | Gaussian tail | Anomaly likelihood | SPOT |
|---|---|---:|---:|---:|---:|---:|
| HTTP | `HalfSpaceTrees` | 0.80 | 0.82 | 1.11 | 1.86 | 0.79 |
| HTTP | `RobustRandomCutForest` | 0.91 | 0.99 | 1.14 | 3.36 | 3.18 |
| HTTP | `Loda` | 0.97 | 1.08 | 2.74 | 2.65 | 4.65 |
| HTTP | `OnlineIsolationForest` | 0.00 | 0.00 | 0.41 | 0.05 | 0.00 |
| Shuttle | `HalfSpaceTrees` | 0.00 | 0.00 | 0.02 | 1.52 | 0.00 |
| Shuttle | `RobustRandomCutForest` | 0.62 | 0.69 | 0.67 | 2.16 | 3.09 |
| Shuttle | `Loda` | 0.00 | 0.00 | 0.35 | 2.12 | 0.15 |
| Shuttle | `OnlineIsolationForest` | 0.00 | 0.00 | 0.07 | 0.06 | 0.00 |
| Covertype | `HalfSpaceTrees` | 0.85 | 0.95 | 0.05 | 2.01 | 3.92 |
| Covertype | `RobustRandomCutForest` | 0.80 | 0.88 | 1.99 | 3.14 | 4.24 |
| Covertype | `Loda` | 1.00 | 1.12 | 2.93 | 2.10 | 3.68 |
| Covertype | `OnlineIsolationForest` | 0.94 | 1.04 | 3.38 | 0.00 | 1.20 |

Share of anomalies that alert, in percent:

| Dataset | Detector | Conformal | Rolling quantile | Gaussian tail | Anomaly likelihood | SPOT |
|---|---|---:|---:|---:|---:|---:|
| HTTP | `HalfSpaceTrees` | 5.6 | 9.5 | 80.7 | 5.5 | 4.8 |
| HTTP | `RobustRandomCutForest` | 2.4 | 2.9 | 3.2 | 4.1 | 17.5 |
| HTTP | `Loda` | 2.8 | 3.6 | 11.1 | 3.5 | 27.3 |
| HTTP | `OnlineIsolationForest` | 33.0 | 35.1 | 99.7 | 0.7 | 1.9 |
| Shuttle | `HalfSpaceTrees` | 12.9 | 14.6 | 94.7 | 8.6 | 0.0 |
| Shuttle | `RobustRandomCutForest` | 6.0 | 6.4 | 7.7 | 3.6 | 43.4 |
| Shuttle | `Loda` | 14.1 | 15.4 | 66.0 | 5.2 | 48.2 |
| Shuttle | `OnlineIsolationForest` | 14.0 | 15.3 | 77.2 | 0.7 | 11.1 |
| Covertype | `HalfSpaceTrees` | 13.2 | 13.6 | 0.9 | 2.9 | 48.0 |
| Covertype | `RobustRandomCutForest` | 17.9 | 21.7 | 49.3 | 8.5 | 80.6 |
| Covertype | `Loda` | 5.1 | 5.6 | 12.3 | 2.7 | 16.7 |
| Covertype | `OnlineIsolationForest` | 3.6 | 4.2 | 11.6 | 0.0 | 4.7 |

Reading:

- The conformal calibrator keeps its promise for every detector: never
  above the nominal 1 %. Where it is at 0.0 % the anomalies took the
  whole top 1 % of the window (Shuttle has 7 % of them): the promise is on
  the alert rate, not on what is found.
- For the same reason its recall is low whenever anomalies are more than
  1 % of the stream: a rank cannot put 7 % of the instances in the top
  1 %. A lower threshold, or a calibrator that looks at how far a score
  is, finds more.
- The Gaussian tail does that and found most anomalies with
  `HalfSpaceTrees` and `OnlineIsolationForest` on HTTP and Shuttle, at an
  alert rate that ran from 0.02 % to 3.4 % over the table, depending on
  how far from normal the detector's scores are. Its 0.99 is not a rate.
- The anomaly likelihood averages ten scores; on streams in random order,
  where an anomaly is one instance among normal ones, that hides it. It is
  made for anomalies that last.
- These streams are in random order, so they say nothing about incidents;
  section 3 does.

## 3. Alert rules against incidents

`experiment.py rules`: a synthetic stream of 60,000 readings of six
sensors with autocorrelated noise and a cycle of 500 readings, and 40
incidents of 20 to 60 readings in which two sensors move away by 3 to 6
standard deviations. Three seeds, so 120 incidents; the first 5,000
readings are not counted. Every rule reads the scores of a
`RobustRandomCutForest` with its defaults, calibrators with a window of
2,000; the ensembles add `HalfSpaceTrees` and `Loda`. Incidents and
false alarms are summed over the seeds; a false alarm is a run of alerts
that touches no incident.

| Rule after `RobustRandomCutForest` | Incidents detected | Median delay | False alarms | False alarms per 1,000 | Instances with an alert |
|---|---:|---:|---:|---:|---:|
| conformal >= 0.99 | 114 of 120 | 0 | 826 | 5.01 | 1701 |
| conformal >= 0.99, 3 in a row | 79 of 120 | 2 | 23 | 0.14 | 326 |
| conformal >= 0.99, 3 in a row, cooldown 200 | 77 of 120 | 2 | 21 | 0.13 | 98 |
| conformal, hysteresis 0.995 / 0.95 | 103 of 120 | 0 | 370 | 2.24 | 2325 |
| conformal, hysteresis 0.99 / 0.9, 3 in a row | 114 of 120 | 2 | 292 | 1.77 | 3105 |
| conformal, hysteresis 0.99 / 0.9, 3 in a row, cooldown 200 | 94 of 120 | 2 | 205 | 1.24 | 299 |
| rolling quantile >= 0.99 | 116 of 120 | 0 | 874 | 5.30 | 1786 |
| QuantileThreshold(0.99) | 114 of 120 | 0 | 826 | 5.01 | 1701 |
| AdaptiveThreshold(3) | 119 of 120 | 0 | 1585 | 9.61 | 3300 |
| AdaptiveThreshold(3), 3 in a row | 102 of 120 | 2 | 90 | 0.55 | 747 |
| Gaussian tail >= 0.999 | 119 of 120 | 0 | 1525 | 9.24 | 3179 |
| anomaly likelihood >= 0.99999 | 110 of 120 | 2.5 | 36 | 0.22 | 175 |
| SPOT, q = 0.001 | 118 of 120 | 0 | 716 | 4.34 | 1694 |
| DSPOT, q = 0.001, depth 50 | 117 of 120 | 0 | 670 | 4.06 | 1524 |
| DynamicThreshold | 51 of 120 | 7 | 36 | 0.22 | 1166 |
| ensemble (max of 3), >= 0.99, 3 in a row | 96 of 120 | 2 | 189 | 1.15 | 1579 |
| ensemble (mean of 3), conformal >= 0.99, 3 in a row | 69 of 120 | 2 | 58 | 0.35 | 725 |
| ensemble (max of 3), hysteresis 0.99 / 0.9, 3 in a row | 118 of 120 | 2 | 874 | 5.30 | 6624 |
| ensemble (mean of 3), conformal, hysteresis 0.99 / 0.9, 3 in a row | 87 of 120 | 2 | 292 | 1.77 | 3117 |

The same with a change of level and spread in every sensor half way
through the stream:

| Rule after `RobustRandomCutForest` | Incidents detected | Median delay | False alarms | False alarms per 1,000 | Instances with an alert |
|---|---:|---:|---:|---:|---:|
| conformal >= 0.99 | 115 of 120 | 0 | 838 | 5.08 | 1716 |
| conformal >= 0.99, 3 in a row | 78 of 120 | 2 | 23 | 0.14 | 327 |
| conformal >= 0.99, 3 in a row, cooldown 200 | 75 of 120 | 2 | 22 | 0.13 | 97 |
| conformal, hysteresis 0.995 / 0.95 | 103 of 120 | 0 | 390 | 2.36 | 2362 |
| conformal, hysteresis 0.99 / 0.9, 3 in a row | 115 of 120 | 2 | 309 | 1.87 | 3312 |
| conformal, hysteresis 0.99 / 0.9, 3 in a row, cooldown 200 | 88 of 120 | 2 | 212 | 1.28 | 300 |
| rolling quantile >= 0.99 | 117 of 120 | 0 | 870 | 5.27 | 1800 |
| QuantileThreshold(0.99) | 115 of 120 | 0 | 838 | 5.08 | 1716 |
| AdaptiveThreshold(3) | 119 of 120 | 0 | 1611 | 9.76 | 3353 |
| AdaptiveThreshold(3), 3 in a row | 103 of 120 | 2 | 103 | 0.62 | 766 |
| Gaussian tail >= 0.999 | 119 of 120 | 0 | 1549 | 9.39 | 3217 |
| anomaly likelihood >= 0.99999 | 110 of 120 | 3 | 39 | 0.24 | 180 |
| SPOT, q = 0.001 | 119 of 120 | 0 | 766 | 4.64 | 1767 |
| DSPOT, q = 0.001, depth 50 | 118 of 120 | 0 | 718 | 4.35 | 1602 |
| DynamicThreshold | 51 of 120 | 7 | 45 | 0.27 | 1375 |
| ensemble (max of 3), >= 0.99, 3 in a row | 100 of 120 | 2 | 206 | 1.25 | 1592 |
| ensemble (mean of 3), conformal >= 0.99, 3 in a row | 70 of 120 | 2 | 73 | 0.44 | 772 |
| ensemble (max of 3), hysteresis 0.99 / 0.9, 3 in a row | 118 of 120 | 2 | 910 | 5.52 | 7102 |
| ensemble (mean of 3), conformal, hysteresis 0.99 / 0.9, 3 in a row | 89 of 120 | 2 | 280 | 1.70 | 3401 |

Reading:

- A threshold alone finds nearly every incident at its first reading and
  raises 670 to 1,600 false alarms in 165,000 readings: the noise is
  autocorrelated, so a high score is often followed by another.
- Asking for three alerts in a row after a conformal threshold removes
  97 % of the false alarms and a third of the incidents: the readings of
  an incident enter the window of the calibrator and the later ones stop
  ranking in the top 1 %.
- Hysteresis keeps the incidents (114 of 120) at ten times the false
  alarms of the strict rule (292 against 23). On the stream of the guide,
  whose noise is independent, the same recipe gave 5 of 5 with none;
  here a noisy stretch that crosses 0.99 once tends to stay above 0.9.
- The anomaly likelihood had the best balance on this stream: 110 of 120
  incidents with 36 false alarms, half a reading later. It averages ten
  scores, which is what an incident that lasts needs, and the opposite of
  what section 2 needed.
- A cooldown makes each incident one alert (299 instances with an alert
  against 3,105) and loses incidents: one that starts inside the quiet
  period of a false alarm is not reported. Put it after rules that leave
  few false alarms.
- `DynamicThreshold` found 51 of 120. It smooths with a span of 105
  readings, longer than these incidents; its defaults are those of the
  paper, for other data.
- The ensembles did not beat the single detector under the same rule.
  The maximum of three calibrated values raised eight times the false
  alarms (189 against 23); the mean, calibrated again, lost incidents.
- The change of level made no difference to any rule: the forest and the
  windows adapt.

No rule was tuned on this stream, and none is the right one everywhere:
the table is the cost of each choice on one kind of data.

## 4. SPOT on clean data

`experiment.py spot`: 200,000 exponential scores after the calibration,
no anomalies; the rate of scores above SPOT's threshold, divided by the
risk `q` it was asked for. Ten seeds.

| `q` | `num_init` | Alarm rate over `q`: lowest | median | highest | Median threshold | Exact quantile |
|---|---:|---:|---:|---:|---:|---:|
| 0.0001 | 1,000 | 1.7 | 5.4 | 33.1 | 7.50 | 9.21 |
| 0.0001 | 10,000 | 2.2 | 3.6 | 4.4 | 7.68 | 9.21 |
| 0.001 | 1,000 | 3.9 | 6.4 | 8.9 | 4.62 | 6.91 |
| 0.001 | 10,000 | 3.6 | 4.3 | 5.2 | 4.92 | 6.91 |

SPOT alarmed several times more often than asked in every run, and a
longer calibration narrowed the spread without removing the excess.
The reference implementation on the same scores (`q=0.0001`,
`num_init=1,000`, `pysad_spot.jsonl`) gives the same rate and the same
final threshold to six decimals in nine seeds of ten, and 2.70 against
our 2.65 in the other, so this is the algorithm and not this
implementation. Our reading, not tested: SPOT does not learn the scores
above its threshold, so the tail it fits is cut at the threshold and
comes out shorter than it is, which lowers the threshold further. With 20
peaks to start from (the defaults), the first fit already has a clearly
bounded tail (shape below -0.3) in about three samples of ten.

In practice: `SPOTProbabilityCalibrator` orders extreme scores well and
reacts at once, but `q` is not the alarm rate to expect. Measure it on
your data.

## 5. Replacing the detector when its scores change

`experiment.py drift`: the stream of section 3 with the change of level
and spread half way. Each detector alone and inside
`DriftAdaptiveDetector(warm_up=1000)` with ADWIN. Means of three seeds;
incidents and false alarms are summed over the seeds for the half after
the change, with a conformal calibrator, a threshold of 0.99 and three
alerts in a row.

| Detector | Adaptive | Replacements | AUC before | AUC after | AUC, 2,000 after | Incidents detected after | False alarms after |
|---|---|---|---:|---:|---:|---:|---:|
| `HalfSpaceTrees` | no |  | 0.961 | 0.919 | 0.998 | 36 of 65 | 44 |
| `HalfSpaceTrees` | yes | 17 / 13 / 16 | 0.958 | 0.929 | 0.996 | 35 of 65 | 45 |
| `Loda` | no |  | 0.934 | 0.902 | 0.991 | 28 of 65 | 68 |
| `Loda` | yes | 34 / 34 / 34 | 0.949 | 0.907 | 0.998 | 29 of 65 | 73 |
| `RobustRandomCutForest` | no |  | 0.954 | 0.951 | 0.946 | 39 of 65 | 11 |
| `RobustRandomCutForest` | yes | 39 / 38 / 38 | 0.956 | 0.950 | 0.940 | 40 of 65 | 12 |
| `OnlineIsolationForest` (no window) | no |  | 0.960 | 0.879 | 0.914 | 22 of 65 | 57 |
| `OnlineIsolationForest` (no window) | yes | 11 / 11 / 10 | 0.917 | 0.882 | 0.903 | 22 of 65 | 52 |

The drift detector fired 10 to 39 times per stream, not once: incidents
and the seasonal cycle move the scores as well. The differences in AUC
and in incidents detected are within what the seeds differ by. The three
detectors with a window or a forest of fixed size adapt by themselves
(their AUC in the 2,000 instances after the change, which only one seed
has incidents in, is about as high as before it), and `OnlineIsolationForest` without a window, which does not, was
not helped either: replacing it ten times cost it before the change what
it gained after. Negative result; the class is documented as such.

## 6. Cost

`experiment.py cost`: each stage over 1,000,000 scores as an array
(`update_many`, best of 5) and over 200,000 with one Python call per
score (`update`, best of 3).

| Stage | ns per score, array | ns per score, one call each |
|---|---:|---:|
| `ConformalScoreCalibrator(1000)` | 242 | 350 |
| `ConformalScoreCalibrator(10000)` | 1,781 | 1,823 |
| `RollingQuantileCalibrator(1000)` | 250 | 354 |
| `GaussianTailCalibrator()` | 37 | 140 |
| `GaussianTailCalibrator(1000)` | 42 | 143 |
| `AnomalyLikelihood()` | 306 | 403 |
| `SPOTProbabilityCalibrator()` | 19,228 | 16,864 |
| `StaticThreshold(0.99)` | 11 | 113 |
| `QuantileThreshold(0.995)` | 239 | 345 |
| `AdaptiveThreshold()` | 19 | 122 |
| `DynamicThreshold()` | 2,781 | 2,878 |
| `Hysteresis(0.99, 0.9)` | 4 | 109 |
| `ConsecutiveAnomalies(3)` | 4 | 108 |
| `AlertCooldown(100)` | 4 | 107 |

A window kept in order costs with its size (1.8 microseconds per score at
10,000). SPOT fits the tail again at every score that enters it, about
2 % of them, at about a millisecond a fit with 1,000 peaks: 19
microseconds per score on average, and a millisecond for the unlucky
one. `DynamicThreshold` goes over its window of 2,100 at every score.
Neither was optimised.

A whole pipeline (`experiment.py overhead`, 100,000 instances, best of
5): a conformal calibrator, a threshold and two rules after the detector.

| | Microseconds per instance, detector alone | With the four stages |
|---|---:|---:|
| `HalfSpaceTrees`, one call per instance | 1.85 | 3.08 |
| `HalfSpaceTrees`, `update_many` | 1.66 | 1.92 |
| `RobustRandomCutForest`, one call per instance (20,000 instances, best of 3) | 371.5 | 370.9 |
| `RobustRandomCutForest`, `update_many` | 149.0 | 150.5 |

The stages add 0.26 microseconds per instance in an array and 1.2 when
each instance is one call from Python; next to the forest that is inside
the noise of the measurement.

Saved with `pickle` after 20,000 instances, that pipeline with the forest
is 23.2 MB, of which the four stages are 16.8 kB; 41 ms to save and 36 ms
to restore.

## Limits

- The incident experiment is synthetic (one generator, three seeds). The
  real datasets are in random order and have no incidents; no public
  stream with labelled incidents was run.
- No rule was tuned. The thresholds are round numbers chosen before the
  runs, and the recipes are compared, not optimised.
- `DynamicThreshold` was only compared with the reference's adaptation of
  Telemanom, not with Telemanom itself.
- NuPIC and the authors' SPOT code were read, not run (Python 2 and a
  repository that is no longer online).
- The exponential scores of section 4 are the easy case for a Pareto
  tail; heavier tails were not measured.

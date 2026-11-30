# rustystream vs CapyMOA vs River

Generated 2026-11-27T22:16:34Z on `QEMU Virtual CPU version 2.5+` (16 vCPU, 7747 MiB RAM), Linux-6.1.0-54-amd64-x86_64-with-glibc2.36.
Versions: rustystream 0.1.0, CapyMOA 0.15.1 (openjdk version "21.0.13.1" 2026-11-17 LTS), River 0.27.0, Python 3.11.2, NumPy 2.4.6, rustc 1.100.0 (0ef1bc386 2026-11-09).

Times are medians over the repetitions of a run (rustystream 5, CapyMOA 3 after 1 discarded JVM warm-up run, River 1). `inst/s` = instances / seconds. The `×` columns say how many times faster rustystream is. CapyMOA's seconds include parsing the ARFF file (MOA reads it lazily inside the loop) while rustystream's `seconds` do not, so the fair comparison is `× CapyMOA (end-to-end)`: rustystream's file reading plus evaluation against CapyMOA's seconds. `loop only` ignores rustystream's reading time. Accuracy and macro-F1 are computed by the same Python function from each library's stored predictions (mean over repetitions; ensembles use a different seed per repetition). `rustystream-moa` is rustystream with its MOA-compatibility switches on (see docs/DECISIONS.md); it exists to check predictive equivalence, its speed is the same as the default mode.

## Prequential evaluation (predict, score, train per instance)

| dataset | model | threads | library | instances | seconds | inst/s | end-to-end s | × CapyMOA (end-to-end) | × CapyMOA (loop only) | × River | accuracy | macro-F1 | peak RSS MiB | model MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | rustystream | 200,000 | 0.091 | 2,188,789 | 0.196 | 2.5 | 5.4 | 84.1 | 0.9190 | 0.9146 | 52.2 | 0.2 |
| mixed.arff | ht | 1 | rustystream-moa | 200,000 | 0.051 | 3,889,600 | 0.159 |  |  |  | 0.9062 | 0.9024 | 50.8 | 0.1 |
| mixed.arff | ht | 1 | capymoa | 200,000 | 0.495 | 404,250 | 0.495 |  |  |  | 0.9062 | 0.9024 | 616.4 | – |
| mixed.arff | ht | 1 | river | 200,000 | 7.687 | 26,018 | 8.013 |  |  |  | 0.9090 | 0.9044 | 240.4 | 4.9 |
| mixed.arff | nb | 1 | rustystream | 200,000 | 0.045 | 4,437,334 | 0.151 | 2.6 | 8.8 | 361.6 | 0.7831 | 0.7779 | 52.2 | 0.0 |
| mixed.arff | nb | 1 | capymoa | 200,000 | 0.398 | 502,681 | 0.398 |  |  |  | 0.7831 | 0.7779 | 639.3 | – |
| mixed.arff | nb | 1 | river | 200,000 | 16.300 | 12,270 | 16.630 |  |  |  | 0.7951 | 0.7861 | 235.4 | 0.1 |
| rbf20.arff | arf (100) | 1 | rustystream | 100,000 | 25.318 | 3,950 | 25.725 | 4.4 | 4.5 | 4.8 | 0.9934 | 0.9935 | 134.2 | 48.1 |
| rbf20.arff | arf (100) | 1 | rustystream-moa | 100,000 | 24.023 | 4,163 | 24.427 |  |  |  | 0.9916 | 0.9915 | 134.1 | 48.4 |
| rbf20.arff | arf (100) | 1 | capymoa | 100,000 | 114.292 | 875 | 114.292 |  |  |  | 0.9878 | 0.9877 | 1,162.5 | – |
| rbf20.arff | arf (100) | 1 | river | 100,000 | 122.296 | 818 | 122.919 |  |  |  | 0.9521 | 0.9520 | 278.8 | 2.6 |
| rbf20.arff | arf (100) | 4 | rustystream | 100,000 | 6.995 | 14,296 | 7.405 | 8.9 | 9.4 |  | 0.9934 | 0.9935 | 159.6 | 48.1 |
| rbf20.arff | arf (100) | 4 | capymoa | 100,000 | 65.900 | 1,517 | 65.900 |  |  |  | 0.9878 | 0.9877 | 1,508.6 | – |
| rbf20.arff | ht | 1 | rustystream | 200,000 | 0.151 | 1,324,901 | 0.552 | 5.1 | 18.7 | 96.8 | 0.8607 | 0.8599 | 134.2 | 0.2 |
| rbf20.arff | ht | 1 | rustystream-moa | 200,000 | 0.151 | 1,321,794 | 0.553 |  |  |  | 0.8604 | 0.8596 | 133.5 | 0.2 |
| rbf20.arff | ht | 1 | capymoa | 200,000 | 2.830 | 70,675 | 2.830 |  |  |  | 0.8603 | 0.8595 | 593.5 | – |
| rbf20.arff | ht | 1 | river | 200,000 | 14.616 | 13,684 | 15.462 |  |  |  | 0.8508 | 0.8502 | 412.1 | 8.1 |
| rbf20.arff | nb | 1 | rustystream | 200,000 | 0.108 | 1,847,962 | 0.522 | 4.2 | 20.1 | 193.9 | 0.4375 | 0.4235 | 133.3 | 0.0 |
| rbf20.arff | nb | 1 | capymoa | 200,000 | 2.172 | 92,080 | 2.172 |  |  |  | 0.4375 | 0.4235 | 618.0 | – |
| rbf20.arff | nb | 1 | river | 200,000 | 20.983 | 9,531 | 21.840 |  |  |  | 0.4375 | 0.4235 | 406.7 | 0.3 |
| rbf20.arff | ozabag (10) | 1 | rustystream | 100,000 | 0.716 | 139,589 | 1.120 | 5.2 | 8.1 | 104.7 | 0.9183 | 0.9196 | 134.2 | 0.9 |
| rbf20.arff | ozabag (10) | 1 | rustystream-moa | 100,000 | 0.708 | 141,269 | 1.107 |  |  |  | 0.9181 | 0.9194 | 133.5 | 0.9 |
| rbf20.arff | ozabag (10) | 1 | capymoa | 100,000 | 5.791 | 17,269 | 5.791 |  |  |  | 0.9186 | 0.9196 | 614.3 | – |
| rbf20.arff | ozabag (10) | 1 | river | 100,000 | 75.009 | 1,333 | 75.630 |  |  |  | 0.9213 | 0.9228 | 316.2 | 43.9 |
| sea.arff | arf (100) | 1 | rustystream | 100,000 | 6.865 | 14,566 | 6.944 | 6.6 | 6.7 | 8.3 | 0.8929 | 0.8856 | 88.1 | 34.4 |
| sea.arff | arf (100) | 1 | rustystream-moa | 100,000 | 6.567 | 15,227 | 6.647 |  |  |  | 0.8922 | 0.8849 | 87.4 | 34.5 |
| sea.arff | arf (100) | 1 | capymoa | 100,000 | 46.089 | 2,170 | 46.089 |  |  |  | 0.8922 | 0.8848 | 1,312.1 | – |
| sea.arff | arf (100) | 1 | river | 100,000 | 56.738 | 1,763 | 56.915 |  |  |  | 0.8919 | 0.8845 | 187.6 | 15.8 |
| sea.arff | arf (100) | 4 | rustystream | 100,000 | 1.934 | 51,710 | 2.014 | 14.7 | 15.3 |  | 0.8929 | 0.8856 | 144.4 | 34.4 |
| sea.arff | arf (100) | 4 | capymoa | 100,000 | 29.560 | 3,383 | 29.560 |  |  |  | 0.8922 | 0.8848 | 1,707.4 | – |
| sea.arff | ht | 1 | rustystream | 200,000 | 0.033 | 6,109,868 | 0.112 | 9.1 | 31.1 | 122.8 | 0.8473 | 0.8353 | 44.2 | 0.1 |
| sea.arff | ht | 1 | rustystream-moa | 200,000 | 0.032 | 6,155,315 | 0.113 |  |  |  | 0.8472 | 0.8351 | 44.2 | 0.1 |
| sea.arff | ht | 1 | capymoa | 200,000 | 1.018 | 196,429 | 1.018 |  |  |  | 0.8472 | 0.8351 | 817.6 | – |
| sea.arff | ht | 1 | river | 200,000 | 4.019 | 49,764 | 4.268 |  |  |  | 0.8462 | 0.8341 | 198.4 | 1.5 |
| sea.arff | nb | 1 | rustystream | 200,000 | 0.023 | 8,677,887 | 0.102 | 8.9 | 39.4 | 631.6 | 0.8368 | 0.8201 | 45.6 | 0.0 |
| sea.arff | nb | 1 | capymoa | 200,000 | 0.907 | 220,492 | 0.907 |  |  |  | 0.8368 | 0.8201 | 771.2 | – |
| sea.arff | nb | 1 | river | 200,000 | 14.556 | 13,740 | 14.809 |  |  |  | 0.8368 | 0.8201 | 197.5 | 0.0 |
| sea.arff | ozabag (10) | 1 | rustystream | 100,000 | 0.152 | 659,901 | 0.230 | 3.6 | 5.4 | 131.6 | 0.8754 | 0.8656 | 45.9 | 0.3 |
| sea.arff | ozabag (10) | 1 | rustystream-moa | 100,000 | 0.144 | 693,357 | 0.222 |  |  |  | 0.8752 | 0.8654 | 44.4 | 0.3 |
| sea.arff | ozabag (10) | 1 | capymoa | 100,000 | 0.825 | 121,260 | 0.825 |  |  |  | 0.8751 | 0.8653 | 766.8 | – |
| sea.arff | ozabag (10) | 1 | river | 100,000 | 19.944 | 5,014 | 20.118 |  |  |  | 0.8739 | 0.8639 | 166.9 | 8.7 |

## Training only

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | ht | rustystream | 50,000 | 0.034 | 1,475,440 | 7.4 | 65.1 |
| rbf20.arff | ht | capymoa | 50,000 | 0.250 | 199,819 |  |  |
| rbf20.arff | ht | river | 50,000 | 2.204 | 22,681 |  |  |

## Prediction only (model trained on the same rows first)

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | ht | rustystream | 50,000 | 0.022 | 2,248,992 | 29.3 | 62.1 |
| rbf20.arff | ht | capymoa | 50,000 | 0.651 | 76,769 |  |  |
| rbf20.arff | ht | river | 50,000 | 1.382 | 36,189 |  |  |

## Per-sample latency, predict + learn through each library's single-sample Python API

| dataset | model | library | instances | p50 µs | p95 µs | p99 µs | max µs |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | arf (100) | rustystream | 5,000 | 347.31 | 457.47 | 503.74 | 608 |
| rbf20.arff | arf (100) | capymoa | 5,000 | 1,495.56 | 2,437.00 | 3,855.36 | 54,213 |
| rbf20.arff | arf (100) | river | 5,000 | 1,182.38 | 1,403.02 | 1,514.79 | 1,718 |
| rbf20.arff | ht | rustystream | 20,000 | 1.22 | 1.26 | 1.30 | 42 |
| rbf20.arff | ht | capymoa | 20,000 | 12.70 | 15.89 | 23.29 | 5,014 |
| rbf20.arff | ht | river | 20,000 | 67.51 | 71.60 | 77.71 | 1,148 |

## CPU and memory used (prequential runs)

`CPU s` = user + system CPU time of every thread of the process (for CapyMOA that includes the JVM's JIT and garbage-collector threads) from the start of data reading to the end of the evaluation, median over repetitions; `wall s` is the matching elapsed time. `cores` = CPU s / wall s (average number of busy cores). `CPU µs/inst` = CPU s per instance. `× less CPU` / `× less RSS` = how many times less rustystream uses. `peak RSS` = highest resident memory of the whole process (VmHWM; includes the interpreter, the loaded data set, the runtime and, for CapyMOA, its warm-up run and the JVM heap, whose size the JVM chooses from the machine's RAM). `RSS growth` = resident memory after a repetition minus before it (median; can be negative or 0 when memory freed by the previous repetition is reused). `process CPU s` = CPU of the whole process, all repetitions, start-up and warm-up included.

| dataset | model | threads | library | wall s | CPU s | cores | CPU µs/inst | × less CPU vs CapyMOA | × less CPU vs River | peak RSS MiB | × less RSS vs CapyMOA | × less RSS vs River | RSS growth MiB | model MiB | process CPU s |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | rustystream | 0.196 | 0.196 | 1.00 | 0.98 | 7.7 | 40.8 | 52.2 | 11.8 | 4.6 | 0.5 | 0.2 | 0.7 |
| mixed.arff | ht | 1 | rustystream-moa | 0.159 | 0.159 | 1.00 | 0.79 |  |  | 50.8 |  |  | 0.0 | 0.1 | 0.5 |
| mixed.arff | ht | 1 | capymoa | 0.495 | 1.505 | 3.04 | 7.53 |  |  | 616.4 |  |  | 45.0 | – | 13.8 |
| mixed.arff | ht | 1 | river | 8.013 | 8.012 | 1.00 | 40.06 |  |  | 240.4 |  |  | 7.2 | 4.9 | 8.6 |
| mixed.arff | nb | 1 | rustystream | 0.151 | 0.151 | 1.00 | 0.75 | 8.9 | 110.3 | 52.2 | 12.2 | 4.5 | 0.0 | 0.0 | 0.4 |
| mixed.arff | nb | 1 | capymoa | 0.398 | 1.347 | 3.39 | 6.73 |  |  | 639.3 |  |  | 41.1 | – | 11.2 |
| mixed.arff | nb | 1 | river | 16.630 | 16.629 | 1.00 | 83.14 |  |  | 235.4 |  |  | 3.1 | 0.1 | 17.2 |
| rbf20.arff | arf (100) | 1 | rustystream | 25.725 | 25.723 | 1.00 | 257.23 | 5.3 | 4.8 | 134.2 | 8.7 | 2.1 | 0.4 | 48.1 | 127.1 |
| rbf20.arff | arf (100) | 1 | rustystream-moa | 24.427 | 24.425 | 1.00 | 244.25 |  |  | 134.1 |  |  | 0.3 | 48.4 | 120.9 |
| rbf20.arff | arf (100) | 1 | capymoa | 114.292 | 135.088 | 1.18 | 1,350.88 |  |  | 1,162.5 |  |  | 6.4 | – | 560.2 |
| rbf20.arff | arf (100) | 1 | river | 122.919 | 122.907 | 1.00 | 1,229.07 |  |  | 278.8 |  |  | 4.8 | 2.6 | 123.5 |
| rbf20.arff | arf (100) | 4 | rustystream | 7.405 | 27.488 | 3.71 | 274.88 | 5.7 |  | 159.6 | 9.5 |  | 11.0 | 48.1 | 136.0 |
| rbf20.arff | arf (100) | 4 | capymoa | 65.900 | 155.678 | 2.36 | 1,556.78 |  |  | 1,508.6 |  |  | 5.0 | – | 642.8 |
| rbf20.arff | ht | 1 | rustystream | 0.552 | 0.552 | 1.00 | 2.76 | 8.0 | 28.0 | 134.2 | 4.4 | 3.1 | 0.6 | 0.2 | 1.3 |
| rbf20.arff | ht | 1 | rustystream-moa | 0.553 | 0.553 | 1.00 | 2.77 |  |  | 133.5 |  |  | 0.8 | 0.2 | 1.3 |
| rbf20.arff | ht | 1 | capymoa | 2.830 | 4.404 | 1.56 | 22.02 |  |  | 593.5 |  |  | 4.8 | – | 29.6 |
| rbf20.arff | ht | 1 | river | 15.462 | 15.460 | 1.00 | 77.30 |  |  | 412.1 |  |  | 9.0 | 8.1 | 16.1 |
| rbf20.arff | nb | 1 | rustystream | 0.522 | 0.523 | 1.00 | 2.61 | 6.7 | 41.8 | 133.3 | 4.6 | 3.1 | 1.8 | 0.0 | 1.1 |
| rbf20.arff | nb | 1 | capymoa | 2.172 | 3.519 | 1.62 | 17.59 |  |  | 618.0 |  |  | 10.5 | – | 24.2 |
| rbf20.arff | nb | 1 | river | 21.840 | 21.838 | 1.00 | 109.19 |  |  | 406.7 |  |  | 3.6 | 0.3 | 22.5 |
| rbf20.arff | ozabag (10) | 1 | rustystream | 1.120 | 1.120 | 1.00 | 11.20 | 6.8 | 67.5 | 134.2 | 4.6 | 2.4 | 0.4 | 0.9 | 4.1 |
| rbf20.arff | ozabag (10) | 1 | rustystream-moa | 1.107 | 1.108 | 1.00 | 11.08 |  |  | 133.5 |  |  | 0.4 | 0.9 | 4.0 |
| rbf20.arff | ozabag (10) | 1 | capymoa | 5.791 | 7.638 | 1.32 | 76.38 |  |  | 614.3 |  |  | -2.6 | – | 40.3 |
| rbf20.arff | ozabag (10) | 1 | river | 75.630 | 75.622 | 1.00 | 756.22 |  |  | 316.2 |  |  | 37.2 | 43.9 | 76.3 |
| sea.arff | arf (100) | 1 | rustystream | 6.944 | 6.944 | 1.00 | 69.44 | 8.0 | 8.2 | 88.1 | 14.9 | 2.1 | 1.3 | 34.4 | 34.6 |
| sea.arff | arf (100) | 1 | rustystream-moa | 6.647 | 6.646 | 1.00 | 66.46 |  |  | 87.4 |  |  | 1.3 | 34.5 | 33.0 |
| sea.arff | arf (100) | 1 | capymoa | 46.089 | 55.692 | 1.21 | 556.92 |  |  | 1,312.1 |  |  | 14.0 | – | 237.9 |
| sea.arff | arf (100) | 1 | river | 56.915 | 56.910 | 1.00 | 569.10 |  |  | 187.6 |  |  | 31.9 | 15.8 | 57.5 |
| sea.arff | arf (100) | 4 | rustystream | 2.014 | 7.391 | 3.67 | 73.91 | 9.2 |  | 144.4 | 11.8 |  | 2.2 | 34.4 | 36.8 |
| sea.arff | arf (100) | 4 | capymoa | 29.560 | 68.328 | 2.31 | 683.28 |  |  | 1,707.4 |  |  | 22.8 | – | 291.0 |
| sea.arff | ht | 1 | rustystream | 0.112 | 0.112 | 1.00 | 0.56 | 19.0 | 38.1 | 44.2 | 18.5 | 4.5 | 0.0 | 0.1 | 0.3 |
| sea.arff | ht | 1 | rustystream-moa | 0.113 | 0.113 | 1.00 | 0.57 |  |  | 44.2 |  |  | 0.0 | 0.1 | 0.3 |
| sea.arff | ht | 1 | capymoa | 1.018 | 2.123 | 2.09 | 10.62 |  |  | 817.6 |  |  | 16.2 | – | 17.1 |
| sea.arff | ht | 1 | river | 4.268 | 4.266 | 1.00 | 21.33 |  |  | 198.4 |  |  | 4.7 | 1.5 | 4.8 |
| sea.arff | nb | 1 | rustystream | 0.102 | 0.102 | 1.00 | 0.51 | 19.3 | 144.6 | 45.6 | 16.9 | 4.3 | 0.0 | 0.0 | 0.3 |
| sea.arff | nb | 1 | capymoa | 0.907 | 1.978 | 2.18 | 9.89 |  |  | 771.2 |  |  | 4.6 | – | 14.9 |
| sea.arff | nb | 1 | river | 14.809 | 14.808 | 1.00 | 74.04 |  |  | 197.5 |  |  | 3.4 | 0.0 | 15.4 |
| sea.arff | ozabag (10) | 1 | rustystream | 0.230 | 0.230 | 1.00 | 2.30 | 7.8 | 87.6 | 45.9 | 16.7 | 3.6 | 0.0 | 0.3 | 0.9 |
| sea.arff | ozabag (10) | 1 | rustystream-moa | 0.222 | 0.222 | 1.00 | 2.22 |  |  | 44.4 |  |  | 0.3 | 0.3 | 0.9 |
| sea.arff | ozabag (10) | 1 | capymoa | 0.825 | 1.792 | 2.17 | 17.92 |  |  | 766.8 |  |  | 59.0 | – | 15.8 |
| sea.arff | ozabag (10) | 1 | river | 20.118 | 20.115 | 1.00 | 201.15 |  |  | 166.9 |  |  | 9.6 | 8.7 | 20.7 |

## Accuracy over time (10 consecutive windows, first repetition)

| dataset | model | threads | library | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 | w9 | w10 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | rustystream | 0.892 | 0.921 | 0.919 | 0.919 | 0.920 | 0.926 | 0.923 | 0.923 | 0.920 | 0.926 |
| mixed.arff | ht | 1 | rustystream-moa | 0.880 | 0.899 | 0.899 | 0.903 | 0.909 | 0.916 | 0.914 | 0.913 | 0.912 | 0.917 |
| mixed.arff | ht | 1 | capymoa | 0.880 | 0.899 | 0.899 | 0.903 | 0.909 | 0.916 | 0.914 | 0.913 | 0.912 | 0.917 |
| mixed.arff | ht | 1 | river | 0.865 | 0.902 | 0.910 | 0.912 | 0.911 | 0.920 | 0.919 | 0.915 | 0.915 | 0.922 |
| mixed.arff | nb | 1 | rustystream | 0.780 | 0.783 | 0.781 | 0.786 | 0.778 | 0.785 | 0.785 | 0.785 | 0.780 | 0.789 |
| mixed.arff | nb | 1 | capymoa | 0.780 | 0.783 | 0.781 | 0.786 | 0.778 | 0.785 | 0.785 | 0.785 | 0.780 | 0.789 |
| mixed.arff | nb | 1 | river | 0.790 | 0.798 | 0.793 | 0.798 | 0.791 | 0.797 | 0.794 | 0.797 | 0.794 | 0.797 |
| rbf20.arff | arf | 1 | rustystream | 0.972 | 0.999 | 0.999 | 1.000 | 1.000 | 0.967 | 1.000 | 1.000 | 1.000 | 1.000 |
| rbf20.arff | arf | 1 | rustystream-moa | 0.964 | 0.998 | 0.998 | 0.999 | 0.999 | 0.960 | 0.999 | 0.999 | 1.000 | 0.999 |
| rbf20.arff | arf | 1 | capymoa | 0.944 | 0.997 | 0.998 | 0.998 | 0.998 | 0.949 | 0.998 | 0.998 | 0.999 | 0.998 |
| rbf20.arff | arf | 1 | river | 0.920 | 0.959 | 0.965 | 0.961 | 0.962 | 0.939 | 0.948 | 0.956 | 0.960 | 0.951 |
| rbf20.arff | arf | 4 | rustystream | 0.972 | 0.999 | 0.999 | 1.000 | 1.000 | 0.967 | 1.000 | 1.000 | 1.000 | 1.000 |
| rbf20.arff | arf | 4 | capymoa | 0.944 | 0.997 | 0.998 | 0.998 | 0.998 | 0.949 | 0.998 | 0.998 | 0.999 | 0.998 |
| rbf20.arff | ht | 1 | rustystream | 0.859 | 0.901 | 0.807 | 0.897 | 0.930 | 0.696 | 0.907 | 0.776 | 0.890 | 0.944 |
| rbf20.arff | ht | 1 | rustystream-moa | 0.859 | 0.901 | 0.807 | 0.896 | 0.930 | 0.696 | 0.907 | 0.776 | 0.889 | 0.943 |
| rbf20.arff | ht | 1 | capymoa | 0.859 | 0.901 | 0.807 | 0.896 | 0.930 | 0.696 | 0.907 | 0.774 | 0.890 | 0.943 |
| rbf20.arff | ht | 1 | river | 0.856 | 0.879 | 0.802 | 0.890 | 0.921 | 0.686 | 0.902 | 0.771 | 0.875 | 0.924 |
| rbf20.arff | nb | 1 | rustystream | 0.789 | 0.789 | 0.556 | 0.450 | 0.589 | 0.156 | 0.263 | 0.238 | 0.211 | 0.334 |
| rbf20.arff | nb | 1 | capymoa | 0.789 | 0.789 | 0.556 | 0.450 | 0.589 | 0.156 | 0.263 | 0.238 | 0.211 | 0.334 |
| rbf20.arff | nb | 1 | river | 0.789 | 0.789 | 0.556 | 0.450 | 0.589 | 0.156 | 0.263 | 0.238 | 0.211 | 0.334 |
| rbf20.arff | ozabag | 1 | rustystream | 0.841 | 0.897 | 0.921 | 0.928 | 0.941 | 0.765 | 0.949 | 0.978 | 0.980 | 0.981 |
| rbf20.arff | ozabag | 1 | rustystream-moa | 0.842 | 0.897 | 0.921 | 0.928 | 0.941 | 0.764 | 0.949 | 0.977 | 0.979 | 0.981 |
| rbf20.arff | ozabag | 1 | capymoa | 0.843 | 0.899 | 0.926 | 0.938 | 0.950 | 0.764 | 0.932 | 0.963 | 0.967 | 0.972 |
| rbf20.arff | ozabag | 1 | river | 0.831 | 0.899 | 0.920 | 0.928 | 0.945 | 0.792 | 0.957 | 0.980 | 0.981 | 0.981 |
| sea.arff | arf | 1 | rustystream | 0.888 | 0.895 | 0.897 | 0.893 | 0.890 | 0.880 | 0.898 | 0.897 | 0.899 | 0.889 |
| sea.arff | arf | 1 | rustystream-moa | 0.883 | 0.895 | 0.897 | 0.894 | 0.891 | 0.878 | 0.898 | 0.898 | 0.899 | 0.889 |
| sea.arff | arf | 1 | capymoa | 0.886 | 0.895 | 0.897 | 0.894 | 0.891 | 0.879 | 0.897 | 0.898 | 0.899 | 0.888 |
| sea.arff | arf | 1 | river | 0.887 | 0.894 | 0.896 | 0.894 | 0.890 | 0.876 | 0.898 | 0.897 | 0.897 | 0.889 |
| sea.arff | arf | 4 | rustystream | 0.888 | 0.895 | 0.897 | 0.893 | 0.890 | 0.880 | 0.898 | 0.897 | 0.899 | 0.889 |
| sea.arff | arf | 4 | capymoa | 0.886 | 0.895 | 0.897 | 0.894 | 0.891 | 0.879 | 0.897 | 0.898 | 0.899 | 0.888 |
| sea.arff | ht | 1 | rustystream | 0.869 | 0.889 | 0.863 | 0.864 | 0.877 | 0.792 | 0.825 | 0.819 | 0.824 | 0.851 |
| sea.arff | ht | 1 | rustystream-moa | 0.869 | 0.889 | 0.862 | 0.864 | 0.877 | 0.792 | 0.825 | 0.819 | 0.824 | 0.851 |
| sea.arff | ht | 1 | capymoa | 0.868 | 0.889 | 0.862 | 0.864 | 0.877 | 0.792 | 0.825 | 0.819 | 0.824 | 0.851 |
| sea.arff | ht | 1 | river | 0.868 | 0.888 | 0.862 | 0.863 | 0.875 | 0.790 | 0.824 | 0.817 | 0.825 | 0.850 |
| sea.arff | nb | 1 | rustystream | 0.877 | 0.881 | 0.846 | 0.835 | 0.841 | 0.830 | 0.844 | 0.817 | 0.795 | 0.801 |
| sea.arff | nb | 1 | capymoa | 0.877 | 0.881 | 0.846 | 0.835 | 0.841 | 0.830 | 0.844 | 0.817 | 0.795 | 0.801 |
| sea.arff | nb | 1 | river | 0.877 | 0.881 | 0.846 | 0.835 | 0.841 | 0.830 | 0.844 | 0.817 | 0.795 | 0.801 |
| sea.arff | ozabag | 1 | rustystream | 0.865 | 0.880 | 0.888 | 0.888 | 0.885 | 0.841 | 0.861 | 0.876 | 0.885 | 0.882 |
| sea.arff | ozabag | 1 | rustystream-moa | 0.865 | 0.881 | 0.887 | 0.888 | 0.885 | 0.840 | 0.860 | 0.875 | 0.885 | 0.882 |
| sea.arff | ozabag | 1 | capymoa | 0.861 | 0.881 | 0.888 | 0.888 | 0.886 | 0.840 | 0.857 | 0.873 | 0.888 | 0.882 |
| sea.arff | ozabag | 1 | river | 0.859 | 0.883 | 0.886 | 0.888 | 0.884 | 0.842 | 0.858 | 0.873 | 0.885 | 0.881 |

## Start-up and data reading

| library | import / runtime start s | read 200k×20 ARFF s | notes |
|---|---:|---:|---|
| rustystream | 0.000 | 0.401 | `read_arff` parses the whole file into a float64 matrix |
| capymoa | 1.300 | 1.601 | import includes JVM start; MOA parses rows lazily, so the figure is a pass with the `NoChange` learner (best of 3) |
| river | 0.473 | 0.846 | ARFF parsed by rustystream, then converted to one dict per row (River's input format) |

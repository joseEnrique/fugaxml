# fugaxml vs CapyMOA vs River

Generated 2026-12-22T20:46:50Z on `QEMU Virtual CPU version 2.5+` (16 vCPU, 7747 MiB RAM), Linux-6.1.0-54-amd64-x86_64-with-glibc2.36.
Versions: fugaxml 0.6.0, CapyMOA 0.15.1 (openjdk version "21.0.13.1" 2026-11-17 LTS), River 0.27.0, Python 3.11.2, NumPy 2.4.6, rustc 1.100.0 (0ef1bc386 2026-11-09).

Times are medians over the repetitions of a run (fugaxml 5, CapyMOA 3 after 1 discarded JVM warm-up run, River 3). `inst/s` = instances / seconds. The `×` columns say how many times faster fugaxml is. CapyMOA's seconds include parsing the ARFF file (MOA reads it lazily inside the loop) while fugaxml's `seconds` do not, so the fair comparison is `× CapyMOA (end-to-end)`: fugaxml's file reading plus evaluation against CapyMOA's seconds. `loop only` ignores fugaxml's reading time. Accuracy and macro-F1 are computed by the same Python function from each library's stored predictions (mean over repetitions; ensembles use a different seed per repetition).

## Prequential evaluation (predict, score, train per instance)

| dataset | model | threads | library | instances | seconds | inst/s | end-to-end s | × CapyMOA (end-to-end) | × CapyMOA (loop only) | × River | accuracy | macro-F1 | peak RSS MiB | model MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | fugaxml | 200,000 | 0.096 | 2,080,150 | 0.207 | 2.7 | 5.8 | 92.1 | 0.9190 | 0.9146 | 51.4 | 0.2 |
| mixed.arff | ht | 1 | capymoa | 200,000 | 0.554 | 360,936 | 0.554 |  |  |  | 0.9062 | 0.9024 | 620.2 | – |
| mixed.arff | ht | 1 | river | 200,000 | 8.859 | 22,577 | 9.194 |  |  |  | 0.9090 | 0.9044 | 239.0 | 4.9 |
| mixed.arff | nb | 1 | fugaxml | 200,000 | 0.069 | 2,894,672 | 0.178 | 2.5 | 6.4 | 273.0 | 0.7831 | 0.7779 | 51.3 | 0.0 |
| mixed.arff | nb | 1 | capymoa | 200,000 | 0.441 | 453,304 | 0.441 |  |  |  | 0.7831 | 0.7779 | 560.3 | – |
| mixed.arff | nb | 1 | river | 200,000 | 18.861 | 10,604 | 19.208 |  |  |  | 0.7951 | 0.7861 | 235.0 | 0.1 |
| rbf20.arff | arf (100) | 1 | fugaxml | 100,000 | 25.950 | 3,853 | 26.378 | 5.1 | 5.2 | 5.4 | 0.9938 | 0.9939 | 135.0 | 52.3 |
| rbf20.arff | arf (100) | 1 | capymoa | 100,000 | 134.654 | 743 | 134.654 |  |  |  | 0.9878 | 0.9877 | 1,175.5 | – |
| rbf20.arff | arf (100) | 1 | river | 100,000 | 138.913 | 720 | 139.635 |  |  |  | 0.9517 | 0.9515 | 280.5 | 2.9 |
| rbf20.arff | arf (100) | 4 | fugaxml | 100,000 | 7.239 | 13,813 | 7.679 | 10.1 | 10.7 |  | 0.9938 | 0.9939 | 170.3 | 52.3 |
| rbf20.arff | arf (100) | 4 | capymoa | 100,000 | 77.342 | 1,293 | 77.342 |  |  |  | 0.9878 | 0.9877 | 1,535.4 | – |
| rbf20.arff | ht | 1 | fugaxml | 200,000 | 0.159 | 1,255,607 | 0.589 | 5.3 | 19.7 | 107.1 | 0.8607 | 0.8599 | 135.0 | 0.2 |
| rbf20.arff | ht | 1 | capymoa | 200,000 | 3.137 | 63,748 | 3.137 |  |  |  | 0.8603 | 0.8595 | 600.6 | – |
| rbf20.arff | ht | 1 | river | 200,000 | 17.053 | 11,728 | 17.954 |  |  |  | 0.8508 | 0.8502 | 411.5 | 8.1 |
| rbf20.arff | nb | 1 | fugaxml | 200,000 | 0.107 | 1,866,110 | 0.538 | 4.4 | 22.2 | 226.9 | 0.4375 | 0.4235 | 134.1 | 0.0 |
| rbf20.arff | nb | 1 | capymoa | 200,000 | 2.382 | 83,974 | 2.382 |  |  |  | 0.4375 | 0.4235 | 636.5 | – |
| rbf20.arff | nb | 1 | river | 200,000 | 24.320 | 8,224 | 25.198 |  |  |  | 0.4375 | 0.4235 | 406.4 | 0.3 |
| rbf20.arff | ozabag (10) | 1 | fugaxml | 100,000 | 0.744 | 134,335 | 1.172 | 5.6 | 8.8 | 123.0 | 0.9183 | 0.9196 | 135.0 | 0.9 |
| rbf20.arff | ozabag (10) | 1 | capymoa | 100,000 | 6.532 | 15,310 | 6.532 |  |  |  | 0.9186 | 0.9196 | 577.1 | – |
| rbf20.arff | ozabag (10) | 1 | river | 100,000 | 91.529 | 1,093 | 92.182 |  |  |  | 0.9212 | 0.9226 | 316.9 | 41.5 |
| sea.arff | arf (100) | 1 | fugaxml | 100,000 | 8.333 | 12,000 | 8.414 | 6.3 | 6.3 | 8.3 | 0.8925 | 0.8852 | 94.0 | 36.0 |
| sea.arff | arf (100) | 1 | capymoa | 100,000 | 52.683 | 1,898 | 52.683 |  |  |  | 0.8922 | 0.8848 | 1,456.6 | – |
| sea.arff | arf (100) | 1 | river | 100,000 | 69.487 | 1,439 | 69.667 |  |  |  | 0.8920 | 0.8846 | 188.3 | 16.5 |
| sea.arff | arf (100) | 4 | fugaxml | 100,000 | 2.311 | 43,269 | 2.394 | 14.7 | 15.3 |  | 0.8925 | 0.8852 | 152.1 | 36.0 |
| sea.arff | arf (100) | 4 | capymoa | 100,000 | 35.246 | 2,837 | 35.246 |  |  |  | 0.8922 | 0.8848 | 1,802.9 | – |
| sea.arff | ht | 1 | fugaxml | 200,000 | 0.035 | 5,690,446 | 0.117 | 11.8 | 39.4 | 127.8 | 0.8473 | 0.8353 | 46.5 | 0.1 |
| sea.arff | ht | 1 | capymoa | 200,000 | 1.385 | 144,392 | 1.385 |  |  |  | 0.8472 | 0.8351 | 741.3 | – |
| sea.arff | ht | 1 | river | 200,000 | 4.493 | 44,514 | 4.761 |  |  |  | 0.8462 | 0.8341 | 199.0 | 1.5 |
| sea.arff | nb | 1 | fugaxml | 200,000 | 0.024 | 8,246,681 | 0.106 | 14.1 | 61.6 | 672.2 | 0.8368 | 0.8201 | 46.6 | 0.0 |
| sea.arff | nb | 1 | capymoa | 200,000 | 1.494 | 133,840 | 1.494 |  |  |  | 0.8368 | 0.8201 | 779.3 | – |
| sea.arff | nb | 1 | river | 200,000 | 16.301 | 12,269 | 16.577 |  |  |  | 0.8368 | 0.8201 | 198.3 | 0.0 |
| sea.arff | ozabag (10) | 1 | fugaxml | 100,000 | 0.162 | 618,129 | 0.244 | 4.0 | 6.0 | 144.0 | 0.8754 | 0.8656 | 45.0 | 0.3 |
| sea.arff | ozabag (10) | 1 | capymoa | 100,000 | 0.969 | 103,194 | 0.969 |  |  |  | 0.8751 | 0.8653 | 817.4 | – |
| sea.arff | ozabag (10) | 1 | river | 100,000 | 23.292 | 4,293 | 23.500 |  |  |  | 0.8736 | 0.8635 | 167.1 | 8.7 |

## Training only

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | ht | fugaxml | 50,000 | 0.034 | 1,458,254 | 7.3 | 73.1 |
| rbf20.arff | ht | capymoa | 50,000 | 0.250 | 199,677 |  |  |
| rbf20.arff | ht | river | 50,000 | 2.506 | 19,948 |  |  |

## Prediction only (model trained on the same rows first)

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | ht | fugaxml | 50,000 | 0.021 | 2,358,675 | 31.2 | 68.4 |
| rbf20.arff | ht | capymoa | 50,000 | 0.661 | 75,698 |  |  |
| rbf20.arff | ht | river | 50,000 | 1.450 | 34,485 |  |  |

## Per-sample latency, predict + learn through each library's single-sample Python API

| dataset | model | library | instances | p50 µs | p95 µs | p99 µs | max µs |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | arf (100) | fugaxml | 5,000 | 356.94 | 526.28 | 1,334.71 | 2,732 |
| rbf20.arff | arf (100) | capymoa | 5,000 | 1,582.44 | 2,927.35 | 7,440.82 | 115,505 |
| rbf20.arff | arf (100) | river | 5,000 | 1,294.26 | 1,819.71 | 5,057.18 | 8,903 |
| rbf20.arff | ht | fugaxml | 20,000 | 1.26 | 1.32 | 1.81 | 61 |
| rbf20.arff | ht | capymoa | 20,000 | 13.19 | 28.20 | 39.31 | 6,797 |
| rbf20.arff | ht | river | 20,000 | 68.92 | 103.41 | 554.42 | 2,148 |

## Blocks with immediate learning (predict 256 rows, then learn those 256)

fugaxml uses its batch calls (`predict(X)`, `learn(X, y)`); CapyMOA and River have none for these models and are called row by row from Python inside each block, so their figures include the cost of those calls. The last 4 blocks of a delayed run are never learned.

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River | accuracy | macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rbf20.arff | arf (100) | fugaxml | 20,000 | 7.580 | 2,639 | 4.0 | 3.6 | 0.9788 | 0.9788 |
| rbf20.arff | arf (100) | capymoa | 20,000 | 30.289 | 660 |  |  | 0.9660 | 0.9654 |
| rbf20.arff | arf (100) | river | 20,000 | 27.547 | 726 |  |  | 0.9374 | 0.9378 |
| rbf20.arff | ht | fugaxml | 100,000 | 0.114 | 880,488 | 13.8 | 71.0 | 0.8759 | 0.8761 |
| rbf20.arff | ht | capymoa | 100,000 | 1.567 | 63,835 |  |  | 0.8758 | 0.8760 |
| rbf20.arff | ht | river | 100,000 | 8.065 | 12,399 |  |  | 0.8667 | 0.8665 |
| sea.arff | ht | fugaxml | 100,000 | 0.022 | 4,575,796 | 37.5 | 81.9 | 0.8719 | 0.8618 |
| sea.arff | ht | capymoa | 100,000 | 0.819 | 122,156 |  |  | 0.8719 | 0.8618 |
| sea.arff | ht | river | 100,000 | 1.790 | 55,853 |  |  | 0.8711 | 0.8611 |

## Blocks with delayed feedback (predict 256 rows; learn the block predicted 4 blocks, 1,024 rows, earlier)

fugaxml uses its batch calls (`predict(X)`, `learn(X, y)`); CapyMOA and River have none for these models and are called row by row from Python inside each block, so their figures include the cost of those calls. The last 4 blocks of a delayed run are never learned.

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River | accuracy | macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rbf20.arff | arf (100) | fugaxml | 20,000 | 7.038 | 2,842 | 4.8 | 3.8 | 0.9377 | 0.9398 |
| rbf20.arff | arf (100) | capymoa | 20,000 | 33.980 | 589 |  |  | 0.9243 | 0.9258 |
| rbf20.arff | arf (100) | river | 20,000 | 26.738 | 748 |  |  | 0.8979 | 0.8995 |
| rbf20.arff | ht | fugaxml | 100,000 | 0.112 | 892,464 | 12.7 | 72.0 | 0.8612 | 0.8613 |
| rbf20.arff | ht | capymoa | 100,000 | 1.419 | 70,488 |  |  | 0.8613 | 0.8614 |
| rbf20.arff | ht | river | 100,000 | 8.070 | 12,391 |  |  | 0.8518 | 0.8513 |
| sea.arff | ht | fugaxml | 100,000 | 0.022 | 4,555,254 | 41.5 | 89.8 | 0.8692 | 0.8586 |
| sea.arff | ht | capymoa | 100,000 | 0.910 | 109,853 |  |  | 0.8690 | 0.8584 |
| sea.arff | ht | river | 100,000 | 1.971 | 50,734 |  |  | 0.8684 | 0.8577 |

## Spread of the repetitions

Seconds of each run over its repetitions: median, lowest, highest, and (highest - lowest) / median. Ensembles use seed 1, 2, ... in successive repetitions; the other models have no random numbers. Every run is a fresh process with one BLAS thread; `threads` is the thread budget given to the model.

| mode | dataset | model | threads | library | repetitions | median s | min s | max s | spread |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| blocks | rbf20.arff | arf (100) | 1 | fugaxml | 5 | 7.580 | 7.496 | 7.697 | 3 % |
| blocks | rbf20.arff | arf (100) | 1 | capymoa | 3 | 30.289 | 29.887 | 30.682 | 3 % |
| blocks | rbf20.arff | arf (100) | 1 | river | 3 | 27.547 | 27.358 | 27.805 | 2 % |
| blocks | rbf20.arff | ht | 1 | fugaxml | 5 | 0.114 | 0.113 | 0.114 | 1 % |
| blocks | rbf20.arff | ht | 1 | capymoa | 3 | 1.567 | 1.422 | 1.916 | 32 % |
| blocks | rbf20.arff | ht | 1 | river | 3 | 8.065 | 8.064 | 8.145 | 1 % |
| blocks | sea.arff | ht | 1 | fugaxml | 5 | 0.022 | 0.022 | 0.022 | 1 % |
| blocks | sea.arff | ht | 1 | capymoa | 3 | 0.819 | 0.781 | 0.855 | 9 % |
| blocks | sea.arff | ht | 1 | river | 3 | 1.790 | 1.780 | 2.026 | 14 % |
| delayed | rbf20.arff | arf (100) | 1 | fugaxml | 5 | 7.038 | 6.719 | 7.260 | 8 % |
| delayed | rbf20.arff | arf (100) | 1 | capymoa | 3 | 33.980 | 33.817 | 34.206 | 1 % |
| delayed | rbf20.arff | arf (100) | 1 | river | 3 | 26.738 | 26.452 | 27.009 | 2 % |
| delayed | rbf20.arff | ht | 1 | fugaxml | 5 | 0.112 | 0.112 | 0.113 | 1 % |
| delayed | rbf20.arff | ht | 1 | capymoa | 3 | 1.419 | 1.416 | 1.644 | 16 % |
| delayed | rbf20.arff | ht | 1 | river | 3 | 8.070 | 7.978 | 8.256 | 3 % |
| delayed | sea.arff | ht | 1 | fugaxml | 5 | 0.022 | 0.022 | 0.022 | 2 % |
| delayed | sea.arff | ht | 1 | capymoa | 3 | 0.910 | 0.810 | 1.223 | 45 % |
| delayed | sea.arff | ht | 1 | river | 3 | 1.971 | 1.768 | 2.152 | 20 % |
| latency | rbf20.arff | arf (100) | 1 | fugaxml | 5 | 1.953 | 1.745 | 2.183 | 22 % |
| latency | rbf20.arff | arf (100) | 1 | capymoa | 3 | 10.395 | 10.148 | 10.954 | 8 % |
| latency | rbf20.arff | arf (100) | 1 | river | 3 | 7.042 | 6.852 | 7.044 | 3 % |
| latency | rbf20.arff | ht | 1 | fugaxml | 5 | 0.033 | 0.032 | 0.038 | 17 % |
| latency | rbf20.arff | ht | 1 | capymoa | 3 | 0.324 | 0.293 | 0.346 | 16 % |
| latency | rbf20.arff | ht | 1 | river | 3 | 1.509 | 1.505 | 1.659 | 10 % |
| predict | rbf20.arff | ht | 1 | fugaxml | 5 | 0.021 | 0.021 | 0.022 | 2 % |
| predict | rbf20.arff | ht | 1 | capymoa | 3 | 0.661 | 0.648 | 0.670 | 3 % |
| predict | rbf20.arff | ht | 1 | river | 3 | 1.450 | 1.448 | 1.453 | 0 % |
| prequential | mixed.arff | ht | 1 | fugaxml | 5 | 0.096 | 0.095 | 0.097 | 2 % |
| prequential | mixed.arff | ht | 1 | capymoa | 3 | 0.554 | 0.500 | 0.767 | 48 % |
| prequential | mixed.arff | ht | 1 | river | 3 | 8.859 | 8.810 | 9.045 | 3 % |
| prequential | mixed.arff | nb | 1 | fugaxml | 5 | 0.069 | 0.049 | 0.085 | 52 % |
| prequential | mixed.arff | nb | 1 | capymoa | 3 | 0.441 | 0.417 | 0.459 | 9 % |
| prequential | mixed.arff | nb | 1 | river | 3 | 18.861 | 18.177 | 19.232 | 6 % |
| prequential | rbf20.arff | arf (100) | 1 | fugaxml | 5 | 25.950 | 25.673 | 26.237 | 2 % |
| prequential | rbf20.arff | arf (100) | 1 | capymoa | 3 | 134.654 | 133.961 | 134.766 | 1 % |
| prequential | rbf20.arff | arf (100) | 1 | river | 3 | 138.913 | 138.882 | 139.780 | 1 % |
| prequential | rbf20.arff | arf (100) | 4 | fugaxml | 5 | 7.239 | 7.008 | 7.321 | 4 % |
| prequential | rbf20.arff | arf (100) | 4 | capymoa | 3 | 77.342 | 77.340 | 78.149 | 1 % |
| prequential | rbf20.arff | ht | 1 | fugaxml | 5 | 0.159 | 0.157 | 0.161 | 2 % |
| prequential | rbf20.arff | ht | 1 | capymoa | 3 | 3.137 | 3.052 | 3.252 | 6 % |
| prequential | rbf20.arff | ht | 1 | river | 3 | 17.053 | 16.973 | 17.391 | 2 % |
| prequential | rbf20.arff | nb | 1 | fugaxml | 5 | 0.107 | 0.106 | 0.112 | 6 % |
| prequential | rbf20.arff | nb | 1 | capymoa | 3 | 2.382 | 2.338 | 2.479 | 6 % |
| prequential | rbf20.arff | nb | 1 | river | 3 | 24.320 | 23.951 | 24.744 | 3 % |
| prequential | rbf20.arff | ozabag (10) | 1 | fugaxml | 5 | 0.744 | 0.737 | 0.986 | 33 % |
| prequential | rbf20.arff | ozabag (10) | 1 | capymoa | 3 | 6.532 | 6.425 | 6.570 | 2 % |
| prequential | rbf20.arff | ozabag (10) | 1 | river | 3 | 91.529 | 90.458 | 91.564 | 1 % |
| prequential | sea.arff | arf (100) | 1 | fugaxml | 5 | 8.333 | 8.266 | 8.483 | 3 % |
| prequential | sea.arff | arf (100) | 1 | capymoa | 3 | 52.683 | 52.371 | 53.185 | 2 % |
| prequential | sea.arff | arf (100) | 1 | river | 3 | 69.487 | 69.409 | 69.803 | 1 % |
| prequential | sea.arff | arf (100) | 4 | fugaxml | 5 | 2.311 | 2.105 | 2.349 | 11 % |
| prequential | sea.arff | arf (100) | 4 | capymoa | 3 | 35.246 | 35.192 | 35.588 | 1 % |
| prequential | sea.arff | ht | 1 | fugaxml | 5 | 0.035 | 0.035 | 0.035 | 2 % |
| prequential | sea.arff | ht | 1 | capymoa | 3 | 1.385 | 1.328 | 1.466 | 10 % |
| prequential | sea.arff | ht | 1 | river | 3 | 4.493 | 4.374 | 4.632 | 6 % |
| prequential | sea.arff | nb | 1 | fugaxml | 5 | 0.024 | 0.024 | 0.025 | 6 % |
| prequential | sea.arff | nb | 1 | capymoa | 3 | 1.494 | 1.290 | 1.549 | 17 % |
| prequential | sea.arff | nb | 1 | river | 3 | 16.301 | 16.024 | 16.572 | 3 % |
| prequential | sea.arff | ozabag (10) | 1 | fugaxml | 5 | 0.162 | 0.159 | 0.165 | 4 % |
| prequential | sea.arff | ozabag (10) | 1 | capymoa | 3 | 0.969 | 0.926 | 1.398 | 49 % |
| prequential | sea.arff | ozabag (10) | 1 | river | 3 | 23.292 | 23.201 | 23.407 | 1 % |
| train | rbf20.arff | ht | 1 | fugaxml | 5 | 0.034 | 0.034 | 0.034 | 0 % |
| train | rbf20.arff | ht | 1 | capymoa | 3 | 0.250 | 0.241 | 0.394 | 61 % |
| train | rbf20.arff | ht | 1 | river | 3 | 2.506 | 2.310 | 2.667 | 14 % |

## CPU and memory used (prequential runs)

`CPU s` = user + system CPU time of every thread of the process (for CapyMOA that includes the JVM's JIT and garbage-collector threads) from the start of data reading to the end of the evaluation, median over repetitions; `wall s` is the matching elapsed time. `cores` = CPU s / wall s (average number of busy cores). `CPU µs/inst` = CPU s per instance. `× less CPU` / `× less RSS` = how many times less fugaxml uses. `peak RSS` = highest resident memory of the whole process (VmHWM; includes the interpreter, the loaded data set, the runtime and, for CapyMOA, its warm-up run and the JVM heap, whose size the JVM chooses from the machine's RAM). `RSS growth` = resident memory after a repetition minus before it (median; can be negative or 0 when memory freed by the previous repetition is reused). `process CPU s` = CPU of the whole process, all repetitions, start-up and warm-up included.

| dataset | model | threads | library | wall s | CPU s | cores | CPU µs/inst | × less CPU vs CapyMOA | × less CPU vs River | peak RSS MiB | × less RSS vs CapyMOA | × less RSS vs River | RSS growth MiB | model MiB | process CPU s |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | fugaxml | 0.207 | 0.207 | 1.00 | 1.03 | 9.9 | 44.5 | 51.4 | 12.1 | 4.7 | 0.0 | 0.2 | 0.7 |
| mixed.arff | ht | 1 | capymoa | 0.554 | 2.039 | 3.68 | 10.20 |  |  | 620.2 |  |  | 45.0 | – | 16.3 |
| mixed.arff | ht | 1 | river | 9.194 | 9.194 | 1.00 | 45.97 |  |  | 239.0 |  |  | 0.0 | 4.9 | 27.7 |
| mixed.arff | nb | 1 | fugaxml | 0.178 | 0.178 | 1.00 | 0.89 | 9.1 | 107.6 | 51.3 | 10.9 | 4.6 | 0.0 | 0.0 | 0.6 |
| mixed.arff | nb | 1 | capymoa | 0.441 | 1.616 | 3.66 | 8.08 |  |  | 560.3 |  |  | 2.0 | – | 12.7 |
| mixed.arff | nb | 1 | river | 19.208 | 19.206 | 1.00 | 96.03 |  |  | 235.0 |  |  | 0.0 | 0.1 | 57.2 |
| rbf20.arff | arf (100) | 1 | fugaxml | 26.378 | 26.374 | 1.00 | 263.74 | 6.0 | 5.3 | 135.0 | 8.7 | 2.1 | 0.0 | 52.3 | 130.3 |
| rbf20.arff | arf (100) | 1 | capymoa | 134.654 | 158.836 | 1.18 | 1,588.36 |  |  | 1,175.5 |  |  | 0.1 | – | 656.1 |
| rbf20.arff | arf (100) | 1 | river | 139.635 | 139.613 | 1.00 | 1,396.13 |  |  | 280.5 |  |  | 0.5 | 2.9 | 419.2 |
| rbf20.arff | arf (100) | 4 | fugaxml | 7.679 | 28.190 | 3.67 | 281.90 | 6.2 |  | 170.3 | 9.0 |  | 19.6 | 52.3 | 138.7 |
| rbf20.arff | arf (100) | 4 | capymoa | 77.342 | 175.385 | 2.27 | 1,753.85 |  |  | 1,535.4 |  |  | 29.2 | – | 729.0 |
| rbf20.arff | ht | 1 | fugaxml | 0.589 | 0.589 | 1.00 | 2.94 | 8.9 | 30.5 | 135.0 | 4.4 | 3.0 | 1.1 | 0.2 | 1.3 |
| rbf20.arff | ht | 1 | capymoa | 3.137 | 5.230 | 1.67 | 26.15 |  |  | 600.6 |  |  | 11.3 | – | 35.8 |
| rbf20.arff | ht | 1 | river | 17.954 | 17.953 | 1.00 | 89.76 |  |  | 411.5 |  |  | 0.0 | 8.1 | 53.1 |
| rbf20.arff | nb | 1 | fugaxml | 0.538 | 0.538 | 1.00 | 2.69 | 7.6 | 46.8 | 134.1 | 4.7 | 3.0 | 2.0 | 0.0 | 1.1 |
| rbf20.arff | nb | 1 | capymoa | 2.382 | 4.104 | 1.72 | 20.52 |  |  | 636.5 |  |  | 3.4 | – | 28.6 |
| rbf20.arff | nb | 1 | river | 25.198 | 25.196 | 1.00 | 125.98 |  |  | 406.4 |  |  | 0.0 | 0.3 | 74.6 |
| rbf20.arff | ozabag (10) | 1 | fugaxml | 1.172 | 1.172 | 1.00 | 11.72 | 7.5 | 78.7 | 135.0 | 4.3 | 2.3 | 0.4 | 0.9 | 4.6 |
| rbf20.arff | ozabag (10) | 1 | capymoa | 6.532 | 8.832 | 1.35 | 88.32 |  |  | 577.1 |  |  | 2.8 | – | 47.3 |
| rbf20.arff | ozabag (10) | 1 | river | 92.182 | 92.172 | 1.00 | 921.72 |  |  | 316.9 |  |  | 6.8 | 41.5 | 275.1 |
| sea.arff | arf (100) | 1 | fugaxml | 8.414 | 8.413 | 1.00 | 84.13 | 7.5 | 8.3 | 94.0 | 15.5 | 2.0 | 0.8 | 36.0 | 42.0 |
| sea.arff | arf (100) | 1 | capymoa | 52.683 | 63.502 | 1.21 | 635.02 |  |  | 1,456.6 |  |  | 10.0 | – | 271.8 |
| sea.arff | arf (100) | 1 | river | 69.667 | 69.657 | 1.00 | 696.57 |  |  | 188.3 |  |  | 1.0 | 16.5 | 209.6 |
| sea.arff | arf (100) | 4 | fugaxml | 2.394 | 8.670 | 3.62 | 86.70 | 9.0 |  | 152.1 | 11.9 |  | 1.0 | 36.0 | 42.7 |
| sea.arff | arf (100) | 4 | capymoa | 35.246 | 77.863 | 2.21 | 778.63 |  |  | 1,802.9 |  |  | 17.8 | – | 333.2 |
| sea.arff | ht | 1 | fugaxml | 0.117 | 0.117 | 1.00 | 0.59 | 24.2 | 40.6 | 46.5 | 16.0 | 4.3 | 0.0 | 0.1 | 0.4 |
| sea.arff | ht | 1 | capymoa | 1.385 | 2.835 | 2.05 | 14.17 |  |  | 741.3 |  |  | -4.1 | – | 21.4 |
| sea.arff | ht | 1 | river | 4.761 | 4.761 | 1.00 | 23.80 |  |  | 199.0 |  |  | 1.3 | 1.5 | 14.4 |
| sea.arff | nb | 1 | fugaxml | 0.106 | 0.106 | 1.00 | 0.53 | 26.0 | 156.5 | 46.6 | 16.7 | 4.3 | 0.0 | 0.0 | 0.3 |
| sea.arff | nb | 1 | capymoa | 1.494 | 2.758 | 1.85 | 13.79 |  |  | 779.3 |  |  | 6.6 | – | 18.7 |
| sea.arff | nb | 1 | river | 16.577 | 16.576 | 1.00 | 82.88 |  |  | 198.3 |  |  | 0.0 | 0.0 | 49.9 |
| sea.arff | ozabag (10) | 1 | fugaxml | 0.244 | 0.244 | 1.00 | 2.44 | 8.3 | 96.4 | 45.0 | 18.2 | 3.7 | 0.0 | 0.3 | 1.0 |
| sea.arff | ozabag (10) | 1 | capymoa | 0.969 | 2.029 | 2.09 | 20.29 |  |  | 817.4 |  |  | 101.8 | – | 18.1 |
| sea.arff | ozabag (10) | 1 | river | 23.500 | 23.498 | 1.00 | 234.98 |  |  | 167.1 |  |  | 0.5 | 8.7 | 70.9 |

## Accuracy over time (10 consecutive windows, first repetition)

| dataset | model | threads | library | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 | w9 | w10 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | fugaxml | 0.892 | 0.920 | 0.918 | 0.919 | 0.920 | 0.926 | 0.923 | 0.924 | 0.919 | 0.926 |
| mixed.arff | ht | 1 | capymoa | 0.880 | 0.899 | 0.899 | 0.903 | 0.909 | 0.916 | 0.914 | 0.913 | 0.912 | 0.917 |
| mixed.arff | ht | 1 | river | 0.865 | 0.902 | 0.910 | 0.912 | 0.911 | 0.920 | 0.919 | 0.915 | 0.915 | 0.922 |
| mixed.arff | nb | 1 | fugaxml | 0.780 | 0.783 | 0.781 | 0.786 | 0.778 | 0.785 | 0.785 | 0.785 | 0.780 | 0.789 |
| mixed.arff | nb | 1 | capymoa | 0.780 | 0.783 | 0.781 | 0.786 | 0.778 | 0.785 | 0.785 | 0.785 | 0.780 | 0.789 |
| mixed.arff | nb | 1 | river | 0.790 | 0.798 | 0.793 | 0.798 | 0.791 | 0.797 | 0.794 | 0.797 | 0.794 | 0.797 |
| rbf20.arff | arf | 1 | fugaxml | 0.973 | 0.999 | 1.000 | 1.000 | 1.000 | 0.970 | 1.000 | 1.000 | 1.000 | 1.000 |
| rbf20.arff | arf | 1 | capymoa | 0.944 | 0.997 | 0.998 | 0.998 | 0.998 | 0.949 | 0.998 | 0.998 | 0.999 | 0.998 |
| rbf20.arff | arf | 1 | river | 0.920 | 0.959 | 0.965 | 0.961 | 0.962 | 0.939 | 0.948 | 0.956 | 0.960 | 0.951 |
| rbf20.arff | arf | 4 | fugaxml | 0.973 | 0.999 | 1.000 | 1.000 | 1.000 | 0.970 | 1.000 | 1.000 | 1.000 | 1.000 |
| rbf20.arff | arf | 4 | capymoa | 0.944 | 0.997 | 0.998 | 0.998 | 0.998 | 0.949 | 0.998 | 0.998 | 0.999 | 0.998 |
| rbf20.arff | ht | 1 | fugaxml | 0.859 | 0.901 | 0.807 | 0.897 | 0.930 | 0.696 | 0.907 | 0.776 | 0.890 | 0.944 |
| rbf20.arff | ht | 1 | capymoa | 0.859 | 0.901 | 0.807 | 0.896 | 0.930 | 0.696 | 0.907 | 0.774 | 0.890 | 0.943 |
| rbf20.arff | ht | 1 | river | 0.856 | 0.879 | 0.802 | 0.890 | 0.921 | 0.686 | 0.902 | 0.771 | 0.875 | 0.924 |
| rbf20.arff | nb | 1 | fugaxml | 0.789 | 0.789 | 0.556 | 0.450 | 0.589 | 0.156 | 0.263 | 0.238 | 0.211 | 0.334 |
| rbf20.arff | nb | 1 | capymoa | 0.789 | 0.789 | 0.556 | 0.450 | 0.589 | 0.156 | 0.263 | 0.238 | 0.211 | 0.334 |
| rbf20.arff | nb | 1 | river | 0.789 | 0.789 | 0.556 | 0.450 | 0.589 | 0.156 | 0.263 | 0.238 | 0.211 | 0.334 |
| rbf20.arff | ozabag | 1 | fugaxml | 0.841 | 0.897 | 0.921 | 0.928 | 0.941 | 0.765 | 0.949 | 0.978 | 0.980 | 0.981 |
| rbf20.arff | ozabag | 1 | capymoa | 0.843 | 0.899 | 0.926 | 0.938 | 0.950 | 0.764 | 0.932 | 0.963 | 0.967 | 0.972 |
| rbf20.arff | ozabag | 1 | river | 0.831 | 0.899 | 0.920 | 0.928 | 0.945 | 0.792 | 0.957 | 0.980 | 0.981 | 0.981 |
| sea.arff | arf | 1 | fugaxml | 0.888 | 0.895 | 0.897 | 0.893 | 0.891 | 0.878 | 0.898 | 0.898 | 0.899 | 0.889 |
| sea.arff | arf | 1 | capymoa | 0.886 | 0.895 | 0.897 | 0.894 | 0.891 | 0.879 | 0.897 | 0.898 | 0.899 | 0.888 |
| sea.arff | arf | 1 | river | 0.887 | 0.894 | 0.896 | 0.894 | 0.890 | 0.876 | 0.898 | 0.897 | 0.897 | 0.889 |
| sea.arff | arf | 4 | fugaxml | 0.888 | 0.895 | 0.897 | 0.893 | 0.891 | 0.878 | 0.898 | 0.898 | 0.899 | 0.889 |
| sea.arff | arf | 4 | capymoa | 0.886 | 0.895 | 0.897 | 0.894 | 0.891 | 0.879 | 0.897 | 0.898 | 0.899 | 0.888 |
| sea.arff | ht | 1 | fugaxml | 0.869 | 0.889 | 0.863 | 0.864 | 0.877 | 0.792 | 0.825 | 0.819 | 0.824 | 0.851 |
| sea.arff | ht | 1 | capymoa | 0.868 | 0.889 | 0.862 | 0.864 | 0.877 | 0.792 | 0.825 | 0.819 | 0.824 | 0.851 |
| sea.arff | ht | 1 | river | 0.868 | 0.888 | 0.862 | 0.863 | 0.875 | 0.790 | 0.824 | 0.817 | 0.825 | 0.850 |
| sea.arff | nb | 1 | fugaxml | 0.877 | 0.881 | 0.846 | 0.835 | 0.841 | 0.830 | 0.844 | 0.817 | 0.795 | 0.801 |
| sea.arff | nb | 1 | capymoa | 0.877 | 0.881 | 0.846 | 0.835 | 0.841 | 0.830 | 0.844 | 0.817 | 0.795 | 0.801 |
| sea.arff | nb | 1 | river | 0.877 | 0.881 | 0.846 | 0.835 | 0.841 | 0.830 | 0.844 | 0.817 | 0.795 | 0.801 |
| sea.arff | ozabag | 1 | fugaxml | 0.865 | 0.880 | 0.888 | 0.888 | 0.885 | 0.841 | 0.861 | 0.876 | 0.885 | 0.882 |
| sea.arff | ozabag | 1 | capymoa | 0.861 | 0.881 | 0.888 | 0.888 | 0.886 | 0.840 | 0.857 | 0.873 | 0.888 | 0.882 |
| sea.arff | ozabag | 1 | river | 0.859 | 0.883 | 0.886 | 0.888 | 0.884 | 0.842 | 0.858 | 0.873 | 0.885 | 0.881 |

## Start-up and data reading

| library | import / runtime start s | read 200k×20 ARFF s | notes |
|---|---:|---:|---|
| fugaxml | 0.001 | 0.429 | `read_arff` parses the whole file into a float64 matrix |
| capymoa | 1.460 | 1.708 | import includes JVM start; MOA parses rows lazily, so the figure is a pass with the `NoChange` learner (best of 3) |
| river | 0.524 | 0.902 | ARFF parsed by fugaxml, then converted to one dict per row (River's input format) |

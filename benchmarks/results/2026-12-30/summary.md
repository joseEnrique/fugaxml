# fugaxml vs CapyMOA vs River

Generated 2026-12-30T13:07:54Z on `QEMU Virtual CPU version 2.5+` (16 vCPU, 7747 MiB RAM), Linux-6.1.0-54-amd64-x86_64-with-glibc2.36.
Versions: fugaxml 0.9.0, CapyMOA 0.15.1 (openjdk version "21.0.13.1" 2026-11-17 LTS), River 0.27.0, Python 3.11.2, NumPy 2.4.6, rustc 1.100.0 (0ef1bc386 2026-11-09).

Times are medians over the repetitions of a run (fugaxml 5, CapyMOA 3 after 1 discarded JVM warm-up run, River 3). `inst/s` = instances / seconds. The `×` columns say how many times faster fugaxml is. CapyMOA's seconds include parsing the ARFF file (MOA reads it lazily inside the loop) while fugaxml's `seconds` do not, so the fair comparison is `× CapyMOA (end-to-end)`: fugaxml's file reading plus evaluation against CapyMOA's seconds. `loop only` ignores fugaxml's reading time. Accuracy and macro-F1 are computed by the same Python function from each library's stored predictions (mean over repetitions; ensembles use a different seed per repetition).

## Prequential evaluation (predict, score, train per instance)

| dataset | model | threads | library | instances | seconds | inst/s | end-to-end s | × CapyMOA (end-to-end) | × CapyMOA (loop only) | × River | accuracy | macro-F1 | peak RSS MiB | model MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | fugaxml | 200,000 | 0.099 | 2,024,238 | 0.214 | 2.5 | 5.4 | 102.1 | 0.9190 | 0.9146 | 53.0 | 0.2 |
| mixed.arff | ht | 1 | capymoa | 200,000 | 0.537 | 372,549 | 0.537 |  |  |  | 0.9062 | 0.9024 | 607.7 | – |
| mixed.arff | ht | 1 | river | 200,000 | 10.086 | 19,829 | 10.465 |  |  |  | 0.9090 | 0.9044 | 241.0 | 4.9 |
| mixed.arff | nb | 1 | fugaxml | 200,000 | 0.052 | 3,868,145 | 0.172 | 2.7 | 9.0 | 315.8 | 0.7831 | 0.7779 | 53.0 | 0.0 |
| mixed.arff | nb | 1 | capymoa | 200,000 | 0.463 | 432,128 | 0.463 |  |  |  | 0.7831 | 0.7779 | 584.6 | – |
| mixed.arff | nb | 1 | river | 200,000 | 16.329 | 12,248 | 16.702 |  |  |  | 0.7951 | 0.7861 | 237.0 | 0.1 |
| rbf20.arff | arf (100) | 1 | fugaxml | 100,000 | 23.805 | 4,201 | 24.219 | 4.7 | 4.8 | 5.1 | 0.9938 | 0.9939 | 134.3 | 52.3 |
| rbf20.arff | arf (100) | 1 | capymoa | 100,000 | 114.458 | 874 | 114.458 |  |  |  | 0.9878 | 0.9877 | 1,193.0 | – |
| rbf20.arff | arf (100) | 1 | river | 100,000 | 120.902 | 827 | 121.522 |  |  |  | 0.9517 | 0.9515 | 278.9 | 2.9 |
| rbf20.arff | arf (100) | 4 | fugaxml | 100,000 | 6.510 | 15,361 | 6.919 | 9.4 | 10.0 |  | 0.9938 | 0.9939 | 171.1 | 52.3 |
| rbf20.arff | arf (100) | 4 | capymoa | 100,000 | 65.115 | 1,536 | 65.115 |  |  |  | 0.9878 | 0.9877 | 1,598.5 | – |
| rbf20.arff | ht | 1 | fugaxml | 200,000 | 0.161 | 1,244,736 | 0.591 | 5.1 | 18.7 | 108.6 | 0.8607 | 0.8599 | 135.0 | 0.2 |
| rbf20.arff | ht | 1 | capymoa | 200,000 | 3.002 | 66,625 | 3.002 |  |  |  | 0.8603 | 0.8595 | 592.1 | – |
| rbf20.arff | ht | 1 | river | 200,000 | 17.448 | 11,462 | 18.385 |  |  |  | 0.8508 | 0.8502 | 412.4 | 8.1 |
| rbf20.arff | nb | 1 | fugaxml | 200,000 | 0.112 | 1,790,468 | 0.561 | 4.1 | 20.6 | 199.3 | 0.4375 | 0.4235 | 134.2 | 0.0 |
| rbf20.arff | nb | 1 | capymoa | 200,000 | 2.305 | 86,752 | 2.305 |  |  |  | 0.4375 | 0.4235 | 600.7 | – |
| rbf20.arff | nb | 1 | river | 200,000 | 22.258 | 8,986 | 23.151 |  |  |  | 0.4375 | 0.4235 | 406.9 | 0.3 |
| rbf20.arff | ozabag (10) | 1 | fugaxml | 100,000 | 0.769 | 130,038 | 1.206 | 5.3 | 8.3 | 128.0 | 0.9183 | 0.9196 | 135.0 | 0.9 |
| rbf20.arff | ozabag (10) | 1 | capymoa | 100,000 | 6.361 | 15,720 | 6.361 |  |  |  | 0.9186 | 0.9196 | 599.5 | – |
| rbf20.arff | ozabag (10) | 1 | river | 100,000 | 98.399 | 1,016 | 99.114 |  |  |  | 0.9212 | 0.9226 | 317.1 | 41.5 |
| sea.arff | arf (100) | 1 | fugaxml | 100,000 | 6.418 | 15,581 | 6.496 | 7.0 | 7.1 | 8.8 | 0.8925 | 0.8852 | 94.6 | 36.0 |
| sea.arff | arf (100) | 1 | capymoa | 100,000 | 45.536 | 2,196 | 45.536 |  |  |  | 0.8922 | 0.8848 | 1,388.3 | – |
| sea.arff | arf (100) | 1 | river | 100,000 | 56.438 | 1,772 | 56.606 |  |  |  | 0.8920 | 0.8846 | 190.1 | 16.5 |
| sea.arff | arf (100) | 4 | fugaxml | 100,000 | 1.898 | 52,695 | 1.978 | 14.9 | 15.6 |  | 0.8925 | 0.8852 | 153.2 | 36.0 |
| sea.arff | arf (100) | 4 | capymoa | 100,000 | 29.512 | 3,388 | 29.512 |  |  |  | 0.8922 | 0.8848 | 1,789.4 | – |
| sea.arff | ht | 1 | fugaxml | 200,000 | 0.036 | 5,546,082 | 0.121 | 16.4 | 54.9 | 124.4 | 0.8473 | 0.8353 | 44.8 | 0.1 |
| sea.arff | ht | 1 | capymoa | 200,000 | 1.980 | 101,024 | 1.980 |  |  |  | 0.8472 | 0.8351 | 886.8 | – |
| sea.arff | ht | 1 | river | 200,000 | 4.485 | 44,594 | 4.780 |  |  |  | 0.8462 | 0.8341 | 201.2 | 1.5 |
| sea.arff | nb | 1 | fugaxml | 200,000 | 0.025 | 7,944,857 | 0.115 | 14.1 | 64.5 | 619.3 | 0.8368 | 0.8201 | 46.5 | 0.0 |
| sea.arff | nb | 1 | capymoa | 200,000 | 1.625 | 123,083 | 1.625 |  |  |  | 0.8368 | 0.8201 | 791.9 | – |
| sea.arff | nb | 1 | river | 200,000 | 15.589 | 12,830 | 15.881 |  |  |  | 0.8368 | 0.8201 | 197.2 | 0.0 |
| sea.arff | ozabag (10) | 1 | fugaxml | 100,000 | 0.212 | 472,736 | 0.315 | 2.8 | 4.2 | 93.9 | 0.8754 | 0.8656 | 46.5 | 0.3 |
| sea.arff | ozabag (10) | 1 | capymoa | 100,000 | 0.891 | 112,177 | 0.891 |  |  |  | 0.8751 | 0.8653 | 899.7 | – |
| sea.arff | ozabag (10) | 1 | river | 100,000 | 19.869 | 5,033 | 20.039 |  |  |  | 0.8736 | 0.8635 | 167.3 | 8.7 |

## Training only

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | ht | fugaxml | 50,000 | 0.034 | 1,453,038 | 8.4 | 65.6 |
| rbf20.arff | ht | capymoa | 50,000 | 0.287 | 173,998 |  |  |
| rbf20.arff | ht | river | 50,000 | 2.259 | 22,138 |  |  |

## Prediction only (model trained on the same rows first)

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | ht | fugaxml | 50,000 | 0.021 | 2,383,517 | 30.3 | 67.6 |
| rbf20.arff | ht | capymoa | 50,000 | 0.636 | 78,588 |  |  |
| rbf20.arff | ht | river | 50,000 | 1.418 | 35,269 |  |  |

## Per-sample latency, predict + learn through each library's single-sample Python API

| dataset | model | library | instances | p50 µs | p95 µs | p99 µs | max µs |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | arf (100) | fugaxml | 5,000 | 325.75 | 435.09 | 480.17 | 1,053 |
| rbf20.arff | arf (100) | capymoa | 5,000 | 1,453.55 | 2,333.27 | 3,650.72 | 51,739 |
| rbf20.arff | arf (100) | river | 5,000 | 1,184.83 | 1,409.22 | 1,544.41 | 2,252 |
| rbf20.arff | ht | fugaxml | 20,000 | 1.18 | 1.21 | 1.25 | 42 |
| rbf20.arff | ht | capymoa | 20,000 | 13.60 | 19.25 | 29.96 | 4,890 |
| rbf20.arff | ht | river | 20,000 | 69.07 | 73.12 | 79.69 | 1,060 |

## Blocks with immediate learning (predict 256 rows, then learn those 256)

fugaxml uses its batch calls (`predict(X)`, `learn(X, y)`); CapyMOA and River have none for these models and are called row by row from Python inside each block, so their figures include the cost of those calls. The last 4 blocks of a delayed run are never learned.

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River | accuracy | macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rbf20.arff | arf (100) | fugaxml | 20,000 | 6.225 | 3,213 | 4.2 | 3.8 | 0.9788 | 0.9788 |
| rbf20.arff | arf (100) | capymoa | 20,000 | 26.230 | 762 |  |  | 0.9660 | 0.9654 |
| rbf20.arff | arf (100) | river | 20,000 | 23.820 | 840 |  |  | 0.9374 | 0.9378 |
| rbf20.arff | ht | fugaxml | 100,000 | 0.109 | 920,727 | 12.3 | 65.4 | 0.8759 | 0.8761 |
| rbf20.arff | ht | capymoa | 100,000 | 1.333 | 75,008 |  |  | 0.8758 | 0.8760 |
| rbf20.arff | ht | river | 100,000 | 7.107 | 14,070 |  |  | 0.8667 | 0.8665 |
| sea.arff | ht | fugaxml | 100,000 | 0.022 | 4,600,894 | 36.9 | 81.7 | 0.8719 | 0.8618 |
| sea.arff | ht | capymoa | 100,000 | 0.801 | 124,818 |  |  | 0.8719 | 0.8618 |
| sea.arff | ht | river | 100,000 | 1.776 | 56,295 |  |  | 0.8711 | 0.8611 |

## Blocks with delayed feedback (predict 256 rows; learn the block predicted 4 blocks, 1,024 rows, earlier)

fugaxml uses its batch calls (`predict(X)`, `learn(X, y)`); CapyMOA and River have none for these models and are called row by row from Python inside each block, so their figures include the cost of those calls. The last 4 blocks of a delayed run are never learned.

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River | accuracy | macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rbf20.arff | arf (100) | fugaxml | 20,000 | 6.040 | 3,311 | 4.2 | 3.7 | 0.9377 | 0.9398 |
| rbf20.arff | arf (100) | capymoa | 20,000 | 25.148 | 795 |  |  | 0.9243 | 0.9258 |
| rbf20.arff | arf (100) | river | 20,000 | 22.625 | 884 |  |  | 0.8979 | 0.8995 |
| rbf20.arff | ht | fugaxml | 100,000 | 0.109 | 920,151 | 12.5 | 66.1 | 0.8612 | 0.8613 |
| rbf20.arff | ht | capymoa | 100,000 | 1.362 | 73,407 |  |  | 0.8613 | 0.8614 |
| rbf20.arff | ht | river | 100,000 | 7.186 | 13,916 |  |  | 0.8518 | 0.8513 |
| sea.arff | ht | fugaxml | 100,000 | 0.021 | 4,736,056 | 37.5 | 81.5 | 0.8692 | 0.8586 |
| sea.arff | ht | capymoa | 100,000 | 0.791 | 126,401 |  |  | 0.8690 | 0.8584 |
| sea.arff | ht | river | 100,000 | 1.720 | 58,133 |  |  | 0.8684 | 0.8577 |

## Spread of the repetitions

Seconds of each run over its repetitions: median, lowest, highest, and (highest - lowest) / median. Ensembles use seed 1, 2, ... in successive repetitions; the other models have no random numbers. Every run is a fresh process with one BLAS thread; `threads` is the thread budget given to the model.

| mode | dataset | model | threads | library | repetitions | median s | min s | max s | spread |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| blocks | rbf20.arff | arf (100) | 1 | fugaxml | 5 | 6.225 | 6.168 | 6.317 | 2 % |
| blocks | rbf20.arff | arf (100) | 1 | capymoa | 3 | 26.230 | 25.958 | 26.537 | 2 % |
| blocks | rbf20.arff | arf (100) | 1 | river | 3 | 23.820 | 23.783 | 23.924 | 1 % |
| blocks | rbf20.arff | ht | 1 | fugaxml | 5 | 0.109 | 0.108 | 0.109 | 1 % |
| blocks | rbf20.arff | ht | 1 | capymoa | 3 | 1.333 | 1.319 | 1.417 | 7 % |
| blocks | rbf20.arff | ht | 1 | river | 3 | 7.107 | 7.104 | 7.110 | 0 % |
| blocks | sea.arff | ht | 1 | fugaxml | 5 | 0.022 | 0.021 | 0.022 | 3 % |
| blocks | sea.arff | ht | 1 | capymoa | 3 | 0.801 | 0.800 | 0.834 | 4 % |
| blocks | sea.arff | ht | 1 | river | 3 | 1.776 | 1.768 | 1.798 | 2 % |
| delayed | rbf20.arff | arf (100) | 1 | fugaxml | 5 | 6.040 | 6.016 | 6.112 | 2 % |
| delayed | rbf20.arff | arf (100) | 1 | capymoa | 3 | 25.148 | 25.067 | 25.353 | 1 % |
| delayed | rbf20.arff | arf (100) | 1 | river | 3 | 22.625 | 22.607 | 22.673 | 0 % |
| delayed | rbf20.arff | ht | 1 | fugaxml | 5 | 0.109 | 0.108 | 0.110 | 1 % |
| delayed | rbf20.arff | ht | 1 | capymoa | 3 | 1.362 | 1.327 | 1.463 | 10 % |
| delayed | rbf20.arff | ht | 1 | river | 3 | 7.186 | 7.150 | 7.210 | 1 % |
| delayed | sea.arff | ht | 1 | fugaxml | 5 | 0.021 | 0.021 | 0.021 | 2 % |
| delayed | sea.arff | ht | 1 | capymoa | 3 | 0.791 | 0.753 | 0.865 | 14 % |
| delayed | sea.arff | ht | 1 | river | 3 | 1.720 | 1.714 | 1.763 | 3 % |
| latency | rbf20.arff | arf (100) | 1 | fugaxml | 5 | 1.636 | 1.620 | 1.651 | 2 % |
| latency | rbf20.arff | arf (100) | 1 | capymoa | 3 | 8.625 | 8.567 | 9.243 | 8 % |
| latency | rbf20.arff | arf (100) | 1 | river | 3 | 5.960 | 5.958 | 5.974 | 0 % |
| latency | rbf20.arff | ht | 1 | fugaxml | 5 | 0.031 | 0.031 | 0.031 | 1 % |
| latency | rbf20.arff | ht | 1 | capymoa | 3 | 0.315 | 0.285 | 0.327 | 13 % |
| latency | rbf20.arff | ht | 1 | river | 3 | 1.483 | 1.471 | 1.490 | 1 % |
| predict | rbf20.arff | ht | 1 | fugaxml | 5 | 0.021 | 0.021 | 0.021 | 2 % |
| predict | rbf20.arff | ht | 1 | capymoa | 3 | 0.636 | 0.631 | 0.647 | 3 % |
| predict | rbf20.arff | ht | 1 | river | 3 | 1.418 | 1.417 | 1.421 | 0 % |
| prequential | mixed.arff | ht | 1 | fugaxml | 5 | 0.099 | 0.099 | 0.099 | 1 % |
| prequential | mixed.arff | ht | 1 | capymoa | 3 | 0.537 | 0.520 | 0.639 | 22 % |
| prequential | mixed.arff | ht | 1 | river | 3 | 10.086 | 9.798 | 10.205 | 4 % |
| prequential | mixed.arff | nb | 1 | fugaxml | 5 | 0.052 | 0.051 | 0.052 | 2 % |
| prequential | mixed.arff | nb | 1 | capymoa | 3 | 0.463 | 0.432 | 0.463 | 7 % |
| prequential | mixed.arff | nb | 1 | river | 3 | 16.329 | 16.155 | 16.499 | 2 % |
| prequential | rbf20.arff | arf (100) | 1 | fugaxml | 5 | 23.805 | 23.623 | 24.086 | 2 % |
| prequential | rbf20.arff | arf (100) | 1 | capymoa | 3 | 114.458 | 114.396 | 115.299 | 1 % |
| prequential | rbf20.arff | arf (100) | 1 | river | 3 | 120.902 | 120.856 | 121.507 | 1 % |
| prequential | rbf20.arff | arf (100) | 4 | fugaxml | 5 | 6.510 | 6.486 | 6.562 | 1 % |
| prequential | rbf20.arff | arf (100) | 4 | capymoa | 3 | 65.115 | 64.893 | 65.139 | 0 % |
| prequential | rbf20.arff | ht | 1 | fugaxml | 5 | 0.161 | 0.161 | 0.161 | 0 % |
| prequential | rbf20.arff | ht | 1 | capymoa | 3 | 3.002 | 3.002 | 3.037 | 1 % |
| prequential | rbf20.arff | ht | 1 | river | 3 | 17.448 | 16.879 | 17.914 | 6 % |
| prequential | rbf20.arff | nb | 1 | fugaxml | 5 | 0.112 | 0.112 | 0.112 | 0 % |
| prequential | rbf20.arff | nb | 1 | capymoa | 3 | 2.305 | 2.282 | 2.329 | 2 % |
| prequential | rbf20.arff | nb | 1 | river | 3 | 22.258 | 21.596 | 22.291 | 3 % |
| prequential | rbf20.arff | ozabag (10) | 1 | fugaxml | 5 | 0.769 | 0.768 | 0.771 | 0 % |
| prequential | rbf20.arff | ozabag (10) | 1 | capymoa | 3 | 6.361 | 6.354 | 6.416 | 1 % |
| prequential | rbf20.arff | ozabag (10) | 1 | river | 3 | 98.399 | 83.258 | 101.967 | 19 % |
| prequential | sea.arff | arf (100) | 1 | fugaxml | 5 | 6.418 | 6.391 | 6.486 | 1 % |
| prequential | sea.arff | arf (100) | 1 | capymoa | 3 | 45.536 | 45.218 | 45.938 | 2 % |
| prequential | sea.arff | arf (100) | 1 | river | 3 | 56.438 | 56.374 | 56.666 | 1 % |
| prequential | sea.arff | arf (100) | 4 | fugaxml | 5 | 1.898 | 1.869 | 1.911 | 2 % |
| prequential | sea.arff | arf (100) | 4 | capymoa | 3 | 29.512 | 29.453 | 29.652 | 1 % |
| prequential | sea.arff | ht | 1 | fugaxml | 5 | 0.036 | 0.036 | 0.036 | 1 % |
| prequential | sea.arff | ht | 1 | capymoa | 3 | 1.980 | 1.875 | 2.014 | 7 % |
| prequential | sea.arff | ht | 1 | river | 3 | 4.485 | 4.471 | 4.569 | 2 % |
| prequential | sea.arff | nb | 1 | fugaxml | 5 | 0.025 | 0.025 | 0.025 | 1 % |
| prequential | sea.arff | nb | 1 | capymoa | 3 | 1.625 | 1.552 | 1.692 | 9 % |
| prequential | sea.arff | nb | 1 | river | 3 | 15.589 | 15.572 | 15.602 | 0 % |
| prequential | sea.arff | ozabag (10) | 1 | fugaxml | 5 | 0.212 | 0.209 | 0.219 | 5 % |
| prequential | sea.arff | ozabag (10) | 1 | capymoa | 3 | 0.891 | 0.854 | 0.939 | 9 % |
| prequential | sea.arff | ozabag (10) | 1 | river | 3 | 19.869 | 19.331 | 20.341 | 5 % |
| train | rbf20.arff | ht | 1 | fugaxml | 5 | 0.034 | 0.034 | 0.035 | 1 % |
| train | rbf20.arff | ht | 1 | capymoa | 3 | 0.287 | 0.227 | 0.360 | 46 % |
| train | rbf20.arff | ht | 1 | river | 3 | 2.259 | 2.237 | 2.266 | 1 % |

## CPU and memory used (prequential runs)

`CPU s` = user + system CPU time of every thread of the process (for CapyMOA that includes the JVM's JIT and garbage-collector threads) from the start of data reading to the end of the evaluation, median over repetitions; `wall s` is the matching elapsed time. `cores` = CPU s / wall s (average number of busy cores). `CPU µs/inst` = CPU s per instance. `× less CPU` / `× less RSS` = how many times less fugaxml uses. `peak RSS` = highest resident memory of the whole process (VmHWM; includes the interpreter, the loaded data set, the runtime and, for CapyMOA, its warm-up run and the JVM heap, whose size the JVM chooses from the machine's RAM). `RSS growth` = resident memory after a repetition minus before it (median; can be negative or 0 when memory freed by the previous repetition is reused). `process CPU s` = CPU of the whole process, all repetitions, start-up and warm-up included.

| dataset | model | threads | library | wall s | CPU s | cores | CPU µs/inst | × less CPU vs CapyMOA | × less CPU vs River | peak RSS MiB | × less RSS vs CapyMOA | × less RSS vs River | RSS growth MiB | model MiB | process CPU s |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | fugaxml | 0.214 | 0.214 | 1.00 | 1.07 | 8.4 | 48.9 | 53.0 | 11.5 | 4.5 | 0.0 | 0.2 | 0.7 |
| mixed.arff | ht | 1 | capymoa | 0.537 | 1.802 | 3.36 | 9.01 |  |  | 607.7 |  |  | 36.2 | – | 18.0 |
| mixed.arff | ht | 1 | river | 10.465 | 10.463 | 1.00 | 52.32 |  |  | 241.0 |  |  | 0.4 | 4.9 | 31.3 |
| mixed.arff | nb | 1 | fugaxml | 0.172 | 0.169 | 0.98 | 0.84 | 9.4 | 98.9 | 53.0 | 11.0 | 4.5 | 0.0 | 0.0 | 0.5 |
| mixed.arff | nb | 1 | capymoa | 0.463 | 1.582 | 3.42 | 7.91 |  |  | 584.6 |  |  | 2.9 | – | 13.9 |
| mixed.arff | nb | 1 | river | 16.702 | 16.699 | 1.00 | 83.49 |  |  | 237.0 |  |  | 0.0 | 0.1 | 50.1 |
| rbf20.arff | arf (100) | 1 | fugaxml | 24.219 | 24.218 | 1.00 | 242.18 | 5.7 | 5.0 | 134.3 | 8.9 | 2.1 | 0.3 | 52.3 | 119.7 |
| rbf20.arff | arf (100) | 1 | capymoa | 114.458 | 137.452 | 1.20 | 1,374.52 |  |  | 1,193.0 |  |  | 1.8 | – | 571.2 |
| rbf20.arff | arf (100) | 1 | river | 121.522 | 121.512 | 1.00 | 1,215.12 |  |  | 278.9 |  |  | 0.5 | 2.9 | 364.5 |
| rbf20.arff | arf (100) | 4 | fugaxml | 6.919 | 25.486 | 3.68 | 254.86 | 6.0 |  | 171.1 | 9.3 |  | 6.9 | 52.3 | 126.0 |
| rbf20.arff | arf (100) | 4 | capymoa | 65.115 | 153.712 | 2.36 | 1,537.12 |  |  | 1,598.5 |  |  | 25.8 | – | 637.2 |
| rbf20.arff | ht | 1 | fugaxml | 0.591 | 0.592 | 1.00 | 2.96 | 8.4 | 31.1 | 135.0 | 4.4 | 3.1 | 1.1 | 0.2 | 1.4 |
| rbf20.arff | ht | 1 | capymoa | 3.002 | 4.964 | 1.65 | 24.82 |  |  | 592.1 |  |  | 5.8 | – | 35.0 |
| rbf20.arff | ht | 1 | river | 18.385 | 18.384 | 1.00 | 91.92 |  |  | 412.4 |  |  | 0.0 | 8.1 | 54.0 |
| rbf20.arff | nb | 1 | fugaxml | 0.561 | 0.543 | 0.97 | 2.72 | 7.5 | 42.6 | 134.2 | 4.5 | 3.0 | 1.9 | 0.0 | 1.1 |
| rbf20.arff | nb | 1 | capymoa | 2.305 | 4.074 | 1.77 | 20.37 |  |  | 600.7 |  |  | 45.1 | – | 28.4 |
| rbf20.arff | nb | 1 | river | 23.151 | 23.149 | 1.00 | 115.74 |  |  | 406.9 |  |  | 0.3 | 0.3 | 67.8 |
| rbf20.arff | ozabag (10) | 1 | fugaxml | 1.206 | 1.206 | 1.00 | 12.06 | 7.7 | 81.8 | 135.0 | 4.4 | 2.3 | 0.4 | 0.9 | 4.4 |
| rbf20.arff | ozabag (10) | 1 | capymoa | 6.361 | 9.231 | 1.45 | 92.31 |  |  | 599.5 |  |  | 7.6 | – | 48.8 |
| rbf20.arff | ozabag (10) | 1 | river | 99.114 | 98.658 | 1.00 | 986.58 |  |  | 317.1 |  |  | 6.6 | 41.5 | 285.0 |
| sea.arff | arf (100) | 1 | fugaxml | 6.496 | 6.495 | 1.00 | 64.95 | 8.5 | 8.7 | 94.6 | 14.7 | 2.0 | 1.0 | 36.0 | 32.4 |
| sea.arff | arf (100) | 1 | capymoa | 45.536 | 55.502 | 1.22 | 555.02 |  |  | 1,388.3 |  |  | 0.0 | – | 235.9 |
| sea.arff | arf (100) | 1 | river | 56.606 | 56.600 | 1.00 | 566.00 |  |  | 190.1 |  |  | 1.0 | 16.5 | 170.3 |
| sea.arff | arf (100) | 4 | fugaxml | 1.978 | 7.177 | 3.63 | 71.77 | 9.5 |  | 153.2 | 11.7 |  | 3.0 | 36.0 | 35.9 |
| sea.arff | arf (100) | 4 | capymoa | 29.512 | 68.390 | 2.32 | 683.90 |  |  | 1,789.4 |  |  | 31.3 | – | 292.4 |
| sea.arff | ht | 1 | fugaxml | 0.121 | 0.121 | 1.00 | 0.60 | 26.1 | 39.5 | 44.8 | 19.8 | 4.5 | 0.3 | 0.1 | 0.4 |
| sea.arff | ht | 1 | capymoa | 1.980 | 3.160 | 1.60 | 15.80 |  |  | 886.8 |  |  | 0.0 | – | 24.1 |
| sea.arff | ht | 1 | river | 4.780 | 4.780 | 1.00 | 23.90 |  |  | 201.2 |  |  | 1.3 | 1.5 | 14.5 |
| sea.arff | nb | 1 | fugaxml | 0.115 | 0.112 | 0.97 | 0.56 | 25.3 | 141.5 | 46.5 | 17.0 | 4.2 | 0.0 | 0.0 | 0.3 |
| sea.arff | nb | 1 | capymoa | 1.625 | 2.835 | 1.74 | 14.17 |  |  | 791.9 |  |  | 4.7 | – | 20.7 |
| sea.arff | nb | 1 | river | 15.881 | 15.880 | 1.00 | 79.40 |  |  | 197.2 |  |  | 0.0 | 0.0 | 47.7 |
| sea.arff | ozabag (10) | 1 | fugaxml | 0.315 | 0.313 | 1.00 | 3.13 | 6.0 | 64.0 | 46.5 | 19.4 | 3.6 | 0.0 | 0.3 | 1.3 |
| sea.arff | ozabag (10) | 1 | capymoa | 0.891 | 1.891 | 2.12 | 18.91 |  |  | 899.7 |  |  | 66.2 | – | 16.8 |
| sea.arff | ozabag (10) | 1 | river | 20.039 | 20.038 | 1.00 | 200.38 |  |  | 167.3 |  |  | 0.5 | 8.7 | 60.3 |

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
| fugaxml | 0.001 | 0.431 | `read_arff` parses the whole file into a float64 matrix |
| capymoa | 1.641 | 1.722 | import includes JVM start; MOA parses rows lazily, so the figure is a pass with the `NoChange` learner (best of 3) |
| river | 0.606 | 0.937 | ARFF parsed by fugaxml, then converted to one dict per row (River's input format) |

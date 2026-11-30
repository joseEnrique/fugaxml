# rustystream vs CapyMOA vs River

Generated 2026-11-27T23:44:59Z on `QEMU Virtual CPU version 2.5+` (16 vCPU, 7747 MiB RAM), Linux-6.1.0-54-amd64-x86_64-with-glibc2.36.
Versions: rustystream 0.1.0, CapyMOA 0.15.1 (openjdk version "21.0.13.1" 2026-11-17 LTS), River 0.27.0, Python 3.11.2, NumPy 2.4.6, rustc 1.100.0 (0ef1bc386 2026-11-09).

Times are medians over the repetitions of a run (rustystream 5, CapyMOA 3 after 1 discarded JVM warm-up run, River 1). `inst/s` = instances / seconds. The `×` columns say how many times faster rustystream is. CapyMOA's seconds include parsing the ARFF file (MOA reads it lazily inside the loop) while rustystream's `seconds` do not, so the fair comparison is `× CapyMOA (end-to-end)`: rustystream's file reading plus evaluation against CapyMOA's seconds. `loop only` ignores rustystream's reading time. Accuracy and macro-F1 are computed by the same Python function from each library's stored predictions (mean over repetitions; ensembles use a different seed per repetition). `rustystream-moa` is rustystream with its MOA-compatibility switches on (see docs/DECISIONS.md); it exists to check predictive equivalence, its speed is the same as the default mode.

## Prequential evaluation (predict, score, train per instance)

| dataset | model | threads | library | instances | seconds | inst/s | end-to-end s | × CapyMOA (end-to-end) | × CapyMOA (loop only) | × River | accuracy | macro-F1 | peak RSS MiB | model MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf (100) | 1 | rustystream | 50,000 | 12.098 | 4,133 | 12.480 |  |  | 79.0 | 0.6484 | 0.5972 | 2,698.2 | 1,822.6 |
| airlines.arff | arf (100) | 1 | rustystream-moa | 50,000 | 11.692 | 4,276 | 12.069 |  |  |  | 0.6613 | 0.6015 | 2,472.1 | 1,522.7 |
| airlines.arff | arf (100) | 1 | river | 50,000 | 956.078 | 52 | 956.558 |  |  |  | 0.6527 | 0.5966 | 5,525.8 | 2,788.8 |
| airlines.arff | arf (100) | 4 | rustystream | 50,000 | 4.301 | 11,625 | 4.676 |  |  |  | 0.6484 | 0.5972 | 5,133.8 | 1,822.6 |
| airlines.arff | ht | 1 | rustystream | 539,383 | 0.215 | 2,504,082 | 0.587 | 13.7 | 37.2 | 93.3 | 0.6492 | 0.6156 | 110.1 | 30.6 |
| airlines.arff | ht | 1 | rustystream-moa | 539,383 | 0.217 | 2,481,413 | 0.588 |  |  |  | 0.6488 | 0.6150 | 109.1 | 30.6 |
| airlines.arff | ht | 1 | capymoa | 539,383 | 8.019 | 67,263 | 8.019 |  |  |  | 0.6508 | 0.6210 | 1,482.7 | – |
| airlines.arff | ht | 1 | river | 539,383 | 20.106 | 26,827 | 21.170 |  |  |  | 0.6388 | 0.6020 | 553.4 | 74.2 |
| airlines.arff | nb | 1 | rustystream | 539,383 | 0.112 | 4,825,938 | 0.490 | 15.9 | 69.7 | 397.3 | 0.6456 | 0.6138 | 79.1 | 0.0 |
| airlines.arff | nb | 1 | capymoa | 539,383 | 7.794 | 69,204 | 7.794 |  |  |  | 0.6455 | 0.6138 | 959.6 | – |
| airlines.arff | nb | 1 | river | 539,383 | 44.410 | 12,146 | 45.529 |  |  |  | 0.6067 | 0.5412 | 485.4 | 0.0 |
| airlines.arff | ozabag (10) | 1 | rustystream | 100,000 | 0.795 | 125,733 | 1.192 | 5.3 | 7.9 | 47.6 | 0.6643 | 0.5961 | 313.3 | 247.6 |
| airlines.arff | ozabag (10) | 1 | rustystream-moa | 100,000 | 0.650 | 153,843 | 1.034 |  |  |  | 0.6643 | 0.5961 | 314.2 | 247.6 |
| airlines.arff | ozabag (10) | 1 | capymoa | 100,000 | 6.271 | 15,946 | 6.271 |  |  |  | 0.6641 | 0.6009 | 1,523.4 | – |
| airlines.arff | ozabag (10) | 1 | river | 100,000 | 37.874 | 2,640 | 38.417 |  |  |  | 0.6432 | 0.5750 | 919.9 | 536.8 |
| covtype.arff | arf (100) | 1 | rustystream | 50,000 | 15.863 | 3,152 | 16.936 | 6.1 | 6.5 | 67.5 | 0.9217 | 0.8695 | 341.6 | 56.3 |
| covtype.arff | arf (100) | 1 | rustystream-moa | 50,000 | 14.853 | 3,366 | 15.919 |  |  |  | 0.9121 | 0.8486 | 341.7 | 54.2 |
| covtype.arff | arf (100) | 1 | capymoa | 50,000 | 103.893 | 481 | 103.893 |  |  |  | 0.9150 | 0.8583 | 1,439.1 | – |
| covtype.arff | arf (100) | 1 | river | 50,000 | 1,070.486 | 47 | 1,071.792 |  |  |  | 0.9096 | 0.8425 | 734.3 | 58.3 |
| covtype.arff | arf (100) | 4 | rustystream | 50,000 | 4.351 | 11,491 | 5.429 | 10.9 | 13.6 |  | 0.9217 | 0.8695 | 401.1 | 56.3 |
| covtype.arff | arf (100) | 4 | capymoa | 50,000 | 59.102 | 846 | 59.102 |  |  |  | 0.9150 | 0.8583 | 1,944.9 | – |
| covtype.arff | ht | 1 | rustystream | 581,012 | 1.212 | 479,377 | 2.264 | 3.1 | 5.8 | 59.1 | 0.7706 | 0.6696 | 342.7 | 0.7 |
| covtype.arff | ht | 1 | rustystream-moa | 581,012 | 1.215 | 478,289 | 2.256 |  |  |  | 0.7704 | 0.6692 | 342.7 | 0.7 |
| covtype.arff | ht | 1 | capymoa | 581,012 | 7.090 | 81,948 | 7.090 |  |  |  | 0.8058 | 0.6874 | 697.7 | – |
| covtype.arff | ht | 1 | river | 581,012 | 71.612 | 8,113 | 76.181 |  |  |  | 0.7544 | 0.5814 | 2,516.1 | 26.1 |
| covtype.arff | nb | 1 | rustystream | 581,012 | 1.807 | 321,545 | 2.875 | 1.9 | 3.0 | 61.1 | 0.6053 | 0.4915 | 342.7 | 0.0 |
| covtype.arff | nb | 1 | capymoa | 581,012 | 5.501 | 105,626 | 5.501 |  |  |  | 0.6052 | 0.4912 | 660.4 | – |
| covtype.arff | nb | 1 | river | 581,012 | 110.472 | 5,259 | 114.847 |  |  |  | 0.4877 | 0.0950 | 2,503.3 | 1.1 |
| covtype.arff | ozabag (10) | 1 | rustystream | 100,000 | 1.757 | 56,919 | 2.805 | 2.2 | 3.5 | 80.6 | 0.8283 | 0.7064 | 342.7 | 1.1 |
| covtype.arff | ozabag (10) | 1 | rustystream-moa | 100,000 | 1.772 | 56,425 | 2.835 |  |  |  | 0.8280 | 0.7057 | 341.9 | 1.1 |
| covtype.arff | ozabag (10) | 1 | capymoa | 100,000 | 6.107 | 16,375 | 6.107 |  |  |  | 0.8443 | 0.7137 | 644.6 | – |
| covtype.arff | ozabag (10) | 1 | river | 100,000 | 141.580 | 706 | 143.165 |  |  |  | 0.8002 | 0.6012 | 751.3 | 32.8 |
| electricity.arff | arf (100) | 1 | rustystream | 45,312 | 3.366 | 13,460 | 3.392 | 13.6 | 13.7 | 113.7 | 0.9090 | 0.9066 | 47.6 | 9.4 |
| electricity.arff | arf (100) | 1 | rustystream-moa | 45,312 | 3.007 | 15,068 | 3.032 |  |  |  | 0.9103 | 0.9078 | 44.9 | 7.3 |
| electricity.arff | arf (100) | 1 | capymoa | 45,312 | 46.130 | 982 | 46.130 |  |  |  | 0.9009 | 0.8982 | 1,334.4 | – |
| electricity.arff | arf (100) | 1 | river | 45,312 | 382.772 | 118 | 382.854 |  |  |  | 0.9067 | 0.9042 | 543.0 | 184.8 |
| electricity.arff | arf (100) | 4 | rustystream | 45,312 | 0.958 | 47,313 | 0.983 | 24.1 | 24.7 |  | 0.9090 | 0.9066 | 69.6 | 9.4 |
| electricity.arff | arf (100) | 4 | capymoa | 45,312 | 23.688 | 1,913 | 23.688 |  |  |  | 0.9009 | 0.8982 | 1,814.2 | – |
| electricity.arff | ht | 1 | rustystream | 45,312 | 0.011 | 4,156,085 | 0.036 | 4.4 | 14.5 | 117.8 | 0.7921 | 0.7864 | 33.7 | 0.0 |
| electricity.arff | ht | 1 | rustystream-moa | 45,312 | 0.011 | 4,131,773 | 0.036 |  |  |  | 0.7919 | 0.7860 | 33.8 | 0.0 |
| electricity.arff | ht | 1 | capymoa | 45,312 | 0.158 | 287,199 | 0.158 |  |  |  | 0.7920 | 0.7861 | 608.9 | – |
| electricity.arff | ht | 1 | river | 45,312 | 1.285 | 35,272 | 1.362 |  |  |  | 0.7865 | 0.7815 | 146.0 | 1.6 |
| electricity.arff | nb | 1 | rustystream | 45,312 | 0.008 | 5,477,435 | 0.034 | 4.6 | 18.7 | 453.3 | 0.7338 | 0.7040 | 33.8 | 0.0 |
| electricity.arff | nb | 1 | capymoa | 45,312 | 0.155 | 292,540 | 0.155 |  |  |  | 0.7336 | 0.7039 | 564.9 | – |
| electricity.arff | nb | 1 | river | 45,312 | 3.750 | 12,083 | 3.837 |  |  |  | 0.7288 | 0.6988 | 144.7 | 0.0 |
| electricity.arff | ozabag (10) | 1 | rustystream | 45,312 | 0.103 | 440,226 | 0.127 | 4.5 | 5.6 | 130.3 | 0.8271 | 0.8223 | 33.8 | 0.5 |
| electricity.arff | ozabag (10) | 1 | rustystream-moa | 45,312 | 0.103 | 440,103 | 0.128 |  |  |  | 0.8253 | 0.8203 | 33.8 | 0.5 |
| electricity.arff | ozabag (10) | 1 | capymoa | 45,312 | 0.579 | 78,265 | 0.579 |  |  |  | 0.8245 | 0.8195 | 711.8 | – |
| electricity.arff | ozabag (10) | 1 | river | 45,312 | 13.411 | 3,379 | 13.489 |  |  |  | 0.8187 | 0.8138 | 161.3 | 17.5 |

## CPU and memory used (prequential runs)

`CPU s` = user + system CPU time of every thread of the process (for CapyMOA that includes the JVM's JIT and garbage-collector threads) from the start of data reading to the end of the evaluation, median over repetitions; `wall s` is the matching elapsed time. `cores` = CPU s / wall s (average number of busy cores). `CPU µs/inst` = CPU s per instance. `× less CPU` / `× less RSS` = how many times less rustystream uses. `peak RSS` = highest resident memory of the whole process (VmHWM; includes the interpreter, the loaded data set, the runtime and, for CapyMOA, its warm-up run and the JVM heap, whose size the JVM chooses from the machine's RAM). `RSS growth` = resident memory after a repetition minus before it (median; can be negative or 0 when memory freed by the previous repetition is reused). `process CPU s` = CPU of the whole process, all repetitions, start-up and warm-up included.

| dataset | model | threads | library | wall s | CPU s | cores | CPU µs/inst | × less CPU vs CapyMOA | × less CPU vs River | peak RSS MiB | × less RSS vs CapyMOA | × less RSS vs River | RSS growth MiB | model MiB | process CPU s |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf (100) | 1 | rustystream | 12.480 | 12.478 | 1.00 | 249.56 |  | 76.7 | 2,698.2 |  | 2.0 | 41.9 | 1,822.6 | 62.1 |
| airlines.arff | arf (100) | 1 | rustystream-moa | 12.069 | 12.066 | 1.00 | 241.32 |  |  | 2,472.1 |  |  | 72.9 | 1,522.7 | 59.8 |
| airlines.arff | arf (100) | 1 | river | 956.558 | 956.448 | 1.00 | 19,128.97 |  |  | 5,525.8 |  |  | 4,951.0 | 2,788.8 | 970.7 |
| airlines.arff | arf (100) | 4 | rustystream | 4.676 | 15.163 | 3.24 | 303.26 |  |  | 5,133.8 |  |  | 190.8 | 1,822.6 | 78.4 |
| airlines.arff | ht | 1 | rustystream | 0.587 | 0.588 | 1.00 | 1.09 | 19.6 | 36.0 | 110.1 | 13.5 | 5.0 | 0.7 | 30.6 | 1.6 |
| airlines.arff | ht | 1 | rustystream-moa | 0.588 | 0.588 | 1.00 | 1.09 |  |  | 109.1 |  |  | 1.8 | 30.6 | 1.6 |
| airlines.arff | ht | 1 | capymoa | 8.019 | 11.518 | 1.44 | 21.35 |  |  | 1,482.7 |  |  | 210.3 | – | 67.2 |
| airlines.arff | ht | 1 | river | 21.170 | 21.165 | 1.00 | 39.24 |  |  | 553.4 |  |  | 76.5 | 74.2 | 22.2 |
| airlines.arff | nb | 1 | rustystream | 0.490 | 0.490 | 1.00 | 0.91 | 22.4 | 93.0 | 79.1 | 12.1 | 6.1 | 0.0 | 0.0 | 1.1 |
| airlines.arff | nb | 1 | capymoa | 7.794 | 10.953 | 1.41 | 20.31 |  |  | 959.6 |  |  | 17.0 | – | 56.5 |
| airlines.arff | nb | 1 | river | 45.529 | 45.525 | 1.00 | 84.40 |  |  | 485.4 |  |  | 7.4 | 0.0 | 46.2 |
| airlines.arff | ozabag (10) | 1 | rustystream | 1.192 | 1.192 | 1.00 | 11.92 | 7.0 | 32.2 | 313.3 | 4.9 | 2.9 | 3.3 | 247.6 | 4.4 |
| airlines.arff | ozabag (10) | 1 | rustystream-moa | 1.034 | 1.033 | 1.00 | 10.33 |  |  | 314.2 |  |  | 3.1 | 247.6 | 3.8 |
| airlines.arff | ozabag (10) | 1 | capymoa | 6.271 | 8.390 | 1.34 | 83.90 |  |  | 1,523.4 |  |  | 51.3 | – | 46.7 |
| airlines.arff | ozabag (10) | 1 | river | 38.417 | 38.413 | 1.00 | 384.13 |  |  | 919.9 |  |  | 581.5 | 536.8 | 41.3 |
| covtype.arff | arf (100) | 1 | rustystream | 16.936 | 16.934 | 1.00 | 338.69 | 7.4 | 63.3 | 341.6 | 4.2 | 2.1 | 0.0 | 56.3 | 80.4 |
| covtype.arff | arf (100) | 1 | rustystream-moa | 15.919 | 15.918 | 1.00 | 318.35 |  |  | 341.7 |  |  | 0.0 | 54.2 | 75.6 |
| covtype.arff | arf (100) | 1 | capymoa | 103.893 | 124.891 | 1.20 | 2,497.81 |  |  | 1,439.1 |  |  | 12.8 | – | 512.3 |
| covtype.arff | arf (100) | 1 | river | 1,071.792 | 1,071.675 | 1.00 | 21,433.51 |  |  | 734.3 |  |  | 187.9 | 58.3 | 1,072.6 |
| covtype.arff | arf (100) | 4 | rustystream | 5.429 | 17.704 | 3.26 | 354.08 | 7.9 |  | 401.1 | 4.8 |  | 4.8 | 56.3 | 84.4 |
| covtype.arff | arf (100) | 4 | capymoa | 59.102 | 140.651 | 2.38 | 2,813.02 |  |  | 1,944.9 |  |  | 6.0 | – | 582.6 |
| covtype.arff | ht | 1 | rustystream | 2.264 | 2.264 | 1.00 | 3.90 | 4.8 | 33.6 | 342.7 | 2.0 | 7.3 | 4.2 | 0.7 | 7.3 |
| covtype.arff | ht | 1 | rustystream-moa | 2.256 | 2.256 | 1.00 | 3.88 |  |  | 342.7 |  |  | 4.2 | 0.7 | 7.3 |
| covtype.arff | ht | 1 | capymoa | 7.090 | 10.791 | 1.52 | 18.57 |  |  | 697.7 |  |  | 8.0 | – | 62.3 |
| covtype.arff | ht | 1 | river | 76.181 | 76.173 | 1.00 | 131.10 |  |  | 2,516.1 |  |  | 23.1 | 26.1 | 77.3 |
| covtype.arff | nb | 1 | rustystream | 2.875 | 2.875 | 1.00 | 4.95 | 3.1 | 39.9 | 342.7 | 1.9 | 7.3 | 3.5 | 0.0 | 10.3 |
| covtype.arff | nb | 1 | capymoa | 5.501 | 8.836 | 1.61 | 15.21 |  |  | 660.4 |  |  | 8.5 | – | 51.1 |
| covtype.arff | nb | 1 | river | 114.847 | 114.835 | 1.00 | 197.65 |  |  | 2,503.3 |  |  | 10.4 | 1.1 | 115.8 |
| covtype.arff | ozabag (10) | 1 | rustystream | 2.805 | 2.805 | 1.00 | 28.05 | 2.7 | 51.0 | 342.7 | 1.9 | 2.2 | 0.4 | 1.1 | 10.0 |
| covtype.arff | ozabag (10) | 1 | rustystream-moa | 2.835 | 2.835 | 1.00 | 28.35 |  |  | 341.9 |  |  | 0.4 | 1.1 | 10.1 |
| covtype.arff | ozabag (10) | 1 | capymoa | 6.107 | 7.558 | 1.24 | 75.58 |  |  | 644.6 |  |  | 2.4 | – | 40.2 |
| covtype.arff | ozabag (10) | 1 | river | 143.165 | 143.151 | 1.00 | 1,431.51 |  |  | 751.3 |  |  | 16.3 | 32.8 | 144.0 |
| electricity.arff | arf (100) | 1 | rustystream | 3.392 | 3.391 | 1.00 | 74.84 | 16.3 | 112.9 | 47.6 | 28.0 | 11.4 | 0.0 | 9.4 | 16.9 |
| electricity.arff | arf (100) | 1 | rustystream-moa | 3.032 | 3.032 | 1.00 | 66.91 |  |  | 44.9 |  |  | 0.3 | 7.3 | 15.2 |
| electricity.arff | arf (100) | 1 | capymoa | 46.130 | 55.336 | 1.20 | 1,221.22 |  |  | 1,334.4 |  |  | 17.4 | – | 234.2 |
| electricity.arff | arf (100) | 1 | river | 382.854 | 382.812 | 1.00 | 8,448.35 |  |  | 543.0 |  |  | 374.8 | 184.8 | 384.0 |
| electricity.arff | arf (100) | 4 | rustystream | 0.983 | 3.656 | 3.72 | 80.68 | 17.2 |  | 69.6 | 26.1 |  | 0.8 | 9.4 | 18.2 |
| electricity.arff | arf (100) | 4 | capymoa | 23.688 | 62.977 | 2.66 | 1,389.85 |  |  | 1,814.2 |  |  | 8.7 | – | 269.5 |
| electricity.arff | ht | 1 | rustystream | 0.036 | 0.036 | 1.00 | 0.79 | 10.8 | 38.0 | 33.7 | 18.0 | 4.3 | 0.0 | 0.0 | 0.1 |
| electricity.arff | ht | 1 | rustystream-moa | 0.036 | 0.036 | 1.00 | 0.79 |  |  | 33.8 |  |  | 0.0 | 0.0 | 0.1 |
| electricity.arff | ht | 1 | capymoa | 0.158 | 0.386 | 2.44 | 8.51 |  |  | 608.9 |  |  | 4.7 | – | 9.8 |
| electricity.arff | ht | 1 | river | 1.362 | 1.362 | 1.00 | 30.06 |  |  | 146.0 |  |  | 1.8 | 1.6 | 1.9 |
| electricity.arff | nb | 1 | rustystream | 0.034 | 0.034 | 1.00 | 0.74 | 10.2 | 114.0 | 33.8 | 16.7 | 4.3 | 0.0 | 0.0 | 0.1 |
| electricity.arff | nb | 1 | capymoa | 0.155 | 0.342 | 2.21 | 7.54 |  |  | 564.9 |  |  | 0.9 | – | 6.6 |
| electricity.arff | nb | 1 | river | 3.837 | 3.837 | 1.00 | 84.68 |  |  | 144.7 |  |  | 0.8 | 0.0 | 4.4 |
| electricity.arff | ozabag (10) | 1 | rustystream | 0.127 | 0.128 | 1.00 | 2.81 | 9.7 | 105.8 | 33.8 | 21.1 | 4.8 | 0.0 | 0.5 | 0.6 |
| electricity.arff | ozabag (10) | 1 | rustystream-moa | 0.128 | 0.128 | 1.00 | 2.83 |  |  | 33.8 |  |  | 0.0 | 0.5 | 0.6 |
| electricity.arff | ozabag (10) | 1 | capymoa | 0.579 | 1.232 | 2.13 | 27.18 |  |  | 711.8 |  |  | 49.4 | – | 14.1 |
| electricity.arff | ozabag (10) | 1 | river | 13.489 | 13.487 | 1.00 | 297.65 |  |  | 161.3 |  |  | 17.2 | 17.5 | 14.1 |

## Accuracy over time (10 consecutive windows, first repetition)

| dataset | model | threads | library | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 | w9 | w10 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf | 1 | rustystream | 0.671 | 0.598 | 0.616 | 0.632 | 0.670 | 0.652 | 0.630 | 0.717 | 0.686 | 0.647 |
| airlines.arff | arf | 1 | rustystream-moa | 0.664 | 0.599 | 0.614 | 0.669 | 0.689 | 0.658 | 0.636 | 0.732 | 0.697 | 0.655 |
| airlines.arff | arf | 1 | river | 0.666 | 0.593 | 0.610 | 0.608 | 0.645 | 0.662 | 0.637 | 0.765 | 0.682 | 0.659 |
| airlines.arff | arf | 4 | rustystream | 0.671 | 0.598 | 0.616 | 0.632 | 0.670 | 0.652 | 0.630 | 0.717 | 0.686 | 0.647 |
| airlines.arff | ht | 1 | rustystream | 0.669 | 0.683 | 0.705 | 0.640 | 0.643 | 0.613 | 0.636 | 0.654 | 0.620 | 0.630 |
| airlines.arff | ht | 1 | rustystream-moa | 0.668 | 0.682 | 0.704 | 0.639 | 0.642 | 0.612 | 0.636 | 0.654 | 0.620 | 0.630 |
| airlines.arff | ht | 1 | capymoa | 0.668 | 0.682 | 0.703 | 0.644 | 0.647 | 0.615 | 0.639 | 0.654 | 0.622 | 0.634 |
| airlines.arff | ht | 1 | river | 0.640 | 0.665 | 0.696 | 0.632 | 0.636 | 0.603 | 0.625 | 0.652 | 0.612 | 0.626 |
| airlines.arff | nb | 1 | rustystream | 0.695 | 0.682 | 0.695 | 0.640 | 0.640 | 0.607 | 0.633 | 0.642 | 0.604 | 0.618 |
| airlines.arff | nb | 1 | capymoa | 0.694 | 0.682 | 0.695 | 0.640 | 0.640 | 0.607 | 0.633 | 0.642 | 0.604 | 0.618 |
| airlines.arff | nb | 1 | river | 0.658 | 0.656 | 0.689 | 0.607 | 0.593 | 0.558 | 0.574 | 0.611 | 0.558 | 0.564 |
| airlines.arff | ozabag | 1 | rustystream | 0.632 | 0.626 | 0.655 | 0.696 | 0.681 | 0.707 | 0.688 | 0.653 | 0.664 | 0.640 |
| airlines.arff | ozabag | 1 | rustystream-moa | 0.631 | 0.628 | 0.656 | 0.697 | 0.679 | 0.707 | 0.684 | 0.654 | 0.663 | 0.641 |
| airlines.arff | ozabag | 1 | capymoa | 0.632 | 0.632 | 0.652 | 0.697 | 0.679 | 0.698 | 0.683 | 0.653 | 0.665 | 0.644 |
| airlines.arff | ozabag | 1 | river | 0.616 | 0.592 | 0.633 | 0.673 | 0.658 | 0.680 | 0.663 | 0.640 | 0.649 | 0.627 |
| covtype.arff | arf | 1 | rustystream | 0.831 | 0.821 | 0.771 | 0.940 | 0.974 | 0.966 | 0.962 | 0.982 | 0.977 | 0.991 |
| covtype.arff | arf | 1 | rustystream-moa | 0.803 | 0.790 | 0.760 | 0.932 | 0.973 | 0.961 | 0.956 | 0.978 | 0.977 | 0.991 |
| covtype.arff | arf | 1 | capymoa | 0.816 | 0.803 | 0.768 | 0.935 | 0.973 | 0.959 | 0.956 | 0.977 | 0.976 | 0.987 |
| covtype.arff | arf | 1 | river | 0.796 | 0.799 | 0.729 | 0.937 | 0.974 | 0.961 | 0.959 | 0.978 | 0.975 | 0.988 |
| covtype.arff | arf | 4 | rustystream | 0.831 | 0.821 | 0.771 | 0.940 | 0.974 | 0.966 | 0.962 | 0.982 | 0.977 | 0.991 |
| covtype.arff | arf | 4 | capymoa | 0.816 | 0.803 | 0.768 | 0.935 | 0.973 | 0.959 | 0.956 | 0.977 | 0.976 | 0.987 |
| covtype.arff | ht | 1 | rustystream | 0.803 | 0.850 | 0.762 | 0.776 | 0.720 | 0.745 | 0.748 | 0.770 | 0.708 | 0.825 |
| covtype.arff | ht | 1 | rustystream-moa | 0.803 | 0.850 | 0.762 | 0.776 | 0.720 | 0.745 | 0.747 | 0.770 | 0.708 | 0.824 |
| covtype.arff | ht | 1 | capymoa | 0.803 | 0.871 | 0.877 | 0.867 | 0.753 | 0.775 | 0.763 | 0.810 | 0.736 | 0.802 |
| covtype.arff | ht | 1 | river | 0.720 | 0.876 | 0.836 | 0.795 | 0.740 | 0.725 | 0.684 | 0.795 | 0.661 | 0.714 |
| covtype.arff | nb | 1 | rustystream | 0.760 | 0.744 | 0.690 | 0.594 | 0.522 | 0.473 | 0.532 | 0.603 | 0.563 | 0.572 |
| covtype.arff | nb | 1 | capymoa | 0.760 | 0.744 | 0.690 | 0.594 | 0.521 | 0.473 | 0.532 | 0.603 | 0.563 | 0.571 |
| covtype.arff | nb | 1 | river | 0.596 | 0.777 | 0.714 | 0.441 | 0.371 | 0.440 | 0.430 | 0.301 | 0.387 | 0.420 |
| covtype.arff | ozabag | 1 | rustystream | 0.641 | 0.756 | 0.803 | 0.855 | 0.917 | 0.908 | 0.864 | 0.846 | 0.846 | 0.889 |
| covtype.arff | ozabag | 1 | rustystream-moa | 0.641 | 0.755 | 0.803 | 0.855 | 0.917 | 0.908 | 0.863 | 0.845 | 0.847 | 0.889 |
| covtype.arff | ozabag | 1 | capymoa | 0.643 | 0.740 | 0.801 | 0.856 | 0.919 | 0.912 | 0.891 | 0.869 | 0.897 | 0.931 |
| covtype.arff | ozabag | 1 | river | 0.596 | 0.597 | 0.761 | 0.742 | 0.850 | 0.918 | 0.879 | 0.863 | 0.883 | 0.913 |
| electricity.arff | arf | 1 | rustystream | 0.923 | 0.913 | 0.919 | 0.913 | 0.910 | 0.902 | 0.891 | 0.899 | 0.907 | 0.915 |
| electricity.arff | arf | 1 | rustystream-moa | 0.921 | 0.915 | 0.921 | 0.918 | 0.907 | 0.898 | 0.890 | 0.908 | 0.911 | 0.919 |
| electricity.arff | arf | 1 | capymoa | 0.903 | 0.906 | 0.909 | 0.902 | 0.900 | 0.894 | 0.879 | 0.896 | 0.900 | 0.916 |
| electricity.arff | arf | 1 | river | 0.928 | 0.911 | 0.916 | 0.910 | 0.907 | 0.900 | 0.887 | 0.895 | 0.897 | 0.917 |
| electricity.arff | arf | 4 | rustystream | 0.923 | 0.913 | 0.919 | 0.913 | 0.910 | 0.902 | 0.891 | 0.899 | 0.907 | 0.915 |
| electricity.arff | arf | 4 | capymoa | 0.903 | 0.906 | 0.909 | 0.902 | 0.900 | 0.894 | 0.879 | 0.896 | 0.900 | 0.916 |
| electricity.arff | ht | 1 | rustystream | 0.883 | 0.849 | 0.836 | 0.778 | 0.810 | 0.793 | 0.722 | 0.681 | 0.749 | 0.819 |
| electricity.arff | ht | 1 | rustystream-moa | 0.882 | 0.850 | 0.836 | 0.774 | 0.810 | 0.791 | 0.722 | 0.682 | 0.752 | 0.819 |
| electricity.arff | ht | 1 | capymoa | 0.882 | 0.850 | 0.837 | 0.775 | 0.810 | 0.791 | 0.722 | 0.682 | 0.752 | 0.819 |
| electricity.arff | ht | 1 | river | 0.870 | 0.856 | 0.836 | 0.783 | 0.829 | 0.790 | 0.723 | 0.665 | 0.697 | 0.814 |
| electricity.arff | nb | 1 | rustystream | 0.802 | 0.782 | 0.772 | 0.750 | 0.692 | 0.690 | 0.634 | 0.660 | 0.772 | 0.783 |
| electricity.arff | nb | 1 | capymoa | 0.802 | 0.782 | 0.772 | 0.749 | 0.692 | 0.690 | 0.634 | 0.660 | 0.772 | 0.783 |
| electricity.arff | nb | 1 | river | 0.798 | 0.782 | 0.778 | 0.734 | 0.663 | 0.692 | 0.633 | 0.659 | 0.766 | 0.782 |
| electricity.arff | ozabag | 1 | rustystream | 0.889 | 0.871 | 0.866 | 0.846 | 0.868 | 0.812 | 0.802 | 0.746 | 0.757 | 0.845 |
| electricity.arff | ozabag | 1 | rustystream-moa | 0.888 | 0.870 | 0.865 | 0.841 | 0.865 | 0.810 | 0.798 | 0.747 | 0.755 | 0.844 |
| electricity.arff | ozabag | 1 | capymoa | 0.882 | 0.868 | 0.859 | 0.799 | 0.862 | 0.806 | 0.787 | 0.741 | 0.782 | 0.855 |
| electricity.arff | ozabag | 1 | river | 0.881 | 0.864 | 0.868 | 0.815 | 0.835 | 0.812 | 0.770 | 0.724 | 0.774 | 0.842 |

# rustystream vs CapyMOA vs River

Generated 2026-11-28T01:09:28Z on `QEMU Virtual CPU version 2.5+` (16 vCPU, 7747 MiB RAM), Linux-6.1.0-54-amd64-x86_64-with-glibc2.36.
Versions: rustystream 0.1.0, CapyMOA 0.15.1 (openjdk version "21.0.13.1" 2026-11-17 LTS), River 0.27.0, Python 3.11.2, NumPy 2.4.6, unavailable ([Errno 2] No such file or directory: 'rustc').

Times are medians over the repetitions of a run (rustystream 5, CapyMOA 3 after 1 discarded JVM warm-up run, River 1). `inst/s` = instances / seconds. The `×` columns say how many times faster rustystream is. CapyMOA's seconds include parsing the ARFF file (MOA reads it lazily inside the loop) while rustystream's `seconds` do not, so the fair comparison is `× CapyMOA (end-to-end)`: rustystream's file reading plus evaluation against CapyMOA's seconds. `loop only` ignores rustystream's reading time. Accuracy and macro-F1 are computed by the same Python function from each library's stored predictions (mean over repetitions; ensembles use a different seed per repetition). `rustystream-moa` is rustystream with its MOA-compatibility switches on (see docs/DECISIONS.md); it exists to check predictive equivalence, its speed is the same as the default mode.

## Prequential evaluation (predict, score, train per instance)

| dataset | model | threads | library | instances | seconds | inst/s | end-to-end s | × CapyMOA (end-to-end) | × CapyMOA (loop only) | × River | accuracy | macro-F1 | peak RSS MiB | model MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf (100) | 1 | rustystream | 50,000 | 12.039 | 4,153 | 12.415 | 14.8 | 15.3 | 78.1 | 0.6484 | 0.5972 | 2,694.5 | 1,822.6 |
| airlines.arff | arf (100) | 1 | rustystream-moa | 50,000 | 11.817 | 4,231 | 12.191 |  |  |  | 0.6613 | 0.6015 | 2,483.7 | 1,522.7 |
| airlines.arff | arf (100) | 1 | capymoa | 50,000 | 184.299 | 271 | 184.299 |  |  |  | 0.6605 | 0.6017 | 4,071.5 | – |
| airlines.arff | arf (100) | 1 | river | 50,000 | 940.720 | 53 | 941.152 |  |  |  | 0.6527 | 0.5966 | 5,529.0 | 2,788.8 |
| airlines.arff | arf (100) | 4 | rustystream | 50,000 | 4.380 | 11,415 | 4.754 |  |  |  | 0.6484 | 0.5972 | 5,160.6 | 1,822.6 |
| airlines.arff | ht | 1 | rustystream | 539,383 | 0.213 | 2,530,908 | 0.586 | 12.3 | 33.9 | 78.3 | 0.6492 | 0.6156 | 109.4 | 30.6 |
| airlines.arff | ht | 1 | rustystream-moa | 539,383 | 0.212 | 2,539,372 | 0.587 |  |  |  | 0.6488 | 0.6150 | 111.2 | 30.6 |
| airlines.arff | ht | 1 | capymoa | 539,383 | 7.233 | 74,569 | 7.233 |  |  |  | 0.6508 | 0.6210 | 1,582.2 | – |
| airlines.arff | ht | 1 | river | 539,383 | 16.685 | 32,328 | 17.721 |  |  |  | 0.6388 | 0.6020 | 553.0 | 74.2 |
| airlines.arff | nb | 1 | rustystream | 539,383 | 0.110 | 4,888,625 | 0.489 | 12.3 | 54.3 | 388.3 | 0.6456 | 0.6138 | 78.8 | 0.0 |
| airlines.arff | nb | 1 | capymoa | 539,383 | 5.994 | 89,985 | 5.994 |  |  |  | 0.6455 | 0.6138 | 963.2 | – |
| airlines.arff | nb | 1 | river | 539,383 | 42.847 | 12,588 | 43.889 |  |  |  | 0.6067 | 0.5412 | 483.1 | 0.0 |
| airlines.arff | ozabag (10) | 1 | rustystream | 539,383 | 3.457 | 156,027 | 3.834 | 5.7 | 6.4 | 52.8 | 0.6473 | 0.6132 | 395.2 | 312.5 |
| airlines.arff | ozabag (10) | 1 | rustystream-moa | 539,383 | 3.460 | 155,877 | 3.838 |  |  |  | 0.6473 | 0.6133 | 395.5 | 312.5 |
| airlines.arff | ozabag (10) | 1 | capymoa | 539,383 | 21.991 | 24,527 | 21.991 |  |  |  | 0.6494 | 0.6191 | 1,685.9 | – |
| airlines.arff | ozabag (10) | 1 | river | 539,383 | 182.393 | 2,957 | 183.442 |  |  |  | 0.6399 | 0.6051 | 1,490.9 | 738.4 |
| covtype.arff | arf (100) | 1 | rustystream | 581,012 | 186.188 | 3,121 | 187.256 | 6.5 | 6.6 | 57.0 | 0.9530 | 0.9064 | 425.2 | 11.8 |
| covtype.arff | arf (100) | 1 | rustystream-moa | 581,012 | 181.925 | 3,194 | 182.983 |  |  |  | 0.9482 | 0.8934 | 415.8 | 10.9 |
| covtype.arff | arf (100) | 1 | capymoa | 581,012 | 1,222.117 | 475 | 1,222.117 |  |  |  | 0.9480 | 0.8999 | 1,643.3 | – |
| covtype.arff | arf (100) | 1 | river | 581,012 | 10,615.176 | 55 | 10,619.632 |  |  |  | 0.9230 | 0.8434 | 2,799.0 | 40.3 |
| covtype.arff | arf (100) | 4 | rustystream | 581,012 | 52.308 | 11,107 | 53.389 | 14.2 | 14.5 |  | 0.9530 | 0.9064 | 522.6 | 11.8 |
| covtype.arff | arf (100) | 4 | capymoa | 581,012 | 756.944 | 768 | 756.944 |  |  |  | 0.9480 | 0.8999 | 2,323.6 | – |
| covtype.arff | ht | 1 | rustystream | 581,012 | 1.221 | 475,746 | 2.295 | 3.0 | 5.7 | 56.6 | 0.8078 | 0.6966 | 341.8 | 1.8 |
| covtype.arff | ht | 1 | rustystream-moa | 581,012 | 1.205 | 482,002 | 2.277 |  |  |  | 0.8074 | 0.6961 | 342.9 | 1.8 |
| covtype.arff | ht | 1 | capymoa | 581,012 | 6.921 | 83,947 | 6.921 |  |  |  | 0.8058 | 0.6874 | 806.4 | – |
| covtype.arff | ht | 1 | river | 581,012 | 69.117 | 8,406 | 73.526 |  |  |  | 0.7544 | 0.5814 | 2,513.6 | 26.1 |
| covtype.arff | nb | 1 | rustystream | 581,012 | 1.864 | 311,654 | 2.921 | 1.9 | 3.0 | 60.7 | 0.6053 | 0.4915 | 342.8 | 0.0 |
| covtype.arff | nb | 1 | capymoa | 581,012 | 5.518 | 105,294 | 5.518 |  |  |  | 0.6052 | 0.4912 | 660.1 | – |
| covtype.arff | nb | 1 | river | 581,012 | 113.100 | 5,137 | 117.545 |  |  |  | 0.4877 | 0.0950 | 2,502.4 | 1.1 |
| covtype.arff | ozabag (10) | 1 | rustystream | 581,012 | 9.718 | 59,786 | 10.754 | 3.3 | 3.6 | 78.5 | 0.8361 | 0.7252 | 341.9 | 16.0 |
| covtype.arff | ozabag (10) | 1 | rustystream-moa | 581,012 | 10.046 | 57,836 | 11.109 |  |  |  | 0.8351 | 0.7237 | 342.9 | 16.0 |
| covtype.arff | ozabag (10) | 1 | capymoa | 581,012 | 35.312 | 16,454 | 35.312 |  |  |  | 0.8395 | 0.7243 | 864.8 | – |
| covtype.arff | ozabag (10) | 1 | river | 581,012 | 763.014 | 761 | 767.404 |  |  |  | 0.8130 | 0.6521 | 2,719.9 | 268.3 |
| electricity.arff | arf (100) | 1 | rustystream | 45,312 | 3.344 | 13,551 | 3.369 | 13.5 | 13.6 | 110.1 | 0.9090 | 0.9066 | 48.2 | 9.4 |
| electricity.arff | arf (100) | 1 | rustystream-moa | 45,312 | 3.069 | 14,762 | 3.095 |  |  |  | 0.9103 | 0.9078 | 44.9 | 7.3 |
| electricity.arff | arf (100) | 1 | capymoa | 45,312 | 45.568 | 994 | 45.568 |  |  |  | 0.9009 | 0.8982 | 1,251.9 | – |
| electricity.arff | arf (100) | 1 | river | 45,312 | 368.300 | 123 | 368.381 |  |  |  | 0.9067 | 0.9042 | 541.9 | 184.8 |
| electricity.arff | arf (100) | 4 | rustystream | 45,312 | 0.967 | 46,857 | 0.992 | 23.9 | 24.5 |  | 0.9090 | 0.9066 | 69.6 | 9.4 |
| electricity.arff | arf (100) | 4 | capymoa | 45,312 | 23.670 | 1,914 | 23.670 |  |  |  | 0.9009 | 0.8982 | 1,822.6 | – |
| electricity.arff | ht | 1 | rustystream | 45,312 | 0.011 | 4,001,457 | 0.038 | 4.6 | 15.3 | 113.0 | 0.7921 | 0.7864 | 33.7 | 0.0 |
| electricity.arff | ht | 1 | rustystream-moa | 45,312 | 0.011 | 4,124,417 | 0.036 |  |  |  | 0.7919 | 0.7860 | 33.8 | 0.0 |
| electricity.arff | ht | 1 | capymoa | 45,312 | 0.173 | 261,892 | 0.173 |  |  |  | 0.7920 | 0.7861 | 576.6 | – |
| electricity.arff | ht | 1 | river | 45,312 | 1.279 | 35,422 | 1.358 |  |  |  | 0.7865 | 0.7815 | 145.3 | 1.6 |
| electricity.arff | nb | 1 | rustystream | 45,312 | 0.008 | 5,482,764 | 0.033 | 3.9 | 15.6 | 417.8 | 0.7338 | 0.7040 | 33.7 | 0.0 |
| electricity.arff | nb | 1 | capymoa | 45,312 | 0.129 | 350,427 | 0.129 |  |  |  | 0.7336 | 0.7039 | 527.4 | – |
| electricity.arff | nb | 1 | river | 45,312 | 3.453 | 13,123 | 3.533 |  |  |  | 0.7288 | 0.6988 | 144.2 | 0.0 |
| electricity.arff | ozabag (10) | 1 | rustystream | 45,312 | 0.107 | 422,368 | 0.132 | 4.5 | 5.5 | 128.3 | 0.8271 | 0.8223 | 33.7 | 0.5 |
| electricity.arff | ozabag (10) | 1 | rustystream-moa | 45,312 | 0.103 | 440,127 | 0.128 |  |  |  | 0.8253 | 0.8203 | 33.8 | 0.5 |
| electricity.arff | ozabag (10) | 1 | capymoa | 45,312 | 0.594 | 76,244 | 0.594 |  |  |  | 0.8245 | 0.8195 | 726.1 | – |
| electricity.arff | ozabag (10) | 1 | river | 45,312 | 13.768 | 3,291 | 13.849 |  |  |  | 0.8187 | 0.8138 | 160.2 | 17.5 |

## CPU and memory used (prequential runs)

`CPU s` = user + system CPU time of every thread of the process (for CapyMOA that includes the JVM's JIT and garbage-collector threads) from the start of data reading to the end of the evaluation, median over repetitions; `wall s` is the matching elapsed time. `cores` = CPU s / wall s (average number of busy cores). `CPU µs/inst` = CPU s per instance. `× less CPU` / `× less RSS` = how many times less rustystream uses. `peak RSS` = highest resident memory of the whole process (VmHWM; includes the interpreter, the loaded data set, the runtime and, for CapyMOA, its warm-up run and the JVM heap, whose size the JVM chooses from the machine's RAM). `RSS growth` = resident memory after a repetition minus before it (median; can be negative or 0 when memory freed by the previous repetition is reused). `process CPU s` = CPU of the whole process, all repetitions, start-up and warm-up included.

| dataset | model | threads | library | wall s | CPU s | cores | CPU µs/inst | × less CPU vs CapyMOA | × less CPU vs River | peak RSS MiB | × less RSS vs CapyMOA | × less RSS vs River | RSS growth MiB | model MiB | process CPU s |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf (100) | 1 | rustystream | 12.415 | 12.413 | 1.00 | 248.26 | 22.2 | 75.8 | 2,694.5 | 1.5 | 2.1 | 41.1 | 1,822.6 | 61.8 |
| airlines.arff | arf (100) | 1 | rustystream-moa | 12.191 | 12.189 | 1.00 | 243.78 |  |  | 2,483.7 |  |  | 86.1 | 1,522.7 | 60.6 |
| airlines.arff | arf (100) | 1 | capymoa | 184.299 | 274.979 | 1.49 | 5,499.59 |  |  | 4,071.5 |  |  | 53.2 | – | 1,047.9 |
| airlines.arff | arf (100) | 1 | river | 941.152 | 941.033 | 1.00 | 18,820.66 |  |  | 5,529.0 |  |  | 4,932.4 | 2,788.8 | 955.4 |
| airlines.arff | arf (100) | 4 | rustystream | 4.754 | 15.423 | 3.24 | 308.46 |  |  | 5,160.6 |  |  | 352.2 | 1,822.6 | 79.1 |
| airlines.arff | ht | 1 | rustystream | 0.586 | 0.586 | 1.00 | 1.09 | 17.7 | 30.2 | 109.4 | 14.5 | 5.1 | 2.0 | 30.6 | 1.6 |
| airlines.arff | ht | 1 | rustystream-moa | 0.587 | 0.587 | 1.00 | 1.09 |  |  | 111.2 |  |  | 2.5 | 30.6 | 1.6 |
| airlines.arff | ht | 1 | capymoa | 7.233 | 10.362 | 1.43 | 19.21 |  |  | 1,582.2 |  |  | 208.7 | – | 61.0 |
| airlines.arff | ht | 1 | river | 17.721 | 17.719 | 1.00 | 32.85 |  |  | 553.0 |  |  | 76.5 | 74.2 | 18.6 |
| airlines.arff | nb | 1 | rustystream | 0.489 | 0.489 | 1.00 | 0.91 | 19.2 | 89.8 | 78.8 | 12.2 | 6.1 | 0.0 | 0.0 | 1.1 |
| airlines.arff | nb | 1 | capymoa | 5.994 | 9.359 | 1.56 | 17.35 |  |  | 963.2 |  |  | 73.8 | – | 48.8 |
| airlines.arff | nb | 1 | river | 43.889 | 43.885 | 1.00 | 81.36 |  |  | 483.1 |  |  | 7.7 | 0.0 | 44.5 |
| airlines.arff | ozabag (10) | 1 | rustystream | 3.834 | 3.834 | 1.00 | 7.11 | 7.3 | 47.8 | 395.2 | 4.3 | 3.8 | 2.3 | 312.5 | 17.8 |
| airlines.arff | ozabag (10) | 1 | rustystream-moa | 3.838 | 3.838 | 1.00 | 7.12 |  |  | 395.5 |  |  | 2.1 | 312.5 | 17.9 |
| airlines.arff | ozabag (10) | 1 | capymoa | 21.991 | 27.857 | 1.27 | 51.65 |  |  | 1,685.9 |  |  | 198.3 | – | 131.9 |
| airlines.arff | ozabag (10) | 1 | river | 183.442 | 183.421 | 1.00 | 340.06 |  |  | 1,490.9 |  |  | 710.9 | 738.4 | 187.3 |
| covtype.arff | arf (100) | 1 | rustystream | 187.256 | 187.238 | 1.00 | 322.26 | 7.8 | 56.7 | 425.2 | 3.9 | 6.6 | 9.0 | 11.8 | 931.2 |
| covtype.arff | arf (100) | 1 | rustystream-moa | 182.983 | 182.964 | 1.00 | 314.91 |  |  | 415.8 |  |  | 10.2 | 10.9 | 907.2 |
| covtype.arff | arf (100) | 1 | capymoa | 1,222.117 | 1,459.793 | 1.19 | 2,512.50 |  |  | 1,643.3 |  |  | -50.3 | – | 5,819.9 |
| covtype.arff | arf (100) | 1 | river | 10,619.632 | 10,618.416 | 1.00 | 18,275.72 |  |  | 2,799.0 |  |  | 234.8 | 40.3 | 10,619.6 |
| covtype.arff | arf (100) | 4 | rustystream | 53.389 | 201.679 | 3.78 | 347.12 | 8.8 |  | 522.6 | 4.4 |  | 9.7 | 11.8 | 1,001.4 |
| covtype.arff | arf (100) | 4 | capymoa | 756.944 | 1,776.290 | 2.35 | 3,057.23 |  |  | 2,323.6 |  |  | 23.1 | – | 7,083.4 |
| covtype.arff | ht | 1 | rustystream | 2.295 | 2.295 | 1.00 | 3.95 | 4.6 | 32.0 | 341.8 | 2.4 | 7.4 | 2.2 | 1.8 | 7.4 |
| covtype.arff | ht | 1 | rustystream-moa | 2.277 | 2.278 | 1.00 | 3.92 |  |  | 342.9 |  |  | 4.9 | 1.8 | 7.3 |
| covtype.arff | ht | 1 | capymoa | 6.921 | 10.559 | 1.53 | 18.17 |  |  | 806.4 |  |  | 13.5 | – | 60.7 |
| covtype.arff | ht | 1 | river | 73.526 | 73.517 | 1.00 | 126.53 |  |  | 2,513.6 |  |  | 23.0 | 26.1 | 74.6 |
| covtype.arff | nb | 1 | rustystream | 2.921 | 2.922 | 1.00 | 5.03 | 3.0 | 40.2 | 342.8 | 1.9 | 7.3 | 3.5 | 0.0 | 10.5 |
| covtype.arff | nb | 1 | capymoa | 5.518 | 8.788 | 1.59 | 15.13 |  |  | 660.1 |  |  | 9.7 | – | 51.0 |
| covtype.arff | nb | 1 | river | 117.545 | 117.531 | 1.00 | 202.29 |  |  | 2,502.4 |  |  | 10.4 | 1.1 | 118.5 |
| covtype.arff | ozabag (10) | 1 | rustystream | 10.754 | 10.753 | 1.00 | 18.51 | 3.9 | 71.4 | 341.9 | 2.5 | 8.0 | 3.1 | 16.0 | 49.8 |
| covtype.arff | ozabag (10) | 1 | rustystream-moa | 11.109 | 11.107 | 1.00 | 19.12 |  |  | 342.9 |  |  | 3.4 | 16.0 | 51.4 |
| covtype.arff | ozabag (10) | 1 | capymoa | 35.312 | 41.547 | 1.18 | 71.51 |  |  | 864.8 |  |  | 13.9 | – | 182.1 |
| covtype.arff | ozabag (10) | 1 | river | 767.404 | 767.315 | 1.00 | 1,320.65 |  |  | 2,719.9 |  |  | 133.7 | 268.3 | 769.6 |
| electricity.arff | arf (100) | 1 | rustystream | 3.369 | 3.368 | 1.00 | 74.33 | 16.5 | 109.4 | 48.2 | 26.0 | 11.2 | 0.0 | 9.4 | 16.8 |
| electricity.arff | arf (100) | 1 | rustystream-moa | 3.095 | 3.095 | 1.00 | 68.29 |  |  | 44.9 |  |  | 0.0 | 7.3 | 15.4 |
| electricity.arff | arf (100) | 1 | capymoa | 45.568 | 55.527 | 1.22 | 1,225.44 |  |  | 1,251.9 |  |  | 21.9 | – | 236.8 |
| electricity.arff | arf (100) | 1 | river | 368.381 | 368.345 | 1.00 | 8,129.07 |  |  | 541.9 |  |  | 374.8 | 184.8 | 369.5 |
| electricity.arff | arf (100) | 4 | rustystream | 0.992 | 3.654 | 3.68 | 80.65 | 17.3 |  | 69.6 | 26.2 |  | 0.8 | 9.4 | 18.3 |
| electricity.arff | arf (100) | 4 | capymoa | 23.670 | 63.278 | 2.67 | 1,396.50 |  |  | 1,822.6 |  |  | 11.7 | – | 275.4 |
| electricity.arff | ht | 1 | rustystream | 0.038 | 0.038 | 1.00 | 0.83 | 13.1 | 36.0 | 33.7 | 17.1 | 4.3 | 0.0 | 0.0 | 0.1 |
| electricity.arff | ht | 1 | rustystream-moa | 0.036 | 0.036 | 1.00 | 0.79 |  |  | 33.8 |  |  | 0.0 | 0.0 | 0.1 |
| electricity.arff | ht | 1 | capymoa | 0.173 | 0.494 | 2.85 | 10.90 |  |  | 576.6 |  |  | 62.5 | – | 9.4 |
| electricity.arff | ht | 1 | river | 1.358 | 1.358 | 1.00 | 29.97 |  |  | 145.3 |  |  | 1.8 | 1.6 | 1.9 |
| electricity.arff | nb | 1 | rustystream | 0.033 | 0.033 | 1.00 | 0.74 | 10.0 | 105.8 | 33.7 | 15.7 | 4.3 | 0.0 | 0.0 | 0.1 |
| electricity.arff | nb | 1 | capymoa | 0.129 | 0.334 | 2.58 | 7.36 |  |  | 527.4 |  |  | 5.4 | – | 6.7 |
| electricity.arff | nb | 1 | river | 3.533 | 3.533 | 1.00 | 77.97 |  |  | 144.2 |  |  | 1.1 | 0.0 | 4.1 |
| electricity.arff | ozabag (10) | 1 | rustystream | 0.132 | 0.132 | 1.00 | 2.92 | 9.0 | 104.5 | 33.7 | 21.5 | 4.7 | 0.0 | 0.5 | 0.6 |
| electricity.arff | ozabag (10) | 1 | rustystream-moa | 0.128 | 0.128 | 1.00 | 2.83 |  |  | 33.8 |  |  | 0.0 | 0.5 | 0.6 |
| electricity.arff | ozabag (10) | 1 | capymoa | 0.594 | 1.196 | 2.01 | 26.39 |  |  | 726.1 |  |  | 45.0 | – | 13.9 |
| electricity.arff | ozabag (10) | 1 | river | 13.849 | 13.847 | 1.00 | 305.60 |  |  | 160.2 |  |  | 17.1 | 17.5 | 14.4 |

## Accuracy over time (10 consecutive windows, first repetition)

| dataset | model | threads | library | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 | w9 | w10 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf | 1 | rustystream | 0.671 | 0.598 | 0.616 | 0.632 | 0.670 | 0.652 | 0.630 | 0.717 | 0.686 | 0.647 |
| airlines.arff | arf | 1 | rustystream-moa | 0.664 | 0.599 | 0.614 | 0.669 | 0.689 | 0.658 | 0.636 | 0.732 | 0.697 | 0.655 |
| airlines.arff | arf | 1 | capymoa | 0.669 | 0.592 | 0.613 | 0.674 | 0.696 | 0.662 | 0.636 | 0.727 | 0.695 | 0.651 |
| airlines.arff | arf | 1 | river | 0.666 | 0.593 | 0.610 | 0.608 | 0.645 | 0.662 | 0.637 | 0.765 | 0.682 | 0.659 |
| airlines.arff | arf | 4 | rustystream | 0.671 | 0.598 | 0.616 | 0.632 | 0.670 | 0.652 | 0.630 | 0.717 | 0.686 | 0.647 |
| airlines.arff | ht | 1 | rustystream | 0.669 | 0.683 | 0.705 | 0.640 | 0.643 | 0.613 | 0.636 | 0.654 | 0.620 | 0.630 |
| airlines.arff | ht | 1 | rustystream-moa | 0.668 | 0.682 | 0.704 | 0.639 | 0.642 | 0.612 | 0.636 | 0.654 | 0.620 | 0.630 |
| airlines.arff | ht | 1 | capymoa | 0.668 | 0.682 | 0.703 | 0.644 | 0.647 | 0.615 | 0.639 | 0.654 | 0.622 | 0.634 |
| airlines.arff | ht | 1 | river | 0.640 | 0.665 | 0.696 | 0.632 | 0.636 | 0.603 | 0.625 | 0.652 | 0.612 | 0.626 |
| airlines.arff | nb | 1 | rustystream | 0.695 | 0.682 | 0.695 | 0.640 | 0.640 | 0.607 | 0.633 | 0.642 | 0.604 | 0.618 |
| airlines.arff | nb | 1 | capymoa | 0.694 | 0.682 | 0.695 | 0.640 | 0.640 | 0.607 | 0.633 | 0.642 | 0.604 | 0.618 |
| airlines.arff | nb | 1 | river | 0.658 | 0.656 | 0.689 | 0.607 | 0.593 | 0.558 | 0.574 | 0.611 | 0.558 | 0.564 |
| airlines.arff | ozabag | 1 | rustystream | 0.660 | 0.677 | 0.705 | 0.637 | 0.644 | 0.612 | 0.637 | 0.656 | 0.618 | 0.629 |
| airlines.arff | ozabag | 1 | rustystream-moa | 0.660 | 0.677 | 0.705 | 0.638 | 0.644 | 0.611 | 0.637 | 0.656 | 0.618 | 0.629 |
| airlines.arff | ozabag | 1 | capymoa | 0.659 | 0.676 | 0.704 | 0.641 | 0.649 | 0.612 | 0.641 | 0.657 | 0.621 | 0.633 |
| airlines.arff | ozabag | 1 | river | 0.636 | 0.658 | 0.697 | 0.634 | 0.639 | 0.604 | 0.631 | 0.653 | 0.618 | 0.630 |
| covtype.arff | arf | 1 | rustystream | 0.930 | 0.966 | 0.960 | 0.960 | 0.924 | 0.944 | 0.946 | 0.965 | 0.964 | 0.970 |
| covtype.arff | arf | 1 | rustystream-moa | 0.922 | 0.962 | 0.955 | 0.957 | 0.914 | 0.937 | 0.942 | 0.963 | 0.962 | 0.967 |
| covtype.arff | arf | 1 | capymoa | 0.923 | 0.961 | 0.954 | 0.955 | 0.924 | 0.937 | 0.942 | 0.960 | 0.959 | 0.966 |
| covtype.arff | arf | 1 | river | 0.919 | 0.963 | 0.956 | 0.951 | 0.840 | 0.887 | 0.874 | 0.943 | 0.935 | 0.962 |
| covtype.arff | arf | 4 | rustystream | 0.930 | 0.966 | 0.960 | 0.960 | 0.924 | 0.944 | 0.946 | 0.965 | 0.964 | 0.970 |
| covtype.arff | arf | 4 | capymoa | 0.923 | 0.961 | 0.954 | 0.955 | 0.924 | 0.937 | 0.942 | 0.960 | 0.959 | 0.966 |
| covtype.arff | ht | 1 | rustystream | 0.804 | 0.873 | 0.877 | 0.869 | 0.755 | 0.779 | 0.765 | 0.813 | 0.737 | 0.806 |
| covtype.arff | ht | 1 | rustystream-moa | 0.804 | 0.872 | 0.876 | 0.868 | 0.755 | 0.778 | 0.764 | 0.813 | 0.737 | 0.806 |
| covtype.arff | ht | 1 | capymoa | 0.803 | 0.871 | 0.877 | 0.867 | 0.753 | 0.775 | 0.763 | 0.810 | 0.736 | 0.802 |
| covtype.arff | ht | 1 | river | 0.720 | 0.876 | 0.836 | 0.795 | 0.740 | 0.725 | 0.684 | 0.795 | 0.661 | 0.714 |
| covtype.arff | nb | 1 | rustystream | 0.760 | 0.744 | 0.690 | 0.594 | 0.522 | 0.473 | 0.532 | 0.603 | 0.563 | 0.572 |
| covtype.arff | nb | 1 | capymoa | 0.760 | 0.744 | 0.690 | 0.594 | 0.521 | 0.473 | 0.532 | 0.603 | 0.563 | 0.571 |
| covtype.arff | nb | 1 | river | 0.596 | 0.777 | 0.714 | 0.441 | 0.371 | 0.440 | 0.430 | 0.301 | 0.387 | 0.420 |
| covtype.arff | ozabag | 1 | rustystream | 0.813 | 0.907 | 0.891 | 0.898 | 0.762 | 0.811 | 0.784 | 0.866 | 0.759 | 0.869 |
| covtype.arff | ozabag | 1 | rustystream-moa | 0.813 | 0.906 | 0.889 | 0.897 | 0.761 | 0.810 | 0.783 | 0.865 | 0.758 | 0.867 |
| covtype.arff | ozabag | 1 | capymoa | 0.810 | 0.908 | 0.874 | 0.893 | 0.770 | 0.821 | 0.791 | 0.869 | 0.793 | 0.883 |
| covtype.arff | ozabag | 1 | river | 0.739 | 0.898 | 0.867 | 0.855 | 0.761 | 0.792 | 0.768 | 0.852 | 0.769 | 0.829 |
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

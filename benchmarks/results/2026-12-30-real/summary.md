# fugaxml vs CapyMOA vs River

Generated 2026-12-30T16:49:48Z on `QEMU Virtual CPU version 2.5+` (16 vCPU, 7747 MiB RAM), Linux-6.1.0-54-amd64-x86_64-with-glibc2.36.
Versions: fugaxml 0.9.0, CapyMOA 0.15.1 (openjdk version "21.0.13.1" 2026-11-17 LTS), River 0.27.0, Python 3.11.2, NumPy 2.4.6, rustc 1.100.0 (0ef1bc386 2026-11-09).

Times are medians over the repetitions of a run (fugaxml 5, CapyMOA 3 after 1 discarded JVM warm-up run, River 3). `inst/s` = instances / seconds. The `×` columns say how many times faster fugaxml is. CapyMOA's seconds include parsing the ARFF file (MOA reads it lazily inside the loop) while fugaxml's `seconds` do not, so the fair comparison is `× CapyMOA (end-to-end)`: fugaxml's file reading plus evaluation against CapyMOA's seconds. `loop only` ignores fugaxml's reading time. Accuracy and macro-F1 are computed by the same Python function from each library's stored predictions (mean over repetitions; ensembles use a different seed per repetition).

## Prequential evaluation (predict, score, train per instance)

| dataset | model | threads | library | instances | seconds | inst/s | end-to-end s | × CapyMOA (end-to-end) | × CapyMOA (loop only) | × River | accuracy | macro-F1 | peak RSS MiB | model MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf (100) | 1 | fugaxml | 50,000 | 11.851 | 4,219 | 12.226 | 14.7 | 15.2 | 79.0 | 0.6671 | 0.6069 | 2,579.2 | 1,570.4 |
| airlines.arff | arf (100) | 1 | capymoa | 50,000 | 179.905 | 278 | 179.905 |  |  |  | 0.6605 | 0.6017 | 4,615.7 | – |
| airlines.arff | arf (100) | 1 | river | 50,000 | 935.756 | 53 | 936.184 |  |  |  | 0.6536 | 0.5973 | 5,906.1 | 2,870.3 |
| airlines.arff | arf (100) | 4 | fugaxml | 50,000 | 4.515 | 11,074 | 4.881 |  |  |  | 0.6671 | 0.6069 | 4,850.4 | 1,570.4 |
| airlines.arff | ht | 1 | fugaxml | 539,383 | 0.222 | 2,425,844 | 0.591 | 12.4 | 32.9 | 74.0 | 0.6511 | 0.6213 | 111.8 | 31.0 |
| airlines.arff | ht | 1 | capymoa | 539,383 | 7.319 | 73,697 | 7.319 |  |  |  | 0.6508 | 0.6210 | 1,492.2 | – |
| airlines.arff | ht | 1 | river | 539,383 | 16.453 | 32,783 | 17.491 |  |  |  | 0.6388 | 0.6020 | 552.1 | 74.2 |
| airlines.arff | nb | 1 | fugaxml | 539,383 | 0.116 | 4,666,994 | 0.494 | 16.3 | 69.7 | 351.2 | 0.6455 | 0.6138 | 78.4 | 0.0 |
| airlines.arff | nb | 1 | capymoa | 539,383 | 8.058 | 66,938 | 8.058 |  |  |  | 0.6455 | 0.6138 | 2,424.1 | – |
| airlines.arff | nb | 1 | river | 539,383 | 40.594 | 13,287 | 41.642 |  |  |  | 0.6067 | 0.5412 | 484.7 | 0.0 |
| airlines.arff | ozabag (10) | 1 | fugaxml | 100,000 | 0.562 | 177,911 | 0.927 | 6.2 | 10.2 | 60.6 | 0.6647 | 0.6003 | 317.7 | 251.0 |
| airlines.arff | ozabag (10) | 1 | capymoa | 100,000 | 5.754 | 17,379 | 5.754 |  |  |  | 0.6641 | 0.6009 | 1,674.1 | – |
| airlines.arff | ozabag (10) | 1 | river | 100,000 | 34.081 | 2,934 | 34.570 |  |  |  | 0.6439 | 0.5758 | 936.8 | 552.7 |
| covtype.arff | arf (100) | 1 | fugaxml | 50,000 | 13.178 | 3,794 | 14.218 | 6.9 | 7.5 | 68.2 | 0.9202 | 0.8669 | 349.9 | 64.9 |
| covtype.arff | arf (100) | 1 | capymoa | 50,000 | 98.748 | 506 | 98.748 |  |  |  | 0.9150 | 0.8583 | 1,489.3 | – |
| covtype.arff | arf (100) | 1 | river | 50,000 | 898.220 | 56 | 899.479 |  |  |  | 0.9091 | 0.8416 | 753.5 | 57.1 |
| covtype.arff | arf (100) | 4 | fugaxml | 50,000 | 3.756 | 13,314 | 4.807 | 12.7 | 16.3 |  | 0.9202 | 0.8669 | 419.2 | 64.9 |
| covtype.arff | arf (100) | 4 | capymoa | 50,000 | 61.219 | 817 | 61.219 |  |  |  | 0.9150 | 0.8583 | 1,922.5 | – |
| covtype.arff | ht | 1 | fugaxml | 581,012 | 1.099 | 528,807 | 2.148 | 3.3 | 6.4 | 62.9 | 0.8064 | 0.6880 | 342.4 | 2.0 |
| covtype.arff | ht | 1 | capymoa | 581,012 | 7.020 | 82,762 | 7.020 |  |  |  | 0.8058 | 0.6874 | 841.0 | – |
| covtype.arff | ht | 1 | river | 581,012 | 69.089 | 8,410 | 73.420 |  |  |  | 0.7544 | 0.5814 | 2,514.8 | 26.1 |
| covtype.arff | nb | 1 | fugaxml | 581,012 | 1.648 | 352,565 | 2.728 | 2.0 | 3.3 | 68.9 | 0.6052 | 0.4912 | 342.4 | 0.0 |
| covtype.arff | nb | 1 | capymoa | 581,012 | 5.427 | 107,066 | 5.427 |  |  |  | 0.6052 | 0.4912 | 752.7 | – |
| covtype.arff | nb | 1 | river | 581,012 | 113.471 | 5,120 | 117.938 |  |  |  | 0.4877 | 0.0950 | 2,506.0 | 1.1 |
| covtype.arff | ozabag (10) | 1 | fugaxml | 100,000 | 1.574 | 63,519 | 2.632 | 2.3 | 3.9 | 88.1 | 0.8462 | 0.7150 | 342.4 | 3.0 |
| covtype.arff | ozabag (10) | 1 | capymoa | 100,000 | 6.114 | 16,357 | 6.114 |  |  |  | 0.8443 | 0.7137 | 708.5 | – |
| covtype.arff | ozabag (10) | 1 | river | 100,000 | 138.626 | 721 | 140.188 |  |  |  | 0.8210 | 0.6324 | 756.1 | 32.4 |
| electricity.arff | arf (100) | 1 | fugaxml | 45,312 | 3.142 | 14,421 | 3.167 | 14.2 | 14.4 | 115.6 | 0.9082 | 0.9056 | 50.0 | 9.6 |
| electricity.arff | arf (100) | 1 | capymoa | 45,312 | 45.125 | 1,004 | 45.125 |  |  |  | 0.9009 | 0.8982 | 1,380.1 | – |
| electricity.arff | arf (100) | 1 | river | 45,312 | 363.379 | 125 | 363.459 |  |  |  | 0.9066 | 0.9041 | 557.2 | 179.2 |
| electricity.arff | arf (100) | 4 | fugaxml | 45,312 | 0.915 | 49,525 | 0.940 | 25.0 | 25.7 |  | 0.9082 | 0.9056 | 70.0 | 9.6 |
| electricity.arff | arf (100) | 4 | capymoa | 45,312 | 23.535 | 1,925 | 23.535 |  |  |  | 0.9009 | 0.8982 | 1,826.9 | – |
| electricity.arff | ht | 1 | fugaxml | 45,312 | 0.011 | 3,959,599 | 0.037 | 4.3 | 13.8 | 114.3 | 0.7922 | 0.7865 | 34.4 | 0.0 |
| electricity.arff | ht | 1 | capymoa | 45,312 | 0.158 | 287,531 | 0.158 |  |  |  | 0.7920 | 0.7861 | 589.7 | – |
| electricity.arff | ht | 1 | river | 45,312 | 1.308 | 34,652 | 1.387 |  |  |  | 0.7865 | 0.7815 | 146.1 | 1.6 |
| electricity.arff | nb | 1 | fugaxml | 45,312 | 0.008 | 5,332,181 | 0.037 | 3.4 | 14.8 | 407.5 | 0.7338 | 0.7040 | 34.3 | 0.0 |
| electricity.arff | nb | 1 | capymoa | 45,312 | 0.126 | 360,713 | 0.126 |  |  |  | 0.7336 | 0.7039 | 541.6 | – |
| electricity.arff | nb | 1 | river | 45,312 | 3.463 | 13,086 | 3.542 |  |  |  | 0.7288 | 0.6988 | 145.1 | 0.0 |
| electricity.arff | ozabag (10) | 1 | fugaxml | 45,312 | 0.106 | 429,372 | 0.131 | 4.7 | 5.8 | 125.7 | 0.8271 | 0.8224 | 34.6 | 0.5 |
| electricity.arff | ozabag (10) | 1 | capymoa | 45,312 | 0.608 | 74,512 | 0.608 |  |  |  | 0.8245 | 0.8195 | 728.5 | – |
| electricity.arff | ozabag (10) | 1 | river | 45,312 | 13.270 | 3,414 | 13.348 |  |  |  | 0.8181 | 0.8132 | 161.9 | 18.1 |

## Spread of the repetitions

Seconds of each run over its repetitions: median, lowest, highest, and (highest - lowest) / median. Ensembles use seed 1, 2, ... in successive repetitions; the other models have no random numbers. Every run is a fresh process with one BLAS thread; `threads` is the thread budget given to the model.

| mode | dataset | model | threads | library | repetitions | median s | min s | max s | spread |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| prequential | airlines.arff | arf (100) | 1 | fugaxml | 5 | 11.851 | 11.804 | 12.294 | 4 % |
| prequential | airlines.arff | arf (100) | 1 | capymoa | 3 | 179.905 | 179.722 | 181.243 | 1 % |
| prequential | airlines.arff | arf (100) | 1 | river | 3 | 935.756 | 918.476 | 937.556 | 2 % |
| prequential | airlines.arff | arf (100) | 4 | fugaxml | 5 | 4.515 | 4.390 | 5.090 | 16 % |
| prequential | airlines.arff | ht | 1 | fugaxml | 5 | 0.222 | 0.221 | 0.230 | 4 % |
| prequential | airlines.arff | ht | 1 | capymoa | 3 | 7.319 | 6.961 | 8.351 | 19 % |
| prequential | airlines.arff | ht | 1 | river | 3 | 16.453 | 16.426 | 16.543 | 1 % |
| prequential | airlines.arff | nb | 1 | fugaxml | 5 | 0.116 | 0.115 | 0.117 | 2 % |
| prequential | airlines.arff | nb | 1 | capymoa | 3 | 8.058 | 7.170 | 13.079 | 73 % |
| prequential | airlines.arff | nb | 1 | river | 3 | 40.594 | 40.381 | 40.659 | 1 % |
| prequential | airlines.arff | ozabag (10) | 1 | fugaxml | 5 | 0.562 | 0.544 | 0.598 | 10 % |
| prequential | airlines.arff | ozabag (10) | 1 | capymoa | 3 | 5.754 | 5.663 | 5.774 | 2 % |
| prequential | airlines.arff | ozabag (10) | 1 | river | 3 | 34.081 | 33.854 | 34.296 | 1 % |
| prequential | covtype.arff | arf (100) | 1 | fugaxml | 5 | 13.178 | 13.078 | 13.294 | 2 % |
| prequential | covtype.arff | arf (100) | 1 | capymoa | 3 | 98.748 | 98.189 | 98.820 | 1 % |
| prequential | covtype.arff | arf (100) | 1 | river | 3 | 898.220 | 891.638 | 900.946 | 1 % |
| prequential | covtype.arff | arf (100) | 4 | fugaxml | 5 | 3.756 | 3.715 | 3.777 | 2 % |
| prequential | covtype.arff | arf (100) | 4 | capymoa | 3 | 61.219 | 61.099 | 61.552 | 1 % |
| prequential | covtype.arff | ht | 1 | fugaxml | 5 | 1.099 | 1.097 | 1.100 | 0 % |
| prequential | covtype.arff | ht | 1 | capymoa | 3 | 7.020 | 7.002 | 7.026 | 0 % |
| prequential | covtype.arff | ht | 1 | river | 3 | 69.089 | 68.771 | 69.182 | 1 % |
| prequential | covtype.arff | nb | 1 | fugaxml | 5 | 1.648 | 1.643 | 1.656 | 1 % |
| prequential | covtype.arff | nb | 1 | capymoa | 3 | 5.427 | 5.401 | 5.482 | 1 % |
| prequential | covtype.arff | nb | 1 | river | 3 | 113.471 | 113.119 | 113.532 | 0 % |
| prequential | covtype.arff | ozabag (10) | 1 | fugaxml | 5 | 1.574 | 1.536 | 1.587 | 3 % |
| prequential | covtype.arff | ozabag (10) | 1 | capymoa | 3 | 6.114 | 5.989 | 6.141 | 2 % |
| prequential | covtype.arff | ozabag (10) | 1 | river | 3 | 138.626 | 138.529 | 141.216 | 2 % |
| prequential | electricity.arff | arf (100) | 1 | fugaxml | 5 | 3.142 | 3.129 | 3.165 | 1 % |
| prequential | electricity.arff | arf (100) | 1 | capymoa | 3 | 45.125 | 45.024 | 45.140 | 0 % |
| prequential | electricity.arff | arf (100) | 1 | river | 3 | 363.379 | 361.302 | 363.393 | 1 % |
| prequential | electricity.arff | arf (100) | 4 | fugaxml | 5 | 0.915 | 0.900 | 0.924 | 3 % |
| prequential | electricity.arff | arf (100) | 4 | capymoa | 3 | 23.535 | 23.194 | 23.563 | 2 % |
| prequential | electricity.arff | ht | 1 | fugaxml | 5 | 0.011 | 0.011 | 0.012 | 1 % |
| prequential | electricity.arff | ht | 1 | capymoa | 3 | 0.158 | 0.152 | 0.245 | 59 % |
| prequential | electricity.arff | ht | 1 | river | 3 | 1.308 | 1.299 | 1.309 | 1 % |
| prequential | electricity.arff | nb | 1 | fugaxml | 5 | 0.008 | 0.008 | 0.009 | 1 % |
| prequential | electricity.arff | nb | 1 | capymoa | 3 | 0.126 | 0.124 | 0.173 | 38 % |
| prequential | electricity.arff | nb | 1 | river | 3 | 3.463 | 3.355 | 3.480 | 4 % |
| prequential | electricity.arff | ozabag (10) | 1 | fugaxml | 5 | 0.106 | 0.105 | 0.107 | 2 % |
| prequential | electricity.arff | ozabag (10) | 1 | capymoa | 3 | 0.608 | 0.562 | 0.637 | 12 % |
| prequential | electricity.arff | ozabag (10) | 1 | river | 3 | 13.270 | 13.229 | 13.283 | 0 % |

## CPU and memory used (prequential runs)

`CPU s` = user + system CPU time of every thread of the process (for CapyMOA that includes the JVM's JIT and garbage-collector threads) from the start of data reading to the end of the evaluation, median over repetitions; `wall s` is the matching elapsed time. `cores` = CPU s / wall s (average number of busy cores). `CPU µs/inst` = CPU s per instance. `× less CPU` / `× less RSS` = how many times less fugaxml uses. `peak RSS` = highest resident memory of the whole process (VmHWM; includes the interpreter, the loaded data set, the runtime and, for CapyMOA, its warm-up run and the JVM heap, whose size the JVM chooses from the machine's RAM). `RSS growth` = resident memory after a repetition minus before it (median; can be negative or 0 when memory freed by the previous repetition is reused). `process CPU s` = CPU of the whole process, all repetitions, start-up and warm-up included.

| dataset | model | threads | library | wall s | CPU s | cores | CPU µs/inst | × less CPU vs CapyMOA | × less CPU vs River | peak RSS MiB | × less RSS vs CapyMOA | × less RSS vs River | RSS growth MiB | model MiB | process CPU s |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf (100) | 1 | fugaxml | 12.226 | 12.225 | 1.00 | 244.50 | 21.8 | 76.6 | 2,579.2 | 1.8 | 2.3 | 30.6 | 1,570.4 | 60.8 |
| airlines.arff | arf (100) | 1 | capymoa | 179.905 | 266.950 | 1.48 | 5,339.00 |  |  | 4,615.7 |  |  | -1,319.2 | – | 1,027.7 |
| airlines.arff | arf (100) | 1 | river | 936.184 | 936.096 | 1.00 | 18,721.92 |  |  | 5,906.1 |  |  | 266.9 | 2,870.3 | 2,835.1 |
| airlines.arff | arf (100) | 4 | fugaxml | 4.881 | 15.749 | 3.23 | 314.98 |  |  | 4,850.4 |  |  | 444.4 | 1,570.4 | 80.8 |
| airlines.arff | ht | 1 | fugaxml | 0.591 | 0.592 | 1.00 | 1.10 | 17.9 | 29.6 | 111.8 | 13.4 | 4.9 | 0.8 | 31.0 | 1.6 |
| airlines.arff | ht | 1 | capymoa | 7.319 | 10.606 | 1.45 | 19.66 |  |  | 1,492.2 |  |  | 158.2 | – | 61.5 |
| airlines.arff | ht | 1 | river | 17.491 | 17.489 | 1.00 | 32.42 |  |  | 552.1 |  |  | 0.0 | 74.2 | 51.9 |
| airlines.arff | nb | 1 | fugaxml | 0.494 | 0.488 | 0.99 | 0.90 | 22.4 | 85.4 | 78.4 | 30.9 | 6.2 | 0.0 | 0.0 | 1.1 |
| airlines.arff | nb | 1 | capymoa | 8.058 | 10.941 | 1.36 | 20.28 |  |  | 2,424.1 |  |  | 392.2 | – | 58.8 |
| airlines.arff | nb | 1 | river | 41.642 | 41.639 | 1.00 | 77.20 |  |  | 484.7 |  |  | 0.0 | 0.0 | 123.3 |
| airlines.arff | ozabag (10) | 1 | fugaxml | 0.927 | 0.927 | 1.00 | 9.27 | 8.2 | 37.3 | 317.7 | 5.3 | 2.9 | 3.3 | 251.0 | 3.4 |
| airlines.arff | ozabag (10) | 1 | capymoa | 5.754 | 7.631 | 1.33 | 76.31 |  |  | 1,674.1 |  |  | 199.4 | – | 41.2 |
| airlines.arff | ozabag (10) | 1 | river | 34.570 | 34.562 | 1.00 | 345.62 |  |  | 936.8 |  |  | 14.8 | 552.7 | 109.7 |
| covtype.arff | arf (100) | 1 | fugaxml | 14.218 | 14.217 | 1.00 | 284.34 | 8.5 | 63.3 | 349.9 | 4.3 | 2.2 | -0.7 | 64.9 | 67.1 |
| covtype.arff | arf (100) | 1 | capymoa | 98.748 | 120.272 | 1.22 | 2,405.43 |  |  | 1,489.3 |  |  | 13.7 | – | 488.9 |
| covtype.arff | arf (100) | 1 | river | 899.479 | 899.406 | 1.00 | 17,988.11 |  |  | 753.5 |  |  | 26.2 | 57.1 | 2,693.3 |
| covtype.arff | arf (100) | 4 | fugaxml | 4.807 | 15.378 | 3.20 | 307.56 | 9.4 |  | 419.2 | 4.6 |  | 28.2 | 64.9 | 72.7 |
| covtype.arff | arf (100) | 4 | capymoa | 61.219 | 144.512 | 2.36 | 2,890.24 |  |  | 1,922.5 |  |  | -66.6 | – | 596.6 |
| covtype.arff | ht | 1 | fugaxml | 2.148 | 2.148 | 1.00 | 3.70 | 5.0 | 34.2 | 342.4 | 2.5 | 7.3 | 1.9 | 2.0 | 6.7 |
| covtype.arff | ht | 1 | capymoa | 7.020 | 10.705 | 1.52 | 18.43 |  |  | 841.0 |  |  | 13.6 | – | 61.9 |
| covtype.arff | ht | 1 | river | 73.420 | 73.414 | 1.00 | 126.36 |  |  | 2,514.8 |  |  | 0.3 | 26.1 | 212.6 |
| covtype.arff | nb | 1 | fugaxml | 2.728 | 2.711 | 0.99 | 4.67 | 3.2 | 43.5 | 342.4 | 2.2 | 7.3 | 3.7 | 0.0 | 9.5 |
| covtype.arff | nb | 1 | capymoa | 5.427 | 8.741 | 1.61 | 15.04 |  |  | 752.7 |  |  | 13.8 | – | 50.9 |
| covtype.arff | nb | 1 | river | 117.938 | 117.924 | 1.00 | 202.96 |  |  | 2,506.0 |  |  | 3.9 | 1.1 | 345.6 |
| covtype.arff | ozabag (10) | 1 | fugaxml | 2.632 | 2.632 | 1.00 | 26.32 | 2.8 | 53.3 | 342.4 | 2.1 | 2.2 | 0.4 | 3.0 | 9.1 |
| covtype.arff | ozabag (10) | 1 | capymoa | 6.114 | 7.455 | 1.22 | 74.55 |  |  | 708.5 |  |  | 2.5 | – | 40.3 |
| covtype.arff | ozabag (10) | 1 | river | 140.188 | 140.162 | 1.00 | 1,401.62 |  |  | 756.1 |  |  | 14.0 | 32.4 | 420.9 |
| electricity.arff | arf (100) | 1 | fugaxml | 3.167 | 3.167 | 1.00 | 69.89 | 17.4 | 114.7 | 50.0 | 27.6 | 11.1 | 1.2 | 9.6 | 15.8 |
| electricity.arff | arf (100) | 1 | capymoa | 45.125 | 54.987 | 1.22 | 1,213.52 |  |  | 1,380.1 |  |  | 1.5 | – | 234.7 |
| electricity.arff | arf (100) | 1 | river | 363.459 | 363.398 | 1.00 | 8,019.92 |  |  | 557.2 |  |  | 38.2 | 179.2 | 1,090.3 |
| electricity.arff | arf (100) | 4 | fugaxml | 0.940 | 3.462 | 3.68 | 76.40 | 18.1 |  | 70.0 | 26.1 |  | 1.7 | 9.6 | 17.3 |
| electricity.arff | arf (100) | 4 | capymoa | 23.535 | 62.831 | 2.67 | 1,386.64 |  |  | 1,826.9 |  |  | 12.9 | – | 271.1 |
| electricity.arff | ht | 1 | fugaxml | 0.037 | 0.037 | 1.00 | 0.81 | 11.8 | 37.7 | 34.4 | 17.2 | 4.2 | 0.0 | 0.0 | 0.1 |
| electricity.arff | ht | 1 | capymoa | 0.158 | 0.435 | 2.76 | 9.59 |  |  | 589.7 |  |  | 37.8 | – | 9.2 |
| electricity.arff | ht | 1 | river | 1.387 | 1.387 | 1.00 | 30.61 |  |  | 146.1 |  |  | 0.3 | 1.6 | 4.5 |
| electricity.arff | nb | 1 | fugaxml | 0.037 | 0.034 | 0.93 | 0.76 | 9.8 | 103.3 | 34.3 | 15.8 | 4.2 | 0.0 | 0.0 | 0.1 |
| electricity.arff | nb | 1 | capymoa | 0.126 | 0.336 | 2.67 | 7.41 |  |  | 541.6 |  |  | 1.2 | – | 6.8 |
| electricity.arff | nb | 1 | river | 3.542 | 3.542 | 1.00 | 78.16 |  |  | 145.1 |  |  | 0.3 | 0.0 | 10.9 |
| electricity.arff | ozabag (10) | 1 | fugaxml | 0.131 | 0.131 | 1.00 | 2.88 | 10.7 | 102.1 | 34.6 | 21.0 | 4.7 | 0.0 | 0.5 | 0.6 |
| electricity.arff | ozabag (10) | 1 | capymoa | 0.608 | 1.401 | 2.30 | 30.92 |  |  | 728.5 |  |  | 53.4 | – | 13.6 |
| electricity.arff | ozabag (10) | 1 | river | 13.348 | 13.347 | 1.00 | 294.56 |  |  | 161.9 |  |  | 0.8 | 18.1 | 40.5 |

## Accuracy over time (10 consecutive windows, first repetition)

| dataset | model | threads | library | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 | w9 | w10 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| airlines.arff | arf | 1 | fugaxml | 0.671 | 0.608 | 0.621 | 0.672 | 0.694 | 0.667 | 0.648 | 0.735 | 0.698 | 0.663 |
| airlines.arff | arf | 1 | capymoa | 0.669 | 0.592 | 0.613 | 0.674 | 0.696 | 0.662 | 0.636 | 0.727 | 0.695 | 0.651 |
| airlines.arff | arf | 1 | river | 0.666 | 0.593 | 0.610 | 0.608 | 0.645 | 0.662 | 0.637 | 0.765 | 0.682 | 0.659 |
| airlines.arff | arf | 4 | fugaxml | 0.671 | 0.608 | 0.621 | 0.672 | 0.694 | 0.667 | 0.648 | 0.735 | 0.698 | 0.663 |
| airlines.arff | ht | 1 | fugaxml | 0.669 | 0.683 | 0.703 | 0.644 | 0.647 | 0.616 | 0.639 | 0.654 | 0.622 | 0.634 |
| airlines.arff | ht | 1 | capymoa | 0.668 | 0.682 | 0.703 | 0.644 | 0.647 | 0.615 | 0.639 | 0.654 | 0.622 | 0.634 |
| airlines.arff | ht | 1 | river | 0.640 | 0.665 | 0.696 | 0.632 | 0.636 | 0.603 | 0.625 | 0.652 | 0.612 | 0.626 |
| airlines.arff | nb | 1 | fugaxml | 0.695 | 0.682 | 0.695 | 0.640 | 0.640 | 0.607 | 0.633 | 0.642 | 0.604 | 0.618 |
| airlines.arff | nb | 1 | capymoa | 0.694 | 0.682 | 0.695 | 0.640 | 0.640 | 0.607 | 0.633 | 0.642 | 0.604 | 0.618 |
| airlines.arff | nb | 1 | river | 0.658 | 0.656 | 0.689 | 0.607 | 0.593 | 0.558 | 0.574 | 0.611 | 0.558 | 0.564 |
| airlines.arff | ozabag | 1 | fugaxml | 0.634 | 0.627 | 0.655 | 0.696 | 0.681 | 0.706 | 0.690 | 0.657 | 0.662 | 0.643 |
| airlines.arff | ozabag | 1 | capymoa | 0.632 | 0.632 | 0.652 | 0.697 | 0.679 | 0.698 | 0.683 | 0.653 | 0.665 | 0.644 |
| airlines.arff | ozabag | 1 | river | 0.616 | 0.592 | 0.633 | 0.673 | 0.658 | 0.680 | 0.663 | 0.640 | 0.649 | 0.627 |
| covtype.arff | arf | 1 | fugaxml | 0.827 | 0.817 | 0.776 | 0.939 | 0.975 | 0.961 | 0.959 | 0.979 | 0.976 | 0.991 |
| covtype.arff | arf | 1 | capymoa | 0.816 | 0.803 | 0.768 | 0.935 | 0.973 | 0.959 | 0.956 | 0.977 | 0.976 | 0.987 |
| covtype.arff | arf | 1 | river | 0.796 | 0.799 | 0.729 | 0.937 | 0.974 | 0.961 | 0.959 | 0.978 | 0.975 | 0.988 |
| covtype.arff | arf | 4 | fugaxml | 0.827 | 0.817 | 0.776 | 0.939 | 0.975 | 0.961 | 0.959 | 0.979 | 0.976 | 0.991 |
| covtype.arff | arf | 4 | capymoa | 0.816 | 0.803 | 0.768 | 0.935 | 0.973 | 0.959 | 0.956 | 0.977 | 0.976 | 0.987 |
| covtype.arff | ht | 1 | fugaxml | 0.803 | 0.872 | 0.878 | 0.868 | 0.753 | 0.776 | 0.764 | 0.810 | 0.736 | 0.804 |
| covtype.arff | ht | 1 | capymoa | 0.803 | 0.871 | 0.877 | 0.867 | 0.753 | 0.775 | 0.763 | 0.810 | 0.736 | 0.802 |
| covtype.arff | ht | 1 | river | 0.720 | 0.876 | 0.836 | 0.795 | 0.740 | 0.725 | 0.684 | 0.795 | 0.661 | 0.714 |
| covtype.arff | nb | 1 | fugaxml | 0.760 | 0.744 | 0.690 | 0.594 | 0.521 | 0.473 | 0.532 | 0.603 | 0.563 | 0.571 |
| covtype.arff | nb | 1 | capymoa | 0.760 | 0.744 | 0.690 | 0.594 | 0.521 | 0.473 | 0.532 | 0.603 | 0.563 | 0.571 |
| covtype.arff | nb | 1 | river | 0.596 | 0.777 | 0.714 | 0.441 | 0.371 | 0.440 | 0.430 | 0.301 | 0.387 | 0.420 |
| covtype.arff | ozabag | 1 | fugaxml | 0.643 | 0.752 | 0.799 | 0.860 | 0.920 | 0.914 | 0.874 | 0.869 | 0.901 | 0.935 |
| covtype.arff | ozabag | 1 | capymoa | 0.643 | 0.740 | 0.801 | 0.856 | 0.919 | 0.912 | 0.891 | 0.869 | 0.897 | 0.931 |
| covtype.arff | ozabag | 1 | river | 0.596 | 0.597 | 0.761 | 0.742 | 0.850 | 0.918 | 0.879 | 0.863 | 0.883 | 0.913 |
| electricity.arff | arf | 1 | fugaxml | 0.919 | 0.912 | 0.919 | 0.912 | 0.906 | 0.897 | 0.891 | 0.900 | 0.907 | 0.918 |
| electricity.arff | arf | 1 | capymoa | 0.903 | 0.906 | 0.909 | 0.902 | 0.900 | 0.894 | 0.879 | 0.896 | 0.900 | 0.916 |
| electricity.arff | arf | 1 | river | 0.928 | 0.911 | 0.916 | 0.910 | 0.907 | 0.900 | 0.887 | 0.895 | 0.897 | 0.917 |
| electricity.arff | arf | 4 | fugaxml | 0.919 | 0.912 | 0.919 | 0.912 | 0.906 | 0.897 | 0.891 | 0.900 | 0.907 | 0.918 |
| electricity.arff | arf | 4 | capymoa | 0.903 | 0.906 | 0.909 | 0.902 | 0.900 | 0.894 | 0.879 | 0.896 | 0.900 | 0.916 |
| electricity.arff | ht | 1 | fugaxml | 0.883 | 0.849 | 0.836 | 0.778 | 0.810 | 0.793 | 0.722 | 0.681 | 0.750 | 0.819 |
| electricity.arff | ht | 1 | capymoa | 0.882 | 0.850 | 0.837 | 0.775 | 0.810 | 0.791 | 0.722 | 0.682 | 0.752 | 0.819 |
| electricity.arff | ht | 1 | river | 0.870 | 0.856 | 0.836 | 0.783 | 0.829 | 0.790 | 0.723 | 0.665 | 0.697 | 0.814 |
| electricity.arff | nb | 1 | fugaxml | 0.802 | 0.782 | 0.772 | 0.750 | 0.692 | 0.690 | 0.634 | 0.660 | 0.772 | 0.783 |
| electricity.arff | nb | 1 | capymoa | 0.802 | 0.782 | 0.772 | 0.749 | 0.692 | 0.690 | 0.634 | 0.660 | 0.772 | 0.783 |
| electricity.arff | nb | 1 | river | 0.798 | 0.782 | 0.778 | 0.734 | 0.663 | 0.692 | 0.633 | 0.659 | 0.766 | 0.782 |
| electricity.arff | ozabag | 1 | fugaxml | 0.889 | 0.871 | 0.867 | 0.846 | 0.868 | 0.812 | 0.802 | 0.746 | 0.755 | 0.845 |
| electricity.arff | ozabag | 1 | capymoa | 0.882 | 0.868 | 0.859 | 0.799 | 0.862 | 0.806 | 0.787 | 0.741 | 0.782 | 0.855 |
| electricity.arff | ozabag | 1 | river | 0.881 | 0.864 | 0.868 | 0.815 | 0.835 | 0.812 | 0.770 | 0.724 | 0.774 | 0.842 |

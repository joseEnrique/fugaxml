# rustystream vs CapyMOA vs River

Generated 2026-11-27T18:07:28Z on `QEMU Virtual CPU version 2.5+` (16 vCPU, 7747 MiB RAM), Linux-6.1.0-54-amd64-x86_64-with-glibc2.36.
Versions: rustystream 0.1.0, CapyMOA 0.15.1 (openjdk version "21.0.13.1" 2026-11-17 LTS), River 0.27.0, Python 3.11.2, NumPy 2.4.6, rustc 1.100.0 (0ef1bc386 2026-11-09).

Times are medians over the repetitions of a run (rustystream 5, CapyMOA 3 after 1 discarded JVM warm-up run, River 1). `inst/s` = instances / seconds. The `×` columns say how many times faster rustystream is. CapyMOA's seconds include parsing the ARFF file (MOA reads it lazily inside the loop) while rustystream's `seconds` do not, so the fair comparison is `× CapyMOA (end-to-end)`: rustystream's file reading plus evaluation against CapyMOA's seconds. `loop only` ignores rustystream's reading time. Accuracy and macro-F1 are computed by the same Python function from each library's stored predictions (mean over repetitions; ensembles use a different seed per repetition). `rustystream-moa` is rustystream with its MOA-compatibility switches on (see docs/DECISIONS.md); it exists to check predictive equivalence, its speed is the same as the default mode.

## Prequential evaluation (predict, score, train per instance)

| dataset | model | threads | library | instances | seconds | inst/s | end-to-end s | × CapyMOA (end-to-end) | × CapyMOA (loop only) | × River | accuracy | macro-F1 | peak RSS MiB | model MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | rustystream | 200,000 | 0.053 | 3,781,361 | 0.169 | 2.9 | 9.3 | 147.0 | 0.9065 | 0.9027 | 52.5 | 0.1 |
| mixed.arff | ht | 1 | rustystream-moa | 200,000 | 0.051 | 3,920,353 | 0.167 |  |  |  | 0.9062 | 0.9024 | 52.5 | 0.1 |
| mixed.arff | ht | 1 | capymoa | 200,000 | 0.492 | 406,345 | 0.492 |  |  |  | 0.9062 | 0.9024 | 589.4 | – |
| mixed.arff | ht | 1 | river | 200,000 | 7.773 | 25,730 | 8.090 |  |  |  | 0.9090 | 0.9044 | 243.6 | 4.9 |
| mixed.arff | nb | 1 | rustystream | 200,000 | 0.046 | 4,345,292 | 0.162 | 2.5 | 8.7 | 333.7 | 0.7831 | 0.7779 | 52.4 | 0.0 |
| mixed.arff | nb | 1 | capymoa | 200,000 | 0.399 | 501,548 | 0.399 |  |  |  | 0.7831 | 0.7779 | 575.6 | – |
| mixed.arff | nb | 1 | river | 200,000 | 15.360 | 13,021 | 15.681 |  |  |  | 0.7951 | 0.7861 | 241.1 | 0.1 |
| rbf20.arff | arf (100) | 1 | rustystream | 100,000 | 25.136 | 3,978 | 25.559 | 4.6 | 4.6 | 4.9 | 0.9934 | 0.9935 | 136.2 | 47.6 |
| rbf20.arff | arf (100) | 1 | rustystream-moa | 100,000 | 24.027 | 4,162 | 24.452 |  |  |  | 0.9916 | 0.9915 | 135.4 | 48.0 |
| rbf20.arff | arf (100) | 1 | capymoa | 100,000 | 116.702 | 857 | 116.702 |  |  |  | 0.9878 | 0.9877 | 1,116.7 | – |
| rbf20.arff | arf (100) | 1 | river | 100,000 | 122.588 | 816 | 123.219 |  |  |  | 0.9521 | 0.9520 | 281.9 | 2.6 |
| rbf20.arff | arf (100) | 4 | rustystream | 100,000 | 6.993 | 14,300 | 7.413 | 8.9 | 9.4 |  | 0.9934 | 0.9935 | 143.2 | 47.6 |
| rbf20.arff | arf (100) | 4 | capymoa | 100,000 | 65.997 | 1,515 | 65.997 |  |  |  | 0.9878 | 0.9877 | 1,413.6 | – |
| rbf20.arff | ht | 1 | rustystream | 200,000 | 0.152 | 1,316,378 | 0.576 | 4.9 | 18.6 | 97.2 | 0.8607 | 0.8599 | 135.4 | 0.2 |
| rbf20.arff | ht | 1 | rustystream-moa | 200,000 | 0.155 | 1,286,970 | 0.586 |  |  |  | 0.8604 | 0.8596 | 136.2 | 0.2 |
| rbf20.arff | ht | 1 | capymoa | 200,000 | 2.826 | 70,774 | 2.826 |  |  |  | 0.8603 | 0.8595 | 605.1 | – |
| rbf20.arff | ht | 1 | river | 200,000 | 14.773 | 13,538 | 15.621 |  |  |  | 0.8508 | 0.8502 | 416.7 | 8.1 |
| rbf20.arff | nb | 1 | rustystream | 200,000 | 0.109 | 1,840,454 | 0.543 | 4.0 | 19.9 | 208.6 | 0.4375 | 0.4235 | 135.5 | 0.0 |
| rbf20.arff | nb | 1 | capymoa | 200,000 | 2.161 | 92,536 | 2.161 |  |  |  | 0.4375 | 0.4235 | 631.5 | – |
| rbf20.arff | nb | 1 | river | 200,000 | 22.671 | 8,822 | 23.522 |  |  |  | 0.4375 | 0.4235 | 410.6 | 0.3 |
| rbf20.arff | ozabag (10) | 1 | rustystream | 100,000 | 0.739 | 135,379 | 1.168 | 4.9 | 7.7 | 102.0 | 0.9183 | 0.9196 | 135.4 | 0.9 |
| rbf20.arff | ozabag (10) | 1 | rustystream-moa | 100,000 | 0.716 | 139,570 | 1.138 |  |  |  | 0.9181 | 0.9194 | 136.2 | 0.9 |
| rbf20.arff | ozabag (10) | 1 | capymoa | 100,000 | 5.709 | 17,517 | 5.709 |  |  |  | 0.9186 | 0.9196 | 587.9 | – |
| rbf20.arff | ozabag (10) | 1 | river | 100,000 | 75.379 | 1,327 | 76.018 |  |  |  | 0.9213 | 0.9228 | 320.7 | 43.9 |
| sea.arff | arf (100) | 1 | rustystream | 100,000 | 6.865 | 14,566 | 6.954 | 6.5 | 6.6 | 8.6 | 0.8929 | 0.8856 | 86.4 | 32.7 |
| sea.arff | arf (100) | 1 | rustystream-moa | 100,000 | 6.469 | 15,459 | 6.565 |  |  |  | 0.8922 | 0.8849 | 87.0 | 32.8 |
| sea.arff | arf (100) | 1 | capymoa | 100,000 | 45.507 | 2,197 | 45.507 |  |  |  | 0.8922 | 0.8848 | 1,278.0 | – |
| sea.arff | arf (100) | 1 | river | 100,000 | 58.951 | 1,696 | 59.128 |  |  |  | 0.8919 | 0.8845 | 191.6 | 15.8 |
| sea.arff | arf (100) | 4 | rustystream | 100,000 | 1.941 | 51,507 | 2.030 | 14.6 | 15.2 |  | 0.8929 | 0.8856 | 141.1 | 32.7 |
| sea.arff | arf (100) | 4 | capymoa | 100,000 | 29.569 | 3,382 | 29.569 |  |  |  | 0.8922 | 0.8848 | 1,660.1 | – |
| sea.arff | ht | 1 | rustystream | 200,000 | 0.033 | 6,070,587 | 0.120 | 9.7 | 35.2 | 121.2 | 0.8473 | 0.8353 | 46.3 | 0.0 |
| sea.arff | ht | 1 | rustystream-moa | 200,000 | 0.032 | 6,257,721 | 0.119 |  |  |  | 0.8472 | 0.8351 | 46.3 | 0.0 |
| sea.arff | ht | 1 | capymoa | 200,000 | 1.159 | 172,527 | 1.159 |  |  |  | 0.8472 | 0.8351 | 809.7 | – |
| sea.arff | ht | 1 | river | 200,000 | 3.993 | 50,084 | 4.244 |  |  |  | 0.8462 | 0.8341 | 202.4 | 1.5 |
| sea.arff | nb | 1 | rustystream | 200,000 | 0.024 | 8,460,439 | 0.113 | 9.7 | 46.1 | 659.6 | 0.8368 | 0.8201 | 46.2 | 0.0 |
| sea.arff | nb | 1 | capymoa | 200,000 | 1.090 | 183,548 | 1.090 |  |  |  | 0.8368 | 0.8201 | 799.5 | – |
| sea.arff | nb | 1 | river | 200,000 | 15.593 | 12,826 | 15.847 |  |  |  | 0.8368 | 0.8201 | 202.7 | 0.0 |
| sea.arff | ozabag (10) | 1 | rustystream | 100,000 | 0.153 | 655,409 | 0.240 | 3.4 | 5.4 | 134.2 | 0.8754 | 0.8656 | 46.3 | 0.3 |
| sea.arff | ozabag (10) | 1 | rustystream-moa | 100,000 | 0.150 | 666,909 | 0.238 |  |  |  | 0.8752 | 0.8654 | 46.3 | 0.3 |
| sea.arff | ozabag (10) | 1 | capymoa | 100,000 | 0.821 | 121,785 | 0.821 |  |  |  | 0.8751 | 0.8653 | 754.1 | – |
| sea.arff | ozabag (10) | 1 | river | 100,000 | 20.479 | 4,883 | 20.651 |  |  |  | 0.8739 | 0.8639 | 169.6 | 8.7 |

## Training only

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | ht | rustystream | 50,000 | 0.035 | 1,439,533 | 8.3 | 62.9 |
| rbf20.arff | ht | capymoa | 50,000 | 0.290 | 172,669 |  |  |
| rbf20.arff | ht | river | 50,000 | 2.185 | 22,881 |  |  |

## Prediction only (model trained on the same rows first)

| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | ht | rustystream | 50,000 | 0.022 | 2,297,743 | 28.3 | 63.2 |
| rbf20.arff | ht | capymoa | 50,000 | 0.616 | 81,173 |  |  |
| rbf20.arff | ht | river | 50,000 | 1.376 | 36,343 |  |  |

## Per-sample latency, predict + learn through each library's single-sample Python API

| dataset | model | library | instances | p50 µs | p95 µs | p99 µs | max µs |
|---|---|---|---:|---:|---:|---:|---:|
| rbf20.arff | arf (100) | rustystream | 5,000 | 344.65 | 455.87 | 499.39 | 612 |
| rbf20.arff | arf (100) | capymoa | 5,000 | 1,467.08 | 2,381.07 | 3,717.17 | 53,882 |
| rbf20.arff | arf (100) | river | 5,000 | 1,221.42 | 1,450.97 | 1,585.45 | 2,212 |
| rbf20.arff | ht | rustystream | 20,000 | 1.21 | 1.25 | 1.29 | 48 |
| rbf20.arff | ht | capymoa | 20,000 | 12.54 | 18.55 | 25.45 | 4,010 |
| rbf20.arff | ht | river | 20,000 | 66.56 | 71.73 | 99.27 | 1,119 |

## Accuracy over time (10 consecutive windows, first repetition)

| dataset | model | threads | library | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 | w9 | w10 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed.arff | ht | 1 | rustystream | 0.881 | 0.899 | 0.899 | 0.903 | 0.910 | 0.916 | 0.914 | 0.913 | 0.912 | 0.917 |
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
| rustystream | 0.000 | 0.424 | `read_arff` parses the whole file into a float64 matrix |
| capymoa | 1.353 | 1.652 | import includes JVM start; MOA parses rows lazily, so the figure is a pass with the `NoChange` learner (best of 3) |
| river | 0.514 | 0.848 | ARFF parsed by rustystream, then converted to one dict per row (River's input format) |

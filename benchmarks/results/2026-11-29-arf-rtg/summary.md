# ARF100 on RTG_2abrupt (100 000 instances): MOA vs CapyMOA vs River vs rustystream

Generated 2026-11-29T19:46:13Z on `QEMU Virtual CPU version 2.5+` (16 vCPU, 7747 MiB RAM). CapyMOA 0.15.1 (openjdk version "21.0.13.1" 2026-11-17 LTS), River 0.27.0, rustystream 0.1.0.

Wall time from start to end of the prequential evaluation, data reading included (MOA: whole Java process). Median over repetitions; accuracy = mean. CapyMOA runs after one discarded JVM warm-up run.

| library | threads | reps | wall time | median s | min–max s | × faster than MOA | accuracy | CPU s | peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| capymoa | 1 | 3 | 4.0 min | 242.2 | 235.7–254.6 | 1.0 | 0.8069 | 287.7 | 1,527 |
| moa | 1 | 3 | 3.9 min | 233.3 | 233.3–235.3 | 1.0 | 0.8053 | 275.0 | 1,052 |
| river | 1 | 1 | 2.7 min | 162.1 | 162.1–162.1 | 1.4 | 0.7935 | 162.0 | 404 |
| capymoa | 4 | 3 | 1.9 min | 115.2 | 114.9–115.7 | 2.0 | 0.8069 | 303.6 | 2,028 |
| rustystream | 1 | 5 | 36.1 s | 36.1 | 36.0–36.8 | 6.5 | 0.8331 | 36.1 | 186 |
| rustystream | 4 | 5 | 10.6 s | 10.6 | 10.4–11.1 | 22.0 | 0.8331 | 39.6 | 297 |

capymoa.org reports, on its own (unstated) hardware: River 2 h 4 min, CapyMOA 4.2 min, MOA 3.9 min.

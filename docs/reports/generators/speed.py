"""Informal generation speed (rows/s), fugaxml vs CapyMOA, default parameters.

  ours_bulk        `stream._take(1_000_000)` (rows generated in Rust into arrays;
                   the path prequential_evaluation uses), best of 3
  ours_loop        `stream.next_instance()` in a Python loop, 100 000 rows
  capy_loop        CapyMOA `stream.next_instance()` in a Python loop, 100 000 rows
  capy_moa_loop    `stream.moa_stream.nextInstance()` through JPype, 100 000 rows
                   (MOA's own generation plus one JPype call per row)
Writes speed.csv (generator, method, rows_per_s).
"""
import csv
import os
import time

import capymoa.stream.drift as CD
import capymoa.stream.generator as C

import fugaxml.stream.drift as D
import fugaxml.stream.generator as G

HERE = os.path.dirname(__file__)
NAMES = G.__all__ + ["DriftStream(SEA, GradualDrift, SEA)"]


def build(lib, drift, name):
    if name.startswith("DriftStream"):
        return drift.DriftStream(stream=[lib.SEA(function=1), drift.GradualDrift(position=50000, width=10000), lib.SEA(function=3)])
    return getattr(lib, name)()


def rate(fn, n):
    t = time.perf_counter()
    fn(n)
    return n / (time.perf_counter() - t)


def loop(s):
    def f(n):
        for _ in range(n):
            s.next_instance()
    return f


rows = []
for name in NAMES:
    ours, capy = build(G, D, name), build(C, CD, name)
    rows.append((name, "ours_bulk", max(rate(lambda n: ours._take(n), 1_000_000) for _ in range(3))))
    ours.restart()
    rows.append((name, "ours_loop", rate(loop(ours), 100_000)))
    rows.append((name, "capy_loop", rate(loop(capy), 100_000)))
    if capy.get_moa_stream() is not None:
        ms = capy.get_moa_stream()
        rows.append((name, "capy_moa_loop", rate(lambda n: [ms.nextInstance() for _ in range(n)], 100_000)))
    print(name, [f"{m}={r:,.0f}" for g, m, r in rows if g == name], flush=True)

with open(os.path.join(HERE, "speed.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["generator", "method", "rows_per_s"])
    w.writerows([(g, m, round(r)) for g, m, r in rows])

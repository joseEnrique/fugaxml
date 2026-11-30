#!/usr/bin/env python
"""Reproduce CapyMOA's headline chart "Adaptive Random Forest Ensemble
(ARF100) on RTG2Abrupt" (capymoa.org) with four libraries on this machine:
MOA (pure Java, `moa.DoTask EvaluatePrequential`), CapyMOA, River and
fugaxml (1 and 4 threads).

Data: capymoa.datasets.RTG_2abrupt (100 000 rows, 30 numeric features,
5 classes), as an ARFF file in benchmarks/data/real/. ARF with 100 trees and
each library's equalised settings (see run_one.py). Wall time of the
prequential evaluation; for MOA, of the whole Java process (JVM start and
ARFF parsing included, as on capymoa.org); CapyMOA and fugaxml report
end-to-end times (reading included) through run_one.py.

    python benchmarks/arf_rtg.py [--tag DIR] [--skip river] [--reps 3]

Results: benchmarks/results/<tag>/{raw.jsonl,environment.json,summary.md}.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data" / "real" / "RTG_2abrupt.arff"
MOA_JAR = ROOT / ".venv/lib/python3.11/site-packages/capymoa/jar/moa.jar"
N = 100_000

sys.path.insert(0, str(HERE))
from compare import environment  # noqa: E402


def run_moa(reps: int) -> list[dict]:
    task = (f"EvaluatePrequential -l (meta.AdaptiveRandomForest -s 100) "
            f"-s (ArffFileStream -f {DATA}) -e BasicClassificationPerformanceEvaluator -i {N} -f {N}")
    out = []
    for rep in range(reps):
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        t = time.perf_counter()
        res = subprocess.run(["java", "-cp", str(MOA_JAR), "moa.DoTask", task], capture_output=True, text=True)
        wall = time.perf_counter() - t
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        lines = [l for l in res.stdout.splitlines() if re.match(r"^\d", l)]
        if res.returncode != 0 or not lines:
            raise RuntimeError(res.stderr[-2000:])
        header = [l for l in res.stdout.splitlines() if l.startswith("learning evaluation instances")][0].split(",")
        last = dict(zip(header, lines[-1].split(",")))
        out.append({
            "lib": "moa", "rep": rep, "threads": 1, "instances": int(float(last["classified instances"])),
            "end_to_end_seconds": wall,
            "cpu_seconds": (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime),
            "moa_reported_cpu_seconds": float(last["evaluation time (cpu seconds)"]),
            "accuracy": float(last["classifications correct (percent)"]) / 100,
            "peak_rss_bytes": after.ru_maxrss * 1024,
        })
        print(f"  moa rep {rep}: {wall:.1f} s, acc {out[-1]['accuracy']:.4f}", flush=True)
    return out


def run_lib(lib: str, reps: int, jobs: int) -> list[dict]:
    cmd = [sys.executable, str(HERE / "run_one.py"), "--lib", lib, "--model", "arf", "--data", str(DATA),
           "--max-instances", str(N), "--reps", str(reps), "--trees", "100", "--jobs", str(jobs)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    lines = [json.loads(l) for l in res.stdout.splitlines() if l.startswith("{")]
    if res.returncode != 0 or not lines:
        raise RuntimeError(res.stderr[-2000:])
    out = []
    for r in lines:
        out.append({
            "lib": lib, "rep": r["rep"], "threads": jobs, "instances": r["instances"],
            "end_to_end_seconds": r.get("end_to_end_seconds", r["seconds"]), "loop_seconds": r["seconds"],
            "cpu_seconds": r.get("end_to_end_cpu_seconds"), "accuracy": r["accuracy"],
            "peak_rss_bytes": r["peak_rss_bytes"],
        })
        print(f"  {lib} j{jobs} rep {r['rep']}: {out[-1]['end_to_end_seconds']:.1f} s, acc {r['accuracy']:.4f}", flush=True)
    return out


def human(s: float) -> str:
    if s >= 3600:
        return f"{int(s // 3600)} h {int(s % 3600 // 60)} min"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.1f} s"


def summarise(raw: list[dict], env: dict) -> str:
    groups: dict[tuple, list[dict]] = {}
    for r in raw:
        groups.setdefault((r["lib"], r["threads"]), []).append(r)
    lines = [
        "# ARF100 on RTG_2abrupt (100 000 instances): MOA vs CapyMOA vs River vs fugaxml", "",
        f"Generated {env['date_utc']} on `{env['cpu'].get('Model name', '?')}` ({env['cpu'].get('CPU(s)', '?')} vCPU, "
        f"{int(env['mem_total_kb']) // 1024} MiB RAM). CapyMOA {env['capymoa']} ({env['java']}), River {env['river']}, "
        f"fugaxml {env['fugaxml']}.", "",
        "Wall time from start to end of the prequential evaluation, data reading included (MOA: whole Java process). "
        "Median over repetitions; accuracy = mean. CapyMOA runs after one discarded JVM warm-up run.", "",
        "| library | threads | reps | wall time | median s | min–max s | × faster than MOA | accuracy | CPU s | peak RSS MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    moa = statistics.median(r["end_to_end_seconds"] for r in groups.get(("moa", 1), [{"end_to_end_seconds": float("nan")}]))
    for key in sorted(groups, key=lambda k: -statistics.median(r["end_to_end_seconds"] for r in groups[k])):
        rs = groups[key]
        t = [r["end_to_end_seconds"] for r in rs]
        med = statistics.median(t)
        cpu = [r["cpu_seconds"] for r in rs if r.get("cpu_seconds") is not None]
        lines.append(
            f"| {key[0]} | {key[1]} | {len(rs)} | {human(med)} | {med:,.1f} | {min(t):,.1f}–{max(t):,.1f} | "
            f"{moa / med:.1f} | {statistics.mean(r['accuracy'] for r in rs):.4f} | "
            f"{statistics.median(cpu):,.1f} | {max(r['peak_rss_bytes'] for r in rs) / 2**20:,.0f} |"
            if cpu else
            f"| {key[0]} | {key[1]} | {len(rs)} | {human(med)} | {med:,.1f} | {min(t):,.1f}–{max(t):,.1f} | "
            f"{moa / med:.1f} | {statistics.mean(r['accuracy'] for r in rs):.4f} | – | "
            f"{max(r['peak_rss_bytes'] for r in rs) / 2**20:,.0f} |"
        )
    lines += ["", "capymoa.org reports, on its own (unstated) hardware: River 2 h 4 min, CapyMOA 4.2 min, MOA 3.9 min.", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default=time.strftime("%Y-%m-%d") + "-arf-rtg")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--skip", default="", help="comma-separated libraries to skip")
    p.add_argument("--summarise", action="store_true", help="only rebuild summary.md")
    a = p.parse_args()
    out = HERE / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"
    if a.summarise:
        raw = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
        (out / "summary.md").write_text(summarise(raw, json.loads((out / "environment.json").read_text())))
        return
    env = environment()
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    skip = set(a.skip.split(","))
    plan = [("river", 1, 1), ("moa", a.reps, 1), ("capymoa", a.reps, 1), ("fugaxml", max(a.reps, 5), 1),
            ("capymoa", a.reps, 4), ("fugaxml", max(a.reps, 5), 4)]
    for lib, reps, jobs in plan:
        if lib in skip:
            continue
        print(f"[{lib} threads={jobs} reps={reps}]", flush=True)
        rows = run_moa(reps) if lib == "moa" else run_lib(lib, reps, jobs)
        with raw_path.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        raw = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
        (out / "summary.md").write_text(summarise(raw, env))
    print(f"results in {out}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()

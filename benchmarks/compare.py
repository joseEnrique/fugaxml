#!/usr/bin/env python
"""Benchmark fugaxml against CapyMOA (MOA/Java) and River on the same files.

    python benchmarks/compare.py                 # full suite (tens of minutes)
    python benchmarks/compare.py --quick         # small smoke run
    python benchmarks/compare.py --only arf      # filter by substring of the run name
    python benchmarks/compare.py --libs fugaxml,capymoa

Every (library, model, dataset, mode, threads) combination runs in its own
process through `run_one.py`. Outputs, in `benchmarks/results/<tag>/`:
  raw.jsonl        one JSON object per repetition (all measurements)
  environment.json machine, OS and library versions
  suite.json       the exact list of runs and parameters
  summary.md       tables built from raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"

# name -> generator arguments for `fugaxml gen` (deterministic)
DATASETS = {
    "rbf20": ["rbf", "--n", "200000", "--features", "20", "--classes", "5", "--centroids", "50", "--concept-len", "50000", "--seed", "1"],
    "sea": ["sea", "--n", "200000", "--concept-len", "50000", "--noise", "0.1", "--seed", "2"],
    "mixed": ["mixed", "--n", "200000", "--missing", "0.05", "--seed", "3"],
}

REPS = {"fugaxml": 5, "capymoa": 3, "river": 3}
ALL = ("fugaxml", "capymoa", "river")
ORDER = ("fugaxml", "capymoa", "river")


def suite(quick: bool) -> list[dict]:
    s = 20 if quick else 1  # divide instance counts in quick mode
    runs = []

    def add(model, data, n, mode="prequential", jobs=1, trees=100, libs=ALL):
        for lib in libs:
            runs.append(dict(lib=lib, model=model, data=data, n=max(n // s, 2000), mode=mode, jobs=jobs,
                             trees=(10 if quick else trees), reps=(1 if quick else REPS[lib])))

    # 1) Full prequential evaluation, one thread.
    for data in ("rbf20", "sea", "mixed"):
        add("nb", data, 200_000)
        add("ht", data, 200_000, libs=ALL)
    add("ozabag", "rbf20", 100_000, libs=ALL)
    add("ozabag", "sea", 100_000, libs=ALL)
    add("arf", "rbf20", 100_000, libs=ALL)
    add("arf", "sea", 100_000, libs=ALL)
    # 2) Same thread budget (River is single-threaded only).
    for data in ("rbf20", "sea"):
        add("arf", data, 100_000, jobs=4, libs=("fugaxml", "capymoa"))
    # 3) Training and prediction separately; per-sample latency.
    for mode, n in (("train", 50_000), ("predict", 50_000), ("latency", 20_000)):
        add("ht", "rbf20", n, mode=mode)
    add("arf", "rbf20", 5_000, mode="latency", trees=100)
    # 4) Blocks of 256 rows: predicted and then learned at once, or learned 4 blocks (1,024 rows) later.
    for mode in ("blocks", "delayed"):
        for data in ("rbf20", "sea"):
            add("ht", data, 100_000, mode=mode)
        add("arf", "rbf20", 20_000, mode=mode)
    return runs


# Real streams used in the literature, downloaded with CapyMOA's dataset
# loader: name -> (capymoa.datasets class, rows, rows for OzaBag, rows for ARF).
REAL = {
    "electricity": ("Electricity", 45_312, 45_312, 45_312),
    "covtype": ("Covtype", 581_012, 100_000, 50_000),
    "airlines": ("Airlines", 539_383, 100_000, 50_000),
}


def real_suite(quick: bool, full: bool = False) -> list[dict]:
    """`full`: OzaBag and ARF also run over every row (hours for CapyMOA and River)."""
    s = 20 if quick else 1
    runs = []

    def add(model, data, n, jobs=1, libs=ALL):
        for lib in libs:
            runs.append(dict(lib=lib, model=model, data=f"real/{data}", n=max(n // s, 2000), mode="prequential", jobs=jobs,
                             trees=(10 if quick else 100), reps=(1 if quick else REPS[lib])))

    for data, (_, n, n_bag, n_arf) in REAL.items():
        if full:
            # ARF on Airlines stays at 50 000 rows: its 293-valued nominal
            # attributes make the forests so large (fugaxml 1.8 GiB,
            # River 2.8 GiB at 50 000 rows; CapyMOA is killed for lack of
            # memory) that the full stream does not fit in this machine.
            n_bag, n_arf = n, (n_arf if data == "airlines" else n)
        add("nb", data, n, libs=ALL)
        add("ht", data, n)
        add("ozabag", data, n_bag)
        add("arf", data, n_arf)
        add("arf", data, n_arf, jobs=4, libs=("fugaxml", "capymoa"))
    return runs


def ensure_real_data() -> None:
    missing = [name for name in REAL if not (DATA / "real" / f"{name}.arff").exists()]
    if missing:
        import capymoa.datasets as cd

        (DATA / "real").mkdir(parents=True, exist_ok=True)
        for name in missing:
            print(f"downloading {name}", flush=True)
            getattr(cd, REAL[name][0])(directory=str(DATA / "real"))


def run_name(r: dict) -> str:
    return f"{r['mode']}/{r['data']}/{r['model']}/j{r['jobs']}/{r['lib']}"


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({e})"


def environment() -> dict:
    def version(dist):
        # importlib.metadata: no import of the library itself (importing
        # CapyMOA here would start a JVM inside the orchestrator).
        from importlib import metadata

        try:
            return metadata.version(dist)
        except Exception as e:  # noqa: BLE001
            return f"unavailable ({e})"

    cpu = {}
    for line in sh(["lscpu"]).splitlines():
        k, _, v = line.partition(":")
        if k.strip() in ("Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "CPU MHz",
                         "L1d cache", "L2 cache", "L3 cache", "Hypervisor vendor", "Virtualization type"):
            cpu[k.strip()] = v.strip()
    mem = next((l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")), "?")
    java = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.strip().splitlines()
    return {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "cpu": cpu,
        "mem_total_kb": mem,
        "python": sys.version.split()[0],
        "numpy": version("numpy"),
        "fugaxml": version("fugaxml"),
        "capymoa": version("capymoa"),
        "river": version("river"),
        "java": java[0] if java else "unavailable",
        "rustc": sh(["rustc", "-V"]),
        "fugaxml_build": "maturin develop --release (lto=fat, codegen-units=1, target-cpu=generic)",
    }


def ensure_data() -> None:
    DATA.mkdir(exist_ok=True)
    cli = ROOT / "target" / "release" / "fugaxml"
    for name, args in DATASETS.items():
        path = DATA / f"{name}.arff"
        if not path.exists():
            if not cli.exists():
                sys.exit("build the CLI first: cargo build --release -p fugaxml")
            subprocess.run([str(cli), "gen", *args, "--out", str(path)], check=True)


def fmt(v, digits=3):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:,.{digits}f}"
    return f"{v:,}"


def mib(b):
    return "–" if not b else f"{b / 2**20:,.1f}"


def summarise(raw: list[dict], env: dict) -> str:
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for r in raw:
        groups.setdefault((r["mode"], r["data"], r["model"], r["jobs"], r["trees"], r["instances"]), {}).setdefault(r["lib"], []).append(r)
    out = ["# fugaxml vs CapyMOA vs River", ""]
    out.append(f"Generated {env['date_utc']} on `{env['cpu'].get('Model name', '?')}` "
               f"({env['cpu'].get('CPU(s)', '?')} vCPU, {int(env['mem_total_kb']) // 1024} MiB RAM), {env['platform']}.")
    out.append(f"Versions: fugaxml {env['fugaxml']}, CapyMOA {env['capymoa']} ({env['java']}), River {env['river']}, "
               f"Python {env['python']}, NumPy {env['numpy']}, {env['rustc']}.")
    out.append("")
    out.append("Times are medians over the repetitions of a run (fugaxml 5, CapyMOA 3 after 1 discarded JVM warm-up run, River 3). "
               "`inst/s` = instances / seconds. The `×` columns say how many times faster fugaxml is. "
               "CapyMOA's seconds include parsing the ARFF file (MOA reads it lazily inside the loop) while fugaxml's "
               "`seconds` do not, so the fair comparison is `× CapyMOA (end-to-end)`: fugaxml's file reading plus "
               "evaluation against CapyMOA's seconds. `loop only` ignores fugaxml's reading time. "
               "Accuracy and macro-F1 are computed by the same Python function from each library's stored predictions "
               "(mean over repetitions; ensembles use a different seed per repetition).")
    out.append("")
    titles = {
        "prequential": "Prequential evaluation (predict, score, train per instance)",
        "train": "Training only",
        "predict": "Prediction only (model trained on the same rows first)",
        "latency": "Per-sample latency, predict + learn through each library's single-sample Python API",
        "blocks": "Blocks with immediate learning (predict 256 rows, then learn those 256)",
        "delayed": "Blocks with delayed feedback (predict 256 rows; learn the block predicted 4 blocks, 1,024 rows, earlier)",
    }
    for mode in ("prequential", "train", "predict", "latency", "blocks", "delayed"):
        keys = sorted(k for k in groups if k[0] == mode)
        if not keys:
            continue
        out += [f"## {titles[mode]}", ""]
        if mode == "prequential":
            out.append("| dataset | model | threads | library | instances | seconds | inst/s | end-to-end s | × CapyMOA (end-to-end) | × CapyMOA (loop only) | × River | accuracy | macro-F1 | peak RSS MiB | model MiB |")
            out.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        elif mode == "latency":
            out.append("| dataset | model | library | instances | p50 µs | p95 µs | p99 µs | max µs |")
            out.append("|---|---|---|---:|---:|---:|---:|---:|")
        elif mode in ("blocks", "delayed"):
            out.append("fugaxml uses its batch calls (`predict(X)`, `learn(X, y)`); CapyMOA and River have none for these models and are "
                       "called row by row from Python inside each block, so their figures include the cost of those calls. "
                       "The last 4 blocks of a delayed run are never learned.")
            out.append("")
            out.append("| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River | accuracy | macro-F1 |")
            out.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        else:
            out.append("| dataset | model | library | instances | seconds | inst/s | × CapyMOA | × River |")
            out.append("|---|---|---|---:|---:|---:|---:|---:|")
        for key in keys:
            _, data, model, jobs, trees, n = key
            libs = groups[key]
            med = {lib: statistics.median(r["seconds"] for r in rs) for lib, rs in libs.items()}
            label = model if model in ("nb", "ht") else f"{model} ({trees})"
            for lib in ORDER:
                if lib not in libs:
                    continue
                rs = libs[lib]
                sec = med[lib]
                ratio = lambda other: fmt(med[other] / med["fugaxml"], 1) if lib == "fugaxml" and other in med and "fugaxml" in med else ""  # noqa: E731
                if mode == "prequential":
                    acc = statistics.mean(r["accuracy"] for r in rs)
                    f1 = statistics.mean(r["macro_f1"] for r in rs)
                    e2e = statistics.median(r["end_to_end_seconds"] for r in rs)
                    e2e_ratio = ""
                    if lib == "fugaxml" and "capymoa" in libs:
                        e2e_ratio = fmt(statistics.median(r["end_to_end_seconds"] for r in libs["capymoa"]) / e2e, 1)
                    out.append(f"| {data} | {label} | {jobs} | {lib} | {n:,} | {fmt(sec)} | {fmt(n / sec, 0)} | {fmt(e2e)} | {e2e_ratio} | {ratio('capymoa')} | {ratio('river')} | "
                               f"{acc:.4f} | {f1:.4f} | {mib(max(r['peak_rss_bytes'] for r in rs))} | {mib(rs[-1].get('model_bytes'))} |")
                elif mode == "latency":
                    l = rs[len(rs) // 2]["latency_ns"]
                    out.append(f"| {data} | {label} | {lib} | {n:,} | {l['p50'] / 1e3:,.2f} | {l['p95'] / 1e3:,.2f} | {l['p99'] / 1e3:,.2f} | {l['max'] / 1e3:,.0f} |")
                elif mode in ("blocks", "delayed"):
                    out.append(f"| {data} | {label} | {lib} | {n:,} | {fmt(sec)} | {fmt(n / sec, 0)} | {ratio('capymoa')} | {ratio('river')} | "
                               f"{statistics.mean(r['accuracy'] for r in rs):.4f} | {statistics.mean(r['macro_f1'] for r in rs):.4f} |")
                else:
                    out.append(f"| {data} | {label} | {lib} | {n:,} | {fmt(sec)} | {fmt(n / sec, 0)} | {ratio('capymoa')} | {ratio('river')} |")
        out.append("")
    # Dispersion of every run.
    out += ["## Spread of the repetitions", ""]
    out.append("Seconds of each run over its repetitions: median, lowest, highest, and (highest - lowest) / median. "
               "Ensembles use seed 1, 2, ... in successive repetitions; the other models have no random numbers. "
               "Every run is a fresh process with one BLAS thread; `threads` is the thread budget given to the model.")
    out.append("")
    out.append("| mode | dataset | model | threads | library | repetitions | median s | min s | max s | spread |")
    out.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|")
    for key in sorted(groups):
        mode, data, model, jobs, trees, n = key
        for lib in ORDER:
            if lib in groups[key]:
                secs = [r["seconds"] for r in groups[key][lib]]
                middle = statistics.median(secs)
                out.append(f"| {mode} | {data} | {model if model in ('nb', 'ht') else f'{model} ({trees})'} | {jobs} | {lib} | {len(secs)} | "
                           f"{fmt(middle)} | {fmt(min(secs))} | {fmt(max(secs))} | {100 * (max(secs) - min(secs)) / middle:.0f} % |")
    out.append("")
    # CPU and memory of the prequential runs.
    keys = sorted(k for k in groups if k[0] == "prequential" and any("end_to_end_cpu_seconds" in r for rs in groups[k].values() for r in rs))
    if keys:
        out += ["## CPU and memory used (prequential runs)", ""]
        out.append("`CPU s` = user + system CPU time of every thread of the process (for CapyMOA that includes the JVM's JIT and "
                   "garbage-collector threads) from the start of data reading to the end of the evaluation, median over repetitions; "
                   "`wall s` is the matching elapsed time. `cores` = CPU s / wall s (average number of busy cores). "
                   "`CPU µs/inst` = CPU s per instance. `× less CPU` / `× less RSS` = how many times less fugaxml uses. "
                   "`peak RSS` = highest resident memory of the whole process (VmHWM; includes the interpreter, the loaded data "
                   "set, the runtime and, for CapyMOA, its warm-up run and the JVM heap, whose size the JVM chooses from the "
                   "machine's RAM). `RSS growth` = resident memory after a repetition minus before it (median; can be negative "
                   "or 0 when memory freed by the previous repetition is reused). `process CPU s` = CPU of the whole process, "
                   "all repetitions, start-up and warm-up included.")
        out.append("")
        out.append("| dataset | model | threads | library | wall s | CPU s | cores | CPU µs/inst | × less CPU vs CapyMOA | × less CPU vs River | peak RSS MiB | × less RSS vs CapyMOA | × less RSS vs River | RSS growth MiB | model MiB | process CPU s |")
        out.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key in keys:
            _, data, model, jobs, trees, n = key
            libs = groups[key]
            label = model if model in ("nb", "ht") else f"{model} ({trees})"
            cpu = {lib: statistics.median(r["end_to_end_cpu_seconds"] for r in rs) for lib, rs in libs.items() if all("end_to_end_cpu_seconds" in r for r in rs)}
            rss = {lib: max(r["peak_rss_bytes"] for r in rs) for lib, rs in libs.items()}
            for lib in ORDER:
                if lib not in cpu:
                    continue
                rs = libs[lib]
                wall = statistics.median(r["end_to_end_seconds"] for r in rs)
                less = lambda d, other: fmt(d[other] / d["fugaxml"], 1) if lib == "fugaxml" and other in d and "fugaxml" in d else ""  # noqa: E731
                growth = statistics.median(r["rss_delta_bytes"] for r in rs) / 2**20
                proc = max(r["process_cpu_user_seconds"] + r["process_cpu_system_seconds"] for r in rs)
                out.append(f"| {data} | {label} | {jobs} | {lib} | {fmt(wall)} | {fmt(cpu[lib])} | {cpu[lib] / wall:.2f} | {cpu[lib] / n * 1e6:,.2f} | "
                           f"{less(cpu, 'capymoa')} | {less(cpu, 'river')} | {mib(rss[lib])} | {less(rss, 'capymoa')} | {less(rss, 'river')} | "
                           f"{growth:,.1f} | {mib(rs[-1].get('model_bytes'))} | {fmt(proc, 1)} |")
        out.append("")
    # Drift adaptation: accuracy in 10 consecutive windows.
    out += ["## Accuracy over time (10 consecutive windows, first repetition)", ""]
    out.append("| dataset | model | threads | library | " + " | ".join(f"w{i + 1}" for i in range(10)) + " |")
    out.append("|---|---|---:|---|" + "---:|" * 10)
    for key in sorted(k for k in groups if k[0] == "prequential"):
        _, data, model, jobs, trees, n = key
        for lib in ORDER:
            if lib in groups[key]:
                w = groups[key][lib][0]["window_accuracy"]
                out.append(f"| {data} | {model} | {jobs} | {lib} | " + " | ".join(f"{v:.3f}" for v in w) + " |")
    out.append("")
    # Start-up and reading.
    if not any(r["data"] == "rbf20.arff" and r["model"] == "ht" and r["mode"] == "prequential" for r in raw):
        return "\n".join(out)
    out += ["## Start-up and data reading", ""]
    out.append("| library | import / runtime start s | read 200k×20 ARFF s | notes |")
    out.append("|---|---:|---:|---|")
    notes = {
        "fugaxml": "`read_arff` parses the whole file into a float64 matrix",
        "capymoa": "import includes JVM start; MOA parses rows lazily, so the figure is a pass with the `NoChange` learner (best of 3)",
        "river": "ARFF parsed by fugaxml, then converted to one dict per row (River's input format)",
    }
    for lib in ("fugaxml", "capymoa", "river"):
        rs = [r for r in raw if r["lib"] == lib and r["mode"] == "prequential" and r["data"] == "rbf20.arff" and r["model"] == "ht"]
        if rs:
            read = rs[0].get("read_only_seconds", rs[0]["load_seconds"])
            out.append(f"| {lib} | {fmt(statistics.median(r['import_seconds'] for r in rs))} | {fmt(read)} | {notes[lib]} |")
    out.append("")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--suite", default="synthetic", choices=["synthetic", "real"],
                   help="synthetic generators (default) or real streams (Electricity, Covertype, Airlines)")
    p.add_argument("--full", action="store_true", help="real suite: OzaBag and ARF over every row")
    p.add_argument("--only", default="", help="run only names containing this substring")
    p.add_argument("--libs", default="fugaxml,capymoa,river")
    p.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--timeout", type=int, default=3600, help="seconds per run")
    p.add_argument("--summarise", metavar="DIR", help="only rebuild summary.md from DIR/raw.jsonl")
    a = p.parse_args()

    if a.summarise:
        d = Path(a.summarise)
        raw = [json.loads(l) for l in (d / "raw.jsonl").read_text().splitlines() if l.strip()]
        (d / "summary.md").write_text(summarise(raw, json.loads((d / "environment.json").read_text())))
        print(d / "summary.md")
        return

    ensure_data()
    if a.suite == "real":
        ensure_real_data()
    out_dir = HERE / "results" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    env = environment()
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))
    runs = [r for r in (real_suite(a.quick, a.full) if a.suite == "real" else suite(a.quick)) if r["lib"] in a.libs.split(",") and a.only in run_name(r)]
    (out_dir / "suite.json").write_text(json.dumps(runs, indent=2))
    raw_path = out_dir / "raw.jsonl"
    raw: list[dict] = []
    for i, r in enumerate(runs, 1):
        cmd = [sys.executable, str(HERE / "run_one.py"), "--lib", r["lib"], "--model", r["model"], "--mode", r["mode"],
               "--data", str(DATA / f"{r['data']}.arff"), "--max-instances", str(r["n"]), "--reps", str(r["reps"]),
               "--trees", str(r["trees"]), "--jobs", str(r["jobs"])]
        print(f"[{i}/{len(runs)}] {run_name(r)} n={r['n']} reps={r['reps']}", flush=True)
        t = time.time()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
        except subprocess.TimeoutExpired:
            print(f"    TIMEOUT after {a.timeout}s", flush=True)
            (out_dir / "failures.log").open("a").write(f"{run_name(r)}: timeout {a.timeout}s\n")
            continue
        lines = [l for l in res.stdout.splitlines() if l.startswith("{")]
        if res.returncode != 0 or not lines:
            print(f"    FAILED (exit {res.returncode}): {res.stderr.strip().splitlines()[-1:]}", flush=True)
            (out_dir / "failures.log").open("a").write(f"{run_name(r)}: exit {res.returncode}\n{res.stderr}\n")
            continue
        with raw_path.open("a") as f:
            for l in lines:
                f.write(l + "\n")
                raw.append(json.loads(l))
        last = raw[-1]
        print(f"    {time.time() - t:6.1f}s  median {statistics.median(x['seconds'] for x in raw[-len(lines):]):.3f}s"
              + (f"  acc {last['accuracy']:.4f}" if "accuracy" in last else ""), flush=True)
        (out_dir / "summary.md").write_text(summarise(raw, env))
    print(f"\nresults in {out_dir}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()

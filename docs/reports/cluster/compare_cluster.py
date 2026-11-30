"""Stream clustering: fugaxml vs CapyMOA on the same streams, scored with
the same external metrics computed from the clusters each library exposes.

Every `INTERVAL` instances both clusterers are snapshotted; the last
`INTERVAL` instances (already learned) are assigned to their nearest center
and scored: SSQ (mean squared distance to the nearest center, lower is
better), purity and adjusted Rand index against the true labels (higher is
better; labels are used only here), and the number of clusters against the
number of true classes in the window. Points labelled -1 (noise) are not
scored. A metric is averaged over the checkpoints where both libraries have
at least one cluster.

CapyMOA hands MOA the whole instance including the class label, which MOA
then uses as one more coordinate. To compare clusterers that see the same
data, CapyMOA is fed a constant label (`capy`); the run with the true labels
(`capy_leak`) is reported separately for reference.

    python benchmarks/compare_cluster.py [--quick] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.metrics import adjusted_rand_score

import fugaxml as rs

INTERVAL = 1000
SEEDS = [1, 2, 3, 4, 5]
R = os.environ.get("R", os.path.join(os.path.dirname(__file__), ".."))


# ----------------------------------------------------------------- streams
def blobs(n=20000, k=5, d=2, std=0.03, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.15, 0.85, size=(k, d))
    while min(np.linalg.norm(a - b) for i, a in enumerate(centers) for b in centers[i + 1:]) < 8 * std:
        centers = rng.uniform(0.15, 0.85, size=(k, d))
    y = rng.integers(0, k, size=n)
    X = centers[y] + rng.normal(scale=std, size=(n, d))
    if noise > 0:
        m = rng.random(n) < noise
        X[m] = rng.uniform(0, 1, size=(m.sum(), d))
        y[m] = -1
    return X, y


def evolving(n=20000, seed=0, std=0.03):
    """4 clusters moving on straight lines; a 5th appears at n/3, the 1st
    disappears at 2n/3."""
    rng = np.random.default_rng(seed)
    start = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8], [0.5, 0.5]])
    end = np.array([[0.4, 0.3], [0.6, 0.4], [0.3, 0.6], [0.7, 0.6], [0.5, 0.5]])
    X = np.empty((n, 2))
    y = np.empty(n, dtype=int)
    for i in range(n):
        alive = [c for c in range(5) if not (c == 4 and i < n // 3) and not (c == 0 and i >= 2 * n // 3)]
        c = alive[rng.integers(len(alive))]
        f = i / n
        X[i] = start[c] + f * (end[c] - start[c]) + rng.normal(scale=std, size=2)
        y[i] = c
    return X, y


def arff(name, rows=None):
    X, y, _ = rs.read_arff(os.path.join(R, "benchmarks", "data", "real", f"{name}.arff"))
    if rows:
        X, y = X[:rows], y[:rows]
    return np.ascontiguousarray(X), y.astype(int)


def streams(quick):
    """{name: (list of (X, y) variants, meta)}: 5 generated streams (data
    seeds 0-4) for each synthetic family, the file for the real ones."""
    n = 6000 if quick else 20000
    nv = 2 if quick else 5
    return {
        "blobs (k=5, 2-D)": ([blobs(n, seed=s) for s in range(nv)], {"k": 5}),
        "blobs+10% noise (k=5, 3-D)": ([blobs(n, d=3, noise=0.1, seed=s) for s in range(nv)], {"k": 5}),
        "evolving (moving, appear/disappear)": ([evolving(n, seed=s) for s in range(nv)], {"k": 4}),
        "electricity": ([arff("electricity", 10000 if quick else None)], {"k": 2}),
        "covtype (first 20 000)": ([arff("covtype", 6000 if quick else 20000)], {"k": 7}),
    }


# ----------------------------------------------------------------- algorithms
ALGOS = {
    # name: (fugaxml kind, params(meta), capymoa class name, capymoa params(meta), level)
    "Clustream": ("clustream", lambda m: {}, "Clustream", lambda m: {}, "micro"),
    "Clustream+km": ("clustream", lambda m: {}, "Clustream", lambda m: {}, "micro_km"),
    "Clustream_with_kmeans": ("clustream", lambda m: {"k": m["k"]}, "Clustream_with_kmeans", lambda m: {"k_option": m["k"]}, "macro"),
    "ClusTree": ("clustree", lambda m: {}, "ClusTree", lambda m: {}, "micro"),
    "ClusTree+km": ("clustree", lambda m: {}, "ClusTree", lambda m: {}, "micro_km"),
    "Denstream_with_dbscan": ("denstream", lambda m: {}, "Denstream_with_dbscan", lambda m: {}, "macro"),
}


def run_ours(kind, params, X, seed=None):
    if seed is not None:
        params = {**params, "seed": seed}
    c = rs.Clusterer(kind, X.shape[1], **params)
    t = time.perf_counter()
    snaps = c.learn_snapshots(X, INTERVAL)
    sec = time.perf_counter() - t
    out = []
    for s in snaps:
        out.append({"n": s["instances"], "micro": s["micro"]["centers"], "micro_w": s["micro"]["weights"],
                    "macro": None if s["macro"] is None else s["macro"]["centers"]})
    return out, sec


def run_capymoa(cls_name, params, X, labels):
    import capymoa.cluster as cc
    from capymoa.stream import NumpyStream

    st = NumpyStream(X, labels)
    c = getattr(cc, cls_name)(st.get_schema(), **params)
    out = []
    t = time.perf_counter()
    n = 0
    while st.has_more_instances():
        c.train(st.next_instance())
        n += 1
        if n % INTERVAL == 0:
            mr = c.get_micro_clustering_result()
            mic = np.array(mr.get_centers(), dtype=float).reshape(-1, X.shape[1])
            mw = np.array(mr.get_weights(), dtype=float)
            mac = None
            if c.implements_macro_clusters():
                mac = np.array(c.get_clustering_result().get_centers(), dtype=float).reshape(-1, X.shape[1])
            out.append({"n": n, "micro": mic, "micro_w": mw, "macro": mac})
    return out, time.perf_counter() - t


# ----------------------------------------------------------------- metrics
def score(centers, Xw, yw):
    if centers is None or len(centers) == 0:
        return None
    d2 = np.maximum((Xw ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None, :] - 2 * Xw @ centers.T, 0.0)
    a = d2.argmin(1)
    ssq = float(d2[np.arange(len(a)), a].mean())
    pur = sum(np.bincount(yw[a == c]).max() for c in np.unique(a)) / len(a)
    return {"ssq": ssq, "purity": float(pur), "ari": float(adjusted_rand_score(yw, a)), "k": len(centers),
            "k_true": len(np.unique(yw))}


def micro_kmeans(s, k, seed):
    """The same offline step for both libraries: scikit-learn's weighted
    k-means (k = number of true classes in the window) on the micro-clusters."""
    from sklearn.cluster import KMeans

    mic, w = s["micro"], s["micro_w"]
    if len(mic) == 0:
        return None
    if len(mic) <= k:
        return mic
    keep = w > 0
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(mic[keep], sample_weight=w[keep])
    return km.cluster_centers_


def evaluate(snaps, X, y, level, seed=0):
    out = {}
    for s in snaps:
        lo = s["n"] - INTERVAL
        m = y[lo:s["n"]] >= 0
        Xw, yw = X[lo:s["n"]][m], y[lo:s["n"]][m]
        centers = micro_kmeans(s, len(np.unique(yw)), seed) if level == "micro_km" else s[level]
        out[s["n"]] = score(centers, Xw, yw)
    return out


def summarise(per_cp, common):
    keys = ["ssq", "purity", "ari", "k", "k_true"]
    return {k: float(np.mean([per_cp[n][k] for n in common])) for k in keys} if common else None


KEYS = ["ssq", "purity", "ari", "k", "k_true"]
RAW = []  # one row per stream x variant x algo x seed x checkpoint x metric


def compare(X, y, meta, aname, leak, sname="", variant=0):
    """One stream variant: metrics of ours (mean over k-means seeds where
    there are any), CapyMOA (constant label) and CapyMOA (true label)."""
    kind, pf, cname, cpf, level = ALGOS[aname]
    if level == "micro_km":
        run = run_ours(kind, pf(meta), X)
        ours_runs = [run]
        ours_eval = [evaluate(run[0], X, y, level, sd) for sd in SEEDS]
        capy_snaps, capy_sec = run_capymoa(cname, cpf(meta), X, np.zeros(len(X), dtype=int))
        capy_evals = [evaluate(capy_snaps, X, y, level, sd) for sd in SEEDS]
    else:
        seeds = SEEDS if aname == "Clustream_with_kmeans" else [None]
        ours_runs = [run_ours(kind, pf(meta), X, sd) for sd in seeds]
        ours_eval = [evaluate(sn, X, y, level) for sn, _ in ours_runs]
        capy_snaps, capy_sec = run_capymoa(cname, cpf(meta), X, np.zeros(len(X), dtype=int))
        capy_evals = [evaluate(capy_snaps, X, y, level)]
    cps = sorted(capy_evals[0])
    ok = lambda evs, n: all(e.get(n) is not None for e in evs)  # noqa: E731
    common = [n for n in cps if ok(ours_eval, n) and ok(capy_evals, n)]
    row = {"checkpoints": len(cps), "common": len(common),
           "empty_ours": sum(not ok(ours_eval, n) for n in cps), "empty_capy": sum(not ok(capy_evals, n) for n in cps),
           "n_micro_ours": float(np.mean([len(s["micro"]) for s in ours_runs[0][0]])),
           "n_micro_capy": float(np.mean([len(s["micro"]) for s in capy_snaps])),
           "sec_ours": float(np.mean([t for _, t in ours_runs])), "sec_capy": capy_sec}
    if common:
        row["ours_seeds"] = [summarise(e, common) for e in ours_eval]
        row["ours"] = {k: float(np.mean([r[k] for r in row["ours_seeds"]])) for k in KEYS}
        row["capy"] = {k: float(np.mean([summarise(e, common)[k] for e in capy_evals])) for k in KEYS}
    if leak and level != "micro_km":
        leak_snaps, _ = run_capymoa(cname, cpf(meta), X, np.where(y < 0, y.max() + 1, y))
        le = evaluate(leak_snaps, X, y, level)
        lc = [n for n in common if le.get(n) is not None]
        row["capy_leak"] = summarise(le, lc)
    else:
        le = None
    seed_ids = SEEDS if len(ours_eval) > 1 else [None]
    for i, oe in enumerate(ours_eval):
        ce = capy_evals[i] if len(capy_evals) > 1 else capy_evals[0]
        for n in cps:
            for k in KEYS:
                RAW.append({"stream": sname, "variant": variant, "algo": aname, "level": level, "seed": seed_ids[i],
                            "checkpoint": n, "metric": k,
                            "ours": None if oe.get(n) is None else oe[n][k],
                            "capymoa": None if ce.get(n) is None else ce[n][k],
                            "capymoa_label_leak": None if not le or le.get(n) is None else le[n][k],
                            "sec_ours": row["sec_ours"], "sec_capymoa": capy_sec, "common": n in common})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="cluster_results.json")
    ap.add_argument("--algos", default=",".join(ALGOS))
    ap.add_argument("--streams", default="")
    ap.add_argument("--no-leak", action="store_true")
    ap.add_argument("--raw", default="", help="CSV with every per-checkpoint measurement")
    args = ap.parse_args()
    results = []
    for sname, (variants, meta) in streams(args.quick).items():
        if args.streams and not any(t in sname for t in args.streams.split(",")):
            continue
        for aname in args.algos.split(","):
            rows = [compare(X, y, meta, aname, not args.no_leak, sname, v) for v, (X, y) in enumerate(variants)]
            good = [r for r in rows if "ours" in r]
            agg = {"stream": sname, "algo": aname, "level": ALGOS[aname][4], "variants": len(rows), "rows": rows}
            if good:
                for who in ("ours", "capy"):
                    agg[who] = {k: float(np.mean([r[who][k] for r in good])) for k in KEYS}
                    agg[who + "_std"] = {k: float(np.std([r[who][k] for r in good])) for k in KEYS}
                if len(rows) == 1 and len(good[0]["ours_seeds"]) > 1:  # spread over k-means seeds
                    agg["ours_std"] = {k: float(np.std([r[k] for r in good[0]["ours_seeds"]])) for k in KEYS}
                lk = [r["capy_leak"] for r in good if r.get("capy_leak")]
                if lk:
                    agg["capy_leak"] = {k: float(np.mean([r[k] for r in lk])) for k in KEYS}
                o, c = agg["ours"], agg["capy"]
                print(f"{sname[:24]:24s} {aname:22s} ssq {o['ssq']:.4g}/{c['ssq']:.4g} pur {o['purity']:.3f}/{c['purity']:.3f} "
                      f"ari {o['ari']:.3f}/{c['ari']:.3f} k {o['k']:.1f}/{c['k']:.1f}/{o['k_true']:.1f} "
                      f"cp {sum(r['common'] for r in rows)}/{sum(r['checkpoints'] for r in rows)} "
                      f"t {np.mean([r['sec_ours'] for r in rows]):.2f}s/{np.mean([r['sec_capy'] for r in rows]):.2f}s", flush=True)
            else:
                print(f"{sname[:24]:24s} {aname:22s} no common checkpoint "
                      f"(empty ours {sum(r['empty_ours'] for r in rows)}, capy {sum(r['empty_capy'] for r in rows)})", flush=True)
            results.append(agg)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    if args.raw:
        import csv

        with open(args.raw, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(RAW[0]))
            w.writeheader()
            w.writerows(RAW)


if __name__ == "__main__":
    main()

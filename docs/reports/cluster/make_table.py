"""Markdown table of results/cluster_summary.json (used in REPORT.md).

    python results/make_table.py > results/cluster_table.md
"""
import json
import os

r = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cluster_summary.json")))


def f(v, s=None, fmt="{:.3f}"):
    out = fmt.format(v)
    return out + ("±" + fmt.format(s) if s else "")


print("| data set | clusterer (level) | SSQ ours / CapyMOA | purity ours / CapyMOA | ARI ours / CapyMOA | k ours / CapyMOA / true | ARI CapyMOA with label leak |")
print("|---|---|---|---|---|---|---|")
for a in r:
    name = f"{a['algo']} ({a['level'].replace('micro_km', 'micro→k-means')})"
    if "ours" not in a:
        e = a["rows"][0]
        print(f"| {a['stream']} | {name} | no clusters at most checkpoints (ours empty {e['empty_ours']}/{e['checkpoints']}, CapyMOA {e['empty_capy']}/{e['checkpoints']}) | | | | |")
        continue
    o, c, os_, cs = a["ours"], a["capy"], a["ours_std"], a["capy_std"]
    g = "{:.4g}"
    lk = a.get("capy_leak")
    print(f"| {a['stream']} | {name} | {f(o['ssq'], os_['ssq'], g)} / {f(c['ssq'], cs['ssq'], g)} | "
          f"{f(o['purity'], os_['purity'])} / {f(c['purity'], cs['purity'])} | {f(o['ari'], os_['ari'])} / {f(c['ari'], cs['ari'])} | "
          f"{o['k']:.1f} / {c['k']:.1f} / {o['k_true']:.1f} | {lk['ari']:.3f} |" if lk else
          f"| {a['stream']} | {name} | {f(o['ssq'], os_['ssq'], g)} / {f(c['ssq'], cs['ssq'], g)} | "
          f"{f(o['purity'], os_['purity'])} / {f(c['purity'], cs['purity'])} | {f(o['ari'], os_['ari'])} / {f(c['ari'], cs['ari'])} | "
          f"{o['k']:.1f} / {c['k']:.1f} / {o['k_true']:.1f} | – |")

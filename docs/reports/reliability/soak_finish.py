"""The end of soak.py's main(), run by hand after its controller was stopped early at 73,554 s."""
import importlib.util, json, os, signal, subprocess, sys, time
spec = importlib.util.spec_from_file_location("soak", "docs/reports/reliability/soak.py"); soak = importlib.util.module_from_spec(spec); spec.loader.exec_module(soak)
out, HOURS, RATE = ".work/soak-24h", round(73554 / 3600, 2), 150.0
state, events = os.path.join(out, "state"), os.path.join(out, "events.jsonl")
def pids(role):
    return [int(p) for p in subprocess.run(["pgrep", "-f", f"soak.py --{role} {out}"], capture_output=True, text=True).stdout.split()]
def gone(ps, seconds):
    end = time.time() + seconds
    while time.time() < end and any(os.path.exists(f"/proc/{p}") for p in ps):
        time.sleep(1)
    return [not os.path.exists(f"/proc/{p}") for p in ps]
soak.write(events, {"hours": HOURS, "event": "stopped", "note": "controller stopped by hand before the 24 hours"})
p = pids("producer"); [os.kill(x, signal.SIGTERM) for x in p]; print("producer gone", gone(p, 600), flush=True)
quiet, handled, waited = 0, None, 0
while quiet < 6 and waited < 180:
    time.sleep(10)
    now = [(soak.scrape(i) or {}).get("worker_messages_total") for i in range(soak.WORKERS)]
    quiet, handled, waited = (quiet + 1 if now == handled and None not in now else 0), now, waited + 1
print("quiet after", waited * 10, "s", handled, flush=True)
final = [soak.scrape(i) for i in range(soak.WORKERS)]
w = pids("worker"); [os.kill(x, signal.SIGTERM) for x in w]; stopped = gone(w, 300); print("workers gone", stopped, flush=True)
v = pids("verifier"); [os.kill(x, signal.SIGTERM) for x in v]; print("verifier gone", gone(v, 600), flush=True)
from fugaxml.evaluation import DelayedLabels
sessions = [DelayedLabels.from_checkpoint(os.path.join(state, f"partition-{q}")) for q in range(soak.PARTITIONS)]
produced, seen = json.load(open(os.path.join(out, "produced.json"))), json.load(open(os.path.join(out, "verifier.json")))
counted = [json.loads(line) for line in open(events)]
summary = {
    "hours": HOURS, "hours_planned": 24, "stopped_early_by_hand": True, "readings_per_second": RATE, "produced": produced,
    "workers_stopped_on_sigterm": stopped,          # exit statuses are not available: the controller that started them was stopped
    "labelled": sum(s.labelled for s in sessions), "pending": sum(s.pending for s in sessions), "expired": sum(s.expired for s in sessions),
    "unknown_labels": sum(s.unknown for s in sessions), "held": sum(s.held for s in sessions),
    "duplicates": sum(s.duplicates + s.duplicate_labels for s in sessions), "accuracy": [round(s.evaluator.accuracy(), 2) for s in sessions],
    "predictions": seen, "events": {name: sum(e["event"] == name for e in counted) for name in ("kill", "freeze", "broker", "damage", "died")},
    "final_metrics": final, "state_mb": soak.folder_mb(state),
}
summary["every_label_learned_once"] = summary["labelled"] == produced["labels"] and summary["unknown_labels"] == 0
summary["every_reading_accounted_for"] = summary["pending"] + summary["expired"] + summary["labelled"] == produced["readings"]
summary["every_reading_has_a_prediction"] = seen["ids"] == produced["readings"] and seen["missing_below_highest"] == 0
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))

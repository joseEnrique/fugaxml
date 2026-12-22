"""docs/capabilities.md says what the probe finds."""
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def test_the_capability_tables_are_those_the_probe_prints():
    done = subprocess.run([sys.executable, os.path.join(ROOT, "docs", "reports", "capabilities", "probe.py")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    rows = [line for line in done.stdout.split("\n") if line.startswith("| `")]
    page = open(os.path.join(ROOT, "docs", "capabilities.md"), encoding="utf-8").read()
    assert len(rows) > 45
    missing = [row for row in rows if row not in page]
    assert not missing, "run the probe and paste its tables into docs/capabilities.md: " + "; ".join(missing[:3])

"""The JavaScript package is tested against results of this API kept in a file:
the file must be what this API gives now."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

REFERENCE = Path(__file__).parents[2] / "crates" / "fugaxml-wasm" / "test"


def test_reference_of_the_javascript_tests_is_current(tmp_path):
    subprocess.run([sys.executable, str(REFERENCE / "reference.py"), str(tmp_path / "now.json")], check=True, capture_output=True)
    now, kept = json.loads((tmp_path / "now.json").read_text()), json.loads((REFERENCE / "reference.json").read_text())
    assert now.keys() == kept.keys()
    for name in kept:   # not ==: exp and ln of another C library may change the last digit of a long sum
        assert now[name] == pytest.approx(kept[name], rel=1e-9), name

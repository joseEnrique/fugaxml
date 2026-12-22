"""A small version of docs/reports/final/experiment.py: machines with rare failures, a drift, late, missing and
repeated labels, and one restart."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "docs", "reports", "final"))
import experiment  # noqa: E402

sys.path.pop(0)


@pytest.mark.parametrize("model", ["tree", "arf"])
def test_the_small_experiment(model):
    result = experiment.run(model, machines=4, days=6, seed=0)
    n = result["readings"]
    assert n == 4 * 6 * 144 and result["failures"] >= 1
    session, reported = result["session"], result["reported"]
    assert reported["predictions"] == n, "a reading delivered twice is predicted once"
    assert session["duplicates"] == reported["duplicates"] > 0 and session["duplicate_labels"] == reported["duplicate_labels"] > 0
    assert session["labelled"] + session["expired"] + session["pending"] == n, "every reading is labelled, expired or still waiting"
    assert 0.6 < session["label_coverage"] < 0.9, "15 % of the labels never come and the last ones are on their way"
    assert 6.0 <= session["mean_delay_hours"] <= 12.0
    assert result["restore_seconds"] > 0 and result["checkpoint_bytes"] > 0 and result["pending_at_restart"] > 0
    assert all(result["bytes"][part] > 0 for part in ("model", "pending", "history"))
    assert 0 <= result["all"]["macro_f1"] <= 1 and result["predict_p99_us"] >= result["predict_p50_us"] > 0
    without = experiment.run(model, machines=4, days=6, seed=0, restart=False)
    assert without["predictions_checksum"] == result["predictions_checksum"], "the restart changes no prediction"
    assert without["all"] == result["all"]

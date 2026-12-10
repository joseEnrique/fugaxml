"""Every code block of docs/examples runs, top to bottom, without error."""
import importlib.util
import os

import pytest

pytest.importorskip("pandas")
ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "examples")
spec = importlib.util.spec_from_file_location("examples_run", os.path.join(ROOT, "run.py"))
examples = importlib.util.module_from_spec(spec)
spec.loader.exec_module(examples)


@pytest.mark.parametrize("page", [os.path.basename(p) for p in examples.pages()])
def test_example_page_runs(page):
    text = examples.run(os.path.join(ROOT, page))
    assert "<!-- output -->" in text

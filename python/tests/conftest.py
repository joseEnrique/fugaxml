"""With FUGAXML_REQUIRE_FOUNDATION=1 the run fails when the optional
packages of the foundation tests are missing, instead of skipping those
tests. The release workflow sets it, so a version cannot be published with
the PyTorch tests silently left out."""
import importlib.util
import os

import pytest

REQUIRED = ("torch", "chronos", "sklearn", "pandas")


def pytest_sessionstart(session):
    if os.environ.get("FUGAXML_REQUIRE_FOUNDATION"):
        missing = [name for name in REQUIRED if importlib.util.find_spec(name) is None]
        if missing:
            raise pytest.UsageError(f"FUGAXML_REQUIRE_FOUNDATION is set and these packages are missing: {', '.join(missing)}")
    # GitHub's macOS arm64 machines are virtual, and PyTorch's oneDNN fails there in an LSTM ("could not
    # create a primitive"); the platforms workflow sets this for them. It is PyTorch's fault, not a result.
    if os.environ.get("FUGAXML_TORCH_NO_MKLDNN") and importlib.util.find_spec("torch"):
        import torch
        torch.backends.mkldnn.enabled = False

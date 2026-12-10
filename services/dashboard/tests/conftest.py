"""The dashboard tests run on the public stack alone (no overlay of this machine). `sample_plugin` adds the sample overlay's dashboard
plugin (tests/fixtures/overlay/dashboard/sample_panels.py) and its whole-card lease kind "batch" for one test."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
os.environ["STACK_OVERLAY"] = ""
os.environ["STACK_LOCAL"] = str(REPO / "tests" / "fixtures" / "no-stack.local.toml")
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

BATCH = {"batch": {"holds": "a batch job holds the GPU lease", "label": "batch job", "say": "A batch job holds the card",
                   "max_idle_s": 600.0, "max_total_s": 3600.0}}


@pytest.fixture
def sample_plugin():
    import dash_collectors as dc
    spec = importlib.util.spec_from_file_location("sample_panels", REPO / "tests/fixtures/overlay/dashboard/sample_panels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = dict(dc.gpu_lease.WHOLE_CARD)
    dc.gpu_lease.configure(BATCH)
    dc.use_plugins(mod)
    yield mod
    dc.clear_plugins()
    dc.gpu_lease.configure(saved)

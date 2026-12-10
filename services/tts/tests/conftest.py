"""These tests run on the public stack alone: an overlay set on this machine (stack.local.toml, STACK_OVERLAY) is ignored."""

import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
os.environ["STACK_OVERLAY"] = ""
os.environ["STACK_LOCAL"] = str(_REPO / "tests" / "fixtures" / "no-stack.local.toml")

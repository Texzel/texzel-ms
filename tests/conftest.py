"""The public tests run against the public stack alone: an overlay set on this machine (stack.local.toml, STACK_OVERLAY) is ignored.
A test that needs an overlay sets STACK_OVERLAY to tests/fixtures/overlay itself."""

import os
from pathlib import Path


def pytest_configure(config):
    os.environ["STACK_OVERLAY"] = ""
    os.environ["STACK_LOCAL"] = str(Path(__file__).resolve().parent / "fixtures" / "no-stack.local.toml")

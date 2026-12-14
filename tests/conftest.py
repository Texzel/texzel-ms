"""The public tests run against the public stack alone: an overlay set on this machine (stack.local.toml, STACK_OVERLAY) is ignored.
A test that needs an overlay sets STACK_OVERLAY to tests/fixtures/overlay itself."""

import os
import subprocess
from pathlib import Path

import pytest


def pytest_configure(config):
    os.environ["STACK_OVERLAY"] = ""
    os.environ["STACK_LOCAL"] = str(Path(__file__).resolve().parent / "fixtures" / "no-stack.local.toml")
    os.environ.pop("STACK_UPDATES_PYTHON", None)


@pytest.fixture
def sign_all(monkeypatch):
    """For tests of the move and the rollback, which are not about the signed list: `sign_all(stack, clone, [rev, ...])` makes `stack update` see
    each commit as a signed release (oldest first, 0.1.0, 0.2.0 ...), with the right tree hash. The real check is tests/test_update_signed.py."""

    def install(stack, clone, commits):
        def signed_releases(m, bundle=None, accept_stale=False):
            tree = lambda c: subprocess.run(["git", "-C", str(clone), "rev-parse", f"{c}^{{tree}}"], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
            rels = [{"version": f"0.{i + 1}.0", "channel": "stable", "commit": c, "tree": tree(c), "released": "", "security": False, "requires": {}, "notes": "",
                     "path": f"ms/stable/texzel-ms-0.{i + 1}.0.json"} for i, c in enumerate(commits)]
            return {"releases": rels[::-1], "skipped": [], "root_version": 1, "mirror": "stub", "stale": False, "channel": "stable"}

        monkeypatch.setattr(stack, "signed_releases", signed_releases)

    return install

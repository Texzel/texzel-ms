"""The `[updates]` table of the manifest (the signed release list `stack update` checks) and the venv that `stack install` makes for it.
Needs no python-tuf: the real check is tests/test_update_signed.py."""

import importlib.machinery
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def stack(tmp_path, monkeypatch):
    loader = importlib.machinery.SourceFileLoader("stack_cli_upd_cfg", str(ROOT / "bin/stack"))
    spec = importlib.util.spec_from_loader("stack_cli_upd_cfg", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    monkeypatch.setattr(mod, "UNIT_DIR", tmp_path / "units")
    monkeypatch.setattr(mod, "systemctl", lambda *a: type("R", (), {"stdout": "", "stderr": "", "returncode": 0})())
    return mod


def test_the_public_manifest_checks_the_stable_channel_against_the_shipped_root_and_names_no_mirror(stack):
    u = stack.load()["updates"]
    assert u["channel"] == "stable" and u["mirrors"] == [] and u["root"] == "scripts/update_root.json"
    assert u["venv"] == "services/updates/.venv" and any(r.startswith("tuf") for r in u["requirements"])
    assert (ROOT / u["root"]).is_file() and not (ROOT / "scripts/update_root.NOTE.txt").exists()


def test_the_shipped_root_is_the_texzel_root_of_version_1(stack):
    signed = json.loads((ROOT / "scripts/update_root.json").read_text())["signed"]
    assert signed["_type"] == "root" and signed["version"] == 1 and signed["roles"]["root"]["threshold"] == 2
    assert len(signed["roles"]["root"]["keyids"]) == 3 and len(signed["roles"]["targets"]["keyids"]) == 2


def test_install_makes_the_venv_of_the_release_check_once(stack, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(stack, "sh", lambda cmd, check=False, **kw: seen.append(cmd) or type("R", (), {"stdout": "", "stderr": "", "returncode": 0})())
    m = {"_root": tmp_path / "root", "stack": {}, "engines": {}, "models": {}, "services": {}, "updates": {"venv": "services/updates/.venv", "requirements": ["tuf>=7.0.1"]}}
    assert stack.cmd_install(m, dry=False) == 0
    assert [c[:2] for c in seen] == [["uv", "venv"], ["uv", "pip"]] and "tuf>=7.0.1" in seen[1]
    (tmp_path / "root/services/updates/.venv/bin").mkdir(parents=True)
    (tmp_path / "root/services/updates/.venv/bin/python").write_text("")
    seen.clear()
    assert stack.cmd_install(m, dry=False) == 0 and seen == []  # a second run leaves the venv alone


def test_the_check_uses_the_python_of_the_venv_when_it_exists(stack, tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(stack, "sh", lambda cmd, **kw: ran.append(cmd) or type("R", (), {"stdout": json.dumps({"releases": [], "stale": False}), "stderr": "", "returncode": 0})())
    m = {"_root": tmp_path / "root", "updates": {"venv": "services/updates/.venv", "mirrors": ["https://a.example", "/srv/list"], "channel": "beta"}}
    stack.signed_releases(m)
    assert ran[-1][0] == str(Path(stack.sys.executable))  # no venv yet: the python that runs bin/stack
    (tmp_path / "root/services/updates/.venv/bin").mkdir(parents=True)
    (tmp_path / "root/services/updates/.venv/bin/python").write_text("")
    stack.signed_releases(m)
    cmd = ran[-1]
    assert cmd[0] == str(tmp_path / "root/services/updates/.venv/bin/python") and cmd[1].endswith("scripts/release_check.py")
    assert cmd[cmd.index("--channel") + 1] == "beta" and [cmd[i + 1] for i, a in enumerate(cmd) if a == "--mirror"] == ["https://a.example", "/srv/list"]


def test_a_check_that_cannot_run_is_a_refusal_with_the_reason(stack, tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "sh", lambda cmd, **kw: type("R", (), {"stdout": "", "stderr": "Traceback ... boom", "returncode": 1})())
    with pytest.raises(stack.ReleaseError, match="did not run.*boom"):
        stack.signed_releases({"_root": tmp_path, "updates": {}})

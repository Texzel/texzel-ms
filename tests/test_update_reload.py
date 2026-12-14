"""`stack update` reloads the llama-swap models whose code changed.

Found on the box 2026-11-30: llama-swap starts the router as model "auto" and keeps the process, so after `stack update` it still ran
the code it was started with, until someone ran `stack unload auto`. Now the update unloads each model whose service folder changed
between the two revisions (through cmd_unload), never while a busy hook says a job runs and never over a router job in flight, and says so.
"""
import importlib.machinery
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def stack():
    sys.path.insert(0, str(HERE / "scripts"))
    loader = importlib.machinery.SourceFileLoader("stack_cli_reload", str(HERE / "bin/stack"))
    spec = importlib.util.spec_from_loader("stack_cli_reload", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A clone with three commits: router code, other code, parakeet code. Returns (clone, [rev0, rev1, rev2, rev3])."""
    remote, clone = tmp_path / "remote", tmp_path / "clone"
    remote.mkdir()
    git(remote, "init", "-q", "-b", "master")
    git(remote, "config", "user.email", "t@t")
    git(remote, "config", "user.name", "t")
    revs = []
    for path in ("README", "services/router/longform.py", "docs/notes.md", "services/parakeet/serve.py"):
        (remote / path).parent.mkdir(parents=True, exist_ok=True)
        (remote / path).write_text(path)
        git(remote, "add", "-A")
        git(remote, "commit", "-qm", path)
        revs.append(git(remote, "rev-parse", "HEAD"))
    subprocess.run(["git", "clone", "-q", str(remote), str(clone)], check=True)
    return clone, revs


MANIFEST = {"_root": Path("/nonexistent"), "services": {
    "llama-swap": {"kind": "llama-swap", "port": 8090, "dir": "services/llama-swap"},
    "router": {"dir": "services/router", "managed_by": "llama-swap", "model": "auto"},
    "parakeet": {"dir": "services/parakeet", "managed_by": "llama-swap"},
}}


def test_the_model_is_the_service_name_unless_the_manifest_names_one(stack, repo, monkeypatch):
    clone, revs = repo
    monkeypatch.setattr(stack, "HERE", clone)
    assert stack.changed_models(MANIFEST, revs[0], revs[1]) == ["auto"]        # the router is model "auto"
    assert stack.changed_models(MANIFEST, revs[1], revs[2]) == []              # docs only
    assert stack.changed_models(MANIFEST, revs[2], revs[3]) == ["parakeet"]
    assert stack.changed_models(MANIFEST, revs[0], revs[3]) == ["auto", "parakeet"]


def test_the_real_manifest_names_the_router_model(stack):
    assert stack.load()["services"]["router"]["model"] == "auto"


@pytest.fixture
def swap(stack, monkeypatch):
    seen = {"unloaded": [], "idle": {"idle": True}, "render": ""}
    monkeypatch.setattr(stack.overlay, "wait_idle", lambda base, wait, **k: seen["render"])
    monkeypatch.setattr(stack.overlay, "busy", lambda base, m=None: ("an image render", seen["render"]) if seen["render"] else None)
    monkeypatch.setattr(stack, "probe_json", lambda url, timeout=8: (200, seen["idle"]))
    monkeypatch.setattr(stack, "cmd_unload", lambda m, rest: seen["unloaded"].append(rest) or 0)
    monkeypatch.setattr(stack, "run_stack", lambda *a: (0, "ok"))
    return seen


def test_a_changed_model_is_unloaded_between_up_and_check(stack, swap, monkeypatch):
    order = []
    monkeypatch.setattr(stack, "run_stack", lambda *a: order.append(a[0]) or (0, "ok"))
    monkeypatch.setattr(stack, "cmd_unload", lambda m, rest: order.append(("unload", *rest)) or 0)
    ok, text = stack.finish_update(MANIFEST, False, ["auto"])
    assert ok and order == ["install", "up", ("unload", "auto"), "check"]
    assert "reload: auto unloaded" in text


def test_nothing_is_unloaded_when_no_model_code_changed(stack, swap):
    ok, text = stack.finish_update(MANIFEST, False, [])
    assert ok and swap["unloaded"] == [] and "reload" not in text


def test_a_render_refuses_the_reload_and_says_what_still_runs_the_old_code(stack, swap):
    swap["render"] = "an image render is running"
    ok, text = stack.finish_update(MANIFEST, False, ["auto"])
    assert ok and swap["unloaded"] == []
    assert "not done, an image render is running" in text and "stack unload auto" in text


def test_a_router_job_in_flight_is_not_killed_by_the_reload(stack, swap):
    swap["idle"] = {"idle": False}
    ok, text = stack.finish_update(MANIFEST, False, ["auto"])
    assert ok and swap["unloaded"] == [] and "the router has a job running" in text


def test_a_failed_unload_is_said_and_does_not_fail_the_update(stack, swap, monkeypatch):
    monkeypatch.setattr(stack, "cmd_unload", lambda m, rest: 1)
    ok, text = stack.finish_update(MANIFEST, False, ["auto"])
    assert ok and "FAILED to unload" in text


def test_update_unloads_the_router_after_a_commit_that_changed_it(stack, repo, swap, monkeypatch, tmp_path, capsys, sign_all):
    clone, revs = repo
    git(clone, "reset", "-q", "--hard", revs[0])
    monkeypatch.setattr(stack, "HERE", clone)
    sign_all(stack, clone, revs)
    monkeypatch.setattr(stack, "rendered", lambda m: {})
    m = {**MANIFEST, "_root": tmp_path / "root"}
    (tmp_path / "root").mkdir()
    assert stack.cmd_update(m, ["--to", revs[1]]) == 0
    assert swap["unloaded"] == [["auto"]]
    assert "reload: auto unloaded" in capsys.readouterr().out


def test_a_rollback_reloads_what_the_rollback_changed(stack, repo, swap, monkeypatch, tmp_path):
    clone, revs = repo
    monkeypatch.setattr(stack, "HERE", clone)
    monkeypatch.setattr(stack, "rendered", lambda m: {})
    git(clone, "reset", "-q", "--hard", revs[1])     # now at the router commit; going back to revs[0] changes the router
    m = {**MANIFEST, "_root": tmp_path / "root"}
    assert stack.rollback(m, revs[0]) == 0
    assert swap["unloaded"] == [["auto"]]

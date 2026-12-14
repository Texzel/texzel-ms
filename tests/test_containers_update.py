"""bin/stack check (containers) and bin/stack update (keep, refuse during a render, roll back on FAIL)."""

import importlib.machinery
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_stack():
    loader = importlib.machinery.SourceFileLoader("stack_cli_cu", str(ROOT / "bin/stack"))
    spec = importlib.util.spec_from_loader("stack_cli_cu", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture
def stack():
    return load_stack()


def done(out="", rc=0, err=""):
    return subprocess.CompletedProcess([], rc, out, err)


class FakeDocker:
    """A fake Docker CLI: `docker inspect NAME` and `docker compose up ... SERVICE` over a dict of container states."""

    def __init__(self, states):
        self.states = states  # name -> dict(running, restarting, health, networks)
        self.compose_calls = []
        self.recreate_fixes = True

    def sh(self, cmd, **kw):
        if cmd[:2] == ["docker", "inspect"]:
            s = self.states.get(cmd[2])
            if s is None:
                return done(rc=1, err="No such object")
            health = {"Health": {"Status": s["health"]}} if s.get("health") else {}
            nets = {f"n{i}": {} for i in range(s.get("networks", 1))}
            return done(json.dumps([{"State": {"Running": s.get("running", True), "Restarting": s.get("restarting", False),
                                               "Status": "restarting" if s.get("restarting") else "running", **health},
                                     "NetworkSettings": {"Networks": nets}}]))
        if cmd[:2] == ["docker", "compose"]:
            self.compose_calls.append((cmd[2:], str(kw.get("cwd"))))
            if self.recreate_fixes:
                name = {"server": "srv", "db": "db"}[cmd[-1]]
                self.states[name] = {"running": True, "health": "healthy", "networks": 1}
            return done()
        raise AssertionError(cmd)


def cmanifest(tmp_path):
    return {"_root": tmp_path, "containers": [
        {"name": "srv", "project": "~/projects/app", "service": "server"},
        {"name": "db", "project": "~/projects/app", "service": "db"}]}


@pytest.fixture
def docker(stack, monkeypatch):
    def make(states):
        d = FakeDocker(states)
        monkeypatch.setattr(stack, "sh", d.sh)
        monkeypatch.setattr("time.sleep", lambda s: None)
        return d
    return make


HEALTHY = {"running": True, "health": "healthy", "networks": 1}


def test_healthy_containers_are_ok_and_nothing_is_recreated(stack, tmp_path, docker):
    d = docker({"srv": dict(HEALTHY), "db": {"running": True, "networks": 2}})  # db has no health check
    assert stack.check_containers(cmanifest(tmp_path)) == (True, "containers=2/2ok")
    assert d.compose_calls == []


def test_no_containers_in_the_manifest_adds_no_field(stack, tmp_path):
    assert stack.check_containers({"_root": tmp_path}) == (True, "")


def test_a_container_with_no_network_is_recreated_logged_and_ok(stack, tmp_path, docker):
    d = docker({"srv": {"running": True, "health": "healthy", "networks": 0}, "db": dict(HEALTHY)})
    ok, field = stack.check_containers(cmanifest(tmp_path))
    assert ok and field == "containers=2/2ok,recreated=srv"
    assert d.compose_calls == [(["up", "-d", "--no-deps", "--no-build", "--force-recreate", "server"], str(Path.home() / "projects/app"))]
    log = (tmp_path / "logs/container-recreate.log").read_text()
    assert "recreate srv (no-network)" in log and log.rstrip().endswith("ok")


def test_a_restart_loop_is_recreated(stack, tmp_path, docker):
    d = docker({"srv": {"running": True, "restarting": True, "networks": 1}, "db": dict(HEALTHY)})
    ok, field = stack.check_containers(cmanifest(tmp_path))
    assert ok and "recreated=srv" in field and len(d.compose_calls) == 1


def test_a_recreate_that_does_not_help_is_a_fail(stack, tmp_path, docker):
    d = docker({"srv": {"running": True, "health": "healthy", "networks": 0}, "db": dict(HEALTHY)})
    d.recreate_fixes = False
    ok, field = stack.check_containers(cmanifest(tmp_path))
    assert not ok and "bad=srv:no-network-recreate-failed" in field
    assert "FAILED" in (tmp_path / "logs/container-recreate.log").read_text() or "no-network" in field


def test_an_unhealthy_container_fails_and_is_not_recreated(stack, tmp_path, docker):
    d = docker({"srv": dict(HEALTHY), "db": {"running": True, "health": "unhealthy", "networks": 1}})
    ok, field = stack.check_containers(cmanifest(tmp_path))
    assert not ok and field == "containers=1/2ok,bad=db:unhealthy"
    assert d.compose_calls == []


def test_a_stopped_or_missing_container_fails(stack, tmp_path, docker):
    docker({"srv": {"running": False, "networks": 1}})
    ok, field = stack.check_containers(cmanifest(tmp_path))
    assert not ok and "srv:down" in field and "db:missing" in field


def test_the_status_line_gains_containers_and_fails_on_a_bad_one(stack, tmp_path, docker, monkeypatch):
    docker({"srv": dict(HEALTHY), "db": {"running": True, "health": "unhealthy", "networks": 1}})
    monkeypatch.setattr(stack, "systemctl", lambda *a: type("R", (), {"stdout": ("active" if a[0] == "is-active" else "enabled") + "\n", "stderr": "", "returncode": 0})())
    monkeypatch.setattr(stack, "probe_json", lambda url, timeout=8: (200, {"idle": True}))
    monkeypatch.setattr(stack, "gpu_mem", lambda: "1/2MiB")
    monkeypatch.setattr(stack, "linger_on", lambda: True)
    m = {**cmanifest(tmp_path), "services": {"llama-swap": {"kind": "llama-swap", "port": 8090}}}
    ok, line = stack.check_line(m, "T")
    assert not ok and line.startswith("T FAIL containers=1/2ok,bad=db:unhealthy |")
    assert line.endswith("linger=yes containers=1/2ok,bad=db:unhealthy")


def test_the_public_manifest_lists_no_containers(stack, monkeypatch):
    monkeypatch.setenv("STACK_OVERLAY", "")
    assert stack.overlay.load_manifest(stack.HERE).get("containers", []) == []


# ------------------------------------------------------------------ update
def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    """A remote, and a clone that is one commit behind it. Returns (clone, v1, v2)."""
    remote, clone = tmp_path / "remote", tmp_path / "clone"
    remote.mkdir()
    git(remote, "init", "-q", "-b", "master")
    git(remote, "config", "user.email", "t@t")
    git(remote, "config", "user.name", "t")
    (remote / "f").write_text("1")
    git(remote, "add", "f")
    git(remote, "commit", "-qm", "one")
    v1 = git(remote, "rev-parse", "HEAD")
    subprocess.run(["git", "clone", "-q", str(remote), str(clone)], check=True)
    (remote / "f").write_text("2")
    git(remote, "commit", "-qam", "two")
    return clone, v1, git(remote, "rev-parse", "HEAD")


@pytest.fixture
def upd(stack, tmp_path, repos, monkeypatch, sign_all):
    clone, v1, v2 = repos
    monkeypatch.setattr(stack, "HERE", clone)
    sign_all(stack, clone, [v1, v2])  # the move and the rollback are tested here; the signed list is tested in test_update_signed.py
    monkeypatch.setattr(stack.overlay, "wait_idle", lambda base, wait, **k: "")
    calls = []

    def run_stack(*a):
        calls.append((a, git(clone, "rev-parse", "HEAD")))
        return 0, "ok"

    monkeypatch.setattr(stack, "run_stack", run_stack)
    monkeypatch.setattr(stack, "rendered", lambda m: {})
    m = {"_root": tmp_path / "root", "services": {"llama-swap": {"kind": "llama-swap", "port": 8090}}}
    (tmp_path / "root").mkdir()
    return stack, m, clone, v1, v2, calls


def test_update_moves_runs_install_up_check_and_keeps_the_old_version(upd, capsys):
    stack, m, clone, v1, v2, calls = upd
    assert stack.cmd_update(m, []) == 0
    assert git(clone, "rev-parse", "HEAD") == v2
    assert [c[0] for c in calls] == [("install",), ("up",), ("check",)] and all(c[1] == v2 for c in calls)
    assert json.loads((m["_root"] / "logs/update/previous.json").read_text()) == {"rev": v1}
    assert "stack update --rollback" in capsys.readouterr().out


def test_update_refuses_during_a_render_and_changes_nothing(upd, monkeypatch, capsys):
    stack, m, clone, v1, v2, calls = upd
    monkeypatch.setattr(stack.overlay, "wait_idle", lambda base, wait, **k: "a render is running")
    assert stack.cmd_update(m, []) == 1
    assert git(clone, "rev-parse", "HEAD") == v1 and calls == []
    assert "refused" in capsys.readouterr().out


def test_dry_run_changes_nothing_and_says_what_it_would_do(upd, capsys):
    stack, m, clone, v1, v2, calls = upd
    assert stack.cmd_update(m, ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert git(clone, "rev-parse", "HEAD") == v1 and calls == [] and not (m["_root"] / "logs/update").exists()
    assert "Dry run" in out and "two" in out and "stack check" in out


def test_a_failing_check_rolls_back_to_the_old_version(upd, capsys):
    stack, m, clone, v1, v2, calls = upd
    assert stack.cmd_update(m, ["--fail-check"]) == 1
    assert git(clone, "rev-parse", "HEAD") == v1
    assert [c[0] for c in calls] == [("install",), ("up",), ("check",)] * 2
    assert all(c[1] == v2 for c in calls[:3]) and all(c[1] == v1 for c in calls[3:])
    assert "Rolled back" in capsys.readouterr().out
    assert "FAIL" in (m["_root"] / "logs/update/update.log").read_text()


def test_a_real_check_failure_also_rolls_back(upd, monkeypatch):
    stack, m, clone, v1, v2, calls = upd
    seen = []

    def run_stack(*a):
        seen.append(a)
        return (1, "FAIL down=x") if a == ("check",) and len(seen) == 3 else (0, "ok")

    monkeypatch.setattr(stack, "run_stack", run_stack)
    assert stack.cmd_update(m, []) == 1
    assert git(clone, "rev-parse", "HEAD") == v1 and len(seen) == 6


def test_if_the_old_version_fails_too_the_result_is_2(upd, monkeypatch):
    stack, m, clone, v1, v2, calls = upd
    monkeypatch.setattr(stack, "run_stack", lambda *a: (1, "FAIL") if a == ("check",) else (0, "ok"))
    assert stack.cmd_update(m, []) == 2


def test_a_dirty_folder_is_refused(upd, capsys):
    stack, m, clone, v1, v2, calls = upd
    (clone / "f").write_text("local edit")
    assert stack.cmd_update(m, []) == 1 and calls == []
    assert "not saved in git" in capsys.readouterr().out


def test_rollback_goes_back_to_the_saved_version(upd):
    stack, m, clone, v1, v2, calls = upd
    assert stack.cmd_update(m, []) == 0
    assert stack.cmd_update(m, ["--rollback"]) == 0
    assert git(clone, "rev-parse", "HEAD") == v1


def test_update_saves_the_installed_units(upd, tmp_path, monkeypatch):
    stack, m, clone, v1, v2, calls = upd
    unit = tmp_path / "root/generated/systemd/x.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("old unit")
    monkeypatch.setattr(stack, "rendered", lambda m: {unit: "old unit"})
    assert stack.cmd_update(m, []) == 0
    assert (m["_root"] / "logs/update/units/x.service").read_text() == "old unit"

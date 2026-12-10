"""bin/stack check: the timed status line, and the timer that runs it after boot and every 15 minutes."""

import importlib.machinery
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_stack():
    loader = importlib.machinery.SourceFileLoader("stack_cli_check", str(ROOT / "bin/stack"))
    spec = importlib.util.spec_from_loader("stack_cli_check", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture
def stack():
    return load_stack()


def manifest(tmp_path):
    return {
        "_root": tmp_path,
        "services": {
            "llama-swap": {"kind": "llama-swap", "port": 8090},
            "router": {"managed_by": "llama-swap"},
        },
        "check": {"extra_units": ["bot.service"]},
    }


def fake(stack, monkeypatch, active="active", enabled="enabled", health=200, idle=True, gpu="5000/12288MiB", linger=True):
    def systemctl(*a):
        out = active if a[0] == "is-active" else enabled
        if isinstance(out, dict):
            out = out.get(a[1], "active" if a[0] == "is-active" else "enabled")
        return type("R", (), {"stdout": out + "\n", "stderr": "", "returncode": 0})()

    def probe(url, timeout=8):
        if isinstance(health, Exception) and url.endswith("/health"):
            raise health
        return (health, {}) if url.endswith("/health") else (200, {"idle": idle})

    monkeypatch.setattr(stack, "systemctl", systemctl)
    monkeypatch.setattr(stack, "probe_json", probe)
    monkeypatch.setattr(stack, "gpu_mem", lambda: gpu)
    monkeypatch.setattr(stack, "linger_on", lambda: linger)


def test_everything_up_is_one_ok_line(stack, tmp_path, monkeypatch):
    fake(stack, monkeypatch)
    ok, line = stack.check_line(manifest(tmp_path), "T")
    assert ok
    assert line == "T OK units=2/2up,2/2enabled router=200 idle=true gpu=5000/12288MiB linger=yes"
    assert "\n" not in line


def test_the_check_covers_the_extra_units(stack, tmp_path):
    assert stack.service_units(manifest(tmp_path), []) == ["llama-swap.service"]


def test_a_stopped_unit_fails_and_is_named(stack, tmp_path, monkeypatch):
    fake(stack, monkeypatch, active={"bot.service": "inactive"})
    ok, line = stack.check_line(manifest(tmp_path), "T")
    assert not ok and "FAIL down=bot.service" in line and "units=1/2up" in line


def test_a_unit_not_enabled_for_boot_fails(stack, tmp_path, monkeypatch):
    fake(stack, monkeypatch, enabled={"llama-swap.service": "disabled"})
    ok, line = stack.check_line(manifest(tmp_path), "T")
    assert not ok and "not-enabled=llama-swap.service" in line


def test_router_down_idle_unreachable_gpu_and_linger_fail(stack, tmp_path, monkeypatch):
    fake(stack, monkeypatch, health=ConnectionRefusedError(), gpu="", linger=False)
    ok, line = stack.check_line(manifest(tmp_path), "T")
    assert not ok
    assert "router=ConnectionRefusedError" in line and "gpu=unavailable" in line and "linger=off" in line


def test_busy_router_is_not_a_failure(stack, tmp_path, monkeypatch):
    fake(stack, monkeypatch, idle=False)
    ok, line = stack.check_line(manifest(tmp_path), "T")
    assert ok and "idle=false" in line


def test_cmd_check_appends_and_trims_the_log(stack, tmp_path, monkeypatch, capsys):
    fake(stack, monkeypatch)
    monkeypatch.setattr(stack, "CHECK_LOG_LINES", 3)
    m = manifest(tmp_path)
    for _ in range(5):
        assert stack.cmd_check(m) == 0
    log = (tmp_path / "logs/status-check.log").read_text().splitlines()
    assert len(log) == 3 and all(" OK " in x for x in log)
    fake(stack, monkeypatch, linger=False)
    assert stack.cmd_check(m) == 1
    assert " FAIL " in capsys.readouterr().out.splitlines()[-1]


def test_the_real_manifest_renders_a_boot_and_15_minute_timer(stack):
    files = {p.name: t for p, t in stack.rendered(stack.load()).items()}
    timer = files["status-check.timer"]
    assert "OnBootSec=2min" in timer and "OnUnitActiveSec=15min" in timer and "OnCalendar" not in timer
    assert "WantedBy=timers.target" in timer
    svc = files["status-check.service"]
    assert "Type=oneshot" in svc and "bin/stack check" in svc and "[Install]" not in svc
    assert "status-check.timer" in stack.service_units(stack.load(), [])



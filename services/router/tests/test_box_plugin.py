"""The box plugin of texzel-sr (box_plugin.py): the busy hooks and GPU lease reasons reach GET /idle and the Parakeet device choice, the lease
routes and the job guard are mounted, and run.sh starts the package with the plugin. llama-swap and the leases are stand-ins.

Run: services/router/.venv/bin/python -m pytest services/router/tests"""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
pytest.importorskip("texzel_sr", reason="run these with services/router/.venv/bin/python (texzel-sr is installed there)")
import box_plugin  # noqa: E402
from texzel_sr import device, longform, plugins  # noqa: E402


@pytest.fixture(autouse=True)
def loaded():
    plugins.clear()
    plugins.load("box_plugin")
    yield
    plugins.clear()


def world(monkeypatch, running, lease=None, voice=None):
    monkeypatch.setattr(longform, "fetch_running", lambda base=None: running)
    monkeypatch.setattr(box_plugin.overlay, "busy_reason", lambda base=None, m=None: lease)
    monkeypatch.setattr(box_plugin.gpu_lease, "reason", lambda *a, **k: voice)


def test_idle_with_no_lease_and_no_render(monkeypatch):
    world(monkeypatch, {"omniasr": "ready"})
    assert longform.idle() == {"idle": True, "reasons": [], "active": 0, "in_flight": {}}


def test_a_busy_hook_makes_it_busy(monkeypatch):
    world(monkeypatch, {"omniasr": "ready"}, lease="render-bot holds 1 open lease(s)")
    out = longform.idle()
    assert out["idle"] is False and out["reasons"] == ["render-bot holds 1 open lease(s)"]


def test_a_voice_lease_is_busy_when_no_render_runs(monkeypatch):
    world(monkeypatch, {"omniasr": "ready"}, voice="a voice conversation is open")
    assert longform.idle()["reasons"] == ["a voice conversation is open"]


def test_the_parakeet_device_choice_sees_the_render(monkeypatch):
    world(monkeypatch, {}, lease="imagegen has a job running or pending")
    assert "imagegen" in device.render_busy()
    world(monkeypatch, {})
    assert device.render_busy() is None


def test_the_plugin_mounts_the_lease_routes_and_the_guard():
    assert plugins.route("GET", "/v1/lease", b"", plugins.Context(swap="http://127.0.0.1:1", jobs=lambda: 0)) is not None
    assert plugins.route("GET", "/v1/other", b"", plugins.Context(swap="http://127.0.0.1:1", jobs=lambda: 0)) is None


def test_run_sh_starts_the_package_with_the_plugin():
    sh = (HERE.parent / "run.sh").read_text()
    assert "-m texzel_sr" in sh and "ROUTER_PLUGINS" in sh and "box_plugin" in sh and "PYTHONPATH" in sh
    assert (HERE.parent / "box_plugin.py").is_file()

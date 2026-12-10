"""bin/stack: a retired service stays retired, and restart or unload refuse while a busy hook of the overlay answers."""

import importlib.machinery
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_stack():
    loader = importlib.machinery.SourceFileLoader("stack_cli", str(ROOT / "bin/stack"))
    spec = importlib.util.spec_from_loader("stack_cli", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture
def stack(tmp_path, monkeypatch):
    mod = load_stack()
    monkeypatch.setattr(mod, "UNIT_DIR", tmp_path / "units")
    monkeypatch.setattr(mod, "systemctl", lambda *a: type("R", (), {"stdout": "", "stderr": "", "returncode": 0})())
    return mod


def manifest(tmp_path, retired: bool):
    return {
        "_root": tmp_path / "root", "stack": {}, "engines": {}, "models": {},
        "services": {
            "live": {"description": "live", "exec": "/bin/true", "port": 1},
            "old": {"description": "old", "exec": "/bin/true", "socket": "0.0.0.0:9000", "port": 9000, "retired": retired},
        },
    }


def test_retired_service_gets_no_generated_units(stack, tmp_path):
    names = {p.name for p in stack.rendered(manifest(tmp_path, True))}
    assert "live.service" in names
    assert not {"old.service", "old.socket"} & names


def test_service_without_the_flag_is_still_rendered(stack, tmp_path):
    names = {p.name for p in stack.rendered(manifest(tmp_path, False))}
    assert {"old.service", "old.socket"} <= names


def test_install_does_not_link_a_retired_service(stack, tmp_path):
    m = manifest(tmp_path, True)
    assert stack.cmd_install(m, dry=False) == 0
    linked = {p.name for p in (tmp_path / "units").iterdir()}
    assert linked == {"live.service"}
    assert stack.cmd_install(m, dry=False) == 0  # a second run still links nothing new
    assert {p.name for p in (tmp_path / "units").iterdir()} == {"live.service"}


def test_up_and_down_skip_a_retired_service(stack, tmp_path):
    m = manifest(tmp_path, True)
    assert stack.service_units(m, []) == ["live.service"]
    assert stack.service_units(m, ["old"]) == []


def test_the_real_manifest_has_no_whisper_server(stack):
    m = stack.load()
    assert "whisper-server" not in m["services"]
    assert not any("whisper" in k for k in m.get("hf_cache", {}).get("keep", []))
    names = {p.name for p in stack.rendered(m)}
    assert not any(n.startswith("whisper-server") for n in names)
    assert "llama-swap.service" in names


def test_the_mms_aligner_is_optional_labelled_and_never_fetched_by_default(stack):
    """WP-O7: Meta's MMS_FA is CC BY-NC 4.0. It is never bundled, never in a plain `stack fetch`, and the catalog says so."""
    m = stack.load()
    x = m["models"]["mms-fa"]
    assert x["optional"] is True and x["non_commercial"] is True and x["bundled"] is False
    assert x["license"] == "CC BY-NC 4.0" and "Non-commercial" in x["license_label"]
    assert "mms-fa" not in stack.default_fetch(m) and "omniasr-3b" in stack.default_fetch(m)


def test_restart_of_llama_swap_is_refused_while_a_render_runs(stack, tmp_path, monkeypatch, capsys):
    m = {"_root": tmp_path, "services": {"llama-swap": {"kind": "llama-swap", "port": 8090}}}
    calls = []
    monkeypatch.setattr(stack, "systemctl", lambda *a: calls.append(a) or type("R", (), {"stdout": "", "stderr": "", "returncode": 0})())
    monkeypatch.setattr(stack.overlay, "wait_idle", lambda base, wait, **k: "imagegen has a job running or pending")
    assert stack.cmd_restart(m, ["llama-swap"]) == 1
    assert calls == []
    assert "refused" in capsys.readouterr().out
    assert stack.cmd_restart(m, ["llama-swap", "--force"]) == 0
    assert calls and calls[0][0] == "restart"


def test_unload_all_is_refused_but_unloading_another_model_is_not(stack, tmp_path, monkeypatch):
    m = {"_root": tmp_path, "services": {"llama-swap": {"kind": "llama-swap", "port": 1}}}
    monkeypatch.setattr(stack.overlay, "wait_idle", lambda base, wait, **k: "imagegen has a job running or pending")
    assert stack.cmd_unload(m, []) == 1
    assert stack.cmd_unload(m, ["imagegen"]) == 1
    # unloading the speech model does not touch the renderer, so it is not held back (the call itself fails: no server)
    assert stack.cmd_unload(m, ["omniasr"]) == 1

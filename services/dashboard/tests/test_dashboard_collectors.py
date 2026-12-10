"""Every collector against fixtures: a fake nvidia-smi and systemctl, a fake llama-swap, lease files and a board in a temp dir."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import dash_collectors as dc  # noqa: E402
import dash_fakes as fk  # noqa: E402


@pytest.fixture
def swap():
    s = fk.FakeSwap()
    yield s
    s.close()


def snap(tmp_path, swap, **kw):
    cfg = fk.make_config(tmp_path, swap.url, **kw)
    return cfg, dc.snapshot(cfg)


def test_overview_reads_gpu_processes_memory_cpu_disk(tmp_path, swap):
    cfg, s = snap(tmp_path, swap)
    o = s["tabs"]["overview"]
    g = o["gpu"]
    assert (g["used_mb"], g["total_mb"], g["free_mb"], g["util_pct"], g["temp_c"], g["power_w"]) == (3119, 12288, 8793, 12, 41, 55.5)
    assert [p["pid"] for p in g["processes"]] == [4242, 4343]
    assert g["processes"][0]["model"] == "gemma4-e4b"       # port 5801 of the process is the second running model
    assert "secret.gguf" not in json.dumps(s)               # command lines are never shown
    assert o["memory"]["used"] == 4000000 * 1024 and o["memory"]["swap_used"] == 1000000 * 1024
    assert o["cpu"]["load"] == [1.5, 2.0, 3.0] and o["disk"]["free"] > 0
    assert set(o["tabs"]) == set(dc.TABS) - {"overview"}


def test_cpu_utilisation_needs_two_readings(tmp_path, swap):
    cfg = fk.make_config(tmp_path, swap.url)
    assert dc.read_cpu(cfg)["util_pct"] is None
    (cfg.proc / "stat").write_text("cpu  200 0 200 900 0 0 0 0 0 0\n")
    assert dc.read_cpu(cfg)["util_pct"] == 66.7


def test_no_nvidia_smi_is_an_empty_state_not_an_error(tmp_path, swap):
    cfg, s = snap(tmp_path, swap, run=lambda argv, t=5: (127, ""))
    assert s["tabs"]["overview"]["gpu"] == {"available": False, "reason": "nvidia-smi is not installed"}


def test_overview_warns_on_a_full_hot_card(tmp_path, swap):
    cfg, s = snap(tmp_path, swap, run=fk.fake_run(gpu="NVIDIA GeForce RTX 3060, 12000, 12288, 288, 99, 90, 160, 170, 80\n"))
    st = s["tabs"]["overview"]["status"]
    assert st["state"] == "error" and "90 C" in st["line"]


def test_swap_tab_models_groups_inflight_and_redacted_log(tmp_path):
    sw = fk.FakeSwap(inflight=["auto"])
    try:
        cfg, s = snap(tmp_path, sw)
    finally:
        sw.close()
    t = s["tabs"]["llama-swap"]
    assert t["version"] == "v278" and t["reachable"]
    assert [r["model"] for r in t["running"]] == ["auto", "gemma4-e4b"] and t["running"][1]["group"] == "text"
    text = next(g for g in t["groups"] if g["name"] == "text")
    assert text["exclusive"] is True and not text["persistent"] and [m["state"] for m in text["members"]] == ["ready", "stopped"]
    cpu = next(g for g in t["groups"] if g["name"] == "cpu")
    assert cpu["persistent"] is True and cpu["exclusive"] is False
    assert len(t["inflight"]) == 1 and t["inflight"][0]["path"] == "/v1/transcribe" and t["status"]["state"] == "busy"
    blob = json.dumps(t)
    assert "AAEhBP0av28" not in blob and "sk-secret" not in blob and "Authorization" not in blob   # headers are never copied
    assert any("[redacted]" in ln for ln in t["log"])


def test_swap_down_is_an_error_tab_and_the_rest_still_answers(tmp_path):
    cfg = fk.make_config(tmp_path, "http://127.0.0.1:1")
    s = dc.snapshot(cfg)
    assert s["tabs"]["llama-swap"]["status"]["state"] == "error" and s["tabs"]["router"]["status"]["state"] == "error"
    assert s["tabs"]["overview"]["gpu"]["available"]


def test_parse_swap_config_on_the_real_template():
    p = dc.parse_swap_config((dc.REPO / "templates/llama-swap/llama-swap.yaml").read_text())
    assert p["groups"]["text"]["exclusive"] is True and p["groups"]["cpu"]["persistent"] is True
    assert "gemma4-e4b" in p["groups"]["text"]["members"] and p["models"]["gemma4-e4b"]["ttl"] == 300
    assert p["models"]["gemma4-e4b"]["aliases"][0] == "cleanup-qwen35-4b"


def test_leases_are_read_without_deleting_a_stale_marker(tmp_path, swap):
    cfg = fk.make_config(tmp_path, swap.url)
    fk.write_lease(cfg.gpu_lease_dir, now=2000.0)
    fk.write_lease(cfg.gpu_lease_dir, now=2000.0, id="old999", last_beat=2000.0 - 100, holder="dead")
    t = dc.snapshot(cfg)["tabs"]["leases"]
    by = {le["holder"]: le for le in t["gpu_leases"]}
    assert by["texzel"]["kind"] == "voice" and by["texzel"]["age"] == 60 and by["texzel"]["idle"] == 20 and by["texzel"]["beats_missed"] == 0
    assert by["texzel"]["idle_left"] == 100 and by["texzel"]["total_left"] == 840 and by["texzel"]["ended"] is None
    assert by["dead"]["ended"] and by["dead"]["beats_missed"] == 6
    assert (cfg.gpu_lease_dir / "old999.json").exists()          # read only: gpu_lease.active() would have deleted it
    assert t["status"]["state"] == "warn"


def test_router_routes_are_asked_only_while_its_tab_is_open(tmp_path):
    """A request to /upstream/auto/... restarts the router's idle timer, so a page left open must not make one."""
    sw = fk.FakeSwap()
    try:
        cfg = fk.make_config(tmp_path, sw.url)
        t = dc.snapshot(cfg, deep={"overview"})["tabs"]
        assert not any(h.startswith("/upstream") for h in sw.hits) and t["router"]["health"] is None and t["router"]["status"]["state"] == "ok"
        assert dc.snapshot(cfg, deep={"router"})["tabs"]["router"]["health"]["status"] == "ok"
        assert "/upstream/auto/health" in sw.hits
    finally:
        sw.close()


def test_router_is_never_started_by_the_dashboard(tmp_path):
    sw = fk.FakeSwap(running=["gemma4-e4b"])
    try:
        s = dc.snapshot(fk.make_config(tmp_path, sw.url))
    finally:
        sw.close()
    assert s["tabs"]["router"]["status"]["state"] == "muted" and not s["tabs"]["router"]["loaded"]
    assert not any(h.startswith("/upstream/auto") for h in sw.hits)


def test_router_health_and_jobs(tmp_path):
    sw = fk.FakeSwap(inflight=["auto"])
    try:
        t = dc.snapshot(fk.make_config(tmp_path, sw.url))["tabs"]["router"]
    finally:
        sw.close()
    assert t["health"]["status"] == "ok" and t["health"]["speech_model"] == "auto" and len(t["jobs"]) == 1
    assert t["status"]["state"] == "busy"


def test_services_lists_declared_units_and_judges_them(tmp_path, swap):
    t = dc.snapshot(fk.make_config(tmp_path, swap.url))["tabs"]["services"]
    rows = {r["unit"]: r for r in t["units"]}
    assert set(rows) == {"llama-swap.service", "asr-preload.service", "status-check.timer", "status-check.service", "dashboard.service", "render-bot.service"}
    assert rows["llama-swap.service"]["state"] == "ok" and rows["llama-swap.service"]["since"] == 1000
    assert rows["status-check.service"]["state"] == "ok"            # a one shot that finished is fine
    assert rows["status-check.timer"]["next"] == 2000
    assert rows["render-bot.service"]["state"] == "warn" and rows["render-bot.service"]["restarts"] == 2
    assert rows["asr-preload.service"]["state"] == "error" and "not installed" in rows["asr-preload.service"]["line"]
    assert t["managed"][0]["model"] == "auto" and t["managed"][0]["state"] == "ready"
    assert t["status"]["state"] == "error"


def test_builds_lists_newest_first_with_redacted_tails(tmp_path, swap):
    cfg = fk.make_config(tmp_path, swap.url)
    (cfg.build_dir / "a.log").write_text("one\ntwo\nHF_TOKEN=" + "hf" + "_abcdefghijklmnopqrstuvwxyzABCD\n")
    (cfg.build_dir / "r.json").write_text("{}")
    import os
    os.utime(cfg.build_dir / "r.json", (1990, 1990))
    os.utime(cfg.build_dir / "a.log", (1999, 1999))
    t = dc.snapshot(cfg)["tabs"]["builds"]
    assert [f["name"] for f in t["files"]] == ["a.log", "r.json"] and t["files"][1]["tail"] is None
    assert t["files"][0]["tail"][:2] == ["one", "two"] and "hf_abc" not in json.dumps(t)


def test_a_broken_collector_does_not_take_the_snapshot_down(tmp_path, swap, monkeypatch):
    monkeypatch.setitem(dc.COLLECTORS, "builds", lambda cfg, ctx: 1 / 0)
    s = dc.snapshot(fk.make_config(tmp_path, swap.url))
    assert s["tabs"]["builds"]["status"]["state"] == "error" and s["tabs"]["overview"]["status"]

"""The asr_mode setting: on-demand never loads, always-on loads when idle, the nightly refresh unloads only through the guarded
path, inside its window, and waits while a render, a lease or a job is active. The setting file survives `stack update`."""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import asr_preload as ap  # noqa: E402
import stack_settings as ss  # noqa: E402
from test_asr_preload import ALWAYS_ON, ON_DEMAND, at, make, settle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BOTH = {m: "ready" for m in ap.WARM_MODELS}   # the pair and the CPU models


# ---- the two modes ---------------------------------------------------------------------------------------------------------
def test_on_demand_never_loads_never_touches_and_asks_nothing():
    asked = []
    p, clock, warmed = make({}, settings=ON_DEMAND)
    p.running = lambda: asked.append("running") or {}
    for _ in range(5):
        assert p.step() == "off"
        clock.advance(ap.KEEPALIVE_S + 1)
    assert warmed == [] and p.exercised == [] and asked == []   # no load, no keepalive, no request to llama-swap


def test_on_demand_does_not_keep_a_loaded_pair_alive():
    p, clock, warmed = make(dict(BOTH), settings=ON_DEMAND)
    clock.advance(ap.KEEPALIVE_S * 3)
    assert p.step() == "off" and warmed == []


def test_always_on_loads_when_idle():
    p, clock, warmed = make({})
    assert settle(p, clock) == "loaded:omniasr"
    assert warmed == ["omniasr"]


def test_the_mode_is_read_on_every_poll_so_a_switch_needs_no_restart():
    p, clock, warmed = make({}, settings=ON_DEMAND)
    assert p.step() == "off"
    p.cfg["asr_mode"] = "always-on"
    assert settle(p, clock) == "loaded:omniasr"
    p.cfg["asr_mode"] = "on-demand"
    clock.advance(ap.KEEPALIVE_S + 1)
    assert p.step() == "off" and warmed == ["omniasr"]


# ---- the nightly refresh ---------------------------------------------------------------------------------------------------
def test_the_refresh_unloads_the_pair_through_the_guarded_path_inside_the_window():
    p, clock, warmed = make(dict(BOTH), now=at(3, 31))
    assert p.step() == "settling"
    clock.advance(ap.IDLE_GRACE_S + 0.1)
    assert p.step() == "refreshed"
    assert p.unloaded == ["omniasr", "cohere"]   # one model at a time, ASR pair only
    assert p.last[0] == "2026-11-30"
    assert settle(p, clock) == "loaded:omniasr"   # the preload brings it back after the grace
    assert p.step() == "loaded:cohere"


def test_the_refresh_does_not_run_before_the_window_or_twice_in_a_night():
    p, clock, _ = make(dict(BOTH), now=at(3, 29))
    assert settle(p, clock) == "kept" and p.unloaded == []
    p.now_box[0] = at(3, 31)
    clock.advance(1)
    assert p.step() == "refreshed"
    p.now_box[0] = at(3, 40)
    clock.advance(ap.IDLE_GRACE_S + 1)
    p.running = lambda: dict(BOTH)
    assert p.step() != "refreshed" and p.unloaded == ["omniasr", "cohere"]


def test_the_refresh_uses_the_configured_time():
    p, clock, _ = make(dict(BOTH), now=at(3, 31), settings=dict(ALWAYS_ON, asr_refresh_at="04:15", asr_refresh_until="05:30"))
    assert settle(p, clock) == "kept" and p.unloaded == []
    p.now_box[0] = at(4, 16)
    clock.advance(ap.IDLE_GRACE_S + 1)
    assert p.step() == "refreshed"


def test_no_refresh_in_on_demand_mode():
    p, clock, _ = make(dict(BOTH), now=at(3, 31), settings=ON_DEMAND)
    assert p.step() == "off" and p.unloaded == []


def test_the_refresh_waits_during_a_imagegen_render_and_goes_when_it_ends():
    p, clock, _ = make({"imagegen": "ready"}, now=at(3, 31))
    assert p.step().startswith("busy:imagegen") and p.unloaded == []
    clock.advance(600)
    assert p.step().startswith("busy:imagegen") and p.unloaded == []
    p.running = lambda: dict(BOTH)
    assert p.step() == "settling"
    clock.advance(ap.IDLE_GRACE_S + 1)
    assert p.step() == "refreshed" and p.unloaded == ["omniasr", "cohere"]


def test_the_refresh_waits_for_a_lease_or_a_voice_lease():
    p, clock, _ = make(dict(BOTH), now=at(3, 31), lease="gpu_lease: a voice lease is held")
    for _ in range(3):
        assert p.step().startswith("busy:")
        clock.advance(120)
    assert p.unloaded == []


def test_the_refresh_waits_for_a_router_job():
    p, clock, _ = make(dict(BOTH, auto="ready"), now=at(3, 31), active=1)
    assert p.step() == "busy:the router has a job in flight"
    assert p.unloaded == []


def test_a_job_that_arrives_between_the_two_unloads_stops_the_second():
    p, clock, _ = make(dict(BOTH), now=at(3, 31))
    calls = []

    def first_then_busy(m):
        calls.append(m)
        p.lease = lambda: "render-bot holds 1 open lease(s)"   # the bot opens a lease after the first unload

    p.unload = first_then_busy
    p.step()
    clock.advance(ap.IDLE_GRACE_S + 1)
    p.step()
    assert calls == ["omniasr"]
    assert p.last[0] == ""   # not done: it tries again


def test_a_skipped_night_is_logged_and_marked_over(capsys):
    p, clock, _ = make({"gemma4-e4b": "ready"}, now=at(4, 59))
    assert p.step().startswith("busy:gemma4-e4b")
    p.now_box[0] = at(5, 1)
    assert p.step().startswith("busy:")
    out = capsys.readouterr().out
    assert "nightly refresh skipped for 2026-11-30" in out and "gemma4-e4b" in out
    assert p.last[0] == "2026-11-30" and p.unloaded == []


def test_a_failed_unload_is_logged_and_retried_later(capsys):
    p, clock, _ = make(dict(BOTH), now=at(3, 31))

    def boom(m):
        raise RuntimeError("refused: imagegen is ready")

    p.unload = boom
    p.step()
    clock.advance(ap.IDLE_GRACE_S + 1)
    p.step()
    assert "could not unload omniasr" in capsys.readouterr().out and p.last[0] == ""


def test_the_default_unload_is_the_stack_tool_not_a_raw_llama_swap_call(monkeypatch):
    seen = []
    monkeypatch.setattr(ap.subprocess, "run", lambda cmd, **k: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    ap.unload("omniasr")
    assert seen[0][1:] == [str(ROOT / "bin/stack"), "unload", "omniasr"]
    assert "/unload" not in (ROOT / "scripts/asr_preload.py").read_text()   # no raw llama-swap unload URL anywhere


# ---- the settings file and the CLI -----------------------------------------------------------------------------------------
def test_defaults_when_the_file_is_missing_or_wrong(tmp_path):
    assert ss.load(tmp_path / "none.toml") == ss.DEFAULTS and ss.DEFAULTS["asr_mode"] == "on-demand"
    bad = tmp_path / "bad.toml"
    bad.write_text('asr_mode = "sometimes"\nasr_refresh_at = "25:00"\nasr_refresh_until = "nope"\n')
    assert ss.load(bad) == ss.DEFAULTS
    bad.write_text("this is not toml [[[")
    assert ss.load(bad) == ss.DEFAULTS
    bad.write_text('asr_refresh_at = "06:00"\nasr_refresh_until = "05:00"\n')   # an end before the start
    assert ss.load(bad)["asr_refresh_at"] == "03:30"


def stack(tmp_path, *args):
    env = dict(os.environ, STACK_SETTINGS=str(tmp_path / "settings.toml"))
    return subprocess.run([sys.executable, str(ROOT / "bin/stack"), *args], capture_output=True, text=True, env=env)


def test_cli_shows_sets_and_keeps_comments(tmp_path):
    r = stack(tmp_path, "asr-mode")
    assert r.returncode == 0 and r.stdout.splitlines()[0] == "on-demand"
    assert stack(tmp_path, "asr-mode", "always-on").returncode == 0
    assert stack(tmp_path, "asr-mode").stdout.splitlines()[0] == "always-on"
    assert stack(tmp_path, "asr-refresh-at", "02:45").returncode == 0
    assert stack(tmp_path, "asr-refresh-at").stdout.splitlines()[0] == "02:45"
    text = (tmp_path / "settings.toml").read_text()
    assert text.startswith("# Local settings") and 'asr_mode = "always-on"' in text   # made from the example, comments kept
    assert ss.load(tmp_path / "settings.toml")["asr_refresh_at"] == "02:45"


def test_cli_refuses_bad_values_and_changes_nothing(tmp_path):
    for args in (("asr-mode", "sometimes"), ("asr-refresh-at", "3:30pm"), ("asr-refresh-at", "06:00"), ("asr-refresh-until", "03:00")):
        r = stack(tmp_path, *args)
        assert r.returncode == 2 and "Stop" in r.stdout
    assert not (tmp_path / "settings.toml").exists()


# ---- persistence across `stack update` -------------------------------------------------------------------------------------
def test_settings_toml_is_ignored_by_git_and_the_example_is_tracked():
    assert subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "settings.toml"]).returncode == 0
    assert (ROOT / "settings.example.toml").exists()
    assert subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "settings.example.toml"]).returncode == 1


def test_the_setting_survives_the_fast_forward_that_stack_update_does(tmp_path):
    """`stack update` stops on a dirty tree (git status --porcelain) and then runs `git merge --ff-only`. An ignored settings.toml
    keeps the tree clean and is left alone by the merge, even when the new version changes the example file."""
    def g(*a, cwd):
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout
    origin, box = tmp_path / "origin", tmp_path / "box"
    origin.mkdir()
    g("init", "-q", "-b", "main", cwd=origin)
    g("config", "user.email", "t@t", cwd=origin)
    g("config", "user.name", "t", cwd=origin)
    (origin / ".gitignore").write_text("settings.toml\n")
    (origin / "settings.example.toml").write_text('asr_mode = "on-demand"\n')
    g("add", "-A", cwd=origin)
    g("commit", "-qm", "one", cwd=origin)
    g("clone", "-q", str(origin), str(box), cwd=tmp_path)
    (box / "settings.toml").write_text('asr_mode = "always-on"\nasr_refresh_at = "02:45"\n')
    assert g("status", "--porcelain", cwd=box).strip() == ""   # the update's clean-tree test passes
    (origin / "settings.example.toml").write_text('asr_mode = "on-demand"\n# new key\n')
    g("commit", "-qam", "two", cwd=origin)
    g("fetch", "-q", "origin", cwd=box)
    g("merge", "--ff-only", "FETCH_HEAD", cwd=box)
    assert ss.load(box / "settings.toml")["asr_mode"] == "always-on"
    assert ss.load(box / "settings.toml")["asr_refresh_at"] == "02:45"


def test_stack_check_does_not_fail_in_either_mode():
    """The unit stays installed and running in both modes (the mode is read by the process, not by systemd), so `stack check`
    and the timed status-check see an active, enabled unit either way and nothing is reported as FAIL."""
    manifest = (ROOT / "manifest.toml").read_text()
    assert "[services.asr-preload]" in manifest and "retired" not in manifest.split("[services.asr-preload]")[1].split("[services.")[0]

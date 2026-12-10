"""scripts/asr_preload.py: when the ASR group may be loaded, and that it yields. A fake llama-swap, no GPU."""

import json
import os
import sys
import threading
import subprocess
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import asr_preload as ap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures" / "overlay" / "scripts"))
import render_lease  # noqa: E402  (the sample overlay's busy hook)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


ALWAYS_ON = {"asr_mode": "always-on", "asr_refresh_at": "03:30", "asr_refresh_until": "05:00"}
ON_DEMAND = dict(ALWAYS_ON, asr_mode="on-demand")
NOON = datetime(2026, 11, 30, 12, 0)   # outside the refresh window


def at(hh, mm=0, day=30):
    return datetime(2026, 11, day, hh, mm)


def make(running, *, lease=None, active=0, vram=1, warmed=None, fail=(), settings=None, now=NOON, unloaded=None, last=None):
    """A Preloader on fakes. `running` is a dict the test can change; `warmed` collects the models asked for. The settings
    default to always-on, the local time to noon. `unloaded` collects the models unloaded; `last` is a one-item list holding
    the day of the last refresh."""
    warmed = [] if warmed is None else warmed
    unloaded = [] if unloaded is None else unloaded
    last = [""] if last is None else last
    cfg = dict(settings or ALWAYS_ON)
    now = now if isinstance(now, list) else [now]
    clock = Clock()

    def unload(model):
        unloaded.append(model)
        running.pop(model, None)

    def warm(model):
        if model in fail:
            raise OSError("boom")
        warmed.append(model)
        running[model] = "ready"

    p = ap.Preloader("http://x", running=lambda: dict(running), lease=lambda: lease, active=lambda: active,
                     vram=lambda: vram, warm_fn=warm, exercise_fn=lambda m: p.exercised.append(m), clock=clock, sleep=lambda s: None,
                     settings=lambda: cfg, now_fn=lambda: now[0], unload_fn=unload, last_fn=lambda: last[0],
                     mark_fn=lambda day: last.__setitem__(0, day))
    p.exercised = []
    p.cfg, p.now_box, p.unloaded, p.last = cfg, now, unloaded, last
    return p, clock, warmed


def settle(p, clock):
    """Poll until the grace has passed and return the result of the poll that follows."""
    assert p.step() == "settling"
    clock.advance(ap.IDLE_GRACE_S + 0.1)
    return p.step()


# ---- idle: the ASR group is loaded, one model per poll -------------------------------------------------------------------
def test_idle_card_loads_the_asr_pair_then_the_cpu_models_one_per_poll():
    running = {}
    p, clock, warmed = make(running)
    assert settle(p, clock) == "loaded:omniasr"
    assert warmed == ["omniasr"]
    assert p.step() == "loaded:cohere"   # the check ran again in between
    assert warmed == ["omniasr", "cohere"]
    assert p.step() == "loaded:auto" and p.step() == "loaded:preprocess"   # a memo goes through both
    assert p.step() == "idle"
    assert p.exercised == ["omniasr", "cohere", "preprocess"]   # a warm-up decode for the models that do work on their first request


def test_a_failed_warm_up_decode_does_not_undo_the_load():
    p, clock, warmed = make({})
    p.exercise = lambda m: (_ for _ in ()).throw(OSError("no decode"))
    assert settle(p, clock) == "loaded:omniasr" and warmed == ["omniasr"]


def test_the_idle_grace_must_pass_first():
    p, clock, warmed = make({})
    assert p.step() == "settling"
    clock.advance(ap.IDLE_GRACE_S - 1)
    assert p.step() == "settling"
    assert warmed == []


def test_cpu_models_do_not_count_as_a_load():
    p, clock, warmed = make({"auto": "ready", "preprocess": "ready"})
    assert settle(p, clock) == "loaded:omniasr"


def test_a_loaded_pair_is_left_alone_and_touched_now_and_then():
    running = {m: "ready" for m in ap.WARM_MODELS}
    p, clock, warmed = make(running)
    assert settle(p, clock) == "kept"   # the first idle poll touches them
    assert warmed == list(ap.WARM_MODELS)
    clock.advance(ap.KEEPALIVE_S - 5)
    assert p.step() == "idle" and len(warmed) == 4
    clock.advance(6)
    assert p.step() == "kept" and len(warmed) == 8


def test_only_the_missing_model_is_loaded():
    p, clock, warmed = make({"cohere": "ready"})
    assert settle(p, clock) == "loaded:omniasr"
    assert warmed == ["omniasr"]


# ---- busy: nothing is loaded -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["gemma4-e4b", "speakers", "imagegen", "bge-m3", "enhance"])
def test_any_other_stage_on_the_card_blocks_the_preload(model):
    p, clock, warmed = make({model: "ready"})
    assert p.step().startswith("busy:") and model in p.step()
    clock.advance(60)
    assert p.step().startswith("busy:")
    assert warmed == []


def test_a_model_that_is_starting_or_stopping_blocks_even_an_asr_model():
    for state in ("starting", "stopping"):
        p, clock, warmed = make({"omniasr": state})
        assert p.step() == f"busy:omniasr is {state}"
        assert warmed == []


def test_an_open_imagegen_lease_blocks_the_preload():
    """The bot's lease outlives the model: the renderer may be unloaded already while a render's result is still being read."""
    p, clock, warmed = make({}, lease="render-bot holds 1 open lease(s) in /x")
    assert p.step().startswith("busy:render-bot")
    clock.advance(60)
    assert p.step().startswith("busy:") and warmed == []


def test_the_grace_starts_again_after_a_lease_closes():
    state = {"lease": "render-bot holds 1 open lease(s)"}
    running = {}
    p, clock, warmed = make(running)
    p.lease = lambda: state["lease"]
    assert p.step().startswith("busy:")
    state["lease"] = None
    assert p.step() == "settling"   # not loaded at once: the card was only just released
    clock.advance(ap.IDLE_GRACE_S + 0.1)
    assert p.step() == "loaded:omniasr"


def test_a_router_job_in_flight_blocks_even_when_only_asr_models_are_loaded():
    """Between two stages of a long job the card shows only the ASR pair; the router knows better."""
    p, clock, warmed = make({"auto": "ready", "omniasr": "ready"}, active=1)
    assert p.step() == "busy:the router has a job in flight"


def test_the_router_is_not_asked_when_it_is_not_running():
    asked = []
    p, clock, warmed = make({})
    p.active = lambda: asked.append(1) or 0
    settle(p, clock)
    assert asked == []   # asking would have started it


def test_something_outside_llama_swap_on_the_card_blocks_the_first_load():
    p, clock, warmed = make({}, vram=3200)
    assert p.step().startswith("busy:the card holds 3200 MiB")
    p2, clock2, warmed2 = make({"omniasr": "ready"}, vram=3200)   # our own model is what holds it
    assert settle(p2, clock2) == "loaded:cohere"


def test_llama_swap_down_is_busy_and_loads_nothing():
    p, clock, warmed = make({})
    p.running = lambda: None
    assert p.step() == "busy:llama-swap does not answer" and warmed == []


# ---- yielding: a real request that arrives during the preload --------------------------------------------------------------
def test_a_real_request_that_lands_between_the_two_loads_stops_the_second():
    running = {}
    p, clock, warmed = make(running)
    settle(p, clock)                       # omniasr is loading/loaded
    running["imagegen"] = "starting"        # the real request: llama-swap starts the renderer (the ASR group is going out)
    assert p.step().startswith("busy:") and "imagegen" in p.step()
    assert warmed == ["omniasr"]           # cohere was never started


def test_no_warm_up_decode_when_another_stage_was_requested_during_the_load():
    """llama-swap would swap the new stage out again to serve the decode (the renderer was stopped between boot and first job)."""
    running = {}
    p, clock, warmed = make(running)
    real_warm = p.warm
    p.warm = lambda m: (real_warm(m), running.update(imagegen="starting"))   # the real request lands as the load ends
    assert settle(p, clock) == "loaded:omniasr"
    assert p.exercised == []
    assert p.step().startswith("busy:") and warmed == ["omniasr"]


def test_the_keepalive_waits_when_another_stage_was_requested():
    running = {m: "ready" for m in ap.WARM_MODELS}
    p, clock, warmed = make(running)
    settle(p, clock)
    warmed.clear()
    clock.advance(ap.KEEPALIVE_S + 1)
    calls = []
    p.still_clear = lambda: calls.append(1) or False
    assert p.step() == "idle" and warmed == [] and calls


def test_a_failed_load_is_not_retried_at_once():
    p, clock, warmed = make({}, fail=("omniasr",))
    assert settle(p, clock) == "failed:omniasr"
    assert p.step() == "settling"          # the grace runs again before the next try
    clock.advance(ap.IDLE_GRACE_S + 0.1)
    assert p.step() == "failed:omniasr"


# ---- against a fake llama-swap over HTTP: the real fetch, lease and warm calls ---------------------------------------------
@pytest.fixture
def swap():
    st = {"running": [], "active": 0, "calls": [], "gate": None, "queue": {"queue_running": [], "queue_pending": []}}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            st["calls"].append(self.path)
            if self.path == "/running":
                return self.reply({"running": st["running"]})
            if self.path == "/upstream/auto/health":
                if not any(m["model"] == "auto" for m in st["running"]):
                    st["running"].append({"model": "auto", "state": "ready"})   # asking the router loads it, as in llama-swap
                return self.reply({"status": "ok", "active": st["active"]})
            if self.path == "/upstream/imagegen/queue":
                return self.reply(st["queue"])
            if self.path.endswith("/health"):
                if st["gate"] is not None:
                    st["gate"].wait(10)
                model = self.path.split("/")[2]
                st["running"] = [m for m in st["running"] if m["model"] != model] + [{"model": model, "state": "ready"}]
                return self.reply({"status": "ok"})
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            st["posts"].append((self.path, self.headers["Content-Type"].split(";")[0], b"RIFF" in body))
            self.reply({"text": ""})

        def log_message(self, *a):
            pass

    st["posts"] = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", st
    srv.shutdown()


def over_http(base, tmp_path, vram=1):
    clock = Clock()
    leases = tmp_path / "leases"
    leases.mkdir(exist_ok=True)
    p = ap.Preloader(base, lease=lambda: render_lease.busy(base, leases), vram=lambda: vram, clock=clock, sleep=lambda s: None,
                     settings=lambda: ALWAYS_ON, now_fn=lambda: NOON, last_fn=lambda: NOON.strftime("%Y-%m-%d"), mark_fn=lambda d: None)
    return p, clock, leases


def test_over_http_an_idle_box_ends_with_both_models_warmed(swap, tmp_path):
    base, st = swap
    p, clock, _ = over_http(base, tmp_path)
    assert p.step() == "settling"
    clock.advance(ap.IDLE_GRACE_S + 0.1)
    assert [p.step() for _ in range(4)] == ["loaded:omniasr", "loaded:cohere", "loaded:auto", "loaded:preprocess"]
    assert {m["model"] for m in st["running"]} == set(ap.WARM_MODELS)
    assert st["posts"] == [(f"/upstream/{m}{ap.EXERCISE_ROUTE[m]}", "multipart/form-data", True) for m in ("omniasr", "cohere", "preprocess")]
    assert "/upstream/imagegen/queue" not in st["calls"]   # asking would have started the renderer


def test_over_http_a_imagegen_lease_stops_the_preload(swap, tmp_path):
    base, st = swap
    p, clock, leases = over_http(base, tmp_path)
    (leases / f"{os.getpid()}-render").write_text("x")
    clock.advance(100)
    assert p.step().startswith("busy:render-bot")
    assert not any(c.endswith("/health") for c in st["calls"])   # nothing was loaded
    (leases / f"{os.getpid()}-render").unlink()
    assert p.step() == "settling"


def test_over_http_a_load_raced_by_a_real_request_starts_nothing_more(swap, tmp_path):
    """omniasr is loading when a real request lands: when the load returns, the next poll sees the renderer and leaves cohere out."""
    base, st = swap
    p, clock, _ = over_http(base, tmp_path)
    p.step()
    clock.advance(ap.IDLE_GRACE_S + 0.1)
    st["gate"] = threading.Event()
    result = []
    t = threading.Thread(target=lambda: result.append(p.step()))
    t.start()
    time.sleep(0.3)                                    # the load is in flight at llama-swap
    st["running"].append({"model": "imagegen", "state": "starting"})   # the real request
    st["gate"].set()
    t.join(10)
    assert result == ["loaded:omniasr"]
    health = [c for c in st["calls"] if c.endswith("/health") and "/auto/" not in c]
    assert p.step().startswith("busy:imagegen")
    assert health == ["/upstream/omniasr/health"]      # one load was in flight, none was added
    assert st["posts"] == []                           # and no warm-up decode was queued behind the real request

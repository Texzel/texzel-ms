"""The recorder and the history answer: what is copied from llama-swap, what is kept, what the Overview is told."""

import json
import sys
import threading
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import dash_fakes as fk  # noqa: E402
import dash_history as dh  # noqa: E402
import dashboard  # noqa: E402

T = 1_796_000_000.0


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


@pytest.fixture
def box(tmp_path):
    sw = fk.FakeSwap(running=("gemma4-e4b",))
    cfg = fk.make_config(tmp_path, sw.url, now=lambda: T)
    rec = dh.Recorder(cfg, tmp_path / "state" / "history.sqlite", interval=10)
    yield sw, cfg, rec
    sw.close()


def test_the_card_is_found_by_its_name_not_its_pci_address():
    for nvidia, amd in (("pci:0000:08:00.0", "pci:0000:0b:00.0"), ("pci:0000:0b:00.0", "pci:0000:08:00.0")):
        rows = dh.extract_metrics(fk.perf_payload(int(T * 1000), nvidia=nvidia, amd=amd))
        by_key = {}
        for key, ts, v in rows:
            by_key.setdefault(key, []).append(v)
        assert by_key["gpu.util"] == [40.0] * 10          # the iGPU's 1 % is not mixed in
        assert by_key["gpu.mem.used"][0] == 4096 * 1048576
        assert by_key["cpu"] == [20.0] * 10               # the mean of two cores
        assert by_key["net.rx"][-1] == 9000.0             # the physical interface only, never docker0


def test_extract_survives_garbage():
    assert dh.extract_metrics(None) == [] and dh.extract_metrics({}) == [] and dh.extract_metrics({"series": [{"t": [1], "v": []}]}) == []


def test_history_is_bucketed_and_ingesting_twice_changes_nothing(box):
    sw, cfg, rec = box
    sw.performance = fk.perf_payload(int(T * 1000), n=60)
    assert rec.ingest_performance() > 0
    assert rec.ingest_performance(sw.performance) > 0      # the same rows again: INSERT OR IGNORE keeps one copy
    h = rec.history(900, now=T)
    assert h["available"] and h["gpu_total_mib"] == 12288
    vram = [v for v in h["gpu"]["vram"]["v"] if v is not None]
    assert vram and all(v == 4096 for v in vram)           # bytes became MiB
    assert len(h["gpu"]["util"]["v"]) == dh.POINTS
    rx = [v for v in h["host"]["net_rx"]["v"] if v is not None]
    assert rx and all(abs(v - 200.0) < 1e-6 for v in rx)    # 1000 bytes per 5 s
    count = rec._db.execute("SELECT COUNT(*) FROM metrics WHERE key = 'gpu.util'").fetchone()[0]
    assert count == 60


def test_a_counter_that_resets_gives_no_rate():
    assert dh.rates([(0, 100.0), (1000, 300.0), (2000, 5.0), (3000, 105.0)]) == [(1000, 200.0), (3000, 100.0)]


def test_requests_are_copied_once_ordered_and_totalled(box):
    sw, cfg, rec = box
    sw.activity = [fk.activity_record(1, iso(T - 300), tps=50.0), fk.activity_record(2, iso(T - 100), tps=70.0, out=500),
                   fk.activity_record(3, iso(T - 50), status=500, out=0, tps=0.0, pps=0.0)]
    assert rec.ingest_activity(force=True) == 3
    assert rec.ingest_activity(force=True) == 0
    h = rec.history(3600, now=T)
    assert [r["id"] for r in h["requests"]] == [3, 2, 1]                  # newest first
    assert h["requests"][1]["new"] == 800 and h["requests"][1]["cached"] == 200 and h["requests"][1]["decode"] == 70.0
    tot = h["totals"]
    assert tot["requests"] == 3 and tot["errors"] == 1 and tot["decode_best"] == 70.0 and tot["decode_p50"] == 60.0 and tot["output"] == 300 + 500
    assert any(e["kind"] == "fail" and "500" in e["text"] for e in h["events"])
    lane = next(x for x in h["lanes"] if x["model"] == "gemma4-e4b")
    assert len(lane["ticks"]) == 3 and lane["kind"] == "text"


REAL_RECORD = {"id": 1, "timestamp": "2026-11-30T14:17:13+05:30", "model": "gemma4-e4b", "task": "chat", "req_path": "/v1/chat/completions",
               "resp_content_type": "application/json", "resp_status_code": 200,
               "tokens": {"cache_tokens": 0, "draft_tokens": -1, "input_tokens": 15, "output_tokens": 11, "reasoning_tokens": -1, "prompt_per_second": 206.9, "tokens_per_second": 73.35},
               "duration_ms": 12486, "has_capture": False}   # as v278 sent it on the box, wrapped in {"data": [...], "page": 1, "limit": 25, "total": 1}


def test_a_real_v278_record_is_stored_as_sent(box):
    sw, cfg, rec = box
    assert rec.ingest_activity({"data": [REAL_RECORD], "page": 1, "limit": 25, "total": 1}) == 1
    r = rec.last_requests(1)[0]
    assert r["ts"] == datetime(2026, 11, 30, 14, 17, 13, tzinfo=timezone.utc).timestamp() - 5.5 * 3600
    assert (r["model"], r["path"], r["status"], r["new"], r["cached"], r["output"], r["prefill"], r["decode"], r["ms"]) == \
        ("gemma4-e4b", "/v1/chat/completions", 200, 15, 0, 11, 206.9, 73.35, 12486)


def test_not_reported_tokens_never_become_negative_numbers(box):
    sw, cfg, rec = box
    odd = json.loads(json.dumps(REAL_RECORD))
    odd.update(id=2)
    odd["tokens"].update(cache_tokens=-1, input_tokens=-1, output_tokens=-1, prompt_per_second=-1, tokens_per_second=-1)
    rec.ingest_activity({"data": [odd]})
    r = rec.last_requests(1)[0]
    assert min(r["new"], r["cached"], r["output"], r["prefill"], r["decode"]) == 0


def test_activity_in_the_wrong_shape_is_skipped(box):
    sw, cfg, rec = box
    assert rec.ingest_activity({"data": [None, {"id": 1}, {"timestamp": iso(T)}, "x"]}) == 0
    assert rec.ingest_activity({"data": [], "total": 0}) == 0


def test_the_state_rows_give_lanes_holders_and_a_journal(box, tmp_path):
    sw, cfg, rec = box
    rec.sample_state(T - 40)                     # gemma loaded, nothing else
    sw.running = ["gemma4-e4b"]
    rec.sample_state(T - 30)
    sw.running = ["omniasr"]                     # one model out, another in: a swap
    rec.sample_state(T - 20)
    fk.write_lease(cfg.gpu_lease_dir, now=T - 10, kind="voice", holder="texzel")
    rec.sample_state(T - 10)
    (cfg.gpu_lease_dir / "abc123.json").unlink()
    rec.sample_state(T)
    h = rec.history(900, now=T)
    names = {x["model"] for x in h["lanes"]}
    assert {"gemma4-e4b", "omniasr"} <= names
    gemma = next(x for x in h["lanes"] if x["model"] == "gemma4-e4b")
    assert len(gemma["runs"]) == 1 and gemma["runs"][0]["t0"] == T - 40 and gemma["kind"] == "text"   # one run, not a block per sample
    kinds = [r["kind"] for r in h["holders"]]
    assert kinds[0] == "text" and "speech" in kinds
    texts = [e["text"] for e in h["events"]]
    assert any(t.startswith("swap:") and "gemma4-e4b out" in t and "omniasr in" in t for t in texts)
    assert any("voice lease opened by texzel" in t for t in texts) and any("voice lease closed" in t for t in texts)


def test_a_gap_while_llama_swap_is_down_breaks_a_run(box):
    sw, cfg, rec = box
    rec.sample_state(T - 100)
    rec.sample_state(T - 90)
    rec.sample_state(T - 10)
    h = rec.history(900, now=T)
    assert len(next(x for x in h["lanes"] if x["model"] == "gemma4-e4b")["runs"]) == 2


def test_nothing_older_than_a_day_is_kept(box):
    sw, cfg, rec = box
    rec.add_event(T - 90000, "load", "old")
    rec.add_event(T - 10, "load", "new")
    rec._db.execute("INSERT INTO metrics VALUES ('gpu.util', ?, 1)", (int((T - 90000) * 1000),))
    rec.prune(T)
    assert [r[0] for r in rec._db.execute("SELECT text FROM events")] == ["new"]
    assert rec._db.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0


def test_a_tick_asks_only_read_routes(box):
    sw, cfg, rec = box
    sw.performance, sw.activity = fk.perf_payload(int(T * 1000)), [fk.activity_record(1, iso(T - 5))]
    rec.tick()
    assert not [h for h in sw.hits if h.startswith("/upstream") or "unload" in h]
    assert {h.split("?")[0] for h in sw.hits} >= {"/api/performance", "/api/metrics/activity", "/running"}


def test_a_dead_llama_swap_is_not_an_exception(tmp_path):
    cfg = fk.make_config(tmp_path, "http://127.0.0.1:9", now=lambda: T)
    rec = dh.Recorder(cfg, tmp_path / "h.sqlite")
    rec.tick()
    assert rec.history(900, now=T)["lanes"] == []


def test_the_recorder_creates_its_folder_and_survives_a_restart(box, tmp_path):
    sw, cfg, rec = box
    rec.add_event(T, "load", "x")
    again = dh.Recorder(cfg, rec.path)
    assert again.history(900, now=T)["events"][0]["text"] == "x"


# ------------------------------------------------------------------------------ pulse
def state(inflight=(), running=(("gemma4-e4b", "ready", "text"),), **tabs):
    sw = {"reachable": True, "groups": [], "running": [{"model": m, "state": s, "group": g} for m, s, g in running],
          "inflight": [{"model": m, "started": T - e} for m, e in inflight]}
    return {"ts": T, "tabs": {"llama-swap": sw, **tabs}}


def test_pulse_idle_and_the_last_speeds(box):
    sw, cfg, rec = box
    sw.activity = [fk.activity_record(1, iso(T - 30), tps=61.5, pps=1700.0)]
    rec.ingest_activity(force=True)
    p = dh.pulse(state(), rec)
    assert p["word"] == "Idle" and p["decode"]["v"] == 61.5 and p["prefill"]["v"] == 1700.0 and p["stage_resident"] == ["text"]
    assert dh.pulse(state(), None)["decode"] is None          # no recorder: still an answer


def test_pulse_reading_becomes_generating_after_the_usual_prefill_time(box):
    sw, cfg, rec = box
    sw.activity = [fk.activity_record(1, iso(T - 60), new=800, pps=1600.0, ms=6000)]   # prefill takes about 0.5 s
    rec.ingest_activity(force=True)
    early, late = dh.pulse(state(inflight=[("gemma4-e4b", 0.2)]), rec), dh.pulse(state(inflight=[("gemma4-e4b", 3.0)]), rec)
    assert early["word"] == "Reading" and late["word"] == "Generating"
    assert late["stage_active"] == ["text"] and late["progress_estimated"] and 45 < late["progress"] < 55   # 3 s of a usual 6 s


def test_pulse_other_kinds_loading_queue_and_errors(box):
    sw, cfg, rec = box
    speech = dh.pulse(state(inflight=[("omniasr", 5)], running=(("omniasr", "ready", "asr"),)), rec)
    assert speech["word"] == "Working" and speech["stage_active"] == ["speech"]
    routed = dh.pulse(state(inflight=[("auto", 3)], running=(("auto", "ready", "cpu"), ("gemma4-e4b", "ready", "text"))), rec)
    assert routed["word"] == "Working" and routed["stage_active"] == ["text"]       # the router's job is at the stage that is resident
    assert dh.pulse(state(inflight=[("auto", 3)], running=(("auto", "ready", "cpu"),)), rec)["stage_active"] == ["speech"]
    loading = dh.pulse(state(inflight=[("gemma4-e4b", 1)], running=(("gemma4-e4b", "starting", "text"),)), rec)
    assert loading["word"] == "Loading" and loading["queued"] == 1      # the request waits for the model to come up
    only_loading = dh.pulse(state(running=(("gemma4-e4b", "starting", "text"),)), rec)
    assert only_loading["word"] == "Loading" and only_loading["loading"] == ["gemma4-e4b"]
    assert dh.pulse(state(inflight=[("gemma4-e4b", 1), ("gemma4-e4b", 0.5)]), rec)["queued"] == 1
    down = state()
    down["tabs"]["llama-swap"]["reachable"] = False
    assert dh.pulse(down, rec)["word"] == "Error"
    sw.activity = [fk.activity_record(9, iso(T - 20), status=502)]
    rec.ingest_activity(force=True)
    err = dh.pulse(state(), rec)
    assert err["word"] == "Error" and "502" in err["error"]


def test_pulse_marks_a_whole_card_lease_and_a_render(box, sample_plugin):
    sw, cfg, rec = box
    p = dh.pulse(state(running=(), leases={"gpu_leases": [{"kind": "batch", "ended": None}]}, renderer={"render": {"rendering": True}}), rec)
    assert p["word"] == "Working" and p["stage_active"] == ["render", "lease"]
    assert dh.pulse({"tabs": {}}, rec)["word"] == "Idle"


def test_the_holder_follows_the_same_order_as_the_page(sample_plugin):
    batch, voice = {"kind": "batch", "ended": None}, {"kind": "voice", "ended": None}
    groups = {"gemma4-e4b": "text", "auto": "cpu", "imagegen": "render"}
    assert dh.holder_kind([voice, batch], {"imagegen": "ready"}, groups, True) == "lease"
    assert dh.holder_kind([voice], {}, groups, True) == "render"
    assert dh.holder_kind([voice], {"gemma4-e4b": "ready"}, groups, False) == "speech"
    assert dh.holder_kind([], {"auto": "ready"}, groups, False) is None        # the cpu group never holds the card
    assert dh.holder_kind([dict(voice, ended="stale")], {"gemma4-e4b": "ready"}, groups, False) == "text"


# ------------------------------------------------------------------------- over HTTP
def call(url):
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def served(box):
    sw, cfg, rec = box
    sw.performance, sw.activity = fk.perf_payload(int(T * 1000), n=30), [fk.activity_record(1, iso(T - 20))]
    servers = []

    def start(history):
        s = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(cfg, dashboard.Snapshots(cfg, history), quiet=True, history=history))
        s.daemon_threads = True
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}"
    yield start, rec
    for s in servers:
        s.shutdown()
        s.server_close()


def test_the_history_route(served):
    start, rec = served
    base = start(rec)
    code, h = call(base + "/api/history?range=1h")
    assert code == 200 and h["available"] and h["range"] == 3600 and h["totals"]["requests"] == 1 and len(h["gpu"]["vram"]["v"]) == dh.POINTS
    assert call(base + "/api/history")[1]["range"] == 3600                 # 1h is the default
    code, err = call(base + "/api/history?range=3d")
    assert code == 400 and "range must be one of" in err["error"]
    assert dh.RANGES == {"15m": 900, "1h": 3600, "6h": 21600, "24h": 86400}


def test_the_history_route_says_so_when_the_recorder_is_off(served):
    start, _ = served
    code, h = call(start(None) + "/api/history?range=1h")
    assert code == 200 and h["available"] is False and "recorder is off" in h["reason"]


def test_the_state_carries_the_pulse(served):
    start, rec = served
    code, s = call(start(rec) + "/api/state")
    assert code == 200 and s["pulse"]["word"] == "Idle" and s["pulse"]["stage_resident"] == ["text"]
    code, s = call(start(None) + "/api/state")
    assert s["pulse"]["decode"] is None

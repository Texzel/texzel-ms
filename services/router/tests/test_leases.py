"""WP-V6: the router's lease routes (leases.py) through the real router handler: grant, warm up, beats, refusal, release, and the
503 that keeps memos and chunks off the card while a conversation holds it. llama-swap is a stand-in. The router is the texzel_sr
package, with this folder's box_plugin loaded (the hooks of texzel_sr.plugins).

Run: services/router/.venv/bin/python -m pytest services/router/tests"""

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
pytest.importorskip("texzel_sr", reason="run these with services/router/.venv/bin/python (texzel-sr is installed there)")
import leases  # noqa: E402
from texzel_sr import longform, plugins  # noqa: E402
from fakes import front, stack, tones  # noqa: E402,F401  (fixtures)

gpu_lease = leases.gpu_lease


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch):
    plugins.clear()
    plugins.load("box_plugin")   # the box's hooks: the lease routes, the idle reason and the job guard
    monkeypatch.setattr(gpu_lease, "LEASE_DIR", tmp_path / "gpu-lease")
    monkeypatch.setattr(gpu_lease, "busy_check", lambda base: None)
    monkeypatch.setattr(leases, "_state", {})
    monkeypatch.setattr(leases, "_ended", {})
    monkeypatch.setattr(leases, "RETRY_WAIT_S", 0)
    monkeypatch.setattr(gpu_lease, "card_state", lambda *a, **k: {"total_mb": None, "foreign_mb": None, "ours_mb": None})   # no card: the fit check says yes
    warmed = []
    lock = threading.Lock()

    def warm(base, model):
        with lock:
            warmed.append((model, time.monotonic()))
        time.sleep(0.2)   # a load that takes a moment: parallel loads overlap, serial ones would not
    monkeypatch.setattr(leases, "warm_one", warm)
    yield warmed
    plugins.clear()


def send(front, method, path, body=None):
    req = urllib.request.Request(front + path, data=json.dumps(body).encode() if body is not None else None, method=method)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait_ready(front, lease_id, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        status, j = send(front, "GET", f"/v1/lease/{lease_id}")
        if j.get("warm", {}).get("state") != "warming":
            return j
        time.sleep(0.05)
    raise AssertionError("the warm up did not finish")


# ---- grant and warm up ----------------------------------------------------------------------------------------------------------
def test_a_lease_is_granted_at_once_and_the_models_load_in_parallel_in_the_background(front, registry):
    t0 = time.monotonic()
    status, j = send(front, "POST", "/v1/lease", {"holder": "texzel", "language": "ta"})
    assert status == 200 and j["granted"] is True and j["models"] == ["gemma4-e4b-voice", "omniasr-voice", "bge-m3-voice", "tts-gpu"]
    assert time.monotonic() - t0 < 0.15 and j["warm"]["state"] == "warming"   # the reply does not wait for the loads
    done = wait_ready(front, j["id"])
    assert done["warm"]["state"] == "ready" and sorted(done["warm"]["loaded"]) == sorted(j["models"])
    times = [t for _, t in registry]
    assert len(registry) == 4 and max(times) - min(times) < 0.15   # all four started together, not one after the other
    assert done["warm"]["ready_s"] < 0.6   # four 0.2 s loads in parallel, not 0.8 s


def test_a_failed_load_is_reported_and_the_lease_stays(front, monkeypatch):
    def warm(base, model):
        if model == "tts-gpu":
            raise OSError("boom")
    monkeypatch.setattr(leases, "warm_one", warm)
    _, j = send(front, "POST", "/v1/lease", {"holder": "texzel"})
    done = wait_ready(front, j["id"])
    assert done["warm"]["state"] == "failed" and "tts-gpu" in done["warm"]["failed"] and "tts-gpu" not in done["warm"]["loaded"]


def test_beats_and_turns_keep_it_and_the_loaded_models_are_touched(front, monkeypatch):
    seen = []
    monkeypatch.setattr(leases, "touch", lambda lease, base: seen.append(lease["id"]))
    _, j = send(front, "POST", "/v1/lease", {"holder": "texzel"})
    status, b = send(front, "POST", f"/v1/lease/{j['id']}/beat", {"turn": True})
    assert status == 200 and b["last_turn"] >= j["last_turn"] and seen == [j["id"]]
    assert send(front, "POST", "/v1/lease/deadbeef/beat", {})[0] == 404


def test_the_second_conversation_and_a_render_are_refused_with_the_fallback_chain(front, monkeypatch):
    send(front, "POST", "/v1/lease", {"holder": "texzel"})
    status, j = send(front, "POST", "/v1/lease", {"holder": "other"})
    assert status == 409 and j["say"] == "Your server is busy. This answer is slower." and [s["step"] for s in j["fallback"]] == ["provider", "cpu", "phone"]
    gpu_lease.release(gpu_lease.active()[0]["id"])
    monkeypatch.setattr(gpu_lease, "busy_check", lambda base: "an image render (imagegen has a job running or pending)")
    status, j = send(front, "POST", "/v1/lease", {"holder": "texzel"})
    assert status == 409 and "render" in j["reason"] and not gpu_lease.active()   # refused, never forced, nothing written
    assert send(front, "POST", "/v1/lease", {})[0] == 400


def test_a_lease_is_refused_while_a_recording_is_being_read(front, monkeypatch):
    monkeypatch.setattr(longform, "_chunks", 1)
    status, j = send(front, "POST", "/v1/lease", {"holder": "texzel"})
    assert status == 409 and "being read" in j["reason"]


def test_delete_releases_and_get_lists(front):
    _, j = send(front, "POST", "/v1/lease", {"holder": "texzel"})
    status, listing = send(front, "GET", "/v1/lease")
    assert listing["voice_held"] is True and listing["leases"][0]["id"] == j["id"]
    assert send(front, "DELETE", f"/v1/lease/{j['id']}")[1] == {"released": True}
    assert send(front, "GET", "/v1/lease")[1] == {"leases": [], "voice_held": False}   # plus <kind>_held for each whole-card kind of the overlay
    assert send(front, "GET", f"/v1/lease/{j['id']}")[0] == 404


# ---- while a conversation holds the card ------------------------------------------------------------------------------------------
def multipart_post(front, path, wav):
    ctype, body = longform.multipart([("response_format", "json")], ("file", "a.wav", "audio/wav", wav))
    req = urllib.request.Request(front + path, data=body, headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_memos_chunks_and_enrichment_wait_while_a_lease_is_open_and_run_after(front, stack):
    stack.english()
    _, j = send(front, "POST", "/v1/lease", {"holder": "texzel"})
    status, body = multipart_post(front, "/v1/transcribe", tones([(120, 3)]))
    assert status == 503 and body["state"] == "waiting_for_gpu" and body["code"] == "voice_lease"
    assert multipart_post(front, "/v1/audio/transcriptions", tones([(120, 3)]))[0] == 503
    assert send(front, "POST", "/v1/enrich", {})[0] == 503
    assert stack.asr == []   # no model was asked: nothing could unload the voice group
    send(front, "DELETE", f"/v1/lease/{j['id']}")
    status, body = multipart_post(front, "/v1/transcribe", tones([(120, 3)]))
    assert status == 200 and body["text"] == "hello there friend."


def test_idle_reports_the_lease_so_background_work_waits(front, monkeypatch):
    monkeypatch.setattr(gpu_lease.overlay, "busy_reason", lambda base, m=None: None)
    monkeypatch.setattr(longform, "fetch_running", lambda base=None: {})
    assert send(front, "GET", "/idle")[1]["idle"] is True
    send(front, "POST", "/v1/lease", {"holder": "texzel"})
    idle = send(front, "GET", "/idle")[1]
    assert idle["idle"] is False and any("voice conversation" in r for r in idle["reasons"])


BATCH = {"batch": {"holds": "a batch job holds the GPU lease", "max_idle_s": 600.0, "max_total_s": 3600.0}}


@pytest.fixture
def batch_kind():
    saved = dict(gpu_lease.WHOLE_CARD)
    gpu_lease.configure(BATCH)
    yield
    gpu_lease.configure(saved)


def test_a_whole_card_lease_is_granted_without_warming_and_blocks_memos_with_its_own_code(front, registry, batch_kind):
    status, body = send(front, "POST", "/v1/lease", {"holder": "nightly", "kind": "batch"})
    assert status == 200 and body["granted"] and body["kind"] == "batch" and body["models"] == ["batch"]
    time.sleep(0.3)
    assert registry == []   # the job loads its model itself; the router warms nothing
    status, listing = send(front, "GET", "/v1/lease")
    assert listing["voice_held"] is True and listing["batch_held"] is True   # voice_held: any lease, an outside renderer waits on it
    assert leases.block_reason()[1]["code"] == "batch_lease"
    status, body = send(front, "POST", "/v1/lease", {"holder": "texzel"})
    assert status == 409 and "a batch job holds" in body["reason"]
    assert send(front, "POST", "/v1/lease", {"holder": "x", "kind": "miner"})[0] == 400

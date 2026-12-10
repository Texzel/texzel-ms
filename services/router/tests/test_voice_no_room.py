"""The voice path follows the out of memory ladder (docs/OOM-LADDER.md, docs/VOICE-LEASE.md).

Found on the box 2026-11-28 (W7): with a 6 GB holder on the card, the 8 GB voice set answered HTTP 500 at the first voice turn, after
Cohere and bge-m3 were loaded and Gemma 4 E4B was refused by the guard. Now:
  1. the lease asks the card first: the models of llama-swap are freed by the swap to the voice group, what other programs hold stays.
     Too little left is a 503 "no room" at the grant, with the fallback chain and, when it would fit, the smaller model set;
  2. a model that is refused while the set loads is tried once more (rung 1), then the lease is given up with the same 503, on the
     next poll or beat, and the card is free for memos and renders again;
  3. nothing is forced: no unload, no kill.

Run: services/router/.venv/bin/python -m pytest services/router/tests"""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
pytest.importorskip("texzel_sr", reason="run these with services/router/.venv/bin/python (texzel-sr is installed there)")
import gpu_lease  # noqa: E402
from texzel_sr import ladder  # noqa: E402
import leases  # noqa: E402
from test_leases import registry, send, wait_ready  # noqa: E402,F401  (registry is an autouse fixture)
from fakes import front, stack  # noqa: E402,F401  (fixtures)

REAL_WARM_ONE, REAL_CARD_STATE = leases.warm_one, gpu_lease.card_state   # the fixture of test_leases replaces both


def card(total=12288, foreign=0, ours=0):
    return lambda *a, **k: {"total_mb": total, "foreign_mb": foreign, "ours_mb": ours}


def test_the_fit_counts_what_other_programs_hold_and_frees_what_llama_swap_holds():
    en = gpu_lease.models_for("en")
    need = gpu_lease.voice_need(en)
    assert need == 1860 + 3200 + 850 + 888   # cohere 2, E4B, bge-m3, Kokoro (profiles/budgets.toml)
    # the ASR pair of the staged layout sits on the card (ours): the voice group swaps it out, so it does not count
    assert gpu_lease.fit(en, {"total_mb": 12288, "foreign_mb": 0, "ours_mb": 5169})["fits"] is True
    # a holder of about 6 GB (not ours): 12288 - 5900 - 300 = 6088 MiB for a set of 6798
    res = gpu_lease.fit(en, {"total_mb": 12288, "foreign_mb": 5900, "ours_mb": 0})
    assert res["fits"] is False and res["available_mb"] == 6088 and res["need_mb"] == need
    assert res["smaller"]["models"] == ["gemma4-e2b-voice", "cohere-voice", "bge-m3-voice", "tts-gpu"] and res["smaller"]["need_mb"] == need - 3200 + 1600
    assert gpu_lease.fit(en, {"total_mb": None, "foreign_mb": None, "ours_mb": None})["fits"] is True   # no card or no nvidia-smi: the load decides


def test_a_6_gb_holder_gets_a_503_no_room_at_the_grant_not_a_500_later(front, monkeypatch):
    monkeypatch.setattr(gpu_lease, "card_state", card(foreign=5900))
    status, j = send(front, "POST", "/v1/lease", {"holder": "texzel", "language": "en"})
    assert status == 503 and j["error"] == "no room" and j["code"] == "no_room" and j["state"] == "waiting_for_gpu" and j["granted"] is False
    assert j["say"] == "Your server is busy. This answer is slower." and [s["step"] for s in j["fallback"]] == ["provider", "cpu", "phone"]
    assert j["fit"]["foreign_mb"] == 5900 and j["fit"]["fits"] is False and "smaller" in j["fit"]
    assert not gpu_lease.active()   # nothing was granted or written


def test_a_smaller_set_is_granted_when_it_fits(front, monkeypatch):
    monkeypatch.setattr(gpu_lease, "card_state", card(foreign=5900))   # 6088 MiB left: the full set (6798) no, the E2B set (5198) yes
    models =["gemma4-e2b-voice", "cohere-voice", "bge-m3-voice", "tts-gpu"]
    assert send(front, "POST", "/v1/lease", {"holder": "texzel"})[0] == 503
    status, j = send(front, "POST", "/v1/lease", {"holder": "texzel", "models": models})
    assert status == 200 and j["granted"] is True and j["models"] == models


def test_an_injected_out_of_memory_at_the_load_is_retried_then_given_up_with_a_503(front, monkeypatch):
    """The card looked free at the grant (the holder came later, or the estimate was off): the guard refuses Gemma at the load."""
    calls = []

    def warm(base, model):
        calls.append(model)
        if model == "gemma4-e4b-voice":
            raise ladder.NoRoom("gemma4-e4b-voice has no room on the card (500: upstream command exited prematurely)")
    monkeypatch.setattr(leases, "warm_one", warm)
    status, j = send(front, "POST", "/v1/lease", {"holder": "texzel", "language": "en"})
    assert status == 200   # the grant does not wait for the load
    deadline = time.monotonic() + 5
    while gpu_lease.active() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert calls.count("gemma4-e4b-voice") == 2   # rung 1: once more after the wait
    assert not gpu_lease.active()   # given up: memos and renders are not held back by a conversation that cannot run
    status, gone = send(front, "GET", f"/v1/lease/{j['id']}")
    assert status == 503 and gone["code"] == "no_room" and gone["fit"]["no_room"]["gemma4-e4b-voice"] and gone["say"]
    assert send(front, "POST", f"/v1/lease/{j['id']}/beat", {})[0] == 503   # the next beat says it too
    assert ladder.breaker()["oom_last_hour"].get("voice") == 1


def test_a_load_that_works_the_second_time_keeps_the_lease(front, monkeypatch):
    calls = []

    def warm(base, model):
        calls.append(model)
        if model == "gemma4-e4b-voice" and calls.count(model) == 1:
            raise ladder.NoRoom("a holder let go a moment later")
    monkeypatch.setattr(leases, "warm_one", warm)
    _, j = send(front, "POST", "/v1/lease", {"holder": "texzel", "language": "en"})
    done = wait_ready(front, j["id"])
    assert done["warm"]["state"] == "ready" and gpu_lease.active()


def test_a_fault_that_is_not_about_memory_stays_a_failed_load_and_the_lease_stays(front, monkeypatch):
    def warm(base, model):
        if model == "tts-gpu":
            raise OSError("boom")
    monkeypatch.setattr(leases, "warm_one", warm)
    _, j = send(front, "POST", "/v1/lease", {"holder": "texzel"})
    assert wait_ready(front, j["id"])["warm"]["state"] == "failed" and gpu_lease.active()


def test_the_refusal_of_a_model_by_llama_swap_is_read_as_no_room(monkeypatch):
    import io
    body = b'{"error":"unspecific error: upstream command exited prematurely"}'

    def refused(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url if hasattr(req, "full_url") else req, 500, "x", {}, io.BytesIO(body))
    monkeypatch.setattr(urllib.request, "urlopen", refused)
    with pytest.raises(ladder.NoRoom):
        REAL_WARM_ONE("http://swap", "gemma4-e4b-voice")


def test_the_tree_of_llama_swap_is_found_from_a_process_below_it(tmp_path):
    proc = tmp_path
    for pid, ppid, cmd in [(10, 1, "/x/llama-swap -config c.yaml"), (11, 10, "/x/router"), (12, 10, "/x/crispasr --server"), (13, 12, "child"), (20, 1, "python holder.py")]:
        d = proc / str(pid)
        d.mkdir()
        (d / "stat").write_text(f"{pid} (name) S {ppid} 0 0\n")
        (d / "cmdline").write_bytes(cmd.replace(" ", "\0").encode())
    assert gpu_lease.swap_tree(11, str(proc)) == {10, 11, 12, 13}
    state = REAL_CARD_STATE(read=lambda: (12288, [(12, 2400), (13, 100), (20, 6144)]), tree=lambda: gpu_lease.swap_tree(11, str(proc)))
    assert state == {"total_mb": 12288, "foreign_mb": 6144, "ours_mb": 2500}

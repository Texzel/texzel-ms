"""WP-V6: the GPU lease registry (scripts/gpu_lease.py), the preload rule, and the voice group in the template. No GPU, no llama-swap."""
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import asr_preload as ap  # noqa: E402
import gpu_lease as gl  # noqa: E402

NO_RENDER = lambda base: None  # noqa: E731


def grant(tmp_path, holder="texzel", now=1000.0, **kw):
    return gl.acquire(holder, lease_dir=tmp_path, now=now, busy=NO_RENDER, **kw)


# ---- granting and refusing ---------------------------------------------------------------------------------------------------
def test_a_lease_is_granted_with_the_models_of_the_conversation_language(tmp_path):
    lease = grant(tmp_path, language="en")
    assert lease["models"] == ["gemma4-e4b-voice", "cohere-voice", "bge-m3-voice", "tts-gpu"]   # one ASR model, Gemma first (the slowest load)
    assert gl.models_for("ta") == ["gemma4-e4b-voice", "omniasr-voice", "bge-m3-voice", "tts-gpu"]
    assert gl.models_for("any") == ["gemma4-e4b-voice", "cohere-voice", "omniasr-voice", "bge-m3-voice", "tts-gpu"]
    assert gl.models_for("en", gpu_tts=False) == ["gemma4-e4b-voice", "cohere-voice", "bge-m3-voice"]
    assert gl.held("voice", tmp_path, now=1001.0) and gl.reason(tmp_path, now=1001.0).startswith("a voice conversation holds")


def test_a_render_or_a_bot_lease_refuses_it_with_the_words_and_the_fallback_chain(tmp_path):
    with pytest.raises(gl.Refused) as e:
        gl.acquire("texzel", lease_dir=tmp_path, now=1000.0, busy=lambda base: "an image render (imagegen has a job running or pending)")
    body = e.value.reply()
    assert body["granted"] is False and body["say"] == "Your server is busy. This answer is slower."
    assert [s["step"] for s in body["fallback"]] == ["provider", "cpu", "phone"] and "render" in body["reason"]
    assert not gl.held("voice", tmp_path, now=1000.0)   # nothing was written


def test_one_conversation_at_a_time_and_the_same_holder_gets_its_lease_back(tmp_path):
    first = grant(tmp_path)
    with pytest.raises(gl.Refused, match="another voice conversation"):
        grant(tmp_path, holder="someone else", now=1005.0)
    again = grant(tmp_path, now=1005.0)
    assert again["id"] == first["id"] and again["last_turn"] == 1005.0


# ---- beats and the ends --------------------------------------------------------------------------------------------------------
def test_beats_keep_it_open_and_three_missed_beats_end_it(tmp_path):
    lease = grant(tmp_path)
    for t in (1015.0, 1030.0, 1045.0):
        assert gl.beat(lease["id"], lease_dir=tmp_path, now=t)
    assert gl.held("voice", tmp_path, now=1045.0 + 44)
    lines = []
    assert not gl.active(tmp_path, now=1045.0 + 46, log=lines.append) and "missed 3 beats" in lines[0]
    assert not list(tmp_path.glob("*.json"))   # the stale marker is gone
    assert gl.beat(lease["id"], lease_dir=tmp_path, now=1200.0) is None


def test_no_turn_for_120_s_ends_it_even_while_beats_come(tmp_path):
    lease = grant(tmp_path)
    for t in range(1015, 1130, 15):
        gl.beat(lease["id"], lease_dir=tmp_path, now=float(t))
    assert not gl.held("voice", tmp_path, now=1130.0)   # 130 s with no turn
    lease = grant(tmp_path, now=2000.0)
    for t in range(2015, 2135, 15):   # a turn at 2060 starts the 120 s again
        gl.beat(lease["id"], turn=(t == 2060), lease_dir=tmp_path, now=float(t))
    assert gl.held("voice", tmp_path, now=2130.0)   # 130 s after the start, but only 70 s after the turn


def test_fifteen_minutes_in_all_end_it(tmp_path):
    lease = grant(tmp_path)
    t = 1000.0
    while t < 1000.0 + 899:
        t += 15
        gl.beat(lease["id"], turn=True, lease_dir=tmp_path, now=t)
    assert gl.held("voice", tmp_path, now=t)
    gl.beat(lease["id"], turn=True, lease_dir=tmp_path, now=1000.0 + 905)
    assert not gl.held("voice", tmp_path, now=1000.0 + 906)


def test_release_ends_it_at_once(tmp_path):
    lease = grant(tmp_path)
    assert gl.release(lease["id"], tmp_path) is True and gl.release(lease["id"], tmp_path) is False
    assert gl.reason(tmp_path) is None


def test_wait_clear_is_for_the_bot(tmp_path):
    lease = grant(tmp_path, now=1e12)   # a lease that never goes stale during the test
    clock = {"t": 0.0}
    ticks = []

    def sleep(s):
        clock["t"] += s
        ticks.append(s)
        if len(ticks) == 3:
            gl.release(lease["id"], tmp_path)
    assert gl.wait_clear(60, poll_s=2, lease_dir=tmp_path, sleep=sleep, clock=lambda: clock["t"]) is None and ticks == [2, 2, 2]
    grant(tmp_path, holder="b", now=1e12)
    assert "voice conversation" in gl.wait_clear(4, poll_s=2, lease_dir=tmp_path, sleep=lambda s: clock.__setitem__("t", clock["t"] + s), clock=lambda: clock["t"])


# ---- who yields -----------------------------------------------------------------------------------------------------------------
def test_the_asr_preload_loads_nothing_while_a_conversation_holds_the_card(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "LEASE_DIR", tmp_path)
    monkeypatch.setattr(ap.overlay, "busy_reason", lambda base, m=None: None)
    warmed = []
    p = ap.Preloader("http://x", running=lambda: {"auto": "ready", "preprocess": "ready"}, active=lambda: 0, vram=lambda: 1, warm_fn=warmed.append,
                     exercise_fn=lambda m: None, clock=lambda: 1000.0, sleep=lambda s: None,
                     settings=lambda: {"asr_mode": "always-on", "asr_refresh_at": "03:30", "asr_refresh_until": "05:00"})
    assert p.why_busy()[0] is None
    lease = gl.acquire("texzel", busy=NO_RENDER, now=None)
    reason, _ = p.why_busy()
    assert reason and "voice conversation" in reason and p.step().startswith("busy:") and warmed == []
    gl.release(lease["id"])
    assert p.why_busy()[0] is None   # the normal rule is back


def test_the_voice_models_block_the_preload_through_the_group_rule():
    assert ap.blocker({"auto": "ready", "gemma4-e4b-voice": "ready"}) == "gemma4-e4b-voice is ready"
    assert ap.blocker({"cohere-voice": "ready"}) == "cohere-voice is ready"


def test_parakeet_auto_stays_off_the_card_during_a_conversation(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "services" / "router"))
    device = pytest.importorskip("texzel_sr.device", reason="run the stack tests with services/router/.venv/bin/python (texzel-sr is installed there)")
    from texzel_sr import plugins
    import box_plugin
    monkeypatch.setattr(plugins, "_idle_checks", [box_plugin.idle_reason])   # the box's idle reason: a voice lease keeps Parakeet off the card
    monkeypatch.setattr(gl, "LEASE_DIR", tmp_path)
    monkeypatch.setattr(device, "free_mb", lambda *a: 9000)
    monkeypatch.setattr(device, "_failed", [0.0])
    monkeypatch.setattr(device.align, "SWAP", "http://127.0.0.1:1")
    assert device.pick("auto")[0] == "parakeet-gpu"
    gl.acquire("texzel", busy=NO_RENDER)
    model, why = device.pick("auto")
    assert model == "parakeet" and "voice conversation" in why


# ---- the template --------------------------------------------------------------------------------------------------------------
def test_the_voice_group_is_exclusive_and_holds_the_voice_models():
    text = (ROOT / "templates" / "llama-swap" / "llama-swap.yaml").read_text()
    group = text.split('  "voice":')[1].split("\n  #")[0]
    assert "exclusive: true" in group and "swap: false" in group
    for m in ("tts-gpu", "cohere-voice", "omniasr-voice", "gemma4-e4b-voice", "bge-m3-voice"):
        assert f'"{m}"' in group, m
        assert text.count(f'  "{m}":\n') == 1, m
    assert '"tts"' in text.split('  "cpu":')[1].split('  "asr":')[0]   # the TTS front never takes the card
    for m in gl.WARM_ORDER:
        assert f'"{m}"' in text
    current, guarded = None, set()
    for line in text.splitlines():   # every voice model starts behind the guard, which now refuses
        if line.startswith('  "') and line.endswith('":'):
            current = line.strip()[1:-2]
        elif line.startswith("    cmd:") and "gpu-guard.sh" in line:
            guarded.add(current)
    assert set(gl.WARM_ORDER) <= guarded


# ---- a whole-card lease kind (an overlay's [leases.<kind>], here "batch") ----------------------------------------------------
BATCH = {"batch": {"holds": "a batch job holds the GPU lease", "max_idle_s": 600.0, "max_total_s": 3600.0}}


@pytest.fixture(autouse=True)
def batch_kind():
    saved = dict(gl.WHOLE_CARD)
    gl.configure(BATCH)
    yield
    gl.configure(saved)


def test_a_whole_card_lease_holds_the_card_with_its_own_limits_and_reason(tmp_path):
    lease = grant(tmp_path, holder="nightly", kind="batch")
    assert lease["kind"] == "batch" and lease["models"] == ["batch"]
    assert lease["max_idle_s"] == 600.0 and lease["max_total_s"] == 3600.0
    assert gl.held("batch", tmp_path, now=1001.0) and not gl.held("voice", tmp_path, now=1001.0)
    assert gl.reason(tmp_path, now=1001.0).startswith("a batch job holds")


def test_a_whole_card_lease_and_a_voice_lease_never_overlap(tmp_path):
    grant(tmp_path, holder="nightly", kind="batch")
    with pytest.raises(gl.Refused, match="a batch job holds"):
        grant(tmp_path, holder="texzel", now=1005.0)
    other = tmp_path / "other"
    grant(other, holder="texzel")
    with pytest.raises(gl.Refused, match="a voice conversation holds"):
        grant(other, holder="nightly", now=1005.0, kind="batch")


def test_a_whole_card_lease_waits_for_a_render(tmp_path):
    with pytest.raises(gl.Refused, match="render"):
        gl.acquire("delegate", lease_dir=tmp_path, now=1000.0, busy=lambda base: "an image render (imagegen has a job running)", kind="batch")


def test_a_whole_card_lease_skips_the_voice_fit_check_and_an_unknown_kind_is_refused(tmp_path):
    lease = grant(tmp_path, holder="nightly", kind="batch", fits=lambda m: {"fits": False, "need_mb": 1, "available_mb": 0, "foreign_mb": 0})
    assert lease["kind"] == "batch"
    with pytest.raises(ValueError):
        grant(tmp_path / "x", holder="someone", kind="miner")

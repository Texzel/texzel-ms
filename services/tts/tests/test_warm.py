"""The warm engine, the spoken notice setting, the AI marking and the Kitten adapter. No GPU, no models, no network: the child process
and its HTTP are stand-ins.

Run: pytest services/tts/tests"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kitten  # noqa: E402
import tts  # noqa: E402

PCM = struct.pack("<4h", 1, 2, 3, 4)


class FakeProc:
    def __init__(self, cmd):
        self.cmd, self.stopped, self.returncode = cmd, False, None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.stopped, self.returncode = True, 0

    kill = terminate

    def wait(self, t=None):
        return 0


class Engine:
    """Stands in for `crispasr --server`: records the spawns and the speech calls."""

    def __init__(self):
        self.spawned, self.calls = [], []

    def spawn(self, cmd, **kw):
        p = FakeProc(cmd)
        self.spawned.append(p)
        return p

    def call(self, url, payload=None, timeout=300):
        if payload is None:
            return 200, b'{"status":"ok"}'
        self.calls.append((url, payload))
        return 200, tts.wav_of(PCM, 24000)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "CRISPASR", "crispasr")
    monkeypatch.delenv("TTS_WARM", raising=False)
    tts.stop_workers()
    yield Engine()
    tts.stop_workers()


def speak(engine, mid, text, voice, device, notice=False, tmp=Path("/models")):
    return tts.crispasr_adapter(tts.MODELS[mid], tmp, text, voice, device, notice=notice, mid=mid, spawn=engine.spawn, call=engine.call)


def test_a_second_sentence_does_not_start_the_engine_again(engine):
    for text in ("One.", "Two.", "Three."):
        pcm, rate = speak(engine, "kokoro-82m", text, "af_heart", "gpu")
    assert pcm == PCM and rate == 24000
    assert len(engine.spawned) == 1 and [c[1]["input"] for c in engine.calls] == ["One.", "Two.", "Three."]
    cmd = engine.spawned[0].cmd
    assert cmd[1:5] == ["--backend", "kokoro", "-m", "/models/kokoro-82m-q8_0.gguf"] and "--server" in cmd
    assert cmd[cmd.index("--voice") + 1].endswith("kokoro-voice-af_heart.gguf")   # the voice pack is loaded with the process
    assert "voice" not in engine.calls[0][1]


def test_another_model_on_the_same_device_replaces_the_engine_and_the_old_one_is_stopped(engine):
    speak(engine, "kokoro-82m", "One.", "af_heart", "gpu")
    speak(engine, "supertonic-3", "Two.", "default", "gpu")
    assert [p.stopped for p in engine.spawned] == [True, False]
    speak(engine, "piper-lessac", "Three.", "lessac", "cpu")   # the processor has its own slot
    assert [p.stopped for p in engine.spawned] == [True, False, False]


def test_a_dead_engine_is_started_again_on_the_next_sentence(engine):
    speak(engine, "kokoro-82m", "One.", "af_heart", "gpu")
    engine.spawned[0].returncode = 1
    speak(engine, "kokoro-82m", "Two.", "af_heart", "gpu")
    assert len(engine.spawned) == 2


def test_an_engine_that_cannot_start_falls_back_to_the_one_shot_command(engine, tmp_path):
    seen = {}

    def broken(cmd, **kw):
        raise FileNotFoundError("crispasr")

    def run(cmd, **kw):
        seen["cmd"] = cmd
        out = Path(cmd[cmd.index("--tts-output") + 1])
        out.write_bytes(tts.wav_of(PCM, 22050))

        class R:
            returncode, stderr = 0, ""
        return R()
    pcm, rate = tts.crispasr_adapter(tts.MODELS["piper-lessac"], tmp_path, "Hi.", "lessac", "cpu", run=run, spawn=broken, mid="piper-lessac")
    assert pcm == PCM and rate == 22050
    assert "--no-spoken-disclaimer" in seen["cmd"] and "--accept-marking-responsibility" in seen["cmd"]


def test_idle_engines_are_stopped(engine):
    speak(engine, "kokoro-82m", "One.", "af_heart", "gpu")
    assert tts.reap_idle(idle_s=600) == []
    w = next(iter(tts._workers.values()))
    assert tts.reap_idle(now=w.last_used + 601, idle_s=600) == [("kokoro-82m", "gpu", str(Path("/models") / "kokoro-voice-af_heart.gguf"))]
    assert engine.spawned[0].stopped and not tts._workers


def test_a_voice_that_is_a_name_goes_with_each_request(engine):
    speak(engine, "qwen3-tts-06b", "One.", "ryan", "gpu")
    assert engine.calls[0][1]["voice"] == "ryan" and "--voice" not in engine.spawned[0].cmd and "--codec-model" in engine.spawned[0].cmd


# ---- the spoken notice: off by default, once per reply when asked ---------------------------------------------------------------
def test_piper_runs_with_the_marking_duty_accepted_and_no_notice_by_default(engine):
    speak(engine, "piper-lessac", "One.", "lessac", "cpu")
    assert "--accept-marking-responsibility" in engine.spawned[0].cmd
    assert engine.calls[0][1]["spoken_disclaimer"] is False


@pytest.mark.parametrize("value, want", [(None, False), (False, False), ("off", False), ("false", False), ("", False), (True, True), ("first", True), ("true", True)])
def test_the_spoken_notice_option(value, want):
    assert tts.wants_notice({} if value is None else {"spoken_notice": value}) is want


@pytest.fixture
def piper_server(monkeypatch, engine):
    monkeypatch.setattr(tts, "installed", lambda mid: True)
    monkeypatch.setattr(tts, "model_dir", lambda mid: Path("/models"))
    monkeypatch.setitem(tts.ADAPTERS, "crispasr", lambda cfg, folder, text, voice, device, notice=False, mid="": tts.crispasr_adapter(
        cfg, folder, text, voice, device, notice=notice, mid=mid, spawn=engine.spawn, call=engine.call))
    return engine


class NoCard:
    gpu_total = staticmethod(lambda: None)
    gpu_free = staticmethod(lambda: None)
    render_busy = staticmethod(lambda: None)
    lease = staticmethod(lambda: False)


def test_the_notice_plays_once_before_the_first_sentence_only(piper_server):
    parts = list(tts.speak_stream({"input": "One. Two. Three.", "spoken_notice": "first"}, NoCard))
    assert len(parts) == 3
    assert [c[1]["spoken_disclaimer"] for c in piper_server.calls] == [True, False, False]


def test_without_the_option_no_sentence_carries_the_notice(piper_server):
    list(tts.speak_stream({"input": "One. Two."}, NoCard))
    assert [c[1]["spoken_disclaimer"] for c in piper_server.calls] == [False, False]


def test_a_stream_sends_the_first_sentence_before_the_second_is_made(monkeypatch):
    """Found on the box 2026-11-28: `[first, *parts]` made every sentence before the first chunk went out, so a stream was one block."""
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    seen_first = threading.Event()
    order = []

    def adapter(cfg, folder, text, voice, device, notice=False, mid=""):
        if text == "Two.":
            assert seen_first.wait(5), "the second sentence was made before the client had the first chunk"
        order.append(text)   # made
        return PCM, 24000
    monkeypatch.setitem(tts.ADAPTERS, "crispasr", adapter)
    monkeypatch.setattr(tts, "installed", lambda mid: True)
    monkeypatch.setattr(tts.World, "gpu_total", staticmethod(lambda: None))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), tts.H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        conn.request("POST", "/v1/audio/speech", json.dumps({"input": "One. Two.", "response_format": "pcm", "stream": True}), {"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.read(8) == PCM and order == ["One."]
        seen_first.set()
        assert r.read() == PCM
    finally:
        httpd.shutdown()


def test_a_whole_reply_with_the_notice_on_is_two_calls_at_most(piper_server):
    pcm, rate, ch = tts.speak({"input": "One. Two. Three.", "spoken_notice": True}, NoCard)
    assert [(c[1]["input"], c[1]["spoken_disclaimer"]) for c in piper_server.calls] == [("One.", True), ("Two. Three.", False)]
    tts.speak({"input": "One. Two. Three."}, NoCard)
    assert piper_server.calls[-1][1]["input"] == "One. Two. Three." and piper_server.calls[-1][1]["spoken_disclaimer"] is False


# ---- the AI marking -------------------------------------------------------------------------------------------------------
def test_a_wav_reply_carries_a_list_info_chunk_that_says_ai_generated():
    audio = tts.wav_of(PCM, 24000, tts.ai_tags("kokoro-82m", "af_heart"))
    assert audio[:4] == b"RIFF" and struct.unpack("<I", audio[4:8])[0] == len(audio) - 8
    assert b"LIST" in audio and b"INFO" in audio and b"ISFT" in audio and b"AI-generated speech. Voice model: kokoro-82m, voice af_heart." in audio
    pcm, rate = tts.read_wav_bytes(audio)   # still a valid WAV
    assert pcm == PCM and rate == 24000


def test_every_reply_has_the_ai_headers_and_the_opus_command_has_the_tags():
    ch = tts.Choice("piper-lessac", "cpu")
    ch.voice = "lessac"
    h = tts.H.marks(ch, 22050)
    assert h["X-AI-Generated"] == "1" and h["X-AI-Voice-Model"] == "piper-lessac" and h["X-AI-Voice"] == "lessac"
    cmd = tts.encoder_cmd("opus", 22050, tts.opus_tags("piper-lessac", "lessac"))
    assert "AI_GENERATED=true" in cmd and "VOICE_MODEL=piper-lessac" in cmd and cmd.index("-metadata") < cmd.index("-c:a")


# ---- Kitten TTS 0.8 nano ---------------------------------------------------------------------------------------------------
def test_kitten_tokens_follow_the_fixed_table():
    ids = kitten.token_ids("həlˈoʊ, wˈɜːld.")
    assert ids[0] == 0 and ids[-2:] == [10, 0] and all(isinstance(i, int) for i in ids)
    assert kitten.SYMBOLS["$"] == 0 and kitten.SYMBOLS[" "] > 0


def test_kitten_speaks_a_sentence_with_a_stand_in_session(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"voice_aliases": {"Bella": "expr-voice-2-f"}, "speed_priors": {"expr-voice-2-f": 0.8}}))
    np.savez(tmp_path / "voices.npz", **{"expr-voice-2-f": np.zeros((400, 256), dtype=np.float32)})
    seen = {}

    class Session:
        def run(self, _, inputs):
            seen.update(inputs)
            return [np.full((1, 6000), 0.5, dtype=np.float32)]
    k = kitten.Kitten(tmp_path, "m.onnx", session=Session(), phonemize=lambda t: "hˈɛlO.")
    pcm, rate = k.speak("Hello.", "Bella", 1.0)
    assert rate == 24000 and len(pcm) == 2 * 1000 and struct.unpack("<h", pcm[:2])[0] == 16383   # 5,000 samples of tail are cut
    assert seen["style"].shape == (1, 256) and float(seen["speed"][0]) == pytest.approx(0.8) and seen["input_ids"].dtype == np.int64
    with pytest.raises(ValueError, match="no voice"):
        k.speak("Hello.", "Nobody")

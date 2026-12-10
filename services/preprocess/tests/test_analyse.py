"""POST /v1/analyse on synthetic audio, with stand-ins for Silero and YAMNet (no models, no GPU).

Run: pytest services/preprocess/tests (needs numpy and pytest)."""

import base64
import http.server
import io
import json
import sys
import threading
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import preprocess as pp  # noqa: E402

RATE = pp.RATE


def tone(seconds, amp=0.3, hz=220.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def hiss(seconds, amp=0.01, seed=1):
    return (amp * np.random.default_rng(seed).standard_normal(int(seconds * RATE))).astype(np.float32)


def wav_bytes(x, rate=RATE, channels=1):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()


class EnergyVAD:
    """The probability of a 32 ms frame is its RMS times 4, capped at 1. Remembers how it was called."""

    version = "test-1"

    def __init__(self):
        self.calls = []

    def regions(self, x):
        return []

    def probs(self, x, lead_samples):
        self.calls.append(lead_samples)
        n = (len(x) - lead_samples) // pp.VAD_FRAME
        frames = x[lead_samples: lead_samples + n * pp.VAD_FRAME].reshape(n, pp.VAD_FRAME)
        return np.minimum(1.0, np.sqrt((frames ** 2).mean(axis=1)) * 4).astype(np.float32)


class FakeTagger:
    """Frame j scores group g at (g + 1) / 10 + j / 100. Remembers how it was called."""

    version = "fake-1"

    def __init__(self):
        self.calls = []

    def frames(self, x, lead_samples):
        self.calls.append(lead_samples)
        n = (len(x) - lead_samples) // pp.TAG_FRAME
        return np.array([[(g + 1) / 10 + j / 100 for g in range(5)] for j in range(n)], dtype=np.float32).reshape(n, 5)

    def tag(self, x):
        return []


def make(tagger=True):
    return pp.Backends(vad=EnergyVAD(), tagger=FakeTagger() if tagger else None)


def decode(s):
    return np.frombuffer(base64.b64decode(s), dtype=np.uint8)


# ---- framing and the lead ----
def test_a_lead_is_context_only_and_a_second_of_lead_plus_two_of_tone_gives_62_and_2_frames():
    x = np.concatenate([hiss(1), tone(2)])
    out = pp.analyse_window(x, make(), lead_ms=1000)
    assert out["duration_ms"] == 2000 and out["lead_ms"] == 1000
    assert out["vad"]["n"] == 62 and out["vad"]["frame_ms"] == 32 and len(decode(out["vad"]["probs"])) == 62
    assert out["tags"]["n"] == 2 and out["tags"]["frame_ms"] == 960
    assert len(decode(out["tags"]["scores"])) == 2 * 5


def test_lead_frames_are_not_returned_and_the_models_get_the_lead():
    x = np.concatenate([tone(1), hiss(1)])
    b = make()
    with_lead = decode(pp.analyse_window(x, b, lead_ms=1000)["vad"]["probs"])
    without = decode(pp.analyse_window(x, b, lead_ms=0)["vad"]["probs"])
    assert b.vad.calls == [16000, 0] and b.tagger.calls == [16000, 0]
    assert len(with_lead) == 31 and len(without) == 62
    assert with_lead.max() < 30 and without[:31].min() > 200


def test_frames_are_floored_and_the_default_lead_is_zero():
    x = tone(3)
    out = pp.analyse_window(x, make())
    assert out["lead_ms"] == 0 and out["duration_ms"] == 3000
    assert out["vad"]["n"] == 48000 // 512 == 93
    assert out["tags"]["n"] == 3


# ---- encoding ----
def test_probs_follow_the_stand_in_and_round_trip_through_base64():
    x = np.concatenate([hiss(0.5, 0.0001), tone(0.5, 0.1)])
    out = pp.analyse_window(x, make())
    got = decode(out["vad"]["probs"])
    want = np.rint(EnergyVAD().probs(x, 0) * 255).astype(np.uint8)
    assert got.tolist() == want.tolist()
    assert got[:10].max() < 5 and got[-10:].min() > 60 and got.dtype == np.uint8


def test_tag_scores_are_frame_major_with_five_groups():
    out = pp.analyse_window(tone(3), make())
    assert out["tags"]["groups"] == ["speech", "music", "horn", "traffic", "tv"]
    s = decode(out["tags"]["scores"]).reshape(3, 5)
    assert s[0].tolist() == [round(v * 255) for v in (0.1, 0.2, 0.3, 0.4, 0.5)]
    assert s[2].tolist() == [round(v * 255) for v in (0.12, 0.22, 0.32, 0.42, 0.52)]


def test_versions_are_reported():
    out = pp.analyse_window(tone(1), make())
    assert out["vad"]["model"] == "silero" and out["vad"]["version"] == "test-1"
    assert out["tags"]["model"] == "yamnet" and out["tags"]["version"] == "fake-1"


# ---- tags off or missing ----
def test_tags_off_never_touches_the_tagger():
    class Exploding(pp.Backends):
        @property
        def tagger(self):
            raise AssertionError("the tagger was loaded")

    out = pp.analyse_window(tone(2), Exploding(vad=EnergyVAD()), tags=False)
    assert out["tags"] is None and out["vad"]["n"] == 62


def test_a_missing_tagger_gives_null_tags_not_an_error():
    b = pp.Backends(vad=EnergyVAD())
    b.tagger_error = "no YAMNet model configured"
    out = pp.analyse_window(tone(2), b)
    assert out["tags"] is None and out["vad"]["n"] == 62


# ---- edges ----
def test_a_lead_longer_than_the_audio_is_a_bad_request():
    with pytest.raises(pp.BadRequest):
        pp.analyse_window(tone(1), make(), lead_ms=1500)


def test_a_window_shorter_than_one_frame_gives_n_zero_and_empty_strings():
    x = np.concatenate([tone(1), tone(0.01)])
    b = make()
    out = pp.analyse_window(x, b, lead_ms=1000)
    assert out["duration_ms"] == 10
    assert out["vad"]["n"] == 0 and out["vad"]["probs"] == ""
    assert out["tags"]["n"] == 0 and out["tags"]["scores"] == ""
    assert b.vad.calls == [] and b.tagger.calls == []


def test_a_lead_that_is_the_whole_audio_is_an_empty_window():
    out = pp.analyse_window(tone(1), make(), lead_ms=1000)
    assert out["duration_ms"] == 0 and out["vad"]["n"] == 0 and out["tags"]["n"] == 0


def test_a_wrong_frame_count_from_the_vad_is_an_error_not_silent():
    class Short(EnergyVAD):
        def probs(self, x, lead_samples):
            return np.zeros(3, dtype=np.float32)

    with pytest.raises(RuntimeError):
        pp.analyse_window(tone(1), pp.Backends(vad=Short()), tags=False)


# ---- over HTTP ----
@pytest.fixture
def base(monkeypatch):
    monkeypatch.setattr(pp.H, "backends", make())
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), pp.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def multipart(data, fields=None, field="file"):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="chunk.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode() + data + b"\r\n"
    for k, v in (fields or {}).items():
        body += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    body += f"--{b}--\r\n".encode()
    return f"multipart/form-data; boundary={b}", body


def post(base, data, fields=None, path="/v1/analyse"):
    ctype, body = multipart(data, fields)
    req = urllib.request.Request(base + path, data=body, headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_post_answers_the_protocol(base):
    code, j = post(base, wav_bytes(np.concatenate([hiss(1), tone(2)])), {"lead_ms": "1000"})
    assert code == 200
    assert set(j) == {"duration_ms", "lead_ms", "vad", "tags"}
    assert j["duration_ms"] == 2000 and j["lead_ms"] == 1000
    assert j["vad"]["n"] == 62 and len(decode(j["vad"]["probs"])) == 62
    assert j["tags"]["n"] == 2 and len(decode(j["tags"]["scores"])) == 10


def test_post_defaults_are_no_lead_and_tags_on(base):
    code, j = post(base, wav_bytes(tone(2)))
    assert code == 200 and j["lead_ms"] == 0 and j["vad"]["n"] == 62 and j["tags"]["n"] == 2


def test_post_tags_zero_skips_the_tagger(base):
    code, j = post(base, wav_bytes(tone(2)), {"tags": "0"})
    assert code == 200 and j["tags"] is None and pp.H.backends.tagger.calls == []


def test_post_lead_longer_than_the_audio_is_a_400(base):
    code, j = post(base, wav_bytes(tone(1)), {"lead_ms": "5000"})
    assert code == 400 and "lead_ms" in j["error"]


def test_post_bad_fields_are_a_400(base):
    assert post(base, wav_bytes(tone(1)), {"lead_ms": "abc"})[0] == 400
    assert post(base, wav_bytes(tone(1)), {"lead_ms": "-5"})[0] == 400
    assert post(base, wav_bytes(tone(1)), {"tags": "yes"})[0] == 400


def test_post_unreadable_audio_and_missing_file_are_a_400(base):
    code, j = post(base, b"not a wav")
    assert code == 400 and "cannot read audio" in j["error"]
    body = b'--x\r\nContent-Disposition: form-data; name="other"\r\n\r\nvalue\r\n--x--\r\n'
    req = urllib.request.Request(base + "/v1/analyse", data=body, headers={"Content-Type": "multipart/form-data; boundary=x"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400


def test_post_a_failing_model_is_a_500_with_the_reason(monkeypatch, base):
    class Boom:
        def probs(self, x, lead_samples):
            raise RuntimeError("model not loaded")

    monkeypatch.setattr(pp.H, "backends", pp.Backends(vad=Boom()))
    code, j = post(base, wav_bytes(tone(1)))
    assert code == 500 and "model not loaded" in j["error"]


def test_health_lists_analyse(base):
    with urllib.request.urlopen(base + "/health") as r:
        assert json.loads(r.read())["analyse"] is True


def test_preprocess_is_unchanged(monkeypatch, base):
    class RegionVAD(EnergyVAD):
        def regions(self, x):
            return [(1.0, 3.0)]

    monkeypatch.setattr(pp.H, "backends", pp.Backends(vad=RegionVAD(), tagger=FakeTagger()))
    code, j = post(base, wav_bytes(np.concatenate([hiss(1), tone(2), hiss(1)])), path="/v1/preprocess")
    assert code == 200
    assert set(j) == {"duration_ms", "speech", "speech_ms", "labels", "snr_db"}
    assert j["speech"] == [{"start_ms": 1000, "end_ms": 3000}] and j["speech_ms"] == 2000

"""The preprocess service on synthetic audio, with stand-ins for Silero and YAMNet (no models, no GPU).

Run: pytest services/preprocess/tests (needs numpy and pytest)."""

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
    """Speech is where the 20 ms frame level is above 0.05, merged and with short blips dropped, like Silero's output."""

    def regions(self, x):
        rms = pp.frame_rms(x)
        on, out, start = rms > 0.05, [], None
        for i, v in enumerate(list(on) + [False]):
            if v and start is None:
                start = i
            if not v and start is not None:
                a, b = start * pp.FRAME_MS / 1000, i * pp.FRAME_MS / 1000
                if (b - a) * 1000 >= pp.MIN_SPEECH_MS:
                    out.append((a, b))
                start = None
        return out


class FakeTagger:
    def __init__(self, scores):
        self.scores = scores

    def tag(self, x):
        return pp.group_labels(self.scores)


def backends(scores=None):
    return pp.Backends(vad=EnergyVAD(), tagger=FakeTagger(scores or {}))


# ---- audio in ----
def test_read_wav_keeps_16k_mono_and_scales_to_one():
    x = tone(0.5, amp=0.5)
    y = pp.read_wav(wav_bytes(x))
    assert y.dtype == np.float32 and len(y) == len(x) and abs(float(y.max()) - 0.5) < 0.01


def test_read_wav_resamples_and_averages_channels():
    x = tone(1.0, hz=100.0)
    y = pp.read_wav(wav_bytes(np.repeat(x[::2][:, None], 2, axis=1).reshape(-1), rate=8000, channels=2))
    assert abs(len(y) - RATE) <= 2


def test_read_wav_refuses_other_sample_widths():
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(1), w.setframerate(RATE), w.writeframes(b"\x80" * 160)
    with pytest.raises(ValueError):
        pp.read_wav(out.getvalue())


# ---- snr ----
def test_snr_is_high_for_clear_speech_and_low_for_speech_in_noise():
    clear = np.concatenate([hiss(1, 0.002), tone(2, 0.3), hiss(1, 0.002)])
    noisy = np.concatenate([hiss(1, 0.1), tone(2, 0.3) + hiss(2, 0.1, seed=2), hiss(1, 0.1)])
    reg = [(1.0, 3.0)]
    assert pp.snr_db(clear, reg) > 30
    assert pp.snr_db(noisy, reg) < 15


def test_snr_without_speech_is_none():
    assert pp.snr_db(hiss(2), []) is None


def test_snr_when_speech_fills_the_chunk_uses_the_quietest_frames():
    x = np.concatenate([tone(1, 0.3), tone(1, 0.01)])
    assert pp.snr_db(x, [(0.0, 2.0)]) > 15


# ---- labels ----
def test_labels_group_audioset_names_and_keep_the_strongest():
    got = pp.group_labels({"Speech": 0.9, "Male speech, man speaking": 0.95, "Music": 0.3, "Vehicle horn, car horn, honking": 0.2,
                           "Television": 0.05, "Dog": 0.9, "Traffic noise, roadway noise": 0.1})
    assert got == [{"label": "speech", "p": 0.95}, {"label": "music", "p": 0.3}, {"label": "horn", "p": 0.2}]


def test_labels_below_the_floor_are_dropped():
    assert pp.group_labels({"Music": 0.05}) == []


# ---- analyse ----
def test_chunk_with_speech_has_regions_a_total_and_an_snr():
    x = np.concatenate([hiss(1), tone(2), hiss(1)])
    out = pp.analyse(x, backends({"Speech": 0.8}))
    assert out["duration_ms"] == 4000
    assert out["speech"] == [{"start_ms": 1000, "end_ms": 3000}] and out["speech_ms"] == 2000
    assert out["labels"] == [{"label": "speech", "p": 0.8}] and out["snr_db"] > 20


def test_chunk_of_noise_has_no_speech_and_no_snr():
    out = pp.analyse(hiss(3), backends({"Traffic noise, roadway noise": 0.7}))
    assert out["speech"] == [] and out["speech_ms"] == 0 and out["snr_db"] is None
    assert out["labels"] == [{"label": "traffic", "p": 0.7}]


def test_no_tagger_means_no_labels_and_never_an_error():
    b = pp.Backends(vad=EnergyVAD())
    b.tagger_error = "no YAMNet model configured"
    assert pp.analyse(np.concatenate([tone(1), hiss(1)]), b)["labels"] == []


def test_the_tagger_is_off_without_a_model_file(monkeypatch):
    monkeypatch.setattr(pp, "YAMNET_MODEL", "")
    b = pp.Backends(vad=EnergyVAD())
    assert b.tagger is None and b.tagger_error == "no YAMNet model configured"


# ---- over HTTP ----
@pytest.fixture
def base(monkeypatch):
    monkeypatch.setattr(pp.H, "backends", backends({"Speech": 0.8}))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), pp.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def multipart(data, field="file"):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="chunk.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode() + data + f"\r\n--{b}--\r\n".encode()
    return f"multipart/form-data; boundary={b}", body


def post(base, data, path="/v1/preprocess", field="file"):
    ctype, body = multipart(data, field)
    req = urllib.request.Request(base + path, data=body, headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_post_answers_the_protocol(base):
    code, j = post(base, wav_bytes(np.concatenate([hiss(1), tone(2), hiss(1)])))
    assert code == 200
    assert set(j) == {"duration_ms", "speech", "speech_ms", "labels", "snr_db"}
    assert j["speech_ms"] == 2000 and j["speech"][0] == {"start_ms": 1000, "end_ms": 3000}


def test_unreadable_audio_is_a_400(base):
    code, j = post(base, b"not a wav")
    assert code == 400 and "cannot read audio" in j["error"]


def test_a_request_without_a_file_is_a_400(base):
    ctype = "multipart/form-data; boundary=x"
    body = b'--x\r\nContent-Disposition: form-data; name="other"\r\n\r\nvalue\r\n--x--\r\n'
    req = urllib.request.Request(base + "/v1/preprocess", data=body, headers={"Content-Type": ctype})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400


def test_other_paths_are_404_and_health_answers(base):
    assert post(base, b"x", path="/v1/other")[0] == 404
    with urllib.request.urlopen(base + "/health") as r:
        assert json.loads(r.read())["status"] == "ok"


def test_a_failing_model_is_a_500_with_the_reason(monkeypatch, base):
    class Boom:
        def regions(self, x):
            raise RuntimeError("model not loaded")

    monkeypatch.setattr(pp.H, "backends", pp.Backends(vad=Boom()))
    code, j = post(base, wav_bytes(tone(1)))
    assert code == 500 and "model not loaded" in j["error"]

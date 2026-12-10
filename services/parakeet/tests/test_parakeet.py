"""The Parakeet service on a recorded sherpa-onnx result (no model, no sherpa-onnx needed).

tests/recorded/jfk.sherpa.json is the raw result of sherpa-onnx 2.0.3 with the int8 model of Parakeet TDT 0.6B v2 on the 11 s JFK
clip (tokens, timestamps, durations, log probs), made with probe.py on 2026-11-28. Run: pytest services/parakeet/tests
"""

import http.server
import io
import json
import sys
import threading
import urllib.request
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import parakeet  # noqa: E402

RECORDED = json.loads((Path(__file__).resolve().parent / "recorded/jfk.sherpa.json").read_text())
TEXT = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."


def pieces():
    return parakeet.build_tokens(RECORDED["tokens"], RECORDED["timestamps"], RECORDED["durations"], RECORDED["ys_log_probs"], RECORDED["duration"])


def test_pieces_carry_ms_times_and_a_probability_each():
    p = pieces()
    assert len(p) == len(RECORDED["tokens"]) and p[0] == {"text": " And", "t0": 240, "t1": 560, "p": p[0]["p"]}
    assert 0.99 < p[0]["p"] <= 1.0 and all(0 <= k["p"] <= 1 for k in p) and all(k["t0"] <= k["t1"] for k in p)


def test_words_are_the_text_with_the_models_own_times():
    w = parakeet.build_words(pieces())
    assert " ".join(x["word"] for x in w) == TEXT
    assert (w[0]["word"], w[0]["start"]) == ("And", 0.24) and w[-1]["word"] == "country."
    assert all(a["end"] <= b["start"] and a["start"] <= a["end"] for a, b in zip(w, w[1:])) and w[0]["p"] > 0.9


def test_a_comma_does_not_stretch_the_word_before_it():
    w = {x["word"]: x for x in parakeet.build_words(pieces())}
    assert w["Americans,"]["end"] == 2.64   # "ans" 2.32 + 0.32, not the comma's 2.96 + 0.32


def test_a_word_in_pieces_takes_the_first_start_the_last_end_and_the_lowest_p():
    p = [{"text": " fe", "t0": 1200, "t1": 1360, "p": 0.9}, {"text": "ll", "t0": 1360, "t1": 1520, "p": 0.5}, {"text": "ow", "t0": 1520, "t1": 1680, "p": 0.8}]
    assert parakeet.build_words(p) == [{"word": "fellow", "start": 1.2, "end": 1.68, "p": 0.5}]


def test_without_durations_a_piece_ends_where_the_next_starts():
    p = parakeet.build_tokens([" a", " b"], [0.0, 0.4], None, None, 1.0)
    assert [(k["t0"], k["t1"], k["p"]) for k in p] == [(0, 400, None), (400, 480, None)]


def test_inference_reply_has_the_crispasr_shape():
    r = parakeet.inference_reply(TEXT, pieces(), 11.0)
    seg = r["segments"][0]
    assert r["text"] == TEXT and seg["t0"] == 240 and seg["t1"] == 11000 and seg["tokens"][0]["text"] == " And"


def wav(seconds=0.5, rate=16000):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"\x00\x01" * int(rate * seconds))
    return out.getvalue()


def test_a_16k_wav_is_read_without_av():
    x = parakeet.read_wav(wav())
    assert len(x) == 8000 and x.dtype.name == "float32"


class Result:
    text, tokens, timestamps = RECORDED["text"], RECORDED["tokens"], RECORDED["timestamps"]
    durations, ys_log_probs = RECORDED["durations"], RECORDED["ys_log_probs"]


class Stream:
    result = Result


class Recognizer:
    def create_stream(self):
        return Stream()

    def accept_waveform(self, *a):
        pass

    def decode_stream(self, s):
        pass


Stream.accept_waveform = lambda self, *a: None


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(parakeet, "recognizer", lambda: Recognizer())
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), parakeet.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(base, path, fields=(), audio=None):
    b = "xBOUNDARYx"
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields)
    if audio is not None:
        body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + audio + b"\r\n"
    body += f"--{b}--\r\n".encode()
    req = urllib.request.Request(base + path, data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req) as r:
        return r.read(), r.headers


def test_health_answers_before_the_model_is_loaded(service):
    with urllib.request.urlopen(service + "/health") as r:
        assert json.loads(r.read())["status"] == "ok"


def test_the_openai_route_gives_text_and_words_only_when_asked(service):
    raw, _ = post(service, "/v1/audio/transcriptions", [("response_format", "json")], wav())
    assert json.loads(raw) == {"text": TEXT}
    raw, _ = post(service, "/v1/audio/transcriptions", [("response_format", "json"), ("word_timestamps", "1")], wav())
    j = json.loads(raw)
    assert j["text"] == TEXT and j["words"][0]["word"] == "And" and j["words"][0]["start"] == 0.24 and set(j["words"][0]) == {"word", "start", "end", "p"}
    raw, headers = post(service, "/v1/audio/transcriptions", [("response_format", "text")], wav())
    assert raw.decode() == TEXT and headers["Content-Type"].startswith("text/plain")


def test_the_inference_route_has_tokens_with_probabilities(service):
    raw, _ = post(service, "/inference", [], wav())
    j = json.loads(raw)
    assert j["text"] == TEXT and j["segments"][0]["tokens"][1] == {"text": " so", "t0": 560, "t1": 800, "p": j["segments"][0]["tokens"][1]["p"]}


def test_a_missing_file_is_a_400_and_an_unknown_route_a_404(service):
    for path, code in (("/v1/audio/transcriptions", 400), ("/nothing", 404)):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(service, path, [("response_format", "json")])
        assert e.value.code == code

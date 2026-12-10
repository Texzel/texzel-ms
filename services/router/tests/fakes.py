"""Stand-ins for the adapter tests: a fake llama-swap (the `auto` chunk route, `preprocess`, `speakers`, gemma) and the real router handler
of texzel_sr on its own port. A small copy of the fixtures in the tests of texzel-sr (tests/test_longform.py)."""
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from texzel_sr import longform

REAL_DECODE = longform.decode
RATE = 16000
TAMIL = "வணக்கம் நண்பர்களே இன்று எப்படி இருக்கிறீர்கள்"


def tones(plan):
    """A mono 16 kHz WAV. Each (hz, seconds) is one stretch of one voice."""
    parts = []
    for hz, secs in plan:
        t = np.arange(int(RATE * secs)) / RATE
        parts.append(sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3)) * 0.3)
    pcm = (np.concatenate(parts) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def read_wav(path):
    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def words(*items):
    return [{"word": w, "start": a, "end": b, "p": 0.9, "est": False} for w, a, b in items]


class Stack:
    """llama-swap and the router's chunk route: records every call, answers from what a test set."""

    def __init__(self):
        self.asr, self.asr_replies, self.asr_status, self.asr_gate = [], [], 200, None
        self.vad_calls, self.vad_status, self.vad_regions = 0, 200, [{"start_ms": 0, "end_ms": 3000}]
        self.chat_calls = []
        self.speaker_calls, self.speaker_reply = [], (200, {"turns": [], "count": 0, "duration": 0.0, "seconds": 0.1})
        self.speaker_script, self.asr_script, self.chat_script = [], [], []   # (status, body) answered first, one per call (out of memory tests)

    def english(self):
        self.asr_replies.append(("hello there friend.", words(("hello", 0.1, 0.5), ("there", 0.6, 1.0), ("friend.", 1.1, 1.6)), "en"))


@pytest.fixture
def stack(monkeypatch):
    st = Stack()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, code, obj, headers=None):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/v1/audio/transcriptions":
                fields, file = longform.parse_form(self.headers["Content-Type"], body)
                st.asr.append((dict(fields), file[3]))
                if st.asr_script:
                    return self.reply(*st.asr_script.pop(0))
                if st.asr_gate is not None and len(st.asr) == 1:
                    st.asr_gate.wait(5)
                if st.asr_status != 200:
                    return self.reply(st.asr_status, {"error": "boom"})
                text, w, header = st.asr_replies.pop(0) if st.asr_replies else ("", [], "")
                return self.reply(200, {"text": text, "words": w}, {"X-Detected-Language": header, "X-Routed-Model": "cohere" if header == "en" else "omniasr"} if header else None)
            if self.path == "/upstream/preprocess/v1/preprocess":
                st.vad_calls += 1
                return self.reply(st.vad_status, {"speech": st.vad_regions} if st.vad_status == 200 else {"error": "down"})
            if self.path == "/upstream/speakers/v1/speakers":
                fields, file = longform.parse_form(self.headers["Content-Type"], body)
                st.speaker_calls.append((dict(fields), file[3] if file else None))
                if st.speaker_script:
                    return self.reply(*st.speaker_script.pop(0))
                return self.reply(*st.speaker_reply)
            if self.path == "/v1/chat/completions":
                req = json.loads(body)
                st.chat_calls.append(req)
                if st.chat_script:
                    return self.reply(*st.chat_script.pop(0))
                user = req["messages"][-1]["content"]
                try:
                    content = json.dumps(["EN " + x for x in json.loads(user)], ensure_ascii=False)
                except ValueError:
                    content = "EN " + user
                return self.reply(200, {"choices": [{"message": {"content": content}}]})
            self.reply(404, {"error": "not found"})

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setattr(longform, "SWAP", url)
    monkeypatch.setattr(longform, "SELF", url)
    monkeypatch.setattr(longform, "decode", read_wav)
    # one request at a time, so the canned replies come back in the order the tests list them (tests of the pool say otherwise)
    monkeypatch.setattr(longform, "ASR_WORKERS", 1)
    monkeypatch.setattr(longform, "TRANSLATE_WORKERS", 1)
    yield st
    httpd.shutdown()


@pytest.fixture
def front():
    """The real router app (texzel-sr 0.2.0, FastAPI) on its own port."""
    import socket
    import time

    import uvicorn
    from texzel_sr.app import app

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    server.should_exit = True
    thread.join(10)
    sock.close()

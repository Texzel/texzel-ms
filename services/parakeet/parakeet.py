#!/usr/bin/env python3
"""parakeet: an optional, CPU only English speech service (NVIDIA Parakeet TDT 0.6B v2, int8, through sherpa-onnx).

Started by llama-swap as model "parakeet" (CPU group, no gpu-guard, never takes the GPU or the queue lease). The router sends
English chunks here when it runs with PROFILE=cpu-english. The model is CC BY 4.0 (credit required, see CREDITS.md).

Endpoints:
  GET  /health                   {"status": "ok", "model", "loaded"}
  POST /v1/audio/transcriptions  OpenAI shape. Multipart `file`, `response_format` (json or text), `word_timestamps` ("1").
                                 Reply: {"text", "words": [{"word", "start", "end", "p"}]} (words only with word_timestamps=1).
  POST /inference                CrispASR shape, so the router's English paths work unchanged:
                                 {"text", "segments": [{"t0", "t1", "text", "tokens": [{"text", "t0", "t1", "p"}]}]} (ms).
Times are the model's own: a token starts at its TDT frame and lasts its predicted duration (80 ms per frame).

The model loads on the first request (so /health answers at once). Files: PARAKEET_DIR, default models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8
(encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt). Threads: PARAKEET_THREADS (default 4).
"""
import io
import json
import math
import os
import sys
import threading
import time
import traceback
import wave
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RATE = 16000
FRAME_S = 0.08   # one encoder frame of Parakeet TDT: 8x subsampling of 10 ms features
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8097
MODEL_DIR = Path(os.environ.get("PARAKEET_DIR") or Path(__file__).resolve().parents[2] / "models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")
THREADS = int(os.environ.get("PARAKEET_THREADS", "4"))
PROVIDER = (os.environ.get("PARAKEET_PROVIDER") or "cpu").strip().lower()   # cpu, or cuda (model "parakeet-gpu", the +cuda12.cudnn9 wheel)
# HOOK for other backends (ROCm, MIGraphX, OpenVINO, DirectML): add the provider name to PROVIDERS, give it its own wheel, venv and llama-swap entry. Not built or tested here.
PROVIDERS = ("cpu", "cuda")
MODEL_NAME = "parakeet-tdt-0.6b-v2-int8"
if PROVIDER not in PROVIDERS:
    raise SystemExit(f"PARAKEET_PROVIDER must be one of {', '.join(PROVIDERS)}, not {PROVIDER!r}")


def build_tokens(tokens, timestamps, durations=None, log_probs=None, total=None):
    """The model's pieces as [{"text", "t0", "t1", "p"}] in ms. `timestamps` are seconds. A piece ends after its own duration
    when the model gives durations, else where the next piece starts (the last one at `total` seconds, or one frame)."""
    out = []
    for i, tok in enumerate(tokens):
        a = float(timestamps[i])
        if durations is not None and i < len(durations) and durations[i] > 0:
            b = a + float(durations[i])
        elif i + 1 < len(tokens):
            b = float(timestamps[i + 1])
        else:
            b = min(a + FRAME_S, total) if total else a + FRAME_S
        p = None
        if log_probs is not None and i < len(log_probs):
            p = round(math.exp(min(0.0, float(log_probs[i]))), 4)
        out.append({"text": tok.replace("▁", " "), "t0": int(round(a * 1000)), "t1": int(round(max(b, a) * 1000)), "p": p})
    return out


def build_words(pieces):
    """Words from pieces: a piece that starts with a space (or the first one) opens a word. The word takes the first piece's start,
    the last piece's end and the lowest p. [{"word", "start", "end", "p"}] in seconds."""
    words = []
    for k in pieces:
        text = k["text"]
        if not text.strip():
            continue
        if not words or text.startswith(" "):
            words.append({"word": text.strip(), "start": k["t0"] / 1000, "end": k["t1"] / 1000, "p": k["p"]})
        else:
            w = words[-1]
            w["word"] += text
            if any(c.isalnum() for c in text):   # a comma or full stop is written, not said: it does not stretch the word
                w["end"] = max(w["end"], k["t1"] / 1000)
            if k["p"] is not None:
                w["p"] = k["p"] if w["p"] is None else min(w["p"], k["p"])
    for a, b in zip(words, words[1:]):   # a word never runs into the next one
        a["end"] = max(a["start"], min(a["end"], b["start"]))
    return words


def inference_reply(text, pieces, duration):
    """The CrispASR shape of one decode: one segment with the pieces as tokens."""
    return {"text": text, "segments": [{"t0": pieces[0]["t0"] if pieces else 0, "t1": int(duration * 1000), "text": text, "tokens": pieces}]}


def transcription_reply(text, pieces, want_words):
    reply = {"text": text}
    if want_words:
        reply["words"] = [{**w, "p": w["p"]} for w in build_words(pieces)]
    return reply


def read_wav(data):
    """16 kHz mono float32 samples from WAV bytes (the stack sends 16 bit PCM). Anything else goes through PyAV when it is installed."""
    import numpy as np
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() == 2 and w.getframerate() == RATE:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
                return x.reshape(-1, w.getnchannels()).mean(axis=1)
    except (wave.Error, EOFError):
        pass
    import av
    with av.open(io.BytesIO(data)) as c:
        rs = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        chunks = []
        for fr in c.decode(audio=0):
            for o in rs.resample(fr):
                chunks.append(o.to_ndarray().reshape(-1))
    return (np.concatenate(chunks) if chunks else np.zeros(0, dtype="<i2")).astype(np.float32) / 32768.0


_rec = [None]
_lock = threading.Lock()   # one decode at a time: the recognizer is one stream of work per CPU


def check_provider(version, provider=None):
    """A GPU service must not run on the CPU in silence: onnxruntime drops to the CPU when the CUDA provider does not load. The
    CUDA wheel's version says +cuda (2.0.3+cuda12.cudnn9.onnxruntime1.28.2). Raises RuntimeError so the router falls back to the CPU model, with a log line."""
    provider = provider or PROVIDER
    if provider == "cuda" and "cuda" not in str(version):
        raise RuntimeError(f"PARAKEET_PROVIDER=cuda but sherpa-onnx {version} is the CPU build (install sherpa-onnx==2.0.3+cuda12.cudnn9.onnxruntime1.28.2, see README)")


def cuda_device_count():
    """CUDA devices the driver shows this process (0 with CUDA_VISIBLE_DEVICES= or no card). Asked of libcuda directly, because
    onnxruntime drops to the CPU in silence when no card is there."""
    import ctypes
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return 0
        n = ctypes.c_int(0)
        lib.cuDeviceGetCount(ctypes.byref(n))   # leaves 0 on an error
        return n.value
    except OSError:
        return 0


def check_device(provider=None, count=None):
    """A GPU service with no GPU must fail, not run on the CPU under the name parakeet-gpu: the router then falls back to the CPU
    model and reports `parakeet` and X-Device cpu."""
    provider = provider or PROVIDER
    if provider == "cuda" and (cuda_device_count() if count is None else count) < 1:
        raise RuntimeError("PARAKEET_PROVIDER=cuda but no CUDA device is visible to this process")


def recognizer():
    if _rec[0] is None:
        import sherpa_onnx
        check_provider(getattr(sherpa_onnx, "__version__", ""))
        check_device()
        d = MODEL_DIR
        _rec[0] = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"), joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"), num_threads=THREADS, sample_rate=RATE, feature_dim=80, decoding_method="greedy_search",
            model_type="nemo_transducer", provider=PROVIDER)
    return _rec[0]


def decode(samples):
    """(text, pieces, seconds) for 16 kHz float samples."""
    duration = len(samples) / RATE
    if not len(samples):
        return "", [], 0.0
    with _lock:
        rec = recognizer()
        stream = rec.create_stream()
        stream.accept_waveform(RATE, samples)
        rec.decode_stream(stream)
        r = stream.result
    pieces = build_tokens(list(r.tokens), list(r.timestamps), list(getattr(r, "durations", []) or []) or None,
                          list(getattr(r, "ys_log_probs", []) or []) or None, duration)
    return r.text.strip(), pieces, duration


def parse_multipart(ctype, body):
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
    fields, file = {}, None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        data = part.get_payload(decode=True) or b""
        if part.get_filename() is not None:
            file = data
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, file


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0].rstrip("/") == "/health":
            return self.send(200, json.dumps({"status": "ok", "model": MODEL_NAME, "provider": PROVIDER, "loaded": _rec[0] is not None}).encode())
        self.send(404, b'{"error":"not found"}')

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if path not in ("/v1/audio/transcriptions", "/inference"):
            return self.send(404, b'{"error":"not found"}')
        try:
            fields, file = parse_multipart(self.headers.get("Content-Type", ""), body)
            if not file:
                return self.send(400, b'{"error":"missing file"}')
            samples = read_wav(file)
        except Exception as e:
            return self.send(400, json.dumps({"error": f"cannot read audio: {e}"}).encode())
        try:
            t0 = time.time()
            text, pieces, duration = decode(samples)
            log(f"{path} {duration:.1f}s audio in {time.time() - t0:.2f}s")
        except Exception as e:
            log(f"{path} failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            return self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())
        if path == "/inference":
            return self.send(200, json.dumps(inference_reply(text, pieces, duration), ensure_ascii=False).encode())
        if fields.get("response_format") == "text":
            return self.send(200, text.encode(), "text/plain; charset=utf-8")
        reply = transcription_reply(text, pieces, fields.get("word_timestamps") == "1")
        self.send(200, json.dumps(reply, ensure_ascii=False).encode())

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    log(f"parakeet :{PORT} model {MODEL_DIR} threads {THREADS}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()

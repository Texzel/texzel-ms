#!/usr/bin/env python3
"""preprocess: the server side of speech detection, behind llama-swap as model "preprocess".

Texzel posts one chunk (a 16 kHz mono 16 bit WAV, 5 to 12 s) to POST /v1/preprocess and gets back what it needs to
decide what to do with it, before any GPU time is spent on transcription:

    {"duration_ms": 7200,
     "speech": [{"start_ms": 400, "end_ms": 3100}],   # where someone speaks, from the chunk start
     "speech_ms": 2700,                               # total of the regions, 0 means "no speech here"
     "labels": [{"label": "speech", "p": 0.91}, {"label": "music", "p": 0.4}],
     "snr_db": 14.2}                                  # speech level over the background level, null without speech

Three steps, cheapest first (docs/plan-firmware-offline-and-speech.md section 4):
  1. Silero VAD finds the speech regions (CPU, milliseconds per chunk).
  2. A small audio tagger (YAMNet, 521 AudioSet classes) labels what else is there: music, a horn, traffic, a TV.
  3. The signal to noise ratio of the speech over the rest of the chunk. Texzel cleans only the chunks where it is low.

Nothing here changes or removes audio. The service only describes it.

Two endpoints:
  POST /v1/preprocess  the decision in one go (regions, labels, SNR). Kept as it is for older servers.
  POST /v1/analyse     raw evidence per window, the server decides (docs/research-audio-pipeline.md sections 4.3 and 8.1).
                       Fields: `file` (16 kHz mono 16 bit WAV), `lead_ms` (int, default 0, the first lead_ms are context only:
                       the models are warmed on it and no frames are returned for it), `tags` ("1" default, "0" skips the tagger).
                       Reply: {"duration_ms" (after the lead), "lead_ms",
                               "vad": {"model", "version", "frame_ms": 32, "n", "probs": base64 of n bytes, round(p * 255)},
                               "tags": {"model", "version", "frame_ms": 960, "groups", "n", "scores": base64 of n * 5 bytes,
                                        frame major, round(score * 255)} or null}
                       VAD frames are 512 samples, tagger frames are 15360 samples, complete frames only.

Both models are loaded on the first request (so /health answers at once) and run on the CPU. Setup on the box:
the service's own .venv needs `pip install silero-vad onnxruntime`, and the YAMNet ONNX file and its
class map go to STACK/models/speech/ (see YAMNET_MODEL and YAMNET_CLASSES). A missing tagger only drops the labels.
"""
import base64
import csv
import io
import json
import os
import sys
import time
import wave
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

RATE = 16000
FRAME_MS = 20
VAD_FRAME = 512  # samples per Silero frame (32 ms)
TAG_FRAME = 15360  # samples per tagger frame (0.96 s)
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8098
VAD_THRESHOLD = float(os.environ.get("VAD_THRESHOLD", "0.5"))
MIN_SPEECH_MS = int(os.environ.get("MIN_SPEECH_MS", "150"))  # a click or a cough shorter than this is not speech
LABEL_MIN_P = float(os.environ.get("LABEL_MIN_P", "0.15"))
YAMNET_MODEL = os.environ.get("YAMNET_MODEL", "")
YAMNET_CLASSES = os.environ.get("YAMNET_CLASSES", "")  # yamnet_class_map.csv: index, mid, display_name


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---- audio in -------------------------------------------------------------------------------------------------
def read_wav(data):
    """float32 mono samples at 16 kHz from a 16 bit PCM WAV. Other rates are resampled, stereo is averaged."""
    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("the audio must be 16 bit PCM WAV")
        rate, channels, raw = w.getframerate(), w.getnchannels(), w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    if rate != RATE and len(x):
        n = int(round(len(x) * RATE / rate))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


# ---- step 3: signal to noise ----------------------------------------------------------------------------------
def frame_rms(x):
    n = RATE * FRAME_MS // 1000
    k = len(x) // n
    if k == 0:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1))


def snr_db(x, regions):
    """Level of the speech frames over the level of the rest, in dB. The rest is the quietest fifth of the frames outside the
    speech regions (or of all frames when speech fills the chunk), so a chunk of talk with a steady hum under it reads as low.
    None when there is no speech to measure."""
    if not regions:
        return None
    rms = frame_rms(x)
    if len(rms) < 2:
        return None
    mask = np.zeros(len(rms), dtype=bool)
    for a, b in regions:
        mask[int(a * 1000 // FRAME_MS): int(np.ceil(b * 1000 / FRAME_MS))] = True
    speech = rms[mask]
    if len(speech) == 0:
        return None
    rest = np.sort(rms[~mask] if (~mask).sum() >= 5 else rms)
    noise = rest[: max(1, len(rest) // 5)].mean()
    sig = float(np.sqrt((speech ** 2).mean()))
    db = 20 * np.log10(max(sig, 1e-6) / max(float(noise), 1e-6))
    return round(float(max(-5.0, min(60.0, db))), 1)


# ---- step 2: sound classes ------------------------------------------------------------------------------------
# AudioSet display names, grouped into what Texzel shows. A name matches a group when it contains one of its words.
GROUPS = [
    ("speech", ("speech", "conversation", "narration", "monologue", "babbling")),
    ("music", ("music", "singing", "song", "guitar", "piano", "drum")),
    ("horn", ("horn", "honk", "car alarm", "siren")),
    ("traffic", ("traffic", "vehicle", "engine", "motorcycle", "truck", "bus", "car passing", "road")),
    ("tv", ("television", "radio", "public address", "speech synthesizer", "loudspeaker")),
]


def group_labels(scores):
    """[{"label", "p"}] for {class name: probability}, the strongest class of each group, strongest first, above LABEL_MIN_P."""
    best = {}
    for name, p in scores.items():
        low = name.lower()
        for group, words in GROUPS:
            if any(w in low for w in words):
                if p > best.get(group, 0.0):
                    best[group] = p
                break
    out = [{"label": g, "p": round(float(p), 3)} for g, p in best.items() if p >= LABEL_MIN_P]
    return sorted(out, key=lambda d: -d["p"])


def group_of(name):
    """Index into GROUPS of the first group whose words the class name contains, or -1."""
    low = name.lower()
    for i, (_, words) in enumerate(GROUPS):
        if any(w in low for w in words):
            return i
    return -1


class YamnetTagger:
    """YAMNet through onnxruntime. Scores are averaged over the chunk's frames."""

    version = "yamnet-onnx"

    def __init__(self, model_path, classes_path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        with open(classes_path, newline="") as f:
            self.names = [row[2] for row in list(csv.reader(f))[1:]]
        self.group_idx = np.array([group_of(n) for n in self.names])

    def frames(self, x, lead_samples):
        """(n, 5) group scores for the non overlapping 0.96 s frames after the lead. YAMNet is stateless, so the lead is
        skipped. YAMNet hops 0.48 s, so each frame is the mean of the (up to two) outputs that fall inside it."""
        n = (len(x) - lead_samples) // TAG_FRAME
        out = np.zeros((n, len(GROUPS)), dtype=np.float32)
        if n == 0:
            return out
        inp = self.session.get_inputs()[0].name
        scores = np.asarray(self.session.run(None, {inp: x[lead_samples:].astype(np.float32)})[0]).reshape(-1, len(self.names))
        for j in range(n):
            part = scores[2 * j: 2 * j + 2]
            if len(part) == 0:
                continue
            mean = part.mean(axis=0)
            for g in range(len(GROUPS)):
                sel = mean[self.group_idx == g]
                if len(sel):
                    out[j, g] = sel.max()
        return out

    def tag(self, x):
        inp = self.session.get_inputs()[0].name
        scores = self.session.run(None, {inp: x.astype(np.float32)})[0]
        mean = np.asarray(scores).reshape(-1, len(self.names)).mean(axis=0)
        return group_labels(dict(zip(self.names, mean.tolist())))


# ---- step 1: speech regions -----------------------------------------------------------------------------------
class SileroVAD:
    def __init__(self):
        import warnings

        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        with warnings.catch_warnings():   # silero's own torch.jit.load call; nothing else is silenced
            warnings.filterwarnings("ignore", message=r".*torch\.jit\.load.*is deprecated", category=FutureWarning)
            self.torch, self.stamps, self.model = torch, get_speech_timestamps, load_silero_vad()
        try:
            from importlib.metadata import version

            self.version = version("silero-vad")
        except Exception:
            self.version = "unknown"

    def regions(self, x):
        got = self.stamps(self.torch.from_numpy(x), self.model, sampling_rate=RATE, threshold=VAD_THRESHOLD,
                          min_speech_duration_ms=MIN_SPEECH_MS, min_silence_duration_ms=120, return_seconds=True)
        return [(float(g["start"]), float(g["end"])) for g in got]

    def probs(self, x, lead_samples):
        """Speech probability of every complete 512 sample frame after the lead. The state is reset, run over the lead
        (outputs discarded, a trailing part frame of the lead is dropped), then over the frames one by one."""
        torch = self.torch
        self.model.reset_states()
        out = []
        with torch.no_grad():
            for i in range(0, lead_samples - VAD_FRAME + 1, VAD_FRAME):
                self.model(torch.from_numpy(x[i: i + VAD_FRAME]), RATE)
            for i in range(lead_samples, len(x) - VAD_FRAME + 1, VAD_FRAME):
                out.append(self.model(torch.from_numpy(x[i: i + VAD_FRAME]), RATE).item())
        return np.asarray(out, dtype=np.float32)


class Backends:
    """The VAD and the tagger, loaded on first use. Tests pass their own."""

    def __init__(self, vad=None, tagger=None):
        self._vad, self._tagger, self.tagger_error = vad, tagger, ""

    @property
    def vad(self):
        if self._vad is None:
            self._vad = SileroVAD()
        return self._vad

    @property
    def tagger(self):
        if self._tagger is None and not self.tagger_error:
            if not (YAMNET_MODEL and YAMNET_CLASSES and os.path.exists(YAMNET_MODEL) and os.path.exists(YAMNET_CLASSES)):
                self.tagger_error = "no YAMNet model configured"
            else:
                try:
                    self._tagger = YamnetTagger(YAMNET_MODEL, YAMNET_CLASSES)
                except Exception as e:  # labels are optional: never fail the chunk because of them
                    self.tagger_error = f"{type(e).__name__}: {e}"
                    log(f"tagger unavailable: {self.tagger_error}")
        return self._tagger


def analyse(x, backends):
    """The reply for one chunk's samples."""
    regions = [(a, b) for a, b in backends.vad.regions(x) if b > a]
    labels = backends.tagger.tag(x) if backends.tagger is not None and len(x) else []
    return {
        "duration_ms": int(round(len(x) * 1000 / RATE)),
        "speech": [{"start_ms": int(round(a * 1000)), "end_ms": int(round(b * 1000))} for a, b in regions],
        "speech_ms": int(round(sum(b - a for a, b in regions) * 1000)),
        "labels": labels,
        "snr_db": snr_db(x, regions),
    }


class BadRequest(ValueError):
    """The request is wrong (a 400), as opposed to a model failing (a 500)."""


def b64_bytes(a):
    """base64 of round(a * 255) clipped to one byte per value."""
    return base64.b64encode(np.clip(np.rint(np.asarray(a, dtype=np.float32) * 255), 0, 255).astype(np.uint8).tobytes()).decode()


def analyse_window(x, backends, lead_ms=0, tags=True):
    """Raw evidence for one window: the Silero probability per 32 ms frame and the tagger group scores per 0.96 s frame.
    The first lead_ms of x is context only: the models are warmed on it and no frames are returned for it."""
    lead = lead_ms * RATE // 1000
    if lead_ms < 0 or lead > len(x):
        raise BadRequest(f"lead_ms {lead_ms} is longer than the audio ({len(x) * 1000 // RATE} ms)")
    n_vad = (len(x) - lead) // VAD_FRAME
    probs = np.asarray(backends.vad.probs(x, lead), dtype=np.float32) if n_vad else np.zeros(0, dtype=np.float32)
    if len(probs) != n_vad:
        raise RuntimeError(f"the VAD returned {len(probs)} frames, expected {n_vad}")
    out = {
        "duration_ms": int(round((len(x) - lead) * 1000 / RATE)),
        "lead_ms": lead_ms,
        "vad": {"model": "silero", "version": str(getattr(backends.vad, "version", "unknown")), "frame_ms": VAD_FRAME * 1000 // RATE,
                "n": n_vad, "probs": b64_bytes(probs)},
        "tags": None,
    }
    tagger = backends.tagger if tags else None
    if tagger is not None:
        n_tag = (len(x) - lead) // TAG_FRAME
        scores = np.asarray(tagger.frames(x, lead), dtype=np.float32) if n_tag else np.zeros((0, len(GROUPS)), dtype=np.float32)
        if scores.shape != (n_tag, len(GROUPS)):
            raise RuntimeError(f"the tagger returned {scores.shape}, expected {(n_tag, len(GROUPS))}")
        out["tags"] = {"model": "yamnet", "version": str(getattr(tagger, "version", "unknown")), "frame_ms": TAG_FRAME * 1000 // RATE,
                       "groups": [g for g, _ in GROUPS], "n": n_tag, "scores": b64_bytes(scores)}
    return out


# ---- HTTP -----------------------------------------------------------------------------------------------------
def parse_form(ctype, body):
    """(file bytes or None, {field name: text}) from a multipart body."""
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
    data, fields = None, {}
    for part in msg.iter_parts():
        if part.get_filename() is not None:
            if data is None:
                data = part.get_payload(decode=True) or b""
        else:
            name = part.get_param("name", header="content-disposition")
            if name:
                fields[name] = (part.get_payload(decode=True) or b"").decode("utf-8", "replace").strip()
    return data, fields


def parse_multipart(ctype, body):
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
    for part in msg.iter_parts():
        if part.get_filename() is not None:
            return part.get_payload(decode=True) or b""
    return None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    backends = Backends()

    def send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        b = self.backends
        self.send(200, {"status": "ok", "vad": "silero", "labels": bool(YAMNET_MODEL) and not b.tagger_error, "tagger_error": b.tagger_error,
                         "analyse": True})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        path = self.path.split("?")[0].rstrip("/")
        if path == "/v1/analyse":
            return self.post_analyse(body)
        if path != "/v1/preprocess":
            return self.send(404, {"error": "not found"})
        t0 = time.time()
        try:
            data = parse_multipart(self.headers.get("Content-Type", ""), body)
            if data is None:
                return self.send(400, {"error": "missing file"})
            x = read_wav(data)
        except Exception as e:
            return self.send(400, {"error": f"cannot read audio: {e}"})
        try:
            out = analyse(x, self.backends)
        except Exception as e:
            log(f"analysis failed: {type(e).__name__}: {e}")
            return self.send(500, {"error": f"{type(e).__name__}: {e}"})
        log(f"/v1/preprocess {out['duration_ms']} ms speech={out['speech_ms']} snr={out['snr_db']} {time.time() - t0:.2f}s")
        self.send(200, out)

    def post_analyse(self, body):
        t0 = time.time()
        try:
            data, fields = parse_form(self.headers.get("Content-Type", ""), body)
            if data is None:
                return self.send(400, {"error": "missing file"})
            x = read_wav(data)
        except Exception as e:
            return self.send(400, {"error": f"cannot read audio: {e}"})
        try:
            lead_ms = int(fields.get("lead_ms", "0") or 0)
        except ValueError:
            return self.send(400, {"error": "lead_ms must be an integer"})
        tags = fields.get("tags", "1") or "1"
        if tags not in ("0", "1"):
            return self.send(400, {"error": 'tags must be "0" or "1"'})
        try:
            out = analyse_window(x, self.backends, lead_ms, tags == "1")
        except BadRequest as e:
            return self.send(400, {"error": str(e)})
        except Exception as e:
            log(f"analysis failed: {type(e).__name__}: {e}")
            return self.send(500, {"error": f"{type(e).__name__}: {e}"})
        log(f"/v1/analyse {out['duration_ms']} ms lead={lead_ms} vad={out['vad']['n']} tags={out['tags'] and out['tags']['n']} {time.time() - t0:.2f}s")
        self.send(200, out)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    log(f"preprocess :{PORT} vad=silero tagger={'yamnet' if YAMNET_MODEL else 'off'}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()

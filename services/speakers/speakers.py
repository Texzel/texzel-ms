#!/usr/bin/env python3
"""speakers: who spoke when, for the router's POST /v1/speakers (llama-swap model "speakers").

    POST /v1/speakers   multipart: file (any audio ffmpeg or PyAV reads) + optional form fields speaker_model,
                        start and end (seconds: only that stretch is decoded and diarized, the turns stay on the
                        recording's own timeline) and embeddings=1 (adds the voice print of each speaker)
                        -> {"turns": [{"start": s, "end": s, "speaker": "SPEAKER_00"}], "count": 2,
                            "duration": 12.0, "seconds": 1.4}
                           with a window also "start" and "end", with embeddings=1 also
                           "embeddings": {"SPEAKER_00": [256 floats]} (labels are local to one request)
    GET  /health        {"status": "ok", "model": ..., "token": true|false, "loaded": true|false}

Pyannote only: it takes the whole recording and clusters it, so the labels stay the same from the first minute to
the last. Jobs run one at a time (a lock): pyannote uses a good part of the 12 GB card, and three at once ran out
of VRAM on the reference box. 400 for a missing token or audio that cannot be read, 500 with the reason when the
pipeline fails.

The Hugging Face token (the speaker models are gated) comes from the environment (HF_TOKEN) or from the line
HF_TOKEN=... of the env file (SPEAKERS_ENV_FILE, default speakers.env next to this file). The file is read, never
sourced, and the token is never logged or returned.
"""
import json
import os
import sys
import tempfile
import threading
import time
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

RATE = 16000
HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8097
DEFAULT_MODEL = os.environ.get("SPEAKER_MODEL", "pyannote/speaker-diarization-community-1")
DEVICE = os.environ.get("SPEAKER_DEVICE", "cuda")
EMBEDDING_BATCH = int(os.environ.get("SPEAKER_EMBEDDING_BATCH", "0"))   # 0 keeps the pipeline's own value
ENV_FILE = os.environ.get("SPEAKERS_ENV_FILE", os.path.join(HERE, "speakers.env"))

_pipelines = {}
_gate = threading.Lock()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def token():
    """HF_TOKEN from the environment, else from the env file; "" when there is none."""
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if t:
        return t
    try:
        with open(ENV_FILE, encoding="utf-8") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k == "HF_TOKEN" and v.strip().strip("'\""):
                    return v.strip().strip("'\"")
    except OSError:
        pass
    return ""


def decode(path, start=None, end=None):
    """Any audio or video file to 16 kHz mono float32 (PyAV). With `start` and `end` (seconds) only that stretch is decoded: the
    file is sought to `start` and read until `end`, so a window of a two hour recording does not decode the other hours."""
    import av
    parts, first, stopped = [], None, False
    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError("no audio stream")
        stream = container.streams.audio[0]
        if start:
            container.seek(int(start * av.time_base), any_frame=False)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else None
            if end is not None and t is not None and t >= end:
                stopped = True
                break
            if first is None:
                first = t or 0.0   # where the first frame kept begins: a seek lands before `start`
            for out in resampler.resample(frame):
                parts.append(out.to_ndarray().reshape(-1))
        if not stopped:
            for out in resampler.resample(None) or []:
                parts.append(out.to_ndarray().reshape(-1))
    audio = np.concatenate(parts).astype(np.float32) / 32768.0 if parts else np.zeros(0, dtype=np.float32)
    if start is not None or end is not None:
        a = int(round(((start or 0.0) - (first or 0.0)) * RATE)) if start else 0
        audio = audio[max(0, a):max(0, a) + int(round((end - (start or 0.0)) * RATE))] if end is not None else audio[max(0, a):]
    return audio


def pipeline_for(model_id, cpu=False):
    """Load and cache a pyannote pipeline. `cpu` gives its own copy that never touches the card (the last rung of the router's
    out of memory ladder)."""
    key = (model_id, "cpu") if cpu else model_id
    if key in _pipelines:
        return _pipelines[key]
    from pyannote.audio import Pipeline
    import torch
    tok = token()
    try:
        pipe = Pipeline.from_pretrained(model_id, token=tok)            # pyannote.audio 4.x
    except TypeError:
        pipe = Pipeline.from_pretrained(model_id, use_auth_token=tok)   # pyannote.audio 3.x
    if pipe is None:
        raise RuntimeError(f"could not load speaker pipeline {model_id!r} (check the token and the gated terms)")
    if DEVICE in ("cuda", "xpu") and not cpu:   # xpu: Intel GPUs (the sycl backend's PyTorch wheels); ROCm wheels use "cuda"
        try:
            pipe.to(torch.device(DEVICE))
        except Exception:
            pass
    if EMBEDDING_BATCH and hasattr(pipe, "embedding_batch_size"):
        pipe.embedding_batch_size = EMBEDDING_BATCH
    _pipelines[key] = pipe
    return pipe


def release_gpu():
    """Hand the allocator's cached blocks back to the card after a job (pyannote 4.x's embedding stage reserves much more than
    it holds). Does nothing without torch loaded or without a GPU device."""
    torch = sys.modules.get("torch")
    if DEVICE == "cuda" and torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif DEVICE == "xpu" and torch is not None and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()


def waveform(audio):
    """The (1, n) tensor pyannote takes."""
    import torch
    return torch.from_numpy(audio).unsqueeze(0)


def annotation(result):
    """pyannote 3.x returns an Annotation, 4.x community-1 a DiarizeOutput holding it in .speaker_diarization."""
    if hasattr(result, "itertracks"):
        return result
    for attr in ("speaker_diarization", "diarization", "annotation"):
        ann = getattr(result, attr, None)
        if ann is not None and hasattr(ann, "itertracks"):
            return ann
    raise RuntimeError(f"unexpected speaker pipeline output type: {type(result).__name__}")


def embeddings_of(result, ann):
    """{"SPEAKER_00": [256 floats]}: the voice print pyannote 4 keeps for each speaker (`speaker_embeddings`, one row per label of
    the annotation, in `labels()` order). {} when the pipeline gives none (3.x without return_embeddings) or the rows do not line up."""
    rows = getattr(result, "speaker_embeddings", None)
    labels = list(ann.labels()) if hasattr(ann, "labels") else []
    if rows is None or len(rows) != len(labels):
        return {}
    return {str(lab): [round(float(x), 4) for x in row] for lab, row in zip(labels, rows)}


def turns_of(audio, model_id, offset=0.0, with_embeddings=False, batch=0, cpu=False):
    """(turns, embeddings) for `audio`; turn times are seconds plus `offset`, the audio's place in the recording. `batch` is the
    embedding batch size of this run (the router lowers it after an out of memory error: 8, 4, 1); `cpu` runs on the processor."""
    pipe = pipeline_for(model_id, cpu=True) if cpu else pipeline_for(model_id)
    if batch and hasattr(pipe, "embedding_batch_size"):
        pipe.embedding_batch_size = batch
    result = pipe({"waveform": waveform(audio), "sample_rate": RATE})
    ann = annotation(result)
    turns = [{"start": round(float(t.start) + offset, 3), "end": round(float(t.end) + offset, 3), "speaker": str(spk)}
             for t, _, spk in ann.itertracks(yield_label=True)]
    return sorted(turns, key=lambda x: (x["start"], x["end"])), (embeddings_of(result, ann) if with_embeddings else {})


class BadRequest(ValueError):
    pass


def seconds_field(value):
    """A start or end form field as seconds, None when it is absent; ValueError when it is not a number."""
    return float(value) if value not in (None, "") else None


def run(data, filename, model_id, start=None, end=None, with_embeddings=False, batch=0, cpu=False):
    """(status, reply) for one recording, or for the stretch start..end (seconds) of it: the turns stay on the recording's
    own timeline. `with_embeddings` adds "embeddings", the voice print of each speaker of this stretch, so a caller that
    works in windows can tell which speaker of one window is which of the next."""
    if not token():
        return 400, {"error": "speakers need HF_TOKEN (environment or the env file)"}
    if start is not None and (start < 0 or (end is not None and end <= start)):
        return 400, {"error": "start and end must be seconds with end after start"}
    suffix = os.path.splitext(filename or "")[1] or ".bin"
    tmp = tempfile.NamedTemporaryFile(prefix="speakers-", suffix=suffix, delete=False)
    try:
        tmp.write(data)
        tmp.close()
        try:
            audio = decode(tmp.name, start, end)
        except Exception as e:
            return 400, {"error": f"could not read the audio: {e}"}
        with _gate:
            t0 = time.time()
            try:
                turns, embeddings = turns_of(audio, model_id, start or 0.0, with_embeddings, **({"batch": batch} if batch else {}),
                                             **({"cpu": True} if cpu else {}))
            finally:
                release_gpu()
            seconds = round(time.time() - t0, 1)
        out = {"turns": turns, "count": len({t["speaker"] for t in turns}), "duration": round(len(audio) / RATE, 3), "seconds": seconds}
        if with_embeddings:
            out["embeddings"] = embeddings
        if start is not None:
            out["start"], out["end"] = start, round(start + len(audio) / RATE, 3)
        return 200, out
    except Exception as e:
        return 500, {"error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def parse_form(ctype, body):
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
    fields, file = {}, None
    for part in msg.iter_parts():
        data = part.get_payload(decode=True) or b""
        if part.get_filename() is not None:
            file = (part.get_filename(), data)
        else:
            fields[part.get_param("name", header="content-disposition")] = data.decode("utf-8", "replace").strip()
    return fields, file


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(200, {"status": "ok", "model": DEFAULT_MODEL, "token": bool(token()), "loaded": bool(_pipelines)})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path.split("?")[0].rstrip("/") != "/v1/speakers":
            return self.send(404, {"error": "not found"})
        try:
            fields, file = parse_form(self.headers.get("Content-Type", ""), body)
        except Exception as e:
            return self.send(400, {"error": f"cannot read the request: {e}"})
        if file is None:
            return self.send(400, {"error": "missing file"})
        t0 = time.time()
        try:
            start, end = seconds_field(fields.get("start")), seconds_field(fields.get("end"))
        except ValueError:
            return self.send(400, {"error": "start and end must be seconds"})
        if end is not None and start is None:
            start = 0.0
        try:
            batch = int(fields.get("embedding_batch") or 0)
        except ValueError:
            return self.send(400, {"error": "embedding_batch must be a whole number"})
        status, out = run(file[1], file[0], fields.get("speaker_model") or DEFAULT_MODEL, start, end,
                          fields.get("embeddings", "").lower() in ("1", "true", "yes"), batch, fields.get("device") == "cpu")
        log(f"/v1/speakers {status} {out.get('duration', '')} s of audio in {time.time() - t0:.1f}s")
        self.send(status, out)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    log(f"speakers :{PORT} model={DEFAULT_MODEL} device={DEVICE} token={'yes' if token() else 'NO'}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()

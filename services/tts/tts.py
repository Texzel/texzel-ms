#!/usr/bin/env python3
"""tts: the text to speech service of the stack (WP-V5, texzel docs/plan-voice-ask.md section 5). Standard library only.

OpenAI shape:
  POST /v1/audio/speech   JSON {model, voice, input, response_format: opus|wav|pcm, stream, device}
  GET  /v1/models         the catalog: licence, devices, speed marks, installed or not, download state
  GET  /v1/voices?model=  the voices of a model
  POST /v1/models/<id>/download   fetch the files of a model (nothing is downloaded until it is picked), check the sha256 of each
  GET  /health            `devices`: the devices each model can run on here (for the "Run on" dropdown), the card, the defaults

Two roles, one file (TTS_ROLE):
  front  llama-swap model "tts", persistent `cpu` group, never takes the card. Runs the CPU models itself. A GPU model is sent to
         llama-swap's "tts-gpu" (the `voice` group, behind gpu-guard), and only when the choice rule below allows it.
  gpu    llama-swap model "tts-gpu", in the `voice` group. Runs the GPU models. Reached only through the front.

Which model speaks (owner decision 2026-11-28), per request, logged, and told in the reply headers X-Model-Used, X-Device and
X-Fallback-Reason:
  * model "auto" (or none): Kokoro 82M on the GPU when the card has 8 GB or more, the voice lease is held, no busy hook of the
    overlay says the card is in use, and the free VRAM covers it. Otherwise Piper lessac on the CPU.
  * a named GPU only model that cannot run now (lease refused, render, no room, the GPU service failed): the same fallback to Piper.
  * device "cpu" for a model that cannot run on the CPU is a 400 (Kokoro is 3.5 times slower than real time on this processor).

A warm engine per voice (2026-11-28). The service used to start `crispasr` for every sentence and load the model each time (Kokoro 2.2 s
for a short sentence). Now each loaded model has one long lived `crispasr --server` child (`Worker`), and a sentence is one HTTP call to
its native /v1/audio/speech. The child lives and dies with this process (PR_SET_PDEATHSIG and a SIGTERM handler), so when llama-swap
unloads `tts-gpu` with the voice group at the end of a lease, the model leaves the card. A child that nobody used for TTS_WORKER_IDLE_S
(600) seconds is stopped. If the server mode cannot start, the old one shot command is used.

AI marking (owner decision 2026-11-28): every reply of every engine says it is AI made. Headers `X-AI-Generated: 1` and `X-AI-Voice-Model`
(model and voice), and a tag inside the audio: a WAV LIST/INFO chunk, an Ogg Opus comment. Raw PCM has no container, so it has the headers only.

Piper's spoken AI notice: a request option `spoken_notice`, off by default. By default Piper runs with the marking responsibility accepted
and no notice (`--no-spoken-disclaimer --accept-marking-responsibility`, or `spoken_disclaimer: false` on its server). `spoken_notice: true`
or `"first"` lets Piper speak its notice for that one request, once, before the first sentence only. Texzel sends `"first"` on the first
reply of a voice session and nothing on the others.
"""

import itertools
import json
import os
import queue
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.request
import wave
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG_FILE = Path(os.environ.get("TTS_CATALOG") or HERE / "tts-catalog.toml")
MODELS_DIR = Path(os.environ.get("TTS_MODELS") or ROOT / "models" / "tts")
CRISPASR = os.environ.get("CRISPASR_BIN", "crispasr")
FFMPEG = os.environ.get("TTS_FFMPEG", "ffmpeg")
SWAP = os.environ.get("SWAP_URL", "http://127.0.0.1:8090")
ROLE = os.environ.get("TTS_ROLE", "front")
GPU_MODEL = os.environ.get("TTS_GPU_MODEL", "tts-gpu")   # the llama-swap id of the gpu role
MARGIN_MB = int(os.environ.get("TTS_GPU_MARGIN_MB", "800"))
MAX_TEXT = 4000
WORKER_IDLE_S = float(os.environ.get("TTS_WORKER_IDLE_S", "600"))
WORKER_START_S = float(os.environ.get("TTS_WORKER_START_S", "180"))
GENERATOR = "Texzel TTS"
FORMATS = ("opus", "wav", "pcm")
SENTENCE = re.compile(r"(?<=[.!?।。？！…])\s+")
_download = {}   # model id -> {"state": "running"|"done"|"failed", "error": str}
_download_lock = threading.Lock()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} tts {msg}", file=sys.stderr, flush=True)


# ---- the catalog -----------------------------------------------------------------------------------------------------------
def load_catalog(path=None):
    with open(path or CATALOG_FILE, "rb") as f:
        data = tomllib.load(f)
    return data.get("defaults", {}), data.get("models", {})


DEFAULTS, MODELS = load_catalog()


def model_dir(mid):
    return MODELS_DIR / mid


def installed(mid):
    cfg = MODELS.get(mid)
    if not cfg or cfg.get("excluded"):
        return False
    d = model_dir(mid)
    return all((d / f["name"]).is_file() and (d / f["name"]).stat().st_size > 0 for f in cfg.get("files", [])) and (d / ".verified").is_file()


def can_download(mid):
    """(ok, reason). A model can be fetched only when every file has a url and a sha256 to check it against."""
    cfg = MODELS.get(mid)
    if not cfg:
        return False, "unknown model"
    if cfg.get("excluded"):
        return False, "excluded: " + cfg.get("description", "")
    missing = [f["name"] for f in cfg.get("files", []) if not f.get("sha256") or not f.get("url")]
    if missing:
        return False, f"hash pending for {', '.join(missing)}: the catalog has no url or sha256 for it yet"
    return True, ""


def licence(cfg):
    """The line the picker shows. A model that is not licensed for commercial use is "Personal use only", never a default."""
    mark = {"yes": "", "no": "Personal use only", "check": "Check the licence before commercial use"}[cfg.get("commercial", "check")]
    return {"code": cfg.get("code_license", ""), "weights": cfg.get("weights_license", ""), "commercial": cfg.get("commercial", "check"), "note": mark}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_file(url, dest, opener=urllib.request.urlopen):
    with opener(urllib.request.Request(url, headers={"User-Agent": "model-stack-tts"}), timeout=60) as r, open(dest, "wb") as out:
        shutil.copyfileobj(r, out, 1 << 20)


def download(mid, fetch=fetch_file):
    """Fetch every file of a model, check each sha256, and only then mark the folder verified. A wrong hash deletes the file and
    raises ValueError: a file that does not match the catalog is never used."""
    ok, why = can_download(mid)
    if not ok:
        raise ValueError(why)
    d = model_dir(mid)
    d.mkdir(parents=True, exist_ok=True)
    (d / ".verified").unlink(missing_ok=True)
    for f in MODELS[mid]["files"]:
        dest = d / f["name"]
        if dest.is_file() and sha256_of(dest) == f["sha256"]:
            continue
        part = d / (f["name"] + ".part")
        fetch(f["url"], part)
        got = sha256_of(part)
        if got != f["sha256"]:
            part.unlink(missing_ok=True)
            raise ValueError(f"{f['name']}: sha256 {got} does not match the catalog ({f['sha256']}); the file was deleted")
        part.replace(dest)
    (d / ".verified").write_text("ok\n")
    log(f"downloaded {mid}")


def start_download(mid, fetch=fetch_file):
    ok, why = can_download(mid)
    if not ok:
        raise ValueError(why)
    with _download_lock:
        if _download.get(mid, {}).get("state") == "running":
            return
        _download[mid] = {"state": "running", "error": ""}

    def run():
        try:
            download(mid, fetch)
            state = {"state": "done", "error": ""}
        except Exception as e:
            log(f"download of {mid} failed: {e}")
            state = {"state": "failed", "error": str(e)}
        with _download_lock:
            _download[mid] = state
    threading.Thread(target=run, daemon=True).start()


# ---- hardware and the choice of a model -------------------------------------------------------------------------------------
def card_mb(which):
    """Total or free MiB of the first card (scripts/gpu.py, the backend of settings.toml), None with no card."""
    mod = helper("gpu")
    try:
        return (mod.total_mb() if which == "total" else mod.free_mb()) if mod else None
    except Exception:
        return None


def helper(name):
    """A module of ../../scripts (gpu, gpu_lease, overlay), None when it is not there."""
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.append(scripts)
    try:
        return __import__(name)
    except ImportError:
        return None


def render_busy():
    """'<what> holds the card (<why>)' when a busy hook of the overlay answers (scripts/overlay.py), else None."""
    mod = helper("overlay")
    try:
        hit = mod.busy(SWAP) if mod else None
    except Exception:
        return None
    return f"{hit[0]} holds the card ({hit[1]})" if hit else None


def voice_lease_held():
    """True when a voice conversation holds the GPU lease (scripts/gpu_lease.py, the registry the router keeps)."""
    mod = helper("gpu_lease")
    try:
        return bool(mod and mod.held("voice"))
    except Exception:
        return False


class World:
    """What the choice rule reads. A test replaces the whole object."""
    gpu_total = staticmethod(lambda: card_mb("total"))
    gpu_free = staticmethod(lambda: card_mb("free"))
    render_busy = staticmethod(render_busy)
    lease = staticmethod(voice_lease_held)


def gpu_refusal(mid, world=World):
    """None when a GPU model may run now, else the plain reason it may not."""
    total = world.gpu_total()
    if total is None:
        return "no GPU"
    if total < DEFAULTS.get("min_gpu_mb", 8192) - 400:   # an "8 GB" card reports about 8,000 MiB: the 400 is the driver's share
        return f"the GPU has {total} MiB, under {DEFAULTS.get('min_gpu_mb', 8192)}"
    busy = world.render_busy()
    if busy:
        return busy
    if not world.lease():
        return "no voice lease is held"
    need = MODELS[mid].get("vram_mb", 0) + MARGIN_MB
    free = world.gpu_free()
    if free is not None and free < need:
        return f"only {free} MiB free, need {need}"
    return None


class Choice:
    def __init__(self, model, device, reason="", fallback=""):
        self.model, self.device, self.reason, self.fallback = model, device, reason, fallback
        self.voice = ""   # the voice that spoke, set by render() for the AI marking


class BadRequest(ValueError):
    pass


def choose(model, device="auto", world=World):
    """Which model speaks and where, for one request. Raises BadRequest for an unknown or impossible ask."""
    if device not in ("auto", "cpu", "gpu"):
        raise BadRequest("device must be auto, cpu or gpu")
    asked = model if model and model != "auto" else ""
    mid = asked or DEFAULTS["gpu"]
    if mid not in MODELS or MODELS[mid].get("excluded"):
        raise BadRequest(f"unknown or excluded model {mid!r}; GET /v1/models lists them")
    devices = MODELS[mid]["devices"]
    if device != "auto" and device not in devices:
        raise BadRequest(f"{mid} cannot run on the {device} (it runs on: {', '.join(devices)})")
    want = device if device != "auto" else ("gpu" if "gpu" in devices else "cpu")
    if want == "cpu":
        return Choice(mid, "cpu", "cpu asked" if device == "cpu" else "cpu model")
    why = gpu_refusal(mid, world)
    if why is None:
        return Choice(mid, "gpu", "gpu asked" if device == "gpu" else "gpu model and the card has room")
    fallback = DEFAULTS["cpu"]
    if device == "gpu" and asked:   # the caller insisted on the card: say no instead of a different voice
        raise BadRequest(f"{mid} cannot run on the GPU now: {why}")
    return Choice(fallback, "cpu", f"fallback from {mid}", fallback=why)


# ---- audio ----------------------------------------------------------------------------------------------------------------
def read_wav(path):
    """(int16 mono PCM bytes, sample rate) of a WAV file with 16 bit PCM or 32 bit float samples."""
    data = Path(path).read_bytes()
    try:
        with wave.open(str(path)) as w:
            rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.readframes(w.getnframes())
        if width != 2:
            raise wave.Error("not 16 bit")
        pcm = frames
    except wave.Error:   # 32 bit float WAV (format 3): the wave module cannot read it
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise ValueError("the engine did not write a WAV file")
        pos, fmt, rate, ch, raw = 12, None, 0, 1, b""
        while pos + 8 <= len(data):
            tag, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
            body = data[pos + 8:pos + 8 + size]
            if tag == b"fmt ":
                fmt, ch, rate = struct.unpack("<HHI", body[:8])
            elif tag == b"data":
                raw = body
            pos += 8 + size + (size & 1)
        if fmt != 3:
            raise ValueError(f"unsupported WAV format {fmt}")
        floats = struct.unpack(f"<{len(raw) // 4}f", raw[:len(raw) // 4 * 4])
        pcm = struct.pack(f"<{len(floats)}h", *(max(-32768, min(32767, int(x * 32767))) for x in floats))
    if ch > 1:
        pcm = b"".join(pcm[i:i + 2] for i in range(0, len(pcm), 2 * ch))
    return pcm, rate


def ai_tags(model, voice=""):
    """The AI marking of one reply (owner decision 2026-11-28): the text that goes into the audio file and the headers. The same for
    every engine. WAV: a LIST/INFO chunk (ISFT, ICMT, IGNR). Ogg Opus: comments AI_GENERATED, GENERATOR, VOICE_MODEL, COMMENT."""
    who = f"{model}" + (f", voice {voice}" if voice else "")
    return {"ISFT": f"{GENERATOR} (AI-generated audio)", "ICMT": f"AI-generated speech. Voice model: {who}.", "IGNR": "AI-generated"}


def opus_tags(model, voice=""):
    return {"AI_GENERATED": "true", "GENERATOR": GENERATOR, "VOICE_MODEL": model, "COMMENT": ai_tags(model, voice)["ICMT"]}


def ai_headers(model, voice=""):
    h = {"X-AI-Generated": "1", "X-AI-Voice-Model": model}
    if voice:
        h["X-AI-Voice"] = voice
    return h


def wav_of(pcm, rate, tags=None):
    """A mono 16 bit WAV file. `tags` (ai_tags) are written as a LIST/INFO chunk after the data."""
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    data = buf.getvalue()
    if tags:
        body = b"INFO"
        for key, text in tags.items():
            raw = text.encode("utf-8") + b"\0"
            body += key.encode("ascii") + struct.pack("<I", len(raw)) + raw + (b"\0" if len(raw) & 1 else b"")
        data += b"LIST" + struct.pack("<I", len(body)) + body
        data = data[:4] + struct.pack("<I", len(data) - 8) + data[8:]
    return data


def sentences(text):
    parts = [p.strip() for p in SENTENCE.split(text.strip()) if p.strip()]
    return parts or [text.strip()]


# ---- adapters: one function per engine, (cfg, folder, text, voice, device) -> (pcm, rate) ------------------------------------
def engine_args(cfg, folder):
    """The flags that load a CrispASR model: backend, main file, licence tag, companion files by flag (the codec of Qwen3-TTS and
    OmniVoice). Shared by the warm server and the one shot command."""
    files = cfg["files"]
    args = ["--backend", cfg["backend"], "-m", str(folder / files[0]["name"])]
    if cfg.get("accept_license"):   # a restricted model (OmniVoice): the operator states that the model's terms are followed
        args += ["--accept-license", cfg["accept_license"]]
    for f in files[1:]:
        if f.get("flag"):
            args += [f["flag"], str(folder / f["name"])]
    return args


def voice_choice(cfg, folder, voice):
    """(voice pack file or None, voice name for a request or ""). A voice that is a file of the model (Kokoro) is loaded with the
    process; a name (Qwen3-TTS speaker) goes with each request. Piper has one voice and takes none."""
    voice_file = next((folder / f["name"] for f in cfg["files"][1:] if not f.get("flag") and voice and voice in f["name"]), None)
    if voice_file:
        return voice_file, ""
    if voice and voice != "default" and cfg.get("backend") != "piper":
        return None, voice
    return None, ""


def marking_flags(cfg, notice):
    """Piper only: the owner accepts the marking duty and the spoken notice is off, unless this request asked for it."""
    if cfg.get("backend") != "piper":
        return []
    return ["--accept-marking-responsibility"] + ([] if notice else ["--no-spoken-disclaimer"])


# ---- the warm engine: one `crispasr --server` per loaded model --------------------------------------------------------------
class WorkerError(RuntimeError):
    pass


def die_with_parent():
    """In the child, before exec: SIGTERM when this process dies, even by SIGKILL, so no model is left on the card."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG
    except Exception:
        pass


_keeper, _keeper_lock = queue.Queue(), threading.Lock()


def run_in_keeper(fn):
    """Run `fn` on one long lived thread and return its result. PR_SET_PDEATHSIG fires when the *thread* that started a child ends,
    and a request thread ends after its reply, so a child must be started from a thread that lives as long as the process."""
    def loop():
        while True:
            f, box, done = _keeper.get()
            try:
                box["ok"] = f()
            except BaseException as e:   # handed back to the caller
                box["err"] = e
            done.set()
    with _keeper_lock:
        if not any(t.name == "tts-keeper" for t in threading.enumerate()):
            threading.Thread(target=loop, name="tts-keeper", daemon=True).start()
    box, done = {}, threading.Event()
    _keeper.put((fn, box, done))
    done.wait()
    if "err" in box:
        raise box["err"]
    return box["ok"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url, payload=None, timeout=300):
    """(status, body bytes) of one call; GET without a payload."""
    req = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if payload is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class Worker:
    """One warm `crispasr --server` child for one model on one device. Calls to it are made one at a time."""

    def __init__(self, key, cmd, env, spawn=subprocess.Popen, call=http_json, clock=time.monotonic):
        self.key, self.cmd, self.env, self._spawn, self._call, self._clock = key, cmd, env, spawn, call, clock
        self.port, self.proc, self.last_used, self.lock = 0, None, clock(), threading.Lock()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout=WORKER_START_S):
        self.port = free_port()
        cmd = [*self.cmd, "--server", "--host", "127.0.0.1", "--port", str(self.port)]
        try:
            self.proc = run_in_keeper(lambda: self._spawn(cmd, env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                                          stderr=sys.stderr, preexec_fn=die_with_parent, start_new_session=True))
        except OSError as e:
            raise WorkerError(f"cannot start {cmd[0]}: {e}") from e
        end = self._clock() + timeout
        while self._clock() < end:
            if self.proc.poll() is not None:
                raise WorkerError(f"crispasr server exited {self.proc.returncode} while loading {self.key[0]}")
            try:
                if self._call(f"{self.url}/health", None, 2)[0] == 200:
                    log(f"worker {self.key[0]} on the {self.key[1]} is up on :{self.port}")
                    return self
            except OSError:
                pass
            time.sleep(0.1)
        self.stop()
        raise WorkerError(f"crispasr server for {self.key[0]} did not answer in {timeout:g} s")

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def speak(self, payload, timeout=300):
        """The WAV bytes of one request. Raises WorkerError on any failure (the child is then dropped by the registry)."""
        with self.lock:
            self.last_used = self._clock()
            try:
                status, body = self._call(f"{self.url}/v1/audio/speech", {**payload, "response_format": "wav"}, timeout)
            except OSError as e:
                raise WorkerError(f"{type(e).__name__}: {e}") from e
            self.last_used = self._clock()
        if status != 200:
            raise WorkerError(f"crispasr server answered {status}: {body[:200]!r}")
        return body

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)


_workers = {}   # (model id, device, voice pack) -> Worker
_workers_lock = threading.RLock()


def worker_for(key, build):
    """The warm worker of `key`, started when it is not there. Another voice of the same device is stopped first: one model per
    device is resident (the card stays as small as the lease promised)."""
    with _workers_lock:
        w = _workers.get(key)
        if w is not None and w.alive():
            return w
        _workers.pop(key, None)
        for k in [k for k in _workers if k[1] == key[1]]:
            _workers.pop(k).stop()
        w = build().start()
        _workers[key] = w
        return w


def drop_worker(key):
    with _workers_lock:
        w = _workers.pop(key, None)
    if w:
        w.stop()


def stop_workers():
    with _workers_lock:
        ws = list(_workers.values())
        _workers.clear()
    for w in ws:
        w.stop()


def reap_idle(now=None, idle_s=None):
    """Stop the workers nobody used for `idle_s` seconds. Returns the keys stopped."""
    idle_s = WORKER_IDLE_S if idle_s is None else idle_s
    gone = []
    with _workers_lock:
        for k, w in list(_workers.items()):
            if not w.alive() or (idle_s > 0 and (now or time.monotonic()) - w.last_used > idle_s):
                _workers.pop(k)
                gone.append((k, w))
    for k, w in gone:
        log(f"worker {k[0]} stopped (idle or gone)")
        w.stop()
    return [k for k, _ in gone]


def crispasr_adapter(cfg, folder, text, voice, device, run=subprocess.run, notice=False, mid="", spawn=subprocess.Popen, call=http_json):
    """Speak `text` with CrispASR. First choice: the warm server child of this model (`Worker`), one HTTP call to its
    /v1/audio/speech. Last choice, when the server cannot start or fails: the one shot command
    `crispasr --backend X -m model.gguf --tts TEXT --tts-output out.wav [--voice V]` (the way it ran until 2026-11-28).
    The CUDA build uses the card when it can: the CPU is forced with CUDA_VISIBLE_DEVICES empty. Flags follow docs/tts.md of
    CrispASR; run on the box 2026-11-28 (see docs/TTS.md)."""
    voice_file, req_voice = voice_choice(cfg, folder, voice)
    env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": ""} if device == "cpu" else {})}
    key = (mid or cfg["backend"], device, str(voice_file or ""))
    if os.environ.get("TTS_WARM", "1") != "0":
        serve = [CRISPASR, *engine_args(cfg, folder)] + (["--voice", str(voice_file)] if voice_file else []) + (["--accept-marking-responsibility"] if cfg.get("backend") == "piper" else [])
        try:
            w = worker_for(key, lambda: Worker(key, serve, env, spawn=spawn, call=call))
            payload = {"input": text, "model": key[0], **({"voice": req_voice} if req_voice else {}), "spoken_disclaimer": bool(notice)}
            return read_wav_bytes(w.speak(payload))
        except WorkerError as e:
            log(f"warm engine for {key[0]} failed, one shot command instead: {e}")
            drop_worker(key)
    out = Path(tempfile.mkdtemp(prefix="tts-")) / "out.wav"
    cmd = [CRISPASR, *engine_args(cfg, folder), "--tts", text, "--tts-output", str(out), *marking_flags(cfg, notice)]
    if voice_file:
        cmd += ["--voice", str(voice_file)]
    elif req_voice:
        cmd += ["--voice", req_voice]
    try:
        got = run(cmd, capture_output=True, text=True, timeout=300, env=env)
        if got.returncode != 0 or not out.is_file():
            raise RuntimeError(f"crispasr exited {got.returncode}: {(got.stderr or '')[-300:]}")
        return read_wav(out)
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)


def read_wav_bytes(data):
    d = Path(tempfile.mkdtemp(prefix="tts-"))
    try:
        (d / "r.wav").write_bytes(data)
        return read_wav(d / "r.wav")
    finally:
        shutil.rmtree(d, ignore_errors=True)


_vits = {}


_kitten = {}


def kitten_adapter(cfg, folder, text, voice, device, **_):
    """Kitten TTS 0.8 nano through onnxruntime on the processor (services/tts/kitten.py). The session is kept between sentences."""
    import kitten
    if str(folder) not in _kitten:
        names = [f["name"] for f in cfg["files"]]
        _kitten[str(folder)] = kitten.Kitten(folder, next(n for n in names if n.endswith(".onnx")), next(n for n in names if n.endswith(".npz")),
                                             next(n for n in names if n.endswith(".json")))
    return _kitten[str(folder)].speak(text, voice or cfg.get("default_voice", "Bella"))


def transformers_adapter(cfg, folder, text, voice, device, **_):
    """A Hugging Face VITS model (MMS-TTS) on the processor, from the verified folder. Needs `transformers` and `torch` in the venv."""
    import torch
    from transformers import AutoTokenizer, VitsModel
    if str(folder) not in _vits:
        _vits[str(folder)] = (VitsModel.from_pretrained(str(folder)), AutoTokenizer.from_pretrained(str(folder)))
    model, tok = _vits[str(folder)]
    with torch.no_grad():
        wave_out = model(**tok(text, return_tensors="pt")).waveform[0]
    pcm = (wave_out.clamp(-1, 1) * 32767).short().numpy().tobytes()
    return pcm, int(model.config.sampling_rate)


ADAPTERS = {"crispasr": crispasr_adapter, "transformers": transformers_adapter, "onnx-kitten": kitten_adapter}


def synthesise(mid, text, voice, device, notice=False):
    cfg = MODELS[mid]
    if not installed(mid):
        raise BadRequest(f"{mid} is not downloaded; POST /v1/models/{mid}/download first")
    voice = voice or cfg.get("default_voice", "")
    if voice and cfg.get("voices") and voice not in cfg["voices"]:
        raise BadRequest(f"{mid} has no voice {voice!r}; it has: {', '.join(cfg['voices'])}")
    extra = {"notice": notice, "mid": mid} if cfg["engine"] == "crispasr" else {}
    return ADAPTERS[cfg["engine"]](cfg, model_dir(mid), text, voice, device, **extra)


def wants_notice(body):
    """The request option `spoken_notice`: True or "first" (any truthy word except off, false, no, 0) lets Piper speak its AI notice
    once, before the first sentence of this request. Absent, false or "off": no notice (the default)."""
    v = body.get("spoken_notice")
    if isinstance(v, str):
        return v.strip().lower() not in ("", "off", "false", "no", "0", "none")
    return bool(v)


# ---- encoding ---------------------------------------------------------------------------------------------------------------
def encoder_cmd(fmt, rate, tags=None):
    """The ffmpeg command for Ogg Opus. `tags` (opus_tags) become Ogg comments: the AI marking inside the file."""
    if fmt == "opus":
        meta = [x for k, v in (tags or {}).items() for x in ("-metadata", f"{k}={v}")]
        return [FFMPEG, "-loglevel", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0", *meta, "-c:a", "libopus", "-b:a", "32k",
                "-f", "ogg", "pipe:1"]
    return None


def encode_all(fmt, pcm, rate, ch=None):
    """(audio bytes, content type). With `ch` (the Choice that spoke) the AI marking goes into the file: a WAV LIST/INFO chunk or
    Ogg Opus comments. Raw PCM has no container, so it carries the headers only."""
    if fmt == "pcm":
        return pcm, "audio/L16"
    if fmt == "wav":
        return wav_of(pcm, rate, ai_tags(ch.model, ch.voice) if ch else ai_tags("unknown")), "audio/wav"
    got = subprocess.run(encoder_cmd("opus", rate, opus_tags(ch.model, ch.voice) if ch else opus_tags("unknown")), input=pcm, capture_output=True, timeout=60)
    if got.returncode != 0:
        raise RuntimeError(f"ffmpeg exited {got.returncode}: {got.stderr[-200:]!r}")
    return got.stdout, "audio/ogg"


def content_type(fmt):
    return {"pcm": "audio/L16", "wav": "audio/wav", "opus": "audio/ogg"}[fmt]


# ---- the GPU role, reached through llama-swap ---------------------------------------------------------------------------------
def gpu_speech(body, timeout=120):
    """Ask the gpu role (through llama-swap, which loads it in the voice group) for the PCM of one request. Raises on any failure."""
    req = urllib.request.Request(f"{SWAP}/upstream/{GPU_MODEL}/v1/audio/speech", data=json.dumps({**body, "response_format": "pcm", "stream": False}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), int(r.headers.get("X-Sample-Rate", "24000"))


def plan(body, world=World):
    """(text, Choice, voice) for one speech request: the choice rule, decided once per request (one turn)."""
    text = (body.get("input") or "").strip()
    if not text:
        raise BadRequest("input is empty")
    if len(text) > MAX_TEXT:
        raise BadRequest(f"input is longer than {MAX_TEXT} characters")
    ch = choose(body.get("model") or "auto", body.get("device") or "auto", world) if ROLE != "gpu" else \
        Choice(body.get("model") or DEFAULTS["gpu"], "gpu", "gpu role")
    voice = body.get("voice") or ""
    if ch.fallback:
        log(f"fallback to {ch.model} on the cpu: {ch.fallback}")
        voice = ""   # the voice of the asked model does not exist in the fallback
    return text, ch, voice


def render(text, ch, voice, body, gpu=None, notice=False):
    """(pcm, rate, Choice, voice) of `text`. A GPU model that fails (the lease went, no room, the service died) falls back to
    Piper on the CPU for this and the later sentences of the turn, with a log line, so the turn always gets a voice.
    `notice`: Piper may speak its AI notice in this call."""
    if ch.device == "gpu" and ROLE != "gpu":
        try:
            pcm, rate = (gpu or gpu_speech)({**body, "input": text, "model": ch.model, "voice": voice, "device": "gpu"})
            ch.voice = voice or MODELS[ch.model].get("default_voice", "")
            return pcm, rate, ch, voice
        except Exception as e:
            why = f"the GPU voice failed ({type(e).__name__}: {str(e)[:120]})"
            log(f"fallback to {DEFAULTS['cpu']} on the cpu: {why}")
            ch, voice = Choice(DEFAULTS["cpu"], "cpu", f"fallback from {ch.model}", fallback=why), ""
    pcm, rate = synthesise(ch.model, text, voice, ch.device, notice)
    ch.voice = voice or MODELS[ch.model].get("default_voice", "")
    return pcm, rate, ch, voice


def speak(body, world=World, gpu=None):
    """(pcm, rate, Choice) for one speech request. With the spoken notice on, the first sentence is made alone (it carries the
    notice) and the rest after it, so Piper speaks the notice once per reply, never once per sentence."""
    text, ch, voice = plan(body, world)
    notice, parts = wants_notice(body), sentences(text)
    if notice and len(parts) > 1:
        pcm, rate, ch, voice = render(parts[0], ch, voice, body, gpu, True)
        rest, rate, ch, _ = render(" ".join(parts[1:]), ch, voice, body, gpu, False)
        return pcm + rest, rate, ch
    pcm, rate, ch, _ = render(text, ch, voice, body, gpu, notice)
    return pcm, rate, ch


def speak_stream(body, world=World, gpu=None):
    """Yield (pcm, rate, Choice) one sentence at a time, so the first sentence can start while the later ones are made. Only the
    first sentence may carry the spoken notice."""
    text, ch, voice = plan(body, world)
    notice = wants_notice(body)
    for part in sentences(text):
        pcm, rate, ch, voice = render(part, ch, voice, body, gpu, notice)
        notice = False
        yield pcm, rate, ch


def info(world=World):
    """The body of GET /health and the base of GET /v1/models."""
    total = world.gpu_total()
    devices, state = {}, {}
    for mid, cfg in MODELS.items():
        if cfg.get("excluded"):
            continue
        devices[mid] = [d for d in cfg["devices"] if d == "cpu" or total is not None]
        state[mid] = {"installed": installed(mid), "can_download": can_download(mid)[0]}
    return {"status": "ok", "role": ROLE, "devices": devices, "models": state, "default": {"gpu": DEFAULTS["gpu"], "cpu": DEFAULTS["cpu"]},
            "gpu": {"total_mb": total, "free_mb": world.gpu_free() if total is not None else None, "min_for_default_mb": DEFAULTS.get("min_gpu_mb")}}


def models_listing(world=World):
    out = []
    for mid, cfg in MODELS.items():
        ok, why = can_download(mid)
        row = {"id": mid, "object": "model", "description": cfg.get("description", ""), "languages": cfg.get("languages", []), "language_mode": cfg.get("language_mode", ""),
               "voices": cfg.get("voices", []), "devices": cfg["devices"], "licence": licence(cfg), "installed": installed(mid), "excluded": bool(cfg.get("excluded")),
               "download": {"possible": ok, "reason": why, **_download.get(mid, {})}, "size_bytes": sum(f.get("size", 0) for f in cfg.get("files", [])),
               "tested": cfg.get("tested", "")}
        for k in ("cpu_rtf", "gpu_rtf", "vram_mb", "ram_mb", "intelligible"):
            if k in cfg:
                row[k] = cfg[k]
        out.append(row)
    return {"object": "list", "data": out}


# ---- HTTP -------------------------------------------------------------------------------------------------------------------
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send(self, code, body, ctype="application/json", extra=None):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        path = path.rstrip("/")
        if path == "/health":
            return self.send(200, info())
        if path == "/v1/models":
            return self.send(200, models_listing())
        if path == "/v1/voices":
            mid = dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("model", DEFAULTS["gpu"])
            if mid not in MODELS:
                return self.send(404, {"error": f"unknown model {mid!r}"})
            return self.send(200, {"model": mid, "voices": MODELS[mid].get("voices", [])})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            m = re.match(r"^/v1/models/([^/]+)/download$", path)
            if m:
                if m.group(1) not in MODELS:
                    return self.send(404, {"error": "unknown model"})
                start_download(m.group(1))
                return self.send(202, {"model": m.group(1), "state": "running"})
            if path != "/v1/audio/speech":
                return self.send(404, {"error": "not found"})
            req = json.loads(body or b"{}")
            fmt = req.get("response_format") or "opus"
            if fmt not in FORMATS:
                raise BadRequest(f"response_format must be one of {', '.join(FORMATS)}")
            if req.get("stream") and fmt != "wav":
                return self.stream(req, fmt)
            pcm, rate, ch = speak(req)
            audio, ctype = encode_all(fmt, pcm, rate, ch)
            log(f"speech {len(req.get('input', ''))} chars -> {ch.model} on the {ch.device} ({ch.reason})")
            self.send(200, audio, ctype, self.marks(ch, rate))
        except (BadRequest, json.JSONDecodeError) as e:
            self.send(400, {"error": str(e)})
        except ValueError as e:   # a download that cannot start
            self.send(409, {"error": str(e)})
        except Exception as e:
            log(f"{path} failed: {type(e).__name__}: {e}")
            self.send(500, {"error": f"{type(e).__name__}: {e}"})

    @staticmethod
    def marks(ch, rate):
        h = {"X-Model-Used": ch.model, "X-Device": ch.device, "X-Sample-Rate": rate, **ai_headers(ch.model, ch.voice)}
        if ch.fallback:
            h["X-Fallback-Reason"] = ch.fallback.encode("ascii", "replace").decode()
        return h

    def stream(self, req, fmt):
        """Chunked reply, one sentence at a time: Ogg Opus (one ffmpeg process for the whole reply) or raw PCM. The first sentence
        is made before the headers go out, so they already say which model and device speak."""
        parts = speak_stream(req)
        first = next(parts)
        pcm, rate, ch = first
        self.send_response(200)
        self.send_header("Content-Type", content_type(fmt))
        self.send_header("Transfer-Encoding", "chunked")
        for k, v in self.marks(ch, rate).items():
            self.send_header(k, str(v))
        self.end_headers()

        def chunk(data):
            if data:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
        proc = reader = None
        if fmt == "opus":
            proc = subprocess.Popen(encoder_cmd("opus", rate, opus_tags(ch.model, ch.voice)), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

            def pump():
                for block in iter(lambda: proc.stdout.read(4096), b""):
                    chunk(block)
            reader = threading.Thread(target=pump, daemon=True)
            reader.start()
        try:
            for pcm, _, ch in itertools.chain([first], parts):   # not a list: a list would make every sentence before the first is sent
                if proc:
                    proc.stdin.write(pcm)
                    proc.stdin.flush()
                else:
                    chunk(pcm)
        except Exception as e:   # the headers are out: end the reply cleanly with the sentences that were made
            log(f"stream stopped: {type(e).__name__}: {e}")
        finally:
            if proc:
                proc.stdin.close()
                reader.join(30)
                proc.wait(10)
            self.wfile.write(b"0\r\n\r\n")
        log(f"speech stream -> {ch.model} on the {ch.device}")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "hash":
        print(sha256_of(sys.argv[2]))
        raise SystemExit(0)
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8097
    log(f"tts :{port} role={ROLE} models={','.join(MODELS)}")

    def stop(*_):   # llama-swap unloads this model (the lease ended): the warm engines leave the card with it
        stop_workers()
        os._exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def reaper():
        while True:
            time.sleep(30)
            reap_idle()
    threading.Thread(target=reaper, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()

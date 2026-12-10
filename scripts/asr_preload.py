#!/usr/bin/env python3
"""asr_preload: keep the ASR group (omniasr and cohere) loaded whenever the GPU is idle, so a memo meets a warm model.

Runtime: a systemd user unit (`asr-preload`, manifest.toml), standard library only, an outside process that talks to llama-swap
like any client. llama-swap v226 has no idle hook: `hooks.on_startup.preload` loads at its start only, and the exclusive groups
unload the ASR pair whenever another stage runs (pyannote, Gemma, an outside workload). So this process polls `/running` and, once the card
has been free for a moment, asks for each ASR model's `/health` through `/upstream/<model>/health` (that loads the model and
returns when it is up).

Rules (owner decision 13: llama-swap is the scheduler, nothing preempts or claims the card on its own):
  * Idle means: every model llama-swap lists is an ASR model or one of the CPU models (`auto`, `preprocess`), all `ready`; no
    busy hook of the overlay answers (scripts/overlay.py, [hooks] busy); the router has no job in flight
    (`/upstream/auto/health` `active`, asked only when `auto` is already running, so asking never starts it); and, when no ASR
    model is loaded yet, the card holds no more than MAX_FOREIGN_MB (something outside llama-swap is using it).
  * A GPU lease (scripts/gpu_lease.py) counts as busy: nothing is preloaded while a conversation holds the card. The
    `voice` group is exclusive, so its models (`cohere-voice` and the others, not ASR_MODELS) already block the preload through
    `blocker`; when the lease ends, the voice models leave by their own ttl and the normal rule resumes.
  * Idle must hold for IDLE_GRACE_S before anything loads, so the gap between two stages of a job is never taken for idle.
  * Besides the ASR pair it loads the router and the speech map (`auto`, `preprocess`, CPU only): a memo goes through both.
  * The models load one at a time and the whole check runs again before each. A real request that arrives meanwhile finds at
    most one load in flight: llama-swap waits for that one request (a few seconds) and then gives the card to the real request.
    Nothing is retried and nothing is unloaded here, except by the nightly refresh below.
  * While idle with both models loaded, a health call every KEEPALIVE_S restarts their ttl, so the pair is not unloaded and
    reloaded every 300 s.

Setting `asr_mode` (settings.toml, read on every poll, so a change needs no restart):
  * on-demand (the default): this process does nothing. It sends no request and keeps nothing alive, so the models load on the
    first request and unload by their ttl.
  * always-on: everything above, plus a nightly refresh. At `asr_refresh_at` (default 03:30 local) the ASR pair is unloaded
    through `stack unload MODEL` (one model at a time, the call an operator makes) and the normal rule loads it again, so
    leaks and slowdown cannot build up over days. The refresh starts only when the same idle test as the preload passes (no
    busy hook, no GPU lease, no router job, no other stage on the card), and the test runs again before each
    unload. Otherwise it waits and tries again until `asr_refresh_until` (default 05:00), then skips that night and logs why.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu  # noqa: E402
import gpu_lease  # noqa: E402
import overlay  # noqa: E402
import stack_settings  # noqa: E402

SWAP = os.environ.get("LLAMA_SWAP_URL", "http://127.0.0.1:8090")
ASR_MODELS = tuple(os.environ.get("ASR_PRELOAD_MODELS", "omniasr,cohere").split(","))   # load order: omniasr serves every memo
CPU_MODELS = ("auto", "preprocess")   # the persistent group: no VRAM, never a reason to wait
# A memo goes through the router and its speech map before any ASR model: those two are loaded as well (found WP-A7: the first
# memo after another stage waited 4 s for `preprocess` with the ASR pair warm). Loading them takes no VRAM and blocks no other group.
WARM_MODELS = ASR_MODELS + CPU_MODELS
ROUTER = "auto"
POLL_S = float(os.environ.get("ASR_PRELOAD_POLL_S", "2"))
IDLE_GRACE_S = float(os.environ.get("ASR_PRELOAD_GRACE_S", "4"))
KEEPALIVE_S = float(os.environ.get("ASR_PRELOAD_KEEPALIVE_S", "120"))
MAX_FOREIGN_MB = int(os.environ.get("ASR_PRELOAD_MAX_FOREIGN_MB", "1500"))
SETTLE_S = float(os.environ.get("ASR_PRELOAD_SETTLE_S", "0.4"))
WARM_TIMEOUT_S =float(os.environ.get("ASR_PRELOAD_WARM_TIMEOUT_S", "90"))
REFRESH_RETRY_S = float(os.environ.get("ASR_PRELOAD_REFRESH_RETRY_S", "60"))   # after a failed unload
STATE_FILE = Path(os.environ.get("ASR_PRELOAD_STATE") or Path(__file__).resolve().parent.parent / "logs/asr-refresh.last")
STACK_BIN = Path(__file__).resolve().parent.parent / "bin/stack"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} asr-preload {msg}", flush=True)


# ---------------------------------------------------------------- the world, each a small function so tests can replace it
def fetch_running(base: str = SWAP) -> dict[str, str] | None:
    """{model: state} from llama-swap's /running, or None when it cannot be asked."""
    try:
        with urllib.request.urlopen(f"{base}/running", timeout=3) as r:
            return {m["model"]: m.get("state", "") for m in json.loads(r.read()).get("running", [])}
    except Exception:
        return None


def router_active(base: str = SWAP) -> int:
    """Jobs the router has in flight (the router is already loaded when this is asked, so it starts nothing)."""
    try:
        with urllib.request.urlopen(f"{base}/upstream/{ROUTER}/health", timeout=3) as r:
            return int(json.loads(r.read()).get("active", 0))
    except Exception:
        return 1   # cannot tell: assume busy


def vram_used_mb() -> int | None:
    try:
        return gpu.used_mb()
    except Exception:
        return None


def warm(model: str, base: str = SWAP) -> None:
    """Load `model` through llama-swap: its health route answers once it is up. Raises when it fails."""
    with urllib.request.urlopen(f"{base}/upstream/{model}/health", timeout=WARM_TIMEOUT_S) as r:
        r.read()


def tone_wav(seconds: float = 12.0, rate: int = 16000) -> bytes:
    pcm = b"".join(struct.pack("<h", int(3000 * math.sin(2 * math.pi * 220 * i / rate))) for i in range(int(seconds * rate)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


EXERCISE_ROUTE = {"omniasr": "/inference", "cohere": "/inference", "preprocess": "/v1/preprocess"}


def exercise(model: str, base: str = SWAP) -> None:
    """Twelve seconds (the longest chunk the router cuts) of tone through the model's own route: one cheap decode makes the first
    real one fast. omniasr and cohere pay for kernels and buffers on the first decode (0.5 s here), and `preprocess` loads Silero and
    YAMNet on its first request, not at start (3.3 s on the box, 0.4 s after)."""
    boundary = "asrpreload"
    fmt = f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n' if model in ASR_MODELS else ""
    head = (fmt + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="warm.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body = head + tone_wav() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{base}/upstream/{model}{EXERCISE_ROUTE[model]}", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=WARM_TIMEOUT_S) as r:
        r.read()


def unload(model: str) -> None:
    """Unload one model through the stack tool (`stack unload MODEL`, the guarded path). Raises when it fails."""
    r = subprocess.run([sys.executable, str(STACK_BIN), "unload", model], capture_output=True, text=True, timeout=90)
    if r.returncode:
        raise RuntimeError((r.stdout + r.stderr).strip()[-200:])


def read_last_refresh() -> str:
    try:
        return STATE_FILE.read_text().strip()
    except OSError:
        return ""


def write_last_refresh(day: str) -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(day + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------- the decision
def blocker(running: dict[str, str] | None) -> str | None:
    """Why the card is not free for a preload, from /running alone; None when it is."""
    if running is None:
        return "llama-swap does not answer"
    for model, state in running.items():
        if model in CPU_MODELS:
            continue
        if model not in ASR_MODELS:
            return f"{model} is {state or 'loaded'}"
        if state != "ready":
            return f"{model} is {state}"   # someone, maybe a real request, is loading or unloading it
    return None


class Preloader:
    def __init__(self, base: str = SWAP, *, running=None, lease=None, active=None, vram=None, warm_fn=None, exercise_fn=None,
                 clock=time.monotonic, sleep=time.sleep, settings=None, now_fn=None, unload_fn=None, last_fn=None, mark_fn=None):
        self.base = base
        self.settings = settings or stack_settings.load
        self.now = now_fn or datetime.now   # local time
        self.unload = unload_fn or unload
        self.last_refresh = last_fn or read_last_refresh
        self.mark_refresh = mark_fn or write_last_refresh
        self.refresh_blocker: str | None = None   # why tonight's refresh has not started yet
        self.refresh_announced = ""               # the day whose window opening was logged
        self.refresh_retry_at = 0.0
        self.sleep = sleep
        self.exercise = exercise_fn or (lambda m: exercise(m, base))
        self.running = running or (lambda: fetch_running(base))
        self.lease = lease or (lambda: overlay.busy_reason(base) or gpu_lease.reason())   # a busy hook, or a GPU lease
        self.active = active or (lambda: router_active(base))
        self.vram = vram or vram_used_mb
        self.warm = warm_fn or (lambda m: warm(m, base))
        self.clock = clock
        self.idle_since: float | None = None
        self.touched = 0.0

    def why_busy(self) -> tuple[str | None, dict[str, str]]:
        """(reason or None, the /running map). Cheap checks first; the router and the card are asked only when they matter."""
        running = self.running()
        reason = blocker(running)
        if reason:
            return reason, running or {}
        reason = self.lease()
        if reason:
            return reason, running
        if ROUTER in running and self.active() > 0:
            return "the router has a job in flight", running
        if not any(m in running for m in ASR_MODELS):
            used = self.vram()
            if used is not None and used > MAX_FOREIGN_MB:
                return f"the card holds {used} MiB with nothing of ours loaded", running
        return None, running

    def still_clear(self) -> bool:
        """True when nothing else wants the card, checked twice SETTLE_S apart: llama-swap takes a moment between a queued
        request's arrival and the state change /running shows, and a request of ours sent in that gap would be served after it."""
        for i in range(2):
            if i:
                self.sleep(SETTLE_S)
            if self.why_busy()[0]:
                return False
        return True

    def refresh_window(self) -> str:
        """"early" before tonight's window, "open" inside it [asr_refresh_at, asr_refresh_until), "closed" after it, "done" when
        today's refresh ran or was skipped already. Local time."""
        s = self.settings()
        stamp = self.now()
        if self.last_refresh() == stamp.strftime("%Y-%m-%d"):
            return "done"
        minute = stamp.hour * 60 + stamp.minute
        if minute < stack_settings.minutes(s["asr_refresh_at"]):
            return "early"
        return "open" if minute < stack_settings.minutes(s["asr_refresh_until"]) else "closed"

    def nightly_refresh(self, reason: str | None, running: dict[str, str], graced: bool) -> str | None:
        """Called on every always-on poll. `reason` is why the card is busy (None when it is free), `graced` is true when it
        has been free for IDLE_GRACE_S. Unloads the ASR pair once a night, inside the window. Returns "refreshed" or None."""
        window = self.refresh_window()
        day = self.now().strftime("%Y-%m-%d")
        if window == "closed":
            if self.refresh_blocker is not None:   # the window passed and the card was never free
                log(f"nightly refresh skipped for {day}: the window closed while busy ({self.refresh_blocker})")
            self.refresh_blocker = None
            self.mark_refresh(day)   # the night is over, so no log line repeats
            return None
        if window != "open":
            return None
        if self.refresh_announced != day:
            self.refresh_announced = day
            s = self.settings()
            log(f"nightly refresh window open ({s['asr_refresh_at']} to {s['asr_refresh_until']})")
        if reason:
            if reason != self.refresh_blocker:
                log(f"nightly refresh waiting: {reason}")
            self.refresh_blocker = reason
            return None
        if not graced or self.clock() < self.refresh_retry_at:
            return None
        loaded = [m for m in ASR_MODELS if m in running]
        for m in loaded:
            again = self.why_busy()[0]   # checked again right before each unload
            if again:
                self.refresh_blocker = again
                log(f"nightly refresh waiting: {again}")
                return None
            try:
                self.unload(m)
            except Exception as e:
                self.refresh_blocker = f"unload of {m} failed"
                self.refresh_retry_at = self.clock() + REFRESH_RETRY_S
                log(f"nightly refresh: could not unload {m}: {type(e).__name__}: {e}")
                return None
        log(f"nightly refresh for {day}: unloaded {', '.join(loaded) or 'nothing, the pair was not loaded'}; the preload loads it again")
        self.mark_refresh(day)
        self.refresh_blocker = None
        self.idle_since = None   # the grace applies again before the reload
        return "refreshed"

    def step(self) -> str:
        """One poll. Returns what happened, for the log and the tests: off (on-demand mode), busy:<why>, settling,
        refreshed, loaded:<model>, failed:<model>, kept, idle (nothing to do)."""
        if self.settings()["asr_mode"] != "always-on":
            self.idle_since = None   # on-demand: send nothing, keep nothing alive
            return "off"
        reason, running = self.why_busy()
        now = self.clock()
        if reason:
            self.idle_since = None
            self.nightly_refresh(reason, running, False)
            return f"busy:{reason}"
        if self.idle_since is None:
            self.idle_since = now
        graced = now - self.idle_since >= IDLE_GRACE_S
        if self.nightly_refresh(None, running, graced):
            return "refreshed"
        if not graced:
            return "settling"
        missing = [m for m in WARM_MODELS if m not in running]
        if missing:
            model = missing[0]
            t0 = self.clock()
            try:
                self.warm(model)
            except Exception as e:
                log(f"could not load {model}: {type(e).__name__}: {e}")
                self.idle_since = now   # wait out the grace again before another try
                return f"failed:{model}"
            if model in EXERCISE_ROUTE:   # the first decode after a load is slower (kernels, buffers, lazy weights): pay it now, not on the memo
                try:
                    if model in ASR_MODELS and not self.still_clear():
                        # a real request for another stage is queued behind this load. A decode sent now would be queued
                        # after it, and llama-swap would swap the stage out again for it (seen once: an outside workload
                        # stopped between its boot and its first job)
                        log(f"{model} loaded; a request for another model is waiting, so no warm-up decode")
                    else:
                        self.exercise(model)
                except Exception as e:
                    log(f"warm-up decode of {model} failed (the model stays loaded): {type(e).__name__}: {e}")
            log(f"{model} loaded in {self.clock() - t0:.1f}s")
            self.touched = self.clock()
            return f"loaded:{model}"   # the next poll checks everything again before the next model
        if now - self.touched >= KEEPALIVE_S:
            if not self.still_clear():
                return "idle"
            for m in WARM_MODELS:
                try:
                    self.warm(m)
                except Exception:
                    pass
            self.touched = now
            return "kept"
        return "idle"


def main(argv: list[str]) -> int:
    p = Preloader()
    if "--once" in argv:   # a check by hand: what would happen now (does not wait for the grace, so it only reports)
        reason, running = p.why_busy()
        print(f"busy: {reason}" if reason else f"idle; running {running}; missing {[m for m in WARM_MODELS if m not in running]}")
        return 1 if reason else 0
    log(f"watching {SWAP} for {', '.join(WARM_MODELS)} (poll {POLL_S}s, grace {IDLE_GRACE_S}s); asr_mode is "
        f"{stack_settings.load()['asr_mode']} (settings file {stack_settings.path()})")
    last = ""
    while True:
        try:
            what = p.step()
        except Exception as e:
            what = f"error:{type(e).__name__}: {e}"
        if what != last and not what.startswith(("settling", "idle", "off")):
            log(what)
        last = what
        if not what.startswith("loaded:"):   # after a load the checks run again at once, so the second model does not wait a poll
            time.sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

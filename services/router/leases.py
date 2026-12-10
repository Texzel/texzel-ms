"""The router's lease registry routes: POST /v1/lease, GET /v1/lease[/<id>], POST /v1/lease/<id>/beat, DELETE /v1/lease/<id>.
Reached as `POST $SPEECH_SERVER/upstream/auto/v1/lease`. The registry itself is scripts/gpu_lease.py (see its docstring for the
rules); this file adds the HTTP shape and the warm up that hides the cold start.

The warm up. A voice turn from an empty card takes 25.6 s (ASR 5.8, embedder 4.3, Gemma 12.1, Kokoro 3.4, one after the other,
measured 2026-11-28), and a warm one 1.5 s. Granting the lease starts the load of every model of the `voice` group at once, on a
background thread, while the owner is still speaking: the slowest (Gemma, 12 s) now overlaps the speech, the relay and the ASR, and
the others hide behind it. The reply does not wait for it. `state` is `warming`, then `ready` (with `ready_s`), or `failed`
(a model that did not load is listed, and the turn then takes the fallback chain). Each beat touches the loaded models, so llama-swap's
ttl never unloads them in the middle of a conversation. Nothing here unloads anything.

While any voice lease is open, the router refuses the jobs that need the ASR or text group (`/v1/transcribe`, `/v1/enrich`,
`/v1/speakers`, the chunk route) with HTTP 503 `waiting_for_gpu`: llama-swap would unload the voice models to load them. Texzel keeps
such jobs in its own queue meanwhile. The voice turns call the `-voice` models through llama-swap directly, not through these routes.
"""

import io
import json
import math
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if SCRIPTS not in sys.path:
    sys.path.append(SCRIPTS)
import gpu_lease  # noqa: E402
from texzel_sr import ladder  # noqa: E402  (the speech router package)

LEASE = re.compile(r"^/v1/lease(?:/([0-9a-f]+))?(/beat)?$")
WARM_TIMEOUT_S = 90.0
_state = {}   # lease id -> warm up state
_lock = threading.Lock()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} lease {msg}", flush=True)


def tone(seconds=3.0, rate=16000):
    pcm = b"".join(struct.pack("<h", int(3000 * math.sin(2 * math.pi * 220 * i / rate))) for i in range(int(seconds * rate)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def warm_one(base, model):
    """Load `model` through llama-swap (its health route answers when it is up). An ASR model also decodes a tone once: the first
    decode pays for kernels and buffers. Raises on a failed load: ladder.NoRoom when the model had no room on the card (the guard
    refused it, or it ran out of memory), any other error as it is."""
    try:
        with urllib.request.urlopen(f"{base}/upstream/{model}/health", timeout=WARM_TIMEOUT_S) as r:
            r.read()
    except urllib.error.HTTPError as e:
        ladder.check(e.code, e.read(), model, gpu_lease_free)   # NoRoom for a refusal, nothing for another fault
        raise
    if model in ("cohere-voice", "omniasr-voice"):
        boundary = "leasewarm"
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="warm.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode() \
            + tone() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{base}/upstream/{model}/inference", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=WARM_TIMEOUT_S) as r:
            r.read()


def gpu_lease_free():
    """Free MiB of the card, for ladder.check: total minus what the compute processes hold (minus all used memory when the backend
    cannot list processes)."""
    total, apps = gpu_lease.card_apps()
    if total is None:
        return None
    if apps is None:
        return total - (gpu_lease.gpu.used_mb() or 0)
    return total - sum(mb for _, mb in apps)


RETRY_WAIT_S = float(os.environ.get("VOICE_RETRY_WAIT_S", "5"))
_ended = {}   # lease id -> (when, 503 body): a lease that was given up because the card had no room


def warm_all(lease_id, models, base, warm=warm_one, sleep=time.sleep):
    """Load every model at once. Updates the state of the lease; safe to run on a thread.

    The voice path follows the out of memory ladder (docs/OOM-LADDER.md): a model that finds no room is tried once more after
    RETRY_WAIT_S (rung 1, a program that held the card for a moment may let go). If it still has no room the state is `no_room`:
    the lease is given up (so memos and renders are not held back by a conversation that cannot run), and the caller gets the 503
    "no room" answer with the fallback (Piper on the processor, a smaller model set, or a short busy reply)."""
    t0 = time.time()
    failed, no_room = {}, {}

    def one(m):
        for attempt in (1, 2):
            try:
                warm(base, m)
                return
            except ladder.NoRoom as e:
                if attempt == 1:
                    log(f"{lease_id}: {m} has no room, once more in {RETRY_WAIT_S:g} s")
                    sleep(RETRY_WAIT_S)
                    continue
                no_room[m] = str(e)[:160]
                ladder.record_oom("voice")
                log(f"{lease_id}: {m} has no room: {no_room[m]}")
            except Exception as e:
                failed[m] = f"{type(e).__name__}: {str(e)[:120]}"
                log(f"{lease_id}: could not load {m}: {failed[m]}")
            return
    with ThreadPoolExecutor(max(1, len(models))) as pool:
        list(pool.map(one, models))
    both = {**failed, **no_room}
    state = "no_room" if no_room else "failed" if failed else "ready"
    with _lock:
        _state[lease_id] = {"state": state, "loaded": [m for m in models if m not in both], "failed": both, "ready_s": round(time.time() - t0, 1)}
        if no_room:
            lease = next((x for x in gpu_lease.active() if x["id"] == lease_id), None)
            reply = gpu_lease.NoRoom("no room on the card: " + "; ".join(f"{m}: {w}" for m, w in no_room.items()),
                                     {"models": models, "no_room": no_room, "fits": False}).reply()
            _ended[lease_id] = (time.time(), reply)
            gpu_lease.release(lease_id)
            log(f"{lease_id}: given up, the card has no room ({', '.join(no_room)})" + ("" if lease else " (it had ended already)"))
    log(f"{lease_id}: voice group {state} in {time.time() - t0:.1f}s")


def touch(lease, base):
    """What a beat does: ask each loaded model's health route, which restarts llama-swap's ttl. Never loads anything that failed."""
    with _lock:
        loaded = list(_state.get(lease["id"], {}).get("loaded", []))

    def ping(m):
        try:
            with urllib.request.urlopen(f"{base}/upstream/{m}/health", timeout=5) as r:
                r.read()
        except Exception:
            pass
    for m in loaded:
        ping(m)


def view(lease):
    with _lock:
        warm = dict(_state.get(lease["id"], {"state": "warming"}))
    return {**lease, "warm": warm, "beat_s": gpu_lease.BEAT_S}


def block_reason():
    """(status, body) for a job that must wait because a lease is open, else None. The code names the kind: `<kind>_lease` for a
    whole-card kind, else `voice_lease`."""
    why = gpu_lease.reason()
    if why is None:
        return None
    whole = gpu_lease.whole_card_held()
    code = f"{whole}_lease" if whole else "voice_lease"
    return 503, {"error": "no room", "code": code, "state": "waiting_for_gpu", "retry_after_s": 30, "detail": why}


def ended(lease_id, now=None):
    """The 503 body of a lease that was given up for lack of room, kept for 5 minutes, else None."""
    now = time.time() if now is None else now
    with _lock:
        for k in [k for k, (t, _) in _ended.items() if now - t > 300]:
            _ended.pop(k)
        return _ended.get(lease_id, (0, None))[1] if lease_id else None


def handle(method, path, body, base, warm=None, threaded=True, jobs=None, fits=None):
    """(status, body) for a /v1/lease route, or None when the path is not one. `jobs()` is how many speech requests the router has in
    flight: a new lease is refused meanwhile (the voice group would unload the models of a recording that is being read)."""
    m = LEASE.match(path)
    if not m:
        return None
    lease_id, is_beat = m.group(1), bool(m.group(2))
    try:
        req = json.loads(body) if body else {}
    except ValueError:
        return 400, {"error": "the body must be JSON"}
    if method == "GET" and not lease_id:
        leases = [view(x) for x in gpu_lease.active(log=log)]
        # voice_held is true for a lease of any kind: an outside workload waits on it before it starts. <kind>_held for each whole-card kind.
        return 200, {"leases": leases, "voice_held": bool(leases),
                     **{f"{k}_held": any(x.get("kind") == k for x in leases) for k in gpu_lease.WHOLE_CARD}}
    gone = ended(lease_id)
    if gone and method in ("GET", "POST"):   # given up because the card had no room: say so, with the fallback
        return 503, gone
    if method == "GET":
        found = next((x for x in gpu_lease.active(log=log) if x["id"] == lease_id), None)
        return (200, view(found)) if found else (404, {"error": "no such lease (it may have ended)"})
    if method == "POST" and not lease_id:
        holder = str(req.get("holder") or "").strip()
        if not holder:
            return 400, {"error": "holder is required"}
        kind = str(req.get("kind") or gpu_lease.KIND)
        if kind not in gpu_lease.KINDS:
            return 400, {"error": f"kind must be one of {', '.join(gpu_lease.KINDS)}"}
        if jobs and jobs() > 0 and not any(x["holder"] == holder for x in gpu_lease.active(log=log)):
            return 409, gpu_lease.Refused(f"a recording is being read on the card ({jobs()} speech request(s) in flight)").reply()
        try:
            lease = gpu_lease.acquire(holder, req.get("models"), req.get("language") or "en", req.get("max_idle_s"),
                                      req.get("max_total_s"), base=base, log=log, fits=fits or gpu_lease.fit, kind=kind)
        except gpu_lease.Refused as e:   # 409 busy (a render, another conversation), 503 no room (the card is too full for the set)
            log(f"refused for {holder}: {e.reason}")
            return e.status, e.reply()
        whole = kind in gpu_lease.WHOLE_CARD
        with _lock:
            fresh = lease["id"] not in _state
            if fresh:   # a whole-card holder loads its own model, on its first request
                _state[lease["id"]] = {"state": "ready" if whole else "warming", "loaded": [], "failed": {}}
        if fresh and not whole and req.get("warm", True):
            run = threading.Thread(target=warm_all, args=(lease["id"], lease["models"], base, warm or warm_one), daemon=True)
            run.start() if threaded else run.run()
        return 200, {"granted": True, **view(lease)}
    if method == "POST" and is_beat:
        lease = gpu_lease.beat(lease_id, turn=bool(req.get("turn")), now=None)
        if lease is None:
            return 404, {"error": "lease ended", "say": gpu_lease.SAY}
        touch(lease, base)
        return 200, view(lease)
    if method == "DELETE" and lease_id:
        gone = gpu_lease.release(lease_id)
        with _lock:
            _state.pop(lease_id, None)
        log(f"{lease_id} released")
        return 200, {"released": gone}
    return 405, {"error": "method not allowed"}

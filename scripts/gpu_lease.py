#!/usr/bin/env python3
"""The GPU lease registry. Standard library only.

A voice conversation needs the card for a while: the `voice` llama-swap group (cohere or omniasr, Gemma, the query embedder, Kokoro)
is exclusive, so loading it unloads the ASR and text groups, and no other big workload can share the card with it. The lease is the
promise that keeps them apart. llama-swap stays the scheduler (nothing here calls /unload or restarts it).

One lease per conversation, kept as a JSON marker in GPU_LEASE_DIR (default ~/.cache/gpu-lease). The router (`auto`) owns the writes
(`POST /upstream/auto/v1/lease`, services/router/leases.py); the asr-preload, the TTS service, the Parakeet router and any outside
workload only read.

A lease ends when: the holder releases it (conversation end), `max_idle_s` pass with no turn (default 120), `max_total_s` pass in all
(default 900), or the holder misses 3 beats (BEAT_S 15 s each). A stale marker is deleted on the next read.

A lease is refused, never forced, when a busy hook of the overlay says the card is in use (scripts/overlay.py, [hooks] busy), or
another lease is open. The refusal carries the fallback chain and the words the user hears.

Whole-card kinds. Besides `voice`, the manifest may declare kinds that hold the whole card for one workload (`[leases.<kind>]`, see
scripts/overlay.py): no voice set and no fit check, and gpu-guard.sh refuses every model whose GPU_GUARD_ROLE is not that kind.

An outside workload that needs the whole card (an image renderer, for example), before it starts:
    1. make its busy hook answer first (a marker file of its own), so no new lease is granted from now on;
    2. `python3 gpu_lease.py wait --timeout 900` (exit 0 when no lease is open);
    3. run. A job already running is never touched, because a lease is never granted while a busy hook answers.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu  # noqa: E402
import overlay  # noqa: E402

LEASE_DIR = Path(os.environ.get("GPU_LEASE_DIR") or Path.home() / ".cache/gpu-lease")
BEAT_S = 15.0
MISSED_BEATS = 3
MAX_IDLE_S = 120.0
MAX_TOTAL_S = 900.0
KIND = "voice"
# Whole-card kinds come from the manifest ([leases.<kind>]: holds, max_idle_s, max_total_s). Their holder beats every 15 s like a
# voice holder, so a crashed holder frees the card after 3 missed beats.
WHOLE_CARD_MAX_IDLE_S = 900.0
WHOLE_CARD_MAX_TOTAL_S = 4 * 3600.0
WHOLE_CARD = {k: dict(v) for k, v in overlay.lease_kinds().items() if k != KIND}
KINDS = (KIND, *WHOLE_CARD)
HOLDS = {KIND: "a voice conversation holds the GPU lease",
         **{k: v.get("holds", f"a {k} lease holds the GPU") for k, v in WHOLE_CARD.items()}}
SAY = "Your server is busy. This answer is slower."

# what a turn does when it has no lease, in order
FALLBACK_CHAIN = [
    {"step": "provider", "what": "the provider the owner picked for the voice role, when it is not the box"},
    {"step": "cpu", "what": "ASR on the processor, a smaller prompt, Piper on the processor, and the filler 'Let me check.' at once"},
    {"step": "phone", "what": "'I will send the answer to your phone.' and the reply arrives as text when the card is free"},
]

# the voice group, one model per role: llama-swap ids in templates/llama-swap/llama-swap.yaml. A conversation language needs one ASR
# model only (plan-hardware-profiles 4): English cohere, Tamil and Sinhala omniasr, "any" both.
VOICE_MODELS = {
    "asr": {"en": ["cohere-voice"], "ta": ["omniasr-voice"], "si": ["omniasr-voice"], "any": ["cohere-voice", "omniasr-voice"]},
    "llm": ["gemma4-e4b-voice"], "embed": ["bge-m3-voice"], "tts": ["tts-gpu"],
}
# loaded in this order, all at once: Gemma needs 12 s from an empty card, ASR 6 s, the embedder 4 s, Kokoro 3 s (measured 2026-11-28)
WARM_ORDER = ["gemma4-e4b-voice", "cohere-voice", "omniasr-voice", "bge-m3-voice", "tts-gpu"]


# The card the voice set needs, MiB per model: the measured peak while it works (profiles/budgets.toml, docs/BUDGETS.md). This is
# what the lease asks the card for. The gpu-guard budgets in the template are the start conditions of the same models and are a little
# higher. A model that is named nowhere here is taken as VOICE_DEFAULT_MB. Overridden by the [voice_peak_mb] table of
# profiles/budgets.toml when that file is there.
VOICE_PEAK_MB = {"cohere-voice": 1860, "omniasr-voice": 2726, "gemma4-e4b-voice": 3200, "gemma4-e2b-voice": 1600, "bge-m3-voice": 850, "tts-gpu": 888}
VOICE_DEFAULT_MB = 2500
VOICE_MARGIN_MB = int(os.environ.get("VOICE_MARGIN_MB", "300"))   # headroom over the sum: the CUDA contexts and the desktop grow a little
SMALLER_VOICE = {"gemma4-e4b-voice": "gemma4-e2b-voice"}          # the smaller model of a role, for the hint in a "no room" reply


def _load_budgets():
    f = Path(__file__).resolve().parents[1] / "profiles" / "budgets.toml"
    try:
        import tomllib
        VOICE_PEAK_MB.update({k: int(v) for k, v in tomllib.loads(f.read_text()).get("voice_peak_mb", {}).items()})
    except (OSError, ValueError, ImportError):
        pass


_load_budgets()


class Refused(Exception):
    """The lease cannot be granted now. `reason` is plain words; `.reply()` is the body the router sends (HTTP 409)."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason

    def reply(self):
        return {"granted": False, "error": "lease refused", "reason": self.reason, "say": SAY, "fallback": FALLBACK_CHAIN, "retry_after_s": 30}

    status = 409


class NoRoom(Refused):
    """The card has not got room for the voice set (a holder of another program keeps too much of it, or the set is too big for the
    card). The router answers HTTP 503 `no room`, the same words as every other stage (docs/OOM-LADDER.md), so the caller takes its
    fallback: Piper on the processor and a smaller model set, or a short "busy" reply. Nothing is forced or unloaded."""

    status = 503

    def __init__(self, reason, fit=None):
        super().__init__(reason)
        self.fit = fit or {}

    def reply(self):
        return {**super().reply(), "error": "no room", "code": "no_room", "state": "waiting_for_gpu", "retry_after_s": 30, "fit": self.fit}


def configure(kinds: dict) -> None:
    """Set the whole-card kinds ({kind: {holds, max_idle_s, max_total_s}}), as the manifest would. For tests and embedding."""
    global KINDS
    WHOLE_CARD.clear()
    WHOLE_CARD.update({k: dict(v) for k, v in kinds.items() if k != KIND})
    KINDS = (KIND, *WHOLE_CARD)
    HOLDS.clear()
    HOLDS.update({KIND: "a voice conversation holds the GPU lease",
                  **{k: v.get("holds", f"a {k} lease holds the GPU") for k, v in WHOLE_CARD.items()}})


def card_apps():
    """(total MiB, [(pid, MiB)] or None) of the first card (scripts/gpu.py). The list is None when the backend cannot name the
    processes (every backend but cuda): card_state then counts all used memory as held by other programs. (None, []) with no card."""
    b = gpu.backend()
    total = gpu.total_mb(b)
    if total is None:
        return None, []
    if b == "cuda":
        return total, gpu.processes(b)
    return total, None


def busy_check(base):
    """The overlay's busy hooks: '<label> (<reason>)' when one answers, else None."""
    hit = overlay.busy(base)
    return f"{hit[0]} ({hit[1]})" if hit else None


def _ppids(proc="/proc"):
    out = {}
    for d in Path(proc).iterdir():
        if d.name.isdigit():
            try:
                out[int(d.name)] = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                pass
    return out


def swap_tree(me=None, proc="/proc"):
    """The pids that llama-swap started (the models and this router): llama-swap is the nearest ancestor of `me` whose command line says
    so. Empty set when this process was not started by llama-swap."""
    parents, me = _ppids(proc), me or os.getpid()
    root, pid = None, me
    while pid and pid in parents:
        try:
            cmd = (Path(proc) / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            cmd = ""
        if "llama-swap" in cmd.split(" -")[0]:
            root = pid
            break
        pid = parents[pid]
    if root is None:
        return set()
    tree, grew = {root}, True
    while grew:
        grew = False
        for p, pp in parents.items():
            if pp in tree and p not in tree:
                tree.add(p)
                grew = True
    return tree


def card_state(read=card_apps, tree=swap_tree, used=gpu.used_mb):
    """{"total_mb", "foreign_mb", "ours_mb"}: the card, what other programs hold (a program outside llama-swap, the desktop)
    and what llama-swap's own models hold (which a swap to the voice group frees). None values when nothing can be read. When the
    backend cannot list processes, everything in use counts as foreign (the safe side: a fit may be refused, never forced)."""
    total, apps = read()
    if total is None:
        return {"total_mb": None, "foreign_mb": None, "ours_mb": None}
    if apps is None:
        return {"total_mb": total, "foreign_mb": used() or 0, "ours_mb": 0}
    mine = tree()
    ours = sum(mb for pid, mb in apps if pid in mine)
    return {"total_mb": total, "foreign_mb": sum(mb for pid, mb in apps if pid not in mine), "ours_mb": ours}


def voice_need(models):
    return sum(VOICE_PEAK_MB.get(m, VOICE_DEFAULT_MB) for m in models)


def fit(models, state=None):
    """Does the voice set fit the card as it is? The voice group is exclusive, so loading it frees llama-swap's own models
    (`ours_mb`); only what other programs hold (`foreign_mb`) stays. fits = total - foreign - margin >= need. When the card cannot be
    read the answer is fits (the first load is then the test, and the warm up reports no room)."""
    if os.environ.get("VOICE_FIT", "").lower() == "off":   # a test switch: skip the check, let the load find out (the 503 then comes from the warm up)
        return {"need_mb": voice_need(models), "total_mb": None, "foreign_mb": None, "margin_mb": VOICE_MARGIN_MB, "available_mb": None, "fits": True}
    s = state or card_state()
    need = voice_need(models)
    out = {"need_mb": need, "total_mb": s["total_mb"], "foreign_mb": s["foreign_mb"], "margin_mb": VOICE_MARGIN_MB}
    if s["total_mb"] is None:
        return {**out, "available_mb": None, "fits": True}
    avail = s["total_mb"] - s["foreign_mb"] - VOICE_MARGIN_MB
    out.update(available_mb=avail, fits=avail >= need)
    smaller = [SMALLER_VOICE.get(m, m) for m in models]
    if not out["fits"] and smaller != list(models) and avail >= voice_need(smaller):
        out["smaller"] = {"models": smaller, "need_mb": voice_need(smaller)}   # the same set with the smaller model of each role would fit
    return out


def models_for(language="en", gpu_tts=True):
    """The voice group models one conversation needs, in warm order."""
    asr = VOICE_MODELS["asr"].get(language or "en", VOICE_MODELS["asr"]["any"])
    want = set(asr + VOICE_MODELS["llm"] + VOICE_MODELS["embed"] + (VOICE_MODELS["tts"] if gpu_tts else []))
    return [m for m in WARM_ORDER if m in want]


def _dir(d):
    return Path(d) if d else LEASE_DIR


def _write(d, lease):
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{lease['id']}.tmp"
    tmp.write_text(json.dumps(lease))
    tmp.replace(d / f"{lease['id']}.json")


def stale(lease, now):
    """Why a lease has ended, or None."""
    if now - lease["last_beat"] > MISSED_BEATS * BEAT_S:
        return f"the holder missed {MISSED_BEATS} beats"
    if now - lease["last_turn"] > lease["max_idle_s"]:
        return f"no turn for {lease['max_idle_s']:g} s"
    if now - lease["created"] > lease["max_total_s"]:
        return f"{lease['max_total_s']:g} s in all"
    return None


def active(lease_dir=None, now=None, log=None):
    """The open leases. A stale one is deleted (and `log(line)` says why)."""
    d, now, out = _dir(lease_dir), time.time() if now is None else now, []
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.json")):
        try:
            lease = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        why = stale(lease, now)
        if why:
            f.unlink(missing_ok=True)
            if log:
                log(f"lease {lease.get('id')} of {lease.get('holder')} ended: {why}")
            continue
        out.append(lease)
    return out


def held(kind=KIND, lease_dir=None, now=None):
    """True when a lease of that kind is open."""
    return any(lease.get("kind") == kind for lease in active(lease_dir, now))


def blocks(role="", lease_dir=None, now=None):
    """Why a model with GPU_GUARD_ROLE `role` must not start: an open whole-card lease of another kind. None when it may start."""
    for lease in active(lease_dir, now):
        kind = lease.get("kind")
        if kind in WHOLE_CARD and kind != role:
            return HOLDS[kind]
    return None


def whole_card_held(lease_dir=None, now=None):
    """The kind of the first open whole-card lease, else None."""
    return next((x.get("kind") for x in active(lease_dir, now) if x.get("kind") in WHOLE_CARD), None)


def reason(lease_dir=None, now=None):
    """Why a job that needs the ASR or text group (a memo, a summary, Parakeet on the card, the preload) must wait, or None."""
    leases = active(lease_dir, now)
    if leases:
        return f"{HOLDS.get(leases[0].get('kind'), HOLDS[KIND])} ({leases[0]['holder']})"
    return None


def acquire(holder, models=None, language="en", max_idle_s=None, max_total_s=None, *, base="http://127.0.0.1:8090",
            lease_dir=None, now=None, busy=None, log=None, fits=None, kind=KIND):
    """Grant a lease or raise Refused (NoRoom when the voice set does not fit the card). The same holder asking again gets its open
    lease back (and counts as a beat). `fits(models) -> dict` is the card check (`fit`); the router passes it, tests may not.
    A whole-card kind holds the card for one workload: no voice set and no fit check. `busy(base)` says what holds the card (default:
    the overlay's busy hooks); False skips it."""
    if kind not in KINDS:
        raise ValueError(f"unknown lease kind {kind!r} (one of {', '.join(KINDS)})")
    whole = kind in WHOLE_CARD
    conf = WHOLE_CARD.get(kind, {})
    if max_idle_s is None:
        max_idle_s = conf.get("max_idle_s", WHOLE_CARD_MAX_IDLE_S) if whole else MAX_IDLE_S
    if max_total_s is None:
        max_total_s = conf.get("max_total_s", WHOLE_CARD_MAX_TOTAL_S) if whole else MAX_TOTAL_S
    now = time.time() if now is None else now
    d = _dir(lease_dir)
    for lease in active(d, now, log):
        if lease["holder"] == holder:
            return beat(lease["id"], turn=True, lease_dir=d, now=now)
        if lease.get("kind", KIND) == KIND and not whole:
            raise Refused(f"another voice conversation holds the lease ({lease['holder']})")
        raise Refused(f"{HOLDS.get(lease.get('kind'), HOLDS[KIND])} ({lease['holder']})")
    why = (busy or busy_check)(base) if busy is not False else None
    if why:
        raise Refused(f"the GPU is busy with {why}")
    wanted = list(models or ([kind] if whole else models_for(language)))
    if fits and not whole:
        res = fits(wanted)
        if not res.get("fits", True):
            hint = f" ({res['smaller']['need_mb']} MiB with the smaller models)" if res.get("smaller") else ""
            raise NoRoom(f"no room on the card: the voice set needs {res['need_mb']} MiB, {res['available_mb']} MiB are free for it "
                         f"({res['foreign_mb']} MiB are held by other programs){hint}", res)
    lease = {"id": uuid.uuid4().hex[:12], "kind": kind, "holder": holder, "models": wanted, "language": language,
             "created": now, "last_beat": now, "last_turn": now, "max_idle_s": float(max_idle_s), "max_total_s": float(max_total_s)}
    _write(d, lease)
    if log:
        log(f"lease {lease['id']} granted to {holder}: {', '.join(lease['models'])}")
    return lease


def _load(lease_id, d, now):
    f = d / f"{lease_id}.json"
    try:
        lease = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    return None if stale(lease, now) else lease


def beat(lease_id, turn=False, lease_dir=None, now=None):
    """Record a beat (every 15 s) and, with turn=True, a turn (resets the idle end). None when the lease is gone."""
    now = time.time() if now is None else now
    d = _dir(lease_dir)
    lease = _load(lease_id, d, now)
    if lease is None:
        (d / f"{lease_id}.json").unlink(missing_ok=True)
        return None
    lease["last_beat"] = now
    if turn:
        lease["last_turn"] = now
    _write(d, lease)
    return lease


def release(lease_id, lease_dir=None):
    f = _dir(lease_dir) / f"{lease_id}.json"
    existed = f.is_file()
    f.unlink(missing_ok=True)
    return existed


def wait_clear(timeout_s, poll_s=2.0, lease_dir=None, sleep=time.sleep, clock=time.monotonic):
    """For the bot: wait until no voice lease is open. Returns the last reason when the timeout ran out, None when clear."""
    end = clock() + timeout_s
    while True:
        why = reason(lease_dir)
        if why is None or clock() >= end:
            return why
        sleep(poll_s)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "wait":
        t = float(sys.argv[sys.argv.index("--timeout") + 1]) if "--timeout" in sys.argv else 900.0
        why = wait_clear(t)
        print(why or "clear")
        raise SystemExit(1 if why else 0)
    if cmd == "held":   # `gpu_lease.py held KIND`: exit 0 when a lease of that kind is open
        kind = sys.argv[2] if len(sys.argv) > 2 else KIND
        raise SystemExit(0 if held(kind) else 1)
    if cmd == "blocks":   # `gpu_lease.py blocks ROLE`: exit 0 and print why when a whole-card lease of another kind is open (gpu-guard.sh)
        why = blocks(sys.argv[2] if len(sys.argv) > 2 else "")
        if why:
            print(why)
        raise SystemExit(0 if why else 1)
    why = reason()
    print(why or "no voice lease")
    raise SystemExit(1 if why else 0)

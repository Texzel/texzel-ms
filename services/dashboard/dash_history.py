"""The history layer of the stack dashboard: a small recorder, and the numbers the Overview needs that a single reading cannot give.

llama-swap keeps about an hour of host and GPU samples (`/api/performance`) and a list of finished requests in memory that is gone
after a restart (`/api/metrics/activity`). The recorder copies both into SQLite, every `interval` seconds, and keeps 24 hours:

  metrics   (key, ts) -> value   gpu.util, gpu.mem.used, gpu.temp, gpu.power, cpu, mem.used, net.rx (a counter), ...
  states    ts -> holder of the card, the models resident and their state (ready or starting)
  activity  one row per finished request (tokens, prefill and decode speed, duration, status)
  events    the journal: loads, unloads, swaps, lease changes, renders, failed requests

Read only towards the box: it asks llama-swap's own read routes (never `/upstream/...`, never `/unload`) and reads the lease files.
`history()` answers `/api/history?range=1h`: the recorder merged with whatever llama-swap still has that the recorder missed.
`pulse()` answers "what is the model doing right now" from one dashboard snapshot, for the hero numbers and the state strip.
"""

from __future__ import annotations

from collections import ChainMap

import json
import re
import sqlite3
import statistics
import threading
import time
from pathlib import Path

import dash_collectors as dc

RANGES = {"15m": 900, "1h": 3600, "6h": 21600, "24h": 86400}
KEEP_S = 86400
POINTS = 240                      # buckets per series in a history answer
ACTIVITY_LIMIT = 200              # finished requests asked of llama-swap each time
SPEECH, SPEAKERS, TEXT, RENDER, LEASE = "speech", "speakers", "text", "render", "lease"
STAGES = (SPEECH, SPEAKERS, TEXT, RENDER, LEASE)
# what kind of GPU work a llama-swap group is (the same table as static/app.js); an overlay adds its groups (dash_plugins)
# the overlay's groups first (dash_plugins); ChainMap reads them at each lookup, so a plugin registered later counts too
KIND_OF_GROUP = ChainMap(dc.PLUGINS.group_kinds, {"asr": SPEECH, "speakers": SPEECH, "voice": SPEECH, "text": TEXT})
STAGE_OF_GROUP = ChainMap(dc.PLUGINS.group_stages, {"asr": SPEECH, "voice": SPEECH, "speakers": SPEAKERS, "text": TEXT})
VIRTUAL_NET = re.compile(r"^(lo|br-|docker|veth|virbr|tun|tap|wg|tailscale|cni|flannel)")

SCHEMA = """
CREATE TABLE IF NOT EXISTS metrics (key TEXT NOT NULL, ts INTEGER NOT NULL, v REAL, PRIMARY KEY (key, ts)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS states (ts INTEGER PRIMARY KEY, holder TEXT, loaded TEXT);
CREATE TABLE IF NOT EXISTS activity (ts INTEGER NOT NULL, id INTEGER NOT NULL, model TEXT, path TEXT, status INTEGER, inp INTEGER, cache INTEGER,
  out INTEGER, pps REAL, tps REAL, dur INTEGER, cap INTEGER DEFAULT 0, PRIMARY KEY (ts, id));
CREATE TABLE IF NOT EXISTS events (ts INTEGER NOT NULL, kind TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
"""


def holder_kind(leases: list[dict], running: dict, group_of: dict, rendering: bool, manual: bool = False) -> str | None:
    """Who holds the card: an open whole-card lease, then a render, then a voice lease, then whatever is loaded on the GPU (None: free).
    The same order as gpuHolder() in static/app.js."""
    open_ = [le for le in leases if not le.get("ended")]
    if any(le.get("kind") in dc.gpu_lease.WHOLE_CARD for le in open_):
        return LEASE
    if rendering:
        return RENDER
    if any(le.get("kind") == "voice" for le in open_):
        return SPEECH
    for model in sorted(running):
        group = group_of.get(model)
        if group and group != "cpu":
            return KIND_OF_GROUP.get(group, "other")
    return "other" if manual else None


class Recorder:
    def __init__(self, cfg: dc.Config, path: Path, interval: float = 10.0, keep_s: int = KEEP_S):
        self.cfg, self.path, self.interval, self.keep_s = cfg, Path(path), interval, keep_s
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        if "cap" not in [r[1] for r in self._db.execute("PRAGMA table_info(activity)")]:   # a file from before the capture flag
            self._db.execute("ALTER TABLE activity ADD COLUMN cap INTEGER DEFAULT 0")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._prev: dict | None = None
        self._last_activity = 0.0
        self._cfg_cache: tuple[float, dict] = (0.0, {})
        self._ticks = 0

    # -------------------------------------------------------------- life
    def start(self) -> None:
        if self._thread:
            return
        self._thread = threading.Thread(target=self._loop, name="dash-recorder", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001  a failed read must never end the recorder
                pass
            self._stop.wait(self.interval)

    def tick(self) -> None:
        now = self.cfg.now()
        self.ingest_performance()
        self.ingest_activity(force=True)
        self.sample_state(now)
        self._ticks += 1
        if self._ticks % 60 == 1:
            self.prune(now)

    def prune(self, now: float) -> None:
        cut = int((now - self.keep_s) * 1000)
        with self._lock:
            for table in ("metrics", "states", "activity", "events"):
                self._db.execute(f"DELETE FROM {table} WHERE ts < ?", (cut,))

    # -------------------------------------------------------- group table
    def groups(self) -> dict:
        at, cached = self._cfg_cache
        if cached and time.monotonic() - at < 60:
            return cached
        parsed, _ = dc.swap_config(self.cfg, None)
        group_of = {m: g for g, spec in parsed["groups"].items() for m in spec.get("members", [])}
        self._cfg_cache = (time.monotonic(), group_of)
        return group_of

    # ------------------------------------------------------- performance
    def ingest_performance(self, payload: dict | None = None) -> int:
        """Copy the NVIDIA card's series and the host series from /api/performance into `metrics`. Returns the rows written."""
        if payload is None:
            with self._lock:
                row = self._db.execute("SELECT MAX(ts) FROM metrics WHERE key = 'gpu.util'").fetchone()
            url = f"{self.cfg.swap_base}/api/performance" + (f"?after={row[0]}" if row and row[0] else "")
            try:
                payload = dc.http_json(url, self.cfg.http_timeout)
            except Exception:  # noqa: BLE001
                return 0
        rows = extract_metrics(payload)
        if not rows:
            return 0
        with self._lock:
            self._db.execute("BEGIN")
            self._db.executemany("INSERT OR IGNORE INTO metrics (key, ts, v) VALUES (?, ?, ?)", rows)
            self._db.execute("COMMIT")
        return len(rows)

    # ---------------------------------------------------------- activity
    def ingest_activity(self, payload=None, force: bool = False) -> int:
        """Copy finished requests from /api/metrics/activity. A request seen before is skipped; a failed new one goes in the journal."""
        if payload is None:
            if not force and time.monotonic() - self._last_activity < 5:
                return 0
            self._last_activity = time.monotonic()
            try:
                payload = dc.http_json(f"{self.cfg.swap_base}/api/metrics/activity?limit={ACTIVITY_LIMIT}", self.cfg.http_timeout)
            except Exception:  # noqa: BLE001
                return 0
        items = payload.get("data") if isinstance(payload, dict) else payload
        fresh = 0
        for r in items or []:
            if not isinstance(r, dict):
                continue
            t = dc.parse_ts(r.get("timestamp") or r.get("time"))
            tok = r.get("tokens") if isinstance(r.get("tokens"), dict) else {}
            if t is None or r.get("id") is None:
                continue
            status = r.get("resp_status_code", r.get("status"))
            nn = lambda x: max(0, dc.num(x, 0) or 0)   # noqa: E731  llama-swap sends -1 for "not reported" (draft, reasoning tokens): never a negative number
            row = (int(t * 1000), int(dc.num(r.get("id"), 0)), str(r.get("model") or "")[:80], str(r.get("req_path") or r.get("path") or "")[:80],
                   int(dc.num(status, 0)), int(nn(tok.get("input_tokens"))), int(nn(tok.get("cache_tokens"))),
                   int(nn(tok.get("output_tokens"))), float(nn(tok.get("prompt_per_second"))), float(nn(tok.get("tokens_per_second"))),
                   int(nn(r.get("duration_ms"))), 1 if r.get("has_capture") else 0)
            with self._lock:
                cur = self._db.execute("INSERT OR IGNORE INTO activity (ts, id, model, path, status, inp, cache, out, pps, tps, dur, cap) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row)
            if cur.rowcount:
                fresh += 1
                if row[4] >= 400:
                    self.add_event(row[0] / 1000, "fail", f"{row[2] or 'request'} failed with {row[4]}")
        return fresh

    def add_event(self, ts: float, kind: str, text: str) -> None:
        with self._lock:
            self._db.execute("INSERT INTO events (ts, kind, text) VALUES (?, ?, ?)", (int(ts * 1000), kind, text[:160]))

    # ------------------------------------------------------------- state
    def sample_state(self, now: float | None = None) -> dict | None:
        """One row of `states` (who holds the card, which models are resident) and the journal lines the change since the last one earns."""
        now = now or self.cfg.now()
        try:
            run = dc.http_json(f"{self.cfg.swap_base}/running", self.cfg.http_timeout)
        except Exception:  # noqa: BLE001
            return None   # llama-swap does not answer: no row, so the lanes show a gap
        loaded = {m["model"]: m.get("state") or "ready" for m in run.get("running", []) if m.get("model")}
        leases = dc.read_gpu_leases(self.cfg)
        inflight = dc.read_events(self.cfg.swap_base, 1.5, want=("inflight",)).get("inflight") or []
        rendering = dc.PLUGINS.is_rendering(self.cfg, inflight)
        group_of = self.groups()
        manual = self.manual_processes({m['model']: m for m in run.get('running', []) if m.get('model')})
        for p in manual:   # a process on the card that llama-swap did not start gets a lane of its own and a journal line
            loaded[f"manual:{p['name']}"] = "ready"
        holder = holder_kind(leases, loaded, group_of, rendering, manual=bool(manual))
        cur = {"loaded": loaded, "leases": sorted({(le["kind"], le.get("holder") or "") for le in leases if not le.get("ended")}), "rendering": rendering,
               **job_state(self.cfg)}
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO states (ts, holder, loaded) VALUES (?, ?, ?)", (int(now * 1000), holder, json.dumps(loaded)))
        if self._prev is not None:
            for kind, text in diff_events(self._prev, cur):
                self.add_event(now, kind, text)
        self._prev = cur
        return cur

    def manual_processes(self, entries: dict) -> list[dict]:
        """GPU compute processes that no llama-swap model owns (only the CUDA backend can list them, scripts/gpu.py)."""
        try:
            ctx = dc.Ctx(running=entries, now=self.cfg.now())
            gpu = dc.read_gpu(self.cfg, ctx)
        except Exception:  # noqa: BLE001
            return []
        return [p for p in (gpu.get("processes") or []) if p.get("manual") and (p.get("mb") or 0) >= 128]

    # ----------------------------------------------------------- reading
    def last_requests(self, n: int = 8, since: float = 0.0) -> list[dict]:
        with self._lock:
            cur = self._db.execute("SELECT ts, id, model, path, status, inp, cache, out, pps, tps, dur, cap FROM activity WHERE ts >= ? ORDER BY ts DESC, id DESC LIMIT ?",
                                   (int(since * 1000), n))
            return [activity_row(r) for r in cur.fetchall()]

    def failed_requests(self, since: float, limit: int = 10) -> dict:
        with self._lock:
            n = self._db.execute("SELECT COUNT(*) FROM activity WHERE ts >= ? AND status >= 400", (int(since * 1000),)).fetchone()[0]
            cur = self._db.execute("SELECT ts, id, model, path, status, inp, cache, out, pps, tps, dur, cap FROM activity WHERE ts >= ? AND status >= 400 ORDER BY ts DESC, id DESC LIMIT ?",
                                   (int(since * 1000), limit))
            return {"count": n, "last": [activity_row(r) for r in cur.fetchall()]}

    def history(self, range_s: int, now: float | None = None) -> dict:
        now = now or self.cfg.now()
        self.ingest_performance()
        self.ingest_activity()
        t0 = now - range_s
        t0ms, t1ms = int(t0 * 1000), int(now * 1000)
        step = range_s / POINTS
        with self._lock:
            def series(key: str):
                return self._db.execute("SELECT ts, v FROM metrics WHERE key = ? AND ts >= ? ORDER BY ts", (key, t0ms)).fetchall()
            gpu = {"util": bucket(series("gpu.util"), t0, now, step), "vram": bucket([(t, v / 1048576) for t, v in series("gpu.mem.used")], t0, now, step),
                   "temp": bucket(series("gpu.temp"), t0, now, step), "power": bucket(series("gpu.power"), t0, now, step)}
            total = self._db.execute("SELECT v FROM metrics WHERE key = 'gpu.mem.total' ORDER BY ts DESC LIMIT 1").fetchone()
            host = {"cpu": bucket(series("cpu"), t0, now, step), "mem": bucket(series("mem.used"), t0, now, step),
                    "net_rx": bucket(rates(series("net.rx")), t0, now, step), "net_tx": bucket(rates(series("net.tx")), t0, now, step)}
            states = self._db.execute("SELECT ts, holder, loaded FROM states WHERE ts >= ? ORDER BY ts", (t0ms,)).fetchall()
            acts = [activity_row(r) for r in self._db.execute(
                "SELECT ts, id, model, path, status, inp, cache, out, pps, tps, dur, cap FROM activity WHERE ts >= ? AND ts <= ? ORDER BY ts DESC, id DESC", (t0ms, t1ms)).fetchall()]
            events = [{"ts": ts / 1000, "kind": k, "text": x} for ts, k, x in self._db.execute(
                "SELECT ts, kind, text FROM events WHERE ts >= ? ORDER BY ts DESC LIMIT 60", (t0ms,)).fetchall()]
        group_of = self.groups()
        return {"available": True, "range": range_s, "since": t0, "until": now, "step": step, "gpu": gpu, "gpu_total_mib": (total[0] / 1048576) if total else None,
                "host": host, "holders": holder_runs(states, now, self.interval), "lanes": lanes(states, acts, group_of, now, self.interval),
                "requests": acts[:ACTIVITY_LIMIT], "totals": totals(acts), "model_totals": model_totals(acts), "models": model_series(acts, t0, now), "events": events, "recorded_since": states[0][0] / 1000 if states else None}


# ------------------------------------------------------------------- parsing and shaping
def activity_row(r) -> dict:
    ts, rid, model, path, status, inp, cache, out, pps, tps, dur, cap = r
    return {"ts": ts / 1000, "id": rid, "model": model, "path": path, "status": status, "new": inp, "cached": cache, "output": out,
            "prefill": pps, "decode": tps, "ms": dur, "capture": bool(cap)}


def extract_metrics(payload: dict) -> list[tuple]:
    """(key, ts_ms, value) rows from a /api/performance answer: the NVIDIA card, the CPU average, memory, and the byte counters of the
    physical network interfaces. The card is found by its name and source, not by its PCI address (which differs between boxes)."""
    if not isinstance(payload, dict):
        return []
    devices = {d.get("id"): d for d in payload.get("devices") or []}
    by_dev: dict = {}
    for s in payload.get("series") or []:
        if isinstance(s, dict) and s.get("t") and s.get("v") and len(s["t"]) == len(s["v"]):
            by_dev.setdefault(s.get("device"), {})[s.get("metric")] = s
    nvidia = next((i for i, d in devices.items() if d.get("kind") == "gpu" and "nvidia" in str(d.get("name", "")).lower()), None)
    if nvidia is None:   # fall back on the source that names the tool
        nvidia = next((dev for dev, m in by_dev.items() if any(s.get("source") == "nvidia-smi" for s in m.values())), None)
    if nvidia is None:   # another vendor: the first GPU llama-swap reports (untested)
        nvidia = next((i for i, d in devices.items() if d.get("kind") == "gpu"), None)
    rows: list[tuple] = []

    def add(key, s, scale=1.0):
        for t, v in zip(s["t"], s["v"]):
            if v is not None:
                rows.append((key, int(t), float(v) * scale))

    for metric, s in (by_dev.get(nvidia) or {}).items():
        add(metric, s)
    system = by_dev.get("system") or {}
    for metric, key in (("mem.used", "mem.used"), ("mem.total", "mem.total"), ("swap.used", "swap.used"), ("load.1m", "load.1m")):
        if metric in system:
            add(key, system[metric])
    cores = [m["cpu.util"] for dev, m in by_dev.items() if str(dev).startswith("cpu:") and "cpu.util" in m]
    if cores:
        n = min(len(s["t"]) for s in cores)
        for i in range(n):
            vals = [s["v"][i] for s in cores if s["v"][i] is not None]
            if vals:
                rows.append(("cpu", int(cores[0]["t"][i]), sum(vals) / len(vals)))
    for metric, key in (("net.recv", "net.rx"), ("net.sent", "net.tx")):
        nets = [m[metric] for dev, m in by_dev.items() if str(dev).startswith("net:") and metric in m and not VIRTUAL_NET.match(str(dev)[4:])]
        if nets:
            n = min(len(s["t"]) for s in nets)
            for i in range(n):
                rows.append((key, int(nets[0]["t"][i]), float(sum(s["v"][i] or 0 for s in nets))))
    return rows


def rates(points: list[tuple]) -> list[tuple]:
    """Per second rates from a byte counter. A counter that went down (a reset) gives no point."""
    out = []
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t1 > t0 and v1 >= v0:
            out.append((t1, (v1 - v0) / ((t1 - t0) / 1000)))
    return out


def bucket(points: list[tuple], t0: float, t1: float, step: float) -> dict:
    """Mean per time bucket: {"t0": start s, "step": s, "v": [value or None]}. None where the bucket has no sample."""
    n = max(1, int(round((t1 - t0) / step)))
    sums, counts = [0.0] * n, [0] * n
    for ts, v in points:
        i = int((ts / 1000 - t0) / step)
        if 0 <= i < n and v is not None:
            sums[i] += v
            counts[i] += 1
    return {"t0": t0, "step": step, "v": [round(s / c, 2) if c else None for s, c in zip(sums, counts)]}


def holder_runs(states: list, now: float, interval: float) -> list[dict]:
    runs: list[dict] = []
    for ts, holder, _ in states:
        t = ts / 1000
        if runs and runs[-1]["kind"] == holder and t - runs[-1]["t1"] <= interval * 3:
            runs[-1]["t1"] = t
        else:
            runs.append({"kind": holder, "t0": t, "t1": t})
    for r in runs:
        r["t1"] = min(now, r["t1"] + interval)
    return runs


def lanes(states: list, acts: list[dict], group_of: dict, now: float, interval: float) -> list[dict]:
    """One lane per model that was resident or got a request in the range: its resident runs and one tick per request."""
    segs: dict[str, list[list]] = {}
    for ts, _, loaded in states:
        t = ts / 1000
        try:
            cur = json.loads(loaded or "{}")
        except ValueError:
            continue
        for model, st in cur.items():
            runs = segs.setdefault(model, [])
            if runs and runs[-1][2] == st and t - runs[-1][1] <= interval * 3:
                runs[-1][1] = t
            else:
                runs.append([t, t, st])
    ticks: dict[str, list[float]] = {}
    for a in acts:
        ticks.setdefault(a["model"], []).append(a["ts"])
    out = []
    for model in sorted(set(segs) | set(ticks)):
        group = group_of.get(model) or dc.PLUGINS.group_of_model(model)
        if model.startswith("manual:"):
            group = "manual"
        runs = [{"t0": a, "t1": min(now, b + interval), "state": st} for a, b, st in segs.get(model, [])]
        out.append({"model": model, "group": group, "kind": "speech" if model == "auto" else KIND_OF_GROUP.get(group, "other"), "runs": runs,
                    "ticks": sorted(ticks.get(model, []))[-300:], "resident_s": sum(r["t1"] - r["t0"] for r in runs if r["state"] == "ready")})
    out.sort(key=lambda x: (-x["resident_s"], x["model"]))
    return out


def totals(acts: list[dict]) -> dict:
    ok = [a for a in acts if a["output"] and a["decode"] and a["decode"] > 0]
    rd = [a["prefill"] for a in acts if a["prefill"] and a["prefill"] > 0]
    return {"requests": len(acts), "errors": sum(1 for a in acts if a["status"] >= 400), "new": sum(a["new"] for a in acts),
            "cached": sum(a["cached"] for a in acts), "output": sum(a["output"] for a in acts),
            "decode_best": max((a["decode"] for a in ok), default=None), "decode_p50": statistics.median([a["decode"] for a in ok]) if ok else None,
            "prefill_best": max(rd, default=None), "prefill_p50": statistics.median(rd) if rd else None}


def _agg(rs: list[dict]) -> dict:
    pf = [a for a in rs if a["prefill"] and a["prefill"] > 0 and a["new"]]
    dc_ = [a for a in rs if a["decode"] and a["decode"] > 0 and a["output"]]
    pf_t, dc_t = sum(a["new"] / a["prefill"] for a in pf), sum(a["output"] / a["decode"] for a in dc_)
    return {"requests": len(rs), "new": sum(a["new"] for a in rs), "cached": sum(a["cached"] for a in rs), "output": sum(a["output"] for a in rs),
            "prefill_avg": sum(a["new"] for a in pf) / pf_t if pf_t else None, "decode_avg": sum(a["output"] for a in dc_) / dc_t if dc_t else None,
            "prefill_tok": sum(a["new"] for a in pf), "prefill_s": pf_t, "decode_tok": sum(a["output"] for a in dc_), "decode_s": dc_t,
            "busy_s": sum((a["ms"] or 0) for a in rs) / 1000, "failed": sum(1 for a in rs if a["status"] >= 400), "last": max((a["ts"] for a in rs), default=None)}


def model_totals(acts: list[dict]) -> dict:
    """Per model and overall: requests, prompt tokens (fresh and reused), tokens written, token weighted average speeds (tokens over the time
    the server spent on them), time the requests took, failures and the last request. Only requests the recorder holds, no estimates."""
    by: dict = {}
    for a in acts:
        by.setdefault(a["model"] or "?", []).append(a)
    return {"models": {m: _agg(rs) for m, rs in by.items()}, "all": _agg(acts)}


def job_state(cfg) -> dict:
    """What the long job is doing: the engine build whose log is being written right now."""
    build = None
    try:
        newest = max((f for f in cfg.build_dir.iterdir() if f.is_file()), key=lambda f: f.stat().st_mtime, default=None)
        if newest is not None and cfg.now() - newest.stat().st_mtime < 120:
            build = newest.name
    except OSError:
        pass
    return {"build": build}


def diff_events(prev: dict, cur: dict) -> list[tuple[str, str]]:
    """The journal lines for what changed between two readings."""
    out: list[tuple[str, str]] = []
    gone = [m for m in prev["loaded"] if m not in cur["loaded"]]
    came = [m for m in cur["loaded"] if m not in prev["loaded"]]
    if gone and came:
        out.append(("swap", f"swap: {', '.join(gone)} out, {', '.join(came)} in"))
    else:
        out += [("unload", f"{m} unloaded") for m in gone]
        out += [("load", f"{m} loading") for m in came if cur["loaded"][m] != "ready"]
        out += [("load", f"{m} loaded") for m in came if cur["loaded"][m] == "ready"]
    out += [("load", f"{m} ready") for m, st in cur["loaded"].items() if st == "ready" and prev["loaded"].get(m) not in (None, "ready")]
    for kind, who in sorted(set(cur["leases"]) - set(prev["leases"])):
        out.append(("lease", f"{kind} lease opened{f' by {who}' if who else ''}"))
    for kind, who in sorted(set(prev["leases"]) - set(cur["leases"])):
        out.append(("lease", f"{kind} lease closed"))
    if cur["rendering"] and not prev["rendering"]:
        out.append(("render", "render started"))
    if prev["rendering"] and not cur["rendering"]:
        out.append(("render", "render finished"))
    pb, cb = prev.get("build"), cur.get("build")
    if cb and not pb:
        out.append(("job", f"build started: {cb}"))
    elif pb and not cb:
        out.append(("job", f"build finished: {pb}"))
    return out


# --------------------------------------------------------------------------------- failures
def failures(state: dict, rec: "Recorder | None" = None, range_s: int = 3600) -> dict:
    """Everything that failed, with when and why, so a page can say it once: failed units (exit code, when), other parts in error, and
    the requests that failed in the range (a count and the newest few)."""
    tabs = (state or {}).get("tabs") or {}
    units = [{"unit": u.get("unit"), "service": u.get("service"), "line": u.get("line"), "exit_code": u.get("exit_code"),
              "at": u.get("failed_at") or u.get("since"), "log": u.get("log") or []}
             for u in (tabs.get("services") or {}).get("units") or [] if u.get("state") == "error"]
    other = [{"part": k, "line": (v.get("status") or {}).get("line")} for k, v in tabs.items()
             if k != "services" and isinstance(v, dict) and (v.get("status") or {}).get("state") == "error"]
    reqs = rec.failed_requests(((state or {}).get("ts") or time.time()) - range_s) if rec else {"count": 0, "last": []}
    return {"units": units, "other": other, "requests": {"range_s": range_s, **reqs}}


def model_series(acts: list[dict], t0: float, t1: float, n: int = 60) -> dict:
    """Per model decode and prefill speed: the mean of the requests that ended in each of n buckets, None where none did. A chart that
    mixes models draws a number that belongs to none of them, so the series are kept apart."""
    step = (t1 - t0) / n
    acc: dict = {}
    for r in acts:
        i = int((r["ts"] - t0) / step)
        if not 0 <= i < n or not r.get("model"):
            continue
        m = acc.setdefault(r["model"], {k: ([0.0] * n, [0] * n) for k in ("decode", "prefill")})
        for k in ("decode", "prefill"):
            v = r.get(k)
            if v and v > 0:
                m[k][0][i] += v
                m[k][1][i] += 1
    return {model: {k: [round(sm / c, 2) if c else None for sm, c in zip(*pair)] for k, pair in series.items()} for model, series in acc.items()}


# --------------------------------------------------------------------------------- holder
def _gib(mb) -> str:
    v = (mb or 0) / 1024
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def holder(state: dict) -> dict:
    """The one answer to "who has the GPU", from one snapshot. Every sentence about the holder on the page (header, sidebar foot, VRAM map,
    Models card, leases, plugin panels, Running now) is read from this object, so they cannot disagree.

    kind: lease, render, speech, text, other, manual or None (free). name: the short label. say and detail: the sentences.
    resident: the GPU models llama-swap has loaded. waiting: who is held back. render: rendering, waiting, loaded or off (from a plugin
    tab's `render` block, dash_plugins). A whole-card lease takes its words from the manifest ([leases.<kind>] label and say)."""
    tabs = (state or {}).get("tabs") or {}
    now = (state or {}).get("ts") or time.time()
    sw, leases_t = tabs.get("llama-swap") or {}, tabs.get("leases") or {}
    rt = next((t["render"] for t in tabs.values() if isinstance(t, dict) and isinstance(t.get("render"), dict)), {})
    gpu = (tabs.get("overview") or {}).get("gpu") or {}
    group_of = {m["model"]: g["name"] for g in sw.get("groups") or [] for m in g.get("members") or []}
    resident = []
    for r in sw.get("running") or []:
        group = r.get("group") or group_of.get(r["model"])
        if group == "cpu":
            continue
        group = group or dc.PLUGINS.group_of_model(r["model"])
        resident.append({"model": r["model"], "group": group, "kind": KIND_OF_GROUP.get(group, "other"), "state": r.get("state") or "ready", "ttl": r.get("ttl"), "since": r.get("since")})
    leases = [le for le in leases_t.get("gpu_leases") or [] if not le.get("ended")]
    whole = next((le for le in leases if le.get("kind") in dc.gpu_lease.WHOLE_CARD), None)
    voice = next((le for le in leases if le.get("kind") == "voice"), None)
    manual = [{"name": p.get("name"), "pid": p.get("pid"), "mb": p.get("mb") or 0, "port": p.get("port")}
              for p in (gpu.get("processes") or []) if p.get("manual") and (p.get("mb") or 0) >= 128]
    man_mb = sum(p["mb"] for p in manual)
    waiting = list(leases_t.get("waiting") or [])
    render_state = rt.get("model_state")
    rendering = bool(rt.get("rendering")) and not whole and not voice   # a lease holds the card alone: nothing renders beside it
    if rendering:
        render = "rendering"
    elif rt.get("waiting"):
        render = "waiting"
    elif rt.get("loaded"):
        render = "loaded"
    else:
        render = "off"
    mtext = f"manual: {manual[0]['name']} pid {manual[0]['pid']}, {_gib(man_mb)} GiB" if manual else ""
    if whole:
        conf = dc.gpu_lease.WHOLE_CARD.get(whole.get("kind"), {})
        h = {"kind": LEASE, "name": conf.get("label", f"{whole.get('kind')} lease"), "say": conf.get("say", f"A {whole.get('kind')} lease holds the card"),
             "detail": f"For {whole.get('holder')}, {int(whole.get('age') or 0)} s so far.", "since": now - (whole.get("age") or 0)}
    elif rendering:
        h = {"kind": RENDER, "name": rt.get("name", "render"), "say": rt.get("say", "An outside job is rendering"), "detail": rt.get("detail", ""), "since": None}
    elif voice:
        h = {"kind": SPEECH, "name": "voice lease", "say": "A voice conversation holds the card",
             "detail": f"For {voice.get('holder')}, {int(voice.get('age') or 0)} s so far.", "since": now - (voice.get("age") or 0)}
    elif resident:
        r0 = resident[0]
        h = {"kind": r0["kind"], "name": r0["model"] if len(resident) == 1 else f"{r0['model']} +{len(resident) - 1}",
             "say": f"{r0['kind'].capitalize()} model loaded", "detail": f"{', '.join(r['model'] for r in resident)}. No lease, it unloads when idle.", "since": r0.get("since")}
    elif manual:
        h = {"kind": "manual", "name": mtext, "say": "A process outside llama-swap holds the card",
             "detail": "; ".join(f"{p['name']} (pid {p['pid']}), {_gib(p['mb'])} GiB" for p in manual) + ". llama-swap did not start it and will not unload it.", "since": None}
    else:
        h = {"kind": None, "name": "free", "say": "The card is free", "detail": "The next request loads its model.", "since": None}
    if manual and h["kind"] != "manual":
        h["name"] += f" + manual {_gib(man_mb)} GiB"
        h["detail"] += " Also on the card, outside llama-swap: " + "; ".join(f"{p['name']} pid {p['pid']}, {_gib(p['mb'])} GiB" for p in manual) + "."
    h.update(resident=resident, waiting=waiting, render=render, rendering=rendering, manual=manual, manual_mb=man_mb, lease=whole or voice,
             render_state=render_state)
    return h


# --------------------------------------------------------------------------------- pulse
def pulse(state: dict, rec: Recorder | None) -> dict:
    """What the model is doing now, from one snapshot plus the finished requests the recorder holds.

    word: Idle, Loading, Reading, Generating, Working (a non text model is busy) or Error.
    Reading versus Generating is an estimate: llama-swap does not say which phase a request is in, so a request in flight for less than
    the model's usual prefill time (its recent new prompt tokens over its prefill speed) counts as reading."""
    tabs = (state or {}).get("tabs") or {}
    sw = tabs.get("llama-swap") or {}
    now = (state or {}).get("ts") or time.time()
    group_of = {}
    for g in sw.get("groups") or []:
        for m in g.get("members") or []:
            group_of[m["model"]] = g["name"]
    for r in sw.get("running") or []:
        if r.get("group"):
            group_of[r["model"]] = r["group"]
    recent = rec.last_requests(40) if rec else []
    inflight = sw.get("inflight") or []
    running = sw.get("running") or []
    loading = [r for r in running if r.get("state") not in ("ready", "stopped", None)]
    stage_resident = sorted({STAGE_OF_GROUP[group_of[r["model"]]] for r in running if r.get("state") == "ready" and group_of.get(r["model"]) in STAGE_OF_GROUP}, key=STAGES.index)
    stage_active: set = set()
    word, model, elapsed, progress, est = "Idle", None, None, None, False
    leases = (tabs.get("leases") or {}).get("gpu_leases") or []
    if any(le["kind"] in dc.gpu_lease.WHOLE_CARD and not le["ended"] for le in leases):
        stage_active.add(LEASE)
    if any(isinstance(t, dict) and (t.get("render") or {}).get("rendering") for t in tabs.values()):
        stage_active.add(RENDER)
    if sw.get("reachable") is False:
        word = "Error"
    elif inflight and not loading:
        r0 = min(inflight, key=lambda r: r.get("started") or now)
        model, elapsed = r0.get("model"), (now - r0["started"]) if r0.get("started") else None
        group = group_of.get(model)
        stage = STAGE_OF_GROUP.get(group)
        if model == "auto":   # the speech router drives a job through ASR, speakers and text: the stage that is resident now is the active one
            stage_active.update([s for s in stage_resident if s in (SPEECH, SPEAKERS, TEXT)] or [SPEECH])
        elif stage:
            stage_active.add(stage)
        mine = [a for a in recent if a["model"] == model]
        if stage == TEXT or (stage is None and mine and mine[0]["decode"]):
            pre = [a["new"] / a["prefill"] for a in mine[:8] if a["prefill"] and a["prefill"] > 0]
            est_pre = statistics.median(pre) if pre else 1.5
            word = "Reading" if elapsed is not None and elapsed < est_pre else "Generating"
        else:
            word = "Working"
        durs = [a["ms"] / 1000 for a in mine[:8] if a["ms"] > 0]
        if durs and elapsed is not None:
            progress, est = min(95.0, 100 * elapsed / max(0.5, statistics.median(durs))), True
    elif loading:   # also when requests wait for it: they are the queue
        word, model = "Loading", loading[0]["model"]
        stage = STAGE_OF_GROUP.get(group_of.get(model))
        if stage:
            stage_active.add(stage)
    elif stage_active:
        word = "Working"
    queued = max(0, len(inflight) - 1) + (len(inflight) if loading and inflight else 0)
    last = recent[0] if recent else None
    last_dec = next((a for a in recent if a["decode"] and a["decode"] > 0), None)
    last_pre = next((a for a in recent if a["prefill"] and a["prefill"] > 0), None)
    err = next((a for a in recent if a["status"] >= 400 and now - a["ts"] < 120), None)
    if word == "Idle" and err:
        word = "Error"
    return {"word": word, "model": model, "elapsed": elapsed, "progress": progress, "progress_estimated": est, "queued": queued,
            "stage_active": sorted(stage_active, key=STAGES.index), "stage_resident": stage_resident, "loading": [r["model"] for r in loading],
            "error": f"{err['model'] or 'request'} failed with {err['status']}" if err else None,
            "decode": {"v": last_dec["decode"], "ts": last_dec["ts"], "model": last_dec["model"], "tokens": last_dec["output"]} if last_dec else None,
            "prefill": {"v": last_pre["prefill"], "ts": last_pre["ts"], "model": last_pre["model"], "new": last_pre["new"], "cached": last_pre["cached"]} if last_pre else None,
            "last": last}

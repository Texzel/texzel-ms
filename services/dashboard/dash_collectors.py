"""The data behind every tab of the stack dashboard. Read only, standard library only.

Each collector takes a `Config` (paths, the llama-swap address, and the two functions that touch the machine: `run` for commands and
`now` for the clock) and a `Ctx` (what one snapshot reads once: llama-swap's running models, its event snapshot, the systemd units) and
returns a plain dict with a `status` ({state, line}) and the data of its tab. State is one of ok, busy, warn, error or muted.

Rules every collector follows:
  * Nothing is written, unloaded, restarted or deleted. The GPU lease files are read here, never through `gpu_lease.active()`, which
    deletes a stale marker.
  * Nothing starts a model. A route behind llama-swap (`/upstream/auto/...`) is asked only while that model is `ready` in
    `/running`.
  * The overlay adds its own parts through dash_plugins.py (tabs, units, kinds, lease extras, redaction, page scripts).
  * Every text that comes from a log, a command or a status file goes through `dash_redact.clean`.
  * A failing source gives an `error` or `muted` status for its tab and never an exception.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import dash_plugins
import dash_redact

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import gpu  # noqa: E402
import gpu_lease  # noqa: E402
import overlay  # noqa: E402

PLUGINS = dash_plugins.REG   # filled at the end of this module (a plugin imports this module)
STATES = ("ok", "busy", "warn", "error", "muted")
TABS = ("overview", "llama-swap", "leases", "router", "services", "builds")
BUILD_FILES = 12
BUILD_TAIL_LINES = 14
SWAP_LOG_LINES = 30


def default_run(argv: list[str], timeout: float = 5.0) -> tuple[int, str]:
    """(return code, stdout). 127 when the program is missing, 124 on a timeout."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except FileNotFoundError:
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, ""
    except OSError:
        return 126, ""


@dataclass
class Config:
    root: Path = REPO
    swap_base: str = "http://127.0.0.1:8090"
    gpu_lease_dir: Path = gpu_lease.LEASE_DIR
    proc: Path = Path("/proc")
    run: Callable[[list[str], float], tuple[int, str]] = default_run
    now: Callable[[], float] = time.time
    http_timeout: float = 2.5
    backend: str = "cuda"                  # scripts/gpu.py; from_env reads the machine's
    controls: bool = False
    token: str = ""
    history_path: Path | None = None      # the recorder's SQLite file; None means no recorder (tests, DASHBOARD_HISTORY=off)
    history_interval: float = 10.0
    cpu_prev: dict = field(default_factory=dict)

    @property
    def build_dir(self) -> Path:
        return self.root / "logs" / "build"

    @classmethod
    def from_env(cls, env=os.environ) -> "Config":
        c = cls(root=Path(env.get("STACK_ROOT") or REPO))
        c.swap_base = env.get("LLAMA_SWAP_URL", c.swap_base).rstrip("/")
        if env.get("GPU_LEASE_DIR"):
            c.gpu_lease_dir = Path(env["GPU_LEASE_DIR"])
        c.backend = gpu.backend()
        c.controls = env.get("DASHBOARD_CONTROLS", "").strip().lower() in ("1", "true", "yes", "on")
        if env.get("DASHBOARD_HISTORY", "on").strip().lower() not in ("0", "off", "false", "no"):
            c.history_path = Path(env["DASHBOARD_HISTORY_DB"]) if env.get("DASHBOARD_HISTORY_DB") else c.root / "logs" / "dashboard" / "history.sqlite"
        c.history_interval = num(env.get("DASHBOARD_HISTORY_INTERVAL"), 10.0) or 10.0
        return c


def status(state: str, line: str) -> dict:
    assert state in STATES, state
    return {"state": state, "line": line}


# ------------------------------------------------------------------ small readers
def http_json(url: str, timeout: float = 2.5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read(2_000_000))


def http_text(url: str, timeout: float = 2.5, limit: int = 400_000) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read(limit).decode("utf-8", "replace")


def read_tail(path: Path, lines: int, max_bytes: int = 24_000) -> list[str]:
    """The last `lines` lines of a text file, reading only its end."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return data.splitlines()[-lines:]


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def parse_ts(value) -> float | None:
    """A systemd or ISO timestamp as epoch seconds: `@1796020659`, `Mon 2026-11-30 11:46:29 IST` or `2026-11-30T12:14:29.876087598+05:30`."""
    if not value or value in ("n/a", "0"):
        return None
    v = str(value).strip()
    if v.startswith("@"):
        try:
            return float(v[1:])
        except ValueError:
            return None
    v = re.sub(r"(\.\d{6})\d+", r"\1", v)   # fromisoformat takes at most 6 fraction digits on older Pythons
    for fn in (lambda s: datetime.fromisoformat(s), lambda s: datetime.strptime(s, "%a %Y-%m-%d %H:%M:%S %Z"),
               lambda s: datetime.strptime(s, "%a %Y-%m-%d %H:%M:%S")):
        try:
            return fn(v).timestamp()
        except ValueError:
            continue
    return None


def num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def port_of(url_or_cmd) -> int | None:
    m = re.search(r":(\d{2,5})(?:/|$)", str(url_or_cmd or ""))
    return int(m[1]) if m else None


# --------------------------------------------------------------- one snapshot's shared reads
@dataclass
class Ctx:
    running: dict | None = None        # model id -> /running entry; None when llama-swap does not answer
    running_error: str = ""
    version: dict | None = None
    events: dict = field(default_factory=dict)   # {"states": {id: {...}}, "inflight": [...], "paused": bool}
    units: dict = field(default_factory=dict)    # unit name -> systemctl properties
    manifest: dict = field(default_factory=dict)
    now: float = 0.0
    deep: set | None = None            # tabs whose routes behind llama-swap may be asked; None means all (tests, one off reads)

    def wants(self, tab: str) -> bool:
        """A request to /upstream/<model>/... counts as use and restarts that model's idle timer, so the router is asked only while
        someone looks at a tab that needs it."""
        return self.deep is None or tab in self.deep

    def ready(self, model: str) -> bool:
        return bool(self.running) and self.running.get(model, {}).get("state") == "ready"


def read_events(base: str, timeout: float = 2.5, want=("modelStatus", "inflight", "pauseChanged")) -> dict:
    """One look at llama-swap's server sent events: the snapshot it sends on connect (model states, requests in flight, pause), then
    the connection is closed. Only whitelisted fields of a request are kept (its headers and body can hold keys and prompts)."""
    out: dict = {"states": {}, "inflight": None, "paused": None}
    seen = set()
    deadline = time.monotonic() + timeout
    try:
        resp = urllib.request.urlopen(f"{base}/api/events", timeout=timeout)
    except Exception:  # noqa: BLE001
        return out
    try:
        while time.monotonic() < deadline and not set(want) <= seen:
            line = resp.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                obj = json.loads(line[5:])
                data = obj.get("data")
                data = json.loads(data) if isinstance(data, str) else data
            except ValueError:
                continue
            kind = obj.get("type")
            seen.add(kind)
            if kind == "modelStatus" and isinstance(data, list):
                out["states"] = {m.get("id"): {"state": m.get("state"), "ready_since": parse_ts(m.get("readySince"))} for m in data if m.get("id")}
            elif kind == "inflight" and isinstance(data, dict):
                out["inflight"] = [{"id": str(r.get("id", "")), "model": r.get("model") or "", "path": r.get("req_path") or "",
                                    "method": r.get("method") or "", "started": parse_ts(r.get("timestamp"))}
                                   for r in data.get("requests") or []]
            elif kind == "pauseChanged" and isinstance(data, dict):
                out["paused"] = bool(data.get("paused"))
    except Exception:  # noqa: BLE001
        pass
    finally:
        try:
            resp.close()
        except Exception:  # noqa: BLE001
            pass
    return out


SHOW_PROPS = "Id,LoadState,ActiveState,SubState,ActiveEnterTimestamp,NRestarts,MainPID,Result,UnitFileState,Type,NextElapseUSecRealtime,LastTriggerUSec,ExecMainStatus,InactiveEnterTimestamp"


def read_units(cfg: Config, names: list[str]) -> dict:
    """systemd user units: name -> {load, active, sub, since, restarts, pid, result, enabled, type, next, last}."""
    if not names:
        return {}
    base = ["systemctl", "--user"]
    rc, out = cfg.run(base + ["--timestamp=unix", "show", "-p", SHOW_PROPS, *names], 5)
    if rc != 0 or not out.strip():
        rc, out = cfg.run(base + ["show", "-p", SHOW_PROPS, *names], 5)
    units = {}
    for block in out.split("\n\n"):
        p = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if not p.get("Id"):
            continue
        units[p["Id"]] = {
            "load": p.get("LoadState"), "active": p.get("ActiveState"), "sub": p.get("SubState"),
            "since": parse_ts(p.get("ActiveEnterTimestamp")), "restarts": int(p["NRestarts"]) if p.get("NRestarts", "").isdigit() else 0,
            "pid": int(p.get("MainPID", "0")) or None if p.get("MainPID", "0").isdigit() else None,
            "result": p.get("Result"), "enabled": p.get("UnitFileState"), "type": p.get("Type"),
            "next": parse_ts(p.get("NextElapseUSecRealtime")), "last": parse_ts(p.get("LastTriggerUSec")),
            "exit_code": int(p["ExecMainStatus"]) if p.get("ExecMainStatus", "").lstrip("-").isdigit() else None,
            "failed_at": parse_ts(p.get("InactiveEnterTimestamp")),
        }
    return units


def load_manifest(cfg: Config) -> dict:
    """The manifest as bin/stack sees it: manifest.toml with the overlay and stack.local.toml merged in (scripts/overlay.py)."""
    try:
        return overlay.load_manifest(cfg.root)
    except (OSError, ValueError, SystemExit):
        try:
            return tomllib.loads((cfg.root / "manifest.toml").read_text())
        except (OSError, ValueError):
            return {}


def declared_units(manifest: dict) -> list[dict]:
    """The systemd units the manifest declares, as bin/stack names them: [{service, description, unit, kind, port}], plus the
    [check] extra_units. A service started by llama-swap (`managed_by`) or retired has none."""
    out = []
    for name, s in (manifest.get("services") or {}).items():
        if s.get("managed_by") or s.get("retired"):
            continue
        u = s.get("unit", name)
        kinds = [("service", u + ".service")]
        if s.get("socket"):
            kinds.insert(0, ("socket", u + ".socket"))
        if s.get("timer"):
            kinds.insert(0, ("timer", u + ".timer"))
        for kind, unit in kinds:
            out.append({"service": name, "description": s.get("description", ""), "unit": unit, "kind": kind,
                        "oneshot": bool(s.get("oneshot")), "port": s.get("port"), "lan": bool(s.get("lan"))})
    for unit in (manifest.get("check") or {}).get("extra_units", []):
        out.append({"service": unit.rsplit(".", 1)[0], "description": "started outside the manifest, checked at boot", "unit": unit,
                    "kind": "service", "oneshot": False, "port": None, "lan": False})
    return out


def build_ctx(cfg: Config, deep: set | None = None) -> Ctx:
    ctx = Ctx(now=cfg.now(), manifest=load_manifest(cfg), deep=deep)
    names = [d["unit"] for d in declared_units(ctx.manifest)] + PLUGINS.units

    def get_running():
        try:
            return http_json(f"{cfg.swap_base}/running", cfg.http_timeout)
        except Exception as e:  # noqa: BLE001
            return e

    def get_version():
        try:
            return http_json(f"{cfg.swap_base}/api/version", cfg.http_timeout)
        except Exception:  # noqa: BLE001
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_run, f_ver = pool.submit(get_running), pool.submit(get_version)
        f_ev = pool.submit(read_events, cfg.swap_base, cfg.http_timeout)
        f_units = pool.submit(read_units, cfg, list(dict.fromkeys(names)))
        run = f_run.result()
        ctx.version, ctx.events, ctx.units = f_ver.result(), f_ev.result(), f_units.result()
    if isinstance(run, Exception):
        ctx.running, ctx.running_error = None, f"{type(run).__name__}"
    else:
        ctx.running = {m.get("model"): m for m in run.get("running", []) if m.get("model")}
    return ctx


# ------------------------------------------------------------------------ overview
def parse_csv_numbers(line: str) -> list:
    return [None if x.strip() in ("", "[N/A]", "N/A", "[Not Supported]") else num(x.strip(), x.strip()) for x in line.split(",")]


def read_gpu(cfg: Config, ctx: Ctx) -> dict:
    """The card, through scripts/gpu.py. CUDA gives the full set (utilisation, temperature, power, fan, compute processes); every other
    backend gives the memory only, from its own reader."""
    if cfg.backend != "cuda":
        c = gpu.card(cfg.backend)
        if c is None:
            return {"available": False, "reason": f"the {cfg.backend} backend's memory cannot be read"}
        return {"available": True, "name": c["name"], "used_mb": c["used_mb"], "total_mb": c["total_mb"], "free_mb": c["free_mb"], "util_pct": None,
                "temp_c": None, "power_w": None, "power_limit_w": None, "fan_pct": None, "processes": [], "reader": c["reader"]}
    rc, out = gpu.nvidia_stats(cfg.run)
    if rc != 0 or not out.strip():
        why = "nvidia-smi is not installed" if rc == 127 else "nvidia-smi did not answer"
        return {"available": False, "reason": why}
    f = parse_csv_numbers(out.splitlines()[0])
    f += [None] * (9 - len(f))
    card = {"available": True, "name": str(f[0]), "used_mb": f[1], "total_mb": f[2], "free_mb": f[3], "util_pct": f[4], "temp_c": f[5],
            "power_w": f[6], "power_limit_w": f[7], "fan_pct": f[8], "processes": []}
    gpu_info = card
    rc, out = gpu.nvidia_apps(cfg.run)
    ports = {port_of(m.get("proxy")): mid for mid, m in (ctx.running or {}).items() if m.get("proxy")}
    for line in out.splitlines() if rc == 0 else []:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid, name, mem = int(parts[0]), ",".join(parts[1:-1]), num(parts[-1], 0)
        argv = read_cmdline(cfg, pid)
        port = next((int(argv[i + 1]) for i, a in enumerate(argv[:-1]) if a == "--port" and argv[i + 1].isdigit()), None)
        model = ports.get(port)
        # a process that is no llama-swap model and not under llama-swap is somebody's own (a llama-server started by hand, a notebook)
        gpu_info["processes"].append({"pid": pid, "name": os.path.basename(name) or name, "mb": mem, "model": model, "port": port,
                                      "manual": model is None and not is_swap_child(cfg, pid)})
    gpu_info["processes"].sort(key=lambda p: -(p["mb"] or 0))
    return gpu_info


def is_swap_child(cfg: Config, pid: int, depth: int = 8) -> bool:
    """Whether `pid` runs under llama-swap (through gpu-guard.sh, env and the like): its ancestors, read from /proc, include llama-swap."""
    cur = pid
    for _ in range(depth):
        try:
            stat = (cfg.proc / str(cur) / "stat").read_text()
            ppid = int(stat[stat.rindex(")") + 2:].split()[1])
            if ppid <= 1:
                return False
            if (cfg.proc / str(ppid) / "comm").read_text().strip().startswith("llama-swap"):
                return True
        except (OSError, ValueError, IndexError):
            return False
        cur = ppid
    return False


def read_cmdline(cfg: Config, pid: int) -> list[str]:
    try:
        return (cfg.proc / str(pid) / "cmdline").read_bytes().decode("utf-8", "replace").split("\0")
    except OSError:
        return []


def read_memory(cfg: Config) -> dict:
    info = {}
    try:
        for line in (cfg.proc / "meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            info[k] = int(v.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return {"available": False}
    total, avail = info.get("MemTotal", 0), info.get("MemAvailable", info.get("MemFree", 0))
    st, sf = info.get("SwapTotal", 0), info.get("SwapFree", 0)
    return {"available": True, "total": total, "used": total - avail, "free": avail, "swap_total": st, "swap_used": st - sf}


def read_cpu(cfg: Config) -> dict:
    out = {"cores": os.cpu_count(), "load": None, "util_pct": None}
    try:
        out["load"] = [float(x) for x in (cfg.proc / "loadavg").read_text().split()[:3]]
        vals = [int(x) for x in (cfg.proc / "stat").read_text().splitlines()[0].split()[1:]]
        idle, total = vals[3] + (vals[4] if len(vals) > 4 else 0), sum(vals)
        prev = cfg.cpu_prev.get("v")
        cfg.cpu_prev["v"] = (idle, total)
        if prev and total > prev[1]:
            out["util_pct"] = round(100 * (1 - (idle - prev[0]) / (total - prev[1])), 1)
    except (OSError, ValueError, IndexError):
        pass
    return out


def read_disk(cfg: Config) -> dict:
    path = cfg.root if cfg.root.exists() else Path.home()
    try:
        du = shutil.disk_usage(path)
    except OSError:
        return {"available": False}
    return {"available": True, "path": str(path), "total": du.total, "free": du.free, "used": du.used}


def gb(n) -> str:
    return f"{(n or 0) / 1e9:.1f} GB"


def collect_overview(cfg: Config, ctx: Ctx, others: dict) -> dict:
    gpu, mem, cpu, disk = read_gpu(cfg, ctx), read_memory(cfg), read_cpu(cfg), read_disk(cfg)
    notes: list[tuple[str, str]] = []
    if gpu.get("available"):
        used_pct = 100 * (gpu["used_mb"] or 0) / (gpu["total_mb"] or 1)
        if used_pct > 92:
            notes.append(("warn", f"GPU memory {used_pct:.0f}% used"))
        temp = gpu["temp_c"] or 0
        if temp >= 88:
            notes.append(("error", f"GPU at {temp:.0f} C"))
        elif temp >= 80:
            notes.append(("warn", f"GPU at {temp:.0f} C"))
    if mem.get("available") and mem["free"] < 1.5e9:
        notes.append(("warn", f"only {gb(mem['free'])} RAM available"))
    if disk.get("available"):
        free_pct = disk["free"] / disk["total"]
        if free_pct < 0.10:
            notes.append(("error", f"disk {free_pct:.0%} free"))
        elif free_pct < 0.15:
            notes.append(("warn", f"disk {free_pct:.0%} free"))
    state = max((n[0] for n in notes), key=STATES.index, default="ok")
    line = "; ".join(n[1] for n in notes) if notes else "hardware within limits"
    return {"status": status(state, line), "gpu": gpu, "memory": mem, "cpu": cpu, "disk": disk,
            "tabs": {t: others[t]["status"] for t in TABS if t in others}}


# --------------------------------------------------------------------- llama-swap
def parse_swap_config(text: str) -> dict:
    """models (ttl, aliases) and groups (exclusive, persistent, swap, members) of a llama-swap config, read with a small line parser
    (no YAML library): the layout of templates/llama-swap/llama-swap.yaml, two space indent, one key per line, lists on one line."""
    models: dict = {}
    groups: dict = {}
    macros: dict = {}
    section, cur = None, None
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        top = re.match(r"^([a-zA-Z_]+):\s*(.*)$", raw)
        if top:
            section, cur = top[1], None
            continue
        if section == "macros":
            mm = re.match(r"^  ([A-Za-z0-9_-]+):\s+(\S.*?)\s*$", raw)
            if mm:
                macros[mm[1]] = mm[2]
            continue
        ent = re.match(r'^  "?([^"\s:#][^":#]*?)"?:\s*(?:#.*)?$', raw)
        if ent and section in ("models", "groups"):
            cur = ent[1]
            (models if section == "models" else groups)[cur] = {}
            continue
        field_ = re.match(r"^    ([a-z_]+):\s*(.*?)\s*$", raw)
        if field_ and cur and section in ("models", "groups"):
            key, val = field_[1], field_[2]
            target = (models if section == "models" else groups)[cur]
            if val.startswith("["):
                try:
                    target[key] = json.loads(re.match(r"\[.*?\]", val)[0])
                except (ValueError, TypeError):
                    pass
            elif key == "cmd":
                target[key] = val
            elif val in ("true", "false"):
                target[key] = val == "true"
            elif re.fullmatch(r"-?\d+", val):
                target[key] = int(val)
    return {"models": models, "groups": groups, "macros": macros}


def expand_cmd(cmd: str, macros: dict) -> str:
    """A model's cmd with its ${macro} references replaced (nested ones too), so its flags can be read. ${PORT} stays."""
    for _ in range(4):
        new = re.sub(r"\$\{([A-Za-z0-9_-]+)\}", lambda m: macros.get(m[1], m[0]), cmd)
        if new == cmd:
            break
        cmd = new
    return cmd


def cmd_essentials(cmd: str) -> dict:
    """What a model's command line says that matters on a page: weight file, context, KV type, slots, MTP, chat template, and which
    layers keep their expert tensors in host memory (an -ot override to CPU, read by testing the pattern against blk.N tensor names)."""
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = cmd.split()

    def val(*names):
        for i, t in enumerate(toks[:-1]):
            if t in names:
                return toks[i + 1]
        return None

    def base(p):
        return re.split(r"[/:]", p.strip("{}"))[-1] if p else None

    def as_int(v):
        return int(v) if v and re.fullmatch(r"-?\d+", v) else None

    ctk, ctv = val("-ctk", "--cache-type-k"), val("-ctv", "--cache-type-v")
    spec = val("--spec-type")
    host_layers = []
    for i, t in enumerate(toks[:-1]):
        if t in ("-ot", "--override-tensor"):
            pat, _, buf = toks[i + 1].rpartition("=")
            if buf.upper() == "CPU":
                try:
                    rx = re.compile(pat)
                except re.error:
                    continue
                host_layers += [n for n in range(200) if rx.search(f"blk.{n}.ffn_up_exps.weight")]
    spans, start = [], None
    for n in sorted(set(host_layers)):
        if start is not None and n == prev + 1:
            prev = n
            continue
        if start is not None:
            spans.append((start, prev))
        start = prev = n
    if start is not None:
        spans.append((start, prev))
    return {"file": base(val("-m", "--model")), "ctx": as_int(val("-c", "--ctx-size")), "kv": (ctk if ctk == ctv else f"{ctk}/{ctv}") if ctk or ctv else None,
            "slots": as_int(val("-np", "--parallel")), "batch": as_int(val("-ub", "--ubatch-size")), "mtp": bool(spec and "mtp" in spec),
            "draft_max": as_int(val("--spec-draft-n-max")), "template": base(val("--chat-template-file")), "vision": "--mmproj" in toks,
            "ngl": val("-ngl", "--gpu-layers", "--n-gpu-layers"), "host_layers": ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in spans) or None}


def parse_slot(slot: dict, prev: dict | None, now: float) -> dict:
    """One llama-server slot (b12855) as the page needs it. The server reports n_prompt_tokens (the whole sequence so far: prompt plus tokens
    written), n_prompt_tokens_processed (prompt tokens run through the model for this task), n_prompt_tokens_cache (prompt tokens reused from
    the KV cache) and next_token.n_decoded. It reports no draft acceptance and no timings. The rate is read from two samples."""
    nt = (slot.get("next_token") or [{}])[0] if isinstance(slot.get("next_token"), list) else (slot.get("next_token") or {})
    seq, proc, cache = (int(slot.get(k) or 0) for k in ("n_prompt_tokens", "n_prompt_tokens_processed", "n_prompt_tokens_cache"))
    dec = int(nt.get("n_decoded") or 0)
    done = proc + cache
    processing = bool(slot.get("is_processing"))
    phase = "idle" if not processing else "reading" if seq - done > dec else "generating"
    rate = None
    task = slot.get("id_task")
    if phase == "generating" and prev and prev.get("task") == task and dec > prev.get("dec", 0) and now > prev.get("t", now):
        rate = (dec - prev["dec"]) / (now - prev["t"])
    return {"phase": phase, "n_ctx": slot.get("n_ctx"), "context_used": seq or None, "prompt_total": seq if phase == "reading" else done,
            "prompt_done": done if phase == "reading" else None, "reused": cache, "fresh": proc, "decoded": dec if phase == "generating" else 0,
            "rate": rate, "speculative": bool(slot.get("speculative")), "task": task, "_dec": dec}


_SLOT_PREV: dict = {}


def read_slots(cfg: "Config", model: str) -> dict:
    """The loaded model's slot, read through llama-swap (/upstream/<model>/slots). A request to /upstream restarts the model's idle timer
    and would start nothing, so it is made only for a model that is ready and has a request in flight, never to look at an idle one."""
    out: dict = {"model": model, "available": False}
    try:
        run = http_json(f"{cfg.swap_base}/running", cfg.http_timeout)
    except Exception:  # noqa: BLE001
        return {**out, "reason": "llama-swap does not answer"}
    ent = next((m for m in run.get("running", []) if m.get("model") == model), None)
    if not ent or ent.get("state") != "ready":
        return {**out, "reason": "not loaded"}
    ev = read_events(cfg.swap_base, cfg.http_timeout, want=("inflight",))
    if not any(r["model"] == model for r in ev.get("inflight") or []):
        return {**out, "reason": "idle", "processing": False}
    try:
        slots = http_json(f"{cfg.swap_base}/upstream/{urllib.parse.quote(model, safe='')}/slots", cfg.http_timeout)
    except Exception:  # noqa: BLE001
        return {**out, "reason": "no slots route", "processing": True}
    if not isinstance(slots, list) or not slots:
        return {**out, "reason": "no slots", "processing": True}
    slot = next((s for s in slots if s.get("is_processing")), slots[0])
    now = time.monotonic()
    parsed = parse_slot(slot, _SLOT_PREV.get(model), now)
    _SLOT_PREV[model] = {"task": parsed["task"], "dec": parsed.pop("_dec"), "t": now}
    return {**out, "available": True, "processing": True, **parsed}


def swap_config(cfg: Config, ctx: Ctx) -> tuple[dict, str]:
    name = "llama-swap"
    for path in (cfg.root / "generated" / "llama-swap" / f"{name}.yaml", REPO / "templates" / "llama-swap" / "llama-swap.yaml"):
        try:
            return parse_swap_config(path.read_text()), str(path.relative_to(cfg.root) if path.is_relative_to(cfg.root) else path)
        except OSError:
            continue
    return {"models": {}, "groups": {}}, ""


def collect_swap(cfg: Config, ctx: Ctx) -> dict:
    parsed, source = swap_config(cfg, ctx)
    group_of = {m: g for g, spec in parsed["groups"].items() for m in spec.get("members", [])}
    if ctx.running is None:
        return {"status": status("error", f"llama-swap does not answer ({ctx.running_error})"), "reachable": False, "base": cfg.swap_base,
                "groups": [], "models": [], "running": [], "inflight": [], "log": [], "config_source": source}
    now = ctx.now
    running = []
    for mid, m in ctx.running.items():
        ev = ctx.events.get("states", {}).get(mid, {})
        running.append({"model": mid, "state": m.get("state"), "group": group_of.get(mid), "port": port_of(m.get("proxy")), "ttl": m.get("ttl"),
                        "since": ev.get("ready_since"), "age": (now - ev["ready_since"]) if ev.get("ready_since") else None})
    running.sort(key=lambda r: r["model"])
    groups = [{"name": g, "exclusive": spec.get("exclusive"), "persistent": spec.get("persistent"), "swap": spec.get("swap"),
               "members": [{"model": mm, "state": (ctx.running.get(mm) or {}).get("state") or "stopped"} for mm in spec.get("members", [])]}
              for g, spec in parsed["groups"].items()]
    inflight = []
    for r in ctx.events.get("inflight") or []:
        inflight.append({**r, "elapsed": (now - r["started"]) if r["started"] else None})
    try:
        log = dash_redact.clean_lines(http_text(f"{cfg.swap_base}/logs", cfg.http_timeout).splitlines()[-SWAP_LOG_LINES:])
    except Exception:  # noqa: BLE001
        log = []
    macros = parsed.get("macros", {})
    models = [{"model": mid, "ttl": spec.get("ttl"), "group": group_of.get(mid), "aliases": spec.get("aliases", []),
               "cmd": dash_redact.clean(spec.get("cmd", ""))[:900], "spec": cmd_essentials(expand_cmd(spec.get("cmd", ""), macros))} for mid, spec in parsed["models"].items()]
    paused = ctx.events.get("paused")
    busy = [r for r in inflight]
    loaded = [r["model"] for r in running]
    if paused:
        st = status("warn", "llama-swap is paused")
    elif busy:
        st = status("busy", f"{len(busy)} {'request' if len(busy) == 1 else 'requests'} in flight, {', '.join(loaded) or 'no model loaded'}")
    elif loaded:
        st = status("ok", f"{len(loaded)} loaded: {', '.join(loaded)}")
    else:
        st = status("ok", "no model loaded, idle")
    return {"status": st, "reachable": True, "base": cfg.swap_base, "version": (ctx.version or {}).get("version"),
            "build_date": (ctx.version or {}).get("build_date"), "commit": (ctx.version or {}).get("commit"), "paused": paused,
            "running": running, "groups": groups, "models": models, "inflight": inflight, "log": log, "config_source": source,
            "recent_note": "llama-swap v278 keeps no list of finished requests over its API: this shows the requests in flight and its own log."}


# ------------------------------------------------------------------------ leases
def read_gpu_leases(cfg: Config) -> list[dict]:
    """The open and the ended-but-not-yet-cleaned GPU lease markers, read without deleting anything."""
    d, out = cfg.gpu_lease_dir, []
    if not d.is_dir():
        return out
    now = cfg.now()
    for f in sorted(d.glob("*.json")):
        lease = read_json(f)
        if not isinstance(lease, dict):
            continue
        try:
            why = gpu_lease.stale(lease, now)
            created, last_turn, last_beat = lease["created"], lease["last_turn"], lease["last_beat"]
            max_idle, max_total = lease["max_idle_s"], lease["max_total_s"]
        except (KeyError, TypeError):
            continue
        beat_age = now - last_beat
        out.append({"id": lease.get("id"), "kind": lease.get("kind", gpu_lease.KIND), "holder": lease.get("holder"), "models": lease.get("models", []),
                    "language": lease.get("language"), "age": now - created, "idle": now - last_turn, "beat_age": beat_age,
                    "beats_missed": int(beat_age // gpu_lease.BEAT_S), "beats_allowed": gpu_lease.MISSED_BEATS,
                    "idle_left": max(0.0, max_idle - (now - last_turn)), "total_left": max(0.0, max_total - (now - created)),
                    "max_idle_s": max_idle, "max_total_s": max_total, "ended": why})
    return out


def router_idle(cfg: Config, ctx: Ctx) -> dict | None:
    if not ctx.ready("auto") or not (ctx.wants("router") or ctx.wants("leases")):
        return None
    try:
        return http_json(f"{cfg.swap_base}/upstream/auto/idle", cfg.http_timeout)
    except Exception:  # noqa: BLE001
        return None


def collect_leases(cfg: Config, ctx: Ctx) -> dict:
    leases = read_gpu_leases(cfg)
    idle = router_idle(cfg, ctx)
    warm = {}
    if ctx.ready("auto") and ctx.wants("leases") and any(not le["ended"] for le in leases):   # warm state, from the router that owns the writes
        try:
            for item in http_json(f"{cfg.swap_base}/upstream/auto/v1/lease", cfg.http_timeout).get("leases", []):
                warm[item.get("id")] = item.get("warm")
        except Exception:  # noqa: BLE001
            pass
    for lease in leases:
        lease["warm"] = warm.get(lease["id"])
    open_leases = [le for le in leases if not le["ended"]]
    # Who holds the card, then who waits (inferred: no component exposes an ordered queue).
    holders = [{"who": le["holder"], "what": f"{le['kind']} lease", "since": cfg.now() - le["age"]} for le in open_leases]
    waiting, busy_lines, extra = [], [], {}
    for fn in PLUGINS.leases_fns:   # an overlay's outside workloads (their markers, their renders)
        got = fn(cfg, ctx, open_leases) or {}
        holders += got.get("holders", [])
        waiting += got.get("waiting", [])
        busy_lines += [got["busy_line"]] if got.get("busy_line") else []
        extra.update(got.get("data", {}))
    for reason in (idle or {}).get("reasons", []):
        waiting.append({"who": "router", "why": reason})
    if open_leases:
        codes = " / ".join(["voice_lease"] + [f"{k}_lease" for k in gpu_lease.WHOLE_CARD])
        waiting.append({"who": "memos, summaries, asr-preload, Parakeet on the GPU", "why": f"refused or held back while a lease is open (503 {codes})"})
    if any(le["ended"] for le in leases):
        st = status("warn", "a lease marker has ended and is not cleaned up yet")
    elif open_leases:
        st = status("busy", "; ".join(f"{le['kind']} lease: {le['holder']}" for le in open_leases))
    elif busy_lines:
        st = status("busy", busy_lines[0])
    else:
        st = status("ok", "no leases, the card is free to schedule")
    return {"status": st, "gpu_leases": leases, "gpu_lease_dir": str(cfg.gpu_lease_dir), **extra,
            "holders": holders, "waiting": waiting, "waiting_note": "inferred from the markers and the router's /idle reasons; llama-swap's own queue is not exposed"}


# -------------------------------------------------------------------------- router
def collect_router(cfg: Config, ctx: Ctx) -> dict:
    if ctx.running is None:
        return {"status": status("error", "llama-swap does not answer, so the router cannot be asked"), "loaded": False}
    entry = ctx.running.get("auto")
    if not entry:
        return {"status": status("muted", "not loaded (starts on the first speech request, unloads after 5 minutes)"), "loaded": False}
    if entry.get("state") != "ready":
        return {"status": status("busy", f"router is {entry.get('state')}"), "loaded": True, "state": entry.get("state")}
    jobs = [{**r, "elapsed": (ctx.now - r["started"]) if r.get("started") else None} for r in ctx.events.get("inflight") or [] if r.get("model") == "auto"]
    if not ctx.wants("router"):   # asking /upstream/auto/health would restart the router's idle timer: only while the Router tab is open
        st = status("busy", f"loaded, {len(jobs)} {'request' if len(jobs) == 1 else 'requests'} in flight") if jobs else status("ok", "loaded (open this tab for its health)")
        return {"status": st, "loaded": True, "state": "ready", "health": None, "jobs": jobs, "idle": None,
                "since": (ctx.events.get("states", {}).get("auto") or {}).get("ready_since")}
    try:
        health = http_json(f"{cfg.swap_base}/upstream/auto/health", cfg.http_timeout)
    except Exception as e:  # noqa: BLE001
        return {"status": status("error", f"router is loaded but /health failed ({type(e).__name__})"), "loaded": True}
    idle = router_idle(cfg, ctx) or {}
    oom = health.get("oom") or {}
    active = idle.get("active", health.get("active", 0)) or 0
    if health.get("status") != "ok":
        st = status("error", f"router says {health.get('status')}")
    elif oom.get("fits") is False:
        st = status("warn", "the OOM breaker is open (a stage does not fit the card)")
    elif active or jobs:
        st = status("busy", f"{max(active, len(jobs))} speech job(s) in flight")
    else:
        st = status("ok", "healthy, idle")
    return {"status": st, "loaded": True, "state": "ready", "since": (ctx.events.get("states", {}).get("auto") or {}).get("ready_since"),
            "health": {k: health.get(k) for k in ("status", "version", "speech_model", "translate_model", "speakers_model", "active", "oom", "devices", "device", "word_timing")},
            "idle": idle, "jobs": jobs}


# ---------------------------------------------------------------- units: services
def unit_row(d: dict, u: dict | None) -> dict:
    row = {**d, "present": bool(u) and u.get("load") == "loaded"}
    if not u or u.get("load") != "loaded":
        return {**row, "state": "error", "line": "not installed (stack install has not linked it)", "active": None}
    active, result = u.get("active"), u.get("result")
    row.update({k: u.get(k) for k in ("sub", "since", "restarts", "pid", "enabled", "next", "last", "result", "exit_code", "failed_at")}, active=active)
    if d["kind"] == "service" and (d["oneshot"] or u.get("type") == "oneshot"):
        ok = active in ("active", "activating") or (active == "inactive" and result == "success")
        row.update(state="ok" if ok else "error", line=("running" if active == "active" else "last run ok") if ok else f"{active}, result {result}")
    elif active == "active":
        if u.get("restarts"):
            row.update(state="warn", line=f"running, restarted {u['restarts']} {'time' if u['restarts'] == 1 else 'times'}")
        else:
            row.update(state="ok", line="running")
    else:
        row.update(state="error", line=f"{active} ({u.get('sub')}), result {result}")
    return row


def collect_services(cfg: Config, ctx: Ctx) -> dict:
    declared = declared_units(ctx.manifest)
    rows = [unit_row(d, ctx.units.get(d["unit"])) for d in declared]
    managed = []
    for name, s in (ctx.manifest.get("services") or {}).items():
        if s.get("managed_by") and not s.get("retired"):
            mid = s.get("model", name)
            managed.append({"service": name, "description": s.get("description", ""), "managed_by": s["managed_by"], "model": mid,
                            "state": (ctx.running or {}).get(mid, {}).get("state", "stopped")})
    if not declared:
        return {"status": status("muted", "manifest.toml not found, no units to show"), "units": [], "managed": []}
    bad = [r for r in rows if r["state"] == "error"]
    warn = [r for r in rows if r["state"] == "warn"]
    for r in bad:
        if r.get("present") and r["unit"] not in PLUGINS.units:   # a plugin's unit: its journal is the plugin's business
            rc, out = cfg.run(["journalctl", "--user", "-u", r["unit"], "-n", "3", "--no-pager", "-o", "cat"], 5)
            r["log"] = dash_redact.clean_lines(out.splitlines()[-3:], 200) if rc == 0 else []
    if bad:
        st = status("error", f"{len(bad)} of {len(rows)} {'unit' if len(rows) == 1 else 'units'} down: {', '.join(r['unit'] for r in bad[:4])}")
    elif warn:
        st = status("warn", f"{len(warn)} {'unit' if len(warn) == 1 else 'units'} restarted: {', '.join(r['unit'] for r in warn[:4])}")
    else:
        st = status("ok", f"all {len(rows)} units up")
    return {"status": st, "units": rows, "managed": managed}


# ----------------------------------------------------------------------------- builds
def collect_builds(cfg: Config, ctx: Ctx) -> dict:
    d = cfg.build_dir
    if not d.is_dir():
        return {"status": status("muted", "no build logs (logs/build/)"), "files": []}
    items = []
    for f in d.iterdir():
        try:
            if f.is_file():
                st = f.stat()
                items.append((st.st_mtime, f, st.st_size))
        except OSError:
            continue
    items.sort(key=lambda x: -x[0])
    files = []
    for mtime, f, size in items[:BUILD_FILES]:
        is_text = f.suffix in (".log", ".out", ".txt", ".err")
        files.append({"name": f.name, "size": size, "mtime": mtime, "age": ctx.now - mtime,
                      "tail": dash_redact.clean_lines(read_tail(f, BUILD_TAIL_LINES)) if is_text else None})
    if not files:
        return {"status": status("muted", "logs/build/ is empty"), "files": []}
    newest = files[0]
    recent = newest["age"] < 120
    return {"status": status("busy" if recent else "ok", f"{'writing' if recent else 'latest'}: {newest['name']}"), "files": files, "count": len(items)}


# ---------------------------------------------------------------------------- snapshot
COLLECTORS: dict[str, Callable] = {"llama-swap": collect_swap, "leases": collect_leases, "router": collect_router,
                                   "services": collect_services, "builds": collect_builds}


def safe(name: str, fn: Callable, *args) -> dict:
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001  a broken collector must not take the page down
        return {"status": status("error", f"{name} collector failed: {type(e).__name__}: {dash_redact.clean(str(e))[:120]}")}


def snapshot(cfg: Config, deep: set | None = None) -> dict:
    ctx = build_ctx(cfg, deep)
    with ThreadPoolExecutor(max_workers=len(COLLECTORS)) as pool:
        futs = {name: pool.submit(safe, name, fn, cfg, ctx) for name, fn in COLLECTORS.items()}
        tabs = {name: f.result() for name, f in futs.items()}
    tabs["overview"] = safe("overview", collect_overview, cfg, ctx, tabs)
    host = os.uname().nodename
    return {"ts": ctx.now, "host": host, "swap_base": cfg.swap_base, "controls": {"enabled": cfg.controls}, "tabs": tabs}


# ------------------------------------------------------------------- the overlay's plugins
BASE_TABS, BASE_COLLECTORS = TABS, dict(COLLECTORS)


def use_plugins(*modules) -> None:
    """Register plugin modules (besides the overlay's) and refresh the parts list. With no module: only refresh. Tests use it."""
    global TABS
    for mod in modules:
        mod.register(PLUGINS)
    TABS = BASE_TABS + tuple(t for t in PLUGINS.tabs if t not in BASE_TABS)
    COLLECTORS.clear()
    COLLECTORS.update(BASE_COLLECTORS, **PLUGINS.tabs)


def clear_plugins() -> None:
    PLUGINS.clear()
    use_plugins()


dash_plugins.load()
use_plugins()

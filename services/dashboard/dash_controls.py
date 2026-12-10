"""The few actions the dashboard may take, and only when DASHBOARD_CONTROLS=1.

A fixed table, never a command from the browser: the request names an action id and a target from this table, and the command is built
here. Restarts go through `bin/stack restart`, which holds back llama-swap while a busy hook of the overlay answers and is never
given `--force`.
"""

from __future__ import annotations

import subprocess
import sys
import threading

import dash_collectors as dc
import dash_redact

RESTART_TIMEOUT_S = 120
OUTPUT_LIMIT = 2000
_lock = threading.Lock()


def restartable(manifest: dict) -> list[str]:
    """Manifest services that are a plain long running unit: not started by llama-swap, not retired, not a timer or a one shot, and not
    the dashboard itself (a restart would kill the request that asked for it)."""
    return [n for n, s in (manifest.get("services") or {}).items()
            if not s.get("managed_by") and not s.get("retired") and not s.get("oneshot") and not s.get("timer") and not s.get("socket") and n != "dashboard"]


def actions(cfg: dc.Config, manifest: dict) -> list[dict]:
    """Every action the page may offer: {id, label, command (shown in the confirm step), note}."""
    out = [{"id": f"restart:{n}", "label": f"Restart {n}", "command": f"bin/stack restart {n}",
            "note": "Refused by bin/stack while a busy hook says the card is in use." if n == "llama-swap" else "Restarts the unit."}
           for n in restartable(manifest)]
    return out


def argv_for(cfg: dc.Config, action_id: str) -> list[str] | None:
    if action_id.startswith("restart:"):
        target = action_id.split(":", 1)[1]
        if target in restartable(dc.load_manifest(cfg)):
            return [sys.executable, str(cfg.root / "bin" / "stack"), "restart", target]
        return None
    return None


def run(cfg: dc.Config, action_id: str, runner=subprocess.run) -> dict:
    """Run one action. {ok, code, output} or {ok: False, error}. One action at a time."""
    argv = argv_for(cfg, str(action_id))
    if argv is None:
        return {"ok": False, "error": "unknown action"}
    if not _lock.acquire(blocking=False):
        return {"ok": False, "error": "another action is running", "busy": True}
    try:
        r = runner(argv, capture_output=True, text=True, timeout=RESTART_TIMEOUT_S)
        text = dash_redact.clean(((r.stdout or "") + (r.stderr or "")).strip())[:OUTPUT_LIMIT]
        return {"ok": r.returncode == 0, "code": r.returncode, "output": text, "action": action_id}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timed out after {RESTART_TIMEOUT_S} s", "action": action_id}
    except OSError as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "action": action_id}
    finally:
        _lock.release()

#!/usr/bin/env python3
"""The stack dashboard: one page with a tab per part of the stack, on port 8096. Standard library only, no CDN, works offline.

  GET  /                the page (static/index.html, app.css, app.js)
  GET  /plugins.js, /plugins.css   the page scripts and styles of the overlay's dashboard plugins (empty without an overlay)
  GET  /api/state       everything the page shows, one JSON document (cached for a second and a half, so many viewers cost one read)
  GET  /api/history     ?range=15m|1h|6h|24h  the recorder's series, residency lanes, requests and journal (see dash_history.py)
  GET  /api/slots       ?model=<id>  the loaded model's slot (prompt progress, tokens written), only while that model has a request in flight
  GET  /health          {"status": "ok"}
  POST /api/control     {"action": "restart:llama-swap"} with the header X-Dashboard-Token. 403 unless DASHBOARD_CONTROLS=1

Read only by default. Environment: DASHBOARD_PORT (8096), DASHBOARD_BIND (0.0.0.0), DASHBOARD_CONTROLS (off), DASHBOARD_TOKEN (random
at each start, printed to the log only when controls are on), LLAMA_SWAP_URL, GPU_LEASE_DIR, DASHBOARD_HISTORY (on; off disables the
recorder), DASHBOARD_HISTORY_DB (logs/dashboard/history.sqlite),
DASHBOARD_HISTORY_INTERVAL (10 s). See README.md.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dash_collectors as dc  # noqa: E402
import dash_controls  # noqa: E402
import dash_history  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.css": ("app.css", "text/css; charset=utf-8"),
         "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/favicon.svg": ("favicon.svg", "image/svg+xml"),
         **{f"/fonts/jetbrains-mono-{w}.woff2": (f"fonts/jetbrains-mono-{w}.woff2", "font/woff2") for w in (400, 500, 700)}}
CACHE_S = 1.5
MAX_BODY = 4096
CSP = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"


class Snapshots:
    """One snapshot at a time, shared by every viewer for CACHE_S seconds."""

    def __init__(self, cfg: dc.Config, history: "dash_history.Recorder | None" = None):
        self.cfg, self.history, self._lock, self._cache = cfg, history, threading.Lock(), {}

    def get(self, tab: str = "") -> dict:
        """`tab` names the open tab's parts, comma separated ("router,leases"). Only those may ask routes behind llama-swap (router,
        lease warm state): each such request restarts that model's idle timer. One cached snapshot per set of parts."""
        parts = sorted({t for t in tab.split(",") if t in dc.TABS})
        key = ",".join(parts)
        with self._lock:
            at, value = self._cache.get(key, (0.0, None))
            if value is None or time.monotonic() - at > CACHE_S:
                value = dc.snapshot(self.cfg, set(parts))
                value["controls"] = self.controls()
                try:
                    value["pulse"] = dash_history.pulse(value, self.history)
                except Exception:  # noqa: BLE001  the hero numbers are optional, the rest of the page is not
                    value["pulse"] = None
                try:
                    value["holder"] = dash_history.holder(value)
                except Exception:  # noqa: BLE001
                    value["holder"] = None
                try:
                    value["failures"] = dash_history.failures(value, self.history)
                except Exception:  # noqa: BLE001
                    value["failures"] = None
                self._cache[key] = (time.monotonic(), value)
            return value

    def forget(self) -> None:
        with self._lock:
            self._cache.clear()

    def controls(self) -> dict:
        if not self.cfg.controls:
            return {"enabled": False, "actions": []}
        return {"enabled": True, "actions": dash_controls.actions(self.cfg, dc.load_manifest(self.cfg))}


def make_handler(cfg: dc.Config, snaps: Snapshots, quiet: bool = False, history: "dash_history.Recorder | None" = None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "stack-dashboard"

        def send_json(self, code: int, obj) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_static(self, name: str, ctype: str, body: bytes | None = None) -> None:
            try:
                body = (STATIC / name).read_bytes() if body is None else body
            except OSError:
                return self.send_json(404, {"error": "not found"})
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/api/state":
                tab = next((v for k, _, v in (p.partition("=") for p in query.split("&")) if k == "tab"), "")
                return self.send_json(200, snaps.get(tab))
            if path == "/api/history":
                if history is None:
                    return self.send_json(200, {"available": False, "reason": "the recorder is off (DASHBOARD_HISTORY=off)"})
                rng = next((v for k, _, v in (p.partition("=") for p in query.split("&")) if k == "range"), "1h")
                if rng not in dash_history.RANGES:
                    return self.send_json(400, {"error": f"range must be one of {', '.join(dash_history.RANGES)}"})
                return self.send_json(200, history.history(dash_history.RANGES[rng]))
            if path == "/api/slots":
                model = urllib.parse.unquote(next((v for k, _, v in (p.partition("=") for p in query.split("&")) if k == "model"), ""))
                if not model or len(model) > 80:
                    return self.send_json(400, {"error": "model is required"})
                return self.send_json(200, dc.read_slots(cfg, model))
            if path == "/health":
                return self.send_json(200, {"status": "ok", "controls": cfg.controls})
            if path in FILES:
                return self.send_static(*FILES[path])
            if path in ("/plugins.js", "/plugins.css"):
                kind = path.rsplit(".", 1)[1]
                return self.send_static(path, "text/javascript; charset=utf-8" if kind == "js" else "text/css; charset=utf-8",
                                        dc.PLUGINS.static_text("." + kind).encode())
            self.send_json(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/api/control":
                return self.send_json(404, {"error": "not found"})
            if not cfg.controls:   # checked before the body or the token is looked at
                return self.send_json(403, {"error": "controls are off (set DASHBOARD_CONTROLS=1 and restart the dashboard)"})
            token = self.headers.get("X-Dashboard-Token", "")
            if not cfg.token or not hmac.compare_digest(token.encode(), cfg.token.encode()):
                return self.send_json(403, {"error": "missing or wrong token (it is printed in the dashboard log at start)"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_BODY:
                    return self.send_json(413, {"error": "body too large"})
                data = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, OSError):
                return self.send_json(400, {"error": "body must be JSON"})
            action = data.get("action") if isinstance(data, dict) else None
            if not isinstance(action, str):
                return self.send_json(400, {"error": "action is required"})
            result = dash_controls.run(cfg, action)
            self.log_message("control %s -> %s", action, "ok" if result.get("ok") else result.get("error") or f"exit {result.get('code')}")
            snaps.forget()   # the page asks again at once and must see the new state
            code = 409 if result.get("busy") else 400 if result.get("error") == "unknown action" else 200
            self.send_json(code, result)

        def log_message(self, fmt, *args):
            if not quiet:
                sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

        def log_request(self, code="-", size="-"):   # the page polls every few seconds: log only what changes something
            if self.command == "POST":
                super().log_request(code, size)

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("DASHBOARD_PORT", "8096")))
    ap.add_argument("--bind", default=os.environ.get("DASHBOARD_BIND", "0.0.0.0"))
    args = ap.parse_args(argv)
    cfg = dc.Config.from_env()
    if cfg.controls:
        cfg.token = os.environ.get("DASHBOARD_TOKEN") or secrets.token_urlsafe(18)
    recorder = dash_history.Recorder(cfg, cfg.history_path, cfg.history_interval) if cfg.history_path else None
    if recorder:
        recorder.start()
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(cfg, Snapshots(cfg, recorder), history=recorder))
    server.daemon_threads = True
    print(f"history {recorder.path if recorder else 'off'}", flush=True)
    print(f"stack dashboard on http://{args.bind}:{args.port}  stack root {cfg.root}  llama-swap {cfg.swap_base}", flush=True)
    if cfg.controls:
        print(f"controls ON. Token for POST /api/control: {cfg.token}", flush=True)
    else:
        print("controls off (read only). Set DASHBOARD_CONTROLS=1 to allow restarts.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

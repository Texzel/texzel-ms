"""A sample busy hook (overlay.toml `[hooks] busy = ["render_lease"]`): is an image render in the way of a llama-swap restart or unload?

An outside image renderer runs as llama-swap model "imagegen" and keeps one marker file per open job in RENDER_LEASE_DIR; its own queue
(`/upstream/imagegen/queue`) shows a job that was submitted another way. `busy()` reads both. llama-swap waits for requests in flight when
it swaps a model for another group, but a restart of the process and an explicit unload stop the model at once and kill a render.
Standard library only.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

LEASE_DIR = Path(os.environ.get("RENDER_LEASE_DIR") or Path.home() / ".cache/render-lease")
STALE_S = 30 * 60  # a marker older than this belongs to a bot that died; ignore it
BUSY_LABEL = "an image render"
GUARDED_MODELS = ("imagegen",)


def _json(url: str, timeout: float = 3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _owner_alive(marker: Path) -> bool:
    """Markers are named <pid>-<id>. One whose process has died (a crashed bot) holds no lease."""
    head = marker.name.split("-", 1)[0]
    return not head.isdigit() or Path(f"/proc/{head}").exists()


def busy(base: str = "http://127.0.0.1:8090", lease_dir: Path | None = None) -> str | None:
    """A reason when a render or an open lease exists, None when it is safe to restart or unload."""
    d = Path(lease_dir) if lease_dir else LEASE_DIR
    if d.is_dir():
        now = time.time()
        open_leases = [f for f in d.iterdir() if f.is_file() and now - f.stat().st_mtime < STALE_S and _owner_alive(f)]
        if open_leases:
            return f"render-bot holds {len(open_leases)} open lease(s) in {d}"
    try:
        running = _json(f"{base}/running").get("running", [])
    except Exception:  # llama-swap is down: nothing to protect
        return None
    states = [m.get("state") for m in running if m.get("model") == "imagegen"]
    if not states:
        return None
    if "ready" not in states:  # starting (a job is about to be submitted) or stopping: not safe to touch
        return f"imagegen is {states[0]}"
    try:  # safe to ask: the model is already loaded, so this does not start it
        q = _json(f"{base}/upstream/imagegen/queue")
    except Exception as e:  # loaded but silent: do not guess, treat it as busy
        return f"imagegen is loaded and its queue did not answer ({type(e).__name__})"
    if q.get("queue_running") or q.get("queue_pending"):
        return "imagegen has a job running or pending"
    return None


def wait_idle(base: str, wait_s: float, poll_s: float = 5.0, lease_dir: Path | None = None) -> str | None:
    """Poll `busy` for up to wait_s seconds. Returns the last reason when still busy, None when idle."""
    deadline = time.monotonic() + wait_s
    while True:
        reason = busy(base, lease_dir)
        if reason is None or time.monotonic() >= deadline:
            return reason
        time.sleep(poll_s)


if __name__ == "__main__":
    why = busy()
    print(why or "idle")
    raise SystemExit(1 if why else 0)

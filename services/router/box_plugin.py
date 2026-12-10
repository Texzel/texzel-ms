"""The stack's plugin for texzel-sr (the speech router package, installed in services/router/.venv).

The router knows nothing about this stack. This module adds what belongs to it, through the hooks of texzel_sr.plugins:

* GET /idle (and the Parakeet device choice) also report a busy hook of the overlay (scripts/overlay.py, [hooks] busy) and an open
  GPU lease (scripts/gpu_lease.py);
* the GPU lease routes /v1/lease (leases.py);
* the guard that answers 503 `waiting_for_gpu` to memos and chunks while a lease is open.

run.sh puts this folder (and the overlay's router/ folder) on PYTHONPATH and sets ROUTER_PLUGINS=box_plugin plus the overlay's
[hooks] router_plugins.
"""

import sys
from pathlib import Path

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if SCRIPTS not in sys.path:
    sys.path.append(SCRIPTS)
import gpu_lease  # noqa: E402
import leases  # noqa: E402
import overlay  # noqa: E402


def idle_reason(swap):
    """Why the card is not free for background work: a busy hook of the overlay, or a GPU lease. None when free."""
    return overlay.busy_reason(swap) or gpu_lease.reason()


def lease_routes(method, path, body, ctx):
    return leases.handle(method, path, body, ctx.swap, jobs=ctx.jobs)


def job_guard(path):
    return leases.block_reason()


def register(plugins):
    plugins.register_idle_check(idle_reason)
    plugins.register_routes("/v1/lease", lease_routes)
    plugins.register_job_guard(job_guard)

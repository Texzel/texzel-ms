"""overlay: the stack's manifest as one machine sees it, and the hooks an overlay adds. Standard library only.

The public stack works on its own. A machine can add its own parts without editing a tracked file, in two places:

* `stack.local.toml` in the stack folder (git ignores it). Any manifest key, merged over `manifest.toml`, plus one key of its own:
  `overlay = "<folder>"`, the overlay folder. `STACK_LOCAL` names another file, and `STACK_OVERLAY` names the folder directly.
* The overlay folder (a checkout of the machine's private repo). What it may hold:
    overlay.toml                 manifest keys, merged over `manifest.toml` (and under `stack.local.toml`)
    llama-swap/<service>.yaml    extra macros, models and groups for that llama-swap service (merged by bin/stack, see merge_swap)
    scripts/                     Python modules named in [hooks] busy (on sys.path for every stack script that asks)
    router/                      router plugins named in [hooks] router_plugins (on the router's PYTHONPATH)
    dashboard/                   dashboard plugins named in [hooks] dashboard

Merge rule: a table merges key by key; any other value (a string, a number, an array) replaces the one below it.

Hooks (`[hooks]` in the merged manifest):
  busy = ["module", ...]            each module has `busy(base) -> str | None` (why the card must not be touched now) and may set
                                    BUSY_LABEL (how a lease refusal names it, default "another job"). bin/stack holds back a restart,
                                    an unload and an update while one answers; the lease registry, the ASR preload, the TTS GPU choice
                                    and the router's /idle ask them too.
  router_plugins = ["module", ...]  extra texzel-sr plugins, loaded after box_plugin.
  dashboard = ["module", ...]       dashboard plugins (services/dashboard/README.md, "Plugins").

Lease kinds (`[leases.<kind>]`): a kind that holds the whole card for one workload. Keys: `holds` (the reason text),
`max_idle_s`, `max_total_s`. gpu-guard.sh refuses every model whose GPU_GUARD_ROLE is not that kind while such a lease is open.
"""

from __future__ import annotations

import importlib
import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def merge(base: dict, over: dict) -> dict:
    """A new dict: `over` merged into `base` (tables key by key, every other value replaced)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text())
    except FileNotFoundError:
        return {}


def local_file(repo: Path = HERE) -> Path:
    return Path(os.environ.get("STACK_LOCAL") or repo / "stack.local.toml")


def overlay_dir(repo: Path = HERE, local: dict | None = None) -> Path | None:
    """The overlay folder, or None. STACK_OVERLAY wins over `overlay` in stack.local.toml; a relative path is taken from the repo."""
    raw = os.environ.get("STACK_OVERLAY")
    if raw is None:
        raw = (local if local is not None else _read(local_file(repo))).get("overlay", "")
    if not raw:
        return None
    path = Path(os.path.expanduser(raw))
    return path if path.is_absolute() else repo / path


def load_manifest(repo: Path = HERE) -> dict:
    """manifest.toml, then the overlay's overlay.toml, then stack.local.toml. `_overlay` is the overlay folder (or None)."""
    local = _read(local_file(repo))
    ov = overlay_dir(repo, local)
    m = _read(repo / "manifest.toml")
    if ov is not None:
        if not ov.is_dir():
            raise SystemExit(f"the overlay folder {ov} does not exist (stack.local.toml `overlay`, or STACK_OVERLAY)")
        m = merge(m, _read(ov / "overlay.toml"))
    m = merge(m, {k: v for k, v in local.items() if k != "overlay"})
    m["_overlay"] = ov
    return m


_CACHE: dict = {}


def manifest() -> dict:
    """load_manifest() once per process (the scripts that run all day read it once at start)."""
    if "m" not in _CACHE:
        try:
            _CACHE["m"] = load_manifest()
        except (OSError, tomllib.TOMLDecodeError, SystemExit):
            _CACHE["m"] = {"_overlay": None}
    return _CACHE["m"]


def hook_names(kind: str, m: dict | None = None) -> list[str]:
    return list(((m if m is not None else manifest()).get("hooks") or {}).get(kind, []))


def hook_modules(kind: str, sub: str, m: dict | None = None) -> list:
    """Import the modules named in [hooks] <kind> from <overlay>/<sub>. A module that fails to import stops the caller: a missing
    hook must never look like a free card."""
    m = m if m is not None else manifest()
    names = hook_names(kind, m)
    if not names:
        return []
    ov = m.get("_overlay")
    if ov is None:
        raise SystemExit(f"[hooks] {kind} names {', '.join(names)} but no overlay folder is set")
    path = str(Path(ov) / sub)
    if path not in sys.path:
        sys.path.append(path)
    return [importlib.import_module(n) for n in names]


def busy(base: str = "http://127.0.0.1:8090", m: dict | None = None) -> tuple[str, str] | None:
    """(label, reason) of the first busy hook that says the card must not be touched, else None."""
    for mod in hook_modules("busy", "scripts", m):
        why = mod.busy(base)
        if why:
            return getattr(mod, "BUSY_LABEL", "another job"), why
    return None


def busy_reason(base: str = "http://127.0.0.1:8090", m: dict | None = None) -> str | None:
    hit = busy(base, m)
    return hit[1] if hit else None


def wait_idle(base: str, wait_s: float, poll_s: float = 5.0, m: dict | None = None) -> str | None:
    """Poll the busy hooks for up to wait_s seconds. The last reason when still busy, None when idle."""
    import time
    deadline = time.monotonic() + wait_s
    while True:
        why = busy_reason(base, m)
        if why is None or time.monotonic() >= deadline:
            return why
        time.sleep(poll_s)


def guarded_models(m: dict | None = None) -> set[str]:
    """llama-swap models whose unload the busy check guards (GUARDED_MODELS of each busy hook), besides an unload of everything."""
    return {x for mod in hook_modules("busy", "scripts", m) for x in getattr(mod, "GUARDED_MODELS", ())}


def lease_kinds(m: dict | None = None) -> dict[str, dict]:
    """The whole-card lease kinds of the overlay: {kind: {holds, max_idle_s, max_total_s}}."""
    return dict((m if m is not None else manifest()).get("leases") or {})


def main(argv: list[str]) -> int:
    """Shell helpers for run.sh scripts:
      overlay.py dir                  the overlay folder (empty when none)
      overlay.py router-plugins       the extra router plugin names, comma separated
    """
    cmd = argv[0] if argv else ""
    m = manifest()
    if cmd == "dir":
        print(m.get("_overlay") or "")
        return 0
    if cmd == "router-plugins":
        print(",".join(hook_names("router_plugins", m)))
        return 0
    print(main.__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

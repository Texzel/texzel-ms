"""Dashboard plugins: what an overlay adds to the page without editing it. Standard library only.

The overlay names modules in `[hooks] dashboard` (scripts/overlay.py); each lives in <overlay>/dashboard/ and has `register(reg)`,
which may:

  reg.add_tab(name, collector)          a server part: collector(cfg, ctx) -> dict with a `status` ({state, line}), as in
                                        dash_collectors.COLLECTORS. Its data appears in /api/state under tabs[name].
  reg.add_units(*names)                 systemd units read with the declared ones (for the plugin's own collectors)
  reg.group_kind(group, kind, stage)    the colour kind (speech, text, render, lease, other) and the pipeline stage of a llama-swap
                                        group the overlay adds
  reg.model_group(prefix, group)        the group of a model whose name starts with prefix (when no group lists it)
  reg.rendering(fn)                     fn(cfg, inflight) -> bool: an outside job holds the card (the holder kind `render`)
  reg.leases_extra(fn)                  fn(cfg, ctx, open_leases) -> {holders, waiting, busy_line, data}: added to the Leases part
  reg.redact(pattern)                   a compiled regex whose matches are masked in every text the page shows
  reg.add_static(path)                  a .js or .css file served in /plugins.js or /plugins.css (the page loads both)

A plugin tab may carry `render`: {rendering, waiting, loaded, model_state, name, say, detail}. The GPU holder (dash_history.holder) then
reports an outside render job with those words. tests/fixtures/overlay/dashboard/sample_panels.py is a small example.

A plugin never makes the dashboard write, unload or delete anything: the same rules as the collectors.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import overlay  # noqa: E402


@dataclass
class Registry:
    tabs: dict[str, Callable] = field(default_factory=dict)
    units: list[str] = field(default_factory=list)
    group_kinds: dict[str, str] = field(default_factory=dict)
    group_stages: dict[str, str] = field(default_factory=dict)
    model_prefixes: dict[str, str] = field(default_factory=dict)
    rendering_fns: list[Callable] = field(default_factory=list)
    leases_fns: list[Callable] = field(default_factory=list)
    redactions: list[re.Pattern] = field(default_factory=list)
    static: list[Path] = field(default_factory=list)

    def add_tab(self, name: str, collector: Callable) -> None:
        self.tabs[name] = collector

    def add_units(self, *names: str) -> None:
        self.units += [n for n in names if n not in self.units]

    def group_kind(self, group: str, kind: str, stage: str | None = None) -> None:
        self.group_kinds[group] = kind
        self.group_stages[group] = stage or kind

    def model_group(self, prefix: str, group: str) -> None:
        self.model_prefixes[prefix] = group

    def rendering(self, fn: Callable) -> None:
        self.rendering_fns.append(fn)

    def leases_extra(self, fn: Callable) -> None:
        self.leases_fns.append(fn)

    def redact(self, pattern: re.Pattern) -> None:
        import dash_redact
        self.redactions.append(pattern)
        dash_redact.EXTRA.append(pattern)

    def add_static(self, path: Path) -> None:
        self.static.append(Path(path))

    def clear(self) -> None:
        """Forget every plugin (in place: the core keeps references to these containers)."""
        import dash_redact
        for name in ("tabs", "group_kinds", "group_stages", "model_prefixes"):
            getattr(self, name).clear()
        for name in ("units", "rendering_fns", "leases_fns", "static"):
            getattr(self, name).clear()
        for rx in self.redactions:
            if rx in dash_redact.EXTRA:
                dash_redact.EXTRA.remove(rx)
        self.redactions.clear()

    # ------------------------------------------------------------ what the core asks
    def is_rendering(self, cfg, inflight) -> bool:
        return any(fn(cfg, inflight) for fn in self.rendering_fns)

    def group_of_model(self, model: str) -> str | None:
        return next((g for p, g in self.model_prefixes.items() if model.startswith(p)), None)

    def static_text(self, suffix: str) -> str:
        return "\n".join(p.read_text() for p in self.static if p.suffix == suffix and p.is_file())


REG = Registry()
_LOADED: list[str] = []


def load(m: dict | None = None) -> Registry:
    """Register the overlay's dashboard plugins once per process. No overlay: the empty registry."""
    if _LOADED:
        return REG
    for mod in overlay.hook_modules("dashboard", "dashboard", m):
        mod.register(REG)
        _LOADED.append(mod.__name__)
    if not _LOADED:
        _LOADED.append("")
    return REG

"""A sample dashboard plugin (overlay.toml `[hooks] dashboard = ["sample_panels"]`): the outside image renderer of the sample overlay.

It adds one part, "renderer", whose `render` block tells the GPU holder when the renderer works. It reads llama-swap's state only, and
never asks the renderer itself (a request to /upstream/imagegen/... would restart its idle timer and keep it on the card).
"""

from __future__ import annotations

from pathlib import Path

from dash_collectors import Config, Ctx, status

MODEL = "imagegen"


def collect_renderer(cfg: Config, ctx: Ctx) -> dict:
    entry = (ctx.running or {}).get(MODEL)
    inflight = [r for r in ctx.events.get("inflight") or [] if r.get("model") == MODEL]
    state = entry.get("state") if entry else "stopped"
    render = {"rendering": bool(inflight), "waiting": False, "loaded": entry is not None, "model_state": state,
              "name": "image render", "say": "The image renderer is working", "detail": "A job from the sample overlay."}
    return {"status": status("", f"{MODEL} {state}, {len(inflight)} in flight"), "inflight": len(inflight), "render": render}


def rendering(cfg: Config, inflight: list) -> bool:
    return any(r.get("model") == MODEL for r in inflight)


def register(reg) -> None:
    reg.add_tab("renderer", collect_renderer)
    reg.group_kind("render", "render")
    reg.group_kind("batch", "lease")
    reg.model_group("batch-", "batch")
    reg.rendering(rendering)
    reg.add_static(Path(__file__).with_name("sample_panels.js"))

"""One holder object: every sentence about who has the GPU comes from it, so they cannot disagree."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dash_history as dh  # noqa: E402

WAITING = [{"who": "render-bot", "why": "a render is queued and waits for the batch job to end"}]
COMMON = {"swap": {"groups": [{"name": "batch", "members": [{"model": "batch-model"}]}, {"name": "render", "members": [{"model": "imagegen"}]}, {"name": "text", "members": [{"model": "gemma4-e4b"}]}]}}


def state(running=(), lease=None, rendering=False, waiting=(), manual=(), model_state="stopped"):
    gpu = {"available": True, "total_mb": 12288, "used_mb": 5000, "processes": [dict(p, manual=True) for p in manual]}
    return {"ts": 1000.0, "tabs": {
        "llama-swap": {"running": [{"model": m, "state": st, "group": g, "ttl": 900, "since": 400.0} for m, st, g in running], **COMMON["swap"]},
        "leases": {"gpu_leases": [lease] if lease else [], "waiting": list(waiting)},
        "renderer": {"render": {"rendering": rendering, "waiting": bool(waiting), "loaded": model_state != "stopped", "model_state": model_state,
                                "name": "image render", "say": "The image renderer is working", "detail": "A sample job."}},
        "overview": {"gpu": gpu}}}


BATCH = {"kind": "batch", "holder": "nightly (reindex)", "age": 2900, "ended": None}


def test_a_whole_card_lease_holds_the_card_and_nothing_renders_beside_it(sample_plugin):
    h = dh.holder(state(running=[("batch-model", "ready", "batch")], lease=BATCH, rendering=True, waiting=WAITING))
    assert h["kind"] == "lease" and h["name"] == "batch job"
    assert h["rendering"] is False and h["render"] == "waiting"   # the bot may say "rendering" in a stale marker, the holder does not
    assert [r["model"] for r in h["resident"]] == ["batch-model"] and h["waiting"] == WAITING
    assert "batch" in h["say"].lower() and "render" not in h["say"].lower()


def test_one_resident_model_without_a_lease_is_its_kind():
    h = dh.holder(state(running=[("gemma4-e4b", "ready", "text")]))
    assert h["kind"] == "text" and h["name"] == "gemma4-e4b" and h["render"] == "off" and not h["waiting"]
    assert "gemma4-e4b" in h["detail"]


def test_a_swap_in_progress_names_the_model_that_is_loading(sample_plugin):
    h = dh.holder(state(running=[("imagegen", "starting", "render")], model_state="starting"))
    assert h["kind"] == "render" and h["resident"][0]["state"] == "starting"


def test_a_real_render_is_a_render_and_a_free_card_is_free(sample_plugin):
    h = dh.holder(state(running=[("imagegen", "ready", "render")], rendering=True, model_state="ready"))
    assert h["kind"] == "render" and h["rendering"] is True and h["render"] == "rendering"
    f = dh.holder(state())
    assert f["kind"] is None and f["name"] == "free" and f["resident"] == []


def test_a_manual_process_is_added_to_the_holder_and_alone_it_is_the_holder():
    man = [{"pid": 31337, "name": "llama-server", "mb": 10445}]
    alone = dh.holder(state(manual=man))
    assert alone["kind"] == "manual" and alone["name"] == "manual: llama-server pid 31337, 10 GiB"
    both = dh.holder(state(running=[("gemma4-e4b", "ready", "text")], manual=man))
    assert both["kind"] == "text" and "manual 10 GiB" in both["name"] and "pid 31337" in both["detail"]
    assert both["manual_mb"] == 10445

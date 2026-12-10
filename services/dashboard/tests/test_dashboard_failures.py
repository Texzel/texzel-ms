"""The failures object and the per model speed series the pages are built on."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dash_fakes as fk  # noqa: E402
import dash_history as dh  # noqa: E402

T = 1_796_000_000.0


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


@pytest.fixture
def box(tmp_path):
    sw = fk.FakeSwap(running=("gemma4-e4b",))
    cfg = fk.make_config(tmp_path, sw.url, now=lambda: T)
    rec = dh.Recorder(cfg, tmp_path / "state" / "history.sqlite", interval=10)
    yield sw, cfg, rec
    sw.close()


def test_failures_names_the_unit_the_exit_code_and_the_time(box):
    sw, cfg, rec = box
    state = {"ts": T, "tabs": {"services": {"units": [
        {"unit": "clearervoice.service", "service": "clearervoice", "state": "error", "line": "failed (failed), result exit-code", "exit_code": 1, "failed_at": T - 4860, "log": ["boom"]},
        {"unit": "llama-swap.service", "service": "llama-swap", "state": "ok"}]},
        "llama-swap": {"status": {"state": "error", "line": "llama-swap does not answer"}}, "bot": {"status": {"state": "ok", "line": "fine"}}}}
    f = dh.failures(state, rec)
    assert f["units"] == [{"unit": "clearervoice.service", "service": "clearervoice", "line": "failed (failed), result exit-code", "exit_code": 1, "at": T - 4860, "log": ["boom"]}]
    assert f["other"] == [{"part": "llama-swap", "line": "llama-swap does not answer"}]
    assert f["requests"]["count"] == 0 and f["requests"]["last"] == []


def test_failed_requests_are_counted_and_listed_newest_first(box):
    sw, cfg, rec = box
    sw.activity = [fk.activity_record(1, iso(T - 300)), fk.activity_record(2, iso(T - 200), status=500), fk.activity_record(3, iso(T - 100), status=502)]
    rec.ingest_activity()
    f = dh.failures({"ts": T, "tabs": {}}, rec)
    assert f["requests"]["count"] == 2 and [r["id"] for r in f["requests"]["last"]] == [3, 2]
    assert dh.failures({"ts": T + 7200, "tabs": {}}, rec)["requests"]["count"] == 0   # older than the range


def test_model_series_keeps_models_apart_and_gaps_as_gaps():
    acts = [{"ts": T - 3500, "model": "batch-model", "decode": 25.0, "prefill": 400.0}, {"ts": T - 3490, "model": "batch-model", "decode": 27.0, "prefill": 0},
            {"ts": T - 100, "model": "gemma4-e4b", "decode": 60.0, "prefill": 1800.0}]
    s = dh.model_series(acts, T - 3600, T, n=60)
    assert set(s) == {"batch-model", "gemma4-e4b"}
    assert s["batch-model"]["decode"][1] == 26.0 and s["batch-model"]["prefill"][1] == 400.0   # the zero prefill is "not reported", not a sample
    assert s["gemma4-e4b"]["decode"][58] == 60.0 and s["gemma4-e4b"]["decode"][0] is None
    assert s["batch-model"]["decode"][-1] is None


def test_history_carries_the_series(box):
    sw, cfg, rec = box
    sw.performance, sw.activity = fk.perf_payload(int(T * 1000), n=30), [fk.activity_record(1, iso(T - 20))]
    h = rec.history(3600, now=T)
    assert "gemma4-e4b" in h["models"] and len(h["models"]["gemma4-e4b"]["decode"]) == 60

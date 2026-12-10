"""Builds have no tab: the journal records them while they run."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dash_fakes as fk  # noqa: E402
import dash_history as dh  # noqa: E402


def snap(build=None):
    return {"loaded": {}, "leases": [], "rendering": False, "build": build}


def test_a_build_is_journaled_while_its_log_is_being_written(tmp_path):
    assert dh.diff_events(snap(), snap(build="llama-b13000.log")) == [("job", "build started: llama-b13000.log")]
    assert dh.diff_events(snap(build="llama-b13000.log"), snap()) == [("job", "build finished: llama-b13000.log")]


def test_job_state_reads_a_fresh_build_log(tmp_path):
    sw = fk.FakeSwap(running=())
    cfg = fk.make_config(tmp_path, sw.url, now=lambda: 5000.0)
    try:
        assert dh.job_state(cfg) == {"build": None}
        cfg.build_dir.mkdir(parents=True, exist_ok=True)
        log = cfg.build_dir / "llama.log"
        log.write_text("x")
        import os
        os.utime(log, (4990, 4990))
        assert dh.job_state(cfg) == {"build": "llama.log"}
        os.utime(log, (1000, 1000))   # an old log is not a build in progress
        assert dh.job_state(cfg)["build"] is None
    finally:
        sw.close()

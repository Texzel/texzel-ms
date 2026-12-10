"""GPU use outside llama-swap: a llama-server started by hand shows up as a manual holder."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dash_collectors as dc  # noqa: E402
import dash_fakes as fk  # noqa: E402
import dash_history as dh  # noqa: E402

SMI_GPU = "NVIDIA GeForce RTX 3060, 10600, 12288, 1688, 5, 40, 30, 170, 30"


def proc(root: Path, pid: int, ppid: int, comm: str, cmdline: list[str]) -> None:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "stat").write_text(f"{pid} ({comm}) S {ppid} 1 1 0\n")
    (d / "comm").write_text(comm + "\n")
    (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in cmdline) + b"\0")


def cfg_with(tmp_path, apps: str):
    cfg = fk.make_config(tmp_path, "http://127.0.0.1:9", now=lambda: 1000.0)
    cfg.proc = tmp_path / "proc"
    cfg.proc.mkdir(exist_ok=True)

    def run(argv, timeout=5):
        return (0, SMI_GPU if "--query-gpu=name" in argv[1] else apps)

    cfg.run = run
    return cfg


def test_a_process_llama_swap_did_not_start_is_manual(tmp_path):
    cfg = cfg_with(tmp_path, "31337, llama-server, 10445\n4343, llama-server, 3300")
    proc(cfg.proc, 100, 1, "llama-swap", ["llama-swap"])
    proc(cfg.proc, 101, 100, "gpu-guard.sh", ["gpu-guard.sh"])
    proc(cfg.proc, 4343, 101, "llama-server", ["llama-server", "--port", "5801"])
    proc(cfg.proc, 31337, 900, "llama-server", ["llama-server", "--port", "18200", "-m", "x.gguf"])
    gpu = dc.read_gpu(cfg, dc.Ctx(running={}, now=1000.0))
    by_pid = {p["pid"]: p for p in gpu["processes"]}
    assert by_pid[31337]["manual"] is True and by_pid[31337]["port"] == 18200
    assert by_pid[4343]["manual"] is False   # a descendant of llama-swap, even with no proxy port to match
    assert "cmdline" not in by_pid[31337]    # the command line is never sent


def test_a_process_mapped_to_a_model_is_never_manual(tmp_path):
    cfg = cfg_with(tmp_path, "4343, llama-server, 3300")
    proc(cfg.proc, 4343, 900, "llama-server", ["llama-server", "--port", "5801"])
    gpu = dc.read_gpu(cfg, dc.Ctx(running={"gemma4-e4b": {"proxy": "http://127.0.0.1:5801"}}, now=1000.0))
    assert gpu["processes"][0]["model"] == "gemma4-e4b" and gpu["processes"][0]["manual"] is False


def test_manual_use_makes_the_card_held_by_other_but_never_beats_a_lease(sample_plugin):
    assert dh.holder_kind([], {}, {}, False, manual=True) == "other"
    assert dh.holder_kind([], {}, {}, False) is None
    batch = {"kind": "batch", "ended": None}
    assert dh.holder_kind([batch], {}, {}, False, manual=True) == "lease"


def test_the_recorder_keeps_a_lane_and_a_holder_for_a_manual_process(tmp_path):
    sw = fk.FakeSwap(running=())
    cfg = fk.make_config(tmp_path, sw.url, now=lambda: 1000.0)
    rec = dh.Recorder(cfg, tmp_path / "h.sqlite", interval=10)
    rec.manual_processes = lambda entries: [{"pid": 31337, "name": "llama-server", "mb": 10445}]
    try:
        rec.sample_state(1000.0)
        rec.sample_state(1010.0)
        h = rec.history(900, now=1020.0)
    finally:
        sw.close()
    lane = next(lane_ for lane_ in h["lanes"] if lane_["model"] == "manual:llama-server")
    assert lane["kind"] == "other" and lane["runs"]
    assert h["holders"][-1]["kind"] == "other"

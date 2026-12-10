"""Parakeet on the GPU: the llama-swap entry, the stage group, the manifest and the rendered config. Nothing here needs a GPU."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stack import ROOT, stack  # noqa: E402,F401


def test_parakeet_gpu_is_a_separate_entry_behind_the_guard_in_the_asr_stage(stack):
    text = (ROOT / "templates/llama-swap/llama-swap.yaml").read_text()
    gpu = text.split('  "parakeet-gpu":')[1].split("\n\n")[0]
    assert "scripts/gpu-guard.sh 1500 --" in gpu and "{svc:parakeet-gpu}/run-gpu.sh" in gpu
    cpu = text.split('  "parakeet":')[1].split("\n\n")[0]
    assert "gpu-guard" not in cpu and "run.sh" in cpu and "run-gpu" not in cpu   # the CPU entry stays as it was
    groups = text.split("\ngroups:")[1]
    assert '"parakeet-gpu"' in groups.split('  "asr":')[1].split('  "speakers":')[0]
    assert '"parakeet-gpu"' not in groups.split('  "cpu":')[1].split('  "asr":')[0]
    m = stack.load()
    s = m["services"]["parakeet-gpu"]
    assert s["managed_by"] == "llama-swap" and s["venv"] == "services/parakeet/.venv-gpu" and s["dir"] == "services/parakeet"
    assert "sherpa-onnx==2.0.3+cuda12.cudnn9.onnxruntime1.28.2" in s["requirements"] and any(r.startswith("--find-links=") for r in s["requirements"])
    assert "sherpa-onnx==2.0.3" in m["services"]["parakeet"]["requirements"]   # the CPU venv is untouched


def test_the_rendered_config_has_both_entries_with_real_paths(stack):
    m = stack.load()
    out = next(v for k, v in stack.rendered(m).items() if k.name == "llama-swap.yaml")
    assert "{svc:" not in out and "services/parakeet/run-gpu.sh" in out and "services/parakeet/run.sh" in out
    assert "gpu-guard.sh 1500 -- " in out


def test_the_gpu_launcher_sets_the_cuda_provider_and_its_own_venv():
    sh = (ROOT / "services/parakeet/run-gpu.sh").read_text()
    assert "PARAKEET_PROVIDER=cuda" in sh and ".venv-gpu" in sh and "LD_LIBRARY_PATH" in sh
    assert "PARAKEET_PROVIDER" not in (ROOT / "services/parakeet/run.sh").read_text()


def test_the_router_budget_matches_the_guard_budget():
    device = pytest.importorskip("texzel_sr.device", reason="run the stack tests with services/router/.venv/bin/python (texzel-sr is installed there)")
    assert f"gpu-guard.sh {device.GPU_NEED_MB} --" in (ROOT / "templates/llama-swap/llama-swap.yaml").read_text().split('"parakeet-gpu":')[1]


def test_a_gpu_service_with_no_cuda_device_refuses_to_run(monkeypatch):
    """Moved here from the router tests: it tests services/parakeet, not the router."""
    monkeypatch.syspath_prepend(str(ROOT / "services" / "parakeet"))
    import parakeet
    with pytest.raises(RuntimeError, match="no CUDA device"):
        parakeet.check_device("cuda", count=0)
    parakeet.check_device("cuda", count=1)
    parakeet.check_device("cpu", count=0)

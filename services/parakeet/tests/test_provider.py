"""The GPU provider of the Parakeet service. No GPU and no sherpa-onnx: only the checks around the provider."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import parakeet  # noqa: E402


def test_the_cuda_provider_needs_the_cuda_wheel_not_a_silent_cpu_run():
    parakeet.check_provider("2.0.3+cuda12.cudnn9.onnxruntime1.28.2", "cuda")   # the CUDA wheel: fine
    parakeet.check_provider("2.0.3", "cpu")                  # the CPU service never checks
    with pytest.raises(RuntimeError, match="CPU build"):
        parakeet.check_provider("2.0.3", "cuda")


def run_with(value):
    return subprocess.run([sys.executable, "-c", "import parakeet; print(parakeet.PROVIDER)"], cwd=HERE, capture_output=True, text=True,
                          env={**os.environ, "PARAKEET_PROVIDER": value})


def test_the_provider_comes_from_the_environment_and_a_bad_one_stops_the_service():
    assert run_with("cuda").stdout.split() == ["cuda"] and run_with("").stdout.split() == ["cpu"]
    bad = run_with("vulkan")
    assert bad.returncode != 0 and "PARAKEET_PROVIDER must be one of cpu, cuda" in bad.stderr

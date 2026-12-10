#!/usr/bin/env bash
# Started by llama-swap as model "speakers" (behind gpu-guard.sh). Runs in this folder's own venv (PyTorch for the backend and
# pyannote). Settings live in speakers.env next to this file (HF_TOKEN, mode 600); speakers.py reads the file itself, so nothing
# here sources it. SPEAKER_DEVICE defaults to the PyTorch device of the stack's backend (scripts/gpu.py torch-device: cuda for
# CUDA and ROCm, xpu for Intel, cpu for Vulkan and the cpu backend).
here="$(cd "$(dirname "$0")" && pwd)"
V="$here/.venv"
NV_LIBS="$(ls -d "$V"/lib/python3*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')"
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:-}"
export HF_HUB_DISABLE_XET=1
if [ -z "${SPEAKER_DEVICE:-}" ]; then
  dev="$(python3 "$here/../../scripts/gpu.py" torch-device 2>/dev/null)"
  export SPEAKER_DEVICE="${dev:-cuda}"
fi
exec "$V/bin/python" "$here/speakers.py" "$@"

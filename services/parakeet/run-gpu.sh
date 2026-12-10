#!/usr/bin/env bash
# Started by llama-swap as model "parakeet-gpu" (behind scripts/gpu-guard.sh, in the ASR stage group). Same service as run.sh, on the CUDA
# execution provider: its own venv (.venv-gpu) with the sherpa-onnx CUDA wheel (2.0.3+cuda12.cudnn9.onnxruntime1.28.2) and the CUDA 12 runtime libraries
# that wheel needs (pip packages nvidia-*-cu12). The box has CUDA 13 engines; CUDA 12 libraries from pip sit beside them and a CUDA 13
# driver runs CUDA 12 code, so nothing system wide changes. A missing wheel or library makes the service answer 500, and the router
# then uses the CPU model (see README, "Parakeet on the GPU").
here="$(cd "$(dirname "$0")" && pwd)"
V="$here/.venv-gpu"
export HF_HUB_OFFLINE=1
export PARAKEET_PROVIDER=cuda
export PARAKEET_DIR="${PARAKEET_DIR:-$here/../../models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8}"
libs=""
for d in "$V"/lib/python*/site-packages/nvidia/*/lib; do
  [ -d "$d" ] && libs="$libs:$d"
done
export LD_LIBRARY_PATH="${libs#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$V/bin/python" "$here/parakeet.py" "$@"

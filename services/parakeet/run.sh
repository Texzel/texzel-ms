#!/usr/bin/env bash
# Started by llama-swap as model "parakeet". Runs in this folder's own venv (sherpa-onnx, numpy, av; CPU only, no GPU libraries).
here="$(cd "$(dirname "$0")" && pwd)"
V="$here/.venv"
export HF_HUB_OFFLINE=1
export PARAKEET_DIR="${PARAKEET_DIR:-$here/../../models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8}"
exec "$V/bin/python" "$here/parakeet.py" "$@"

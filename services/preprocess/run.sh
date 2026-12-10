#!/usr/bin/env bash
# Started by llama-swap as model "preprocess". Runs in this folder's own venv (CPU torch for Silero VAD,
# onnxruntime for the YAMNet tagger).
here="$(cd "$(dirname "$0")" && pwd)"
V="$here/.venv"
export HF_HUB_OFFLINE=1
export YAMNET_MODEL="${YAMNET_MODEL:-$here/../../models/speech/yamnet.onnx}"
export YAMNET_CLASSES="${YAMNET_CLASSES:-$here/../../models/speech/yamnet_class_map.csv}"
exec "$V/bin/python" "$here/preprocess.py" "$@"

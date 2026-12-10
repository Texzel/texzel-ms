#!/usr/bin/env bash
# Started by llama-swap as model "tts" (TTS_ROLE=front, CPU) or "tts-gpu" (TTS_ROLE=gpu, behind gpu-guard, voice group).
# Standard library only (Python 3.11 or newer for tomllib). The MMS Tamil model needs `transformers` and `torch`: put them in
# services/tts/.venv and this script uses that Python.
here="$(cd "$(dirname "$0")" && pwd)"
py=python3
[ -x "$here/.venv/bin/python" ] && py="$here/.venv/bin/python"
export HF_HUB_OFFLINE=1
export TTS_MODELS="${TTS_MODELS:-$here/../../models/tts}"
exec "$py" "$here/tts.py" "$@"

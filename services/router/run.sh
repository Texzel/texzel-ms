#!/usr/bin/env bash
# Started by llama-swap as model "auto". Runs the texzel-sr package (installed by `stack install` into this folder's own venv:
# fastText, numpy, av; no GPU libraries) with the stack plugin of this folder (box_plugin.py: the GPU lease routes, the busy hooks
# in /idle) and the overlay's router plugins ([hooks] router_plugins, from <overlay>/router).
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../.."
V="$here/.venv"
export HF_HUB_OFFLINE=1
export TEXT_LID="${TEXT_LID:-$root/models/speech/lid.176.ftz}"
export ROUTER_SETTINGS="${ROUTER_SETTINGS:-${STACK_SETTINGS:-$root/settings.toml}}"
export ROUTER_LAPS_FILE="${ROUTER_LAPS_FILE:-$root/logs/router-laps.log}"
export MMS_ALIGN_FILE="${MMS_ALIGN_FILE:-$root/models/align/mms-fa.pt}"
if [ -z "${ROUTER_PLUGINS:-}" ]; then
  extra="$(python3 "$root/scripts/overlay.py" router-plugins 2>/dev/null)"
  export ROUTER_PLUGINS="box_plugin${extra:+,$extra}"
  ov="$(python3 "$root/scripts/overlay.py" dir 2>/dev/null)"
  [ -n "$extra" ] && [ -n "$ov" ] && PYTHONPATH="$ov/router${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
exec "$V/bin/python" -m texzel_sr "$@"

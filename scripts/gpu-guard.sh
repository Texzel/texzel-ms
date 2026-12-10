#!/usr/bin/env bash
# gpu-guard.sh NEED_MB -- command...
# Run before a llama-swap model loads. If the GPU has less than NEED_MB free, wait up to WAIT_S for memory (an idle model of
# another group may be unloading). If it is still short, REFUSE: print the reason and exit with code 75 (EX_TEMPFAIL, "no room,
# try again later") without starting the model. llama-swap sees a child that exited while loading and answers the request with
# an error; the router reads that (and the "no room" line) as HTTP 503 "no room" and climbs the out of memory ladder
# (docs/OOM-LADDER.md). The free memory comes from scripts/gpu.py (the backend of settings.toml). When it cannot be read
# (no card, no vendor tool, the cpu backend) there is nothing to guard and the command starts.
need=$1; shift; [ "$1" = "--" ] && shift
WAIT_S=${GPU_GUARD_WAIT_S:-20}
here="$(dirname "$0")"
free_mb() { python3 "$here/gpu.py" free-mb 2>/dev/null | head -1; }
log() { echo "gpu-guard: $*" >&2; }
# While a whole-card lease is open (a kind of [leases] in the manifest, scripts/gpu_lease.py), only the models of that kind may start:
# everything else is refused at once, so a job never loses the card mid-run. Such a model sets GPU_GUARD_ROLE=<kind> in its command.
if why=$(python3 "$here/gpu_lease.py" blocks "${GPU_GUARD_ROLE:-}" 2>/dev/null); then
  log "no room: $why; refusing to start (exit 75)"
  exit 75
fi
f=$(free_mb)
if [ -z "$f" ]; then
  exec "$@"
fi
if [ "$f" -lt "$need" ]; then
  for i in $(seq "$WAIT_S"); do f=$(free_mb); [ "${f:-0}" -ge "$need" ] && break; sleep 1; done
  if [ "${f:-0}" -lt "$need" ]; then
    log "no room: only ${f:-0} MB free, need ${need}; refusing to start (exit 75)"
    exit 75
  fi
fi
exec "$@"

#!/usr/bin/env bash
# The CI steps, so they can run by hand before a tag while no runner exists.
#   1. the stack tests (bin/stack, scripts/, the sample overlay)
#   2. the CPU tests of each service that has its own tests (dashboard, tts, preprocess, speakers, parakeet)
#   3. the router tests, when texzel-sr is installed (services/router/.venv, made by `bin/stack install`)
#   4. the scrub check, --neutral (this repo is public and names no person's machine)
# There is no package to build: the stack is installed from the checkout with `bin/stack install`.
#
# Usage: tools/ci.sh            (from any folder; it moves to the repo root)
# Env:   PYTHON  the Python that runs the tests (default: python3, 3.11 or newer, with pytest)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
py="${PYTHON:-python3}"

step() { printf '\n== %s\n' "$*"; }

step "stack tests"
"$py" -m pytest -q -p no:cacheprovider tests

for svc in dashboard tts preprocess speakers parakeet; do
  if [ -d "services/$svc/tests" ]; then
    step "$svc tests"
    "$py" -m pytest -q -p no:cacheprovider "services/$svc/tests"
  fi
done

if [ -x services/router/.venv/bin/python ]; then
  step "router tests"
  services/router/.venv/bin/python -m pytest -q -p no:cacheprovider services/router/tests
else
  step "router tests skipped (no services/router/.venv: run bin/stack install first)"
fi

step "scrub check"
bash tools/scrub_check.sh --neutral

step "all steps passed"

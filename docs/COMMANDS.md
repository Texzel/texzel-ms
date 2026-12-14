# Commands and configuration

## Commands

| Command | What it does |
| --- | --- |
| `stack install [--dry-run]` | Render templates and units, link the units, make the venvs, make the overlay's root links |
| `stack fetch [names]` | Download or build missing engines and models (optional ones only when named), checking size and SHA256 |
| `stack up` / `down [SERVICE ...]` | Enable and start, or stop and disable, services |
| `stack restart [SERVICE ...] [--wait S] [--force]` | Restart; llama-swap is held back while a busy hook answers |
| `stack unload [MODEL] [--wait S] [--force]` | Unload one model or all through llama-swap; same busy check |
| `stack backend` | The GPU backend in use and the card it reads |
| `stack asr-mode [on-demand\|always-on]` | Show or set the ASR preload mode (takes effect in seconds) |
| `stack asr-refresh-at` / `asr-refresh-until [HH:MM]` | The nightly refresh window of always-on mode |
| `stack status` | One line per service |
| `stack check` | One line, OK or FAIL, for units, router, idle, GPU, linger and containers; appended to `logs/status-check.log` |
| `stack update [--dry-run] [--to REV]` / `--rollback` | Move to a signed release and check it, going back by itself on FAIL (see [Updating](UPDATING.md)) |
| `stack update --unverified` / `--offline DIR [--accept-stale]` | Skip the signed list check, loudly; or update from a USB folder with no network |
| `stack doctor [--deep]` | Check everything; `--deep` hashes every model file |
| `stack reclaim --list` / `--apply ID ...` | Find and delete model files nothing uses |
| `stack refs PATH ...` | Files that still mention a path |
| `stack export texzel` | The endpoint list for Texzel's `config.yaml` |

## Configuration

| Where | What |
| --- | --- |
| `settings.toml` (copy `settings.example.toml`; not in git) | `backend` (`auto`, `cuda`, `rocm`, `vulkan`, `sycl`, `cpu`), `asr_mode` (`on-demand` or `always-on`), `asr_refresh_at` (03:30), `asr_refresh_until` (05:00), `languages` (the languages you speak, for the script repair; example `ta,si,en`) |
| `manifest.toml` | Engines, models, services, ports, `[stack] root` (`~/stack`), `host` (`127.0.0.1`), `profile`, `min_vram_mb` (11000) |
| `[updates]` in `manifest.toml` | `mirrors` (none by default: where the signed release list is served, in the order to try; web addresses or folders), `channel` (`stable`, or `beta` which also takes stable), `root` (`scripts/update_root.json`, the trusted root), `venv` and `requirements` (the python-tuf venv that `stack install` makes) |
| `stack.local.toml` (not in git) | `overlay = "<folder>"` and any manifest value for this machine only, for example another model source or the `[updates]` mirrors |
| `<overlay>/overlay.toml` | Manifest additions, hooks, lease kinds, root links ([docs/OVERLAY.md](OVERLAY.md)) |
| `services/speakers/speakers.env` | `HF_TOKEN` for the gated pyannote models (mode 600) |
| `services/dashboard/dashboard.env` | The dashboard's settings (services/dashboard/README.md) |
| `profiles/budgets.toml` | Measured memory budgets per model; the template, the guard, the router ladder and the lease agree with it (`tests/test_budgets.py`) |

Environment: `STACK_ROOT`, `STACK_OVERLAY`, `STACK_LOCAL`, `STACK_SETTINGS` override the paths above. `STACK_UPDATES_PYTHON` names the
Python that reads the signed release list (the default is the python of the `[updates]` venv). `GPU_GUARD_WAIT_S` (default 20)
is how long the guard waits for memory before it refuses. `CUDA_ARCH` (default `86-real`) is the card generation the CUDA builds target.

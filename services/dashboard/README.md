# Stack dashboard

One page with a tab per part of the stack, on port 8096 (plain HTTP, LAN). Standard library only: no pip packages, no CDN, so it works offline. Read only unless you turn the controls on.

The Overview is a monitor for one inference box: a four group metric strip (throughput, card, requests, host) with line sparklines, decode speed per model with axes and a hover tooltip, the VRAM map and holder list, a model timeline with request ticks, the request history and a typed events panel. The font is JetBrains Mono (SIL OFL 1.1, `static/fonts/jetbrains-mono-OFL.txt`), served from `static/fonts/`. It is the only face, sentences included.

```
http://<stack host>:8096/
```

## Tabs and where the data comes from

| Tab | Source |
| --- | --- |
| Overview | the card through `scripts/gpu.py` (with CUDA, `nvidia-smi`: card, memory, utilisation, temperature, power, compute processes; a process is matched to its llama-swap model by the `--port` of its command line, the rest of the command line is never shown; with another backend only the memory, docs/BACKENDS.md), `/proc/meminfo`, `/proc/loadavg`, `/proc/stat`, free space of the stack root, and the one line status of every other tab |
| Models | `GET /running`, `/api/version`, `/logs` (last lines, redacted) and the snapshot of `GET /api/events` (model states, requests in flight, pause). Groups and their `exclusive`, `persistent` and `swap` flags come from `generated/llama-swap/llama-swap.yaml` (the template when that is missing). llama-swap v278 has no history of finished requests (`/api/metrics` is 404), so the tab shows what is in flight and its own log |
| Leases | The JSON markers in `GPU_LEASE_DIR` (default `~/.cache/gpu-lease`: kind, holder, age, idle, beats, budgets), what the overlay's plugins add (their own markers and waiters), and while this tab is open the router's `/v1/lease` (warm state) and `/idle` (reasons). "Waiting" is inferred (a plugin's markers beside an open lease, the router's idle reasons): no component exposes an ordered queue |
| Speech router | `/upstream/auto/health` and `/idle`, read only while this tab is open and only if `auto` is loaded; jobs in flight from the llama-swap event snapshot |
| Services | `systemctl --user --timestamp=unix show` for every unit `manifest.toml` declares (as `bin/stack` names them) plus `[check] extra_units`: state, since, restarts, boot, timer next run. Services started by llama-swap are listed with their model state |
| Builds | The newest files in `logs/build/` with the last lines of each `.log`, redacted |
| A plugin's tab | whatever its collector reads (see Plugins below) |

## History: the recorder and `/api/history`

llama-swap keeps about an hour of host samples and a list of finished requests that is lost on a restart. `dash_history.py` runs a recorder thread inside the dashboard that copies them into SQLite (default `logs/dashboard/history.sqlite`, created at start, WAL mode) every 10 seconds and keeps 24 hours:

| Table | Content | Source |
| --- | --- | --- |
| `metrics` | the card (util, memory, temperature, power, fan; the NVIDIA card by name, else the first GPU llama-swap reports), CPU mean, memory, swap, load, byte counters of the physical network interfaces | `GET /api/performance?after=<last stored>`; the card is found by its name, not its PCI address |
| `states` | who holds the card and which models are resident (ready or starting) | `/running`, the lease files, the event snapshot |
| `activity` | one row per finished request: model, status, new and cached prompt tokens, output tokens, prefill and decode speed, duration | `GET /api/metrics/activity?limit=200`, each request stored once |
| `events` | the journal: loads, unloads, swaps, lease changes, renders, failed requests | differences between two state samples, and failed requests |

`GET /api/history?range=15m|1h|6h|24h` answers with 240 buckets per series (mean per bucket, null where nothing was recorded), the holder runs, one lane per model (resident runs and a tick per request), the requests of the range newest first, totals, the journal, and `recorded_since`. Before answering it pulls whatever llama-swap still has that the recorder has not copied, so the first hour is complete even right after a start. `GET /api/state` also carries `pulse`: the model's state word (Idle, Loading, Reading, Generating, Working, Error), the active and resident pipeline stages, and the last decode and prefill speeds.

Two limits to know. llama-swap does not say whether a request is reading or generating, so that is estimated: a request in flight for less than the model's usual prefill time (its recent new prompt tokens over its prefill speed) counts as reading, and the progress bar is the time in flight over the model's median duration. A request's `duration_ms` includes a cold model load (12.5 s for 11 tokens on an RTX 3060), so speed is never derived from it: the speeds are llama-swap's own `prompt_per_second` and `tokens_per_second`, and a value of -1 ("not reported") is stored as 0 and shown as nothing. Only the progress estimate uses durations, so it can run slow after a cold start. Cached and new prompt tokens are read as `cache_tokens` and `input_tokens` of the activity record (new prompt tokens are the ones that were processed). The recorder asks read routes only: never `/unload`, never anything under `/upstream/`.

## Layout, drawers and manual GPU use
The left sidebar has three sections. Stack: Overview, GPU and Host (its own strip, the VRAM map, processes on the card, host), Events (the full journal with filter chips and search). Workloads: Speech, Text, Voice, and the workloads of the overlay's plugins. Infra: llama-swap (loaded models, groups, leases, in flight) and Services (units, with a timer and its service as one row). A workload tab is built from llama-swap groups and model names, the systemd units of the same name, the router and the GPU leases, and it hides any block that has no data. The sidebar foot shows the GPU holder. On a phone a scrollable top tab bar lists every section and a bottom bar holds Overview, Speech, llama-swap and Services (a plugin may name others). A click on a request row opens a drawer with its record (tokens cached, new and output, prefill and decode speed, duration, status, path, and whether llama-swap kept a capture; no capture link is shown because llama-swap v278 has no capture route this dashboard may call). A click on a model opens its drawer: command flags from the config (secrets redacted), load and unload history, request counts and median speeds.

`GET /api/slots?model=<id>` reads the loaded model's llama-server slot through llama-swap (`/upstream/<model>/slots`) and answers only while that model has a request in flight, otherwise `{"available": false, "reason": "idle"}`. The page asks every 2 s while a model works. b12855 reports `n_ctx`, `n_prompt_tokens` (the whole sequence so far), `n_prompt_tokens_processed`, `n_prompt_tokens_cache`, `is_processing`, `id_task`, `speculative` and `next_token.n_decoded`. It reports no draft acceptance and no timings, so the speed shown is computed from two samples. `/api/history` carries `model_totals` (per model and overall sums), and `/api/state` carries each model's `spec` (weight file, context, KV type, slots, batch, MTP, chat template, host expert layers) read from its command with the config's macros expanded.

Not collected yet, so not shown: GPU clocks, PCIe and disk IO, speech audio length, language and real time factor, per unit CPU and memory.

Compute processes (CUDA only, `nvidia-smi`) that no llama-swap model owns and that do not descend from a llama-swap process are marked `manual` in `/api/state` (`overview.gpu.processes`). They count as a holder of kind other, get a lane named `manual:<process>` in the history, and show in the header, the VRAM map and the tiles. The command line is read only to find the port and is never sent.

Builds have no tab. While one runs it is in the Overview "Running now" strip, and the recorder writes journal lines when an engine build log starts and stops being written. The collector stays, it feeds that strip and the health line.

## Plugins

An overlay adds tabs and panels without editing this folder (docs/OVERLAY.md). `overlay.toml` names the modules in
`[hooks] dashboard`; each lives in `<overlay>/dashboard/` and has `register(reg)`. The calls are listed in `dash_plugins.py`:

| Call | What it adds |
| --- | --- |
| `reg.add_tab(name, collector)` | a part of `/api/state`: `collector(cfg, ctx)` returns a dict with `status` ({state, line}). A part may carry `render` ({rendering, waiting, loaded, model_state, name, say, detail}), and the GPU holder then reports an outside render in those words |
| `reg.add_units(*names)` | systemd units read with the declared ones. Their journals are never shown |
| `reg.group_kind(group, kind, stage)` | the colour kind (speech, text, render, lease, other) and pipeline stage of a llama-swap group the overlay adds |
| `reg.model_group(prefix, group)` | the group of a model whose name starts with `prefix` |
| `reg.rendering(fn)` | `fn(cfg, inflight)`: an outside job holds the card (the recorder's journal) |
| `reg.leases_extra(fn)` | `fn(cfg, ctx, open_leases)`: holders, waiters and data for the Leases part |
| `reg.redact(pattern)` | a compiled regex masked in every text the page shows |
| `reg.add_static(path)` | a `.js` or `.css` file, served in `/plugins.js` or `/plugins.css` |

The page side pushes an object onto `window.DASH_PLUGINS`: `tabs`, `flags`, `phoneTabs`, `workloads`, `icons`, `kindOfGroup`, `kindLabel`,
`modelKinds`, and the functions `sections`, `serviceRows`, `infraSections` and `eventFilter`. Each function gets `KIT`, the page's own
element helpers, which set text and never HTML. `tests/fixtures/overlay/dashboard/sample_panels.py` and `.js` are a complete small example.

## Two rules that keep it harmless

* **It never keeps a model loaded.** llama-swap restarts a model's idle timer on every request to `/upstream/<model>/...`. The dashboard therefore asks the router only while the Speech router or Leases tab is open, and a plugin must never ask an outside renderer's own routes (it would stay on the card for as long as a page is open). A render shows through its markers and llama-swap's requests in flight.
* **It never deletes.** `gpu_lease.active()` removes stale markers, so the dashboard reads the files itself and shows an ended but uncleaned lease as a warning.

Every text from a log, a command or a status file goes through `dash_redact.clean` (chat bot `bot<digits>:<token>`, bearer and authorization headers, `NAME=secret` pairs, well known key shapes, credentials in URLs, long mixed tokens, and the patterns a plugin adds). The tests cover it.

## Controls (off by default)

Set `DASHBOARD_CONTROLS=1` in `services/dashboard/dashboard.env` (copy `dashboard.env.example`) and restart the dashboard. Each action needs a confirm dialog in the page and a POST to `/api/control` with the token that the dashboard prints in its log at start (`journalctl --user -u dashboard`). With controls off the endpoint answers 403 before it looks at anything else.

| Action | Command |
| --- | --- |
| `restart:<service>` for every plain long running unit of the manifest (llama-swap, asr-preload, and the overlay's own) | `bin/stack restart <service>` (no `--force`: it refuses while a busy hook of the overlay says the card is in use) |

The table is fixed in `dash_controls.py`. The browser sends an action id, never a command.

## Settings

| Variable | Default |
| --- | --- |
| `DASHBOARD_PORT`, `DASHBOARD_BIND` | `8096`, `0.0.0.0` |
| `DASHBOARD_CONTROLS`, `DASHBOARD_TOKEN` | off, random at each start |
| `LLAMA_SWAP_URL` | `http://127.0.0.1:8090` |
| `GPU_LEASE_DIR` | the default of `scripts/gpu_lease.py` |
| `DASHBOARD_HISTORY` | on (`off` disables the recorder; `/api/history` then answers `available: false`) |
| `DASHBOARD_HISTORY_DB`, `DASHBOARD_HISTORY_INTERVAL` | `logs/dashboard/history.sqlite`, `10` seconds |

## Install

The unit is declared in `manifest.toml` (`[services.dashboard]`), so `bin/stack install` renders and links it and `bin/stack up dashboard` starts it. Open the port for your LAN like the others (for example `sudo ufw allow from 10.0.0.0/8 to any port 8096 proto tcp`); `bin/stack doctor` checks it. `bin/stack check` wants the unit active and enabled, so it reports FAIL until the unit has been installed and started.

## Tests

```
python3 -m pytest -q services/dashboard/tests
```

Fake `nvidia-smi` and `systemctl`, the sample plugin of `tests/fixtures/overlay`, a fake llama-swap on a local port (with `/api/performance` and `/api/metrics/activity` for the recorder tests), lease files and a board in a temp dir, the redactor, and the controls refusing when they are off. No GPU needed.

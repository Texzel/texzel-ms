# texzel-ms: a GPU model stack for speech and text

texzel-ms runs the speech and text models of a self-hosted transcription server on one GPU machine, from one manifest and one command.

Speech recognition (ASR) per language, speaker turns, translation, embeddings and text to speech add up to more models
than a 12 GB card holds, and a crash or out of memory error in one should not take the others down.

texzel-ms lists every engine, model and service in `manifest.toml`. It downloads and checks them, then runs them as
systemd user services behind [llama-swap](https://github.com/mostlygeek/llama-swap), a proxy that starts each model on demand and swaps
groups of models on the card.

The target is a reproducible speech server on your own NVIDIA card. AMD, Intel, Vulkan and
CPU only backends are built in but untested.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/stages-dark.png">
    <img src="docs/img/stages-light.png" alt="Three stages (speech, speakers, translation) load one after the other on one 12 GB GPU, while the router and voice activity detection stay on the CPU. The peak is 5,401 MiB, against 10,913 MiB when everything is loaded together." width="90%">
  </picture>
</p>

## Highlights

* Every model is behind llama-swap on one port (8090) and one queue, with one stage at a time on the card.
* The peak is 5.4 GB for a 30 minute recording with speakers and translation (RTX 3060, see Performance).
* A memory guard runs before every GPU start. It waits, then refuses (exit 75) instead of oversubscribing the card.
* Downloads are pinned to a size and SHA256 for every file, and `bin/stack doctor` reports drift.
* `bin/stack update` moves only to a release in a signed list (checked with python-tuf: signatures, version numbers, expiry, and the
  commit and tree hash), runs the check afterwards, and goes back by itself on failure. See "Updating".
* An offline machine updates from a USB folder holding a git bundle and the signed list.
* A dashboard on port 8096 keeps 24 hours of history, and a GPU lease keeps the card for a voice conversation
  ([docs/VOICE-LEASE.md](docs/VOICE-LEASE.md)).
* An overlay holds your own addresses, model sources and workloads, so no public file is edited ([docs/OVERLAY.md](docs/OVERLAY.md)).

## Quick start

The full steps, other backends included, are in [docs/SETUP.md](docs/SETUP.md). You need:

* Linux with systemd; `git`, `curl`, `uv`, `cmake`, a C++ compiler and `ffmpeg`.
* Python 3.11 or newer for `bin/stack`, and 3.12 for the service venvs (`uv` fetches it).
* An NVIDIA card of 12 GB for the published layout (smaller cards: see "Choosing a configuration by GPU memory"), a driver for
  CUDA 13 and the CUDA toolkit (`nvcc` 12 or 13).

There is no release tag yet (see `CHANGELOG.md`), so clone `main`:

```
sudo loginctl enable-linger $USER   # once: user services keep running after you log out
git clone https://github.com/Texzel/texzel-ms.git ~/stack
cd ~/stack
cp settings.example.toml settings.toml
bin/stack backend                   # prints: cuda (found on PATH), then the card
# export CUDA_ARCH=89-real          # uncomment for a card that is not an RTX 30 series (86-real); 89-real is an RTX 40 series
bin/stack fetch                     # engines and about 11 GB of models, each checked
bin/stack fetch crispasr-topk       # the CrispASR build that runs omniASR (optional, so it is fetched by name)
export UV_PYTHON=3.12               # the venvs need 3.12: fastText and the Parakeet CUDA wheel have no 3.13 build
bin/stack install                   # render configs and units, make the venvs
bin/stack up
bin/stack doctor                    # ends with "All checks passed." or a list of fixes
```

`fetch` builds llama.cpp and `crispasr-topk` from source, which takes a while. Then transcribe a file through the speech router:

```
curl -s -F file=@talk.wav -F formats=txt http://127.0.0.1:8090/upstream/auto/v1/transcribe
```

The reply is JSON with `language`, `text`, `segments` (each with its words and their times) and the formats you asked for in
`rendered`. The first call loads the models, so it is slower. The routes are documented in
[texzel-sr](https://github.com/Texzel/texzel-sr), the speech router this stack runs.

omniASR CTC 3B, the model that reads every language, has no upstream GGUF (the file format of llama.cpp and
CrispASR). `fetch` downloads the maintainer's conversion from
[crxssrazr93/omniASR-CTC-3B-v2-GGUF](https://huggingface.co/crxssrazr93/omniASR-CTC-3B-v2-GGUF) and checks it against the pinned size
and SHA256. No account is needed.

Speaker turns need the gated pyannote models. Accept their terms on Hugging Face, then put your token in
`services/speakers/speakers.env` (copy `speakers.env.example`, mode 600).

## How it works

```mermaid
flowchart LR
    C["Clients<br/>Texzel server, apps, curl"] -->|"HTTP :8090"| LS["llama-swap<br/>one port, one queue"]
    subgraph CPU["cpu group: persistent, no VRAM"]
        AUTO["auto<br/>speech router, texzel-sr"]
        PRE["preprocess<br/>VAD and sound labels"]
        TTS["tts front<br/>Piper"]
        PK["parakeet<br/>optional English"]
    end
    subgraph CARD["GPU: one exclusive group at a time"]
        ASR["asr group<br/>omniasr, cohere<br/>(parakeet-gpu, optional)"]
        SPK["speakers<br/>pyannote"]
        TXT["text group<br/>gemma4-e4b, bge-m3, bge-reranker"]
        VOI["voice group<br/>the conversation set, under a lease"]
        OWN["overlay groups<br/>your own models"]
    end
    LS --> AUTO & PRE & TTS & PK
    LS --> ASR & SPK & TXT & VOI & OWN
    AUTO -->|"chunks, turns, translation"| LS
    G["gpu-guard.sh<br/>memory budget per model"] -.-> CARD
    GPU["scripts/gpu.py<br/>backend: cuda, rocm, vulkan, sycl, cpu"] -.-> G
    M["manifest.toml + templates"] -->|"bin/stack install"| GEN["generated/<br/>llama-swap.yaml, systemd units"]
    OV["your overlay<br/>overlay.toml, fragment, hooks"] -->|"merged"| GEN
    GEN --> LS
    style LS fill:#E5482B,color:#fff,stroke:#E5482B
```

A request to `/upstream/<model>/...` reaches that model through llama-swap. The router (`auto`) calls the speech models back through
the same port, one stage after the other. Everything on the card starts behind `gpu-guard.sh`, which asks `scripts/gpu.py` for free
memory on the chosen backend. Your overlay is merged into the generated config; no public file changes.

A model's life on the card:

```mermaid
stateDiagram-v2
    [*] --> Stopped
    Stopped --> Guard: first request to /upstream/model
    Guard --> Loading: budget fits
    Guard --> Refused: still short after the wait, or another whole card lease is open (exit 75)
    Loading --> Ready
    Loading --> Refused: out of memory while loading (llama-swap 500)
    Refused --> Stopped: the router answers 503 no room
    Ready --> Ready: request (the ttl starts again)
    Ready --> Stopped: idle for its ttl
    Ready --> Stopped: another exclusive group is asked for (requests in flight finish first)
```

* llama-swap reads `generated/llama-swap/llama-swap.yaml`. Each entry is a command; llama-swap starts it on the first request to
  `/upstream/<model>/...`, stops it after its idle time (ttl), and swaps a group out before another exclusive group comes in.
* The router (`auto`) cuts a recording at pauses into chunks. omniASR reads every chunk; English and Arabic text is read again by
  Cohere Transcribe 2. Then it repairs the script, asks pyannote for speaker turns and Gemma for a translation, one stage at a time.
* omniASR CTC 3B (Meta) is a CTC model that scores each 20 ms frame against letters, so it reads any language without
  a hint. The files are quantized, and Q4 and Q8 store weights in about 4 or 8 bits, which cuts memory at a small cost in accuracy.
* The engines are llama.cpp (built from source with `patches/llama.cpp`), CrispASR (a ggml runtime for speech models) and Python services
  under `services/`, each with its own `.venv`.
* The manifest names every engine, model and service. `templates/` hold the llama-swap config with placeholders (`{root}`,
  `{engine:NAME}`, `{model:NAME}`). `bin/stack install` renders them into `generated/` with the systemd units. Never edit `generated/`.
* A busy hook is a small module of your overlay that says "a job runs on the card, do not restart or unload
  now". A lease reserves the card for one job (a voice conversation, or a whole card job of your overlay) until it ends or times out.

| Folder | Role |
| --- | --- |
| `services/router` | Runs texzel-sr (installed by tag into its venv) with `box_plugin.py`: the lease routes, the busy reasons for `/idle`, the 503 for memos while a lease is open |
| `services/speakers` | pyannote speaker turns, one job at a time |
| `services/preprocess` | Silero VAD (voice activity detection: where speech is) and YAMNet sound labels per chunk, on the CPU |
| `services/parakeet` | Optional English on the CPU: NVIDIA Parakeet TDT 0.6B v2 int8 through sherpa-onnx |
| `services/tts` | Text to speech with an OpenAI shaped `/v1/audio/speech` ([docs/TTS.md](docs/TTS.md)) |
| `services/dashboard` | The dashboard ([services/dashboard/README.md](services/dashboard/README.md)) |
| `services/mtls-front` | An optional Caddy front for mutual TLS ([docs/MTLS.md](docs/MTLS.md)) |

## Models and routes

Everything is on port 8090. llama-swap's OpenAI routes (`/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`,
`/v1/audio/transcriptions`) pick the model from the `model` field; `/upstream/<model>/...` reaches one model directly.

| Model id | What it is | Main routes |
| --- | --- | --- |
| `auto` | The speech router (texzel-sr) | `/upstream/auto/v1/transcribe` (whole recordings), `/v1/audio/transcriptions` (chunks), `/v1/speakers`, `/v1/jobs/<id>/cancel`, `/v1/lease`, `/health` |
| `omniasr` | omniASR CTC 3B Q4 (any language) | CrispASR server: `/inference`, `/v1/audio/transcriptions` |
| `cohere` | Cohere Transcribe 2, Q4 (English, Arabic and 12 more) | as `omniasr` |
| `gemma4-e4b` | Gemma 4 E4B, all text jobs (translation, notes, chat) | `/v1/chat/completions` |
| `bge-m3` / `bge-reranker` | Embeddings (1024 dimensions, 100+ languages) and reranking | `/v1/embeddings` / `/v1/rerank` |
| `speakers` | pyannote community-1 speaker turns | reached through `auto` (`/v1/speakers`) |
| `preprocess` | Speech regions, sound labels, SNR (CPU) | `/upstream/preprocess/v1/preprocess` |
| `tts` | Text to speech: Piper on the CPU, Kokoro on the card under a voice lease | `/upstream/tts/v1/audio/speech` |
| `parakeet`, `parakeet-gpu` | Optional English (`stack fetch parakeet-tdt-v2-int8`, router `PROFILE=cpu-english`) | `/v1/audio/transcriptions` |

llama-swap's own `/running` and `/health` show what is loaded. `bin/stack export texzel` prints these endpoints for Texzel's `config.yaml`.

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
| `stack update [--dry-run] [--to REV]` / `--rollback` | Move to a signed release and check it, going back by itself on FAIL (see "Updating") |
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
| `<overlay>/overlay.toml` | Manifest additions, hooks, lease kinds, root links ([docs/OVERLAY.md](docs/OVERLAY.md)) |
| `services/speakers/speakers.env` | `HF_TOKEN` for the gated pyannote models (mode 600) |
| `services/dashboard/dashboard.env` | The dashboard's settings (services/dashboard/README.md) |
| `profiles/budgets.toml` | Measured memory budgets per model; the template, the guard, the router ladder and the lease agree with it (`tests/test_budgets.py`) |

Environment: `STACK_ROOT`, `STACK_OVERLAY`, `STACK_LOCAL`, `STACK_SETTINGS` override the paths above. `STACK_UPDATES_PYTHON` names the
Python that reads the signed release list (the default is the python of the `[updates]` venv). `GPU_GUARD_WAIT_S` (default 20)
is how long the guard waits for memory before it refuses. `CUDA_ARCH` (default `86-real`) is the card generation the CUDA builds target.

## Updating

`bin/stack update` moves the checkout to a new version only when that version is in a signed release list. Without that check, whoever can
write to the git remote could run code on the machine.

The list follows TUF (The Update Framework), a format for signed update metadata. Four roles, each with its own key, sign it. Every file
has a version number and an expiry date. The `texzel-release` tool of texzel-updates writes it, and `scripts/release_check.py` reads it with
python-tuf, the reference client.

```mermaid
flowchart TD
    A["stack update"] --> B["read the signed list from the first mirror that answers"]
    B -->|"bad signature, older version, expired, changed file"| X["refuse: nothing changes"]
    B --> C["take the newest release of the channel, or the --to commit"]
    C -->|"commit not listed, or its tree hash differs"| X
    C --> D["save the old version, move, install, up, reload, check"]
    D -->|"check fails"| E["go back to the old version"]
```

### What is checked

1. The list is read against the root in `scripts/update_root.json`. It never comes from a mirror. The signatures, the version numbers (a list
   that goes back to an older version is refused), the expiry dates and the hash of every file are checked.
2. Without `--to`, the newest release of the channel is the target. Commits on origin that nobody released are not offered.
3. The target commit must be listed, and its git tree hash must equal the listed one. `--to` a commit that is not listed is refused.
4. Then the move works as it did before. The old version is saved, the check runs, and a failure goes back by itself. `--rollback` needs no list.

A release is a target `ms/<channel>/texzel-ms-<version>.json` that holds `{"commit": "...", "tree": "..."}`. The publisher makes the file with
`tools/release_target.sh REV VERSION [OUTDIR]`, then lists it with `texzel-release stage` and `add` (see texzel-updates).

### Commands

| Command | What it does |
| --- | --- |
| `stack update` | Move to the newest signed release of the channel |
| `stack update --to REV` | Move to that commit, if it is a signed release |
| `stack update --dry-run` | Say what would happen and whether the version is verified |
| `stack update --unverified` | Skip the signed list check. It prints a warning and marks the update UNVERIFIED in `logs/update/update.log` |
| `stack update --offline DIR` | Read the git bundle `DIR/texzel-ms.bundle` and the signed list `DIR/texzel-updates.tar` instead of the network |
| `stack update --offline DIR --accept-stale` | The same, when the list has expired. Signatures, versions and hashes are still checked. The output says "Freshness not checked" |
| `stack update --rollback` | Go back to the saved version |

### An update with no network

On a machine with network, make the folder. Put it on a USB stick.

```
git bundle create /media/usb/texzel-ms.bundle --all
texzel-release bundle --repo repo /media/usb/texzel-updates.tar
```

On the offline machine:

```
bin/stack update --offline /media/usb
```

The list expires 7 days after it was last signed, and `texzel-release bundle` refuses to pack an expired one. A stick that sat in a drawer for a
month needs `--accept-stale`, which you give on purpose.

## GPU backends

| Backend | Status |
| --- | --- |
| `cuda` (NVIDIA) | Tested on an RTX 3060 12 GB |
| `rocm` (AMD) | Untested, community help welcome |
| `vulkan` (any vendor) | Untested, community help welcome |
| `sycl` (Intel) | Untested, community help welcome |
| `cpu` (no GPU) | Untested, community help welcome |

```mermaid
flowchart LR
    S{"settings.toml<br/>backend"} -->|"named"| B["that backend"]
    S -->|"auto (default)"| A["first vendor tool on PATH:<br/>nvidia-smi: cuda<br/>rocm-smi or amd-smi: rocm<br/>xpu-smi or sycl-ls: sycl<br/>vulkaninfo: vulkan<br/>none: cpu"]
    B & A --> E["engine builds (build-&lt;backend&gt;)<br/>PyTorch wheel index<br/>memory reader in scripts/gpu.py"]
```

The backend picks the llama.cpp and CrispASR builds, the PyTorch wheels and the memory query; only `scripts/gpu.py` runs a vendor tool.
`parakeet-gpu` is CUDA only and falls back to Parakeet on the CPU. pyannote runs on the CPU under `vulkan` and `cpu`. Details,
and every model's fallback: [docs/BACKENDS.md](docs/BACKENDS.md).

## Choosing a configuration by GPU memory

On a smaller card the stack uses smaller models and adds no heavy workarounds. The out of memory
ladder (below) stays on every tier.

The repository ships one layout, the 12 GB one. It runs as is on 12 GB and more, and on 8 GB with
`min_vram_mb` lowered. Profile files for 6 and 4 GB are planned. Until then, add the smaller models they need (Gemma 4 E2B, and
omniASR CTC 1B Q8 for 4 GB) through your overlay; their guard budgets are already in `profiles/budgets.toml`.

Cohere Transcribe 2 helps the small tiers. At Q4 it peaks at 1,860 MiB, less than the Cohere Transcribe 1 Q6_K (2,350 MiB) that
the first small layouts used, and it reads English better (CER 1.7 against 2.4 for Cohere 1 Q8). So every GPU tier keeps it, and
6 GB keeps the full speech pair of the larger cards.

```mermaid
flowchart LR
    Q{"How much GPU<br/>memory do you have?"} -->|"none"| CPU["Processor only<br/>backend = cpu"]
    Q -->|"4 GB"| S["Small<br/>overlay: omniASR 1B, Gemma E2B,<br/>one model at a time"]
    Q -->|"6 GB"| C["Compact<br/>overlay: Gemma E2B"]
    Q -->|"8 GB"| B["Balanced<br/>published layout,<br/>min_vram_mb lowered"]
    Q -->|"12 GB"| F["Full<br/>published layout as is"]
    Q -->|"16 GB or more"| F2["Full, or every group<br/>loaded together"]
    style F fill:#E5482B,color:#fff,stroke:#E5482B
```

### Where the numbers come from

* [M12] was measured on the RTX 3060 12 GB, with the whole card.
* [Mcap] was measured on the same RTX 3060, with a holder program that left only the tier's free memory (7,815, 5,767 or 3,719 MiB),
  2026-11-28, one run each. Those runs used the Cohere Transcribe 1 quants of that day, not Cohere 2. Fit is real; speed is the
  3060's, so a real smaller card is slower.
* [C] was computed from the model sizes in `profiles/budgets.toml`, not measured. The usable limit of a card is its size minus the
  driver's share and a margin, which is about 2.9, 5.0 and 7.0 GB for 4, 6 and 8 GB.

| | No GPU | 4 GB (Small) | 6 GB (Compact) | 8 GB (Balanced) | 12 GB (Full) | 16 GB or more |
| --- | --- | --- | --- | --- | --- | --- |
| **Settings** | `backend = "cpu"`; overlay: omniASR 1B Q8, Gemma 4 E2B | overlay: omniASR 1B Q8, Gemma 4 E2B; the `asr` group swaps (one model on the card) | overlay: Gemma 4 E2B in the text group, bge-m3 on the CPU | published layout; `[stack] min_vram_mb = 7500` in `stack.local.toml` | published layout | published layout; optionally an overlay fragment that makes the groups non exclusive |
| **Speech models** | omniASR 1B Q8 and Cohere on the CPU | omniASR 1B Q8 (2,250 MiB peak), then Cohere 2 Q4 (1,860) for English chunks [C] | omniASR 3B Q4 with Cohere 2 Q4: 4,586 MiB peak [C] | the same pair [C] | the same pair [M12] | the same pair |
| **Text models** | Gemma 4 E2B on the CPU | Gemma 4 E2B (1,600 MiB peak) | Gemma 4 E2B | Gemma 4 E4B, bge-m3, bge-reranker | the same | the same |
| **Layout** | none | staged, one model at a time | staged | staged | staged: 5.4 GB peak for 30 minutes [M12] | staged, or all loaded: 10,913 MiB peak [M12] |
| **ASR mode** | on-demand | on-demand | on-demand | on-demand or always-on | always-on | always-on |
| **Works** | memos and long jobs, slowly; speakers on the CPU | memos, long jobs, speakers, translation; English read again by Cohere | everything; voice with Piper, one language at a time (Cohere 2 plus E2B: 3,460 MiB [C]) | everything; English voice set 6,798 MiB [C], Kokoro when there is room | everything [M12] | everything, with no reload between stages |
| **Does not** | voice (70 s a turn [Mcap]) | voice (11 to 13 s a turn [Mcap]) | Kokoro on the card | voice for any language at once with Gemma 4 E4B (8,636 MiB [C]) | | |
| **Speed** | memo 33 s warm; 3 minutes of audio in 602 s [Mcap] | memo 12.6 s warm; 30 minutes in 359 s [Mcap] | memo 1.4 s warm; 30 minutes in 190 s [Mcap] | memo 1.8 s warm; 30 minutes in 199 s [Mcap] | memo 2.4 s warm; 30 minutes in 203.5 s [M12] | 30 minutes in 197 s, all loaded [M12] |
| **Quality** | as Small | Tamil CER 9.5 instead of 7.8; English as Full; Gemma E2B | speech as Full; Gemma E2B scored 43 of 60 against 46 for E4B | as Full | the reference | as Full |
| **On the CPU** | everything | the router, VAD, Piper | the router, VAD, bge-m3, Piper | the router, VAD, Piper when Kokoro does not fit | the router, VAD, Piper | the router, VAD |

* The quality figures [M12] are character error rates on 50 public clips per language and Gemma's score on 30 owner style
  questions. If a tier's pair does not fit at run time, the ladder takes omniASR 1B Q8 (when named) or the CPU.
* The [Mcap] speed times on 4 and 6 GB used omniASR 1B Q8 with Cohere 1 Q6_K. The layouts above, with Cohere 2, are not measured
  yet.

## Behaviour on failure and limits

```mermaid
flowchart TD
    REQ["a model is asked for"] --> GU{"gpu-guard.sh:<br/>budget free?"}
    GU -->|yes| RUN["start the model"]
    GU -->|"no, after 20 s"| REF["guard refuses<br/>exit 75"]
    RUN -->|"dies while loading"| DIE["llama-swap 500<br/>exited prematurely"]
    REF --> NR["router reads no room"]
    DIE --> NR
    subgraph L["the ladder, per chunk or stage"]
        direction LR
        T1["1. retry once<br/>after 10 s"] --> T2["2. a smaller model<br/>if one is named"] --> T3["3. the processor<br/>if one is named"] --> T4["4. 503 no room<br/>the caller asks again"]
    end
    NR --> L
```

* When there is not enough memory, the guard refuses and the router climbs the ladder above, one rung per chunk or stage. Rungs 2 and 3 need a
  model named in the router's environment (`ASR_SMALLER_MODEL`, `ASR_CPU_MODEL` and others); the public template names none for speech.
  The router never unloads or kills anything. The full ladder: [docs/OOM-LADDER.md](docs/OOM-LADDER.md).
* When a model crashes, a direct call gets llama-swap's 500. Through the router a chunk is tried again after 2 s, then answers 502
  `asr_failed`, never an empty text. llama-swap stays up and starts the model again on the next request.
* A short memo is slow. The staged layout (one group on the card at a time) loads each stage again for every job, so a short memo
  with speakers and translation takes 30 to 37 s instead of 3.5 s. Long recordings pay it once. Change the groups in
  `templates/llama-swap/llama-swap.yaml`.
* `stack update` refuses, and changes nothing, when the signed list cannot be read, has expired, went back to an older version, is not
  signed by the trusted root, names a changed file, or does not list the commit. No mirror set also refuses. The text says why and names
  `--unverified`, the way out at your own risk.
* The shipped root `scripts/update_root.json` is the Texzel update root (version 1, made on 11 December 2026). To use your own release
  list instead, set `[updates] root` and `mirrors` in `stack.local.toml`.
* The check reads the list and the small release file only. It does not touch a service, the card or the model files, which keep their
  size and SHA256 pins in `manifest.toml`.
* The MMS aligner (`mms-fa`) is CC BY-NC 4.0, non-commercial only, and never fetched unless named. Parakeet is CC BY 4.0
  and needs a credit (`CREDITS.md`).
* Windows or macOS, more than one GPU, profile files for cards under 8 GB (see the section above) and authentication on port
  8090 are not done. For authentication, use docs/MTLS.md or a firewall.

## Performance

Measured by the maintainers on one machine with an NVIDIA RTX 3060 12 GB (Linux), 2026-11 and 2026-12. The raw results are in the
maintainers' deployment notes, which are not public yet. The memory figures are also in `profiles/budgets.toml`.

CER and WER are the character and word error rates in percent. The real time factor is compute time over audio length (0.028
means 1 hour of audio in about 100 s). FLEURS is Google's public speech test set.

| What | Result |
| --- | --- |
| 30 minute recording, speakers and translation, staged layout | 203.5 s, peak 5,401 MiB (everything loaded together: 197.0 s, peak 10,913 MiB) |
| 30 minute recording, transcript only, warm (omniASR 3B Q4 with Cohere Transcribe 1) | 102.4 s (Whisper large v3 on the same card: 73.7 s) |
| 20 s memo, transcript only, cold / warm | 12.3 s / 2.4 s |
| 20 s memo, all stages, cold | 36.6 s |
| Cold load: omniASR 3B Q4 / Cohere Transcribe 1 Q8 / Gemma E4B | 4.27 s / 4.27 s / 5.27 s (median of 3) |
| VRAM after an unload | 1 MiB, freed within 0.02 s; 20 jobs in a row left 0 MiB behind |
| Cohere Transcribe 2 (Q4_K, Q5_K layers), FLEURS English | CER 1.7, WER 4.7, real time factor 0.028, peak 1,860 MiB |

## Where it fits in Texzel

Texzel is a self-hosted voice recorder system: you wear a small recorder, and your own server turns the day's audio into searchable
text, summaries and notes. It works in English, Tamil, Sinhala and mixed speech.

texzel-ms provides the models that texzel-sr calls:

```mermaid
flowchart LR
    subgraph Wear["On the body"]
        FW["Recorder firmware<br/>texzel-fw"]
    end
    subgraph Phone["Phone and desktop"]
        APP["Relay app<br/>texzel-app"]
        TRAY["Desktop tray<br/>texzel-tray"]
    end
    subgraph Server["Your server"]
        SRV["Texzel server<br/>recordings, search, Ask, voices, web UI, API"]
        EXT["Extensions<br/>built with texzel-ext"]
        RT["Extension sandbox<br/>texzel-rt"]
        VE["Voice prints<br/>texzel-ve"]
    end
    subgraph GPU["Model server (can be the same machine)"]
        SR["Speech router<br/>texzel-sr"]
        TRL["Tamil correction<br/>texzel-trl"]
        MS["Model stack<br/>texzel-ms: llama-swap and the models"]
    end
    PROTO[["Device protocol<br/>texzel-proto"]]
    FW -->|Bluetooth, sealed audio| APP
    APP -->|HTTPS| SRV
    TRAY -->|HTTPS| SRV
    SRV --> RT --> EXT
    SRV --> VE
    SRV -->|HTTP| SR
    SR --> TRL
    SR -->|HTTP| MS
    PROTO -.-> FW
    PROTO -.-> APP
    PROTO -.-> SRV
    style MS fill:#E5482B,color:#fff,stroke:#E5482B
```

The highlighted box is this repository. Dotted lines mean "shares the format": the firmware, the app and the server all speak the device
protocol.

| Repository | What it is |
|---|---|
| [texzel-sr](https://github.com/Texzel/texzel-sr) | Speech router: chunking, language routing, script repair, speakers, translation. Runs inside this stack |
| [texzel-trl](https://github.com/Texzel/texzel-trl) | Tamil transliteration correction, used by the router |
| [texzel-ms](https://github.com/Texzel/texzel-ms) (this one) | GPU model stack: llama-swap and the models |
| [texzel-ext](https://github.com/Texzel/texzel-ext) | Extension kit (coming soon) |
| [texzel-proto](https://github.com/Texzel/texzel-proto) | Device protocol (coming soon) |
| [texzel-ve](https://github.com/Texzel/texzel-ve) | Voice prints (coming soon) |
| [texzel-rt](https://github.com/Texzel/texzel-rt) | Extension sandbox (coming soon) |

You can use texzel-ms without the rest of Texzel: any client that speaks OpenAI's transcription or chat API, or llama-swap's
`/upstream/<model>/` routes, can use it.

## Development

```
python3 -m pytest -q tests services/dashboard/tests services/tts/tests services/preprocess/tests services/speakers/tests services/parakeet/tests
bash tools/ci.sh
```

* The tests need Python 3.11 or newer with pytest, PyYAML and numpy. No GPU.
* `tests/test_update_signed.py` builds a signed release list with the real texzel-updates tool and serves it over local HTTP. It needs
  python-tuf and texzel-updates in the Python that runs pytest, and is skipped without them. Run it with `PYTHON=<such a python> bash tools/ci.sh`.
* `nvidia-smi`, `systemctl` and llama-swap are fakes in the tests; the other backends' memory readers run on recorded sample outputs.
* `tools/ci.sh` runs every suite and the scrub check (`tools/scrub_check.sh --neutral`: no secrets, home paths, private hosts or
  personal names in tracked files). The router suite runs only when `services/router/.venv` exists, which `bin/stack install`
  makes (with `UV_PYTHON=3.12`; add `pytest` and `httpx` to that venv to run it).

## Versioning, licence, credits, contributing

* Versioning follows semver; `0.x` may still break between minor versions. Ports and model ids are a contract with clients. See
  `CHANGELOG.md`.
* Licence: Apache 2.0. See `LICENSE` and `NOTICE`. The name Texzel and the logo are not open licensed.
* Credits: `CREDITS.md` lists every model and tool the stack downloads or runs, with its licence. No model is shipped in this repository.
* Contributing: open an issue first for a large change. Every change needs a test. Reports from the untested backends are welcome.

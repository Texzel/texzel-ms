# The GPU lease and the voice group (WP-V6)

Texzel `docs/plan-voice-ask.md`, section 6.3. Code: `scripts/gpu_lease.py` (the registry), `services/router/leases.py` (the routes and the
warm up), the `voice` group in `templates/llama-swap/llama-swap.yaml`.

## The promise

A voice conversation needs five models on the card at once: Gemma 4 E4B, one ASR model (Cohere for English, omniASR for Tamil or
Sinhala), the bge-m3 query embedder and Kokoro. Measured 2026-11-28 on an RTX 3060 12 GB: peak 9.8 GB with both ASR models, 7.3 GB
for one language. Another workload that takes the whole card (an image renderer, a batch job) must not share the card with it. The
lease keeps them apart. llama-swap stays the scheduler: nothing here calls `/unload` or restarts it, and a job that is running is
never touched.

## Routes (on the router, `$SPEECH_SERVER/upstream/auto/...`)

| Route | What |
| --- | --- |
| `POST /v1/lease` | `{holder, language: en/ta/si/any, models?, max_idle_s, max_total_s, warm}`. 200 with the lease and `warm.state`. 409 when refused |
| `POST /v1/lease/<id>/beat` | every 15 s; `{"turn": true}` marks a turn. 404 `lease ended` when it is gone |
| `GET /v1/lease`, `GET /v1/lease/<id>` | the open leases with their warm state (`warming`, `ready` with `ready_s`, `failed` with the models that did not load) |
| `DELETE /v1/lease/<id>` | the conversation ended |

The lease is a marker file in `~/.cache/gpu-lease` (`GPU_LEASE_DIR`).

**It ends** when the holder releases it, after 120 s with no turn, after 15 minutes in all, or after 3 missed beats. A stale marker is
deleted on the next read. **It is refused**, never forced, when a busy hook of the overlay says the card is in use (for example an
outside render, docs/OVERLAY.md), when another conversation or a whole card lease holds the card, or when the router has a recording
in flight. The 409 body carries `say` ("Your server is busy. This answer is
slower.") and the fallback chain of plan 6.3 (5): the provider the owner picked, then the processor path (Piper and the filler "Let me
check."), then "I will send the answer to your phone."

## When the card is shared: 503 "no room" (2026-11-28)

Besides the 409 for a busy card or another conversation, the grant checks that the set **fits the card as other programs leave it**
(`gpu_lease.fit`, measured peaks in `profiles/budgets.toml`; the models of llama-swap itself do not count, the swap to the voice group
frees them). If it does not fit: **HTTP 503** `{"error": "no room", "code": "no_room", "state": "waiting_for_gpu", "granted": false, "say", "fallback", "fit": {need_mb, available_mb, foreign_mb, smaller?}}`, nothing is written, nothing is unloaded. A load that is refused after the grant (the
holder came later, or the estimate was short) is retried once after 5 s and then the lease is given up with the same 503 on the next poll or
beat. Texzel falls back to Piper on the processor and a smaller model set (`fit.smaller`), or a short "busy" reply. Details and the
measured results: `docs/OOM-LADDER.md`, "The voice path follows the ladder". `VOICE_FIT=off` skips the check (a test switch).

## Who waits

* **Texzel's queue.** Memos, enrichment and summaries wait while a lease is open. The router enforces it too: `/v1/transcribe`,
  `/v1/enrich`, `/v1/speakers` and the chunk route answer **503** `{"code": "voice_lease", "state": "waiting_for_gpu"}`, because
  loading the ASR or text group would unload the voice models. `GET /idle` reports the lease as a reason.
* **The voice turns** call the `-voice` models through llama-swap (`/upstream/cohere-voice/...`), not through the router's job routes.
* **asr-preload** (`scripts/asr_preload.py`): a lease counts as busy, so nothing is preloaded during a conversation. The voice models
  are not in its ASR list, so they block it too; after the lease ends they leave by their own ttl and the normal rule resumes.
* **Parakeet** (`device=auto`) uses the processor while a lease is open.
* **The TTS service** asks for the GPU voice (Kokoro) only while a voice lease is held (`gpu_lease.held("voice")`). Without one it uses
  Piper on the CPU, per turn, logged. See `docs/TTS.md`.
* **An outside workload** (an image renderer, a bot, anything outside this repo that takes the card). Before it starts: write its own
  marker first, so its busy hook reports it and no new voice lease is granted. Then wait with
  `python3 scripts/gpu_lease.py wait --timeout 900` (exit 0 when clear), or poll `GET /upstream/auto/v1/lease` every 2 s while
  `voice_held` is true. Then start the job. A lease already open finishes first. Do not touch the renderer's own routes while waiting:
  a request to `/upstream/<model>/...` starts that model, which unloads the voice models.
* **A whole card lease** (an overlay's `[leases.<kind>]`, docs/OVERLAY.md). `POST /v1/lease` with `kind` takes the card for one job,
  with its own limits and reason. It loads nothing (the job loads its own model), blocks memos with the code `<kind>_lease`, and
  `gpu-guard.sh` refuses every model whose `GPU_GUARD_ROLE` is not that kind while it is open.

## Hiding the cold start

Measured: a warm turn 1.5 s, the first turn from an empty card 25.6 s (ASR 5.8, embedder 4.3, Gemma 12.1, Kokoro 3.4, one after
the other). What this design does about it:

1. **Warm on press.** The lease is asked for at the first press, and the grant starts loading every model of the conversation at
   once, on a background thread (`leases.warm_all`). The loads now overlap each other and the owner's speech, so the 25.6 s becomes about
   the slowest single load, Gemma's 12 s, minus the time the owner spends speaking and the relay takes. The reply of the grant does not
   wait. Gemma is started first.
2. **One ASR model per language** (`gpu_lease.models_for`): English loads Cohere only, Tamil or Sinhala omniASR only. That saves a 6 s
   load and 2.5 GB. `language: any` loads both.
3. **A first decode** of a tone is sent to each ASR model once loaded, so the first real decode does not pay for kernels and buffers.
4. **Beats touch the loaded models** (their health route), so llama-swap's ttl never unloads them in the middle of a conversation.
5. **Not done, and why.** The ASR pair of the staged layout is usually warm already (asr-preload), but the exclusive `voice` group
   unloads it and loads its own `-voice` copies: llama-swap lets a model sit in one group only. Sharing the process would need
   `cohere` and `omniasr` in both groups, which llama-swap v226 cannot do. If the first turn still feels slow, the next step
   is to ask for the lease earlier (when the device wakes, not at the first press), which is Texzel's side. Gemma's 12 s cannot be
   hidden below the time between press and end of speech by this service alone.

**Measured on an RTX 3060 12 GB, 2026-11-28** (texzel `docs/plan-voice-ask.md` 6.8): the first turn from an empty card took 18.2 s without the warm up and 7.0 s with it (the owner speaking for 5 s), 9.0 s with 3 s of speech. All five models were loaded about 16 s after the grant. A warm turn takes 3.7 to 3.9 s on the server: 2.2 s of it was Kokoro, because the TTS service started `crispasr` for each sentence and loaded the model again. **Fixed 2026-11-28:** the service keeps a warm `crispasr --server` per voice, Kokoro takes 0.94 s a sentence (0.70 s of it the engine, a busy processor included) and the engine leaves the card with the lease (`docs/TTS.md`, "The warm engine"). The full English set (Cohere Q8, E4B, bge-m3, Kokoro) measured 7,345 MiB resident, warm up 14.3 s from an empty card.

## Tests

`tests/test_gpu_lease.py` (grant, refuse, beats, the three ends, whole card kinds, the preload and Parakeet rules, the template),
`services/router/tests/test_leases.py` (the routes through the real router handler, the parallel warm up, the 503 for memos and chunks).

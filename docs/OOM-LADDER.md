# Out of memory: the guard, the 503 and the ladder

Written 2026-11-28 (texzel `docs/plan-hardware-profiles.md`, section 7). Fixes found on the box the same day are marked "fixed".

## gpu-guard.sh refuses (fixed)

`scripts/gpu-guard.sh NEED_MB -- command` waits up to `GPU_GUARD_WAIT_S` (20) for NEED_MB of free VRAM. If the card is still
short it prints `gpu-guard: no room: only N MB free, need M; refusing to start (exit 75)` and **exits with code 75**
(EX_TEMPFAIL) without starting the model. Before this, it logged "starting anyway" and started the model, which then ran out of
memory in the middle of a job. With no `nvidia-smi` (no NVIDIA card) there is nothing to guard and the command starts at once.
Test: `tests/test_gpu_guard.py`, with a fake `nvidia-smi`.

## What llama-swap and the router do with the refusal

llama-swap sees a model that exited while loading and answers the request with an error. It has no hook to change that, so the
router reads the error:

* `services/router/ladder.py` `check()` turns a reply into `NoRoom` when its body has an out of memory line (CUDA, llama.cpp,
  torch, pyannote), the exit code 75, a nested router's "no room", or "exited prematurely" while the free VRAM is under the
  stage's budget (`NEED_MB`, the gpu-guard numbers). **Since 2026-11-28 "exited prematurely" is no room whatever the free memory says at
  that moment** (see the W5 fix below): the squeeze may be over by the time the reply is read.
* The chunk route (`/v1/audio/transcriptions`, `/inference`) answers **HTTP 503** `{"error": "no room", "code": "no_room",
  "state": "waiting_for_gpu", "retry_after_s": 600}`. It no longer swallows the error as an empty text.
* Any other error is not retried and keeps its status.

## The ladder (per stage, one rung at a time)

| Rung | Name | What happens |
| --- | --- | --- |
| 0 | first | the stage as asked |
| 1 | retry | wait `RETRY_WAIT_S` (10 s), same model once more |
| 2 | smaller | speakers: embedding batch 4, then 1 (`SPEAKER_LADDER_BATCHES`, default `8,4,1`). Speech: `ASR_SMALLER_MODEL`. Text: `TRANSLATE_SMALLER_MODEL`. A rung with no model named is skipped |
| 3 | cpu | speakers: `device=cpu` (own pyannote copy). Speech: `ASR_CPU_MODEL`. Text: `TRANSLATE_CPU_MODEL` |
| 4 | wait | `NoRoom`: HTTP 503 "no room" with the whole report. The router never deletes or forces anything (no unload, no kill, no step past a lease). The caller holds the audio and asks again |

* Each ASR chunk climbs by itself, so chunks already read are kept. Speakers and translation climb per call.
* Every step is one line in the router log. A job that ends on a rung still answers 200 and carries
  `"ladder": {"rung", "rung_name", "degraded", "steps": [{stage, rung, rung_name, model, outcome, reason, message}]}`.
  `message` holds the Activity words of plan section 7.
* `GET /health` has `"oom": {"oom_last_hour": {stage: n}, "fits": bool}`. Three out of memory errors on one stage in one hour
  make `fits` false (the circuit breaker).
* `services/speakers` takes the form fields `embedding_batch` and `device=cpu`.
* Tests: `services/router/tests/test_ladder.py` (injected out of memory errors at every rung and through `/v1/transcribe`).

Not built here (Texzel side): parking a job for 24 hours with a retry every 10 minutes, "Redo with the full model", the
`job.degraded` event. They read the `ladder` field and the 503.

## Parakeet on the GPU (fixed 2026-11-28)

* The wheel pin is `sherpa-onnx==2.0.3+cuda12.cudnn9.onnxruntime1.28.2`.
* The router cuts a GPU Parakeet request into pieces of at most 30 s (`PARAKEET_GPU_CHUNK_S`, `gpuchunks.py`), cut at the
  quietest moment near each limit, and joins the replies with their times moved back. 30 s peaks at 1.2 GB, so the 2000 MB guard
  holds. The CPU model takes the whole request.
* The reply names the device that ran: header `X-Device: gpu|cpu` (with `X-Routed-Model`). The GPU service now refuses to start
  when libcuda shows no device (`CUDA_VISIBLE_DEVICES=`), so a fall to the processor is retried on `parakeet` and reported as
  `parakeet` and `cpu`, not `parakeet-gpu`.

## Checked on the box (2026-11-28, RTX 3060 12 GB, a private llama-swap on :8099, the fixes of `fbb1116` to `f189006`)

* **The guard refuses.** `GPU_GUARD_WAIT_S=2 scripts/gpu-guard.sh 99999 -- echo STARTED` printed `gpu-guard: no room: only 9659 MB free, need
  99999; refusing to start (exit 75)` and never ran `echo`. Simulated safely, nothing was loaded.
* **Parakeet on the GPU, chunking and labels.** A 75 s English file with `device=gpu` and a free card: `X-Device: gpu`, `X-Routed-Model:
  parakeet-gpu`, 14.5 s warm (20.6 s cold) and the same file with `device=cpu`: `X-Device: cpu`, `X-Routed-Model: parakeet`, 14.1 s. With a holder
  that left 1,500 MB free (the guard needs 2,000) `device=gpu` was refused by the guard and the router answered from the processor,
  labelled `X-Device: cpu`, `X-Routed-Model: parakeet` (40 s, cold). A low priority Blender render was using all 4 cores during these runs, so the speeds are not clean; the GPU was not faster than the processor for this 75 s file.
* **The ladder with real out of memory (W5, 50 Tamil clips, one job each, Compact card 5,767 MiB free and Balanced 7,815 MiB free).** A holder
  of our own took the card for each clip: A none (20 clips), B all of it for 9 s (10), C leaving 2,400 MiB for the whole job (10), D leaving 800 MiB
  (10). The guard wait was 5 s (`GPU_GUARD_WAIT_S=5`) to keep the run short.

| | A (no squeeze) | B (9 s squeeze) | C (2,400 MiB free) | D (800 MiB free) | Failures |
| --- | --- | --- | --- | --- | --- |
| Balanced, before the fix below | rung 0 for 6 of 6 | rung 1 (retry) | rung 2 (1B model) | **HTTP 500, 0 of 3 saved** | 3 of the first 15 |
| Balanced, after the fix | 20 on rung 0 | 8 saved by the retry, 1 needed nothing, **1 empty text with HTTP 200** | 10 saved by rung 2 (smaller model) | 10 saved by rung 3 (processor) | **1 of 50** |
| Compact (no smaller model named) | 20 on rung 0 | 10 saved by the retry | 10 saved by rung 3 (processor) | 10 saved by rung 3 (processor) | **0 of 50** |

  Median time of a job: A 4.6 to 6.7 s, B 19 to 22 s (the 10 s retry wait is in it), C 26 s (rung 2) or 34 s (rung 3), D 38 to 58 s (the
  processor reads a clip in about 30 s). Without the ladder every clip of B, C and D (30 of 50) would have been a failure.
* **Fixed here: a refusal of the smaller model was not read as "no room".** `ladder.check` knew only the stage models by name
  (`NEED_MB`). The refusal of `omniasr-1b` ("exited prematurely") came back as a plain HTTP 500, so the ladder stopped at rung 2 and never
  reached the processor. Now a model that is named nowhere is judged against `LADDER_DEFAULT_NEED_MB` (1500, the smallest guard
  budget), and the router environment can give each smaller model its own number: `LADDER_NEED_MB="omniasr-1b=2200,gemma4-e2b=2500"`.
  Test: `services/router/tests/test_ladder.py`.
* **Fixed 2026-11-28 (was: one empty answer with HTTP 200).** Once in 10 B clips (clip 7, a squeeze of 9 s) the job answered HTTP 200 with an
  empty text and no ladder step: the three omniasr reads of the first pass got HTTP 500 from the card, then Cohere read the chunks and the
  final text was still empty. **Cause, reproduced on the box:** the guard refuses a model that loads while the card is held, and llama-swap
  answers 500 "exited prematurely". `ladder.check` called that a full card only while the free VRAM was under the model's budget, and by
  the time the router read the reply the squeeze was over (free again), so it was "some other fault". That exception reached a bare
  `except Exception` in the chunk route of `router.py` that set the text to `""` ("the probe heard nothing"). An empty probe sends the chunk
  to the English model (Cohere), which wrote nothing for Tamil, and the router answered **200 `{"text": ""}`** (`X-Routed-Model: dropped`).
  A read that FAILED was taken for a read that heard nothing. Reproduction (a test script of the session, the card free, the
  guard of omniasr always refusing): the old code answered 200 with an empty text for 3 of 3 clips and for the job; the new code answers
  **503 no room** for the chunks and the job climbs to omniasr-1b (rung 2) and returns the Tamil text.
  The fix, three parts: (1) a model that "exited prematurely" is no room whatever the free memory says now (`ladder.is_no_room`), so the
  ladder retries after its wait and goes on down; (2) a chunk read that fails for another reason is tried once more after 2 s
  (`PROBE_RETRY_WAIT_S`), then answers **502 `asr_failed`**, never an empty text; (3) a chunk that was read and heard nothing is still an
  honest 200 with an empty text. Tests: `services/router/tests/test_empty_never_200.py`.
* **A consequence of the guard fix for profiles.** The guard now enforces its budget (before it started the model anyway). The budget is a
  start condition, not the measured size, so a profile must give each model its real number: Gemma 4 E2B has to be started behind
  `gpu-guard.sh 2000` (1,580 MiB measured), not the 3,500 of E4B, or the voice set of a 6 GB card is refused although it fits.
  **Done 2026-11-28:** see "Budgets from the measurements" below.

## The voice path follows the ladder (2026-11-28)

Found in W7: a 6 GB holder on the card and the 8 GB voice set gave HTTP 500 at the first voice turn (Gemma 4 E4B refused by the guard after
Cohere and bge-m3 were on the card). Now (`scripts/gpu_lease.py`, `services/router/leases.py`):

| Step | What happens |
| --- | --- |
| Before the grant | `gpu_lease.fit`: the card's total minus what **other programs** hold (`nvidia-smi` per process, minus the pids below llama-swap, which the swap to the voice group frees) minus 300 MiB must cover the measured peaks of the set (`profiles/budgets.toml`, Cohere + E4B + bge-m3 + Kokoro = 7,592 MiB). If not: **HTTP 503** `{"error": "no room", "code": "no_room", "state": "waiting_for_gpu", "granted": false, "say", "fallback": [provider, cpu, phone], "fit": {need_mb, available_mb, foreign_mb, smaller}}`. Nothing is written. `fit.smaller` names the same set with Gemma 4 E2B when that would fit; ask again with `models: [...]` of it. A busy card for another reason (a render, another conversation, a recording being read) is still 409 |
| At the load (rung 1) | the grant answers 200 and the models load in parallel. A model that finds no room (the guard refuses, or out of memory) is tried once more after `VOICE_RETRY_WAIT_S` (5 s) |
| At the load (the end) | still no room: the lease is **given up** (the marker is removed, so memos and renders are not held back), the warm state is `no_room`, the breaker counts a `voice` out of memory error, and the next `GET /v1/lease/<id>` or beat answers the same 503 with the fallback, for 5 minutes. Models that did load stay until llama-swap's ttl or a swap; nothing is unloaded or killed |
| The caller (Texzel) | 503 at the grant or on a poll: say "Your server is busy. This answer is slower.", speak with Piper on the processor (the TTS service already does this by itself when no lease is held, with `X-Fallback-Reason`), ask again with the smaller set if `fit.smaller` is there, else the short "busy" reply or "I will send the answer to your phone." |

Checked on the box with a real holder (a program of ours that keeps the card; never a render):

| Holder, free for the voice set | Result |
| --- | --- |
| 5.8 GB free (a 6 GB holder) | lease **503 no room** at the grant ("needs 7592 MiB, 5884 MiB are free for it"), 1.4 s; TTS `auto` gave Piper on the CPU (`X-Fallback-Reason: no voice lease is held`); a memo (ASR only) still ran, 10 s |
| 5.8 GB free, the load check switched off (`VOICE_FIT=off`) | grant 200, then the guard refused Gemma at the load; the retry after 5 s; **503 no room on the poll after 18 s**; no lease left; breaker `voice: 1`; the beat answered 503 too |
| 6.4 GB free | full set **503** with `smaller` (5,992 MiB); the same lease with `gemma4-e2b-voice` granted, loaded in 9 s (Cohere 2,530 + bge-m3 844 + E2B 1,580 MiB), TTS `auto` used Piper (Kokoro needs 888 + 800 MiB free, there were 1,430) |
| Unit tests | `services/router/tests/test_voice_no_room.py`: the fit, the 503 at the grant, the smaller set, an injected out of memory at the load (retry, then given up, 503 on poll and beat, breaker), a load that works the second time, a fault that is not memory |

## Budgets from the measurements (2026-11-28)

`profiles/budgets.toml` holds, per model, the measured resident size and peak and the start condition (`need_mb`, the peak plus about
5 percent). `tests/test_budgets.py` keeps it equal to the template's `gpu-guard.sh` numbers, the ladder's `NEED_MB` and the voice lease's
peaks. Changed: **Gemma 4 E4B 3,500 to 3,350** (3,128 resident, 3,200 peak), **speakers 1,500 to 1,000** (765), **Parakeet GPU 2,000 to
1,500** (1.2 GB for a 30 s piece, `PARAKEET_GPU_MB` too), **Kokoro 1,200 to 1,000** (816 resident, 888 peak). Added for the profiles:
**Gemma 4 E2B 2,000** (1,580 measured, was 3,500 in the test profiles), **Cohere Q6_K 2,500**, **omniASR 1B Q8 2,300** (the router's rung 2
guess was 2,200). Kept: Cohere Q8 2,800, omniASR 3B Q4 2,800, bge-m3 900 (844 measured with `-c 8192 -b 8192 -ub 8192`). The complete
English voice set of Balanced measured **7,345 MiB** at its peak (Cohere 2,530, bge-m3 844, E4B 3,128, Kokoro 818) of the sum of peaks 7,592.

2026-12-09: English (and Arabic) moved to **Cohere Transcribe 2 Q4_K with Q5_K layers**: 1,860 peak, **start condition 1,950** (was
Cohere Q8 2,800). The English voice set's sum of peaks is now 6,798 MiB (the E2B set 5,198). Cohere Q8 stays in the budgets as the rollback.

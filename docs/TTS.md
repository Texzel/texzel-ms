# TTS service (WP-V5)

`services/tts/` is the text to speech service (texzel `docs/plan-voice-ask.md`, section 5). Standard library only, Python 3.11 or newer.
llama-swap runs it as two models: `tts` (the front, in the persistent `cpu` group, no VRAM) and `tts-gpu` (the GPU role, behind
`gpu-guard.sh 1200`, in the exclusive `voice` group). Reach the front at `$SPEECH_SERVER/upstream/tts/...`.

## API (OpenAI shape)

| Route | What |
| --- | --- |
| `POST /v1/audio/speech` | JSON `model` (`auto` or a catalog id), `voice`, `input` (up to 4000 characters), `response_format` (`opus` default, `wav`, `pcm`), `stream`, `device` (`auto`, `cpu`, `gpu`), `spoken_notice` (`false` default; `true` or `"first"` lets Piper speak its AI notice, see below) |
| `GET /v1/models` | the catalog with licences, devices, measured speed, size, installed and download state |
| `GET /v1/voices?model=` | the voices of a model |
| `POST /v1/models/<id>/download` | fetch the files of a model. Checks each sha256. 202, then watch `download` in `/v1/models` |
| `GET /health` | `devices`: the devices each model can run on here, for the "Run on" dropdown (a GPU only model shows `["gpu"]`, and only when a card is seen). Also the card and the defaults |

Reply headers: `X-Model-Used`, `X-Device` (`cpu` or `gpu`, the device that ran), `X-Sample-Rate`, `X-Fallback-Reason` when the
voice is not the one asked for, and the AI marking `X-AI-Generated: 1`, `X-AI-Voice-Model` and `X-AI-Voice` (see "AI marking"). `stream: true`
answers chunked, one sentence at a time (Ogg Opus through one ffmpeg process, or raw PCM); the first sentence is made before the headers go
out, so they are right, and it is sent before the next sentence is made (a bug until 2026-11-28 made every sentence first: the first audio of
a three sentence reply came after all three).

## The warm engine (2026-11-28)

The service used to start `crispasr` for every sentence and load the model each time. Now each loaded model has **one long lived
`crispasr --server` child** (`Worker` in `tts.py`), and a sentence is one HTTP call to its native `/v1/audio/speech` (CrispASR 0.8.54 has it
for every TTS backend; the voice pack of Kokoro and the codec of Qwen3-TTS and OmniVoice are passed at start, a speaker name goes with each
request).

* One engine per device: asking for another model on the same device stops the first one, so the card stays as small as the lease promised.
* **It leaves the card with the lease.** The GPU engine is a child of `tts-gpu`, which is a member of the exclusive `voice` group. When the
  lease ends, llama-swap unloads `tts-gpu` (its ttl is 120 s) or swaps the group out, and sends SIGTERM; the service stops its engine and
  exits. A SIGKILL of the service is covered too: the engine is started from a long lived thread with `PR_SET_PDEATHSIG`, so the kernel
  ends it. Both were tested on the box (the engine was gone 122 s after the lease ended, and at once after `kill -9`; the card went back to 1 MiB).
  The CPU engine (Piper, held by the always on `tts` front) stops after `TTS_WORKER_IDLE_S` (600) seconds without a request.
* If the server mode cannot start, the one shot command of before is used (`TTS_WARM=0` forces it).
* Measured on the box 2026-11-28, Kokoro on the card, one sentence of 3.3 s of speech, a Blender render of someone else using the CPU:

| | Before (a process per sentence) | After (warm engine) |
| --- | --- | --- |
| One sentence, time to first audio, service alone | 2.71 s (2.59 to 2.88) | **0.94 s** (0.89 to 1.10); the engine itself needs 0.70 s (RTF 0.21) |
| Same through llama-swap, the front and the GPU role, with a lease | about 2.9 s | **1.01 s** |
| Three sentence reply, streamed, time to first audio | 8.09 s (the stream was not one) | **0.87 s** (0.97 s through llama-swap), all three done in 2.7 s |
| Card while warm | 0 between sentences | 827 MiB held until the lease ends |

## Spoken AI notice (Piper)

Owner decision 2026-11-28: a setting, **off by default**; the owner accepts the marking responsibility for Texzel's own installs.

* Default: Piper runs with `--accept-marking-responsibility` and no notice (the server asks for `spoken_disclaimer: false`; the one shot
  command gets `--no-spoken-disclaimer --accept-marking-responsibility`). A Piper reply is as long as its text.
* Request option `spoken_notice`: `false` or absent or `"off"` is the default. `true` or `"first"` lets Piper speak its notice **in that one
  request, once, before the first sentence only**. Texzel sends `"first"` on the first reply of a voice session and nothing on the other
  replies, so the notice plays once per voice session. The service never decides what "first" is: only the call that carries the option has
  the notice. A `true` reply made of several sentences makes the first sentence alone (it carries the notice) and the rest in one more call, so
  Piper is called twice at most per reply, never once per sentence. `"first"` on a streamed reply: first sentence only.
* The notice is only Piper's. The marking below is on every reply of every engine, whatever the setting.

## AI marking (every engine)

Every audio reply says it is AI made, in two places:

* **Headers:** `X-AI-Generated: 1`, `X-AI-Voice-Model: <catalog id>` and `X-AI-Voice: <voice>`.
* **Inside the file:** a WAV gets a `LIST`/`INFO` chunk (`ISFT` "Texzel TTS (AI-generated audio)", `ICMT` "AI-generated speech. Voice model:
  <id>, voice <voice>.", `IGNR` "AI-generated"). Ogg Opus gets the comments `AI_GENERATED=true`, `GENERATOR`, `VOICE_MODEL` and `COMMENT`.
  Raw PCM has no container, so it has the headers only.
* CrispASR also embeds its own inaudible watermark and writes its own tags. The service keeps the watermark on for every engine (it is not
  switched off) and adds its tags to the file it sends.

## Which model speaks (owner decision 2026-11-28)

* `model: auto`: **Kokoro 82M on the GPU** when the card has 8 GB or more, a voice lease is held (`scripts/gpu_lease.py`, WP-V6), no
  busy hook of the overlay or a whole card lease holds the card, and the free VRAM covers 888 MiB plus a 800 MiB margin.
* Otherwise **Piper lessac on the CPU**: no GPU, a card under 8 GB, the lease refused, a render holds the card, no room, or the GPU
  service failed. The fallback is automatic, per turn, and logged (`tts fallback to piper-lessac on the cpu: <reason>`).
* Kokoro runs on the GPU only (RTF 3.5 on this CPU). `device: cpu` for it is a 400. `device: gpu` for a model that cannot run now is
  a 400 that says why, instead of a different voice.
* Pocket TTS is excluded (not intelligible). IndicF5 is gated and is not in the catalog. Kitten TTS 2 (1.7B) is not in the catalog;
  Kitten 0.8 nano may stay as a CPU option. MMS-TTS Tamil is listed as "Personal use only" (CC-BY-NC) and is never a default.

## The catalog

`services/tts/tts-catalog.toml`: engine, source url, file sha256 and size, code and weights licence, `commercial` (`yes`, `no`,
`check`), languages, voices, devices, and the 2026-11-28 measurements (`cpu_rtf`, `gpu_rtf`, `vram_mb`). A model is downloadable
only when every file has a url and a sha256. Since 2026-11-28 every installable entry has both (the hashes were taken from the files on
the box, and every url answers). A file may carry `flag = "--codec-model"` or `"--voice"`: the adapter passes it to CrispASR with that
flag. `accept_license` adds `--accept-license TAG`. Nothing downloads until someone picks the model, and the download route keeps a file
that is already in the folder with the right sha256.

| Id | Engine and files | Where | Notes |
| --- | --- | --- | --- |
| `piper-lessac` | CrispASR `piper`, 31 MB | processor | the fallback voice |
| `kokoro-82m` | CrispASR `kokoro`, 141 MB plus the voice file | card only | the default on 8 GB and up, inside the lease |
| `qwen3-tts-06b` | CrispASR `qwen3-tts-customvoice`, 968 MB plus the 358 MB codec | card only (2.7 GB peak) | nine preset speakers, no cloning. Languages: zh en ja ko de fr ru pt es it, **no ta, no si**. Apache-2.0. Alone on the card: it does not fit beside the voice group |
| `omnivoice` | CrispASR `omnivoice`, 818 MB plus the 320 MB codec | card only (1.55 GB) | 646 languages, Tamil and Sinhala among them. **CC-BY-NC, so "Personal use only"**, never a default. It replaces Kokoro in the voice group and does not fit beside it. Needs `--accept-license omnivoice-terms` (set by the catalog) |
| `supertonic-3`, `melotts-en` | CrispASR | card only | hashes filled in 2026-11-28; MeloTTS also needs `bert-base-uncased.gguf` (a second file in its entry) |
| `kitten-nano-08` | ONNX through onnxruntime (`services/tts/kitten.py`), 24 MB plus the voices file | processor | a small English voice, 8 voices (Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki, Leo). Needs `numpy`, `onnxruntime`, `phonemizer` and `espeakng-loader` in `services/tts/.venv` (the loader carries espeak-ng, no system package). RTF about 0.16 on this processor, see below |
| `mms-tts-tam` | transformers | processor | Personal use only |

The Qwen3-TTS Base build (voice cloning) was measured first. CrispASR asks for `--i-have-rights` with every Base voice, even a synthetic
pack, which is an attestation the operator must make, so the catalog uses the CustomVoice build instead.

## Verified on the box (2026-11-28)

Run with the real CrispASR 0.8.54 CUDA build on the RTX 3060, through the service and by hand.

* **Piper on the CPU**: `CUDA_VISIBLE_DEVICES= crispasr --backend piper -m piper-en_US-lessac-medium-f16.gguf --tts TEXT --tts-output out.wav`
  works (5.5 s for a short sentence, cold). CrispASR's Piper starts its output with a spoken AI notice (3 s) for every sentence unless
  `--no-spoken-disclaimer --accept-marking-responsibility` (server: `spoken_disclaimer: false`). **Decided 2026-11-28: off by default**, a
  request option turns it on, see "Spoken AI notice". Measured 2026-11-28 with the warm engine, notice off: a 2.7 s sentence in 2.4 s
  through the service (2.2 to 2.7; the same sentence took 5.4 s before, with the notice and a process per sentence). The CPU timings are
  upper bounds: a Blender render of someone else used about 560 percent of the 4 cores during every run (WP-V0 measured RTF 0.36 on a quiet
  box; CrispASR's own server gave RTF 0.7 to 1.3 here, with `-t 4` the best).
* **Kitten TTS 0.8 nano on the processor** (new adapter, onnxruntime plus espeak-ng from `espeakng-loader`): the files install through the
  download route (sha256 checked), 8 voices, warm median **1.05 s per sentence of 6.6 s of speech, RTF 0.16** (0.89 to 1.25 s; cold first
  request 2.2 s), the same Blender load. A streamed three sentence reply gave its first audio at 1.04 s and was whole at 3.2 s (Piper: first
  audio 2.5 s, whole 7.1 s; with `spoken_notice: "first"` the same reply was about 150 KB longer, one notice, not three). English only, no Tamil or Sinhala. Unit tests use a stand in session; on the box the audio was made with the real
  model (the sound was not listened to).
* **Kokoro on the GPU**: `crispasr --backend kokoro -m kokoro-82m-q8_0.gguf --voice kokoro-voice-af_heart.gguf --tts TEXT --tts-output out.wav`
  works on the card (CUDA graphs in the log, 640 to 716 MiB in the sampler). Through the service with a voice lease: `X-Device: gpu`, 2.2 s for
  a short sentence. That was slow because the service started `crispasr` again for every sentence and loaded the model each time. **Fixed
  2026-11-28 with the warm engine:** 0.94 s, see "The warm engine".
* **The choice rule**: no lease, `auto` gives Piper on the CPU with `X-Fallback-Reason: no voice lease is held`; `device: cpu` for Kokoro is a
  400 ("cannot run on the cpu"); `device: gpu` without a lease is a 400 ("no voice lease is held"); with a lease `auto` gives Kokoro on the GPU.
* **Qwen3-TTS CustomVoice**: `--backend qwen3-tts-customvoice -m ... --codec-model ... --voice aiden` works through the service (4.9 s for
  an English sentence including the model load, 2.7 GB peak). Asking for Tamil text returns audio too, but the model does not speak Tamil.
* **OmniVoice**: `--backend omnivoice -m ... --codec-model ... --accept-license omnivoice-terms` works through the service for English, Tamil and
  Sinhala text (4.2 to 4.9 s each including the model load). Without `--codec-model` it fails ("decode requires audio tokenizer"), so the
  codec is passed by flag. The service does not pass a language yet: the text decides. Not listened to.

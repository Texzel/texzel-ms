# Credits

texzel-ms ships no model weights and no engine binaries. It downloads or builds them from their own sources, pinned by size and SHA256
in `manifest.toml` and `services/tts/tts-catalog.toml`. Each keeps its own licence. Read the
licence at the source before you use a model, especially for commercial use.

## Models

| Model | Used for | Source | Licence |
| --- | --- | --- | --- |
| omniASR CTC 3B v2 (Meta), Q4_K GGUF | Speech recognition: Tamil, Sinhala, mixed speech, most languages | `iljab/omniASR-CTC-3B-v2`, converted to GGUF | Apache 2.0 |
| Cohere Transcribe 2.0, GGUF | Speech recognition: English and Arabic | `cstr/cohere-transcribe-2.0-GGUF`, converted from `CohereLabs/cohere-transcribe-2.0` | Apache 2.0 |
| Cohere Transcribe (03-2026), GGUF | The earlier English model, kept for rollback | `cstr/cohere-transcribe-03-2026-GGUF`, converted from `CohereLabs/cohere-transcribe-03-2026` | Apache 2.0 |
| Gemma 4 E4B instruct, QAT GGUF (Google) | Translation, summaries, the voice conversation | `unsloth/gemma-4-E4B-it-qat-GGUF` | Apache 2.0 |
| bge-m3 (BAAI), Q8 GGUF | Embeddings | `ggml-org/bge-m3-Q8_0-GGUF` | MIT |
| bge-reranker-v2-m3 (BAAI), GGUF | Reranking | `gpustack/bge-reranker-v2-m3-GGUF` | Apache 2.0 |
| pyannote speaker-diarization-community-1 | Speaker turns | `pyannote/speaker-diarization-community-1` on Hugging Face (gated, needs a token) | CC BY 4.0, credit required (below) |
| Reverb diarization v2 (Rev), optional | Speaker turns with `--speaker-model reverb` | `Revai/reverb-diarization-v2` on Hugging Face (gated, needs a token) | Rev's own licence: read it before you use the model |
| Silero VAD | Voice activity in the speech map | `silero-vad` on PyPI | MIT |
| YAMNet (Google), ONNX | Sound labels in the speech map | Google's model, converted with tf2onnx | Apache 2.0 (`licenses/yamnet/`); class names CC BY-SA 4.0 (AudioSet ontology) |
| fastText language identification `lid.176.ftz` (Meta) | Language checks in the router | `dl.fbaipublicfiles.com` | CC BY-SA 3.0 |
| MMS_FA aligner (Meta), optional | Optional word alignment | torchaudio | **CC BY-NC 4.0, non-commercial use only**; never fetched unless named |
| Parakeet TDT 0.6B v2 (NVIDIA), int8 ONNX, optional | Optional English on the processor | sherpa-onnx release `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` | CC BY 4.0, credit required (below) |
| Text to speech models (Piper Lessac, Kokoro 82M, Kitten nano and others) | Text to speech | `services/tts/tts-catalog.toml` | Per model in the catalog; some are non-commercial and never a default |

### pyannote community-1 (the credit to show)

speaker-diarization-community-1 by pyannoteAI, licensed under CC BY 4.0 (https://huggingface.co/pyannote/speaker-diarization-community-1).

* Licence: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/. Commercial use is allowed with the credit.
* Its voice embedding model, WeSpeaker ResNet34-LM, was trained on VoxCeleb. The VoxCeleb website offers that data for research purposes, under CC BY 4.0.
* Changes: none to the weights.

### Parakeet TDT 0.6B v2 (the credit to show)

Parakeet TDT 0.6B v2 by NVIDIA, licensed under CC BY 4.0 (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2). Converted to int8 ONNX by the sherpa-onnx project.

* Licence: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/. Commercial use is allowed. The
  credit above must stay with the model, and an app that offers the model shows it on the model's page. `stack fetch` prints it.
* Changes: none to the weights.

## Engines and tools

| Tool | Used for | Licence |
| --- | --- | --- |
| [llama-swap](https://github.com/mostlygeek/llama-swap) | The model proxy and scheduler | MIT |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml | Gemma, bge-m3, bge-reranker; built from source with `patches/llama.cpp` | MIT |
| [CrispASR](https://github.com/CrispStrobe/CrispASR) | omniASR, Cohere and the TTS models; `patches/crispasr` adds compact CTC logits | See its repository |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and onnxruntime | Parakeet | Apache 2.0, MIT |
| [PyTorch](https://pytorch.org) and [pyannote.audio](https://github.com/pyannote/pyannote-audio) | Speaker turns | BSD 3-Clause, MIT |
| [texzel-sr](https://github.com/Texzel/texzel-sr) | The speech router | Apache 2.0 |
| [texzel-trl](https://github.com/Texzel/texzel-trl) | Tamil transliteration correction (an original table, no third party data) | Apache 2.0 |
| [Caddy](https://caddyserver.com) | The optional mTLS front (a container image, not shipped) | Apache 2.0 |
| JetBrains Mono | The dashboard's font, in `services/dashboard/static/fonts/` | SIL Open Font License 1.1 (`jetbrains-mono-OFL.txt`) |

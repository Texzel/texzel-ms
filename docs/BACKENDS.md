# GPU backends

The stack runs its models through three kinds of engine: llama.cpp (Gemma 4 E4B, bge-m3, bge-reranker), CrispASR (omniASR, Cohere
Transcribe 2, the TTS models) and PyTorch or onnxruntime in the Python services (pyannote speakers, the speech map, Parakeet). Each
engine can use more than one GPU API. The `backend` setting picks one for the whole machine.

## Status

| Backend | GPU API | Status |
| --- | --- | --- |
| `cuda` | NVIDIA CUDA | **Tested** on an NVIDIA RTX 3060 12 GB (Linux). Every measured number in this repo is from that card |
| `rocm` | AMD ROCm (HIP) | Untested, community help welcome |
| `vulkan` | Vulkan (any vendor) | Untested, community help welcome |
| `sycl` | Intel oneAPI SYCL (Arc, Data Center GPUs) | Untested, community help welcome |
| `cpu` | none, the processor only | Untested as a whole stack, community help welcome. Parakeet on the processor was measured (README, Performance) |

"Untested" means the code paths exist and the unit tests cover the choice and the memory readers with sample outputs, but no one has
run the stack on that hardware. Expect build flags to need work. Please report what you find.

## Choosing it

`settings.toml` (not in git, copy `settings.example.toml`):

```
backend = "auto"     # or cuda, rocm, vulkan, sycl, cpu
```

`auto` looks for vendor tools on PATH, in this order, and runs none of them: `nvidia-smi` (cuda), `rocm-smi` or `amd-smi` (rocm),
`xpu-smi` or `sycl-ls` (sycl), `vulkaninfo` (vulkan), else cpu. `bin/stack backend` shows the result and the card it reads. After a
change, run `bin/stack fetch` (new engine builds) and `bin/stack install` (new venvs), then restart.

## What the setting changes

| Part | cuda | rocm | vulkan | sycl | cpu |
| --- | --- | --- | --- | --- | --- |
| llama.cpp (`scripts/build-llama`) | `GGML_CUDA`, `CUDA_ARCH` (default `86-real`) | `GGML_HIP`, `AMDGPU_TARGETS` | `GGML_VULKAN` | `GGML_SYCL` (oneAPI `icx`) | no GPU backend |
| CrispASR | the upstream CUDA 13 release | source build, `GGML_HIP` | source build, `GGML_VULKAN` | source build, `GGML_SYCL` | source build |
| crispasr-topk (omniASR) | source build with `patches/crispasr` | the same, untested | the same, untested | the same, untested | the same |
| PyTorch wheels (speakers, speech map) | PyPI default (CUDA) | `download.pytorch.org/whl/rocm6.4` | CPU wheels | `download.pytorch.org/whl/xpu` | CPU wheels |
| PyTorch device | `cuda` | `cuda` (ROCm builds use that name) | `cpu` | `xpu` | `cpu` |
| GPU memory query (`scripts/gpu.py`) | `nvidia-smi` | `rocm-smi --json`, then amdgpu sysfs | vendor tool if present, else `vulkaninfo` heap budget | `xpu-smi` | none |
| Per process memory | yes | no | no (yes on NVIDIA) | no | no |

Each engine build goes to its own folder (`build-<backend>`), so builds for two backends can sit side by side. The manifest holds the
per backend settings: `[engines.NAME.backends.<backend>]` replaces an engine's keys, `{backend}` in an engine string becomes the
backend's name, `backends = [...]` on an engine or a service limits it to those backends, and `[backends.<backend>] torch_index` sets the
PyTorch index.

Nothing outside `scripts/gpu.py` runs a vendor tool. `gpu-guard.sh` (the per model memory check before a start), the lease registry,
the ASR preload, the TTS service, `bin/stack doctor` and the dashboard all ask it.

## What cannot run on a backend, and the fallback

| Model or service | Off CUDA | Fallback |
| --- | --- | --- |
| `parakeet-gpu` (Parakeet with the sherpa-onnx CUDA wheel) | Not rendered: onnxruntime's CUDA provider is NVIDIA only and there is no Vulkan provider | `parakeet` on the processor (the router already falls back to it) |
| pyannote speakers | Should run on the ROCm and XPU wheels (untested); on vulkan and cpu it runs on the processor | The processor (slower; not measured) |
| The speech map (Silero VAD, YAMNet) | Already on the processor | None needed |
| omniASR, Cohere, TTS (CrispASR) | Source builds for the backend, untested | The `cpu` backend (slower; not measured) |
| Gemma, bge-m3, bge-reranker (llama.cpp) | llama.cpp supports every backend here, untested in this stack | The `cpu` backend (slower; not measured), or a smaller GGUF of the same model |

Without a card, or with a backend whose memory query fails, `gpu-guard.sh` cannot see free memory and lets every model start. Running
out of memory is then handled by the out of memory ladder (docs/OOM-LADDER.md): the guard or the engine fails, the router answers 503
"no room", and the client retries, takes a smaller model, the processor, or waits. That fallback stays for every backend.

On a backend that cannot list processes, the voice lease's fit check counts all memory in use as held by other programs. That is the
safe side: it may refuse a set that would have fit, never the reverse.

## Helping

Run `python3 -m pytest tests/test_gpu.py` and `bin/stack backend` on your machine. If a memory reader returns nothing, send the
output of the vendor tool (the commands are in `scripts/gpu.py`) so a test can be recorded from it. Report build flags that work.

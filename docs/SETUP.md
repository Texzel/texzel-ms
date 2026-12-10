# Setting up the stack on a new machine

Follow these steps in order. Steps marked **sudo** need an administrator; everything else runs as your user. The tested machine is
Linux (CachyOS, an Arch derivative) with an NVIDIA RTX 3060 12 GB. Other GPU backends are untested (docs/BACKENDS.md).

## 1. System packages (sudo)

1. Install the GPU driver and its tool, and check that it sees the card:
   * NVIDIA (`backend = "cuda"`): the driver, then `nvidia-smi`. The pinned CrispASR release is built for CUDA 13, so `nvidia-smi`
     must report "CUDA Version: 13.0" or higher.
   * AMD (`rocm`): ROCm, then `rocm-smi`. Intel (`sycl`): the oneAPI runtime, then `xpu-smi` or `sycl-ls`. Any vendor (`vulkan`):
     the Vulkan driver, then `vulkaninfo`. No card (`cpu`): nothing.
2. Install the tools: `git curl python uv zstd ffmpeg cmake` (for example `sudo pacman -S ...` or `sudo apt install ...`). The router
   and the speakers service call ffmpeg. cmake and a C++ compiler build llama.cpp and, off CUDA, CrispASR. A CUDA build also needs the
   CUDA toolkit (`nvcc` 12 or 13).
3. Let your user services run without a login session: `sudo loginctl enable-linger $USER`.

## 2. Get the stack

```
git clone https://github.com/Texzel/texzel-ms.git ~/stack
cd ~/stack
```

`~/stack` is the default root (`[stack] root` in `manifest.toml`). Engines, models, generated files and logs go under it and are not in
git.

Optional: your own overlay, for the settings and services that are yours alone (an address, a model source, an extra workload). Make
a folder with an `overlay.toml`, then name it in `stack.local.toml` at the root of the checkout:

```
overlay = "~/stack-overlay"
```

See docs/OVERLAY.md. A small `stack.local.toml` without an overlay also works for one or two values (`[stack] host = "10.0.0.5"`).

## 3. Choose the GPU backend

```
cp settings.example.toml settings.toml
bin/stack backend
```

`backend = "auto"` (the default) picks the backend from the tools on PATH. Set it in `settings.toml` when auto picks the wrong one.
The backend decides which engine builds `fetch` makes and which PyTorch wheels `install` takes (docs/BACKENDS.md).

## 4. Engines and models

```
bin/stack fetch
```

This downloads llama-swap, builds llama.cpp for your backend, gets CrispASR (the CUDA release, or a source build for another backend)
and about 10 GB of models, and checks every file against the size and SHA256 in the manifest. Downloads resume if interrupted. To fetch
only some: `bin/stack fetch bge-m3 gemma4-e4b`.

* **omniASR** (`omniasr-ctc-3b-v2-q4_k.gguf`, 2.1 GB) comes from the maintainer's conversion at
  [crxssrazr93/omniASR-CTC-3B-v2-GGUF](https://huggingface.co/crxssrazr93/omniASR-CTC-3B-v2-GGUF); no upstream 3B GGUF exists. To use
  your own conversion or a mirror, set `hf` or `url`, `size` and `sha256` for `[models.omniasr-3b]` in your overlay or `stack.local.toml`.
* **Optional models** are skipped unless you name them. `mms-fa` (the MMS word aligner, about 1.3 GB) is CC BY-NC 4.0, for
  non-commercial use only: `bin/stack fetch mms-fa` prints the licence first. `parakeet-tdt-v2-int8` (Parakeet TDT 0.6B v2 for
  English on the processor, 482 MB, CC BY 4.0 with a credit, see CREDITS.md) is used only with `PROFILE=cpu-english`.
* **crispasr-topk** is CrispASR v0.8.54 built from source with `patches/crispasr` (compact CTC logits: `logits_format=topk` returns
  the best 64 pieces of every frame, about 0.4 MB instead of 46 to 60 MB). The omniASR entry of the template uses it, so fetch it by
  name: `bin/stack fetch crispasr-topk`. `scripts/build-crispasr` builds it for the backend in `STACK_BACKEND` (CUDA: architecture
  `86-real` by default, `CUDA_ARCH` changes it; `CUDAHOSTCXX` names an older g++ when nvcc refuses the system one). The patch applier
  is idempotent: a patch already in the source is skipped, one that no longer fits stops the build with `FAIL`, and one whose option
  upstream added itself is reported as `UNNEEDED`.

Speaker turns need the gated pyannote models: copy `services/speakers/speakers.env.example` to `services/speakers/speakers.env`
(mode 600) and put your Hugging Face token in it.

## 5. Install and start

```
bin/stack install
bin/stack up
bin/stack status
```

`install` renders `templates/` and the manifest (with the overlay) into `generated/`, links the systemd user units, makes one `.venv`
per Python service, and creates the overlay's `[root] links`. Never edit `generated/`; `stack doctor` reports drift.

## 6. Firewall (sudo)

Other machines and Docker containers must reach the LAN ports (8090 for llama-swap, 8096 for the dashboard):

```
sudo ufw allow from 10.0.0.0/8 to any port 8090 proto tcp
sudo ufw allow from 172.16.0.0/12 to any port 8090 proto tcp
```

Use your own LAN range. `stack doctor` prints the exact lines for any port it cannot reach. For an encrypted link, see docs/MTLS.md.

## 7. Check

```
bin/stack doctor
```

The first run hashes every model file (a few minutes); later runs only hash files that changed. It ends with "All checks passed." or a
list of fixes.

## 8. Connect Texzel

```
bin/stack export texzel
```

Paste the output into Texzel's `config.yaml` under `endpoints:` and restart Texzel. The endpoint names start with `[texzel] prefix`
(default `box`).

## Parakeet on the GPU, and the device contract

Parakeet can also run on an NVIDIA card, with the sherpa-onnx CUDA wheel `2.0.3+cuda12.cudnn9.onnxruntime1.28.2` and the CUDA 12 runtime
libraries in `services/parakeet/.venv-gpu` (CUDA backend only; on every other backend Parakeet runs on the processor). The llama-swap
entry `parakeet-gpu` (behind `gpu-guard.sh 2000`, in the `asr` stage group) is rendered with the rest. Only `PROFILE=cpu-english`
reaches Parakeet.

The contract for a client (the Texzel server):

1. `GET /health` on the router returns `devices`, the devices each model supports (for example `{"parakeet": ["cpu", "gpu"],
   "omniasr": ["gpu"], "cohere": ["gpu"]}`), and `device`, with `default` (`PARAKEET_DEVICE`), `choices` (`["auto", "cpu", "gpu"]`),
   `models` (device to llama-swap model) and `gpu_need_mb`. Build a dropdown from them.
2. Send `device=auto|cpu|gpu` as a form field on `POST /v1/audio/transcriptions`, `POST /inference` or `POST /v1/transcribe`. A request
   value wins over `PARAKEET_DEVICE`. Any other value gets a `400`.
3. `auto` uses the GPU when free VRAM is at least `PARAKEET_GPU_MB` (default 2000) and no busy hook or lease holds the card, else the
   processor. If the GPU model fails, the router retries on the processor and logs it. `X-Routed-Model` says where a chunk ran.

Measured on an RTX 3060 12 GB, 2026-11-28 (driver 595.71.05, Python 3.12, int8 model of 482 MB): the CUDA 12 wheel works with the CUDA 13
driver. The load takes 3.6 s on the processor and 4 to 5 s on the GPU. A 30 s clip decodes at 5 to 6 times real time on the processor and
5 times on the GPU, so the card does not help a short chunk. A 5 minute clip: 3.2 times real time on the processor, 5.1 times on the
GPU. VRAM follows the length of one request: 10 s and 30 s clips peak at 0.4 and 1.2 GB, one 5 minute request at 8.4 GB, so keep
`parakeet-gpu` away from long single files (the router sends chunks).

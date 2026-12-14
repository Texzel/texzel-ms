# Changelog

This project follows semantic versioning. A `0.x` version may still break between minor versions. Ports, llama-swap model ids and the
`stack` commands are the contract with clients.

## Unreleased (0.1.0)

First public version. The code comes from a private model stack that ran one RTX 3060 machine. It behaves as it did there, with these
changes:

* New: overlays (docs/OVERLAY.md). A machine's own parts (addresses, model sources, services, workloads) live in a separate folder named
  in `stack.local.toml`: `overlay.toml` merges into the manifest, `llama-swap/llama-swap.yaml` merges into the template, and hooks add
  busy checks, router plugins, dashboard plugins, whole card lease kinds and root links.
* New: GPU backends (docs/BACKENDS.md). `backend` in `settings.toml` (`auto`, `cuda`, `rocm`, `vulkan`, `sycl`, `cpu`) picks the engine
  builds, the PyTorch wheels and the memory query. Only `scripts/gpu.py` runs a vendor tool. `bin/stack backend` shows the choice. Only
  CUDA is tested.
* New: signed updates (README, "Updating"). `stack update` moves only to a release in a signed TUF list, checked with python-tuf
  (`scripts/release_check.py`): signatures, version numbers, expiry, and the commit and tree hash. `--to` a commit that is not listed is
  refused, `--unverified` overrides it with a warning and a log mark, `--offline DIR` takes a git bundle and the list from a USB folder
  (`--accept-stale` for an expired list). `[updates]` in `manifest.toml` sets the mirrors, the channel and the root. The shipped root
  `scripts/update_root.json` is the Texzel update root, version 1. `tools/release_target.sh` writes the release file.
* Changed: without `--to`, `stack update` moves to the newest signed release, not to the head of origin.
* New: dashboard plugins (`dash_plugins.py`, `/plugins.js`, `/plugins.css`).
* New: `[reclaim] extra_suffixes`.
* Changed: the busy check before a restart or unload, and the whole card lease kinds, come from the overlay. Without one, nothing is
  busy and the only lease kind is `voice`.
* Changed: `stack export texzel` names endpoints `<prefix>-<role>` (`[texzel] prefix`, default `box`).
* Changed: `scripts/mtls-ca.py server` needs `--san` with the address callers use; `mtls-check.py dry-run --san` checks it.
* Removed from the public repo (they belong in an overlay): the owner's address and paths, the image renderer integration, the local
  coding models, ClearerVoice and the agent host services, the laptop client and the benchmark scripts.

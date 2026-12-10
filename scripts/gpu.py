#!/usr/bin/env python3
"""gpu: which GPU backend this machine uses, and how much card memory there is. Standard library only.

Every part of the stack that asks about the card (bin/stack, gpu-guard.sh, the lease registry, the ASR preload, the TTS service, the
dashboard) asks here. Nothing else runs a vendor tool.

The backend is the `backend` key of settings.toml: "cuda", "rocm", "vulkan", "sycl", "cpu", or "auto" (the default). "auto" looks for
the vendor tools on PATH, in this order: nvidia-smi (cuda), rocm-smi or amd-smi (rocm), xpu-smi or sycl-ls (sycl), vulkaninfo
(vulkan), else cpu. Finding a tool runs nothing.

The memory readers, one per tool. Each answers None when its tool is missing or fails, so a machine without a card starts every model
and the out of memory fallback (docs/OOM-LADDER.md) handles the rest:
  nvidia   nvidia-smi --query-gpu=... (one query per field, as before), per process with --query-compute-apps
  rocm     rocm-smi --showmeminfo vram --json; then the amdgpu sysfs files (mem_info_vram_total, mem_info_vram_used)
  xpu      xpu-smi stats -d 0 -j (Intel)
  vulkan   vulkaninfo: the device local heap's size and budget (VK_EXT_memory_budget). An estimate: the budget is what the driver
           offers this process
Only the nvidia reader can list processes. On the other backends the lease registry counts every MiB in use as held by other
programs, which is the safe side.

  gpu.py backend        the backend in use
  gpu.py free-mb        free MiB of the first card (empty output when unknown)
  gpu.py used-mb        used MiB
  gpu.py total-mb       total MiB
  gpu.py torch-device   the PyTorch device name for this backend: cuda (CUDA and ROCm), xpu (Intel), cpu
"""

from __future__ import annotations

import glob
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stack_settings  # noqa: E402

BACKENDS = ("cuda", "rocm", "vulkan", "sycl", "cpu")
TORCH_DEVICE = {"cuda": "cuda", "rocm": "cuda", "sycl": "xpu", "vulkan": "cpu", "cpu": "cpu"}   # ROCm builds of PyTorch use the cuda name
# The memory readers tried for a backend, in order. Vulkan runs on any vendor, so it tries the vendor tools first.
READERS = {"cuda": ("nvidia",), "rocm": ("rocm", "amdsysfs"), "sycl": ("xpu",), "vulkan": ("nvidia", "rocm", "amdsysfs", "vulkan"),
           "cpu": ()}


def run(cmd: list[str], timeout: float = 5) -> tuple[int, str]:
    """(exit code, stdout). 127 when the program is missing, 124 on a timeout."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except FileNotFoundError:
        return 127, ""
    except (OSError, subprocess.SubprocessError):
        return 124, ""


def detect(which=shutil.which) -> str:
    """The backend from the tools on PATH (nothing is run)."""
    if which("nvidia-smi"):
        return "cuda"
    if which("rocm-smi") or which("amd-smi"):
        return "rocm"
    if which("xpu-smi") or which("sycl-ls"):
        return "sycl"
    if which("vulkaninfo"):
        return "vulkan"
    return "cpu"


def backend(settings: dict | None = None, which=shutil.which) -> str:
    chosen = (settings or stack_settings.load()).get("backend", "auto")
    return detect(which) if chosen == "auto" else chosen


# ------------------------------------------------------------------ readers: each returns {"name", "total_mb", "used_mb", "free_mb"} or None
def _int(text: str) -> int | None:
    try:
        return int(float(text.strip()))
    except (ValueError, AttributeError):
        return None


def nvidia_field(field: str, run=run) -> int | None:
    """One integer of nvidia-smi for the first card (memory.free, memory.total, memory.used), None with no card."""
    rc, out = run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"])
    if rc != 0 or not out.strip():
        return None
    return _int(out.splitlines()[0])


def read_nvidia(run=run) -> dict | None:
    rc, out = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"])
    if rc != 0 or not out.strip():
        return None
    parts = [x.strip() for x in out.splitlines()[0].split(",")]
    if len(parts) < 4 or None in (_int(parts[1]), _int(parts[2]), _int(parts[3])):
        return None
    return {"name": parts[0], "total_mb": _int(parts[1]), "used_mb": _int(parts[2]), "free_mb": _int(parts[3])}


def read_rocm(run=run) -> dict | None:
    """rocm-smi --showmeminfo vram --json: {"card0": {"VRAM Total Memory (B)": "...", "VRAM Total Used Memory (B)": "..."}}."""
    rc, out = run(["rocm-smi", "--showmeminfo", "vram", "--json"])
    if rc != 0 or not out.strip():
        return None
    try:
        cards = json.loads(out)
    except ValueError:
        return None
    for name, d in sorted(cards.items()):
        if not isinstance(d, dict):
            continue
        total = next((v for k, v in d.items() if "total memory" in k.lower() and "vram" in k.lower()), None)
        used = next((v for k, v in d.items() if "used memory" in k.lower() and "vram" in k.lower()), None)
        if total is not None and used is not None:
            t, u = _int(str(total)), _int(str(used))
            if t is None or u is None:
                continue
            t, u = t // (1024 * 1024), u // (1024 * 1024)
            return {"name": name, "total_mb": t, "used_mb": u, "free_mb": t - u}
    return None


def read_amdsysfs(root: str = "/sys/class/drm") -> dict | None:
    """The amdgpu driver's files: card*/device/mem_info_vram_total and mem_info_vram_used, in bytes."""
    for dev in sorted(glob.glob(f"{root}/card*/device")):
        try:
            t = int(Path(dev, "mem_info_vram_total").read_text()) // (1024 * 1024)
            u = int(Path(dev, "mem_info_vram_used").read_text()) // (1024 * 1024)
        except (OSError, ValueError):
            continue
        return {"name": Path(dev).parent.name, "total_mb": t, "used_mb": u, "free_mb": t - u}
    return None


def read_xpu(run=run) -> dict | None:
    """xpu-smi stats -d 0 -j: device_level metrics, XPUM_STATS_MEMORY_USED in MiB; the total from xpu-smi discovery -d 0 -j."""
    rc, out = run(["xpu-smi", "stats", "-d", "0", "-j"])
    if rc != 0 or not out.strip():
        return None
    try:
        stats = json.loads(out)
    except ValueError:
        return None
    used = next((m.get("value") for m in stats.get("device_level", []) if m.get("metrics_type") == "XPUM_STATS_MEMORY_USED"), None)
    rc, out = run(["xpu-smi", "discovery", "-d", "0", "-j"])
    try:
        info = json.loads(out) if rc == 0 and out.strip() else {}
    except ValueError:
        info = {}
    total_b = _int(str(info.get("memory_physical_size_byte", "")))
    if used is None or total_b is None:
        return None
    t, u = total_b // (1024 * 1024), int(used)
    return {"name": info.get("device_name", "xpu0"), "total_mb": t, "used_mb": u, "free_mb": t - u}


_HEAP = re.compile(r"memoryHeaps\[(\d+)\]:(.*?)(?=memoryHeaps\[\d+\]:|memoryTypes|\Z)", re.S)


def read_vulkan(run=run) -> dict | None:
    """vulkaninfo, first GPU: the first heap with MEMORY_HEAP_DEVICE_LOCAL_BIT. size is the total; budget is what the driver offers
    (VK_EXT_memory_budget), taken as free. Integrated GPUs share system memory, so the numbers say little there."""
    rc, out = run(["vulkaninfo"], timeout=10)
    if rc != 0 or not out.strip():
        return None
    name = re.search(r"deviceName\s*=\s*(.+)", out)
    for _, body in _HEAP.findall(out):
        if "DEVICE_LOCAL" not in body:
            continue
        size, budget = re.search(r"size\s*=\s*(\d+)", body), re.search(r"budget\s*=\s*(\d+)", body)
        if not size or not budget:
            continue
        t, f = int(size[1]) // (1024 * 1024), int(budget[1]) // (1024 * 1024)
        return {"name": name[1].strip() if name else "vulkan0", "total_mb": t, "used_mb": max(0, t - f), "free_mb": f}
    return None


READ = {"nvidia": read_nvidia, "rocm": read_rocm, "amdsysfs": read_amdsysfs, "xpu": read_xpu, "vulkan": read_vulkan}


def card(which_backend: str | None = None, readers: dict | None = None) -> dict | None:
    """The first card, from the first reader of the backend that answers. None with no card (or the cpu backend)."""
    readers = readers or READ
    for r in READERS.get(which_backend or backend(), ()):
        got = readers[r]()
        if got:
            return {**got, "reader": r}
    return None


def free_mb(which_backend: str | None = None) -> int | None:
    b = which_backend or backend()
    if b == "cuda":   # exactly the query the guard always made
        return nvidia_field("memory.free")
    c = card(b)
    return c["free_mb"] if c else None


def total_mb(which_backend: str | None = None) -> int | None:
    b = which_backend or backend()
    if b == "cuda":
        return nvidia_field("memory.total")
    c = card(b)
    return c["total_mb"] if c else None


def used_mb(which_backend: str | None = None) -> int | None:
    b = which_backend or backend()
    if b == "cuda":
        return nvidia_field("memory.used")
    c = card(b)
    return c["used_mb"] if c else None


def processes(which_backend: str | None = None, run=run) -> list[tuple[int, int]]:
    """[(pid, MiB)] of the compute processes on the first card. Only nvidia-smi lists them; [] elsewhere."""
    if (which_backend or backend()) not in ("cuda", "vulkan") or not shutil.which("nvidia-smi"):
        return []
    rc, out = run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    rows = []
    for line in out.splitlines() if rc == 0 else []:
        pid, _, mb = line.partition(",")
        if pid.strip().isdigit() and mb.strip().isdigit():
            rows.append((int(pid), int(mb)))
    return rows


def nvidia_stats(run=run) -> tuple[int, str]:
    """(exit code, csv) of the first lines of nvidia-smi for the dashboard: name, memory used, total, free, utilisation, temperature,
    power draw, power limit, fan."""
    return run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit,fan.speed",
                "--format=csv,noheader,nounits"], 5)


def nvidia_apps(run=run) -> tuple[int, str]:
    """(exit code, csv) of the compute processes for the dashboard: pid, process name, MiB."""
    return run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"], 5)


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "backend":
        print(backend())
        return 0
    if cmd == "torch-device":
        print(TORCH_DEVICE.get(backend(), "cpu"))
        return 0
    fn = {"free-mb": free_mb, "used-mb": used_mb, "total-mb": total_mb}.get(cmd)
    if fn is None:
        print(__doc__)
        return 2
    v = fn()
    print("" if v is None else v)
    return 0 if v is not None else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

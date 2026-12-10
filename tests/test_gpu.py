"""scripts/gpu.py: the backend choice and each memory reader, from recorded command outputs. No card is needed.

Only the nvidia outputs were recorded on a real card (an RTX 3060 12 GB). The rocm-smi, amdgpu sysfs, xpu-smi and vulkaninfo samples are
written from those tools' documented output formats and were not taken from a machine: the readers for them are untested on real cards.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gpu  # noqa: E402
import stack_settings  # noqa: E402

MIB = 1024 * 1024


def tools(*names):
    """A shutil.which that finds only these programs."""
    return lambda prog: f"/usr/bin/{prog}" if prog in names else None


def fake_run(outputs: dict):
    """run(cmd) answering from {first two words of the command: (code, stdout)}; anything else is a missing program."""
    calls = []

    def run(cmd, timeout=5):
        calls.append(cmd)
        for key, val in outputs.items():
            if cmd[:len(key)] == list(key):
                return val
        return 127, ""
    run.calls = calls
    return run


# ------------------------------------------------------------------ choosing the backend
@pytest.mark.parametrize("found, want", [
    (("nvidia-smi", "vulkaninfo"), "cuda"),
    (("rocm-smi", "vulkaninfo"), "rocm"),
    (("amd-smi",), "rocm"),
    (("xpu-smi",), "sycl"),
    (("sycl-ls", "vulkaninfo"), "sycl"),
    (("vulkaninfo",), "vulkan"),
    ((), "cpu"),
])
def test_auto_detects_the_backend_from_the_tools_on_path(found, want):
    assert gpu.detect(tools(*found)) == want


def test_a_set_backend_wins_over_detection():
    assert gpu.backend({"backend": "vulkan"}, which=tools("nvidia-smi")) == "vulkan"
    assert gpu.backend({"backend": "auto"}, which=tools("rocm-smi")) == "rocm"
    assert gpu.backend({"backend": "auto"}, which=tools()) == "cpu"


def test_settings_turn_an_unknown_backend_into_auto(tmp_path):
    f = tmp_path / "settings.toml"
    f.write_text('backend = "metal"\n')
    assert stack_settings.load(f)["backend"] == "auto"   # settings never raise: an invalid value is the default
    f.write_text('backend = "rocm"\n')
    assert stack_settings.load(f)["backend"] == "rocm"
    assert stack_settings.load(tmp_path / "missing.toml")["backend"] == "auto"


def test_the_torch_device_per_backend():
    assert gpu.TORCH_DEVICE == {"cuda": "cuda", "rocm": "cuda", "sycl": "xpu", "vulkan": "cpu", "cpu": "cpu"}


# ------------------------------------------------------------------ nvidia (recorded on an RTX 3060)
NVIDIA = "NVIDIA GeForce RTX 3060, 12288, 3119, 8793\n"


def test_nvidia_reads_the_first_card():
    run = fake_run({("nvidia-smi",): (0, NVIDIA)})
    assert gpu.read_nvidia(run) == {"name": "NVIDIA GeForce RTX 3060", "total_mb": 12288, "used_mb": 3119, "free_mb": 8793}


def test_nvidia_field_is_the_one_query_the_guard_always_made():
    run = fake_run({("nvidia-smi",): (0, "8793\n")})
    assert gpu.nvidia_field("memory.free", run) == 8793
    assert run.calls == [["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]]


@pytest.mark.parametrize("answer", [(9, ""), (0, ""), (0, "[N/A]\n"), (127, "")])
def test_nvidia_without_a_card_is_none(answer):
    run = fake_run({("nvidia-smi",): answer})
    assert gpu.nvidia_field("memory.free", run) is None
    assert gpu.read_nvidia(run) is None


# ------------------------------------------------------------------ rocm (documented format, untested on a card)
ROCM = '{"card0": {"VRAM Total Memory (B)": "17163091968", "VRAM Total Used Memory (B)": "1073741824"}}'


def test_rocm_smi_json_is_read_in_mib():
    run = fake_run({("rocm-smi",): (0, ROCM)})
    assert gpu.read_rocm(run) == {"name": "card0", "total_mb": 16368, "used_mb": 1024, "free_mb": 15344}


@pytest.mark.parametrize("out", ["", "not json", '{"system": {"Driver version": "6.8"}}'])
def test_rocm_smi_without_vram_numbers_is_none(out):
    assert gpu.read_rocm(fake_run({("rocm-smi",): (0, out)})) is None


def test_amdgpu_sysfs_files_are_read(tmp_path):
    dev = tmp_path / "card1" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_vram_total").write_text(str(8 * 1024 * MIB))
    (dev / "mem_info_vram_used").write_text(str(512 * MIB))
    (tmp_path / "card0" / "device").mkdir(parents=True)   # an integrated card without the files is skipped
    assert gpu.read_amdsysfs(str(tmp_path)) == {"name": "card1", "total_mb": 8192, "used_mb": 512, "free_mb": 7680}
    assert gpu.read_amdsysfs(str(tmp_path / "none")) is None


# ------------------------------------------------------------------ xpu (documented format, untested on a card)
XPU_STATS = '{"device_id": 0, "device_level": [{"metrics_type": "XPUM_STATS_GPU_UTILIZATION", "value": 3}, {"metrics_type": "XPUM_STATS_MEMORY_USED", "value": 2048}]}'
XPU_DISCOVERY = '{"device_id": 0, "device_name": "Intel(R) Arc(TM) A770 Graphics", "memory_physical_size_byte": "17079205888"}'


def test_xpu_smi_stats_and_discovery_are_read():
    run = fake_run({("xpu-smi", "stats"): (0, XPU_STATS), ("xpu-smi", "discovery"): (0, XPU_DISCOVERY)})
    assert gpu.read_xpu(run) == {"name": "Intel(R) Arc(TM) A770 Graphics", "total_mb": 16288, "used_mb": 2048, "free_mb": 14240}


def test_xpu_without_the_total_is_none():
    run = fake_run({("xpu-smi", "stats"): (0, XPU_STATS), ("xpu-smi", "discovery"): (1, "")})
    assert gpu.read_xpu(run) is None


# ------------------------------------------------------------------ vulkan (documented format, untested on a card)
VULKANINFO = """GPU0:
VkPhysicalDeviceProperties:
	deviceName        = AMD Radeon RX 7600 (RADV NAVI33)
VkPhysicalDeviceMemoryProperties:
	memoryHeaps: count = 2
		memoryHeaps[0]:
			size   = 33554432000 (0x7d0000000) (31.25 GiB)
			budget = 16777216000 (0x3e8000000) (15.62 GiB)
			usage  = 0 (0x00000000) (0.00 B)
			flags:
				None
		memoryHeaps[1]:
			size   = 8589934592 (0x200000000) (8.00 GiB)
			budget = 7516192768 (0x1c0000000) (7.00 GiB)
			usage  = 104857600 (0x06400000) (100.00 MiB)
			flags: count = 1
				MEMORY_HEAP_DEVICE_LOCAL_BIT
	memoryTypes: count = 1
"""


def test_vulkaninfo_takes_the_device_local_heap():
    run = fake_run({("vulkaninfo",): (0, VULKANINFO)})
    assert gpu.read_vulkan(run) == {"name": "AMD Radeon RX 7600 (RADV NAVI33)", "total_mb": 8192, "used_mb": 1024, "free_mb": 7168}


def test_vulkaninfo_without_a_device_local_heap_is_none():
    out = VULKANINFO.replace("MEMORY_HEAP_DEVICE_LOCAL_BIT", "None")
    assert gpu.read_vulkan(fake_run({("vulkaninfo",): (0, out)})) is None


# ------------------------------------------------------------------ the card for a backend
def test_each_backend_tries_its_readers_in_order():
    seen = []

    def reader(name, answer):
        return lambda: seen.append(name) or answer

    card = {"name": "x", "total_mb": 4096, "used_mb": 96, "free_mb": 4000}
    readers = {"nvidia": reader("nvidia", None), "rocm": reader("rocm", None), "amdsysfs": reader("amdsysfs", None),
               "xpu": reader("xpu", None), "vulkan": reader("vulkan", card)}
    assert gpu.card("vulkan", readers) == {**card, "reader": "vulkan"} and seen == ["nvidia", "rocm", "amdsysfs", "vulkan"]
    seen.clear()
    assert gpu.card("rocm", readers) is None and seen == ["rocm", "amdsysfs"]
    seen.clear()
    assert gpu.card("cpu", readers) is None and seen == []


def test_the_cpu_backend_has_no_card_and_lists_no_processes():
    assert gpu.free_mb("cpu") is None and gpu.used_mb("cpu") is None and gpu.total_mb("cpu") is None
    assert gpu.processes("cpu") == []

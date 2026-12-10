"""The optional Parakeet English route in the catalog, the llama-swap template and `stack fetch` (archive models)."""

import io
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stack import ROOT, stack  # noqa: E402,F401


def test_parakeet_is_an_optional_download_with_its_licence_and_credit(stack):
    """The owner approved Parakeet TDT 0.6B v2 (CC BY 4.0, credit required) as an optional, processor only English route."""
    m = stack.load()
    x = m["models"]["parakeet-tdt-v2-int8"]
    assert x["optional"] is True and x["license"] == "CC BY 4.0" and x["license_label"] == "CC BY 4.0 (credit required)"
    assert x["download"] == "optional download" and "NVIDIA" in x["credit"] and "CC BY 4.0" in x["credit"]
    assert x["size"] < 1e9 and len(x["sha256"]) == 64 and x["url"].endswith(x["file"])
    assert "parakeet-tdt-v2-int8" not in stack.default_fetch(m) and "omniasr-3b" in stack.default_fetch(m)
    s = m["services"]["parakeet"]
    assert s["managed_by"] == "llama-swap" and "sherpa-onnx==2.0.3" in s["requirements"] and s["venv"] == "services/parakeet/.venv"
    credits = (ROOT / "CREDITS.md").read_text()
    assert "Parakeet TDT 0.6B v2" in credits and "CC BY 4.0" in credits and x["credit"] in credits


def test_parakeet_runs_on_the_cpu_group_never_behind_the_gpu_guard():
    text = (ROOT / "templates/llama-swap/llama-swap.yaml").read_text()
    block = text.split('  "parakeet":')[1].split("\n\n")[0]
    assert "gpu-guard" not in block and "{svc:parakeet}/run.sh" in block
    groups = text.split("\ngroups:")[1]
    cpu = groups.split('  "cpu":')[1].split('  "asr":')[0]
    assert '"parakeet"' in cpu and "persistent: true" in cpu and "exclusive: false" in cpu
    assert groups.count('"parakeet"') == 1   # in no other group: it never swaps a GPU stage out and takes no lease


def test_a_model_archive_is_unpacked_beside_itself(stack, tmp_path):
    root = tmp_path / "root"
    (root / "models/speech").mkdir(parents=True)
    arc = root / "models/speech/pack.tar.bz2"
    with tarfile.open(arc, "w:bz2") as t:
        data = b"weights"
        info = tarfile.TarInfo("pack/encoder.onnx")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    m = {"_root": root, "stack": {"root": str(root)},
         "models": {"p": {"role": "speech", "file": "pack.tar.bz2", "extract": "pack", "extract_check": "encoder.onnx"}}}
    assert stack.unpacked(m, "p") is False
    stack.unpack(m, "p")
    assert stack.unpacked(m, "p") is True and (root / "models/speech/pack/encoder.onnx").read_bytes() == b"weights" and arc.exists()

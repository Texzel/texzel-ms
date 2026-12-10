"""The overlay: scripts/overlay.py (manifest merge, hooks, lease kinds), scripts/swapmerge.py (the llama-swap fragment), the backend
settings of bin/stack (apply_backend, torch_index), and the whole render with the sample overlay in tests/fixtures/overlay."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import overlay  # noqa: E402
import swapmerge  # noqa: E402
from test_stack import ROOT, stack  # noqa: E402,F401

SAMPLE = ROOT / "tests" / "fixtures" / "overlay"


# ------------------------------------------------------------------ overlay.py
def test_merge_goes_table_by_table_and_replaces_everything_else():
    base = {"stack": {"host": "127.0.0.1", "root": "~/stack"}, "check": {"extra_units": ["a"]}, "n": 1}
    over = {"stack": {"host": "10.0.0.5"}, "check": {"extra_units": ["b"]}, "n": 2, "new": {"x": 1}}
    assert overlay.merge(base, over) == {"stack": {"host": "10.0.0.5", "root": "~/stack"}, "check": {"extra_units": ["b"]}, "n": 2, "new": {"x": 1}}
    assert base["stack"]["host"] == "127.0.0.1"   # the input is not changed


def test_no_overlay_is_the_public_manifest(monkeypatch, tmp_path):
    monkeypatch.setenv("STACK_OVERLAY", "")
    monkeypatch.setenv("STACK_LOCAL", str(tmp_path / "none.toml"))
    m = overlay.load_manifest(ROOT)
    assert m["_overlay"] is None and m["stack"]["host"] == "127.0.0.1" and "imagegen-ui" not in m["services"]


def test_stack_local_names_the_overlay_and_wins_over_it(monkeypatch, tmp_path):
    local = tmp_path / "stack.local.toml"
    local.write_text(f'overlay = "{SAMPLE}"\n[stack]\nprofile = "mine"\n')
    monkeypatch.delenv("STACK_OVERLAY", raising=False)
    monkeypatch.setenv("STACK_LOCAL", str(local))
    m = overlay.load_manifest(ROOT)
    assert m["_overlay"] == SAMPLE
    assert m["stack"]["host"] == "10.0.0.5" and m["stack"]["profile"] == "mine"   # manifest < overlay.toml < stack.local.toml
    assert m["services"]["imagegen-ui"]["port"] == 8188 and "llama-swap" in m["services"]
    assert m["texzel"]["prefix"] == "lab" and "enhance" in m["texzel"]["endpoints"] and "speech" in m["texzel"]["endpoints"]


def test_a_missing_overlay_folder_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("STACK_OVERLAY", str(tmp_path / "nope"))
    with pytest.raises(SystemExit, match="does not exist"):
        overlay.load_manifest(ROOT)


def test_hooks_need_an_overlay():
    with pytest.raises(SystemExit, match="overlay"):
        overlay.hook_modules("busy", "scripts", {"hooks": {"busy": ["x"]}, "_overlay": None})
    assert overlay.hook_modules("busy", "scripts", {"_overlay": None}) == []


def test_busy_hooks_from_the_sample_overlay(monkeypatch, tmp_path):
    markers = tmp_path / "markers"
    markers.mkdir()
    m = {"hooks": {"busy": ["render_lease"]}, "_overlay": SAMPLE}
    mod = overlay.hook_modules("busy", "scripts", m)[0]
    monkeypatch.setattr(mod, "LEASE_DIR", markers)
    monkeypatch.setattr(mod, "_json", lambda url, timeout=3: {"running": []})   # llama-swap answers: nothing loaded
    assert overlay.busy("http://x", m) is None and overlay.wait_idle("http://x", 0, m=m) is None
    (markers / "999999999-job").write_text("")   # a marker whose process is gone holds nothing
    assert overlay.busy("http://x", m) is None
    (markers / f"{os.getpid()}-job").write_text("")
    label, why = overlay.busy("http://x", m)
    assert label == "an image render" and "render-bot holds 1 open lease" in why
    assert overlay.busy_reason("http://x", m) == why
    assert overlay.guarded_models(m) == {"imagegen"}


def test_lease_kinds_come_from_the_overlay():
    m = overlay.merge(overlay._read(ROOT / "manifest.toml"), overlay._read(SAMPLE / "overlay.toml"))
    assert overlay.lease_kinds(m) == {"batch": {"holds": "a batch job holds the GPU lease", "label": "batch job",
                                                "say": "A batch job holds the card", "max_idle_s": 600.0, "max_total_s": 3600.0}}
    assert overlay.lease_kinds({}) == {}


# ------------------------------------------------------------------ swapmerge.py
TEMPLATE = """# head
macros:
  a: one
models:
  # the first
  "m1":
    cmd: x
    ttl: 1
  "m2":
    cmd: y

groups:
  "g1":
    members: ["m1"]
"""


def test_a_fragment_adds_new_entries_at_the_end_of_their_section():
    out = swapmerge.merge(TEMPLATE, 'models:\n  "m3":\n    cmd: z\ngroups:\n  "g2":\n    members: ["m3"]\n')
    assert out.index('"m2"') < out.index('"m3"') < out.index("groups:")
    assert out.rstrip().endswith('members: ["m3"]') and "# head" in out


def test_a_fragment_entry_with_a_public_name_replaces_it_in_place_with_its_comments():
    out = swapmerge.merge(TEMPLATE, 'models:\n  # mine\n  "m1":\n    cmd: mine\n')
    assert "cmd: x" not in out and "ttl: 1" not in out and "# the first" not in out
    assert out.index("# mine") < out.index("cmd: mine") < out.index('"m2"')


def test_a_fragment_may_only_change_macros_models_and_groups():
    with pytest.raises(ValueError, match="may only hold"):
        swapmerge.merge(TEMPLATE, "logLevel: debug\n")


def test_an_empty_fragment_changes_nothing():
    assert swapmerge.merge(TEMPLATE, "# nothing\n") == TEMPLATE


# ------------------------------------------------------------------ the backend in bin/stack
def manifest_with_engines():
    return {"engines": {
        "llama": {"path": "engines/llama", "bin": "build-{backend}/bin/llama-server"},
        "crisp": {"path": "engines/crisp/v1", "bin": "build/bin/crispasr", "backends": {"rocm": {"path": "engines/crisp-src/v1", "build": "git"}}},
        "cuda-only": {"path": "engines/x", "bin": "x", "backends": ["cuda"]},
    }, "backends": {"rocm": {"torch_index": "https://download.pytorch.org/whl/rocm6.2"}}}


def test_apply_backend_fills_the_name_overrides_and_drops(stack):
    m = stack.apply_backend(manifest_with_engines(), "rocm")
    assert m["engines"]["llama"]["bin"] == "build-rocm/bin/llama-server"
    assert m["engines"]["crisp"]["path"] == "engines/crisp-src/v1" and m["engines"]["crisp"]["build"] == "git"
    assert "cuda-only" not in m["engines"]
    c = stack.apply_backend(manifest_with_engines(), "cuda")
    assert c["engines"]["crisp"]["path"] == "engines/crisp/v1" and "cuda-only" in c["engines"]


def test_torch_index_only_for_services_that_need_torch(stack):
    m = stack.apply_backend(manifest_with_engines(), "rocm")
    assert stack.torch_index(m, {"requirements": ["torch==2.5.1", "numpy"]}) == [
        "--index-url", "https://download.pytorch.org/whl/rocm6.2", "--extra-index-url", "https://pypi.org/simple"]
    assert stack.torch_index(m, {"requirements": ["numpy"]}) == []
    cuda = stack.apply_backend(manifest_with_engines(), "cuda")
    assert stack.torch_index(cuda, {"requirements": ["torch"]}) == []   # cuda: the default PyPI wheels


def test_a_service_limited_to_some_backends(stack):
    m = {"_backend": "vulkan"}
    assert stack.service_supported(m, {}) and not stack.service_supported(m, {"backends": ["cuda"]})
    assert stack.service_supported({"_backend": "cuda"}, {"backends": ["cuda"]})


def test_the_public_manifest_names_a_build_per_backend(stack, monkeypatch):
    for b in ("cuda", "rocm", "vulkan", "sycl", "cpu"):
        m = stack.apply_backend(overlay._read(ROOT / "manifest.toml"), b)
        assert "{backend}" not in str(m["engines"]), b
        assert "parakeet-gpu" not in m["services"] or b == "cuda" or not stack.service_supported(m, m["services"]["parakeet-gpu"]), b


# ------------------------------------------------------------------ the whole render with the sample overlay
def test_the_sample_overlay_renders_into_the_generated_config(stack, monkeypatch, tmp_path):
    monkeypatch.setenv("STACK_OVERLAY", str(SAMPLE))
    monkeypatch.setenv("STACK_ROOT", str(tmp_path / "root"))
    m = stack.load()
    files = stack.rendered(m)
    text = next(t for p, t in files.items() if p.name == "llama-swap.yaml")
    assert '"imagegen":' in text and '"batch-model":' in text and "batch:" in text
    text_group = text[text.index('  "text":'):]
    assert 'members: ["gemma4-e4b", "enhance", "bge-m3", "bge-reranker"]' in text_group.split("\n\n")[0]
    assert text.count('  "text":') == 1
    names = {p.name for p in files}
    assert "imagegen-ui.service" in names and "llama-swap.service" in names

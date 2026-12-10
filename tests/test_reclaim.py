"""`stack reclaim` against a sample models folder, the real templates and manifest and the sample overlay: what is in use must never
be listed (or deleted), and what nothing uses must be. A file that only an overlay's llama-swap command names is in use too."""

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stack import ROOT, stack  # noqa: E402,F401

SAMPLE_OVERLAY = ROOT / "tests" / "fixtures" / "overlay"

# Files the stack uses (llama-swap commands, the manifest, service scripts). Paths are relative to stack.root.
IN_USE = [
    "models/llm/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",   # speech text model, a manifest entry
    "models/llm/batch.gguf",                            # named only by the sample overlay's llama-swap fragment
    "models/speech/cohere-transcribe-q8_0.gguf",
    "models/speech/omniasr-ctc-3b-v2-q4_k.gguf",
    "models/speech/lid.176.ftz",
    "models/speech/yamnet.onnx",
    "models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx",   # parakeet, found through the manifest and run.sh
    "models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx",
    "models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx",
    "models/embed/bge-m3-q8_0.gguf",
    "models/rerank/bge-reranker-v2-m3-Q8_0.gguf",
    "models/tts/kokoro-82m/kokoro-82m-q8_0.gguf",   # TTS models, found through services/tts/run.sh (TTS_MODELS)
    "models/tts/piper-lessac/piper-en_US-lessac-medium-f16.gguf",
    "models/tts/kitten-nano-08/kitten_tts_nano_v0_8.onnx",
]
# Unused files in folders that are partly used: each is its own item.
UNUSED_FILES = [
    "models/rerank/bge-reranker-v2-m3-F16.gguf",
    "models/embed/bge-m3-f16.gguf",
]
# Folders nothing uses: one item each. A folder that only holds model folders is split into them.
UNUSED_FOLDERS = {
    "models/llm/retired-7b": ["retired-7b-Q4_K_M.gguf", "tokenizer.json"],
    "models/llm/old-family/variant-a": ["old-a-Q6_K.gguf"],
    "models/llm/old-family/variant-b": ["old-b-Q4_K_M.gguf"],
}
ODD_FOLDER = "models/llm/odd-format"   # holds only .odd files: a model folder only with [reclaim] extra_suffixes = [".odd"]


def build_tree(root: Path) -> None:
    for rel in IN_USE + UNUSED_FILES:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 16)
    for folder, files in UNUSED_FOLDERS.items():
        for rel in files:
            f = root / folder / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"x" * 16)
    (root / ODD_FOLDER).mkdir(parents=True)
    (root / ODD_FOLDER / "weights.odd").write_bytes(b"x" * 16)
    # hidden huggingface metadata and logs in a used folder must not become items
    meta = root / "models/speech/.cache/huggingface/download/x.gguf.metadata"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text("meta")
    (root / "models/speech/download.log").write_text("log")


@pytest.fixture
def box(stack, tmp_path, monkeypatch):
    root = tmp_path / "stack"
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("STACK_ROOT", str(root))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STACK_OVERLAY", str(SAMPLE_OVERLAY))
    build_tree(root)
    m = stack.load()
    assert m["_root"] == root
    return stack, m, root


def listed(stack, m):
    return [Path(rm) for it in stack.reclaim_items(m) for rm in it.get("rm", [])]


def covers(listed_path: Path, target: Path) -> bool:
    return target == listed_path or listed_path in target.parents


def test_files_in_use_are_never_listed(box):
    stack, m, root = box
    items = listed(stack, m)
    for rel in IN_USE:
        target = root / rel
        assert not [i for i in items if covers(i, target)], rel


def test_unused_files_and_unused_model_folders_are_listed(box):
    stack, m, root = box
    items = listed(stack, m)
    for rel in UNUSED_FILES:
        assert root / rel in items, rel
    for folder in UNUSED_FOLDERS:
        assert root / folder in items, folder   # the whole folder, one item
    # a folder in use is split into its unused files, never listed whole; a folder of model folders is split into them
    assert root / "models/speech" not in items and root / "models/embed" not in items
    assert root / "models/llm/old-family" not in items


def test_extra_suffixes_make_more_files_model_files(box):
    stack, m, root = box
    assert root / ODD_FOLDER not in listed(stack, m)
    m = {**m, "reclaim": {**m.get("reclaim", {}), "extra_suffixes": [".odd"]}}
    only = [it for it in stack.reclaim_items(m) if it["what"] == str(root / ODD_FOLDER)]
    assert len(only) == 1 and only[0]["bytes"] > 0


def test_metadata_and_logs_in_a_used_folder_are_not_items(box):
    stack, m, root = box
    for path in listed(stack, m):
        rel = path.relative_to(root)
        assert ".cache" not in rel.parts and path.suffix != ".log"


def test_a_model_in_a_template_is_in_use_even_when_the_manifest_has_no_entry(box):
    # files named only by llama-swap commands (here the overlay's fragment) or by a service script, not by a [models.*] entry
    stack, m, root = box
    assert "batch" not in " ".join(m["models"])
    refs = stack.referenced_paths(m)
    assert stack.is_referenced(root / "models/llm/batch.gguf", refs)
    assert stack.is_referenced(root / "models/tts/kitten-nano-08/voices.npz", refs)   # a folder named by a service script covers its files
    assert not stack.is_referenced(root / UNUSED_FILES[0], refs)


def test_the_stack_root_and_the_models_folder_do_not_count_as_references(box):
    stack, m, root = box
    refs = stack.referenced_paths(m)
    assert str(root) not in refs and str(root / "models") not in refs
    assert not stack.is_referenced(root / "models/llm/retired-7b", refs)


def test_a_symlink_to_a_used_file_keeps_the_file_in_use(box, tmp_path):
    stack, m, root = box
    real = tmp_path / "elsewhere" / "real.gguf"
    real.parent.mkdir()
    real.write_bytes(b"x")
    # the manifest names the link, the file behind it must count as used too
    link = root / "models/embed/bge-m3-q8_0.gguf"
    link.unlink()
    link.symlink_to(real)
    refs = stack.referenced_paths(m)
    assert stack.is_referenced(real, refs)


def test_apply_deletes_an_unused_folder_and_nothing_else(box, capsys):
    stack, m, root = box
    victim = root / "models/llm/retired-7b"
    ident = [it["id"] for it in stack.reclaim_items(m) if it["what"] == str(victim)]
    assert len(ident) == 1
    assert stack.cmd_reclaim(m, [str(ident[0])]) == 0
    assert not victim.exists()
    for rel in IN_USE:
        assert (root / rel).exists(), rel


def test_apply_refuses_to_delete_anything_in_use(box, monkeypatch, capsys):
    stack, m, root = box
    for rel in (IN_USE[0], IN_USE[1], "models/tts/kokoro-82m", "models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"):
        target = root / rel
        fake = [{"id": 1, "what": str(target), "bytes": 1, "why": "forged", "rm": [str(target)]}]
        monkeypatch.setattr(stack, "reclaim_items", lambda _m, fake=fake: fake)
        assert stack.cmd_reclaim(m, ["1"]) == 1, rel
        assert target.exists(), rel
        assert "refused" in capsys.readouterr().out


def test_apply_refuses_a_folder_that_holds_something_in_use(box, monkeypatch):
    stack, m, root = box
    folder = root / "models/speech"
    monkeypatch.setattr(stack, "reclaim_items", lambda _m: [{"id": 1, "what": str(folder), "bytes": 1, "why": "forged", "rm": [str(folder)]}])
    assert stack.cmd_reclaim(m, ["1"]) == 1
    assert (root / IN_USE[2]).exists()


def test_a_removed_parakeet_archive_is_not_a_problem_once_the_folder_is_unpacked(box, monkeypatch):
    stack, m, root = box
    name = "parakeet-tdt-v2-int8"
    archive = stack.model_path(m, name)
    assert not archive.exists()
    folder = root / "models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    assert stack.unpacked(m, name)   # the manifest's extract_check file (encoder.int8.onnx) is in the folder
    assert stack.archive_removed(m, name) is True
    monkeypatch.setattr(stack, "download", lambda *a: pytest.fail("fetch must not download the archive again"))
    assert stack.cmd_fetch(m, [name]) == 0
    assert not archive.exists()
    # and the folder is not offered for deletion
    assert not [i for i in listed(stack, m) if covers(i, folder / "encoder.int8.onnx")]


def test_a_missing_archive_with_no_unpacked_folder_still_needs_a_fetch(box):
    stack, m, root = box
    shutil.rmtree(root / "models/speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")
    assert stack.archive_removed(m, "parakeet-tdt-v2-int8") is False

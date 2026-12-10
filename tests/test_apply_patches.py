"""scripts/apply-patches: applies an engine's patches once, fails loudly on a conflict, reports a patch upstream made unneeded."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "apply-patches"
FILE = "examples/cli/crispasr_server.cpp"
BASE = "int a;\nint b;\nint c;\n"
PATCHED = "int a;\nint b;\nrp.logits_format = x;\nint c;\n"


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True, text=True).stdout


def run(patches, repo):
    r = subprocess.run([str(SCRIPT), str(patches), str(repo)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / "src"
    (repo / "examples/cli").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / FILE).write_text(BASE)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    rev = git(repo, "rev-parse", "HEAD").strip()
    (repo / FILE).write_text(PATCHED)
    patches = tmp_path / "patches"
    patches.mkdir()
    (patches / "0001-x.patch").write_text(git(repo, "diff"))
    (patches / "manifest").write_text(f"# test\nrevision={rev}\npatch=0001-x.patch|{FILE}|logits_format\n")
    git(repo, "checkout", "--", FILE)
    return repo, patches


def test_applied_once_then_already_applied(setup):
    repo, patches = setup
    assert run(patches, repo) == (0, "applied: 0001-x.patch\n")
    assert (repo / FILE).read_text() == PATCHED
    assert run(patches, repo) == (0, "already applied: 0001-x.patch\n")
    assert (repo / FILE).read_text() == PATCHED


def test_a_conflict_fails_loudly(setup):
    repo, patches = setup
    (repo / FILE).write_text("int a;\nint other;\nint c;\n")
    code, out = run(patches, repo)
    assert code == 1 and out.startswith("FAIL 0001-x.patch") and "rework it" in out
    assert (repo / FILE).read_text() == "int a;\nint other;\nint c;\n"


def test_an_option_upstream_has_itself_is_unneeded(setup):
    repo, patches = setup
    (repo / FILE).write_text("int a;\nif (x) logits_format = y;\nint c;\n")
    code, out = run(patches, repo)
    assert code == 0 and out.startswith("UNNEEDED: 0001-x.patch") and (repo / FILE).read_text().count("logits_format") == 1


def test_another_revision_only_warns(setup):
    repo, patches = setup
    (repo / FILE).write_text(BASE + "int d;\n")
    git(repo, "commit", "-qam", "next")
    code, out = run(patches, repo)
    assert code == 0 and out.startswith("note: the checkout is at") and "applied: 0001-x.patch" in out


def test_a_missing_checkout_or_manifest_is_exit_2(setup, tmp_path):
    repo, patches = setup
    assert run(patches, tmp_path / "nowhere")[0] == 2
    assert run(tmp_path / "nopatches", repo)[0] == 2


def test_the_shipped_patch_matches_its_manifest():
    man = (SCRIPT.parent.parent / "patches/crispasr/manifest").read_text()
    assert "revision=6221fbb79532be2e5a1ad6fde641ce5037971cf1" in man and "tag=v0.8.54" in man
    assert (SCRIPT.parent.parent / "patches/crispasr/0001-compact-topk-logits.patch").is_file()


def test_build_llama_applies_each_extra_patch_folder_after_the_shared_set_and_limits_the_jobs(setup, tmp_path):
    """scripts/build-llama CHECKOUT EXTRA_DIR: the extra folder goes through apply-patches; BUILD_JOBS sets -j. nvcc and cmake are stubs."""
    repo, patches = setup
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    (tree / "patches/llama.cpp").mkdir(parents=True)
    (tree / "patches/llama.cpp/manifest").write_text("# no shared patches in this test\n")
    for name in ("build-llama", "apply-patches"):
        (tree / "scripts" / name).write_text((SCRIPT.parent / name).read_text())
        (tree / "scripts" / name).chmod(0o755)
    (repo / "CMakeLists.txt").write_text("")
    (repo / "ggml").mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "cmake.log"
    for stub in ("nvcc", "cmake"):
        (bin_dir / stub).write_text(f'#!/bin/sh\necho "$0 $*" >> {log}\n')
        (bin_dir / stub).chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "BUILD_JOBS": "2"}
    r = subprocess.run([str(tree / "scripts/build-llama"), str(repo), str(patches)], capture_output=True, text=True, env=env)
    assert "applied: 0001-x.patch" in r.stdout and (repo / FILE).read_text() == PATCHED
    # the stub cmake builds nothing, so the script stops at llama-server --version, after the build call
    assert r.returncode != 0 and "-j 2" in log.read_text()

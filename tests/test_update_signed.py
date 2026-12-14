"""`stack update` against a signed release list (docs/plan-updates.md, sections 9.6 and 10).

The list is a real TUF repository built by the real release tool (texzel-updates) and served over local HTTP, so the checks are the checks of
`tuf.ngclient`. The service restart steps (`stack install`, `up`, `check`) are stubbed and nothing here touches a service or the GPU. The tests
are skipped when python-tuf or texzel-updates is not installed (README, "Development").
"""

import importlib.machinery
import importlib.util
import json
import subprocess
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

pytest.importorskip("tuf")
pytest.importorskip("texzel_updates")
from tufsite import RELEASE_TARGET, Server, Site, days, pack, utc_now  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def stack():
    loader = importlib.machinery.SourceFileLoader("stack_cli_signed", str(ROOT / "bin/stack"))
    spec = importlib.util.spec_from_loader("stack_cli_signed", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@dataclass
class World:
    stack: object
    m: dict
    clone: Path
    remote: Path
    v1: str
    v2: str
    v3: str
    calls: list
    sites: list = field(default_factory=list)

    def site(self, at=None) -> Site:
        s = Site(self.clone.parent / f"site{len(self.sites)}", at=at)
        self.sites.append(s)
        return s

    def point_at(self, *sites, channel="stable") -> None:
        self.m["updates"] = {"mirrors": [s.url if hasattr(s, "url") else s for s in sites], "root": str(sites[0].root_file) if sites else "", "channel": channel}

    def head(self) -> str:
        return git(self.clone, "rev-parse", "HEAD")

    def log(self) -> str:
        return (self.m["_root"] / "logs/update/update.log").read_text()


@pytest.fixture
def world(stack, tmp_path, monkeypatch):
    """A remote with three commits and a clone at the first. v2 and v3 are on the remote only. Returns the stub restart steps in `calls`."""
    remote, clone = tmp_path / "remote", tmp_path / "clone"
    remote.mkdir()
    git(remote, "init", "-q", "-b", "master")
    git(remote, "config", "user.email", "t@t")
    git(remote, "config", "user.name", "t")
    revs = []
    for n in (1, 2, 3):
        (remote / "f").write_text(str(n))
        git(remote, "add", "f")
        git(remote, "commit", "-qm", f"commit {n}")
        revs.append(git(remote, "rev-parse", "HEAD"))
        if n == 1:
            subprocess.run(["git", "clone", "-q", str(remote), str(clone)], check=True)
    calls = []
    monkeypatch.setattr(stack, "HERE", clone)
    monkeypatch.setattr(stack.overlay, "wait_idle", lambda base, wait, **k: "")
    monkeypatch.setattr(stack, "run_stack", lambda *a: calls.append((a, git(clone, "rev-parse", "HEAD"))) or (0, "ok"))  # install, up, check: stubbed
    monkeypatch.setattr(stack, "rendered", lambda m: {})
    (tmp_path / "root").mkdir()
    m = {"_root": tmp_path / "root", "services": {"llama-swap": {"kind": "llama-swap", "port": 8090}}}
    w = World(stack, m, clone, remote, *revs, calls)
    yield w
    for s in w.sites:
        s.close()


@pytest.fixture
def listed(world):
    """A site that lists v1 as 0.1.0 and v2 as 0.2.0. v3 is on origin but not in the list."""
    site = world.site()
    site.release(world.remote, world.v1, "0.1.0")
    site.release(world.remote, world.v2, "0.2.0")
    world.point_at(site)
    return site


def run(world, *args, capsys):
    rc = world.stack.cmd_update(world.m, list(args))
    return rc, capsys.readouterr().out


# ------------------------------------------------------------------ an unlisted commit
def test_to_an_unlisted_commit_is_refused_and_nothing_changes(world, listed, capsys):
    rc, out = run(world, "--to", world.v3, capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and world.calls == []
    assert "not in the signed release list" in out and "--unverified" in out
    assert not (world.m["_root"] / "logs/update/previous.json").exists()


def test_to_a_branch_that_points_at_an_unlisted_commit_is_refused_too(world, listed, capsys):
    rc, out = run(world, "--to", "origin/master", capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "not in the signed release list" in out


def test_to_a_listed_commit_updates_and_keeps_the_old_version(world, listed, capsys):
    rc, out = run(world, "--to", world.v2, capsys=capsys)
    assert rc == 0 and world.head() == world.v2
    assert [c[0] for c in world.calls] == [("install",), ("up",), ("check",)] and all(c[1] == world.v2 for c in world.calls)
    assert json.loads((world.m["_root"] / "logs/update/previous.json").read_text()) == {"rev": world.v1}
    assert "verified 0.2.0" in world.log() and "OK" in world.log() and "UNVERIFIED" not in world.log()


def test_with_no_target_it_moves_to_the_newest_release_not_to_the_head_of_origin(world, listed, capsys):
    rc, out = run(world, capsys=capsys)
    assert rc == 0 and world.head() == world.v2  # origin is at v3, which nobody released
    assert "Updated to" in out


def test_a_listed_commit_with_other_files_than_listed_is_refused(world, capsys):
    site = world.site()
    site.release(world.remote, world.v1, "0.1.0")
    site.release(world.remote, world.v2, "0.2.0", tree=git(world.remote, "rev-parse", f"{world.v3}^{{tree}}"))  # the list names v3's files for v2
    world.point_at(site)
    rc, out = run(world, capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and world.calls == [] and "files are not the listed ones" in out


def test_already_on_the_newest_release_is_not_an_update(world, listed, capsys):
    assert run(world, capsys=capsys)[0] == 0
    world.calls.clear()
    rc, out = run(world, capsys=capsys)
    assert rc == 0 and "Nothing to update" in out and world.calls == []


def test_dry_run_says_what_was_verified_and_changes_nothing(world, listed, capsys):
    rc, out = run(world, "--dry-run", capsys=capsys)
    assert rc == 0 and world.head() == world.v1 and world.calls == []
    assert "verified 0.2.0" in out and "commit 2" in out
    assert not (world.m["_root"] / "logs/update/previous.json").exists() and not (world.m["_root"] / "logs/update/update.log").exists()


# ------------------------------------------------------------------ rollback
def test_a_failing_check_after_a_verified_update_rolls_back(world, listed, capsys):
    rc, out = run(world, "--fail-check", capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "Rolled back" in out and "FAIL" in world.log()


def test_rollback_goes_back_to_the_saved_version_with_no_list_check(world, listed, capsys):
    assert run(world, capsys=capsys)[0] == 0
    listed.server.down = True  # the mirror is gone: a rollback needs no list, it goes back to what was installed
    assert run(world, "--rollback", capsys=capsys)[0] == 0 and world.head() == world.v1


# ------------------------------------------------------------------ a list that must not be believed
def test_a_list_signed_by_other_keys_is_refused(world, listed, capsys):
    forged = world.site()
    forged.release(world.remote, world.v1, "0.1.0")
    forged.release(world.remote, world.v3, "0.9.0")  # a release the real list never had
    world.m["updates"]["mirrors"] = [forged.url]  # the trusted root is still the real one
    rc, out = run(world, capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and world.calls == [] and "not signed by the keys this stack trusts" in out


def test_a_file_changed_on_the_mirror_is_refused(world, listed, capsys):
    listed.server.replace[listed.target_url_path("0.2.0")] = json.dumps({"commit": world.v3, "tree": git(world.remote, "rev-parse", f"{world.v3}^{{tree}}")}).encode()
    rc, out = run(world, capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "does not match the signed release list" in out


def test_a_list_that_went_back_to_an_older_version_is_refused(world, tmp_path, capsys):
    site = world.site()
    site.release(world.remote, world.v1, "0.1.0")
    old = site.copy_to(tmp_path / "old-copy")  # the list as it was before 0.2.0
    site.release(world.remote, world.v2, "0.2.0")
    world.point_at(site)
    assert world.stack.signed_releases(world.m)["releases"][0]["version"] == "0.2.0"  # this machine has now seen the newer list
    replay = Server(old)
    try:
        # the same keys, an older list: the mirror holds back the 0.2.0 release (a rollback attack)
        world.m["updates"]["mirrors"] = [replay.url]
        with pytest.raises(world.stack.ReleaseError, match="older version"):
            world.stack.signed_releases(world.m)
    finally:
        replay.close()


def test_an_expired_list_is_refused(world, capsys):
    site = world.site(at=utc_now() - days(10))  # the timestamp lives 7 days
    site.release(world.remote, world.v1, "0.1.0")
    site.release(world.remote, world.v2, "0.2.0")
    world.point_at(site)
    rc, out = run(world, capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "run out of time" in out


def test_an_expired_list_is_used_only_when_the_owner_accepts_it_and_it_says_so(world, capsys):
    site = world.site(at=utc_now() - days(10))
    site.release(world.remote, world.v1, "0.1.0")
    site.release(world.remote, world.v2, "0.2.0")
    world.point_at(site)
    rc, out = run(world, "--accept-stale", capsys=capsys)
    assert rc == 0 and world.head() == world.v2 and "Freshness not checked" in out and "freshness not checked" in world.log()


def test_accepting_an_expired_list_does_not_waive_the_signature_check(world, capsys):
    forged = world.site(at=utc_now() - days(10))
    forged.release(world.remote, world.v2, "0.2.0")
    world.m["updates"] = {"mirrors": [forged.url], "root": str(world.site().root_file), "channel": "stable"}
    rc, out = run(world, "--accept-stale", capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "not signed by the keys this stack trusts" in out


def test_the_next_mirror_is_tried_when_the_first_is_down(world, listed, capsys):
    other = world.site()
    other.server.down = True
    world.m["updates"]["mirrors"] = [other.url, listed.url]
    rc, out = run(world, capsys=capsys)
    assert rc == 0 and world.head() == world.v2 and other.server.hits


def test_with_no_mirror_it_refuses_and_names_the_way_out(world, capsys):
    world.m["updates"] = {"mirrors": [], "root": str(ROOT / "scripts/update_root.json")}
    rc, out = run(world, capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "No mirror is set" in out and "--unverified" in out


def test_the_shipped_root_refuses_a_list_signed_by_other_keys(world, listed, capsys):
    world.m["updates"]["root"] = str(ROOT / "scripts/update_root.json")
    rc, out = run(world, capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "not signed by the keys this stack trusts" in out


# ------------------------------------------------------------------ channels
def test_a_beta_release_is_offered_only_on_the_beta_channel(world, capsys):
    site = world.site()
    site.release(world.remote, world.v1, "0.1.0")
    site.release(world.remote, world.v2, "0.2.0-beta.1", channel="beta")
    world.point_at(site)
    rc, out = run(world, capsys=capsys)
    assert rc == 0 and world.head() == world.v1 and "Nothing to update" in out  # on stable the newest release is 0.1.0, which is installed
    world.point_at(site, channel="beta")
    assert run(world, capsys=capsys)[0] == 0 and world.head() == world.v2


def test_a_beta_release_is_not_offered_on_stable(world, capsys):
    site = world.site()
    site.release(world.remote, world.v2, "0.2.0-beta.1", channel="beta")
    world.point_at(site)
    rc, out = run(world, "--to", world.v2, capsys=capsys)
    assert rc == 1 and "not in the signed release list" in out and world.head() == world.v1


# ------------------------------------------------------------------ --unverified
def test_unverified_moves_to_an_unlisted_commit_with_a_loud_warning_and_a_log_mark(world, listed, capsys):
    rc, out = run(world, "--unverified", "--to", world.v3, capsys=capsys)
    assert rc == 0 and world.head() == world.v3
    assert "WARNING: --unverified" in out and "UNVERIFIED" in world.log() and "verified 0.2.0" not in world.log()


def test_unverified_needs_no_mirror_and_no_tuf(world, capsys):
    world.m["updates"] = {"mirrors": []}
    rc, out = run(world, "--unverified", capsys=capsys)
    assert rc == 0 and world.head() == world.v3 and "UNVERIFIED" in world.log()  # with no --to it takes the head of origin, as before


# ------------------------------------------------------------------ the offline bundle
@pytest.fixture
def offline(world, listed, tmp_path):
    """A folder with texzel-ms.bundle (git bundle) and texzel-updates.tar (made by the real `bundle` of the release tool). The clone has no origin."""
    out = tmp_path / "usb"
    out.mkdir()
    git(world.remote, "bundle", "create", str(out / "texzel-ms.bundle"), "--all")
    listed.repo.bundle(out / "texzel-updates.tar")
    git(world.clone, "remote", "remove", "origin")
    world.m["updates"] = {"mirrors": [], "root": str(listed.root_file), "channel": "stable"}  # no mirror: only the folder is read
    return out


def test_a_bundle_updates_a_box_with_no_network(world, offline, capsys):
    rc, out = run(world, "--offline", str(offline), capsys=capsys)
    assert rc == 0 and world.head() == world.v2 and "verified 0.2.0" in world.log()
    assert git(world.clone, "rev-parse", "refs/bundle/heads/master") == world.v3  # the bundle brought origin's head too, which stays unreleased


def test_a_bundle_to_an_unlisted_commit_is_refused(world, offline, capsys):
    rc, out = run(world, "--offline", str(offline), "--to", world.v3, capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "not in the signed release list" in out


def test_a_bundle_with_a_changed_file_is_refused(world, offline, listed, tmp_path, capsys):
    with tarfile.open(offline / "texzel-updates.tar") as tar:
        names = [n for n in tar.getnames() if n.endswith("texzel-ms-0.2.0.json")]
    assert names
    bad = pack(listed.repo.path, offline / "texzel-updates.tar", change={names[0]: b'{"commit": "' + b"a" * 40 + b'", "tree": "' + b"b" * 40 + b'"}'})
    assert bad.exists()
    rc, out = run(world, "--offline", str(offline), capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "does not match the signed release list" in out


def test_a_bundle_with_an_entry_outside_the_folder_is_refused(world, offline, listed, capsys):
    pack(listed.repo.path, offline / "texzel-updates.tar", extra={"../escape.txt": b"x"})
    rc, out = run(world, "--offline", str(offline), capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "not allowed" in out and not (offline.parent / "escape.txt").exists()


def test_an_old_bundle_needs_the_owner_to_accept_it(world, tmp_path, capsys):
    site = world.site(at=utc_now() - days(10))
    site.release(world.remote, world.v1, "0.1.0")
    site.release(world.remote, world.v2, "0.2.0")
    out = tmp_path / "usb"
    out.mkdir()
    git(world.remote, "bundle", "create", str(out / "texzel-ms.bundle"), "--all")
    pack(site.repo.path, out / "texzel-updates.tar")  # `texzel-release bundle` refuses to pack an expired list, so pack it by hand
    world.m["updates"] = {"mirrors": [], "root": str(site.root_file), "channel": "stable"}
    rc, text = run(world, "--offline", str(out), capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "run out of time" in text
    rc, text = run(world, "--offline", str(out), "--accept-stale", capsys=capsys)
    assert rc == 0 and world.head() == world.v2 and "Freshness not checked" in text


def test_a_folder_missing_a_file_is_refused(world, offline, capsys):
    (offline / "texzel-updates.tar").unlink()
    rc, out = run(world, "--offline", str(offline), capsys=capsys)
    assert rc == 1 and "must hold texzel-ms.bundle" in out


def test_a_broken_git_bundle_is_refused(world, offline, capsys):
    (offline / "texzel-ms.bundle").write_bytes(b"not a bundle")
    rc, out = run(world, "--offline", str(offline), capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "git does not accept the bundle" in out


def test_offline_cannot_be_combined_with_unverified(world, offline, capsys):
    rc, out = run(world, "--offline", str(offline), "--unverified", capsys=capsys)
    assert rc == 1 and world.head() == world.v1 and "cannot be used with --unverified" in out


# ------------------------------------------------------------------ the release file
def test_the_release_file_holds_the_commit_and_the_tree_hash(world, tmp_path):
    out = subprocess.run([str(RELEASE_TARGET), world.v2, "0.2.0", str(tmp_path / "out")], env={"REPO": str(world.remote), "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, check=True)
    assert json.loads(Path(out.stdout.strip()).read_text()) == {"commit": world.v2, "tree": git(world.remote, "rev-parse", f"{world.v2}^{{tree}}")}


@pytest.mark.parametrize("args", [["HEAD", "0.2"], ["HEAD", "v0.2.0"], ["nonexistent-rev", "0.2.0"], ["HEAD"]])
def test_the_release_file_tool_refuses_bad_input(world, tmp_path, args):
    r = subprocess.run([str(RELEASE_TARGET), *args, str(tmp_path / "out")] if len(args) == 2 else [str(RELEASE_TARGET), *args],
                       env={"REPO": str(world.remote), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert r.returncode != 0 and not list((tmp_path / "out").glob("*"))

#!/usr/bin/env python3
"""release_check: read the signed release list of the stack. `stack update` runs it before it moves to a new version.

The list is a TUF repository (The Update Framework) written by `texzel-release` (the texzel-updates tool): four signed roles, with version numbers
and expiry dates. This script is its client. It uses `tuf.ngclient`, the reference client of python-tuf, for every signature, version, expiry and
hash check, so it needs python-tuf. `bin/stack install` makes the venv for it (`[updates] venv` in manifest.toml).

* The trusted root is a file you name (`--root`). It never comes from a mirror.
* The mirrors are tried in order. The next one is tried when one is down, stale or wrong.
* One folder of metadata (`--cache`) is kept between runs, so a list that goes back to an older version is refused.
* `--bundle TAR` reads a tar made by `texzel-release bundle` instead of a mirror (a machine with no network).
* `--accept-stale` accepts a list whose timestamp has expired. Every signature, version and hash is still checked. Only freshness is not.

A release of the stack is a target `ms/<channel>/texzel-ms-<version>.json` whose custom fields say part `ms`, and whose file holds
{"commit": "<git commit>", "tree": "<git tree hash of that commit>"}. The commit in the file must equal the commit in the custom fields.

Output: one JSON object on stdout. Exit 0 and {"releases": [...newest first], ...}, or exit 1 and {"error": "...", "rank": 0|1|2}
(0 unreachable, 1 unreadable, 2 a refusal of the signed list).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

CHANNELS = ("stable", "beta")
VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-(beta)\.(\d+))?$")
NAME = re.compile(r"^texzel-ms-(?P<version>.+)\.json$")
HEX = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
MAX_TARGET_BYTES = 64 * 1024
LONG_AGO = datetime(1970, 1, 1, tzinfo=timezone.utc)


class Refusal(Exception):
    """A fault that has a plain words reason. `rank` is how serious: 0 unreachable, 1 unreadable, 2 a refusal of the signed list."""

    def __init__(self, reason: str, rank: int = 0):
        super().__init__(reason)
        self.reason, self.rank = reason, rank


def order(version: str) -> tuple:
    """Sort key: 0.2.0 is newer than 0.2.0-beta.3, which is newer than 0.2.0-beta.2."""
    a, b, c, suffix, n = VERSION.match(version).groups()
    return int(a), int(b), int(c), 0 if suffix else 1, int(n or 0)


def explain(exc: Exception) -> Refusal:
    from tuf.api import exceptions as e

    if isinstance(exc, e.ExpiredMetadataError):
        return Refusal("The signed release list has run out of time, so it may be old. Nothing is offered until a fresh list is published.", 2)
    if isinstance(exc, e.BadVersionNumberError):
        return Refusal("The signed release list went back to an older version. Nothing is offered from it.", 2)
    if isinstance(exc, (e.LengthOrHashMismatchError, e.DownloadLengthMismatchError)):
        return Refusal("A file does not match the signed release list. It may be damaged or changed.", 2)
    if isinstance(exc, e.UnsignedMetadataError):
        return Refusal("The release list is not signed by the keys this stack trusts.", 2)
    if isinstance(exc, e.RepositoryError):
        return Refusal(f"The release list is not valid, so it is not used ({exc}).", 2)
    if isinstance(exc, e.SlowRetrievalError):
        return Refusal("The release server did not answer in time.", 0)
    if isinstance(exc, e.DownloadHTTPError):
        return Refusal("The release server does not have what was asked for." if exc.status_code == 404 else "The release server answered with an error.", 0)
    if isinstance(exc, e.DownloadError):
        return Refusal("Could not reach the release server.", 0)
    return Refusal(f"The release server sent an answer that cannot be read ({exc}).", 1)


def file_fetcher():
    """A tuf fetcher for `file://` addresses: a folder or an unpacked bundle, with no web server."""
    from tuf.api.exceptions import DownloadHTTPError
    from tuf.ngclient import FetcherInterface

    class FileFetcher(FetcherInterface):
        def _fetch(self, url: str) -> Iterator[bytes]:
            path = Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path))
            try:
                handle = open(path, "rb")
            except OSError as exc:
                raise DownloadHTTPError(f"{url} not found", 404) from exc
            with handle:
                while chunk := handle.read(1 << 16):
                    yield chunk

    return FileFetcher()


def make_updater(mirror: str, root: bytes, cache: Path, *, stale: bool = False):
    """A client for one mirror (an address, or a folder). The root file is the start of trust every time. The metadata folder in `cache` is kept."""
    from tuf.ngclient import Updater

    if "://" in mirror and not mirror.startswith("file://"):
        base, fetcher = mirror.rstrip("/"), None
    else:
        base, fetcher = Path(urllib.request.url2pathname(urllib.parse.urlparse(mirror).path) if mirror.startswith("file://") else mirror).resolve().as_uri(), file_fetcher()
    metadata = cache / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    updater = Updater(metadata_dir=str(metadata), metadata_base_url=f"{base}/metadata/", target_dir=str(cache / "targets"),
                      target_base_url=f"{base}/targets/", fetcher=fetcher, bootstrap=root)
    if stale:
        # python-tuf has no switch for "the list is old": it compares every expiry with `reference_time`, which it sets to now. Setting it to the
        # past waives freshness and nothing else (signatures, thresholds, version numbers, lengths and hashes are checked as before).
        updater._trusted_set.reference_time = LONG_AGO  # noqa: SLF001
    return updater


def read_release(updater, path: str, info, scratch: Path) -> dict | None:
    """One release of the stack, or None when it is not one (its fields or its file are not in order)."""
    body = (info.custom or {}).get("texzel")
    if not isinstance(body, dict) or body.get("part") != "ms":
        return None
    folder, _, name = path.rpartition("/")
    channel, hit = folder.removeprefix("ms/"), NAME.match(name)
    version = str(body.get("version", ""))
    if not hit or folder != f"ms/{channel}" or channel not in CHANNELS or body.get("channel") != channel or not VERSION.match(version):
        return None
    if (VERSION.match(version).group(4) or "stable") != channel or hit.group("version") != version:
        return None
    if info.length > MAX_TARGET_BYTES:
        return None
    dest = scratch / f"{len(list(scratch.iterdir()))}.json"
    updater.download_target(info, filepath=str(dest))  # the length and hash are checked on the way
    try:
        content = json.loads(dest.read_text())
    except ValueError:
        return None
    if not isinstance(content, dict):
        return None
    commit = str(body.get("commit", ""))
    if not (HEX.match(commit) and content.get("commit") == commit and HEX.match(str(content.get("tree", "")))):
        return None
    requires = body.get("requires")
    return {"version": version, "channel": channel, "commit": commit, "tree": content["tree"], "released": str(body.get("released") or ""),
            "security": body.get("security") is True, "requires": requires if isinstance(requires, dict) else {}, "notes": str(body.get("notes") or ""),
            "path": path}


def look(mirror: str, root: bytes, cache: Path, channel: str, stale: bool) -> dict:
    from tuf.api.metadata import Metadata

    allowed = {"stable"} if channel != "beta" else {"stable", "beta"}
    updater = make_updater(mirror, root, cache, stale=stale)
    updater.refresh()
    listed = Metadata.from_file(str(cache / "metadata" / "targets.json")).signed.targets
    found, skipped = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for path in sorted(listed):
            folder = path.rpartition("/")[0]
            if not path.startswith("ms/") or folder.removeprefix("ms/") not in allowed:
                continue
            info = updater.get_targetinfo(path)
            if info is None:
                raise Refusal("The signed release list is not consistent.", 2)
            release = read_release(updater, path, info, Path(tmp))
            (found if release else skipped).append(release or path)
    found.sort(key=lambda r: order(r["version"]), reverse=True)
    root_version = Metadata.from_file(str(cache / "metadata" / "root.json")).signed.version
    return {"releases": found, "skipped": skipped, "root_version": root_version, "mirror": mirror, "stale": stale, "channel": channel}


def run(mirrors: list[str], root: bytes, cache: Path, channel: str, stale: bool) -> dict:
    """The first mirror that gives a list that can be trusted wins. When none does, the most serious reason is raised."""
    from tuf.api.exceptions import ExpiredMetadataError

    worst: Refusal | None = None
    for mirror in mirrors:
        try:
            try:
                out = look(mirror, root, cache, channel, False)
            except ExpiredMetadataError:
                if not stale:
                    raise
                out = look(mirror, root, cache, channel, True)  # freshness waived, and the caller says so
            return out
        except Refusal as exc:
            err = exc
        except Exception as exc:  # noqa: BLE001  every fault of one mirror is that mirror's: the next one may be fine
            err = explain(exc)
        if worst is None or err.rank > worst.rank:
            worst = err
    raise worst or Refusal("No mirror is set. Add one under [updates] mirrors in stack.local.toml, or use --offline.", 0)


def unpack_bundle(tar_path: Path, into: Path) -> None:
    """Unpack a tar made by `texzel-release bundle`. Only plain files under metadata/ and targets/ (and bundle.json) are taken."""
    try:
        with tarfile.open(tar_path) as tar:
            for member in tar.getmembers():
                parts = Path(member.name).parts
                ok = member.isfile() and parts and not Path(member.name).is_absolute() and ".." not in parts and (parts[0] in ("metadata", "targets") or member.name == "bundle.json")
                if not ok:
                    raise Refusal(f"The bundle holds an entry that is not allowed: {member.name}.", 2)
                dest = into / member.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(tar.extractfile(member).read())  # type: ignore[union-attr]
    except (tarfile.TarError, OSError) as exc:
        raise Refusal(f"The bundle {tar_path} cannot be read ({exc}).", 1) from exc


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mirror", action="append", default=[], help="an address or a folder of the signed list, in the order to try")
    ap.add_argument("--bundle", help="a tar made by `texzel-release bundle`, read instead of the mirrors")
    ap.add_argument("--root", required=True, help="the trusted root.json")
    ap.add_argument("--cache", required=True, help="the folder that keeps the metadata between runs")
    ap.add_argument("--channel", default="stable", choices=CHANNELS)
    ap.add_argument("--accept-stale", action="store_true")
    args = ap.parse_args(argv)
    try:
        import tuf  # noqa: F401
    except ImportError:
        print(json.dumps({"error": f"python-tuf is not installed for {sys.executable}. Run: bin/stack install", "rank": 1}))
        return 1
    try:
        root = Path(args.root).read_bytes()
    except OSError as exc:
        print(json.dumps({"error": f"The trusted root {args.root} cannot be read ({exc}).", "rank": 1}))
        return 1
    try:
        if args.bundle:
            with tempfile.TemporaryDirectory() as tmp:
                unpack_bundle(Path(args.bundle), Path(tmp))
                out = run([tmp], root, Path(args.cache), args.channel, args.accept_stale)
        else:
            out = run(args.mirror, root, Path(args.cache), args.channel, args.accept_stale)
    except Refusal as exc:
        print(json.dumps({"error": exc.reason, "rank": exc.rank}))
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

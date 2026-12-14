"""A stand in release server for the tests: a real signed TUF repository made by the real release tool (texzel-updates), served over local HTTP.

Every key is made fresh in memory for the test. No real key is read or written. The clock is a parameter, so a test builds a repository as it was
10 days ago (an expired timestamp) with no waiting. Needs python-tuf and texzel-updates, which the test file asks for with importorskip."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tarfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from securesystemslib.signer import CryptoSigner
from texzel_updates.config import Expiry
from texzel_updates.custom import TargetSpec
from texzel_updates.repo import Repository

ROOT = Path(__file__).resolve().parent.parent
RELEASE_TARGET = ROOT / "tools" / "release_target.sh"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def days(n: float) -> timedelta:
    return timedelta(days=n)


@dataclass
class Keys:
    root_a: CryptoSigner = field(default_factory=CryptoSigner.generate_ed25519)
    root_b: CryptoSigner = field(default_factory=CryptoSigner.generate_ed25519)
    root_c: CryptoSigner = field(default_factory=CryptoSigner.generate_ed25519)
    targets: CryptoSigner = field(default_factory=CryptoSigner.generate_ed25519)
    spare: CryptoSigner = field(default_factory=CryptoSigner.generate_ed25519)
    online: CryptoSigner = field(default_factory=CryptoSigner.generate_ed25519)


class Server:
    """Serves a folder over local HTTP. `down` makes it answer 503. `replace` serves other bytes for a path. `hits` lists the requests."""

    def __init__(self, folder: Path):
        self.folder, self.down, self.replace, self.hits = Path(folder), False, {}, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.hits.append(self.path)
                file = outer.folder / self.path.lstrip("/")
                if outer.down:
                    self.send_response(503)
                    self.end_headers()
                    return
                if self.path in outer.replace:
                    body = outer.replace[self.path]
                elif file.is_file():
                    body = file.read_bytes()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class Site:
    """`Site(tmp_path)` makes a repository of plan section 6.1 (root 2 of 3, targets with a spare, one online key) and serves it."""

    def __init__(self, folder: Path, *, at: datetime | None = None):
        self.folder, self.keys = Path(folder), Keys()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.now = at or utc_now()
        self.repo = Repository(self.folder / "repo", Expiry())
        self.repo.init(
            root_keys=[self.keys.root_a.public_key, self.keys.root_b.public_key, self.keys.root_c.public_key], root_threshold=2,
            targets_keys=[self.keys.targets.public_key, self.keys.spare.public_key], online_key=self.keys.online.public_key,
            signers=[self.keys.root_a, self.keys.root_b, self.keys.targets, self.keys.online], now=self.now,
        )
        self.root_file = self.folder / "root.json"
        shutil.copyfile(self.repo.metadata_dir / "1.root.json", self.root_file)
        self.server = Server(self.repo.path)
        self.url = self.server.url
        self.refresh()

    def close(self) -> None:
        self.server.close()

    def refresh(self, at: datetime | None = None) -> None:
        """Sign the snapshot and the timestamp again, as the daily timer does."""
        self.repo.refresh([self.keys.online], at or self.now)

    def release(self, git_repo: Path, rev: str, version: str, *, channel: str = "stable", tree: str | None = None, at: datetime | None = None,
                refresh: bool = True) -> str:
        """List a release of the stack in the signed list. The file comes from tools/release_target.sh (`tree` overrides the tree hash it wrote).
        Returns the commit."""
        stage = self.folder / "stage"
        stage.mkdir(exist_ok=True)
        out = subprocess.run([str(RELEASE_TARGET), rev, version, str(stage)], env={**os.environ, "REPO": str(git_repo)}, capture_output=True, text=True, check=True)
        file = Path(out.stdout.strip())
        content = json.loads(file.read_text())
        if tree:
            content["tree"] = tree
            file.write_text(json.dumps(content))
        spec = TargetSpec(part="ms", version=version, channel=channel, commit=content["commit"], notes=f"{self.url}/rel/v{version}", released=(at or self.now).date().isoformat())
        self.repo.stage(spec, file)
        self.repo.add_target(spec, file, target_base_url=f"{self.url}/targets", signers=[self.keys.targets], now=at or self.now)
        if refresh:
            self.refresh(at)
        return content["commit"]

    def copy_to(self, dest: Path) -> Path:
        """A frozen copy of the repository as it is now (to serve later as an old list)."""
        shutil.copytree(self.repo.path, dest)
        return dest

    def target_url_path(self, version: str) -> str:
        """The path under the server of the hashed file of a release (for `Server.replace`)."""
        found = sorted((self.repo.targets_dir / "ms").rglob(f"*.texzel-ms-{version}.json"))
        return "/targets/" + found[-1].relative_to(self.repo.targets_dir).as_posix()


def pack(repo_dir: Path, out: Path, *, change: dict[str, bytes] | None = None, extra: dict[str, bytes] | None = None) -> Path:
    """Tar a repository folder like `texzel-release bundle` does (metadata/, targets/, bundle.json), but with no freshness check, so a test can
    pack an old list. `change` replaces the bytes of a member, `extra` adds a member."""
    change, extra = change or {}, extra or {}
    with tarfile.open(out, "w") as tar:
        for sub in ("metadata", "targets"):
            for f in sorted((repo_dir / sub).rglob("*")):
                if f.is_file():
                    arc = f.relative_to(repo_dir).as_posix()
                    if arc in change:
                        add_bytes(tar, arc, change[arc])
                    else:
                        tar.add(f, arcname=arc, recursive=False)
        for name, blob in extra.items():
            add_bytes(tar, name, blob)
    return out


def add_bytes(tar: tarfile.TarFile, name: str, blob: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(blob)
    tar.addfile(info, io.BytesIO(blob))

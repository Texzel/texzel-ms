#!/usr/bin/env python3
"""The small certificate authority for the box link (Texzel server to the speech box, WP-SEC7).

It makes three things with the openssl command, on the laptop or on the box:

  * the CA itself (ECDSA P-256, 10 years);
  * the box's server certificate (the names and addresses clients use, give the LAN address with --san; 127.0.0.1 is always added);
  * one client certificate for each caller (the Texzel server, the laptop).

Keys never go into a Git repository. The default folder is ~/.local/share/texzel-box-ca (mode 700), every private key is mode 600.

    python3 scripts/mtls-ca.py init
    python3 scripts/mtls-ca.py server --name box --san 10.0.0.5
    python3 scripts/mtls-ca.py client texzel-server
    python3 scripts/mtls-ca.py client laptop
    python3 scripts/mtls-ca.py status

Layout under the folder:
    ca.key  ca.pem            the CA (keep ca.key off the box)
    server/server.key  server/server.pem  server/ca.pem          copy these three to the box (README, "Box link")
    clients/<name>/client.key  client.pem  ca.pem                copy these to the caller

`init` and the issue commands refuse to overwrite a file unless you pass --force. Nothing here talks to a network.
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_DIR = Path(os.environ.get("TEXZEL_BOX_CA_DIR", "~/.local/share/texzel-box-ca")).expanduser()
CA_DAYS = 3650
LEAF_DAYS = 365
CA_SUBJECT = "/O=Texzel/CN=Texzel box link CA"


def openssl(*args: str) -> str:
    r = subprocess.run(["openssl", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"openssl {' '.join(args[:2])} failed: {r.stderr.strip()[:300]}")
    return r.stdout


def make_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def guard(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise SystemExit(f"{path} exists. Use --force to replace it.")


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(path, 0o600)


def new_key(path: Path) -> None:
    write_private(path, openssl("ecparam", "-name", "prime256v1", "-genkey", "-noout"))


def san_line(names: list[str]) -> str:
    out = []
    for n in names:
        try:
            ipaddress.ip_address(n)
            out.append(f"IP:{n}")
        except ValueError:
            out.append(f"DNS:{n}")
    return ",".join(out)


def init(ca_dir: Path, force: bool) -> None:
    make_dir(ca_dir)
    key, pem = ca_dir / "ca.key", ca_dir / "ca.pem"
    guard(key, force)
    guard(pem, force)
    new_key(key)
    openssl("req", "-x509", "-new", "-key", str(key), "-sha256", "-days", str(CA_DAYS), "-subj", CA_SUBJECT,
            "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            "-addext", "subjectKeyIdentifier=hash", "-out", str(pem))
    print(f"CA made: {pem}\nKeep {key} off the box.")


def sign(ca_dir: Path, key: Path, out_pem: Path, subject: str, ext: str) -> None:
    ca_key, ca_pem = ca_dir / "ca.key", ca_dir / "ca.pem"
    if not ca_key.exists():
        raise SystemExit(f"No CA yet. Run: python3 {sys.argv[0]} init")
    with tempfile.TemporaryDirectory() as t:
        csr, extf = Path(t) / "x.csr", Path(t) / "x.ext"
        extf.write_text(ext + "\n")
        openssl("req", "-new", "-key", str(key), "-subj", subject, "-out", str(csr))
        openssl("x509", "-req", "-in", str(csr), "-CA", str(ca_pem), "-CAkey", str(ca_key), "-CAcreateserial",
                "-CAserial", str(Path(t) / "ca.srl"), "-days", str(LEAF_DAYS), "-sha256", "-extfile", str(extf), "-out", str(out_pem))


def issue_server(ca_dir: Path, name: str, sans: list[str], force: bool) -> Path:
    out = ca_dir / "server"
    make_dir(out)
    guard(out / "server.key", force)
    guard(out / "server.pem", force)
    new_key(out / "server.key")
    ext = "\n".join([
        "basicConstraints=critical,CA:FALSE",
        "keyUsage=critical,digitalSignature",
        "extendedKeyUsage=serverAuth",
        "subjectAltName=" + san_line(sans),
        "subjectKeyIdentifier=hash",
        "authorityKeyIdentifier=keyid",
    ])
    sign(ca_dir, out / "server.key", out / "server.pem", f"/O=Texzel/CN={name}", ext)
    shutil.copyfile(ca_dir / "ca.pem", out / "ca.pem")
    print(f"Server certificate: {out / 'server.pem'} ({san_line(sans)})")
    return out


def issue_client(ca_dir: Path, name: str, force: bool) -> Path:
    if not name.replace("-", "").replace("_", "").isalnum():
        raise SystemExit("A client name holds letters, digits, - and _ only.")
    out = ca_dir / "clients" / name
    make_dir(ca_dir / "clients")
    make_dir(out)
    guard(out / "client.key", force)
    guard(out / "client.pem", force)
    new_key(out / "client.key")
    ext = "\n".join([
        "basicConstraints=critical,CA:FALSE",
        "keyUsage=critical,digitalSignature",
        "extendedKeyUsage=clientAuth",
        "subjectKeyIdentifier=hash",
        "authorityKeyIdentifier=keyid",
    ])
    sign(ca_dir, out / "client.key", out / "client.pem", f"/O=Texzel/CN={name}", ext)
    shutil.copyfile(ca_dir / "ca.pem", out / "ca.pem")
    print(f"Client certificate: {out / 'client.pem'}")
    return out


def status(ca_dir: Path) -> int:
    bad = 0
    if not ca_dir.exists():
        print(f"No CA folder at {ca_dir}")
        return 1
    mode = ca_dir.stat().st_mode & 0o777
    print(f"{'ok  ' if mode == 0o700 else 'FAIL'} folder {ca_dir} mode {mode:o}")
    bad += mode != 0o700
    for key in sorted(ca_dir.rglob("*.key")):
        m = key.stat().st_mode & 0o777
        print(f"{'ok  ' if m == 0o600 else 'FAIL'} {key.relative_to(ca_dir)} mode {m:o}")
        bad += m != 0o600
    for pem in sorted(ca_dir.rglob("*.pem")):
        end = openssl("x509", "-in", str(pem), "-noout", "-enddate", "-subject").strip().replace("\n", "  ")
        print(f"     {pem.relative_to(ca_dir)}: {end}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help=f"the CA folder (default {DEFAULT_DIR})")
    ap.add_argument("--force", action="store_true", help="replace files that exist")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    s = sub.add_parser("server")
    s.add_argument("--name", default="box")
    s.add_argument("--san", action="append", help="a name or an IP address (repeat), at least the address clients use; 127.0.0.1 is always added")
    c = sub.add_parser("client")
    c.add_argument("name")
    sub.add_parser("status")
    a = ap.parse_args()
    d = a.dir.expanduser()
    if a.cmd == "init":
        init(d, a.force)
    elif a.cmd == "server":
        if not a.san:
            ap.error("server needs --san with the address clients use, e.g. --san 10.0.0.5")
        issue_server(d, a.name, list(dict.fromkeys([*a.san, "127.0.0.1"])), a.force)
    elif a.cmd == "client":
        issue_client(d, a.name, a.force)
    else:
        return status(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())

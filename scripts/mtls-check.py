#!/usr/bin/env python3
"""Checks for the box link (WP-SEC7). Read only. Nothing here changes the box.

    python3 scripts/mtls-check.py dry-run [--certs DIR] [--san 10.0.0.5]
        Before the cut over. Works offline, on the laptop. It checks the certificate files and their modes, the chain,
        the names (127.0.0.1 and every --san), the expiry, the Caddyfile and compose file, and runs a real mutual TLS handshake against a throwaway
        server on 127.0.0.1 (a client without a certificate must fail, a client with one must pass).

    python3 scripts/mtls-check.py verify --url https://10.0.0.5:8443 --ca ca.pem --cert client.pem --key client.key
                                         [--plain http://10.0.0.5:8090] [--ssh user@10.0.0.5]
        After the cut over (acceptance criterion 17). A call with no client certificate must get a TLS error, a call with one
        must reach llama-swap (/health), plain :8090 on the LAN address must be closed, and with --ssh the box's `ss -ltn`
        must show 8090 on 127.0.0.1 only.

Exit 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import http.client
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
FRONT = ROOT / "services" / "mtls-front"
DEFAULT_CERTS = Path(os.environ.get("TEXZEL_BOX_CA_DIR", "~/.local/share/texzel-box-ca")).expanduser()

fails: list[str] = []


def report(ok: bool, what: str, why: str = "") -> bool:
    print(f"{'ok  ' if ok else 'FAIL'} {what}" + (f"  ({why})" if why else ""))
    if not ok:
        fails.append(what)
    return ok


def openssl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["openssl", *args], capture_output=True, text=True)


def mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


# ---------------------------------------------------------------- dry run
def check_files(certs: Path) -> dict[str, Path] | None:
    server, client = certs / "server", certs / "clients"
    want = {"ca": server / "ca.pem", "cert": server / "server.pem", "key": server / "server.key"}
    missing = [str(p) for p in want.values() if not p.exists()]
    if not report(not missing, "server files exist", ", ".join(missing)):
        return None
    clients = sorted(p for p in client.glob("*/client.pem")) if client.exists() else []
    report(bool(clients), "at least one client certificate exists", f"{len(clients)} found")
    for k in [want["key"], *client.glob("*/client.key"), certs / "ca.key"]:
        if k.exists():
            report(mode(k) == 0o600, f"{k.relative_to(certs)} is mode 600", f"mode {mode(k):o}")
    report(mode(certs) == 0o700, "CA folder is mode 700", f"mode {mode(certs):o}")
    inside_repo = any((p / ".git").exists() for p in [certs, *certs.parents])
    report(not inside_repo, "keys are outside every Git repository")
    want["clients"] = clients  # type: ignore[assignment]
    return want


def check_chain(f: dict, sans: list[str] = ()) -> None:
    ca, cert, key = f["ca"], f["cert"], f["key"]
    r = openssl("verify", "-CAfile", str(ca), "-purpose", "sslserver", str(cert))
    report(r.returncode == 0 and "OK" in r.stdout, "server certificate chains to the CA and may serve TLS", r.stderr.strip()[:120] or r.stdout.strip()[:120])
    pub_cert = openssl("x509", "-in", str(cert), "-noout", "-pubkey").stdout
    pub_key = openssl("pkey", "-in", str(key), "-pubout").stdout
    report(bool(pub_cert) and pub_cert == pub_key, "server key matches the server certificate")
    txt = openssl("x509", "-in", str(cert), "-noout", "-ext", "subjectAltName,extendedKeyUsage").stdout
    for ip in ["127.0.0.1", *sans]:
        report(f"IP Address:{ip}" in txt or f"DNS:{ip}" in txt, f"server certificate names {ip}")
    report("TLS Web Server Authentication" in txt, "server certificate has the serverAuth purpose")
    soon = openssl("x509", "-in", str(cert), "-noout", "-checkend", str(30 * 86400)).returncode == 0
    report(soon, "server certificate is valid for 30 more days")
    for c in f["clients"]:
        r = openssl("verify", "-CAfile", str(ca), "-purpose", "sslclient", str(c))
        report(r.returncode == 0, f"{c.parent.name} chains to the CA and may be a client", r.stderr.strip()[:120])
        ok = openssl("x509", "-in", str(c), "-noout", "-checkend", str(30 * 86400)).returncode == 0
        report(ok, f"{c.parent.name} certificate is valid for 30 more days")


def check_config_files(certs: Path) -> None:
    cf = (FRONT / "Caddyfile").read_text() if (FRONT / "Caddyfile").exists() else ""
    report("require_and_verify" in cf, "Caddyfile requires a verified client certificate")
    report(re.search(r"protocols\s+tls1\.3\s+tls1\.3", cf) is not None, "Caddyfile allows TLS 1.3 only")
    report("reverse_proxy 127.0.0.1:8090" in cf, "Caddyfile proxies to 127.0.0.1:8090")
    report(re.search(r"^\s*log\b", cf, re.M) is None, "Caddyfile has no access log (the box keeps no record of calls)")
    comp = (FRONT / "compose.yml").read_text() if (FRONT / "compose.yml").exists() else ""
    report("network_mode: host" in comp and "cap_drop: [ALL]" in comp and "read_only: true" in comp, "compose file: host network, no capabilities, read only")
    report(re.search(r"image:\s*caddy:\d+\.\d+\.\d+\s*$", comp, re.M) is not None, "compose file pins the Caddy image to an exact version")
    if shutil.which("docker"):
        with tempfile.TemporaryDirectory() as t:
            env = {**os.environ, "MTLS_DIR": t}
            r = subprocess.run(["docker", "compose", "-f", str(FRONT / "compose.yml"), "config", "-q"], capture_output=True, text=True, env=env)
            report(r.returncode == 0, "docker compose config accepts the compose file", r.stderr.strip()[:150])
        image = re.search(r"image:\s*(\S+)", comp).group(1)  # type: ignore[union-attr]
        have = subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0
        if have:
            r = subprocess.run(["docker", "run", "--rm", "-v", f"{FRONT / 'Caddyfile'}:/etc/caddy/Caddyfile:ro", "-v", f"{certs / 'server'}:/certs:ro", image, "caddy", "validate", "--config", "/etc/caddy/Caddyfile"],
                               capture_output=True, text=True)
            report(r.returncode == 0, f"{image} validates the Caddyfile", "" if r.returncode == 0 else r.stderr.strip()[-150:])
        else:
            print(f"skip caddy validate: {image} is not pulled on this machine (run `docker pull {image}` first to include it)")
    else:
        print("skip docker checks: docker is not installed here")


def handshake(f: dict) -> None:
    """A throwaway TLS 1.3 server on 127.0.0.1 with the same settings as the Caddyfile (client certificate required)."""
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    srv_ctx.load_cert_chain(str(f["cert"]), str(f["key"]))
    srv_ctx.verify_mode = ssl.CERT_REQUIRED
    srv_ctx.load_verify_locations(str(f["ca"]))
    lsock = socket.socket()
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(4)
    port = lsock.getsockname()[1]
    stop = threading.Event()

    def serve() -> None:
        lsock.settimeout(0.2)
        while not stop.is_set():
            try:
                raw, _ = lsock.accept()
            except (socket.timeout, OSError):
                continue
            try:
                with srv_ctx.wrap_socket(raw, server_side=True) as s:
                    s.recv(16)
                    s.sendall(b"pong")
            except (ssl.SSLError, OSError):
                pass

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    try:
        def call(cert: Path | None, key: Path | None) -> tuple[bool, str]:
            ctx = ssl.create_default_context(cafile=str(f["ca"]))
            ctx.minimum_version = ssl.TLSVersion.TLSv1_3
            if cert:
                ctx.load_cert_chain(str(cert), str(key))
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=5) as raw, ctx.wrap_socket(raw, server_hostname="127.0.0.1") as s:
                    s.sendall(b"ping")
                    return s.recv(16) == b"pong", s.version() or ""
            except (ssl.SSLError, OSError) as e:
                return False, type(e).__name__
        ok, why = call(None, None)
        report(not ok, "handshake without a client certificate is refused", why)
        for c in f["clients"]:
            ok, ver = call(c, c.with_name("client.key"))
            report(ok and ver == "TLSv1.3", f"handshake with {c.parent.name} passes on TLS 1.3", ver)
    finally:
        stop.set()
        t.join(2)
        lsock.close()


def dry_run(certs: Path, sans: list[str] = ()) -> None:
    f = check_files(certs)
    if f:
        check_chain(f, sans)
        handshake(f)
    check_config_files(certs)


# ---------------------------------------------------------------- verify (after the cut over)
def ctx_for(ca: Path, cert: Path | None, key: Path | None) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=str(ca))
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    if cert:
        ctx.load_cert_chain(str(cert), str(key))
    return ctx


def get(url: str, ctx: ssl.SSLContext | None, path: str = "/health") -> tuple[int, str]:
    u = urlsplit(url)
    conn = (http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=10, context=ctx) if u.scheme == "https"
            else http.client.HTTPConnection(u.hostname, u.port or 80, timeout=5))
    try:
        conn.request("GET", path)
        r = conn.getresponse()
        return r.status, r.read(200).decode("utf-8", "replace")
    finally:
        conn.close()


def verify(a: argparse.Namespace) -> None:
    try:
        status, _ = get(a.url, ctx_for(a.ca, None, None))
        report(False, "a call with no client certificate gets a TLS error", f"it got HTTP {status}")
    except (ssl.SSLError, ConnectionError, OSError) as e:
        report(True, "a call with no client certificate gets a TLS error", type(e).__name__)
    try:
        status, body = get(a.url, ctx_for(a.ca, a.cert, a.key))
        report(status == 200, "a call with the client certificate reaches llama-swap /health", f"HTTP {status} {body[:60]!r}")
    except (ssl.SSLError, OSError) as e:
        report(False, "a call with the client certificate reaches llama-swap /health", f"{type(e).__name__}: {e}")
    if a.plain:
        try:
            status, _ = get(a.plain, None)
            report(False, f"plain {a.plain} is closed to the LAN", f"it answered HTTP {status}")
        except OSError as e:
            report(True, f"plain {a.plain} is closed to the LAN", type(e).__name__)
    if a.ssh:
        r = subprocess.run(["ssh", a.ssh, "bash -c 'ss -ltn'"], capture_output=True, text=True, timeout=30)
        rows = [ln for ln in r.stdout.splitlines() if re.search(r"[:\]]8090\s", ln)]
        loop_only = bool(rows) and all(re.search(r"\s(127\.0\.0\.1|\[::1\]):8090\s", ln) for ln in rows)
        report(r.returncode == 0 and loop_only, "ss -ltn on the box shows 8090 on 127.0.0.1 only", " | ".join(x.split()[3] for x in rows if len(x.split()) > 3))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dry-run")
    d.add_argument("--certs", type=Path, default=DEFAULT_CERTS)
    d.add_argument("--san", action="append", default=[], help="an address the server certificate must name (repeat)")
    v = sub.add_parser("verify")
    v.add_argument("--url", required=True)
    v.add_argument("--ca", type=Path, required=True)
    v.add_argument("--cert", type=Path, required=True)
    v.add_argument("--key", type=Path, required=True)
    v.add_argument("--plain", help="the old plain address that must now be closed, e.g. http://10.0.0.5:8090")
    v.add_argument("--ssh", help="user@host: read `ss -ltn` on the box")
    a = ap.parse_args()
    if a.cmd == "dry-run":
        dry_run(a.certs.expanduser(), a.san)
    else:
        verify(a)
    print("\nAll checks passed." if not fails else f"\n{len(fails)} check(s) failed.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

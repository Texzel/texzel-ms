"""WP-SEC7: the box link CA, and the dry-run check.

Run: python3 -I tests/test_mtls.py
Needs the openssl command. Every key is made in a temporary folder. Nothing touches a network except 127.0.0.1.
"""
import importlib.util
import os
import ssl
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ca = load("scripts/mtls-ca.py", "mtls_ca")
chk = load("scripts/mtls-check.py", "mtls_check")


class CaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "ca"
        ca.init(cls.dir, False)
        ca.issue_server(cls.dir, "box", ["10.0.0.5", "127.0.0.1"], False)
        ca.issue_client(cls.dir, "texzel-server", False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_private_keys_are_mode_600_and_the_folder_700(self):
        for k in self.dir.rglob("*.key"):
            self.assertEqual(k.stat().st_mode & 0o777, 0o600, k)
        self.assertEqual(self.dir.stat().st_mode & 0o777, 0o700)

    def test_it_refuses_to_overwrite_without_force(self):
        with self.assertRaises(SystemExit):
            ca.init(self.dir, False)

    def test_a_bad_client_name_is_refused(self):
        with self.assertRaises(SystemExit):
            ca.issue_client(self.dir, "../x", False)

    def test_status_passes(self):
        self.assertEqual(ca.status(self.dir), 0)

    def test_the_check_script_accepts_these_files(self):
        chk.fails.clear()
        f = chk.check_files(self.dir)
        self.assertIsNotNone(f)
        chk.check_chain(f)
        chk.handshake(f)
        self.assertEqual([x for x in chk.fails if "Git repository" not in x], [])

    def test_a_client_from_another_ca_is_refused_by_the_handshake(self):
        with tempfile.TemporaryDirectory() as other:
            od = Path(other) / "ca"
            ca.init(od, False)
            ca.issue_client(od, "intruder", False)
            f = chk.check_files(self.dir)
            f = {**f, "clients": [od / "clients" / "intruder" / "client.pem"]}
            chk.fails.clear()
            chk.handshake(f)
            self.assertTrue(any("intruder" in x for x in chk.fails))
            chk.fails.clear()


class FrontFiles(unittest.TestCase):
    def test_caddyfile_and_compose_pass_the_static_checks(self):
        chk.fails.clear()
        chk.check_config_files(Path(os.environ.get("TEXZEL_BOX_CA_DIR", "/nonexistent")))
        self.assertEqual([x for x in chk.fails if x.startswith(("Caddyfile", "compose file"))], [])
        chk.fails.clear()


if __name__ == "__main__":
    unittest.main()

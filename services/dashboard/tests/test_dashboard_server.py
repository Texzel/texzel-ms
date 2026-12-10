"""The HTTP server and the controls: refused when off, token checked, only the fixed action table, always through bin/stack."""

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import dash_collectors as dc  # noqa: E402
import dash_controls as ctl  # noqa: E402
import dash_fakes as fk  # noqa: E402
import dashboard  # noqa: E402


@pytest.fixture
def served(tmp_path):
    sw = fk.FakeSwap()
    made = []

    def start(controls=False, token="s3cret"):
        cfg = fk.make_config(tmp_path, sw.url, controls=controls, token=token if controls else "")
        server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(cfg, dashboard.Snapshots(cfg), quiet=True))
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        made.append(server)
        return cfg, f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for s in made:
        s.shutdown()
        s.server_close()
    sw.close()


def call(url, data=None, token=None, method=None):
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["X-Dashboard-Token"] = token
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_page_state_and_health_are_served(served):
    cfg, base = served()
    code, body, h = call(base + "/")
    assert code == 200 and b"Stack dashboard" in body and "default-src 'self'" in h["Content-Security-Policy"]
    assert call(base + "/app.js")[0] == 200 and call(base + "/app.css")[0] == 200
    code, body, _ = call(base + "/api/state")
    state = json.loads(body)
    assert code == 200 and set(state["tabs"]) == set(dc.TABS) and state["controls"] == {"enabled": False, "actions": []}
    assert json.loads(call(base + "/health")[1])["status"] == "ok"
    assert call(base + "/../../etc/passwd")[0] == 404 and call(base + "/static/app.js")[0] == 404
    for weight in (400, 500, 700):
        code, body, h = call(base + f"/fonts/jetbrains-mono-{weight}.woff2")
        assert code == 200 and h["Content-Type"] == "font/woff2" and body[:4] == b"wOF2"
    assert (HERE.parent / "static" / "fonts" / "jetbrains-mono-OFL.txt").is_file()   # the licence travels with the font


def test_a_tab_names_the_parts_read_in_depth_and_unknown_names_are_dropped(tmp_path, monkeypatch):
    cfg = fk.make_config(tmp_path, "http://127.0.0.1:9")
    seen = []
    monkeypatch.setattr(dc, "snapshot", lambda c, deep: seen.append(deep) or {"tabs": {}})
    snaps = dashboard.Snapshots(cfg)
    snaps.get("router,leases,nope")
    snaps.get("leases,router")   # same parts in another order: served from the cache
    snaps.get("")
    assert seen == [{"router", "leases"}, set()]


def test_controls_refuse_when_off_even_with_a_token(served):
    cfg, base = served(controls=False)
    for token in (None, "s3cret", ""):
        code, body, _ = call(base + "/api/control", {"action": "restart:llama-swap"}, token=token)
        assert code == 403 and "controls are off" in json.loads(body)["error"]


def test_controls_need_the_token(served, monkeypatch):
    ran = []
    monkeypatch.setattr(ctl, "run", lambda cfg, a: ran.append(a) or {"ok": True, "code": 0, "output": ""})
    cfg, base = served(controls=True)
    assert call(base + "/api/control", {"action": "restart:asr-preload"})[0] == 403
    assert call(base + "/api/control", {"action": "restart:asr-preload"}, token="wrong")[0] == 403
    assert ran == []
    assert call(base + "/api/control", {"action": "restart:asr-preload"}, token="s3cret")[0] == 200 and ran == ["restart:asr-preload"]


def test_controls_reject_bad_bodies(served):
    cfg, base = served(controls=True)
    assert call(base + "/api/control", {"nothing": 1}, token="s3cret")[0] == 400
    assert call(base + "/api/control", {"action": "rm -rf /"}, token="s3cret")[0] == 400
    assert call(base + "/api/control", {"action": "restart:../../bin/sh"}, token="s3cret")[0] == 400


def test_state_lists_the_actions_only_when_controls_are_on(served):
    cfg, base = served(controls=True)
    ids = [a["id"] for a in json.loads(call(base + "/api/state")[1])["controls"]["actions"]]
    assert "restart:llama-swap" in ids and "restart:asr-preload" in ids
    assert "restart:dashboard" not in ids and "restart:status-check" not in ids and "restart:router" not in ids   # itself, timers and llama-swap's models


class Recorder:
    def __init__(self, code=0, out="done"):
        self.calls, self.code, self.out = [], code, out

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        return type("R", (), {"returncode": self.code, "stdout": self.out, "stderr": ""})()


def test_restart_goes_through_bin_stack_without_force(tmp_path):
    cfg = fk.make_config(tmp_path, "http://127.0.0.1:1")
    rec = Recorder(out="restarted: llama-swap.service")
    res = ctl.run(cfg, "restart:llama-swap", runner=rec)
    assert res["ok"] and rec.calls == [[sys.executable, str(cfg.root / "bin" / "stack"), "restart", "llama-swap"]]
    assert "--force" not in rec.calls[0]


def test_a_refusal_from_bin_stack_is_reported_not_hidden(tmp_path):
    cfg = fk.make_config(tmp_path, "http://127.0.0.1:1")
    rec = Recorder(code=1, out="\x1b[31mrefused:\x1b[0m imagegen has a job running or pending. bot123456789:AAEhBP0av28KJ9vtpxnA3AaQqLW6LiRAbCd")
    res = ctl.run(cfg, "restart:llama-swap", runner=rec)
    assert res["ok"] is False and res["code"] == 1 and "refused" in res["output"] and "\x1b" not in res["output"] and "AAEhBP" not in res["output"]


def test_only_table_actions_exist(tmp_path):
    cfg = fk.make_config(tmp_path, "http://127.0.0.1:1")
    rec = Recorder()
    for bad in ("restart:nope", "restart:dashboard", "restart:router", "restart:", "shell", ""):
        assert ctl.run(cfg, bad, runner=rec) == {"ok": False, "error": "unknown action"}
    assert rec.calls == []
    assert ctl.argv_for(cfg, "dl-stop") is None and ctl.argv_for(cfg, "dl-start") is None   # the download controls are gone

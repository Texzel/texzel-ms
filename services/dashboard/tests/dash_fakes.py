"""Stand-ins for the machine: a fake llama-swap on a local port, fake nvidia-smi and systemctl output, a fake /proc, and a stack root."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import dash_collectors as dc

GPU_LINE = "NVIDIA GeForce RTX 3060, 3119, 12288, 8793, 12, 41, 55.5, 170.00, 33\n"
APPS = "4242, /usr/bin/llama-server, 3000\n4343, /usr/bin/python3, 119\n"
SHOW = """Id=llama-swap.service
LoadState=loaded
ActiveState=active
SubState=running
ActiveEnterTimestamp=@1000
NRestarts=0
MainPID=11
Result=success
UnitFileState=enabled
Type=simple

Id=render-bot.service
LoadState=loaded
ActiveState=active
SubState=running
ActiveEnterTimestamp=@1000
NRestarts=2
MainPID=12
Result=success
UnitFileState=enabled
Type=simple

Id=status-check.service
LoadState=loaded
ActiveState=inactive
SubState=dead
ActiveEnterTimestamp=
NRestarts=0
MainPID=0
Result=success
UnitFileState=linked
Type=oneshot

Id=status-check.timer
LoadState=loaded
ActiveState=active
SubState=waiting
ActiveEnterTimestamp=@1000
NextElapseUSecRealtime=@2000
LastTriggerUSec=@1500
Result=success
UnitFileState=enabled

Id=asr-preload.service
LoadState=not-found
ActiveState=inactive
SubState=dead
Result=success

"""

MANIFEST = """
[stack]
root = "~/stack"
[services.llama-swap]
description = "llama-swap"
kind = "llama-swap"
port = 8090
[services.asr-preload]
description = "preload"
exec = "/bin/true"
[services.status-check]
description = "check"
exec = "/bin/true"
oneshot = true
timer = "15min"
[services.router]
description = "router"
managed_by = "llama-swap"
model = "auto"
[services.dashboard]
description = "dash"
exec = "/bin/true"
[check]
extra_units = ["render-bot.service"]
"""

LLAMA_YAML = """models:
  "auto":
    cmd: x
    ttl: 300
  "gemma4-e4b":
    aliases: ["a", "b"]
    cmd: y
    ttl: 300
groups:
  "cpu":
    swap: false
    exclusive: false
    persistent: true
    members: ["auto"]
  "text":
    swap: false
    exclusive: true
    members: ["gemma4-e4b", "bge-m3"]
"""


class FakeSwap:
    """A llama-swap on 127.0.0.1: /running, /api/version, /logs, /api/events, and the routes behind it. `hits` records every path asked."""

    def __init__(self, running=("auto", "gemma4-e4b"), inflight=(), lease_body=None, queue=None):
        self.running, self.inflight, self.hits = list(running), list(inflight), []
        self.performance, self.activity = None, None   # bodies of /api/performance and the "data" of /api/metrics/activity; None answers 404
        self.lease_body = lease_body or {"leases": [], "voice_held": False, "batch_held": False}
        self.queue = queue or {"queue_running": [], "queue_pending": []}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.hits.append(self.path)
                p = self.path
                if p == "/running":
                    return self.send({"running": [{"model": m, "state": "ready", "proxy": f"http://localhost:{5800 + i}", "ttl": 300} for i, m in enumerate(outer.running)]})
                if p == "/api/version":
                    return self.send({"version": "v278", "commit": "c86d913", "build_date": "2026-11-30T01:31:56Z"})
                if p == "/logs":
                    return self.send("[INFO] up\n[INFO] call https://api.chat.example/bot123456789:AAEhBP0av28KJ9vtpxnA3AaQqLW6LiRAbCd/getMe\n", "text/plain")
                if p == "/api/events":
                    states = [{"id": m, "state": "ready", "readySince": "2026-11-30T06:44:18Z"} for m in outer.running]
                    reqs = [{"id": "6", "timestamp": "2026-11-30T12:14:29.876087598+05:30", "model": m, "req_path": "/v1/transcribe", "method": "POST",
                             "req_headers": {"Authorization": "Bearer " + "sk" + "-secret" * 4}} for m in outer.inflight]
                    evs = [("modelStatus", states), ("pauseChanged", {"paused": False}), ("inflight", {"operation": "snapshot", "requests": reqs})]
                    body = "".join(f"event:message\ndata:{json.dumps({'type': t, 'data': json.dumps(d)})}\n\n" for t, d in evs)
                    return self.send(body, "text/event-stream")
                if p == "/upstream/auto/health":
                    return self.send({"status": "ok", "version": 2, "speech_model": "auto", "translate_model": "gemma4-e4b", "speakers_model": "speakers", "active": 0,
                                      "oom": {"oom_last_hour": {}, "fits": True}, "devices": {"parakeet": ["cpu"]}, "device": {"default": "auto", "choices": ["auto"]},
                                      "word_timing": {"profile": "auto", "default": "ctc_self", "modes": ["off"], "mms_enabled": False}})
                if p == "/upstream/auto/idle":
                    return self.send({"idle": not outer.inflight, "reasons": ["a voice conversation holds the GPU lease (texzel)"] if outer.lease_body["leases"] else [], "active": len(outer.inflight), "in_flight": {}})
                if p == "/upstream/auto/v1/lease":
                    return self.send(outer.lease_body)
                if p == "/upstream/imagegen/queue":
                    return self.send(outer.queue)
                if p.split("?")[0] == "/api/performance" and outer.performance is not None:
                    return self.send(outer.performance)
                if p.split("?")[0] == "/api/metrics/activity" and outer.activity is not None:
                    return self.send({"data": outer.activity, "page": 1, "limit": 25, "total": len(outer.activity), "total_pages": 1})
                self.send_response(404)
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def fake_run(gpu=GPU_LINE, apps=APPS, show=SHOW):
    calls = []

    def run(argv, timeout=5):
        calls.append(argv)
        if argv[0] == "nvidia-smi":
            return (0, gpu) if any("--query-gpu" in a for a in argv) else (0, apps)
        if argv[0] == "systemctl":
            return 0, show
        return 127, ""
    run.calls = calls
    return run


def make_proc(tmp: Path, pids=None) -> Path:
    proc = tmp / "proc"
    proc.mkdir(exist_ok=True)
    (proc / "meminfo").write_text("MemTotal: 10000000 kB\nMemFree: 1000000 kB\nMemAvailable: 6000000 kB\nSwapTotal: 4000000 kB\nSwapFree: 3000000 kB\n")
    (proc / "loadavg").write_text("1.50 2.00 3.00 1/100 999\n")
    (proc / "stat").write_text("cpu  100 0 100 800 0 0 0 0 0 0\n")
    for pid, (comm, argv) in (pids or {}).items():
        d = proc / str(pid)
        d.mkdir(exist_ok=True)
        (d / "comm").write_text(comm + "\n")
        (d / "cmdline").write_bytes("\0".join(argv).encode() + b"\0")
    return proc


def make_config(tmp: Path, swap_url: str, **kw) -> dc.Config:
    root = tmp / "stack"
    (root / "logs" / "build").mkdir(parents=True, exist_ok=True)
    (root / "generated" / "llama-swap").mkdir(parents=True, exist_ok=True)
    (root / "manifest.toml").write_text(MANIFEST)
    (root / "generated" / "llama-swap" / "llama-swap.yaml").write_text(LLAMA_YAML)
    cfg = dc.Config(root=root, swap_base=swap_url, gpu_lease_dir=tmp / "gpu-lease",
                    proc=kw.pop("proc", make_proc(tmp, {4242: ("llama-server", ["/x/llama-server", "--port", "5801", "-m", "secret.gguf"])})),
                    run=kw.pop("run", fake_run()), now=kw.pop("now", lambda: 2000.0), http_timeout=3)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def write_lease(d: Path, now=2000.0, kind="voice", holder="texzel", **over):
    d.mkdir(parents=True, exist_ok=True)
    lease = {"id": "abc123", "kind": kind, "holder": holder, "models": ["gemma4-e4b-voice"], "language": "en", "created": now - 60, "last_beat": now - 5,
             "last_turn": now - 20, "max_idle_s": 120.0, "max_total_s": 900.0}
    lease.update(over)
    (d / f"{lease['id']}.json").write_text(json.dumps(lease))
    return lease


def perf_payload(end_ms: int, n: int = 10, every_ms: int = 5000, util=40.0, vram_mib=4096, nvidia="pci:0000:08:00.0", amd="pci:0000:0b:00.0") -> dict:
    """A /api/performance answer as v278 sends it: an AMD iGPU and the NVIDIA card (its PCI address is not fixed), two cores, a physical
    and a virtual network interface with byte counters that grow by 1000 per sample."""
    t = [end_ms - (n - 1 - i) * every_ms for i in range(n)]

    def s(device, metric, unit, source, values):
        return {"device": device, "metric": metric, "unit": unit, "source": source, "t": t, "v": values}
    flat = lambda v: [v] * n  # noqa: E731
    series = [s(nvidia, "gpu.util", "percent", "nvidia-smi", flat(util)), s(nvidia, "gpu.mem.used", "bytes", "nvidia-smi", flat(vram_mib * 1048576)),
              s(nvidia, "gpu.mem.total", "bytes", "nvidia-smi", flat(12288 * 1048576)), s(nvidia, "gpu.temp", "celsius", "nvidia-smi", flat(55)),
              s(nvidia, "gpu.power", "watts", "nvidia-smi", flat(90.5)), s(amd, "gpu.util", "percent", "sysfs", flat(1)),
              s(amd, "gpu.mem.used", "bytes", "sysfs", flat(1 << 30)),
              s("system", "mem.used", "bytes", "sysmon", flat(3 << 30)), s("system", "mem.total", "bytes", "sysmon", flat(14 << 30)),
              s("cpu:0", "cpu.util", "percent", "sysmon", flat(10.0)), s("cpu:1", "cpu.util", "percent", "sysmon", flat(30.0)),
              s("net:enp5s0f0", "net.recv", "bytes", "sysmon", [1000 * i for i in range(n)]), s("net:enp5s0f0", "net.sent", "bytes", "sysmon", [500 * i for i in range(n)]),
              s("net:docker0", "net.recv", "bytes", "sysmon", [10 ** 9 * i for i in range(n)])]
    devices = [{"id": "system", "kind": "system"}, {"id": amd, "kind": "gpu", "name": "AMD Radeon Vega 11 Graphics"}, {"id": nvidia, "kind": "gpu", "name": "NVIDIA GeForce RTX 3060"}]
    return {"enabled": True, "now": end_ms, "devices": devices, "series": series, "waitingForModel": []}


def activity_record(rid: int, ts_iso: str, model="gemma4-e4b", status=200, new=800, cached=200, out=300, pps=1600.0, tps=60.0, ms=6000) -> dict:
    return {"id": rid, "timestamp": ts_iso, "model": model, "req_path": "/v1/chat/completions", "resp_content_type": "application/json", "resp_status_code": status,
            "tokens": {"input_tokens": new, "output_tokens": out, "cache_tokens": cached, "prompt_per_second": pps, "tokens_per_second": tps}, "duration_ms": ms, "has_capture": False}


time_now = time.time

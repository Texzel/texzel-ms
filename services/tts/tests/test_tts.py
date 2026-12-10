"""WP-V5: the TTS service. No GPU, no models, no network: the card, the lease, the engines and the downloads are stand-ins.

Run: pytest services/tts/tests"""

import hashlib
import urllib.error
import json
import re
import struct
import sys
import threading
import urllib.request
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tts  # noqa: E402


class World:
    """A box for the choice rule: card size, free memory, a render, a voice lease."""

    def __init__(self, total=12288, free=9000, render=None, lease=True):
        self.total, self.free, self.render, self.has_lease = total, free, render, lease

    def gpu_total(self):
        return self.total

    def gpu_free(self):
        return self.free

    def render_busy(self):
        return self.render

    def lease(self):
        return self.has_lease


# ---- the catalog -----------------------------------------------------------------------------------------------------------
def test_every_model_has_licences_devices_and_valid_hashes():
    assert set(tts.DEFAULTS) >= {"gpu", "cpu", "min_gpu_mb"} and tts.DEFAULTS["gpu"] == "kokoro-82m" and tts.DEFAULTS["cpu"] == "piper-lessac"
    for mid, cfg in tts.MODELS.items():
        assert cfg["code_license"] and cfg["weights_license"] and cfg["commercial"] in ("yes", "no", "check"), mid
        assert cfg["devices"] and set(cfg["devices"]) <= {"cpu", "gpu"} and cfg["engine"] in tts.ADAPTERS, mid
        assert cfg["files"], mid
        for f in cfg["files"]:
            assert f["sha256"] == "" or re.fullmatch(r"[0-9a-f]{64}", f["sha256"]), (mid, f["name"])
    assert all(tts.can_download(m)[0] for m in ("piper-lessac", "kokoro-82m", "mms-tts-tam"))


def test_the_measured_marks_and_the_owner_decisions_are_in_the_catalog():
    m = tts.MODELS
    assert m["piper-lessac"]["cpu_rtf"] == 0.36 and m["piper-lessac"]["devices"] == ["cpu"]
    assert (m["kokoro-82m"]["cpu_rtf"], m["kokoro-82m"]["gpu_rtf"], m["kokoro-82m"]["vram_mb"]) == (3.5, 0.25, 888)
    assert m["kokoro-82m"]["devices"] == ["gpu"]   # Kokoro is 3.5 times slower than real time on the processor: the card only
    assert m["pocket-tts"]["excluded"] and m["pocket-tts"]["intelligible"] is False
    assert m["mms-tts-tam"]["commercial"] == "no" and tts.licence(m["mms-tts-tam"])["note"] == "Personal use only"
    assert "indicf5" not in " ".join(m) and "kitten-tts-2" not in m   # gated, and the 1.7B model Won't fit
    assert "kitten-nano-08" in m   # the small one may stay as a CPU option


def test_a_model_without_a_hash_cannot_be_downloaded_and_an_excluded_one_never(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "MODELS_DIR", tmp_path)
    monkeypatch.setitem(tts.MODELS, "pending-test", {**tts.MODELS["supertonic-3"], "files": [{"name": "x.gguf", "url": "", "sha256": "", "size": 1}]})
    ok, why = tts.can_download("pending-test")
    assert not ok and "hash pending" in why
    assert tts.can_download("pocket-tts")[1].startswith("excluded")
    assert tts.can_download("kitten-nano-08")[0] and tts.MODELS["kitten-nano-08"]["engine"] == "onnx-kitten"   # ONNX files, the adapter is services/tts/kitten.py
    with pytest.raises(ValueError):
        tts.download("pending-test", fetch=lambda url, dest: None)


def test_no_catalog_model_is_left_with_a_hash_pending_and_the_new_ones_are_marked():
    for mid, cfg in tts.MODELS.items():
        if cfg.get("excluded"):
            continue
        assert all(f["url"] and re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in cfg["files"]), mid
    q, o = tts.MODELS["qwen3-tts-06b"], tts.MODELS["omnivoice"]
    assert q["devices"] == ["gpu"] and "ta" not in q["languages"] and "si" not in q["languages"] and "en" in q["languages"]
    assert o["devices"] == ["gpu"] and o["commercial"] == "no" and tts.licence(o)["note"] == "Personal use only"
    assert o["accept_license"] == "omnivoice-terms" and {"ta", "si"} <= set(o["languages"])


def test_a_model_with_a_restricted_licence_gets_accept_license_in_the_command(tmp_path):
    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        write_wav(Path(cmd[cmd.index("--tts-output") + 1]), [1, 2])

        class R:
            returncode, stderr = 0, ""
        return R()
    tts.crispasr_adapter(tts.MODELS["omnivoice"], tmp_path, "Hi.", "default", "gpu", run=run)
    cmd = seen["cmd"]
    assert cmd[1:3] == ["--backend", "omnivoice"] and cmd[cmd.index("--accept-license") + 1] == "omnivoice-terms"
    assert cmd[cmd.index("--codec-model") + 1].endswith("omnivoice-tokenizer-q8_0.gguf") and "--voice" not in cmd   # the codec by flag
    tts.crispasr_adapter(tts.MODELS["qwen3-tts-06b"], tmp_path, "Hi.", "ryan", "gpu", run=run)
    cmd = seen["cmd"]
    assert cmd[1:3] == ["--backend", "qwen3-tts-customvoice"] and cmd[cmd.index("--voice") + 1] == "ryan" and "--codec-model" in cmd


# ---- download on pick ----------------------------------------------------------------------------------------------------------
@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "MODELS_DIR", tmp_path)
    data = b"gguf-bytes"
    cfg = {"engine": "crispasr", "backend": "piper", "devices": ["cpu"], "commercial": "yes", "voices": ["lessac"], "default_voice": "lessac",
           "files": [{"name": "m.gguf", "url": "http://example.invalid/m.gguf", "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}]}
    monkeypatch.setitem(tts.MODELS, "tiny", cfg)
    return data, cfg


def test_a_download_is_checked_against_the_catalog_hash(tiny_model):
    data, _ = tiny_model
    assert not tts.installed("tiny")
    tts.download("tiny", fetch=lambda url, dest: Path(dest).write_bytes(data))
    assert tts.installed("tiny") and (tts.model_dir("tiny") / "m.gguf").read_bytes() == data


def test_a_file_that_does_not_match_is_deleted_and_the_model_stays_uninstalled(tiny_model):
    with pytest.raises(ValueError, match="does not match the catalog"):
        tts.download("tiny", fetch=lambda url, dest: Path(dest).write_bytes(b"tampered"))
    assert not tts.installed("tiny") and not list(tts.model_dir("tiny").glob("m.gguf*"))


def test_nothing_is_installed_without_a_download(tiny_model, tmp_path):
    (tts.model_dir("tiny")).mkdir(parents=True)
    (tts.model_dir("tiny") / "m.gguf").write_bytes(b"x")   # a file with no .verified mark is not trusted
    assert not tts.installed("tiny")


# ---- which model speaks --------------------------------------------------------------------------------------------------------
def test_auto_is_kokoro_on_the_gpu_with_8_gb_a_voice_lease_and_no_render():
    ch = tts.choose("auto", "auto", World())
    assert (ch.model, ch.device, ch.fallback) == ("kokoro-82m", "gpu", "")
    assert tts.choose("", "auto", World(total=8188)).model == "kokoro-82m"   # an 8 GB card reports about 8,188 MiB


@pytest.mark.parametrize("world, why", [(World(total=6144), "under 8192"), (World(total=None), "no GPU"), (World(lease=False), "no voice lease"),
                                         (World(render="imagegen has a job running or pending"), "imagegen has a job"), (World(free=900), "only 900 MiB free")])
def test_piper_on_the_cpu_when_the_gpu_default_cannot_run(world, why):
    ch = tts.choose("auto", "auto", world)
    assert (ch.model, ch.device) == ("piper-lessac", "cpu") and why in ch.fallback


def test_a_named_gpu_only_model_falls_back_but_a_forced_gpu_or_cpu_is_an_error():
    assert tts.choose("kokoro-82m", "auto", World(lease=False)).model == "piper-lessac"
    with pytest.raises(tts.BadRequest, match="cannot run on the GPU now"):
        tts.choose("kokoro-82m", "gpu", World(lease=False))
    with pytest.raises(tts.BadRequest, match="cannot run on the cpu"):
        tts.choose("kokoro-82m", "cpu", World())
    assert tts.choose("piper-lessac", "auto", World()).device == "cpu"   # a CPU model never asks the card
    with pytest.raises(tts.BadRequest, match="excluded"):
        tts.choose("pocket-tts", "auto", World())
    with pytest.raises(tts.BadRequest):
        tts.choose("nope", "auto", World())


# ---- the engines ---------------------------------------------------------------------------------------------------------------
def write_wav(path, samples, rate=22050):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_the_crispasr_adapter_builds_the_documented_command_and_reads_the_wav(tmp_path):
    seen = {}

    def run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]
        write_wav(Path(cmd[cmd.index("--tts-output") + 1]), [1, 2, 3, 4])

        class R:
            returncode, stderr = 0, ""
        return R()
    cfg = tts.MODELS["kokoro-82m"]
    pcm, rate = tts.crispasr_adapter(cfg, tmp_path, "Hello there.", "af_heart", "gpu", run=run)
    cmd = seen["cmd"]
    assert cmd[1:3] == ["--backend", "kokoro"] and cmd[cmd.index("--tts") + 1] == "Hello there."
    assert cmd[cmd.index("--voice") + 1].endswith("kokoro-voice-af_heart.gguf") and cmd[cmd.index("-m") + 1].endswith("kokoro-82m-q8_0.gguf")
    assert struct.unpack("<4h", pcm) == (1, 2, 3, 4) and rate == 22050 and seen["env"].get("CUDA_VISIBLE_DEVICES") != ""
    tts.crispasr_adapter(tts.MODELS["piper-lessac"], tmp_path, "Hi.", "lessac", "cpu", run=run)
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "" and "--voice" not in seen["cmd"]   # the CPU is forced; Piper has one voice in its file


def test_a_failing_engine_is_an_error_not_silence(tmp_path):
    def run(cmd, **kw):
        class R:
            returncode, stderr = 3, "boom"
        return R()
    with pytest.raises(RuntimeError, match="exited 3"):
        tts.crispasr_adapter(tts.MODELS["piper-lessac"], tmp_path, "Hi.", "", "cpu", run=run)


def test_a_float_wav_is_read_and_converted(tmp_path):
    p = tmp_path / "f.wav"
    body = struct.pack("<2f", 0.5, -0.5)
    p.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, 24000, 96000, 4, 32) + b"data" + struct.pack("<I", len(body)) + body)
    pcm, rate = tts.read_wav(p)
    assert rate == 24000 and struct.unpack("<2h", pcm) == (16383, -16383)


def test_sentences_split_at_sentence_ends():
    assert tts.sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert tts.sentences("no end") == ["no end"]


# ---- the HTTP API ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def server(monkeypatch):
    calls = []

    def adapter(cfg, folder, text, voice, device, notice=False, mid=""):
        calls.append((cfg["backend"], text, voice, device, notice))
        return struct.pack("<4h", 1, 2, 3, 4), 24000
    monkeypatch.setitem(tts.ADAPTERS, "crispasr", adapter)
    monkeypatch.setattr(tts, "installed", lambda mid: True)
    monkeypatch.setattr(tts.World, "gpu_total", staticmethod(lambda: 12288))
    monkeypatch.setattr(tts.World, "gpu_free", staticmethod(lambda: 9000))
    monkeypatch.setattr(tts.World, "render_busy", staticmethod(lambda: None))
    state = {"lease": True, "gpu_fail": False, "gpu_calls": []}
    monkeypatch.setattr(tts.World, "lease", staticmethod(lambda: state["lease"]))

    def gpu(body):
        state["gpu_calls"].append(body)
        if state["gpu_fail"]:
            raise urllib.error.URLError("503 no room")
        return struct.pack("<4h", 9, 9, 9, 9), 24000
    monkeypatch.setattr(tts, "gpu_speech", gpu)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), tts.H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", calls, state
    httpd.shutdown()


def post(base, body, path="/v1/audio/speech"):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_health_lists_the_devices_each_model_can_run_on(server):
    base, *_ = server
    with urllib.request.urlopen(base + "/health") as r:
        j = json.loads(r.read())
    assert j["devices"]["piper-lessac"] == ["cpu"] and j["devices"]["kokoro-82m"] == ["gpu"] and "pocket-tts" not in j["devices"]
    assert j["default"] == {"gpu": "kokoro-82m", "cpu": "piper-lessac"} and j["gpu"]["total_mb"] == 12288


def test_models_list_shows_licence_speed_and_install_state(server):
    base, *_ = server
    with urllib.request.urlopen(base + "/v1/models") as r:
        rows = {m["id"]: m for m in json.loads(r.read())["data"]}
    assert rows["mms-tts-tam"]["licence"]["note"] == "Personal use only" and rows["kokoro-82m"]["gpu_rtf"] == 0.25
    assert rows["kitten-nano-08"]["download"]["possible"] is True and rows["pocket-tts"]["excluded"] is True
    assert rows["omnivoice"]["licence"]["note"] == "Personal use only" and rows["omnivoice"]["download"]["possible"] is True
    assert rows["piper-lessac"]["licence"]["weights"].startswith("Blizzard")


def test_speech_pcm_on_the_default_goes_to_the_gpu_role_and_says_so(server, monkeypatch):
    base, calls, state = server
    status, audio, h = post(base, {"input": "Hello there.", "response_format": "pcm"})
    assert status == 200 and h["X-Model-Used"] == "kokoro-82m" and h["X-Device"] == "gpu" and audio == struct.pack("<4h", 9, 9, 9, 9)
    assert state["gpu_calls"][0]["model"] == "kokoro-82m" and calls == []   # the CPU adapter was not used


def test_no_lease_gives_piper_on_the_cpu_with_the_reason(server):
    base, calls, state = server
    state["lease"] = False
    status, audio, h = post(base, {"input": "Hello there.", "response_format": "wav"})
    assert status == 200 and h["X-Model-Used"] == "piper-lessac" and h["X-Device"] == "cpu" and "no voice lease" in h["X-Fallback-Reason"]
    assert audio[:4] == b"RIFF" and calls[0][3] == "cpu" and state["gpu_calls"] == []


def test_a_gpu_service_that_fails_falls_back_to_piper_in_the_same_turn(server):
    base, calls, state = server
    state["gpu_fail"] = True
    status, _, h = post(base, {"input": "Hello there. Second one.", "response_format": "pcm"})
    assert status == 200 and h["X-Model-Used"] == "piper-lessac" and "the GPU voice failed" in h["X-Fallback-Reason"]
    assert calls[0][0] == "piper"


def test_bad_requests_are_400s(server):
    base, *_ = server
    assert post(base, {"input": ""})[0] == 400
    assert post(base, {"input": "x", "response_format": "mp3"})[0] == 400
    assert post(base, {"input": "x", "model": "kokoro-82m", "device": "cpu"})[0] == 400
    assert post(base, {"input": "x" * 5000})[0] == 400
    assert post(base, {"input": "x", "model": "piper-lessac", "voice": "nobody"})[0] == 400


def test_streaming_pcm_sends_one_chunk_per_sentence_and_the_first_names_the_model(server):
    base, calls, state = server
    state["lease"] = False   # Piper on the CPU: the adapter is called once per sentence
    req = urllib.request.Request(base + "/v1/audio/speech", data=json.dumps({"input": "One. Two. Three.", "response_format": "pcm", "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        body = r.read()
        assert r.headers["Transfer-Encoding"] == "chunked" and r.headers["X-Model-Used"] == "piper-lessac"
    assert body == struct.pack("<4h", 1, 2, 3, 4) * 3 and [c[1] for c in calls] == ["One.", "Two.", "Three."]

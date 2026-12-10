"""The speakers service: POST /v1/speakers and GET /health, with a stand-in for pyannote (it tells two voices apart
by pitch), so no GPU, model or token is needed. The upload, decode, gate, turns and answer are the real code.

Run: pytest services/speakers/tests  (needs pytest, numpy and av)
"""
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("av")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speakers  # noqa: E402

RATE = 16000


def tones(plan):
    parts = []
    for hz, secs in plan:
        t = np.arange(int(RATE * secs)) / RATE
        parts.append(sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3)) * 0.3)
    pcm = (np.concatenate(parts) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class Seg:
    def __init__(self, start, end):
        self.start, self.end = start, end


class Output:
    """What pyannote 4 returns: a DiarizeOutput holding the Annotation."""

    def __init__(self, tracks):
        self.speaker_diarization = self
        self.tracks = tracks

    def itertracks(self, yield_label=False):
        for i, (a, b, spk) in enumerate(self.tracks):
            yield Seg(a, b), i, spk

    def labels(self):
        return sorted({spk for _, _, spk in self.tracks})

    @property
    def speaker_embeddings(self):
        """One row a label, in labels() order: a voice print that tells the two stand-in voices apart."""
        return np.array([[1.0, 0.0, 0.5] if lab == "SPEAKER_00" else [0.0, 1.0, 0.5] for lab in self.labels()])


class PitchPipeline:
    def __init__(self, delay=0.0):
        self.calls, self.running, self.peak, self.delay = 0, 0, 0, delay
        self.lock = threading.Lock()

    def __call__(self, inputs):
        with self.lock:
            self.calls += 1
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            time.sleep(self.delay)
            assert inputs["sample_rate"] == RATE
            wav, tracks = inputs["waveform"], []
            for i in range(0, wav.shape[1], RATE):
                hz = np.argmax(np.abs(np.fft.rfft(wav[0, i:i + RATE]))) * RATE / len(wav[0, i:i + RATE])
                spk = "SPEAKER_00" if hz < 200 else "SPEAKER_01"
                if tracks and tracks[-1][2] == spk:
                    tracks[-1] = (tracks[-1][0], float(i // RATE + 1), spk)
                else:
                    tracks.append((float(i // RATE), float(i // RATE + 1), spk))
            return Output(tracks)
        finally:
            with self.lock:
                self.running -= 1


@pytest.fixture
def pipe(monkeypatch):
    p = PitchPipeline()
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    monkeypatch.setattr(speakers, "pipeline_for", lambda model_id: p)
    monkeypatch.setattr(speakers, "waveform", lambda audio: audio[None, :])   # numpy stands in for the torch tensor
    return p


@pytest.fixture
def url():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), speakers.H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def post(url, wav, path="/v1/speakers", **form):
    b = uuid.uuid4().hex
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in form.items())
    if wav is not None:
        body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + wav + b"\r\n"
    body += f"--{b}--\r\n".encode()
    req = urllib.request.Request(url + path, data=body, method="POST", headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_two_voices_give_turns_and_the_same_label_at_both_ends(url, pipe):
    status, j = post(url, tones([(120, 3), (260, 3), (120, 3), (260, 3)]))
    assert status == 200 and set(j) == {"turns", "count", "duration", "seconds"}
    assert [(t["start"], t["end"], t["speaker"]) for t in j["turns"]] == [
        (0.0, 3.0, "SPEAKER_00"), (3.0, 6.0, "SPEAKER_01"), (6.0, 9.0, "SPEAKER_00"), (9.0, 12.0, "SPEAKER_01")]
    assert j["count"] == 2 and j["duration"] == 12.0 and j["seconds"] >= 0
    assert set(j["turns"][0]) == {"start", "end", "speaker"}   # what texzel's `diarize` protocol reads


CLIP = [(120, 3), (260, 3), (120, 3), (260, 3)]


def test_a_window_is_decoded_alone_and_its_turns_stay_on_the_recordings_timeline(url, pipe):
    """WP-P2: start and end pick a stretch of a long file; the turns are not shifted back to zero."""
    status, j = post(url, tones(CLIP), start=3, end=9)
    assert status == 200 and j["duration"] == 6.0 and (j["start"], j["end"]) == (3.0, 9.0)
    assert [(t["start"], t["end"], t["speaker"]) for t in j["turns"]] == [(3.0, 6.0, "SPEAKER_01"), (6.0, 9.0, "SPEAKER_00")]
    status, j = post(url, tones(CLIP), start=6)    # an open end runs to the end of the file
    assert status == 200 and j["duration"] == 6.0 and j["turns"][0]["start"] == 6.0 and j["end"] == 12.0
    assert pipe.calls == 2


def test_a_window_past_the_end_is_short_and_a_bad_window_is_a_400(url, pipe):
    status, j = post(url, tones(CLIP), start=10, end=20)
    assert status == 200 and j["duration"] == pytest.approx(2.0, abs=0.05) and j["end"] == pytest.approx(12.0, abs=0.05)
    for bad in ({"start": "x"}, {"start": 5, "end": 5}, {"start": -1, "end": 3}):
        assert post(url, tones(CLIP), **bad)[0] == 400


def test_embeddings_come_only_when_asked_for(url, pipe):
    status, j = post(url, tones(CLIP))
    assert status == 200 and "embeddings" not in j
    status, j = post(url, tones(CLIP), embeddings=1, start=0, end=6)
    assert status == 200 and set(j["embeddings"]) == {"SPEAKER_00", "SPEAKER_01"}
    assert j["embeddings"]["SPEAKER_00"] == [1.0, 0.0, 0.5] and j["embeddings"]["SPEAKER_01"] == [0.0, 1.0, 0.5]


def test_a_pipeline_without_embeddings_gives_an_empty_map(url, pipe, monkeypatch):
    monkeypatch.setattr(Output, "speaker_embeddings", None)
    status, j = post(url, tones([(120, 2)]), embeddings=1)
    assert status == 200 and j["embeddings"] == {}


def test_speaker_model_is_passed_to_the_pipeline(url, pipe, monkeypatch):
    seen = []
    monkeypatch.setattr(speakers, "pipeline_for", lambda m: seen.append(m) or pipe)
    post(url, tones([(120, 2)]), speaker_model="Revai/reverb-diarization-v2")
    post(url, tones([(120, 2)]))
    assert seen == ["Revai/reverb-diarization-v2", speakers.DEFAULT_MODEL]


def test_without_a_token_it_says_so(url, monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    monkeypatch.setattr(speakers, "ENV_FILE", str(tmp_path / "none.env"))
    status, j = post(url, tones([(120, 1)]))
    assert status == 400 and "HF_TOKEN" in j["error"]


def test_the_token_is_read_from_the_env_file_and_never_shown(url, pipe, monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN")
    f = tmp_path / "speakers.env"
    f.write_text("# comment\nHF_TOKEN='hf_from_file'\nOTHER=1\n")
    monkeypatch.setattr(speakers, "ENV_FILE", str(f))
    assert speakers.token() == "hf_from_file"
    with urllib.request.urlopen(url + "/health", timeout=10) as r:
        text = r.read().decode()
    assert json.loads(text) == {"status": "ok", "model": speakers.DEFAULT_MODEL, "token": True, "loaded": False}
    assert "hf_from_file" not in text
    monkeypatch.setattr(speakers, "ENV_FILE", str(tmp_path / "missing.env"))
    assert speakers.token() == ""


def test_audio_that_cannot_be_read_is_a_400(url, pipe):
    status, j = post(url, b"not audio")
    assert status == 400 and "could not read the audio" in j["error"] and pipe.calls == 0


def test_a_missing_file_and_a_wrong_path(url, pipe):
    assert post(url, None)[0] == 400
    assert post(url, tones([(120, 1)]), path="/diarize")[0] == 404


def test_a_pipeline_failure_is_a_500_with_the_reason(url, monkeypatch, pipe):
    def boom(model_id):
        raise RuntimeError("could not load speaker pipeline")

    monkeypatch.setattr(speakers, "pipeline_for", boom)
    status, j = post(url, tones([(120, 1)]))
    assert status == 500 and "could not load" in j["error"]


def test_the_gpu_cache_is_released_after_every_job_even_a_failed_one(url, pipe, monkeypatch):
    calls = []
    monkeypatch.setattr(speakers, "release_gpu", lambda: calls.append(1))
    assert post(url, tones([(120, 2), (260, 2)]))[0] == 200
    monkeypatch.setattr(speakers, "turns_of", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert post(url, tones([(120, 2)]))[0] == 500
    assert len(calls) == 2


def test_release_gpu_empties_the_cuda_cache_only_with_cuda(monkeypatch):
    import types
    emptied = []
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: emptied.append(1)))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(speakers, "DEVICE", "cuda")
    speakers.release_gpu()
    monkeypatch.setattr(speakers, "DEVICE", "cpu")
    speakers.release_gpu()
    assert emptied == [1]


def test_the_embedding_batch_size_is_set_only_when_asked(monkeypatch):
    import types
    fake_pipe = types.SimpleNamespace(embedding_batch_size=32, to=lambda d: None)
    fake_audio = types.SimpleNamespace(Pipeline=types.SimpleNamespace(from_pretrained=lambda *a, **k: fake_pipe))
    monkeypatch.setitem(sys.modules, "pyannote", types.SimpleNamespace(audio=fake_audio))
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_audio)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(device=lambda n: n))
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(speakers, "_pipelines", {})
    monkeypatch.setattr(speakers, "EMBEDDING_BATCH", 0)
    assert speakers.pipeline_for("m").embedding_batch_size == 32
    monkeypatch.setattr(speakers, "_pipelines", {})
    monkeypatch.setattr(speakers, "EMBEDDING_BATCH", 8)
    assert speakers.pipeline_for("m").embedding_batch_size == 8


def test_jobs_run_one_at_a_time(url, pipe):
    pipe.delay = 0.3
    clip = tones([(120, 2), (260, 2)])
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: post(url, clip), range(2)))
    assert [r[0] for r in results] == [200, 200] and pipe.calls == 2 and pipe.peak == 1

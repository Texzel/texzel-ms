"""The torch.jit.load FutureWarning of Silero's loader is silenced at the load site, and only that one.

Run: pytest services/preprocess/tests"""

import sys
import types
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import preprocess as pp  # noqa: E402


@pytest.fixture
def silero(monkeypatch):
    def load():
        warnings.warn("`torch.jit.load` is deprecated. Please switch to `torch.export`.", FutureWarning)
        warnings.warn("something else is odd", FutureWarning)
        return object()

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    mod = types.ModuleType("silero_vad")
    mod.get_speech_timestamps, mod.load_silero_vad = (lambda *a, **k: []), load
    monkeypatch.setitem(sys.modules, "silero_vad", mod)


def test_only_the_jit_load_deprecation_is_silenced(silero):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pp.SileroVAD()
    # FutureWarnings only: in a full run, garbage from earlier tests (an unclosed HTTPError) can surface here as a ResourceWarning
    assert [str(w.message) for w in seen if issubclass(w.category, FutureWarning)] == ["something else is odd"]

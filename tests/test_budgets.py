"""profiles/budgets.toml: the measured numbers the guard needs. The file, the gpu-guard budgets of the template, the router's ladder and the
voice lease must say the same thing, and a start condition must never be under the measured peak."""
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pytest  # noqa: E402
import gpu_lease  # noqa: E402
ladder = pytest.importorskip("texzel_sr.ladder", reason="run the stack tests with services/router/.venv/bin/python (texzel-sr is installed there)")

B = tomllib.loads((ROOT / "profiles" / "budgets.toml").read_text())
TEMPLATE = (ROOT / "templates" / "llama-swap" / "llama-swap.yaml").read_text()
# llama-swap id -> name in budgets.toml
NAMES = {"cohere": "cohere2-q4k5", "cohere-voice": "cohere2-q4k5", "omniasr": "omniasr-3b-q4", "omniasr-voice": "omniasr-3b-q4", "gemma4-e4b": "gemma4-e4b",
         "gemma4-e4b-voice": "gemma4-e4b", "bge-m3": "bge-m3", "bge-m3-voice": "bge-m3", "speakers": "speakers", "parakeet-gpu": "parakeet-gpu",
         "tts-gpu": "kokoro-82m"}


def guard_numbers():
    out, name = {}, None
    for line in TEMPLATE.split("\ngroups:")[0].splitlines():
        m = re.match(r'^  "([\w-]+)":', line)
        if m:
            name = m.group(1)
        g = re.search(r"gpu-guard\.sh (\d+) --", line)
        if g and name and line.lstrip().startswith("cmd:"):
            out[name] = int(g.group(1))
    return out


def test_every_start_condition_covers_the_measured_peak_and_resident_size():
    for name, m in B["models"].items():
        assert m["resident_mb"] <= m["peak_mb"] <= m["need_mb"], name
        assert m["need_mb"] <= m["peak_mb"] * 1.35, f"{name}: the start condition is far above the peak, a set that fits would be refused"


def test_the_template_guard_budgets_are_the_measured_numbers():
    g = guard_numbers()
    for llama_id, budget_name in NAMES.items():
        assert g[llama_id] == B["models"][budget_name]["need_mb"], (llama_id, g[llama_id], B["models"][budget_name]["need_mb"])


def test_gemma_e2b_is_2000_not_3500():
    assert B["models"]["gemma4-e2b"]["need_mb"] == 2000 and B["models"]["gemma4-e2b"]["resident_mb"] < 1700


def test_the_ladder_judges_a_refusal_by_the_same_numbers():
    for llama_id, budget_name in {"cohere": "cohere2-q4k5", "omniasr": "omniasr-3b-q4", "gemma4-e4b": "gemma4-e4b", "gemma4-e2b": "gemma4-e2b",
                                  "omniasr-1b": "omniasr-1b-q8", "speakers": "speakers", "parakeet-gpu": "parakeet-gpu"}.items():
        assert ladder.NEED_MB[llama_id] == B["models"][budget_name]["need_mb"], llama_id


def test_the_voice_lease_asks_the_card_for_the_measured_peaks():
    assert B["voice_peak_mb"] == gpu_lease.VOICE_PEAK_MB
    for llama_id, mb in B["voice_peak_mb"].items():
        assert mb == B["models"][NAMES.get(llama_id, "gemma4-e2b" if "e2b" in llama_id else llama_id)]["peak_mb"], llama_id


def test_every_profile_names_models_that_have_a_budget():
    for prof, p in B["profiles"].items():
        assert p["models"] and all(m in B["models"] for m in p["models"]), prof
    assert "gemma4-e2b" in B["profiles"]["compact"]["models"] and "gemma4-e4b" not in B["profiles"]["compact"]["models"]

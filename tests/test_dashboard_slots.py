"""Model detail data of the stack dashboard: slot parsing, command essentials, per model totals."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "dashboard"))
import dash_collectors as dc  # noqa: E402
import dash_history as dh  # noqa: E402

MACROS = {"moe": "/bin/llama-server --port ${PORT} -ngl 99 -c 32768 -np 1 -ctk q8_0 -ctv q8_0 -ub 2048", "x": "${moe} --jinja"}


def test_parse_config_macros_and_expand():
    text = "macros:\n  # note\n  a: one ${PORT}\n  b: ${a} two\nmodels:\n  \"m\":\n    cmd: ${b} three\n"
    parsed = dc.parse_swap_config(text)
    assert parsed["macros"] == {"a": "one ${PORT}", "b": "${a} two"}
    assert dc.expand_cmd(parsed["models"]["m"]["cmd"], parsed["macros"]) == "one ${PORT} two three"


def test_essentials_host_layers_and_flags():
    cmd = dc.expand_cmd("${x} -m {model:moe-iq3m} -ot blk[.]([0-5]|2[123])[.]ffn_.*_exps[.]=CPU --chat-template-file /t/qwen.jinja --spec-type draft-mtp --spec-draft-n-max 3", MACROS)
    e = dc.cmd_essentials(cmd)
    assert e["file"] == "moe-iq3m" and e["ctx"] == 32768 and e["kv"] == "q8_0" and e["slots"] == 1 and e["batch"] == 2048
    assert e["host_layers"] == "0-5, 21-23" and e["mtp"] is True and e["draft_max"] == 3 and e["template"] == "qwen.jinja"


def test_essentials_all_on_card():
    e = dc.cmd_essentials("llama-server -m /m/a.gguf -ngl 99 -c 8192 -ctk f16 -ctv f16")
    assert e["host_layers"] is None and e["file"] == "a.gguf" and e["mtp"] is False and e["kv"] == "f16"


def slot(**kw):
    base = {"id": 0, "n_ctx": 32768, "is_processing": True, "id_task": 7, "n_prompt_tokens": 4690, "n_prompt_tokens_processed": 423, "n_prompt_tokens_cache": 4087,
            "next_token": [{"n_decoded": 0}]}
    base.update(kw)
    return base


def test_slot_reading_then_generating_with_rate():
    r = dc.parse_slot(slot(), None, 10.0)
    assert r["phase"] == "reading" and r["prompt_total"] == 4690 and r["prompt_done"] == 4510 and r["reused"] == 4087 and r["rate"] is None
    g1 = dc.parse_slot(slot(n_prompt_tokens=4690 + 0, n_prompt_tokens_processed=603, next_token=[{"n_decoded": 0}]), None, 11.0)
    assert g1["phase"] == "generating" or g1["phase"] == "reading"
    seq = 4510 + 180
    g = dc.parse_slot(slot(n_prompt_tokens=seq, next_token=[{"n_decoded": 180}]), {"task": 7, "dec": 100, "t": 9.0}, 10.0)
    assert g["phase"] == "generating" and g["decoded"] == 180 and g["context_used"] == seq and round(g["rate"]) == 80


def test_slot_idle():
    assert dc.parse_slot(slot(is_processing=False), None, 1.0)["phase"] == "idle"


def act(model, new, cached, out, pps, tps, ms, status=200, ts=100.0):
    return {"ts": ts, "id": 1, "model": model, "path": "/v1/chat/completions", "status": status, "new": new, "cached": cached, "output": out, "prefill": pps, "decode": tps, "ms": ms, "capture": False}


def test_model_totals_weighted():
    t = dh.model_totals([act("a", 1000, 0, 100, 500, 50, 4000), act("a", 1000, 500, 100, 1000, 25, 6000, status=499, ts=200.0), act("b", 0, 0, 0, 0, 0, 2000)])
    a = t["models"]["a"]
    assert a["requests"] == 2 and a["new"] == 2000 and a["cached"] == 500 and a["failed"] == 1 and a["last"] == 200.0 and a["busy_s"] == 10
    assert round(a["prefill_avg"], 1) == round(2000 / (1000 / 500 + 1000 / 1000), 1) and round(a["decode_avg"], 1) == round(200 / (100 / 50 + 100 / 25), 1)
    assert t["all"]["requests"] == 3 and t["models"]["b"]["prefill_avg"] is None

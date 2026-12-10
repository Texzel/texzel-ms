"""The redactor: no token or key may reach the page. Run: pytest services/dashboard/tests"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dash_redact as r  # noqa: E402

TG = "123456789:AAEhBP0av28KJ9vtpxnA3AaQqLW6LiRAbCd"


def test_a_chat_bot_token_in_an_httpx_line_is_removed():
    line = f'HTTP Request: POST https://api.chat.example/bot{TG}/getUpdates "HTTP/1.1 200 OK"'
    out = r.redact(line)
    assert TG not in out and "AAEhBP0av28" not in out
    assert "api.chat.example" in out and "getUpdates" in out


def test_bare_telegram_token_is_removed():
    assert TG not in r.redact(f"token was {TG} ok")


@pytest.mark.parametrize("secret", [
    # built from parts, so this file holds no whole key shape (tools/scrub_check.sh, gitleaks)
    "sk" + "-ant-api03-abcdefghijklmnopqrstuvwxyz", "hf" + "_abcdefghijklmnopqrstuvwxyzABCD", "gh" + "p_abcdefghijklmnopqrstuvwxyz0123456789",
    "xo" + "xb-1234567890-abcdefghij", "AK" + "IAABCDEFGHIJKLMNOP", "eyJhbGciOiJIUzI1" + ".eyJzdWIiOiIxMjM0.SflKxwRJSMeKKF2QT4fw",
])
def test_known_key_shapes_are_removed(secret):
    assert secret not in r.redact(f"key {secret} end")


@pytest.mark.parametrize("line", [
    "Authorization: Bearer abc123def456ghi789", "authorization=Basic dXNlcjpwYXNz", "curl -H 'X-Api-Key: zzzzzzzzzzzz'", "HF_TOKEN=hunter2hunter2",
    '{"api_key": "plainvalue123"}', "password: swordfish", "export OPENAI_API_KEY=abcd", "bearer abcdefghijklmnop",
])
def test_headers_and_named_secrets_lose_their_value(line):
    out = r.redact(line)
    for leak in ("abc123def456ghi789", "dXNlcjpwYXNz", "zzzzzzzzzzzz", "hunter2hunter2", "plainvalue123", "swordfish", "abcd", "abcdefghijklmnop"):
        assert leak not in out or leak not in line
    assert "[redacted]" in out


def test_credentials_in_a_url_and_long_unnamed_tokens_are_removed():
    assert "pa55word" not in r.redact("git clone https://user:pa55word@example.com/x.git")
    assert "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1" not in r.redact("id A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1 done")


def test_ordinary_log_text_is_left_alone():
    for line in ("[INFO] <gemma4-e4b> Health check passed on http://localhost:5809/health", "max_tokens: 4096 n_tokens = 120",
                 "commit 9a278b02b built 2026-11-30 12:04:10", "sha " + "a" * 64, "listening on 0.0.0.0:8090"):
        assert r.redact(line) == line


def test_clean_drops_colour_codes_and_lines_are_cut_after_redacting():
    assert r.clean("\x1b[31mFAIL\x1b[0m bot" + TG) == "FAIL [redacted]"
    cut = r.clean_lines([f"{'x' * 390} bot{TG}"], limit=400)[0]
    assert TG[:10] not in cut and len(cut) <= 400

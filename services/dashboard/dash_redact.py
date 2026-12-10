"""Removes secrets from any text the dashboard shows (log lines, command output, status files).

A chat bot's journal lines can carry its API token (`.../bot<digits>:<token>/...` in httpx INFO lines), and a build log or a
process output can carry an API key. Every line that leaves the dashboard goes through `redact`. It is deliberately greedy: a false
positive costs a few characters on a screen, a miss costs a token. Standard library only.
"""

from __future__ import annotations

import re

MASK = "[redacted]"
EXTRA: list[re.Pattern] = []   # patterns an overlay's dashboard plugin adds (dash_plugins.Registry.redact)

# Chat bot API tokens: bot<digits>:<35 characters of base64url>, in a URL or alone. The bare form (digits:token) needs a long token so a time or a
# port pair never matches.
_BOT_TOKEN = re.compile(r"(?i)\bbot\d{5,}:[A-Za-z0-9_-]{8,}")
_BOT_TOKEN_BARE = re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{30,}\b")
# Authorization headers and bearer tokens, to the end of the value.
_AUTH_HEADER = re.compile(r"(?i)\b(authorization|proxy-authorization|x-api-key|api-key|x-auth-token)(\s*[:=]\s*)(?:bearer\s+|basic\s+|token\s+)?[^\s,;\"'}]+")
_BEARER = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")
# NAME=value or "name": "value" where the name says it is a secret.
_NAMED = re.compile(
    r"(?i)(\b[\w.-]*(?:token(?!s)|secret|passwd|password|api[_-]?key|apikey|access[_-]?key|private[_-]?key|credential)[\w.-]*\"?\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;&}\"']+)")
# Well known key shapes.
_SHAPES = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),                 # OpenAI, Anthropic (sk-ant-...), OpenRouter (sk-or-...)
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),                   # Hugging Face
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),            # GitHub
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}"),              # GitLab
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),          # Slack
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                    # AWS access key id
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),                # Google API key
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),  # a JWT
]
# user:password@ inside a URL
_URL_CRED = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
# A long unbroken token that mixes letters and digits (40 or more characters): a key nobody named.
_LONG = re.compile(r"\b(?![0-9a-f]{40}\b|[0-9a-f]{64}\b)(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{40,}\b")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def redact(text: str) -> str:
    """The text with every token, key and credential replaced by [redacted]."""
    if not text:
        return text
    t = _BOT_TOKEN.sub(MASK, text)
    t = _BOT_TOKEN_BARE.sub(MASK, t)
    t = _AUTH_HEADER.sub(lambda m: f"{m[1]}{m[2]}{MASK}", t)
    t = _BEARER.sub(lambda m: f"{m[1]} {MASK}", t)
    t = _NAMED.sub(lambda m: m[1] + MASK, t)
    for rx in _SHAPES:
        t = rx.sub(MASK, t)
    t = _URL_CRED.sub(lambda m: f"{m[1]}{MASK}@", t)
    for rx in EXTRA:
        t = rx.sub(MASK, t)
    return _LONG.sub(MASK, t)


def clean(text: str) -> str:
    """Redacted and free of terminal colour codes: what a log line or a command output is shown as."""
    return redact(_ANSI.sub("", text or ""))


def clean_lines(lines, limit: int = 400):
    """Redact each line and cut it to `limit` characters (after redacting, so a cut never leaves half a token)."""
    return [clean(ln.rstrip("\n"))[:limit] for ln in lines]

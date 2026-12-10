"""stack_settings: the local, user-editable settings file (`settings.toml` in the stack folder).

The file is gitignored, so `stack update` never overwrites it. `settings.example.toml` in the repo shows every key. Standard
library only. A missing file, a missing key or a bad value gives the default, so the stack never fails because of this file.

Keys:
  asr_mode          "on-demand" (default) or "always-on". Read by scripts/asr_preload.py on every poll.
  asr_refresh_at    "HH:MM" local time, default 03:30. In always-on mode the ASR pair is unloaded and loaded again then.
  asr_refresh_until "HH:MM" local time, default 05:00. The last time the refresh may still start that night.
  backend           "auto" (default), "cuda", "rocm", "vulkan", "sycl" or "cpu". The GPU backend (scripts/gpu.py): which engine build
                    `stack fetch` makes, which PyTorch wheels `stack install` asks for, and how the card's memory is read.
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MODES = ("on-demand", "always-on")
BACKEND_CHOICES = ("auto", "cuda", "rocm", "vulkan", "sycl", "cpu")
DEFAULTS = {"asr_mode": "on-demand", "asr_refresh_at": "03:30", "asr_refresh_until": "05:00", "backend": "auto"}
_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def path() -> Path:
    return Path(os.environ.get("STACK_SETTINGS") or HERE / "settings.toml")


def valid_time(text: str) -> bool:
    return bool(_HHMM.match(str(text)))


def minutes(text: str) -> int:
    h, m = str(text).split(":")
    return int(h) * 60 + int(m)


def load(file: Path | None = None) -> dict[str, str]:
    """The settings, with the default for anything missing or invalid. Never raises."""
    out = dict(DEFAULTS)
    try:
        data = tomllib.loads((file or path()).read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return out
    if data.get("asr_mode") in MODES:
        out["asr_mode"] = data["asr_mode"]
    if data.get("backend") in BACKEND_CHOICES:
        out["backend"] = data["backend"]
    for key in ("asr_refresh_at", "asr_refresh_until"):
        if valid_time(data.get(key, "")):
            out[key] = data[key]
    if minutes(out["asr_refresh_until"]) <= minutes(out["asr_refresh_at"]):   # the window must stay inside one night
        out["asr_refresh_at"], out["asr_refresh_until"] = DEFAULTS["asr_refresh_at"], DEFAULTS["asr_refresh_until"]
    return out


def set_value(key: str, value: str, file: Path | None = None) -> None:
    """Write one key and keep the rest of the file (comments too). A missing file is made from settings.example.toml."""
    target = file or path()
    if target.exists():
        text = target.read_text()
    else:
        example = HERE / "settings.example.toml"
        text = example.read_text() if example.exists() else ""
    line = f'{key} = "{value}"'
    pattern = re.compile(rf"^{re.escape(key)}\s*=.*$", re.M)
    text = pattern.sub(line, text, count=1) if pattern.search(text) else text.rstrip("\n") + f"\n{line}\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)

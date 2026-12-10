"""swapmerge: merge an overlay's llama-swap fragment into the template, as text. Standard library only.

The template keeps one layout (the dashboard reads it without a YAML library): top level keys at column 0, the entries of `macros`,
`models` and `groups` at two spaces, one key per line, lists on one line. A fragment has the same layout and holds any of the three
sections. For each entry of the fragment:

  * an entry whose name is in the template's section replaces that entry (its comment lines above it go with it);
  * a new name is added at the end of the section.

So an overlay adds its own models and groups, and redefines a public group when it adds members to it. Every other top level key of the
fragment is an error: the overlay changes models, macros and groups only.
"""

from __future__ import annotations

import re

SECTIONS = ("macros", "models", "groups")
_TOP = re.compile(r"^([A-Za-z_][\w-]*):")
_ENTRY = re.compile(r'^  "?([^"\s:#][^":]*?)"?:(\s|$)')


def split(text: str) -> list[tuple[str | None, list[str]]]:
    """[(top level key or None for the lines before the first key, lines)]."""
    out: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in text.splitlines(keepends=True):
        mo = _TOP.match(line)
        if mo:
            out.append((mo[1], [line]))
        else:
            out[-1][1].append(line)
    return out


def entries(lines: list[str]) -> tuple[list[str], list[tuple[str, list[str]]], list[str]]:
    """(the section's key line, [(entry name, lines with the comments above it)], trailing blank or comment lines)."""
    head, body = lines[:1], lines[1:]
    items: list[tuple[str, list[str]]] = []
    pending: list[str] = []
    for line in body:
        mo = _ENTRY.match(line)
        if mo:
            items.append((mo[1], pending + [line]))
            pending = []
        elif items and line.startswith("    ") and not pending:
            items[-1][1].append(line)
        else:
            pending.append(line)
    return head, items, pending


def merge(template: str, fragment: str) -> str:
    frag = {k: v for k, v in split(fragment) if k is not None}
    bad = [k for k in frag if k not in SECTIONS]
    if bad:
        raise ValueError(f"an overlay llama-swap fragment may only hold {', '.join(SECTIONS)}, not {', '.join(bad)}")
    parts = split(template)
    have = {k for k, _ in parts}
    missing = [k for k in frag if k not in have]
    if missing:
        raise ValueError(f"the template has no {', '.join(missing)} section for the overlay to merge into")
    out: list[str] = []
    for key, lines in parts:
        if key not in frag:
            out += lines
            continue
        head, items, tail = entries(lines)
        _, extra, _ = entries(frag[key])
        index = {name: i for i, (name, _) in enumerate(items)}
        added: list[tuple[str, list[str]]] = []
        for name, block in extra:
            if name in index:
                items[index[name]] = (name, block)
            else:
                added.append((name, block))
        # blank lines at the end of the section stay at its end, after the added entries
        trail = []
        while tail and not tail[-1].strip():
            trail.insert(0, tail.pop())
        body = [line for _, block in items for line in block] + tail
        if added and body and not body[-1].endswith("\n"):
            body[-1] += "\n"
        body += [line for _, block in added for line in block]
        out += head + body + trail
    return "".join(out)

# The overlay: your machine's own parts

The public stack holds what every machine shares. Your machine also has its own parts: an address, a model download that only you may
name, an extra service, a workload that must not be killed while it runs. An **overlay** is a folder, usually its own private git
repository, that adds those parts through fixed hooks. You never edit a public file, so `git pull` and `stack update` stay clean.

`tests/fixtures/overlay/` is a complete small example. The tests use it, so it always works.

## Turning it on

Name the folder in `stack.local.toml` at the root of the checkout (git ignores that file):

```
overlay = "~/stack-overlay"
```

`STACK_OVERLAY=<folder>` in the environment wins over that line, and `STACK_LOCAL=<file>` names another local file. A relative path is
taken from the checkout. Without an overlay the stack runs as published.

## What the overlay folder holds

```
<overlay>/
  overlay.toml              manifest additions and the hooks
  llama-swap/llama-swap.yaml  a fragment: your llama-swap macros, models and groups
  scripts/                  busy hooks (Python modules)
  router/                   extra texzel-sr plugins (Python modules)
  dashboard/                dashboard plugins (a .py module, and .js or .css for the page)
  ...                       anything [root] links points at
```

## overlay.toml

The stack reads `manifest.toml`, then `overlay.toml`, then `stack.local.toml`, and merges them: a table merges key by key, and any
other value (a string, a number, a list) replaces the one before. So `[stack] host = "10.0.0.5"` changes the host and keeps the root,
and `[services.myapp]` adds a service.

Besides any manifest table, `overlay.toml` may have these:

| Table | Keys | Meaning |
| --- | --- | --- |
| `[hooks]` | `busy = ["module", ...]` | Modules in `<overlay>/scripts`. Each has `busy(base_url) -> str or None`: a reason when a job runs on the card that a llama-swap restart or a full unload would kill. Optional `BUSY_LABEL` (the job's name in messages) and `GUARDED_MODELS` (llama-swap models whose own unload is guarded too) |
| | `router_plugins = ["module", ...]` | Modules in `<overlay>/router`, loaded by the router after `box_plugin` (`ROUTER_PLUGINS` set by hand wins) |
| | `dashboard = ["module", ...]` | Modules in `<overlay>/dashboard` with `register(reg)` (services/dashboard/README.md, "Plugins") |
| `[leases.<kind>]` | `holds`, `label`, `say`, `max_idle_s`, `max_total_s` | A whole card lease kind: a job that takes the card alone. `holds` is the refusal reason, `label` and `say` are the dashboard's words. While one is open, `gpu-guard.sh` refuses every model whose `GPU_GUARD_ROLE` is not `<kind>` |
| `[root]` | `links = {"path under the root" = "path in the overlay"}` | Symlinks that `bin/stack install` makes in the stack root, for files your fragment names (`{root}/templates/...`). An existing file that is not the link is never replaced |
| | `exclude = ["folder/", ...]` | Folders your machine keeps in the root outside git. `install` writes them, and the links, into `.git/info/exclude`, so the checkout stays clean for `stack update` |
| `[reclaim]` | `extra_suffixes = [".ext"]` | More file suffixes that `stack reclaim` counts as model files |

Every hook name must have its module, and a hook named with no overlay set is an error, so a typo fails at once.

## The llama-swap fragment

`<overlay>/llama-swap/llama-swap.yaml` uses the template's own layout (top level keys at column 0, entries at two spaces, one key per
line, lists on one line). It may hold `macros`, `models` and `groups` only. For each entry:

* a new name is added at the end of its section;
* a name the template already has replaces that entry in place, with its comment lines (this is how you add a member to a public group).

The same placeholders work as in the template: `{root}`, `{engine:NAME}`, `{model:NAME}`, `{svc:NAME}`, `${PORT}`.

## A busy hook

```python
BUSY_LABEL = "an image render"
GUARDED_MODELS = ("imagegen",)

def busy(base: str = "http://127.0.0.1:8090") -> str | None:
    ...   # read your markers and llama-swap's /running; never ask the model's own routes (that starts it)
```

`bin/stack restart llama-swap`, `bin/stack unload` (all, or a guarded model), `bin/stack update`, the update's model reload, the ASR
preload, the voice lease, the router's `/idle` and the TTS device choice all ask the busy hooks. The refusal names `BUSY_LABEL`.
`tests/fixtures/overlay/scripts/render_lease.py` is a full hook with marker files.

## Rules

* An overlay adds and overrides. It never needs a change to a public file; if it seems to, open an issue for a new hook instead.
* Keep secrets out of the overlay too: tokens belong in the services' `*.env` files (mode 600, git ignored).
* `bin/stack update` updates the public checkout only. Update the overlay with `git pull` in its own folder, then `bin/stack install`.

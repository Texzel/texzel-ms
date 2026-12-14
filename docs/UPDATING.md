# Updating

`bin/stack update` moves the checkout to a new version only when that version is in a signed release list. Without that check, whoever can
write to the git remote could run code on the machine.

The list follows TUF (The Update Framework), a format for signed update metadata. Four roles, each with its own key, sign it. Every file
has a version number and an expiry date. The `texzel-release` tool of texzel-updates writes it, and `scripts/release_check.py` reads it with
python-tuf, the reference client.

```mermaid
flowchart TD
    A["stack update"] --> B["read the signed list from the first mirror that answers"]
    B -->|"bad signature, older version, expired, changed file"| X["refuse: nothing changes"]
    B --> C["take the newest release of the channel, or the --to commit"]
    C -->|"commit not listed, or its tree hash differs"| X
    C --> D["save the old version, move, install, up, reload, check"]
    D -->|"check fails"| E["go back to the old version"]
```

## What is checked

1. The list is read against the root in `scripts/update_root.json`. It never comes from a mirror. The signatures, the version numbers (a list
   that goes back to an older version is refused), the expiry dates and the hash of every file are checked.
2. Without `--to`, the newest release of the channel is the target. Commits on origin that nobody released are not offered.
3. The target commit must be listed, and its git tree hash must equal the listed one. `--to` a commit that is not listed is refused.
4. Then the move works as it did before. The old version is saved, the check runs, and a failure goes back by itself. `--rollback` needs no list.

A release is a target `ms/<channel>/texzel-ms-<version>.json` that holds `{"commit": "...", "tree": "..."}`. The publisher makes the file with
`tools/release_target.sh REV VERSION [OUTDIR]`, then lists it with `texzel-release stage` and `add` (see texzel-updates).

## Commands

| Command | What it does |
| --- | --- |
| `stack update` | Move to the newest signed release of the channel |
| `stack update --to REV` | Move to that commit, if it is a signed release |
| `stack update --dry-run` | Say what would happen and whether the version is verified |
| `stack update --unverified` | Skip the signed list check. It prints a warning and marks the update UNVERIFIED in `logs/update/update.log` |
| `stack update --offline DIR` | Read the git bundle `DIR/texzel-ms.bundle` and the signed list `DIR/texzel-updates.tar` instead of the network |
| `stack update --offline DIR --accept-stale` | The same, when the list has expired. Signatures, versions and hashes are still checked. The output says "Freshness not checked" |
| `stack update --rollback` | Go back to the saved version |

## An update with no network

On a machine with network, make the folder. Put it on a USB stick.

```
git bundle create /media/usb/texzel-ms.bundle --all
texzel-release bundle --repo repo /media/usb/texzel-updates.tar
```

On the offline machine:

```
bin/stack update --offline /media/usb
```

The list expires 7 days after it was last signed, and `texzel-release bundle` refuses to pack an expired one. A stick that sat in a drawer for a
month needs `--accept-stale`, which you give on purpose.

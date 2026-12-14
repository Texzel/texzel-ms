# Behaviour on failure and limits

```mermaid
flowchart TD
    REQ["a model is asked for"] --> GU{"gpu-guard.sh:<br/>budget free?"}
    GU -->|yes| RUN["start the model"]
    GU -->|"no, after 20 s"| REF["guard refuses<br/>exit 75"]
    RUN -->|"dies while loading"| DIE["llama-swap 500<br/>exited prematurely"]
    REF --> NR["router reads no room"]
    DIE --> NR
    subgraph L["the ladder, per chunk or stage"]
        direction LR
        T1["1. retry once<br/>after 10 s"] --> T2["2. a smaller model<br/>if one is named"] --> T3["3. the processor<br/>if one is named"] --> T4["4. 503 no room<br/>the caller asks again"]
    end
    NR --> L
```

* When there is not enough memory, the guard refuses and the router climbs the ladder above, one rung per chunk or stage. Rungs 2 and 3 need a
  model named in the router's environment (`ASR_SMALLER_MODEL`, `ASR_CPU_MODEL` and others); the public template names none for speech.
  The router never unloads or kills anything. The full ladder: [docs/OOM-LADDER.md](OOM-LADDER.md).
* When a model crashes, a direct call gets llama-swap's 500. Through the router a chunk is tried again after 2 s, then answers 502
  `asr_failed`, never an empty text. llama-swap stays up and starts the model again on the next request.
* A short memo is slow. The staged layout (one group on the card at a time) loads each stage again for every job, so a short memo
  with speakers and translation takes 30 to 37 s instead of 3.5 s. Long recordings pay it once. Change the groups in
  `templates/llama-swap/llama-swap.yaml`.
* `stack update` refuses, and changes nothing, when the signed list cannot be read, has expired, went back to an older version, is not
  signed by the trusted root, names a changed file, or does not list the commit. No mirror set also refuses. The text says why and names
  `--unverified`, the way out at your own risk.
* The shipped root `scripts/update_root.json` is the Texzel update root (version 1, made on 11 December 2026). To use your own release
  list instead, set `[updates] root` and `mirrors` in `stack.local.toml`.
* The check reads the list and the small release file only. It does not touch a service, the card or the model files, which keep their
  size and SHA256 pins in `manifest.toml`.
* The MMS aligner (`mms-fa`) is CC BY-NC 4.0, non-commercial only, and never fetched unless named. Parakeet is CC BY 4.0
  and needs a credit (`CREDITS.md`).
* Windows or macOS, more than one GPU, profile files for cards under 8 GB (see [Choosing a configuration by GPU memory](../README.md#choosing-a-configuration-by-gpu-memory)) and authentication on port
  8090 are not done. For authentication, use docs/MTLS.md or a firewall.

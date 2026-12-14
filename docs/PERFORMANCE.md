# GPU memory and performance

## Where the numbers come from

* [M12] was measured on the RTX 3060 12 GB, with the whole card.
* [Mcap] was measured on the same RTX 3060, with a holder program that left only the tier's free memory (7,815, 5,767 or 3,719 MiB),
  2026-11-28, one run each. Those runs used the Cohere Transcribe 1 quants of that day, not Cohere 2. Fit is real; speed is the
  3060's, so a real smaller card is slower.
* [C] was computed from the model sizes in `profiles/budgets.toml`, not measured. The usable limit of a card is its size minus the
  driver's share and a margin, which is about 2.9, 5.0 and 7.0 GB for 4, 6 and 8 GB.

| | No GPU | 4 GB (Small) | 6 GB (Compact) | 8 GB (Balanced) | 12 GB (Full) | 16 GB or more |
| --- | --- | --- | --- | --- | --- | --- |
| **Settings** | `backend = "cpu"`; overlay: omniASR 1B Q8, Gemma 4 E2B | overlay: omniASR 1B Q8, Gemma 4 E2B; the `asr` group swaps (one model on the card) | overlay: Gemma 4 E2B in the text group, bge-m3 on the CPU | published layout; `[stack] min_vram_mb = 7500` in `stack.local.toml` | published layout | published layout; optionally an overlay fragment that makes the groups non exclusive |
| **Speech models** | omniASR 1B Q8 and Cohere on the CPU | omniASR 1B Q8 (2,250 MiB peak), then Cohere 2 Q4 (1,860) for English chunks [C] | omniASR 3B Q4 with Cohere 2 Q4: 4,586 MiB peak [C] | the same pair [C] | the same pair [M12] | the same pair |
| **Text models** | Gemma 4 E2B on the CPU | Gemma 4 E2B (1,600 MiB peak) | Gemma 4 E2B | Gemma 4 E4B, bge-m3, bge-reranker | the same | the same |
| **Layout** | none | staged, one model at a time | staged | staged | staged: 5.4 GB peak for 30 minutes [M12] | staged, or all loaded: 10,913 MiB peak [M12] |
| **ASR mode** | on-demand | on-demand | on-demand | on-demand or always-on | always-on | always-on |
| **Works** | memos and long jobs, slowly; speakers on the CPU | memos, long jobs, speakers, translation; English read again by Cohere | everything; voice with Piper, one language at a time (Cohere 2 plus E2B: 3,460 MiB [C]) | everything; English voice set 6,798 MiB [C], Kokoro when there is room | everything [M12] | everything, with no reload between stages |
| **Does not** | voice (70 s a turn [Mcap]) | voice (11 to 13 s a turn [Mcap]) | Kokoro on the card | voice for any language at once with Gemma 4 E4B (8,636 MiB [C]) | | |
| **Speed** | memo 33 s warm; 3 minutes of audio in 602 s [Mcap] | memo 12.6 s warm; 30 minutes in 359 s [Mcap] | memo 1.4 s warm; 30 minutes in 190 s [Mcap] | memo 1.8 s warm; 30 minutes in 199 s [Mcap] | memo 2.4 s warm; 30 minutes in 203.5 s [M12] | 30 minutes in 197 s, all loaded [M12] |
| **Quality** | as Small | Tamil CER 9.5 instead of 7.8; English as Full; Gemma E2B | speech as Full; Gemma E2B scored 43 of 60 against 46 for E4B | as Full | the reference | as Full |
| **On the CPU** | everything | the router, VAD, Piper | the router, VAD, bge-m3, Piper | the router, VAD, Piper when Kokoro does not fit | the router, VAD, Piper | the router, VAD |

* The quality figures [M12] are character error rates on 50 public clips per language and Gemma's score on 30 owner style
  questions. If a tier's pair does not fit at run time, the ladder takes omniASR 1B Q8 (when named) or the CPU.
* The [Mcap] speed times on 4 and 6 GB used omniASR 1B Q8 with Cohere 1 Q6_K. The layouts above, with Cohere 2, are not measured
  yet.

## Performance

Measured by the maintainers on one machine with an NVIDIA RTX 3060 12 GB (Linux), 2026-11 and 2026-12. The raw results are in the
maintainers' deployment notes, which are not public yet. The memory figures are also in `profiles/budgets.toml`.

CER and WER are the character and word error rates in percent. The real time factor is compute time over audio length (0.028
means 1 hour of audio in about 100 s). FLEURS is Google's public speech test set.

| What | Result |
| --- | --- |
| 30 minute recording, speakers and translation, staged layout | 203.5 s, peak 5,401 MiB (everything loaded together: 197.0 s, peak 10,913 MiB) |
| 30 minute recording, transcript only, warm (omniASR 3B Q4 with Cohere Transcribe 1) | 102.4 s (Whisper large v3 on the same card: 73.7 s) |
| 20 s memo, transcript only, cold / warm | 12.3 s / 2.4 s |
| 20 s memo, all stages, cold | 36.6 s |
| Cold load: omniASR 3B Q4 / Cohere Transcribe 1 Q8 / Gemma E4B | 4.27 s / 4.27 s / 5.27 s (median of 3) |
| VRAM after an unload | 1 MiB, freed within 0.02 s; 20 jobs in a row left 0 MiB behind |
| Cohere Transcribe 2 (Q4_K, Q5_K layers), FLEURS English | CER 1.7, WER 4.7, real time factor 0.028, peak 1,860 MiB |

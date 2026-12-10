#!/usr/bin/env python3
"""Run the real model once on a WAV file and print the speed and the text: parakeet/.venv/bin/python probe.py MODEL_DIR WAV [--record OUT.json]
--record writes the raw sherpa-onnx result (tokens, timestamps, durations, log probs) as a test fixture."""
import json
import sys
import time
from pathlib import Path

import parakeet

d, wav = Path(sys.argv[1]), Path(sys.argv[2])
parakeet.MODEL_DIR = d
samples = parakeet.read_wav(wav.read_bytes())
t = time.time()
parakeet.recognizer()
load = time.time() - t
t = time.time()
text, pieces, duration = parakeet.decode(samples)
run = time.time() - t
print(f"audio {duration:.2f}s load {load:.2f}s decode {run:.2f}s RTFx {duration / run:.1f}")
print(text)
print([(w["word"], w["start"], w["end"]) for w in parakeet.build_words(pieces)][:12])
if "--record" in sys.argv:
    r = parakeet.recognizer().create_stream()
    r.accept_waveform(parakeet.RATE, samples)
    parakeet.recognizer().decode_stream(r)
    res = r.result
    out = {"text": res.text, "tokens": list(res.tokens), "timestamps": list(res.timestamps),
           "durations": list(getattr(res, "durations", []) or []), "ys_log_probs": list(getattr(res, "ys_log_probs", []) or []),
           "duration": duration}
    Path(sys.argv[sys.argv.index("--record") + 1]).write_text(json.dumps(out, indent=1))

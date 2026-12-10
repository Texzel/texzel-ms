"""Kitten TTS 0.8 nano on the processor, through onnxruntime (WP-V5 follow up, 2026-11-28).

The model is the int8 ONNX file of KittenML/kitten-tts-nano-0.8-int8 (Apache-2.0, 24 MB). The steps follow the KittenML package
(kittenml.kittentts_legacy): espeak-ng turns the text into IPA with stress marks, each IPA character is one token of a fixed table,
the voice is a style vector picked by the text length from voices.npz, and the model answers 24 kHz audio with a tail of 5,000
samples to cut. Needs numpy, onnxruntime, phonemizer and espeakng-loader in services/tts/.venv (the loader carries libespeak-ng and
its data, so no system package is needed). The session is built once and kept, so a sentence costs the run only.
"""

import json
import os
import re
import threading
from pathlib import Path

SAMPLE_RATE = 24000
TAIL = 5000
_PAD = "$"
_PUNCT = ';:,.!?¡¿—…"«»"" '
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_IPA = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
SYMBOLS = {s: i for i, s in enumerate([_PAD] + list(_PUNCT) + list(_LETTERS) + list(_IPA))}


def token_ids(ipa):
    """Token ids of an IPA string: words and punctuation split and joined by single spaces, unknown characters dropped, then the
    start (0), the end mark (10) and a pad (0)."""
    spaced = " ".join(re.findall(r"\w+|[^\w\s]", ipa))
    return [0] + [SYMBOLS[c] for c in spaced if c in SYMBOLS] + [10, 0]


class Kitten:
    def __init__(self, folder, onnx_name, voices_name="voices.npz", config_name="config.json", phonemize=None, session=None):
        import numpy as np
        folder = Path(folder)
        cfg = json.loads((folder / config_name).read_text())
        self.aliases, self.priors = cfg.get("voice_aliases", {}), cfg.get("speed_priors", {})
        self.voices = np.load(folder / voices_name)
        if session is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(os.environ.get("TTS_KITTEN_THREADS", "4"))
            session = ort.InferenceSession(str(folder / onnx_name), opts, providers=["CPUExecutionProvider"])
        self.session = session
        self.phonemize = phonemize or self._espeak()
        self.lock = threading.Lock()   # the phonemizer is not thread safe

    @staticmethod
    def _espeak():
        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
        backend = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
        return lambda text: backend.phonemize([text])[0]

    def voice_names(self):
        return list(self.aliases)

    def speak(self, text, voice="Bella", speed=1.0):
        """(int16 mono PCM bytes, sample rate) for one piece of text."""
        import numpy as np
        name = self.aliases.get(voice, voice)
        if name not in self.voices.files:
            raise ValueError(f"Kitten has no voice {voice!r}; it has: {', '.join(self.aliases) or ', '.join(self.voices.files)}")
        with self.lock:
            ipa = self.phonemize(text)
        ids = np.array([token_ids(ipa)], dtype=np.int64)
        style = self.voices[name][min(len(text), self.voices[name].shape[0] - 1):][:1]
        run = {"input_ids": ids, "style": style, "speed": np.array([speed * self.priors.get(name, 1.0)], dtype=np.float32)}
        audio = np.asarray(self.session.run(None, run)[0][..., :-TAIL]).reshape(-1)
        return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes(), SAMPLE_RATE

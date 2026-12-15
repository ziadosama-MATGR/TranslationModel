"""sherpa-onnx text-to-speech, one voice per language.

A voice folder holds either a Piper-format (VITS) model or Supertonic (it has tts.json).
"""
import numpy as np

from .arabic_numbers import spell_numbers


class Tts:
    def __init__(self, config: dict, root) -> None:
        self.dir = root / config["dir"]
        self.voices = config["voices"]
        self.num_threads = config["num_threads"]
        self.supertonic = config["supertonic"]
        self._loaded: dict = {}

    def available(self) -> list[str]:
        return [lang for lang, name in self.voices.items() if (self.dir / name).is_dir()]

    def load(self, lang: str):
        if lang not in self._loaded:
            import sherpa_onnx

            folder = self.dir / self.voices.get(lang, "missing")
            if (folder / "tts.json").is_file():
                model = self._supertonic_model(sherpa_onnx, folder)
            else:
                model = self._vits_model(sherpa_onnx, folder, lang)
            self._loaded[lang] = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model))
        return self._loaded[lang]

    def _vits_model(self, sherpa_onnx, folder, lang: str):
        models = list(folder.glob("*.onnx"))
        if not models:
            raise FileNotFoundError(f"no TTS voice for '{lang}' (run scripts/download_models.py --langs {lang})")
        vits = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(models[0]),
            tokens=str(folder / "tokens.txt"),
            data_dir=str(folder / "espeak-ng-data"),
        )
        return sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=self.num_threads)

    def _supertonic_model(self, sherpa_onnx, folder):
        parts = {name: str(folder / f"{name}.int8.onnx")
                 for name in ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")}
        supertonic = sherpa_onnx.OfflineTtsSupertonicModelConfig(
            **parts,
            tts_json=str(folder / "tts.json"),
            unicode_indexer=str(folder / "unicode_indexer.bin"),
            voice_style=str(folder / "voice.bin"),
        )
        return sherpa_onnx.OfflineTtsModelConfig(supertonic=supertonic, num_threads=self.num_threads)

    def synthesize(self, text: str, lang: str) -> tuple[bytes, int]:
        """Return (PCM16 mono bytes, sample rate)."""
        engine = self.load(lang)
        if lang == "ar":
            text = spell_numbers(text)
        if (self.dir / self.voices[lang] / "tts.json").is_file():
            import sherpa_onnx

            options = sherpa_onnx.GenerationConfig()
            options.sid = self.supertonic["voice"]
            options.num_steps = self.supertonic["num_steps"]
            options.extra = {"lang": lang}
            audio = engine.generate(text, options)
        else:
            audio = engine.generate(text)
        samples = np.clip(np.asarray(audio.samples, dtype=np.float32), -1.0, 1.0)
        return (samples * 32767).astype("<i2").tobytes(), audio.sample_rate

"""faster-whisper speech recognition with language ID restricted to supported languages."""
import contextlib
import logging
from dataclasses import dataclass

import numpy as np

WINDOW_SAMPLES = 30 * 16000  # Whisper processes audio in 30 s windows
SILENCE_RMS = 0.003  # quieter than this is treated as no speech
COMPUTE_TYPES = {"cuda": "int8_float16", "cpu": "int8"}
log = logging.getLogger("matgr")


@dataclass
class AsrResult:
    text: str
    lang: str
    lang_confidence: float
    ok: bool  # False: ask the speaker to repeat, do not guess
    reason: str = "low_confidence"  # why not ok


def restrict_languages(all_probs, supported) -> tuple[str | None, float]:
    """Best supported language and its share of the supported probability mass."""
    probs = {lang: p for lang, p in all_probs or [] if lang in supported}
    total = sum(probs.values())
    if total <= 0:
        return None, 0.0
    best = max(probs, key=probs.get)
    return best, probs[best] / total


def speech_only(audio: np.ndarray) -> np.ndarray | None:
    """Cut the silence around the speech; None if there is no speech at all.

    Given silence or noise, Whisper invents stock phrases ("شكرا", "thank you"), so it
    must never see audio without speech.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(audio, VadOptions(speech_pad_ms=300))
    return audio[spans[0]["start"] : spans[-1]["end"]] if spans else None


@contextlib.contextmanager
def encode_once(model, audio: np.ndarray):
    """Reuse the encoder output between language detection and transcription.

    faster-whisper runs the encoder for each, which doubles the delay. The first output is
    valid for both only when the audio fits one window. Callers must not share the model
    between threads while this is active (the gateway runs one utterance at a time).
    """
    if audio.size > WINDOW_SAMPLES:
        yield
        return
    original, cache = model.encode, []

    def cached(features):
        if not cache:
            cache.append(original(features))
        return cache[0]

    model.encode = cached
    try:
        yield
    finally:
        del model.encode  # back to the class method


class Asr:
    def __init__(self, config: dict, supported: list[str], root) -> None:
        from faster_whisper import WhisperModel

        def load(path):
            full = root / path
            if not full.is_dir():
                raise FileNotFoundError(f"Whisper model not found: {full} (run scripts/download_models.py)")
            devices = ["cuda", "cpu"] if config["device"] == "auto" else [config["device"]]
            for device in devices:
                try:
                    model = WhisperModel(str(full), device=device, compute_type=COMPUTE_TYPES[device])
                    # Warm up: missing GPU libraries or memory only show at the first inference.
                    list(model.transcribe(np.zeros(16000, dtype=np.float32), language="en")[0])
                    log.info("Whisper %s on %s", full.name, device)
                    return model
                except Exception as exc:
                    if device == devices[-1]:
                        raise
                    log.warning("Whisper on %s failed (%s), trying the next device", device, type(exc).__name__)

        self.supported = supported
        self.beam_size = config["beam_size"]
        self.threshold = config["confidence_threshold"]
        self.min_logprob = config["min_avg_logprob"]
        self.model = load(config["model"])
        self.driver_model = load(config["driver_model"]) if config.get("driver_model") else self.model

    def transcribe(self, audio: np.ndarray, lang: str | None, side: str) -> AsrResult:
        """audio: float32 mono 16 kHz. lang=None means detect it."""
        if audio.size == 0 or float(np.sqrt(np.mean(audio**2))) < SILENCE_RMS:
            return AsrResult("", lang or "", 0.0, ok=False, reason="no_speech")
        audio = speech_only(audio)
        if audio is None:
            return AsrResult("", lang or "", 0.0, ok=False, reason="no_speech")

        model = self.driver_model if side == "driver" else self.model
        options = dict(beam_size=self.beam_size, condition_on_previous_text=False, without_timestamps=True)
        confidence = 1.0
        if lang is None:
            with encode_once(model, audio):
                # segments is lazy: nothing is decoded until it is iterated.
                segments, info = model.transcribe(audio, language=None, **options)
                lang, confidence = restrict_languages(info.all_language_probs, self.supported)
                if lang is None or confidence < self.threshold:
                    return AsrResult("", lang or "", confidence, ok=False)
                if lang != info.language:
                    segments, _ = model.transcribe(audio, language=lang, **options)
                segments = list(segments)
        else:
            segments = list(model.transcribe(audio, language=lang, **options)[0])

        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return AsrResult("", lang, confidence, ok=False)
        logprob = sum(s.avg_logprob for s in segments) / len(segments)
        return AsrResult(text, lang, confidence, ok=logprob >= self.min_logprob)

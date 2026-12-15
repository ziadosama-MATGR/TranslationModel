"""One utterance: ASR + language ID -> translation -> TTS (summary.md section 2.1)."""
import time
from dataclasses import dataclass

import numpy as np

from .session import Session
from .translate import TranslationError

OTHER_SIDE = {"passenger": "driver", "driver": "passenger"}


@dataclass
class Outcome:
    message: dict          # "result" or "retry", ready to send
    audio: bytes = b""     # PCM16 mono for the output side


class Pipeline:
    def __init__(self, asr, translator, tts, config: dict) -> None:
        self.asr = asr
        self.translator = translator
        self.tts = tts
        self.default_passenger_lang = config["default_passenger_lang"]
        self.lock_passenger_lang = config["lock_passenger_lang"]

    def process(self, session: Session, side: str, utt_id: str, pcm: bytes) -> Outcome:
        """Blocking; run in a worker thread."""
        audio = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        timings = {}

        if side == "driver":
            src = session.driver_lang
        else:
            src = session.passenger_lang if self.lock_passenger_lang else None

        start = time.perf_counter()
        heard = self.asr.transcribe(audio, src, side)
        timings["asr"] = _ms(start)
        if not heard.ok:
            return Outcome({"type": "retry", "utt_id": utt_id, "reason": heard.reason, "timings_ms": timings})

        if side == "passenger":
            if session.passenger_lang is None or not self.lock_passenger_lang:
                session.passenger_lang = heard.lang
            tgt = session.driver_lang
        else:
            tgt = session.passenger_lang or self.default_passenger_lang

        start = time.perf_counter()
        try:
            translated = self.translator.translate(heard.text, heard.lang, tgt)
        except TranslationError:
            return Outcome({"type": "retry", "utt_id": utt_id, "reason": "translation_failed", "timings_ms": timings})
        timings["mt"] = _ms(start)

        start = time.perf_counter()
        speech, rate = self.tts.synthesize(translated, tgt)
        timings["tts"] = _ms(start)

        message = {
            "type": "result",
            "utt_id": utt_id,
            "out_side": OTHER_SIDE[side],
            "src_lang": heard.lang,
            "src_text": heard.text,
            "tgt_lang": tgt,
            "tgt_text": translated,
            "lang_confidence": round(heard.lang_confidence, 3),
            "audio": {"codec": "pcm16", "rate": rate},
            "timings_ms": timings,
        }
        return Outcome(message, speech)


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)

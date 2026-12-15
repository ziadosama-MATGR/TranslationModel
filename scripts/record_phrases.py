"""Record test phrases with their correct text, for tests/compare_asr.py.

    python scripts/record_phrases.py ar        # saves to tests/phrases/ar/

Edit SENTENCES to match how your drivers really speak.
"""
import sys
import wave
from pathlib import Path

import sounddevice as sd

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000

SENTENCES = {
    "ar": [
        "عايز تروح فين يا فندم؟",
        "البحر على بعد خمس دقايق من هنا",
        "هستناك قدام الفندق الساعة تمانية",
        "حضرتك نسيت الشنطة بتاعتك",
        "الأوضة رقم ميتين وأربعتاشر",
        "إحنا وصلنا، خلي بالك وإنت نازل",
        "المطعم قافل دلوقتي، هيفتح الساعة سبعة",
        "تحب أنادي لك دكتور؟",
        "معلش، ممكن تقول تاني؟",
        "الأجرة خمسين جنيه",
        "اركب من الناحية التانية",
        "مفيش مشكلة، أنا هوصلك",
        "الشاطئ الخاص ورا حمام السباحة",
        "استنى هنا خمس دقايق وراجع لك",
        "إنت من أنهي بلد؟",
    ],
    "en": [
        "Where is the beach, please?",
        "I forgot my bag in room two hundred and fourteen.",
        "Please stop here, I need a doctor.",
        "Can you take us to the Italian restaurant at eight o'clock?",
        "How much do I owe you?",
    ],
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lang = sys.argv[1] if len(sys.argv) > 1 else "ar"
    if lang not in SENTENCES:
        sys.exit(f"add sentences for '{lang}' to SENTENCES first")
    folder = ROOT / "tests" / "phrases" / lang
    folder.mkdir(parents=True, exist_ok=True)

    print("For each sentence: press Enter, read it naturally, press Enter again. Type s to skip, q to quit.")
    for i, sentence in enumerate(SENTENCES[lang], 1):
        target = folder / f"{i:02d}.wav"
        if target.exists():
            continue
        # An Arabic-capable window (Windows Terminal, VS Code) shows the text properly.
        answer = input(f"\n{i}. {sentence}\n   Enter to record: ").strip().lower()
        if answer == "q":
            return
        if answer == "s":
            continue
        chunks: list[bytes] = []
        with sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16",
                               callback=lambda data, *_: chunks.append(bytes(data))):
            input("   recording... Enter to stop ")
        with wave.open(str(target), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(b"".join(chunks))
        target.with_suffix(".txt").write_text(sentence, encoding="utf-8")
    print(f"\nsaved in {folder}")


if __name__ == "__main__":
    main()

"""Compare speech recognition models on the same recordings.

Each <name>.wav (16 kHz mono 16-bit) needs <name>.txt with the words actually said.

    python tests/compare_asr.py tests/phrases/ar small egy-turbo --lang ar

Model names are folders in models/whisper/. WER/CER: share of words/characters
wrong, lower is better. Arabic spelling variants are not counted as errors.
"""
import argparse
import re
import statistics
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARABIC = str.maketrans("أإآٱىةؤئ", "اااايهوي")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[ً-ٰٟـ]", "", text)  # diacritics and tatweel
    text = text.translate(ARABIC)
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def distance(a, b) -> int:
    """Edit distance between two sequences."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path}: must be 16 kHz mono 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--lang", default="ar")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--show", type=int, default=0, help="print the first N transcripts")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    clips = [(p, p.with_suffix(".txt")) for p in sorted(args.folder.glob("*.wav"))]
    clips = [(read_wav(w), t.read_text(encoding="utf-8-sig").strip()) for w, t in clips if t.exists()]
    if not clips:
        sys.exit("no <name>.wav + <name>.txt pairs found")

    from faster_whisper import WhisperModel

    compute = "int8_float16" if args.device == "cuda" else "int8"
    seconds = sum(len(a) for a, _ in clips) / 16000
    print(f"{len(clips)} clips, {seconds:.0f} s of audio, device {args.device}")
    for name in args.models:
        model = WhisperModel(str(ROOT / "models/whisper" / name), device=args.device, compute_type=compute)
        list(model.transcribe(np.zeros(16000, dtype=np.float32), language=args.lang)[0])  # warm up
        word_errors = words = char_errors = chars = 0
        times = []
        for i, (audio, reference) in enumerate(clips):
            start = time.perf_counter()
            segments, _ = model.transcribe(audio, language=args.lang, beam_size=5,
                                           condition_on_previous_text=False, without_timestamps=True)
            heard = " ".join(s.text.strip() for s in segments)
            times.append(time.perf_counter() - start)
            ref, hyp = normalize(reference), normalize(heard)
            word_errors += distance(ref.split(), hyp.split())
            words += len(ref.split())
            char_errors += distance(ref, hyp)
            chars += len(ref)
            if i < args.show:
                print(f"  said : {reference}\n  heard: {heard}")
        print(f"{name:>24}: WER {word_errors / words:6.1%}  CER {char_errors / chars:6.1%}  "
              f"median {statistics.median(times):.2f} s  max {max(times):.2f} s", flush=True)
        del model


if __name__ == "__main__":
    main()

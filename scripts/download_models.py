"""Download the PoC models into ./models (run once).

    python scripts/download_models.py                     # ar, en, zh voices
    python scripts/download_models.py --langs all         # all 8 voices
    python scripts/download_models.py --whisper small      # for a machine without a GPU
"""
import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

MODELS = Path(__file__).resolve().parents[1] / "models"

# Check each voice's licence before any commercial use (summary.md section 9).
VOICES = {
    "ar": "sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
    "en": "vits-piper-en_US-amy-medium",
    "zh": "vits-piper-zh_CN-huayan-medium",
    "fr": "vits-piper-fr_FR-siwis-medium",
    "de": "vits-piper-de_DE-thorsten-medium",
    "ru": "vits-piper-ru_RU-irina-medium",
    "es": "vits-piper-es_ES-davefx-medium",
    "it": "vits-piper-it_IT-paola-medium",
}
VOICE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{}.tar.bz2"

LLM_REPO = "unsloth/gemma-4-E2B-it-GGUF"
LLM_FILE = "gemma-4-E2B-it-Q4_K_M.gguf"
# Egyptian driver model. No declared licence: evaluation only (see README).
DRIVER_REPO = "Marwan101/whisper-large-v3-turbo-egyptian-arabic-ct2-int8"


def get_voice(name: str) -> None:
    target = MODELS / "tts" / name
    if target.is_dir():
        print(f"voice {name}: already present")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.parent / f"{name}.tar.bz2"
    print(f"voice {name}: downloading", flush=True)
    urllib.request.urlretrieve(VOICE_URL.format(name), archive)
    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(target.parent, filter="data")
    archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--langs", default="ar,en,zh", help="comma list, or 'all'")
    parser.add_argument("--whisper", default="large-v3-turbo", help="faster-whisper model size")
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    langs = list(VOICES) if args.langs == "all" else args.langs.split(",")
    for lang in langs:
        get_voice(VOICES[lang])

    repo = (
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
        if args.whisper == "large-v3-turbo"
        else f"Systran/faster-whisper-{args.whisper}"
    )
    print(f"whisper {args.whisper}: downloading", flush=True)
    snapshot_download(repo, local_dir=MODELS / "whisper" / args.whisper)

    turbo = MODELS / "whisper" / "large-v3-turbo"
    if args.whisper == "large-v3-turbo":
        print("egyptian driver model: downloading", flush=True)
        driver = MODELS / "whisper" / "egy-turbo-marwan"
        snapshot_download(DRIVER_REPO, local_dir=driver)
        # The export lacks this file; without it faster-whisper assumes the wrong audio features.
        shutil.copy(turbo / "preprocessor_config.json", driver)

    if not args.skip_llm:
        print(f"llm {LLM_FILE}: downloading", flush=True)
        hf_hub_download(LLM_REPO, LLM_FILE, local_dir=MODELS / "llm")
    print("done")


if __name__ == "__main__":
    main()

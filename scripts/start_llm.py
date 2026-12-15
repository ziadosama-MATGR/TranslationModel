"""Start llama-server for translation on 127.0.0.1:8080.

    python scripts/start_llm.py                  # fit as much as possible on the GPU
    python scripts/start_llm.py --gpu-layers 0   # CPU only
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# GPU memory (MiB) left free for the two speech models the gateway loads.
SPEECH_VRAM_MIB = 2200
UNSLOTH = Path.home() / ".unsloth/llama.cpp/build/bin/Release/llama-server.exe"


def build_command(model: str | None = None, port: int = 8080, gpu_layers: int | None = None) -> list[str]:
    model = model or str(ROOT / "models/llm/gemma-4-E2B-it-Q4_K_M.gguf")
    exe = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server") or (str(UNSLOTH) if UNSLOTH.exists() else None)
    if not exe:
        sys.exit("llama-server not found: set LLAMA_SERVER to its full path, or use Ollama")
    if not Path(model).is_file():
        sys.exit(f"model not found: {model} (run scripts/download_models.py)")

    command = [exe, "-m", model, "--host", "127.0.0.1", "--port", str(port),
               "-c", "2048", "--jinja", "--reasoning-budget", "0"]
    if gpu_layers is None:
        command += ["--fit-target", str(SPEECH_VRAM_MIB)]
    else:
        command += ["-ngl", str(gpu_layers)]
    if gpu_layers == 0:
        command += ["--device", "none"]
    return command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--gpu-layers", type=int, default=None, help="default: fit to free VRAM")
    args = parser.parse_args()
    try:
        sys.exit(subprocess.call(build_command(args.model, args.port, args.gpu_layers)))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

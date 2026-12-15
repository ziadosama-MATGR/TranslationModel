# MATGR translator: laptop proof of concept

Server plus a laptop "vehicle unit", as planned in [summary.md](summary.md) section 4.

## Setup (once)

Needs 64-bit Python 3.11+ and either llama.cpp's `llama-server` or Ollama.

```bash
uv venv .venv --python 3.13          # or: py -3.13 -m venv .venv
uv pip install --python .venv -r requirements.txt
.venv/Scripts/python scripts/download_models.py     # about 6 GB
```

## Run

`.venv/Scripts/python scripts/run_demo.py` runs everything in one window (server logs go to
`logs/`); quitting the client stops it all. Or use three terminals, from the project root:

```bash
.venv/Scripts/python scripts/start_llm.py           # translation model, port 8080
.venv/Scripts/python -m server.main                 # gateway, port 8000
.venv/Scripts/python -m client_sim.client           # the "vehicle"
```

Hold `P` to talk as the passenger (played to the driver, **right** ear) and `D` to talk
as the driver (played to the passenger, **left** ear). `N` = new passenger, `Q`/`Esc` = quit.
Keys are captured even when the window is not focused.

Use headphones, so the microphone does not pick up the playback.
`--list-devices`, `--mic-passenger`, `--mic-driver` and `--output` choose devices.

A GPU is used automatically when it works. Other programs using GPU memory slow the
pipeline down or push it to the CPU.

## Test

```bash
.venv/Scripts/python -m pytest                      # protocol and state machine, fake models
.venv/Scripts/python tests/run_batch.py             # recorded phrases against the running server
```

Put recordings in `tests/phrases/<lang>/<name>.wav` (16 kHz mono 16-bit). Accuracy of
meaning must be judged by native speakers from `batch_results.csv`, which holds transcripts.
`--clients N` simulates several vehicles.

## Settings

`server/config.yaml`: languages, confidence thresholds, model paths, translation endpoint.
Record the model sizes used next to every latency result.

## First measurements (2026-12-13, earlier models)

Laptop with Quadro T2000 (4 GB) and 6 cores; Whisper `small`, Qwen3.5-4B Q4_K_M, medium
Piper voices; localhost; 9 synthetic ar/en/zh phrases.

| Median | CPU only | GPU |
|---|---|---|
| Speech recognition | 4.9 s | 0.8 s |
| Translation | 5.5 s | 2.5 s |
| Speech synthesis | 0.3 s | 0.2 s (CPU) |
| Release to audio | 10.8 s | 3.5 s |

These show speed only. Synthetic speech says nothing about accuracy with real speakers.

## Speech and translation models (2026-12-14)

Word error rate on 60 dialect Egyptian clips (Casablanca test set, beam 5; its licence is
non-commercial, so it was used only for this comparison and is not part of the project).

| Model | WER | Licence |
|---|---|---|
| Whisper `small` | 68% | MIT |
| Whisper `large-v3-turbo` | 50% | MIT |
| **Marwan101 Egyptian turbo** (in use, driver side) | **39%** | **none declared** |
| mohammedaly22 Egyptian code-switching turbo | 49% | MIT |
| oddadmix dialectal turbo v2 | 49% | Apache 2.0 |

Translation: Gemma 4 E2B (Apache 2.0) read the Egyptian test sentences better than Qwen3.5-4B
and Gemma 3 4B, and was about four times faster than Qwen.

Compare models on your own recordings:

```bash
.venv/Scripts/python scripts/record_phrases.py ar
.venv/Scripts/python tests/compare_asr.py tests/phrases/ar large-v3-turbo egy-turbo-marwan
```

Both speech models and the translator need about 4 GB of GPU memory, so close other GPU programs.

## Arabic voice

Supertonic 3 (speaker 0), chosen by ear over the Piper `kareem` voice, the same voice with
vowel marks added, and Nabra-82M. Weights are OpenRAIL-M, which restricts some uses.
It takes about 1.4 s per sentence on this CPU, against 0.3 s for Piper. Digits are written
out as Arabic words before synthesis (`server/arabic_numbers.py`).

## Choices where the plan was silent

- Driver speaks before any passenger language is known: translate to English (`default_passenger_lang`).
- The first detected passenger language is reused until `new_passenger` (`lock_passenger_lang`).
  A wrong first detection stays until `N` is pressed.
- `result` carries `audio: {codec, rate}`, because each voice has its own sample rate.
- `retry` reasons: `no_speech`, `low_confidence`, `too_short`, `translation_failed` (output not in the target alphabet). The client plays a two-beep prompt.
- One vehicle's utterance is processed at a time on the models; others wait.

## Not done yet

- Opus (summary.md section 10, step 4). The server accepts 16 kHz PCM16 only.
- Spoken "please repeat" / "no connection" prompts (beeps for now).
- A licensed Egyptian speech model that matches the unlicensed one now in use.
- Authentication and TLS: keep the server on a trusted network only.
- Licence check of each voice and model (summary.md section 9).

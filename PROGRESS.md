# Progress (laptop PoC) - saved 2026-12-15

## State
Laptop PoC implemented and working end to end (server, client sim, run_demo). pytest: 34 passed.
Last measured (synthetic phrases): language ID 9/9, ASR median 1.8 s, MT 1.7 s, TTS ~1.0 s, release-to-audio median 4.3 s, max 5.9 s (limit 5 s, one Chinese phrase over).

## Run
    d:
    cd \Projects\TranslationDemo
    .venv\Scripts\python scripts\run_demo.py --save-audio debug_audio
Hold P = passenger, D = driver, N = new passenger, Q/Esc = quit. Close Blender/GPU apps first.
Delete `debug_audio/` afterwards (it holds your voice).

## Choices
- ASR: large-v3-turbo (passenger), egy-turbo-marwan (driver, Egyptian; WER 38.8% vs 49.9%). Silero VAD gate stops "شكرا" hallucinations on silence.
- MT: Gemma 4 E2B via llama-server, Egyptian glossary in server/translate.py.
- TTS: Supertonic 3 (Arabic voice A, num_steps 8), digits spelled as Arabic words (server/arabic_numbers.py); Piper for en/zh.
- Python: 64-bit venv at .venv (sherpa-onnx pinned <2). PowerShell is blocked by policy; use Bash.

## Open items
- User's own-mic test pending: does "شكرا" still appear? If so, inspect the matching wav in debug_audio.
- egy-turbo-marwan has NO declared licence: need permission or a replacement before commercial use.
- Arabic SA_miro/SA_dii voices are non-commercial; excluded.
- Translation quality only spot-checked, not verified by a native speaker.
- Delay: one phrase over 5 s; try lower Supertonic num_steps if needed.
- Only en, zh, ar voices downloaded.
- Never use window-title taskkill (probably closed the user's terminal earlier).

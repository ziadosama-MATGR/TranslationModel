# MATGR In-Vehicle Translator: Server-Based Pipelines and Laptop Proof of Concept

**Purpose:** Define the two server-based designs (Raspberry Pi CM4 + server and ESP32-S3 + server), and a laptop demo that proves the whole pipeline before any vehicle hardware is bought. The demo is built so the same server and protocol move unchanged onto the real hardware.

**Status:** Proof-of-concept plan. Model choices, prices and latencies are starting points and must be measured.

---

## 1. Concept

All AI runs on a MATGR-owned server (on-site per resort, or central). The vehicle unit only:

1. Detects push-to-talk (PTT) on the driver or passenger side.
2. Records that side's microphone.
3. Streams the audio to the server.
4. Plays the translated audio returned by the server on the opposite side's speaker.

```text
 VEHICLE UNIT                                   MATGR SERVER
 ------------                                   ------------
 PTT (driver / passenger)                       Gateway (WebSocket)
 Mic capture  ──── audio over 4G / Wi-Fi ────▶  Session state (per vehicle)
                                                 ASR + language ID (Whisper)
                                                 Translation (local LLM)
                                                 TTS
 Speaker playback ◀── translated audio ───────  Result + timings
```

Why a server: no per-minute cloud fees, bigger models (better Egyptian Arabic), tourist audio stays on MATGR infrastructure, and very cheap vehicle hardware.

---

## 2. Server pipeline (shared by both vehicle designs)

### 2.1 Processing steps per utterance

```text
PTT released
   │
   ▼
1. Receive audio (16 kHz mono PCM16; Opus later)
   │
2. Speech recognition + language ID
   - Passenger side: detect language, restricted to supported set
   - Driver side: language fixed from vehicle settings (no detection)
   │
3. Confidence check
   - Low confidence → return "please repeat" prompt, do not guess
   │
4. Store passenger language for the session (first good detection)
   │
5. Translate text (source → target language)
   │
6. Text-to-speech in the target language
   │
7. Send audio + text + timings back to the vehicle, tagged with output side
```

### 2.2 Suggested PoC software stack

| Function | PoC choice | Notes |
|---|---|---|
| Gateway | Python, FastAPI + WebSocket | One connection per vehicle |
| ASR + language ID | `faster-whisper` (Whisper large-v3 or large-v3-turbo) | Use `info.all_language_probs` and keep only supported languages |
| Egyptian Arabic ASR | Fine-tuned Whisper (community Egyptian models, later your own) | Driver side only, since the driver language is known |
| Translation | Local LLM via Ollama or llama.cpp (e.g. Qwen or Gemma family, 7–9B, quantized) | Prompt with tourism context; output MSA for Arabic speech |
| TTS | sherpa-onnx with Piper-format voices | Check each voice's license; Piper engine itself is now GPL-3.0 |
| Session store | In-memory dict (PoC), Redis later | `vehicle_id → {driver_lang, passenger_lang, last_seen}` |
| Logging | Timings only, no audio stored | Privacy default |

### 2.3 Restricting language ID (important)

Short tourist phrases are easy to misidentify. Only accept languages the product supports:

```python
SUPPORTED = ["ar", "en", "zh", "fr", "de", "ru", "es", "it"]

segments, info = model.transcribe(audio, language=None)
probs = {lang: p for lang, p in info.all_language_probs if lang in SUPPORTED}
best_lang = max(probs, key=probs.get)
confidence = probs[best_lang] / sum(probs.values())

if confidence < CONFIDENCE_THRESHOLD:      # start at 0.80, tune on test data
    return ask_to_repeat()
# If best_lang differs from what Whisper used, transcribe again with language=best_lang
```

### 2.4 Translation prompt (starting point)

```text
You translate short spoken sentences between a shuttle/golf-cart driver and a
tourist at an Egyptian resort. Translate from {src} to {tgt}.
Keep names, places, numbers and times exactly. Be short and polite.
If the target is Arabic, use clear Modern Standard Arabic.
Output only the translation.

Text: {text}
```

---

## 3. Communication protocol (same for laptop, Pi and ESP32)

WebSocket, one connection per vehicle. JSON for control messages, binary frames for audio.

### 3.1 Vehicle → server

| Message | Payload |
|---|---|
| `hello` | `{"type":"hello","vehicle_id":"GC-012","driver_lang":"ar","fw":"0.1.0"}` |
| `ptt_start` | `{"type":"ptt_start","side":"passenger","utt_id":"u42","codec":"pcm16","rate":16000}` |
| audio | Binary frames, 20–40 ms each |
| `ptt_end` | `{"type":"ptt_end","utt_id":"u42"}` |
| `new_passenger` | `{"type":"new_passenger"}` (resets passenger language) |
| `set_driver_lang` | `{"type":"set_driver_lang","lang":"ar"}` |

### 3.2 Server → vehicle

| Message | Payload |
|---|---|
| `result` | `{"type":"result","utt_id":"u42","out_side":"driver","src_lang":"de","src_text":"...","tgt_lang":"ar","tgt_text":"...","timings_ms":{"asr":420,"mt":380,"tts":250}}` |
| audio | Binary frames for playback on `out_side` |
| `play_end` | `{"type":"play_end","utt_id":"u42"}` |
| `retry` | `{"type":"retry","utt_id":"u42","reason":"low_confidence"}` → device plays a short "please repeat" prompt |
| `error` | `{"type":"error","code":"...","msg":"..."}` |

### 3.3 Rules

- Only one side active at a time; the device locks the other PTT until `play_end`.
- Recording timeout: 30 s (configurable).
- If the connection is down, the device plays a "no connection" tone and does not record.
- Audio is not stored on the server by default.

---

## 4. Laptop proof of concept

### 4.1 Setup

Run everything on one laptop: the server, plus a Python client that behaves like the vehicle unit.

| Real hardware | Laptop stand-in |
|---|---|
| Passenger PTT button | Hold `P` key |
| Driver PTT button | Hold `D` key |
| Two microphones | One headset mic (or two USB headsets for realism) |
| Driver speaker | Headphones, **right** channel |
| Passenger speaker | Headphones, **left** channel |
| 4G / Wi-Fi link | `ws://localhost:8000` (later the server's LAN IP) |
| Small display | Console output: languages, state, timings |

Routing each side to a separate headphone channel shows that the speaker routing logic works before the real amplifier exists.

### 4.2 Folder structure

```text
matgr-translator-poc/
├── server/
│   ├── main.py            # FastAPI WebSocket gateway
│   ├── session.py         # per-vehicle state (driver/passenger language)
│   ├── asr.py             # faster-whisper + restricted language ID
│   ├── translate.py       # LLM translation (Ollama / llama.cpp)
│   ├── tts.py             # sherpa-onnx voices per language
│   └── config.yaml        # supported languages, thresholds, model paths
├── client_sim/
│   ├── client.py          # laptop "vehicle": keys = PTT, mic, L/R playback
│   └── audio_io.py        # sounddevice capture/playback helpers
├── tests/
│   ├── phrases/           # recorded test phrases per language (wav)
│   └── run_batch.py       # replays wav files, logs accuracy + latency
└── README.md
```

### 4.3 Client state machine (laptop now, Pi/ESP32 later)

```text
READY ──P pressed──▶ RECORD_PASSENGER ──P released──▶ WAIT_SERVER
READY ──D pressed──▶ RECORD_DRIVER    ──D released──▶ WAIT_SERVER
WAIT_SERVER ──result──▶ PLAYBACK (driver or passenger side) ──play_end──▶ READY
WAIT_SERVER ──retry──▶ play "please repeat" ──▶ READY
any state ──error / timeout──▶ ERROR ──▶ READY
```

### 4.4 Python packages (PoC)

```text
server:  fastapi, uvicorn, faster-whisper, sherpa-onnx, numpy, pyyaml, httpx (for Ollama)
client:  websockets, sounddevice, numpy, pynput (key hold detection)
other:   Ollama (or llama.cpp server) with the chosen translation model
```

GPU is optional for the PoC; a laptop CPU works with smaller Whisper models, just slower. Record which model sizes you used with each latency result.

### 4.5 What the PoC must prove

| Test | Pass criterion (initial target) |
|---|---|
| Passenger language detection | Correct on ≥ 95% of test phrases, or a safe retry |
| Egyptian Arabic driver ASR | Meaning preserved on tourism phrases (judged by native speakers) |
| Translation | Meaning preserved; names, numbers, times unchanged |
| TTS | Understandable to a native listener in each language |
| End-to-end delay | 2–5 s from PTT release to audio start |
| Side routing | Translation always plays on the correct side only |
| Session memory | Passenger language kept until `new_passenger` |
| Connection loss | Client shows/plays "no connection", recovers on reconnect |

Log delay separately for upload, ASR, translation, TTS and download.

### 4.6 Test phrase set

Record real voices (native speakers, including Egyptian drivers), 20–30 phrases per language:

- Greetings, "where are you going?", hotel and restaurant names.
- Numbers, times, room numbers, prices.
- Directions: "turn left", "the beach is 5 minutes away".
- Problems: "I forgot my bag", "please stop here", "I need a doctor".
- Record some with background noise (engine, wind, other people).

Start with Arabic ↔ English and Chinese ↔ English, then add the other languages.

---

## 5. Pipeline A: Raspberry Pi CM4 + server

### 5.1 Vehicle unit

```text
12/24 V vehicle ─▶ Power front-end (fuse, TVS, reverse polarity, buck to 5 V)
                        │
                 Raspberry Pi CM4 on custom carrier
                  ├── I2S audio codec (2 in / 2 out) ─▶ 2-ch Class-D amp ─▶ 2 speakers
                  │        ▲
                  │   2 microphones
                  ├── GPIO ◀── protected inputs ◀── 2 PTT buttons
                  ├── USB/PCIe ─▶ 4G Cat-4 modem + antenna
                  └── DSI/HDMI ─▶ optional 5-inch display
```

### 5.2 Moving from laptop to Pi

| Laptop PoC | Pi CM4 |
|---|---|
| `client.py` with keyboard keys | Same file; replace keys with `gpiozero` button callbacks |
| Headphone L/R channels | Two codec output channels (ALSA device names) |
| `sounddevice` default mic | Codec input channel per side |
| Console status | Display UI or status LEDs |
| `localhost` | Server address over 4G (ModemManager) or resort Wi-Fi, through a VPN |
| Run manually | `systemd` service, auto-start on ignition, watchdog |

**Advantage:** almost no code changes from the laptop. Linux, Python and easy updates.

**Trade-off:** higher unit cost and power than the ESP32, needs a proper shutdown on ignition off (SD/eMMC corruption risk).

---

## 6. Pipeline B: ESP32-S3 + server

### 6.1 Vehicle unit

```text
12/24 V vehicle ─▶ Power front-end (fuse, TVS, reverse polarity, buck to 3.3/5 V)
                        │
                 ESP32-S3 module (16 MB flash, 8 MB PSRAM)
                  ├── I2S ─▶ ES8388 codec (2 in / 2 out) ─▶ 2-ch Class-D amp ─▶ 2 speakers
                  │                ▲
                  │           2 microphones
                  ├── GPIO ◀── protected inputs ◀── 2 PTT buttons (+ LED drivers)
                  ├── UART ─▶ 4G Cat-1 module (e.g. A7670) + antenna, PPP
                  ├── Wi-Fi (resort network when available)
                  └── SPI ─▶ optional small LCD, or status LEDs
```

### 6.2 Firmware building blocks (ESP-IDF)

| Function | ESP-IDF component / approach |
|---|---|
| Audio in/out | I2S driver + ES8388 codec driver (ESP-ADF has examples) |
| Compression | Opus encoder/decoder (ESP-ADF), 16 kHz mono, ~16–24 kbps |
| Network | Wi-Fi first, fall back to 4G via `esp_modem` (PPP) |
| Server link | `esp_websocket_client`, same protocol as section 3 |
| PTT | GPIO interrupts with debounce |
| Buffering | Stream 20–40 ms frames; PSRAM ring buffer for network gaps |
| Updates | OTA with two app partitions and rollback |
| Status | LEDs: ready, recording, waiting, playing, no connection |

### 6.3 Moving from laptop to ESP32

1. Finish the PoC with the laptop client sending **Opus**, not PCM, so the server already handles the device's codec.
2. Build the ESP32 firmware on a dev kit (ESP32-S3 + ES8388 audio board) talking to the same server.
3. Move to the custom PCB once audio quality, latency and reconnection pass.

**Advantage:** lowest unit cost and power, instant boot, no OS to corrupt on power loss. Could later merge with MATGR's telematics device.

**Trade-off:** firmware in C (more effort than Python), simpler UI, cannot run local AI later. All session logic must live on the server.

---

## 7. Comparison

| | Pi CM4 + server | ESP32-S3 + server |
|---|---|---|
| Unit hardware (estimate, see cost sheet) | ~$386 | ~$272 |
| Development effort | Low (reuse Python client) | Medium (ESP-IDF firmware) |
| Boot time | Tens of seconds | About 1 s |
| Power-loss safety | Needs safe shutdown | Robust |
| UI | Full display possible | LEDs or small LCD |
| Future local AI | Limited (CPU only) | No |
| Best for | Fast first vehicle pilot | Volume product |

Both depend on network coverage. Measure 4G and Wi-Fi coverage along every route before deployment.

---

## 8. Server hardware (after the PoC)

- One GPU server per site, or one central server with VPN access.
- Start with a single GPU with 16–24 GB of VRAM; load-test with simulated vehicles (`tests/run_batch.py` running many clients) to find how many vehicles one GPU can serve.
- UPS power, health monitoring, and an automatic restart for the gateway.

---

## 9. Licensing and privacy checklist

- [ ] Whisper / faster-whisper: MIT. Check the license of any fine-tuned Egyptian model.
- [ ] Translation LLM: check the model-weight license allows commercial use.
- [ ] TTS: Piper engine is GPL-3.0 (fine for server use, review if ever shipped in a device); check each voice license.
- [ ] No permanent audio storage by default; text logs only if needed and anonymised.
- [ ] Passenger notice in the vehicle explaining the translation service.
- [ ] Review Egyptian data-protection requirements for storing or transferring personal data.

---

## 10. Next steps

1. Build the laptop PoC (server + client simulator) with Arabic ↔ English and Chinese ↔ English.
2. Record the test phrase set with native speakers and real Egyptian drivers.
3. Measure accuracy and delay; tune the language-ID threshold and translation prompt.
4. Switch the laptop client to Opus and test over a real 4G connection (phone hotspot).
5. Choose Pipeline A for a quick pilot, or go straight to Pipeline B for the product.
6. Get quotes: GPU server, fleet SIM plan, CM4 / ESP32-S3 modules, ES8388, 4G modules.
7. Update the cost sheet with real quotes and decide.

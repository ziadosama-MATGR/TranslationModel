"""FastAPI WebSocket gateway (protocol: summary.md section 3).

    python -m server.main
"""
import asyncio
import contextlib
import json
import logging
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .session import SessionStore

ROOT = Path(__file__).resolve().parents[1]
CHUNK_BYTES = 4096
log = logging.getLogger("matgr")  # timings and codes only: never audio or text


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "server" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_pipeline(config: dict):
    from .asr import Asr
    from .pipeline import Pipeline
    from .translate import Translator
    from .tts import Tts

    tts = Tts(config["tts"], ROOT)
    for lang in tts.available():
        tts.load(lang)  # load up front so the first utterance is not slow
    log.info("TTS voices: %s", ", ".join(tts.available()) or "NONE")
    asr = Asr(config["asr"], config["supported_languages"], ROOT)
    translator = Translator(config["translation"])
    try:
        translator.translate("Hello", "en", "ar")  # warm up: the first request is much slower
    except Exception as exc:
        log.warning("translation model not reachable (%s): start scripts/start_llm.py", type(exc).__name__)
    return Pipeline(asr, translator, tts, config)


def create_app(pipeline, config: dict) -> FastAPI:
    app = FastAPI(title="MATGR translator")
    sessions = SessionStore()
    model_lock = asyncio.Lock()  # one utterance at a time on the models
    languages = config["supported_languages"]
    max_bytes = int(config["max_recording_s"] * 16000 * 2)
    min_bytes = int(config["min_recording_s"] * 16000 * 2)

    @app.websocket("/ws")
    async def vehicle(ws: WebSocket) -> None:
        await ws.accept()
        session = None
        utterance = None  # {"utt_id", "side", "audio"} while recording
        job: asyncio.Task | None = None
        send_lock = asyncio.Lock()

        async def send(message: dict) -> None:
            async with send_lock:
                await ws.send_text(json.dumps(message, ensure_ascii=False))

        async def error(code: str, msg: str, utt_id: str | None = None) -> None:
            extra = {"utt_id": utt_id} if utt_id else {}
            await send({"type": "error", "code": code, "msg": msg, **extra})

        async def process(current: dict) -> None:
            utt_id = current["utt_id"]
            try:
                async with model_lock:
                    start = time.perf_counter()
                    outcome = await asyncio.to_thread(
                        pipeline.process, session, current["side"], utt_id, bytes(current["audio"])
                    )
                    outcome.message["timings_ms"]["server_total"] = round((time.perf_counter() - start) * 1000)
                log.info("%s %s %s %s", session.vehicle_id, utt_id, outcome.message["type"],
                         outcome.message["timings_ms"])
                await send(outcome.message)
                if outcome.message["type"] == "result":
                    async with send_lock:
                        for i in range(0, len(outcome.audio), CHUNK_BYTES):
                            await ws.send_bytes(outcome.audio[i : i + CHUNK_BYTES])
                    await send({"type": "play_end", "utt_id": utt_id})
            except WebSocketDisconnect:
                return
            except Exception as exc:
                log.error("%s utterance %s failed: %s", session.vehicle_id, utt_id, type(exc).__name__)
                with contextlib.suppress(Exception):  # the socket may already be gone
                    await error("pipeline_failed", f"{type(exc).__name__}: {exc}", utt_id)

        try:
            while True:
                packet = await ws.receive()
                if packet["type"] == "websocket.disconnect":
                    break

                if packet.get("bytes") is not None:
                    if utterance and len(utterance["audio"]) < max_bytes:
                        utterance["audio"] += packet["bytes"][: max_bytes - len(utterance["audio"])]
                    continue

                try:
                    msg = json.loads(packet["text"])
                    kind = msg["type"]
                except (ValueError, KeyError, TypeError):
                    await error("bad_message", "expected a JSON object with a 'type'")
                    continue

                if kind == "hello":
                    vehicle_id, lang = msg.get("vehicle_id"), msg.get("driver_lang", "ar")
                    if not vehicle_id or lang not in languages:
                        await error("bad_hello", "need vehicle_id and a supported driver_lang")
                        continue
                    session = sessions.hello(str(vehicle_id), lang)
                    log.info("%s connected", session.vehicle_id)
                elif session is None:
                    await error("no_hello", "send hello first")
                elif kind == "ptt_start":
                    side, utt_id = msg.get("side"), msg.get("utt_id")
                    if side not in ("driver", "passenger") or not utt_id:
                        await error("bad_ptt", "need side and utt_id", utt_id)
                    elif msg.get("codec", "pcm16") != "pcm16" or msg.get("rate", 16000) != 16000:
                        await error("bad_codec", "only pcm16 at 16000 Hz is supported", utt_id)
                    elif utterance or (job and not job.done()):
                        await error("busy", "another utterance is active", utt_id)
                    else:
                        utterance = {"utt_id": utt_id, "side": side, "audio": bytearray()}
                elif kind == "ptt_end":
                    if not utterance or msg.get("utt_id") != utterance["utt_id"]:
                        await error("bad_ptt", "no matching ptt_start", msg.get("utt_id"))
                        continue
                    current, utterance = utterance, None
                    if len(current["audio"]) < min_bytes:
                        await send({"type": "retry", "utt_id": current["utt_id"], "reason": "too_short"})
                    else:
                        job = asyncio.create_task(process(current))
                elif kind == "new_passenger":
                    session.new_passenger()
                elif kind == "set_driver_lang":
                    if msg.get("lang") in languages:
                        session.driver_lang = msg["lang"]
                    else:
                        await error("bad_lang", "unsupported language")
                else:
                    await error("bad_message", f"unknown type: {kind}")
        except WebSocketDisconnect:
            pass
        finally:
            if job:
                job.cancel()

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config = load_config()
    app = create_app(build_pipeline(config), config)
    uvicorn.run(app, host=config["host"], port=config["port"])


if __name__ == "__main__":
    main()

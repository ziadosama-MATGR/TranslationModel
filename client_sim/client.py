"""Laptop "vehicle unit": hold P (passenger) or D (driver) to talk.

    python -m client_sim.client --url ws://localhost:8000/ws

State machine: summary.md section 4.3.
"""
import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets

POST_ROLL_S = 0.2  # keep recording briefly: keys are often released on the last syllable
QUIET_PEAK = 0.05  # loudest sample below this share of full scale: probably the wrong mic

PROMPTS = {"retry": (660, 660), "error": (300, 220), "no_connection": (220, 220, 220)}

READY = "READY"
RECORD = {"passenger": "RECORD_PASSENGER", "driver": "RECORD_DRIVER"}
WAIT_SERVER = "WAIT_SERVER"
PLAYBACK = "PLAYBACK"


class Vehicle:
    """All events arrive through one queue, so no locking is needed.

    mic.active selects the side being recorded; player has start/write/stop/beep.
    """

    def __init__(self, args, mic, player, say=print) -> None:
        self.args = args
        self.mic = mic
        self.player = player
        self.say = say
        self.events: asyncio.Queue = asyncio.Queue()
        self.ws = None
        self.state = READY
        self.side = None
        self.utt_id = None
        self.count = 0
        self.deadline = None
        self.released = 0.0
        self.peak = 0.0
        self.recorded = bytearray()
        self.ready_at = 0.0

    # --- helpers -----------------------------------------------------------
    def set_state(self, state: str, timeout: float | None = None) -> None:
        self.state = state
        if state == READY:
            self.ready_at = time.monotonic()
        self.deadline = time.monotonic() + timeout if timeout else None
        self.say(f"[{state}]")

    async def send(self, message: dict) -> None:
        await self.ws.send(json.dumps(message))

    async def send_frame(self, frame: bytes) -> None:
        samples = np.frombuffer(frame, dtype="<i2")
        if samples.size:
            self.peak = max(self.peak, int(np.abs(samples.astype(np.int32)).max()) / 32768)
        self.recorded += frame
        await self.ws.send(frame)

    def report_recording(self) -> None:
        """What was captured, so microphone problems are visible."""
        seconds = len(self.recorded) / 32000
        self.say(f"  recorded {seconds:.1f} s from the {self.side} mic, loudest {self.peak:.0%}")
        if self.peak < QUIET_PEAK:
            self.say("  microphone very quiet: check the input device and level")
        if self.args.save_audio:
            folder = Path(self.args.save_audio)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{time.strftime('%H%M%S')}_{self.side}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(bytes(self.recorded))
            self.say(f"  saved {path}")

    async def beep(self, side: str, name: str) -> None:
        await asyncio.to_thread(self.player.beep, side, PROMPTS[name])

    async def fail(self, reason: str) -> None:
        side = self.side or "driver"
        self.mic.active = None
        self.utt_id = None
        await asyncio.to_thread(self.player.stop)
        self.set_state("ERROR")
        self.say(f"  {reason}")
        await self.beep(side, "no_connection" if self.ws is None else "error")
        self.side = None
        self.set_state(READY)

    # --- events ------------------------------------------------------------
    async def press(self, side: str, at: float | None = None) -> None:
        # The other button is locked until play_end (this also ignores key repeat).
        # Presses made while locked are dropped, not acted on late.
        if self.state != READY or (at is not None and at < self.ready_at):
            return
        if self.ws is None:
            self.say("  no connection")
            await self.beep(side, "no_connection")
            return
        self.count += 1
        self.side = side
        self.utt_id = f"u{self.count}"
        await self.send({"type": "ptt_start", "side": side, "utt_id": self.utt_id,
                         "codec": "pcm16", "rate": 16000})
        self.peak = 0.0
        self.recorded.clear()
        self.mic.active = side
        self.set_state(RECORD[side], self.args.max_recording)

    async def release(self, side: str) -> None:
        if self.state != RECORD.get(side):
            return
        await asyncio.sleep(POST_ROLL_S)
        self.mic.active = None
        # Frames captured before now may still be queued: send them first.
        await asyncio.sleep(0.05)
        pending = []
        while not self.events.empty():
            event = self.events.get_nowait()
            if event[0] == "frame":
                await self.send_frame(event[1])
            else:
                pending.append(event)
        for event in pending:
            self.events.put_nowait(event)
        self.report_recording()
        await self.send({"type": "ptt_end", "utt_id": self.utt_id})
        self.released = time.monotonic()
        self.set_state(WAIT_SERVER, self.args.timeout)

    async def on_message(self, data) -> None:
        if isinstance(data, bytes):
            if self.state == PLAYBACK:
                await asyncio.to_thread(self.player.write, data)
                self.deadline = time.monotonic() + self.args.timeout
            return

        msg = json.loads(data)
        kind = msg.get("type")
        if msg.get("utt_id") not in (None, self.utt_id):
            return  # late reply for an utterance we already gave up on

        if kind == "result" and self.state == WAIT_SERVER:
            waited = round((time.monotonic() - self.released) * 1000)
            timings = msg.get("timings_ms", {})
            self.say(f"  {msg['src_lang']}: {msg['src_text']}")
            self.say(f"  -> {msg['tgt_lang']} ({msg['out_side']}): {msg['tgt_text']}")
            network = waited - timings.get("server_total", waited)
            self.say(f"  timings ms: {timings}  network={network}  release->result={waited}")
            self.set_state(PLAYBACK, self.args.timeout)
            await asyncio.to_thread(self.player.start, msg["audio"]["rate"], msg["out_side"])
        elif kind == "play_end" and self.state == PLAYBACK:
            await asyncio.to_thread(self.player.stop)
            self.side = self.utt_id = None
            self.set_state(READY)
        elif kind == "retry" and self.state == WAIT_SERVER:
            self.say(f"  please repeat ({msg.get('reason')})")
            await self.beep(self.side, "retry")
            self.side = self.utt_id = None
            self.set_state(READY)
        elif kind == "error":
            await self.fail(f"server error {msg.get('code')}: {msg.get('msg')}")

    async def handle(self, event: tuple) -> bool:
        kind = event[0]
        if kind == "press":
            await self.press(*event[1:])
        elif kind == "release":
            await self.release(event[1])
        elif kind == "frame":
            if self.state in RECORD.values():
                await self.send_frame(event[1])
        elif kind == "message":
            await self.on_message(event[1])
        elif kind == "new_passenger" and self.ws:
            await self.send({"type": "new_passenger"})
            self.say("  new passenger: language reset")
        elif kind == "connected":
            self.ws = event[1]
            await self.send({"type": "hello", "vehicle_id": self.args.vehicle_id,
                             "driver_lang": self.args.driver_lang, "fw": "0.1.0"})
            self.say(f"  connected to {self.args.url}")
            self.set_state(READY)
        elif kind == "disconnected":
            self.ws = None
            if self.state != READY:
                await self.fail("connection lost")
            else:
                self.say("  no connection, retrying")
                await self.beep("driver", "no_connection")
        elif kind == "quit":
            return False
        return True

    async def run(self) -> None:
        while True:
            wait = None if self.deadline is None else max(0.0, self.deadline - time.monotonic())
            try:
                event = await asyncio.wait_for(self.events.get(), wait)
            except asyncio.TimeoutError:
                if self.state in RECORD.values():
                    self.say("  recording limit reached")
                    event = ("release", self.side)
                else:
                    await self.fail("timed out waiting for the server")
                    continue
            try:
                if not await self.handle(event):
                    return
            except websockets.ConnectionClosed:
                self.ws = None
                await self.fail("connection lost")


async def connection(url: str, events: asyncio.Queue) -> None:
    """Keep one WebSocket open, reconnecting with backoff."""
    delay = 1
    while True:
        try:
            async with websockets.connect(url, max_size=None, proxy=None) as ws:
                delay = 1
                events.put_nowait(("connected", ws))
                try:
                    async for data in ws:
                        events.put_nowait(("message", data))
                finally:
                    events.put_nowait(("disconnected",))
        except (OSError, websockets.WebSocketException):
            pass
        await asyncio.sleep(delay)
        delay = min(delay * 2, 10)


def start_keyboard(loop, events: asyncio.Queue):
    from pynput import keyboard

    # Windows virtual key codes, so the keys also work with an Arabic layout.
    keys = {0x50: "p", 0x44: "d", 0x4E: "n", 0x51: "q"}

    def name(key):
        if key == keyboard.Key.esc:
            return "q"
        if sys.platform == "win32":
            return keys.get(getattr(key, "vk", None))
        return (getattr(key, "char", None) or "").lower()

    def emit(*event):
        loop.call_soon_threadsafe(events.put_nowait, event)

    def on_press(key):
        k = name(key)
        if k in ("p", "d"):
            emit("press", "passenger" if k == "p" else "driver", time.monotonic())
        elif k == "n":
            emit("new_passenger")
        elif k == "q":
            emit("quit")

    def on_release(key):
        k = name(key)
        if k in ("p", "d"):
            emit("release", "passenger" if k == "p" else "driver")

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener


def parse_args(argv=None):
    def device(value):
        return int(value) if value.isdigit() else value

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="ws://localhost:8000/ws")
    parser.add_argument("--vehicle-id", default="GC-012")
    parser.add_argument("--driver-lang", default="ar")
    parser.add_argument("--mic-passenger", type=device, default=None)
    parser.add_argument("--mic-driver", type=device, default=None)
    parser.add_argument("--output", type=device, default=None, help="stereo output device")
    parser.add_argument("--max-recording", type=float, default=30)
    parser.add_argument("--timeout", type=float, default=60, help="server reply timeout in seconds")
    parser.add_argument("--save-audio", metavar="FOLDER", help="keep each recording as a wav (for debugging)")
    parser.add_argument("--list-devices", action="store_true")
    return parser.parse_args(argv)


async def amain(args) -> None:
    from .audio_io import Microphone, Player

    loop = asyncio.get_running_loop()
    vehicle = Vehicle(args, None, Player(args.output))
    vehicle.mic = Microphone(
        {"passenger": args.mic_passenger, "driver": args.mic_driver},
        lambda frame: loop.call_soon_threadsafe(vehicle.events.put_nowait, ("frame", frame)),
    )
    listener = start_keyboard(loop, vehicle.events)
    link = asyncio.create_task(connection(args.url, vehicle.events))
    print("Hold P = passenger, hold D = driver, N = new passenger, Q/Esc = quit")
    print("Keys are captured even when this window is not focused.")
    try:
        await vehicle.run()
    finally:
        link.cancel()
        listener.stop()
        vehicle.mic.close()
        vehicle.player.stop()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    if args.list_devices:
        import sounddevice

        print(sounddevice.query_devices())
        return
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        pass
    if sys.platform == "win32":
        import msvcrt

        while msvcrt.kbhit():  # do not leak the typed P/D keys into the shell
            msvcrt.getwch()


if __name__ == "__main__":
    main()

"""Client state machine and left/right routing without audio hardware."""
import asyncio
import json

import numpy as np

from client_sim.audio_io import to_stereo
from client_sim.client import READY, Vehicle, parse_args


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(data)


class FakeMic:
    active = None


class FakePlayer:
    def __init__(self):
        self.log = []

    def start(self, rate, side):
        self.log.append(("start", rate, side))

    def write(self, pcm):
        self.log.append(("write", len(pcm)))

    def stop(self):
        self.log.append(("stop",))

    def beep(self, side, freqs):
        self.log.append(("beep", side, len(freqs)))


def run(test):
    async def wrapper():
        vehicle = Vehicle(parse_args([]), FakeMic(), FakePlayer(), say=lambda *_: None)
        socket = FakeSocket()
        await vehicle.handle(("connected", socket))
        await test(vehicle, socket)

    asyncio.run(wrapper())


def message(**fields):
    return ("message", json.dumps(fields))


def test_full_turn_and_lockout():
    async def test(v, ws):
        await v.handle(("press", "passenger"))
        await v.handle(("frame", b"ab"))
        await v.handle(("press", "driver"))  # ignored while recording
        v.events.put_nowait(("frame", b"cd"))  # still queued at release time
        await v.handle(("release", "passenger"))
        assert ws.sent[2:4] == [b"ab", b"cd"]
        assert json.loads(ws.sent[4])["type"] == "ptt_end"

        await v.handle(message(type="result", utt_id="u1", out_side="driver", src_lang="de",
                               src_text="a", tgt_lang="ar", tgt_text="b",
                               audio={"codec": "pcm16", "rate": 22050}, timings_ms={}))
        await v.handle(("message", b"\x00\x00"))
        await v.handle(("press", "driver"))  # locked until play_end
        assert v.state == "PLAYBACK"
        await v.handle(message(type="play_end", utt_id="u1"))
        assert v.state == READY
        assert ("start", 22050, "driver") in v.player.log

    run(test)


def test_retry_and_connection_loss():
    async def test(v, ws):
        await v.handle(("press", "driver"))
        await v.handle(("release", "driver"))
        await v.handle(message(type="retry", utt_id="u1", reason="low_confidence"))
        assert v.state == READY and v.player.log[-1] == ("beep", "driver", 2)

        await v.handle(("press", "driver"))
        await v.handle(("disconnected",))
        assert v.state == READY and v.mic.active is None

        sent = len(ws.sent)
        await v.handle(("press", "driver"))  # no recording without a connection
        assert v.state == READY and len(ws.sent) == sent
        assert v.player.log[-1] == ("beep", "driver", 3)

    run(test)


def test_side_routing():
    mono = np.array([100, -100], dtype="<i2").tobytes()
    passenger = np.frombuffer(to_stereo(mono, "passenger"), dtype="<i2").reshape(-1, 2)
    driver = np.frombuffer(to_stereo(mono, "driver"), dtype="<i2").reshape(-1, 2)
    assert passenger.tolist() == [[100, 0], [-100, 0]]
    assert driver.tolist() == [[0, 100], [0, -100]]


def test_press_made_while_locked_is_dropped():
    async def test(v, ws):
        sent = len(ws.sent)
        await v.handle(("press", "driver", v.ready_at - 1))
        assert v.state == READY and len(ws.sent) == sent

    run(test)

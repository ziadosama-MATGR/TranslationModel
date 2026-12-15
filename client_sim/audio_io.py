"""sounddevice capture and left/right playback. Replaced by ALSA devices on the Pi."""
import threading
from collections import deque

import numpy as np
import sounddevice as sd

CAPTURE_RATE = 16000
FRAME_SAMPLES = 480  # 30 ms
PRE_ROLL_FRAMES = 10  # 300 ms kept from before the press: people start talking early

# Passenger speaker = left channel, driver speaker = right channel.
CHANNEL = {"passenger": 0, "driver": 1}


def to_stereo(pcm: bytes, side: str) -> bytes:
    """Mono PCM16 to stereo PCM16 with sound only on that side's channel."""
    mono = np.frombuffer(pcm, dtype="<i2")
    stereo = np.zeros((mono.size, 2), dtype="<i2")
    stereo[:, CHANNEL[side]] = mono
    return stereo.tobytes()


def tone(freqs, rate: int = CAPTURE_RATE, seconds: float = 0.15, volume: float = 0.25) -> bytes:
    """Beeps separated by short gaps, as mono PCM16."""
    t = np.arange(int(rate * seconds)) / rate
    fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01)
    gap = np.zeros(int(rate * 0.06))
    parts = [np.concatenate([np.sin(2 * np.pi * f * t) * fade, gap]) for f in freqs]
    return (np.concatenate(parts) * volume * 32767).astype("<i2").tobytes()


class Microphone:
    """One always-open input stream per device; frames are delivered only while active.

    The last PRE_ROLL_FRAMES are held in memory and delivered first on activation.
    """

    def __init__(self, devices: dict, on_frame) -> None:
        self.active: str | None = None
        self._streams = {}
        for side, device in devices.items():
            shared = next((s for d, s in self._streams.values() if d == device), None)
            if shared is None:
                shared = sd.RawInputStream(
                    samplerate=CAPTURE_RATE, blocksize=FRAME_SAMPLES, channels=1, dtype="int16",
                    device=device, callback=self._callback(device, devices, on_frame),
                )
                shared.start()
            self._streams[side] = (device, shared)

    def _callback(self, device, devices, on_frame):
        recent: deque[bytes] = deque(maxlen=PRE_ROLL_FRAMES)

        def callback(data, frames, time_info, status):
            side = self.active
            if side and devices[side] == device:
                while recent:
                    on_frame(recent.popleft())
                on_frame(bytes(data))
            else:
                recent.append(bytes(data))

        return callback

    def close(self) -> None:
        for _, stream in self._streams.values():
            stream.close()


class Player:
    """Plays chunks as they arrive on one side's channel."""

    def __init__(self, device=None) -> None:
        self.device = device
        self._stream = None
        self._lock = threading.Lock()

    def start(self, rate: int, side: str) -> None:
        self.stop()
        self._side = side
        self._stream = sd.RawOutputStream(samplerate=rate, channels=2, dtype="int16", device=self.device)
        self._stream.start()

    def write(self, pcm: bytes) -> None:
        """Blocking; call from a worker thread."""
        with self._lock:
            if self._stream:
                self._stream.write(to_stereo(pcm, self._side))

    def stop(self) -> None:
        """Play out what is buffered, then close."""
        with self._lock:
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None

    def beep(self, side: str, freqs) -> None:
        self.start(CAPTURE_RATE, side)
        self.write(tone(freqs))
        self.stop()

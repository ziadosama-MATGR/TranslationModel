"""Protocol and session behaviour with fake models (no downloads needed)."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.asr import AsrResult, encode_once, restrict_languages, speech_only
from server.main import create_app, load_config
from server.pipeline import Pipeline
from server.translate import TranslationError, Translator, clean, wrong_script

SECOND = b"\x10\x00" * 16000


class FakeAsr:
    def __init__(self):
        self.calls = []
        self.detect = "de"
        self.ok = True
        self.reason = "low_confidence"

    def transcribe(self, audio, lang, side):
        self.calls.append((lang, side))
        return AsrResult("hello", lang or self.detect, 0.99, self.ok, self.reason)


class FakeTranslator:
    def translate(self, text, src, tgt):
        return f"{src}>{tgt}:{text}"


class FakeTts:
    def synthesize(self, text, lang):
        return b"\x01\x00" * 5000, 22050


@pytest.fixture
def setup():
    config = load_config()
    asr = FakeAsr()
    app = create_app(Pipeline(asr, FakeTranslator(), FakeTts(), config), config)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "vehicle_id": "GC-1", "driver_lang": "ar"})
        yield ws, asr


def talk(ws, side, utt_id="u1", audio=SECOND):
    ws.send_json({"type": "ptt_start", "side": side, "utt_id": utt_id, "codec": "pcm16", "rate": 16000})
    ws.send_bytes(audio)
    ws.send_json({"type": "ptt_end", "utt_id": utt_id})
    first = ws.receive_json()
    if first["type"] != "result":
        return first, b""
    received = b""
    while True:
        packet = ws.receive()
        if packet.get("bytes"):
            received += packet["bytes"]
        else:
            assert json.loads(packet["text"]) == {"type": "play_end", "utt_id": utt_id}
            return first, received


def test_passenger_speech_goes_to_driver(setup):
    ws, asr = setup
    result, audio = talk(ws, "passenger")
    assert (result["out_side"], result["src_lang"], result["tgt_lang"]) == ("driver", "de", "ar")
    assert result["audio"]["rate"] == 22050 and len(audio) == 10000
    assert asr.calls == [(None, "passenger")]


def test_passenger_language_kept_until_new_passenger(setup):
    ws, asr = setup
    talk(ws, "passenger", "u1")
    asr.detect = "fr"
    assert talk(ws, "passenger", "u2")[0]["src_lang"] == "de"
    assert talk(ws, "driver", "u3")[0]["tgt_lang"] == "de"
    ws.send_json({"type": "new_passenger"})
    assert talk(ws, "passenger", "u4")[0]["src_lang"] == "fr"


def test_driver_first_uses_default_language(setup):
    ws, asr = setup
    result, _ = talk(ws, "driver")
    assert (result["out_side"], result["tgt_lang"]) == ("passenger", "en")
    assert asr.calls == [("ar", "driver")]


def test_low_confidence_asks_to_repeat_and_stores_nothing(setup):
    ws, asr = setup
    asr.ok = False
    assert talk(ws, "passenger")[0]["type"] == "retry"
    asr.ok = True
    assert talk(ws, "driver", "u2")[0]["tgt_lang"] == "en"


def test_too_short_recording(setup):
    ws, asr = setup
    reply, _ = talk(ws, "passenger", audio=b"\x00\x00" * 100)
    assert reply == {"type": "retry", "utt_id": "u1", "reason": "too_short"}
    assert asr.calls == []


def test_bad_messages(setup):
    ws, _ = setup
    ws.send_text("not json")
    assert ws.receive_json()["code"] == "bad_message"
    ws.send_json({"type": "ptt_start", "side": "driver", "utt_id": "u1", "codec": "opus"})
    assert ws.receive_json()["code"] == "bad_codec"
    ws.send_json({"type": "ptt_end", "utt_id": "nope"})
    assert ws.receive_json()["code"] == "bad_ptt"


def test_restrict_languages():
    lang, confidence = restrict_languages([("nl", 0.6), ("de", 0.3), ("en", 0.1)], ["de", "en"])
    assert lang == "de" and confidence == pytest.approx(0.75)
    assert restrict_languages([("nl", 1.0)], ["de"]) == (None, 0.0)


def test_clean_translation():
    assert clean('<think>\nx\n</think>\n"Hello"') == "Hello"


@pytest.mark.parametrize("text, lang, wrong", [
    ("إلى أين تريد الذهاب؟", "en", True),
    ("Where to?", "en", False),
    ("Where to?", "ar", True),
    ("الغرفة 214", "ar", False),
    ("您想去哪里？", "zh", False),
    ("214", "ru", False),
])
def test_wrong_script(text, lang, wrong):
    assert wrong_script(text, lang) is wrong


def test_wrong_language_output_is_never_returned():
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "إلى أين؟"}}]}

    translator = Translator({"base_url": "http://127.0.0.1:1", "model": "x", "timeout_s": 1})
    translator.client.post = lambda *args, **kwargs: Response()
    with pytest.raises(TranslationError):
        translator.translate("إلى أين تريد؟", "ar", "en")


@pytest.mark.parametrize("seconds, runs", [(5, 1), (31, 2)])
def test_encoder_reused_only_within_one_window(seconds, runs):
    class Model:
        calls = 0

        def encode(self, features):
            self.calls += 1
            return features

    model = Model()
    with encode_once(model, np.zeros(seconds * 16000)):
        model.encode(1)
        model.encode(2)
    assert model.calls == runs and "encode" not in vars(model)


@pytest.mark.parametrize("level", [0.0, 0.01, 0.1])
def test_silence_and_noise_are_not_speech(level):
    noise = np.random.default_rng(0).standard_normal(3 * 16000).astype(np.float32) * level
    assert speech_only(noise) is None

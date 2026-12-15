"""Replay recorded phrases against a running server and log accuracy and latency.

Layout: tests/phrases/<lang>/<name>.wav  (16 kHz mono 16-bit), lang = ar, en, zh, ...
Files in the driver language are sent as the driver, all others as a new passenger.

    python tests/run_batch.py --url ws://localhost:8000/ws --clients 1
"""
import argparse
import asyncio
import csv
import json
import statistics
import time
import wave
from pathlib import Path

import websockets

PHRASES = Path(__file__).parent / "phrases"
FIELDS = ["client", "file", "side", "expected_lang", "outcome", "src_lang", "lang_ok",
          "src_text", "tgt_lang", "tgt_text", "asr", "mt", "tts", "server_total", "release_to_audio"]


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path}: must be 16 kHz mono 16-bit")
        return w.readframes(w.getnframes())


async def send_phrase(ws, path: Path, utt_id: str, side: str, timeout: float) -> dict:
    pcm = read_wav(path)
    await ws.send(json.dumps({"type": "ptt_start", "side": side, "utt_id": utt_id,
                              "codec": "pcm16", "rate": 16000}))
    for i in range(0, len(pcm), 960):
        await ws.send(pcm[i : i + 960])
    released = time.perf_counter()
    await ws.send(json.dumps({"type": "ptt_end", "utt_id": utt_id}))

    row, first_audio = {}, None
    while True:
        data = await asyncio.wait_for(ws.recv(), timeout)
        if isinstance(data, bytes):
            first_audio = first_audio or time.perf_counter()
            continue
        msg = json.loads(data)
        if msg["type"] == "result":
            row.update({k: msg[k] for k in ("src_lang", "src_text", "tgt_lang", "tgt_text")})
            row.update(msg["timings_ms"], outcome="result")
        elif msg["type"] == "play_end":
            if first_audio:
                row["release_to_audio"] = round((first_audio - released) * 1000)
            return row
        elif msg["type"] == "retry":
            return {**msg.get("timings_ms", {}), "outcome": "retry"}
        elif msg["type"] == "error":
            return {"outcome": f"error {msg['code']}: {msg['msg']}"}


async def run_client(args, files, number: int) -> list[dict]:
    rows = []
    async with websockets.connect(args.url, max_size=None, proxy=None) as ws:
        await ws.send(json.dumps({"type": "hello", "vehicle_id": f"BATCH-{number}",
                                  "driver_lang": args.driver_lang}))
        for i, path in enumerate(files):
            lang = path.parent.name
            side = "driver" if lang == args.driver_lang else "passenger"
            if side == "passenger":
                await ws.send(json.dumps({"type": "new_passenger"}))
            row = await send_phrase(ws, path, f"u{i}", side, args.timeout)
            # A retry is an acceptable ("safe") result for language detection.
            lang_ok = row.get("outcome") == "retry" or row.get("src_lang") == lang
            row.update(client=number, file=path.name, side=side, expected_lang=lang, lang_ok=lang_ok)
            print(f"{lang}/{path.name}: {row['outcome']} {row.get('src_lang', '')} "
                  f"{row.get('release_to_audio', '-')} ms")
            rows.append(row)
    return rows


async def amain(args) -> None:
    files = sorted(PHRASES.glob("*/*.wav")) if args.dir is None else sorted(Path(args.dir).glob("*/*.wav"))
    if not files:
        raise SystemExit("no wav files found (expected <dir>/<lang>/<name>.wav)")
    results = await asyncio.gather(*(run_client(args, files, n) for n in range(args.clients)))
    rows = [row for client in results for row in client]

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} utterances -> {args.out}")
    print(f"language correct or safe retry: {sum(r['lang_ok'] for r in rows)}/{len(rows)}")
    for key in ("asr", "mt", "tts", "release_to_audio"):
        values = [r[key] for r in rows if key in r]
        if values:
            print(f"{key:>17}: median {statistics.median(values):.0f} ms, max {max(values)} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="ws://localhost:8000/ws")
    parser.add_argument("--dir", help="phrase folder (default tests/phrases)")
    parser.add_argument("--driver-lang", default="ar")
    parser.add_argument("--clients", type=int, default=1, help="simulated vehicles (load test)")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--out", default="batch_results.csv")
    asyncio.run(amain(parser.parse_args()))


if __name__ == "__main__":
    main()

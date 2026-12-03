"""Stream an audio file to the /v1/stream WebSocket in real time and print live scores.

Usage: python scripts/stream_client.py assets/examples/fake_A13_1_LA_E_3237444.wav
       python scripts/stream_client.py clip.wav --url ws://localhost:8000/v1/stream --speed 4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess

import numpy as np


async def main() -> None:
    import websockets
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--url", default="ws://localhost:8000/v1/stream")
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    args = ap.parse_args()
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", args.audio, "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "pipe:1"], capture_output=True, check=True).stdout
    pcm = np.frombuffer(raw, dtype=np.int16)
    chunk = 3200  # 200 ms
    async with websockets.connect(args.url) as ws:
        async def reader():
            async for msg in ws:
                m = json.loads(msg)
                bar = "#" * int(m["p_real"] * 30)
                print(f"t={m['t']:5.1f}s  P(real)={m['p_real']:.3f}  {m['verdict']:4s} |{bar:<30}|", flush=True)
        task = asyncio.create_task(reader())
        for i in range(0, len(pcm), chunk):
            await ws.send(pcm[i:i + chunk].tobytes())
            await asyncio.sleep(chunk / 16000 / args.speed)
        await asyncio.sleep(1.5)
        task.cancel()


if __name__ == "__main__":
    asyncio.run(main())

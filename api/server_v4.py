"""VoiceGuard REST + streaming API.

  GET  /healthz              liveness, model version, runtime, thresholds
  POST /v1/detect            audio file (wav/flac/mp3/m4a/ogg/webm) -> verdict, probability, synthetic segments,
                             0.1 s timeline, quality warnings. ?mode=balanced|strict|paranoid
  POST /v1/triage            audio file -> allow | block | review, with an audit trail of the steps taken
  WS   /v1/stream            raw PCM16 mono 16 kHz in, one JSON verdict out per hop.
                             ?mode=...&hop=0.25..2 (seconds, default 0.5)
  GET  /metrics              Prometheus text format

Run:  uvicorn api.server:app --host 0.0.0.0 --port 8000
Env:  VG_THREADS (default 2)
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.agent import TriageAgent  # noqa: E402
from voiceguard.audio import SR  # noqa: E402
from voiceguard.engine import MODES, Engine, Stream  # noqa: E402
from voiceguard.io import decode  # noqa: E402

MAX_SECONDS = 600
MAX_BYTES = 100 * 1024 * 1024
app = FastAPI(title="VoiceGuard", version="4.0.0", description="Detects and locates AI-generated speech.")
_engine: Engine | None = None
_count: dict[str, float] = defaultdict(float)
_BUCKETS = (50, 100, 250, 500, 1000, 2500, 5000)
_hist: dict[int, int] = defaultdict(int)


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine.load(threads=int(os.environ.get("VG_THREADS", "2")))
    return _engine


@app.get("/healthz")
def healthz():
    e = engine()
    return {"status": "ok", "model_version": e.cfg["version"], "runtime": e.runtime, "modes": {m: e.threshold(m) for m in MODES}}


async def _audio(file: UploadFile) -> np.ndarray:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File larger than 100 MB.")
    try:
        wav = await asyncio.to_thread(decode, data)
    except ValueError as err:
        raise HTTPException(415, str(err)) from None
    if len(wav) < SR // 2:
        raise HTTPException(422, "Audio shorter than 0.5 s.")
    return wav[:MAX_SECONDS * SR]


async def _timed(fn, *args):
    t0 = time.perf_counter()
    _count["requests_total"] += 1
    try:
        out = await fn(*args)
    except HTTPException:
        _count["errors_total"] += 1
        raise
    ms = 1000 * (time.perf_counter() - t0)
    _count["latency_ms_sum"] += ms
    for b in _BUCKETS:
        if ms <= b:
            _hist[b] += 1
    return out


@app.post("/v1/detect")
async def detect(file: UploadFile = File(...), mode: str = Query("balanced")):
    async def work():
        if mode not in MODES:
            raise HTTPException(422, f"mode must be one of {list(MODES)}")
        r = await asyncio.to_thread(engine().analyse, await _audio(file), mode)
        _count[f"verdict_{r.verdict}_total"] += 1
        return {**r.dict(), "runtime": engine().runtime}
    return await _timed(work)


@app.post("/v1/triage")
async def triage(file: UploadFile = File(...)):
    async def work():
        d = await asyncio.to_thread(TriageAgent(engine()).run, await _audio(file))
        _count[f"triage_{d.action}_total"] += 1
        return d.dict()
    return await _timed(work)


@app.websocket("/v1/stream")
async def stream(ws: WebSocket, mode: str = "balanced", hop: float = 0.5):
    if mode not in MODES or not 0.25 <= hop <= 2:
        await ws.close(code=1008)
        return
    await ws.accept()
    s = Stream(engine(), mode, hop)
    try:
        while True:
            pcm = np.frombuffer(await ws.receive_bytes(), dtype="<i2").astype(np.float32) / 32768
            for msg in await asyncio.to_thread(s.push, pcm):
                await ws.send_json(msg)
    except WebSocketDisconnect:
        return


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    lines = [f"voiceguard_{k} {v}" for k, v in _count.items()]
    lines += [f'voiceguard_latency_ms_bucket{{le="{b}"}} {_hist[b]}' for b in _BUCKETS]
    lines.append(f'voiceguard_latency_ms_bucket{{le="+Inf"}} {int(_count["requests_total"] - _count["errors_total"])}')
    return "\n".join(lines) + "\n"

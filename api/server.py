"""VoiceGuard REST + streaming API (serves the newest exported model, models/v3).

  GET  /healthz          liveness + model/runtime info
  POST /v1/detect        multipart audio file (wav/flac/mp3/m4a/ogg/webm...) -> verdict JSON
                         optional ?mode=balanced|strict|paranoid (operating point)
  WS   /v1/stream?mode=  send raw PCM16 mono 16 kHz bytes; every second the server
                         scores the latest 4 s and sends {"t": seconds, "p_real": p}
  GET  /metrics          Prometheus text format (requests, errors, latency histogram)

Run:  uvicorn api.server:app --host 0.0.0.0 --port 8000
Env:  VG_RUNTIME=onnx-int8 (default) | onnx-fp32 | torch
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.audio import CLIP_SAMPLES, SR  # noqa: E402
from voiceguard.inference import MODES, VoiceGuardV2  # noqa: E402

MAX_SECONDS = 60
RUNTIME = os.environ.get("VG_RUNTIME", "onnx-int8")
app = FastAPI(title="VoiceGuard", version="3.0.0",
              description="Detects AI-generated (TTS / voice-conversion) speech.")
_model: VoiceGuardV2 | None = None
_counters: dict[str, float] = defaultdict(float)
_BUCKETS = (50, 100, 250, 500, 1000, 2500, 5000)
_hist = defaultdict(int)


def model() -> VoiceGuardV2:
    global _model
    if _model is None:
        _model = (VoiceGuardV2.torch() if RUNTIME == "torch"
                  else VoiceGuardV2.onnx(int8=RUNTIME != "onnx-fp32"))
    return _model


def decode(data: bytes) -> np.ndarray:
    """Any audio container -> mono float32 16 kHz. soundfile first, ffmpeg fallback."""
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        wav = wav.mean(1)
        if sr != SR:
            from scipy.signal import resample_poly
            g = np.gcd(sr, SR)
            wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
        return wav
    except Exception:
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR),
                            "-f", "f32le", "pipe:1"], input=data, capture_output=True)
        if p.returncode != 0 or not p.stdout:
            raise HTTPException(415, "Could not decode audio. Send wav, flac, mp3, ogg, m4a or webm.")
        return np.frombuffer(p.stdout, dtype=np.float32).copy()


@app.get("/healthz")
def healthz():
    m = model()
    return {"status": "ok", "model_version": m.cfg["version"], "runtime": m.runtime, "run": m.cfg["run"],
            "modes": {k: m.threshold(k) for k in MODES}}


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise HTTPException(422, f"mode must be one of {list(MODES)}")
    return mode


@app.post("/v1/detect")
async def detect(file: UploadFile = File(...), mode: str = Query("balanced")):
    t0 = time.perf_counter()
    _counters["requests_total"] += 1
    try:
        check_mode(mode)
        wav = decode(await file.read())
        if len(wav) < SR // 2:
            raise HTTPException(422, "Audio shorter than 0.5 s.")
        wav = wav[:MAX_SECONDS * SR]
        r = model()(wav, mode=mode)
    except HTTPException:
        _counters["errors_total"] += 1
        raise
    ms = 1000 * (time.perf_counter() - t0)
    _counters["latency_ms_sum"] += ms
    for b in _BUCKETS:
        if ms <= b:
            _hist[b] += 1
    step = max(1, len(r.saliency) // 100)
    return {"p_real": round(r.p_real, 4), "verdict": r.verdict, "score": round(r.score, 4),
            "mode": mode, "threshold": model().threshold(mode), "duration_s": round(len(wav) / SR, 2),
            "windows": r.windows,
            "saliency": {"t": r.saliency_t[::step].round(2).tolist(), "w": r.saliency[::step].round(3).tolist()},
            "latency_ms": round(ms, 1), "model_version": model().cfg["version"], "runtime": model().runtime}


@app.websocket("/v1/stream")
async def stream(ws: WebSocket, mode: str = "balanced"):
    """Sliding-window live scoring: 4 s window, re-scored every 1 s of new audio."""
    if mode not in MODES:
        await ws.close(code=1008)
        return
    th = model().threshold(mode)
    await ws.accept()
    buf = np.zeros(0, dtype=np.float32)
    received, last = 0, 0
    try:
        while True:
            chunk = await ws.receive_bytes()
            pcm = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768
            buf = np.concatenate([buf, pcm])[-CLIP_SAMPLES:]
            received += len(pcm)
            if received - last >= SR and received >= 2 * SR:
                last = received
                s, _ = model().score_windows(buf[None] if len(buf) == CLIP_SAMPLES
                                             else np.tile(buf, CLIP_SAMPLES // len(buf) + 1)[None, :CLIP_SAMPLES])
                p = float(model().calibrate(s[0]))
                await ws.send_json({"t": round(received / SR, 2), "p_real": round(p, 4),
                                    "verdict": "real" if s[0] > th else "fake"})
    except WebSocketDisconnect:
        return


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    lines = [f"voiceguard_{k} {v}" for k, v in _counters.items()]
    cum = 0
    for b in _BUCKETS:
        cum = _hist[b]
        lines.append(f'voiceguard_latency_ms_bucket{{le="{b}"}} {cum}')
    lines.append(f'voiceguard_latency_ms_bucket{{le="+Inf"}} {int(_counters["requests_total"] - _counters["errors_total"])}')
    return "\n".join(lines) + "\n"

"""Decode any audio container to 16 kHz mono float32."""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import SR


def decode(data: bytes) -> np.ndarray:
    """soundfile first, ffmpeg as fallback. Raises ValueError if neither can read it."""
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        wav = wav.mean(1)
        if sr != SR:
            from scipy.signal import resample_poly
            g = np.gcd(sr, SR)
            wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
        return wav
    except Exception:
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                           input=data, capture_output=True)
        if p.returncode != 0 or not p.stdout:
            raise ValueError("Could not decode audio. Send wav, flac, mp3, ogg, m4a or webm.") from None
        return np.frombuffer(p.stdout, dtype=np.float32).copy()


def load(path: str | Path) -> np.ndarray:
    return decode(Path(path).read_bytes())

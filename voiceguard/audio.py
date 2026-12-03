"""NumPy-only audio helpers (no PyTorch), shared by training and the ONNX server."""
from __future__ import annotations

import math

import numpy as np

SR = 16_000
CLIP_SECONDS = 4.0
CLIP_SAMPLES = int(SR * CLIP_SECONDS)  # 64000 samples -> 401 frames
N_FFT, WIN, HOP = 512, 320, 160
N_FILTERS, N_CEPS = 20, 20


def trim_silence(wav: np.ndarray, top_db: float = 35.0, frame: int = 400, hop: int = 160) -> np.ndarray:
    """Remove leading/trailing low-energy audio (energy below peak - top_db).

    ASVspoof 2019 LA has a known shortcut: bona fide and spoofed files differ in
    the length of leading/trailing silence (Mueller et al., ASVspoof Workshop 2021).
    Trimming lets us test whether a detector relies on that artefact.
    """
    if len(wav) < frame:
        return wav
    n = 1 + (len(wav) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    energy = 10 * np.log10(np.mean(wav[idx] ** 2, axis=1) + 1e-10)
    voiced = np.where(energy > energy.max() - top_db)[0]
    if len(voiced) == 0:
        return wav
    start, end = voiced[0] * hop, min(len(wav), voiced[-1] * hop + frame)
    return wav[start:end]


def fix_length(wav: np.ndarray, n: int = CLIP_SAMPLES, offset: int = 0) -> np.ndarray:
    """Crop to n samples, or repeat-pad short clips (standard in ASVspoof work)."""
    if len(wav) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(wav) >= n:
        return wav[offset:offset + n]
    reps = math.ceil(n / len(wav))
    return np.tile(wav, reps)[:n]

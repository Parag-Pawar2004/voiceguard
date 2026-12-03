"""Audio front-end: silence trimming, fixed-length cropping and LFCC features.

LFCC (linear-frequency cepstral coefficients) follow the ASVspoof 2019/2021
baseline recipe: 20 ms Hamming window, 10 ms hop, 512-point FFT, 20 linearly
spaced triangular filters, 20 cepstral coefficients plus deltas and
delta-deltas -> 60 dimensions per frame.
"""
from __future__ import annotations

import numpy as np
import torch

from .audio import CLIP_SAMPLES, CLIP_SECONDS, HOP, N_CEPS, N_FFT, N_FILTERS, SR, WIN, fix_length, trim_silence  # noqa: F401


def _linear_filterbank() -> torch.Tensor:
    n_bins = N_FFT // 2 + 1
    edges = np.linspace(0, n_bins - 1, N_FILTERS + 2)
    bins = np.arange(n_bins)
    fb = np.zeros((N_FILTERS, n_bins), dtype=np.float32)
    for i in range(N_FILTERS):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (bins - lo) / (mid - lo)
        down = (hi - bins) / (hi - mid)
        fb[i] = np.maximum(0, np.minimum(up, down))
    return torch.from_numpy(fb)


def _dct_matrix() -> torch.Tensor:
    n = np.arange(N_FILTERS)
    k = np.arange(N_CEPS)[:, None]
    m = np.cos(np.pi / N_FILTERS * (n + 0.5) * k) * np.sqrt(2.0 / N_FILTERS)
    m[0] *= 1 / np.sqrt(2)
    return torch.from_numpy(m.astype(np.float32))


_FB = _linear_filterbank()
_DCT = _dct_matrix()
_WINDOW = torch.hamming_window(WIN)


def _delta(x: torch.Tensor) -> torch.Tensor:
    """First-order regression delta over time (last axis), width 2 window."""
    pad = torch.nn.functional.pad(x, (2, 2), mode="replicate")
    num = (pad[..., 3:-1] - pad[..., 1:-3]) + 2 * (pad[..., 4:] - pad[..., :-4])
    return num / 10.0


@torch.no_grad()
def lfcc(wav: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Waveform(s) [T] or [B, T] at 16 kHz -> LFCC [60, frames] or [B, 60, frames]."""
    x = torch.as_tensor(wav, dtype=torch.float32)
    single = x.dim() == 1
    if single:
        x = x[None]
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], dim=1)  # pre-emphasis
    spec = torch.stft(x, N_FFT, HOP, WIN, _WINDOW, center=True, return_complex=True)
    power = spec.abs() ** 2                                  # [B, 257, F]
    fbank = torch.log(torch.einsum("fk,bkt->bft", _FB, power) + 1e-8)
    ceps = torch.einsum("cf,bft->bct", _DCT, fbank)          # [B, 20, F]
    d1 = _delta(ceps)
    d2 = _delta(d1)
    out = torch.cat([ceps, d1, d2], dim=1)
    return out[0] if single else out

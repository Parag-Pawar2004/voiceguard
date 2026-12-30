"""Signal measurements that accompany a verdict (NumPy/SciPy only).

These are descriptions of the recording, not the reason for the network's decision: the network
does not use them. Each value is compared with the 5th-95th percentile range of real speech
(`models/v4/config.json`, key `forensics_reference`), so a reader can see what is unusual.
"""
from __future__ import annotations

import numpy as np

from .audio import SR


def _frames(x: np.ndarray, n: int, hop: int) -> np.ndarray:
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    k = 1 + (len(x) - n) // hop
    return x[np.arange(n)[None] + hop * np.arange(k)[:, None]]


def measure(wav: np.ndarray) -> dict[str, float]:
    x = np.asarray(wav, dtype=np.float64)
    fr = _frames(x, 512, 256)
    energy = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    top = np.percentile(energy, 95)
    active = energy > top - 30
    spec = np.abs(np.fft.rfft(fr * np.hanning(512), axis=1)) ** 2
    act = spec[active] if active.any() else spec
    ltas = act.mean(0) + 1e-14
    cum = np.cumsum(ltas) / ltas.sum()
    freqs = np.fft.rfftfreq(512, 1 / SR)
    db = 10 * np.log10(ltas / ltas.max())
    above = np.where(db > -65)[0]
    floor = np.percentile(energy, 5)
    logspec = np.log(act + 1e-10)
    f0 = pitch(x)
    voiced = f0[f0 > 0]
    semis = 12 * np.log2(voiced / np.median(voiced)) if len(voiced) > 5 else np.zeros(1)
    return {
        "snr_db": float(np.clip(top - floor, 0, 90)),
        "clipping_pct": float(100 * (np.abs(x) > 0.999).mean()),
        "bandwidth_hz": float(freqs[above[-1]]) if len(above) else 0.0,
        "rolloff99_hz": float(freqs[np.searchsorted(cum, 0.99)]),
        "high_band_db": float(10 * np.log10(ltas[freqs >= 4000].sum() / ltas.sum() + 1e-12)),
        "pause_pct": float(100 * (~active).mean()),
        "pitch_std_semitones": float(np.clip(semis, -12, 12).std()),
        "voiced_pct": float(100 * (f0 > 0).mean()),
        "spectral_flux": float(np.abs(np.diff(logspec, axis=0)).mean()) if len(logspec) > 1 else 0.0,
    }


def pitch(x: np.ndarray, fmin: float = 65, fmax: float = 400) -> np.ndarray:
    """Autocorrelation pitch track, 40 ms frames every 20 ms. 0 = unvoiced."""
    fr = _frames(x, 640, 320)
    fr = fr - fr.mean(1, keepdims=True)
    n = 2048
    s = np.fft.rfft(fr * np.hanning(640), n, axis=1)
    ac = np.fft.irfft(np.abs(s) ** 2, n, axis=1)[:, :320]
    ac = ac / (ac[:, :1] + 1e-12)
    lo, hi = int(SR / fmax), min(int(SR / fmin), 319)
    lag = lo + ac[:, lo:hi].argmax(1)
    peak = ac[np.arange(len(ac)), lag]
    loud = (fr ** 2).mean(1) > 1e-3 * np.percentile((fr ** 2).mean(1), 95)
    return np.where((peak > 0.45) & loud, SR / lag, 0.0)


LABELS = {
    "snr_db": ("Dynamic range", "dB"), "clipping_pct": ("Clipped samples", "%"),
    "bandwidth_hz": ("Audio bandwidth", "Hz"), "rolloff99_hz": ("99% energy below", "Hz"),
    "high_band_db": ("Energy above 4 kHz", "dB"), "pause_pct": ("Pauses", "%"),
    "pitch_std_semitones": ("Pitch variation", "semitones"), "voiced_pct": ("Voiced frames", "%"),
    "spectral_flux": ("Frame-to-frame change", ""),
}


def compare(values: dict[str, float], reference: dict[str, list[float]]) -> list[dict]:
    """Attach the real-speech 5-95% range to each measurement and mark what falls outside."""
    out = []
    for k, v in values.items():
        name, unit = LABELS[k]
        lo, hi = reference.get(k, [None, None])
        flag = "" if lo is None else "low" if v < lo else "high" if v > hi else ""
        out.append({"id": k, "name": name, "value": round(v, 2), "unit": unit,
                    "typical_real": None if lo is None else [lo, hi], "unusual": flag})
    return out

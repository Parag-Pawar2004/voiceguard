"""Audio degradations for training augmentation and robustness testing.

RawBoost (Tak et al., ICASSP 2022) - three signal-processing perturbations that
mimic channel and device effects without needing any external noise data:
  1. LnL  - linear + non-linear convolutive noise (random band-pass filters
            applied to powers of the signal)
  2. ISD  - impulsive signal-dependent additive noise
  3. SSI  - stationary signal-independent coloured additive noise
Codec / channel effects go through ffmpeg: MP3, Opus, AAC and GSM telephony
(8 kHz narrow-band, the codec used on 2G phone calls).
"""
from __future__ import annotations

import subprocess

import numpy as np
from scipy import signal

SR = 16_000


# ----------------------------------------------------------------- RawBoost --
def _random_fir(rng, n_bands=5, min_f=20, max_f=8000, min_bw=100, max_bw=1000,
                min_coeff=10, max_coeff=100, min_g=0, max_g=0) -> np.ndarray:
    """Sum of random band-pass FIR filters (the RawBoost filter generator)."""
    b_total = 1.0
    for _ in range(n_bands):
        fc = rng.uniform(min_f, max_f)
        bw = rng.uniform(min_bw, max_bw)
        n_coeff = int(rng.integers(min_coeff, max_coeff))
        n_coeff += 1 - n_coeff % 2                       # odd length
        lo, hi = max(fc - bw / 2, 1.0), min(fc + bw / 2, SR / 2 - 1)
        if hi <= lo + 1:
            continue
        b = signal.firwin(n_coeff, [lo, hi], window="hamming", pass_zero=False, fs=SR)
        g = 10 ** (rng.uniform(min_g, max_g) / 20)
        b_total = np.convolve(np.atleast_1d(b_total), g * b)
    return np.atleast_1d(b_total)


def _norm(x: np.ndarray) -> np.ndarray:
    return x / (np.abs(x).max() + 1e-9)


def lnl_convolutive(x, rng, n_f=5):
    """Sum of random band-pass filters applied to x, x^2, ..., x^n_f.

    Deviation from the paper (kept for reproducibility of the trained models):
    the original attenuates the non-linear terms by a further 5-20 dB; here all
    terms share the same 0 dB gain range, giving harsher distortion.
    """
    y = np.zeros_like(x)
    for i in range(n_f):
        b = _random_fir(rng)
        y += signal.lfilter(b, 1, x ** (i + 1))
    y = y - y.mean()
    return _norm(y) * np.abs(x).max()


def isd_impulsive(x, rng, p_percent=10, g_sd=2):
    y = x.copy()
    n = len(x)
    k = int(n * p_percent / 100)
    idx = rng.choice(n, k, replace=False)
    f_r = ((2 * rng.random(k) - 1) * (2 * rng.random(k) - 1))
    y[idx] = x[idx] + g_sd * x[idx] * f_r
    return y


def ssi_coloured(x, rng, snr_min=10, snr_max=40):
    noise = rng.standard_normal(len(x))
    b = _random_fir(rng, min_coeff=10, max_coeff=100)
    noise = _norm(signal.lfilter(b, 1, noise))
    snr = rng.uniform(snr_min, snr_max)
    p_x = np.mean(x ** 2) + 1e-12
    noise *= np.sqrt(p_x / (np.mean(noise ** 2) + 1e-12) / 10 ** (snr / 10))
    return x + noise


def rawboost(x: np.ndarray, rng: np.random.Generator, algo: int = 5) -> np.ndarray:
    """algo 1/2/3 = single perturbation; 5 = LnL then ISD (best on ASVspoof 2021 LA)."""
    x = x.astype(np.float64)
    if algo == 1:
        y = lnl_convolutive(x, rng)
    elif algo == 2:
        y = isd_impulsive(x, rng)
    elif algo == 3:
        y = ssi_coloured(x, rng)
    else:
        y = isd_impulsive(lnl_convolutive(x, rng), rng)
    return y.astype(np.float32)


# ------------------------------------------------------- codecs and channels --
_CODECS = {
    # name: (encoder args, container, decode-input args)
    "mp3": (["-c:a", "libmp3lame", "-b:a", "{br}k"], "mp3", []),
    "opus": (["-c:a", "libopus", "-b:a", "{br}k"], "ogg", []),
    "aac": (["-c:a", "aac", "-b:a", "{br}k"], "adts", []),
    "gsm": (["-ar", "8000", "-c:a", "libgsm"], "gsm", ["-f", "gsm", "-ar", "8000"]),
}


def codec(x: np.ndarray, name: str, bitrate: int = 32) -> np.ndarray:
    """Encode + decode through ffmpeg, return 16 kHz float32 of the same length."""
    enc_args, fmt, dec_in = _CODECS[name]
    enc_args = [a.format(br=bitrate) for a in enc_args]
    enc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
         *enc_args, "-f", fmt, "pipe:1"],
        input=x.astype(np.float32).tobytes(), capture_output=True, check=True).stdout
    dec = subprocess.run(
        ["ffmpeg", "-loglevel", "error", *dec_in, "-i", "pipe:0", "-ar", str(SR), "-ac", "1",
         "-f", "f32le", "pipe:1"],
        input=enc, capture_output=True, check=True).stdout
    y = np.frombuffer(dec, dtype=np.float32).copy()
    y = y[_encoder_delay(x, y):]   # MP3/AAC prepend priming samples
    if len(y) >= len(x):
        return y[:len(x)]
    return np.pad(y, (0, len(x) - len(y)))


def _encoder_delay(x: np.ndarray, y: np.ndarray, max_lag: int = 4000) -> int:
    """Lag (>= 0) that best aligns decoded y to x, via FFT cross-correlation."""
    n = min(len(x), len(y), SR * 2)
    if n < 1000:
        return 0
    a, b = x[:n] - x[:n].mean(), y[:n + max_lag] - y[:n + max_lag].mean()
    corr = signal.correlate(b, a, mode="valid", method="fft")
    return int(np.argmax(corr[:max_lag + 1]))


def add_noise(x: np.ndarray, rng: np.random.Generator, snr_db: float) -> np.ndarray:
    return ssi_coloured(x.astype(np.float64), rng, snr_db, snr_db).astype(np.float32)


# ------------------------------------------------------------------ policies --
def random_train_augment(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """One random degradation per clip: RawBoost 50%, codec 30%, noise 20%."""
    u = rng.random()
    if u < 0.5:
        algo = int(rng.choice([1, 2, 3, 5]))
        return rawboost(x, rng, algo), f"rawboost{algo}"
    if u < 0.8:
        name = str(rng.choice(["mp3", "opus", "aac", "gsm"]))
        br = int(rng.choice([16, 24, 32, 64]))
        return codec(x, name, br), f"{name}{'' if name == 'gsm' else br}"
    snr = float(rng.uniform(5, 30))
    return add_noise(x, rng, snr), f"noise{snr:.0f}dB"


EVAL_CONDITIONS = {
    "mp3_32k": lambda x, rng: codec(x, "mp3", 32),
    "opus_16k": lambda x, rng: codec(x, "opus", 16),
    "gsm_phone": lambda x, rng: codec(x, "gsm"),
    "noise_10dB": lambda x, rng: add_noise(x, rng, 10.0),
}

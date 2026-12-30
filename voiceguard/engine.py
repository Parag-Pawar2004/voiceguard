"""VoiceGuard v4 runtime: waveform in, structured report out. NumPy + ONNX Runtime, no PyTorch.

One network pass on 4 s of 16 kHz audio gives
  score   clip logit, higher = more likely real speech
  frames  one logit per 20 ms, used to locate synthetic segments
Longer recordings are covered by overlapping windows. The clip score is the mean over
windows; frame logits are averaged where windows overlap.

Verdicts
  real       score above the threshold of the chosen mode
  fake       score below it
  partial    real speech with one or more synthetic stretches (or the reverse)
  uncertain  score inside the review band, or audio too short/poor to judge
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import forensics
from .audio import CLIP_SAMPLES, SR, fix_length

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "models/v4/config.json"
MODES = ("balanced", "strict", "paranoid")
FRAME = 0.02


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


@dataclass
class Segment:
    start: float
    end: float
    p_fake: float


@dataclass
class Report:
    verdict: str
    p_real: float
    score: float
    mode: str
    threshold: float
    duration_s: float
    segments: list[Segment] = field(default_factory=list)
    synthetic_seconds: float = 0.0
    windows: list[dict] = field(default_factory=list)
    timeline: list[float] = field(default_factory=list)     # P(fake) every 0.1 s
    quality: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    model_version: str = ""

    def dict(self) -> dict:
        return asdict(self)


def read_model(path: Path) -> bytes:
    """An ONNX file, or its .partNN pieces joined (GitHub rejects files above 100 MB)."""
    if path.exists():
        return path.read_bytes()
    parts = sorted(path.parent.glob(path.name + ".part*"))
    if not parts:
        raise FileNotFoundError(path)
    return b"".join(p.read_bytes() for p in parts)


class Engine:
    """`run` maps float32 [1, 64000] to (score, frames[T])."""

    def __init__(self, run, cfg: dict, runtime: str = "custom"):
        self.run, self.cfg, self.runtime = run, cfg, runtime

    @classmethod
    def load(cls, config: Path = CONFIG, threads: int = 2, providers: list[str] | None = None) -> "Engine":
        import onnxruntime as ort
        cfg = json.loads(Path(config).read_text())
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        sess = ort.InferenceSession(read_model(ROOT / cfg["onnx"]), so, providers=providers or ["CPUExecutionProvider"])

        def run(x):
            s, f = sess.run(["score", "frames"], {"wav": x})
            return float(s.reshape(-1)[0]), f.reshape(-1)
        return cls(run, cfg, "onnxruntime-" + sess.get_providers()[0].replace("ExecutionProvider", "").lower())

    # ------------------------------------------------------------- scoring
    def threshold(self, mode: str = "balanced") -> float:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        return float(self.cfg["operating_points"][mode])

    def calibrate(self, score):
        return sigmoid(self.cfg["platt"]["a"] * np.asarray(score) + self.cfg["platt"]["b"])

    def p_fake_frame(self, logit):
        return 1 - sigmoid(self.cfg["frame_platt"]["a"] * np.asarray(logit) + self.cfg["frame_platt"]["b"])

    def score_window(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        return self.run(fix_length(x)[None].astype(np.float32))

    def scan(self, wav: np.ndarray, hop_s: float = 2.0, max_windows: int = 32):
        """-> clip score, window list, frame logits on a 20 ms grid."""
        n = len(wav)
        if n <= CLIP_SAMPLES:
            starts = [0]
        else:
            k = min(max_windows, int(np.ceil((n - CLIP_SAMPLES) / (hop_s * SR))) + 1)
            starts = [int(s) // 320 * 320 for s in np.linspace(0, n - CLIP_SAMPLES, k)]
        T = max(1, int(np.ceil(n / 320)))
        acc, cnt, wins = np.zeros(T), np.zeros(T), []
        for st in starts:
            s, f = self.score_window(wav[st:st + CLIP_SAMPLES])
            a = st // 320
            m = min(len(f), T - a)
            acc[a:a + m] += f[:m]
            cnt[a:a + m] += 1
            wins.append({"start": st / SR, "end": min(st + CLIP_SAMPLES, n) / SR, "score": s})
        frames = np.interp(np.arange(T), np.where(cnt > 0)[0], (acc[cnt > 0] / cnt[cnt > 0]))
        return float(np.mean([w["score"] for w in wins])), wins, frames

    def segments(self, frames: np.ndarray, active: np.ndarray | None = None) -> tuple[list[Segment], np.ndarray]:
        c = self.cfg["localisation"]
        k = max(1, int(round(c["smooth_s"] / FRAME)))
        pad = np.pad(frames, (k // 2, k - 1 - k // 2), mode="edge")
        sm = np.convolve(pad, np.ones(k) / k, mode="valid")
        p = self.p_fake_frame(sm)
        on = p > c["threshold"]
        gap, keep = int(c["merge_s"] / FRAME), int(c["min_s"] / FRAME)
        runs, i = [], 0
        while i < len(on):
            if on[i]:
                j = i
                while j < len(on) and on[j]:
                    j += 1
                if runs and i - runs[-1][1] <= gap:
                    runs[-1][1] = j
                else:
                    runs.append([i, j])
                i = j
            else:
                i += 1
        segs = [Segment(round(a * FRAME, 2), round(b * FRAME, 2), round(float(p[a:b].mean()), 4))
                for a, b in runs if b - a >= keep]
        return segs, p

    # ------------------------------------------------------------- report
    def analyse(self, wav: np.ndarray, mode: str = "balanced", hop_s: float = 2.0, evidence: bool = True) -> Report:
        t0 = time.perf_counter()
        th = self.threshold(mode)
        wav = np.asarray(wav, dtype=np.float32)
        dur = len(wav) / SR
        score, wins, frames = self.scan(wav, hop_s)
        segs, p = self.segments(frames)
        syn = float(sum(s.end - s.start for s in segs))
        m = forensics.measure(wav) if evidence else {}
        warnings = []
        if dur < 1.5:
            warnings.append("Very short recording: verdicts below 1.5 s are unreliable.")
        if m and m["snr_db"] < 12:
            warnings.append("Low dynamic range: heavy noise or music may hide or imitate artefacts.")
        if m and m["clipping_pct"] > 1:
            warnings.append("The recording is clipped.")
        if m and m["bandwidth_hz"] < 3800:
            warnings.append("Narrow-band audio (phone quality): less evidence is available.")
        lo, hi = self.cfg["review_band"]
        frac = min(1.0, syn / max(dur, 1e-6))
        loc = self.cfg["localisation"]
        if dur < 0.5 or (m and m["voiced_pct"] < 2 and m["snr_db"] < 3):
            verdict = "uncertain"
        elif segs and syn >= loc["report_s"] and frac < loc["whole_fraction"]:
            verdict = "partial"
        elif lo < score < hi:
            verdict = "uncertain"
        else:
            verdict = "real" if score > th else "fake"
        step = 5
        timeline = [round(float(p[i:i + step].mean()), 3) for i in range(0, len(p), step)]
        for w in wins:
            w["p_real"] = round(float(self.calibrate(w["score"])), 4)
            w["score"] = round(w["score"], 4)
        ev = forensics.compare(m, self.cfg.get("forensics_reference", {})) if evidence else []
        return Report(verdict, round(float(self.calibrate(score)), 4), round(score, 4), mode, th, round(dur, 2), segs,
                      round(syn, 2), wins, timeline, {k: round(v, 2) for k, v in m.items()}, warnings, ev,
                      round(1000 * (time.perf_counter() - t0), 1), self.cfg["version"])


class Stream:
    """Rolling detector for live audio: feed PCM, get a smoothed probability every `hop_s`."""

    def __init__(self, engine: Engine, mode: str = "balanced", hop_s: float = 0.5, half_life_s: float = 1.5, min_s: float = 1.0):
        self.e, self.th, self.hop, self.min = engine, engine.threshold(mode), int(hop_s * SR), int(min_s * SR)
        self.alpha = 1 - 0.5 ** (hop_s / half_life_s)
        self.buf = np.zeros(0, np.float32)
        self.seen = self.last = 0
        self.ema: float | None = None

    def push(self, pcm: np.ndarray) -> list[dict]:
        out = []
        for i in range(0, len(pcm), self.hop):
            part = pcm[i:i + self.hop]
            self.buf = np.concatenate([self.buf, part])[-CLIP_SAMPLES:]
            self.seen += len(part)
            if self.seen - self.last < self.hop or self.seen < self.min:
                continue
            self.last = self.seen
            t = time.perf_counter()
            s, f = self.e.score_window(self.buf)
            self.ema = s if self.ema is None else self.ema + self.alpha * (s - self.ema)
            recent = f[:max(1, len(self.buf) // 320)][-25:]
            ms = 1000 * (time.perf_counter() - t)
            out.append({"t": round(self.seen / SR, 2), "p_real": round(float(self.e.calibrate(self.ema)), 4),
                        "p_real_now": round(float(self.e.calibrate(s)), 4),
                        "p_fake_last_half_second": round(float(self.e.p_fake_frame(recent.mean())), 4),
                        "verdict": "real" if self.ema > self.th else "fake",
                        "compute_ms": round(ms, 1), "rtf": round(ms / 1000 / (self.hop / SR), 3)})
        return out

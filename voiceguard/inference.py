"""End-to-end v2 inference: waveform -> calibrated P(real) + time saliency.

Pipeline (one 4 s window):
  wav [64000] -> WavLM-Base+ truncated to CNN + transformer layers 1-4
      -> mean of layers 1-4 -> 2x time pooling [99, 768]
      -> attention back-end -> OC-Softmax score -> Platt scaling -> P(real)
Longer clips are scored in 4 s windows every 2 s and averaged in score space.

Layers 5-12 are cut because the layer probe showed spoofing evidence peaks in
layers 1-4; the truncated encoder gives bit-identical layer 1-4 outputs with
60% fewer parameters.

Two runtimes share this API: PyTorch (`VoiceGuardV2.torch()`) and ONNX Runtime
with a dynamically INT8-quantised graph (`VoiceGuardV2.onnx()`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import CLIP_SAMPLES, SR, fix_length

ROOT = Path(__file__).resolve().parents[1]
SEQ_LAYERS = (1, 2, 3, 4)
HOP = SR * 2
MODES = ("balanced", "strict", "paranoid")
DEFAULT_CFG = ROOT / "models/v3/config.json" if (ROOT / "models/v3/config.json").exists() else ROOT / "models/v2/config.json"


@dataclass
class Result:
    p_real: float
    score: float
    verdict: str
    windows: list            # [{"start": s, "end": s, "p_real": p}]
    saliency_t: np.ndarray   # seconds
    saliency: np.ndarray     # attention weight per frame, normalised to max 1


def _model_bytes(path: Path) -> bytes:
    """Read an ONNX file, or join its .partNN pieces (large models are split for GitHub's 100 MB limit)."""
    if path.exists():
        return path.read_bytes()
    parts = sorted(path.parent.glob(path.name + ".part*"))
    if not parts:
        raise FileNotFoundError(path)
    return b"".join(p.read_bytes() for p in parts)


class VoiceGuardV2:
    def __init__(self, run_fn, cfg: dict, runtime: str):
        self._run, self.cfg, self.runtime = run_fn, cfg, runtime
        self.a, self.b = cfg["platt"]["a"], cfg["platt"]["b"]

    # ---- constructors ------------------------------------------------------
    @classmethod
    def torch(cls, cfg_path: Path = DEFAULT_CFG):
        import torch

        from .torch_pipeline import build_torch_model, build_v3
        cfg = json.load(open(cfg_path))
        if cfg.get("arch") == "dual_ensemble":
            model = build_v3([ROOT / p for p in cfg["checkpoints"]])
        else:
            model = build_torch_model(ROOT / cfg["checkpoint"])

        def run(x: np.ndarray):
            with torch.inference_mode():
                s, w = model(torch.from_numpy(x))
            return s.numpy(), w.numpy()
        return cls(run, cfg, "pytorch")

    @classmethod
    def onnx(cls, cfg_path: Path = DEFAULT_CFG, int8: bool = True, threads: int = 2):
        import onnxruntime as ort
        cfg = json.load(open(cfg_path))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        path = ROOT / (cfg["onnx_int8"] if int8 else cfg["onnx_fp32"])
        sess = ort.InferenceSession(_model_bytes(path), so, providers=["CPUExecutionProvider"])

        def run(x: np.ndarray):
            s, w = sess.run(None, {"wav": x.astype(np.float32)})
            return s, w
        return cls(run, cfg, f"onnxruntime-{'int8' if int8 else 'fp32'}")

    # ---- inference ----------------------------------------------------------
    def threshold(self, mode: str = "balanced") -> float:
        """Decision threshold for an operating point (see results/v3/operating_points.csv).

        balanced  equal-error point of the dev set (default)
        strict    flags ~3% of real dev clips; halves lab fakes accepted (23% -> 12%)
        paranoid  flags ~8% of real dev clips; lab fakes accepted 23% -> 8%
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        return float(self.cfg.get("operating_points", {}).get(mode, self.cfg["threshold"]))

    def calibrate(self, score):
        return 1 / (1 + np.exp(-(self.a * np.asarray(score) + self.b)))

    def score_windows(self, windows: np.ndarray):
        scores, attn = [], []
        for w in windows:                      # batch 1: the ONNX graph is exported for batch 1
            s, a = self._run(w[None].astype(np.float32))
            scores.append(float(s[0]))
            attn.append(a[0])
        return np.array(scores), np.stack(attn)

    def __call__(self, wav: np.ndarray, mode: str = "balanced") -> Result:
        th = self.threshold(mode)
        starts = list(range(0, max(1, len(wav) - CLIP_SAMPLES + 1), HOP))
        windows = np.stack([fix_length(wav, offset=s) for s in starts])
        scores, attn = self.score_windows(windows)
        score = float(scores.mean())
        p = float(self.calibrate(score))
        # saliency: each window's 99 attention frames span 4 s; average overlaps
        dur = len(wav) / SR                      # repeat-padded frames past the clip are dropped
        t = np.arange(0, dur, 0.04)
        sal, cnt = np.zeros_like(t), np.zeros_like(t)
        for st, a in zip(starts, attn):
            ft = st / SR + (np.arange(len(a)) + 0.5) * (CLIP_SAMPLES / SR / len(a))
            keep = ft < dur
            k = np.clip(np.searchsorted(t, ft[keep]), 0, len(t) - 1)
            np.add.at(sal, k, a[keep])
            np.add.at(cnt, k, 1)
        sal = np.where(cnt > 0, sal / np.maximum(cnt, 1), 0)
        sal = np.convolve(sal, np.ones(5) / 5, mode="same")   # ~0.2 s smoothing
        sal = sal / (sal.max() + 1e-9)
        verdict = "real" if score > th else "fake"
        wins = [{"start": s / SR, "end": min(s + CLIP_SAMPLES, len(wav)) / SR, "p_real": float(self.calibrate(v))}
                for s, v in zip(starts, scores)]
        return Result(p, score, verdict, wins, t, sal)

"""Triage agent: decides what to do with a recording, not just how fake it looks.

A fixed policy over the detector's tools. It spends more compute only when the first look is
unclear, re-checks under a second channel when the audio is poor, and hands over to a person
when the evidence stays weak. Every step is logged, so a decision can be audited.

    quick scan -> clear?  yes -> decide
                          no  -> dense scan (0.5 s hop) -> agreement? -> decide / human review
    any synthetic stretch -> report its time range, never auto-clear the call

The policy is deterministic on purpose: the same recording always gets the same decision.
An LLM can use the same tools through `voiceguard.mcp_server`.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .engine import Engine, Report

ACTIONS = ("allow", "block", "review")


@dataclass
class Decision:
    action: str
    reason: str
    p_real: float
    verdict: str
    steps: list[dict] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    model_calls: int = 0
    latency_ms: float = 0.0

    def dict(self) -> dict:
        return asdict(self)


class TriageAgent:
    def __init__(self, engine: Engine, mode: str = "balanced"):
        self.e, self.mode = engine, mode
        lo, hi = engine.cfg["agent"]["clear_band"]          # scores outside are settled by the quick scan
        self.lo, self.hi = lo, hi

    def _step(self, d: list[dict], tool: str, r: Report) -> None:
        d.append({"tool": tool, "verdict": r.verdict, "score": r.score, "windows": len(r.windows), "ms": r.latency_ms})

    def run(self, wav: np.ndarray) -> Decision:
        t0 = time.perf_counter()
        steps: list[dict] = []
        r = self.e.analyse(wav, self.mode, hop_s=4.0)
        self._step(steps, "quick_scan", r)
        final, action, why = r, None, ""
        unreliable = r.duration_s < 1.0 or r.quality["snr_db"] < 6 or r.quality["voiced_pct"] < 3
        if unreliable:
            action, why = "review", "The audio is too short or too poor to judge."
        elif r.verdict == "partial":
            dense = self.e.analyse(wav, self.mode, hop_s=1.0)
            self._step(steps, "dense_scan", dense)
            final = dense
            if dense.segments:
                action, why = "block", "Synthetic speech was found inside the recording."
            else:
                action, why = "review", "A possible synthetic stretch was not confirmed by the dense scan."
        elif r.score >= self.hi:
            action, why = "allow", "Clear evidence of real speech."
        elif r.score <= self.lo:
            action, why = "block", "Clear evidence of synthetic speech."
        else:
            dense = self.e.analyse(wav, self.mode, hop_s=0.5)
            self._step(steps, "dense_scan", dense)
            final = dense
            spread = np.ptp([w["score"] for w in dense.windows]) if len(dense.windows) > 1 else 0.0
            if dense.score >= self.hi and spread < 6:
                action, why = "allow", "The dense scan confirms real speech."
            elif dense.score <= self.lo:
                action, why = "block", "The dense scan confirms synthetic speech."
            else:
                action, why = "review", "The evidence stays unclear after a second look."
        return Decision(action, why, final.p_real, final.verdict, steps, [asdict(s) for s in final.segments], final.warnings,
                        sum(s["windows"] for s in steps), round(1000 * (time.perf_counter() - t0), 1))

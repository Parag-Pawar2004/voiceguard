"""Model Context Protocol server: lets an AI agent (Claude, an IDE agent, LangGraph...) use VoiceGuard as tools.

    pip install mcp && python -m voiceguard.mcp_server          # stdio transport

Only files inside VOICEGUARD_ROOT (default: current directory) can be read.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .agent import TriageAgent
from .engine import MODES, Engine
from .io import load

MAX_SECONDS = 600
_engine: Engine | None = None


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine.load()
    return _engine


def _read(path: str):
    root = Path(os.environ.get("VOICEGUARD_ROOT", ".")).resolve()
    p = (root / path).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f"{path} is outside the allowed folder")
    if not p.is_file():
        raise ValueError(f"no such file: {path}")
    return load(p)[:MAX_SECONDS * 16000]


def detect_voice_deepfake(path: str, mode: str = "balanced") -> dict:
    """Decide whether the speech in an audio file is real or AI-generated. Returns verdict (real, fake, partial or
    uncertain), probability that it is real, and warnings. mode: balanced, strict (misses fewer fakes) or paranoid."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    r = engine().analyse(_read(path), mode)
    return {k: getattr(r, k) for k in ("verdict", "p_real", "mode", "duration_s", "synthetic_seconds", "warnings", "latency_ms")}


def locate_synthetic_segments(path: str) -> dict:
    """Find WHERE synthetic speech occurs in a recording. Returns start and end times in seconds with a probability.
    Use for spliced or partly edited audio."""
    r = engine().analyse(_read(path), hop_s=1.0, evidence=False)
    return {"duration_s": r.duration_s, "synthetic_seconds": r.synthetic_seconds,
            "segments": [{"start": s.start, "end": s.end, "p_fake": s.p_fake} for s in r.segments]}


def check_audio_quality(path: str) -> dict:
    """Measure recording quality (noise, clipping, bandwidth, pauses, pitch variation) without judging authenticity."""
    r = engine().analyse(_read(path))
    return {"duration_s": r.duration_s, "measurements": r.evidence, "warnings": r.warnings}


def triage_recording(path: str) -> dict:
    """Full screening decision for one recording: allow, block or review, with the reason and an audit trail."""
    return TriageAgent(engine()).run(_read(path)).dict()


TOOLS = (detect_voice_deepfake, locate_synthetic_segments, check_audio_quality, triage_recording)


def main() -> None:
    from mcp.server.fastmcp import FastMCP
    server = FastMCP("voiceguard", instructions="Screen speech recordings for AI-generated or cloned voices. "
                     "Results are probabilistic: report the probability and any warnings, and do not present them as proof.")
    for t in TOOLS:
        server.tool()(t)

    @server.resource("voiceguard://model")
    def model_info() -> str:
        """Model version, thresholds and measured error rates."""
        c = engine().cfg
        return json.dumps({k: c[k] for k in ("version", "operating_points", "benchmarks") if k in c})
    server.run()


if __name__ == "__main__":
    main()

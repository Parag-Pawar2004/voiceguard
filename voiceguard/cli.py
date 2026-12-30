"""Command line: voiceguard detect | triage | stress-test | bench   (python -m voiceguard.cli ...)"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .audio import SR, trim_silence
from .engine import MODES, Engine
from .io import load
from .metrics import compute_eer


def conditions():
    """The fixed stress matrix. Every entry maps (wav, rng) -> wav."""
    from .augment import add_noise, codec

    def reverb(x, rng):
        n = int(0.4 * SR)
        h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n) * 0.3
        h[0] = 1
        return np.convolve(x, h)[:len(x)].astype(np.float32)
    c = {"clean": lambda x, r: x, "mp3_32k": lambda x, r: codec(x, "mp3", 32), "opus_16k": lambda x, r: codec(x, "opus", 16),
         "aac_32k": lambda x, r: codec(x, "aac", 32), "gsm_phone": lambda x, r: codec(x, "gsm"), "reverb_0.4s": reverb,
         "silence_trimmed": lambda x, r: trim_silence(x)}
    for snr in (20, 10, 5, 0):
        c[f"noise_{snr}dB"] = lambda x, r, s=snr: add_noise(x, r, s)
    return c


def stress(engine: Engine, manifest: Path, gate: Path | None, out: Path | None) -> int:
    """Score a labelled manifest (path,label per line; label real|fake) under every condition and compare with the gate."""
    rows = [ln.rsplit(",", 1) for ln in manifest.read_text().split("\n") if ln.strip() and not ln.startswith("#")]
    wavs = [(load(manifest.parent / p), lab.strip() == "real") for p, lab in rows]
    limits = json.loads(gate.read_text()) if gate else {}
    res, bad = {}, []
    for name, f in conditions().items():
        rng = np.random.default_rng(0)
        s = np.array([engine.scan(np.asarray(f(w, rng), np.float32), hop_s=4.0)[0] for w, _ in wavs])
        y = np.array([r for _, r in wavs])
        eer = 100 * compute_eer(s[y], s[~y])[0]
        acc = 100 * ((s > engine.threshold()) == y).mean()
        lim = limits.get(name)
        ok = lim is None or eer <= lim
        if not ok:
            bad.append(name)
        res[name] = {"eer_pct": round(eer, 2), "accuracy_pct": round(float(acc), 2), "limit_eer_pct": lim, "pass": ok}
        print(f"{name:16s} EER {eer:6.2f}%   accuracy {acc:6.2f}%   {'ok' if ok else f'FAIL (limit {lim}%)'}")
    if out:
        out.write_text(json.dumps({"model_version": engine.cfg["version"], "n_clips": len(wavs), "conditions": res}, indent=1))
    print("stress test " + ("passed" if not bad else "FAILED: " + ", ".join(bad)))
    return int(bool(bad))


def bench(engine: Engine, n: int = 60) -> dict:
    x = np.random.default_rng(0).standard_normal(4 * SR).astype(np.float32) * 0.05
    for _ in range(3):
        engine.score_window(x)
    t = []
    for _ in range(n):
        a = time.perf_counter()
        engine.score_window(x)
        t.append(1000 * (time.perf_counter() - a))
    return {"runtime": engine.runtime, "window_s": 4.0, "p50_ms": round(float(np.percentile(t, 50)), 1),
            "p95_ms": round(float(np.percentile(t, 95)), 1), "p99_ms": round(float(np.percentile(t, 99)), 1),
            "x_realtime": round(4000 / float(np.median(t)), 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voiceguard", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("detect", "triage"):
        p = sub.add_parser(c)
        p.add_argument("files", nargs="+")
        p.add_argument("--mode", choices=MODES, default="balanced")
        p.add_argument("--json", action="store_true")
    p = sub.add_parser("stress-test")
    p.add_argument("manifest", type=Path)
    p.add_argument("--gate", type=Path, help="JSON of condition -> maximum EER in percent; exit 1 if exceeded")
    p.add_argument("--out", type=Path)
    p = sub.add_parser("bench")
    p.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    e = Engine.load(threads=getattr(a, "threads", 2))
    if a.cmd == "bench":
        print(json.dumps(bench(e), indent=1))
        return 0
    if a.cmd == "stress-test":
        return stress(e, a.manifest, a.gate, a.out)
    from .agent import TriageAgent
    for f in a.files:
        w = load(f)
        if a.cmd == "triage":
            d = TriageAgent(e, a.mode).run(w)
            print(json.dumps(d.dict(), indent=1) if a.json else f"{f}: {d.action.upper()}  P(real) {d.p_real:.3f}  {d.reason}")
        else:
            r = e.analyse(w, a.mode)
            segs = "  " + ", ".join(f"{s.start:.1f}-{s.end:.1f}s" for s in r.segments) if r.verdict == "partial" else ""
            print(json.dumps(r.dict(), indent=1) if a.json else f"{f}: {r.verdict.upper()}  P(real) {r.p_real:.3f}{segs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

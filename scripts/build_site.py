"""Assemble the static GitHub Pages demo into _site/.

  _site/index.html                  web/index.html
  _site/ort/                        ONNX Runtime Web (WebAssembly build) from npm
  _site/model/voiceguard_v2_int8.onnx, config.json (+ benchmark numbers)
  _site/figures/*.png               results/v2 figures
  _site/examples/*.wav              ASVspoof eval sample clips

Usage: npm install onnxruntime-web@1.31.1 && python scripts/build_site.py --ort node_modules/onnxruntime-web/dist
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORT_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
FIGURES = ["robustness_heatmap.png", "layer_probe.png", "per_attack.png", "reliability.png"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ort", required=True, help="path to onnxruntime-web/dist")
    ap.add_argument("--out", default="_site")
    args = ap.parse_args()
    out = ROOT / args.out
    shutil.rmtree(out, ignore_errors=True)
    for d in ("ort", "model", "figures", "examples"):
        (out / d).mkdir(parents=True)
    shutil.copy(ROOT / "web/index.html", out / "index.html")
    (out / ".nojekyll").touch()
    for f in ORT_FILES:
        shutil.copy(Path(args.ort) / f, out / "ort" / f)
    shutil.copy(ROOT / "models/v2/voiceguard_v2_int8.onnx", out / "model")
    cfg = json.load(open(ROOT / "models/v2/config.json"))
    final = json.load(open(ROOT / "results/v2/final.json"))
    cfg["benchmarks"] = {k: {"eer": v["eer"], "ci": v["ci95"], "v1": v["lcnn_v1_eer"]} for k, v in final["tests"].items()}
    json.dump(cfg, open(out / "model/config.json", "w"), indent=1)
    for f in FIGURES:
        shutil.copy(ROOT / "results/v2" / f, out / "figures" / f)
    for f in sorted((ROOT / "assets/examples").glob("*.wav")):
        shutil.copy(f, out / "examples" / f.name)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"site built in {out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

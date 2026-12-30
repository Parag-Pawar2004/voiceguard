"""Assemble the static GitHub Pages app into _site/.

  _site/index.html                  web/index.html
  _site/coi-serviceworker.min.js    adds COOP/COEP headers so WebAssembly can use threads on Pages
  _site/ort/                        ONNX Runtime Web (WebAssembly build) from npm
  _site/model/voiceguard_int8.partNN, config.json   the INT8 model in 40 MB parts

Usage: npm install onnxruntime-web@1.31.1 coi-serviceworker@0.1.7
       python scripts/build_site.py --ort node_modules/onnxruntime-web/dist --coi node_modules/coi-serviceworker/coi-serviceworker.min.js
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORT_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
PART_BYTES = 40_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ort", required=True, help="path to onnxruntime-web/dist")
    ap.add_argument("--coi", required=True, help="path to coi-serviceworker.min.js")
    ap.add_argument("--model-dir", default="models/v4")
    ap.add_argument("--out", default="_site")
    args = ap.parse_args()
    out = ROOT / args.out
    shutil.rmtree(out, ignore_errors=True)
    for d in ("ort", "model"):
        (out / d).mkdir(parents=True)
    shutil.copy(ROOT / "web/index.html", out / "index.html")
    shutil.copy(args.coi, out / "coi-serviceworker.min.js")
    (out / ".nojekyll").touch()
    for f in ORT_FILES:
        shutil.copy(Path(args.ort) / f, out / "ort" / f)
    md = ROOT / args.model_dir
    cfg = json.load(open(md / "config.json"))
    src = ROOT / cfg["onnx"]
    pieces = [src] if src.exists() else sorted(src.parent.glob(src.name + ".part*"))
    blob = b"".join(p.read_bytes() for p in pieces)
    parts = []
    for i in range(0, len(blob), PART_BYTES):
        name = f"voiceguard_int8.part{i // PART_BYTES:02d}"
        (out / "model" / name).write_bytes(blob[i:i + PART_BYTES])
        parts.append(name)
    web_cfg = {k: cfg[k] for k in ("version", "threshold", "operating_points", "platt", "frame_platt", "review_band", "localisation", "sample_rate")}
    web_cfg.update({"web_parts": parts, "web_bytes": len(blob)})
    json.dump(web_cfg, open(out / "model/config.json", "w"), indent=1)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"site built in {out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

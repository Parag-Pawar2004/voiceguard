"""Package the deployed v2 model: config, ONNX FP32 + INT8, parity and latency.

1. writes models/v2/config.json (checkpoint, threshold, Platt calibration)
2. exports wav[1, 64000] -> (score, attention) to ONNX (opset 17)
3. dynamic INT8 quantisation of all MatMul/Gemm weights (onnxruntime)
4. parity: scores the same 600 raw ASVspoof eval clips with PyTorch (full
   12-layer WavLM, as in training), PyTorch truncated, ONNX FP32 and ONNX INT8,
   and reports EER, max score deviation and Pearson r vs the reference
5. latency: median / p95 ms per 4 s window at batch 1 on this CPU, model size

Usage: python scripts/v2_export.py
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.features import fix_length  # noqa: E402
from voiceguard.inference import VoiceGuardV2  # noqa: E402
from voiceguard.torch_pipeline import SEQ_LAYERS, WavToScore, build_torch_model  # noqa: E402
from voiceguard.metrics import compute_eer  # noqa: E402

MD, RD = Path("models/v2"), Path("results/v2")


def load_parity_clips(n_each=300, seed=7):
    m = pd.read_csv("features_v2/eval_meta.csv")
    rng = np.random.default_rng(seed)
    pick = np.r_[rng.choice(np.where(m.label == 1)[0], n_each, replace=False),
                 rng.choice(np.where(m.label == 0)[0], n_each, replace=False)]
    rows = m.row.to_numpy()[pick]
    pf = pq.ParquetFile("../data_raw/test.parquet")
    starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)])
    wav = {}
    for rg in np.unique(np.searchsorted(starts, rows, side="right") - 1):
        col = pf.read_row_group(int(rg), columns=["audio"]).column("audio").to_pylist()
        for r in rows[(rows >= starts[rg]) & (rows < starts[rg + 1])]:
            wav[int(r)] = sf.read(io.BytesIO(col[r - starts[rg]]["bytes"]), dtype="float32")[0]
    x = np.stack([fix_length(wav[int(r)]) for r in rows]).astype(np.float32)
    return x, m.label.to_numpy()[pick]


def eer(s, y):
    return 100 * compute_eer(s[y == 1], s[y == 0])[0]


def latency(fn, x, n=40):
    for _ in range(3):
        fn(x[:1])
    ts = []
    for i in range(n):
        t = time.perf_counter()
        fn(x[i:i + 1])
        ts.append(1000 * (time.perf_counter() - t))
    return float(np.median(ts)), float(np.percentile(ts, 95))


def main() -> None:
    torch.set_num_threads(2)
    final = json.load(open(RD / "final.json"))
    MD.mkdir(parents=True, exist_ok=True)
    ck_src = Path("checkpoints/v2") / f"{final['run']}.pt"
    shutil.copy(ck_src, MD / "backend.pt")
    cfg = {"version": "2.0.0", "run": final["run"], "checkpoint": "models/v2/backend.pt",
           "onnx_fp32": "models/v2/voiceguard_v2_fp32.onnx", "onnx_int8": "models/v2/voiceguard_v2_int8.onnx",
           "threshold": final["threshold"], "platt": final["platt"], "wavlm": "microsoft/wavlm-base-plus",
           "seq_layers": list(SEQ_LAYERS), "sample_rate": 16000, "window_s": 4.0, "hop_s": 2.0}
    json.dump(cfg, open(MD / "config.json", "w"), indent=1)

    model = build_torch_model(MD / "backend.pt")
    dummy = torch.zeros(1, 64000)
    torch.onnx.export(model, (dummy,), MD / "voiceguard_v2_fp32.onnx", input_names=["wav"],
                      output_names=["score", "attention"], opset_version=17, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(MD / "voiceguard_v2_fp32.onnx"), str(MD / "voiceguard_v2_int8.onnx"),
                     weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])

    x, y = load_parity_clips()
    # reference: full 12-layer WavLM exactly as during feature extraction
    from transformers import WavLMModel
    full = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
    ref_model = WavToScore(full, model.backend, model.oc).eval()

    def torch_fn(m):
        def f(xb):
            with torch.inference_mode():
                return m(torch.from_numpy(xb))[0].numpy()
        return f

    runtimes = {"PyTorch, full WavLM (12 layers)": torch_fn(ref_model),
                "PyTorch, truncated (4 layers)": torch_fn(model)}
    for int8 in (False, True):
        vg = VoiceGuardV2.onnx(MD / "config.json", int8=int8)
        runtimes[f"ONNX Runtime {'INT8' if int8 else 'FP32'}, truncated"] = lambda xb, vg=vg: vg._run(xb)[0]

    ref, rows = None, []
    for name, fn in runtimes.items():
        s = np.concatenate([fn(x[i:i + 8]) if "PyTorch" in name else fn(x[i:i + 1]) for i in
                            range(0, len(x), 8 if "PyTorch" in name else 1)])
        ref = s if ref is None else ref
        med, p95 = latency(fn, x)
        size = {"PyTorch, full WavLM (12 layers)": 94.4e6 * 4, "PyTorch, truncated (4 layers)": None}.get(name)
        if "ONNX" in name:
            size = (MD / ("voiceguard_v2_int8.onnx" if "INT8" in name else "voiceguard_v2_fp32.onnx")).stat().st_size
        elif size is None:
            size = sum(p.numel() for p in model.parameters()) * 4
        rows.append({"runtime": name, "EER_%": round(eer(s, y), 2), "max_abs_dev": float(np.abs(s - ref).max()),
                     "pearson_r": float(np.corrcoef(s, ref)[0, 1]), "median_ms": round(med, 1),
                     "p95_ms": round(p95, 1), "x_realtime": round(4000 / med, 1), "size_MB": round(size / 1e6, 1)})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RD / "deployment.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

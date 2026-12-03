"""Package v3: config, ensemble ONNX (FP32 + INT8), parity and latency.

Parity: 300 + 300 ASVspoof eval clips and 300 + 300 In-the-Wild test-speaker clips are
scored by (a) the features-based ensemble used in evaluation (12-layer WavLM extraction),
(b) the exported PyTorch graph (8-layer WavLM), (c) ONNX FP32, (d) ONNX INT8.

Usage: python scripts/v3_export.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_extract import SOURCES, AudioReader  # noqa: E402

from voiceguard.audio import fix_length  # noqa: E402
from voiceguard.inference import VoiceGuardV2  # noqa: E402
from voiceguard.metrics import compute_eer  # noqa: E402
from voiceguard.torch_pipeline import build_v3  # noqa: E402

MD, RD, FD = Path("models/v3"), Path("results/v3"), Path("features_v2")


def clips(set_name: str, rows_idx: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
    m = meta.iloc[rows_idx]
    out = {}
    for src, g in m.groupby("source"):
        w = AudioReader(SOURCES[src]).read(g.row.to_numpy())
        for i, r in zip(g.index, g.row):
            out[i] = fix_length(w[r])
    return np.stack([out[i] for i in m.index]).astype(np.float32)


def pick(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.r_[rng.choice(np.where(y == 1)[0], n, replace=False), rng.choice(np.where(y == 0)[0], n, replace=False)]


def eer(s, y):
    return 100 * compute_eer(s[y == 1], s[y == 0])[0]


def main() -> None:
    torch.set_num_threads(2)
    final = json.load(open(RD / "final.json"))
    MD.mkdir(parents=True, exist_ok=True)
    heads = []
    for i, run in enumerate(final["members"]):
        dst = MD / f"head_{i}.pt"
        shutil.copy(Path("checkpoints/v3") / f"{run}.pt", dst)
        heads.append(dst)
    cfg = {"version": "3.0.0", "run": final["system"], "arch": "dual_ensemble",
           "checkpoints": [str(p) for p in heads], "onnx_fp32": "models/v3/voiceguard_v3_fp32.onnx",
           "onnx_int8": "models/v3/voiceguard_v3_int8.onnx", "threshold": final["threshold"],
           "platt": final["platt"], "wavlm": "microsoft/wavlm-base-plus", "wavlm_layers": 8,
           "seq_layers": [1, 2, 3, 4], "mid_layers": [5, 6, 7, 8], "sample_rate": 16000,
           "window_s": 4.0, "hop_s": 2.0}
    json.dump(cfg, open(MD / "config.json", "w"), indent=1)

    model = build_v3(heads)
    torch.onnx.export(model, (torch.zeros(1, 64000),), MD / "voiceguard_v3_fp32.onnx", input_names=["wav"],
                      output_names=["score", "attention"], opset_version=17, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(MD / "voiceguard_v3_fp32.onnx"), str(MD / "voiceguard_v3_int8.onnx"),
                     weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])

    # reference scores from the evaluation (features-based ensemble)
    allsc = np.load(RD / "all_scores.npz")
    ev_meta = pd.read_csv(FD / "eval_meta.csv")
    ev_idx = pick(ev_meta.label.to_numpy(), 300, 7)
    sp = pd.read_csv(FD / "itw_split.csv")
    itw_meta = pd.concat([pd.read_csv(FD / "itw_meta.csv"), pd.read_csv(FD / "itw_rest_meta.csv")], ignore_index=True)
    itw_meta = itw_meta.merge(sp[["source", "row", "split"]], on=["source", "row"])
    test = itw_meta[itw_meta.split == "test"].reset_index(drop=True)
    it_idx = pick(test.label.to_numpy(), 300, 7)
    sets = {"ASVspoof eval": (clips("eval", ev_idx, ev_meta), ev_meta.label.to_numpy()[ev_idx]),
            "In-the-Wild test": (clips("itw", it_idx, test), test.label.to_numpy()[it_idx])}
    ref_full = {"ASVspoof eval": allsc[f"{final['system']}__eval"][ev_idx]}

    rows = []
    runtimes = {"PyTorch, WavLM truncated to 8 layers": None}
    for int8 in (False, True):
        runtimes[f"ONNX Runtime {'INT8' if int8 else 'FP32'}"] = VoiceGuardV2.onnx(MD / "config.json", int8=int8)
    for name, vg in runtimes.items():
        if vg is None:
            def fn(xb):
                with torch.inference_mode():
                    return model(torch.from_numpy(xb))[0].numpy()
        else:
            def fn(xb, vg=vg):
                return vg._run(xb)[0]
        r = {"runtime": name}
        for sname, (x, y) in sets.items():
            s = np.concatenate([fn(x[i:i + 1]) for i in range(len(x))])
            r[f"{sname} EER %"] = round(eer(s, y), 2)
            if name.startswith("PyTorch"):
                ref_full[sname + " torch"] = s
                if sname in ref_full:
                    r["max |dev| vs eval features"] = float(np.abs(s - ref_full[sname]).max())
            else:
                r[f"{sname} r vs PyTorch"] = round(float(np.corrcoef(s, ref_full[sname + ' torch'])[0, 1]), 4)
        x = sets["ASVspoof eval"][0]
        for _ in range(3):
            fn(x[:1])
        ts = []
        for i in range(40):
            t = time.perf_counter()
            fn(x[i:i + 1])
            ts.append(1000 * (time.perf_counter() - t))
        r["median_ms"] = round(float(np.median(ts)), 1)
        r["p95_ms"] = round(float(np.percentile(ts, 95)), 1)
        r["x_realtime"] = round(4000 / r["median_ms"], 1)
        if vg is not None:
            r["size_MB"] = round((MD / ("voiceguard_v3_int8.onnx" if "INT8" in name else "voiceguard_v3_fp32.onnx")).stat().st_size / 1e6, 1)
        rows.append(r)
        print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RD / "deployment.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

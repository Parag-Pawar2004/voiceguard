"""Run frozen WavLM-Base+ over a manifest set and cache its representations.

For every clip (first 4 s, repeat-padded) this stores
  <set>_pooled.npy  [N, 13, 1536] mean and std over time of all 13 hidden layers
                    (CNN output + 12 transformer layers) - used for layer probing
                    and the weighted-layer back-end
  <set>_seq.npy     [N, 99, 768] frame sequence of the mean of --seq-layers,
                    2x average-pooled in time (25 frames/s) - for the attentive
                    sequence back-end
  <set>_lcnn.npy    [N] v1 LFCC-LCNN score on the same audio, for comparison/fusion
Work is written in chunks of 500 clips, so an interrupted run resumes.

Usage: python scripts/v2_extract.py --sets pilot pilot_dev
       python scripts/v2_extract.py --sets train dev eval --seq-layers 3 4 5 6
"""
from __future__ import annotations

import argparse
import io
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.augment import EVAL_CONDITIONS, random_train_augment  # noqa: E402
from voiceguard.features import fix_length, lfcc, trim_silence  # noqa: E402
from voiceguard.model import LCNN  # noqa: E402

OUT = Path("features_v2")
SOURCES = {"asv_train": "../data_raw/train.parquet", "asv_dev": "../data_raw/validation.parquet",
           "asv_eval": "../data_raw/test.parquet", "itw_0": "../data_itw/itw_0.parquet",
           "itw_4": "../data_itw/itw_4.parquet"}
CHUNK = 500


class AudioReader:
    """Random access to parquet audio by row number, one row group at a time."""

    def __init__(self, path: str):
        self.pf = pq.ParquetFile(path)
        sizes = [self.pf.metadata.row_group(i).num_rows for i in range(self.pf.metadata.num_row_groups)]
        self.starts = np.cumsum([0] + sizes)

    def read(self, rows: np.ndarray) -> dict[int, np.ndarray]:
        out, by_rg = {}, defaultdict(list)
        for r in rows:
            by_rg[int(np.searchsorted(self.starts, r, side="right") - 1)].append(int(r))
        for rg, rs in by_rg.items():
            col = self.pf.read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
            for r in rs:
                wav, _ = sf.read(io.BytesIO(col[r - self.starts[rg]]["bytes"]), dtype="float32")
                out[r] = wav if wav.ndim == 1 else wav.mean(1)
        return out


def degrade(wav: np.ndarray, cond: str, rng) -> tuple[np.ndarray, str]:
    if cond == "clean":
        return wav, "clean"
    if cond == "random_aug":
        return random_train_augment(wav, rng)
    if cond == "trimmed":
        return trim_silence(wav), "trimmed"
    return EVAL_CONDITIONS[cond](wav, rng), cond


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--seq-layers", nargs="*", type=int, default=[])
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(2)
    from transformers import WavLMModel
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
    lcnn = LCNN()
    lcnn.load_state_dict(torch.load("checkpoints/lcnn_raw_s0.pt", map_location="cpu")["state_dict"])
    lcnn.eval()
    man = pd.read_csv(OUT / "manifest.csv")
    readers = {}

    for set_name in args.sets:
        m = man[man.set == set_name].reset_index(drop=True)
        set_seed = zlib.crc32(set_name.encode())
        n_chunks = (len(m) + CHUNK - 1) // CHUNK
        t0 = time.time()
        for c in range(n_chunks):
            part = OUT / "parts" / f"{set_name}_{c:03d}.npz"
            part.parent.mkdir(exist_ok=True)
            if part.exists():
                continue
            mc = m.iloc[c * CHUNK:(c + 1) * CHUNK]
            audio = {}
            for src, g in mc.groupby("source"):
                readers.setdefault(src, AudioReader(SOURCES[src]))
                for r, w in readers[src].read(g.row.to_numpy()).items():
                    audio[(src, r)] = w
            clips, applied = [], []
            for row in mc.itertuples():
                rng_i = np.random.default_rng((set_seed + row.row * 7919) % 2**32)
                w, tag = degrade(audio[(row.source, row.row)], row.condition, rng_i)
                clips.append(fix_length(w))
                applied.append(tag)
            clips = np.stack(clips).astype(np.float32)
            pooled, seqs, lc = [], [], []
            with torch.inference_mode():
                for s in range(0, len(clips), args.batch):
                    x = torch.from_numpy(clips[s:s + args.batch])
                    hs = torch.stack(wavlm(x, output_hidden_states=True).hidden_states, 1)  # [B,13,T,768]
                    pooled.append(torch.cat([hs.mean(2), hs.std(2)], -1).half().numpy())
                    if args.seq_layers:
                        q = hs[:, args.seq_layers].mean(1)                                   # [B,T,768]
                        q = torch.nn.functional.avg_pool1d(q.transpose(1, 2), 2).transpose(1, 2)
                        seqs.append(q.half().numpy())
                    lc.append(lcnn(lfcc(x)).numpy())
            np.savez(part, pooled=np.concatenate(pooled), lcnn=np.concatenate(lc),
                     seq=np.concatenate(seqs) if seqs else np.zeros(0), applied=np.array(applied))
            done = min((c + 1) * CHUNK, len(m))
            print(f"{set_name}: {done}/{len(m)}  {time.time() - t0:.0f}s", flush=True)

        parts = [np.load(OUT / "parts" / f"{set_name}_{c:03d}.npz") for c in range(n_chunks)]
        np.save(OUT / f"{set_name}_pooled.npy", np.concatenate([p["pooled"] for p in parts]))
        np.save(OUT / f"{set_name}_lcnn.npy", np.concatenate([p["lcnn"] for p in parts]))
        if parts[0]["seq"].size:
            np.save(OUT / f"{set_name}_seq.npy", np.concatenate([p["seq"] for p in parts]))
        m["applied"] = np.concatenate([p["applied"] for p in parts])
        m.to_csv(OUT / f"{set_name}_meta.csv", index=False)
        print(f"{set_name}: saved {len(m)} clips", flush=True)


if __name__ == "__main__":
    main()

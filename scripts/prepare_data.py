"""Decode ASVspoof 2019 LA parquet shards and cache fixed-length LFCC features.

For every utterance two versions are stored:
  raw     - the original 4 s crop (repeat-padded if shorter)
  trimmed - the same after removing leading/trailing silence
Features go to features/<split>_<variant>.npy as float16 [N, 60, 401] memmaps,
with metadata (labels, attack ids, durations) in features/<split>_meta.csv.

Usage: python scripts/prepare_data.py --raw-dir ../data_raw --splits train validation test
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.features import CLIP_SAMPLES, SR, fix_length, lfcc, trim_silence  # noqa: E402

N_FRAMES = CLIP_SAMPLES // 160 + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="../data_raw")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    for split in args.splits:
        pf = pq.ParquetFile(Path(args.raw_dir) / f"{split}.parquet")
        n = pf.metadata.num_rows
        mm = {v: np.lib.format.open_memmap(out / f"{split}_{v}.npy", mode="w+",
                                           dtype=np.float16, shape=(n, 60, N_FRAMES))
              for v in ("raw", "trimmed")}
        meta, i, t0 = [], 0, time.time()
        for batch in pf.iter_batches(batch_size=args.batch,
                                     columns=["speaker_id", "audio_file_name", "audio", "system_id", "key"]):
            rows = batch.to_pylist()
            raw_clips, trim_clips = [], []
            for r in rows:
                wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                assert sr == SR, sr
                trimmed = trim_silence(wav)
                raw_clips.append(fix_length(wav))
                trim_clips.append(fix_length(trimmed))
                meta.append({
                    "file": r["audio_file_name"], "speaker": r["speaker_id"],
                    "attack": r["system_id"] if r["key"] == 1 else "bonafide",
                    "label": 1 - int(r["key"]),          # 1 = bona fide, 0 = spoof
                    "dur_raw": len(wav) / SR, "dur_trimmed": len(trimmed) / SR,
                })
            j = i + len(rows)
            mm["raw"][i:j] = lfcc(np.stack(raw_clips)).numpy().astype(np.float16)
            mm["trimmed"][i:j] = lfcc(np.stack(trim_clips)).numpy().astype(np.float16)
            i = j
            if (i // args.batch) % 20 == 0:
                print(f"{split}: {i}/{n}  {time.time() - t0:.0f}s", flush=True)
        for m in mm.values():
            m.flush()
        df = pd.DataFrame(meta)
        df["silence_removed"] = df.dur_raw - df.dur_trimmed
        df.to_csv(out / f"{split}_meta.csv", index=False)
        print(f"{split}: done {n} utterances in {time.time() - t0:.0f}s")
        print(df.attack.value_counts().to_string())


if __name__ == "__main__":
    main()

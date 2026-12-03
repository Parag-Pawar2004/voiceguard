"""LFCC-GMM baseline (the classic ASVspoof 2019 official countermeasure).

Two diagonal-covariance GMMs are fit on LFCC frames: one for bona fide speech,
one for spoofed speech. An utterance's score is the mean per-frame
log-likelihood ratio log p(x|bona) - log p(x|spoof).

Usage: python scripts/gmm_baseline.py --variant raw
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def frames(feats: np.ndarray, idx: np.ndarray, step: int) -> np.ndarray:
    x = feats[idx][:, :, ::step].astype(np.float32)      # [n, 60, T']
    return x.transpose(0, 2, 1).reshape(-1, 60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["raw", "trimmed"], default="raw")
    ap.add_argument("--components", type=int, default=64)
    ap.add_argument("--feat-dir", default="features")
    args = ap.parse_args()
    fd, rng = Path(args.feat_dir), np.random.default_rng(0)

    tr = np.load(fd / f"train_{args.variant}.npy", mmap_mode="r")
    y = pd.read_csv(fd / "train_meta.csv").label.to_numpy()
    bona = np.where(y == 1)[0]
    spoof = np.sort(rng.choice(np.where(y == 0)[0], len(bona), replace=False))
    gmms = {}
    for name, idx in (("bona", bona), ("spoof", spoof)):
        t0 = time.time()
        g = GaussianMixture(args.components, covariance_type="diag", max_iter=50, random_state=0)
        g.fit(frames(tr, idx, step=4))
        gmms[name] = g
        print(f"fit {name} GMM in {time.time() - t0:.0f}s", flush=True)

    out = Path("results/scores")
    out.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        for ev in (args.variant,):
            feats = np.load(fd / f"{split}_{ev}.npy", mmap_mode="r")
            scores = []
            for s in range(0, len(feats), 512):
                x = np.asarray(feats[s:s + 512, :, ::4], dtype=np.float32)  # every 4th frame
                n, _, t = x.shape
                f = x.transpose(0, 2, 1).reshape(-1, 60)
                llr = gmms["bona"].score_samples(f) - gmms["spoof"].score_samples(f)
                scores.append(llr.reshape(n, t).mean(1))
            np.save(out / f"gmm_{args.variant}__{split}_{ev}.npy", np.concatenate(scores))
            print(f"scored {split}/{ev}", flush=True)


if __name__ == "__main__":
    main()

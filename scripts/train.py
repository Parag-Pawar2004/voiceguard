"""Train the LFCC-LCNN spoofing countermeasure on ASVspoof 2019 LA (train split).

Each epoch uses every bona fide utterance plus a fresh random draw of spoofed
utterances (--spoof-ratio x as many), which balances the 1:9 class skew and
keeps CPU epochs short. Training uses random 2 s crops of the 4 s clips;
scoring always uses the full 4 s. The checkpoint with the lowest EER on a fixed
development subset is kept.

Usage: python scripts/train.py --variant raw --epochs 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.metrics import compute_eer  # noqa: E402
from voiceguard.model import LCNN  # noqa: E402


@torch.no_grad()
def score(model: nn.Module, feats: np.ndarray, idx: np.ndarray, bs: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        x = torch.from_numpy(feats[idx[s:s + bs]].astype(np.float32))
        out.append(model(x).numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["raw", "trimmed"], default="raw")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--spoof-ratio", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop", type=int, default=201, help="training crop in frames (201 = 2 s)")
    ap.add_argument("--feat-dir", default="features")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(2)
    fd = Path(args.feat_dir)

    tr_x = np.load(fd / f"train_{args.variant}.npy")           # into RAM, ~1.2 GB
    tr_y = pd.read_csv(fd / "train_meta.csv").label.to_numpy()
    dv_x = np.load(fd / f"validation_{args.variant}.npy", mmap_mode="r")
    dv_meta = pd.read_csv(fd / "validation_meta.csv")
    # fixed dev subset: all bona fide + 2500 spoof, same for every epoch and seed
    dv_rng = np.random.default_rng(123)
    dv_idx = np.sort(np.concatenate([
        np.where(dv_meta.label == 1)[0],
        dv_rng.choice(np.where(dv_meta.label == 0)[0], 2500, replace=False)]))
    dv_x = np.asarray(dv_x[dv_idx])
    dv_y = dv_meta.label.to_numpy()[dv_idx]

    bona, spoof = np.where(tr_y == 1)[0], np.where(tr_y == 0)[0]
    model = LCNN()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.spoof_ratio))

    ckpt = Path("checkpoints") / f"lcnn_{args.variant}_s{args.seed}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    history, best = [], 1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = np.concatenate([bona, rng.choice(spoof, int(len(bona) * args.spoof_ratio), replace=False)])
        rng.shuffle(idx)
        t0, tot = time.time(), 0.0
        for s in range(0, len(idx), args.batch):
            b = idx[s:s + args.batch]
            off = rng.integers(0, tr_x.shape[2] - args.crop + 1)  # random time crop
            x = torch.from_numpy(tr_x[b, :, off:off + args.crop].astype(np.float32))
            y = torch.from_numpy(tr_y[b].astype(np.float32))
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        sc = score(model, dv_x, np.arange(len(dv_x)))
        eer, _ = compute_eer(sc[dv_y == 1], sc[dv_y == 0])
        history.append({"epoch": ep, "train_loss": tot / len(idx), "dev_eer": eer, "sec": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)
        if eer <= best:
            best = eer
            torch.save({"state_dict": model.state_dict(), "variant": args.variant,
                        "epoch": ep, "dev_eer_subset": eer}, ckpt)
    Path("results").mkdir(exist_ok=True)
    with open(f"results/train_history_{args.variant}_s{args.seed}.json", "w") as f:
        json.dump(history, f, indent=1)
    print(f"best dev EER (subset) {best:.4f} -> {ckpt}")


if __name__ == "__main__":
    main()

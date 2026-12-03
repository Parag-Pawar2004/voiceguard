"""v3 training: dual-branch model on ASVspoof + silence-trimmed + In-the-Wild data.

Training data (all with WavLM features from scripts/v2_extract.py):
  train        5,160 ASVspoof clips (2,580 bona fide + 2,580 spoof, A01-A06)
  train_aug    the same clips with RawBoost / codec / noise degradation
  train_trim   the same clips with leading/trailing silence removed
  itw (train speakers)  2,600+ In-the-Wild clips of 24 public figures, oversampled 2x
Model selection: mean EER over ASVspoof dev and In-the-Wild dev (8 other speakers).
In-the-Wild test speakers (22) are never used here.

Each epoch draws --per-epoch random examples (with replacement across sources).

Usage: python scripts/v3_train.py --model dual --data full --seeds 0 1 2
       python scripts/v3_train.py --model dual --data asv  --seeds 0 1     (ablation: no In-the-Wild)
       python scripts/v3_train.py --model seq  --data full --seeds 0 1     (ablation: no middle-layer branch)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.metrics import compute_eer  # noqa: E402
from voiceguard.ssl_models import DualBranch, SeqOnly  # noqa: E402

FD, CK = Path("features_v2"), Path("checkpoints/v3")
MID = slice(5, 9)   # WavLM layers 5-8


class Source:
    """Memory-mapped seq + middle-layer stats + labels for one feature set (optionally a row subset)."""

    def __init__(self, name: str, rows: np.ndarray | None = None):
        self.seq = np.load(FD / f"{name}_seq.npy", mmap_mode="r")
        self.pooled = np.load(FD / f"{name}_pooled.npy", mmap_mode="r")
        meta = pd.read_csv(FD / f"{name}_meta.csv")
        self.rows = np.arange(len(meta)) if rows is None else rows
        self.y = meta.label.to_numpy()[self.rows]
        self.meta = meta.iloc[self.rows].reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def batch(self, idx: np.ndarray):
        r = np.sort(self.rows[idx])
        return (torch.from_numpy(np.asarray(self.seq[r], dtype=np.float32)),
                torch.from_numpy(np.asarray(self.pooled[r][:, MID], dtype=np.float32)),
                torch.from_numpy(self.y[np.searchsorted(self.rows, r)].astype(np.float32)))


def itw_sources(split: str) -> list[Source]:
    """In-the-Wild clips of one speaker split, from both feature sets (itw, itw_rest)."""
    sp = pd.read_csv(FD / "itw_split.csv").set_index(["source", "row"]).split
    out = []
    for name in ("itw", "itw_rest"):
        meta = pd.read_csv(FD / f"{name}_meta.csv")
        s = sp.reindex(pd.MultiIndex.from_arrays([meta.source, meta.row])).to_numpy()
        out.append(Source(name, np.where(s == split)[0]))
    return out


def build(model: str):
    return DualBranch() if model == "dual" else SeqOnly()


@torch.no_grad()
def predict(model, sources: list[Source], bs: int = 256) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    sc, ys = [], []
    for src in sources:
        for s in range(0, len(src), bs):
            seq, mid, y = src.batch(np.arange(s, min(s + bs, len(src))))
            sc.append(model(seq, mid).numpy())
            ys.append(y.numpy())
    return np.concatenate(sc), np.concatenate(ys)


def eer(sc, y):
    return compute_eer(sc[y == 1], sc[y == 0])[0]


def train_one(args, seed: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    srcs = [Source("train"), Source("train_aug"), Source("train_trim")]
    weights = [1.0, 1.0, 1.0]
    if args.data == "full":
        for s in itw_sources("train"):
            srcs.append(s)
            weights.append(2.0)              # oversample real-world data 2x
    sizes = np.array([len(s) for s in srcs], dtype=float) * np.array(weights)
    probs = sizes / sizes.sum()
    dev_asv = [Source("dev")]
    dev_itw = itw_sources("dev")

    model = build(args.model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * (args.per_epoch // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    bce = nn.BCEWithLogitsLoss()
    name = f"{args.model}_{args.data}_s{seed}"
    best, hist = 9.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for _ in range(args.per_epoch // args.batch):
            k = rng.choice(len(srcs), p=probs)
            seq, mid, y = srcs[k].batch(rng.choice(len(srcs[k]), args.batch, replace=False))
            t = seq.shape[1]
            w = int(rng.integers(0, t // 5))            # random frame masking
            st = int(rng.integers(0, t - w + 1))
            seq[:, st:st + w] = 0
            loss = bce(model(seq, mid), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        e_asv = eer(*predict(model, dev_asv))
        e_itw = eer(*predict(model, dev_itw))
        crit = (e_asv + e_itw) / 2
        hist.append({"epoch": ep, "loss": tot / n, "dev_asv_eer": e_asv, "dev_itw_eer": e_itw,
                     "sec": round(time.time() - t0, 1)})
        print(json.dumps(hist[-1]), flush=True)
        if crit <= best:
            best = crit
            CK.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "arch": args.model, "data": args.data, "seed": seed,
                        "epoch": ep, "dev_asv_eer": e_asv, "dev_itw_eer": e_itw}, CK / f"{name}.pt")
    rec = {"run": name, "model": args.model, "data": args.data, "seed": seed, "best_dev_mean_eer": best,
           "history": hist}
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve()}")
        mlflow.set_experiment("voiceguard-v3")
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": args.model, "data": args.data, "seed": seed, "epochs": args.epochs,
                               "per_epoch": args.per_epoch, "lr": args.lr})
            for h in hist:
                mlflow.log_metrics({"dev_asv_eer": h["dev_asv_eer"], "dev_itw_eer": h["dev_itw_eer"],
                                    "train_loss": h["loss"]}, step=h["epoch"])
    except ImportError:
        pass
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["dual", "seq"], default="dual")
    ap.add_argument("--data", choices=["full", "asv"], default="full")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--per-epoch", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("VG_THREADS", 2)))
    out = Path("results/v3/runs")
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        rec = train_one(args, seed)
        json.dump(rec, open(out / f"{rec['run']}.json", "w"), indent=1)
        print("BEST", rec["run"], round(rec["best_dev_mean_eer"], 4), flush=True)


if __name__ == "__main__":
    main()

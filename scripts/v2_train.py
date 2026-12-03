"""Train v2 back-ends on cached WavLM features; every run is logged to MLflow.

Grid: backend {wls, attn} x data {clean, aug} x loss {bce, ocsoftmax} x seeds.
"aug" = the clean training clips plus one RawBoost/codec/noise copy of each.
Model selection: best epoch by EER on the dev set (attacks A01-A06 only).

Usage: python scripts/v2_train.py --backend attn --data aug --loss ocsoftmax --seeds 0 1 2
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
from voiceguard.ssl_models import AttnPoolTransformer, OCSoftmax, WeightedLayerMLP  # noqa: E402

FD, CK = Path("features_v2"), Path("checkpoints/v2")


def load(set_name: str, backend: str):
    kind = "pooled" if backend == "wls" else "seq"
    x = np.load(FD / f"{set_name}_{kind}.npy", mmap_mode="r")
    y = pd.read_csv(FD / f"{set_name}_meta.csv").label.to_numpy()
    return x, y


def build(backend: str, loss: str, max_layer: int = 12):
    model = WeightedLayerMLP(n_layers=max_layer + 1) if backend == "wls" else AttnPoolTransformer()
    oc = OCSoftmax() if loss == "ocsoftmax" else None
    return model, oc


@torch.no_grad()
def predict(model, oc, x, bs=256) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(x), bs):
        xb = torch.from_numpy(np.asarray(x[s:s + bs], dtype=np.float32))
        out.append((oc.score(model.embed(xb)) if oc is not None else model(xb)).numpy())
    return np.concatenate(out)


def train_one(args, seed: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs, ys = zip(*[load(s, args.backend) for s in (["train", "train_aug"] if args.data == "aug" else ["train"])])
    sl = (slice(None), slice(0, args.max_layer + 1)) if args.backend == "wls" else (slice(None),)
    x_tr = np.concatenate([np.asarray(x[sl], dtype=np.float16) for x in xs])
    y_tr = np.concatenate(ys)
    x_dv, y_dv = load("dev", args.backend)
    x_dv = np.asarray(x_dv[sl], dtype=np.float32)
    model, oc = build(args.backend, args.loss, args.max_layer)
    params = list(model.parameters()) + (list(oc.parameters()) if oc else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * int(np.ceil(len(x_tr) / args.batch)))
    bce = nn.BCEWithLogitsLoss()
    tag = f"L{args.max_layer}" if args.backend == "wls" and args.max_layer != 12 else ""
    name = f"{args.backend}{tag}_{args.data}_{args.loss}_s{seed}"
    best, best_ep, hist = 1.0, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        if oc:
            oc.train()
        idx = rng.permutation(len(x_tr))
        t0, tot = time.time(), 0.0
        for s in range(0, len(idx), args.batch):
            b = np.sort(idx[s:s + args.batch])
            xb = torch.from_numpy(x_tr[b].astype(np.float32))
            yb = torch.from_numpy(y_tr[b].astype(np.float32))
            if args.backend == "attn" and args.time_mask:      # SpecAugment-style frame masking
                t = xb.shape[1]
                w = int(rng.integers(0, t // 5))
                st = int(rng.integers(0, t - w + 1))
                xb[:, st:st + w] = 0
            loss = oc(model.embed(xb), yb) if oc else bce(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        sc = predict(model, oc, x_dv)
        eer = compute_eer(sc[y_dv == 1], sc[y_dv == 0])[0]
        hist.append({"epoch": ep, "loss": tot / len(idx), "dev_eer": eer, "sec": round(time.time() - t0, 1)})
        if eer <= best:
            best, best_ep = eer, ep
            CK.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "oc": oc.state_dict() if oc else None,
                        "backend": args.backend, "loss": args.loss, "max_layer": args.max_layer, "data": args.data, "seed": seed,
                        "epoch": ep, "dev_eer": eer}, CK / f"{name}.pt")
    rec = {"run": name, "max_layer": args.max_layer, "backend": args.backend, "data": args.data, "loss": args.loss, "seed": seed,
           "best_epoch": best_ep, "dev_eer": best, "history": hist}
    log_mlflow(rec, args)
    print(json.dumps({k: v for k, v in rec.items() if k != "history"}), flush=True)
    return rec


def log_mlflow(rec: dict, args) -> None:
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve()}")
    mlflow.set_experiment("voiceguard-v2")
    with mlflow.start_run(run_name=rec["run"]):
        mlflow.log_params({"max_layer": args.max_layer, "backend": args.backend, "data": args.data, "loss": args.loss, "seed": rec["seed"],
                           "epochs": args.epochs, "lr": args.lr, "batch": args.batch})
        for h in rec["history"]:
            mlflow.log_metrics({"train_loss": h["loss"], "dev_eer": h["dev_eer"]}, step=h["epoch"])
        mlflow.log_metric("best_dev_eer", rec["dev_eer"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["wls", "attn"], default="attn")
    ap.add_argument("--data", choices=["clean", "aug"], default="aug")
    ap.add_argument("--loss", choices=["bce", "ocsoftmax"], default="ocsoftmax")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--time-mask", type=int, default=1)
    ap.add_argument("--max-layer", type=int, default=12, help="wls only: use layers 0..max_layer")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("VG_THREADS", 2)))
    out = Path("results/v2/runs")
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        rec = train_one(args, seed)
        json.dump(rec, open(out / f"{rec['run']}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

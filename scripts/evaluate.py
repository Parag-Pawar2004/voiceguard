"""Score every system on the dev and eval sets and write tables and figures.

Systems
  lcnn_raw      LFCC-LCNN trained on the original audio
  lcnn_trimmed  LFCC-LCNN trained on silence-trimmed audio
  gmm_raw       LFCC-GMM baseline
  silence_only  no model at all: the score is how much silence the file has

Every trained system is tested on both raw and silence-trimmed eval audio, so
the table shows how much each one leans on the silence shortcut.

Usage: python scripts/evaluate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.metrics import compute_eer, det_curve  # noqa: E402
from voiceguard.model import LCNN  # noqa: E402

FD, RD = Path("features"), Path("results")
SD = RD / "scores"
SPLITS, VARIANTS = ("validation", "test"), ("raw", "trimmed")


@torch.no_grad()
def lcnn_scores(ckpt: Path, split: str, variant: str) -> np.ndarray:
    cache = SD / f"{ckpt.stem}__{split}_{variant}.npy"
    if cache.exists():
        return np.load(cache)
    model = LCNN()
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    model.eval()
    feats = np.load(FD / f"{split}_{variant}.npy", mmap_mode="r")
    out = [model(torch.from_numpy(np.asarray(feats[s:s + 256], dtype=np.float32))).numpy()
           for s in range(0, len(feats), 256)]
    sc = np.concatenate(out)
    np.save(cache, sc)
    print(f"scored {ckpt.stem} on {split}/{variant}", flush=True)
    return sc


def main() -> None:
    torch.set_num_threads(2)
    SD.mkdir(parents=True, exist_ok=True)
    meta = {s: pd.read_csv(FD / f"{s}_meta.csv") for s in SPLITS}
    scores: dict[tuple[str, str, str], np.ndarray] = {}

    for ckpt in sorted(Path("checkpoints").glob("lcnn_*_s0.pt")):
        name = ckpt.stem.replace("_s0", "")
        trained_on = name.split("_")[1]
        for s, v in [("validation", trained_on), ("test", trained_on)] + \
                    ([("test", "trimmed")] if trained_on == "raw" else []):
            scores[(name, s, v)] = lcnn_scores(ckpt, s, v)
    for f in sorted(SD.glob("gmm_*__*.npy")):
        name, rest = f.stem.split("__")
        s, v = rest.rsplit("_", 1)
        scores[(name, s, v)] = np.load(f)
    # zero-learning shortcut: orientation chosen on dev, then applied to eval
    sil_dev = meta["validation"].silence_removed.to_numpy()
    y_dev = meta["validation"].label.to_numpy()
    sign = 1.0 if compute_eer(sil_dev[y_dev == 1], sil_dev[y_dev == 0])[0] < 0.5 else -1.0
    for s in SPLITS:
        scores[("silence_only", s, "raw")] = sign * meta[s].silence_removed.to_numpy()

    # ---- overall EER table --------------------------------------------------
    rows = []
    for (name, s, v), sc in scores.items():
        y = meta[s].label.to_numpy()
        rows.append({"system": name, "split": s, "eval_audio": v,
                     "eer_pct": 100 * compute_eer(sc[y == 1], sc[y == 0])[0]})
    tab = (pd.DataFrame(rows).pivot_table(index=["system", "eval_audio"], columns="split", values="eer_pct")
           .rename(columns={"validation": "dev_EER_%", "test": "eval_EER_%"}).round(2).reset_index())
    tab.to_csv(RD / "summary.csv", index=False)
    print(tab.to_string(index=False))

    # ---- per-attack EER on the eval set ------------------------------------
    m = meta["test"]
    y = m.label.to_numpy()
    attacks = sorted(a for a in m.attack.unique() if a != "bonafide")
    per = {}
    for key in [k for k in scores if k[1] == "test"]:
        sc = scores[key]
        per[f"{key[0]} ({key[2]})"] = {a: 100 * compute_eer(sc[y == 1], sc[(m.attack == a).to_numpy()])[0]
                                       for a in attacks}
    per_df = pd.DataFrame(per).round(2)
    per_df.index.name = "attack"
    per_df.to_csv(RD / "per_attack_eer.csv")
    print(per_df.to_string())

    # ---- decision threshold for the demo (EER point on the full dev set) --
    if ("lcnn_raw", "validation", "raw") in scores:
        sc, yd = scores[("lcnn_raw", "validation", "raw")], meta["validation"].label.to_numpy()
        eer, th = compute_eer(sc[yd == 1], sc[yd == 0])
        sc_t = scores[("lcnn_trimmed", "validation", "trimmed")] if ("lcnn_trimmed", "validation", "trimmed") in scores else None
        out = {"lcnn_raw": {"threshold": th, "dev_eer": eer}}
        if sc_t is not None:
            e2, t2 = compute_eer(sc_t[yd == 1], sc_t[yd == 0])
            out["lcnn_trimmed"] = {"threshold": t2, "dev_eer": e2}
        json.dump(out, open(RD / "thresholds.json", "w"), indent=1)

    plots(scores, meta, per_df)


def plots(scores, meta, per_df) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    y = meta["test"].label.to_numpy()

    # DET-style curve on the eval set
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for key, label in [(("lcnn_raw", "test", "raw"), "LCNN, raw audio"),
                       (("lcnn_raw", "test", "trimmed"), "LCNN (raw-trained), trimmed audio"),
                       (("lcnn_trimmed", "test", "trimmed"), "LCNN, trained + tested trimmed"),
                       (("gmm_raw", "test", "raw"), "LFCC-GMM baseline"),
                       (("silence_only", "test", "raw"), "Silence length only")]:
        if key in scores:
            far, frr = det_curve(scores[key][y == 1], scores[key][y == 0])
            ax.plot(100 * far, 100 * frr, label=label)
    ax.plot([0, 100], [0, 100], ":", color="grey", lw=0.8)
    ax.set(xscale="log", yscale="log", xlim=(0.1, 100), ylim=(0.1, 100),
           xlabel="Spoofs accepted (%)", ylabel="Real speech rejected (%)",
           title="Error trade-off, ASVspoof 2019 LA eval")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(RD / "det_curve.png", dpi=150)

    # per-attack bars
    cols = [c for c in ["lcnn_raw (raw)", "lcnn_trimmed (trimmed)", "gmm_raw (raw)"] if c in per_df]
    if cols:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        w = 0.8 / len(cols)
        xs = np.arange(len(per_df))
        for i, c in enumerate(cols):
            ax.bar(xs + i * w - 0.4 + w / 2, per_df[c], w, label=c)
        ax.set_xticks(xs, per_df.index)
        ax.set(ylabel="EER (%)", title="EER per spoofing attack (eval set; A16 = A04, A19 = A06 seen in training)")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(RD / "per_attack_eer.png", dpi=150)

    # score distributions
    key = ("lcnn_raw", "test", "raw")
    if key in scores:
        sc = scores[key]
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        bins = np.linspace(np.percentile(sc, 0.5), np.percentile(sc, 99.5), 80)
        ax.hist(sc[y == 1], bins, alpha=0.6, density=True, label="bona fide")
        ax.hist(sc[y == 0], bins, alpha=0.6, density=True, label="spoof")
        ax.set(xlabel="LCNN score (higher = more likely real)", ylabel="density", title="Eval-set score distributions")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(RD / "score_hist.png", dpi=150)
    print("figures written to results/")


if __name__ == "__main__":
    main()

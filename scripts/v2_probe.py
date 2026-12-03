"""Layer-wise linear probes: which WavLM layer carries deepfake evidence?

A logistic-regression probe is trained on the mean+std pooled output of each of
the 13 WavLM-Base+ layers (0 = CNN feature encoder, 1-12 = transformer). Its
EER on held-out sets shows where spoofing artefacts are linearly decodable,
in-domain (ASVspoof) and out-of-domain (In-the-Wild).

Usage: python scripts/v2_probe.py --train pilot --test pilot_dev
       python scripts/v2_probe.py --train train --test dev eval itw --plot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.metrics import compute_eer  # noqa: E402

FD = Path("features_v2")


def load(s):
    return np.load(FD / f"{s}_pooled.npy").astype(np.float32), pd.read_csv(FD / f"{s}_meta.csv").label.to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="pilot")
    ap.add_argument("--test", nargs="+", default=["pilot_dev"])
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    xtr, ytr = load(args.train)
    tests = {s: load(s) for s in args.test}
    res = {s: [] for s in args.test}
    for layer in range(xtr.shape[1]):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
        clf.fit(xtr[:, layer], ytr)
        for s, (x, y) in tests.items():
            sc = clf.decision_function(x[:, layer])
            res[s].append(100 * compute_eer(sc[y == 1], sc[y == 0])[0])
    df = pd.DataFrame(res).round(2)
    df.index.name = "layer"
    print(df.to_string())
    out = Path("results/v2")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"probe_{args.train}.csv")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = {"dev": "ASVspoof dev (seen attacks)", "eval": "ASVspoof eval (unseen attacks)",
                 "itw": "In-the-Wild (real-world deepfakes)"}
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for s in args.test:
            ax.plot(df.index, df[s], marker="o", ms=4, label=names.get(s, s))
        ax.set(xlabel="WavLM-Base+ layer (0 = CNN encoder)", ylabel="probe EER (%)", xticks=range(13),
               title="Where is deepfake evidence linearly decodable?")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "layer_probe.png", dpi=150)
    json.dump({"best_layer": {s: int(df[s].idxmin()) for s in args.test}}, sys.stdout)


if __name__ == "__main__":
    main()

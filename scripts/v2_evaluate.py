"""Evaluate every v2 run plus the v1 LCNN on all test conditions.

Outputs (results/v2/)
  grid.csv            EER mean +- std over seeds, per config and test set
  robustness.csv      EER per system x condition (matched 1,000-clip eval subset)
  per_attack.csv      EER per eval attack, v1 vs deployed v2
  final.json          deployed config + seed, EER with bootstrap 95% CIs,
                      calibration parameters, thresholds, fusion weights
  *.png               robustness heatmap, per-attack bars, reliability diagram,
                      learned layer weights

The deployed system was fixed before looking at test results: attention back-end,
augmented data, OC-Softmax (the configuration the literature predicts to
generalise best). Its seed is picked on dev EER only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.metrics import compute_eer  # noqa: E402
from voiceguard.ssl_models import AttnPoolTransformer, OCSoftmax, WeightedLayerMLP  # noqa: E402

FD, RD = Path("features_v2"), Path("results/v2")
CONDS = ["trimmed", "mp3_32k", "opus_16k", "gsm_phone", "noise_10dB"]
DEPLOY = ("attn", "aug", "ocsoftmax")
TESTS = ["dev", "eval", "itw"] + [f"eval_{c}" for c in CONDS]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def eer(sc, y):
    return 100 * compute_eer(sc[y == 1], sc[y == 0])[0]


def bootstrap_ci(sc, y, n=1000, seed=0):
    """Stratified bootstrap 95% CI of EER (resample bona fide and spoof separately)."""
    rng = np.random.default_rng(seed)
    b, s = sc[y == 1], sc[y == 0]
    vals = [100 * compute_eer(rng.choice(b, len(b)), rng.choice(s, len(s)))[0] for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean()
                     for k in range(bins) if (idx == k).any()))


@torch.no_grad()
def score_run(ck_path: Path, cache: dict) -> dict:
    ck = torch.load(ck_path, map_location="cpu")
    n_layers = ck["model"]["layer_logits"].shape[0] if ck["backend"] == "wls" else None
    model = WeightedLayerMLP(n_layers=n_layers) if ck["backend"] == "wls" else AttnPoolTransformer()
    model.load_state_dict(ck["model"])
    model.eval()
    oc = None
    if ck["oc"] is not None:
        oc = OCSoftmax()
        oc.load_state_dict(ck["oc"])
    kind = "pooled" if ck["backend"] == "wls" else "seq"
    out = {}
    for t in TESTS:
        x = cache.setdefault((t, kind), np.load(FD / f"{t}_{kind}.npy", mmap_mode="r"))
        sc = []
        for s in range(0, len(x), 256):
            xb = np.asarray(x[s:s + 256], dtype=np.float32)
            xb = torch.from_numpy(xb[:, :n_layers] if n_layers else xb)
            sc.append((oc.score(model.embed(xb)) if oc else model(xb)).numpy())
        out[t] = np.concatenate(sc)
    return out


def main() -> None:
    torch.set_num_threads(2)
    RD.mkdir(parents=True, exist_ok=True)
    meta = {t: pd.read_csv(FD / f"{t}_meta.csv") for t in TESTS}
    y = {t: meta[t].label.to_numpy() for t in TESTS}
    # the 1,000 eval clips used for every degraded condition, in the same order
    key = meta["eval"].set_index("row").index
    sub_idx = key.get_indexer(meta[f"eval_{CONDS[0]}"].row)
    assert (sub_idx >= 0).all()

    scores, cache = {}, {}
    for ck in sorted(Path("checkpoints/v2").glob("*.pt")):
        scores[ck.stem] = score_run(ck, cache)
    scores["lcnn_v1"] = {t: np.load(FD / f"{t}_lcnn.npy") for t in TESTS}
    np.savez_compressed(RD / "all_scores.npz", **{f"{r}__{t}": s for r, d in scores.items() for t, s in d.items()})

    # ---- grid: mean +- std over seeds --------------------------------------
    recs = []
    for run, d in scores.items():
        cfg = run.rsplit("_s", 1)[0] if run != "lcnn_v1" else "lcnn_v1"
        r = {"config": cfg, "run": run}
        for t in TESTS:
            r[t] = eer(d[t], y[t])
        r["eval_sub_clean"] = eer(d["eval"][sub_idx], y["eval"][sub_idx])
        recs.append(r)
    per_run = pd.DataFrame(recs)
    per_run.to_csv(RD / "per_run.csv", index=False)
    cols = ["dev", "eval", "itw", "eval_sub_clean"] + [f"eval_{c}" for c in CONDS]
    g = per_run.groupby("config")[cols]
    grid = g.mean().round(2).astype(str) + " ± " + g.std().fillna(0).round(2).astype(str)
    grid["seeds"] = g.size()
    grid.to_csv(RD / "grid.csv")
    print(grid.to_string())

    # ---- deployed system: best dev seed of the pre-chosen config -----------
    cfg = "_".join(DEPLOY)
    cand = per_run[per_run.config == cfg].sort_values("dev")
    best = cand.iloc[0].run
    d, lc = scores[best], scores["lcnn_v1"]
    yd = y["dev"]
    th = compute_eer(d["dev"][yd == 1], d["dev"][yd == 0])[1]
    platt = LogisticRegression(C=1e4).fit(d["dev"][:, None], yd)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    fuse = LogisticRegression(C=1e4).fit(np.c_[d["dev"], lc["dev"]], yd)

    final = {"run": best, "config": cfg, "threshold": th, "platt": {"a": a, "b": b},
             "fusion": {"w": fuse.coef_[0].tolist(), "b": float(fuse.intercept_[0])}, "tests": {}}
    for t in TESTS:
        sc = d[t]
        p = 1 / (1 + np.exp(-(a * sc + b)))
        fs = fuse.decision_function(np.c_[sc, lc[t]])
        lo, hi = bootstrap_ci(sc, y[t])
        llo, lhi = bootstrap_ci(lc[t], y[t])
        final["tests"][t] = {"eer": eer(sc, y[t]), "ci95": [lo, hi], "lcnn_v1_eer": eer(lc[t], y[t]),
                             "lcnn_v1_ci95": [llo, lhi], "fusion_eer": eer(fs, y[t]),
                             "ece": ece(p, y[t]), "brier": float(np.mean((p - y[t]) ** 2)),
                             "acc_at_dev_threshold": float(np.mean((sc > th) == (y[t] == 1))),
                             "n_bona": int((y[t] == 1).sum()), "n_spoof": int((y[t] == 0).sum())}
    json.dump(final, open(RD / "final.json", "w"), indent=1)
    print(json.dumps({t: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                          if k in ("eer", "ci95", "lcnn_v1_eer", "fusion_eer", "ece")}
                      for t, r in final["tests"].items()}, indent=1))

    # ---- robustness matrix (matched clips) ---------------------------------
    systems = {"v1 LFCC-LCNN": "lcnn_v1"}
    for c, label in [("wls_clean_bce", "WavLM + weighted layers (clean)"),
                     ("wlsL6_aug_ocsoftmax", "WavLM layers 0-6 + weighted (aug, OC) [post hoc]"),
                     ("attn_clean_bce", "WavLM + attention (clean, BCE)"),
                     ("attn_aug_bce", "WavLM + attention (aug, BCE)"),
                     ("attn_aug_ocsoftmax", "WavLM + attention (aug, OC-Softmax) [deployed]")]:
        if (per_run.config == c).any():
            systems[label] = c
    rob = {}
    for label, c in systems.items():
        rows = per_run[per_run.config == c]
        rob[label] = {"clean": rows.eval_sub_clean.mean(),
                      **{k: rows[f"eval_{k}"].mean() for k in CONDS}, "In-the-Wild": rows.itw.mean()}
    rob = pd.DataFrame(rob).T.round(2)
    rob.to_csv(RD / "robustness.csv")
    print(rob.to_string())
    heatmap(rob)

    # ---- per attack ---------------------------------------------------------
    me = meta["eval"]
    attacks = sorted(a for a in me.attack.unique() if a != "bonafide")
    pa = pd.DataFrame({name: {a: eer(np.r_[s[y["eval"] == 1], s[(me.attack == a).to_numpy()]],
                                     np.r_[np.ones((y["eval"] == 1).sum()), np.zeros((me.attack == a).sum())])
                              for a in attacks}
                       for name, s in [("v1 LFCC-LCNN", lc["eval"]), ("v2 deployed", d["eval"])]}).round(2)
    pa.index.name = "attack"
    pa.to_csv(RD / "per_attack.csv")
    per_attack_plot(pa)
    reliability(d, y, a, b)
    layer_weights(per_run)


def heatmap(rob: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(rob) + 1.4))
    im = ax.imshow(rob.values, cmap="RdYlGn_r", vmin=0, vmax=40, aspect="auto")
    ax.set_xticks(range(rob.shape[1]), [c.replace("_", " ") for c in rob.columns], rotation=20, ha="right")
    ax.set_yticks(range(len(rob)), rob.index)
    for i in range(rob.shape[0]):
        for j in range(rob.shape[1]):
            v = rob.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9, color="black" if 8 < v < 32 else "white")
    ax.set_title("EER (%) by test condition (lower is better)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(RD / "robustness_heatmap.png", dpi=150)


def per_attack_plot(pa: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    xs = np.arange(len(pa))
    ax.bar(xs - 0.2, pa.iloc[:, 0], 0.4, label=pa.columns[0], color="#9aa5b1")
    ax.bar(xs + 0.2, pa.iloc[:, 1], 0.4, label=pa.columns[1], color="#2f6fb0")
    ax.set_xticks(xs, pa.index)
    ax.set(ylabel="EER (%)", title="Per-attack EER on ASVspoof 2019 LA eval (A16 = A04, A19 = A06 seen in training)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RD / "per_attack.png", dpi=150)


def reliability(d, y, a, b) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    edges = np.linspace(0, 1, 11)
    for t, label in [("eval", "ASVspoof eval"), ("itw", "In-the-Wild")]:
        p = 1 / (1 + np.exp(-(a * d[t] + b)))
        idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
        xs = [p[idx == k].mean() for k in range(10) if (idx == k).sum() > 20]
        ys = [y[t][idx == k].mean() for k in range(10) if (idx == k).sum() > 20]
        ax.plot(xs, ys, marker="o", label=label)
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set(xlabel="predicted P(real)", ylabel="observed fraction real", title="Calibration (Platt-scaled on dev)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RD / "reliability.png", dpi=150)


def layer_weights(per_run: pd.DataFrame) -> None:
    ws = []
    for run in per_run[per_run.config.str.startswith("wls_")].run:
        ck = torch.load(Path("checkpoints/v2") / f"{run}.pt", map_location="cpu")
        ws.append(torch.softmax(ck["model"]["layer_logits"], 0).numpy())
    if not ws:
        return
    w = np.array(ws)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(range(13), w.mean(0), yerr=w.std(0), color="#2f6fb0", capsize=2)
    ax.set(xlabel="WavLM-Base+ layer", ylabel="learned weight", xticks=range(13),
           title="Layer weights learned by the weighted-layer back-end")
    fig.tight_layout()
    fig.savefig(RD / "layer_weights.png", dpi=150)


if __name__ == "__main__":
    main()

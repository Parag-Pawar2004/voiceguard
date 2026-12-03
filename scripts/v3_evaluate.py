"""Evaluate v3 runs against v2 on identical clips.

Test sets
  eval           ASVspoof 2019 LA eval subset (1,500 bona fide + 1,950 spoof, attacks A07-A19)
  eval_<cond>    1,000 of those clips through MP3, Opus, GSM phone, 10 dB noise, silence removed
  itw_test       In-the-Wild clips of 22 public figures never seen in training or selection

Deployed v3 system (declared before testing): mean logit of the 3 seeds of
dual-branch / full data, Platt-calibrated and thresholded on the combined dev set
(ASVspoof dev + In-the-Wild dev speakers).

Writes results/v3/{final.json, grid.csv, comparison.csv, robustness_heatmap.png, reliability.png}.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_evaluate import bootstrap_ci, ece  # noqa: E402
from v3_train import Source, build, itw_sources, predict  # noqa: E402

from voiceguard.metrics import compute_eer  # noqa: E402
from voiceguard.ssl_models import AttnPoolTransformer, OCSoftmax  # noqa: E402

RD = Path("results/v3")
CONDS = ["mp3_32k", "opus_16k", "gsm_phone", "noise_10dB", "trimmed"]
DEPLOY = "dual_full"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def eer(sc, y):
    return 100 * compute_eer(sc[y == 1], sc[y == 0])[0]


class V2:
    """The deployed v2 model (attention + OC-Softmax) as a scorer on the same features."""

    def __init__(self):
        ck = torch.load("checkpoints/v2/attn_aug_ocsoftmax_s0.pt", map_location="cpu")
        self.m, self.oc = AttnPoolTransformer(), OCSoftmax()
        self.m.load_state_dict(ck["model"])
        self.oc.load_state_dict(ck["oc"])
        self.m.eval()

    @torch.no_grad()
    def __call__(self, seq, mid):
        return self.oc.score(self.m.embed(seq))

    def eval(self):
        return self


def sets() -> dict[str, list[Source]]:
    out = {"dev_asv": [Source("dev")], "dev_itw": itw_sources("dev"), "eval": [Source("eval")],
           "itw_test": itw_sources("test")}
    for c in CONDS:
        out[f"eval_{c}"] = [Source(f"eval_{c}")]
    return out


def main() -> None:
    torch.set_num_threads(2)
    RD.mkdir(parents=True, exist_ok=True)
    S = sets()
    scores: dict[str, dict[str, np.ndarray]] = {}
    labels: dict[str, np.ndarray] = {}
    models = {"v2_deployed": V2()}
    for ck in sorted(Path("checkpoints/v3").glob("*.pt")):
        c = torch.load(ck, map_location="cpu")
        m = build(c["arch"])
        m.load_state_dict(c["model"])
        models[ck.stem] = m
    for name, m in models.items():
        scores[name] = {}
        for t, srcs in S.items():
            sc, y = predict(m, srcs)
            scores[name][t] = sc
            labels[t] = y
        print("scored", name, flush=True)
    # seed ensembles (mean logit)
    for cfg in sorted({k.rsplit("_s", 1)[0] for k in scores if k != "v2_deployed"}):
        members = [k for k in scores if k.rsplit("_s", 1)[0] == cfg and k != "v2_deployed"]
        scores[f"{cfg}_ens"] = {t: np.mean([scores[k][t] for k in members], 0) for t in S}
    np.savez_compressed(RD / "all_scores.npz", **{f"{r}__{t}": s for r, d in scores.items() for t, s in d.items()})

    tests = ["eval", "itw_test"] + [f"eval_{c}" for c in CONDS]
    rows = []
    for name, d in scores.items():
        cfg = name if name.endswith("_ens") or name == "v2_deployed" else name.rsplit("_s", 1)[0]
        rows.append({"system": name, "config": cfg, **{t: eer(d[t], labels[t]) for t in tests},
                     "dev_asv": eer(d["dev_asv"], labels["dev_asv"]), "dev_itw": eer(d["dev_itw"], labels["dev_itw"])})
    per = pd.DataFrame(rows)
    per.to_csv(RD / "per_run.csv", index=False)
    single = per[~per.system.str.endswith("_ens") & (per.system != "v2_deployed")]
    g = single.groupby("config")[["dev_asv", "dev_itw"] + tests]
    grid = (g.mean().round(2).astype(str) + " ± " + g.std().fillna(0).round(2).astype(str))
    grid["seeds"] = g.size()
    ens = per[per.system.str.endswith("_ens") | (per.system == "v2_deployed")].set_index("system")[["dev_asv", "dev_itw"] + tests].round(2)
    grid.to_csv(RD / "grid.csv")
    ens.to_csv(RD / "ensembles.csv")
    print(grid.to_string())
    print(ens.to_string())

    # deployed: calibrate + threshold on combined dev
    d = scores[f"{DEPLOY}_ens"]
    dev_s = np.r_[d["dev_asv"], d["dev_itw"]]
    dev_y = np.r_[labels["dev_asv"], labels["dev_itw"]]
    th = compute_eer(dev_s[dev_y == 1], dev_s[dev_y == 0])[1]
    platt = LogisticRegression(C=1e4).fit(dev_s[:, None], dev_y)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    v2 = scores["v2_deployed"]
    final = {"system": f"{DEPLOY}_ens", "members": sorted(k for k in models if k.startswith(DEPLOY + "_s")),
             "threshold": th, "platt": {"a": a, "b": b}, "tests": {}}
    comp = []
    for t in tests:
        y = labels[t]
        p = 1 / (1 + np.exp(-(a * d[t] + b)))
        lo, hi = bootstrap_ci(d[t], y)
        vlo, vhi = bootstrap_ci(v2[t], y)
        final["tests"][t] = {"eer": eer(d[t], y), "ci95": [lo, hi], "v2_eer": eer(v2[t], y), "v2_ci95": [vlo, vhi],
                             "ece": ece(p, y), "acc_at_threshold": float(np.mean((d[t] > th) == (y == 1))),
                             "n_bona": int((y == 1).sum()), "n_spoof": int((y == 0).sum())}
        comp.append({"test": t, "v2 EER %": round(eer(v2[t], y), 2), "v3 EER %": round(eer(d[t], y), 2),
                     "v3 95% CI": f"{lo:.1f}-{hi:.1f}", "v3 acc @thr": round(final["tests"][t]["acc_at_threshold"], 3),
                     "v3 ECE": round(final["tests"][t]["ece"], 3)})
    json.dump(final, open(RD / "final.json", "w"), indent=1)
    comp = pd.DataFrame(comp)
    comp.to_csv(RD / "comparison.csv", index=False)
    print(comp.to_string(index=False))
    plots(scores, labels, a, b, tests)


def plots(scores, labels, a, b, tests) -> None:
    order = [("v2_deployed", "v2 (deployed before)"), ("seq_full_ens", "attention only + ITW data"),
             ("dual_asv_ens", "dual-branch, ASVspoof data only"), ("dual_full_ens", "v3: dual-branch + ITW data")]
    names = {"eval": "ASVspoof eval", "itw_test": "In-the-Wild\n(unseen speakers)", "eval_mp3_32k": "MP3 32k",
             "eval_opus_16k": "Opus 16k", "eval_gsm_phone": "GSM phone", "eval_noise_10dB": "noise 10 dB",
             "eval_trimmed": "silence\nremoved"}
    rows = [(lab, [eer(scores[k][t], labels[t]) for t in tests]) for k, lab in order if k in scores]
    m = np.array([r[1] for r in rows])
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(rows) + 1.6))
    im = ax.imshow(m, cmap="RdYlGn_r", vmin=0, vmax=30, aspect="auto")
    ax.set_xticks(range(len(tests)), [names[t] for t in tests], fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=9,
                    color="black" if 6 < m[i, j] < 24 else "white")
    ax.set_title("EER (%) by test set, lower is better", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(RD / "robustness_heatmap.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    edges = np.linspace(0, 1, 11)
    d = scores["dual_full_ens"]
    for t, lab in [("eval", "ASVspoof eval"), ("itw_test", "In-the-Wild (unseen speakers)")]:
        p = 1 / (1 + np.exp(-(a * d[t] + b)))
        idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
        xs = [p[idx == k].mean() for k in range(10) if (idx == k).sum() > 15]
        ys = [labels[t][idx == k].mean() for k in range(10) if (idx == k).sum() > 15]
        ax.plot(xs, ys, marker="o", label=lab)
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set(xlabel="predicted P(real)", ylabel="observed fraction real", title="v3 calibration (dev-fitted)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RD / "reliability.png", dpi=150)


if __name__ == "__main__":
    main()

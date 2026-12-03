"""Per-attack breakdown and alternative operating points for the deployed v3 ensemble.

The deployed threshold sits at the equal-error point of the combined dev set. On the
ASVspoof eval attacks (A07-A19, none of which appear in dev) that threshold accepts
about 23% of fakes as real. This script

1. breaks errors down by attack (EER and fake-accept rate at each threshold), and
2. derives stricter operating points from the dev set only, by the share of real dev
   clips each may flag (3%, 8%), then reports fakes caught and real clips flagged on test.

Fixing the dev fake-accept rate instead does not help: the dev attacks (A01-A06) are
easy, so any fixed rate lands below the equal-error threshold.

No test data is used to choose a threshold. Reads results/v3/all_scores.npz.
Writes results/v3/per_attack.csv, results/v3/operating_points.csv and
models/v3/config.json["operating_points"].
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceguard.metrics import compute_eer  # noqa: E402

FD, RD, CFG = Path("features_v2"), Path("results/v3"), Path("models/v3/config.json")
RUN = "dual_full_ens"
TESTS = ["eval", "itw_test", "eval_mp3_32k", "eval_opus_16k", "eval_gsm_phone", "eval_noise_10dB", "eval_trimmed"]
TARGET_FRR = {"strict": 0.03, "paranoid": 0.08}


def meta(name: str) -> pd.DataFrame:
    if name in ("dev_itw", "itw_test"):
        split = "dev" if name == "dev_itw" else "test"
        sp = pd.read_csv(FD / "itw_split.csv").set_index(["source", "row"]).split
        parts = []
        for f in ("itw", "itw_rest"):
            m = pd.read_csv(FD / f"{f}_meta.csv")
            s = sp.reindex(pd.MultiIndex.from_arrays([m.source, m.row])).to_numpy()
            parts.append(m[s == split])
        return pd.concat(parts, ignore_index=True)
    return pd.read_csv(FD / f"{'dev' if name == 'dev_asv' else name}_meta.csv")


def threshold_at_frr(scores: np.ndarray, y: np.ndarray, frr: float) -> float:
    """Threshold that flags a share frr of real clips (real scored at or below it)."""
    return float(np.quantile(scores[y == 1], frr))


def rates(scores: np.ndarray, y: np.ndarray, th: float) -> tuple[float, float]:
    """(fake-accept rate, real-reject rate) in percent."""
    return 100 * float(np.mean(scores[y == 0] > th)), 100 * float(np.mean(scores[y == 1] <= th))


def main() -> None:
    d = np.load(RD / "all_scores.npz")
    S = {t: d[f"{RUN}__{t}"] for t in ["dev_asv", "dev_itw"] + TESTS}
    M = {t: meta(t) for t in S}
    for t in S:
        assert len(M[t]) == len(S[t]), (t, len(M[t]), len(S[t]))
    Y = {t: M[t].label.to_numpy() for t in S}

    dev_s, dev_y = np.r_[S["dev_asv"], S["dev_itw"]], np.r_[Y["dev_asv"], Y["dev_itw"]]
    points = {"balanced": float(compute_eer(dev_s[dev_y == 1], dev_s[dev_y == 0])[1])}
    for name, frr in TARGET_FRR.items():
        points[name] = threshold_at_frr(dev_s, dev_y, frr)

    rows = []
    for t in TESTS:
        for name, th in points.items():
            fa, fr = rates(S[t], Y[t], th)
            rows.append({"test": t, "mode": name, "threshold": round(th, 3),
                         "fake accepted %": round(fa, 1), "real flagged %": round(fr, 1)})
    op = pd.DataFrame(rows)
    op.to_csv(RD / "operating_points.csv", index=False)
    print(op.pivot(index="test", columns="mode", values=["fake accepted %", "real flagged %"]).to_string())

    m, s = M["eval"], S["eval"]
    bona = s[m.label == 1]
    att = []
    for a in sorted(m.attack[m.label == 0].unique()):
        sp = s[(m.attack == a).to_numpy()]
        r = {"attack": a, "n": len(sp), "EER %": round(100 * compute_eer(bona, sp)[0], 2)}
        for name, th in points.items():
            r[f"accepted @{name} %"] = round(100 * float(np.mean(sp > th)), 1)
        att.append(r)
    att = pd.DataFrame(att)
    att.to_csv(RD / "per_attack.csv", index=False)
    print(att.to_string(index=False))

    cfg = json.loads(CFG.read_text())
    cfg["operating_points"] = {k: round(v, 4) for k, v in points.items()}
    cfg["threshold"] = points["balanced"]
    CFG.write_text(json.dumps(cfg, indent=1) + "\n")


if __name__ == "__main__":
    main()

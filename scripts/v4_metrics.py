"""All detection metrics from saved clip scores (results/v4/scores/<set>.parquet) -> results/v4/benchmarks.{csv,json}.

EER        equal error rate, %                      minDCF / actDCF  ASVspoof 5 Track 1 costs (Cmiss 1, Cfa 10, P(spoof) 0.05)
Cllr       calibration cost in bits                 AUC, and at the FIXED deployed threshold: accuracy, balanced accuracy,
                                                    precision, recall, F1 (fake = positive), FPR (real flagged), FNR (fake missed)
Higher score = more likely real speech.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def rates(bona: np.ndarray, spoof: np.ndarray):
    """Sorted thresholds with miss (bona rejected) and false-acceptance (spoof accepted) rates."""
    s = np.concatenate([bona, spoof])
    y = np.concatenate([np.ones(len(bona)), np.zeros(len(spoof))])
    o = np.argsort(s, kind="mergesort")
    s, y = s[o], y[o]
    miss = np.concatenate([[0], np.cumsum(y) / len(bona)])
    fa = np.concatenate([[1], 1 - np.cumsum(1 - y) / len(spoof)])
    return np.concatenate([[-np.inf], s]), miss, fa


def eer(bona, spoof) -> float:
    _, m, f = rates(bona, spoof)
    i = np.argmin(np.abs(m - f))
    return 50 * float(m[i] + f[i])


def dcf(miss, fa, p_spoof=0.05, c_miss=1.0, c_fa=10.0):
    return (c_miss * (1 - p_spoof) * miss + c_fa * p_spoof * fa) / min(c_miss * (1 - p_spoof), c_fa * p_spoof)


def auc(bona, spoof) -> float:
    _, m, f = rates(bona, spoof)
    return 100 * float(np.trapezoid(1 - m[::-1], f[::-1]))


def cllr(llr_b, llr_s) -> float:
    return float(0.5 * (np.logaddexp(0, -llr_b).mean() + np.logaddexp(0, llr_s).mean()) / np.log(2))


def summary(bona, spoof, threshold, platt=None) -> dict:
    _, m, f = rates(bona, spoof)
    fpr, fnr = float((bona <= threshold).mean()), float((spoof > threshold).mean())
    tp, fp = (1 - fnr) * len(spoof), fpr * len(bona)
    prec, rec = tp / max(tp + fp, 1e-9), 1 - fnr
    r = {"n_real": len(bona), "n_fake": len(spoof), "EER": eer(bona, spoof), "minDCF": float(dcf(m, f).min()), "AUC": auc(bona, spoof),
         "accuracy": 100 * (1 - (fpr * len(bona) + fnr * len(spoof)) / (len(bona) + len(spoof))), "balanced_accuracy": 100 * (1 - (fpr + fnr) / 2),
         "precision": 100 * prec, "recall": 100 * rec, "F1": 200 * prec * rec / max(prec + rec, 1e-9), "FPR": 100 * fpr, "FNR": 100 * fnr}
    # macro F1 = mean of the F1 of both classes; unlike F1 it does not depend on which class is common
    p2, r2 = (1 - fpr) * len(bona) / max((1 - fpr) * len(bona) + fnr * len(spoof), 1e-9), 1 - fpr
    r["macro_F1"] = (r["F1"] + 200 * p2 * r2 / max(p2 + r2, 1e-9)) / 2
    if platt:
        lb, ls = platt["a"] * bona + platt["b"], platt["a"] * spoof + platt["b"]
        bayes = np.log(10 * 0.05 / (1 * 0.95))
        r["Cllr"] = cllr(lb, ls)
        r["actDCF"] = float(dcf((lb <= bayes).mean(), (ls > bayes).mean()))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


def ci(bona, spoof, n=200, cap=60000, seed=0):
    """95% bootstrap interval of the EER (clip level, per class)."""
    g = np.random.default_rng(seed)
    e = [eer(g.choice(bona, min(len(bona), cap)), g.choice(spoof, min(len(spoof), cap))) for _ in range(n)]
    return [round(float(x), 3) for x in np.percentile(e, [2.5, 97.5])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=Path("results/v4/scores"))
    ap.add_argument("--systems", nargs="+", default=["large", "lite", "v3"])
    ap.add_argument("--config", type=Path, default=Path("results/v4/calibration.json"))
    ap.add_argument("--out", type=Path, default=Path("results/v4"))
    a = ap.parse_args()
    cal = json.loads(a.config.read_text())
    rows = []
    for p in sorted(a.scores.glob("*.parquet")):
        d = pd.read_parquet(p)
        for s in a.systems:
            if s not in d:
                continue
            v = d[d[s].notna()]
            b, f = v[v.label == 1][s].to_numpy(float), v[v.label == 0][s].to_numpy(float)
            r = {"set": p.stem, "system": s, **summary(b, f, cal[s]["threshold"], cal[s].get("platt")), "EER_ci": ci(b, f)}
            r["skipped"] = int(d[s].isna().sum())
            rows.append(r)
            print(f"{p.stem:26s}{s:7s} EER {r['EER']:6.2f}  minDCF {r['minDCF']:.3f}  AUC {r['AUC']:.2f}  bAcc {r['balanced_accuracy']:.1f}  F1 {r['F1']:.1f}")
    pd.DataFrame(rows).to_csv(a.out / "benchmarks.csv", index=False)
    (a.out / "benchmarks.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

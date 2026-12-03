"""Equal error rate (EER), the primary ASVspoof countermeasure metric."""
from __future__ import annotations

import numpy as np


def compute_eer(bona_scores: np.ndarray, spoof_scores: np.ndarray) -> tuple[float, float]:
    """Return (EER, threshold). Higher scores must mean "more bona fide".

    Sweeps every score as a threshold: FRR = bona fide rejected, FAR = spoof
    accepted. EER is where the two error rates cross.
    """
    bona = np.asarray(bona_scores, dtype=np.float64)
    spoof = np.asarray(spoof_scores, dtype=np.float64)
    scores = np.concatenate([bona, spoof])
    labels = np.concatenate([np.ones(len(bona)), np.zeros(len(spoof))])
    order = np.argsort(scores, kind="mergesort")
    labels, scores = labels[order], scores[order]
    # threshold placed just above scores[i]: everything <= scores[i] is rejected
    frr = np.concatenate([[0.0], np.cumsum(labels) / len(bona)])
    far = np.concatenate([[1.0], 1 - np.cumsum(1 - labels) / len(spoof)])
    thresholds = np.concatenate([[scores[0] - 1e-6], scores])
    i = np.argmin(np.abs(frr - far))
    return float((frr[i] + far[i]) / 2), float(thresholds[i])


def det_curve(bona_scores: np.ndarray, spoof_scores: np.ndarray, n: int = 500):
    """(FAR, FRR) pairs over a threshold sweep, for plotting."""
    lo = min(bona_scores.min(), spoof_scores.min())
    hi = max(bona_scores.max(), spoof_scores.max())
    th = np.linspace(lo, hi, n)
    frr = np.array([(bona_scores < t).mean() for t in th])
    far = np.array([(spoof_scores >= t).mean() for t in th])
    return far, frr

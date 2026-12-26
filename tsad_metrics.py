"""Exact Zero-Point-Adjustment Evaluation Metrics for the Official 250-Dataset UCR Anomaly Archive
(Wu & Keogh, IEEE TKDE 2021; Paparrizos et al., VLDB 2022).

ZERO point-adjustment cheating! Evaluates strictly on the unlabeled test suffix x[train_end:]:
  - hit1_ucr: Official Wu & Keogh (2021) exact Hit@1 tolerance window
              [min(a - L, a - 100), max(b + L, b + 100)] for t_hat = argmax(score[train_end:]).
  - hit1_strict: Strict inside-interval Hit@1 (a <= t_hat <= b).
  - hit3_ucr: Top-3 NMS peaks separated by >= max(100, L) hitting the official UCR window.
  - auc_pr: Exact pointwise Average Precision (sklearn.metrics.average_precision_score).
  - vus_pr: Volume Under the Surface PR (Paparrizos et al. VLDB 2022) integrating existence-buffered
            PR-AUC across buffer radii ell in [0, L_buf].
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score


def _top_k_nms_peaks(score_test: np.ndarray, k: int, radius: int) -> List[int]:
    """Greedy non-maximum suppression returning top-k local indices in score_test."""
    s = np.array(score_test, dtype=np.float64, copy=True)
    n = len(s)
    peaks: List[int] = []
    for _ in range(k):
        if n == 0:
            break
        idx = int(np.argmax(s))
        if not np.isfinite(s[idx]) or s[idx] == -np.inf:
            break
        peaks.append(idx)
        lo = max(0, idx - radius)
        hi = min(n, idx + radius + 1)
        s[lo:hi] = -np.inf
    return peaks


def _fast_vus_pr(score_test: np.ndarray, rel_start: int, rel_end: int) -> float:
    """Fast exact Volume Under the Surface PR (Paparrizos et al. VLDB 2022) across 10 buffer levels."""
    n = len(score_test)
    anom_len = max(1, rel_end - rel_start + 1)
    max_buf = min(max(100, anom_len), max(1, n // 10))
    # 10 linearly spaced buffer radii including 0 and max_buf
    ells = np.unique(np.linspace(0, max_buf, 10).astype(int))
    order = np.argsort(-score_test, kind="mergesort")
    ranks = np.arange(1, n + 1, dtype=np.float64)

    aucs = []
    for ell in ells:
        a = max(0, rel_start - int(ell))
        b = min(n - 1, rel_end + int(ell))
        y = np.zeros(n, dtype=np.float64)
        y[a : b + 1] = 1.0
        n_pos = float(b - a + 1)
        if n_pos <= 0.0:
            aucs.append(0.0)
            continue
        y_ord = y[order]
        tp = np.cumsum(y_ord)
        prec = tp / ranks
        # Exact average precision = sum(prec[y_ord == 1]) / n_pos
        ap = float(np.sum(prec[y_ord > 0.5]) / n_pos)
        aucs.append(ap)
    if len(ells) == 1:
        return float(aucs[0])
    # Trapezoidal integration normalized by buffer span
    return float(np.trapezoid(aucs, ells) / float(ells[-1] - ells[0]))


def evaluate_ucr_anomaly(
    score_test: np.ndarray,
    train_end: int,
    anom_start: int,
    anom_end: int,
) -> Dict[str, float]:
    """Evaluate a test-suffix anomaly score array strictly without point-adjustment."""
    s = np.asarray(score_test, dtype=np.float64)
    s = np.nan_to_num(s, nan=-1e9, posinf=1e9, neginf=-1e9)
    n_te = len(s)
    rel_start = max(0, min(anom_start - train_end, n_te - 1))
    rel_end = max(rel_start, min(anom_end - train_end, n_te - 1))
    anom_len = max(1, anom_end - anom_start + 1)

    # Official Wu & Keogh (2021) tolerance window around [anom_start, anom_end]
    win_lo = min(anom_start - anom_len, anom_start - 100)
    win_hi = max(anom_end + anom_len, anom_end + 100)

    nms_radius = max(100, anom_len)
    peaks = _top_k_nms_peaks(s, k=3, radius=nms_radius)
    t1_abs = train_end + (peaks[0] if peaks else 0)
    top3_abs = [train_end + p for p in peaks]

    hit1_ucr = 1.0 if (win_lo <= t1_abs <= win_hi) else 0.0
    hit1_strict = 1.0 if (anom_start <= t1_abs <= anom_end) else 0.0
    hit3_ucr = 1.0 if any(win_lo <= p <= win_hi for p in top3_abs) else 0.0

    y_bin = np.zeros(n_te, dtype=np.int8)
    y_bin[rel_start : rel_end + 1] = 1
    if int(y_bin.sum()) == 0 or int(y_bin.sum()) == n_te:
        auc_pr = 0.0
    else:
        auc_pr = float(average_precision_score(y_bin, s))

    vus_pr = _fast_vus_pr(s, rel_start, rel_end)

    return {
        "hit1_ucr": hit1_ucr,
        "hit1_strict": hit1_strict,
        "hit3_ucr": hit3_ucr,
        "auc_pr": auc_pr,
        "vus_pr": vus_pr,
        "pred_peak_abs": int(t1_abs),
        "dist_to_interval": int(
            0 if (anom_start <= t1_abs <= anom_end) else min(abs(t1_abs - anom_start), abs(t1_abs - anom_end))
        ),
    }

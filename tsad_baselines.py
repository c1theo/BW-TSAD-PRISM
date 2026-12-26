"""Head-to-Head Baselines and Controlled Ablations for the Official 250-Dataset UCR Anomaly Archive.

All detectors are strictly unsupervised and calibrate ONLY on x[:train_end]:
  1. BW-TSAD-PRISM (Full): 5-scale Z-norm + Amplitude AB-Join MP + Bidirectional AR + Spectral Surprise.
  2. MatrixProfile_SingleScale: Single period-scale Z-norm AB-Join Matrix Profile (DAMP/STOMP proxy).
  3. Spectral_Residual (SR): Microsoft KDD 2019 Spectral Residual saliency detector.
  4. AR_Residual: Train-fit bidirectional AR(8) prediction residual detector.
  5. Local_ZScore: Train-standardized point + rolling-window Z-score magnitude.
  6. IsolationForest_Window: Train-fit IsolationForest on sliding window statistical embeddings.
  7. Abl_NoMultiScale: BW-TSAD-PRISM restricted to a single period scale.
  8. Abl_NoABJoin: BW-TSAD-PRISM using full-series self-join instead of train-prefix AB-join.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from tsad_prism_engine import (
    BWTSADPrism,
    TSADPrismConfig,
    _calibrate_tail_score,
    _compute_ar_residual_channel,
    _smooth_boxcar,
    compute_mp_pair,
    estimate_train_period,
)


def _train_norm(x: np.ndarray, train_end: int) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    mu = float(np.mean(x64[:train_end]))
    sd = float(np.std(x64[:train_end]))
    return (x64 - mu) / (sd if sd > 1e-8 else 1.0)


def run_matrix_profile_single(x: np.ndarray, train_end: int) -> np.ndarray:
    x_norm = _train_norm(x, train_end)
    period = estimate_train_period(x_norm[:train_end])
    m = int(np.clip(period, 16, min(320, max(24, train_end // 6), max(24, (len(x) - train_end) // 4))))
    z_sc, _ = compute_mp_pair(x_norm, train_end, m, use_ab_join=True, use_left_causal=False, max_pairs_budget=4.0e8)
    return _smooth_boxcar(z_sc, max(5, min(15, m // 4)))


def run_spectral_residual(x: np.ndarray, train_end: int) -> np.ndarray:
    """Microsoft KDD 2019 Spectral Residual (SR) saliency map (zero-leakage test evaluation)."""
    x_norm = _train_norm(x, train_end)
    n = len(x_norm)
    # Compute SR over sliding chunks or full sequence cleanly
    seg = x_norm[train_end:]
    n_te = len(seg)
    F = np.fft.fft(seg)
    amp = np.abs(F)
    log_amp = np.log(amp + 1e-8)
    # 3-point moving average of log-amplitude spectrum (Ren et al. KDD 2019)
    avg_log = np.convolve(log_amp, np.ones(3) / 3.0, mode="same")
    sr = log_amp - avg_log
    phase = np.angle(F)
    saliency = np.abs(np.fft.ifft(np.exp(sr + 1j * phase)))
    return _smooth_boxcar(saliency, 7)


def run_ar_residual(x: np.ndarray, train_end: int) -> np.ndarray:
    x_norm = _train_norm(x, train_end)
    return _compute_ar_residual_channel(x_norm, train_end)


def run_local_zscore(x: np.ndarray, train_end: int) -> np.ndarray:
    x_norm = _train_norm(x, train_end)
    # Combine point Z-score and rolling local-mean/std Z-score strictly relative to train
    w = min(64, max(16, train_end // 50))
    cs1 = np.concatenate(([0.0], np.cumsum(x_norm)))
    cs2 = np.concatenate(([0.0], np.cumsum(x_norm ** 2)))
    rmean = (cs1[w:] - cs1[:-w]) / float(w)
    rstd = np.sqrt(np.maximum((cs2[w:] - cs2[:-w]) / float(w) - rmean ** 2, 0.0))
    # Pad back to full length centered
    pad_l = w // 2
    pad_r = len(x_norm) - len(rmean) - pad_l
    rm_full = np.pad(rmean, (pad_l, max(0, pad_r)), mode="edge")[: len(x_norm)]
    rs_full = np.pad(rstd, (pad_l, max(0, pad_r)), mode="edge")[: len(x_norm)]
    z_pt = np.abs(x_norm)
    z_m = np.abs(rm_full - np.mean(rm_full[:train_end])) / (np.std(rm_full[:train_end]) + 1e-6)
    z_s = np.abs(rs_full - np.mean(rs_full[:train_end])) / (np.std(rs_full[:train_end]) + 1e-6)
    comb = np.maximum.reduce([z_pt, z_m, z_s])
    return _smooth_boxcar(comb[train_end:], 7)


def run_isolation_forest_window(x: np.ndarray, train_end: int, seed: int = 42) -> np.ndarray:
    """Train-fit IsolationForest over strided sliding window summary features."""
    x_norm = _train_norm(x, train_end)
    n = len(x_norm)
    n_te = n - train_end
    period = estimate_train_period(x_norm[:train_end])
    w = int(np.clip(period, 16, min(128, max(16, train_end // 8))))
    hop = max(4, w // 4)

    tr_starts = np.arange(0, train_end - w + 1, hop, dtype=np.int64)
    te_starts = np.arange(max(0, train_end - w // 2), n - w + 1, hop, dtype=np.int64)
    if len(tr_starts) < 16 or len(te_starts) < 2:
        return np.zeros(n_te, dtype=np.float64)
    if len(tr_starts) > 2500:
        tr_starts = tr_starts[np.linspace(0, len(tr_starts) - 1, 2500, dtype=np.int64)]

    def _win_feats(starts: np.ndarray) -> np.ndarray:
        idx = starts[:, None] + np.arange(w, dtype=np.int64)[None, :]
        segs = x_norm[idx]
        d1 = np.diff(segs, axis=1)
        qs = np.quantile(segs, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1).T
        return np.column_stack([
            np.mean(segs, axis=1),
            np.std(segs, axis=1),
            np.min(segs, axis=1),
            np.max(segs, axis=1),
            np.max(segs, axis=1) - np.min(segs, axis=1),
            np.mean(np.abs(d1), axis=1),
            np.std(d1, axis=1),
            np.max(np.abs(d1), axis=1),
            qs,
        ])

    F_tr = _win_feats(tr_starts)
    F_te = _win_feats(te_starts)
    iso = IsolationForest(n_estimators=100, max_samples=min(256, len(F_tr)), random_state=seed, n_jobs=1)
    iso.fit(F_tr)
    sc_te = -iso.score_samples(F_te)
    centers = te_starts + (w // 2)
    return np.interp(np.arange(train_end, n, dtype=np.float64), centers.astype(np.float64), sc_te)


def run_abl_no_multiscale(x: np.ndarray, train_end: int) -> np.ndarray:
    return BWTSADPrism(TSADPrismConfig(use_multi_scale=False, use_ab_join=True)).score(x, train_end)


def run_abl_no_abjoin(x: np.ndarray, train_end: int) -> np.ndarray:
    return BWTSADPrism(TSADPrismConfig(use_multi_scale=True, use_ab_join=False)).score(x, train_end)

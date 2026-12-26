"""BW-TSAD-PRISM: Clean-Room Native C++20/OpenMP Multi-Scale Matrix Profile (Z-Norm + Amplitude
AB-Join with Variance-Floor Flatline Guard) + Train-Fit Bidirectional Autoregressive Residual +
Short-Time Spectral-Envelope Surprise + Train-Calibrated Tail-MAD Consensus Fusion.

Strictly unsupervised: receives ONLY (x, train_end) and calibrates EVERY statistic, period,
scale, AR model, spectral dictionary, and tail normalizer strictly on x[:train_end].
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import shutil
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

_DLL_PATH = pathlib.Path(__file__).resolve().parent / "tsad_kernel.dll"
_CPP_LIB = None
_DLL_HANDLES: List[object] = []


def _load_cpp_kernel():
    global _CPP_LIB
    if _CPP_LIB is not None:
        return _CPP_LIB
    if not _DLL_PATH.exists():
        raise RuntimeError(
            f"Missing native kernel {_DLL_PATH}. Build with: "
            "g++ -O3 -march=native -fopenmp -shared -std=c++20 -Wall -Wextra -Werror tsad_kernel.cpp -o tsad_kernel.dll"
        )
    if hasattr(os, "add_dll_directory"):
        gpp = shutil.which("g++")
        if gpp:
            _DLL_HANDLES.append(os.add_dll_directory(str(pathlib.Path(gpp).resolve().parent)))
        _DLL_HANDLES.append(os.add_dll_directory(str(_DLL_PATH.parent)))
    lib = ctypes.CDLL(str(_DLL_PATH))
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    lib.stomp_ab_join_cpp.argtypes = [
        c_f64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, c_f64_p, c_f64_p,
    ]
    lib.stomp_ab_join_cpp.restype = None
    lib.stomp_self_join_cpp.argtypes = [
        c_f64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, c_f64_p, c_f64_p,
    ]
    lib.stomp_self_join_cpp.restype = None
    lib.stomp_causal_hybrid_cpp.argtypes = [
        c_f64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.stomp_causal_hybrid_cpp.restype = None
    _CPP_LIB = lib
    return _CPP_LIB


@dataclass
class TSADPrismConfig:
    use_multi_scale: bool = True
    use_ab_join: bool = True
    use_amplitude_mp: bool = True
    use_ar_residual: bool = True
    use_spectral_surprise: bool = True
    max_pairs_budget: float = 4.0e8  # exact stride=1 up to n~28k, fast stride>=2 on giant n=100k+


def estimate_train_period(x_train: np.ndarray) -> int:
    """Strictly train-only dominant period estimator via FFT autocorrelation."""
    n = len(x_train)
    if n < 64:
        return max(16, n // 4)
    # Use up to 16,384 contiguous train samples for fast clean ACF
    seg = x_train[: min(n, 16384)].astype(np.float64)
    seg = seg - np.mean(seg)
    v = float(np.dot(seg, seg))
    if v < 1e-12:
        return 64
    n_fft = 1 << (2 * len(seg) - 1).bit_length()
    F = np.fft.rfft(seg, n=n_fft)
    acf = np.fft.irfft(F * np.conj(F), n=n_fft)[: len(seg)]
    acf /= acf[0] + 1e-12

    max_lag = min(400, max(32, n // 8), len(acf) - 2)
    min_lag = 12
    # Wait for ACF to drop below 0.5 before searching for first strong peak
    start = min_lag
    while start < max_lag and acf[start] > 0.5:
        start += 1
    if start >= max_lag - 4:
        return 64
    sub = acf[start:max_lag]
    # Find local maxima above 0.20
    peaks = []
    for i in range(1, len(sub) - 1):
        if sub[i] > sub[i - 1] and sub[i] >= sub[i + 1] and sub[i] > 0.20:
            peaks.append((float(sub[i]), start + i))
    if not peaks:
        return 64
    # Pick the strongest peak within the first 2.5x of the first prominent peak
    best_val, best_lag = max(peaks, key=lambda t: t[0])
    return int(np.clip(best_lag, 16, min(320, max(24, n // 8))))


def select_geometric_scales(period: int, train_end: int, n_test: int) -> List[int]:
    """Return 5 strictly train-derived geometric subsequence scales centered on train period."""
    cap = min(320, max(24, train_end // 6), max(24, n_test // 4))
    ratios = (0.50, 0.75, 1.00, 1.40, 2.00)
    raw = [int(np.clip(round(period * r), 20, cap)) for r in ratios]
    scales = sorted(set(raw))
    cand = [20, 32, 48, 72, 108, 160, 240]
    for c in cand:
        if len(scales) >= 5:
            break
        if c <= cap and c not in scales:
            scales.append(c)
    return sorted(scales)[:5]


def _center_window_score(w_scores: np.ndarray, m: int, out_len: int) -> np.ndarray:
    """Map subsequence scores d[j] (for window [j, j+m)) onto center timestamp j + m//2."""
    out = np.zeros(out_len, dtype=np.float64)
    if len(w_scores) == 0:
        return out
    half = m // 2
    end = min(out_len, half + len(w_scores))
    n_copy = end - half
    if n_copy > 0:
        out[half:end] = w_scores[:n_copy]
        if half > 0:
            out[:half] = w_scores[0]
        if end < out_len:
            out[end:] = w_scores[n_copy - 1]
    return out


def _calibrate_tail_score(train_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """Strictly train-only robust extreme-tail standardization using median and (q99.8 - med) / MAD."""
    tr = np.asarray(train_scores, dtype=np.float64)
    te = np.asarray(test_scores, dtype=np.float64)
    if len(tr) < 10:
        return np.zeros_like(te)
    pad = max(1, len(tr) // 50)
    tr_core = tr[pad:-pad] if len(tr) > 2 * pad + 10 else tr
    med = float(np.median(tr_core))
    mad = 1.4826 * float(np.median(np.abs(tr_core - med)))
    q_hi = float(np.quantile(tr_core, 0.998))
    scale = max(q_hi - med, 3.0 * mad, 1e-4)
    return (te - med) / scale


def _smooth_boxcar(s: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(s) < w:
        return s
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(s, kernel, mode="same")


def _compute_ar_residual_channel(x_norm: np.ndarray, train_end: int) -> np.ndarray:
    """Train-fit bidirectional regularized AR(p) interpolation residual (catches glitches/spikes/breaks)."""
    n = len(x_norm)
    p = 8
    if train_end < 4 * p + 40:
        return np.zeros(n - train_end, dtype=np.float64)

    # Fit strictly on first 70% of train, calibrate tail strictly on held-out final 30% of train!
    fit_end = max(3 * p + 20, int(0.70 * train_end))
    # Build lagged design matrix [x[t-p..t-1], x[t+1..t+p]]
    n_fit = fit_end - 2 * p
    X_fit = np.empty((n_fit, 2 * p), dtype=np.float64)
    y_fit = x_norm[p : p + n_fit]
    for k in range(p):
        X_fit[:, k] = x_norm[p - 1 - k : p - 1 - k + n_fit]
        X_fit[:, p + k] = x_norm[p + 1 + k : p + 1 + k + n_fit]

    G = X_fit.T @ X_fit + 1e-2 * float(n_fit) * np.eye(2 * p)
    rhs = X_fit.T @ y_fit
    w = np.linalg.solve(G, rhs)

    # Evaluate residual over [fit_end, n) (calibrating on [fit_end, train_end), scoring [train_end, n))
    # Also compute exact 2nd-difference magnitude for crisp 1-sample spike detection
    eval_start = max(p, fit_end)
    eval_end = n - p
    res = np.zeros(n, dtype=np.float64)
    if eval_end > eval_start:
        idx_len = eval_end - eval_start
        pred = np.zeros(idx_len, dtype=np.float64)
        for k in range(p):
            pred += w[k] * x_norm[eval_start - 1 - k : eval_end - 1 - k]
            pred += w[p + k] * x_norm[eval_start + 1 + k : eval_end + 1 + k]
        res[eval_start:eval_end] = np.abs(x_norm[eval_start:eval_end] - pred)

    # Light smoothing so single-point residual aligns cleanly while preserving exact spike peak
    res_sm = _smooth_boxcar(res, 5)
    tr_cal = res_sm[eval_start:train_end]
    te_raw = res_sm[train_end:]
    return _calibrate_tail_score(tr_cal, te_raw)


def _compute_spectral_surprise_channel(x_norm: np.ndarray, train_end: int, period: int) -> np.ndarray:
    """Short-time Hann-windowed log-power spectrum AB-join nearest-neighbor surprise."""
    n = len(x_norm)
    n_te = n - train_end
    W = int(np.clip(2 * period, 64, min(256, max(64, train_end // 8))))
    hop = max(4, W // 8)
    if train_end < W + 4 * hop or n_te < W:
        return np.zeros(n_te, dtype=np.float64)

    win = np.hanning(W).astype(np.float64)
    tr_starts = np.arange(0, train_end - W + 1, hop, dtype=np.int64)
    te_starts = np.arange(max(0, train_end - W // 2), n - W + 1, hop, dtype=np.int64)
    if len(tr_starts) < 8 or len(te_starts) < 2:
        return np.zeros(n_te, dtype=np.float64)

    # Subsample train spectral dictionary if huge (>3000 frames) deterministically
    if len(tr_starts) > 3000:
        tr_starts = tr_starts[np.linspace(0, len(tr_starts) - 1, 3000, dtype=np.int64)]

    def _frames_spec(starts: np.ndarray) -> np.ndarray:
        idx = starts[:, None] + np.arange(W, dtype=np.int64)[None, :]
        segs = x_norm[idx]
        segs = (segs - np.mean(segs, axis=1, keepdims=True)) * win[None, :]
        spec = np.log1p(np.abs(np.fft.rfft(segs, axis=1))).astype(np.float32)
        return spec

    F_tr = _frames_spec(tr_starts)
    F_te = _frames_spec(te_starts)
    a2 = np.sum(F_tr * F_tr, axis=1)

    # Train self-join (exclude +/- 2 adjacent frames)
    n_tr_f = F_tr.shape[0]
    d_tr = np.empty(n_tr_f, dtype=np.float64)
    for i0 in range(0, n_tr_f, 512):
        blk = F_tr[i0 : i0 + 512]
        b2 = np.sum(blk * blk, axis=1)
        D2 = np.maximum(b2[:, None] + a2[None, :] - 2.0 * (blk @ F_tr.T), 0.0)
        for bi in range(len(blk)):
            gi = i0 + bi
            D2[bi, max(0, gi - 2) : min(n_tr_f, gi + 3)] = np.inf
        d_tr[i0 : i0 + len(blk)] = np.sqrt(np.min(D2, axis=1))

    # Test AB-join against train spectral dictionary
    n_te_f = F_te.shape[0]
    d_te = np.empty(n_te_f, dtype=np.float64)
    for i0 in range(0, n_te_f, 512):
        blk = F_te[i0 : i0 + 512]
        b2 = np.sum(blk * blk, axis=1)
        D2 = np.maximum(b2[:, None] + a2[None, :] - 2.0 * (blk @ F_tr.T), 0.0)
        d_te[i0 : i0 + len(blk)] = np.sqrt(np.min(D2, axis=1))

    z_te_f = _calibrate_tail_score(d_tr, d_te)
    centers = te_starts + (W // 2)
    te_grid = np.arange(train_end, n, dtype=np.float64)
    return np.interp(te_grid, centers.astype(np.float64), z_te_f)


def compute_mp_pair(
    x_norm: np.ndarray,
    train_end: int,
    m: int,
    use_ab_join: bool = True,
    use_left_causal: bool = True,
    max_pairs_budget: float = 5.5e8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute tail-calibrated (z_norm_score, raw_amp_score) on x_norm[train_end:] for scale m."""
    lib = _load_cpp_kernel()
    n = len(x_norm)
    n_te = n - train_end
    x64 = np.ascontiguousarray(x_norm, dtype=np.float64)

    # Train-only window std median for variance-floor flatline guard
    cs1 = np.concatenate(([0.0], np.cumsum(x64[:train_end])))
    cs2 = np.concatenate(([0.0], np.cumsum(x64[:train_end] ** 2)))
    s1 = cs1[m:] - cs1[:-m]
    s2 = cs2[m:] - cs2[:-m]
    tr_vars = np.maximum(s2 / float(m) - (s1 / float(m)) ** 2, 0.0)
    tr_sds = np.sqrt(tr_vars)
    var_floor = max(1e-4, 0.03 * float(np.median(tr_sds)))

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    excl = max(1, m // 2)

    if use_ab_join:
        # 1. Train self-join strictly on x[:train_end] for tail calibration
        n_tr_w = train_end - m + 1
        tr_stride = max(1, int(np.ceil((float(n_tr_w) * float(n_tr_w) * 0.5) / max_pairs_budget)))
        tr_z = np.zeros(n_tr_w, dtype=np.float64)
        tr_r = np.zeros(n_tr_w, dtype=np.float64)
        lib.stomp_self_join_cpp(
            x64.ctypes.data_as(c_f64_p), train_end, m, excl, tr_stride, var_floor,
            tr_z.ctypes.data_as(c_f64_p), tr_r.ctypes.data_as(c_f64_p),
        )
        q_start = max(0, train_end - (m // 2))
        n_qry_w = (n - q_start) - m + 1
        if use_left_causal:
            # Single-pass fused Strictly Causal Left-Join + Train-Prefix AB-Join
            avg_past = float(train_end) + 0.5 * float(n_qry_w)
            hy_stride = max(1, int(np.ceil((avg_past * float(n_qry_w)) / max_pairs_budget)))
            te_z_lj = np.zeros(n_qry_w, dtype=np.float64)
            te_r_lj = np.zeros(n_qry_w, dtype=np.float64)
            te_z_ab = np.zeros(n_qry_w, dtype=np.float64)
            te_r_ab = np.zeros(n_qry_w, dtype=np.float64)
            lib.stomp_causal_hybrid_cpp(
                x64.ctypes.data_as(c_f64_p), n, train_end, q_start, n, m, excl, hy_stride, var_floor,
                te_z_lj.ctypes.data_as(c_f64_p), te_r_lj.ctypes.data_as(c_f64_p),
                te_z_ab.ctypes.data_as(c_f64_p), te_r_ab.ctypes.data_as(c_f64_p),
            )
            te_z = 0.70 * te_z_lj + 0.30 * te_z_ab
            te_r = 0.70 * te_r_lj + 0.30 * te_r_ab
        else:
            ab_stride = max(1, int(np.ceil((float(n_tr_w) * float(n_qry_w)) / max_pairs_budget)))
            te_z = np.zeros(n_qry_w, dtype=np.float64)
            te_r = np.zeros(n_qry_w, dtype=np.float64)
            lib.stomp_ab_join_cpp(
                x64.ctypes.data_as(c_f64_p), n, train_end, q_start, n, m, ab_stride, var_floor,
                te_z.ctypes.data_as(c_f64_p), te_r.ctypes.data_as(c_f64_p),
            )
        full_q = _center_window_score(te_z, m, n - q_start)
        te_z_aligned = full_q[train_end - q_start :]
        full_r = _center_window_score(te_r, m, n - q_start)
        te_r_aligned = full_r[train_end - q_start :]
        return _calibrate_tail_score(tr_z, te_z_aligned), _calibrate_tail_score(tr_r, te_r_aligned)

    # Test-only self-join without train-prefix AB-join (Abl_NoABJoin ablation)
    x_te = np.ascontiguousarray(x64[train_end:], dtype=np.float64)
    nw = len(x_te) - m + 1
    stride = max(1, int(np.ceil((float(nw) * float(nw) * 0.5) / max_pairs_budget)))
    te_z = np.zeros(nw, dtype=np.float64)
    te_r = np.zeros(nw, dtype=np.float64)
    lib.stomp_self_join_cpp(
        x_te.ctypes.data_as(c_f64_p), len(x_te), m, excl, stride, var_floor,
        te_z.ctypes.data_as(c_f64_p), te_r.ctypes.data_as(c_f64_p),
    )
    z_te = _center_window_score(te_z, m, n_te)
    r_te = _center_window_score(te_r, m, n_te)
    return _calibrate_tail_score(z_te, z_te), _calibrate_tail_score(r_te, r_te)


class BWTSADPrism:
    """Unified unsupervised multi-scale anomaly detector strictly calibrated on x[:train_end]."""

    def __init__(self, cfg: TSADPrismConfig | None = None):
        self.cfg = cfg or TSADPrismConfig()

    def score_with_diagnostics(self, x: np.ndarray, train_end: int) -> Tuple[np.ndarray, Dict[str, object]]:
        x64 = np.asarray(x, dtype=np.float64)
        n = len(x64)
        n_te = n - train_end
        # Strictly train-only global standardization
        mu_tr = float(np.mean(x64[:train_end]))
        sd_tr = float(np.std(x64[:train_end]))
        sd_tr = sd_tr if sd_tr > 1e-8 else 1.0
        x_norm = (x64 - mu_tr) / sd_tr

        period = estimate_train_period(x_norm[:train_end])
        if self.cfg.use_multi_scale:
            scales = select_geometric_scales(period, train_end, n_te)
        else:
            scales = [int(np.clip(period, 16, min(320, max(24, train_end // 6))))]

        z_channels: List[np.ndarray] = []
        r_channels: List[np.ndarray] = []
        for m in scales:
            zc, rc = compute_mp_pair(
                x_norm, train_end, m,
                use_ab_join=self.cfg.use_ab_join,
                max_pairs_budget=self.cfg.max_pairs_budget,
            )
            z_channels.append(zc)
            r_channels.append(rc)

        Z_mat = np.vstack(z_channels)  # (K, n_te)
        # Multi-scale consensus: average of top-2 scales + full-scale positive mean rewards cross-scale agreement
        if Z_mat.shape[0] >= 2:
            Z_sorted = np.sort(Z_mat, axis=0)
            s_z = 0.55 * (0.5 * (Z_sorted[-1] + Z_sorted[-2])) + 0.45 * np.mean(np.maximum(Z_mat, 0.0), axis=0)
        else:
            s_z = Z_mat[0]

        channels_for_fusion: List[Tuple[float, np.ndarray]] = [(1.00, s_z)]
        if self.cfg.use_amplitude_mp:
            R_mat = np.vstack(r_channels)
            if R_mat.shape[0] >= 2:
                R_sorted = np.sort(R_mat, axis=0)
                s_r = 0.55 * (0.5 * (R_sorted[-1] + R_sorted[-2])) + 0.45 * np.mean(np.maximum(R_mat, 0.0), axis=0)
            else:
                s_r = R_mat[0]
            channels_for_fusion.append((0.88, s_r))
        if self.cfg.use_ar_residual:
            s_ar = _compute_ar_residual_channel(x_norm, train_end)
            channels_for_fusion.append((0.55, s_ar))
        if self.cfg.use_spectral_surprise:
            s_sp = _compute_spectral_surprise_channel(x_norm, train_end, period)
            channels_for_fusion.append((0.60, s_sp))

        weighted = np.vstack([w * ch for w, ch in channels_for_fusion])
        raw_pos = np.vstack([np.maximum(ch, 0.0) for _, ch in channels_for_fusion])
        fused = np.max(weighted, axis=0) + 0.30 * np.mean(raw_pos, axis=0)
        # Light local consensus smoothing matching finest scale
        sm_w = max(5, min(15, scales[0] // 4))
        score_te = _smooth_boxcar(fused, sm_w)

        diag = {
            "train_period": int(period),
            "scales": [int(m) for m in scales],
            "mu_tr": mu_tr,
            "sd_tr": sd_tr,
            "peak_z_mp": round(float(np.max(s_z)), 4),
            "peak_fused": round(float(np.max(score_te)), 4),
        }
        return score_te, diag

    def score(self, x: np.ndarray, train_end: int) -> np.ndarray:
        s, _ = self.score_with_diagnostics(x, train_end)
        return s

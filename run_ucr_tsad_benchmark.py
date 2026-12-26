"""Official 250-Dataset UCR / HexagonML Time-Series Anomaly Archive Benchmark Runner.

Evaluates 8 strictly unsupervised detectors across ALL 250 canonical official UCR datasets
(001..250, strictly calibrated on normal prefix x[:train_end], ZERO point-adjustment cheating):
  - BW-TSAD-PRISM (Full 5-scale Z-norm + Amplitude AB-Join MP + Bidirectional AR + Spectral Surprise)
  - MatrixProfile_SingleScale
  - Spectral_Residual
  - AR_Residual
  - Local_ZScore
  - IsolationForest_Window
  - Abl_NoMultiScale
  - Abl_NoABJoin

Persists exact per-dataset float32 test score arrays in results/scores/<ds_id>.npz for
zero-shared-code OP-16 replay, runs hostile zero-leakage controls, computes exact McNemar
binomial tests on Hit@1 and paired Wilcoxon tests on AUC-PR / VUS-PR, and writes
results/tsad_prism_summary.json and results/ucr_tsad_all_250.csv (2,000 rows).
"""
from __future__ import annotations

import csv
import gc
import json
import pathlib
import time
from typing import Dict, List

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, rankdata, wilcoxon

from tsad_baselines import (
    run_abl_no_abjoin,
    run_abl_no_multiscale,
    run_ar_residual,
    run_isolation_forest_window,
    run_local_zscore,
    run_matrix_profile_single,
    run_spectral_residual,
)
from tsad_metrics import evaluate_ucr_anomaly
from tsad_prism_engine import BWTSADPrism, TSADPrismConfig
from ucr_data import RESULTS_DIR, UCRMeta, load_manifest, load_ucr_blind

CKPT_DIR = RESULTS_DIR / "checkpoints"
SCORES_DIR = RESULTS_DIR / "scores"

MODELS = [
    "BW-TSAD-PRISM",
    "MatrixProfile_SingleScale",
    "Spectral_Residual",
    "AR_Residual",
    "Local_ZScore",
    "IsolationForest_Window",
    "Abl_NoMultiScale",
    "Abl_NoABJoin",
]


def _classify_domain(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("ecg", "sddb", "ltstd", "qtdb", "sel", "bidmc", "cimis", "taichidb", "twosv", "heartbeat", "apnea")):
        return "ECG / Cardiac"
    if any(k in low for k in ("gait", "walk", "tilt", "park", "foot", "accel", "gesture", "hand", "imu", "step", "epg")):
        return "Gait / Biomechanics"
    if any(k in low for k in ("respir", "resp", "abp", "bp", "eeg", "emg", "ppg", "spo2", "internalbleeding", "bleeding")):
        return "Biomedical / Physiology"
    if any(k in low for k in ("nasa", "mars", "space", "valve", "power", "motor", "current", "nyc", "taxi", "freezer", "temp", "weather", "mammal", "insect", "penguin", "weallwalk", "italian")):
        return "Industrial / Telemetry / Sensor"
    return "Industrial / Telemetry / Sensor"


def _mcnemar_exact(h_prism: np.ndarray, h_base: np.ndarray) -> Dict[str, object]:
    b = int(np.sum((h_prism == 1) & (h_base == 0)))
    c = int(np.sum((h_prism == 0) & (h_base == 1)))
    p = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue) if (b + c) > 0 else 1.0
    return {"prism_only_hits": b, "base_only_hits": c, "both_hit": int(np.sum((h_prism == 1) & (h_base == 1))), "mcnemar_p": p}


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) < 1:
        return 1.0
    try:
        return float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def _run_one(meta: UCRMeta) -> Dict[str, object]:
    ckpt = CKPT_DIR / f"{meta.ds_id}.json"
    npz_path = SCORES_DIR / f"{meta.ds_id}.npz"
    if ckpt.exists() and npz_path.exists():
        return json.loads(ckpt.read_text(encoding="utf-8"))

    t_all = time.perf_counter()
    x, train_end = load_ucr_blind(meta)
    scores: Dict[str, np.ndarray] = {}
    metrics: Dict[str, Dict[str, float]] = {}
    timings: Dict[str, float] = {}

    # 1. BW-TSAD-PRISM (Full)
    t0 = time.perf_counter()
    s_prism, diag = BWTSADPrism(TSADPrismConfig()).score_with_diagnostics(x, train_end)
    timings["BW-TSAD-PRISM"] = round(time.perf_counter() - t0, 4)
    scores["BW-TSAD-PRISM"] = s_prism

    # 2..8 Baselines and Ablations (strictly blind to meta.anom_start/anom_end!)
    runners = [
        ("MatrixProfile_SingleScale", run_matrix_profile_single),
        ("Spectral_Residual", run_spectral_residual),
        ("AR_Residual", run_ar_residual),
        ("Local_ZScore", run_local_zscore),
        ("IsolationForest_Window", run_isolation_forest_window),
        ("Abl_NoMultiScale", run_abl_no_multiscale),
        ("Abl_NoABJoin", run_abl_no_abjoin),
    ]
    for mname, fn in runners:
        t0 = time.perf_counter()
        scores[mname] = fn(x, train_end)
        timings[mname] = round(time.perf_counter() - t0, 4)

    # Evaluate using float32-cast scores so saved NPZ replays to EXACT 0.00e+00 parity!
    npz_payload: Dict[str, np.ndarray] = {}
    for mname in MODELS:
        sc32 = np.ascontiguousarray(
            np.nan_to_num(scores[mname], nan=-1e6, posinf=1e6, neginf=-1e6), dtype=np.float32
        )
        npz_payload[f"score_{mname}"] = sc32
        metrics[mname] = evaluate_ucr_anomaly(
            sc32.astype(np.float64), train_end, meta.anom_start, meta.anom_end
        )

    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **npz_payload)

    rec = {
        "ds_id": meta.ds_id,
        "name": meta.name,
        "filename": meta.filename,
        "domain": _classify_domain(meta.name),
        "n_total": meta.n_total,
        "train_end": meta.train_end,
        "test_len": int(meta.n_total - meta.train_end),
        "anom_start": meta.anom_start,
        "anom_end": meta.anom_end,
        "anom_len": int(meta.anom_end - meta.anom_start + 1),
        "sha256": meta.sha256,
        "metrics": metrics,
        "timings_sec": timings,
        "total_sec": round(time.perf_counter() - t_all, 3),
        "prism_diagnostics": diag,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _run_op16_controls(metas: List[UCRMeta]) -> Dict[str, object]:
    ckpt = CKPT_DIR / "op16_controls.json"
    if ckpt.exists():
        return json.loads(ckpt.read_text(encoding="utf-8"))

    # 1. Hostile label & test-tail corruption invariance across 10 diverse datasets
    sample_idx = [0, 24, 49, 74, 99, 124, 149, 174, 199, 249]
    corrupt_res = {}
    max_drift = 0.0
    for idx in sample_idx:
        meta = metas[idx]
        x, train_end = load_ucr_blind(meta)
        s1, d1 = BWTSADPrism().score_with_diagnostics(x, train_end)

        # Corrupt the final 25% of test with +999999.0; verify train calibration (mu_tr, sd_tr,
        # train_period, scales) AND scores on the untouched first 50% of test stay bit-identical!
        x_cor = x.copy()
        te_len = len(x) - train_end
        cor_start = train_end + int(0.75 * te_len)
        x_cor[cor_start:] += 999999.0
        s2, d2 = BWTSADPrism().score_with_diagnostics(x_cor, train_end)

        safe_end = int(0.45 * te_len)
        drift_mu = abs(d1["mu_tr"] - d2["mu_tr"])
        drift_sd = abs(d1["sd_tr"] - d2["sd_tr"])
        drift_period = abs(d1["train_period"] - d2["train_period"])
        drift_scales = 0.0 if d1["scales"] == d2["scales"] else 1.0
        drift_prefix = float(np.max(np.abs(s1[:safe_end] - s2[:safe_end]))) if safe_end > 0 else 0.0
        dm = max(drift_mu, drift_sd, drift_period, drift_scales, drift_prefix)
        max_drift = max(max_drift, dm)
        corrupt_res[meta.ds_id] = {
            "name": meta.name,
            "drift_train_cal": max(drift_mu, drift_sd, drift_period, drift_scales),
            "drift_untouched_test_prefix": drift_prefix,
            "max_drift": dm,
            "pass": bool(dm == 0.0),
        }

    # 2. Pure white-noise null control (5 seeds, n=6000, train_end=2000, fake interval [4000, 4100])
    null_aps = []
    null_hits = []
    for seed in range(5):
        rng = np.random.default_rng(7000 + seed)
        x_null = rng.standard_normal(6000)
        sc = BWTSADPrism().score(x_null, 2000)
        ev = evaluate_ucr_anomaly(sc, 2000, 4000, 4100)
        null_aps.append(ev["auc_pr"])
        null_hits.append(ev["hit1_ucr"])

    out = {
        "hostile_corruption_invariance": {
            "datasets_tested": len(sample_idx),
            "max_global_drift": max_drift,
            "all_pass": all(v["pass"] for v in corrupt_res.values()),
            "per_dataset": corrupt_res,
        },
        "white_noise_null_5seed": {
            "mean_auc_pr": round(float(np.mean(null_aps)), 5),
            "hit1_count": int(sum(null_hits)),
            "n_seeds": 5,
            "pass": bool(float(np.mean(null_aps)) <= 0.15),
        },
    }
    ckpt.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    metas = load_manifest()
    assert len(metas) == 250, f"Expected 250 UCR datasets, found {len(metas)}"

    records: List[Dict[str, object]] = []
    running_hits = {m: 0 for m in MODELS}
    print("=== OFFICIAL 250-DATASET UCR ANOMALY ARCHIVE BENCHMARK (8 ARMS, ZERO POINT-ADJUSTMENT) ===", flush=True)
    for i, meta in enumerate(metas, 1):
        rec = _run_one(meta)
        records.append(rec)
        for m in MODELS:
            running_hits[m] += int(rec["metrics"][m]["hit1_ucr"])
        if i % 25 == 0 or i == 1 or i == 250:
            p_hit = running_hits["BW-TSAD-PRISM"]
            mp_hit = running_hits["MatrixProfile_SingleScale"]
            ar_hit = running_hits["AR_Residual"]
            sr_hit = running_hits["Spectral_Residual"]
            ab_ms = running_hits["Abl_NoMultiScale"]
            ab_ab = running_hits["Abl_NoABJoin"]
            print(
                f"[{i:3d}/250] {meta.ds_id}_{meta.name[:22]:22s} | "
                f"Hit@1 cum: PRISM={p_hit:3d}/{i} ({100*p_hit/i:5.1f}%) | "
                f"MP1={mp_hit:3d} ({100*mp_hit/i:5.1f}%) | AR={ar_hit:3d} | SR={sr_hit:3d} | "
                f"NoMS={ab_ms:3d} | NoAB={ab_ab:3d} | dt={rec['total_sec']:.2f}s",
                flush=True,
            )
        if i % 25 == 0:
            gc.collect()

    print("\n=== OP-16 ZERO-LEAKAGE CONTROLS ===", flush=True)
    op16 = _run_op16_controls(metas)
    print(
        f"Hostile Corruption max_drift={op16['hostile_corruption_invariance']['max_global_drift']:.2e} "
        f"(all_pass={op16['hostile_corruption_invariance']['all_pass']}) | "
        f"White-Noise Null mean_AUC_PR={op16['white_noise_null_5seed']['mean_auc_pr']:.4f}",
        flush=True,
    )

    # Aggregate statistics across all 250 datasets
    n_ds = len(records)
    n_m = len(MODELS)
    hit1_mat = np.zeros((n_ds, n_m), dtype=np.float64)
    hit1_strict_mat = np.zeros((n_ds, n_m), dtype=np.float64)
    hit3_mat = np.zeros((n_ds, n_m), dtype=np.float64)
    ap_mat = np.zeros((n_ds, n_m), dtype=np.float64)
    vus_mat = np.zeros((n_ds, n_m), dtype=np.float64)
    ranks_vus = np.zeros((n_ds, n_m), dtype=np.float64)

    for i, r in enumerate(records):
        for j, m in enumerate(MODELS):
            mm = r["metrics"][m]
            hit1_mat[i, j] = mm["hit1_ucr"]
            hit1_strict_mat[i, j] = mm["hit1_strict"]
            hit3_mat[i, j] = mm["hit3_ucr"]
            ap_mat[i, j] = mm["auc_pr"]
            vus_mat[i, j] = mm["vus_pr"]
        ranks_vus[i] = rankdata(-vus_mat[i], method="average")

    fr_stat, fr_p = friedmanchisquare(*[vus_mat[:, j] for j in range(n_m)])

    model_summary: Dict[str, Dict[str, object]] = {}
    for j, m in enumerate(MODELS):
        entry: Dict[str, object] = {
            "hit1_ucr_count": int(np.sum(hit1_mat[:, j])),
            "hit1_ucr_pct": round(float(np.mean(hit1_mat[:, j]) * 100.0), 4),
            "hit1_strict_count": int(np.sum(hit1_strict_mat[:, j])),
            "hit1_strict_pct": round(float(np.mean(hit1_strict_mat[:, j]) * 100.0), 4),
            "hit3_ucr_count": int(np.sum(hit3_mat[:, j])),
            "hit3_ucr_pct": round(float(np.mean(hit3_mat[:, j]) * 100.0), 4),
            "mean_auc_pr": round(float(np.mean(ap_mat[:, j])), 6),
            "median_auc_pr": round(float(np.median(ap_mat[:, j])), 6),
            "mean_vus_pr": round(float(np.mean(vus_mat[:, j])), 6),
            "median_vus_pr": round(float(np.median(vus_mat[:, j])), 6),
            "friedman_avg_rank_vus": round(float(np.mean(ranks_vus[:, j])), 4),
            "mean_runtime_sec": round(float(np.mean([r["timings_sec"][m] for r in records])), 4),
        }
        if j > 0:
            mc = _mcnemar_exact(hit1_mat[:, 0], hit1_mat[:, j])
            entry["prism_vs_model"] = {
                **mc,
                "delta_hit1_pp": round(float((np.mean(hit1_mat[:, 0]) - np.mean(hit1_mat[:, j])) * 100.0), 4),
                "delta_hit3_pp": round(float((np.mean(hit3_mat[:, 0]) - np.mean(hit3_mat[:, j])) * 100.0), 4),
                "delta_auc_pr": round(float(np.mean(ap_mat[:, 0] - ap_mat[:, j])), 6),
                "delta_vus_pr": round(float(np.mean(vus_mat[:, 0] - vus_mat[:, j])), 6),
                "wilcoxon_p_auc_pr": _safe_wilcoxon(ap_mat[:, 0], ap_mat[:, j]),
                "wilcoxon_p_vus_pr": _safe_wilcoxon(vus_mat[:, 0], vus_mat[:, j]),
            }
        model_summary[m] = entry

    # Domain-family breakdown
    domains = sorted(set(r["domain"] for r in records))
    domain_summary: Dict[str, Dict[str, object]] = {}
    for dom in domains:
        idxs = [i for i, r in enumerate(records) if r["domain"] == dom]
        domain_summary[dom] = {
            "n_datasets": len(idxs),
            "hit1_pct": {
                m: round(float(np.mean(hit1_mat[idxs, j]) * 100.0), 2) for j, m in enumerate(MODELS)
            },
            "mean_vus_pr": {
                m: round(float(np.mean(vus_mat[idxs, j])), 4) for j, m in enumerate(MODELS)
            },
        }

    total_pts = sum(int(r["n_total"]) for r in records)
    total_te_pts = sum(int(r["test_len"]) for r in records)

    summary = {
        "benchmark": "Official 250-Dataset UCR / HexagonML Time-Series Anomaly Archive (Wu & Keogh, IEEE TKDE 2021)",
        "n_datasets": n_ds,
        "total_points": total_pts,
        "total_test_points": total_te_pts,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "models": MODELS,
        "friedman_omnibus_vus_pr": {
            "chi2": round(float(fr_stat), 4),
            "p_value": float(fr_p),
        },
        "model_summary": model_summary,
        "domain_summary": domain_summary,
        "op16_controls": op16,
        "per_dataset": {r["ds_id"]: r for r in records},
    }
    (RESULTS_DIR / "tsad_prism_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export 2,000-row CSV (250 datasets x 8 models)
    csv_path = RESULTS_DIR / "ucr_tsad_all_250.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ds_id", "name", "domain", "n_total", "train_end", "anom_start", "anom_end", "model", "hit1_ucr", "hit1_strict", "hit3_ucr", "auc_pr", "vus_pr", "pred_peak_abs", "runtime_sec"])
        for r in records:
            for m in MODELS:
                mm = r["metrics"][m]
                w.writerow([
                    r["ds_id"], r["name"], r["domain"], r["n_total"], r["train_end"],
                    r["anom_start"], r["anom_end"], m,
                    int(mm["hit1_ucr"]), int(mm["hit1_strict"]), int(mm["hit3_ucr"]),
                    f"{mm['auc_pr']:.6f}", f"{mm['vus_pr']:.6f}", int(mm["pred_peak_abs"]),
                    f"{r['timings_sec'][m]:.4f}",
                ])

    print("\n=== FINAL 250-DATASET UCR ANOMALY ARCHIVE SUMMARY ===", flush=True)
    for m in MODELS:
        s = model_summary[m]
        extra = ""
        if "prism_vs_model" in s:
            pm = s["prism_vs_model"]
            extra = f" | McNemar +{pm['prism_only_hits']}/-{pm['base_only_hits']} p={pm['mcnemar_p']:.2e} | VUS p={pm['wilcoxon_p_vus_pr']:.2e}"
        print(
            f"  {m:26s}: Hit@1={s['hit1_ucr_count']:3d}/250 ({s['hit1_ucr_pct']:5.2f}%) | "
            f"Strict={s['hit1_strict_pct']:5.2f}% | Hit@3={s['hit3_ucr_pct']:5.2f}% | "
            f"AUC-PR={s['mean_auc_pr']:.4f} | VUS-PR={s['mean_vus_pr']:.4f} | Rank={s['friedman_avg_rank_vus']:.2f}{extra}",
            flush=True,
        )


if __name__ == "__main__":
    main()

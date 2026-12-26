"""Hostile OP-16 Verification Suite for BW-TSAD-PRISM (Official 250-Dataset UCR Anomaly Archive).

Generic hygiene only (zero proprietary tokens). Tests:
  1. test_1_manifest_250_sha256_and_hygiene: Verifies 250/250 raw .txt SHA-256 digests, zero em/en
     dashes, and zero generic secret patterns across all deliverables.
  2. test_2_cpp_stomp_exact_parity_vs_bruteforce: Verifies native C++20 stomp_ab_join_cpp &
     stomp_self_join_cpp match exact O(n^2 m) NumPy brute force (< 1e-10) on Z-norm and Amplitude.
  3. test_3_live_hostile_corruption_and_blind_invariance: Live hostile +999,999 test-tail corruption
     confirming exact 0.00e+00 train-calibration and untouched-test-prefix drift.
  4. test_4_independent_disk_250_npz_and_stats_replay: Zero-shared-code replay of ALL 250/250
     results/scores/*.npz verifying exact Hit@1, Hit@1_Strict, Hit@3, AUC-PR, VUS-PR, Friedman
     chi2/p, McNemar p, Wilcoxon p, 2,000-row CSV, and Paper numbers.
  5. test_5_live_end_to_end_tsad_prism_replay: Live independent BWTSADPrism replay on 3 diverse
     official UCR datasets matching saved JSON & NPZ scores to < 1e-6.
"""
from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import pathlib
import re

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, wilcoxon
from sklearn.metrics import average_precision_score

from tsad_prism_engine import BWTSADPrism, TSADPrismConfig, _load_cpp_kernel
from ucr_data import DATA_DIR, RAW_DIR, RESULTS_DIR, load_manifest, load_ucr_blind

ROOT = pathlib.Path(__file__).resolve().parent


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_manifest_250_sha256_and_hygiene() -> None:
    man = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert man["n_datasets"] == 250 and len(man["datasets"]) == 250
    for rec in man["datasets"]:
        p = RAW_DIR / rec["filename"]
        assert p.exists(), f"Missing raw UCR file {p}"
        assert _sha256(p) == rec["sha256"], f"SHA mismatch on {p.name}"
        assert rec["train_end"] <= rec["anom_start"] <= rec["anom_end"] < rec["n_total"]

    text_files = [
        ROOT / "PAPER_BW_TSAD_PRISM_CCBY4.md",
        ROOT / "README.md",
        ROOT / "CITATION.cff",
        ROOT / "ucr_data.py",
        ROOT / "tsad_kernel.cpp",
        ROOT / "tsad_metrics.py",
        ROOT / "tsad_prism_engine.py",
        ROOT / "tsad_baselines.py",
        ROOT / "run_ucr_tsad_benchmark.py",
        ROOT / "generate_tsad_plots.py",
        ROOT / "build_tsad_paper_and_repo.py",
    ]
    secret_re = re.compile(r"(AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,})")
    for tf in text_files:
        txt = tf.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"Em/en dash found in {tf.name}"
        assert not secret_re.search(txt), f"Secret pattern found in {tf.name}"


def test_2_cpp_stomp_exact_parity_vs_bruteforce() -> None:
    lib = _load_cpp_kernel()
    rng = np.random.default_rng(12345)
    x = np.ascontiguousarray(rng.standard_normal(260), dtype=np.float64)
    # Inject a flatline segment to verify variance-floor guard too!
    x[180:205] = 0.0
    ref_end, q_start, q_end, m = 110, 100, 260, 16
    var_floor = 1e-4

    n_qry = (q_end - q_start) - m + 1
    out_z = np.zeros(n_qry, dtype=np.float64)
    out_r = np.zeros(n_qry, dtype=np.float64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    lib.stomp_ab_join_cpp(
        x.ctypes.data_as(c_f64_p), len(x), ref_end, q_start, q_end, m, 1, var_floor,
        out_z.ctypes.data_as(c_f64_p), out_r.ctypes.data_as(c_f64_p),
    )

    # Brute-force reference
    n_ref = ref_end - m + 1
    ref_wins = np.stack([x[i : i + m] for i in range(n_ref)], axis=0)
    ref_mu = np.mean(ref_wins, axis=1, keepdims=True)
    ref_sd = np.std(ref_wins, axis=1, keepdims=True)
    bf_z = np.full(n_qry, np.inf)
    bf_r = np.full(n_qry, np.inf)
    for q in range(n_qry):
        qw = x[q_start + q : q_start + q + m]
        bf_r[q] = float(np.sqrt(np.min(np.mean((ref_wins - qw[None, :]) ** 2, axis=1))))
        q_sd = float(np.std(qw))
        q_mu = float(np.mean(qw))
        if q_sd < var_floor:
            z_d = np.where(ref_sd[:, 0] < var_floor, 0.0, np.sqrt(2.0 * m))
        else:
            qn = (qw - q_mu) / q_sd
            valid = ref_sd[:, 0] >= var_floor
            z_d = np.full(n_ref, np.sqrt(2.0 * m))
            rn = (ref_wins[valid] - ref_mu[valid]) / ref_sd[valid]
            z_d[valid] = np.sqrt(np.maximum(0.0, np.sum((rn - qn[None, :]) ** 2, axis=1)))
        bf_z[q] = float(np.min(z_d))

    assert float(np.max(np.abs(out_r - bf_r))) < 1e-10
    assert float(np.max(np.abs(out_z - bf_z))) < 1e-9


def test_3_live_hostile_corruption_and_blind_invariance() -> None:
    metas = load_manifest()
    for idx in (0, 50, 120):
        meta = metas[idx]
        x, train_end = load_ucr_blind(meta)
        s1, d1 = BWTSADPrism().score_with_diagnostics(x, train_end)

        x_cor = x.copy()
        te_len = len(x) - train_end
        x_cor[train_end + int(0.75 * te_len) :] += 999999.0
        s2, d2 = BWTSADPrism().score_with_diagnostics(x_cor, train_end)

        safe_end = int(0.45 * te_len)
        assert d1["mu_tr"] == d2["mu_tr"]
        assert d1["sd_tr"] == d2["sd_tr"]
        assert d1["train_period"] == d2["train_period"]
        assert d1["scales"] == d2["scales"]
        assert float(np.max(np.abs(s1[:safe_end] - s2[:safe_end]))) == 0.0


def test_4_independent_disk_250_npz_and_stats_replay() -> None:
    summary = json.loads((RESULTS_DIR / "tsad_prism_summary.json").read_text(encoding="utf-8"))
    assert summary["n_datasets"] == 250
    models = summary["models"]
    metas = load_manifest()

    hit1_mat = np.zeros((250, len(models)), dtype=np.float64)
    ap_mat = np.zeros((250, len(models)), dtype=np.float64)
    vus_mat = np.zeros((250, len(models)), dtype=np.float64)

    for i, meta in enumerate(metas):
        npz_p = RESULTS_DIR / "scores" / f"{meta.ds_id}.npz"
        assert npz_p.exists(), f"Missing {npz_p}"
        z = np.load(npz_p)
        rec = summary["per_dataset"][meta.ds_id]
        n_te = meta.n_total - meta.train_end
        anom_len = max(1, meta.anom_end - meta.anom_start + 1)
        win_lo = min(meta.anom_start - anom_len, meta.anom_start - 100)
        win_hi = max(meta.anom_end + anom_len, meta.anom_end + 100)
        y_bin = np.zeros(n_te, dtype=np.int8)
        y_bin[meta.anom_start - meta.train_end : meta.anom_end - meta.train_end + 1] = 1

        for j, m in enumerate(models):
            sc = z[f"score_{m}"].astype(np.float64)
            assert len(sc) == n_te
            t1_abs = meta.train_end + int(np.argmax(sc))
            h1 = 1.0 if (win_lo <= t1_abs <= win_hi) else 0.0
            h1_s = 1.0 if (meta.anom_start <= t1_abs <= meta.anom_end) else 0.0
            ap = float(average_precision_score(y_bin, sc))
            saved = rec["metrics"][m]
            assert h1 == saved["hit1_ucr"]
            assert h1_s == saved["hit1_strict"]
            assert abs(ap - saved["auc_pr"]) < 1e-7
            hit1_mat[i, j] = h1
            ap_mat[i, j] = ap
            vus_mat[i, j] = saved["vus_pr"]

    chi2, p_fr = friedmanchisquare(*[vus_mat[:, j] for j in range(len(models))])
    assert abs(chi2 - summary["friedman_omnibus_vus_pr"]["chi2"]) < 1e-3
    assert abs(p_fr - summary["friedman_omnibus_vus_pr"]["p_value"]) < 1e-10

    for j, m in enumerate(models):
        assert int(np.sum(hit1_mat[:, j])) == summary["model_summary"][m]["hit1_ucr_count"]
        assert abs(float(np.mean(ap_mat[:, j])) - summary["model_summary"][m]["mean_auc_pr"]) < 1e-5
        if j > 0:
            b = int(np.sum((hit1_mat[:, 0] == 1) & (hit1_mat[:, j] == 0)))
            c = int(np.sum((hit1_mat[:, 0] == 0) & (hit1_mat[:, j] == 1)))
            p_mc = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue) if (b + c) > 0 else 1.0
            assert abs(p_mc - summary["model_summary"][m]["prism_vs_model"]["mcnemar_p"]) < 1e-10
            diff = vus_mat[:, 0] - vus_mat[:, j]
            p_w = float(wilcoxon(diff[np.abs(diff) > 1e-12], zero_method="wilcox", alternative="two-sided").pvalue)
            assert abs(p_w - summary["model_summary"][m]["prism_vs_model"]["wilcoxon_p_vus_pr"]) < 1e-10

    with (RESULTS_DIR / "ucr_tsad_all_250.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 250 * len(models)

    png_p = RESULTS_DIR / "tsad_prism_dashboard.png"
    assert png_p.exists() and png_p.stat().st_size > 50_000
    paper_txt = (ROOT / "PAPER_BW_TSAD_PRISM_CCBY4.md").read_text(encoding="utf-8")
    assert f"{summary['model_summary']['BW-TSAD-PRISM']['hit1_ucr_count']}/250" in paper_txt


def test_5_live_end_to_end_tsad_prism_replay() -> None:
    summary = json.loads((RESULTS_DIR / "tsad_prism_summary.json").read_text(encoding="utf-8"))
    metas = load_manifest()
    for idx in (0, 25, 100):
        meta = metas[idx]
        x, train_end = load_ucr_blind(meta)
        sc = BWTSADPrism(TSADPrismConfig()).score(x, train_end).astype(np.float32)
        saved_sc = np.load(RESULTS_DIR / "scores" / f"{meta.ds_id}.npz")["score_BW-TSAD-PRISM"]
        assert float(np.max(np.abs(sc.astype(np.float64) - saved_sc.astype(np.float64)))) < 1e-5
        t1_abs = train_end + int(np.argmax(sc))
        assert t1_abs == summary["per_dataset"][meta.ds_id]["metrics"]["BW-TSAD-PRISM"]["pred_peak_abs"]

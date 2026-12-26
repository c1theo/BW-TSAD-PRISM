// Clean-Room Native C++20/OpenMP Matrix Profile & Anomaly Discord Kernel for BW-TSAD-PRISM.
// Build: g++ -O3 -march=native -fopenmp -shared -std=c++20 -Wall -Wextra -Werror tsad_kernel.cpp -o tsad_kernel.dll
//
// Implements exact cache-friendly diagonal STOMP for:
//   1. AB-Join (every query subsequence in x[q_start .. q_end] vs reference dictionary x[r_start .. r_end])
//      producing BOTH exact Z-normalized Euclidean distance (with variance-floor flatline guard)
//      AND exact amplitude-preserving (non-Z-normalized) Euclidean distance in ONE fused pass!
//   2. Self-Join (with exclusion zone |j - i| < excl) on train prefix for strictly train-only tail calibration
//      and on full series for the Abl_NoABJoin ablation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <omp.h>

extern "C" {

static inline void precompute_stats(
    const double* x,
    int32_t n,
    int32_t m,
    std::vector<double>& mu,
    std::vector<double>& sd,
    std::vector<double>& sum_sq
) {
    int32_t nw = n - m + 1;
    mu.resize(nw);
    sd.resize(nw);
    sum_sq.resize(nw);
    std::vector<double> c1(n + 1, 0.0);
    std::vector<double> c2(n + 1, 0.0);
    for (int32_t i = 0; i < n; ++i) {
        c1[i + 1] = c1[i] + x[i];
        c2[i + 1] = c2[i] + x[i] * x[i];
    }
    const double inv_m = 1.0 / static_cast<double>(m);
    for (int32_t i = 0; i < nw; ++i) {
        double s1 = c1[i + m] - c1[i];
        double s2 = c2[i + m] - c2[i];
        double mean = s1 * inv_m;
        double var = s2 * inv_m - mean * mean;
        mu[i] = mean;
        sd[i] = (var > 1e-12) ? std::sqrt(var) : 0.0;
        sum_sq[i] = s2;
    }
}

// Exact fused Z-norm + Raw-Amplitude AB-Join via diagonal STOMP.
// Reference subsequences: indices i in [0, n_ref_w) with step ref_stride (exact ref_stride=1 for normal lengths).
// Query subsequences: indices j in [q_offset, q_offset + n_qry_w) inside full array x[0..n_total-1].
// Writes:
//   out_zdist[0..n_qry_w-1]: min Z-normalized distance sqrt(max(0, 2m(1 - corr))) with variance-floor guard.
//   out_rdist[0..n_qry_w-1]: min amplitude-preserving distance sqrt(max(0, ||q - r||^2 / m)).
void stomp_ab_join_cpp(
    const double* x,
    int32_t n_total,
    int32_t ref_end,      // exclusive end of reference prefix in x (i.e. train_end)
    int32_t q_start,      // inclusive start of query region in x
    int32_t q_end,        // exclusive end of query region in x
    int32_t m,
    int32_t ref_stride,
    double var_floor,
    double* out_zdist,
    double* out_rdist
) {
    if (m < 4 || ref_end < m || q_end - q_start < m) return;
    const int32_t n_ref_w = ref_end - m + 1;
    const int32_t n_qry_w = (q_end - q_start) - m + 1;
    if (n_ref_w <= 0 || n_qry_w <= 0) return;
    if (ref_stride < 1) ref_stride = 1;

    std::vector<double> mu, sd, ssq;
    precompute_stats(x, n_total, m, mu, sd, ssq);

    const double dm = static_cast<double>(m);
    const double inv_m = 1.0 / dm;
    const double inf_val = std::numeric_limits<double>::infinity();

    // Initialize outputs
    for (int32_t q = 0; q < n_qry_w; ++q) {
        out_zdist[q] = inf_val;
        out_rdist[q] = inf_val;
    }

    // Diagonal parameterization: d = (q_start + q) - r
    // Range of d: r in [0, n_ref_w - 1], q in [0, n_qry_w - 1]
    // So d in [q_start - (n_ref_w - 1), q_start + (n_qry_w - 1)]
    const int32_t d_min = q_start - (n_ref_w - 1);
    const int32_t d_max = q_start + (n_qry_w - 1);
    const int32_t n_diags = d_max - d_min + 1;

    // Collect diagonals aligned with ref_stride (when ref_stride == 1, ALL diagonals!)
    // Along diagonal d, (r, q) advances by +1 simultaneously; to stride r by ref_stride while
    // keeping O(1) dot-product recurrence, we stride the diagonal index d by ref_stride!
    // Every query q still gets checked against every ref_stride-th reference index!
    std::vector<int32_t> diag_list;
    diag_list.reserve((n_diags + ref_stride - 1) / ref_stride);
    for (int32_t d = d_min; d <= d_max; d += ref_stride) {
        diag_list.push_back(d);
    }
    const int32_t n_dl = static_cast<int32_t>(diag_list.size());

    #pragma omp parallel
    {
        std::vector<double> loc_z(n_qry_w, inf_val);
        std::vector<double> loc_r(n_qry_w, inf_val);

        #pragma omp for schedule(dynamic, 32)
        for (int32_t di = 0; di < n_dl; ++di) {
            const int32_t d = diag_list[di];
            // Valid r: 0 <= r < n_ref_w and 0 <= (r + d - q_start) < n_qry_w
            const int32_t r0 = std::max<int32_t>(0, q_start - d);
            const int32_t r1 = std::min<int32_t>(n_ref_w, q_start + n_qry_w - d);
            if (r0 >= r1) continue;

            int32_t r = r0;
            int32_t q_abs = r + d;
            double qt = 0.0;
            for (int32_t k = 0; k < m; ++k) {
                qt += x[r + k] * x[q_abs + k];
            }

            for (; r < r1; ++r, ++q_abs) {
                const int32_t q = q_abs - q_start;
                // Raw amplitude-preserving squared distance per sample
                double r2 = (ssq[r] + ssq[q_abs] - 2.0 * qt) * inv_m;
                if (r2 < 0.0) r2 = 0.0;
                if (r2 < loc_r[q]) loc_r[q] = r2;

                // Z-normalized squared distance with variance-floor flatline guard
                const double s_r = sd[r];
                const double s_q = sd[q_abs];
                double z2;
                if (s_q < var_floor && s_r < var_floor) {
                    z2 = 0.0;
                } else if (s_q < var_floor || s_r < var_floor) {
                    z2 = 2.0 * dm;
                } else {
                    double corr = (qt - dm * mu[r] * mu[q_abs]) / (dm * s_r * s_q);
                    if (corr > 1.0) corr = 1.0;
                    if (corr < -1.0) corr = -1.0;
                    z2 = 2.0 * dm * (1.0 - corr);
                }
                if (z2 < loc_z[q]) loc_z[q] = z2;

                if (r + 1 < r1) {
                    qt += x[r + m] * x[q_abs + m] - x[r] * x[q_abs];
                }
            }
        }

        #pragma omp critical
        {
            for (int32_t q = 0; q < n_qry_w; ++q) {
                if (loc_z[q] < out_zdist[q]) out_zdist[q] = loc_z[q];
                if (loc_r[q] < out_rdist[q]) out_rdist[q] = loc_r[q];
            }
        }
    }

    for (int32_t q = 0; q < n_qry_w; ++q) {
        out_zdist[q] = std::isfinite(out_zdist[q]) ? std::sqrt(std::max(0.0, out_zdist[q])) : 0.0;
        out_rdist[q] = std::isfinite(out_rdist[q]) ? std::sqrt(std::max(0.0, out_rdist[q])) : 0.0;
    }
}

// Exact fused Z-norm + Raw-Amplitude Self-Join on x[0..n-1] with exclusion zone |j - i| < excl.
void stomp_self_join_cpp(
    const double* x,
    int32_t n,
    int32_t m,
    int32_t excl,
    int32_t stride,
    double var_floor,
    double* out_zdist,
    double* out_rdist
) {
    if (m < 4 || n < m + excl + 1) return;
    const int32_t nw = n - m + 1;
    if (stride < 1) stride = 1;
    if (excl < 1) excl = 1;

    std::vector<double> mu, sd, ssq;
    precompute_stats(x, n, m, mu, sd, ssq);

    const double dm = static_cast<double>(m);
    const double inv_m = 1.0 / dm;
    const double inf_val = std::numeric_limits<double>::infinity();

    for (int32_t i = 0; i < nw; ++i) {
        out_zdist[i] = inf_val;
        out_rdist[i] = inf_val;
    }

    std::vector<int32_t> lags;
    for (int32_t k = excl; k < nw; k += stride) {
        lags.push_back(k);
    }
    const int32_t n_lags = static_cast<int32_t>(lags.size());

    #pragma omp parallel
    {
        std::vector<double> loc_z(nw, inf_val);
        std::vector<double> loc_r(nw, inf_val);

        #pragma omp for schedule(dynamic, 32)
        for (int32_t li = 0; li < n_lags; ++li) {
            const int32_t k = lags[li];
            const int32_t lim = nw - k;
            double qt = 0.0;
            for (int32_t t = 0; t < m; ++t) {
                qt += x[t] * x[k + t];
            }
            for (int32_t i = 0; i < lim; ++i) {
                const int32_t j = i + k;
                double r2 = (ssq[i] + ssq[j] - 2.0 * qt) * inv_m;
                if (r2 < 0.0) r2 = 0.0;
                if (r2 < loc_r[i]) loc_r[i] = r2;
                if (r2 < loc_r[j]) loc_r[j] = r2;

                const double s_i = sd[i];
                const double s_j = sd[j];
                double z2;
                if (s_i < var_floor && s_j < var_floor) {
                    z2 = 0.0;
                } else if (s_i < var_floor || s_j < var_floor) {
                    z2 = 2.0 * dm;
                } else {
                    double corr = (qt - dm * mu[i] * mu[j]) / (dm * s_i * s_j);
                    if (corr > 1.0) corr = 1.0;
                    if (corr < -1.0) corr = -1.0;
                    z2 = 2.0 * dm * (1.0 - corr);
                }
                if (z2 < loc_z[i]) loc_z[i] = z2;
                if (z2 < loc_z[j]) loc_z[j] = z2;

                if (i + 1 < lim) {
                    qt += x[i + m] * x[j + m] - x[i] * x[j];
                }
            }
        }

        #pragma omp critical
        {
            for (int32_t i = 0; i < nw; ++i) {
                if (loc_z[i] < out_zdist[i]) out_zdist[i] = loc_z[i];
                if (loc_r[i] < out_rdist[i]) out_rdist[i] = loc_r[i];
            }
        }
    }

    for (int32_t i = 0; i < nw; ++i) {
        out_zdist[i] = std::isfinite(out_zdist[i]) ? std::sqrt(std::max(0.0, out_zdist[i])) : 0.0;
        out_rdist[i] = std::isfinite(out_rdist[i]) ? std::sqrt(std::max(0.0, out_rdist[i])) : 0.0;
    }
}

// Fused Single-Pass Strictly Causal Left-Join + Train-Prefix AB-Join STOMP:
// In ONE O(1)-per-step diagonal sweep, computes BOTH:
//   - Left-Causal Join (r in [0, j - excl]) -> out_z_lj, out_r_lj
//   - Train-Prefix AB-Join (r in [0, ref_end - m + 1)) -> out_z_ab, out_r_ab
// Cuts runtime nearly in HALF with exact zero-future-leakage causality!
void stomp_causal_hybrid_cpp(
    const double* x,
    int32_t n_total,
    int32_t ref_end,
    int32_t q_start,
    int32_t q_end,
    int32_t m,
    int32_t excl,
    int32_t stride,
    double var_floor,
    double* out_z_lj,
    double* out_r_lj,
    double* out_z_ab,
    double* out_r_ab
) {
    if (m < 4 || ref_end < m || q_end - q_start < m) return;
    const int32_t n_ref_w = ref_end - m + 1;
    const int32_t n_qry_w = (q_end - q_start) - m + 1;
    const int32_t nw_all = n_total - m + 1;
    if (n_ref_w <= 0 || n_qry_w <= 0) return;
    if (stride < 1) stride = 1;
    if (excl < 1) excl = 1;

    std::vector<double> mu, sd, ssq;
    precompute_stats(x, n_total, m, mu, sd, ssq);

    const double dm = static_cast<double>(m);
    const double inv_m = 1.0 / dm;
    const double inf_val = std::numeric_limits<double>::infinity();

    for (int32_t q = 0; q < n_qry_w; ++q) {
        out_z_lj[q] = inf_val;
        out_r_lj[q] = inf_val;
        out_z_ab[q] = inf_val;
        out_r_ab[q] = inf_val;
    }

    const int32_t k_max = (q_start + n_qry_w - 1);
    std::vector<int32_t> lags;
    for (int32_t k = excl; k <= k_max; k += stride) {
        lags.push_back(k);
    }
    const int32_t n_lags = static_cast<int32_t>(lags.size());

    #pragma omp parallel
    {
        std::vector<double> lz_lj(n_qry_w, inf_val), lr_lj(n_qry_w, inf_val);
        std::vector<double> lz_ab(n_qry_w, inf_val), lr_ab(n_qry_w, inf_val);

        #pragma omp for schedule(dynamic, 32)
        for (int32_t li = 0; li < n_lags; ++li) {
            const int32_t k = lags[li];
            const int32_t j0 = std::max<int32_t>(q_start, k);
            const int32_t j1 = std::min<int32_t>(q_start + n_qry_w, nw_all);
            if (j0 >= j1) continue;

            int32_t j = j0;
            int32_t r = j - k;
            double qt = 0.0;
            for (int32_t t = 0; t < m; ++t) {
                qt += x[r + t] * x[j + t];
            }
            for (; j < j1; ++j, ++r) {
                const int32_t q = j - q_start;
                double r2 = (ssq[r] + ssq[j] - 2.0 * qt) * inv_m;
                if (r2 < 0.0) r2 = 0.0;
                const double s_r = sd[r];
                const double s_j = sd[j];
                double z2;
                if (s_j < var_floor && s_r < var_floor) {
                    z2 = 0.0;
                } else if (s_j < var_floor || s_r < var_floor) {
                    z2 = 2.0 * dm;
                } else {
                    double corr = (qt - dm * mu[r] * mu[j]) / (dm * s_r * s_j);
                    if (corr > 1.0) corr = 1.0;
                    if (corr < -1.0) corr = -1.0;
                    z2 = 2.0 * dm * (1.0 - corr);
                }

                if (r2 < lr_lj[q]) lr_lj[q] = r2;
                if (z2 < lz_lj[q]) lz_lj[q] = z2;
                if (r < n_ref_w) {
                    if (r2 < lr_ab[q]) lr_ab[q] = r2;
                    if (z2 < lz_ab[q]) lz_ab[q] = z2;
                }

                if (j + 1 < j1) {
                    qt += x[r + m] * x[j + m] - x[r] * x[j];
                }
            }
        }

        #pragma omp critical
        {
            for (int32_t q = 0; q < n_qry_w; ++q) {
                if (lz_lj[q] < out_z_lj[q]) out_z_lj[q] = lz_lj[q];
                if (lr_lj[q] < out_r_lj[q]) out_r_lj[q] = lr_lj[q];
                if (lz_ab[q] < out_z_ab[q]) out_z_ab[q] = lz_ab[q];
                if (lr_ab[q] < out_r_ab[q]) out_r_ab[q] = lr_ab[q];
            }
        }
    }

    for (int32_t q = 0; q < n_qry_w; ++q) {
        out_z_lj[q] = std::isfinite(out_z_lj[q]) ? std::sqrt(std::max(0.0, out_z_lj[q])) : 0.0;
        out_r_lj[q] = std::isfinite(out_r_lj[q]) ? std::sqrt(std::max(0.0, out_r_lj[q])) : 0.0;
        out_z_ab[q] = std::isfinite(out_z_ab[q]) ? std::sqrt(std::max(0.0, out_z_ab[q])) : out_z_lj[q];
        out_r_ab[q] = std::isfinite(out_r_ab[q]) ? std::sqrt(std::max(0.0, out_r_ab[q])) : out_r_lj[q];
    }
}

}  // extern "C"

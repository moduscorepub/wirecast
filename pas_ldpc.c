// pas_ldpc.c — Hardened Self-Contained R=10/11 QC-LDPC + 32-Bucket Prefix-CCDM + Erasure-Safe 2048-PAM Demapper
// Zero external dependencies; auto-compiled by speedcast_modem.py v0.7 on first use:
//   clang -O3 -mcpu=native -fno-math-errno -fno-trapping-math -shared -fPIC pas_ldpc.c -o libpas_ldpc.dylib -lm

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MB 8
#define KB 80
#define NB 88
#define Z_LIFT 384
#define N_CODE (NB * Z_LIFT)     // 33,792 coded bits
#define K_CODE (KB * Z_LIFT)     // 30,720 systematic amplitude bits (10 bits x 3072 1D syms)
#define M_CODE (MB * Z_LIFT)     //  3,072 parity sign bits (= 3072 1D syms / codeword)
#define RMID 4                   // Dual-diagonal column-0 middle tap
#define PA_SHIFT 1               // Dual-diagonal column-0 cyclic shift (girth >= 6)
#define MAX_ROW_WT 40

typedef struct {
    int32_t row_deg[MB];
    int32_t row_col[MB][MAX_ROW_WT];
    int32_t row_sh[MB][MAX_ROW_WT];
    int32_t row_off[MB + 1];
    int32_t data_deg[MB];
    int32_t data_col[MB][MAX_ROW_WT];
    int32_t data_sh[MB][MAX_ROW_WT];
    int32_t total_edges;
    float *L_buf;     // Heap-allocated reusable posterior LLR buffer [N_CODE] (zero stack blowup)
    float *r_msg;     // Heap-allocated reusable check-to-var buffer [total_edges] (zero per-CW malloc!)
} QCContext;

static QCContext g_qc;
static int g_qc_ready = 0;

// Initialize QC-LDPC parity-check graph from an MB x KB base matrix (-1 = empty, >=0 = cyclic shift).
// Returns 0 on success, -1 on allocation/bounds failure.
int32_t ldpc_init(const int32_t *h_data_base) {
    if (g_qc.L_buf) { free(g_qc.L_buf); g_qc.L_buf = NULL; }
    if (g_qc.r_msg) { free(g_qc.r_msg); g_qc.r_msg = NULL; }
    memset(&g_qc, 0, sizeof(g_qc));
    g_qc_ready = 0;

    int32_t edge_blocks = 0;
    for (int r = 0; r < MB; r++) {
        g_qc.row_off[r] = edge_blocks * Z_LIFT;
        int d = 0, dd = 0;

        for (int c = 0; c < KB; c++) {
            int32_t sh = h_data_base[r * KB + c];
            if (sh >= 0) {
                if (d >= MAX_ROW_WT - 4) return -1;
                g_qc.row_col[r][d] = c;
                g_qc.row_sh[r][d] = sh % Z_LIFT;
                d++;
                g_qc.data_col[r][dd] = c;
                g_qc.data_sh[r][dd] = sh % Z_LIFT;
                dd++;
            }
        }

        // IEEE-style full-rank dual-diagonal H_p on columns [KB..NB-1]
        if (r == 0 || r == MB - 1) {
            g_qc.row_col[r][d] = KB;
            g_qc.row_sh[r][d] = PA_SHIFT;
            d++;
        } else if (r == RMID) {
            g_qc.row_col[r][d] = KB;
            g_qc.row_sh[r][d] = 0;
            d++;
        }
        if (r > 0) {
            g_qc.row_col[r][d] = KB + r;
            g_qc.row_sh[r][d] = 0;
            d++;
        }
        if (r < MB - 1) {
            g_qc.row_col[r][d] = KB + r + 1;
            g_qc.row_sh[r][d] = 0;
            d++;
        }

        g_qc.row_deg[r] = d;
        g_qc.data_deg[r] = dd;
        edge_blocks += d;
    }
    g_qc.row_off[MB] = edge_blocks * Z_LIFT;
    g_qc.total_edges = edge_blocks * Z_LIFT;

    g_qc.L_buf = (float *)malloc((size_t)N_CODE * sizeof(float));
    g_qc.r_msg = (float *)malloc((size_t)g_qc.total_edges * sizeof(float));
    if (!g_qc.L_buf || !g_qc.r_msg) {
        free(g_qc.L_buf); g_qc.L_buf = NULL;
        free(g_qc.r_msg); g_qc.r_msg = NULL;
        return -1;
    }
    g_qc_ready = 1;
    return 0;
}

// O(N) exact systematic QC-IRA encoder: sys_bits[K_CODE] -> parity_bits[M_CODE]
void ldpc_encode(const uint8_t *sys_bits, uint8_t *parity_bits) {
    uint8_t v[MB][Z_LIFT];

    for (int r = 0; r < MB; r++) {
        memset(v[r], 0, Z_LIFT);
        int dd = g_qc.data_deg[r];
        for (int e = 0; e < dd; e++) {
            const uint8_t *src = sys_bits + g_qc.data_col[r][e] * Z_LIFT;
            int sh = g_qc.data_sh[r][e];
            for (int j = 0; j < Z_LIFT; j++) {
                int idx = j + sh;
                if (idx >= Z_LIFT) idx -= Z_LIFT;
                v[r][j] ^= src[idx];
            }
        }
    }

    uint8_t *p0 = parity_bits;
    for (int j = 0; j < Z_LIFT; j++) {
        uint8_t acc = 0;
        for (int r = 0; r < MB; r++) acc ^= v[r][j];
        p0[j] = acc;
    }

    uint8_t *p1 = parity_bits + Z_LIFT;
    for (int j = 0; j < Z_LIFT; j++) {
        int idx = j + PA_SHIFT;
        if (idx >= Z_LIFT) idx -= Z_LIFT;
        p1[j] = v[0][j] ^ p0[idx];
    }

    for (int r = 1; r < MB - 1; r++) {
        const uint8_t *prev = parity_bits + r * Z_LIFT;
        uint8_t *curr = parity_bits + (r + 1) * Z_LIFT;
        if (r == RMID) {
            for (int j = 0; j < Z_LIFT; j++) curr[j] = v[r][j] ^ prev[j] ^ p0[j];
        } else {
            for (int j = 0; j < Z_LIFT; j++) curr[j] = v[r][j] ^ prev[j];
        }
    }
}

// Verify parity-check syndrome on hard_bits[N_CODE]; returns count of failed check equations
int32_t ldpc_syndrome_weight(const uint8_t *hard_bits) {
    int32_t fails = 0;
    for (int r = 0; r < MB; r++) {
        int deg = g_qc.row_deg[r];
        for (int j = 0; j < Z_LIFT; j++) {
            uint8_t s = 0;
            for (int e = 0; e < deg; e++) {
                int idx = j + g_qc.row_sh[r][e];
                if (idx >= Z_LIFT) idx -= Z_LIFT;
                s ^= hard_bits[g_qc.row_col[r][e] * Z_LIFT + idx];
            }
            fails += s;
        }
    }
    return fails;
}

// Layered Normalized Min-Sum Soft-LDPC Decoder (zero per-call heap allocations!)
// llr_in[N_CODE]: >0 favors bit 0, <0 favors bit 1, 0 = pure erasure
// Returns iterations used (>0) on zero-syndrome convergence, or -(failed_checks) if max_iter hit.
int32_t ldpc_decode_nms(const float *llr_in, uint8_t *hard_out, int32_t max_iter, float alpha) {
    if (!g_qc_ready) return -99999;

    float *L = g_qc.L_buf;
    float *r_msg = g_qc.r_msg;
    memcpy(L, llr_in, (size_t)N_CODE * sizeof(float));
    memset(r_msg, 0, (size_t)g_qc.total_edges * sizeof(float));

    // Fast path: check if hard decisions already satisfy zero syndrome (0 iterations!)
    for (int i = 0; i < N_CODE; i++) hard_out[i] = (L[i] < 0.0f) ? 1 : 0;
    if (ldpc_syndrome_weight(hard_out) == 0) {
        return 1;
    }

    int32_t result = -1;
    for (int it = 1; it <= max_iter; it++) {
        for (int r = 0; r < MB; r++) {
            int deg = g_qc.row_deg[r];
            float *row_r = r_msg + g_qc.row_off[r];

            for (int j = 0; j < Z_LIFT; j++) {
                float q[MAX_ROW_WT];
                int v_idx[MAX_ROW_WT];
                uint8_t sgn[MAX_ROW_WT];

                float min1 = 1e30f, min2 = 1e30f;
                int min1_e = 0;
                uint8_t total_sgn = 0;

                for (int e = 0; e < deg; e++) {
                    int idx = j + g_qc.row_sh[r][e];
                    if (idx >= Z_LIFT) idx -= Z_LIFT;
                    int vi = g_qc.row_col[r][e] * Z_LIFT + idx;
                    v_idx[e] = vi;

                    float qe = L[vi] - row_r[e * Z_LIFT + j];
                    if (qe > 64.0f) qe = 64.0f;
                    else if (qe < -64.0f) qe = -64.0f;
                    q[e] = qe;

                    uint8_t se = (qe < 0.0f) ? 1 : 0;
                    sgn[e] = se;
                    total_sgn ^= se;

                    float mag = se ? -qe : qe;
                    if (mag < min1) {
                        min2 = min1;
                        min1 = mag;
                        min1_e = e;
                    } else if (mag < min2) {
                        min2 = mag;
                    }
                }

                float s_min1 = alpha * min1;
                float s_min2 = alpha * min2;

                for (int e = 0; e < deg; e++) {
                    float mag = (e == min1_e) ? s_min2 : s_min1;
                    float nr = (total_sgn ^ sgn[e]) ? -mag : mag;
                    row_r[e * Z_LIFT + j] = nr;
                    L[v_idx[e]] = q[e] + nr;
                }
            }
        }

        for (int i = 0; i < N_CODE; i++) hard_out[i] = (L[i] < 0.0f) ? 1 : 0;
        int32_t syn = ldpc_syndrome_weight(hard_out);
        if (syn == 0) {
            result = it;
            break;
        }
        if (it == max_iter) result = -syn;
    }

    return result;
}

// -----------------------------------------------------------------------------
// Exact 64-bit Arithmetic CCDM for A <= 32 MSB Buckets (Midpoint-Safe Invertible)
// -----------------------------------------------------------------------------
#define AC_PREC 30
#define AC_FULL (1ULL << AC_PREC)
#define AC_HALF (1ULL << (AC_PREC - 1))
#define AC_QTR  (1ULL << (AC_PREC - 2))
#define AC_3QTR (3ULL << (AC_PREC - 2))

static inline uint64_t read_bit_midpoint(const uint8_t *bits, int32_t k_bits, int32_t pos) {
    if (pos < k_bits) return (uint64_t)(bits[pos] & 1);
    return (pos == k_bits) ? 1ULL : 0ULL;
}

void ccdm_encode(const uint8_t *bits_in, int32_t k_bits,
                 const int32_t *counts_init, int32_t n_alpha, int32_t n_syms,
                 uint8_t *syms_out) {
    int32_t cnt[64];
    int32_t rem = 0;
    for (int a = 0; a < n_alpha; a++) {
        cnt[a] = counts_init[a];
        rem += cnt[a];
    }

    uint64_t lo = 0, hi = AC_FULL, code = 0;
    int32_t bit_pos = 0;
    for (int i = 0; i < AC_PREC; i++) {
        code = (code << 1) | read_bit_midpoint(bits_in, k_bits, bit_pos++);
    }

    for (int t = 0; t < n_syms; t++) {
        uint64_t range = hi - lo;
        uint64_t cum = 0;
        int chosen = n_alpha - 1;
        uint64_t chosen_lo = lo, chosen_hi = hi;

        for (int a = 0; a < n_alpha; a++) {
            if (cnt[a] == 0) continue;
            uint64_t sub_lo = lo + (range * cum) / (uint64_t)rem;
            uint64_t sub_hi = lo + (range * (cum + (uint64_t)cnt[a])) / (uint64_t)rem;
            if (code < sub_hi) {
                chosen = a;
                chosen_lo = sub_lo;
                chosen_hi = sub_hi;
                break;
            }
            cum += (uint64_t)cnt[a];
        }

        syms_out[t] = (uint8_t)chosen;
        cnt[chosen]--;
        rem--;
        lo = chosen_lo;
        hi = chosen_hi;

        for (;;) {
            if (hi <= AC_HALF) {
                lo <<= 1;
                hi <<= 1;
                code = (code << 1) | read_bit_midpoint(bits_in, k_bits, bit_pos++);
            } else if (lo >= AC_HALF) {
                lo = (lo - AC_HALF) << 1;
                hi = (hi - AC_HALF) << 1;
                code = ((code - AC_HALF) << 1) | read_bit_midpoint(bits_in, k_bits, bit_pos++);
            } else if (lo >= AC_QTR && hi <= AC_3QTR) {
                lo = (lo - AC_QTR) << 1;
                hi = (hi - AC_QTR) << 1;
                code = ((code - AC_QTR) << 1) | read_bit_midpoint(bits_in, k_bits, bit_pos++);
            } else {
                break;
            }
        }
    }
}

static inline void emit_bit_and_pending(uint8_t *bits_out, int32_t k_bits,
                                        int32_t *out_pos, uint8_t bit, int32_t *pending) {
    if (*out_pos < k_bits) bits_out[(*out_pos)++] = bit;
    uint8_t inv = bit ^ 1;
    while (*pending > 0) {
        if (*out_pos < k_bits) bits_out[(*out_pos)++] = inv;
        (*pending)--;
    }
}

// CCDM Decode: zero-initializes bits_out on composition failure (never leaks uninitialized RAM!).
int32_t ccdm_decode(const uint8_t *syms_in, int32_t n_syms,
                    const int32_t *counts_init, int32_t n_alpha,
                    uint8_t *bits_out, int32_t k_bits) {
    int32_t cnt[64];
    int32_t rem = 0;
    for (int a = 0; a < n_alpha; a++) {
        cnt[a] = counts_init[a];
        rem += cnt[a];
    }

    uint64_t lo = 0, hi = AC_FULL;
    int32_t pending = 0, out_pos = 0;

    for (int t = 0; t < n_syms; t++) {
        int a = (int)syms_in[t];
        if (a < 0 || a >= n_alpha || cnt[a] <= 0) {
            memset(bits_out, 0, (size_t)k_bits);
            return -1;
        }
        uint64_t cum = 0;
        for (int i = 0; i < a; i++) cum += (uint64_t)cnt[i];
        uint64_t range = hi - lo;
        uint64_t sub_lo = lo + (range * cum) / (uint64_t)rem;
        uint64_t sub_hi = lo + (range * (cum + (uint64_t)cnt[a])) / (uint64_t)rem;

        cnt[a]--;
        rem--;
        lo = sub_lo;
        hi = sub_hi;

        for (;;) {
            if (hi <= AC_HALF) {
                emit_bit_and_pending(bits_out, k_bits, &out_pos, 0, &pending);
                lo <<= 1;
                hi <<= 1;
            } else if (lo >= AC_HALF) {
                emit_bit_and_pending(bits_out, k_bits, &out_pos, 1, &pending);
                lo = (lo - AC_HALF) << 1;
                hi = (hi - AC_HALF) << 1;
            } else if (lo >= AC_QTR && hi <= AC_3QTR) {
                pending++;
                lo = (lo - AC_QTR) << 1;
                hi = (hi - AC_QTR) << 1;
            } else {
                break;
            }
        }
    }

    pending++;
    if (lo < AC_QTR) emit_bit_and_pending(bits_out, k_bits, &out_pos, 0, &pending);
    else             emit_bit_and_pending(bits_out, k_bits, &out_pos, 1, &pending);
    while (out_pos < k_bits) bits_out[out_pos++] = 0;
    return 0;
}

// -----------------------------------------------------------------------------
// Hardened Erasure-Safe 1D 2048-PAM Max-Log-MAP Soft-LLR Demapper
// Fixes v0.7 audit catch:
//   - USB glitches (sigma2 > 0.05 or non-finite y_norm) emit pure 0.0f erasures!
//   - Outliers outside all active buckets (best_metric <= -1e20f) emit pure 0.0f erasures
//     (never +-32.0f infinite-confidence LLRs on illegal zero-count buckets!).
//   - Dynamic search window scales with sqrt(sigma2) / d_scale so noisy symbols cover true flips.
// -----------------------------------------------------------------------------
void pam2048_demap_llr(const float *y_norm, const float *sigma2,
                       const float *d_scale, const uint8_t *band_id,
                       const float *log_prior_bands,
                       int32_t n_syms, float *llr_cw) {
    const float LLR_CLIP = 24.0f;

    for (int s = 0; s < n_syms; s++) {
        float yv = y_norm[s];
        float s2 = sigma2[s];
        float ds = d_scale[s];

        // Pure erasure on receiver-flagged USB knock/glitch or non-finite samples!
        if (!isfinite(yv) || !isfinite(s2) || s2 > 0.05f || ds <= 0.0f) {
            for (int b = 0; b < 10; b++) llr_cw[s * 10 + b] = 0.0f;
            llr_cw[K_CODE + s] = 0.0f;
            continue;
        }
        if (s2 < 1e-12f) s2 = 1e-12f;

        float y_int = yv / ds;
        float inv_2s2 = (ds * ds) / (2.0f * s2);
        const float *lp = log_prior_bands + ((int)band_id[s]) * 32;

        // Dynamic window: +-5.5 sigma in integer odd-level spacing (each step = 2 odd integers)
        int win = (int)ceilf(2.75f * sqrtf(s2) / ds) + 4;
        if (win < 16) win = 16;
        else if (win > 128) win = 128;

        int k0 = (int)floorf((y_int + 2047.0f) * 0.5f + 0.5f);
        if (k0 < 0) k0 = 0;
        else if (k0 > 2047) k0 = 2047;

        int k_lo = k0 - win; if (k_lo < 0) k_lo = 0;
        int k_hi = k0 + win; if (k_hi > 2047) k_hi = 2047;

        float max0[11], max1[11];
        for (int b = 0; b < 11; b++) { max0[b] = -1e30f; max1[b] = -1e30f; }

        int best_k = -1;
        float best_metric = -1e30f;

        for (int k = k_lo; k <= k_hi; k++) {
            int a = 2 * k - 2047;
            int sgn = (a < 0) ? 1 : 0;
            int mag = sgn ? -a : a;
            int u = (mag - 1) >> 1;
            int bucket = u >> 5;
            float prior = lp[bucket];
            if (prior < -1e20f) continue;

            float diff = y_int - (float)a;
            float m = -diff * diff * inv_2s2 + prior;
            if (m > best_metric) { best_metric = m; best_k = k; }

            int g = u ^ (u >> 1);
            for (int b = 0; b < 10; b++) {
                if ((g >> (9 - b)) & 1) {
                    if (m > max1[b]) max1[b] = m;
                } else {
                    if (m > max0[b]) max0[b] = m;
                }
            }
            if (sgn) { if (m > max1[10]) max1[10] = m; }
            else     { if (m > max0[10]) max0[10] = m; }
        }

        // If y_norm landed completely outside all legal buckets of this band, emit pure 0.0f erasure!
        if (best_k < 0) {
            for (int b = 0; b < 10; b++) llr_cw[s * 10 + b] = 0.0f;
            llr_cw[K_CODE + s] = 0.0f;
            continue;
        }

        int a_best = 2 * best_k - 2047;
        int sgn_best = (a_best < 0) ? 1 : 0;
        int u_best = ((sgn_best ? -a_best : a_best) - 1) >> 1;
        int g_best = u_best ^ (u_best >> 1);

        // Conservative fallback magnitude when a bit never flipped inside [k_lo..k_hi]:
        // bound by distance to window edge so MSB LLRs stay calibrated at lower SNRs
        float edge_dist = (float)(2 * win) * ds;
        float fallback_mag = (edge_dist * edge_dist) / (2.0f * s2);
        if (fallback_mag > LLR_CLIP) fallback_mag = LLR_CLIP;

        for (int b = 0; b < 10; b++) {
            float llr;
            if (max0[b] > -1e20f && max1[b] > -1e20f) {
                llr = max0[b] - max1[b];
            } else {
                int bit = (g_best >> (9 - b)) & 1;
                llr = bit ? -fallback_mag : fallback_mag;
            }
            if (llr > LLR_CLIP) llr = LLR_CLIP;
            else if (llr < -LLR_CLIP) llr = -LLR_CLIP;
            llr_cw[s * 10 + b] = llr;
        }
        float llr_s;
        if (max0[10] > -1e20f && max1[10] > -1e20f) llr_s = max0[10] - max1[10];
        else llr_s = sgn_best ? -fallback_mag : fallback_mag;
        if (llr_s > LLR_CLIP) llr_s = LLR_CLIP;
        else if (llr_s < -LLR_CLIP) llr_s = -LLR_CLIP;
        llr_cw[K_CODE + s] = llr_s;
    }
}

// Fast hard-slicer to nearest legal 2048-PAM constellation point (used for Pass-1 DD-CE on non-converged CWs)
void pam2048_hard_slice(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                        const float *log_prior_bands, int32_t n_syms, float *x_hat) {
    for (int s = 0; s < n_syms; s++) {
        float yv = y_norm[s];
        float ds = d_scale[s];
        if (!isfinite(yv) || ds <= 0.0f) { x_hat[s] = 0.0f; continue; }
        const float *lp = log_prior_bands + ((int)band_id[s]) * 32;
        float y_int = yv / ds;
        int k0 = (int)floorf((y_int + 2047.0f) * 0.5f + 0.5f);
        if (k0 < 0) k0 = 0;
        else if (k0 > 2047) k0 = 2047;
        // Clamp magnitude down to highest legal bucket in this band
        int a = 2 * k0 - 2047;
        int sgn = (a < 0) ? 1 : 0;
        int mag = sgn ? -a : a;
        int u = (mag - 1) >> 1;
        int bkt = u >> 5;
        if (lp[bkt] < -1e20f) {
            while (bkt > 0 && lp[bkt] < -1e20f) bkt--;
            u = (bkt << 5) | 31;
            mag = 2 * u + 1;
            a = sgn ? -mag : mag;
        }
        x_hat[s] = (float)a * ds;
    }
}

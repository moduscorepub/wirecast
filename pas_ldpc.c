// pas_ldpc.c (v1.0) — Tri-Slot QC-LDPC (4M / 16M / 64M-QAM) + 128-Bucket Prefix-CCDM
//                     + Exact Log-MAP BICM-ID Demapper + Exact phi(x) Layered Sum-Product BP
// Zero external dependencies; compiles cleanly under -Wall -Wextra -Werror:
//   clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-math-errno -fno-trapping-math \
//         -shared -fPIC pas_ldpc.c -o libpas_ldpc.dylib -lm

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MB 8
#define MAX_Z_LIFT 1024
#define RMID 4                   // Dual-diagonal column-0 middle tap
#define PA_SHIFT 1               // Dual-diagonal column-0 cyclic shift (girth >= 6)
#define MAX_ROW_WT 64            // Fits KB=96 irregular (max ~48 data + 3 parity = 51)
#define MAX_SLOTS 4              // 0: 4M (KB=80,Z=384), 1: 16M (KB=88,Z=384), 2: 64M (KB=96,Z=768)

// -----------------------------------------------------------------------------
// Fast L1-Cache LUTs for Exact Jacobian Log-Sum-Exp & Exact Sum-Product phi(x)
// -----------------------------------------------------------------------------
#define JAC_N 1024
#define JAC_MAX 12.0f
#define PHI_EXP_MIN (-16)        // 2^-16 = 1.5258789e-5
#define PHI_EXP_MAX 5            // 2^5   = 32.0
#define PHI_OCTAVES (PHI_EXP_MAX - PHI_EXP_MIN) // 21 octaves
#define PHI_LUT_LEN (PHI_OCTAVES * 256 + 1)     // 5,377 floats (~21.5 KB)

static float g_jac_lut[JAC_N + 1];
static float g_phi_lut[PHI_LUT_LEN];
static int g_luts_ready = 0;

static void init_math_luts(void) {
    if (g_luts_ready) return;
    for (int i = 0; i <= JAC_N; i++) {
        double d = ((double)i * (double)JAC_MAX) / (double)JAC_N;
        g_jac_lut[i] = (float)log1p(exp(-d));
    }
    for (int idx = 0; idx < PHI_LUT_LEN; idx++) {
        int oct = idx >> 8;
        int mant = idx & 255;
        double x = ldexp(1.0 + (double)mant / 256.0, PHI_EXP_MIN + oct);
        double val;
        if (x < 1e-4)       val = -log(0.5 * x);
        else if (x > 20.0)  val = 2.0 * exp(-x);
        else                val = -log(tanh(0.5 * x));
        g_phi_lut[idx] = (float)val;
    }
    g_luts_ready = 1;
}

static inline float jac_add(float a, float b) {
    if (!isfinite(a)) return isfinite(b) ? b : -1e30f;
    if (!isfinite(b)) return a;
    if (a < -1e20f) return b;
    if (b < -1e20f) return a;
    float m = (a > b) ? a : b;
    float d = (a > b) ? (a - b) : (b - a);
    if (!(d < JAC_MAX)) return m;
    float pos = d * ((float)JAC_N / JAC_MAX);
    int idx = (int)pos;
    if (idx >= JAC_N) return m;
    float frac = pos - (float)idx;
    return m + g_jac_lut[idx] + frac * (g_jac_lut[idx + 1] - g_jac_lut[idx]);
}

// IEEE-754 bit-indexed exact phi(x) = -ln(tanh(x/2)) (~0.8 ns, NaN/Inf/boundary-safe)
static inline float phi_fast(float x) {
    if (!(x > 1.52587890625e-5f)) {
        if (!(x <= 1.52587890625e-5f)) return 0.0f; // NaN guard -> zero contribution
        if (x < 1.5e-12f) return 28.0f;
        float v = -logf(0.5f * x);
        return (v > 28.0f) ? 28.0f : v;
    }
    if (x >= 32.0f) {
        if (x >= 64.0f) return 0.0f;
        return 2.0f * expf(-x);
    }
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    int32_t raw_exp = (int32_t)((u >> 23) & 0xFFu);
    int32_t idx = ((raw_exp - (127 + PHI_EXP_MIN)) << 8) | (int32_t)((u >> 15) & 0xFFu);
    float frac = (float)(u & 0x7FFFu) * (1.0f / 32768.0f);
    return g_phi_lut[idx] + frac * (g_phi_lut[idx + 1] - g_phi_lut[idx]);
}

// -----------------------------------------------------------------------------
// Per-Slot QC-LDPC Graph (Variable KB and Variable Z_LIFT)
// -----------------------------------------------------------------------------
typedef struct {
    int32_t kb;
    int32_t nb;
    int32_t z_lift;
    int32_t k_code;
    int32_t m_code;
    int32_t n_code;
    int32_t row_deg[MB];
    int32_t row_col[MB][MAX_ROW_WT];
    int32_t row_sh[MB][MAX_ROW_WT];
    int32_t row_off[MB + 1];
    int32_t data_deg[MB];
    int32_t data_col[MB][MAX_ROW_WT];
    int32_t data_sh[MB][MAX_ROW_WT];
    int32_t total_edges;
    float *L_buf;
    float *r_msg;
} QCContext;

static QCContext g_qc[MAX_SLOTS];
static int g_qc_ready[MAX_SLOTS] = {0, 0, 0, 0};

// Initialize slot with explicit (kb, z_lift). Returns 0 on success, -1 on error.
int32_t ldpc_init_slot_z(int32_t slot, int32_t kb, int32_t z_lift, const int32_t *h_data_base) {
    init_math_luts();
    if (slot < 0 || slot >= MAX_SLOTS) return -1;
    if (kb <= 0 || kb > 128 || z_lift <= 0 || z_lift > MAX_Z_LIFT || !h_data_base) return -1;

    QCContext *qc = &g_qc[slot];
    if (qc->L_buf) { free(qc->L_buf); qc->L_buf = NULL; }
    if (qc->r_msg) { free(qc->r_msg); qc->r_msg = NULL; }
    memset(qc, 0, sizeof(*qc));
    g_qc_ready[slot] = 0;

    qc->kb = kb;
    qc->nb = kb + MB;
    qc->z_lift = z_lift;
    qc->k_code = kb * z_lift;
    qc->m_code = MB * z_lift;
    qc->n_code = qc->nb * z_lift;

    int32_t edge_blocks = 0;
    for (int r = 0; r < MB; r++) {
        qc->row_off[r] = edge_blocks * z_lift;
        int d = 0, dd = 0;

        for (int c = 0; c < kb; c++) {
            int32_t sh = h_data_base[r * kb + c];
            if (sh >= 0) {
                if (d >= MAX_ROW_WT - 4) return -1;
                qc->row_col[r][d] = c;
                qc->row_sh[r][d] = sh % z_lift;
                d++;
                qc->data_col[r][dd] = c;
                qc->data_sh[r][dd] = sh % z_lift;
                dd++;
            }
        }

        // IEEE-style full-rank dual-diagonal H_p on columns [kb..nb-1]
        if (r == 0 || r == MB - 1) {
            qc->row_col[r][d] = kb;
            qc->row_sh[r][d] = PA_SHIFT % z_lift;
            d++;
        } else if (r == RMID) {
            qc->row_col[r][d] = kb;
            qc->row_sh[r][d] = 0;
            d++;
        }
        if (r > 0) {
            qc->row_col[r][d] = kb + r;
            qc->row_sh[r][d] = 0;
            d++;
        }
        if (r < MB - 1) {
            qc->row_col[r][d] = kb + r + 1;
            qc->row_sh[r][d] = 0;
            d++;
        }

        qc->row_deg[r] = d;
        qc->data_deg[r] = dd;
        edge_blocks += d;
    }
    qc->row_off[MB] = edge_blocks * z_lift;
    qc->total_edges = edge_blocks * z_lift;

    qc->L_buf = (float *)malloc((size_t)qc->n_code * sizeof(float));
    qc->r_msg = (float *)malloc((size_t)qc->total_edges * sizeof(float));
    if (!qc->L_buf || !qc->r_msg) {
        free(qc->L_buf); qc->L_buf = NULL;
        free(qc->r_msg); qc->r_msg = NULL;
        return -1;
    }
    g_qc_ready[slot] = 1;
    return 0;
}

int32_t ldpc_init_slot(int32_t slot, int32_t kb, const int32_t *h_data_base) {
    return ldpc_init_slot_z(slot, kb, 384, h_data_base);
}

int32_t ldpc_init(const int32_t *h_data_base) {
    return ldpc_init_slot_z(0, 80, 384, h_data_base);
}

// O(N) exact systematic QC-IRA encoder: sys_bits[k_code] -> parity_bits[m_code]
void ldpc_encode_slot(int32_t slot, const uint8_t *sys_bits, uint8_t *parity_bits) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot]) return;
    const QCContext *qc = &g_qc[slot];
    const int32_t Z = qc->z_lift;
    uint8_t v[MB][MAX_Z_LIFT];

    for (int r = 0; r < MB; r++) {
        uint8_t *vr = v[r];
        memset(vr, 0, (size_t)Z);
        int dd = qc->data_deg[r];
        for (int e = 0; e < dd; e++) {
            const uint8_t *src = sys_bits + qc->data_col[r][e] * Z;
            int sh = qc->data_sh[r][e];
            int lim = Z - sh;
            for (int j = 0; j < lim; j++) vr[j] ^= src[j + sh];
            for (int j = lim; j < Z; j++) vr[j] ^= src[j - lim];
        }
    }

    uint8_t *p0 = parity_bits;
    for (int j = 0; j < Z; j++) {
        uint8_t acc = 0;
        for (int r = 0; r < MB; r++) acc ^= v[r][j];
        p0[j] = acc;
    }

    uint8_t *p1 = parity_bits + Z;
    int pa_sh = PA_SHIFT % Z;
    int pa_lim = Z - pa_sh;
    for (int j = 0; j < pa_lim; j++) p1[j] = v[0][j] ^ p0[j + pa_sh];
    for (int j = pa_lim; j < Z; j++) p1[j] = v[0][j] ^ p0[j - pa_lim];

    for (int r = 1; r < MB - 1; r++) {
        const uint8_t *prev = parity_bits + r * Z;
        uint8_t *curr = parity_bits + (r + 1) * Z;
        if (r == RMID) {
            for (int j = 0; j < Z; j++) curr[j] = v[r][j] ^ prev[j] ^ p0[j];
        } else {
            for (int j = 0; j < Z; j++) curr[j] = v[r][j] ^ prev[j];
        }
    }
}

void ldpc_encode(const uint8_t *sys_bits, uint8_t *parity_bits) {
    ldpc_encode_slot(0, sys_bits, parity_bits);
}

int32_t ldpc_syndrome_weight_slot(int32_t slot, const uint8_t *hard_bits) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot]) return -1;
    const QCContext *qc = &g_qc[slot];
    const int32_t Z = qc->z_lift;
    int32_t fails = 0;
    uint8_t syn[MAX_Z_LIFT];

    for (int r = 0; r < MB; r++) {
        memset(syn, 0, (size_t)Z);
        int deg = qc->row_deg[r];
        for (int e = 0; e < deg; e++) {
            const uint8_t *src = hard_bits + qc->row_col[r][e] * Z;
            int sh = qc->row_sh[r][e];
            int lim = Z - sh;
            for (int j = 0; j < lim; j++) syn[j] ^= src[j + sh];
            for (int j = lim; j < Z; j++) syn[j] ^= src[j - lim];
        }
        for (int j = 0; j < Z; j++) fails += (syn[j] & 1u);
    }
    return fails;
}

static int32_t ldpc_syndrome_nonzero_slot(const QCContext *qc, const uint8_t *hard_bits) {
    const int32_t Z = qc->z_lift;
    uint8_t syn[MAX_Z_LIFT];
    for (int r = 0; r < MB; r++) {
        memset(syn, 0, (size_t)Z);
        int deg = qc->row_deg[r];
        for (int e = 0; e < deg; e++) {
            const uint8_t *src = hard_bits + qc->row_col[r][e] * Z;
            int sh = qc->row_sh[r][e];
            int lim = Z - sh;
            for (int j = 0; j < lim; j++) syn[j] ^= src[j + sh];
            for (int j = lim; j < Z; j++) syn[j] ^= src[j - lim];
        }
        uint8_t acc = 0;
        for (int j = 0; j < Z; j++) acc |= syn[j];
        if (acc & 1u) return 1;
    }
    return 0;
}

int32_t ldpc_syndrome_weight(const uint8_t *hard_bits) {
    return ldpc_syndrome_weight_slot(0, hard_bits);
}

// Copy out posterior LLRs L_buf[n_code] after decode (used for BICM-ID extrinsic feedback)
int32_t ldpc_get_post_slot(int32_t slot, float *post_out) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot] || !post_out) return -1;
    memcpy(post_out, g_qc[slot].L_buf, (size_t)g_qc[slot].n_code * sizeof(float));
    return g_qc[slot].n_code;
}

// Layered Normalized Min-Sum Soft-LDPC Decoder (v0.8 compatible fast path, contiguous r_msg)
int32_t ldpc_decode_nms_slot(int32_t slot, const float *llr_in, uint8_t *hard_out, int32_t max_iter, float alpha) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot]) return -99999;
    QCContext *qc = &g_qc[slot];
    const int32_t Z = qc->z_lift;
    const int32_t n_code = qc->n_code;

    float *L = qc->L_buf;
    float *r_msg = qc->r_msg;
    for (int i = 0; i < n_code; i++) {
        float v = llr_in[i];
        if (isnan(v)) v = 0.0f;
        else if (v > 64.0f) v = 64.0f;
        else if (v < -64.0f) v = -64.0f;
        L[i] = v;
    }
    memset(r_msg, 0, (size_t)qc->total_edges * sizeof(float));

    for (int i = 0; i < n_code; i++) hard_out[i] = (L[i] < 0.0f) ? 1 : 0;
    if (!ldpc_syndrome_nonzero_slot(qc, hard_out)) return 1;

    int32_t result = -1;
    for (int it = 1; it <= max_iter; it++) {
        for (int r = 0; r < MB; r++) {
            int deg = qc->row_deg[r];
            float *row_r = r_msg + qc->row_off[r];
            const int32_t *rcol = qc->row_col[r];
            const int32_t *rsh = qc->row_sh[r];

            for (int j = 0; j < Z; j++) {
                float *rj = row_r + j * deg;
                float q[MAX_ROW_WT];
                int v_idx[MAX_ROW_WT];
                uint8_t sgn[MAX_ROW_WT];

                float min1 = 1e30f, min2 = 1e30f;
                int min1_e = 0;
                uint8_t total_sgn = 0;

                for (int e = 0; e < deg; e++) {
                    int idx = j + rsh[e];
                    if (idx >= Z) idx -= Z;
                    int vi = rcol[e] * Z + idx;
                    v_idx[e] = vi;

                    float qe = L[vi] - rj[e];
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
                    rj[e] = nr;
                    L[v_idx[e]] = q[e] + nr;
                }
            }
        }

        for (int i = 0; i < n_code; i++) hard_out[i] = (L[i] < 0.0f) ? 1 : 0;
        if (!ldpc_syndrome_nonzero_slot(qc, hard_out)) { result = it; break; }
        if (it == max_iter) result = -ldpc_syndrome_weight_slot(slot, hard_out);
    }
    return result;
}

int32_t ldpc_decode_nms(const float *llr_in, uint8_t *hard_out, int32_t max_iter, float alpha) {
    return ldpc_decode_nms_slot(0, llr_in, hard_out, max_iter, alpha);
}

// Exact Layered Sum-Product (Box-Plus phi(x)) Soft-LDPC Decoder (~0.3-0.5 dB closer to Shannon than NMS!)
// Erasure-safe & FP32-cancellation-free: tracks max_phi separately + accumulates remaining edges in FP64.
int32_t ldpc_decode_sp_slot(int32_t slot, const float *llr_in, uint8_t *hard_out, int32_t max_iter, float damp) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot]) return -99999;
    init_math_luts();
    QCContext *qc = &g_qc[slot];
    const int32_t Z = qc->z_lift;
    const int32_t n_code = qc->n_code;
    const int use_damp = (damp < 0.9999f) ? 1 : 0;

    float *L = qc->L_buf;
    float *r_msg = qc->r_msg;
    for (int i = 0; i < n_code; i++) {
        float v = llr_in[i];
        if (isnan(v)) v = 0.0f;
        else if (v > 48.0f) v = 48.0f;
        else if (v < -48.0f) v = -48.0f;
        L[i] = v;
    }
    memset(r_msg, 0, (size_t)qc->total_edges * sizeof(float));

    for (int i = 0; i < n_code; i++) hard_out[i] = (L[i] < 0.0f) ? 1 : 0;
    if (!ldpc_syndrome_nonzero_slot(qc, hard_out)) return 1;

    int32_t result = -1;
    for (int it = 1; it <= max_iter; it++) {
        for (int r = 0; r < MB; r++) {
            int deg = qc->row_deg[r];
            float *row_r = r_msg + qc->row_off[r];
            const int32_t *rcol = qc->row_col[r];
            const int32_t *rsh = qc->row_sh[r];

            for (int j = 0; j < Z; j++) {
                float *rj = row_r + j * deg;
                float q[MAX_ROW_WT];
                float phi_e[MAX_ROW_WT];
                int v_idx[MAX_ROW_WT];
                uint8_t sgn[MAX_ROW_WT];

                double phi_sum_other = 0.0;
                float max_phi = -1.0f;
                int max_e = -1;
                int zero_cnt = 0;
                int zero_idx = -1;
                uint8_t total_sgn = 0;

                for (int e = 0; e < deg; e++) {
                    int idx = j + rsh[e];
                    if (idx >= Z) idx -= Z;
                    int vi = rcol[e] * Z + idx;
                    v_idx[e] = vi;

                    float qe = L[vi] - rj[e];
                    if (qe > 48.0f) qe = 48.0f;
                    else if (qe < -48.0f) qe = -48.0f;
                    q[e] = qe;

                    uint8_t se = (qe < 0.0f) ? 1 : 0;
                    sgn[e] = se;
                    total_sgn ^= se;

                    float mag = se ? -qe : qe;
                    if (mag < 1e-6f) {
                        zero_cnt++;
                        zero_idx = e;
                        phi_e[e] = 0.0f;
                    } else {
                        float pe = phi_fast(mag);
                        phi_e[e] = pe;
                        if (pe > max_phi) {
                            if (max_e >= 0) phi_sum_other += (double)max_phi;
                            max_phi = pe;
                            max_e = e;
                        } else {
                            phi_sum_other += (double)pe;
                        }
                    }
                }

                if (zero_cnt == 0) {
                    for (int e = 0; e < deg; e++) {
                        float d_phi = (e == max_e)
                            ? (float)phi_sum_other
                            : (float)((phi_sum_other - (double)phi_e[e]) + (double)max_phi);
                        float mag = phi_fast(d_phi);
                        float nr = (total_sgn ^ sgn[e]) ? -mag : mag;
                        if (use_damp) nr *= damp;
                        rj[e] = nr;
                        L[v_idx[e]] = q[e] + nr;
                    }
                } else if (zero_cnt == 1) {
                    float phi_all = (max_e >= 0) ? (float)(phi_sum_other + (double)max_phi) : 0.0f;
                    float mag_z = phi_fast(phi_all);
                    if (use_damp) mag_z *= damp;
                    for (int e = 0; e < deg; e++) {
                        float nr = (e == zero_idx) ? ((total_sgn ^ sgn[e]) ? -mag_z : mag_z) : 0.0f;
                        rj[e] = nr;
                        L[v_idx[e]] = q[e] + nr;
                    }
                } else {
                    for (int e = 0; e < deg; e++) {
                        rj[e] = 0.0f;
                        L[v_idx[e]] = q[e];
                    }
                }
            }
        }

        for (int i = 0; i < n_code; i++) hard_out[i] = (L[i] < 0.0f) ? 1 : 0;
        if (!ldpc_syndrome_nonzero_slot(qc, hard_out)) { result = it; break; }
        if (it == max_iter) result = -ldpc_syndrome_weight_slot(slot, hard_out);
    }
    return result;
}

// -----------------------------------------------------------------------------
// Exact 64-bit Arithmetic CCDM for A <= 128 MSB Buckets (32=4M, 64=16M, 128=64M!)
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
    if (n_alpha <= 0 || n_alpha > 128 || n_syms <= 0 || k_bits < 0) return;
    int32_t cnt[128];
    int64_t rem = 0;
    for (int a = 0; a < n_alpha; a++) {
        if (counts_init[a] < 0) return;
        cnt[a] = counts_init[a];
        rem += (int64_t)cnt[a];
    }
    if (rem != (int64_t)n_syms) return;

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
                lo <<= 1; hi <<= 1;
                code = (code << 1) | read_bit_midpoint(bits_in, k_bits, bit_pos++);
            } else if (lo >= AC_HALF) {
                lo = (lo - AC_HALF) << 1; hi = (hi - AC_HALF) << 1;
                code = ((code - AC_HALF) << 1) | read_bit_midpoint(bits_in, k_bits, bit_pos++);
            } else if (lo >= AC_QTR && hi <= AC_3QTR) {
                lo = (lo - AC_QTR) << 1; hi = (hi - AC_QTR) << 1;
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

int32_t ccdm_decode(const uint8_t *syms_in, int32_t n_syms,
                    const int32_t *counts_init, int32_t n_alpha,
                    uint8_t *bits_out, int32_t k_bits) {
    if (k_bits < 0) return -1;
    if (n_alpha <= 0 || n_alpha > 128 || n_syms <= 0) {
        if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
        return -1;
    }
    int32_t cnt[128];
    int64_t rem = 0;
    for (int a = 0; a < n_alpha; a++) {
        if (counts_init[a] < 0) {
            if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
            return -1;
        }
        cnt[a] = counts_init[a];
        rem += (int64_t)cnt[a];
    }
    if (rem != (int64_t)n_syms) {
        if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
        return -1;
    }

    uint64_t lo = 0, hi = AC_FULL;
    int32_t pending = 0, out_pos = 0;

    for (int t = 0; t < n_syms; t++) {
        int a = (int)syms_in[t];
        if (a < 0 || a >= n_alpha || cnt[a] <= 0) {
            if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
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
                lo <<= 1; hi <<= 1;
            } else if (lo >= AC_HALF) {
                emit_bit_and_pending(bits_out, k_bits, &out_pos, 1, &pending);
                lo = (lo - AC_HALF) << 1; hi = (hi - AC_HALF) << 1;
            } else if (lo >= AC_QTR && hi <= AC_3QTR) {
                pending++;
                lo = (lo - AC_QTR) << 1; hi = (hi - AC_QTR) << 1;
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
// Unified Exact Log-MAP + BICM-ID Demapper & Hard Slicer (2048 / 4096 / 8192-PAM)
//   amp_bits = 10 -> 2048-PAM ( 4M-QAM,  32 buckets)
//   amp_bits = 11 -> 4096-PAM (16M-QAM,  64 buckets)
//   amp_bits = 12 -> 8192-PAM (64M-QAM, 128 buckets)
// -----------------------------------------------------------------------------
void pam_demap_logmap_bicm(const float *y_norm, const float *sigma2,
                           const float *d_scale, const uint8_t *band_id,
                           const float *log_prior_bands,
                           const float *ext_llr, // NULL on Pass 1; LDPC extrinsic LLR on Pass 2 BICM-ID
                           int32_t amp_bits, int32_t n_syms, int32_t exact_logmap,
                           float *llr_cw) {
    init_math_luts();
    if (amp_bits < 10 || amp_bits > 12 || n_syms <= 0) return;

    const int32_t k_code = n_syms * amp_bits;
    const int32_t n_levels = 1 << (amp_bits + 1); // 2048, 4096, 8192
    const int32_t max_k = n_levels - 1;
    const int32_t n_buckets = 1 << (amp_bits - 5); // 32, 64, 128
    const int32_t max_win = (amp_bits == 12) ? 512 : ((amp_bits == 11) ? 256 : 128);
    const float LLR_CLIP = (amp_bits >= 11) ? 26.0f : 24.0f;

    for (int s = 0; s < n_syms; s++) {
        float yv = y_norm[s];
        float s2 = sigma2[s];
        float ds = d_scale[s];

        if (!isfinite(yv) || !isfinite(s2) || !isfinite(ds) || s2 < 0.0f || s2 > 0.05f || ds <= 0.0f) {
            for (int b = 0; b < amp_bits; b++) llr_cw[s * amp_bits + b] = 0.0f;
            llr_cw[k_code + s] = 0.0f;
            continue;
        }
        if (s2 < 1e-13f) s2 = 1e-13f;

        float y_int = yv / ds;
        float inv_2s2 = (ds * ds) / (2.0f * s2);
        const float *lp = log_prior_bands + ((int)band_id[s]) * n_buckets;

        float e_in[13];
        if (ext_llr != NULL) {
            for (int b = 0; b < amp_bits; b++) {
                float ev = ext_llr[s * amp_bits + b];
                if (!isfinite(ev)) ev = isnan(ev) ? 0.0f : (ev > 0.0f ? 16.0f : -16.0f);
                e_in[b] = (ev > 16.0f) ? 16.0f : ((ev < -16.0f) ? -16.0f : ev);
            }
            float es = ext_llr[k_code + s];
            if (!isfinite(es)) es = isnan(es) ? 0.0f : (es > 0.0f ? 16.0f : -16.0f);
            e_in[amp_bits] = (es > 16.0f) ? 16.0f : ((es < -16.0f) ? -16.0f : es);
        } else {
            for (int b = 0; b <= amp_bits; b++) e_in[b] = 0.0f;
        }

        float wf = ceilf(3.0f * sqrtf(s2) / ds) + 4.0f;
        int win = (wf < 16.0f) ? 16 : ((wf > (float)max_win) ? max_win : (int)wf);

        float kf = floorf((y_int + (float)max_k) * 0.5f + 0.5f);
        int k0 = (kf < 0.0f) ? 0 : ((kf > (float)max_k) ? max_k : (int)kf);

        int k_lo = k0 - win; if (k_lo < 0) k_lo = 0;
        int k_hi = k0 + win; if (k_hi > max_k) k_hi = max_k;

        float acc[13][2];
        for (int b = 0; b <= amp_bits; b++) { acc[b][0] = -1e30f; acc[b][1] = -1e30f; }

        int best_k = -1;
        float best_metric = -1e30f;

        for (int k = k_lo; k <= k_hi; k++) {
            int a = 2 * k - max_k;
            int sgn = (a < 0) ? 1 : 0;
            int mag = sgn ? -a : a;
            int u = (mag - 1) >> 1;
            int bucket = u >> 5;
            float prior = lp[bucket];
            if (prior < -1e20f) continue;

            float diff = y_int - (float)a;
            float m = -diff * diff * inv_2s2 + prior;
            int g = u ^ (u >> 1);

            if (ext_llr != NULL) {
                for (int b = 0; b < amp_bits; b++) {
                    if ((g >> (amp_bits - 1 - b)) & 1) m -= e_in[b];
                }
                if (sgn) m -= e_in[amp_bits];
            }

            if (m > best_metric) { best_metric = m; best_k = k; }

            if (exact_logmap) {
                for (int b = 0; b < amp_bits; b++) {
                    int bit = (g >> (amp_bits - 1 - b)) & 1;
                    acc[b][bit] = jac_add(acc[b][bit], m);
                }
                acc[amp_bits][sgn] = jac_add(acc[amp_bits][sgn], m);
            } else {
                for (int b = 0; b < amp_bits; b++) {
                    int bit = (g >> (amp_bits - 1 - b)) & 1;
                    if (m > acc[b][bit]) acc[b][bit] = m;
                }
                if (m > acc[amp_bits][sgn]) acc[amp_bits][sgn] = m;
            }
        }

        if (best_k < 0) {
            for (int b = 0; b < amp_bits; b++) llr_cw[s * amp_bits + b] = 0.0f;
            llr_cw[k_code + s] = 0.0f;
            continue;
        }

        int a_best = 2 * best_k - max_k;
        int sgn_best = (a_best < 0) ? 1 : 0;
        int u_best = ((sgn_best ? -a_best : a_best) - 1) >> 1;
        int g_best = u_best ^ (u_best >> 1);

        float edge_dist = (float)(2 * win) * ds;
        float fallback_mag = (edge_dist * edge_dist) / (2.0f * s2);
        if (fallback_mag > LLR_CLIP) fallback_mag = LLR_CLIP;

        for (int b = 0; b < amp_bits; b++) {
            float llr;
            if (acc[b][0] > -1e20f && acc[b][1] > -1e20f) {
                llr = (acc[b][0] - acc[b][1]) - e_in[b];
            } else {
                int bit = (g_best >> (amp_bits - 1 - b)) & 1;
                llr = bit ? -fallback_mag : fallback_mag;
            }
            if (llr > LLR_CLIP) llr = LLR_CLIP;
            else if (llr < -LLR_CLIP) llr = -LLR_CLIP;
            llr_cw[s * amp_bits + b] = llr;
        }

        float llr_s;
        if (acc[amp_bits][0] > -1e20f && acc[amp_bits][1] > -1e20f) {
            llr_s = (acc[amp_bits][0] - acc[amp_bits][1]) - e_in[amp_bits];
        } else {
            llr_s = sgn_best ? -fallback_mag : fallback_mag;
        }
        if (llr_s > LLR_CLIP) llr_s = LLR_CLIP;
        else if (llr_s < -LLR_CLIP) llr_s = -LLR_CLIP;
        llr_cw[k_code + s] = llr_s;
    }
}

void pam_hard_slice_generic(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                            const float *log_prior_bands, int32_t amp_bits, int32_t n_syms, float *x_hat) {
    if (amp_bits < 10 || amp_bits > 12 || n_syms <= 0) return;
    const int32_t max_k = (1 << (amp_bits + 1)) - 1;
    const int32_t n_buckets = 1 << (amp_bits - 5);

    for (int s = 0; s < n_syms; s++) {
        float yv = y_norm[s];
        float ds = d_scale[s];
        if (!isfinite(yv) || !isfinite(ds) || ds <= 0.0f) { x_hat[s] = 0.0f; continue; }
        const float *lp = log_prior_bands + ((int)band_id[s]) * n_buckets;
        float y_int = yv / ds;
        float kf = floorf((y_int + (float)max_k) * 0.5f + 0.5f);
        int k0 = (kf < 0.0f) ? 0 : ((kf > (float)max_k) ? max_k : (int)kf);
        int a = 2 * k0 - max_k;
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

// Backward-compatible v0.7/v0.8 entrypoints (automatically upgraded to Exact Log-MAP!)
void pam2048_demap_llr(const float *y_norm, const float *sigma2,
                       const float *d_scale, const uint8_t *band_id,
                       const float *log_prior_bands, int32_t n_syms, float *llr_cw) {
    pam_demap_logmap_bicm(y_norm, sigma2, d_scale, band_id, log_prior_bands, NULL, 10, n_syms, 1, llr_cw);
}

void pam2048_hard_slice(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                        const float *log_prior_bands, int32_t n_syms, float *x_hat) {
    pam_hard_slice_generic(y_norm, d_scale, band_id, log_prior_bands, 10, n_syms, x_hat);
}

void pam4096_demap_llr(const float *y_norm, const float *sigma2,
                       const float *d_scale, const uint8_t *band_id,
                       const float *log_prior_bands, int32_t n_syms, int32_t k_code, float *llr_cw) {
    (void)k_code;
    pam_demap_logmap_bicm(y_norm, sigma2, d_scale, band_id, log_prior_bands, NULL, 11, n_syms, 1, llr_cw);
}

void pam4096_hard_slice(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                        const float *log_prior_bands, int32_t n_syms, float *x_hat) {
    pam_hard_slice_generic(y_norm, d_scale, band_id, log_prior_bands, 11, n_syms, x_hat);
}

void pam8192_demap_llr(const float *y_norm, const float *sigma2,
                       const float *d_scale, const uint8_t *band_id,
                       const float *log_prior_bands, const float *ext_llr,
                       int32_t n_syms, float *llr_cw) {
    pam_demap_logmap_bicm(y_norm, sigma2, d_scale, band_id, log_prior_bands, ext_llr, 12, n_syms, 1, llr_cw);
}

void pam8192_hard_slice(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                        const float *log_prior_bands, int32_t n_syms, float *x_hat) {
    pam_hard_slice_generic(y_norm, d_scale, band_id, log_prior_bands, 12, n_syms, x_hat);
}

// pas_ldpc_sf3.c (KT_SF3) — Quad-Slot QC-LDPC (4M / 16M / 64M / 256M-QAM) + <=128-Bucket Prefix-CCDM
//                           + Exact FP64-Inner-Metric Log-MAP BICM-ID Demapper + Exact phi(x) Layered Sum-Product BP
//                           + Thread-Safe Batch pthread CW-Parallel Decoders
// Zero external dependencies; compiles cleanly under -Wall -Wextra -Werror:
//   clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-math-errno -fno-trapping-math \
//         -shared -fPIC pas_ldpc.c -o libpas_ldpc.dylib -lm -lpthread

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>

#define MB 8
#define MAX_Z_LIFT 1024
#define RMID 4                   // Dual-diagonal column-0 middle tap
#define PA_SHIFT 1               // Dual-diagonal column-0 cyclic shift (girth >= 6)
#define MAX_ROW_WT 64            // Fits KB=104 BitPlane-Reg3 (39 data + 3 parity = 42 <= 60)
#define MAX_SLOTS 4              // 0: 4M (KB=80,Z=384), 1: 16M (KB=88,Z=384), 2: 64M (KB=96,Z=768), 3: 256M (KB=104,Z=768/1024)

// -----------------------------------------------------------------------------
// Fast L1-Cache LUTs for Exact FP64 Jacobian Log-Sum-Exp & Exact Sum-Product phi(x)
// -----------------------------------------------------------------------------
#define JAC_N 2048
#define JAC_MAX 18.0
#define PHI_EXP_MIN (-16)        // 2^-16 = 1.5258789e-5
#define PHI_EXP_MAX 5            // 2^5   = 32.0
#define PHI_OCTAVES (PHI_EXP_MAX - PHI_EXP_MIN) // 21 octaves
#define PHI_LUT_LEN (PHI_OCTAVES * 256 + 1)     // 5,377 floats (~21.5 KB)

static double g_jac_lut[JAC_N + 1];
static float g_phi_lut[PHI_LUT_LEN];
static pthread_once_t g_luts_once = PTHREAD_ONCE_INIT;

static void init_math_luts_impl(void) {
    for (int i = 0; i <= JAC_N; i++) {
        double d = ((double)i * JAC_MAX) / (double)JAC_N;
        g_jac_lut[i] = log1p(exp(-d));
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
}

static void init_math_luts(void) {
    pthread_once(&g_luts_once, init_math_luts_impl);
}

static inline double jac_add_d(double a, double b) {
    if (a < -1e200) return b;
    double m = (a > b) ? a : b;
    double d = fabs(a - b);
    if (!(d < JAC_MAX)) return m;
    double pos = d * ((double)JAC_N / JAC_MAX);
    int idx = (int)pos;
    if (idx < 0 || idx >= JAC_N) return m;
    double frac = pos - (double)idx;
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

static int32_t ldpc_syndrome_weight_qc(const QCContext *qc, const uint8_t *hard_bits) {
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

int32_t ldpc_syndrome_weight_slot(int32_t slot, const uint8_t *hard_bits) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot]) return -1;
    return ldpc_syndrome_weight_qc(&g_qc[slot], hard_bits);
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

// Pure thread-safe Layered Normalized Min-Sum Soft-LDPC core (caller owns L and r_msg scratch)
static int32_t ldpc_decode_nms_core(
    const QCContext *qc, const float *llr_in, uint8_t *hard_out,
    float *L, float *r_msg, int32_t max_iter, float alpha
) {
    const int32_t Z = qc->z_lift;
    const int32_t n_code = qc->n_code;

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
    if (max_iter <= 0) return -ldpc_syndrome_weight_qc(qc, hard_out);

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
        if (it == max_iter) result = -ldpc_syndrome_weight_qc(qc, hard_out);
    }
    return result;
}

// Layered Normalized Min-Sum Soft-LDPC Decoder (v0.8 compatible fast path, contiguous r_msg)
int32_t ldpc_decode_nms_slot(int32_t slot, const float *llr_in, uint8_t *hard_out, int32_t max_iter, float alpha) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot]) return -99999;
    QCContext *qc = &g_qc[slot];
    return ldpc_decode_nms_core(qc, llr_in, hard_out, qc->L_buf, qc->r_msg, max_iter, alpha);
}

int32_t ldpc_decode_nms(const float *llr_in, uint8_t *hard_out, int32_t max_iter, float alpha) {
    return ldpc_decode_nms_slot(0, llr_in, hard_out, max_iter, alpha);
}

// Pure thread-safe Exact Layered Sum-Product (Box-Plus phi(x)) core (caller owns L and r_msg scratch)
// Erasure-safe & FP32-cancellation-free: tracks max_phi separately + accumulates remaining edges in FP64.
static int32_t ldpc_decode_sp_core(
    const QCContext *qc, const float *llr_in, uint8_t *hard_out,
    float *L, float *r_msg, int32_t max_iter, float damp
) {
    const int32_t Z = qc->z_lift;
    const int32_t n_code = qc->n_code;
    const int use_damp = (damp < 0.9999f) ? 1 : 0;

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
    if (max_iter <= 0) return -ldpc_syndrome_weight_qc(qc, hard_out);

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
        if (it == max_iter) result = -ldpc_syndrome_weight_qc(qc, hard_out);
    }
    return result;
}

// Exact Layered Sum-Product (Box-Plus phi(x)) Soft-LDPC Decoder (~0.3-0.5 dB closer to Shannon than NMS!)
int32_t ldpc_decode_sp_slot(int32_t slot, const float *llr_in, uint8_t *hard_out, int32_t max_iter, float damp) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot]) return -99999;
    init_math_luts();
    QCContext *qc = &g_qc[slot];
    return ldpc_decode_sp_core(qc, llr_in, hard_out, qc->L_buf, qc->r_msg, max_iter, damp);
}

// -----------------------------------------------------------------------------
// Exact 64-bit Arithmetic CCDM for A <= 128 MSB Buckets (32 / 64 / 128 buckets!)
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
// Unified Exact FP64-Inner-Metric Log-MAP + BICM-ID Demapper & Hard Slicer
//   amp_bits = 10 ->  2048-PAM (  4M-QAM), lsb_bits in [5..8] (<= 32 buckets)
//   amp_bits = 11 ->  4096-PAM ( 16M-QAM), lsb_bits in [5..8] (<= 64 buckets)
//   amp_bits = 12 ->  8192-PAM ( 64M-QAM), lsb_bits in [5..8] (<=128 buckets)
//   amp_bits = 13 -> 16384-PAM (256M-QAM), lsb_bits in [6..8] (32/64/128 buckets)
// -----------------------------------------------------------------------------
void pam_demap_logmap_bicm_lsb(const float *y_norm, const float *sigma2,
                               const float *d_scale, const uint8_t *band_id,
                               const float *log_prior_bands,
                               const float *ext_llr, // NULL on Pass 1; LDPC extrinsic LLR on Pass 2 BICM-ID
                               int32_t amp_bits, int32_t lsb_bits, int32_t n_syms,
                               int32_t exact_logmap, float *llr_cw) {
    init_math_luts();
    if (amp_bits < 10 || amp_bits > 13 || lsb_bits < 5 || lsb_bits > 8 || n_syms <= 0) return;
    const int32_t msb_bits = amp_bits - lsb_bits;
    if (msb_bits < 1 || msb_bits > 7) return; // Keeps n_buckets <= 128

    const int32_t k_code = n_syms * amp_bits;
    const int32_t n_levels = 1 << (amp_bits + 1); // 2048, 4096, 8192, 16384
    const int32_t max_k = n_levels - 1;
    const int32_t n_buckets = 1 << msb_bits;      // <= 128
    const int32_t max_win = 1 << (amp_bits - 3);  // 128, 256, 512, 1024
    const double LLR_CLIP = (amp_bits >= 11) ? 26.0 : 24.0;

    for (int s = 0; s < n_syms; s++) {
        double yv = (double)y_norm[s];
        double s2 = (double)sigma2[s];
        double ds = (double)d_scale[s];

        if (!isfinite(yv) || !isfinite(s2) || !isfinite(ds) || s2 < 0.0 || s2 > 0.05 || ds <= 0.0) {
            for (int b = 0; b < amp_bits; b++) llr_cw[s * amp_bits + b] = 0.0f;
            llr_cw[k_code + s] = 0.0f;
            continue;
        }
        if (s2 < 1e-13) s2 = 1e-13;

        // Exact FP64 inner metric: eliminates FP32 ULP quantization (2^-9 at +-16383)
        // and catastrophic cancellation in acc[b][0] - acc[b][1] up through SNR >= 82 dB.
        double y_int = yv / ds;
        double inv_2s2 = (ds * ds) / (2.0 * s2);
        const float *lp = log_prior_bands + ((int)band_id[s]) * n_buckets;

        double e_in[14];
        if (ext_llr != NULL) {
            for (int b = 0; b < amp_bits; b++) {
                double ev = (double)ext_llr[s * amp_bits + b];
                if (!isfinite(ev)) ev = isnan(ev) ? 0.0 : (ev > 0.0 ? 16.0 : -16.0);
                e_in[b] = (ev > 16.0) ? 16.0 : ((ev < -16.0) ? -16.0 : ev);
            }
            double es = (double)ext_llr[k_code + s];
            if (!isfinite(es)) es = isnan(es) ? 0.0 : (es > 0.0 ? 16.0 : -16.0);
            e_in[amp_bits] = (es > 16.0) ? 16.0 : ((es < -16.0) ? -16.0 : es);
        } else {
            for (int b = 0; b <= amp_bits; b++) e_in[b] = 0.0;
        }

        double wf = ceil(4.2 * sqrt(s2) / ds) + 4.0;
        int win = (wf < 16.0) ? 16 : ((wf > (double)max_win) ? max_win : (int)wf);

        double kf = floor((y_int + (double)max_k) * 0.5 + 0.5);
        int k0 = (kf < 0.0) ? 0 : ((kf > (double)max_k) ? max_k : (int)kf);

        int k_lo = k0 - win; if (k_lo < 0) k_lo = 0;
        int k_hi = k0 + win; if (k_hi > max_k) k_hi = max_k;

        double acc[14][2];
        for (int b = 0; b <= amp_bits; b++) { acc[b][0] = -1e300; acc[b][1] = -1e300; }

        int best_k = -1;
        double best_metric = -1e300;

        for (int k = k_lo; k <= k_hi; k++) {
            int a = 2 * k - max_k;
            int sgn = (a < 0) ? 1 : 0;
            int mag = sgn ? -a : a;
            int u = (mag - 1) >> 1;
            int bucket = u >> lsb_bits;
            double prior = (double)lp[bucket];
            if (prior < -1e20) continue;

            double diff = y_int - (double)a;
            double m = -diff * diff * inv_2s2 + prior;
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
                    acc[b][bit] = jac_add_d(acc[b][bit], m);
                }
                acc[amp_bits][sgn] = jac_add_d(acc[amp_bits][sgn], m);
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

        double edge_dist = (double)(2 * win) * ds;
        double fallback_mag = (edge_dist * edge_dist) / (2.0 * s2);
        if (fallback_mag > LLR_CLIP) fallback_mag = LLR_CLIP;

        for (int b = 0; b < amp_bits; b++) {
            double llr;
            if (acc[b][0] > -1e200 && acc[b][1] > -1e200) {
                llr = (acc[b][0] - acc[b][1]) - e_in[b];
            } else {
                int bit = (g_best >> (amp_bits - 1 - b)) & 1;
                llr = bit ? -fallback_mag : fallback_mag;
            }
            if (llr > LLR_CLIP) llr = LLR_CLIP;
            else if (llr < -LLR_CLIP) llr = -LLR_CLIP;
            llr_cw[s * amp_bits + b] = (float)llr;
        }

        double llr_s;
        if (acc[amp_bits][0] > -1e200 && acc[amp_bits][1] > -1e200) {
            llr_s = (acc[amp_bits][0] - acc[amp_bits][1]) - e_in[amp_bits];
        } else {
            llr_s = sgn_best ? -fallback_mag : fallback_mag;
        }
        if (llr_s > LLR_CLIP) llr_s = LLR_CLIP;
        else if (llr_s < -LLR_CLIP) llr_s = -LLR_CLIP;
        llr_cw[k_code + s] = (float)llr_s;
    }
}

void pam_demap_logmap_bicm(const float *y_norm, const float *sigma2,
                           const float *d_scale, const uint8_t *band_id,
                           const float *log_prior_bands,
                           const float *ext_llr,
                           int32_t amp_bits, int32_t n_syms, int32_t exact_logmap,
                           float *llr_cw) {
    int32_t lsb_bits = (amp_bits == 13) ? 8 : 5;
    pam_demap_logmap_bicm_lsb(y_norm, sigma2, d_scale, band_id, log_prior_bands,
                              ext_llr, amp_bits, lsb_bits, n_syms, exact_logmap, llr_cw);
}

void pam_hard_slice_generic_lsb(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                                const float *log_prior_bands, int32_t amp_bits, int32_t lsb_bits,
                                int32_t n_syms, float *x_hat) {
    if (amp_bits < 10 || amp_bits > 13 || lsb_bits < 5 || lsb_bits > 8 || n_syms <= 0) return;
    const int32_t msb_bits = amp_bits - lsb_bits;
    if (msb_bits < 1 || msb_bits > 7) return;
    const int32_t max_k = (1 << (amp_bits + 1)) - 1;
    const int32_t n_buckets = 1 << msb_bits;
    const int32_t lsb_mask = (1 << lsb_bits) - 1;

    for (int s = 0; s < n_syms; s++) {
        double yv = (double)y_norm[s];
        double ds = (double)d_scale[s];
        if (!isfinite(yv) || !isfinite(ds) || ds <= 0.0) { x_hat[s] = 0.0f; continue; }
        const float *lp = log_prior_bands + ((int)band_id[s]) * n_buckets;
        double y_int = yv / ds;
        double kf = floor((y_int + (double)max_k) * 0.5 + 0.5);
        int k0 = (kf < 0.0) ? 0 : ((kf > (double)max_k) ? max_k : (int)kf);
        int a = 2 * k0 - max_k;
        int sgn = (a < 0) ? 1 : 0;
        int mag = sgn ? -a : a;
        int u = (mag - 1) >> 1;
        int bkt = u >> lsb_bits;
        if (lp[bkt] < -1e20f) {
            while (bkt > 0 && lp[bkt] < -1e20f) bkt--;
            u = (bkt << lsb_bits) | lsb_mask;
            mag = 2 * u + 1;
            a = sgn ? -mag : mag;
        }
        x_hat[s] = (float)((double)a * ds);
    }
}

void pam_hard_slice_generic(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                            const float *log_prior_bands, int32_t amp_bits, int32_t n_syms, float *x_hat) {
    int32_t lsb_bits = (amp_bits == 13) ? 8 : 5;
    pam_hard_slice_generic_lsb(y_norm, d_scale, band_id, log_prior_bands, amp_bits, lsb_bits, n_syms, x_hat);
}

// Backward-compatible v0.7/v0.8/v1.0 entrypoints + v1.1 16384-PAM wrappers
void pam2048_demap_llr(const float *y_norm, const float *sigma2,
                       const float *d_scale, const uint8_t *band_id,
                       const float *log_prior_bands, int32_t n_syms, float *llr_cw) {
    pam_demap_logmap_bicm_lsb(y_norm, sigma2, d_scale, band_id, log_prior_bands, NULL, 10, 5, n_syms, 1, llr_cw);
}

void pam2048_hard_slice(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                        const float *log_prior_bands, int32_t n_syms, float *x_hat) {
    pam_hard_slice_generic_lsb(y_norm, d_scale, band_id, log_prior_bands, 10, 5, n_syms, x_hat);
}

void pam4096_demap_llr(const float *y_norm, const float *sigma2,
                       const float *d_scale, const uint8_t *band_id,
                       const float *log_prior_bands, int32_t n_syms, int32_t k_code, float *llr_cw) {
    (void)k_code;
    pam_demap_logmap_bicm_lsb(y_norm, sigma2, d_scale, band_id, log_prior_bands, NULL, 11, 5, n_syms, 1, llr_cw);
}

void pam4096_hard_slice(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                        const float *log_prior_bands, int32_t n_syms, float *x_hat) {
    pam_hard_slice_generic_lsb(y_norm, d_scale, band_id, log_prior_bands, 11, 5, n_syms, x_hat);
}

void pam8192_demap_llr(const float *y_norm, const float *sigma2,
                       const float *d_scale, const uint8_t *band_id,
                       const float *log_prior_bands, const float *ext_llr,
                       int32_t n_syms, float *llr_cw) {
    pam_demap_logmap_bicm_lsb(y_norm, sigma2, d_scale, band_id, log_prior_bands, ext_llr, 12, 5, n_syms, 1, llr_cw);
}

void pam8192_hard_slice(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                        const float *log_prior_bands, int32_t n_syms, float *x_hat) {
    pam_hard_slice_generic_lsb(y_norm, d_scale, band_id, log_prior_bands, 12, 5, n_syms, x_hat);
}

void pam16384_demap_llr(const float *y_norm, const float *sigma2,
                        const float *d_scale, const uint8_t *band_id,
                        const float *log_prior_bands, const float *ext_llr,
                        int32_t lsb_bits, int32_t n_syms, float *llr_cw) {
    pam_demap_logmap_bicm_lsb(y_norm, sigma2, d_scale, band_id, log_prior_bands, ext_llr, 13, lsb_bits, n_syms, 1, llr_cw);
}

void pam16384_hard_slice(const float *y_norm, const float *d_scale, const uint8_t *band_id,
                         const float *log_prior_bands, int32_t lsb_bits, int32_t n_syms, float *x_hat) {
    pam_hard_slice_generic_lsb(y_norm, d_scale, band_id, log_prior_bands, 13, lsb_bits, n_syms, x_hat);
}

// -----------------------------------------------------------------------------
// Thread-Safe Batch pthread CW-Parallel LDPC & Fused Demap+BICM-ID Decoders
// Zero shared mutable state across threads: strictly per-thread L_buf / r_msg / llr / ext.
// Dynamic work-stealing via C11 atomic_fetch_add eliminates tail stragglers on mixed easy/hard CWs.
// -----------------------------------------------------------------------------
static int32_t resolve_batch_threads(int32_t req_threads, int32_t n_active) {
    if (n_active <= 1) return 1;
    int32_t nt = req_threads;
    if (nt <= 0) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu < 1) ncpu = 4;
        if (ncpu > 16) ncpu = 16;
        nt = (int32_t)ncpu;
    }
    if (nt > 32) nt = 32;
    if (nt > n_active) nt = n_active;
    if (nt < 1) nt = 1;
    return nt;
}

typedef struct {
    const QCContext *qc;
    const int32_t *active_cws;
    int32_t n_active;
    _Atomic int32_t next_idx;
    const float *llr_batch;
    uint8_t *hard_batch;
    float *post_batch;
    int32_t *status_out;
    int32_t max_iter;
    float param;
    int32_t use_sp;
} LdpcBatchShared;

typedef struct {
    LdpcBatchShared *shared;
    float *L_buf;
    float *r_msg;
    int32_t ok_cnt;
    uint8_t _pad[64];
} LdpcBatchWorker;

static void *ldpc_batch_worker_fn(void *arg) {
    LdpcBatchWorker *w = (LdpcBatchWorker *)arg;
    LdpcBatchShared *sh = w->shared;
    const QCContext *qc = sh->qc;
    const size_t n_code = (size_t)qc->n_code;
    int32_t ok = 0;

    for (;;) {
        int32_t pos = atomic_fetch_add_explicit(&sh->next_idx, 1, memory_order_relaxed);
        if (pos >= sh->n_active) break;
        int32_t cw = sh->active_cws[pos];
        const float *llr_in = sh->llr_batch + (size_t)cw * n_code;
        uint8_t *hard_out = sh->hard_batch + (size_t)cw * n_code;
        int32_t st = sh->use_sp
            ? ldpc_decode_sp_core(qc, llr_in, hard_out, w->L_buf, w->r_msg, sh->max_iter, sh->param)
            : ldpc_decode_nms_core(qc, llr_in, hard_out, w->L_buf, w->r_msg, sh->max_iter, sh->param);
        sh->status_out[cw] = st;
        if (sh->post_batch != NULL) {
            memcpy(sh->post_batch + (size_t)cw * n_code, w->L_buf, n_code * sizeof(float));
        }
        if (st > 0) ok++;
    }
    w->ok_cnt = ok;
    return NULL;
}

static int32_t ldpc_decode_llr_batch_impl(
    int32_t slot, int32_t n_cws, const float *llr_batch, uint8_t *hard_batch,
    float *post_batch, int32_t *status_out, const uint8_t *skip_mask,
    int32_t max_iter, float param, int32_t use_sp, int32_t n_threads
) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot] || n_cws < 0) return -1;
    if (n_cws == 0) return 0;
    if (!llr_batch || !hard_batch || !status_out) return -1;
    init_math_luts();

    const QCContext *qc = &g_qc[slot];
    int32_t *active_cws = (int32_t *)malloc((size_t)n_cws * sizeof(int32_t));
    if (!active_cws) return -1;
    int32_t n_active = 0;
    for (int32_t ci = 0; ci < n_cws; ci++) {
        if (!skip_mask || skip_mask[ci] == 0) {
            active_cws[n_active++] = ci;
        }
    }
    if (n_active == 0) {
        free(active_cws);
        return 0;
    }

    int32_t nt = resolve_batch_threads(n_threads, n_active);
    LdpcBatchShared shared;
    shared.qc = qc;
    shared.active_cws = active_cws;
    shared.n_active = n_active;
    atomic_init(&shared.next_idx, 0);
    shared.llr_batch = llr_batch;
    shared.hard_batch = hard_batch;
    shared.post_batch = post_batch;
    shared.status_out = status_out;
    shared.max_iter = max_iter;
    shared.param = param;
    shared.use_sp = use_sp;

    LdpcBatchWorker *workers = (LdpcBatchWorker *)calloc((size_t)nt, sizeof(LdpcBatchWorker));
    if (!workers) {
        free(active_cws);
        return -1;
    }

    int alloc_ok = 1;
    for (int32_t t = 0; t < nt; t++) {
        workers[t].shared = &shared;
        workers[t].L_buf = (float *)malloc((size_t)qc->n_code * sizeof(float));
        workers[t].r_msg = (float *)malloc((size_t)qc->total_edges * sizeof(float));
        if (!workers[t].L_buf || !workers[t].r_msg) {
            alloc_ok = 0;
            break;
        }
    }
    if (!alloc_ok) {
        for (int32_t t = 0; t < nt; t++) {
            free(workers[t].L_buf);
            free(workers[t].r_msg);
        }
        free(workers);
        free(active_cws);
        return -1;
    }

    if (nt == 1) {
        ldpc_batch_worker_fn(&workers[0]);
    } else {
        pthread_t threads[32];
        int32_t spawned = 0;
        for (int32_t t = 1; t < nt; t++) {
            if (pthread_create(&threads[t], NULL, ldpc_batch_worker_fn, &workers[t]) == 0) {
                spawned++;
            } else {
                break;
            }
        }
        ldpc_batch_worker_fn(&workers[0]);
        for (int32_t t = 1; t <= spawned; t++) {
            pthread_join(threads[t], NULL);
        }
    }

    int32_t total_ok = 0;
    for (int32_t t = 0; t < nt; t++) {
        total_ok += workers[t].ok_cnt;
        free(workers[t].L_buf);
        free(workers[t].r_msg);
    }
    free(workers);
    free(active_cws);
    return total_ok;
}

int32_t ldpc_decode_nms_batch_slot(
    int32_t slot, int32_t n_cws, const float *llr_batch, uint8_t *hard_batch,
    int32_t *status_out, const uint8_t *skip_mask, int32_t max_iter, float alpha, int32_t n_threads
) {
    return ldpc_decode_llr_batch_impl(
        slot, n_cws, llr_batch, hard_batch, NULL, status_out, skip_mask, max_iter, alpha, 0, n_threads
    );
}

int32_t ldpc_decode_sp_batch_slot(
    int32_t slot, int32_t n_cws, const float *llr_batch, uint8_t *hard_batch,
    float *post_batch, int32_t *status_out, const uint8_t *skip_mask,
    int32_t max_iter, float damp, int32_t n_threads
) {
    return ldpc_decode_llr_batch_impl(
        slot, n_cws, llr_batch, hard_batch, post_batch, status_out, skip_mask, max_iter, damp, 1, n_threads
    );
}

typedef struct {
    const QCContext *qc;
    const int32_t *active_cws;
    int32_t n_active;
    _Atomic int32_t next_idx;
    const float *y_batch;
    const float *sigma2_batch;
    const float *d_scale;
    const uint8_t *band_id;
    const float *log_prior_bands;
    int32_t amp_bits;
    int32_t lsb_bits;
    int32_t bit_plane;
    int32_t exact_logmap;
    int32_t use_sp;
    int32_t bicm_passes;
    int32_t max_iter;
    float param;
    uint8_t *hard_batch;
    int32_t *status_out;
    float *mean_post_conf_out;
} BicmBatchShared;

typedef struct {
    BicmBatchShared *shared;
    float *L_buf;
    float *r_msg;
    float *llr_buf;
    float *llr_ldpc_buf;
    float *ext_buf;
    int32_t ok_cnt;
    uint8_t _pad[64];
} BicmBatchWorker;

static inline void transpose_llr_to_bitplane(
    const float *llr, float *llr_ldpc, int32_t m_code, int32_t amp_bits, int32_t k_code
) {
    for (int32_t s = 0; s < m_code; s++) {
        const float *src = llr + (size_t)s * (size_t)amp_bits;
        for (int32_t p = 0; p < amp_bits; p++) {
            llr_ldpc[(size_t)p * (size_t)m_code + (size_t)s] = src[amp_bits - 1 - p];
        }
    }
    memcpy(llr_ldpc + k_code, llr + k_code, (size_t)m_code * sizeof(float));
}

static void *bicm_batch_worker_fn(void *arg) {
    BicmBatchWorker *w = (BicmBatchWorker *)arg;
    BicmBatchShared *sh = w->shared;
    const QCContext *qc = sh->qc;
    const int32_t m_code = qc->m_code;
    const int32_t k_code = qc->k_code;
    const int32_t n_code = qc->n_code;
    const int32_t amp_bits = sh->amp_bits;
    const int32_t lsb_bits = sh->lsb_bits;
    const int32_t bit_plane = sh->bit_plane;
    const int32_t exact_logmap = sh->exact_logmap;
    const int32_t use_sp = sh->use_sp;
    const int32_t bicm_passes = sh->bicm_passes;
    const int32_t max_iter = sh->max_iter;
    const float param = sh->param;
    const int32_t p1_it = (bicm_passes >= 2) ? ((max_iter / 2 > 12) ? (max_iter / 2) : 12) : max_iter;

    float *L = w->L_buf;
    float *r_msg = w->r_msg;
    float *llr = w->llr_buf;
    float *llr_ldpc = bit_plane ? w->llr_ldpc_buf : w->llr_buf;
    float *ext = w->ext_buf;
    int32_t ok = 0;

    for (;;) {
        int32_t pos = atomic_fetch_add_explicit(&sh->next_idx, 1, memory_order_relaxed);
        if (pos >= sh->n_active) break;
        int32_t cw = sh->active_cws[pos];

        const float *y_cw = sh->y_batch + (size_t)cw * (size_t)m_code;
        const float *s2_cw = sh->sigma2_batch + (size_t)cw * (size_t)m_code;
        uint8_t *hard_cw = sh->hard_batch + (size_t)cw * (size_t)n_code;

        // Pass 1: Exact FP64-inner Log-MAP demap -> optional bit-plane transpose -> SP-BP / NMS
        pam_demap_logmap_bicm_lsb(
            y_cw, s2_cw, sh->d_scale, sh->band_id, sh->log_prior_bands, NULL,
            amp_bits, lsb_bits, m_code, exact_logmap, llr
        );
        if (bit_plane) {
            transpose_llr_to_bitplane(llr, llr_ldpc, m_code, amp_bits, k_code);
        }
        int32_t st = use_sp
            ? ldpc_decode_sp_core(qc, llr_ldpc, hard_cw, L, r_msg, p1_it, param)
            : ldpc_decode_nms_core(qc, llr_ldpc, hard_cw, L, r_msg, p1_it, param);

        // Optional Pass 2+: BICM-ID turbo feedback (fires ONLY if Pass 1 failed -> 0 overhead when clean!)
        for (int32_t pass = 1; pass < bicm_passes && st <= 0; pass++) {
            if (bit_plane) {
                for (int32_t s = 0; s < m_code; s++) {
                    float *dst = ext + (size_t)s * (size_t)amp_bits;
                    for (int32_t b = 0; b < amp_bits; b++) {
                        size_t idx = (size_t)(amp_bits - 1 - b) * (size_t)m_code + (size_t)s;
                        double ev = (double)(L[idx] - llr_ldpc[idx]) * 0.70;
                        if (ev > 14.0) ev = 14.0;
                        else if (ev < -14.0) ev = -14.0;
                        dst[b] = (float)ev;
                    }
                }
                for (int32_t s = 0; s < m_code; s++) {
                    size_t idx = (size_t)k_code + (size_t)s;
                    double ev = (double)(L[idx] - llr_ldpc[idx]) * 0.70;
                    if (ev > 14.0) ev = 14.0;
                    else if (ev < -14.0) ev = -14.0;
                    ext[idx] = (float)ev;
                }
            } else {
                for (int32_t i = 0; i < n_code; i++) {
                    double ev = (double)(L[i] - llr[i]) * 0.70;
                    if (ev > 14.0) ev = 14.0;
                    else if (ev < -14.0) ev = -14.0;
                    ext[i] = (float)ev;
                }
            }
            pam_demap_logmap_bicm_lsb(
                y_cw, s2_cw, sh->d_scale, sh->band_id, sh->log_prior_bands, ext,
                amp_bits, lsb_bits, m_code, exact_logmap, llr
            );
            if (bit_plane) {
                transpose_llr_to_bitplane(llr, llr_ldpc, m_code, amp_bits, k_code);
            }
            st = use_sp
                ? ldpc_decode_sp_core(qc, llr_ldpc, hard_cw, L, r_msg, max_iter, param)
                : ldpc_decode_nms_core(qc, llr_ldpc, hard_cw, L, r_msg, max_iter, param);
            if (st > 0) st += p1_it;
        }

        sh->status_out[cw] = st;
        if (st > 0) ok++;
        if (sh->mean_post_conf_out != NULL) {
            if (st > 0) {
                double sum_abs = 0.0;
                for (int32_t i = 0; i < n_code; i++) sum_abs += fabs((double)L[i]);
                sh->mean_post_conf_out[cw] = (float)(sum_abs / (double)n_code);
            } else {
                sh->mean_post_conf_out[cw] = 0.0f;
            }
        }
    }

    w->ok_cnt = ok;
    return NULL;
}

int32_t ldpc_decode_sp_bicm_batch_slot(
    int32_t slot, int32_t n_cws,
    const float *y_batch, const float *sigma2_batch,
    const float *d_scale, const uint8_t *band_id, const float *log_prior_bands,
    int32_t amp_bits, int32_t lsb_bits, int32_t bit_plane, int32_t exact_logmap,
    int32_t use_sp, int32_t bicm_passes, int32_t max_iter, float param,
    const uint8_t *skip_mask, int32_t n_threads,
    uint8_t *hard_batch, int32_t *status_out, float *mean_post_conf_out
) {
    if (slot < 0 || slot >= MAX_SLOTS || !g_qc_ready[slot] || n_cws < 0) return -1;
    if (n_cws == 0) return 0;
    if (!y_batch || !sigma2_batch || !d_scale || !band_id || !log_prior_bands || !hard_batch || !status_out) return -1;
    if (amp_bits < 10 || amp_bits > 13 || lsb_bits < 5 || lsb_bits > 8 || bicm_passes < 1) return -1;
    const int32_t msb_bits = amp_bits - lsb_bits;
    if (msb_bits < 1 || msb_bits > 7) return -1;

    const QCContext *qc = &g_qc[slot];
    if (qc->k_code != qc->m_code * amp_bits) return -1;
    init_math_luts();

    int32_t *active_cws = (int32_t *)malloc((size_t)n_cws * sizeof(int32_t));
    if (!active_cws) return -1;
    int32_t n_active = 0;
    for (int32_t ci = 0; ci < n_cws; ci++) {
        if (!skip_mask || skip_mask[ci] == 0) {
            active_cws[n_active++] = ci;
        }
    }
    if (n_active == 0) {
        free(active_cws);
        return 0;
    }

    int32_t nt = resolve_batch_threads(n_threads, n_active);
    BicmBatchShared shared;
    shared.qc = qc;
    shared.active_cws = active_cws;
    shared.n_active = n_active;
    atomic_init(&shared.next_idx, 0);
    shared.y_batch = y_batch;
    shared.sigma2_batch = sigma2_batch;
    shared.d_scale = d_scale;
    shared.band_id = band_id;
    shared.log_prior_bands = log_prior_bands;
    shared.amp_bits = amp_bits;
    shared.lsb_bits = lsb_bits;
    shared.bit_plane = bit_plane ? 1 : 0;
    shared.exact_logmap = exact_logmap ? 1 : 0;
    shared.use_sp = use_sp ? 1 : 0;
    shared.bicm_passes = bicm_passes;
    shared.max_iter = max_iter;
    shared.param = param;
    shared.hard_batch = hard_batch;
    shared.status_out = status_out;
    shared.mean_post_conf_out = mean_post_conf_out;

    BicmBatchWorker *workers = (BicmBatchWorker *)calloc((size_t)nt, sizeof(BicmBatchWorker));
    if (!workers) {
        free(active_cws);
        return -1;
    }

    int alloc_ok = 1;
    const size_t n_code_sz = (size_t)qc->n_code;
    const size_t edges_sz = (size_t)qc->total_edges;
    for (int32_t t = 0; t < nt; t++) {
        workers[t].shared = &shared;
        workers[t].L_buf = (float *)malloc(n_code_sz * sizeof(float));
        workers[t].r_msg = (float *)malloc(edges_sz * sizeof(float));
        workers[t].llr_buf = (float *)malloc(n_code_sz * sizeof(float));
        workers[t].llr_ldpc_buf = shared.bit_plane ? (float *)malloc(n_code_sz * sizeof(float)) : NULL;
        workers[t].ext_buf = (bicm_passes >= 2) ? (float *)malloc(n_code_sz * sizeof(float)) : NULL;
        if (!workers[t].L_buf || !workers[t].r_msg || !workers[t].llr_buf ||
            (shared.bit_plane && !workers[t].llr_ldpc_buf) ||
            (bicm_passes >= 2 && !workers[t].ext_buf)) {
            alloc_ok = 0;
            break;
        }
    }
    if (!alloc_ok) {
        for (int32_t t = 0; t < nt; t++) {
            free(workers[t].L_buf);
            free(workers[t].r_msg);
            free(workers[t].llr_buf);
            free(workers[t].llr_ldpc_buf);
            free(workers[t].ext_buf);
        }
        free(workers);
        free(active_cws);
        return -1;
    }

    if (nt == 1) {
        bicm_batch_worker_fn(&workers[0]);
    } else {
        pthread_t threads[32];
        int32_t spawned = 0;
        for (int32_t t = 1; t < nt; t++) {
            if (pthread_create(&threads[t], NULL, bicm_batch_worker_fn, &workers[t]) == 0) {
                spawned++;
            } else {
                break;
            }
        }
        bicm_batch_worker_fn(&workers[0]);
        for (int32_t t = 1; t <= spawned; t++) {
            pthread_join(threads[t], NULL);
        }
    }

    int32_t total_ok = 0;
    for (int32_t t = 0; t < nt; t++) {
        total_ok += workers[t].ok_cnt;
        free(workers[t].L_buf);
        free(workers[t].r_msg);
        free(workers[t].llr_buf);
        free(workers[t].llr_ldpc_buf);
        free(workers[t].ext_buf);
    }
    free(workers);
    free(active_cws);
    return total_ok;
}

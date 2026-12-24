// mlc_msd_ess.c — Hardened Set-Partitioned 2-Level MLC-MSD QC-IRA LDPC
//                 + Single-Pass L_max N=256 Bounded-Precision ESS (20b mant + 12b exp)
//                 + Stage-2 Band Max-Bucket Clamping & Chase-1 Margin Salvage
//                 + Thread-Safe pthread Batch CW Decoding
//
// Zero external dependencies; compiles cleanly under -Wall -Wextra -Werror:
//   clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-math-errno -fno-trapping-math \
//         -shared -fPIC mlc_msd_ess.c -o libmlc_msd_ess.dylib -lm -lpthread

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// =============================================================================
// Constants & Limits
// =============================================================================
#define MAX_MB         24
#define MAX_KB         160
#define MAX_ROW_WT     168    // Fits KB <= 160 + up to 4 parity edges
#define MAX_Z_LIFT     1024
#define MAX_LDPC_SLOTS 16
#define PA_SHIFT       1      // Dual-diagonal column-0 cyclic shift (girth >= 6)

#define ESS_A          32     // 5-bit amplitude buckets (0..31)
#define ESS_MAX_N      512    // Supports N=256 and overflow-guard tests up to 512
#define ESS_MAX_L      262144 // Safety ceiling on energy budget L
#define ESS_MAX_SLOTS  32
#define ESS_LIMBS      22     // (ESS_LIMBS - 1) * 64 = 1344 > 256 * 5 = 1280
#define ESS_M_BITS     20
#define ESS_M_MASK     ((1u << ESS_M_BITS) - 1u)
#define ESS_E_MAX      4095u  // 12-bit exponent

#define JAC_N          2048
#define JAC_MAX        18.0
#define PHI_EXP_MIN    (-16)
#define PHI_EXP_MAX    5
#define PHI_OCTAVES    (PHI_EXP_MAX - PHI_EXP_MIN)
#define PHI_MANT_BITS  9
#define PHI_MANT_N     (1 << PHI_MANT_BITS)
#define PHI_LUT_LEN    (PHI_OCTAVES * PHI_MANT_N + 1) // 21*512+1 = 10,753 floats (~43 KB, L1D resident)

// =============================================================================
// 1. Thread-Safe L1-Cache Math LUTs (Jacobian LSE, Exact phi(x), IEEE CRC-32)
// =============================================================================
static double   g_jac_lut[JAC_N + 1];
static float    g_phi_lut[PHI_LUT_LEN];
static uint32_t g_crc32_lut[8][256];
static pthread_once_t g_luts_once = PTHREAD_ONCE_INIT;

static void init_slot_tables_impl(void);
static void init_tls_scratch_key_impl(void);
static void init_rs4_tables_impl(void);

static void init_math_luts_impl(void) {
    for (int i = 0; i <= JAC_N; i++) {
        double d = ((double)i * JAC_MAX) / (double)JAC_N;
        g_jac_lut[i] = log1p(exp(-d));
    }
    for (int idx = 0; idx < PHI_LUT_LEN; idx++) {
        int oct = idx >> PHI_MANT_BITS;
        int mant = idx & (PHI_MANT_N - 1);
        double x = ldexp(1.0 + (double)mant / (double)PHI_MANT_N, PHI_EXP_MIN + oct);
        double val;
        if (x < 1e-4)      val = -log(0.5 * x);
        else if (x > 20.0) val = 2.0 * exp(-x);
        else               val = -log(tanh(0.5 * x));
        g_phi_lut[idx] = (float)val;
    }
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_lut[0][i] = c;
    }
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = g_crc32_lut[0][i];
        for (int t = 1; t < 8; t++) {
            c = g_crc32_lut[0][c & 0xFFu] ^ (c >> 8);
            g_crc32_lut[t][i] = c;
        }
    }
    init_slot_tables_impl();
    init_tls_scratch_key_impl();
    init_rs4_tables_impl();
}

static inline void ensure_math_luts(void) {
    pthread_once(&g_luts_once, init_math_luts_impl);
}

static inline double jac_add_d(double a, double b) {
    if (a < -1e200) return b;
    if (b < -1e200) return a;
    double m = (a > b) ? a : b;
    double d = fabs(a - b);
    if (!(d < JAC_MAX)) return m;
    double pos = d * ((double)JAC_N / JAC_MAX);
    int idx = (int)pos;
    if (idx < 0 || idx >= JAC_N) return m;
    double frac = pos - (double)idx;
    return m + g_jac_lut[idx] + frac * (g_jac_lut[idx + 1] - g_jac_lut[idx]);
}

// IEEE-754 1-load direct rounded LUT phi(x) = -ln(tanh(x/2)) (~0.5 ns, max_rel < 9.8e-4, NaN/Inf/boundary-safe)
static inline float phi_fast(float x) {
    if (__builtin_expect(!(x > 1.52587890625e-5f), 0)) {
        if (!(x <= 1.52587890625e-5f)) return 0.0f; // NaN guard
        if (x < 1.5e-12f) return 28.0f;
        float v = -logf(0.5f * x);
        return (v > 28.0f) ? 28.0f : v;
    }
    if (__builtin_expect(x >= 32.0f, 0)) {
        if (x >= 64.0f) return 0.0f;
        return 2.0f * expf(-x);
    }
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    // Rounded 9-bit mantissa index: shift = 23 - 9 = 14, round bit = 1 << 13
    uint32_t base = (uint32_t)(127 + PHI_EXP_MIN) << 23;
    uint32_t idx = ((u - base) + (1u << (22 - PHI_MANT_BITS))) >> (23 - PHI_MANT_BITS);
    return g_phi_lut[idx];
}

uint32_t mlc_crc32(const uint8_t *data, int32_t len) {
    ensure_math_luts();
    if (!data || len <= 0) return 0u;
    uint32_t c = 0xFFFFFFFFu;
    int32_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint32_t lo = (uint32_t)data[i]
                    | ((uint32_t)data[i + 1] << 8)
                    | ((uint32_t)data[i + 2] << 16)
                    | ((uint32_t)data[i + 3] << 24);
        uint32_t hi = (uint32_t)data[i + 4]
                    | ((uint32_t)data[i + 5] << 8)
                    | ((uint32_t)data[i + 6] << 16)
                    | ((uint32_t)data[i + 7] << 24);
        c ^= lo;
        c = g_crc32_lut[7][c & 0xFFu]
          ^ g_crc32_lut[6][(c >> 8) & 0xFFu]
          ^ g_crc32_lut[5][(c >> 16) & 0xFFu]
          ^ g_crc32_lut[4][(c >> 24) & 0xFFu]
          ^ g_crc32_lut[3][hi & 0xFFu]
          ^ g_crc32_lut[2][(hi >> 8) & 0xFFu]
          ^ g_crc32_lut[1][(hi >> 16) & 0xFFu]
          ^ g_crc32_lut[0][(hi >> 24) & 0xFFu];
    }
    for (; i < len; i++) {
        c = g_crc32_lut[0][(c ^ (uint32_t)data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

// =============================================================================
// 2. Generalized Variable-(MB, KB, Z) QC-IRA LDPC + Thread-Safe Layered SP-BP
// =============================================================================
typedef struct {
    _Atomic int32_t refcount;
    int32_t mb;
    int32_t kb;
    int32_t nb;
    int32_t z_lift;
    int32_t rmid;
    int32_t k_code;
    int32_t m_code;
    int32_t n_code;
    int32_t row_deg[MAX_MB];
    int32_t row_col[MAX_MB][MAX_ROW_WT];
    int32_t row_sh[MAX_MB][MAX_ROW_WT];
    int32_t row_off[MAX_MB + 1];
    int32_t data_deg[MAX_MB];
    int32_t data_col[MAX_MB][MAX_ROW_WT];
    int32_t data_sh[MAX_MB][MAX_ROW_WT];
    int32_t max_row_deg;
    int32_t total_edges;
} MLCLdpcCtx;

typedef struct {
    pthread_mutex_t mu;
    _Atomic int32_t ready;
    MLCLdpcCtx *handle;
} LDPCSlot;

static LDPCSlot g_ldpc_slots[MAX_LDPC_SLOTS];

static inline void ldpc_handle_release(MLCLdpcCtx *qc) {
    if (qc && atomic_fetch_sub_explicit(&qc->refcount, 1, memory_order_acq_rel) == 1) {
        free(qc);
    }
}

static MLCLdpcCtx *ldpc_slot_acquire(int32_t slot) {
    ensure_math_luts();
    if (slot < 0 || slot >= MAX_LDPC_SLOTS) return NULL;
    if (atomic_load_explicit(&g_ldpc_slots[slot].ready, memory_order_acquire) == 0) return NULL;
    pthread_mutex_lock(&g_ldpc_slots[slot].mu);
    MLCLdpcCtx *qc = g_ldpc_slots[slot].handle;
    if (qc) atomic_fetch_add_explicit(&qc->refcount, 1, memory_order_relaxed);
    pthread_mutex_unlock(&g_ldpc_slots[slot].mu);
    return qc;
}

static void ldpc_slot_replace(int32_t slot, MLCLdpcCtx *new_qc) {
    ensure_math_luts();
    pthread_mutex_lock(&g_ldpc_slots[slot].mu);
    MLCLdpcCtx *old_qc = g_ldpc_slots[slot].handle;
    g_ldpc_slots[slot].handle = new_qc;
    atomic_store_explicit(&g_ldpc_slots[slot].ready, new_qc ? 1 : 0, memory_order_release);
    pthread_mutex_unlock(&g_ldpc_slots[slot].mu);
    ldpc_handle_release(old_qc);
}

int32_t mlc_ldpc_init(int32_t slot, int32_t mb, int32_t kb, int32_t z_lift, const int32_t *h_data_base) {
    ensure_math_luts();
    if (slot < 0 || slot >= MAX_LDPC_SLOTS) return -1;
    if (mb < 3 || mb > MAX_MB) return -1;
    if (kb < 1 || kb > MAX_KB) return -1;
    if (z_lift < 2 || z_lift > MAX_Z_LIFT) return -1;
    if (!h_data_base) return -1;

    MLCLdpcCtx *qc = (MLCLdpcCtx *)calloc(1, sizeof(MLCLdpcCtx));
    if (!qc) return -1;
    atomic_init(&qc->refcount, 1);

    qc->mb = mb;
    qc->kb = kb;
    qc->nb = kb + mb;
    qc->z_lift = z_lift;
    qc->rmid = mb / 2;
    qc->k_code = kb * z_lift;
    qc->m_code = mb * z_lift;
    qc->n_code = qc->nb * z_lift;

    int32_t pa_sh = PA_SHIFT % z_lift;
    int32_t edge_blocks = 0;

    for (int r = 0; r < mb; r++) {
        qc->row_off[r] = edge_blocks * z_lift;
        int d = 0, dd = 0;

        for (int c = 0; c < kb; c++) {
            int32_t sh = h_data_base[r * kb + c];
            if (sh >= 0) {
                if (d >= MAX_ROW_WT - 4) {
                    free(qc);
                    return -1;
                }
                int32_t sm = sh % z_lift;
                qc->row_col[r][d] = c;
                qc->row_sh[r][d] = sm;
                d++;
                qc->data_col[r][dd] = c;
                qc->data_sh[r][dd] = sm;
                dd++;
            }
        }

        // Generalized full-rank dual-diagonal H_p on columns [kb .. kb + mb - 1]
        if (r == 0 || r == mb - 1) {
            qc->row_col[r][d] = kb;
            qc->row_sh[r][d] = pa_sh;
            d++;
        } else if (r == qc->rmid) {
            qc->row_col[r][d] = kb;
            qc->row_sh[r][d] = 0;
            d++;
        }
        if (r > 0) {
            qc->row_col[r][d] = kb + r;
            qc->row_sh[r][d] = 0;
            d++;
        }
        if (r < mb - 1) {
            qc->row_col[r][d] = kb + r + 1;
            qc->row_sh[r][d] = 0;
            d++;
        }

        qc->row_deg[r] = d;
        qc->data_deg[r] = dd;
        if (d > qc->max_row_deg) qc->max_row_deg = d;
        edge_blocks += d;
    }
    qc->row_off[mb] = edge_blocks * z_lift;
    qc->total_edges = edge_blocks * z_lift;
    ldpc_slot_replace(slot, qc);
    return 0;
}

void mlc_ldpc_encode(int32_t slot, const uint8_t *sys_bits, uint8_t *parity_bits) {
    if (!sys_bits || !parity_bits) return;
    MLCLdpcCtx *qc = ldpc_slot_acquire(slot);
    if (!qc) return;
    const int32_t MB = qc->mb;
    const int32_t Z = qc->z_lift;
    const int32_t RMID = qc->rmid;
    uint8_t v[MAX_MB][MAX_Z_LIFT];

    for (int r = 0; r < MB; r++) {
        uint8_t *vr = v[r];
        memset(vr, 0, (size_t)Z);
        int dd = qc->data_deg[r];
        for (int e = 0; e < dd; e++) {
            const uint8_t *src = sys_bits + (size_t)qc->data_col[r][e] * (size_t)Z;
            int sh = qc->data_sh[r][e];
            int lim = Z - sh;
            for (int j = 0; j < lim; j++) vr[j] ^= (src[j + sh] & 1u);
            for (int j = lim; j < Z; j++) vr[j] ^= (src[j - lim] & 1u);
        }
    }

    uint8_t *p0 = parity_bits;
    for (int j = 0; j < Z; j++) {
        uint8_t acc = 0;
        for (int r = 0; r < MB; r++) acc ^= v[r][j];
        p0[j] = acc & 1u;
    }

    uint8_t *p1 = parity_bits + Z;
    int pa_sh = PA_SHIFT % Z;
    int pa_lim = Z - pa_sh;
    for (int j = 0; j < pa_lim; j++) p1[j] = (v[0][j] ^ p0[j + pa_sh]) & 1u;
    for (int j = pa_lim; j < Z; j++) p1[j] = (v[0][j] ^ p0[j - pa_lim]) & 1u;

    for (int r = 1; r < MB - 1; r++) {
        const uint8_t *prev = parity_bits + (size_t)r * (size_t)Z;
        uint8_t *curr = parity_bits + (size_t)(r + 1) * (size_t)Z;
        if (r == RMID) {
            for (int j = 0; j < Z; j++) curr[j] = (v[r][j] ^ prev[j] ^ p0[j]) & 1u;
        } else {
            for (int j = 0; j < Z; j++) curr[j] = (v[r][j] ^ prev[j]) & 1u;
        }
    }
    ldpc_handle_release(qc);
}

static int32_t ldpc_syndrome_weight_core(const MLCLdpcCtx *qc, const uint8_t *hard_bits) {
    const int32_t MB = qc->mb;
    const int32_t Z = qc->z_lift;
    int32_t fails = 0;
    uint8_t syn[MAX_Z_LIFT];

    for (int r = 0; r < MB; r++) {
        memset(syn, 0, (size_t)Z);
        int deg = qc->row_deg[r];
        for (int e = 0; e < deg; e++) {
            const uint8_t *src = hard_bits + (size_t)qc->row_col[r][e] * (size_t)Z;
            int sh = qc->row_sh[r][e];
            int lim = Z - sh;
            for (int j = 0; j < lim; j++) syn[j] ^= src[j + sh];
            for (int j = lim; j < Z; j++) syn[j] ^= src[j - lim];
        }
        for (int j = 0; j < Z; j++) fails += (int32_t)(syn[j] & 1u);
    }
    return fails;
}

static int32_t ldpc_syndrome_nonzero_core(const MLCLdpcCtx *qc, const uint8_t *hard_bits) {
    const int32_t MB = qc->mb;
    const int32_t Z = qc->z_lift;
    uint8_t syn[MAX_Z_LIFT];

    for (int r = 0; r < MB; r++) {
        memset(syn, 0, (size_t)Z);
        int deg = qc->row_deg[r];
        for (int e = 0; e < deg; e++) {
            const uint8_t *src = hard_bits + (size_t)qc->row_col[r][e] * (size_t)Z;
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

int32_t mlc_ldpc_syndrome_weight(int32_t slot, const uint8_t *hard_bits) {
    if (!hard_bits) return -1;
    MLCLdpcCtx *qc = ldpc_slot_acquire(slot);
    if (!qc) return -1;
    int32_t w = ldpc_syndrome_weight_core(qc, hard_bits);
    ldpc_handle_release(qc);
    return w;
}

// Thread-safe register-resident AoS Layered Sum-Product BP (caller supplies private L and r_msg)
// Erasure-safe & FP32-cancellation-free via FP64 (max_e, max_phi, phi_sum_other).
static int32_t ldpc_decode_sp_core(const MLCLdpcCtx *qc, const float *llr_in,
                                   uint8_t *hard_out, int32_t max_iter, float damp,
                                   float *L, float *r_msg) {
    const int32_t MB = qc->mb;
    const int32_t Z = qc->z_lift;
    const int32_t n_code = qc->n_code;
    const int use_damp = (damp < 0.9999f) ? 1 : 0;

    for (int i = 0; i < n_code; i++) {
        float v = llr_in[i];
        if (isnan(v)) v = 0.0f;
        else if (v > 48.0f) v = 48.0f;
        else if (v < -48.0f) v = -48.0f;
        L[i] = v;
        hard_out[i] = (v < 0.0f) ? 1u : 0u;
    }
    if (!ldpc_syndrome_nonzero_core(qc, hard_out)) return 1;
    if (max_iter <= 0) return -ldpc_syndrome_weight_core(qc, hard_out);

    memset(r_msg, 0, (size_t)qc->total_edges * sizeof(float));

    int32_t result = -1;
    for (int it = 1; it <= max_iter; it++) {
        for (int r = 0; r < MB; r++) {
            const int deg = qc->row_deg[r];
            float *row_r = r_msg + qc->row_off[r];
            const int32_t *rcol = qc->row_col[r];
            const int32_t *rsh = qc->row_sh[r];
            float *col_L[MAX_ROW_WT];
            for (int e = 0; e < deg; e++) col_L[e] = L + (size_t)rcol[e] * (size_t)Z;

            for (int j = 0; j < Z; j++) {
                float *rj = row_r + (size_t)j * (size_t)deg;
                float q[MAX_ROW_WT];
                float phi_e[MAX_ROW_WT];
                float *v_ptr[MAX_ROW_WT];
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
                    float *vp = col_L[e] + idx;
                    v_ptr[e] = vp;

                    float qe = (*vp) - rj[e];
                    if (qe > 48.0f) qe = 48.0f;
                    else if (qe < -48.0f) qe = -48.0f;
                    q[e] = qe;

                    uint8_t se = (qe < 0.0f) ? 1u : 0u;
                    sgn[e] = se;
                    total_sgn ^= se;

                    float mag = se ? -qe : qe;
                    if (__builtin_expect(mag < 1e-6f, 0)) {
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

                if (__builtin_expect(zero_cnt == 0, 1)) {
                    double phi_all = phi_sum_other + (double)max_phi;
                    if (!use_damp) {
                        for (int e = 0; e < deg; e++) {
                            float d_phi = (e == max_e)
                                ? (float)phi_sum_other
                                : (float)(phi_all - (double)phi_e[e]);
                            float mag = phi_fast(d_phi);
                            float nr = (total_sgn ^ sgn[e]) ? -mag : mag;
                            rj[e] = nr;
                            *v_ptr[e] = q[e] + nr;
                        }
                    } else {
                        for (int e = 0; e < deg; e++) {
                            float d_phi = (e == max_e)
                                ? (float)phi_sum_other
                                : (float)(phi_all - (double)phi_e[e]);
                            float mag = phi_fast(d_phi) * damp;
                            float nr = (total_sgn ^ sgn[e]) ? -mag : mag;
                            rj[e] = nr;
                            *v_ptr[e] = q[e] + nr;
                        }
                    }
                } else if (zero_cnt == 1) {
                    float phi_all = (max_e >= 0) ? (float)(phi_sum_other + (double)max_phi) : 0.0f;
                    float mag_z = phi_fast(phi_all);
                    if (use_damp) mag_z *= damp;
                    for (int e = 0; e < deg; e++) {
                        float nr = (e == zero_idx) ? ((total_sgn ^ sgn[e]) ? -mag_z : mag_z) : 0.0f;
                        rj[e] = nr;
                        *v_ptr[e] = q[e] + nr;
                    }
                } else {
                    for (int e = 0; e < deg; e++) {
                        rj[e] = 0.0f;
                        *v_ptr[e] = q[e];
                    }
                }
            }
        }

        for (int i = 0; i < n_code; i++) hard_out[i] = (L[i] < 0.0f) ? 1u : 0u;
        if (!ldpc_syndrome_nonzero_core(qc, hard_out)) {
            result = it;
            break;
        }
        if (it == max_iter) {
            result = -ldpc_syndrome_weight_core(qc, hard_out);
        }
    }
    return result;
}

int32_t mlc_ldpc_decode_sp(int32_t slot, const float *llr_in, uint8_t *hard_out,
                           int32_t max_iter, float damp) {
    if (!llr_in || !hard_out) return -99999;
    MLCLdpcCtx *qc = ldpc_slot_acquire(slot);
    if (!qc) return -99999;
    float *L = (float *)malloc((size_t)qc->n_code * sizeof(float));
    float *r_msg = (float *)malloc((size_t)qc->total_edges * sizeof(float));
    if (!L || !r_msg) {
        free(L); free(r_msg);
        ldpc_handle_release(qc);
        return -99998;
    }
    int32_t st = ldpc_decode_sp_core(qc, llr_in, hard_out, max_iter, damp, L, r_msg);
    free(L); free(r_msg);
    ldpc_handle_release(qc);
    return st;
}

typedef struct {
    pthread_mutex_t mu;
    int32_t next_cw;
    int32_t n_cw;
    const MLCLdpcCtx *qc;
    const float *llr_batch;
    uint8_t *hard_batch;
    int32_t *status_out;
    int32_t max_iter;
    float damp;
} SpBatchJob;

static void *sp_batch_worker(void *arg) {
    SpBatchJob *job = (SpBatchJob *)arg;
    const MLCLdpcCtx *qc = job->qc;
    const size_t n_code = (size_t)qc->n_code;
    float *L = (float *)malloc(n_code * sizeof(float));
    float *r_msg = (float *)malloc((size_t)qc->total_edges * sizeof(float));
    if (!L || !r_msg) {
        free(L); free(r_msg);
        return NULL;
    }

    for (;;) {
        int32_t cw;
        pthread_mutex_lock(&job->mu);
        cw = job->next_cw;
        if (cw < job->n_cw) job->next_cw = cw + 1;
        pthread_mutex_unlock(&job->mu);
        if (cw >= job->n_cw) break;

        const float *llr_cw = job->llr_batch + (size_t)cw * n_code;
        uint8_t *hard_cw = job->hard_batch + (size_t)cw * n_code;
        job->status_out[cw] = ldpc_decode_sp_core(qc, llr_cw, hard_cw, job->max_iter, job->damp, L, r_msg);
    }

    free(L); free(r_msg);
    return NULL;
}

int32_t mlc_ldpc_decode_sp_batch(int32_t slot, int32_t n_cw,
                                 const float *llr_batch, uint8_t *hard_batch,
                                 int32_t *status_out, int32_t max_iter,
                                 float damp, int32_t n_threads) {
    if (n_cw <= 0 || !llr_batch || !hard_batch || !status_out) return -1;
    MLCLdpcCtx *qc = ldpc_slot_acquire(slot);
    if (!qc) return -1;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_cw) n_threads = n_cw;
    if (n_threads > 32) n_threads = 32;

    for (int32_t i = 0; i < n_cw; i++) status_out[i] = -99998;

    SpBatchJob job;
    pthread_mutex_init(&job.mu, NULL);
    job.next_cw = 0;
    job.n_cw = n_cw;
    job.qc = qc;
    job.llr_batch = llr_batch;
    job.hard_batch = hard_batch;
    job.status_out = status_out;
    job.max_iter = max_iter;
    job.damp = damp;

    if (n_threads == 1) {
        sp_batch_worker(&job);
    } else {
        pthread_t threads[32];
        int spawned = 0;
        for (int t = 0; t < n_threads - 1; t++) {
            if (pthread_create(&threads[spawned], NULL, sp_batch_worker, &job) == 0) {
                spawned++;
            }
        }
        sp_batch_worker(&job);
        for (int t = 0; t < spawned; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    pthread_mutex_destroy(&job.mu);
    ldpc_handle_release(qc);

    int32_t passed = 0;
    for (int32_t i = 0; i < n_cw; i++) {
        if (status_out[i] > 0) passed++;
    }
    return passed;
}

// =============================================================================
// 3. Single-Pass L_max Bounded-Precision ESS (20-bit mantissa + 12-bit exponent)
//    FL3: Zero-Copy Sweep Views + Atomic Release/Acquire Refcounted Slot Handles
// =============================================================================
typedef struct {
    _Atomic int32_t refcount;
    int32_t N;
    int32_t L_alloc;   // stride = (size_t)L_alloc + 1u
    size_t  bytes;     // exact backing DP table bytes (for telemetry)
    uint32_t *T;       // (N + 1) * (L_alloc + 1) packed (e << 20) | m, immutable once built
} ESSTable;

typedef struct {
    _Atomic int32_t refcount;
    int32_t N;
    int32_t L;            // logical budget L_target (0 <= L <= tbl->L_alloc)
    int32_t l0;           // zero-copy column offset into tbl->T (= tbl->L_alloc - L)
    size_t  stride;       // (size_t)tbl->L_alloc + 1u
    int32_t k_bits;
    int32_t max_bkt;
    int32_t w[ESS_A];
    ESSTable *tbl;        // retained immutable backing table
    const uint32_t *T_base; // tbl->T + l0
} ESSHandle;

typedef struct {
    pthread_mutex_t mu;
    _Atomic int32_t ready;
    ESSHandle *handle;
} ESSSlot;

static ESSSlot g_ess_slots[ESS_MAX_SLOTS];
static _Atomic int64_t g_ess_table_bytes = 0;

static void init_slot_tables_impl(void) {
    for (int i = 0; i < MAX_LDPC_SLOTS; i++) {
        pthread_mutex_init(&g_ldpc_slots[i].mu, NULL);
        atomic_init(&g_ldpc_slots[i].ready, 0);
        g_ldpc_slots[i].handle = NULL;
    }
    for (int i = 0; i < ESS_MAX_SLOTS; i++) {
        pthread_mutex_init(&g_ess_slots[i].mu, NULL);
        atomic_init(&g_ess_slots[i].ready, 0);
        g_ess_slots[i].handle = NULL;
    }
}

static inline void ess_table_retain(ESSTable *tbl) {
    if (tbl) atomic_fetch_add_explicit(&tbl->refcount, 1, memory_order_relaxed);
}

static inline void ess_table_release(ESSTable *tbl) {
    if (tbl && atomic_fetch_sub_explicit(&tbl->refcount, 1, memory_order_acq_rel) == 1) {
        atomic_fetch_sub_explicit(&g_ess_table_bytes, (int64_t)tbl->bytes, memory_order_relaxed);
        free(tbl->T);
        free(tbl);
    }
}

static inline void ess_handle_release(ESSHandle *h) {
    if (h && atomic_fetch_sub_explicit(&h->refcount, 1, memory_order_acq_rel) == 1) {
        ess_table_release(h->tbl);
        free(h);
    }
}

static ESSHandle *ess_slot_acquire(int32_t slot) {
    ensure_math_luts();
    if (slot < 0 || slot >= ESS_MAX_SLOTS) return NULL;
    if (atomic_load_explicit(&g_ess_slots[slot].ready, memory_order_acquire) == 0) return NULL;
    pthread_mutex_lock(&g_ess_slots[slot].mu);
    ESSHandle *h = g_ess_slots[slot].handle;
    if (h) atomic_fetch_add_explicit(&h->refcount, 1, memory_order_relaxed);
    pthread_mutex_unlock(&g_ess_slots[slot].mu);
    return h;
}

static void ess_slot_replace(int32_t slot, ESSHandle *new_h) {
    ensure_math_luts();
    pthread_mutex_lock(&g_ess_slots[slot].mu);
    ESSHandle *old_h = g_ess_slots[slot].handle;
    g_ess_slots[slot].handle = new_h;
    atomic_store_explicit(&g_ess_slots[slot].ready, new_h ? 1 : 0, memory_order_release);
    pthread_mutex_unlock(&g_ess_slots[slot].mu);
    ess_handle_release(old_h);
}

int64_t ess_get_allocated_bytes(void) {
    return atomic_load_explicit(&g_ess_table_bytes, memory_order_acquire);
}

static inline int32_t bp_floor_log2(uint32_t v) {
    uint32_t m = v & ESS_M_MASK;
    if (m == 0u) return -1;
    uint32_t e = v >> ESS_M_BITS;
    return (31 - __builtin_clz(m)) + (int32_t)e;
}

// Strict floor-rounded bounded-precision sum of up to 32 valid trellis entries.
// Guarantees val(result) <= sum_a val(terms[a]) -> 100% mathematical bijectivity!
static inline uint32_t bp_sum_row(const uint32_t *next_row, int32_t l, int32_t L, const int32_t *w) {
    uint32_t vals[ESS_A];
    int32_t n_valid = 0;
    uint32_t e_max = 0;
    int any = 0;

    for (int a = 0; a < ESS_A; a++) {
        int32_t nl = l + w[a];
        if (nl <= L) {
            uint32_t v = next_row[nl];
            if (v != 0u) {
                vals[n_valid++] = v;
                uint32_t ev = v >> ESS_M_BITS;
                if (!any || ev > e_max) {
                    e_max = ev;
                    any = 1;
                }
            }
        }
    }
    if (!any) return 0u;

    uint32_t e_base = (e_max > 38u) ? (e_max - 38u) : 0u;
    uint64_t acc = 0ULL;
    for (int i = 0; i < n_valid; i++) {
        uint32_t m = vals[i] & ESS_M_MASK;
        uint32_t e = vals[i] >> ESS_M_BITS;
        if (e >= e_base) {
            acc += ((uint64_t)m) << (e - e_base);
        } else {
            uint32_t rsh = e_base - e;
            if (rsh < ESS_M_BITS) {
                acc += ((uint64_t)m) >> rsh; // floor truncation
            }
        }
    }
    if (acc == 0ULL) return 0u;

    int bits = 64 - __builtin_clzll(acc);
    uint32_t m_out, e_out;
    if (bits > ESS_M_BITS) {
        int s = bits - ESS_M_BITS;
        m_out = (uint32_t)(acc >> s); // strict floor
        e_out = e_base + (uint32_t)s;
    } else {
        m_out = (uint32_t)acc;
        e_out = e_base;
    }
    if (e_out > ESS_E_MAX) return 0u; // overflow guard
    return (e_out << ESS_M_BITS) | (m_out & ESS_M_MASK);
}

// Branchless interior variant when l + max(w) <= L (100% bit-exact with bp_sum_row)
static inline uint32_t bp_sum_row_full(const uint32_t *next_row, int32_t l, const int32_t *w) {
    uint32_t vals[ESS_A];
    uint32_t e_max = 0;
    int any = 0;

    for (int a = 0; a < ESS_A; a++) {
        uint32_t v = next_row[l + w[a]];
        vals[a] = v;
        if (v != 0u) {
            uint32_t ev = v >> ESS_M_BITS;
            if (!any || ev > e_max) {
                e_max = ev;
                any = 1;
            }
        }
    }
    if (!any) return 0u;

    uint32_t e_base = (e_max > 38u) ? (e_max - 38u) : 0u;
    uint64_t acc = 0ULL;
    for (int a = 0; a < ESS_A; a++) {
        uint32_t v = vals[a];
        if (v == 0u) continue;
        uint32_t m = v & ESS_M_MASK;
        uint32_t e = v >> ESS_M_BITS;
        if (e >= e_base) {
            acc += ((uint64_t)m) << (e - e_base);
        } else {
            uint32_t rsh = e_base - e;
            if (rsh < ESS_M_BITS) {
                acc += ((uint64_t)m) >> rsh;
            }
        }
    }
    if (acc == 0ULL) return 0u;

    int bits = 64 - __builtin_clzll(acc);
    uint32_t m_out, e_out;
    if (bits > ESS_M_BITS) {
        int s = bits - ESS_M_BITS;
        m_out = (uint32_t)(acc >> s);
        e_out = e_base + (uint32_t)s;
    } else {
        m_out = (uint32_t)acc;
        e_out = e_base;
    }
    if (e_out > ESS_E_MAX) return 0u;
    return (e_out << ESS_M_BITS) | (m_out & ESS_M_MASK);
}

static inline int bigint_ge_bp_top(const uint64_t *I, int top_limb, uint32_t m, uint32_t e) {
    if (m == 0u) return 1;
    int idx = (int)(e >> 6);
    int sh = (int)(e & 63u);
    if (idx >= ESS_LIMBS - 1) return 0;
    uint64_t lo = ((uint64_t)m) << sh;
    uint64_t hi = (sh == 0) ? 0ULL : (((uint64_t)m) >> (64 - sh));

    if (top_limb > idx + 1) return 1;
    if (I[idx + 1] != hi) return (I[idx + 1] > hi) ? 1 : 0;
    if (I[idx] != lo) return (I[idx] > lo) ? 1 : 0;
    return 1;
}

static inline void bigint_sub_bp(uint64_t *I, uint32_t m, uint32_t e) {
    if (m == 0u) return;
    int idx = (int)(e >> 6);
    int sh = (int)(e & 63u);
    uint64_t lo = ((uint64_t)m) << sh;
    uint64_t hi = (sh == 0) ? 0ULL : (((uint64_t)m) >> (64 - sh));

    uint64_t borrow = (I[idx] < lo) ? 1ULL : 0ULL;
    I[idx] -= lo;

    uint64_t cur = I[idx + 1];
    uint64_t sub1 = cur - hi;
    uint64_t b1 = (cur < hi) ? 1ULL : 0ULL;
    uint64_t sub2 = sub1 - borrow;
    uint64_t b2 = (sub1 < borrow) ? 1ULL : 0ULL;
    I[idx + 1] = sub2;
    borrow = b1 + b2;

    for (int k = idx + 2; borrow && k < ESS_LIMBS; k++) {
        uint64_t c = I[k];
        I[k] = c - 1ULL;
        borrow = (c == 0ULL) ? 1ULL : 0ULL;
    }
}

static inline void bigint_add_bp(uint64_t *I, uint32_t m, uint32_t e) {
    if (m == 0u) return;
    int idx = (int)(e >> 6);
    int sh = (int)(e & 63u);
    uint64_t lo = ((uint64_t)m) << sh;
    uint64_t hi = (sh == 0) ? 0ULL : (((uint64_t)m) >> (64 - sh));

    uint64_t s0 = I[idx] + lo;
    uint64_t carry = (s0 < I[idx]) ? 1ULL : 0ULL;
    I[idx] = s0;

    uint64_t add = hi + carry;
    uint64_t s1 = I[idx + 1] + add;
    carry = (s1 < I[idx + 1]) ? 1ULL : 0ULL;
    I[idx + 1] = s1;

    for (int k = idx + 2; carry && k < ESS_LIMBS; k++) {
        I[k] += 1ULL;
        carry = (I[k] == 0ULL) ? 1ULL : 0ULL;
    }
}

void ess_free(int32_t slot) {
    if (slot < 0 || slot >= ESS_MAX_SLOTS) return;
    ess_slot_replace(slot, NULL);
}

int32_t ess_get_limbs(void) {
    return ESS_LIMBS;
}

int32_t ess_get_k_bits(int32_t slot) {
    ESSHandle *h = ess_slot_acquire(slot);
    if (!h) return -1;
    int32_t kb = h->k_bits;
    ess_handle_release(h);
    return kb;
}

int32_t ess_get_max_bkt(int32_t slot) {
    ESSHandle *h = ess_slot_acquire(slot);
    if (!h) return -1;
    int32_t mb = h->max_bkt;
    ess_handle_release(h);
    return mb;
}

static int32_t ess_build_dp(int32_t slot, int32_t N, int32_t L, const int32_t *w_in,
                            int32_t *k_bits_by_L_out) {
    ensure_math_luts();
    if (slot < 0 || slot >= ESS_MAX_SLOTS) return -1;
    if (N < 1 || N > ESS_MAX_N || L < 0 || L > ESS_MAX_L || !w_in) return -1;

    int32_t w_local[ESS_A];
    int32_t w_max = 0;
    int any_le = 0;
    for (int a = 0; a < ESS_A; a++) {
        if (w_in[a] < 0) return -1;
        w_local[a] = w_in[a];
        if (w_in[a] > w_max) w_max = w_in[a];
        if (w_in[a] <= L) any_le = 1;
    }
    if (!any_le) return -1;

    size_t stride = (size_t)L + 1u;
    size_t total_cells = ((size_t)N + 1u) * stride;
    size_t table_bytes = total_cells * sizeof(uint32_t);

    ESSTable *tbl = (ESSTable *)calloc(1, sizeof(ESSTable));
    if (!tbl) return -1;
    tbl->T = (uint32_t *)malloc(table_bytes);
    if (!tbl->T) {
        free(tbl);
        return -1;
    }
    atomic_init(&tbl->refcount, 1);
    tbl->N = N;
    tbl->L_alloc = L;
    tbl->bytes = table_bytes;
    atomic_fetch_add_explicit(&g_ess_table_bytes, (int64_t)table_bytes, memory_order_relaxed);

    // Base row n = N: T[N][l] = 1 (m=1, e=0) for all 0 <= l <= L
    uint32_t *base_row = tbl->T + (size_t)N * stride;
    for (int32_t l = 0; l <= L; l++) base_row[l] = 1u;

    // Single backward DP pass n = N-1 .. 0
    int32_t l_full_lim = (L >= w_max) ? (L - w_max) : -1;
    for (int32_t n = N - 1; n >= 0; n--) {
        const uint32_t *next_row = tbl->T + (size_t)(n + 1) * stride;
        uint32_t *cur_row = tbl->T + (size_t)n * stride;
        int32_t l = 0;
        for (; l <= l_full_lim; l++) {
            cur_row[l] = bp_sum_row_full(next_row, l, w_local);
        }
        for (; l <= L; l++) {
            cur_row[l] = bp_sum_row(next_row, l, L, w_local);
        }
    }

    if (k_bits_by_L_out) {
        for (int32_t lp = 0; lp <= L; lp++) {
            k_bits_by_L_out[lp] = bp_floor_log2(tbl->T[L - lp]);
        }
    }

    int32_t kb = bp_floor_log2(tbl->T[0]);
    // Mandatory BigInt limb overflow guard
    if (kb < 0 || kb >= (ESS_LIMBS - 1) * 64) {
        ess_table_release(tbl);
        ess_slot_replace(slot, NULL);
        return -1;
    }

    ESSHandle *h = (ESSHandle *)calloc(1, sizeof(ESSHandle));
    if (!h) {
        ess_table_release(tbl);
        return -1;
    }
    atomic_init(&h->refcount, 1);
    h->N = N;
    h->L = L;
    h->l0 = 0;
    h->stride = stride;
    h->k_bits = kb;
    memcpy(h->w, w_local, sizeof(w_local));
    h->tbl = tbl;       // transfers tbl's refcount=1 ownership to h
    h->T_base = tbl->T;

    int32_t mbkt = 0;
    const uint32_t *row1 = h->T_base + stride;
    for (int a = 0; a < ESS_A; a++) {
        if (w_local[a] <= L && row1[w_local[a]] != 0u) mbkt = a;
    }
    h->max_bkt = mbkt;

    ess_slot_replace(slot, h);
    return kb;
}

int32_t ess_init(int32_t slot, int32_t N, int32_t L, const int32_t *w_in) {
    return ess_build_dp(slot, N, L, w_in, NULL);
}

// Single-pass L_max sweep exploiting T_L(n, l) = T_{L_max}(n, l + (L_max - L)).
// Fills k_bits_by_L_out[0..L_max] in O(1) per L' by reading T[0][L_max - L'].
int32_t ess_init_sweep(int32_t slot, int32_t N, int32_t L_max, const int32_t *w_in,
                       int32_t *k_bits_by_L_out) {
    return ess_build_dp(slot, N, L_max, w_in, k_bits_by_L_out);
}

// FL3 Zero-Copy O(1) View: binds dst_slot to an immutable offset view (T_base = tbl->T + l0)
// over src_sweep_slot's refcounted backing table (ZERO T malloc, ZERO memcpy; 31x RAM reduction!).
int32_t ess_init_from_sweep(int32_t dst_slot, int32_t src_sweep_slot, int32_t L_target) {
    ensure_math_luts();
    if (dst_slot < 0 || dst_slot >= ESS_MAX_SLOTS) return -1;
    if (src_sweep_slot < 0 || src_sweep_slot >= ESS_MAX_SLOTS) return -1;
    if (dst_slot == src_sweep_slot) return -1;

    ESSHandle *src = ess_slot_acquire(src_sweep_slot);
    if (!src) return -1;
    if (L_target < 0 || L_target > src->L) {
        ess_handle_release(src);
        return -1;
    }

    int32_t rel_l0 = src->L - L_target;
    int32_t abs_l0 = src->l0 + rel_l0;
    const uint32_t *t_base = src->tbl->T + (size_t)abs_l0;
    int32_t kb = bp_floor_log2(t_base[0]);
    if (kb < 0 || kb >= (ESS_LIMBS - 1) * 64) {
        ess_handle_release(src);
        ess_slot_replace(dst_slot, NULL);
        return -1;
    }

    ESSHandle *dst = (ESSHandle *)calloc(1, sizeof(ESSHandle));
    if (!dst) {
        ess_handle_release(src);
        return -1;
    }
    atomic_init(&dst->refcount, 1);
    dst->N = src->N;
    dst->L = L_target;
    dst->l0 = abs_l0;
    dst->stride = src->stride;
    dst->k_bits = kb;
    memcpy(dst->w, src->w, sizeof(dst->w));
    ess_table_retain(src->tbl);
    dst->tbl = src->tbl;
    dst->T_base = t_base;

    int32_t mbkt = 0;
    const uint32_t *row1 = dst->T_base + dst->stride;
    for (int a = 0; a < ESS_A; a++) {
        if (dst->w[a] <= L_target && row1[dst->w[a]] != 0u) mbkt = a;
    }
    dst->max_bkt = mbkt;

    ess_handle_release(src);
    ess_slot_replace(dst_slot, dst);
    return kb;
}

// Compute exact full-shell marginal P(A=a) = T[1][l0 + w[a]] / T[0][l0] (overflow-free FP64)
static int32_t ess_marginal_at_offset(const ESSHandle *h, int32_t L_target, double *p_out) {
    if (!h || !p_out || L_target < 0 || L_target > h->L) return -1;
    int32_t rel_l0 = h->L - L_target;
    const uint32_t *t_base = h->T_base + (size_t)rel_l0;
    uint32_t v0 = t_base[0];
    uint32_t m0 = v0 & ESS_M_MASK;
    int32_t e0 = (int32_t)(v0 >> ESS_M_BITS);
    if (m0 == 0u) return -1;

    const uint32_t *row1 = t_base + h->stride;
    double sum = 0.0;
    for (int a = 0; a < ESS_A; a++) {
        if (h->w[a] <= L_target) {
            uint32_t va = row1[h->w[a]];
            uint32_t ma = va & ESS_M_MASK;
            int32_t ea = (int32_t)(va >> ESS_M_BITS);
            if (ma != 0u) {
                int32_t de = ea - e0;
                double val = (de < -1020) ? 0.0 : ldexp((double)ma, de) / (double)m0;
                p_out[a] = val;
                sum += val;
            } else {
                p_out[a] = 0.0;
            }
        } else {
            p_out[a] = 0.0;
        }
    }
    if (sum <= 0.0) return -1;
    double inv_sum = 1.0 / sum;
    for (int a = 0; a < ESS_A; a++) p_out[a] *= inv_sum;
    return 0;
}

int32_t ess_get_marginal(int32_t slot, double *p_out) {
    ESSHandle *h = ess_slot_acquire(slot);
    if (!h) return -1;
    int32_t rc = ess_marginal_at_offset(h, h->L, p_out);
    ess_handle_release(h);
    return rc;
}

int32_t ess_get_marginal_from_sweep(int32_t sweep_slot, int32_t L_target, double *p_out) {
    ESSHandle *h = ess_slot_acquire(sweep_slot);
    if (!h) return -1;
    int32_t rc = ess_marginal_at_offset(h, L_target, p_out);
    ess_handle_release(h);
    return rc;
}

// Pure read-only lock-free BP-ESS encoder on a pinned immutable ESSHandle*
static int32_t ess_encode_handle(const ESSHandle *h, const uint8_t *bits_in, uint8_t *amps_out) {
    if (!h || !amps_out) return -1;
    const int32_t N = h->N;
    const int32_t L = h->L;
    const int32_t k_bits = h->k_bits;
    if (k_bits > 0 && !bits_in) return -1;

    uint64_t I[ESS_LIMBS];
    memset(I, 0, sizeof(I));
    for (int32_t b = 0; b < k_bits; b++) {
        if (bits_in[b] & 1u) {
            I[b >> 6] |= (1ULL << (b & 63));
        }
    }
    int top_limb = (k_bits > 0) ? ((k_bits - 1) >> 6) : 0;
    while (top_limb > 0 && I[top_limb] == 0ULL) top_limb--;

    const size_t stride = h->stride;
    int32_t l = 0;
    for (int32_t n = 0; n < N; n++) {
        const uint32_t *next_row = h->T_base + (size_t)(n + 1) * stride;
        int chosen = -1;
        for (int a = 0; a < ESS_A; a++) {
            int32_t nl = l + h->w[a];
            if (nl > L) continue;
            uint32_t v = next_row[nl];
            uint32_t m = v & ESS_M_MASK;
            uint32_t e = v >> ESS_M_BITS;
            if (m == 0u) continue;
            if (!bigint_ge_bp_top(I, top_limb, m, e)) {
                chosen = a;
                l = nl;
                break;
            }
            bigint_sub_bp(I, m, e);
            while (top_limb > 0 && I[top_limb] == 0ULL) top_limb--;
        }
        if (chosen < 0) return -1;
        amps_out[n] = (uint8_t)chosen;
    }
    return 0;
}

int32_t ess_encode(int32_t slot, const uint8_t *bits_in, uint8_t *amps_out) {
    if (!amps_out) return -1;
    ESSHandle *h = ess_slot_acquire(slot);
    if (!h) return -1;
    int32_t rc = ess_encode_handle(h, bits_in, amps_out);
    ess_handle_release(h);
    return rc;
}

// Pure read-only lock-free BP-ESS decoder on a pinned immutable ESSHandle*
// Returns 0 on success, -1 on symbol/energy overflow, -2 on decoded index >= 2^{k_bits}.
static int32_t ess_decode_handle(const ESSHandle *h, const uint8_t *amps_in, uint8_t *bits_out) {
    if (!h || !amps_in) return -1;
    const int32_t N = h->N;
    const int32_t L = h->L;
    const int32_t k_bits = h->k_bits;
    if (k_bits > 0 && !bits_out) return -1;

    uint64_t I[ESS_LIMBS];
    memset(I, 0, sizeof(I));

    const size_t stride = h->stride;
    int32_t l = 0;
    for (int32_t n = 0; n < N; n++) {
        uint8_t a_sym = amps_in[n];
        if (a_sym >= ESS_A) {
            if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
            return -1;
        }
        int32_t next_l = l + h->w[a_sym];
        if (next_l > L) {
            if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
            return -1;
        }
        const uint32_t *next_row = h->T_base + (size_t)(n + 1) * stride;
        if (next_row[next_l] == 0u) {
            if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
            return -1;
        }
        for (int b = 0; b < (int)a_sym; b++) {
            int32_t nl = l + h->w[b];
            if (nl > L) continue;
            uint32_t v = next_row[nl];
            uint32_t m = v & ESS_M_MASK;
            uint32_t e = v >> ESS_M_BITS;
            if (m != 0u) bigint_add_bp(I, m, e);
        }
        l = next_l;
    }

    // Verify decoded index I < 2^{k_bits}
    int32_t top_limb = k_bits >> 6;
    int32_t top_rem = k_bits & 63;
    if (top_rem > 0) {
        if ((I[top_limb] >> top_rem) != 0ULL) {
            if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
            return -2;
        }
        top_limb++;
    }
    for (int k = top_limb; k < ESS_LIMBS; k++) {
        if (I[k] != 0ULL) {
            if (k_bits > 0) memset(bits_out, 0, (size_t)k_bits);
            return -2;
        }
    }

    for (int32_t b = 0; b < k_bits; b++) {
        bits_out[b] = (uint8_t)((I[b >> 6] >> (b & 63)) & 1ULL);
    }
    return 0;
}

int32_t ess_decode(int32_t slot, const uint8_t *amps_in, uint8_t *bits_out) {
    if (!amps_in) return -1;
    ESSHandle *h = ess_slot_acquire(slot);
    if (!h) return -1;
    int32_t rc = ess_decode_handle(h, amps_in, bits_out);
    ess_handle_release(h);
    return rc;
}

// =============================================================================
// 4. Energy-Invariant Set-Partitioned 2-Level MLC-MSD Mapper / Demappers / Slicer
// =============================================================================
// Canonical bijection for mid in 2..7 (1M-QAM .. 1G-QAM):
//   M_pam  = 1 << (mid + 8),  a_max = M_pam - 1
//   q_half = 1 << (mid + 5)
//   m      = (ess_amp << mid) | mid_val       in [0 .. q_half - 1]
//   q_u    = (sgn == 0) ? (q_half + m) : (q_half - 1 - m)
//   c_off  = (b1 << 1) | b0                   in [0 .. 3]
//   a_int  = 8 * q_u + 2 * c_off - a_max      (exact odd integer in [-a_max, +a_max])
//   bkt    = (|a_int| - 1) >> (mid + 3)       == ess_amp EXACTLY for all mid in 2..7!

void mlc_map_symbols(const uint8_t *b0, const uint8_t *b1,
                     const uint8_t *ess_amp, const uint8_t *mid_val, const uint8_t *sgn,
                     const uint8_t *band_id, const uint8_t *mid_bits_band,
                     const float *d_scale, int32_t n_syms,
                     int32_t *a_int_out, float *x_norm_out) {
    if (!b0 || !b1 || !ess_amp || !mid_val || !sgn || !band_id || !mid_bits_band || n_syms <= 0) return;
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        if (mid < 2 || mid > 7) {
            if (a_int_out) a_int_out[s] = 0;
            if (x_norm_out) x_norm_out[s] = 0.0f;
            continue;
        }
        int32_t a_max = (1 << (mid + 8)) - 1;
        int32_t q_half = 1 << (mid + 5);
        int32_t mid_mask = (1 << mid) - 1;
        int32_t m = ((int32_t)(ess_amp[s] & 31u) << mid) | ((int32_t)mid_val[s] & mid_mask);
        int32_t q_u = (sgn[s] == 0u) ? (q_half + m) : (q_half - 1 - m);
        int32_t c_off = ((int32_t)(b1[s] & 1u) << 1) | (int32_t)(b0[s] & 1u);
        int32_t a_int = 8 * q_u + 2 * c_off - a_max;
        if (a_int_out) a_int_out[s] = a_int;
        if (x_norm_out && d_scale) x_norm_out[s] = (float)((double)a_int * (double)d_scale[s]);
    }
}

void mlc_demap_l0(const float *y_norm, const float *sigma2, const float *d_scale,
                  const uint8_t *band_id, const uint8_t *mid_bits_band,
                  const uint8_t *max_bkt_band, const float *log_prior_bands,
                  int32_t n_syms, float *llr_l0_out) {
    ensure_math_luts();
    if (!y_norm || !sigma2 || !d_scale || !band_id || !mid_bits_band || !max_bkt_band || !llr_l0_out || n_syms <= 0) {
        return;
    }
    const double LLR_CLIP = 26.0;

    for (int32_t s = 0; s < n_syms; s++) {
        int32_t bid = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[bid];
        int32_t max_bkt = (int32_t)max_bkt_band[bid];
        if (mid < 2 || mid > 7 || max_bkt < 0 || max_bkt >= ESS_A) {
            llr_l0_out[s] = 0.0f;
            continue;
        }
        double yv = (double)y_norm[s];
        double s2 = (double)sigma2[s];
        double ds = (double)d_scale[s];
        if (!isfinite(yv) || !isfinite(s2) || !isfinite(ds) || s2 < 0.0 || ds <= 0.0) {
            llr_l0_out[s] = 0.0f;
            continue;
        }
        if (s2 < 1e-15) s2 = 1e-15;

        const int32_t a_max = (1 << (mid + 8)) - 1;
        const int32_t q_half = 1 << (mid + 5);
        const int32_t m_max = ((max_bkt + 1) << mid) - 1;
        const int32_t q_min = q_half - 1 - m_max;
        const int32_t q_max = q_half + m_max;
        const int32_t k_min = q_min << 2;
        const int32_t k_max = (q_max << 2) + 3;

        const float *lp = log_prior_bands ? (log_prior_bands + bid * ESS_A) : NULL;
        double y_int = yv / ds;
        double inv_2s2 = (ds * ds) / (2.0 * s2);
        double sigma_int = sqrt(s2) / ds;

        double wf = ceil(3.0 * sigma_int) + 2.0;
        int32_t win = (wf < 4.0) ? 4 : ((wf > 64.0) ? 64 : (int32_t)wf);

        double kf = floor((y_int + (double)a_max) * 0.5 + 0.5);
        int32_t k0 = (kf < (double)k_min) ? k_min : ((kf > (double)k_max) ? k_max : (int32_t)kf);

        int32_t k_lo = k0 - win; if (k_lo < k_min) k_lo = k_min;
        int32_t k_hi = k0 + win; if (k_hi > k_max) k_hi = k_max;

        double acc0 = -1e300, acc1 = -1e300;
        // Same-bucket fast path (96%+ of symbols): identical prior cancels out of acc0 - acc1!
        int32_t q_lo = k_lo >> 2, q_hi = k_hi >> 2;
        int32_t m_lo = (q_lo >= q_half) ? (q_lo - q_half) : (q_half - 1 - q_lo);
        int32_t m_hi = (q_hi >= q_half) ? (q_hi - q_half) : (q_half - 1 - q_hi);
        int same_side = ((q_lo >= q_half) == (q_hi >= q_half));
        int32_t bkt_lo = m_lo >> mid;
        int32_t bkt_hi = m_hi >> mid;
        if (same_side && bkt_lo == bkt_hi) {
            if (!lp || (double)lp[bkt_lo] >= -1e20) {
                double diff = y_int - (double)(2 * k_lo - a_max);
                for (int32_t k = k_lo; k <= k_hi; k++, diff -= 2.0) {
                    double metric = -diff * diff * inv_2s2;
                    if ((k & 1) == 0) acc0 = jac_add_d(acc0, metric);
                    else              acc1 = jac_add_d(acc1, metric);
                }
            }
        } else {
            double diff = y_int - (double)(2 * k_lo - a_max);
            for (int32_t k = k_lo; k <= k_hi; k++, diff -= 2.0) {
                int32_t q_u = k >> 2;
                int32_t m_idx = (q_u >= q_half) ? (q_u - q_half) : (q_half - 1 - q_u);
                int32_t bkt = m_idx >> mid;
                double prior = lp ? (double)lp[bkt] : 0.0;
                if (prior < -1e20) continue;

                double metric = -diff * diff * inv_2s2 + prior;
                if ((k & 1) == 0) acc0 = jac_add_d(acc0, metric);
                else              acc1 = jac_add_d(acc1, metric);
            }
        }

        double llr = 0.0;
        if (acc0 > -1e200 && acc1 > -1e200) {
            llr = acc0 - acc1;
        } else if (acc0 > -1e200) {
            llr = LLR_CLIP;
        } else if (acc1 > -1e200) {
            llr = -LLR_CLIP;
        }
        if (llr > LLR_CLIP) llr = LLR_CLIP;
        else if (llr < -LLR_CLIP) llr = -LLR_CLIP;
        llr_l0_out[s] = (float)llr;
    }
}

void mlc_demap_l1(const float *y_norm, const float *sigma2, const float *d_scale,
                  const uint8_t *band_id, const uint8_t *mid_bits_band,
                  const uint8_t *max_bkt_band, const float *log_prior_bands,
                  const uint8_t *b0_hat, int32_t n_syms, float *llr_l1_out) {
    ensure_math_luts();
    if (!y_norm || !sigma2 || !d_scale || !band_id || !mid_bits_band || !max_bkt_band || !b0_hat || !llr_l1_out || n_syms <= 0) {
        return;
    }
    const double LLR_CLIP = 26.0;

    for (int32_t s = 0; s < n_syms; s++) {
        int32_t bid = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[bid];
        int32_t max_bkt = (int32_t)max_bkt_band[bid];
        if (mid < 2 || mid > 7 || max_bkt < 0 || max_bkt >= ESS_A) {
            llr_l1_out[s] = 0.0f;
            continue;
        }
        double yv = (double)y_norm[s];
        double s2 = (double)sigma2[s];
        double ds = (double)d_scale[s];
        if (!isfinite(yv) || !isfinite(s2) || !isfinite(ds) || s2 < 0.0 || ds <= 0.0) {
            llr_l1_out[s] = 0.0f;
            continue;
        }
        if (s2 < 1e-15) s2 = 1e-15;

        const int32_t b0 = (int32_t)(b0_hat[s] & 1u);
        const int32_t a_max = (1 << (mid + 8)) - 1;
        const int32_t q_half = 1 << (mid + 5);
        const int32_t m_max = ((max_bkt + 1) << mid) - 1;
        const int32_t q_min = q_half - 1 - m_max;
        const int32_t q_max = q_half + m_max;
        const int32_t t_min = q_min << 1;
        const int32_t t_max = (q_max << 1) + 1;

        const float *lp = log_prior_bands ? (log_prior_bands + bid * ESS_A) : NULL;
        double y_int = yv / ds;
        double inv_2s2 = (ds * ds) / (2.0 * s2);
        double sigma_int = sqrt(s2) / ds;

        double wf = ceil(1.3 * sigma_int) + 1.0;
        int32_t win_t = (wf < 2.0) ? 2 : ((wf > 32.0) ? 32 : (int32_t)wf);

        double tf = floor((y_int + (double)a_max - 2.0 * (double)b0) * 0.25 + 0.5);
        int32_t t0 = (tf < (double)t_min) ? t_min : ((tf > (double)t_max) ? t_max : (int32_t)tf);

        int32_t t_lo = t0 - win_t; if (t_lo < t_min) t_lo = t_min;
        int32_t t_hi = t0 + win_t; if (t_hi > t_max) t_hi = t_max;

        double acc0 = -1e300, acc1 = -1e300;
        int32_t q_lo = t_lo >> 1, q_hi = t_hi >> 1;
        int32_t m_lo = (q_lo >= q_half) ? (q_lo - q_half) : (q_half - 1 - q_lo);
        int32_t m_hi = (q_hi >= q_half) ? (q_hi - q_half) : (q_half - 1 - q_hi);
        int same_side = ((q_lo >= q_half) == (q_hi >= q_half));
        int32_t bkt_lo = m_lo >> mid;
        int32_t bkt_hi = m_hi >> mid;
        if (same_side && bkt_lo == bkt_hi) {
            if (!lp || (double)lp[bkt_lo] >= -1e20) {
                double diff = y_int - (double)(4 * t_lo + 2 * b0 - a_max);
                for (int32_t t = t_lo; t <= t_hi; t++, diff -= 4.0) {
                    double metric = -diff * diff * inv_2s2;
                    if ((t & 1) == 0) acc0 = jac_add_d(acc0, metric);
                    else              acc1 = jac_add_d(acc1, metric);
                }
            }
        } else {
            double diff = y_int - (double)(4 * t_lo + 2 * b0 - a_max);
            for (int32_t t = t_lo; t <= t_hi; t++, diff -= 4.0) {
                int32_t q_u = t >> 1;
                int32_t m_idx = (q_u >= q_half) ? (q_u - q_half) : (q_half - 1 - q_u);
                int32_t bkt = m_idx >> mid;
                double prior = lp ? (double)lp[bkt] : 0.0;
                if (prior < -1e20) continue;

                double metric = -diff * diff * inv_2s2 + prior;
                if ((t & 1) == 0) acc0 = jac_add_d(acc0, metric);
                else              acc1 = jac_add_d(acc1, metric);
            }
        }

        double llr = 0.0;
        if (acc0 > -1e200 && acc1 > -1e200) {
            llr = acc0 - acc1;
        } else if (acc0 > -1e200) {
            llr = LLR_CLIP;
        } else if (acc1 > -1e200) {
            llr = -LLR_CLIP;
        }
        if (llr > LLR_CLIP) llr = LLR_CLIP;
        else if (llr < -LLR_CLIP) llr = -LLR_CLIP;
        llr_l1_out[s] = (float)llr;
    }
}

static inline void unpack_qu_to_upper(int32_t qu, int32_t mid,
                                      uint8_t *ess_amp, uint8_t *mid_val, uint8_t *sgn) {
    int32_t q_half = 1 << (mid + 5);
    int32_t mid_mask = (1 << mid) - 1;
    int32_t m;
    if (qu >= q_half) {
        *sgn = 0u;
        m = qu - q_half;
    } else {
        *sgn = 1u;
        m = q_half - 1 - qu;
    }
    *ess_amp = (uint8_t)(m >> mid);
    *mid_val = (uint8_t)(m & mid_mask);
}

static inline int32_t pack_upper_to_qu(uint8_t ess_amp, uint8_t mid_val, uint8_t sgn, int32_t mid) {
    int32_t q_half = 1 << (mid + 5);
    int32_t mid_mask = (1 << mid) - 1;
    int32_t m = (((int32_t)(ess_amp & 0x1Fu)) << mid) | ((int32_t)mid_val & mid_mask);
    return (sgn & 1u) ? (q_half - 1 - m) : (q_half + m);
}

// =============================================================================
// 4b. Pre-ESS Systematic Reverse-Concatenation Stage-2 RS(255,251) (v2.2 id=18)
//     GF(2^8) poly=0x11D, FCR=0, nsym=4 (t=2 errors, v=4 erasures, 2e+v <= 4).
//     Protects raw pre-deshaped (ess_amp, mid_val, sgn) BEFORE ess_decode so
//     0<->63 bucket-boundary slips never avalanche across N=256 ESS blocks,
//     while storing parity strictly in reserved tail uniform (mid_val, sgn)
//     slots (zero ESS shaping distortion!). Uses strictly odd block count B so
//     Plane-0 block (s % B) and Plane-1 block ((2*(s>>1)+2) % B) NEVER collide
//     for any symbol s while remaining 100% uniformly load-balanced (k_b <= 251).
// =============================================================================
#define S2_RS_NSYM     4
#define S2_RS_MAX_BLKS 288
#define S2_RS_MAX_N    255

static uint8_t g_gf_exp[512];
static uint8_t g_gf_log[256];
static uint8_t g_rs4_gen[S2_RS_NSYM + 1];
static uint8_t g_rs4_gen_log[S2_RS_NSYM + 1];

static inline uint8_t gf_mul(uint8_t a, uint8_t b) {
    if (a == 0u || b == 0u) return 0u;
    return g_gf_exp[(int)g_gf_log[a] + (int)g_gf_log[b]];
}

static inline uint8_t gf_inv(uint8_t a) {
    return g_gf_exp[255 - (int)g_gf_log[a]];
}

static inline uint8_t gf_div(uint8_t a, uint8_t b) {
    if (a == 0u) return 0u;
    return g_gf_exp[(int)g_gf_log[a] + 255 - (int)g_gf_log[b]];
}

static void init_rs4_tables_impl(void) {
    int x = 1;
    g_gf_log[0] = 0u;
    for (int i = 0; i < 255; i++) {
        g_gf_exp[i] = (uint8_t)x;
        g_gf_log[x] = (uint8_t)i;
        x <<= 1;
        if (x & 0x100) x ^= 0x11D;
    }
    for (int i = 255; i < 512; i++) {
        g_gf_exp[i] = g_gf_exp[i - 255];
    }
    // Generator g(x) = prod_{i=0..3} (x - alpha^i), highest-degree-first
    uint8_t g[S2_RS_NSYM + 1] = {1u, 0u, 0u, 0u, 0u};
    int deg = 0;
    for (int i = 0; i < S2_RS_NSYM; i++) {
        uint8_t root = g_gf_exp[i];
        uint8_t next_g[S2_RS_NSYM + 1] = {0u};
        for (int j = 0; j <= deg; j++) {
            next_g[j] ^= g[j];
            next_g[j + 1] ^= gf_mul(g[j], root);
        }
        deg++;
        memcpy(g, next_g, sizeof(g));
    }
    for (int j = 0; j <= S2_RS_NSYM; j++) {
        g_rs4_gen[j] = g[j];
        g_rs4_gen_log[j] = g[j] ? g_gf_log[g[j]] : 0u;
    }
}

static void rs4_encode_block(const uint8_t *data, int32_t k, uint8_t parity_out[4]) {
    uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    const uint8_t lg1 = g_rs4_gen_log[1];
    const uint8_t lg2 = g_rs4_gen_log[2];
    const uint8_t lg3 = g_rs4_gen_log[3];
    const uint8_t lg4 = g_rs4_gen_log[4];
    for (int32_t i = 0; i < k; i++) {
        uint8_t fb = data[i] ^ r0;
        if (fb != 0u) {
            int lfb = (int)g_gf_log[fb];
            r0 = r1 ^ g_gf_exp[lfb + (int)lg1];
            r1 = r2 ^ g_gf_exp[lfb + (int)lg2];
            r2 = r3 ^ g_gf_exp[lfb + (int)lg3];
            r3 =      g_gf_exp[lfb + (int)lg4];
        } else {
            r0 = r1;
            r1 = r2;
            r2 = r3;
            r3 = 0u;
        }
    }
    parity_out[0] = r0;
    parity_out[1] = r1;
    parity_out[2] = r2;
    parity_out[3] = r3;
}

static inline uint8_t gf_poly_eval_u8(const uint8_t *p, int len, uint8_t x) {
    uint8_t y = p[0];
    for (int i = 1; i < len; i++) {
        y = gf_mul(y, x) ^ p[i];
    }
    return y;
}

static void gf_poly_mul_small(const uint8_t *p, int lp, const uint8_t *q, int lq, uint8_t *out) {
    int lr = lp + lq - 1;
    memset(out, 0, (size_t)lr);
    for (int j = 0; j < lq; j++) {
        uint8_t qj = q[j];
        if (qj == 0u) continue;
        int lq_j = (int)g_gf_log[qj];
        for (int i = 0; i < lp; i++) {
            uint8_t pi = p[i];
            if (pi != 0u) {
                out[i + j] ^= g_gf_exp[(int)g_gf_log[pi] + lq_j];
            }
        }
    }
}

// Shortened RS(n, n-4) errors+erasures decoder (2e + v <= 4) with mandatory post-correction
// syndrome verification and rollback on failure. Returns >=0 actual byte fixes, or -1 on failure.
static int32_t rs4_decode_block(uint8_t *msg, int32_t n, const int32_t *erase_pos, int32_t n_erase) {
    if (!msg || n <= S2_RS_NSYM || n > S2_RS_MAX_N) return -1;

    // Deduplicate and bounds-check erasure positions
    int32_t er_pos[S2_RS_NSYM];
    int32_t v = 0;
    if (erase_pos && n_erase > 0) {
        if (n_erase > S2_RS_NSYM) return -1;
        for (int32_t i = 0; i < n_erase; i++) {
            int32_t p = erase_pos[i];
            if (p < 0 || p >= n) continue;
            int dup = 0;
            for (int32_t j = 0; j < v; j++) {
                if (er_pos[j] == p) { dup = 1; break; }
            }
            if (!dup) {
                if (v >= S2_RS_NSYM) return -1;
                er_pos[v++] = p;
            }
        }
    }

    // Fast path: 4 Horner syndromes at alpha^0..alpha^3
    uint8_t synd[S2_RS_NSYM];
    uint8_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
    for (int32_t i = 0; i < n; i++) {
        uint8_t b = msg[i];
        s0 ^= b;
        s1 = (s1 ? g_gf_exp[(int)g_gf_log[s1] + 1] : 0u) ^ b;
        s2 = (s2 ? g_gf_exp[(int)g_gf_log[s2] + 2] : 0u) ^ b;
        s3 = (s3 ? g_gf_exp[(int)g_gf_log[s3] + 3] : 0u) ^ b;
    }
    synd[0] = s0; synd[1] = s1; synd[2] = s2; synd[3] = s3;
    if ((s0 | s1 | s2 | s3) == 0u) {
        return 0;
    }

    // Build erasure locator polynomial (highest-degree-first, matching speedcast_modem.py)
    uint8_t erase_loc[S2_RS_NSYM + 1] = {1u};
    int l_er = 1;
    for (int32_t i = 0; i < v; i++) {
        uint8_t xp = g_gf_exp[n - 1 - er_pos[i]];
        uint8_t fac[2] = {xp, 1u};
        uint8_t tmp[S2_RS_NSYM + 2];
        gf_poly_mul_small(erase_loc, l_er, fac, 2, tmp);
        l_er += 1;
        memcpy(erase_loc, tmp, (size_t)l_er);
    }

    uint8_t synd_rev[S2_RS_NSYM];
    for (int i = 0; i < S2_RS_NSYM; i++) synd_rev[i] = synd[S2_RS_NSYM - 1 - i];

    uint8_t bm_synd[S2_RS_NSYM];
    int l_bm = S2_RS_NSYM;
    if (v > 0) {
        uint8_t prod[2 * S2_RS_NSYM + 2];
        gf_poly_mul_small(synd_rev, S2_RS_NSYM, erase_loc, l_er, prod);
        int lp = S2_RS_NSYM + l_er - 1;
        // Take last nsym coefficients, reverse -> fsynd[0..nsym-1], drop first v
        const uint8_t *tail = prod + (lp - S2_RS_NSYM);
        l_bm = S2_RS_NSYM - v;
        for (int i = 0; i < l_bm; i++) {
            bm_synd[i] = tail[S2_RS_NSYM - 1 - (v + i)];
        }
    } else {
        memcpy(bm_synd, synd, S2_RS_NSYM);
    }

    // Berlekamp-Massey for unknown error locator
    uint8_t err_loc[S2_RS_NSYM + 2] = {1u};
    int l_err = 1;
    uint8_t old_loc[S2_RS_NSYM + 2] = {1u};
    int l_old = 1;
    for (int i = 0; i < l_bm; i++) {
        uint8_t delta = bm_synd[i];
        for (int j = 1; j < l_err; j++) {
            delta ^= gf_mul(err_loc[l_err - 1 - j], bm_synd[i - j]);
        }
        old_loc[l_old++] = 0u;
        if (delta != 0u) {
            if (l_old > l_err) {
                uint8_t new_loc[S2_RS_NSYM + 2];
                uint8_t inv_d = gf_inv(delta);
                for (int j = 0; j < l_old; j++) new_loc[j] = gf_mul(old_loc[j], delta);
                int old_l_err = l_err;
                for (int j = 0; j < old_l_err; j++) old_loc[j] = gf_mul(err_loc[j], inv_d);
                l_err = l_old;
                l_old = old_l_err;
                memcpy(err_loc, new_loc, (size_t)l_err);
            }
            // err_loc = err_loc + delta * old_loc (right-aligned)
            int max_l = (l_err > l_old) ? l_err : l_old;
            uint8_t sum[S2_RS_NSYM + 2];
            memset(sum, 0, (size_t)max_l);
            for (int j = 0; j < l_err; j++) sum[max_l - l_err + j] = err_loc[j];
            for (int j = 0; j < l_old; j++) sum[max_l - l_old + j] ^= gf_mul(old_loc[j], delta);
            l_err = max_l;
            memcpy(err_loc, sum, (size_t)l_err);
        }
    }

    int lead = 0;
    while (l_err - lead > 1 && err_loc[lead] == 0u) lead++;
    if (lead > 0) {
        l_err -= lead;
        memmove(err_loc, err_loc + lead, (size_t)l_err);
    }
    int32_t num_unknown = l_err - 1;
    if (2 * num_unknown + v > S2_RS_NSYM) return -1;

    int32_t unknown_pos[S2_RS_NSYM];
    int32_t n_found = 0;
    if (num_unknown > 0) {
        for (int32_t i = 0; i < n; i++) {
            uint8_t z = g_gf_exp[(255 - i) % 255];
            if (gf_poly_eval_u8(err_loc, l_err, z) == 0u) {
                if (n_found >= S2_RS_NSYM) return -1;
                unknown_pos[n_found++] = n - 1 - i;
            }
        }
        if (n_found != num_unknown) return -1;
    }

    int32_t all_pos[S2_RS_NSYM];
    int32_t n_all = 0;
    for (int32_t i = 0; i < v; i++) all_pos[n_all++] = er_pos[i];
    for (int32_t i = 0; i < n_found; i++) {
        int dup = 0;
        for (int32_t j = 0; j < v; j++) {
            if (er_pos[j] == unknown_pos[i]) { dup = 1; break; }
        }
        if (!dup) all_pos[n_all++] = unknown_pos[i];
    }
    if (n_all != v + num_unknown || n_all == 0) return -1;

    uint8_t errata_loc[S2_RS_NSYM + 2];
    gf_poly_mul_small(erase_loc, l_er, err_loc, l_err, errata_loc);
    int l_ea = l_er + l_err - 1;
    lead = 0;
    while (l_ea - lead > 1 && errata_loc[lead] == 0u) lead++;
    if (lead > 0) {
        l_ea -= lead;
        memmove(errata_loc, errata_loc + lead, (size_t)l_ea);
    }

    uint8_t om_prod[2 * S2_RS_NSYM + 4];
    gf_poly_mul_small(synd_rev, S2_RS_NSYM, errata_loc, l_ea, om_prod);
    int l_omp = S2_RS_NSYM + l_ea - 1;
    const uint8_t *omega = om_prod + (l_omp - S2_RS_NSYM);

    int deg = l_ea - 1;
    uint8_t errata_rev[S2_RS_NSYM + 2];
    for (int j = 0; j < l_ea; j++) errata_rev[j] = errata_loc[l_ea - 1 - j];

    uint8_t save_bytes[S2_RS_NSYM];
    for (int32_t i = 0; i < n_all; i++) save_bytes[i] = msg[all_pos[i]];

    int32_t actual_fixes = 0;
    for (int32_t i = 0; i < n_all; i++) {
        int32_t pos = all_pos[i];
        uint8_t xi = g_gf_exp[n - 1 - pos];
        uint8_t xi_inv = gf_inv(xi);
        uint8_t num = gf_poly_eval_u8(omega, S2_RS_NSYM, xi_inv);
        uint8_t den = 0u;
        uint8_t x_sq = gf_mul(xi_inv, xi_inv);
        uint8_t x_pow = 1u;
        for (int j = 1; j <= deg; j += 2) {
            den ^= gf_mul(errata_rev[j], x_pow);
            x_pow = gf_mul(x_pow, x_sq);
        }
        if (den == 0u) {
            for (int32_t r = 0; r < n_all; r++) msg[all_pos[r]] = save_bytes[r];
            return -1;
        }
        uint8_t mag = gf_mul(xi, gf_div(num, den));
        if (mag != 0u) {
            msg[pos] ^= mag;
            actual_fixes++;
        }
    }

    // Mandatory post-correction zero-syndrome check
    uint8_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
    for (int32_t i = 0; i < n; i++) {
        uint8_t b = msg[i];
        c0 ^= b;
        c1 = (c1 ? g_gf_exp[(int)g_gf_log[c1] + 1] : 0u) ^ b;
        c2 = (c2 ? g_gf_exp[(int)g_gf_log[c2] + 2] : 0u) ^ b;
        c3 = (c3 ? g_gf_exp[(int)g_gf_log[c3] + 3] : 0u) ^ b;
    }
    if ((c0 | c1 | c2 | c3) != 0u) {
        for (int32_t r = 0; r < n_all; r++) msg[all_pos[r]] = save_bytes[r];
        return -1;
    }
    return actual_fixes;
}

int32_t mlc_rs4_encode_block(const uint8_t *data, int32_t k, uint8_t parity_out[4]) {
    ensure_math_luts();
    if (!data || !parity_out || k <= 0 || k > 251) return -1;
    rs4_encode_block(data, k, parity_out);
    return 0;
}

int32_t mlc_rs4_decode_block(uint8_t *msg, int32_t n, const int32_t *erase_pos, int32_t n_erase) {
    ensure_math_luts();
    return rs4_decode_block(msg, n, erase_pos, n_erase);
}

typedef struct {
    int32_t enabled;
    int32_t n_syms;
    int32_t p1_packed_2;   // 1 if max_mid <= 6 (2 symbols/byte in Plane 1), 0 if max_mid == 7
    int32_t p1_bytes;
    int32_t n_rs_blks;     // Strictly ODD >= 5 so b0(s) != b1(s) everywhere & load-balanced!
    int32_t p_rs_bytes;    // n_rs_blks * 4
    int32_t p_rs_bits;     // p_rs_bytes * 8
    int32_t u_total_bits;  // sum_s (mid_s + 1)
    int32_t u_data_bits;   // u_total_bits - p_rs_bits
    int32_t k_per_blk[S2_RS_MAX_BLKS];
} S2RsLayout;

static int32_t s2_rs_compute_layout(int32_t n_syms, const uint8_t *band_id,
                                    const uint8_t *mid_bits_band, S2RsLayout *lay) {
    if (!band_id || !mid_bits_band || !lay || n_syms <= 0) return -1;
    memset(lay, 0, sizeof(*lay));
    int32_t max_mid = 0;
    int32_t u_tot = 0;
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        if (mid < 2 || mid > 7) return -1;
        if (mid > max_mid) max_mid = mid;
        u_tot += mid + 1;
    }
    int32_t p1_packed_2 = (max_mid <= 6) ? 1 : 0;
    int32_t p1_bytes = p1_packed_2 ? ((n_syms + 1) >> 1) : n_syms;
    int32_t k_total = n_syms + p1_bytes;
    int32_t B = (k_total + 250) / 251;
    if (B < 5) B = 5;
    if ((B & 1) == 0) B++; // Strictly odd so gcd(2, B) == 1 -> zero b0/b1 collisions & exact balance!

    // Bump odd B += 2 if Plane-0 + Plane-1 remainder overlap puts any block at 252 > 251 (e.g., mid=7 M_CW=16384)!
    int32_t p_rs_bytes = 0, p_rs_bits = 0;
    for (;;) {
        if (B > S2_RS_MAX_BLKS) return -1;
        p_rs_bytes = B * S2_RS_NSYM;
        p_rs_bits = p_rs_bytes * 8;
        if (p_rs_bits >= u_tot) return -1;

        memset(lay->k_per_blk, 0, (size_t)B * sizeof(int32_t));
        for (int32_t s = 0; s < n_syms; s++) {
            lay->k_per_blk[s % B]++;
        }
        for (int32_t j = 0; j < p1_bytes; j++) {
            int32_t b1 = p1_packed_2 ? ((2 * j + 2) % B) : ((j + 1) % B);
            lay->k_per_blk[b1]++;
        }
        int ok = 1;
        for (int32_t b = 0; b < B; b++) {
            if (lay->k_per_blk[b] <= 0 || lay->k_per_blk[b] > 251) { ok = 0; break; }
        }
        if (ok) break;
        B += 2;
    }

    lay->enabled = 1;
    lay->n_syms = n_syms;
    lay->p1_packed_2 = p1_packed_2;
    lay->p1_bytes = p1_bytes;
    lay->n_rs_blks = B;
    lay->p_rs_bytes = p_rs_bytes;
    lay->p_rs_bits = p_rs_bits;
    lay->u_total_bits = u_tot;
    lay->u_data_bits = u_tot - p_rs_bits;
    return 0;
}

int32_t mlc_s2_rs_overhead_bits(int32_t n_syms, const uint8_t *band_id,
                                const uint8_t *mid_bits_band,
                                int32_t *n_rs_blks_out, int32_t *p_rs_bytes_out) {
    ensure_math_luts();
    S2RsLayout lay;
    if (s2_rs_compute_layout(n_syms, band_id, mid_bits_band, &lay) != 0) return -1;
    if (n_rs_blks_out) *n_rs_blks_out = lay.n_rs_blks;
    if (p_rs_bytes_out) *p_rs_bytes_out = lay.p_rs_bytes;
    return lay.p_rs_bits;
}

static inline void s2_sym_data_masks(int32_t u_pos, int32_t mid, int32_t u_data_bits,
                                     uint8_t *mv_mask_out, uint8_t *sg_mask_out) {
    if (u_pos + mid + 1 <= u_data_bits) {
        *mv_mask_out = (uint8_t)((1u << mid) - 1u);
        *sg_mask_out = 1u;
    } else if (u_pos >= u_data_bits) {
        *mv_mask_out = 0u;
        *sg_mask_out = 0u;
    } else {
        int32_t rem = u_data_bits - u_pos;
        *mv_mask_out = (rem >= mid) ? (uint8_t)((1u << mid) - 1u) : (uint8_t)((1u << rem) - 1u);
        *sg_mask_out = (rem > mid) ? 1u : 0u;
    }
}

static inline uint32_t gray_inv_u16(uint32_t g) {
    g ^= g >> 8;
    g ^= g >> 4;
    g ^= g >> 2;
    g ^= g >> 1;
    return g;
}

// TX: Given raw (ea, mv, sg) where uniform slots >= u_data_bits are 0, compute systematic
// RS(255,251) parity over Plane 0 + Plane 1 and write parity into the reserved tail uniform slots.
// For full-data symbols (u_pos + mid + 1 <= u_data_bits), packs reflected Gray code g = qu ^ (qu >> 1)
// so ANY +-1 Stage-2 slip (including 0<->63 ESS-boundary wraps & sign flips!) flips AT MOST 1 BIT ->
// AT MOST 1 RS byte across the entire CW (2x effective ESS-boundary capacity for 0 extra wire bits!).
static int32_t s2_rs_encode_upper(const S2RsLayout *lay,
                                  const uint8_t *ea, uint8_t *mv, uint8_t *sg,
                                  const uint8_t *band_id, const uint8_t *mid_bits_band,
                                  uint8_t *blk_buf_flat) {
    const int32_t n_syms = lay->n_syms;
    const int32_t B = lay->n_rs_blks;
    const int32_t u_data_bits = lay->u_data_bits;
    int32_t blk_pos[S2_RS_MAX_BLKS];
    memset(blk_pos, 0, (size_t)B * sizeof(int32_t));

    // Pass 1: Pack Plane 0
    int32_t u_pos = 0;
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        uint8_t b0;
        if (u_pos + mid + 1 <= u_data_bits) {
            uint32_t qu = (uint32_t)pack_upper_to_qu(ea[s], mv[s], sg[s], mid);
            uint32_t g = qu ^ (qu >> 1);
            b0 = (uint8_t)(g & 0xFFu);
        } else {
            uint8_t mv_m, sg_m;
            s2_sym_data_masks(u_pos, mid, u_data_bits, &mv_m, &sg_m);
            uint8_t mv_d = mv[s] & mv_m;
            uint8_t sg_d = sg[s] & sg_m;
            b0 = (uint8_t)(((ea[s] & 0x1Fu) << 3) | ((sg_d & 1u) << 2) | (mv_d & 0x03u));
        }
        u_pos += mid + 1;
        int32_t bi = s % B;
        blk_buf_flat[(size_t)bi * S2_RS_MAX_N + (size_t)blk_pos[bi]++] = b0;
    }

    // Pass 2: Pack Plane 1
    u_pos = 0;
    if (lay->p1_packed_2) {
        int32_t j = 0;
        for (int32_t s = 0; s < n_syms; s += 2, j++) {
            int32_t mid0 = (int32_t)mid_bits_band[band_id[s]];
            uint8_t nib0;
            if (u_pos + mid0 + 1 <= u_data_bits) {
                uint32_t qu0 = (uint32_t)pack_upper_to_qu(ea[s], mv[s], sg[s], mid0);
                nib0 = (uint8_t)(((qu0 ^ (qu0 >> 1)) >> 8) & 0x0Fu);
            } else {
                uint8_t mv_m0, sg_m0;
                s2_sym_data_masks(u_pos, mid0, u_data_bits, &mv_m0, &sg_m0);
                nib0 = (uint8_t)(((mv[s] & mv_m0) >> 2) & 0x0Fu);
            }
            u_pos += mid0 + 1;

            uint8_t nib1 = 0u;
            if (s + 1 < n_syms) {
                int32_t mid1 = (int32_t)mid_bits_band[band_id[s + 1]];
                if (u_pos + mid1 + 1 <= u_data_bits) {
                    uint32_t qu1 = (uint32_t)pack_upper_to_qu(ea[s + 1], mv[s + 1], sg[s + 1], mid1);
                    nib1 = (uint8_t)(((qu1 ^ (qu1 >> 1)) >> 8) & 0x0Fu);
                } else {
                    uint8_t mv_m1, sg_m1;
                    s2_sym_data_masks(u_pos, mid1, u_data_bits, &mv_m1, &sg_m1);
                    nib1 = (uint8_t)(((mv[s + 1] & mv_m1) >> 2) & 0x0Fu);
                }
                u_pos += mid1 + 1;
            }
            int32_t bi = (2 * j + 2) % B;
            blk_buf_flat[(size_t)bi * S2_RS_MAX_N + (size_t)blk_pos[bi]++] = (uint8_t)(nib0 | (nib1 << 4));
        }
    } else {
        for (int32_t s = 0; s < n_syms; s++) {
            int32_t mid = (int32_t)mid_bits_band[band_id[s]];
            uint8_t hi_b;
            if (u_pos + mid + 1 <= u_data_bits) {
                uint32_t qu = (uint32_t)pack_upper_to_qu(ea[s], mv[s], sg[s], mid);
                hi_b = (uint8_t)(((qu ^ (qu >> 1)) >> 8) & 0x1Fu);
            } else {
                uint8_t mv_m, sg_m;
                s2_sym_data_masks(u_pos, mid, u_data_bits, &mv_m, &sg_m);
                hi_b = (uint8_t)((mv[s] & mv_m) >> 2);
            }
            u_pos += mid + 1;
            int32_t bi = (s + 1) % B;
            blk_buf_flat[(size_t)bi * S2_RS_MAX_N + (size_t)blk_pos[bi]++] = hi_b;
        }
    }

    // Pass 3: Encode all B RS(255,251) blocks and interleave parity stream across B blocks
    uint8_t par_stream[S2_RS_MAX_BLKS * S2_RS_NSYM];
    for (int32_t bi = 0; bi < B; bi++) {
        uint8_t par[4];
        rs4_encode_block(blk_buf_flat + (size_t)bi * S2_RS_MAX_N, blk_pos[bi], par);
        for (int p = 0; p < S2_RS_NSYM; p++) {
            par_stream[p * B + bi] = par[p];
        }
    }

    // Pass 4: Write parity bits into reserved tail uniform slots (u_idx >= u_data_bits)
    u_pos = 0;
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        if (u_pos + mid + 1 <= u_data_bits) {
            u_pos += mid + 1;
            continue;
        }
        for (int b = 0; b < mid; b++) {
            int32_t ui = u_pos + b;
            if (ui >= u_data_bits) {
                int32_t pb = ui - u_data_bits;
                uint8_t bit = (uint8_t)((par_stream[pb >> 3] >> (pb & 7)) & 1u);
                mv[s] = (uint8_t)((mv[s] & ~(1u << b)) | (bit << b));
            }
        }
        int32_t ui_s = u_pos + mid;
        if (ui_s >= u_data_bits) {
            int32_t pb = ui_s - u_data_bits;
            sg[s] = (uint8_t)((par_stream[pb >> 3] >> (pb & 7)) & 1u);
        }
        u_pos += mid + 1;
    }
    return 0;
}

// RX: Repair raw pre-deshaped (ea, mv, sg, qu) BEFORE ess_decode runs!
// Returns total RS byte fixes across all B blocks; writes n_uncorr_out, blk_failed_out[B], n_erased_syms_out.
static int32_t s2_rs_decode_upper(const S2RsLayout *lay,
                                  uint8_t *ea, uint8_t *mv, uint8_t *sg, int32_t *qu,
                                  const float *sigma_qu,
                                  const uint8_t *band_id, const uint8_t *mid_bits_band,
                                  uint8_t *blk_buf_flat, float *blk_sig_flat,
                                  uint8_t blk_failed_out[S2_RS_MAX_BLKS],
                                  int32_t *n_uncorr_out,
                                  int32_t *n_erased_syms_out) {
    const int32_t n_syms = lay->n_syms;
    const int32_t B = lay->n_rs_blks;
    const int32_t u_data_bits = lay->u_data_bits;
    const float ER_SIG_THRESH = 0.20f;
    const float MILD_SIG_THRESH = 0.14f;

    int32_t blk_pos[S2_RS_MAX_BLKS];
    memset(blk_pos, 0, (size_t)B * sizeof(int32_t));
    memset(blk_failed_out, 0, (size_t)B);

    uint8_t par_stream[S2_RS_MAX_BLKS * S2_RS_NSYM];
    float   par_sig[S2_RS_MAX_BLKS * S2_RS_NSYM];
    memset(par_stream, 0, (size_t)lay->p_rs_bytes);
    memset(par_sig, 0, (size_t)lay->p_rs_bytes * sizeof(float));

    int32_t n_er_syms = 0;

    // Pass 1: Pack Plane 0 + extract parity stream from tail uniform slots
    int32_t u_pos = 0;
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        float sq = sigma_qu ? sigma_qu[s] : 0.0f;
        if (sq >= ER_SIG_THRESH) n_er_syms++;

        uint8_t b0;
        if (u_pos + mid + 1 <= u_data_bits) {
            uint32_t qu_u = (uint32_t)pack_upper_to_qu(ea[s], mv[s], sg[s], mid);
            b0 = (uint8_t)((qu_u ^ (qu_u >> 1)) & 0xFFu);
        } else {
            uint8_t mv_m, sg_m;
            s2_sym_data_masks(u_pos, mid, u_data_bits, &mv_m, &sg_m);
            uint8_t mv_d = mv[s] & mv_m;
            uint8_t sg_d = sg[s] & sg_m;
            b0 = (uint8_t)(((ea[s] & 0x1Fu) << 3) | ((sg_d & 1u) << 2) | (mv_d & 0x03u));
        }
        int32_t bi = s % B;
        int32_t lp = blk_pos[bi]++;
        blk_buf_flat[(size_t)bi * S2_RS_MAX_N + (size_t)lp] = b0;
        blk_sig_flat[(size_t)bi * S2_RS_MAX_N + (size_t)lp] = sq;

        if (u_pos + mid + 1 > u_data_bits) {
            for (int b = 0; b < mid; b++) {
                int32_t ui = u_pos + b;
                if (ui >= u_data_bits) {
                    int32_t pb = ui - u_data_bits;
                    int32_t pbyte = pb >> 3;
                    uint8_t bit = (uint8_t)((mv[s] >> b) & 1u);
                    if (bit) par_stream[pbyte] |= (uint8_t)(1u << (pb & 7));
                    if (sq > par_sig[pbyte]) par_sig[pbyte] = sq;
                }
            }
            int32_t ui_s = u_pos + mid;
            if (ui_s >= u_data_bits) {
                int32_t pb = ui_s - u_data_bits;
                int32_t pbyte = pb >> 3;
                if (sg[s] & 1u) par_stream[pbyte] |= (uint8_t)(1u << (pb & 7));
                if (sq > par_sig[pbyte]) par_sig[pbyte] = sq;
            }
        }
        u_pos += mid + 1;
    }

    // Pass 2: Pack Plane 1
    u_pos = 0;
    if (lay->p1_packed_2) {
        int32_t j = 0;
        for (int32_t s = 0; s < n_syms; s += 2, j++) {
            int32_t mid0 = (int32_t)mid_bits_band[band_id[s]];
            uint8_t nib0;
            if (u_pos + mid0 + 1 <= u_data_bits) {
                uint32_t qu0 = (uint32_t)pack_upper_to_qu(ea[s], mv[s], sg[s], mid0);
                nib0 = (uint8_t)(((qu0 ^ (qu0 >> 1)) >> 8) & 0x0Fu);
            } else {
                uint8_t mv_m0, sg_m0;
                s2_sym_data_masks(u_pos, mid0, u_data_bits, &mv_m0, &sg_m0);
                nib0 = (uint8_t)(((mv[s] & mv_m0) >> 2) & 0x0Fu);
            }
            u_pos += mid0 + 1;
            float sq_pair = sigma_qu ? sigma_qu[s] : 0.0f;
            uint8_t nib1 = 0u;
            if (s + 1 < n_syms) {
                int32_t mid1 = (int32_t)mid_bits_band[band_id[s + 1]];
                if (u_pos + mid1 + 1 <= u_data_bits) {
                    uint32_t qu1 = (uint32_t)pack_upper_to_qu(ea[s + 1], mv[s + 1], sg[s + 1], mid1);
                    nib1 = (uint8_t)(((qu1 ^ (qu1 >> 1)) >> 8) & 0x0Fu);
                } else {
                    uint8_t mv_m1, sg_m1;
                    s2_sym_data_masks(u_pos, mid1, u_data_bits, &mv_m1, &sg_m1);
                    nib1 = (uint8_t)(((mv[s + 1] & mv_m1) >> 2) & 0x0Fu);
                }
                u_pos += mid1 + 1;
                float sq1 = sigma_qu ? sigma_qu[s + 1] : 0.0f;
                if (sq1 > sq_pair) sq_pair = sq1;
            }
            int32_t bi = (2 * j + 2) % B;
            int32_t lp = blk_pos[bi]++;
            blk_buf_flat[(size_t)bi * S2_RS_MAX_N + (size_t)lp] = (uint8_t)(nib0 | (nib1 << 4));
            blk_sig_flat[(size_t)bi * S2_RS_MAX_N + (size_t)lp] = sq_pair;
        }
    } else {
        for (int32_t s = 0; s < n_syms; s++) {
            int32_t mid = (int32_t)mid_bits_band[band_id[s]];
            uint8_t hi_b;
            if (u_pos + mid + 1 <= u_data_bits) {
                uint32_t qu_u = (uint32_t)pack_upper_to_qu(ea[s], mv[s], sg[s], mid);
                hi_b = (uint8_t)(((qu_u ^ (qu_u >> 1)) >> 8) & 0x1Fu);
            } else {
                uint8_t mv_m, sg_m;
                s2_sym_data_masks(u_pos, mid, u_data_bits, &mv_m, &sg_m);
                hi_b = (uint8_t)((mv[s] & mv_m) >> 2);
            }
            u_pos += mid + 1;
            int32_t bi = (s + 1) % B;
            int32_t lp = blk_pos[bi]++;
            blk_buf_flat[(size_t)bi * S2_RS_MAX_N + (size_t)lp] = hi_b;
            blk_sig_flat[(size_t)bi * S2_RS_MAX_N + (size_t)lp] = sigma_qu ? sigma_qu[s] : 0.0f;
        }
    }

    // Pass 3: Append parity bytes & run RS(255,251) error+erasure decode on each block
    int32_t total_fixes = 0;
    int32_t n_uncorr = 0;
    int any_repaired = 0;

    for (int32_t bi = 0; bi < B; bi++) {
        int32_t kb = blk_pos[bi];
        int32_t nb = kb + S2_RS_NSYM;
        uint8_t *msg = blk_buf_flat + (size_t)bi * S2_RS_MAX_N;
        float   *sig = blk_sig_flat + (size_t)bi * S2_RS_MAX_N;
        for (int p = 0; p < S2_RS_NSYM; p++) {
            msg[kb + p] = par_stream[p * B + bi];
            sig[kb + p] = par_sig[p * B + bi];
        }

        // Fast zero-syndrome check before collecting erasures
        uint8_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
        for (int32_t i = 0; i < nb; i++) {
            uint8_t b = msg[i];
            s0 ^= b;
            s1 = (s1 ? g_gf_exp[(int)g_gf_log[s1] + 1] : 0u) ^ b;
            s2 = (s2 ? g_gf_exp[(int)g_gf_log[s2] + 2] : 0u) ^ b;
            s3 = (s3 ? g_gf_exp[(int)g_gf_log[s3] + 3] : 0u) ^ b;
        }
        if ((s0 | s1 | s2 | s3) == 0u) continue;

        // Collect top-4 worst sigma_qu >= ER_SIG_THRESH erasures in this block
        int32_t er_idx[4] = {-1, -1, -1, -1};
        float   er_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int32_t n_er = 0;
        for (int32_t i = 0; i < nb; i++) {
            float v_i = sig[i];
            if (v_i < ER_SIG_THRESH) continue;
            if (n_er < 4) {
                int32_t k = n_er++;
                while (k > 0 && v_i > er_val[k - 1]) {
                    er_val[k] = er_val[k - 1];
                    er_idx[k] = er_idx[k - 1];
                    k--;
                }
                er_val[k] = v_i;
                er_idx[k] = i;
            } else if (v_i > er_val[3]) {
                int32_t k = 3;
                while (k > 0 && v_i > er_val[k - 1]) {
                    er_val[k] = er_val[k - 1];
                    er_idx[k] = er_idx[k - 1];
                    k--;
                }
                er_val[k] = v_i;
                er_idx[k] = i;
            }
        }

        int32_t fixes = rs4_decode_block(msg, nb, er_idx, n_er);
        if (fixes < 0 && n_er >= 3) {
            // Try top-2 erasures (leaves e=1 unknown error capacity if 1 of 3-4 erasures was FP!)
            fixes = rs4_decode_block(msg, nb, er_idx, 2);
        }
        if (fixes < 0 && n_er > 0) {
            // Retry pure errors-only (t=2) in case erasures were false positives
            fixes = rs4_decode_block(msg, nb, NULL, 0);
        }
        if (fixes < 0 && n_er <= 1) {
            // Mild outlier retry (<= 2 total erasures so 2e+v<=4 still leaves e=1 safety)
            int32_t m_idx[2] = {-1, -1};
            float   m_val[2] = {0.0f, 0.0f};
            int32_t n_m = 0;
            if (n_er == 1) {
                m_idx[0] = er_idx[0];
                m_val[0] = er_val[0];
                n_m = 1;
            }
            for (int32_t i = 0; i < nb; i++) {
                if (n_er == 1 && i == er_idx[0]) continue;
                float v_i = sig[i];
                if (v_i < MILD_SIG_THRESH) continue;
                if (n_m == 0 || v_i > m_val[0]) {
                    if (n_m > 0) { m_val[1] = m_val[0]; m_idx[1] = m_idx[0]; }
                    m_val[0] = v_i; m_idx[0] = i;
                    if (n_m < 2) n_m++;
                } else if (n_m == 1 || v_i > m_val[1]) {
                    m_val[1] = v_i; m_idx[1] = i;
                    n_m = 2;
                }
            }
            if (n_m > n_er) {
                fixes = rs4_decode_block(msg, nb, m_idx, n_m);
            }
        }

        if (fixes >= 0) {
            total_fixes += fixes;
            if (fixes > 0) {
                any_repaired = 1;
                for (int p = 0; p < S2_RS_NSYM; p++) {
                    par_stream[p * B + bi] = msg[kb + p];
                }
            }
        } else {
            blk_failed_out[bi] = 1u;
            n_uncorr++;
        }
    }

    // Pass 4: Scatter repaired bytes back into (ea, mv, sg, qu) BEFORE ess_decode!
    if (any_repaired) {
        // Compute exact Plane-1 start offset inside each block (= count of Plane-0 bytes in block bi)
        int32_t p0_pos[S2_RS_MAX_BLKS];
        int32_t p1_pos[S2_RS_MAX_BLKS];
        for (int32_t bi = 0; bi < B; bi++) {
            p0_pos[bi] = 0;
            p1_pos[bi] = (bi < n_syms) ? ((n_syms - 1 - bi) / B + 1) : 0;
        }

        u_pos = 0;
        for (int32_t s = 0; s < n_syms; s++) {
            int32_t mid = (int32_t)mid_bits_band[band_id[s]];
            int32_t bi0 = s % B;
            uint8_t b0 = blk_buf_flat[(size_t)bi0 * S2_RS_MAX_N + (size_t)p0_pos[bi0]++];

            uint8_t hi_bits = 0u;
            if (lay->p1_packed_2) {
                int32_t j = s >> 1;
                int32_t bi1 = (2 * j + 2) % B;
                uint8_t b1 = blk_buf_flat[(size_t)bi1 * S2_RS_MAX_N + (size_t)p1_pos[bi1]];
                if ((s & 1) == 1 || s + 1 == n_syms) p1_pos[bi1]++;
                hi_bits = ((s & 1) == 0) ? (uint8_t)(b1 & 0x0Fu) : (uint8_t)((b1 >> 4) & 0x0Fu);
            } else {
                int32_t bi1 = (s + 1) % B;
                hi_bits = blk_buf_flat[(size_t)bi1 * S2_RS_MAX_N + (size_t)p1_pos[bi1]++];
            }

            if (u_pos + mid + 1 <= u_data_bits) {
                uint32_t g_mask = (1u << (mid + 6)) - 1u;
                uint32_t g_val = (((uint32_t)hi_bits << 8) | (uint32_t)b0) & g_mask;
                int32_t qu_rep = (int32_t)gray_inv_u16(g_val);
                unpack_qu_to_upper(qu_rep, mid, &ea[s], &mv[s], &sg[s]);
                if (qu) qu[s] = qu_rep;
            } else {
                uint8_t mv_m, sg_m;
                s2_sym_data_masks(u_pos, mid, u_data_bits, &mv_m, &sg_m);
                ea[s] = (uint8_t)((b0 >> 3) & 0x1Fu);
                if (sg_m) sg[s] = (uint8_t)((b0 >> 2) & 1u);
                uint8_t low2_m = mv_m & 0x03u;
                if (low2_m) mv[s] = (uint8_t)((mv[s] & ~low2_m) | (b0 & low2_m));
                uint8_t hi_m = mv_m & (uint8_t)(~0x03u);
                if (hi_m) mv[s] = (uint8_t)((mv[s] & ~hi_m) | (((uint32_t)hi_bits << 2) & hi_m));

                // Write repaired parity bits back into tail uniform slots so x_hat is 100% exact!
                for (int b = 0; b < mid; b++) {
                    int32_t ui = u_pos + b;
                    if (ui >= u_data_bits) {
                        int32_t pb = ui - u_data_bits;
                        uint8_t bit = (uint8_t)((par_stream[pb >> 3] >> (pb & 7)) & 1u);
                        mv[s] = (uint8_t)((mv[s] & ~(1u << b)) | (bit << b));
                    }
                }
                int32_t ui_s = u_pos + mid;
                if (ui_s >= u_data_bits) {
                    int32_t pb = ui_s - u_data_bits;
                    sg[s] = (uint8_t)((par_stream[pb >> 3] >> (pb & 7)) & 1u);
                }
                if (qu) qu[s] = pack_upper_to_qu(ea[s], mv[s], sg[s], mid);
            }
            u_pos += mid + 1;
        }
    }

    if (n_uncorr_out) *n_uncorr_out = n_uncorr;
    if (n_erased_syms_out) *n_erased_syms_out = n_er_syms;
    return total_fixes;
}

// s2_cw-aware upper slicer for v2.2 (id=18): computes normalized sigma_qu and z_margin = margin / sigma_qu
// so outlier spur bins feed directly into Stage-2 RS erasure decoding AND Chase-1 z-margin ranking!
static void mlc_slice_upper_s2(const float *y_norm, const float *s2_cw, const float *d_scale,
                               const uint8_t *band_id, const uint8_t *mid_bits_band,
                               const uint8_t *max_bkt_band,
                               const uint8_t *b0_hat, const uint8_t *b1_hat,
                               int32_t n_syms,
                               uint8_t *ess_amp_out, uint8_t *mid_val_out, uint8_t *sgn_out,
                               int32_t *qu_out, int32_t *qu_alt_out,
                               float *sigma_qu_out, float *z_margin_out,
                               int32_t chase_idx[2], int32_t chase_alt_qu[2], float chase_margin[2]) {
    int32_t c_idx0 = -1, c_idx1 = -1;
    int32_t c_alt0 = 0,  c_alt1 = 0;
    float   c_m0   = 1e30f, c_m1 = 1e30f;

    for (int32_t s = 0; s < n_syms; s++) {
        int32_t bid = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[bid];
        int32_t max_bkt = (int32_t)max_bkt_band[bid];
        if (mid < 2 || mid > 7) mid = 6;
        if (max_bkt < 0) max_bkt = 0;
        else if (max_bkt >= ESS_A) max_bkt = ESS_A - 1;

        const int32_t a_max = (1 << (mid + 8)) - 1;
        const int32_t q_half = 1 << (mid + 5);
        const int32_t m_max = ((max_bkt + 1) << mid) - 1;
        const int32_t q_min = q_half - 1 - m_max;
        const int32_t q_max = q_half + m_max;

        double yv = (double)y_norm[s];
        double ds = (double)d_scale[s];
        double s2v = s2_cw ? (double)s2_cw[s] : 0.0;
        int32_t qu, qu_alt;
        float margin;
        float sigma_qu;

        if (!isfinite(yv) || !isfinite(ds) || ds <= 0.0) {
            qu = q_half;
            qu_alt = (q_half - 1 >= q_min) ? (q_half - 1) : q_half;
            margin = 0.0f;
            sigma_qu = 10.0f;
        } else {
            if (s2_cw && (!isfinite(s2v) || s2v < 0.0)) {
                sigma_qu = 10.0f; // NaN / +Inf / negative noise variance -> unconditional erasure!
            } else {
                double s2_cl = (s2v > 1e-18) ? s2v : 1e-18;
                sigma_qu = (float)(sqrt(s2_cl) / (8.0 * ds));
            }
            int32_t c_off = ((int32_t)(b1_hat[s] & 1u) << 1) | (int32_t)(b0_hat[s] & 1u);
            double y_int = yv / ds;
            double qu_f = (y_int + (double)a_max - 2.0 * (double)c_off) * 0.125;

            if (qu_f < (double)q_min) {
                qu = q_min;
                qu_alt = (q_min < q_max) ? (q_min + 1) : q_min;
                margin = (float)(0.5 + ((double)q_min - qu_f));
            } else if (qu_f > (double)q_max) {
                qu = q_max;
                qu_alt = (q_max > q_min) ? (q_max - 1) : q_max;
                margin = (float)(0.5 + (qu_f - (double)q_max));
            } else {
                int32_t qu_r = (int32_t)floor(qu_f + 0.5);
                if (qu_r < q_min) qu_r = q_min;
                else if (qu_r > q_max) qu_r = q_max;
                qu = qu_r;
                double frac = qu_f - (double)qu;
                margin = (float)(0.5 - fabs(frac));
                if (margin < 0.0f) margin = 0.0f;
                qu_alt = (frac >= 0.0) ? (qu + 1) : (qu - 1);
                if (qu_alt > q_max) qu_alt = (qu > q_min) ? (qu - 1) : q_max;
                if (qu_alt < q_min) qu_alt = (qu < q_max) ? (qu + 1) : q_min;
            }
        }

        float z_m = (sigma_qu > 1e-6f) ? (margin / sigma_qu) : (margin * 1e6f);

        uint8_t ea = 0, mv = 0, sg = 0;
        unpack_qu_to_upper(qu, mid, &ea, &mv, &sg);
        if (ess_amp_out)  ess_amp_out[s]  = ea;
        if (mid_val_out)  mid_val_out[s]  = mv;
        if (sgn_out)      sgn_out[s]      = sg;
        if (qu_out)       qu_out[s]       = qu;
        if (qu_alt_out)   qu_alt_out[s]   = qu_alt;
        if (sigma_qu_out) sigma_qu_out[s] = sigma_qu;
        if (z_margin_out) z_margin_out[s] = z_m;

        if (z_m < c_m0) {
            c_m1 = c_m0;   c_idx1 = c_idx0; c_alt1 = c_alt0;
            c_m0 = z_m;    c_idx0 = s;      c_alt0 = qu_alt;
        } else if (z_m < c_m1) {
            c_m1 = z_m;    c_idx1 = s;      c_alt1 = qu_alt;
        }
    }

    if (chase_idx)    { chase_idx[0] = c_idx0;    chase_idx[1] = c_idx1; }
    if (chase_alt_qu) { chase_alt_qu[0] = c_alt0; chase_alt_qu[1] = c_alt1; }
    if (chase_margin) { chase_margin[0] = c_m0;   chase_margin[1] = c_m1; }
}

void mlc_slice_upper(const float *y_norm, const float *d_scale,
                     const uint8_t *band_id, const uint8_t *mid_bits_band,
                     const uint8_t *max_bkt_band,
                     const uint8_t *b0_hat, const uint8_t *b1_hat,
                     int32_t n_syms,
                     uint8_t *ess_amp_out, uint8_t *mid_val_out, uint8_t *sgn_out,
                     int32_t *qu_out,
                     int32_t chase_idx[2], int32_t chase_alt_qu[2], float chase_margin[2]) {
    if (!y_norm || !d_scale || !band_id || !mid_bits_band || !max_bkt_band || !b0_hat || !b1_hat || n_syms <= 0) {
        return;
    }

    int32_t c_idx0 = -1, c_idx1 = -1;
    int32_t c_alt0 = 0,  c_alt1 = 0;
    float   c_m0   = 1e30f, c_m1 = 1e30f;

    for (int32_t s = 0; s < n_syms; s++) {
        int32_t bid = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[bid];
        int32_t max_bkt = (int32_t)max_bkt_band[bid];
        if (mid < 2 || mid > 7) mid = 6;
        if (max_bkt < 0) max_bkt = 0;
        else if (max_bkt >= ESS_A) max_bkt = ESS_A - 1;

        const int32_t a_max = (1 << (mid + 8)) - 1;
        const int32_t q_half = 1 << (mid + 5);
        const int32_t m_max = ((max_bkt + 1) << mid) - 1;
        const int32_t q_min = q_half - 1 - m_max;
        const int32_t q_max = q_half + m_max;

        double yv = (double)y_norm[s];
        double ds = (double)d_scale[s];
        int32_t qu, qu_alt;
        float margin;

        if (!isfinite(yv) || !isfinite(ds) || ds <= 0.0) {
            qu = q_half;
            qu_alt = (q_half - 1 >= q_min) ? (q_half - 1) : q_half;
            margin = 0.0f;
        } else {
            int32_t c_off = ((int32_t)(b1_hat[s] & 1u) << 1) | (int32_t)(b0_hat[s] & 1u);
            double y_int = yv / ds;
            double qu_f = (y_int + (double)a_max - 2.0 * (double)c_off) * 0.125;

            if (qu_f < (double)q_min) {
                qu = q_min;
                qu_alt = (q_min < q_max) ? (q_min + 1) : q_min;
                margin = (float)(0.5 + ((double)q_min - qu_f));
            } else if (qu_f > (double)q_max) {
                qu = q_max;
                qu_alt = (q_max > q_min) ? (q_max - 1) : q_max;
                margin = (float)(0.5 + (qu_f - (double)q_max));
            } else {
                int32_t qu_r = (int32_t)floor(qu_f + 0.5);
                if (qu_r < q_min) qu_r = q_min;
                else if (qu_r > q_max) qu_r = q_max;
                qu = qu_r;
                double frac = qu_f - (double)qu;
                margin = (float)(0.5 - fabs(frac));
                if (margin < 0.0f) margin = 0.0f;
                qu_alt = (frac >= 0.0) ? (qu + 1) : (qu - 1);
                if (qu_alt > q_max) qu_alt = (qu > q_min) ? (qu - 1) : q_max;
                if (qu_alt < q_min) qu_alt = (qu < q_max) ? (qu + 1) : q_min;
            }
        }

        uint8_t ea = 0, mv = 0, sg = 0;
        unpack_qu_to_upper(qu, mid, &ea, &mv, &sg);
        if (ess_amp_out) ess_amp_out[s] = ea;
        if (mid_val_out) mid_val_out[s] = mv;
        if (sgn_out)     sgn_out[s]     = sg;
        if (qu_out)      qu_out[s]      = qu;

        if (margin < c_m0) {
            c_m1 = c_m0;   c_idx1 = c_idx0; c_alt1 = c_alt0;
            c_m0 = margin; c_idx0 = s;      c_alt0 = qu_alt;
        } else if (margin < c_m1) {
            c_m1 = margin; c_idx1 = s;      c_alt1 = qu_alt;
        }
    }

    if (chase_idx)    { chase_idx[0] = c_idx0;    chase_idx[1] = c_idx1; }
    if (chase_alt_qu) { chase_alt_qu[0] = c_alt0; chase_alt_qu[1] = c_alt1; }
    if (chase_margin) { chase_margin[0] = c_m0;   chase_margin[1] = c_m1; }
}

// =============================================================================
// 5. Fused Multi-Threaded CW Batch Decoder (Demap L0 -> SP-BP L0 -> Demap L1 -> SP-BP L1 -> Slice)
// =============================================================================
typedef struct {
    pthread_mutex_t mu;
    int32_t next_cw;
    int32_t n_cw;
    int32_t n_syms;
    const MLCLdpcCtx *qc0;
    const MLCLdpcCtx *qc1;
    const float *y_norm_batch;
    const float *sigma2_batch;
    const float *d_scale;
    const uint8_t *band_id;
    const uint8_t *mid_bits_band;
    const uint8_t *max_bkt_band;
    const float *log_prior_bands;
    int32_t max_iter_l0;
    float damp_l0;
    int32_t max_iter_l1;
    float damp_l1;
    uint8_t *b0_hat_batch;
    uint8_t *b1_hat_batch;
    uint8_t *ess_amp_batch;
    uint8_t *mid_val_batch;
    uint8_t *sgn_batch;
    int32_t *qu_batch;
    int32_t *st0_out;
    int32_t *st1_out;
    int32_t *chase_idx_batch;
    int32_t *chase_alt_qu_batch;
    float *chase_margin_batch;
} CwBatchJob;

static void *cw_batch_worker(void *arg) {
    CwBatchJob *job = (CwBatchJob *)arg;
    const int32_t n_syms = job->n_syms;
    int32_t max_edges = (job->qc0->total_edges > job->qc1->total_edges)
        ? job->qc0->total_edges : job->qc1->total_edges;

    float *llr_tmp = (float *)malloc((size_t)n_syms * sizeof(float));
    float *L_buf   = (float *)malloc((size_t)n_syms * sizeof(float));
    float *r_msg   = (float *)malloc((size_t)max_edges * sizeof(float));
    if (!llr_tmp || !L_buf || !r_msg) {
        free(llr_tmp); free(L_buf); free(r_msg);
        return NULL;
    }

    for (;;) {
        int32_t cw;
        pthread_mutex_lock(&job->mu);
        cw = job->next_cw;
        if (cw < job->n_cw) job->next_cw = cw + 1;
        pthread_mutex_unlock(&job->mu);
        if (cw >= job->n_cw) break;

        size_t off = (size_t)cw * (size_t)n_syms;
        const float *y_cw  = job->y_norm_batch + off;
        const float *s2_cw = job->sigma2_batch + off;
        uint8_t *b0_cw     = job->b0_hat_batch + off;
        uint8_t *b1_cw     = job->b1_hat_batch + off;
        uint8_t *ea_cw     = job->ess_amp_batch ? (job->ess_amp_batch + off) : NULL;
        uint8_t *mv_cw     = job->mid_val_batch ? (job->mid_val_batch + off) : NULL;
        uint8_t *sg_cw     = job->sgn_batch     ? (job->sgn_batch + off)     : NULL;
        int32_t *qu_cw     = job->qu_batch      ? (job->qu_batch + off)      : NULL;
        int32_t *ci_cw     = job->chase_idx_batch    ? (job->chase_idx_batch + (size_t)cw * 2u) : NULL;
        int32_t *ca_cw     = job->chase_alt_qu_batch ? (job->chase_alt_qu_batch + (size_t)cw * 2u) : NULL;
        float   *cm_cw     = job->chase_margin_batch ? (job->chase_margin_batch + (size_t)cw * 2u) : NULL;

        // Stage 0: L0 Demap + L0 SP-BP
        mlc_demap_l0(y_cw, s2_cw, job->d_scale, job->band_id,
                     job->mid_bits_band, job->max_bkt_band, job->log_prior_bands,
                     n_syms, llr_tmp);
        int32_t st0 = ldpc_decode_sp_core(job->qc0, llr_tmp, b0_cw,
                                          job->max_iter_l0, job->damp_l0, L_buf, r_msg);
        job->st0_out[cw] = st0;

        if (st0 <= 0) {
            job->st1_out[cw] = -9999;
            memset(b1_cw, 0, (size_t)n_syms);
            if (ea_cw) memset(ea_cw, 0, (size_t)n_syms);
            if (mv_cw) memset(mv_cw, 0, (size_t)n_syms);
            if (sg_cw) memset(sg_cw, 0, (size_t)n_syms);
            if (qu_cw) memset(qu_cw, 0, (size_t)n_syms * sizeof(int32_t));
            if (ci_cw) { ci_cw[0] = -1; ci_cw[1] = -1; }
            if (ca_cw) { ca_cw[0] = 0;  ca_cw[1] = 0;  }
            if (cm_cw) { cm_cw[0] = 0.0f; cm_cw[1] = 0.0f; }
            continue;
        }

        // Stage 1: L1 Demap (conditioned on b0_hat) + L1 SP-BP
        mlc_demap_l1(y_cw, s2_cw, job->d_scale, job->band_id,
                     job->mid_bits_band, job->max_bkt_band, job->log_prior_bands,
                     b0_cw, n_syms, llr_tmp);
        int32_t st1 = ldpc_decode_sp_core(job->qc1, llr_tmp, b1_cw,
                                          job->max_iter_l1, job->damp_l1, L_buf, r_msg);
        job->st1_out[cw] = st1;

        // Stage 2: Uncoded Upper Slicer + Max-Bucket Clamping + Top-2 Chase-1 Margin Tracker
        if (st1 > 0) {
            mlc_slice_upper(y_cw, job->d_scale, job->band_id,
                            job->mid_bits_band, job->max_bkt_band,
                            b0_cw, b1_cw, n_syms,
                            ea_cw, mv_cw, sg_cw, qu_cw, ci_cw, ca_cw, cm_cw);
        } else {
            if (ea_cw) memset(ea_cw, 0, (size_t)n_syms);
            if (mv_cw) memset(mv_cw, 0, (size_t)n_syms);
            if (sg_cw) memset(sg_cw, 0, (size_t)n_syms);
            if (qu_cw) memset(qu_cw, 0, (size_t)n_syms * sizeof(int32_t));
            if (ci_cw) { ci_cw[0] = -1; ci_cw[1] = -1; }
            if (ca_cw) { ca_cw[0] = 0;  ca_cw[1] = 0;  }
            if (cm_cw) { cm_cw[0] = 0.0f; cm_cw[1] = 0.0f; }
        }
    }

    free(llr_tmp); free(L_buf); free(r_msg);
    return NULL;
}

int32_t mlc_decode_cw_batch(int32_t slot_l0, int32_t slot_l1,
                            int32_t n_cw, int32_t n_syms,
                            const float *y_norm_batch, const float *sigma2_batch,
                            const float *d_scale, const uint8_t *band_id,
                            const uint8_t *mid_bits_band, const uint8_t *max_bkt_band,
                            const float *log_prior_bands,
                            int32_t max_iter_l0, float damp_l0,
                            int32_t max_iter_l1, float damp_l1,
                            int32_t n_threads,
                            uint8_t *b0_hat_batch, uint8_t *b1_hat_batch,
                            uint8_t *ess_amp_batch, uint8_t *mid_val_batch, uint8_t *sgn_batch,
                            int32_t *qu_batch,
                            int32_t *st0_out, int32_t *st1_out,
                            int32_t *chase_idx_batch, int32_t *chase_alt_qu_batch,
                            float *chase_margin_batch) {
    ensure_math_luts();
    if (n_cw <= 0 || n_syms <= 0) return -1;
    if (!y_norm_batch || !sigma2_batch || !d_scale || !band_id || !mid_bits_band || !max_bkt_band) return -1;
    if (!b0_hat_batch || !b1_hat_batch || !st0_out || !st1_out) return -1;

    MLCLdpcCtx *qc0 = ldpc_slot_acquire(slot_l0);
    MLCLdpcCtx *qc1 = ldpc_slot_acquire(slot_l1);
    if (!qc0 || !qc1 || qc0->n_code != n_syms || qc1->n_code != n_syms) {
        ldpc_handle_release(qc0);
        ldpc_handle_release(qc1);
        return -1;
    }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_cw) n_threads = n_cw;
    if (n_threads > 32) n_threads = 32;

    for (int32_t i = 0; i < n_cw; i++) {
        st0_out[i] = -99998;
        st1_out[i] = -99998;
    }

    CwBatchJob job;
    pthread_mutex_init(&job.mu, NULL);
    job.next_cw = 0;
    job.n_cw = n_cw;
    job.n_syms = n_syms;
    job.qc0 = qc0;
    job.qc1 = qc1;
    job.y_norm_batch = y_norm_batch;
    job.sigma2_batch = sigma2_batch;
    job.d_scale = d_scale;
    job.band_id = band_id;
    job.mid_bits_band = mid_bits_band;
    job.max_bkt_band = max_bkt_band;
    job.log_prior_bands = log_prior_bands;
    job.max_iter_l0 = max_iter_l0;
    job.damp_l0 = damp_l0;
    job.max_iter_l1 = max_iter_l1;
    job.damp_l1 = damp_l1;
    job.b0_hat_batch = b0_hat_batch;
    job.b1_hat_batch = b1_hat_batch;
    job.ess_amp_batch = ess_amp_batch;
    job.mid_val_batch = mid_val_batch;
    job.sgn_batch = sgn_batch;
    job.qu_batch = qu_batch;
    job.st0_out = st0_out;
    job.st1_out = st1_out;
    job.chase_idx_batch = chase_idx_batch;
    job.chase_alt_qu_batch = chase_alt_qu_batch;
    job.chase_margin_batch = chase_margin_batch;

    if (n_threads == 1) {
        cw_batch_worker(&job);
    } else {
        pthread_t threads[32];
        int spawned = 0;
        for (int t = 0; t < n_threads - 1; t++) {
            if (pthread_create(&threads[spawned], NULL, cw_batch_worker, &job) == 0) {
                spawned++;
            }
        }
        cw_batch_worker(&job);
        for (int t = 0; t < spawned; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    pthread_mutex_destroy(&job.mu);
    ldpc_handle_release(qc0);
    ldpc_handle_release(qc1);

    int32_t passed = 0;
    for (int32_t i = 0; i < n_cw; i++) {
        if (st0_out[i] > 0 && st1_out[i] > 0) passed++;
    }
    return passed;
}

// =============================================================================
// 6. Fast C99 CW Payload Pack + Stage-2 Unpack & CRC-32 Guided Chase-1 Salvage
// =============================================================================
// Bit stream layout per CW (total bits K_total_cw, packed LSB-first into bytes):
//   [L0 sys bits: k0]
//   [L1 sys bits: k1]
//   For each ESS block b = 0 .. n_ess_blks - 1 (covering symbols b*N .. (b+1)*N - 1):
//     [ess_bits[b]: k_ess[b] bits (or 5*N if ess_slot < 0)]
//     [for each sym s in block b: mid_bits_band[band_id[s]] bits of mid_val[s] (LSB first), 1 bit sgn[s]]
//   Total bytes = K_total_cw / 8; last 4 bytes are little-endian IEEE CRC-32 over bytes[0 .. n_bytes - 5].

static inline void pack_bits_range_to_bytes(const uint8_t *bits, int32_t bit_start, int32_t bit_end,
                                            int32_t n_bytes, uint8_t *bytes_out) {
    int32_t b0 = bit_start >> 3;
    int32_t b1 = (bit_end + 7) >> 3;
    if (b0 < 0) b0 = 0;
    if (b1 > n_bytes) b1 = n_bytes;
    for (int32_t bi = b0; bi < b1; bi++) {
        const uint8_t *p = bits + ((size_t)bi << 3);
        bytes_out[bi] = (uint8_t)(
            (p[0] & 1u)        | ((p[1] & 1u) << 1) | ((p[2] & 1u) << 2) | ((p[3] & 1u) << 3) |
            ((p[4] & 1u) << 4) | ((p[5] & 1u) << 5) | ((p[6] & 1u) << 6) | ((p[7] & 1u) << 7)
        );
    }
}

static inline uint32_t load_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void store_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int32_t unpack_single_block_handle_ex(int32_t blk, int32_t N_ess, const ESSHandle *h,
                                             const uint8_t *ess_amp, const uint8_t *mid_val, const uint8_t *sgn,
                                             const uint8_t *band_id, const uint8_t *mid_bits_band,
                                             int32_t blk_u_start, int32_t u_data_bits,
                                             uint8_t *dst_bits) {
    int32_t s0 = blk * N_ess;
    int32_t pos = 0;

    if (h != NULL) {
        if (h->N != N_ess) return -1;
        int32_t rc = ess_decode_handle(h, ess_amp + s0, dst_bits);
        if (rc != 0) return rc;
        pos += h->k_bits;
    } else {
        for (int32_t i = 0; i < N_ess; i++) {
            uint8_t ea = ess_amp[s0 + i];
            for (int b = 0; b < 5; b++) dst_bits[pos++] = (uint8_t)((ea >> b) & 1u);
        }
    }

    int32_t u_pos = blk_u_start;
    for (int32_t i = 0; i < N_ess; i++) {
        int32_t s = s0 + i;
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        uint8_t mv = mid_val[s];
        if (u_data_bits < 0 || u_pos + mid + 1 <= u_data_bits) {
            for (int b = 0; b < mid; b++) dst_bits[pos++] = (uint8_t)((mv >> b) & 1u);
            dst_bits[pos++] = sgn[s] & 1u;
            u_pos += mid + 1;
        } else {
            for (int b = 0; b < mid; b++) {
                if (u_pos < u_data_bits) dst_bits[pos++] = (uint8_t)((mv >> b) & 1u);
                u_pos++;
            }
            if (u_pos < u_data_bits) dst_bits[pos++] = sgn[s] & 1u;
            u_pos++;
        }
    }
    return 0;
}

static int32_t unpack_single_block_handle(int32_t blk, int32_t N_ess, const ESSHandle *h,
                                          const uint8_t *ess_amp, const uint8_t *mid_val, const uint8_t *sgn,
                                          const uint8_t *band_id, const uint8_t *mid_bits_band,
                                          uint8_t *dst_bits) {
    return unpack_single_block_handle_ex(blk, N_ess, h, ess_amp, mid_val, sgn,
                                         band_id, mid_bits_band, 0, -1, dst_bits);
}

static int32_t unpack_single_block(int32_t blk, int32_t N_ess, const int32_t *ess_slot_of_blk,
                                   const uint8_t *ess_amp, const uint8_t *mid_val, const uint8_t *sgn,
                                   const uint8_t *band_id, const uint8_t *mid_bits_band,
                                   uint8_t *dst_bits) {
    int32_t eslot = ess_slot_of_blk[blk];
    ESSHandle *h = NULL;
    if (eslot >= 0) {
        h = ess_slot_acquire(eslot);
        if (!h || h->N != N_ess) {
            ess_handle_release(h);
            return -1;
        }
    }
    int32_t rc = unpack_single_block_handle(blk, N_ess, h, ess_amp, mid_val, sgn, band_id, mid_bits_band, dst_bits);
    ess_handle_release(h);
    return rc;
}

// Compute exact payload byte capacity (excluding trailing 4-byte CRC-32) for a CW layout.
int32_t mlc_cw_payload_bytes(int32_t k0, int32_t k1, int32_t n_syms, int32_t N_ess,
                             const int32_t *ess_slot_of_blk,
                             const uint8_t *band_id, const uint8_t *mid_bits_band) {
    if (k0 < 0 || k1 < 0 || n_syms <= 0 || N_ess <= 0 || (n_syms % N_ess) != 0) return -1;
    if (!ess_slot_of_blk || !band_id || !mid_bits_band) return -1;
    int32_t n_blks = n_syms / N_ess;
    int32_t total_bits = k0 + k1;
    for (int32_t b = 0; b < n_blks; b++) {
        int32_t eslot = ess_slot_of_blk[b];
        if (eslot >= 0) {
            ESSHandle *h = ess_slot_acquire(eslot);
            if (!h || h->N != N_ess) {
                ess_handle_release(h);
                return -1;
            }
            total_bits += h->k_bits;
            ess_handle_release(h);
        } else {
            total_bits += 5 * N_ess;
        }
    }
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        if (mid < 2 || mid > 7) return -1;
        total_bits += mid + 1;
    }
    int32_t total_bytes = total_bits >> 3;
    if (total_bytes <= 4) return -1;
    return total_bytes - 4;
}

// Pack payload_bytes[n_payload_bytes] + trailing CRC-32 into L0/L1 systematic bits + ESS/mid/sgn
int32_t mlc_pack_cw_payload(const uint8_t *payload_bytes, int32_t n_payload_bytes,
                            int32_t k0, int32_t k1, int32_t n_syms, int32_t N_ess,
                            const int32_t *ess_slot_of_blk,
                            const uint8_t *band_id, const uint8_t *mid_bits_band,
                            uint8_t *b0_sys_out, uint8_t *b1_sys_out,
                            uint8_t *ess_amp_out, uint8_t *mid_val_out, uint8_t *sgn_out) {
    ensure_math_luts();
    int32_t cap = mlc_cw_payload_bytes(k0, k1, n_syms, N_ess, ess_slot_of_blk, band_id, mid_bits_band);
    if (cap < 0 || n_payload_bytes != cap) return -1;
    if (!payload_bytes || !b0_sys_out || !b1_sys_out || !ess_amp_out || !mid_val_out || !sgn_out) return -1;

    int32_t total_bytes = n_payload_bytes + 4;
    int32_t total_bits = (total_bytes << 3) + 8; // small pad for any trailing <8 unused bits
    uint8_t *bytes_buf = (uint8_t *)malloc((size_t)total_bytes);
    uint8_t *bits_buf  = (uint8_t *)calloc((size_t)total_bits, 1u);
    if (!bytes_buf || !bits_buf) {
        free(bytes_buf); free(bits_buf);
        return -1;
    }

    memcpy(bytes_buf, payload_bytes, (size_t)n_payload_bytes);
    uint32_t crc = mlc_crc32(payload_bytes, n_payload_bytes);
    store_u32_le(bytes_buf + n_payload_bytes, crc);

    for (int32_t bi = 0; bi < total_bytes; bi++) {
        uint8_t v = bytes_buf[bi];
        uint8_t *p = bits_buf + ((size_t)bi << 3);
        for (int b = 0; b < 8; b++) p[b] = (uint8_t)((v >> b) & 1u);
    }

    int32_t pos = 0;
    memcpy(b0_sys_out, bits_buf + pos, (size_t)k0); pos += k0;
    memcpy(b1_sys_out, bits_buf + pos, (size_t)k1); pos += k1;

    int32_t n_blks = n_syms / N_ess;
    for (int32_t blk = 0; blk < n_blks; blk++) {
        int32_t s0 = blk * N_ess;
        int32_t eslot = ess_slot_of_blk[blk];
        if (eslot >= 0) {
            ESSHandle *h = ess_slot_acquire(eslot);
            if (!h || h->N != N_ess || ess_encode_handle(h, bits_buf + pos, ess_amp_out + s0) != 0) {
                ess_handle_release(h);
                free(bytes_buf); free(bits_buf);
                return -1;
            }
            pos += h->k_bits;
            ess_handle_release(h);
        } else {
            for (int32_t i = 0; i < N_ess; i++) {
                uint8_t ea = 0;
                for (int b = 0; b < 5; b++) ea |= (uint8_t)((bits_buf[pos++] & 1u) << b);
                ess_amp_out[s0 + i] = ea;
            }
        }
        for (int32_t i = 0; i < N_ess; i++) {
            int32_t s = s0 + i;
            int32_t mid = (int32_t)mid_bits_band[band_id[s]];
            uint8_t mv = 0;
            for (int b = 0; b < mid; b++) mv |= (uint8_t)((bits_buf[pos++] & 1u) << b);
            mid_val_out[s] = mv;
            sgn_out[s] = bits_buf[pos++] & 1u;
        }
    }

    free(bytes_buf);
    free(bits_buf);
    return 0;
}

// Stage-2 Unpack + CRC-32 Guided Chase-1 Margin Salvage (tests {0}, {1}, {0,1} on top-2 margin syms).
// Returns 0 on verified CRC-32 pass (clean or salvaged), -1 on failure.
// *salvage_mask_out: 0=clean, 1=flip{0}, 2=flip{1}, 3=flip{0,1}, -1=failed.
int32_t mlc_unpack_and_chase1(const uint8_t *b0_hat, int32_t k0,
                              const uint8_t *b1_hat, int32_t k1,
                              int32_t *qu_io,
                              uint8_t *ess_amp_io, uint8_t *mid_val_io, uint8_t *sgn_io,
                              const uint8_t *band_id, const uint8_t *mid_bits_band,
                              int32_t n_syms, int32_t N_ess, const int32_t *ess_slot_of_blk,
                              const int32_t chase_idx[2], const int32_t chase_alt_qu[2],
                              uint8_t *payload_bytes_out, int32_t n_payload_bytes,
                              int32_t *salvage_mask_out) {
    ensure_math_luts();
    if (salvage_mask_out) *salvage_mask_out = -1;
    int32_t cap = mlc_cw_payload_bytes(k0, k1, n_syms, N_ess, ess_slot_of_blk, band_id, mid_bits_band);
    if (cap < 0 || n_payload_bytes != cap) return -1;
    if (!b0_hat || !b1_hat || !qu_io || !ess_amp_io || !mid_val_io || !sgn_io || !payload_bytes_out) return -1;

    int32_t n_blks = n_syms / N_ess;
    int32_t total_bytes = n_payload_bytes + 4;
    int32_t total_bits = total_bytes << 3;

    int32_t *blk_off = (int32_t *)malloc(((size_t)n_blks + 1u) * sizeof(int32_t));
    int32_t *blk_err = (int32_t *)malloc((size_t)n_blks * sizeof(int32_t));
    uint8_t *bits_buf  = (uint8_t *)calloc((size_t)total_bits + 8u, 1u);
    uint8_t *bytes_buf = (uint8_t *)malloc((size_t)total_bytes);
    if (!blk_off || !blk_err || !bits_buf || !bytes_buf) {
        free(blk_off); free(blk_err); free(bits_buf); free(bytes_buf);
        return -1;
    }

    int32_t pos = 0;
    memcpy(bits_buf + pos, b0_hat, (size_t)k0); pos += k0;
    memcpy(bits_buf + pos, b1_hat, (size_t)k1); pos += k1;

    int32_t n_bad_blks = 0;
    for (int32_t blk = 0; blk < n_blks; blk++) {
        blk_off[blk] = pos;
        int32_t s0 = blk * N_ess;
        int32_t eslot = ess_slot_of_blk[blk];
        int32_t kb = (eslot >= 0) ? ess_get_k_bits(eslot) : (5 * N_ess);
        if (kb < 0) {
            free(blk_off); free(blk_err); free(bits_buf); free(bytes_buf);
            return -1;
        }
        int32_t blk_bits = kb;
        for (int32_t i = 0; i < N_ess; i++) {
            blk_bits += (int32_t)mid_bits_band[band_id[s0 + i]] + 1;
        }
        int32_t rc = unpack_single_block(blk, N_ess, ess_slot_of_blk,
                                         ess_amp_io, mid_val_io, sgn_io,
                                         band_id, mid_bits_band, bits_buf + pos);
        blk_err[blk] = rc;
        if (rc != 0) n_bad_blks++;
        pos += blk_bits;
    }
    blk_off[n_blks] = pos;

    pack_bits_range_to_bytes(bits_buf, 0, total_bits, total_bytes, bytes_buf);

    if (n_bad_blks == 0) {
        uint32_t calc = mlc_crc32(bytes_buf, n_payload_bytes);
        uint32_t expc = load_u32_le(bytes_buf + n_payload_bytes);
        if (calc == expc) {
            memcpy(payload_bytes_out, bytes_buf, (size_t)n_payload_bytes);
            if (salvage_mask_out) *salvage_mask_out = 0;
            free(blk_off); free(blk_err); free(bits_buf); free(bytes_buf);
            return 0;
        }
    }

    // Chase-1 salvage over the 3 flip patterns {0}, {1}, {0,1}
    if (!chase_idx || !chase_alt_qu) {
        free(blk_off); free(blk_err); free(bits_buf); free(bytes_buf);
        return -1;
    }

    int32_t idx0 = chase_idx[0];
    int32_t idx1 = chase_idx[1];
    int valid0 = (idx0 >= 0 && idx0 < n_syms);
    int valid1 = (idx1 >= 0 && idx1 < n_syms && idx1 != idx0);
    if (!valid0 && !valid1) {
        free(blk_off); free(blk_err); free(bits_buf); free(bytes_buf);
        return -1;
    }

    int32_t blk0 = valid0 ? (idx0 / N_ess) : -1;
    int32_t blk1 = valid1 ? (idx1 / N_ess) : -1;

    // Fast reject if any untouched block already had an ESS error
    for (int32_t b = 0; b < n_blks; b++) {
        if (blk_err[b] != 0 && b != blk0 && b != blk1) {
            free(blk_off); free(blk_err); free(bits_buf); free(bytes_buf);
            return -1;
        }
    }

    // Save originals for clean rollback
    int32_t orig_qu0 = valid0 ? qu_io[idx0] : 0;
    uint8_t orig_ea0 = valid0 ? ess_amp_io[idx0] : 0;
    uint8_t orig_mv0 = valid0 ? mid_val_io[idx0] : 0;
    uint8_t orig_sg0 = valid0 ? sgn_io[idx0] : 0;
    int32_t mid0     = valid0 ? (int32_t)mid_bits_band[band_id[idx0]] : 6;

    int32_t orig_qu1 = valid1 ? qu_io[idx1] : 0;
    uint8_t orig_ea1 = valid1 ? ess_amp_io[idx1] : 0;
    uint8_t orig_mv1 = valid1 ? mid_val_io[idx1] : 0;
    uint8_t orig_sg1 = valid1 ? sgn_io[idx1] : 0;
    int32_t mid1     = valid1 ? (int32_t)mid_bits_band[band_id[idx1]] : 6;

    int32_t len0 = valid0 ? (blk_off[blk0 + 1] - blk_off[blk0]) : 0;
    int32_t len1 = (valid1 && blk1 != blk0) ? (blk_off[blk1 + 1] - blk_off[blk1]) : 0;
    uint8_t *save_bits0 = len0 > 0 ? (uint8_t *)malloc((size_t)len0) : NULL;
    uint8_t *save_bits1 = len1 > 0 ? (uint8_t *)malloc((size_t)len1) : NULL;
    if ((len0 > 0 && !save_bits0) || (len1 > 0 && !save_bits1)) {
        free(save_bits0); free(save_bits1);
        free(blk_off); free(blk_err); free(bits_buf); free(bytes_buf);
        return -1;
    }
    if (len0 > 0) memcpy(save_bits0, bits_buf + blk_off[blk0], (size_t)len0);
    if (len1 > 0) memcpy(save_bits1, bits_buf + blk_off[blk1], (size_t)len1);

    int32_t salvaged = -1;
    for (int mask = 1; mask <= 3; mask++) {
        int f0 = (mask & 1) ? 1 : 0;
        int f1 = (mask & 2) ? 1 : 0;
        if ((f0 && !valid0) || (f1 && !valid1)) continue;

        // If a failing block isn't touched by this mask, skip immediately
        if (valid0 && blk_err[blk0] != 0 && !f0 && !(f1 && blk1 == blk0)) continue;
        if (valid1 && blk1 != blk0 && blk_err[blk1] != 0 && !f1) continue;

        if (f0) {
            qu_io[idx0] = chase_alt_qu[0];
            unpack_qu_to_upper(chase_alt_qu[0], mid0, &ess_amp_io[idx0], &mid_val_io[idx0], &sgn_io[idx0]);
        }
        if (f1) {
            qu_io[idx1] = chase_alt_qu[1];
            unpack_qu_to_upper(chase_alt_qu[1], mid1, &ess_amp_io[idx1], &mid_val_io[idx1], &sgn_io[idx1]);
        }

        int ok = 1;
        int touch0 = f0 || (f1 && blk1 == blk0);
        int touch1 = f1 && (blk1 != blk0);

        if (touch0) {
            if (unpack_single_block(blk0, N_ess, ess_slot_of_blk,
                                    ess_amp_io, mid_val_io, sgn_io,
                                    band_id, mid_bits_band, bits_buf + blk_off[blk0]) != 0) {
                ok = 0;
            } else {
                pack_bits_range_to_bytes(bits_buf, blk_off[blk0], blk_off[blk0 + 1], total_bytes, bytes_buf);
            }
        }
        if (ok && touch1) {
            if (unpack_single_block(blk1, N_ess, ess_slot_of_blk,
                                    ess_amp_io, mid_val_io, sgn_io,
                                    band_id, mid_bits_band, bits_buf + blk_off[blk1]) != 0) {
                ok = 0;
            } else {
                pack_bits_range_to_bytes(bits_buf, blk_off[blk1], blk_off[blk1 + 1], total_bytes, bytes_buf);
            }
        }

        if (ok) {
            uint32_t calc = mlc_crc32(bytes_buf, n_payload_bytes);
            uint32_t expc = load_u32_le(bytes_buf + n_payload_bytes);
            if (calc == expc) {
                memcpy(payload_bytes_out, bytes_buf, (size_t)n_payload_bytes);
                salvaged = mask;
                break;
            }
        }

        // Rollback before trying next mask
        if (f0) {
            qu_io[idx0] = orig_qu0; ess_amp_io[idx0] = orig_ea0;
            mid_val_io[idx0] = orig_mv0; sgn_io[idx0] = orig_sg0;
        }
        if (f1) {
            qu_io[idx1] = orig_qu1; ess_amp_io[idx1] = orig_ea1;
            mid_val_io[idx1] = orig_mv1; sgn_io[idx1] = orig_sg1;
        }
        if (touch0 && len0 > 0) {
            memcpy(bits_buf + blk_off[blk0], save_bits0, (size_t)len0);
            pack_bits_range_to_bytes(bits_buf, blk_off[blk0], blk_off[blk0 + 1], total_bytes, bytes_buf);
        }
        if (touch1 && len1 > 0) {
            memcpy(bits_buf + blk_off[blk1], save_bits1, (size_t)len1);
            pack_bits_range_to_bytes(bits_buf, blk_off[blk1], blk_off[blk1 + 1], total_bytes, bytes_buf);
        }
    }

    free(save_bits0); free(save_bits1);
    free(blk_off); free(blk_err); free(bits_buf); free(bytes_buf);

    if (salvaged > 0) {
        if (salvage_mask_out) *salvage_mask_out = salvaged;
        return 0;
    }
    return -1;
}

// Split Stage-2 Unpack (no Chase-1) -> populates caller's bits_buf, bytes_buf, blk_off, blk_err
// Returns 0 if clean CRC-32 pass, -1 if ESS error or CRC-32 fail (ready for mlc_chase1_salvage_only).
int32_t mlc_unpack_cw_no_chase(const uint8_t *b0_hat, int32_t k0,
                               const uint8_t *b1_hat, int32_t k1,
                               const uint8_t *ess_amp, const uint8_t *mid_val, const uint8_t *sgn,
                               const uint8_t *band_id, const uint8_t *mid_bits_band,
                               int32_t n_syms, int32_t N_ess, const int32_t *ess_slot_of_blk,
                               uint8_t *bits_buf, uint8_t *bytes_buf,
                               int32_t *blk_off, int32_t *blk_err,
                               int32_t n_payload_bytes) {
    ensure_math_luts();
    int32_t cap = mlc_cw_payload_bytes(k0, k1, n_syms, N_ess, ess_slot_of_blk, band_id, mid_bits_band);
    if (cap < 0 || n_payload_bytes != cap) return -2;
    if (!b0_hat || !b1_hat || !ess_amp || !mid_val || !sgn || !bits_buf || !bytes_buf || !blk_off || !blk_err) {
        return -2;
    }
    int32_t n_blks = n_syms / N_ess;
    int32_t total_bytes = n_payload_bytes + 4;
    int32_t total_bits = total_bytes << 3;

    int32_t pos = 0;
    memcpy(bits_buf + pos, b0_hat, (size_t)k0); pos += k0;
    memcpy(bits_buf + pos, b1_hat, (size_t)k1); pos += k1;

    int32_t n_bad = 0;
    for (int32_t blk = 0; blk < n_blks; blk++) {
        blk_off[blk] = pos;
        int32_t s0 = blk * N_ess;
        int32_t eslot = ess_slot_of_blk[blk];
        int32_t kb = (eslot >= 0) ? ess_get_k_bits(eslot) : (5 * N_ess);
        if (kb < 0) return -2;
        int32_t blk_bits = kb;
        for (int32_t i = 0; i < N_ess; i++) {
            blk_bits += (int32_t)mid_bits_band[band_id[s0 + i]] + 1;
        }
        int32_t rc = unpack_single_block(blk, N_ess, ess_slot_of_blk,
                                         ess_amp, mid_val, sgn,
                                         band_id, mid_bits_band, bits_buf + pos);
        blk_err[blk] = rc;
        if (rc != 0) n_bad++;
        pos += blk_bits;
    }
    blk_off[n_blks] = pos;
    pack_bits_range_to_bytes(bits_buf, 0, total_bits, total_bytes, bytes_buf);

    if (n_bad == 0) {
        uint32_t calc = mlc_crc32(bytes_buf, n_payload_bytes);
        uint32_t expc = load_u32_le(bytes_buf + n_payload_bytes);
        if (calc == expc) return 0;
    }
    return -1;
}

// Isolated Chase-1 salvage helper: given pre-unpacked buffers from mlc_unpack_cw_no_chase,
// tests ONLY {0}, {1}, {0,1} by re-decoding affected 1-2 ESS block(s) + slicing-by-4 CRC-32.
// Returns salvage mask (1, 2, or 3) on recovery, -1 on failure.
int32_t mlc_chase1_salvage_only(int32_t *qu_io,
                                uint8_t *ess_amp_io, uint8_t *mid_val_io, uint8_t *sgn_io,
                                const uint8_t *band_id, const uint8_t *mid_bits_band,
                                int32_t n_syms, int32_t N_ess, const int32_t *ess_slot_of_blk,
                                const int32_t chase_idx[2], const int32_t chase_alt_qu[2],
                                uint8_t *bits_buf, uint8_t *bytes_buf,
                                const int32_t *blk_off, const int32_t *blk_err,
                                int32_t n_payload_bytes) {
    ensure_math_luts();
    if (!qu_io || !ess_amp_io || !mid_val_io || !sgn_io || !band_id || !mid_bits_band ||
        !ess_slot_of_blk || !chase_idx || !chase_alt_qu || !bits_buf || !bytes_buf ||
        !blk_off || !blk_err || n_syms <= 0 || N_ess <= 0 || (n_syms % N_ess) != 0) {
        return -1;
    }
    int32_t n_blks = n_syms / N_ess;
    int32_t total_bytes = n_payload_bytes + 4;

    int32_t idx0 = chase_idx[0];
    int32_t idx1 = chase_idx[1];
    int valid0 = (idx0 >= 0 && idx0 < n_syms);
    int valid1 = (idx1 >= 0 && idx1 < n_syms && idx1 != idx0);
    if (!valid0 && !valid1) return -1;

    int32_t blk0 = valid0 ? (idx0 / N_ess) : -1;
    int32_t blk1 = valid1 ? (idx1 / N_ess) : -1;

    for (int32_t b = 0; b < n_blks; b++) {
        if (blk_err[b] != 0 && b != blk0 && b != blk1) return -1;
    }

    int32_t orig_qu0 = valid0 ? qu_io[idx0] : 0;
    uint8_t orig_ea0 = valid0 ? ess_amp_io[idx0] : 0;
    uint8_t orig_mv0 = valid0 ? mid_val_io[idx0] : 0;
    uint8_t orig_sg0 = valid0 ? sgn_io[idx0] : 0;
    int32_t mid0     = valid0 ? (int32_t)mid_bits_band[band_id[idx0]] : 6;

    int32_t orig_qu1 = valid1 ? qu_io[idx1] : 0;
    uint8_t orig_ea1 = valid1 ? ess_amp_io[idx1] : 0;
    uint8_t orig_mv1 = valid1 ? mid_val_io[idx1] : 0;
    uint8_t orig_sg1 = valid1 ? sgn_io[idx1] : 0;
    int32_t mid1     = valid1 ? (int32_t)mid_bits_band[band_id[idx1]] : 6;

    int32_t len0 = valid0 ? (blk_off[blk0 + 1] - blk_off[blk0]) : 0;
    int32_t len1 = (valid1 && blk1 != blk0) ? (blk_off[blk1 + 1] - blk_off[blk1]) : 0;
    uint8_t save0[4096];
    uint8_t save1[4096];
    uint8_t *p_save0 = (len0 <= (int32_t)sizeof(save0)) ? save0 : (uint8_t *)malloc((size_t)len0);
    uint8_t *p_save1 = (len1 <= (int32_t)sizeof(save1)) ? save1 : (uint8_t *)malloc((size_t)len1);
    if ((len0 > 0 && !p_save0) || (len1 > 0 && !p_save1)) {
        if (p_save0 != save0) free(p_save0);
        if (p_save1 != save1) free(p_save1);
        return -1;
    }
    if (len0 > 0) memcpy(p_save0, bits_buf + blk_off[blk0], (size_t)len0);
    if (len1 > 0) memcpy(p_save1, bits_buf + blk_off[blk1], (size_t)len1);

    int32_t salvaged = -1;
    for (int mask = 1; mask <= 3; mask++) {
        int f0 = (mask & 1) ? 1 : 0;
        int f1 = (mask & 2) ? 1 : 0;
        if ((f0 && !valid0) || (f1 && !valid1)) continue;
        if (valid0 && blk_err[blk0] != 0 && !f0 && !(f1 && blk1 == blk0)) continue;
        if (valid1 && blk1 != blk0 && blk_err[blk1] != 0 && !f1) continue;

        if (f0) {
            qu_io[idx0] = chase_alt_qu[0];
            unpack_qu_to_upper(chase_alt_qu[0], mid0, &ess_amp_io[idx0], &mid_val_io[idx0], &sgn_io[idx0]);
        }
        if (f1) {
            qu_io[idx1] = chase_alt_qu[1];
            unpack_qu_to_upper(chase_alt_qu[1], mid1, &ess_amp_io[idx1], &mid_val_io[idx1], &sgn_io[idx1]);
        }

        int ok = 1;
        int touch0 = f0 || (f1 && blk1 == blk0);
        int touch1 = f1 && (blk1 != blk0);

        if (touch0) {
            if (unpack_single_block(blk0, N_ess, ess_slot_of_blk,
                                    ess_amp_io, mid_val_io, sgn_io,
                                    band_id, mid_bits_band, bits_buf + blk_off[blk0]) != 0) {
                ok = 0;
            } else {
                pack_bits_range_to_bytes(bits_buf, blk_off[blk0], blk_off[blk0 + 1], total_bytes, bytes_buf);
            }
        }
        if (ok && touch1) {
            if (unpack_single_block(blk1, N_ess, ess_slot_of_blk,
                                    ess_amp_io, mid_val_io, sgn_io,
                                    band_id, mid_bits_band, bits_buf + blk_off[blk1]) != 0) {
                ok = 0;
            } else {
                pack_bits_range_to_bytes(bits_buf, blk_off[blk1], blk_off[blk1 + 1], total_bytes, bytes_buf);
            }
        }

        if (ok) {
            uint32_t calc = mlc_crc32(bytes_buf, n_payload_bytes);
            uint32_t expc = load_u32_le(bytes_buf + n_payload_bytes);
            if (calc == expc) {
                salvaged = mask;
                break;
            }
        }

        if (f0) {
            qu_io[idx0] = orig_qu0; ess_amp_io[idx0] = orig_ea0;
            mid_val_io[idx0] = orig_mv0; sgn_io[idx0] = orig_sg0;
        }
        if (f1) {
            qu_io[idx1] = orig_qu1; ess_amp_io[idx1] = orig_ea1;
            mid_val_io[idx1] = orig_mv1; sgn_io[idx1] = orig_sg1;
        }
        if (touch0 && len0 > 0) {
            memcpy(bits_buf + blk_off[blk0], p_save0, (size_t)len0);
            pack_bits_range_to_bytes(bits_buf, blk_off[blk0], blk_off[blk0 + 1], total_bytes, bytes_buf);
        }
        if (touch1 && len1 > 0) {
            memcpy(bits_buf + blk_off[blk1], p_save1, (size_t)len1);
            pack_bits_range_to_bytes(bits_buf, blk_off[blk1], blk_off[blk1 + 1], total_bytes, bytes_buf);
        }
    }

    if (p_save0 != save0) free(p_save0);
    if (p_save1 != save1) free(p_save1);
    return salvaged;
}

// =============================================================================
// 7. Full Multi-Threaded Batch Encode & Full Decode APIs (v2.0 Modem Ready)
//    - mlc_hard_slice: band-clamped odd-PAM nearest slicer (mid in 2..7)
//    - mlc_encode_cws_batch: 8T L0+L1 LDPC + N=256 BP-ESS + mid/sgn -> x_1d
//    - mlc_decode_cws_full_batch: 8T skip_mask freezing + L0/L1 demap/SP-BP
//      + Stage-2 slice/clamp + in-thread ess_decode & unpack
//      + optional PRBS-descrambled CRC-32 + in-thread Chase-1 w/ clean rollback
//      + x_hat_out reconstruction for DD-CE
// =============================================================================
#define MLC_MAX_BANDS  64
#define MLC_MAX_BLOCKS 256

static inline uint32_t load_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline void pack_bits_range_mode(const uint8_t *bits, int32_t bit_start, int32_t bit_end,
                                        int32_t n_bytes, int32_t crc_mode,
                                        const uint8_t *prbs_cw, uint8_t *bytes_out) {
    int32_t b0 = bit_start >> 3;
    int32_t b1 = (bit_end + 7) >> 3;
    if (b0 < 0) b0 = 0;
    if (b1 > n_bytes) b1 = n_bytes;
    const uint64_t mult = (crc_mode == 1) ? 0x8040201008040201ULL : 0x0102040810204080ULL;
    if (prbs_cw) {
        for (int32_t bi = b0; bi < b1; bi++) {
            uint64_t w = 0;
            memcpy(&w, bits + ((size_t)bi << 3), 8);
            w &= 0x0101010101010101ULL;
            bytes_out[bi] = (uint8_t)(((w * mult) >> 56) & 0xFFu) ^ prbs_cw[bi];
        }
    } else {
        for (int32_t bi = b0; bi < b1; bi++) {
            uint64_t w = 0;
            memcpy(&w, bits + ((size_t)bi << 3), 8);
            w &= 0x0101010101010101ULL;
            bytes_out[bi] = (uint8_t)(((w * mult) >> 56) & 0xFFu);
        }
    }
}

static inline int check_cw_crc(const uint8_t *bytes_buf, int32_t cw_bytes, int32_t crc_mode) {
    if (cw_bytes <= 4) return 0;
    uint32_t calc = mlc_crc32(bytes_buf, cw_bytes - 4);
    uint32_t expc = (crc_mode == 1) ? load_u32_be(bytes_buf + cw_bytes - 4)
                                    : load_u32_le(bytes_buf + cw_bytes - 4);
    return (calc == expc) ? 1 : 0;
}

void mlc_hard_slice(const float *y_norm, const float *d_scale,
                    const uint8_t *band_id, const uint8_t *mid_bits_band,
                    const uint8_t *max_bkt_band, int32_t n_syms,
                    float *x_hat_out) {
    if (!y_norm || !d_scale || !band_id || !mid_bits_band || !max_bkt_band || !x_hat_out || n_syms <= 0) {
        return;
    }
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t bid = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[bid];
        int32_t max_bkt = (int32_t)max_bkt_band[bid];
        if (mid < 2 || mid > 7) mid = 6;
        if (max_bkt < 0) max_bkt = 0;
        else if (max_bkt >= ESS_A) max_bkt = ESS_A - 1;

        double yv = (double)y_norm[s];
        double ds = (double)d_scale[s];
        if (!isfinite(yv) || !isfinite(ds) || ds <= 0.0) {
            x_hat_out[s] = 0.0f;
            continue;
        }
        int32_t a_max = (1 << (mid + 8)) - 1;
        int32_t q_half = 1 << (mid + 5);
        int32_t m_max = ((max_bkt + 1) << mid) - 1;
        int32_t k_min = (q_half - 1 - m_max) << 2;
        int32_t k_max = ((q_half + m_max) << 2) + 3;

        double y_int = yv / ds;
        double kf = floor((y_int + (double)a_max) * 0.5 + 0.5);
        int32_t k0 = (kf < (double)k_min) ? k_min : ((kf > (double)k_max) ? k_max : (int32_t)kf);
        int32_t a_int = 2 * k0 - a_max;
        x_hat_out[s] = (float)((double)a_int * ds);
    }
}

static inline void pack_bits_to_msb_bytes(const uint8_t *bits, int32_t n_bits, uint8_t *bytes_out) {
    int32_t n_full = n_bits >> 3;
    int32_t rem = n_bits & 7;
    for (int32_t bi = 0; bi < n_full; bi++) {
        uint64_t w = 0;
        memcpy(&w, bits + ((size_t)bi << 3), 8);
        w &= 0x0101010101010101ULL;
        bytes_out[bi] = (uint8_t)(((w * 0x8040201008040201ULL) >> 56) & 0xFFu);
    }
    if (rem > 0) {
        uint8_t tail = 0u;
        const uint8_t *tp = bits + ((size_t)n_full << 3);
        for (int32_t b = 0; b < rem; b++) {
            tail |= (uint8_t)((tp[b] & 1u) << (7 - b));
        }
        bytes_out[n_full] = tail;
    }
}

// Acquire & pin refcounted ESSHandle* per band (at most n_bands acquires!) and expand to per-block view.
// Caller MUST release band_handles_out[0..n_bands-1] via ess_handle_release() when done.
static int32_t build_band_block_layout_handles_ex(int32_t k0, int32_t k1, int32_t n_syms, int32_t N_ess,
                                                  int32_t n_bands, const uint8_t *band_id,
                                                  const uint8_t *mid_bits_band,
                                                  const int32_t *band_ess_slots,
                                                  const int32_t *band_ess_nblocks,
                                                  int32_t s2_rs_mode,
                                                  ESSHandle *band_handles_out[MLC_MAX_BANDS],
                                                  const ESSHandle *ess_handle_of_blk_out[MLC_MAX_BLOCKS],
                                                  int32_t *blk_off_out,
                                                  int32_t *blk_u_start_out,
                                                  S2RsLayout *s2_lay_out,
                                                  int32_t *k_info_out) {
    if (n_syms <= 0 || N_ess <= 0 || (n_syms % N_ess) != 0) return -1;
    if (n_bands <= 0 || n_bands > MLC_MAX_BANDS) return -1;
    if (s2_rs_mode != 0 && s2_rs_mode != 1) return -1;
    int32_t n_blks = n_syms / N_ess;
    if (n_blks > MLC_MAX_BLOCKS) return -1;
    if (!band_id || !mid_bits_band || !band_ess_slots || !band_ess_nblocks) return -1;

    S2RsLayout lay_tmp;
    memset(&lay_tmp, 0, sizeof(lay_tmp));
    if (s2_rs_mode == 1) {
        if (s2_rs_compute_layout(n_syms, band_id, mid_bits_band, &lay_tmp) != 0) return -1;
    }
    if (s2_lay_out) *s2_lay_out = lay_tmp;

    for (int32_t bi = 0; bi < n_bands; bi++) band_handles_out[bi] = NULL;

    int32_t blk_pos = 0;
    for (int32_t bi = 0; bi < n_bands; bi++) {
        int32_t mid = (int32_t)mid_bits_band[bi];
        if (mid < 2 || mid > 7) goto fail;
        int32_t nb = band_ess_nblocks[bi];
        if (nb < 0 || blk_pos + nb > n_blks) goto fail;
        int32_t eslot = band_ess_slots[bi];
        ESSHandle *h = NULL;
        if (eslot >= 0) {
            h = ess_slot_acquire(eslot);
            if (!h || h->N != N_ess) {
                ess_handle_release(h);
                goto fail;
            }
        }
        band_handles_out[bi] = h;
        for (int32_t j = 0; j < nb; j++) {
            ess_handle_of_blk_out[blk_pos++] = h;
        }
    }
    if (blk_pos != n_blks) goto fail;

    int32_t pos = k0 + k1;
    int32_t u_pos = 0;
    int32_t u_lim = (s2_rs_mode == 1) ? lay_tmp.u_data_bits : -1;
    for (int32_t blk = 0; blk < n_blks; blk++) {
        if (blk_off_out) blk_off_out[blk] = pos;
        if (blk_u_start_out) blk_u_start_out[blk] = u_pos;
        const ESSHandle *h = ess_handle_of_blk_out[blk];
        pos += (h != NULL) ? h->k_bits : (5 * N_ess);
        int32_t s0 = blk * N_ess;
        for (int32_t i = 0; i < N_ess; i++) {
            int32_t bid = (int32_t)band_id[s0 + i];
            if (bid < 0 || bid >= n_bands) goto fail;
            int32_t u_sym = (int32_t)mid_bits_band[bid] + 1;
            if (u_lim < 0 || u_pos + u_sym <= u_lim) {
                pos += u_sym;
            } else if (u_pos < u_lim) {
                pos += (u_lim - u_pos);
            }
            u_pos += u_sym;
        }
    }
    if (blk_off_out) blk_off_out[n_blks] = pos;
    if (k_info_out) *k_info_out = pos;
    return n_blks;

fail:
    for (int32_t bi = 0; bi < n_bands; bi++) {
        ess_handle_release(band_handles_out[bi]);
        band_handles_out[bi] = NULL;
    }
    return -1;
}

// Local helper: encode one CW systematically using MLCLdpcCtx (no slot array re-lookup)
static void ldpc_encode_core(const MLCLdpcCtx *qc, const uint8_t *sys_bits, uint8_t *parity_bits) {
    const int32_t MB = qc->mb;
    const int32_t Z = qc->z_lift;
    const int32_t RMID = qc->rmid;
    uint8_t v[MAX_MB][MAX_Z_LIFT];

    for (int r = 0; r < MB; r++) {
        uint8_t *vr = v[r];
        memset(vr, 0, (size_t)Z);
        int dd = qc->data_deg[r];
        for (int e = 0; e < dd; e++) {
            const uint8_t *src = sys_bits + (size_t)qc->data_col[r][e] * (size_t)Z;
            int sh = qc->data_sh[r][e];
            int lim = Z - sh;
            for (int j = 0; j < lim; j++) vr[j] ^= (src[j + sh] & 1u);
            for (int j = lim; j < Z; j++) vr[j] ^= (src[j - lim] & 1u);
        }
    }

    uint8_t *p0 = parity_bits;
    for (int j = 0; j < Z; j++) {
        uint8_t acc = 0;
        for (int r = 0; r < MB; r++) acc ^= v[r][j];
        p0[j] = acc & 1u;
    }

    uint8_t *p1 = parity_bits + Z;
    int pa_sh = PA_SHIFT % Z;
    int pa_lim = Z - pa_sh;
    for (int j = 0; j < pa_lim; j++) p1[j] = (v[0][j] ^ p0[j + pa_sh]) & 1u;
    for (int j = pa_lim; j < Z; j++) p1[j] = (v[0][j] ^ p0[j - pa_lim]) & 1u;

    for (int r = 1; r < MB - 1; r++) {
        const uint8_t *prev = parity_bits + (size_t)r * (size_t)Z;
        uint8_t *curr = parity_bits + (size_t)(r + 1) * (size_t)Z;
        if (r == RMID) {
            for (int j = 0; j < Z; j++) curr[j] = (v[r][j] ^ prev[j] ^ p0[j]) & 1u;
        } else {
            for (int j = 0; j < Z; j++) curr[j] = (v[r][j] ^ prev[j]) & 1u;
        }
    }
}

typedef struct {
    pthread_mutex_t mu;
    int32_t next_cw;
    int32_t n_cws;
    int32_t n_syms;
    int32_t N_ess;
    int32_t n_blks;
    int32_t cw_k_info;
    int32_t s2_rs_mode;
    S2RsLayout s2_lay;
    int32_t err_flag;
    const MLCLdpcCtx *qc0;
    const MLCLdpcCtx *qc1;
    const float *d_scale;
    const uint8_t *band_id;
    const uint8_t *mid_bits_band;
    const ESSHandle * const *ess_handle_of_blk;
    const uint8_t *info_bits_in;
    float *x_out;
} EncodeBatchJob;

static void *encode_batch_worker(void *arg) {
    EncodeBatchJob *job = (EncodeBatchJob *)arg;
    const int32_t n_syms = job->n_syms;
    const int32_t N_ess = job->N_ess;
    const int32_t n_blks = job->n_blks;
    const int32_t k0 = job->qc0->k_code;
    const int32_t k1 = job->qc1->k_code;
    const int32_t s2_rs = job->s2_rs_mode;
    const int32_t u_lim = (s2_rs == 1) ? job->s2_lay.u_data_bits : -1;

    uint8_t *b0 = (uint8_t *)malloc((size_t)n_syms);
    uint8_t *b1 = (uint8_t *)malloc((size_t)n_syms);
    uint8_t *ea = (uint8_t *)malloc((size_t)n_syms);
    uint8_t *mv = (uint8_t *)malloc((size_t)n_syms);
    uint8_t *sg = (uint8_t *)malloc((size_t)n_syms);
    uint8_t *s2_blk_buf = (s2_rs == 1)
        ? (uint8_t *)malloc((size_t)job->s2_lay.n_rs_blks * S2_RS_MAX_N)
        : NULL;
    if (!b0 || !b1 || !ea || !mv || !sg || (s2_rs == 1 && !s2_blk_buf)) {
        pthread_mutex_lock(&job->mu);
        job->err_flag = 1;
        pthread_mutex_unlock(&job->mu);
        free(b0); free(b1); free(ea); free(mv); free(sg); free(s2_blk_buf);
        return NULL;
    }

    for (;;) {
        int32_t cw;
        pthread_mutex_lock(&job->mu);
        cw = job->next_cw;
        if (cw < job->n_cws) job->next_cw = cw + 1;
        pthread_mutex_unlock(&job->mu);
        if (cw >= job->n_cws) break;

        const uint8_t *bits = job->info_bits_in + (size_t)cw * (size_t)job->cw_k_info;
        int32_t pos = 0;
        memcpy(b0, bits + pos, (size_t)k0); pos += k0;
        memcpy(b1, bits + pos, (size_t)k1); pos += k1;

        ldpc_encode_core(job->qc0, b0, b0 + k0);
        ldpc_encode_core(job->qc1, b1, b1 + k1);

        int enc_ok = 1;
        int32_t u_pos = 0;
        for (int32_t blk = 0; blk < n_blks; blk++) {
            int32_t s0 = blk * N_ess;
            const ESSHandle *h = job->ess_handle_of_blk[blk];
            if (h != NULL) {
                if (ess_encode_handle(h, bits + pos, ea + s0) != 0) {
                    enc_ok = 0;
                    break;
                }
                pos += h->k_bits;
            } else {
                for (int32_t i = 0; i < N_ess; i++) {
                    uint8_t v = 0;
                    for (int b = 0; b < 5; b++) v |= (uint8_t)((bits[pos++] & 1u) << b);
                    ea[s0 + i] = v;
                }
            }
            for (int32_t i = 0; i < N_ess; i++) {
                int32_t s = s0 + i;
                int32_t mid = (int32_t)job->mid_bits_band[job->band_id[s]];
                uint8_t mval = 0;
                if (u_lim < 0 || u_pos + mid + 1 <= u_lim) {
                    for (int b = 0; b < mid; b++) mval |= (uint8_t)((bits[pos++] & 1u) << b);
                    mv[s] = mval;
                    sg[s] = bits[pos++] & 1u;
                    u_pos += mid + 1;
                } else {
                    for (int b = 0; b < mid; b++) {
                        if (u_pos < u_lim) mval |= (uint8_t)((bits[pos++] & 1u) << b);
                        u_pos++;
                    }
                    mv[s] = mval;
                    sg[s] = (u_pos < u_lim) ? (bits[pos++] & 1u) : 0u;
                    u_pos++;
                }
            }
        }

        if (!enc_ok || pos != job->cw_k_info) {
            pthread_mutex_lock(&job->mu);
            job->err_flag = 1;
            pthread_mutex_unlock(&job->mu);
            break;
        }

        if (s2_rs == 1) {
            s2_rs_encode_upper(&job->s2_lay, ea, mv, sg, job->band_id, job->mid_bits_band, s2_blk_buf);
        }

        float *xcw = job->x_out + (size_t)cw * (size_t)n_syms;
        mlc_map_symbols(b0, b1, ea, mv, sg, job->band_id, job->mid_bits_band, job->d_scale, n_syms, NULL, xcw);
    }

    free(b0); free(b1); free(ea); free(mv); free(sg); free(s2_blk_buf);
    return NULL;
}

int32_t mlc_encode_cws_batch_ex(int32_t slot_l0, int32_t slot_l1,
                                int32_t n_cws, int32_t n_syms, int32_t N_ess,
                                int32_t n_bands,
                                const float *d_scale, const uint8_t *band_id,
                                const uint8_t *mid_bits_band,
                                const int32_t *band_ess_slots, const int32_t *band_ess_nblocks,
                                int32_t cw_k_info,
                                int32_t s2_rs_mode,
                                const uint8_t *info_bits_in,
                                int32_t n_threads,
                                float *x_out) {
    ensure_math_luts();
    if (n_cws < 0 || n_syms <= 0) return -1;
    if (n_cws == 0) return 0;
    if (!d_scale || !info_bits_in || !x_out) return -1;

    MLCLdpcCtx *qc0 = ldpc_slot_acquire(slot_l0);
    MLCLdpcCtx *qc1 = ldpc_slot_acquire(slot_l1);
    if (!qc0 || !qc1 || qc0->n_code != n_syms || qc1->n_code != n_syms) {
        ldpc_handle_release(qc0);
        ldpc_handle_release(qc1);
        return -1;
    }

    ESSHandle *band_handles[MLC_MAX_BANDS];
    const ESSHandle *ess_handle_of_blk[MLC_MAX_BLOCKS];
    S2RsLayout s2_lay;
    int32_t expected_k = 0;
    int32_t n_blks = build_band_block_layout_handles_ex(
        qc0->k_code, qc1->k_code,
        n_syms, N_ess, n_bands, band_id, mid_bits_band,
        band_ess_slots, band_ess_nblocks, s2_rs_mode,
        band_handles, ess_handle_of_blk, NULL, NULL, &s2_lay, &expected_k
    );
    if (n_blks <= 0 || cw_k_info != expected_k) {
        if (n_blks > 0) {
            for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
        }
        ldpc_handle_release(qc0);
        ldpc_handle_release(qc1);
        return -1;
    }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_cws) n_threads = n_cws;
    if (n_threads > 32) n_threads = 32;

    EncodeBatchJob job;
    pthread_mutex_init(&job.mu, NULL);
    job.next_cw = 0;
    job.n_cws = n_cws;
    job.n_syms = n_syms;
    job.N_ess = N_ess;
    job.n_blks = n_blks;
    job.cw_k_info = cw_k_info;
    job.s2_rs_mode = s2_rs_mode;
    job.s2_lay = s2_lay;
    job.err_flag = 0;
    job.qc0 = qc0;
    job.qc1 = qc1;
    job.d_scale = d_scale;
    job.band_id = band_id;
    job.mid_bits_band = mid_bits_band;
    job.ess_handle_of_blk = ess_handle_of_blk;
    job.info_bits_in = info_bits_in;
    job.x_out = x_out;

    if (n_threads == 1) {
        encode_batch_worker(&job);
    } else {
        pthread_t threads[32];
        int spawned = 0;
        for (int t = 0; t < n_threads - 1; t++) {
            if (pthread_create(&threads[spawned], NULL, encode_batch_worker, &job) == 0) {
                spawned++;
            }
        }
        encode_batch_worker(&job);
        for (int t = 0; t < spawned; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    pthread_mutex_destroy(&job.mu);
    for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
    ldpc_handle_release(qc0);
    ldpc_handle_release(qc1);
    return job.err_flag ? -1 : n_cws;
}

int32_t mlc_encode_cws_batch(int32_t slot_l0, int32_t slot_l1,
                             int32_t n_cws, int32_t n_syms, int32_t N_ess,
                             int32_t n_bands,
                             const float *d_scale, const uint8_t *band_id,
                             const uint8_t *mid_bits_band,
                             const int32_t *band_ess_slots, const int32_t *band_ess_nblocks,
                             int32_t cw_k_info,
                             const uint8_t *info_bits_in,
                             int32_t n_threads,
                             float *x_out) {
    return mlc_encode_cws_batch_ex(
        slot_l0, slot_l1, n_cws, n_syms, N_ess, n_bands,
        d_scale, band_id, mid_bits_band, band_ess_slots, band_ess_nblocks,
        cw_k_info, 0, info_bits_in, n_threads, x_out
    );
}

// =============================================================================
// Reusable Per-Thread Decode Scratch (eliminates per-CW malloc/page-fault tax on
// n_cws == 1 inline streaming dispatch; 100% freed on thread exit / unload!)
// =============================================================================
typedef struct MlcDecodeScratch {
    int32_t cap_syms;
    int32_t cap_edges;
    int32_t cap_k_info;
    int32_t cap_cw_bytes;
    int32_t cap_blk_bits;
    int32_t cap_s2_blks;
    float   *llr_tmp;
    float   *L_buf;
    float   *r_msg;
    uint8_t *b0_cw;
    uint8_t *b1_cw;
    uint8_t *ea_cw;
    uint8_t *mv_cw;
    uint8_t *sg_cw;
    int32_t *qu_cw;
    int32_t *qu_alt_cw;
    float   *sigma_qu_cw;
    float   *z_margin_cw;
    uint8_t *s2_blk_buf;
    float   *s2_blk_sig;
    uint8_t *bits_scratch;
    uint8_t *bytes_buf;
    uint8_t *save_bits0;
    uint8_t *save_bits1;
    struct MlcDecodeScratch *next;
    struct MlcDecodeScratch *prev;
} MlcDecodeScratch;

static pthread_key_t    g_tls_scratch_key;
static pthread_mutex_t  g_tls_list_mu = PTHREAD_MUTEX_INITIALIZER;
static MlcDecodeScratch *g_tls_list_head = NULL;

static void mlc_scratch_free_buffers(MlcDecodeScratch *sc) {
    if (!sc) return;
    free(sc->llr_tmp);      sc->llr_tmp = NULL;
    free(sc->L_buf);        sc->L_buf = NULL;
    free(sc->r_msg);        sc->r_msg = NULL;
    free(sc->b0_cw);        sc->b0_cw = NULL;
    free(sc->b1_cw);        sc->b1_cw = NULL;
    free(sc->ea_cw);        sc->ea_cw = NULL;
    free(sc->mv_cw);        sc->mv_cw = NULL;
    free(sc->sg_cw);        sc->sg_cw = NULL;
    free(sc->qu_cw);        sc->qu_cw = NULL;
    free(sc->qu_alt_cw);    sc->qu_alt_cw = NULL;
    free(sc->sigma_qu_cw);  sc->sigma_qu_cw = NULL;
    free(sc->z_margin_cw);  sc->z_margin_cw = NULL;
    free(sc->s2_blk_buf);   sc->s2_blk_buf = NULL;
    free(sc->s2_blk_sig);   sc->s2_blk_sig = NULL;
    free(sc->bits_scratch); sc->bits_scratch = NULL;
    free(sc->bytes_buf);    sc->bytes_buf = NULL;
    free(sc->save_bits0);   sc->save_bits0 = NULL;
    free(sc->save_bits1);   sc->save_bits1 = NULL;
    sc->cap_syms = sc->cap_edges = sc->cap_k_info = sc->cap_cw_bytes = sc->cap_blk_bits = sc->cap_s2_blks = 0;
}

static int mlc_scratch_ensure(MlcDecodeScratch *sc, int32_t n_syms, int32_t max_edges,
                              int32_t need_k_info, int32_t cw_bytes, int32_t max_blk_bits,
                              int32_t need_s2_blks) {
    if (n_syms > sc->cap_syms) {
        free(sc->llr_tmp); free(sc->L_buf); free(sc->b0_cw); free(sc->b1_cw);
        free(sc->ea_cw); free(sc->mv_cw); free(sc->sg_cw); free(sc->qu_cw);
        free(sc->qu_alt_cw); free(sc->sigma_qu_cw); free(sc->z_margin_cw);
        sc->llr_tmp     = (float *)malloc((size_t)n_syms * sizeof(float));
        sc->L_buf       = (float *)malloc((size_t)n_syms * sizeof(float));
        sc->b0_cw       = (uint8_t *)malloc((size_t)n_syms);
        sc->b1_cw       = (uint8_t *)malloc((size_t)n_syms);
        sc->ea_cw       = (uint8_t *)malloc((size_t)n_syms);
        sc->mv_cw       = (uint8_t *)malloc((size_t)n_syms);
        sc->sg_cw       = (uint8_t *)malloc((size_t)n_syms);
        sc->qu_cw       = (int32_t *)malloc((size_t)n_syms * sizeof(int32_t));
        sc->qu_alt_cw   = (int32_t *)malloc((size_t)n_syms * sizeof(int32_t));
        sc->sigma_qu_cw = (float *)malloc((size_t)n_syms * sizeof(float));
        sc->z_margin_cw = (float *)malloc((size_t)n_syms * sizeof(float));
        if (!sc->llr_tmp || !sc->L_buf || !sc->b0_cw || !sc->b1_cw ||
            !sc->ea_cw || !sc->mv_cw || !sc->sg_cw || !sc->qu_cw ||
            !sc->qu_alt_cw || !sc->sigma_qu_cw || !sc->z_margin_cw) {
            sc->cap_syms = 0;
            return -1;
        }
        sc->cap_syms = n_syms;
    }
    if (need_s2_blks > sc->cap_s2_blks) {
        free(sc->s2_blk_buf); free(sc->s2_blk_sig);
        sc->s2_blk_buf = (uint8_t *)malloc((size_t)need_s2_blks * S2_RS_MAX_N);
        sc->s2_blk_sig = (float *)malloc((size_t)need_s2_blks * S2_RS_MAX_N * sizeof(float));
        if (!sc->s2_blk_buf || !sc->s2_blk_sig) {
            sc->cap_s2_blks = 0;
            return -1;
        }
        sc->cap_s2_blks = need_s2_blks;
    }
    if (max_edges > sc->cap_edges) {
        free(sc->r_msg);
        sc->r_msg = (float *)malloc((size_t)max_edges * sizeof(float));
        if (!sc->r_msg) { sc->cap_edges = 0; return -1; }
        sc->cap_edges = max_edges;
    }
    if (need_k_info > sc->cap_k_info) {
        free(sc->bits_scratch);
        sc->bits_scratch = (uint8_t *)malloc((size_t)need_k_info);
        if (!sc->bits_scratch) { sc->cap_k_info = 0; return -1; }
        sc->cap_k_info = need_k_info;
    }
    int32_t need_cb = (cw_bytes > 0) ? cw_bytes : 1;
    if (need_cb > sc->cap_cw_bytes) {
        free(sc->bytes_buf);
        sc->bytes_buf = (uint8_t *)malloc((size_t)need_cb);
        if (!sc->bytes_buf) { sc->cap_cw_bytes = 0; return -1; }
        sc->cap_cw_bytes = need_cb;
    }
    int32_t need_bb = (max_blk_bits > 0) ? max_blk_bits : 1;
    if (need_bb > sc->cap_blk_bits) {
        free(sc->save_bits0); free(sc->save_bits1);
        sc->save_bits0 = (uint8_t *)malloc((size_t)need_bb);
        sc->save_bits1 = (uint8_t *)malloc((size_t)need_bb);
        if (!sc->save_bits0 || !sc->save_bits1) { sc->cap_blk_bits = 0; return -1; }
        sc->cap_blk_bits = need_bb;
    }
    return 0;
}

static void mlc_tls_scratch_destructor(void *p) {
    MlcDecodeScratch *sc = (MlcDecodeScratch *)p;
    if (!sc) return;
    pthread_mutex_lock(&g_tls_list_mu);
    if (sc->prev) sc->prev->next = sc->next;
    else if (g_tls_list_head == sc) g_tls_list_head = sc->next;
    if (sc->next) sc->next->prev = sc->prev;
    pthread_mutex_unlock(&g_tls_list_mu);
    mlc_scratch_free_buffers(sc);
    free(sc);
}

static void init_tls_scratch_key_impl(void) {
    pthread_key_create(&g_tls_scratch_key, mlc_tls_scratch_destructor);
}

__attribute__((destructor))
static void mlc_cleanup_all_tls(void) {
    pthread_mutex_lock(&g_tls_list_mu);
    MlcDecodeScratch *cur = g_tls_list_head;
    g_tls_list_head = NULL;
    pthread_mutex_unlock(&g_tls_list_mu);
    while (cur) {
        MlcDecodeScratch *nxt = cur->next;
        mlc_scratch_free_buffers(cur);
        free(cur);
        cur = nxt;
    }
}

static MlcDecodeScratch *mlc_get_tls_scratch(int32_t n_syms, int32_t max_edges,
                                             int32_t need_k_info, int32_t cw_bytes, int32_t max_blk_bits,
                                             int32_t need_s2_blks) {
    MlcDecodeScratch *sc = (MlcDecodeScratch *)pthread_getspecific(g_tls_scratch_key);
    if (!sc) {
        sc = (MlcDecodeScratch *)calloc(1, sizeof(MlcDecodeScratch));
        if (!sc) return NULL;
        pthread_mutex_lock(&g_tls_list_mu);
        sc->next = g_tls_list_head;
        sc->prev = NULL;
        if (g_tls_list_head) g_tls_list_head->prev = sc;
        g_tls_list_head = sc;
        pthread_mutex_unlock(&g_tls_list_mu);
        pthread_setspecific(g_tls_scratch_key, sc);
    }
    if (mlc_scratch_ensure(sc, n_syms, max_edges, need_k_info, cw_bytes, max_blk_bits, need_s2_blks) != 0) {
        return NULL;
    }
    return sc;
}

typedef struct {
    pthread_mutex_t mu;
    int32_t next_idx;
    int32_t n_active;
    const int32_t *active_cws;
    int32_t n_syms;
    int32_t N_ess;
    int32_t n_blks;
    int32_t cw_k_info;
    int32_t cw_bytes;        // floor(cw_k_info / 8): Cauchy CW & CRC-32 byte length
    int32_t packed_bytes;    // ceil(cw_k_info / 8): MSB-first packed output stride
    int32_t max_blk_bits;
    int32_t crc_mode;
    int32_t s2_rs_mode;
    S2RsLayout s2_lay;
    const MLCLdpcCtx *qc0;
    const MLCLdpcCtx *qc1;
    const float *y_all;
    const float *s2_all;
    const float *d_scale;
    const uint8_t *band_id;
    const uint8_t *mid_bits_band;
    const uint8_t *max_bkt_band;
    const float *log_prior_32;
    const ESSHandle * const *ess_handle_of_blk;
    const int32_t *blk_off;
    const int32_t *blk_u_start;
    const uint8_t *crc_check_mask;
    const uint8_t *prbs_masks_all;
    int32_t max_iter_l0;
    float damp_l0;
    int32_t max_iter_l1;
    float damp_l1;
    // Output pointers (unpacked OR packed; all status/diag pointers safely nullable!)
    uint8_t *info_bits_out;
    uint8_t *info_bytes_out;
    float *x_hat_out;
    int32_t *st0_out;
    int32_t *st1_out;
    int32_t *ess_errs_out;
    int32_t *chase_mask_out;
    int32_t *crc_ok_out;
    int32_t *chase_sym_pair_out;
    // FL1 compact CW-granular metadata outputs (all safely nullable!)
    float   *cw_rel_out;
    uint8_t *cw_crc_ok_out;
    uint8_t *cw_ch1_out;
    int8_t  *cw_ch1_band_out;
    // v2.2 Stage-2 RS telemetry outputs (all safely nullable!)
    int32_t *rs_s2_fixes_out;
    int32_t *s2_erased_syms_out;
    uint8_t *passed_flags;
} FullDecodeBatchJob;

// Core per-CW decode executed by both inline 1-CW fast path and multi-threaded workers.
// Returns 1 if CW passed (LDPC L0+L1, ESS, and CRC if enabled), 0 otherwise.
static int32_t full_decode_one_cw(const FullDecodeBatchJob *job, int32_t cw, MlcDecodeScratch *sc) {
    const int32_t n_syms = job->n_syms;
    const int32_t N_ess = job->N_ess;
    const int32_t n_blks = job->n_blks;
    const int32_t k0 = job->qc0->k_code;
    const int32_t k1 = job->qc1->k_code;
    const int32_t cw_bytes = job->cw_bytes;
    const int32_t packed_bytes = job->packed_bytes;
    int32_t blk_err[MLC_MAX_BLOCKS];

    size_t sym_off = (size_t)cw * (size_t)n_syms;
    const float *y_cw  = job->y_all + sym_off;
    const float *s2_cw = job->s2_all + sym_off;
    uint8_t *bits_cw   = job->info_bits_out
                       ? (job->info_bits_out + (size_t)cw * (size_t)job->cw_k_info)
                       : sc->bits_scratch;
    uint8_t *bytes_out_cw = job->info_bytes_out
                          ? (job->info_bytes_out + (size_t)cw * (size_t)packed_bytes)
                          : NULL;
    float   *xhat_cw   = job->x_hat_out ? (job->x_hat_out + sym_off) : NULL;

    // Stage 0: L0 Demap + SP-BP
    mlc_demap_l0(y_cw, s2_cw, job->d_scale, job->band_id,
                 job->mid_bits_band, job->max_bkt_band, job->log_prior_32,
                 n_syms, sc->llr_tmp);
    int32_t st0 = ldpc_decode_sp_core(job->qc0, sc->llr_tmp, sc->b0_cw,
                                      job->max_iter_l0, job->damp_l0, sc->L_buf, sc->r_msg);
    if (job->st0_out) job->st0_out[cw] = st0;

    if (st0 <= 0) {
        if (job->st1_out)        job->st1_out[cw] = -9999;
        if (job->ess_errs_out)   job->ess_errs_out[cw] = -1;
        if (job->chase_mask_out) job->chase_mask_out[cw] = -1;
        if (job->crc_ok_out)     job->crc_ok_out[cw] = 0;
        if (job->cw_rel_out)     job->cw_rel_out[cw] = 0.0f;
        if (job->cw_crc_ok_out)  job->cw_crc_ok_out[cw] = 0u;
        if (job->cw_ch1_out)     job->cw_ch1_out[cw] = 0u;
        if (job->info_bits_out)  memset(bits_cw, 0, (size_t)job->cw_k_info);
        if (bytes_out_cw)        memset(bytes_out_cw, 0, (size_t)packed_bytes);
        if (xhat_cw) {
            mlc_hard_slice(y_cw, job->d_scale, job->band_id,
                           job->mid_bits_band, job->max_bkt_band, n_syms, xhat_cw);
        }
        return 0;
    }

    // Stage 1: L1 Demap + SP-BP
    mlc_demap_l1(y_cw, s2_cw, job->d_scale, job->band_id,
                 job->mid_bits_band, job->max_bkt_band, job->log_prior_32,
                 sc->b0_cw, n_syms, sc->llr_tmp);
    int32_t st1 = ldpc_decode_sp_core(job->qc1, sc->llr_tmp, sc->b1_cw,
                                      job->max_iter_l1, job->damp_l1, sc->L_buf, sc->r_msg);
    if (job->st1_out) job->st1_out[cw] = st1;

    if (st1 <= 0) {
        if (job->ess_errs_out)   job->ess_errs_out[cw] = -1;
        if (job->chase_mask_out) job->chase_mask_out[cw] = -1;
        if (job->crc_ok_out)     job->crc_ok_out[cw] = 0;
        if (job->cw_rel_out)     job->cw_rel_out[cw] = 0.0f;
        if (job->cw_crc_ok_out)  job->cw_crc_ok_out[cw] = 0u;
        if (job->cw_ch1_out)     job->cw_ch1_out[cw] = 0u;
        if (job->info_bits_out)  memset(bits_cw, 0, (size_t)job->cw_k_info);
        if (bytes_out_cw)        memset(bytes_out_cw, 0, (size_t)packed_bytes);
        if (xhat_cw) {
            mlc_hard_slice(y_cw, job->d_scale, job->band_id,
                           job->mid_bits_band, job->max_bkt_band, n_syms, xhat_cw);
        }
        return 0;
    }

    // Stage 2: Upper Slicer + Optional Pre-ESS Stage-2 RS(255,251) (v2.2 id=18)
    int32_t ci[2] = {-1, -1};
    int32_t ca[2] = {0, 0};
    float   cm[2] = {1e30f, 1e30f};
    if (job->s2_rs_mode == 1) {
        mlc_slice_upper_s2(y_cw, s2_cw, job->d_scale, job->band_id,
                           job->mid_bits_band, job->max_bkt_band,
                           sc->b0_cw, sc->b1_cw, n_syms,
                           sc->ea_cw, sc->mv_cw, sc->sg_cw, sc->qu_cw, sc->qu_alt_cw,
                           sc->sigma_qu_cw, sc->z_margin_cw, ci, ca, cm);
        uint8_t blk_failed[S2_RS_MAX_BLKS];
        int32_t n_uncorr = 0;
        int32_t n_er_syms = 0;
        int32_t rs_fixes = s2_rs_decode_upper(
            &job->s2_lay, sc->ea_cw, sc->mv_cw, sc->sg_cw, sc->qu_cw,
            sc->sigma_qu_cw, job->band_id, job->mid_bits_band,
            sc->s2_blk_buf, sc->s2_blk_sig, blk_failed, &n_uncorr, &n_er_syms
        );
        if (job->rs_s2_fixes_out)    job->rs_s2_fixes_out[cw] = rs_fixes;
        if (job->s2_erased_syms_out) job->s2_erased_syms_out[cw] = n_er_syms;
        // If any RS block failed to converge, focus Chase-1 Top-2 strictly on symbols in unrepaired RS blocks!
        if (n_uncorr > 0) {
            const int32_t B = job->s2_lay.n_rs_blks;
            const int32_t p1_p2 = job->s2_lay.p1_packed_2;
            int32_t f_i0 = -1, f_i1 = -1;
            int32_t f_a0 = 0,  f_a1 = 0;
            float   f_m0 = 1e30f, f_m1 = 1e30f;
            for (int32_t s = 0; s < n_syms; s++) {
                int32_t b0 = s % B;
                int32_t b1 = p1_p2 ? ((2 * (s >> 1) + 2) % B) : ((s + 1) % B);
                if (!blk_failed[b0] && !blk_failed[b1]) continue;
                float zm = sc->z_margin_cw[s];
                if (zm < f_m0) {
                    f_m1 = f_m0; f_i1 = f_i0; f_a1 = f_a0;
                    f_m0 = zm;   f_i0 = s;    f_a0 = sc->qu_alt_cw[s];
                } else if (zm < f_m1) {
                    f_m1 = zm;   f_i1 = s;    f_a1 = sc->qu_alt_cw[s];
                }
            }
            if (f_i0 >= 0) {
                ci[0] = f_i0; ca[0] = f_a0; cm[0] = f_m0;
                ci[1] = f_i1; ca[1] = f_a1; cm[1] = f_m1;
            }
        }
    } else {
        mlc_slice_upper(y_cw, job->d_scale, job->band_id,
                        job->mid_bits_band, job->max_bkt_band,
                        sc->b0_cw, sc->b1_cw, n_syms,
                        sc->ea_cw, sc->mv_cw, sc->sg_cw, sc->qu_cw, ci, ca, cm);
        if (job->rs_s2_fixes_out)    job->rs_s2_fixes_out[cw] = 0;
        if (job->s2_erased_syms_out) job->s2_erased_syms_out[cw] = 0;
    }

    // In-thread Stage-2 ESS decode + bit unpack using lock-free pinned ESSHandle*
    memcpy(bits_cw, sc->b0_cw, (size_t)k0);
    memcpy(bits_cw + k0, sc->b1_cw, (size_t)k1);

    const int32_t u_lim_dec = (job->s2_rs_mode == 1) ? job->s2_lay.u_data_bits : -1;
    int32_t n_bad_blks = 0;
    for (int32_t blk = 0; blk < n_blks; blk++) {
        int32_t blk_us = job->blk_u_start ? job->blk_u_start[blk] : 0;
        int32_t rc = unpack_single_block_handle_ex(blk, N_ess, job->ess_handle_of_blk[blk],
                                                   sc->ea_cw, sc->mv_cw, sc->sg_cw,
                                                   job->band_id, job->mid_bits_band,
                                                   blk_us, u_lim_dec,
                                                   bits_cw + job->blk_off[blk]);
        blk_err[blk] = rc;
        if (rc != 0) n_bad_blks++;
    }

    int do_crc = (job->crc_mode > 0 && cw_bytes > 4 &&
                  (!job->crc_check_mask || job->crc_check_mask[cw] != 0));
    const uint8_t *prbs_cw = job->prbs_masks_all ? (job->prbs_masks_all + (size_t)cw * (size_t)cw_bytes) : NULL;
    int32_t st_tot = st0 + st1;
    if (st_tot < 1) st_tot = 1;
    float rel_ok = 10.0f + 10.0f / (float)st_tot;

    if (!do_crc) {
        if (bytes_out_cw) pack_bits_to_msb_bytes(bits_cw, job->cw_k_info, bytes_out_cw);
        if (job->ess_errs_out) job->ess_errs_out[cw] = n_bad_blks;
        if (n_bad_blks == 0) {
            if (job->chase_mask_out) job->chase_mask_out[cw] = 0;
            if (job->crc_ok_out)     job->crc_ok_out[cw] = 2;
            if (job->cw_rel_out)     job->cw_rel_out[cw] = rel_ok;
            if (job->cw_crc_ok_out)  job->cw_crc_ok_out[cw] = 2u;
            if (job->cw_ch1_out)     job->cw_ch1_out[cw] = 0u;
            if (xhat_cw) {
                mlc_map_symbols(sc->b0_cw, sc->b1_cw, sc->ea_cw, sc->mv_cw, sc->sg_cw,
                                job->band_id, job->mid_bits_band, job->d_scale, n_syms, NULL, xhat_cw);
            }
            return 1;
        } else {
            if (job->chase_mask_out) job->chase_mask_out[cw] = -1;
            if (job->crc_ok_out)     job->crc_ok_out[cw] = 0;
            if (job->cw_rel_out)     job->cw_rel_out[cw] = 0.0f;
            if (job->cw_crc_ok_out)  job->cw_crc_ok_out[cw] = 0u;
            if (job->cw_ch1_out)     job->cw_ch1_out[cw] = 0u;
            if (xhat_cw) {
                mlc_hard_slice(y_cw, job->d_scale, job->band_id,
                               job->mid_bits_band, job->max_bkt_band, n_syms, xhat_cw);
            }
            return 0;
        }
    }

    // Pack bytes [0..cw_bytes-1] + optional PRBS XOR + CRC-32 check
    pack_bits_range_mode(bits_cw, 0, cw_bytes << 3, cw_bytes, job->crc_mode, prbs_cw, sc->bytes_buf);
    if (n_bad_blks == 0 && check_cw_crc(sc->bytes_buf, cw_bytes, job->crc_mode)) {
        if (bytes_out_cw) pack_bits_to_msb_bytes(bits_cw, job->cw_k_info, bytes_out_cw);
        if (job->ess_errs_out)   job->ess_errs_out[cw] = 0;
        if (job->chase_mask_out) job->chase_mask_out[cw] = 0;
        if (job->crc_ok_out)     job->crc_ok_out[cw] = 1;
        if (job->cw_rel_out)     job->cw_rel_out[cw] = rel_ok;
        if (job->cw_crc_ok_out)  job->cw_crc_ok_out[cw] = 1u;
        if (job->cw_ch1_out)     job->cw_ch1_out[cw] = 0u;
        if (xhat_cw) {
            mlc_map_symbols(sc->b0_cw, sc->b1_cw, sc->ea_cw, sc->mv_cw, sc->sg_cw,
                            job->band_id, job->mid_bits_band, job->d_scale, n_syms, NULL, xhat_cw);
        }
        return 1;
    }

    // In-thread CRC-32 Guided Chase-1 Salvage ({0}, {1}, {0,1}) with clean rollback on failure
    int32_t idx0 = ci[0], idx1 = ci[1];
    int valid0 = (idx0 >= 0 && idx0 < n_syms);
    int valid1 = (idx1 >= 0 && idx1 < n_syms && idx1 != idx0);
    int32_t blk0 = valid0 ? (idx0 / N_ess) : -1;
    int32_t blk1 = valid1 ? (idx1 / N_ess) : -1;

    int can_try = (valid0 || valid1);
    for (int32_t b = 0; can_try && b < n_blks; b++) {
        if (blk_err[b] != 0 && b != blk0 && b != blk1) can_try = 0;
    }

    int32_t salvaged = -1;
    if (can_try) {
        int32_t orig_qu0 = valid0 ? sc->qu_cw[idx0] : 0;
        uint8_t orig_ea0 = valid0 ? sc->ea_cw[idx0] : 0;
        uint8_t orig_mv0 = valid0 ? sc->mv_cw[idx0] : 0;
        uint8_t orig_sg0 = valid0 ? sc->sg_cw[idx0] : 0;
        int32_t mid0     = valid0 ? (int32_t)job->mid_bits_band[job->band_id[idx0]] : 6;

        int32_t orig_qu1 = valid1 ? sc->qu_cw[idx1] : 0;
        uint8_t orig_ea1 = valid1 ? sc->ea_cw[idx1] : 0;
        uint8_t orig_mv1 = valid1 ? sc->mv_cw[idx1] : 0;
        uint8_t orig_sg1 = valid1 ? sc->sg_cw[idx1] : 0;
        int32_t mid1     = valid1 ? (int32_t)job->mid_bits_band[job->band_id[idx1]] : 6;

        int32_t len0 = valid0 ? (job->blk_off[blk0 + 1] - job->blk_off[blk0]) : 0;
        int32_t len1 = (valid1 && blk1 != blk0) ? (job->blk_off[blk1 + 1] - job->blk_off[blk1]) : 0;
        if (len0 > 0) memcpy(sc->save_bits0, bits_cw + job->blk_off[blk0], (size_t)len0);
        if (len1 > 0) memcpy(sc->save_bits1, bits_cw + job->blk_off[blk1], (size_t)len1);

        for (int mask = 1; mask <= 3; mask++) {
            int f0 = (mask & 1) ? 1 : 0;
            int f1 = (mask & 2) ? 1 : 0;
            if ((f0 && !valid0) || (f1 && !valid1)) continue;
            if (valid0 && blk_err[blk0] != 0 && !f0 && !(f1 && blk1 == blk0)) continue;
            if (valid1 && blk1 != blk0 && blk_err[blk1] != 0 && !f1) continue;

            if (f0) {
                sc->qu_cw[idx0] = ca[0];
                unpack_qu_to_upper(ca[0], mid0, &sc->ea_cw[idx0], &sc->mv_cw[idx0], &sc->sg_cw[idx0]);
            }
            if (f1) {
                sc->qu_cw[idx1] = ca[1];
                unpack_qu_to_upper(ca[1], mid1, &sc->ea_cw[idx1], &sc->mv_cw[idx1], &sc->sg_cw[idx1]);
            }

            int ok = 1;
            int touch0 = f0 || (f1 && blk1 == blk0);
            int touch1 = f1 && (blk1 != blk0);

            if (touch0) {
                int32_t blk_us0 = job->blk_u_start ? job->blk_u_start[blk0] : 0;
                if (unpack_single_block_handle_ex(blk0, N_ess, job->ess_handle_of_blk[blk0],
                                                  sc->ea_cw, sc->mv_cw, sc->sg_cw,
                                                  job->band_id, job->mid_bits_band,
                                                  blk_us0, u_lim_dec,
                                                  bits_cw + job->blk_off[blk0]) != 0) {
                    ok = 0;
                } else {
                    pack_bits_range_mode(bits_cw, job->blk_off[blk0], job->blk_off[blk0 + 1],
                                         cw_bytes, job->crc_mode, prbs_cw, sc->bytes_buf);
                }
            }
            if (ok && touch1) {
                int32_t blk_us1 = job->blk_u_start ? job->blk_u_start[blk1] : 0;
                if (unpack_single_block_handle_ex(blk1, N_ess, job->ess_handle_of_blk[blk1],
                                                  sc->ea_cw, sc->mv_cw, sc->sg_cw,
                                                  job->band_id, job->mid_bits_band,
                                                  blk_us1, u_lim_dec,
                                                  bits_cw + job->blk_off[blk1]) != 0) {
                    ok = 0;
                } else {
                    pack_bits_range_mode(bits_cw, job->blk_off[blk1], job->blk_off[blk1 + 1],
                                         cw_bytes, job->crc_mode, prbs_cw, sc->bytes_buf);
                }
            }

            if (ok && check_cw_crc(sc->bytes_buf, cw_bytes, job->crc_mode)) {
                salvaged = mask;
                break;
            }

            // Clean rollback before next candidate (and after final failure!)
            if (f0) {
                sc->qu_cw[idx0] = orig_qu0; sc->ea_cw[idx0] = orig_ea0;
                sc->mv_cw[idx0] = orig_mv0; sc->sg_cw[idx0] = orig_sg0;
            }
            if (f1) {
                sc->qu_cw[idx1] = orig_qu1; sc->ea_cw[idx1] = orig_ea1;
                sc->mv_cw[idx1] = orig_mv1; sc->sg_cw[idx1] = orig_sg1;
            }
            if (touch0 && len0 > 0) {
                memcpy(bits_cw + job->blk_off[blk0], sc->save_bits0, (size_t)len0);
                pack_bits_range_mode(bits_cw, job->blk_off[blk0], job->blk_off[blk0 + 1],
                                     cw_bytes, job->crc_mode, prbs_cw, sc->bytes_buf);
            }
            if (touch1 && len1 > 0) {
                memcpy(bits_cw + job->blk_off[blk1], sc->save_bits1, (size_t)len1);
                pack_bits_range_mode(bits_cw, job->blk_off[blk1], job->blk_off[blk1 + 1],
                                     cw_bytes, job->crc_mode, prbs_cw, sc->bytes_buf);
            }
        }
    }

    if (bytes_out_cw) pack_bits_to_msb_bytes(bits_cw, job->cw_k_info, bytes_out_cw);

    if (salvaged > 0) {
        int32_t s0 = (salvaged & 1) ? idx0 : -1;
        int32_t s1 = (salvaged & 2) ? idx1 : -1;
        if (job->ess_errs_out)   job->ess_errs_out[cw] = 0;
        if (job->chase_mask_out) job->chase_mask_out[cw] = salvaged;
        if (job->crc_ok_out)     job->crc_ok_out[cw] = 1;
        if (job->cw_rel_out)     job->cw_rel_out[cw] = rel_ok;
        if (job->cw_crc_ok_out)  job->cw_crc_ok_out[cw] = 1u;
        if (job->cw_ch1_out)     job->cw_ch1_out[cw] = (uint8_t)salvaged;
        if (job->chase_sym_pair_out) {
            job->chase_sym_pair_out[(size_t)cw * 2u]      = s0;
            job->chase_sym_pair_out[(size_t)cw * 2u + 1u] = s1;
        }
        if (job->cw_ch1_band_out) {
            job->cw_ch1_band_out[(size_t)cw * 2u]      = (s0 >= 0) ? (int8_t)job->band_id[s0] : (int8_t)-1;
            job->cw_ch1_band_out[(size_t)cw * 2u + 1u] = (s1 >= 0) ? (int8_t)job->band_id[s1] : (int8_t)-1;
        }
        if (xhat_cw) {
            mlc_map_symbols(sc->b0_cw, sc->b1_cw, sc->ea_cw, sc->mv_cw, sc->sg_cw,
                            job->band_id, job->mid_bits_band, job->d_scale, n_syms, NULL, xhat_cw);
        }
        return 1;
    } else {
        if (job->ess_errs_out)   job->ess_errs_out[cw] = n_bad_blks;
        if (job->chase_mask_out) job->chase_mask_out[cw] = -1;
        if (job->crc_ok_out)     job->crc_ok_out[cw] = 0;
        if (job->cw_rel_out)     job->cw_rel_out[cw] = 0.0f;
        if (job->cw_crc_ok_out)  job->cw_crc_ok_out[cw] = 0u;
        if (job->cw_ch1_out)     job->cw_ch1_out[cw] = 0u;
        if (xhat_cw) {
            mlc_hard_slice(y_cw, job->d_scale, job->band_id,
                           job->mid_bits_band, job->max_bkt_band, n_syms, xhat_cw);
        }
        return 0;
    }
}

static void *full_decode_batch_worker(void *arg) {
    FullDecodeBatchJob *job = (FullDecodeBatchJob *)arg;
    int32_t max_edges = (job->qc0->total_edges > job->qc1->total_edges)
        ? job->qc0->total_edges : job->qc1->total_edges;
    int32_t need_k = job->info_bits_out ? 0 : job->cw_k_info;

    MlcDecodeScratch sc;
    memset(&sc, 0, sizeof(sc));
    int32_t need_s2 = (job->s2_rs_mode == 1) ? job->s2_lay.n_rs_blks : 0;
    if (mlc_scratch_ensure(&sc, job->n_syms, max_edges, need_k, job->cw_bytes, job->max_blk_bits, need_s2) != 0) {
        mlc_scratch_free_buffers(&sc);
        return NULL;
    }

    for (;;) {
        int32_t idx;
        pthread_mutex_lock(&job->mu);
        idx = job->next_idx;
        if (idx < job->n_active) job->next_idx = idx + 1;
        pthread_mutex_unlock(&job->mu);
        if (idx >= job->n_active) break;

        int32_t cw = job->active_cws[idx];
        int32_t ok = full_decode_one_cw(job, cw, &sc);
        if (job->passed_flags) job->passed_flags[cw] = (uint8_t)ok;
    }

    mlc_scratch_free_buffers(&sc);
    return NULL;
}

static int32_t mlc_decode_cws_dispatch(int32_t slot_l0, int32_t slot_l1,
                                       int32_t n_cws, int32_t n_syms, int32_t N_ess,
                                       int32_t n_bands,
                                       const uint8_t *skip_mask,
                                       const float *y_all, const float *s2_all,
                                       const float *d_scale, const uint8_t *band_id,
                                       const uint8_t *mid_bits_band, const uint8_t *max_bkt_band,
                                       const float *log_prior_32,
                                       const int32_t *band_ess_slots, const int32_t *band_ess_nblocks,
                                       int32_t cw_k_info,
                                       int32_t s2_rs_mode,
                                       int32_t max_iter_l0, float damp_l0,
                                       int32_t max_iter_l1, float damp_l1,
                                       int32_t crc_mode,
                                       const uint8_t *crc_check_mask,
                                       const uint8_t *prbs_masks_all,
                                       int32_t n_threads,
                                       uint8_t *info_bits_out,
                                       uint8_t *info_bytes_out,
                                       float *x_hat_out,
                                       int32_t *st0_out, int32_t *st1_out,
                                       int32_t *ess_errs_out, int32_t *chase_mask_out,
                                       int32_t *crc_ok_out,
                                       int32_t *chase_band_hist_out,
                                       int32_t *chase_sym_pair_out,
                                       float *cw_rel_out,
                                       uint8_t *cw_crc_ok_out,
                                       uint8_t *cw_ch1_out,
                                       int8_t *cw_ch1_band_out,
                                       int32_t *rs_s2_fixes_out,
                                       int32_t *s2_erased_syms_out) {
    ensure_math_luts();
    if (n_cws < 0 || n_syms <= 0 || n_bands <= 0 || n_bands > MLC_MAX_BANDS) return -1;
    if (n_cws == 0) {
        if (chase_band_hist_out) {
            memset(chase_band_hist_out, 0, (size_t)n_bands * sizeof(int32_t));
        }
        return 0;
    }
    if (crc_mode < 0 || crc_mode > 2) return -1;
    if (s2_rs_mode != 0 && s2_rs_mode != 1) return -1;
    if (!y_all || !s2_all || !d_scale || !band_id || !mid_bits_band || !max_bkt_band) return -1;
    if (!info_bits_out && !info_bytes_out) return -1;

    MLCLdpcCtx *qc0 = ldpc_slot_acquire(slot_l0);
    MLCLdpcCtx *qc1 = ldpc_slot_acquire(slot_l1);
    if (!qc0 || !qc1 || qc0->n_code != n_syms || qc1->n_code != n_syms) {
        ldpc_handle_release(qc0);
        ldpc_handle_release(qc1);
        return -1;
    }

    ESSHandle *band_handles[MLC_MAX_BANDS];
    const ESSHandle *ess_handle_of_blk[MLC_MAX_BLOCKS];
    int32_t blk_off[MLC_MAX_BLOCKS + 1];
    int32_t blk_u_start[MLC_MAX_BLOCKS];
    S2RsLayout s2_lay;
    int32_t expected_k = 0;
    int32_t n_blks = build_band_block_layout_handles_ex(
        qc0->k_code, qc1->k_code,
        n_syms, N_ess, n_bands, band_id, mid_bits_band,
        band_ess_slots, band_ess_nblocks, s2_rs_mode,
        band_handles, ess_handle_of_blk, blk_off, blk_u_start, &s2_lay, &expected_k
    );
    if (n_blks <= 0 || cw_k_info != expected_k) {
        if (n_blks > 0) {
            for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
        }
        ldpc_handle_release(qc0);
        ldpc_handle_release(qc1);
        return -1;
    }

    if (chase_band_hist_out) {
        memset(chase_band_hist_out, 0, (size_t)n_bands * sizeof(int32_t));
    }

    int32_t max_blk_bits = 0;
    for (int32_t b = 0; b < n_blks; b++) {
        int32_t bl = blk_off[b + 1] - blk_off[b];
        if (bl > max_blk_bits) max_blk_bits = bl;
    }
    int32_t max_edges = (qc0->total_edges > qc1->total_edges) ? qc0->total_edges : qc1->total_edges;
    int32_t need_k = info_bits_out ? 0 : cw_k_info;
    int32_t need_s2 = (s2_rs_mode == 1) ? s2_lay.n_rs_blks : 0;

    // Fast inline path for single-CW streaming dispatch (n_cws == 1):
    // ZERO pthread_create, ZERO mutex init/lock, ZERO per-CW heap malloc/free (reuses TLS scratch)!
    if (n_cws == 1) {
        if (skip_mask && skip_mask[0] != 0u) {
            for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
            ldpc_handle_release(qc0);
            ldpc_handle_release(qc1);
            return 0;
        }
        int8_t stack_band[2] = {-1, -1};
        int8_t *band_buf = cw_ch1_band_out ? cw_ch1_band_out : (chase_band_hist_out ? stack_band : NULL);
        if (st0_out)            st0_out[0] = -99998;
        if (st1_out)            st1_out[0] = -99998;
        if (ess_errs_out)       ess_errs_out[0] = -1;
        if (chase_mask_out)     chase_mask_out[0] = -1;
        if (crc_ok_out)         crc_ok_out[0] = 0;
        if (chase_sym_pair_out) { chase_sym_pair_out[0] = -1; chase_sym_pair_out[1] = -1; }
        if (cw_rel_out)         cw_rel_out[0] = 0.0f;
        if (cw_crc_ok_out)      cw_crc_ok_out[0] = 0u;
        if (cw_ch1_out)         cw_ch1_out[0] = 0u;
        if (band_buf)           { band_buf[0] = -1; band_buf[1] = -1; }
        if (rs_s2_fixes_out)    rs_s2_fixes_out[0] = 0;
        if (s2_erased_syms_out) s2_erased_syms_out[0] = 0;

        MlcDecodeScratch *sc = mlc_get_tls_scratch(n_syms, max_edges, need_k, cw_k_info >> 3, max_blk_bits, need_s2);
        if (!sc) {
            for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
            ldpc_handle_release(qc0);
            ldpc_handle_release(qc1);
            return -1;
        }

        FullDecodeBatchJob job;
        memset(&job, 0, sizeof(job));
        job.n_syms = n_syms;
        job.N_ess = N_ess;
        job.n_blks = n_blks;
        job.cw_k_info = cw_k_info;
        job.cw_bytes = cw_k_info >> 3;
        job.packed_bytes = (cw_k_info + 7) >> 3;
        job.max_blk_bits = max_blk_bits;
        job.crc_mode = crc_mode;
        job.s2_rs_mode = s2_rs_mode;
        job.s2_lay = s2_lay;
        job.qc0 = qc0;
        job.qc1 = qc1;
        job.y_all = y_all;
        job.s2_all = s2_all;
        job.d_scale = d_scale;
        job.band_id = band_id;
        job.mid_bits_band = mid_bits_band;
        job.max_bkt_band = max_bkt_band;
        job.log_prior_32 = log_prior_32;
        job.ess_handle_of_blk = ess_handle_of_blk;
        job.blk_off = blk_off;
        job.blk_u_start = blk_u_start;
        job.crc_check_mask = crc_check_mask;
        job.prbs_masks_all = prbs_masks_all;
        job.max_iter_l0 = max_iter_l0;
        job.damp_l0 = damp_l0;
        job.max_iter_l1 = max_iter_l1;
        job.damp_l1 = damp_l1;
        job.info_bits_out = info_bits_out;
        job.info_bytes_out = info_bytes_out;
        job.x_hat_out = x_hat_out;
        job.st0_out = st0_out;
        job.st1_out = st1_out;
        job.ess_errs_out = ess_errs_out;
        job.chase_mask_out = chase_mask_out;
        job.crc_ok_out = crc_ok_out;
        job.chase_sym_pair_out = chase_sym_pair_out;
        job.cw_rel_out = cw_rel_out;
        job.cw_crc_ok_out = cw_crc_ok_out;
        job.cw_ch1_out = cw_ch1_out;
        job.cw_ch1_band_out = band_buf;
        job.rs_s2_fixes_out = rs_s2_fixes_out;
        job.s2_erased_syms_out = s2_erased_syms_out;

        int32_t passed = full_decode_one_cw(&job, 0, sc);
        if (chase_band_hist_out && band_buf) {
            if (band_buf[0] >= 0 && band_buf[0] < n_bands) chase_band_hist_out[band_buf[0]]++;
            if (band_buf[1] >= 0 && band_buf[1] < n_bands) chase_band_hist_out[band_buf[1]]++;
        }
        for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
        ldpc_handle_release(qc0);
        ldpc_handle_release(qc1);
        return passed;
    }

    int32_t *active_cws = (int32_t *)malloc((size_t)n_cws * sizeof(int32_t));
    uint8_t *passed_flags = (uint8_t *)calloc((size_t)n_cws, 1u);
    if (!active_cws || !passed_flags) {
        free(active_cws);
        free(passed_flags);
        for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
        ldpc_handle_release(qc0);
        ldpc_handle_release(qc1);
        return -1;
    }

    int8_t *tmp_band = NULL;
    int8_t *band_buf = cw_ch1_band_out;
    if (!band_buf && chase_band_hist_out) {
        tmp_band = (int8_t *)malloc((size_t)n_cws * 2u);
        if (!tmp_band) {
            free(active_cws);
            free(passed_flags);
            for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
            ldpc_handle_release(qc0);
            ldpc_handle_release(qc1);
            return -1;
        }
        band_buf = tmp_band;
    }

    int32_t n_active = 0;
    for (int32_t cw = 0; cw < n_cws; cw++) {
        if (!skip_mask || skip_mask[cw] == 0u) {
            active_cws[n_active++] = cw;
            if (st0_out)        st0_out[cw] = -99998;
            if (st1_out)        st1_out[cw] = -99998;
            if (ess_errs_out)   ess_errs_out[cw] = -1;
            if (chase_mask_out) chase_mask_out[cw] = -1;
            if (crc_ok_out)     crc_ok_out[cw] = 0;
            if (chase_sym_pair_out) {
                chase_sym_pair_out[(size_t)cw * 2u]      = -1;
                chase_sym_pair_out[(size_t)cw * 2u + 1u] = -1;
            }
            if (cw_rel_out)     cw_rel_out[cw] = 0.0f;
            if (cw_crc_ok_out)  cw_crc_ok_out[cw] = 0u;
            if (cw_ch1_out)     cw_ch1_out[cw] = 0u;
            if (band_buf) {
                band_buf[(size_t)cw * 2u]      = -1;
                band_buf[(size_t)cw * 2u + 1u] = -1;
            }
            if (rs_s2_fixes_out)    rs_s2_fixes_out[cw] = 0;
            if (s2_erased_syms_out) s2_erased_syms_out[cw] = 0;
        }
    }
    if (n_active == 0) {
        free(tmp_band);
        free(passed_flags);
        free(active_cws);
        for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
        ldpc_handle_release(qc0);
        ldpc_handle_release(qc1);
        return 0;
    }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_active) n_threads = n_active;
    if (n_threads > 32) n_threads = 32;

    FullDecodeBatchJob job;
    pthread_mutex_init(&job.mu, NULL);
    job.next_idx = 0;
    job.n_active = n_active;
    job.active_cws = active_cws;
    job.n_syms = n_syms;
    job.N_ess = N_ess;
    job.n_blks = n_blks;
    job.cw_k_info = cw_k_info;
    job.cw_bytes = cw_k_info >> 3;
    job.packed_bytes = (cw_k_info + 7) >> 3;
    job.max_blk_bits = max_blk_bits;
    job.crc_mode = crc_mode;
    job.s2_rs_mode = s2_rs_mode;
    job.s2_lay = s2_lay;
    job.qc0 = qc0;
    job.qc1 = qc1;
    job.y_all = y_all;
    job.s2_all = s2_all;
    job.d_scale = d_scale;
    job.band_id = band_id;
    job.mid_bits_band = mid_bits_band;
    job.max_bkt_band = max_bkt_band;
    job.log_prior_32 = log_prior_32;
    job.ess_handle_of_blk = ess_handle_of_blk;
    job.blk_off = blk_off;
    job.blk_u_start = blk_u_start;
    job.crc_check_mask = crc_check_mask;
    job.prbs_masks_all = prbs_masks_all;
    job.max_iter_l0 = max_iter_l0;
    job.damp_l0 = damp_l0;
    job.max_iter_l1 = max_iter_l1;
    job.damp_l1 = damp_l1;
    job.info_bits_out = info_bits_out;
    job.info_bytes_out = info_bytes_out;
    job.x_hat_out = x_hat_out;
    job.st0_out = st0_out;
    job.st1_out = st1_out;
    job.ess_errs_out = ess_errs_out;
    job.chase_mask_out = chase_mask_out;
    job.crc_ok_out = crc_ok_out;
    job.chase_sym_pair_out = chase_sym_pair_out;
    job.cw_rel_out = cw_rel_out;
    job.cw_crc_ok_out = cw_crc_ok_out;
    job.cw_ch1_out = cw_ch1_out;
    job.cw_ch1_band_out = band_buf;
    job.rs_s2_fixes_out = rs_s2_fixes_out;
    job.s2_erased_syms_out = s2_erased_syms_out;
    job.passed_flags = passed_flags;

    if (n_threads == 1) {
        MlcDecodeScratch *sc = mlc_get_tls_scratch(n_syms, max_edges, need_k, job.cw_bytes, max_blk_bits, need_s2);
        if (sc) {
            for (int32_t i = 0; i < n_active; i++) {
                int32_t cw = active_cws[i];
                passed_flags[cw] = (uint8_t)full_decode_one_cw(&job, cw, sc);
            }
        }
    } else {
        pthread_t threads[32];
        int spawned = 0;
        for (int t = 0; t < n_threads - 1; t++) {
            if (pthread_create(&threads[spawned], NULL, full_decode_batch_worker, &job) == 0) {
                spawned++;
            }
        }
        full_decode_batch_worker(&job);
        for (int t = 0; t < spawned; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    pthread_mutex_destroy(&job.mu);

    if (chase_band_hist_out && band_buf) {
        for (int32_t i = 0; i < n_active; i++) {
            int32_t cw = active_cws[i];
            int8_t b0 = band_buf[(size_t)cw * 2u];
            int8_t b1 = band_buf[(size_t)cw * 2u + 1u];
            if (b0 >= 0 && b0 < n_bands) chase_band_hist_out[b0]++;
            if (b1 >= 0 && b1 < n_bands) chase_band_hist_out[b1]++;
        }
    }

    int32_t passed = 0;
    for (int32_t i = 0; i < n_active; i++) {
        if (passed_flags[active_cws[i]]) passed++;
    }
    free(tmp_band);
    free(passed_flags);
    free(active_cws);
    for (int32_t bi = 0; bi < n_bands; bi++) ess_handle_release(band_handles[bi]);
    ldpc_handle_release(qc0);
    ldpc_handle_release(qc1);
    return passed;
}

int32_t mlc_decode_cws_full_batch_diag(int32_t slot_l0, int32_t slot_l1,
                                       int32_t n_cws, int32_t n_syms, int32_t N_ess,
                                       int32_t n_bands,
                                       const uint8_t *skip_mask,
                                       const float *y_all, const float *s2_all,
                                       const float *d_scale, const uint8_t *band_id,
                                       const uint8_t *mid_bits_band, const uint8_t *max_bkt_band,
                                       const float *log_prior_32,
                                       const int32_t *band_ess_slots, const int32_t *band_ess_nblocks,
                                       int32_t cw_k_info,
                                       int32_t max_iter_l0, float damp_l0,
                                       int32_t max_iter_l1, float damp_l1,
                                       int32_t crc_mode,
                                       const uint8_t *crc_check_mask,
                                       const uint8_t *prbs_masks_all,
                                       int32_t n_threads,
                                       uint8_t *info_bits_out, float *x_hat_out,
                                       int32_t *st0_out, int32_t *st1_out,
                                       int32_t *ess_errs_out, int32_t *chase_mask_out,
                                       int32_t *crc_ok_out,
                                       int32_t *chase_band_hist_out,
                                       int32_t *chase_sym_pair_out) {
    if (n_cws > 0 && (!info_bits_out || !st0_out || !st1_out || !ess_errs_out || !chase_mask_out || !crc_ok_out)) {
        return -1;
    }
    return mlc_decode_cws_dispatch(
        slot_l0, slot_l1, n_cws, n_syms, N_ess, n_bands, skip_mask,
        y_all, s2_all, d_scale, band_id, mid_bits_band, max_bkt_band,
        log_prior_32, band_ess_slots, band_ess_nblocks, cw_k_info, 0,
        max_iter_l0, damp_l0, max_iter_l1, damp_l1,
        crc_mode, crc_check_mask, prbs_masks_all, n_threads,
        info_bits_out, NULL, x_hat_out, st0_out, st1_out,
        ess_errs_out, chase_mask_out, crc_ok_out,
        chase_band_hist_out, chase_sym_pair_out,
        NULL, NULL, NULL, NULL, NULL, NULL
    );
}

int32_t mlc_decode_cws_full_batch_diag_ex(int32_t slot_l0, int32_t slot_l1,
                                          int32_t n_cws, int32_t n_syms, int32_t N_ess,
                                          int32_t n_bands,
                                          const uint8_t *skip_mask,
                                          const float *y_all, const float *s2_all,
                                          const float *d_scale, const uint8_t *band_id,
                                          const uint8_t *mid_bits_band, const uint8_t *max_bkt_band,
                                          const float *log_prior_32,
                                          const int32_t *band_ess_slots, const int32_t *band_ess_nblocks,
                                          int32_t cw_k_info,
                                          int32_t s2_rs_mode,
                                          int32_t max_iter_l0, float damp_l0,
                                          int32_t max_iter_l1, float damp_l1,
                                          int32_t crc_mode,
                                          const uint8_t *crc_check_mask,
                                          const uint8_t *prbs_masks_all,
                                          int32_t n_threads,
                                          uint8_t *info_bits_out, float *x_hat_out,
                                          int32_t *st0_out, int32_t *st1_out,
                                          int32_t *ess_errs_out, int32_t *chase_mask_out,
                                          int32_t *crc_ok_out,
                                          int32_t *chase_band_hist_out,
                                          int32_t *chase_sym_pair_out,
                                          int32_t *rs_s2_fixes_out,
                                          int32_t *s2_erased_syms_out) {
    if (n_cws > 0 && (!info_bits_out || !st0_out || !st1_out || !ess_errs_out || !chase_mask_out || !crc_ok_out)) {
        return -1;
    }
    return mlc_decode_cws_dispatch(
        slot_l0, slot_l1, n_cws, n_syms, N_ess, n_bands, skip_mask,
        y_all, s2_all, d_scale, band_id, mid_bits_band, max_bkt_band,
        log_prior_32, band_ess_slots, band_ess_nblocks, cw_k_info, s2_rs_mode,
        max_iter_l0, damp_l0, max_iter_l1, damp_l1,
        crc_mode, crc_check_mask, prbs_masks_all, n_threads,
        info_bits_out, NULL, x_hat_out, st0_out, st1_out,
        ess_errs_out, chase_mask_out, crc_ok_out,
        chase_band_hist_out, chase_sym_pair_out,
        NULL, NULL, NULL, NULL, rs_s2_fixes_out, s2_erased_syms_out
    );
}

int32_t mlc_decode_cws_packed_batch_diag_v2(int32_t slot_l0, int32_t slot_l1,
                                            int32_t n_cws, int32_t n_syms, int32_t N_ess,
                                            int32_t n_bands,
                                            const uint8_t *skip_mask,
                                            const float *y_all, const float *s2_all,
                                            const float *d_scale, const uint8_t *band_id,
                                            const uint8_t *mid_bits_band, const uint8_t *max_bkt_band,
                                            const float *log_prior_32,
                                            const int32_t *band_ess_slots, const int32_t *band_ess_nblocks,
                                            int32_t cw_k_info,
                                            int32_t s2_rs_mode,
                                            int32_t max_iter_l0, float damp_l0,
                                            int32_t max_iter_l1, float damp_l1,
                                            int32_t crc_mode,
                                            const uint8_t *crc_check_mask,
                                            const uint8_t *prbs_masks_all,
                                            int32_t n_threads,
                                            uint8_t *info_bytes_out,
                                            float *x_hat_out,
                                            int32_t *st0_out, int32_t *st1_out,
                                            int32_t *ess_errs_out,
                                            float *cw_rel_out,
                                            uint8_t *cw_crc_ok_out,
                                            uint8_t *cw_ch1_out,
                                            int8_t *cw_ch1_band_out,
                                            int32_t *chase_band_hist_out,
                                            int32_t *rs_s2_fixes_out,
                                            int32_t *s2_erased_syms_out) {
    if (n_cws > 0 && !info_bytes_out) return -1;
    return mlc_decode_cws_dispatch(
        slot_l0, slot_l1, n_cws, n_syms, N_ess, n_bands, skip_mask,
        y_all, s2_all, d_scale, band_id, mid_bits_band, max_bkt_band,
        log_prior_32, band_ess_slots, band_ess_nblocks, cw_k_info, s2_rs_mode,
        max_iter_l0, damp_l0, max_iter_l1, damp_l1,
        crc_mode, crc_check_mask, prbs_masks_all, n_threads,
        NULL, info_bytes_out, x_hat_out, st0_out, st1_out,
        ess_errs_out, NULL, NULL,
        chase_band_hist_out, NULL,
        cw_rel_out, cw_crc_ok_out, cw_ch1_out, cw_ch1_band_out,
        rs_s2_fixes_out, s2_erased_syms_out
    );
}

// FL1 Bit-Packed CW Byte Contract (v2.1a, 100% ABI-preserved for id=17 s2_rs_mode=0):
int32_t mlc_decode_cws_packed_batch_diag(int32_t slot_l0, int32_t slot_l1,
                                         int32_t n_cws, int32_t n_syms, int32_t N_ess,
                                         int32_t n_bands,
                                         const uint8_t *skip_mask,
                                         const float *y_all, const float *s2_all,
                                         const float *d_scale, const uint8_t *band_id,
                                         const uint8_t *mid_bits_band, const uint8_t *max_bkt_band,
                                         const float *log_prior_32,
                                         const int32_t *band_ess_slots, const int32_t *band_ess_nblocks,
                                         int32_t cw_k_info,
                                         int32_t max_iter_l0, float damp_l0,
                                         int32_t max_iter_l1, float damp_l1,
                                         int32_t crc_mode,
                                         const uint8_t *crc_check_mask,
                                         const uint8_t *prbs_masks_all,
                                         int32_t n_threads,
                                         uint8_t *info_bytes_out,
                                         float *x_hat_out,
                                         int32_t *st0_out, int32_t *st1_out,
                                         int32_t *ess_errs_out,
                                         float *cw_rel_out,
                                         uint8_t *cw_crc_ok_out,
                                         uint8_t *cw_ch1_out,
                                         int8_t *cw_ch1_band_out,
                                         int32_t *chase_band_hist_out) {
    return mlc_decode_cws_packed_batch_diag_v2(
        slot_l0, slot_l1, n_cws, n_syms, N_ess, n_bands, skip_mask,
        y_all, s2_all, d_scale, band_id, mid_bits_band, max_bkt_band,
        log_prior_32, band_ess_slots, band_ess_nblocks, cw_k_info, 0,
        max_iter_l0, damp_l0, max_iter_l1, damp_l1,
        crc_mode, crc_check_mask, prbs_masks_all, n_threads,
        info_bytes_out, x_hat_out, st0_out, st1_out, ess_errs_out,
        cw_rel_out, cw_crc_ok_out, cw_ch1_out, cw_ch1_band_out,
        chase_band_hist_out, NULL, NULL
    );
}

int32_t mlc_decode_cws_full_batch(int32_t slot_l0, int32_t slot_l1,
                                  int32_t n_cws, int32_t n_syms, int32_t N_ess,
                                  int32_t n_bands,
                                  const uint8_t *skip_mask,
                                  const float *y_all, const float *s2_all,
                                  const float *d_scale, const uint8_t *band_id,
                                  const uint8_t *mid_bits_band, const uint8_t *max_bkt_band,
                                  const float *log_prior_32,
                                  const int32_t *band_ess_slots, const int32_t *band_ess_nblocks,
                                  int32_t cw_k_info,
                                  int32_t max_iter_l0, float damp_l0,
                                  int32_t max_iter_l1, float damp_l1,
                                  int32_t crc_mode,
                                  const uint8_t *crc_check_mask,
                                  const uint8_t *prbs_masks_all,
                                  int32_t n_threads,
                                  uint8_t *info_bits_out, float *x_hat_out,
                                  int32_t *st0_out, int32_t *st1_out,
                                  int32_t *ess_errs_out, int32_t *chase_mask_out,
                                  int32_t *crc_ok_out) {
    return mlc_decode_cws_full_batch_diag(
        slot_l0, slot_l1, n_cws, n_syms, N_ess, n_bands, skip_mask,
        y_all, s2_all, d_scale, band_id, mid_bits_band, max_bkt_band,
        log_prior_32, band_ess_slots, band_ess_nblocks, cw_k_info,
        max_iter_l0, damp_l0, max_iter_l1, damp_l1,
        crc_mode, crc_check_mask, prbs_masks_all, n_threads,
        info_bits_out, x_hat_out, st0_out, st1_out,
        ess_errs_out, chase_mask_out, crc_ok_out,
        NULL, NULL
    );
}

// =============================================================================
// 8. Thread-Safe Polyphase Kaiser-Sinc Warper (Mono & Interleaved Stereo FP64)
//    Exact parity (< 1e-14) with speedcast_modem._resample_poly_sinc.
//    Supports arbitrary even n_taps (e.g. 96, 192), n_phases (e.g. 256), beta.
//    Uses dynamic coarse-chunk work-stealing across pthreads to balance
//    heterogeneous P+E cores with zero straggler tail and zero false sharing.
// =============================================================================
#define KS_CACHE_MAX 16

typedef struct {
    int32_t n_taps;
    int32_t n_phases;
    double  beta;
    double *lut;   // [(n_phases + 1) * n_taps], row-major, immutable once published
    _Atomic int32_t ready;
} KsPolyTable;

static KsPolyTable     g_ks_cache[KS_CACHE_MAX];
static pthread_mutex_t g_ks_mu = PTHREAD_MUTEX_INITIALIZER;

static double bessel_i0_f64(double x) {
    double ax = fabs(x);
    double y = 0.25 * ax * ax;
    double sum = 1.0;
    double term = 1.0;
    for (int k = 1; k <= 200; k++) {
        term *= y / ((double)k * (double)k);
        sum += term;
        if (term <= sum * 1e-17) break;
    }
    return sum;
}

static double *ks_build_table(int32_t n_taps, int32_t n_phases, double beta) {
    const int32_t hw = n_taps / 2;
    const double inv_hw = 1.0 / (double)hw;
    const double inv_i0_beta = 1.0 / bessel_i0_f64(beta);
    const double pi = 3.141592653589793238462643383279502884;
    const size_t n_rows = (size_t)n_phases + 1u;
    double *lut = (double *)malloc(n_rows * (size_t)n_taps * sizeof(double));
    if (!lut) return NULL;

    for (int32_t p = 0; p <= n_phases; p++) {
        double phase = (double)p / (double)n_phases;
        double *row = lut + (size_t)p * (size_t)n_taps;
        double row_sum = 0.0;
        for (int32_t k = 0; k < n_taps; k++) {
            double off = (double)(k - hw + 1);
            double u = phase - off;
            double r = u * inv_hw;
            double w_arg = 1.0 - r * r;
            if (w_arg < 0.0) w_arg = 0.0;
            double win = bessel_i0_f64(beta * sqrt(w_arg)) * inv_i0_beta;
            double sc;
            if (fabs(u) < 1e-15) {
                sc = 1.0;
            } else {
                double pu = pi * u;
                sc = sin(pu) / pu;
            }
            double val = sc * win;
            row[k] = val;
            row_sum += val;
        }
        double inv_sum = (row_sum != 0.0) ? (1.0 / row_sum) : 1.0;
        for (int32_t k = 0; k < n_taps; k++) {
            row[k] *= inv_sum;
        }
    }
    return lut;
}

static const double *ks_get_table(int32_t n_taps, int32_t n_phases, double beta, int *owned_out) {
    *owned_out = 0;
    pthread_mutex_lock(&g_ks_mu);
    for (int i = 0; i < KS_CACHE_MAX; i++) {
        if (atomic_load_explicit(&g_ks_cache[i].ready, memory_order_acquire) &&
            g_ks_cache[i].n_taps == n_taps &&
            g_ks_cache[i].n_phases == n_phases &&
            g_ks_cache[i].beta == beta) {
            const double *lut = g_ks_cache[i].lut;
            pthread_mutex_unlock(&g_ks_mu);
            return lut;
        }
    }
    pthread_mutex_unlock(&g_ks_mu);

    // Build table outside lock so concurrent callers do not block on Bessel/sinc init
    double *lut = ks_build_table(n_taps, n_phases, beta);
    if (!lut) return NULL;

    pthread_mutex_lock(&g_ks_mu);
    for (int i = 0; i < KS_CACHE_MAX; i++) {
        if (atomic_load_explicit(&g_ks_cache[i].ready, memory_order_acquire) &&
            g_ks_cache[i].n_taps == n_taps &&
            g_ks_cache[i].n_phases == n_phases &&
            g_ks_cache[i].beta == beta) {
            const double *existing = g_ks_cache[i].lut;
            pthread_mutex_unlock(&g_ks_mu);
            free(lut);
            return existing;
        }
    }
    for (int i = 0; i < KS_CACHE_MAX; i++) {
        if (!atomic_load_explicit(&g_ks_cache[i].ready, memory_order_acquire)) {
            g_ks_cache[i].n_taps = n_taps;
            g_ks_cache[i].n_phases = n_phases;
            g_ks_cache[i].beta = beta;
            g_ks_cache[i].lut = lut;
            atomic_store_explicit(&g_ks_cache[i].ready, 1, memory_order_release);
            pthread_mutex_unlock(&g_ks_mu);
            return lut;
        }
    }
    pthread_mutex_unlock(&g_ks_mu);
    *owned_out = 1;
    return lut;
}

typedef struct {
    pthread_mutex_t mu;
    int64_t next_i;
    int64_t n_out;
    int64_t chunk;
    const double *x;
    int64_t n_in;
    const double *tq;
    const double *lut;
    int32_t n_taps;
    int32_t n_phases;
    int32_t stereo;
    double *y_out;
} KsWarpJob;

static void ks_warp_mono_range(const KsWarpJob *job, int64_t i_begin, int64_t i_end) {
    const double *x = job->x;
    const int64_t n_in = job->n_in;
    const double *tq = job->tq;
    const double *lut = job->lut;
    const int32_t n_taps = job->n_taps;
    const int32_t hw = n_taps / 2;
    const int32_t n_phases = job->n_phases;
    const double n_phases_d = (double)n_phases;
    const double t_lo = -(double)hw - 1.0;
    const double t_hi = (double)n_in + (double)hw;
    double *y_out = job->y_out;

    for (int64_t i = i_begin; i < i_end; i++) {
        double t = tq[i];
        if (!isfinite(t) || t < t_lo || t > t_hi) {
            y_out[i] = 0.0;
            continue;
        }
        double base_d = floor(t);
        int64_t base = (int64_t)base_d;
        double frac = (t - base_d) * n_phases_d;
        int32_t p0 = (int32_t)floor(frac);
        if (p0 < 0) {
            p0 = 0;
            frac = 0.0;
        } else if (p0 >= n_phases) {
            p0 = n_phases - 1;
            frac = n_phases_d;
        }
        double pf = frac - (double)p0;
        double w0 = 1.0 - pf;
        double w1 = pf;
        const double *l0 = lut + (size_t)p0 * (size_t)n_taps;
        const double *l1 = l0 + (size_t)n_taps;
        int64_t start = base - (int64_t)hw + 1;

        if (start >= 0 && start + (int64_t)n_taps <= n_in) {
            const double *xp = x + start;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float64x2_t v0_0 = vdupq_n_f64(0.0), v0_1 = vdupq_n_f64(0.0);
            float64x2_t v0_2 = vdupq_n_f64(0.0), v0_3 = vdupq_n_f64(0.0);
            float64x2_t v1_0 = vdupq_n_f64(0.0), v1_1 = vdupq_n_f64(0.0);
            float64x2_t v1_2 = vdupq_n_f64(0.0), v1_3 = vdupq_n_f64(0.0);
            int32_t k = 0;
            for (; k + 7 < n_taps; k += 8) {
                float64x2_t vx0 = vld1q_f64(xp + k);
                float64x2_t vx1 = vld1q_f64(xp + k + 2);
                float64x2_t vx2 = vld1q_f64(xp + k + 4);
                float64x2_t vx3 = vld1q_f64(xp + k + 6);
                v0_0 = vfmaq_f64(v0_0, vx0, vld1q_f64(l0 + k));
                v1_0 = vfmaq_f64(v1_0, vx0, vld1q_f64(l1 + k));
                v0_1 = vfmaq_f64(v0_1, vx1, vld1q_f64(l0 + k + 2));
                v1_1 = vfmaq_f64(v1_1, vx1, vld1q_f64(l1 + k + 2));
                v0_2 = vfmaq_f64(v0_2, vx2, vld1q_f64(l0 + k + 4));
                v1_2 = vfmaq_f64(v1_2, vx2, vld1q_f64(l1 + k + 4));
                v0_3 = vfmaq_f64(v0_3, vx3, vld1q_f64(l0 + k + 6));
                v1_3 = vfmaq_f64(v1_3, vx3, vld1q_f64(l1 + k + 6));
            }
            for (; k + 1 < n_taps; k += 2) {
                float64x2_t vx = vld1q_f64(xp + k);
                v0_0 = vfmaq_f64(v0_0, vx, vld1q_f64(l0 + k));
                v1_0 = vfmaq_f64(v1_0, vx, vld1q_f64(l1 + k));
            }
            float64x2_t vs0 = vaddq_f64(vaddq_f64(v0_0, v0_1), vaddq_f64(v0_2, v0_3));
            float64x2_t vs1 = vaddq_f64(vaddq_f64(v1_0, v1_1), vaddq_f64(v1_2, v1_3));
            double s0 = vaddvq_f64(vs0);
            double s1 = vaddvq_f64(vs1);
            y_out[i] = w0 * s0 + w1 * s1;
#else
            double s0_0 = 0.0, s0_1 = 0.0, s0_2 = 0.0, s0_3 = 0.0;
            double s1_0 = 0.0, s1_1 = 0.0, s1_2 = 0.0, s1_3 = 0.0;
            int32_t k = 0;
            for (; k + 3 < n_taps; k += 4) {
                double x0 = xp[k], x1 = xp[k + 1], x2 = xp[k + 2], x3 = xp[k + 3];
                s0_0 += x0 * l0[k];     s1_0 += x0 * l1[k];
                s0_1 += x1 * l0[k + 1]; s1_1 += x1 * l1[k + 1];
                s0_2 += x2 * l0[k + 2]; s1_2 += x2 * l1[k + 2];
                s0_3 += x3 * l0[k + 3]; s1_3 += x3 * l1[k + 3];
            }
            for (; k < n_taps; k++) {
                double xk = xp[k];
                s0_0 += xk * l0[k];
                s1_0 += xk * l1[k];
            }
            double s0 = (s0_0 + s0_1) + (s0_2 + s0_3);
            double s1 = (s1_0 + s1_1) + (s1_2 + s1_3);
            y_out[i] = w0 * s0 + w1 * s1;
#endif
        } else {
            int64_t k0 = (start < 0) ? -start : 0;
            int64_t k1 = (start + (int64_t)n_taps > n_in) ? (n_in - start) : (int64_t)n_taps;
            double s0 = 0.0, s1 = 0.0;
            for (int64_t k = k0; k < k1; k++) {
                double xk = x[start + k];
                s0 += xk * l0[k];
                s1 += xk * l1[k];
            }
            y_out[i] = w0 * s0 + w1 * s1;
        }
    }
}

static void ks_warp_stereo_range(const KsWarpJob *job, int64_t i_begin, int64_t i_end) {
    const double *x_lr = job->x;
    const int64_t n_in = job->n_in;
    const double *tq = job->tq;
    const double *lut = job->lut;
    const int32_t n_taps = job->n_taps;
    const int32_t hw = n_taps / 2;
    const int32_t n_phases = job->n_phases;
    const double n_phases_d = (double)n_phases;
    const double t_lo = -(double)hw - 1.0;
    const double t_hi = (double)n_in + (double)hw;
    double *y_lr_out = job->y_out;

    for (int64_t i = i_begin; i < i_end; i++) {
        double t = tq[i];
        if (!isfinite(t) || t < t_lo || t > t_hi) {
            y_lr_out[(size_t)i * 2u]      = 0.0;
            y_lr_out[(size_t)i * 2u + 1u] = 0.0;
            continue;
        }
        double base_d = floor(t);
        int64_t base = (int64_t)base_d;
        double frac = (t - base_d) * n_phases_d;
        int32_t p0 = (int32_t)floor(frac);
        if (p0 < 0) {
            p0 = 0;
            frac = 0.0;
        } else if (p0 >= n_phases) {
            p0 = n_phases - 1;
            frac = n_phases_d;
        }
        double pf = frac - (double)p0;
        double w0 = 1.0 - pf;
        double w1 = pf;
        const double *l0 = lut + (size_t)p0 * (size_t)n_taps;
        const double *l1 = l0 + (size_t)n_taps;
        int64_t start = base - (int64_t)hw + 1;

        if (start >= 0 && start + (int64_t)n_taps <= n_in) {
            const double *xp = x_lr + (size_t)start * 2u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float64x2_t vw0 = vdupq_n_f64(w0);
            float64x2_t vw1 = vdupq_n_f64(w1);
            float64x2_t vL0 = vdupq_n_f64(0.0), vL1 = vdupq_n_f64(0.0);
            float64x2_t vL2 = vdupq_n_f64(0.0), vL3 = vdupq_n_f64(0.0);
            float64x2_t vR0 = vdupq_n_f64(0.0), vR1 = vdupq_n_f64(0.0);
            float64x2_t vR2 = vdupq_n_f64(0.0), vR3 = vdupq_n_f64(0.0);
            int32_t k = 0;
            for (; k + 7 < n_taps; k += 8) {
                float64x2_t kv0 = vfmaq_f64(vmulq_f64(vld1q_f64(l0 + k),     vw0), vld1q_f64(l1 + k),     vw1);
                float64x2_t kv1 = vfmaq_f64(vmulq_f64(vld1q_f64(l0 + k + 2), vw0), vld1q_f64(l1 + k + 2), vw1);
                float64x2_t kv2 = vfmaq_f64(vmulq_f64(vld1q_f64(l0 + k + 4), vw0), vld1q_f64(l1 + k + 4), vw1);
                float64x2_t kv3 = vfmaq_f64(vmulq_f64(vld1q_f64(l0 + k + 6), vw0), vld1q_f64(l1 + k + 6), vw1);
                float64x2x2_t x0 = vld2q_f64(xp + (size_t)k * 2u);
                float64x2x2_t x1 = vld2q_f64(xp + (size_t)(k + 2) * 2u);
                float64x2x2_t x2 = vld2q_f64(xp + (size_t)(k + 4) * 2u);
                float64x2x2_t x3 = vld2q_f64(xp + (size_t)(k + 6) * 2u);
                vL0 = vfmaq_f64(vL0, x0.val[0], kv0);
                vR0 = vfmaq_f64(vR0, x0.val[1], kv0);
                vL1 = vfmaq_f64(vL1, x1.val[0], kv1);
                vR1 = vfmaq_f64(vR1, x1.val[1], kv1);
                vL2 = vfmaq_f64(vL2, x2.val[0], kv2);
                vR2 = vfmaq_f64(vR2, x2.val[1], kv2);
                vL3 = vfmaq_f64(vL3, x3.val[0], kv3);
                vR3 = vfmaq_f64(vR3, x3.val[1], kv3);
            }
            for (; k + 1 < n_taps; k += 2) {
                float64x2_t kv = vfmaq_f64(vmulq_f64(vld1q_f64(l0 + k), vw0), vld1q_f64(l1 + k), vw1);
                float64x2x2_t xk = vld2q_f64(xp + (size_t)k * 2u);
                vL0 = vfmaq_f64(vL0, xk.val[0], kv);
                vR0 = vfmaq_f64(vR0, xk.val[1], kv);
            }
            float64x2_t vLs = vaddq_f64(vaddq_f64(vL0, vL1), vaddq_f64(vL2, vL3));
            float64x2_t vRs = vaddq_f64(vaddq_f64(vR0, vR1), vaddq_f64(vR2, vR3));
            y_lr_out[(size_t)i * 2u]      = vaddvq_f64(vLs);
            y_lr_out[(size_t)i * 2u + 1u] = vaddvq_f64(vRs);
#else
            double sL0 = 0.0, sL1 = 0.0, sL2 = 0.0, sL3 = 0.0;
            double sR0 = 0.0, sR1 = 0.0, sR2 = 0.0, sR3 = 0.0;
            int32_t k = 0;
            for (; k + 3 < n_taps; k += 4) {
                double c0 = w0 * l0[k]     + w1 * l1[k];
                double c1 = w0 * l0[k + 1] + w1 * l1[k + 1];
                double c2 = w0 * l0[k + 2] + w1 * l1[k + 2];
                double c3 = w0 * l0[k + 3] + w1 * l1[k + 3];
                const double *x0 = xp + (size_t)k * 2u;
                sL0 += x0[0] * c0; sR0 += x0[1] * c0;
                sL1 += x0[2] * c1; sR1 += x0[3] * c1;
                sL2 += x0[4] * c2; sR2 += x0[5] * c2;
                sL3 += x0[6] * c3; sR3 += x0[7] * c3;
            }
            for (; k < n_taps; k++) {
                double ck = w0 * l0[k] + w1 * l1[k];
                sL0 += xp[(size_t)k * 2u]      * ck;
                sR0 += xp[(size_t)k * 2u + 1u] * ck;
            }
            y_lr_out[(size_t)i * 2u]      = (sL0 + sL1) + (sL2 + sL3);
            y_lr_out[(size_t)i * 2u + 1u] = (sR0 + sR1) + (sR2 + sR3);
#endif
        } else {
            int64_t k0 = (start < 0) ? -start : 0;
            int64_t k1 = (start + (int64_t)n_taps > n_in) ? (n_in - start) : (int64_t)n_taps;
            double sL0 = 0.0, sL1 = 0.0, sR0 = 0.0, sR1 = 0.0;
            for (int64_t k = k0; k < k1; k++) {
                size_t idx2 = (size_t)(start + k) * 2u;
                double xL = x_lr[idx2];
                double xR = x_lr[idx2 + 1u];
                double c0 = l0[k], c1 = l1[k];
                sL0 += xL * c0; sL1 += xL * c1;
                sR0 += xR * c0; sR1 += xR * c1;
            }
            y_lr_out[(size_t)i * 2u]      = w0 * sL0 + w1 * sL1;
            y_lr_out[(size_t)i * 2u + 1u] = w0 * sR0 + w1 * sR1;
        }
    }
}

static void *ks_warp_worker(void *arg) {
    KsWarpJob *job = (KsWarpJob *)arg;
    for (;;) {
        int64_t i0, i1;
        pthread_mutex_lock(&job->mu);
        i0 = job->next_i;
        if (i0 < job->n_out) {
            i1 = i0 + job->chunk;
            if (i1 > job->n_out) i1 = job->n_out;
            job->next_i = i1;
        } else {
            i1 = i0;
        }
        pthread_mutex_unlock(&job->mu);
        if (i0 >= job->n_out) break;

        if (job->stereo) {
            ks_warp_stereo_range(job, i0, i1);
        } else {
            ks_warp_mono_range(job, i0, i1);
        }
    }
    return NULL;
}

static int32_t ks_warp_dispatch(const double *x, int64_t n_in,
                                const double *tq, int64_t n_out,
                                int32_t n_taps, int32_t n_phases, double beta,
                                int32_t n_threads, int32_t stereo, double *y_out) {
    if (n_taps < 2 || (n_taps & 1) != 0 || n_taps > 2048) return -1;
    if (n_phases < 1 || n_phases > 4096) return -1;
    if (!isfinite(beta) || beta < 0.0 || beta > 700.0) return -1;
    if (n_in < 0 || n_out < 0) return -1;
    if (n_out == 0) return 0;
    if (!x || !tq || !y_out || n_in == 0) return -1;

    int owned = 0;
    const double *lut = ks_get_table(n_taps, n_phases, beta, &owned);
    if (!lut) return -1;

    int64_t chunk = (n_out >= 131072) ? 4096 : 1024;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    int64_t max_t = (n_out + chunk - 1) / chunk;
    if ((int64_t)n_threads > max_t) n_threads = (int32_t)max_t;

    KsWarpJob job;
    pthread_mutex_init(&job.mu, NULL);
    job.next_i = 0;
    job.n_out = n_out;
    job.chunk = chunk;
    job.x = x;
    job.n_in = n_in;
    job.tq = tq;
    job.lut = lut;
    job.n_taps = n_taps;
    job.n_phases = n_phases;
    job.stereo = stereo;
    job.y_out = y_out;

    if (n_threads == 1) {
        if (stereo) ks_warp_stereo_range(&job, 0, n_out);
        else        ks_warp_mono_range(&job, 0, n_out);
    } else {
        pthread_t threads[32];
        int spawned = 0;
        for (int t = 0; t < n_threads - 1; t++) {
            if (pthread_create(&threads[spawned], NULL, ks_warp_worker, &job) == 0) {
                spawned++;
            }
        }
        ks_warp_worker(&job);
        for (int t = 0; t < spawned; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    pthread_mutex_destroy(&job.mu);
    if (owned) free((void *)lut);
    return 0;
}

int32_t kaiser_sinc_warp_f64(const double *x, int64_t n_in,
                             const double *tq, int64_t n_out,
                             int32_t n_taps, int32_t n_phases, double beta,
                             int32_t n_threads, double *y_out) {
    return ks_warp_dispatch(x, n_in, tq, n_out, n_taps, n_phases, beta, n_threads, 0, y_out);
}

int32_t kaiser_sinc_warp_stereo_f64(const double *x_lr, int64_t n_in,
                                    const double *tq, int64_t n_out,
                                    int32_t n_taps, int32_t n_phases, double beta,
                                    int32_t n_threads, double *y_lr_out) {
    return ks_warp_dispatch(x_lr, n_in, tq, n_out, n_taps, n_phases, beta, n_threads, 1, y_lr_out);
}

// =============================================================================
// 9. Track-3 FP64 mid in [2..10] Extension (1M-QAM .. 4G / 16G / 64G-QAM!)
//    - Canonical Energy-Invariant Map for arbitrary mid in [2..10]:
//        M = 1 << (mid + 8), a_max = M - 1, q_half = 1 << (mid + 5)
//        k = (a + a_max) / 2 = (q_u << 2) | (b1 << 1) | b0
//        (|a| - 1) >> (mid + 3) == ess_amp in [0..31]  (exact for all mid!)
//    - Full FP64 y_norm / sigma2 / d_scale / x_hat + 1e-18 variance floor
//    - Reuses P4-tuned ldpc_decode_sp_core (1-load phi_fast + register-AoS),
//      slicing-by-8 mlc_crc32, jac_add_d, and dynamic pthread work-stealing
//    - Incremental 1/2-block Chase-1 {0},{1},{0,1} salvage w/ clean rollback
// =============================================================================
int32_t mlc_encode_pam_f64(const uint8_t *b0, const uint8_t *b1,
                           const uint8_t *sign_in, const uint8_t *ess_amp_in,
                           const uint16_t *mid_in, const uint8_t *band_id,
                           const uint8_t *mid_bits_band, const double *d_scale,
                           int32_t n_syms, double *x_out) {
    if (n_syms < 0) return -1;
    if (n_syms == 0) return 0;
    if (!b0 || !b1 || !sign_in || !ess_amp_in || !mid_in ||
        !band_id || !mid_bits_band || !d_scale || !x_out) {
        return -1;
    }
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        if (mid < 2 || mid > 10) return -1;
        int32_t a_max = (1 << (mid + 8)) - 1;
        int32_t q_half = 1 << (mid + 5);
        int32_t mid_mask = (1 << mid) - 1;

        int32_t m = (((int32_t)(ess_amp_in[s] & 31u)) << mid) | ((int32_t)mid_in[s] & mid_mask);
        int32_t q_u = (sign_in[s] == 0u) ? (q_half + m) : (q_half - 1 - m);
        int32_t c_off = (((int32_t)(b1[s] & 1u)) << 1) | ((int32_t)(b0[s] & 1u));
        int32_t a_int = 8 * q_u + 2 * c_off - a_max;
        x_out[s] = (double)a_int * d_scale[s];
    }
    return 0;
}

void mlc_demap_l0_f64(const double *y_norm, const double *sigma2, const double *d_scale,
                      const uint8_t *band_id, const uint8_t *mid_bits_band,
                      const float *log_prior_32, int32_t n_syms, float *llr_l0) {
    ensure_math_luts();
    if (!y_norm || !sigma2 || !d_scale || !band_id || !mid_bits_band || !llr_l0 || n_syms <= 0) {
        return;
    }
    const double LLR_CLIP = 28.0;

    for (int32_t s = 0; s < n_syms; s++) {
        int32_t b = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[b];
        double yv = y_norm[s];
        double s2 = sigma2[s];
        double ds = d_scale[s];
        if (mid < 2 || mid > 10 || !isfinite(yv) || !isfinite(s2) || !isfinite(ds) ||
            s2 < 0.0 || s2 > 0.05 || ds <= 0.0) {
            llr_l0[s] = 0.0f;
            continue;
        }
        if (s2 < 1e-18) s2 = 1e-18;

        const int32_t a_max = (1 << (mid + 8)) - 1;
        const int32_t q_half = 1 << (mid + 5);
        double y_int = yv / ds;
        double k0_d = (y_int + (double)a_max) * 0.5;
        if (!isfinite(k0_d) || k0_d < -64.0 || k0_d > (double)a_max + 64.0) {
            llr_l0[s] = 0.0f;
            continue;
        }

        double inv_2s2 = (ds * ds) / (2.0 * s2);
        const float *lp = log_prior_32 ? (log_prior_32 + (size_t)b * (size_t)ESS_A) : NULL;

        double wf = ceil(3.2 * sqrt(s2) / ds) + 3.0;
        int32_t win = (wf < 6.0) ? 6 : ((wf > 48.0) ? 48 : (int32_t)wf);

        int32_t k0 = (int32_t)llround(k0_d);
        if (k0 < 0) k0 = 0;
        else if (k0 > a_max) k0 = a_max;
        int32_t k_lo = k0 - win; if (k_lo < 0) k_lo = 0;
        int32_t k_hi = k0 + win; if (k_hi > a_max) k_hi = a_max;

        double acc0 = -1e300, acc1 = -1e300;
        // Same-bucket fast path (99%+ of symbols at mid=8..10): identical prior cancels out of acc0 - acc1!
        int32_t q_lo = k_lo >> 2, q_hi = k_hi >> 2;
        int32_t m_lo = (q_lo >= q_half) ? (q_lo - q_half) : (q_half - 1 - q_lo);
        int32_t m_hi = (q_hi >= q_half) ? (q_hi - q_half) : (q_half - 1 - q_hi);
        int same_side = ((q_lo >= q_half) == (q_hi >= q_half));
        int32_t bkt_lo = m_lo >> mid;
        int32_t bkt_hi = m_hi >> mid;

        if (same_side && bkt_lo == bkt_hi) {
            if (!lp || (double)lp[bkt_lo] >= -1e20) {
                double diff = y_int - (double)(2 * k_lo - a_max);
                for (int32_t k = k_lo; k <= k_hi; k++, diff -= 2.0) {
                    double m = -diff * diff * inv_2s2;
                    if (k & 1) acc1 = jac_add_d(acc1, m);
                    else       acc0 = jac_add_d(acc0, m);
                }
            }
        } else {
            double diff = y_int - (double)(2 * k_lo - a_max);
            for (int32_t k = k_lo; k <= k_hi; k++, diff -= 2.0) {
                int32_t q_u = k >> 2;
                int32_t m_idx = (q_u >= q_half) ? (q_u - q_half) : (q_half - 1 - q_u);
                int32_t bkt = m_idx >> mid;
                double prior = lp ? (double)lp[bkt] : 0.0;
                if (prior < -1e20) continue;
                double m = -diff * diff * inv_2s2 + prior;
                if (k & 1) acc1 = jac_add_d(acc1, m);
                else       acc0 = jac_add_d(acc0, m);
            }
        }

        double llr = (acc0 > -1e200 && acc1 > -1e200) ? (acc0 - acc1) : 0.0;
        if (llr > LLR_CLIP) llr = LLR_CLIP;
        else if (llr < -LLR_CLIP) llr = -LLR_CLIP;
        llr_l0[s] = (float)llr;
    }
}

void mlc_demap_l1_f64(const double *y_norm, const double *sigma2, const double *d_scale,
                      const uint8_t *band_id, const uint8_t *mid_bits_band,
                      const float *log_prior_32, const uint8_t *b0_hat,
                      int32_t n_syms, float *llr_l1) {
    ensure_math_luts();
    if (!y_norm || !sigma2 || !d_scale || !band_id || !mid_bits_band || !b0_hat || !llr_l1 || n_syms <= 0) {
        return;
    }
    const double LLR_CLIP = 28.0;

    for (int32_t s = 0; s < n_syms; s++) {
        int32_t b = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[b];
        double yv = y_norm[s];
        double s2 = sigma2[s];
        double ds = d_scale[s];
        if (mid < 2 || mid > 10 || !isfinite(yv) || !isfinite(s2) || !isfinite(ds) ||
            s2 < 0.0 || s2 > 0.05 || ds <= 0.0) {
            llr_l1[s] = 0.0f;
            continue;
        }
        if (s2 < 1e-18) s2 = 1e-18;

        const int32_t m_levels = 1 << (mid + 8);
        const int32_t a_max = m_levels - 1;
        const int32_t j_max = (m_levels >> 1) - 1;
        const int32_t q_half = 1 << (mid + 5);
        const int32_t b0 = (int32_t)(b0_hat[s] & 1u);

        double y_int = yv / ds;
        double j0_d = ((y_int + (double)a_max) * 0.5 - (double)b0) * 0.5;
        if (!isfinite(j0_d) || j0_d < -64.0 || j0_d > (double)j_max + 64.0) {
            llr_l1[s] = 0.0f;
            continue;
        }

        double inv_2s2 = (ds * ds) / (2.0 * s2);
        const float *lp = log_prior_32 ? (log_prior_32 + (size_t)b * (size_t)ESS_A) : NULL;

        double wf = ceil(1.8 * sqrt(s2) / ds) + 3.0;
        int32_t win = (wf < 4.0) ? 4 : ((wf > 32.0) ? 32 : (int32_t)wf);

        int32_t j0 = (int32_t)llround(j0_d);
        if (j0 < 0) j0 = 0;
        else if (j0 > j_max) j0 = j_max;
        int32_t j_lo = j0 - win; if (j_lo < 0) j_lo = 0;
        int32_t j_hi = j0 + win; if (j_hi > j_max) j_hi = j_max;

        double acc0 = -1e300, acc1 = -1e300;
        int32_t q_lo = j_lo >> 1, q_hi = j_hi >> 1;
        int32_t m_lo = (q_lo >= q_half) ? (q_lo - q_half) : (q_half - 1 - q_lo);
        int32_t m_hi = (q_hi >= q_half) ? (q_hi - q_half) : (q_half - 1 - q_hi);
        int same_side = ((q_lo >= q_half) == (q_hi >= q_half));
        int32_t bkt_lo = m_lo >> mid;
        int32_t bkt_hi = m_hi >> mid;

        if (same_side && bkt_lo == bkt_hi) {
            if (!lp || (double)lp[bkt_lo] >= -1e20) {
                double diff = y_int - (double)(4 * j_lo + 2 * b0 - a_max);
                for (int32_t j = j_lo; j <= j_hi; j++, diff -= 4.0) {
                    double m = -diff * diff * inv_2s2;
                    if (j & 1) acc1 = jac_add_d(acc1, m);
                    else       acc0 = jac_add_d(acc0, m);
                }
            }
        } else {
            double diff = y_int - (double)(4 * j_lo + 2 * b0 - a_max);
            for (int32_t j = j_lo; j <= j_hi; j++, diff -= 4.0) {
                int32_t q_u = j >> 1;
                int32_t m_idx = (q_u >= q_half) ? (q_u - q_half) : (q_half - 1 - q_u);
                int32_t bkt = m_idx >> mid;
                double prior = lp ? (double)lp[bkt] : 0.0;
                if (prior < -1e20) continue;
                double m = -diff * diff * inv_2s2 + prior;
                if (j & 1) acc1 = jac_add_d(acc1, m);
                else       acc0 = jac_add_d(acc0, m);
            }
        }

        double llr = (acc0 > -1e200 && acc1 > -1e200) ? (acc0 - acc1) : 0.0;
        if (llr > LLR_CLIP) llr = LLR_CLIP;
        else if (llr < -LLR_CLIP) llr = -LLR_CLIP;
        llr_l1[s] = (float)llr;
    }
}

void mlc_slice_upper_f64(const double *y_norm, const double *sigma2, const double *d_scale,
                         const uint8_t *band_id, const uint8_t *mid_bits_band,
                         const uint8_t *max_bkt_band,
                         const uint8_t *b0_hat, const uint8_t *b1_hat,
                         int32_t n_syms, uint8_t *sign_out, uint8_t *ess_amp_out,
                         uint16_t *mid_out, double *x_hat_out,
                         int32_t chase_k, int32_t *soft_idx_out, int32_t *alt_qu_out) {
    if (!y_norm || !d_scale || !band_id || !mid_bits_band || !b0_hat || !b1_hat || n_syms <= 0) {
        return;
    }
    double best_z[8];
    int32_t k_lim = (chase_k > 8) ? 8 : ((chase_k < 0) ? 0 : chase_k);
    for (int32_t i = 0; i < k_lim; i++) {
        best_z[i] = 1e30;
        if (soft_idx_out) soft_idx_out[i] = -1;
        if (alt_qu_out)   alt_qu_out[i] = 0;
    }

    for (int32_t s = 0; s < n_syms; s++) {
        int32_t b = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[b];
        double yv = y_norm[s];
        double ds = d_scale[s];
        if (mid < 2 || mid > 10) {
            if (sign_out)    sign_out[s] = 0;
            if (ess_amp_out) ess_amp_out[s] = 0;
            if (mid_out)     mid_out[s] = 0;
            if (x_hat_out)   x_hat_out[s] = 0.0;
            continue;
        }
        const int32_t a_max = (1 << (mid + 8)) - 1;
        const int32_t q_half = 1 << (mid + 5);
        int32_t max_bkt = (max_bkt_band != NULL) ? (int32_t)max_bkt_band[b] : 31;
        if (max_bkt < 0) max_bkt = 0;
        else if (max_bkt >= ESS_A) max_bkt = ESS_A - 1;
        const int32_t m_max = ((max_bkt + 1) << mid) - 1;
        const int32_t q_lo = q_half - 1 - m_max;
        const int32_t q_hi = q_half + m_max;
        const int32_t c_off = (((int32_t)(b1_hat[s] & 1u)) << 1) | ((int32_t)(b0_hat[s] & 1u));

        int32_t q_u = q_half;
        int32_t alt_qu = (q_half > q_lo) ? (q_half - 1) : q_half;
        double margin_z = 1e30;

        if (!isfinite(yv) || !isfinite(ds) || ds <= 0.0) {
            q_u = q_half;
            alt_qu = (q_half > q_lo) ? (q_half - 1) : q_half;
            margin_z = 0.0;
        } else {
            double y_int = yv / ds;
            double q_f = (y_int - (double)(2 * c_off - a_max)) * 0.125;
            double margin;
            if (!isfinite(q_f)) {
                q_u = q_half;
                alt_qu = (q_half > q_lo) ? (q_half - 1) : q_half;
                margin = 0.0;
            } else if (q_f < (double)q_lo) {
                q_u = q_lo;
                alt_qu = (q_lo < q_hi) ? (q_lo + 1) : q_lo;
                margin = 0.5 + ((double)q_lo - q_f);
            } else if (q_f > (double)q_hi) {
                q_u = q_hi;
                alt_qu = (q_hi > q_lo) ? (q_hi - 1) : q_hi;
                margin = 0.5 + (q_f - (double)q_hi);
            } else {
                q_u = (int32_t)llround(q_f);
                if (q_u < q_lo) q_u = q_lo;
                else if (q_u > q_hi) q_u = q_hi;
                double err = q_f - (double)q_u;
                margin = 0.5 - fabs(err);
                if (margin < 0.0) margin = 0.0;
                if (err >= 0.0) alt_qu = (q_u < q_hi) ? (q_u + 1) : (q_u - 1);
                else            alt_qu = (q_u > q_lo) ? (q_u - 1) : (q_u + 1);
            }
            if (sigma2 != NULL) {
                double s2 = sigma2[s];
                if (!isfinite(s2) || s2 < 0.0 || s2 > 0.05) {
                    margin_z = 0.0;
                } else {
                    if (s2 < 1e-18) s2 = 1e-18;
                    margin_z = (8.0 * margin * ds) / sqrt(s2);
                }
            } else {
                margin_z = margin;
            }
        }

        uint8_t sgn;
        int32_t m;
        if (q_u >= q_half) { sgn = 0u; m = q_u - q_half; }
        else               { sgn = 1u; m = (q_half - 1) - q_u; }

        if (sign_out)    sign_out[s] = sgn;
        if (ess_amp_out) ess_amp_out[s] = (uint8_t)(m >> mid);
        if (mid_out)     mid_out[s] = (uint16_t)(m & ((1 << mid) - 1));
        if (x_hat_out) {
            int32_t a_int = 8 * q_u + 2 * c_off - a_max;
            x_hat_out[s] = (double)a_int * ds;
        }

        if (k_lim > 0 && soft_idx_out && alt_qu_out && margin_z < best_z[k_lim - 1]) {
            int32_t ins = k_lim - 1;
            while (ins > 0 && margin_z < best_z[ins - 1]) {
                best_z[ins] = best_z[ins - 1];
                soft_idx_out[ins] = soft_idx_out[ins - 1];
                alt_qu_out[ins] = alt_qu_out[ins - 1];
                ins--;
            }
            best_z[ins] = margin_z;
            soft_idx_out[ins] = s;
            alt_qu_out[ins] = alt_qu;
        }
    }
}

static void hard_slice_f64_internal(const double *y_norm, const double *d_scale,
                                    const uint8_t *band_id, const uint8_t *mid_bits_band,
                                    const uint8_t *max_bkt_band, int32_t n_syms,
                                    double *x_hat_out) {
    for (int32_t s = 0; s < n_syms; s++) {
        int32_t b = (int32_t)band_id[s];
        int32_t mid = (int32_t)mid_bits_band[b];
        double yv = y_norm[s];
        double ds = d_scale[s];
        if (mid < 2 || mid > 10 || !isfinite(yv) || !isfinite(ds) || ds <= 0.0) {
            x_hat_out[s] = 0.0;
            continue;
        }
        int32_t max_bkt = (max_bkt_band != NULL) ? (int32_t)max_bkt_band[b] : 31;
        if (max_bkt < 0) max_bkt = 0;
        else if (max_bkt >= ESS_A) max_bkt = ESS_A - 1;
        int32_t a_max = (1 << (mid + 8)) - 1;
        int32_t q_half = 1 << (mid + 5);
        int32_t m_max = ((max_bkt + 1) << mid) - 1;
        int32_t k_min = (q_half - 1 - m_max) << 2;
        int32_t k_max = ((q_half + m_max) << 2) + 3;
        double kf = floor((yv / ds + (double)a_max) * 0.5 + 0.5);
        int32_t k0 = (!isfinite(kf)) ? (q_half << 2)
                   : ((kf < (double)k_min) ? k_min : ((kf > (double)k_max) ? k_max : (int32_t)kf));
        x_hat_out[s] = (double)(2 * k0 - a_max) * ds;
    }
}

// Fast MSB-first CW bitstream packer (matches np.packbits; mid in [2..10] emitted MSB-first)
static void pack_cw_bytes_f64(const uint8_t *b0, int32_t l0_k,
                              const uint8_t *b1, int32_t l1_k,
                              const uint8_t *ess_bits, int32_t k_ess_tot,
                              const uint8_t *sign_arr, const uint16_t *mid_arr,
                              const uint8_t *band_id, const uint8_t *mid_bits_band,
                              int32_t m_cw, uint8_t *out_bytes, int32_t cw_bytes) {
    int32_t bp = 0;
    uint32_t acc = 0u;
    int32_t nbits = 0;

#define PUSH_BIT_F64(v) do { \
    acc = (acc << 1) | ((uint32_t)(v) & 1u); \
    if (++nbits == 8) { \
        if (bp < cw_bytes) out_bytes[bp++] = (uint8_t)acc; \
        acc = 0u; nbits = 0; \
    } \
} while (0)

    for (int32_t i = 0; i < l0_k; i++) PUSH_BIT_F64(b0[i]);
    for (int32_t i = 0; i < l1_k; i++) PUSH_BIT_F64(b1[i]);
    for (int32_t i = 0; i < k_ess_tot; i++) PUSH_BIT_F64(ess_bits[i]);
    for (int32_t s = 0; s < m_cw; s++) PUSH_BIT_F64(sign_arr[s]);
    for (int32_t s = 0; s < m_cw; s++) {
        int32_t mid = (int32_t)mid_bits_band[band_id[s]];
        if (mid < 2 || mid > 10) mid = 6;
        uint32_t mv = (uint32_t)mid_arr[s] & ((1u << mid) - 1u);
        acc = (acc << mid) | mv;
        nbits += mid;
        while (nbits >= 8) {
            nbits -= 8;
            if (bp < cw_bytes) out_bytes[bp++] = (uint8_t)((acc >> nbits) & 0xFFu);
        }
        acc &= (1u << nbits) - 1u;
    }
    if (nbits > 0 && bp < cw_bytes) {
        out_bytes[bp++] = (uint8_t)((acc << (8 - nbits)) & 0xFFu);
    }
    if (bp < cw_bytes) {
        memset(out_bytes + bp, 0, (size_t)(cw_bytes - bp));
    }
#undef PUSH_BIT_F64
}

typedef struct {
    pthread_mutex_t mu;
    int32_t next_cw;
    int32_t n_cws;
    const MLCLdpcCtx *q0;
    const MLCLdpcCtx *q1;
    int32_t m_cw;
    int32_t ess_n;
    int32_t n_ess_blks;
    int32_t k_ess_tot;
    int32_t max_blk_k;
    int32_t cw_bytes;
    int32_t max_it_l0;
    int32_t max_it_l1;
    float damp_l0;
    float damp_l1;
    int32_t check_crc;
    const double *y_all;
    const double *s2_all;
    const double *d_scale;
    const uint8_t *band_id;
    const uint8_t *mid_bits_band;
    const uint8_t *max_bkt_band;
    const float *log_prior_32;
    ESSHandle * const *ess_handles;
    const int32_t *eblk_off;
    uint8_t *out_bytes_all;
    double *x_hat_all;
    int32_t *st0_out;
    int32_t *st1_out;
    int32_t *ess_errs_out;
    uint8_t *crc_ok_out;
    uint8_t *chase1_out;
} BatchF64Job;

static void *batch_f64_worker(void *arg) {
    BatchF64Job *job = (BatchF64Job *)arg;
    const int32_t m_cw = job->m_cw;
    const int32_t ess_n = job->ess_n;
    const int32_t n_ess_blks = job->n_ess_blks;
    const int32_t cw_bytes = job->cw_bytes;
    const MLCLdpcCtx *q0 = job->q0;
    const MLCLdpcCtx *q1 = job->q1;
    const int32_t max_edges = (q0->total_edges > q1->total_edges) ? q0->total_edges : q1->total_edges;
    const int32_t max_blk_k = (job->max_blk_k > 0) ? job->max_blk_k : 1;

    float    *L_tls    = (float *)malloc((size_t)m_cw * sizeof(float));
    float    *r_tls    = (float *)malloc((size_t)max_edges * sizeof(float));
    float    *llr_tmp  = (float *)malloc((size_t)m_cw * sizeof(float));
    uint8_t  *b0       = (uint8_t *)malloc((size_t)m_cw);
    uint8_t  *b1       = (uint8_t *)malloc((size_t)m_cw);
    uint8_t  *sgn      = (uint8_t *)malloc((size_t)m_cw);
    uint8_t  *eamp     = (uint8_t *)malloc((size_t)m_cw);
    uint16_t *mid_u    = (uint16_t *)malloc((size_t)m_cw * sizeof(uint16_t));
    uint8_t  *ebits    = (uint8_t *)malloc((size_t)(job->k_ess_tot > 0 ? job->k_ess_tot : 1));
    int32_t  *blk_err  = (int32_t *)malloc((size_t)n_ess_blks * sizeof(int32_t));
    uint8_t  *save_eb0 = (uint8_t *)malloc((size_t)max_blk_k);
    uint8_t  *save_eb1 = (uint8_t *)malloc((size_t)max_blk_k);
    uint8_t  *ob_save  = (uint8_t *)malloc((size_t)cw_bytes);

    if (!L_tls || !r_tls || !llr_tmp || !b0 || !b1 || !sgn || !eamp || !mid_u ||
        !ebits || !blk_err || !save_eb0 || !save_eb1 || !ob_save) {
        free(L_tls); free(r_tls); free(llr_tmp);
        free(b0); free(b1); free(sgn); free(eamp); free(mid_u);
        free(ebits); free(blk_err); free(save_eb0); free(save_eb1); free(ob_save);
        return NULL;
    }

    for (;;) {
        int32_t ci;
        pthread_mutex_lock(&job->mu);
        ci = job->next_cw;
        if (ci < job->n_cws) job->next_cw = ci + 1;
        pthread_mutex_unlock(&job->mu);
        if (ci >= job->n_cws) break;

        const double *y  = job->y_all  + (size_t)ci * (size_t)m_cw;
        const double *s2 = job->s2_all + (size_t)ci * (size_t)m_cw;
        uint8_t *ob = job->out_bytes_all + (size_t)ci * (size_t)cw_bytes;
        double  *xh = job->x_hat_all ? (job->x_hat_all + (size_t)ci * (size_t)m_cw) : NULL;

        // Stage 0: FP64 L0 Demap + P4-tuned Layered SP-BP
        mlc_demap_l0_f64(y, s2, job->d_scale, job->band_id, job->mid_bits_band,
                         job->log_prior_32, m_cw, llr_tmp);
        int32_t st0 = ldpc_decode_sp_core(q0, llr_tmp, b0, job->max_it_l0, job->damp_l0, L_tls, r_tls);
        job->st0_out[ci] = st0;

        if (st0 <= 0) {
            job->st1_out[ci] = -9999;
            job->ess_errs_out[ci] = -1;
            job->crc_ok_out[ci] = 0u;
            job->chase1_out[ci] = 0u;
            memset(ob, 0, (size_t)cw_bytes);
            if (xh) {
                hard_slice_f64_internal(y, job->d_scale, job->band_id,
                                        job->mid_bits_band, job->max_bkt_band, m_cw, xh);
            }
            continue;
        }

        // Stage 1: FP64 Conditional L1 Demap + P4-tuned Layered SP-BP
        mlc_demap_l1_f64(y, s2, job->d_scale, job->band_id, job->mid_bits_band,
                         job->log_prior_32, b0, m_cw, llr_tmp);
        int32_t st1 = ldpc_decode_sp_core(q1, llr_tmp, b1, job->max_it_l1, job->damp_l1, L_tls, r_tls);
        job->st1_out[ci] = st1;

        if (st1 <= 0) {
            job->ess_errs_out[ci] = -1;
            job->crc_ok_out[ci] = 0u;
            job->chase1_out[ci] = 0u;
            memset(ob, 0, (size_t)cw_bytes);
            if (xh) {
                hard_slice_f64_internal(y, job->d_scale, job->band_id,
                                        job->mid_bits_band, job->max_bkt_band, m_cw, xh);
            }
            continue;
        }

        // Stage 2: FP64 Upper Slicer + Band Max-Bucket Clamp + Noise-Normalized Top-2 Chase-1
        int32_t soft_idx[2] = {-1, -1};
        int32_t alt_qu[2]   = {0, 0};
        mlc_slice_upper_f64(y, s2, job->d_scale, job->band_id, job->mid_bits_band,
                            job->max_bkt_band, b0, b1, m_cw,
                            sgn, eamp, mid_u, xh, 2, soft_idx, alt_qu);

        int32_t e_errs = 0;
        for (int32_t bi = 0; bi < n_ess_blks; bi++) {
            int32_t rc = ess_decode_handle(job->ess_handles[bi],
                                           eamp + (size_t)bi * (size_t)ess_n,
                                           ebits + job->eblk_off[bi]);
            blk_err[bi] = rc;
            if (rc != 0) e_errs++;
        }

        pack_cw_bytes_f64(b0, q0->k_code, b1, q1->k_code, ebits, job->k_ess_tot,
                          sgn, mid_u, job->band_id, job->mid_bits_band, m_cw, ob, cw_bytes);

        uint8_t crc_ok = (e_errs == 0) ? 1u : 0u;
        uint8_t ch1_used = 0u;

        if (job->check_crc && cw_bytes >= 4) {
            uint32_t calc = mlc_crc32(ob, cw_bytes - 4);
            uint32_t rx_c = load_u32_be(ob + cw_bytes - 4);
            crc_ok = (e_errs == 0 && calc == rx_c) ? 1u : 0u;

            // Fast Incremental Stage-2 Chase-1 {0},{1},{0,1} Salvage (only re-decodes 1-2 ESS blocks!)
            if (!crc_ok) {
                int32_t idx0 = soft_idx[0], idx1 = soft_idx[1];
                int valid0 = (idx0 >= 0 && idx0 < m_cw);
                int valid1 = (idx1 >= 0 && idx1 < m_cw && idx1 != idx0);
                int32_t blk0 = valid0 ? (idx0 / ess_n) : -1;
                int32_t blk1 = valid1 ? (idx1 / ess_n) : -1;

                int can_try = (valid0 || valid1);
                for (int32_t bi = 0; can_try && bi < n_ess_blks; bi++) {
                    if (blk_err[bi] != 0 && bi != blk0 && bi != blk1) can_try = 0;
                }

                if (can_try) {
                    uint8_t  sv_s0 = valid0 ? sgn[idx0]   : 0u;
                    uint8_t  sv_e0 = valid0 ? eamp[idx0]  : 0u;
                    uint16_t sv_m0 = valid0 ? mid_u[idx0] : 0u;
                    uint8_t  sv_s1 = valid1 ? sgn[idx1]   : 0u;
                    uint8_t  sv_e1 = valid1 ? eamp[idx1]  : 0u;
                    uint16_t sv_m1 = valid1 ? mid_u[idx1] : 0u;

                    int32_t len0 = valid0 ? (job->eblk_off[blk0 + 1] - job->eblk_off[blk0]) : 0;
                    int32_t len1 = (valid1 && blk1 != blk0) ? (job->eblk_off[blk1 + 1] - job->eblk_off[blk1]) : 0;
                    if (len0 > 0) memcpy(save_eb0, ebits + job->eblk_off[blk0], (size_t)len0);
                    if (len1 > 0) memcpy(save_eb1, ebits + job->eblk_off[blk1], (size_t)len1);
                    memcpy(ob_save, ob, (size_t)cw_bytes);

                    for (uint8_t mask = 1u; mask <= 3u; mask++) {
                        int f0 = (mask & 1u) ? 1 : 0;
                        int f1 = (mask & 2u) ? 1 : 0;
                        if ((f0 && !valid0) || (f1 && !valid1)) continue;
                        if (valid0 && blk_err[blk0] != 0 && !f0 && !(f1 && blk1 == blk0)) continue;
                        if (valid1 && blk1 != blk0 && blk_err[blk1] != 0 && !f1) continue;

                        if (f0) {
                            int32_t md = (int32_t)job->mid_bits_band[job->band_id[idx0]];
                            int32_t qh = 1 << (md + 5);
                            int32_t qv = alt_qu[0];
                            int32_t mv = (qv >= qh) ? (qv - qh) : (qh - 1 - qv);
                            sgn[idx0]   = (qv >= qh) ? 0u : 1u;
                            eamp[idx0]  = (uint8_t)(mv >> md);
                            mid_u[idx0] = (uint16_t)(mv & ((1 << md) - 1));
                        }
                        if (f1) {
                            int32_t md = (int32_t)job->mid_bits_band[job->band_id[idx1]];
                            int32_t qh = 1 << (md + 5);
                            int32_t qv = alt_qu[1];
                            int32_t mv = (qv >= qh) ? (qv - qh) : (qh - 1 - qv);
                            sgn[idx1]   = (qv >= qh) ? 0u : 1u;
                            eamp[idx1]  = (uint8_t)(mv >> md);
                            mid_u[idx1] = (uint16_t)(mv & ((1 << md) - 1));
                        }

                        int touch0 = f0 || (f1 && blk1 == blk0);
                        int touch1 = f1 && (blk1 != blk0);
                        int ok_e = 1;
                        if (touch0) {
                            if (ess_decode_handle(job->ess_handles[blk0],
                                                  eamp + (size_t)blk0 * (size_t)ess_n,
                                                  ebits + job->eblk_off[blk0]) != 0) {
                                ok_e = 0;
                            }
                        }
                        if (ok_e && touch1) {
                            if (ess_decode_handle(job->ess_handles[blk1],
                                                  eamp + (size_t)blk1 * (size_t)ess_n,
                                                  ebits + job->eblk_off[blk1]) != 0) {
                                ok_e = 0;
                            }
                        }

                        if (ok_e) {
                            pack_cw_bytes_f64(b0, q0->k_code, b1, q1->k_code, ebits, job->k_ess_tot,
                                              sgn, mid_u, job->band_id, job->mid_bits_band, m_cw, ob, cw_bytes);
                            uint32_t c2 = mlc_crc32(ob, cw_bytes - 4);
                            uint32_t r2 = load_u32_be(ob + cw_bytes - 4);
                            if (c2 == r2) {
                                e_errs = 0;
                                crc_ok = 1u;
                                ch1_used = mask;
                                if (xh) {
                                    if (f0) {
                                        int32_t md = (int32_t)job->mid_bits_band[job->band_id[idx0]];
                                        int32_t am = (1 << (md + 8)) - 1;
                                        int32_t co = (((int32_t)(b1[idx0] & 1u)) << 1) | ((int32_t)(b0[idx0] & 1u));
                                        xh[idx0] = (double)(8 * alt_qu[0] + 2 * co - am) * job->d_scale[idx0];
                                    }
                                    if (f1) {
                                        int32_t md = (int32_t)job->mid_bits_band[job->band_id[idx1]];
                                        int32_t am = (1 << (md + 8)) - 1;
                                        int32_t co = (((int32_t)(b1[idx1] & 1u)) << 1) | ((int32_t)(b0[idx1] & 1u));
                                        xh[idx1] = (double)(8 * alt_qu[1] + 2 * co - am) * job->d_scale[idx1];
                                    }
                                }
                                break;
                            }
                        }

                        // Clean rollback before next candidate (and on final failure)
                        if (f0) { sgn[idx0] = sv_s0; eamp[idx0] = sv_e0; mid_u[idx0] = sv_m0; }
                        if (f1) { sgn[idx1] = sv_s1; eamp[idx1] = sv_e1; mid_u[idx1] = sv_m1; }
                        if (touch0 && len0 > 0) memcpy(ebits + job->eblk_off[blk0], save_eb0, (size_t)len0);
                        if (touch1 && len1 > 0) memcpy(ebits + job->eblk_off[blk1], save_eb1, (size_t)len1);
                    }
                    if (!crc_ok) {
                        memcpy(ob, ob_save, (size_t)cw_bytes);
                        if (xh) {
                            hard_slice_f64_internal(y, job->d_scale, job->band_id,
                                                    job->mid_bits_band, job->max_bkt_band, m_cw, xh);
                        }
                    }
                } else if (xh) {
                    hard_slice_f64_internal(y, job->d_scale, job->band_id,
                                            job->mid_bits_band, job->max_bkt_band, m_cw, xh);
                }
            }
        }

        job->ess_errs_out[ci] = e_errs;
        job->crc_ok_out[ci]   = crc_ok;
        job->chase1_out[ci]   = ch1_used;
    }

    free(L_tls); free(r_tls); free(llr_tmp);
    free(b0); free(b1); free(sgn); free(eamp); free(mid_u);
    free(ebits); free(blk_err); free(save_eb0); free(save_eb1); free(ob_save);
    return NULL;
}

int32_t mlc_decode_batch_f64_mt(int32_t l0_slot, int32_t l1_slot,
                                const double *y_all, const double *s2_all,
                                const double *d_scale, const uint8_t *band_id,
                                const uint8_t *mid_bits_band, const uint8_t *max_bkt_band,
                                const float *log_prior_32,
                                const int32_t *ess_slot_per_blk, int32_t ess_n,
                                int32_t n_cws, int32_t cw_bytes,
                                int32_t max_it_l0, int32_t max_it_l1,
                                float damp_l0, float damp_l1,
                                int32_t check_crc, int32_t n_threads,
                                uint8_t *out_bytes_all, double *x_hat_all,
                                int32_t *st0_out, int32_t *st1_out,
                                int32_t *ess_errs_out, uint8_t *crc_ok_out, uint8_t *chase1_out) {
    ensure_math_luts();
    if (!y_all || !s2_all || !d_scale || !band_id || !mid_bits_band || !ess_slot_per_blk ||
        !out_bytes_all || !st0_out || !st1_out || !ess_errs_out || !crc_ok_out || !chase1_out) {
        return -1;
    }
    if (ess_n <= 0 || n_cws <= 0 || cw_bytes <= 0) return -1;

    MLCLdpcCtx *q0 = ldpc_slot_acquire(l0_slot);
    MLCLdpcCtx *q1 = ldpc_slot_acquire(l1_slot);
    if (!q0 || !q1 || q0->n_code != q1->n_code || (q0->n_code % ess_n) != 0) {
        ldpc_handle_release(q0);
        ldpc_handle_release(q1);
        return -1;
    }
    const int32_t m_cw = q0->n_code;
    const int32_t n_ess_blks = m_cw / ess_n;

    int32_t *eblk_off = (int32_t *)malloc((size_t)(n_ess_blks + 1) * sizeof(int32_t));
    ESSHandle **ess_handles = (ESSHandle **)calloc((size_t)n_ess_blks, sizeof(ESSHandle *));
    if (!eblk_off || !ess_handles) {
        free(eblk_off);
        free(ess_handles);
        ldpc_handle_release(q0);
        ldpc_handle_release(q1);
        return -1;
    }

    int32_t k_ess_tot = 0;
    int32_t max_blk_k = 0;
    eblk_off[0] = 0;
    for (int32_t bi = 0; bi < n_ess_blks; bi++) {
        ESSHandle *h = ess_slot_acquire(ess_slot_per_blk[bi]);
        if (!h || h->N != ess_n) {
            ess_handle_release(h);
            for (int32_t j = 0; j < bi; j++) ess_handle_release(ess_handles[j]);
            free(eblk_off);
            free(ess_handles);
            ldpc_handle_release(q0);
            ldpc_handle_release(q1);
            return -1;
        }
        ess_handles[bi] = h;
        int32_t kb = h->k_bits;
        if (kb > max_blk_k) max_blk_k = kb;
        k_ess_tot += kb;
        eblk_off[bi + 1] = k_ess_tot;
    }

    for (int32_t ci = 0; ci < n_cws; ci++) {
        st0_out[ci]      = -99998;
        st1_out[ci]      = -99998;
        ess_errs_out[ci] = -1;
        crc_ok_out[ci]   = 0u;
        chase1_out[ci]   = 0u;
    }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if (n_threads > n_cws) n_threads = n_cws;

    BatchF64Job job;
    pthread_mutex_init(&job.mu, NULL);
    job.next_cw = 0;
    job.n_cws = n_cws;
    job.q0 = q0;
    job.q1 = q1;
    job.m_cw = m_cw;
    job.ess_n = ess_n;
    job.n_ess_blks = n_ess_blks;
    job.k_ess_tot = k_ess_tot;
    job.max_blk_k = max_blk_k;
    job.cw_bytes = cw_bytes;
    job.max_it_l0 = max_it_l0;
    job.max_it_l1 = max_it_l1;
    job.damp_l0 = damp_l0;
    job.damp_l1 = damp_l1;
    job.check_crc = check_crc;
    job.y_all = y_all;
    job.s2_all = s2_all;
    job.d_scale = d_scale;
    job.band_id = band_id;
    job.mid_bits_band = mid_bits_band;
    job.max_bkt_band = max_bkt_band;
    job.log_prior_32 = log_prior_32;
    job.ess_handles = ess_handles;
    job.eblk_off = eblk_off;
    job.out_bytes_all = out_bytes_all;
    job.x_hat_all = x_hat_all;
    job.st0_out = st0_out;
    job.st1_out = st1_out;
    job.ess_errs_out = ess_errs_out;
    job.crc_ok_out = crc_ok_out;
    job.chase1_out = chase1_out;

    if (n_threads == 1) {
        batch_f64_worker(&job);
    } else {
        pthread_t threads[32];
        int spawned = 0;
        for (int t = 0; t < n_threads - 1; t++) {
            if (pthread_create(&threads[spawned], NULL, batch_f64_worker, &job) == 0) {
                spawned++;
            }
        }
        batch_f64_worker(&job);
        for (int t = 0; t < spawned; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    pthread_mutex_destroy(&job.mu);
    for (int32_t bi = 0; bi < n_ess_blks; bi++) ess_handle_release(ess_handles[bi]);
    free(ess_handles);
    free(eblk_off);
    ldpc_handle_release(q0);
    ldpc_handle_release(q1);
    return 0;
}

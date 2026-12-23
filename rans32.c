// rans32.c — Hardened Deterministic Multi-Chunk 32-Bit rANS + Top-K/Escape Quantized CDF Engine
// Zero external dependencies; compiles cleanly under -Wall -Wextra -Werror:
//   clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-math-errno -fno-trapping-math \
//         -shared -fPIC rans32.c -o librans32.dylib -lm

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#define RANS_L      (1u << 16)        // 65,536 -> exact 16-bit renormalization
#define FREQ_BITS   15
#define FREQ_M      (1u << FREQ_BITS) // 32,768
#define MAX_TOPK    2048
#define RADIX_MAX_V (1 << 20)         // 1,048,576 max vocab for 2-pass 10-bit radix sort

// -----------------------------------------------------------------------------
// Exact Power-of-2 Escape Split Parameters (Zero Non-Pow2 Division)
//   lo = tok & 511        (9 bits -> lo_freq = 64)
//   hi = tok >> 9         (hi_bits in [1..11] -> hi_freq = 32768 >> hi_bits)
// -----------------------------------------------------------------------------
static inline void calc_esc_params(int32_t vocab_size, uint16_t *lo_freq, uint16_t *hi_freq) {
    *lo_freq = (uint16_t)(FREQ_M >> 9); // 64
    int32_t hi_need = (vocab_size + 511) >> 9;
    int32_t hi_bits = 1;
    while (hi_bits < 11 && (1 << hi_bits) < hi_need) hi_bits++;
    *hi_freq = (uint16_t)(FREQ_M >> hi_bits);
}

// -----------------------------------------------------------------------------
// Fast Deterministic Sort of K (token_id, logit) Pairs by token_id Ascending
// Adaptive 2-pass 8/9/10-bit radix sort: O(K), zero recursion, zero heap allocs.
// -----------------------------------------------------------------------------
static void sort_topk_by_id(const int32_t *in_id, const float *in_lg, int32_t K,
                            int32_t *out_id, float *out_lg) {
    int use_radix = 1;
    int32_t max_id = 0;
    for (int32_t i = 0; i < K; i++) {
        int32_t v = in_id[i];
        if (v < 0 || v >= RADIX_MAX_V) {
            use_radix = 0;
            break;
        }
        if (v > max_id) max_id = v;
    }

    if (use_radix) {
        int32_t bits = 10;
        if (max_id < (1 << 16)) {
            bits = 8;
        } else if (max_id < (1 << 18)) {
            bits = 9;
        }
        const uint32_t nb = 1u << bits;
        const uint32_t mask = nb - 1u;

        uint16_t cnt[1024];
        int32_t tmp_id[MAX_TOPK];
        float tmp_lg[MAX_TOPK];

        // Pass 1: low `bits`
        memset(cnt, 0, (size_t)nb * sizeof(uint16_t));
        for (int32_t i = 0; i < K; i++) cnt[(uint32_t)in_id[i] & mask]++;
        uint16_t sum = 0;
        for (uint32_t b = 0; b < nb; b++) {
            uint16_t c = cnt[b];
            cnt[b] = sum;
            sum = (uint16_t)(sum + c);
        }
        for (int32_t i = 0; i < K; i++) {
            uint16_t pos = cnt[(uint32_t)in_id[i] & mask]++;
            tmp_id[pos] = in_id[i];
            tmp_lg[pos] = in_lg[i];
        }

        // Pass 2: high `bits`
        memset(cnt, 0, (size_t)nb * sizeof(uint16_t));
        for (int32_t i = 0; i < K; i++) cnt[((uint32_t)tmp_id[i] >> bits) & mask]++;
        sum = 0;
        for (uint32_t b = 0; b < nb; b++) {
            uint16_t c = cnt[b];
            cnt[b] = sum;
            sum = (uint16_t)(sum + c);
        }
        for (int32_t i = 0; i < K; i++) {
            uint16_t pos = cnt[((uint32_t)tmp_id[i] >> bits) & mask]++;
            out_id[pos] = tmp_id[i];
            out_lg[pos] = tmp_lg[i];
        }
        return;
    }

    // Fallback shellsort for arbitrary int32_t IDs
    memcpy(out_id, in_id, (size_t)K * sizeof(int32_t));
    memcpy(out_lg, in_lg, (size_t)K * sizeof(float));
    for (int32_t gap = K >> 1; gap > 0; gap >>= 1) {
        for (int32_t i = gap; i < K; i++) {
            int32_t tid = out_id[i];
            float tlg = out_lg[i];
            int32_t j = i;
            while (j >= gap && out_id[j - gap] > tid) {
                out_id[j] = out_id[j - gap];
                out_lg[j] = out_lg[j - gap];
                j -= gap;
            }
            out_id[j] = tid;
            out_lg[j] = tlg;
        }
    }
}

// -----------------------------------------------------------------------------
// Exact Deterministic 15-Bit Quantized Top-K + Escape CDF Builder
// Shared identically by TX and RX. Every freq[0..K] >= 1, sum == 32,768.
// -----------------------------------------------------------------------------
static void build_topk_cdf_one(const int32_t *in_id, const float *in_lg, float lse_f,
                               int32_t K, int32_t *sorted_id,
                               uint16_t *freq_out, uint16_t *cdf_out) {
    float sorted_lg[MAX_TOPK];
    sort_topk_by_id(in_id, in_lg, K, sorted_id, sorted_lg);

    const int lse_ok = isfinite(lse_f);
    const double lse = lse_ok ? (double)lse_f : 0.0;
    double p[MAX_TOPK];
    double sum_p = 0.0;

    for (int32_t i = 0; i < K; i++) {
        double v = (double)sorted_lg[i];
        double pi = 0.0;
        if (lse_ok && isfinite(v)) {
            double d = v - lse;
            if (d > 0.0) d = 0.0;
            if (d > -40.0) pi = exp(d);
        }
        p[i] = pi;
        sum_p += pi;
    }
    double p_esc = (sum_p < 1.0) ? (1.0 - sum_p) : 0.0;
    double denom = sum_p + p_esc;

    int32_t budget = (int32_t)FREQ_M - (K + 1);
    double scale = (denom > 1e-12 && budget > 0) ? ((double)budget / denom) : 0.0;

    int32_t total = 0;
    int32_t best_i = 0;
    int32_t best_f = -1;
    for (int32_t i = 0; i < K; i++) {
        int32_t f = 1 + (int32_t)(p[i] * scale);
        freq_out[i] = (uint16_t)f;
        total += f;
        if (f > best_f) {
            best_f = f;
            best_i = i;
        }
    }
    int32_t f_esc = 1 + (int32_t)(p_esc * scale);
    freq_out[K] = (uint16_t)f_esc;
    total += f_esc;
    if (f_esc > best_f) {
        best_f = f_esc;
        best_i = K;
    }

    int32_t rem = (int32_t)FREQ_M - total;
    if (rem > 0) {
        freq_out[best_i] = (uint16_t)((int32_t)freq_out[best_i] + rem);
    } else if (rem < 0) {
        int32_t excess = -rem;
        for (int32_t i = 0; i <= K && excess > 0; i++) {
            int32_t avail = (int32_t)freq_out[i] - 1;
            int32_t take = (avail < excess) ? avail : excess;
            if (take > 0) {
                freq_out[i] = (uint16_t)((int32_t)freq_out[i] - take);
                excess -= take;
            }
        }
    }

    uint16_t acc = 0;
    for (int32_t i = 0; i <= K; i++) {
        cdf_out[i] = acc;
        acc = (uint16_t)(acc + freq_out[i]);
    }
    cdf_out[K + 1] = acc; // Guaranteed == FREQ_M (32,768)
}

// -----------------------------------------------------------------------------
// Core 32-Bit rANS Primitives (16-Bit Renormalization, Bijective)
// -----------------------------------------------------------------------------
static inline void rans_enc_put(uint32_t *x_p, uint16_t **wp_p, uint16_t start, uint16_t freq) {
    uint32_t x = *x_p;
    uint64_t x_max = ((uint64_t)freq) << 17; // ((RANS_L / FREQ_M) << 16) * freq
    if ((uint64_t)x >= x_max) {
        *--(*wp_p) = (uint16_t)(x & 0xFFFFu);
        x >>= 16;
    }
    *x_p = ((x / (uint32_t)freq) << FREQ_BITS) + (x % (uint32_t)freq) + (uint32_t)start;
}

static inline void rans_dec_advance(uint32_t *x_p, const uint16_t **rp_p, const uint16_t *rp_end,
                                    uint16_t start, uint16_t freq) {
    uint32_t x = *x_p;
    uint32_t slot = x & (FREQ_M - 1u);
    x = (uint32_t)freq * (x >> FREQ_BITS) + (slot - (uint32_t)start);
    if (x < RANS_L && *rp_p < rp_end) {
        x = (x << 16) | (uint32_t)(*(*rp_p)++);
    }
    *x_p = x;
}

// -----------------------------------------------------------------------------
// Batched TX Step: Record (start, freq, esc_tok) Onto Forward Tape for Step t
// -----------------------------------------------------------------------------
typedef struct {
    int32_t top_k;
    int32_t step_t;
    int32_t max_t;
    const uint8_t *active;
    const int32_t *target_tok;
    const int32_t *top_ids;
    const float *top_logits;
    const float *lse;
    uint16_t *out_start;
    uint16_t *out_freq;
    int32_t *out_esc_tok;
    int32_t *out_esc_cnt;
} TxStepCtx;

static void tx_step_worker(void *arg, size_t b_sz) {
    const TxStepCtx *c = (const TxStepCtx *)arg;
    int32_t b = (int32_t)b_sz;
    if (!c->active[b]) return;

    int32_t K = c->top_k;
    int32_t sorted_id[MAX_TOPK];
    uint16_t freq[MAX_TOPK + 1];
    uint16_t cdf[MAX_TOPK + 2];

    build_topk_cdf_one(
        c->top_ids + (size_t)b * (size_t)K,
        c->top_logits + (size_t)b * (size_t)K,
        c->lse[b], K, sorted_id, freq, cdf
    );

    int32_t tgt = c->target_tok[b];
    int32_t lo = 0, hi = K - 1, hit = -1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t mv = sorted_id[mid];
        if (mv == tgt) {
            hit = mid;
            break;
        }
        if (mv < tgt) lo = mid + 1;
        else hi = mid - 1;
    }

    size_t pos = (size_t)b * (size_t)c->max_t + (size_t)c->step_t;
    if (hit >= 0) {
        c->out_start[pos] = cdf[hit];
        c->out_freq[pos] = freq[hit];
        c->out_esc_tok[pos] = -1;
    } else {
        c->out_start[pos] = cdf[K];
        c->out_freq[pos] = freq[K];
        c->out_esc_tok[pos] = tgt;
        if (c->out_esc_cnt) c->out_esc_cnt[b]++;
    }
}

int32_t rans_tx_record_step_batch(int32_t n_chunks, int32_t top_k, int32_t step_t, int32_t max_t,
                                  const uint8_t *active, const int32_t *target_tok,
                                  const int32_t *top_ids, const float *top_logits, const float *lse,
                                  uint16_t *out_start, uint16_t *out_freq, int32_t *out_esc_tok,
                                  int32_t *out_esc_cnt) {
    if (n_chunks <= 0 || top_k <= 0 || top_k > MAX_TOPK || step_t < 0 || step_t >= max_t) return -1;
    if (!active || !target_tok || !top_ids || !top_logits || !lse ||
        !out_start || !out_freq || !out_esc_tok) return -1;
    for (int32_t b = 0; b < n_chunks; b++) {
        if (active[b] && target_tok[b] < 0) return -1;
    }

    TxStepCtx ctx = {
        top_k, step_t, max_t, active, target_tok, top_ids, top_logits, lse,
        out_start, out_freq, out_esc_tok, out_esc_cnt
    };
#ifdef __APPLE__
    if (n_chunks >= 16) {
        dispatch_apply_f((size_t)n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, tx_step_worker);
        return 0;
    }
#endif
    for (int32_t b = 0; b < n_chunks; b++) tx_step_worker(&ctx, (size_t)b);
    return 0;
}

// Finalize a single chunk's forward tape into a compact LIFO uint16_t rANS stream.
// out_cap_u16 must be >= 3 * n_toks + 4. Returns exact uint16_t length written, or -1 on error.
int32_t rans_tx_finalize_chunk(int32_t n_toks, int32_t vocab_size,
                               const uint16_t *sym_start, const uint16_t *sym_freq,
                               const int32_t *esc_tok,
                               uint16_t *out_u16, int32_t out_cap_u16) {
    if (n_toks < 0 || vocab_size <= 0 || vocab_size > RADIX_MAX_V) return -1;
    if ((int64_t)out_cap_u16 < 3 * (int64_t)n_toks + 4) return -1;
    if (!out_u16) return -1;
    if (n_toks > 0 && (!sym_start || !sym_freq || !esc_tok)) return -1;

    uint16_t lo_freq = 0, hi_freq = 0;
    calc_esc_params(vocab_size, &lo_freq, &hi_freq);

    uint16_t *end_p = out_u16 + out_cap_u16;
    uint16_t *wp = end_p;
    uint32_t x = RANS_L;

    for (int32_t t = n_toks - 1; t >= 0; t--) {
        uint16_t sf = sym_freq[t];
        uint16_t ss = sym_start[t];
        if (sf == 0 || (uint32_t)ss + (uint32_t)sf > FREQ_M) return -1;
        if (esc_tok[t] >= 0) {
            if (esc_tok[t] >= vocab_size) return -1;
            uint32_t tok = (uint32_t)esc_tok[t];
            uint32_t lo = tok & 511u;
            uint32_t hi = tok >> 9;
            rans_enc_put(&x, &wp, (uint16_t)(lo * lo_freq), lo_freq);
            rans_enc_put(&x, &wp, (uint16_t)(hi * hi_freq), hi_freq);
        }
        rans_enc_put(&x, &wp, ss, sf);
    }

    *--wp = (uint16_t)(x & 0xFFFFu);
    *--wp = (uint16_t)(x >> 16);

    int32_t written = (int32_t)(end_p - wp);
    if (wp != out_u16) memmove(out_u16, wp, (size_t)written * sizeof(uint16_t));
    return written;
}

// Parallel batch finalization across n_chunks chunks into flat (n_chunks, stride_u16) output buffer.
typedef struct {
    int32_t max_t;
    int32_t vocab_size;
    int32_t stride_u16;
    const int32_t *chunk_lens;
    const uint16_t *sym_start;
    const uint16_t *sym_freq;
    const int32_t *esc_tok;
    uint16_t *out_u16;
    int32_t *out_lens;
} TxFinalizeCtx;

static void tx_finalize_worker(void *arg, size_t b_sz) {
    const TxFinalizeCtx *c = (const TxFinalizeCtx *)arg;
    int32_t b = (int32_t)b_sz;
    int32_t nt = c->chunk_lens[b];
    size_t tape_off = (size_t)b * (size_t)c->max_t;
    size_t out_off = (size_t)b * (size_t)c->stride_u16;
    c->out_lens[b] = rans_tx_finalize_chunk(
        nt, c->vocab_size,
        c->sym_start + tape_off,
        c->sym_freq + tape_off,
        c->esc_tok + tape_off,
        c->out_u16 + out_off,
        c->stride_u16
    );
}

int32_t rans_tx_finalize_batch(int32_t n_chunks, int32_t max_t, int32_t vocab_size,
                               const int32_t *chunk_lens,
                               const uint16_t *sym_start, const uint16_t *sym_freq,
                               const int32_t *esc_tok,
                               uint16_t *out_u16, int32_t stride_u16, int32_t *out_lens) {
    if (n_chunks <= 0 || max_t <= 0 || vocab_size <= 0 || vocab_size > RADIX_MAX_V) return -1;
    if (!chunk_lens || !sym_start || !sym_freq || !esc_tok || !out_u16 || !out_lens) return -1;
    for (int32_t b = 0; b < n_chunks; b++) {
        if (chunk_lens[b] < 0 || chunk_lens[b] > max_t) return -1;
        if ((int64_t)stride_u16 < 3 * (int64_t)chunk_lens[b] + 4) return -1;
    }

    TxFinalizeCtx ctx = {
        max_t, vocab_size, stride_u16, chunk_lens,
        sym_start, sym_freq, esc_tok, out_u16, out_lens
    };
#ifdef __APPLE__
    if (n_chunks >= 16) {
        dispatch_apply_f((size_t)n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, tx_finalize_worker);
    } else
#endif
    {
        for (int32_t b = 0; b < n_chunks; b++) tx_finalize_worker(&ctx, (size_t)b);
    }

    for (int32_t b = 0; b < n_chunks; b++) {
        if (out_lens[b] < 2) return -1;
    }
    return 0;
}

// -----------------------------------------------------------------------------
// Batched RX Init / Decode Step / Integrity Verify
// -----------------------------------------------------------------------------
int32_t rans_rx_init_batch(int32_t n_chunks, const uint16_t *streams_u16,
                           const int32_t *offsets, const int32_t *lens,
                           uint32_t *states, int32_t *read_pos) {
    if (n_chunks <= 0 || !streams_u16 || !offsets || !lens || !states || !read_pos) return -1;
    for (int32_t b = 0; b < n_chunks; b++) {
        if (offsets[b] < 0 || lens[b] < 2) return -1;
        const uint16_t *p = streams_u16 + offsets[b];
        states[b] = ((uint32_t)p[0] << 16) | (uint32_t)p[1];
        read_pos[b] = 2;
    }
    return 0;
}

typedef struct {
    int32_t top_k;
    int32_t vocab_size;
    uint16_t lo_freq;
    uint16_t hi_freq;
    const uint8_t *active;
    const int32_t *top_ids;
    const float *top_logits;
    const float *lse;
    const uint16_t *streams_u16;
    const int32_t *offsets;
    const int32_t *lens;
    uint32_t *states;
    int32_t *read_pos;
    int32_t *out_tok;
    int32_t *out_esc_cnt;
} RxStepCtx;

static void rx_step_worker(void *arg, size_t b_sz) {
    const RxStepCtx *c = (const RxStepCtx *)arg;
    int32_t b = (int32_t)b_sz;
    if (!c->active[b]) return;

    int32_t K = c->top_k;
    int32_t sorted_id[MAX_TOPK];
    uint16_t freq[MAX_TOPK + 1];
    uint16_t cdf[MAX_TOPK + 2];

    build_topk_cdf_one(
        c->top_ids + (size_t)b * (size_t)K,
        c->top_logits + (size_t)b * (size_t)K,
        c->lse[b], K, sorted_id, freq, cdf
    );

    const uint16_t *base = c->streams_u16 + c->offsets[b];
    const uint16_t *rp = base + c->read_pos[b];
    const uint16_t *rp_end = base + c->lens[b];
    uint32_t x = c->states[b];

    uint32_t slot = x & (FREQ_M - 1u);
    int32_t lo_s = 0, hi_s = K;
    while (lo_s < hi_s) {
        int32_t mid = (lo_s + hi_s + 1) >> 1;
        if ((uint32_t)cdf[mid] <= slot) lo_s = mid;
        else hi_s = mid - 1;
    }
    int32_t r = lo_s;
    rans_dec_advance(&x, &rp, rp_end, cdf[r], freq[r]);

    int32_t tok = 0;
    if (r < K) {
        tok = sorted_id[r];
    } else {
        uint32_t s_hi = x & (FREQ_M - 1u);
        uint32_t hi_v = s_hi / (uint32_t)c->hi_freq;
        rans_dec_advance(&x, &rp, rp_end, (uint16_t)(hi_v * c->hi_freq), c->hi_freq);
        uint32_t s_lo = x & (FREQ_M - 1u);
        uint32_t lo_v = s_lo / (uint32_t)c->lo_freq;
        rans_dec_advance(&x, &rp, rp_end, (uint16_t)(lo_v * c->lo_freq), c->lo_freq);
        tok = (int32_t)((hi_v << 9) | lo_v);
        if (tok >= c->vocab_size) tok = 0;
        if (c->out_esc_cnt) c->out_esc_cnt[b]++;
    }

    c->states[b] = x;
    c->read_pos[b] = (int32_t)(rp - base);
    c->out_tok[b] = tok;
}

int32_t rans_rx_decode_step_batch(int32_t n_chunks, int32_t top_k, int32_t vocab_size,
                                  const uint8_t *active, const int32_t *top_ids,
                                  const float *top_logits, const float *lse,
                                  const uint16_t *streams_u16, const int32_t *offsets,
                                  const int32_t *lens, uint32_t *states, int32_t *read_pos,
                                  int32_t *out_tok, int32_t *out_esc_cnt) {
    if (n_chunks <= 0 || top_k <= 0 || top_k > MAX_TOPK ||
        vocab_size <= 0 || vocab_size > RADIX_MAX_V) return -1;
    if (!active || !top_ids || !top_logits || !lse || !streams_u16 ||
        !offsets || !lens || !states || !read_pos || !out_tok) return -1;
    for (int32_t b = 0; b < n_chunks; b++) {
        if (!active[b]) continue;
        if (offsets[b] < 0 || lens[b] < 2 || read_pos[b] < 2 || read_pos[b] > lens[b]) return -1;
    }

    uint16_t lo_freq = 0, hi_freq = 0;
    calc_esc_params(vocab_size, &lo_freq, &hi_freq);
    RxStepCtx ctx = {
        top_k, vocab_size, lo_freq, hi_freq, active, top_ids, top_logits, lse,
        streams_u16, offsets, lens, states, read_pos, out_tok, out_esc_cnt
    };
#ifdef __APPLE__
    if (n_chunks >= 16) {
        dispatch_apply_f((size_t)n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, rx_step_worker);
        return 0;
    }
#endif
    for (int32_t b = 0; b < n_chunks; b++) rx_step_worker(&ctx, (size_t)b);
    return 0;
}

// Returns count of chunks that failed exact terminal state (state == RANS_L && read_pos == len).
int32_t rans_rx_verify_batch(int32_t n_chunks, const uint32_t *states,
                             const int32_t *read_pos, const int32_t *lens) {
    if (n_chunks < 0 || (n_chunks > 0 && (!states || !read_pos || !lens))) return -1;
    int32_t bad = 0;
    for (int32_t b = 0; b < n_chunks; b++) {
        if (states[b] != RANS_L || read_pos[b] != lens[b]) bad++;
    }
    return bad;
}

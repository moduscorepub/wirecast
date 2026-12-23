// vdsp_stream_rx.c — C99 + Apple Accelerate (vDSP) Live Streaming RX Engine
//
// Components:
//   1. Lock-free power-of-two stereo SPSC ring buffer (C11 _Atomic acquire/release)
//   2. Thread-safe FP64 vDSP_fft_zroptD matching np.fft.rfft to < 1e-14
//      + fused 2x2 MIMO equalizer + pthread batched symbol-FFT/MIMO-EQ
//      + fast C99 PAS codeword gather
//   3. Causal 2-stage polyphase (8x -> 8x = 64x) + 65-tap symmetric linear-phase
//      raised-cosine Kaiser brickwall 22.5 kHz clock-pilot tracker (48/96/192/384 kHz)
//
// Build (zero external dependencies beyond macOS Accelerate/libm/pthread):
//   clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-math-errno -fno-trapping-math \
//         -shared -fPIC vdsp_stream_rx.c -framework Accelerate -lm -lpthread \
//         -o libvdsp_stream_rx.dylib

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

// =============================================================================
// 1. Lock-Free Power-of-Two Stereo SPSC Ring Buffer (StereoRing)
// =============================================================================

typedef struct {
    _Alignas(64) _Atomic size_t wr;
    _Alignas(64) _Atomic size_t rd;
    _Alignas(64) _Atomic uint64_t dropped_frames;
    _Atomic uint64_t overflow_events;
    size_t cap;
    size_t mask;
    double *buf_lr; // Interleaved stereo FP64: 2 * cap doubles [L0, R0, L1, R1, ...]
} StereoRing;

static inline int is_pow2_size(size_t v) {
    return (v >= 64u) && ((v & (v - 1u)) == 0u);
}

size_t ring_struct_size(void) {
    return sizeof(StereoRing);
}

int32_t ring_init(StereoRing *r, size_t cap_frames) {
    if (!r || !is_pow2_size(cap_frames) || cap_frames > ((size_t)1u << 28)) {
        return -1;
    }
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, cap_frames * 2u * sizeof(double)) != 0 || !mem) {
        return -1;
    }
    memset(mem, 0, cap_frames * 2u * sizeof(double));
    atomic_init(&r->wr, 0u);
    atomic_init(&r->rd, 0u);
    atomic_init(&r->dropped_frames, 0u);
    atomic_init(&r->overflow_events, 0u);
    r->cap = cap_frames;
    r->mask = cap_frames - 1u;
    r->buf_lr = (double *)mem;
    return 0;
}

void ring_free(StereoRing *r) {
    if (!r) return;
    free(r->buf_lr);
    r->buf_lr = NULL;
    r->cap = 0u;
    r->mask = 0u;
}

StereoRing *ring_create(size_t cap_frames) {
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, sizeof(StereoRing)) != 0 || !mem) {
        return NULL;
    }
    StereoRing *r = (StereoRing *)mem;
    if (ring_init(r, cap_frames) != 0) {
        free(r);
        return NULL;
    }
    return r;
}

void ring_destroy(StereoRing *r) {
    if (!r) return;
    ring_free(r);
    free(r);
}

size_t ring_capacity(const StereoRing *r) {
    return r ? r->cap : 0u;
}

size_t ring_wr_pos(const StereoRing *r) {
    if (!r) return 0u;
    return atomic_load_explicit(&r->wr, memory_order_acquire);
}

size_t ring_rd_pos(const StereoRing *r) {
    if (!r) return 0u;
    return atomic_load_explicit(&r->rd, memory_order_acquire);
}

uint64_t ring_dropped_frames(const StereoRing *r) {
    if (!r) return 0u;
    return atomic_load_explicit(&r->dropped_frames, memory_order_acquire);
}

uint64_t ring_overflow_events(const StereoRing *r) {
    if (!r) return 0u;
    return atomic_load_explicit(&r->overflow_events, memory_order_acquire);
}

size_t ring_available(const StereoRing *r) {
    if (!r || !r->buf_lr) return 0u;
    size_t w = atomic_load_explicit(&r->wr, memory_order_acquire);
    size_t rd = atomic_load_explicit(&r->rd, memory_order_relaxed);
    return (w >= rd) ? (w - rd) : 0u;
}

size_t ring_free_space(const StereoRing *r) {
    if (!r || !r->buf_lr) return 0u;
    size_t w = atomic_load_explicit(&r->wr, memory_order_relaxed);
    size_t rd = atomic_load_explicit(&r->rd, memory_order_acquire);
    size_t used = (w >= rd) ? (w - rd) : r->cap;
    return (used < r->cap) ? (r->cap - used) : 0u;
}

size_t ring_push_interleaved(StereoRing *r, const double *src_lr, size_t n_frames) {
    if (!r || !r->buf_lr || (!src_lr && n_frames > 0u)) return 0u;
    if (n_frames == 0u) return 0u;

    size_t w = atomic_load_explicit(&r->wr, memory_order_relaxed);
    size_t rd = atomic_load_explicit(&r->rd, memory_order_acquire);
    size_t used = w - rd;
    size_t free_n = (used < r->cap) ? (r->cap - used) : 0u;
    size_t to_write = (n_frames <= free_n) ? n_frames : free_n;

    if (to_write > 0u) {
        size_t w_idx = w & r->mask;
        size_t first = r->cap - w_idx;
        if (first > to_write) first = to_write;
        memcpy(r->buf_lr + 2u * w_idx, src_lr, first * 2u * sizeof(double));
        if (to_write > first) {
            size_t rem = to_write - first;
            memcpy(r->buf_lr, src_lr + 2u * first, rem * 2u * sizeof(double));
        }
        atomic_store_explicit(&r->wr, w + to_write, memory_order_release);
    }

    if (to_write < n_frames) {
        atomic_fetch_add_explicit(&r->dropped_frames, (uint64_t)(n_frames - to_write), memory_order_release);
        atomic_fetch_add_explicit(&r->overflow_events, 1u, memory_order_release);
    }
    return to_write;
}

size_t ring_push_interleaved_f32(StereoRing *r, const float *src_lr, size_t n_frames) {
    if (!r || !r->buf_lr || (!src_lr && n_frames > 0u)) return 0u;
    if (n_frames == 0u) return 0u;

    size_t w = atomic_load_explicit(&r->wr, memory_order_relaxed);
    size_t rd = atomic_load_explicit(&r->rd, memory_order_acquire);
    size_t used = w - rd;
    size_t free_n = (used < r->cap) ? (r->cap - used) : 0u;
    size_t to_write = (n_frames <= free_n) ? n_frames : free_n;

    if (to_write > 0u) {
        size_t w_idx = w & r->mask;
        size_t first = r->cap - w_idx;
        if (first > to_write) first = to_write;
        double *dst0 = r->buf_lr + 2u * w_idx;
        size_t n0 = first * 2u;
        for (size_t i = 0u; i < n0; i++) {
            dst0[i] = (double)src_lr[i];
        }
        if (to_write > first) {
            double *dst1 = r->buf_lr;
            const float *src1 = src_lr + n0;
            size_t n1 = (to_write - first) * 2u;
            for (size_t i = 0u; i < n1; i++) {
                dst1[i] = (double)src1[i];
            }
        }
        atomic_store_explicit(&r->wr, w + to_write, memory_order_release);
    }

    if (to_write < n_frames) {
        atomic_fetch_add_explicit(&r->dropped_frames, (uint64_t)(n_frames - to_write), memory_order_release);
        atomic_fetch_add_explicit(&r->overflow_events, 1u, memory_order_release);
    }
    return to_write;
}

// Consumer: read n_frames starting at (rd + offset_frames) into dst_lr, then advance rd by advance_frames.
// Returns number of frames copied (0 if not enough frames are available yet).
size_t ring_read_window(
    StereoRing *r,
    size_t offset_frames,
    size_t n_frames,
    double *dst_lr,
    size_t advance_frames
) {
    if (!r || !r->buf_lr) return 0u;
    if (n_frames > 0u && !dst_lr) return 0u;

    size_t rd = atomic_load_explicit(&r->rd, memory_order_relaxed);
    size_t w = atomic_load_explicit(&r->wr, memory_order_acquire);
    size_t avail = (w >= rd) ? (w - rd) : 0u;

    if (offset_frames > avail || n_frames > avail - offset_frames || advance_frames > avail) {
        return 0u;
    }

    if (n_frames > 0u) {
        size_t start_idx = (rd + offset_frames) & r->mask;
        size_t first = r->cap - start_idx;
        if (first > n_frames) first = n_frames;
        memcpy(dst_lr, r->buf_lr + 2u * start_idx, first * 2u * sizeof(double));
        if (n_frames > first) {
            size_t rem = n_frames - first;
            memcpy(dst_lr + 2u * first, r->buf_lr, rem * 2u * sizeof(double));
        }
    }

    if (advance_frames > 0u) {
        atomic_store_explicit(&r->rd, rd + advance_frames, memory_order_release);
    }
    return n_frames;
}

// Consumer: non-destructive read by absolute frame index inside [rd .. wr).
size_t ring_read_abs_window(
    const StereoRing *r,
    size_t abs_start_frame,
    size_t n_frames,
    double *dst_lr
) {
    if (!r || !r->buf_lr || (!dst_lr && n_frames > 0u)) return 0u;
    if (n_frames == 0u) return 0u;

    size_t rd = atomic_load_explicit(&r->rd, memory_order_relaxed);
    size_t w = atomic_load_explicit(&r->wr, memory_order_acquire);
    if (abs_start_frame < rd || abs_start_frame > w || n_frames > (w - abs_start_frame)) {
        return 0u;
    }

    size_t start_idx = abs_start_frame & r->mask;
    size_t first = r->cap - start_idx;
    if (first > n_frames) first = n_frames;
    memcpy(dst_lr, r->buf_lr + 2u * start_idx, first * 2u * sizeof(double));
    if (n_frames > first) {
        size_t rem = n_frames - first;
        memcpy(dst_lr + 2u * first, r->buf_lr, rem * 2u * sizeof(double));
    }
    return n_frames;
}

size_t ring_consume(StereoRing *r, size_t advance_frames) {
    if (!r || !r->buf_lr || advance_frames == 0u) return 0u;
    size_t rd = atomic_load_explicit(&r->rd, memory_order_relaxed);
    size_t w = atomic_load_explicit(&r->wr, memory_order_acquire);
    size_t avail = (w >= rd) ? (w - rd) : 0u;
    size_t adv = (advance_frames <= avail) ? advance_frames : avail;
    if (adv > 0u) {
        atomic_store_explicit(&r->rd, rd + adv, memory_order_release);
    }
    return adv;
}

size_t ring_advance_to(StereoRing *r, size_t new_rd) {
    if (!r || !r->buf_lr) return 0u;
    size_t rd = atomic_load_explicit(&r->rd, memory_order_relaxed);
    size_t w = atomic_load_explicit(&r->wr, memory_order_acquire);
    if (new_rd <= rd) return 0u;
    if (new_rd > w) new_rd = w;
    atomic_store_explicit(&r->rd, new_rd, memory_order_release);
    return new_rd - rd;
}

// =============================================================================
// 2. Thread-Safe Double-Precision vDSP_fft_zroptD & Fused 2x2 MIMO Equalizer
// =============================================================================

#define VDSP_MAX_LOG2N 15
#define VDSP_MAX_N     (1 << VDSP_MAX_LOG2N)      // 32768
#define VDSP_MAX_HALF  (VDSP_MAX_N >> 1)          // 16384

typedef struct {
    double *a_re;
    double *a_im;
    double *c_re;
    double *c_im;
    double *b_re;
    double *b_im;
    double *a2_re;
    double *a2_im;
    double *c2_re;
    double *c2_im;
    void   *slab;
} VdspScratch;

static FFTSetupD       g_fft_setup = NULL;
static pthread_once_t  g_vdsp_once = PTHREAD_ONCE_INIT;
static pthread_key_t   g_scratch_key;
static int             g_vdsp_ready = 0;

static void vdsp_destroy_scratch(void *ptr) {
    VdspScratch *sc = (VdspScratch *)ptr;
    if (!sc) return;
    free(sc->slab);
    free(sc);
}

static void vdsp_init_once_impl(void) {
    g_fft_setup = vDSP_create_fftsetupD((vDSP_Length)VDSP_MAX_LOG2N, kFFTRadix2);
    if (g_fft_setup != NULL) {
        if (pthread_key_create(&g_scratch_key, vdsp_destroy_scratch) == 0) {
            g_vdsp_ready = 1;
        } else {
            vDSP_destroy_fftsetupD(g_fft_setup);
            g_fft_setup = NULL;
        }
    }
}

__attribute__((destructor))
static void vdsp_library_cleanup(void) {
    if (g_vdsp_ready) {
        void *p = pthread_getspecific(g_scratch_key);
        if (p) {
            pthread_setspecific(g_scratch_key, NULL);
            vdsp_destroy_scratch(p);
        }
        pthread_key_delete(g_scratch_key);
        if (g_fft_setup) {
            vDSP_destroy_fftsetupD(g_fft_setup);
            g_fft_setup = NULL;
        }
        g_vdsp_ready = 0;
    }
}

static inline int vdsp_ensure_init(void) {
    pthread_once(&g_vdsp_once, vdsp_init_once_impl);
    return g_vdsp_ready;
}

static VdspScratch *vdsp_alloc_scratch(void) {
    VdspScratch *sc = (VdspScratch *)calloc(1u, sizeof(VdspScratch));
    if (!sc) return NULL;
    // 10 arrays of VDSP_MAX_HALF doubles = 10 * 16384 * 8 = 1.25 MB (64-byte aligned)
    size_t slab_bytes = 10u * (size_t)VDSP_MAX_HALF * sizeof(double);
    if (posix_memalign(&sc->slab, 64u, slab_bytes) != 0 || !sc->slab) {
        free(sc);
        return NULL;
    }
    double *p = (double *)sc->slab;
    sc->a_re  = p + 0 * VDSP_MAX_HALF;
    sc->a_im  = p + 1 * VDSP_MAX_HALF;
    sc->c_re  = p + 2 * VDSP_MAX_HALF;
    sc->c_im  = p + 3 * VDSP_MAX_HALF;
    sc->b_re  = p + 4 * VDSP_MAX_HALF;
    sc->b_im  = p + 5 * VDSP_MAX_HALF;
    sc->a2_re = p + 6 * VDSP_MAX_HALF;
    sc->a2_im = p + 7 * VDSP_MAX_HALF;
    sc->c2_re = p + 8 * VDSP_MAX_HALF;
    sc->c2_im = p + 9 * VDSP_MAX_HALF;
    return sc;
}

static inline VdspScratch *vdsp_get_tls_scratch(void) {
    VdspScratch *sc = (VdspScratch *)pthread_getspecific(g_scratch_key);
    if (__builtin_expect(sc == NULL, 0)) {
        sc = vdsp_alloc_scratch();
        if (!sc) return NULL;
        pthread_setspecific(g_scratch_key, sc);
    }
    return sc;
}

static inline int vdsp_log2n_checked(int32_t n_fft) {
    switch (n_fft) {
        case 1024:  return 10;
        case 2048:  return 11;
        case 4096:  return 12;
        case 8192:  return 13;
        case 16384: return 14;
        case 32768: return 15;
        default:    return -1;
    }
}

static inline int32_t resolve_n_threads(int32_t req_threads, int32_t work_items) {
    if (work_items <= 1) return 1;
    int32_t nt = req_threads;
    if (nt <= 0) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu < 1) ncpu = 1;
        if (ncpu > 12) ncpu = 12;
        nt = (int32_t)ncpu;
    }
    if (nt > 16) nt = 16;
    if (nt > work_items) nt = work_items;
    if (nt < 1) nt = 1;
    return nt;
}

// Exact double-precision real-to-complex FFT matching np.fft.rfft(x_in, n=n_fft) to < 1e-14.
// out_re, out_im each have length (n_fft / 2 + 1). Zero mutexes on hot path.
int32_t vdsp_rfft_exact(
    const double *x_in,
    int32_t n_fft,
    double *out_re,
    double *out_im
) {
    int log2n = vdsp_log2n_checked(n_fft);
    if (log2n < 0 || !x_in || !out_re || !out_im) return -1;
    if (!vdsp_ensure_init()) return -1;
    VdspScratch *sc = vdsp_get_tls_scratch();
    if (!sc) return -1;

    const vDSP_Length half = (vDSP_Length)(n_fft >> 1);
    DSPDoubleSplitComplex A = { sc->a_re, sc->a_im };
    DSPDoubleSplitComplex C = { sc->c_re, sc->c_im };
    DSPDoubleSplitComplex B = { sc->b_re, sc->b_im };

    vDSP_ctozD((const DSPDoubleComplex *)x_in, 2, &A, 1, half);
    vDSP_fft_zroptD(g_fft_setup, &A, 1, &C, 1, &B, (vDSP_Length)log2n, kFFTDirection_Forward);

    const double scale = 0.5;
    vDSP_vsmulD(sc->c_re, 1, &scale, out_re, 1, half);
    vDSP_vsmulD(sc->c_im, 1, &scale, out_im, 1, half);
    out_re[half] = out_im[0];
    out_im[0] = 0.0;
    out_im[half] = 0.0;
    return 0;
}

// Interleaved complex128 output variant: out_c128 has length 2 * (n_fft / 2 + 1) doubles.
int32_t vdsp_rfft_exact_c128(
    const double *x_in,
    int32_t n_fft,
    double *out_c128
) {
    int log2n = vdsp_log2n_checked(n_fft);
    if (log2n < 0 || !x_in || !out_c128) return -1;
    if (!vdsp_ensure_init()) return -1;
    VdspScratch *sc = vdsp_get_tls_scratch();
    if (!sc) return -1;

    const vDSP_Length half = (vDSP_Length)(n_fft >> 1);
    DSPDoubleSplitComplex A = { sc->a_re, sc->a_im };
    DSPDoubleSplitComplex C = { sc->c_re, sc->c_im };
    DSPDoubleSplitComplex B = { sc->b_re, sc->b_im };

    vDSP_ctozD((const DSPDoubleComplex *)x_in, 2, &A, 1, half);
    vDSP_fft_zroptD(g_fft_setup, &A, 1, &C, 1, &B, (vDSP_Length)log2n, kFFTDirection_Forward);

    const double *cre = sc->c_re;
    const double *cim = sc->c_im;
    out_c128[0] = 0.5 * cre[0];
    out_c128[1] = 0.0;
    for (vDSP_Length k = 1u; k < half; k++) {
        out_c128[2u * k]      = 0.5 * cre[k];
        out_c128[2u * k + 1u] = 0.5 * cim[k];
    }
    out_c128[2u * half]      = 0.5 * cim[0];
    out_c128[2u * half + 1u] = 0.0;
    return 0;
}

// Standalone fused 2x2 MIMO bin equalizer matching NumPy to < 1e-14:
//   eqL[k] = (W00[k]*YL[k] + W01[k]*YR[k]) * rot[k] / cL
//   eqR[k] = (W10[k]*YL[k] + W11[k]*YR[k]) * rot[k] / cR
// rot_c128, cL_re_im, cR_re_im may be NULL (defaults to identity 1+0j).
int32_t mimo_eq_bins_f64(
    const double *YL_c128,
    const double *YR_c128,
    const double *W00_c128,
    const double *W01_c128,
    const double *W10_c128,
    const double *W11_c128,
    int32_t n_bins,
    const double *rot_c128,
    const double *cL_re_im,
    const double *cR_re_im,
    double *eqL_c128,
    double *eqR_c128
) {
    if (!YL_c128 || !YR_c128 || !W00_c128 || !W01_c128 || !W10_c128 || !W11_c128 ||
        !eqL_c128 || !eqR_c128 || n_bins < 0) {
        return -1;
    }
    if (n_bins == 0) return 0;

    double inv_cL_re = 1.0, inv_cL_im = 0.0;
    double inv_cR_re = 1.0, inv_cR_im = 0.0;
    if (cL_re_im) {
        double cr = cL_re_im[0], ci = cL_re_im[1];
        double d = cr * cr + ci * ci;
        if (!(d > 0.0)) return -1;
        inv_cL_re =  cr / d;
        inv_cL_im = -ci / d;
    }
    if (cR_re_im) {
        double cr = cR_re_im[0], ci = cR_re_im[1];
        double d = cr * cr + ci * ci;
        if (!(d > 0.0)) return -1;
        inv_cR_re =  cr / d;
        inv_cR_im = -ci / d;
    }

    const int has_rot = (rot_c128 != NULL);
    const int has_c = (cL_re_im != NULL) || (cR_re_im != NULL);

    for (int32_t k = 0; k < n_bins; k++) {
        const size_t i = (size_t)k * 2u;
        const double ylr = YL_c128[i],     yli = YL_c128[i + 1u];
        const double yrr = YR_c128[i],     yri = YR_c128[i + 1u];
        const double w00r = W00_c128[i],   w00i = W00_c128[i + 1u];
        const double w01r = W01_c128[i],   w01i = W01_c128[i + 1u];
        const double w10r = W10_c128[i],   w10i = W10_c128[i + 1u];
        const double w11r = W11_c128[i],   w11i = W11_c128[i + 1u];

        double elr = (w00r * ylr - w00i * yli) + (w01r * yrr - w01i * yri);
        double eli = (w00r * yli + w00i * ylr) + (w01r * yri + w01i * yrr);
        double err = (w10r * ylr - w10i * yli) + (w11r * yrr - w11i * yri);
        double eri = (w10r * yli + w10i * ylr) + (w11r * yri + w11i * yrr);

        if (has_rot) {
            const double rr = rot_c128[i], ri = rot_c128[i + 1u];
            const double tlr = elr * rr - eli * ri;
            const double tli = elr * ri + eli * rr;
            const double trr = err * rr - eri * ri;
            const double tri = err * ri + eri * rr;
            elr = tlr; eli = tli;
            err = trr; eri = tri;
        }
        if (has_c) {
            const double tlr = elr * inv_cL_re - eli * inv_cL_im;
            const double tli = elr * inv_cL_im + eli * inv_cL_re;
            const double trr = err * inv_cR_re - eri * inv_cR_im;
            const double tri = err * inv_cR_im + eri * inv_cR_re;
            elr = tlr; eli = tli;
            err = trr; eri = tri;
        }
        eqL_c128[i] = elr; eqL_c128[i + 1u] = eli;
        eqR_c128[i] = err; eqR_c128[i + 1u] = eri;
    }
    return 0;
}

static inline void deinterleave_stereo_to_vdsp_split(
    const double *rx_lr_sym,
    int32_t half,
    double *aL_re,
    double *aL_im,
    double *aR_re,
    double *aR_im
) {
    int32_t j = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; j + 1 < half; j += 2) {
        // Loads 4 stereo frames [L(2j), R(2j), L(2j+1), R(2j+1), L(2j+2), R(2j+2), L(2j+3), R(2j+3)]
        float64x2x4_t v = vld4q_f64(rx_lr_sym + (size_t)j * 4u);
        vst1q_f64(aL_re + j, v.val[0]);
        vst1q_f64(aR_re + j, v.val[1]);
        vst1q_f64(aL_im + j, v.val[2]);
        vst1q_f64(aR_im + j, v.val[3]);
    }
#endif
    for (; j < half; j++) {
        const double *p = rx_lr_sym + (size_t)j * 4u;
        aL_re[j] = p[0];
        aR_re[j] = p[1];
        aL_im[j] = p[2];
        aR_im[j] = p[3];
    }
}

static inline void fetch_vdsp_bin_scaled(
    const double *c_re,
    const double *c_im,
    int32_t half,
    int32_t b,
    double *re_out,
    double *im_out
) {
    if (b == 0) {
        *re_out = 0.5 * c_re[0];
        *im_out = 0.0;
    } else if (b == half) {
        *re_out = 0.5 * c_im[0];
        *im_out = 0.0;
    } else {
        *re_out = 0.5 * c_re[b];
        *im_out = 0.5 * c_im[b];
    }
}

// =============================================================================
// 2b. Batched pthread Symbol-FFT + Fused 2x2 MIMO Equalizer (Explicit rots/cL/cR)
// =============================================================================

typedef struct {
    const double  *rx_lr;
    int64_t        n_frames;
    const int64_t *sym_i0;
    int32_t        n_syms;
    int32_t        n_fft;
    int            log2n;
    const int32_t *bins;
    int32_t        n_bins;
    const double  *W00;
    const double  *W01;
    const double  *W10;
    const double  *W11;
    const int32_t *pilot_local;
    int32_t        n_pilots;
    const double  *rots_c128; // nullable OR (n_syms, n_bins) complex128
    const double  *cL_c128;   // nullable OR (n_syms,) complex128
    const double  *cR_c128;   // nullable OR (n_syms,) complex128
    double        *eq_lr_out; // nullable OR (n_syms*2, n_bins) complex128
    double        *pil_lr_out;// nullable OR (n_syms*2, n_pilots) complex128
    double        *raw_yl_out;// nullable OR (n_syms, n_bins) complex128
    double        *raw_yr_out;// nullable OR (n_syms, n_bins) complex128
    _Atomic int32_t next_sym;
} BatchEqJob;

static void batch_eq_worker_run(BatchEqJob *job, VdspScratch *sc) {
    const int32_t half = job->n_fft >> 1;
    const int32_t n_bins = job->n_bins;
    const int32_t n_pilots = job->n_pilots;
    const int32_t *bins = job->bins;
    const double *W00 = job->W00;
    const double *W01 = job->W01;
    const double *W10 = job->W10;
    const double *W11 = job->W11;

    DSPDoubleSplitComplex AL = { sc->a_re,  sc->a_im  };
    DSPDoubleSplitComplex CL = { sc->c_re,  sc->c_im  };
    DSPDoubleSplitComplex AR = { sc->a2_re, sc->a2_im };
    DSPDoubleSplitComplex CR = { sc->c2_re, sc->c2_im };
    DSPDoubleSplitComplex B  = { sc->b_re,  sc->b_im  };

    for (;;) {
        int32_t ds = atomic_fetch_add_explicit(&job->next_sym, 1, memory_order_relaxed);
        if (ds >= job->n_syms) break;

        const double *sym_ptr = job->rx_lr + (size_t)job->sym_i0[ds] * 2u;
        deinterleave_stereo_to_vdsp_split(sym_ptr, half, sc->a_re, sc->a_im, sc->a2_re, sc->a2_im);

        vDSP_fft_zroptD(g_fft_setup, &AL, 1, &CL, 1, &B, (vDSP_Length)job->log2n, kFFTDirection_Forward);
        vDSP_fft_zroptD(g_fft_setup, &AR, 1, &CR, 1, &B, (vDSP_Length)job->log2n, kFFTDirection_Forward);

        double inv_cL_re = 1.0, inv_cL_im = 0.0;
        double inv_cR_re = 1.0, inv_cR_im = 0.0;
        const int has_c = (job->cL_c128 != NULL) || (job->cR_c128 != NULL);
        if (job->cL_c128) {
            double cr = job->cL_c128[(size_t)ds * 2u];
            double ci = job->cL_c128[(size_t)ds * 2u + 1u];
            double d = cr * cr + ci * ci;
            if (d > 0.0) { inv_cL_re = cr / d; inv_cL_im = -ci / d; }
        }
        if (job->cR_c128) {
            double cr = job->cR_c128[(size_t)ds * 2u];
            double ci = job->cR_c128[(size_t)ds * 2u + 1u];
            double d = cr * cr + ci * ci;
            if (d > 0.0) { inv_cR_re = cr / d; inv_cR_im = -ci / d; }
        }

        const double *rot_ds = job->rots_c128 ? (job->rots_c128 + (size_t)ds * (size_t)n_bins * 2u) : NULL;
        double *eqL = job->eq_lr_out ? (job->eq_lr_out + (size_t)(ds * 2)     * (size_t)n_bins * 2u) : NULL;
        double *eqR = job->eq_lr_out ? (job->eq_lr_out + (size_t)(ds * 2 + 1) * (size_t)n_bins * 2u) : NULL;
        double *rYL = job->raw_yl_out ? (job->raw_yl_out + (size_t)ds * (size_t)n_bins * 2u) : NULL;
        double *rYR = job->raw_yr_out ? (job->raw_yr_out + (size_t)ds * (size_t)n_bins * 2u) : NULL;

        const double *cLre = sc->c_re,  *cLim = sc->c_im;
        const double *cRre = sc->c2_re, *cRim = sc->c2_im;

        if (eqL || rYL || rYR) {
            for (int32_t k = 0; k < n_bins; k++) {
                const int32_t b = bins[k];
                double ylr, yli, yrr, yri;
                fetch_vdsp_bin_scaled(cLre, cLim, half, b, &ylr, &yli);
                fetch_vdsp_bin_scaled(cRre, cRim, half, b, &yrr, &yri);

                const size_t i = (size_t)k * 2u;
                if (rYL) { rYL[i] = ylr; rYL[i + 1u] = yli; }
                if (rYR) { rYR[i] = yrr; rYR[i + 1u] = yri; }

                if (eqL) {
                    const double w00r = W00[i], w00i = W00[i + 1u];
                    const double w01r = W01[i], w01i = W01[i + 1u];
                    const double w10r = W10[i], w10i = W10[i + 1u];
                    const double w11r = W11[i], w11i = W11[i + 1u];

                    double elr = (w00r * ylr - w00i * yli) + (w01r * yrr - w01i * yri);
                    double eli = (w00r * yli + w00i * ylr) + (w01r * yri + w01i * yrr);
                    double err = (w10r * ylr - w10i * yli) + (w11r * yrr - w11i * yri);
                    double eri = (w10r * yli + w10i * ylr) + (w11r * yri + w11i * yrr);

                    if (rot_ds) {
                        const double rr = rot_ds[i], ri = rot_ds[i + 1u];
                        const double tlr = elr * rr - eli * ri;
                        const double tli = elr * ri + eli * rr;
                        const double trr = err * rr - eri * ri;
                        const double tri = err * ri + eri * rr;
                        elr = tlr; eli = tli;
                        err = trr; eri = tri;
                    }
                    if (has_c) {
                        const double tlr = elr * inv_cL_re - eli * inv_cL_im;
                        const double tli = elr * inv_cL_im + eli * inv_cL_re;
                        const double trr = err * inv_cR_re - eri * inv_cR_im;
                        const double tri = err * inv_cR_im + eri * inv_cR_re;
                        elr = tlr; eli = tli;
                        err = trr; eri = tri;
                    }
                    eqL[i] = elr; eqL[i + 1u] = eli;
                    eqR[i] = err; eqR[i + 1u] = eri;
                }
            }
        }

        if (job->pil_lr_out && job->pilot_local && n_pilots > 0) {
            double *pL = job->pil_lr_out + (size_t)(ds * 2)     * (size_t)n_pilots * 2u;
            double *pR = job->pil_lr_out + (size_t)(ds * 2 + 1) * (size_t)n_pilots * 2u;
            for (int32_t pi = 0; pi < n_pilots; pi++) {
                const int32_t k = job->pilot_local[pi];
                const size_t i = (size_t)k * 2u;
                if (eqL) {
                    pL[(size_t)pi * 2u]      = eqL[i];
                    pL[(size_t)pi * 2u + 1u] = eqL[i + 1u];
                    pR[(size_t)pi * 2u]      = eqR[i];
                    pR[(size_t)pi * 2u + 1u] = eqR[i + 1u];
                } else {
                    const int32_t b = bins[k];
                    double ylr, yli, yrr, yri;
                    fetch_vdsp_bin_scaled(cLre, cLim, half, b, &ylr, &yli);
                    fetch_vdsp_bin_scaled(cRre, cRim, half, b, &yrr, &yri);
                    double elr = (W00[i] * ylr - W00[i + 1u] * yli) + (W01[i] * yrr - W01[i + 1u] * yri);
                    double eli = (W00[i] * yli + W00[i + 1u] * ylr) + (W01[i] * yri + W01[i + 1u] * yrr);
                    double err = (W10[i] * ylr - W10[i + 1u] * yli) + (W11[i] * yrr - W11[i + 1u] * yri);
                    double eri = (W10[i] * yli + W10[i + 1u] * ylr) + (W11[i] * yri + W11[i + 1u] * yrr);
                    if (rot_ds) {
                        const double rr = rot_ds[i], ri = rot_ds[i + 1u];
                        double tlr = elr * rr - eli * ri, tli = elr * ri + eli * rr;
                        double trr = err * rr - eri * ri, tri = err * ri + eri * rr;
                        elr = tlr; eli = tli; err = trr; eri = tri;
                    }
                    if (has_c) {
                        double tlr = elr * inv_cL_re - eli * inv_cL_im, tli = elr * inv_cL_im + eli * inv_cL_re;
                        double trr = err * inv_cR_re - eri * inv_cR_im, tri = err * inv_cR_im + eri * inv_cR_re;
                        elr = tlr; eli = tli; err = trr; eri = tri;
                    }
                    pL[(size_t)pi * 2u]      = elr;
                    pL[(size_t)pi * 2u + 1u] = eli;
                    pR[(size_t)pi * 2u]      = err;
                    pR[(size_t)pi * 2u + 1u] = eri;
                }
            }
        }
    }
}

static void *batch_eq_pthread_entry(void *arg) {
    BatchEqJob *job = (BatchEqJob *)arg;
    VdspScratch *sc = vdsp_alloc_scratch();
    if (sc) {
        batch_eq_worker_run(job, sc);
        vdsp_destroy_scratch(sc);
    }
    return NULL;
}

int32_t vdsp_batch_rfft_mimo_eq_f64(
    const double  *rx_lr,
    int64_t        n_frames,
    const int64_t *sym_i0,
    int32_t        n_syms,
    int32_t        n_fft,
    const int32_t *bins,
    int32_t        n_bins,
    const double  *W00_c128,
    const double  *W01_c128,
    const double  *W10_c128,
    const double  *W11_c128,
    const int32_t *pilot_local,
    int32_t        n_pilots,
    const double  *rots_c128,
    const double  *cL_c128,
    const double  *cR_c128,
    int32_t        n_threads,
    double        *eq_lr_out,
    double        *pil_lr_out,
    double        *raw_yl_out,
    double        *raw_yr_out
) {
    int log2n = vdsp_log2n_checked(n_fft);
    if (log2n < 0 || !rx_lr || !sym_i0 || !bins || !W00_c128 || !W01_c128 || !W10_c128 || !W11_c128 ||
        n_frames < (int64_t)n_fft || n_syms < 0 || n_bins <= 0 || n_pilots < 0) {
        return -1;
    }
    if (n_syms == 0) return 0;
    if (n_pilots > 0 && !pilot_local) return -1;
    if (!vdsp_ensure_init()) return -1;

    const int32_t half = n_fft >> 1;
    for (int32_t k = 0; k < n_bins; k++) {
        if (bins[k] < 0 || bins[k] > half) return -1;
    }
    for (int32_t pi = 0; pi < n_pilots; pi++) {
        if (pilot_local[pi] < 0 || pilot_local[pi] >= n_bins) return -1;
    }
    for (int32_t ds = 0; ds < n_syms; ds++) {
        if (sym_i0[ds] < 0 || sym_i0[ds] + (int64_t)n_fft > n_frames) return -1;
    }

    BatchEqJob job;
    job.rx_lr       = rx_lr;
    job.n_frames    = n_frames;
    job.sym_i0      = sym_i0;
    job.n_syms      = n_syms;
    job.n_fft       = n_fft;
    job.log2n       = log2n;
    job.bins        = bins;
    job.n_bins      = n_bins;
    job.W00         = W00_c128;
    job.W01         = W01_c128;
    job.W10         = W10_c128;
    job.W11         = W11_c128;
    job.pilot_local = pilot_local;
    job.n_pilots    = n_pilots;
    job.rots_c128   = rots_c128;
    job.cL_c128     = cL_c128;
    job.cR_c128     = cR_c128;
    job.eq_lr_out   = eq_lr_out;
    job.pil_lr_out  = pil_lr_out;
    job.raw_yl_out  = raw_yl_out;
    job.raw_yr_out  = raw_yr_out;
    atomic_init(&job.next_sym, 0);

    int32_t nt = resolve_n_threads(n_threads, n_syms);
    if (nt <= 1) {
        VdspScratch *sc = vdsp_get_tls_scratch();
        if (!sc) return -1;
        batch_eq_worker_run(&job, sc);
        return 0;
    }

    pthread_t th[16];
    int32_t spawned = 0;
    for (int32_t t = 0; t < nt - 1; t++) {
        if (pthread_create(&th[t], NULL, batch_eq_pthread_entry, &job) == 0) {
            spawned++;
        } else {
            break;
        }
    }
    VdspScratch *sc_main = vdsp_get_tls_scratch();
    if (!sc_main && spawned == 0) return -1;
    if (sc_main) {
        batch_eq_worker_run(&job, sc_main);
    }
    for (int32_t t = 0; t < spawned; t++) {
        pthread_join(th[t], NULL);
    }
    return 0;
}

// =============================================================================
// 2c. Autonomous Tracked Batched/Streaming FFT + 2x2 MIMO EQ + SLM + ML Tau Fit
//     Matches speedcast_modem._eq_pass_mimo Pass-1 math directly inside C99!
// =============================================================================

static inline double ml_fit_tau_small(
    const double *obs_re,
    const double *obs_im,
    const double *weights,
    const double *k_pil,
    int32_t n_pil,
    double tau_init,
    int32_t n_fft,
    double search_radius
) {
    const double scale = 2.0 * M_PI / (double)n_fft;
    int32_t n_grid = (int32_t)llround(search_radius * 40.0) + 1;
    if (n_grid < 81) n_grid = 81;
    if (n_grid > 513) n_grid = 513;

    double z0_re[64], z0_im[64];
    int32_t np = (n_pil <= 64) ? n_pil : 64;
    for (int32_t p = 0; p < np; p++) {
        double wr = weights[p] * obs_re[p];
        double wi = weights[p] * obs_im[p];
        if (tau_init != 0.0) {
            double ang = -scale * tau_init * k_pil[p];
            double ca = cos(ang), sa = sin(ang);
            z0_re[p] = wr * ca - wi * sa;
            z0_im[p] = wr * sa + wi * ca;
        } else {
            z0_re[p] = wr;
            z0_im[p] = wi;
        }
    }

    double best_score = -1.0;
    int32_t best_gi = n_grid / 2;
    double scores[513];
    const double step = (2.0 * search_radius) / (double)(n_grid - 1);

    for (int32_t gi = 0; gi < n_grid; gi++) {
        double dt = -search_radius + step * (double)gi;
        double sr = 0.0, si = 0.0;
        for (int32_t p = 0; p < np; p++) {
            double ang = -scale * dt * k_pil[p];
            double ca = cos(ang), sa = sin(ang);
            sr += z0_re[p] * ca - z0_im[p] * sa;
            si += z0_re[p] * sa + z0_im[p] * ca;
        }
        double sc = sr * sr + si * si;
        scores[gi] = sc;
        if (sc > best_score) {
            best_score = sc;
            best_gi = gi;
        }
    }

    double dt_best = -search_radius + step * (double)best_gi;
    if (best_gi > 0 && best_gi < n_grid - 1) {
        double y0 = scores[best_gi - 1];
        double y1 = scores[best_gi];
        double y2 = scores[best_gi + 1];
        double denom = (y0 - 2.0 * y1 + y2);
        if (fabs(denom) > 1e-30) {
            double frac = 0.5 * (y0 - y2) / denom;
            if (frac > -1.0 && frac < 1.0) {
                dt_best += frac * step;
            }
        }
    }
    // 2 Newton/golden-free fine parabolic refinements (exact sub-1e-6 sample accuracy!)
    double h = step * 0.25;
    for (int it = 0; it < 3; it++) {
        double pts[3] = { dt_best - h, dt_best, dt_best + h };
        double val[3];
        for (int j = 0; j < 3; j++) {
            double sr = 0.0, si = 0.0;
            for (int32_t p = 0; p < np; p++) {
                double ang = -scale * pts[j] * k_pil[p];
                double ca = cos(ang), sa = sin(ang);
                sr += z0_re[p] * ca - z0_im[p] * sa;
                si += z0_re[p] * sa + z0_im[p] * ca;
            }
            val[j] = sr * sr + si * si;
        }
        double denom = val[0] - 2.0 * val[1] + val[2];
        if (denom < -1e-30) {
            double frac = 0.5 * (val[0] - val[2]) / denom;
            if (frac > -1.0 && frac < 1.0) {
                dt_best += frac * h;
            }
        }
        h *= 0.25;
    }
    return tau_init + dt_best;
}

static inline int32_t detect_slm8_idx(
    const double *p_re,
    const double *p_im,
    const double *w_p,
    const double *k_pil,
    double pred_tau,
    double scale_k,
    const double *W8_8x8
) {
    double wp_re[8], wp_im[8];
    double norm_s = 1e-18;
    for (int i = 0; i < 8; i++) {
        double ang = -scale_k * pred_tau * k_pil[i];
        double ca = cos(ang), sa = sin(ang);
        double rr = p_re[i] * ca - p_im[i] * sa;
        double ri = p_re[i] * sa + p_im[i] * ca;
        wp_re[i] = w_p[i] * rr;
        wp_im[i] = w_p[i] * ri;
        norm_s += hypot(wp_re[i], wp_im[i]);
    }
    int32_t best_m = 0;
    double best_s = -1.0;
    for (int m = 0; m < 8; m++) {
        const double *row = W8_8x8 + m * 8;
        double sr = 0.0, si = 0.0;
        for (int i = 0; i < 8; i++) {
            sr += row[i] * wp_re[i];
            si += row[i] * wp_im[i];
        }
        double sc = hypot(sr, si);
        if (sc > best_s) { best_s = sc; best_m = m; }
    }
    if (best_s < 0.72 * norm_s) {
        static const double dts[4] = { -0.6, -0.3, 0.3, 0.6 };
        for (int ci = 0; ci < 4; ci++) {
            double t = pred_tau + dts[ci];
            for (int i = 0; i < 8; i++) {
                double ang = -scale_k * t * k_pil[i];
                double ca = cos(ang), sa = sin(ang);
                wp_re[i] = w_p[i] * (p_re[i] * ca - p_im[i] * sa);
                wp_im[i] = w_p[i] * (p_re[i] * sa + p_im[i] * ca);
            }
            for (int m = 0; m < 8; m++) {
                const double *row = W8_8x8 + m * 8;
                double sr = 0.0, si = 0.0;
                for (int i = 0; i < 8; i++) {
                    sr += row[i] * wp_re[i];
                    si += row[i] * wp_im[i];
                }
                double sc = hypot(sr, si);
                if (sc > best_s) { best_s = sc; best_m = m; }
            }
        }
    }
    return best_m;
}

typedef struct {
    const double  *rx_lr;
    int64_t        n_frames;
    const int64_t *sym_i0;
    const double  *pred_tau;     // (n_syms,)
    int32_t        n_syms;
    int32_t        n_fft;
    int            log2n;
    const int32_t *bins;         // (n_bins,)
    int32_t        n_bins;
    const int32_t *pilot_local;  // (n_pilots,)
    int32_t        n_pilots;
    const int32_t *data_local;   // (n_data,)
    int32_t        n_data;
    const double  *W00;
    const double  *W01;
    const double  *W10;
    const double  *W11;
    const double  *w_pL;         // (n_pilots,)
    const double  *w_pR;         // (n_pilots,)
    const double  *pL_ref;       // (n_syms, n_pilots) real +-1
    const double  *pR_ref;       // (n_syms, n_pilots) real +-1
    const double  *slm_W8;       // nullable OR (8, 8) real
    const double  *slm_masks;    // nullable OR (8, n_data) complex128
    int32_t        aic_freeze;
    double        *eq_data_out;  // (n_syms * 2, n_data) complex128
    double        *pil_e2_L_out; // (n_syms, n_pilots)
    double        *pil_e2_R_out; // (n_syms, n_pilots)
    double        *evm_L_out;    // (n_syms,)
    double        *evm_R_out;    // (n_syms,)
    double        *tau_out;      // nullable OR (n_syms,)
    double        *cL_out;       // nullable OR (n_syms,) complex128
    double        *cR_out;       // nullable OR (n_syms,) complex128
    int32_t       *slm_L_out;    // nullable OR (n_syms,)
    int32_t       *slm_R_out;    // nullable OR (n_syms,)
    _Atomic int32_t next_sym;
} TrackedEqJob;

static void tracked_eq_worker_run(TrackedEqJob *job, VdspScratch *sc) {
    const int32_t half = job->n_fft >> 1;
    const int32_t n_pil = job->n_pilots;
    const int32_t n_data = job->n_data;
    const int32_t *bins = job->bins;
    const int32_t *pil_loc = job->pilot_local;
    const int32_t *dat_loc = job->data_local;
    const double *W00 = job->W00, *W01 = job->W01, *W10 = job->W10, *W11 = job->W11;
    const double *w_pL = job->w_pL, *w_pR = job->w_pR;
    const double scale_k = 2.0 * M_PI / (double)job->n_fft;

    double k_pil[64], w_tot[64];
    double w_pL_sum = 1e-12, w_pR_sum = 1e-12;
    for (int32_t p = 0; p < n_pil; p++) {
        k_pil[p] = (double)bins[pil_loc[p]];
        w_tot[p] = w_pL[p] + w_pR[p];
        w_pL_sum += w_pL[p];
        w_pR_sum += w_pR[p];
    }

    DSPDoubleSplitComplex AL = { sc->a_re,  sc->a_im  };
    DSPDoubleSplitComplex CL = { sc->c_re,  sc->c_im  };
    DSPDoubleSplitComplex AR = { sc->a2_re, sc->a2_im };
    DSPDoubleSplitComplex CR = { sc->c2_re, sc->c2_im };
    DSPDoubleSplitComplex B  = { sc->b_re,  sc->b_im  };

    for (;;) {
        int32_t ds = atomic_fetch_add_explicit(&job->next_sym, 1, memory_order_relaxed);
        if (ds >= job->n_syms) break;

        const double *sym_ptr = job->rx_lr + (size_t)job->sym_i0[ds] * 2u;
        deinterleave_stereo_to_vdsp_split(sym_ptr, half, sc->a_re, sc->a_im, sc->a2_re, sc->a2_im);

        vDSP_fft_zroptD(g_fft_setup, &AL, 1, &CL, 1, &B, (vDSP_Length)job->log2n, kFFTDirection_Forward);
        vDSP_fft_zroptD(g_fft_setup, &AR, 1, &CR, 1, &B, (vDSP_Length)job->log2n, kFFTDirection_Forward);

        const double *cLre = sc->c_re,  *cLim = sc->c_im;
        const double *cRre = sc->c2_re, *cRim = sc->c2_im;

        // 1. Equalize pilots and run SLM + ML tau fit
        const double *pLr = job->pL_ref + (size_t)ds * (size_t)n_pil;
        const double *pRr = job->pR_ref + (size_t)ds * (size_t)n_pil;
        double pL_re[64], pL_im[64], pR_re[64], pR_im[64];
        for (int32_t p = 0; p < n_pil; p++) {
            const int32_t lk = pil_loc[p];
            const int32_t b = bins[lk];
            const size_t i = (size_t)lk * 2u;
            double ylr, yli, yrr, yri;
            fetch_vdsp_bin_scaled(cLre, cLim, half, b, &ylr, &yli);
            fetch_vdsp_bin_scaled(cRre, cRim, half, b, &yrr, &yri);
            double elr = (W00[i] * ylr - W00[i + 1u] * yli) + (W01[i] * yrr - W01[i + 1u] * yri);
            double eli = (W00[i] * yli + W00[i + 1u] * ylr) + (W01[i] * yri + W01[i + 1u] * yrr);
            double err = (W10[i] * ylr - W10[i + 1u] * yli) + (W11[i] * yrr - W11[i + 1u] * yri);
            double eri = (W10[i] * yli + W10[i + 1u] * ylr) + (W11[i] * yri + W11[i + 1u] * yrr);
            pL_re[p] = elr * pLr[p];
            pL_im[p] = eli * pLr[p];
            pR_re[p] = err * pRr[p];
            pR_im[p] = eri * pRr[p];
        }

        const double pt_ds = job->pred_tau ? job->pred_tau[ds] : 0.0;
        int32_t mL_slm = 0, mR_slm = 0;
        if (job->slm_W8 && job->slm_masks && n_pil == 8) {
            mL_slm = detect_slm8_idx(pL_re, pL_im, w_pL, k_pil, pt_ds, scale_k, job->slm_W8);
            mR_slm = detect_slm8_idx(pR_re, pR_im, w_pR, k_pil, pt_ds, scale_k, job->slm_W8);
            const double *rowL = job->slm_W8 + mL_slm * 8;
            const double *rowR = job->slm_W8 + mR_slm * 8;
            for (int32_t p = 0; p < 8; p++) {
                pL_re[p] *= rowL[p]; pL_im[p] *= rowL[p];
                pR_re[p] *= rowR[p]; pR_im[p] *= rowR[p];
            }
        }
        if (job->slm_L_out) job->slm_L_out[ds] = mL_slm;
        if (job->slm_R_out) job->slm_R_out[ds] = mR_slm;

        double pj_re[64], pj_im[64];
        for (int32_t p = 0; p < n_pil; p++) {
            double inv_wt = 1.0 / (w_tot[p] + 1e-18);
            pj_re[p] = (w_pL[p] * pL_re[p] + w_pR[p] * pR_re[p]) * inv_wt;
            pj_im[p] = (w_pL[p] * pL_im[p] + w_pR[p] * pR_im[p]) * inv_wt;
        }

        double tau_ml = ml_fit_tau_small(pj_re, pj_im, w_tot, k_pil, n_pil, pt_ds, job->n_fft, 2.0);
        const double tau_ml_raw = tau_ml;
        double d_dt = tau_ml - pt_ds;

        double cL_re = 0.0, cL_im = 0.0, cR_re = 0.0, cR_im = 0.0;
        double pLa_re[64], pLa_im[64], pRa_re[64], pRa_im[64];
        for (int32_t p = 0; p < n_pil; p++) {
            double ang = -scale_k * tau_ml * k_pil[p];
            double ca = cos(ang), sa = sin(ang);
            pLa_re[p] = pL_re[p] * ca - pL_im[p] * sa;
            pLa_im[p] = pL_re[p] * sa + pL_im[p] * ca;
            pRa_re[p] = pR_re[p] * ca - pR_im[p] * sa;
            pRa_im[p] = pR_re[p] * sa + pR_im[p] * ca;
            cL_re += w_pL[p] * pLa_re[p]; cL_im += w_pL[p] * pLa_im[p];
            cR_re += w_pR[p] * pRa_re[p]; cR_im += w_pR[p] * pRa_im[p];
        }
        cL_re /= w_pL_sum; cL_im /= w_pL_sum;
        cR_re /= w_pR_sum; cR_im /= w_pR_sum;
        double abs_cL = hypot(cL_re, cL_im);
        double abs_cR = hypot(cR_re, cR_im);
        if (!(abs_cL > 0.4 && abs_cL < 2.5)) { cL_re = 1.0; cL_im = 0.0; }
        if (!(abs_cR > 0.4 && abs_cR < 2.5)) { cR_re = 1.0; cR_im = 0.0; }

        if (job->aic_freeze && fabs(d_dt) < 0.0025 &&
            fabs(atan2(cL_im, cL_re)) < 0.025 && fabs(atan2(cR_im, cR_re)) < 0.025) {
            tau_ml = pt_ds;
            double gLr = 0.0, gRr = 0.0;
            for (int32_t p = 0; p < n_pil; p++) {
                double ang = -scale_k * tau_ml * k_pil[p];
                double ca = cos(ang), sa = sin(ang);
                pLa_re[p] = pL_re[p] * ca - pL_im[p] * sa;
                pLa_im[p] = pL_re[p] * sa + pL_im[p] * ca;
                pRa_re[p] = pR_re[p] * ca - pR_im[p] * sa;
                pRa_im[p] = pR_re[p] * sa + pR_im[p] * ca;
                gLr += w_pL[p] * pLa_re[p];
                gRr += w_pR[p] * pRa_re[p];
            }
            gLr /= w_pL_sum; gRr /= w_pR_sum;
            cL_re = (gLr > 0.4 && gLr < 2.5) ? gLr : 1.0; cL_im = 0.0;
            cR_re = (gRr > 0.4 && gRr < 2.5) ? gRr : 1.0; cR_im = 0.0;
        }

        double inv_cL_d = 1.0 / (cL_re * cL_re + cL_im * cL_im);
        double inv_cL_re =  cL_re * inv_cL_d, inv_cL_im = -cL_im * inv_cL_d;
        double inv_cR_d = 1.0 / (cR_re * cR_re + cR_im * cR_im);
        double inv_cR_re =  cR_re * inv_cR_d, inv_cR_im = -cR_im * inv_cR_d;

        double evmL = 0.0, evmR = 0.0;
        double *pe2L = job->pil_e2_L_out + (size_t)ds * (size_t)n_pil;
        double *pe2R = job->pil_e2_R_out + (size_t)ds * (size_t)n_pil;
        for (int32_t p = 0; p < n_pil; p++) {
            double erL = (pLa_re[p] * inv_cL_re - pLa_im[p] * inv_cL_im) - 1.0;
            double eiL = (pLa_re[p] * inv_cL_im + pLa_im[p] * inv_cL_re);
            double erR = (pRa_re[p] * inv_cR_re - pRa_im[p] * inv_cR_im) - 1.0;
            double eiR = (pRa_re[p] * inv_cR_im + pRa_im[p] * inv_cR_re);
            double e2L = erL * erL + eiL * eiL;
            double e2R = erR * erR + eiR * eiR;
            pe2L[p] = e2L;
            pe2R[p] = e2R;
            evmL += w_pL[p] * e2L;
            evmR += w_pR[p] * e2R;
        }
        job->evm_L_out[ds] = evmL / w_pL_sum;
        job->evm_R_out[ds] = evmR / w_pR_sum;
        if (job->tau_out) job->tau_out[ds] = (job->aic_freeze == 2) ? tau_ml_raw : tau_ml;
        if (job->cL_out) { job->cL_out[(size_t)ds * 2u] = cL_re; job->cL_out[(size_t)ds * 2u + 1u] = cL_im; }
        if (job->cR_out) { job->cR_out[(size_t)ds * 2u] = cR_re; job->cR_out[(size_t)ds * 2u + 1u] = cR_im; }

        // 2. Equalize all data bins directly into eq_data_out[2*ds] & eq_data_out[2*ds+1]
        //    Fast exact phase recurrence with periodic re-anchoring every 64 bins (< 1e-15 drift!)
        double *outL = job->eq_data_out + (size_t)(ds * 2)     * (size_t)n_data * 2u;
        double *outR = job->eq_data_out + (size_t)(ds * 2 + 1) * (size_t)n_data * 2u;
        const double *maskL = (job->slm_masks && mL_slm > 0) ? (job->slm_masks + (size_t)mL_slm * (size_t)n_data * 2u) : NULL;
        const double *maskR = (job->slm_masks && mR_slm > 0) ? (job->slm_masks + (size_t)mR_slm * (size_t)n_data * 2u) : NULL;

        const double d_ang = -scale_k * tau_ml;
        const double step_re = cos(d_ang), step_im = sin(d_ang);
        int32_t prev_b = -100;
        double cur_rr = 1.0, cur_ri = 0.0;

        for (int32_t di = 0; di < n_data; di++) {
            const int32_t lk = dat_loc[di];
            const int32_t b = bins[lk];
            const size_t i = (size_t)lk * 2u;
            const size_t oi = (size_t)di * 2u;

            if (b == prev_b + 1 && ((di & 63) != 0)) {
                double nr = cur_rr * step_re - cur_ri * step_im;
                double ni = cur_rr * step_im + cur_ri * step_re;
                cur_rr = nr; cur_ri = ni;
            } else {
                double ang = d_ang * (double)b;
                cur_rr = cos(ang); cur_ri = sin(ang);
            }
            prev_b = b;

            double ylr, yli, yrr, yri;
            fetch_vdsp_bin_scaled(cLre, cLim, half, b, &ylr, &yli);
            fetch_vdsp_bin_scaled(cRre, cRim, half, b, &yrr, &yri);

            double elr = (W00[i] * ylr - W00[i + 1u] * yli) + (W01[i] * yrr - W01[i + 1u] * yri);
            double eli = (W00[i] * yli + W00[i + 1u] * ylr) + (W01[i] * yri + W01[i + 1u] * yrr);
            double err = (W10[i] * ylr - W10[i + 1u] * yli) + (W11[i] * yrr - W11[i + 1u] * yri);
            double eri = (W10[i] * yli + W10[i + 1u] * ylr) + (W11[i] * yri + W11[i + 1u] * yrr);

            // Multiply by (rot / cL) and (rot / cR)
            double rLr = cur_rr * inv_cL_re - cur_ri * inv_cL_im;
            double rLi = cur_rr * inv_cL_im + cur_ri * inv_cL_re;
            double rRr = cur_rr * inv_cR_re - cur_ri * inv_cR_im;
            double rRi = cur_rr * inv_cR_im + cur_ri * inv_cR_re;

            double flr = elr * rLr - eli * rLi;
            double fli = elr * rLi + eli * rLr;
            double frr = err * rRr - eri * rRi;
            double fri = err * rRi + eri * rRr;

            // Un-SLM: multiply by conj(mask)
            if (maskL) {
                double mr = maskL[oi], mi = maskL[oi + 1u];
                double t_r = flr * mr + fli * mi;
                double t_i = fli * mr - flr * mi;
                flr = t_r; fli = t_i;
            }
            if (maskR) {
                double mr = maskR[oi], mi = maskR[oi + 1u];
                double t_r = frr * mr + fri * mi;
                double t_i = fri * mr - frr * mi;
                frr = t_r; fri = t_i;
            }

            outL[oi] = flr; outL[oi + 1u] = fli;
            outR[oi] = frr; outR[oi + 1u] = fri;
        }
    }
}

static void *tracked_eq_pthread_entry(void *arg) {
    TrackedEqJob *job = (TrackedEqJob *)arg;
    VdspScratch *sc = vdsp_alloc_scratch();
    if (sc) {
        tracked_eq_worker_run(job, sc);
        vdsp_destroy_scratch(sc);
    }
    return NULL;
}

int32_t vdsp_batch_rfft_mimo_eq_tracked_f64(
    const double  *rx_lr,
    int64_t        n_frames,
    const int64_t *sym_i0,
    const double  *pred_tau,
    int32_t        n_syms,
    int32_t        n_fft,
    const int32_t *bins,
    int32_t        n_bins,
    const int32_t *pilot_local,
    int32_t        n_pilots,
    const int32_t *data_local,
    int32_t        n_data,
    const double  *W00_c128,
    const double  *W01_c128,
    const double  *W10_c128,
    const double  *W11_c128,
    const double  *w_pL,
    const double  *w_pR,
    const double  *pL_ref,
    const double  *pR_ref,
    const double  *slm_W8,
    const double  *slm_masks,
    int32_t        aic_freeze,
    int32_t        n_threads,
    double        *eq_data_out,
    double        *pil_e2_L_out,
    double        *pil_e2_R_out,
    double        *evm_L_out,
    double        *evm_R_out,
    double        *tau_out,
    double        *cL_out,
    double        *cR_out,
    int32_t       *slm_L_out,
    int32_t       *slm_R_out
) {
    int log2n = vdsp_log2n_checked(n_fft);
    if (log2n < 0 || !rx_lr || !sym_i0 || !bins || !pilot_local || !data_local ||
        !W00_c128 || !W01_c128 || !W10_c128 || !W11_c128 || !w_pL || !w_pR ||
        !pL_ref || !pR_ref || !eq_data_out || !pil_e2_L_out || !pil_e2_R_out ||
        !evm_L_out || !evm_R_out || n_frames < (int64_t)n_fft || n_syms < 0 ||
        n_bins <= 0 || n_pilots <= 0 || n_pilots > 64 || n_data <= 0) {
        return -1;
    }
    if (n_syms == 0) return 0;
    if (!vdsp_ensure_init()) return -1;

    const int32_t half = n_fft >> 1;
    for (int32_t k = 0; k < n_bins; k++) {
        if (bins[k] < 0 || bins[k] > half) return -1;
    }
    for (int32_t p = 0; p < n_pilots; p++) {
        if (pilot_local[p] < 0 || pilot_local[p] >= n_bins) return -1;
    }
    for (int32_t d = 0; d < n_data; d++) {
        if (data_local[d] < 0 || data_local[d] >= n_bins) return -1;
    }
    for (int32_t ds = 0; ds < n_syms; ds++) {
        if (sym_i0[ds] < 0 || sym_i0[ds] + (int64_t)n_fft > n_frames) return -1;
    }

    TrackedEqJob job;
    job.rx_lr        = rx_lr;
    job.n_frames     = n_frames;
    job.sym_i0       = sym_i0;
    job.pred_tau     = pred_tau;
    job.n_syms       = n_syms;
    job.n_fft        = n_fft;
    job.log2n        = log2n;
    job.bins         = bins;
    job.n_bins       = n_bins;
    job.pilot_local  = pilot_local;
    job.n_pilots     = n_pilots;
    job.data_local   = data_local;
    job.n_data       = n_data;
    job.W00          = W00_c128;
    job.W01          = W01_c128;
    job.W10          = W10_c128;
    job.W11          = W11_c128;
    job.w_pL         = w_pL;
    job.w_pR         = w_pR;
    job.pL_ref       = pL_ref;
    job.pR_ref       = pR_ref;
    job.slm_W8       = slm_W8;
    job.slm_masks    = slm_masks;
    job.aic_freeze   = aic_freeze;
    job.eq_data_out  = eq_data_out;
    job.pil_e2_L_out = pil_e2_L_out;
    job.pil_e2_R_out = pil_e2_R_out;
    job.evm_L_out    = evm_L_out;
    job.evm_R_out    = evm_R_out;
    job.tau_out      = tau_out;
    job.cL_out       = cL_out;
    job.cR_out       = cR_out;
    job.slm_L_out    = slm_L_out;
    job.slm_R_out    = slm_R_out;
    atomic_init(&job.next_sym, 0);

    int32_t nt = resolve_n_threads(n_threads, n_syms);
    if (nt <= 1) {
        VdspScratch *sc = vdsp_get_tls_scratch();
        if (!sc) return -1;
        tracked_eq_worker_run(&job, sc);
        return 0;
    }

    pthread_t th[16];
    int32_t spawned = 0;
    for (int32_t t = 0; t < nt - 1; t++) {
        if (pthread_create(&th[t], NULL, tracked_eq_pthread_entry, &job) == 0) {
            spawned++;
        } else {
            break;
        }
    }
    VdspScratch *sc_main = vdsp_get_tls_scratch();
    if (!sc_main && spawned == 0) return -1;
    if (sc_main) {
        tracked_eq_worker_run(&job, sc_main);
    }
    for (int32_t t = 0; t < spawned; t++) {
        pthread_join(th[t], NULL);
    }
    return 0;
}

// Fast C99 gather from (n_syms * lanes, n_data) complex128 eq_grid + float64 nvar_grid
// into (n_cws_out, m_code) float32 y_cws & s2_cws for cw indices [cw_start .. cw_start + n_cws_out).
// Uses pre-flattened map: cw_row_idx[cw, j] -> flat index into eq_grid(double[n_rows*n_data*2]),
//                         cw_nv_idx[cw, j]  -> flat index into nvar_grid(double[n_rows*n_data]).
int32_t vdsp_gather_pas_cws_f32(
    const double  *eq_grid_c128,
    const double  *nvar_grid_f64,
    int64_t        eq_total_doubles,
    int64_t        nv_total_doubles,
    const int32_t *flat_eq_map,
    const int32_t *flat_nv_map,
    int32_t        cw_start,
    int32_t        n_cws_out,
    int32_t        m_code,
    double         nv_mult,
    float         *y_cws_out,
    float         *s2_cws_out
) {
    if (!eq_grid_c128 || !nvar_grid_f64 || !flat_eq_map || !flat_nv_map ||
        !y_cws_out || !s2_cws_out || cw_start < 0 || n_cws_out < 0 || m_code <= 0) {
        return -1;
    }
    const double s2 = 1.4142135623730950488016887242097;
    const size_t total = (size_t)n_cws_out * (size_t)m_code;
    const int32_t *em = flat_eq_map + (size_t)cw_start * (size_t)m_code;
    const int32_t *nm = flat_nv_map + (size_t)cw_start * (size_t)m_code;
    for (size_t i = 0u; i < total; i++) {
        int32_t ei = em[i];
        int32_t ni = nm[i];
        if (ei < 0 || (int64_t)ei >= eq_total_doubles || ni < 0 || (int64_t)ni >= nv_total_doubles) {
            return -1;
        }
        y_cws_out[i]  = (float)(eq_grid_c128[ei] * s2);
        s2_cws_out[i] = (float)(nvar_grid_f64[ni] * nv_mult);
    }
    return 0;
}

// =============================================================================
// 2d. Batched pthread vDSP_fft_zroptD Stereo Bin Extractor (No MIMO Matrix Needed)
//     Directly accelerates training, pb-probe, recollect, and batch RX in speedcast_modem.py!
// =============================================================================

typedef struct {
    const double  *rx_lr;
    int64_t        n_frames;
    const int64_t *sym_i0;
    int32_t        n_syms;
    int32_t        n_fft;
    int            log2n;
    const int32_t *bins;
    int32_t        n_bins;
    double        *yl_out;
    double        *yr_out;
    _Atomic int32_t next_sym;
} BatchBinsJob;

static void batch_bins_worker_run(BatchBinsJob *job, VdspScratch *sc) {
    const int32_t half = job->n_fft >> 1;
    const int32_t n_bins = job->n_bins;
    const int32_t *bins = job->bins;

    DSPDoubleSplitComplex AL = { sc->a_re,  sc->a_im  };
    DSPDoubleSplitComplex CL = { sc->c_re,  sc->c_im  };
    DSPDoubleSplitComplex AR = { sc->a2_re, sc->a2_im };
    DSPDoubleSplitComplex CR = { sc->c2_re, sc->c2_im };
    DSPDoubleSplitComplex B  = { sc->b_re,  sc->b_im  };

    for (;;) {
        int32_t ds = atomic_fetch_add_explicit(&job->next_sym, 1, memory_order_relaxed);
        if (ds >= job->n_syms) break;

        const double *sym_ptr = job->rx_lr + (size_t)job->sym_i0[ds] * 2u;
        deinterleave_stereo_to_vdsp_split(sym_ptr, half, sc->a_re, sc->a_im, sc->a2_re, sc->a2_im);

        if (job->yl_out) {
            vDSP_fft_zroptD(g_fft_setup, &AL, 1, &CL, 1, &B, (vDSP_Length)job->log2n, kFFTDirection_Forward);
            double *outL = job->yl_out + (size_t)ds * (size_t)n_bins * 2u;
            for (int32_t k = 0; k < n_bins; k++) {
                double re, im;
                fetch_vdsp_bin_scaled(sc->c_re, sc->c_im, half, bins[k], &re, &im);
                outL[(size_t)k * 2u]      = re;
                outL[(size_t)k * 2u + 1u] = im;
            }
        }
        if (job->yr_out) {
            vDSP_fft_zroptD(g_fft_setup, &AR, 1, &CR, 1, &B, (vDSP_Length)job->log2n, kFFTDirection_Forward);
            double *outR = job->yr_out + (size_t)ds * (size_t)n_bins * 2u;
            for (int32_t k = 0; k < n_bins; k++) {
                double re, im;
                fetch_vdsp_bin_scaled(sc->c2_re, sc->c2_im, half, bins[k], &re, &im);
                outR[(size_t)k * 2u]      = re;
                outR[(size_t)k * 2u + 1u] = im;
            }
        }
    }
}

static void *batch_bins_pthread_entry(void *arg) {
    BatchBinsJob *job = (BatchBinsJob *)arg;
    VdspScratch *sc = vdsp_alloc_scratch();
    if (sc) {
        batch_bins_worker_run(job, sc);
        vdsp_destroy_scratch(sc);
    }
    return NULL;
}

int32_t vdsp_batch_rfft_stereo_bins_f64(
    const double  *rx_lr,
    int64_t        n_frames,
    const int64_t *sym_i0,
    int32_t        n_syms,
    int32_t        n_fft,
    const int32_t *bins,
    int32_t        n_bins,
    int32_t        n_threads,
    double        *yl_c128_out,
    double        *yr_c128_out
) {
    int log2n = vdsp_log2n_checked(n_fft);
    if (log2n < 0 || !rx_lr || !sym_i0 || !bins || n_frames < (int64_t)n_fft || n_syms < 0 || n_bins <= 0) {
        return -1;
    }
    if (n_syms == 0 || (!yl_c128_out && !yr_c128_out)) return 0;
    if (!vdsp_ensure_init()) return -1;

    const int32_t half = n_fft >> 1;
    for (int32_t k = 0; k < n_bins; k++) {
        if (bins[k] < 0 || bins[k] > half) return -1;
    }
    for (int32_t ds = 0; ds < n_syms; ds++) {
        if (sym_i0[ds] < 0 || sym_i0[ds] + (int64_t)n_fft > n_frames) return -1;
    }

    BatchBinsJob job;
    job.rx_lr    = rx_lr;
    job.n_frames = n_frames;
    job.sym_i0   = sym_i0;
    job.n_syms   = n_syms;
    job.n_fft    = n_fft;
    job.log2n    = log2n;
    job.bins     = bins;
    job.n_bins   = n_bins;
    job.yl_out   = yl_c128_out;
    job.yr_out   = yr_c128_out;
    atomic_init(&job.next_sym, 0);

    int32_t nt = resolve_n_threads(n_threads, n_syms);
    if (nt <= 1) {
        VdspScratch *sc = vdsp_get_tls_scratch();
        if (!sc) return -1;
        batch_bins_worker_run(&job, sc);
        return 0;
    }

    pthread_t th[16];
    int32_t spawned = 0;
    for (int32_t t = 0; t < nt - 1; t++) {
        if (pthread_create(&th[t], NULL, batch_bins_pthread_entry, &job) == 0) {
            spawned++;
        } else {
            break;
        }
    }
    VdspScratch *sc_main = vdsp_get_tls_scratch();
    if (!sc_main && spawned == 0) return -1;
    if (sc_main) {
        batch_bins_worker_run(&job, sc_main);
    }
    for (int32_t t = 0; t < spawned; t++) {
        pthread_join(th[t], NULL);
    }
    return 0;
}

// =============================================================================
// 2e. Fused C99 Causal 1-Pole AC-Coupling IIR + Centered MMSE-TEQ FIR (NEON)
//     Exact parity (< 1e-14) with scipy.signal.lfilter([b0,b1],[1,a1]) +
//     np.convolve(x, w)[n_taps/2 : n_taps/2 + n_frames] on interleaved stereo FP64.
// =============================================================================

int32_t vdsp_apply_iir_teq_stereo_f64(
    const double *rx_lr,
    int64_t       n_frames,
    int32_t       use_iir,
    double        b0,
    double        b1,
    double        a1,
    const double *wL_fir,
    const double *wR_fir,
    int32_t       n_taps,
    double       *out_lr
) {
    if (!rx_lr || !out_lr || n_frames < 0 || n_taps < 0 || n_taps > 64) {
        return -1;
    }
    if (n_frames == 0) return 0;

    const int has_fir = ((wL_fir != NULL) || (wR_fir != NULL)) && (n_taps > 0);

    // Case 1: Neither IIR nor FIR -> fast copy
    if (!use_iir && !has_fir) {
        if (out_lr != rx_lr) {
            memcpy(out_lr, rx_lr, (size_t)n_frames * 2u * sizeof(double));
        }
        return 0;
    }

    // Case 2: IIR only -> single streaming pass (supports rx_lr == out_lr!)
    if (use_iir && !has_fir) {
        double xL_prev = 0.0, yL_prev = 0.0;
        double xR_prev = 0.0, yR_prev = 0.0;
        for (int64_t i = 0; i < n_frames; i++) {
            double xL = rx_lr[(size_t)i * 2u];
            double xR = rx_lr[(size_t)i * 2u + 1u];
            double yL = b0 * xL + b1 * xL_prev - a1 * yL_prev;
            double yR = b0 * xR + b1 * xR_prev - a1 * yR_prev;
            xL_prev = xL; yL_prev = yL;
            xR_prev = xR; yR_prev = yR;
            out_lr[(size_t)i * 2u]      = yL;
            out_lr[(size_t)i * 2u + 1u] = yR;
        }
        return 0;
    }

    // Case 3: FIR (with optional preceding IIR)
    const double *src_lr = rx_lr;
    double *tmp_heap = NULL;
    double tmp_stack[2048 * 2]; // 32 KB stack-safe for small streaming chunks
    if (use_iir || rx_lr == out_lr) {
        double *mid = tmp_stack;
        if (n_frames > 2048) {
            tmp_heap = (double *)malloc((size_t)n_frames * 2u * sizeof(double));
            if (!tmp_heap) return -1;
            mid = tmp_heap;
        }
        if (use_iir) {
            double xL_prev = 0.0, yL_prev = 0.0;
            double xR_prev = 0.0, yR_prev = 0.0;
            for (int64_t i = 0; i < n_frames; i++) {
                double xL = rx_lr[(size_t)i * 2u];
                double xR = rx_lr[(size_t)i * 2u + 1u];
                double yL = b0 * xL + b1 * xL_prev - a1 * yL_prev;
                double yR = b0 * xR + b1 * xR_prev - a1 * yR_prev;
                xL_prev = xL; yL_prev = yL;
                xR_prev = xR; yR_prev = yR;
                mid[(size_t)i * 2u]      = yL;
                mid[(size_t)i * 2u + 1u] = yR;
            }
        } else {
            memcpy(mid, rx_lr, (size_t)n_frames * 2u * sizeof(double));
        }
        src_lr = mid;
    }

    const int32_t c_mid = n_taps / 2;
    _Alignas(16) double w_pair[64][2];
    for (int32_t j = 0; j < n_taps; j++) {
        w_pair[j][0] = wL_fir ? wL_fir[j] : ((j == c_mid) ? 1.0 : 0.0);
        w_pair[j][1] = wR_fir ? wR_fir[j] : ((j == c_mid) ? 1.0 : 0.0);
    }

    int64_t i_lo = (int64_t)(n_taps - 1 - c_mid);
    int64_t i_hi = n_frames - (int64_t)c_mid;
    if (i_lo < 0) i_lo = 0;
    if (i_lo > n_frames) i_lo = n_frames;
    if (i_hi < i_lo) i_hi = i_lo;

    // Left boundary (clamped zero-padded convolution)
    for (int64_t i = 0; i < i_lo; i++) {
        double aL = 0.0, aR = 0.0;
        for (int32_t j = 0; j < n_taps; j++) {
            int64_t k = i + (int64_t)c_mid - (int64_t)j;
            if (k >= 0 && k < n_frames) {
                aL += src_lr[(size_t)k * 2u]      * w_pair[j][0];
                aR += src_lr[(size_t)k * 2u + 1u] * w_pair[j][1];
            }
        }
        out_lr[(size_t)i * 2u]      = aL;
        out_lr[(size_t)i * 2u + 1u] = aR;
    }

    // Interior fast path (zero bounds checks; fused L+R NEON FMA!)
    for (int64_t i = i_lo; i < i_hi; i++) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        float64x2_t acc = vdupq_n_f64(0.0);
        const double *base = src_lr + (size_t)(i + (int64_t)c_mid) * 2u;
        for (int32_t j = 0; j < n_taps; j++) {
            float64x2_t xv = vld1q_f64(base - (size_t)j * 2u);
            float64x2_t wv = vld1q_f64(w_pair[j]);
            acc = vfmaq_f64(acc, xv, wv);
        }
        vst1q_f64(out_lr + (size_t)i * 2u, acc);
#else
        double aL = 0.0, aR = 0.0;
        const double *base = src_lr + (size_t)(i + (int64_t)c_mid) * 2u;
        for (int32_t j = 0; j < n_taps; j++) {
            const double *xp = base - (size_t)j * 2u;
            aL += xp[0] * w_pair[j][0];
            aR += xp[1] * w_pair[j][1];
        }
        out_lr[(size_t)i * 2u]      = aL;
        out_lr[(size_t)i * 2u + 1u] = aR;
#endif
    }

    // Right boundary
    for (int64_t i = i_hi; i < n_frames; i++) {
        double aL = 0.0, aR = 0.0;
        for (int32_t j = 0; j < n_taps; j++) {
            int64_t k = i + (int64_t)c_mid - (int64_t)j;
            if (k >= 0 && k < n_frames) {
                aL += src_lr[(size_t)k * 2u]      * w_pair[j][0];
                aR += src_lr[(size_t)k * 2u + 1u] * w_pair[j][1];
            }
        }
        out_lr[(size_t)i * 2u]      = aL;
        out_lr[(size_t)i * 2u + 1u] = aR;
    }

    free(tmp_heap);
    return 0;
}

// =============================================================================
// 3. Causal 2-Stage Polyphase (8x -> 8x = 64x) + 65-Tap Brickwall Pilot Tracker
// =============================================================================

#define PT_D1        8
#define PT_D2        8
#define PT_DEC_TOT   (PT_D1 * PT_D2)    // 64
#define PT_L1        65                 // Stage 1 symmetric FIR @ fs     (gd1 = 32)
#define PT_L2        81                 // Stage 2 symmetric FIR @ fs/8   (gd2 = 40 * 8 = 320)
#define PT_L3        65                 // Stage 3 symmetric FIR @ fs/64  (gd3 = 32 * 64 = 2048)
#define PT_M1        ((PT_L1 - 1) / 2)  // 32
#define PT_M2        ((PT_L2 - 1) / 2)  // 40
#define PT_M3        ((PT_L3 - 1) / 2)  // 32
#define PT_GD_TOTAL  (PT_M1 + PT_D1 * PT_M2 + PT_DEC_TOT * PT_M3) // 2400 samples (50.00 ms @ 48k)
#define PT_HIST_CAP  128u               // Power-of-two >= max(L1, L2, L3)
#define PT_HIST_MASK (PT_HIST_CAP - 1u)
#define PT_Q_BUF0    36                 // t_q = 64*36 - 2400 = -96 (starts 1.5 grid steps before n=0)
#define PT_Q_LOCK_LO 40                 // Causal L/R phase lock window [40..47] (8 samples = 10.7 ms)
#define PT_Q_LOCK_HI 47
#define PT_INIT_CAP  16                 // Holds q = 36..47 (12 samples) before permanent rot_r lock
#define PT_Q_TELEM   79                 // Settled interior telemetry start (t_q >= 2656 = 55.3 ms)

typedef struct {
    // Configuration
    double  fs;
    double  f_pil;
    double  f_pass;
    double  f_stop;
    double  omega_nco;     // 2*pi*f_pil/fs
    double  inv_rad_per_s; // 1.0 / (2*pi*f_pil/fs)  (rad -> samples)
    double  inv_rad_per_ns;// 1e9 / (2*pi*f_pil)     (rad -> ns)
    int     use_lut32;
    double  lut32_re[32];
    double  lut32_im[32];

    // Symmetric linear-phase FIR taps
    double  h1[PT_L1];
    double  h2[PT_L2];
    double  h3[PT_L3];

    // Circular delay lines: each entry is [L_re, L_im, R_re, R_im]
    _Alignas(64) double s1_hist[PT_HIST_CAP][4];
    _Alignas(64) double s2_hist[PT_HIST_CAP][4];
    _Alignas(64) double s3_hist[PT_HIST_CAP][4];
    uint64_t n_in;    // total input stereo frames pushed
    uint64_t m_s1;    // total stage-1 decimated outputs pushed to stage-2
    uint64_t q_s2;    // total stage-2/3 outputs produced

    // Causal L/R combining lock
    int      lr_locked;
    double   lr_acc_re;
    double   lr_acc_im;
    double   rot_r_re;
    double   rot_r_im;
    double   init_y3[PT_INIT_CAP][4];
    int      init_count;

    // Causal phase unwrapping & 4-point Catmull-Rom history
    int      has_ph_prev;
    double   prev_ph_raw;
    double   ph_unwrap;
    double   ph_ring[4]; // sliding 4-point window [p0, p1, p2, p3]
    int      ph_ring_cnt;
    int64_t  q_last_ph;  // q index corresponding to newest sample in ph_ring

    // Continuous sample output state
    int      has_ph_ref;
    double   ph_ref;
    int64_t  n_emitted;  // next output sample index n to emit

    // Online causal telemetry (settled q >= PT_Q_TELEM): Welford + OLS
    int      has_diff_prev;
    double   prev_diff_raw;
    double   diff_unwrap;
    uint64_t telem_cnt;
    double   diff_mean;
    double   diff_m2;
    double   pow_sum;
    // Shifted online OLS on (q - q0) vs d_pil_q
    uint64_t ols_n;
    double   ols_x_mean;
    double   ols_y_mean;
    double   ols_sxx;
    double   ols_sxy;
    double   last_slope_samp_per_samp;
    int      flushed;
} CausalPilotTracker;

static double bessel_i0_f64(double x) {
    double ax = fabs(x);
    double sum = 1.0;
    double term = 1.0;
    double half_x = 0.5 * ax;
    double y = half_x * half_x;
    for (int k = 1; k <= 80; k++) {
        term *= y / ((double)k * (double)k);
        sum += term;
        if (term <= sum * 1e-16) break;
    }
    return sum;
}

static void design_kaiser_lpf(double *h, int L, double fc_norm, double beta) {
    // fc_norm = f_cutoff / fs (in (0, 0.5))
    const int M = (L - 1) / 2;
    const double inv_i0 = 1.0 / bessel_i0_f64(beta);
    double sum = 0.0;
    for (int i = 0; i < L; i++) {
        double k = (double)(i - M);
        double sinc_v;
        if (i == M) {
            sinc_v = 2.0 * fc_norm;
        } else {
            double arg = 2.0 * M_PI * fc_norm * k;
            sinc_v = sin(arg) / (M_PI * k);
        }
        double r = (M > 0) ? (k / (double)M) : 0.0;
        double inside = 1.0 - r * r;
        if (inside < 0.0) inside = 0.0;
        double win = bessel_i0_f64(beta * sqrt(inside)) * inv_i0;
        h[i] = sinc_v * win;
        sum += h[i];
    }
    double inv_sum = 1.0 / sum;
    for (int i = 0; i < L; i++) h[i] *= inv_sum;
}

static void design_rc_kaiser_lpf(double *h, int L, double fs_stage, double f_pass, double f_stop, double beta) {
    // Exact inverse Fourier transform of cosine-taper brickwall [f_pass, f_stop] windowed by Kaiser(beta)
    const int M = (L - 1) / 2;
    const double fc = 0.5 * (f_pass + f_stop) / fs_stage;
    const double df = 0.5 * (f_stop - f_pass) / fs_stage;
    const double inv_i0 = 1.0 / bessel_i0_f64(beta);
    double sum = 0.0;
    for (int i = 0; i < L; i++) {
        double k = (double)(i - M);
        double sinc_v = (i == M) ? (2.0 * fc) : (sin(2.0 * M_PI * fc * k) / (M_PI * k));
        double u = 4.0 * df * k;
        double rc_v;
        if (fabs(fabs(u) - 1.0) < 1e-12) {
            rc_v = M_PI * 0.25;
        } else {
            rc_v = cos(0.5 * M_PI * u) / (1.0 - u * u);
        }
        double r = (M > 0) ? (k / (double)M) : 0.0;
        double inside = 1.0 - r * r;
        if (inside < 0.0) inside = 0.0;
        double win = bessel_i0_f64(beta * sqrt(inside)) * inv_i0;
        h[i] = sinc_v * rc_v * win;
        sum += h[i];
    }
    double inv_sum = 1.0 / sum;
    for (int i = 0; i < L; i++) h[i] *= inv_sum;
}

static inline void sym_fir_eval_quad(
    const double hist[PT_HIST_CAP][4],
    uint64_t pos,
    const double *h,
    int L,
    double out[4]
) {
    const int M = (L - 1) / 2;
    const size_t ic = (size_t)((pos - (uint64_t)M) & PT_HIST_MASK);
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t accL = vmulq_n_f64(vld1q_f64(hist[ic]),     h[M]);
    float64x2_t accR = vmulq_n_f64(vld1q_f64(hist[ic] + 2), h[M]);
    for (int k = 0; k < M; k++) {
        size_t i0 = (size_t)((pos - (uint64_t)k) & PT_HIST_MASK);
        size_t i1 = (size_t)((pos - (uint64_t)(L - 1 - k)) & PT_HIST_MASK);
        float64x2_t sL = vaddq_f64(vld1q_f64(hist[i0]),     vld1q_f64(hist[i1]));
        float64x2_t sR = vaddq_f64(vld1q_f64(hist[i0] + 2), vld1q_f64(hist[i1] + 2));
        accL = vfmaq_n_f64(accL, sL, h[k]);
        accR = vfmaq_n_f64(accR, sR, h[k]);
    }
    vst1q_f64(out,     accL);
    vst1q_f64(out + 2, accR);
#else
    double a0 = hist[ic][0] * h[M];
    double a1 = hist[ic][1] * h[M];
    double a2 = hist[ic][2] * h[M];
    double a3 = hist[ic][3] * h[M];
    for (int k = 0; k < M; k++) {
        size_t i0 = (size_t)((pos - (uint64_t)k) & PT_HIST_MASK);
        size_t i1 = (size_t)((pos - (uint64_t)(L - 1 - k)) & PT_HIST_MASK);
        double hk = h[k];
        a0 += (hist[i0][0] + hist[i1][0]) * hk;
        a1 += (hist[i0][1] + hist[i1][1]) * hk;
        a2 += (hist[i0][2] + hist[i1][2]) * hk;
        a3 += (hist[i0][3] + hist[i1][3]) * hk;
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
#endif
}

static inline double catmull_rom_4(double p0, double p1, double p2, double p3, double u) {
    double u2 = u * u;
    double u3 = u2 * u;
    return 0.5 * (
        (2.0 * p1) +
        (-p0 + p2) * u +
        (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 +
        (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    );
}

size_t pilot_tracker_struct_size(void) {
    return sizeof(CausalPilotTracker);
}

int32_t pilot_tracker_init(
    CausalPilotTracker *pt,
    double fs,
    double f_pil,
    double f_pass,
    double f_stop
) {
    if (!pt || !(fs > 0.0) || !(f_pil > 0.0) || !(f_pil < 0.5 * fs)) {
        return -1;
    }
    double fs3 = fs / (double)PT_DEC_TOT;
    if (f_pass <= 0.0) f_pass = 90.0 * (fs / 48000.0);
    if (f_stop <= 0.0) f_stop = 118.0 * (fs / 48000.0);
    if (!(f_pass > 0.0) || !(f_stop > f_pass) || !(f_stop < 0.48 * fs3)) {
        return -1;
    }

    memset(pt, 0, sizeof(*pt));
    pt->fs = fs;
    pt->f_pil = f_pil;
    pt->f_pass = f_pass;
    pt->f_stop = f_stop;
    pt->omega_nco = 2.0 * M_PI * f_pil / fs;
    pt->inv_rad_per_s = 1.0 / pt->omega_nco;
    pt->inv_rad_per_ns = 1e9 / (2.0 * M_PI * f_pil);
    pt->rot_r_re = 1.0;
    pt->rot_r_im = 0.0;

    // Exact 32-sample periodic NCO LUT when f_pil*32/fs is an integer (22.5k@48k, 45k@96k, 90k@192k, 180k@384k)
    double p_rat = f_pil * 32.0 / fs;
    if (fabs(p_rat - round(p_rat)) < 1e-12) {
        pt->use_lut32 = 1;
        for (int i = 0; i < 32; i++) {
            double ang = -pt->omega_nco * (double)i;
            pt->lut32_re[i] = cos(ang);
            pt->lut32_im[i] = sin(ang);
        }
    } else {
        pt->use_lut32 = 0;
    }

    // Stage 1 (8x decimate): passband [0, f_stop], stopband [fs/8 - f_stop .. fs/2]
    design_kaiser_lpf(pt->h1, PT_L1, 2900.0 / 48000.0, 12.0);
    // Stage 2 (8x decimate): passband [0, f_stop], stopband [fs/64 - f_stop .. fs/16]
    design_kaiser_lpf(pt->h2, PT_L2, 340.0 / 6000.0, 11.5);
    // Stage 3 (65-tap symmetric linear-phase brickwall @ fs/64): exact 32 / (fs/64) group delay
    design_rc_kaiser_lpf(pt->h3, PT_L3, fs3, f_pass, f_stop, 4.5);
    return 0;
}

CausalPilotTracker *pilot_tracker_create(double fs, double f_pil, double f_pass, double f_stop) {
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, sizeof(CausalPilotTracker)) != 0 || !mem) {
        return NULL;
    }
    CausalPilotTracker *pt = (CausalPilotTracker *)mem;
    if (pilot_tracker_init(pt, fs, f_pil, f_pass, f_stop) != 0) {
        free(pt);
        return NULL;
    }
    return pt;
}

void pilot_tracker_destroy(CausalPilotTracker *pt) {
    free(pt);
}

int32_t pilot_tracker_group_delay_samples(void) {
    return PT_GD_TOTAL;
}

static size_t pt_emit_interval_catmull(
    CausalPilotTracker *pt,
    int64_t q1,
    double p0, double p1, double p2, double p3,
    double *tau_out,
    double *tau_detrend_out,
    size_t max_out,
    size_t emitted_now
) {
    // Emit all sample-accurate integer indices n in [t(q1), t(q1+1)) with n >= pt->n_emitted
    // where t(q) = 64*q - PT_GD_TOTAL.
    const int64_t t1 = q1 * (int64_t)PT_DEC_TOT - (int64_t)PT_GD_TOTAL;
    const int64_t t2 = t1 + (int64_t)PT_DEC_TOT;
    int64_t n_lo = pt->n_emitted;
    if (n_lo < t1) n_lo = t1;
    if (n_lo < 0)  n_lo = 0;
    const double inv_dec = 1.0 / (double)PT_DEC_TOT;

    for (int64_t n = n_lo; n < t2; n++) {
        if ((tau_out || tau_detrend_out) && emitted_now >= max_out) break;
        double u = (double)(n - t1) * inv_dec;
        double ph_n = catmull_rom_4(p0, p1, p2, p3, u);
        if (!pt->has_ph_ref) {
            pt->ph_ref = ph_n;
            pt->has_ph_ref = 1;
        }
        double d_samp = -(ph_n - pt->ph_ref) * pt->inv_rad_per_s;
        if (tau_out) {
            tau_out[emitted_now] = d_samp;
        }
        if (tau_detrend_out) {
            tau_detrend_out[emitted_now] = d_samp - pt->last_slope_samp_per_samp * (double)n;
        }
        emitted_now++;
        pt->n_emitted = n + 1;
    }
    return emitted_now;
}

static size_t pt_consume_locked_y3(
    CausalPilotTracker *pt,
    int64_t q,
    const double y3[4],
    double *tau_out,
    double *tau_detrend_out,
    size_t max_out,
    size_t emitted_now,
    int is_flush_ext
) {
    // Rotate R by frozen rot_r and combine common-mode
    const double yLr = y3[0], yLi = y3[1];
    const double yRr = y3[2] * pt->rot_r_re - y3[3] * pt->rot_r_im;
    const double yRi = y3[2] * pt->rot_r_im + y3[3] * pt->rot_r_re;
    const double bb_re = yLr + yRr;
    const double bb_im = yLi + yRi;

    double ph_raw = atan2(bb_im, bb_re);
    if (!pt->has_ph_prev) {
        pt->ph_unwrap = ph_raw;
        pt->prev_ph_raw = ph_raw;
        pt->has_ph_prev = 1;
    } else {
        double dph = ph_raw - pt->prev_ph_raw;
        if (dph > M_PI)       dph -= 2.0 * M_PI;
        else if (dph < -M_PI) dph += 2.0 * M_PI;
        pt->ph_unwrap += dph;
        pt->prev_ph_raw = ph_raw;
    }

    // Online causal settled telemetry (strictly real observed samples q >= PT_Q_TELEM, never flush mirror!)
    if (!is_flush_ext && q >= PT_Q_TELEM) {
        // diff_lr = angle(y3L * conj(y3R * rot_r))
        double d_re = yLr * yRr + yLi * yRi;
        double d_im = yLi * yRr - yLr * yRi;
        double diff_raw = atan2(d_im, d_re);
        if (!pt->has_diff_prev) {
            pt->diff_unwrap = diff_raw;
            pt->prev_diff_raw = diff_raw;
            pt->has_diff_prev = 1;
        } else {
            double dd = diff_raw - pt->prev_diff_raw;
            if (dd > M_PI)       dd -= 2.0 * M_PI;
            else if (dd < -M_PI) dd += 2.0 * M_PI;
            pt->diff_unwrap += dd;
            pt->prev_diff_raw = diff_raw;
        }
        pt->telem_cnt++;
        double delta = pt->diff_unwrap - pt->diff_mean;
        pt->diff_mean += delta / (double)pt->telem_cnt;
        double delta2 = pt->diff_unwrap - pt->diff_mean;
        pt->diff_m2 += delta * delta2;
        pt->pow_sum += 0.5 * ((yLr * yLr + yLi * yLi) + (yRr * yRr + yRi * yRi));

        // Online OLS slope of d_pil (in samples) vs sample timestamp t_q
        double x_t = (double)(q * (int64_t)PT_DEC_TOT - (int64_t)PT_GD_TOTAL);
        double y_d = -(pt->ph_unwrap - (pt->has_ph_ref ? pt->ph_ref : pt->ph_unwrap)) * pt->inv_rad_per_s;
        pt->ols_n++;
        double inv_n = 1.0 / (double)pt->ols_n;
        double dx = x_t - pt->ols_x_mean;
        double dy = y_d - pt->ols_y_mean;
        pt->ols_x_mean += dx * inv_n;
        pt->ols_y_mean += dy * inv_n;
        double dx2 = x_t - pt->ols_x_mean;
        pt->ols_sxx += dx * dx2;
        pt->ols_sxy += dx2 * dy;
        if (pt->ols_n >= 16u && pt->ols_sxx > 0.0) {
            pt->last_slope_samp_per_samp = pt->ols_sxy / pt->ols_sxx;
        }
    }

    // Shift 4-point Catmull-Rom phase window
    if (pt->ph_ring_cnt < 4) {
        pt->ph_ring[pt->ph_ring_cnt++] = pt->ph_unwrap;
    } else {
        pt->ph_ring[0] = pt->ph_ring[1];
        pt->ph_ring[1] = pt->ph_ring[2];
        pt->ph_ring[2] = pt->ph_ring[3];
        pt->ph_ring[3] = pt->ph_unwrap;
    }
    pt->q_last_ph = q;

    if (pt->ph_ring_cnt == 4) {
        // Emit interval [t(q-2), t(q-1)) using [p0, p1, p2, p3] = [ph(q-3), ph(q-2), ph(q-1), ph(q)]
        emitted_now = pt_emit_interval_catmull(
            pt, q - 2,
            pt->ph_ring[0], pt->ph_ring[1], pt->ph_ring[2], pt->ph_ring[3],
            tau_out, tau_detrend_out, max_out, emitted_now
        );
    }
    return emitted_now;
}

static size_t pt_step_stage3(
    CausalPilotTracker *pt,
    const double y3[4],
    double *tau_out,
    double *tau_detrend_out,
    size_t max_out,
    size_t emitted_now
) {
    const int64_t q = (int64_t)pt->q_s2;
    pt->q_s2++;

    if (!pt->lr_locked) {
        if (q >= PT_Q_BUF0 && pt->init_count < PT_INIT_CAP) {
            pt->init_y3[pt->init_count][0] = y3[0];
            pt->init_y3[pt->init_count][1] = y3[1];
            pt->init_y3[pt->init_count][2] = y3[2];
            pt->init_y3[pt->init_count][3] = y3[3];
            pt->init_count++;
        }
        if (q >= PT_Q_LOCK_LO && q <= PT_Q_LOCK_HI) {
            // Accumulate y3L * conj(y3R)
            pt->lr_acc_re += y3[0] * y3[2] + y3[1] * y3[3];
            pt->lr_acc_im += y3[1] * y3[2] - y3[0] * y3[3];
        }
        if (q == PT_Q_LOCK_HI) {
            double mag = hypot(pt->lr_acc_re, pt->lr_acc_im);
            if (mag > 1e-18) {
                pt->rot_r_re = pt->lr_acc_re / mag;
                pt->rot_r_im = pt->lr_acc_im / mag;
            } else {
                pt->rot_r_re = 1.0;
                pt->rot_r_im = 0.0;
            }
            pt->lr_locked = 1;

            // Phase-continuous symmetric left-edge mirror-startup at q_anchor_L = 6 (t_y2 = +32 samp):
            // Eliminates Stage-3's 0..50 ms causal zero-pad transient (< 1 ns vs 250 ns!), essential
            // for N=2048/CP=64 short-reuse bursts whose 4x N=1024 training sits in [0..90 ms]!
            // Strictly zero extra latency (runs once at q==47 before emitting init_y3; untouched for q>=70).
            const uint64_t q_anc = 6u;
            double ac_re = 0.0, ac_im = 0.0;
            double prev_br = 0.0, prev_bi = 0.0;
            for (int i = 4; i < pt->init_count; i++) {
                double yLr = pt->init_y3[i][0], yLi = pt->init_y3[i][1];
                double yRr = pt->init_y3[i][2] * pt->rot_r_re - pt->init_y3[i][3] * pt->rot_r_im;
                double yRi = pt->init_y3[i][2] * pt->rot_r_im + pt->init_y3[i][3] * pt->rot_r_re;
                double br = yLr + yRr, bi = yLi + yRi;
                if (i > 4) {
                    ac_re += br * prev_br + bi * prev_bi;
                    ac_im += bi * prev_br - br * prev_bi;
                }
                prev_br = br; prev_bi = bi;
            }
            const double w_step = (hypot(ac_re, ac_im) > 1e-18) ? atan2(ac_im, ac_re) : 0.0;
            for (int k = 1; k <= 38; k++) {
                const size_t i_src = (size_t)((q_anc + (uint64_t)k) & PT_HIST_MASK);
                const size_t i_dst = (size_t)((q_anc - (uint64_t)k) & PT_HIST_MASK);
                const double ang = -2.0 * w_step * (double)k;
                const double ca = cos(ang), sa = sin(ang);
                const double lre = pt->s3_hist[i_src][0], lim = pt->s3_hist[i_src][1];
                const double rre = pt->s3_hist[i_src][2], rim = pt->s3_hist[i_src][3];
                pt->s3_hist[i_dst][0] = lre * ca - lim * sa;
                pt->s3_hist[i_dst][1] = lre * sa + lim * ca;
                pt->s3_hist[i_dst][2] = rre * ca - rim * sa;
                pt->s3_hist[i_dst][3] = rre * sa + rim * ca;
            }
            for (int i = 0; i < pt->init_count; i++) {
                uint64_t qi = (uint64_t)(PT_Q_BUF0 + i);
                double y3_clean[4];
                sym_fir_eval_quad(pt->s3_hist, qi, pt->h3, PT_L3, y3_clean);
                emitted_now = pt_consume_locked_y3(
                    pt, (int64_t)qi, y3_clean,
                    tau_out, tau_detrend_out, max_out, emitted_now, 0
                );
            }
        }
        return emitted_now;
    }

    return pt_consume_locked_y3(pt, q, y3, tau_out, tau_detrend_out, max_out, emitted_now, 0);
}

static size_t pt_push_one_sample(
    CausalPilotTracker *pt,
    double xl,
    double xr,
    double *tau_out,
    double *tau_detrend_out,
    size_t max_out,
    size_t emitted_now
) {
    const uint64_t n = pt->n_in;
    double mr, mi;
    if (pt->use_lut32) {
        size_t li = (size_t)(n & 31u);
        mr = pt->lut32_re[li];
        mi = pt->lut32_im[li];
    } else {
        double cyc = fmod((double)n * pt->f_pil, pt->fs) / pt->fs;
        double ang = -2.0 * M_PI * cyc;
        mr = cos(ang);
        mi = sin(ang);
    }

    const size_t s1_idx = (size_t)(n & PT_HIST_MASK);
    pt->s1_hist[s1_idx][0] = xl * mr;
    pt->s1_hist[s1_idx][1] = xl * mi;
    pt->s1_hist[s1_idx][2] = xr * mr;
    pt->s1_hist[s1_idx][3] = xr * mi;
    pt->n_in = n + 1u;

    // Stage 1: decimate by 8 (emit at n = 0, 8, 16, ...)
    if ((n & 7u) == 0u) {
        double y1[4];
        sym_fir_eval_quad(pt->s1_hist, n, pt->h1, PT_L1, y1);
        const uint64_t m = pt->m_s1;
        const size_t s2_idx = (size_t)(m & PT_HIST_MASK);
        pt->s2_hist[s2_idx][0] = y1[0];
        pt->s2_hist[s2_idx][1] = y1[1];
        pt->s2_hist[s2_idx][2] = y1[2];
        pt->s2_hist[s2_idx][3] = y1[3];
        pt->m_s1 = m + 1u;

        // Stage 2: decimate by 8 (emit at m = 0, 8, 16, ... => n = 0, 64, 128, ...)
        if ((m & 7u) == 0u) {
            double y2[4];
            sym_fir_eval_quad(pt->s2_hist, m, pt->h2, PT_L2, y2);
            const uint64_t q = pt->q_s2;
            const size_t s3_idx = (size_t)(q & PT_HIST_MASK);
            pt->s3_hist[s3_idx][0] = y2[0];
            pt->s3_hist[s3_idx][1] = y2[1];
            pt->s3_hist[s3_idx][2] = y2[2];
            pt->s3_hist[s3_idx][3] = y2[3];

            // Stage 3: 65-tap symmetric brickwall @ fs/64
            double y3[4];
            sym_fir_eval_quad(pt->s3_hist, q, pt->h3, PT_L3, y3);
            emitted_now = pt_step_stage3(pt, y3, tau_out, tau_detrend_out, max_out, emitted_now);
        }
    }
    return emitted_now;
}

int64_t pilot_tracker_push_block_ex(
    CausalPilotTracker *pt,
    const double *rx_lr,
    size_t n_frames,
    double *tau_out,
    double *tau_detrend_out,
    size_t max_tau_out
) {
    if (!pt || (!rx_lr && n_frames > 0u)) return -1;
    if (n_frames == 0u) return 0;

    size_t emitted = 0u;

    // Fast path for exact 32-sample periodic LUT and aligned 8-sample inner chunks!
    size_t idx = 0u;
    if (pt->use_lut32) {
        // Align n_in % 8 == 1 (so next 7 samples don't trigger Stage 1, 8th triggers Stage 1)
        while (idx < n_frames && ((pt->n_in & 7u) != 0u)) {
            emitted = pt_push_one_sample(
                pt, rx_lr[2u * idx], rx_lr[2u * idx + 1u],
                tau_out, tau_detrend_out, max_tau_out, emitted
            );
            idx++;
        }
        // Main fast loop: process 8 frames at a time when possible
        while (idx + 8u <= n_frames) {
            uint64_t n0 = pt->n_in;
            // Sample 0 triggers Stage 1 (since n0 % 8 == 0)
            {
                size_t li = (size_t)(n0 & 31u);
                size_t s1i = (size_t)(n0 & PT_HIST_MASK);
                double mr = pt->lut32_re[li], mi = pt->lut32_im[li];
                double xl = rx_lr[2u * idx], xr = rx_lr[2u * idx + 1u];
                pt->s1_hist[s1i][0] = xl * mr; pt->s1_hist[s1i][1] = xl * mi;
                pt->s1_hist[s1i][2] = xr * mr; pt->s1_hist[s1i][3] = xr * mi;

                double y1[4];
                sym_fir_eval_quad(pt->s1_hist, n0, pt->h1, PT_L1, y1);
                uint64_t m = pt->m_s1;
                size_t s2i = (size_t)(m & PT_HIST_MASK);
                pt->s2_hist[s2i][0] = y1[0]; pt->s2_hist[s2i][1] = y1[1];
                pt->s2_hist[s2i][2] = y1[2]; pt->s2_hist[s2i][3] = y1[3];
                pt->m_s1 = m + 1u;

                if ((m & 7u) == 0u) {
                    double y2[4];
                    sym_fir_eval_quad(pt->s2_hist, m, pt->h2, PT_L2, y2);
                    uint64_t q = pt->q_s2;
                    size_t s3i = (size_t)(q & PT_HIST_MASK);
                    pt->s3_hist[s3i][0] = y2[0]; pt->s3_hist[s3i][1] = y2[1];
                    pt->s3_hist[s3i][2] = y2[2]; pt->s3_hist[s3i][3] = y2[3];
                    double y3[4];
                    sym_fir_eval_quad(pt->s3_hist, q, pt->h3, PT_L3, y3);
                    emitted = pt_step_stage3(pt, y3, tau_out, tau_detrend_out, max_tau_out, emitted);
                }
            }
            // Samples 1..7 only mix into Stage 1 circular buffer (no FIR eval!)
            for (size_t k = 1u; k < 8u; k++) {
                uint64_t nk = n0 + (uint64_t)k;
                size_t li = (size_t)(nk & 31u);
                size_t s1i = (size_t)(nk & PT_HIST_MASK);
                double mr = pt->lut32_re[li], mi = pt->lut32_im[li];
                double xl = rx_lr[2u * (idx + k)], xr = rx_lr[2u * (idx + k) + 1u];
                pt->s1_hist[s1i][0] = xl * mr; pt->s1_hist[s1i][1] = xl * mi;
                pt->s1_hist[s1i][2] = xr * mr; pt->s1_hist[s1i][3] = xr * mi;
            }
            pt->n_in = n0 + 8u;
            idx += 8u;
        }
    }

    for (; idx < n_frames; idx++) {
        emitted = pt_push_one_sample(
            pt, rx_lr[2u * idx], rx_lr[2u * idx + 1u],
            tau_out, tau_detrend_out, max_tau_out, emitted
        );
    }
    return (int64_t)emitted;
}

int64_t pilot_tracker_push_block(
    CausalPilotTracker *pt,
    const double *rx_lr,
    size_t n_frames,
    double *tau_out,
    size_t max_tau_out
) {
    return pilot_tracker_push_block_ex(pt, rx_lr, n_frames, tau_out, NULL, max_tau_out);
}

int64_t pilot_tracker_push_block_f32(
    CausalPilotTracker *pt,
    const float *rx_lr,
    size_t n_frames,
    double *tau_out,
    size_t max_tau_out
) {
    if (!pt || (!rx_lr && n_frames > 0u)) return -1;
    if (n_frames == 0u) return 0;

    // Process in L1-friendly 512-frame FP64 chunks so zero heap allocs & fast path reused
    double tmp[1024];
    int64_t total_emitted = 0;
    size_t pos = 0u;
    while (pos < n_frames) {
        size_t blk = n_frames - pos;
        if (blk > 512u) blk = 512u;
        for (size_t i = 0u; i < blk * 2u; i++) {
            tmp[i] = (double)rx_lr[2u * pos + i];
        }
        size_t rem_out = (tau_out && (size_t)total_emitted < max_tau_out) ? (max_tau_out - (size_t)total_emitted) : 0u;
        int64_t em = pilot_tracker_push_block_ex(
            pt, tmp, blk,
            tau_out ? (tau_out + total_emitted) : NULL,
            NULL,
            rem_out
        );
        if (em < 0) return -1;
        total_emitted += em;
        pos += blk;
    }
    return total_emitted;
}

// End-of-stream drain: emits the final buffered Catmull-Rom intervals [t(q-1)..t(q)]
// and smoothly continues any remaining tail samples up to pt->n_in via causal slope.
int64_t pilot_tracker_flush(
    CausalPilotTracker *pt,
    double *tau_out,
    size_t max_tau_out
) {
    if (!pt) return -1;
    if (pt->flushed) return 0;
    pt->flushed = 1;

    size_t emitted = 0u;

    // If burst was ultra-short and never reached PT_Q_LOCK_HI, lock now from available samples
    if (!pt->lr_locked && pt->init_count > 0) {
        double mag = hypot(pt->lr_acc_re, pt->lr_acc_im);
        if (mag > 1e-18) {
            pt->rot_r_re = pt->lr_acc_re / mag;
            pt->rot_r_im = pt->lr_acc_im / mag;
        } else {
            pt->rot_r_re = 1.0;
            pt->rot_r_im = 0.0;
        }
        pt->lr_locked = 1;
        for (int i = 0; i < pt->init_count; i++) {
            emitted = pt_consume_locked_y3(
                pt, (int64_t)(PT_Q_BUF0 + i), pt->init_y3[i],
                tau_out, NULL, max_tau_out, emitted, 0
            );
        }
    }

    // Phase-continuous symmetric mirror-drain of Stage-3 (PT_M3 = 32 steps @ fs/64, < 5 us!):
    // Recovers real DPLL modulation all the way to n_in - (gd1 + gd2) = n_in - 352 samples
    // so even N=2048/CP=64 10 ms short-tail bursts track 35 Hz DPLL through the very last symbol!
    if (pt->lr_locked && pt->q_s2 > (uint64_t)(PT_M3 + 4)) {
        const uint64_t q_anchor = pt->q_s2 - 1u;
        double slope = pt->last_slope_samp_per_samp;
        if (pt->ols_n < 16u && pt->ph_ring_cnt >= 2) {
            double dph_step = pt->ph_ring[pt->ph_ring_cnt - 1] - pt->ph_ring[pt->ph_ring_cnt - 2];
            slope = -(dph_step * pt->inv_rad_per_s) / (double)PT_DEC_TOT;
        }
        const double w_step = -slope * (double)PT_DEC_TOT * pt->omega_nco;
        for (int k = 1; k <= PT_M3; k++) {
            const uint64_t q_src = q_anchor - (uint64_t)k;
            const uint64_t q_dst = q_anchor + (uint64_t)k;
            const size_t i_src = (size_t)(q_src & PT_HIST_MASK);
            const size_t i_dst = (size_t)(q_dst & PT_HIST_MASK);
            const double ang = 2.0 * w_step * (double)k;
            const double ca = cos(ang), sa = sin(ang);
            const double lre = pt->s3_hist[i_src][0], lim = pt->s3_hist[i_src][1];
            const double rre = pt->s3_hist[i_src][2], rim = pt->s3_hist[i_src][3];
            pt->s3_hist[i_dst][0] = lre * ca - lim * sa;
            pt->s3_hist[i_dst][1] = lre * sa + lim * ca;
            pt->s3_hist[i_dst][2] = rre * ca - rim * sa;
            pt->s3_hist[i_dst][3] = rre * sa + rim * ca;

            double y3[4];
            sym_fir_eval_quad(pt->s3_hist, q_dst, pt->h3, PT_L3, y3);
            emitted = pt_consume_locked_y3(
                pt, (int64_t)q_dst, y3, tau_out, NULL, max_tau_out, emitted, 1
            );
        }
    }

    // Drain final Catmull-Rom interval [t(q_last - 1), t(q_last)) using natural linear ghost point p3 = 2*p2 - p1
    if (pt->ph_ring_cnt == 4) {
        double p0 = pt->ph_ring[1];
        double p1 = pt->ph_ring[2];
        double p2 = pt->ph_ring[3];
        double p3 = 2.0 * p2 - p1;
        emitted = pt_emit_interval_catmull(
            pt, pt->q_last_ph - 1, p0, p1, p2, p3,
            tau_out, NULL, max_tau_out, emitted
        );
    }

    // Continue any remaining tail samples up to pt->n_in using causal linear slope
    double d_last = 0.0;
    if (pt->has_ph_ref && pt->ph_ring_cnt > 0) {
        double ph_last = pt->ph_ring[pt->ph_ring_cnt - 1];
        int64_t t_last = pt->q_last_ph * (int64_t)PT_DEC_TOT - (int64_t)PT_GD_TOTAL;
        double slope = pt->last_slope_samp_per_samp;
        if (pt->ols_n < 16u && pt->ph_ring_cnt >= 2) {
            double dph_step = pt->ph_ring[pt->ph_ring_cnt - 1] - pt->ph_ring[pt->ph_ring_cnt - 2];
            slope = -(dph_step * pt->inv_rad_per_s) / (double)PT_DEC_TOT;
        }
        d_last = -(ph_last - pt->ph_ref) * pt->inv_rad_per_s;
        while ((uint64_t)pt->n_emitted < pt->n_in) {
            if (tau_out && emitted >= max_tau_out) break;
            double d_val = d_last + slope * (double)(pt->n_emitted - t_last);
            if (tau_out) tau_out[emitted] = d_val;
            emitted++;
            pt->n_emitted++;
        }
    } else {
        while ((uint64_t)pt->n_emitted < pt->n_in) {
            if (tau_out && emitted >= max_tau_out) break;
            if (tau_out) tau_out[emitted] = 0.0;
            emitted++;
            pt->n_emitted++;
        }
    }
    return (int64_t)emitted;
}

int32_t pilot_tracker_get_stats(
    const CausalPilotTracker *pt,
    double   *pil_floor_ns_out,
    double   *est_ppm_out,
    double   *pil_rx_dbfs_out,
    int32_t  *gd_samples_out,
    uint64_t *n_in_out,
    int64_t  *n_emitted_out
) {
    if (!pt) return -1;
    double pil_ns = 999.0;
    double rx_dbfs = -120.0;
    if (pt->telem_cnt >= 2u) {
        double var_diff = pt->diff_m2 / (double)pt->telem_cnt;
        if (var_diff < 0.0) var_diff = 0.0;
        pil_ns = 0.5 * sqrt(var_diff) * pt->inv_rad_per_ns;
        double mean_pow = pt->pow_sum / (double)pt->telem_cnt;
        double rx_rms = sqrt(mean_pow) * 1.4142135623730950488;
        rx_dbfs = 20.0 * log10(rx_rms + 1e-12);
    }
    double est_ppm = pt->last_slope_samp_per_samp * 1e6;

    if (pil_floor_ns_out) *pil_floor_ns_out = pil_ns;
    if (est_ppm_out)      *est_ppm_out      = est_ppm;
    if (pil_rx_dbfs_out)  *pil_rx_dbfs_out  = rx_dbfs;
    if (gd_samples_out)   *gd_samples_out   = PT_GD_TOTAL;
    if (n_in_out)         *n_in_out         = pt->n_in;
    if (n_emitted_out)    *n_emitted_out    = pt->n_emitted;
    return 0;
}

// Convenience single-call causal batch runner (feeds strictly causally in block_size chunks + flushes)
int32_t pilot_tracker_run_causal_f64(
    const double *rx_lr,
    size_t        n_frames,
    double        fs,
    double        f_pil,
    double        f_pass,
    double        f_stop,
    size_t        block_size,
    int64_t       ref_offset,
    double       *tau_out,
    double       *pil_floor_ns_out,
    double       *est_ppm_out,
    double       *pil_rx_dbfs_out
) {
    if (!rx_lr || !tau_out || n_frames == 0u) return -1;
    if (block_size == 0u) block_size = 2048u;

    CausalPilotTracker *pt = pilot_tracker_create(fs, f_pil, f_pass, f_stop);
    if (!pt) return -1;

    size_t emitted = 0u;
    size_t pos = 0u;
    while (pos < n_frames) {
        size_t blk = n_frames - pos;
        if (blk > block_size) blk = block_size;
        int64_t em = pilot_tracker_push_block(
            pt, rx_lr + 2u * pos, blk,
            tau_out + emitted, n_frames - emitted
        );
        if (em < 0) {
            pilot_tracker_destroy(pt);
            return -1;
        }
        emitted += (size_t)em;
        pos += blk;
    }
    int64_t fl = pilot_tracker_flush(pt, tau_out + emitted, n_frames - emitted);
    if (fl < 0) {
        pilot_tracker_destroy(pt);
        return -1;
    }
    emitted += (size_t)fl;

    if (ref_offset >= 0 && (size_t)ref_offset < emitted) {
        double r0 = tau_out[ref_offset];
        for (size_t i = 0u; i < emitted; i++) {
            tau_out[i] -= r0;
        }
    }

    pilot_tracker_get_stats(pt, pil_floor_ns_out, est_ppm_out, pil_rx_dbfs_out, NULL, NULL, NULL);
    pilot_tracker_destroy(pt);
    return 0;
}

// =============================================================================
// 4. Zero-Copy Streaming Ingest: SPSC StereoRing -> CausalPilotTracker + Rescue f32 Archive
// =============================================================================

static inline void copy_span_to_capture_f32(
    const double *span_lr,
    size_t        span_abs,
    size_t        span_len,
    float        *capture_f32_out,
    size_t        capture_base_frame,
    size_t        capture_cap_frames
) {
    if (!capture_f32_out || capture_cap_frames == 0u || span_len == 0u) return;
    size_t src_off = 0u;
    size_t dst_off = 0u;
    if (span_abs < capture_base_frame) {
        size_t skip = capture_base_frame - span_abs;
        if (skip >= span_len) return;
        src_off = skip;
        dst_off = 0u;
    } else {
        dst_off = span_abs - capture_base_frame;
        if (dst_off >= capture_cap_frames) return;
    }
    size_t rem_src = span_len - src_off;
    size_t rem_dst = capture_cap_frames - dst_off;
    size_t n_copy = (rem_src < rem_dst) ? rem_src : rem_dst;
    const double *src = span_lr + 2u * src_off;
    float *dst = capture_f32_out + 2u * dst_off;
    size_t n2 = n_copy * 2u;
    for (size_t i = 0u; i < n2; i++) {
        dst[i] = (float)src[i];
    }
}

int64_t stream_rx_ingest_from_ring(
    const StereoRing   *ring,
    CausalPilotTracker *pt,
    size_t             *abs_cursor_io,
    size_t              max_frames,
    double             *tau_out,
    size_t              max_tau_out,
    int64_t            *tau_emitted_out,
    float              *capture_f32_out,
    size_t              capture_base_frame,
    size_t              capture_cap_frames
) {
    if (!ring || !ring->buf_lr || !abs_cursor_io) return -1;
    if (tau_emitted_out) *tau_emitted_out = 0;
    if (max_frames == 0u) return 0;

    size_t rd = atomic_load_explicit(&ring->rd, memory_order_relaxed);
    size_t wr = atomic_load_explicit(&ring->wr, memory_order_acquire);
    size_t cur = *abs_cursor_io;
    if (cur < rd || cur > wr) return -1;

    size_t avail = wr - cur;
    size_t n_take = (avail <= max_frames) ? avail : max_frames;
    if (n_take == 0u) return 0;

    size_t start_idx = cur & ring->mask;
    size_t first = ring->cap - start_idx;
    if (first > n_take) first = n_take;
    size_t second = n_take - first;

    int64_t tot_em = 0;

    // Span 1: [start_idx .. start_idx + first)
    const double *span1 = ring->buf_lr + 2u * start_idx;
    if (pt) {
        int64_t em1 = pilot_tracker_push_block(pt, span1, first, tau_out, max_tau_out);
        if (em1 < 0) return -1;
        tot_em += em1;
    }
    copy_span_to_capture_f32(span1, cur, first, capture_f32_out, capture_base_frame, capture_cap_frames);

    // Span 2 (wrap-around): [0 .. second)
    if (second > 0u) {
        const double *span2 = ring->buf_lr;
        size_t cur2 = cur + first;
        if (pt) {
            size_t rem_tau = (tau_out && (size_t)tot_em < max_tau_out) ? (max_tau_out - (size_t)tot_em) : 0u;
            int64_t em2 = pilot_tracker_push_block(
                pt, span2, second,
                tau_out ? (tau_out + tot_em) : NULL,
                rem_tau
            );
            if (em2 < 0) return -1;
            tot_em += em2;
        }
        copy_span_to_capture_f32(span2, cur2, second, capture_f32_out, capture_base_frame, capture_cap_frames);
    }

    *abs_cursor_io = cur + n_take;
    if (tau_emitted_out) *tau_emitted_out = tot_em;
    return (int64_t)n_take;
}

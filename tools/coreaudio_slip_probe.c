// tools/coreaudio_slip_probe.c — Zero-External-Dep C99 CoreAudio HAL Slip Probe
//
// Part A of the SpeedCast /frontier physical kill-test:
//   Separates PortAudio/Python-GIL RX drops from Cubilux HLMS-C4 USB firmware /
//   AppleUSBAudio drops using a direct C99 CoreAudio HAL AudioDeviceIOProcID
//   wired straight into vdsp_stream_rx.c's lock-free C11 StereoRing.
//
// Dual Independent Slip Oracles (Zero Mocks):
//   Oracle 1 (CoreAudio HAL): Checks exact AudioTimeStamp.mSampleTime deltas
//             (|delta - n_frames| >= 1 sample) on EVERY HAL RT callback — closes
//             speedcast_modem.py:8954's >25 ms (1,200-sample) blind spot.
//   Oracle 2 (Physical Waveform): TX emits a deterministic 1.000 s (48,000-sample)
//             384-sample linear chirp marker + continuous 1 kHz / 19.3 kHz / 22.5 kHz
//             tones; RX cross-correlates every 1.000 s marker to detect ANY silent
//             USB/DAC/ADC sample slip (>= 2 samples) even if mSampleTime never jumps.
//
// Build (zero external deps beyond macOS CoreAudio/AudioToolbox/Accelerate/pthread):
//   clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-math-errno -fno-trapping-math \
//         tools/coreaudio_slip_probe.c vdsp_stream_rx.c \
//         -framework CoreAudio -framework AudioToolbox -framework CoreFoundation \
//         -framework Accelerate -lm -lpthread -o tools/coreaudio_slip_probe

#include <Accelerate/Accelerate.h>
#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

// Linked from ../vdsp_stream_rx.c (compiled alongside this file)
typedef struct StereoRing StereoRing;
extern StereoRing *ring_create(size_t cap_frames);
extern void        ring_destroy(StereoRing *r);
extern size_t      ring_push_interleaved_f32(StereoRing *r, const float *src_lr, size_t n_frames);
extern size_t      ring_available(const StereoRing *r);
extern size_t      ring_read_window(StereoRing *r, size_t offset_frames, size_t n_frames,
                                    double *dst_lr, size_t advance_frames);
extern uint64_t    ring_dropped_frames(const StereoRing *r);
extern uint64_t    ring_overflow_events(const StereoRing *r);

#define PROBE_FS           48000
#define PULSE_PERIOD       48000u   // Exact 1.000 s marker period
#define PULSE_LEN          384u     // 8.0 ms 2-14 kHz linear chirp marker
#define RING_CAP_FRAMES    262144u  // 5.46 s lock-free StereoRing
#define MAX_SLIP_EVENTS    256u
#define RT_SCRATCH_FRAMES  8192u

typedef struct {
    double  t_sec;
    int64_t delta_samples;
    uint32_t n_frames;
    double  host_dt_ms;
} SlipEvent;

static volatile sig_atomic_t g_stop = 0;

static void on_sigint(int sig) {
    (void)sig;
    g_stop = 1;
}

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void build_pulse_ref(double *out, size_t len) {
    double f0 = 2000.0, f1 = 14000.0;
    double T = (double)len / (double)PROBE_FS;
    double k = (f1 - f0) / T;
    double norm2 = 0.0;
    for (size_t i = 0; i < len; i++) {
        double t = (double)i / (double)PROBE_FS;
        double w = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)(len - 1u));
        double v = w * sin(2.0 * M_PI * (f0 * t + 0.5 * k * t * t));
        out[i] = v;
        norm2 += v * v;
    }
    double inv = 1.0 / (sqrt(norm2) + 1e-18);
    for (size_t i = 0; i < len; i++) out[i] *= inv;
}

// =============================================================================
// CoreAudio HAL Device Enumeration & Query Helpers
// =============================================================================

static int cfstr_to_cstr(CFStringRef s, char *buf, size_t cap) {
    if (!s || cap == 0) return -1;
    if (CFStringGetCString(s, buf, (CFIndex)cap, kCFStringEncodingUTF8)) return 0;
    buf[0] = '\0';
    return -1;
}

static uint32_t device_channel_count(AudioDeviceID dev, AudioObjectPropertyScope scope) {
    AudioObjectPropertyAddress addr = {
        kAudioDevicePropertyStreamConfiguration, scope, kAudioObjectPropertyElementMain
    };
    UInt32 sz = 0;
    if (AudioObjectGetPropertyDataSize(dev, &addr, 0, NULL, &sz) != noErr || sz == 0) return 0;
    AudioBufferList *abl = (AudioBufferList *)malloc(sz);
    if (!abl) return 0;
    uint32_t ch = 0;
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, abl) == noErr) {
        for (UInt32 i = 0; i < abl->mNumberBuffers; i++) {
            ch += abl->mBuffers[i].mNumberChannels;
        }
    }
    free(abl);
    return ch;
}

static int device_get_name(AudioDeviceID dev, char *buf, size_t cap) {
    AudioObjectPropertyAddress addr = {
        kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    CFStringRef name = NULL;
    UInt32 sz = sizeof(name);
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &name) != noErr || !name) {
        snprintf(buf, cap, "Device_%u", (unsigned)dev);
        return -1;
    }
    int rc = cfstr_to_cstr(name, buf, cap);
    CFRelease(name);
    return rc;
}

static double device_get_sr(AudioDeviceID dev) {
    AudioObjectPropertyAddress addr = {
        kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    Float64 sr = 0.0;
    UInt32 sz = sizeof(sr);
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &sr) != noErr) return 0.0;
    return (double)sr;
}

static uint32_t device_get_u32(AudioDeviceID dev, AudioObjectPropertySelector sel, AudioObjectPropertyScope scope) {
    AudioObjectPropertyAddress addr = { sel, scope, kAudioObjectPropertyElementMain };
    UInt32 val = 0;
    UInt32 sz = sizeof(val);
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &val) != noErr) return 0;
    return (uint32_t)val;
}

static int strcasestr_match(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i]) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
            if (a != b) break;
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static int is_blocked_speaker(const char *name) {
    if (strcasestr_match(name, "airpods") || strcasestr_match(name, "bluetooth") ||
        strcasestr_match(name, "beats") || strcasestr_match(name, "airplay")) {
        return 1;
    }
    if (strcasestr_match(name, "speaker") &&
        !strcasestr_match(name, "external") && !strcasestr_match(name, "headphone") &&
        !strcasestr_match(name, "cubilux") && !strcasestr_match(name, "line")) {
        return 1;
    }
    return 0;
}

static int list_or_find_device(const char *query, int want_input, int print_all,
                               AudioDeviceID *out_id, char *out_name, size_t name_cap) {
    AudioObjectPropertyAddress addr = {
        kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    UInt32 sz = 0;
    if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &addr, 0, NULL, &sz) != noErr || sz == 0) {
        return -1;
    }
    UInt32 count = sz / (UInt32)sizeof(AudioDeviceID);
    AudioDeviceID *devs = (AudioDeviceID *)malloc(sz);
    if (!devs) return -1;
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, NULL, &sz, devs) != noErr) {
        free(devs);
        return -1;
    }

    int found = -1;
    for (UInt32 i = 0; i < count; i++) {
        char nm[256];
        device_get_name(devs[i], nm, sizeof(nm));
        uint32_t ich = device_channel_count(devs[i], kAudioDevicePropertyScopeInput);
        uint32_t och = device_channel_count(devs[i], kAudioDevicePropertyScopeOutput);
        double sr = device_get_sr(devs[i]);
        uint32_t bsz_in = device_get_u32(devs[i], kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeInput);
        uint32_t bsz_out = device_get_u32(devs[i], kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput);
        if (print_all) {
            printf("  [id=%3u] %-36s in=%u out=%u sr=%.0f buf_in=%u buf_out=%u\n",
                   (unsigned)devs[i], nm, ich, och, sr, bsz_in, bsz_out);
        }
        if (query && found < 0) {
            uint32_t ch = want_input ? ich : och;
            if (ch == 0) continue;
            char id_str[32];
            snprintf(id_str, sizeof(id_str), "%u", (unsigned)devs[i]);
            if (strcmp(query, id_str) == 0 || strcasestr_match(nm, query)) {
                if (out_id) *out_id = devs[i];
                if (out_name) snprintf(out_name, name_cap, "%s", nm);
                found = 0;
            }
        }
    }
    free(devs);
    return print_all ? 0 : found;
}

// =============================================================================
// Part 1: Persistent Zero-Alloc CoreAudio HAL TX Probe (Mac A)
// =============================================================================

typedef struct {
    uint64_t sample_idx;
    double   pulse_ref[PULSE_LEN];
    double   t0_mono;
    int      have_prev_time;
    double   prev_sample_time;
    double   prev_host_sec;
    _Atomic uint64_t callbacks;
    _Atomic uint64_t frames_sent;
    _Atomic uint32_t slip_count;
    SlipEvent slips[MAX_SLIP_EVENTS];
} TxProbeCtx;

static OSStatus tx_ioproc(AudioDeviceID inDevice,
                          const AudioTimeStamp *inNow,
                          const AudioBufferList *inInputData,
                          const AudioTimeStamp *inInputTime,
                          AudioBufferList *outOutputData,
                          const AudioTimeStamp *inOutputTime,
                          void *inClientData) {
    (void)inDevice; (void)inNow; (void)inInputData; (void)inInputTime;
    TxProbeCtx *ctx = (TxProbeCtx *)inClientData;
    if (!ctx || !outOutputData || outOutputData->mNumberBuffers == 0) return noErr;

    AudioBuffer *b0 = &outOutputData->mBuffers[0];
    uint32_t n_ch0 = b0->mNumberChannels;
    if (n_ch0 == 0 || !b0->mData) return noErr;
    uint32_t n_frames = b0->mDataByteSize / (n_ch0 * (uint32_t)sizeof(float));

    double now_m = mono_sec();
    if (inOutputTime && (inOutputTime->mFlags & kAudioTimeStampSampleTimeValid)) {
        double st = inOutputTime->mSampleTime;
        if (ctx->have_prev_time) {
            int64_t delta = llround(st - ctx->prev_sample_time) - (int64_t)n_frames;
            if (delta != 0) {
                uint32_t idx = atomic_fetch_add_explicit(&ctx->slip_count, 1u, memory_order_relaxed);
                if (idx < MAX_SLIP_EVENTS) {
                    ctx->slips[idx].t_sec = now_m - ctx->t0_mono;
                    ctx->slips[idx].delta_samples = delta;
                    ctx->slips[idx].n_frames = n_frames;
                    ctx->slips[idx].host_dt_ms = (now_m - ctx->prev_host_sec) * 1000.0;
                }
            }
        }
        ctx->prev_sample_time = st;
        ctx->prev_host_sec = now_m;
        ctx->have_prev_time = 1;
    }

    int interleaved = (outOutputData->mNumberBuffers == 1 && n_ch0 >= 2);
    float *out0 = (float *)b0->mData;
    float *out1 = (outOutputData->mNumberBuffers >= 2) ? (float *)outOutputData->mBuffers[1].mData : NULL;

    uint64_t base = ctx->sample_idx;
    const double two_pi_fs = 2.0 * M_PI / (double)PROBE_FS;
    for (uint32_t i = 0; i < n_frames; i++) {
        uint64_t s = base + i;
        uint32_t mod = (uint32_t)(s % PULSE_PERIOD);
        // Low-crest multi-tone + 22.5 kHz pilot + 1.000 s chirp pulse (~ -15 dBFS RMS, zero clipping)
        double tone = 0.06 * sin(two_pi_fs * 1000.0 * (double)s)
                    + 0.05 * sin(two_pi_fs * 7123.0 * (double)s)
                    + 0.05 * sin(two_pi_fs * 19317.0 * (double)s)
                    + 0.08 * cos(two_pi_fs * 22500.0 * (double)s);
        double pval = (mod < PULSE_LEN) ? (2.2 * ctx->pulse_ref[mod]) : 0.0;
        float vL = (float)(tone + pval);
        float vR = (float)(tone + pval);
        if (interleaved) {
            out0[i * n_ch0 + 0u] = vL;
            out0[i * n_ch0 + 1u] = vR;
        } else {
            out0[i] = vL;
            if (out1) out1[i] = vR;
        }
    }
    ctx->sample_idx = base + n_frames;
    atomic_fetch_add_explicit(&ctx->callbacks, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->frames_sent, n_frames, memory_order_release);
    return noErr;
}

static int run_tx_probe(const char *dev_query, double seconds, uint32_t req_buf_frames, int force_speakers) {
    AudioDeviceID dev = kAudioObjectUnknown;
    char dev_name[256] = {0};
    if (list_or_find_device(dev_query, 0, 0, &dev, dev_name, sizeof(dev_name)) != 0) {
        fprintf(stderr, "[tx] No output device matching '%s'. Run with --list.\n", dev_query);
        return 1;
    }
    if (is_blocked_speaker(dev_name) && !force_speakers) {
        fprintf(stderr, "[tx] Refusing blocked speaker/wireless output '%s' (pass --force-speakers to override).\n", dev_name);
        return 1;
    }
    double sr = device_get_sr(dev);
    if (fabs(sr - (double)PROBE_FS) > 1.0) {
        fprintf(stderr, "[tx] ERROR: device '%s' sample rate is %.0f Hz (expected %d Hz).\n", dev_name, sr, PROBE_FS);
        return 1;
    }
    if (req_buf_frames > 0) {
        AudioObjectPropertyAddress baddr = {
            kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput, kAudioObjectPropertyElementMain
        };
        UInt32 bval = req_buf_frames;
        AudioObjectSetPropertyData(dev, &baddr, 0, NULL, sizeof(bval), &bval);
    }
    uint32_t actual_buf = device_get_u32(dev, kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput);
    uint32_t lat = device_get_u32(dev, kAudioDevicePropertyLatency, kAudioDevicePropertyScopeOutput);
    uint32_t safe = device_get_u32(dev, kAudioDevicePropertySafetyOffset, kAudioDevicePropertyScopeOutput);

    TxProbeCtx *ctx = (TxProbeCtx *)calloc(1, sizeof(TxProbeCtx));
    if (!ctx) return 1;
    build_pulse_ref(ctx->pulse_ref, PULSE_LEN);
    ctx->t0_mono = mono_sec();

    AudioDeviceIOProcID proc_id = NULL;
    OSStatus st = AudioDeviceCreateIOProcID(dev, tx_ioproc, ctx, &proc_id);
    if (st != noErr) {
        fprintf(stderr, "[tx] AudioDeviceCreateIOProcID failed: %d\n", (int)st);
        free(ctx);
        return 1;
    }
    st = AudioDeviceStart(dev, proc_id);
    if (st != noErr) {
        fprintf(stderr, "[tx] AudioDeviceStart failed: %d\n", (int)st);
        AudioDeviceDestroyIOProcID(dev, proc_id);
        free(ctx);
        return 1;
    }

    fprintf(stderr, "[tx] CoreAudio HAL TX active on [id=%u] '%s' @ %.0f Hz (buf=%u, lat=%u, safety=%u) for %.1f s...\n",
            (unsigned)dev, dev_name, sr, actual_buf, lat, safe, seconds);

    double t_start = mono_sec();
    double last_log = t_start;
    while (!g_stop) {
        double now = mono_sec();
        if (now - t_start >= seconds) break;
        if (now - last_log >= 30.0) {
            fprintf(stderr, "[tx] t=%5.1fs | frames=%llu | cbs=%llu | hal_slips=%u\n",
                    now - t_start,
                    (unsigned long long)atomic_load(&ctx->frames_sent),
                    (unsigned long long)atomic_load(&ctx->callbacks),
                    (unsigned)atomic_load(&ctx->slip_count));
            last_log = now;
        }
        usleep(50000);
    }

    AudioDeviceStop(dev, proc_id);
    AudioDeviceDestroyIOProcID(dev, proc_id);

    double elapsed = mono_sec() - t_start;
    uint32_t n_slips = atomic_load(&ctx->slip_count);
    printf("{\"role\":\"tx\",\"device\":\"%s\",\"sr\":%.0f,\"buf_frames\":%u,\"elapsed_s\":%.2f,"
           "\"frames_sent\":%llu,\"callbacks\":%llu,\"hal_slips\":%u}\n",
           dev_name, sr, actual_buf, elapsed,
           (unsigned long long)atomic_load(&ctx->frames_sent),
           (unsigned long long)atomic_load(&ctx->callbacks),
           (unsigned)n_slips);
    uint32_t show = n_slips < MAX_SLIP_EVENTS ? n_slips : MAX_SLIP_EVENTS;
    for (uint32_t i = 0; i < show; i++) {
        fprintf(stderr, "  [tx_slip #%u] t=%.3fs delta=%lld frames (n_frames=%u host_dt=%.2fms)\n",
                i, ctx->slips[i].t_sec, (long long)ctx->slips[i].delta_samples,
                ctx->slips[i].n_frames, ctx->slips[i].host_dt_ms);
    }
    free(ctx);
    return 0;
}

// =============================================================================
// Part 2: Persistent Zero-Alloc CoreAudio HAL RX Probe -> StereoRing (Mac B)
// =============================================================================

typedef struct {
    StereoRing *ring;
    float       rt_scratch[RT_SCRATCH_FRAMES * 2u];
    double      t0_mono;
    int         have_prev_time;
    double      prev_sample_time;
    double      prev_host_sec;
    _Atomic uint64_t callbacks;
    _Atomic uint64_t frames_in;
    _Atomic uint32_t hal_slip_count;
    SlipEvent        hal_slips[MAX_SLIP_EVENTS];
} RxProbeCtx;

static OSStatus rx_ioproc(AudioDeviceID inDevice,
                          const AudioTimeStamp *inNow,
                          const AudioBufferList *inInputData,
                          const AudioTimeStamp *inInputTime,
                          AudioBufferList *outOutputData,
                          const AudioTimeStamp *inOutputTime,
                          void *inClientData) {
    (void)inDevice; (void)inNow; (void)outOutputData; (void)inOutputTime;
    RxProbeCtx *ctx = (RxProbeCtx *)inClientData;
    if (!ctx || !inInputData || inInputData->mNumberBuffers == 0) return noErr;

    const AudioBuffer *b0 = &inInputData->mBuffers[0];
    uint32_t n_ch0 = b0->mNumberChannels;
    if (n_ch0 == 0 || !b0->mData) return noErr;
    uint32_t n_frames = b0->mDataByteSize / (n_ch0 * (uint32_t)sizeof(float));

    double now_m = mono_sec();
    if (inInputTime && (inInputTime->mFlags & kAudioTimeStampSampleTimeValid)) {
        double st = inInputTime->mSampleTime;
        if (ctx->have_prev_time) {
            int64_t delta = llround(st - ctx->prev_sample_time) - (int64_t)n_frames;
            if (delta != 0) {
                uint32_t idx = atomic_fetch_add_explicit(&ctx->hal_slip_count, 1u, memory_order_relaxed);
                if (idx < MAX_SLIP_EVENTS) {
                    ctx->hal_slips[idx].t_sec = now_m - ctx->t0_mono;
                    ctx->hal_slips[idx].delta_samples = delta;
                    ctx->hal_slips[idx].n_frames = n_frames;
                    ctx->hal_slips[idx].host_dt_ms = (now_m - ctx->prev_host_sec) * 1000.0;
                }
            }
        }
        ctx->prev_sample_time = st;
        ctx->prev_host_sec = now_m;
        ctx->have_prev_time = 1;
    }

    // Push directly into lock-free C11 StereoRing — ZERO heap allocs, ZERO locks, ZERO Python GIL!
    if (inInputData->mNumberBuffers == 1 && n_ch0 == 2) {
        ring_push_interleaved_f32(ctx->ring, (const float *)b0->mData, n_frames);
    } else {
        const float *src0 = (const float *)b0->mData;
        const float *src1 = (inInputData->mNumberBuffers >= 2 && inInputData->mBuffers[1].mData)
                          ? (const float *)inInputData->mBuffers[1].mData : src0;
        uint32_t done = 0;
        while (done < n_frames) {
            uint32_t take = n_frames - done;
            if (take > RT_SCRATCH_FRAMES) take = RT_SCRATCH_FRAMES;
            if (inInputData->mNumberBuffers == 1 && n_ch0 > 2) {
                for (uint32_t i = 0; i < take; i++) {
                    ctx->rt_scratch[2u * i + 0u] = src0[(done + i) * n_ch0 + 0u];
                    ctx->rt_scratch[2u * i + 1u] = src0[(done + i) * n_ch0 + 1u];
                }
            } else {
                for (uint32_t i = 0; i < take; i++) {
                    ctx->rt_scratch[2u * i + 0u] = src0[done + i];
                    ctx->rt_scratch[2u * i + 1u] = src1[done + i];
                }
            }
            ring_push_interleaved_f32(ctx->ring, ctx->rt_scratch, take);
            done += take;
        }
    }
    atomic_fetch_add_explicit(&ctx->callbacks, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->frames_in, n_frames, memory_order_release);
    return noErr;
}

// =============================================================================
// Waveform 1.000 s Pulse Tracker (Oracle 2 — catches silent USB/firmware slips!)
// =============================================================================

typedef struct {
    double pulse_ref[PULSE_LEN];
    int    locked;
    int64_t expected_next;     // Expected sample index of next 1.000 s pulse
    double  ppm_ema;
    uint32_t pulses_seen;
    uint32_t wf_slip_count;
    SlipEvent wf_slips[MAX_SLIP_EVENTS];
    double  max_abs_slip_ms;
    double  min_inter_arrival_s;
    double  last_slip_t_s;
} PulseTracker;

static void pulse_tracker_init(PulseTracker *pt) {
    memset(pt, 0, sizeof(*pt));
    build_pulse_ref(pt->pulse_ref, PULSE_LEN);
    pt->min_inter_arrival_s = 1e9;
    pt->last_slip_t_s = -1.0;
}

static int find_pulse_in_buf(const double *mono, size_t n, const double *ref, double *out_nc) {
    if (n < PULSE_LEN) return -1;
    double best_nc = 0.0;
    int best_i = -1;
    size_t lim = n - PULSE_LEN;
    for (size_t i = 0; i <= lim; i++) {
        double dot = 0.0, e = 0.0;
        vDSP_dotprD(mono + i, 1, ref, 1, &dot, PULSE_LEN);
        vDSP_svesqD(mono + i, 1, &e, PULSE_LEN);
        if (e < 1e-6) continue;
        double nc = fabs(dot) / (sqrt(e) + 1e-18);
        if (nc > best_nc) {
            best_nc = nc;
            best_i = (int)i;
        }
    }
    if (out_nc) *out_nc = best_nc;
    return best_i;
}

static void pulse_tracker_process_window(PulseTracker *pt, const double *mono, size_t n, int64_t base_idx, size_t new_chunk) {
    // Search for the next 1.000 s chirp marker in [base_idx, base_idx + n)
    if (!pt->locked) {
        size_t scan_len = new_chunk + PULSE_LEN + 64u;
        if (scan_len > n) scan_len = n;
        size_t scan_off = n - scan_len;
        double nc = 0.0;
        int rel = find_pulse_in_buf(mono + scan_off, scan_len, pt->pulse_ref, &nc);
        if (rel >= 0 && nc >= 0.45) {
            int64_t found_abs = base_idx + (int64_t)scan_off + rel;
            pt->locked = 1;
            pt->expected_next = found_abs + (int64_t)PULSE_PERIOD;
            pt->pulses_seen = 1;
            fprintf(stderr, "[rx] Waveform 1.000 s pulse locked @ sample %lld (nc=%.3f)\n",
                    (long long)found_abs, nc);
        }
        return;
    }

    // Process every expected pulse that falls cleanly inside this window (with +-3000 sample search margin)
    const int64_t margin = 3072;
    while (pt->expected_next + margin + (int64_t)PULSE_LEN <= base_idx + (int64_t)n) {
        int64_t lo = pt->expected_next - margin;
        int64_t hi = pt->expected_next + margin + (int64_t)PULSE_LEN;
        if (lo < base_idx) {
            pt->expected_next += (int64_t)PULSE_PERIOD;
            continue;
        }
        size_t off = (size_t)(lo - base_idx);
        size_t wlen = (size_t)(hi - lo);
        double nc = 0.0;
        int rel = find_pulse_in_buf(mono + off, wlen, pt->pulse_ref, &nc);
        if (rel >= 0 && nc >= 0.35) {
            int64_t found_abs = lo + rel;
            int64_t err = found_abs - pt->expected_next;
            pt->pulses_seen++;
            if (llabs(err) >= 3) {
                // Real waveform sample discontinuity! (Normal crystal drift is <= 1.5 samples/sec = 31 ppm)
                double t_s = (double)found_abs / (double)PROBE_FS;
                double ms = fabs((double)err) * 1000.0 / (double)PROBE_FS;
                if (ms > pt->max_abs_slip_ms) pt->max_abs_slip_ms = ms;
                if (pt->last_slip_t_s >= 0.0) {
                    double ia = t_s - pt->last_slip_t_s;
                    if (ia < pt->min_inter_arrival_s) pt->min_inter_arrival_s = ia;
                }
                pt->last_slip_t_s = t_s;
                uint32_t si = pt->wf_slip_count++;
                if (si < MAX_SLIP_EVENTS) {
                    pt->wf_slips[si].t_sec = t_s;
                    pt->wf_slips[si].delta_samples = err;
                    pt->wf_slips[si].n_frames = 0;
                    pt->wf_slips[si].host_dt_ms = ms;
                }
                fprintf(stderr, "  [WAVEFORM_SLIP #%u] t=%6.2fs err=%+lld samples (%.2f ms, nc=%.3f)\n",
                        si, t_s, (long long)err, ms, nc);
            } else {
                // Smooth ppm estimate from sub-2-sample drift
                double inst_ppm = ((double)err / (double)PULSE_PERIOD) * 1e6;
                pt->ppm_ema = (pt->pulses_seen <= 2) ? inst_ppm : (0.95 * pt->ppm_ema + 0.05 * inst_ppm);
            }
            pt->expected_next = found_abs + (int64_t)PULSE_PERIOD;
        } else {
            // Missed pulse (> 3072 samples jump or audio muted): re-lock on full remaining window
            double nc2 = 0.0;
            int rel2 = find_pulse_in_buf(mono + off, n - off, pt->pulse_ref, &nc2);
            if (rel2 >= 0 && nc2 >= 0.40) {
                int64_t found_abs = base_idx + (int64_t)off + rel2;
                int64_t err = found_abs - pt->expected_next;
                double t_s = (double)found_abs / (double)PROBE_FS;
                double ms = fabs((double)err) * 1000.0 / (double)PROBE_FS;
                if (ms > pt->max_abs_slip_ms) pt->max_abs_slip_ms = ms;
                if (pt->last_slip_t_s >= 0.0 && (t_s - pt->last_slip_t_s) < pt->min_inter_arrival_s) {
                    pt->min_inter_arrival_s = t_s - pt->last_slip_t_s;
                }
                pt->last_slip_t_s = t_s;
                uint32_t si = pt->wf_slip_count++;
                if (si < MAX_SLIP_EVENTS) {
                    pt->wf_slips[si].t_sec = t_s;
                    pt->wf_slips[si].delta_samples = err;
                    pt->wf_slips[si].n_frames = 0;
                    pt->wf_slips[si].host_dt_ms = ms;
                }
                fprintf(stderr, "  [WAVEFORM_BIG_SLIP #%u] t=%6.2fs err=%+lld samples (%.2f ms, nc=%.3f)\n",
                        si, t_s, (long long)err, ms, nc2);
                pt->expected_next = found_abs + (int64_t)PULSE_PERIOD;
            } else {
                pt->expected_next += (int64_t)PULSE_PERIOD;
            }
        }
    }
}

// Synthetic 1-core vDSP N=8192 FFT + memory-bandwidth load matching live StreamRxSession
static void run_synthetic_dsp_load(FFTSetupD fft_setup, double *re, double *im, int iters) {
    DSPDoubleSplitComplex sc = { re, im };
    for (int k = 0; k < iters; k++) {
        vDSP_fft_zripD(fft_setup, &sc, 1, 13, kFFTDirection_Forward);
        double scale = 1.0 / 8192.0;
        vDSP_vsmulD(re, 1, &scale, re, 1, 4096);
        vDSP_vsmulD(im, 1, &scale, im, 1, 4096);
    }
}

static int run_rx_probe(const char *dev_query, double seconds, uint32_t req_buf_frames, int dsp_load) {
    AudioDeviceID dev = kAudioObjectUnknown;
    char dev_name[256] = {0};
    if (list_or_find_device(dev_query, 1, 0, &dev, dev_name, sizeof(dev_name)) != 0) {
        fprintf(stderr, "[rx] No input device matching '%s'. Run with --list.\n", dev_query);
        return 1;
    }
    double sr = device_get_sr(dev);
    if (fabs(sr - (double)PROBE_FS) > 1.0) {
        fprintf(stderr, "[rx] ERROR: device '%s' sample rate is %.0f Hz (expected %d Hz).\n", dev_name, sr, PROBE_FS);
        return 1;
    }
    if (req_buf_frames > 0) {
        AudioObjectPropertyAddress baddr = {
            kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeInput, kAudioObjectPropertyElementMain
        };
        UInt32 bval = req_buf_frames;
        AudioObjectSetPropertyData(dev, &baddr, 0, NULL, sizeof(bval), &bval);
    }
    uint32_t actual_buf = device_get_u32(dev, kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeInput);
    uint32_t lat = device_get_u32(dev, kAudioDevicePropertyLatency, kAudioDevicePropertyScopeInput);
    uint32_t safe = device_get_u32(dev, kAudioDevicePropertySafetyOffset, kAudioDevicePropertyScopeInput);

    RxProbeCtx *ctx = (RxProbeCtx *)calloc(1, sizeof(RxProbeCtx));
    if (!ctx) return 1;
    ctx->ring = ring_create(RING_CAP_FRAMES);
    if (!ctx->ring) { free(ctx); return 1; }
    ctx->t0_mono = mono_sec();

    AudioDeviceIOProcID proc_id = NULL;
    OSStatus st = AudioDeviceCreateIOProcID(dev, rx_ioproc, ctx, &proc_id);
    if (st != noErr) {
        fprintf(stderr, "[rx] AudioDeviceCreateIOProcID failed: %d\n", (int)st);
        ring_destroy(ctx->ring); free(ctx);
        return 1;
    }
    st = AudioDeviceStart(dev, proc_id);
    if (st != noErr) {
        fprintf(stderr, "[rx] AudioDeviceStart failed: %d\n", (int)st);
        AudioDeviceDestroyIOProcID(dev, proc_id);
        ring_destroy(ctx->ring); free(ctx);
        return 1;
    }

    fprintf(stderr, "[rx] CoreAudio HAL RX active on [id=%u] '%s' @ %.0f Hz (buf=%u, lat=%u, safety=%u, dsp_load=%d) for %.1f s...\n",
            (unsigned)dev, dev_name, sr, actual_buf, lat, safe, dsp_load, seconds);

    // Consumer buffer: keep sliding 2.0 s window (96,000 samples) for pulse correlation
    const size_t chunk = 4096u;
    const size_t win_cap = 96000u;
    double *lr_chunk = (double *)malloc(chunk * 2u * sizeof(double));
    double *mono_win = (double *)calloc(win_cap, sizeof(double));
    size_t  win_fill = 0;
    int64_t win_base_abs = 0;

    FFTSetupD fft_setup = vDSP_create_fftsetupD(13, kFFTRadix2);
    double *fft_re = (double *)calloc(4096, sizeof(double));
    double *fft_im = (double *)calloc(4096, sizeof(double));
    for (int i = 0; i < 4096; i++) { fft_re[i] = sin(0.01 * i); fft_im[i] = cos(0.01 * i); }

    PulseTracker pt;
    pulse_tracker_init(&pt);

    double t_start = mono_sec();
    double last_log = t_start;
    while (!g_stop) {
        double now = mono_sec();
        if (now - t_start >= seconds) break;

        size_t avail = ring_available(ctx->ring);
        if (avail >= chunk) {
            size_t got = ring_read_window(ctx->ring, 0, chunk, lr_chunk, chunk);
            if (got == chunk) {
                if (win_fill + chunk > win_cap) {
                    size_t drop = (win_fill + chunk) - win_cap;
                    memmove(mono_win, mono_win + drop, (win_fill - drop) * sizeof(double));
                    win_fill -= drop;
                    win_base_abs += (int64_t)drop;
                }
                for (size_t i = 0; i < chunk; i++) {
                    mono_win[win_fill + i] = 0.5 * (lr_chunk[2u * i] + lr_chunk[2u * i + 1u]);
                }
                win_fill += chunk;
                pulse_tracker_process_window(&pt, mono_win, win_fill, win_base_abs, chunk);
                if (dsp_load) {
                    // ~60 N=8192 FFTs per 85 ms chunk mimics heavy multi-symbol MIMO/Volterra CPU load
                    run_synthetic_dsp_load(fft_setup, fft_re, fft_im, 60);
                }
            }
        } else {
            usleep(2000);
        }

        if (now - last_log >= 30.0) {
            fprintf(stderr, "[rx] t=%5.1fs | in=%llu | pulses=%u | hal_slips=%u | wf_slips=%u | ring_drops=%llu | ppm=%+.1f\n",
                    now - t_start,
                    (unsigned long long)atomic_load(&ctx->frames_in),
                    pt.pulses_seen,
                    (unsigned)atomic_load(&ctx->hal_slip_count),
                    pt.wf_slip_count,
                    (unsigned long long)ring_dropped_frames(ctx->ring),
                    pt.ppm_ema);
            last_log = now;
        }
    }

    AudioDeviceStop(dev, proc_id);
    AudioDeviceDestroyIOProcID(dev, proc_id);

    double elapsed = mono_sec() - t_start;
    uint32_t hal_slips = atomic_load(&ctx->hal_slip_count);
    uint64_t rdrops = ring_dropped_frames(ctx->ring);
    double max_hal_ms = 0.0;
    double min_hal_ia = 1e9;
    uint32_t show_h = hal_slips < MAX_SLIP_EVENTS ? hal_slips : MAX_SLIP_EVENTS;
    for (uint32_t i = 0; i < show_h; i++) {
        double ms = fabs((double)ctx->hal_slips[i].delta_samples) * 1000.0 / (double)PROBE_FS;
        if (ms > max_hal_ms) max_hal_ms = ms;
        if (i > 0) {
            double ia = ctx->hal_slips[i].t_sec - ctx->hal_slips[i - 1u].t_sec;
            if (ia < min_hal_ia) min_hal_ia = ia;
        }
        fprintf(stderr, "  [HAL_SLIP #%u] t=%6.3fs delta=%+lld samples (%.2f ms, n_frames=%u host_dt=%.2fms)\n",
                i, ctx->hal_slips[i].t_sec, (long long)ctx->hal_slips[i].delta_samples, ms,
                ctx->hal_slips[i].n_frames, ctx->hal_slips[i].host_dt_ms);
    }

    double max_slip_ms = (max_hal_ms > pt.max_abs_slip_ms) ? max_hal_ms : pt.max_abs_slip_ms;
    double min_ia = (min_hal_ia < pt.min_inter_arrival_s) ? min_hal_ia : pt.min_inter_arrival_s;
    const char *verdict = "P1_PASS_ISOLATED_SLIPS";
    if (hal_slips == 0 && pt.wf_slip_count == 0 && rdrops == 0) {
        verdict = "ZERO_SLIPS_CHECK_K3_PIVOT";
    } else if (max_slip_ms > 8000.0) {
        verdict = "K2_KILL_STALL_GT_8S";
    } else if (max_slip_ms > 48.0 || (min_ia < 10.0 && (hal_slips + pt.wf_slip_count) >= 2)) {
        verdict = "WARN_SLIP_EXCEEDS_P1_BOUNDS";
    }

    printf("{\"role\":\"rx\",\"device\":\"%s\",\"sr\":%.0f,\"buf_frames\":%u,\"elapsed_s\":%.2f,"
           "\"frames_in\":%llu,\"callbacks\":%llu,\"pulses_seen\":%u,\"ring_drops\":%llu,"
           "\"hal_slips\":%u,\"wf_slips\":%u,\"max_slip_ms\":%.2f,\"min_inter_arrival_s\":%.2f,"
           "\"ppm_est\":%.2f,\"part_a_verdict\":\"%s\"}\n",
           dev_name, sr, actual_buf, elapsed,
           (unsigned long long)atomic_load(&ctx->frames_in),
           (unsigned long long)atomic_load(&ctx->callbacks),
           pt.pulses_seen, (unsigned long long)rdrops,
           hal_slips, pt.wf_slip_count, max_slip_ms,
           (min_ia > 1e8 ? -1.0 : min_ia), pt.ppm_ema, verdict);

    vDSP_destroy_fftsetupD(fft_setup);
    free(fft_re); free(fft_im);
    free(lr_chunk); free(mono_win);
    ring_destroy(ctx->ring);
    free(ctx);
    return 0;
}

// =============================================================================
// Zero-Hardware Selfcheck (Verifies StereoRing + Oracle 2 Exact -1024 Detection)
// =============================================================================

static int run_selfcheck(void) {
    StereoRing *r = ring_create(RING_CAP_FRAMES);
    if (!r) return 1;
    double ref[PULSE_LEN];
    build_pulse_ref(ref, PULSE_LEN);

    // Synthesize 6.0 s signal with an exact 1,024-sample drop at t = 3.5 s
    const size_t total_tx = 6u * PULSE_PERIOD + 4096u;
    float *tx = (float *)calloc(total_tx * 2u, sizeof(float));
    const double two_pi_fs = 2.0 * M_PI / (double)PROBE_FS;
    for (size_t s = 0; s < total_tx; s++) {
        uint32_t mod = (uint32_t)(s % PULSE_PERIOD);
        double tone = 0.06 * sin(two_pi_fs * 1000.0 * (double)s) + 0.08 * cos(two_pi_fs * 22500.0 * (double)s);
        double p = (mod < PULSE_LEN) ? (2.2 * ref[mod]) : 0.0;
        tx[2u * s + 0u] = (float)(tone + p);
        tx[2u * s + 1u] = (float)(tone + p);
    }

    // Drop exactly 1,024 frames starting at frame 3.5 * 48000 = 168000
    const size_t drop_at = 168000u;
    const size_t drop_n  = 1024u;
    PulseTracker pt;
    pulse_tracker_init(&pt);

    const size_t chunk = 4096u;
    const size_t win_cap = 96000u;
    double *lr_chunk = (double *)malloc(chunk * 2u * sizeof(double));
    double *mono_win = (double *)calloc(win_cap, sizeof(double));
    size_t win_fill = 0;
    int64_t win_base = 0;

    size_t pos = 0;
    while (pos < total_tx) {
        if (pos == drop_at) { pos += drop_n; continue; }
        size_t take = 1024u;
        if (pos < drop_at && pos + take > drop_at) take = drop_at - pos;
        if (pos + take > total_tx) take = total_tx - pos;
        ring_push_interleaved_f32(r, tx + 2u * pos, take);
        pos += take;

        while (ring_available(r) >= chunk) {
            ring_read_window(r, 0, chunk, lr_chunk, chunk);
            if (win_fill + chunk > win_cap) {
                size_t d = (win_fill + chunk) - win_cap;
                memmove(mono_win, mono_win + d, (win_fill - d) * sizeof(double));
                win_fill -= d;
                win_base += (int64_t)d;
            }
            for (size_t i = 0; i < chunk; i++) mono_win[win_fill + i] = 0.5 * (lr_chunk[2u * i] + lr_chunk[2u * i + 1u]);
            win_fill += chunk;
            pulse_tracker_process_window(&pt, mono_win, win_fill, win_base, chunk);
        }
    }

    int ok = (ring_dropped_frames(r) == 0 && pt.wf_slip_count == 1 && pt.wf_slips[0].delta_samples == -1024);
    printf("[selfcheck] ring_drops=%llu pulses=%u wf_slips=%u detected_delta=%lld -> %s\n",
           (unsigned long long)ring_dropped_frames(r), pt.pulses_seen, pt.wf_slip_count,
           (long long)(pt.wf_slip_count > 0 ? pt.wf_slips[0].delta_samples : 0),
           ok ? "PASS" : "FAIL");
    free(tx); free(lr_chunk); free(mono_win);
    ring_destroy(r);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);

    const char *role = NULL;
    const char *device = NULL;
    double seconds = 720.0;
    uint32_t buf_frames = 0;
    int dsp_load = 1;
    int force_speakers = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--list") == 0) {
            printf("=== macOS CoreAudio HAL Devices ===\n");
            return list_or_find_device(NULL, 0, 1, NULL, NULL, 0);
        } else if (strcmp(argv[i], "--selfcheck") == 0) {
            return run_selfcheck();
        } else if (strcmp(argv[i], "--role") == 0 && i + 1 < argc) {
            role = argv[++i];
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = argv[++i];
        } else if (strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            seconds = atof(argv[++i]);
        } else if (strcmp(argv[i], "--buf-frames") == 0 && i + 1 < argc) {
            buf_frames = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dsp-load") == 0 && i + 1 < argc) {
            dsp_load = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--force-speakers") == 0) {
            force_speakers = 1;
        }
    }

    if (!role || !device) {
        fprintf(stderr, "Usage:\n"
                        "  %s --list\n"
                        "  %s --selfcheck\n"
                        "  %s --role tx --device \"USB-C to 3.5mm\" --seconds 720 [--buf-frames 512]\n"
                        "  %s --role rx --device \"Line IN\" --seconds 720 [--dsp-load 1] [--buf-frames 512]\n",
                argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    if (strcmp(role, "tx") == 0) return run_tx_probe(device, seconds, buf_frames, force_speakers);
    if (strcmp(role, "rx") == 0) return run_rx_probe(device, seconds, buf_frames, dsp_load);
    fprintf(stderr, "Unknown --role '%s' (expected tx or rx)\n", role);
    return 2;
}

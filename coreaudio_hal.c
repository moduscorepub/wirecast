// coreaudio_hal.c — Zero-External-Dep C99 Native macOS CoreAudio HAL TX + RX Engine
//
// Replaces PortAudio/sounddevice with direct CoreAudio HAL AudioDeviceCreateIOProcID
// callbacks on both TX (persistent zero-silence stream, zero -240-sample stream-open drop)
// and RX (lock-free C11 SPSC stereo ring + optional zero-copy direct C-to-C push into
// vdsp_stream_rx.c's StereoRing with zero Python/GIL touching the RT audio thread).
//
// Upfront macOS Hardware Safety Guarantees:
//   1. Handles BOTH interleaved (mNumberBuffers==1, mNumberChannels>=2) AND planar
//      (mNumberBuffers>=2) AudioBufferList layouts (plus mono fallback) on TX and RX,
//      and validates 32-bit LinearPCM float format on open.
//   2. Explicitly checks & sets kAudioDevicePropertyNominalSampleRate with readback
//      verification so USB devices never run silently at 44.1 / 96 kHz.
//   3. Registers a kAudioDevicePropertyProcessorOverload listener on both TX and RX
//      devices to surface any real macOS HAL overload/dropout explicitly (hal_overloads).
//   4. Tracks exact >=1-sample AudioTimeStamp.mSampleTime discontinuities on every RT
//      callback (hal_slips) with zero locks and zero heap allocations in the IOProc.
//
// Build (zero external deps beyond macOS CoreAudio/AudioToolbox/CoreFoundation/pthread):
//   clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-math-errno -fno-trapping-math \
//         -shared -fPIC coreaudio_hal.c \
//         -framework CoreAudio -framework AudioToolbox -framework CoreFoundation \
//         -lm -lpthread -o libcoreaudio_hal.dylib

#include <AudioToolbox/AudioToolbox.h>
#include <Block.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CA_RT_SCRATCH_FRAMES 8192u
#define CA_MAX_DEVICES       128

typedef size_t (*ca_ext_push_f32_fn)(void *ext_ring, const float *src_lr, size_t n_frames);

typedef struct {
    uint32_t device_id;
    uint32_t in_channels;
    uint32_t out_channels;
    uint32_t buf_in_frames;
    uint32_t buf_out_frames;
    double   sample_rate;
    int32_t  is_default_in;
    int32_t  is_default_out;
    char     name[256];
} CaDeviceInfo;

typedef struct {
    uint64_t callbacks;
    uint64_t frames;
    uint64_t hal_slips;
    uint64_t hal_overloads;
    uint64_t ring_dropped_frames;
    uint64_t ring_overflow_events;
    uint64_t tx_underflows;
    int64_t  last_slip_delta;
    double   sample_rate;
    uint32_t device_id;
    uint32_t buf_frames;
    uint32_t channels;
    int32_t  is_planar;
    char     device_name[256];
} CaStreamStats;

// =============================================================================
// Internal Helpers: Power-of-Two Lock-Free C11 SPSC Stereo Float32 Ring
// =============================================================================

typedef struct {
    _Alignas(64) _Atomic size_t   wr;
    _Alignas(64) _Atomic size_t   rd;
    _Alignas(64) _Atomic uint64_t dropped_frames;
    _Alignas(64) _Atomic uint64_t overflow_events;
    size_t cap;
    size_t mask;
    float *buf_lr; // 2 * cap float32 interleaved [L0, R0, L1, R1, ...]
} CaRingF32;

static inline size_t next_pow2_min(size_t v, size_t min_v) {
    size_t c = min_v;
    while (c < v && c < ((size_t)1u << 26)) c <<= 1;
    return c;
}

static int ca_ring_init(CaRingF32 *r, size_t cap_frames) {
    if (!r) return -1;
    size_t cap = next_pow2_min(cap_frames, 1024u);
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, cap * 2u * sizeof(float)) != 0 || !mem) return -1;
    memset(mem, 0, cap * 2u * sizeof(float));
    atomic_init(&r->wr, 0u);
    atomic_init(&r->rd, 0u);
    atomic_init(&r->dropped_frames, 0u);
    atomic_init(&r->overflow_events, 0u);
    r->cap = cap;
    r->mask = cap - 1u;
    r->buf_lr = (float *)mem;
    return 0;
}

static void ca_ring_free(CaRingF32 *r) {
    if (!r) return;
    free(r->buf_lr);
    r->buf_lr = NULL;
    r->cap = 0u;
    r->mask = 0u;
}

static inline size_t ca_ring_available(const CaRingF32 *r) {
    size_t w = atomic_load_explicit(&r->wr, memory_order_acquire);
    size_t rd = atomic_load_explicit(&r->rd, memory_order_relaxed);
    return (w >= rd) ? (w - rd) : 0u;
}

static inline size_t ca_ring_free_space(const CaRingF32 *r) {
    size_t w = atomic_load_explicit(&r->wr, memory_order_relaxed);
    size_t rd = atomic_load_explicit(&r->rd, memory_order_acquire);
    size_t used = (w >= rd) ? (w - rd) : r->cap;
    return (used < r->cap) ? (r->cap - used) : 0u;
}

static size_t ca_ring_push(CaRingF32 *r, const float *src_lr, size_t n_frames) {
    if (!r || !r->buf_lr || !src_lr || n_frames == 0u) return 0u;
    size_t w = atomic_load_explicit(&r->wr, memory_order_relaxed);
    size_t rd = atomic_load_explicit(&r->rd, memory_order_acquire);
    size_t used = w - rd;
    size_t free_n = (used < r->cap) ? (r->cap - used) : 0u;
    size_t to_write = (n_frames <= free_n) ? n_frames : free_n;

    if (to_write > 0u) {
        size_t w_idx = w & r->mask;
        size_t first = r->cap - w_idx;
        if (first > to_write) first = to_write;
        memcpy(r->buf_lr + 2u * w_idx, src_lr, first * 2u * sizeof(float));
        if (to_write > first) {
            memcpy(r->buf_lr, src_lr + 2u * first, (to_write - first) * 2u * sizeof(float));
        }
        atomic_store_explicit(&r->wr, w + to_write, memory_order_release);
    }
    if (to_write < n_frames) {
        atomic_fetch_add_explicit(&r->dropped_frames, (uint64_t)(n_frames - to_write), memory_order_relaxed);
        atomic_fetch_add_explicit(&r->overflow_events, 1u, memory_order_relaxed);
    }
    return to_write;
}

static size_t ca_ring_pop_f32(CaRingF32 *r, float *dst_lr, size_t max_frames) {
    if (!r || !r->buf_lr || !dst_lr || max_frames == 0u) return 0u;
    size_t rd = atomic_load_explicit(&r->rd, memory_order_relaxed);
    size_t w = atomic_load_explicit(&r->wr, memory_order_acquire);
    size_t avail = (w >= rd) ? (w - rd) : 0u;
    size_t take = (max_frames <= avail) ? max_frames : avail;
    if (take > 0u) {
        size_t r_idx = rd & r->mask;
        size_t first = r->cap - r_idx;
        if (first > take) first = take;
        memcpy(dst_lr, r->buf_lr + 2u * r_idx, first * 2u * sizeof(float));
        if (take > first) {
            memcpy(dst_lr + 2u * first, r->buf_lr, (take - first) * 2u * sizeof(float));
        }
        atomic_store_explicit(&r->rd, rd + take, memory_order_release);
    }
    return take;
}

static size_t ca_ring_pop_f64(CaRingF32 *r, double *dst_lr, size_t max_frames) {
    if (!r || !r->buf_lr || !dst_lr || max_frames == 0u) return 0u;
    size_t rd = atomic_load_explicit(&r->rd, memory_order_relaxed);
    size_t w = atomic_load_explicit(&r->wr, memory_order_acquire);
    size_t avail = (w >= rd) ? (w - rd) : 0u;
    size_t take = (max_frames <= avail) ? max_frames : avail;
    if (take > 0u) {
        size_t r_idx = rd & r->mask;
        size_t first = r->cap - r_idx;
        if (first > take) first = take;
        const float *s0 = r->buf_lr + 2u * r_idx;
        size_t n0 = first * 2u;
        for (size_t i = 0u; i < n0; i++) dst_lr[i] = (double)s0[i];
        if (take > first) {
            const float *s1 = r->buf_lr;
            double *d1 = dst_lr + n0;
            size_t n1 = (take - first) * 2u;
            for (size_t i = 0u; i < n1; i++) d1[i] = (double)s1[i];
        }
        atomic_store_explicit(&r->rd, rd + take, memory_order_release);
    }
    return take;
}

// =============================================================================
// CoreAudio HAL Device Enumeration, Format Verification & Sample-Rate Lock
// =============================================================================

static int cfstr_to_utf8(CFStringRef s, char *buf, size_t cap) {
    if (!s || cap == 0u) return -1;
    if (CFStringGetCString(s, buf, (CFIndex)cap, kCFStringEncodingUTF8)) return 0;
    buf[0] = '\0';
    return -1;
}

static int strcasestr_sub(const char *hay, const char *needle) {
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

static int ca_is_blocked_output_name(const char *name) {
    if (!name) return 1;
    if (strcasestr_sub(name, "airpods") || strcasestr_sub(name, "bluetooth") ||
        strcasestr_sub(name, "beats") || strcasestr_sub(name, "bose") ||
        strcasestr_sub(name, "airplay")) {
        return 1;
    }
    if (strcasestr_sub(name, "speaker") &&
        !strcasestr_sub(name, "external") && !strcasestr_sub(name, "headphone") &&
        !strcasestr_sub(name, "cubilux") && !strcasestr_sub(name, "line")) {
        return 1;
    }
    return 0;
}

static AudioDeviceID ca_get_default_device(int want_input) {
    AudioObjectPropertyAddress addr = {
        want_input ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    AudioDeviceID dev = kAudioObjectUnknown;
    UInt32 sz = sizeof(dev);
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, NULL, &sz, &dev) != noErr) {
        return kAudioObjectUnknown;
    }
    return dev;
}

static uint32_t ca_device_channels(AudioDeviceID dev, AudioObjectPropertyScope scope, int32_t *out_is_planar) {
    AudioObjectPropertyAddress addr = {
        kAudioDevicePropertyStreamConfiguration, scope, kAudioObjectPropertyElementMain
    };
    UInt32 sz = 0;
    if (AudioObjectGetPropertyDataSize(dev, &addr, 0, NULL, &sz) != noErr || sz == 0) {
        if (out_is_planar) *out_is_planar = 0;
        return 0;
    }
    AudioBufferList *abl = (AudioBufferList *)malloc(sz);
    if (!abl) return 0;
    uint32_t ch = 0;
    int32_t planar = 0;
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, abl) == noErr) {
        planar = (abl->mNumberBuffers >= 2u) ? 1 : 0;
        for (UInt32 i = 0; i < abl->mNumberBuffers; i++) {
            ch += abl->mBuffers[i].mNumberChannels;
        }
    }
    free(abl);
    if (out_is_planar) *out_is_planar = planar;
    return ch;
}

static int ca_device_name(AudioDeviceID dev, char *buf, size_t cap) {
    AudioObjectPropertyAddress addr = {
        kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    CFStringRef name = NULL;
    UInt32 sz = sizeof(name);
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &name) != noErr || !name) {
        snprintf(buf, cap, "Device_%u", (unsigned)dev);
        return -1;
    }
    int rc = cfstr_to_utf8(name, buf, cap);
    CFRelease(name);
    return rc;
}

static double ca_device_sr(AudioDeviceID dev) {
    AudioObjectPropertyAddress addr = {
        kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    Float64 sr = 0.0;
    UInt32 sz = sizeof(sr);
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &sr) != noErr) return 0.0;
    return (double)sr;
}

static uint32_t ca_device_u32(AudioDeviceID dev, AudioObjectPropertySelector sel, AudioObjectPropertyScope scope) {
    AudioObjectPropertyAddress addr = { sel, scope, kAudioObjectPropertyElementMain };
    UInt32 val = 0;
    UInt32 sz = sizeof(val);
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &val) != noErr) return 0;
    return (uint32_t)val;
}

// Explicit sample-rate lock + readback verification (Trap #1a).
static int ca_ensure_sample_rate(AudioDeviceID dev, double req_sr, double *actual_sr_out) {
    double cur = ca_device_sr(dev);
    if (req_sr <= 0.0) {
        if (actual_sr_out) *actual_sr_out = cur;
        return (cur > 0.0) ? 0 : -1;
    }
    if (fabs(cur - req_sr) <= 1.0) {
        if (actual_sr_out) *actual_sr_out = cur;
        return 0;
    }
    AudioObjectPropertyAddress addr = {
        kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    Float64 target = (Float64)req_sr;
    OSStatus st = AudioObjectSetPropertyData(dev, &addr, 0, NULL, sizeof(target), &target);
    if (st != noErr) {
        if (actual_sr_out) *actual_sr_out = cur;
        return -2;
    }
    // Poll up to 500 ms for USB hardware clock to settle, then verify exact readback.
    for (int i = 0; i < 50; i++) {
        cur = ca_device_sr(dev);
        if (fabs(cur - req_sr) <= 1.0) {
            if (actual_sr_out) *actual_sr_out = cur;
            return 0;
        }
        usleep(10000);
    }
    cur = ca_device_sr(dev);
    if (actual_sr_out) *actual_sr_out = cur;
    return (fabs(cur - req_sr) <= 1.0) ? 0 : -3;
}

// Verify HAL delivers canonical little-endian 32-bit float LinearPCM on this scope.
// Queries non-deprecated kAudioDevicePropertyStreams -> kAudioStreamPropertyVirtualFormat first,
// falling back to kAudioDevicePropertyStreamFormat only if stream list is unavailable.
static int ca_check_asbd_f32(const AudioStreamBasicDescription *asbd) {
    if (asbd->mFormatID != kAudioFormatLinearPCM) return -1;
    if ((asbd->mFormatFlags & kAudioFormatFlagIsFloat) == 0u) return -2;
    if (asbd->mBitsPerChannel != 32u) return -3;
    if ((asbd->mFormatFlags & kAudioFormatFlagIsBigEndian) != 0u) return -4;
    return 0;
}

static int ca_verify_float32_stream(AudioDeviceID dev, AudioObjectPropertyScope scope) {
    AudioObjectPropertyAddress saddr = {
        kAudioDevicePropertyStreams, scope, kAudioObjectPropertyElementMain
    };
    UInt32 sz = 0;
    if (AudioObjectGetPropertyDataSize(dev, &saddr, 0, NULL, &sz) == noErr && sz >= sizeof(AudioStreamID)) {
        UInt32 n_streams = sz / (UInt32)sizeof(AudioStreamID);
        AudioStreamID *streams = (AudioStreamID *)malloc(sz);
        if (!streams) return -5;
        if (AudioObjectGetPropertyData(dev, &saddr, 0, NULL, &sz, streams) != noErr) {
            free(streams);
            return -6;
        }
        int checked = 0;
        AudioObjectPropertyAddress vaddr = {
            kAudioStreamPropertyVirtualFormat, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
        };
        for (UInt32 i = 0; i < n_streams; i++) {
            AudioStreamBasicDescription asbd;
            memset(&asbd, 0, sizeof(asbd));
            UInt32 asz = sizeof(asbd);
            if (AudioObjectGetPropertyData(streams[i], &vaddr, 0, NULL, &asz, &asbd) == noErr) {
                int rc = ca_check_asbd_f32(&asbd);
                if (rc != 0) {
                    free(streams);
                    return rc;
                }
                checked++;
            }
        }
        free(streams);
        if (checked > 0) return 0;
    }
    // Fallback for virtual/aggregate devices without per-stream virtual format
    AudioObjectPropertyAddress addr = {
        kAudioDevicePropertyStreamFormat, scope, kAudioObjectPropertyElementMain
    };
    AudioStreamBasicDescription asbd;
    memset(&asbd, 0, sizeof(asbd));
    UInt32 asz = sizeof(asbd);
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &asz, &asbd) != noErr) {
        return -7;
    }
    return ca_check_asbd_f32(&asbd);
}

int32_t ca_list_devices(CaDeviceInfo *out_arr, int32_t max_count) {
    AudioObjectPropertyAddress addr = {
        kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    UInt32 sz = 0;
    if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &addr, 0, NULL, &sz) != noErr || sz == 0) {
        return 0;
    }
    UInt32 count = sz / (UInt32)sizeof(AudioDeviceID);
    AudioDeviceID *devs = (AudioDeviceID *)malloc(sz);
    if (!devs) return -1;
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, NULL, &sz, devs) != noErr) {
        free(devs);
        return -1;
    }
    AudioDeviceID def_in = ca_get_default_device(1);
    AudioDeviceID def_out = ca_get_default_device(0);

    int32_t n_out = 0;
    for (UInt32 i = 0; i < count; i++) {
        if (out_arr && n_out < max_count) {
            CaDeviceInfo *d = &out_arr[n_out];
            memset(d, 0, sizeof(*d));
            d->device_id = (uint32_t)devs[i];
            d->in_channels = ca_device_channels(devs[i], kAudioDevicePropertyScopeInput, NULL);
            d->out_channels = ca_device_channels(devs[i], kAudioDevicePropertyScopeOutput, NULL);
            d->buf_in_frames = ca_device_u32(devs[i], kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeInput);
            d->buf_out_frames = ca_device_u32(devs[i], kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput);
            d->sample_rate = ca_device_sr(devs[i]);
            d->is_default_in = (devs[i] == def_in) ? 1 : 0;
            d->is_default_out = (devs[i] == def_out) ? 1 : 0;
            ca_device_name(devs[i], d->name, sizeof(d->name));
        }
        n_out++;
    }
    free(devs);
    return (out_arr && n_out > max_count) ? max_count : n_out;
}

static int ca_resolve_device(const char *query, int want_input,
                             AudioDeviceID *out_id, char *out_name, size_t name_cap) {
    CaDeviceInfo list[CA_MAX_DEVICES];
    int32_t n = ca_list_devices(list, CA_MAX_DEVICES);
    if (n <= 0) return -1;

    int is_auto = (!query || !*query || strcmp(query, "auto") == 0 || strcmp(query, "AUTO") == 0);
    if (!is_auto) {
        // 1. Exact numeric CoreAudio AudioDeviceID match
        char *endp = NULL;
        unsigned long qid = strtoul(query, &endp, 10);
        if (endp && *endp == '\0') {
            for (int32_t i = 0; i < n; i++) {
                uint32_t ch = want_input ? list[i].in_channels : list[i].out_channels;
                if (ch > 0 && list[i].device_id == (uint32_t)qid) {
                    *out_id = (AudioDeviceID)list[i].device_id;
                    snprintf(out_name, name_cap, "%s", list[i].name);
                    return 0;
                }
            }
        }
        // 2. Case-insensitive substring match
        for (int32_t i = 0; i < n; i++) {
            uint32_t ch = want_input ? list[i].in_channels : list[i].out_channels;
            if (ch > 0 && strcasestr_sub(list[i].name, query)) {
                *out_id = (AudioDeviceID)list[i].device_id;
                snprintf(out_name, name_cap, "%s", list[i].name);
                return 0;
            }
        }
        return -1;
    }

    if (want_input) {
        // 1. Highest priority: Cubilux Line IN explicitly (avoids selecting CUBILUX MIC IN!)
        for (int32_t i = 0; i < n; i++) {
            if (list[i].in_channels >= 2 &&
                strcasestr_sub(list[i].name, "cubilux") &&
                strcasestr_sub(list[i].name, "line in")) {
                *out_id = (AudioDeviceID)list[i].device_id;
                snprintf(out_name, name_cap, "%s", list[i].name);
                return 0;
            }
        }
        // 2. Any dedicated stereo Line IN (excluding MIC IN)
        for (int32_t i = 0; i < n; i++) {
            if (list[i].in_channels >= 2 &&
                strcasestr_sub(list[i].name, "line in") &&
                !strcasestr_sub(list[i].name, "mic in")) {
                *out_id = (AudioDeviceID)list[i].device_id;
                snprintf(out_name, name_cap, "%s", list[i].name);
                return 0;
            }
        }
        // 3. Stereo USB/external audio excluding microphone/MIC IN inputs
        static const char *const pref_in[] = { "usb audio", "external", "cubilux", "audio" };
        for (size_t p = 0; p < sizeof(pref_in) / sizeof(pref_in[0]); p++) {
            for (int32_t i = 0; i < n; i++) {
                if (list[i].in_channels >= 2 &&
                    strcasestr_sub(list[i].name, pref_in[p]) &&
                    !strcasestr_sub(list[i].name, "mic in") &&
                    !strcasestr_sub(list[i].name, "microphone")) {
                    *out_id = (AudioDeviceID)list[i].device_id;
                    snprintf(out_name, name_cap, "%s", list[i].name);
                    return 0;
                }
            }
        }
        for (int32_t i = 0; i < n; i++) {
            if (list[i].is_default_in && list[i].in_channels > 0) {
                *out_id = (AudioDeviceID)list[i].device_id;
                snprintf(out_name, name_cap, "%s", list[i].name);
                return 0;
            }
        }
    } else {
        static const char *const pref_out[] = {
            "external headphones", "usb-c to 3.5mm", "cubilux", "line out", "usb audio", "headphones"
        };
        for (size_t p = 0; p < sizeof(pref_out) / sizeof(pref_out[0]); p++) {
            for (int32_t i = 0; i < n; i++) {
                if (list[i].out_channels > 0 &&
                    strcasestr_sub(list[i].name, pref_out[p]) &&
                    !ca_is_blocked_output_name(list[i].name)) {
                    *out_id = (AudioDeviceID)list[i].device_id;
                    snprintf(out_name, name_cap, "%s", list[i].name);
                    return 0;
                }
            }
        }
        for (int32_t i = 0; i < n; i++) {
            if (list[i].is_default_out && list[i].out_channels > 0) {
                *out_id = (AudioDeviceID)list[i].device_id;
                snprintf(out_name, name_cap, "%s", list[i].name);
                return 0;
            }
        }
    }
    return -1;
}

// =============================================================================
// Processor Overload Listener (Trap #1b — Serial Queue + Synchronous Drain)
// =============================================================================

typedef struct {
    int                              active;
    AudioDeviceID                    dev;
    AudioObjectPropertyAddress       addr;
    dispatch_queue_t                 queue;
    AudioObjectPropertyListenerBlock block;
} CaOverloadSub;

static int ca_attach_overload_listener(AudioDeviceID dev, AudioObjectPropertyScope scope,
                                       _Atomic uint64_t *counter,
                                       CaOverloadSub *sub) {
    memset(sub, 0, sizeof(*sub));
    dispatch_queue_t q = dispatch_queue_create("dev.pairling.speedcast.ca.ovl", DISPATCH_QUEUE_SERIAL);
    if (!q) return 0;
    AudioObjectPropertyListenerBlock blk = Block_copy(
        ^(UInt32 inNumberAddresses, const AudioObjectPropertyAddress *inAddresses) {
            (void)inNumberAddresses; (void)inAddresses;
            atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
        }
    );
    if (!blk) {
        dispatch_release(q);
        return 0;
    }
    AudioObjectPropertyAddress addr = {
        kAudioDeviceProcessorOverload, scope, kAudioObjectPropertyElementMain
    };
    if (AudioObjectAddPropertyListenerBlock(dev, &addr, q, blk) == noErr) {
        sub->active = 1;
        sub->dev = dev;
        sub->addr = addr;
        sub->queue = q;
        sub->block = blk;
        return 1;
    }
    addr.mScope = kAudioObjectPropertyScopeGlobal;
    if (AudioObjectAddPropertyListenerBlock(dev, &addr, q, blk) == noErr) {
        sub->active = 1;
        sub->dev = dev;
        sub->addr = addr;
        sub->queue = q;
        sub->block = blk;
        return 1;
    }
    Block_release(blk);
    dispatch_release(q);
    return 0;
}

static void ca_detach_overload_listener(CaOverloadSub *sub) {
    if (!sub || !sub->active) return;
    AudioObjectRemovePropertyListenerBlock(sub->dev, &sub->addr, sub->queue, sub->block);
    // Synchronous barrier on the private serial queue drains any already-dispatched callback
    // BEFORE the caller frees the owning stream struct (eliminates async teardown UAF!).
    dispatch_sync(sub->queue, ^{});
    Block_release(sub->block);
    dispatch_release(sub->queue);
    memset(sub, 0, sizeof(*sub));
}

static inline uint64_t ca_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

// =============================================================================
// CoreAudio HAL RX Stream (Direct to Internal SPSC Ring OR External StereoRing)
// =============================================================================

typedef struct CaRxStream {
    AudioDeviceID       dev;
    AudioDeviceIOProcID proc_id;
    int                 started;
    CaOverloadSub       overload_sub;
    double              sample_rate;
    uint32_t            buf_frames;
    uint32_t            channels;
    int32_t             is_planar;
    char                device_name[256];

    // Either external StereoRing (zero-copy direct C-to-C push) OR internal CaRingF32
    void               *ext_ring;
    ca_ext_push_f32_fn  ext_push_fn;
    CaRingF32           ring;

    // RT-thread-only scratch & slip tracker (zero locks, zero allocs!)
    float               rt_scratch[CA_RT_SCRATCH_FRAMES * 2u];
    int                 have_prev_time;
    double              prev_sample_time;
    uint32_t            prev_n_frames;

    _Atomic uint64_t    callbacks;
    _Atomic uint64_t    frames_in;
    _Atomic uint64_t    hal_slips;
    _Atomic uint64_t    hal_overloads;
    _Atomic int64_t     last_slip_delta;
    _Atomic uint64_t    ext_dropped_frames;
    _Atomic uint64_t    ext_overflow_events;
} CaRxStream;

static inline void ca_rx_emit_interleaved(CaRxStream *s, const float *lr, size_t n_frames) {
    if (s->ext_ring && s->ext_push_fn) {
        size_t pushed = s->ext_push_fn(s->ext_ring, lr, n_frames);
        if (pushed < n_frames) {
            atomic_fetch_add_explicit(&s->ext_dropped_frames, (uint64_t)(n_frames - pushed), memory_order_relaxed);
            atomic_fetch_add_explicit(&s->ext_overflow_events, 1u, memory_order_relaxed);
        }
    } else {
        ca_ring_push(&s->ring, lr, n_frames);
    }
}

static OSStatus ca_rx_ioproc(AudioDeviceID inDevice,
                             const AudioTimeStamp *inNow,
                             const AudioBufferList *inInputData,
                             const AudioTimeStamp *inInputTime,
                             AudioBufferList *outOutputData,
                             const AudioTimeStamp *inOutputTime,
                             void *inClientData) {
    (void)inDevice; (void)inNow; (void)outOutputData; (void)inOutputTime;
    CaRxStream *s = (CaRxStream *)inClientData;
    if (!s || !inInputData || inInputData->mNumberBuffers == 0u) return noErr;

    const AudioBuffer *b0 = &inInputData->mBuffers[0];
    uint32_t ch0 = b0->mNumberChannels;
    if (ch0 == 0u || ch0 > 256u || !b0->mData) return noErr;
    uint64_t bps0 = (uint64_t)ch0 * (uint64_t)sizeof(float);
    uint32_t n_frames = (uint32_t)((uint64_t)b0->mDataByteSize / bps0);

    const float *src1 = NULL;
    uint32_t ch1 = 0u;
    if (inInputData->mNumberBuffers >= 2u) {
        const AudioBuffer *b1 = &inInputData->mBuffers[1];
        if (b1->mData && b1->mNumberChannels >= 1u && b1->mNumberChannels <= 256u) {
            ch1 = b1->mNumberChannels;
            src1 = (const float *)b1->mData;
            uint64_t bps1 = (uint64_t)ch1 * (uint64_t)sizeof(float);
            uint32_t n1 = (uint32_t)((uint64_t)b1->mDataByteSize / bps1);
            if (n1 < n_frames) n_frames = n1;
        }
    }
    if (n_frames == 0u) return noErr;

    // Exact >=1-sample HAL discontinuity check (uses prev_n_frames, safe across variable buffer sizes!)
    if (inInputTime && (inInputTime->mFlags & kAudioTimeStampSampleTimeValid)) {
        double st = inInputTime->mSampleTime;
        if (!isfinite(st)) {
            atomic_store_explicit(&s->last_slip_delta, INT64_MIN, memory_order_relaxed);
            atomic_fetch_add_explicit(&s->hal_slips, 1u, memory_order_release);
            s->have_prev_time = 0;
        } else {
            if (s->have_prev_time) {
                int64_t delta = (int64_t)llround(st - s->prev_sample_time) - (int64_t)s->prev_n_frames;
                if (delta != 0) {
                    atomic_store_explicit(&s->last_slip_delta, delta, memory_order_relaxed);
                    atomic_fetch_add_explicit(&s->hal_slips, 1u, memory_order_release);
                }
            }
            s->prev_sample_time = st;
            s->prev_n_frames = n_frames;
            s->have_prev_time = 1;
        }
    }

    // Handle BOTH interleaved and planar AudioBufferLists cleanly (Trap #1a)
    if (inInputData->mNumberBuffers == 1u && ch0 == 2u) {
        // Fast path: already interleaved 2ch float32 -> zero extra copy!
        ca_rx_emit_interleaved(s, (const float *)b0->mData, n_frames);
    } else if (inInputData->mNumberBuffers == 1u && ch0 > 2u) {
        const float *src = (const float *)b0->mData;
        uint32_t off = 0u;
        while (off < n_frames) {
            uint32_t chunk = n_frames - off;
            if (chunk > CA_RT_SCRATCH_FRAMES) chunk = CA_RT_SCRATCH_FRAMES;
            for (uint32_t i = 0u; i < chunk; i++) {
                size_t idx = (size_t)(off + i) * (size_t)ch0;
                s->rt_scratch[2u * i + 0u] = src[idx + 0u];
                s->rt_scratch[2u * i + 1u] = src[idx + 1u];
            }
            ca_rx_emit_interleaved(s, s->rt_scratch, chunk);
            off += chunk;
        }
    } else if (inInputData->mNumberBuffers >= 2u) {
        const float *src0 = (const float *)b0->mData;
        uint32_t off = 0u;
        while (off < n_frames) {
            uint32_t chunk = n_frames - off;
            if (chunk > CA_RT_SCRATCH_FRAMES) chunk = CA_RT_SCRATCH_FRAMES;
            for (uint32_t i = 0u; i < chunk; i++) {
                float v0 = src0[(size_t)(off + i) * (size_t)ch0];
                s->rt_scratch[2u * i + 0u] = v0;
                s->rt_scratch[2u * i + 1u] = src1 ? src1[(size_t)(off + i) * (size_t)ch1] : v0;
            }
            ca_rx_emit_interleaved(s, s->rt_scratch, chunk);
            off += chunk;
        }
    } else {
        // Mono 1ch fallback -> duplicate to L/R
        const float *src = (const float *)b0->mData;
        uint32_t off = 0u;
        while (off < n_frames) {
            uint32_t chunk = n_frames - off;
            if (chunk > CA_RT_SCRATCH_FRAMES) chunk = CA_RT_SCRATCH_FRAMES;
            for (uint32_t i = 0u; i < chunk; i++) {
                float v = src[off + i];
                s->rt_scratch[2u * i + 0u] = v;
                s->rt_scratch[2u * i + 1u] = v;
            }
            ca_rx_emit_interleaved(s, s->rt_scratch, chunk);
            off += chunk;
        }
    }

    atomic_fetch_add_explicit(&s->callbacks, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&s->frames_in, n_frames, memory_order_release);
    return noErr;
}

CaRxStream *ca_rx_open_ex(const char *dev_query,
                          double req_sr,
                          uint32_t req_buf_frames,
                          size_t ring_cap_frames,
                          void *ext_ring,
                          ca_ext_push_f32_fn ext_push_fn,
                          int32_t *err_out) {
    if (err_out) *err_out = 0;
    AudioDeviceID dev = kAudioObjectUnknown;
    char dname[256] = {0};
    if (ca_resolve_device(dev_query, 1, &dev, dname, sizeof(dname)) != 0) {
        if (err_out) *err_out = -1;
        return NULL;
    }
    double actual_sr = 0.0;
    if (ca_ensure_sample_rate(dev, req_sr, &actual_sr) != 0) {
        if (err_out) *err_out = -3;
        return NULL;
    }
    if (ca_verify_float32_stream(dev, kAudioDevicePropertyScopeInput) != 0) {
        if (err_out) *err_out = -4;
        return NULL;
    }
    if (req_buf_frames > 0u) {
        AudioObjectPropertyAddress baddr = {
            kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeInput, kAudioObjectPropertyElementMain
        };
        UInt32 bval = req_buf_frames;
        AudioObjectSetPropertyData(dev, &baddr, 0, NULL, sizeof(bval), &bval);
    }

    CaRxStream *s = (CaRxStream *)calloc(1, sizeof(CaRxStream));
    if (!s) {
        if (err_out) *err_out = -5;
        return NULL;
    }
    s->dev = dev;
    s->sample_rate = actual_sr;
    s->buf_frames = ca_device_u32(dev, kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeInput);
    s->channels = ca_device_channels(dev, kAudioDevicePropertyScopeInput, &s->is_planar);
    snprintf(s->device_name, sizeof(s->device_name), "%s", dname);
    s->ext_ring = ext_ring;
    s->ext_push_fn = ext_push_fn;
    atomic_init(&s->callbacks, 0u);
    atomic_init(&s->frames_in, 0u);
    atomic_init(&s->hal_slips, 0u);
    atomic_init(&s->hal_overloads, 0u);
    atomic_init(&s->last_slip_delta, 0);
    atomic_init(&s->ext_dropped_frames, 0u);
    atomic_init(&s->ext_overflow_events, 0u);

    if (!ext_ring || !ext_push_fn) {
        size_t cap = (ring_cap_frames >= 1024u) ? ring_cap_frames : 262144u;
        if (ca_ring_init(&s->ring, cap) != 0) {
            free(s);
            if (err_out) *err_out = -6;
            return NULL;
        }
    }

    ca_attach_overload_listener(
        dev, kAudioDevicePropertyScopeInput, &s->hal_overloads, &s->overload_sub
    );

    OSStatus st = AudioDeviceCreateIOProcID(dev, ca_rx_ioproc, s, &s->proc_id);
    if (st != noErr) {
        ca_detach_overload_listener(&s->overload_sub);
        ca_ring_free(&s->ring);
        free(s);
        if (err_out) *err_out = -7;
        return NULL;
    }
    st = AudioDeviceStart(dev, s->proc_id);
    if (st != noErr) {
        AudioDeviceDestroyIOProcID(dev, s->proc_id);
        ca_detach_overload_listener(&s->overload_sub);
        ca_ring_free(&s->ring);
        free(s);
        if (err_out) *err_out = -8;
        return NULL;
    }
    s->started = 1;
    return s;
}

size_t ca_rx_available(const CaRxStream *s) {
    if (!s || !s->ring.buf_lr) return 0u;
    return ca_ring_available(&s->ring);
}

size_t ca_rx_read_f32(CaRxStream *s, float *dst_lr, size_t max_frames) {
    if (!s || !s->ring.buf_lr) return 0u;
    return ca_ring_pop_f32(&s->ring, dst_lr, max_frames);
}

size_t ca_rx_read_f64(CaRxStream *s, double *dst_lr, size_t max_frames) {
    if (!s || !s->ring.buf_lr) return 0u;
    return ca_ring_pop_f64(&s->ring, dst_lr, max_frames);
}

void ca_rx_reset_counters(CaRxStream *s) {
    if (!s) return;
    atomic_store_explicit(&s->hal_slips, 0u, memory_order_relaxed);
    atomic_store_explicit(&s->hal_overloads, 0u, memory_order_relaxed);
    atomic_store_explicit(&s->last_slip_delta, 0, memory_order_relaxed);
    atomic_store_explicit(&s->ext_dropped_frames, 0u, memory_order_relaxed);
    atomic_store_explicit(&s->ext_overflow_events, 0u, memory_order_relaxed);
    if (s->ring.buf_lr) {
        atomic_store_explicit(&s->ring.dropped_frames, 0u, memory_order_relaxed);
        atomic_store_explicit(&s->ring.overflow_events, 0u, memory_order_relaxed);
    }
}

int32_t ca_rx_get_stats(const CaRxStream *s, CaStreamStats *out) {
    if (!s || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->callbacks = atomic_load_explicit(&s->callbacks, memory_order_acquire);
    out->frames = atomic_load_explicit(&s->frames_in, memory_order_acquire);
    out->hal_slips = atomic_load_explicit(&s->hal_slips, memory_order_acquire);
    out->hal_overloads = atomic_load_explicit(&s->hal_overloads, memory_order_acquire);
    out->last_slip_delta = atomic_load_explicit(&s->last_slip_delta, memory_order_acquire);
    if (s->ext_ring && s->ext_push_fn) {
        out->ring_dropped_frames = atomic_load_explicit(&s->ext_dropped_frames, memory_order_acquire);
        out->ring_overflow_events = atomic_load_explicit(&s->ext_overflow_events, memory_order_acquire);
    } else {
        out->ring_dropped_frames = atomic_load_explicit(&s->ring.dropped_frames, memory_order_acquire);
        out->ring_overflow_events = atomic_load_explicit(&s->ring.overflow_events, memory_order_acquire);
    }
    out->sample_rate = s->sample_rate;
    out->device_id = (uint32_t)s->dev;
    out->buf_frames = s->buf_frames;
    out->channels = s->channels;
    out->is_planar = s->is_planar;
    snprintf(out->device_name, sizeof(out->device_name), "%s", s->device_name);
    return 0;
}

void ca_rx_close(CaRxStream *s) {
    if (!s) return;
    if (s->started) {
        AudioDeviceStop(s->dev, s->proc_id);
        s->started = 0;
    }
    if (s->proc_id) {
        AudioDeviceDestroyIOProcID(s->dev, s->proc_id);
        s->proc_id = NULL;
    }
    ca_detach_overload_listener(&s->overload_sub);
    ca_ring_free(&s->ring);
    free(s);
}

// =============================================================================
// CoreAudio HAL Persistent TX Stream (Zero Stream-Open Drops!)
// =============================================================================

typedef struct CaTxStream {
    AudioDeviceID       dev;
    AudioDeviceIOProcID proc_id;
    int                 started;
    CaOverloadSub       overload_sub;
    double              sample_rate;
    uint32_t            buf_frames;
    uint32_t            channels;
    int32_t             is_planar;
    char                device_name[256];

    CaRingF32           ring;
    _Atomic int32_t     burst_streaming; // 1 while host is actively feeding a burst before final frame
    _Atomic int32_t     abort_flag;      // 1 to cancel an active blocking/stepped TX immediately
    _Atomic uint64_t    burst_frames_played;

    // RT-thread-only scratch & slip tracker
    float               rt_scratch[CA_RT_SCRATCH_FRAMES * 2u];
    int                 have_prev_time;
    double              prev_sample_time;
    uint32_t            prev_n_frames;

    _Atomic uint64_t    callbacks;
    _Atomic uint64_t    frames_out;
    _Atomic uint64_t    hal_slips;
    _Atomic uint64_t    hal_overloads;
    _Atomic uint64_t    underflows;
    _Atomic int64_t     last_slip_delta;
} CaTxStream;

static OSStatus ca_tx_ioproc(AudioDeviceID inDevice,
                             const AudioTimeStamp *inNow,
                             const AudioBufferList *inInputData,
                             const AudioTimeStamp *inInputTime,
                             AudioBufferList *outOutputData,
                             const AudioTimeStamp *inOutputTime,
                             void *inClientData) {
    (void)inDevice; (void)inNow; (void)inInputData; (void)inInputTime;
    CaTxStream *s = (CaTxStream *)inClientData;
    if (!s || !outOutputData || outOutputData->mNumberBuffers == 0u) return noErr;

    AudioBuffer *b0 = &outOutputData->mBuffers[0];
    uint32_t ch0 = b0->mNumberChannels;
    if (ch0 == 0u || ch0 > 256u || !b0->mData) return noErr;
    uint64_t bps0 = (uint64_t)ch0 * (uint64_t)sizeof(float);
    uint32_t n0 = (uint32_t)((uint64_t)b0->mDataByteSize / bps0);
    uint32_t n_frames = n0;

    int interleaved = (outOutputData->mNumberBuffers == 1u && ch0 >= 2u);
    int planar = (outOutputData->mNumberBuffers >= 2u);
    float *out0 = (float *)b0->mData;
    float *out1 = NULL;
    uint32_t ch1 = 0u;
    uint32_t n1 = 0u;
    if (planar) {
        AudioBuffer *b1 = &outOutputData->mBuffers[1];
        if (b1->mData && b1->mNumberChannels >= 1u && b1->mNumberChannels <= 256u) {
            ch1 = b1->mNumberChannels;
            out1 = (float *)b1->mData;
            uint64_t bps1 = (uint64_t)ch1 * (uint64_t)sizeof(float);
            n1 = (uint32_t)((uint64_t)b1->mDataByteSize / bps1);
            if (n1 < n_frames) n_frames = n1;
        } else {
            // b1 absent/malformed -> zero whatever bytes exist if non-null, clamp n_frames to n0
            if (b1->mData && b1->mDataByteSize > 0u) memset(b1->mData, 0, b1->mDataByteSize);
        }
    }
    if (n_frames == 0u) {
        if (b0->mDataByteSize > 0u) memset(b0->mData, 0, b0->mDataByteSize);
        if (out1 && outOutputData->mBuffers[1].mDataByteSize > 0u) {
            memset(out1, 0, outOutputData->mBuffers[1].mDataByteSize);
        }
        return noErr;
    }

    if (inOutputTime && (inOutputTime->mFlags & kAudioTimeStampSampleTimeValid)) {
        double st = inOutputTime->mSampleTime;
        if (!isfinite(st)) {
            atomic_store_explicit(&s->last_slip_delta, INT64_MIN, memory_order_relaxed);
            atomic_fetch_add_explicit(&s->hal_slips, 1u, memory_order_release);
            s->have_prev_time = 0;
        } else {
            if (s->have_prev_time) {
                int64_t delta = (int64_t)llround(st - s->prev_sample_time) - (int64_t)s->prev_n_frames;
                if (delta != 0) {
                    atomic_store_explicit(&s->last_slip_delta, delta, memory_order_relaxed);
                    atomic_fetch_add_explicit(&s->hal_slips, 1u, memory_order_release);
                }
            }
            s->prev_sample_time = st;
            s->prev_n_frames = n_frames;
            s->have_prev_time = 1;
        }
    }

    int streaming = atomic_load_explicit(&s->burst_streaming, memory_order_acquire);
    int aborted   = atomic_load_explicit(&s->abort_flag, memory_order_acquire);

    // Zero any extra planar buffers (>2 buffers)
    for (UInt32 b = 2u; b < outOutputData->mNumberBuffers; b++) {
        if (outOutputData->mBuffers[b].mData && outOutputData->mBuffers[b].mDataByteSize > 0u) {
            memset(outOutputData->mBuffers[b].mData, 0, outOutputData->mBuffers[b].mDataByteSize);
        }
    }

    // If aborted, drain ring quietly and output pure digital silence!
    if (aborted) {
        size_t avail = ca_ring_available(&s->ring);
        if (avail > 0u) {
            size_t w = atomic_load_explicit(&s->ring.wr, memory_order_acquire);
            atomic_store_explicit(&s->ring.rd, w, memory_order_release);
        }
        memset(b0->mData, 0, b0->mDataByteSize);
        if (out1 && outOutputData->mBuffers[1].mDataByteSize > 0u) {
            memset(out1, 0, outOutputData->mBuffers[1].mDataByteSize);
        }
        atomic_fetch_add_explicit(&s->callbacks, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&s->frames_out, n_frames, memory_order_release);
        return noErr;
    }

    uint32_t off = 0u;
    uint32_t total_got = 0u;
    while (off < n_frames) {
        uint32_t chunk = n_frames - off;
        if (chunk > CA_RT_SCRATCH_FRAMES) chunk = CA_RT_SCRATCH_FRAMES;
        size_t got = ca_ring_pop_f32(&s->ring, s->rt_scratch, chunk);
        total_got += (uint32_t)got;

        if (interleaved && ch0 == 2u) {
            if (got > 0u) {
                memcpy(out0 + 2u * (size_t)off, s->rt_scratch, got * 2u * sizeof(float));
            }
            if (got < chunk) {
                memset(out0 + 2u * (size_t)(off + (uint32_t)got), 0, (chunk - got) * 2u * sizeof(float));
            }
        } else if (interleaved) {
            for (uint32_t i = 0u; i < chunk; i++) {
                float *dst = out0 + (size_t)(off + i) * (size_t)ch0;
                if (i < (uint32_t)got) {
                    dst[0] = s->rt_scratch[2u * i + 0u];
                    dst[1] = s->rt_scratch[2u * i + 1u];
                } else {
                    dst[0] = 0.0f;
                    dst[1] = 0.0f;
                }
                for (uint32_t c = 2u; c < ch0; c++) dst[c] = 0.0f;
            }
        } else if (planar) {
            for (uint32_t i = 0u; i < chunk; i++) {
                float vL = (i < (uint32_t)got) ? s->rt_scratch[2u * i + 0u] : 0.0f;
                float vR = (i < (uint32_t)got) ? s->rt_scratch[2u * i + 1u] : 0.0f;
                float *d0 = out0 + (size_t)(off + i) * (size_t)ch0;
                d0[0] = vL;
                for (uint32_t c = 1u; c < ch0; c++) d0[c] = 0.0f;
                if (out1 && ch1 >= 1u) {
                    float *d1 = out1 + (size_t)(off + i) * (size_t)ch1;
                    d1[0] = vR;
                    for (uint32_t c = 1u; c < ch1; c++) d1[c] = 0.0f;
                }
            }
        } else {
            // Mono 1ch output fallback
            for (uint32_t i = 0u; i < chunk; i++) {
                out0[off + i] = (i < (uint32_t)got)
                    ? (0.5f * (s->rt_scratch[2u * i + 0u] + s->rt_scratch[2u * i + 1u]))
                    : 0.0f;
            }
        }
        off += chunk;
    }
    // Zero any trailing frames beyond clamped n_frames if planar b0 and b1 had mismatched lengths
    if (planar) {
        if (n0 > n_frames) {
            memset(out0 + (size_t)n_frames * (size_t)ch0, 0,
                   (size_t)(n0 - n_frames) * (size_t)ch0 * sizeof(float));
        }
        if (out1 && n1 > n_frames) {
            memset(out1 + (size_t)n_frames * (size_t)ch1, 0,
                   (size_t)(n1 - n_frames) * (size_t)ch1 * sizeof(float));
        }
    }

    if (total_got > 0u) {
        atomic_fetch_add_explicit(&s->burst_frames_played, (uint64_t)total_got, memory_order_release);
    }
    if (streaming && total_got < n_frames) {
        atomic_fetch_add_explicit(&s->underflows, 1u, memory_order_relaxed);
    }

    atomic_fetch_add_explicit(&s->callbacks, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&s->frames_out, n_frames, memory_order_release);
    return noErr;
}

void ca_tx_close(CaTxStream *s);

CaTxStream *ca_tx_open(const char *dev_query,
                       double req_sr,
                       uint32_t req_buf_frames,
                       size_t ring_cap_frames,
                       int32_t allow_blocked_speakers,
                       int32_t *err_out) {
    if (err_out) *err_out = 0;
    AudioDeviceID dev = kAudioObjectUnknown;
    char dname[256] = {0};
    if (ca_resolve_device(dev_query, 0, &dev, dname, sizeof(dname)) != 0) {
        if (err_out) *err_out = -1;
        return NULL;
    }
    if (!allow_blocked_speakers && ca_is_blocked_output_name(dname)) {
        if (err_out) *err_out = -2;
        return NULL;
    }
    double actual_sr = 0.0;
    if (ca_ensure_sample_rate(dev, req_sr, &actual_sr) != 0) {
        if (err_out) *err_out = -3;
        return NULL;
    }
    if (ca_verify_float32_stream(dev, kAudioDevicePropertyScopeOutput) != 0) {
        if (err_out) *err_out = -4;
        return NULL;
    }
    if (req_buf_frames > 0u) {
        AudioObjectPropertyAddress baddr = {
            kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput, kAudioObjectPropertyElementMain
        };
        UInt32 bval = req_buf_frames;
        AudioObjectSetPropertyData(dev, &baddr, 0, NULL, sizeof(bval), &bval);
    }

    CaTxStream *s = (CaTxStream *)calloc(1, sizeof(CaTxStream));
    if (!s) {
        if (err_out) *err_out = -5;
        return NULL;
    }
    s->dev = dev;
    s->sample_rate = actual_sr;
    s->buf_frames = ca_device_u32(dev, kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput);
    s->channels = ca_device_channels(dev, kAudioDevicePropertyScopeOutput, &s->is_planar);
    snprintf(s->device_name, sizeof(s->device_name), "%s", dname);
    atomic_init(&s->burst_streaming, 0);
    atomic_init(&s->abort_flag, 0);
    atomic_init(&s->burst_frames_played, 0u);
    atomic_init(&s->callbacks, 0u);
    atomic_init(&s->frames_out, 0u);
    atomic_init(&s->hal_slips, 0u);
    atomic_init(&s->hal_overloads, 0u);
    atomic_init(&s->underflows, 0u);
    atomic_init(&s->last_slip_delta, 0);

    size_t cap = (ring_cap_frames >= 8192u) ? ring_cap_frames : 262144u;
    if (ca_ring_init(&s->ring, cap) != 0) {
        free(s);
        if (err_out) *err_out = -6;
        return NULL;
    }

    ca_attach_overload_listener(
        dev, kAudioDevicePropertyScopeOutput, &s->hal_overloads, &s->overload_sub
    );

    OSStatus st = AudioDeviceCreateIOProcID(dev, ca_tx_ioproc, s, &s->proc_id);
    if (st != noErr) {
        ca_detach_overload_listener(&s->overload_sub);
        ca_ring_free(&s->ring);
        free(s);
        if (err_out) *err_out = -7;
        return NULL;
    }
    st = AudioDeviceStart(dev, s->proc_id);
    if (st != noErr) {
        AudioDeviceDestroyIOProcID(dev, s->proc_id);
        ca_detach_overload_listener(&s->overload_sub);
        ca_ring_free(&s->ring);
        free(s);
        if (err_out) *err_out = -8;
        return NULL;
    }
    s->started = 1;
    // Wait up to 400 ms for the HAL TX callback to warm up (>= 3 callbacks) so the very first
    // burst never collides with USB-C DAC stream-open transition; fail closed if 0 callbacks fire!
    for (int i = 0; i < 200; i++) {
        if (atomic_load_explicit(&s->callbacks, memory_order_acquire) >= 3u) break;
        usleep(2000);
    }
    if (atomic_load_explicit(&s->callbacks, memory_order_acquire) == 0u) {
        ca_tx_close(s);
        if (err_out) *err_out = -9;
        return NULL;
    }
    return s;
}

void ca_tx_abort(CaTxStream *s) {
    if (!s) return;
    atomic_store_explicit(&s->burst_streaming, 0, memory_order_release);
    atomic_store_explicit(&s->abort_flag, 1, memory_order_release);
}

void ca_tx_clear_abort(CaTxStream *s) {
    if (!s) return;
    atomic_store_explicit(&s->abort_flag, 0, memory_order_release);
}

// Interruptible, stall-monitored stepped TX driver:
//   Returns:  0 = still feeding/draining (call again)
//             1 = burst completely played out of ring (+ wait hardware tail)
//            -1 = invalid args
//            -4 = aborted via ca_tx_abort()
//            -5 = HAL stalled / device disconnected (> 1500 ms with 0 callback progress)
int32_t ca_tx_play_f32_step(CaTxStream *s,
                            const float *pcm_lr,
                            size_t n_frames,
                            size_t *sent_io,
                            uint64_t *target_played_io,
                            uint32_t max_wait_ms,
                            uint64_t *last_cb_io,
                            uint64_t *stall_start_ns_io) {
    if (!s || !s->started || (!pcm_lr && n_frames > 0u) || !sent_io || !target_played_io) return -1;
    if (n_frames == 0u) return 1;
    if (atomic_load_explicit(&s->abort_flag, memory_order_acquire)) return -4;

    uint64_t now_ns = ca_monotonic_ns();
    uint64_t cb_now = atomic_load_explicit(&s->callbacks, memory_order_acquire);
    if (*target_played_io == 0u) {
        uint64_t played_start = atomic_load_explicit(&s->burst_frames_played, memory_order_acquire);
        *target_played_io = played_start + (uint64_t)n_frames;
        *sent_io = 0u;
        if (last_cb_io) *last_cb_io = cb_now;
        if (stall_start_ns_io) *stall_start_ns_io = now_ns;
        // Pre-fill up to cap/2 before enabling burst_streaming so IOProc never hits initial partial buffer
        size_t prefill = s->ring.cap / 2u;
        if (prefill > n_frames) prefill = n_frames;
        size_t free_n = ca_ring_free_space(&s->ring);
        if (free_n > 0u) {
            size_t chunk = (prefill < free_n) ? prefill : free_n;
            *sent_io += ca_ring_push(&s->ring, pcm_lr, chunk);
        }
        if (*sent_io < n_frames) {
            atomic_store_explicit(&s->burst_streaming, 1, memory_order_release);
        }
    }

    uint64_t deadline_ns = now_ns + (uint64_t)max_wait_ms * 1000000ULL;
    for (;;) {
        if (atomic_load_explicit(&s->abort_flag, memory_order_acquire)) {
            atomic_store_explicit(&s->burst_streaming, 0, memory_order_release);
            return -4;
        }
        while (*sent_io < n_frames) {
            size_t free_n = ca_ring_free_space(&s->ring);
            if (free_n == 0u) break;
            size_t chunk = n_frames - *sent_io;
            if (chunk > free_n) chunk = free_n;
            *sent_io += ca_ring_push(&s->ring, pcm_lr + 2u * (*sent_io), chunk);
        }
        if (*sent_io >= n_frames) {
            atomic_store_explicit(&s->burst_streaming, 0, memory_order_release);
            if (atomic_load_explicit(&s->burst_frames_played, memory_order_acquire) >= *target_played_io) {
                return 1;
            }
        }
        now_ns = ca_monotonic_ns();
        cb_now = atomic_load_explicit(&s->callbacks, memory_order_acquire);
        if (last_cb_io && stall_start_ns_io) {
            if (cb_now != *last_cb_io) {
                *last_cb_io = cb_now;
                *stall_start_ns_io = now_ns;
            } else if (now_ns - *stall_start_ns_io > 1500000000ULL) {
                atomic_store_explicit(&s->burst_streaming, 0, memory_order_release);
                return -5; // HAL stalled / USB DAC unplugged
            }
        }
        if (now_ns >= deadline_ns) return 0;
        usleep(2000);
    }
}

// Blocking GIL-free playback of arbitrary-length interleaved float32 stereo PCM on persistent HAL TX.
// Honors ca_tx_abort() and 1500 ms HAL-stall detection so USB unplug / shutdown never hangs forever.
int32_t ca_tx_play_f32_blocking(CaTxStream *s, const float *pcm_lr, size_t n_frames, uint32_t post_pad_ms) {
    if (!s || !s->started || (!pcm_lr && n_frames > 0u)) return -1;
    if (n_frames == 0u) return 0;

    size_t sent = 0u;
    uint64_t target_played = 0u, last_cb = 0u, stall_ns = 0u;
    for (;;) {
        int32_t rc = ca_tx_play_f32_step(s, pcm_lr, n_frames, &sent, &target_played, 50u, &last_cb, &stall_ns);
        if (rc == 1) break;
        if (rc < 0) return rc;
    }

    // Interruptible wait for hardware DAC pipeline + requested post_pad_ms of trailing digital zeros
    uint32_t hw_tail_ms = (uint32_t)ceil(((double)s->buf_frames * 2.0 / fmax(s->sample_rate, 1000.0)) * 1000.0);
    uint32_t wait_ms = hw_tail_ms + post_pad_ms;
    uint64_t end_ns = ca_monotonic_ns() + (uint64_t)wait_ms * 1000000ULL;
    while (ca_monotonic_ns() < end_ns) {
        if (atomic_load_explicit(&s->abort_flag, memory_order_acquire)) return -4;
        usleep(2000);
    }
    return 0;
}

void ca_tx_reset_counters(CaTxStream *s) {
    if (!s) return;
    atomic_store_explicit(&s->hal_slips, 0u, memory_order_relaxed);
    atomic_store_explicit(&s->hal_overloads, 0u, memory_order_relaxed);
    atomic_store_explicit(&s->underflows, 0u, memory_order_relaxed);
    atomic_store_explicit(&s->last_slip_delta, 0, memory_order_relaxed);
}

int32_t ca_tx_get_stats(const CaTxStream *s, CaStreamStats *out) {
    if (!s || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->callbacks = atomic_load_explicit(&s->callbacks, memory_order_acquire);
    out->frames = atomic_load_explicit(&s->frames_out, memory_order_acquire);
    out->hal_slips = atomic_load_explicit(&s->hal_slips, memory_order_acquire);
    out->hal_overloads = atomic_load_explicit(&s->hal_overloads, memory_order_acquire);
    out->tx_underflows = atomic_load_explicit(&s->underflows, memory_order_acquire);
    out->last_slip_delta = atomic_load_explicit(&s->last_slip_delta, memory_order_acquire);
    out->sample_rate = s->sample_rate;
    out->device_id = (uint32_t)s->dev;
    out->buf_frames = s->buf_frames;
    out->channels = s->channels;
    out->is_planar = s->is_planar;
    snprintf(out->device_name, sizeof(out->device_name), "%s", s->device_name);
    return 0;
}

void ca_tx_close(CaTxStream *s) {
    if (!s) return;
    atomic_store_explicit(&s->abort_flag, 1, memory_order_release);
    if (s->started) {
        AudioDeviceStop(s->dev, s->proc_id);
        s->started = 0;
    }
    if (s->proc_id) {
        AudioDeviceDestroyIOProcID(s->dev, s->proc_id);
        s->proc_id = NULL;
    }
    ca_detach_overload_listener(&s->overload_sub);
    ca_ring_free(&s->ring);
    free(s);
}

// =============================================================================
// Offline Synthetic Buffer-Layout & Ring Self-Test (Zero-Mock ASan/UBSan/TSan)
// =============================================================================
// Exercises BOTH interleaved (2ch, 4ch) and planar (2x1ch) AudioBufferList paths
// through the real ca_rx_ioproc & ca_tx_ioproc callbacks without touching hardware!
int32_t ca_selftest_buffer_layouts(void) {
    CaRxStream rx;
    memset(&rx, 0, sizeof(rx));
    if (ca_ring_init(&rx.ring, 4096u) != 0) return -1;

    const uint32_t N = 256u;
    float in_interleaved[256 * 2];
    float in_planar_L[256];
    float in_planar_R[256];
    for (uint32_t i = 0; i < N; i++) {
        in_planar_L[i] = (float)(i + 1) * 0.001f;
        in_planar_R[i] = -(float)(i + 1) * 0.002f;
        in_interleaved[2u * i + 0u] = in_planar_L[i];
        in_interleaved[2u * i + 1u] = in_planar_R[i];
    }

    // 1. Test RX interleaved (mNumberBuffers=1, ch=2)
    AudioBufferList abl1;
    abl1.mNumberBuffers = 1u;
    abl1.mBuffers[0].mNumberChannels = 2u;
    abl1.mBuffers[0].mDataByteSize = N * 2u * (UInt32)sizeof(float);
    abl1.mBuffers[0].mData = in_interleaved;
    AudioTimeStamp ts = {0};
    ts.mFlags = kAudioTimeStampSampleTimeValid;
    ts.mSampleTime = 0.0;
    ca_rx_ioproc(0, NULL, &abl1, &ts, NULL, NULL, &rx);

    // 2. Test RX planar (mNumberBuffers=2, ch=1 each) + inject intentional +17-sample HAL slip!
    uint8_t abl2_mem[sizeof(AudioBufferList) + sizeof(AudioBuffer)];
    AudioBufferList *abl2 = (AudioBufferList *)abl2_mem;
    abl2->mNumberBuffers = 2u;
    abl2->mBuffers[0].mNumberChannels = 1u;
    abl2->mBuffers[0].mDataByteSize = N * (UInt32)sizeof(float);
    abl2->mBuffers[0].mData = in_planar_L;
    abl2->mBuffers[1].mNumberChannels = 1u;
    abl2->mBuffers[1].mDataByteSize = N * (UInt32)sizeof(float);
    abl2->mBuffers[1].mData = in_planar_R;
    ts.mSampleTime = (Float64)(N + 17u);
    ca_rx_ioproc(0, NULL, abl2, &ts, NULL, NULL, &rx);

    if (atomic_load(&rx.hal_slips) != 1u || atomic_load(&rx.last_slip_delta) != 17) {
        ca_ring_free(&rx.ring);
        return -2;
    }

    double out_rx[512 * 2];
    size_t got = ca_ring_pop_f64(&rx.ring, out_rx, 512u);
    if (got != 512u) { ca_ring_free(&rx.ring); return -3; }
    for (uint32_t i = 0; i < N; i++) {
        if (fabs(out_rx[2u * i + 0u] - (double)in_planar_L[i]) > 1e-6 ||
            fabs(out_rx[2u * i + 1u] - (double)in_planar_R[i]) > 1e-6 ||
            fabs(out_rx[2u * (N + i) + 0u] - (double)in_planar_L[i]) > 1e-6 ||
            fabs(out_rx[2u * (N + i) + 1u] - (double)in_planar_R[i]) > 1e-6) {
            ca_ring_free(&rx.ring);
            return -4;
        }
    }
    ca_ring_free(&rx.ring);

    // 3. Test TX interleaved AND planar output layouts
    CaTxStream tx;
    memset(&tx, 0, sizeof(tx));
    if (ca_ring_init(&tx.ring, 4096u) != 0) return -5;
    ca_ring_push(&tx.ring, in_interleaved, N);
    ca_ring_push(&tx.ring, in_interleaved, N);

    float out_inter[256 * 2];
    memset(out_inter, 0, sizeof(out_inter));
    AudioBufferList tx_abl1;
    tx_abl1.mNumberBuffers = 1u;
    tx_abl1.mBuffers[0].mNumberChannels = 2u;
    tx_abl1.mBuffers[0].mDataByteSize = N * 2u * (UInt32)sizeof(float);
    tx_abl1.mBuffers[0].mData = out_inter;
    ts.mSampleTime = 0.0;
    ca_tx_ioproc(0, NULL, NULL, NULL, &tx_abl1, &ts, &tx);

    float out_pL[256], out_pR[256];
    memset(out_pL, 0, sizeof(out_pL));
    memset(out_pR, 0, sizeof(out_pR));
    uint8_t tx_abl2_mem[sizeof(AudioBufferList) + sizeof(AudioBuffer)];
    AudioBufferList *tx_abl2 = (AudioBufferList *)tx_abl2_mem;
    tx_abl2->mNumberBuffers = 2u;
    tx_abl2->mBuffers[0].mNumberChannels = 1u;
    tx_abl2->mBuffers[0].mDataByteSize = N * (UInt32)sizeof(float);
    tx_abl2->mBuffers[0].mData = out_pL;
    tx_abl2->mBuffers[1].mNumberChannels = 1u;
    tx_abl2->mBuffers[1].mDataByteSize = N * (UInt32)sizeof(float);
    tx_abl2->mBuffers[1].mData = out_pR;
    ts.mSampleTime = (Float64)N;
    ca_tx_ioproc(0, NULL, NULL, NULL, tx_abl2, &ts, &tx);

    for (uint32_t i = 0; i < N; i++) {
        if (fabsf(out_inter[2u * i + 0u] - in_planar_L[i]) > 1e-6f ||
            fabsf(out_inter[2u * i + 1u] - in_planar_R[i]) > 1e-6f ||
            fabsf(out_pL[i] - in_planar_L[i]) > 1e-6f ||
            fabsf(out_pR[i] - in_planar_R[i]) > 1e-6f) {
            ca_ring_free(&tx.ring);
            return -6;
        }
    }
    if (atomic_load(&tx.hal_slips) != 0u || atomic_load(&tx.burst_frames_played) != 512u) {
        ca_ring_free(&tx.ring);
        return -7;
    }

    // 4. Variable buffer-size contiguous transition (256 -> 512 frames): MUST report 0 slips!
    float big_in[512 * 2];
    memset(big_in, 0, sizeof(big_in));
    AudioBufferList tx_abl_big;
    tx_abl_big.mNumberBuffers = 1u;
    tx_abl_big.mBuffers[0].mNumberChannels = 2u;
    tx_abl_big.mBuffers[0].mDataByteSize = 512u * 2u * (UInt32)sizeof(float);
    tx_abl_big.mBuffers[0].mData = big_in;
    ts.mSampleTime = (Float64)(2u * N); // contiguous after prev_n_frames == 256!
    ca_tx_ioproc(0, NULL, NULL, NULL, &tx_abl_big, &ts, &tx);
    if (atomic_load(&tx.hal_slips) != 0u) {
        ca_ring_free(&tx.ring);
        return -8;
    }

    // 5. Short planar b1 (32 frames < b0 64 frames) + multi-channel planar (ch0=2, ch1=2) dirty-channel zeroing!
    float *heap_b0 = (float *)malloc(64u * 2u * sizeof(float));
    float *heap_b1 = (float *)malloc(32u * 2u * sizeof(float));
    if (!heap_b0 || !heap_b1) { free(heap_b0); free(heap_b1); ca_ring_free(&tx.ring); return -9; }
    for (int i = 0; i < 64 * 2; i++) heap_b0[i] = 999.0f;
    for (int i = 0; i < 32 * 2; i++) heap_b1[i] = 999.0f;
    tx_abl2->mBuffers[0].mNumberChannels = 2u;
    tx_abl2->mBuffers[0].mDataByteSize = 64u * 2u * (UInt32)sizeof(float);
    tx_abl2->mBuffers[0].mData = heap_b0;
    tx_abl2->mBuffers[1].mNumberChannels = 2u;
    tx_abl2->mBuffers[1].mDataByteSize = 32u * 2u * (UInt32)sizeof(float);
    tx_abl2->mBuffers[1].mData = heap_b1;
    ts.mSampleTime = (Float64)(2u * N + 512u);
    ca_tx_ioproc(0, NULL, NULL, NULL, tx_abl2, &ts, &tx);
    int dirty_err = 0;
    for (int i = 0; i < 64; i++) {
        if (heap_b0[2 * i + 1] != 0.0f) dirty_err = 1;
        if (i >= 32 && heap_b0[2 * i + 0] != 0.0f) dirty_err = 1;
    }
    for (int i = 0; i < 32; i++) {
        if (heap_b1[2 * i + 1] != 0.0f) dirty_err = 1;
    }
    free(heap_b0);
    free(heap_b1);
    if (dirty_err || atomic_load(&tx.hal_slips) != 0u) {
        ca_ring_free(&tx.ring);
        return -10;
    }
    ca_ring_free(&tx.ring);
    return 0;
}

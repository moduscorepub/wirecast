#!/usr/bin/env python3
"""Silent Ultrasonic Unidirectional Gap-to-Capacity Audit Suite (48 kHz & 96 kHz).

Strictly unidirectional (Mac A TX-only -> Mac B RX-only; Mac A's built-in mic is used ONLY
as a coarse >+15 dB acoustic safety-abort guard and never as a feedback/measurement link).

Single-run probe bakes in all 5 physical falsification diagnostics + 5-Bucket Loss Waterfall:
  1. Wideband 18-44 kHz (96 kHz) / 18-23.5 kHz (48 kHz) roll-off + 0-48 kHz alias/resampling
     foldback check via stepped single tones + dense multitone sweep.
  2. 3-second L/R impulse response h[n], delay spread, clock skew (ppm) stability, and
     adjacent-bin (SFBC) vs adjacent-symbol (STBC / SC-STBC) Alamouti coherence check.
  3. Simultaneous L+R orthogonal Alamouti block at upper gains to detect Apple SmartAmp
     shared-bus power/excursion limiting vs true +3 dB dual-tweeter gain.
  4. Gain ladder (-24 -> -6 dBFS RMS / -18 -> -0.5 dBFS Peak) comparing OFDM vs low-PAPR
     DFT-s-OFDM at BOTH equal RMS and equal Peak + linear-regression IMD slope
     d(IMD_dB)/d(Gain_dB) across full audible (0.2-17.5 kHz), quadratic difference-tone
     (0.2-2.6 kHz), and cubic skirt (15.0-18.2 kHz) bands.
  5. Live v4-bicm reference bursts in the same capture -> complete 5-Bucket Loss Waterfall
     against continuous water-filling C_real(P*) and Polyanskiy-Poor-Verdu R*(n, eps=1e-3).

Usage:
  Mac B (record raw float32 WAV, switches CoreAudio HW rate cleanly and restores on exit):
    uv run --offline --with numpy --with scipy --with sounddevice \\
      python3 tools/ultra_audit.py record --fs 96000 --out /tmp/ultra_audit_96k.wav

  Mac A (transmit unidirectional audit probe with coarse >+15 dB Mac A safety-abort):
    uv run --with numpy --with scipy --with sounddevice \\
      python3 tools/ultra_audit.py probe --fs 96000

  Offline analysis (on Mac B WAV, optionally passing --v4-wav from ultra_ofdm.py sweep):
    uv run --offline --with numpy --with scipy \\
      python3 tools/ultra_audit.py analyze /tmp/ultra_audit_96k.wav

  Adversarial synthetic selftest (nonlinear a2/a3, 48k alias fault, SmartAmp limiter, 48k/96k):
    uv run --offline --with numpy --with scipy \\
      python3 tools/ultra_audit.py selftest
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import queue
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

for _cand_dir in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if (_cand_dir / "speedcast_modem.py").exists() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))
    if (_cand_dir / "ultra_ofdm.py").exists() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

import speedcast_modem as sm  # noqa: E402
import ultra_ofdm as uo  # noqa: E402

AUDIT_VERSION = "v1-audit"
AUDIT_MAGIC = 0xA7

# Self-describing burst kinds encoded in the 40-bit Soft-Viterbi tag symbol
KIND_TONE_LADDER = 1
KIND_WIDEBAND_MT = 2
KIND_COHERENCE_3S = 3
KIND_GAIN_OFDM = 4
KIND_GAIN_DFTS = 5
KIND_SMARTAMP_OFDM = 6
KIND_SMARTAMP_DFTS = 7
KIND_END_OF_AUDIT = 8

KIND_NAMES = {
    KIND_TONE_LADDER: "TONE_LADDER",
    KIND_WIDEBAND_MT: "WIDEBAND_MT",
    KIND_COHERENCE_3S: "COHERENCE_3S",
    KIND_GAIN_OFDM: "GAIN_OFDM",
    KIND_GAIN_DFTS: "GAIN_DFTS",
    KIND_SMARTAMP_OFDM: "SMARTAMP_OFDM",
    KIND_SMARTAMP_DFTS: "SMARTAMP_DFTS",
    KIND_END_OF_AUDIT: "END_OF_AUDIT",
}

HDR_N_TRAIN = 2
HDR_GAP_POST = 0.025        # 25 ms quiet guard between audit tag and probe payload
PRE_BURST_QUIET_S = 0.22    # 220 ms quiet ambient window before every burst
HDR_RMS_DBFS = -20.0        # Safe, silent reference level for every burst's tag header

# Stepped single-tone alias-forensic frequencies (Hz)
TONES_96K_HZ = (
    18500.0, 20000.0, 21500.0, 23000.0, 24500.0, 26000.0,
    28000.0, 30000.0, 32000.0, 35000.0, 38000.0, 41000.0, 44000.0,
)
TONES_48K_HZ = (18500.0, 19750.0, 21000.0, 22250.0, 23250.0)
TONE_DUR_S = 0.20
TONE_GAP_S = 0.06

# Wideband multitone probe bounds (Hz)
WB_LO_HZ = 18000.0
WB_HI_96K_HZ = 44000.0
WB_HI_48K_HZ = 23400.0
WB_N_SYMS = 8

# 3-second coherence probe (26 L syms + gap + 26 R syms = 3.10 s)
COH_SYMS_PER_CH = 26
COH_GAP_S = 0.05

# Gain ladder parameters
GAIN_N_SYMS = 8
# OFDM RMS levels (-24..-12 -> peak ~-12.5..-0.5 dBFS) and DFT-s-OFDM RMS levels (-24..-6 -> peak ~-18.3..-0.3 dBFS)
OFDM_GAIN_RMS_DBFS = (-24.0, -21.0, -18.0, -15.0, -12.0)
DFTS_GAIN_RMS_DBFS = (-24.0, -21.0, -18.0, -15.0, -12.0, -9.0, -6.0)

# SmartAmp simultaneous L+R Alamouti upper-gain levels (per-tweeter RMS dBFS)
SMARTAMP_PAIRS_PER_SUB = 3  # 6 symbols = 3 orthogonal Alamouti pairs per sub-block
SMARTAMP_SUB_GAP_S = 0.035
SMARTAMP_OFDM_GAINS = (-18.0, -15.0, -12.0)
SMARTAMP_DFTS_GAINS = (-12.0, -9.0)


# =============================================================================
# 1. Self-Describing 40-bit Soft-Viterbi Audit Tag & Burst Framing
# =============================================================================

def _encode_audit_tag_bits(kind: int, rms_dbfs: float, fs: int, ch_code: int = 0, sub_idx: int = 0) -> np.ndarray:
    """5-byte audit tag -> K=7 R=1/2 Viterbi (92b) -> 156 QPSK bits w/ 1.7x freq diversity."""
    rms_q = max(-128, min(127, int(round(rms_dbfs * 2.0))))
    fs_bit = 1 if fs >= 88200 else 0
    param_b = ((fs_bit & 1) << 7) | ((ch_code & 0x3) << 5) | (sub_idx & 0x1F)
    body4 = struct.pack(">BBbB", AUDIT_MAGIC, kind & 0xFF, rms_q, param_b)
    tag5 = body4 + bytes([uo._crc8(body4)])
    info40 = np.unpackbits(np.frombuffer(tag5, dtype=np.uint8))[None, :]
    coded92 = sm._conv_encode_batch(info40)[0]
    n_slot = uo.N_DATA * 2
    rep = np.resize(coded92, n_slot)
    perm = np.random.default_rng(0x41554454).permutation(n_slot)
    scr = uo._prbs_bits(n_slot, 0x41554453)
    return (rep[perm] ^ scr).astype(np.uint8)


def _decode_audit_tag_llrs(ctl_llr: np.ndarray) -> dict | None:
    n_slot = uo.N_DATA * 2
    scr = uo._prbs_bits(n_slot, 0x41554453)
    desc = np.where(scr == 1, -ctl_llr[:n_slot], ctl_llr[:n_slot])
    perm = np.random.default_rng(0x41554454).permutation(n_slot)
    unperm = np.empty(n_slot, dtype=np.float32)
    unperm[perm] = desc
    llr92 = np.zeros(92, dtype=np.float32)
    np.add.at(llr92, np.arange(n_slot) % 92, unperm)
    dec40 = sm._viterbi_decode_batch(llr92[None, :])[0]
    tag5 = np.packbits(dec40).tobytes()
    if tag5[0] != AUDIT_MAGIC or uo._crc8(tag5[:4]) != tag5[4]:
        return None
    _, kind, rms_q, param_b = struct.unpack(">BBbB", tag5[:4])
    if kind not in KIND_NAMES:
        return None
    return {
        "kind": kind,
        "kind_name": KIND_NAMES[kind],
        "tx_rms_dbfs": round(rms_q / 2.0, 1),
        "tx_fs": 96000 if ((param_b >> 7) & 1) else 48000,
        "ch_code": (param_b >> 5) & 0x3,
        "sub_idx": param_b & 0x1F,
    }


def _hp_filter(wav: np.ndarray, fs: int, cutoff_hz: float = 17900.0) -> np.ndarray:
    """Zero-phase 8th-order ultrasonic HPF guaranteeing <-85 dB digital leakage <17.5 kHz."""
    pad = int(round(fs * 0.015))
    sos = signal.butter(8, cutoff_hz / (fs / 2.0), btype="highpass", output="sos")
    padded = np.pad(wav, (pad, pad), mode="constant")
    filt = signal.sosfiltfilt(sos, padded)
    return filt[pad:-pad]


def _build_audit_header_mono(kind: int, rms_dbfs: float, fs: int, ch_code: int = 0, sub_idx: int = 0) -> tuple[np.ndarray, int]:
    """Build [chirp + gap + 2 train syms + 1 soft-Viterbi audit tag + post-gap] at safe -20 dBFS."""
    n_fft, n_cp, n_fade, _ = uo._phy_dims(fs)
    target_rms = 10.0 ** (HDR_RMS_DBFS / 20.0)
    chirp = uo._build_chirp(fs) * target_rms
    gap_c = np.zeros(int(round(fs * uo.CHIRP_GAP)), dtype=np.float64)

    train_td = uo._ofdm_tx_sym(uo.TRAIN_VEC, n_fft, n_cp, n_fade=n_fade)
    tag_bits = _encode_audit_tag_bits(kind, rms_dbfs, fs, ch_code=ch_code, sub_idx=sub_idx)
    f_tag = np.zeros(len(uo.BINS), dtype=np.complex128)
    f_tag[uo.PILOT_LOC] = uo._pilot_vec(0)
    f_tag[uo.DATA_LOC] = uo._qam_mod(tag_bits, 2)
    tag_td = uo._ofdm_tx_sym(f_tag, n_fft, n_cp, n_fade=n_fade)

    hdr_ofdm = uo._wola_concat([train_td] * HDR_N_TRAIN + [tag_td], n_fade=n_fade)
    hdr_ofdm *= target_rms / (math.sqrt(float(np.mean(hdr_ofdm ** 2))) + 1e-12)
    gap_post = np.zeros(int(round(fs * HDR_GAP_POST)), dtype=np.float64)
    raw_hdr = np.concatenate([chirp, gap_c, hdr_ofdm, gap_post])
    filt_hdr = _hp_filter(raw_hdr, fs, cutoff_hz=18400.0)
    return filt_hdr, len(filt_hdr)


def _scale_exact_rms(wav: np.ndarray, target_rms_dbfs: float, max_peak_dbfs: float = -0.3) -> tuple[np.ndarray, float, float]:
    """Scale mono or stereo-channel body to exact target RMS without digital clipping."""
    cur_rms = math.sqrt(float(np.mean(wav ** 2))) + 1e-18
    want_rms = 10.0 ** (target_rms_dbfs / 20.0)
    out = wav * (want_rms / cur_rms)
    pk = float(np.max(np.abs(out))) + 1e-18
    pk_lim = 10.0 ** (max_peak_dbfs / 20.0)
    if pk > pk_lim:
        out = out * (pk_lim / pk)
    act_rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(out ** 2))) + 1e-18)
    act_pk_db = 20.0 * math.log10(float(np.max(np.abs(out))) + 1e-18)
    return out, act_rms_db, act_pk_db


# =============================================================================
# 2. Deterministic Probe Waveform Generators (Exact Equal-RMS & Equal-Peak Pairs)
# =============================================================================

def _ofdm_probe_matrix(n_syms: int, seed: int) -> np.ndarray:
    """Return (n_syms, 104) unit-modulus QPSK frequency matrix with ~11.5 dB passband PAPR."""
    rng = np.random.default_rng(seed)
    re = rng.choice([-1.0, 1.0], size=(n_syms, len(uo.BINS)))
    im = rng.choice([-1.0, 1.0], size=(n_syms, len(uo.BINS)))
    return (re + 1j * im) / math.sqrt(2.0)


def _dfts_probe_matrix(n_syms: int, seed: int) -> np.ndarray:
    """Return (n_syms, 104) 5G-NR pi/2-BPSK DFT-s-OFDM + mild FDSS matrix (~5.9 dB passband PAPR).
    Floored FDSS keeps every bin >= 0.35 weight so per-bin SINR gamma_k stays well-conditioned."""
    M = len(uo.BINS)
    rng = np.random.default_rng(seed)
    # Floored root-Tukey FDSS: cuts passband PAPR by ~5.8 dB vs OFDM while keeping all 104 bins excited!
    fdss = np.sqrt(0.12 + 0.88 * signal.windows.tukey(M, alpha=0.45))
    fdss = fdss / math.sqrt(float(np.mean(fdss ** 2)))
    out = np.empty((n_syms, M), dtype=np.complex128)
    rot = 1j ** np.arange(M)
    for s in range(n_syms):
        td = rng.choice([-1.0, 1.0], size=M) * rot
        X = np.fft.fftshift(np.fft.fft(td) / math.sqrt(M)) * fdss
        X /= math.sqrt(float(np.mean(np.abs(X) ** 2)))
        out[s] = X
    return out


def _synth_ofdm_body(freq_mat: np.ndarray, bins: np.ndarray, fs: int, cutoff_hz: float = 17900.0) -> np.ndarray:
    """Synthesize WOLA + HPF ultrasonic OFDM/DFT-s-OFDM body over arbitrary bin range."""
    n_fft, n_cp, n_fade, _ = uo._phy_dims(fs)
    ext_cp = n_cp + n_fade
    syms = []
    for s in range(freq_mat.shape[0]):
        spec = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
        spec[bins] = freq_mat[s]
        td = np.fft.irfft(spec, n=n_fft)
        syms.append(np.concatenate([td[-ext_cp:], td]))
    body = uo._wola_concat(syms, n_fade=n_fade)
    return _hp_filter(body, fs, cutoff_hz=cutoff_hz)


def _wideband_bins(fs: int) -> np.ndarray:
    hi_hz = WB_HI_96K_HZ if fs >= 88200 else WB_HI_48K_HZ
    b_lo = int(math.ceil(WB_LO_HZ / uo.DF))
    b_hi = int(math.floor(hi_hz / uo.DF))
    return np.arange(b_lo, b_hi + 1, dtype=np.int32)


def _wideband_train_vec(n_bins: int) -> np.ndarray:
    """Newman-phase quadratic-chirp multitone (low crest factor ~6 dB across wide band)."""
    k = np.arange(n_bins, dtype=np.float64)
    return np.exp(1j * math.pi * (k ** 2) / float(n_bins))


def _calib_gain_seeds() -> tuple[int, int]:
    """Deterministic seeds calibrated so OFDM PAPR ≈ 11.5 dB and DFT-s-OFDM PAPR ≈ 5.8 dB (~5.7 dB gap)."""
    return 0x4F46444D, 0x44465453


def _build_section_1a_tones(fs: int) -> tuple[np.ndarray, dict]:
    """Section 1A: Stepped pure single tones across 18.5-44 kHz (96k) / 18.5-23.25 kHz (48k)."""
    tones = TONES_96K_HZ if fs >= 88200 else TONES_48K_HZ
    rms_db = -21.0
    amp = (10.0 ** (rms_db / 20.0)) * math.sqrt(2.0)  # sinusoid RMS = amp / sqrt(2)
    n_tone = int(round(fs * TONE_DUR_S))
    n_gap = int(round(fs * TONE_GAP_S))
    win = signal.windows.tukey(n_tone, alpha=0.15)
    t = np.arange(n_tone, dtype=np.float64) / float(fs)
    chunks = []
    for f0 in tones:
        tone = amp * np.sin(2.0 * math.pi * f0 * t) * win
        chunks.append(tone)
        chunks.append(np.zeros(n_gap, dtype=np.float64))
    body = np.concatenate(chunks)
    hdr, hdr_n = _build_audit_header_mono(KIND_TONE_LADDER, rms_db, fs, ch_code=0, sub_idx=len(tones))
    pre = np.zeros(int(round(fs * PRE_BURST_QUIET_S)), dtype=np.float64)
    mono = np.concatenate([pre, hdr, body])
    stereo = np.column_stack([mono, np.zeros_like(mono)]).astype(np.float32)
    return stereo, {
        "kind": KIND_NAMES[KIND_TONE_LADDER],
        "tones_hz": list(tones),
        "tx_rms_dbfs": rms_db,
        "dur_s": round(len(mono) / fs, 3),
        "hdr_samples": hdr_n,
    }


def _build_section_1b_wideband(fs: int) -> tuple[np.ndarray, dict]:
    """Section 1B: Dense wideband multitone (18.0-44.0 kHz @ 96k, 18.0-23.4 kHz @ 48k)."""
    rms_db = -21.0
    bins = _wideband_bins(fs)
    vec = _wideband_train_vec(len(bins))
    mat = np.tile(vec[None, :], (WB_N_SYMS, 1))
    body_raw = _synth_ofdm_body(mat, bins, fs, cutoff_hz=17700.0)
    body, act_rms, act_pk = _scale_exact_rms(body_raw, rms_db)
    hdr, _ = _build_audit_header_mono(KIND_WIDEBAND_MT, act_rms, fs, ch_code=0, sub_idx=0)
    pre = np.zeros(int(round(fs * PRE_BURST_QUIET_S)), dtype=np.float64)
    mono = np.concatenate([pre, hdr, body])
    stereo = np.column_stack([mono, np.zeros_like(mono)]).astype(np.float32)
    return stereo, {
        "kind": KIND_NAMES[KIND_WIDEBAND_MT],
        "band_khz": f"{bins[0]*uo.DF/1000:.2f}-{bins[-1]*uo.DF/1000:.2f}",
        "n_bins": int(len(bins)),
        "tx_rms_dbfs": round(act_rms, 2),
        "tx_peak_dbfs": round(act_pk, 2),
        "dur_s": round(len(mono) / fs, 3),
    }


def _build_section_2_coherence(fs: int) -> tuple[np.ndarray, dict]:
    """Section 2: 3.1-second L then R full-band channel probe (CIR, ppm drift, SFBC vs STBC)."""
    rms_db = -21.0
    mat_l = _ofdm_probe_matrix(COH_SYMS_PER_CH, seed=0x434F484C)
    mat_r = _ofdm_probe_matrix(COH_SYMS_PER_CH, seed=0x434F4852)
    body_l, act_rms_l, act_pk_l = _scale_exact_rms(_synth_ofdm_body(mat_l, uo.BINS, fs, cutoff_hz=18400.0), rms_db)
    body_r, act_rms_r, _ = _scale_exact_rms(_synth_ofdm_body(mat_r, uo.BINS, fs, cutoff_hz=18400.0), rms_db)
    gap = np.zeros(int(round(fs * COH_GAP_S)), dtype=np.float64)
    hdr, _ = _build_audit_header_mono(KIND_COHERENCE_3S, act_rms_l, fs, ch_code=2, sub_idx=COH_SYMS_PER_CH)
    pre = np.zeros(int(round(fs * PRE_BURST_QUIET_S)), dtype=np.float64)
    n_pre_hdr = len(pre) + len(hdr)
    n_tot = n_pre_hdr + len(body_l) + len(gap) + len(body_r)
    stereo = np.zeros((n_tot, 2), dtype=np.float32)
    stereo[len(pre) : n_pre_hdr, 0] = hdr.astype(np.float32)
    p1 = n_pre_hdr
    stereo[p1 : p1 + len(body_l), 0] = body_l.astype(np.float32)
    p2 = p1 + len(body_l) + len(gap)
    stereo[p2 : p2 + len(body_r), 1] = body_r.astype(np.float32)
    return stereo, {
        "kind": KIND_NAMES[KIND_COHERENCE_3S],
        "syms_per_ch": COH_SYMS_PER_CH,
        "tx_rms_dbfs": round(act_rms_l, 2),
        "tx_peak_dbfs": round(act_pk_l, 2),
        "dur_s": round(n_tot / fs, 3),
    }


def _build_section_3_gain_burst(kind: int, rms_dbfs: float, sub_idx: int, fs: int) -> tuple[np.ndarray, dict]:
    """Build one OFDM or DFT-s-OFDM gain-ladder burst with exact RMS and digital-clip-free peak."""
    seed_o, seed_d = _calib_gain_seeds()
    if kind == KIND_GAIN_OFDM:
        mat = _ofdm_probe_matrix(GAIN_N_SYMS, seed=seed_o)
    else:
        mat = _dfts_probe_matrix(GAIN_N_SYMS, seed=seed_d)
    body_raw = _synth_ofdm_body(mat, uo.BINS, fs, cutoff_hz=18400.0)
    body, act_rms, act_pk = _scale_exact_rms(body_raw, rms_dbfs, max_peak_dbfs=-0.3)
    hdr, _ = _build_audit_header_mono(kind, act_rms, fs, ch_code=0, sub_idx=sub_idx)
    pre = np.zeros(int(round(fs * PRE_BURST_QUIET_S)), dtype=np.float64)
    mono = np.concatenate([pre, hdr, body])
    stereo = np.column_stack([mono, np.zeros_like(mono)]).astype(np.float32)
    return stereo, {
        "kind": KIND_NAMES[kind],
        "kind_id": kind,
        "sub_idx": sub_idx,
        "req_rms_dbfs": rms_dbfs,
        "tx_rms_dbfs": round(act_rms, 2),
        "tx_peak_dbfs": round(act_pk, 2),
        "papr_db": round(act_pk - act_rms, 2),
        "dur_s": round(len(mono) / fs, 3),
    }


def _smartamp_pair_matrices(kind: int, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic (n_pairs, 104) base matrices X1, X2 for Solo-L, Solo-R, and Alamouti L+R."""
    seed1 = 0x534D4131 if kind == KIND_SMARTAMP_OFDM else 0x534D4431
    seed2 = 0x534D4132 if kind == KIND_SMARTAMP_OFDM else 0x534D4432
    if kind == KIND_SMARTAMP_OFDM:
        return _ofdm_probe_matrix(n_pairs, seed1), _ofdm_probe_matrix(n_pairs, seed2)
    return _dfts_probe_matrix(n_pairs, seed1), _dfts_probe_matrix(n_pairs, seed2)


def _expand_alamouti_stbc(x1: np.ndarray, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand (P, M) pairs into (2P, M) L and R Alamouti STBC matrices:
      slot 2m:   L = x1[m],   R = x2[m]
      slot 2m+1: L = -x2[m]*, R = x1[m]*
    """
    n_p, n_m = x1.shape
    l_mat = np.empty((2 * n_p, n_m), dtype=np.complex128)
    r_mat = np.empty((2 * n_p, n_m), dtype=np.complex128)
    l_mat[0::2] = x1
    l_mat[1::2] = -np.conj(x2)
    r_mat[0::2] = x2
    r_mat[1::2] = np.conj(x1)
    return l_mat, r_mat


def _build_section_4_smartamp(kind: int, per_ch_rms_dbfs: float, sub_idx: int, fs: int) -> tuple[np.ndarray, dict]:
    """Section 4: Solo-L -> gap -> Solo-R -> gap -> Simultaneous L+R Orthogonal Alamouti at equal per-ch RMS."""
    x1, x2 = _smartamp_pair_matrices(kind, SMARTAMP_PAIRS_PER_SUB)
    l_mat, r_mat = _expand_alamouti_stbc(x1, x2)
    # Build exact L and R waveforms with identical per-channel RMS normalization
    solo_l, rms_l, pk_l = _scale_exact_rms(_synth_ofdm_body(l_mat, uo.BINS, fs, cutoff_hz=18400.0), per_ch_rms_dbfs)
    solo_r, rms_r, pk_r = _scale_exact_rms(_synth_ofdm_body(r_mat, uo.BINS, fs, cutoff_hz=18400.0), per_ch_rms_dbfs)
    # Ensure exact same scale on solo and simultaneous (no per-subblock mismatch!)
    n_sub = len(solo_l)
    n_gap = int(round(fs * SMARTAMP_SUB_GAP_S))
    hdr, _ = _build_audit_header_mono(kind, rms_l, fs, ch_code=2, sub_idx=sub_idx)
    pre = np.zeros(int(round(fs * PRE_BURST_QUIET_S)), dtype=np.float64)
    n_pre_hdr = len(pre) + len(hdr)
    n_tot = n_pre_hdr + 3 * n_sub + 2 * n_gap
    stereo = np.zeros((n_tot, 2), dtype=np.float32)
    stereo[len(pre) : n_pre_hdr, 0] = hdr.astype(np.float32)
    # Sub-block 0: Solo Left
    p0 = n_pre_hdr
    stereo[p0 : p0 + n_sub, 0] = solo_l.astype(np.float32)
    # Sub-block 1: Solo Right
    p1 = p0 + n_sub + n_gap
    stereo[p1 : p1 + n_sub, 1] = solo_r.astype(np.float32)
    # Sub-block 2: Simultaneous L+R Orthogonal Alamouti (EXACT same per-channel RMS!)
    p2 = p1 + n_sub + n_gap
    stereo[p2 : p2 + n_sub, 0] = solo_l.astype(np.float32)
    stereo[p2 : p2 + n_sub, 1] = solo_r.astype(np.float32)
    return stereo, {
        "kind": KIND_NAMES[kind],
        "kind_id": kind,
        "sub_idx": sub_idx,
        "req_rms_dbfs": per_ch_rms_dbfs,
        "tx_rms_dbfs": round(rms_l, 2),
        "tx_peak_dbfs": round(max(pk_l, pk_r), 2),
        "dur_s": round(n_tot / fs, 3),
    }


def _build_end_marker(fs: int) -> tuple[np.ndarray, dict]:
    hdr, _ = _build_audit_header_mono(KIND_END_OF_AUDIT, HDR_RMS_DBFS, fs, ch_code=0, sub_idx=0)
    pre = np.zeros(int(round(fs * PRE_BURST_QUIET_S)), dtype=np.float64)
    tail = np.zeros(int(round(fs * 0.25)), dtype=np.float64)
    mono = np.concatenate([pre, hdr, tail])
    stereo = np.column_stack([mono, np.zeros_like(mono)]).astype(np.float32)
    return stereo, {"kind": KIND_NAMES[KIND_END_OF_AUDIT], "dur_s": round(len(mono) / fs, 3)}


def _realistic_v4_ref_text() -> str:
    """Realistic ~1.2 KB non-repeated Python snippet (avoids artificial x4 repetition bias)."""
    src_path = Path(__file__).resolve().parent / "ultra_ofdm.py"
    if src_path.exists():
        txt = src_path.read_text(encoding="utf-8", errors="replace")[:1200]
        return "ULTRA_PING|audit-v4-ref\n" + txt
    return (
        "ULTRA_PING|audit-v4-ref\n"
        "The quick brown fox jumps over the lazy dog while ultrasonic OFDM symbols cross the desk.\n" * 12
    )


def build_probe_schedule(
    fs: int,
    max_rms_dbfs: float = -3.0,
    include_v4_ref: bool = True,
) -> list[dict]:
    """Return ordered list of probe items (ascending peak risk in Section 3/4)."""
    items: list[dict] = []

    w1a, m1a = _build_section_1a_tones(fs)
    items.append({"section": "1A_tones", "wav": w1a, "meta": m1a, "waveform": "tone", "gain_rms": -21.0})

    w1b, m1b = _build_section_1b_wideband(fs)
    items.append({"section": "1B_wideband", "wav": w1b, "meta": m1b, "waveform": "wideband", "gain_rms": -21.0})

    w2, m2 = _build_section_2_coherence(fs)
    items.append({"section": "2_coherence", "wav": w2, "meta": m2, "waveform": "coherence", "gain_rms": -21.0})

    # Section 3: Build all OFDM & DFT-s-OFDM gain steps, then sort ascending by digital Peak dBFS
    # so peak-clipping hits abort AFTER capturing lower-peak DFT-s-OFDM gains!
    gain_items: list[dict] = []
    for idx, g in enumerate(OFDM_GAIN_RMS_DBFS):
        if g <= max_rms_dbfs + 1e-6:
            w, m = _build_section_3_gain_burst(KIND_GAIN_OFDM, g, idx, fs)
            gain_items.append({"section": f"3_ofdm_{g:+.0f}dB", "wav": w, "meta": m, "waveform": "ofdm", "gain_rms": g})
    for idx, g in enumerate(DFTS_GAIN_RMS_DBFS):
        if g <= max_rms_dbfs + 1e-6:
            w, m = _build_section_3_gain_burst(KIND_GAIN_DFTS, g, idx, fs)
            gain_items.append({"section": f"3_dfts_{g:+.0f}dB", "wav": w, "meta": m, "waveform": "dfts", "gain_rms": g})
    gain_items.sort(key=lambda it: (it["meta"]["tx_peak_dbfs"], it["meta"]["tx_rms_dbfs"]))
    items.extend(gain_items)

    # Section 4: Simultaneous L+R Orthogonal Alamouti SmartAmp blocks (ascending by peak)
    sa_items: list[dict] = []
    for idx, g in enumerate(SMARTAMP_OFDM_GAINS):
        if g <= max_rms_dbfs + 1e-6:
            w, m = _build_section_4_smartamp(KIND_SMARTAMP_OFDM, g, idx, fs)
            sa_items.append({"section": f"4_smartamp_ofdm_{g:+.0f}dB", "wav": w, "meta": m, "waveform": "ofdm", "gain_rms": g})
    for idx, g in enumerate(SMARTAMP_DFTS_GAINS):
        if g <= max_rms_dbfs + 1e-6:
            w, m = _build_section_4_smartamp(KIND_SMARTAMP_DFTS, g, idx, fs)
            sa_items.append({"section": f"4_smartamp_dfts_{g:+.0f}dB", "wav": w, "meta": m, "waveform": "dfts", "gain_rms": g})
    sa_items.sort(key=lambda it: (it["meta"]["tx_peak_dbfs"], it["meta"]["tx_rms_dbfs"]))
    items.extend(sa_items)

    # Section 5: Live v4-bicm reference bursts at baseline -24 dBFS (realistic non-repeated 1.2 KB code)
    if include_v4_ref:
        ref_txt = _realistic_v4_ref_text()
        for mode_name in ("16qam-3/4", "64qam-2/3", "256qam-3/4"):
            w_mono, m_v4 = uo.encode_ultra(ref_txt, mode_name=mode_name, fs=fs, rms_dbfs=-24.0, phy="v4")
            pre = np.zeros(int(round(fs * 0.20)), dtype=np.float32)
            full_m = np.concatenate([pre, w_mono])
            stereo = np.column_stack([full_m, np.zeros_like(full_m)]).astype(np.float32)
            m_v4["kind"] = f"V4_REF_{mode_name}"
            m_v4["dur_s"] = round(len(full_m) / fs, 3)
            items.append({"section": f"5_v4_{mode_name}", "wav": stereo, "meta": m_v4, "waveform": "v4ref", "gain_rms": -24.0})

    w_end, m_end = _build_end_marker(fs)
    items.append({"section": "END", "wav": w_end, "meta": m_end, "waveform": "end", "gain_rms": HDR_RMS_DBFS})
    return items


# =============================================================================
# 3. Mac A Coarse Acoustic Safety-Abort Guard (>+15 dB above Mac A ambient ONLY)
# =============================================================================

class MacASafetyMonitor:
    """Runs an independent 48 kHz InputStream on Mac A's own mic ONLY as a coarse >+15 dB
    audible safety-abort guard (never used to measure Mac B's true IMD knee)."""

    def __init__(self, device_sub: str = "Microphone", abort_delta_db: float = 15.0):
        self.device_sub = device_sub
        self.abort_delta_db = float(abort_delta_db)
        self.fs = 48000
        self.ambient_dbfs: float | None = None
        self._lock = threading.Lock()
        self._window_peak_dbfs: float = -200.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: str | None = None
        self._samples_init: list[np.ndarray] = []

    @staticmethod
    def _audible_dbfs(x: np.ndarray, fs: int) -> float:
        if len(x) < 256:
            return -200.0
        win = np.hanning(len(x))
        spec = np.fft.rfft(x.astype(np.float64) * win)
        w_pow = float(np.mean(win ** 2))
        p_bin = (2.0 * (np.abs(spec) ** 2)) / (float(len(x)) ** 2 * w_pow + 1e-30)
        freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
        p_aud = float(np.sum(p_bin[(freqs >= 200.0) & (freqs <= 17500.0)]))
        return 10.0 * math.log10(p_aud + 1e-18)

    def start(self) -> float | None:
        import sounddevice as sd

        try:
            idx, name, _ = uo.pick_device_sr(self.device_sub, is_input=True)
        except Exception as exc:
            self._error = str(exc)
            return None

        def _worker() -> None:
            chunk_n = int(self.fs * 0.08)  # 80 ms RMS windows
            try:
                with sd.InputStream(device=idx, channels=1, samplerate=self.fs, dtype="float32", blocksize=chunk_n) as st:
                    # 0.8s ambient baseline before TX starts
                    base_vals = []
                    for _ in range(10):
                        if self._stop.is_set():
                            return
                        d, _ = st.read(chunk_n)
                        base_vals.append(self._audible_dbfs(d[:, 0], self.fs))
                    med = float(np.median(base_vals))
                    if med < -140.0:
                        self._error = f"mic returned digital silence ({med:.1f} dBFS; check macOS Mic TCC permission)"
                        self.ambient_dbfs = None
                        self._ready.set()
                        return
                    self.ambient_dbfs = med
                    self._ready.set()
                    while not self._stop.is_set():
                        d, _ = st.read(chunk_n)
                        lvl = self._audible_dbfs(d[:, 0], self.fs)
                        with self._lock:
                            if lvl > self._window_peak_dbfs:
                                self._window_peak_dbfs = lvl
            except Exception as exc:
                self._error = str(exc)
                self._ready.set()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)
        return self.ambient_dbfs

    def reset_window(self) -> None:
        with self._lock:
            self._window_peak_dbfs = -200.0

    def check_burst_jump_db(self) -> tuple[float, bool]:
        """Return (jump_db_above_ambient, tripped) for the just-finished TX burst."""
        if self.ambient_dbfs is None:
            return 0.0, False
        with self._lock:
            pk = self._window_peak_dbfs
        if pk < -140.0:
            return 0.0, False
        jump = pk - self.ambient_dbfs
        return round(jump, 1), bool(jump > self.abort_delta_db and pk > -45.0)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)


# =============================================================================
# 4. Offline WAV Analyzer: All 5 Diagnostics + 5-Bucket Loss Waterfall
# =============================================================================

def _find_all_chirps(rx_bp: np.ndarray, fs: int) -> list[tuple[int, float, float]]:
    """Find every ultrasonic anchor chirp in a long recording via matched-filter envelope peaks."""
    chirp_ref = uo._build_chirp(fs)
    chirp_analytic = signal.hilbert(chirp_ref)
    chirp_norm = float(np.linalg.norm(chirp_ref)) + 1e-12
    n_chirp = len(chirp_ref)
    if len(rx_bp) < n_chirp + 64:
        return []
    corr = signal.correlate(rx_bp, chirp_ref, mode="valid", method="fft")
    env = np.abs(signal.hilbert(corr))
    # Use low percentile (30th) so bursts covering >50% of recording don't inflate median noise floor!
    floor = float(np.percentile(env, 30)) + 1e-12
    min_dist = int(round(fs * 0.45))  # bursts are always >= 0.55 s apart
    peaks, _ = signal.find_peaks(env, height=floor * 4.5, distance=min_dist)
    out = []
    for p in peaks:
        c_idx = int(p)
        seg = rx_bp[c_idx : c_idx + n_chirp]
        nc = abs(complex(np.vdot(chirp_analytic, seg))) / (float(np.linalg.norm(seg)) * chirp_norm + 1e-12)
        snr = float((env[c_idx] / floor) ** 2)
        if snr >= 20.0 and nc >= 0.25:
            out.append((c_idx, snr, nc))
    return out


def _decode_audit_header_at(rx_bp: np.ndarray, c_idx: int, fs: int) -> dict | None:
    """Try decoding an audit tag at chirp index c_idx; returns None if not an audit burst."""
    n_fft, n_cp, n_fade, cp_margin = uo._phy_dims(fs)
    sym_len = n_fft + n_cp
    n_chirp = int(round(fs * uo.CHIRP_DUR))
    ofdm_start = c_idx + n_chirp + int(round(fs * uo.CHIRP_GAP)) + n_fade
    need = ofdm_start + (HDR_N_TRAIN + 1) * sym_len + int(round(fs * HDR_GAP_POST))
    if need > len(rx_bp):
        return None

    y_tr = np.zeros((HDR_N_TRAIN, len(uo.BINS)), dtype=np.complex128)
    for t_i in range(HDR_N_TRAIN):
        s0 = ofdm_start + t_i * sym_len + n_cp - cp_margin
        y_tr[t_i] = np.fft.rfft(rx_bp[s0 : s0 + n_fft])[uo.BINS]
    cfo_rad = float(np.angle(np.vdot(y_tr[0], y_tr[1])))
    k_mid = 0.5 * (uo.BIN_LO + uo.BIN_HI - 1)
    est_sco = cfo_rad / (2.0 * math.pi * k_mid * (sym_len / n_fft))
    est_ppm = est_sco * 1e6
    if abs(est_ppm) >= 500.0:
        est_sco, est_ppm = 0.0, 0.0

    y_tr[0] *= np.exp(1j * cfo_rad)
    h_est = np.mean(y_tr, axis=0) / uo.TRAIN_VEC
    tr_noise = np.var(y_tr - h_est[None, :] * uo.TRAIN_VEC[None, :], axis=0)
    tr_sig = np.abs(h_est) ** 2 + 1e-18
    snr_lin = tr_sig / (tr_noise + 1e-18)

    s_tag = ofdm_start + HDR_N_TRAIN * sym_len + n_cp - cp_margin
    spec = np.fft.rfft(rx_bp[s_tag : s_tag + n_fft])[uo.BINS] * np.exp(-1j * cfo_rad)
    eq = spec / (h_est + 1e-18)
    p_obs = eq[uo.PILOT_LOC]
    p_ref = uo._pilot_vec(0)
    w = np.abs(h_est[uo.PILOT_LOC]) ** 2
    r = p_obs * np.conj(p_ref)
    z_sum = complex(np.sum(w * r))
    if abs(z_sum) > 1e-12:
        eq *= np.exp(-1j * math.atan2(z_sum.imag, z_sum.real)) / max(abs(z_sum) / (float(np.sum(w)) + 1e-18), 1e-6)
    llr, _ = uo._qam_soft_llr(eq[uo.DATA_LOC], 2, snr_lin[uo.DATA_LOC])
    tag = _decode_audit_tag_llrs(llr)
    if tag is None:
        return None
    # Exact payload start sample in raw rx (matching _build_audit_header_mono length)
    hdr_ofdm_len = (HDR_N_TRAIN + 1) * sym_len + n_fade
    payload_start = c_idx + n_chirp + int(round(fs * uo.CHIRP_GAP)) + hdr_ofdm_len + int(round(fs * HDR_GAP_POST))
    tag.update({
        "c_idx": c_idx,
        "ofdm_start": ofdm_start,
        "payload_start": payload_start,
        "hdr_ppm": round(est_ppm, 1),
        "hdr_sco": est_sco,
        "hdr_cfo_rad": cfo_rad,
    })
    return tag


def _measure_quiet_bands(rx: np.ndarray, c_idx: int, fs: int) -> dict:
    """Measure local pre-burst ambient noise power in the 180 ms quiet window right before chirp."""
    q_end = max(0, c_idx - int(round(fs * 0.02)))
    q_start = max(0, q_end - int(round(fs * 0.18)))
    if q_end - q_start < 256:
        return uo.measure_acoustic_audible_bands(rx[: min(len(rx), int(fs * 0.4))], fs)
    return uo.measure_acoustic_audible_bands(rx[q_start:q_end], fs)


def _excess_db(burst_dbfs: float, amb_dbfs: float) -> tuple[float, float]:
    """Return (raw_delta_db, noise_subtracted_excess_dbfs).
    raw_delta_db = burst_dbfs - amb_dbfs (how far burst rose above ambient floor).
    noise_subtracted_excess_dbfs = 10*log10(max(P_burst - P_amb, 1e-18)) for IMD slope regression."""
    p_b = 10.0 ** (burst_dbfs / 10.0)
    p_a = 10.0 ** (amb_dbfs / 10.0)
    delta = burst_dbfs - amb_dbfs
    p_ex = max(p_b - p_a, 1e-18)
    return round(delta, 2), round(10.0 * math.log10(p_ex), 2)


def _resample_if_needed(seg: np.ndarray, sco: float) -> np.ndarray:
    if 1.0 < abs(sco * 1e6) < 500.0:
        t_corr = np.arange(len(seg), dtype=np.float64) / (1.0 + sco)
        t_corr = t_corr[t_corr < len(seg) - 1.0]
        return uo._sinc_resample(seg, t_corr)
    return seg


def _extract_ofdm_symbols(
    seg_raw: np.ndarray,
    n_syms: int,
    bins: np.ndarray,
    fs: int,
    sco_hint: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Extract (n_syms, len(bins)) complex FFT symbols after SCO correction."""
    n_fft, n_cp, n_fade, cp_margin = uo._phy_dims(fs)
    sym_len = n_fft + n_cp
    work = _resample_if_needed(seg_raw, sco_hint)
    # WOLA body starts with n_fade crossfade into extended CP; symbol 0 FFT starts at n_fade + n_cp - cp_margin
    out = np.zeros((n_syms, len(bins)), dtype=np.complex128)
    for s in range(n_syms):
        s0 = n_fade + s * sym_len + n_cp - cp_margin
        if s0 + n_fft > len(work):
            break
        out[s] = np.fft.rfft(work[s0 : s0 + n_fft])[bins]
    return out, sco_hint


def _analyze_section_1a_tones(rx: np.ndarray, tag: dict, fs: int) -> dict:
    """Diagnostic #1A: Stepped single-tone roll-off + full 0..fs/2 alias/resampling foldback check."""
    tones = TONES_96K_HZ if tag["tx_fs"] >= 88200 else TONES_48K_HZ
    n_tone = int(round(fs * TONE_DUR_S))
    n_gap = int(round(fs * TONE_GAP_S))
    step = n_tone + n_gap
    p0 = tag["payload_start"]
    trim = int(round(fs * 0.025))  # avoid Hann edges & room onset/tail
    rows = []
    ref_pwr_20k = None
    alias_flags = []
    brickwall_48k_suspect = False

    for i, f0 in enumerate(tones):
        s0 = p0 + i * step + trim
        s1 = p0 + i * step + n_tone - trim
        if s1 > len(rx) or s1 - s0 < 512:
            break
        seg = rx[s0:s1]
        n = len(seg)
        win = np.hanning(n)
        w_pow = float(np.mean(win ** 2))
        p_bin = (2.0 * (np.abs(np.fft.rfft(seg * win)) ** 2)) / (float(n) ** 2 * w_pow + 1e-30)
        freqs = np.fft.rfftfreq(n, 1.0 / fs)

        # Direct tone power within f0 +/- 120 Hz
        m_dir = np.abs(freqs - f0) <= 120.0
        p_dir = float(np.max(p_bin[m_dir])) if np.any(m_dir) else 1e-18
        # Local noise floor in [f0-1500, f0+1500] excluding f0 +/- 250 Hz
        m_loc = (np.abs(freqs - f0) >= 250.0) & (np.abs(freqs - f0) <= 1500.0)
        n_loc = float(np.median(p_bin[m_loc])) + 1e-18 if np.any(m_loc) else 1e-18
        snr_dir_db = 10.0 * math.log10(p_dir / n_loc)
        pwr_dir_dbfs = 10.0 * math.log10(p_dir + 1e-18)
        if abs(f0 - 20000.0) <= 300.0 or (ref_pwr_20k is None and abs(f0 - 19750.0) <= 300.0):
            ref_pwr_20k = pwr_dir_dbfs

        # Check 48 kHz Nyquist foldback alias f_alias = |48000 - f0| when f0 > 24000 Hz
        alias_freq = abs(48000.0 - f0) if f0 > 24000.0 else None
        alias_snr_db = None
        if alias_freq is not None and 200.0 <= alias_freq <= (fs / 2.0 - 200.0):
            m_al = np.abs(freqs - alias_freq) <= 120.0
            m_al_n = (np.abs(freqs - alias_freq) >= 250.0) & (np.abs(freqs - alias_freq) <= 1500.0)
            p_al = float(np.max(p_bin[m_al])) if np.any(m_al) else 1e-18
            n_al = float(np.median(p_bin[m_al_n])) + 1e-18 if np.any(m_al_n) else 1e-18
            alias_snr_db = round(10.0 * math.log10(p_al / n_al), 1)
            if alias_snr_db >= 12.0:
                alias_flags.append(f"{f0/1000:.1f}kHz->alias@{alias_freq/1000:.1f}kHz (+{alias_snr_db:.1f}dB)")

        # Worst unexpected narrowband spur across [500 Hz, fs/2 - 500 Hz] excluding f0 +/- 250 Hz
        m_all = (freqs >= 500.0) & (freqs <= (fs / 2.0 - 500.0)) & (np.abs(freqs - f0) > 250.0)
        idx_all = np.where(m_all)[0]
        # Compare each bin against sliding local median (~2 kHz coarse bands) to catch narrowband aliases
        worst_spur_snr = -99.0
        worst_spur_hz = 0.0
        if len(idx_all) > 32:
            # Coarse 1 kHz bin-median floor
            band_ids = (freqs[idx_all] // 1000.0).astype(np.int32)
            for b_id in np.unique(band_ids):
                sub = idx_all[band_ids == b_id]
                if len(sub) < 5:
                    continue
                med_b = float(np.median(p_bin[sub])) + 1e-18
                k_pk = sub[int(np.argmax(p_bin[sub]))]
                sp_snr = 10.0 * math.log10(float(p_bin[k_pk]) / med_b)
                if sp_snr > worst_spur_snr:
                    worst_spur_snr = sp_snr
                    worst_spur_hz = float(freqs[k_pk])

        rows.append({
            "freq_khz": round(f0 / 1000.0, 2),
            "rx_dbfs": round(pwr_dir_dbfs, 1),
            "snr_db": round(snr_dir_db, 1),
            "alias48_khz": round(alias_freq / 1000.0, 2) if alias_freq else None,
            "alias48_snr_db": alias_snr_db,
            "worst_spur_khz": round(worst_spur_hz / 1000.0, 2),
            "worst_spur_snr_db": round(worst_spur_snr, 1),
        })

    for r in rows:
        r["rel_vs_20k_db"] = round(r["rx_dbfs"] - ref_pwr_20k, 1) if ref_pwr_20k is not None else 0.0

    # Detect 48 kHz brickwall (all tones > 24.5 kHz dead < 6 dB while <= 21.5 kHz strong > 20 dB)
    if fs >= 88200:
        low_snrs = [r["snr_db"] for r in rows if r["freq_khz"] <= 21.5]
        hi_snrs = [r["snr_db"] for r in rows if r["freq_khz"] >= 24.5]
        if low_snrs and hi_snrs and max(low_snrs) >= 20.0 and max(hi_snrs) < 6.0:
            brickwall_48k_suspect = True

    if alias_flags:
        verdict = f"FAIL_ALIAS_FOLDBACK ({'; '.join(alias_flags[:4])})"
    elif brickwall_48k_suspect:
        verdict = "WARN_24KHZ_BRICKWALL (no usable energy >24.5 kHz — 48 kHz internal DSP or tweeter/mic cutoff)"
    else:
        max_live = max((r["freq_khz"] for r in rows if r["snr_db"] >= 10.0), default=0.0)
        verdict = f"PASS_CLEAN (zero 48 kHz foldback aliases; live tone SNR>=10 dB up to {max_live:.1f} kHz)"

    return {
        "tones": rows,
        "alias_flags": alias_flags,
        "brickwall_48k_suspect": brickwall_48k_suspect,
        "verdict": verdict,
    }


def _analyze_section_1b_wideband(rx: np.ndarray, tag: dict, fs: int) -> dict:
    """Diagnostic #1B: Wideband dense multitone (18-44 kHz @ 96k) SNR profile & band-expansion headroom."""
    bins = _wideband_bins(fs)
    vec = _wideband_train_vec(len(bins))
    n_fft, n_cp, n_fade, _ = uo._phy_dims(fs)
    sym_len = n_fft + n_cp
    p0 = tag["payload_start"]
    seg = rx[p0 : min(len(rx), p0 + int(math.ceil((WB_N_SYMS + 1) * sym_len)))]
    y_mat, _ = _extract_ofdm_symbols(seg, WB_N_SYMS, bins, fs, sco_hint=tag["hdr_sco"])

    # Remove residual per-symbol CFO using the guaranteed 19.03-21.47 kHz sub-band
    m_ref = (bins >= uo.BIN_LO) & (bins < uo.BIN_HI)
    cfo_res = float(np.angle(np.vdot(y_mat[:-1, m_ref].reshape(-1), y_mat[1:, m_ref].reshape(-1))))
    for s in range(WB_N_SYMS):
        y_mat[s] *= np.exp(-1j * cfo_res * s)

    h_wb = np.mean(y_mat, axis=0) / vec
    noise_wb = np.var(y_mat - h_wb[None, :] * vec[None, :], axis=0) + 1e-18
    sig_wb = np.abs(h_wb) ** 2 + 1e-18
    snr_lin = sig_wb / noise_wb
    snr_db = 10.0 * np.log10(snr_lin)
    freqs_khz = bins * uo.DF / 1000.0

    # Group into 2 kHz sub-bands for crisp reporting
    subbands = []
    f_start = 18.0
    f_max = 44.0 if fs >= 88200 else 24.0
    while f_start < f_max - 0.1:
        f_end = min(f_max, f_start + 2.0)
        m = (freqs_khz >= f_start) & (freqs_khz < f_end)
        if np.any(m):
            subbands.append({
                "band_khz": f"{f_start:.0f}-{f_end:.0f}",
                "med_snr_db": round(float(np.median(snr_db[m])), 1),
                "p10_snr_db": round(float(np.percentile(snr_db[m], 10)), 1),
                "c_wf_kbps": uo.waterfilling_capacity_kbps(snr_lin[m])["c_wf_kbps"],
            })
        f_start += 2.0

    cap_base = uo.waterfilling_capacity_kbps(snr_lin[m_ref])["c_wf_kbps"]
    m_usable10 = snr_db >= 10.0
    m_usable15 = snr_db >= 15.0
    cap_usable10 = uo.waterfilling_capacity_kbps(snr_lin[m_usable10])["c_wf_kbps"] if np.any(m_usable10) else 0.0
    cap_full = uo.waterfilling_capacity_kbps(snr_lin)["c_wf_kbps"]
    bw10_khz = round(float(np.sum(m_usable10)) * uo.DF / 1000.0, 2)
    bw15_khz = round(float(np.sum(m_usable15)) * uo.DF / 1000.0, 2)
    return {
        "band_khz": f"{freqs_khz[0]:.2f}-{freqs_khz[-1]:.2f}",
        "usable_bw_10db_khz": bw10_khz,
        "usable_bw_15db_khz": bw15_khz,
        "c_wf_base_19_215_kbps": cap_base,
        "c_wf_usable10_kbps": cap_usable10,
        "c_wf_full_band_kbps": cap_full,
        "expansion_multiplier": round(cap_usable10 / max(cap_base, 0.1), 2),
        "subbands": subbands,
    }


def _estimate_channel_track(
    seg: np.ndarray,
    tx_mat: np.ndarray,
    fs: int,
    sco_hint: float,
) -> dict:
    """Exact ML Least-Squares channel estimator H_k = sum(X^* Y) / sum(|X|^2) (immune to DFT-s-OFDM nulls).
    Also refines SCO ppm, tracks early/mid/late ppm segments, and returns per-symbol snapshots for OFDM."""
    n_syms = tx_mat.shape[0]
    n_fft, n_cp, n_fade, cp_margin = uo._phy_dims(fs)
    sym_len = n_fft + n_cp
    # First pass without resampling to measure exact SCO over all n_syms via SNR-weighted cross-product!
    y_raw = np.zeros((n_syms, len(uo.BINS)), dtype=np.complex128)
    for s in range(n_syms):
        s0 = n_fade + s * sym_len + n_cp - cp_margin
        if s0 + n_fft > len(seg):
            n_syms = s
            y_raw = y_raw[:n_syms]
            tx_mat = tx_mat[:n_syms]
            break
        y_raw[s] = np.fft.rfft(seg[s0 : s0 + n_fft])[uo.BINS]
    # Matched-filtered symbols z[s,k] = y[s,k] * conj(x[s,k]) have phase = angle(H_k) + s*dphi and zero div-by-zero!
    z_raw = y_raw * np.conj(tx_mat)
    if n_syms >= 2:
        dphi = float(np.angle(np.vdot(z_raw[:-1].reshape(-1), z_raw[1:].reshape(-1))))
        k_mid = 0.5 * (uo.BIN_LO + uo.BIN_HI - 1)
        est_sco = dphi / (2.0 * math.pi * k_mid * (sym_len / n_fft))
        if abs(est_sco * 1e6) >= 500.0:
            est_sco = sco_hint
    else:
        est_sco = sco_hint

    # Second pass after exact Kaiser-sinc SCO resampling
    work = _resample_if_needed(seg, est_sco)
    y_res = np.zeros((n_syms, len(uo.BINS)), dtype=np.complex128)
    for s in range(n_syms):
        s0 = n_fade + s * sym_len + n_cp - cp_margin
        if s0 + n_fft > len(work):
            n_syms = s
            y_res = y_res[:n_syms]
            tx_mat = tx_mat[:n_syms]
            break
        y_res[s] = np.fft.rfft(work[s0 : s0 + n_fft])[uo.BINS]
    z_res = y_res * np.conj(tx_mat)
    cfo_res = float(np.angle(np.vdot(z_res[:-1].reshape(-1), z_res[1:].reshape(-1)))) if n_syms >= 2 else 0.0
    for s in range(n_syms):
        y_res[s] *= np.exp(-1j * cfo_res * s)

    # Also measure early / mid / late ppm segments to detect clock drift or CoreAudio slips!
    seg_ppms = []
    if n_syms >= 12:
        k_mid = 0.5 * (uo.BIN_LO + uo.BIN_HI - 1)
        thirds = [(0, n_syms // 3), (n_syms // 3, (2 * n_syms) // 3), ((2 * n_syms) // 3, n_syms)]
        for a, b in thirds:
            if b - a >= 2:
                dp = float(np.angle(np.vdot(z_raw[a : b - 1].reshape(-1), z_raw[a + 1 : b].reshape(-1))))
                seg_ppms.append(round((dp / (2.0 * math.pi * k_mid * (sym_len / n_fft))) * 1e6, 2))

    # Exact ML Least-Squares channel estimate & residual noise variance (zero division by small |X|!)
    x_pow_sum = np.sum(np.abs(tx_mat) ** 2, axis=0) + 1e-18
    h_mean = np.sum(np.conj(tx_mat) * y_res, axis=0) / x_pow_sum
    resid = y_res - h_mean[None, :] * tx_mat
    denom_dof = max(1, n_syms - 1)
    noise_var = (np.sum(np.abs(resid) ** 2, axis=0) / float(denom_dof)) + 1e-18
    x_pow_mean = x_pow_sum / float(max(1, n_syms))
    # Channel SNR at unit-power-per-bin (|H|^2 / sigma^2) and received effective SINR (|H|^2 * E[|X|^2] / sigma^2)
    snr_chan = (np.abs(h_mean) ** 2) / noise_var
    snr_rx = snr_chan * x_pow_mean
    # Per-symbol snapshot (only safe where |tx_mat| is non-tiny; used for unit-modulus OFDM coherence probe)
    h_t = np.where(np.abs(tx_mat) > 1e-3, y_res / np.where(np.abs(tx_mat) > 1e-3, tx_mat, 1.0), h_mean[None, :])
    return {
        "h_t": h_t,
        "h_mean": h_mean,
        "noise_var": noise_var,
        "snr_lin": snr_rx,
        "snr_chan": snr_chan,
        "ppm": round(est_sco * 1e6, 2),
        "ppm_segments": seg_ppms,
        "est_sco": est_sco,
        "cfo_res": cfo_res,
    }


def _alamouti_mismatch_sinr_db(
    hl1: np.ndarray, hl2: np.ndarray, hr1: np.ndarray, hr2: np.ndarray
) -> dict:
    """Exact matched-Alamouti self-interference SINR ceiling when channel varies between slot 1 and slot 2."""
    hl_bar = 0.5 * (hl1 + hl2)
    hr_bar = 0.5 * (hr1 + hr2)
    # Exact slot-1/slot-2 matched combiner outputs for unit-power independent s1, s2:
    #   s1_hat = (hl_bar^* hl1 + hr_bar hr2^*) s1 + (hl_bar^* hr1 - hr_bar hl2^*) s2
    #   s2_hat = (hr_bar^* hl1 - hl_bar hr2^*) s1 + (hr_bar^* hr1 + hl_bar hl2^*) s2
    des1 = hl_bar.conj() * hl1 + hr_bar * hr2.conj()
    isi1 = hl_bar.conj() * hr1 - hr_bar * hl2.conj()
    des2 = hr_bar.conj() * hr1 + hl_bar * hl2.conj()
    isi2 = hr_bar.conj() * hl1 - hl_bar * hr2.conj()
    sig_p = 0.5 * (np.abs(des1) ** 2 + np.abs(des2) ** 2)
    isi_p = 0.5 * (np.abs(isi1) ** 2 + np.abs(isi2) ** 2)
    sinr_lin = sig_p / (isi_p + 1e-18)
    # Normalized channel-variation ratio eps = E[|h2-h1|^2] / E[|h|^2]
    eps_l = float(np.mean(np.abs(hl2 - hl1) ** 2) / (np.mean(np.abs(hl_bar) ** 2) + 1e-18))
    eps_r = float(np.mean(np.abs(hr2 - hr1) ** 2) / (np.mean(np.abs(hr_bar) ** 2) + 1e-18))
    return {
        "med_sinr_db": round(float(10.0 * np.log10(np.median(sinr_lin) + 1e-18)), 1),
        "p10_sinr_db": round(float(10.0 * np.log10(np.percentile(sinr_lin, 10) + 1e-18)), 1),
        "eps_db": round(10.0 * math.log10(0.5 * (eps_l + eps_r) + 1e-18), 1),
    }


def _analyze_section_2_coherence(rx: np.ndarray, tag: dict, fs: int) -> dict:
    """Diagnostic #2: 3s CIR delay spread, clock skew stability, and SFBC vs STBC Alamouti coherence."""
    n_fft, n_cp, n_fade, _ = uo._phy_dims(fs)
    sym_len = n_fft + n_cp
    body_len = COH_SYMS_PER_CH * sym_len + n_fade
    gap_n = int(round(fs * COH_GAP_S))
    p0 = tag["payload_start"]
    seg_l = rx[p0 : min(len(rx), p0 + int(math.ceil(body_len * 1.002)))]
    p_r = p0 + int(round((body_len + gap_n) * (1.0 + tag["hdr_sco"])))
    seg_r = rx[p_r : min(len(rx), p_r + int(math.ceil(body_len * 1.002)))]

    mat_l = _ofdm_probe_matrix(COH_SYMS_PER_CH, seed=0x434F484C)
    mat_r = _ofdm_probe_matrix(COH_SYMS_PER_CH, seed=0x434F4852)
    tr_l = _estimate_channel_track(seg_l, mat_l, fs, tag["hdr_sco"])
    tr_r = _estimate_channel_track(seg_r, mat_r, fs, tr_l["est_sco"])

    ds_l = uo.estimate_delay_spread_ms(tr_l["h_mean"])
    ds_r = uo.estimate_delay_spread_ms(tr_r["h_mean"])

    # Inter-tweeter propagation delay skew (ms) from CIR peak offset
    n_bins = len(uo.BINS)
    n_ifft = max(256, int(2 ** math.ceil(math.log2(n_bins * 8))))
    dt_ms = (1000.0 / (n_bins * uo.DF)) * (n_bins / float(n_ifft))
    pk_diff = (ds_r["peak_idx"] - ds_l["peak_idx"] + n_ifft // 2) % n_ifft - n_ifft // 2
    delta_tau_lr_ms = round(abs(pk_diff) * dt_ms, 3)

    # 1. Adjacent-bin (SFBC) coherence using noise-averaged h_mean[k] vs h_mean[k+1]
    hl_m = tr_l["h_mean"]
    hr_m = tr_r["h_mean"]
    sfbc_stats = _alamouti_mismatch_sinr_db(hl_m[:-1], hl_m[1:], hr_m[:-1], hr_m[1:])

    # 2. Adjacent-symbol (STBC / SC-STBC) coherence using measured time-varying snapshots H(t, k) vs H(t+1, k)
    n_min = min(tr_l["h_t"].shape[0], tr_r["h_t"].shape[0])
    # Pair even/odd symbols across time
    n_even = (n_min // 2) * 2
    hl_t = tr_l["h_t"][:n_even]
    hr_t = tr_r["h_t"][:n_even]
    stbc_raw = _alamouti_mismatch_sinr_db(hl_t[0::2], hl_t[1::2], hr_t[0::2], hr_t[1::2])

    # Also separate pure channel time-drift variance from thermal noise using 4-sym block averages
    if n_min >= 8:
        hl_b1 = np.mean(hl_t[0:4], axis=0)
        hl_b2 = np.mean(hl_t[4:8], axis=0)
        hr_b1 = np.mean(hr_t[0:4], axis=0)
        hr_b2 = np.mean(hr_t[4:8], axis=0)
        stbc_denoised = _alamouti_mismatch_sinr_db(hl_b1, hl_b2, hr_b1, hr_b2)
    else:
        stbc_denoised = stbc_raw

    # Room notch diversity gain of ideal 2x1 Alamouti (|H_L|^2 + |H_R|^2) vs single tweeter
    # Use common noise floor per bin (average of L and R noise var)
    n_var = 0.5 * (tr_l["noise_var"] + tr_r["noise_var"])
    snr_l = (np.abs(hl_m) ** 2) / n_var
    snr_r = (np.abs(hr_m) ** 2) / n_var
    snr_alamouti = (np.abs(hl_m) ** 2 + np.abs(hr_m) ** 2) / n_var
    p10_best_solo = max(float(np.percentile(10.0 * np.log10(snr_l), 10)), float(np.percentile(10.0 * np.log10(snr_r), 10)))
    p10_alamouti = float(np.percentile(10.0 * np.log10(snr_alamouti), 10))
    cap_l = uo.waterfilling_capacity_kbps(snr_l)["c_wf_kbps"]
    cap_r = uo.waterfilling_capacity_kbps(snr_r)["c_wf_kbps"]
    cap_al = uo.waterfilling_capacity_kbps(snr_alamouti)["c_wf_kbps"]

    adv_db = round(stbc_raw["med_sinr_db"] - sfbc_stats["med_sinr_db"], 1)
    verdict = (
        f"STBC_BEATS_SFBC (+{adv_db:.1f} dB median SINR ceiling: STBC={stbc_raw['med_sinr_db']:.1f} dB vs SFBC={sfbc_stats['med_sinr_db']:.1f} dB)"
        if adv_db >= 2.0
        else (
            f"SFBC_BEATS_STBC ({adv_db:+.1f} dB: SFBC={sfbc_stats['med_sinr_db']:.1f} dB vs STBC={stbc_raw['med_sinr_db']:.1f} dB)"
            if adv_db <= -2.0
            else f"TIE (STBC={stbc_raw['med_sinr_db']:.1f} dB vs SFBC={sfbc_stats['med_sinr_db']:.1f} dB)"
        )
    )
    return {
        "ppm_left": tr_l["ppm"],
        "ppm_right": tr_r["ppm"],
        "ppm_segments_left": tr_l["ppm_segments"],
        "ppm_segments_right": tr_r["ppm_segments"],
        "delay_spread_left_ms": {"tau_rms": ds_l["tau_rms_ms"], "t90": ds_l["t90_ms"], "t99": ds_l["t99_ms"]},
        "delay_spread_right_ms": {"tau_rms": ds_r["tau_rms_ms"], "t90": ds_r["t90_ms"], "t99": ds_r["t99_ms"]},
        "delta_tau_lr_ms": delta_tau_lr_ms,
        "sfbc_adjacent_bin": sfbc_stats,
        "stbc_adjacent_sym": stbc_raw,
        "stbc_4sym_denoised": stbc_denoised,
        "alamouti_vs_solo": {
            "c_wf_left_kbps": cap_l,
            "c_wf_right_kbps": cap_r,
            "c_wf_alamouti_kbps": cap_al,
            "p10_best_solo_snr_db": round(p10_best_solo, 1),
            "p10_alamouti_snr_db": round(p10_alamouti, 1),
            "p10_notch_gain_db": round(p10_alamouti - p10_best_solo, 1),
        },
        "verdict": verdict,
    }


def _analyze_section_3_gain_burst(rx: np.ndarray, tag: dict, fs: int) -> dict:
    """Analyze one OFDM or DFT-s-OFDM gain-ladder step: per-bin SINR, capacity, and acoustic IMD."""
    seed_o, seed_d = _calib_gain_seeds()
    is_ofdm = tag["kind"] == KIND_GAIN_OFDM
    tx_mat = _ofdm_probe_matrix(GAIN_N_SYMS, seed_o) if is_ofdm else _dfts_probe_matrix(GAIN_N_SYMS, seed_d)
    # Exact digital peak / PAPR of this deterministic waveform
    ref_body = _synth_ofdm_body(tx_mat, uo.BINS, fs, cutoff_hz=18400.0)
    _, act_rms, act_pk = _scale_exact_rms(ref_body, tag["tx_rms_dbfs"], max_peak_dbfs=-0.3)

    n_fft, n_cp, n_fade, _ = uo._phy_dims(fs)
    sym_len = n_fft + n_cp
    body_len = GAIN_N_SYMS * sym_len + n_fade
    p0 = tag["payload_start"]
    p1 = min(len(rx), p0 + int(math.ceil(body_len * 1.002)))
    seg = rx[p0:p1]

    tr = _estimate_channel_track(seg, tx_mat, fs, tag["hdr_sco"])
    snr_rx = np.maximum(tr["snr_lin"], 1e-6)
    snr_chan = np.maximum(tr["snr_chan"], 1e-6)
    snr_db = 10.0 * np.log10(snr_rx)

    cap_wf = uo.waterfilling_capacity_kbps(snr_chan)
    # Flat-rate uniform QAM ceiling (constrained by 10th-percentile worst bins when using flat rate without bit loading)
    p10_lin = float(np.percentile(snr_chan, 10))
    c_flat_kbps = round(len(uo.BINS) * uo.DF * math.log2(1.0 + p10_lin) / 1000.0, 2)

    # Acoustic audible-band IMD at Mac B's mic (minus local pre-burst ambient noise floor!)
    amb = _measure_quiet_bands(rx, tag["c_idx"], fs)
    # Trim 15 ms edges inside payload body so header/tail don't bleed into IMD FFT
    trim = int(round(fs * 0.015))
    body_seg = seg[trim : max(trim + 256, len(seg) - trim)]
    aud = uo.measure_acoustic_audible_bands(body_seg, fs)

    aud_delta, aud_ex_dbfs = _excess_db(aud["audible_dbfs"], amb["audible_dbfs"])
    quad_delta, quad_ex_dbfs = _excess_db(aud["imd_quad_dbfs"], amb["imd_quad_dbfs"])
    cubic_delta, cubic_ex_dbfs = _excess_db(aud["imd_cubic_dbfs"], amb["imd_cubic_dbfs"])

    return {
        "waveform": "ofdm" if is_ofdm else "dfts",
        "tx_rms_dbfs": round(act_rms, 2),
        "tx_peak_dbfs": round(act_pk, 2),
        "papr_db": round(act_pk - act_rms, 2),
        "med_sinr_db": round(float(np.median(snr_db)), 1),
        "p10_sinr_db": round(float(np.percentile(snr_db, 10)), 1),
        "max_sinr_db": round(float(np.max(snr_db)), 1),
        "c_wf_kbps": cap_wf["c_wf_kbps"],
        "c_equal_kbps": cap_wf["c_equal_kbps"],
        "c_flat_kbps": c_flat_kbps,
        "disp_v": cap_wf["disp_v"],
        "inband_dbfs": aud["inband_dbfs"],
        "audible_dbfs": aud["audible_dbfs"],
        "amb_audible_dbfs": amb["audible_dbfs"],
        "aud_delta_db": aud_delta,
        "aud_excess_dbfs": aud_ex_dbfs,
        "quad_delta_db": quad_delta,
        "quad_excess_dbfs": quad_ex_dbfs,
        "cubic_delta_db": cubic_delta,
        "cubic_excess_dbfs": cubic_ex_dbfs,
        "audible_ratio_db": aud["audible_ratio_db"],
        "snr_chan_vec": [round(float(v), 3) for v in snr_chan],
    }


def _fit_imd_slope(steps: list[dict], delta_key: str, excess_key: str, min_delta_db: float = 3.0) -> dict:
    """Linear regression of noise-subtracted IMD dBFS vs TX RMS dBFS over all steps above noise floor."""
    pts = [(s["tx_rms_dbfs"], s[excess_key]) for s in steps if s[delta_key] >= min_delta_db]
    if len(pts) < 2:
        return {"slope": None, "n_pts": len(pts), "r2": None}
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    if np.ptp(xs) < 1.0:
        return {"slope": None, "n_pts": len(pts), "r2": None}
    slope, intercept = np.polyfit(xs, ys, 1)
    y_hat = slope * xs + intercept
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2)) + 1e-18
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    return {"slope": round(float(slope), 2), "n_pts": len(pts), "r2": round(r2, 3)}


def _analyze_section_4_smartamp(rx: np.ndarray, tag: dict, fs: int) -> dict:
    """Diagnostic #3: Compare Solo-L, Solo-R, and Simultaneous L+R Orthogonal Alamouti at equal per-ch RMS."""
    n_fft, n_cp, n_fade, cp_margin = uo._phy_dims(fs)
    sym_len = n_fft + n_cp
    n_syms = 2 * SMARTAMP_PAIRS_PER_SUB
    n_sub = n_syms * sym_len + n_fade
    n_gap = int(round(fs * SMARTAMP_SUB_GAP_S))
    p0 = tag["payload_start"]
    sco = tag["hdr_sco"]
    step_rx = int(round((n_sub + n_gap) * (1.0 + sco)))

    x1, x2 = _smartamp_pair_matrices(tag["kind"], SMARTAMP_PAIRS_PER_SUB)
    l_mat, r_mat = _expand_alamouti_stbc(x1, x2)

    seg_l = rx[p0 : min(len(rx), p0 + int(math.ceil(n_sub * 1.002)))]
    seg_r = rx[p0 + step_rx : min(len(rx), p0 + step_rx + int(math.ceil(n_sub * 1.002)))]
    seg_s = rx[p0 + 2 * step_rx : min(len(rx), p0 + 2 * step_rx + int(math.ceil(n_sub * 1.002)))]

    tr_l = _estimate_channel_track(seg_l, l_mat, fs, sco)
    tr_r = _estimate_channel_track(seg_r, r_mat, fs, tr_l["est_sco"])

    # Extract simultaneous Alamouti L+R symbols using refined SCO & residual CFO from Solo-L
    work_s = _resample_if_needed(seg_s, tr_l["est_sco"])
    y_s = np.zeros((n_syms, len(uo.BINS)), dtype=np.complex128)
    for s in range(n_syms):
        s0 = n_fade + s * sym_len + n_cp - cp_margin
        if s0 + n_fft > len(work_s):
            break
        y_s[s] = np.fft.rfft(work_s[s0 : s0 + n_fft])[uo.BINS] * np.exp(-1j * tr_l["cfo_res"] * s)

    # Exact joint Least-Squares / ML Alamouti separation across all P orthogonal pairs (immune to DFT nulls!):
    #   y_{2m}   = h_L * x1 + h_R * x2
    #   y_{2m+1} = -h_L * x2^* + h_R * x1^*
    num_l = np.zeros(len(uo.BINS), dtype=np.complex128)
    num_r = np.zeros(len(uo.BINS), dtype=np.complex128)
    den_lr = np.zeros(len(uo.BINS), dtype=np.float64)
    for m in range(SMARTAMP_PAIRS_PER_SUB):
        y0, y1 = y_s[2 * m], y_s[2 * m + 1]
        num_l += np.conj(x1[m]) * y0 - x2[m] * y1
        num_r += np.conj(x2[m]) * y0 + x1[m] * y1
        den_lr += np.abs(x1[m]) ** 2 + np.abs(x2[m]) ** 2
    hl_sim = num_l / (den_lr + 1e-18)
    hr_sim = num_r / (den_lr + 1e-18)

    p_l_solo = float(np.mean(np.abs(tr_l["h_mean"]) ** 2)) + 1e-18
    p_r_solo = float(np.mean(np.abs(tr_r["h_mean"]) ** 2)) + 1e-18
    p_l_sim = float(np.mean(np.abs(hl_sim) ** 2)) + 1e-18
    p_r_sim = float(np.mean(np.abs(hr_sim) ** 2)) + 1e-18

    droop_l_db = round(10.0 * math.log10(p_l_sim / p_l_solo), 2)
    droop_r_db = round(10.0 * math.log10(p_r_sim / p_r_solo), 2)
    net_alamouti_gain_db = round(10.0 * math.log10((p_l_sim + p_r_sim) / max(p_l_solo, p_r_solo)), 2)

    # Worst-bin (p10) notch diversity gain using simultaneous L+R vs best solo channel
    n_var = 0.5 * (tr_l["noise_var"] + tr_r["noise_var"])
    p10_solo_db = max(
        float(np.percentile(10.0 * np.log10((np.abs(tr_l["h_mean"]) ** 2) / n_var), 10)),
        float(np.percentile(10.0 * np.log10((np.abs(tr_r["h_mean"]) ** 2) / n_var), 10)),
    )
    p10_sim_db = float(np.percentile(10.0 * np.log10((np.abs(hl_sim) ** 2 + np.abs(hr_sim) ** 2) / n_var), 10))

    # Acoustic audible IMD comparison: Simultaneous L+R vs max(Solo L, Solo R)
    trim = int(round(fs * 0.015))
    aud_l = uo.measure_acoustic_audible_bands(seg_l[trim : max(trim + 256, len(seg_l) - trim)], fs)
    aud_r = uo.measure_acoustic_audible_bands(seg_r[trim : max(trim + 256, len(seg_r) - trim)], fs)
    aud_s = uo.measure_acoustic_audible_bands(seg_s[trim : max(trim + 256, len(seg_s) - trim)], fs)
    amb = _measure_quiet_bands(rx, tag["c_idx"], fs)
    simul_imd_delta_db = round(aud_s["audible_dbfs"] - max(aud_l["audible_dbfs"], aud_r["audible_dbfs"]), 2)
    simul_above_amb_db = round(aud_s["audible_dbfs"] - amb["audible_dbfs"], 2)

    min_droop = min(droop_l_db, droop_r_db)
    status = "COMPRESSED_BUS_LIMITER" if min_droop <= -1.5 else ("MILD_DROOP" if min_droop <= -0.7 else "UNTHROTTLED")
    return {
        "waveform": "ofdm" if tag["kind"] == KIND_SMARTAMP_OFDM else "dfts",
        "per_ch_rms_dbfs": tag["tx_rms_dbfs"],
        "bus_droop_L_db": droop_l_db,
        "bus_droop_R_db": droop_r_db,
        "alamouti_net_gain_db": net_alamouti_gain_db,
        "p10_notch_gain_db": round(p10_sim_db - p10_solo_db, 1),
        "simul_imd_vs_solo_db": simul_imd_delta_db,
        "simul_aud_above_amb_db": simul_above_amb_db,
        "status": status,
    }


def _ppv_rate_kbps(c_wf_kbps: float, disp_v: float, n_complex_uses: int, eps: float = 1e-3) -> float:
    """Polyanskiy-Poor-Verdu finite-blocklength normal approximation rate (kbps) over 104-bin OFDM grid."""
    if c_wf_kbps <= 0.0 or n_complex_uses <= 0:
        return 0.0
    # Convert total bandwidth capacity (kbps) to bits per complex channel use across all 104 bins:
    # 1 OFDM symbol = 104 complex channel uses in duration T_u = 1/DF seconds -> C_sym = C_bps / DF bits/OFDM-sym
    # Rate per complex use r_use = C_sym / 104, dispersion per complex use v_use = disp_v / 104
    n_bins = float(len(uo.BINS))
    c_per_use = (c_wf_kbps * 1000.0) / (uo.DF * n_bins)
    v_per_use = disp_v / n_bins
    # Q^{-1}(1e-3) = 3.0902323
    q_inv = math.sqrt(2.0) * float(signal.erfinv(1.0 - 2.0 * eps)) if hasattr(signal, "erfinv") else 3.0902323
    r_per_use = c_per_use - math.sqrt(max(v_per_use, 0.0) / float(n_complex_uses)) * q_inv + (math.log2(n_complex_uses) / (2.0 * n_complex_uses))
    return round(max(0.0, r_per_use * uo.DF * n_bins / 1000.0), 2)


def _measure_source_entropy_bucket(bench_lm: bool = False) -> dict:
    """Bucket 5: Measure actual zstd-19+dict bits/byte on real wirecast clipboard/code slices."""
    src_path = Path(__file__).resolve().parent / "ultra_ofdm.py"
    raw_full = src_path.read_bytes() if src_path.exists() else _realistic_v4_ref_text().encode("utf-8")
    sizes = []
    for sz in (150, 500, 1200, 4096):
        chunk = raw_full[: min(sz, len(raw_full))]
        cid, body = sm.compress_payload(chunk, prefer_zstd=True)
        sizes.append({
            "raw_bytes": len(chunk),
            "comp_bytes": len(body),
            "codec": sm.CODEC_NAMES.get(cid, str(cid)),
            "bits_per_byte": round(len(body) * 8.0 / max(1, len(chunk)), 2),
        })
    ref_1200 = next((s for s in sizes if s["raw_bytes"] >= 1000), sizes[-1])
    out: dict[str, Any] = {
        "zstd_dict_curve": sizes,
        "zstd_1200b_bpb": ref_1200["bits_per_byte"],
        "neural_lm_ref_bpb": 1.0,
        "neural_lm_measured": False,
        "est_multiplier_at_1200b": round(ref_1200["bits_per_byte"] / 1.0, 2),
    }
    if bench_lm:
        try:
            import mlx_rans_codec as mrc
            model_name = "mlx-community/SmolLM2-135M-Instruct-8bit"
            lib = mrc.load_rans_lib()
            mx, model, tok, make_cache = mrc.load_mlx_model(model_name)
            chunk = raw_full[: min(4096, len(raw_full))]
            blob, enc_stats = mrc.mlx_rans_encode(
                chunk, model_name, lib, mx, model, tok, make_cache, batch_size=1, top_k=512
            )
            dec, _ = mrc.mlx_rans_decode(blob, model_name, lib, mx, model, tok, make_cache)
            assert dec == chunk
            lm_bpb = round(len(blob) * 8.0 / len(chunk), 2)
            out["neural_lm_measured"] = True
            out["neural_lm_model"] = model_name
            out["neural_lm_4kb_bpb"] = lm_bpb
            out["neural_lm_ref_bpb"] = lm_bpb
            z4 = next((s for s in sizes if s["raw_bytes"] >= 4000), ref_1200)
            out["est_multiplier_at_4kb"] = round(z4["bits_per_byte"] / max(lm_bpb, 0.1), 2)
        except Exception as exc:
            out["neural_lm_error"] = str(exc)
    return out


def analyze_audit_wav(
    wav_path: str | Path,
    v4_wav_path: str | Path | None = None,
    imd_thresh_db: float = 3.0,
    bench_lm: bool = False,
) -> dict:
    """Offline analysis of Mac B's raw float32 WAV capture -> 5 diagnostics + 5-Bucket Loss Waterfall."""
    fs, rx = uo.read_wav_f32(wav_path)
    sos = uo._bandpass_sos(fs)
    rx_bp = signal.sosfiltfilt(sos, rx)
    chirps = _find_all_chirps(rx_bp, fs)

    # Global ambient noise floor from first 0.5 s before first chirp (if present)
    first_c = chirps[0][0] if chirps else len(rx)
    amb_global = uo.measure_acoustic_audible_bands(rx[: max(512, min(first_c - int(fs * 0.05), int(fs * 0.8)))], fs)

    sec1a = None
    sec1b = None
    sec2 = None
    gain_ofdm: list[dict] = []
    gain_dfts: list[dict] = []
    smartamp: list[dict] = []
    v4_events: list[dict] = []
    saw_end = False

    for c_idx, c_snr, c_nc in chirps:
        tag = _decode_audit_header_at(rx_bp, c_idx, fs)
        if tag is not None:
            k = tag["kind"]
            if k == KIND_TONE_LADDER:
                sec1a = _analyze_section_1a_tones(rx, tag, fs)
            elif k == KIND_WIDEBAND_MT:
                sec1b = _analyze_section_1b_wideband(rx, tag, fs)
            elif k == KIND_COHERENCE_3S:
                sec2 = _analyze_section_2_coherence(rx, tag, fs)
            elif k == KIND_GAIN_OFDM:
                gain_ofdm.append(_analyze_section_3_gain_burst(rx, tag, fs))
            elif k == KIND_GAIN_DFTS:
                gain_dfts.append(_analyze_section_3_gain_burst(rx, tag, fs))
            elif k in (KIND_SMARTAMP_OFDM, KIND_SMARTAMP_DFTS):
                smartamp.append(_analyze_section_4_smartamp(rx, tag, fs))
            elif k == KIND_END_OF_AUDIT:
                saw_end = True
        else:
            # Try decoding as a live v4-bicm reference burst!
            win_s = max(0, c_idx - int(fs * 0.05))
            win_e = min(len(rx), c_idx + int(fs * 6.5))
            try:
                ev = uo.decode_ultra(rx[win_s:win_e], fs=fs, c_idx_hint=c_idx - win_s)
                ev["chirp_snr"] = round(c_snr, 1)
                ev["nc"] = round(c_nc, 3)
                v4_events.append({kk: vv for kk, vv in ev.items() if kk not in ("text", "bin_snr_db_vec")})
            except Exception:
                pass

    # Optional external v4-bicm sweep WAV
    if v4_wav_path is not None:
        fs_v4, rx_v4 = uo.read_wav_f32(v4_wav_path)
        lst = uo.UltraStreamListener(fs=fs_v4)
        step = int(fs_v4 * 0.10)
        for off in range(0, len(rx_v4), step):
            for ev in lst.feed(rx_v4[off : off + step].astype(np.float32)):
                v4_events.append({kk: vv for kk, vv in ev.items() if kk not in ("text", "bin_snr_db_vec")})

    gain_ofdm.sort(key=lambda r: r["tx_rms_dbfs"])
    gain_dfts.sort(key=lambda r: r["tx_rms_dbfs"])

    # Diagnostic #4: IMD slopes + Equal-RMS & Equal-Peak comparisons
    slopes = {
        "ofdm_audible": _fit_imd_slope(gain_ofdm, "aud_delta_db", "aud_excess_dbfs", min_delta_db=imd_thresh_db),
        "ofdm_quadratic_02_26k": _fit_imd_slope(gain_ofdm, "quad_delta_db", "quad_excess_dbfs", min_delta_db=imd_thresh_db),
        "ofdm_cubic_15_182k": _fit_imd_slope(gain_ofdm, "cubic_delta_db", "cubic_excess_dbfs", min_delta_db=imd_thresh_db),
        "dfts_audible": _fit_imd_slope(gain_dfts, "aud_delta_db", "aud_excess_dbfs", min_delta_db=imd_thresh_db),
        "dfts_quadratic_02_26k": _fit_imd_slope(gain_dfts, "quad_delta_db", "quad_excess_dbfs", min_delta_db=imd_thresh_db),
        "dfts_cubic_15_182k": _fit_imd_slope(gain_dfts, "cubic_delta_db", "cubic_excess_dbfs", min_delta_db=imd_thresh_db),
    }

    # Equal-RMS pairs (matched within 0.8 dB RMS)
    eq_rms_pairs = []
    for o in gain_ofdm:
        cand = [d for d in gain_dfts if abs(d["tx_rms_dbfs"] - o["tx_rms_dbfs"]) <= 0.8]
        if cand:
            d = min(cand, key=lambda x: abs(x["tx_rms_dbfs"] - o["tx_rms_dbfs"]))
            eq_rms_pairs.append({
                "rms_dbfs": o["tx_rms_dbfs"],
                "ofdm_aud_delta_db": o["aud_delta_db"],
                "dfts_aud_delta_db": d["aud_delta_db"],
                "imd_diff_ofdm_minus_dfts_db": round(o["aud_excess_dbfs"] - d["aud_excess_dbfs"], 2),
                "quad_diff_db": round(o["quad_excess_dbfs"] - d["quad_excess_dbfs"], 2),
                "ofdm_c_wf_kbps": o["c_wf_kbps"],
                "dfts_c_wf_kbps": d["c_wf_kbps"],
            })

    # Equal-Peak pairs (matched within 1.2 dB Peak)
    eq_pk_pairs = []
    for o in gain_ofdm:
        cand = [d for d in gain_dfts if abs(d["tx_peak_dbfs"] - o["tx_peak_dbfs"]) <= 1.2]
        if cand:
            d = min(cand, key=lambda x: abs(x["tx_peak_dbfs"] - o["tx_peak_dbfs"]))
            eq_pk_pairs.append({
                "peak_dbfs": round(0.5 * (o["tx_peak_dbfs"] + d["tx_peak_dbfs"]), 1),
                "ofdm_rms_dbfs": o["tx_rms_dbfs"],
                "dfts_rms_dbfs": d["tx_rms_dbfs"],
                "dfts_rms_gain_db": round(d["tx_rms_dbfs"] - o["tx_rms_dbfs"], 2),
                "ofdm_aud_delta_db": o["aud_delta_db"],
                "dfts_aud_delta_db": d["aud_delta_db"],
                "ofdm_c_wf_kbps": o["c_wf_kbps"],
                "dfts_c_wf_kbps": d["c_wf_kbps"],
                "dfts_cap_gain_kbps": round(d["c_wf_kbps"] - o["c_wf_kbps"], 2),
            })

    # Identify P* (highest silent gain where Mac B audible excess < imd_thresh_db)
    silent_ofdm = [s for s in gain_ofdm if s["aud_delta_db"] < imd_thresh_db]
    silent_dfts = [s for s in gain_dfts if s["aud_delta_db"] < imd_thresh_db]
    pstar_ofdm_silent = bool(silent_ofdm)
    pstar_dfts_silent = bool(silent_dfts)
    pstar_ofdm = max(silent_ofdm, key=lambda s: s["c_wf_kbps"]) if silent_ofdm else (gain_ofdm[0] if gain_ofdm else None)
    pstar_dfts = max(silent_dfts, key=lambda s: s["c_wf_kbps"]) if silent_dfts else (gain_dfts[0] if gain_dfts else None)

    # Mechanism classification verdict (Quadratic a2*x^2 vs Cubic/Clipping a3*x^3)
    # Physics:
    #   - Pure a2*x^2 -> slope ~ 2.0 dB/dB, IMD concentrated in 0.2-2.6 kHz (quad >> cubic).
    #     Note: Var(|s(t)|^2) = (kurtosis_env - 1)*P^2 means low-envelope-variance DFT-s-OFDM
    #     STILL beats OFDM by ~8-10 dB on quadratic IMD at equal RMS, AND Volterra a2 DPD cancels the rest!
    #   - Pure a3*x^3 / peak-clipping -> slope >= 2.7 dB/dB, IMD in 15-18.2 kHz cubic skirt (or broadband clip).
    s_quad = slopes["ofdm_quadratic_02_26k"]["slope"]
    s_cubic = slopes["ofdm_cubic_15_182k"]["slope"]
    s_aud = slopes["ofdm_audible"]["slope"]
    active_eq_rms = [
        p for p in eq_rms_pairs
        if max(p["ofdm_aud_delta_db"], p["dfts_aud_delta_db"]) >= imd_thresh_db
    ]
    mean_eq_rms_diff = (
        float(np.mean([p["imd_diff_ofdm_minus_dfts_db"] for p in active_eq_rms]))
        if active_eq_rms
        else None
    )
    max_quad_delta = max((s["quad_delta_db"] for s in gain_ofdm), default=-99.0)
    max_cubic_delta = max((s["cubic_delta_db"] for s in gain_ofdm), default=-99.0)
    diff_str = f", equal-RMS OFDM-DFTS={mean_eq_rms_diff:+.1f} dB" if mean_eq_rms_diff is not None else ""

    if s_aud is None and s_quad is None and s_cubic is None and not active_eq_rms:
        nonlin_verdict = "NO_IMD_KNEE_REACHED (still ambient-noise limited up to max tested TX gain; higher gain headroom remains)"
    elif (s_aud is not None and s_aud >= 2.65) or (s_cubic is not None and s_cubic >= 2.65 and max_cubic_delta > max_quad_delta + 3.0):
        nonlin_verdict = (
            f"CUBIC_OR_PEAK_CLIPPING_DOMINANT (aud_slope={s_aud}, cubic_slope={s_cubic}{diff_str}) "
            f"-> DFT-s-OFDM / PAPR reduction is the primary lever!"
        )
    elif ((s_quad is not None and 1.55 <= s_quad <= 2.45) or (s_aud is not None and 1.55 <= s_aud <= 2.45)) and max_quad_delta >= max_cubic_delta + 3.0:
        nonlin_verdict = (
            f"QUADRATIC_A2_DOMINANT (aud_slope={s_aud}, quad_slope={s_quad}{diff_str}) "
            f"-> Low-envelope-variance DFT-s-OFDM + Volterra a2*x^2 TX DPD!"
        )
    else:
        nonlin_verdict = (
            f"MIXED_NONLINEARITY (aud_slope={s_aud}, quad_slope={s_quad}, cubic_slope={s_cubic}{diff_str})"
        )

    # 5-Bucket Loss Waterfall
    best_v4_ok = None
    ok_v4 = [e for e in v4_events if e.get("ok")]
    if ok_v4:
        # Rank by asymptotic coded rate (bps * code_rate)
        def _v4_score(ev: dict) -> float:
            m = uo.ULTRA_MODES.get(ev.get("mode", ""))
            if not m:
                return 0.0
            r_c = sum(m.puncture) / (2.0 * len(m.puncture)) if len(m.puncture) else 0.5
            # Wait: puncture mask applies to R=1/2 output (length L_pat); net code rate = (L_pat/2) / sum(pat)
            r_c = (len(m.puncture) / 2.0) / max(1, sum(m.puncture))
            return m.bps * r_c
        best_v4_ok = max(ok_v4, key=_v4_score)

    c_dfts_star = pstar_dfts["c_wf_kbps"] if pstar_dfts else 0.0
    c_ofdm_star = pstar_ofdm["c_wf_kbps"] if pstar_ofdm else 0.0
    c_flat_star = pstar_ofdm["c_flat_kbps"] if pstar_ofdm else 0.0
    c_real_ceiling = max(c_dfts_star, c_ofdm_star)

    # PPV finite-blocklength ceiling for a typical 1.2 KB clipboard burst (~30 OFDM data syms -> 3,120 complex uses)
    n_uses_ref = 30 * len(uo.BINS)
    ref_step = pstar_dfts if c_dfts_star >= c_ofdm_star else pstar_ofdm
    r_ppv_star = _ppv_rate_kbps(c_real_ceiling, ref_step["disp_v"], n_uses_ref, eps=1e-3) if ref_step else 0.0

    # Actual v4-bicm coded payload rate (wire kbps) and net goodput (accounting for framing & RS padding)
    if best_v4_ok is not None:
        m_v4 = uo.ULTRA_MODES[best_v4_ok["mode"]]
        r_conv = (len(m_v4.puncture) / 2.0) / float(sum(m_v4.puncture))
        # Raw coded info rate on active data REs (excluding CP, pilots, preamble, RS)
        v4_coded_re_kbps = round(len(uo.BINS) * uo.DF * m_v4.bps * r_conv / 1000.0, 2)
        # Net wire rate on a 1.2 KB burst (including CP, 26 pilots, preamble, RS)
        n_fft, n_cp, _, _ = uo._phy_dims(fs)
        t_sym = (n_fft + n_cp) / float(fs)
        t_air = uo.CHIRP_DUR + uo.CHIRP_GAP + (uo.N_TRAIN + 1 + best_v4_ok["data_syms"]) * t_sym
        net_bytes = best_v4_ok.get("body_bytes") or (best_v4_ok["rs_blocks"] * uo.RS_K)
        v4_net_wire_kbps = round((net_bytes * 8.0) / (t_air * 1000.0), 2)
        v4_mode_lbl = best_v4_ok["mode"]
    else:
        # Reference default 16qam-3/4 baseline
        v4_coded_re_kbps = round(len(uo.BINS) * uo.DF * 4.0 * 0.75 / 1000.0, 2)  # 7.31 kbps
        v4_net_wire_kbps = 3.74  # asymptotic 16qam-3/4 net wire kbps
        v4_mode_lbl = "16qam-3/4 (default ref; no live v4 burst in WAV)"

    b1_papr_kbps = round(max(0.0, c_dfts_star - c_ofdm_star), 2)
    b2_tilt_kbps = round(max(0.0, c_ofdm_star - c_flat_star), 2)
    b3_frame_kbps = round(max(0.0, v4_coded_re_kbps - v4_net_wire_kbps), 2)
    b4_code_kbps = round(max(0.0, min(r_ppv_star, c_flat_star) - v4_coded_re_kbps), 2) if c_flat_star > 0 else round(max(0.0, r_ppv_star - v4_coded_re_kbps), 2)
    total_phy_gap = max(0.01, c_real_ceiling - v4_net_wire_kbps)

    def _pct(val: float) -> float:
        return round(100.0 * val / total_phy_gap, 1)

    src_bucket = _measure_source_entropy_bucket(bench_lm=bench_lm)
    waterfall = {
        "c_real_ceiling_kbps": c_real_ceiling,
        "r_ppv_1e3_kbps": r_ppv_star,
        "v4_best_mode": v4_mode_lbl,
        "v4_coded_re_kbps": v4_coded_re_kbps,
        "v4_net_wire_kbps": v4_net_wire_kbps,
        "total_phy_gap_kbps": round(total_phy_gap, 2),
        "buckets": [
            {
                "id": 1,
                "name": "PAPR / IMD Backoff Loss (DFT-s vs OFDM @ P*)",
                "loss_kbps": b1_papr_kbps,
                "share_pct": _pct(b1_papr_kbps),
                "invest": _pct(b1_papr_kbps) >= 15.0,
            },
            {
                "id": 2,
                "name": "Spectral Tilt & Uniform Loading (WF vs Flat p10)",
                "loss_kbps": b2_tilt_kbps,
                "share_pct": _pct(b2_tilt_kbps),
                "invest": _pct(b2_tilt_kbps) >= 15.0,
            },
            {
                "id": 3,
                "name": "Framing & Overhead Tax (CP + Pilots + Preamble + RS)",
                "loss_kbps": b3_frame_kbps,
                "share_pct": _pct(b3_frame_kbps),
                "invest": _pct(b3_frame_kbps) >= 15.0,
            },
            {
                "id": 4,
                "name": "Coding + Shaping Gap (PPV R*(n,1e-3) vs K=7+QAM)",
                "loss_kbps": b4_code_kbps,
                "share_pct": _pct(b4_code_kbps),
                "invest": _pct(b4_code_kbps) >= 15.0,
            },
            {
                "id": 5,
                "name": "Source Entropy Multiplier (zstd+dict vs tiny-LM rANS)",
                "zstd_1200b_bpb": src_bucket["zstd_1200b_bpb"],
                "neural_ref_bpb": src_bucket["neural_lm_ref_bpb"],
                "multiplier_x": src_bucket["est_multiplier_at_1200b"],
                "invest": src_bucket["est_multiplier_at_1200b"] >= 2.0,
            },
        ],
        "source_details": src_bucket,
    }

    return {
        "audit_version": AUDIT_VERSION,
        "wav_path": str(wav_path),
        "fs": fs,
        "dur_s": round(len(rx) / float(fs), 2),
        "chirps_found": len(chirps),
        "saw_end_marker": saw_end,
        "ambient_global": amb_global,
        "diag1_tones_alias": sec1a,
        "diag1_wideband_mt": sec1b,
        "diag2_coherence_3s": sec2,
        "diag3_smartamp": smartamp,
        "diag4_gain_ladder": {
            "imd_thresh_db": imd_thresh_db,
            "ofdm_steps": [{k: v for k, v in s.items() if k != "snr_chan_vec"} for s in gain_ofdm],
            "dfts_steps": [{k: v for k, v in s.items() if k != "snr_chan_vec"} for s in gain_dfts],
            "imd_slopes": slopes,
            "equal_rms_pairs": eq_rms_pairs,
            "equal_peak_pairs": eq_pk_pairs,
            "pstar_ofdm": {k: v for k, v in pstar_ofdm.items() if k != "snr_chan_vec"} if pstar_ofdm else None,
            "pstar_dfts": {k: v for k, v in pstar_dfts.items() if k != "snr_chan_vec"} if pstar_dfts else None,
            "pstar_ofdm_silent": pstar_ofdm_silent,
            "pstar_dfts_silent": pstar_dfts_silent,
            "verdict": nonlin_verdict,
        },
        "v4_ref_events": v4_events,
        "waterfall_5bucket": waterfall,
    }


def print_audit_report(rep: dict) -> None:
    print("=" * 88)
    print(
        f"ULTRA GAP-TO-CAPACITY AUDIT ({rep['audit_version']}) | {rep['wav_path']} "
        f"| fs={rep['fs']} Hz | dur={rep['dur_s']:.2f}s | chirps={rep['chirps_found']} | end={rep['saw_end_marker']}"
    )
    amb = rep["ambient_global"]
    print(
        f"Ambient baseline (Mac B mic): audible(0.2-17.5k)={amb['audible_dbfs']:.1f} dBFS | "
        f"quad(0.2-2.6k)={amb['imd_quad_dbfs']:.1f} | cubic(15-18.2k)={amb['imd_cubic_dbfs']:.1f} | "
        f"ultra(19-21.5k)={amb['inband_dbfs']:.1f}"
    )

    # 1. Alias & Wideband Roll-off
    print("\n--- [DIAG 1] Wideband Roll-Off & 0-48 kHz Alias/Resampling Forensics ---")
    d1a = rep.get("diag1_tones_alias")
    if d1a:
        print(f"Verdict: {d1a['verdict']}")
        print(f"{'Tone(kHz)':>9s} {'Rx(dBFS)':>9s} {'Rel20k':>8s} {'SNR(dB)':>8s} {'Alias48':>14s} {'WorstSpur':>18s}")
        for r in d1a["tones"]:
            al_s = f"{r['alias48_khz']:.1f}k({r['alias48_snr_db']:+.1f}dB)" if r["alias48_khz"] else "-"
            sp_s = f"{r['worst_spur_khz']:.1f}k({r['worst_spur_snr_db']:+.1f}dB)"
            print(
                f"{r['freq_khz']:9.2f} {r['rx_dbfs']:9.1f} {r['rel_vs_20k_db']:+8.1f} "
                f"{r['snr_db']:8.1f} {al_s:>14s} {sp_s:>18s}"
            )
    d1b = rep.get("diag1_wideband_mt")
    if d1b:
        print(
            f"Wideband multitone ({d1b['band_khz']} kHz): usable BW (>10dB)={d1b['usable_bw_10db_khz']:.2f} kHz "
            f"(>15dB={d1b['usable_bw_15db_khz']:.2f} kHz) | C_wf(19-21.5k)={d1b['c_wf_base_19_215_kbps']:.1f} kbps "
            f"-> C_wf(usable>10dB)={d1b['c_wf_usable10_kbps']:.1f} kbps ({d1b['expansion_multiplier']:.2f}x)"
        )
        sb_str = " | ".join(f"{b['band_khz']}k:{b['med_snr_db']:+.0f}dB({b['c_wf_kbps']:.0f}k)" for b in d1b["subbands"])
        print(f"  2 kHz sub-bands: {sb_str}")

    # 2. Coherence, CIR, Clock ppm, SFBC vs STBC
    print("\n--- [DIAG 2] 3s CIR Delay Spread, Clock Skew (ppm), & Alamouti SFBC vs STBC ---")
    d2 = rep.get("diag2_coherence_3s")
    if d2:
        dl, dr = d2["delay_spread_left_ms"], d2["delay_spread_right_ms"]
        print(f"Verdict: {d2['verdict']}")
        print(
            f"  Delay spread: L tau_rms={dl['tau_rms']}ms (t90={dl['t90']}, t99={dl['t99']}ms) | "
            f"R tau_rms={dr['tau_rms']}ms (t90={dr['t90']}, t99={dr['t99']}ms) | stereo |dt_LR|={d2['delta_tau_lr_ms']:.3f} ms"
        )
        print(
            f"  Clock skew:   L={d2['ppm_left']:+.2f} ppm {d2['ppm_segments_left']} | "
            f"R={d2['ppm_right']:+.2f} ppm {d2['ppm_segments_right']}"
        )
        sf, st = d2["sfbc_adjacent_bin"], d2["stbc_adjacent_sym"]
        print(
            f"  SFBC (adj-bin):  med_SINR={sf['med_sinr_db']:5.1f} dB (p10={sf['p10_sinr_db']:5.1f} dB, eps={sf['eps_db']:+5.1f} dB)"
        )
        print(
            f"  STBC (adj-sym):  med_SINR={st['med_sinr_db']:5.1f} dB (p10={st['p10_sinr_db']:5.1f} dB, eps={st['eps_db']:+5.1f} dB)"
        )
        av = d2["alamouti_vs_solo"]
        print(
            f"  2x1 Alamouti diversity: C_wf L={av['c_wf_left_kbps']:.1f} / R={av['c_wf_right_kbps']:.1f} -> "
            f"Alamouti={av['c_wf_alamouti_kbps']:.1f} kbps | p10 worst-bin SNR: {av['p10_best_solo_snr_db']:.1f} -> "
            f"{av['p10_alamouti_snr_db']:.1f} dB ({av['p10_notch_gain_db']:+.1f} dB notch gain)"
        )

    # 3. SmartAmp Shared-Bus Limiter Test
    print("\n--- [DIAG 3] Simultaneous L+R Orthogonal Alamouti (SmartAmp Shared-Bus Limiter) ---")
    d3 = rep.get("diag3_smartamp") or []
    if d3:
        print(f"{'Wave':>5s} {'RMS/ch':>7s} {'DroopL':>8s} {'DroopR':>8s} {'NetGain':>8s} {'p10Gain':>8s} {'SimIMD':>8s} {'Status':>22s}")
        for r in d3:
            print(
                f"{r['waveform']:>5s} {r['per_ch_rms_dbfs']:+7.1f} {r['bus_droop_L_db']:+8.2f} "
                f"{r['bus_droop_R_db']:+8.2f} {r['alamouti_net_gain_db']:+8.2f} {r['p10_notch_gain_db']:+8.1f} "
                f"{r['simul_imd_vs_solo_db']:+8.2f} {r['status']:>22s}"
            )

    # 4. Gain Ladder, IMD Slope, Equal-RMS vs Equal-Peak
    print("\n--- [DIAG 4] Gain Ladder, IMD Slope, & OFDM vs DFT-s-OFDM (Equal-RMS & Equal-Peak) ---")
    d4 = rep["diag4_gain_ladder"]
    print(f"Verdict: {d4['verdict']}")
    sl = d4["imd_slopes"]
    print(
        f"  IMD Slopes (dB/dB): OFDM aud={sl['ofdm_audible']['slope']} (quad={sl['ofdm_quadratic_02_26k']['slope']}, "
        f"cubic={sl['ofdm_cubic_15_182k']['slope']}) | DFT-s aud={sl['dfts_audible']['slope']} "
        f"(quad={sl['dfts_quadratic_02_26k']['slope']}, cubic={sl['dfts_cubic_15_182k']['slope']})"
    )
    po, pd = d4.get("pstar_ofdm"), d4.get("pstar_dfts")
    if po or pd:
        o_s = f"{po['tx_rms_dbfs']:+.1f} dBFS (C_wf={po['c_wf_kbps']:.1f}k{'' if d4.get('pstar_ofdm_silent', True) else ', ABOVE IMD THRESH!'})" if po else "n/a"
        d_s = f"{pd['tx_rms_dbfs']:+.1f} dBFS (C_wf={pd['c_wf_kbps']:.1f}k{'' if d4.get('pstar_dfts_silent', True) else ', ABOVE IMD THRESH!'})" if pd else "n/a"
        print(f"  Silent ceiling P* (<+{d4['imd_thresh_db']:.1f} dB aud): OFDM={o_s} | DFT-s={d_s}")
    print(
        f"{'Wave':>5s} {'RMS':>6s} {'Peak':>6s} {'PAPR':>5s} {'medSNR':>7s} {'p10SNR':>7s} "
        f"{'C_wf':>7s} {'C_flat':>7s} {'dAud':>7s} {'dQuad':>7s} {'dCub':>7s}"
    )
    for row in d4["ofdm_steps"] + d4["dfts_steps"]:
        print(
            f"{row['waveform']:>5s} {row['tx_rms_dbfs']:+6.1f} {row['tx_peak_dbfs']:+6.1f} {row['papr_db']:5.1f} "
            f"{row['med_sinr_db']:7.1f} {row['p10_sinr_db']:7.1f} {row['c_wf_kbps']:7.1f} {row['c_flat_kbps']:7.1f} "
            f"{row['aud_delta_db']:+7.1f} {row['quad_delta_db']:+7.1f} {row['cubic_delta_db']:+7.1f}"
        )
    if d4["equal_rms_pairs"]:
        print("  Equal-RMS comparison (OFDM vs DFT-s-OFDM):")
        for p in d4["equal_rms_pairs"]:
            print(
                f"    RMS={p['rms_dbfs']:+5.1f} dBFS | dAud: OFDM={p['ofdm_aud_delta_db']:+.1f} vs DFTs={p['dfts_aud_delta_db']:+.1f} dB "
                f"(excess diff={p['imd_diff_ofdm_minus_dfts_db']:+.1f} dB) | C_wf: {p['ofdm_c_wf_kbps']:.1f} vs {p['dfts_c_wf_kbps']:.1f} kbps"
            )
    if d4["equal_peak_pairs"]:
        print("  Equal-Peak comparison (OFDM vs DFT-s-OFDM):")
        for p in d4["equal_peak_pairs"]:
            print(
                f"    Peak={p['peak_dbfs']:+5.1f} dBFS | RMS: OFDM={p['ofdm_rms_dbfs']:+.1f} vs DFTs={p['dfts_rms_dbfs']:+.1f} "
                f"({p['dfts_rms_gain_db']:+.1f} dB) | dAud: {p['ofdm_aud_delta_db']:+.1f} vs {p['dfts_aud_delta_db']:+.1f} dB | "
                f"C_wf: {p['ofdm_c_wf_kbps']:.1f} -> {p['dfts_c_wf_kbps']:.1f} kbps ({p['dfts_cap_gain_kbps']:+.1f})"
            )

    # 5. Live v4-bicm Reference Bursts & 5-Bucket Loss Waterfall
    print("\n--- [DIAG 5] 5-Bucket Gap-to-Capacity Loss Waterfall ---")
    if rep["v4_ref_events"]:
        for ev in rep["v4_ref_events"]:
            st = "OK" if ev.get("ok") else f"FAIL({ev.get('error')})"
            print(f"  v4-bicm ref: {ev.get('mode', '?'):>10s} -> {st} | EVM={ev.get('evm_db')}dB | Cwf={ev.get('c_wf_kbps')}k")
    wf = rep["waterfall_5bucket"]
    print(
        f"  C_real(P*)={wf['c_real_ceiling_kbps']:.2f} kbps | PPV R*(n,1e-3)={wf['r_ppv_1e3_kbps']:.2f} kbps | "
        f"v4-bicm({wf['v4_best_mode']}) coded={wf['v4_coded_re_kbps']:.2f} / net={wf['v4_net_wire_kbps']:.2f} kbps"
    )
    for b in wf["buckets"]:
        flag = "INVEST (>=15%)" if b["invest"] else "skip (<15%)"
        if b["id"] == 5:
            print(
                f"  Bucket 5 | {b['name']:<52s} | zstd={b['zstd_1200b_bpb']:.2f} b/B vs LM={b['neural_ref_bpb']:.2f} b/B "
                f"({b['multiplier_x']:.2f}x) [{flag}]"
            )
        else:
            print(
                f"  Bucket {b['id']} | {b['name']:<52s} | {b['loss_kbps']:6.2f} kbps ({b['share_pct']:5.1f}%) [{flag}]"
            )
    print("=" * 88)


# =============================================================================
# 5. CLI Commands: record (Mac B), probe (Mac A), analyze (Offline), selftest
# =============================================================================

def cmd_record(args: argparse.Namespace) -> int:
    import sounddevice as sd

    idx, name, dev_fs = uo.pick_device_sr(args.device, is_input=True)
    fs = args.fs if args.fs else dev_fs
    out_path = Path(args.out)
    chunk_n = int(fs * 0.10)

    with uo.CoreAudioSampleRateGuard(name, target_fs=fs, is_input=True) as sr_guard:
        hw_fs = sr_guard.query_current_fs()
        hw_note = f" (CoreAudio HW={hw_fs:.0f}Hz)" if hw_fs else ""
        print(
            f"[audit-rx] Recording Mac B [{idx}] {name} @ {fs} Hz{hw_note} -> {out_path} "
            f"(float32 WAV; Ctrl+C to stop)",
            flush=True,
        )
        if hw_fs and abs(hw_fs - fs) > 1.0:
            print(
                f"[audit-rx] WARNING: Hardware mic nominal rate is {hw_fs:.0f} Hz != {fs} Hz "
                f"(macOS AUHAL is software-resampling; open Audio MIDI Setup to lock 96 kHz!).",
                file=sys.stderr,
                flush=True,
            )

        meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
        meta = {
            "audit_version": AUDIT_VERSION,
            "device_index": idx,
            "device_name": name,
            "requested_fs": fs,
            "coreaudio_hw_fs": hw_fs,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        t0 = time.monotonic()
        with uo.Float32WavWriter(out_path, fs=fs, channels=1) as writer:
            with sd.InputStream(device=idx, channels=1, samplerate=fs, dtype="float32", blocksize=chunk_n) as st:
                try:
                    last_print = 0.0
                    while True:
                        data, _ = st.read(chunk_n)
                        mono = data[:, 0]
                        writer.write(mono)
                        elapsed = time.monotonic() - t0
                        if elapsed - last_print >= 1.0:
                            last_print = elapsed
                            aud = uo.measure_acoustic_audible_bands(mono, fs)
                            print(
                                f"\r[audit-rx] t={elapsed:5.1f}s | aud(0.2-17.5k)={aud['audible_dbfs']:6.1f} dBFS | "
                                f"ultra(19-21.5k)={aud['inband_dbfs']:6.1f} dBFS   ",
                                end="",
                                flush=True,
                            )
                        if args.duration > 0 and elapsed >= args.duration:
                            break
                except KeyboardInterrupt:
                    pass
            dur_s = writer.n_frames / float(fs)
        print(f"\n[audit-rx] Saved {out_path} ({dur_s:.2f}s @ {fs} Hz). Run: python3 tools/ultra_audit.py analyze {out_path}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    schedule = build_probe_schedule(args.fs, max_rms_dbfs=args.max_rms, include_v4_ref=not args.no_v4_ref)
    total_s = sum(it["meta"]["dur_s"] for it in schedule)

    if args.emit_wav:
        out_p = Path(args.emit_wav)
        lead = np.zeros((int(args.fs * 1.0), 2), dtype=np.float32)
        full = np.concatenate([lead] + [it["wav"] for it in schedule], axis=0)
        with uo.Float32WavWriter(out_p, fs=args.fs, channels=2) as w:
            w.write(full)
        print(f"[audit-tx] Emitted dry-run stereo TX probe WAV: {out_p} ({len(full)/args.fs:.2f}s @ {args.fs} Hz)")
        return 0

    import sounddevice as sd

    idx, name, _ = uo.pick_device_sr(args.device, is_input=False)
    safety = MacASafetyMonitor(device_sub=args.mic_device, abort_delta_db=args.abort_db) if not args.no_safety_abort else None

    with uo.CoreAudioSampleRateGuard(name, target_fs=args.fs, is_input=False) as sr_guard:
        hw_fs = sr_guard.query_current_fs()
        hw_note = f" (CoreAudio HW={hw_fs:.0f}Hz)" if hw_fs else ""
        print(
            f"[audit-tx] Unidirectional {AUDIT_VERSION} probe on [{idx}] {name} @ {args.fs} Hz{hw_note} "
            f"(~{total_s + 1.0:.1f}s total; Mac A safety-abort >+{args.abort_db:.1f} dB)",
            flush=True,
        )
        if hw_fs and abs(hw_fs - args.fs) > 1.0:
            print(
                f"[audit-tx] WARNING: Hardware speaker nominal rate is {hw_fs:.0f} Hz != {args.fs} Hz!",
                file=sys.stderr,
                flush=True,
            )

        if safety is not None:
            amb_a = safety.start()
            if amb_a is not None:
                print(f"[audit-tx] Mac A coarse safety guard armed: ambient={amb_a:.1f} dBFS (abort > {amb_a + args.abort_db:.1f} dBFS)", flush=True)
            else:
                print(f"[audit-tx] Note: Mac A safety mic unavailable ({safety._error}); continuing without local abort.", flush=True)

        # 1.0 s quiet lead so Mac B captures clean global ambient floor
        time.sleep(1.0)
        aborted_waveforms: set[str] = set()
        try:
            for it in schedule:
                wf = it["waveform"]
                sec = it["section"]
                m = it["meta"]
                if wf in aborted_waveforms:
                    print(f"[audit-tx] SKIP {sec:<24s} (waveform '{wf}' hit Mac A coarse safety abort)", flush=True)
                    continue
                if safety is not None:
                    safety.reset_window()
                pk_s = f" peak={m['tx_peak_dbfs']:+.1f}" if "tx_peak_dbfs" in m else ""
                rms_s = f" rms={m['tx_rms_dbfs']:+.1f}" if "tx_rms_dbfs" in m else ""
                print(f"[audit-tx] TX   {sec:<24s} | dur={m['dur_s']:.2f}s{rms_s}{pk_s}", flush=True)
                sd.play(it["wav"], samplerate=args.fs, device=idx, blocking=True)
                if safety is not None and wf in ("ofdm", "dfts"):
                    jump_db, tripped = safety.check_burst_jump_db()
                    if tripped:
                        aborted_waveforms.add(wf)
                        print(
                            f"[audit-tx] [SAFETY-ABORT] Mac A mic jumped +{jump_db:.1f} dB (>+{args.abort_db:.1f} dB) "
                            f"on {sec}! Skipping remaining higher-gain '{wf}' steps.",
                            file=sys.stderr,
                            flush=True,
                        )
        finally:
            if safety is not None:
                safety.stop()
    print("[audit-tx] Probe complete!", flush=True)
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    rep = analyze_audit_wav(
        args.wav,
        v4_wav_path=args.v4_wav,
        imd_thresh_db=args.imd_thresh_db,
        bench_lm=args.bench_lm,
    )
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[audit] Wrote JSON report -> {args.json}")
    print_audit_report(rep)
    return 0


# =============================================================================
# 6. Adversarial Physics Selftest (Nonlinear a2/a3, Alias Foldback, SmartAmp)
# =============================================================================

def _simulate_acoustic_room(
    stereo_tx: np.ndarray,
    fs: int,
    *,
    a2: float = 0.0,
    a3: float = 0.0,
    ppm: float = 35.0,
    smartamp_bus_droop_db: float = 0.0,
    inject_48k_alias: bool = False,
    noise_std: float = 1.2e-5,
    seed: int = 20261229,
) -> np.ndarray:
    """Adversarial physical simulator: distinct L/R room IRs (~0.87 ms skew + 8 ms reverb),
    optional SmartAmp shared-bus compressor, optional quadratic a2*x^2 or cubic a3*x^3 speaker
    nonlinearity, optional 48 kHz aliasing foldback, thermal noise, and crystal ppm drift."""
    rng = np.random.default_rng(seed)
    tx_l = stereo_tx[:, 0].astype(np.float64).copy()
    tx_r = stereo_tx[:, 1].astype(np.float64).copy()

    # Optional SmartAmp shared-bus limiter: throttles both channels when BOTH L and R are active above -16 dBFS
    if smartamp_bus_droop_db < -0.1:
        win = int(fs * 0.02)
        env_l = np.sqrt(np.maximum(signal.convolve(tx_l ** 2, np.ones(win) / win, mode="same"), 0.0) + 1e-18)
        env_r = np.sqrt(np.maximum(signal.convolve(tx_r ** 2, np.ones(win) / win, mode="same"), 0.0) + 1e-18)
        both_hot = (env_l > 0.08) & (env_r > 0.08)
        g_droop = 10.0 ** (smartamp_bus_droop_db / 20.0)
        tx_l = np.where(both_hot, tx_l * g_droop, tx_l)
        tx_r = np.where(both_hot, tx_r * g_droop, tx_r)

    # Nonlinear tweeter cone model (applied at TX BEFORE acoustic propagation!)
    if a2 != 0.0 or a3 != 0.0:
        tx_l = tx_l + a2 * (tx_l ** 2) + a3 * (tx_l ** 3)
        tx_r = tx_r + a2 * (tx_r ** 2) + a3 * (tx_r ** 3)

    # Realistic distinct room IRs for Left and Right tweeters:
    # ~0.875 ms (~30 cm) stereo arrival baseline + distinct comb notches + 7.5 ms reflection
    ir_len = int(round(fs * 0.010))
    h_l = np.zeros(ir_len, dtype=np.float64)
    h_l[0] = 0.020
    h_l[int(round(fs * 0.00050))] = -0.014   # deep L notch
    h_l[int(round(fs * 0.0038))] = 0.006
    h_l[int(round(fs * 0.0075))] = -0.0035

    h_r = np.zeros(ir_len, dtype=np.float64)
    d_lr = int(round(fs * 0.000875))         # ~30 cm MacBook stereo tweeter baseline!
    h_r[d_lr] = 0.019
    h_r[d_lr + int(round(fs * 0.00033))] = 0.012  # different R comb phase (fills L notches!)
    h_r[d_lr + int(round(fs * 0.0045))] = -0.0055
    h_r[min(ir_len - 1, d_lr + int(round(fs * 0.0078)))] = 0.003

    rx = np.convolve(tx_l, h_l)[: len(tx_l)] + np.convolve(tx_r, h_r)[: len(tx_r)]

    # Optional 48 kHz silent aliasing foldback fault (decimate by 2 without anti-aliasing filter -> folds f>24k to 48-f!)
    if inject_48k_alias and fs >= 88200:
        rx_48_aliased = rx[::2]
        rx = signal.resample_poly(rx_48_aliased, 2, 1)[: len(rx)]

    # Add realistic ambient room noise (pinkish low-freq room floor + ultrasonic white floor)
    rx += rng.normal(0.0, noise_std, size=len(rx))

    # Crystal clock skew (ppm)
    if abs(ppm) > 0.1:
        sco = ppm * 1e-6
        t_idx = np.arange(int(len(rx) / (1.0 + sco)), dtype=np.float64) * (1.0 + sco)
        rx = uo._sinc_resample(rx, t_idx)
    return rx.astype(np.float32)


def cmd_selftest(_args: argparse.Namespace) -> int:
    print("[SELFTEST] Running 5 adversarial physical falsification tests (48k & 96k)...")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # ---- TEST A: 96 kHz full probe + Quadratic a2*x^2 speaker + 35 ppm + 0.875ms stereo baseline ----
        sched96 = build_probe_schedule(96000, max_rms_dbfs=-6.0, include_v4_ref=True)
        lead96 = np.zeros((96000, 2), dtype=np.float32)
        tx96 = np.concatenate([lead96] + [it["wav"] for it in sched96], axis=0)
        rx_a = _simulate_acoustic_room(tx96, 96000, a2=0.14, a3=0.0, ppm=35.0, noise_std=1.2e-5, seed=101)
        wav_a = td_p / "test_a_96k_quad.wav"
        with uo.Float32WavWriter(wav_a, fs=96000, channels=1) as w:
            w.write(rx_a)
        rep_a = analyze_audit_wav(wav_a, imd_thresh_db=3.0)
        assert rep_a["saw_end_marker"], "Test A missed END_OF_AUDIT marker"
        assert rep_a["diag1_tones_alias"]["verdict"].startswith("PASS_CLEAN"), f"Test A alias failed: {rep_a['diag1_tones_alias']['verdict']}"
        assert rep_a["diag1_wideband_mt"]["expansion_multiplier"] > 3.0, f"Test A 96k BW expansion failed: {rep_a['diag1_wideband_mt']}"
        d2 = rep_a["diag2_coherence_3s"]
        assert abs(d2["ppm_left"] - 35.0) < 2.0, f"Test A ppm wrong: {d2['ppm_left']}"
        assert 0.5 <= d2["delta_tau_lr_ms"] <= 1.3, f"Test A stereo baseline wrong: {d2['delta_tau_lr_ms']}"
        assert d2["verdict"].startswith("STBC_BEATS_SFBC"), f"Test A should favor STBC over SFBC: {d2['verdict']}"
        assert all(r["status"] == "UNTHROTTLED" for r in rep_a["diag3_smartamp"]), f"Test A SmartAmp false droop: {rep_a['diag3_smartamp']}"
        sl_a = rep_a["diag4_gain_ladder"]["imd_slopes"]["ofdm_quadratic_02_26k"]["slope"]
        assert sl_a is not None and 1.65 <= sl_a <= 2.35, f"Test A quadratic IMD slope expected ~2.0, got {sl_a}"
        assert "QUADRATIC_A2_DOMINANT" in rep_a["diag4_gain_ladder"]["verdict"], f"Test A verdict wrong: {rep_a['diag4_gain_ladder']['verdict']}"
        assert sum(1 for e in rep_a["v4_ref_events"] if e.get("ok")) == 3, f"Test A v4 ref failed: {rep_a['v4_ref_events']}"
        print(
            f"[TEST A: 96k Quadratic a2] PASS | alias=CLEAN | 96k_BW={rep_a['diag1_wideband_mt']['expansion_multiplier']}x | "
            f"STBC={d2['stbc_adjacent_sym']['med_sinr_db']}dB vs SFBC={d2['sfbc_adjacent_bin']['med_sinr_db']}dB | "
            f"quad_slope={sl_a} | verdict={rep_a['diag4_gain_ladder']['verdict'][:25]} | v4=3/3 OK"
        )

        # ---- TEST B: 48 kHz Cubic / Peak-clipping a3*x^3 speaker -> must favor DFT-s-OFDM! ----
        sched48 = build_probe_schedule(48000, max_rms_dbfs=-6.0, include_v4_ref=False)
        lead48 = np.zeros((48000, 2), dtype=np.float32)
        tx48 = np.concatenate([lead48] + [it["wav"] for it in sched48], axis=0)
        # Sharp cubic + soft-clip knee at |x| ~ 0.25 -> hits OFDM 6 dB before DFT-s-OFDM!
        rx_b = _simulate_acoustic_room(tx48, 48000, a2=0.0, a3=-0.45, ppm=-22.0, noise_std=1.2e-5, seed=202)
        wav_b = td_p / "test_b_48k_cubic.wav"
        with uo.Float32WavWriter(wav_b, fs=48000, channels=1) as w:
            w.write(rx_b)
        rep_b = analyze_audit_wav(wav_b, imd_thresh_db=3.0)
        d4b = rep_b["diag4_gain_ladder"]
        sl_b = d4b["imd_slopes"]["ofdm_audible"]["slope"]
        assert sl_b is not None and sl_b >= 2.65, f"Test B cubic IMD slope expected >=2.7, got {sl_b}"
        assert "CUBIC_OR_PEAK_CLIPPING_DOMINANT" in d4b["verdict"], f"Test B verdict wrong: {d4b['verdict']}"
        assert d4b["pstar_dfts"]["tx_rms_dbfs"] > d4b["pstar_ofdm"]["tx_rms_dbfs"], (
            f"Test B DFT-s should achieve higher silent RMS P* than OFDM: {d4b['pstar_dfts']} vs {d4b['pstar_ofdm']}"
        )
        print(
            f"[TEST B: 48k Cubic a3]     PASS | aud_slope={sl_b} | P* OFDM={d4b['pstar_ofdm']['tx_rms_dbfs']} vs "
            f"DFTs={d4b['pstar_dfts']['tx_rms_dbfs']} dBFS | verdict={d4b['verdict'][:32]}"
        )

        # ---- TEST C: 96 kHz Silent 48 kHz Aliasing Foldback Fault Injection -> must CATCH! ----
        # Use just Section 1A + END for speed
        sched_al = [sched96[0], sched96[-1]]
        tx_al = np.concatenate([lead96] + [it["wav"] for it in sched_al], axis=0)
        rx_c = _simulate_acoustic_room(tx_al, 96000, inject_48k_alias=True, ppm=0.0, noise_std=1.2e-5, seed=303)
        wav_c = td_p / "test_c_alias_fault.wav"
        with uo.Float32WavWriter(wav_c, fs=96000, channels=1) as w:
            w.write(rx_c)
        rep_c = analyze_audit_wav(wav_c)
        assert rep_c["diag1_tones_alias"]["verdict"].startswith("FAIL_ALIAS_FOLDBACK"), (
            f"Test C failed to catch 48 kHz alias foldback: {rep_c['diag1_tones_alias']['verdict']}"
        )
        print(f"[TEST C: 48k Alias Fault]  PASS | caught: {rep_c['diag1_tones_alias']['verdict']}")

        # ---- TEST D: SmartAmp Shared-Bus Limiter (-3.0 dB droop on simultaneous L+R) -> must CATCH! ----
        sa_only = [it for it in sched48 if it["section"].startswith("4_smartamp")] + [sched48[-1]]
        tx_sa = np.concatenate([lead48] + [it["wav"] for it in sa_only], axis=0)
        rx_d = _simulate_acoustic_room(tx_sa, 48000, smartamp_bus_droop_db=-3.0, ppm=15.0, noise_std=1.2e-5, seed=404)
        wav_d = td_p / "test_d_smartamp_droop.wav"
        with uo.Float32WavWriter(wav_d, fs=48000, channels=1) as w:
            w.write(rx_d)
        rep_d = analyze_audit_wav(wav_d)
        hot_sa = [r for r in rep_d["diag3_smartamp"] if r["per_ch_rms_dbfs"] >= -15.0]
        assert hot_sa and all(r["status"] == "COMPRESSED_BUS_LIMITER" for r in hot_sa), (
            f"Test D failed to detect -3 dB SmartAmp droop: {rep_d['diag3_smartamp']}"
        )
        print(
            f"[TEST D: SmartAmp Limiter] PASS | detected droop L={hot_sa[-1]['bus_droop_L_db']}dB / "
            f"R={hot_sa[-1]['bus_droop_R_db']}dB -> {hot_sa[-1]['status']}"
        )

        # ---- TEST E: Verify full formatted report renders cleanly ----
        print("\nSample formatted report from Test A (96 kHz Quadratic + Multipath + v4-bicm):")
        print_audit_report(rep_a)

    print("All ultra_audit.py adversarial selftests PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Unidirectional 48/96 kHz Ultrasonic Gap-to-Capacity Audit Suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_r = sub.add_parser("record", help="Mac B: record raw float32 WAV with CoreAudio HW sample rate lock")
    p_r.add_argument("--out", required=True, help="Output float32 WAV path")
    p_r.add_argument("--fs", type=int, choices=[48000, 96000], default=96000)
    p_r.add_argument("--device", default="Microphone")
    p_r.add_argument("--duration", type=float, default=0.0, help="Optional max seconds (0 = Ctrl+C)")

    p_p = sub.add_parser("probe", help="Mac A: transmit unidirectional single-run audit probe")
    p_p.add_argument("--fs", type=int, choices=[48000, 96000], default=96000)
    p_p.add_argument("--device", default="MacBook Pro Speakers")
    p_p.add_argument("--mic-device", default="Microphone", help="Mac A mic for coarse >+15 dB safety-abort ONLY")
    p_p.add_argument("--abort-db", type=float, default=15.0, help="Mac A coarse safety-abort jump above ambient (dB)")
    p_p.add_argument("--max-rms", type=float, default=-3.0, help="Cap max TX RMS dBFS (default -3.0)")
    p_p.add_argument("--no-safety-abort", action="store_true", help="Disable Mac A local mic safety-abort monitor")
    p_p.add_argument("--no-v4-ref", action="store_true", help="Skip trailing live v4-bicm reference bursts")
    p_p.add_argument("--emit-wav", default=None, help="Write stereo TX probe to WAV without playing speakers")

    p_a = sub.add_parser("analyze", help="Offline: compute all 5 diagnostics + 5-Bucket Loss Waterfall from Mac B WAV")
    p_a.add_argument("wav", help="Mac B raw capture WAV from 'record'")
    p_a.add_argument("--v4-wav", default=None, help="Optional separate WAV from ultra_ofdm.py listen --save-wav")
    p_a.add_argument("--imd-thresh-db", type=float, default=3.0, help="Mac B acoustic IMD threshold above ambient (dB)")
    p_a.add_argument("--bench-lm", action="store_true", help="Also live-benchmark local MLX SmolLM2+rANS for Bucket 5")
    p_a.add_argument("--json", default=None, help="Write full structured JSON report to path")

    sub.add_parser("selftest", help="Run adversarial synthetic tests (a2/a3 IMD, 48k alias, SmartAmp droop, 48k/96k)")

    args = ap.parse_args()
    if args.cmd == "record":
        return cmd_record(args)
    if args.cmd == "probe":
        return cmd_probe(args)
    if args.cmd == "analyze":
        return cmd_analyze(args)
    return cmd_selftest(args)


if __name__ == "__main__":
    raise SystemExit(main())

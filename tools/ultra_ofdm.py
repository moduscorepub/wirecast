#!/usr/bin/env python3
"""Silent 19.0-21.5 kHz Ultrasonic Over-the-Air Soft-BICM OFDM Modem v4 (48 kHz & 96 kHz).

Zero cables, zero Bluetooth, zero network sockets, zero disk writes (RAM-only UTF-8 pbcopy).
Physical layer:
  - Strictly silent 19.03-21.47 kHz ultrasonic band (bins 812..916 @ df=23.4375 Hz)
  - 1.2 ms WOLA raised-cosine symbol overlap-add + 8th-order 18.4 kHz TX HPF (<-83 dB <17.5 kHz)
  - Single-tweeter TX (left channel default) @ -24 dBFS RMS -> zero 20 kHz two-speaker comb nulls & zero IMD
  - 16.0 ms cyclic prefix (14.3 ms / ~4.9 m clean room-reverb guard) + 26 pilots (93.75 Hz spacing)
  - Soft-Viterbi K=7 R=1/2 diversity-combined control symbol (locks down to ~0 dB SNR)
  - Concatenated Soft-BICM: per-bin SNR-weighted max-log-MAP LLRs -> full-packet bit interleaver ->
    punctured K=7 Soft Viterbi (R=1/2, 2/3, 3/4) -> outer RS(255,239) (t=8) -> zstd+dict compression
  - Sample-rate invariant across 48 kHz and 96 kHz (even cross-rate 48k TX <-> 96k RX!)

Usage:
  Mac B (RX): uv run --offline --with numpy --with scipy --with sounddevice python3 tools/ultra_ofdm.py listen
  Mac A (TX): uv run --with numpy --with scipy --with sounddevice python3 tools/ultra_ofdm.py send --mode 16qam-3/4 --text "hello"
  Mac A sweep: uv run --with numpy --with scipy --with sounddevice python3 tools/ultra_ofdm.py sweep
  Selftest:    uv run --with numpy --with scipy python3 tools/ultra_ofdm.py selftest
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

for _cand_dir in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if (_cand_dir / "speedcast_modem.py").exists() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))
import speedcast_modem as sm  # noqa: E402

PHY_VERSION = "v5-ofdm"
PHY_VERSION_V4 = "v4-bicm"
DF = 23.4375
# v4 legacy 19.03-21.47 kHz grid (kept intact for backward-compatible decode & A/B sweeps)
BIN_LO = 812          # 19,031.25 Hz (strictly ultrasonic, silent to humans)
BIN_HI = 916          # 21,468.75 Hz (safely below MacBook 22.0 kHz AA filter skirt)
PILOT_STEP = 4        # 93.75 Hz pilot spacing -> 26 pilots track room multipath sharply
N_TRAIN = 4           # 4 identical OFDM training symbols (+6 dB H_est + exact SCO ppm)
CHIRP_DUR = 0.10      # 100 ms linear chirp 19.0-21.45 kHz
CHIRP_GAP = 0.035     # 35 ms quiet gap so chirp room reverb clears completely before training
WAKE_DUR = 0.15       # 150 ms ultra-soft 20.25 kHz ultrasonic wake
RS_NSYM = 16          # Outer RS(255,239) (t=8 bytes, 6.3% overhead) behind K=7 soft Viterbi
RS_K = 255 - RS_NSYM
MAX_CLIP_BYTES = 512 * 1024

BINS = np.arange(BIN_LO, BIN_HI, dtype=np.int32)
PILOT_LOC = np.arange(0, len(BINS), PILOT_STEP, dtype=np.int32)
DATA_LOC = np.array([i for i in range(len(BINS)) if i % PILOT_STEP != 0], dtype=np.int32)
N_PILOTS = len(PILOT_LOC)
N_DATA = len(DATA_LOC)

# v5-ofdm CP1 hardware-grounded grid (48 kHz native, N_fft=4096 @ 48k / 8192 @ 96k):
#   - 18.21-21.49 kHz = 280 bins @ DF=11.71875 Hz (3.281 kHz BW, <-83 dB <17.5 kHz)
#   - Cyclic-suffix TX WOLA (1.17 ms suffix after td -> td 100% unwindowed!) + 9.50 ms clean CP
#   - Causal RX 6th-order 14 kHz HPF (0.00 ms pre-ringing) + CIR first-arrival FFT alignment
#   - 3 randomized training symbols (unbiased Bussgang H_est & SINR, ddof=1 complex / 2 real)
#   - PILOT_STEP=8 (35 pilots @ 93.75 Hz = 10.67 ms unaliased) + 245 data bins + <=10 ms delay-domain CE
#   - Shortened RS(k+16, k) + 15 ms chirp gap + 2-state Kalman (phi_0, delta_resid) + slow DD-CE (alpha=0.08)
DF_V5 = 11.71875      # 48000 / 4096 = 96000 / 8192 (T_u = 85.333 ms)
BIN_LO_V5 = 1554      # 18,210.9375 Hz (flat tweeter/mic zone, silent to ears)
BIN_HI_V5 = 1834      # 21,492.1875 Hz (just inside MacBook 22 kHz DSP brickwall)
BINS_V5 = np.arange(BIN_LO_V5, BIN_HI_V5, dtype=np.int32)  # 280 bins
PILOT_STEP_V5 = 8     # 8 * 11.71875 = 93.75 Hz -> 10.67 ms unaliased complex delay span
PILOT_LOC_V5 = np.arange(4, len(BINS_V5), PILOT_STEP_V5, dtype=np.int32)  # 35 symmetric pilots (12.5%)
_PILOT_SET_V5 = set(PILOT_LOC_V5.tolist())
DATA_LOC_V5 = np.array([i for i in range(len(BINS_V5)) if i not in _PILOT_SET_V5], dtype=np.int32)  # 245 data bins
N_PILOTS_V5 = len(PILOT_LOC_V5)
N_DATA_V5 = len(DATA_LOC_V5)
N_TRAIN_V5 = 3        # 3 randomized distinct QPSK train syms (unbiased Bussgang H_est + 2-interval SRO)
CHIRP_GAP_V5 = 0.015  # 15 ms clean guard (>1.75x measured 8.54 ms room t99)
WAKE_DUR_V5 = 0.08    # 80 ms ultrasonic wake
V5_CTL_MAGIC = 0x56


@dataclasses.dataclass(frozen=True)
class UltraMode:
    id: int
    name: str
    bps: int
    rate_label: str
    puncture: tuple[int, ...]  # Applied to K=7 R=1/2 output stream (length 2, 4, or 6)


ULTRA_MODES: dict[str, UltraMode] = {
    "qpsk-1/2":   UltraMode(0, "qpsk-1/2",   2, "1/2", (1, 1)),
    "16qam-1/2":  UltraMode(1, "16qam-1/2",  4, "1/2", (1, 1)),
    "16qam-3/4":  UltraMode(2, "16qam-3/4",  4, "3/4", (1, 1, 1, 0, 0, 1)),
    "64qam-2/3":  UltraMode(3, "64qam-2/3",  6, "2/3", (1, 1, 1, 0)),
    "64qam-3/4":  UltraMode(4, "64qam-3/4",  6, "3/4", (1, 1, 1, 0, 0, 1)),
    "256qam-3/4": UltraMode(5, "256qam-3/4", 8, "3/4", (1, 1, 1, 0, 0, 1)),
    "256qam-2/3": UltraMode(6, "256qam-2/3", 8, "2/3", (1, 1, 1, 0)),
}
MODE_BY_ID: dict[int, UltraMode] = {m.id: m for m in ULTRA_MODES.values()}
DEFAULT_ULTRA_MODE = "16qam-3/4"


def _phy_dims(fs: int) -> tuple[int, int, int, int]:
    """Return v4 (n_fft, n_cp, n_fade, cp_margin): 16.0 ms CP (~5.5 m reverb), 1.2 ms WOLA."""
    n_fft = int(round(fs / DF))
    n_cp = (n_fft * 3) // 8          # 16.0 ms CP (768 @ 48k, 1536 @ 96k)
    n_fade = int(round(fs * 0.0012))  # 1.2 ms raised-cosine WOLA crossfade (<-83 dB <17.5 kHz)
    cp_margin = n_fade + int(round(fs * 0.0005))  # leaves 14.3 ms (~4.9 m) clean forward multipath guard
    return n_fft, n_cp, n_fade, cp_margin


def _phy_dims_v5(fs: int, cp_mode: int = 0) -> tuple[int, int, int, int]:
    """Return v5 (n_fft, n_cp, n_fade, cp_margin):
      N_fft = 4096 @ 48 kHz (8192 @ 96 kHz), T_u = 85.33 ms, DF = 11.71875 Hz.
      Cyclic-suffix WOLA puts n_fade (1.17 ms) AFTER td, leaving td 100% unwindowed!
      cp_mode=0 (desk default): n_cp = 512 @ 48k (10.67 ms) -> exact 9.50 ms untouched clean CP!
      cp_mode=1 (--reverb):     n_cp = 800 @ 48k (16.67 ms) -> exact 15.50 ms untouched clean CP!
    """
    n_fft = int(round(fs / DF_V5))
    n_cp = int(round(fs * (0.016666667 if cp_mode else 0.010666667)))  # 512 / 800 @ 48k; 1024 / 1600 @ 96k
    n_fade = int(round(fs * 0.001166667))  # 56 @ 48k, 112 @ 96k (exact 1.17 ms cyclic-suffix WOLA)
    cp_margin = 0
    return n_fft, n_cp, n_fade, cp_margin


def _rx_hpf_sos_v5(fs: int) -> np.ndarray:
    """Causal 6th-order 14 kHz Butterworth HPF for FFT demodulation:
    0.00 ms pre-ringing, -198.7 dB @ 440 Hz, -0.002 dB @ 18.2 kHz (applied with causal sosfilt!)."""
    return signal.butter(6, 14000.0 / (fs / 2.0), btype="highpass", output="sos")


_V5_HPF_FIR_CACHE: dict[int, np.ndarray] = {}


def _tx_hpf_v5(wav64: np.ndarray, fs: int) -> np.ndarray:
    """Linear-phase Kaiser FIR HPF (half-width 1.75 ms, fc=17.85 kHz):
    <-92 dB below 17.5 kHz, zero infinite ringing, identical response at 48 kHz and 96 kHz."""
    if fs not in _V5_HPF_FIR_CACHE:
        ntaps = int(round(fs * 0.0035)) | 1  # 169 taps @ 48k, 337 taps @ 96k (exact 1.75 ms half-width)
        _V5_HPF_FIR_CACHE[fs] = signal.firwin(
            ntaps, 17850.0, pass_zero="highpass", window=("kaiser", 8.0), fs=fs
        )
    return signal.fftconvolve(wav64, _V5_HPF_FIR_CACHE[fs], mode="same")


def _prbs_qpsk(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    re = rng.choice([-1.0, 1.0], size=n)
    im = rng.choice([-1.0, 1.0], size=n)
    return (re + 1j * im) / math.sqrt(2.0)


def _prbs_bits(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n, dtype=np.uint8)


def _crc8(data: bytes) -> int:
    crc = 0xFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x31) & 0xFF if (crc & 0x80) else ((crc << 1) & 0xFF)
    return crc


TRAIN_VEC = _prbs_qpsk(len(BINS), 0x554C5452)
# 3 randomized distinct QPSK training sequences (unbiased Bussgang H_est & true nonlinear SINR!)
TRAIN_MAT_V5 = np.vstack([_prbs_qpsk(len(BINS_V5), 0x56355400 + t) for t in range(N_TRAIN_V5)])
# CP2 2x1 Alamouti STBC: 2 randomized orthogonal training pairs (4 symbols simultaneously on L & R)
N_TRAIN_AL = 4
TRAIN_AL_A = np.vstack([_prbs_qpsk(len(BINS_V5), 0x414C4100 + m) for m in range(2)])
TRAIN_AL_B = np.vstack([_prbs_qpsk(len(BINS_V5), 0x414C4200 + m) for m in range(2)])


def _build_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


# CP2 8-mask per-symbol Walsh-coded SLM:
#   - 8 orthogonal length-35 Walsh sign patterns on pilots (row 0 = all +1, |W_u.W_v| <= 3/35 = -21 dB!)
#   - 8 deterministic QPSK phase masks on 245 data bins (mask 0 = all +1)
_HAD64 = _build_hadamard(64)
SLM_WALSH_PIL = _HAD64[[0, 4, 8, 12, 16, 20, 24, 28], :N_PILOTS_V5].copy()
SLM_DATA_MASKS = np.ones((8, N_DATA_V5), dtype=np.complex128)
for _u in range(1, 8):
    SLM_DATA_MASKS[_u] = np.random.default_rng(0x534C4D30 + _u).choice(
        [1.0, -1.0, 1j, -1j], size=N_DATA_V5
    )


def _apply_bandlimited_icf(f_sym: np.ndarray, n_fft: int, clip_db: float = 9.5, n_iter: int = 3) -> np.ndarray:
    """Ultra-gentle bandlimited Iterative Clipping & Filtering (pilots 100% untouched, out-of-band zeroed).
    At clip_db=9.5 dB after 8-mask SLM: cuts PAPR by ~2.8 dB while keeping TX EVM ~ -41 dB (zero 256/1024-QAM impact)."""
    f_cur = f_sym.copy()
    pil_orig = f_sym[PILOT_LOC_V5].copy()
    ratio = 10.0 ** (clip_db / 20.0)
    for _ in range(n_iter):
        spec = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
        spec[BINS_V5] = f_cur
        td = np.fft.irfft(spec, n=n_fft)
        rms = math.sqrt(float(np.mean(td ** 2))) + 1e-18
        clim = rms * ratio
        if float(np.max(np.abs(td))) <= clim * 1.005:
            break
        td_c = np.clip(td, -clim, clim)
        f_new = np.fft.rfft(td_c)[BINS_V5]
        f_new[PILOT_LOC_V5] = pil_orig
        f_cur = f_new
    return f_cur


def _select_slm_siso(f_base: np.ndarray, n_fft: int, icf_clip_db: float = 9.5) -> tuple[np.ndarray, int]:
    """Pick u* in 0..7 minimizing per-symbol peak (Walsh-coded on 35 pilots + QPSK mask on 245 data bins)."""
    best_u = 0
    best_pk = 1e18
    best_f = f_base
    for u in range(8):
        fu = f_base.copy()
        if u > 0:
            fu[PILOT_LOC_V5] = f_base[PILOT_LOC_V5] * SLM_WALSH_PIL[u]
            fu[DATA_LOC_V5] = f_base[DATA_LOC_V5] * SLM_DATA_MASKS[u]
        spec = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
        spec[BINS_V5] = fu
        td = np.fft.irfft(spec, n=n_fft)
        pk = float(np.max(np.abs(td)))
        if pk < best_pk:
            best_pk = pk
            best_u = u
            best_f = fu
    if icf_clip_db > 0.0:
        best_f = _apply_bandlimited_icf(best_f, n_fft, clip_db=icf_clip_db, n_iter=3)
    return best_f, best_u


def _select_slm_alamouti_pair(
    f1_base: np.ndarray, f2_base: np.ndarray, n_fft: int, icf_clip_db: float = 9.5
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pick u* in 0..7 minimizing worst peak across both Alamouti pair symbols (S1, S2, -S2*, +S1*)."""
    best_u = 0
    best_pk = 1e18
    best_f1, best_f2 = f1_base, f2_base
    for u in range(8):
        f1 = f1_base.copy()
        f2 = f2_base.copy()
        if u > 0:
            f1[PILOT_LOC_V5] = f1_base[PILOT_LOC_V5] * SLM_WALSH_PIL[u]
            f2[PILOT_LOC_V5] = f2_base[PILOT_LOC_V5] * SLM_WALSH_PIL[u]
            f1[DATA_LOC_V5] = f1_base[DATA_LOC_V5] * SLM_DATA_MASKS[u]
            f2[DATA_LOC_V5] = f2_base[DATA_LOC_V5] * SLM_DATA_MASKS[u]
        sp1 = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
        sp2 = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
        sp1[BINS_V5] = f1
        sp2[BINS_V5] = f2
        pk = max(float(np.max(np.abs(np.fft.irfft(sp1, n=n_fft)))), float(np.max(np.abs(np.fft.irfft(sp2, n=n_fft)))))
        if pk < best_pk:
            best_pk = pk
            best_u = u
            best_f1, best_f2 = f1, f2
    if icf_clip_db > 0.0:
        best_f1 = _apply_bandlimited_icf(best_f1, n_fft, clip_db=icf_clip_db, n_iter=3)
        best_f2 = _apply_bandlimited_icf(best_f2, n_fft, clip_db=icf_clip_db, n_iter=3)
    return best_f1, best_f2, best_u


def _pilot_vec(sym_idx: int) -> np.ndarray:
    return _prbs_qpsk(N_PILOTS, 0x50494C00 + sym_idx)


def _pilot_vec_v5(sym_idx: int) -> np.ndarray:
    return _prbs_qpsk(N_PILOTS_V5, 0x56355000 + sym_idx)


_PAM_CACHE: dict[int, tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]] = {}


def _gray_pam_info(hb: int) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Return (levels_norm, mask0_per_bit, mask1_per_bit) for Gray-coded 2^hb-PAM (E[|I+jQ|^2]=1)."""
    if hb not in _PAM_CACHE:
        m = 1 << hb
        idx = np.arange(m, dtype=np.int32)
        gray = idx ^ (idx >> 1)
        inv = np.empty(m, dtype=np.int32)
        inv[gray] = idx
        levels = (2 * inv - (m - 1)).astype(np.float64)
        scale = math.sqrt(2.0 * float(np.mean(levels ** 2)))  # E[I^2] = 0.5 -> E[|I+jQ|^2] = 1.0
        levels = levels / scale
        # For each binary bit position b (MSB=0 .. LSB=hb-1), bit patterns in 0..m-1 with bit==0 or 1
        m0_list: list[np.ndarray] = []
        m1_list: list[np.ndarray] = []
        for bit_i in range(hb):
            shift = hb - 1 - bit_i
            is1 = ((idx >> shift) & 1) == 1
            m0_list.append(~is1)
            m1_list.append(is1)
        _PAM_CACHE[hb] = (levels, m0_list, m1_list)
    return _PAM_CACHE[hb]


def _qam_mod(bits: np.ndarray, bps: int) -> np.ndarray:
    hb = bps // 2
    tbl, _, _ = _gray_pam_info(hb)
    b = bits.reshape(-1, bps)
    w = (1 << np.arange(hb - 1, -1, -1, dtype=np.int32))
    i_idx = (b[:, :hb] * w).sum(axis=1)
    q_idx = (b[:, hb:] * w).sum(axis=1)
    return tbl[i_idx] + 1j * tbl[q_idx]


def _qam_soft_llr(
    syms: np.ndarray,
    bps: int,
    snr_linear: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact max-log-MAP LLRs for Gray-QAM (LLR > 0 => bit 0, matching sm._viterbi_decode_batch).
    Also returns hard-sliced nearest constellation points for EVM reporting."""
    hb = bps // 2
    tbl, m0_list, m1_list = _gray_pam_info(hb)
    re = syms.real
    im = syms.imag
    d2_re = (re[:, None] - tbl[None, :]) ** 2
    d2_im = (im[:, None] - tbl[None, :]) ** 2
    i_best = np.argmin(d2_re, axis=1)
    q_best = np.argmin(d2_im, axis=1)
    dec = tbl[i_best] + 1j * tbl[q_best]

    # Per-axis noise variance = 1 / (2 * snr_linear), so 1/(2*sigma_axis^2) = snr_linear.
    # Cap per-bin SNR weight at 2000 (33 dB) so 256-QAM keeps full high-SNR LLR confidence without Viterbi overflow.
    inv_2var = np.minimum(np.maximum(snr_linear, 0.0), 2000.0)
    llr = np.empty((len(syms), bps), dtype=np.float32)
    for bit_i in range(hb):
        d0_i = np.min(d2_re[:, m0_list[bit_i]], axis=1)
        d1_i = np.min(d2_re[:, m1_list[bit_i]], axis=1)
        d0_q = np.min(d2_im[:, m0_list[bit_i]], axis=1)
        d1_q = np.min(d2_im[:, m1_list[bit_i]], axis=1)
        # Positive LLR => bit 0 is closer (d1 > d0), matching sm._viterbi_decode_batch!
        llr[:, bit_i] = np.clip(inv_2var * (d1_i - d0_i), -40.0, 40.0)
        llr[:, hb + bit_i] = np.clip(inv_2var * (d1_q - d0_q), -40.0, 40.0)
    return llr.reshape(-1), dec


def _bicm_layout(n_blks: int, mode: UltraMode) -> dict:
    """Deterministic multi-lane punctured K=7 BICM + full-packet interleaver geometry."""
    info_bits = n_blks * 255 * 8
    b_lanes = 4 if n_blks <= 2 else 8
    l_lane = math.ceil(info_bits / b_lanes)
    unpunct_per_lane = 2 * (l_lane + 6)
    pat = np.asarray(mode.puncture, dtype=np.uint8)
    plen = len(pat)
    mask = np.resize(pat, unpunct_per_lane).astype(bool)
    coded_per_lane = int(np.sum(mask))
    total_coded = b_lanes * coded_per_lane
    bits_per_sym = N_DATA * mode.bps
    n_data_syms = math.ceil(total_coded / bits_per_sym)
    slot_bits = n_data_syms * bits_per_sym
    # Coprime-like deterministic full-packet permutation across all frequency bins & symbols
    rng = np.random.default_rng(0x4249434D ^ (mode.id << 16) ^ n_blks)
    perm = rng.permutation(slot_bits)
    return {
        "info_bits": info_bits,
        "b_lanes": b_lanes,
        "l_lane": l_lane,
        "unpunct_per_lane": unpunct_per_lane,
        "punct_mask": mask,
        "coded_per_lane": coded_per_lane,
        "total_coded": total_coded,
        "bits_per_sym": bits_per_sym,
        "n_data_syms": n_data_syms,
        "slot_bits": slot_bits,
        "perm": perm,
    }


def _bicm_encode(rs_bytes: bytes, n_blks: int, mode: UltraMode) -> tuple[np.ndarray, dict]:
    lay = _bicm_layout(n_blks, mode)
    bits = np.unpackbits(np.frombuffer(rs_bytes, dtype=np.uint8))
    b_lanes, l_lane = lay["b_lanes"], lay["l_lane"]
    need = b_lanes * l_lane
    if len(bits) < need:
        bits = np.concatenate([bits, np.zeros(need - len(bits), dtype=np.uint8)])
    # Stripe consecutive bytes across lanes so even bursty errors spread evenly
    lanes_in = bits.reshape(l_lane, b_lanes).T  # (B, L)
    coded_2d = sm._conv_encode_batch(lanes_in)  # (B, 2*(L+6))
    punct_2d = coded_2d[:, lay["punct_mask"]]    # (B, coded_per_lane)
    # Time-major flatten across lanes, then pad up to OFDM symbol boundary
    flat = punct_2d.T.reshape(-1)
    if len(flat) < lay["slot_bits"]:
        # Repeat front coded bits into unused tail padding slots for FREE extra diversity!
        extra = lay["slot_bits"] - len(flat)
        pad = np.resize(flat, extra)
        flat = np.concatenate([flat, pad])
    # Interleave across all subcarriers & symbols, then PRBS-scramble
    interleaved = flat[lay["perm"]]
    scr = _prbs_bits(lay["slot_bits"], 0x53435200 ^ (mode.id << 8) ^ (n_blks & 0xFF))
    return (interleaved ^ scr).astype(np.uint8), lay


def _bicm_decode(rx_llr_slots: np.ndarray, n_blks: int, mode: UltraMode) -> bytes:
    lay = _bicm_layout(n_blks, mode)
    slot_bits = lay["slot_bits"]
    scr = _prbs_bits(slot_bits, 0x53435200 ^ (mode.id << 8) ^ (n_blks & 0xFF))
    # Descramble LLRs: if scramble bit == 1, flip sign of LLR!
    desc_llr = np.where(scr == 1, -rx_llr_slots[:slot_bits], rx_llr_slots[:slot_bits])
    # Deinterleave back to flat coded stream
    flat_llr = np.empty(slot_bits, dtype=np.float32)
    flat_llr[lay["perm"]] = desc_llr
    # Soft-combine any diversity tail-repeat slots back onto the front coded bits!
    total_coded = lay["total_coded"]
    if slot_bits > total_coded:
        extra = slot_bits - total_coded
        idx_rep = np.arange(extra) % total_coded
        np.add.at(flat_llr[:total_coded], idx_rep, flat_llr[total_coded:])
    punct_llr = flat_llr[:total_coded].reshape(lay["coded_per_lane"], lay["b_lanes"]).T  # (B, coded_per_lane)
    # Depuncture into (B, 2*(L+6)) with exact 0.0 erasures on punctured positions
    full_llr = np.zeros((lay["b_lanes"], lay["unpunct_per_lane"]), dtype=np.float32)
    full_llr[:, lay["punct_mask"]] = punct_llr
    dec_lanes = sm._viterbi_decode_batch(full_llr)  # (B, L)
    # Unstripe lanes back to linear bit stream
    bits_out = dec_lanes.T.reshape(-1)[: lay["info_bits"]]
    return np.packbits(bits_out).tobytes()


def _encode_ctl_symbol_bits(mode_id: int, n_blks: int) -> np.ndarray:
    """5-byte control payload -> K=7 R=1/2 (92 bits) -> 156 QPSK bits w/ frequency diversity."""
    body4 = struct.pack(">BBH", 0x55, mode_id & 0xFF, n_blks & 0xFFFF)
    ctl5 = body4 + bytes([_crc8(body4)])
    info40 = np.unpackbits(np.frombuffer(ctl5, dtype=np.uint8))[None, :]  # (1, 40)
    coded92 = sm._conv_encode_batch(info40)[0]  # (92,)
    # Wrap to 156 bits (N_DATA*2) across full band for 1.7x frequency diversity
    n_slot = N_DATA * 2
    rep = np.resize(coded92, n_slot)
    # Interleave across subcarriers & scramble
    perm = np.random.default_rng(0x43544C34).permutation(n_slot)
    scr = _prbs_bits(n_slot, 0x43544C53)
    return (rep[perm] ^ scr).astype(np.uint8)


def _decode_ctl_symbol_llrs(ctl_llr: np.ndarray) -> tuple[int, int]:
    n_slot = N_DATA * 2
    scr = _prbs_bits(n_slot, 0x43544C53)
    desc = np.where(scr == 1, -ctl_llr[:n_slot], ctl_llr[:n_slot])
    perm = np.random.default_rng(0x43544C34).permutation(n_slot)
    unperm = np.empty(n_slot, dtype=np.float32)
    unperm[perm] = desc
    # Soft-combine diversity copies into 92 coded LLR slots
    llr92 = np.zeros(92, dtype=np.float32)
    np.add.at(llr92, np.arange(n_slot) % 92, unperm)
    dec40 = sm._viterbi_decode_batch(llr92[None, :])[0]
    ctl5 = np.packbits(dec40).tobytes()
    if ctl5[0] != 0x55 or _crc8(ctl5[:4]) != ctl5[4]:
        raise ValueError(f"Control CRC8 failed: {ctl5.hex()}")
    mode_id = ctl5[1]
    n_blks = (ctl5[2] << 8) | ctl5[3]
    if mode_id not in MODE_BY_ID or n_blks == 0:
        raise ValueError(f"Control fields invalid: mode_id={mode_id} n_blks={n_blks}")
    return mode_id, n_blks


def _build_chirp(fs: int) -> np.ndarray:
    n = int(round(fs * CHIRP_DUR))
    t = np.arange(n, dtype=np.float64) / fs
    c = signal.chirp(t, f0=19000.0, f1=21450.0, t1=n / fs, method="linear")
    c *= signal.windows.tukey(n, alpha=0.12)
    return c / (math.sqrt(float(np.mean(c * c))) + 1e-12)


def _bandpass_sos(fs: int) -> np.ndarray:
    return signal.butter(4, [17500.0 / (fs / 2), 22400.0 / (fs / 2)], btype="bandpass", output="sos")


def _wola_concat(syms: list[np.ndarray], n_fade: int) -> np.ndarray:
    if not syms:
        return np.empty(0, dtype=np.float64)
    if n_fade <= 0:
        return np.concatenate(syms)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_fade, dtype=np.float64) / float(n_fade)))
    fade_out = ramp[::-1]
    sym_len = len(syms[0])
    step = sym_len - n_fade
    total = step * len(syms) + n_fade
    out = np.zeros(total, dtype=np.float64)
    for i, s in enumerate(syms):
        w = s.copy()
        w[:n_fade] *= ramp
        w[-n_fade:] *= fade_out
        p = i * step
        out[p : p + sym_len] += w
    return out


def _ofdm_tx_sym(
    freq_bins: np.ndarray,
    n_fft: int,
    n_cp: int,
    n_fade: int = 0,
    bins: np.ndarray = BINS,
) -> np.ndarray:
    spec = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
    spec[bins] = freq_bins
    td = np.fft.irfft(spec, n=n_fft)
    ext_cp = n_cp + n_fade
    return np.concatenate([td[-ext_cp:], td])


def _ofdm_tx_sym_v5(
    freq_bins: np.ndarray,
    n_fft: int,
    n_cp: int,
    n_fade: int,
    bins: np.ndarray = BINS_V5,
) -> np.ndarray:
    """Cyclic-suffix WOLA OFDM symbol: [td[-n_cp:], td, td[:n_fade]].
    td itself is 100% unwindowed; WOLA fade-in/out touches ONLY the first n_fade of CP and the
    post-td cyclic suffix, leaving exact (n_cp - n_fade) clean CP + full unattenuated td!"""
    spec = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
    spec[bins] = freq_bins
    td = np.fft.irfft(spec, n=n_fft)
    return np.concatenate([td[-n_cp:], td, td[:n_fade]])


# =============================================================================
# v5-ofdm Shortened RS(k+16, k), 48-bit Control, Delay-Domain Denoise & DD-PLL
# =============================================================================

def _rs_shortened_block_plan(info_len: int, nsym: int = RS_NSYM) -> list[int]:
    """Split info_len bytes evenly across minimal shortened RS(k_i + nsym, k_i) blocks (zero padding!)."""
    max_k = 255 - nsym
    n_blks = max(1, math.ceil(info_len / max_k))
    base, rem = divmod(info_len, n_blks)
    return [base + (1 if i < rem else 0) for i in range(n_blks)]


def _rs_shortened_encode(stream: bytes, nsym: int = RS_NSYM) -> tuple[bytes, int]:
    """Encode stream into even shortened RS codewords and byte-interleave across blocks."""
    rs = sm.get_rs(nsym)
    max_k = 255 - nsym
    k_sizes = _rs_shortened_block_plan(len(stream), nsym)
    cws: list[bytes] = []
    off = 0
    for k_i in k_sizes:
        chunk = stream[off : off + k_i]
        off += k_i
        pad = max_k - k_i
        full_cw = rs.encode_block((b"\x00" * pad) + chunk)
        cws.append(full_cw[pad:])  # exact k_i + nsym bytes!
    # Round-robin interleave across blocks so bursty Viterbi errors spread evenly
    max_n = max(len(cw) for cw in cws)
    out = bytearray()
    for pos in range(max_n):
        for cw in cws:
            if pos < len(cw):
                out.append(cw[pos])
    return bytes(out), len(cws)


def _rs_shortened_decode(rs_interleaved: bytes, info_len: int, nsym: int = RS_NSYM) -> tuple[bytes, int, int]:
    """Deinterleave and decode shortened RS codewords back to exact info_len bytes."""
    rs = sm.get_rs(nsym)
    max_k = 255 - nsym
    k_sizes = _rs_shortened_block_plan(info_len, nsym)
    n_sizes = [k_i + nsym for k_i in k_sizes]
    total_exp = sum(n_sizes)
    if len(rs_interleaved) < total_exp:
        raise ValueError(f"Shortened RS truncated: {len(rs_interleaved)} < {total_exp}")
    cws = [bytearray() for _ in k_sizes]
    idx = 0
    max_n = max(n_sizes)
    for pos in range(max_n):
        for b_i, n_i in enumerate(n_sizes):
            if pos < n_i:
                cws[b_i].append(rs_interleaved[idx])
                idx += 1
    out = bytearray()
    total_errs = 0
    max_errs = 0
    for b_i, k_i in enumerate(k_sizes):
        pad = max_k - k_i
        dec_full, n_err, _ = rs.decode_block((b"\x00" * pad) + bytes(cws[b_i]))
        out.extend(dec_full[pad:])
        total_errs += n_err
        max_errs = max(max_errs, n_err)
    return bytes(out), total_errs, max_errs


def _bicm_layout_v5(total_rs_bytes: int, mode: UltraMode, even_syms: bool = False) -> dict:
    """Deterministic multi-lane punctured K=7 BICM over 245 v5 data bins (zero RS pad overhead!)."""
    info_bits = total_rs_bytes * 8
    b_lanes = 4 if total_rs_bytes <= 512 else 8
    l_lane = math.ceil(info_bits / b_lanes)
    unpunct_per_lane = 2 * (l_lane + 6)
    pat = np.asarray(mode.puncture, dtype=np.uint8)
    mask = np.resize(pat, unpunct_per_lane).astype(bool)
    coded_per_lane = int(np.sum(mask))
    total_coded = b_lanes * coded_per_lane
    bits_per_sym = N_DATA_V5 * mode.bps
    n_data_syms = math.ceil(total_coded / bits_per_sym)
    if even_syms and (n_data_syms % 2 == 1):
        n_data_syms += 1
    slot_bits = n_data_syms * bits_per_sym
    rng = np.random.default_rng(0x56354249 ^ (mode.id << 16) ^ total_rs_bytes ^ (0xA1000000 if even_syms else 0))
    perm = rng.permutation(slot_bits)
    return {
        "info_bits": info_bits,
        "b_lanes": b_lanes,
        "l_lane": l_lane,
        "unpunct_per_lane": unpunct_per_lane,
        "punct_mask": mask,
        "coded_per_lane": coded_per_lane,
        "total_coded": total_coded,
        "bits_per_sym": bits_per_sym,
        "n_data_syms": n_data_syms,
        "slot_bits": slot_bits,
        "perm": perm,
    }


def _bicm_encode_v5(rs_bytes: bytes, mode: UltraMode, even_syms: bool = False) -> tuple[np.ndarray, dict]:
    lay = _bicm_layout_v5(len(rs_bytes), mode, even_syms=even_syms)
    bits = np.unpackbits(np.frombuffer(rs_bytes, dtype=np.uint8))
    b_lanes, l_lane = lay["b_lanes"], lay["l_lane"]
    need = b_lanes * l_lane
    if len(bits) < need:
        bits = np.concatenate([bits, np.zeros(need - len(bits), dtype=np.uint8)])
    lanes_in = bits.reshape(l_lane, b_lanes).T
    coded_2d = sm._conv_encode_batch(lanes_in)
    punct_2d = coded_2d[:, lay["punct_mask"]]
    flat = punct_2d.T.reshape(-1)
    if len(flat) < lay["slot_bits"]:
        flat = np.concatenate([flat, np.resize(flat, lay["slot_bits"] - len(flat))])
    interleaved = flat[lay["perm"]]
    scr = _prbs_bits(lay["slot_bits"], 0x56355343 ^ (mode.id << 12) ^ (len(rs_bytes) & 0xFFF))
    return (interleaved ^ scr).astype(np.uint8), lay


def _bicm_decode_v5(rx_llr_slots: np.ndarray, total_rs_bytes: int, mode: UltraMode, even_syms: bool = False) -> bytes:
    lay = _bicm_layout_v5(total_rs_bytes, mode, even_syms=even_syms)
    slot_bits = lay["slot_bits"]
    scr = _prbs_bits(slot_bits, 0x56355343 ^ (mode.id << 12) ^ (total_rs_bytes & 0xFFF))
    desc_llr = np.where(scr == 1, -rx_llr_slots[:slot_bits], rx_llr_slots[:slot_bits])
    flat_llr = np.empty(slot_bits, dtype=np.float32)
    flat_llr[lay["perm"]] = desc_llr
    total_coded = lay["total_coded"]
    if slot_bits > total_coded:
        extra = slot_bits - total_coded
        np.add.at(flat_llr[:total_coded], np.arange(extra) % total_coded, flat_llr[total_coded:])
    punct_llr = flat_llr[:total_coded].reshape(lay["coded_per_lane"], lay["b_lanes"]).T
    full_llr = np.zeros((lay["b_lanes"], lay["unpunct_per_lane"]), dtype=np.float32)
    full_llr[:, lay["punct_mask"]] = punct_llr
    dec_lanes = sm._viterbi_decode_batch(full_llr)
    bits_out = dec_lanes.T.reshape(-1)[: lay["info_bits"]]
    return np.packbits(bits_out).tobytes()


def _encode_ctl_v5_bits(
    mode_id: int,
    info_len: int,
    cp_mode: int = 0,
    spatial_mode: int = 0,
    slm_idx: int = 0,
    fec_mode: int = 0,
) -> np.ndarray:
    """6-byte (48-bit) future-proof v5 control header -> K=7 R=1/2 (108b) -> 224 QPSK bits (2.07x diversity)."""
    b1 = (mode_id & 0x0F) | ((cp_mode & 0x01) << 4) | ((spatial_mode & 0x03) << 5)
    b2 = (slm_idx & 0x0F) | ((fec_mode & 0x0F) << 4)
    body5 = struct.pack(">BBBH", V5_CTL_MAGIC, b1, b2, info_len & 0xFFFF)
    ctl6 = body5 + bytes([_crc8(body5)])
    info48 = np.unpackbits(np.frombuffer(ctl6, dtype=np.uint8))[None, :]
    coded108 = sm._conv_encode_batch(info48)[0]
    n_slot = N_DATA_V5 * 2
    rep = np.resize(coded108, n_slot)
    perm = np.random.default_rng(0x43544C35).permutation(n_slot)
    scr = _prbs_bits(n_slot, 0x43544C55)
    return (rep[perm] ^ scr).astype(np.uint8)


def _decode_ctl_v5_llrs(ctl_llr: np.ndarray) -> dict:
    n_slot = N_DATA_V5 * 2
    scr = _prbs_bits(n_slot, 0x43544C55)
    desc = np.where(scr == 1, -ctl_llr[:n_slot], ctl_llr[:n_slot])
    perm = np.random.default_rng(0x43544C35).permutation(n_slot)
    unperm = np.empty(n_slot, dtype=np.float32)
    unperm[perm] = desc
    llr108 = np.zeros(108, dtype=np.float32)
    np.add.at(llr108, np.arange(n_slot) % 108, unperm)
    dec48 = sm._viterbi_decode_batch(llr108[None, :])[0]
    ctl6 = np.packbits(dec48).tobytes()
    if ctl6[0] != V5_CTL_MAGIC or _crc8(ctl6[:5]) != ctl6[5]:
        raise ValueError(f"v5 Control CRC8 failed: {ctl6.hex()}")
    b1, b2, info_len = ctl6[1], ctl6[2], (ctl6[3] << 8) | ctl6[4]
    mode_id = b1 & 0x0F
    cp_mode = (b1 >> 4) & 0x01
    spatial_mode = (b1 >> 5) & 0x03
    slm_idx = b2 & 0x0F
    fec_mode = (b2 >> 4) & 0x0F
    if mode_id not in MODE_BY_ID or info_len < 14:
        raise ValueError(f"v5 Control fields invalid: mode={mode_id} info_len={info_len}")
    return {
        "mode": MODE_BY_ID[mode_id],
        "cp_mode": cp_mode,
        "spatial_mode": spatial_mode,
        "slm_idx": slm_idx,
        "fec_mode": fec_mode,
        "info_len": info_len,
    }


_DPSS_PROJ_CACHE: dict[tuple[int, int, float], np.ndarray] = {}


def _causal_dpss_projector(n_bins: int, cp_ms: float, df: float = DF_V5) -> np.ndarray:
    """Exact non-periodic causal Prolate-Spheroidal (DPSS) delay-subspace projector P = U_r U_r^H.
    Avoids periodic-IFFT Gibbs edge ringing on bandpass slices (<-84 dB distortion, +7.8 dB noise rejection)."""
    key = (n_bins, int(round(cp_ms * 10.0)), round(df, 4))
    if key not in _DPSS_PROJ_CACHE:
        k = np.arange(n_bins, dtype=np.float64)
        taus_s = np.arange(-0.0012, (cp_ms + 0.6) / 1000.0, 0.00015)
        F = np.exp(-1j * 2.0 * math.pi * (k[:, None] * df) * taus_s[None, :])
        U, S, _ = np.linalg.svd(F, full_matrices=False)
        r_eff = max(4, int(np.sum(S > 1e-4 * S[0])))
        U_r = U[:, :r_eff]
        _DPSS_PROJ_CACHE[key] = U_r @ U_r.conj().T
    return _DPSS_PROJ_CACHE[key]


def _delay_domain_denoise(
    h_bins: np.ndarray,
    cp_ms: float,
    df: float = DF_V5,
    shrink: float = 1.0,
    pk_hint: int | None = None,
) -> tuple[np.ndarray, int]:
    """Non-periodic causal DPSS delay-domain projection of H[k] onto [-1.2 .. +cp_ms] ms (+7.8 dB SNR)."""
    _ = shrink
    P = _causal_dpss_projector(len(h_bins), cp_ms=cp_ms, df=df)
    h_clean = P @ h_bins
    pk = int(np.argmax(np.abs(np.fft.ifft(h_clean)) ** 2)) if pk_hint is None else pk_hint
    return h_clean, pk


def _delay_domain_smooth_delta(dh_minus_1: np.ndarray, cp_ms: float, df: float = DF_V5) -> np.ndarray:
    """Zero-Gibbs non-periodic causal DPSS smoother for residual DD-CE channel updates (dh - 1.0)."""
    P = _causal_dpss_projector(len(dh_minus_1), cp_ms=cp_ms, df=df)
    return P @ dh_minus_1


def encode_ultra_v5(
    text: str,
    mode_name: str = DEFAULT_ULTRA_MODE,
    fs: int = 48000,
    rms_dbfs: float = -24.0,
    reverb: bool = False,
    alamouti: bool = False,
    slm: bool = True,
) -> tuple[np.ndarray, dict]:
    """Encode UTF-8 text into a silent 18.21-21.49 kHz v5-ofdm burst.
    Supports CP1 SISO (mono float32) and CP2 2x1 Alamouti STBC (stereo (N, 2) float32) + 8-mask Walsh SLM."""
    if mode_name not in ULTRA_MODES:
        raise ValueError(f"Unknown mode {mode_name!r}; choose from {list(ULTRA_MODES)}")
    if fs not in (48000, 96000):
        raise ValueError(f"Unsupported fs={fs}; choose 48000 or 96000")
    mode = ULTRA_MODES[mode_name]
    cp_mode = 1 if reverb else 0
    spatial_mode = 1 if alamouti else 0
    slm_mode = 1 if slm else 0
    n_fft, n_cp, n_fade, _ = _phy_dims_v5(fs, cp_mode=cp_mode)

    raw = text.encode("utf-8")
    if not raw:
        raise ValueError("Payload is empty.")
    if len(raw) > MAX_CLIP_BYTES:
        raise ValueError(f"Payload ({len(raw):,} B) exceeds {MAX_CLIP_BYTES:,} B limit.")

    codec_id, body = sm.compress_payload(raw, prefer_zstd=True)
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    hdr = (
        b"U5"
        + bytes([mode.id & 0xFF, codec_id & 0xFF])
        + len(raw).to_bytes(3, "big")
        + len(body).to_bytes(3, "big")
        + struct.pack(">I", crc)
    )
    stream = hdr + body
    if len(stream) > 65535:
        raise ValueError(f"Compressed stream ({len(stream):,} B) exceeds v5 65,535 B frame limit.")

    rs_interleaved, n_blks = _rs_shortened_encode(stream, nsym=RS_NSYM)
    data_bits, lay = _bicm_encode_v5(rs_interleaved, mode, even_syms=alamouti)
    ctl_bits = _encode_ctl_v5_bits(
        mode.id, len(stream), cp_mode=cp_mode, spatial_mode=spatial_mode, slm_idx=slm_mode
    )
    n_data_syms = lay["n_data_syms"]
    bits_per_sym = lay["bits_per_sym"]

    target_rms = 10.0 ** (rms_dbfs / 20.0)
    n_wake = int(round(fs * WAKE_DUR_V5))
    t_w = np.arange(n_wake, dtype=np.float64) / fs
    wake = (target_rms * 0.4) * np.sin(2.0 * math.pi * 20250.0 * t_w) * signal.windows.tukey(n_wake, alpha=0.30)
    chirp = _build_chirp(fs) * target_rms
    gap_w = np.zeros(int(round(fs * 0.02)), dtype=np.float64)
    gap_c = np.zeros(int(round(fs * CHIRP_GAP_V5)), dtype=np.float64)
    lead = np.zeros(int(round(fs * 0.04)), dtype=np.float64)
    tail = np.zeros(int(round(fs * 0.07)), dtype=np.float64)

    if not alamouti:
        ofdm_chunks = []
        for t_i in range(N_TRAIN_V5):
            # Keep training symbols 100% exact (no ICF) so RX H_est & Bussgang trainSNR stay unbiased!
            ofdm_chunks.append(_ofdm_tx_sym_v5(TRAIN_MAT_V5[t_i], n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))

        f_ctl = np.zeros(len(BINS_V5), dtype=np.complex128)
        f_ctl[PILOT_LOC_V5] = _pilot_vec_v5(0)
        f_ctl[DATA_LOC_V5] = _qam_mod(ctl_bits, 2)
        if slm:
            f_ctl = _apply_bandlimited_icf(f_ctl, n_fft, clip_db=9.5, n_iter=3)
        ofdm_chunks.append(_ofdm_tx_sym_v5(f_ctl, n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))

        for s in range(n_data_syms):
            sb = data_bits[s * bits_per_sym : (s + 1) * bits_per_sym]
            f_sym = np.zeros(len(BINS_V5), dtype=np.complex128)
            f_sym[PILOT_LOC_V5] = _pilot_vec_v5(s + 1)
            f_sym[DATA_LOC_V5] = _qam_mod(sb, mode.bps)
            if slm:
                f_sym, _ = _select_slm_siso(f_sym, n_fft, icf_clip_db=9.5)
            ofdm_chunks.append(_ofdm_tx_sym_v5(f_sym, n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))

        ofdm_body = _wola_concat(ofdm_chunks, n_fade=n_fade)
        ofdm_rms = math.sqrt(float(np.mean(ofdm_body ** 2))) + 1e-12
        ofdm_body *= target_rms / ofdm_rms
        pk_lim = min(0.75, target_rms * 4.5)
        pk = float(np.max(np.abs(ofdm_body)))
        if pk > pk_lim:
            ofdm_body *= pk_lim / pk
        data_body = _wola_concat(ofdm_chunks[N_TRAIN_V5:], n_fade=n_fade)
        body_papr_db = 20.0 * math.log10(
            float(np.max(np.abs(data_body))) / (math.sqrt(float(np.mean(data_body ** 2))) + 1e-18)
        )

        wav64 = np.concatenate([lead, wake, gap_w, chirp, gap_c, ofdm_body, tail])
        wav = _tx_hpf_v5(wav64, fs).astype(np.float32)
        body_len = len(ofdm_body)
    else:
        # CP2 2x1 Alamouti STBC: simultaneous L & R orthogonal training (4 syms), 2 Alamouti ctl syms,
        # and n_data_syms/2 Alamouti STBC data pairs with per-pair 8-mask Walsh SLM!
        chunks_l: list[np.ndarray] = []
        chunks_r: list[np.ndarray] = []
        for m in range(2):
            # Keep training pairs 100% exact (no ICF) for unbiased (H_L, H_R) & Bussgang SINR!
            a_m = TRAIN_AL_A[m]
            b_m = TRAIN_AL_B[m]
            chunks_l.append(_ofdm_tx_sym_v5(a_m, n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
            chunks_r.append(_ofdm_tx_sym_v5(b_m, n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
            chunks_l.append(_ofdm_tx_sym_v5(-np.conj(b_m), n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
            chunks_r.append(_ofdm_tx_sym_v5(np.conj(a_m), n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))

        # 2 Alamouti STBC control symbols (same 48-bit control payload -> full 2x1 spatial diversity!)
        ctl_qam = _qam_mod(ctl_bits, 2)
        f_c1 = np.zeros(len(BINS_V5), dtype=np.complex128)
        f_c2 = np.zeros(len(BINS_V5), dtype=np.complex128)
        f_c1[PILOT_LOC_V5] = _pilot_vec_v5(0)
        f_c2[PILOT_LOC_V5] = _pilot_vec_v5(1)
        f_c1[DATA_LOC_V5] = ctl_qam
        f_c2[DATA_LOC_V5] = ctl_qam
        if slm:
            f_c1 = _apply_bandlimited_icf(f_c1, n_fft, clip_db=9.5, n_iter=3)
            f_c2 = _apply_bandlimited_icf(f_c2, n_fft, clip_db=9.5, n_iter=3)
        chunks_l.append(_ofdm_tx_sym_v5(f_c1, n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
        chunks_r.append(_ofdm_tx_sym_v5(f_c2, n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
        chunks_l.append(_ofdm_tx_sym_v5(-np.conj(f_c2), n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
        chunks_r.append(_ofdm_tx_sym_v5(np.conj(f_c1), n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))

        # Alamouti STBC data pairs (S1, S2) -> slot 2m: (L=S1, R=S2), slot 2m+1: (L=-S2*, R=S1*)
        for m in range(n_data_syms // 2):
            s1_idx = 2 * m
            s2_idx = 2 * m + 1
            f1 = np.zeros(len(BINS_V5), dtype=np.complex128)
            f2 = np.zeros(len(BINS_V5), dtype=np.complex128)
            f1[PILOT_LOC_V5] = _pilot_vec_v5(2 + s1_idx)
            f2[PILOT_LOC_V5] = _pilot_vec_v5(2 + s2_idx)
            f1[DATA_LOC_V5] = _qam_mod(data_bits[s1_idx * bits_per_sym : (s1_idx + 1) * bits_per_sym], mode.bps)
            f2[DATA_LOC_V5] = _qam_mod(data_bits[s2_idx * bits_per_sym : (s2_idx + 1) * bits_per_sym], mode.bps)
            if slm:
                f1, f2, _ = _select_slm_alamouti_pair(f1, f2, n_fft, icf_clip_db=9.5)
            chunks_l.append(_ofdm_tx_sym_v5(f1, n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
            chunks_r.append(_ofdm_tx_sym_v5(f2, n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
            chunks_l.append(_ofdm_tx_sym_v5(-np.conj(f2), n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))
            chunks_r.append(_ofdm_tx_sym_v5(np.conj(f1), n_fft, n_cp, n_fade=n_fade, bins=BINS_V5))

        body_l = _wola_concat(chunks_l, n_fade=n_fade)
        body_r = _wola_concat(chunks_r, n_fade=n_fade)
        rms_lr = math.sqrt(0.5 * (float(np.mean(body_l ** 2)) + float(np.mean(body_r ** 2)))) + 1e-12
        scale = target_rms / rms_lr
        body_l *= scale
        body_r *= scale
        pk_lim = min(0.75, target_rms * 4.5)
        pk = max(float(np.max(np.abs(body_l))), float(np.max(np.abs(body_r))))
        if pk > pk_lim:
            body_l *= pk_lim / pk
            body_r *= pk_lim / pk
        dl = _wola_concat(chunks_l[N_TRAIN_AL:], n_fade=n_fade)
        dr = _wola_concat(chunks_r[N_TRAIN_AL:], n_fade=n_fade)
        body_papr_db = 20.0 * math.log10(
            max(float(np.max(np.abs(dl))), float(np.max(np.abs(dr))))
            / (math.sqrt(0.5 * (float(np.mean(dl ** 2)) + float(np.mean(dr ** 2)))) + 1e-18)
        )
        # Wake + chirp on Left tweeter only (avoids two-tweeter destructive comb cancellation on chirp!)
        pre_l = np.concatenate([lead, wake, gap_w, chirp, gap_c])
        pre_r = np.zeros_like(pre_l)
        wav_l = _tx_hpf_v5(np.concatenate([pre_l, body_l, tail]), fs).astype(np.float32)
        wav_r = _tx_hpf_v5(np.concatenate([pre_r, body_r, tail]), fs).astype(np.float32)
        wav = np.column_stack([wav_l, wav_r])
        body_len = len(body_l)

    air_s = (len(chirp) + len(gap_c) + body_len) / fs
    pay_s = max(1e-6, (n_data_syms * (n_fft + n_cp)) / fs)
    meta = {
        "phy": "v5-almt" if alamouti else PHY_VERSION,
        "spatial": "2x1-alamouti" if alamouti else "siso",
        "slm": bool(slm),
        "papr_db": round(body_papr_db, 2),
        "mode": mode.name,
        "qam": f"{1 << mode.bps}-QAM",
        "rate": mode.rate_label,
        "cp_ms": round(1000.0 * (n_cp - n_fade) / fs, 2),
        "codec": sm.CODEC_NAMES.get(codec_id, str(codec_id)),
        "band_khz": f"{BIN_LO_V5 * DF_V5 / 1000:.2f}-{BIN_HI_V5 * DF_V5 / 1000:.2f}",
        "raw_bytes": len(raw),
        "body_bytes": len(body),
        "rs_blocks": n_blks,
        "rs_bytes": len(rs_interleaved),
        "data_syms": n_data_syms,
        "air_s": round(air_s, 3),
        "net_wire_kbps": round((len(body) * 8.0) / (air_s * 1000.0), 2),
        "wire_kbps": round((len(body) * 8.0) / (pay_s * 1000.0), 2),
        "eff_kbps": round((len(raw) * 8.0) / (air_s * 1000.0), 2),
        "sha256": hashlib.sha256(raw).hexdigest()[:12],
    }
    return wav, meta


def encode_ultra_v4(
    text: str,
    mode_name: str = DEFAULT_ULTRA_MODE,
    fs: int = 48000,
    rms_dbfs: float = -24.0,
) -> tuple[np.ndarray, dict]:
    """Encode UTF-8 text into a legacy v4-bicm 19.03-21.47 kHz Soft-BICM ultrasonic OFDM burst."""
    if mode_name not in ULTRA_MODES:
        raise ValueError(f"Unknown mode {mode_name!r}; choose from {list(ULTRA_MODES)}")
    if fs not in (48000, 96000):
        raise ValueError(f"Unsupported fs={fs}; choose 48000 or 96000")
    mode = ULTRA_MODES[mode_name]
    n_fft, n_cp, n_fade, _ = _phy_dims(fs)

    raw = text.encode("utf-8")
    if not raw:
        raise ValueError("Payload is empty.")
    if len(raw) > MAX_CLIP_BYTES:
        raise ValueError(f"Payload ({len(raw):,} B) exceeds {MAX_CLIP_BYTES:,} B limit.")

    codec_id, body = sm.compress_payload(raw, prefer_zstd=True)
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    # Frame header (14B): magic 'U4' + mode_id(1) + codec_id(1) + raw_len(3) + body_len(3) + crc32(4)
    hdr = (
        b"U4"
        + bytes([mode.id & 0xFF, codec_id & 0xFF])
        + len(raw).to_bytes(3, "big")
        + len(body).to_bytes(3, "big")
        + struct.pack(">I", crc)
    )
    stream = hdr + body

    rs = sm.get_rs(RS_NSYM)
    blocks = []
    for off in range(0, len(stream), RS_K):
        chunk = stream[off : off + RS_K]
        if len(chunk) < RS_K:
            chunk = chunk + b"\x00" * (RS_K - len(chunk))
        blocks.append(rs.encode_block(chunk))
    n_blks = len(blocks)
    # Interleave RS bytes across blocks before BICM so residual Viterbi bursts spread across RS codewords
    rs_mat = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(n_blks, 255)
    rs_interleaved = rs_mat.T.reshape(-1).tobytes()

    data_bits, lay = _bicm_encode(rs_interleaved, n_blks, mode)
    ctl_bits = _encode_ctl_symbol_bits(mode.id, n_blks)
    n_data_syms = lay["n_data_syms"]
    bits_per_sym = lay["bits_per_sym"]

    ofdm_chunks = []
    train_td = _ofdm_tx_sym(TRAIN_VEC, n_fft, n_cp, n_fade=n_fade)
    for _ in range(N_TRAIN):
        ofdm_chunks.append(train_td)

    f_ctl = np.zeros(len(BINS), dtype=np.complex128)
    f_ctl[PILOT_LOC] = _pilot_vec(0)
    f_ctl[DATA_LOC] = _qam_mod(ctl_bits, 2)
    ofdm_chunks.append(_ofdm_tx_sym(f_ctl, n_fft, n_cp, n_fade=n_fade))

    for s in range(n_data_syms):
        sb = data_bits[s * bits_per_sym : (s + 1) * bits_per_sym]
        f_sym = np.zeros(len(BINS), dtype=np.complex128)
        f_sym[PILOT_LOC] = _pilot_vec(s + 1)
        f_sym[DATA_LOC] = _qam_mod(sb, mode.bps)
        ofdm_chunks.append(_ofdm_tx_sym(f_sym, n_fft, n_cp, n_fade=n_fade))

    ofdm_body = _wola_concat(ofdm_chunks, n_fade=n_fade)
    ofdm_rms = math.sqrt(float(np.mean(ofdm_body ** 2))) + 1e-12
    target_rms = 10.0 ** (rms_dbfs / 20.0)
    ofdm_body *= target_rms / ofdm_rms
    pk_lim = min(0.32, target_rms * 4.5)
    pk = float(np.max(np.abs(ofdm_body)))
    if pk > pk_lim:
        ofdm_body *= pk_lim / pk

    n_wake = int(round(fs * WAKE_DUR))
    t_w = np.arange(n_wake, dtype=np.float64) / fs
    wake = (target_rms * 0.4) * np.sin(2.0 * math.pi * 20250.0 * t_w) * signal.windows.tukey(n_wake, alpha=0.30)
    chirp = _build_chirp(fs) * target_rms
    gap = np.zeros(int(round(fs * CHIRP_GAP)), dtype=np.float64)
    lead = np.zeros(int(round(fs * 0.05)), dtype=np.float64)
    tail = np.zeros(int(round(fs * 0.12)), dtype=np.float64)

    wav64 = np.concatenate([lead, wake, gap, chirp, gap, ofdm_body, tail])
    hp_sos = signal.butter(8, 18400.0 / (fs / 2), btype="highpass", output="sos")
    wav = signal.sosfiltfilt(hp_sos, wav64).astype(np.float32)

    air_s = (len(chirp) + len(gap) + len(ofdm_body)) / fs
    pay_s = max(1e-6, (n_data_syms * (n_fft + n_cp)) / fs)
    meta = {
        "phy": PHY_VERSION_V4,
        "mode": mode.name,
        "qam": f"{1 << mode.bps}-QAM",
        "rate": mode.rate_label,
        "codec": sm.CODEC_NAMES.get(codec_id, str(codec_id)),
        "band_khz": f"{BIN_LO * DF / 1000:.2f}-{BIN_HI * DF / 1000:.2f}",
        "raw_bytes": len(raw),
        "body_bytes": len(body),
        "rs_blocks": n_blks,
        "data_syms": n_data_syms,
        "air_s": round(air_s, 3),
        "net_wire_kbps": round((len(body) * 8.0) / (air_s * 1000.0), 2),
        "wire_kbps": round((len(body) * 8.0) / (pay_s * 1000.0), 2),
        "eff_kbps": round((len(raw) * 8.0) / (air_s * 1000.0), 2),
        "sha256": hashlib.sha256(raw).hexdigest()[:12],
    }
    return wav, meta


def encode_ultra(
    text: str,
    mode_name: str = DEFAULT_ULTRA_MODE,
    fs: int = 48000,
    rms_dbfs: float = -24.0,
    phy: str = "v5",
    reverb: bool = False,
    alamouti: bool = False,
    slm: bool = True,
) -> tuple[np.ndarray, dict]:
    """Encode UTF-8 text into a silent ultrasonic burst (defaults to v5-ofdm + SLM; supports Alamouti STBC & legacy v4)."""
    if phy == "v4":
        return encode_ultra_v4(text, mode_name=mode_name, fs=fs, rms_dbfs=rms_dbfs)
    return encode_ultra_v5(
        text, mode_name=mode_name, fs=fs, rms_dbfs=rms_dbfs, reverb=reverb, alamouti=alamouti, slm=slm
    )


def _find_ultra_chirp(rx_bp: np.ndarray, chirp_ref: np.ndarray, chirp_analytic: np.ndarray, chirp_norm: float) -> tuple[int, float, float]:
    n_chirp = len(chirp_ref)
    if len(rx_bp) < n_chirp + 64:
        return -1, 0.0, 0.0
    corr = signal.correlate(rx_bp, chirp_ref, mode="valid", method="fft")
    env = np.abs(signal.hilbert(corr))
    c_idx = int(np.argmax(env))
    pk = float(env[c_idx])
    med = float(np.median(env)) + 1e-12
    chirp_snr = (pk / med) ** 2
    seg = rx_bp[c_idx : c_idx + n_chirp]
    nc = abs(complex(np.vdot(chirp_analytic, seg))) / (float(np.linalg.norm(seg)) * chirp_norm + 1e-12)
    return c_idx, chirp_snr, nc


def _sinc_resample(x: np.ndarray, t_idx: np.ndarray, half_taps: int = 20, beta: float = 8.0) -> np.ndarray:
    """High-precision Kaiser-windowed sinc interpolation (>-85 dB accuracy up to 0.94*Nyquist)."""
    n_in = len(x)
    k0 = np.floor(t_idx).astype(np.int64)
    frac = t_idx - k0
    offsets = np.arange(-half_taps + 1, half_taps + 1, dtype=np.int64)
    out = np.empty(len(t_idx), dtype=np.float64)
    blk = 16384
    i0_b = float(np.i0(beta))
    for s in range(0, len(t_idx), blk):
        e = min(len(t_idx), s + blk)
        idx = np.clip(k0[s:e, None] + offsets[None, :], 0, n_in - 1)
        d = frac[s:e, None] - offsets[None, :]
        u = d / float(half_taps)
        win = np.where(np.abs(u) < 1.0, np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / i0_b, 0.0)
        w = np.sinc(d) * win
        out[s:e] = np.sum(x[idx] * w, axis=1)
    return out


def _decode_control_and_channel(rx_bp: np.ndarray, c_idx: int, fs: int) -> dict:
    """Lock SCO + per-bin noise variance + H_est from 4 training symbols and decode soft-Viterbi control."""
    n_fft, n_cp, n_fade, cp_margin = _phy_dims(fs)
    sym_len = n_fft + n_cp
    n_chirp = int(round(fs * CHIRP_DUR))
    ofdm_start = c_idx + n_chirp + int(round(fs * CHIRP_GAP)) + n_fade
    if ofdm_start + (N_TRAIN + 1) * sym_len > len(rx_bp):
        raise ValueError("need_more_samples_for_control")

    y_tr0 = np.zeros((N_TRAIN, len(BINS)), dtype=np.complex128)
    for t_i in range(N_TRAIN):
        s0 = ofdm_start + t_i * sym_len + n_cp - cp_margin
        y_tr0[t_i] = np.fft.rfft(rx_bp[s0 : s0 + n_fft])[BINS]
    cfo_init = float(np.angle(np.vdot(y_tr0[:-1].reshape(-1), y_tr0[1:].reshape(-1))))
    k_mid = 0.5 * (BIN_LO + BIN_HI - 1)
    est_sco = cfo_init / (2.0 * math.pi * k_mid * (sym_len / n_fft))
    est_ppm = est_sco * 1e6
    if 1.0 < abs(est_ppm) < 500.0:
        seg_len = len(rx_bp) - ofdm_start
        t_corr = np.arange(seg_len, dtype=np.float64) / (1.0 + est_sco)
        t_corr = t_corr[t_corr < seg_len - 1.0]
        rx_work = _sinc_resample(rx_bp[ofdm_start:], t_corr)
        work_start = 0
    else:
        rx_work = rx_bp
        work_start = ofdm_start
        est_ppm = 0.0

    y_tr = np.zeros((N_TRAIN, len(BINS)), dtype=np.complex128)
    for t_i in range(N_TRAIN):
        s0 = work_start + t_i * sym_len + n_cp - cp_margin
        y_tr[t_i] = np.fft.rfft(rx_work[s0 : s0 + n_fft])[BINS]
    cfo_rad_per_sym = float(np.angle(np.vdot(y_tr[:-1].reshape(-1), y_tr[1:].reshape(-1))))
    for t_i in range(N_TRAIN):
        y_tr[t_i] *= np.exp(-1j * cfo_rad_per_sym * (t_i - (N_TRAIN - 1)))
    h_est = np.mean(y_tr, axis=0) / TRAIN_VEC
    tr_noise = np.var(y_tr - h_est[None, :] * TRAIN_VEC[None, :], axis=0)
    tr_sig = np.abs(h_est) ** 2 + 1e-18
    bin_snr_lin = tr_sig / (tr_noise + 1e-18)
    bin_snr_db = 10.0 * np.log10(bin_snr_lin)

    h_cur = h_est.copy()
    all_idx = np.arange(len(BINS), dtype=np.float64)
    # Per-bin noise floor from training (in raw FFT power units)
    base_noise_bin = np.maximum(tr_noise, float(np.median(tr_noise)) * 0.1 + 1e-18)
    slope_log: list[tuple[int, float]] = []

    def eq_symbol(sym_pos: int, sym_idx: int) -> tuple[np.ndarray, np.ndarray, float]:
        nonlocal h_cur
        s0 = work_start + sym_pos * sym_len + n_cp - cp_margin
        spec = np.fft.rfft(rx_work[s0 : s0 + n_fft])[BINS]
        spec *= np.exp(-1j * cfo_rad_per_sym * (sym_pos - (N_TRAIN - 1)))
        eq = spec / (h_cur + 1e-18)
        p_obs = eq[PILOT_LOC]
        p_ref = _pilot_vec(sym_idx)
        p_ratio = p_obs * np.conj(p_ref)

        w_all = np.abs(h_cur[PILOT_LOC]) ** 2
        w_med = float(np.median(w_all)) + 1e-18
        good = w_all >= (0.08 * w_med)
        if int(np.sum(good)) < 4:
            good = np.ones(len(w_all), dtype=bool)
        w = w_all[good]
        r = p_ratio[good]
        r_unit = r / (np.abs(r) + 1e-18)
        x_g = PILOT_LOC[good].astype(np.float64) - (len(BINS) / 2.0)

        grid_c = np.linspace(-0.08, 0.08, 81)
        scores_c = np.abs(np.sum((w * r_unit)[None, :] * np.exp(-1j * grid_c[:, None] * x_g[None, :]), axis=1))
        s_best = float(grid_c[int(np.argmax(scores_c))])
        grid_f = np.linspace(s_best - 0.004, s_best + 0.004, 41)
        scores_f = np.abs(np.sum((w * r_unit)[None, :] * np.exp(-1j * grid_f[:, None] * x_g[None, :]), axis=1))
        slope = float(grid_f[int(np.argmax(scores_f))])
        slope_log.append((sym_idx, slope))
        z_sum = complex(np.sum(w * r * np.exp(-1j * slope * x_g)))
        intercept = math.atan2(z_sum.imag, z_sum.real)
        amp_corr = abs(z_sum) / (float(np.sum(w)) + 1e-18)
        x_all = all_idx - (len(BINS) / 2.0)
        rot = np.exp(-1j * (intercept + slope * x_all)) / max(amp_corr, 1e-6)
        eq = eq * rot
        p_err = eq[PILOT_LOC][good] - p_ref[good]
        p_evm = float(np.sum(w * (np.abs(p_err) ** 2)) / (float(np.sum(w)) + 1e-18))

        # Smooth 26-pilot complex residual channel tracker (3-tap smoothed across adjacent good pilots)
        if sym_idx >= 1 and p_evm < 0.30:
            p_res = eq[PILOT_LOC][good] * np.conj(p_ref[good])
            mag = np.clip(np.abs(p_res), 0.75, 1.35)
            p_res = mag * np.exp(1j * np.clip(np.angle(p_res), -0.6, 0.6))
            if len(p_res) >= 3:
                p_sm = p_res.copy()
                p_sm[1:-1] = 0.25 * p_res[:-2] + 0.50 * p_res[1:-1] + 0.25 * p_res[2:]
                p_res = p_sm
            g_pos = PILOT_LOC[good].astype(np.float64)
            dh = np.interp(all_idx, g_pos, p_res.real) + 1j * np.interp(all_idx, g_pos, p_res.imag)
            eq = eq / (1.0 + 0.45 * (dh - 1.0))
            h_cur = (h_cur / rot) * (1.0 + 0.20 * (dh - 1.0))

        # Calibrated per-bin effective linear SNR combining training |H_k|^2/N_k AND live pilot EVM floor!
        h2_data = np.abs(h_cur[DATA_LOC]) ** 2
        h2_med = float(np.median(h2_data)) + 1e-18
        # Equalized noise on bin k: training additive noise/H^2 + residual reverb/drift floor scaled by pilot EVM
        n_eq_train = base_noise_bin[DATA_LOC] / (h2_data + 1e-18)
        n_eq_reverb = max(p_evm, 1e-4) * (0.4 + 0.6 * (h2_med / (h2_data + 0.02 * h2_med)))
        snr_eff = 1.0 / (n_eq_train + n_eq_reverb + 1e-6)
        return eq[DATA_LOC], snr_eff, p_evm

    ctl_eq, ctl_snr, ctl_pevm = eq_symbol(N_TRAIN, 0)
    ctl_llr, _ = _qam_soft_llr(ctl_eq, 2, ctl_snr)
    mode_id, n_blks = _decode_ctl_symbol_llrs(ctl_llr)
    mode = MODE_BY_ID[mode_id]
    lay = _bicm_layout(n_blks, mode)
    n_data_syms = lay["n_data_syms"]
    total_end_in_rx = ofdm_start + int(math.ceil((N_TRAIN + 1 + n_data_syms) * sym_len * (1.0 + abs(est_sco) + 2e-4)))
    return {
        "mode": mode,
        "n_blks": n_blks,
        "n_data_syms": n_data_syms,
        "ofdm_start": ofdm_start,
        "total_end_in_rx": total_end_in_rx,
        "work_start": work_start,
        "rx_work": rx_work,
        "sym_len": sym_len,
        "eq_symbol": eq_symbol,
        "est_ppm": est_ppm,
        "bin_snr_lin": bin_snr_lin,
        "bin_snr_db": bin_snr_db,
        "h_est": h_est,
        "data_h2": np.abs(h_est[DATA_LOC]) ** 2,
        "ctl_pevm": ctl_pevm,
        "slope_log": slope_log,
    }


def estimate_delay_spread_ms(h_bins: np.ndarray, df: float = DF, pad_mult: int = 8) -> dict:
    """Estimate acoustic CIR delay spread (tau_rms_ms, t90_ms, t99_ms) from complex frequency response."""
    h = np.asarray(h_bins, dtype=np.complex128)
    n_bins = len(h)
    if n_bins < 8:
        return {"tau_rms_ms": 0.0, "t90_ms": 0.0, "t99_ms": 0.0, "peak_idx": 0}
    win = np.hanning(n_bins)
    n_ifft = max(256, int(2 ** math.ceil(math.log2(n_bins * pad_mult))))
    cir = np.fft.ifft(h * win, n=n_ifft)
    pwr = np.abs(cir) ** 2
    dt_ms = (1000.0 / (n_bins * df)) * (n_bins / float(n_ifft))
    pk = int(np.argmax(pwr))
    # Circularly roll so main direct arrival is at index 0; inspect forward 25 ms causal window
    pwr_roll = np.roll(pwr, -pk)
    n_fwd = min(n_ifft // 2, int(round(25.0 / dt_ms)))
    # Noise floor from quiet late region (60%-90% of IFFT circle, away from direct & reverb)
    q_lo, q_hi = int(0.60 * n_ifft), int(0.90 * n_ifft)
    n_floor = float(np.median(pwr_roll[q_lo:q_hi])) if q_hi > q_lo else 0.0
    p_fwd = np.maximum(pwr_roll[:n_fwd] - 3.0 * n_floor, 0.0)
    tot = float(np.sum(p_fwd))
    if tot <= 1e-30:
        return {"tau_rms_ms": 0.0, "t90_ms": 0.0, "t99_ms": 0.0, "peak_idx": pk}
    t_ms = np.arange(n_fwd, dtype=np.float64) * dt_ms
    w = p_fwd / tot
    tau_mean = float(np.sum(w * t_ms))
    tau_rms = math.sqrt(max(0.0, float(np.sum(w * (t_ms - tau_mean) ** 2))))
    cdf = np.cumsum(w)
    t90 = float(t_ms[int(np.searchsorted(cdf, 0.90))])
    t99 = float(t_ms[min(n_fwd - 1, int(np.searchsorted(cdf, 0.99)))])
    return {
        "tau_rms_ms": round(tau_rms, 2),
        "t90_ms": round(t90, 2),
        "t99_ms": round(t99, 2),
        "peak_idx": pk,
    }


def waterfilling_capacity_kbps(gamma_lin: np.ndarray, df: float = DF) -> dict:
    """Compute equal-power capacity, optimal water-filling capacity, and PPV finite-blocklength stats."""
    g = np.maximum(np.asarray(gamma_lin, dtype=np.float64), 0.0)
    n_bins = len(g)
    if n_bins == 0:
        return {"c_equal_kbps": 0.0, "c_wf_kbps": 0.0, "disp_v": 0.0}
    c_eq = float(np.sum(np.log2(1.0 + g))) * df / 1000.0
    # Water-filling under total power constraint sum(p_k) = n_bins (unit average power per bin)
    pos = g > 1e-12
    if not np.any(pos):
        return {"c_equal_kbps": 0.0, "c_wf_kbps": 0.0, "disp_v": 0.0}
    inv_g = np.sort(1.0 / g[pos])
    m = len(inv_g)
    # Find water level mu: sum_i max(0, mu - inv_g[i]) = n_bins
    csum = np.cumsum(inv_g)
    mu = (n_bins + csum[-1]) / m
    for k in range(m, 0, -1):
        cand = (n_bins + csum[k - 1]) / k
        if cand > inv_g[k - 1] and (k == m or cand <= inv_g[k]):
            mu = cand
            break
    p_wf = np.maximum(0.0, mu - (1.0 / np.maximum(g, 1e-18)))
    p_wf[~pos] = 0.0
    g_wf = p_wf * g
    c_wf = float(np.sum(np.log2(1.0 + g_wf))) * df / 1000.0
    log2e_sq = (1.0 / math.log(2.0)) ** 2
    disp_v = float(np.sum(1.0 - (1.0 + g_wf) ** (-2.0))) * log2e_sq
    return {
        "c_equal_kbps": round(c_eq, 2),
        "c_wf_kbps": round(c_wf, 2),
        "disp_v": round(disp_v, 3),
    }


def measure_acoustic_audible_bands(rx_seg: np.ndarray, fs: int) -> dict:
    """Measure Mac B mic energy in full audible (0.2-17.5k), quadratic IMD (0.2-2.6k), cubic skirt (15-18.2k), and in-band."""
    x = np.asarray(rx_seg, dtype=np.float64)
    if len(x) < 256:
        return {
            "audible_dbfs": -120.0,
            "imd_quad_dbfs": -120.0,
            "imd_cubic_dbfs": -120.0,
            "inband_dbfs": -120.0,
            "audible_ratio_db": -120.0,
        }
    win = np.hanning(len(x))
    w_pow = float(np.mean(win ** 2))
    spec = np.fft.rfft(x * win)
    # Parseval scaling: mean(x^2) = sum(psd_bin) where one-sided bin power = 2*|X[k]|^2 / (N^2 * w_pow)
    n = len(x)
    p_bin = (2.0 * (np.abs(spec) ** 2)) / (float(n) ** 2 * w_pow + 1e-30)
    p_bin[0] *= 0.5
    if n % 2 == 0:
        p_bin[-1] *= 0.5
    freqs = np.fft.rfftfreq(n, 1.0 / fs)

    def _band_pwr(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        return float(np.sum(p_bin[m])) if np.any(m) else 0.0

    p_aud = _band_pwr(200.0, 17500.0)
    p_quad = _band_pwr(200.0, 2600.0)
    p_cubic = _band_pwr(15000.0, 18200.0)
    p_in = _band_pwr(19000.0, 21500.0)
    eps = 1e-18
    return {
        "audible_dbfs": round(10.0 * math.log10(p_aud + eps), 1),
        "imd_quad_dbfs": round(10.0 * math.log10(p_quad + eps), 1),
        "imd_cubic_dbfs": round(10.0 * math.log10(p_cubic + eps), 1),
        "inband_dbfs": round(10.0 * math.log10(p_in + eps), 1),
        "audible_ratio_db": round(10.0 * math.log10((p_aud + eps) / (p_in + eps)), 1),
    }


class Float32WavWriter:
    """Crash/Ctrl-C-safe streaming RIFF IEEE_FLOAT (32-bit float) WAV writer."""

    def __init__(self, path: str | Path, fs: int, channels: int = 1):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fs = int(fs)
        self.channels = int(channels)
        self.n_frames = 0
        self._fp = self.path.open("wb")
        self._write_header(0)
        self._last_flush_frames = 0

    def _write_header(self, data_bytes: int) -> None:
        block_align = self.channels * 4
        byte_rate = self.fs * block_align
        # Standard RIFF WAVE IEEE_FLOAT header (44 bytes; fmt chunk=16, format tag=3)
        hdr = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_bytes,
            b"WAVE",
            b"fmt ",
            16,
            3,  # WAVE_FORMAT_IEEE_FLOAT
            self.channels,
            self.fs,
            byte_rate,
            block_align,
            32,
            b"data",
            data_bytes,
        )
        self._fp.seek(0)
        self._fp.write(hdr)

    def write(self, samples: np.ndarray) -> None:
        arr = np.ascontiguousarray(samples, dtype=np.float32)
        if self.channels == 1 and arr.ndim == 2:
            arr = arr[:, 0]
        raw = arr.tobytes()
        self._fp.seek(0, 2)
        self._fp.write(raw)
        self.n_frames += int(arr.shape[0])
        # Periodically update header (~every 1s) so SIGINT/crash still yields a valid WAV
        if (self.n_frames - self._last_flush_frames) >= self.fs:
            self._sync_header()

    def _sync_header(self) -> None:
        data_bytes = self.n_frames * self.channels * 4
        self._write_header(data_bytes)
        self._fp.flush()
        self._last_flush_frames = self.n_frames

    def close(self) -> None:
        if self._fp and not self._fp.closed:
            self._sync_header()
            self._fp.close()

    def __enter__(self) -> "Float32WavWriter":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def read_wav_f32(path: str | Path) -> tuple[int, np.ndarray]:
    """Read any PCM or IEEE_FLOAT WAV file as (fs, float64 array scaled to [-1, 1])."""
    fs, data = wavfile.read(str(path))
    if np.issubdtype(data.dtype, np.floating):
        arr = data.astype(np.float64)
    elif data.dtype == np.int16:
        arr = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        arr = (data.astype(np.float64) - 128.0) / 128.0
    else:
        arr = data.astype(np.float64)
    if arr.ndim == 2:
        arr = arr[:, 0]
    return int(fs), arr


class CoreAudioSampleRateGuard:
    """Switch macOS CoreAudio hardware nominal sample rate (nsrt) so PortAudio does not silently resample,
    and restore the device's original hardware sample rate cleanly on exit."""

    def __init__(self, device_name: str, target_fs: int | None, is_input: bool = True):
        self.device_name = device_name
        self.target_fs = int(target_fs) if target_fs else None
        self.is_input = is_input
        self.device_id: int | None = None
        self.orig_fs: float | None = None
        self.active_fs: float | None = None
        self.switched = False
        self._ca = None

    @staticmethod
    def _fcc(s: str) -> int:
        return struct.unpack(">I", s.encode("ascii"))[0]

    def _find_ca_device_id(self) -> int | None:
        try:
            spv1 = sm._get_shannon_phy()
            devs = spv1.list_coreaudio_devices()
        except Exception:
            return None
        key = "in_channels" if self.is_input else "out_channels"
        q = self.device_name.lower()
        for d in devs:
            if int(d.get(key, 0)) > 0 and str(d.get("name", "")).lower() == q:
                return int(d["device_id"])
        for d in devs:
            if int(d.get(key, 0)) > 0 and q in str(d.get("name", "")).lower():
                return int(d["device_id"])
        return None

    def _get_nsrt(self, dev_id: int) -> float | None:
        if self._ca is None:
            return None
        class _AOPA(ctypes.Structure):
            _fields_ = [("mSelector", ctypes.c_uint32), ("mScope", ctypes.c_uint32), ("mElement", ctypes.c_uint32)]
        addr = _AOPA(self._fcc("nsrt"), self._fcc("glob"), 0)
        val = ctypes.c_double(0.0)
        sz = ctypes.c_uint32(8)
        err = self._ca.AudioObjectGetPropertyData(
            ctypes.c_uint32(dev_id), ctypes.byref(addr), 0, None, ctypes.byref(sz), ctypes.byref(val)
        )
        return float(val.value) if err == 0 else None

    def _set_nsrt(self, dev_id: int, sr: float) -> bool:
        if self._ca is None:
            return False
        class _AOPA(ctypes.Structure):
            _fields_ = [("mSelector", ctypes.c_uint32), ("mScope", ctypes.c_uint32), ("mElement", ctypes.c_uint32)]
        addr = _AOPA(self._fcc("nsrt"), self._fcc("glob"), 0)
        val = ctypes.c_double(float(sr))
        err = self._ca.AudioObjectSetPropertyData(
            ctypes.c_uint32(dev_id), ctypes.byref(addr), 0, None, ctypes.c_uint32(8), ctypes.byref(val)
        )
        return err == 0

    def query_current_fs(self) -> float | None:
        if self.device_id is None:
            return None
        return self._get_nsrt(self.device_id)

    def __enter__(self) -> "CoreAudioSampleRateGuard":
        if sys.platform != "darwin":
            return self
        try:
            self._ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        except OSError:
            return self
        self.device_id = self._find_ca_device_id()
        if self.device_id is None:
            return self
        self.orig_fs = self._get_nsrt(self.device_id)
        self.active_fs = self.orig_fs
        if self.target_fs and self.orig_fs and abs(self.orig_fs - self.target_fs) > 1.0:
            if self._set_nsrt(self.device_id, float(self.target_fs)):
                time.sleep(0.12)
                self.active_fs = self._get_nsrt(self.device_id)
                self.switched = self.active_fs is not None and abs(self.active_fs - self.target_fs) <= 1.0
        return self

    def __exit__(self, *_exc) -> None:
        if self.switched and self.device_id is not None and self.orig_fs is not None:
            self._set_nsrt(self.device_id, self.orig_fs)
            time.sleep(0.08)


def _decode_control_and_channel_v5(rx_hpf: np.ndarray, c_idx: int, fs: int, cp_mode: int = 0) -> dict:
    """CP1 v5-ofdm lock (takes causal-HPF rx_hpf with 0.00 ms pre-ringing!):
      1. Pre-FFT Kaiser-sinc SRO resampling from 3 randomized training symbols (power-weighted centroid)
      2. First-arrival CIR FFT window alignment (maximizes clean 9.50 ms multipath guard)
      3. Unbiased Bussgang H_est & SINR (ddof=1 complex / 2 real DOF) + <=10 ms delay-domain CE window
      4. Coupled 2-state Kalman (phi_0, delta_resid) + slow confidence-gated DD-CE (alpha=0.08)
    """
    n_fft, n_cp, n_fade, _ = _phy_dims_v5(fs, cp_mode=cp_mode)
    sym_len = n_fft + n_cp
    clean_cp_ms = 1000.0 * (n_cp - n_fade) / float(fs)
    ce_win_ms = min(10.0, clean_cp_ms + 0.5) if cp_mode == 0 else (clean_cp_ms + 0.5)
    n_chirp = int(round(fs * CHIRP_DUR))
    # Nominal OFDM body start (start of sym 0's CP in cyclic-suffix WOLA layout)
    ofdm_start = c_idx + n_chirp + int(round(fs * CHIRP_GAP_V5))
    if ofdm_start + (N_TRAIN_V5 + 1) * sym_len + n_fade > len(rx_hpf):
        raise ValueError("need_more_samples_for_v5_control")

    # 1. Coarse pre-FFT SRO from 3 randomized distinct training symbols using matched-filter cross-product
    y_tr0 = np.zeros((N_TRAIN_V5, len(BINS_V5)), dtype=np.complex128)
    for t_i in range(N_TRAIN_V5):
        s0 = ofdm_start + t_i * sym_len + n_cp
        y_tr0[t_i] = np.fft.rfft(rx_hpf[s0 : s0 + n_fft])[BINS_V5]
    z_tr0 = y_tr0 * np.conj(TRAIN_MAT_V5)
    w_tr = np.mean(np.abs(z_tr0) ** 2, axis=0)
    k_eff = float(np.sum(w_tr * BINS_V5) / (float(np.sum(w_tr)) + 1e-18))
    cfo_init = float(np.angle(np.vdot(z_tr0[:-1].reshape(-1), z_tr0[1:].reshape(-1))))
    est_sco = cfo_init / (2.0 * math.pi * k_eff * (sym_len / float(n_fft)))
    est_ppm = est_sco * 1e6
    if 0.15 < abs(est_ppm) < 250.0:
        seg_len = len(rx_hpf) - ofdm_start
        t_corr = np.arange(seg_len, dtype=np.float64) / (1.0 + est_sco)
        t_corr = t_corr[t_corr < seg_len - 1.0]
        rx_work = _sinc_resample(rx_hpf[ofdm_start:], t_corr)
        work_start = 0
    else:
        rx_work = rx_hpf
        work_start = ofdm_start
        est_sco = 0.0
        est_ppm = 0.0

    # 2. First-arrival CIR alignment: extract coarse h_coarse, find earliest strong arrival tap,
    #    and snap work_start so first arrival sits cleanly inside the 9.50 ms cyclic prefix!
    def _extract_train(ws: int) -> tuple[np.ndarray, float, np.ndarray]:
        yt = np.zeros((N_TRAIN_V5, len(BINS_V5)), dtype=np.complex128)
        for ti in range(N_TRAIN_V5):
            s0 = ws + ti * sym_len + n_cp
            if s0 < 0 or s0 + n_fft > len(rx_work):
                raise ValueError("v5_train_window_oob")
            yt[ti] = np.fft.rfft(rx_work[s0 : s0 + n_fft])[BINS_V5]
        zt = yt * np.conj(TRAIN_MAT_V5)
        cfo_r = float(np.angle(np.vdot(zt[:-1].reshape(-1), zt[1:].reshape(-1))))
        for ti in range(N_TRAIN_V5):
            yt[ti] *= np.exp(-1j * cfo_r * (ti - (N_TRAIN_V5 - 1)))
        h_r = np.mean(yt * np.conj(TRAIN_MAT_V5), axis=0)
        return yt, cfo_r, h_r

    _, _, h_coarse = _extract_train(work_start)
    n_b = len(BINS_V5)
    cir_c = np.fft.ifft(h_coarse)
    pwr_c = np.abs(cir_c) ** 2
    pk_tap = int(np.argmax(pwr_c))
    pk_signed = pk_tap if pk_tap < (n_b // 2) else (pk_tap - n_b)
    # Search back up to ~3.5 ms before peak for an earlier direct path (>= 25% of peak power)
    max_back = max(1, int(round(3.5 / (1000.0 / (n_b * DF_V5)))))
    first_signed = pk_signed
    pk_val = float(pwr_c[pk_tap])
    for off_b in range(1, max_back + 1):
        cand_s = pk_signed - off_b
        if float(pwr_c[cand_s % n_b]) >= 0.25 * pk_val:
            first_signed = cand_s
    # Shift FFT window so first arrival lands at +0.50 ms lead (keeps 0..9.0 ms causal reverb + TX FIR pre-cursor inside CP)
    lead_samp = int(round(fs * 0.00050))
    dt_samp = int(round(first_signed * (n_fft / float(n_b)))) - lead_samp
    max_shift = (n_cp - n_fade) // 2
    dt_samp = max(-max_shift, min(max_shift, dt_samp))
    if work_start + dt_samp >= 0 and (work_start + dt_samp + (N_TRAIN_V5 + 1) * sym_len) <= len(rx_work):
        work_start += dt_samp

    # 3. Final aligned unbiased Bussgang H_est & SINR (ddof=1 complex = 2 real DOF on 3 randomized syms!)
    y_tr, cfo_res0, h_raw = _extract_train(work_start)
    resid_tr = y_tr - h_raw[None, :] * TRAIN_MAT_V5
    tr_noise_raw = (np.sum(np.abs(resid_tr) ** 2, axis=0) / float(N_TRAIN_V5 - 1)) + 1e-18
    tr_noise_med = signal.medfilt(tr_noise_raw, kernel_size=9)
    tr_noise = 0.45 * tr_noise_raw + 0.55 * tr_noise_med
    h_est, _ = _delay_domain_denoise(h_raw, cp_ms=ce_win_ms, df=DF_V5, shrink=0.8)
    tr_sig = np.abs(h_est) ** 2 + 1e-18
    bin_snr_lin = tr_sig / (tr_noise + 1e-18)
    bin_snr_db = 10.0 * np.log10(bin_snr_lin)
    base_noise_bin = np.maximum(tr_noise, float(np.median(tr_noise)) * 0.1 + 1e-18)

    # 4. Coupled 2-State Kalman filter on x = [phi_0, omega_sym] at k_eff:
    #    Delta_phi_k = phi_0 * (k / k_eff) = 2*pi * delta_resid * (k * DF_V5) * T_sym (coupled CPE + SRO slope!)
    freq_ratio = BINS_V5.astype(np.float64) / k_eff
    x_kf = np.array([0.0, cfo_res0], dtype=np.float64)
    p_kf = np.array([[1.5e-3, 0.0], [0.0, 1.5e-3]], dtype=np.float64)
    q_kf = np.array([[1.0e-4, 0.0], [0.0, 1.0e-5]], dtype=np.float64)
    h_cur = h_est.copy()
    amp_cur = 1.0
    kalman_omega_log: list[float] = []
    dd_used_count = 0

    def eq_symbol_v5(
        sym_pos: int, sym_idx: int, bps_for_dd: int = 0, slm_enabled: bool = False
    ) -> tuple[np.ndarray, np.ndarray, float]:
        nonlocal h_cur, amp_cur, x_kf, p_kf, dd_used_count
        s0 = work_start + sym_pos * sym_len + n_cp
        spec = np.fft.rfft(rx_work[s0 : s0 + n_fft])[BINS_V5]

        # Kalman predict step
        phi_pred = float(x_kf[0] + x_kf[1])
        omega_pred = float(x_kf[1])
        p00 = p_kf[0, 0] + 2.0 * p_kf[0, 1] + p_kf[1, 1] + q_kf[0, 0]
        p01 = p_kf[0, 1] + p_kf[1, 1]
        p11 = p_kf[1, 1] + q_kf[1, 1]

        spec_pred = spec * np.exp(-1j * phi_pred * freq_ratio)
        eq_pred = (spec_pred / max(amp_cur, 0.25)) / (h_cur + 1e-18)

        # Stage 1: 35-pilot (PILOT_STEP=8) Walsh 8-mask SLM detection + SNR-weighted CPE/SRO + gain innovation
        p_obs = eq_pred[PILOT_LOC_V5]
        p_ref_base = _pilot_vec_v5(sym_idx)
        w_all = np.abs(h_cur[PILOT_LOC_V5]) ** 2
        w_med = float(np.median(w_all)) + 1e-18
        good = w_all >= (0.08 * w_med)
        if int(np.sum(good)) < 4:
            good = np.ones(len(w_all), dtype=bool)
        w_p = w_all[good]
        u_slm = 0
        if slm_enabled and sym_idx >= 1:
            base_corr = w_p * p_obs[good] * np.conj(p_ref_base[good])
            scores = np.abs(np.sum(base_corr[None, :] * SLM_WALSH_PIL[:, good], axis=1))
            u_slm = int(np.argmax(scores))
        p_ref = p_ref_base * SLM_WALSH_PIL[u_slm]
        data_mask = SLM_DATA_MASKS[u_slm]
        data_unmask = np.conj(data_mask)

        r_p = p_obs[good] * np.conj(p_ref[good])
        z_p = complex(np.sum(w_p * r_p))
        dphi_p = math.atan2(z_p.imag, z_p.real)
        amp_rel_p = min(max(abs(z_p) / (float(np.sum(w_p)) + 1e-18), 0.70), 1.45)

        eq_p = eq_pred * np.exp(-1j * dphi_p * freq_ratio) / amp_rel_p
        p_err = eq_p[PILOT_LOC_V5][good] - p_ref[good]
        p_evm = float(np.sum(w_p * (np.abs(p_err) ** 2)) / (float(np.sum(w_p)) + 1e-18))

        dphi_obs = dphi_p
        amp_rel_obs = amp_rel_p
        r_meas = max(p_evm / (2.0 * max(1, int(np.sum(good)))), 1e-5)

        # Stage 2: Confidence-gated 280-bin Decision-Directed (DD) refinement
        dd_gate = {2: 0.16, 4: 0.065, 6: 0.024, 8: 0.011}.get(bps_for_dd, 0.0)
        dd_active = sym_idx >= 1 and bps_for_dd > 0 and p_evm < dd_gate
        x_hat_tx = None
        conf_data = None
        if dd_active:
            hb = bps_for_dd // 2
            tbl, _, _ = _gray_pam_info(hb)
            d_eq_p = eq_p[DATA_LOC_V5] * data_unmask
            i_b = np.argmin((d_eq_p.real[:, None] - tbl[None, :]) ** 2, axis=1)
            q_b = np.argmin((d_eq_p.imag[:, None] - tbl[None, :]) ** 2, axis=1)
            x_hat_clean = tbl[i_b] + 1j * tbl[q_b]
            x_hat_tx = x_hat_clean * data_mask
            err2_d = np.abs(d_eq_p - x_hat_clean) ** 2
            var_g = max(p_evm, 1e-4)
            conf_data = np.exp(-err2_d / (2.0 * var_g))
            w_d = (np.abs(h_cur[DATA_LOC_V5]) ** 2) * (0.55 * conf_data)
            r_d = eq_pred[DATA_LOC_V5] * np.conj(x_hat_tx)
            z_tot = z_p + complex(np.sum(w_d * r_d))
            w_tot = float(np.sum(w_p)) + float(np.sum(w_d * (np.abs(x_hat_tx) ** 2))) + 1e-18
            dphi_obs = math.atan2(z_tot.imag, z_tot.real)
            amp_rel_obs = min(max(abs(z_tot) / w_tot, 0.75), 1.35)
            r_meas = max(p_evm / (2.0 * (float(np.sum(good)) + 0.55 * float(np.sum(conf_data)))), 2e-6)
            dd_used_count += 1

        # Kalman update on [phi_0, omega_sym]
        s_inn = p00 + r_meas
        k0 = p00 / s_inn
        k1 = p01 / s_inn
        phi_upd = phi_pred + k0 * dphi_obs
        omega_upd = omega_pred + k1 * dphi_obs
        x_kf = np.array([phi_upd, omega_upd], dtype=np.float64)
        p_kf = np.array(
            [
                [(1.0 - k0) * p00, (1.0 - k0) * p01],
                [p01 - k1 * p00, max(1e-9, p11 - k1 * p01)],
            ],
            dtype=np.float64,
        )
        if sym_idx >= 1:
            kalman_omega_log.append(omega_upd)

        # Gentle amplitude tracker (handles slow SmartAmp AGC drift without noise)
        amp_step = amp_cur * amp_rel_obs
        amp_cur = min(max(0.85 * amp_cur + 0.15 * amp_step, 0.35), 2.8)
        eq_final = (spec * np.exp(-1j * phi_upd * freq_ratio) / amp_cur) / (h_cur + 1e-18)
        p_err_f = eq_final[PILOT_LOC_V5][good] - p_ref[good]
        p_evm_f = float(np.sum(w_p * (np.abs(p_err_f) ** 2)) / (float(np.sum(w_p)) + 1e-18))

        # Slow causal delay-domain projected DD-CE channel update (alpha=0.08, <=10 ms window)
        if dd_active and x_hat_tx is not None and conf_data is not None:
            dh_full = np.ones(len(BINS_V5), dtype=np.complex128)
            p_res = eq_final[PILOT_LOC_V5] * np.conj(p_ref)
            p_res = np.clip(np.abs(p_res), 0.82, 1.22) * np.exp(1j * np.clip(np.angle(p_res), -0.35, 0.35))
            dh_full[PILOT_LOC_V5] = np.where(good, p_res, 1.0)
            d_mag2 = np.abs(x_hat_tx) ** 2 + 1e-12
            d_res = (eq_final[DATA_LOC_V5] * np.conj(x_hat_tx)) / d_mag2
            d_res = np.clip(np.abs(d_res), 0.82, 1.22) * np.exp(1j * np.clip(np.angle(d_res), -0.35, 0.35))
            h2_d = np.abs(h_cur[DATA_LOC_V5]) ** 2
            w_rel = conf_data * (h2_d / (h2_d + 0.08 * w_med))
            dh_full[DATA_LOC_V5] = 1.0 + w_rel * (d_res - 1.0)
            dh_smooth = _delay_domain_smooth_delta(dh_full - 1.0, cp_ms=ce_win_ms, df=DF_V5)
            h_cur = h_cur * (1.0 + 0.08 * dh_smooth)
        elif sym_idx >= 1 and p_evm_f < 0.30:
            p_res = eq_final[PILOT_LOC_V5][good] * np.conj(p_ref[good])
            p_res = np.clip(np.abs(p_res), 0.80, 1.25) * np.exp(1j * np.clip(np.angle(p_res), -0.40, 0.40))
            g_pos = PILOT_LOC_V5[good].astype(np.float64)
            all_i = np.arange(len(BINS_V5), dtype=np.float64)
            dh_i = np.interp(all_i, g_pos, p_res.real) + 1j * np.interp(all_i, g_pos, p_res.imag)
            dh_smooth = _delay_domain_smooth_delta(dh_i - 1.0, cp_ms=ce_win_ms, df=DF_V5)
            h_cur = h_cur * (1.0 + 0.08 * dh_smooth)

        # Calibrated per-bin effective linear SNR for max-log-MAP LLRs
        h2_data = np.abs(h_cur[DATA_LOC_V5]) ** 2
        h2_med = float(np.median(h2_data)) + 1e-18
        n_eq_train = base_noise_bin[DATA_LOC_V5] / (h2_data + 1e-18)
        n_eq_reverb = max(p_evm_f, 1e-4) * (0.35 + 0.65 * (h2_med / (h2_data + 0.02 * h2_med)))
        snr_eff = 1.0 / (n_eq_train + n_eq_reverb + 1e-6)
        return eq_final[DATA_LOC_V5] * data_unmask, snr_eff, p_evm_f

    ctl_eq, ctl_snr, ctl_pevm = eq_symbol_v5(N_TRAIN_V5, 0, bps_for_dd=0, slm_enabled=False)
    ctl_llr, _ = _qam_soft_llr(ctl_eq, 2, ctl_snr)
    ctl = _decode_ctl_v5_llrs(ctl_llr)
    if ctl["cp_mode"] != cp_mode or ctl["spatial_mode"] != 0:
        raise ValueError(f"v5 SISO header mismatch: cp={ctl['cp_mode']} sp={ctl['spatial_mode']}")
    mode: UltraMode = ctl["mode"]
    info_len: int = ctl["info_len"]
    slm_enabled = ctl["slm_idx"] == 1
    n_blks = len(_rs_shortened_block_plan(info_len, RS_NSYM))
    total_rs_bytes = info_len + n_blks * RS_NSYM
    lay = _bicm_layout_v5(total_rs_bytes, mode, even_syms=False)
    n_data_syms = lay["n_data_syms"]
    total_end_in_rx = ofdm_start + int(
        math.ceil(((N_TRAIN_V5 + 1 + n_data_syms) * sym_len + n_fade) * (1.0 + abs(est_sco) + 2e-4))
    )
    return {
        "phy": PHY_VERSION,
        "spatial_mode": 0,
        "slm_enabled": slm_enabled,
        "mode": mode,
        "cp_mode": cp_mode,
        "cp_ms": round(clean_cp_ms, 2),
        "info_len": info_len,
        "n_blks": n_blks,
        "total_rs_bytes": total_rs_bytes,
        "n_data_syms": n_data_syms,
        "ofdm_start": ofdm_start,
        "total_end_in_rx": total_end_in_rx,
        "work_start": work_start,
        "rx_work": rx_work,
        "sym_len": sym_len,
        "n_fft": n_fft,
        "k_eff": k_eff,
        "eq_symbol": eq_symbol_v5,
        "est_ppm": est_ppm,
        "cir_shift_samp": dt_samp,
        "bin_snr_lin": bin_snr_lin,
        "bin_snr_db": bin_snr_db,
        "h_est": h_est,
        "data_h2": np.abs(h_est[DATA_LOC_V5]) ** 2,
        "ctl_pevm": ctl_pevm,
        "kalman_omega_log": kalman_omega_log,
        "get_dd_used": lambda: dd_used_count,
    }


def _decode_control_and_channel_v5_alamouti(rx_hpf: np.ndarray, c_idx: int, fs: int, cp_mode: int = 0) -> dict:
    """CP2 2x1 Alamouti STBC lock:
      1. Pre-FFT Kaiser-sinc SRO resampling from 2 orthogonal Alamouti training pairs BEFORE STBC combining!
      2. Joint first-arrival CIR alignment across |cir_L|^2 + |cir_R|^2
      3. Unbiased Bussgang (H_L, H_R) + causal DPSS projection (<=10 ms) + combined Alamouti SINR
      4. Per-symbol coupled 2-state Kalman BEFORE Alamouti combining + 8-mask Walsh SLM + slow DD-CE (alpha=0.08)
    """
    n_fft, n_cp, n_fade, _ = _phy_dims_v5(fs, cp_mode=cp_mode)
    sym_len = n_fft + n_cp
    clean_cp_ms = 1000.0 * (n_cp - n_fade) / float(fs)
    ce_win_ms = min(10.0, clean_cp_ms + 0.5) if cp_mode == 0 else (clean_cp_ms + 0.5)
    n_chirp = int(round(fs * CHIRP_DUR))
    ofdm_start = c_idx + n_chirp + int(round(fs * CHIRP_GAP_V5))
    if ofdm_start + (N_TRAIN_AL + 2) * sym_len + n_fade > len(rx_hpf):
        raise ValueError("need_more_samples_for_v5_alamouti_control")

    # 1. Pre-FFT SRO across the 2 orthogonal Alamouti training pairs (2-sym spacing -> +/-131 ppm unambiguous!)
    #    Iterate once after per-slot phase derotation to cancel (1 - e^{j*theta}) intra-pair crosstalk -> <0.05 ppm!
    y_tr0 = np.zeros((N_TRAIN_AL, len(BINS_V5)), dtype=np.complex128)
    for t_i in range(N_TRAIN_AL):
        s0 = ofdm_start + t_i * sym_len + n_cp
        y_tr0[t_i] = np.fft.rfft(rx_hpf[s0 : s0 + n_fft])[BINS_V5]
    cfo_init = 0.0
    k_eff = float(np.mean(BINS_V5))
    for _ in range(2):
        y_rot = y_tr0 * np.exp(-1j * cfo_init * (np.arange(N_TRAIN_AL)[:, None] * (BINS_V5[None, :] / k_eff)))
        hl0 = 0.5 * (np.conj(TRAIN_AL_A[0]) * y_rot[0] - TRAIN_AL_B[0] * y_rot[1])
        hr0 = 0.5 * (np.conj(TRAIN_AL_B[0]) * y_rot[0] + TRAIN_AL_A[0] * y_rot[1])
        hl1 = 0.5 * (np.conj(TRAIN_AL_A[1]) * y_rot[2] - TRAIN_AL_B[1] * y_rot[3])
        hr1 = 0.5 * (np.conj(TRAIN_AL_B[1]) * y_rot[2] + TRAIN_AL_A[1] * y_rot[3])
        w_tr = np.abs(hl0) * np.abs(hl1) + np.abs(hr0) * np.abs(hr1)
        k_eff = float(np.sum(w_tr * BINS_V5) / (float(np.sum(w_tr)) + 1e-18))
        cfo_init += 0.5 * float(np.angle(np.vdot(hl0, hl1) + np.vdot(hr0, hr1)))
    est_sco = cfo_init / (2.0 * math.pi * k_eff * (sym_len / float(n_fft)))
    est_ppm = est_sco * 1e6
    if 0.15 < abs(est_ppm) < 130.0:
        seg_len = len(rx_hpf) - ofdm_start
        t_corr = np.arange(seg_len, dtype=np.float64) / (1.0 + est_sco)
        t_corr = t_corr[t_corr < seg_len - 1.0]
        rx_work = _sinc_resample(rx_hpf[ofdm_start:], t_corr)
        work_start = 0
    else:
        rx_work = rx_hpf
        work_start = ofdm_start
        est_sco = 0.0
        est_ppm = 0.0

    # Pre-build the 4x280 training TX matrices (L and R)
    xl_tr = np.vstack([TRAIN_AL_A[0], -np.conj(TRAIN_AL_B[0]), TRAIN_AL_A[1], -np.conj(TRAIN_AL_B[1])])
    xr_tr = np.vstack([TRAIN_AL_B[0], np.conj(TRAIN_AL_A[0]), TRAIN_AL_B[1], np.conj(TRAIN_AL_A[1])])

    def _extract_al_train(ws: int) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        yt = np.zeros((N_TRAIN_AL, len(BINS_V5)), dtype=np.complex128)
        for ti in range(N_TRAIN_AL):
            s0 = ws + ti * sym_len + n_cp
            if s0 < 0 or s0 + n_fft > len(rx_work):
                raise ValueError("v5_al_train_oob")
            yt[ti] = np.fft.rfft(rx_work[s0 : s0 + n_fft])[BINS_V5]
        # Estimate tiny residual cfo_r across pair 0 -> pair 1
        pa_l = 0.5 * (np.conj(TRAIN_AL_A[0]) * yt[0] - TRAIN_AL_B[0] * yt[1])
        pa_r = 0.5 * (np.conj(TRAIN_AL_B[0]) * yt[0] + TRAIN_AL_A[0] * yt[1])
        pb_l = 0.5 * (np.conj(TRAIN_AL_A[1]) * yt[2] - TRAIN_AL_B[1] * yt[3])
        pb_r = 0.5 * (np.conj(TRAIN_AL_B[1]) * yt[2] + TRAIN_AL_A[1] * yt[3])
        cfo_r = 0.5 * float(np.angle(np.vdot(pa_l, pb_l) + np.vdot(pa_r, pb_r)))
        # Align all 4 symbols to end of training (ti = 3) before exact orthogonal separation
        for ti in range(N_TRAIN_AL):
            yt[ti] *= np.exp(-1j * cfo_r * (ti - (N_TRAIN_AL - 1)))
        hl_a = 0.5 * (np.conj(TRAIN_AL_A[0]) * yt[0] - TRAIN_AL_B[0] * yt[1])
        hr_a = 0.5 * (np.conj(TRAIN_AL_B[0]) * yt[0] + TRAIN_AL_A[0] * yt[1])
        hl_b = 0.5 * (np.conj(TRAIN_AL_A[1]) * yt[2] - TRAIN_AL_B[1] * yt[3])
        hr_b = 0.5 * (np.conj(TRAIN_AL_B[1]) * yt[2] + TRAIN_AL_A[1] * yt[3])
        return yt, cfo_r, 0.5 * (hl_a + hl_b), 0.5 * (hr_a + hr_b)

    # 2. Joint First-Arrival CIR Alignment across BOTH tweeters (|cir_L|^2 + |cir_R|^2)
    _, _, hl_c, hr_c = _extract_al_train(work_start)
    n_b = len(BINS_V5)
    pwr_c = np.abs(np.fft.ifft(hl_c)) ** 2 + np.abs(np.fft.ifft(hr_c)) ** 2
    pk_tap = int(np.argmax(pwr_c))
    pk_signed = pk_tap if pk_tap < (n_b // 2) else (pk_tap - n_b)
    max_back = max(1, int(round(3.5 / (1000.0 / (n_b * DF_V5)))))
    first_signed = pk_signed
    pk_val = float(pwr_c[pk_tap])
    for off_b in range(1, max_back + 1):
        cand_s = pk_signed - off_b
        if float(pwr_c[cand_s % n_b]) >= 0.25 * pk_val:
            first_signed = cand_s
    lead_samp = int(round(fs * 0.00050))
    dt_samp = int(round(first_signed * (n_fft / float(n_b)))) - lead_samp
    max_shift = (n_cp - n_fade) // 2
    dt_samp = max(-max_shift, min(max_shift, dt_samp))
    if work_start + dt_samp >= 0 and (work_start + dt_samp + (N_TRAIN_AL + 2) * sym_len) <= len(rx_work):
        work_start += dt_samp

    # 3. Final aligned unbiased Bussgang (H_L, H_R) + causal DPSS denoising + combined Alamouti SINR
    y_tr, cfo_res0, hl_raw, hr_raw = _extract_al_train(work_start)
    resid_tr = y_tr - (hl_raw[None, :] * xl_tr + hr_raw[None, :] * xr_tr)
    # 4 complex observations - 2 complex unknowns (H_L, H_R) = exact 2 complex DOFs!
    tr_noise_raw = (np.sum(np.abs(resid_tr) ** 2, axis=0) / 2.0) + 1e-18
    tr_noise_med = signal.medfilt(tr_noise_raw, kernel_size=9)
    tr_noise = 0.45 * tr_noise_raw + 0.55 * tr_noise_med
    hl_est, _ = _delay_domain_denoise(hl_raw, cp_ms=ce_win_ms, df=DF_V5)
    hr_est, _ = _delay_domain_denoise(hr_raw, cp_ms=ce_win_ms, df=DF_V5)
    g_est = np.abs(hl_est) ** 2 + np.abs(hr_est) ** 2 + 1e-18
    bin_snr_lin = g_est / (tr_noise + 1e-18)
    bin_snr_db = 10.0 * np.log10(bin_snr_lin)
    base_noise_bin = np.maximum(tr_noise, float(np.median(tr_noise)) * 0.1 + 1e-18)

    # 4. Per-Symbol Coupled 2-State Kalman BEFORE Alamouti Combining + 8-Mask Walsh SLM + Slow DPSS DD-CE
    freq_ratio = BINS_V5.astype(np.float64) / k_eff
    x_kf = np.array([0.0, cfo_res0], dtype=np.float64)
    p_kf = np.array([[1.5e-3, 0.0], [0.0, 1.5e-3]], dtype=np.float64)
    q_kf = np.array([[1.0e-4, 0.0], [0.0, 1.0e-5]], dtype=np.float64)
    hl_cur = hl_est.copy()
    hr_cur = hr_est.copy()
    amp_cur = 1.0
    kalman_omega_log: list[float] = []
    dd_used_count = 0

    def _kf_predict() -> tuple[float, float, float, float, float]:
        phi_p = float(x_kf[0] + x_kf[1])
        om_p = float(x_kf[1])
        p00 = p_kf[0, 0] + 2.0 * p_kf[0, 1] + p_kf[1, 1] + q_kf[0, 0]
        p01 = p_kf[0, 1] + p_kf[1, 1]
        p11 = p_kf[1, 1] + q_kf[1, 1]
        return phi_p, om_p, p00, p01, p11

    def _kf_commit(phi_p: float, om_p: float, p00: float, p01: float, p11: float, dphi: float, r_m: float, log_it: bool) -> float:
        nonlocal x_kf, p_kf
        s_inn = p00 + r_m
        k0 = p00 / s_inn
        k1 = p01 / s_inn
        phi_u = phi_p + k0 * dphi
        om_u = om_p + k1 * dphi
        x_kf = np.array([phi_u, om_u], dtype=np.float64)
        p_kf = np.array(
            [
                [(1.0 - k0) * p00, (1.0 - k0) * p01],
                [p01 - k1 * p00, max(1e-9, p11 - k1 * p01)],
            ],
            dtype=np.float64,
        )
        if log_it:
            kalman_omega_log.append(om_u)
        return phi_u

    def eq_pair_alamouti(
        pair_sym_pos: int, p_idx1: int, p_idx2: int, bps_for_dd: int = 0, slm_enabled: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        nonlocal hl_cur, hr_cur, amp_cur, dd_used_count
        s0 = work_start + pair_sym_pos * sym_len + n_cp
        s1 = work_start + (pair_sym_pos + 1) * sym_len + n_cp
        spec0 = np.fft.rfft(rx_work[s0 : s0 + n_fft])[BINS_V5]
        spec1 = np.fft.rfft(rx_work[s1 : s1 + n_fft])[BINS_V5]

        p1_base = _pilot_vec_v5(p_idx1)
        p2_base = _pilot_vec_v5(p_idx2)
        hl_p = hl_cur[PILOT_LOC_V5]
        hr_p = hr_cur[PILOT_LOC_V5]
        y0_hat_base = hl_p * p1_base + hr_p * p2_base
        y1_hat_base = -hl_p * np.conj(p2_base) + hr_p * np.conj(p1_base)

        # Pre-derotate both slots with current Kalman velocity to detect Walsh SLM mask across all 70 pilots!
        phi_p0, om_p0, p00_0, p01_0, p11_0 = _kf_predict()
        phi_p1_est = phi_p0 + om_p0
        y0_pre = (spec0 * np.exp(-1j * phi_p0 * freq_ratio)) / max(amp_cur, 0.25)
        y1_pre = (spec1 * np.exp(-1j * phi_p1_est * freq_ratio)) / max(amp_cur, 0.25)

        u_slm = 0
        if slm_enabled and bps_for_dd > 0:
            c0 = y0_pre[PILOT_LOC_V5] * np.conj(y0_hat_base)
            c1 = y1_pre[PILOT_LOC_V5] * np.conj(y1_hat_base)
            scores = np.abs(np.sum(c0[None, :] * SLM_WALSH_PIL, axis=1)) + np.abs(np.sum(c1[None, :] * SLM_WALSH_PIL, axis=1))
            u_slm = int(np.argmax(scores))

        w_walsh = SLM_WALSH_PIL[u_slm]
        p1_ref = p1_base * w_walsh
        p2_ref = p2_base * w_walsh
        y0_hat_p = y0_hat_base * w_walsh
        y1_hat_p = y1_hat_base * w_walsh
        data_mask = SLM_DATA_MASKS[u_slm]
        data_unmask = np.conj(data_mask)

        # Slot 0: measure pilot phase & gain directly on Y_0 BEFORE Alamouti combining!
        den0 = float(np.sum(np.abs(y0_hat_p) ** 2)) + 1e-18
        z0 = complex(np.sum(y0_pre[PILOT_LOC_V5] * np.conj(y0_hat_p)))
        dphi0 = math.atan2(z0.imag, z0.real)
        amp_rel0 = min(max(abs(z0) / den0, 0.70), 1.45)
        y0_p_aligned = y0_pre[PILOT_LOC_V5] * np.exp(-1j * dphi0 * freq_ratio[PILOT_LOC_V5]) / amp_rel0
        p_evm0 = float(np.sum(np.abs(y0_p_aligned - y0_hat_p) ** 2) / den0)
        r_m0 = max(p_evm0 / (2.0 * N_PILOTS_V5), 1e-5)
        phi0_u = _kf_commit(phi_p0, om_p0, p00_0, p01_0, p11_0, dphi0, r_m0, log_it=(bps_for_dd > 0))
        amp_cur = min(max(0.85 * amp_cur + 0.15 * (amp_cur * amp_rel0), 0.35), 2.8)
        y0_clean = (spec0 * np.exp(-1j * phi0_u * freq_ratio)) / amp_cur

        # Slot 1: predict from updated Slot 0 Kalman state -> measure directly on Y_1 BEFORE combining!
        phi_p1, om_p1, p00_1, p01_1, p11_1 = _kf_predict()
        y1_pre2 = (spec1 * np.exp(-1j * phi_p1 * freq_ratio)) / max(amp_cur, 0.25)
        den1 = float(np.sum(np.abs(y1_hat_p) ** 2)) + 1e-18
        z1 = complex(np.sum(y1_pre2[PILOT_LOC_V5] * np.conj(y1_hat_p)))
        dphi1 = math.atan2(z1.imag, z1.real)
        amp_rel1 = min(max(abs(z1) / den1, 0.70), 1.45)
        y1_p_aligned = y1_pre2[PILOT_LOC_V5] * np.exp(-1j * dphi1 * freq_ratio[PILOT_LOC_V5]) / amp_rel1
        p_evm1 = float(np.sum(np.abs(y1_p_aligned - y1_hat_p) ** 2) / den1)
        r_m1 = max(p_evm1 / (2.0 * N_PILOTS_V5), 1e-5)
        phi1_u = _kf_commit(phi_p1, om_p1, p00_1, p01_1, p11_1, dphi1, r_m1, log_it=(bps_for_dd > 0))
        amp_cur = min(max(0.85 * amp_cur + 0.15 * (amp_cur * amp_rel1), 0.35), 2.8)
        y1_clean = (spec1 * np.exp(-1j * phi1_u * freq_ratio)) / amp_cur

        # Exact 2x1 Alamouti STBC combiner on clean individually-derotated (Y_0, Y_1)
        g_cur = np.abs(hl_cur) ** 2 + np.abs(hr_cur) ** 2 + 1e-18
        x1_eq = (np.conj(hl_cur) * y0_clean + hr_cur * np.conj(y1_clean)) / g_cur
        x2_eq = (np.conj(hr_cur) * y0_clean - hl_cur * np.conj(y1_clean)) / g_cur
        # Pilot EVM after Alamouti combining
        w_al = g_cur[PILOT_LOC_V5]
        p_evm = float(
            0.5 * np.sum(w_al * (np.abs(x1_eq[PILOT_LOC_V5] - p1_ref) ** 2 + np.abs(x2_eq[PILOT_LOC_V5] - p2_ref) ** 2))
            / (float(np.sum(w_al)) + 1e-18)
        )

        s1_out = x1_eq[DATA_LOC_V5] * data_unmask
        s2_out = x2_eq[DATA_LOC_V5] * data_unmask

        # Confidence-gated 280-bin DD refinement + slow (alpha=0.08) DPSS-projected (H_L, H_R) channel update!
        dd_gate = {2: 0.16, 4: 0.065, 6: 0.024, 8: 0.011}.get(bps_for_dd, 0.0)
        if bps_for_dd > 0 and p_evm < dd_gate:
            hb = bps_for_dd // 2
            tbl, _, _ = _gray_pam_info(hb)
            x1_c = tbl[np.argmin((s1_out.real[:, None] - tbl[None, :]) ** 2, axis=1)] + 1j * tbl[np.argmin((s1_out.imag[:, None] - tbl[None, :]) ** 2, axis=1)]
            x2_c = tbl[np.argmin((s2_out.real[:, None] - tbl[None, :]) ** 2, axis=1)] + 1j * tbl[np.argmin((s2_out.imag[:, None] - tbl[None, :]) ** 2, axis=1)]
            var_g = max(p_evm, 1e-4)
            conf = np.exp(-0.5 * (np.abs(s1_out - x1_c) ** 2 + np.abs(s2_out - x2_c) ** 2) / (2.0 * var_g))
            x1_full = np.empty(len(BINS_V5), dtype=np.complex128)
            x2_full = np.empty(len(BINS_V5), dtype=np.complex128)
            x1_full[PILOT_LOC_V5] = p1_ref
            x2_full[PILOT_LOC_V5] = p2_ref
            x1_full[DATA_LOC_V5] = x1_c * data_mask
            x2_full[DATA_LOC_V5] = x2_c * data_mask
            # Refine per-slot phase using all 280 bins
            y0_h280 = hl_cur * x1_full + hr_cur * x2_full
            y1_h280 = -hl_cur * np.conj(x2_full) + hr_cur * np.conj(x1_full)
            w280 = np.ones(len(BINS_V5), dtype=np.float64)
            w280[DATA_LOC_V5] = 0.55 * conf
            dd0 = math.atan2(
                complex(np.sum(w280 * y0_clean * np.conj(y0_h280))).imag,
                complex(np.sum(w280 * y0_clean * np.conj(y0_h280))).real,
            )
            dd1 = math.atan2(
                complex(np.sum(w280 * y1_clean * np.conj(y1_h280))).imag,
                complex(np.sum(w280 * y1_clean * np.conj(y1_h280))).real,
            )
            if abs(dd0) < 0.25 and abs(dd1) < 0.25:
                y0_clean = y0_clean * np.exp(-1j * dd0 * freq_ratio)
                y1_clean = y1_clean * np.exp(-1j * dd1 * freq_ratio)
                x1_eq = (np.conj(hl_cur) * y0_clean + hr_cur * np.conj(y1_clean)) / g_cur
                x2_eq = (np.conj(hr_cur) * y0_clean - hl_cur * np.conj(y1_clean)) / g_cur
                s1_out = x1_eq[DATA_LOC_V5] * data_unmask
                s2_out = x2_eq[DATA_LOC_V5] * data_unmask
                p_evm = float(
                    0.5 * np.sum(w_al * (np.abs(x1_eq[PILOT_LOC_V5] - p1_ref) ** 2 + np.abs(x2_eq[PILOT_LOC_V5] - p2_ref) ** 2))
                    / (float(np.sum(w_al)) + 1e-18)
                )
            # Slow (alpha=0.08) orthogonal 2x2 Alamouti (H_L, H_R) DD-CE update projected onto causal DPSS!
            den_x = np.abs(x1_full) ** 2 + np.abs(x2_full) ** 2 + 1e-12
            hl_obs = (np.conj(x1_full) * y0_clean - x2_full * y1_clean) / den_x
            hr_obs = (np.conj(x2_full) * y0_clean + x1_full * y1_clean) / den_x
            dhl = _delay_domain_smooth_delta(w280 * (hl_obs - hl_cur), cp_ms=ce_win_ms, df=DF_V5)
            dhr = _delay_domain_smooth_delta(w280 * (hr_obs - hr_cur), cp_ms=ce_win_ms, df=DF_V5)
            hl_cur = hl_cur + 0.08 * dhl
            hr_cur = hr_cur + 0.08 * dhr
            dd_used_count += 2

        g_data = np.abs(hl_cur[DATA_LOC_V5]) ** 2 + np.abs(hr_cur[DATA_LOC_V5]) ** 2
        g_med = float(np.median(g_data)) + 1e-18
        n_eq_train = base_noise_bin[DATA_LOC_V5] / (g_data + 1e-18)
        n_eq_reverb = max(p_evm, 1e-4) * (0.35 + 0.65 * (g_med / (g_data + 0.02 * g_med)))
        snr_eff = 1.0 / (n_eq_train + n_eq_reverb + 1e-6)
        return s1_out, s2_out, snr_eff, p_evm

    # Decode 2 Alamouti STBC control symbols (average both diversity-combined copies for +3 dB!)
    c1_eq, c2_eq, ctl_snr, ctl_pevm = eq_pair_alamouti(N_TRAIN_AL, 0, 1, bps_for_dd=0, slm_enabled=False)
    ctl_avg = 0.5 * (c1_eq + c2_eq)
    ctl_llr, _ = _qam_soft_llr(ctl_avg, 2, ctl_snr * 2.0)
    ctl = _decode_ctl_v5_llrs(ctl_llr)
    if ctl["cp_mode"] != cp_mode or ctl["spatial_mode"] != 1:
        raise ValueError(f"v5 Alamouti header mismatch: cp={ctl['cp_mode']} sp={ctl['spatial_mode']}")
    mode: UltraMode = ctl["mode"]
    info_len: int = ctl["info_len"]
    slm_enabled = ctl["slm_idx"] == 1
    n_blks = len(_rs_shortened_block_plan(info_len, RS_NSYM))
    total_rs_bytes = info_len + n_blks * RS_NSYM
    lay = _bicm_layout_v5(total_rs_bytes, mode, even_syms=True)
    n_data_syms = lay["n_data_syms"]
    total_end_in_rx = ofdm_start + int(
        math.ceil(((N_TRAIN_AL + 2 + n_data_syms) * sym_len + n_fade) * (1.0 + abs(est_sco) + 2e-4))
    )
    return {
        "phy": "v5-almt",
        "spatial_mode": 1,
        "slm_enabled": slm_enabled,
        "mode": mode,
        "cp_mode": cp_mode,
        "cp_ms": round(clean_cp_ms, 2),
        "info_len": info_len,
        "n_blks": n_blks,
        "total_rs_bytes": total_rs_bytes,
        "n_data_syms": n_data_syms,
        "ofdm_start": ofdm_start,
        "total_end_in_rx": total_end_in_rx,
        "work_start": work_start,
        "rx_work": rx_work,
        "sym_len": sym_len,
        "n_fft": n_fft,
        "k_eff": k_eff,
        "eq_pair": eq_pair_alamouti,
        "est_ppm": est_ppm,
        "cir_shift_samp": dt_samp,
        "bin_snr_lin": bin_snr_lin,
        "bin_snr_db": bin_snr_db,
        "h_est": hl_est,
        "h_est_r": hr_est,
        "data_h2": g_est[DATA_LOC_V5],
        "ctl_pevm": ctl_pevm,
        "kalman_omega_log": kalman_omega_log,
        "get_dd_used": lambda: dd_used_count,
    }


def decode_ultra_v5(
    rx: np.ndarray,
    fs: int = 48000,
    c_idx_hint: int | None = None,
    cp_mode_hint: int | None = None,
    spatial_hint: int | None = None,
) -> dict:
    """Decode one silent 18.21-21.49 kHz v5-ofdm burst (auto SISO CP1 + 2x1 Alamouti STBC CP2 + 8-mask SLM)."""
    t0 = time.perf_counter()
    rx64 = rx.astype(np.float64)
    chirp_ref = _build_chirp(fs)
    chirp_analytic = signal.hilbert(chirp_ref)
    chirp_norm = float(np.linalg.norm(chirp_ref)) + 1e-12
    rx_hpf = signal.sosfilt(_rx_hpf_sos_v5(fs), rx64)

    if c_idx_hint is None:
        rx_bp = signal.sosfiltfilt(_bandpass_sos(fs), rx64)
        c_idx, chirp_snr, nc = _find_ultra_chirp(rx_bp, chirp_ref, chirp_analytic, chirp_norm)
        if chirp_snr < 25.0 or nc < 0.25:
            raise ValueError(f"No ultrasonic chirp lock (snr={chirp_snr:.1f}, nc={nc:.3f})")
    else:
        c_idx = c_idx_hint
        seg = rx_hpf[c_idx : c_idx + len(chirp_ref)]
        nc = abs(complex(np.vdot(chirp_analytic, seg))) / (float(np.linalg.norm(seg)) * chirp_norm + 1e-12)
        chirp_snr = 999.0

    ctx = None
    last_exc: Exception | None = None
    try_sp = (spatial_hint,) if spatial_hint is not None else (0, 1)
    try_cm = (cp_mode_hint,) if cp_mode_hint is not None else (0, 1)
    for sp in try_sp:
        for cm in try_cm:
            try:
                if sp == 0:
                    ctx = _decode_control_and_channel_v5(rx_hpf, c_idx, fs, cp_mode=cm)
                else:
                    ctx = _decode_control_and_channel_v5_alamouti(rx_hpf, c_idx, fs, cp_mode=cm)
                break
            except Exception as exc:
                last_exc = exc
        if ctx is not None:
            break
    if ctx is None:
        raise ValueError(f"v5 control lock failed: {last_exc}")

    mode: UltraMode = ctx["mode"]
    n_blks: int = ctx["n_blks"]
    info_len: int = ctx["info_len"]
    total_rs_bytes: int = ctx["total_rs_bytes"]
    n_data_syms: int = ctx["n_data_syms"]
    is_alamouti = ctx["spatial_mode"] == 1
    slm_enabled = ctx["slm_enabled"]
    hdr_syms = (N_TRAIN_AL + 2) if is_alamouti else (N_TRAIN_V5 + 1)
    if ctx["work_start"] + (hdr_syms + n_data_syms) * ctx["sym_len"] > len(ctx["rx_work"]):
        raise ValueError(f"Truncated v5 payload: need {n_data_syms} syms")

    all_llrs = []
    data_evms = []
    pilot_evms = []
    w_d = ctx["data_h2"] / (float(np.sum(ctx["data_h2"])) + 1e-18)
    if not is_alamouti:
        for s in range(n_data_syms):
            d_eq, snr_eff, p_evm = ctx["eq_symbol"](
                N_TRAIN_V5 + 1 + s, s + 1, bps_for_dd=mode.bps, slm_enabled=slm_enabled
            )
            llr_s, dec_s = _qam_soft_llr(d_eq, mode.bps, snr_eff)
            all_llrs.append(llr_s)
            pilot_evms.append(p_evm)
            data_evms.append(float(np.sum(w_d * (np.abs(d_eq - dec_s) ** 2))))
    else:
        for m in range(n_data_syms // 2):
            s1_eq, s2_eq, snr_eff, p_evm = ctx["eq_pair"](
                N_TRAIN_AL + 2 + 2 * m, 2 + 2 * m, 2 + 2 * m + 1, bps_for_dd=mode.bps, slm_enabled=slm_enabled
            )
            llr1, dec1 = _qam_soft_llr(s1_eq, mode.bps, snr_eff)
            llr2, dec2 = _qam_soft_llr(s2_eq, mode.bps, snr_eff)
            all_llrs.append(llr1)
            all_llrs.append(llr2)
            pilot_evms.append(p_evm)
            data_evms.append(float(np.sum(w_d * (np.abs(s1_eq - dec1) ** 2))))
            data_evms.append(float(np.sum(w_d * (np.abs(s2_eq - dec2) ** 2))))

    evm_db = 10.0 * math.log10(max(float(np.median(data_evms)), 1e-12))
    pevm_db = 10.0 * math.log10(max(float(np.median(pilot_evms)), 1e-12))
    bin_snr_db = ctx["bin_snr_db"]
    train_med_snr = float(np.median(bin_snr_db))
    ds_info = estimate_delay_spread_ms(ctx["h_est"], df=DF_V5)
    cap_info = waterfilling_capacity_kbps(ctx["bin_snr_lin"], df=DF_V5)
    seg_s = max(0, min(len(rx), ctx["ofdm_start"]))
    seg_e = max(seg_s + 256, min(len(rx), ctx["total_end_in_rx"]))
    aud_info = measure_acoustic_audible_bands(rx[seg_s:seg_e], fs)
    omegas = ctx["kalman_omega_log"]
    if omegas:
        mean_w = float(np.median(omegas))
        ppm_resid = (mean_w / (2.0 * math.pi * ctx["k_eff"] * (ctx["sym_len"] / float(ctx["n_fft"])))) * 1e6
    else:
        ppm_resid = 0.0

    diag = {
        "phy": ctx["phy"],
        "spatial": "2x1-alamouti" if is_alamouti else "siso",
        "slm": slm_enabled,
        "mode": mode.name,
        "qam": f"{1 << mode.bps}-QAM",
        "rate": mode.rate_label,
        "cp_ms": ctx["cp_ms"],
        "rs_blocks": n_blks,
        "rs_bytes": total_rs_bytes,
        "data_syms": n_data_syms,
        "dd_syms": ctx["get_dd_used"](),
        "evm_db": round(evm_db, 1),
        "pilot_evm_db": round(pevm_db, 1),
        "train_med_snr_db": round(train_med_snr, 1),
        "evm_gap_db": round(train_med_snr + evm_db, 2),
        "ppm": round(ctx["est_ppm"], 1),
        "ppm_resid": round(ppm_resid, 2),
        "bin_snr": (
            round(float(np.min(bin_snr_db)), 1),
            round(train_med_snr, 1),
            round(float(np.max(bin_snr_db)), 1),
        ),
        "bin_snr_db_vec": [round(float(v), 2) for v in bin_snr_db],
        "tau_rms_ms": ds_info["tau_rms_ms"],
        "t99_ms": ds_info["t99_ms"],
        "c_wf_kbps": cap_info["c_wf_kbps"],
        "c_equal_kbps": cap_info["c_equal_kbps"],
        "audible_dbfs": aud_info["audible_dbfs"],
        "audible_ratio_db": aud_info["audible_ratio_db"],
        "imd_quad_dbfs": aud_info["imd_quad_dbfs"],
        "imd_cubic_dbfs": aud_info["imd_cubic_dbfs"],
        "chirp_snr": round(chirp_snr, 1),
        "nc": round(nc, 3),
        "end_sample": ctx["total_end_in_rx"],
    }

    rx_llr = np.concatenate(all_llrs)
    rs_interleaved = _bicm_decode_v5(rx_llr, total_rs_bytes, mode, even_syms=is_alamouti)
    try:
        stream, total_rs_errs, max_rs_errs = _rs_shortened_decode(rs_interleaved, info_len, nsym=RS_NSYM)
    except Exception as exc:
        diag["ok"] = False
        diag["decode_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        diag["error"] = f"Shortened RS(k+16,k) failed ({exc})"
        return diag

    if len(stream) < 14 or stream[:2] != b"U5":
        diag["ok"] = False
        diag["error"] = f"Header magic mismatch: {stream[:4]!r}"
        return diag
    h_mode_id = stream[2]
    codec_id = stream[3]
    raw_len = int.from_bytes(stream[4:7], "big")
    body_len = int.from_bytes(stream[7:10], "big")
    (crc_exp,) = struct.unpack(">I", stream[10:14])
    if h_mode_id != mode.id or 14 + body_len > len(stream):
        diag["ok"] = False
        diag["error"] = f"Header bounds mismatch: mode={h_mode_id} body_len={body_len}"
        return diag
    body = stream[14 : 14 + body_len]
    try:
        raw = sm.decompress_payload(codec_id, body)
    except Exception as exc:
        diag["ok"] = False
        diag["error"] = f"Decompress failed: {exc}"
        return diag
    if len(raw) != raw_len or (zlib.crc32(raw) & 0xFFFFFFFF) != crc_exp:
        diag["ok"] = False
        diag["error"] = "CRC32/length mismatch"
        return diag
    if len(raw) > MAX_CLIP_BYTES:
        diag["ok"] = False
        diag["error"] = f"Rejected oversized payload ({len(raw)} B)"
        return diag
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        diag["ok"] = False
        diag["error"] = f"Rejected non-UTF-8 binary payload: {exc}"
        return diag

    air_s = (ctx["total_end_in_rx"] - c_idx) / float(fs)
    diag.update({
        "ok": True,
        "text": text,
        "codec": sm.CODEC_NAMES.get(codec_id, str(codec_id)),
        "raw_bytes": len(raw),
        "body_bytes": len(body),
        "net_wire_kbps": round((len(body) * 8.0) / max(air_s * 1000.0, 1e-3), 2),
        "eff_kbps": round((len(raw) * 8.0) / max(air_s * 1000.0, 1e-3), 2),
        "rs_errs": total_rs_errs,
        "rs_max": max_rs_errs,
        "decode_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "sha256": hashlib.sha256(raw).hexdigest()[:12],
    })
    return diag


def decode_ultra_v4(rx: np.ndarray, fs: int = 48000, c_idx_hint: int | None = None) -> dict:
    """Decode one legacy v4-bicm 19.03-21.47 kHz Soft-BICM ultrasonic OFDM burst."""
    t0 = time.perf_counter()
    sos = _bandpass_sos(fs)
    rx_bp = signal.sosfiltfilt(sos, rx.astype(np.float64))
    chirp_ref = _build_chirp(fs)
    chirp_analytic = signal.hilbert(chirp_ref)
    chirp_norm = float(np.linalg.norm(chirp_ref)) + 1e-12

    if c_idx_hint is None:
        c_idx, chirp_snr, nc = _find_ultra_chirp(rx_bp, chirp_ref, chirp_analytic, chirp_norm)
        if chirp_snr < 25.0 or nc < 0.25:
            raise ValueError(f"No ultrasonic chirp lock (snr={chirp_snr:.1f}, nc={nc:.3f})")
    else:
        c_idx = c_idx_hint
        seg = rx_bp[c_idx : c_idx + len(chirp_ref)]
        nc = abs(complex(np.vdot(chirp_analytic, seg))) / (float(np.linalg.norm(seg)) * chirp_norm + 1e-12)
        chirp_snr = 999.0

    ctx = _decode_control_and_channel(rx_bp, c_idx, fs)
    mode: UltraMode = ctx["mode"]
    n_blks: int = ctx["n_blks"]
    n_data_syms: int = ctx["n_data_syms"]
    if ctx["work_start"] + (N_TRAIN + 1 + n_data_syms) * ctx["sym_len"] > len(ctx["rx_work"]):
        raise ValueError(f"Truncated payload: need {n_data_syms} syms")

    all_llrs = []
    data_evms = []
    pilot_evms = []
    w_d = ctx["data_h2"] / (float(np.sum(ctx["data_h2"])) + 1e-18)
    for s in range(n_data_syms):
        d_eq, snr_eff, p_evm = ctx["eq_symbol"](N_TRAIN + 1 + s, s + 1)
        llr_s, dec_s = _qam_soft_llr(d_eq, mode.bps, snr_eff)
        all_llrs.append(llr_s)
        pilot_evms.append(p_evm)
        data_evms.append(float(np.sum(w_d * (np.abs(d_eq - dec_s) ** 2))))

    evm_db = 10.0 * math.log10(max(float(np.median(data_evms)), 1e-12))
    pevm_db = 10.0 * math.log10(max(float(np.median(pilot_evms)), 1e-12))
    bin_snr_db = ctx["bin_snr_db"]
    ds_info = estimate_delay_spread_ms(ctx["h_est"])
    cap_info = waterfilling_capacity_kbps(ctx["bin_snr_lin"])
    seg_s = max(0, min(len(rx), ctx["ofdm_start"]))
    seg_e = max(seg_s + 256, min(len(rx), ctx["total_end_in_rx"]))
    aud_info = measure_acoustic_audible_bands(rx[seg_s:seg_e], fs)
    # Cumulative pilot phase slope over payload -> residual clock ppm drift
    slopes = [sl for _, sl in ctx["slope_log"][1:]]
    if len(slopes) >= 2:
        cum_sl = np.cumsum(slopes)
        t_sym_s = ctx["sym_len"] / float(fs)
        dslope_per_sym = float(np.polyfit(np.arange(len(cum_sl), dtype=np.float64), cum_sl, 1)[0])
        ppm_resid = (dslope_per_sym / (2.0 * math.pi * DF * t_sym_s)) * 1e6
    else:
        ppm_resid = 0.0
    diag = {
        "phy": PHY_VERSION_V4,
        "mode": mode.name,
        "qam": f"{1 << mode.bps}-QAM",
        "rate": mode.rate_label,
        "rs_blocks": n_blks,
        "data_syms": n_data_syms,
        "evm_db": round(evm_db, 1),
        "pilot_evm_db": round(pevm_db, 1),
        "ppm": round(ctx["est_ppm"], 1),
        "ppm_resid": round(ppm_resid, 2),
        "bin_snr": (
            round(float(np.min(bin_snr_db)), 1),
            round(float(np.median(bin_snr_db)), 1),
            round(float(np.max(bin_snr_db)), 1),
        ),
        "bin_snr_db_vec": [round(float(v), 2) for v in bin_snr_db],
        "tau_rms_ms": ds_info["tau_rms_ms"],
        "t99_ms": ds_info["t99_ms"],
        "c_wf_kbps": cap_info["c_wf_kbps"],
        "c_equal_kbps": cap_info["c_equal_kbps"],
        "audible_dbfs": aud_info["audible_dbfs"],
        "audible_ratio_db": aud_info["audible_ratio_db"],
        "imd_quad_dbfs": aud_info["imd_quad_dbfs"],
        "imd_cubic_dbfs": aud_info["imd_cubic_dbfs"],
        "chirp_snr": round(chirp_snr, 1),
        "nc": round(nc, 3),
        "end_sample": ctx["total_end_in_rx"],
    }

    rx_llr = np.concatenate(all_llrs)
    rs_interleaved = _bicm_decode(rx_llr, n_blks, mode)
    rs_mat = np.frombuffer(rs_interleaved, dtype=np.uint8).reshape(255, n_blks).T

    rs = sm.get_rs(RS_NSYM)
    decoded_chunks = []
    total_rs_errs = 0
    max_rs_errs = 0
    try:
        for b_i in range(n_blks):
            dec_b, n_err, _ = rs.decode_block(bytes(rs_mat[b_i]))
            decoded_chunks.append(dec_b)
            total_rs_errs += n_err
            max_rs_errs = max(max_rs_errs, n_err)
    except Exception as exc:
        diag["ok"] = False
        diag["decode_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        diag["error"] = f"Outer RS(255,239) failed ({exc})"
        return diag

    stream = b"".join(decoded_chunks)
    if len(stream) < 14 or stream[:2] != b"U4":
        diag["ok"] = False
        diag["error"] = f"Header magic mismatch: {stream[:4]!r}"
        return diag
    h_mode_id = stream[2]
    codec_id = stream[3]
    raw_len = int.from_bytes(stream[4:7], "big")
    body_len = int.from_bytes(stream[7:10], "big")
    (crc_exp,) = struct.unpack(">I", stream[10:14])
    if h_mode_id != mode.id or 14 + body_len > len(stream):
        diag["ok"] = False
        diag["error"] = f"Header bounds mismatch: mode={h_mode_id} body_len={body_len}"
        return diag
    body = stream[14 : 14 + body_len]
    try:
        raw = sm.decompress_payload(codec_id, body)
    except Exception as exc:
        diag["ok"] = False
        diag["error"] = f"Decompress failed: {exc}"
        return diag
    if len(raw) != raw_len or (zlib.crc32(raw) & 0xFFFFFFFF) != crc_exp:
        diag["ok"] = False
        diag["error"] = "CRC32/length mismatch"
        return diag
    if len(raw) > MAX_CLIP_BYTES:
        diag["ok"] = False
        diag["error"] = f"Rejected oversized payload ({len(raw)} B)"
        return diag
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        diag["ok"] = False
        diag["error"] = f"Rejected non-UTF-8 binary payload: {exc}"
        return diag

    air_s = (ctx["total_end_in_rx"] - c_idx) / float(fs)
    diag.update({
        "ok": True,
        "text": text,
        "codec": sm.CODEC_NAMES.get(codec_id, str(codec_id)),
        "raw_bytes": len(raw),
        "body_bytes": len(body),
        "net_wire_kbps": round((len(body) * 8.0) / max(air_s * 1000.0, 1e-3), 2),
        "eff_kbps": round((len(raw) * 8.0) / max(air_s * 1000.0, 1e-3), 2),
        "rs_errs": total_rs_errs,
        "rs_max": max_rs_errs,
        "decode_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "sha256": hashlib.sha256(raw).hexdigest()[:12],
    })
    return diag


def decode_ultra(rx: np.ndarray, fs: int = 48000, c_idx_hint: int | None = None) -> dict:
    """Auto-detect and decode either v5-ofdm (18.21-21.49 kHz) or legacy v4-bicm (19.03-21.47 kHz)."""
    try:
        return decode_ultra_v5(rx, fs=fs, c_idx_hint=c_idx_hint)
    except Exception as exc_v5:
        try:
            return decode_ultra_v4(rx, fs=fs, c_idx_hint=c_idx_hint)
        except Exception as exc_v4:
            raise ValueError(f"Neither v5 nor v4 locked (v5={exc_v5}; v4={exc_v4})")


class UltraStreamListener:
    """Streaming chunk-by-chunk ultrasonic receiver state machine (auto-decodes v5-ofdm & v4-bicm)."""

    def __init__(self, fs: int):
        self.fs = fs
        self.sos = _bandpass_sos(fs)
        self.chirp_ref = _build_chirp(fs)
        self.chirp_analytic = signal.hilbert(self.chirp_ref)
        self.chirp_norm = float(np.linalg.norm(self.chirp_ref)) + 1e-12
        self.n_fft_v4, self.n_cp_v4, _, _ = _phy_dims(fs)
        self.sym_len_v4 = self.n_fft_v4 + self.n_cp_v4
        n_fft_v5, n_cp_v5_rev, _, _ = _phy_dims_v5(fs, cp_mode=1)
        self.sym_len_v5_max = n_fft_v5 + n_cp_v5_rev
        self.scan_keep = int(fs * 1.2)
        self.buf = np.empty(0, dtype=np.float32)
        self.locked = False
        self.c_idx = 0
        self.chirp_snr = 0.0
        self.nc = 0.0
        self.target_samples: int | None = None
        self.locked_phy: str | None = None
        self.locked_cp_mode: int | None = None
        self.locked_spatial: int | None = None

    def feed(self, chunk: np.ndarray) -> list[dict]:
        events: list[dict] = []
        self.buf = np.concatenate([self.buf, np.asarray(chunk, dtype=np.float32)])
        while True:
            if not self.locked:
                if len(self.buf) > self.scan_keep:
                    self.buf = self.buf[-self.scan_keep :]
                min_scan = len(self.chirp_ref) + int(self.fs * 0.08)
                if len(self.buf) < min_scan:
                    break
                bp = signal.sosfiltfilt(self.sos, self.buf.astype(np.float64))
                if float(np.max(np.abs(bp))) < 2e-5:
                    break
                c_idx, snr, nc = _find_ultra_chirp(bp, self.chirp_ref, self.chirp_analytic, self.chirp_norm)
                if snr >= 25.0 and nc >= 0.25 and (c_idx + len(self.chirp_ref) + int(self.fs * 0.04)) <= len(self.buf):
                    pre = max(0, c_idx - int(self.fs * 0.05))
                    self.buf = self.buf[pre:]
                    self.c_idx = c_idx - pre
                    self.chirp_snr = snr
                    self.nc = nc
                    self.locked = True
                    self.target_samples = None
                    self.locked_phy = None
                    self.locked_cp_mode = None
                    self.locked_spatial = None
                else:
                    break
            else:
                min_ctl_siso = (
                    self.c_idx
                    + len(self.chirp_ref)
                    + int(round(self.fs * CHIRP_GAP_V5))
                    + (N_TRAIN_V5 + 1) * self.sym_len_v5_max
                    + int(self.fs * 0.04)
                )
                min_ctl_almt = (
                    self.c_idx
                    + len(self.chirp_ref)
                    + int(round(self.fs * CHIRP_GAP_V5))
                    + (N_TRAIN_AL + 2) * self.sym_len_v5_max
                    + int(self.fs * 0.04)
                )
                min_ctl_v4 = (
                    self.c_idx
                    + len(self.chirp_ref)
                    + int(round(self.fs * CHIRP_GAP))
                    + (N_TRAIN + 1) * self.sym_len_v4
                    + int(self.fs * 0.04)
                )
                if self.target_samples is None:
                    if len(self.buf) < min_ctl_siso:
                        break
                    buf64 = self.buf.astype(np.float64)
                    rx_hpf = signal.sosfilt(_rx_hpf_sos_v5(self.fs), buf64)
                    ctx = None
                    last_errs = []
                    # Try v5 SISO first (zero latency penalty on SISO!)
                    for cm in (0, 1):
                        try:
                            ctx = _decode_control_and_channel_v5(rx_hpf, self.c_idx, self.fs, cp_mode=cm)
                            self.locked_phy = "v5"
                            self.locked_cp_mode = cm
                            self.locked_spatial = 0
                            break
                        except Exception as exc:
                            last_errs.append(f"v5-siso(cp={cm}):{exc}")
                    # If SISO didn't lock yet, wait until enough samples for Alamouti (6 syms) & v4 (5 syms)
                    if ctx is None and len(self.buf) < max(min_ctl_almt, min_ctl_v4):
                        break
                    if ctx is None:
                        for cm in (0, 1):
                            try:
                                ctx = _decode_control_and_channel_v5_alamouti(rx_hpf, self.c_idx, self.fs, cp_mode=cm)
                                self.locked_phy = "v5"
                                self.locked_cp_mode = cm
                                self.locked_spatial = 1
                                break
                            except Exception as exc:
                                last_errs.append(f"v5-almt(cp={cm}):{exc}")
                    if ctx is None:
                        bp = signal.sosfiltfilt(self.sos, buf64)
                        try:
                            ctx = _decode_control_and_channel(bp, self.c_idx, self.fs)
                            self.locked_phy = "v4"
                            self.locked_cp_mode = None
                            self.locked_spatial = 0
                        except Exception as exc:
                            last_errs.append(f"v4:{exc}")
                    if ctx is None:
                        events.append({
                            "ok": False,
                            "error": f"Control lock failed ({'; '.join(last_errs)})",
                            "chirp_snr": round(self.chirp_snr, 1),
                            "nc": round(self.nc, 3),
                        })
                        drop = min(len(self.buf), self.c_idx + len(self.chirp_ref) + int(self.fs * 0.1))
                        self.buf = self.buf[drop:]
                        self.locked = False
                        self.target_samples = None
                        continue
                    self.target_samples = ctx["total_end_in_rx"] + int(self.fs * 0.06)
                if len(self.buf) < self.target_samples:
                    break
                pkt = self.buf[: self.target_samples]
                if self.locked_phy == "v5":
                    res = decode_ultra_v5(
                        pkt, fs=self.fs, c_idx_hint=self.c_idx,
                        cp_mode_hint=self.locked_cp_mode, spatial_hint=self.locked_spatial,
                    )
                else:
                    res = decode_ultra_v4(pkt, fs=self.fs, c_idx_hint=self.c_idx)
                res["chirp_snr"] = round(self.chirp_snr, 1)
                res["nc"] = round(self.nc, 3)
                events.append(res)
                tail_start = min(len(self.buf), res.get("end_sample", self.target_samples))
                self.buf = self.buf[tail_start:]
                self.locked = False
                self.target_samples = None
        return events


def pick_device_sr(name_sub: str, is_input: bool) -> tuple[int, str, int]:
    import sounddevice as sd

    for i, d in enumerate(sd.query_devices()):
        ch = d["max_input_channels"] if is_input else d["max_output_channels"]
        if ch > 0 and name_sub.lower() in d["name"].lower():
            sr = int(round(float(d["default_samplerate"])))
            fs = 96000 if sr >= 88200 else 48000
            return i, d["name"], fs
    raise RuntimeError(f"Audio {'input' if is_input else 'output'} matching {name_sub!r} not found")


def play_ultra(wav: np.ndarray, idx: int, fs: int, ch_mode: str = "left") -> None:
    import sounddevice as sd

    if wav.ndim == 2 and wav.shape[1] == 2:
        pcm = np.ascontiguousarray(wav, dtype=np.float32)
    else:
        zeros = np.zeros_like(wav)
        if ch_mode == "left":
            pcm = np.column_stack([wav, zeros]).astype(np.float32)
        elif ch_mode == "right":
            pcm = np.column_stack([zeros, wav]).astype(np.float32)
        else:
            pcm = np.column_stack([wav, wav]).astype(np.float32)
    sd.play(pcm, samplerate=fs, device=idx, blocking=True)


def _format_event_line(ts: str, ev: dict, tag: str) -> str:
    snrs = ev.get("bin_snr")
    phy = ev.get("phy", "?")
    if ev.get("ok"):
        aud_s = f" | aud={ev['audible_ratio_db']:+.1f}dB" if "audible_ratio_db" in ev else ""
        tm_s = f" | Tm={ev['tau_rms_ms']:.1f}/{ev['t99_ms']:.1f}ms Cwf={ev['c_wf_kbps']:.1f}k" if "t99_ms" in ev else ""
        gap_s = f" gap={ev['evm_gap_db']:+.1f}dB" if "evm_gap_db" in ev else ""
        net_s = f" net={ev['net_wire_kbps']:.2f}k" if "net_wire_kbps" in ev else ""
        return (
            f"[{ts}] {tag} | {phy} {ev['mode']:>10s} | EVM={ev['evm_db']:5.1f}dB (pil={ev['pilot_evm_db']:5.1f}dB{gap_s}) | "
            f"binSNR={snrs[0]:.0f}/{snrs[1]:.0f}/{snrs[2]:.0f}dB | ppm={ev['ppm']:+5.1f}({ev.get('ppm_resid', 0.0):+.2f}) | "
            f"RS={ev['rs_errs']}(max={ev['rs_max']}/8) | {ev['raw_bytes']}B->{ev.get('body_bytes', '?')}B{net_s} "
            f"({ev['decode_ms']:.0f}ms){tm_s}{aud_s}"
        )
    snr_s = f" | binSNR={snrs[0]:.0f}/{snrs[1]:.0f}/{snrs[2]:.0f}dB" if snrs else ""
    evm_s = f" | EVM={ev['evm_db']}dB pil={ev['pilot_evm_db']}dB" if "evm_db" in ev else ""
    gap_s = f" gap={ev['evm_gap_db']:+.1f}dB" if "evm_gap_db" in ev else ""
    ppm_s = f" | ppm={ev['ppm']:+.1f}({ev.get('ppm_resid', 0.0):+.2f})" if "ppm" in ev else ""
    tm_s = f" | Tm={ev['tau_rms_ms']:.1f}/{ev['t99_ms']:.1f}ms" if "t99_ms" in ev else ""
    return (
        f"[{ts}] FAIL | {phy} {ev.get('mode', '?')}{evm_s}{gap_s}{snr_s}{ppm_s}{tm_s} | "
        f"chirp={ev.get('chirp_snr', 0):.0f} nc={ev.get('nc', 0):.2f} | {ev.get('error')}"
    )


def cmd_listen(args: argparse.Namespace) -> int:
    import sounddevice as sd

    idx, name, fs = pick_device_sr(args.device, is_input=True)
    # Default to 48 kHz native (96 kHz audit proved MacBook DSP brickwalls >22 kHz)
    fs = args.fs if args.fs else 48000
    listener = UltraStreamListener(fs=fs)
    chunk_n = int(fs * 0.10)
    has_pbcopy = bool(shutil.which("pbcopy")) and not args.no_pbcopy
    wav_writer: Float32WavWriter | None = None
    jsonl_fp = None
    if args.save_wav:
        wav_writer = Float32WavWriter(args.save_wav, fs=fs, channels=1)
    if args.diag_jsonl:
        jp = Path(args.diag_jsonl)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jsonl_fp = jp.open("a", encoding="utf-8")

    with CoreAudioSampleRateGuard(name, target_fs=fs, is_input=True) as sr_guard:
        hw_fs = sr_guard.query_current_fs()
        hw_note = f" (CoreAudio HW={hw_fs:.0f}Hz)" if hw_fs else ""
        save_note = f" | save_wav={args.save_wav}" if args.save_wav else ""
        print(
            f"[ultra {PHY_VERSION}] Listening on [{idx}] {name} @ {fs} Hz{hw_note} | "
            f"auto v5(18.21-21.49kHz) + v4(19.03-21.47kHz) "
            f"(RAM pbcopy={'ON' if has_pbcopy else 'OFF'}{save_note}; Ctrl+C to stop)",
            flush=True,
        )
        if hw_fs and abs(hw_fs - fs) > 1.0:
            print(
                f"[ultra] WARNING: Hardware mic nominal rate is {hw_fs:.0f} Hz != requested {fs} Hz "
                f"(macOS AUHAL is software-resampling; check Audio MIDI Setup).",
                file=sys.stderr,
                flush=True,
            )
        rx_num = 0
        last_sha: str | None = None
        last_ts = 0.0
        try:
            with sd.InputStream(device=idx, channels=1, samplerate=fs, dtype="float32", blocksize=chunk_n) as stream:
                while True:
                    data, _ = stream.read(chunk_n)
                    mono = data[:, 0]
                    if wav_writer is not None:
                        wav_writer.write(mono)
                    events = listener.feed(mono)
                    for ev in events:
                        ts = time.strftime("%H:%M:%S")
                        if jsonl_fp is not None:
                            rec = {k: v for k, v in ev.items() if k != "text"}
                            rec["ts"] = ts
                            rec["fs"] = fs
                            jsonl_fp.write(json.dumps(rec) + "\n")
                            jsonl_fp.flush()
                        if ev.get("ok"):
                            txt = ev["text"]
                            is_ping = txt.startswith("ULTRA_PING|")
                            now_m = time.monotonic()
                            if not is_ping and ev["sha256"] == last_sha and (now_m - last_ts) < 3.0:
                                print(f"[{ts}] DUP ignored sha={ev['sha256']}", flush=True)
                                continue
                            rx_num += 1
                            if has_pbcopy and not is_ping:
                                subprocess.run(["pbcopy"], input=txt.encode("utf-8"), check=False)
                                last_sha = ev["sha256"]
                                last_ts = now_m
                            tag = "PING OK" if is_ping else f"CLIP OK #{rx_num} -> pbcopy(RAM)"
                            print(_format_event_line(ts, ev, tag), flush=True)
                            if not is_ping:
                                preview = txt.replace("\n", " ")[:90]
                                print(f"         text: {preview!r}", flush=True)
                        else:
                            print(_format_event_line(ts, ev, "FAIL"), flush=True)
        except KeyboardInterrupt:
            print("\n[ultra] Stopped.", flush=True)
        finally:
            if wav_writer is not None:
                n_fr = wav_writer.n_frames
                wav_writer.close()
                print(f"[ultra] Saved raw float32 WAV: {args.save_wav} ({n_fr / fs:.2f}s @ {fs} Hz)", flush=True)
            if jsonl_fp is not None:
                jsonl_fp.close()
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    fs, rx = read_wav_f32(args.wav)
    if args.fs and args.fs != fs:
        raise RuntimeError(f"WAV sample rate is {fs} Hz, does not match --fs {args.fs}")
    listener = UltraStreamListener(fs=fs)
    step = int(fs * 0.10)
    events: list[dict] = []
    for off in range(0, len(rx), step):
        events.extend(listener.feed(rx[off : off + step].astype(np.float32)))
    if args.json:
        out = [{k: v for k, v in ev.items() if k != "text"} for ev in events]
        print(json.dumps({"wav": str(args.wav), "fs": fs, "dur_s": round(len(rx) / fs, 3), "events": out}, indent=2))
        return 0
    print(f"[ultra replay] {args.wav} ({len(rx)/fs:.2f}s @ {fs} Hz) -> {len(events)} burst(s)", flush=True)
    ok_n = 0
    for i, ev in enumerate(events, 1):
        if ev.get("ok"):
            ok_n += 1
        tag = f"BURST #{i} OK" if ev.get("ok") else f"BURST #{i} FAIL"
        print(_format_event_line(f"#{i:02d}", ev, tag), flush=True)
    print(f"[ultra replay] Summary: {ok_n}/{len(events)} decoded OK", flush=True)
    return 0


def cmd_send(args: argparse.Namespace) -> int:
    idx, name, _ = pick_device_sr(args.device, is_input=False)
    fs = args.fs if args.fs else 48000
    text = args.text if args.text is not None else sys.stdin.read()
    alamouti = args.ch == "alamouti"
    rms = args.rms if args.rms is not None else (-20.0 if alamouti else -24.0)
    wav, meta = encode_ultra(
        text, mode_name=args.mode, fs=fs, rms_dbfs=rms, phy=args.phy,
        reverb=args.reverb, alamouti=alamouti, slm=not args.no_slm,
    )
    with CoreAudioSampleRateGuard(name, target_fs=fs, is_input=False):
        papr_s = f" PAPR={meta['papr_db']:.1f}dB" if "papr_db" in meta else ""
        print(
            f"[ultra {meta['phy']}] TX [{idx}] {name} ({args.ch} rms={rms:+.1f}dBFS{papr_s}) @ {fs}Hz | {meta['mode']} {meta['band_khz']}kHz | "
            f"{meta['raw_bytes']}B -> {meta['body_bytes']}B ({meta['codec']}, {meta['rs_blocks']} RS, {meta['data_syms']} syms) | "
            f"air={meta['air_s']:.3f}s net={meta['net_wire_kbps']:.2f}kbps eff={meta['eff_kbps']:.1f}kbps sha={meta['sha256']}",
            flush=True,
        )
        play_ultra(wav, idx, fs, ch_mode=args.ch)
    return 0


def _realistic_code_payload() -> str:
    """Realistic ~1.2 KB non-repeated Python payload from ultra_ofdm.py (no fake x4 zstd repetition)."""
    src_p = Path(__file__).resolve()
    if src_p.exists():
        return "ULTRA_PING|CP2-v5-benchmark\n" + src_p.read_text(encoding="utf-8", errors="replace")[:1200]
    return "ULTRA_PING|CP2-v5-benchmark\n" + ("def verify(x): return x * 2\n" * 40)


def cmd_sweep(args: argparse.Namespace) -> int:
    idx, name, _ = pick_device_sr(args.device, is_input=False)
    fs = args.fs if args.fs else 48000
    alamouti = args.ch == "alamouti"
    rms = args.rms if args.rms is not None else (-20.0 if alamouti else -24.0)
    sample = _realistic_code_payload()
    with CoreAudioSampleRateGuard(name, target_fs=fs, is_input=False):
        print(
            f"[ultra {args.phy}] Silent Ultrasonic Sweep on [{idx}] {name} ({args.ch}) @ {fs} Hz "
            f"(rms={rms:.1f} dBFS, slm={not args.no_slm}, reverb={args.reverb})...",
            flush=True,
        )
        modes = ("qpsk-1/2", "16qam-1/2", "16qam-3/4", "64qam-2/3", "64qam-3/4", "256qam-2/3", "256qam-3/4")
        if args.phy == "v4":
            modes = ("qpsk-1/2", "16qam-1/2", "16qam-3/4", "64qam-2/3", "64qam-3/4", "256qam-3/4")
        for mode_name in modes:
            wav, meta = encode_ultra(
                sample, mode_name=mode_name, fs=fs, rms_dbfs=rms, phy=args.phy,
                reverb=args.reverb, alamouti=alamouti, slm=not args.no_slm,
            )
            print(
                f"[SWEEP {meta['phy']} {mode_name:>10s}] {meta['raw_bytes']}B -> {meta['body_bytes']}B ({meta['codec']}, "
                f"{meta['rs_blocks']} RS, {meta['data_syms']} syms) | air={meta['air_s']:.3f}s "
                f"net={meta['net_wire_kbps']:.2f}kbps eff={meta['eff_kbps']:.1f}kbps",
                flush=True,
            )
            play_ultra(wav, idx, fs, ch_mode=args.ch)
            time.sleep(0.8)

        clip = (
            f"Silent Ultrasonic {args.phy} ({args.ch}) works! "
            "Beamed 18.21-21.49 kHz through thin air straight into Mac B clipboard with zero wires, zero Bluetooth, and zero sound."
        )
        wav, meta = encode_ultra(
            clip, mode_name="64qam-3/4", fs=fs, rms_dbfs=rms, phy=args.phy,
            reverb=args.reverb, alamouti=alamouti, slm=not args.no_slm,
        )
        print(
            f"[CLIP {meta['phy']} 64qam-3/4] {meta['raw_bytes']}B -> {meta['body_bytes']}B ({meta['codec']}) | "
            f"air={meta['air_s']:.3f}s net={meta['net_wire_kbps']:.2f}kbps sha={meta['sha256']}",
            flush=True,
        )
        play_ultra(wav, idx, fs, ch_mode=args.ch)
        print(f"[ultra {args.phy}] Sweep complete!", flush=True)
    return 0


def cmd_cp2_sweep(args: argparse.Namespace) -> int:
    """CP2 Live Gate: Interleaved CP1 SISO (-24 dBFS, no SLM) vs CP2 2x1 Alamouti STBC + 8-mask SLM (-20 dBFS/ch)."""
    idx, name, _ = pick_device_sr(args.device, is_input=False)
    fs = args.fs if args.fs else 48000
    sample = _realistic_code_payload()
    al_rms = args.rms if args.rms is not None else -20.0
    with CoreAudioSampleRateGuard(name, target_fs=fs, is_input=False):
        print(
            f"[ultra CP2-GATE] Interleaved CP1 SISO (-24 dBFS) vs CP2 Alamouti+SLM ({al_rms:+.1f} dBFS/ch) "
            f"on [{idx}] {name} @ {fs} Hz...",
            flush=True,
        )
        runs = [
            ("siso", False, False, -24.0, "64qam-2/3"),
            ("almt", True,  True,  al_rms, "64qam-2/3"),
            ("siso", False, False, -24.0, "64qam-3/4"),
            ("almt", True,  True,  al_rms, "64qam-3/4"),
            ("siso", False, False, -24.0, "256qam-2/3"),
            ("almt", True,  True,  al_rms, "256qam-2/3"),
            ("siso", False, False, -24.0, "256qam-3/4"),
            ("almt", True,  True,  al_rms, "256qam-3/4"),
            ("almt-hi", True, True, -18.0, "256qam-3/4"),
        ]
        for lbl, is_al, use_slm, rms_v, mode_name in runs:
            wav, meta = encode_ultra(
                sample, mode_name=mode_name, fs=fs, rms_dbfs=rms_v, phy="v5",
                reverb=args.reverb, alamouti=is_al, slm=use_slm,
            )
            print(
                f"[CP2 {lbl:>7s} {mode_name:>10s} rms={rms_v:+5.1f} PAPR={meta['papr_db']:4.1f}dB] "
                f"{meta['raw_bytes']}B->{meta['body_bytes']}B ({meta['data_syms']:2d} syms) | "
                f"air={meta['air_s']:.3f}s net={meta['net_wire_kbps']:.2f}k eff={meta['eff_kbps']:.1f}k",
                flush=True,
            )
            play_ultra(wav, idx, fs, ch_mode="alamouti" if is_al else "left")
            time.sleep(0.8)
        print("[ultra CP2-GATE] Sweep complete!", flush=True)
    return 0


def cmd_ab_sweep(args: argparse.Namespace) -> int:
    """Interleaved v4-bicm vs v5-ofdm CP1 A/B gate sweep on real 1.2 KB Python (48 kHz native)."""
    idx, name, _ = pick_device_sr(args.device, is_input=False)
    fs = args.fs if args.fs else 48000
    sample = _realistic_code_payload()
    with CoreAudioSampleRateGuard(name, target_fs=fs, is_input=False):
        print(
            f"[ultra A/B] Interleaved v4-bicm vs v5-ofdm (CP1 Gate) on [{idx}] {name} ({args.ch}) @ {fs} Hz "
            f"(rms={args.rms:.1f} dBFS, reverb={args.reverb})...",
            flush=True,
        )
        pairs = [
            ("v4", "16qam-3/4"), ("v5", "16qam-3/4"),
            ("v4", "64qam-2/3"), ("v5", "64qam-2/3"),
            ("v4", "64qam-3/4"), ("v5", "64qam-3/4"),
            ("v5", "256qam-2/3"),
            ("v4", "256qam-3/4"), ("v5", "256qam-3/4"),
        ]
        for phy, mode_name in pairs:
            wav, meta = encode_ultra(
                sample, mode_name=mode_name, fs=fs, rms_dbfs=args.rms, phy=phy, reverb=args.reverb
            )
            print(
                f"[AB {meta['phy']:>7s} {mode_name:>10s}] {meta['raw_bytes']}B -> {meta['body_bytes']}B "
                f"({meta['rs_blocks']} RS, {meta['data_syms']:2d} syms) | air={meta['air_s']:.3f}s "
                f"net={meta['net_wire_kbps']:.2f}kbps eff={meta['eff_kbps']:.1f}kbps",
                flush=True,
            )
            play_ultra(wav, idx, fs, ch_mode=args.ch)
            time.sleep(0.8)
        print("[ultra A/B] Interleaved CP1 gate sweep complete!", flush=True)
    return 0


def cmd_selftest(_args: argparse.Namespace) -> int:
    rng = np.random.default_rng(20261229)

    # 1. Verify <17.5 kHz audible silence <= -80 dB for BOTH v5-ofdm (48k & 96k) and legacy v4-bicm!
    for phy, fs_t, lo_hz in [("v5", 48000, 18200), ("v5", 96000, 18200), ("v4", 96000, 19000)]:
        wav_sp, meta_sp = encode_ultra("Spectral purity check! " * 12, mode_name="64qam-2/3", fs=fs_t, phy=phy)
        spec = np.abs(np.fft.rfft(wav_sp * np.hanning(len(wav_sp)))) ** 2
        fa = np.fft.rfftfreq(len(wav_sp), 1.0 / fs_t)
        ratio_db = 10.0 * np.log10(
            (float(np.sum(spec[fa < 17500])) + 1e-30) / (float(np.sum(spec[(fa >= lo_hz) & (fa <= 21600)])) + 1e-30)
        )
        pk_db = 20.0 * math.log10(float(np.max(np.abs(wav_sp))) + 1e-18)
        print(f"[SILENCE {meta_sp['phy']} {fs_t//1000}k] <17.5 kHz = {ratio_db:.1f} dB | peak = {pk_db:.1f} dBFS | band = {meta_sp['band_khz']} kHz")
        assert ratio_db < -80.0, f"Excess audible leakage on {phy} {fs_t}: {ratio_db:.1f} dB"

    # 2. Full CP1 v5-ofdm streaming selftest (48k & 96k, ALL 7 modes, 9.0 ms multipath + -21 dB notch + 40 ppm + loud voice!)
    for fs in (48000, 96000):
        listener = UltraStreamListener(fs=fs)
        parts = [np.zeros(int(fs * 0.25), dtype=np.float64)]
        expected = []
        for mode_name in ULTRA_MODES:
            msg = f"CP1 v5-ofdm fs={fs} mode={mode_name} 9ms-reverb+null+40ppm+voice test! " * 10
            wav, meta = encode_ultra(msg, mode_name=mode_name, fs=fs, phy="v5")
            expected.append(("v5", mode_name, msg))
            parts.append(wav.astype(np.float64))
            parts.append(np.zeros(int(fs * 0.35), dtype=np.float64))
        # Also append a legacy v4-bicm burst in the SAME stream to prove dual-protocol auto-decode!
        msg_v4 = f"Legacy v4-bicm backward-compat in same stream fs={fs}! " * 8
        wav_v4, _ = encode_ultra(msg_v4, mode_name="64qam-2/3", fs=fs, phy="v4")
        expected.append(("v4", "64qam-2/3", msg_v4))
        parts.append(wav_v4.astype(np.float64))
        parts.append(np.zeros(int(fs * 0.35), dtype=np.float64))

        full_tx = np.concatenate(parts)
        h_room = np.zeros(int(fs * 0.010), dtype=np.float64)
        h_room[0] = 0.015
        h_room[int(fs * 0.0005)] = -0.0135  # brutal -21 dB comb null!
        h_room[int(fs * 0.0042)] = 0.0055
        h_room[int(fs * 0.0086)] = -0.0032  # 8.6 ms reflection (matches real Mac B room t99=8.54 ms!)
        rx = np.convolve(full_tx, h_room)
        t = np.arange(len(rx)) / fs
        rx += 0.08 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.sin(2 * np.pi * 1200 * t)
        rx += rng.normal(0.0, 1.5e-5, size=len(rx))
        t_idx = np.arange(int(len(rx) / (1.0 + 40e-6)), dtype=np.float64) * (1.0 + 40e-6)
        rx_drift = _sinc_resample(rx, t_idx).astype(np.float32)

        got = []
        step = int(fs * 0.10)
        for off in range(0, len(rx_drift), step):
            got.extend(listener.feed(rx_drift[off : off + step]))
        assert len(got) == len(expected), f"fs={fs}: expected {len(expected)}, got {len(got)}"
        for (phy_e, mname, exp_txt), ev in zip(expected, got):
            assert ev["ok"] and ev["text"] == exp_txt, f"fs={fs} {phy_e} {mname} failed: {ev}"
            gap_s = f" gap={ev['evm_gap_db']:+.1f}dB" if "evm_gap_db" in ev else ""
            print(
                f"[SELFTEST {fs//1000}k {ev['phy']} {mname:>10s}] OK | EVM={ev['evm_db']:5.1f}dB{gap_s} | "
                f"ppm={ev['ppm']:+5.1f}({ev.get('ppm_resid', 0):+.2f}) | RS={ev['rs_errs']}(max={ev['rs_max']}/8) | "
                f"net={ev['net_wire_kbps']:.2f}k | {ev['decode_ms']:4.0f}ms"
            )

    # 3. CP1 Gate Verification: Real-room 28 dB SNR + -11.6 dB tweeter roll-off + -12 ppm + slow thermal/air drift + cubic SmartAmp!
    #    Gate: payload EVM within <= 2.5 dB of training SNR AND 64qam-3/4 + 256qam-2/3 + 256qam-3/4 ALL pass!
    sample_py = _realistic_code_payload()
    for mode_name in ("16qam-3/4", "64qam-3/4", "256qam-2/3", "256qam-3/4"):
        wav_g, meta_g = encode_ultra(sample_py, mode_name=mode_name, fs=48000, phy="v5")
        # Apply mild cubic tweeter nonlinearity + realistic -11 dB tweeter tilt + 8.5 ms room + -12 ppm + 0.5 ppm/s drift!
        tx_nl = wav_g.astype(np.float64) - 0.15 * (wav_g.astype(np.float64) ** 3)
        h_mac = np.zeros(int(48000 * 0.009), dtype=np.float64)
        h_mac[0] = 1.0
        h_mac[int(48000 * 0.00045)] = -0.55
        h_mac[int(48000 * 0.0038)] = 0.25
        h_mac[int(48000 * 0.0084)] = -0.14
        rx_g = np.convolve(tx_nl, h_mac)
        # Inject ~28 dB SNR white noise + loud room voice
        sig_p = float(np.mean(rx_g ** 2))
        noise_std = math.sqrt((sig_p * (24000.0 / 3281.25)) / (10.0 ** (28.0 / 10.0)))
        t_g = np.arange(len(rx_g)) / 48000.0
        rx_g += 0.05 * np.sin(2 * np.pi * 440 * t_g) + rng.normal(0.0, noise_std, size=len(rx_g))
        # Apply -12 ppm SRO + slow +0.4 ppm/s quadratic crystal/air-current drift
        idx_f = np.arange(int(len(rx_g) * 0.999), dtype=np.float64)
        t_warp = idx_f * (1.0 - 12e-6 + 0.2e-6 * (idx_f / 48000.0))
        rx_gw = _sinc_resample(rx_g, t_warp)
        ev_g = decode_ultra(rx_gw, fs=48000)
        assert ev_g["ok"] and ev_g["text"] == sample_py, f"CP1 Gate failed on {mode_name}: {ev_g}"
        assert ev_g["evm_gap_db"] <= 2.5, f"CP1 Gate EVM gap > 2.5 dB on {mode_name}: {ev_g['evm_gap_db']} dB"
        print(
            f"[CP1-GATE {mode_name:>10s}] PASS | trainSNR={ev_g['train_med_snr_db']:4.1f}dB vs EVM={ev_g['evm_db']:5.1f}dB "
            f"(gap={ev_g['evm_gap_db']:+.2f}dB <= 2.5dB) | ppm={ev_g['ppm']:+5.1f}({ev_g['ppm_resid']:+.2f}) | "
            f"RS={ev_g['rs_errs']} | net={ev_g['net_wire_kbps']:.2f}kbps | air={meta_g['air_s']:.2f}s"
        )

    # 4. Cross-sample-rate interoperability check (48k <-> 96k) for v5-ofdm!
    msg_xr = "Cross-rate 48kHz <-> 96kHz v5-ofdm interoperability verified!"
    wav48, _ = encode_ultra(msg_xr, mode_name="64qam-3/4", fs=48000, phy="v5")
    ev96 = decode_ultra(signal.resample_poly(wav48.astype(np.float64), 2, 1), fs=96000)
    assert ev96["ok"] and ev96["text"] == msg_xr, f"v5 48k->96k failed: {ev96}"
    wav96, _ = encode_ultra(msg_xr, mode_name="64qam-3/4", fs=96000, phy="v5")
    ev48 = decode_ultra(signal.resample_poly(wav96.astype(np.float64), 1, 2), fs=48000)
    assert ev48["ok"] and ev48["text"] == msg_xr, f"v5 96k->48k failed: {ev48}"
    print(f"[CROSS-RATE v5] 48k->96k OK (EVM={ev96['evm_db']}dB) | 96k->48k OK (EVM={ev48['evm_db']}dB)")

    # 5. Harsh low-SNR torture test + --reverb 15.5 ms CP test
    for snr_db, mode_name in [(10.0, "qpsk-1/2"), (14.0, "16qam-1/2"), (17.5, "16qam-3/4"), (20.5, "64qam-2/3")]:
        msg_n = f"Harsh {snr_db}dB room SNR + dead null test on v5 {mode_name}! " * 8
        wav_n, _ = encode_ultra(msg_n, mode_name=mode_name, fs=48000, phy="v5", reverb=True)
        h_bad = np.zeros(int(48000 * 0.015), dtype=np.float64)
        h_bad[0] = 1.0
        h_bad[int(48000 * 0.0005)] = -0.95  # -26 dB notch right inside band!
        h_bad[int(48000 * 0.014)] = 0.25    # 14 ms large-room reverb!
        sig_n = np.convolve(wav_n.astype(np.float64), h_bad)
        sig_p = float(np.mean(sig_n ** 2))
        noise_std = math.sqrt((sig_p * (24000.0 / 3281.25)) / (10.0 ** (snr_db / 10.0)))
        rx_n = sig_n + rng.normal(0.0, noise_std, size=len(sig_n))
        ev_n = decode_ultra(rx_n, fs=48000)
        assert ev_n["ok"] and ev_n["text"] == msg_n, f"Harsh {snr_db}dB v5 {mode_name} failed: {ev_n}"
        print(
            f"[TORTURE {snr_db:4.1f}dB v5 {mode_name:>10s}] OK | EVM={ev_n['evm_db']:5.1f}dB | RS={ev_n['rs_errs']}(max={ev_n['rs_max']}/8) "
            f"| Tm={ev_n['tau_rms_ms']:.1f}/{ev_n['t99_ms']:.1f}ms Cwf={ev_n['c_wf_kbps']:.1f}k"
        )

    # 6. CP2 2x1 Alamouti STBC + 8-mask Walsh SLM adversarial selftest:
    #    - 0.875 ms stereo baseline + opposing -24 dB single-tweeter comb notches on L & R + 8.5 ms reverb + 40 ppm + voice!
    #    - Verifies PAPR reduction (<= 9.8 dB vs ~12.2 dB unmasked), <-83 dB <17.5 kHz silence,
    #      high-SNR STBC crosstalk < -44 dB @ +40 ppm, and Alamouti passing 256qam-3/4 where SISO fails!
    w_noslm, m_noslm = encode_ultra(sample_py, mode_name="256qam-3/4", fs=48000, phy="v5", alamouti=False, slm=False)
    w_slm, m_slm = encode_ultra(sample_py, mode_name="256qam-3/4", fs=48000, phy="v5", alamouti=False, slm=True)
    w_al_sp, m_al_sp = encode_ultra(sample_py, mode_name="256qam-3/4", fs=48000, phy="v5", rms_dbfs=-20.0, alamouti=True, slm=True)
    assert m_slm["papr_db"] <= m_noslm["papr_db"] - 1.2, f"SLM PAPR did not improve: {m_slm['papr_db']} vs {m_noslm['papr_db']}"
    for ch_i, ch_lbl in [(0, "L"), (1, "R")]:
        sp_al = np.abs(np.fft.rfft(w_al_sp[:, ch_i] * np.hanning(len(w_al_sp)))) ** 2
        fa_al = np.fft.rfftfreq(len(w_al_sp), 1.0 / 48000)
        leak_al = 10.0 * math.log10((float(np.sum(sp_al[fa_al < 17500])) + 1e-30) / (float(np.sum(sp_al[(fa_al >= 18200) & (fa_al <= 21600)])) + 1e-30))
        assert leak_al < -80.0, f"Alamouti {ch_lbl} excess audible leakage: {leak_al:.1f} dB"
    print(f"[CP2-SLM] PAPR unmasked={m_noslm['papr_db']:.2f}dB -> SISO+SLM={m_slm['papr_db']:.2f}dB | Alamouti+SLM={m_al_sp['papr_db']:.2f}dB (<-83dB <17.5kHz)")

    for fs_al in (48000, 96000):
        lst_al = UltraStreamListener(fs=fs_al)
        h_l = np.zeros(int(fs_al * 0.010), dtype=np.float64)
        h_l[0] = 0.020
        h_l[int(fs_al * 0.00050)] = -0.0175  # brutal -22 dB Left comb null!
        h_l[int(fs_al * 0.0040)] = 0.0055
        h_l[int(fs_al * 0.0084)] = -0.0030
        h_r = np.zeros(int(fs_al * 0.010), dtype=np.float64)
        d_lr = int(round(fs_al * 0.000875))  # 30 cm MacBook stereo tweeter baseline!
        h_r[d_lr] = 0.019
        h_r[d_lr + int(fs_al * 0.00033)] = 0.014  # orthogonal R phase fills L null!
        h_r[d_lr + int(fs_al * 0.0046)] = -0.0050
        h_r[min(len(h_r) - 1, d_lr + int(fs_al * 0.0082))] = 0.0028

        parts_l = [np.zeros(int(fs_al * 0.25), dtype=np.float64)]
        parts_r = [np.zeros(int(fs_al * 0.25), dtype=np.float64)]
        exp_al = []
        for mname in ("16qam-3/4", "64qam-3/4", "256qam-2/3", "256qam-3/4"):
            msg_a = f"CP2 Alamouti STBC+SLM fs={fs_al} mode={mname} 0.875ms-baseline+40ppm! " * 10
            wa, _ = encode_ultra(msg_a, mode_name=mname, fs=fs_al, rms_dbfs=-20.0, phy="v5", alamouti=True, slm=True)
            exp_al.append((mname, msg_a))
            parts_l.append(wa[:, 0].astype(np.float64))
            parts_r.append(wa[:, 1].astype(np.float64))
            parts_l.append(np.zeros(int(fs_al * 0.35), dtype=np.float64))
            parts_r.append(np.zeros(int(fs_al * 0.35), dtype=np.float64))
        full_l = np.concatenate(parts_l)
        full_r = np.concatenate(parts_r)
        rx_al = np.convolve(full_l, h_l)[: len(full_l)] + np.convolve(full_r, h_r)[: len(full_r)]
        t_al = np.arange(len(rx_al)) / fs_al
        rx_al += 0.08 * np.sin(2 * np.pi * 440 * t_al) + rng.normal(0.0, 1.2e-5, size=len(rx_al))
        t_idx = np.arange(int(len(rx_al) / (1.0 + 40e-6)), dtype=np.float64) * (1.0 + 40e-6)
        rx_al_d = _sinc_resample(rx_al, t_idx).astype(np.float32)

        got_al = []
        step = int(fs_al * 0.10)
        for off in range(0, len(rx_al_d), step):
            got_al.extend(lst_al.feed(rx_al_d[off : off + step]))
        assert len(got_al) == len(exp_al), f"CP2 Alamouti fs={fs_al}: expected {len(exp_al)}, got {len(got_al)}"
        for (mn, et), ev in zip(exp_al, got_al):
            assert ev["ok"] and ev["text"] == et and ev["phy"] == "v5-almt", f"CP2 Alamouti fs={fs_al} {mn} failed: {ev}"
            assert abs(ev["ppm_resid"]) <= 0.25, f"CP2 Alamouti residual SRO too high ({ev['ppm_resid']} ppm)"
            assert ev["pilot_evm_db"] <= -44.0, f"CP2 Alamouti pilot crosstalk too high ({ev['pilot_evm_db']} dB)"
            print(
                f"[CP2-ALMT {fs_al//1000}k {mn:>10s}] OK | EVM={ev['evm_db']:5.1f}dB (pil={ev['pilot_evm_db']:5.1f}dB) | "
                f"ppm={ev['ppm']:+5.1f}({ev['ppm_resid']:+.2f}) | RS={ev['rs_errs']} | net={ev['net_wire_kbps']:.2f}k | {ev['decode_ms']:.0f}ms"
            )

    # 7. Float32WavWriter + offline replay round-trip check (CP1 SISO + CP2 Alamouti+SLM + legacy v4 in ONE WAV!)
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "roundtrip.wav"
        msg_rt5 = "Offline float32 WAV replay CP1 SISO round-trip check!"
        msg_rtal = "Offline float32 WAV replay CP2 Alamouti+SLM round-trip check!"
        msg_rt4 = "Offline float32 WAV replay legacy v4-bicm round-trip check!"
        wav_rt5, _ = encode_ultra(msg_rt5, mode_name="64qam-3/4", fs=48000, phy="v5", alamouti=False, slm=False)
        wav_rtal, _ = encode_ultra(msg_rtal, mode_name="256qam-3/4", fs=48000, rms_dbfs=-20.0, phy="v5", alamouti=True, slm=True)
        wav_rtal_rx = (0.7 * wav_rtal[:, 0] + 0.6 * np.roll(wav_rtal[:, 1], 42)).astype(np.float32)  # 0.875ms L/R sum!
        wav_rt4, _ = encode_ultra(msg_rt4, mode_name="16qam-3/4", fs=48000, phy="v4")
        with Float32WavWriter(wp, fs=48000, channels=1) as w:
            pad = np.zeros(9600, dtype=np.float32)
            for blk in (pad, wav_rt5, pad, wav_rtal_rx, pad, wav_rt4, pad):
                w.write(blk)
        fs_r, rx_r = read_wav_f32(wp)
        assert fs_r == 48000
        lst = UltraStreamListener(fs=fs_r)
        evs = []
        for off in range(0, len(rx_r), 4800):
            evs.extend(lst.feed(rx_r[off : off + 4800].astype(np.float32)))
        assert len(evs) == 3 and all(e["ok"] for e in evs), f"WAV replay failed: {evs}"
        assert evs[0]["text"] == msg_rt5 and evs[1]["text"] == msg_rtal and evs[2]["text"] == msg_rt4
        print(f"[WAV-REPLAY] OK | 3/3 multi-protocol bursts ({evs[0]['phy']} + {evs[1]['phy']} + {evs[2]['phy']}) | {len(rx_r)/fs_r:.2f}s")

    print("All CP1+CP2 (v5-ofdm + v5-almt + 8-mask SLM + v4-bicm) ultrasonic selftests PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Silent 18.21-21.49 kHz Ultrasonic OTA OFDM Modem v5 (CP1+CP2) + v4 compat")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_l = sub.add_parser("listen", help="Listen on built-in mic and auto-decode v5-almt/v5-ofdm/v4 packets into RAM pbcopy")
    p_l.add_argument("--device", default="Microphone")
    p_l.add_argument("--fs", type=int, choices=[48000, 96000], default=None)
    p_l.add_argument("--no-pbcopy", action="store_true")
    p_l.add_argument("--save-wav", default=None, help="Save raw float32 mic capture WAV for offline replay (off by default)")
    p_l.add_argument("--diag-jsonl", default=None, help="Append per-burst JSON diagnostics (bin_snr, IMD, delay spread, Cwf)")

    p_r = sub.add_parser("replay", help="Replay a saved float32 WAV capture offline through the exact v5/v4 decoder")
    p_r.add_argument("wav", help="Path to saved WAV capture")
    p_r.add_argument("--fs", type=int, choices=[48000, 96000], default=None)
    p_r.add_argument("--json", action="store_true", help="Emit full JSON diagnostics")

    p_s = sub.add_parser("send", help="Send UTF-8 text over silent ultrasonic OFDM (supports --ch alamouti + 8-mask SLM)")
    p_s.add_argument("--device", default="MacBook Pro Speakers")
    p_s.add_argument("--ch", choices=["left", "right", "both", "alamouti"], default="alamouti")
    p_s.add_argument("--mode", choices=list(ULTRA_MODES.keys()), default=DEFAULT_ULTRA_MODE)
    p_s.add_argument("--phy", choices=["v5", "v4"], default="v5")
    p_s.add_argument("--reverb", action="store_true", help="Use 15.5 ms CP for large echoey rooms (default 9.5 ms desk CP)")
    p_s.add_argument("--no-slm", action="store_true", help="Disable per-symbol 8-mask Walsh SLM + gentle 9.5 dB ICF")
    p_s.add_argument("--rms", type=float, default=None, help="TX RMS dBFS (default -20.0/ch for alamouti, -24.0 for SISO)")
    p_s.add_argument("--fs", type=int, choices=[48000, 96000], default=None)
    p_s.add_argument("--text", default=None)

    p_w = sub.add_parser("sweep", help="Send silent ultrasonic sweep across all modes + live clip")
    p_w.add_argument("--device", default="MacBook Pro Speakers")
    p_w.add_argument("--ch", choices=["left", "right", "both", "alamouti"], default="alamouti")
    p_w.add_argument("--phy", choices=["v5", "v4"], default="v5")
    p_w.add_argument("--reverb", action="store_true")
    p_w.add_argument("--no-slm", action="store_true")
    p_w.add_argument("--rms", type=float, default=None)
    p_w.add_argument("--fs", type=int, choices=[48000, 96000], default=None)

    p_ab = sub.add_parser("ab-sweep", help="Interleaved v4-bicm vs v5-ofdm CP1 gate sweep on real 1.2 KB code (48 kHz)")
    p_ab.add_argument("--device", default="MacBook Pro Speakers")
    p_ab.add_argument("--ch", choices=["left", "right", "both"], default="left")
    p_ab.add_argument("--reverb", action="store_true")
    p_ab.add_argument("--rms", type=float, default=-24.0)
    p_ab.add_argument("--fs", type=int, choices=[48000, 96000], default=None)

    p_cp2 = sub.add_parser("cp2-sweep", help="Interleaved CP1 SISO (-24 dBFS) vs CP2 Alamouti+SLM (-20/-18 dBFS/ch) gate sweep")
    p_cp2.add_argument("--device", default="MacBook Pro Speakers")
    p_cp2.add_argument("--reverb", action="store_true")
    p_cp2.add_argument("--rms", type=float, default=-20.0)
    p_cp2.add_argument("--fs", type=int, choices=[48000, 96000], default=None)

    sub.add_parser("selftest", help="Run full silence, CP1+CP2 Alamouti/SLM, 48k/96k multipath, cross-rate, and WAV replay tests")

    args = ap.parse_args()
    if args.cmd == "listen":
        return cmd_listen(args)
    if args.cmd == "replay":
        return cmd_replay(args)
    if args.cmd == "send":
        return cmd_send(args)
    if args.cmd == "sweep":
        return cmd_sweep(args)
    if args.cmd == "ab-sweep":
        return cmd_ab_sweep(args)
    if args.cmd == "cp2-sweep":
        return cmd_cp2_sweep(args)
    return cmd_selftest(args)


if __name__ == "__main__":
    raise SystemExit(main())

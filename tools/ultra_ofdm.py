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

PHY_VERSION = "v4-bicm"
DF = 23.4375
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
}
MODE_BY_ID: dict[int, UltraMode] = {m.id: m for m in ULTRA_MODES.values()}
DEFAULT_ULTRA_MODE = "16qam-3/4"


def _phy_dims(fs: int) -> tuple[int, int, int, int]:
    """Return (n_fft, n_cp, n_fade, cp_margin): 16.0 ms CP (~5.5 m reverb), 1.2 ms WOLA."""
    n_fft = int(round(fs / DF))
    n_cp = (n_fft * 3) // 8          # 16.0 ms CP (768 @ 48k, 1536 @ 96k)
    n_fade = int(round(fs * 0.0012))  # 1.2 ms raised-cosine WOLA crossfade (<-83 dB <17.5 kHz)
    cp_margin = n_fade + int(round(fs * 0.0005))  # leaves 14.3 ms (~4.9 m) clean forward multipath guard
    return n_fft, n_cp, n_fade, cp_margin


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


def _pilot_vec(sym_idx: int) -> np.ndarray:
    return _prbs_qpsk(N_PILOTS, 0x50494C00 + sym_idx)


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
    # Cap per-bin SNR weight softly at 400 (26 dB) so no single 58 dB carrier overflows Viterbi metrics.
    inv_2var = np.minimum(np.maximum(snr_linear, 0.0), 400.0)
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
    return signal.butter(4, [18000.0 / (fs / 2), 22400.0 / (fs / 2)], btype="bandpass", output="sos")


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


def _ofdm_tx_sym(freq_bins: np.ndarray, n_fft: int, n_cp: int, n_fade: int = 0) -> np.ndarray:
    spec = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
    spec[BINS] = freq_bins
    td = np.fft.irfft(spec, n=n_fft)
    ext_cp = n_cp + n_fade
    return np.concatenate([td[-ext_cp:], td])


def encode_ultra(
    text: str,
    mode_name: str = DEFAULT_ULTRA_MODE,
    fs: int = 48000,
    rms_dbfs: float = -24.0,
) -> tuple[np.ndarray, dict]:
    """Encode UTF-8 text into a silent 19.03-21.47 kHz Soft-BICM ultrasonic OFDM burst."""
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
        "phy": PHY_VERSION,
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
        "wire_kbps": round((len(body) * 8.0) / (pay_s * 1000.0), 2),
        "eff_kbps": round((len(raw) * 8.0) / (pay_s * 1000.0), 2),
        "sha256": hashlib.sha256(raw).hexdigest()[:12],
    }
    return wav, meta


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


def decode_ultra(rx: np.ndarray, fs: int = 48000, c_idx_hint: int | None = None) -> dict:
    """Decode one silent 19.03-21.47 kHz Soft-BICM ultrasonic OFDM burst."""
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
        "phy": PHY_VERSION,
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

    diag.update({
        "ok": True,
        "text": text,
        "codec": sm.CODEC_NAMES.get(codec_id, str(codec_id)),
        "raw_bytes": len(raw),
        "body_bytes": len(body),
        "rs_errs": total_rs_errs,
        "rs_max": max_rs_errs,
        "decode_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "sha256": hashlib.sha256(raw).hexdigest()[:12],
    })
    return diag


class UltraStreamListener:
    """Streaming chunk-by-chunk ultrasonic receiver state machine."""

    def __init__(self, fs: int):
        self.fs = fs
        self.sos = _bandpass_sos(fs)
        self.chirp_ref = _build_chirp(fs)
        self.chirp_analytic = signal.hilbert(self.chirp_ref)
        self.chirp_norm = float(np.linalg.norm(self.chirp_ref)) + 1e-12
        self.n_fft, self.n_cp, _, _ = _phy_dims(fs)
        self.sym_len = self.n_fft + self.n_cp
        self.scan_keep = int(fs * 1.2)
        self.buf = np.empty(0, dtype=np.float32)
        self.locked = False
        self.c_idx = 0
        self.chirp_snr = 0.0
        self.nc = 0.0
        self.target_samples: int | None = None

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
                else:
                    break
            else:
                min_ctl = (
                    self.c_idx
                    + len(self.chirp_ref)
                    + int(round(self.fs * CHIRP_GAP))
                    + (N_TRAIN + 1) * self.sym_len
                    + int(self.fs * 0.04)
                )
                if self.target_samples is None:
                    if len(self.buf) < min_ctl:
                        break
                    bp = signal.sosfiltfilt(self.sos, self.buf.astype(np.float64))
                    try:
                        ctx = _decode_control_and_channel(bp, self.c_idx, self.fs)
                        self.target_samples = ctx["total_end_in_rx"] + int(self.fs * 0.06)
                    except Exception as exc:
                        events.append({
                            "ok": False,
                            "error": f"Control lock failed: {exc}",
                            "chirp_snr": round(self.chirp_snr, 1),
                            "nc": round(self.nc, 3),
                        })
                        drop = min(len(self.buf), self.c_idx + len(self.chirp_ref) + int(self.fs * 0.1))
                        self.buf = self.buf[drop:]
                        self.locked = False
                        self.target_samples = None
                        continue
                if len(self.buf) < self.target_samples:
                    break
                pkt = self.buf[: self.target_samples]
                res = decode_ultra(pkt, fs=self.fs, c_idx_hint=self.c_idx)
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
    if ev.get("ok"):
        aud_s = f" | aud={ev['audible_ratio_db']:+.1f}dB({ev['audible_dbfs']:.1f})" if "audible_ratio_db" in ev else ""
        tm_s = f" | Tm={ev['tau_rms_ms']:.1f}/{ev['t99_ms']:.1f}ms Cwf={ev['c_wf_kbps']:.1f}k" if "t99_ms" in ev else ""
        return (
            f"[{ts}] {tag} | {ev['mode']:>10s} | EVM={ev['evm_db']:5.1f}dB (pil={ev['pilot_evm_db']:5.1f}dB) | "
            f"binSNR={snrs[0]:.0f}/{snrs[1]:.0f}/{snrs[2]:.0f}dB | ppm={ev['ppm']:+5.1f}({ev.get('ppm_resid', 0.0):+.1f}) | "
            f"RS={ev['rs_errs']}(max={ev['rs_max']}/8) | {ev['raw_bytes']}B {ev['codec']} "
            f"({ev['decode_ms']:.0f}ms) sha={ev['sha256']}{tm_s}{aud_s}"
        )
    snr_s = f" | binSNR={snrs[0]:.0f}/{snrs[1]:.0f}/{snrs[2]:.0f}dB" if snrs else ""
    evm_s = f" | EVM={ev['evm_db']}dB pil={ev['pilot_evm_db']}dB" if "evm_db" in ev else ""
    ppm_s = f" | ppm={ev['ppm']:+.1f}" if "ppm" in ev else ""
    aud_s = f" | aud={ev['audible_ratio_db']:+.1f}dB" if "audible_ratio_db" in ev else ""
    tm_s = f" | Tm={ev['tau_rms_ms']:.1f}/{ev['t99_ms']:.1f}ms" if "t99_ms" in ev else ""
    return (
        f"[{ts}] FAIL | {ev.get('mode', '?')}{evm_s}{snr_s}{ppm_s}{tm_s}{aud_s} | "
        f"chirp={ev.get('chirp_snr', 0):.0f} nc={ev.get('nc', 0):.2f} | {ev.get('error')}"
    )


def cmd_listen(args: argparse.Namespace) -> int:
    import sounddevice as sd

    idx, name, fs = pick_device_sr(args.device, is_input=True)
    if args.fs:
        fs = args.fs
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
            f"band {BIN_LO*DF/1000:.2f}-{BIN_HI*DF/1000:.2f} kHz "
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
    idx, name, fs = pick_device_sr(args.device, is_input=False)
    if args.fs:
        fs = args.fs
    text = args.text if args.text is not None else sys.stdin.read()
    wav, meta = encode_ultra(text, mode_name=args.mode, fs=fs, rms_dbfs=args.rms)
    print(
        f"[ultra {PHY_VERSION}] TX [{idx}] {name} ({args.ch}) @ {fs}Hz | {meta['mode']} {meta['band_khz']}kHz | "
        f"{meta['raw_bytes']}B -> {meta['body_bytes']}B ({meta['codec']}, {meta['rs_blocks']} RS, {meta['data_syms']} syms) | "
        f"air={meta['air_s']:.3f}s wire={meta['wire_kbps']:.2f}kbps eff={meta['eff_kbps']:.1f}kbps sha={meta['sha256']}",
        flush=True,
    )
    play_ultra(wav, idx, fs, ch_mode=args.ch)
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    idx, name, fs = pick_device_sr(args.device, is_input=False)
    if args.fs:
        fs = args.fs
    print(
        f"[ultra {PHY_VERSION}] Silent Soft-BICM Ultrasonic Sweep on [{idx}] {name} ({args.ch} tweeter) @ {fs} Hz "
        f"(rms={args.rms:.1f} dBFS)...",
        flush=True,
    )
    # Realistic ~1.2 KB code/prose payload so zstd+dict + multi-block BICM gets a real workout!
    sample = (
        "ULTRA_PING|Soft-BICM v4 ultrasonic test over thin air (19.03-21.47 kHz). "
        "def verify_ultrasonic_link(snr_db: float, mode: str) -> dict:\n"
        "    # Concatenated K=7 punctured Viterbi + per-bin max-log-MAP LLRs + outer RS(255,239)\n"
        "    return {'band_khz': '19.03-21.47', 'silent': True, 'snr_db': snr_db, 'mode': mode}\n"
    ) * 4
    for mode_name in ("qpsk-1/2", "16qam-1/2", "16qam-3/4", "64qam-2/3", "64qam-3/4", "256qam-3/4"):
        wav, meta = encode_ultra(sample, mode_name=mode_name, fs=fs, rms_dbfs=args.rms)
        print(
            f"[SWEEP {mode_name:>10s}] {meta['raw_bytes']}B -> {meta['body_bytes']}B ({meta['codec']}, "
            f"{meta['rs_blocks']} RS, {meta['data_syms']} syms) | air={meta['air_s']:.3f}s "
            f"wire={meta['wire_kbps']:.2f}kbps eff={meta['eff_kbps']:.1f}kbps",
            flush=True,
        )
        play_ultra(wav, idx, fs, ch_mode=args.ch)
        time.sleep(1.0)

    clip = (
        "Silent Ultrasonic Soft-BICM v4 works! "
        "Beamed 19.03-21.47 kHz through thin air straight into Mac B clipboard with zero wires, zero Bluetooth, and zero sound."
    )
    wav, meta = encode_ultra(clip, mode_name="16qam-3/4", fs=fs, rms_dbfs=args.rms)
    print(f"[CLIP 16qam-3/4] {meta['raw_bytes']}B -> {meta['body_bytes']}B ({meta['codec']}) | air={meta['air_s']:.3f}s sha={meta['sha256']}", flush=True)
    play_ultra(wav, idx, fs, ch_mode=args.ch)
    print(f"[ultra {PHY_VERSION}] Sweep complete!", flush=True)
    return 0


def cmd_selftest(_args: argparse.Namespace) -> int:
    rng = np.random.default_rng(20261229)

    # 1. Verify <17.5 kHz audible silence <= -80 dB
    wav_sp, _ = encode_ultra("Spectral purity check v4 Soft-BICM! " * 10, mode_name="64qam-2/3", fs=96000)
    spec = np.abs(np.fft.rfft(wav_sp * np.hanning(len(wav_sp)))) ** 2
    fa = np.fft.rfftfreq(len(wav_sp), 1.0 / 96000)
    ratio_db = 10.0 * np.log10((float(np.sum(spec[fa < 17500])) + 1e-30) / (float(np.sum(spec[(fa >= 19000) & (fa <= 21500)])) + 1e-30))
    print(f"[SILENCE] Audible (<17.5 kHz) leakage = {ratio_db:.1f} dB | peak = {20*math.log10(float(np.max(np.abs(wav_sp)))):.1f} dBFS")
    assert ratio_db < -80.0, f"Excess audible leakage: {ratio_db:.1f} dB"

    # 2. Full streaming selftest at both 48 kHz and 96 kHz across ALL 6 modes + 14ms reverb + -30dB null + 40ppm drift + loud voice!
    for fs in (48000, 96000):
        listener = UltraStreamListener(fs=fs)
        parts = [np.zeros(int(fs * 0.25), dtype=np.float64)]
        expected = []
        for mode_name in ULTRA_MODES:
            msg = f"Soft-BICM v4 fs={fs} mode={mode_name} room+null+40ppm test! " * 10
            wav, meta = encode_ultra(msg, mode_name=mode_name, fs=fs)
            expected.append((mode_name, msg))
            parts.append(wav.astype(np.float64))
            parts.append(np.zeros(int(fs * 0.35), dtype=np.float64))
        full_tx = np.concatenate(parts)
        h_room = np.zeros(int(fs * 0.0145), dtype=np.float64)
        h_room[0] = 0.015
        h_room[int(fs * 0.0005)] = -0.0135  # brutal -21 dB comb null!
        h_room[int(fs * 0.0080)] = 0.0045
        h_room[int(fs * 0.0135)] = -0.0030  # 13.5 ms (4.6m) bedroom reflection!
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
        for (mname, exp_txt), ev in zip(expected, got):
            assert ev["ok"] and ev["text"] == exp_txt, f"fs={fs} {mname} failed: {ev}"
            print(
                f"[SELFTEST {fs//1000}k {mname:>10s}] OK | EVM={ev['evm_db']:5.1f}dB | ppm={ev['ppm']:+5.1f} | "
                f"RS={ev['rs_errs']}(max={ev['rs_max']}/8) | {ev['decode_ms']:4.0f}ms | nc={ev['nc']:.2f}"
            )

    # 3. Cross-sample-rate interoperability check: 48 kHz TX -> 96 kHz RX AND 96 kHz TX -> 48 kHz RX!
    msg_xr = "Cross-rate 48kHz <-> 96kHz ultrasonic interoperability verified!"
    wav48, _ = encode_ultra(msg_xr, mode_name="64qam-2/3", fs=48000)
    rx96 = signal.resample_poly(wav48.astype(np.float64), 2, 1)
    ev96 = decode_ultra(rx96, fs=96000)
    assert ev96["ok"] and ev96["text"] == msg_xr, f"48k->96k failed: {ev96}"
    wav96, _ = encode_ultra(msg_xr, mode_name="64qam-2/3", fs=96000)
    rx48 = signal.resample_poly(wav96.astype(np.float64), 1, 2)
    ev48 = decode_ultra(rx48, fs=48000)
    assert ev48["ok"] and ev48["text"] == msg_xr, f"96k->48k failed: {ev48}"
    print(f"[CROSS-RATE] 48k->96k OK (EVM={ev96['evm_db']}dB, RS={ev96['rs_errs']}) | 96k->48k OK (EVM={ev48['evm_db']}dB, RS={ev48['rs_errs']})")

    # 4. Harsh real-room SNR torture test (simulate Mac B's actual 15 dB / 20 dB EVM + 4 dead null bins!)
    for snr_db, mode_name in [(10.0, "qpsk-1/2"), (14.0, "16qam-1/2"), (17.5, "16qam-3/4"), (20.5, "64qam-2/3")]:
        msg_n = f"Harsh {snr_db}dB room SNR + dead null test on {mode_name}! " * 8
        wav_n, _ = encode_ultra(msg_n, mode_name=mode_name, fs=48000)
        h_bad = np.zeros(int(48000 * 0.012), dtype=np.float64)
        h_bad[0] = 1.0
        h_bad[int(48000 * 0.0005)] = -0.95  # -26 dB notch right inside band!
        h_bad[int(48000 * 0.011)] = 0.25
        sig_n = np.convolve(wav_n.astype(np.float64), h_bad)
        # Compute in-band power and inject white noise to match target per-bin median SNR
        sig_p = float(np.mean(sig_n ** 2))
        # Band occupies 2.44 kHz out of 24 kHz Nyquist (~10x narrower), so total noise power = sig_p * 10 / 10^(snr/10)
        noise_std = math.sqrt((sig_p * (24000.0 / 2437.5)) / (10.0 ** (snr_db / 10.0)))
        rx_n = sig_n + rng.normal(0.0, noise_std, size=len(sig_n))
        ev_n = decode_ultra(rx_n, fs=48000)
        assert ev_n["ok"] and ev_n["text"] == msg_n, f"Harsh {snr_db}dB {mode_name} failed: {ev_n}"
        print(
            f"[TORTURE {snr_db:4.1f}dB {mode_name:>10s}] OK | EVM={ev_n['evm_db']:5.1f}dB | RS={ev_n['rs_errs']}(max={ev_n['rs_max']}/8) "
            f"| Tm={ev_n['tau_rms_ms']:.1f}/{ev_n['t99_ms']:.1f}ms Cwf={ev_n['c_wf_kbps']:.1f}k aud={ev_n['audible_ratio_db']:+.1f}dB"
        )

    # 5. Float32WavWriter + offline replay round-trip check
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "roundtrip.wav"
        msg_rt = "Offline float32 WAV save & replay round-trip check!"
        wav_rt, _ = encode_ultra(msg_rt, mode_name="16qam-3/4", fs=48000)
        with Float32WavWriter(wp, fs=48000, channels=1) as w:
            pad = np.zeros(4800, dtype=np.float32)
            for blk in (pad, wav_rt, pad):
                w.write(blk)
        fs_r, rx_r = read_wav_f32(wp)
        assert fs_r == 48000
        lst = UltraStreamListener(fs=fs_r)
        evs = []
        for off in range(0, len(rx_r), 4800):
            evs.extend(lst.feed(rx_r[off : off + 4800].astype(np.float32)))
        assert len(evs) == 1 and evs[0]["ok"] and evs[0]["text"] == msg_rt, f"WAV replay failed: {evs}"
        print(f"[WAV-REPLAY] OK | {len(rx_r)/fs_r:.2f}s @ {fs_r}Hz | Cwf={evs[0]['c_wf_kbps']:.1f}k Tm={evs[0]['t99_ms']:.1f}ms")

    print("All v4 Soft-BICM ultrasonic selftests PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Silent 19.03-21.47 kHz Soft-BICM Ultrasonic OTA OFDM Modem v4")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_l = sub.add_parser("listen", help="Listen on built-in mic and decode ultrasonic packets into RAM pbcopy")
    p_l.add_argument("--device", default="Microphone")
    p_l.add_argument("--fs", type=int, choices=[48000, 96000], default=None)
    p_l.add_argument("--no-pbcopy", action="store_true")
    p_l.add_argument("--save-wav", default=None, help="Save raw float32 mic capture WAV for offline replay (off by default)")
    p_l.add_argument("--diag-jsonl", default=None, help="Append per-burst JSON diagnostics (bin_snr, IMD, delay spread, Cwf)")

    p_r = sub.add_parser("replay", help="Replay a saved float32 WAV capture offline through the exact v4-bicm decoder")
    p_r.add_argument("wav", help="Path to saved WAV capture")
    p_r.add_argument("--fs", type=int, choices=[48000, 96000], default=None)
    p_r.add_argument("--json", action="store_true", help="Emit full JSON diagnostics")

    p_s = sub.add_parser("send", help="Send UTF-8 text over 19.03-21.47 kHz Soft-BICM ultrasonic OFDM")
    p_s.add_argument("--device", default="MacBook Pro Speakers")
    p_s.add_argument("--ch", choices=["left", "right", "both"], default="left")
    p_s.add_argument("--mode", choices=list(ULTRA_MODES.keys()), default=DEFAULT_ULTRA_MODE)
    p_s.add_argument("--rms", type=float, default=-24.0)
    p_s.add_argument("--fs", type=int, choices=[48000, 96000], default=None)
    p_s.add_argument("--text", default=None)

    p_w = sub.add_parser("sweep", help="Send silent Soft-BICM sweep (qpsk-1/2 .. 256qam-3/4 + live clip)")
    p_w.add_argument("--device", default="MacBook Pro Speakers")
    p_w.add_argument("--ch", choices=["left", "right", "both"], default="left")
    p_w.add_argument("--rms", type=float, default=-24.0)
    p_w.add_argument("--fs", type=int, choices=[48000, 96000], default=None)

    sub.add_parser("selftest", help="Run full silence, 48k/96k multipath, cross-rate, WAV replay, and low-SNR torture tests")

    args = ap.parse_args()
    if args.cmd == "listen":
        return cmd_listen(args)
    if args.cmd == "replay":
        return cmd_replay(args)
    if args.cmd == "send":
        return cmd_send(args)
    if args.cmd == "sweep":
        return cmd_sweep(args)
    return cmd_selftest(args)


if __name__ == "__main__":
    raise SystemExit(main())

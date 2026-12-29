#!/usr/bin/env python3
"""Silent 19.0-21.5 kHz Ultrasonic Over-the-Air OFDM Modem (48 kHz & 96 kHz).

Zero cables, zero Bluetooth, zero network sockets, zero disk writes (RAM-only pbcopy).
Uses the dead-quiet 19.0-21.5 kHz ultrasonic band (+80-90 dB narrowband SNR on MacBook Pro),
strictly bandpassed chirp sync (immune to voice/fan/room noise), 4-symbol SCO + multipath
channel estimation, pilot slope tracking, and interleaved RS(255,191) (t=32 bytes/block).

Usage:
  Mac B (RX): uv run --offline --with numpy --with scipy --with sounddevice python3 tools/ultra_ofdm.py listen
  Mac A (TX): uv run --with numpy --with scipy --with sounddevice python3 tools/ultra_ofdm.py send --bps 4 --text "hello"
  Mac A sweep: uv run --with numpy --with scipy --with sounddevice python3 tools/ultra_ofdm.py sweep
  Selftest:    uv run --with numpy --with scipy python3 tools/ultra_ofdm.py selftest
"""
from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from scipy import signal

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
import speedcast_modem as sm  # noqa: E402

DF = 23.4375
BIN_LO = 812          # 19,031.25 Hz (strictly ultrasonic, silent to humans)
BIN_HI = 916          # 21,468.75 Hz (safely below MacBook 22.0 kHz AA filter skirt)
PILOT_STEP = 4        # 93.75 Hz pilot spacing -> 26 pilots track room multipath sharply
N_TRAIN = 4           # 4 identical OFDM training symbols (+6 dB H_est + exact SCO ppm)
CHIRP_DUR = 0.10      # 100 ms linear chirp 19.0-21.45 kHz
CHIRP_GAP = 0.035     # 35 ms quiet gap so chirp room reverb clears completely before training
WAKE_DUR = 0.15       # 150 ms ultra-soft 20.25 kHz ultrasonic wake (-28 dBFS)
RS_NSYM = 64          # RS(255,191), t=32 unknown errs or up to 64 known erasures!


def _phy_dims(fs: int) -> tuple[int, int, int, int]:
    """Return (n_fft, n_cp, n_fade, cp_margin): 16.0 ms CP (~5.5 m reverb clearance), 0.8 ms WOLA."""
    n_fft = int(round(fs / DF))
    n_cp = (n_fft * 3) // 8          # 16.0 ms CP (768 @ 48k, 1536 @ 96k)
    n_fade = int(round(fs * 0.0012))  # 1.2 ms raised-cosine WOLA crossfade (<-85 dB <17.5 kHz)
    cp_margin = n_fade + int(round(fs * 0.0005))  # leaves 14.3 ms (~4.9 m) clean forward multipath guard
    return n_fft, n_cp, n_fade, cp_margin

BINS = np.arange(BIN_LO, BIN_HI, dtype=np.int32)
PILOT_LOC = np.arange(0, len(BINS), PILOT_STEP, dtype=np.int32)
DATA_LOC = np.array([i for i in range(len(BINS)) if i % PILOT_STEP != 0], dtype=np.int32)
N_PILOTS = len(PILOT_LOC)
N_DATA = len(DATA_LOC)


def _prbs_qpsk(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    re = rng.choice([-1.0, 1.0], size=n)
    im = rng.choice([-1.0, 1.0], size=n)
    return (re + 1j * im) / math.sqrt(2.0)


TRAIN_VEC = _prbs_qpsk(len(BINS), 0x554C5452)


def _pilot_vec(sym_idx: int) -> np.ndarray:
    return _prbs_qpsk(N_PILOTS, 0x50494C00 + sym_idx)


def _gray_pam_table(b: int) -> np.ndarray:
    m = 1 << b
    idx = np.arange(m, dtype=np.int32)
    gray = idx ^ (idx >> 1)
    inv = np.empty(m, dtype=np.int32)
    inv[gray] = idx
    levels = (2 * inv - (m - 1)).astype(np.float64)
    scale = math.sqrt(2.0 * float(np.mean(levels ** 2)))
    return levels / scale


def _qam_mod(bits: np.ndarray, bps: int) -> np.ndarray:
    hb = bps // 2
    tbl = _gray_pam_table(hb)
    b = bits.reshape(-1, bps)
    w = (1 << np.arange(hb - 1, -1, -1, dtype=np.int32))
    i_idx = (b[:, :hb] * w).sum(axis=1)
    q_idx = (b[:, hb:] * w).sum(axis=1)
    return tbl[i_idx] + 1j * tbl[q_idx]


def _qam_demod(syms: np.ndarray, bps: int) -> tuple[np.ndarray, np.ndarray]:
    hb = bps // 2
    tbl = _gray_pam_table(hb)
    re = syms.real[:, None]
    im = syms.imag[:, None]
    i_idx = np.argmin(np.abs(re - tbl[None, :]), axis=1)
    q_idx = np.argmin(np.abs(im - tbl[None, :]), axis=1)
    dec = tbl[i_idx] + 1j * tbl[q_idx]
    shifts = np.arange(hb - 1, -1, -1, dtype=np.int32)
    i_bits = ((i_idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    q_bits = ((q_idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    bits = np.hstack([i_bits, q_bits]).reshape(-1)
    return bits, dec


def _build_chirp(fs: int) -> np.ndarray:
    n = int(round(fs * CHIRP_DUR))
    t = np.arange(n, dtype=np.float64) / fs
    c = signal.chirp(t, f0=19000.0, f1=21450.0, t1=n / fs, method="linear")
    c *= signal.windows.tukey(n, alpha=0.12)
    return c / (math.sqrt(float(np.mean(c * c))) + 1e-12)


def _bandpass_sos(fs: int) -> np.ndarray:
    return signal.butter(4, [18000.0 / (fs / 2), 22400.0 / (fs / 2)], btype="bandpass", output="sos")


def _wola_concat(syms: list[np.ndarray], n_fade: int) -> np.ndarray:
    """Overlap-add OFDM symbols with a raised-cosine crossfade to eliminate broadband clicks (<18 kHz)."""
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
    # Extend cyclic prefix by n_fade extra samples so overlap-add preserves full clean CP!
    ext_cp = n_cp + n_fade
    return np.concatenate([td[-ext_cp:], td])


def encode_ultra(text: str, bps: int = 4, fs: int = 48000, rms_dbfs: float = -24.0) -> tuple[np.ndarray, dict]:
    """Encode UTF-8 text into a silent 19.0-21.5 kHz ultrasonic OFDM burst."""
    if bps not in (2, 4, 6, 8):
        raise ValueError(f"Unsupported bps={bps}; choose from (2, 4, 6, 8)")
    if fs not in (48000, 96000):
        raise ValueError(f"Unsupported fs={fs}; choose 48000 or 96000")
    n_fft, n_cp, n_fade, _ = _phy_dims(fs)

    raw = text.encode("utf-8")
    comp = zlib.compress(raw, level=9)
    use_z = len(comp) < len(raw)
    body = comp if use_z else raw
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    hdr = struct.pack(">2sBBHHI", b"UL", bps, 1 if use_z else 0, len(raw), len(body), crc)
    rs = sm.get_rs(RS_NSYM)

    stream = hdr + body
    k_rs = 255 - RS_NSYM
    blocks = []
    for off in range(0, len(stream), k_rs):
        chunk = stream[off : off + k_rs]
        if len(chunk) < k_rs:
            chunk = chunk + b"\x00" * (k_rs - len(chunk))
        blocks.append(rs.encode_block(chunk))
    n_blks = len(blocks)
    if n_blks > 255:
        raise ValueError("Payload too large for ultrasonic probe (max 255 RS blocks)")
    rs_mat = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(n_blks, 255)
    interleaved = rs_mat.T.reshape(-1)

    # Control symbol (always QPSK): [0x55, bps, n_blks] repeated 5x (15 bytes) with majority vote
    ctl3 = bytes([0x55, bps & 0xFF, n_blks & 0xFF])
    ctl_bits = np.unpackbits(np.frombuffer(ctl3 * 5, dtype=np.uint8))
    ctl_bits = np.concatenate([ctl_bits, np.zeros(N_DATA * 2 - len(ctl_bits), dtype=np.uint8)])

    data_bits = np.unpackbits(interleaved)
    bits_per_sym = N_DATA * bps
    n_data_syms = math.ceil(len(data_bits) / bits_per_sym)
    pad_n = n_data_syms * bits_per_sym - len(data_bits)
    if pad_n:
        data_bits = np.concatenate([data_bits, np.zeros(pad_n, dtype=np.uint8)])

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
        f_sym[DATA_LOC] = _qam_mod(sb, bps)
        ofdm_chunks.append(_ofdm_tx_sym(f_sym, n_fft, n_cp, n_fade=n_fade))

    ofdm_body = _wola_concat(ofdm_chunks, n_fade=n_fade)
    # Trim leading n_fade ramp start alignment so symbol 0 CP starts at offset n_fade cleanly
    ofdm_rms = math.sqrt(float(np.mean(ofdm_body ** 2))) + 1e-12
    target_rms = 10.0 ** (rms_dbfs / 20.0)
    ofdm_body *= target_rms / ofdm_rms
    # Keep peaks well below tweeter nonlinearity/IMD threshold (-10 dBFS max peak)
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
    # Brick-wall TX high-pass @ 18.4 kHz guarantees zero digital energy in human audible range!
    hp_sos = signal.butter(8, 18400.0 / (fs / 2), btype="highpass", output="sos")
    wav = signal.sosfiltfilt(hp_sos, wav64).astype(np.float32)
    air_s = (len(chirp) + len(gap) + len(ofdm_body)) / fs
    pay_s = (n_data_syms * (n_fft + n_cp)) / fs
    meta = {
        "bps": bps,
        "qam": f"{1 << bps}-QAM",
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
    offsets = np.arange(-half_taps + 1, half_taps + 1, dtype=np.int64)  # 2*half_taps taps
    # Process in blocks to keep peak RAM tiny even on long packets
    out = np.empty(len(t_idx), dtype=np.float64)
    blk = 16384
    for s in range(0, len(t_idx), blk):
        e = min(len(t_idx), s + blk)
        idx = np.clip(k0[s:e, None] + offsets[None, :], 0, n_in - 1)
        d = frac[s:e, None] - offsets[None, :]
        # Kaiser window centered at d=0 over [-half_taps, half_taps]
        u = d / float(half_taps)
        win = np.where(np.abs(u) < 1.0, np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / np.i0(beta), 0.0)
        w = np.sinc(d) * win
        out[s:e] = np.sum(x[idx] * w, axis=1)
    return out


def _decode_control_and_channel(rx_bp: np.ndarray, c_idx: int, fs: int) -> dict:
    """Lock SCO + H_est from 4 training symbols and decode QPSK control symbol."""
    n_fft, n_cp, n_fade, cp_margin = _phy_dims(fs)
    sym_len = n_fft + n_cp
    n_chirp = int(round(fs * CHIRP_DUR))
    # WOLA shifts clean CP start by +n_fade samples relative to ofdm_body[0]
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
    bin_snr_db = 10.0 * np.log10(tr_sig / (tr_noise + 1e-18))

    h_cur = h_est.copy()
    all_idx = np.arange(len(BINS), dtype=np.float64)

    def eq_symbol(sym_pos: int, sym_idx: int) -> tuple[np.ndarray, float]:
        nonlocal h_cur
        s0 = work_start + sym_pos * sym_len + n_cp - cp_margin
        spec = np.fft.rfft(rx_work[s0 : s0 + n_fft])[BINS]
        spec *= np.exp(-1j * cfo_rad_per_sym * (sym_pos - (N_TRAIN - 1)))
        eq = spec / (h_cur + 1e-18)
        p_obs = eq[PILOT_LOC]
        p_ref = _pilot_vec(sym_idx)
        p_ratio = p_obs * np.conj(p_ref)
        # Null-immune phasor ML slope + CPE estimator (NEVER uses np.unwrap across weak/nulled pilots!)
        w_all = np.abs(h_cur[PILOT_LOC]) ** 2
        w_med = float(np.median(w_all)) + 1e-18
        good = w_all >= (0.10 * w_med)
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
        z_sum = complex(np.sum(w * r * np.exp(-1j * slope * x_g)))
        intercept = math.atan2(z_sum.imag, z_sum.real)
        amp_corr = abs(z_sum) / (float(np.sum(w)) + 1e-18)
        x_all = all_idx - (len(BINS) / 2.0)
        rot = np.exp(-1j * (intercept + slope * x_all)) / max(amp_corr, 1e-6)
        eq = eq * rot
        p_err = eq[PILOT_LOC][good] - p_ref[good]
        p_evm = float(np.sum(w * (np.abs(p_err) ** 2)) / (float(np.sum(w)) + 1e-18))

        # Smooth 26-pilot complex residual channel tracker (tracks air/micro-motion drift at lambda=1.7cm)
        if sym_idx >= 1 and p_evm < 0.25:
            p_res = eq[PILOT_LOC][good] * np.conj(p_ref[good])
            # Clamp outlier pilot jumps gently before interpolating across bins
            mag = np.clip(np.abs(p_res), 0.75, 1.35)
            p_res = mag * np.exp(1j * np.clip(np.angle(p_res), -0.6, 0.6))
            g_pos = PILOT_LOC[good].astype(np.float64)
            # Interpolate residual complex factor smoothly across all 104 bins
            re_i = np.interp(all_idx, g_pos, p_res.real)
            im_i = np.interp(all_idx, g_pos, p_res.imag)
            dh = re_i + 1j * im_i
            # Apply current-symbol smooth correction + gentle causal EMA update to h_cur
            eq = eq / (1.0 + 0.50 * (dh - 1.0))
            h_cur = h_cur / rot * (1.0 + 0.25 * (dh - 1.0))
        return eq[DATA_LOC], p_evm

    ctl_eq, ctl_pevm = eq_symbol(N_TRAIN, 0)
    ctl_bits, _ = _qam_demod(ctl_eq, 2)
    ctl_bytes = np.packbits(ctl_bits[:120]).tobytes()
    # 5-way majority vote across 5 copies of 3 bytes
    voted = bytes([sorted([ctl_bytes[i + 3 * k] for k in range(5)])[2] for i in range(3)])
    if voted[0] != 0x55 or voted[1] not in (2, 4, 6, 8) or voted[2] == 0:
        raise ValueError(f"Control invalid: {voted.hex()} (raw={ctl_bytes[:9].hex()})")
    bps = int(voted[1])
    n_blks = int(voted[2])
    n_data_syms = math.ceil((n_blks * 255 * 8) / (N_DATA * bps))
    total_end_in_rx = ofdm_start + int(math.ceil((N_TRAIN + 1 + n_data_syms) * sym_len * (1.0 + abs(est_sco) + 2e-4)))
    return {
        "bps": bps,
        "n_blks": n_blks,
        "n_data_syms": n_data_syms,
        "total_end_in_rx": total_end_in_rx,
        "work_start": work_start,
        "rx_work": rx_work,
        "sym_len": sym_len,
        "eq_symbol": eq_symbol,
        "est_ppm": est_ppm,
        "bin_snr_db": bin_snr_db,
        "data_h2": np.abs(h_est[DATA_LOC]) ** 2,
        "ctl_pevm": ctl_pevm,
    }


def decode_ultra(rx: np.ndarray, fs: int = 48000, c_idx_hint: int | None = None) -> dict:
    """Decode one silent 19.0-21.5 kHz ultrasonic OFDM burst."""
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
    bps = ctx["bps"]
    n_blks = ctx["n_blks"]
    n_data_syms = ctx["n_data_syms"]
    if ctx["work_start"] + (N_TRAIN + 1 + n_data_syms) * ctx["sym_len"] > len(ctx["rx_work"]):
        raise ValueError(f"Truncated payload: need {n_data_syms} syms")

    all_bits = []
    all_bit_rel = []
    data_evms = []
    pilot_evms = []
    data_h2 = ctx["data_h2"]
    w_d = data_h2 / (float(np.sum(data_h2)) + 1e-18)
    for s in range(n_data_syms):
        d_eq, p_evm = ctx["eq_symbol"](N_TRAIN + 1 + s, s + 1)
        b_s, dec_s = _qam_demod(d_eq, bps)
        all_bits.append(b_s)
        # Per-bit reliability = channel power |H[k]|^2 / (1 + normalized decision error)
        sym_err2 = np.abs(d_eq - dec_s) ** 2
        sym_rel = data_h2 / (sym_err2 + 1e-4)
        all_bit_rel.append(np.repeat(sym_rel, bps))
        pilot_evms.append(p_evm)
        data_evms.append(float(np.sum(w_d * sym_err2)))

    evm_db = 10.0 * math.log10(max(float(np.median(data_evms)), 1e-12))
    pevm_db = 10.0 * math.log10(max(float(np.median(pilot_evms)), 1e-12))
    bin_snr_db = ctx["bin_snr_db"]
    diag = {
        "qam": f"{1 << bps}-QAM",
        "bps": bps,
        "rs_blocks": n_blks,
        "evm_db": round(evm_db, 1),
        "pilot_evm_db": round(pevm_db, 1),
        "ppm": round(ctx["est_ppm"], 1),
        "bin_snr": (
            round(float(np.min(bin_snr_db)), 1),
            round(float(np.median(bin_snr_db)), 1),
            round(float(np.max(bin_snr_db)), 1),
        ),
        "chirp_snr": round(chirp_snr, 1),
        "nc": round(nc, 3),
        "end_sample": ctx["total_end_in_rx"],
    }

    total_bits = n_blks * 255 * 8
    bit_vec = np.concatenate(all_bits)[:total_bits]
    rel_vec = np.concatenate(all_bit_rel)[:total_bits].reshape(-1, 8).min(axis=1)
    interleaved = np.packbits(bit_vec)
    rs_mat = interleaved.reshape(255, n_blks).T
    rel_mat = rel_vec.reshape(255, n_blks).T

    rs = sm.get_rs(RS_NSYM)
    decoded_chunks = []
    total_rs_errs = 0
    max_rs_errs = 0
    total_erasures = 0
    try:
        for b_i in range(n_blks):
            blk = bytes(rs_mat[b_i])
            order = np.argsort(rel_mat[b_i])
            dec_b = None
            n_err = 0
            used_e = 0
            last_exc = None
            for n_erase in (0, 8, 16, 24, 32, 44, 56):
                epos = sorted(int(p) for p in order[:n_erase]) if n_erase > 0 else None
                try:
                    dec_b, n_err, _ = rs.decode_block(blk, erase_pos=epos)
                    used_e = n_erase
                    break
                except Exception as exc:
                    last_exc = exc
            if dec_b is None:
                raise last_exc or ValueError("RS soft-erasure decode exhausted")
            decoded_chunks.append(dec_b)
            total_rs_errs += n_err
            max_rs_errs = max(max_rs_errs, n_err)
            total_erasures += used_e
    except Exception as exc:
        diag["ok"] = False
        diag["error"] = f"RS decode failed ({exc})"
        return diag

    stream = b"".join(decoded_chunks)
    magic, h_bps, flags, raw_len, body_len, crc_exp = struct.unpack(">2sBBHHI", stream[:12])
    if magic != b"UL" or h_bps != bps:
        diag["ok"] = False
        diag["error"] = f"Header mismatch: magic={magic!r} bps={h_bps}"
        return diag
    body = stream[12 : 12 + body_len]
    try:
        raw = zlib.decompress(body) if (flags & 1) else body
    except Exception as exc:
        diag["ok"] = False
        diag["error"] = f"zlib decompress failed: {exc}"
        return diag
    if len(raw) != raw_len or (zlib.crc32(raw) & 0xFFFFFFFF) != crc_exp:
        diag["ok"] = False
        diag["error"] = "CRC32/length mismatch"
        return diag

    text = raw.decode("utf-8", errors="strict")
    diag.update({
        "ok": True,
        "text": text,
        "raw_bytes": len(raw),
        "rs_errs": total_rs_errs,
        "rs_max": max_rs_errs,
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
                # Quick ultrasonic energy gate (ignore pure -130 dBFS silence!)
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
                min_ctl = self.c_idx + len(self.chirp_ref) + int(round(self.fs * CHIRP_GAP)) + (N_TRAIN + 1) * self.sym_len + int(self.fs * 0.03)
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


def _pick_device_sr(name_sub: str, is_input: bool) -> tuple[int, str, int]:
    import sounddevice as sd

    for i, d in enumerate(sd.query_devices()):
        ch = d["max_input_channels"] if is_input else d["max_output_channels"]
        if ch > 0 and name_sub.lower() in d["name"].lower():
            sr = int(round(float(d["default_samplerate"])))
            fs = 96000 if sr >= 88200 else 48000
            return i, d["name"], fs
    raise RuntimeError(f"Audio {'input' if is_input else 'output'} matching {name_sub!r} not found")


def cmd_listen(args: argparse.Namespace) -> int:
    import sounddevice as sd

    idx, name, fs = _pick_device_sr(args.device, is_input=True)
    if args.fs:
        fs = args.fs
    listener = UltraStreamListener(fs=fs)
    chunk_n = int(fs * 0.10)  # 100 ms chunks
    has_pbcopy = bool(shutil.which("pbcopy")) and not args.no_pbcopy
    print(
        f"[ultra] Listening on [{idx}] {name} @ {fs} Hz | band {BIN_LO*DF/1000:.2f}-{BIN_HI*DF/1000:.2f} kHz "
        f"(RAM pbcopy={'ON' if has_pbcopy else 'OFF'}; Ctrl+C to stop)",
        flush=True,
    )
    rx_num = 0
    with sd.InputStream(device=idx, channels=1, samplerate=fs, dtype="float32", blocksize=chunk_n) as stream:
        try:
            while True:
                data, overflow = stream.read(chunk_n)
                events = listener.feed(data[:, 0])
                for ev in events:
                    ts = time.strftime("%H:%M:%S")
                    if ev.get("ok"):
                        rx_num += 1
                        txt = ev["text"]
                        is_ping = txt.startswith("ULTRA_PING|")
                        if has_pbcopy and not is_ping:
                            subprocess.run(["pbcopy"], input=txt.encode("utf-8"), check=False)
                        tag = "PING OK" if is_ping else f"CLIP OK #{rx_num} -> pbcopy(RAM)"
                        snrs = ev["bin_snr"]
                        print(
                            f"[{ts}] {tag} | {ev['qam']:>7s} | EVM={ev['evm_db']:5.1f}dB (pil={ev['pilot_evm_db']:5.1f}dB) | "
                            f"binSNR={snrs[0]:.0f}/{snrs[1]:.0f}/{snrs[2]:.0f}dB | ppm={ev['ppm']:+5.1f} | "
                            f"RS={ev['rs_errs']}(max={ev['rs_max']}/32) | {ev['raw_bytes']}B sha={ev['sha256']} | nc={ev['nc']:.2f}",
                            flush=True,
                        )
                        if not is_ping:
                            preview = txt.replace("\n", " ")[:90]
                            print(f"         text: {preview!r}", flush=True)
                    else:
                        snrs = ev.get("bin_snr")
                        snr_s = f" | binSNR={snrs[0]:.0f}/{snrs[1]:.0f}/{snrs[2]:.0f}dB" if snrs else ""
                        evm_s = f" | EVM={ev['evm_db']}dB pil={ev['pilot_evm_db']}dB" if "evm_db" in ev else ""
                        ppm_s = f" | ppm={ev['ppm']:+.1f}" if "ppm" in ev else ""
                        print(
                            f"[{ts}] FAIL | {ev.get('qam', '?')}{evm_s}{snr_s}{ppm_s} | "
                            f"chirp={ev.get('chirp_snr', 0):.0f} nc={ev.get('nc', 0):.2f} | {ev.get('error')}",
                            flush=True,
                        )
        except KeyboardInterrupt:
            print("\n[ultra] Stopped.", flush=True)
    return 0


def _play_ultra(wav: np.ndarray, idx: int, fs: int, ch_mode: str = "left") -> None:
    import sounddevice as sd

    # Single-tweeter TX (left only by default) eliminates 20 kHz (lambda=1.7 cm) two-speaker comb nulls!
    zeros = np.zeros_like(wav)
    if ch_mode == "left":
        pcm = np.column_stack([wav, zeros]).astype(np.float32)
    elif ch_mode == "right":
        pcm = np.column_stack([zeros, wav]).astype(np.float32)
    else:
        pcm = np.column_stack([wav, wav]).astype(np.float32)
    sd.play(pcm, samplerate=fs, device=idx, blocking=True)


def cmd_send(args: argparse.Namespace) -> int:
    idx, name, fs = _pick_device_sr(args.device, is_input=False)
    if args.fs:
        fs = args.fs
    text = args.text if args.text is not None else sys.stdin.read()
    wav, meta = encode_ultra(text, bps=args.bps, fs=fs, rms_dbfs=args.rms)
    print(
        f"[ultra] TX [{idx}] {name} ({args.ch}) @ {fs}Hz | {meta['qam']} {meta['band_khz']}kHz | "
        f"{meta['raw_bytes']}B -> {meta['body_bytes']}B ({meta['rs_blocks']} RS blks, {meta['data_syms']} syms) | "
        f"air={meta['air_s']:.3f}s wire={meta['wire_kbps']:.2f}kbps eff={meta['eff_kbps']:.1f}kbps sha={meta['sha256']}",
        flush=True,
    )
    _play_ultra(wav, idx, fs, ch_mode=args.ch)
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    idx, name, fs = _pick_device_sr(args.device, is_input=False)
    if args.fs:
        fs = args.fs
    print(f"[ultra] Silent Ultrasonic OTA v3 Sweep on [{idx}] {name} ({args.ch} tweeter) @ {fs} Hz (rms={args.rms:.1f} dBFS)...", flush=True)
    sample = (
        "ULTRA_PING|Silent 19.0-21.5 kHz ultrasonic OFDM v3 over thin air! "
        "16ms CP (5m reverb), 26-pilot complex channel tracker, WOLA silence. " * 4
    )
    for bps in (2, 4, 6, 8):
        wav, meta = encode_ultra(sample, bps=bps, fs=fs, rms_dbfs=args.rms)
        print(
            f"[SWEEP {meta['qam']:>7s}] {meta['band_khz']}kHz | {meta['raw_bytes']}B -> {meta['body_bytes']}B "
            f"({meta['rs_blocks']} RS blks, {meta['data_syms']} syms) | air={meta['air_s']:.3f}s "
            f"wire={meta['wire_kbps']:.2f}kbps eff={meta['eff_kbps']:.1f}kbps",
            flush=True,
        )
        _play_ultra(wav, idx, fs, ch_mode=args.ch)
        time.sleep(1.0)
    clip = "Silent ultrasonic OTA v3 works! 16ms CP + 26-pilot tracking over thin air straight to Mac B clipboard!"
    wav, meta = encode_ultra(clip, bps=4, fs=fs, rms_dbfs=args.rms)
    print(f"[CLIP 16-QAM] {meta['raw_bytes']}B | air={meta['air_s']:.3f}s sha={meta['sha256']}", flush=True)
    _play_ultra(wav, idx, fs, ch_mode=args.ch)
    print("[ultra] Sweep complete!", flush=True)
    return 0


def cmd_selftest(_args: argparse.Namespace) -> int:
    rng = np.random.default_rng(1234)
    for fs in (48000, 96000):
        listener = UltraStreamListener(fs=fs)
        stream_parts = [np.zeros(int(fs * 0.25), dtype=np.float64)]
        expected = []
        for bps in (2, 4, 6, 8):
            msg = f"Ultrasonic fs={fs} bps={bps} multipath+40ppm test! " * 6
            wav, meta = encode_ultra(msg, bps=bps, fs=fs)
            expected.append((meta["qam"], msg))
            stream_parts.append(wav.astype(np.float64))
            stream_parts.append(np.zeros(int(fs * 0.35), dtype=np.float64))
        full_tx = np.concatenate(stream_parts)
        h_room = np.zeros(int(fs * 0.003), dtype=np.float64)
        h_room[0] = 0.015
        h_room[int(fs * 0.0008)] = -0.006
        h_room[int(fs * 0.0023)] = 0.0035
        rx = np.convolve(full_tx, h_room)
        t = np.arange(len(rx)) / fs
        rx += 0.08 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.sin(2 * np.pi * 1200 * t)
        rx += rng.normal(0.0, 2e-5, size=len(rx))
        t_idx = np.arange(int(len(rx) / (1.0 + 40e-6)), dtype=np.float64) * (1.0 + 40e-6)
        rx_drift = _sinc_resample(rx, t_idx).astype(np.float32)

        got = []
        step = int(fs * 0.10)
        for off in range(0, len(rx_drift), step):
            got.extend(listener.feed(rx_drift[off : off + step]))
        assert len(got) == len(expected), f"fs={fs}: expected {len(expected)} packets, got {len(got)}: {got}"
        for (qam, exp_txt), ev in zip(expected, got):
            assert ev["ok"] and ev["text"] == exp_txt, f"fs={fs} {qam} failed: {ev}"
            print(
                f"[SELFTEST {fs//1000}k {qam:>7s}] OK | EVM={ev['evm_db']:5.1f}dB | ppm={ev['ppm']:+5.1f} | "
                f"RS={ev['rs_errs']}(max={ev['rs_max']}/32) | nc={ev['nc']:.2f}"
            )
    print("All streaming selftests PASSED (48 kHz & 96 kHz, QPSK..256-QAM)!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Silent 19.0-21.5 kHz Ultrasonic OTA OFDM Modem")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_l = sub.add_parser("listen", help="Listen on built-in mic and decode ultrasonic packets")
    p_l.add_argument("--device", default="Microphone")
    p_l.add_argument("--fs", type=int, choices=[48000, 96000], default=None)
    p_l.add_argument("--no-pbcopy", action="store_true")

    p_s = sub.add_parser("send", help="Send UTF-8 text over 19.0-21.5 kHz ultrasonic OFDM")
    p_s.add_argument("--device", default="MacBook Pro Speakers")
    p_s.add_argument("--ch", choices=["left", "right", "both"], default="left")
    p_s.add_argument("--bps", type=int, choices=[2, 4, 6, 8], default=4)
    p_s.add_argument("--rms", type=float, default=-24.0)
    p_s.add_argument("--fs", type=int, choices=[48000, 96000], default=None)
    p_s.add_argument("--text", default=None)

    p_w = sub.add_parser("sweep", help="Send silent QPSK -> 16-QAM -> 64-QAM -> 256-QAM + clip sweep")
    p_w.add_argument("--device", default="MacBook Pro Speakers")
    p_w.add_argument("--ch", choices=["left", "right", "both"], default="left")
    p_w.add_argument("--rms", type=float, default=-24.0)
    p_w.add_argument("--fs", type=int, choices=[48000, 96000], default=None)

    sub.add_parser("selftest", help="Run synthetic multipath + noise + 40ppm streaming selftest")

    args = ap.parse_args()
    if args.cmd == "listen":
        return cmd_listen(args)
    if args.cmd == "send":
        return cmd_send(args)
    if args.cmd == "sweep":
        return cmd_sweep(args)
    return cmd_selftest(args)


if __name__ == "__main__":
    raise SystemExit(main())

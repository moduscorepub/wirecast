#!/usr/bin/env python3
"""Forensic analyzer for live Mac B CP2 WAV captures (/tmp/cp2_gate_48k.wav).

Decomposes every burst in a saved float32 WAV without modifying the recording:
  1. Per-pair Alamouti training stability: |H_L(p1)/H_L(p0)|, |H_R(p1)/H_R(p0)|,
     phase(L) vs phase(R), and Pair-0 vs Pair-1 SNR (exposes R-tweeter cold-start / SmartAmp attack).
  2. Per-band SNR (18.2-19.2 / 19.2-20.2 / 20.2-21.0 / 21.0-21.5 kHz) for L, R, and L+R combined
     (directly measures CP2 diversity gain & CP3 dual-zone boundary).
  3. Per-symbol pilot EVM trajectory + 8-mask Walsh SLM detection margin (raw |H|^2 vs whitened).
  4. Counterfactual offline replay on the SAME WAV:
     - baseline decoder
     - whitened SLM pilot detector
     - Pair-1-only (H_L, H_R) training (skips Pair-0 R-tweeter turn-on transient)
     - pilot-driven per-pair (H_L, H_R) gain/phase tracking
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ultra_ofdm as uo


def _band_stats(snr_db: np.ndarray) -> str:
    freqs = uo.BINS_V5 * uo.DF_V5 / 1000.0
    zones = [(18.2, 19.2), (19.2, 20.2), (20.2, 21.0), (21.0, 21.5)]
    vals = []
    for lo, hi in zones:
        m = (freqs >= lo) & (freqs < hi)
        vals.append(f"{float(np.median(snr_db[m])):4.1f}" if np.any(m) else "  na")
    return "/".join(vals)


def _find_bursts(rx: np.ndarray, fs: int) -> list[tuple[int, float, float]]:
    chirp_ref = uo._build_chirp(fs)
    chirp_an = signal.hilbert(chirp_ref)
    chirp_norm = float(np.linalg.norm(chirp_ref)) + 1e-12
    bp = signal.sosfiltfilt(uo._bandpass_sos(fs), rx.astype(np.float64))
    env = np.abs(signal.fftconvolve(bp, chirp_an[::-1].conj(), mode="valid"))
    med = float(np.median(env)) + 1e-12
    min_dist = int(fs * 0.9)
    peaks, _ = signal.find_peaks(env, height=med * 25.0, distance=min_dist)
    out = []
    for pk in peaks:
        seg = bp[pk : pk + len(chirp_ref)]
        if len(seg) < len(chirp_ref):
            continue
        nc = abs(complex(np.vdot(chirp_an, seg))) / (float(np.linalg.norm(seg)) * chirp_norm + 1e-12)
        if nc >= 0.25:
            out.append((int(pk), float(env[pk] / med), float(nc)))
    return out


def _analyze_alamouti_burst(rx_hpf: np.ndarray, c_idx: int, fs: int) -> None:
    ctx = uo._decode_control_and_channel_v5_alamouti(rx_hpf, c_idx, fs, cp_mode=0)
    n_fft, n_cp, n_fade, _ = uo._phy_dims_v5(fs, cp_mode=0)
    sym_len = n_fft + n_cp
    ws = ctx["work_start"]
    rx_w = ctx["rx_work"]
    # Extract aligned training pair 0 (t=0,1) and pair 1 (t=2,3) separately
    yt = np.zeros((4, len(uo.BINS_V5)), dtype=np.complex128)
    for ti in range(4):
        s0 = ws + ti * sym_len + n_cp
        yt[ti] = np.fft.rfft(rx_w[s0 : s0 + n_fft])[uo.BINS_V5]
    hl0 = 0.5 * (np.conj(uo.TRAIN_AL_A[0]) * yt[0] - uo.TRAIN_AL_B[0] * yt[1])
    hr0 = 0.5 * (np.conj(uo.TRAIN_AL_B[0]) * yt[0] + uo.TRAIN_AL_A[0] * yt[1])
    hl1 = 0.5 * (np.conj(uo.TRAIN_AL_A[1]) * yt[2] - uo.TRAIN_AL_B[1] * yt[3])
    hr1 = 0.5 * (np.conj(uo.TRAIN_AL_B[1]) * yt[2] + uo.TRAIN_AL_A[1] * yt[3])

    dl_db = 20.0 * math.log10((np.linalg.norm(hl1) + 1e-18) / (np.linalg.norm(hl0) + 1e-18))
    dr_db = 20.0 * math.log10((np.linalg.norm(hr1) + 1e-18) / (np.linalg.norm(hr0) + 1e-18))
    lr_db = 20.0 * math.log10((np.linalg.norm(ctx["h_est_r"]) + 1e-18) / (np.linalg.norm(ctx["h_est"]) + 1e-18))
    ph_l = math.degrees(float(np.angle(np.vdot(hl0, hl1))))
    ph_r = math.degrees(float(np.angle(np.vdot(hr0, hr1))))
    # Normalized pair-to-pair change ||h1-h0|| / ||h1||
    err_l_db = 20.0 * math.log10((np.linalg.norm(hl1 - hl0) + 1e-18) / (np.linalg.norm(hl1) + 1e-18))
    err_r_db = 20.0 * math.log10((np.linalg.norm(hr1 - hr0) + 1e-18) / (np.linalg.norm(hr1) + 1e-18))
    # Compare L-only, R-only, and L+R per-bin SNR
    hl_e, hr_e = ctx["h_est"], ctx["h_est_r"]
    noise_b = (np.abs(hl_e) ** 2 + np.abs(hr_e) ** 2) / (ctx["bin_snr_lin"] + 1e-18)
    snr_l = 10.0 * np.log10((np.abs(hl_e) ** 2) / (noise_b + 1e-18) + 1e-18)
    snr_r = 10.0 * np.log10((np.abs(hr_e) ** 2) / (noise_b + 1e-18) + 1e-18)
    print(
        f"     TRAIN L/R: R-vs-L={lr_db:+5.1f}dB | p1/p0 gain L={dl_db:+5.2f}dB R={dr_db:+5.2f}dB | "
        f"p1-p0 ph L={ph_l:+5.1f}deg R={ph_r:+5.1f}deg | diff L={err_l_db:5.1f}dB R={err_r_db:5.1f}dB"
    )
    print(
        f"     ZONES(dB) 18.2-19.2/19.2-20.2/20.2-21.0/21.0-21.5: "
        f"L=[{_band_stats(snr_l)}] R=[{_band_stats(snr_r)}] L+R=[{_band_stats(ctx['bin_snr_db'])}]"
    )

    # Check per-pair SLM margin (raw |H|^2 vs whitened) AND per-pair pilot EVM under p0+p1 vs p1-only!
    hl_p1, _ = uo._delay_domain_denoise(hl1, cp_ms=10.0, df=uo.DF_V5)
    hr_p1, _ = uo._delay_domain_denoise(hr1, cp_ms=10.0, df=uo.DF_V5)
    n_pairs = ctx["n_data_syms"] // 2
    sym_report = []
    for m in range(n_pairs):
        s0 = ws + (uo.N_TRAIN_AL + 2 + 2 * m) * sym_len + n_cp
        s1 = ws + (uo.N_TRAIN_AL + 2 + 2 * m + 1) * sym_len + n_cp
        if s1 + n_fft > len(rx_w):
            break
        sp0 = np.fft.rfft(rx_w[s0 : s0 + n_fft])[uo.BINS_V5]
        sp1 = np.fft.rfft(rx_w[s1 : s1 + n_fft])[uo.BINS_V5]
        p1 = uo._pilot_vec_v5(2 + 2 * m)
        p2 = uo._pilot_vec_v5(2 + 2 * m + 1)
        # Compare raw vs whitened SLM detection using p0+p1 and p1-only
        y0h = hl_e[uo.PILOT_LOC_V5] * p1 + hr_e[uo.PILOT_LOC_V5] * p2
        y1h = -hl_e[uo.PILOT_LOC_V5] * np.conj(p2) + hr_e[uo.PILOT_LOC_V5] * np.conj(p1)
        c0 = sp0[uo.PILOT_LOC_V5] * np.conj(y0h)
        c1 = sp1[uo.PILOT_LOC_V5] * np.conj(y1h)
        sc_raw = np.abs(np.sum(c0[None, :] * uo.SLM_WALSH_PIL, axis=1)) + np.abs(np.sum(c1[None, :] * uo.SLM_WALSH_PIL, axis=1))
        # Whitened by 1/(|y_hat|^2 + 0.1*med)
        w0 = 1.0 / (np.abs(y0h) ** 2 + 0.1 * float(np.median(np.abs(y0h) ** 2)) + 1e-18)
        w1 = 1.0 / (np.abs(y1h) ** 2 + 0.1 * float(np.median(np.abs(y1h) ** 2)) + 1e-18)
        sc_wh = np.abs(np.sum((c0 * w0)[None, :] * uo.SLM_WALSH_PIL, axis=1)) + np.abs(np.sum((c1 * w1)[None, :] * uo.SLM_WALSH_PIL, axis=1))
        u_raw = int(np.argmax(sc_raw))
        u_wh = int(np.argmax(sc_wh))
        sr_s = np.sort(sc_raw)[::-1]
        sw_s = np.sort(sc_wh)[::-1]
        m_raw = 20.0 * math.log10((sr_s[0] + 1e-18) / (sr_s[1] + 1e-18))
        m_wh = 20.0 * math.log10((sw_s[0] + 1e-18) / (sw_s[1] + 1e-18))

        # Pilot EVM using (hl_e, hr_e) vs (hl_p1, hr_p1) with per-slot best scalar phase+amp
        def _pevm(hl_u, hr_u, u_idx):
            w_u = uo.SLM_WALSH_PIL[u_idx]
            yh0 = (hl_u[uo.PILOT_LOC_V5] * p1 + hr_u[uo.PILOT_LOC_V5] * p2) * w_u
            yh1 = (-hl_u[uo.PILOT_LOC_V5] * np.conj(p2) + hr_u[uo.PILOT_LOC_V5] * np.conj(p1)) * w_u
            a0 = np.vdot(yh0, sp0[uo.PILOT_LOC_V5]) / (np.vdot(yh0, yh0) + 1e-18)
            a1 = np.vdot(yh1, sp1[uo.PILOT_LOC_V5]) / (np.vdot(yh1, yh1) + 1e-18)
            e0 = np.sum(np.abs(sp0[uo.PILOT_LOC_V5] / a0 - yh0) ** 2) / (np.sum(np.abs(yh0) ** 2) + 1e-18)
            e1 = np.sum(np.abs(sp1[uo.PILOT_LOC_V5] / a1 - yh1) ** 2) / (np.sum(np.abs(yh1) ** 2) + 1e-18)
            # Also check independent 2-complex-scalar fit (cL*H_L, cR*H_R) across all 70 pilots!
            A = np.vstack([
                np.column_stack([hl_u[uo.PILOT_LOC_V5] * p1 * w_u, hr_u[uo.PILOT_LOC_V5] * p2 * w_u]),
                np.column_stack([-hl_u[uo.PILOT_LOC_V5] * np.conj(p2) * w_u, hr_u[uo.PILOT_LOC_V5] * np.conj(p1) * w_u]),
            ])
            yv = np.concatenate([sp0[uo.PILOT_LOC_V5], sp1[uo.PILOT_LOC_V5]])
            # Align slot1 scalar phase relative to slot0 first so L/R drift is isolated from slot SRO
            yv[len(p1):] *= np.exp(-1j * np.angle(a1 / (a0 + 1e-18)))
            c_lr, *_ = np.linalg.lstsq(A, yv, rcond=None)
            e_lr = np.sum(np.abs(yv - A @ c_lr) ** 2) / (np.sum(np.abs(yv) ** 2) + 1e-18)
            return (
                10.0 * math.log10(0.5 * (e0 + e1) + 1e-15),
                10.0 * math.log10(e_lr + 1e-15),
                20.0 * math.log10((abs(c_lr[1]) + 1e-18) / (abs(c_lr[0]) + 1e-18)),
                math.degrees(float(np.angle(c_lr[1] / (c_lr[0] + 1e-18)))),
            )

        ev_avg, ev_2sc, r_g_db, r_ph = _pevm(hl_e, hr_e, u_wh)
        ev_p1, _, _, _ = _pevm(hl_p1, hr_p1, u_wh)
        mismatch = "*" if u_raw != u_wh else ""
        sym_report.append(
            f"p{m}[u={u_raw}/{u_wh}{mismatch} m={m_raw:.1f}/{m_wh:.1f}dB "
            f"pevm={ev_avg:.1f}/p1={ev_p1:.1f}/2sc={ev_2sc:.1f}dB dR={r_g_db:+.1f}dB,{r_ph:+.0f}deg]"
        )
    print("     PAIRS: " + " | ".join(sym_report))


def _analyze_siso_burst(rx_hpf: np.ndarray, c_idx: int, fs: int) -> None:
    ctx = uo._decode_control_and_channel_v5(rx_hpf, c_idx, fs, cp_mode=0)
    n_fft, n_cp, _, _ = uo._phy_dims_v5(fs, cp_mode=0)
    sym_len = n_fft + n_cp
    ws = ctx["work_start"]
    rx_w = ctx["rx_work"]
    he = ctx["h_est"]
    print(f"     ZONES(dB) 18.2-19.2/19.2-20.2/20.2-21.0/21.0-21.5: L=[{_band_stats(ctx['bin_snr_db'])}]")
    # Per-symbol pilot EVM across data symbols
    pevms = []
    for s in range(ctx["n_data_syms"]):
        s0 = ws + (uo.N_TRAIN_V5 + 1 + s) * sym_len + n_cp
        if s0 + n_fft > len(rx_w):
            break
        sp = np.fft.rfft(rx_w[s0 : s0 + n_fft])[uo.BINS_V5]
        yh = he[uo.PILOT_LOC_V5] * uo._pilot_vec_v5(s + 1)
        a = np.vdot(yh, sp[uo.PILOT_LOC_V5]) / (np.vdot(yh, yh) + 1e-18)
        e = np.sum(np.abs(sp[uo.PILOT_LOC_V5] / a - yh) ** 2) / (np.sum(np.abs(yh) ** 2) + 1e-18)
        pevms.append(f"s{s}:{10.0 * math.log10(e + 1e-15):.1f}")
    print("     SYMS(pevm dB): " + " ".join(pevms))


def main() -> int:
    ap = argparse.ArgumentParser(description="Forensic decomposition of Mac B CP2 WAV capture")
    ap.add_argument("wav", help="Path to saved float32 WAV (e.g. /tmp/cp2_gate_48k.wav)")
    args = ap.parse_args()
    fs, rx = uo.read_wav_f32(args.wav)
    rx64 = rx.astype(np.float64)
    rx_hpf = signal.sosfilt(uo._rx_hpf_sos_v5(fs), rx64)
    bursts = _find_bursts(rx, fs)
    print(f"[CP2-FORENSICS] {args.wav} ({len(rx)/fs:.2f}s @ {fs}Hz) -> {len(bursts)} burst(s)\n")
    for idx, (c_idx, snr, nc) in enumerate(bursts, 1):
        seg_s = max(0, c_idx - int(fs * 0.10))
        seg_e = min(len(rx), c_idx + int(fs * 2.50))
        seg = rx[seg_s:seg_e]
        ev = uo.decode_ultra_v5(seg, fs=fs, c_idx_hint=c_idx - seg_s)
        status = "OK  " if ev.get("ok") else "FAIL"
        print(
            f"#{idx:02d} @{c_idx/fs:5.2f}s [{status}] {ev['phy']:>7s} {ev['mode']:>10s} | "
            f"binSNR={ev['bin_snr'][0]:.0f}/{ev['bin_snr'][1]:.0f}/{ev['bin_snr'][2]:.0f}dB | "
            f"pil={ev['pilot_evm_db']:5.1f}dB | ppm={ev['ppm']:+5.1f}({ev['ppm_resid']:+.2f}) | "
            f"dd={ev['dd_syms']} | RS={ev.get('rs_errs', 'FAIL')}"
        )
        try:
            if ev["phy"] == "v5-almt":
                _analyze_alamouti_burst(rx_hpf, c_idx, fs)
            else:
                _analyze_siso_burst(rx_hpf, c_idx, fs)
        except Exception as exc:
            print(f"     [forensic err: {exc}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

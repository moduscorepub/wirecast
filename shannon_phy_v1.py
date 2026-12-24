#!/usr/bin/env python3
"""shannon_phy_v1.py — v1.1a+ Shannon-Limit PHY Engine for Wirecast/Speedcast.

Modules (importable directly into speedcast_modem.py):
  1. PasLdpcV1                : Quad-slot C99 4M / 16M / 64M / 256M-QAM (16384-PAM, Z=1024, R=13/14)
                                + FP64-inner Exact Log-MAP + Exact phi(x) Sum-Product BP + 2-pass BICM-ID
  2. CodewordErasureOuterCode : ~1.5-2% GF(2^8) Cauchy MDS codeword-level erasure code (replaces RS(255,239))
  3. fit_mmse_teq             : 32-tap RX MSSNR Time-Domain Equalizer (shortens causal tail for CP=16)
  4. volterra_4x_data_aided_nlc : Pass-2 full-band 4x anti-aliased Volterra + cross-memory NLC
  5. SF1 Sub-Symbol Warp DSP  : true_peak_4x + Orthogonal AIC Guard-Well + Brickwall 22.5 kHz Clock Pilot
                                + Pass-2 187.5 Hz Joint L+R 257-tap Matched-Filter Warp
  6. Overdrive Sweep CLI      : Full-Nyquist (bins 4..496) -18..-6 dBFS live hardware ceiling probe (w/ 4x true peak & h256)

CLI Usage:
  Run full v1.1a+ kill-test + Shannon gap audit:
    uv run --with numpy --with scipy python3 shannon_phy_v1.py selftest

  Generate live -18..-6 dBFS overdrive sweep WAV (48/96/192 kHz):
    uv run --with numpy --with scipy python3 shannon_phy_v1.py sweep-gen -o sweep_48k.wav --fs 48000

  Analyze captured overdrive sweep WAV -> auto-emit pas-shannon / pas-256m JSON:
    uv run --with numpy --with scipy python3 shannon_phy_v1.py sweep-analyze sweep_rx.wav --fs 48000 --save-json cal_shannon.json
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import wave
import zlib
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import fft as spfft, interpolate, linalg, signal

# =============================================================================
# 1. C99 v1.0 Shared Library Loader & Irregular Z=768 Protograph Builder
# =============================================================================

_MB = 8
_SLOT_SPECS = {
    "4m":   {"slot": 0, "kb": 80,  "z": 384,  "amp_bits": 10, "lsb_bits": 5, "buckets": 32,  "seed": 20260401, "irreg": False, "bit_plane": False},
    "16m":  {"slot": 1, "kb": 88,  "z": 384,  "amp_bits": 11, "lsb_bits": 5, "buckets": 64,  "seed": 20260416, "irreg": False, "bit_plane": False},
    "64m":  {"slot": 2, "kb": 96,  "z": 768,  "amp_bits": 12, "lsb_bits": 5, "buckets": 128, "seed": 20260640, "irreg": True,  "bit_plane": True},
    "256m": {"slot": 3, "kb": 104, "z": 1024, "amp_bits": 13, "lsb_bits": 8, "buckets": 32,  "seed": 20262560, "irreg": True,  "bit_plane": True},
}

_LIB_V1: Optional[ctypes.CDLL] = None


def build_qc_base_matrix(kb: int, z_lift: int, seed: int, irregular: bool = False) -> np.ndarray:
    """Deterministic girth >= 6 QC-LDPC base matrix (8 x kb).
    When irregular=True (64M-QAM Slot 2, KB=96, Z=768): builds BitPlane-Reg3 (12 bit-planes x 8 cols,
    each bit-plane group balanced to EXACTLY 3 edges/check-row -> dc=38.5, zero modulo-12 clustering,
    zero wt-2 data columns -> -0.17 dB tighter Shannon cliff & <15 ms/CW decode)."""
    rng = np.random.default_rng(seed)
    H = np.full((_MB, kb), -1, dtype=np.int32)
    used_diffs = {(r1, r2): set() for r1 in range(_MB) for r2 in range(r1 + 1, _MB)}
    used_diffs[(0, 4)].add(1 % z_lift)
    used_diffs[(4, 7)].add((-1) % z_lift)
    used_diffs[(0, 7)].add(0)
    for r in range(_MB - 1):
        used_diffs[(r, r + 1)].add(0)

    if irregular and kb % _MB == 0 and kb >= 80:
        # Generalized BitPlane-Reg3: (kb // 8) bit-plane groups x 8 cols each; each group has exact row weight 3
        # (12x8 for 64M-QAM Slot 2, 13x8 for 256M-QAM Slot 3; zero noisy-LSB clustering, girth >= 6)
        n_bp = kb // _MB
        groups = [(list(range(bp * _MB, (bp + 1) * _MB)), [3] * _MB) for bp in range(n_bp)]
    else:
        groups = [(list(range(kb)), [4] * 16 + [3] * (kb - 16))]

    for cols, col_wts in groups:
        tot_edges = sum(col_wts)
        base_rw = tot_edges // _MB
        rem_rw = tot_edges % _MB
        row_rem = np.array([base_rw + (1 if r < rem_rw else 0) for r in range(_MB)], dtype=np.int32)

        for c, wt in zip(cols, col_wts):
            order = np.lexsort((rng.random(_MB), -row_rem))
            rows = sorted(int(r) for r in order[:wt])
            for r in rows:
                row_rem[r] -= 1
            for _ in range(1000):
                shifts = [int(rng.integers(0, z_lift)) for _ in range(wt)]
                conflict = False
                for i in range(wt):
                    for j in range(i + 1, wt):
                        if (shifts[i] - shifts[j]) % z_lift in used_diffs[(rows[i], rows[j])]:
                            conflict = True
                            break
                    if conflict:
                        break
                if not conflict:
                    for i, r in enumerate(rows):
                        H[r, c] = shifts[i]
                    for i in range(wt):
                        for j in range(i + 1, wt):
                            used_diffs[(rows[i], rows[j])].add((shifts[i] - shifts[j]) % z_lift)
                    break
            else:
                raise RuntimeError(f"Girth-6 QC placement failed at col={c}, kb={kb}, Z={z_lift}")
    return H


def load_pas_v1_lib() -> ctypes.CDLL:
    global _LIB_V1
    if _LIB_V1 is not None:
        return _LIB_V1

    here = Path(__file__).resolve().parent
    src = here / "pas_ldpc.c"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}; place pas_ldpc.c v1.0 alongside shannon_phy_v1.py")

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    local_lib = here / f"libpas_ldpc{ext}"
    tmp_lib = Path("/tmp") / f"speedcast_pas_ldpc_v1_{src_hash}{ext}"
    lib_path = local_lib if os.access(here, os.W_OK) else tmp_lib

    need_build = (not lib_path.exists()) or (src.stat().st_mtime > lib_path.stat().st_mtime)
    if need_build:
        cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("No C compiler (clang/cc/gcc) found")
        flags = [cc, "-O3", "-Wall", "-Wextra", "-Werror", "-fno-math-errno", "-fno-trapping-math", "-shared", "-fPIC"]
        if sys.platform == "darwin":
            flags.append("-mcpu=native")
        out_tmp = lib_path.with_suffix(f".{os.getpid()}.tmp{ext}")
        subprocess.run(flags + [str(src), "-o", str(out_tmp), "-lm", "-lpthread"], check=True)
        os.replace(out_tmp, lib_path)

    lib = ctypes.CDLL(str(lib_path))
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f32p = ctypes.POINTER(ctypes.c_float)

    lib.ldpc_init_slot_z.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32p]
    lib.ldpc_init_slot_z.restype = ctypes.c_int32
    lib.ldpc_encode_slot.argtypes = [ctypes.c_int32, c_u8p, c_u8p]
    lib.ldpc_syndrome_weight_slot.argtypes = [ctypes.c_int32, c_u8p]
    lib.ldpc_syndrome_weight_slot.restype = ctypes.c_int32
    lib.ldpc_get_post_slot.argtypes = [ctypes.c_int32, c_f32p]
    lib.ldpc_get_post_slot.restype = ctypes.c_int32
    lib.ldpc_decode_nms_slot.argtypes = [ctypes.c_int32, c_f32p, c_u8p, ctypes.c_int32, ctypes.c_float]
    lib.ldpc_decode_nms_slot.restype = ctypes.c_int32
    lib.ldpc_decode_sp_slot.argtypes = [ctypes.c_int32, c_f32p, c_u8p, ctypes.c_int32, ctypes.c_float]
    lib.ldpc_decode_sp_slot.restype = ctypes.c_int32
    lib.ldpc_decode_nms_batch_slot.argtypes = [
        ctypes.c_int32, ctypes.c_int32, c_f32p, c_u8p, c_i32p, c_u8p,
        ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
    ]
    lib.ldpc_decode_nms_batch_slot.restype = ctypes.c_int32
    lib.ldpc_decode_sp_batch_slot.argtypes = [
        ctypes.c_int32, ctypes.c_int32, c_f32p, c_u8p, c_f32p, c_i32p, c_u8p,
        ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
    ]
    lib.ldpc_decode_sp_batch_slot.restype = ctypes.c_int32
    lib.ldpc_decode_sp_bicm_batch_slot.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p, c_u8p, c_f32p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        c_u8p, ctypes.c_int32,
        c_u8p, c_i32p, c_f32p,
    ]
    lib.ldpc_decode_sp_bicm_batch_slot.restype = ctypes.c_int32
    lib.ccdm_encode.argtypes = [c_u8p, ctypes.c_int32, c_i32p, ctypes.c_int32, ctypes.c_int32, c_u8p]
    lib.ccdm_decode.argtypes = [c_u8p, ctypes.c_int32, c_i32p, ctypes.c_int32, c_u8p, ctypes.c_int32]
    lib.ccdm_decode.restype = ctypes.c_int32
    lib.pam_demap_logmap_bicm.argtypes = [
        c_f32p, c_f32p, c_f32p, c_u8p, c_f32p, c_f32p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_f32p,
    ]
    lib.pam_demap_logmap_bicm_lsb.argtypes = [
        c_f32p, c_f32p, c_f32p, c_u8p, c_f32p, c_f32p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_f32p,
    ]
    lib.pam_hard_slice_generic.argtypes = [
        c_f32p, c_f32p, c_u8p, c_f32p, ctypes.c_int32, ctypes.c_int32, c_f32p,
    ]
    lib.pam_hard_slice_generic_lsb.argtypes = [
        c_f32p, c_f32p, c_u8p, c_f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_f32p,
    ]

    for mode, sp in _SLOT_SPECS.items():
        H = np.ascontiguousarray(
            build_qc_base_matrix(sp["kb"], sp["z"], sp["seed"], irregular=sp["irreg"]), dtype=np.int32
        )
        rc = int(lib.ldpc_init_slot_z(sp["slot"], sp["kb"], sp["z"], H.ctypes.data_as(c_i32p)))
        if rc != 0:
            raise RuntimeError(f"ldpc_init_slot_z failed for {mode} (rc={rc})")

    _LIB_V1 = lib
    return lib


def _design_pas_band_v1(n_syms: int, target_h_msb: float, n_buckets: int, lsb_bits: int = 5) -> dict:
    bkt_span = 1 << lsb_bits
    msb_bits = int(round(math.log2(n_buckets)))
    e2_b = np.array(
        [np.mean((2 * np.arange(bkt_span * b, bkt_span * (b + 1)) + 1) ** 2) for b in range(n_buckets)],
        dtype=np.float64,
    )

    # nu=0 exact uniform bypass when target_h_msb >= msb_bits (zero CCDM type-class rate loss!)
    if target_h_msb >= float(msb_bits) - 1e-6:
        p_emp = np.full(n_buckets, 1.0 / float(n_buckets), dtype=np.float64)
        cnt = np.full(n_buckets, n_syms // n_buckets, dtype=np.int32)
        rem = n_syms - int(cnt.sum())
        if rem > 0:
            cnt[:rem] += 1
        d_scale = float(1.0 / math.sqrt(float(np.sum(p_emp * e2_b))))
        log_prior = np.full(n_buckets, -math.log(float(n_buckets)), dtype=np.float32)
        return {
            "counts": np.ascontiguousarray(cnt, dtype=np.int32),
            "n_syms": n_syms,
            "k_ccdm": n_syms * msb_bits,
            "d_scale": d_scale,
            "log_prior": np.ascontiguousarray(log_prior, dtype=np.float32),
            "uniform": True,
        }

    def _ent(nu: float) -> tuple[float, np.ndarray]:
        logw = -nu * e2_b
        logw -= logw.max()
        p = np.exp(logw)
        p /= p.sum()
        nz = p > 1e-15
        return float(-np.sum(p[nz] * np.log2(p[nz]))), p

    lo, hi = 0.0, 1e-4
    while _ent(hi)[0] > target_h_msb:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _ent(mid)[0] > target_h_msb:
            lo = mid
        else:
            hi = mid
    _, p = _ent(0.5 * (lo + hi))

    raw = p * n_syms
    cnt = np.floor(raw).astype(np.int32)
    rem = n_syms - int(cnt.sum())
    if rem > 0:
        cnt[np.argsort(-(raw - cnt))[:rem]] += 1

    log2_mult = (math.lgamma(n_syms + 1) - sum(math.lgamma(int(c) + 1) for c in cnt)) / math.log(2.0)
    k_ccdm = max(0, int(math.floor(log2_mult)) - 2)
    p_emp = cnt / float(n_syms)
    d_scale = float(1.0 / math.sqrt(float(np.sum(p_emp * e2_b))))
    log_prior = np.where(cnt > 0, np.log(np.maximum(p_emp, 1e-30)), -1e30).astype(np.float32)
    return {
        "counts": np.ascontiguousarray(cnt, dtype=np.int32),
        "n_syms": n_syms,
        "k_ccdm": k_ccdm,
        "d_scale": d_scale,
        "log_prior": np.ascontiguousarray(log_prior, dtype=np.float32),
        "uniform": False,
    }


def _gray_to_bin(g: np.ndarray) -> np.ndarray:
    u = g.copy()
    u ^= u >> 8
    u ^= u >> 4
    u ^= u >> 2
    u ^= u >> 1
    return u


class PasLdpcV1:
    """Quad-mode Prefix-PAS + C99 Exact FP64-Metric Sum-Product BP + BICM-ID engine ('4m', '16m', '64m', '256m')."""

    def __init__(self, band_specs: tuple[tuple[int, float], ...], pas_mode: str = "64m", lsb_bits: Optional[int] = None):
        sp = _SLOT_SPECS[pas_mode]
        self.lib = load_pas_v1_lib()
        self.pas_mode = pas_mode
        self.slot = sp["slot"]
        self.z_lift = sp["z"]
        self.m_code = _MB * self.z_lift
        self.k_code = sp["kb"] * self.z_lift
        self.n_code = self.k_code + self.m_code
        self.amp_bits = sp["amp_bits"]
        self.lsb_bits = int(sp["lsb_bits"] if lsb_bits is None else lsb_bits)
        self.msb_bits = self.amp_bits - self.lsb_bits
        self.n_buckets = 1 << self.msb_bits
        self.bit_plane = bool(sp["bit_plane"])
        assert 5 <= self.lsb_bits <= 8 and 1 <= self.msb_bits <= 7
        assert sum(n for n, _ in band_specs) == self.m_code, f"Band sum must equal m_code={self.m_code}"

        self.bands = [_design_pas_band_v1(n, h, self.n_buckets, lsb_bits=self.lsb_bits) for n, h in band_specs]
        self.k_info_cw = sum(b["k_ccdm"] + self.lsb_bits * b["n_syms"] for b in self.bands)

        self.band_id = np.empty(self.m_code, dtype=np.uint8)
        self.d_scale_vec = np.empty(self.m_code, dtype=np.float32)
        self.log_prior_mat = np.ascontiguousarray(
            np.vstack([b["log_prior"] for b in self.bands]), dtype=np.float32
        )
        off = 0
        for bi, b in enumerate(self.bands):
            n = b["n_syms"]
            self.band_id[off : off + n] = bi
            self.d_scale_vec[off : off + n] = b["d_scale"]
            off += n

    def encode_cw(self, info_bits: np.ndarray) -> np.ndarray:
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        sys_bits = np.empty(self.k_code, dtype=np.uint8)
        buckets_all = np.empty(self.m_code, dtype=np.uint8)
        lsbs_all = np.empty(self.m_code, dtype=np.int32)
        lsb_w = self.lsb_bits
        msb_w = self.msb_bits
        lsb_shifts = np.arange(lsb_w - 1, -1, -1, dtype=np.int32)
        msb_shifts = np.arange(msb_w - 1, -1, -1, dtype=np.int32)

        in_pos = 0
        sym_pos = 0
        for b in self.bands:
            n, kc = b["n_syms"], b["k_ccdm"]
            if b.get("uniform", False):
                mb = info_bits[in_pos : in_pos + kc].reshape(n, msb_w).astype(np.int32)
                bkt = np.sum(mb << msb_shifts[None, :], axis=1).astype(np.uint8)
                in_pos += kc
            else:
                ccdm_in = np.ascontiguousarray(info_bits[in_pos : in_pos + kc], dtype=np.uint8)
                in_pos += kc
                bkt = np.empty(n, dtype=np.uint8)
                self.lib.ccdm_encode(
                    ccdm_in.ctypes.data_as(c_u8p), kc,
                    b["counts"].ctypes.data_as(c_i32p), self.n_buckets, n,
                    bkt.ctypes.data_as(c_u8p),
                )
            buckets_all[sym_pos : sym_pos + n] = bkt
            lb = info_bits[in_pos : in_pos + lsb_w * n].reshape(n, lsb_w).astype(np.int32)
            in_pos += lsb_w * n
            lsbs_all[sym_pos : sym_pos + n] = np.sum(lb << lsb_shifts[None, :], axis=1)
            sym_pos += n

        b_i = buckets_all.astype(np.int32)
        g_msb = b_i ^ (b_i >> 1)
        g_amp = (g_msb << lsb_w) | lsbs_all
        sb2d = np.empty((self.m_code, self.amp_bits), dtype=np.uint8)
        for bit_i in range(self.amp_bits):
            sb2d[:, bit_i] = ((g_amp >> (self.amp_bits - 1 - bit_i)) & 1).astype(np.uint8)
        if self.bit_plane:
            sys_bits = np.ascontiguousarray(sb2d[:, ::-1].T.reshape(-1), dtype=np.uint8)
        else:
            sys_bits = np.ascontiguousarray(sb2d.reshape(-1), dtype=np.uint8)

        par_bits = np.empty(self.m_code, dtype=np.uint8)
        self.lib.ldpc_encode_slot(self.slot, sys_bits.ctypes.data_as(c_u8p), par_bits.ctypes.data_as(c_u8p))

        u = _gray_to_bin(g_amp)
        mag = (2 * u + 1).astype(np.float32)
        sgn = np.where(par_bits == 0, 1.0, -1.0).astype(np.float32)
        return sgn * mag * self.d_scale_vec

    def decode_cw(
        self,
        y_1d: np.ndarray,
        sigma2_1d: np.ndarray,
        max_iter: int = 80,
        use_sp: bool = True,
        exact_logmap: bool = True,
        bicm_passes: int = 2,
        damp: float = 0.98,
        alpha: float = 0.75,
        return_post_conf: bool = False,
    ) -> tuple:
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        y_f = np.ascontiguousarray(y_1d, dtype=np.float32)
        s2_f = np.ascontiguousarray(sigma2_1d, dtype=np.float32)
        llr = np.empty(self.n_code, dtype=np.float32)
        llr_ldpc = np.empty(self.n_code, dtype=np.float32) if self.bit_plane else llr
        hard = np.empty(self.n_code, dtype=np.uint8)
        post = np.empty(self.n_code, dtype=np.float32)
        lsb_w = self.lsb_bits
        msb_w = self.msb_bits

        # Pass 1: Channel Exact FP64-Metric Log-MAP -> Layered SP (or NMS)
        self.lib.pam_demap_logmap_bicm_lsb(
            y_f.ctypes.data_as(c_f32p), s2_f.ctypes.data_as(c_f32p),
            self.d_scale_vec.ctypes.data_as(c_f32p), self.band_id.ctypes.data_as(c_u8p),
            self.log_prior_mat.ctypes.data_as(c_f32p), None,
            self.amp_bits, lsb_w, self.m_code, 1 if exact_logmap else 0, llr.ctypes.data_as(c_f32p),
        )
        if self.bit_plane:
            llr_ldpc[: self.k_code] = llr[: self.k_code].reshape(self.m_code, self.amp_bits)[:, ::-1].T.reshape(-1)
            llr_ldpc[self.k_code :] = llr[self.k_code :]
        p1_it = max(12, max_iter // 2) if bicm_passes >= 2 else max_iter
        if use_sp:
            status = int(self.lib.ldpc_decode_sp_slot(self.slot, llr_ldpc.ctypes.data_as(c_f32p), hard.ctypes.data_as(c_u8p), p1_it, ctypes.c_float(damp)))
        else:
            status = int(self.lib.ldpc_decode_nms_slot(self.slot, llr_ldpc.ctypes.data_as(c_f32p), hard.ctypes.data_as(c_u8p), p1_it, ctypes.c_float(alpha)))

        # Optional Pass 2+: BICM-ID turbo-demapper feedback (only fires if Pass 1 didn't converge -> 0 overhead when clean!)
        for _ in range(1, bicm_passes):
            if status > 0:
                break
            self.lib.ldpc_get_post_slot(self.slot, post.ctypes.data_as(c_f32p))
            ext_ldpc = np.clip((post - llr_ldpc) * 0.70, -14.0, 14.0).astype(np.float32)
            if self.bit_plane:
                ext = np.empty(self.n_code, dtype=np.float32)
                ext[: self.k_code] = ext_ldpc[: self.k_code].reshape(self.amp_bits, self.m_code).T[:, ::-1].reshape(-1)
                ext[self.k_code :] = ext_ldpc[self.k_code :]
            else:
                ext = np.ascontiguousarray(ext_ldpc, dtype=np.float32)
            self.lib.pam_demap_logmap_bicm_lsb(
                y_f.ctypes.data_as(c_f32p), s2_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p), self.band_id.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p), ext.ctypes.data_as(c_f32p),
                self.amp_bits, lsb_w, self.m_code, 1 if exact_logmap else 0, llr.ctypes.data_as(c_f32p),
            )
            if self.bit_plane:
                llr_ldpc[: self.k_code] = llr[: self.k_code].reshape(self.m_code, self.amp_bits)[:, ::-1].T.reshape(-1)
                llr_ldpc[self.k_code :] = llr[self.k_code :]
            if use_sp:
                status = int(self.lib.ldpc_decode_sp_slot(self.slot, llr_ldpc.ctypes.data_as(c_f32p), hard.ctypes.data_as(c_u8p), max_iter, ctypes.c_float(damp)))
            else:
                status = int(self.lib.ldpc_decode_nms_slot(self.slot, llr_ldpc.ctypes.data_as(c_f32p), hard.ctypes.data_as(c_u8p), max_iter, ctypes.c_float(alpha)))
            if status > 0:
                status += p1_it

        mean_post_conf = 0.0
        if return_post_conf and status > 0:
            self.lib.ldpc_get_post_slot(self.slot, post.ctypes.data_as(c_f32p))
            mean_post_conf = float(np.mean(np.abs(post)))

        if self.bit_plane:
            sb2d = np.ascontiguousarray(hard[: self.k_code].reshape(self.amp_bits, self.m_code).T[:, ::-1])
        else:
            sb2d = hard[: self.k_code].reshape(self.m_code, self.amp_bits)
        g_amp = np.zeros(self.m_code, dtype=np.int32)
        for bit_i in range(self.amp_bits):
            g_amp |= sb2d[:, bit_i].astype(np.int32) << (self.amp_bits - 1 - bit_i)
        g_msb = g_amp >> lsb_w
        bkt_all = g_msb ^ (g_msb >> 1)
        bkt_all ^= bkt_all >> 2
        bkt_all ^= bkt_all >> 4
        bkt_all = bkt_all.astype(np.uint8)

        out = np.zeros(self.k_info_cw, dtype=np.uint8)
        ccdm_errs = 0
        if status > 0:
            out_pos = 0
            sym_pos = 0
            for b in self.bands:
                n, kc = b["n_syms"], b["k_ccdm"]
                if b.get("uniform", False):
                    bkt_sl = bkt_all[sym_pos : sym_pos + n].astype(np.int32)
                    mb_out = np.empty((n, msb_w), dtype=np.uint8)
                    for bi_m in range(msb_w):
                        mb_out[:, bi_m] = ((bkt_sl >> (msb_w - 1 - bi_m)) & 1).astype(np.uint8)
                    out[out_pos : out_pos + kc] = mb_out.reshape(-1)
                    out_pos += kc
                else:
                    bkt_sl = np.ascontiguousarray(bkt_all[sym_pos : sym_pos + n], dtype=np.uint8)
                    ccdm_out = np.zeros(kc, dtype=np.uint8)
                    rc = int(self.lib.ccdm_decode(
                        bkt_sl.ctypes.data_as(c_u8p), n,
                        b["counts"].ctypes.data_as(c_i32p), self.n_buckets,
                        ccdm_out.ctypes.data_as(c_u8p), kc,
                    ))
                    if rc != 0:
                        ccdm_errs += 1
                    out[out_pos : out_pos + kc] = ccdm_out
                    out_pos += kc
                out[out_pos : out_pos + lsb_w * n] = sb2d[sym_pos : sym_pos + n, msb_w : self.amp_bits].reshape(-1)
                out_pos += lsb_w * n
                sym_pos += n
        else:
            ccdm_errs = len(self.bands)

        if status > 0 and ccdm_errs == 0:
            u = _gray_to_bin(g_amp)
            mag = (2 * u + 1).astype(np.float32)
            sgn = np.where(hard[self.k_code :] == 0, 1.0, -1.0).astype(np.float32)
            x_hat = sgn * mag * self.d_scale_vec
        else:
            x_hat = np.empty(self.m_code, dtype=np.float32)
            self.lib.pam_hard_slice_generic_lsb(
                y_f.ctypes.data_as(c_f32p), self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p), self.log_prior_mat.ctypes.data_as(c_f32p),
                self.amp_bits, lsb_w, self.m_code, x_hat.ctypes.data_as(c_f32p),
            )
        if return_post_conf:
            return out, status, ccdm_errs, x_hat, mean_post_conf
        return out, status, ccdm_errs, x_hat

    def decode_cws_batch(
        self,
        y_batch: np.ndarray,
        sigma2_batch: np.ndarray,
        skip_mask: Optional[np.ndarray] = None,
        max_iter: int = 80,
        use_sp: bool = True,
        exact_logmap: bool = True,
        bicm_passes: int = 2,
        damp: float = 0.98,
        alpha: float = 0.75,
        n_threads: int = 0,
        return_post_conf: bool = False,
    ) -> tuple:
        """Thread-safe C99 pthread batch decoder across N independent codewords (respects skip_mask)."""
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        y_f = np.ascontiguousarray(y_batch, dtype=np.float32)
        s2_f = np.ascontiguousarray(sigma2_batch, dtype=np.float32)
        if y_f.ndim != 2 or y_f.shape[1] != self.m_code:
            raise ValueError(f"y_batch shape {y_f.shape} must be (n_cws, {self.m_code})")
        if s2_f.shape != y_f.shape:
            raise ValueError(f"sigma2_batch shape {s2_f.shape} != y_batch shape {y_f.shape}")
        n_cws = int(y_f.shape[0])

        skip_u8: Optional[np.ndarray] = None
        if skip_mask is not None:
            skip_u8 = np.ascontiguousarray(skip_mask, dtype=np.uint8)
            if skip_u8.shape != (n_cws,):
                raise ValueError(f"skip_mask shape {skip_u8.shape} != ({n_cws},)")

        hard_batch = np.empty((n_cws, self.n_code), dtype=np.uint8)
        status_arr = np.zeros(n_cws, dtype=np.int32)
        post_conf_arr = np.zeros(n_cws, dtype=np.float32)
        out_batch = np.zeros((n_cws, self.k_info_cw), dtype=np.uint8)
        ccdm_errs_arr = np.zeros(n_cws, dtype=np.int32)
        xhat_batch = np.empty((n_cws, self.m_code), dtype=np.float32)

        active_indices = np.arange(n_cws, dtype=np.int32) if skip_u8 is None else np.flatnonzero(skip_u8 == 0)
        if len(active_indices) > 0:
            rc = int(self.lib.ldpc_decode_sp_bicm_batch_slot(
                self.slot,
                n_cws,
                y_f.ctypes.data_as(c_f32p),
                s2_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p),
                self.amp_bits,
                self.lsb_bits,
                1 if self.bit_plane else 0,
                1 if exact_logmap else 0,
                1 if use_sp else 0,
                max(1, int(bicm_passes)),
                int(max_iter),
                ctypes.c_float(damp if use_sp else alpha),
                skip_u8.ctypes.data_as(c_u8p) if skip_u8 is not None else c_u8p(),
                int(n_threads),
                hard_batch.ctypes.data_as(c_u8p),
                status_arr.ctypes.data_as(c_i32p),
                post_conf_arr.ctypes.data_as(c_f32p) if return_post_conf else c_f32p(),
            ))
            if rc < 0:
                raise RuntimeError(f"ldpc_decode_sp_bicm_batch_slot failed (rc={rc})")

            lsb_w = self.lsb_bits
            msb_w = self.msb_bits
            n_bands = len(self.bands)
            for ci_raw in active_indices:
                ci = int(ci_raw)
                st = int(status_arr[ci])
                if st > 0:
                    hard = hard_batch[ci]
                    if self.bit_plane:
                        sb2d = np.ascontiguousarray(hard[: self.k_code].reshape(self.amp_bits, self.m_code).T[:, ::-1])
                    else:
                        sb2d = hard[: self.k_code].reshape(self.m_code, self.amp_bits)
                    g_amp = np.zeros(self.m_code, dtype=np.int32)
                    for bit_i in range(self.amp_bits):
                        g_amp |= sb2d[:, bit_i].astype(np.int32) << (self.amp_bits - 1 - bit_i)
                    g_msb = g_amp >> lsb_w
                    bkt_all = g_msb ^ (g_msb >> 1)
                    bkt_all ^= bkt_all >> 2
                    bkt_all ^= bkt_all >> 4
                    bkt_all = bkt_all.astype(np.uint8)

                    out = out_batch[ci]
                    ce = 0
                    out_pos = 0
                    sym_pos = 0
                    for b in self.bands:
                        n, kc = b["n_syms"], b["k_ccdm"]
                        if b.get("uniform", False):
                            bkt_sl = bkt_all[sym_pos : sym_pos + n].astype(np.int32)
                            mb_out = np.empty((n, msb_w), dtype=np.uint8)
                            for bi_m in range(msb_w):
                                mb_out[:, bi_m] = ((bkt_sl >> (msb_w - 1 - bi_m)) & 1).astype(np.uint8)
                            out[out_pos : out_pos + kc] = mb_out.reshape(-1)
                            out_pos += kc
                        else:
                            bkt_sl = np.ascontiguousarray(bkt_all[sym_pos : sym_pos + n], dtype=np.uint8)
                            ccdm_out = np.zeros(kc, dtype=np.uint8)
                            rc_c = int(self.lib.ccdm_decode(
                                bkt_sl.ctypes.data_as(c_u8p), n,
                                b["counts"].ctypes.data_as(c_i32p), self.n_buckets,
                                ccdm_out.ctypes.data_as(c_u8p), kc,
                            ))
                            if rc_c != 0:
                                ce += 1
                            out[out_pos : out_pos + kc] = ccdm_out
                            out_pos += kc
                        out[out_pos : out_pos + lsb_w * n] = sb2d[sym_pos : sym_pos + n, msb_w : self.amp_bits].reshape(-1)
                        out_pos += lsb_w * n
                        sym_pos += n
                    ccdm_errs_arr[ci] = ce
                    if ce == 0:
                        u = _gray_to_bin(g_amp)
                        mag = (2 * u + 1).astype(np.float32)
                        sgn = np.where(hard[self.k_code :] == 0, 1.0, -1.0).astype(np.float32)
                        xhat_batch[ci] = sgn * mag * self.d_scale_vec
                    else:
                        self.lib.pam_hard_slice_generic_lsb(
                            y_f[ci].ctypes.data_as(c_f32p), self.d_scale_vec.ctypes.data_as(c_f32p),
                            self.band_id.ctypes.data_as(c_u8p), self.log_prior_mat.ctypes.data_as(c_f32p),
                            self.amp_bits, lsb_w, self.m_code, xhat_batch[ci].ctypes.data_as(c_f32p),
                        )
                else:
                    ccdm_errs_arr[ci] = n_bands
                    self.lib.pam_hard_slice_generic_lsb(
                        y_f[ci].ctypes.data_as(c_f32p), self.d_scale_vec.ctypes.data_as(c_f32p),
                        self.band_id.ctypes.data_as(c_u8p), self.log_prior_mat.ctypes.data_as(c_f32p),
                        self.amp_bits, lsb_w, self.m_code, xhat_batch[ci].ctypes.data_as(c_f32p),
                    )

        if return_post_conf:
            return out_batch, status_arr, ccdm_errs_arr, xhat_batch, post_conf_arr
        return out_batch, status_arr, ccdm_errs_arr, xhat_batch


# =============================================================================
# 1b. v2.0 C99 Set-Partitioned 2-Level MLC-MSD QC-IRA LDPC + N=256 BP-ESS Engine
#     - Dual-granularity verified 0-4-cycle QC-IRA protographs:
#         * Long-Burst  (M_CW=16,384, 64 ESS blks): R0=1/2 (Hub-B, z=512) + R1=31/32 (z=128)
#         * Short-Burst (M_CW= 9,216, 36 ESS blks): R0=1/2 (Hub-B, z=288) + R1=23/24 (z= 96)
#     - Single-pass L_max=6000 BP-ESS sweep + unified-sigma_int adaptive mid in {2..7}
#     - Thread-safe pthread mlc_encode_cws_batch + mlc_decode_cws_full_batch (PRBS+CRC32+Chase-1)
# =============================================================================

_MLC_N_ESS = 256
_MLC_ESS_SWEEP_SLOT = 0
_MLC_ESS_L_MAX = 6000
_MLC_ESS_MAX_SLOTS = 32

_MLC_LDPC_SLOTS = {
    0: {"name": "long_l0",  "mb": 16, "kb": 16,  "z": 512, "wts": [14] * 3 + [6] + [3] * 12, "seed": 20260512},
    1: {"name": "long_l1",  "mb": 4,  "kb": 124, "z": 128, "wts": [4] * 16 + [3] * 108,      "seed": 20263132},
    2: {"name": "short_l0", "mb": 16, "kb": 16,  "z": 288, "wts": [14] * 3 + [6] + [3] * 12, "seed": 20260290},
    3: {"name": "short_l1", "mb": 4,  "kb": 92,  "z": 96,  "wts": [4] * 12 + [3] * 80,       "seed": 20262324},
}
_MLC_GEOMS = {
    16384: {"slot_l0": 0, "slot_l1": 1, "k0": 16 * 512, "k1": 124 * 128, "n_blks": 64},
    9216:  {"slot_l0": 2, "slot_l1": 3, "k0": 16 * 288, "k1": 92 * 96,   "n_blks": 36},
}

_LIB_MLC_V2: Optional[ctypes.CDLL] = None
_MLC_INIT_LOCK = threading.Lock()
_MLC_ESS_K_BY_L: Optional[np.ndarray] = None
_MLC_ESS_GRID_L: Optional[np.ndarray] = None
_MLC_ESS_GRID_EBKT: Optional[np.ndarray] = None
_MLC_ESS_SLOT_BY_L: dict[int, int] = {}
_MLC_ESS_SLOT_LRU: list[int] = []


def build_mlc_qc_ira(mb: int, kb: int, z: int, col_wts: list[int], seed: int) -> np.ndarray:
    """Deterministic girth >= 6 (0 4-cycles) QC-IRA protograph H_data (mb x kb) for v2.0 MLC-MSD."""
    assert len(col_wts) == kb
    rng = np.random.default_rng(seed)
    H = np.full((mb, kb), -1, dtype=np.int32)
    rmid = mb // 2
    pa_sh = 1 % z

    used_diffs: dict[tuple[int, int], set[int]] = {
        (r1, r2): set() for r1 in range(mb) for r2 in range(r1 + 1, mb)
    }
    used_diffs[(0, rmid)].add((pa_sh - 0) % z)
    used_diffs[(rmid, mb - 1)].add((0 - pa_sh) % z)
    used_diffs[(0, mb - 1)].add(0)
    for r in range(mb - 1):
        used_diffs[(r, r + 1)].add(0)

    row_wt = np.full(mb, 2, dtype=np.int32)
    row_wt[rmid] = 3

    for c in sorted(range(kb), key=lambda idx: -col_wts[idx]):
        wt = int(col_wts[c])
        order = np.lexsort((rng.random(mb), row_wt))
        rows = sorted(int(r) for r in order[:wt])
        for r in rows:
            row_wt[r] += 1
        for _ in range(5000):
            shifts = [int(rng.integers(0, z)) for _ in range(wt)]
            conflict = False
            for i in range(wt):
                for j in range(i + 1, wt):
                    if (shifts[i] - shifts[j]) % z in used_diffs[(rows[i], rows[j])]:
                        conflict = True
                        break
                if conflict:
                    break
            if not conflict:
                for i, r in enumerate(rows):
                    H[r, c] = shifts[i]
                for i in range(wt):
                    for j in range(i + 1, wt):
                        used_diffs[(rows[i], rows[j])].add((shifts[i] - shifts[j]) % z)
                break
        else:
            raise RuntimeError(f"Girth-6 QC-IRA placement failed at col={c}, mb={mb}, kb={kb}, z={z}")
    return np.ascontiguousarray(H, dtype=np.int32)


def _mlc_ess_weights_quadratic(div: float = 12.0) -> np.ndarray:
    a = np.arange(32, dtype=np.float64)
    e = (a + 0.5) ** 2 - 0.25  # exact a*(a+1)
    return np.ascontiguousarray(np.floor(e / div + 0.5).astype(np.int32))


def _mlc_bucket_mean_sq_energy(mid: int) -> np.ndarray:
    """Exact E[a_int^2 | bkt=b] for centered odd PAM with uniform mid/coded/sign bits."""
    S = float(1 << (mid + 3))
    b = np.arange(32, dtype=np.float64)
    return (S * S) * ((b + 0.5) ** 2 + 1.0 / 12.0) - 1.0 / 3.0


def load_mlc_v2_lib() -> ctypes.CDLL:
    """Auto-compile & load libmlc_msd_ess.{dylib,so}, init 4 verified QC-IRA slots & L_max ESS sweep."""
    global _LIB_MLC_V2, _MLC_ESS_K_BY_L, _MLC_ESS_GRID_L, _MLC_ESS_GRID_EBKT
    if _LIB_MLC_V2 is not None:
        return _LIB_MLC_V2

    with _MLC_INIT_LOCK:
        if _LIB_MLC_V2 is not None:
            return _LIB_MLC_V2

        here = Path(__file__).resolve().parent
        src = here / "mlc_msd_ess.c"
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}; place mlc_msd_ess.c alongside shannon_phy_v1.py")

        ext = ".dylib" if sys.platform == "darwin" else ".so"
        src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
        local_lib = here / f"libmlc_msd_ess{ext}"
        tmp_lib = Path("/tmp") / f"speedcast_mlc_msd_ess_v2_{src_hash}{ext}"
        lib_path = local_lib if os.access(here, os.W_OK) else tmp_lib

        need_build = (not lib_path.exists()) or (src.stat().st_mtime > lib_path.stat().st_mtime)
        if need_build:
            cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
            if not cc:
                raise RuntimeError("No C compiler (clang/cc/gcc) found")
            flags = [
                cc, "-O3", "-Wall", "-Wextra", "-Werror",
                "-fno-math-errno", "-fno-trapping-math",
                "-shared", "-fPIC",
            ]
            if sys.platform == "darwin":
                flags.append("-mcpu=native")
            out_tmp = lib_path.with_suffix(f".{os.getpid()}.tmp{ext}")
            subprocess.run(flags + [str(src), "-o", str(out_tmp), "-lm", "-lpthread"], check=True)
            os.replace(out_tmp, lib_path)

        lib = ctypes.CDLL(str(lib_path))
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)
        c_f64p = ctypes.POINTER(ctypes.c_double)

        lib.mlc_crc32.argtypes = [c_u8p, ctypes.c_int32]
        lib.mlc_crc32.restype = ctypes.c_uint32
        lib.mlc_ldpc_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32p]
        lib.mlc_ldpc_init.restype = ctypes.c_int32
        lib.mlc_ldpc_encode.argtypes = [ctypes.c_int32, c_u8p, c_u8p]
        lib.mlc_ldpc_syndrome_weight.argtypes = [ctypes.c_int32, c_u8p]
        lib.mlc_ldpc_syndrome_weight.restype = ctypes.c_int32
        lib.mlc_ldpc_decode_sp.argtypes = [ctypes.c_int32, c_f32p, c_u8p, ctypes.c_int32, ctypes.c_float]
        lib.mlc_ldpc_decode_sp.restype = ctypes.c_int32
        lib.mlc_ldpc_decode_sp_batch.argtypes = [
            ctypes.c_int32, ctypes.c_int32, c_f32p, c_u8p, c_i32p,
            ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
        ]
        lib.mlc_ldpc_decode_sp_batch.restype = ctypes.c_int32

        lib.ess_free.argtypes = [ctypes.c_int32]
        lib.ess_get_limbs.argtypes = []
        lib.ess_get_limbs.restype = ctypes.c_int32
        lib.ess_get_k_bits.argtypes = [ctypes.c_int32]
        lib.ess_get_k_bits.restype = ctypes.c_int32
        lib.ess_get_max_bkt.argtypes = [ctypes.c_int32]
        lib.ess_get_max_bkt.restype = ctypes.c_int32
        lib.ess_get_allocated_bytes.argtypes = []
        lib.ess_get_allocated_bytes.restype = ctypes.c_int64
        lib.ess_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32p]
        lib.ess_init.restype = ctypes.c_int32
        lib.ess_init_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32p, c_i32p]
        lib.ess_init_sweep.restype = ctypes.c_int32
        lib.ess_init_from_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.ess_init_from_sweep.restype = ctypes.c_int32
        lib.ess_get_marginal.argtypes = [ctypes.c_int32, c_f64p]
        lib.ess_get_marginal.restype = ctypes.c_int32
        lib.ess_get_marginal_from_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, c_f64p]
        lib.ess_get_marginal_from_sweep.restype = ctypes.c_int32
        lib.ess_encode.argtypes = [ctypes.c_int32, c_u8p, c_u8p]
        lib.ess_encode.restype = ctypes.c_int32
        lib.ess_decode.argtypes = [ctypes.c_int32, c_u8p, c_u8p]
        lib.ess_decode.restype = ctypes.c_int32

        lib.mlc_map_symbols.argtypes = [
            c_u8p, c_u8p, c_u8p, c_u8p, c_u8p,
            c_u8p, c_u8p, c_f32p, ctypes.c_int32, c_i32p, c_f32p,
        ]
        lib.mlc_demap_l0.argtypes = [
            c_f32p, c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_f32p, ctypes.c_int32, c_f32p,
        ]
        lib.mlc_demap_l1.argtypes = [
            c_f32p, c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_f32p, c_u8p, ctypes.c_int32, c_f32p,
        ]
        lib.mlc_slice_upper.argtypes = [
            c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_u8p, c_u8p, ctypes.c_int32,
            c_u8p, c_u8p, c_u8p, c_i32p, c_i32p, c_i32p, c_f32p,
        ]
        lib.mlc_hard_slice.argtypes = [
            c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, ctypes.c_int32, c_f32p,
        ]
        lib.mlc_encode_cws_batch.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_f32p, c_u8p, c_u8p, c_i32p, c_i32p, ctypes.c_int32, c_u8p, ctypes.c_int32, c_f32p,
        ]
        lib.mlc_encode_cws_batch.restype = ctypes.c_int32
        lib.mlc_rs4_encode_block.argtypes = [c_u8p, ctypes.c_int32, c_u8p]
        lib.mlc_rs4_encode_block.restype = ctypes.c_int32
        lib.mlc_rs4_decode_block.argtypes = [c_u8p, ctypes.c_int32, c_i32p, ctypes.c_int32]
        lib.mlc_rs4_decode_block.restype = ctypes.c_int32
        lib.mlc_s2_rs_overhead_bits.argtypes = [ctypes.c_int32, c_u8p, c_u8p, c_i32p, c_i32p]
        lib.mlc_s2_rs_overhead_bits.restype = ctypes.c_int32
        lib.mlc_encode_cws_batch_ex.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_f32p, c_u8p, c_u8p, c_i32p, c_i32p, ctypes.c_int32, ctypes.c_int32,
            c_u8p, ctypes.c_int32, c_f32p,
        ]
        lib.mlc_encode_cws_batch_ex.restype = ctypes.c_int32
        lib.mlc_decode_cws_full_batch.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_u8p, c_f32p, c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_f32p, c_i32p, c_i32p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
            ctypes.c_int32, c_u8p, c_u8p, ctypes.c_int32,
            c_u8p, c_f32p, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p,
        ]
        lib.mlc_decode_cws_full_batch.restype = ctypes.c_int32
        lib.mlc_decode_cws_full_batch_diag.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_u8p, c_f32p, c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_f32p, c_i32p, c_i32p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
            ctypes.c_int32, c_u8p, c_u8p, ctypes.c_int32,
            c_u8p, c_f32p, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p,
            c_i32p, c_i32p,
        ]
        lib.mlc_decode_cws_full_batch_diag.restype = ctypes.c_int32
        lib.mlc_decode_cws_full_batch_diag_ex.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_u8p, c_f32p, c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_f32p, c_i32p, c_i32p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
            ctypes.c_int32, c_u8p, c_u8p, ctypes.c_int32,
            c_u8p, c_f32p, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p,
            c_i32p, c_i32p, c_i32p, c_i32p,
        ]
        lib.mlc_decode_cws_full_batch_diag_ex.restype = ctypes.c_int32
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        lib.mlc_decode_cws_packed_batch_diag.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_u8p, c_f32p, c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_f32p, c_i32p, c_i32p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
            ctypes.c_int32, c_u8p, c_u8p, ctypes.c_int32,
            c_u8p, c_f32p, c_i32p, c_i32p, c_i32p,
            c_f32p, c_u8p, c_u8p, c_i8p, c_i32p,
        ]
        lib.mlc_decode_cws_packed_batch_diag.restype = ctypes.c_int32
        lib.mlc_decode_cws_packed_batch_diag_v2.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_u8p, c_f32p, c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_f32p, c_i32p, c_i32p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
            ctypes.c_int32, c_u8p, c_u8p, ctypes.c_int32,
            c_u8p, c_f32p, c_i32p, c_i32p, c_i32p,
            c_f32p, c_u8p, c_u8p, c_i8p, c_i32p, c_i32p, c_i32p,
        ]
        lib.mlc_decode_cws_packed_batch_diag_v2.restype = ctypes.c_int32
        lib.kaiser_sinc_warp_f64.argtypes = [
            c_f64p, ctypes.c_int64, c_f64p, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, c_f64p,
        ]
        lib.kaiser_sinc_warp_f64.restype = ctypes.c_int32
        lib.kaiser_sinc_warp_stereo_f64.argtypes = [
            c_f64p, ctypes.c_int64, c_f64p, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, c_f64p,
        ]
        lib.kaiser_sinc_warp_stereo_f64.restype = ctypes.c_int32

        for slot_id, sp in _MLC_LDPC_SLOTS.items():
            H = build_mlc_qc_ira(sp["mb"], sp["kb"], sp["z"], sp["wts"], sp["seed"])
            rc = int(lib.mlc_ldpc_init(slot_id, sp["mb"], sp["kb"], sp["z"], H.ctypes.data_as(c_i32p)))
            if rc != 0:
                raise RuntimeError(f"mlc_ldpc_init failed for slot {slot_id} ({sp['name']}, rc={rc})")

        w12 = _mlc_ess_weights_quadratic(12.0)
        k_by_L = np.zeros(_MLC_ESS_L_MAX + 1, dtype=np.int32)
        k_max = int(lib.ess_init_sweep(
            _MLC_ESS_SWEEP_SLOT, _MLC_N_ESS, _MLC_ESS_L_MAX,
            w12.ctypes.data_as(c_i32p), k_by_L.ctypes.data_as(c_i32p),
        ))
        if k_max <= 0:
            raise RuntimeError(f"ess_init_sweep failed (rc={k_max})")

        e_unit = (np.arange(32, dtype=np.float64) + 0.5) ** 2 + 1.0 / 12.0
        grid_L = np.unique(np.concatenate([
            np.arange(1, min(200, _MLC_ESS_L_MAX + 1), dtype=np.int32),
            np.linspace(1, _MLC_ESS_L_MAX, 256, dtype=np.int32),
        ]))
        grid_Ebkt = np.empty(len(grid_L), dtype=np.float64)
        p_tmp = np.zeros(32, dtype=np.float64)
        for i, Lv in enumerate(grid_L):
            rc_m = int(lib.ess_get_marginal_from_sweep(_MLC_ESS_SWEEP_SLOT, int(Lv), p_tmp.ctypes.data_as(c_f64p)))
            if rc_m != 0:
                raise RuntimeError(f"ess_get_marginal_from_sweep failed for L={int(Lv)}")
            grid_Ebkt[i] = float(np.sum(p_tmp * e_unit))

        _MLC_ESS_K_BY_L = k_by_L
        _MLC_ESS_GRID_L = grid_L
        _MLC_ESS_GRID_EBKT = grid_Ebkt
        _MLC_ESS_SLOT_BY_L.clear()
        _MLC_ESS_SLOT_LRU.clear()
        _LIB_MLC_V2 = lib
        return lib


def _alloc_mlc_ess_slot_locked(lib: ctypes.CDLL, L_target: int) -> tuple[int, int, int, np.ndarray]:
    """Caller must hold _MLC_INIT_LOCK. Deduplicated ESS slot allocator (slots 1..31) over sweep slot 0."""
    c_f64p = ctypes.POINTER(ctypes.c_double)
    L_int = int(max(1, min(_MLC_ESS_L_MAX, L_target)))
    slot = _MLC_ESS_SLOT_BY_L.get(L_int)
    if slot is not None:
        if slot in _MLC_ESS_SLOT_LRU:
            _MLC_ESS_SLOT_LRU.remove(slot)
        _MLC_ESS_SLOT_LRU.append(slot)
    else:
        used_slots = set(_MLC_ESS_SLOT_BY_L.values())
        free_slot = next((s for s in range(1, _MLC_ESS_MAX_SLOTS) if s not in used_slots), None)
        if free_slot is None:
            # Evict least-recently-used slot cleanly if >31 unique L_targets were ever requested
            free_slot = _MLC_ESS_SLOT_LRU.pop(0)
            for old_L, old_s in list(_MLC_ESS_SLOT_BY_L.items()):
                if old_s == free_slot:
                    del _MLC_ESS_SLOT_BY_L[old_L]
                    break
        k_rc = int(lib.ess_init_from_sweep(free_slot, _MLC_ESS_SWEEP_SLOT, L_int))
        if k_rc < 0:
            raise RuntimeError(f"ess_init_from_sweep failed for slot={free_slot}, L={L_int} (rc={k_rc})")
        slot = free_slot
        _MLC_ESS_SLOT_BY_L[L_int] = slot
        _MLC_ESS_SLOT_LRU.append(slot)

    k_ess = int(lib.ess_get_k_bits(slot))
    max_bkt = int(lib.ess_get_max_bkt(slot))
    p_marg = np.zeros(32, dtype=np.float64)
    rc_m = int(lib.ess_get_marginal(slot, p_marg.ctypes.data_as(c_f64p)))
    if rc_m != 0:
        raise RuntimeError(f"ess_get_marginal failed for slot={slot}")
    return slot, k_ess, max_bkt, p_marg


def _alloc_mlc_ess_slot(lib: ctypes.CDLL, L_target: int) -> tuple[int, int, int, np.ndarray]:
    """Deduplicated global ESS slot allocator (slots 1..31) backed by single-pass sweep slot 0."""
    with _MLC_INIT_LOCK:
        return _alloc_mlc_ess_slot_locked(lib, L_target)


class MlcMsdCodec:
    """Speedcast v2.0 Dual-Granularity Set-Partitioned 2-Level MLC-MSD + N=256 BP-ESS C99 Engine.

    Supports M_CW=16,384 (64 ESS blocks, Long-Burst) and M_CW=9,216 (36 ESS blocks, Short-Burst),
    per-band unified-sigma_int adaptive mid in {2..7}, thread-safe pthread batch encode & full decode
    (in-thread L0/L1 demap+SP-BP, ESS unpack, PRBS+CRC-32, Chase-1 {0}/{1}/{0,1} salvage, x_hat).
    """

    def __init__(
        self,
        band_specs: tuple[tuple, ...],
        m_code: int = 16384,
        sigma_int_target: float = 0.646,
        s2_rs_mode: int = 0,
    ):
        if m_code not in _MLC_GEOMS:
            raise ValueError(f"Unsupported m_code={m_code}; choose from {tuple(_MLC_GEOMS)}")
        if s2_rs_mode not in (0, 1):
            raise ValueError(f"Unsupported s2_rs_mode={s2_rs_mode}; choose from (0, 1)")
        self.lib = load_mlc_v2_lib()
        assert _MLC_ESS_K_BY_L is not None and _MLC_ESS_GRID_L is not None and _MLC_ESS_GRID_EBKT is not None
        geom = _MLC_GEOMS[m_code]

        self.s2_rs_mode = int(s2_rs_mode)
        self.pas_mode = "mlc2" if self.s2_rs_mode == 1 else "mlc"
        self.m_code = int(m_code)
        self.n_ess = _MLC_N_ESS
        self.n_blks = int(geom["n_blks"])
        self.slot_l0 = int(geom["slot_l0"])
        self.slot_l1 = int(geom["slot_l1"])
        self.k0 = int(geom["k0"])
        self.k1 = int(geom["k1"])
        self.sigma_int_target = float(sigma_int_target)

        if sum(int(sp[0]) for sp in band_specs) != self.n_blks:
            raise ValueError(f"Sum of band_specs n_blks must equal {self.n_blks} for m_code={self.m_code}")

        c_f64p = ctypes.POINTER(ctypes.c_double)
        e_unit = (np.arange(32, dtype=np.float64) + 0.5) ** 2 + 1.0 / 12.0
        p_tmp = np.zeros(32, dtype=np.float64)
        grid_L = _MLC_ESS_GRID_L
        grid_Ebkt = _MLC_ESS_GRID_EBKT
        k_by_L = _MLC_ESS_K_BY_L

        self.bands: list[dict] = []
        for sp in band_specs:
            n_blks_b = int(sp[0])
            snr_db = float(sp[1])
            forced_mid = int(sp[2]) if len(sp) >= 3 and sp[2] is not None else None
            snr_lin = 10.0 ** (snr_db / 10.0)
            e_int_target = (self.sigma_int_target ** 2) * snr_lin
            mid_cands = [forced_mid] if forced_mid is not None else [2, 3, 4, 5, 6, 7]

            best_choice: Optional[tuple[float, int, int]] = None
            for mid in mid_cands:
                S = float(1 << (mid + 3))
                e_bkt_req = (e_int_target + 1.0 / 3.0) / (S * S)
                if e_bkt_req < grid_Ebkt[0] * 0.99:
                    continue
                idx_hi = int(np.searchsorted(grid_Ebkt, e_bkt_req))
                lo = int(grid_L[max(0, idx_hi - 1)])
                hi = int(grid_L[min(len(grid_L) - 1, idx_hi)])
                while lo < hi:
                    mL = (lo + hi + 1) // 2
                    self.lib.ess_get_marginal_from_sweep(_MLC_ESS_SWEEP_SLOT, mL, p_tmp.ctypes.data_as(c_f64p))
                    if float(np.sum(p_tmp * e_unit)) <= e_bkt_req:
                        lo = mL
                    else:
                        hi = mL - 1
                L_cand = lo
                r_upper = float(mid) + float(k_by_L[L_cand]) / float(self.n_ess)
                if best_choice is None or r_upper > best_choice[0] + 1e-6:
                    best_choice = (r_upper, mid, L_cand)

            if best_choice is None:
                mid_sel = forced_mid if forced_mid is not None else 2
                L_sel = 1
            else:
                _, mid_sel, L_sel = best_choice

            eslot, k_ess, max_bkt, p_marg = _alloc_mlc_ess_slot(self.lib, L_sel)
            e2_b = _mlc_bucket_mean_sq_energy(mid_sel)
            mean_e2 = float(np.sum(p_marg * e2_b))
            d_scale = float(1.0 / math.sqrt(mean_e2))
            log_prior = np.where(p_marg > 1e-30, np.log(np.maximum(p_marg, 1e-30)), -1e30).astype(np.float32)
            self.bands.append({
                "n_blks": n_blks_b,
                "n_syms": n_blks_b * self.n_ess,
                "mid": mid_sel,
                "L": L_sel,
                "k_ess": k_ess,
                "h_ess": k_ess / float(self.n_ess),
                "ess_slot": eslot,
                "max_bkt": max_bkt,
                "d_scale": d_scale,
                "mean_e2": mean_e2,
                "log_prior": np.ascontiguousarray(log_prior, dtype=np.float32),
                "snr_db": snr_db,
                "sigma_int": math.sqrt(mean_e2 / snr_lin),
            })

        self.n_bands = len(self.bands)
        self.mid_bits_band = np.ascontiguousarray([b["mid"] for b in self.bands], dtype=np.uint8)
        self.max_bkt_band = np.ascontiguousarray([b["max_bkt"] for b in self.bands], dtype=np.uint8)
        self.log_prior_mat = np.ascontiguousarray(
            np.vstack([b["log_prior"] for b in self.bands]), dtype=np.float32
        )
        self.band_ess_slots = np.ascontiguousarray([b["ess_slot"] for b in self.bands], dtype=np.int32)
        self.band_ess_nblocks = np.ascontiguousarray([b["n_blks"] for b in self.bands], dtype=np.int32)

        self.band_id = np.empty(self.m_code, dtype=np.uint8)
        self.d_scale_vec = np.empty(self.m_code, dtype=np.float32)
        off = 0
        for bi, b in enumerate(self.bands):
            n_s = b["n_syms"]
            self.band_id[off : off + n_s] = bi
            self.d_scale_vec[off : off + n_s] = np.float32(b["d_scale"])
            off += n_s
        self.band_id = np.ascontiguousarray(self.band_id, dtype=np.uint8)
        self.d_scale_vec = np.ascontiguousarray(self.d_scale_vec, dtype=np.float32)

        base_k_info = int(
            self.k0 + self.k1
            + sum(b["n_blks"] * b["k_ess"] + b["n_syms"] * (b["mid"] + 1) for b in self.bands)
        )
        self.s2_rs_overhead_bits = 0
        self.s2_rs_n_blks = 0
        self.s2_rs_p_bytes = 0
        if self.s2_rs_mode == 1:
            c_u8p = ctypes.POINTER(ctypes.c_uint8)
            c_i32p = ctypes.POINTER(ctypes.c_int32)
            nb_c = ctypes.c_int32(0)
            pb_c = ctypes.c_int32(0)
            ov = int(self.lib.mlc_s2_rs_overhead_bits(
                self.m_code,
                self.band_id.ctypes.data_as(c_u8p),
                self.mid_bits_band.ctypes.data_as(c_u8p),
                ctypes.byref(nb_c),
                ctypes.byref(pb_c),
            ))
            if ov <= 0 or ov >= base_k_info:
                raise RuntimeError(f"mlc_s2_rs_overhead_bits failed (ov={ov})")
            self.s2_rs_overhead_bits = ov
            self.s2_rs_n_blks = int(nb_c.value)
            self.s2_rs_p_bytes = int(pb_c.value)
        self.k_info_cw = base_k_info - self.s2_rs_overhead_bits

    def _ensure_ess_slots(self) -> np.ndarray:
        """FL3 thread-safe ESS slot check/refresh under _MLC_INIT_LOCK; returns a fresh int32 slot snapshot."""
        with _MLC_INIT_LOCK:
            for bi, b in enumerate(self.bands):
                cur_slot = int(self.band_ess_slots[bi])
                L_val = int(b["L"])
                if _MLC_ESS_SLOT_BY_L.get(L_val) != cur_slot:
                    new_slot, _, _, _ = _alloc_mlc_ess_slot_locked(self.lib, L_val)
                    b["ess_slot"] = new_slot
                    self.band_ess_slots[bi] = new_slot
            return np.ascontiguousarray(self.band_ess_slots.copy(), dtype=np.int32)

    @staticmethod
    def _resolve_threads(n_work: int, n_threads: int) -> int:
        if n_work <= 1:
            return 1
        if n_threads > 0:
            return max(1, min(n_work, int(n_threads), 32))
        n_cpu = os.cpu_count() or 8
        return max(1, min(n_work, min(12, n_cpu)))

    def encode_cws_batch(self, info_bits_2d: np.ndarray, n_threads: int = 0) -> np.ndarray:
        """Multi-threaded C99 batch encoder: (n_cws, k_info_cw) uint8 -> (n_cws, m_code) float32."""
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        bits_c = np.ascontiguousarray(info_bits_2d, dtype=np.uint8)
        if bits_c.ndim != 2 or bits_c.shape[1] != self.k_info_cw:
            raise ValueError(f"info_bits_2d shape {bits_c.shape} must be (n_cws, {self.k_info_cw})")
        n_cws = int(bits_c.shape[0])
        x_out = np.empty((n_cws, self.m_code), dtype=np.float32)
        if n_cws == 0:
            return x_out
        band_slots_snap = self._ensure_ess_slots()
        nt = self._resolve_threads(n_cws, n_threads)
        rc = int(self.lib.mlc_encode_cws_batch_ex(
            self.slot_l0, self.slot_l1, n_cws, self.m_code, self.n_ess, self.n_bands,
            self.d_scale_vec.ctypes.data_as(c_f32p),
            self.band_id.ctypes.data_as(c_u8p),
            self.mid_bits_band.ctypes.data_as(c_u8p),
            band_slots_snap.ctypes.data_as(c_i32p),
            self.band_ess_nblocks.ctypes.data_as(c_i32p),
            self.k_info_cw,
            self.s2_rs_mode,
            bits_c.ctypes.data_as(c_u8p),
            nt,
            x_out.ctypes.data_as(c_f32p),
        ))
        if rc != n_cws:
            raise RuntimeError(f"mlc_encode_cws_batch_ex failed (rc={rc}, expected {n_cws})")
        return x_out

    def encode_cw(self, info_bits: np.ndarray) -> np.ndarray:
        return self.encode_cws_batch(np.ascontiguousarray(info_bits, dtype=np.uint8)[None, :], n_threads=1)[0]

    def decode_cws_full_batch(
        self,
        y_batch: np.ndarray,
        sigma2_batch: np.ndarray,
        skip_mask: Optional[np.ndarray] = None,
        max_iter_l0: int = 100,
        damp_l0: float = 0.90,
        max_iter_l1: int = 80,
        damp_l1: float = 0.85,
        crc_mode: int = 0,
        crc_check_mask: Optional[np.ndarray] = None,
        prbs_masks_all: Optional[np.ndarray] = None,
        n_threads: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Thread-safe C99 full batch decoder (L0+L1 SP-BP, ESS unpack, PRBS+CRC32, Chase-1, x_hat)."""
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        y_f = np.ascontiguousarray(y_batch, dtype=np.float32)
        s2_f = np.ascontiguousarray(sigma2_batch, dtype=np.float32)
        if y_f.ndim != 2 or y_f.shape[1] != self.m_code:
            raise ValueError(f"y_batch shape {y_f.shape} must be (n_cws, {self.m_code})")
        if s2_f.shape != y_f.shape:
            raise ValueError(f"sigma2_batch shape {s2_f.shape} != y_batch shape {y_f.shape}")
        n_cws = int(y_f.shape[0])

        skip_u8: Optional[np.ndarray] = None
        if skip_mask is not None:
            skip_u8 = np.ascontiguousarray(skip_mask, dtype=np.uint8)
            if skip_u8.shape != (n_cws,):
                raise ValueError(f"skip_mask shape {skip_u8.shape} != ({n_cws},)")
        crc_u8: Optional[np.ndarray] = None
        if crc_check_mask is not None:
            crc_u8 = np.ascontiguousarray(crc_check_mask, dtype=np.uint8)
            if crc_u8.shape != (n_cws,):
                raise ValueError(f"crc_check_mask shape {crc_u8.shape} != ({n_cws},)")
        prbs_u8: Optional[np.ndarray] = None
        if prbs_masks_all is not None:
            prbs_u8 = np.ascontiguousarray(prbs_masks_all, dtype=np.uint8)
            cw_bytes = self.k_info_cw // 8
            if prbs_u8.shape != (n_cws, cw_bytes):
                raise ValueError(f"prbs_masks_all shape {prbs_u8.shape} != ({n_cws}, {cw_bytes})")

        info_bits_out = np.zeros((n_cws, self.k_info_cw), dtype=np.uint8)
        x_hat_out = np.empty((n_cws, self.m_code), dtype=np.float32)
        st0_out = np.zeros(n_cws, dtype=np.int32)
        st1_out = np.zeros(n_cws, dtype=np.int32)
        ess_errs_out = np.zeros(n_cws, dtype=np.int32)
        chase_mask_out = np.full(n_cws, -1, dtype=np.int32)
        crc_ok_out = np.zeros(n_cws, dtype=np.int32)

        n_active = n_cws if skip_u8 is None else int(np.sum(skip_u8 == 0))
        if n_active == 0:
            return info_bits_out, x_hat_out, st0_out, st1_out, ess_errs_out, chase_mask_out, crc_ok_out

        band_slots_snap = self._ensure_ess_slots()
        nt = self._resolve_threads(n_active, n_threads)
        if self.s2_rs_mode != 0:
            rc = int(self.lib.mlc_decode_cws_full_batch_diag_ex(
                self.slot_l0, self.slot_l1, n_cws, self.m_code, self.n_ess, self.n_bands,
                skip_u8.ctypes.data_as(c_u8p) if skip_u8 is not None else c_u8p(),
                y_f.ctypes.data_as(c_f32p),
                s2_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p),
                self.mid_bits_band.ctypes.data_as(c_u8p),
                self.max_bkt_band.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p),
                band_slots_snap.ctypes.data_as(c_i32p),
                self.band_ess_nblocks.ctypes.data_as(c_i32p),
                self.k_info_cw, int(self.s2_rs_mode),
                int(max_iter_l0), ctypes.c_float(damp_l0),
                int(max_iter_l1), ctypes.c_float(damp_l1),
                int(crc_mode),
                crc_u8.ctypes.data_as(c_u8p) if crc_u8 is not None else c_u8p(),
                prbs_u8.ctypes.data_as(c_u8p) if prbs_u8 is not None else c_u8p(),
                nt,
                info_bits_out.ctypes.data_as(c_u8p),
                x_hat_out.ctypes.data_as(c_f32p),
                st0_out.ctypes.data_as(c_i32p),
                st1_out.ctypes.data_as(c_i32p),
                ess_errs_out.ctypes.data_as(c_i32p),
                chase_mask_out.ctypes.data_as(c_i32p),
                crc_ok_out.ctypes.data_as(c_i32p),
                c_i32p(), c_i32p(), c_i32p(), c_i32p(),
            ))
        else:
            rc = int(self.lib.mlc_decode_cws_full_batch(
                self.slot_l0, self.slot_l1, n_cws, self.m_code, self.n_ess, self.n_bands,
                skip_u8.ctypes.data_as(c_u8p) if skip_u8 is not None else c_u8p(),
                y_f.ctypes.data_as(c_f32p),
                s2_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p),
                self.mid_bits_band.ctypes.data_as(c_u8p),
                self.max_bkt_band.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p),
                band_slots_snap.ctypes.data_as(c_i32p),
                self.band_ess_nblocks.ctypes.data_as(c_i32p),
                self.k_info_cw,
                int(max_iter_l0), ctypes.c_float(damp_l0),
                int(max_iter_l1), ctypes.c_float(damp_l1),
                int(crc_mode),
                crc_u8.ctypes.data_as(c_u8p) if crc_u8 is not None else c_u8p(),
                prbs_u8.ctypes.data_as(c_u8p) if prbs_u8 is not None else c_u8p(),
                nt,
                info_bits_out.ctypes.data_as(c_u8p),
                x_hat_out.ctypes.data_as(c_f32p),
                st0_out.ctypes.data_as(c_i32p),
                st1_out.ctypes.data_as(c_i32p),
                ess_errs_out.ctypes.data_as(c_i32p),
                chase_mask_out.ctypes.data_as(c_i32p),
                crc_ok_out.ctypes.data_as(c_i32p),
            ))
        if rc < 0:
            raise RuntimeError(f"mlc_decode_cws_full_batch failed (rc={rc})")
        return info_bits_out, x_hat_out, st0_out, st1_out, ess_errs_out, chase_mask_out, crc_ok_out

    def decode_cws_full_batch_diag(
        self,
        y_batch: np.ndarray,
        sigma2_batch: np.ndarray,
        skip_mask: Optional[np.ndarray] = None,
        max_iter_l0: int = 100,
        damp_l0: float = 0.90,
        max_iter_l1: int = 80,
        damp_l1: float = 0.85,
        crc_mode: int = 0,
        crc_check_mask: Optional[np.ndarray] = None,
        prbs_masks_all: Optional[np.ndarray] = None,
        n_threads: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Thread-safe C99 full batch decoder with per-band Chase-1 histogram & per-CW salvaged symbol indices."""
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        y_f = np.ascontiguousarray(y_batch, dtype=np.float32)
        s2_f = np.ascontiguousarray(sigma2_batch, dtype=np.float32)
        if y_f.ndim != 2 or y_f.shape[1] != self.m_code:
            raise ValueError(f"y_batch shape {y_f.shape} must be (n_cws, {self.m_code})")
        if s2_f.shape != y_f.shape:
            raise ValueError(f"sigma2_batch shape {s2_f.shape} != y_batch shape {y_f.shape}")
        n_cws = int(y_f.shape[0])

        skip_u8: Optional[np.ndarray] = None
        if skip_mask is not None:
            skip_u8 = np.ascontiguousarray(skip_mask, dtype=np.uint8)
            if skip_u8.shape != (n_cws,):
                raise ValueError(f"skip_mask shape {skip_u8.shape} != ({n_cws},)")
        crc_u8: Optional[np.ndarray] = None
        if crc_check_mask is not None:
            crc_u8 = np.ascontiguousarray(crc_check_mask, dtype=np.uint8)
            if crc_u8.shape != (n_cws,):
                raise ValueError(f"crc_check_mask shape {crc_u8.shape} != ({n_cws},)")
        prbs_u8: Optional[np.ndarray] = None
        if prbs_masks_all is not None:
            prbs_u8 = np.ascontiguousarray(prbs_masks_all, dtype=np.uint8)
            cw_bytes = self.k_info_cw // 8
            if prbs_u8.shape != (n_cws, cw_bytes):
                raise ValueError(f"prbs_masks_all shape {prbs_u8.shape} != ({n_cws}, {cw_bytes})")

        info_bits_out = np.zeros((n_cws, self.k_info_cw), dtype=np.uint8)
        x_hat_out = np.empty((n_cws, self.m_code), dtype=np.float32)
        st0_out = np.zeros(n_cws, dtype=np.int32)
        st1_out = np.zeros(n_cws, dtype=np.int32)
        ess_errs_out = np.zeros(n_cws, dtype=np.int32)
        chase_mask_out = np.full(n_cws, -1, dtype=np.int32)
        crc_ok_out = np.zeros(n_cws, dtype=np.int32)
        chase_band_hist = np.zeros(self.n_bands, dtype=np.int32)
        chase_sym_pair = np.full((n_cws, 2), -1, dtype=np.int32)

        n_active = n_cws if skip_u8 is None else int(np.sum(skip_u8 == 0))
        if n_active == 0:
            return (
                info_bits_out, x_hat_out, st0_out, st1_out, ess_errs_out,
                chase_mask_out, crc_ok_out, chase_band_hist, chase_sym_pair,
            )

        band_slots_snap = self._ensure_ess_slots()
        nt = self._resolve_threads(n_active, n_threads)
        if self.s2_rs_mode != 0:
            rc = int(self.lib.mlc_decode_cws_full_batch_diag_ex(
                self.slot_l0, self.slot_l1, n_cws, self.m_code, self.n_ess, self.n_bands,
                skip_u8.ctypes.data_as(c_u8p) if skip_u8 is not None else c_u8p(),
                y_f.ctypes.data_as(c_f32p),
                s2_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p),
                self.mid_bits_band.ctypes.data_as(c_u8p),
                self.max_bkt_band.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p),
                band_slots_snap.ctypes.data_as(c_i32p),
                self.band_ess_nblocks.ctypes.data_as(c_i32p),
                self.k_info_cw, int(self.s2_rs_mode),
                int(max_iter_l0), ctypes.c_float(damp_l0),
                int(max_iter_l1), ctypes.c_float(damp_l1),
                int(crc_mode),
                crc_u8.ctypes.data_as(c_u8p) if crc_u8 is not None else c_u8p(),
                prbs_u8.ctypes.data_as(c_u8p) if prbs_u8 is not None else c_u8p(),
                nt,
                info_bits_out.ctypes.data_as(c_u8p),
                x_hat_out.ctypes.data_as(c_f32p),
                st0_out.ctypes.data_as(c_i32p),
                st1_out.ctypes.data_as(c_i32p),
                ess_errs_out.ctypes.data_as(c_i32p),
                chase_mask_out.ctypes.data_as(c_i32p),
                crc_ok_out.ctypes.data_as(c_i32p),
                chase_band_hist.ctypes.data_as(c_i32p),
                chase_sym_pair.ctypes.data_as(c_i32p),
                c_i32p(), c_i32p(),
            ))
        else:
            rc = int(self.lib.mlc_decode_cws_full_batch_diag(
                self.slot_l0, self.slot_l1, n_cws, self.m_code, self.n_ess, self.n_bands,
                skip_u8.ctypes.data_as(c_u8p) if skip_u8 is not None else c_u8p(),
                y_f.ctypes.data_as(c_f32p),
                s2_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p),
                self.mid_bits_band.ctypes.data_as(c_u8p),
                self.max_bkt_band.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p),
                band_slots_snap.ctypes.data_as(c_i32p),
                self.band_ess_nblocks.ctypes.data_as(c_i32p),
                self.k_info_cw,
                int(max_iter_l0), ctypes.c_float(damp_l0),
                int(max_iter_l1), ctypes.c_float(damp_l1),
                int(crc_mode),
                crc_u8.ctypes.data_as(c_u8p) if crc_u8 is not None else c_u8p(),
                prbs_u8.ctypes.data_as(c_u8p) if prbs_u8 is not None else c_u8p(),
                nt,
                info_bits_out.ctypes.data_as(c_u8p),
                x_hat_out.ctypes.data_as(c_f32p),
                st0_out.ctypes.data_as(c_i32p),
                st1_out.ctypes.data_as(c_i32p),
                ess_errs_out.ctypes.data_as(c_i32p),
                chase_mask_out.ctypes.data_as(c_i32p),
                crc_ok_out.ctypes.data_as(c_i32p),
                chase_band_hist.ctypes.data_as(c_i32p),
                chase_sym_pair.ctypes.data_as(c_i32p),
            ))
        if rc < 0:
            raise RuntimeError(f"mlc_decode_cws_full_batch_diag failed (rc={rc})")
        return (
            info_bits_out, x_hat_out, st0_out, st1_out, ess_errs_out,
            chase_mask_out, crc_ok_out, chase_band_hist, chase_sym_pair,
        )

    def ess_allocated_bytes(self) -> int:
        """Return total C99 BP-ESS heap bytes currently allocated across all live refcounted tables."""
        return int(self.lib.ess_get_allocated_bytes())

    def decode_cws_packed_batch_diag(
        self,
        y_batch: np.ndarray,
        sigma2_batch: np.ndarray,
        skip_mask: Optional[np.ndarray] = None,
        max_iter_l0: int = 100,
        damp_l0: float = 0.90,
        max_iter_l1: int = 80,
        damp_l1: float = 0.85,
        crc_mode: int = 0,
        crc_check_mask: Optional[np.ndarray] = None,
        prbs_masks_all: Optional[np.ndarray] = None,
        n_threads: int = 0,
        need_xhat: bool = False,
        info_bytes_out: Optional[np.ndarray] = None,
        x_hat_out: Optional[np.ndarray] = None,
        rs_s2_fixes_out: Optional[np.ndarray] = None,
        s2_erased_syms_out: Optional[np.ndarray] = None,
    ) -> tuple[
        np.ndarray,
        Optional[np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """FL1 bit-packed C99 batch/inline decoder (MSB-first packed bytes + CW-granular metadata).
        When n_cws == 1, executes inline in C99 with zero pthread_create overhead.
        Returns (info_bytes_out[n_cws, ceil(k/8)], x_hat_out_or_None, st0, st1, ess_errs,
                 cw_rel[f32], cw_crc_ok[u8], cw_ch1[u8], cw_ch1_band[n_cws, 2 i8], chase_band_hist[i32])."""
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        y_f = np.ascontiguousarray(y_batch, dtype=np.float32)
        s2_f = np.ascontiguousarray(sigma2_batch, dtype=np.float32)
        if y_f.ndim != 2 or y_f.shape[1] != self.m_code:
            raise ValueError(f"y_batch shape {y_f.shape} must be (n_cws, {self.m_code})")
        if s2_f.shape != y_f.shape:
            raise ValueError(f"sigma2_batch shape {s2_f.shape} != y_batch shape {y_f.shape}")
        n_cws = int(y_f.shape[0])
        cw_bytes_packed = (self.k_info_cw + 7) // 8

        skip_u8: Optional[np.ndarray] = None
        if skip_mask is not None:
            skip_u8 = np.ascontiguousarray(skip_mask, dtype=np.uint8)
            if skip_u8.shape != (n_cws,):
                raise ValueError(f"skip_mask shape {skip_u8.shape} != ({n_cws},)")
        crc_u8: Optional[np.ndarray] = None
        if crc_check_mask is not None:
            crc_u8 = np.ascontiguousarray(crc_check_mask, dtype=np.uint8)
            if crc_u8.shape != (n_cws,):
                raise ValueError(f"crc_check_mask shape {crc_u8.shape} != ({n_cws},)")
        prbs_u8: Optional[np.ndarray] = None
        if prbs_masks_all is not None:
            prbs_u8 = np.ascontiguousarray(prbs_masks_all, dtype=np.uint8)
            cw_bytes = self.k_info_cw // 8
            if prbs_u8.shape != (n_cws, cw_bytes):
                raise ValueError(f"prbs_masks_all shape {prbs_u8.shape} != ({n_cws}, {cw_bytes})")

        if info_bytes_out is not None:
            if (
                info_bytes_out.shape != (n_cws, cw_bytes_packed)
                or info_bytes_out.dtype != np.uint8
                or not info_bytes_out.flags.c_contiguous
            ):
                raise ValueError(f"info_bytes_out must be contiguous uint8 ({n_cws}, {cw_bytes_packed})")
            out_bytes = info_bytes_out
        else:
            out_bytes = np.zeros((n_cws, cw_bytes_packed), dtype=np.uint8)

        out_xhat: Optional[np.ndarray] = None
        if need_xhat:
            if x_hat_out is not None:
                if (
                    x_hat_out.shape != (n_cws, self.m_code)
                    or x_hat_out.dtype != np.float32
                    or not x_hat_out.flags.c_contiguous
                ):
                    raise ValueError(f"x_hat_out must be contiguous float32 ({n_cws}, {self.m_code})")
                out_xhat = x_hat_out
            else:
                out_xhat = np.empty((n_cws, self.m_code), dtype=np.float32)

        st0_out = np.zeros(n_cws, dtype=np.int32)
        st1_out = np.zeros(n_cws, dtype=np.int32)
        ess_errs_out = np.zeros(n_cws, dtype=np.int32)
        cw_rel_out = np.zeros(n_cws, dtype=np.float32)
        cw_crc_ok_out = np.zeros(n_cws, dtype=np.uint8)
        cw_ch1_out = np.zeros(n_cws, dtype=np.uint8)
        cw_ch1_band_out = np.full((n_cws, 2), -1, dtype=np.int8)
        chase_band_hist = np.zeros(self.n_bands, dtype=np.int32)

        n_active = n_cws if skip_u8 is None else int(np.sum(skip_u8 == 0))
        if n_active == 0:
            return (
                out_bytes, out_xhat, st0_out, st1_out, ess_errs_out,
                cw_rel_out, cw_crc_ok_out, cw_ch1_out, cw_ch1_band_out, chase_band_hist,
            )

        rs_fixes_ptr = c_i32p()
        if rs_s2_fixes_out is not None:
            if rs_s2_fixes_out.shape != (n_cws,) or rs_s2_fixes_out.dtype != np.int32 or not rs_s2_fixes_out.flags.c_contiguous:
                raise ValueError(f"rs_s2_fixes_out must be contiguous int32 ({n_cws},)")
            rs_fixes_ptr = rs_s2_fixes_out.ctypes.data_as(c_i32p)
        er_syms_ptr = c_i32p()
        if s2_erased_syms_out is not None:
            if s2_erased_syms_out.shape != (n_cws,) or s2_erased_syms_out.dtype != np.int32 or not s2_erased_syms_out.flags.c_contiguous:
                raise ValueError(f"s2_erased_syms_out must be contiguous int32 ({n_cws},)")
            er_syms_ptr = s2_erased_syms_out.ctypes.data_as(c_i32p)

        band_slots_snap = self._ensure_ess_slots()
        nt = 1 if n_cws == 1 else self._resolve_threads(n_active, n_threads)
        rc = int(self.lib.mlc_decode_cws_packed_batch_diag_v2(
            self.slot_l0, self.slot_l1, n_cws, self.m_code, self.n_ess, self.n_bands,
            skip_u8.ctypes.data_as(c_u8p) if skip_u8 is not None else c_u8p(),
            y_f.ctypes.data_as(c_f32p),
            s2_f.ctypes.data_as(c_f32p),
            self.d_scale_vec.ctypes.data_as(c_f32p),
            self.band_id.ctypes.data_as(c_u8p),
            self.mid_bits_band.ctypes.data_as(c_u8p),
            self.max_bkt_band.ctypes.data_as(c_u8p),
            self.log_prior_mat.ctypes.data_as(c_f32p),
            band_slots_snap.ctypes.data_as(c_i32p),
            self.band_ess_nblocks.ctypes.data_as(c_i32p),
            self.k_info_cw,
            self.s2_rs_mode,
            int(max_iter_l0), ctypes.c_float(damp_l0),
            int(max_iter_l1), ctypes.c_float(damp_l1),
            int(crc_mode),
            crc_u8.ctypes.data_as(c_u8p) if crc_u8 is not None else c_u8p(),
            prbs_u8.ctypes.data_as(c_u8p) if prbs_u8 is not None else c_u8p(),
            nt,
            out_bytes.ctypes.data_as(c_u8p),
            out_xhat.ctypes.data_as(c_f32p) if out_xhat is not None else c_f32p(),
            st0_out.ctypes.data_as(c_i32p),
            st1_out.ctypes.data_as(c_i32p),
            ess_errs_out.ctypes.data_as(c_i32p),
            cw_rel_out.ctypes.data_as(c_f32p),
            cw_crc_ok_out.ctypes.data_as(c_u8p),
            cw_ch1_out.ctypes.data_as(c_u8p),
            cw_ch1_band_out.ctypes.data_as(c_i8p),
            chase_band_hist.ctypes.data_as(c_i32p),
            rs_fixes_ptr,
            er_syms_ptr,
        ))
        if rc < 0:
            raise RuntimeError(f"mlc_decode_cws_packed_batch_diag_v2 failed (rc={rc})")
        return (
            out_bytes, out_xhat, st0_out, st1_out, ess_errs_out,
            cw_rel_out, cw_crc_ok_out, cw_ch1_out, cw_ch1_band_out, chase_band_hist,
        )

    def hard_slice(self, y_1d: np.ndarray) -> np.ndarray:
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_f32p = ctypes.POINTER(ctypes.c_float)
        y_f = np.ascontiguousarray(y_1d, dtype=np.float32)
        if y_f.shape != (self.m_code,):
            raise ValueError(f"y_1d shape {y_f.shape} must be ({self.m_code},)")
        x_hat = np.empty(self.m_code, dtype=np.float32)
        self.lib.mlc_hard_slice(
            y_f.ctypes.data_as(c_f32p),
            self.d_scale_vec.ctypes.data_as(c_f32p),
            self.band_id.ctypes.data_as(c_u8p),
            self.mid_bits_band.ctypes.data_as(c_u8p),
            self.max_bkt_band.ctypes.data_as(c_u8p),
            self.m_code,
            x_hat.ctypes.data_as(c_f32p),
        )
        return x_hat


# =============================================================================
# 2. Syndrome-Driven ~2% GF(2^8) Cauchy MDS Codeword Erasure Outer Code
#    Replaces 7.84% byte-interleaved RS(255,239): 1-2 parity CWs recover any 1-2
#    dead LDPC codewords (flagged 100%-exact by LDPC syndrome != 0 or CW CRC-32).
# =============================================================================

def _build_gf256_tables() -> tuple[np.ndarray, np.ndarray]:
    exp_t = [0] * 512
    log_t = [0] * 256
    x = 1
    for i in range(255):
        exp_t[i] = x
        log_t[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp_t[i] = exp_t[i - 255]
    mul_lut = np.zeros((256, 256), dtype=np.uint8)
    inv_lut = np.zeros(256, dtype=np.uint8)
    for a in range(1, 256):
        inv_lut[a] = exp_t[255 - log_t[a]]
        la = log_t[a]
        for b in range(1, 256):
            mul_lut[a, b] = exp_t[la + log_t[b]]
    return mul_lut, inv_lut


_GF_MUL, _GF_INV = _build_gf256_tables()


class CodewordErasureOuterCode:
    """Systematic Cauchy MDS erasure code across LDPC codewords (~1.5-2.0% overhead)."""

    def __init__(
        self,
        k_data_cws: int,
        n_parity_cws: int,
        cw_payload_bytes: int,
        parity_crc: bool = False,
    ):
        if k_data_cws + n_parity_cws > 255:
            raise ValueError("k_data_cws + n_parity_cws must be <= 255")
        self.k = k_data_cws
        self.p = n_parity_cws
        self.cw_bytes = cw_payload_bytes  # Total bytes per CW incl. 4-byte CRC-32
        self.data_bytes_per_cw = cw_payload_bytes - 4
        self.parity_crc = bool(parity_crc)
        # Cauchy matrix C[i, j] = inv(i ^ (p + j)) over GF(2^8): EVERY square submatrix is invertible!
        self.C = np.zeros((self.p, self.k), dtype=np.uint8)
        for i in range(self.p):
            for j in range(self.k):
                self.C[i, j] = _GF_INV[i ^ (self.p + j)]

    def encode_stream(self, payload: bytes) -> list[bytes]:
        cap = self.k * self.data_bytes_per_cw
        if len(payload) > cap:
            raise ValueError(f"Payload {len(payload)} exceeds capacity {cap}")
        padded = payload + bytes(cap - len(payload))
        data_mat = np.zeros((self.k, self.cw_bytes), dtype=np.uint8)
        for j in range(self.k):
            chunk = padded[j * self.data_bytes_per_cw : (j + 1) * self.data_bytes_per_cw]
            crc = struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
            data_mat[j] = np.frombuffer(chunk + crc, dtype=np.uint8)

        par_mat = np.zeros((self.p, self.cw_bytes), dtype=np.uint8)
        if self.parity_crc:
            # v2.0 MLC parity-CW CRC-32: parity spans data_bytes_per_cw and carries its own 4-byte CRC-32
            # (zero rate overhead; enables in-thread Chase-1 + 100% CRC-32 verification on every parity CW!).
            n_d = self.data_bytes_per_cw
            for i in range(self.p):
                acc = np.zeros(n_d, dtype=np.uint8)
                for j in range(self.k):
                    acc ^= _GF_MUL[self.C[i, j]][data_mat[j, :n_d]]
                crc_p = struct.pack(">I", zlib.crc32(acc.tobytes()) & 0xFFFFFFFF)
                par_mat[i, :n_d] = acc
                par_mat[i, n_d:] = np.frombuffer(crc_p, dtype=np.uint8)
        else:
            for i in range(self.p):
                acc = np.zeros(self.cw_bytes, dtype=np.uint8)
                for j in range(self.k):
                    acc ^= _GF_MUL[self.C[i, j]][data_mat[j]]
                par_mat[i] = acc

        return [data_mat[j].tobytes() for j in range(self.k)] + [par_mat[i].tobytes() for i in range(self.p)]

    def decode_stream(self, rx_cws: list[bytes], ldpc_ok: list[bool], orig_len: int) -> tuple[bytes, int]:
        assert len(rx_cws) == self.k + self.p
        valid = list(ldpc_ok)
        mat = np.zeros((self.k + self.p, self.cw_bytes), dtype=np.uint8)
        for idx, b in enumerate(rx_cws):
            if len(b) < self.cw_bytes:
                valid[idx] = False
                if len(b) > 0:
                    mat[idx, : len(b)] = np.frombuffer(b, dtype=np.uint8)
            else:
                mat[idx] = np.frombuffer(b[: self.cw_bytes], dtype=np.uint8)
        # Double-check CRC-32 on every data CW (and every parity CW when parity_crc=True) so zero
        # undetected LDPC false-convergences or uncoded Stage-2 slips can ever poison Cauchy recovery!
        n_check = (self.k + self.p) if self.parity_crc else self.k
        for j in range(n_check):
            if valid[j]:
                body = mat[j, :-4].tobytes()
                (crc_rx,) = struct.unpack(">I", mat[j, -4:].tobytes())
                if (zlib.crc32(body) & 0xFFFFFFFF) != crc_rx:
                    valid[j] = False

        missing_data = [j for j in range(self.k) if not valid[j]]
        if not missing_data:
            raw = b"".join(mat[j, :-4].tobytes() for j in range(self.k))
            return raw[:orig_len], 0

        surv_par = [i for i in range(self.p) if valid[self.k + i]]
        e = len(missing_data)
        if e > len(surv_par):
            raise ValueError(f"CW Erasure unrecoverable: {e} dead data CWs > {len(surv_par)} surviving parity CWs")
        known_data = [j for j in range(self.k) if valid[j]]

        # Try surviving parity subsets (handles undetected parity-CW corruption when len(surv_par) > e)
        last_err = "Recovered CW failed CRC-32 verification!"
        n_solve = self.data_bytes_per_cw if self.parity_crc else self.cw_bytes
        for attempt, use_p in enumerate(itertools.combinations(surv_par, e)):
            if attempt >= 64:
                break
            rhs = np.zeros((e, n_solve), dtype=np.uint8)
            A = np.zeros((e, e), dtype=np.uint8)
            for r, pi in enumerate(use_p):
                acc = mat[self.k + pi, :n_solve].copy()
                for j in known_data:
                    acc ^= _GF_MUL[self.C[pi, j]][mat[j, :n_solve]]
                rhs[r] = acc
                for c, mj in enumerate(missing_data):
                    A[r, c] = self.C[pi, mj]

            # Gauss-Jordan invert A (e x e) over GF(2^8)
            aug = np.hstack([A, np.eye(e, dtype=np.uint8)])
            for col in range(e):
                piv = next(r for r in range(col, e) if aug[r, col] != 0)
                if piv != col:
                    aug[[col, piv]] = aug[[piv, col]]
                inv_p = _GF_INV[aug[col, col]]
                aug[col] = _GF_MUL[inv_p][aug[col]]
                for r in range(e):
                    if r != col and aug[r, col] != 0:
                        aug[r] ^= _GF_MUL[aug[r, col]][aug[col]]
            A_inv = aug[:, e:]

            # Recover every erased codeword & verify its CRC-32!
            recovered = []
            crc_all_ok = True
            for c, mj in enumerate(missing_data):
                rec = np.zeros(n_solve, dtype=np.uint8)
                for r in range(e):
                    rec ^= _GF_MUL[A_inv[c, r]][rhs[r]]
                if self.parity_crc:
                    full_rec = np.empty(self.cw_bytes, dtype=np.uint8)
                    full_rec[:n_solve] = rec
                    full_rec[n_solve:] = np.frombuffer(
                        struct.pack(">I", zlib.crc32(rec.tobytes()) & 0xFFFFFFFF), dtype=np.uint8
                    )
                    recovered.append((mj, full_rec))
                else:
                    body = rec[:-4].tobytes()
                    (crc_rx,) = struct.unpack(">I", rec[-4:].tobytes())
                    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_rx:
                        last_err = f"Recovered CW #{mj} failed CRC-32 verification!"
                        crc_all_ok = False
                        break
                    recovered.append((mj, rec))
            if crc_all_ok:
                for mj, rec in recovered:
                    mat[mj] = rec
                raw = b"".join(mat[j, :-4].tobytes() for j in range(self.k))
                return raw[:orig_len], e

        raise ValueError(last_err)


# =============================================================================
# 3. 32-Tap RX MSSNR Time-Domain Equalizer (Shortens Causal Tail for CP=16!)
# =============================================================================

def fit_mmse_teq(
    H_active: np.ndarray,
    active_bins: np.ndarray,
    n_fft: int,
    n_taps: int = 32,
    target_win: int = 12,
    h_len: int = 96,
    reg: float = 3e-4,
) -> tuple[np.ndarray, float]:
    """Design a zero-shift spectral-flatness anchored RX FIR Time-Domain Equalizer (MMSE-TEQ)
    shortening causal/linear-phase DAC+ADC filter tails into target_win taps without band-edge collapse.
    Apply identically to L and R as:
        c_mid = len(w_teq) // 2
        rx_eq = np.convolve(rx, w_teq)[c_mid : c_mid + len(rx)]
    Returns (w_teq, shortening_gain_db)."""
    n_pos = n_fft // 2 + 1
    H_full = np.zeros(n_pos, dtype=np.complex128)
    H_full[active_bins] = H_active
    # Smooth linear-phase cosine edge taper outside active_bins (eliminates brickwall sinc & phase-kink ghosts in irfft)
    b_lo, b_hi = int(active_bins[0]), int(active_bins[-1])
    dk_ab = np.diff(active_bins.astype(np.float64))
    dphi = (
        float(np.median(np.angle(H_active[1:] * np.conj(H_active[:-1])) / np.maximum(dk_ab, 1.0)))
        if len(H_active) >= 2
        else 0.0
    )
    if b_lo > 0:
        k_lo = np.arange(b_lo, dtype=np.float64)
        H_full[:b_lo] = (
            H_active[0]
            * np.exp(1j * dphi * (k_lo - float(b_lo)))
            * (0.5 * (1.0 - np.cos(math.pi * k_lo / float(b_lo))))
        )
    if b_hi < n_pos - 1:
        n_tail = n_pos - 1 - b_hi
        j_hi = np.arange(1, n_tail + 1, dtype=np.float64)
        # Use local high-edge group delay (median over top max(5, n_fft//256) bins) so steep
        # nonlinear-phase AA skirts (e.g. Cubilux 22.1 kHz) do not suffer a phase-slope kink
        # at b_hi that injects a fake 22.1 kHz ringing ghost into irfft(H_full) and kills Band 5!
        hi_w = max(5, n_fft // 256)
        dphi_hi = (
            float(
                np.median(
                    np.angle(
                        H_active[-min(len(H_active) - 1, hi_w) :]
                        * np.conj(H_active[-min(len(H_active), hi_w + 1) : -1])
                    )
                    / np.maximum(dk_ab[-min(len(dk_ab), hi_w) :], 1.0)
                )
            )
            if len(H_active) >= 2
            else dphi
        )
        H_full[b_hi + 1 :] = (
            H_active[-1]
            * np.exp(1j * dphi_hi * j_hi)
            * (0.5 * (1.0 + np.cos(math.pi * j_hi / float(n_tail))))
        )

    h_full = np.fft.irfft(H_full, n=n_fft)
    # Circularly center main energy peak with 24-sample pre-cursor headroom
    pk = int(np.argmax(np.abs(h_full)))
    pre = min(24, h_len // 4)
    h = np.roll(h_full, pre - pk)[:h_len]
    h /= float(np.linalg.norm(h) + 1e-12)

    # Measure raw out-of-window energy ratio before TEQ
    e_h = h * h
    best_raw_in = max(float(np.sum(e_h[d : d + target_win])) for d in range(h_len - target_win))
    raw_ssnr_db = 10.0 * math.log10((best_raw_in + 1e-15) / max(1.0 - best_raw_in, 1e-15))

    # Build convolution matrix H_conv of shape (h_len + n_taps - 1, n_taps)
    n_rows = h_len + n_taps - 1
    H_mat = np.zeros((n_rows, n_taps), dtype=np.float64)
    for col in range(n_taps):
        H_mat[col : col + h_len, col] = h
    H_tot = H_mat.T @ H_mat

    # Pin target window d so slicing convolve(rx, w)[c_mid : c_mid + len(rx)] preserves exact sample alignment
    # (shortened window lands at [-pre_pad .. target_win - 1 - pre_pad], centered inside CP=16 pullback pb=4)
    c_mid = n_taps // 2
    pre_pad = min(3, max(1, target_win // 4))
    d = pre + c_mid - pre_pad
    Hw = H_mat[d : d + target_win, :]
    B_wall = H_tot - Hw.T @ Hw
    # On wide target windows (CP>=128, target_win>=32), once the fake b_hi ghost is removed raw_ssnr
    # reaches ~54 dB (wall energy ~4e-6), so cap lam at 1e-5 so ridge regularization does not drown out
    # real -54 dB AA-tail cancellation (keep full c_a anchor search so Band 5 does not lose margin!).
    lam = min(max(float(reg), 1e-6), 1e-5) if target_win >= 32 else max(float(reg), 1e-6)
    M_sys = B_wall + lam * np.eye(n_taps)

    best_score = -1e18
    best_w = np.zeros(n_taps, dtype=np.float64)
    best_w[c_mid] = 1.0
    for c_a in range(max(0, c_mid - 6), min(n_taps, c_mid + target_win)):
        e_a = np.zeros(n_taps, dtype=np.float64)
        e_a[c_a] = 1.0
        w = linalg.solve(M_sys, lam * e_a, assume_a="pos")
        w /= float(np.linalg.norm(w) + 1e-12)
        if w[int(np.argmax(np.abs(w)))] < 0:
            w = -w
        eff = H_mat @ w
        e_eff = eff * eff
        in_e = float(np.sum(e_eff[d : d + target_win])) / float(np.sum(e_eff) + 1e-15)
        ssnr_db = 10.0 * math.log10((in_e + 1e-15) / max(1.0 - in_e, 1e-15))
        W_f = np.abs(np.fft.rfft(w, n=n_fft)[active_bins])
        rip_db = 20.0 * math.log10((float(W_f.max()) + 1e-12) / (float(W_f.min()) + 1e-12))
        # Penalize passband notches >= 12 dB at 1.0 dB/dB so edge-anchor solutions (e.g. c_a=25/26)
        # cannot gain +3 dB fake SSNR by carving a -17 dB notch into Band 0 after RC IIR pole-shifting!
        score = ssnr_db - 1.0 * max(0.0, rip_db - 12.0)
        if score > best_score:
            best_score = score
            best_w = w

    eff_h = np.convolve(h, best_w)
    e_eff = eff_h * eff_h
    e_eff /= float(np.sum(e_eff) + 1e-15)
    post_in = float(np.sum(e_eff[d : d + target_win]))
    post_ssnr_db = 10.0 * math.log10((post_in + 1e-15) / max(1.0 - post_in, 1e-15))
    return best_w, round(post_ssnr_db - raw_ssnr_db, 2)


# =============================================================================
# 4. Pass-2 Full-Band 4x Anti-Aliased Volterra + Cross-Memory NLC
# =============================================================================

def volterra_4x_data_aided_nlc(
    raw_YL: list[np.ndarray],
    raw_YR: list[np.ndarray],
    rots: list[np.ndarray],
    cL: list[complex],
    cR: list[complex],
    HLL: np.ndarray,
    HLR: np.ndarray,
    HRL: np.ndarray,
    HRR: np.ndarray,
    X_hat: np.ndarray,
    evms: list[float],
    pay_bins: np.ndarray,
    pilot_local: np.ndarray,
    data_local: np.ndarray,
    pilot_fn,
    n_hdr_syms: int,
    n_fft: int = 1024,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Full-band 4x oversampled Volterra + Cross-Memory NLC (alias-free through 5th order!).
    Uses LDPC-verified X_hat on clean symbols; solves exact real-coefficient complex frequency LS
    strictly inside pay_bins (100% invariant to fractional SCO resampling)."""
    n_syms = len(raw_YL)
    if n_syms < 8:
        return raw_YL, raw_YR, 0.0

    med_e = max(float(np.median(evms)), 1e-8)
    clean_ds = [ds for ds in range(n_syms) if evms[ds] <= max(3.0 * med_e, 1e-5)]
    if len(clean_ds) < 6:
        return raw_YL, raw_YR, 0.0
    fit_ds = clean_ds if len(clean_ds) <= 32 else [clean_ds[int(i * len(clean_ds) / 32.0)] for i in range(32)]

    osr = 4
    n4 = n_fft * osr
    K_b = len(pay_bins)
    n_pil = len(pilot_local)

    Y_obs_L = np.empty((n_syms, K_b), dtype=np.complex128)
    Y_obs_R = np.empty((n_syms, K_b), dtype=np.complex128)
    Y_mod_L = np.empty((n_syms, K_b), dtype=np.complex128)
    Y_mod_R = np.empty((n_syms, K_b), dtype=np.complex128)
    u4_L = np.empty((n_syms, n4), dtype=np.float64)
    u4_R = np.empty((n_syms, n4), dtype=np.float64)
    x4_L = np.empty((n_syms, n4), dtype=np.float64)
    x4_R = np.empty((n_syms, n4), dtype=np.float64)

    for ds in range(n_syms):
        s_i = n_hdr_syms + ds
        xL = np.zeros(K_b, dtype=np.complex128)
        xR = np.zeros(K_b, dtype=np.complex128)
        xL[pilot_local] = pilot_fn(n_pil, s_i * 2)
        xR[pilot_local] = pilot_fn(n_pil, s_i * 2 + 1)
        xL[data_local] = X_hat[ds * 2]
        xR[data_local] = X_hat[ds * 2 + 1]

        Y_obs_L[ds] = (raw_YL[ds] * rots[ds]) / cL[ds]
        Y_obs_R[ds] = (raw_YR[ds] * rots[ds]) / cR[ds]
        Y_mod_L[ds] = HLL * xL + HLR * xR
        Y_mod_R[ds] = HRL * xL + HRR * xR

        F4_L = np.zeros(n4 // 2 + 1, dtype=np.complex128)
        F4_R = np.zeros(n4 // 2 + 1, dtype=np.complex128)
        F4_L[pay_bins] = Y_mod_L[ds]
        F4_R[pay_bins] = Y_mod_R[ds]
        u4_L[ds] = np.fft.irfft(F4_L, n=n4) * osr
        u4_R[ds] = np.fft.irfft(F4_R, n=n4) * osr

        X4_L = np.zeros(n4 // 2 + 1, dtype=np.complex128)
        X4_R = np.zeros(n4 // 2 + 1, dtype=np.complex128)
        X4_L[pay_bins] = xL
        X4_R[pay_bins] = xR
        x4_L[ds] = np.fft.irfft(X4_L, n=n4) * osr
        x4_R[ds] = np.fft.irfft(X4_R, n=n4) * osr

    sig_L = float(np.std(u4_L[fit_ds]) + 1e-12)
    sig_R = float(np.std(u4_R[fit_ds]) + 1e-12)
    u4_L /= sig_L
    u4_R /= sig_R
    x4_L /= float(np.std(x4_L[fit_ds]) + 1e-12)
    x4_R /= float(np.std(x4_R[fit_ds]) + 1e-12)

    def _build_volterra_freq_basis(
        u_m: np.ndarray, u_c: np.ndarray, x_m: np.ndarray, H_diag: np.ndarray
    ) -> np.ndarray:
        """Compute 4x alias-free ADC Volterra/cross-memory + TX/DAC Wiener-Hammerstein basis on pay_bins.
        Index 0 is Bussgang linear compression u0 (applied via scalar division, zero X_hat feedback)."""
        u0 = u_m
        u0_2 = u0 * u0
        um = np.roll(u0, -osr, axis=-1)
        up = np.roll(u0, +osr, axis=-1)
        um_2, up_2 = um * um, up * up
        adc_terms = [
            u0,                                                            # Bussgang linear gain compression
            (u0_2 - 1.0) / math.sqrt(2.0),                                 # He2(0)
            (u0 * (u0_2 - 3.0)) / math.sqrt(6.0),                          # He3(0)
            (u0_2 * u0_2 - 6.0 * u0_2 + 3.0) / math.sqrt(24.0),            # He4(0)
            (u0 * (u0_2 * u0_2 - 10.0 * u0_2 + 15.0)) / math.sqrt(120.0),  # He5(0)
            (um_2 - 1.0) / math.sqrt(2.0),                                 # He2(-1)
            (up_2 - 1.0) / math.sqrt(2.0),                                 # He2(+1)
            (um * (um_2 - 3.0)) / math.sqrt(6.0),                          # He3(-1)
            (up * (up_2 - 3.0)) / math.sqrt(6.0),                          # He3(+1)
            u0 * (um_2 - 1.0) / math.sqrt(2.0),                            # Cross-memory u(n)*(u(n-1)^2-1)
            u0 * (up_2 - 1.0) / math.sqrt(2.0),                            # Cross-memory u(n)*(u(n+1)^2-1)
            um * (u0_2 - 1.0) / math.sqrt(2.0),                            # Cross-memory u(n-1)*(u(n)^2-1)
            up * (u0_2 - 1.0) / math.sqrt(2.0),                            # Cross-memory u(n+1)*(u(n)^2-1)
            u0 * u_c,                                                      # Stereo rail cross-IMD2
            ((u0_2 - 1.0) * u_c) / math.sqrt(2.0),                         # Stereo rail cross-IMD3
        ]
        # TX/DAC pre-channel Wiener-Hammerstein terms: H_diag(f) * F{He_2..5(x_m)}
        x2 = x_m * x_m
        dac_terms = [
            (x2 - 1.0) / math.sqrt(2.0),                                   # DAC He2
            (x_m * (x2 - 3.0)) / math.sqrt(6.0),                           # DAC He3
            (x2 * x2 - 6.0 * x2 + 3.0) / math.sqrt(24.0),                  # DAC He4
            (x_m * (x2 * x2 - 10.0 * x2 + 15.0)) / math.sqrt(120.0),       # DAC He5
        ]
        P_adc = len(adc_terms)
        P = P_adc + len(dac_terms)
        Phi_f = np.empty((n_syms, K_b, P), dtype=np.complex128)
        for p_i, term in enumerate(adc_terms):
            Phi_f[:, :, p_i] = np.fft.rfft(term, n=n4, axis=-1)[:, pay_bins] / osr
        for d_i, term in enumerate(dac_terms):
            Phi_f[:, :, P_adc + d_i] = (np.fft.rfft(term, n=n4, axis=-1)[:, pay_bins] / osr) * H_diag[None, :]
        return Phi_f

    def _fit_theta(A_tr: np.ndarray, r_tr: np.ndarray) -> np.ndarray:
        P = A_tr.shape[1]
        G = np.real(A_tr.conj().T @ A_tr)
        diag_scale = float(np.mean(np.diag(G)) + 1e-18)
        G += (1e-5 * diag_scale) * np.eye(P)
        rhs = np.real(A_tr.conj().T @ r_tr)
        return np.linalg.solve(G, rhs)

    def _solve_lane(
        Y_obs: np.ndarray, Y_mod: np.ndarray, u_m: np.ndarray, u_c: np.ndarray,
        x_m: np.ndarray, H_diag: np.ndarray, sig_m: float
    ) -> tuple[np.ndarray, float]:
        Phi_f = _build_volterra_freq_basis(u_m, u_c, x_m, H_diag)
        P = Phi_f.shape[-1]
        # Out-of-sample overfitting gate when >=12 fit symbols are available
        if len(fit_ds) >= 12:
            tr_idx = fit_ds[0::2]
            va_idx = fit_ds[1::2]
            th_cv = _fit_theta(Phi_f[tr_idx].reshape(-1, P), (Y_obs[tr_idx] - Y_mod[tr_idx]).reshape(-1))
            r_va = (Y_obs[va_idx] - Y_mod[va_idx]).reshape(-1)
            pred_va = (Phi_f[va_idx].reshape(-1, P) @ th_cv)
            vb = float(np.mean(np.abs(r_va) ** 2) + 1e-18)
            va = float(np.mean(np.abs(r_va - pred_va) ** 2) + 1e-18)
            oos_db = 10.0 * math.log10(vb / va)
            if oos_db < 0.15:
                return Y_obs, 0.0

        A_tr = Phi_f[fit_ds].reshape(-1, P)
        r_tr = (Y_obs[fit_ds] - Y_mod[fit_ds]).reshape(-1)
        theta = _fit_theta(A_tr, r_tr)
        # Separate Bussgang linear compression (index 0) from pure nonlinear terms (1..P-1)
        # so linear correction uses scalar division (zero X_hat error feedback on failing symbols!)
        lin_eps = float(theta[0] / sig_m)
        if abs(lin_eps) >= 0.25:
            lin_eps = 0.0
            nl_only = np.einsum("skp,p->sk", Phi_f[:, :, 1:], theta[1:])
            Y_cl = Y_obs - nl_only
        else:
            nl_only = np.einsum("skp,p->sk", Phi_f[:, :, 1:], theta[1:])
            Y_cl = (Y_obs - nl_only) / (1.0 + lin_eps)

        var_b = float(np.mean(np.abs(r_tr) ** 2) + 1e-18)
        var_a = float(np.mean(np.abs(Y_cl[fit_ds] - Y_mod[fit_ds]) ** 2) + 1e-18)
        gain_db = 10.0 * math.log10(var_b / var_a)
        if gain_db < 0.15:
            return Y_obs, 0.0
        return Y_cl, gain_db

    Y_cl_L, gL = _solve_lane(Y_obs_L, Y_mod_L, u4_L, u4_R, x4_L, HLL, sig_L)
    Y_cl_R, gR = _solve_lane(Y_obs_R, Y_mod_R, u4_R, u4_L, x4_R, HRR, sig_R)
    avg_g = 0.5 * (gL + gR)
    if avg_g < 0.15:
        return raw_YL, raw_YR, 0.0

    new_YL = [Y_cl_L[ds] * cL[ds] * np.conj(rots[ds]) for ds in range(n_syms)]
    new_YR = [Y_cl_R[ds] * cR[ds] * np.conj(rots[ds]) for ds in range(n_syms)]
    return new_YL, new_YR, round(avg_g, 2)


def apply_causal_preteq_volterra_1sym(
    pre_td_lr: np.ndarray,
    n_fft: int,
    os_fac: int,
    dat_bins: np.ndarray,
    WtL_d: np.ndarray,
    WtR_d: np.ndarray,
    W00_d: np.ndarray,
    W01_d: np.ndarray,
    W10_d: np.ndarray,
    W11_d: np.ndarray,
    thL: np.ndarray,
    thR: np.ndarray,
    sigL: float,
    sigR: float,
    tau_s: float,
    cL_s: complex,
    cR_s: complex,
    mL_s: Any = 1.0,
    mR_s: Any = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply fitted 4-term (He2..He5) Pre-TEQ ADC Volterra cancellation to a single OFDM symbol
    in-place in the equalized data domain (~0.47 ms/sym at N=8192 os=2, zero raw-audio lookahead).
    Uses full-band pre-TEQ time waveform (including 22.5 kHz AIC pilot) so pilot x data IMD cancels."""
    n_os = n_fft * os_fac
    half_in = n_fft // 2 + 1
    FL = np.zeros(n_os // 2 + 1, dtype=np.complex128)
    FR = np.zeros(n_os // 2 + 1, dtype=np.complex128)
    FL[:half_in] = np.fft.rfft(np.asarray(pre_td_lr[:, 0], dtype=np.float64), n=n_fft) * float(os_fac)
    FR[:half_in] = np.fft.rfft(np.asarray(pre_td_lr[:, 1], dtype=np.float64), n=n_fft) * float(os_fac)
    uL = np.fft.irfft(FL, n=n_os) / sigL
    uR = np.fft.irfft(FR, n=n_os) / sigR

    uL2 = uL * uL
    nlL = (
        thL[0] * ((uL2 - 1.0) * 0.7071067811865475)
        + thL[1] * (uL * (uL2 - 3.0) * 0.4082482904638631)
        + thL[2] * ((uL2 * uL2 - 6.0 * uL2 + 3.0) * 0.20412414523193154)
        + thL[3] * (uL * (uL2 * uL2 - 10.0 * uL2 + 15.0) * 0.09128709291752768)
    )
    uR2 = uR * uR
    nlR = (
        thR[0] * ((uR2 - 1.0) * 0.7071067811865475)
        + thR[1] * (uR * (uR2 - 3.0) * 0.4082482904638631)
        + thR[2] * ((uR2 * uR2 - 6.0 * uR2 + 3.0) * 0.20412414523193154)
        + thR[3] * (uR * (uR2 * uR2 - 10.0 * uR2 + 15.0) * 0.09128709291752768)
    )
    rot_s = np.exp((-2.0j * math.pi / float(n_fft)) * tau_s * dat_bins.astype(np.float64))
    inv_os = 1.0 / float(os_fac)
    dYL = (np.fft.rfft(nlL, n=n_os)[dat_bins] * inv_os) * WtL_d * rot_s
    dYR = (np.fft.rfft(nlR, n=n_os)[dat_bins] * inv_os) * WtR_d * rot_s
    duL = W00_d * dYL + W01_d * dYR
    duR = W10_d * dYL + W11_d * dYR
    return (duL / cL_s) * np.conj(mL_s), (duR / cR_s) * np.conj(mR_s)


def fit_causal_preteq_volterra_tiled(
    pre_td_buf: np.ndarray,
    eq_data: np.ndarray,
    xhat_dd: np.ndarray,
    fit_ids: np.ndarray,
    val_ids: np.ndarray,
    n_fft: int,
    dat_bins: np.ndarray,
    WtL_d: np.ndarray,
    WtR_d: np.ndarray,
    W00_d: np.ndarray,
    W01_d: np.ndarray,
    W10_d: np.ndarray,
    W11_d: np.ndarray,
    H_LL_d: np.ndarray,
    H_LR_d: np.ndarray,
    H_RL_d: np.ndarray,
    H_RR_d: np.ndarray,
    cL_arr: np.ndarray,
    cR_arr: np.ndarray,
    slmL_arr: np.ndarray,
    slmR_arr: np.ndarray,
    tau_arr: np.ndarray,
    slm_masks: Optional[np.ndarray],
    min_heldout_gain_db: float = 0.15,
) -> Optional[tuple[np.ndarray, np.ndarray, float, float, int, float]]:
    """Tiled 1-symbol Gram causal Pre-TEQ 4-term (He2..He5) Volterra NLC fitter (<= 3 MB peak RAM,
    ~17 ms on 12 CRC-32-verified symbols at N=8192 os=2). Validates strictly out-of-sample on
    disjoint CRC-32-verified val_ids in the equalized domain; returns None if held-out gain
    < min_heldout_gain_db so linear/flat channels pay zero apply overhead."""
    if len(fit_ids) < 8 or len(val_ids) < 4:
        return None
    os_fac = 2 if n_fft >= 4096 else 4
    n_os = n_fft * os_fac
    half_in = n_fft // 2 + 1
    inv_os = 1.0 / float(os_fac)
    scale_k = 2.0 * math.pi / float(n_fft)
    dat_bins_f = dat_bins.astype(np.float64)

    if not (np.all(np.isfinite(pre_td_buf[fit_ids])) and np.all(np.isfinite(pre_td_buf[val_ids]))):
        return None
    sigL = float(np.std(pre_td_buf[fit_ids, :, 0].astype(np.float64)))
    sigR = float(np.std(pre_td_buf[fit_ids, :, 1].astype(np.float64)))
    if not (math.isfinite(sigL) and math.isfinite(sigR) and sigL > 1e-12 and sigR > 1e-12):
        return None
    P = 4
    GL = np.zeros((P, P), dtype=np.float64)
    rhsL = np.zeros(P, dtype=np.float64)
    GR = np.zeros((P, P), dtype=np.float64)
    rhsR = np.zeros(P, dtype=np.float64)
    FL = np.zeros(n_os // 2 + 1, dtype=np.complex128)
    FR = np.zeros(n_os // 2 + 1, dtype=np.complex128)
    Phi_tmp = np.empty((len(dat_bins), P), dtype=np.complex128)

    for s_i in fit_ids.tolist():
        FL.fill(0.0)
        FR.fill(0.0)
        FL[:half_in] = np.fft.rfft(pre_td_buf[s_i, :, 0].astype(np.float64), n=n_fft) * float(os_fac)
        FR[:half_in] = np.fft.rfft(pre_td_buf[s_i, :, 1].astype(np.float64), n=n_fft) * float(os_fac)
        uL = np.fft.irfft(FL, n=n_os) / sigL
        uR = np.fft.irfft(FR, n=n_os) / sigR

        mL_s = slm_masks[int(slmL_arr[s_i])] if (slm_masks is not None and int(slmL_arr[s_i]) > 0) else 1.0
        mR_s = slm_masks[int(slmR_arr[s_i])] if (slm_masks is not None and int(slmR_arr[s_i]) > 0) else 1.0
        duL = (eq_data[s_i * 2] - xhat_dd[s_i * 2].astype(np.complex128)) * mL_s * cL_arr[s_i]
        duR = (eq_data[s_i * 2 + 1] - xhat_dd[s_i * 2 + 1].astype(np.complex128)) * mR_s * cR_arr[s_i]
        rL_s = H_LL_d * duL + H_LR_d * duR
        rR_s = H_RL_d * duL + H_RR_d * duR
        rot_s = np.exp(-1j * scale_k * float(tau_arr[s_i]) * dat_bins_f)
        wrotL = WtL_d * rot_s
        wrotR = WtR_d * rot_s

        uL2 = uL * uL
        Phi_tmp[:, 0] = (np.fft.rfft((uL2 - 1.0) * 0.7071067811865475, n=n_os)[dat_bins] * inv_os) * wrotL
        Phi_tmp[:, 1] = (np.fft.rfft(uL * (uL2 - 3.0) * 0.4082482904638631, n=n_os)[dat_bins] * inv_os) * wrotL
        Phi_tmp[:, 2] = (np.fft.rfft((uL2 * uL2 - 6.0 * uL2 + 3.0) * 0.20412414523193154, n=n_os)[dat_bins] * inv_os) * wrotL
        Phi_tmp[:, 3] = (np.fft.rfft(uL * (uL2 * uL2 - 10.0 * uL2 + 15.0) * 0.09128709291752768, n=n_os)[dat_bins] * inv_os) * wrotL
        GL += np.real(Phi_tmp.conj().T @ Phi_tmp)
        rhsL += np.real(Phi_tmp.conj().T @ rL_s)

        uR2 = uR * uR
        Phi_tmp[:, 0] = (np.fft.rfft((uR2 - 1.0) * 0.7071067811865475, n=n_os)[dat_bins] * inv_os) * wrotR
        Phi_tmp[:, 1] = (np.fft.rfft(uR * (uR2 - 3.0) * 0.4082482904638631, n=n_os)[dat_bins] * inv_os) * wrotR
        Phi_tmp[:, 2] = (np.fft.rfft((uR2 * uR2 - 6.0 * uR2 + 3.0) * 0.20412414523193154, n=n_os)[dat_bins] * inv_os) * wrotR
        Phi_tmp[:, 3] = (np.fft.rfft(uR * (uR2 * uR2 - 10.0 * uR2 + 15.0) * 0.09128709291752768, n=n_os)[dat_bins] * inv_os) * wrotR
        GR += np.real(Phi_tmp.conj().T @ Phi_tmp)
        rhsR += np.real(Phi_tmp.conj().T @ rR_s)

    if not (
        np.all(np.isfinite(GL))
        and np.all(np.isfinite(rhsL))
        and np.all(np.isfinite(GR))
        and np.all(np.isfinite(rhsR))
    ):
        return None
    try:
        thL = np.linalg.solve(GL + (1e-5 * float(np.mean(np.diag(GL)) + 1e-18)) * np.eye(P), rhsL)
        thR = np.linalg.solve(GR + (1e-5 * float(np.mean(np.diag(GR)) + 1e-18)) * np.eye(P), rhsR)
    except np.linalg.LinAlgError:
        return None
    if not (np.all(np.isfinite(thL)) and np.all(np.isfinite(thR))):
        return None

    # Strict disjoint held-out validation in equalized domain!
    mse_pre = 0.0
    mse_post = 0.0
    for s_v in val_ids.tolist():
        mL_v = slm_masks[int(slmL_arr[s_v])] if (slm_masks is not None and int(slmL_arr[s_v]) > 0) else 1.0
        mR_v = slm_masks[int(slmR_arr[s_v])] if (slm_masks is not None and int(slmR_arr[s_v]) > 0) else 1.0
        d_eqL, d_eqR = apply_causal_preteq_volterra_1sym(
            pre_td_buf[s_v], n_fft, os_fac, dat_bins, WtL_d, WtR_d,
            W00_d, W01_d, W10_d, W11_d, thL, thR, sigL, sigR,
            float(tau_arr[s_v]), complex(cL_arr[s_v]), complex(cR_arr[s_v]), mL_v, mR_v,
        )
        xL_v = xhat_dd[s_v * 2].astype(np.complex128)
        xR_v = xhat_dd[s_v * 2 + 1].astype(np.complex128)
        eL_v = eq_data[s_v * 2]
        eR_v = eq_data[s_v * 2 + 1]
        mse_pre += float(np.mean(np.abs(eL_v - xL_v) ** 2) + np.mean(np.abs(eR_v - xR_v) ** 2))
        mse_post += float(np.mean(np.abs((eL_v - d_eqL) - xL_v) ** 2) + np.mean(np.abs((eR_v - d_eqR) - xR_v) ** 2))

    if not (math.isfinite(mse_pre) and math.isfinite(mse_post) and mse_post > 0.0 and mse_post < mse_pre):
        return None
    val_gain_db = float(10.0 * math.log10((mse_pre + 1e-18) / (mse_post + 1e-18)))
    if not (math.isfinite(val_gain_db) and val_gain_db >= min_heldout_gain_db):
        return None
    return thL, thR, sigL, sigR, os_fac, round(val_gain_db, 2)


# =============================================================================
# 4b. v1.1a+ SF1 Sub-Symbol Clock-Warp & Peak-Guard DSP Primitives
#     - true_peak_4x: exact 4x-oversampled continuous-time true peak
#     - build_aic_guard_well: Orthogonal Active Interference Cancellation around 22.5 kHz pilot
#     - extract_brickwall_clock_pilot: Pass-1 100% data-free brickwall LP clock-pilot pre-warp
#     - subsymbol_matched_filter_warp: Pass-2 187.5 Hz joint L+R 257-tap Wiener matched-filter warp
# =============================================================================

_VDSP_RX_LOCK = threading.Lock()
_LIB_VDSP_RX: Optional[ctypes.CDLL] = None


def load_vdsp_stream_rx_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """Auto-compile (with -framework Accelerate) and load Track-1 libvdsp_stream_rx.dylib."""
    global _LIB_VDSP_RX
    with _VDSP_RX_LOCK:
        if _LIB_VDSP_RX is not None and not force_rebuild:
            return _LIB_VDSP_RX
        here = Path(__file__).resolve().parent
        src = here / "vdsp_stream_rx.c"
        if not src.exists():
            raise FileNotFoundError(f"vdsp_stream_rx.c not found at {src}")
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = here / f"libvdsp_stream_rx{ext}"
        need_build = force_rebuild or (not lib_path.exists()) or (src.stat().st_mtime > lib_path.stat().st_mtime)
        if need_build:
            tmp_path = here / f".libvdsp_stream_rx.{os.getpid()}.tmp{ext}"
            cmd = [
                "clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Werror",
                "-fno-math-errno", "-fno-trapping-math",
                "-shared", "-fPIC", "-pthread",
                str(src), "-o", str(tmp_path),
                "-framework", "Accelerate", "-lm",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise RuntimeError(f"Failed to compile vdsp_stream_rx.c:\n{res.stderr}")
            os.replace(tmp_path, lib_path)

        lib = ctypes.CDLL(str(lib_path))
        c_vp = ctypes.c_void_p
        c_sz = ctypes.c_size_t
        c_i32 = ctypes.c_int32
        c_i64 = ctypes.c_int64
        c_u64 = ctypes.c_uint64
        c_f32p = ctypes.POINTER(ctypes.c_float)
        c_f64 = ctypes.c_double
        c_f64p = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)

        # SPSC StereoRing
        lib.ring_struct_size.argtypes = []
        lib.ring_struct_size.restype = c_sz
        lib.ring_create.argtypes = [c_sz]
        lib.ring_create.restype = c_vp
        lib.ring_destroy.argtypes = [c_vp]
        lib.ring_destroy.restype = None
        lib.ring_capacity.argtypes = [c_vp]
        lib.ring_capacity.restype = c_sz
        lib.ring_wr_pos.argtypes = [c_vp]
        lib.ring_wr_pos.restype = c_sz
        lib.ring_rd_pos.argtypes = [c_vp]
        lib.ring_rd_pos.restype = c_sz
        lib.ring_dropped_frames.argtypes = [c_vp]
        lib.ring_dropped_frames.restype = c_u64
        lib.ring_overflow_events.argtypes = [c_vp]
        lib.ring_overflow_events.restype = c_u64
        lib.ring_available.argtypes = [c_vp]
        lib.ring_available.restype = c_sz
        lib.ring_free_space.argtypes = [c_vp]
        lib.ring_free_space.restype = c_sz
        lib.ring_push_interleaved.argtypes = [c_vp, c_f64p, c_sz]
        lib.ring_push_interleaved.restype = c_sz
        lib.ring_push_interleaved_f32.argtypes = [c_vp, c_f32p, c_sz]
        lib.ring_push_interleaved_f32.restype = c_sz
        lib.ring_read_window.argtypes = [c_vp, c_sz, c_sz, c_f64p, c_sz]
        lib.ring_read_window.restype = c_sz
        lib.ring_read_abs_window.argtypes = [c_vp, c_sz, c_sz, c_f64p]
        lib.ring_read_abs_window.restype = c_sz
        lib.ring_consume.argtypes = [c_vp, c_sz]
        lib.ring_consume.restype = c_sz
        lib.ring_advance_to.argtypes = [c_vp, c_sz]
        lib.ring_advance_to.restype = c_sz

        # vDSP RFFT & MIMO EQ & Gather
        lib.vdsp_rfft_exact.argtypes = [c_f64p, c_i32, c_f64p, c_f64p]
        lib.vdsp_rfft_exact.restype = c_i32
        lib.vdsp_rfft_exact_c128.argtypes = [c_f64p, c_i32, c_f64p]
        lib.vdsp_rfft_exact_c128.restype = c_i32
        lib.mimo_eq_bins_f64.argtypes = [
            c_f64p, c_f64p, c_f64p, c_f64p, c_f64p, c_f64p, c_i32,
            c_f64p, c_f64p, c_f64p, c_f64p, c_f64p,
        ]
        lib.mimo_eq_bins_f64.restype = c_i32
        lib.vdsp_batch_rfft_mimo_eq_f64.argtypes = [
            c_f64p, c_i64, c_i64p, c_i32, c_i32,
            c_i32p, c_i32,
            c_f64p, c_f64p, c_f64p, c_f64p,
            c_i32p, c_i32,
            c_f64p, c_f64p, c_f64p,
            c_i32,
            c_f64p, c_f64p, c_f64p, c_f64p,
        ]
        lib.vdsp_batch_rfft_mimo_eq_f64.restype = c_i32
        lib.vdsp_batch_rfft_mimo_eq_tracked_f64.argtypes = [
            c_f64p, c_i64, c_i64p, c_f64p, c_i32, c_i32,
            c_i32p, c_i32,
            c_i32p, c_i32,
            c_i32p, c_i32,
            c_f64p, c_f64p, c_f64p, c_f64p,
            c_f64p, c_f64p, c_f64p, c_f64p,
            c_f64p, c_f64p,
            c_i32, c_i32,
            c_f64p, c_f64p, c_f64p, c_f64p, c_f64p,
            c_f64p, c_f64p, c_f64p, c_i32p, c_i32p,
        ]
        lib.vdsp_batch_rfft_mimo_eq_tracked_f64.restype = c_i32
        lib.vdsp_gather_pas_cws_f32.argtypes = [
            c_f64p, c_f64p, c_i64, c_i64,
            c_i32p, c_i32p, c_i32, c_i32, c_i32, c_f64,
            c_f32p, c_f32p,
        ]
        lib.vdsp_gather_pas_cws_f32.restype = c_i32
        lib.vdsp_batch_rfft_stereo_bins_f64.argtypes = [
            c_f64p, c_i64, c_i64p, c_i32, c_i32,
            c_i32p, c_i32, c_i32, c_f64p, c_f64p,
        ]
        lib.vdsp_batch_rfft_stereo_bins_f64.restype = c_i32
        lib.vdsp_apply_iir_teq_stereo_f64.argtypes = [
            c_f64p, c_i64, c_i32, c_f64, c_f64, c_f64,
            c_f64p, c_f64p, c_i32, c_f64p,
        ]
        lib.vdsp_apply_iir_teq_stereo_f64.restype = c_i32
        c_szp = ctypes.POINTER(c_sz)
        lib.stream_rx_ingest_from_ring.argtypes = [
            c_vp, c_vp, c_szp, c_sz, c_f64p, c_sz, c_i64p, c_f32p, c_sz, c_sz,
        ]
        lib.stream_rx_ingest_from_ring.restype = c_i64

        # Causal 2-Stage Polyphase 22.5 kHz Pilot Tracker
        lib.pilot_tracker_struct_size.argtypes = []
        lib.pilot_tracker_struct_size.restype = c_sz
        lib.pilot_tracker_create.argtypes = [c_f64, c_f64, c_f64, c_f64]
        lib.pilot_tracker_create.restype = c_vp
        lib.pilot_tracker_destroy.argtypes = [c_vp]
        lib.pilot_tracker_destroy.restype = None
        lib.pilot_tracker_group_delay_samples.argtypes = []
        lib.pilot_tracker_group_delay_samples.restype = c_i32
        lib.pilot_tracker_push_block_ex.argtypes = [c_vp, c_f64p, c_sz, c_f64p, c_f64p, c_sz]
        lib.pilot_tracker_push_block_ex.restype = c_i64
        lib.pilot_tracker_push_block.argtypes = [c_vp, c_f64p, c_sz, c_f64p, c_sz]
        lib.pilot_tracker_push_block.restype = c_i64
        lib.pilot_tracker_push_block_f32.argtypes = [c_vp, c_f32p, c_sz, c_f64p, c_sz]
        lib.pilot_tracker_push_block_f32.restype = c_i64
        lib.pilot_tracker_flush.argtypes = [c_vp, c_f64p, c_sz]
        lib.pilot_tracker_flush.restype = c_i64
        lib.pilot_tracker_get_stats.argtypes = [c_vp, c_f64p, c_f64p, c_f64p, c_i32p, c_u64p, c_i64p]
        lib.pilot_tracker_get_stats.restype = c_i32
        lib.pilot_tracker_run_causal_f64.argtypes = [
            c_f64p, c_sz, c_f64, c_f64, c_f64, c_f64, c_sz, c_i64,
            c_f64p, c_f64p, c_f64p, c_f64p,
        ]
        lib.pilot_tracker_run_causal_f64.restype = c_i32

        _LIB_VDSP_RX = lib
        return lib


def vdsp_rfft_c128(x: np.ndarray, n_fft: int) -> np.ndarray:
    """Exact double-precision RFFT via Apple Accelerate vDSP_fft_zroptD (< 2e-15 parity vs np.fft.rfft)."""
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    if x_c.ndim != 1 or len(x_c) != n_fft:
        return np.fft.rfft(x_c, n=n_fft)
    lib = load_vdsp_stream_rx_lib()
    out = np.empty(n_fft // 2 + 1, dtype=np.complex128)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    rc = int(lib.vdsp_rfft_exact_c128(
        x_c.ctypes.data_as(c_f64p), ctypes.c_int32(n_fft), out.ctypes.data_as(c_f64p)
    ))
    if rc != 0:
        return np.fft.rfft(x_c, n=n_fft)
    return out


def vdsp_batch_rfft_stereo_bins(
    rx_lr: np.ndarray,
    sym_i0: np.ndarray,
    n_fft: int,
    bins: np.ndarray,
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch pthread vDSP_fft_zroptD stereo bin extraction -> (YL[n_syms, n_bins], YR[n_syms, n_bins]) complex128."""
    lib = load_vdsp_stream_rx_lib()
    rx_c = np.ascontiguousarray(rx_lr, dtype=np.float64)
    i0_c = np.ascontiguousarray(sym_i0, dtype=np.int64)
    bins_c = np.ascontiguousarray(bins, dtype=np.int32)
    n_syms = len(i0_c)
    n_bins = len(bins_c)
    yl = np.empty((n_syms, n_bins), dtype=np.complex128)
    yr = np.empty((n_syms, n_bins), dtype=np.complex128)
    if n_syms == 0:
        return yl, yr
    nt = max(1, min(n_syms, n_threads if n_threads > 0 else min(12, os.cpu_count() or 8)))
    c_f64p = ctypes.POINTER(ctypes.c_double)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    rc = int(lib.vdsp_batch_rfft_stereo_bins_f64(
        rx_c.ctypes.data_as(c_f64p), ctypes.c_int64(len(rx_c)),
        i0_c.ctypes.data_as(c_i64p), ctypes.c_int32(n_syms), ctypes.c_int32(n_fft),
        bins_c.ctypes.data_as(c_i32p), ctypes.c_int32(n_bins), ctypes.c_int32(nt),
        yl.ctypes.data_as(c_f64p), yr.ctypes.data_as(c_f64p),
    ))
    if rc != 0:
        raise RuntimeError(f"vdsp_batch_rfft_stereo_bins_f64 failed (rc={rc})")
    return yl, yr


def vdsp_apply_iir_teq_stereo(
    rx_lr: np.ndarray,
    use_iir: bool = False,
    b0: float = 1.0,
    b1: float = 0.0,
    a1: float = 0.0,
    wL_fir: Optional[np.ndarray] = None,
    wR_fir: Optional[np.ndarray] = None,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fused C99 NEON 1-pole causal IIR + centered <=64-tap stereo FIR TEQ (safe in-place)."""
    lib = load_vdsp_stream_rx_lib()
    rx_c = np.ascontiguousarray(rx_lr, dtype=np.float64)
    if rx_c.ndim != 2 or rx_c.shape[1] != 2:
        raise ValueError(f"vdsp_apply_iir_teq_stereo expects (N, 2), got {rx_c.shape}")
    out_c = rx_c if (out is rx_lr and rx_c is rx_lr) else (
        out if (out is not None and out.shape == rx_c.shape and out.dtype == np.float64 and out.flags.c_contiguous)
        else np.empty_like(rx_c)
    )
    wL_c = np.ascontiguousarray(wL_fir, dtype=np.float64) if wL_fir is not None else None
    wR_c = np.ascontiguousarray(wR_fir, dtype=np.float64) if wR_fir is not None else None
    n_taps = int(len(wL_c) if wL_c is not None else (len(wR_c) if wR_c is not None else 0))
    c_f64p = ctypes.POINTER(ctypes.c_double)
    rc = int(lib.vdsp_apply_iir_teq_stereo_f64(
        rx_c.ctypes.data_as(c_f64p), ctypes.c_int64(len(rx_c)),
        ctypes.c_int32(1 if use_iir else 0),
        ctypes.c_double(b0), ctypes.c_double(b1), ctypes.c_double(a1),
        wL_c.ctypes.data_as(c_f64p) if wL_c is not None else c_f64p(),
        wR_c.ctypes.data_as(c_f64p) if wR_c is not None else c_f64p(),
        ctypes.c_int32(n_taps),
        out_c.ctypes.data_as(c_f64p),
    ))
    if rc != 0:
        raise RuntimeError(f"vdsp_apply_iir_teq_stereo_f64 failed (rc={rc})")
    return out_c


class StereoRing:
    """Lock-free C11 SPSC power-of-two stereo ring buffer backed by vdsp_stream_rx.c."""

    def __init__(self, cap_frames: int = 131072):
        cap = 1
        while cap < int(cap_frames):
            cap <<= 1
        self.lib = load_vdsp_stream_rx_lib()
        self._ptr = self.lib.ring_create(ctypes.c_size_t(cap))
        if not self._ptr:
            raise MemoryError(f"ring_create({cap}) failed")
        self.cap_frames = cap
        self._lock = threading.Lock()
        self._pins = 0
        self._close_pending = False

    def pin_producer(self) -> int:
        """Pin underlying C StereoRing pointer so ring_destroy cannot run while a C RT/worker thread uses it."""
        with self._lock:
            if not self._ptr or self._close_pending:
                raise ValueError("StereoRing is closed")
            self._pins += 1
            return int(self._ptr)

    def unpin_producer(self) -> None:
        """Release a producer/consumer pin; destroys the ring safely if close() was deferred."""
        ptr_to_free = None
        with self._lock:
            if self._pins > 0:
                self._pins -= 1
            if self._pins == 0 and self._close_pending and self._ptr:
                ptr_to_free = self._ptr
                self._ptr = None
                self._close_pending = False
        if ptr_to_free:
            self.lib.ring_destroy(ptr_to_free)

    def close(self) -> None:
        ptr_to_free = None
        lock = getattr(self, "_lock", None)
        if lock is None:
            if getattr(self, "_ptr", None):
                self.lib.ring_destroy(self._ptr)
                self._ptr = None
            return
        with lock:
            if not getattr(self, "_ptr", None):
                return
            if self._pins > 0:
                # Defer C ring_destroy until every active RT/worker pin detaches (eliminates UAF!).
                self._close_pending = True
                return
            ptr_to_free = self._ptr
            self._ptr = None
            self._close_pending = False
        if ptr_to_free:
            self.lib.ring_destroy(ptr_to_free)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def push_f64(self, frames_lr: np.ndarray) -> int:
        arr = np.ascontiguousarray(frames_lr, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"StereoRing expects (N, 2), got {arr.shape}")
        if arr.shape[0] == 0:
            return 0
        return int(self.lib.ring_push_interleaved(
            self._ptr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.c_size_t(arr.shape[0])
        ))

    def push_f32(self, frames_lr: np.ndarray) -> int:
        arr = np.ascontiguousarray(frames_lr, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"StereoRing expects (N, 2), got {arr.shape}")
        if arr.shape[0] == 0:
            return 0
        return int(self.lib.ring_push_interleaved_f32(
            self._ptr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_size_t(arr.shape[0])
        ))

    @property
    def wr_pos(self) -> int:
        return int(self.lib.ring_wr_pos(self._ptr))

    @property
    def rd_pos(self) -> int:
        return int(self.lib.ring_rd_pos(self._ptr))

    @property
    def available(self) -> int:
        return int(self.lib.ring_available(self._ptr))

    @property
    def dropped_frames(self) -> int:
        return int(self.lib.ring_dropped_frames(self._ptr))

    @property
    def overflow_events(self) -> int:
        return int(self.lib.ring_overflow_events(self._ptr))

    def read_abs_window(self, abs_start: int, n_frames: int, dst: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if dst is None or dst.shape != (n_frames, 2) or dst.dtype != np.float64 or not dst.flags.c_contiguous:
            out = np.empty((n_frames, 2), dtype=np.float64)
        else:
            out = dst
        got = int(self.lib.ring_read_abs_window(
            self._ptr, ctypes.c_size_t(abs_start), ctypes.c_size_t(n_frames),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ))
        return out if got == n_frames else None

    def advance_to(self, new_rd: int) -> int:
        return int(self.lib.ring_advance_to(self._ptr, ctypes.c_size_t(new_rd)))


class CausalPilotTracker:
    """Causal 2-stage polyphase 22.5 kHz brickwall clock-pilot tracker (50.0 ms exact linear GD @ 48 kHz)."""

    def __init__(self, fs: float = 48000.0, f_pil: float = 22500.0, f_pass: float = 90.0, f_stop: float = 118.0):
        self.lib = load_vdsp_stream_rx_lib()
        self._ptr = self.lib.pilot_tracker_create(
            ctypes.c_double(fs), ctypes.c_double(f_pil), ctypes.c_double(f_pass), ctypes.c_double(f_stop)
        )
        if not self._ptr:
            raise RuntimeError("pilot_tracker_create failed")
        self.group_delay = int(self.lib.pilot_tracker_group_delay_samples())

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self.lib.pilot_tracker_destroy(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def push_block(self, rx_lr: np.ndarray, tau_out: np.ndarray) -> int:
        arr = np.ascontiguousarray(rx_lr, dtype=np.float64)
        out = np.ascontiguousarray(tau_out, dtype=np.float64)
        return int(self.lib.pilot_tracker_push_block(
            self._ptr,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_size_t(arr.shape[0]),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_size_t(out.shape[0]),
        ))

    def flush(self, tau_out: np.ndarray) -> int:
        out = np.ascontiguousarray(tau_out, dtype=np.float64)
        return int(self.lib.pilot_tracker_flush(
            self._ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_size_t(out.shape[0]),
        ))

    def stats(self) -> tuple[float, float, float, int, int, int]:
        pil_ns = ctypes.c_double(0.0)
        ppm = ctypes.c_double(0.0)
        rx_db = ctypes.c_double(-120.0)
        gd = ctypes.c_int32(0)
        n_in = ctypes.c_uint64(0)
        n_em = ctypes.c_int64(0)
        rc = int(self.lib.pilot_tracker_get_stats(
            self._ptr, ctypes.byref(pil_ns), ctypes.byref(ppm), ctypes.byref(rx_db),
            ctypes.byref(gd), ctypes.byref(n_in), ctypes.byref(n_em),
        ))
        if rc != 0:
            raise RuntimeError(f"pilot_tracker_get_stats failed (rc={rc})")
        return float(pil_ns.value), float(ppm.value), float(rx_db.value), int(gd.value), int(n_in.value), int(n_em.value)


_AIC_WELL_CACHE: dict[tuple, dict] = {}


def kaiser_sinc_warp_f64(
    x: np.ndarray,
    t_query: np.ndarray,
    n_taps: int = 96,
    n_phases: int = 256,
    beta: float = 10.0,
    n_threads: int = 0,
) -> np.ndarray:
    """Thread-safe C99 NEON+pthread polyphase Kaiser-sinc resampler (1D float64, <1e-14 parity vs NumPy)."""
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    tq_c = np.ascontiguousarray(t_query, dtype=np.float64)
    if x_c.ndim != 1 or tq_c.ndim != 1:
        raise ValueError(f"kaiser_sinc_warp_f64 expects 1D arrays, got x={x_c.shape}, t_query={tq_c.shape}")
    n_in = int(x_c.shape[0])
    n_out = int(tq_c.shape[0])
    out = np.empty(n_out, dtype=np.float64)
    if n_out == 0:
        return out
    nt = int(n_threads) if n_threads > 0 else (1 if n_out < 16384 else min(12, os.cpu_count() or 8))
    lib = load_mlc_v2_lib()
    c_f64p = ctypes.POINTER(ctypes.c_double)
    rc = int(lib.kaiser_sinc_warp_f64(
        x_c.ctypes.data_as(c_f64p), ctypes.c_int64(n_in),
        tq_c.ctypes.data_as(c_f64p), ctypes.c_int64(n_out),
        ctypes.c_int32(n_taps), ctypes.c_int32(n_phases), ctypes.c_double(beta),
        ctypes.c_int32(nt), out.ctypes.data_as(c_f64p),
    ))
    if rc != 0:
        raise RuntimeError(f"kaiser_sinc_warp_f64 failed (rc={rc})")
    return out


def kaiser_sinc_warp_stereo_f64(
    x_lr: np.ndarray,
    t_query: np.ndarray,
    n_taps: int = 96,
    n_phases: int = 256,
    beta: float = 10.0,
    n_threads: int = 0,
) -> np.ndarray:
    """Thread-safe C99 NEON+pthread single-pass stereo (N,2) polyphase Kaiser-sinc resampler."""
    x_c = np.ascontiguousarray(x_lr, dtype=np.float64)
    tq_c = np.ascontiguousarray(t_query, dtype=np.float64)
    if x_c.ndim != 2 or x_c.shape[1] != 2 or tq_c.ndim != 1:
        raise ValueError(f"kaiser_sinc_warp_stereo_f64 expects (N,2) & (M,), got x={x_c.shape}, t_query={tq_c.shape}")
    n_in = int(x_c.shape[0])
    n_out = int(tq_c.shape[0])
    out = np.empty((n_out, 2), dtype=np.float64)
    if n_out == 0:
        return out
    nt = int(n_threads) if n_threads > 0 else (1 if n_out < 16384 else min(12, os.cpu_count() or 8))
    lib = load_mlc_v2_lib()
    c_f64p = ctypes.POINTER(ctypes.c_double)
    rc = int(lib.kaiser_sinc_warp_stereo_f64(
        x_c.ctypes.data_as(c_f64p), ctypes.c_int64(n_in),
        tq_c.ctypes.data_as(c_f64p), ctypes.c_int64(n_out),
        ctypes.c_int32(n_taps), ctypes.c_int32(n_phases), ctypes.c_double(beta),
        ctypes.c_int32(nt), out.ctypes.data_as(c_f64p),
    ))
    if rc != 0:
        raise RuntimeError(f"kaiser_sinc_warp_stereo_f64 failed (rc={rc})")
    return out


def true_peak_4x(sig: np.ndarray, max_samples: int = 0) -> float:
    """Compute exact 4x-oversampled continuous-time true peak amplitude (linear, mono or stereo)."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if max_samples > 0 and len(arr) > max_samples:
        arr = arr[:max_samples]
    n = len(arr)
    chunk = 65536
    ov = 64
    if n <= chunk:
        up = signal.resample_poly(arr, 4, 1, axis=0)
        return float(np.max(np.abs(up)))
    pk = 0.0
    pos = 0
    while pos < n:
        lo = max(0, pos - ov)
        hi = min(n, pos + chunk + ov)
        up = signal.resample_poly(arr[lo:hi], 4, 1, axis=0)
        trim_lo = (pos - lo) * 4
        trim_hi = len(up) - (hi - min(n, pos + chunk)) * 4
        val = float(np.max(np.abs(up[trim_lo:trim_hi])))
        if val > pk:
            pk = val
        pos += chunk
    return pk


def build_aic_guard_well(
    n_fft: int,
    n_cp: int,
    active_bins: np.ndarray,
    fs: int = 48_000,
    f_pil: float = 22_500.0,
    g_half: int = 8,
    f_notch_half: float = 115.0,
    n_notch: int = 35,
    ridge: float = 1e-6,
) -> dict:
    """Precompute Orthogonal Active Interference Cancellation (AIC) Guard-Well matrix for rectangular CP-OFDM.

    Places cancellation tones strictly on empty integer guard bins around k_pil = round(f_pil * n_fft / fs)
    disjoint from active_bins -> machine-epsilon orthogonality (self_ISI < 1e-11) on ALL active_bins at RX,
    while crushing rectangular-window sinc sidelobes inside [f_pil - f_notch_half, f_pil + f_notch_half] to <-95 dBFS!
    """
    ab = np.asarray(active_bins, dtype=np.int32)
    key = (
        int(n_fft), int(n_cp), int(fs), round(float(f_pil), 3),
        int(g_half), round(float(f_notch_half), 3), int(n_notch), float(ridge),
        int(ab[0]), int(ab[-1]), int(len(ab)),
    )
    cached = _AIC_WELL_CACHE.get(key)
    if cached is not None:
        return cached

    k_pil = int(round(f_pil * n_fft / float(fs)))
    raw_g = np.arange(max(1, k_pil - g_half), min(n_fft // 2, k_pil + g_half + 1), dtype=np.int32)
    guard_bins = raw_g[~np.isin(raw_g, ab)]
    if len(guard_bins) < 3:
        raise ValueError(f"Insufficient disjoint AIC guard bins around k_pil={k_pil} (got {len(guard_bins)})")

    f_grid = f_pil + np.linspace(-f_notch_half, f_notch_half, n_notch, dtype=np.float64)
    w_m = 2.0 * math.pi * f_grid / float(fs)  # (M,)
    n_idx = np.arange(-n_cp, n_fft, dtype=np.float64)  # CP-OFDM symbol samples [-n_cp .. n_fft-1]

    def _dtft_real_basis(bins: np.ndarray) -> np.ndarray:
        """Return (2*M, 2*len(bins)) real matrix mapping [Re(X); Im(X)] -> [Re(S(w_m)); Im(S(w_m))]."""
        # Exact closed-form geometric series sum_{n=-n_cp}^{N-1} exp(j*d*n) / N (O(M*K), zero N-sample outer loop!)
        L = float(n_fft + n_cp)
        wk = (2.0 * math.pi / float(n_fft)) * bins.astype(np.float64)  # (K,)
        dp = wk[None, :] - w_m[:, None]   # +freq exponent
        dm = -wk[None, :] - w_m[:, None]  # -freq conjugate image exponent

        def _geom(d: np.ndarray) -> np.ndarray:
            half_d = 0.5 * d
            s_den = np.sin(half_d)
            small = np.abs(s_den) < 1e-12
            safe_den = np.where(small, 1.0, s_den)
            ratio = np.where(small, L, np.sin(0.5 * L * d) / safe_den)
            phase = np.exp(1j * 0.5 * (n_fft - 1 - n_cp) * d)
            return (ratio * phase) / float(n_fft)

        Dp = _geom(dp)
        Dm = _geom(dm)
        # Re(X[k]) contributes Dp + Dm; Im(X[k]) contributes j*(Dp - Dm)
        C_re = Dp + Dm
        C_im = 1j * (Dp - Dm)
        M_f = len(w_m)
        K_b = len(bins)
        A = np.empty((2 * M_f, 2 * K_b), dtype=np.float64)
        A[:M_f, :K_b] = C_re.real
        A[:M_f, K_b:] = C_im.real
        A[M_f:, :K_b] = C_re.imag
        A[M_f:, K_b:] = C_im.imag
        return A

    # Silence unused lint check on n_idx while keeping formula self-documenting
    _ = n_idx
    A_g = _dtft_real_basis(guard_bins)  # (2M, 2G)
    A_d = _dtft_real_basis(ab)          # (2M, 2K)
    GtG = A_g.T @ A_g
    reg = float(ridge) * (float(np.mean(np.diag(GtG))) + 1e-18)
    # Solve (A_g^T A_g + reg I) X_g = -A_g^T A_d X_d -> M_map = -(GtG + reg I)^{-1} (A_g^T A_d)
    M_map = -linalg.solve(GtG + reg * np.eye(GtG.shape[0]), A_g.T @ A_d, assume_a="pos")  # (2G, 2K)

    well = {
        "n_fft": int(n_fft),
        "n_cp": int(n_cp),
        "fs": int(fs),
        "f_pil": float(f_pil),
        "k_pil": k_pil,
        "guard_bins": guard_bins,
        "M_map": np.ascontiguousarray(M_map, dtype=np.float64),  # (2G, 2K)
        "n_guard": len(guard_bins),
    }
    _AIC_WELL_CACHE[key] = well
    return well


def apply_aic_guard_well_batch(X_active_batch: np.ndarray, well: dict) -> np.ndarray:
    """Compute orthogonal AIC guard-bin spectra (S, n_guard) complex128 for a batch (S, K) in ONE BLAS DGEMM."""
    S, K = X_active_batch.shape
    xr = np.empty((S, 2 * K), dtype=np.float64)
    xr[:, :K] = X_active_batch.real
    xr[:, K:] = X_active_batch.imag
    yg = xr @ well["M_map"].T  # (S, 2G)
    G = well["n_guard"]
    return yg[:, :G] + 1j * yg[:, G:]


def extract_brickwall_clock_pilot(
    rx: np.ndarray,
    start_s: int,
    seg_len: int,
    fs: int = 48_000,
    f_pil: float = 22_500.0,
    f_pass: float = 90.0,
    f_stop: float = 118.0,
    ref_offset: int = 0,
) -> tuple[np.ndarray, float, float, float]:
    """Pass-1 100% data-free brickwall LP continuous clock-pilot extractor (stereo common-mode).

    Detrends bulk SCO frequency offset + reflects boundaries before FFT brickwall LP so circular
    Gibbs ringing is <0.1 ns even on short packets and +/-1000 ppm links.
    Returns (d_pil_samples[seg_len], pil_floor_ns, est_ppm, pil_rx_dbfs).
    """
    arr = np.asarray(rx, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    lo = max(0, int(start_s))
    hi = min(len(arr), int(start_s + seg_len))
    seg = arr[lo:hi]
    n_seg = len(seg)
    if n_seg < 512:
        return np.zeros(n_seg, dtype=np.float64), 999.0, 0.0, -120.0

    # Periodic 32-sample mix LUT when f_pil*32/fs is exact integer (22.5k@48k, 45k@96k, 90k@192k)
    p_rat = f_pil * 32.0 / float(fs)
    if abs(p_rat - round(p_rat)) < 1e-12:
        lut32 = np.exp(-1j * 2.0 * math.pi * f_pil * np.arange(32, dtype=np.float64) / float(fs))
        mix = np.resize(lut32, n_seg)
    else:
        mix = np.exp(-1j * 2.0 * math.pi * f_pil * np.arange(n_seg, dtype=np.float64) / float(fs))

    # Coarse interior bulk carrier frequency offset (handles large SCO without circular boundary phase jump!)
    m_in_lo = min(n_seg // 8, 2048)
    m_in_hi = max(m_in_lo + 256, n_seg - m_in_lo)
    # Pre-decimated coarse phase diff inside the +-130 Hz AIC notch (dec=512 @ 48k -> +-2083 ppm range, zero OFDM alias!)
    dec = min(512 * max(1, int(round(float(fs) / 48_000.0))), max(32, (m_in_hi - m_in_lo) // 16))
    n_dec = (m_in_hi - m_in_lo) // dec
    if n_dec >= 16:
        m_sub = mix[m_in_lo : m_in_lo + n_dec * dec]
        bL = (seg[m_in_lo : m_in_lo + n_dec * dec, 0] * m_sub).reshape(n_dec, dec).mean(axis=1)
        bR = (seg[m_in_lo : m_in_lo + n_dec * dec, 1] * m_sub).reshape(n_dec, dec).mean(axis=1)
        c_step = complex(np.vdot(bL[:-1], bL[1:]) + np.vdot(bR[:-1], bR[1:]))
        w_bulk = float(np.angle(c_step)) / float(dec)  # rad/sample
    else:
        w_bulk = 0.0

    # Fuse mix * bulk-SCO derotation into one complex carrier (saves 2 full-length intermediate buffers)
    mix_d = mix * np.exp(-1j * w_bulk * np.arange(n_seg, dtype=np.float64)) if w_bulk != 0.0 else mix
    zLR = np.empty((2, n_seg), dtype=np.complex128)
    zLR[0] = seg[:, 0] * mix_d
    zLR[1] = seg[:, 1] * mix_d

    # Exact forward-only double-boxcar pre-filter nulls -2*f_pil conjugate image (3 kHz @ 48k -> period 16)
    # BEFORE mirror reflection so endpoint reflection creates zero conjugate-image slope corner!
    f_img = abs(((2.0 * f_pil + float(fs) / 2.0) % float(fs)) - float(fs) / 2.0)
    per = max(2, int(round(float(fs) / max(f_img, 1.0))))
    h_tri = per - 1
    inv_p = 1.0 / float(per)
    cs = np.empty((2, n_seg + 2 * per), dtype=np.complex128)
    cs[:, :per] = 0.0
    np.cumsum(zLR, axis=1, out=cs[:, per : per + n_seg])
    cs[:, per + n_seg :] = cs[:, per + n_seg - 1 : per + n_seg]
    z1 = (cs[:, per : 2 * per + n_seg - 1] - cs[:, : per + n_seg - 1]) * inv_p
    cs2 = np.empty((2, z1.shape[1] + 1), dtype=np.complex128)
    cs2[:, 0] = 0.0
    np.cumsum(z1, axis=1, out=cs2[:, 1:])
    zf = (cs2[:, per:] - cs2[:, :-per]) * inv_p
    if h_tri > 0 and n_seg > 2 * h_tri + 4:
        zf[:, :h_tri] = zf[:, h_tri : h_tri + 1]
        zf[:, -h_tri:] = zf[:, -h_tri - 1 : -h_tri]

    # Symmetric edge-reflected batched 2-channel FFT brickwall cosine-taper LP (zero circular Gibbs wrap!)
    pad_n = min(4096, min(n_seg - 2, max(1024, n_seg // 2)))
    n_pad = 1 << (n_seg + 2 * pad_n - 1).bit_length()
    f_bins = np.abs(spfft.fftfreq(n_pad, 1.0 / float(fs)))
    H_lp = np.zeros(n_pad, dtype=np.float64)
    H_lp[f_bins <= f_pass] = 1.0
    trans = (f_bins > f_pass) & (f_bins < f_stop)
    H_lp[trans] = 0.5 * (1.0 + np.cos(math.pi * (f_bins[trans] - f_pass) / max(f_stop - f_pass, 1e-6)))

    zp = np.empty((2, n_pad), dtype=np.complex128)
    zp[:, :pad_n] = zf[:, pad_n:0:-1]
    zp[:, pad_n : pad_n + n_seg] = zf
    zp[:, pad_n + n_seg : pad_n + n_seg + pad_n] = zf[:, -2 : -pad_n - 2 : -1]
    rem = n_pad - (2 * pad_n + n_seg)
    if rem > 0:
        v_r = zp[:, pad_n + n_seg + pad_n - 1 : pad_n + n_seg + pad_n]
        v_l = zp[:, 0:1]
        ramp = np.linspace(0.0, 1.0, rem + 2, dtype=np.float64)[1:-1]
        zp[:, pad_n + n_seg + pad_n :] = v_r * (1.0 - ramp) + v_l * ramp

    n_wrk = min(4, os.cpu_count() or 2)
    Z_f = spfft.fft(zp, n=n_pad, axis=1, workers=n_wrk)

    # Zero-aliasing subsampled baseband IFFT + CubicSpline phase interp (< 0.001 ns parity, 3x faster!)
    k_nz = int(math.ceil(f_stop * n_pad / float(fs))) + 2
    sub_d = 1
    while (
        (sub_d * 2 <= 16)
        and (n_pad % (sub_d * 2) == 0)
        and (4 * k_nz < (n_pad // (sub_d * 2)))
        and (pad_n % (sub_d * 2) == 0)
    ):
        sub_d *= 2

    if sub_d > 1 and n_seg >= 8192:
        n_sub = n_pad // sub_d
        Z_sub = np.zeros((2, n_sub), dtype=np.complex128)
        Z_sub[:, :k_nz] = Z_f[:, :k_nz] * (H_lp[:k_nz] / float(sub_d))
        Z_sub[:, -k_nz + 1 :] = Z_f[:, -k_nz + 1 :] * (H_lp[-k_nz + 1 :] / float(sub_d))
        bb_sub_full = spfft.ifft(Z_sub, n=n_sub, axis=1, workers=n_wrk)
        i0_s = pad_n // sub_d
        i1_s = min(n_sub, (pad_n + n_seg - 1) // sub_d + 2)
        bb_sub = bb_sub_full[:, i0_s:i1_s]
        x_sub = (np.arange(i0_s, i1_s, dtype=np.float64) * sub_d) - float(pad_n)
        in_mask = (x_sub >= m_in_lo) & (x_sub < m_in_hi)
        bbL_in, bbR_in = bb_sub[0, in_mask], bb_sub[1, in_mask]
        ph_lr = float(np.angle(np.vdot(bbR_in, bbL_in)))
        rot_r = np.exp(1j * ph_lr)
        bb_sum_sub = bb_sub[0] + bb_sub[1] * rot_r
        ph_sub = np.unwrap(np.angle(bb_sum_sub))
        cs_ph = interpolate.CubicSpline(x_sub, ph_sub, bc_type="not-a-knot")
        ph_cm = cs_ph(np.arange(n_seg, dtype=np.float64)) + w_bulk * np.arange(n_seg, dtype=np.float64)
        diff_lr = np.unwrap(np.angle(bbL_in * np.conj(bbR_in * rot_r)))
        pil_floor_ns = float(np.std(0.5 * (diff_lr - np.mean(diff_lr)) / (2.0 * math.pi * f_pil))) * 1e9
        pil_rx_rms = float(np.sqrt(0.5 * (np.mean(np.abs(bbL_in) ** 2) + np.mean(np.abs(bbR_in) ** 2)))) * math.sqrt(2.0)
    else:
        Z_f *= H_lp[None, :]
        bb = spfft.ifft(Z_f, n=n_pad, axis=1, workers=n_wrk)[:, pad_n : pad_n + n_seg]
        bbL, bbR = bb[0], bb[1]
        sl_in = slice(m_in_lo, m_in_hi)
        ph_lr = float(np.angle(np.vdot(bbR[sl_in], bbL[sl_in])))
        rot_r = np.exp(1j * ph_lr)
        bb_sum = bbL + bbR * rot_r
        ph_cm = np.unwrap(np.angle(bb_sum)) + w_bulk * np.arange(n_seg, dtype=np.float64)
        diff_lr = np.unwrap(np.angle(bbL[sl_in] * np.conj(bbR[sl_in] * rot_r)))
        pil_floor_ns = float(np.std(0.5 * (diff_lr - np.mean(diff_lr)) / (2.0 * math.pi * f_pil))) * 1e9
        pil_rx_rms = float(np.sqrt(0.5 * (np.mean(np.abs(bbL[sl_in]) ** 2) + np.mean(np.abs(bbR[sl_in]) ** 2)))) * math.sqrt(2.0)

    pil_rx_dbfs = round(float(20.0 * math.log10(pil_rx_rms + 1e-12)), 2)

    ref_i = max(0, min(n_seg - 1, int(ref_offset)))
    d_pil = -(ph_cm - ph_cm[ref_i]) / (2.0 * math.pi * f_pil / float(fs))
    y_in = d_pil[m_in_lo:m_in_hi]
    m_cnt = len(y_in)
    if m_cnt >= 16:
        idx_c = np.arange(m_cnt, dtype=np.float64) - 0.5 * float(m_cnt - 1)
        est_ppm = float(np.dot(idx_c, y_in - float(np.mean(y_in))) / (float(m_cnt) * (float(m_cnt) ** 2 - 1.0) / 12.0)) * 1e6
    else:
        est_ppm = 0.0
    return d_pil, round(pil_floor_ns, 3), round(est_ppm, 2), pil_rx_dbfs


def subsymbol_matched_filter_warp(
    rx_seg: np.ndarray,
    x_tx_L: np.ndarray,
    x_tx_R: np.ndarray,
    resample_fn,
    win: int = 256,
    fir_len: int = 257,
    n_passes: int = 3,
) -> tuple[np.ndarray, float, float]:
    """Pass-2 187.5 Hz Joint L+R Time-Domain All-Data Matched-Filter Sub-Symbol Clock Warp.

    Fits exact odd-length (257-tap, zero-shift!) Toeplitz Wiener FIR channels from reconstructed TX
    time waveforms (x_tx_L, x_tx_R) -> rx_seg, estimates 50%-overlapping Hann-windowed (256-sample =
    5.33 ms) common-mode sub-symbol timing residuals via exact spectral derivative matched filter, and
    resamples rx_seg via resample_fn. Strictly zero-downside gated on residual variance drop >= 0.20 dB.
    Returns (warped_rx_seg, fit_gain_db, residual_rms_samples).
    """
    n_tx = min(len(rx_seg), len(x_tx_L), len(x_tx_R))
    if n_tx < max(4096, 4 * win) or rx_seg.ndim != 2 or rx_seg.shape[1] < 2:
        return rx_seg, 0.0, 0.0

    # Ensure odd fir_len for exact zero-sample mode='same' centering
    fir_len = int(fir_len) | 1
    half = fir_len // 2
    n_p = 1 << (n_tx + fir_len).bit_length()
    XL_f = np.fft.rfft(x_tx_L[:n_tx], n=n_p)
    XR_f = np.fft.rfft(x_tx_R[:n_tx], n=n_p)
    rxx_L = np.fft.irfft(XL_f * np.conj(XL_f), n=n_p)[:fir_len]
    rxx_R = np.fft.irfft(XR_f * np.conj(XR_f), n=n_p)[:fir_len]
    rxx_L[0] *= 1.0 + 1e-7
    rxx_R[0] *= 1.0 + 1e-7

    def _fit_wiener_yref(r_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        YL_f = np.fft.rfft(r_cur[:n_tx, 0], n=n_p)
        YR_f = np.fft.rfft(r_cur[:n_tx, 1], n=n_p)
        ryx_Lf = np.fft.irfft(YL_f * np.conj(XL_f), n=n_p)
        ryx_Rf = np.fft.irfft(YR_f * np.conj(XR_f), n=n_p)
        ryx_L = np.concatenate([ryx_Lf[-half:], ryx_Lf[: half + 1]])
        ryx_R = np.concatenate([ryx_Rf[-half:], ryx_Rf[: half + 1]])
        h_L = linalg.solve_toeplitz(rxx_L, ryx_L)
        h_R = linalg.solve_toeplitz(rxx_R, ryx_R)
        yL0 = signal.fftconvolve(x_tx_L[:n_tx], h_L, mode="same")
        yR0 = signal.fftconvolve(x_tx_R[:n_tx], h_R, mode="same")
        # Short 17-tap 2x2 MIMO off-diagonal crosstalk cancellation (crushes TRS XT without short-packet overfit!)
        half_xt = min(half, 8)
        len_xt = 2 * half_xt + 1
        eL0_f = np.fft.rfft(r_cur[:n_tx, 0] - yL0, n=n_p)
        eR0_f = np.fft.rfft(r_cur[:n_tx, 1] - yR0, n=n_p)
        ryx_LRf = np.fft.irfft(eL0_f * np.conj(XR_f), n=n_p)
        ryx_RLf = np.fft.irfft(eR0_f * np.conj(XL_f), n=n_p)
        h_LR = linalg.solve_toeplitz(rxx_R[:len_xt], np.concatenate([ryx_LRf[-half_xt:], ryx_LRf[: half_xt + 1]]))
        h_RL = linalg.solve_toeplitz(rxx_L[:len_xt], np.concatenate([ryx_RLf[-half_xt:], ryx_RLf[: half_xt + 1]]))
        yL = yL0 + signal.fftconvolve(x_tx_R[:n_tx], h_LR, mode="same")
        yR = yR0 + signal.fftconvolve(x_tx_L[:n_tx], h_RL, mode="same")
        sl = slice(max(half, 2 * win), n_tx - max(half, 2 * win))
        sp = float(np.mean(r_cur[sl, 0] ** 2 + r_cur[sl, 1] ** 2) + 1e-18)
        ep = float(np.mean((r_cur[sl, 0] - yL[sl]) ** 2 + (r_cur[sl, 1] - yR[sl]) ** 2) + 1e-18)
        return yL, yR, 10.0 * math.log10(sp / ep)

    cur = rx_seg.copy()
    yL0, yR0, fit0_db = _fit_wiener_yref(cur)
    if fit0_db < 15.0:
        return rx_seg, 0.0, 0.0

    best_cur = cur
    best_fit_db = fit0_db
    last_rms = 0.0
    step_w = max(64, win // 2)
    w_loc = signal.windows.hann(win, sym=False)
    freqs_n = np.fft.rfftfreq(n_tx, d=1.0)
    jw = 1j * 2.0 * math.pi * freqs_n

    yL_ref, yR_ref = yL0, yR0
    for _p in range(n_passes):
        dyL = np.fft.irfft(jw * np.fft.rfft(yL_ref, n=n_tx), n=n_tx)
        dyR = np.fft.irfft(jw * np.fft.rfft(yR_ref, n=n_tx), n=n_tx)

        centers = []
        deltas = []
        for s0 in range(half, n_tx - half - win + 1, step_w):
            s1 = s0 + win
            eL = cur[s0:s1, 0] - yL_ref[s0:s1]
            eR = cur[s0:s1, 1] - yR_ref[s0:s1]
            dL = dyL[s0:s1]
            dR = dyR[s0:s1]
            num = float(np.sum(w_loc * (eL * dL + eR * dR)))
            den = float(np.sum(w_loc * (dL * dL + dR * dR)) + 1e-18)
            centers.append(float(s0) + 0.5 * float(win))
            deltas.append(num / den)

        if len(centers) < 6:
            break
        t_c = np.asarray(centers, dtype=np.float64)
        d_c = np.asarray(deltas, dtype=np.float64)
        # Robust median clamp against isolated knocked/erased windows
        d_pad = np.pad(d_c, (1, 1), mode="edge")
        d_med3 = np.median(np.vstack([d_pad[:-2], d_pad[1:-1], d_pad[2:]]), axis=0)
        d_c = np.where(np.abs(d_c - d_med3) > 0.05, d_med3, d_c)
        d_c = np.clip(d_c, -0.35, 0.35)
        d_c = d_c - float(np.mean(d_c))  # Keep global sample anchor invariant!

        cs_d = interpolate.CubicSpline(t_c, d_c, bc_type="natural", extrapolate=False)
        n_all = np.arange(len(cur), dtype=np.float64)
        d_all = cs_d(np.clip(n_all, t_c[0], t_c[-1]))
        d_all = np.where(np.isfinite(d_all), d_all, 0.0)
        # Exact sign: rx[n] = y_ref[n + d] => y_ref[m] = rx[m - d]
        t_q = np.clip(n_all - d_all, 0.0, float(len(cur)) - 2.0)
        dtq = np.diff(t_q[4:-4])
        if len(dtq) == 0 or float(np.min(dtq)) < 0.99 or float(np.max(dtq)) > 1.01:
            break

        if resample_fn is None or resample_fn is kaiser_sinc_warp_f64:
            cand = kaiser_sinc_warp_stereo_f64(cur, t_q, n_taps=96, n_phases=256, beta=10.0)
        else:
            cand = np.column_stack([resample_fn(cur[:, 0], t_q), resample_fn(cur[:, 1], t_q)])
        yL_n, yR_n, fit_n_db = _fit_wiener_yref(cand)
        if fit_n_db > best_fit_db + 0.20:
            best_cur = cand
            cur = cand
            best_fit_db = fit_n_db
            yL_ref, yR_ref = yL_n, yR_n
            last_rms = float(np.sqrt(np.mean(d_c * d_c)))
        else:
            break

    gain_db = round(max(0.0, best_fit_db - fit0_db), 2)
    return best_cur, gain_db, round(last_rms, 5)


# =============================================================================
# 5. Live Full-Nyquist Overdrive Sweep (-18..-6 dBFS, bins 4..496)
# =============================================================================

_SWEEP_LEVELS = (-18.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0)
_DF = 46.875


def _sweep_geom(fs: int) -> dict:
    mult = fs // 48_000
    n_fft = 1024 * mult
    n_cp = 64 * mult
    bin_lo = 4                                      # 187.5 Hz!
    bin_hi = int(round((0.484375 * fs) / _DF))      # 496@48k (23.25k), 992@96k, 1984@192k
    return {
        "fs": fs, "mult": mult, "n_fft": n_fft, "n_cp": n_cp, "n_sym": n_fft + n_cp,
        "bin_lo": bin_lo, "bin_hi": bin_hi, "n_blk": 12,
        "wake_len": int(0.40 * fs), "sil_len": int(0.25 * fs),
        "chirp_len": int(0.08 * fs), "gap_len": int(0.02 * fs),
    }


def _sweep_multitone(g: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0x57EE9001)
    ab = np.arange(g["bin_lo"], g["bin_hi"], dtype=np.int32)
    is_notch = ((ab - g["bin_lo"]) % 8) == 4
    active, notches = ab[~is_notch], ab[is_notch]
    k_rel = np.arange(len(active), dtype=np.float64)
    ph = (math.pi * k_rel * k_rel / len(active)) + rng.uniform(-0.15, 0.15, size=len(active))
    X = np.zeros(g["n_fft"] // 2 + 1, dtype=np.complex128)
    X[active] = np.exp(1j * ph)
    x = np.fft.irfft(X, n=g["n_fft"])
    x /= float(np.sqrt(np.mean(x * x)) + 1e-12)
    return x, active, notches


def _sweep_chirp(g: dict) -> np.ndarray:
    t = np.arange(g["chirp_len"], dtype=np.float64) / g["fs"]
    c = signal.chirp(t, f0=2000.0, f1=14000.0, t1=g["chirp_len"] / g["fs"], method="linear")
    c *= signal.windows.tukey(g["chirp_len"], alpha=0.08)
    return 0.22 * c / (float(np.sqrt(np.mean(c * c))) + 1e-12)


def generate_overdrive_sweep(fs: int = 48_000) -> tuple[np.ndarray, dict]:
    g = _sweep_geom(fs)
    t_w = np.arange(g["wake_len"], dtype=np.float64) / fs
    wake = 0.08 * np.sin(2.0 * math.pi * 500.0 * t_w) * signal.windows.tukey(g["wake_len"], alpha=0.08)
    sym_u, _, _ = _sweep_multitone(g)
    sym_cp = np.concatenate([sym_u[-g["n_cp"] :], sym_u])
    st = lambda v: np.column_stack([v, v])
    gap = st(np.zeros(g["gap_len"], dtype=np.float64))

    parts = [st(wake), st(np.zeros(g["sil_len"], dtype=np.float64)), st(_sweep_chirp(g)), gap]
    for lvl_db in _SWEEP_LEVELS:
        amp = 10.0 ** (lvl_db / 20.0)
        s_pos = np.tile(np.clip(sym_cp * amp, -0.999, 0.999), g["n_blk"])
        parts.append(np.column_stack([s_pos, s_pos]))
        parts.append(gap)
    return np.vstack(parts), g


def analyze_overdrive_sweep(rx: np.ndarray, fs: int = 48_000, margin_db: float = 1.5) -> dict:
    g = _sweep_geom(fs)
    n_fft, n_cp, n_sym, n_blk = g["n_fft"], g["n_cp"], g["n_sym"], g["n_blk"]
    sym_u, active, notches = _sweep_multitone(g)
    ch = _sweep_chirp(g)
    sos = signal.butter(4, [1500.0 / (fs / 2), 14500.0 / (fs / 2)], btype="bandpass", output="sos")
    corr = signal.correlate(signal.sosfilt(sos, rx.mean(axis=1)), ch, mode="valid")
    c_idx = int(np.argmax(np.abs(signal.hilbert(corr))))

    scale_k = 2.0 * math.pi / n_fft
    k_act = active.astype(np.float64)
    k_all = np.arange(n_fft // 2 + 1, dtype=np.float64)
    n_half = n_fft // 2
    pb = 8 * g["mult"]  # Matched to causal DAC/ADC hardware

    tx_off0 = g["chirp_len"] + g["gap_len"]
    b_step = n_blk * n_sym + g["gap_len"]

    def _est_tau_step(Ys_in: np.ndarray) -> float:
        r_st = Ys_in[1:, 0, active] * np.conj(Ys_in[:-1, 0, active]) + Ys_in[1:, 1, active] * np.conj(Ys_in[:-1, 1, active])
        r_mean = np.mean(r_st, axis=0)
        grid = np.linspace(-1.5, 1.5, 301)
        tau_s = float(grid[int(np.argmax(np.real(np.exp(-1j * scale_k * np.outer(grid, k_act)) @ r_mean)))])
        w = np.abs(r_mean)
        denom = scale_k * float(np.sum(w * k_act * k_act)) + 1e-18
        for _ in range(3):
            ang = np.angle(r_mean * np.exp(-1j * scale_k * tau_s * k_act))
            tau_s += float(np.sum(w * k_act * ang)) / denom
        return tau_s

    def _build_warped_lu(alpha_val: float):
        t_n = np.arange(n_fft, dtype=np.float64) * alpha_val
        k_mid = np.arange(1, n_half, dtype=np.float64)
        ang = np.outer(t_n, (2.0 * math.pi / n_fft) * k_mid)
        M = np.empty((n_fft, n_fft), dtype=np.float64)
        M[:, 0] = 1.0 / n_fft
        M[:, 1:n_half] = (2.0 / n_fft) * np.cos(ang)
        M[:, n_half] = (1.0 / n_fft) * np.cos(math.pi * t_n)
        M[:, n_half + 1 :] = -(2.0 / n_fft) * np.sin(ang)
        return linalg.lu_factor(M)

    # Probe level 0 (closest to chirp) for initial SCO alpha = 1 + tau_step / n_sym
    s0_probe = c_idx + tx_off0
    Ys_probe = np.empty((n_blk, 2, n_half + 1), dtype=np.complex128)
    for m in range(n_blk):
        i0 = max(0, min(len(rx) - n_fft, s0_probe + m * n_sym + (n_cp - pb)))
        Ys_probe[m, 0] = np.fft.rfft(rx[i0 : i0 + n_fft, 0], n=n_fft)
        Ys_probe[m, 1] = np.fft.rfft(rx[i0 : i0 + n_fft, 1], n=n_fft)
    alpha_est = 1.0 + _est_tau_step(Ys_probe) / float(n_sym)
    lu_alpha: Optional[float] = None
    lu_piv = None

    edges_hz = [187, 750, 1500, 3000, 6000, 11250, 17250, 22125, 23250] if fs == 48_000 else (
        [187, 3000, 12000, 24000, 36000, 46000] if fs == 96_000 else [187, 6000, 22000, 40000, 58000, 74000, 92000]
    )

    sweep_rows = []
    best_row = None
    for idx_l, lvl_db in enumerate(_SWEEP_LEVELS):
        s0 = c_idx + int(round((tx_off0 + idx_l * b_step) / alpha_est))
        seg_len = int(round((n_blk * n_sym) / alpha_est))
        seg_raw = rx[max(0, s0) : min(len(rx), s0 + seg_len)]
        clip_pct = round(100.0 * float(np.mean(np.abs(seg_raw) >= 0.995)), 4)
        rx_rms_lin = float(np.sqrt(np.mean(seg_raw ** 2))) + 1e-12
        rx_rms_db = round(float(20.0 * math.log10(rx_rms_lin)), 2)
        rx_pk_1x_db = round(float(20.0 * math.log10(float(np.max(np.abs(seg_raw))) + 1e-12)), 2)
        rx_pk_4x_db = round(float(20.0 * math.log10(true_peak_4x(seg_raw, max_samples=16384) + 1e-12)), 2)
        rx_papr_4x_db = round(rx_pk_4x_db - rx_rms_db, 2)

        # Estimate exact per-level tau_step via unwarped stride + 3-iter Gauss-Newton (<1e-7 sample error)
        Ys = np.empty((n_blk, 2, n_half + 1), dtype=np.complex128)
        for m in range(n_blk):
            i0 = max(0, min(len(rx) - n_fft, s0 + m * n_sym + (n_cp - pb)))
            Ys[m, 0] = np.fft.rfft(rx[i0 : i0 + n_fft, 0], n=n_fft)
            Ys[m, 1] = np.fft.rfft(rx[i0 : i0 + n_fft, 1], n=n_fft)
        tau_step = _est_tau_step(Ys)
        alpha = 1.0 + tau_step / float(n_sym)
        alpha_est = alpha

        Y_al = np.empty_like(Ys)
        if abs(alpha - 1.0) >= 1e-8:
            # Exact intra-symbol warped-DFT solve (eliminates SCO ICI leaking into notch bins!)
            if lu_alpha is None or abs(alpha - lu_alpha) >= 1e-7:
                lu_piv = _build_warped_lu(alpha)
                lu_alpha = alpha
            cols = np.empty((n_fft, 2 * n_blk), dtype=np.float64)
            dt_list = np.empty(n_blk, dtype=np.float64)
            for m in range(n_blk):
                i0 = max(0, min(len(rx) - n_fft, s0 + int(round((m * n_sym + n_cp - pb) / alpha))))
                cols[:, 2 * m] = rx[i0 : i0 + n_fft, 0]
                cols[:, 2 * m + 1] = rx[i0 : i0 + n_fft, 1]
                dt_list[m] = (i0 - s0) * alpha - (m * n_sym + n_cp - pb)
            sol = linalg.lu_solve(lu_piv, cols)
            for m in range(n_blk):
                rot = np.exp(-1j * scale_k * dt_list[m] * k_all)
                for ch_i in range(2):
                    c_col = sol[:, 2 * m + ch_i]
                    Y_w = np.empty(n_half + 1, dtype=np.complex128)
                    Y_w[0] = c_col[0]
                    Y_w[1:n_half] = c_col[1:n_half] + 1j * c_col[n_half + 1 :]
                    Y_w[n_half] = c_col[n_half]
                    Y_al[m, ch_i] = Y_w * rot
            # Tiny residual phase alignment (removes any <1e-7 drift across blocks)
            r_res = Y_al[1:, 0, active] * np.conj(Y_al[:-1, 0, active]) + Y_al[1:, 1, active] * np.conj(Y_al[:-1, 1, active])
            rm = np.mean(r_res, axis=0)
            w_r = np.abs(rm)
            tau_res = float(np.sum(w_r * k_act * np.angle(rm))) / (scale_k * float(np.sum(w_r * k_act * k_act)) + 1e-18)
            if abs(tau_res) < 0.05:
                for m in range(n_blk):
                    rot_r = np.exp(-1j * scale_k * (m * tau_res) * k_all)
                    Y_al[m, 0] *= rot_r
                    Y_al[m, 1] *= rot_r
        else:
            for m in range(n_blk):
                rot = np.exp(-1j * scale_k * (m * tau_step) * k_all)
                Y_al[m, 0] = Ys[m, 0] * rot
                Y_al[m, 1] = Ys[m, 1] * rot

        sig_p = np.abs(np.mean(Y_al[:, :, active], axis=0)) ** 2
        sig_at_n = np.vstack([np.interp(notches, active, sig_p[0]), np.interp(notches, active, sig_p[1])])
        # Total notch power = thermal + IMD; unbiased variance across symbols at notches = thermal/jitter ONLY!
        nch_tot = np.mean(np.abs(Y_al[:, :, notches]) ** 2, axis=0)
        nch_var = np.var(Y_al[:, :, notches], axis=0, ddof=1)
        snr_tot = 10.0 * np.log10((sig_at_n + 1e-18) / (nch_tot + 1e-18))
        snr_therm = 10.0 * np.log10((sig_at_n + 1e-18) / (nch_var + 1e-18))

        # Compute exact Shannon capacity across all slices (actual vs thermal-if-Volterra-cancels-IMD)
        c_actual, c_therm = 0.0, 0.0
        bands_64m = []
        bands_256m = []
        slice_snrs = []
        for f0, f1 in zip(edges_hz[:-1], edges_hz[1:]):
            b0 = max(g["bin_lo"], int(round(f0 / _DF)))
            b1 = min(g["bin_hi"], int(round(f1 / _DF)))
            m_n = (notches >= b0) & (notches < b1)
            if not np.any(m_n):
                continue
            s_act = float(np.median(np.min(snr_tot[:, m_n], axis=0)))
            s_th = float(np.median(np.min(snr_therm[:, m_n], axis=0)))
            bw_khz = (b1 - b0) * _DF / 1000.0
            c_actual += 2.0 * bw_khz * math.log2(1.0 + 10.0 ** (s_act / 10.0))
            c_therm += 2.0 * bw_khz * math.log2(1.0 + 10.0 ** (s_th / 10.0))
            # 64M-QAM (R=12/13, Z=768 Exact SP-BP): cliff ~ 31.3 + 6.0206 * H_msb dB
            h64 = round(float(np.clip((s_act - margin_db - 31.3) / 6.0206, 0.50, 6.85)), 2)
            # 256M-QAM (R=13/14, Z=1024, 32-bucket lsb=8): cliff ~ 49.5 + 6.0206 * H_msb dB (max H_msb=5.00 uniform!)
            h256 = round(float(np.clip((s_act - margin_db - 49.5) / 6.0206, 0.50, 4.98)), 2)
            bands_64m.append([b0, b1, h64])
            bands_256m.append([b0 * 2, b1 * 2, h256])  # Native N_FFT=2048 bin coordinates for pas-256m!
            slice_snrs.append({
                "hz": [round(b0 * _DF), round(b1 * _DF)],
                "snr_db": round(s_act, 1),
                "therm_db": round(s_th, 1),
                "h64": h64,
                "h256": h256,
            })

        row = {
            "tx_rms_dbfs": lvl_db,
            "rx_rms_dbfs": rx_rms_db,
            "rx_peak_1x_dbfs": rx_pk_1x_db,
            "rx_peak_4x_dbfs": rx_pk_4x_db,
            "rx_papr_4x_db": rx_papr_4x_db,
            "clip_pct": clip_pct,
            "shannon_actual_kbps": round(c_actual, 1),
            "shannon_thermal_if_nlc_kbps": round(c_therm, 1),
            "recoverable_imd_kbps": round(max(0.0, c_therm - c_actual), 1),
            "pas_bands_64m": bands_64m,
            "pas_bands_256m": bands_256m,
            "slices": slice_snrs,
        }
        sweep_rows.append(row)
        if best_row is None or row["shannon_actual_kbps"] > best_row["shannon_actual_kbps"]:
            best_row = row

    return {"fs": fs, "best_linear_drive": best_row, "sweep": sweep_rows}


# =============================================================================
# 6. Built-In v1.0 Kill-Test & Exact Shannon-Gap Benchmark
# =============================================================================

def run_v1_selftest() -> int:
    print("=" * 106)
    print("SHANNON_PHY v1.1a+ — 256M-QAM (Z=1024 FP64-LLR) + 64M + CAUCHY CW + TEQ + 4x VOLTERRA + AIC & 187.5Hz WARP")
    print("=" * 106)
    rng = np.random.default_rng(20261222)

    # 1) Exact Shannon-Gap Benchmark: v0.8 16M vs v1.0 16M vs v1.0 64M vs v1.1a+ 256M-QAM (Slot 3, Z=1024, 32-bkt, lsb=8)
    print("\n[1/6] Exact Shannon-Gap Cliff Comparison (Single-Band AWGN across 16M / 64M / 256M-QAM):")
    for label, mode, h_msb, use_sp, exact_lm, bicm, max_gap in [
        ("v0.8 16M-QAM (Z=384, Max-Log NMS)",          "16m",  5.75, False, False, 1, 2.50),
        ("v1.0 16M-QAM (Z=384, Exact SP-BP+BICM)",     "16m",  5.75, True,  True,  2, 1.75),
        ("v1.0 64M-QAM (Z=768, Exact SP-BP+BICM)",     "64m",  6.20, True,  True,  2, 1.75),
        ("v1.1 256M-QAM (Z=1024, 32b lsb8 SP-BP)",     "256m", 4.50, True,  True,  2, 1.50),
    ]:
        sp = _SLOT_SPECS[mode]
        m_code = _MB * sp["z"]
        codec = PasLdpcV1(((m_code, h_msb),), pas_mode=mode)
        r_1d = codec.k_info_cw / float(m_code)
        shannon_db = 10.0 * math.log10((2.0 ** (2.0 * r_1d)) - 1.0)
        info_bits = rng.integers(0, 2, size=codec.k_info_cw, dtype=np.uint8)
        x_tx = codec.encode_cw(info_bits)
        cliff_db, used_it, dec_ms = None, 0, 0.0
        for gap in np.arange(0.75, 3.25, 0.25):
            snr_db = shannon_db + float(gap)
            s2 = 10.0 ** (-snr_db / 10.0)
            y = x_tx + rng.normal(0.0, math.sqrt(s2), size=m_code).astype(np.float32)
            t0 = time.perf_counter()
            dec, st, ce, _ = codec.decode_cw(
                y, np.full(m_code, s2, dtype=np.float32), max_iter=80,
                use_sp=use_sp, exact_logmap=exact_lm, bicm_passes=bicm,
            )
            dec_ms = (time.perf_counter() - t0) * 1000.0
            if st > 0 and ce == 0 and np.array_equal(dec, info_bits):
                cliff_db = snr_db
                used_it = st
                break
        assert cliff_db is not None and (cliff_db - shannon_db) <= max_gap, f"Gap gate failed for {label}: {cliff_db}"
        print(
            f"  {label:<42} | R={r_1d*2:.2f} b/2D | Shannon={shannon_db:.2f} dB | "
            f"Pass={cliff_db:.2f} dB (gap={cliff_db - shannon_db:+.2f} dB, {used_it} it, {dec_ms:.1f} ms) | PASS"
        )

    # 2) FP64 Inner-Metric Log-MAP Exact Parity & Zero Sign-Flip Gate @ 82 dB (256M-QAM amp=13, lsb=8)
    print("\n[2/6] FP64 Inner-Metric Log-MAP Parity vs Pure-Python FP64 Reference (256M-QAM @ 75 & 82 dB):")
    c256 = PasLdpcV1(((8192, 4.50),), pas_mode="256m")
    ds_val = float(c256.bands[0]["d_scale"])
    lp_val = c256.bands[0]["log_prior"].astype(np.float64)
    n_chk = 96
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    for snr_chk in (75.0, 82.0):
        s2_chk = 10.0 ** (-snr_chk / 10.0)
        info_c = rng.integers(0, 2, size=c256.k_info_cw, dtype=np.uint8)
        x_c = c256.encode_cw(info_c)[:n_chk]
        y_c = np.ascontiguousarray(x_c + rng.normal(0.0, math.sqrt(s2_chk), size=n_chk).astype(np.float32), dtype=np.float32)
        s2_v = np.ascontiguousarray(np.full(n_chk, s2_chk, dtype=np.float32), dtype=np.float32)
        ds_v = np.ascontiguousarray(np.full(n_chk, ds_val, dtype=np.float32), dtype=np.float32)
        bid_v = np.zeros(n_chk, dtype=np.uint8)
        llr_c = np.empty(n_chk * 14, dtype=np.float32)
        c256.lib.pam_demap_logmap_bicm_lsb(
            y_c.ctypes.data_as(c_f32p), s2_v.ctypes.data_as(c_f32p), ds_v.ctypes.data_as(c_f32p),
            bid_v.ctypes.data_as(c_u8p), c256.log_prior_mat.ctypes.data_as(c_f32p),
            ctypes.POINTER(ctypes.c_float)(), 13, 8, n_chk, 1,
            llr_c.ctypes.data_as(c_f32p),
        )
        # Pure FP64 log-sum-exp reference over exact local window
        M_lv = 16384
        max_err = 0.0
        flips = 0
        for s_i in range(n_chk):
            yv = float(y_c[s_i])
            s2d = float(s2_v[s_i])
            dsd = float(ds_v[s_i])
            yi = yv / dsd
            inv2 = (dsd * dsd) / (2.0 * s2d)
            k0 = int(np.clip(math.floor((yi + (M_lv - 1)) * 0.5 + 0.5), 0, M_lv - 1))
            w_rad = max(24, min(256, int(math.ceil(3.5 * math.sqrt(s2d) / dsd)) + 8))
            ks = np.arange(max(0, k0 - w_rad), min(M_lv - 1, k0 + w_rad) + 1, dtype=np.int64)
            a_v = 2 * ks - (M_lv - 1)
            sg = (a_v < 0).astype(np.int64)
            u_v = (np.abs(a_v) - 1) >> 1
            bkt = u_v >> 8
            pr = lp_val[bkt]
            ok_m = pr > -1e20
            ks, a_v, sg, u_v, pr = ks[ok_m], a_v[ok_m], sg[ok_m], u_v[ok_m], pr[ok_m]
            met = -((yi - a_v.astype(np.float64)) ** 2) * inv2 + pr
            g_v = u_v ^ (u_v >> 1)
            for b in range(13):
                m1 = ((g_v >> (12 - b)) & 1) == 1
                m0 = ~m1
                if np.any(m0) and np.any(m1):
                    l0 = float(np.max(met[m0]) + math.log(float(np.sum(np.exp(met[m0] - np.max(met[m0]))))))
                    l1 = float(np.max(met[m1]) + math.log(float(np.sum(np.exp(met[m1] - np.max(met[m1]))))))
                    ref_llr = float(np.clip(l0 - l1, -26.0, 26.0))
                    got_llr = float(llr_c[s_i * 13 + b])
                    max_err = max(max_err, abs(ref_llr - got_llr))
                    if abs(ref_llr) > 0.1 and (ref_llr * got_llr < 0.0):
                        flips += 1
        assert max_err < 1e-4 and flips == 0, f"FP64 Log-MAP parity failed @ {snr_chk} dB: max_err={max_err}, flips={flips}"
        print(f"  256M-QAM (amp=13, lsb=8) @ {snr_chk:.0f} dB | max_abs_err={max_err:.2e} (<1e-4) | sign_flips={flips} | PASS")

    # 3) Cauchy MDS Codeword Erasure Outer Code (~2% overhead vs 7.84% RS(255,239))
    print("\n[3/6] Syndrome-Driven ~2% Cauchy GF(2^8) Codeword Erasure Test (50 Data + 2 Parity CWs):")
    outer = CodewordErasureOuterCode(k_data_cws=50, n_parity_cws=2, cw_payload_bytes=8400)
    raw_blob = rng.bytes(50 * 8396 - 123)
    cws = outer.encode_stream(raw_blob)
    rx_cws = list(cws)
    ok_mask = [True] * len(cws)
    for kill in (7, 41):
        rx_cws[kill] = bytes(len(rx_cws[kill]))
        ok_mask[kill] = False
    t0 = time.perf_counter()
    rec_blob, n_rec = outer.decode_stream(rx_cws, ok_mask, len(raw_blob))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert rec_blob == raw_blob and n_rec == 2
    print(f"  Recovered {n_rec}/2 totally erased 8.4 KB CWs (overhead {2/52*100:.2f}%) in {dt_ms:.2f} ms | SHA-256 EXACT | PASS")

    # 4) 32-Tap RX MSSNR Time-Domain Equalizer (Causal 4th-order DAC/ADC tail -> CP=16)
    print("\n[4/6] 32-Tap RX MSSNR TEQ Shortening Test (Causal IIR Filter Tail -> CP=16):")
    sos = signal.butter(4, [120.0 / 24000.0, 22400.0 / 24000.0], btype="bandpass", output="sos")
    imp = np.zeros(1024); imp[0] = 1.0
    h_sim = signal.sosfilt(sos, imp)
    ab = np.arange(4, 490, dtype=np.int32)
    H_act = np.fft.rfft(h_sim, n=1024)[ab]
    w_teq, gain_db = fit_mmse_teq(H_act, ab, n_fft=1024, n_taps=32, target_win=12)
    assert gain_db > 5.0
    print(f"  32-tap TEQ shortened causal 4th-order bandpass tail into 12 taps: +{gain_db:.2f} dB SSNR gain | PASS")

    # 5) Pass-2 Full-Band 4x Anti-Aliased Volterra + Cross-Memory NLC (with realistic -11 dBFS RMS & fractional SCO shift)
    print("\n[5/6] Pass-2 Full-Band 4x Anti-Aliased Volterra + Cross-Memory NLC (-38 dB Hot-Drive Knee + Fractional SCO):")
    n_fft, n_syms = 1024, 24
    pay_bins = np.arange(16, 472, dtype=np.int32)
    pilot_local = np.arange(0, len(pay_bins), 64)
    data_local = np.array([i for i in range(len(pay_bins)) if i % 64 != 0], dtype=np.int32)
    pil_fn = lambda n, s: np.random.default_rng(10007 + s * 97).choice([-1.0, 1.0], size=n)
    X_hat = (rng.normal(0, 1, (n_syms * 2, len(data_local))) + 1j * rng.normal(0, 1, (n_syms * 2, len(data_local)))) / math.sqrt(2.0)
    HLL = np.full(len(pay_bins), 10.0, dtype=np.complex128)
    HRR = np.full(len(pay_bins), 8.5, dtype=np.complex128)
    HLR = np.full(len(pay_bins), 0.02 + 0.01j, dtype=np.complex128)
    HRL = np.full(len(pay_bins), -0.02 + 0.01j, dtype=np.complex128)
    rots = [np.exp(1j * 2.0 * math.pi * pay_bins * (0.37 * (ds / float(n_syms))) / n_fft) for ds in range(n_syms)]
    cL = [1.0 + 0j] * n_syms
    cR = [1.0 + 0j] * n_syms
    raw_YL, raw_YR = [], []
    for ds in range(n_syms):
        xL = np.zeros(len(pay_bins), dtype=np.complex128); xR = np.zeros(len(pay_bins), dtype=np.complex128)
        xL[pilot_local] = pil_fn(len(pilot_local), ds * 2); xR[pilot_local] = pil_fn(len(pilot_local), ds * 2 + 1)
        xL[data_local] = X_hat[ds * 2]; xR[data_local] = X_hat[ds * 2 + 1]
        F4L = np.zeros(2049, dtype=np.complex128); F4R = np.zeros(2049, dtype=np.complex128)
        F4L[pay_bins] = (HLL * xL + HLR * xR) * np.conj(rots[ds])
        F4R[pay_bins] = (HRL * xL + HRR * xR) * np.conj(rots[ds])
        yL = np.fft.irfft(F4L, n=4096) * 4.0; yR = np.fft.irfft(F4R, n=4096) * 4.0
        yL_nl = yL + 0.015 * (yL ** 2) - 0.035 * (yL ** 3) + 0.012 * yL * (np.roll(yL, -4) ** 2) + 0.008 * yL * yR
        yR_nl = yR - 0.012 * (yR ** 2) - 0.030 * (yR ** 3) + 0.010 * yR * (np.roll(yR, +4) ** 2) + 0.008 * yR * yL
        yL_nl += rng.normal(0.0, 1e-4, len(yL_nl))
        yR_nl += rng.normal(0.0, 1e-4, len(yR_nl))
        raw_YL.append(np.fft.rfft(yL_nl, n=4096)[pay_bins] / 4.0)
        raw_YR.append(np.fft.rfft(yR_nl, n=4096)[pay_bins] / 4.0)
    _, _, nlc_db = volterra_4x_data_aided_nlc(
        raw_YL, raw_YR, rots, cL, cR, HLL, HLR, HRL, HRR, X_hat, [1e-4] * n_syms,
        pay_bins, pilot_local, data_local, pil_fn, 0, n_fft=n_fft,
    )
    assert nlc_db > 15.0, f"Expected nlc_db > 15.0, got {nlc_db}"
    # Also verify causal tiled Pre-TEQ Volterra rejects NaN/Inf in fit or val buffers strictly
    _bn_t = np.arange(8, 128, dtype=np.int32)
    _M_t = len(_bn_t)
    _ones_t = np.ones(_M_t, dtype=np.complex128)
    _zeros_t = np.zeros(_M_t, dtype=np.complex128)
    _c_t = np.ones(16, dtype=np.complex128)
    _slm_t = np.zeros(16, dtype=np.int32)
    _tau_t = np.zeros(16, dtype=np.float64)
    _eq_t = (rng.normal(0, 1, (32, _M_t)) + 1j * rng.normal(0, 1, (32, _M_t))).astype(np.complex128)
    _xh_t = (_eq_t + 1e-3).astype(np.complex64)
    for _bad_idx, _bad_val in ((0, np.nan), (13, np.nan), (2, np.inf)):
        _pre_t = rng.normal(0, 0.1, (16, 256, 2)).astype(np.float32)
        _pre_t[_bad_idx, 10, 0] = _bad_val
        assert fit_causal_preteq_volterra_tiled(
            _pre_t, _eq_t, _xh_t, np.arange(0, 12, dtype=np.int32), np.arange(12, 16, dtype=np.int32),
            256, _bn_t, _ones_t, _ones_t, _ones_t, _zeros_t, _zeros_t, _ones_t,
            _ones_t, _zeros_t, _zeros_t, _ones_t, _c_t, _c_t, _slm_t, _slm_t, _tau_t, None,
        ) is None, f"fit_causal_preteq_volterra_tiled failed to reject {_bad_val} at sym {_bad_idx}"
    print(f"  Full-band 4x Volterra + cross-memory NLC cancelled distortion by +{nlc_db:.2f} dB (NaN/Inf gate OK) | PASS")

    # 6) SF1 Orthogonal AIC Guard-Well + Brickwall 22.5 kHz Pilot + 187.5 Hz Matched-Filter Warp
    print("\n[6/6] SF1 Orthogonal AIC Guard-Well + Pass-1 Brickwall Pilot + Pass-2 187.5 Hz Matched-Filter Warp:")
    n_fft2, n_cp2, n_sym2, n_s2 = 2048, 16, 2064, 24
    ab2 = np.arange(8, 944, dtype=np.int32)
    well = build_aic_guard_well(n_fft2, n_cp2, ab2, fs=48_000, f_pil=22_500.0, g_half=16, f_notch_half=130.0, n_notch=45, ridge=1e-8)
    XL_s = (rng.normal(0, 1, (n_s2, len(ab2))) + 1j * rng.normal(0, 1, (n_s2, len(ab2)))) / math.sqrt(2.0)
    XR_s = (rng.normal(0, 1, (n_s2, len(ab2))) + 1j * rng.normal(0, 1, (n_s2, len(ab2)))) / math.sqrt(2.0)
    GL_s = apply_aic_guard_well_batch(XL_s, well)
    GR_s = apply_aic_guard_well_batch(XR_s, well)
    aic_p_pct = 100.0 * float(np.mean(np.abs(GL_s) ** 2) * well["n_guard"]) / float(np.mean(np.abs(XL_s) ** 2) * len(ab2))
    syms_L, syms_R = [], []
    max_self_isi = 0.0
    for ds in range(n_s2):
        FL = np.zeros(n_fft2 // 2 + 1, dtype=np.complex128)
        FR = np.zeros(n_fft2 // 2 + 1, dtype=np.complex128)
        FL[ab2] = XL_s[ds]; FL[well["guard_bins"]] = GL_s[ds]
        FR[ab2] = XR_s[ds]; FR[well["guard_bins"]] = GR_s[ds]
        tL = np.fft.irfft(FL, n=n_fft2); tR = np.fft.irfft(FR, n=n_fft2)
        rec_L = np.fft.rfft(tL, n=n_fft2)[ab2]
        max_self_isi = max(max_self_isi, float(np.max(np.abs(rec_L - XL_s[ds]))))
        syms_L.append(np.concatenate([tL[-n_cp2:], tL]))
        syms_R.append(np.concatenate([tR[-n_cp2:], tR]))
    xL_tx = np.concatenate(syms_L); xR_tx = np.concatenate(syms_R)
    sc_tx = 10.0 ** (-13.8 / 20.0) / float(np.sqrt(0.5 * (np.mean(xL_tx ** 2) + np.mean(xR_tx ** 2))))
    xL_tx *= sc_tx; xR_tx *= sc_tx
    # Add realistic pilot lead-in (2048 samples, matching header region) and 15 ms (720) tail guard
    pad_lead, pad_tail = 2048, 720
    n_body = len(xL_tx)
    n_tot = pad_lead + n_body + pad_tail
    t_b = np.arange(n_tot, dtype=np.float64) / 48_000.0
    pil_tx = (10.0 ** (-24.0 / 20.0)) * math.sqrt(2.0) * np.cos(2.0 * math.pi * 22_500.0 * t_b)
    tx_st = np.column_stack([pil_tx.copy(), pil_tx.copy()])
    tx_st[pad_lead : pad_lead + n_body, 0] += xL_tx
    tx_st[pad_lead : pad_lead + n_body, 1] += xR_tx
    # Exact 96-tap Kaiser-sinc resampler matching production _resample_poly_sinc (-105 dB floor!)
    hw_t = 48
    off_t = np.arange(-hw_t + 1, hw_t + 1, dtype=np.int64)
    ph_t = np.linspace(0.0, 1.0, 257, dtype=np.float64)
    u_t = ph_t[:, None] - off_t[None, :]
    win_t = np.i0(10.0 * np.sqrt(np.clip(1.0 - (u_t / hw_t) ** 2, 0.0, 1.0))) / float(np.i0(10.0))
    lut_t = np.sinc(u_t) * win_t
    lut_t /= np.sum(lut_t, axis=1, keepdims=True)
    def _resamp_sinc_t(x: np.ndarray, tq: np.ndarray) -> np.ndarray:
        xp = np.pad(x, (hw_t, hw_t + 2), mode="constant")
        base = np.floor(tq).astype(np.int64)
        frac = (tq - base) * 256.0
        p0 = frac.astype(np.int64)
        pf = (frac - p0)[:, None]
        kern = lut_t[p0] * (1.0 - pf) + lut_t[p0 + 1] * pf
        return np.einsum("ij,ij->i", xp[(base + hw_t)[:, None] + off_t[None, :]], kern)
    # Inject +18 ppm SCO + 35 Hz 200 ns p-p DPLL wander + 140 Hz 80 ns p-p jitter (beyond Pass-1 118 Hz!)
    t_s = np.arange(n_tot, dtype=np.float64) / 48_000.0
    jit_samp = (
        (18e-6) * np.arange(n_tot, dtype=np.float64)
        + (100e-9 * 48_000.0) * np.sin(2.0 * math.pi * 35.0 * t_s + 0.3)
        + (40e-9 * 48_000.0) * np.sin(2.0 * math.pi * 140.0 * t_s + 1.1)
    )
    tq_sim = np.clip(np.arange(n_tot, dtype=np.float64) - jit_samp, 0.0, n_tot - 2.0)
    rx_st = kaiser_sinc_warp_stereo_f64(tx_st, tq_sim, n_taps=96, n_phases=256, beta=10.0)
    rx_ref_0 = _resamp_sinc_t(tx_st[:, 0], tq_sim)
    c99_warp_err = float(np.max(np.abs(rx_st[:, 0] - rx_ref_0)))
    assert c99_warp_err < 1e-12, f"C99 Kaiser-sinc parity failed: {c99_warp_err:.3e}"
    rx_st += rng.normal(0.0, 10.0 ** (-92.0 / 20.0), rx_st.shape)

    d_pil, pil_ns, ppm_p1, _ = extract_brickwall_clock_pilot(rx_st, 0, n_tot, fs=48_000, f_pil=22_500.0, ref_offset=pad_lead)
    idx_n = np.arange(n_tot, dtype=np.float64)
    tq1 = np.clip(idx_n + np.interp(idx_n + d_pil, idx_n, d_pil), 0.0, n_tot - 2.0)
    rx_p1 = kaiser_sinc_warp_stereo_f64(rx_st, tq1, n_taps=96, n_phases=256, beta=10.0)
    rx_p2, mf_gain_db, mf_rms = subsymbol_matched_filter_warp(
        rx_p1[pad_lead : pad_lead + n_body],
        tx_st[pad_lead : pad_lead + n_body, 0],
        tx_st[pad_lead : pad_lead + n_body, 1],
        kaiser_sinc_warp_f64, win=256,
    )
    assert max_self_isi < 1e-10 and aic_p_pct < 2.0, f"AIC failed: isi={max_self_isi}, p={aic_p_pct}"
    assert pil_ns < 2.0 and abs(ppm_p1 - 18.0) < 2.0, f"Pass-1 pilot failed: pil_ns={pil_ns}, ppm={ppm_p1}"
    assert mf_gain_db >= 2.5 and (mf_rms * 1e9 / 48_000.0) < 8.0, f"Pass-2 187.5 Hz MF warp failed: gain={mf_gain_db} dB, rms={mf_rms*1e9/48000:.2f}ns"
    print(
        f"  AIC self_ISI={max_self_isi:.1e} | AIC_pwr={aic_p_pct:.2f}% | Pass-1 pil={pil_ns:.2f}ns ppm={ppm_p1:+.1f} | "
        f"Pass-2 187.5Hz MF gain=+{mf_gain_db:.2f} dB (rms={mf_rms*1e9/48000:.2f}ns) | PASS"
    )
    print("\nALL 6/6 v1.1a+ SHANNON-LIMIT SUBSYSTEMS VERIFIED.")
    return 0


# =============================================================================
# 10. Native macOS CoreAudio HAL TX + RX Engine (v2.2, zero external deps!)
# =============================================================================

_CA_HAL_LOCK = threading.Lock()
_LIB_CA_HAL: Optional[ctypes.CDLL] = None


class _CaDeviceInfoC(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_uint32),
        ("in_channels", ctypes.c_uint32),
        ("out_channels", ctypes.c_uint32),
        ("buf_in_frames", ctypes.c_uint32),
        ("buf_out_frames", ctypes.c_uint32),
        ("sample_rate", ctypes.c_double),
        ("is_default_in", ctypes.c_int32),
        ("is_default_out", ctypes.c_int32),
        ("name", ctypes.c_char * 256),
    ]


class _CaStreamStatsC(ctypes.Structure):
    _fields_ = [
        ("callbacks", ctypes.c_uint64),
        ("frames", ctypes.c_uint64),
        ("hal_slips", ctypes.c_uint64),
        ("hal_overloads", ctypes.c_uint64),
        ("ring_dropped_frames", ctypes.c_uint64),
        ("ring_overflow_events", ctypes.c_uint64),
        ("tx_underflows", ctypes.c_uint64),
        ("last_slip_delta", ctypes.c_int64),
        ("sample_rate", ctypes.c_double),
        ("device_id", ctypes.c_uint32),
        ("buf_frames", ctypes.c_uint32),
        ("channels", ctypes.c_uint32),
        ("is_planar", ctypes.c_int32),
        ("device_name", ctypes.c_char * 256),
    ]


def load_coreaudio_hal_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """Auto-compile and load native macOS CoreAudio HAL TX+RX library (libcoreaudio_hal.dylib)."""
    global _LIB_CA_HAL
    if sys.platform != "darwin":
        raise RuntimeError("CoreAudio HAL backend is only supported on macOS.")
    with _CA_HAL_LOCK:
        if _LIB_CA_HAL is not None and not force_rebuild:
            return _LIB_CA_HAL
        here = Path(__file__).resolve().parent
        src = here / "coreaudio_hal.c"
        if not src.exists():
            raise FileNotFoundError(f"coreaudio_hal.c not found at {src}")
        lib_path = here / "libcoreaudio_hal.dylib"
        need_build = force_rebuild or (not lib_path.exists()) or (src.stat().st_mtime > lib_path.stat().st_mtime)
        if need_build:
            tmp_path = here / f".libcoreaudio_hal.{os.getpid()}.tmp.dylib"
            cmd = [
                "clang", "-std=c99", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Werror",
                "-fno-math-errno", "-fno-trapping-math",
                "-shared", "-fPIC", "-pthread",
                str(src), "-o", str(tmp_path),
                "-framework", "CoreAudio", "-framework", "AudioToolbox", "-framework", "CoreFoundation",
                "-lm",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise RuntimeError(f"Failed to compile coreaudio_hal.c:\n{res.stderr}")
            os.replace(tmp_path, lib_path)

        lib = ctypes.CDLL(str(lib_path))
        c_vp = ctypes.c_void_p
        c_sz = ctypes.c_size_t
        c_i32 = ctypes.c_int32
        c_u32 = ctypes.c_uint32
        c_f64 = ctypes.c_double
        c_f32p = ctypes.POINTER(ctypes.c_float)
        c_f64p = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_cp = ctypes.c_char_p

        lib.ca_list_devices.argtypes = [ctypes.POINTER(_CaDeviceInfoC), c_i32]
        lib.ca_list_devices.restype = c_i32
        lib.ca_selftest_buffer_layouts.argtypes = []
        lib.ca_selftest_buffer_layouts.restype = c_i32

        lib.ca_rx_open_ex.argtypes = [c_cp, c_f64, c_u32, c_sz, c_vp, c_vp, c_i32p]
        lib.ca_rx_open_ex.restype = c_vp
        lib.ca_rx_available.argtypes = [c_vp]
        lib.ca_rx_available.restype = c_sz
        lib.ca_rx_read_f32.argtypes = [c_vp, c_f32p, c_sz]
        lib.ca_rx_read_f32.restype = c_sz
        lib.ca_rx_read_f64.argtypes = [c_vp, c_f64p, c_sz]
        lib.ca_rx_read_f64.restype = c_sz
        lib.ca_rx_reset_counters.argtypes = [c_vp]
        lib.ca_rx_reset_counters.restype = None
        lib.ca_rx_get_stats.argtypes = [c_vp, ctypes.POINTER(_CaStreamStatsC)]
        lib.ca_rx_get_stats.restype = c_i32
        lib.ca_rx_close.argtypes = [c_vp]
        lib.ca_rx_close.restype = None

        lib.ca_tx_open.argtypes = [c_cp, c_f64, c_u32, c_sz, c_i32, c_i32p]
        lib.ca_tx_open.restype = c_vp
        lib.ca_tx_abort.argtypes = [c_vp]
        lib.ca_tx_abort.restype = None
        lib.ca_tx_clear_abort.argtypes = [c_vp]
        lib.ca_tx_clear_abort.restype = None
        lib.ca_tx_play_f32_step.argtypes = [
            c_vp, c_f32p, c_sz,
            ctypes.POINTER(c_sz), ctypes.POINTER(ctypes.c_uint64),
            c_u32,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.ca_tx_play_f32_step.restype = c_i32
        lib.ca_tx_play_f32_blocking.argtypes = [c_vp, c_f32p, c_sz, c_u32]
        lib.ca_tx_play_f32_blocking.restype = c_i32
        lib.ca_tx_reset_counters.argtypes = [c_vp]
        lib.ca_tx_reset_counters.restype = None
        lib.ca_tx_get_stats.argtypes = [c_vp, ctypes.POINTER(_CaStreamStatsC)]
        lib.ca_tx_get_stats.restype = c_i32
        lib.ca_tx_close.argtypes = [c_vp]
        lib.ca_tx_close.restype = None

        _LIB_CA_HAL = lib
        return lib


def list_coreaudio_devices() -> list[dict]:
    """List native macOS CoreAudio HAL devices (zero PortAudio dependency)."""
    lib = load_coreaudio_hal_lib()
    arr = (_CaDeviceInfoC * 128)()
    n = int(lib.ca_list_devices(arr, 128))
    out: list[dict] = []
    for i in range(max(0, n)):
        d = arr[i]
        out.append({
            "device_id": int(d.device_id),
            "name": d.name.decode("utf-8", errors="replace"),
            "in_channels": int(d.in_channels),
            "out_channels": int(d.out_channels),
            "buf_in_frames": int(d.buf_in_frames),
            "buf_out_frames": int(d.buf_out_frames),
            "sample_rate": int(round(float(d.sample_rate))),
            "is_default_in": bool(d.is_default_in),
            "is_default_out": bool(d.is_default_out),
        })
    return out


def _ca_err_msg(rc: int, role: str, query: str, req_sr: float) -> str:
    table = {
        -1: f"No CoreAudio {role} device matching {query!r}",
        -2: f"Refused blocked speaker/wireless {role} device matching {query!r}",
        -3: f"CoreAudio {role} device matching {query!r} could not lock sample rate to {req_sr:.0f} Hz",
        -4: f"CoreAudio {role} device matching {query!r} is not 32-bit float LinearPCM",
        -5: "Out of memory opening CoreAudio stream",
        -6: "Failed to allocate CoreAudio lock-free ring buffer",
        -7: "AudioDeviceCreateIOProcID failed",
        -8: "AudioDeviceStart failed",
        -9: f"CoreAudio {role} device matching {query!r} produced 0 callbacks within 400 ms",
    }
    return table.get(int(rc), f"CoreAudio {role} open failed (rc={rc})")


def _stats_c_to_dict(st: _CaStreamStatsC) -> dict:
    return {
        "callbacks": int(st.callbacks),
        "frames": int(st.frames),
        "hal_slips": int(st.hal_slips),
        "hal_overloads": int(st.hal_overloads),
        "ring_dropped_frames": int(st.ring_dropped_frames),
        "ring_overflow_events": int(st.ring_overflow_events),
        "tx_underflows": int(st.tx_underflows),
        "last_slip_delta": int(st.last_slip_delta),
        "sample_rate": int(round(float(st.sample_rate))),
        "device_id": int(st.device_id),
        "buf_frames": int(st.buf_frames),
        "channels": int(st.channels),
        "is_planar": bool(st.is_planar),
        "device_name": st.device_name.decode("utf-8", errors="replace"),
    }


class CoreAudioRxStream:
    """Zero-GIL native CoreAudio HAL RX stream (internal C11 ring OR direct zero-copy to StereoRing)."""

    def __init__(
        self,
        device_query: str = "auto",
        sample_rate: float = 48000.0,
        buf_frames: int = 512,
        ring_cap_frames: int = 262144,
        ext_stereo_ring: Optional[StereoRing] = None,
    ):
        self.lib = load_coreaudio_hal_lib()
        self._close_lock = threading.Lock()
        self._ptr = None
        self._ext_ring_ref: Optional[StereoRing] = None
        ext_ptr = ctypes.c_void_p(0)
        ext_fn = ctypes.c_void_p(0)
        if ext_stereo_ring is not None:
            # Pin StereoRing BEFORE opening HAL so close() cannot free ring_ptr while RT IOProc runs!
            # Raises ValueError immediately if ext_stereo_ring is already closed (never falls back silently).
            raw_ptr = ext_stereo_ring.pin_producer()
            self._ext_ring_ref = ext_stereo_ring
            ext_ptr = ctypes.c_void_p(raw_ptr)
            vdsp_lib = load_vdsp_stream_rx_lib()
            ext_fn = ctypes.cast(vdsp_lib.ring_push_interleaved_f32, ctypes.c_void_p)
        err = ctypes.c_int32(0)
        q_b = (device_query or "auto").encode("utf-8")
        ptr = self.lib.ca_rx_open_ex(
            q_b, ctypes.c_double(sample_rate), ctypes.c_uint32(max(0, int(buf_frames))),
            ctypes.c_size_t(int(ring_cap_frames)), ext_ptr, ext_fn, ctypes.byref(err),
        )
        if not ptr:
            if self._ext_ring_ref is not None:
                self._ext_ring_ref.unpin_producer()
                self._ext_ring_ref = None
            raise RuntimeError(_ca_err_msg(int(err.value), "input", device_query, sample_rate))
        self._ptr = ptr
        self.info = self.stats()

    @property
    def available(self) -> int:
        if not getattr(self, "_ptr", None):
            return 0
        return int(self.lib.ca_rx_available(self._ptr))

    def read_f64(self, max_frames: int) -> np.ndarray:
        if not getattr(self, "_ptr", None) or max_frames <= 0:
            return np.empty((0, 2), dtype=np.float64)
        out = np.empty((int(max_frames), 2), dtype=np.float64)
        got = int(self.lib.ca_rx_read_f64(
            self._ptr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.c_size_t(int(max_frames))
        ))
        return out[:got]

    def read_f32(self, max_frames: int) -> np.ndarray:
        if not getattr(self, "_ptr", None) or max_frames <= 0:
            return np.empty((0, 2), dtype=np.float32)
        out = np.empty((int(max_frames), 2), dtype=np.float32)
        got = int(self.lib.ca_rx_read_f32(
            self._ptr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_size_t(int(max_frames))
        ))
        return out[:got]

    def reset_counters(self) -> None:
        if getattr(self, "_ptr", None):
            self.lib.ca_rx_reset_counters(self._ptr)

    def stats(self) -> dict:
        if not getattr(self, "_ptr", None):
            return {}
        st = _CaStreamStatsC()
        self.lib.ca_rx_get_stats(self._ptr, ctypes.byref(st))
        return _stats_c_to_dict(st)

    def close(self) -> None:
        lock = getattr(self, "_close_lock", None)
        if lock is not None:
            with lock:
                ptr = getattr(self, "_ptr", None)
                ext = getattr(self, "_ext_ring_ref", None)
                self._ptr = None
                self._ext_ring_ref = None
        else:
            ptr = getattr(self, "_ptr", None)
            ext = getattr(self, "_ext_ring_ref", None)
            self._ptr = None
            self._ext_ring_ref = None
        if ptr:
            self.lib.ca_rx_close(ptr)
        if ext is not None:
            ext.unpin_producer()

    def __enter__(self) -> "CoreAudioRxStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class CoreAudioTxStream:
    """Persistent zero-silence native CoreAudio HAL TX stream (eliminates -240-sample stream-open drops!)."""

    def __init__(
        self,
        device_query: str = "auto",
        sample_rate: float = 48000.0,
        buf_frames: int = 512,
        ring_cap_frames: int = 262144,
        allow_blocked_speakers: bool = False,
    ):
        self.lib = load_coreaudio_hal_lib()
        self._close_lock = threading.Lock()
        self._ptr = None
        err = ctypes.c_int32(0)
        q_b = (device_query or "auto").encode("utf-8")
        ptr = self.lib.ca_tx_open(
            q_b, ctypes.c_double(sample_rate), ctypes.c_uint32(max(0, int(buf_frames))),
            ctypes.c_size_t(int(ring_cap_frames)), ctypes.c_int32(1 if allow_blocked_speakers else 0),
            ctypes.byref(err),
        )
        if not ptr:
            raise RuntimeError(_ca_err_msg(int(err.value), "output", device_query, sample_rate))
        self._ptr = ptr
        self.info = self.stats()

    def abort(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self.lib.ca_tx_abort(ptr)

    def play_f32(self, pcm: np.ndarray, post_pad_ms: int = 40) -> None:
        ptr = getattr(self, "_ptr", None)
        if not ptr:
            raise RuntimeError("CoreAudioTxStream is closed")
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack([arr, arr])
        elif arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"CoreAudioTxStream expects (N,) or (N, 2), got {arr.shape}")
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        n_frames = int(arr.shape[0])
        if n_frames == 0:
            return
        self.lib.ca_tx_clear_abort(ptr)
        sent = ctypes.c_size_t(0)
        target_played = ctypes.c_uint64(0)
        last_cb = ctypes.c_uint64(0)
        stall_ns = ctypes.c_uint64(0)
        data_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        try:
            # 25 ms stepped wait lets Python SIGINT/SIGTERM interrupt even a 42 s 5 MB burst cleanly!
            while True:
                rc = int(self.lib.ca_tx_play_f32_step(
                    ptr, data_ptr, ctypes.c_size_t(n_frames),
                    ctypes.byref(sent), ctypes.byref(target_played),
                    ctypes.c_uint32(25),
                    ctypes.byref(last_cb), ctypes.byref(stall_ns),
                ))
                if rc == 1:
                    break
                if rc == -4:
                    raise KeyboardInterrupt("CoreAudio TX playback aborted")
                if rc == -5:
                    raise RuntimeError("CoreAudio TX HAL stalled / output device disconnected (>1.5s)")
                if rc < 0:
                    raise RuntimeError(f"ca_tx_play_f32_step failed (rc={rc})")
            hw_tail_ms = int(math.ceil((float(self.info.get("buf_frames", 512)) * 2.0 / max(float(self.info.get("sample_rate", 48000)), 1000.0)) * 1000.0))
            wait_s = max(0.0, float(hw_tail_ms + max(0, int(post_pad_ms))) * 1e-3)
            end_t = time.monotonic() + wait_s
            while time.monotonic() < end_t:
                rem = end_t - time.monotonic()
                if rem > 0.0:
                    time.sleep(min(0.025, rem))
        except BaseException:
            self.lib.ca_tx_abort(ptr)
            raise

    def reset_counters(self) -> None:
        if getattr(self, "_ptr", None):
            self.lib.ca_tx_reset_counters(self._ptr)

    def stats(self) -> dict:
        if not getattr(self, "_ptr", None):
            return {}
        st = _CaStreamStatsC()
        self.lib.ca_tx_get_stats(self._ptr, ctypes.byref(st))
        return _stats_c_to_dict(st)

    def close(self) -> None:
        lock = getattr(self, "_close_lock", None)
        if lock is not None:
            with lock:
                ptr = getattr(self, "_ptr", None)
                self._ptr = None
        else:
            ptr = getattr(self, "_ptr", None)
            self._ptr = None
        if ptr:
            self.lib.ca_tx_close(ptr)

    def __enter__(self) -> "CoreAudioTxStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Wirecast v1.0 Shannon-Limit Engine & Overdrive Sweep")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p_g = sub.add_parser("sweep-gen")
    p_g.add_argument("-o", "--out", type=Path, required=True)
    p_g.add_argument("--fs", type=int, default=48_000, choices=[48_000, 96_000, 192_000])
    p_a = sub.add_parser("sweep-analyze")
    p_a.add_argument("wav", type=Path)
    p_a.add_argument("--fs", type=int, default=48_000, choices=[48_000, 96_000, 192_000])
    p_a.add_argument("--margin", type=float, default=1.5)
    p_a.add_argument("--save-json", type=Path, default=None)
    args = ap.parse_args()

    if args.cmd == "selftest":
        return run_v1_selftest()
    if args.cmd == "sweep-gen":
        wav, g = generate_overdrive_sweep(args.fs)
        i32 = np.round(np.clip(wav, -1.0, 1.0).reshape(-1) * 8388607.0).astype("<i4")
        with wave.open(str(args.out), "wb") as wf:
            wf.setnchannels(2); wf.setsampwidth(3); wf.setframerate(args.fs)
            wf.writeframes(i32.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        print(f"Wrote {args.out} ({len(wav)/args.fs:.2f}s @ {args.fs} Hz 24-bit stereo, bins {g['bin_lo']}..{g['bin_hi']})")
        return 0
    if args.cmd == "sweep-analyze":
        with wave.open(str(args.wav), "rb") as wf:
            ch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            assert sr == args.fs, f"Expected {args.fs} Hz, got {sr} Hz"
            raw = wf.readframes(wf.getnframes())
        if sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            sgn = np.where((b[:, 2] & 0x80) != 0, np.uint8(0xFF), np.uint8(0x00))
            rx = np.column_stack([b, sgn]).reshape(-1).view("<i4").astype(np.float64) / 8388608.0
        else:
            rx = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
        rx = rx.reshape(-1, ch)[:, :2]
        rep = analyze_overdrive_sweep(rx, fs=args.fs, margin_db=args.margin)
        print(json.dumps(rep, indent=2))
        if args.save_json:
            args.save_json.write_text(json.dumps(rep, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

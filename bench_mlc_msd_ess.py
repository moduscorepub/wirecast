#!/usr/bin/env python3
"""bench_mlc_msd_ess.py — Full 5-Part Verification & Benchmark Suite for Speedcast v2.0
Set-Partitioned 2-Level MLC-MSD QC-IRA LDPC + N=256 Bounded-Precision ESS C99 Engine.

Usage:
    uv run --with numpy --with scipy python3 bench_mlc_msd_ess.py --trials 32
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
C_SRC = HERE / "mlc_msd_ess.c"
DYLIB = HERE / ("libmlc_msd_ess.dylib" if sys.platform == "darwin" else "libmlc_msd_ess.so")

C_U8P = ctypes.POINTER(ctypes.c_uint8)
C_I8P = ctypes.POINTER(ctypes.c_int8)
C_I32P = ctypes.POINTER(ctypes.c_int32)
C_F32P = ctypes.POINTER(ctypes.c_float)
C_F64P = ctypes.POINTER(ctypes.c_double)


# =============================================================================
# C99 Library Build & Bindings
# =============================================================================
def compile_and_load(force_rebuild: bool = False) -> ctypes.CDLL:
    cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("No C compiler found")
    need = force_rebuild or (not DYLIB.exists()) or (C_SRC.stat().st_mtime > DYLIB.stat().st_mtime)
    if need:
        cmd = [
            cc, "-O3", "-Wall", "-Wextra", "-Werror",
            "-fno-math-errno", "-fno-trapping-math",
            "-shared", "-fPIC",
        ]
        if sys.platform == "darwin":
            cmd.append("-mcpu=native")
        tmp_out = DYLIB.with_suffix(f".{os.getpid()}.tmp{DYLIB.suffix}")
        cmd += [str(C_SRC), "-o", str(tmp_out), "-lm", "-lpthread"]
        subprocess.run(cmd, check=True)
        os.replace(tmp_out, DYLIB)

    lib = ctypes.CDLL(str(DYLIB))

    lib.mlc_crc32.argtypes = [C_U8P, ctypes.c_int32]
    lib.mlc_crc32.restype = ctypes.c_uint32

    lib.mlc_ldpc_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, C_I32P]
    lib.mlc_ldpc_init.restype = ctypes.c_int32
    lib.mlc_ldpc_encode.argtypes = [ctypes.c_int32, C_U8P, C_U8P]
    lib.mlc_ldpc_syndrome_weight.argtypes = [ctypes.c_int32, C_U8P]
    lib.mlc_ldpc_syndrome_weight.restype = ctypes.c_int32
    lib.mlc_ldpc_decode_sp.argtypes = [ctypes.c_int32, C_F32P, C_U8P, ctypes.c_int32, ctypes.c_float]
    lib.mlc_ldpc_decode_sp.restype = ctypes.c_int32
    lib.mlc_ldpc_decode_sp_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, C_F32P, C_U8P, C_I32P,
        ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
    ]
    lib.mlc_ldpc_decode_sp_batch.restype = ctypes.c_int32

    lib.ess_get_allocated_bytes.argtypes = []
    lib.ess_get_allocated_bytes.restype = ctypes.c_int64
    lib.ess_free.argtypes = [ctypes.c_int32]
    lib.ess_get_limbs.argtypes = []
    lib.ess_get_limbs.restype = ctypes.c_int32
    lib.ess_get_k_bits.argtypes = [ctypes.c_int32]
    lib.ess_get_k_bits.restype = ctypes.c_int32
    lib.ess_get_max_bkt.argtypes = [ctypes.c_int32]
    lib.ess_get_max_bkt.restype = ctypes.c_int32
    lib.ess_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, C_I32P]
    lib.ess_init.restype = ctypes.c_int32
    lib.ess_init_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, C_I32P, C_I32P]
    lib.ess_init_sweep.restype = ctypes.c_int32
    lib.ess_init_from_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.ess_init_from_sweep.restype = ctypes.c_int32
    lib.ess_get_marginal.argtypes = [ctypes.c_int32, C_F64P]
    lib.ess_get_marginal.restype = ctypes.c_int32
    lib.ess_get_marginal_from_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, C_F64P]
    lib.ess_get_marginal_from_sweep.restype = ctypes.c_int32
    lib.ess_encode.argtypes = [ctypes.c_int32, C_U8P, C_U8P]
    lib.ess_encode.restype = ctypes.c_int32
    lib.ess_decode.argtypes = [ctypes.c_int32, C_U8P, C_U8P]
    lib.ess_decode.restype = ctypes.c_int32

    lib.mlc_map_symbols.argtypes = [
        C_U8P, C_U8P, C_U8P, C_U8P, C_U8P,
        C_U8P, C_U8P, C_F32P, ctypes.c_int32, C_I32P, C_F32P,
    ]
    lib.mlc_demap_l0.argtypes = [
        C_F32P, C_F32P, C_F32P, C_U8P, C_U8P, C_U8P, C_F32P, ctypes.c_int32, C_F32P,
    ]
    lib.mlc_demap_l1.argtypes = [
        C_F32P, C_F32P, C_F32P, C_U8P, C_U8P, C_U8P, C_F32P, C_U8P, ctypes.c_int32, C_F32P,
    ]
    lib.mlc_slice_upper.argtypes = [
        C_F32P, C_F32P, C_U8P, C_U8P, C_U8P, C_U8P, C_U8P, ctypes.c_int32,
        C_U8P, C_U8P, C_U8P, C_I32P, C_I32P, C_I32P, C_F32P,
    ]
    lib.mlc_decode_cw_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        C_F32P, C_F32P, C_F32P, C_U8P, C_U8P, C_U8P, C_F32P,
        ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
        C_U8P, C_U8P, C_U8P, C_U8P, C_U8P, C_I32P, C_I32P, C_I32P,
        C_I32P, C_I32P, C_F32P,
    ]
    lib.mlc_decode_cw_batch.restype = ctypes.c_int32

    lib.mlc_cw_payload_bytes.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        C_I32P, C_U8P, C_U8P,
    ]
    lib.mlc_cw_payload_bytes.restype = ctypes.c_int32
    lib.mlc_pack_cw_payload.argtypes = [
        C_U8P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        C_I32P, C_U8P, C_U8P, C_U8P, C_U8P, C_U8P, C_U8P, C_U8P,
    ]
    lib.mlc_pack_cw_payload.restype = ctypes.c_int32
    lib.mlc_unpack_and_chase1.argtypes = [
        C_U8P, ctypes.c_int32, C_U8P, ctypes.c_int32,
        C_I32P, C_U8P, C_U8P, C_U8P, C_U8P, C_U8P,
        ctypes.c_int32, ctypes.c_int32, C_I32P, C_I32P, C_I32P,
        C_U8P, ctypes.c_int32, C_I32P,
    ]
    lib.mlc_unpack_and_chase1.restype = ctypes.c_int32
    lib.mlc_unpack_cw_no_chase.argtypes = [
        C_U8P, ctypes.c_int32, C_U8P, ctypes.c_int32,
        C_U8P, C_U8P, C_U8P, C_U8P, C_U8P,
        ctypes.c_int32, ctypes.c_int32, C_I32P,
        C_U8P, C_U8P, C_I32P, C_I32P, ctypes.c_int32,
    ]
    lib.mlc_unpack_cw_no_chase.restype = ctypes.c_int32
    lib.mlc_chase1_salvage_only.argtypes = [
        C_I32P, C_U8P, C_U8P, C_U8P, C_U8P, C_U8P,
        ctypes.c_int32, ctypes.c_int32, C_I32P, C_I32P, C_I32P,
        C_U8P, C_U8P, C_I32P, C_I32P, ctypes.c_int32,
    ]
    lib.mlc_chase1_salvage_only.restype = ctypes.c_int32

    lib.mlc_hard_slice.argtypes = [
        C_F32P, C_F32P, C_U8P, C_U8P, C_U8P, ctypes.c_int32, C_F32P,
    ]
    lib.mlc_encode_cws_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        C_F32P, C_U8P, C_U8P, C_I32P, C_I32P, ctypes.c_int32, C_U8P, ctypes.c_int32, C_F32P,
    ]
    lib.mlc_encode_cws_batch.restype = ctypes.c_int32
    lib.mlc_decode_cws_full_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        C_U8P, C_F32P, C_F32P, C_F32P, C_U8P, C_U8P, C_U8P, C_F32P, C_I32P, C_I32P,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
        ctypes.c_int32, C_U8P, C_U8P, ctypes.c_int32,
        C_U8P, C_F32P, C_I32P, C_I32P, C_I32P, C_I32P, C_I32P,
    ]
    lib.mlc_decode_cws_full_batch.restype = ctypes.c_int32
    lib.mlc_decode_cws_full_batch_diag.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        C_U8P, C_F32P, C_F32P, C_F32P, C_U8P, C_U8P, C_U8P, C_F32P, C_I32P, C_I32P,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
        ctypes.c_int32, C_U8P, C_U8P, ctypes.c_int32,
        C_U8P, C_F32P, C_I32P, C_I32P, C_I32P, C_I32P, C_I32P,
        C_I32P, C_I32P,
    ]
    lib.mlc_decode_cws_full_batch_diag.restype = ctypes.c_int32
    lib.mlc_decode_cws_packed_batch_diag.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        C_U8P, C_F32P, C_F32P, C_F32P, C_U8P, C_U8P, C_U8P, C_F32P, C_I32P, C_I32P,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
        ctypes.c_int32, C_U8P, C_U8P, ctypes.c_int32,
        C_U8P, C_F32P, C_I32P, C_I32P, C_I32P,
        C_F32P, C_U8P, C_U8P, C_I8P, C_I32P,
    ]
    lib.mlc_decode_cws_packed_batch_diag.restype = ctypes.c_int32

    lib.kaiser_sinc_warp_f64.argtypes = [
        C_F64P, ctypes.c_int64, C_F64P, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, C_F64P,
    ]
    lib.kaiser_sinc_warp_f64.restype = ctypes.c_int32
    lib.kaiser_sinc_warp_stereo_f64.argtypes = [
        C_F64P, ctypes.c_int64, C_F64P, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, C_F64P,
    ]
    lib.kaiser_sinc_warp_stereo_f64.restype = ctypes.c_int32

    return lib


# =============================================================================
# QC-IRA Protograph Construction + Exact Girth-6 Verification
# =============================================================================
def build_qc_ira(mb: int, kb: int, z: int, col_wts: list[int], seed: int) -> np.ndarray:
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
            raise RuntimeError(f"Girth-6 placement failed at col={c}, mb={mb}, kb={kb}, z={z}")
    return np.ascontiguousarray(H, dtype=np.int32)


def count_4cycles_full(mb: int, kb: int, z: int, H_data: np.ndarray) -> int:
    """Count 4-cycles in full lifted QC-IRA matrix [H_d | H_p]. Must be 0 for girth >= 6."""
    rmid = mb // 2
    pa_sh = 1 % z
    nb = kb + mb
    H_full = np.full((mb, nb), -1, dtype=np.int32)
    H_full[:, :kb] = H_data
    H_full[0, kb] = pa_sh
    H_full[rmid, kb] = 0
    H_full[mb - 1, kb] = pa_sh
    for r in range(mb):
        if r > 0:
            H_full[r, kb + r] = 0
        if r < mb - 1:
            H_full[r, kb + r + 1] = 0

    cycles = 0
    for r1 in range(mb):
        for r2 in range(r1 + 1, mb):
            seen: dict[int, int] = {}
            for c in range(nb):
                s1 = int(H_full[r1, c])
                s2 = int(H_full[r2, c])
                if s1 >= 0 and s2 >= 0:
                    d = (s1 - s2) % z
                    cycles += seen.get(d, 0)
                    seen[d] = seen.get(d, 0) + 1
    return cycles


# =============================================================================
# ESS Weight Helpers & Exact Bucket Energy Formulas
# =============================================================================
def ess_weights_quadratic(div: float) -> np.ndarray:
    a = np.arange(32, dtype=np.float64)
    e = (a + 0.5) ** 2 - 0.25  # exact a*(a+1)
    return np.ascontiguousarray(np.floor(e / div + 0.5).astype(np.int32))


def bucket_mean_sq_energy(mid: int) -> np.ndarray:
    """Exact E[a_int^2 | bkt=b] for centered odd PAM with uniform mid/coded/sign bits."""
    S = float(1 << (mid + 3))
    b = np.arange(32, dtype=np.float64)
    return (S * S) * ((b + 0.5) ** 2 + 1.0 / 12.0) - 1.0 / 3.0


def solve_mb_prior(e2: np.ndarray, target_h: float) -> np.ndarray:
    if target_h >= math.log2(len(e2)) - 1e-9:
        return np.full(len(e2), 1.0 / len(e2), dtype=np.float64)

    def _ent(nu: float) -> tuple[float, np.ndarray]:
        lw = -nu * e2
        lw -= lw.max()
        p = np.exp(lw)
        p /= p.sum()
        nz = p > 1e-15
        return float(-np.sum(p[nz] * np.log2(p[nz]))), p

    lo, hi = 0.0, 1e-6
    while _ent(hi)[0] > target_h:
        hi *= 2.0
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if _ent(m)[0] > target_h:
            lo = m
        else:
            hi = m
    return _ent(0.5 * (lo + hi))[1]


def ccdm_rate_bits_per_sym(p: np.ndarray, n_syms: int) -> tuple[float, float]:
    """Exact 32-bucket Prefix-CCDM achieved rate (bits/sym) and exact mean bucket energy."""
    raw = p * n_syms
    cnt = np.floor(raw).astype(np.int64)
    rem = n_syms - int(cnt.sum())
    if rem > 0:
        cnt[np.argsort(-(raw - cnt))[:rem]] += 1
    log2_mult = (math.lgamma(n_syms + 1) - sum(math.lgamma(int(c) + 1) for c in cnt)) / math.log(2.0)
    k_ccdm = max(0, int(math.floor(log2_mult)) - 2)
    p_emp = cnt / float(n_syms)
    e_bkt = np.arange(32, dtype=np.float64)
    e_exact = (e_bkt + 0.5) ** 2 + 1.0 / 12.0
    return k_ccdm / float(n_syms), float(np.sum(p_emp * e_exact))


def shannon_snr_db_for_rate_1d(r_1d: float) -> float:
    return 10.0 * math.log10(max(2.0 ** (2.0 * r_1d) - 1.0, 1e-30))


def multiband_shannon_gap_db(snrs_db: list[float], weights: list[float], r_1d_total: float) -> float:
    """Exact uniform-SNR shift delta (dB) such that sum_b w_b * 0.5*log2(1 + SNR_b * 10^(-delta/10)) = r_1d."""
    snrs_lin = np.array([10.0 ** (s / 10.0) for s in snrs_db], dtype=np.float64)
    w = np.array(weights, dtype=np.float64)

    def _cap(delta_db: float) -> float:
        scale = 10.0 ** (-delta_db / 10.0)
        return float(np.sum(w * 0.5 * np.log2(1.0 + snrs_lin * scale)))

    lo, hi = -10.0, 40.0
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if _cap(m) > r_1d_total:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


# =============================================================================
# Unified Multi-Band MLC-MSD + BP-ESS Codec Wrapper
# =============================================================================
class MlcMsdEssCodec:
    def __init__(
        self,
        lib: ctypes.CDLL,
        slot_l0: int,
        slot_l1: int,
        mb0: int,
        kb0: int,
        z0: int,
        mb1: int,
        kb1: int,
        z1: int,
        band_configs: list[dict],
        N_ess: int = 256,
    ):
        self.lib = lib
        self.slot_l0 = slot_l0
        self.slot_l1 = slot_l1
        self.k0 = kb0 * z0
        self.m0 = mb0 * z0
        self.n_syms = (kb0 + mb0) * z0
        self.k1 = kb1 * z1
        self.m1 = mb1 * z1
        assert (kb1 + mb1) * z1 == self.n_syms
        self.N_ess = N_ess
        assert self.n_syms % N_ess == 0
        self.n_blks = self.n_syms // N_ess

        self.bands = band_configs
        assert sum(b["n_blks"] for b in band_configs) == self.n_blks

        n_bands = len(band_configs)
        self.mid_bits_band = np.ascontiguousarray([b["mid"] for b in band_configs], dtype=np.uint8)
        self.max_bkt_band = np.ascontiguousarray([b["max_bkt"] for b in band_configs], dtype=np.uint8)
        self.log_prior_bands = np.ascontiguousarray(
            np.vstack([b["log_prior"] for b in band_configs]), dtype=np.float32
        )

        self.band_id = np.empty(self.n_syms, dtype=np.uint8)
        self.d_scale = np.empty(self.n_syms, dtype=np.float32)
        self.ess_slot_of_blk = np.empty(self.n_blks, dtype=np.int32)

        blk_pos = 0
        for bi, b in enumerate(band_configs):
            nb = b["n_blks"]
            s0 = blk_pos * N_ess
            s1 = (blk_pos + nb) * N_ess
            self.band_id[s0:s1] = bi
            self.d_scale[s0:s1] = np.float32(b["d_scale"])
            self.ess_slot_of_blk[blk_pos : blk_pos + nb] = int(b["ess_slot"])
            blk_pos += nb

        self.band_id = np.ascontiguousarray(self.band_id)
        self.d_scale = np.ascontiguousarray(self.d_scale)
        self.ess_slot_of_blk = np.ascontiguousarray(self.ess_slot_of_blk)

        self.payload_bytes = int(
            lib.mlc_cw_payload_bytes(
                self.k0, self.k1, self.n_syms, self.N_ess,
                self.ess_slot_of_blk.ctypes.data_as(C_I32P),
                self.band_id.ctypes.data_as(C_U8P),
                self.mid_bits_band.ctypes.data_as(C_U8P),
            )
        )
        assert self.payload_bytes > 0
        # Exact total information bits (excluding 32-bit CRC so rate is strictly net payload rate!)
        self.k_net_bits = self.payload_bytes * 8
        self.r_1d = self.k_net_bits / float(self.n_syms)
        self.r_2d = 2.0 * self.r_1d

    def encode_batch(self, payloads: list[np.ndarray]) -> dict:
        n_cw = len(payloads)
        N = self.n_syms
        x_norm = np.empty((n_cw, N), dtype=np.float32)
        b0_all = np.empty((n_cw, N), dtype=np.uint8)
        b1_all = np.empty((n_cw, N), dtype=np.uint8)
        ea_all = np.empty((n_cw, N), dtype=np.uint8)
        mv_all = np.empty((n_cw, N), dtype=np.uint8)
        sg_all = np.empty((n_cw, N), dtype=np.uint8)
        a_int_all = np.empty((n_cw, N), dtype=np.int32)

        for c in range(n_cw):
            pl = np.ascontiguousarray(payloads[c], dtype=np.uint8)
            assert len(pl) == self.payload_bytes
            b0 = b0_all[c]
            b1 = b1_all[c]
            ea = ea_all[c]
            mv = mv_all[c]
            sg = sg_all[c]
            rc = self.lib.mlc_pack_cw_payload(
                pl.ctypes.data_as(C_U8P), self.payload_bytes,
                self.k0, self.k1, N, self.N_ess,
                self.ess_slot_of_blk.ctypes.data_as(C_I32P),
                self.band_id.ctypes.data_as(C_U8P),
                self.mid_bits_band.ctypes.data_as(C_U8P),
                b0.ctypes.data_as(C_U8P), b1.ctypes.data_as(C_U8P),
                ea.ctypes.data_as(C_U8P), mv.ctypes.data_as(C_U8P), sg.ctypes.data_as(C_U8P),
            )
            assert rc == 0, f"mlc_pack_cw_payload failed rc={rc}"
            self.lib.mlc_ldpc_encode(self.slot_l0, b0.ctypes.data_as(C_U8P), b0[self.k0:].ctypes.data_as(C_U8P))
            self.lib.mlc_ldpc_encode(self.slot_l1, b1.ctypes.data_as(C_U8P), b1[self.k1:].ctypes.data_as(C_U8P))
            self.lib.mlc_map_symbols(
                b0.ctypes.data_as(C_U8P), b1.ctypes.data_as(C_U8P),
                ea.ctypes.data_as(C_U8P), mv.ctypes.data_as(C_U8P), sg.ctypes.data_as(C_U8P),
                self.band_id.ctypes.data_as(C_U8P), self.mid_bits_band.ctypes.data_as(C_U8P),
                self.d_scale.ctypes.data_as(C_F32P), N,
                a_int_all[c].ctypes.data_as(C_I32P), x_norm[c].ctypes.data_as(C_F32P),
            )

        return {
            "x_norm": np.ascontiguousarray(x_norm),
            "b0": b0_all, "b1": b1_all,
            "ess_amp": ea_all, "mid_val": mv_all, "sgn": sg_all,
            "a_int": a_int_all,
        }

    def decode_batch(
        self,
        y_norm: np.ndarray,
        sigma2: np.ndarray,
        max_iter_l0: int = 100,
        damp_l0: float = 1.0,
        max_iter_l1: int = 80,
        damp_l1: float = 1.0,
        n_threads: int = 8,
    ) -> dict:
        n_cw, N = y_norm.shape
        assert N == self.n_syms
        y_c = np.ascontiguousarray(y_norm, dtype=np.float32)
        s2_c = np.ascontiguousarray(sigma2, dtype=np.float32)
        b0_hat = np.empty((n_cw, N), dtype=np.uint8)
        b1_hat = np.empty((n_cw, N), dtype=np.uint8)
        ea_hat = np.empty((n_cw, N), dtype=np.uint8)
        mv_hat = np.empty((n_cw, N), dtype=np.uint8)
        sg_hat = np.empty((n_cw, N), dtype=np.uint8)
        qu_hat = np.empty((n_cw, N), dtype=np.int32)
        st0 = np.empty(n_cw, dtype=np.int32)
        st1 = np.empty(n_cw, dtype=np.int32)
        ci = np.empty((n_cw, 2), dtype=np.int32)
        ca = np.empty((n_cw, 2), dtype=np.int32)
        cm = np.empty((n_cw, 2), dtype=np.float32)

        t0 = time.perf_counter()
        self.lib.mlc_decode_cw_batch(
            self.slot_l0, self.slot_l1, n_cw, N,
            y_c.ctypes.data_as(C_F32P), s2_c.ctypes.data_as(C_F32P),
            self.d_scale.ctypes.data_as(C_F32P), self.band_id.ctypes.data_as(C_U8P),
            self.mid_bits_band.ctypes.data_as(C_U8P), self.max_bkt_band.ctypes.data_as(C_U8P),
            self.log_prior_bands.ctypes.data_as(C_F32P),
            max_iter_l0, ctypes.c_float(damp_l0), max_iter_l1, ctypes.c_float(damp_l1),
            n_threads,
            b0_hat.ctypes.data_as(C_U8P), b1_hat.ctypes.data_as(C_U8P),
            ea_hat.ctypes.data_as(C_U8P), mv_hat.ctypes.data_as(C_U8P), sg_hat.ctypes.data_as(C_U8P),
            qu_hat.ctypes.data_as(C_I32P), st0.ctypes.data_as(C_I32P), st1.ctypes.data_as(C_I32P),
            ci.ctypes.data_as(C_I32P), ca.ctypes.data_as(C_I32P), cm.ctypes.data_as(C_F32P),
        )
        t_phy_ms = (time.perf_counter() - t0) * 1e3

        # Stage-2 ESS + CRC-32 + Chase-1 unpack
        payloads_out = np.zeros((n_cw, self.payload_bytes), dtype=np.uint8)
        unpack_ok = np.zeros(n_cw, dtype=np.int32)
        salvage_mask = np.full(n_cw, -1, dtype=np.int32)
        t1 = time.perf_counter()
        for c in range(n_cw):
            if st0[c] > 0 and st1[c] > 0:
                sm = ctypes.c_int32(-1)
                rc = self.lib.mlc_unpack_and_chase1(
                    b0_hat[c].ctypes.data_as(C_U8P), self.k0,
                    b1_hat[c].ctypes.data_as(C_U8P), self.k1,
                    qu_hat[c].ctypes.data_as(C_I32P),
                    ea_hat[c].ctypes.data_as(C_U8P), mv_hat[c].ctypes.data_as(C_U8P), sg_hat[c].ctypes.data_as(C_U8P),
                    self.band_id.ctypes.data_as(C_U8P), self.mid_bits_band.ctypes.data_as(C_U8P),
                    N, self.N_ess, self.ess_slot_of_blk.ctypes.data_as(C_I32P),
                    ci[c].ctypes.data_as(C_I32P), ca[c].ctypes.data_as(C_I32P),
                    payloads_out[c].ctypes.data_as(C_U8P), self.payload_bytes,
                    ctypes.byref(sm),
                )
                unpack_ok[c] = 1 if rc == 0 else 0
                salvage_mask[c] = sm.value
        t_stage2_ms = (time.perf_counter() - t1) * 1e3

        return {
            "b0_hat": b0_hat, "b1_hat": b1_hat,
            "ess_amp": ea_hat, "mid_val": mv_hat, "sgn": sg_hat, "qu": qu_hat,
            "st0": st0, "st1": st1, "chase_idx": ci, "chase_alt_qu": ca, "chase_margin": cm,
            "payloads": payloads_out, "unpack_ok": unpack_ok, "salvage_mask": salvage_mask,
            "t_phy_ms": t_phy_ms, "t_stage2_ms": t_stage2_ms,
        }


def make_band_from_sweep(
    lib: ctypes.CDLL,
    sweep_slot: int,
    dst_slot: int,
    L_target: int,
    mid: int,
    n_blks: int,
    N_ess: int = 256,
) -> dict:
    k_ess = int(lib.ess_init_from_sweep(dst_slot, sweep_slot, L_target))
    assert k_ess >= 0, f"ess_init_from_sweep failed for L={L_target}"
    max_bkt = int(lib.ess_get_max_bkt(dst_slot))
    p = np.zeros(32, dtype=np.float64)
    assert lib.ess_get_marginal(dst_slot, p.ctypes.data_as(C_F64P)) == 0
    e2 = bucket_mean_sq_energy(mid)
    mean_e2 = float(np.sum(p * e2))
    d_scale = float(1.0 / math.sqrt(mean_e2))
    log_prior = np.where(p > 1e-30, np.log(np.maximum(p, 1e-30)), -1e30).astype(np.float32)
    return {
        "mid": mid,
        "L": L_target,
        "k_ess": k_ess,
        "h_ess": k_ess / float(N_ess),
        "ess_slot": dst_slot,
        "max_bkt": max_bkt,
        "n_blks": n_blks,
        "p": p,
        "mean_e2": mean_e2,
        "d_scale": d_scale,
        "log_prior": log_prior,
    }


# =============================================================================
# [1/6] Bijection, ESS_LIMBS Guard, Single-Pass L_max BP-ESS & Rate Loss
# =============================================================================
def run_bench_1(lib: ctypes.CDLL) -> None:
    print("\n" + "=" * 100)
    print("[1/6] Set-Partition Bijection (mid=2..7), ESS_LIMBS Guard, Single-Pass L_max BP-ESS & Rate Loss")
    print("=" * 100)

    # 1A. Exhaustive / high-coverage bijection + bucket alignment check across ALL mid in 2..7
    rng = np.random.default_rng(202601)
    for mid in range(2, 8):
        M_pam = 1 << (mid + 8)
        a_max = M_pam - 1
        q_half = 1 << (mid + 5)
        n_test = min(M_pam, 8192)
        if M_pam <= 8192:
            # Exhaustive check of EVERY single constellation point!
            ks = np.arange(M_pam, dtype=np.int32)
        else:
            # All edges + dense random interior
            ks = np.unique(np.concatenate([
                np.arange(0, 512, dtype=np.int32),
                np.arange(M_pam // 2 - 256, M_pam // 2 + 256, dtype=np.int32),
                np.arange(M_pam - 512, M_pam, dtype=np.int32),
                rng.integers(0, M_pam, size=6656, dtype=np.int32),
            ]))
            n_test = len(ks)
        b0 = (ks & 1).astype(np.uint8)
        b1 = ((ks >> 1) & 1).astype(np.uint8)
        qu = ks >> 2
        sgn = (qu < q_half).astype(np.uint8)
        m = np.where(sgn == 0, qu - q_half, q_half - 1 - qu)
        ea = (m >> mid).astype(np.uint8)
        mv = (m & ((1 << mid) - 1)).astype(np.uint8)

        band_id = np.zeros(n_test, dtype=np.uint8)
        mid_arr = np.array([mid], dtype=np.uint8)
        max_bkt_arr = np.array([31], dtype=np.uint8)
        d_sc = np.ones(n_test, dtype=np.float32)
        a_out = np.empty(n_test, dtype=np.int32)
        x_out = np.empty(n_test, dtype=np.float32)
        lib.mlc_map_symbols(
            b0.ctypes.data_as(C_U8P), b1.ctypes.data_as(C_U8P),
            ea.ctypes.data_as(C_U8P), mv.ctypes.data_as(C_U8P), sgn.ctypes.data_as(C_U8P),
            band_id.ctypes.data_as(C_U8P), mid_arr.ctypes.data_as(C_U8P),
            d_sc.ctypes.data_as(C_F32P), n_test,
            a_out.ctypes.data_as(C_I32P), x_out.ctypes.data_as(C_F32P),
        )
        expected_a = 2 * ks - a_max
        assert np.array_equal(a_out, expected_a), f"a_int mismatch for mid={mid}"
        bkt_check = (np.abs(a_out) - 1) >> (mid + 3)
        assert np.array_equal(bkt_check, ea), f"bucket formula mismatch for mid={mid}"

        # Round-trip through mlc_slice_upper
        ea_r = np.empty(n_test, dtype=np.uint8)
        mv_r = np.empty(n_test, dtype=np.uint8)
        sg_r = np.empty(n_test, dtype=np.uint8)
        qu_r = np.empty(n_test, dtype=np.int32)
        lib.mlc_slice_upper(
            x_out.ctypes.data_as(C_F32P), d_sc.ctypes.data_as(C_F32P),
            band_id.ctypes.data_as(C_U8P), mid_arr.ctypes.data_as(C_U8P),
            max_bkt_arr.ctypes.data_as(C_U8P),
            b0.ctypes.data_as(C_U8P), b1.ctypes.data_as(C_U8P), n_test,
            ea_r.ctypes.data_as(C_U8P), mv_r.ctypes.data_as(C_U8P), sg_r.ctypes.data_as(C_U8P),
            qu_r.ctypes.data_as(C_I32P), None, None, None,
        )
        assert np.array_equal(ea_r, ea) and np.array_equal(mv_r, mv) and np.array_equal(sg_r, sgn) and np.array_equal(qu_r, qu)
    print("  [PASS] Canonical Set-Partition Bijection & Bucket Alignment verified across ALL mid in {2,3,4,5,6,7} (1M..1G-QAM)")

    # 1B. Mandatory ESS_LIMBS overflow guard verification
    limbs = int(lib.ess_get_limbs())
    w12 = ess_weights_quadratic(12.0)
    w16 = ess_weights_quadratic(16.0)
    w_ex = ess_weights_quadratic(2.0)  # exact a*(a+1)/2
    rc_ovf = int(lib.ess_init(31, 280, 12000, w12.ctypes.data_as(C_I32P)))
    assert rc_ovf == -1 and int(lib.ess_get_k_bits(31)) == -1, f"Expected overflow rejection, got {rc_ovf}"
    print(f"  [PASS] ESS_LIMBS={limbs} overflow guard: ess_init(N=280, L=12000 -> k>={(limbs-1)*64}) rejected with rc={rc_ovf}")

    # 1C. Single-pass L_max sweep vs 18x binary-search DP speedup + bit-exact translation invariance
    N_ess = 256
    L_max_12 = 5600
    L_max_16 = 4200
    k_by_L12 = np.zeros(L_max_12 + 1, dtype=np.int32)
    k_by_L16 = np.zeros(L_max_16 + 1, dtype=np.int32)

    t0 = time.perf_counter()
    kmax12 = int(lib.ess_init_sweep(0, N_ess, L_max_12, w12.ctypes.data_as(C_I32P), k_by_L12.ctypes.data_as(C_I32P)))
    t_sweep12_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    kmax16 = int(lib.ess_init_sweep(1, N_ess, L_max_16, w16.ctypes.data_as(C_I32P), k_by_L16.ctypes.data_as(C_I32P)))
    t_sweep16_ms = (time.perf_counter() - t0) * 1e3

    # Time 6-band setup via single-pass sweep + 6x ess_init_from_sweep vs 6 bands x 13-iter binary search (~18x+ DP calls)
    target_ks = [768, 896, 980, 1050, 1120, 1180]
    t0 = time.perf_counter()
    k_tmp = np.zeros(L_max_12 + 1, dtype=np.int32)
    lib.ess_init_sweep(2, N_ess, L_max_12, w12.ctypes.data_as(C_I32P), k_tmp.ctypes.data_as(C_I32P))
    chosen_Ls = []
    for bi, tk in enumerate(target_ks):
        L_hit = int(np.searchsorted(k_tmp, tk))
        chosen_Ls.append(L_hit)
        assert lib.ess_init_from_sweep(10 + bi, 2, L_hit) == k_tmp[L_hit]
    t_6band_sweep_ms = (time.perf_counter() - t0) * 1e3

    # Benchmark 18 binary-search direct ess_init calls (e.g. 6 bands * 3 probes or 1 band * 18 probes)
    t0 = time.perf_counter()
    bsearch_calls = 0
    for tk in target_ks:
        lo, hi = 1, L_max_12
        for _ in range(13):  # log2(5600) = 13 steps per band (78 total)
            mid_L = (lo + hi) // 2
            kv = int(lib.ess_init(30, N_ess, mid_L, w12.ctypes.data_as(C_I32P)))
            bsearch_calls += 1
            if kv < tk:
                lo = mid_L + 1
            else:
                hi = mid_L
    t_6band_bsearch_ms = (time.perf_counter() - t0) * 1e3
    # Also exact 18-call direct binary-search comparison (single-band / 18x calls)
    t0 = time.perf_counter()
    lo, hi = 1, L_max_12
    for _ in range(18):
        mid_L = (lo + hi) // 2
        kv = int(lib.ess_init(30, N_ess, mid_L, w12.ctypes.data_as(C_I32P)))
        if kv < 1100:
            lo = min(hi, mid_L + 1)
        else:
            hi = max(lo, mid_L)
    t_18call_bsearch_ms = (time.perf_counter() - t0) * 1e3

    # Verify bit-exact parity of sweep vs direct ess_init + 500/500 bijectivity for both /12 and /16
    for label, sw_slot, div_w, L_chk in [("/12.0", 0, w12, 2600), ("/16.0", 1, w16, 1950)]:
        k_sw = int(lib.ess_init_from_sweep(20, sw_slot, L_chk))
        k_dr = int(lib.ess_init(21, N_ess, L_chk, div_w.ctypes.data_as(C_I32P)))
        assert k_sw == k_dr and k_sw > 0
        p_sw = np.zeros(32, dtype=np.float64)
        p_dr = np.zeros(32, dtype=np.float64)
        assert lib.ess_get_marginal(20, p_sw.ctypes.data_as(C_F64P)) == 0
        assert lib.ess_get_marginal(21, p_dr.ctypes.data_as(C_F64P)) == 0
        assert np.array_equal(p_sw, p_dr), f"Marginal mismatch sweep vs direct for {label}"

        amps_sw = np.empty(N_ess, dtype=np.uint8)
        amps_dr = np.empty(N_ess, dtype=np.uint8)
        bits_dec = np.empty(k_sw, dtype=np.uint8)
        t_enc = 0.0
        t_dec = 0.0
        for _ in range(500):
            bits = rng.integers(0, 2, size=k_sw, dtype=np.uint8)
            ts = time.perf_counter()
            assert lib.ess_encode(20, bits.ctypes.data_as(C_U8P), amps_sw.ctypes.data_as(C_U8P)) == 0
            t_enc += time.perf_counter() - ts
            assert lib.ess_encode(21, bits.ctypes.data_as(C_U8P), amps_dr.ctypes.data_as(C_U8P)) == 0
            assert np.array_equal(amps_sw, amps_dr), f"Encode mismatch sweep vs direct ({label})"
            ts = time.perf_counter()
            assert lib.ess_decode(20, amps_sw.ctypes.data_as(C_U8P), bits_dec.ctypes.data_as(C_U8P)) == 0
            t_dec += time.perf_counter() - ts
            assert np.array_equal(bits, bits_dec), f"ESS bijectivity failed ({label})"
        print(
            f"  [PASS] BP-ESS {label} (N=256, L={L_chk}, k={k_sw}): 500/500 exact bijection + "
            f"100% bit-exact sweep==direct | enc={t_enc/500*1e6:.2f} us/blk, dec={t_dec/500*1e6:.2f} us/blk"
        )

    mem12_mb = ((N_ess + 1) * (L_max_12 + 1) * 4) / (1024 * 1024)
    mem16_mb = ((N_ess + 1) * (L_max_16 + 1) * 4) / (1024 * 1024)
    print(f"  Single-Pass Sweep Timing & Footprint:")
    print(f"    /12.0 sweep (L_max={L_max_12}, k_max={kmax12}): {t_sweep12_ms:.2f} ms ({mem12_mb:.2f} MiB)")
    print(f"    /16.0 sweep (L_max={L_max_16}, k_max={kmax16}): {t_sweep16_ms:.2f} ms ({mem16_mb:.2f} MiB)")
    print(
        f"    6-band setup: single-pass sweep+copy = {t_6band_sweep_ms:.2f} ms vs "
        f"6x13-step bsearch ({bsearch_calls} DP calls) = {t_6band_bsearch_ms:.2f} ms "
        f"({t_6band_bsearch_ms/t_6band_sweep_ms:.1f}x faster!)"
    )
    print(
        f"    18x direct ess_init bsearch = {t_18call_bsearch_ms:.2f} ms vs "
        f"1x sweep = {t_sweep12_ms:.2f} ms ({t_18call_bsearch_ms/t_sweep12_ms:.1f}x faster!)"
    )

    # 1D. Rate Loss Comparison: N=256 BP-ESS (/12, /16, exact a(a+1)/2) vs 32-bucket Prefix-CCDM (N=256, N=6144)
    # Build exact quadratic sweep up to L_max_ex=33000 (covers up to H~4.85)
    L_max_ex = 33000
    k_by_Lex = np.zeros(L_max_ex + 1, dtype=np.int32)
    lib.ess_init_sweep(3, N_ess, L_max_ex, w_ex.ctypes.data_as(C_I32P), k_by_Lex.ctypes.data_as(C_I32P))

    e_bkt = (np.arange(32, dtype=np.float64) + 0.5) ** 2 + 1.0 / 12.0
    print("\n  Rate Loss & Shaping Energy Penalty vs Exact Continuous Maxwell-Boltzmann (N=256, A=32 buckets):")
    print(
        "  H_tgt | ESS/12.0 (b/s, dB loss) | ESS/16.0 (b/s, dB loss) | ESS-Exact (b/s, dB)  "
        "| CCDM-256 (b/s, dB) | CCDM-6144 (b/s, dB)"
    )
    print("  " + "-" * 108)
    for H_tgt in [2.50, 3.00, 3.50, 4.00, 4.50, 4.75]:
        p_mb = solve_mb_prior(e_bkt, H_tgt)
        E_mb = float(np.sum(p_mb * e_bkt))
        # Exact target rate for each method matched to equal energy OR equal rate -> measure total dB loss = 10*log10(E/E_mb) + 6.0206*(H_tgt - R)
        tk = int(round(H_tgt * N_ess))

        def eval_ess(sw_s: int, k_arr: np.ndarray) -> tuple[float, float]:
            L_hit = int(np.searchsorted(k_arr, tk))
            L_hit = min(L_hit, len(k_arr) - 1)
            p_e = np.zeros(32, dtype=np.float64)
            lib.ess_get_marginal_from_sweep(sw_s, L_hit, p_e.ctypes.data_as(C_F64P))
            E_e = float(np.sum(p_e * e_bkt))
            R_e = float(k_arr[L_hit]) / float(N_ess)
            # Energy-equivalent SNR loss relative to MB at same rate R_e:
            p_mb_r = solve_mb_prior(e_bkt, R_e)
            E_mb_r = float(np.sum(p_mb_r * e_bkt))
            return R_e, 10.0 * math.log10(E_e / E_mb_r)

        r12, db12 = eval_ess(0, k_by_L12)
        r16, db16 = eval_ess(1, k_by_L16)
        rex, dbex = eval_ess(3, k_by_Lex)

        r_c256, E_c256 = ccdm_rate_bits_per_sym(p_mb, 256)
        E_mb_c256 = float(np.sum(solve_mb_prior(e_bkt, r_c256) * e_bkt))
        db_c256 = 10.0 * math.log10(E_c256 / E_mb_c256)

        r_c6144, E_c6144 = ccdm_rate_bits_per_sym(p_mb, 6144)
        E_mb_c6144 = float(np.sum(solve_mb_prior(e_bkt, r_c6144) * e_bkt))
        db_c6144 = 10.0 * math.log10(E_c6144 / E_mb_c6144)

        print(
            f"  {H_tgt:5.2f} | {r12:6.3f} ({db12:+6.3f} dB)    | {r16:6.3f} ({db16:+6.3f} dB)    | "
            f"{rex:6.3f} ({dbex:+6.3f} dB) | {r_c256:6.3f} ({db_c256:+6.3f} dB) | {r_c6144:6.3f} ({db_c6144:+6.3f} dB)"
        )
    lib.ess_free(3)

    # 1E. FL3 Zero-Copy Sweep View RAM, O(1) Binding & Refcount Lifetime Proof (32 slots <= 10 MB!)
    for s in range(32):
        lib.ess_free(s)
    assert int(lib.ess_get_allocated_bytes()) == 0, f"Expected 0 ESS bytes after free, got {lib.ess_get_allocated_bytes()}"

    L_max_fl3 = 6000
    k_fl3 = np.zeros(L_max_fl3 + 1, dtype=np.int32)
    assert int(lib.ess_init_sweep(0, N_ess, L_max_fl3, w12.ctypes.data_as(C_I32P), k_fl3.ctypes.data_as(C_I32P))) > 1100
    base_bytes = int(lib.ess_get_allocated_bytes())
    expected_tbl_bytes = (N_ess + 1) * (L_max_fl3 + 1) * 4
    assert base_bytes == expected_tbl_bytes, f"Unexpected table bytes: {base_bytes} vs {expected_tbl_bytes}"

    t0 = time.perf_counter()
    L_views = [180 + s * 185 for s in range(1, 32)]
    for idx_v, Lv in enumerate(L_views):
        slot_v = idx_v + 1
        kv = int(lib.ess_init_from_sweep(slot_v, 0, Lv))
        assert kv == int(k_fl3[Lv]) and kv > 0
    t_bind31_ms = (time.perf_counter() - t0) * 1e3
    after31_bytes = int(lib.ess_get_allocated_bytes())
    assert after31_bytes == base_bytes, f"Zero-copy violation! base={base_bytes}, after31={after31_bytes}"
    assert after31_bytes <= 10 * 1024 * 1024, f"ESS RAM exceeded 10 MB cap: {after31_bytes}"

    # Free the parent sweep slot 0 while all 31 zero-copy views remain live -> refcount keeps table pinned!
    lib.ess_free(0)
    assert int(lib.ess_get_allocated_bytes()) == base_bytes, "Table freed prematurely while views alive!"
    for test_slot, test_L in [(15, L_views[14]), (31, L_views[30])]:
        kt = int(lib.ess_get_k_bits(test_slot))
        assert kt == int(k_fl3[test_L])
        b_in = rng.integers(0, 2, size=kt, dtype=np.uint8)
        a_v = np.empty(N_ess, dtype=np.uint8)
        b_out = np.empty(kt, dtype=np.uint8)
        assert lib.ess_encode(test_slot, b_in.ctypes.data_as(C_U8P), a_v.ctypes.data_as(C_U8P)) == 0
        assert lib.ess_decode(test_slot, a_v.ctypes.data_as(C_U8P), b_out.ctypes.data_as(C_U8P)) == 0
        assert np.array_equal(b_in, b_out), f"View slot {test_slot} failed after parent sweep free!"
        # Also verify bit-exact equality vs independent direct ess_init in slot 0
        assert int(lib.ess_init(0, N_ess, test_L, w12.ctypes.data_as(C_I32P))) == kt
        a_d = np.empty(N_ess, dtype=np.uint8)
        assert lib.ess_encode(0, b_in.ctypes.data_as(C_U8P), a_d.ctypes.data_as(C_U8P)) == 0
        assert np.array_equal(a_v, a_d), f"View slot {test_slot} diverged from direct ess_init!"
        lib.ess_free(0)

    for s in range(32):
        lib.ess_free(s)
    assert int(lib.ess_get_allocated_bytes()) == 0, f"Leaked ESS bytes after releasing all slots: {lib.ess_get_allocated_bytes()}"
    legacy_mb = (31 * base_bytes) / (1024 * 1024)
    print(
        f"\n  [PASS] FL3 Zero-Copy Sweep Views (32 slots, L_max={L_max_fl3}): "
        f"{after31_bytes / 1e6:.2f} MB ({after31_bytes / (1024 * 1024):.2f} MiB <= 10 MB cap) vs "
        f"{legacy_mb:.1f} MiB legacy (31.0x RAM savings) | 31 O(1) binds in {t_bind31_ms:.3f} ms | "
        f"refcount survival after ess_free(0) + 0 B leak verified!"
    )


# =============================================================================
# [2/6] 32-CW AWGN Waterfall (FER <= 1/32) & 1T/8T Decode Speed Comparison
# =============================================================================
def run_bench_2(lib: ctypes.CDLL, trials: int) -> dict:
    print("\n" + "=" * 100)
    print(f"[2/6] {trials}-CW AWGN Waterfall (FER <= 1/{trials}) & C99 1-Thread / 8-Thread Decode Speed (256M-QAM, mid=6)")
    print("=" * 100)

    N_ess = 256
    w12 = ess_weights_quadratic(12.0)
    L_max = 5600
    k_by_L = np.zeros(L_max + 1, dtype=np.int32)
    lib.ess_init_sweep(0, N_ess, L_max, w12.ctypes.data_as(C_I32P), k_by_L.ctypes.data_as(C_I32P))

    # All configs target R_2D ~ 24.7 - 25.0 b/2D (mid=6, 256M-QAM) for direct comparison with v1.1a+ Slot-3 (24.96 b/2D)
    configs = [
        {
            "name": "N=6144 R0=12/24+R1=15/16",
            "slot0": 0, "mb0": 12, "kb0": 12, "z0": 256, "wts0": [10]*2 + [6]*2 + [3]*8, "seed0": 20260612,
            "slot1": 1, "mb1": 4,  "kb1": 60, "z1": 96,  "wts1": [4]*8 + [3]*52,         "seed1": 20261516,
            "target_k_ess": 1036,  # H_ess=4.047 -> R_1D ~ 12.48 -> R_2D ~ 24.96
            "snr_grid": [76.40, 76.30, 76.20, 76.15, 76.10, 76.05, 76.00, 75.95, 75.90],
        },
        {
            "name": "N=6144 R0=11/24+R1=15/16",
            "slot0": 2, "mb0": 13, "kb0": 11, "z0": 256, "wts0": [11]*2 + [6]*1 + [3]*8, "seed0": 20260611,
            "slot1": 1, "mb1": 4,  "kb1": 60, "z1": 96,  "wts1": [4]*8 + [3]*52,         "seed1": 20261516,
            "target_k_ess": 1046,  # H_ess=4.086 -> R_1D ~ 12.48
            "snr_grid": [76.30, 76.20, 76.10, 76.05, 76.00, 75.95, 75.90, 75.85, 75.80],
        },
        {
            "name": "N=6144 R0=10/24+R1=15/16",
            "slot0": 3, "mb0": 14, "kb0": 10, "z0": 256, "wts0": [12]*2 + [6]*1 + [3]*7, "seed0": 20260610,
            "slot1": 1, "mb1": 4,  "kb1": 60, "z1": 96,  "wts1": [4]*8 + [3]*52,         "seed1": 20261516,
            "target_k_ess": 1057,  # H_ess=4.129 -> R_1D ~ 12.48
            "snr_grid": [76.25, 76.15, 76.10, 76.05, 76.00, 75.95, 75.90, 75.85, 75.80],
        },
        {
            "name": "N=9216 R0=1/2(Hub-B)+R1=23/24",
            "slot0": 8, "mb0": 16, "kb0": 16, "z0": 288, "wts0": [14]*3 + [6]*1 + [3]*12,     "seed0": 20260290,
            "slot1": 9, "mb1": 4,  "kb1": 92, "z1": 96,  "wts1": [4]*12 + [3]*80,             "seed1": 20262324,
            "target_k_ess": 1031,  # H_ess=4.027 -> R_1D ~ 12.48 -> R_2D ~ 24.96 (~14.4 KB/CW)
            "snr_grid": [76.25, 76.15, 76.05, 76.00, 75.95, 75.90, 75.85, 75.80, 75.75],
        },
        {
            "name": "N=16384 R0=1/2(WiMAX)+R1=31/32",
            "slot0": 4, "mb0": 16, "kb0": 16, "z0": 512, "wts0": [6]*5 + [3]*11,              "seed0": 20260512,
            "slot1": 5, "mb1": 4,  "kb1": 124,"z1": 128, "wts1": [4]*16 + [3]*108,            "seed1": 20263132,
            "target_k_ess": 1028,  # H_ess=4.016 -> R_1D ~ 12.48 -> R_2D ~ 24.96
            "snr_grid": [76.15, 76.05, 76.00, 75.95, 75.90, 75.85, 75.80, 75.75],
        },
        {
            "name": "N=16384 R0=1/2(Hub-A)+R1=31/32",
            "slot0": 6, "mb0": 16, "kb0": 16, "z0": 512, "wts0": [11]*3 + [6]*1 + [3]*12,     "seed0": 20260512,
            "slot1": 5, "mb1": 4,  "kb1": 124,"z1": 128, "wts1": [4]*16 + [3]*108,            "seed1": 20263132,
            "target_k_ess": 1028,
            "snr_grid": [76.05, 75.95, 75.90, 75.85, 75.80, 75.75, 75.70, 75.65],
        },
        {
            "name": "N=16384 R0=1/2(Hub-B)+R1=31/32",
            "slot0": 7, "mb0": 16, "kb0": 16, "z0": 512, "wts0": [14]*3 + [6]*1 + [3]*12,     "seed0": 20260512,
            "slot1": 5, "mb1": 4,  "kb1": 124,"z1": 128, "wts1": [4]*16 + [3]*108,            "seed1": 20263132,
            "target_k_ess": 1028,
            "snr_grid": [75.95, 75.90, 75.85, 75.80, 75.75, 75.70, 75.65, 75.60],
        },
    ]

    # Initialize ALL LDPC slots simultaneously (verifying MAX_LDPC_SLOTS >= 8 & girth >= 6!)
    inited_slots = set()
    for cfg in configs:
        for pref in ("0", "1"):
            sl = cfg[f"slot{pref}"]
            if sl in inited_slots:
                continue
            mb, kb, z = cfg[f"mb{pref}"], cfg[f"kb{pref}"], cfg[f"z{pref}"]
            H = build_qc_ira(mb, kb, z, cfg[f"wts{pref}"], cfg[f"seed{pref}"])
            c4 = count_4cycles_full(mb, kb, z, H)
            assert c4 == 0, f"4-cycle detected ({c4}) in {cfg['name']} L{pref}"
            rc = int(lib.mlc_ldpc_init(sl, mb, kb, z, H.ctypes.data_as(C_I32P)))
            assert rc == 0, f"mlc_ldpc_init failed for slot={sl}"
            inited_slots.add(sl)
    print(f"  [PASS] Initialized {len(inited_slots)} simultaneous QC-IRA LDPC slots (N=6144, N=9216 & N=16384); ALL verified 0 4-cycles (girth >= 6).")

    rows = []
    winner = None
    max_fails = max(1, trials // 32)  # FER <= 1/32

    for idx, cfg in enumerate(configs):
        N = (cfg["mb0"] + cfg["kb0"]) * cfg["z0"]
        n_blks = N // N_ess
        L_hit = int(np.searchsorted(k_by_L, cfg["target_k_ess"]))
        band = make_band_from_sweep(lib, 0, 10 + idx, L_hit, mid=6, n_blks=n_blks, N_ess=N_ess)
        codec = MlcMsdEssCodec(
            lib, cfg["slot0"], cfg["slot1"],
            cfg["mb0"], cfg["kb0"], cfg["z0"],
            cfg["mb1"], cfg["kb1"], cfg["z1"],
            [band], N_ess=N_ess,
        )
        snr_shan = shannon_snr_db_for_rate_1d(codec.r_1d)

        rng = np.random.default_rng(20260200 + cfg["slot0"])
        payloads = [rng.integers(0, 256, size=codec.payload_bytes, dtype=np.uint8) for _ in range(trials)]
        enc = codec.encode_batch(payloads)
        x_norm = enc["x_norm"]
        emp_pwr = float(np.mean(x_norm.astype(np.float64) ** 2))
        noise_unit = rng.standard_normal(size=(trials, N))

        best_res = None
        for snr_db in cfg["snr_grid"]:
            # Calibrate exact AWGN variance against actual empirical TX power (100% honest SNR!)
            s2_val = emp_pwr * (10.0 ** (-snr_db / 10.0))
            y_norm = (x_norm.astype(np.float64) + math.sqrt(s2_val) * noise_unit).astype(np.float32)
            s2_mat = np.full((trials, N), s2_val, dtype=np.float32)

            res8 = codec.decode_batch(y_norm, s2_mat, max_iter_l0=100, max_iter_l1=80, n_threads=8)
            bit_exact = sum(
                1 for c in range(trials)
                if res8["unpack_ok"][c] == 1 and np.array_equal(res8["payloads"][c], payloads[c])
            )
            l0_pass = int(np.sum(res8["st0"] > 0))
            l1_pass = int(np.sum((res8["st0"] > 0) & (res8["st1"] > 0)))
            l2e_pre = sum(
                1 for c in range(trials)
                if res8["st0"][c] > 0 and res8["st1"][c] > 0 and res8["salvage_mask"][c] != 0
            )
            l2e_post = l1_pass - bit_exact
            if trials - bit_exact <= max_fails:
                best_res = {
                    "snr_db": snr_db, "y_norm": y_norm, "s2_mat": s2_mat,
                    "bit_exact": bit_exact, "l0_pass": l0_pass, "l1_pass": l1_pass,
                    "l2e_pre": l2e_pre, "l2e_post": l2e_post, "res8": res8,
                }
            else:
                break

        assert best_res is not None, f"Waterfall did not pass top SNR for {cfg['name']}"
        # Now measure BOTH 1-thread AND 8-thread timing at the exact waterfall point & verify 100% bit-exact 1T==8T parity!
        res1 = codec.decode_batch(best_res["y_norm"], best_res["s2_mat"], max_iter_l0=100, max_iter_l1=80, n_threads=1)
        res8 = codec.decode_batch(best_res["y_norm"], best_res["s2_mat"], max_iter_l0=100, max_iter_l1=80, n_threads=8)
        assert np.array_equal(res1["st0"], res8["st0"]) and np.array_equal(res1["st1"], res8["st1"])
        assert np.array_equal(res1["b0_hat"], res8["b0_hat"]) and np.array_equal(res1["b1_hat"], res8["b1_hat"])
        assert np.array_equal(res1["payloads"], res8["payloads"]), "1T vs 8T decode parity mismatch!"

        ms_cw_1t = res1["t_phy_ms"] / trials
        ms_cw_8t = res8["t_phy_ms"] / trials
        ms_s2_cw = res8["t_stage2_ms"] / trials
        # Stage-2 ESS unpack runs cleanly per CW (1T measured; 8T scales linearly across independent CWs)
        tot_cw_1t = ms_cw_1t + ms_s2_cw
        tot_cw_8t = ms_cw_8t + ms_s2_cw / min(8, trials)

        mib_per_cw = codec.payload_bytes / (1024.0 * 1024.0)
        ms_mib_1t = ms_cw_1t / mib_per_cw
        ms_mib_8t = ms_cw_8t / mib_per_cw
        cws_5mb = math.ceil(5_242_880 / codec.payload_bytes)
        t5mb_phy_1t_s = (cws_5mb * ms_cw_1t) / 1e3
        t5mb_phy_8t_s = (cws_5mb * ms_cw_8t) / 1e3
        t5mb_tot_8t_s = (cws_5mb * tot_cw_8t) / 1e3

        gap_db = best_res["snr_db"] - snr_shan
        avg_it0 = float(np.mean(res8["st0"][res8["st0"] > 0]))
        avg_it1 = float(np.mean(res8["st1"][res8["st1"] > 0]))
        row = {
            "cfg": cfg, "codec": codec, "emp_pwr": emp_pwr,
            "r_2d": codec.r_2d, "snr_shan": snr_shan, "snr_wf": best_res["snr_db"], "gap_db": gap_db,
            "pass": best_res["bit_exact"], "l0": best_res["l0_pass"], "l1": best_res["l1_pass"],
            "l2e_pre": best_res["l2e_pre"], "l2e_post": best_res["l2e_post"],
            "it0": avg_it0, "it1": avg_it1,
            "ms_cw_1t": ms_cw_1t, "ms_cw_8t": ms_cw_8t, "ms_s2_cw": ms_s2_cw,
            "ms_mib_1t": ms_mib_1t, "ms_mib_8t": ms_mib_8t,
            "cws_5mb": cws_5mb, "t5mb_phy_1t_s": t5mb_phy_1t_s,
            "t5mb_phy_8t_s": t5mb_phy_8t_s, "t5mb_tot_8t_s": t5mb_tot_8t_s,
        }
        rows.append(row)
        if cfg["mb0"] == 16 and cfg["z0"] == 512 and (winner is None or gap_db < winner["gap_db"]):
            winner = row

    print(
        f"\n  {'Configuration':31s} | {'R_2D':6s} | {'SNR_wf':6s} | {'Gap':7s} | {'Pass':5s} | {'L2e':5s} | "
        f"{'it0/it1':9s} | {'ms/CW 1T/8T':11s} | {'ms/MiB 1T/8T':12s} | {'5.00MB 1T / 8T (tot)':20s}"
    )
    print("  " + "-" * 133)
    for r in rows:
        print(
            f"  {r['cfg']['name']:31s} | {r['r_2d']:6.2f} | {r['snr_wf']:6.2f} | {r['gap_db']:+6.2f} | "
            f"{r['pass']:2d}/{trials:<2d} | {r['l2e_pre']}/{r['l2e_post']:<3d} | "
            f"{r['it0']:4.1f}/{r['it1']:<4.1f} | {r['ms_cw_1t']:5.2f}/{r['ms_cw_8t']:<5.2f} | "
            f"{r['ms_mib_1t']:5.1f}/{r['ms_mib_8t']:<6.1f} | "
            f"{r['t5mb_phy_1t_s']:4.2f}s / {r['t5mb_phy_8t_s']:4.2f}s ({r['t5mb_tot_8t_s']:.2f}s)"
        )
    print("  " + "-" * 133)
    print(
        f"  {'v1.1a+ Slot-3 256M (ref live)':31s} | {'24.96':>6s} | {'76.25':>6s} | {'+1.25':>6s} | "
        f"{'414':>5s} | {'n/a':>5s} | {'BICM-ID':>9s} | {'22.30/  n/a':>11s} | "
        f"{'1850 /  n/a ':>12s} | {'36.9s live (414 CWs)':20s}"
    )
    assert winner is not None
    print(
        f"\n  [WINNER] {winner['cfg']['name']}: {winner['gap_db']:+.2f} dB Shannon gap @ {winner['r_2d']:.2f} b/2D "
        f"({winner['cws_5mb']} CWs for 5.00 MiB = 1 Cauchy stripe; {winner['ms_cw_8t']:.2f} ms/CW 8T -> "
        f"{winner['t5mb_phy_8t_s']:.2f}s PHY / {winner['t5mb_tot_8t_s']:.2f}s total vs 36.9s v1.1a+!)"
    )

    # 2B. Actual Full-Packet 8-Thread C99 Batch Benchmark (ZERO extrapolation: mlc_encode_cws_batch + mlc_decode_cws_full_batch)
    print("\n  --- [2B] Actual Full-Packet 8T C99 Batch Proof (in-thread L0+L1+ESS+PRBS+CRC32+Chase1+x_hat) ---")
    def _run_full_packet_test(label: str, s0: int, s1: int, n_syms: int, k0: int, k1: int,
                              target_k_ess: int, n_cws: int, snr_list: list[float],
                              t_list: list[int], max_8t_ms_at_last: float | None = None) -> None:
        n_blks = n_syms // N_ess
        L_hit = int(np.searchsorted(k_by_L, target_k_ess))
        band = make_band_from_sweep(lib, 0, 19, L_hit, mid=6, n_blks=n_blks, N_ess=N_ess)
        cw_k_info = k0 + k1 + n_blks * band["k_ess"] + n_syms * 7
        cw_bytes = cw_k_info // 8
        d_sc = np.full(n_syms, band["d_scale"], dtype=np.float32)
        bid = np.zeros(n_syms, dtype=np.uint8)
        mids = np.array([6], dtype=np.uint8)
        mbkts = np.array([band["max_bkt"]], dtype=np.uint8)
        lp = np.ascontiguousarray(band["log_prior"], dtype=np.float32)
        bes = np.array([band["ess_slot"]], dtype=np.int32)
        bnb = np.array([n_blks], dtype=np.int32)

        rng_fp = np.random.default_rng(20260299 + n_syms)
        info_in = np.zeros((n_cws, cw_k_info), dtype=np.uint8)
        prbs = np.empty((n_cws, cw_bytes), dtype=np.uint8)
        crc_mask = np.ones(n_cws, dtype=np.uint8)
        for ci in range(n_cws):
            pl = rng_fp.integers(0, 256, size=cw_bytes - 4, dtype=np.uint8).tobytes()
            raw = pl + struct.pack(">I", zlib.crc32(pl) & 0xFFFFFFFF)
            m = np.random.default_rng(0x534D2026 ^ ci).integers(0, 256, size=cw_bytes, dtype=np.uint8)
            prbs[ci] = m
            scr = np.frombuffer(raw, dtype=np.uint8) ^ m
            info_in[ci, : cw_bytes * 8] = np.unpackbits(scr)

        x_1t = np.empty((n_cws, n_syms), dtype=np.float32)
        x_8t = np.empty((n_cws, n_syms), dtype=np.float32)
        t0 = time.perf_counter()
        rc_e1 = int(lib.mlc_encode_cws_batch(
            s0, s1, n_cws, n_syms, N_ess, 1,
            d_sc.ctypes.data_as(C_F32P), bid.ctypes.data_as(C_U8P), mids.ctypes.data_as(C_U8P),
            bes.ctypes.data_as(C_I32P), bnb.ctypes.data_as(C_I32P), cw_k_info,
            info_in.ctypes.data_as(C_U8P), 1, x_1t.ctypes.data_as(C_F32P),
        ))
        t_enc_1t = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        rc_e8 = int(lib.mlc_encode_cws_batch(
            s0, s1, n_cws, n_syms, N_ess, 1,
            d_sc.ctypes.data_as(C_F32P), bid.ctypes.data_as(C_U8P), mids.ctypes.data_as(C_U8P),
            bes.ctypes.data_as(C_I32P), bnb.ctypes.data_as(C_I32P), cw_k_info,
            info_in.ctypes.data_as(C_U8P), 8, x_8t.ctypes.data_as(C_F32P),
        ))
        t_enc_8t = (time.perf_counter() - t0) * 1e3
        assert rc_e1 == n_cws and rc_e8 == n_cws and np.array_equal(x_1t, x_8t), "Encode 1T!=8T mismatch!"

        emp_pwr = float(np.mean(x_8t.astype(np.float64) ** 2))
        net_mb = ((cw_bytes - 4) * n_cws) / 1e6
        r_2d = 2.0 * ((cw_bytes - 4) * 8) / float(n_syms)
        print(f"  {label}: {n_cws} CWs, {cw_bytes} B/CW ({net_mb:.2f} MB net, R_2D={r_2d:.3f}) | enc 1T={t_enc_1t:.2f} ms, 8T={t_enc_8t:.2f} ms")

        noise = rng_fp.standard_normal(size=(n_cws, n_syms))
        last_8t_ms = 9999.0
        for snr_db in snr_list:
            s2 = emp_pwr * (10.0 ** (-snr_db / 10.0))
            y = np.ascontiguousarray((x_8t.astype(np.float64) + math.sqrt(s2) * noise).astype(np.float32))
            s2m = np.full((n_cws, n_syms), s2, dtype=np.float32)
            ref = None
            parts = []
            for nt in t_list:
                io = np.zeros_like(info_in)
                xh = np.empty_like(x_8t)
                st0 = np.empty(n_cws, dtype=np.int32)
                st1 = np.empty(n_cws, dtype=np.int32)
                ee = np.empty(n_cws, dtype=np.int32)
                cm = np.empty(n_cws, dtype=np.int32)
                co = np.empty(n_cws, dtype=np.int32)
                t0 = time.perf_counter()
                ok = int(lib.mlc_decode_cws_full_batch(
                    s0, s1, n_cws, n_syms, N_ess, 1, None,
                    y.ctypes.data_as(C_F32P), s2m.ctypes.data_as(C_F32P),
                    d_sc.ctypes.data_as(C_F32P), bid.ctypes.data_as(C_U8P), mids.ctypes.data_as(C_U8P), mbkts.ctypes.data_as(C_U8P),
                    lp.ctypes.data_as(C_F32P), bes.ctypes.data_as(C_I32P), bnb.ctypes.data_as(C_I32P),
                    cw_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.85),
                    1, crc_mask.ctypes.data_as(C_U8P), prbs.ctypes.data_as(C_U8P), nt,
                    io.ctypes.data_as(C_U8P), xh.ctypes.data_as(C_F32P),
                    st0.ctypes.data_as(C_I32P), st1.ctypes.data_as(C_I32P),
                    ee.ctypes.data_as(C_I32P), cm.ctypes.data_as(C_I32P), co.ctypes.data_as(C_I32P),
                ))
                dt_ms = (time.perf_counter() - t0) * 1e3
                if ref is None:
                    ref = (io.copy(), xh.copy(), st0.copy(), st1.copy(), ee.copy(), cm.copy(), co.copy())
                else:
                    assert np.array_equal(io, ref[0]) and np.array_equal(xh, ref[1])
                    assert np.array_equal(st0, ref[2]) and np.array_equal(st1, ref[3])
                    assert np.array_equal(ee, ref[4]) and np.array_equal(cm, ref[5]) and np.array_equal(co, ref[6])
                ex = sum(1 for c in range(n_cws) if co[c] == 1 and np.array_equal(io[c, : cw_bytes * 8], info_in[c, : cw_bytes * 8]))
                assert ok == n_cws and ex == n_cws, f"{label} @ {snr_db} dB failed: ok={ok}, ex={ex}"
                assert np.allclose(xh, x_8t, atol=1e-6), "x_hat_out mismatch vs exact TX x!"
                parts.append(f"{nt}T={dt_ms:.2f}ms({dt_ms/n_cws:.3f}/CW)")
                if nt == 8:
                    last_8t_ms = dt_ms
            print(f"    @ {snr_db:.2f} dB (it={ref[2].mean():.1f}/{ref[3].mean():.1f}): " + " | ".join(parts) + f" [1T==8T exact {n_cws}/{n_cws}]")

        if max_8t_ms_at_last is not None:
            assert last_8t_ms < max_8t_ms_at_last, f"8T full decode {last_8t_ms:.2f} ms >= {max_8t_ms_at_last} ms!"

        # Verify skip_mask freezing (freeze all but 2 CWs) leaves frozen slots untouched!
        skip_m = np.ones(n_cws, dtype=np.uint8)
        skip_m[0] = 0
        skip_m[n_cws - 1] = 0
        io_f = np.full_like(info_in, 7)
        xh_f = np.full_like(x_8t, -999.0)
        st0_f = np.full(n_cws, 777, dtype=np.int32)
        st1_f = np.full(n_cws, 777, dtype=np.int32)
        ee_f = np.full(n_cws, 777, dtype=np.int32)
        cm_f = np.full(n_cws, 777, dtype=np.int32)
        co_f = np.full(n_cws, 777, dtype=np.int32)
        t0 = time.perf_counter()
        ok_f = int(lib.mlc_decode_cws_full_batch(
            s0, s1, n_cws, n_syms, N_ess, 1, skip_m.ctypes.data_as(C_U8P),
            y.ctypes.data_as(C_F32P), s2m.ctypes.data_as(C_F32P),
            d_sc.ctypes.data_as(C_F32P), bid.ctypes.data_as(C_U8P), mids.ctypes.data_as(C_U8P), mbkts.ctypes.data_as(C_U8P),
            lp.ctypes.data_as(C_F32P), bes.ctypes.data_as(C_I32P), bnb.ctypes.data_as(C_I32P),
            cw_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.85),
            1, crc_mask.ctypes.data_as(C_U8P), prbs.ctypes.data_as(C_U8P), 8,
            io_f.ctypes.data_as(C_U8P), xh_f.ctypes.data_as(C_F32P),
            st0_f.ctypes.data_as(C_I32P), st1_f.ctypes.data_as(C_I32P),
            ee_f.ctypes.data_as(C_I32P), cm_f.ctypes.data_as(C_I32P), co_f.ctypes.data_as(C_I32P),
        ))
        dt_frz = (time.perf_counter() - t0) * 1e3
        assert ok_f == 2 and co_f[0] == 1 and co_f[n_cws - 1] == 1
        assert np.all(st0_f[1 : n_cws - 1] == 777) and np.all(io_f[1 : n_cws - 1] == 7) and np.all(xh_f[1 : n_cws - 1] == -999.0)
        print(f"    [PASS] skip_mask freezing ({n_cws-2}/{n_cws} frozen, 2 active): {dt_frz:.2f} ms (frozen buffers untouched)")

    _run_full_packet_test("Long-Burst 5.00 MB (M_CW=16384)", 7, 5, 16384, 8192, 15872, 1028, 196, [76.25, 76.75], [1, 8, 12], max_8t_ms_at_last=95.0)
    _run_full_packet_test("Short-Burst 196 KB (M_CW=9216, 14+1)", 8, 9, 9216, 4608, 8832, 1031, 15, [76.20, 76.75], [1, 8], max_8t_ms_at_last=10.0)

    return winner


# =============================================================================
# [3/6] Unified-sigma_int Multi-Band Heterogeneous Decoding (Adaptive mid=2..7)
# =============================================================================
def design_heterogeneous_bands(
    lib: ctypes.CDLL,
    sweep_slot: int,
    k_by_L: np.ndarray,
    snrs_db: list[float],
    blks_per_band: list[int],
    sigma_int_target: float,
    base_ess_slot: int = 16,
    N_ess: int = 256,
    forced_mids: list[int | None] | None = None,
) -> list[dict]:
    """Select optimal (mid in 2..7, L_ess) per band so every band hits unified sigma_int_target."""
    L_max = len(k_by_L) - 1
    e_unit = (np.arange(32, dtype=np.float64) + 0.5) ** 2 + 1.0 / 12.0

    grid_L = np.unique(np.concatenate([np.arange(1, min(200, L_max + 1)), np.linspace(1, L_max, 256, dtype=np.int32)]))
    grid_Ebkt = np.empty(len(grid_L), dtype=np.float64)
    p_tmp = np.zeros(32, dtype=np.float64)
    for i, Lv in enumerate(grid_L):
        lib.ess_get_marginal_from_sweep(sweep_slot, int(Lv), p_tmp.ctypes.data_as(C_F64P))
        grid_Ebkt[i] = float(np.sum(p_tmp * e_unit))

    bands = []
    for bi, (snr_db, n_blks) in enumerate(zip(snrs_db, blks_per_band)):
        snr_lin = 10.0 ** (snr_db / 10.0)
        e_int_target = (sigma_int_target ** 2) * snr_lin
        m_override = forced_mids[bi] if (forced_mids is not None and bi < len(forced_mids)) else None
        mid_cands = [m_override] if m_override is not None else list(range(2, 8))

        best_choice = None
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
                lib.ess_get_marginal_from_sweep(sweep_slot, mL, p_tmp.ctypes.data_as(C_F64P))
                if float(np.sum(p_tmp * e_unit)) <= e_bkt_req:
                    lo = mL
                else:
                    hi = mL - 1
            L_cand = lo
            k_ess = int(k_by_L[L_cand])
            h_ess = k_ess / float(N_ess)
            r_upper = float(mid) + h_ess
            if best_choice is None or r_upper > best_choice[0] + 1e-6:
                best_choice = (r_upper, mid, L_cand)

        assert best_choice is not None, f"Could not place band SNR={snr_db} dB in {mid_cands}"
        _, mid_sel, L_sel = best_choice
        b = make_band_from_sweep(lib, sweep_slot, base_ess_slot + bi, L_sel, mid=mid_sel, n_blks=n_blks, N_ess=N_ess)
        b["snr_db"] = snr_db
        b["sigma_int"] = math.sqrt(b["mean_e2"] / snr_lin)
        bands.append(b)
    return bands


def run_bench_3(lib: ctypes.CDLL, winner: dict, trials: int) -> None:
    print("\n" + "=" * 100)
    print(f"[3/6] Unified-sigma_int Multi-Band Heterogeneous Decoding (Adaptive mid=2..7, ONE LDPC Pair, {trials} CWs)")
    print("=" * 100)

    N_ess = 256
    w12 = ess_weights_quadratic(12.0)
    L_max = 6000
    k_by_L = np.zeros(L_max + 1, dtype=np.int32)
    lib.ess_init_sweep(0, N_ess, L_max, w12.ctypes.data_as(C_I32P), k_by_L.ctypes.data_as(C_I32P))

    cfg = winner["cfg"]
    sigma_int_target = 0.646

    scenarios = [
        (
            "A. Live M1+ Flat 75.5-77.8 dB (PreEQ -11.5)",
            [75.5, 76.2, 76.8, 77.3, 77.8, 76.6],
            [10, 12, 12, 12, 10, 8],
            None,
        ),
        (
            "B1. Live M1+ Non-Periodic [71.8..53.5 dB] (Slice 5 mid=4 explicit)",
            [71.8, 75.9, 75.0, 71.8, 69.4, 53.5],
            [8, 14, 14, 12, 10, 6],
            [None, None, None, None, None, 4],
        ),
        (
            "B2. Live M1+ Non-Periodic [71.8..53.5 dB] (Auto-optimal mid=2..6)",
            [71.8, 75.9, 75.0, 71.8, 69.4, 53.5],
            [8, 14, 14, 12, 10, 6],
            None,
        ),
        (
            "C. Future 192 kHz Balanced [86..36 dB] (1G-QAM mid=7 -> 1M-QAM mid=2)",
            [86.0, 84.0, 76.0, 62.0, 48.0, 36.0],
            [12, 12, 12, 10, 10, 8],
            None,
        ),
    ]

    for sc_idx, (title, snrs_db, blks, forced_mids) in enumerate(scenarios):
        print(f"\n  --- {title} ---")
        bands = design_heterogeneous_bands(
            lib, 0, k_by_L, snrs_db, blks, sigma_int_target=sigma_int_target,
            base_ess_slot=16, N_ess=N_ess, forced_mids=forced_mids,
        )
        codec = MlcMsdEssCodec(
            lib, cfg["slot0"], cfg["slot1"],
            cfg["mb0"], cfg["kb0"], cfg["z0"],
            cfg["mb1"], cfg["kb1"], cfg["z1"],
            bands, N_ess=N_ess,
        )

        if sc_idx == 1:
            assert bands[5]["mid"] == 4, f"Expected Slice 5 mid=4, got {bands[5]['mid']}"
            assert bands[5]["h_ess"] >= 2.0 and bands[5]["p"][0] < 0.45, "Slice 5 slammed into bucket 0!"
        if sc_idx == 2:
            assert bands[5]["mid"] <= 4 and bands[5]["h_ess"] >= 3.0 and bands[5]["p"][0] < 0.25
        if sc_idx == 3:
            assert bands[0]["mid"] == 7 and bands[5]["mid"] == 2, (
                f"Expected 1G-QAM (mid=7) .. 1M-QAM (mid=2), got {[b['mid'] for b in bands]}"
            )

        rng = np.random.default_rng(20260300 + sc_idx)
        payloads = [rng.integers(0, 256, size=codec.payload_bytes, dtype=np.uint8) for _ in range(trials)]
        enc = codec.encode_batch(payloads)
        x_norm = enc["x_norm"]

        # Exact per-band AWGN noise matching each band's empirical TX power & SNR
        s2_vec = np.empty(codec.n_syms, dtype=np.float64)
        for bi, b in enumerate(bands):
            mask = (codec.band_id == bi)
            emp_p = float(np.mean(x_norm[:, mask].astype(np.float64) ** 2))
            s2_vec[mask] = emp_p * (10.0 ** (-b["snr_db"] / 10.0))

        y_norm = (x_norm.astype(np.float64) + rng.standard_normal(size=x_norm.shape) * np.sqrt(s2_vec)[None, :]).astype(np.float32)
        s2_mat = np.broadcast_to(s2_vec.astype(np.float32)[None, :], x_norm.shape).copy()

        res = codec.decode_batch(y_norm, s2_mat, max_iter_l0=100, max_iter_l1=80, n_threads=8)
        bit_exact = sum(
            1 for c in range(trials)
            if res["unpack_ok"][c] == 1 and np.array_equal(res["payloads"][c], payloads[c])
        )
        l2e_pre = sum(1 for c in range(trials) if res["st0"][c] > 0 and res["st1"][c] > 0 and res["salvage_mask"][c] != 0)
        l2e_post = int(np.sum((res["st0"] > 0) & (res["st1"] > 0))) - bit_exact

        weights = [nb / float(codec.n_blks) for nb in blks]
        cap_2d = sum(w * math.log2(1.0 + 10.0 ** (s / 10.0)) for w, s in zip(weights, snrs_db))
        gap_mb_db = multiband_shannon_gap_db(snrs_db, weights, codec.r_1d)
        avg_it0 = float(np.mean(res["st0"][res["st0"] > 0])) if np.any(res["st0"] > 0) else 100.0
        avg_it1 = float(np.mean(res["st1"][res["st1"] > 0])) if np.any(res["st1"] > 0) else 80.0

        print("  Band |  SNR_dB | mid |   QAM   |  L_ess |  H_ess | max_bkt | p(bkt=0) | sigma_int | R_1D_band")
        print("  " + "-" * 94)
        r_coded = (cfg["kb0"] / float(cfg["kb0"] + cfg["mb0"])) + (cfg["kb1"] / float(cfg["kb1"] + cfg["mb1"]))
        for bi, b in enumerate(bands):
            qam_m = 1 << (2 * (b["mid"] + 8) - 20)
            qam_str = f"{qam_m}M-QAM" if qam_m < 1024 else f"{qam_m // 1024}G-QAM"
            r_1d_b = r_coded + b["mid"] + 1.0 + b["h_ess"]
            print(
                f"   B{bi}  | {b['snr_db']:7.1f} |  {b['mid']}  | {qam_str:7s} | {b['L']:6d} | "
                f"{b['h_ess']:6.3f} | {b['max_bkt']:7d} | {b['p'][0]:8.4f} | {b['sigma_int']:9.4f} | {r_1d_b:9.3f}"
            )
        print(
            f"  [RESULT] Pass={bit_exact}/{trials} (L2e pre/post={l2e_pre}/{l2e_post}, it0/it1={avg_it0:.1f}/{avg_it1:.1f}, "
            f"{res['t_phy_ms']/trials:.2f} ms/CW 8T) | R_2D={codec.r_2d:.2f} b/2D vs C_2D={cap_2d:.2f} b/2D "
            f"({100.0*codec.r_2d/cap_2d:.2f}% Shan, gap={gap_mb_db:+.2f} dB)"
        )
        assert bit_exact >= trials - max(1, trials // 32), f"Multi-band scenario {title} failed ({bit_exact}/{trials})"


# =============================================================================
# [4/6] Stage-2 Chase-1 Salvage (<100 us/CW) & Out-of-Band Clamping Proof
# =============================================================================
def run_bench_4(lib: ctypes.CDLL, winner: dict, trials: int) -> None:
    print("\n" + "=" * 100)
    print(f"[4/6] Stage-2 Chase-1 Margin Salvage (<100 us/CW) & Out-of-Band Impulse Clamping Proof ({trials} CWs)")
    print("=" * 100)

    # Verify C99 slicing-by-8 CRC-32 matches Python zlib.crc32 bit-for-bit
    rng = np.random.default_rng(202604)
    for nlen in [1, 3, 4, 7, 8, 15, 257, 25600]:
        buf = rng.integers(0, 256, size=nlen, dtype=np.uint8)
        c_crc = int(lib.mlc_crc32(buf.ctypes.data_as(C_U8P), nlen))
        p_crc = zlib.crc32(buf.tobytes()) & 0xFFFFFFFF
        assert c_crc == p_crc, f"CRC-32 mismatch at len={nlen}: {c_crc:#x} != {p_crc:#x}"
    print("  [PASS] C99 slicing-by-8 mlc_crc32 matches Python zlib.crc32 bit-for-bit across all lengths.")

    N_ess = 256
    w12 = ess_weights_quadratic(12.0)
    L_max = 5600
    k_by_L = np.zeros(L_max + 1, dtype=np.int32)
    lib.ess_init_sweep(0, N_ess, L_max, w12.ctypes.data_as(C_I32P), k_by_L.ctypes.data_as(C_I32P))

    cfg = winner["cfg"]
    N = (cfg["mb0"] + cfg["kb0"]) * cfg["z0"]
    L_hit = int(np.searchsorted(k_by_L, 1028))
    band = make_band_from_sweep(lib, 0, 25, L_hit, mid=6, n_blks=N // N_ess, N_ess=N_ess)
    codec = MlcMsdEssCodec(
        lib, cfg["slot0"], cfg["slot1"],
        cfg["mb0"], cfg["kb0"], cfg["z0"],
        cfg["mb1"], cfg["kb1"], cfg["z1"],
        [band], N_ess=N_ess,
    )

    payloads = [rng.integers(0, 256, size=codec.payload_bytes, dtype=np.uint8) for _ in range(trials)]
    enc = codec.encode_batch(payloads)
    x_norm = enc["x_norm"]
    d_sc = float(band["d_scale"])
    # Clean operating margin (sigma_int = 0.55 -> L0/L1 converge in 1-4 iters, zero natural Stage-2 slips)
    sigma_clean = 0.55 * d_sc
    s2_mat = np.full((trials, N), sigma_clean ** 2, dtype=np.float32)

    total_bytes = codec.payload_bytes + 4
    bits_buf = np.zeros(total_bytes * 8 + 16, dtype=np.uint8)
    bytes_buf = np.zeros(total_bytes, dtype=np.uint8)
    blk_off = np.zeros(codec.n_blks + 1, dtype=np.int32)
    blk_err = np.zeros(codec.n_blks, dtype=np.int32)

    for n_slips in (1, 2):
        y_inj = x_norm.astype(np.float64) + rng.normal(0.0, sigma_clean, size=(trials, N))
        for c in range(trials):
            # Pick n_slips distinct symbols well away from band boundary so +1/-1 slip stays in-band
            chosen = []
            while len(chosen) < n_slips:
                s = int(rng.integers(0, N))
                if s not in chosen and 2 <= int(enc["ess_amp"][c, s]) <= band["max_bkt"] - 2:
                    chosen.append(s)
            for s in chosen:
                # Inject deterministic Stage-2 boundary slip: exact integer offset +-4.10..4.28
                # (crosses midpoint 4.0 by 0.10..0.28 -> qu slips by +-1 with tiny margin 0.01..0.035)
                direction = 1.0 if rng.random() < 0.5 else -1.0
                slip_int = direction * float(rng.uniform(4.10, 4.28))
                y_inj[c, s] = (float(enc["a_int"][c, s]) + slip_int) * d_sc

        y_f32 = np.ascontiguousarray(y_inj.astype(np.float32))
        b0_hat = np.empty((trials, N), dtype=np.uint8)
        b1_hat = np.empty((trials, N), dtype=np.uint8)
        ea_hat = np.empty((trials, N), dtype=np.uint8)
        mv_hat = np.empty((trials, N), dtype=np.uint8)
        sg_hat = np.empty((trials, N), dtype=np.uint8)
        qu_hat = np.empty((trials, N), dtype=np.int32)
        st0 = np.empty(trials, dtype=np.int32)
        st1 = np.empty(trials, dtype=np.int32)
        ci = np.empty((trials, 2), dtype=np.int32)
        ca = np.empty((trials, 2), dtype=np.int32)
        cm = np.empty((trials, 2), dtype=np.float32)

        passed_phy = int(lib.mlc_decode_cw_batch(
            codec.slot_l0, codec.slot_l1, trials, N,
            y_f32.ctypes.data_as(C_F32P), s2_mat.ctypes.data_as(C_F32P),
            codec.d_scale.ctypes.data_as(C_F32P), codec.band_id.ctypes.data_as(C_U8P),
            codec.mid_bits_band.ctypes.data_as(C_U8P), codec.max_bkt_band.ctypes.data_as(C_U8P),
            codec.log_prior_bands.ctypes.data_as(C_F32P),
            100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80), 8,
            b0_hat.ctypes.data_as(C_U8P), b1_hat.ctypes.data_as(C_U8P),
            ea_hat.ctypes.data_as(C_U8P), mv_hat.ctypes.data_as(C_U8P), sg_hat.ctypes.data_as(C_U8P),
            qu_hat.ctypes.data_as(C_I32P), st0.ctypes.data_as(C_I32P), st1.ctypes.data_as(C_I32P),
            ci.ctypes.data_as(C_I32P), ca.ctypes.data_as(C_I32P), cm.ctypes.data_as(C_F32P),
        ))
        assert passed_phy == trials, f"Expected all {trials} CWs to pass L0+L1, got {passed_phy}"

        raw_fail = 0
        recovered = 0
        chase_us_list = []
        masks_seen = []
        for c in range(trials):
            rc_raw = int(lib.mlc_unpack_cw_no_chase(
                b0_hat[c].ctypes.data_as(C_U8P), codec.k0,
                b1_hat[c].ctypes.data_as(C_U8P), codec.k1,
                ea_hat[c].ctypes.data_as(C_U8P), mv_hat[c].ctypes.data_as(C_U8P), sg_hat[c].ctypes.data_as(C_U8P),
                codec.band_id.ctypes.data_as(C_U8P), codec.mid_bits_band.ctypes.data_as(C_U8P),
                N, N_ess, codec.ess_slot_of_blk.ctypes.data_as(C_I32P),
                bits_buf.ctypes.data_as(C_U8P), bytes_buf.ctypes.data_as(C_U8P),
                blk_off.ctypes.data_as(C_I32P), blk_err.ctypes.data_as(C_I32P),
                codec.payload_bytes,
            ))
            assert rc_raw == -1, f"Injected {n_slips}-symbol slip unexpectedly passed raw CRC!"
            raw_fail += 1

            ts = time.perf_counter()
            mask = int(lib.mlc_chase1_salvage_only(
                qu_hat[c].ctypes.data_as(C_I32P),
                ea_hat[c].ctypes.data_as(C_U8P), mv_hat[c].ctypes.data_as(C_U8P), sg_hat[c].ctypes.data_as(C_U8P),
                codec.band_id.ctypes.data_as(C_U8P), codec.mid_bits_band.ctypes.data_as(C_U8P),
                N, N_ess, codec.ess_slot_of_blk.ctypes.data_as(C_I32P),
                ci[c].ctypes.data_as(C_I32P), ca[c].ctypes.data_as(C_I32P),
                bits_buf.ctypes.data_as(C_U8P), bytes_buf.ctypes.data_as(C_U8P),
                blk_off.ctypes.data_as(C_I32P), blk_err.ctypes.data_as(C_I32P),
                codec.payload_bytes,
            ))
            chase_us = (time.perf_counter() - ts) * 1e6
            chase_us_list.append(chase_us)
            masks_seen.append(mask)
            if mask > 0 and np.array_equal(bytes_buf[: codec.payload_bytes], payloads[c]):
                recovered += 1

        med_us = float(np.median(chase_us_list))
        p95_us = float(np.percentile(chase_us_list, 95))
        max_us = float(np.max(chase_us_list))
        print(
            f"  [PASS] {n_slips}-Symbol Stage-2 Impulse: raw_CRC_fail={raw_fail}/{trials} -> "
            f"Chase-1 bit-exact recovery={recovered}/{trials} (100%) | "
            f"median={med_us:.1f} us/CW, p95={p95_us:.1f} us/CW, max={max_us:.1f} us/CW (<100 us!)"
        )
        assert recovered == trials
        assert med_us < 100.0, f"Chase-1 median {med_us:.1f} us >= 100 us"
        if n_slips == 2:
            assert all(m == 3 for m in masks_seen), f"Expected mask=3 for 2-slip, got {set(masks_seen)}"

    # 4C. Out-of-Band Impulse Clamping + NaN/Inf Safety (tight L=15 -> max_bkt=13 < 31, mid=4)
    L_tight = 15  # w12[13]=15, w12[14]=18 -> exact max_bkt=13 < 31
    k_tight = int(lib.ess_init_from_sweep(26, 0, L_tight))
    max_bkt_tight = int(lib.ess_get_max_bkt(26))
    assert max_bkt_tight < 31, f"Expected max_bkt < 31 for L={L_tight}, got {max_bkt_tight}"
    y_wild = np.array(
        [1e5, -1e5, 50.0, -50.0, float("nan"), float("inf"), float("-inf"), 0.0] * 32,
        dtype=np.float32,
    )
    d_wild = np.full(256, 1.0 / 256.0, dtype=np.float32)
    bid_wild = np.zeros(256, dtype=np.uint8)
    mid_wild = np.array([4], dtype=np.uint8)
    mbkt_wild = np.array([max_bkt_tight], dtype=np.uint8)
    b0_w = np.zeros(256, dtype=np.uint8)
    b1_w = np.zeros(256, dtype=np.uint8)
    ea_w = np.empty(256, dtype=np.uint8)
    mv_w = np.empty(256, dtype=np.uint8)
    sg_w = np.empty(256, dtype=np.uint8)
    qu_w = np.empty(256, dtype=np.int32)
    ci_w = np.empty(2, dtype=np.int32)
    ca_w = np.empty(2, dtype=np.int32)
    cm_w = np.empty(2, dtype=np.float32)

    lib.mlc_slice_upper(
        y_wild.ctypes.data_as(C_F32P), d_wild.ctypes.data_as(C_F32P),
        bid_wild.ctypes.data_as(C_U8P), mid_wild.ctypes.data_as(C_U8P),
        mbkt_wild.ctypes.data_as(C_U8P), b0_w.ctypes.data_as(C_U8P), b1_w.ctypes.data_as(C_U8P),
        256, ea_w.ctypes.data_as(C_U8P), mv_w.ctypes.data_as(C_U8P), sg_w.ctypes.data_as(C_U8P),
        qu_w.ctypes.data_as(C_I32P), ci_w.ctypes.data_as(C_I32P), ca_w.ctypes.data_as(C_I32P), cm_w.ctypes.data_as(C_F32P),
    )
    assert int(ea_w.max()) <= max_bkt_tight, f"Clamping failed: max ess_amp={ea_w.max()} > {max_bkt_tight}"
    out_bits = np.empty(k_tight, dtype=np.uint8)
    rc_wild = int(lib.ess_decode(26, ea_w.ctypes.data_as(C_U8P), out_bits.ctypes.data_as(C_U8P)))
    assert rc_wild in (0, -1, -2), f"Unexpected ess_decode return {rc_wild}"
    # Also test deliberate out-of-range symbol (32, 255) directly into ess_decode -> clean -1, zero crash
    ea_bad = np.full(256, 255, dtype=np.uint8)
    assert int(lib.ess_decode(26, ea_bad.ctypes.data_as(C_U8P), out_bits.ctypes.data_as(C_U8P))) == -1
    print(
        f"  [PASS] Out-of-Band Impulse Clamping (mid=4, max_bkt={max_bkt_tight}): "
        f"+-1e5/NaN/Inf clamped to max(ess_amp)={int(ea_w.max())} <= {max_bkt_tight}; ess_decode returned {rc_wild} cleanly (0 crashes)."
    )

    # 4D. In-thread mlc_decode_cws_full_batch Chase-1 (1-slip, 2-slip, AND 3-slip failed rollback + hard_slice x_hat!)
    cw_k_info = codec.k0 + codec.k1 + codec.n_blks * band["k_ess"] + N * 7
    cw_bytes = cw_k_info // 8
    info_in = np.zeros((4, cw_k_info), dtype=np.uint8)
    prbs = np.empty((4, cw_bytes), dtype=np.uint8)
    crc_mask = np.ones(4, dtype=np.uint8)
    for ci_i in range(4):
        pl = rng.integers(0, 256, size=cw_bytes - 4, dtype=np.uint8).tobytes()
        raw = pl + struct.pack(">I", zlib.crc32(pl) & 0xFFFFFFFF)
        m = np.random.default_rng(0x534D2026 ^ ci_i).integers(0, 256, size=cw_bytes, dtype=np.uint8)
        prbs[ci_i] = m
        info_in[ci_i, : cw_bytes * 8] = np.unpackbits(np.frombuffer(raw, dtype=np.uint8) ^ m)
    x_4 = np.empty((4, N), dtype=np.float32)
    bes = np.array([band["ess_slot"]], dtype=np.int32)
    bnb = np.array([codec.n_blks], dtype=np.int32)
    assert lib.mlc_encode_cws_batch(
        codec.slot_l0, codec.slot_l1, 4, N, N_ess, 1,
        codec.d_scale.ctypes.data_as(C_F32P), codec.band_id.ctypes.data_as(C_U8P), codec.mid_bits_band.ctypes.data_as(C_U8P),
        bes.ctypes.data_as(C_I32P), bnb.ctypes.data_as(C_I32P), cw_k_info,
        info_in.ctypes.data_as(C_U8P), 4, x_4.ctypes.data_as(C_F32P),
    ) == 4
    y_4 = x_4.astype(np.float64) + rng.normal(0.0, sigma_clean, size=(4, N))
    # CW 0: clean; CW 1: 1-slip; CW 2: 2-slip; CW 3: 3-slip (unrecoverable -> must fail CRC & cleanly roll back!)
    for ci_i, n_inj in [(1, 1), (2, 2), (3, 3)]:
        for k_j in range(n_inj):
            s = 300 + k_j * 1024
            a_i = int(round(float(x_4[ci_i, s]) / d_sc))
            y_4[ci_i, s] = (a_i + (4.18 if a_i < 0 else -4.18)) * d_sc
    y_4f = np.ascontiguousarray(y_4.astype(np.float32))
    s2_4 = np.full((4, N), sigma_clean ** 2, dtype=np.float32)
    io_4 = np.zeros_like(info_in)
    xh_4 = np.empty_like(x_4)
    st0_4 = np.empty(4, dtype=np.int32); st1_4 = np.empty(4, dtype=np.int32)
    ee_4 = np.empty(4, dtype=np.int32); cm_4 = np.empty(4, dtype=np.int32); co_4 = np.empty(4, dtype=np.int32)
    ok_4 = int(lib.mlc_decode_cws_full_batch(
        codec.slot_l0, codec.slot_l1, 4, N, N_ess, 1, None,
        y_4f.ctypes.data_as(C_F32P), s2_4.ctypes.data_as(C_F32P),
        codec.d_scale.ctypes.data_as(C_F32P), codec.band_id.ctypes.data_as(C_U8P),
        codec.mid_bits_band.ctypes.data_as(C_U8P), codec.max_bkt_band.ctypes.data_as(C_U8P),
        codec.log_prior_bands.ctypes.data_as(C_F32P), bes.ctypes.data_as(C_I32P), bnb.ctypes.data_as(C_I32P),
        cw_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        1, crc_mask.ctypes.data_as(C_U8P), prbs.ctypes.data_as(C_U8P), 4,
        io_4.ctypes.data_as(C_U8P), xh_4.ctypes.data_as(C_F32P),
        st0_4.ctypes.data_as(C_I32P), st1_4.ctypes.data_as(C_I32P),
        ee_4.ctypes.data_as(C_I32P), cm_4.ctypes.data_as(C_I32P), co_4.ctypes.data_as(C_I32P),
    ))
    assert ok_4 == 3 and cm_4[0] == 0 and cm_4[1] in (1, 2) and cm_4[2] == 3 and cm_4[3] == -1
    assert co_4[0] == 1 and co_4[1] == 1 and co_4[2] == 1 and co_4[3] == 0
    for ci_i in (0, 1, 2):
        assert np.array_equal(io_4[ci_i, : cw_bytes * 8], info_in[ci_i, : cw_bytes * 8])
        assert np.allclose(xh_4[ci_i], x_4[ci_i], atol=1e-6)
    # Verify CW 3 failed Chase-1 produced exact mlc_hard_slice fallback in x_hat_out and clean rollback vs crc_mode=0
    xh_ref3 = np.empty(N, dtype=np.float32)
    lib.mlc_hard_slice(
        y_4f[3].ctypes.data_as(C_F32P), codec.d_scale.ctypes.data_as(C_F32P),
        codec.band_id.ctypes.data_as(C_U8P), codec.mid_bits_band.ctypes.data_as(C_U8P),
        codec.max_bkt_band.ctypes.data_as(C_U8P), N, xh_ref3.ctypes.data_as(C_F32P),
    )
    assert np.array_equal(xh_4[3], xh_ref3), "Failed Chase-1 x_hat fallback mismatch!"
    io_nc = np.zeros((1, cw_k_info), dtype=np.uint8)
    s0_nc = np.empty(1, dtype=np.int32); s1_nc = np.empty(1, dtype=np.int32)
    ee_nc = np.empty(1, dtype=np.int32); cm_nc = np.empty(1, dtype=np.int32); co_nc = np.empty(1, dtype=np.int32)
    lib.mlc_decode_cws_full_batch(
        codec.slot_l0, codec.slot_l1, 1, N, N_ess, 1, None,
        np.ascontiguousarray(y_4f[3]).ctypes.data_as(C_F32P), np.ascontiguousarray(s2_4[3]).ctypes.data_as(C_F32P),
        codec.d_scale.ctypes.data_as(C_F32P), codec.band_id.ctypes.data_as(C_U8P),
        codec.mid_bits_band.ctypes.data_as(C_U8P), codec.max_bkt_band.ctypes.data_as(C_U8P),
        codec.log_prior_bands.ctypes.data_as(C_F32P), bes.ctypes.data_as(C_I32P), bnb.ctypes.data_as(C_I32P),
        cw_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        0, None, None, 1,
        io_nc.ctypes.data_as(C_U8P), None,
        s0_nc.ctypes.data_as(C_I32P), s1_nc.ctypes.data_as(C_I32P),
        ee_nc.ctypes.data_as(C_I32P), cm_nc.ctypes.data_as(C_I32P), co_nc.ctypes.data_as(C_I32P),
    )
    assert np.array_equal(io_4[3], io_nc[0]), "Failed Chase-1 did not cleanly roll back info_bits_out!"
    print(
        f"  [PASS] In-Thread mlc_decode_cws_full_batch Chase-1 + Rollback: "
        f"clean={cm_4[0]}, 1-slip={cm_4[1]}, 2-slip={cm_4[2]}, 3-slip={cm_4[3]} (exact rollback & hard_slice x_hat verified)."
    )

    # 4E. Multi-Band mlc_decode_cws_full_batch_diag (chase_band_hist_out + chase_sym_pair_out + skip_mask)
    mb_bands = design_heterogeneous_bands(
        lib, 0, k_by_L, [76.5, 68.0, 56.0], [24, 24, 16], sigma_int_target=0.646,
        base_ess_slot=20, N_ess=N_ess, forced_mids=[6, 5, 4],
    )
    mb_codec = MlcMsdEssCodec(
        lib, cfg["slot0"], cfg["slot1"],
        cfg["mb0"], cfg["kb0"], cfg["z0"],
        cfg["mb1"], cfg["kb1"], cfg["z1"],
        mb_bands, N_ess=N_ess,
    )
    mb_k_info = mb_codec.k0 + mb_codec.k1 + sum(b["n_blks"] * b["k_ess"] for b in mb_bands) + sum(
        b["n_blks"] * N_ess * (b["mid"] + 1) for b in mb_bands
    )
    mb_bytes = mb_k_info // 8
    n_diag = 5
    mb_info = np.zeros((n_diag, mb_k_info), dtype=np.uint8)
    mb_prbs = np.empty((n_diag, mb_bytes), dtype=np.uint8)
    mb_crcm = np.ones(n_diag, dtype=np.uint8)
    for ci_i in range(n_diag):
        pl = rng.integers(0, 256, size=mb_bytes - 4, dtype=np.uint8).tobytes()
        raw = pl + struct.pack(">I", zlib.crc32(pl) & 0xFFFFFFFF)
        m = np.random.default_rng(0xD1A62026 ^ ci_i).integers(0, 256, size=mb_bytes, dtype=np.uint8)
        mb_prbs[ci_i] = m
        mb_info[ci_i, : mb_bytes * 8] = np.unpackbits(np.frombuffer(raw, dtype=np.uint8) ^ m)
    mb_bes = np.array([b["ess_slot"] for b in mb_bands], dtype=np.int32)
    mb_bnb = np.array([b["n_blks"] for b in mb_bands], dtype=np.int32)
    mb_x = np.empty((n_diag, N), dtype=np.float32)
    assert lib.mlc_encode_cws_batch(
        mb_codec.slot_l0, mb_codec.slot_l1, n_diag, N, N_ess, 3,
        mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
        mb_codec.mid_bits_band.ctypes.data_as(C_U8P),
        mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P), mb_k_info,
        mb_info.ctypes.data_as(C_U8P), 4, mb_x.ctypes.data_as(C_F32P),
    ) == n_diag
    sig_mb = 0.52 * mb_codec.d_scale.astype(np.float64)
    mb_y = mb_x.astype(np.float64) + rng.normal(0.0, 1.0, size=(n_diag, N)) * sig_mb[None, :]
    # Band boundaries: band 0 = [0, 6144), band 1 = [6144, 12288), band 2 = [12288, 16384)
    s_b0 = 1000
    s_b1 = 6144 + 1500
    s_b2a = 12288 + 800
    s_b2b = 12288 + 2000
    # CW 0: clean; CW 1: 1-slip in band 0; CW 2: 2-slip in band 1 + band 2;
    # CW 3: 3-slip fail; CW 4: 1-slip in band 2
    inject_plan = {
        1: [s_b0],
        2: [s_b1, s_b2a],
        3: [1200, 6144 + 1700, 12288 + 1100],
        4: [s_b2b],
    }
    for ci_i, syms in inject_plan.items():
        for s in syms:
            ds = float(mb_codec.d_scale[s])
            a_i = int(round(float(mb_x[ci_i, s]) / ds))
            mb_y[ci_i, s] = (a_i + (4.18 if a_i < 0 else -4.18)) * ds
    mb_yf = np.ascontiguousarray(mb_y.astype(np.float32))
    mb_s2 = np.ascontiguousarray(np.broadcast_to((sig_mb ** 2).astype(np.float32), (n_diag, N)).copy())
    mb_io = np.zeros_like(mb_info)
    mb_st0 = np.empty(n_diag, dtype=np.int32); mb_st1 = np.empty(n_diag, dtype=np.int32)
    mb_ee = np.empty(n_diag, dtype=np.int32); mb_cm = np.empty(n_diag, dtype=np.int32)
    mb_co = np.empty(n_diag, dtype=np.int32)
    mb_hist = np.full(3, 99, dtype=np.int32)
    mb_pair = np.full((n_diag, 2), 999, dtype=np.int32)

    ok_diag = int(lib.mlc_decode_cws_full_batch_diag(
        mb_codec.slot_l0, mb_codec.slot_l1, n_diag, N, N_ess, 3, None,
        mb_yf.ctypes.data_as(C_F32P), mb_s2.ctypes.data_as(C_F32P),
        mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
        mb_codec.mid_bits_band.ctypes.data_as(C_U8P), mb_codec.max_bkt_band.ctypes.data_as(C_U8P),
        mb_codec.log_prior_bands.ctypes.data_as(C_F32P), mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P),
        mb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        1, mb_crcm.ctypes.data_as(C_U8P), mb_prbs.ctypes.data_as(C_U8P), 4,
        mb_io.ctypes.data_as(C_U8P), None,
        mb_st0.ctypes.data_as(C_I32P), mb_st1.ctypes.data_as(C_I32P),
        mb_ee.ctypes.data_as(C_I32P), mb_cm.ctypes.data_as(C_I32P), mb_co.ctypes.data_as(C_I32P),
        mb_hist.ctypes.data_as(C_I32P), mb_pair.ctypes.data_as(C_I32P),
    ))
    assert ok_diag == 4, f"Expected 4/5 diag CWs pass, got {ok_diag}"
    assert list(mb_hist) == [1, 1, 2], f"Expected chase_band_hist=[1,1,2], got {list(mb_hist)}"
    assert list(mb_pair[0]) == [-1, -1] and list(mb_pair[3]) == [-1, -1]
    assert set(int(x) for x in mb_pair[1] if x >= 0) == {s_b0}
    assert set(int(x) for x in mb_pair[2] if x >= 0) == {s_b1, s_b2a}
    assert set(int(x) for x in mb_pair[4] if x >= 0) == {s_b2b}

    # Verify chase_sym_pair_out=None mode (internal tmp_pair path) + skip_mask preservation
    mb_hist_only = np.full(3, -7, dtype=np.int32)
    assert int(lib.mlc_decode_cws_full_batch_diag(
        mb_codec.slot_l0, mb_codec.slot_l1, n_diag, N, N_ess, 3, None,
        mb_yf.ctypes.data_as(C_F32P), mb_s2.ctypes.data_as(C_F32P),
        mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
        mb_codec.mid_bits_band.ctypes.data_as(C_U8P), mb_codec.max_bkt_band.ctypes.data_as(C_U8P),
        mb_codec.log_prior_bands.ctypes.data_as(C_F32P), mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P),
        mb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        1, mb_crcm.ctypes.data_as(C_U8P), mb_prbs.ctypes.data_as(C_U8P), 4,
        mb_io.ctypes.data_as(C_U8P), None,
        mb_st0.ctypes.data_as(C_I32P), mb_st1.ctypes.data_as(C_I32P),
        mb_ee.ctypes.data_as(C_I32P), mb_cm.ctypes.data_as(C_I32P), mb_co.ctypes.data_as(C_I32P),
        mb_hist_only.ctypes.data_as(C_I32P), None,
    )) == 4
    assert list(mb_hist_only) == [1, 1, 2], f"hist-only mode mismatch: {list(mb_hist_only)}"

    mb_skip = np.array([1, 1, 1, 0, 0], dtype=np.uint8)
    mb_pair_skip = np.full((n_diag, 2), 4242, dtype=np.int32)
    mb_hist_skip = np.full(3, -1, dtype=np.int32)
    assert int(lib.mlc_decode_cws_full_batch_diag(
        mb_codec.slot_l0, mb_codec.slot_l1, n_diag, N, N_ess, 3, mb_skip.ctypes.data_as(C_U8P),
        mb_yf.ctypes.data_as(C_F32P), mb_s2.ctypes.data_as(C_F32P),
        mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
        mb_codec.mid_bits_band.ctypes.data_as(C_U8P), mb_codec.max_bkt_band.ctypes.data_as(C_U8P),
        mb_codec.log_prior_bands.ctypes.data_as(C_F32P), mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P),
        mb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        1, mb_crcm.ctypes.data_as(C_U8P), mb_prbs.ctypes.data_as(C_U8P), 2,
        mb_io.ctypes.data_as(C_U8P), None,
        mb_st0.ctypes.data_as(C_I32P), mb_st1.ctypes.data_as(C_I32P),
        mb_ee.ctypes.data_as(C_I32P), mb_cm.ctypes.data_as(C_I32P), mb_co.ctypes.data_as(C_I32P),
        mb_hist_skip.ctypes.data_as(C_I32P), mb_pair_skip.ctypes.data_as(C_I32P),
    )) == 1
    assert list(mb_hist_skip) == [0, 0, 1], f"skip_mask hist mismatch: {list(mb_hist_skip)}"
    assert np.all(mb_pair_skip[:3] == 4242), "skip_mask modified frozen chase_sym_pair_out!"
    assert list(mb_pair_skip[3]) == [-1, -1] and set(int(x) for x in mb_pair_skip[4] if x >= 0) == {s_b2b}
    print(
        f"  [PASS] Multi-Band mlc_decode_cws_full_batch_diag (n_bands=3): "
        f"chase_band_hist={list(mb_hist)} exact, chase_sym_pair exact, hist-only & skip_mask verified."
    )

    # 4F. FL1 Bit-Packed CW Byte Contract (mlc_decode_cws_packed_batch_diag):
    #     Verify 100% bit-exact parity vs np.packbits(full_batch_diag) on:
    #       (a) Multi-Band M_CW=16,384 (clean, 1-slip, 2-slip, 3-slip rollback, skip_mask, crc_mode=0, nullable outs)
    #       (b) Multi-Band M_CW=9,216 with EXPLICIT cw_k_info % 8 != 0 (matching N=2048!) & non-zero trailing bits
    #       (c) Single-CW streaming inline fast path (n_cws == 1, zero pthread_create, warm TLS scratch)
    mb_packed_len = (mb_k_info + 7) // 8
    pk_bytes = np.zeros((n_diag, mb_packed_len), dtype=np.uint8)
    pk_xh = np.empty((n_diag, N), dtype=np.float32)
    pk_st0 = np.empty(n_diag, dtype=np.int32)
    pk_st1 = np.empty(n_diag, dtype=np.int32)
    pk_ee = np.empty(n_diag, dtype=np.int32)
    pk_rel = np.empty(n_diag, dtype=np.float32)
    pk_crc = np.empty(n_diag, dtype=np.uint8)
    pk_ch1 = np.empty(n_diag, dtype=np.uint8)
    pk_ch1_b = np.full((n_diag, 2), 99, dtype=np.int8)
    pk_hist = np.full(3, -5, dtype=np.int32)

    ok_pk = int(lib.mlc_decode_cws_packed_batch_diag(
        mb_codec.slot_l0, mb_codec.slot_l1, n_diag, N, N_ess, 3, None,
        mb_yf.ctypes.data_as(C_F32P), mb_s2.ctypes.data_as(C_F32P),
        mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
        mb_codec.mid_bits_band.ctypes.data_as(C_U8P), mb_codec.max_bkt_band.ctypes.data_as(C_U8P),
        mb_codec.log_prior_bands.ctypes.data_as(C_F32P), mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P),
        mb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        1, mb_crcm.ctypes.data_as(C_U8P), mb_prbs.ctypes.data_as(C_U8P), 4,
        pk_bytes.ctypes.data_as(C_U8P), pk_xh.ctypes.data_as(C_F32P),
        pk_st0.ctypes.data_as(C_I32P), pk_st1.ctypes.data_as(C_I32P), pk_ee.ctypes.data_as(C_I32P),
        pk_rel.ctypes.data_as(C_F32P), pk_crc.ctypes.data_as(C_U8P),
        pk_ch1.ctypes.data_as(C_U8P), pk_ch1_b.ctypes.data_as(C_I8P), pk_hist.ctypes.data_as(C_I32P),
    ))
    assert ok_pk == 4, f"Packed batch expected 4/5 pass, got {ok_pk}"
    assert np.array_equal(pk_st0, mb_st0) and np.array_equal(pk_st1, mb_st1) and np.array_equal(pk_ee, mb_ee)
    assert list(pk_hist) == [1, 1, 2], f"Packed hist mismatch: {list(pk_hist)}"
    for ci_i in range(n_diag):
        ref_pk = np.packbits(mb_io[ci_i])
        assert np.array_equal(pk_bytes[ci_i], ref_pk), f"Packed bytes mismatch on CW {ci_i}!"
        if ci_i == 3:
            assert pk_crc[ci_i] == 0 and pk_ch1[ci_i] == 0 and pk_rel[ci_i] == 0.0
            assert list(pk_ch1_b[ci_i]) == [-1, -1]
        else:
            exp_rel = np.float32(10.0 + 10.0 / max(int(pk_st0[ci_i] + pk_st1[ci_i]), 1))
            assert pk_crc[ci_i] == 1 and abs(float(pk_rel[ci_i]) - float(exp_rel)) < 1e-6
            assert np.allclose(pk_xh[ci_i], mb_x[ci_i], atol=1e-6)
    assert pk_ch1[0] == 0 and list(pk_ch1_b[0]) == [-1, -1]
    assert pk_ch1[1] in (1, 2) and set(int(b) for b in pk_ch1_b[1] if b >= 0) == {0}
    assert pk_ch1[2] == 3 and set(int(b) for b in pk_ch1_b[2] if b >= 0) == {1, 2}
    assert pk_ch1[4] in (1, 2) and set(int(b) for b in pk_ch1_b[4] if b >= 0) == {2}

    # Verify crc_mode=0 returns cw_crc_ok_out == 2, all optional NULL pointers work, and skip_mask preserves frozen rows
    pk_nocrc = np.zeros((n_diag, mb_packed_len), dtype=np.uint8)
    pk_crc0 = np.zeros(n_diag, dtype=np.uint8)
    pk_rel0 = np.zeros(n_diag, dtype=np.float32)
    ok_nc = int(lib.mlc_decode_cws_packed_batch_diag(
        mb_codec.slot_l0, mb_codec.slot_l1, n_diag, N, N_ess, 3, None,
        mb_yf.ctypes.data_as(C_F32P), mb_s2.ctypes.data_as(C_F32P),
        mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
        mb_codec.mid_bits_band.ctypes.data_as(C_U8P), mb_codec.max_bkt_band.ctypes.data_as(C_U8P),
        mb_codec.log_prior_bands.ctypes.data_as(C_F32P), mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P),
        mb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        0, None, None, 4,
        pk_nocrc.ctypes.data_as(C_U8P), None, None, None, None,
        pk_rel0.ctypes.data_as(C_F32P), pk_crc0.ctypes.data_as(C_U8P), None, None, None,
    ))
    assert ok_nc >= 1 and pk_crc0[0] == 2 and pk_rel0[0] > 10.0

    pk_skip_bytes = np.full((n_diag, mb_packed_len), 0xA5, dtype=np.uint8)
    pk_skip_rel = np.full(n_diag, -77.0, dtype=np.float32)
    pk_skip_crc = np.full(n_diag, 9, dtype=np.uint8)
    pk_skip_ch1 = np.full(n_diag, 9, dtype=np.uint8)
    pk_skip_ch1b = np.full((n_diag, 2), 42, dtype=np.int8)
    assert int(lib.mlc_decode_cws_packed_batch_diag(
        mb_codec.slot_l0, mb_codec.slot_l1, n_diag, N, N_ess, 3, mb_skip.ctypes.data_as(C_U8P),
        mb_yf.ctypes.data_as(C_F32P), mb_s2.ctypes.data_as(C_F32P),
        mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
        mb_codec.mid_bits_band.ctypes.data_as(C_U8P), mb_codec.max_bkt_band.ctypes.data_as(C_U8P),
        mb_codec.log_prior_bands.ctypes.data_as(C_F32P), mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P),
        mb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        1, mb_crcm.ctypes.data_as(C_U8P), mb_prbs.ctypes.data_as(C_U8P), 2,
        pk_skip_bytes.ctypes.data_as(C_U8P), None, None, None, None,
        pk_skip_rel.ctypes.data_as(C_F32P), pk_skip_crc.ctypes.data_as(C_U8P),
        pk_skip_ch1.ctypes.data_as(C_U8P), pk_skip_ch1b.ctypes.data_as(C_I8P), None,
    )) == 1
    assert np.all(pk_skip_bytes[:3] == 0xA5) and np.all(pk_skip_rel[:3] == -77.0)
    assert np.all(pk_skip_crc[:3] == 9) and np.all(pk_skip_ch1[:3] == 9) and np.all(pk_skip_ch1b[:3] == 42)
    assert pk_skip_crc[3] == 0 and pk_skip_crc[4] == 1 and np.array_equal(pk_skip_bytes[4], pk_bytes[4])

    # Explicit cw_k_info % 8 != 0 proof on M_CW=9,216 (matching N=2048 non-byte-multiple CW info bits!)
    # Slots 8 (mb=16,kb=16,z=288 -> k0=4608) & 9 (mb=4,kb=92,z=96 -> k1=8832) were initialized in bench_2.
    N_nb = 9216
    # Find an L in sweep 0 where k_by_L[L] % 8 == 6 (so 1*k_ess0 + 35*k_ess1 has cw_k_info % 8 == 6, matching N=2048!)
    L_odd6 = next(L for L in range(1800, 3500) if int(k_by_L[L]) % 8 == 6)
    L_mul8 = next(L for L in range(2000, 3500) if int(k_by_L[L]) % 8 == 0)
    b_nb0 = make_band_from_sweep(lib, 0, 27, L_odd6, mid=6, n_blks=1, N_ess=N_ess)
    b_nb1 = make_band_from_sweep(lib, 0, 28, L_mul8, mid=5, n_blks=35, N_ess=N_ess)
    nb_bands = [b_nb0, b_nb1]
    nb_codec = MlcMsdEssCodec(lib, 8, 9, 16, 16, 288, 4, 92, 96, nb_bands, N_ess=N_ess)
    nb_k_info = nb_codec.k0 + nb_codec.k1 + sum(b["n_blks"] * b["k_ess"] for b in nb_bands) + sum(
        b["n_blks"] * N_ess * (b["mid"] + 1) for b in nb_bands
    )
    assert nb_k_info % 8 == 6, f"Expected cw_k_info % 8 == 6, got {nb_k_info % 8}"
    nb_crc_bytes = nb_k_info // 8
    nb_packed_bytes = (nb_k_info + 7) // 8
    assert nb_packed_bytes == nb_crc_bytes + 1
    nb_info = np.zeros((3, nb_k_info), dtype=np.uint8)
    nb_prbs = np.empty((3, nb_crc_bytes), dtype=np.uint8)
    nb_crcm = np.ones(3, dtype=np.uint8)
    tail_pattern = np.array([1, 0, 1, 1, 0, 1], dtype=np.uint8)  # 6 trailing bits -> final byte 0b10110100 = 0xB4!
    for ci_i in range(3):
        pl = rng.integers(0, 256, size=nb_crc_bytes - 4, dtype=np.uint8).tobytes()
        raw = pl + struct.pack(">I", zlib.crc32(pl) & 0xFFFFFFFF)
        m = np.random.default_rng(0xF1012026 ^ ci_i).integers(0, 256, size=nb_crc_bytes, dtype=np.uint8)
        nb_prbs[ci_i] = m
        nb_info[ci_i, : nb_crc_bytes * 8] = np.unpackbits(np.frombuffer(raw, dtype=np.uint8) ^ m)
        nb_info[ci_i, nb_crc_bytes * 8 :] = tail_pattern
    nb_bes = np.array([b["ess_slot"] for b in nb_bands], dtype=np.int32)
    nb_bnb = np.array([b["n_blks"] for b in nb_bands], dtype=np.int32)
    nb_x = np.empty((3, N_nb), dtype=np.float32)
    assert lib.mlc_encode_cws_batch(
        8, 9, 3, N_nb, N_ess, 2,
        nb_codec.d_scale.ctypes.data_as(C_F32P), nb_codec.band_id.ctypes.data_as(C_U8P),
        nb_codec.mid_bits_band.ctypes.data_as(C_U8P), nb_bes.ctypes.data_as(C_I32P),
        nb_bnb.ctypes.data_as(C_I32P), nb_k_info, nb_info.ctypes.data_as(C_U8P), 3, nb_x.ctypes.data_as(C_F32P),
    ) == 3
    nb_sig = 0.50 * nb_codec.d_scale.astype(np.float64)
    nb_y = nb_x.astype(np.float64) + rng.normal(0.0, 1.0, size=(3, N_nb)) * nb_sig[None, :]
    # Inject 1-slip on CW 1 in band 0, 2-slip on CW 2 across band 0 & band 1
    for ci_i, syms in [(1, [120]), (2, [90, 5000])]:
        for s in syms:
            ds = float(nb_codec.d_scale[s])
            a_i = int(round(float(nb_x[ci_i, s]) / ds))
            nb_y[ci_i, s] = (a_i + (4.18 if a_i < 0 else -4.18)) * ds
    nb_yf = np.ascontiguousarray(nb_y.astype(np.float32))
    nb_s2 = np.ascontiguousarray(np.broadcast_to((nb_sig ** 2).astype(np.float32), (3, N_nb)).copy())

    nb_full_bits = np.zeros_like(nb_info)
    nb_st0 = np.empty(3, dtype=np.int32); nb_st1 = np.empty(3, dtype=np.int32)
    nb_ee = np.empty(3, dtype=np.int32); nb_cm = np.empty(3, dtype=np.int32); nb_co = np.empty(3, dtype=np.int32)
    assert int(lib.mlc_decode_cws_full_batch_diag(
        8, 9, 3, N_nb, N_ess, 2, None,
        nb_yf.ctypes.data_as(C_F32P), nb_s2.ctypes.data_as(C_F32P),
        nb_codec.d_scale.ctypes.data_as(C_F32P), nb_codec.band_id.ctypes.data_as(C_U8P),
        nb_codec.mid_bits_band.ctypes.data_as(C_U8P), nb_codec.max_bkt_band.ctypes.data_as(C_U8P),
        nb_codec.log_prior_bands.ctypes.data_as(C_F32P), nb_bes.ctypes.data_as(C_I32P), nb_bnb.ctypes.data_as(C_I32P),
        nb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        1, nb_crcm.ctypes.data_as(C_U8P), nb_prbs.ctypes.data_as(C_U8P), 3,
        nb_full_bits.ctypes.data_as(C_U8P), None,
        nb_st0.ctypes.data_as(C_I32P), nb_st1.ctypes.data_as(C_I32P),
        nb_ee.ctypes.data_as(C_I32P), nb_cm.ctypes.data_as(C_I32P), nb_co.ctypes.data_as(C_I32P), None, None,
    )) == 3

    nb_pk = np.zeros((3, nb_packed_bytes), dtype=np.uint8)
    nb_rel = np.empty(3, dtype=np.float32); nb_crc = np.empty(3, dtype=np.uint8)
    nb_ch1 = np.empty(3, dtype=np.uint8); nb_ch1b = np.full((3, 2), -9, dtype=np.int8)
    nb_hist = np.full(2, -1, dtype=np.int32)
    assert int(lib.mlc_decode_cws_packed_batch_diag(
        8, 9, 3, N_nb, N_ess, 2, None,
        nb_yf.ctypes.data_as(C_F32P), nb_s2.ctypes.data_as(C_F32P),
        nb_codec.d_scale.ctypes.data_as(C_F32P), nb_codec.band_id.ctypes.data_as(C_U8P),
        nb_codec.mid_bits_band.ctypes.data_as(C_U8P), nb_codec.max_bkt_band.ctypes.data_as(C_U8P),
        nb_codec.log_prior_bands.ctypes.data_as(C_F32P), nb_bes.ctypes.data_as(C_I32P), nb_bnb.ctypes.data_as(C_I32P),
        nb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
        1, nb_crcm.ctypes.data_as(C_U8P), nb_prbs.ctypes.data_as(C_U8P), 3,
        nb_pk.ctypes.data_as(C_U8P), None, None, None, None,
        nb_rel.ctypes.data_as(C_F32P), nb_crc.ctypes.data_as(C_U8P),
        nb_ch1.ctypes.data_as(C_U8P), nb_ch1b.ctypes.data_as(C_I8P), nb_hist.ctypes.data_as(C_I32P),
    )) == 3
    for ci_i in range(3):
        assert np.array_equal(nb_pk[ci_i], np.packbits(nb_full_bits[ci_i]))
        assert np.array_equal(nb_pk[ci_i], np.packbits(nb_info[ci_i]))
        assert int(nb_pk[ci_i, -1]) == 0xB4, f"Trailing 6-bit MSB pack failed: {nb_pk[ci_i, -1]:#x} != 0xb4"
    assert list(nb_crc) == [1, 1, 1] and nb_ch1[0] == 0 and nb_ch1[1] in (1, 2) and nb_ch1[2] == 3
    assert list(nb_hist) == [2, 1], f"Expected nb_hist=[2,1], got {list(nb_hist)}"

    # Benchmark & verify single-CW streaming inline fast path (n_cws == 1, zero pthread_create, TLS scratch reuse)
    one_bytes = np.zeros(mb_packed_len, dtype=np.uint8)
    one_rel = np.zeros(1, dtype=np.float32)
    one_crc = np.zeros(1, dtype=np.uint8)
    one_ch1 = np.zeros(1, dtype=np.uint8)
    one_ch1b = np.full(2, -9, dtype=np.int8)
    one_hist = np.full(3, -9, dtype=np.int32)
    # Verify exact parity on all 5 CWs individually (including clean, 1-slip, 2-slip, 3-slip fail!)
    for ci_i in range(n_diag):
        y1 = np.ascontiguousarray(mb_yf[ci_i])
        s1 = np.ascontiguousarray(mb_s2[ci_i])
        p1 = np.ascontiguousarray(mb_prbs[ci_i])
        cm1 = np.array([1], dtype=np.uint8)
        rc1 = int(lib.mlc_decode_cws_packed_batch_diag(
            mb_codec.slot_l0, mb_codec.slot_l1, 1, N, N_ess, 3, None,
            y1.ctypes.data_as(C_F32P), s1.ctypes.data_as(C_F32P),
            mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
            mb_codec.mid_bits_band.ctypes.data_as(C_U8P), mb_codec.max_bkt_band.ctypes.data_as(C_U8P),
            mb_codec.log_prior_bands.ctypes.data_as(C_F32P), mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P),
            mb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
            1, cm1.ctypes.data_as(C_U8P), p1.ctypes.data_as(C_U8P), 8,
            one_bytes.ctypes.data_as(C_U8P), None, None, None, None,
            one_rel.ctypes.data_as(C_F32P), one_crc.ctypes.data_as(C_U8P),
            one_ch1.ctypes.data_as(C_U8P), one_ch1b.ctypes.data_as(C_I8P), one_hist.ctypes.data_as(C_I32P),
        ))
        assert rc1 == (0 if ci_i == 3 else 1)
        assert np.array_equal(one_bytes, pk_bytes[ci_i])
        assert one_crc[0] == pk_crc[ci_i] and one_ch1[0] == pk_ch1[ci_i]
        assert abs(float(one_rel[0]) - float(pk_rel[ci_i])) < 1e-6
        assert np.array_equal(one_ch1b, pk_ch1_b[ci_i])

    # Time 32 warm inline n_cws == 1 streaming calls on clean M_CW=16,384 CW
    y_s1 = np.ascontiguousarray(mb_yf[0])
    s_s1 = np.ascontiguousarray(mb_s2[0])
    p_s1 = np.ascontiguousarray(mb_prbs[0])
    cm_s1 = np.array([1], dtype=np.uint8)
    t_inline = []
    for _ in range(32):
        ts = time.perf_counter()
        assert int(lib.mlc_decode_cws_packed_batch_diag(
            mb_codec.slot_l0, mb_codec.slot_l1, 1, N, N_ess, 3, None,
            y_s1.ctypes.data_as(C_F32P), s_s1.ctypes.data_as(C_F32P),
            mb_codec.d_scale.ctypes.data_as(C_F32P), mb_codec.band_id.ctypes.data_as(C_U8P),
            mb_codec.mid_bits_band.ctypes.data_as(C_U8P), mb_codec.max_bkt_band.ctypes.data_as(C_U8P),
            mb_codec.log_prior_bands.ctypes.data_as(C_F32P), mb_bes.ctypes.data_as(C_I32P), mb_bnb.ctypes.data_as(C_I32P),
            mb_k_info, 100, ctypes.c_float(1.0), 80, ctypes.c_float(0.80),
            1, cm_s1.ctypes.data_as(C_U8P), p_s1.ctypes.data_as(C_U8P), 8,
            one_bytes.ctypes.data_as(C_U8P), None, None, None, None,
            one_rel.ctypes.data_as(C_F32P), one_crc.ctypes.data_as(C_U8P),
            one_ch1.ctypes.data_as(C_U8P), one_ch1b.ctypes.data_as(C_I8P), None,
        )) == 1
        t_inline.append((time.perf_counter() - ts) * 1e3)
    print(
        f"  [PASS] FL1 Bit-Packed Contract (mlc_decode_cws_packed_batch_diag): "
        f"100% bit-exact vs np.packbits on M_CW=16384 & M_CW=9216 (cw_k_info={nb_k_info}, %8==6 tail=0xB4) | "
        f"cw_rel/cw_crc_ok(0/1/2)/cw_ch1/cw_ch1_band/skip_mask/NULLs exact | "
        f"n_cws=1 inline TLS fast-path={float(np.median(t_inline)):.3f} ms/CW!"
    )


# =============================================================================
# [5/6] Thread-Safe Polyphase Kaiser-Sinc Warper Parity & 48/192 kHz Benchmark
# =============================================================================
def _np_poly_sinc_ref(x: np.ndarray, t_query: np.ndarray, n_taps: int, n_ph: int, beta: float) -> np.ndarray:
    hw = n_taps // 2
    off = np.arange(-hw + 1, hw + 1, dtype=np.int64)
    phases = np.linspace(0.0, 1.0, n_ph + 1, dtype=np.float64)
    u = phases[:, None] - off[None, :]
    w_arg = np.clip(1.0 - (u / hw) ** 2, 0.0, 1.0)
    win = np.i0(beta * np.sqrt(w_arg)) / float(np.i0(beta))
    lut = np.sinc(u) * win
    lut /= np.sum(lut, axis=1, keepdims=True)
    xp = np.pad(x, (hw, hw + 2), mode="constant")
    out = np.empty(len(t_query), dtype=np.float64)
    chunk = 16384
    for s in range(0, len(t_query), chunk):
        tq = t_query[s : s + chunk]
        base = np.floor(tq).astype(np.int64)
        frac = (tq - base) * n_ph
        p0 = frac.astype(np.int64)
        pf = (frac - p0)[:, None]
        kern = lut[p0] * (1.0 - pf) + lut[p0 + 1] * pf
        idx = (base + hw)[:, None] + off[None, :]
        out[s : s + chunk] = np.einsum("ij,ij->i", xp[idx], kern)
    return out


def run_bench_5_warper(lib: ctypes.CDLL) -> None:
    print("\n" + "=" * 100)
    print("[5/6] Thread-Safe Polyphase Kaiser-Sinc Warper: FP64 Parity (<1e-12) & 48/192 kHz 1T/8T/12T Benchmark")
    print("=" * 100)

    rng = np.random.default_rng(20261223)
    n_par = 65536
    x_st = np.ascontiguousarray(rng.normal(0.0, 0.25, size=(n_par, 2)), dtype=np.float64)
    xL = np.ascontiguousarray(x_st[:, 0])
    xR = np.ascontiguousarray(x_st[:, 1])
    idx = np.arange(n_par, dtype=np.float64)
    tq = np.ascontiguousarray(
        np.clip(idx * (1.0 + 19e-6) + 0.37 * np.sin(2.0 * math.pi * 35.0 * idx / 48000.0) - 0.15, 0.0, n_par - 2.0),
        dtype=np.float64,
    )
    y_m1 = np.empty(n_par, dtype=np.float64)
    y_m8 = np.empty(n_par, dtype=np.float64)
    y_s1 = np.empty((n_par, 2), dtype=np.float64)
    y_s8 = np.empty((n_par, 2), dtype=np.float64)
    y_s12 = np.empty((n_par, 2), dtype=np.float64)

    for n_taps, n_ph, beta in [(96, 256, 10.0), (96, 256, 8.5), (192, 256, 9.5)]:
        rL = _np_poly_sinc_ref(xL, tq, n_taps, n_ph, beta)
        rR = _np_poly_sinc_ref(xR, tq, n_taps, n_ph, beta)
        assert lib.kaiser_sinc_warp_f64(xL.ctypes.data_as(C_F64P), n_par, tq.ctypes.data_as(C_F64P), n_par, n_taps, n_ph, beta, 1, y_m1.ctypes.data_as(C_F64P)) == 0
        assert lib.kaiser_sinc_warp_f64(xL.ctypes.data_as(C_F64P), n_par, tq.ctypes.data_as(C_F64P), n_par, n_taps, n_ph, beta, 8, y_m8.ctypes.data_as(C_F64P)) == 0
        assert lib.kaiser_sinc_warp_stereo_f64(x_st.ctypes.data_as(C_F64P), n_par, tq.ctypes.data_as(C_F64P), n_par, n_taps, n_ph, beta, 1, y_s1.ctypes.data_as(C_F64P)) == 0
        assert lib.kaiser_sinc_warp_stereo_f64(x_st.ctypes.data_as(C_F64P), n_par, tq.ctypes.data_as(C_F64P), n_par, n_taps, n_ph, beta, 8, y_s8.ctypes.data_as(C_F64P)) == 0
        assert lib.kaiser_sinc_warp_stereo_f64(x_st.ctypes.data_as(C_F64P), n_par, tq.ctypes.data_as(C_F64P), n_par, n_taps, n_ph, beta, 12, y_s12.ctypes.data_as(C_F64P)) == 0
        assert np.array_equal(y_m1, y_m8), "Mono 1T vs 8T not bit-exact!"
        assert np.array_equal(y_s1, y_s8) and np.array_equal(y_s8, y_s12), "Stereo 1T/8T/12T not bit-exact!"
        em = float(np.max(np.abs(y_m8 - rL)))
        es = float(max(np.max(np.abs(y_s8[:, 0] - rL)), np.max(np.abs(y_s8[:, 1] - rR))))
        assert em < 1e-12 and es < 1e-12, f"Parity failed: mono={em:.3e}, stereo={es:.3e}"
        print(
            f"  [PASS] Parity ({n_taps:3d}-tap, {n_ph}-ph, beta={beta:4.1f}): "
            f"mono max_abs_err={em:.3e}, stereo max_abs_err={es:.3e} (<1e-12, 1T==8T==12T bit-exact)"
        )

    # Edge / NaN / Inf / OOB safety checks
    tq_edge = np.array([float("nan"), float("inf"), float("-inf"), -1e12, 1e12, -1e-17, 0.0, float(n_par - 1)], dtype=np.float64)
    y_edge_m = np.full(len(tq_edge), 99.0, dtype=np.float64)
    y_edge_s = np.full((len(tq_edge), 2), 99.0, dtype=np.float64)
    assert lib.kaiser_sinc_warp_f64(xL.ctypes.data_as(C_F64P), n_par, tq_edge.ctypes.data_as(C_F64P), len(tq_edge), 96, 256, 10.0, 4, y_edge_m.ctypes.data_as(C_F64P)) == 0
    assert lib.kaiser_sinc_warp_stereo_f64(x_st.ctypes.data_as(C_F64P), n_par, tq_edge.ctypes.data_as(C_F64P), len(tq_edge), 96, 256, 10.0, 4, y_edge_s.ctypes.data_as(C_F64P)) == 0
    assert np.all(y_edge_m[:5] == 0.0) and np.all(y_edge_s[:5] == 0.0) and np.all(np.isfinite(y_edge_m)) and np.all(np.isfinite(y_edge_s))
    assert abs(y_edge_m[6] - xL[0]) < 1e-14 and abs(y_edge_s[6, 0] - xL[0]) < 1e-14 and abs(y_edge_s[6, 1] - xR[0]) < 1e-14
    assert lib.kaiser_sinc_warp_f64(xL.ctypes.data_as(C_F64P), n_par, tq.ctypes.data_as(C_F64P), n_par, 95, 256, 10.0, 1, y_m1.ctypes.data_as(C_F64P)) == -1
    print("  [PASS] Edge / NaN / Inf / +-1e12 / -1e-17 / odd-taps guard checks verified.")

    print(f"\n  {'Workload':<24s} | {'Filter':<16s} | {'NumPy':>9s} | {'C99 1T':>13s} | {'C99 8T':>13s} | {'C99 12T':>13s}")
    print("  " + "-" * 102)
    for fs_lbl, n_samp, configs in [
        ("48 kHz (1.92M stereo)", 1_920_000, [(96, 256, 10.0), (96, 256, 8.5), (192, 256, 9.5)]),
        ("192 kHz (7.68M stereo)", 7_680_000, [(192, 256, 9.5)]),
    ]:
        xb = np.ascontiguousarray(rng.normal(0.0, 0.25, size=(n_samp, 2)), dtype=np.float64)
        xbL = np.ascontiguousarray(xb[:, 0])
        xbR = np.ascontiguousarray(xb[:, 1])
        tqb = np.ascontiguousarray(np.clip(np.arange(n_samp, dtype=np.float64) * (1.0 + 19e-6), 0.0, n_samp - 2.0), dtype=np.float64)
        yo = np.empty((n_samp, 2), dtype=np.float64)
        for n_taps, n_ph, beta in configs:
            t0 = time.perf_counter()
            _ = _np_poly_sinc_ref(xbL, tqb, n_taps, n_ph, beta)
            _ = _np_poly_sinc_ref(xbR, tqb, n_taps, n_ph, beta)
            t_np = (time.perf_counter() - t0) * 1e3
            # Warm cache
            assert lib.kaiser_sinc_warp_stereo_f64(xb.ctypes.data_as(C_F64P), n_samp, tqb.ctypes.data_as(C_F64P), n_samp, n_taps, n_ph, beta, 8, yo.ctypes.data_as(C_F64P)) == 0
            tim = {}
            for nt in (1, 8, 12):
                runs = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    assert lib.kaiser_sinc_warp_stereo_f64(xb.ctypes.data_as(C_F64P), n_samp, tqb.ctypes.data_as(C_F64P), n_samp, n_taps, n_ph, beta, nt, yo.ctypes.data_as(C_F64P)) == 0
                    runs.append((time.perf_counter() - t0) * 1e3)
                tim[nt] = float(np.median(runs))
            print(
                f"  {fs_lbl:<24s} | {n_taps:3d}t b={beta:<4.1f} p={n_ph:<3d} | {t_np:6.1f} ms | "
                f"{tim[1]:5.1f}ms ({t_np/tim[1]:4.1f}x) | "
                f"{tim[8]:5.1f}ms ({t_np/tim[8]:5.1f}x) | "
                f"{tim[12]:5.1f}ms ({t_np/tim[12]:5.1f}x)"
            )


# =============================================================================
# [6/6] ASan + UBSan AND TSan Compile & Zero-Error Native C Smoke Test
# =============================================================================
_SAN_SMOKE_C = r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

// Include mlc_msd_ess.c directly into test TU to instrument every single function
#include "mlc_msd_ess.c"

typedef struct {
    int tid;
    const double *x_m;
    const double *x_s;
    const double *tq;
    int64_t n;
    double *y_m_out;
    double *y_s_out;
} KsSanWorkerArg;

static void *ks_san_concurrent_worker(void *arg) {
    KsSanWorkerArg *a = (KsSanWorkerArg *)arg;
    static const int32_t taps[3] = {96, 192, 96};
    static const double  betas[3] = {10.0, 9.5, 8.5};
    int cfg = a->tid % 3;
    // Hit cold polyphase cache concurrently from 8 outer threads, each spawning 4 inner threads!
    assert(kaiser_sinc_warp_f64(a->x_m, a->n, a->tq, a->n, taps[cfg], 256, betas[cfg], 4, a->y_m_out) == 0);
    assert(kaiser_sinc_warp_stereo_f64(a->x_s, a->n, a->tq, a->n, taps[cfg], 256, betas[cfg], 4, a->y_s_out) == 0);
    return NULL;
}

typedef struct {
    _Atomic int32_t *stop_flag;
    int32_t sweep_slot;
    int32_t L_fixed0;
    int32_t L_fixed1;
    int32_t n_syms;
    int32_t cw_k_info;
    int32_t cw_bytes;
    int32_t packed_bytes;
    const float *y_batch;
    const float *s2_batch;
    const float *d_scale;
    const uint8_t *band_id;
    const uint8_t *mid_band;
    const uint8_t *mbkt_band;
    const float *lp_2band;
    const uint8_t *info_in;
    const uint8_t *prbs_in;
    const uint8_t *crcm_in;
    const uint8_t *exp_packed;
    const double *y_f64;
    const double *s2_f64;
    const double *dsc_f64;
    int32_t f64_cw_bytes;
    int role;
    int32_t iters_done;
    int32_t ok_decodes;
} EvictStressArg;

static void *fl3_evictor_worker(void *arg) {
    EvictStressArg *a = (EvictStressArg *)arg;
    if (a->role == 0) {
        // Atomic live replacement across slots 1..15 (same L -> forces continuous ESSHandle alloc+swap+retire
        // MID-DECODE while workers hold refcounted handles to old ESSHandle objects!)
        for (int iter = 0; iter < 600; iter++) {
            int32_t s = 1 + (iter % 15);
            int32_t Lt = (s <= 7) ? a->L_fixed0 : a->L_fixed1;
            int32_t kv = ess_init_from_sweep(s, a->sweep_slot, Lt);
            assert(kv > 0);
            assert(ess_get_k_bits(s) == kv);
            assert(ess_get_max_bkt(s) >= 0);
            a->iters_done++;
        }
    } else {
        // Explicit ess_free(s) + varying-L reload across slots 16..31 (tests NULL slot + k_bits resize races!)
        for (int iter = 0; iter < 600; iter++) {
            int32_t s = 16 + (iter % 16);
            ess_free(s);
            int32_t Lt = 600 + ((iter * 137) % 4800);
            int32_t kv = ess_init_from_sweep(s, a->sweep_slot, Lt);
            assert(kv > 0);
            int64_t mem = ess_get_allocated_bytes();
            assert(mem > 0 && mem <= 10LL * 1024LL * 1024LL);
            a->iters_done++;
        }
    }
    return NULL;
}

static void *fl3_decode_stress_worker(void *arg) {
    EvictStressArg *a = (EvictStressArg *)arg;
    const int32_t n_syms = a->n_syms;
    const int32_t pk_len = a->packed_bytes;
    uint8_t *pk_out = (uint8_t *)malloc((size_t)4 * (size_t)pk_len);
    uint8_t *io_out = (uint8_t *)malloc((size_t)4 * (size_t)a->cw_k_info);
    float   *x_out  = (float *)malloc((size_t)4 * (size_t)n_syms * sizeof(float));
    uint8_t *f64_ob = (uint8_t *)malloc((size_t)2 * (size_t)a->f64_cw_bytes);
    uint8_t  ebits_in[1344], ebits_out[1344], eamps[256];
    for (int i = 0; i < 1344; i++) ebits_in[i] = (uint8_t)((i * 29 + 5) & 1);
    assert(pk_out && io_out && x_out && f64_ob);

    while (atomic_load_explicit(a->stop_flag, memory_order_acquire) == 0 || a->iters_done < 24) {
        int32_t it = a->iters_done++;
        int32_t s_b0 = 1 + (it % 7);
        int32_t s_b1 = 8 + (it % 8);
        int32_t bes[2] = {s_b0, s_b1};
        int32_t bnb[2] = {1, 3};

        if (a->role == 0 || a->role == 1) {
            // Single-CW inline streaming dispatch (n_cws == 1, warm per-thread TLS scratch, cw_k_info % 8 != 0!)
            int32_t cw = it & 3;
            float rel = 0.0f;
            uint8_t crc_ok = 0u, ch1 = 0u;
            int8_t ch1_b[2] = {-1, -1};
            int32_t hist[2] = {0, 0};
            int32_t rc = mlc_decode_cws_packed_batch_diag(
                0, 1, 1, n_syms, 256, 2, NULL,
                a->y_batch + (size_t)cw * (size_t)n_syms,
                a->s2_batch + (size_t)cw * (size_t)n_syms,
                a->d_scale, a->band_id, a->mid_band, a->mbkt_band, a->lp_2band,
                bes, bnb, a->cw_k_info, 40, 1.0f, 40, 0.80f,
                1, a->crcm_in + cw, a->prbs_in + (size_t)cw * (size_t)a->cw_bytes, 4,
                pk_out, NULL, NULL, NULL, NULL, &rel, &crc_ok, &ch1, ch1_b, hist
            );
            assert(rc == 1 && crc_ok == 1u && rel > 10.0f);
            assert(memcmp(pk_out, a->exp_packed + (size_t)cw * (size_t)pk_len, (size_t)pk_len) == 0);
            a->ok_decodes++;
        } else if (a->role == 2) {
            // Multi-threaded 4-CW packed decode on churning slots 1..15
            float rel[4]; uint8_t crc_ok[4], ch1[4]; int8_t ch1_b[8]; int32_t hist[2];
            int32_t rc = mlc_decode_cws_packed_batch_diag(
                0, 1, 4, n_syms, 256, 2, NULL,
                a->y_batch, a->s2_batch, a->d_scale, a->band_id, a->mid_band, a->mbkt_band, a->lp_2band,
                bes, bnb, a->cw_k_info, 40, 1.0f, 40, 0.80f,
                1, a->crcm_in, a->prbs_in, 2,
                pk_out, NULL, NULL, NULL, NULL, rel, crc_ok, ch1, ch1_b, hist
            );
            assert(rc == 4);
            assert(memcmp(pk_out, a->exp_packed, (size_t)4 * (size_t)pk_len) == 0);
            a->ok_decodes += rc;
        } else if (a->role == 3) {
            // Multi-threaded 4-CW full_batch_diag + encode on churning slots 1..15 + NULL-churning slots 16..31
            int32_t st0[4], st1[4], ee[4], cm[4], co[4], hist[2];
            int32_t rc = mlc_decode_cws_full_batch_diag(
                0, 1, 4, n_syms, 256, 2, NULL,
                a->y_batch, a->s2_batch, a->d_scale, a->band_id, a->mid_band, a->mbkt_band, a->lp_2band,
                bes, bnb, a->cw_k_info, 40, 1.0f, 40, 0.80f,
                1, a->crcm_in, a->prbs_in, 2,
                io_out, NULL, st0, st1, ee, cm, co, hist, NULL
            );
            assert(rc == 4);
            // Also probe slots 16..31 (which Evictor 1 actively ess_free()s and resizes!) -> must never crash/UAF!
            int32_t ev_bes[2] = {16 + (it % 8), 24 + (it % 8)};
            int32_t rc_ev = mlc_decode_cws_packed_batch_diag(
                0, 1, 1, n_syms, 256, 2, NULL,
                a->y_batch, a->s2_batch, a->d_scale, a->band_id, a->mid_band, a->mbkt_band, a->lp_2band,
                ev_bes, bnb, a->cw_k_info, 20, 1.0f, 20, 0.80f,
                0, NULL, NULL, 1,
                pk_out, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
            );
            assert(rc_ev >= -1 && rc_ev <= 1);
            a->ok_decodes += rc;
        } else if (a->role == 4) {
            // Concurrent mlc_encode_cws_batch + direct ess_encode/ess_decode on churning slots 1..31
            int32_t rc_e = mlc_encode_cws_batch(
                0, 1, 4, n_syms, 256, 2,
                a->d_scale, a->band_id, a->mid_band, bes, bnb, a->cw_k_info, a->info_in, 2, x_out
            );
            assert(rc_e == 4);
            int32_t s_ev = 16 + (it % 16);
            int32_t er = ess_encode(s_ev, ebits_in, eamps);
            if (er == 0) {
                int32_t dr = ess_decode(s_ev, eamps, ebits_out);
                assert(dr == 0 || dr == -1 || dr == -2);
            }
            a->ok_decodes += rc_e;
        } else {
            // Concurrent Track-3 FP64 mlc_decode_batch_f64_mt on churning slots 16..31 (NULL/resize safe!)
            int32_t es_f64[4] = {16 + (it % 4), 20 + (it % 4), 24 + (it % 4), 28 + (it % 4)};
            uint8_t mid_f64[2] = {9, 9};
            uint8_t mbkt_f64[2] = {31, 31};
            int32_t st0[2], st1[2], ee[2];
            uint8_t cok[2], ch1[2];
            int32_t rc_f = mlc_decode_batch_f64_mt(
                0, 1, a->y_f64, a->s2_f64, a->dsc_f64, a->band_id, mid_f64, mbkt_f64, a->lp_2band,
                es_f64, 256, 2, a->f64_cw_bytes, 20, 20, 0.90f, 0.85f, 0, 2,
                f64_ob, NULL, st0, st1, ee, cok, ch1
            );
            assert(rc_f == 0 || rc_f == -1);
            a->ok_decodes++;
        }
    }

    free(pk_out); free(io_out); free(x_out); free(f64_ob);
    return NULL;
}

int main(void) {
    // 1. ESS sweep, from_sweep, overflow guard, encode/decode bijection, bad input guards
    int32_t w[32];
    for (int a = 0; a < 32; a++) {
        double e = (a + 0.5) * (a + 0.5) - 0.25;
        w[a] = (int32_t)floor(e / 12.0 + 0.5);
    }
    int32_t L_max = 2600;
    int32_t *k_by_L = (int32_t *)malloc((size_t)(L_max + 1) * sizeof(int32_t));
    assert(k_by_L != NULL);
    int32_t kmax = ess_init_sweep(0, 256, L_max, w, k_by_L);
    assert(kmax > 1000);
    int32_t k1 = ess_init_from_sweep(1, 0, 1800);
    int32_t k2 = ess_init(2, 256, 1800, w);
    assert(k1 == k2 && k1 == k_by_L[1800]);
    // Overflow guard check
    assert(ess_init(3, 280, 12000, w) == -1);
    assert(ess_get_k_bits(3) == -1);

    uint8_t bits_in[1344], bits_out[1344], amps[256];
    for (int i = 0; i < k1; i++) bits_in[i] = (uint8_t)((i * 37 + 13) & 1);
    assert(ess_encode(1, bits_in, amps) == 0);
    assert(ess_decode(1, amps, bits_out) == 0);
    assert(memcmp(bits_in, bits_out, (size_t)k1) == 0);
    amps[0] = 35;
    assert(ess_decode(1, amps, bits_out) == -1);
    free(k_by_L);

    // 2. Generalized LDPC (MB=16, KB=16, Z=32 -> N=1024; MB=4, KB=28, Z=32 -> N=1024) + 8-thread batch
    int32_t H0[16 * 16];
    for (int i = 0; i < 16 * 16; i++) H0[i] = -1;
    for (int c = 0; c < 16; c++) {
        H0[((c) % 16) * 16 + c] = (c * 3) % 32;
        H0[((c + 5) % 16) * 16 + c] = (c * 7 + 1) % 32;
        H0[((c + 11) % 16) * 16 + c] = (c * 11 + 2) % 32;
    }
    assert(mlc_ldpc_init(0, 16, 16, 32, H0) == 0);

    int32_t H1[4 * 28];
    for (int i = 0; i < 4 * 28; i++) H1[i] = -1;
    for (int c = 0; c < 28; c++) {
        int r0 = (c) & 3;
        int r1 = (c + 1) & 3;
        int r2 = (c + 2) & 3;
        H1[r0 * 28 + c] = (c * 3) % 32;
        H1[r1 * 28 + c] = (c * 7 + 5) % 32;
        H1[r2 * 28 + c] = (c * 13 + 11) % 32;
    }
    assert(mlc_ldpc_init(1, 4, 28, 32, H1) == 0);

    const int n_cw = 16;
    const int n_syms = 1024;
    int32_t ess_slots[4] = {1, 1, 1, 1};
    uint8_t band_id[1024];
    memset(band_id, 0, sizeof(band_id));
    uint8_t mid_band[1] = {5};
    uint8_t mbkt_band[1] = {(uint8_t)ess_get_max_bkt(1)};
    float d_scale[1024];
    for (int i = 0; i < n_syms; i++) d_scale[i] = 1.0f / 1024.0f;
    float lp[32];
    for (int a = 0; a < 32; a++) lp[a] = (a <= mbkt_band[0]) ? -logf(32.0f) : -1e30f;

    int32_t pl_len = mlc_cw_payload_bytes(512, 896, n_syms, 256, ess_slots, band_id, mid_band);
    assert(pl_len > 0);
    uint8_t *pl_in  = (uint8_t *)malloc((size_t)pl_len);
    uint8_t *pl_out = (uint8_t *)malloc((size_t)pl_len);
    for (int i = 0; i < pl_len; i++) pl_in[i] = (uint8_t)((i * 73 + 19) & 0xFF);

    uint8_t *b0_tx = (uint8_t *)calloc((size_t)n_syms, 1);
    uint8_t *b1_tx = (uint8_t *)calloc((size_t)n_syms, 1);
    uint8_t *ea_tx = (uint8_t *)calloc((size_t)n_syms, 1);
    uint8_t *mv_tx = (uint8_t *)calloc((size_t)n_syms, 1);
    uint8_t *sg_tx = (uint8_t *)calloc((size_t)n_syms, 1);
    int32_t *ai_tx = (int32_t *)calloc((size_t)n_syms, sizeof(int32_t));
    float   *x_tx  = (float *)calloc((size_t)n_syms, sizeof(float));

    assert(mlc_pack_cw_payload(pl_in, pl_len, 512, 896, n_syms, 256, ess_slots, band_id, mid_band,
                               b0_tx, b1_tx, ea_tx, mv_tx, sg_tx) == 0);
    mlc_ldpc_encode(0, b0_tx, b0_tx + 512);
    mlc_ldpc_encode(1, b1_tx, b1_tx + 896);
    assert(mlc_ldpc_syndrome_weight(0, b0_tx) == 0);
    assert(mlc_ldpc_syndrome_weight(1, b1_tx) == 0);
    mlc_map_symbols(b0_tx, b1_tx, ea_tx, mv_tx, sg_tx, band_id, mid_band, d_scale, n_syms, ai_tx, x_tx);

    // Prepare 16-CW batch (CW 15 gets NaN/Inf/out-of-band torture; CWs 0..14 clean; CW 1 gets Stage-2 slip)
    float *y_batch  = (float *)malloc((size_t)(n_cw * n_syms) * sizeof(float));
    float *s2_batch = (float *)malloc((size_t)(n_cw * n_syms) * sizeof(float));
    for (int c = 0; c < n_cw; c++) {
        memcpy(y_batch + c * n_syms, x_tx, (size_t)n_syms * sizeof(float));
        for (int i = 0; i < n_syms; i++) s2_batch[c * n_syms + i] = (0.55f / 1024.0f) * (0.55f / 1024.0f);
    }
    // Inject clean Stage-2 boundary slip on CW 1 sym 100
    y_batch[1 * n_syms + 100] = (float)(ai_tx[100] + 4.20) * d_scale[100];
    // Inject NaN / Inf / huge impulse on CW 15
    y_batch[15 * n_syms + 0] = NAN;
    y_batch[15 * n_syms + 1] = INFINITY;
    y_batch[15 * n_syms + 2] = -1e6f;

    uint8_t *b0_h = (uint8_t *)malloc((size_t)(n_cw * n_syms));
    uint8_t *b1_h = (uint8_t *)malloc((size_t)(n_cw * n_syms));
    uint8_t *ea_h = (uint8_t *)malloc((size_t)(n_cw * n_syms));
    uint8_t *mv_h = (uint8_t *)malloc((size_t)(n_cw * n_syms));
    uint8_t *sg_h = (uint8_t *)malloc((size_t)(n_cw * n_syms));
    int32_t *qu_h = (int32_t *)malloc((size_t)(n_cw * n_syms) * sizeof(int32_t));
    int32_t st0[16], st1[16], ci[32], ca[32];
    float cm[32];

    int32_t passed = mlc_decode_cw_batch(
        0, 1, n_cw, n_syms, y_batch, s2_batch, d_scale, band_id, mid_band, mbkt_band, lp,
        40, 1.0f, 40, 0.80f, 8,
        b0_h, b1_h, ea_h, mv_h, sg_h, qu_h, st0, st1, ci, ca, cm
    );
    assert(passed >= 15);
    assert(st0[0] > 0 && st1[0] > 0);
    assert(st0[1] > 0 && st1[1] > 0);

    // Clean CW 0 unpack
    int32_t sm = -1;
    assert(mlc_unpack_and_chase1(b0_h, 512, b1_h, 896, qu_h, ea_h, mv_h, sg_h,
                                 band_id, mid_band, n_syms, 256, ess_slots, ci, ca,
                                 pl_out, pl_len, &sm) == 0);
    assert(sm == 0 && memcmp(pl_in, pl_out, (size_t)pl_len) == 0);

    // Slipped CW 1 Chase-1 recovery
    sm = -1;
    assert(mlc_unpack_and_chase1(b0_h + n_syms, 512, b1_h + n_syms, 896, qu_h + n_syms,
                                 ea_h + n_syms, mv_h + n_syms, sg_h + n_syms,
                                 band_id, mid_band, n_syms, 256, ess_slots, ci + 2, ca + 2,
                                 pl_out, pl_len, &sm) == 0);
    assert(sm == 1 && memcmp(pl_in, pl_out, (size_t)pl_len) == 0);

    // Also test mlc_ldpc_decode_sp_batch directly on 8 threads
    float *llr_b = (float *)malloc((size_t)(n_cw * n_syms) * sizeof(float));
    for (int c = 0; c < n_cw; c++) {
        for (int i = 0; i < n_syms; i++) llr_b[c * n_syms + i] = b0_tx[i] ? -8.0f : 8.0f;
    }
    assert(mlc_ldpc_decode_sp_batch(0, n_cw, llr_b, b0_h, st0, 20, 1.0f, 8) == n_cw);

    // 3. Full M_CW=9216 AND M_CW=16384 8-thread mlc_encode_cws_batch + mlc_decode_cws_full_batch
    //    (exercising skip_mask freezing, PRBS+CRC32 crc_mode=1, in-thread Chase-1 + rollback, x_hat, NaN/Inf)
    const int geoms[2][6] = {
        {16, 16, 288, 4,  92,  96}, // M_CW = 9,216  (36 ESS blocks)
        {16, 16, 512, 4, 124, 128}, // M_CW = 16,384 (64 ESS blocks)
    };
    for (int g = 0; g < 2; g++) {
        int mb0 = geoms[g][0], kb0 = geoms[g][1], z0 = geoms[g][2];
        int mb1 = geoms[g][3], kb1 = geoms[g][4], z1 = geoms[g][5];
        int N_g = (mb0 + kb0) * z0;
        int K0_g = kb0 * z0, K1_g = kb1 * z1;
        int n_blks_g = N_g / 256;

        int32_t *Hg0 = (int32_t *)malloc((size_t)(mb0 * kb0) * sizeof(int32_t));
        int32_t *Hg1 = (int32_t *)malloc((size_t)(mb1 * kb1) * sizeof(int32_t));
        for (int i = 0; i < mb0 * kb0; i++) Hg0[i] = -1;
        for (int c = 0; c < kb0; c++) {
            Hg0[((c) % mb0) * kb0 + c] = (c * 17 + 3) % z0;
            Hg0[((c + 5) % mb0) * kb0 + c] = (c * 29 + 7) % z0;
            Hg0[((c + 11) % mb0) * kb0 + c] = (c * 43 + 11) % z0;
        }
        for (int i = 0; i < mb1 * kb1; i++) Hg1[i] = -1;
        for (int c = 0; c < kb1; c++) {
            Hg1[((c) & 3) * kb1 + c] = (c * 3 + 1) % z1;
            Hg1[((c + 1) & 3) * kb1 + c] = (c * 7 + 5) % z1;
            Hg1[((c + 2) & 3) * kb1 + c] = (c * 11 + 9) % z1;
        }
        assert(mlc_ldpc_init(4 + 2 * g, mb0, kb0, z0, Hg0) == 0);
        assert(mlc_ldpc_init(5 + 2 * g, mb1, kb1, z1, Hg1) == 0);
        free(Hg0); free(Hg1);

        int n_cws_g = 12;
        int cw_k_g = K0_g + K1_g + n_blks_g * k1 + N_g * 7;
        int cw_bytes_g = cw_k_g / 8;
        uint8_t *bid_g = (uint8_t *)calloc((size_t)N_g, 1);
        float *dsc_g = (float *)malloc((size_t)N_g * sizeof(float));
        for (int i = 0; i < N_g; i++) dsc_g[i] = 1.0f / 2048.0f;
        uint8_t mid_g[1] = {6};
        uint8_t mbkt_g[1] = {(uint8_t)ess_get_max_bkt(1)};
        int32_t bes_g[1] = {1};
        int32_t bnb_g[1] = {n_blks_g};

        uint8_t *info_g = (uint8_t *)calloc((size_t)(n_cws_g * cw_k_g), 1);
        uint8_t *prbs_g = (uint8_t *)malloc((size_t)(n_cws_g * cw_bytes_g));
        uint8_t *raw_g  = (uint8_t *)malloc((size_t)cw_bytes_g);
        uint8_t *crcm_g = (uint8_t *)malloc((size_t)n_cws_g);
        uint8_t *skip_g = (uint8_t *)calloc((size_t)n_cws_g, 1);
        for (int c = 0; c < n_cws_g; c++) {
            crcm_g[c] = 1;
            for (int bi = 0; bi < cw_bytes_g - 4; bi++) raw_g[bi] = (uint8_t)((c * 31 + bi * 17 + g) & 0xFF);
            uint32_t crc = mlc_crc32(raw_g, cw_bytes_g - 4);
            raw_g[cw_bytes_g - 4] = (uint8_t)(crc >> 24);
            raw_g[cw_bytes_g - 3] = (uint8_t)(crc >> 16);
            raw_g[cw_bytes_g - 2] = (uint8_t)(crc >> 8);
            raw_g[cw_bytes_g - 1] = (uint8_t)(crc & 0xFFu);
            for (int bi = 0; bi < cw_bytes_g; bi++) {
                uint8_t m = (uint8_t)((c * 13 + bi * 29 + 7) & 0xFF);
                prbs_g[c * cw_bytes_g + bi] = m;
                uint8_t scr = raw_g[bi] ^ m;
                uint8_t *dst = info_g + (size_t)c * (size_t)cw_k_g + ((size_t)bi << 3);
                for (int b = 0; b < 8; b++) dst[b] = (uint8_t)((scr >> (7 - b)) & 1u);
            }
        }
        float *x_g   = (float *)malloc((size_t)(n_cws_g * N_g) * sizeof(float));
        float *s2_g  = (float *)malloc((size_t)(n_cws_g * N_g) * sizeof(float));
        float *xh_g  = (float *)malloc((size_t)(n_cws_g * N_g) * sizeof(float));
        uint8_t *io_g = (uint8_t *)calloc((size_t)(n_cws_g * cw_k_g), 1);
        int32_t st0_g[12], st1_g[12], ee_g[12], cm_g[12], co_g[12];
        int32_t hist_g[1] = {-1};
        int32_t pair_g[24];
        for (int i = 0; i < 24; i++) pair_g[i] = 555;

        assert(mlc_encode_cws_batch(4 + 2 * g, 5 + 2 * g, n_cws_g, N_g, 256, 1,
                                    dsc_g, bid_g, mid_g, bes_g, bnb_g, cw_k_g, info_g, 8, x_g) == n_cws_g);
        for (int i = 0; i < n_cws_g * N_g; i++) s2_g[i] = (0.55f / 2048.0f) * (0.55f / 2048.0f);
        // CW 0 frozen; CW 1 gets 1-sym Stage-2 slip; CW 11 gets NaN/Inf torture
        skip_g[0] = 1; st0_g[0] = 777;
        x_g[1 * N_g + 500] += 4.20f / 2048.0f;
        x_g[11 * N_g + 0] = NAN;
        x_g[11 * N_g + 1] = INFINITY;

        int32_t ok_g = mlc_decode_cws_full_batch_diag(
            4 + 2 * g, 5 + 2 * g, n_cws_g, N_g, 256, 1, skip_g,
            x_g, s2_g, dsc_g, bid_g, mid_g, mbkt_g, lp, bes_g, bnb_g, cw_k_g,
            40, 1.0f, 40, 0.80f, 1, crcm_g, prbs_g, 8,
            io_g, xh_g, st0_g, st1_g, ee_g, cm_g, co_g, hist_g, pair_g
        );
        assert(st0_g[0] == 777 && pair_g[0] == 555 && pair_g[1] == 555); // frozen CW untouched!
        assert(ok_g >= 10 && co_g[1] == 1 && cm_g[1] == 1 && co_g[2] == 1 && cm_g[2] == 0);
        assert(hist_g[0] == 1 && pair_g[2] == 500 && pair_g[3] == -1 && pair_g[4] == -1 && pair_g[5] == -1);
        assert(memcmp(io_g + (size_t)1 * (size_t)cw_k_g, info_g + (size_t)1 * (size_t)cw_k_g, (size_t)(cw_bytes_g * 8)) == 0);
        assert(memcmp(io_g + (size_t)2 * (size_t)cw_k_g, info_g + (size_t)2 * (size_t)cw_k_g, (size_t)(cw_bytes_g * 8)) == 0);

        // Also test hist-only mode (chase_sym_pair_out == NULL) + ABI-compatible wrapper
        int32_t hist_only[1] = {-9};
        assert(mlc_decode_cws_full_batch_diag(
            4 + 2 * g, 5 + 2 * g, n_cws_g, N_g, 256, 1, skip_g,
            x_g, s2_g, dsc_g, bid_g, mid_g, mbkt_g, lp, bes_g, bnb_g, cw_k_g,
            40, 1.0f, 40, 0.80f, 1, crcm_g, prbs_g, 4,
            io_g, NULL, st0_g, st1_g, ee_g, cm_g, co_g, hist_only, NULL
        ) == ok_g);
        assert(hist_only[0] == 1);
        assert(mlc_decode_cws_full_batch(
            4 + 2 * g, 5 + 2 * g, n_cws_g, N_g, 256, 1, skip_g,
            x_g, s2_g, dsc_g, bid_g, mid_g, mbkt_g, lp, bes_g, bnb_g, cw_k_g,
            40, 1.0f, 40, 0.80f, 1, crcm_g, prbs_g, 4,
            io_g, NULL, st0_g, st1_g, ee_g, cm_g, co_g
        ) == ok_g);

        free(bid_g); free(dsc_g); free(info_g); free(prbs_g); free(raw_g);
        free(crcm_g); free(skip_g); free(x_g); free(s2_g); free(xh_g); free(io_g);
    }

    // 4. Thread-safe Kaiser-Sinc warper: 8 concurrent cold-cache outer threads x 4 inner threads
    //    + NaN/Inf/OOB/negative-tiny tq + invalid parameter checks
    const int64_t ks_n = 8192;
    double *ks_xm = (double *)malloc((size_t)ks_n * sizeof(double));
    double *ks_xs = (double *)malloc((size_t)ks_n * 2u * sizeof(double));
    double *ks_tq = (double *)malloc((size_t)ks_n * sizeof(double));
    for (int64_t i = 0; i < ks_n; i++) {
        ks_xm[i] = sin(0.07 * (double)i);
        ks_xs[i * 2]     = ks_xm[i];
        ks_xs[i * 2 + 1] = cos(0.05 * (double)i);
        ks_tq[i] = (double)i * (1.0 + 19e-6) - 0.125;
    }
    // Inject extreme edge & non-finite tq values
    ks_tq[0] = NAN;
    ks_tq[1] = INFINITY;
    ks_tq[2] = -INFINITY;
    ks_tq[3] = -1e15;
    ks_tq[4] = 1e15;
    ks_tq[5] = -1e-17;
    ks_tq[6] = 0.0;
    ks_tq[7] = (double)(ks_n - 1);

    pthread_t ks_th[8];
    KsSanWorkerArg ks_args[8];
    for (int t = 0; t < 8; t++) {
        ks_args[t].tid = t;
        ks_args[t].x_m = ks_xm;
        ks_args[t].x_s = ks_xs;
        ks_args[t].tq  = ks_tq;
        ks_args[t].n   = ks_n;
        ks_args[t].y_m_out = (double *)malloc((size_t)ks_n * sizeof(double));
        ks_args[t].y_s_out = (double *)malloc((size_t)ks_n * 2u * sizeof(double));
        assert(pthread_create(&ks_th[t], NULL, ks_san_concurrent_worker, &ks_args[t]) == 0);
    }
    for (int t = 0; t < 8; t++) {
        pthread_join(ks_th[t], NULL);
        for (int e = 0; e < 5; e++) {
            assert(ks_args[t].y_m_out[e] == 0.0);
            assert(ks_args[t].y_s_out[e * 2] == 0.0 && ks_args[t].y_s_out[e * 2 + 1] == 0.0);
        }
        assert(isfinite(ks_args[t].y_m_out[5]) && fabs(ks_args[t].y_m_out[6] - ks_xm[0]) < 1e-13);
        assert(fabs(ks_args[t].y_s_out[6 * 2] - ks_xs[0]) < 1e-13);
        assert(fabs(ks_args[t].y_s_out[6 * 2 + 1] - ks_xs[1]) < 1e-13);
    }
    // Threads with same cfg must match bit-for-bit
    assert(memcmp(ks_args[0].y_m_out, ks_args[3].y_m_out, (size_t)ks_n * sizeof(double)) == 0);
    assert(memcmp(ks_args[0].y_s_out, ks_args[3].y_s_out, (size_t)ks_n * 2u * sizeof(double)) == 0);
    // Invalid parameter rejection & n_out == 0
    assert(kaiser_sinc_warp_f64(ks_xm, ks_n, ks_tq, 0, 96, 256, 10.0, 4, ks_args[0].y_m_out) == 0);
    assert(kaiser_sinc_warp_f64(ks_xm, ks_n, ks_tq, ks_n, 95, 256, 10.0, 4, ks_args[0].y_m_out) == -1);
    assert(kaiser_sinc_warp_stereo_f64(ks_xs, ks_n, ks_tq, ks_n, 96, 256, -1.0, 4, ks_args[0].y_s_out) == -1);
    assert(kaiser_sinc_warp_stereo_f64(ks_xs, ks_n, ks_tq, ks_n, 96, 256, NAN, 4, ks_args[0].y_s_out) == -1);
    for (int t = 0; t < 8; t++) {
        free(ks_args[t].y_m_out);
        free(ks_args[t].y_s_out);
    }
    free(ks_xm); free(ks_xs); free(ks_tq);

    free(llr_b); free(y_batch); free(s2_batch);
    free(b0_h); free(b1_h); free(ea_h); free(mv_h); free(sg_h); free(qu_h);
    free(pl_in); free(pl_out);
    free(b0_tx); free(b1_tx); free(ea_tx); free(mv_tx); free(sg_tx); free(ai_tx); free(x_tx);
    for (int s = 0; s < 32; s++) ess_free(s);
    assert(ess_get_allocated_bytes() == 0);

    // 5. Phase C2 FL3 + FL1 Forced 32-Slot Concurrent LRU Eviction + Multi-Threaded CW Decode Stress Test!
    //    - Pin ONE 6.17 MB sweep table (N=256, L_max=6000) in slot 0, populate all 31 view slots 1..31
    //    - Assert total ESS table RAM <= 10 MB (exact 6.17 MB, 31x savings)
    //    - Construct 2-band M_CW=1024 with EXPLICIT cw_k_info % 8 != 0 (trailing bits preserved!)
    //    - Run 2 evictor threads + 6 concurrent worker threads (inline n_cws=1 packed, 4-CW packed,
    //      4-CW full_diag, encode_cws_batch, direct ess_encode/decode, Track-3 FP64 batch)
    //    - Free slot 0 while slots 1..15 remain live, verify refcount survival, then free all & assert 0 leaked bytes!
    int32_t L_max_st = 6000;
    int32_t *k_st = (int32_t *)malloc((size_t)(L_max_st + 1) * sizeof(int32_t));
    assert(k_st != NULL);
    assert(ess_init_sweep(0, 256, L_max_st, w, k_st) > 1100);
    int64_t base_ram = ess_get_allocated_bytes();
    assert(base_ram == (int64_t)(257 * (L_max_st + 1) * 4) && base_ram <= 10LL * 1024LL * 1024LL);

    int32_t L_fix0 = -1, L_fix1 = -1;
    for (int32_t Lc = 1500; Lc < 3500; Lc++) {
        if (L_fix0 < 0 && (k_st[Lc] & 7) == 6) L_fix0 = Lc;
        if (L_fix1 < 0 && (k_st[Lc] & 7) == 0) L_fix1 = Lc;
        if (L_fix0 > 0 && L_fix1 > 0) break;
    }
    assert(L_fix0 > 0 && L_fix1 > 0);
    for (int s = 1; s <= 31; s++) {
        int32_t Lt = (s <= 7) ? L_fix0 : ((s <= 15) ? L_fix1 : (700 + s * 140));
        assert(ess_init_from_sweep(s, 0, Lt) == k_st[Lt]);
    }
    assert(ess_get_allocated_bytes() == base_ram);

    uint8_t st_bid[1024];
    for (int i = 0; i < 1024; i++) st_bid[i] = (i < 256) ? 0u : 1u;
    uint8_t st_mid[2] = {6u, 5u};
    uint8_t st_mbkt[2] = {(uint8_t)ess_get_max_bkt(1), (uint8_t)ess_get_max_bkt(8)};
    float st_dsc[1024];
    double st_dsc64[1024];
    for (int i = 0; i < 1024; i++) {
        st_dsc[i] = (st_bid[i] == 0u) ? (1.0f / 2048.0f) : (1.0f / 1024.0f);
        st_dsc64[i] = 1.0 / (double)(1 << 15);
    }
    float st_lp[64];
    for (int b = 0; b < 2; b++) {
        for (int a = 0; a < 32; a++) st_lp[b * 32 + a] = (a <= st_mbkt[b]) ? -logf(32.0f) : -1e30f;
    }
    int32_t st_k_info = 512 + 896 + k_st[L_fix0] + 3 * k_st[L_fix1] + 256 * 7 + 768 * 6;
    assert((st_k_info & 7) == 6);
    int32_t st_cw_bytes = st_k_info >> 3;
    int32_t st_pk_bytes = (st_k_info + 7) >> 3;
    assert(st_pk_bytes == st_cw_bytes + 1);

    uint8_t *st_info = (uint8_t *)calloc((size_t)4 * (size_t)st_k_info, 1u);
    uint8_t *st_prbs = (uint8_t *)malloc((size_t)4 * (size_t)st_cw_bytes);
    uint8_t *st_exp_pk = (uint8_t *)calloc((size_t)4 * (size_t)st_pk_bytes, 1u);
    uint8_t *st_raw = (uint8_t *)malloc((size_t)st_cw_bytes);
    uint8_t  st_crcm[4] = {1u, 1u, 1u, 1u};
    for (int c = 0; c < 4; c++) {
        for (int bi = 0; bi < st_cw_bytes - 4; bi++) st_raw[bi] = (uint8_t)((c * 53 + bi * 11 + 3) & 0xFF);
        uint32_t crc = mlc_crc32(st_raw, st_cw_bytes - 4);
        st_raw[st_cw_bytes - 4] = (uint8_t)(crc >> 24);
        st_raw[st_cw_bytes - 3] = (uint8_t)(crc >> 16);
        st_raw[st_cw_bytes - 2] = (uint8_t)(crc >> 8);
        st_raw[st_cw_bytes - 1] = (uint8_t)(crc & 0xFFu);
        for (int bi = 0; bi < st_cw_bytes; bi++) {
            uint8_t m = (uint8_t)((c * 17 + bi * 31 + 9) & 0xFF);
            st_prbs[c * st_cw_bytes + bi] = m;
            uint8_t scr = st_raw[bi] ^ m;
            st_exp_pk[c * st_pk_bytes + bi] = scr;
            uint8_t *dst = st_info + (size_t)c * (size_t)st_k_info + ((size_t)bi << 3);
            for (int b = 0; b < 8; b++) dst[b] = (uint8_t)((scr >> (7 - b)) & 1u);
        }
        // Non-zero 6 trailing bits: 1,0,1,1,0,1 -> final packed byte 0xB4!
        static const uint8_t tail6[6] = {1, 0, 1, 1, 0, 1};
        memcpy(st_info + (size_t)c * (size_t)st_k_info + ((size_t)st_cw_bytes << 3), tail6, 6u);
        st_exp_pk[c * st_pk_bytes + st_cw_bytes] = 0xB4u;
    }
    free(st_raw);

    float *st_y  = (float *)malloc((size_t)4 * 1024u * sizeof(float));
    float *st_s2 = (float *)malloc((size_t)4 * 1024u * sizeof(float));
    int32_t st_bes_init[2] = {1, 8}, st_bnb_init[2] = {1, 3};
    assert(mlc_encode_cws_batch(0, 1, 4, 1024, 256, 2, st_dsc, st_bid, st_mid, st_bes_init, st_bnb_init, st_k_info, st_info, 4, st_y) == 4);
    for (int c = 0; c < 4; c++) {
        for (int i = 0; i < 1024; i++) {
            float sg = 0.58f * st_dsc[i];
            st_s2[c * 1024 + i] = sg * sg;
        }
    }
    // Inject deterministic 1-slip on CW 1 (band 0) and 2-slip on CW 2 (band 0 + band 1)
    st_y[1 * 1024 + 80]  += (st_y[1 * 1024 + 80]  < 0.0f ? 4.18f : -4.18f) * st_dsc[80];
    st_y[2 * 1024 + 90]  += (st_y[2 * 1024 + 90]  < 0.0f ? 4.18f : -4.18f) * st_dsc[90];
    st_y[2 * 1024 + 600] += (st_y[2 * 1024 + 600] < 0.0f ? 4.18f : -4.18f) * st_dsc[600];

    double *st_yf64 = (double *)calloc((size_t)2 * 1024u, sizeof(double));
    double *st_s2f64 = (double *)malloc((size_t)2 * 1024u * sizeof(double));
    for (int i = 0; i < 2048; i++) st_s2f64[i] = (0.55 * st_dsc64[0]) * (0.55 * st_dsc64[0]);

    _Atomic int32_t stop_stress;
    atomic_init(&stop_stress, 0);
    pthread_t ev_th[2], wk_th[6];
    EvictStressArg ev_args[2], wk_args[6];
    for (int i = 0; i < 2; i++) {
        memset(&ev_args[i], 0, sizeof(ev_args[i]));
        ev_args[i].stop_flag = &stop_stress;
        ev_args[i].sweep_slot = 0;
        ev_args[i].L_fixed0 = L_fix0;
        ev_args[i].L_fixed1 = L_fix1;
        ev_args[i].role = i;
        assert(pthread_create(&ev_th[i], NULL, fl3_evictor_worker, &ev_args[i]) == 0);
    }
    for (int i = 0; i < 6; i++) {
        memset(&wk_args[i], 0, sizeof(wk_args[i]));
        wk_args[i].stop_flag = &stop_stress;
        wk_args[i].sweep_slot = 0;
        wk_args[i].L_fixed0 = L_fix0;
        wk_args[i].L_fixed1 = L_fix1;
        wk_args[i].n_syms = 1024;
        wk_args[i].cw_k_info = st_k_info;
        wk_args[i].cw_bytes = st_cw_bytes;
        wk_args[i].packed_bytes = st_pk_bytes;
        wk_args[i].y_batch = st_y;
        wk_args[i].s2_batch = st_s2;
        wk_args[i].d_scale = st_dsc;
        wk_args[i].band_id = st_bid;
        wk_args[i].mid_band = st_mid;
        wk_args[i].mbkt_band = st_mbkt;
        wk_args[i].lp_2band = st_lp;
        wk_args[i].info_in = st_info;
        wk_args[i].prbs_in = st_prbs;
        wk_args[i].crcm_in = st_crcm;
        wk_args[i].exp_packed = st_exp_pk;
        wk_args[i].y_f64 = st_yf64;
        wk_args[i].s2_f64 = st_s2f64;
        wk_args[i].dsc_f64 = st_dsc64;
        wk_args[i].f64_cw_bytes = 2048;
        wk_args[i].role = i;
        assert(pthread_create(&wk_th[i], NULL, fl3_decode_stress_worker, &wk_args[i]) == 0);
    }
    for (int i = 0; i < 2; i++) pthread_join(ev_th[i], NULL);
    // Free parent sweep slot 0 WHILE all 6 worker threads are STILL decoding from derived views 1..31!
    ess_free(0);
    assert(ess_get_allocated_bytes() == base_ram);
    atomic_store_explicit(&stop_stress, 1, memory_order_release);
    int32_t tot_stress_ok = 0;
    for (int i = 0; i < 6; i++) {
        pthread_join(wk_th[i], NULL);
        assert(wk_args[i].ok_decodes > 0);
        tot_stress_ok += wk_args[i].ok_decodes;
    }
    for (int s = 0; s < 32; s++) ess_free(s);
    assert(ess_get_allocated_bytes() == 0);
    free(k_st); free(st_info); free(st_prbs); free(st_exp_pk);
    free(st_y); free(st_s2); free(st_yf64); free(st_s2f64);

    printf("SAN_SMOKE_OK (passed=%d/%d, chase1_mask=%d, M_CW=9216+16384_diag_8T_OK, KS_warp_8x4T_OK, FL3_32slot_evict_ram=%.2fMB_ok=%d_leak=0B)\n",
           passed, n_cw, sm, (double)base_ram / 1e6, tot_stress_ok);
    return 0;
}
"""


def run_bench_6_sanitizers() -> None:
    print("\n" + "=" * 100)
    print("[6/6] ASan + UBSan AND TSan Compilation & Native Zero-Error Smoke Test")
    print("=" * 100)
    cc = shutil.which("clang") or shutil.which("cc")
    assert cc, "clang not found"

    with tempfile.TemporaryDirectory(prefix="mlc_san_") as td:
        src_path = Path(td) / "smoke.c"
        src_path.write_text(_SAN_SMOKE_C)

        for label, san_flags in [
            ("ASan + UBSan", ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]),
            ("TSan (32-slot)", ["-fsanitize=thread"]),
        ]:
            bin_path = Path(td) / ("smoke_" + label.split()[0].lower())
            cmd = [
                cc, "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                "-fno-omit-frame-pointer", f"-I{HERE}",
            ] + san_flags + [str(src_path), "-o", str(bin_path), "-lm", "-lpthread"]
            subprocess.run(cmd, check=True)
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
            assert "SAN_SMOKE_OK" in proc.stdout, f"Smoke output missing marker: {proc.stdout}"
            assert proc.stderr.strip() == "", f"Sanitizer stderr non-empty:\n{proc.stderr}"
            print(f"  [PASS] {label:16s}: compiled (-Wall -Wextra -Werror) & executed -> {proc.stdout.strip()} (0 errors)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Speedcast v2.0.1 C99 MLC-MSD + N=256 BP-ESS + Kaiser-Sinc Benchmark Suite")
    ap.add_argument("--trials", type=int, default=32, help="Number of CWs per AWGN/multiband/Chase-1 test (default: 32)")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild libmlc_msd_ess.dylib")
    args = ap.parse_args()

    t_start = time.perf_counter()
    lib = compile_and_load(force_rebuild=args.rebuild)
    print(f"Loaded {DYLIB.name} cleanly (trials={args.trials}).")

    run_bench_1(lib)
    winner = run_bench_2(lib, trials=args.trials)
    run_bench_3(lib, winner=winner, trials=args.trials)
    run_bench_4(lib, winner=winner, trials=args.trials)
    run_bench_5_warper(lib)
    run_bench_6_sanitizers()

    print("\n" + "=" * 100)
    print(f"ALL 6/6 BENCHMARK & VERIFICATION GATES PASSED in {time.perf_counter() - t_start:.2f} s!")
    print("=" * 100)


if __name__ == "__main__":
    main()

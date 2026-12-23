#!/usr/bin/env python3
"""bench_16g_qam.py — Track-3 Verification & Kill-Test for FP64 mid=2..10 (4G / 16G / 64G-QAM)
and 384 kHz E1DA 9039S -> Cosmos ADCiso Heterogeneous 6-Slice Engine.

Usage:
  uv run --with numpy python3 bench_16g_qam.py [--trials 32] [--threads 8] [--rebuild]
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

M_CW = 16384
ESS_N = 256
ESS_BLKS = M_CW // ESS_N  # 64 ESS blocks / CW
ESS_A = 32
W_QUANT = np.array([int(round(((a + 0.5) ** 2 - 0.25) / 12.0)) for a in range(ESS_A)], dtype=np.int32)

C_U8P = ctypes.POINTER(ctypes.c_uint8)
C_U16P = ctypes.POINTER(ctypes.c_uint16)
C_I32P = ctypes.POINTER(ctypes.c_int32)
C_F32P = ctypes.POINTER(ctypes.c_float)
C_F64P = ctypes.POINTER(ctypes.c_double)


def qam_name(mid: int) -> str:
    bits_2d = 2 * (mid + 8)
    m2d = 1 << bits_2d
    if m2d >= 1 << 30:
        return f"{m2d >> 30}G-QAM"
    return f"{m2d >> 20}M-QAM"


def e2_bucket_exact(mid: int) -> np.ndarray:
    """Exact closed-form average squared odd integer in each of 32 ESS buckets for mid in [2..10]."""
    W = float(1 << (mid + 2))
    a = np.arange(ESS_A, dtype=np.float64)
    return ((2.0 * a + 1.0) * W) ** 2 + (W * W - 1.0) / 3.0


def load_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    if not C_SRC.exists():
        raise FileNotFoundError(f"Missing {C_SRC}")
    need = force_rebuild or (not DYLIB.exists()) or (C_SRC.stat().st_mtime > DYLIB.stat().st_mtime)
    if need:
        cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("No C compiler found")
        flags = [
            cc, "-O3", "-Wall", "-Wextra", "-Werror",
            "-fno-math-errno", "-fno-trapping-math",
            "-shared", "-fPIC", "-pthread",
        ]
        if sys.platform == "darwin":
            flags.append("-mcpu=native")
        tmp = DYLIB.with_suffix(f".{os.getpid()}.tmp{DYLIB.suffix}")
        subprocess.run(flags + [str(C_SRC), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, DYLIB)

    lib = ctypes.CDLL(str(DYLIB))

    lib.mlc_ldpc_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, C_I32P]
    lib.mlc_ldpc_init.restype = ctypes.c_int32
    lib.mlc_ldpc_encode.argtypes = [ctypes.c_int32, C_U8P, C_U8P]
    lib.mlc_ldpc_syndrome_weight.argtypes = [ctypes.c_int32, C_U8P]
    lib.mlc_ldpc_syndrome_weight.restype = ctypes.c_int32

    lib.ess_init_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, C_I32P, C_I32P]
    lib.ess_init_sweep.restype = ctypes.c_int32
    lib.ess_init_from_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.ess_init_from_sweep.restype = ctypes.c_int32
    lib.ess_get_marginal_from_sweep.argtypes = [ctypes.c_int32, ctypes.c_int32, C_F64P]
    lib.ess_get_marginal_from_sweep.restype = ctypes.c_int32
    lib.ess_get_max_bkt.argtypes = [ctypes.c_int32]
    lib.ess_get_max_bkt.restype = ctypes.c_int32
    lib.ess_encode.argtypes = [ctypes.c_int32, C_U8P, C_U8P]
    lib.ess_encode.restype = ctypes.c_int32

    lib.mlc_encode_pam_f64.argtypes = [
        C_U8P, C_U8P, C_U8P, C_U8P, C_U16P, C_U8P, C_U8P, C_F64P, ctypes.c_int32, C_F64P,
    ]
    lib.mlc_encode_pam_f64.restype = ctypes.c_int32
    lib.mlc_demap_l0_f64.argtypes = [
        C_F64P, C_F64P, C_F64P, C_U8P, C_U8P, C_F32P, ctypes.c_int32, C_F32P,
    ]
    lib.mlc_demap_l1_f64.argtypes = [
        C_F64P, C_F64P, C_F64P, C_U8P, C_U8P, C_F32P, C_U8P, ctypes.c_int32, C_F32P,
    ]
    lib.mlc_slice_upper_f64.argtypes = [
        C_F64P, C_F64P, C_F64P, C_U8P, C_U8P, C_U8P, C_U8P, C_U8P, ctypes.c_int32,
        C_U8P, C_U8P, C_U16P, C_F64P, ctypes.c_int32, C_I32P, C_I32P,
    ]
    lib.mlc_decode_batch_f64_mt.argtypes = [
        ctypes.c_int32, ctypes.c_int32, C_F64P, C_F64P, C_F64P, C_U8P, C_U8P, C_U8P, C_F32P,
        C_I32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
        ctypes.c_int32, ctypes.c_int32, C_U8P, C_F64P, C_I32P, C_I32P, C_I32P, C_U8P, C_U8P,
    ]
    lib.mlc_decode_batch_f64_mt.restype = ctypes.c_int32
    return lib


def build_girth6_qc(mb: int, kb: int, z_lift: int, col_wts: list[int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    H = np.full((mb, kb), -1, dtype=np.int32)
    base_rw, rem_rw = divmod(sum(col_wts), mb)
    row_rem = np.array([base_rw + (1 if r < rem_rw else 0) for r in range(mb)], dtype=np.int32)
    rmid = mb // 2
    pa_sh = 1 % z_lift
    used = {(r1, r2): set() for r1 in range(mb) for r2 in range(r1 + 1, mb)}
    used[(0, rmid)].add(pa_sh)
    used[(rmid, mb - 1)].add((-pa_sh) % z_lift)
    used[(0, mb - 1)].add(0)
    for r in range(mb - 1):
        used[(r, r + 1)].add(0)

    for c in np.argsort(-np.array(col_wts)):
        wt = col_wts[int(c)]
        rows = sorted(int(r) for r in np.lexsort((rng.random(mb), -row_rem))[:wt])
        for r in rows:
            row_rem[r] -= 1
        for _ in range(2000):
            shifts = [int(rng.integers(0, z_lift)) for _ in range(wt)]
            if all(
                (shifts[i] - shifts[j]) % z_lift not in used[(rows[i], rows[j])]
                for i in range(wt) for j in range(i + 1, wt)
            ):
                for i, r in enumerate(rows):
                    H[r, int(c)] = shifts[i]
                for i in range(wt):
                    for j in range(i + 1, wt):
                        used[(rows[i], rows[j])].add((shifts[i] - shifts[j]) % z_lift)
                break
        else:
            raise RuntimeError(f"Girth-6 failed at col={c}")
    return np.ascontiguousarray(H, dtype=np.int32)


def count_4cycles(mb: int, kb: int, z_lift: int, H_data: np.ndarray) -> int:
    rmid = mb // 2
    pa_sh = 1 % z_lift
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
                    d = (s1 - s2) % z_lift
                    cycles += seen.get(d, 0)
                    seen[d] = seen.get(d, 0) + 1
    return cycles


def design_ess_band_sweep(
    lib: ctypes.CDLL,
    sweep_slot: int,
    k_by_L: np.ndarray,
    dst_slot: int,
    mid: int,
    target_h: float,
) -> dict:
    """Instant O(1) ESS band design via single-pass sweep + exact analytical marginal (zero MC noise!)."""
    target_k = int(round(target_h * ESS_N))
    idx = int(np.searchsorted(k_by_L, target_k, side="left"))
    L_sel = int(np.clip(idx, 1, len(k_by_L) - 1))
    k_bits = int(lib.ess_init_from_sweep(dst_slot, sweep_slot, L_sel))
    assert k_bits > 0, f"ess_init_from_sweep failed for L={L_sel}"

    p = np.zeros(ESS_A, dtype=np.float64)
    assert int(lib.ess_get_marginal_from_sweep(sweep_slot, L_sel, p.ctypes.data_as(C_F64P))) == 0
    e2 = float(np.sum(p * e2_bucket_exact(mid)))
    max_bkt = int(lib.ess_get_max_bkt(dst_slot))
    lp = np.where(p > 0.0, np.log(np.maximum(p, 1e-300)), -1e30).astype(np.float32)
    return {
        "slot": dst_slot,
        "mid": mid,
        "L": L_sel,
        "k_bits": k_bits,
        "h_ess": k_bits / float(ESS_N),
        "e2": e2,
        "d_scale": 1.0 / math.sqrt(e2),
        "max_bkt": max_bkt,
        "p": p,
        "log_prior": np.ascontiguousarray(lp, dtype=np.float32),
    }


def make_cw(
    lib: ctypes.CDLL,
    rng: np.random.Generator,
    l0_k: int,
    l1_k: int,
    band_cfgs: list[dict],
    n_blks_per_band: list[int],
    d_scale: np.ndarray,
    band_id: np.ndarray,
    mid_bits_band: np.ndarray,
    cw_bytes: int,
) -> tuple[bytes, np.ndarray]:
    body = rng.bytes(cw_bytes - 4)
    crc = struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    cw_raw = body + crc
    bits = np.unpackbits(np.frombuffer(cw_raw, dtype=np.uint8))
    p = 0

    u0 = np.ascontiguousarray(bits[p : p + l0_k], dtype=np.uint8)
    p += l0_k
    p0 = np.empty(M_CW - l0_k, dtype=np.uint8)
    lib.mlc_ldpc_encode(0, u0.ctypes.data_as(C_U8P), p0.ctypes.data_as(C_U8P))
    b0 = np.ascontiguousarray(np.concatenate([u0, p0]), dtype=np.uint8)

    u1 = np.ascontiguousarray(bits[p : p + l1_k], dtype=np.uint8)
    p += l1_k
    p1 = np.empty(M_CW - l1_k, dtype=np.uint8)
    lib.mlc_ldpc_encode(1, u1.ctypes.data_as(C_U8P), p1.ctypes.data_as(C_U8P))
    b1 = np.ascontiguousarray(np.concatenate([u1, p1]), dtype=np.uint8)

    ess_amps = np.empty(M_CW, dtype=np.uint8)
    spos = 0
    for nb, cfg in zip(n_blks_per_band, band_cfgs):
        kb, sl = cfg["k_bits"], cfg["slot"]
        for _ in range(nb):
            eb = np.ascontiguousarray(bits[p : p + kb], dtype=np.uint8)
            p += kb
            blk = np.empty(ESS_N, dtype=np.uint8)
            assert int(lib.ess_encode(sl, eb.ctypes.data_as(C_U8P), blk.ctypes.data_as(C_U8P))) == 0
            ess_amps[spos : spos + ESS_N] = blk
            spos += ESS_N

    sgn = np.ascontiguousarray(bits[p : p + M_CW], dtype=np.uint8)
    p += M_CW
    mid_u = np.empty(M_CW, dtype=np.uint16)
    spos = 0
    for nb, cfg in zip(n_blks_per_band, band_cfgs):
        md = cfg["mid"]
        n_s = nb * ESS_N
        if p + n_s * md <= len(bits):
            seg = bits[p : p + n_s * md]
        else:
            rem = bits[p:]
            seg = np.concatenate([rem, np.zeros(n_s * md - len(rem), dtype=np.uint8)])
        p += n_s * md
        mat = seg.reshape(n_s, md).astype(np.uint16)
        w = 1 << np.arange(md - 1, -1, -1, dtype=np.uint16)
        mid_u[spos : spos + n_s] = (mat * w[None, :]).sum(axis=1).astype(np.uint16)
        spos += n_s

    x_tx = np.empty(M_CW, dtype=np.float64)
    assert int(lib.mlc_encode_pam_f64(
        b0.ctypes.data_as(C_U8P), b1.ctypes.data_as(C_U8P), sgn.ctypes.data_as(C_U8P),
        ess_amps.ctypes.data_as(C_U8P), mid_u.ctypes.data_as(C_U16P),
        band_id.ctypes.data_as(C_U8P), mid_bits_band.ctypes.data_as(C_U8P),
        d_scale.ctypes.data_as(C_F64P), M_CW, x_tx.ctypes.data_as(C_F64P),
    )) == 0
    return cw_raw, x_tx


def run_sanitizers_track3() -> None:
    """Compile & run native ASan+UBSan and TSan C smoke test across 8T FP64 mid=8..10."""
    smoke_c = r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include "mlc_msd_ess.c"

static void pack_bits_msb(const uint8_t *raw, int32_t n_bytes, uint8_t *bits_out) {
    for (int32_t i = 0; i < n_bytes; i++) {
        uint8_t v = raw[i];
        for (int b = 0; b < 8; b++) bits_out[(size_t)i * 8u + (size_t)b] = (uint8_t)((v >> (7 - b)) & 1u);
    }
}

int main(void) {
    // 1. Single-pass sweep ESS for N=256
    int32_t w[32];
    for (int a = 0; a < 32; a++) {
        double e = (a + 0.5) * (a + 0.5) - 0.25;
        w[a] = (int32_t)floor(e / 12.0 + 0.5);
    }
    int32_t L_max = 3000;
    int32_t *k_by_L = (int32_t *)malloc((size_t)(L_max + 1) * sizeof(int32_t));
    assert(k_by_L != NULL);
    assert(ess_init_sweep(0, 256, L_max, w, k_by_L) > 1000);
    int32_t k_e1 = ess_init_from_sweep(1, 0, 1500);
    int32_t k_e2 = ess_init_from_sweep(2, 0, 900);
    assert(k_e1 > 900 && k_e2 > 700);
    free(k_by_L);

    // 2. Clean girth-6 QC-IRA pair (N = 1024, 4 ESS blocks, Z = 64 -> guaranteed 0 4-cycles!)
    int32_t H0[8 * 8];
    for (int i = 0; i < 64; i++) H0[i] = -1;
    for (int c = 0; c < 8; c++) {
        H0[((c) & 7) * 8 + c]       = (c * 5 + 2) % 64;
        H0[((c + 2) & 7) * 8 + c]   = (c * 11 + 7) % 64;
        H0[((c + 5) & 7) * 8 + c]   = (c * 19 + 13) % 64;
    }
    assert(mlc_ldpc_init(0, 8, 8, 64, H0) == 0);

    int32_t H1[4 * 12];
    for (int i = 0; i < 48; i++) H1[i] = -1;
    for (int c = 0; c < 12; c++) {
        H1[((c) & 3) * 12 + c]      = (c * 3 + 2) % 64;
        H1[((c + 1) & 3) * 12 + c]  = (c * 11 + 7) % 64;
        H1[((c + 2) & 3) * 12 + c]  = (c * 23 + 17) % 64;
    }
    assert(mlc_ldpc_init(1, 4, 12, 64, H1) == 0);

    // 3. Test 3 heterogeneous bands: mid = {8, 9, 10} (4G, 16G, 64G-QAM) across 4 ESS blocks (N=1024)
    const int32_t m_cw = 1024;
    const int32_t n_blks = 4;
    const int32_t k0 = 512, k1 = 768;
    const int32_t n_cws = 16;
    uint8_t mid_band[3]  = {8, 9, 10};
    uint8_t mbkt_band[3] = {(uint8_t)ess_get_max_bkt(1), (uint8_t)ess_get_max_bkt(1), (uint8_t)ess_get_max_bkt(2)};
    int32_t eslots[4]    = {1, 1, 2, 2};
    uint8_t band_id[1024];
    double  d_scale[1024];
    double  s2_vec[1024];
    for (int i = 0; i < m_cw; i++) {
        int b = (i < 256) ? 0 : ((i < 512) ? 1 : 2);
        band_id[i] = (uint8_t)b;
        int md = mid_band[b];
        d_scale[i] = 1.0 / (double)(1 << (md + 6));
        double sig = 0.56 * d_scale[i];
        s2_vec[i] = sig * sig;
    }
    float lp[3 * 32];
    for (int b = 0; b < 3; b++) {
        for (int a = 0; a < 32; a++) lp[b * 32 + a] = (a <= mbkt_band[b]) ? -logf(32.0f) : -1e30f;
    }

    int32_t k_ess_tot = 2 * k_e1 + 2 * k_e2;
    int32_t mid_tot = 256 * 8 + 256 * 9 + 512 * 10;
    int32_t cw_bytes = (k0 + k1 + k_ess_tot + m_cw + mid_tot) / 8;

    uint8_t *raw_all = (uint8_t *)malloc((size_t)n_cws * (size_t)cw_bytes);
    double  *y_all   = (double *)malloc((size_t)n_cws * (size_t)m_cw * sizeof(double));
    double  *s2_all  = (double *)malloc((size_t)n_cws * (size_t)m_cw * sizeof(double));
    uint8_t *bits_cw = (uint8_t *)calloc((size_t)cw_bytes * 8u + 64u, 1u);
    uint8_t  b0[1024], b1[1024], sgn[1024], eamp[1024];
    uint16_t mid_u[1024];

    for (int c = 0; c < n_cws; c++) {
        uint8_t *rcw = raw_all + (size_t)c * (size_t)cw_bytes;
        for (int i = 0; i < cw_bytes - 4; i++) rcw[i] = (uint8_t)((c * 41 + i * 19 + 7) & 0xFF);
        uint32_t crc = mlc_crc32(rcw, cw_bytes - 4);
        rcw[cw_bytes - 4] = (uint8_t)(crc >> 24);
        rcw[cw_bytes - 3] = (uint8_t)(crc >> 16);
        rcw[cw_bytes - 2] = (uint8_t)(crc >> 8);
        rcw[cw_bytes - 1] = (uint8_t)(crc & 0xFFu);
        pack_bits_msb(rcw, cw_bytes, bits_cw);

        int32_t pos = 0;
        memcpy(b0, bits_cw + pos, (size_t)k0); pos += k0;
        mlc_ldpc_encode(0, b0, b0 + k0);
        memcpy(b1, bits_cw + pos, (size_t)k1); pos += k1;
        mlc_ldpc_encode(1, b1, b1 + k1);
        for (int bi = 0; bi < n_blks; bi++) {
            assert(ess_encode(eslots[bi], bits_cw + pos, eamp + bi * 256) == 0);
            pos += ess_get_k_bits(eslots[bi]);
        }
        memcpy(sgn, bits_cw + pos, (size_t)m_cw); pos += m_cw;
        for (int s = 0; s < m_cw; s++) {
            int md = mid_band[band_id[s]];
            uint16_t v = 0;
            for (int k = 0; k < md; k++) v = (uint16_t)((v << 1) | (bits_cw[pos++] & 1u));
            mid_u[s] = v;
        }
        double *ycw = y_all + (size_t)c * (size_t)m_cw;
        assert(mlc_encode_pam_f64(b0, b1, sgn, eamp, mid_u, band_id, mid_band, d_scale, m_cw, ycw) == 0);
        memcpy(s2_all + (size_t)c * (size_t)m_cw, s2_vec, (size_t)m_cw * sizeof(double));
    }

    // CW 1: 1-slip in 64G-QAM band; CW 2: 2-slip across 16G + 64G bands;
    // CW 3: 3-slip unrecoverable (rollback!); CW 15: NaN/Inf/+-1e9 torture
    #define INJECT_SLIP(cw_, sym_, off_) do { \
        double *yp_ = &y_all[(cw_) * m_cw + (sym_)]; \
        *yp_ += ((*yp_ < 0.0) ? (off_) : -(off_)) * d_scale[(sym_)]; \
    } while (0)
    INJECT_SLIP(1, 700, 4.18);
    INJECT_SLIP(2, 300, 4.16);
    INJECT_SLIP(2, 700, 4.20);
    INJECT_SLIP(3, 100, 4.18);
    INJECT_SLIP(3, 400, 4.18);
    INJECT_SLIP(3, 700, 4.18);
    #undef INJECT_SLIP
    y_all[15 * m_cw + 0] = NAN;
    y_all[15 * m_cw + 1] = INFINITY;
    y_all[15 * m_cw + 2] = -INFINITY;
    y_all[15 * m_cw + 3] = 1e9;
    y_all[15 * m_cw + 4] = -1e9;

    uint8_t *out_b = (uint8_t *)malloc((size_t)n_cws * (size_t)cw_bytes);
    double  *xh    = (double *)malloc((size_t)n_cws * (size_t)m_cw * sizeof(double));
    int32_t st0[16], st1[16], ee[16];
    uint8_t cok[16], ch1[16];

    assert(mlc_decode_batch_f64_mt(
        0, 1, y_all, s2_all, d_scale, band_id, mid_band, mbkt_band, lp,
        eslots, 256, n_cws, cw_bytes, 40, 40, 0.90f, 0.85f, 1, 8,
        out_b, xh, st0, st1, ee, cok, ch1
    ) == 0);

    assert(cok[0] == 1 && ch1[0] == 0);
    assert(cok[1] == 1 && (ch1[1] == 1 || ch1[1] == 2));
    assert(cok[2] == 1 && ch1[2] == 3);
    assert(cok[3] == 0 && ch1[3] == 0);
    for (int c = 0; c <= 2; c++) {
        assert(memcmp(out_b + (size_t)c * (size_t)cw_bytes, raw_all + (size_t)c * (size_t)cw_bytes, (size_t)cw_bytes) == 0);
    }
    for (int i = 0; i < n_cws * m_cw; i++) assert(isfinite(xh[i]));

    // Verify invalid mid rejection & NULL safety
    uint8_t bad_mid[1] = {11};
    assert(mlc_encode_pam_f64(b0, b1, sgn, eamp, mid_u, band_id, bad_mid, d_scale, 1, y_all) == -1);
    assert(mlc_decode_batch_f64_mt(0, 1, y_all, s2_all, d_scale, band_id, mid_band, mbkt_band, lp,
                                   eslots, 256, 0, cw_bytes, 40, 40, 0.90f, 0.85f, 1, 8,
                                   out_b, NULL, st0, st1, ee, cok, ch1) == -1);

    free(raw_all); free(y_all); free(s2_all); free(bits_cw); free(out_b); free(xh);
    ess_free(0); ess_free(1); ess_free(2);
    printf("TRACK3_SAN_OK (mid=8..10_8T, ch1_1slip=%u, ch1_2slip=%u, ch1_3slip_rb=%u)\n",
           (unsigned)ch1[1], (unsigned)ch1[2], (unsigned)ch1[3]);
    return 0;
}
"""
    cc = shutil.which("clang") or shutil.which("cc")
    assert cc, "clang not found"
    with tempfile.TemporaryDirectory(prefix="mlc_t3_san_") as td:
        src_path = Path(td) / "smoke_t3.c"
        src_path.write_text(smoke_c)
        for label, san_flags in [
            ("ASan + UBSan", ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]),
            ("TSan (8-thread)", ["-fsanitize=thread"]),
        ]:
            bin_path = Path(td) / ("smoke_" + label.split()[0].lower())
            cmd = [
                cc, "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                "-fno-omit-frame-pointer", f"-I{HERE}",
            ] + san_flags + [str(src_path), "-o", str(bin_path), "-lm", "-pthread"]
            subprocess.run(cmd, check=True)
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
            assert "TRACK3_SAN_OK" in proc.stdout, f"Missing marker: {proc.stdout}"
            assert proc.stderr.strip() == "", f"Sanitizer stderr:\n{proc.stderr}"
            print(f"  [PASS] {label:16s}: compiled (-Wall -Wextra -Werror) & executed -> {proc.stdout.strip()} (0 errors)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Track-3 FP64 mid=2..10 (4G/16G/64G-QAM) & 384 kHz Verification Suite")
    ap.add_argument("--trials", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    lib = load_lib(force_rebuild=args.rebuild)
    rng = np.random.default_rng(20261223)

    # Single-pass L_max ESS sweep (replaces 16x binary search!)
    L_max = 6000
    k_by_L = np.zeros(L_max + 1, dtype=np.int32)
    t_sw = time.perf_counter()
    k_max = int(lib.ess_init_sweep(0, ESS_N, L_max, W_QUANT.ctypes.data_as(C_I32P), k_by_L.ctypes.data_as(C_I32P)))
    sw_ms = (time.perf_counter() - t_sw) * 1e3
    assert k_max > 1200

    # Init Hub-B R0=1/2 (16x16, Z=512) and R1=31/32 (4x124, Z=128) -> M_CW = 16,384 (girth >= 6 verified!)
    H0 = build_girth6_qc(16, 16, 512, [14, 14, 14, 6] + [3] * 12, seed=301)
    H1 = build_girth6_qc(4, 124, 128, [3] * 124, seed=302)
    assert count_4cycles(16, 16, 512, H0) == 0, "H0 has 4-cycles!"
    assert count_4cycles(4, 124, 128, H1) == 0, "H1 has 4-cycles!"
    assert int(lib.mlc_ldpc_init(0, 16, 16, 512, H0.ctypes.data_as(C_I32P))) == 0
    assert int(lib.mlc_ldpc_init(1, 4, 124, 128, H1.ctypes.data_as(C_I32P))) == 0
    l0_k, l1_k = 16 * 512, 124 * 128

    print("=" * 114)
    print("TRACK-3 KILL-TEST: C99 FP64 MLC-MSD + N=256 BP-ESS (mid=2..10: 1M -> 4G / 16G / 64G-QAM, M_CW=16,384)")
    print(f"Loaded {DYLIB.name} | Single-pass ESS sweep L_max={L_max}: {sw_ms:.1f} ms | Hub-B R0=1/2 + R1=31/32 girth>=6 (0 4-cycles)")
    print("=" * 114)

    # =========================================================================
    # [1/4] Canonical Bijection & Clamp Safety across ALL mid = 2..10
    # =========================================================================
    print("\n[1/4] Canonical Bijection, Bucket Alignment & Outlier Clamp Safety across mid=2..10 (1M-QAM .. 64G-QAM):")
    max_rt_err = 0.0
    for mid in range(2, 11):
        ns = 2048
        b0 = np.ascontiguousarray(rng.integers(0, 2, ns, dtype=np.uint8))
        b1 = np.ascontiguousarray(rng.integers(0, 2, ns, dtype=np.uint8))
        sg = np.ascontiguousarray(rng.integers(0, 2, ns, dtype=np.uint8))
        ea = np.ascontiguousarray(rng.integers(0, 32, ns, dtype=np.uint8))
        md = np.ascontiguousarray(rng.integers(0, 1 << mid, ns, dtype=np.uint16))
        bid = np.zeros(ns, dtype=np.uint8)
        mbb = np.array([mid], dtype=np.uint8)
        mx = np.array([31], dtype=np.uint8)
        ds_val = 1.0 / math.sqrt(float(np.mean(e2_bucket_exact(mid))))
        ds = np.full(ns, ds_val, dtype=np.float64)
        x = np.empty(ns, dtype=np.float64)
        assert int(lib.mlc_encode_pam_f64(
            b0.ctypes.data_as(C_U8P), b1.ctypes.data_as(C_U8P), sg.ctypes.data_as(C_U8P),
            ea.ctypes.data_as(C_U8P), md.ctypes.data_as(C_U16P), bid.ctypes.data_as(C_U8P),
            mbb.ctypes.data_as(C_U8P), ds.ctypes.data_as(C_F64P), ns, x.ctypes.data_as(C_F64P),
        )) == 0
        # Verify exact bucket alignment: (|a_int| - 1) >> (mid + 3) == ess_amp
        a_int = np.rint(x / ds).astype(np.int64)
        bkt_chk = (np.abs(a_int) - 1) >> (mid + 3)
        assert np.array_equal(bkt_chk, ea), f"Bucket alignment failed for mid={mid}!"

        sg2, ea2, md2, x2 = np.empty_like(sg), np.empty_like(ea), np.empty_like(md), np.empty_like(x)
        lib.mlc_slice_upper_f64(
            x.ctypes.data_as(C_F64P), None, ds.ctypes.data_as(C_F64P), bid.ctypes.data_as(C_U8P),
            mbb.ctypes.data_as(C_U8P), mx.ctypes.data_as(C_U8P), b0.ctypes.data_as(C_U8P), b1.ctypes.data_as(C_U8P),
            ns, sg2.ctypes.data_as(C_U8P), ea2.ctypes.data_as(C_U8P), md2.ctypes.data_as(C_U16P),
            x2.ctypes.data_as(C_F64P), 0, None, None,
        )
        assert np.array_equal(sg, sg2) and np.array_equal(ea, ea2) and np.array_equal(md, md2)
        err = float(np.max(np.abs(x - x2)))
        max_rt_err = max(max_rt_err, err)
        assert err < 1e-15, f"Round-trip err={err:.3e} >= 1e-15 at mid={mid}"

    # Verify NaN / ±Inf / ±1e9 clamp safety at mid=10 (demap L0, L1, AND slice_upper_f64)
    bad_y = np.array([math.nan, math.inf, -math.inf, 1e9, -1e9], dtype=np.float64)
    bad_s2 = np.array([1e-10, 1e-10, math.nan, 1e-10, 1e-10], dtype=np.float64)
    bid5 = np.zeros(5, dtype=np.uint8)
    mbb5 = np.array([10], dtype=np.uint8)
    mx5 = np.array([25], dtype=np.uint8)
    ds5 = np.full(5, 1e-5, dtype=np.float64)
    z5 = np.zeros(5, dtype=np.uint8)
    lp5 = np.zeros(32, dtype=np.float32)
    l0_5 = np.empty(5, dtype=np.float32)
    l1_5 = np.empty(5, dtype=np.float32)
    sg5 = np.empty(5, dtype=np.uint8)
    ea5 = np.empty(5, dtype=np.uint8)
    md5 = np.empty(5, dtype=np.uint16)
    xh5 = np.empty(5, dtype=np.float64)
    lib.mlc_demap_l0_f64(bad_y.ctypes.data_as(C_F64P), bad_s2.ctypes.data_as(C_F64P), ds5.ctypes.data_as(C_F64P), bid5.ctypes.data_as(C_U8P), mbb5.ctypes.data_as(C_U8P), lp5.ctypes.data_as(C_F32P), 5, l0_5.ctypes.data_as(C_F32P))
    lib.mlc_demap_l1_f64(bad_y.ctypes.data_as(C_F64P), bad_s2.ctypes.data_as(C_F64P), ds5.ctypes.data_as(C_F64P), bid5.ctypes.data_as(C_U8P), mbb5.ctypes.data_as(C_U8P), lp5.ctypes.data_as(C_F32P), z5.ctypes.data_as(C_U8P), 5, l1_5.ctypes.data_as(C_F32P))
    lib.mlc_slice_upper_f64(bad_y.ctypes.data_as(C_F64P), bad_s2.ctypes.data_as(C_F64P), ds5.ctypes.data_as(C_F64P), bid5.ctypes.data_as(C_U8P), mbb5.ctypes.data_as(C_U8P), mx5.ctypes.data_as(C_U8P), z5.ctypes.data_as(C_U8P), z5.ctypes.data_as(C_U8P), 5, sg5.ctypes.data_as(C_U8P), ea5.ctypes.data_as(C_U8P), md5.ctypes.data_as(C_U16P), xh5.ctypes.data_as(C_F64P), 0, None, None)
    assert np.all(l0_5 == 0.0) and np.all(l1_5 == 0.0)
    assert int(ea5.max()) <= 25 and np.all(np.isfinite(xh5))
    # Invalid mid guard
    for bad_m in (1, 11):
        bm = np.array([bad_m], dtype=np.uint8)
        assert int(lib.mlc_encode_pam_f64(z5.ctypes.data_as(C_U8P), z5.ctypes.data_as(C_U8P), z5.ctypes.data_as(C_U8P), z5.ctypes.data_as(C_U8P), md5.ctypes.data_as(C_U16P), bid5.ctypes.data_as(C_U8P), bm.ctypes.data_as(C_U8P), ds5.ctypes.data_as(C_F64P), 1, xh5.ctypes.data_as(C_F64P))) == -1
    print(f"  [PASS] All 9 orders mid=2..10 (1M-QAM .. 64G-QAM, 262,144-PAM=36 b/2D): max_rt_err={max_rt_err:.2e} (<1e-15), bucket align exact, NaN/±Inf/±1e9 clamped <= max_bkt=25.")

    # =========================================================================
    # [2/4] Pure-Python Brute-Force FP64 Log-MAP Parity (90–105 dB)
    # =========================================================================
    print("\n[2/4] Pure-Python Brute-Force FP64 Log-MAP Parity (4G @ 90 dB, 16G @ 95 dB, 64G @ 100/102/105 dB):")
    for name, mid, snr_db in [
        ("4G-QAM  (mid=8)",  8,  90.0),
        ("16G-QAM (mid=9)",  9,  95.0),
        ("64G-QAM (mid=10)", 10, 100.0),
        ("64G-QAM (mid=10)", 10, 102.0),
        ("64G-QAM (mid=10)", 10, 105.0),
    ]:
        cfg = design_ess_band_sweep(lib, 0, k_by_L, 1, mid, 4.05)
        ns = 128
        s2 = 10.0 ** (-snr_db / 10.0)
        ds = cfg["d_scale"]
        a_max = (1 << (mid + 8)) - 1
        k_true = rng.integers(0, a_max + 1, size=ns)
        y = (2 * k_true - a_max).astype(np.float64) * ds + rng.normal(0.0, math.sqrt(s2), size=ns)
        bid = np.zeros(ns, dtype=np.uint8)
        mbb = np.array([mid], dtype=np.uint8)
        ds_v = np.full(ns, ds, dtype=np.float64)
        s2_v = np.full(ns, s2, dtype=np.float64)
        l0_c = np.empty(ns, dtype=np.float32)
        l1_c = np.empty(ns, dtype=np.float32)
        b0_v = (k_true & 1).astype(np.uint8)
        lib.mlc_demap_l0_f64(y.ctypes.data_as(C_F64P), s2_v.ctypes.data_as(C_F64P), ds_v.ctypes.data_as(C_F64P), bid.ctypes.data_as(C_U8P), mbb.ctypes.data_as(C_U8P), cfg["log_prior"].ctypes.data_as(C_F32P), ns, l0_c.ctypes.data_as(C_F32P))
        lib.mlc_demap_l1_f64(y.ctypes.data_as(C_F64P), s2_v.ctypes.data_as(C_F64P), ds_v.ctypes.data_as(C_F64P), bid.ctypes.data_as(C_U8P), mbb.ctypes.data_as(C_U8P), cfg["log_prior"].ctypes.data_as(C_F32P), b0_v.ctypes.data_as(C_U8P), ns, l1_c.ctypes.data_as(C_F32P))

        lp64 = cfg["log_prior"].astype(np.float64)
        l0_ref, l1_ref = np.zeros(ns), np.zeros(ns)
        for i in range(ns):
            ks = np.arange(max(0, int(k_true[i]) - 100), min(a_max, int(k_true[i]) + 100) + 1)
            av = 2 * ks - a_max
            bkts = (np.abs(av) - 1) >> (mid + 3)
            pr = lp64[bkts]
            ok = pr > -1e20
            ks, av, pr = ks[ok], av[ok], pr[ok]
            ms = -((y[i] / ds - av) ** 2) * (ds * ds / (2.0 * s2)) + pr
            m0 = ms[(ks & 1) == 0]
            m1 = ms[(ks & 1) == 1]

            def lse(v: np.ndarray) -> float:
                mx_v = float(np.max(v))
                return mx_v + math.log(float(np.sum(np.exp(v - mx_v))))

            l0_ref[i] = np.clip(lse(m0) - lse(m1), -28.0, 28.0) if (len(m0) and len(m1)) else 0.0
            sel = (ks & 1) == b0_v[i]
            js = ks[sel] >> 1
            ms1 = ms[sel]
            m10 = ms1[(js & 1) == 0]
            m11 = ms1[(js & 1) == 1]
            l1_ref[i] = np.clip(lse(m10) - lse(m11), -28.0, 28.0) if (len(m10) and len(m11)) else 0.0

        err0 = float(np.max(np.abs(l0_c - l0_ref)))
        err1 = float(np.max(np.abs(l1_c - l1_ref)))
        flips = int(np.sum((l0_c < 0) != (l0_ref < 0)) + np.sum((l1_c < 0) != (l1_ref < 0)))
        # Measure FP32 quantization jitter at this SNR to illustrate why FP64 is mandatory
        fp32_int_err = float(np.max(np.abs(y.astype(np.float32).astype(np.float64) - y)) / ds)
        assert err0 < 1e-4 and err1 < 1e-4 and flips == 0, f"Parity fail {name} @ {snr_db}: err0={err0}, err1={err1}, flips={flips}"
        print(
            f"  [PASS] {name:<17} @ {snr_db:5.1f} dB | max_err L0={err0:.2e}, L1={err1:.2e} | "
            f"sign_flips={flips} | FP32-peak-jitter={fp32_int_err:.4f} int-units"
        )

    # =========================================================================
    # [3/4] 32-CW AWGN Waterfall + 1T/8T Speed: 4G / 16G / 64G-QAM (<= +0.70 dB)
    # =========================================================================
    print(f"\n[3/4] {args.trials}-CW AWGN Waterfall + 1T/{args.threads}T C99 Batch Decode (4G / 16G / 64G-QAM, M_CW=16,384):")
    wf_summary = []
    for label, mid in [("4G-QAM  (mid=8)", 8), ("16G-QAM (mid=9)", 9), ("64G-QAM (mid=10)", 10)]:
        cfg = design_ess_band_sweep(lib, 0, k_by_L, 2, mid, 4.05)
        k_tot = l0_k + l1_k + ESS_BLKS * cfg["k_bits"] + M_CW * (1 + mid)
        cw_bytes = k_tot // 8
        r_2d = 2.0 * (cw_bytes - 4) * 8.0 / float(M_CW)
        shan_db = 10.0 * math.log10((2.0 ** r_2d) - 1.0)
        d_scale = np.full(M_CW, cfg["d_scale"], dtype=np.float64)
        band_id = np.zeros(M_CW, dtype=np.uint8)
        mbb = np.array([mid], dtype=np.uint8)
        mxb = np.array([cfg["max_bkt"]], dtype=np.uint8)
        ess_slots = np.full(ESS_BLKS, 2, dtype=np.int32)

        raw_cws, tx_mat = [], np.empty((args.trials, M_CW), dtype=np.float64)
        for ci in range(args.trials):
            r_b, x_tx = make_cw(lib, rng, l0_k, l1_k, [cfg], [ESS_BLKS], d_scale, band_id, mbb, cw_bytes)
            raw_cws.append(r_b)
            tx_mat[ci] = x_tx

        passed_rung = None
        for gap in np.arange(0.50, 0.95, 0.05):
            snr_db = shan_db + float(gap)
            s2 = 10.0 ** (-snr_db / 10.0)
            y_all = np.ascontiguousarray(tx_mat + rng.normal(0.0, math.sqrt(s2), tx_mat.shape), dtype=np.float64)
            s2_all = np.full(tx_mat.shape, s2, dtype=np.float64)

            out_8t = np.empty(args.trials * cw_bytes, dtype=np.uint8)
            st0_8 = np.empty(args.trials, dtype=np.int32)
            st1_8 = np.empty(args.trials, dtype=np.int32)
            ee_8 = np.empty(args.trials, dtype=np.int32)
            cok_8 = np.empty(args.trials, dtype=np.uint8)
            ch1_8 = np.empty(args.trials, dtype=np.uint8)

            t0 = time.perf_counter()
            assert int(lib.mlc_decode_batch_f64_mt(
                0, 1, y_all.ctypes.data_as(C_F64P), s2_all.ctypes.data_as(C_F64P), d_scale.ctypes.data_as(C_F64P),
                band_id.ctypes.data_as(C_U8P), mbb.ctypes.data_as(C_U8P), mxb.ctypes.data_as(C_U8P),
                cfg["log_prior"].ctypes.data_as(C_F32P), ess_slots.ctypes.data_as(C_I32P), ESS_N,
                args.trials, cw_bytes, 80, 40, ctypes.c_float(0.95), ctypes.c_float(0.85),
                1, args.threads, out_8t.ctypes.data_as(C_U8P), None,
                st0_8.ctypes.data_as(C_I32P), st1_8.ctypes.data_as(C_I32P), ee_8.ctypes.data_as(C_I32P),
                cok_8.ctypes.data_as(C_U8P), ch1_8.ctypes.data_as(C_U8P),
            )) == 0
            dt_8t = (time.perf_counter() - t0) * 1000.0
            n_ok = int(np.sum((st0_8 > 0) & (st1_8 > 0) & (cok_8 == 1)))
            if n_ok >= args.trials - 1:
                # Verify 1T == 8T bit-exact parity on the exact same passing waveform!
                out_1t = np.empty_like(out_8t)
                st0_1 = np.empty_like(st0_8)
                st1_1 = np.empty_like(st1_8)
                ee_1 = np.empty_like(ee_8)
                cok_1 = np.empty_like(cok_8)
                ch1_1 = np.empty_like(ch1_8)
                t1 = time.perf_counter()
                assert int(lib.mlc_decode_batch_f64_mt(
                    0, 1, y_all.ctypes.data_as(C_F64P), s2_all.ctypes.data_as(C_F64P), d_scale.ctypes.data_as(C_F64P),
                    band_id.ctypes.data_as(C_U8P), mbb.ctypes.data_as(C_U8P), mxb.ctypes.data_as(C_U8P),
                    cfg["log_prior"].ctypes.data_as(C_F32P), ess_slots.ctypes.data_as(C_I32P), ESS_N,
                    args.trials, cw_bytes, 80, 40, ctypes.c_float(0.95), ctypes.c_float(0.85),
                    1, 1, out_1t.ctypes.data_as(C_U8P), None,
                    st0_1.ctypes.data_as(C_I32P), st1_1.ctypes.data_as(C_I32P), ee_1.ctypes.data_as(C_I32P),
                    cok_1.ctypes.data_as(C_U8P), ch1_1.ctypes.data_as(C_U8P),
                )) == 0
                dt_1t = (time.perf_counter() - t1) * 1000.0
                assert np.array_equal(out_1t, out_8t), f"1T != 8T out_bytes mismatch on {label}!"
                assert np.array_equal(st0_1, st0_8) and np.array_equal(st1_1, st1_8), f"1T != 8T iters mismatch on {label}!"
                assert np.array_equal(cok_1, cok_8) and np.array_equal(ch1_1, ch1_8), f"1T != 8T flags mismatch on {label}!"
                exact_cws = sum(
                    1 for ci in range(args.trials)
                    if out_8t[ci * cw_bytes : (ci + 1) * cw_bytes].tobytes() == raw_cws[ci]
                )
                assert exact_cws == n_ok
                passed_rung = (
                    float(gap), snr_db, exact_cws,
                    float(np.mean(st0_8[st0_8 > 0])), float(np.mean(st1_8[st1_8 > 0])),
                    int(np.sum(ch1_8 > 0)), dt_1t / args.trials, dt_8t / args.trials,
                )
                break

        assert passed_rung is not None, f"Failed waterfall for {label}"
        gap, snr_db, ex_c, i0, i1, ch1_n, ms_1t, ms_8t = passed_rung
        assert gap <= 0.701, f"Gap {gap:+.2f} dB exceeded +0.70 dB gate for {label}!"
        cws_5mb = math.ceil(5_000_000 / (cw_bytes - 4))
        t5_1t = cws_5mb * ms_1t
        t5_8t = cws_5mb * ms_8t
        wf_summary.append((label, mid, r_2d, cw_bytes, shan_db, snr_db, gap, ex_c, ms_1t, ms_8t, cws_5mb, t5_8t))
        print(
            f"  [PASS] {label:<17} | R={r_2d:5.2f} b/2D ({cw_bytes:,} B/CW, {cws_5mb} CWs/5MB) | "
            f"Shan={shan_db:5.2f} -> Pass={snr_db:6.2f} dB (gap={gap:+.2f} dB) | "
            f"{ex_c}/{args.trials} EXACT (1T==8T, ch1={ch1_n}) | it={i0:4.1f}/{i1:3.1f} | "
            f"1T={ms_1t:.2f} / {args.threads}T={ms_8t:.2f} ms/CW -> 5MB: {t5_1t:.0f}/{t5_8t:.0f} ms"
        )

    # =========================================================================
    # [4/4] Heterogeneous 384 kHz E1DA 9039S -> Cosmos ADCiso 6-Slice Proof
    #       + Chase-1 {0},{1},{0,1} Salvage at 16G/64G-QAM + 192/384 kHz Wire Model + Sanitizers
    # =========================================================================
    print("\n[4/4] Heterogeneous 384 kHz E1DA 9039S -> Cosmos ADCiso 6-Slice Proof ([98.0, 99.5, 97.5, 91.0, 78.0, 58.0] dB):")
    slices = [98.0, 99.5, 97.5, 91.0, 78.0, 58.0]
    blk_alloc = [8, 16, 16, 12, 8, 4]  # sums to 64 blocks = 16,384 1D syms
    r_coded = (l0_k + l1_k) / float(M_CW)
    margin_db = 0.85
    cfgs, lp_list, mid_arr, mx_arr = [], [], [], []
    d_scale = np.empty(M_CW, dtype=np.float64)
    band_id = np.empty(M_CW, dtype=np.uint8)
    s2_vec = np.empty(M_CW, dtype=np.float64)
    ess_slots = np.empty(ESS_BLKS, dtype=np.int32)
    pos, bpos, c_sum = 0, 0, 0.0

    print(f"  {'Band':<5} | {'SNR(dB)':>7} | {'Blks':>4} | {'mid':>3} | {'Order':<8} | {'L_ess':>5} | {'H_ess':>5} | {'maxB':>4} | {'sig_int':>7} | {'R_1D':>6}")
    print("  " + "-" * 84)
    for bi, (snr_b, nb) in enumerate(zip(slices, blk_alloc)):
        c_1d = 0.5 * math.log2(1.0 + 10.0 ** (snr_b / 10.0))
        c_sum += nb * c_1d
        r_1d = c_1d - margin_db / 6.0206
        mid_b = int(np.clip(round(r_1d - (1.0 + r_coded + 3.8)), 2, 10))
        h_ess = float(np.clip(r_1d - (1.0 + r_coded + mid_b), 0.6, 4.75))
        cfg = design_ess_band_sweep(lib, 0, k_by_L, 4 + bi, mid_b, h_ess)
        cfgs.append(cfg)
        lp_list.append(cfg["log_prior"])
        mid_arr.append(mid_b)
        mx_arr.append(cfg["max_bkt"])
        n_s = nb * ESS_N
        d_scale[pos : pos + n_s] = cfg["d_scale"]
        band_id[pos : pos + n_s] = bi
        s2_vec[pos : pos + n_s] = 10.0 ** (-snr_b / 10.0)
        ess_slots[bpos : bpos + nb] = 4 + bi
        pos += n_s
        bpos += nb
        sig_int = math.sqrt(10.0 ** (-snr_b / 10.0)) / cfg["d_scale"]
        r1d_act = r_coded + 1.0 + mid_b + cfg["h_ess"]
        print(
            f"  B{bi:<4} | {snr_b:7.1f} | {nb:4d} | {mid_b:3d} | {qam_name(mid_b):<8} | "
            f"{cfg['L']:5d} | {cfg['h_ess']:5.3f} | {cfg['max_bkt']:4d} | {sig_int:7.4f} | {r1d_act:6.3f}"
        )

    k_tot = l0_k + l1_k + sum(nb * c["k_bits"] for nb, c in zip(blk_alloc, cfgs)) + M_CW + sum(nb * ESS_N * c["mid"] for nb, c in zip(blk_alloc, cfgs))
    cw_bytes = k_tot // 8
    mbb = np.array(mid_arr, dtype=np.uint8)
    mxb = np.array(mx_arr, dtype=np.uint8)
    lp_mat = np.ascontiguousarray(np.vstack(lp_list), dtype=np.float32)

    raw_cws, tx_mat = [], np.empty((args.trials, M_CW), dtype=np.float64)
    for ci in range(args.trials):
        r_b, x_tx = make_cw(lib, rng, l0_k, l1_k, cfgs, blk_alloc, d_scale, band_id, mbb, cw_bytes)
        raw_cws.append(r_b)
        tx_mat[ci] = x_tx
    y_all = np.ascontiguousarray(tx_mat + rng.normal(0.0, np.sqrt(s2_vec)[None, :]), dtype=np.float64)
    s2_all = np.broadcast_to(s2_vec[None, :], tx_mat.shape).copy()
    # Inject deliberate Chase-1 impulses on CW#0 (1-slip in 64G B1) and CW#1 (2-slip across 64G B1 + 16G B3)
    # Note: B0=[0..2048), B1=[2048..6144), B2=[6144..10240), B3=[10240..13312), B4=[13312..15360), B5=[15360..16384)
    s_b1 = 3000       # 64G-QAM (mid=10)
    s_b3 = 11000      # 16G-QAM (mid=9)
    a0 = int(round(tx_mat[0, s_b1] / d_scale[s_b1]))
    y_all[0, s_b1] = (a0 + (4.18 if a0 < 0 else -4.18)) * d_scale[s_b1]
    a1a = int(round(tx_mat[1, s_b1] / d_scale[s_b1]))
    a1b = int(round(tx_mat[1, s_b3] / d_scale[s_b3]))
    y_all[1, s_b1] = (a1a + (4.16 if a1a < 0 else -4.16)) * d_scale[s_b1]
    y_all[1, s_b3] = (a1b + (4.20 if a1b < 0 else -4.20)) * d_scale[s_b3]

    out_b = np.empty(args.trials * cw_bytes, dtype=np.uint8)
    xh_all = np.empty_like(tx_mat)
    st0 = np.empty(args.trials, dtype=np.int32)
    st1 = np.empty(args.trials, dtype=np.int32)
    ee = np.empty(args.trials, dtype=np.int32)
    cok = np.empty(args.trials, dtype=np.uint8)
    ch1 = np.empty(args.trials, dtype=np.uint8)
    t0 = time.perf_counter()
    assert int(lib.mlc_decode_batch_f64_mt(
        0, 1, y_all.ctypes.data_as(C_F64P), s2_all.ctypes.data_as(C_F64P), d_scale.ctypes.data_as(C_F64P),
        band_id.ctypes.data_as(C_U8P), mbb.ctypes.data_as(C_U8P), mxb.ctypes.data_as(C_U8P),
        lp_mat.ctypes.data_as(C_F32P), ess_slots.ctypes.data_as(C_I32P), ESS_N,
        args.trials, cw_bytes, 80, 40, ctypes.c_float(0.95), ctypes.c_float(0.85),
        1, args.threads, out_b.ctypes.data_as(C_U8P), xh_all.ctypes.data_as(C_F64P),
        st0.ctypes.data_as(C_I32P), st1.ctypes.data_as(C_I32P), ee.ctypes.data_as(C_I32P),
        cok.ctypes.data_as(C_U8P), ch1.ctypes.data_as(C_U8P),
    )) == 0
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ex = sum(1 for ci in range(args.trials) if out_b[ci * cw_bytes : (ci + 1) * cw_bytes].tobytes() == raw_cws[ci])
    c_avg = 2.0 * c_sum / ESS_BLKS
    r_avg = 2.0 * (cw_bytes - 4) * 8.0 / float(M_CW)
    assert ex == args.trials, f"6-slice heterogeneous decode got {ex}/{args.trials}!"
    assert ch1[0] in (1, 2) and ch1[1] == 3, f"Expected CW#0 1-slip & CW#1 2-slip mask=3, got ch1[0]={ch1[0]}, ch1[1]={ch1[1]}"
    # Verify Chase-1 also updated x_hat_all to exact TX constellation points!
    assert abs(xh_all[0, s_b1] - tx_mat[0, s_b1]) < 1e-15
    assert abs(xh_all[1, s_b1] - tx_mat[1, s_b1]) < 1e-15 and abs(xh_all[1, s_b3] - tx_mat[1, s_b3]) < 1e-15
    print(
        f"  [PASS] 6-Slice 384 kHz Heterogeneous Decode: mids={mid_arr} ({qam_name(min(mid_arr))}..{qam_name(max(mid_arr))}) | "
        f"C_avg={c_avg:.2f} -> R={r_avg:.2f} b/2D (gap={(c_avg - r_avg) * 3.0103:+.2f} dB) | "
        f"{ex}/{args.trials} EXACT | CW#0 64G 1-slip ch1={ch1[0]}, CW#1 64G+16G 2-slip ch1={ch1[1]} (x_hat exact!) | "
        f"{dt_ms / args.trials:.2f} ms/CW ({args.threads}T)"
    )

    # 4B. Dedicated Chase-1 {0}, {1}, {0,1} + 3-Slip Rollback Proof at 16G-QAM (mid=9) & 64G-QAM (mid=10)
    print("\n  --- [4B] Chase-1 {0}, {1}, {0,1} Impulse Salvage & 3-Slip Clean Rollback at 16G-QAM & 64G-QAM ---")
    for lbl_c, mid_c in [("16G-QAM (mid=9)", 9), ("64G-QAM (mid=10)", 10)]:
        cfg_c = design_ess_band_sweep(lib, 0, k_by_L, 10, mid_c, 4.05)
        k_c = l0_k + l1_k + ESS_BLKS * cfg_c["k_bits"] + M_CW * (1 + mid_c)
        cwb_c = k_c // 8
        ds_c = np.full(M_CW, cfg_c["d_scale"], dtype=np.float64)
        bid_c = np.zeros(M_CW, dtype=np.uint8)
        mbb_c = np.array([mid_c], dtype=np.uint8)
        mxb_c = np.array([cfg_c["max_bkt"]], dtype=np.uint8)
        esl_c = np.full(ESS_BLKS, 10, dtype=np.int32)
        sig_c = 0.50 * cfg_c["d_scale"]
        s2_c = np.full((5, M_CW), sig_c * sig_c, dtype=np.float64)
        raw_5, tx_5 = [], np.empty((5, M_CW), dtype=np.float64)
        for ci in range(5):
            rb, xt = make_cw(lib, rng, l0_k, l1_k, [cfg_c], [ESS_BLKS], ds_c, bid_c, mbb_c, cwb_c)
            raw_5.append(rb)
            tx_5[ci] = xt
        # CW0: clean; CW1: 1-slip in slot 0 (mask=1);
        # CW2: non-slip decoy (off=3.92, smaller margin -> slot 0) + real 1-slip (off=4.18 -> slot 1) => proves mask=2!
        # CW3: 2-slip across 2 distinct blocks (mask=3); CW4: 3-slip unrecoverable (must fail & cleanly roll back!)
        y_5 = np.ascontiguousarray(tx_5.copy(), dtype=np.float64)
        # Add clean low noise on CWs 0,1,3,4; keep CW2 deterministic-margin so decoy(3.92)->slot0 & slip(4.18)->slot1
        y_5[0] += rng.normal(0.0, sig_c, size=M_CW)
        y_5[1] += rng.normal(0.0, sig_c, size=M_CW)
        y_5[3] += rng.normal(0.0, sig_c, size=M_CW)
        y_5[4] += rng.normal(0.0, sig_c, size=M_CW)
        inj = {
            1: [(500, 4.18)],
            2: [(1500, 3.92), (2500, 4.18)],
            3: [(700, 4.17), (5200, 4.21)],
            4: [(300, 4.18), (4300, 4.18), (9300, 4.18)],
        }
        for ci, pairs in inj.items():
            for sym_i, off in pairs:
                ai = int(round(tx_5[ci, sym_i] / cfg_c["d_scale"]))
                y_5[ci, sym_i] = (ai + (off if ai < 0 else -off)) * cfg_c["d_scale"]
        ob_5 = np.empty(5 * cwb_c, dtype=np.uint8)
        xh_5 = np.empty_like(tx_5)
        s0_5 = np.empty(5, dtype=np.int32); s1_5 = np.empty(5, dtype=np.int32)
        ee_5 = np.empty(5, dtype=np.int32); co_5 = np.empty(5, dtype=np.uint8); ch_5 = np.empty(5, dtype=np.uint8)
        assert int(lib.mlc_decode_batch_f64_mt(
            0, 1, y_5.ctypes.data_as(C_F64P), s2_c.ctypes.data_as(C_F64P), ds_c.ctypes.data_as(C_F64P),
            bid_c.ctypes.data_as(C_U8P), mbb_c.ctypes.data_as(C_U8P), mxb_c.ctypes.data_as(C_U8P),
            cfg_c["log_prior"].ctypes.data_as(C_F32P), esl_c.ctypes.data_as(C_I32P), ESS_N,
            5, cwb_c, 60, 40, ctypes.c_float(0.95), ctypes.c_float(0.75),
            1, 4, ob_5.ctypes.data_as(C_U8P), xh_5.ctypes.data_as(C_F64P),
            s0_5.ctypes.data_as(C_I32P), s1_5.ctypes.data_as(C_I32P), ee_5.ctypes.data_as(C_I32P),
            co_5.ctypes.data_as(C_U8P), ch_5.ctypes.data_as(C_U8P),
        )) == 0
        assert co_5[0] == 1 and ch_5[0] == 0
        assert co_5[1] == 1 and ch_5[1] in (1, 2)
        assert co_5[2] == 1 and ch_5[2] == 2, f"Expected mask=2 on CW2, got {ch_5[2]}"
        assert co_5[3] == 1 and ch_5[3] == 3
        assert co_5[4] == 0 and ch_5[4] == 0
        for ci in range(4):
            assert ob_5[ci * cwb_c : (ci + 1) * cwb_c].tobytes() == raw_5[ci]
            assert float(np.max(np.abs(xh_5[ci] - tx_5[ci]))) < 1e-14
        # Compare CW4 bytes against check_crc=0 run to prove 100% clean rollback!
        ob_nc = np.empty(cwb_c, dtype=np.uint8)
        s0_n = np.empty(1, dtype=np.int32); s1_n = np.empty(1, dtype=np.int32)
        ee_n = np.empty(1, dtype=np.int32); co_n = np.empty(1, dtype=np.uint8); ch_n = np.empty(1, dtype=np.uint8)
        assert int(lib.mlc_decode_batch_f64_mt(
            0, 1, np.ascontiguousarray(y_5[4]).ctypes.data_as(C_F64P), np.ascontiguousarray(s2_c[4]).ctypes.data_as(C_F64P),
            ds_c.ctypes.data_as(C_F64P), bid_c.ctypes.data_as(C_U8P), mbb_c.ctypes.data_as(C_U8P), mxb_c.ctypes.data_as(C_U8P),
            cfg_c["log_prior"].ctypes.data_as(C_F32P), esl_c.ctypes.data_as(C_I32P), ESS_N,
            1, cwb_c, 60, 40, ctypes.c_float(0.95), ctypes.c_float(0.85),
            0, 1, ob_nc.ctypes.data_as(C_U8P), None,
            s0_n.ctypes.data_as(C_I32P), s1_n.ctypes.data_as(C_I32P), ee_n.ctypes.data_as(C_I32P),
            co_n.ctypes.data_as(C_U8P), ch_n.ctypes.data_as(C_U8P),
        )) == 0
        assert np.array_equal(ob_5[4 * cwb_c : 5 * cwb_c], ob_nc), f"3-slip rollback dirty on {lbl_c}!"
        print(
            f"  [PASS] {lbl_c:<17}: clean(ch1={ch_5[0]}), 1-slip(ch1={ch_5[1]},{ch_5[2]}), "
            f"2-slip(ch1={ch_5[3]}), 3-slip(ok={co_5[4]}, exact rollback verified!)"
        )

    # 4C. Modeled 192 kHz & 384 kHz Balanced Interface Raw Wire Rate Table (2 stereo lanes, 1.5% Cauchy outer)
    print("\n  --- [4C] Modeled 192 kHz & 384 kHz Balanced Rig Raw Wire Rate (E1DA 9039S -> Cosmos ADCiso, 2x Stereo) ---")
    print(f"  {'Rig / Profile':<42} | {'fs(kHz)':>7} | {'N/CP':>10} | {'BW(kHz)':>7} | {'R_2D':>5} | {'Net Wire':>10} | {'5MB Air':>8}")
    print("  " + "-" * 106)
    # 16G-QAM flat (mid=9) & 64G-QAM flat (mid=10) R_2D from [3/4], plus verified 6-slice R_avg from [4A]
    r_4g = wf_summary[0][2]
    r_16g = wf_summary[1][2]
    r_64g = wf_summary[2][2]
    wire_models = [
        ("192 kHz Balanced Flat 4G-QAM  (88 dB)",     192_000, 16384, 256, 86_000, r_4g),
        ("192 kHz Balanced Flat 16G-QAM (94 dB)",     192_000, 16384, 256, 86_000, r_16g),
        ("192 kHz E1DA->Cosmos 6-Slice (58..99.5 dB)", 192_000, 16384, 256, 86_000, r_avg),
        ("384 kHz E1DA->Cosmos 6-Slice (58..99.5 dB)", 384_000, 32768, 512, 168_000, r_avg),
        ("384 kHz Balanced Flat 16G-QAM (94 dB)",     384_000, 32768, 512, 168_000, r_16g),
        ("384 kHz Balanced Flat 64G-QAM (100 dB)",    384_000, 32768, 512, 168_000, r_64g),
    ]
    for title_m, fs_m, nfft_m, cp_m, bw_hz, r2d_m in wire_models:
        sym_rate = fs_m / float(nfft_m + cp_m)
        df = fs_m / float(nfft_m)
        # Active data bins minus ~1.5% comb pilots & 1.5% Cauchy outer parity
        n_data_bins = int((bw_hz / df) * 0.985)
        net_bps = 2.0 * n_data_bins * sym_rate * r2d_m * 0.985
        air_5mb = (5_000_000 * 8.0) / net_bps
        print(
            f"  {title_m:<42} | {fs_m // 1000:7d} | {f'{nfft_m}/{cp_m}':>10} | {bw_hz / 1000.0:7.1f} | "
            f"{r2d_m:5.2f} | {net_bps / 1e6:7.2f} Mbps | {air_5mb:6.2f} s"
        )

    # 4D. Native C99 ASan+UBSan & TSan Sanitizer Smoke Test across 8T FP64 mid=8..10
    print("\n  --- [4D] Native C99 ASan+UBSan (-fno-sanitize-recover=all) & TSan (8T mid=8..10) ---")
    run_sanitizers_track3()

    print("\n" + "=" * 114)
    print(f"ALL 4/4 TRACK-3 FP64 4G-64G-QAM KILL-TESTS & SANITIZERS PASSED in {time.perf_counter() - t_all:.2f} s!")
    print("=" * 114)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

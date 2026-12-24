#!/usr/bin/env python3
"""speedcast_modem.py (v1.0) — Multi-Rate (48/96/192 kHz) Stereo 2x2 MIMO PAS-LDPC (4M/16M/64M-QAM) + TEQ + Volterra NLC + Auto-Pullback OFDM Modem.

Supports over-the-air (QPSK / 16-QAM / 64-QAM / stealth), wired 3.5mm Line-IN (256..65536-QAM),
and True Stereo 2x2 MIMO Coded Modulation (`--stereo`):
  - `pas-4m`      : N_FFT=1024, CP=64, 0.75-22.1 kHz, 1/16 pilots, 4-band hardware-matched 4,194,304-QAM (4M-QAM!) Prefix-PAS + C99 R=10/11 QC-LDPC + packet-wide strided interleaving + RS(255,239) (~620 kbps steady / ~562 kbps wire / ~2.89 Mbps eff!)
  - `pas-turbo`   : N_FFT=1024, CP=64, 0.75-22.1 kHz, 6-band hardware-matched 4M-QAM Prefix-PAS + C99 QC-LDPC + strided interleaving + RS(255,247) (~650 kbps steady / ~586+ kbps wire / ~3.01+ Mbps eff!)
  - `pas-16m`     : Constant-df (46.875 Hz) 48/96/192 kHz, 6-MSB (64-bucket) 16,777,216-QAM (16M-QAM! 3 bytes/carrier) Prefix-PAS + C99 R=11/12 QC-LDPC + RX Hermite Memory-Polynomial NLC + Adaptive Zero-ISI CP Pullback (~650-740 kbps @ 48k / ~1.65 Mbps @ 96k / ~2.5-3.6 Mbps @ 192k!)
  - `pas-shannon` : N_FFT=1024, CP=64/32/16, 0.19-22.88 kHz (bins 4..488), 1/64 sparse pilots + Pass-2 Virtual-Pilot Tracking, 7-MSB (128-bucket) 67,108,864-QAM (64M-QAM!) BitPlane-Reg3 Z=768 Exact SP-BP + BICM-ID + ~2% GF(2^8) Cauchy MDS outer code + 32-tap RX MMSE-TEQ + Pass-2 4x Volterra NLC (~851 kbps steady @ 48 kHz!)
  - `dmt`        : N_FFT=1024, CP=64, 0.75-22.1 kHz, 1/16 pilots, 262,144-QAM peak + K=7 MLCM + RS(255,231) (shared training, ~506 kbps steady)
  - `dmt-1m`     : N_FFT=1024, CP=64, 0.75-22.1 kHz, 1,048,576-QAM (1M-QAM! +4.0 dB water-filling in 1.5-3.0 kHz) + RS(255,231) (shared training)
  - `dmt-studio` : N_FFT=2048, full-band 1,048,576-QAM (1M-QAM!) for studio <1ns jitter ADCs (~760 kbps @ 48 kHz)
with 2-pass Regularized Whittaker Cubic-Spline Time-Warp De-Drift (defeats +-100 ppm time-varying
USB audio DPLL clock wander!), Data-Free 29-Pilot 2x2 MIMO Bootstrap + exact common-mode m=1->2
Hadamard training-slip recovery, calibrated upward-only per-symbol/per-band pilot noise tracking,
delay-de-rotated Savitzky-Golay MIMO channel denoising, 96-tap Kaiser-sinc resampler (-90 dB @ 22.1 kHz),
2-pass weighted 2x2 MIMO DD-CE with pre-DD fallback, locked -17.5 dBFS wired TX RMS, CRC-32 Chase RS erasure,
+-3500 ppm hardened header lock, 24-bit WAV end-to-end, and `listen` daemon.

v0.3 Upgrades (over v0.2.1):
  - Built-in 500 ms out-of-band 500 Hz -20 dBFS wake tone (defeats Apple USB-C DAC / Cubilux
    ADC hardware pop-suppression mute gates that swallow the first 160-300 ms after silence!).
  - 256-QAM (`linein`, N_cp=128, RS(255,223)) & 1024-QAM (`linein-max`, N_cp=64, RS(255,223))
    profiles with pure linear unclipped OFDM (papr_iters=0) & complex scalar gain+phase tracking.
  - 64-tap 256-phase polyphase Kaiser-sinc SCO de-drift resampler (-94.5 dB med / -81.7 dB worst
    to 21.4 kHz, ~9 ms): eliminates intra-symbol SCO ICI for 256/1024-QAM and +-500 ppm drift!
  - Native CoreAudio `sounddevice` live RX backend (avoids ffmpeg avfoundation 12% USB drops),
    `--save-rx` on header decode failure, and `send` subcommand for direct Mac-to-Mac playback.

CLI Usage:
  Encode file to 48 kHz mono WAV:
    python3 speedcast_modem.py tx input.md -o out.wav --profile desk [--cal cal_report.json] [--cp 256]

  Decode from WAV/M4A file:
    python3 speedcast_modem.py rx recorded.wav -o recovered.md

  Live listen from Mac B microphone (via ffmpeg avfoundation):
    python3 speedcast_modem.py rx --live -o recovered.md --device ":0" [--save-rx capture.wav]

  List macOS avfoundation audio input devices:
    python3 speedcast_modem.py devices

  Run built-in synthetic RIR + PPM + speaker-clipping + knock + calibrated-band kill-test:
    python3 speedcast_modem.py selftest [--bundle speedcast_engineer_handoff_bundle.zip]
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import json
import lzma
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
import wave
import zipfile
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import interpolate, linalg, signal

try:
    import zstandard as _zstd
except ImportError:
    _zstd = None


# =============================================================================
# 1. Pure-Python / LUT GF(2^8) Reed-Solomon Errors-and-Erasures Codec
#    Primitive polynomial: x^8 + x^4 + x^3 + x^2 + 1 (0x11D), generator alpha=2.
#    Corrects any combination of e unknown errors and v known erasures with 2e + v <= nsym.
# =============================================================================

_GF_EXP = [0] * 512
_GF_LOG = [0] * 256


def _init_gf_tables() -> None:
    x = 1
    for i in range(255):
        _GF_EXP[i] = x
        _GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        _GF_EXP[i] = _GF_EXP[i - 255]


_init_gf_tables()


def _gf_mul(x: int, y: int) -> int:
    if x == 0 or y == 0:
        return 0
    return _GF_EXP[_GF_LOG[x] + _GF_LOG[y]]


def _gf_div(x: int, y: int) -> int:
    if y == 0:
        raise ZeroDivisionError("GF division by zero")
    if x == 0:
        return 0
    return _GF_EXP[(_GF_LOG[x] + 255 - _GF_LOG[y]) % 255]


def _gf_pow(x: int, power: int) -> int:
    return _GF_EXP[(_GF_LOG[x] * power) % 255]


def _gf_inv(x: int) -> int:
    return _GF_EXP[255 - _GF_LOG[x]]


def _gf_poly_scale(p: list[int], x: int) -> list[int]:
    return [_gf_mul(c, x) for c in p]


def _gf_poly_add(p: list[int], q: list[int]) -> list[int]:
    r = [0] * max(len(p), len(q))
    for i in range(len(p)):
        r[i + len(r) - len(p)] = p[i]
    for i in range(len(q)):
        r[i + len(r) - len(q)] ^= q[i]
    return r


def _gf_poly_mul(p: list[int], q: list[int]) -> list[int]:
    r = [0] * (len(p) + len(q) - 1)
    for j in range(len(q)):
        qj = q[j]
        if qj == 0:
            continue
        lq = _GF_LOG[qj]
        for i in range(len(p)):
            pi = p[i]
            if pi != 0:
                r[i + j] ^= _GF_EXP[_GF_LOG[pi] + lq]
    return r


def _gf_poly_eval(p: list[int], x: int) -> int:
    y = p[0]
    for c in p[1:]:
        y = _gf_mul(y, x) ^ c
    return y


class ReedSolomonCodec:
    """Shortened RS(n, k) codec over GF(2^8) with Errors + Erasures (2e + v <= nsym)."""

    def __init__(self, nsym: int):
        if not (2 <= nsym <= 128 and nsym % 2 == 0):
            raise ValueError("nsym must be even and in [2, 128]")
        self.nsym = nsym
        g = [1]
        for i in range(nsym):
            g = _gf_poly_mul(g, [1, _gf_pow(2, i)])
        self.gen = g

    def encode_block(self, data: bytes) -> bytes:
        if len(data) + self.nsym > 255:
            raise ValueError(f"Block too long: {len(data)} + {self.nsym} > 255")
        nsym = self.nsym
        gen = self.gen
        gf_exp = _GF_EXP
        gf_log = _GF_LOG
        out = bytearray(data) + bytearray(nsym)
        for i in range(len(data)):
            coef = out[i]
            if coef != 0:
                lc = gf_log[coef]
                for j in range(1, nsym + 1):
                    gj = gen[j]
                    if gj != 0:
                        out[i + j] ^= gf_exp[lc + gf_log[gj]]
        out[: len(data)] = data
        return bytes(out)

    def decode_block(
        self,
        msg: bytes,
        erase_pos: Optional[list[int]] = None,
    ) -> tuple[bytes, int, int]:
        n = len(msg)
        nsym = self.nsym
        if n <= nsym or n > 255:
            raise ValueError(f"Invalid RS block length {n}")
        msg_list = list(msg)

        er_pos: list[int] = []
        if erase_pos:
            seen: set[int] = set()
            for p in erase_pos:
                if 0 <= p < n and p not in seen:
                    seen.add(p)
                    er_pos.append(p)
        v = len(er_pos)
        if v > nsym:
            raise ValueError(f"Too many erasures: {v} > {nsym}")

        synd = [0] * nsym
        has_err = False
        for i in range(nsym):
            s = _gf_poly_eval(msg_list, _GF_EXP[i])
            synd[i] = s
            if s != 0:
                has_err = True
        if not has_err:
            return bytes(msg_list[:-nsym]), 0, 0

        erase_loc = [1]
        for p in er_pos:
            xp = _GF_EXP[n - 1 - p]
            erase_loc = _gf_poly_mul(erase_loc, [xp, 1])

        if v > 0:
            fsynd_poly = _gf_poly_mul(synd[::-1], erase_loc)[-nsym:]
            fsynd = fsynd_poly[::-1]
            bm_synd = fsynd[v:]
        else:
            bm_synd = synd

        err_loc = [1]
        old_loc = [1]
        for i in range(len(bm_synd)):
            delta = bm_synd[i]
            for j in range(1, len(err_loc)):
                delta ^= _gf_mul(err_loc[-(j + 1)], bm_synd[i - j])
            old_loc.append(0)
            if delta != 0:
                if len(old_loc) > len(err_loc):
                    new_loc = _gf_poly_scale(old_loc, delta)
                    old_loc = _gf_poly_scale(err_loc, _gf_inv(delta))
                    err_loc = new_loc
                err_loc = _gf_poly_add(err_loc, _gf_poly_scale(old_loc, delta))

        while len(err_loc) > 1 and err_loc[0] == 0:
            err_loc.pop(0)
        num_unknown = len(err_loc) - 1
        if 2 * num_unknown + v > nsym:
            raise ValueError(f"RS uncorrectable: 2*{num_unknown} + {v} > {nsym}")

        unknown_pos: list[int] = []
        if num_unknown > 0:
            for i in range(n):
                z = _GF_EXP[(255 - i) % 255]
                if _gf_poly_eval(err_loc, z) == 0:
                    unknown_pos.append(n - 1 - i)
            if len(unknown_pos) != num_unknown:
                raise ValueError(f"RS Chien root mismatch: found {len(unknown_pos)}, expected {num_unknown}")

        er_set = set(er_pos)
        all_pos = list(er_pos) + [p for p in unknown_pos if p not in er_set]
        if len(all_pos) != v + num_unknown:
            raise ValueError("RS errata position overlap")
        if not all_pos:
            raise ValueError("RS non-zero syndrome with zero errata positions")

        errata_loc = _gf_poly_mul(erase_loc, err_loc)
        while len(errata_loc) > 1 and errata_loc[0] == 0:
            errata_loc.pop(0)

        omega = _gf_poly_mul(synd[::-1], errata_loc)[-nsym:]
        deg = len(errata_loc) - 1
        errata_rev = errata_loc[::-1]

        actual_fixes = 0
        for pos in all_pos:
            power = n - 1 - pos
            xi = _GF_EXP[power]
            xi_inv = _gf_inv(xi)
            num = _gf_poly_eval(omega, xi_inv)
            den = 0
            x_sq = _gf_mul(xi_inv, xi_inv)
            x_pow = 1
            for j in range(1, deg + 1, 2):
                den ^= _gf_mul(errata_rev[j], x_pow)
                x_pow = _gf_mul(x_pow, x_sq)
            if den == 0:
                raise ValueError("RS Forney zero denominator")
            mag = _gf_mul(xi, _gf_div(num, den))
            if mag != 0:
                msg_list[pos] ^= mag
                actual_fixes += 1

        for i in range(nsym):
            if _gf_poly_eval(msg_list, _GF_EXP[i]) != 0:
                raise ValueError("RS post-correction syndrome verification failed")

        return bytes(msg_list[:-nsym]), actual_fixes, v


_RS_CACHE: dict[int, ReedSolomonCodec] = {}


def get_rs(nsym: int) -> ReedSolomonCodec:
    if nsym not in _RS_CACHE:
        _RS_CACHE[nsym] = ReedSolomonCodec(nsym)
    return _RS_CACHE[nsym]


# =============================================================================
# 2. Compression Layer (v2.1b Classical Rate-Aware Router + Clean Public Dict
#    + FL2 Zero-Header Rolling Delta + Guardrail #1 Cold-Fallback Safety)
# =============================================================================

CODEC_RAW = 0
CODEC_ZSTD = 1
CODEC_LZMA = 2
CODEC_ZLIB = 3
CODEC_ZSTD_DELTA = 4
CODEC_NAMES = {0: "raw", 1: "zstd", 2: "lzma", 3: "zlib", 4: "zstd-delta"}

ZSTD_DICT_FILENAME = "speedcast_code_128k.zdict"
ZSTD_DICT_ID = 0x56A96442
ZSTD_DICT_SHA256 = "4a3bb829fdeff4d409e1b46081f2117ffd643de7ae64821a689441b7c2d059c4"
CLASSICAL_DICT_MAX_BYTES = 153_600  # <= 150 KiB -> zstd-19 (+dict) vs plain vs raw; > 150 KiB -> single-pass lzma-6 vs raw
ENTROPY_RAW_CUTOFF_BPB = 7.90       # Fast 4 KB (+ mid 4 KB) Shannon entropy gate -> immediate CODEC_RAW
DELTA_PREFIX_BYTES = 8
HEADER_V3_RESV_DELTA_BIT = 0x80


class DeltaBaseMismatchError(ValueError):
    """Raised deterministically before zstd decompression when a CODEC_ZSTD_DELTA
    burst references a base_sha256[:8] prefix that is missing or mismatched in RX RAM cache."""

    def __init__(self, expected_prefix_hex: str, available_prefixes: tuple[str, ...] = ()) -> None:
        self.expected_prefix_hex = str(expected_prefix_hex)
        self.available_prefixes = tuple(str(p) for p in available_prefixes)
        avail_s = ", ".join(self.available_prefixes) if self.available_prefixes else "<empty>"
        super().__init__(
            f"Delta base mismatch: expected sha256[:8]={self.expected_prefix_hex}, available=[{avail_s}]"
        )


class DeltaBaseCache:
    """RAM-only bounded LRU cache of SHA-256-verified raw payloads for FL2 rolling delta.
    Keyed by 8-byte sha256(raw)[:8]; strictly in-memory (zero disk writes), thread-safe."""

    def __init__(self, max_entries: int = 8, max_bytes: int = 16 * 1024 * 1024) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1024, int(max_bytes))
        self._lock = threading.Lock()
        self._items: OrderedDict[bytes, bytes] = OrderedDict()
        self._total_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._total_bytes = 0

    def prefixes_hex(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(k.hex() for k in self._items.keys())

    def put(self, raw_bytes: bytes) -> bytes:
        key = hashlib.sha256(raw_bytes).digest()[:DELTA_PREFIX_BYTES]
        n_b = len(raw_bytes)
        if n_b == 0 or n_b > self.max_bytes:
            return key
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._total_bytes -= len(old)
            self._items[key] = raw_bytes
            self._total_bytes += n_b
            while len(self._items) > self.max_entries or self._total_bytes > self.max_bytes:
                _, ev = self._items.popitem(last=False)
                self._total_bytes -= len(ev)
        return key

    def get(self, prefix8: bytes) -> Optional[bytes]:
        if len(prefix8) != DELTA_PREFIX_BYTES:
            return None
        with self._lock:
            val = self._items.get(prefix8)
            if val is not None:
                self._items.move_to_end(prefix8)
            return val

    def latest(self) -> Optional[bytes]:
        with self._lock:
            if not self._items:
                return None
            return next(reversed(self._items.values()))


class _CtypesZstdLib:
    """Thread-safe ctypes fallback wrapper around system libzstd.dylib when python-zstandard is absent."""

    _CONTENTSIZE_UNKNOWN = (1 << 64) - 1
    _CONTENTSIZE_ERROR = (1 << 64) - 2
    _C_WINDOW_LOG = 101
    _C_ENABLE_LDM = 160
    _C_DICT_ID_FLAG = 202
    _C_COMPRESSION_LEVEL = 100

    def __init__(self, lib_path: str) -> None:
        lib = ctypes.CDLL(lib_path)
        self.lib = lib
        self.path = lib_path
        c_vp = ctypes.c_void_p
        c_sz = ctypes.c_size_t
        lib.ZSTD_isError.argtypes = [c_sz]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_getErrorName.argtypes = [c_sz]
        lib.ZSTD_getErrorName.restype = ctypes.c_char_p
        lib.ZSTD_compressBound.argtypes = [c_sz]
        lib.ZSTD_compressBound.restype = c_sz
        lib.ZSTD_createCCtx.argtypes = []
        lib.ZSTD_createCCtx.restype = c_vp
        lib.ZSTD_freeCCtx.argtypes = [c_vp]
        lib.ZSTD_freeCCtx.restype = c_sz
        lib.ZSTD_createDCtx.argtypes = []
        lib.ZSTD_createDCtx.restype = c_vp
        lib.ZSTD_freeDCtx.argtypes = [c_vp]
        lib.ZSTD_freeDCtx.restype = c_sz
        lib.ZSTD_createCDict.argtypes = [c_vp, c_sz, ctypes.c_int]
        lib.ZSTD_createCDict.restype = c_vp
        lib.ZSTD_freeCDict.argtypes = [c_vp]
        lib.ZSTD_freeCDict.restype = c_sz
        lib.ZSTD_createDDict.argtypes = [c_vp, c_sz]
        lib.ZSTD_createDDict.restype = c_vp
        lib.ZSTD_freeDDict.argtypes = [c_vp]
        lib.ZSTD_freeDDict.restype = c_sz
        lib.ZSTD_getDictID_fromDict.argtypes = [c_vp, c_sz]
        lib.ZSTD_getDictID_fromDict.restype = ctypes.c_uint
        lib.ZSTD_getDictID_fromFrame.argtypes = [c_vp, c_sz]
        lib.ZSTD_getDictID_fromFrame.restype = ctypes.c_uint
        lib.ZSTD_getFrameContentSize.argtypes = [c_vp, c_sz]
        lib.ZSTD_getFrameContentSize.restype = ctypes.c_uint64
        lib.ZSTD_compressCCtx.argtypes = [c_vp, c_vp, c_sz, c_vp, c_sz, ctypes.c_int]
        lib.ZSTD_compressCCtx.restype = c_sz
        lib.ZSTD_compress_usingCDict.argtypes = [c_vp, c_vp, c_sz, c_vp, c_sz, c_vp]
        lib.ZSTD_compress_usingCDict.restype = c_sz
        lib.ZSTD_compress_usingDict.argtypes = [c_vp, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, ctypes.c_int]
        lib.ZSTD_compress_usingDict.restype = c_sz
        lib.ZSTD_decompressDCtx.argtypes = [c_vp, c_vp, c_sz, c_vp, c_sz]
        lib.ZSTD_decompressDCtx.restype = c_sz
        lib.ZSTD_decompress_usingDDict.argtypes = [c_vp, c_vp, c_sz, c_vp, c_sz, c_vp]
        lib.ZSTD_decompress_usingDDict.restype = c_sz
        lib.ZSTD_decompress_usingDict.argtypes = [c_vp, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]
        lib.ZSTD_decompress_usingDict.restype = c_sz
        # Optional advanced prefix/windowLog APIs (zstd >= 1.4.0)
        self._has_adv = all(
            hasattr(lib, fn)
            for fn in ("ZSTD_CCtx_setParameter", "ZSTD_CCtx_refPrefix", "ZSTD_compress2")
        )
        if self._has_adv:
            lib.ZSTD_CCtx_setParameter.argtypes = [c_vp, ctypes.c_int, ctypes.c_int]
            lib.ZSTD_CCtx_setParameter.restype = c_sz
            lib.ZSTD_CCtx_refPrefix.argtypes = [c_vp, c_vp, c_sz]
            lib.ZSTD_CCtx_refPrefix.restype = c_sz
            lib.ZSTD_compress2.argtypes = [c_vp, c_vp, c_sz, c_vp, c_sz]
            lib.ZSTD_compress2.restype = c_sz
        self._has_d_ref_prefix = hasattr(lib, "ZSTD_DCtx_refPrefix")
        if self._has_d_ref_prefix:
            lib.ZSTD_DCtx_refPrefix.argtypes = [c_vp, c_vp, c_sz]
            lib.ZSTD_DCtx_refPrefix.restype = c_sz

    def _check(self, rc: int, ctx: str) -> int:
        if self.lib.ZSTD_isError(rc):
            msg = self.lib.ZSTD_getErrorName(rc)
            raise ValueError(f"libzstd {ctx} failed: {msg.decode('utf-8', errors='replace')}")
        return int(rc)

    def get_dict_id_from_dict(self, raw_dict: bytes) -> int:
        return int(self.lib.ZSTD_getDictID_fromDict(raw_dict, len(raw_dict)))

    def get_dict_id_from_frame(self, frame: bytes) -> int:
        return int(self.lib.ZSTD_getDictID_fromFrame(frame, len(frame)))

    def create_cdict(self, raw_dict: bytes, level: int = 19) -> int:
        p = self.lib.ZSTD_createCDict(raw_dict, len(raw_dict), int(level))
        if not p:
            raise RuntimeError("ZSTD_createCDict failed")
        return int(p)

    def create_ddict(self, raw_dict: bytes) -> int:
        p = self.lib.ZSTD_createDDict(raw_dict, len(raw_dict))
        if not p:
            raise RuntimeError("ZSTD_createDDict failed")
        return int(p)

    def compress_plain(self, data: bytes, level: int = 19) -> bytes:
        cctx = self.lib.ZSTD_createCCtx()
        if not cctx:
            raise RuntimeError("ZSTD_createCCtx failed")
        try:
            cap = int(self.lib.ZSTD_compressBound(len(data)))
            out = ctypes.create_string_buffer(max(1, cap))
            n = self._check(self.lib.ZSTD_compressCCtx(cctx, out, cap, data, len(data), int(level)), "compressCCtx")
            return out.raw[:n]
        finally:
            self.lib.ZSTD_freeCCtx(cctx)

    def compress_with_cdict(self, data: bytes, cdict_ptr: int) -> bytes:
        cctx = self.lib.ZSTD_createCCtx()
        if not cctx:
            raise RuntimeError("ZSTD_createCCtx failed")
        try:
            cap = int(self.lib.ZSTD_compressBound(len(data)))
            out = ctypes.create_string_buffer(max(1, cap))
            n = self._check(
                self.lib.ZSTD_compress_usingCDict(cctx, out, cap, data, len(data), cdict_ptr),
                "compress_usingCDict",
            )
            return out.raw[:n]
        finally:
            self.lib.ZSTD_freeCCtx(cctx)

    def compress_raw_dict(self, data: bytes, base_bytes: bytes, level: int = 19) -> bytes:
        # Guard against C pointer aliasing: when data and base_bytes are the same Python bytes
        # object (e.g., re-sending an unchanged payload cached in DeltaBaseCache), libzstd sees
        # prefix == src and silently drops the prefix dictionary (1,600x bloat). Copy base_bytes
        # to a distinct buffer (~0.05 ms) so ZSTD_CCtx_refPrefix matches the entire payload!
        if data is base_bytes:
            base_bytes = bytes(bytearray(base_bytes))
        cctx = self.lib.ZSTD_createCCtx()
        if not cctx:
            raise RuntimeError("ZSTD_createCCtx failed")
        try:
            cap = int(self.lib.ZSTD_compressBound(len(data)))
            out = ctypes.create_string_buffer(max(1, cap))
            if self._has_adv:
                need_wlog = max(20, min(25, int(math.ceil(math.log2(max(len(base_bytes) + len(data), 1024))))))
                self._check(self.lib.ZSTD_CCtx_setParameter(cctx, self._C_COMPRESSION_LEVEL, int(level)), "setLevel")
                self._check(self.lib.ZSTD_CCtx_setParameter(cctx, self._C_WINDOW_LOG, need_wlog), "setWindowLog")
                self._check(self.lib.ZSTD_CCtx_setParameter(cctx, self._C_ENABLE_LDM, 1), "setLDM")
                self._check(self.lib.ZSTD_CCtx_setParameter(cctx, self._C_DICT_ID_FLAG, 0), "setDictIDFlag")
                self._check(self.lib.ZSTD_CCtx_refPrefix(cctx, base_bytes, len(base_bytes)), "refPrefix")
                n = self._check(self.lib.ZSTD_compress2(cctx, out, cap, data, len(data)), "compress2")
            else:
                n = self._check(
                    self.lib.ZSTD_compress_usingDict(
                        cctx, out, cap, data, len(data), base_bytes, len(base_bytes), int(level)
                    ),
                    "compress_usingDict",
                )
            return out.raw[:n]
        finally:
            self.lib.ZSTD_freeCCtx(cctx)

    _MAX_DECOMPRESS_BYTES = 64 * 1024 * 1024

    def _decompress_sized(self, frame: bytes, fn_call) -> bytes:
        fcs = int(self.lib.ZSTD_getFrameContentSize(frame, len(frame)))
        if fcs == self._CONTENTSIZE_ERROR:
            raise ValueError("Invalid zstd frame header")
        if fcs == self._CONTENTSIZE_UNKNOWN:
            # Grow output buffer geometrically for streaming/unknown-size legacy frames
            cap = max(65536, len(frame) * 8)
            while cap <= self._MAX_DECOMPRESS_BYTES:
                out = ctypes.create_string_buffer(cap)
                rc = fn_call(out, cap)
                if not self.lib.ZSTD_isError(rc):
                    return out.raw[: int(rc)]
                err_name = self.lib.ZSTD_getErrorName(rc).decode("utf-8", errors="replace")
                if "Destination buffer is too small" in err_name:
                    cap *= 2
                    continue
                raise ValueError(f"libzstd decompress failed: {err_name}")
            raise ValueError("libzstd decompress exceeded 64 MB unknown-size ceiling")
        if fcs > self._MAX_DECOMPRESS_BYTES:
            raise ValueError(
                f"libzstd frame content size {fcs:,} B exceeds {self._MAX_DECOMPRESS_BYTES:,} B safety ceiling"
            )
        out = ctypes.create_string_buffer(max(1, fcs))
        n = self._check(fn_call(out, fcs), "decompress")
        return out.raw[:n]

    def decompress_plain(self, frame: bytes) -> bytes:
        dctx = self.lib.ZSTD_createDCtx()
        if not dctx:
            raise RuntimeError("ZSTD_createDCtx failed")
        try:
            return self._decompress_sized(
                frame, lambda out, cap: self.lib.ZSTD_decompressDCtx(dctx, out, cap, frame, len(frame))
            )
        finally:
            self.lib.ZSTD_freeDCtx(dctx)

    def decompress_with_ddict(self, frame: bytes, ddict_ptr: int) -> bytes:
        dctx = self.lib.ZSTD_createDCtx()
        if not dctx:
            raise RuntimeError("ZSTD_createDCtx failed")
        try:
            return self._decompress_sized(
                frame,
                lambda out, cap: self.lib.ZSTD_decompress_usingDDict(dctx, out, cap, frame, len(frame), ddict_ptr),
            )
        finally:
            self.lib.ZSTD_freeDCtx(dctx)

    def decompress_raw_dict(self, frame: bytes, base_bytes: bytes) -> bytes:
        dctx = self.lib.ZSTD_createDCtx()
        if not dctx:
            raise RuntimeError("ZSTD_createDCtx failed")
        try:
            if self._has_d_ref_prefix:
                # Strict raw-content prefix (inverse of ZSTD_CCtx_refPrefix; never sniffs 0xEC30A437 dict magic!)
                self._check(self.lib.ZSTD_DCtx_refPrefix(dctx, base_bytes, len(base_bytes)), "DCtx_refPrefix")
                return self._decompress_sized(
                    frame, lambda out, cap: self.lib.ZSTD_decompressDCtx(dctx, out, cap, frame, len(frame))
                )
            return self._decompress_sized(
                frame,
                lambda out, cap: self.lib.ZSTD_decompress_usingDict(
                    dctx, out, cap, frame, len(frame), base_bytes, len(base_bytes)
                ),
            )
        finally:
            self.lib.ZSTD_freeDCtx(dctx)


_ZSTD_INIT_LOCK = threading.RLock()
_ZSTD_TLS = threading.local()
_ZSTD_MAX_DECOMPRESS_BYTES = 64 * 1024 * 1024
_CTYPES_ZSTD_SINGLETON: Optional[_CtypesZstdLib] = None
_CTYPES_ZSTD_PROBED: bool = False
_ZSTD_DICT_STATE: Optional[dict] = None


def _get_ctypes_zstd() -> Optional[_CtypesZstdLib]:
    global _CTYPES_ZSTD_SINGLETON, _CTYPES_ZSTD_PROBED
    if _CTYPES_ZSTD_PROBED:
        return _CTYPES_ZSTD_SINGLETON
    with _ZSTD_INIT_LOCK:
        if _CTYPES_ZSTD_PROBED:
            return _CTYPES_ZSTD_SINGLETON
        cands: list[str] = []
        found = ctypes.util.find_library("zstd")
        if found:
            cands.append(found)
        cands.extend([
            "/opt/homebrew/lib/libzstd.dylib",
            "/usr/local/lib/libzstd.dylib",
            "/usr/lib/libzstd.dylib",
            "libzstd.dylib",
            "libzstd.so.1",
            "libzstd.so",
        ])
        for p_lib in cands:
            try:
                _CTYPES_ZSTD_SINGLETON = _CtypesZstdLib(p_lib)
                break
            except OSError:
                continue
        _CTYPES_ZSTD_PROBED = True
        return _CTYPES_ZSTD_SINGLETON


def _zstd_available() -> bool:
    return (_zstd is not None) or (_get_ctypes_zstd() is not None)


def _zstd_frame_dict_id(frame: bytes) -> int:
    if _zstd is not None:
        return int(_zstd.get_frame_parameters(frame).dict_id)
    clib = _get_ctypes_zstd()
    if clib is not None:
        return clib.get_dict_id_from_frame(frame)
    raise RuntimeError("Payload uses zstd; install `zstandard` or `libzstd` to decode.")


def _load_verified_code_dict(*, require: bool = False, dict_path: Optional[Path] = None) -> Optional[dict]:
    """Verify SHA-256 and ZSTD_DICT_ID of speedcast_code_128k.zdict and cache singleton CDict(19)/DDict."""
    global _ZSTD_DICT_STATE
    if dict_path is None and _ZSTD_DICT_STATE is not None:
        return _ZSTD_DICT_STATE
    path = dict_path if dict_path is not None else (Path(__file__).resolve().parent / ZSTD_DICT_FILENAME)
    clib_pre = None if _zstd is not None else _get_ctypes_zstd()
    with _ZSTD_INIT_LOCK:
        if dict_path is None and _ZSTD_DICT_STATE is not None:
            return _ZSTD_DICT_STATE
        if not path.is_file():
            if require:
                raise ValueError(f"Required zstd code dictionary missing: {path}")
            return None
        raw_dict = path.read_bytes()
        sha_hex = hashlib.sha256(raw_dict).hexdigest()
        if sha_hex != ZSTD_DICT_SHA256:
            raise ValueError(
                f"zstd dictionary SHA-256 mismatch for {path.name}: got {sha_hex}, expected {ZSTD_DICT_SHA256}"
            )
        state: dict = {"raw": raw_dict, "sha256": sha_hex, "dict_id": 0, "path": str(path)}
        if _zstd is not None:
            zd = _zstd.ZstdCompressionDict(raw_dict)
            did = int(zd.dict_id())
            if did != ZSTD_DICT_ID:
                raise ValueError(
                    f"zstd dictionary ID mismatch for {path.name}: got 0x{did:08x}, expected 0x{ZSTD_DICT_ID:08x}"
                )
            zd.precompute_compress(level=19)
            state["dict_id"] = did
            state["zstd_dict"] = zd
        else:
            clib = clib_pre if clib_pre is not None else _get_ctypes_zstd()
            if clib is None:
                if require:
                    raise RuntimeError("No zstd backend available (install `zstandard` or `libzstd`).")
                return None
            did = clib.get_dict_id_from_dict(raw_dict)
            if did != ZSTD_DICT_ID:
                raise ValueError(
                    f"zstd dictionary ID mismatch for {path.name}: got 0x{did:08x}, expected 0x{ZSTD_DICT_ID:08x}"
                )
            state["dict_id"] = did
            state["ctypes_lib"] = clib
            state["ctypes_cdict"] = clib.create_cdict(raw_dict, level=19)
            state["ctypes_ddict"] = clib.create_ddict(raw_dict)
        if dict_path is None:
            _ZSTD_DICT_STATE = state
        return state


def _zstd_check_frame_size_ceiling(frame: bytes) -> None:
    if _zstd is not None:
        fp = _zstd.get_frame_parameters(frame)
        cs = int(fp.content_size)
        if cs >= 0 and cs != _CtypesZstdLib._CONTENTSIZE_UNKNOWN and cs > _ZSTD_MAX_DECOMPRESS_BYTES:
            raise ValueError(
                f"zstd frame content size {cs:,} B exceeds {_ZSTD_MAX_DECOMPRESS_BYTES:,} B safety ceiling"
            )


def _zstd_compress_plain(data: bytes) -> bytes:
    if _zstd is not None:
        cctx = getattr(_ZSTD_TLS, "plain_cctx", None)
        if cctx is None:
            cctx = _zstd.ZstdCompressor(level=19)
            _ZSTD_TLS.plain_cctx = cctx
        return cctx.compress(data)
    clib = _get_ctypes_zstd()
    if clib is None:
        raise RuntimeError("No zstd backend available")
    return clib.compress_plain(data, level=19)


def _zstd_compress_fast_plain(data: bytes, level: int = 3) -> bytes:
    """Fast plain zstd probe (~0.4-1.5 ms, no dict) to verify FL2 delta beats cold self-compression."""
    lvl = int(level)
    if _zstd is not None:
        attr = f"fast_plain_cctx_{lvl}"
        cctx = getattr(_ZSTD_TLS, attr, None)
        if cctx is None:
            cctx = _zstd.ZstdCompressor(level=lvl)
            setattr(_ZSTD_TLS, attr, cctx)
        return cctx.compress(data)
    clib = _get_ctypes_zstd()
    if clib is None:
        raise RuntimeError("No zstd backend available")
    return clib.compress_plain(data, level=lvl)


def _zstd_compress_with_pinned_dict(data: bytes, dstate: dict) -> bytes:
    if "zstd_dict" in dstate and _zstd is not None:
        zd = dstate["zstd_dict"]
        if getattr(_ZSTD_TLS, "dict_obj", None) is not zd:
            _ZSTD_TLS.dict_obj = zd
            _ZSTD_TLS.dict_cctx = _zstd.ZstdCompressor(level=19, dict_data=zd)
            _ZSTD_TLS.dict_dctx = _zstd.ZstdDecompressor(dict_data=zd)
        return _ZSTD_TLS.dict_cctx.compress(data)
    return dstate["ctypes_lib"].compress_with_cdict(data, dstate["ctypes_cdict"])


_ZSTD_DELTA_LEVEL = 6


def _zstd_compress_raw_dict(data: bytes, base_bytes: bytes, level: int = _ZSTD_DELTA_LEVEL) -> bytes:
    """Fast FL2 raw-prefix delta compression (v2.1.1):
    Prefers libzstd ZSTD_CCtx_refPrefix at level=6 (~1.2 ms / 84 B on 651 KB, ~8.5 ms / 526 B on
    5 MB binary, 100% standard zstd raw-prefix frame decodable by both python-zstandard & libzstd).
    Falls back to python-zstandard (level=6 without LDM <=1.5 MB; level=19+LDM >1.5 MB)."""
    clib = _get_ctypes_zstd()
    if clib is not None:
        return clib.compress_raw_dict(data, base_bytes, level=int(level))
    if _zstd is not None:
        d_raw = _zstd.ZstdCompressionDict(base_bytes, dict_type=_zstd.DICT_TYPE_RAWCONTENT)
        tot_len = len(base_bytes) + len(data)
        need_wlog = max(20, min(25, int(math.ceil(math.log2(max(tot_len, 1024))))))
        if len(base_bytes) <= 1_048_576 and tot_len <= 2_097_152:
            params = _zstd.ZstdCompressionParameters.from_level(
                int(level), window_log=need_wlog, enable_ldm=False, write_dict_id=False
            )
        else:
            params = _zstd.ZstdCompressionParameters.from_level(
                19, window_log=need_wlog, enable_ldm=True, write_dict_id=False
            )
        return _zstd.ZstdCompressor(compression_params=params, dict_data=d_raw).compress(data)
    raise RuntimeError("No zstd backend available for delta compression")


def _zstd_decompress_raw_dict(frame: bytes, base_bytes: bytes) -> bytes:
    if _zstd is not None:
        _zstd_check_frame_size_ceiling(frame)
        d_raw = _zstd.ZstdCompressionDict(base_bytes, dict_type=_zstd.DICT_TYPE_RAWCONTENT)
        return _zstd.ZstdDecompressor(dict_data=d_raw).decompress(frame, max_output_size=_ZSTD_MAX_DECOMPRESS_BYTES)
    clib = _get_ctypes_zstd()
    if clib is None:
        raise RuntimeError("Payload uses zstd-delta; install `zstandard` or `libzstd` to decode.")
    return clib.decompress_raw_dict(frame, base_bytes)


def _shannon_entropy_sample(data: bytes) -> float:
    """Fast 4 KB (+ mid 4 KB when > 16 KB) Shannon entropy H0 in bits/byte."""
    n = len(data)
    if n < 256:
        return 0.0
    if n <= 4096:
        counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
        tot = float(n)
    elif n <= 16_384:
        counts = np.bincount(np.frombuffer(data[:4096], dtype=np.uint8), minlength=256)
        tot = 4096.0
    else:
        mid = (n - 4096) // 2
        counts = (
            np.bincount(np.frombuffer(data[:4096], dtype=np.uint8), minlength=256)
            + np.bincount(np.frombuffer(data[mid : mid + 4096], dtype=np.uint8), minlength=256)
        )
        tot = 8192.0
    nz = counts[counts > 0].astype(np.float64)
    p = nz / tot
    return float(-np.sum(p * np.log2(p)))


def compress_payload(
    data: bytes,
    prefer_zstd: bool = True,
    *,
    delta_base: Optional[bytes] = None,
    delta_cache: Optional[DeltaBaseCache] = None,
) -> tuple[int, bytes]:
    """v2.1b Classical Rate-Aware Source Router + FL2 Zero-Header Rolling Delta.
    - Fast 4 KB (+ mid 4 KB) entropy gate: H0 > 7.90 b/B -> CODEC_RAW immediately.
    - <= 150 KiB (153,600 B): races zstd-19+pinned_dict vs zstd-19 plain vs raw (lzma-6 only if zstd unavailable).
    - > 150 KiB: single-pass lzma-6 vs raw directly (zero wasted serial zstd+zlib+lzma races).
    - Drops zlib-9 from TX completely (CODEC_ZLIB remains supported on RX for legacy bursts).
    - FL2 Delta: if delta_base (or delta_cache.latest()) is given, emits CODEC_ZSTD_DELTA iff 8+len(delta) < len(cold)."""
    best_codec = CODEC_RAW
    best_bytes = data
    has_zstd = _zstd_available()

    # v2.1.1 P1 work elimination: try FL2 rolling delta FIRST (level=6 via ZSTD_CCtx_refPrefix, ~1.2 ms!).
    # Short-circuit cold lzma-6/zstd-19 ONLY when delta beats a fast plain cold zstd-3 probe by >=2x AND
    # >16 B, preventing unrelated self-compressible payloads (zeros/JSON/CSV) from emitting bogus
    # CODEC_ZSTD_DELTA tied to an unrelated base or skipping smaller cold zstd-19/lzma-6!
    base_b = delta_base if delta_base is not None else (delta_cache.latest() if delta_cache is not None else None)
    delta_candidate: Optional[bytes] = None
    if base_b and has_zstd:
        base_prefix = hashlib.sha256(base_b).digest()[:DELTA_PREFIX_BYTES]
        delta_payload = base_prefix + _zstd_compress_raw_dict(data, base_b)
        if len(delta_payload) < len(best_bytes):
            if len(data) >= 8192 and len(delta_payload) <= max(2048, len(data) // 16):
                cold_fast = _zstd_compress_fast_plain(data, level=3)
                if len(delta_payload) * 2 <= len(cold_fast) and (len(delta_payload) + 16) < len(cold_fast):
                    return CODEC_ZSTD_DELTA, delta_payload
                if len(cold_fast) <= len(delta_payload):
                    if prefer_zstd and len(cold_fast) < len(best_bytes):
                        best_codec, best_bytes = CODEC_ZSTD, cold_fast
                else:
                    cold_l6 = _zstd_compress_fast_plain(data, level=_ZSTD_DELTA_LEVEL)
                    if len(cold_l6) <= len(delta_payload):
                        if prefer_zstd and len(cold_l6) < len(best_bytes):
                            best_codec, best_bytes = CODEC_ZSTD, cold_l6
                    else:
                        delta_candidate = delta_payload
            else:
                delta_candidate = delta_payload

    h0 = _shannon_entropy_sample(data)
    if h0 <= ENTROPY_RAW_CUTOFF_BPB:
        if len(data) <= CLASSICAL_DICT_MAX_BYTES:
            if prefer_zstd and has_zstd:
                z_plain = _zstd_compress_plain(data)
                if len(z_plain) < len(best_bytes):
                    best_codec, best_bytes = CODEC_ZSTD, z_plain
                dstate = _load_verified_code_dict(require=False)
                if dstate is not None:
                    z_dict = _zstd_compress_with_pinned_dict(data, dstate)
                    if len(z_dict) < len(best_bytes):
                        best_codec, best_bytes = CODEC_ZSTD, z_dict
            elif len(data) >= 512:
                lz_b = lzma.compress(data, preset=6)
                if len(lz_b) < len(best_bytes):
                    best_codec, best_bytes = CODEC_LZMA, lz_b
        else:
            lz_b = lzma.compress(data, preset=6)
            if len(lz_b) < len(best_bytes):
                best_codec, best_bytes = CODEC_LZMA, lz_b

    # Only emit CODEC_ZSTD_DELTA on non-short-circuit paths if it strictly beats both final cold AND
    # equal-level plain zstd-6 (proving base_b contributed real cross-file savings!).
    if delta_candidate is not None and len(delta_candidate) < len(best_bytes):
        cold_l6 = _zstd_compress_fast_plain(data, level=_ZSTD_DELTA_LEVEL)
        if len(delta_candidate) < len(cold_l6):
            best_codec, best_bytes = CODEC_ZSTD_DELTA, delta_candidate
        elif prefer_zstd and len(cold_l6) < len(best_bytes):
            best_codec, best_bytes = CODEC_ZSTD, cold_l6

    return best_codec, best_bytes


def decompress_payload(
    codec: int,
    data: bytes,
    *,
    delta_base: Optional[bytes] = None,
    delta_cache: Optional[DeltaBaseCache] = None,
    expected_base_tag: Optional[int] = None,
) -> bytes:
    if codec == CODEC_RAW:
        return data
    if codec == CODEC_ZSTD:
        if not _zstd_available():
            raise RuntimeError("Payload uses zstd; install `zstandard` or `libzstd` to decode.")
        frame_did = _zstd_frame_dict_id(data)
        if frame_did == 0:
            if _zstd is not None:
                _zstd_check_frame_size_ceiling(data)
                dctx = getattr(_ZSTD_TLS, "plain_dctx", None)
                if dctx is None:
                    dctx = _zstd.ZstdDecompressor()
                    _ZSTD_TLS.plain_dctx = dctx
                return dctx.decompress(data, max_output_size=_ZSTD_MAX_DECOMPRESS_BYTES)
            clib = _get_ctypes_zstd()
            assert clib is not None
            return clib.decompress_plain(data)
        if frame_did == ZSTD_DICT_ID:
            dstate = _load_verified_code_dict(require=True)
            assert dstate is not None
            if "zstd_dict" in dstate and _zstd is not None:
                _zstd_check_frame_size_ceiling(data)
                zd = dstate["zstd_dict"]
                if getattr(_ZSTD_TLS, "dict_obj", None) is not zd:
                    _ZSTD_TLS.dict_obj = zd
                    _ZSTD_TLS.dict_cctx = _zstd.ZstdCompressor(level=19, dict_data=zd)
                    _ZSTD_TLS.dict_dctx = _zstd.ZstdDecompressor(dict_data=zd)
                return _ZSTD_TLS.dict_dctx.decompress(data, max_output_size=_ZSTD_MAX_DECOMPRESS_BYTES)
            return dstate["ctypes_lib"].decompress_with_ddict(data, dstate["ctypes_ddict"])
        raise ValueError(
            f"Unknown zstd dictionary ID 0x{frame_did:08x} (expected 0 or 0x{ZSTD_DICT_ID:08x})"
        )
    if codec == CODEC_LZMA:
        return lzma.decompress(data)
    if codec == CODEC_ZLIB:
        return zlib.decompress(data)
    if codec == CODEC_ZSTD_DELTA:
        if len(data) < DELTA_PREFIX_BYTES:
            raise ValueError(f"Truncated zstd-delta payload ({len(data)} < {DELTA_PREFIX_BYTES} B)")
        req_prefix = data[:DELTA_PREFIX_BYTES]
        req_hex = req_prefix.hex()
        avail: list[str] = []
        matched_base: Optional[bytes] = None
        if delta_base is not None:
            b_pref = hashlib.sha256(delta_base).digest()[:DELTA_PREFIX_BYTES]
            avail.append(b_pref.hex())
            if b_pref == req_prefix:
                matched_base = delta_base
        if matched_base is None and delta_cache is not None:
            matched_base = delta_cache.get(req_prefix)
            for p_hex in delta_cache.prefixes_hex():
                if p_hex not in avail:
                    avail.append(p_hex)
        if expected_base_tag is not None and (req_prefix[0] & 0x7F) != (int(expected_base_tag) & 0x7F):
            raise DeltaBaseMismatchError(req_hex, tuple(avail))
        if matched_base is None:
            raise DeltaBaseMismatchError(req_hex, tuple(avail))
        if not _zstd_available():
            raise RuntimeError("Payload uses zstd-delta; install `zstandard` or `libzstd` to decode.")
        return _zstd_decompress_raw_dict(data[DELTA_PREFIX_BYTES:], matched_base)
    raise ValueError(f"Unknown compression codec ID {codec}")


# =============================================================================
# 3. OFDM PHY Constants & Profiles (48 kHz Real-Valued Baseband OFDM)
# =============================================================================

FS = 48_000
RATE_MULT = 1
N_FFT = 1024
CP_BASE_TABLE = (256, 384, 512, 768, 128, 64, 32, 16)  # 5.33, 8.00, 10.67, 16.00, 2.67, 1.33, 0.67, 0.33 ms (exact 3-bit cp_id)
CP_TABLE = CP_BASE_TABLE
CP_TO_ID = {cp: idx for idx, cp in enumerate(CP_TABLE)}
DEFAULT_N_CP = 256
DF = FS / N_FFT                  # 46.875 Hz

WAKE_TONE_LEN = 24_000           # 500 ms low-level 500 Hz wake tone: opens DAC/ADC anti-pop mute gates!
WARM_WAKE_TONE_LEN = 1_920       #  40 ms warm-link wake tone (<20 s since previous TX)
WAKE_GAP_LEN = 960               #  20 ms quiet gap between wake tone and chirp
GUARD_LEAD = WAKE_TONE_LEN + WAKE_GAP_LEN
CHIRP_LEN = 3840                 # 80 ms linear chirp
CHIRP_F0 = 2000.0
CHIRP_F1 = 14000.0
CHIRP_GAP = 256                  # 5.33 ms gap before training symbols
N_TRAIN = 4                      # 4 identical known OFDM training symbols (+6 dB H_est gain)

HEADER_MAGIC = b"SM"
HEADER_V1 = 1                    # Standard fixed profiles (v0.2 wire-compatible + cp_id in flags)
HEADER_V2 = 2                    # Calibrated custom-band profile (carries bin_lo/bin_hi/cp_id over the air!)
HEADER_V3 = 3                    # v1.1a+ extended header (8-bit prof_id >= 16, n_fft code, AIC pilot & short-tail flags)
HEADER_RS_NSYM = 20              # 15 header bytes + 20 RS parity bytes = 35 bytes = 280 BPSK bits
HEADER_DATA_BYTES = 15
HEADER_TOTAL_BYTES = HEADER_DATA_BYTES + HEADER_RS_NSYM
_V3_FFT_BY_CODE = {0: 1024, 1: 2048, 2: 4096, 3: 8192}
_V3_CODE_BY_FFT = {v: k for k, v in _V3_FFT_BY_CODE.items()}


@dataclass(frozen=True)
class ModemProfile:
    id: int
    name: str
    bin_lo: int
    bin_hi: int
    pilot_step: int
    bits_per_sym: int
    rs_nsym: int
    n_fft: int = 1024
    bit_profile: Optional[tuple[tuple[int, int, int], ...]] = None
    pas_profile: Optional[tuple[tuple, ...]] = None
    pas_mode: str = "4m"
    notched_bins: tuple[int, ...] = ()

    @property
    def is_dmt(self) -> bool:
        return self.bit_profile is not None

    @property
    def is_pas(self) -> bool:
        return self.pas_profile is not None

    @property
    def is_mlc(self) -> bool:
        return self.pas_mode in ("mlc", "mlc2")

    @property
    def is_mlc2(self) -> bool:
        return self.pas_mode == "mlc2"

    @property
    def is_coded_ofdm(self) -> bool:
        return self.bit_profile is not None or self.pas_profile is not None

    @property
    def active_bins(self) -> np.ndarray:
        return np.arange(self.bin_lo, self.bin_hi, dtype=np.int32)

    @property
    def pilot_bins(self) -> np.ndarray:
        return self.active_bins[:: self.pilot_step]

    @property
    def data_local_idx(self) -> np.ndarray:
        ab = self.active_bins
        mask = np.ones(len(ab), dtype=bool)
        mask[:: self.pilot_step] = False
        if self.notched_bins:
            mask &= ~np.isin(ab, self.notched_bins)
        return np.flatnonzero(mask).astype(np.int32)

    @property
    def notched_local_idx(self) -> np.ndarray:
        if not self.notched_bins:
            return np.empty(0, dtype=np.int32)
        return np.flatnonzero(np.isin(self.active_bins, self.notched_bins)).astype(np.int32)

    @property
    def data_bins(self) -> np.ndarray:
        return self.active_bins[self.data_local_idx]

    @property
    def data_bits_vec(self) -> np.ndarray:
        db = self.data_bins
        if self.bit_profile is None:
            return np.full(len(db), self.bits_per_sym, dtype=np.int32)
        bv = np.full(len(db), 12, dtype=np.int32)
        for lo, hi, b in self.bit_profile:
            bv[(db >= lo) & (db < hi)] = b
        return bv


# Per-band DMT bit-loading tables:
# - `dmt` & `dmt-1m`: N_FFT=1024 (DF=46.875 Hz, bins 16..472 = 0.75-22.125 kHz, 1/16 pilots = 58 stereo pilots)
#   Matched to real USB-audio DPLL wander (2x faster 44.1 Hz warp tracking, 4x less intra-symbol ICI than N_FFT=2048,
#   zero noisy <500 Hz / >22.2 kHz rolloff edges, and +5 to +13 dB coding margin on 56-59 dB hardware!).
_DMT_BITS_SOLID = (
    (16, 160, 18),  # 0.75-7.50 kHz: 262,144-QAM (270 stereo carriers w/ +1.0 dB boost -> ~59-60 dB vs 54 dB = +5-6 dB margin!)
    (160, 352, 16), # 7.50-16.5 kHz:  65,536-QAM (360 stereo carriers -> ~57-58 dB vs 48 dB = +9-10 dB margin!)
    (352, 472, 14), # 16.5-22.1 kHz:  16,384-QAM (224 stereo carriers -> ~54-56 dB vs 42 dB = +12-14 dB margin!)
)
_DMT_BITS_1M = (
    (16, 32, 18),   # 0.75-1.50 kHz:   262,144-QAM ( 30 stereo carriers w/ +0.7 dB net boost)
    (32, 64, 20),   # 1.50-3.00 kHz: 1,048,576-QAM (1M-QAM! 60 stereo carriers w/ +4.0 dB net boost -> ~63 dB vs 60 dB!)
    (64, 160, 18),  # 3.00-7.50 kHz:   262,144-QAM (180 stereo carriers w/ +0.7 dB net boost)
    (160, 352, 16), # 7.50-16.5 kHz:    65,536-QAM (360 stereo carriers)
    (352, 472, 14), # 16.5-22.1 kHz:    16,384-QAM (224 stereo carriers)
)
_DMT_BITS_STUDIO = (
    (8, 21, 16),    # 0.19-0.49 kHz:    65,536-QAM (N_FFT=2048 studio <1ns jitter ADCs)
    (21, 947, 20),  # 0.49-22.2 kHz: 1,048,576-QAM (1M-QAM full band!)
    (947, 976, 16), # 22.2-22.9 kHz:    65,536-QAM
)
# Per-band 5-MSB Prefix-PAS + C99 R=10/11 QC-LDPC profiles (4,194,304-QAM = 2048-PAM x 2048-PAM!):
# Matched to live Mac-A -> Cubilux 7-slice hardware SNR curve (50.2 / 55.8 / 60.5 / 62.9 / 61.7 / 59.6 / 58.4 dB):
# Flat TX power across all 854 stereo carriers (bins 16..472 = 0.75-22.125 kHz, 1/16 pilots); zero water-filling IMD!
_PAS_BANDS_4M = (
    (16, 32, 2.00),    # 0.75-1.50 kHz ( 15 car/ch): cliff ~43.8 dB vs 50.2 dB (+6.4 dB margin vs AC-coupling ISI!)
    (32, 64, 3.25),    # 1.50-3.00 kHz ( 30 car/ch): cliff ~51.3 dB vs 55.8 dB (+4.5 dB margin!)
    (64, 368, 4.30),   # 3.00-17.25 kHz (285 car/ch): 4M-QAM! cliff ~57.7 dB vs 60.5-62.9 dB (+2.8..5.2 dB margin!)
    (368, 472, 3.80),  # 17.25-22.1 kHz ( 97 car/ch): 262K-1M eff, cliff ~54.7 dB vs 58.4-59.6 dB (+3.7..4.9 dB!)
)
_PAS_BANDS_TURBO = (
    (16, 32, 2.15),    # 0.75-1.50 kHz ( 15 car/ch): cliff ~44.7 dB vs 50.4 dB (+5.7 dB margin)
    (32, 64, 3.45),    # 1.50-3.00 kHz ( 30 car/ch): cliff ~52.6 dB vs 55.7 dB (+3.1 dB margin)
    (64, 128, 4.40),   # 3.00-6.00 kHz ( 60 car/ch): cliff ~58.3 dB vs 60.3 dB (+2.0 dB margin)
    (128, 240, 4.65),  # 6.00-11.25 kHz (105 car/ch): 4M-QAM peak! cliff ~59.8 dB vs 62.3-62.9 dB (+2.5..3.1 dB!)
    (240, 368, 4.50),  # 11.25-17.25 kHz (120 car/ch): 4M-QAM! cliff ~58.9 dB vs 61.0-61.7 dB (+2.1..2.8 dB!)
    (368, 472, 3.90),  # 17.25-22.1 kHz ( 97 car/ch): cliff ~55.3 dB vs 56.8-58.7 dB (+1.5..3.4 dB!)
)
_PAS_BANDS_16M_48K = (
    (16, 32, 4.80),    # 0.75-1.50 kHz: 16M-QAM low band (balanced / studio)
    (32, 64, 5.40),    # 1.50-3.00 kHz: 16M-QAM lower-mid
    (64, 368, 5.75),   # 3.00-17.25 kHz: 16M-QAM core (cliff ~66.9 dB -> ~740 kbps @ 48 kHz!)
    (368, 472, 5.40),  # 17.25-22.1 kHz: 16M-QAM upper core (cliff ~64.8 dB)
)
_PAS_BANDS_4M_96K = (
    (16, 64, 3.80),
    (64, 480, 4.70),
    (480, 768, 4.20),
    (768, 944, 3.40),
)
_PAS_BANDS_16M_96K = (
    (16, 64, 4.80),
    (64, 480, 5.75),
    (480, 768, 5.20),
    (768, 944, 4.10),
)
_PAS_BANDS_4M_192K = (
    (16, 64, 3.80),
    (64, 864, 4.75),   # 3.0-40.5 kHz flat balanced core
    (864, 1280, 3.90), # 40.5-60.0 kHz Delta-Sigma transition
    (1280, 1600, 2.80),# 60.0-75.0 kHz ultrasonic taper
    (1600, 1888, 1.80),# 75.0-88.5 kHz ultrasonic skirt
)
_PAS_BANDS_16M_192K = (
    (16, 64, 4.80),
    (64, 864, 5.75),   # 3.0-40.5 kHz 16M-QAM core!
    (864, 1280, 4.40), # 40.5-60.0 kHz Delta-Sigma transition
    (1280, 1600, 3.00),# 60.0-75.0 kHz ultrasonic taper
    (1600, 1888, 1.80),# 75.0-88.5 kHz ultrasonic skirt
)
# Per-band 7-MSB (128-bucket) 64M-QAM Prefix-PAS + BitPlane-Reg3 Z=768 Exact SP-BP + BICM-ID + 2% Cauchy outer code:
# Locked to live Mac A -> Cubilux 32-tap TEQ + Pass-2 Virtual-Pilot hardware ceiling (+2.5 dB safe margin -> ~851.5 kbps steady!).
# Wide core band (16..240) minimizes 128-bucket finite-length CCDM rate loss.
_PAS_BANDS_SHANNON_48K = (
    (4, 16, 3.00),     # 0.19-0.75 kHz ( 11 car/ch): 52.0 dB post-TEQ vs ~49.4 dB cliff
    (16, 240, 6.05),   # 0.75-11.25 kHz (220 car/ch): wide 64M-QAM core (68.2-72.4 dB post-TEQ -> ~851.5 kbps net!)
    (240, 368, 5.55),  # 11.25-17.25 kHz (126 car/ch): 67.4-70.3 dB post-TEQ
    (368, 472, 4.95),  # 17.25-22.125 kHz (103 car/ch): 63.7 dB post-TEQ
    (472, 488, 2.00),  # 22.125-22.875 kHz ( 16 car/ch): 46.0 dB Nyquist skirt
)
_PAS_BANDS_SHANNON_96K = (
    (4, 32, 3.50),
    (32, 480, 6.10),
    (480, 768, 5.40),
    (768, 944, 4.30),
)
_PAS_BANDS_SHANNON_192K = (
    (4, 32, 3.50),
    (32, 864, 6.10),
    (864, 1280, 4.70),
    (1280, 1600, 3.20),
    (1600, 1888, 2.00),
)
_PAS_SHANNON_TX_RMS_DBFS = -15.5  # Exact 0.000% clip Gaussian-PAPR peak on live Mac A -> Cubilux bench
# Per-band 5-MSB (32-bucket, lsb=8) 256M-QAM (16384-PAM, R=13/14, Z=1024, FP64 Log-MAP) Prefix-PAS profiles:
# Empirical live champion @ 48 kHz (vol=88%, [0] Apple USB-C -> [2] Cubilux Line IN, 0 xruns):
#   N_FFT=8192 (df=5.859375 Hz, bins 32..3776 = 187.5-22,125 Hz, 1/512 pilots = 0.214%, CP=128 = 1.538% tax ->
#   1.75% total PHY tax with 0% post-CP tail ISI!), 2-sym Hadamard DMT train (-347 ms framing!), Orthogonal AIC
#   guard-well (g_half=64, bins 3776..3904 around 22.5 kHz pilot -> 0.80% power, 0.210 ns live floor!),
#   1-Pole AC-Coupling IIR + 32-tap TEQ -> live 1,081.3 kbps Shannon / >1,000 kbps full-packet net_air_kbps raw wire!
# Note: with lsb=8, total info b/2D = 2*(8.0 + H_msb) and AWGN cliff ~ 49.5 + 6.0206*H_msb dB.
_PAS_BANDS_256M_48K = (
    (32,   128, 3.75),   # 0.19-0.75 kHz (  96 bins): cliff 72.08 vs 73.05 dB live (23.50 b/2D)
    (128,  512, 4.08),   # 0.75-3.00 kHz ( 384 bins): cliff 74.06 vs 74.88 dB live (24.16 b/2D)
    (512, 1920, 4.16),   # 3.00-11.25 kHz(1408 bins): 256M-QAM core! cliff 74.55 vs 75.29 dB live (24.32 b/2D)
    (1920,2944, 4.13),   # 11.25-17.25kHz(1024 bins): cliff 74.37 vs 75.16 dB live (24.26 b/2D)
    (2944,3776, 3.98),   # 17.25-22.125k ( 832 bins): cliff 73.46 vs 74.33 dB live (23.96 b/2D)
)
_PAS_BANDS_256M_96K = (
    (8, 64, 3.20),
    (64, 960, 4.55),
    (960, 1536, 4.10),
    (1536, 1888, 3.20),
)
_PAS_BANDS_256M_192K = (
    (8, 64, 3.20),
    (64, 1728, 4.55),
    (1728, 2560, 3.60),
    (2560, 3200, 2.40),
    (3200, 3776, 1.50),
)
_PAS_256M_TX_RMS_DBFS = -13.8
_PAS_256M_TX_PK4_LIMIT_DBFS = -0.55
_PAS_256M_PILOT_DBFS = -22.0
_PAS_256M_PILOT_HZ_BASE = 22_500.0

# Speedcast v2.0 `pas-mlc` (id=17, HEADER_V3, dual-granularity M_CW=16384 / 9216, N=256 BP-ESS):
# - Carrier-proportional 6-band edges aligned to exact 64 (N=8192) & 36 (N=2048) ESS block shares,
#   isolating the Cubilux 21.44-22.125 kHz AA-skirt / spur zone into Band 5 so uncoded Stage-2 never slips!
# - Permanent f-df spur poison-bin notch: bins 3624..3629 (N=8192) and bins 906..907 (N=2048)
# - Symmetric L/R per-symbol 4x rail-riding (-14.1 dBFS nominal RMS, L=-1.75 dBFS, R=-1.75 dBFS) + M=8 Pilot-Walsh SLM
#   (+0.57 dB median TX power & +1.25 dB worst-symbol PAPR tail reduction with zero modulator overloads!)
# - Bresenham cross-band synchronized time-localized CW mapping (1 dead symbol touches <=2 CWs -> 100% Cauchy recovery!)
_PAS_MLC_NOTCH_8192: tuple[int, ...] = (3624, 3625, 3626, 3627, 3628, 3629)
_PAS_MLC_NOTCH_2048: tuple[int, ...] = (906, 907)
# Speedcast v2.2 `pas-mlc-v2` (id=18, HEADER_V3):
# - Widened 13-bin N=8192 notch 3620..3632 (21,210.9-21,281.3 Hz) & 1:1 mirrored 4-bin N=2048 notch 905..908
#   (eliminates Cubilux cold-start thermal-drift bin 3623 / 905.75 spur cleanly before warm-up!)
# - Band 4/5 boundary shifted safely below notch (3588 / 887) with -0.60 dB global SNR shift & exact
#   carrier-per-ESS-block balance (57.7..58.5 car/blk on N=8192, 25.3..26.0 car/blk on N=2048), keeping
#   100% of Stage-2 RS(255,251) reverse-concatenation parity inside Band 5 uniform slots.
_PAS_MLC_V2_NOTCH_8192: tuple[int, ...] = tuple(range(3620, 3633))
_PAS_MLC_V2_NOTCH_2048: tuple[int, ...] = (905, 906, 907, 908)
_PAS_MLC_BANDS_8192: tuple[tuple, ...] = (
    (32,   150,  71.47),   # 0.19-0.88 kHz ( 117 car/ch ->  2 ESS blks =  512 syms)
    (150,  500,  73.62),   # 0.88-2.93 kHz ( 350 car/ch ->  6 ESS blks = 1536 syms)
    (500,  1902, 74.08),   # 2.93-11.14kHz (1399 car/ch -> 24 ESS blks = 6144 syms)
    (1902, 2952, 73.88),   # 11.14-17.30kHz(1048 car/ch -> 18 ESS blks = 4608 syms)
    (2952, 3659, 73.50),   # 17.30-21.44kHz( 699 car/ch -> 12 ESS blks = 3072 syms, 3624..3629 notched)
    (3659, 3776, 68.20),   # 21.44-22.12kHz( 117 car/ch ->  2 ESS blks =  512 syms, AA-skirt + 21.6k spur guard)
)
_PAS_MLC_BANDS_2048: tuple[tuple, ...] = (
    (8,   35,  66.00),     # 0.19-0.82 kHz (  26 car/ch ->  1 ESS blk  =  256 syms, CP=64 +4.2 dB med / +2.6 dB p10)
    (35,  139, 71.00),     # 0.82-3.26 kHz ( 103 car/ch ->  4 ESS blks = 1024 syms, CP=64 +1.8 dB med / +0.8 dB p10)
    (139, 475, 71.80),     # 3.26-11.13kHz ( 334 car/ch -> 13 ESS blks = 3328 syms, CP=64 +1.7 dB med / +0.7 dB p10)
    (475, 734, 71.40),     # 11.13-17.20kHz( 257 car/ch -> 10 ESS blks = 2560 syms, CP=64 +1.7 dB med / +0.6 dB p10)
    (734, 889, 70.50),     # 17.20-20.84kHz( 154 car/ch ->  6 ESS blks = 1536 syms, CP=64 +2.8..+3.5 dB med)
    (889, 944, 59.00),     # 20.84-22.12kHz(  52 car/ch ->  2 ESS blks =  512 syms, 906..907 notched + 905..917 AA/spur guard)
)
_PAS_MLC_V2_BANDS_8192: tuple[tuple, ...] = (
    (32,   150,  70.87),   # 0.19-0.88 kHz ( 117 car/ch ->  2 ESS blks =  512 syms, -0.60 dB)
    (150,  500,  73.02),   # 0.88-2.93 kHz ( 350 car/ch ->  6 ESS blks = 1536 syms, -0.60 dB)
    (500,  1902, 73.48),   # 2.93-11.14kHz (1399 car/ch -> 24 ESS blks = 6144 syms, -0.60 dB)
    (1902, 2952, 73.28),   # 11.14-17.30kHz(1048 car/ch -> 18 ESS blks = 4608 syms, -0.60 dB)
    (2952, 3588, 72.90),   # 17.30-21.02kHz( 635 car/ch -> 11 ESS blks = 2816 syms, stops 32 bins before 3620..3632!)
    (3588, 3776, 67.60),   # 21.02-22.12kHz( 174 car/ch ->  3 ESS blks =  768 syms, 3620..3632 notched + AA-skirt guard)
)
_PAS_MLC_V2_BANDS_2048: tuple[tuple, ...] = (
    (8,   35,  65.40),     # 0.19-0.82 kHz (  26 car/ch ->  1 ESS blk  =  256 syms, -0.60 dB)
    (35,  139, 70.40),     # 0.82-3.26 kHz ( 103 car/ch ->  4 ESS blks = 1024 syms, -0.60 dB)
    (139, 475, 71.20),     # 3.26-11.13kHz ( 334 car/ch -> 13 ESS blks = 3328 syms, -0.60 dB)
    (475, 734, 70.80),     # 11.13-17.20kHz( 257 car/ch -> 10 ESS blks = 2560 syms, -0.60 dB)
    (734, 887, 69.90),     # 17.20-20.79kHz( 152 car/ch ->  6 ESS blks = 1536 syms, -0.60 dB)
    (887, 944, 58.40),     # 20.79-22.12kHz(  52 car/ch ->  2 ESS blks =  512 syms, 905..908 notched 1:1 mirror!)
)
_PAS_MLC_ACTIVE_BANDS_8192: tuple[tuple, ...] = _PAS_MLC_BANDS_8192
_PAS_MLC_ACTIVE_BANDS_2048: tuple[tuple, ...] = _PAS_MLC_BANDS_2048
_PAS_MLC_V2_ACTIVE_BANDS_8192: tuple[tuple, ...] = _PAS_MLC_V2_BANDS_8192
_PAS_MLC_V2_ACTIVE_BANDS_2048: tuple[tuple, ...] = _PAS_MLC_V2_BANDS_2048
_PAS_MLC_TX_RMS_DBFS: float = -14.1
_PAS_MLC_TX_PK4_L_DBFS: float = -1.75
_PAS_MLC_TX_PK4_R_DBFS: float = -1.75
_PAS_MLC_SIGMA_INT: float = 0.646
_PAS_MLC_N_FFT_OVERRIDE: Optional[int] = None
_PAS_MLC_CP_OVERRIDE: Optional[int] = None
_PAS_MLC_SHORT_THRESH_BYTES: int = 400_000

PROFILES: dict[str, ModemProfile] = {
    "robust":     ModemProfile(0, "robust",     32, 352,  8,  2, 64), # 1.5-16.5 kHz, QPSK,      RS(255,191) -> ~15.7 kbps
    "desk":       ModemProfile(1, "desk",       32, 352,  8,  4, 64), # 1.5-16.5 kHz, 16-QAM,    RS(255,191) -> ~31.5 kbps
    "close":      ModemProfile(2, "close",      32, 352,  8,  6, 64), # 1.5-16.5 kHz, 64-QAM,    RS(255,191) -> ~47.2 kbps
    "stealth":    ModemProfile(3, "stealth",   320, 424,  8,  2, 64), # 15.0-19.8 kHz, QPSK,     RS(255,191) -> ~5.1 kbps
    "linein":     ModemProfile(4, "linein",     24, 456,  8,  8, 32), # 1.1-21.4 kHz, 256-QAM,   RS(255,223) -> ~108 kbps mono / ~216 stereo
    "linein-max": ModemProfile(5, "linein-max", 24, 456,  8, 10, 32), # 1.1-21.4 kHz, 1024-QAM,  RS(255,223) -> ~143 kbps mono / ~286 stereo
    "linein-4k":  ModemProfile(6, "linein-4k",  16, 472,  8, 12, 16), # 0.75-22.1 kHz, 4096-QAM,  RS(255,239) -> ~201 kbps mono / ~401 stereo
    "linein-16k": ModemProfile(7, "linein-16k", 16, 472,  8, 14, 16), # 0.75-22.1 kHz, 16384-QAM, RS(255,239) -> ~234 kbps mono / ~468 stereo
    "linein-64k": ModemProfile(8, "linein-64k", 16, 472,  8, 16, 32), # 0.75-22.1 kHz, 65536-QAM, RS(255,223) -> ~242 kbps mono / ~484 stereo
    "dmt":        ModemProfile(9, "dmt",        16, 472, 16, 18, 24, 1024, _DMT_BITS_SOLID),  # 0.75-22.1 kHz, 262K-QAM peak + MLCM + RS(255,231) (t=12)
    "dmt-1m":     ModemProfile(10, "dmt-1m",    16, 472, 16, 20, 24, 1024, _DMT_BITS_1M),     # 0.75-22.1 kHz, 1M-QAM peak + MLCM + RS(255,231) (t=12)
    "dmt-studio": ModemProfile(11, "dmt-studio", 8, 976, 32, 20, 12, 2048, _DMT_BITS_STUDIO), # 0.19-22.9 kHz, 1M-QAM full + MLCM   -> ~760 kbps stereo
    "pas-4m":     ModemProfile(12, "pas-4m",    16, 472, 16, 22, 16, 1024, None, _PAS_BANDS_4M),    # 0.75-22.1 kHz, 4-band 4M-QAM Prefix-PAS + C99 LDPC + RS(255,239)
    "pas-turbo":  ModemProfile(13, "pas-turbo", 16, 472, 16, 22,  8, 1024, None, _PAS_BANDS_TURBO), # 0.75-22.1 kHz, 6-band 4M-QAM Prefix-PAS + C99 LDPC + RS(255,247)
    "pas-16m":    ModemProfile(14, "pas-16m",   16, 472, 16, 24, 16, 1024, None, _PAS_BANDS_16M_48K, "16m"), # 16M-QAM (4096-PAM) R=11/12 QC-LDPC + RS(255,239)
    "pas-shannon": ModemProfile(15, "pas-shannon", 4, 488, 64, 26, 0, 1024, None, _PAS_BANDS_SHANNON_48K, "64m"), # 64M-QAM (8192-PAM) Z=768 SP-BP+BICM + 2% Cauchy + TEQ
    "pas-256m":   ModemProfile(16, "pas-256m",  32, 3776, 512, 28, 0, 8192, None, _PAS_BANDS_256M_48K, "256m"), # 256M-QAM (16384-PAM) Z=1024 FP64-LLR + N8192 CP=128 + AIC 22.5k + IIR+TEQ
    "pas-mlc":    ModemProfile(17, "pas-mlc",    32, 3776, 512, 28, 0, 8192, None, _PAS_MLC_BANDS_8192,    "mlc",  _PAS_MLC_NOTCH_8192),    # v2.0 2-Level MLC-MSD + N=256 BP-ESS + Dual N8192/N2048 + Spur Notch
    "pas-mlc-v2": ModemProfile(18, "pas-mlc-v2", 32, 3776, 512, 28, 0, 8192, None, _PAS_MLC_V2_BANDS_8192, "mlc2", _PAS_MLC_V2_NOTCH_8192), # v2.2 Triple-Armor: Pre-ESS Stage-2 RS(255,251) + -0.60 dB + 3620..3632/905..908 Notch + p_s=6 Cauchy
}
PROFILE_BY_ID = {p.id: p for p in PROFILES.values()}
PROFILE_DEFAULT_CP = {
    "linein": 128, "linein-max": 64, "linein-4k": 32, "linein-16k": 32, "linein-64k": 64,
    "dmt": 64, "dmt-1m": 64, "dmt-studio": 64, "pas-4m": 64, "pas-turbo": 64, "pas-16m": 64,
    "pas-shannon": 64, "pas-256m": 128, "pas-mlc": 128, "pas-mlc-v2": 128,
}


def _parse_mlc_bands(raw_bands) -> tuple[tuple, ...]:
    out: list[tuple] = []
    for row in raw_bands:
        if len(row) >= 4 and row[3] is not None:
            out.append((int(row[0]), int(row[1]), float(row[2]), int(row[3])))
        else:
            out.append((int(row[0]), int(row[1]), float(row[2])))
    return tuple(out)


def _resolve_mlc_profile(base_prof: ModemProfile, n_fft: int) -> ModemProfile:
    """Resolve dual-granularity pas-mlc (id=17) or pas-mlc-v2 (id=18) ModemProfile for N_FFT=8192 vs N_FFT=2048."""
    is_v2 = (base_prof.pas_mode == "mlc2")
    if n_fft >= 4096 * RATE_MULT:
        bands = _PAS_MLC_V2_ACTIVE_BANDS_8192 if is_v2 else _PAS_MLC_ACTIVE_BANDS_8192
        pstep = 512 if n_fft >= 8192 else 256
        n_tbl = _PAS_MLC_V2_NOTCH_8192 if is_v2 else _PAS_MLC_NOTCH_8192
        raw_notch = n_tbl if (n_fft == 8192 and FS == 48_000) else ()
    else:
        bands = _PAS_MLC_V2_ACTIVE_BANDS_2048 if is_v2 else _PAS_MLC_ACTIVE_BANDS_2048
        pstep = 128
        n_tbl = _PAS_MLC_V2_NOTCH_2048 if is_v2 else _PAS_MLC_NOTCH_2048
        raw_notch = n_tbl if (n_fft == 2048 and FS == 48_000) else ()
    lo = int(bands[0][0])
    hi = int(bands[-1][1])
    # Never notch a pilot bin even if custom --cal-pas shifts bin_lo
    notched = tuple(b for b in raw_notch if lo <= b < hi and ((b - lo) % pstep) != 0)
    return ModemProfile(
        base_prof.id, base_prof.name, lo, hi, pstep, 28, 0,
        int(n_fft), None, bands, base_prof.pas_mode, notched,
    )


def _apply_cal_mlc_dict(
    cal_j: dict,
    b_mlc_8192: tuple[tuple, ...],
    b_mlc_2048: tuple[tuple, ...],
    mlc_cp: int,
    mlc_tx_rms: float,
    mlc_pk4_l: float,
    mlc_pk4_r: float,
    mlc_n_fft: Optional[int],
    mlc_sigma_int: float,
) -> tuple[tuple[tuple, ...], tuple[tuple, ...], int, float, float, float, Optional[int], float]:
    """Parse v2.0 pas-mlc --cal-pas JSON overrides cleanly in RAM."""
    if cal_j.get("pas_mlc_bands_8192"):
        b_mlc_8192 = _parse_mlc_bands(cal_j["pas_mlc_bands_8192"])
    if cal_j.get("pas_mlc_bands_2048"):
        b_mlc_2048 = _parse_mlc_bands(cal_j["pas_mlc_bands_2048"])
    cp_ov = cal_j.get("pas_mlc_cp")
    if cp_ov is not None and int(cp_ov) in CP_TO_ID:
        mlc_cp = int(cp_ov)
    rms_ov = cal_j.get("pas_mlc_tx_rms_dbfs")
    if rms_ov is not None:
        mlc_tx_rms = float(rms_ov)
    pk4_l_ov = cal_j.get("pas_mlc_pk4_l_dbfs")
    if pk4_l_ov is not None:
        mlc_pk4_l = float(pk4_l_ov)
    pk4_r_ov = cal_j.get("pas_mlc_pk4_r_dbfs")
    if pk4_r_ov is not None:
        mlc_pk4_r = float(pk4_r_ov)
    nfft_ov = cal_j.get("pas_mlc_n_fft")
    if nfft_ov is None and "pas_bands_64m" not in cal_j and "pas_bands_256m" not in cal_j:
        nfft_cand = cal_j.get("n_fft")
        if nfft_cand is not None and int(nfft_cand) in (2048, 8192):
            nfft_ov = nfft_cand
    if nfft_ov is not None and int(nfft_ov) in (2048, 8192):
        mlc_n_fft = int(nfft_ov)
    sig_ov = cal_j.get("pas_mlc_sigma_int")
    if sig_ov is not None:
        mlc_sigma_int = float(sig_ov)
    return b_mlc_8192, b_mlc_2048, mlc_cp, mlc_tx_rms, mlc_pk4_l, mlc_pk4_r, mlc_n_fft, mlc_sigma_int


def _apply_cal_pas_dict(
    cal_j: dict,
    b4m: tuple[tuple[int, int, float], ...],
    btu: tuple[tuple[int, int, float], ...],
    b16: tuple[tuple[int, int, float], ...],
    b64: tuple[tuple[int, int, float], ...],
    shannon_cp: int,
    shannon_n_fft: int,
    shannon_pstep: int,
    shannon_tx_rms: float,
    b256: Optional[tuple[tuple[int, int, float], ...]] = None,
    p256_cp: Optional[int] = None,
    p256_n_fft: Optional[int] = None,
    p256_pstep: Optional[int] = None,
    p256_tx_rms: Optional[float] = None,
):
    """Parse wirecast_calibrate / shannon_phy_v1 sweep-analyze JSON overrides cleanly in RAM."""
    if cal_j.get("pas_bands_4m"):
        b4m = tuple((int(x[0]), int(x[1]), float(x[2])) for x in cal_j["pas_bands_4m"])
        btu = b4m
    if cal_j.get("pas_bands_turbo"):
        btu = tuple((int(x[0]), int(x[1]), float(x[2])) for x in cal_j["pas_bands_turbo"])
    if cal_j.get("pas_bands_16m"):
        b16 = tuple((int(x[0]), int(x[1]), float(x[2])) for x in cal_j["pas_bands_16m"])
    raw_b64 = cal_j.get("pas_bands_64m")
    if not raw_b64 and isinstance(cal_j.get("best_linear_drive"), dict):
        raw_b64 = cal_j["best_linear_drive"].get("pas_bands_64m")
    if raw_b64:
        b64 = tuple((int(x[0]), int(x[1]), float(x[2])) for x in raw_b64)
    cp_ov = cal_j.get("pas_shannon_cp", cal_j.get("n_cp", cal_j.get("cp")))
    if cp_ov is not None and int(cp_ov) in CP_TO_ID:
        shannon_cp = int(cp_ov)
    nfft_ov = cal_j.get("pas_shannon_n_fft", cal_j.get("n_fft"))
    if nfft_ov is not None and int(nfft_ov) in (1024, 2048, 4096):
        shannon_n_fft = int(nfft_ov)
    pstep_ov = cal_j.get("pas_shannon_pilot_step", cal_j.get("pilot_step"))
    if pstep_ov is not None and int(pstep_ov) >= 8:
        shannon_pstep = int(pstep_ov)
    rms_ov = cal_j.get("pas_shannon_tx_rms_dbfs", cal_j.get("tx_rms_dbfs"))
    if rms_ov is not None:
        shannon_tx_rms = float(rms_ov)
    if b256 is None:
        return b4m, btu, b16, b64, shannon_cp, shannon_n_fft, shannon_pstep, shannon_tx_rms
    raw_b256 = cal_j.get("pas_bands_256m")
    if not raw_b256 and isinstance(cal_j.get("best_linear_drive"), dict):
        raw_b256 = cal_j["best_linear_drive"].get("pas_bands_256m")
    if raw_b256:
        b256 = tuple((int(x[0]), int(x[1]), float(x[2])) for x in raw_b256)
    cp256_ov = cal_j.get("pas_256m_cp")
    if cp256_ov is not None and int(cp256_ov) in CP_TO_ID:
        p256_cp = int(cp256_ov)
    nfft256_ov = cal_j.get("pas_256m_n_fft")
    if nfft256_ov is not None and int(nfft256_ov) in (1024, 2048, 4096, 8192):
        p256_n_fft = int(nfft256_ov)
    pstep256_ov = cal_j.get("pas_256m_pilot_step")
    if pstep256_ov is not None and int(pstep256_ov) >= 16:
        p256_pstep = int(pstep256_ov)
    rms256_ov = cal_j.get("pas_256m_tx_rms_dbfs")
    if rms256_ov is not None:
        p256_tx_rms = float(rms256_ov)
    return b4m, btu, b16, b64, shannon_cp, shannon_n_fft, shannon_pstep, shannon_tx_rms, b256, p256_cp, p256_n_fft, p256_pstep, p256_tx_rms


def configure_sample_rate(fs: int, cal_pas_path: Optional[Path] = None) -> None:
    """Reconfigure PHY geometry for constant df=46.875 Hz at 48 / 96 / 192 kHz (+ optional wirecast_calibrate / shannon_phy_v1 JSON)."""
    global FS, RATE_MULT, N_FFT, CP_TABLE, CP_TO_ID, DEFAULT_N_CP, DF
    global WAKE_TONE_LEN, WARM_WAKE_TONE_LEN, WAKE_GAP_LEN, GUARD_LEAD, CHIRP_LEN, CHIRP_GAP
    global PROFILES, PROFILE_BY_ID, PROFILE_DEFAULT_CP, _CHIRP_BP_STD, _CHIRP_BP_STEALTH
    global _PAS_SHANNON_TX_RMS_DBFS, _PAS_256M_TX_RMS_DBFS
    global _PAS_MLC_ACTIVE_BANDS_8192, _PAS_MLC_ACTIVE_BANDS_2048
    global _PAS_MLC_TX_RMS_DBFS, _PAS_MLC_TX_PK4_L_DBFS, _PAS_MLC_TX_PK4_R_DBFS
    global _PAS_MLC_SIGMA_INT, _PAS_MLC_N_FFT_OVERRIDE, _PAS_MLC_CP_OVERRIDE

    if fs not in (48_000, 96_000, 192_000):
        raise ValueError(f"Unsupported sample rate {fs}; choose from (48000, 96000, 192000)")
    FS = int(fs)
    RATE_MULT = FS // 48_000
    N_FFT = 1024 * RATE_MULT
    CP_TABLE = tuple(cp * RATE_MULT for cp in CP_BASE_TABLE)
    CP_TO_ID = {cp: idx for idx, cp in enumerate(CP_TABLE)}
    DEFAULT_N_CP = 256 * RATE_MULT
    DF = FS / N_FFT

    WAKE_TONE_LEN = int(0.50 * FS)
    WARM_WAKE_TONE_LEN = int(0.04 * FS)
    WAKE_GAP_LEN = int(0.02 * FS)
    GUARD_LEAD = WAKE_TONE_LEN + WAKE_GAP_LEN
    CHIRP_LEN = int(0.08 * FS)
    CHIRP_GAP = 256 * RATE_MULT

    _CHIRP_BP_STD = signal.butter(4, [1400.0 / (FS / 2), 15000.0 / (FS / 2)], btype="bandpass", output="sos")
    _CHIRP_BP_STEALTH = signal.butter(4, [14500.0 / (FS / 2), 20500.0 / (FS / 2)], btype="bandpass", output="sos")

    b4m = {48_000: _PAS_BANDS_4M, 96_000: _PAS_BANDS_4M_96K, 192_000: _PAS_BANDS_4M_192K}[fs]
    btu = _PAS_BANDS_TURBO if fs == 48_000 else b4m
    b16 = {48_000: _PAS_BANDS_16M_48K, 96_000: _PAS_BANDS_16M_96K, 192_000: _PAS_BANDS_16M_192K}[fs]
    b64 = {48_000: _PAS_BANDS_SHANNON_48K, 96_000: _PAS_BANDS_SHANNON_96K, 192_000: _PAS_BANDS_SHANNON_192K}[fs]
    b256 = {48_000: _PAS_BANDS_256M_48K, 96_000: _PAS_BANDS_256M_96K, 192_000: _PAS_BANDS_256M_192K}[fs]
    shannon_cp = 64 * RATE_MULT
    shannon_n_fft = N_FFT
    shannon_pstep = 64
    shannon_tx_rms = -15.5
    p256_cp = 128 * RATE_MULT if fs == 48_000 else 64 * RATE_MULT
    p256_n_fft = 8192 if fs == 48_000 else (2048 * RATE_MULT)
    p256_pstep = 512 if fs == 48_000 else 128
    p256_tx_rms = -13.8
    b_mlc_8192 = _PAS_MLC_BANDS_8192
    b_mlc_2048 = _PAS_MLC_BANDS_2048
    mlc_cp = 128 * RATE_MULT
    mlc_tx_rms = -14.1
    mlc_pk4_l = -1.75
    mlc_pk4_r = -1.75
    mlc_n_fft: Optional[int] = None
    mlc_cp_ov: Optional[int] = None
    mlc_sigma_int = 0.646
    if cal_pas_path is not None and cal_pas_path.exists():
        cal_j = json.loads(cal_pas_path.read_text(encoding="utf-8"))
        if cal_j.get("pas_mlc_cp") is not None and int(cal_j["pas_mlc_cp"]) in CP_TO_ID:
            mlc_cp_ov = int(cal_j["pas_mlc_cp"])
        (
            b4m, btu, b16, b64, shannon_cp, shannon_n_fft, shannon_pstep, shannon_tx_rms,
            b256, p256_cp, p256_n_fft, p256_pstep, p256_tx_rms,
        ) = _apply_cal_pas_dict(
            cal_j, b4m, btu, b16, b64, shannon_cp, shannon_n_fft, shannon_pstep, shannon_tx_rms,
            b256=b256, p256_cp=p256_cp, p256_n_fft=p256_n_fft, p256_pstep=p256_pstep, p256_tx_rms=p256_tx_rms,
        )
        (
            b_mlc_8192, b_mlc_2048, mlc_cp, mlc_tx_rms, mlc_pk4_l, mlc_pk4_r, mlc_n_fft, mlc_sigma_int,
        ) = _apply_cal_mlc_dict(
            cal_j, b_mlc_8192, b_mlc_2048, mlc_cp, mlc_tx_rms, mlc_pk4_l, mlc_pk4_r, mlc_n_fft, mlc_sigma_int,
        )
    _PAS_SHANNON_TX_RMS_DBFS = shannon_tx_rms
    _PAS_256M_TX_RMS_DBFS = float(p256_tx_rms)
    _PAS_MLC_ACTIVE_BANDS_8192 = b_mlc_8192
    _PAS_MLC_ACTIVE_BANDS_2048 = b_mlc_2048
    _PAS_MLC_TX_RMS_DBFS = float(mlc_tx_rms)
    _PAS_MLC_TX_PK4_L_DBFS = float(mlc_pk4_l)
    _PAS_MLC_TX_PK4_R_DBFS = float(mlc_pk4_r)
    _PAS_MLC_SIGMA_INT = float(mlc_sigma_int)
    _PAS_MLC_N_FFT_OVERRIDE = mlc_n_fft
    _PAS_MLC_CP_OVERRIDE = mlc_cp_ov

    hi_4m, hi_tu, hi_16, hi_64, hi_256 = b4m[-1][1], btu[-1][1], b16[-1][1], b64[-1][1], b256[-1][1]
    lo_4m, lo_tu, lo_16, lo_64, lo_256 = b4m[0][0], btu[0][0], b16[0][0], b64[0][0], b256[0][0]
    PROFILES["pas-4m"] = ModemProfile(12, "pas-4m", lo_4m, hi_4m, 16, 22, 16, N_FFT, None, b4m, "4m")
    PROFILES["pas-turbo"] = ModemProfile(13, "pas-turbo", lo_tu, hi_tu, 16, 22, 8, N_FFT, None, btu, "4m")
    PROFILES["pas-16m"] = ModemProfile(14, "pas-16m", lo_16, hi_16, 16, 24, 16, N_FFT, None, b16, "16m")
    PROFILES["pas-shannon"] = ModemProfile(15, "pas-shannon", lo_64, hi_64, shannon_pstep, 26, 0, shannon_n_fft, None, b64, "64m")
    PROFILES["pas-256m"] = ModemProfile(16, "pas-256m", lo_256, hi_256, int(p256_pstep), 28, 0, int(p256_n_fft), None, b256, "256m")
    base_mlc_nfft = mlc_n_fft if mlc_n_fft is not None else (8192 if fs == 48_000 else (2048 * RATE_MULT))
    PROFILES["pas-mlc"] = _resolve_mlc_profile(
        ModemProfile(17, "pas-mlc", 32, 3776, 512, 28, 0, base_mlc_nfft, None, b_mlc_8192, "mlc"),
        base_mlc_nfft,
    )
    PROFILES["pas-mlc-v2"] = _resolve_mlc_profile(
        ModemProfile(18, "pas-mlc-v2", 32, 3776, 512, 28, 0, base_mlc_nfft, None, _PAS_MLC_V2_ACTIVE_BANDS_8192, "mlc2"),
        base_mlc_nfft,
    )
    for name, p in list(PROFILES.items()):
        if not p.is_pas and name != "dmt-studio":
            PROFILES[name] = ModemProfile(
                p.id, p.name, p.bin_lo, p.bin_hi, p.pilot_step, p.bits_per_sym, p.rs_nsym,
                N_FFT, p.bit_profile, p.pas_profile, p.pas_mode, p.notched_bins,
            )
    PROFILE_BY_ID = {p.id: p for p in PROFILES.values()}
    PROFILE_DEFAULT_CP = {
        "linein": 128 * RATE_MULT, "linein-max": 64 * RATE_MULT, "linein-4k": 32 * RATE_MULT,
        "linein-16k": 32 * RATE_MULT, "linein-64k": 64 * RATE_MULT,
        "dmt": 64 * RATE_MULT, "dmt-1m": 64 * RATE_MULT, "dmt-studio": 64 * RATE_MULT,
        "pas-4m": 64 * RATE_MULT, "pas-turbo": 64 * RATE_MULT, "pas-16m": 64 * RATE_MULT,
        "pas-shannon": shannon_cp, "pas-256m": int(p256_cp), "pas-mlc": int(mlc_cp), "pas-mlc-v2": int(mlc_cp),
    }


def _is_mlc_short_reuse(prof: ModemProfile) -> bool:
    """True for pas-mlc / pas-mlc-v2 short bursts (N=2048*RATE_MULT): reuses 4-sym full-band N=1024 Hadamard training + 10ms short tail."""
    return prof.is_mlc and (prof.n_fft == 2 * N_FFT)


def _dmt_train_count(prof: ModemProfile) -> int:
    """Extra payload-FFT Hadamard training symbols (0 when reusing 1024-FFT training or pas-mlc N=2048 short burst;
    2 for pas-mlc N>=4096 or pas-256m N>=8192 [saves framing]; 4 otherwise)."""
    if prof.n_fft == N_FFT or _is_mlc_short_reuse(prof):
        return 0
    if prof.is_mlc and prof.n_fft >= 4096 * RATE_MULT:
        return 2
    if prof.pas_mode == "256m" and prof.n_fft >= 8192 * RATE_MULT:
        return 2
    return N_TRAIN


def _interp_h_1024_to_2048_mimo(
    H_LL_1: np.ndarray,
    H_LR_1: np.ndarray,
    H_RL_1: np.ndarray,
    H_RR_1: np.ndarray,
    tr_bins_1: np.ndarray,
    pay_bins_2: np.ndarray,
    notched_bins_2: tuple[int, ...] = (),
    scale_mag: float = math.sqrt(2.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2x MIMO channel upsampling from 4-sym full-band N=1024 training (bins 4..472) to N=2048 (bins 8..944).
    Masks notched bins (e.g. bin 453 for 906..907) before polar CubicSpline on diagonals and delay-de-rotated complex
    CubicSpline on crosstalk off-diagonals (< -80..-100 dB median error on real Cubilux Line-IN!)."""
    notched_1 = tuple(sorted(set(b // 2 for b in notched_bins_2))) if notched_bins_2 else ()
    valid = ~np.isin(tr_bins_1, notched_1) if notched_1 else np.ones(len(tr_bins_1), dtype=bool)
    if int(np.sum(valid)) < 8:
        valid = np.ones(len(tr_bins_1), dtype=bool)
    k1_v = tr_bins_1[valid].astype(np.float64)
    kt = pay_bins_2.astype(np.float64) * 0.5

    def _interp_diag(H1: np.ndarray) -> np.ndarray:
        hv = H1[valid]
        mag = np.abs(hv)
        ph = np.unwrap(np.angle(hv))
        mag2 = np.maximum(interpolate.CubicSpline(k1_v, mag, bc_type="not-a-knot")(kt), 1e-12)
        ph2 = interpolate.CubicSpline(k1_v, ph, bc_type="not-a-knot")(kt)
        return (mag2 * np.exp(1j * ph2)) * scale_mag

    hll_v = H_LL_1[valid]
    dk = np.diff(k1_v)
    dphi = float(np.median(np.angle(hll_v[1:] * np.conj(hll_v[:-1])) / np.maximum(dk, 1.0))) if len(k1_v) >= 2 else 0.0
    rot1 = np.exp(-1j * dphi * k1_v)
    rot2 = np.exp(1j * dphi * kt)

    def _interp_off(H1: np.ndarray) -> np.ndarray:
        hf = H1[valid] * rot1
        re2 = interpolate.CubicSpline(k1_v, hf.real, bc_type="not-a-knot")(kt)
        im2 = interpolate.CubicSpline(k1_v, hf.imag, bc_type="not-a-knot")(kt)
        return ((re2 + 1j * im2) * rot2) * scale_mag

    return _interp_diag(H_LL_1), _interp_off(H_LR_1), _interp_off(H_RL_1), _interp_diag(H_RR_1)


def _dmt_bin_power_gain(prof: ModemProfile) -> np.ndarray:
    """Water-filling TX power allocation for DMT-MLCM:
    - `dmt`   : +1.0 dB gentle boost on 18b (262K-QAM) carriers (-0.35 dB on 16b/14b where margin is +9..13 dB)
    - `dmt-1m`: +4.0 dB net boost on 20b (1M-QAM, 6.6% of band!) + +0.7 dB on 18b (-0.5 dB elsewhere!)
    """
    ab = prof.active_bins
    if not prof.is_dmt or prof.name == "dmt-studio":
        return np.ones(len(ab), dtype=np.float64)
    g = np.ones(len(ab), dtype=np.float64)
    gain_by_bits = {20: 1.68, 18: 1.15} if prof.name == "dmt-1m" else {18: 1.15}
    for lo, hi, b in prof.bit_profile or ():
        if b in gain_by_bits:
            g[(ab >= lo) & (ab < hi)] = gain_by_bits[b]
    g /= math.sqrt(float(np.mean(g * g)) + 1e-12)
    return g


def _build_wake_tone(stealth: bool = False, tone_samples: Optional[int] = None) -> np.ndarray:
    """Smooth out-of-band wake tone (-20 dBFS) that opens hardware DAC/ADC anti-pop mute gates
    (Apple USB-C DAC / Cubilux Line-IN swallow 160-300 ms after digital zeros!) without triggering chirp."""
    if tone_samples is None:
        tone_samples = WAKE_TONE_LEN
    t = np.arange(tone_samples, dtype=np.float64) / FS
    freq = 14000.0 if stealth else 500.0
    amp = 0.05 if stealth else 0.10  # -26 dBFS stealth, -20 dBFS standard
    tone = amp * np.sin(2.0 * math.pi * freq * t)
    # Raised-cosine fade-in / fade-out prevents broadband click transients
    tone *= signal.windows.tukey(tone_samples, alpha=0.08)
    return np.concatenate([tone, np.zeros(WAKE_GAP_LEN, dtype=np.float64)])


def _build_chirp(f0: float = CHIRP_F0, f1: float = CHIRP_F1) -> np.ndarray:
    t = np.arange(CHIRP_LEN, dtype=np.float64) / FS
    c = signal.chirp(t, f0=f0, f1=f1, t1=CHIRP_LEN / FS, method="linear")
    c *= signal.windows.tukey(CHIRP_LEN, alpha=0.08)
    return c.astype(np.float64)


def _prbs_signs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0]), size=n)


def _prbs_bytes(n: int, seed: int = 0x534D2026) -> bytes:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()


def _train_freq_vector(active_bins: np.ndarray, n_fft: Optional[int] = None) -> np.ndarray:
    """Strictly absolute-bin-indexed Zadoff-Chu training vector (1024 / 2048 / 4096 / 8192 FFT)."""
    if n_fft is None:
        n_fft = N_FFT
    k = active_bins.astype(np.float64)
    if n_fft == 8192:
        return np.exp(-1j * np.pi * 79.0 * k * (k + 1.0) / 4096.0)
    if n_fft == 4096:
        return np.exp(-1j * np.pi * 53.0 * k * (k + 1.0) / 2048.0)
    if n_fft == 2048:
        return np.exp(-1j * np.pi * 37.0 * k * (k + 1.0) / 1024.0)
    return np.exp(-1j * np.pi * 29.0 * k * (k + 1.0) / 512.0)


def _pilot_symbols(n_pilots: int, sym_idx: int) -> np.ndarray:
    return _prbs_signs(n_pilots, seed=10007 + sym_idx * 97)


# =============================================================================
# 4. Gray-Coded Constellation Mapper + Soft-Reliability Demapper
# =============================================================================

_GRAY_LUT = {k: np.array([i ^ (i >> 1) for i in range(1 << k)], dtype=np.int32) for k in (1, 2, 3, 4, 5, 6, 7, 8)}


def _pam_levels_and_bits(k_bits: int) -> tuple[np.ndarray, np.ndarray]:
    if k_bits not in _GRAY_LUT:
        raise ValueError(f"Unsupported PAM bits/axis: {k_bits}")
    m = 1 << k_bits
    gray = _GRAY_LUT[k_bits]
    # Odd integer PAM levels -(m-1), ..., +(m-1) normalized to exact unit average power: E[x^2] = (m^2 - 1) / 3
    levels = (2.0 * np.arange(m, dtype=np.float64) - (m - 1)) / math.sqrt((m * m - 1) / 3.0)
    val_to_level = np.zeros(m, dtype=np.float64)
    for pos, gcode in enumerate(gray):
        val_to_level[gcode] = levels[pos]
    return levels, val_to_level


def bits_to_qam(bits: np.ndarray, bits_per_sym: int) -> np.ndarray:
    if bits_per_sym == 1:
        return (2.0 * bits.astype(np.float64) - 1.0) + 0.0j
    half = bits_per_sym // 2
    _, lut = _pam_levels_and_bits(half)
    b = bits.reshape(-1, bits_per_sym)
    weights = (1 << np.arange(half - 1, -1, -1)).astype(np.int32)
    i_idx = b[:, :half] @ weights
    q_idx = b[:, half:] @ weights
    return (lut[i_idx] + 1j * lut[q_idx]) / math.sqrt(2.0)


def qam_to_bits_soft(
    syms: np.ndarray,
    bits_per_sym: int,
    carrier_snr_weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if bits_per_sym == 1:
        re = np.real(syms)
        bits = (re >= 0.0).astype(np.uint8)
        re_c = np.clip(re, -1.5, 1.5)
        rel = carrier_snr_weight * (re_c * re_c)
        return bits, rel, carrier_snr_weight.copy()

    half = bits_per_sym // 2
    levels, _ = _pam_levels_and_bits(half)
    gray = _GRAY_LUT[half]
    scaled = syms * math.sqrt(2.0)
    re = np.real(scaled)
    im = np.imag(scaled)

    max_lvl = float(levels[-1])
    step = float(levels[1] - levels[0])
    re_c = np.clip(re, -max_lvl, max_lvl)
    im_c = np.clip(im, -max_lvl, max_lvl)
    oob_pen = 1.0 / (1.0 + ((re - re_c) ** 2 + (im - im_c) ** 2) / (step * step + 1e-12))

    d_re = np.abs(re_c[:, None] - levels[None, :])
    d_im = np.abs(im_c[:, None] - levels[None, :])

    i_pos = np.argmin(d_re, axis=1)
    q_pos = np.argmin(d_im, axis=1)
    i_code = gray[i_pos]
    q_code = gray[q_pos]

    d2_re = d_re * d_re
    d2_im = d_im * d_im

    out_bits = np.zeros((len(syms), bits_per_sym), dtype=np.uint8)
    out_rel = np.zeros((len(syms), bits_per_sym), dtype=np.float64)
    out_csi = np.repeat(carrier_snr_weight * oob_pen, bits_per_sym)

    for bit_i in range(half):
        shift = half - 1 - bit_i
        mask1 = ((gray >> shift) & 1) == 1
        mask0 = ~mask1
        out_bits[:, bit_i] = (i_code >> shift) & 1
        out_bits[:, half + bit_i] = (q_code >> shift) & 1
        llr_i = np.minimum(np.abs(np.min(d2_re[:, mask1], axis=1) - np.min(d2_re[:, mask0], axis=1)), step * step)
        llr_q = np.minimum(np.abs(np.min(d2_im[:, mask1], axis=1) - np.min(d2_im[:, mask0], axis=1)), step * step)
        out_rel[:, bit_i] = carrier_snr_weight * oob_pen * llr_i
        out_rel[:, half + bit_i] = carrier_snr_weight * oob_pen * llr_q

    return out_bits.reshape(-1), out_rel.reshape(-1), out_csi


# =============================================================================
# 4b. Multi-Level Coded Modulation (MLCM): K=7 Soft Viterbi + O(1) Set-Partitioned PAM
#     Protects bottom 2 LSBs (I_lsb, Q_lsb) with Rate-1/2 K=7 (d_free=10, +5.5 dB gain);
#     slices remaining Gray-coded MSBs on the 2d (+6.02 dB) sub-lattice (up to 1M-QAM = 20b!).
# =============================================================================

_VIT_TABLES: Optional[tuple] = None


def _get_vit_tables() -> tuple:
    global _VIT_TABLES
    if _VIT_TABLES is None:
        g0, g1, n_st = 0o133, 0o171, 64
        next_st = np.zeros((n_st, 2), dtype=np.int32)
        out_bits = np.zeros((n_st, 2, 2), dtype=np.uint8)
        prev_st = np.zeros((n_st, 2), dtype=np.int32)
        prev_in = np.zeros((n_st, 2), dtype=np.uint8)
        prev_s0 = np.zeros((n_st, 2), dtype=np.float32)
        prev_s1 = np.zeros((n_st, 2), dtype=np.float32)
        cnt = np.zeros(n_st, dtype=np.int32)
        for s in range(n_st):
            for b in (0, 1):
                reg = (b << 6) | s
                ns = reg >> 1
                o0 = bin(reg & g0).count("1") & 1
                o1 = bin(reg & g1).count("1") & 1
                next_st[s, b] = ns
                out_bits[s, b, 0] = o0
                out_bits[s, b, 1] = o1
                k = cnt[ns]
                prev_st[ns, k] = s
                prev_in[ns, k] = b
                prev_s0[ns, k] = 1.0 if o0 == 0 else -1.0
                prev_s1[ns, k] = 1.0 if o1 == 0 else -1.0
                cnt[ns] += 1
        _VIT_TABLES = (next_st, out_bits, prev_st, prev_in, prev_s0, prev_s1)
    return _VIT_TABLES


def _conv_encode_batch(bits_2d: np.ndarray) -> np.ndarray:
    """Encode (B, L) info bits with K=7 Rate-1/2 zero-terminated code -> (B, 2*(L+6)) uint8."""
    next_st, out_bits, *_ = _get_vit_tables()
    b_cnt, l_len = bits_2d.shape
    inp = np.concatenate([bits_2d, np.zeros((b_cnt, 6), dtype=np.uint8)], axis=1)
    st = np.zeros(b_cnt, dtype=np.int32)
    out = np.empty((b_cnt, l_len + 6, 2), dtype=np.uint8)
    for t in range(l_len + 6):
        bt = inp[:, t]
        out[:, t, 0] = out_bits[st, bt, 0]
        out[:, t, 1] = out_bits[st, bt, 1]
        st = next_st[st, bt]
    return out.reshape(b_cnt, -1)


def _viterbi_decode_batch(llr_2d: np.ndarray) -> np.ndarray:
    """Vectorized soft-decision K=7 Viterbi decoder: (B, 2*(L+6)) float32 LLRs -> (B, L) uint8."""
    _, _, prev_st, prev_in, prev_s0, prev_s1 = _get_vit_tables()
    b_cnt, two_t = llr_2d.shape
    t_len = two_t // 2
    llrs = llr_2d.reshape(b_cnt, t_len, 2)
    pm = np.full((b_cnt, 64), -1e9, dtype=np.float32)
    pm[:, 0] = 0.0
    tb = np.empty((t_len, b_cnt, 64), dtype=np.uint8)
    p0_idx, p1_idx = prev_st[:, 0], prev_st[:, 1]
    s0_0, s1_0 = prev_s0[:, 0], prev_s1[:, 0]
    s0_1, s1_1 = prev_s0[:, 1], prev_s1[:, 1]
    for t in range(t_len):
        l0 = llrs[:, t, 0:1]
        l1 = llrs[:, t, 1:2]
        m0 = pm[:, p0_idx] + l0 * s0_0 + l1 * s1_0
        m1 = pm[:, p1_idx] + l0 * s0_1 + l1 * s1_1
        pick1 = m1 > m0
        pm = np.where(pick1, m1, m0)
        tb[t] = pick1
    st = np.zeros(b_cnt, dtype=np.int32)
    dec = np.empty((b_cnt, t_len), dtype=np.uint8)
    ar = np.arange(b_cnt)
    for t in range(t_len - 1, -1, -1):
        pk = tb[t, ar, st]
        dec[:, t] = prev_in[st, pk]
        st = prev_st[st, pk]
    return dec[:, :-6]


def _dmt_packet_layout(prof: ModemProfile, stereo: bool, rs_stream_len: int) -> dict:
    """Deterministic bit & symbol layout for DMT-MLCM profiles (shared identically by TX, Header, RX)."""
    lanes = 2 if stereo else 1
    b_vec = prof.data_bits_vec
    half_vec = b_vec // 2
    n_data = len(b_vec)
    c_lsb_sym = 2 * lanes * n_data
    c_msb_sym = lanes * int(np.sum(b_vec - 2))
    need_bits = rs_stream_len * 8

    # Solve exact minimum n_syms >= 1
    n_syms = max(1, math.ceil(need_bits / (c_msb_sym + c_lsb_sym // 2)))
    while True:
        n_coded_lsb = n_syms * c_lsb_sym
        b_vit = 32 if n_coded_lsb >= 32 * 44 else (16 if n_coded_lsb >= 16 * 32 else 8)
        t_vit = n_coded_lsb // (2 * b_vit)
        l_vit = max(0, t_vit - 6)
        n_info_lsb = b_vit * l_vit
        n_info_msb = n_syms * c_msb_sym
        if n_info_lsb + n_info_msb >= need_bits:
            break
        n_syms += 1

    groups = []
    for h in sorted(set(int(v) for v in half_vec)):
        idx = np.where(half_vec == h)[0].astype(np.int32)
        groups.append((h, idx))

    return {
        "n_syms": n_syms,
        "lanes": lanes,
        "n_data": n_data,
        "half_vec": half_vec,
        "groups": groups,
        "b_vit": b_vit,
        "l_vit": l_vit,
        "n_info_lsb": n_info_lsb,
        "n_used_coded_lsb": b_vit * 2 * (l_vit + 6),
        "n_coded_lsb": n_coded_lsb,
        "n_info_msb": n_info_msb,
        "total_info_bits": n_info_lsb + n_info_msb,
    }


def _dmt_mlcm_encode_symbols(info_bits: np.ndarray, layout: dict) -> np.ndarray:
    """Encode padded info_bits (length total_info_bits) -> complex QAM grid (n_syms * lanes, n_data)."""
    n_syms, lanes, n_data = layout["n_syms"], layout["lanes"], layout["n_data"]
    m_tot = n_syms * lanes
    n_info_lsb = layout["n_info_lsb"]
    lsb_info = info_bits[:n_info_lsb].reshape(layout["b_vit"], layout["l_vit"])
    coded_used = _conv_encode_batch(lsb_info).reshape(-1)
    n_coded_lsb = layout["n_coded_lsb"]
    if len(coded_used) < n_coded_lsb:
        pad = np.random.default_rng(0x4C534250 ^ n_coded_lsb).integers(0, 2, size=n_coded_lsb - len(coded_used), dtype=np.uint8)
        coded_full = np.concatenate([coded_used, pad])
    else:
        coded_full = coded_used
    # Interleave coded LSBs uniformly across all (symbols, lanes, carriers, I/Q) for burst/glitch immunity!
    perm_lsb = np.random.default_rng(0x4D4C434D ^ n_coded_lsb).permutation(n_coded_lsb)
    lsb_grid = np.empty(n_coded_lsb, dtype=np.uint8)
    lsb_grid[perm_lsb] = coded_full
    lsb_grid = lsb_grid.reshape(m_tot, n_data, 2)

    msb_flat = info_bits[n_info_lsb : n_info_lsb + layout["n_info_msb"]]
    X_out = np.empty((m_tot, n_data), dtype=np.complex128)
    pos = 0
    inv_s2 = 1.0 / math.sqrt(2.0)
    for h, idx in layout["groups"]:
        c_h = len(idx)
        hm = h - 1
        nb = m_tot * c_h * 2 * hm
        seg = msb_flat[pos : pos + nb].reshape(m_tot, c_h, 2, hm)
        pos += nb
        L = 1 << h
        scale = math.sqrt((L * L - 1) / 3.0)
        weights = (1 << np.arange(hm - 1, -1, -1)).astype(np.int32)
        g_i = seg[:, :, 0, :] @ weights
        g_q = seg[:, :, 1, :] @ weights
        # Gray -> binary
        q_i, q_q = g_i.copy(), g_q.copy()
        sh = 1
        while sh < hm:
            q_i ^= (q_i >> sh)
            q_q ^= (q_q >> sh)
            sh <<= 1
        idx_i = (q_i << 1) | lsb_grid[:, idx, 0].astype(np.int32)
        idx_q = (q_q << 1) | lsb_grid[:, idx, 1].astype(np.int32)
        x_i = (2.0 * idx_i - (L - 1)) / scale
        x_q = (2.0 * idx_q - (L - 1)) / scale
        X_out[:, idx] = (x_i + 1j * x_q) * inv_s2
    return X_out


def _dmt_mlcm_decode_symbols(
    eq_grid: np.ndarray,
    nvar_grid: np.ndarray,
    layout: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2-Stage Multistage MLCM Decoder on eq_grid (M, n_data) + per-carrier 1D noise variance nvar_grid (M, n_data).
    Returns (decoded_info_bits, bit_rel, bit_csi, re_synthesized_X_hat)."""
    m_tot, n_data = eq_grid.shape
    s2 = math.sqrt(2.0)
    re_all = np.real(eq_grid) * s2
    im_all = np.imag(eq_grid) * s2
    # Stage 1: Exact O(1) Natural-Binary LSB LLRs across all heterogeneous QAM orders!
    llr_grid = np.empty((m_tot, n_data, 2), dtype=np.float32)
    for h, idx in layout["groups"]:
        L = 1 << h
        scale = math.sqrt((L * L - 1) / 3.0)
        step = 2.0 / scale
        nv = nvar_grid[:, idx]  # (M, c_h), 1D noise variance after sqrt(2) scaling (equal to complex EVM!)
        for axis_i, vals in ((0, re_all[:, idx]), (1, im_all[:, idx])):
            u = (vals * scale + (L - 1)) * 0.5
            u_ev = np.clip(2.0 * np.round(u * 0.5), 0.0, L - 2.0)
            u_od = np.clip(2.0 * np.round((u - 1.0) * 0.5) + 1.0, 1.0, L - 1.0)
            d0_sq = ((u - u_ev) * step) ** 2
            d1_sq = ((u - u_od) * step) ** 2
            llr = (d1_sq - d0_sq) / (2.0 * nv + 1e-12)
            llr_grid[:, idx, axis_i] = np.clip(llr, -80.0, 80.0).astype(np.float32)

    n_coded_lsb = layout["n_coded_lsb"]
    perm_lsb = np.random.default_rng(0x4D4C434D ^ n_coded_lsb).permutation(n_coded_lsb)
    llrs_deint = llr_grid.reshape(-1)[perm_lsb][: layout["n_used_coded_lsb"]]
    dec_lsb_info = _viterbi_decode_batch(llrs_deint.reshape(layout["b_vit"], -1))
    # Re-encode Viterbi-cleaned LSBs to get exact clean sub-lattice for Stage 2 (+6.02 dB MSB slicing!)
    clean_coded = _conv_encode_batch(dec_lsb_info).reshape(-1)
    if len(clean_coded) < n_coded_lsb:
        pad = np.random.default_rng(0x4C534250 ^ n_coded_lsb).integers(0, 2, size=n_coded_lsb - len(clean_coded), dtype=np.uint8)
        clean_full = np.concatenate([clean_coded, pad])
    else:
        clean_full = clean_coded
    clean_lsb_grid = np.empty(n_coded_lsb, dtype=np.uint8)
    clean_lsb_grid[perm_lsb] = clean_full
    clean_lsb_grid = clean_lsb_grid.reshape(m_tot, n_data, 2)

    # Stage 2: Conditional Gray-coded MSB slicing inside the known even/odd 2d sub-lattice (+6.02 dB!)
    lsb_info_flat = dec_lsb_info.reshape(-1)
    # Post-Viterbi LSB info bits have very high reliability; rank MSBs by exact conditional sub-lattice margin
    msb_bits_parts: list[np.ndarray] = []
    msb_rel_parts: list[np.ndarray] = []
    msb_csi_parts: list[np.ndarray] = []
    X_hat = np.empty((m_tot, n_data), dtype=np.complex128)
    inv_s2 = 1.0 / s2

    for h, idx in layout["groups"]:
        c_h = len(idx)
        hm = h - 1
        L = 1 << h
        scale = math.sqrt((L * L - 1) / 3.0)
        step2 = 4.0 / scale  # Sub-lattice spacing is 2d!
        nv = nvar_grid[:, idx]
        inv_nv = 1.0 / (nv + 1e-12)
        seg_bits = np.empty((m_tot, c_h, 2, hm), dtype=np.uint8)
        seg_rel = np.empty((m_tot, c_h, 2, hm), dtype=np.float64)
        q_pair = [None, None]
        for axis_i, vals in ((0, re_all[:, idx]), (1, im_all[:, idx])):
            lsb_c = clean_lsb_grid[:, idx, axis_i].astype(np.float64)
            u = (vals * scale + (L - 1)) * 0.5
            q_f = (u - lsb_c) * 0.5
            q_int = np.clip(np.round(q_f).astype(np.int32), 0, (L >> 1) - 1)
            q_pair[axis_i] = q_int
            # Distance from midpoint boundary (0.5 in q units -> step2/2 in amplitude): smaller frac err = higher margin!
            margin_q = np.clip(0.5 - np.abs(q_f - q_int), 0.0, 0.5) * step2
            # Bit reliability weighted by sub-lattice margin^2 / noise_var (lower MSBs closer to boundary -> exact!)
            base_r = (margin_q * margin_q) * inv_nv
            g_int = q_int ^ (q_int >> 1)
            for bi in range(hm):
                seg_bits[:, :, axis_i, bi] = (g_int >> (hm - 1 - bi)) & 1
                # Higher bits in Gray code have exponentially larger boundary margin on average; lowest MSB is tightest
                seg_rel[:, :, axis_i, bi] = base_r * (1.0 + 0.15 * (hm - 1 - bi))
        idx_i = (q_pair[0] << 1) | clean_lsb_grid[:, idx, 0].astype(np.int32)
        idx_q = (q_pair[1] << 1) | clean_lsb_grid[:, idx, 1].astype(np.int32)
        X_hat[:, idx] = (((2.0 * idx_i - (L - 1)) / scale) + 1j * ((2.0 * idx_q - (L - 1)) / scale)) * inv_s2
        msb_bits_parts.append(seg_bits.reshape(-1))
        msb_rel_parts.append(seg_rel.reshape(-1))
        msb_csi_parts.append(np.repeat((step2 * step2) * inv_nv, 2 * hm).reshape(-1))

    msb_bits_flat = np.concatenate(msb_bits_parts)
    msb_rel_flat = np.concatenate(msb_rel_parts)
    msb_csi_flat = np.concatenate(msb_csi_parts)
    # Give Viterbi-cleaned LSB bits high baseline reliability (median MSB rel * 2) so RS focuses on MSB slips first
    lsb_rel_val = float(np.median(msb_rel_flat)) * 2.0 if len(msb_rel_flat) else 1e3
    lsb_csi_val = float(np.median(msb_csi_flat)) * 2.0 if len(msb_csi_flat) else 1e3
    all_bits = np.concatenate([lsb_info_flat, msb_bits_flat])
    all_rel = np.concatenate([np.full(len(lsb_info_flat), lsb_rel_val, dtype=np.float64), msb_rel_flat])
    all_csi = np.concatenate([np.full(len(lsb_info_flat), lsb_csi_val, dtype=np.float64), msb_csi_flat])
    return all_bits, all_rel, all_csi, X_hat


# =============================================================================
# 4c. 5/6-MSB Prefix-PAS + Hardened C99 Dual-Slot QC-LDPC Engine (4M / 16M-QAM!)
# =============================================================================

_PAS_MB = 8
_PAS_KB = 80
_PAS_NB = 88
_PAS_KB_16M = 88
_PAS_Z = 384
_PAS_N_CODE = _PAS_NB * _PAS_Z   # 33,792 coded bits (4M-QAM)
_PAS_K_CODE = _PAS_KB * _PAS_Z   # 30,720 systematic amplitude bits (10 b x 3072 1D syms)
_PAS_M_CODE = _PAS_MB * _PAS_Z   #  3,072 parity sign bits (= 3072 1D syms/CW)
_PAS_N_BUCKETS = 32
_PAS_N_BUCKETS_16M = 64

_PAS_LIB_CACHE: Optional[ctypes.CDLL] = None
_PAS_CODEC_CACHE: dict[tuple, object] = {}
_SHANNON_PHY_MOD = None


def _get_shannon_phy():
    """Lazy-import shannon_phy_v1 from alongside speedcast_modem.py (zero CWD assumption)."""
    global _SHANNON_PHY_MOD
    if _SHANNON_PHY_MOD is not None:
        return _SHANNON_PHY_MOD
    try:
        import shannon_phy_v1 as _spv1
    except ImportError:
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import shannon_phy_v1 as _spv1
    _SHANNON_PHY_MOD = _spv1
    return _spv1


def _build_pas_qc_base_matrix(kb: int = _PAS_KB, seed: int = 20260401) -> np.ndarray:
    """Deterministic girth >= 6 QC-LDPC data base matrix (8 x kb, Z=384; kb=80 -> R=10/11, kb=88 -> R=11/12)."""
    rng = np.random.default_rng(seed)
    H = np.full((_PAS_MB, kb), -1, dtype=np.int32)
    col_wts = [4] * 16 + [3] * (kb - 16)
    row_wt = sum(col_wts) // _PAS_MB
    row_rem = np.full(_PAS_MB, row_wt, dtype=np.int32)

    used_diffs = {(r1, r2): set() for r1 in range(_PAS_MB) for r2 in range(r1 + 1, _PAS_MB)}
    used_diffs[(0, 4)].add(1 % _PAS_Z)
    used_diffs[(4, 7)].add((-1) % _PAS_Z)
    used_diffs[(0, 7)].add(0)
    for r in range(_PAS_MB - 1):
        used_diffs[(r, r + 1)].add(0)

    for c, wt in enumerate(col_wts):
        order = np.lexsort((rng.random(_PAS_MB), -row_rem))
        rows = sorted(int(r) for r in order[:wt])
        for r in rows:
            row_rem[r] -= 1
        for _ in range(200):
            shifts = [int(rng.integers(0, _PAS_Z)) for _ in range(wt)]
            conflict = False
            for i in range(wt):
                for j in range(i + 1, wt):
                    if (shifts[i] - shifts[j]) % _PAS_Z in used_diffs[(rows[i], rows[j])]:
                        conflict = True
                        break
                if conflict:
                    break
            if not conflict:
                for i, r in enumerate(rows):
                    H[r, c] = shifts[i]
                for i in range(wt):
                    for j in range(i + 1, wt):
                        used_diffs[(rows[i], rows[j])].add((shifts[i] - shifts[j]) % _PAS_Z)
                break
        else:
            raise RuntimeError(f"PAS QC-LDPC girth-6 placement failed at col {c}")
    return H


def _load_pas_c_lib() -> ctypes.CDLL:
    """Auto-compile and load zero-dependency C99 `pas_ldpc.c` shared library once per process."""
    global _PAS_LIB_CACHE
    if _PAS_LIB_CACHE is not None:
        return _PAS_LIB_CACHE

    here = Path(__file__).resolve().parent
    src = here / "pas_ldpc.c"
    if not src.exists():
        raise FileNotFoundError(
            f"Missing {src} required for pas-4m / pas-turbo profiles! Keep pas_ldpc.c alongside speedcast_modem.py."
        )
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    local_lib = here / f"libpas_ldpc{ext}"
    tmp_lib = Path("/tmp") / f"speedcast_pas_ldpc_{src_hash}{ext}"

    # Prefer local shared lib if dir is writable, else /tmp cache keyed by source hash
    lib_path = local_lib if os.access(here, os.W_OK) else tmp_lib
    need_build = (not lib_path.exists()) or (src.stat().st_mtime > lib_path.stat().st_mtime)
    if need_build:
        cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("No C compiler (clang/cc/gcc) found to compile pas_ldpc.c")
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

    lib.ldpc_init_slot.argtypes = [ctypes.c_int32, ctypes.c_int32, c_i32p]
    lib.ldpc_init_slot.restype = ctypes.c_int32
    lib.ldpc_encode_slot.argtypes = [ctypes.c_int32, c_u8p, c_u8p]
    lib.ldpc_syndrome_weight_slot.argtypes = [ctypes.c_int32, c_u8p]
    lib.ldpc_syndrome_weight_slot.restype = ctypes.c_int32
    lib.ldpc_decode_nms_slot.argtypes = [ctypes.c_int32, c_f32p, c_u8p, ctypes.c_int32, ctypes.c_float]
    lib.ldpc_decode_nms_slot.restype = ctypes.c_int32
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
    lib.pam2048_demap_llr.argtypes = [c_f32p, c_f32p, c_f32p, c_u8p, c_f32p, ctypes.c_int32, c_f32p]
    lib.pam2048_hard_slice.argtypes = [c_f32p, c_f32p, c_u8p, c_f32p, ctypes.c_int32, c_f32p]
    lib.pam4096_demap_llr.argtypes = [c_f32p, c_f32p, c_f32p, c_u8p, c_f32p, ctypes.c_int32, ctypes.c_int32, c_f32p]
    lib.pam4096_hard_slice.argtypes = [c_f32p, c_f32p, c_u8p, c_f32p, ctypes.c_int32, c_f32p]

    H0 = np.ascontiguousarray(_build_pas_qc_base_matrix(_PAS_KB, seed=20260401), dtype=np.int32)
    if int(lib.ldpc_init_slot(0, _PAS_KB, H0.ctypes.data_as(c_i32p))) != 0:
        raise RuntimeError("ldpc_init_slot(0, 80) failed")
    H1 = np.ascontiguousarray(_build_pas_qc_base_matrix(_PAS_KB_16M, seed=20260416), dtype=np.int32)
    if int(lib.ldpc_init_slot(1, _PAS_KB_16M, H1.ctypes.data_as(c_i32p))) != 0:
        raise RuntimeError("ldpc_init_slot(1, 88) failed")
    _PAS_LIB_CACHE = lib
    return lib


def _design_pas_band(n_syms: int, target_h_msb: float, n_buckets: int = _PAS_N_BUCKETS) -> dict:
    """Maxwell-Boltzmann 32/64-bucket composition matched to exact target MSB entropy H_msb."""
    e2_b = np.array(
        [np.mean((2 * np.arange(32 * b, 32 * (b + 1)) + 1) ** 2) for b in range(n_buckets)],
        dtype=np.float64,
    )

    def _ent(nu: float) -> tuple[float, np.ndarray]:
        logw = -nu * e2_b
        logw -= logw.max()
        p = np.exp(logw)
        p /= p.sum()
        nz = p > 1e-15
        return float(-np.sum(p[nz] * np.log2(p[nz]))), p

    lo, hi = 0.0, 1e-3
    while _ent(hi)[0] > target_h_msb:
        hi *= 2.0
    for _ in range(60):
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
    k_ccdm = int(math.floor(log2_mult)) - 2
    p_emp = cnt / float(n_syms)
    d_scale = float(1.0 / math.sqrt(float(np.sum(p_emp * e2_b))))
    log_prior = np.where(cnt > 0, np.log(np.maximum(p_emp, 1e-30)), -1e30).astype(np.float32)
    return {
        "counts": np.ascontiguousarray(cnt, dtype=np.int32),
        "n_syms": n_syms,
        "k_ccdm": k_ccdm,
        "d_scale": d_scale,
        "log_prior": np.ascontiguousarray(log_prior, dtype=np.float32),
    }


def _pas_gray_to_bin10(g: np.ndarray) -> np.ndarray:
    u = g.copy()
    u ^= u >> 8
    u ^= u >> 4
    u ^= u >> 2
    u ^= u >> 1
    return u


class _PasLdpcCodec:
    """5/6-MSB Prefix-PAS + C99 Dual-Slot QC-LDPC + 2048/4096-PAM (4M / 16M-QAM) codeword engine."""

    def __init__(self, band_specs: tuple[tuple[int, float], ...], pas_mode: str = "4m"):
        assert sum(n for n, _ in band_specs) == _PAS_M_CODE
        self.lib = _load_pas_c_lib()
        self.pas_mode = pas_mode
        self.is_16m = (pas_mode == "16m")
        self.slot = 1 if self.is_16m else 0
        self.kb = _PAS_KB_16M if self.is_16m else _PAS_KB
        self.m_code = _PAS_M_CODE
        self.k_code = self.kb * _PAS_Z
        self.n_code = (self.kb + _PAS_MB) * _PAS_Z
        self.amp_bits = 11 if self.is_16m else 10
        self.msb_bits = 6 if self.is_16m else 5
        self.n_buckets = _PAS_N_BUCKETS_16M if self.is_16m else _PAS_N_BUCKETS

        self.bands = [_design_pas_band(n, h, n_buckets=self.n_buckets) for n, h in band_specs]
        self.k_info_cw = sum(b["k_ccdm"] + 5 * b["n_syms"] for b in self.bands)

        self.band_id = np.empty(_PAS_M_CODE, dtype=np.uint8)
        self.d_scale_vec = np.empty(_PAS_M_CODE, dtype=np.float32)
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
        buckets_all = np.empty(_PAS_M_CODE, dtype=np.uint8)
        lsbs_all = np.empty(_PAS_M_CODE, dtype=np.int32)

        in_pos = 0
        sym_pos = 0
        for b in self.bands:
            n, kc = b["n_syms"], b["k_ccdm"]
            ccdm_in = np.ascontiguousarray(info_bits[in_pos : in_pos + kc], dtype=np.uint8)
            in_pos += kc
            bkt = np.empty(n, dtype=np.uint8)
            self.lib.ccdm_encode(
                ccdm_in.ctypes.data_as(c_u8p), kc,
                b["counts"].ctypes.data_as(c_i32p), self.n_buckets, n,
                bkt.ctypes.data_as(c_u8p),
            )
            buckets_all[sym_pos : sym_pos + n] = bkt

            lb = info_bits[in_pos : in_pos + 5 * n].reshape(n, 5).astype(np.int32)
            in_pos += 5 * n
            lsbs_all[sym_pos : sym_pos + n] = (
                (lb[:, 0] << 4) | (lb[:, 1] << 3) | (lb[:, 2] << 2) | (lb[:, 3] << 1) | lb[:, 4]
            )
            sym_pos += n

        b_i = buckets_all.astype(np.int32)
        g_msb = b_i ^ (b_i >> 1)
        g_amp = (g_msb << 5) | lsbs_all
        sb2d = sys_bits.reshape(_PAS_M_CODE, self.amp_bits)
        for bit_i in range(self.amp_bits):
            sb2d[:, bit_i] = ((g_amp >> (self.amp_bits - 1 - bit_i)) & 1).astype(np.uint8)

        par_bits = np.empty(_PAS_M_CODE, dtype=np.uint8)
        self.lib.ldpc_encode_slot(self.slot, sys_bits.ctypes.data_as(c_u8p), par_bits.ctypes.data_as(c_u8p))

        u = _pas_gray_to_bin10(g_amp)
        mag = (2 * u + 1).astype(np.float32)
        sgn = np.where(par_bits == 0, 1.0, -1.0).astype(np.float32)
        return sgn * mag * self.d_scale_vec

    def decode_cw(
        self, y_1d: np.ndarray, sigma2_1d: np.ndarray, max_iter: int = 30, alpha: float = 0.75
    ) -> tuple[np.ndarray, int, int, np.ndarray]:
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        y_f = np.ascontiguousarray(y_1d, dtype=np.float32)
        s2_f = np.ascontiguousarray(sigma2_1d, dtype=np.float32)
        llr = np.empty(self.n_code, dtype=np.float32)
        hard = np.empty(self.n_code, dtype=np.uint8)

        if self.is_16m:
            self.lib.pam4096_demap_llr(
                y_f.ctypes.data_as(c_f32p),
                s2_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p),
                _PAS_M_CODE,
                self.k_code,
                llr.ctypes.data_as(c_f32p),
            )
        else:
            self.lib.pam2048_demap_llr(
                y_f.ctypes.data_as(c_f32p),
                s2_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p),
                _PAS_M_CODE,
                llr.ctypes.data_as(c_f32p),
            )
        status = int(self.lib.ldpc_decode_nms_slot(
            self.slot,
            llr.ctypes.data_as(c_f32p),
            hard.ctypes.data_as(c_u8p),
            max_iter, ctypes.c_float(alpha),
        ))

        sb2d = hard[:self.k_code].reshape(_PAS_M_CODE, self.amp_bits)
        g_amp = np.zeros(_PAS_M_CODE, dtype=np.int32)
        for bit_i in range(self.amp_bits):
            g_amp |= sb2d[:, bit_i].astype(np.int32) << (self.amp_bits - 1 - bit_i)
        g_msb = g_amp >> 5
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
                out[out_pos : out_pos + 5 * n] = sb2d[sym_pos : sym_pos + n, self.msb_bits : self.amp_bits].reshape(-1)
                out_pos += 5 * n
                sym_pos += n
        else:
            ccdm_errs = len(self.bands)

        if status > 0 and ccdm_errs == 0:
            u = _pas_gray_to_bin10(g_amp)
            mag = (2 * u + 1).astype(np.float32)
            sgn = np.where(hard[self.k_code:] == 0, 1.0, -1.0).astype(np.float32)
            x_hat = sgn * mag * self.d_scale_vec
        else:
            x_hat = np.empty(_PAS_M_CODE, dtype=np.float32)
            slicer = self.lib.pam4096_hard_slice if self.is_16m else self.lib.pam2048_hard_slice
            slicer(
                y_f.ctypes.data_as(c_f32p),
                self.d_scale_vec.ctypes.data_as(c_f32p),
                self.band_id.ctypes.data_as(c_u8p),
                self.log_prior_mat.ctypes.data_as(c_f32p),
                _PAS_M_CODE,
                x_hat.ctypes.data_as(c_f32p),
            )
        return out, status, ccdm_errs, x_hat

    def decode_cws_batch(
        self,
        y_batch: np.ndarray,
        sigma2_batch: np.ndarray,
        skip_mask: Optional[np.ndarray] = None,
        max_iter: int = 30,
        alpha: float = 0.75,
        n_threads: int = 0,
        return_post_conf: bool = False,
    ) -> tuple:
        """Thread-safe C99 pthread batch decoder for 4M/16M NMS PAS codewords (respects skip_mask)."""
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        y_f = np.ascontiguousarray(y_batch, dtype=np.float32)
        s2_f = np.ascontiguousarray(sigma2_batch, dtype=np.float32)
        n_cws = int(y_f.shape[0])
        skip_u8 = np.ascontiguousarray(skip_mask, dtype=np.uint8) if skip_mask is not None else None

        hard_batch = np.empty((n_cws, self.n_code), dtype=np.uint8)
        status_arr = np.zeros(n_cws, dtype=np.int32)
        post_conf_arr = np.zeros(n_cws, dtype=np.float32)
        out_batch = np.zeros((n_cws, self.k_info_cw), dtype=np.uint8)
        ccdm_errs_arr = np.zeros(n_cws, dtype=np.int32)
        xhat_batch = np.empty((n_cws, _PAS_M_CODE), dtype=np.float32)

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
                5,
                0,
                1,
                0,
                1,
                int(max_iter),
                ctypes.c_float(alpha),
                skip_u8.ctypes.data_as(c_u8p) if skip_u8 is not None else c_u8p(),
                int(n_threads),
                hard_batch.ctypes.data_as(c_u8p),
                status_arr.ctypes.data_as(c_i32p),
                post_conf_arr.ctypes.data_as(c_f32p) if return_post_conf else c_f32p(),
            ))
            if rc < 0:
                raise RuntimeError(f"ldpc_decode_sp_bicm_batch_slot failed for slot {self.slot} (rc={rc})")

            slicer = self.lib.pam4096_hard_slice if self.is_16m else self.lib.pam2048_hard_slice
            n_bands = len(self.bands)
            for ci_raw in active_indices:
                ci = int(ci_raw)
                st = int(status_arr[ci])
                if st > 0:
                    hard = hard_batch[ci]
                    sb2d = hard[: self.k_code].reshape(_PAS_M_CODE, self.amp_bits)
                    g_amp = np.zeros(_PAS_M_CODE, dtype=np.int32)
                    for bit_i in range(self.amp_bits):
                        g_amp |= sb2d[:, bit_i].astype(np.int32) << (self.amp_bits - 1 - bit_i)
                    g_msb = g_amp >> 5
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
                        out[out_pos : out_pos + 5 * n] = sb2d[sym_pos : sym_pos + n, self.msb_bits : self.amp_bits].reshape(-1)
                        out_pos += 5 * n
                        sym_pos += n
                    ccdm_errs_arr[ci] = ce
                    if ce == 0:
                        u = _pas_gray_to_bin10(g_amp)
                        mag = (2 * u + 1).astype(np.float32)
                        sgn = np.where(hard[self.k_code :] == 0, 1.0, -1.0).astype(np.float32)
                        xhat_batch[ci] = sgn * mag * self.d_scale_vec
                    else:
                        slicer(
                            y_f[ci].ctypes.data_as(c_f32p),
                            self.d_scale_vec.ctypes.data_as(c_f32p),
                            self.band_id.ctypes.data_as(c_u8p),
                            self.log_prior_mat.ctypes.data_as(c_f32p),
                            _PAS_M_CODE,
                            xhat_batch[ci].ctypes.data_as(c_f32p),
                        )
                else:
                    ccdm_errs_arr[ci] = n_bands
                    slicer(
                        y_f[ci].ctypes.data_as(c_f32p),
                        self.d_scale_vec.ctypes.data_as(c_f32p),
                        self.band_id.ctypes.data_as(c_u8p),
                        self.log_prior_mat.ctypes.data_as(c_f32p),
                        _PAS_M_CODE,
                        xhat_batch[ci].ctypes.data_as(c_f32p),
                    )
        if return_post_conf:
            return out_batch, status_arr, ccdm_errs_arr, xhat_batch, post_conf_arr
        return out_batch, status_arr, ccdm_errs_arr, xhat_batch


def _get_pas_codec(
    band_specs: tuple[tuple, ...],
    pas_mode: str = "4m",
    m_code: Optional[int] = None,
    sigma_int: Optional[float] = None,
):
    if pas_mode in ("mlc", "mlc2"):
        mc = int(m_code or 16384)
        sig = round(float(_PAS_MLC_SIGMA_INT if sigma_int is None else sigma_int), 6)
        s2_rs = 1 if pas_mode == "mlc2" else 0
        key = (pas_mode, mc, sig, s2_rs, band_specs)
        if key not in _PAS_CODEC_CACHE:
            spv1 = _get_shannon_phy()
            _PAS_CODEC_CACHE[key] = spv1.MlcMsdCodec(
                band_specs, m_code=mc, sigma_int_target=sig, s2_rs_mode=s2_rs
            )
        return _PAS_CODEC_CACHE[key]
    key = (pas_mode, band_specs)
    if key not in _PAS_CODEC_CACHE:
        if pas_mode in ("64m", "256m"):
            spv1 = _get_shannon_phy()
            _PAS_CODEC_CACHE[key] = spv1.PasLdpcV1(band_specs, pas_mode=pas_mode)
        else:
            _PAS_CODEC_CACHE[key] = _PasLdpcCodec(band_specs, pas_mode=pas_mode)
    return _PAS_CODEC_CACHE[key]


def _pas_m_code_for_mode(pas_mode: str, n_fft: int = 8192) -> int:
    if pas_mode in ("mlc", "mlc2"):
        return 16384 if int(n_fft) >= 4096 * RATE_MULT else 9216
    if pas_mode in ("64m", "256m"):
        spv1 = _get_shannon_phy()
        return int(spv1._MB * spv1._SLOT_SPECS[pas_mode]["z"])
    return _PAS_M_CODE


def _pas_band_specs(prof: ModemProfile) -> tuple[list[np.ndarray], list[int], tuple[tuple, ...], object]:
    """Compute band carrier indices, proportional m_code allocation, band_specs, and cached PAS/MLC codec."""
    assert prof.pas_profile is not None
    db = prof.data_bins
    m_code = _pas_m_code_for_mode(prof.pas_mode, prof.n_fft)
    car_idxs: list[np.ndarray] = []
    hs: list[float] = []
    forced_mids: list[Optional[int]] = []
    for band_row in prof.pas_profile:
        lo, hi, val = int(band_row[0]), int(band_row[1]), float(band_row[2])
        fm = int(band_row[3]) if len(band_row) >= 4 and band_row[3] is not None else None
        idx = np.where((db >= lo) & (db < hi))[0].astype(np.int32)
        if len(idx) == 0:
            continue
        car_idxs.append(idx)
        hs.append(val)
        forced_mids.append(fm)

    tot_c = sum(len(ix) for ix in car_idxs)
    raw_alloc = [m_code * len(ix) / float(tot_c) for ix in car_idxs]
    if prof.is_mlc:
        # Allocate exact whole N_ess=256 blocks (64 for M_CW=16384, 36 for M_CW=9216) minimizing max carrier ratio
        n_ess = 256
        n_blks_tot = m_code // n_ess
        raw_blks = [n_blks_tot * len(ix) / float(tot_c) for ix in car_idxs]
        blks = [max(1, int(round(v))) for v in raw_blks]
        diff_b = n_blks_tot - sum(blks)
        if diff_b != 0:
            step_b = 1 if diff_b > 0 else -1
            for _ in range(abs(diff_b)):
                if step_b > 0:
                    j = int(np.argmin([(blks[i] + 1) / len(car_idxs[i]) for i in range(len(blks))]))
                else:
                    j = int(np.argmax([blks[i] / len(car_idxs[i]) if blks[i] > 1 else -1.0 for i in range(len(blks))]))
                blks[j] += step_b
        alloc = [b * n_ess for b in blks]
        band_specs = tuple(
            (blks[i], hs[i]) if forced_mids[i] is None else (blks[i], hs[i], forced_mids[i])
            for i in range(len(car_idxs))
        )
        codec = _get_pas_codec(band_specs, pas_mode=prof.pas_mode, m_code=m_code, sigma_int=_PAS_MLC_SIGMA_INT)
        return car_idxs, alloc, band_specs, codec
    if prof.pas_mode == "256m":
        # FL3: exact-integer proportional allocation eliminates 0.89% BPSK tail-filler rounding loss!
        alloc = [max(1, int(round(v))) for v in raw_alloc]
        diff = m_code - sum(alloc)
        if diff != 0:
            step = 1 if diff > 0 else -1
            for _ in range(abs(diff)):
                if step > 0:
                    j = int(np.argmin([(alloc[i] + 1) / len(car_idxs[i]) for i in range(len(alloc))]))
                else:
                    j = int(np.argmax([alloc[i] / len(car_idxs[i]) if alloc[i] > 1 else -1.0 for i in range(len(alloc))]))
                alloc[j] += step
    else:
        # Allocate m_code (3072 for 4m/16m, 6144 for 64m) 1D syms/CW in exact carrier proportion (multiples of 8)
        alloc = [max(8, int(round(v / 8.0)) * 8) for v in raw_alloc]
        diff = m_code - sum(alloc)
        if diff != 0:
            step = 8 if diff > 0 else -8
            for _ in range(abs(diff) // 8):
                if step > 0:
                    j = int(np.argmin([(alloc[i] + 8) / len(car_idxs[i]) for i in range(len(alloc))]))
                else:
                    j = int(np.argmax([alloc[i] / len(car_idxs[i]) for i in range(len(alloc))]))
                alloc[j] += step

    band_specs = tuple((alloc[i], hs[i]) for i in range(len(car_idxs)))
    codec = _get_pas_codec(band_specs, pas_mode=prof.pas_mode)
    return car_idxs, alloc, band_specs, codec


def _pas_outer_layout(prof: ModemProfile, framed_len: int) -> dict:
    """Compute exact 1-to-1 CW layout for rs_nsym == 0 (~1.5-2% GF(2^8) Cauchy MDS outer code).
    Supports >1.9 MB payloads by balanced striping into <=240 (64m) or <=251 (256m/mlc) data-CW stripes (k_s + p_s <= 255)."""
    _, _, _, codec = _pas_band_specs(prof)
    k_info_cw = int(codec.k_info_cw)
    cw_bytes = k_info_cw // 8
    data_bytes_per_cw = cw_bytes - 4
    if data_bytes_per_cw <= 0:
        raise ValueError(f"Invalid PAS CW payload size: cw_bytes={cw_bytes}")
    k_total = max(1, math.ceil(framed_len / data_bytes_per_cw))
    is_high_cw = prof.pas_mode in ("256m", "mlc", "mlc2")
    is_mlc_short = prof.is_mlc and (int(codec.m_code) == 9216)
    max_k_stripe = 248 if prof.is_mlc2 else (251 if is_high_cw else 240)
    par_frac = 0.029 if prof.is_mlc2 else (0.015 if is_high_cw else 0.02)
    n_stripes = max(1, math.ceil(k_total / max_k_stripe))
    stripes: list[tuple[int, int, int]] = []
    rem_bytes = framed_len
    base_k = k_total // n_stripes
    rem_k = k_total % n_stripes
    for si in range(n_stripes):
        k_s = base_k + (1 if si < rem_k else 0)
        if prof.is_mlc2:
            if is_mlc_short:
                p_s = max(2, min(255 - k_s, int(math.ceil(k_s * 0.03))))
            else:
                p_s = max(
                    6 if k_s >= 150 else (4 if k_s >= 60 else 2),
                    min(255 - k_s, int(math.floor(k_s * par_frac + 0.5))),
                )
        elif is_mlc_short and k_s <= 20:
            p_s = 1
        elif prof.pas_mode == "mlc":
            p_s = max(3 if k_s >= 80 else 2, min(255 - k_s, int(math.floor(k_s * par_frac + 0.5))))
        else:
            p_s = max(2 if is_high_cw else 1, min(255 - k_s, math.ceil(k_s * par_frac)))
        cap_s = k_s * data_bytes_per_cw
        dlen_s = min(rem_bytes, cap_s) if si < n_stripes - 1 else rem_bytes
        rem_bytes -= dlen_s
        stripes.append((k_s, p_s, dlen_s))
    n_par_total = sum(p_s for _, p_s, _ in stripes)
    return {
        "codec": codec,
        "k_info_cw": k_info_cw,
        "cw_bytes": cw_bytes,
        "data_bytes_per_cw": data_bytes_per_cw,
        "k_data_cws": k_total,
        "n_par": n_par_total,
        "n_cws": k_total + n_par_total,
        "stripes": stripes,
    }


def _pas_cauchy_recoverable(prof: ModemProfile, framed_len: int, erased_bits: Optional[np.ndarray]) -> bool:
    """Return True iff every Cauchy MDS stripe has <= p_s dead LDPC codewords (guaranteed exact recovery!).
    Accepts BOTH CW-granular (n_cws,) bool/uint8 masks (FL1 pas-mlc) and legacy (n_cws * k_info_cw,) masks."""
    if erased_bits is None or prof.rs_nsym != 0:
        return False
    info = _pas_outer_layout(prof, framed_len)
    n_cws = info["n_cws"]
    k_cw = info["k_info_cw"]
    if erased_bits.ndim == 1 and len(erased_bits) == n_cws:
        dead_cw = erased_bits.astype(bool, copy=False)
    else:
        if len(erased_bits) < n_cws * k_cw:
            return False
        dead_cw = erased_bits[: n_cws * k_cw].reshape(n_cws, k_cw)[:, 0]
    off = 0
    for k_s, p_s, _ in info["stripes"]:
        n_s = k_s + p_s
        if int(np.sum(dead_cw[off : off + n_s])) > p_s:
            return False
        off += n_s
    return True


def _pas_outer_encode_bits(framed_payload: bytes, prof: ModemProfile) -> tuple[np.ndarray, dict]:
    """Encode framed_payload via Cauchy MDS outer code with strict 1-to-1 LDPC CW alignment (zero cross-CW bleed)."""
    spv1 = _get_shannon_phy()
    info = _pas_outer_layout(prof, len(framed_payload))
    k_cw: int = info["k_info_cw"]
    cw_bytes: int = info["cw_bytes"]
    n_cws: int = info["n_cws"]
    pad_bits = k_cw - cw_bytes * 8

    cws_all: list[bytes] = []
    pos = 0
    for k_s, p_s, dlen_s in info["stripes"]:
        outer = spv1.CodewordErasureOuterCode(k_s, p_s, cw_bytes, parity_crc=prof.is_mlc)
        cws_all.extend(outer.encode_stream(framed_payload[pos : pos + dlen_s]))
        pos += dlen_s
    assert len(cws_all) == n_cws

    data_bits = np.zeros(n_cws * k_cw, dtype=np.uint8)
    for ci, cw_b in enumerate(cws_all):
        mask = np.frombuffer(_prbs_bytes(cw_bytes, seed=0x534D2026 ^ ci), dtype=np.uint8)
        scr = np.frombuffer(cw_b, dtype=np.uint8) ^ mask
        bits_cw = np.unpackbits(scr)
        base = ci * k_cw
        data_bits[base : base + cw_bytes * 8] = bits_cw
        if pad_bits > 0:
            # Pad remaining (k_info_cw % 8) spare bits strictly within CW ci (never across CW boundary!)
            data_bits[base + cw_bytes * 8 : base + k_cw] = 0
    return data_bits, info


def _pas_outer_decode_bits(
    bits_full: np.ndarray,
    erased_full: Optional[np.ndarray],
    prof: ModemProfile,
    framed_len: int,
    prbs_masks_all: Optional[np.ndarray] = None,
) -> tuple[bytes, int, int, int]:
    """Decode strict 1-to-1 LDPC CW bits (or FL1 bit-packed CW bytes (n_cws, cw_bytes)) via Cauchy MDS outer code.
    Accepts BOTH CW-granular (n_cws,) and legacy bit-level (n_cws * k_info_cw,) erased_full masks.
    Returns (framed_rx, total_cws_recovered, total_cws_erased, max_stripe_cws_recovered)."""
    spv1 = _get_shannon_phy()
    info = _pas_outer_layout(prof, framed_len)
    k_cw: int = info["k_info_cw"]
    cw_bytes: int = info["cw_bytes"]
    n_cws: int = info["n_cws"]
    is_packed = (bits_full.ndim == 2 and bits_full.shape[0] >= n_cws and bits_full.shape[1] >= cw_bytes)
    if not is_packed and len(bits_full) < n_cws * k_cw:
        raise ValueError(f"Truncated PAS outer bitstream: got {len(bits_full)}, need {n_cws * k_cw}")
    is_cw_er = (erased_full is not None and erased_full.ndim == 1 and len(erased_full) == n_cws)

    rx_cws: list[bytes] = []
    ldpc_ok: list[bool] = []
    use_cached_prbs = (
        prbs_masks_all is not None
        and prbs_masks_all.ndim == 2
        and prbs_masks_all.shape[0] >= n_cws
        and prbs_masks_all.shape[1] >= cw_bytes
    )
    for ci in range(n_cws):
        if erased_full is None:
            ok_ci = True
        elif is_cw_er:
            ok_ci = not bool(erased_full[ci])
        else:
            ok_ci = not bool(erased_full[ci * k_cw])
        ldpc_ok.append(ok_ci)
        if is_packed:
            raw_b = bits_full[ci, :cw_bytes]
        else:
            base = ci * k_cw
            raw_b = np.packbits(bits_full[base : base + cw_bytes * 8])
        mask = (
            prbs_masks_all[ci, :cw_bytes]
            if use_cached_prbs
            else np.frombuffer(_prbs_bytes(cw_bytes, seed=0x534D2026 ^ ci), dtype=np.uint8)
        )
        rx_cws.append((raw_b ^ mask).tobytes())

    out = bytearray()
    total_rec = 0
    max_rec = 0
    total_er = sum(1 for ok in ldpc_ok if not ok)
    cw_pos = 0
    for k_s, p_s, dlen_s in info["stripes"]:
        n_s = k_s + p_s
        outer = spv1.CodewordErasureOuterCode(k_s, p_s, cw_bytes, parity_crc=prof.is_mlc)
        dec_s, n_rec_s = outer.decode_stream(
            rx_cws[cw_pos : cw_pos + n_s],
            ldpc_ok[cw_pos : cw_pos + n_s],
            dlen_s,
        )
        out.extend(dec_s)
        total_rec += n_rec_s
        if n_rec_s > max_rec:
            max_rec = n_rec_s
        cw_pos += n_s
    return bytes(out), total_rec, total_er, max_rec


_PAS_PACKET_LAYOUT_CACHE: dict[tuple, dict] = {}


def _pas_packet_layout(prof: ModemProfile, stereo: bool, rs_stream_len: int) -> dict:
    """Compute exact packet-wide band-interleaved PAS-LDPC framing (supports 4m/16m RS and 64m Cauchy outer code).
    When prof.rs_nsym == 0, rs_stream_len is framed_len (len(comp_bytes) + 32)."""
    assert prof.pas_profile is not None
    cache_key = (
        prof.id, prof.n_fft, prof.bin_lo, prof.bin_hi, prof.pilot_step, prof.rs_nsym,
        prof.pas_mode, prof.pas_profile, prof.notched_bins,
        (float(_PAS_MLC_SIGMA_INT) if prof.is_mlc else 0.0),
        bool(stereo), int(rs_stream_len), FS,
    )
    cached = _PAS_PACKET_LAYOUT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    db = prof.data_bins
    n_data = len(db)
    lanes = 2 if stereo else 1

    car_idxs, alloc, band_specs, codec = _pas_band_specs(prof)
    outer_info: Optional[dict] = None
    is_data_cw: Optional[np.ndarray] = None
    if prof.rs_nsym == 0:
        outer_info = _pas_outer_layout(prof, rs_stream_len)
        n_cws = outer_info["n_cws"]
        is_data_cw = np.zeros(n_cws, dtype=bool)
        cw_off = 0
        for k_s, p_s, _ in outer_info["stripes"]:
            is_data_cw[cw_off : cw_off + k_s] = True
            cw_off += k_s + p_s
    else:
        n_stream_bits = rs_stream_len * 8
        n_cws = max(1, math.ceil(n_stream_bits / codec.k_info_cw))
    n_syms = max(
        math.ceil((n_cws * alloc[i]) / (lanes * 2 * len(car_idxs[i])))
        for i in range(len(car_idxs))
    )

    perms: list[np.ndarray] = []
    tail_vals: list[np.ndarray] = []
    for bi, ix in enumerate(car_idxs):
        lane_slots = 2 * len(ix)
        sym_slots = lanes * lane_slots
        pool_n = n_syms * sym_slots
        need_n = n_cws * alloc[bi]
        rng_p = np.random.default_rng(0x50415302 ^ (prof.id << 8) ^ (bi << 4) ^ (n_syms << 16) ^ lanes)
        if prof.is_mlc:
            # v2.0 Bresenham Cross-Band Synchronized Time-Localized CW Mapping (50/50 L/R balanced!):
            # Distributes need_n active slots proportionally across s=0..n_syms-1 so ALL bands stay
            # strictly phase-locked to the exact same CW index on every OFDM symbol (a catastrophic
            # single-symbol glitch/knock touches <= 2 CWs across all 6 bands -> 100% Cauchy recovery!),
            # while permuting carriers/dims/L-R strictly within each symbol's local slice!
            active_parts: list[np.ndarray] = []
            tail_parts: list[np.ndarray] = []
            for s_i in range(n_syms):
                base = s_i * sym_slots
                if lanes == 2:
                    l_perm = base + rng_p.permutation(lane_slots)
                    r_perm = base + lane_slots + rng_p.permutation(lane_slots)
                    row_s = np.empty(sym_slots, dtype=np.int32)
                    if s_i & 1:
                        row_s[0::2] = r_perm
                        row_s[1::2] = l_perm
                    else:
                        row_s[0::2] = l_perm
                        row_s[1::2] = r_perm
                else:
                    row_s = (base + rng_p.permutation(sym_slots)).astype(np.int32)
                n_use = ((s_i + 1) * need_n) // n_syms - (s_i * need_n) // n_syms
                active_parts.append(row_s[:n_use])
                if n_use < sym_slots:
                    tail_parts.append(row_s[n_use:])
            perm = np.concatenate(active_parts + tail_parts) if tail_parts else np.concatenate(active_parts)
        else:
            # v0.7.2 Packet-Wide Strided Time-Interleaving with Exact 50/50 L/R Lane Balance:
            # Every LDPC codeword strides uniformly across ALL n_syms OFDM symbols (in randomized packet-wide
            # order) while alternating L/R lanes on every step. Averages L/R channel asymmetry (+0.3 dB) and
            # per-symbol pk4 trims (+0.6 dB) identically across all CWs while absorbing isolated transients!
            sym_ord = rng_p.permutation(n_syms)
            idx_mat = np.empty((n_syms, sym_slots), dtype=np.int32)
            if lanes == 2:
                for pos_r, s_i in enumerate(sym_ord):
                    base = int(s_i) * sym_slots
                    l_perm = base + rng_p.permutation(lane_slots)
                    r_perm = base + lane_slots + rng_p.permutation(lane_slots)
                    if pos_r & 1:
                        idx_mat[pos_r, 0::2] = r_perm
                        idx_mat[pos_r, 1::2] = l_perm
                    else:
                        idx_mat[pos_r, 0::2] = l_perm
                        idx_mat[pos_r, 1::2] = r_perm
            else:
                for pos_r, s_i in enumerate(sym_ord):
                    idx_mat[pos_r] = int(s_i) * sym_slots + rng_p.permutation(sym_slots)
            perm = idx_mat.T.reshape(-1)
        perms.append(perm)
        n_tail = pool_n - need_n
        if n_tail > 0:
            # Deterministic unit-variance BPSK tail fillers (known identically to RX for DD-CE!)
            tail_vals.append(rng_p.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_tail))
        else:
            tail_vals.append(np.empty(0, dtype=np.float32))

    prbs_masks_all: Optional[np.ndarray] = None
    if prof.is_mlc and outer_info is not None:
        cw_b_m = int(outer_info["cw_bytes"])
        prbs_masks_all = np.empty((n_cws, cw_b_m), dtype=np.uint8)
        for ci_m in range(n_cws):
            prbs_masks_all[ci_m] = np.frombuffer(_prbs_bytes(cw_b_m, seed=0x534D2026 ^ ci_m), dtype=np.uint8)

    res_layout = {
        "prof_id": prof.id,
        "codec": codec,
        "band_specs": band_specs,
        "car_idxs": car_idxs,
        "alloc": alloc,
        "n_data": n_data,
        "lanes": lanes,
        "n_cws": n_cws,
        "n_syms": n_syms,
        "total_info_bits": n_cws * codec.k_info_cw,
        "perms": perms,
        "tail_vals": tail_vals,
        "has_cauchy_crc": (outer_info is not None),
        "cw_bytes": int(outer_info["cw_bytes"]) if outer_info is not None else 0,
        "is_data_cw": is_data_cw,
        "prbs_masks_all": prbs_masks_all,
    }
    if len(_PAS_PACKET_LAYOUT_CACHE) >= 16:
        _PAS_PACKET_LAYOUT_CACHE.pop(next(iter(_PAS_PACKET_LAYOUT_CACHE)))
    _PAS_PACKET_LAYOUT_CACHE[cache_key] = res_layout
    return res_layout


def _pas_encode_symbols(data_bits: np.ndarray, layout: dict) -> np.ndarray:
    """Encode padded info bitstream -> complex OFDM data grid (n_syms * lanes, n_data) with E|X|^2 = 1.0."""
    codec = layout["codec"]
    m_code: int = int(codec.m_code)
    n_cws: int = layout["n_cws"]
    n_syms: int = layout["n_syms"]
    lanes: int = layout["lanes"]
    n_data: int = layout["n_data"]
    alloc: list[int] = layout["alloc"]
    car_idxs: list[np.ndarray] = layout["car_idxs"]
    perms: list[np.ndarray] = layout["perms"]
    tail_vals: list[np.ndarray] = layout["tail_vals"]
    k_cw = codec.k_info_cw

    if getattr(codec, "pas_mode", "4m") in ("mlc", "mlc2"):
        cws_1d = codec.encode_cws_batch(data_bits[: n_cws * k_cw].reshape(n_cws, k_cw))
    else:
        cws_1d = np.empty((n_cws, m_code), dtype=np.float32)
        for ci in range(n_cws):
            cws_1d[ci] = codec.encode_cw(data_bits[ci * k_cw : (ci + 1) * k_cw])

    X_grid = np.empty((n_syms * lanes, n_data), dtype=np.complex128)
    inv_s2 = 1.0 / math.sqrt(2.0)
    off = 0
    for bi, ix in enumerate(car_idxs):
        nb = alloc[bi]
        need_n = n_cws * nb
        perm = perms[bi]
        pool = np.empty(len(perm), dtype=np.float32)
        pool[perm[:need_n]] = cws_1d[:, off : off + nb].reshape(-1)
        if len(tail_vals[bi]) > 0:
            pool[perm[need_n:]] = tail_vals[bi]
        blk = pool.reshape(n_syms * lanes, len(ix), 2)
        X_grid[:, ix] = (blk[:, :, 0].astype(np.float64) + 1j * blk[:, :, 1].astype(np.float64)) * inv_s2
        off += nb
    return X_grid


def _verify_cauchy_data_cw_crc(bits_cw: np.ndarray, ci: int, cw_bytes: int) -> bool:
    """Verify exact PRBS-descrambled CRC-32 of a Cauchy outer-coded data CW (returns True iff exact)."""
    if cw_bytes <= 4 or len(bits_cw) < cw_bytes * 8:
        return False
    raw_b = np.packbits(bits_cw[: cw_bytes * 8])
    mask = np.frombuffer(_prbs_bytes(cw_bytes, seed=0x534D2026 ^ ci), dtype=np.uint8)
    dec_b = (raw_b ^ mask).tobytes()
    (crc_rx,) = struct.unpack(">I", dec_b[-4:])
    return (zlib.crc32(dec_b[:-4]) & 0xFFFFFFFF) == crc_rx


def _true_peak_4x_dbfs(sig: np.ndarray) -> float:
    """Compute exact 4x-oversampled continuous-time true peak in dBFS (mono or stereo)."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.size == 0:
        return -240.0
    try:
        pk4 = float(_get_shannon_phy().true_peak_4x(arr))
    except Exception:
        up = signal.resample_poly(arr, 4, 1, axis=0)
        pk4 = float(np.max(np.abs(up)))
    return round(float(20.0 * math.log10(pk4 + 1e-12)), 2)


def _apply_mlc2_cf_outlier_erasure(
    cv_raw: np.ndarray,
    cv_s: np.ndarray,
    cnt: np.ndarray,
    c_cf: np.ndarray | float,
    cf_nv: np.ndarray,
    prior_spur: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect un-notched single-bin tonal spurs from unsmoothed CF coherence collapse
    and/or training H_est median-screened spikes, and elevate variance above Stage-2 RS
    ER_SIG_THRESH (sigma_qu = 0.28 >= 0.20) so Stage-2 RS activates v=4 erasure mode
    while remaining zero-op on clean AWGN channels."""
    n_car = len(cv_raw)
    if n_car >= 7:
        cv_med = signal.medfilt(cv_raw.astype(np.float64), kernel_size=7)
    elif n_car >= 5:
        cv_med = signal.medfilt(cv_raw.astype(np.float64), kernel_size=5)
    else:
        cv_med = cv_s
    cv_clip = np.clip(cv_med, 0.0, 1.0)
    var_z = np.maximum(0.5 * (1.0 + cv_clip ** 4) - cv_clip ** 2, 0.02)
    se_cv = np.sqrt(var_z / np.maximum(cnt.astype(np.float64), 1.0))
    z_drop = (cv_med - cv_raw) / np.maximum(se_cv, 1e-4)
    z_thr = np.where(cnt < 64, 6.0, 5.6)
    spur_m = (cnt >= 32) & (cv_med >= 0.12) & (cv_raw < 0.30 * cv_med) & (z_drop > z_thr)
    if prior_spur is not None and len(prior_spur) == n_car:
        spur_m = spur_m | prior_spur
    if np.any(spur_m):
        # c_cf = 2*d_scale^2/pi^2 => (0.28 * 8 * d_scale)^2 = 5.0176 * (pi^2 / 2) * c_cf = 24.76 * c_cf
        er_floor = 24.76 * np.asarray(c_cf, dtype=np.float64)
        cf_out = np.where(spur_m, np.maximum(cf_nv, er_floor), cf_nv)
        return cf_out, spur_m
    return cf_nv, spur_m


def _compute_pas_cf_noise_floor(
    eq_grid: np.ndarray,
    nvar_grid: np.ndarray,
    layout: dict,
    outlier_bins_out: Optional[list[int]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """FL1 memory-lean (< 1.5 MB scratch) blind PAS characteristic-function noise floor.
    Returns (cf_nv_all[lanes, n_data] float32, row_sc_all[n_bands, n_syms * lanes] float32)
    matching inline CF calibration while avoiding multi-MB intermediate copies on 5 MB packets.
    On v2.2 (mlc2), preserves unsmoothed single-bin tonal spur variance when cf_raw > 3.5 * cf_smooth
    (cnt >= 16) so Stage-2 RS receives exact outlier erasure flags without smearing neighbors."""
    codec = layout["codec"]
    n_cws: int = layout["n_cws"]
    n_syms: int = layout["n_syms"]
    lanes: int = layout["lanes"]
    n_data: int = layout["n_data"]
    alloc: list[int] = layout["alloc"]
    car_idxs: list[np.ndarray] = layout["car_idxs"]
    perms: list[np.ndarray] = layout["perms"]
    n_bands = len(car_idxs)
    is_mlc2 = (getattr(codec, "pas_mode", "4m") == "mlc2")
    n_outlier_bins = 0

    cf_nv_all = np.zeros((lanes, n_data), dtype=np.float32)
    row_sc_all = np.ones((n_bands, n_syms * lanes), dtype=np.float32)
    if n_syms < 6 or not hasattr(codec, "bands"):
        return cf_nv_all, row_sc_all

    s2 = math.sqrt(2.0)
    kern5 = np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float64)
    for bi, ix in enumerate(car_idxs):
        if bi >= len(codec.bands):
            continue
        ds_b = float(codec.bands[bi]["d_scale"])
        if ds_b <= 0.0:
            continue
        n_car = len(ix)
        k_cf = math.pi / ds_b
        c_cf = 2.0 * ds_b * ds_b / (math.pi * math.pi)
        need_n = n_cws * alloc[bi]
        tail_p = perms[bi][need_n:]
        tail_by_row: dict[int, list[tuple[int, int]]] = {}
        if len(tail_p) > 0:
            t_ri = tail_p & 1
            t_q = tail_p >> 1
            t_rows = t_q // n_car
            t_cols = t_q - t_rows * n_car
            for r_v, c_v, ri_v in zip(t_rows.tolist(), t_cols.tolist(), t_ri.tolist()):
                tail_by_row.setdefault(r_v, []).append((c_v, ri_v))

        for l_i in range(lanes):
            row_med = np.empty(n_syms, dtype=np.float32)
            for s0 in range(0, n_syms, 64):
                s1 = min(n_syms, s0 + 64)
                rows_m = np.arange(s0, s1, dtype=np.int64) * lanes + l_i
                row_med[s0:s1] = (np.median(nvar_grid[rows_m][:, ix], axis=1) * 1.05).astype(np.float32)
            rm_all = max(float(np.median(row_med)), 1e-8)
            clean_syms = np.flatnonzero((row_med < 0.05) & (row_med <= max(3.0 * rm_all, 1e-6)))
            if len(clean_syms) < 6:
                continue
            cnt = np.zeros(n_car, dtype=np.int64)
            cos_sum = np.zeros(n_car, dtype=np.float64)
            for k0 in range(0, len(clean_syms), 32):
                rows_c = clean_syms[k0 : k0 + 32] * lanes + l_i
                eq_sl = eq_grid[rows_c][:, ix]
                yr = (eq_sl.real * s2).astype(np.float32).astype(np.float64)
                yi = (eq_sl.imag * s2).astype(np.float32).astype(np.float64)
                mr = np.ones(yr.shape, dtype=bool)
                mi = np.ones(yi.shape, dtype=bool)
                if tail_by_row:
                    for j_r, r_abs in enumerate(rows_c.tolist()):
                        t_list = tail_by_row.get(r_abs)
                        if t_list is not None:
                            for c_v, ri_v in t_list:
                                if ri_v == 0:
                                    mr[j_r, c_v] = False
                                else:
                                    mi[j_r, c_v] = False
                cnt += np.sum(mr, axis=0) + np.sum(mi, axis=0)
                cos_sum += np.sum(np.where(mr, -np.cos(k_cf * yr), 0.0), axis=0)
                cos_sum += np.sum(np.where(mi, -np.cos(k_cf * yi), 0.0), axis=0)
            cv = np.where(cnt > 0, cos_sum / np.maximum(cnt, 1), 1.0)
            if n_car >= 5:
                cv_s = np.convolve(np.pad(cv, 2, mode="edge"), kern5, mode="valid")[:n_car]
            else:
                cv_s = cv
            cf_nv = -c_cf * np.log(np.clip(cv_s, 0.10, 0.999999))
            if is_mlc2:
                h_sp = layout.get("mlc2_spur_mask")
                prior_sp = h_sp[l_i, ix] if (h_sp is not None and l_i < h_sp.shape[0]) else None
                cf_nv, spur_m = _apply_mlc2_cf_outlier_erasure(cv, cv_s, cnt, c_cf, cf_nv, prior_spur=prior_sp)
                if np.any(spur_m):
                    n_outlier_bins += int(np.sum(spur_m))
            base_r = max(float(np.median(row_med[clean_syms])), 1e-8)
            row_sc = np.maximum(1.0, row_med / base_r)
            cf_nv_all[l_i, ix] = cf_nv.astype(np.float32)
            row_sc_all[bi, l_i::lanes] = row_sc.astype(np.float32)
    if outlier_bins_out is not None:
        outlier_bins_out.clear()
        outlier_bins_out.append(n_outlier_bins)
    return cf_nv_all, row_sc_all


def _gather_pas_cw_chunk(
    eq_grid: np.ndarray,
    nvar_grid: Optional[np.ndarray],
    layout: dict,
    cw_start: int,
    cw_end: int,
    y_out: np.ndarray,
    s2_out: Optional[np.ndarray] = None,
    cf_nv_all: Optional[np.ndarray] = None,
    row_sc_all: Optional[np.ndarray] = None,
) -> None:
    """Gather CWs [cw_start : cw_end) into preallocated float32 buffers y_out (and optional s2_out)."""
    n_chunk = cw_end - cw_start
    if n_chunk <= 0:
        return
    lanes: int = layout["lanes"]
    alloc: list[int] = layout["alloc"]
    car_idxs: list[np.ndarray] = layout["car_idxs"]
    perms: list[np.ndarray] = layout["perms"]
    s2 = math.sqrt(2.0)
    off = 0
    for bi, ix in enumerate(car_idxs):
        nb = alloc[bi]
        n_car = len(ix)
        p_c = perms[bi][cw_start * nb : cw_end * nb]
        ri = p_c & 1
        q = p_c >> 1
        rows = q // n_car
        cols = ix[q - rows * n_car]
        eq_v = eq_grid[rows, cols]
        y_v = (np.where(ri == 0, eq_v.real, eq_v.imag) * s2).astype(np.float32)
        y_out[:n_chunk, off : off + nb] = y_v.reshape(n_chunk, nb)
        if s2_out is not None and nvar_grid is not None:
            nv_v = (nvar_grid[rows, cols] * 1.05).astype(np.float32)
            if cf_nv_all is not None and row_sc_all is not None:
                fl_v = cf_nv_all[rows % lanes, cols] * row_sc_all[bi, rows]
                np.maximum(nv_v, fl_v, out=nv_v)
            s2_out[:n_chunk, off : off + nb] = nv_v.reshape(n_chunk, nb)
        off += nb


def _reconstruct_mlc_xhat(
    eq_grid: np.ndarray,
    layout: dict,
    bits_packed: np.ndarray,
    erased_cw: np.ndarray,
) -> np.ndarray:
    """Lazily reconstruct full complex128 X_hat (n_syms * lanes, n_data) ONLY on rare MLC rescue paths
    (when Pass-1 did not converge or achieve Cauchy recovery). Uses chunked C99 re-encode for verified
    CWs and C99 mlc_hard_slice for erased CWs — exact parity with full-batch x_hat_out."""
    codec = layout["codec"]
    m_code: int = int(codec.m_code)
    k_cw: int = int(codec.k_info_cw)
    n_cws: int = layout["n_cws"]
    n_syms: int = layout["n_syms"]
    lanes: int = layout["lanes"]
    n_data: int = layout["n_data"]
    alloc: list[int] = layout["alloc"]
    car_idxs: list[np.ndarray] = layout["car_idxs"]
    perms: list[np.ndarray] = layout["perms"]
    tail_vals: list[np.ndarray] = layout["tail_vals"]
    inv_s2 = 1.0 / math.sqrt(2.0)

    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    xhat_cws = np.empty((n_cws, m_code), dtype=np.float32)
    chunk_cws = 16
    y_tmp = np.empty((chunk_cws, m_code), dtype=np.float32)
    is_packed = (bits_packed.ndim == 2)
    is_cw_er = (erased_cw.ndim == 1 and len(erased_cw) == n_cws)

    for cw0 in range(0, n_cws, chunk_cws):
        cw1 = min(n_cws, cw0 + chunk_cws)
        nc = cw1 - cw0
        ok_idx: list[int] = []
        bad_idx: list[int] = []
        for ci in range(cw0, cw1):
            is_er = bool(erased_cw[ci]) if is_cw_er else bool(erased_cw[ci * k_cw])
            if is_er:
                bad_idx.append(ci)
            else:
                ok_idx.append(ci)
        if ok_idx:
            ub = np.empty((len(ok_idx), k_cw), dtype=np.uint8)
            for j, ci in enumerate(ok_idx):
                if is_packed:
                    ub[j] = np.unpackbits(bits_packed[ci])[:k_cw]
                else:
                    ub[j] = bits_packed[ci * k_cw : (ci + 1) * k_cw]
            xh_ok = codec.encode_cws_batch(ub)
            for j, ci in enumerate(ok_idx):
                xhat_cws[ci] = xh_ok[j]
        if bad_idx:
            _gather_pas_cw_chunk(eq_grid, None, layout, cw0, cw1, y_tmp)
            for ci in bad_idx:
                j_loc = ci - cw0
                codec.lib.mlc_hard_slice(
                    y_tmp[j_loc].ctypes.data_as(c_f32p),
                    codec.d_scale_vec.ctypes.data_as(c_f32p),
                    codec.band_id.ctypes.data_as(c_u8p),
                    codec.mid_bits_band.ctypes.data_as(c_u8p),
                    codec.max_bkt_band.ctypes.data_as(c_u8p),
                    m_code,
                    xhat_cws[ci].ctypes.data_as(c_f32p),
                )

    X_hat = np.empty((n_syms * lanes, n_data), dtype=np.complex128)
    off = 0
    for bi, ix in enumerate(car_idxs):
        nb = alloc[bi]
        need_n = n_cws * nb
        perm = perms[bi]
        pool = np.empty(len(perm), dtype=np.float32)
        pool[perm[:need_n]] = xhat_cws[:, off : off + nb].reshape(-1)
        if len(tail_vals[bi]) > 0:
            pool[perm[need_n:]] = tail_vals[bi]
        blk = pool.reshape(n_syms * lanes, len(ix), 2)
        X_hat[:, ix] = (blk[:, :, 0].astype(np.float64) + 1j * blk[:, :, 1].astype(np.float64)) * inv_s2
        off += nb
    return X_hat


def _pas_decode_symbols(
    eq_grid: np.ndarray,
    nvar_grid: np.ndarray,
    layout: dict,
    max_iter: int = 30,
    frozen_cws: Optional[dict[int, tuple]] = None,
    diag_out: Optional[dict] = None,
    need_xhat: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], int, float]:
    """Decode equalized PAS-4M/16M/64M/256M or v2.0 MLC-MSD grid via C99 pthread batch decoder ->
    (bits, rel, csi, erased_mask, X_hat, cw_ok, avg_iters).
    FL1 (pas-mlc): uses chunked C99 bit-packed CW byte contract ((n_cws, ceil(k/8)) uint8) +
    CW-granular metadata ((n_cws,) float32/bool) + optional lazy X_hat (need_xhat=False on Pass-1),
    reducing 5.00 MB _decode_grid peak allocation from ~760 MB to <= 15 MB.
    Implements strict verified-CW freezing: once a CW achieves syndrome==0, ccdm/ess_errs==0, and
    (when Cauchy CRC-32 is present) valid per-CW CRC-32, it is permanently frozen
    (skip_mask[cw]=1) and skipped on all subsequent passes (DD-CE, Pass-2/3, MF-Warp, NLC, Pass-1B)."""
    codec = layout["codec"]
    m_code: int = int(codec.m_code)
    n_cws: int = layout["n_cws"]
    n_syms: int = layout["n_syms"]
    lanes: int = layout["lanes"]
    n_data: int = layout["n_data"]
    alloc: list[int] = layout["alloc"]
    car_idxs: list[np.ndarray] = layout["car_idxs"]
    perms: list[np.ndarray] = layout["perms"]
    tail_vals: list[np.ndarray] = layout["tail_vals"]
    has_cauchy_crc: bool = bool(layout.get("has_cauchy_crc", False))
    cw_bytes: int = int(layout.get("cw_bytes", 0))
    is_data_cw: Optional[np.ndarray] = layout.get("is_data_cw")
    k_cw = codec.k_info_cw
    pas_mode_c = getattr(codec, "pas_mode", "4m")
    is_mlc = pas_mode_c in ("mlc", "mlc2")
    is_v1_sp = pas_mode_c in ("64m", "256m", "mlc", "mlc2")

    s2 = math.sqrt(2.0)
    inv_s2 = 1.0 / s2

    if is_mlc:
        cw_bytes_packed = (k_cw + 7) // 8
        cf_out_bins: list[int] = [0]
        cf_nv_all, row_sc_all = _compute_pas_cf_noise_floor(eq_grid, nvar_grid, layout, outlier_bins_out=cf_out_bins)

        bits_out = np.zeros((n_cws, cw_bytes_packed), dtype=np.uint8)
        rel_out = np.zeros(n_cws, dtype=np.float32)
        csi_out = np.zeros(n_cws, dtype=np.float32)
        erased_out = np.zeros(n_cws, dtype=bool)
        xhat_cws: Optional[np.ndarray] = np.empty((n_cws, m_code), dtype=np.float32) if need_xhat else None

        skip_mask = np.zeros(n_cws, dtype=np.uint8)
        if frozen_cws is not None and len(frozen_cws) > 0:
            for ci in range(n_cws):
                entry = frozen_cws.get(ci)
                if entry is not None and len(entry) >= 5 and bool(entry[4]):
                    skip_mask[ci] = 1

        chunk_sz = min(24, max(1, n_cws))
        y_chunk = np.empty((chunk_sz, m_code), dtype=np.float32)
        s2_chunk = np.empty((chunk_sz, m_code), dtype=np.float32)
        rs_s2_chunk = np.zeros(chunk_sz, dtype=np.int32)
        s2_er_chunk = np.zeros(chunk_sz, dtype=np.int32)
        crc_mask_chunk = np.ones(chunk_sz, dtype=np.uint8) if has_cauchy_crc else None
        prbs_all: Optional[np.ndarray] = layout.get("prbs_masks_all") if has_cauchy_crc else None

        cw_ok = 0
        iter_sum = 0
        chase1_salvaged = 0
        chase1_band_hist: list[int] = [0] * int(codec.n_bands)
        rs_s2_fixes_tot = 0
        s2_erased_syms_tot = 0
        need_reencode_frz: list[int] = []

        for cw0 in range(0, n_cws, chunk_sz):
            cw1 = min(n_cws, cw0 + chunk_sz)
            nc = cw1 - cw0
            sm_c = skip_mask[cw0:cw1]
            st0_c = st1_c = ess_c = rel_c = co_c = ch1_c = ch1_b_c = None
            rs_s2_chunk[:nc] = 0
            s2_er_chunk[:nc] = 0
            if int(np.sum(sm_c == 0)) > 0:
                _gather_pas_cw_chunk(eq_grid, nvar_grid, layout, cw0, cw1, y_chunk, s2_chunk, cf_nv_all, row_sc_all)
                _, _, st0_c, st1_c, ess_c, rel_c, co_c, ch1_c, ch1_b_c, _ = codec.decode_cws_packed_batch_diag(
                    y_chunk[:nc], s2_chunk[:nc],
                    skip_mask=sm_c,
                    max_iter_l0=max(100, int(max_iter)), damp_l0=0.90,
                    max_iter_l1=80, damp_l1=0.85,
                    crc_mode=(1 if has_cauchy_crc else 0),
                    crc_check_mask=(crc_mask_chunk[:nc] if crc_mask_chunk is not None else None),
                    prbs_masks_all=(prbs_all[cw0:cw1] if prbs_all is not None else None),
                    need_xhat=need_xhat,
                    info_bytes_out=bits_out[cw0:cw1],
                    x_hat_out=(xhat_cws[cw0:cw1] if xhat_cws is not None else None),
                    rs_s2_fixes_out=rs_s2_chunk[:nc],
                    s2_erased_syms_out=s2_er_chunk[:nc],
                )

            for j_loc in range(nc):
                ci = cw0 + j_loc
                if skip_mask[ci] != 0 and frozen_cws is not None:
                    entry = frozen_cws[ci]
                    b_frz = entry[0]
                    st = int(entry[1])
                    if b_frz.ndim == 1 and len(b_frz) == cw_bytes_packed:
                        bits_out[ci] = b_frz
                    else:
                        bits_out[ci] = np.packbits(b_frz[:k_cw])
                    if xhat_cws is not None:
                        if entry[2] is not None:
                            xhat_cws[ci] = entry[2]
                        else:
                            need_reencode_frz.append(ci)
                    if len(entry) >= 6 and int(entry[5]) > 0:
                        chase1_salvaged += 1
                    if len(entry) >= 7 and entry[6]:
                        for bi_s in entry[6]:
                            if 0 <= bi_s < len(chase1_band_hist):
                                chase1_band_hist[bi_s] += 1
                    if len(entry) >= 8:
                        rs_s2_fixes_tot += int(entry[7])
                    cw_ok += 1
                    iter_sum += st
                    q = 10.0 + 10.0 / float(max(st, 1))
                    rel_out[ci] = q
                    csi_out[ci] = q
                else:
                    assert st0_c is not None and st1_c is not None and ess_c is not None
                    assert rel_c is not None and co_c is not None and ch1_c is not None and ch1_b_c is not None
                    st0 = int(st0_c[j_loc])
                    st1 = int(st1_c[j_loc])
                    ce = int(ess_c[j_loc])
                    co_val = int(co_c[j_loc])
                    cm_val = int(ch1_c[j_loc])
                    rs2_val = int(rs_s2_chunk[j_loc])
                    s2_erased_syms_tot += int(s2_er_chunk[j_loc])
                    st = (st0 + st1) if (st0 > 0 and st1 > 0) else max(st0, 0)
                    cw_valid = (
                        st0 > 0 and st1 > 0 and ce == 0
                        and (co_val == 1 if has_cauchy_crc else (co_val in (1, 2)))
                    )
                    if cw_valid:
                        rs_s2_fixes_tot += rs2_val
                        salv_bands: tuple[int, ...] = ()
                        if cm_val > 0:
                            chase1_salvaged += 1
                            s_list: list[int] = []
                            for bi_raw in (int(ch1_b_c[j_loc, 0]), int(ch1_b_c[j_loc, 1])):
                                if 0 <= bi_raw < len(chase1_band_hist):
                                    chase1_band_hist[bi_raw] += 1
                                    s_list.append(bi_raw)
                            salv_bands = tuple(s_list)
                        if frozen_cws is not None and has_cauchy_crc and co_val == 1:
                            b_ro = bits_out[ci].view()
                            b_ro.setflags(write=False)
                            frozen_cws[ci] = (b_ro, st, None, 0.0, True, cm_val, salv_bands, rs2_val)
                        cw_ok += 1
                        iter_sum += st
                        q = float(rel_c[j_loc]) if float(rel_c[j_loc]) > 0.0 else (10.0 + 10.0 / float(max(st, 1)))
                        rel_out[ci] = q
                        csi_out[ci] = q
                    else:
                        rel_out[ci] = 0.0
                        csi_out[ci] = 0.0
                        erased_out[ci] = True

        bits_out.setflags(write=False)
        if diag_out is not None:
            diag_out["chase1_salvaged"] = chase1_salvaged
            diag_out["chase1_band_hist"] = chase1_band_hist
            diag_out["rs_s2_fixes"] = rs_s2_fixes_tot
            diag_out["s2_erased_syms"] = s2_erased_syms_tot
            diag_out["s2_erased_bins"] = int(cf_out_bins[0]) if cf_out_bins else 0

        X_hat_mlc: Optional[np.ndarray] = None
        if need_xhat and xhat_cws is not None:
            if need_reencode_frz:
                for k0 in range(0, len(need_reencode_frz), chunk_sz):
                    sub_ids = need_reencode_frz[k0 : k0 + chunk_sz]
                    ub = np.empty((len(sub_ids), k_cw), dtype=np.uint8)
                    for j_u, ci_u in enumerate(sub_ids):
                        ub[j_u] = np.unpackbits(bits_out[ci_u])[:k_cw]
                    xh_enc = codec.encode_cws_batch(ub)
                    for j_u, ci_u in enumerate(sub_ids):
                        xhat_cws[ci_u] = xh_enc[j_u]
            X_hat_mlc = np.empty((n_syms * lanes, n_data), dtype=np.complex128)
            off = 0
            for bi, ix in enumerate(car_idxs):
                nb = alloc[bi]
                need_n = n_cws * nb
                perm = perms[bi]
                pool = np.empty(len(perm), dtype=np.float32)
                pool[perm[:need_n]] = xhat_cws[:, off : off + nb].reshape(-1)
                if len(tail_vals[bi]) > 0:
                    pool[perm[need_n:]] = tail_vals[bi]
                blk = pool.reshape(n_syms * lanes, len(ix), 2)
                X_hat_mlc[:, ix] = (blk[:, :, 0].astype(np.float64) + 1j * blk[:, :, 1].astype(np.float64)) * inv_s2
                off += nb

        avg_it = float(iter_sum) / max(cw_ok, 1)
        return bits_out, rel_out, csi_out, erased_out, X_hat_mlc, cw_ok, avg_it

    y_cws = np.empty((n_cws, m_code), dtype=np.float32)
    s2_cws = np.empty((n_cws, m_code), dtype=np.float32)

    # Exact algebra: X_c = (x_re + j x_im)/sqrt(2), E[x_re^2]=1, E[|n_c|^2]=nvar_grid =>
    # scaling eq_grid by sqrt(2) gives y_1d with E[x_1d^2]=1 and exact 1D variance = 0.5*nvar_grid*2 = nvar_grid!
    # Upward-only spike-guarded nvar_grid is already calibrated (+0.3..0.7 dB), so a tiny 1.05x cushion suffices.
    off = 0
    for bi, ix in enumerate(car_idxs):
        nb = alloc[bi]
        need_n = n_cws * nb
        perm = perms[bi]
        eq_b = eq_grid[:, ix]
        y_blk = np.empty((n_syms * lanes, len(ix), 2), dtype=np.float32)
        y_blk[:, :, 0] = (eq_b.real * s2).astype(np.float32)
        y_blk[:, :, 1] = (eq_b.imag * s2).astype(np.float32)
        nv_b = (nvar_grid[:, ix] * 1.05).astype(np.float32)
        if is_v1_sp and n_syms >= 6 and hasattr(codec, "bands") and bi < len(codec.bands):
            # Blind PAS characteristic-function noise floor: every 1D PAM point is +-(2u+1)*d_scale, so
            # E[-cos(pi*y/d_scale)] = exp(-pi^2*sigma^2/(2*d_scale^2)) with ZERO decision-directed truncation!
            # Resolves sharp 14-26 dB TEQ band-edge noise floors across sparse pilot gaps!
            ds_b = float(codec.bands[bi]["d_scale"])
            if ds_b > 0.0:
                k_cf = math.pi / ds_b
                c_cf = 2.0 * ds_b * ds_b / (math.pi * math.pi)
                pam_mask_flat = np.zeros(len(perm), dtype=bool)
                pam_mask_flat[perm[:need_n]] = True
                pam_mask_blk = pam_mask_flat.reshape(n_syms * lanes, len(ix), 2)
                kern5 = np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float64)
                for l_i in range(lanes):
                    y_l = y_blk[l_i::lanes].astype(np.float64)
                    m_l = pam_mask_blk[l_i::lanes]
                    nv_l = nv_b[l_i::lanes]
                    row_med = np.median(nv_l, axis=1)
                    rm_all = max(float(np.median(row_med)), 1e-8)
                    clean = (row_med < 0.05) & (row_med <= max(3.0 * rm_all, 1e-6))
                    if int(np.sum(clean)) >= 6:
                        w_m = m_l[clean]
                        cnt = np.sum(w_m, axis=(0, 2))
                        cos_sum = np.sum(np.where(w_m, -np.cos(k_cf * y_l[clean]), 0.0), axis=(0, 2))
                        cv = np.where(cnt > 0, cos_sum / np.maximum(cnt, 1), 1.0)
                        if len(ix) >= 5:
                            cv_s = np.convolve(np.pad(cv, 2, mode="edge"), kern5, mode="valid")[: len(ix)]
                        else:
                            cv_s = cv
                        cf_nv = -c_cf * np.log(np.clip(cv_s, 0.10, 0.999999))
                        base_r = max(float(np.median(row_med[clean])), 1e-8)
                        row_sc = np.maximum(1.0, row_med / base_r)
                        nv_b[l_i::lanes] = np.maximum(nv_l, (cf_nv[None, :] * row_sc[:, None]).astype(np.float32))
        s2_blk = np.repeat(nv_b[:, :, None], 2, axis=2)
        y_cws[:, off : off + nb] = y_blk.reshape(-1)[perm[:need_n]].reshape(n_cws, nb)
        s2_cws[:, off : off + nb] = s2_blk.reshape(-1)[perm[:need_n]].reshape(n_cws, nb)
        off += nb

    bits_out = np.empty(n_cws * k_cw, dtype=np.uint8)
    rel_out = np.empty(n_cws * k_cw, dtype=np.float64)
    csi_out = np.empty(n_cws * k_cw, dtype=np.float64)
    erased_out = np.zeros(n_cws * k_cw, dtype=bool)
    xhat_cws = np.empty((n_cws, m_code), dtype=np.float32)

    skip_mask = np.zeros(n_cws, dtype=np.uint8)
    if frozen_cws is not None and len(frozen_cws) > 0:
        for ci in range(n_cws):
            entry = frozen_cws.get(ci)
            if entry is None:
                continue
            if len(entry) >= 5:
                xh_f, mse_base, crc_ver = entry[2], entry[3], bool(entry[4])
            else:
                xh_f, mse_base, crc_ver = entry[2], entry[3], False
            if crc_ver:
                skip_mask[ci] = 1
            else:
                mse_cur = float(np.mean((y_cws[ci] - xh_f) ** 2))
                if mse_cur <= max(3.0 * mse_base, 1e-4):
                    skip_mask[ci] = 1
                else:
                    del frozen_cws[ci]

    out_b = None
    st_b = None
    st1_b = None
    ce_b = None
    xh_b = None
    pc_b = None
    cm_b = None
    co_b = None
    chase_pair_b = None
    if int(np.sum(skip_mask == 0)) > 0:
        if is_mlc:
            # Every MLC CW (data AND parity) carries its own 4-byte CRC-32 so C99 runs
            # exact CRC-32 + in-thread Chase-1 on all CWs and never accepts a Stage-2 slip!
            crc_mask_u8 = np.ones(n_cws, dtype=np.uint8) if has_cauchy_crc else None
            out_b, xh_b, st_b, st1_b, ce_b, cm_b, co_b, _, chase_pair_b = codec.decode_cws_full_batch_diag(
                y_cws, s2_cws, skip_mask=skip_mask,
                max_iter_l0=max(100, int(max_iter)), damp_l0=0.90,
                max_iter_l1=80, damp_l1=0.85,
                crc_mode=(1 if has_cauchy_crc else 0),
                crc_check_mask=crc_mask_u8,
                prbs_masks_all=layout.get("prbs_masks_all") if has_cauchy_crc else None,
            )
        elif is_v1_sp:
            if frozen_cws is not None:
                out_b, st_b, ce_b, xh_b, pc_b = codec.decode_cws_batch(
                    y_cws, s2_cws, skip_mask=skip_mask, max_iter=max_iter,
                    use_sp=True, exact_logmap=True, bicm_passes=2, return_post_conf=True,
                )
            else:
                out_b, st_b, ce_b, xh_b = codec.decode_cws_batch(
                    y_cws, s2_cws, skip_mask=skip_mask, max_iter=max_iter,
                    use_sp=True, exact_logmap=True, bicm_passes=2,
                )
        else:
            if frozen_cws is not None:
                out_b, st_b, ce_b, xh_b, pc_b = codec.decode_cws_batch(
                    y_cws, s2_cws, skip_mask=skip_mask, max_iter=max_iter, alpha=0.75, return_post_conf=True,
                )
            else:
                out_b, st_b, ce_b, xh_b = codec.decode_cws_batch(
                    y_cws, s2_cws, skip_mask=skip_mask, max_iter=max_iter, alpha=0.75,
                )

    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    cw_ok = 0
    iter_sum = 0
    chase1_salvaged = 0
    chase1_band_hist: Optional[list[int]] = [0] * int(codec.n_bands) if is_mlc else None
    mlc_band_id = codec.band_id if is_mlc else None
    for ci in range(n_cws):
        if skip_mask[ci] != 0 and frozen_cws is not None:
            entry = frozen_cws[ci]
            b_cw, st, xh_cw = entry[0], int(entry[1]), entry[2]
            if len(entry) >= 6 and int(entry[5]) > 0:
                chase1_salvaged += 1
            if chase1_band_hist is not None and len(entry) >= 7 and entry[6]:
                for bi_s in entry[6]:
                    if 0 <= bi_s < len(chase1_band_hist):
                        chase1_band_hist[bi_s] += 1
            cw_valid = True
        elif is_mlc:
            assert out_b is not None and st_b is not None and st1_b is not None
            assert ce_b is not None and xh_b is not None and cm_b is not None and co_b is not None
            b_cw = out_b[ci]
            st0 = int(st_b[ci])
            st1 = int(st1_b[ci])
            ce = int(ce_b[ci])
            cm_val = int(cm_b[ci])
            co_val = int(co_b[ci])
            xh_cw = xh_b[ci]
            st = (st0 + st1) if (st0 > 0 and st1 > 0) else max(st0, 0)
            cw_valid = (st0 > 0 and st1 > 0 and ce == 0 and (co_val == 1 if has_cauchy_crc else True))
            if cw_valid:
                salv_bands: tuple[int, ...] = ()
                if cm_val > 0:
                    chase1_salvaged += 1
                    if chase_pair_b is not None and mlc_band_id is not None and chase1_band_hist is not None:
                        s_list = []
                        for s_idx in (int(chase_pair_b[ci, 0]), int(chase_pair_b[ci, 1])):
                            if 0 <= s_idx < len(mlc_band_id):
                                bi_s = int(mlc_band_id[s_idx])
                                if 0 <= bi_s < len(chase1_band_hist):
                                    chase1_band_hist[bi_s] += 1
                                    s_list.append(bi_s)
                        salv_bands = tuple(s_list)
                if frozen_cws is not None:
                    # Strictly freeze CRC-32-verified MLC CWs ONLY (uncoded Stage-2 upper bits
                    # must never freeze an unverified CW!).
                    crc_ver = bool(has_cauchy_crc and co_val == 1)
                    if crc_ver:
                        mse_b = float(np.mean((y_cws[ci] - xh_cw) ** 2))
                        frozen_cws[ci] = (b_cw.copy(), st, xh_cw.copy(), mse_b, True, cm_val, salv_bands)
        else:
            assert out_b is not None and st_b is not None and ce_b is not None and xh_b is not None
            b_cw = out_b[ci]
            st = int(st_b[ci])
            ce = int(ce_b[ci])
            xh_cw = xh_b[ci]
            cw_valid = (st > 0 and ce == 0)
            if cw_valid:
                if has_cauchy_crc and is_data_cw is not None and bool(is_data_cw[ci]):
                    if _verify_cauchy_data_cw_crc(b_cw, ci, cw_bytes):
                        if frozen_cws is not None:
                            mse_b = float(np.mean((y_cws[ci] - xh_cw) ** 2))
                            frozen_cws[ci] = (b_cw.copy(), st, xh_cw.copy(), mse_b, True)
                    else:
                        # Caught undetected LDPC false convergence via per-CW CRC-32: mark erased & re-slice!
                        cw_valid = False
                        xh_sl = np.empty(m_code, dtype=np.float32)
                        codec.lib.pam_hard_slice_generic_lsb(
                            y_cws[ci].ctypes.data_as(c_f32p), codec.d_scale_vec.ctypes.data_as(c_f32p),
                            codec.band_id.ctypes.data_as(c_u8p), codec.log_prior_mat.ctypes.data_as(c_f32p),
                            codec.amp_bits, getattr(codec, "lsb_bits", 5), m_code, xh_sl.ctypes.data_as(c_f32p),
                        )
                        xh_cw = xh_sl
                elif frozen_cws is not None:
                    pc = float(pc_b[ci]) if pc_b is not None else 0.0
                    if pc > 4.0:
                        mse_b = float(np.mean((y_cws[ci] - xh_cw) ** 2))
                        frozen_cws[ci] = (b_cw.copy(), st, xh_cw.copy(), mse_b, False)

        sl = slice(ci * k_cw, (ci + 1) * k_cw)
        bits_out[sl] = b_cw
        xhat_cws[ci] = xh_cw
        if cw_valid:
            cw_ok += 1
            iter_sum += st
            q = 10.0 + 10.0 / float(max(st, 1))
            rel_out[sl] = q
            csi_out[sl] = q
        else:
            rel_out[sl] = 0.0
            csi_out[sl] = 0.0
            erased_out[sl] = True

    if diag_out is not None:
        diag_out["chase1_salvaged"] = chase1_salvaged
        if chase1_band_hist is not None:
            diag_out["chase1_band_hist"] = chase1_band_hist

    X_hat = np.empty((n_syms * lanes, n_data), dtype=np.complex128)
    off = 0
    for bi, ix in enumerate(car_idxs):
        nb = alloc[bi]
        need_n = n_cws * nb
        perm = perms[bi]
        pool = np.empty(len(perm), dtype=np.float32)
        pool[perm[:need_n]] = xhat_cws[:, off : off + nb].reshape(-1)
        if len(tail_vals[bi]) > 0:
            pool[perm[need_n:]] = tail_vals[bi]
        blk = pool.reshape(n_syms * lanes, len(ix), 2)
        X_hat[:, ix] = (blk[:, :, 0].astype(np.float64) + 1j * blk[:, :, 1].astype(np.float64)) * inv_s2
        off += nb

    avg_it = float(iter_sum) / max(cw_ok, 1)
    return bits_out, rel_out, csi_out, erased_out, X_hat, cw_ok, avg_it


# =============================================================================
# 5. OFDM Symbol Synthesis (with Constellation-Aware PAPR Control)
# =============================================================================

_MLC_SLM_W8 = np.array(
    [
        [ 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0],
        [ 1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0],
        [ 1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0],
        [ 1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0],
        [ 1.0,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0, -1.0],
        [ 1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0,  1.0],
        [ 1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0],
        [ 1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0],
    ],
    dtype=np.float64,
)
_MLC_SLM_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def _mlc_slm_tables(prof: ModemProfile) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return (W8 [8x8 Walsh pilot signs], data_masks [8 x n_data QPSK]) for v2.0/v2.2 pas-mlc M=8 SLM."""
    if not prof.is_mlc:
        return None
    n_pil = len(prof.pilot_bins)
    if n_pil != 8:
        return None
    n_data = len(prof.data_bins)
    key = (prof.id, prof.n_fft, n_data, n_pil)
    hit = _MLC_SLM_CACHE.get(key)
    if hit is not None:
        return hit
    rng_m = np.random.default_rng(0x51A02026 ^ (prof.id << 8) ^ prof.n_fft ^ (n_data << 16))
    qpsk = np.array([1.0, -1.0, 1j, -1j], dtype=np.complex128)
    masks = np.ones((8, n_data), dtype=np.complex128)
    masks[1:] = qpsk[rng_m.integers(0, 4, size=(7, n_data))]
    _MLC_SLM_CACHE[key] = (_MLC_SLM_W8, masks)
    return _MLC_SLM_CACHE[key]


def _detect_slm_idx(
    p_raw: np.ndarray,
    w_p: np.ndarray,
    k_pil: np.ndarray,
    pred_tau: float,
    scale_k: float,
    W8: np.ndarray,
) -> int:
    """Detect M=8 Pilot-Walsh SLM index invariant to arbitrary complex gain/phase (64 flops/sym)."""
    p0 = p_raw * np.exp(-1j * scale_k * pred_tau * k_pil)
    wp0 = w_p * p0
    scores = np.abs(W8 @ wp0)
    best_m = int(np.argmax(scores))
    best_s = float(scores[best_m])
    norm_s = float(np.sum(np.abs(wp0)) + 1e-18)
    if best_s < 0.72 * norm_s:
        for dt_c in (-0.6, -0.3, 0.3, 0.6):
            pc = p_raw * np.exp(-1j * scale_k * (pred_tau + dt_c) * k_pil)
            sc = np.abs(W8 @ (w_p * pc))
            mc = int(np.argmax(sc))
            if float(sc[mc]) > best_s:
                best_s = float(sc[mc])
                best_m = mc
    return best_m


_SLM_X8_TLS = threading.local()


def _get_slm_x8_scratch(n_fft: int) -> np.ndarray:
    """Thread-local reusable (8, n_fft//2+1) complex128 buffer for zero-alloc Pilot-Walsh SLM."""
    cache = getattr(_SLM_X8_TLS, "bufs", None)
    if cache is None:
        cache = {}
        _SLM_X8_TLS.bufs = cache
    buf = cache.get(n_fft)
    if buf is None:
        buf = np.zeros((8, n_fft // 2 + 1), dtype=np.complex128)
        cache[n_fft] = buf
    else:
        buf.fill(0.0)
    return buf


def _select_mlc_slm_freq(
    freq_base: np.ndarray,
    active_bins: np.ndarray,
    pilot_local: np.ndarray,
    data_local: np.ndarray,
    W8: np.ndarray,
    data_masks: np.ndarray,
    n_fft: int,
) -> np.ndarray:
    """Pick the M=8 Pilot-Walsh SLM candidate with minimum exact 4x periodic peak (returns scrambled freq_base)."""
    X8 = _get_slm_x8_scratch(n_fft)
    pil_abs = active_bins[pilot_local]
    dat_abs = active_bins[data_local]
    X8[:, pil_abs] = freq_base[pilot_local][None, :] * W8
    X8[:, dat_abs] = freq_base[data_local][None, :] * data_masks
    cands_4x = np.fft.irfft(X8, n=n_fft * 4, axis=1)
    best_idx = int(np.argmin(np.max(np.abs(cands_4x), axis=1)))
    if best_idx == 0:
        return freq_base
    out = np.zeros_like(freq_base)
    out[pilot_local] = freq_base[pilot_local] * W8[best_idx]
    out[data_local] = freq_base[data_local] * data_masks[best_idx]
    return out


def _make_mlc_slm_symbol(
    freq_base: np.ndarray,
    active_bins: np.ndarray,
    pilot_local: np.ndarray,
    data_local: np.ndarray,
    W8: np.ndarray,
    data_masks: np.ndarray,
    n_cp: int,
    n_fft: int,
) -> np.ndarray:
    """M=8 Zero-Overhead Pilot-Walsh SLM symbol generator (exact Parseval RMS=0.20, exact 0 notch):
    evaluates exact 4x-oversampled periodic peak across ALL 8 orthogonal phase-scramble candidates in
    one batched 4x zero-padded irfft and slices cands_4x[best_idx, ::4] directly (zero redundant 9th irfft!)."""
    X8 = _get_slm_x8_scratch(n_fft)
    pil_abs = active_bins[pilot_local]
    dat_abs = active_bins[data_local]
    X8[:, pil_abs] = freq_base[pilot_local][None, :] * W8
    X8[:, dat_abs] = freq_base[data_local][None, :] * data_masks
    cands_4x = np.fft.irfft(X8, n=n_fft * 4, axis=1)
    best_idx = int(np.argmin(np.max(np.abs(cands_4x), axis=1)))
    xc = cands_4x[best_idx, ::4]
    rms = float(np.sqrt(np.mean(xc * xc)) + 1e-12)
    xc_n = xc * (0.20 / rms)
    return np.concatenate([xc_n[-n_cp:], xc_n])


def _make_ofdm_time_symbol(
    freq_bins: np.ndarray,
    active_bins: np.ndarray,
    n_cp: Optional[int] = None,
    papr_iters: int = 4,
    clip_ratio: float = 2.15,
    n_fft: Optional[int] = None,
) -> np.ndarray:
    if n_cp is None:
        n_cp = DEFAULT_N_CP
    if n_fft is None:
        n_fft = N_FFT
    X = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
    X[active_bins] = freq_bins
    x = np.fft.irfft(X, n=n_fft)

    if papr_iters > 0:
        mask = np.zeros(n_fft // 2 + 1, dtype=bool)
        mask[active_bins] = True
        for _ in range(papr_iters):
            rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
            lim = clip_ratio * rms
            clipped = np.clip(x, -lim, lim)
            Xc = np.fft.rfft(clipped, n=n_fft)
            Xc[~mask] = 0.0
            x = np.fft.irfft(Xc, n=n_fft)

    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    x = x * (0.20 / rms)
    return np.concatenate([x[-n_cp:], x])


# =============================================================================
# 6. Interleaving + Soft-Guided RS Errors-and-Erasures Framing
# =============================================================================

BLOCK_CRC_BYTES = 4


def _rs_layout(orig_payload_len: int, nsym: int) -> tuple[int, list[int], list[int]]:
    k_data_max = 255 - nsym - BLOCK_CRC_BYTES
    n_blocks = max(1, math.ceil(orig_payload_len / k_data_max))
    base_k = orig_payload_len // n_blocks
    rem = orig_payload_len % n_blocks
    data_lens = [base_k + (1 if i < rem else 0) for i in range(n_blocks)]
    cw_lens = [dk + BLOCK_CRC_BYTES + nsym for dk in data_lens]
    return n_blocks, data_lens, cw_lens


def _rs_interleave_perm(block_lens: list[int], strided: bool) -> np.ndarray:
    """Byte interleaver permutation:
    - strided=False (legacy v0.1-v0.6.4): deterministic PRBS permutation across all RS blocks.
    - strided=True  (v0.7 PAS-LDPC): exact zero-variance round-robin stride across all RS blocks, guaranteeing
      any contiguous block of failed LDPC codewords puts <= ceil(255 * dead_cws / n_cws) erasures in EVERY block!"""
    n_tot = sum(block_lens)
    if not strided:
        return np.random.default_rng(0x534D7777 ^ n_tot).permutation(n_tot)
    offsets = np.cumsum([0] + block_lens[:-1])
    max_b = max(block_lens)
    out = np.empty(n_tot, dtype=np.int64)
    p = 0
    for col in range(max_b):
        for bi, bl in enumerate(block_lens):
            if col < bl:
                out[p] = offsets[bi] + col
                p += 1
    return out


def rs_encode_stream(payload: bytes, nsym: int, strided: bool = False) -> tuple[bytes, int]:
    rs = get_rs(nsym)
    n_blocks, data_lens, block_lens = _rs_layout(len(payload), nsym)
    blocks: list[bytes] = []
    pos = 0
    for dk in data_lens:
        chunk = payload[pos : pos + dk]
        crc = struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
        blocks.append(rs.encode_block(chunk + crc))
        pos += dk

    flat = b"".join(blocks)
    n_tot = len(flat)
    perm = _rs_interleave_perm(block_lens, strided=strided)
    arr = np.frombuffer(flat, dtype=np.uint8)[perm]
    mask = np.frombuffer(_prbs_bytes(n_tot, seed=0x534D2026), dtype=np.uint8)
    scrambled = (arr ^ mask).tobytes()
    return scrambled, n_blocks


def _decode_block_with_soft_erasures(
    rs: ReedSolomonCodec,
    block_bytes: bytes,
    rankings: list[np.ndarray],
    verify_crc32: bool = True,
    hard_erase_pos: Optional[list[int]] = None,
) -> tuple[bytes, int, int]:
    def check_ok(dec: bytes) -> bool:
        if not verify_crc32:
            return True
        if len(dec) <= BLOCK_CRC_BYTES:
            return False
        body, crc_b = dec[:-BLOCK_CRC_BYTES], dec[-BLOCK_CRC_BYTES:]
        (crc_rx,) = struct.unpack(">I", crc_b)
        return (zlib.crc32(body) & 0xFFFFFFFF) == crc_rx

    nsym = rs.nsym
    if hard_erase_pos and len(hard_erase_pos) <= nsym:
        try:
            dec, n_fix, n_er = rs.decode_block(block_bytes, erase_pos=hard_erase_pos)
            if check_ok(dec):
                return (dec[:-BLOCK_CRC_BYTES] if verify_crc32 else dec), n_fix, n_er
        except ValueError:
            pass

    try:
        dec, n_fix, n_er = rs.decode_block(block_bytes, erase_pos=None)
        if check_ok(dec):
            return (dec[:-BLOCK_CRC_BYTES] if verify_crc32 else dec), n_fix, n_er
    except ValueError:
        pass

    if not rankings:
        raise ValueError("RS errors-only failed and no soft rankings provided")

    max_v = min(nsym if verify_crc32 else max(0, nsym - 6), len(block_bytes) - 1)
    v_schedule = [v for v in (4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 32, 36, 40, 44, 48, 52, 56, 58, 60, 62, 64) if v <= max_v]
    orders = [np.argsort(r).tolist() for r in rankings]

    last_err: Optional[Exception] = None
    for v in v_schedule:
        for order in orders:
            try:
                dec, n_fix, n_er = rs.decode_block(block_bytes, erase_pos=order[:v])
                if check_ok(dec):
                    return (dec[:-BLOCK_CRC_BYTES] if verify_crc32 else dec), n_fix, n_er
            except ValueError as e:
                last_err = e
                continue

    # CRC-32-gated Chase boundary swap (only on failing blocks!): try v=max_v (e=0) and v=max_v-2 (e=1),
    # swapping 1 uncertain position near the erasure cutoff with 1 just past the cutoff (+30-50% USB-glitch survival!).
    if verify_crc32 and max_v >= 12:
        for v_ch in (max_v, max_v - 2):
            for order in orders:
                base_er = order[:v_ch]
                lo_drop = max(0, v_ch - 6)
                hi_add = min(len(order), v_ch + 6)
                for out_idx in range(v_ch - 1, lo_drop - 1, -1):
                    for in_idx in range(v_ch, hi_add):
                        cand = base_er[:out_idx] + base_er[out_idx + 1 :] + [order[in_idx]]
                        try:
                            dec, n_fix, n_er = rs.decode_block(block_bytes, erase_pos=cand)
                            if check_ok(dec):
                                return dec[:-BLOCK_CRC_BYTES], n_fix, n_er
                        except ValueError as e:
                            last_err = e
                            continue
    raise ValueError(f"RS CRC-gated erasure decode exhausted (max v={max_v}): {last_err}")


def rs_decode_stream(
    encoded: bytes,
    orig_payload_len: int,
    nsym: int,
    byte_rel: Optional[np.ndarray] = None,
    byte_csi: Optional[np.ndarray] = None,
    byte_erased: Optional[np.ndarray] = None,
    strided: bool = False,
) -> tuple[bytes, int, int, int]:
    rs = get_rs(nsym)
    n_blocks, _, block_lens = _rs_layout(orig_payload_len, nsym)
    expected_total = sum(block_lens)
    if len(encoded) < expected_total:
        raise ValueError(f"Truncated RS stream: got {len(encoded)}, need {expected_total}")
    encoded = encoded[:expected_total]

    mask = np.frombuffer(_prbs_bytes(expected_total, seed=0x534D2026), dtype=np.uint8)
    unscrambled = np.frombuffer(encoded, dtype=np.uint8) ^ mask
    perm = _rs_interleave_perm(block_lens, strided=strided)
    flat = np.empty(expected_total, dtype=np.uint8)
    flat[perm] = unscrambled
    flat_bytes = flat.tobytes()

    flat_rels: list[np.ndarray] = []
    for arr in (byte_rel, byte_csi):
        if arr is not None:
            fr = np.empty(expected_total, dtype=np.float64)
            fr[perm] = arr[:expected_total]
            flat_rels.append(fr)

    flat_er: Optional[np.ndarray] = None
    if byte_erased is not None and bool(np.any(byte_erased[:expected_total])):
        flat_er = np.empty(expected_total, dtype=bool)
        flat_er[perm] = byte_erased[:expected_total]

    out = bytearray()
    total_corr = 0
    total_er = 0
    max_cw_errs = 0
    pos = 0
    for blen in block_lens:
        rankings = [fr[pos : pos + blen] for fr in flat_rels]
        hard_er = np.flatnonzero(flat_er[pos : pos + blen]).tolist() if flat_er is not None else None
        dec, n_fix, n_er = _decode_block_with_soft_erasures(
            rs, flat_bytes[pos : pos + blen], rankings, verify_crc32=True, hard_erase_pos=hard_er
        )
        out.extend(dec)
        total_corr += n_fix
        total_er += n_er
        if n_fix > max_cw_errs:
            max_cw_errs = n_fix
        pos += blen
    return bytes(out), total_corr, total_er, max_cw_errs


# =============================================================================
# 7. Self-Describing Packet Header (v1 Standard / v2 Calibrated Subcarrier Map)
# =============================================================================

FLAG_STEREO = 0x08
FLAG_NAMED = 0x10
FLAG_V3_AIC_PILOT = 0x20
FLAG_V3_SHORT_TAIL = 0x40


def pack_header(
    prof: ModemProfile,
    codec: int,
    raw_len: int,
    comp_len: int,
    n_cp: Optional[int] = None,
    custom_band: bool = False,
    stereo: bool = False,
    named: bool = False,
    aic_pilot: bool = False,
    short_tail: bool = False,
    delta_base_tag: Optional[int] = None,
) -> bytes:
    if n_cp is None:
        n_cp = DEFAULT_N_CP
    if n_cp not in CP_TO_ID:
        raise ValueError(f"Unsupported n_cp={n_cp}; choose from {CP_TABLE}")
    cp_id = CP_TO_ID[n_cp]
    if codec == CODEC_ZSTD_DELTA and delta_base_tag is None:
        raise ValueError("CODEC_ZSTD_DELTA requires delta_base_tag (7-bit base sha256[0] & 0x7F)")
    use_v3 = (prof.id >= 16) or aic_pilot or short_tail or (codec == CODEC_ZSTD_DELTA) or (delta_base_tag is not None)
    if use_v3:
        # HEADER_V3 (SF4 / FL2): strictly 15 bytes (0 extra header bytes!); carries 8-bit prof_id, fft_code,
        # cp_id, stereo|named|aic_pilot|short_tail flags, _resv (FL2 delta flag + 7-bit base tag), and 24-bit lengths.
        if raw_len >= (1 << 24) or comp_len >= (1 << 24):
            raise ValueError("Payload exceeds 16 MB Header v3 limit")
        if prof.n_fft not in _V3_CODE_BY_FFT:
            raise ValueError(f"Unsupported n_fft={prof.n_fft} for Header v3")
        fft_code = _V3_CODE_BY_FFT[prof.n_fft]
        v3_flags = (
            (cp_id & 0x07)
            | (FLAG_STEREO if stereo else 0)
            | (FLAG_NAMED if named else 0)
            | (FLAG_V3_AIC_PILOT if aic_pilot else 0)
            | (FLAG_V3_SHORT_TAIL if short_tail else 0)
        )
        v3_resv = (HEADER_V3_RESV_DELTA_BIT | (int(delta_base_tag) & 0x7F)) if (codec == CODEC_ZSTD_DELTA) else 0
        body13 = struct.pack(
            ">2sBBBBB3s3s",
            HEADER_MAGIC,
            (HEADER_V3 << 4) | (fft_code & 0x03),
            prof.id & 0xFF,
            codec & 0xFF,
            v3_flags,
            v3_resv,
            raw_len.to_bytes(3, "big"),
            comp_len.to_bytes(3, "big"),
        )
    else:
        flags_byte = (cp_id & 0x07) | (FLAG_STEREO if stereo else 0) | (FLAG_NAMED if named else 0)
        if not custom_band:
            # v1 (100% v0.2-v1.0 wire-compatible when prof.id <= 15)
            body13 = struct.pack(
                ">2sBBIIB",
                HEADER_MAGIC,
                (HEADER_V1 << 4) | (prof.id & 0x0F),
                codec & 0xFF,
                raw_len,
                comp_len,
                flags_byte,
            )
        else:
            # v2: carries calibrated bin_lo // 4, bin_hi // 4, cp_id|stereo, and 24-bit lengths (up to 16 MB)
            if raw_len >= (1 << 24) or comp_len >= (1 << 24):
                raise ValueError("Payload exceeds 16 MB Header v2 limit")
            if prof.bin_lo % 4 != 0 or prof.bin_hi % 4 != 0 or not (0 <= prof.bin_lo < prof.bin_hi <= 508):
                raise ValueError(f"Invalid calibrated band [{prof.bin_lo}, {prof.bin_hi})")
            body13 = struct.pack(
                ">2sBBBBB3s3s",
                HEADER_MAGIC,
                (HEADER_V2 << 4) | (prof.id & 0x0F),
                codec & 0xFF,
                flags_byte,
                prof.bin_lo // 4,
                prof.bin_hi // 4,
                raw_len.to_bytes(3, "big"),
                comp_len.to_bytes(3, "big"),
            )
    crc16 = zlib.crc32(body13) & 0xFFFF
    hdr15 = body13 + struct.pack(">H", crc16)
    cw35 = get_rs(HEADER_RS_NSYM).encode_block(hdr15)
    mask = _prbs_bytes(len(cw35), seed=0x48445231)
    return bytes(a ^ b for a, b in zip(cw35, mask))


def unpack_header(raw35: bytes, byte_rel: Optional[np.ndarray] = None) -> dict:
    mask = _prbs_bytes(HEADER_TOTAL_BYTES, seed=0x48445231)
    unmasked = bytes(a ^ b for a, b in zip(raw35[:HEADER_TOTAL_BYTES], mask))
    hdr15, hdr_errs, _ = _decode_block_with_soft_erasures(
        get_rs(HEADER_RS_NSYM),
        unmasked,
        [byte_rel[:HEADER_TOTAL_BYTES]] if byte_rel is not None else [],
        verify_crc32=False,
    )
    body13 = hdr15[:13]
    (crc_rx,) = struct.unpack(">H", hdr15[13:15])
    if (zlib.crc32(body13) & 0xFFFF) != crc_rx:
        raise ValueError("Header CRC16 mismatch")
    magic, vp = struct.unpack(">2sB", body13[:3])
    if magic != HEADER_MAGIC:
        raise ValueError(f"Bad header magic: {magic!r}")
    ver = (vp >> 4) & 0x0F
    aic_pilot = False
    short_tail = False
    delta_mode = False
    delta_base_tag: Optional[int] = None
    header_resv = 0

    if ver == HEADER_V1:
        prof_id = vp & 0x0F
        if prof_id not in PROFILE_BY_ID:
            raise ValueError(f"Unsupported profile id={prof_id}")
        base_prof = PROFILE_BY_ID[prof_id]
        codec, raw_len, comp_len, flags = struct.unpack(">BIIB", body13[3:13])
        if flags & ~0x1F:
            raise ValueError(f"Reserved HEADER_V1 flag bits set: 0x{flags:02x}")
        cp_id = flags & 0x07
        is_stereo = bool(flags & FLAG_STEREO)
        is_named = bool(flags & FLAG_NAMED)
        prof = base_prof
        custom_band = False
    elif ver == HEADER_V2:
        prof_id = vp & 0x0F
        if prof_id not in PROFILE_BY_ID:
            raise ValueError(f"Unsupported profile id={prof_id}")
        base_prof = PROFILE_BY_ID[prof_id]
        codec, flags, blo_q, bhi_q, raw_b, comp_b = struct.unpack(">BBBB3s3s", body13[3:13])
        if flags & ~0x1F:
            raise ValueError(f"Reserved HEADER_V2 flag bits set: 0x{flags:02x}")
        cp_id = flags & 0x07
        is_stereo = bool(flags & FLAG_STEREO)
        is_named = bool(flags & FLAG_NAMED)
        bin_lo = blo_q * 4
        bin_hi = bhi_q * 4
        if not (4 <= bin_lo < bin_hi <= 508 and (bin_hi - bin_lo) >= 32):
            raise ValueError(f"Invalid v2 calibrated bins [{bin_lo}, {bin_hi})")
        raw_len = int.from_bytes(raw_b, "big")
        comp_len = int.from_bytes(comp_b, "big")
        prof = ModemProfile(
            base_prof.id,
            f"{base_prof.name}-cal",
            bin_lo,
            bin_hi,
            base_prof.pilot_step,
            base_prof.bits_per_sym,
            base_prof.rs_nsym,
        )
        custom_band = True
    elif ver == HEADER_V3:
        fft_code = vp & 0x0F
        if fft_code not in _V3_FFT_BY_CODE:
            raise ValueError(f"Unsupported v3 fft_code={fft_code}")
        hdr_n_fft = _V3_FFT_BY_CODE[fft_code]
        prof_id, codec, flags, _resv, raw_b, comp_b = struct.unpack(">BBBB3s3s", body13[3:13])
        if prof_id not in PROFILE_BY_ID:
            raise ValueError(f"Unsupported v3 profile id={prof_id}")
        if flags & ~0x7F:
            raise ValueError(f"Reserved HEADER_V3 flag bits set: 0x{flags:02x}")
        base_prof = PROFILE_BY_ID[prof_id]
        cp_id = flags & 0x07
        is_stereo = bool(flags & FLAG_STEREO)
        is_named = bool(flags & FLAG_NAMED)
        aic_pilot = bool(flags & FLAG_V3_AIC_PILOT)
        short_tail = bool(flags & FLAG_V3_SHORT_TAIL)
        header_resv = int(_resv)
        delta_mode = bool(_resv & HEADER_V3_RESV_DELTA_BIT)
        delta_base_tag = (int(_resv) & 0x7F) if delta_mode else None
        if delta_mode and codec != CODEC_ZSTD_DELTA:
            raise ValueError(f"HEADER_V3 delta bit set with non-delta codec={codec}")
        if codec == CODEC_ZSTD_DELTA and not delta_mode:
            raise ValueError("CODEC_ZSTD_DELTA requires HEADER_V3 delta flag in _resv")
        if not delta_mode and header_resv != 0:
            raise ValueError(f"Non-zero HEADER_V3 _resv=0x{header_resv:02x} without delta bit")
        raw_len = int.from_bytes(raw_b, "big")
        comp_len = int.from_bytes(comp_b, "big")
        if base_prof.is_mlc:
            prof = _resolve_mlc_profile(base_prof, hdr_n_fft)
        elif base_prof.n_fft != hdr_n_fft:
            prof = ModemProfile(
                base_prof.id, base_prof.name, base_prof.bin_lo, base_prof.bin_hi,
                base_prof.pilot_step, base_prof.bits_per_sym, base_prof.rs_nsym,
                hdr_n_fft, base_prof.bit_profile, base_prof.pas_profile, base_prof.pas_mode,
                base_prof.notched_bins,
            )
        else:
            prof = base_prof
        custom_band = False
    else:
        raise ValueError(f"Unsupported header version={ver}")

    if codec not in CODEC_NAMES:
        raise ValueError(f"Unsupported codec id={codec}")
    if cp_id >= len(CP_TABLE):
        raise ValueError(f"Unsupported cp_id={cp_id}")
    if prof.is_mlc and not is_stereo:
        raise ValueError("pas-mlc requires stereo=True (2x2 MIMO Line-IN)")
    return {
        "profile": prof,
        "codec": codec,
        "raw_len": raw_len,
        "comp_len": comp_len,
        "n_cp": CP_TABLE[cp_id],
        "stereo": is_stereo,
        "named": is_named,
        "custom_band": custom_band,
        "aic_pilot": aic_pilot,
        "short_tail": short_tail,
        "delta_mode": delta_mode,
        "delta_base_tag": delta_base_tag,
        "header_resv": header_resv,
        "header_ver": ver,
        "header_rs_errs": hdr_errs,
    }


def load_cal_overrides(cal_path: Path) -> dict:
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    lock = cal.get("modem_lock", {})
    n_cp = int(lock.get("recommended_n_cp", DEFAULT_N_CP))
    if n_cp not in CP_TO_ID:
        n_cp = next((c for c in sorted(CP_TABLE) if c >= n_cp), max(CP_TABLE))
    bin_lo = int(lock.get("recommended_bin_lo", 32))
    bin_hi = int(lock.get("recommended_bin_hi", 352))
    # Snap cleanly to multiples of 8 (pilot_step=8 alignment + v2 4-bin quantization)
    bin_lo = max(8, (bin_lo + 7) // 8 * 8)
    bin_hi = min(504, (bin_hi // 8) * 8)
    if bin_hi - bin_lo < 64:
        bin_lo, bin_hi = 32, 352
    return {
        "n_cp": n_cp,
        "bin_lo": bin_lo,
        "bin_hi": bin_hi,
        "recommended_profile": lock.get("recommended_profile", "desk"),
    }


# =============================================================================
# 8. Transmitter (File/Bytes -> 48 kHz Float64 / PCM16 WAV)
# =============================================================================

def encode_bytes_to_audio(
    raw_bytes: bytes,
    profile_name: str = "desk",
    prefer_zstd: bool = True,
    n_cp: Optional[int] = None,
    cal_overrides: Optional[dict] = None,
    stereo: bool = False,
    filename: Optional[str] = None,
    warm_wake: bool = False,
    tx_rms_dbfs: Optional[float] = None,
    delta_base: Optional[bytes] = None,
    delta_cache: Optional[DeltaBaseCache] = None,
) -> tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    if cal_overrides and profile_name == "auto":
        profile_name = cal_overrides["recommended_profile"]
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile {profile_name!r}; choose from {list(PROFILES)}")
    base_prof = PROFILES[profile_name]
    if base_prof.is_mlc and not stereo:
        raise ValueError("pas-mlc requires stereo=True (2x2 MIMO Line-IN)")
    n_cp_user = n_cp
    if n_cp is None:
        n_cp = PROFILE_DEFAULT_CP.get(profile_name, DEFAULT_N_CP) if profile_name in ("pas-mlc", "pas-mlc-v2", "pas-256m") else DEFAULT_N_CP

    custom_band = False
    if cal_overrides and base_prof.name != "stealth":
        n_cp = cal_overrides["n_cp"]
        c_lo, c_hi = cal_overrides["bin_lo"], cal_overrides["bin_hi"]
        if (c_lo, c_hi) != (base_prof.bin_lo, base_prof.bin_hi):
            custom_band = True
            prof = ModemProfile(
                base_prof.id,
                f"{base_prof.name}-cal",
                c_lo,
                c_hi,
                base_prof.pilot_step,
                base_prof.bits_per_sym,
                base_prof.rs_nsym,
            )
        else:
            prof = base_prof
    else:
        prof = base_prof

    if n_cp not in CP_TO_ID:
        raise ValueError(f"n_cp={n_cp} not in {CP_TABLE}")

    sha = hashlib.sha256(raw_bytes).digest()
    clean_name = Path(filename).name[:255] if filename else None
    if clean_name:
        nb = clean_name.encode("utf-8")[:255]
        inner_bytes = struct.pack(">H", len(nb)) + nb + raw_bytes
        is_named = True
    else:
        inner_bytes = raw_bytes
        is_named = False
    codec, comp_bytes = compress_payload(
        inner_bytes, prefer_zstd=prefer_zstd, delta_base=delta_base, delta_cache=delta_cache
    )
    delta_base_tag = (comp_bytes[0] & 0x7F) if (codec == CODEC_ZSTD_DELTA and len(comp_bytes) >= DELTA_PREFIX_BYTES) else None
    framed_payload = comp_bytes + sha

    if prof.is_mlc:
        if _PAS_MLC_N_FFT_OVERRIDE is not None:
            mlc_n_fft = int(_PAS_MLC_N_FFT_OVERRIDE)
        else:
            mlc_n_fft = (8192 if len(framed_payload) >= _PAS_MLC_SHORT_THRESH_BYTES else 2048) * RATE_MULT
        prof = _resolve_mlc_profile(prof, mlc_n_fft)
        if n_cp_user is None and (not cal_overrides) and _PAS_MLC_CP_OVERRIDE is None and _is_mlc_short_reuse(prof):
            n_cp = 64 * RATE_MULT

    if prof.rs_nsym == 0:
        if not prof.is_pas:
            raise ValueError(f"Profile {prof.name!r} uses rs_nsym=0 without PAS codeword outer code")
        data_bits, outer_info = _pas_outer_encode_bits(framed_payload, prof)
        n_rs_blocks = outer_info["n_cws"]
        rs_stream_bytes_len = outer_info["n_cws"] * outer_info["cw_bytes"]
        pas_layout_len = len(framed_payload)
    else:
        rs_stream, n_rs_blocks = rs_encode_stream(framed_payload, prof.rs_nsym, strided=prof.is_pas)
        data_bits = np.unpackbits(np.frombuffer(rs_stream, dtype=np.uint8))
        rs_stream_bytes_len = len(rs_stream)
        pas_layout_len = len(rs_stream)
    is_mlc = prof.is_mlc
    is_256m = prof.pas_mode in ("256m", "mlc", "mlc2")
    use_aic_pilot = is_256m and stereo
    use_short_tail = is_256m
    hdr35 = pack_header(
        prof, codec, len(raw_bytes), len(comp_bytes),
        n_cp=n_cp, custom_band=custom_band, stereo=stereo, named=is_named,
        aic_pilot=use_aic_pilot, short_tail=use_short_tail,
        delta_base_tag=delta_base_tag,
    )
    hdr_bits = np.unpackbits(np.frombuffer(hdr35, dtype=np.uint8))

    stealth_mode = base_prof.name == "stealth"
    chirp = _build_chirp(15200.0, 19500.0) if stealth_mode else _build_chirp(CHIRP_F0, CHIRP_F1)
    chirp = chirp * (0.28 / (np.sqrt(np.mean(chirp * chirp)) + 1e-12))

    hdr_prof = PROFILES["stealth"] if stealth_mode else PROFILES["robust"]
    hdr_bins = hdr_prof.active_bins
    hdr_pilot_local = np.arange(0, len(hdr_bins), hdr_prof.pilot_step)
    hdr_data_local = np.array([i for i in range(len(hdr_bins)) if i % hdr_prof.pilot_step != 0], dtype=np.int32)
    n_hdr_data = len(hdr_data_local)
    n_hdr_pilots = len(hdr_pilot_local)

    if _is_mlc_short_reuse(prof):
        train_bins = np.arange(prof.bin_lo // 2, prof.bin_hi // 2 + 1, dtype=np.int32)
    elif prof.is_coded_ofdm and prof.n_fft != N_FFT:
        train_bins = hdr_bins
    elif not stealth_mode:
        train_lo = min(int(hdr_bins[0]), prof.bin_lo)
        train_hi = max(int(hdr_bins[-1]) + 1, prof.bin_hi)
        train_bins = np.arange(train_lo, train_hi, dtype=np.int32)
    else:
        train_bins = prof.active_bins

    train_vec = _train_freq_vector(train_bins)
    train_papr = 0 if (prof.bits_per_sym >= 6 or stereo) else 4
    hdr_aic_well = None
    hdr_sym_aic_well = None
    if use_aic_pilot:
        spv1 = _get_shannon_phy()
        f_pil_hz_h = _PAS_256M_PILOT_HZ_BASE * RATE_MULT
        hdr_aic_well = spv1.build_aic_guard_well(
            N_FFT, n_cp, train_bins, fs=FS, f_pil=f_pil_hz_h,
            g_half=8, f_notch_half=130.0 * RATE_MULT, n_notch=45, ridge=1e-8,
        )
        hdr_sym_aic_well = (
            hdr_aic_well
            if len(hdr_bins) == len(train_bins)
            else spv1.build_aic_guard_well(
                N_FFT, n_cp, hdr_bins, fs=FS, f_pil=f_pil_hz_h,
                g_half=8, f_notch_half=130.0 * RATE_MULT, n_notch=45, ridge=1e-8,
            )
        )
        g_tr_h = spv1.apply_aic_guard_well_batch(train_vec[None, :], hdr_aic_well)[0]
        F_trh = np.zeros(N_FFT // 2 + 1, dtype=np.complex128)
        F_trh[train_bins] = train_vec
        F_trh[hdr_aic_well["guard_bins"]] = g_tr_h
        x_trh = np.fft.irfft(F_trh, n=N_FFT)
        x_trh *= 0.20 / (float(np.sqrt(np.mean(x_trh * x_trh))) + 1e-12)
        train_sym = np.concatenate([x_trh[-n_cp:], x_trh])
    else:
        train_sym = _make_ofdm_time_symbol(train_vec, train_bins, n_cp=n_cp, papr_iters=train_papr, clip_ratio=2.15, n_fft=N_FFT)

    def _to_ch(sig: np.ndarray, sig_r: Optional[np.ndarray] = None) -> np.ndarray:
        if not stereo:
            return sig
        return np.column_stack([sig, sig if sig_r is None else sig_r])

    if stereo:
        # Hadamard 2x2 orthogonal training: m=0,1 send [+T, +T]; m=2,3 send [+T, -T]
        # (+3 dB SNR vs on/off, keeps both DAC/ADC channels active, exact 2x2 H[k] recovery!)
        train_parts = [
            _to_ch(train_sym, train_sym),
            _to_ch(train_sym, train_sym),
            _to_ch(train_sym, -train_sym),
            _to_ch(train_sym, -train_sym),
        ]
    else:
        train_parts = [train_sym] * N_TRAIN

    parts: list[np.ndarray] = [
        _to_ch(chirp),
        _to_ch(np.zeros(CHIRP_GAP, dtype=np.float64)),
    ] + train_parts

    # Header BPSK symbol(s) sent identically on both channels in stereo (+3 dB coherent combining!)
    n_hdr_syms = math.ceil(len(hdr_bits) / n_hdr_data)
    hdr_padded = np.random.default_rng(0x48504144).integers(0, 2, size=n_hdr_syms * n_hdr_data, dtype=np.uint8)
    hdr_padded[: len(hdr_bits)] = hdr_bits
    sym_idx = 0
    for hs in range(n_hdr_syms):
        chunk_bits = hdr_padded[hs * n_hdr_data : (hs + 1) * n_hdr_data]
        freq = np.zeros(len(hdr_bins), dtype=np.complex128)
        freq[hdr_pilot_local] = _pilot_symbols(n_hdr_pilots, sym_idx)
        freq[hdr_data_local] = bits_to_qam(chunk_bits, 1)
        if hdr_sym_aic_well is not None:
            spv1 = _get_shannon_phy()
            g_hs = spv1.apply_aic_guard_well_batch(freq[None, :], hdr_sym_aic_well)[0]
            F_hs = np.zeros(N_FFT // 2 + 1, dtype=np.complex128)
            F_hs[hdr_bins] = freq
            F_hs[hdr_sym_aic_well["guard_bins"]] = g_hs
            x_hs = np.fft.irfft(F_hs, n=N_FFT)
            x_hs *= 0.20 / (float(np.sqrt(np.mean(x_hs * x_hs))) + 1e-12)
            parts.append(_to_ch(np.concatenate([x_hs[-n_cp:], x_hs])))
        else:
            parts.append(_to_ch(_make_ofdm_time_symbol(freq, hdr_bins, n_cp=n_cp, n_fft=N_FFT)))
        sym_idx += 1

    # Payload QAM symbols (1 lane mono OR 2 simultaneous independent lanes stereo 2x2 MIMO!)
    pay_bins = prof.active_bins
    pay_pilot_local = np.arange(0, len(pay_bins), prof.pilot_step)
    pay_data_local = prof.data_local_idx
    n_pay_data = len(pay_data_local)
    n_pay_pilots = len(pay_pilot_local)

    lanes = 2 if stereo else 1

    if prof.is_coded_ofdm:
        # v1.1a+ Bit-Loaded DMT-MLCM or 5/6/7-MSB Prefix-PAS + C99 QC-LDPC (4M/16M/64M/256M-QAM)!
        # When prof.n_fft == N_FFT, reuse main 4-sym Hadamard training; for N_FFT=2048 (pas-256m / dmt-studio), emit 4-sym training.
        dmt_n_fft = prof.n_fft
        g_pre = _dmt_bin_power_gain(prof) if prof.is_dmt else np.ones(len(pay_bins), dtype=np.float64)
        layout = _pas_packet_layout(prof, stereo, pas_layout_len) if prof.is_pas else _dmt_packet_layout(prof, stereo, pas_layout_len)
        n_data_syms = layout["n_syms"]
        total_bits = layout["total_info_bits"]
        if len(data_bits) < total_bits:
            pad = np.random.default_rng(0x50414431).integers(0, 2, size=total_bits - len(data_bits), dtype=np.uint8)
            data_bits = np.concatenate([data_bits, pad])
        X_grid = _pas_encode_symbols(data_bits, layout) if prof.is_pas else _dmt_mlcm_encode_symbols(data_bits, layout)

        if use_aic_pilot:
            # SF1: Orthogonal AIC Guard-Well around 22.5 kHz continuous clock pilot + constant symbol scale
            # (zero per-symbol TX amplitude jitter -> |cL|=|cR|=1.0000 across sparse pilots!)
            spv1 = _get_shannon_phy()
            f_pil_hz = _PAS_256M_PILOT_HZ_BASE * RATE_MULT
            g_half_aic = max(8, 16 * (dmt_n_fft // (2048 * RATE_MULT))) if dmt_n_fft >= 2048 * RATE_MULT else 8
            f_notch_aic = (175.0 if dmt_n_fft >= 4096 * RATE_MULT else 130.0) * RATE_MULT
            n_notch_aic = 101 if dmt_n_fft >= 8192 * RATE_MULT else (77 if dmt_n_fft >= 4096 * RATE_MULT else 45)
            well = spv1.build_aic_guard_well(
                dmt_n_fft, n_cp, pay_bins, fs=FS, f_pil=f_pil_hz,
                g_half=g_half_aic, f_notch_half=f_notch_aic, n_notch=n_notch_aic, ridge=1e-8,
            )
            g_bins = well["guard_bins"]
            n_tr_add = _dmt_train_count(prof)
            n_tot_b = n_tr_add + n_data_syms
            X_all_L = np.zeros((n_tot_b, len(pay_bins)), dtype=np.complex128)
            X_all_R = np.zeros((n_tot_b, len(pay_bins)), dtype=np.complex128)
            if n_tr_add > 0:
                dmt_tr_v = _train_freq_vector(pay_bins, n_fft=dmt_n_fft) * g_pre
                tr_sr_list = (1.0, -1.0) if n_tr_add == 2 else (1.0, 1.0, -1.0, -1.0)
                for m_t, s_r in enumerate(tr_sr_list):
                    X_all_L[m_t] = dmt_tr_v
                    X_all_R[m_t] = s_r * dmt_tr_v
            slm_tx_aic = _mlc_slm_tables(prof)
            for ds in range(n_data_syms):
                X_all_L[n_tr_add + ds, pay_pilot_local] = _pilot_symbols(n_pay_pilots, sym_idx * 2)
                X_all_R[n_tr_add + ds, pay_pilot_local] = _pilot_symbols(n_pay_pilots, sym_idx * 2 + 1)
                X_all_L[n_tr_add + ds, pay_data_local] = X_grid[ds * 2]
                X_all_R[n_tr_add + ds, pay_data_local] = X_grid[ds * 2 + 1]
                X_all_L[n_tr_add + ds] *= g_pre
                X_all_R[n_tr_add + ds] *= g_pre
                if slm_tx_aic is not None:
                    X_all_L[n_tr_add + ds] = _select_mlc_slm_freq(
                        X_all_L[n_tr_add + ds], pay_bins, pay_pilot_local, pay_data_local,
                        slm_tx_aic[0], slm_tx_aic[1], dmt_n_fft,
                    )
                    X_all_R[n_tr_add + ds] = _select_mlc_slm_freq(
                        X_all_R[n_tr_add + ds], pay_bins, pay_pilot_local, pay_data_local,
                        slm_tx_aic[0], slm_tx_aic[1], dmt_n_fft,
                    )
                sym_idx += 1
            G_all_L = spv1.apply_aic_guard_well_batch(X_all_L, well)
            G_all_R = spv1.apply_aic_guard_well_batch(X_all_R, well)
            # Constant expected RMS = 0.20 (exact match to training & header amplitude, zero symbol gain jitter!)
            sym_scale = 0.20 / (math.sqrt(2.0 * len(pay_bins)) / float(dmt_n_fft))
            for bi_s in range(n_tot_b):
                FL = np.zeros(dmt_n_fft // 2 + 1, dtype=np.complex128)
                FR = np.zeros(dmt_n_fft // 2 + 1, dtype=np.complex128)
                FL[pay_bins] = X_all_L[bi_s]
                FL[g_bins] = G_all_L[bi_s]
                FR[pay_bins] = X_all_R[bi_s]
                FR[g_bins] = G_all_R[bi_s]
                tL = np.fft.irfft(FL, n=dmt_n_fft) * sym_scale
                tR = np.fft.irfft(FR, n=dmt_n_fft) * sym_scale
                parts.append(np.column_stack([np.concatenate([tL[-n_cp:], tL]), np.concatenate([tR[-n_cp:], tR])]))
        else:
            if dmt_n_fft != N_FFT:
                dmt_train_vec = _train_freq_vector(pay_bins, n_fft=dmt_n_fft) * g_pre
                dmt_train_sym = _make_ofdm_time_symbol(dmt_train_vec, pay_bins, n_cp=n_cp, papr_iters=0, n_fft=dmt_n_fft)
                if stereo:
                    parts.extend([
                        _to_ch(dmt_train_sym, dmt_train_sym),
                        _to_ch(dmt_train_sym, dmt_train_sym),
                        _to_ch(dmt_train_sym, -dmt_train_sym),
                        _to_ch(dmt_train_sym, -dmt_train_sym),
                    ])
                else:
                    parts.extend([dmt_train_sym] * N_TRAIN)

            slm_tx = _mlc_slm_tables(prof)
            for ds in range(n_data_syms):
                if not stereo:
                    freq = np.zeros(len(pay_bins), dtype=np.complex128)
                    freq[pay_pilot_local] = _pilot_symbols(n_pay_pilots, sym_idx)
                    freq[pay_data_local] = X_grid[ds]
                    if slm_tx is not None:
                        parts.append(_make_mlc_slm_symbol(
                            freq * g_pre, pay_bins, pay_pilot_local, pay_data_local,
                            slm_tx[0], slm_tx[1], n_cp=n_cp, n_fft=dmt_n_fft,
                        ))
                    else:
                        parts.append(_make_ofdm_time_symbol(freq * g_pre, pay_bins, n_cp=n_cp, papr_iters=0, n_fft=dmt_n_fft))
                else:
                    freq_l = np.zeros(len(pay_bins), dtype=np.complex128)
                    freq_r = np.zeros(len(pay_bins), dtype=np.complex128)
                    freq_l[pay_pilot_local] = _pilot_symbols(n_pay_pilots, sym_idx * 2)
                    freq_r[pay_pilot_local] = _pilot_symbols(n_pay_pilots, sym_idx * 2 + 1)
                    freq_l[pay_data_local] = X_grid[ds * 2]
                    freq_r[pay_data_local] = X_grid[ds * 2 + 1]
                    if slm_tx is not None:
                        sym_l = _make_mlc_slm_symbol(
                            freq_l * g_pre, pay_bins, pay_pilot_local, pay_data_local,
                            slm_tx[0], slm_tx[1], n_cp=n_cp, n_fft=dmt_n_fft,
                        )
                        sym_r = _make_mlc_slm_symbol(
                            freq_r * g_pre, pay_bins, pay_pilot_local, pay_data_local,
                            slm_tx[0], slm_tx[1], n_cp=n_cp, n_fft=dmt_n_fft,
                        )
                    else:
                        sym_l = _make_ofdm_time_symbol(freq_l * g_pre, pay_bins, n_cp=n_cp, papr_iters=0, n_fft=dmt_n_fft)
                        sym_r = _make_ofdm_time_symbol(freq_r * g_pre, pay_bins, n_cp=n_cp, papr_iters=0, n_fft=dmt_n_fft)
                    parts.append(np.column_stack([sym_l, sym_r]))
                sym_idx += 1
    else:
        bits_per_lane = n_pay_data * prof.bits_per_sym
        bits_per_ofdm = lanes * bits_per_lane
        n_data_syms = math.ceil(len(data_bits) / bits_per_ofdm)
        total_bits = n_data_syms * bits_per_ofdm
        if len(data_bits) < total_bits:
            pad = np.random.default_rng(0x50414431).integers(0, 2, size=total_bits - len(data_bits), dtype=np.uint8)
            data_bits = np.concatenate([data_bits, pad])

        clip_by_order = {2: 2.20, 4: 2.80, 6: 3.50}
        clip_ratio = clip_by_order.get(prof.bits_per_sym, 4.50)
        papr_iters = 0 if prof.bits_per_sym >= 8 else (4 if prof.bits_per_sym <= 4 else 2)
        for ds in range(n_data_syms):
            if not stereo:
                chunk_bits = data_bits[ds * bits_per_ofdm : (ds + 1) * bits_per_ofdm]
                freq = np.zeros(len(pay_bins), dtype=np.complex128)
                freq[pay_pilot_local] = _pilot_symbols(n_pay_pilots, sym_idx)
                freq[pay_data_local] = bits_to_qam(chunk_bits, prof.bits_per_sym)
                parts.append(_make_ofdm_time_symbol(freq, pay_bins, n_cp=n_cp, papr_iters=papr_iters, clip_ratio=clip_ratio, n_fft=N_FFT))
            else:
                b0 = ds * bits_per_ofdm
                chunk_l = data_bits[b0 : b0 + bits_per_lane]
                chunk_r = data_bits[b0 + bits_per_lane : b0 + bits_per_ofdm]
                freq_l = np.zeros(len(pay_bins), dtype=np.complex128)
                freq_r = np.zeros(len(pay_bins), dtype=np.complex128)
                freq_l[pay_pilot_local] = _pilot_symbols(n_pay_pilots, sym_idx * 2)
                freq_r[pay_pilot_local] = _pilot_symbols(n_pay_pilots, sym_idx * 2 + 1)
                freq_l[pay_data_local] = bits_to_qam(chunk_l, prof.bits_per_sym)
                freq_r[pay_data_local] = bits_to_qam(chunk_r, prof.bits_per_sym)
                sym_l = _make_ofdm_time_symbol(freq_l, pay_bins, n_cp=n_cp, papr_iters=papr_iters, clip_ratio=clip_ratio, n_fft=N_FFT)
                sym_r = _make_ofdm_time_symbol(freq_r, pay_bins, n_cp=n_cp, papr_iters=papr_iters, clip_ratio=clip_ratio, n_fft=N_FFT)
                parts.append(np.column_stack([sym_l, sym_r]))
            sym_idx += 1

    tail_guard = int(0.010 * FS) if (_is_mlc_short_reuse(prof) and use_short_tail) else int(0.05 * FS)
    parts.append(_to_ch(np.zeros(tail_guard, dtype=np.float64)))  # 10 ms short-burst / 50 ms long-burst tail guard

    body = np.vstack(parts) if stereo else np.concatenate(parts)
    tx_pk4_dbfs: Optional[float] = None
    tx_pk4_l_dbfs: Optional[float] = None
    tx_pk4_r_dbfs: Optional[float] = None
    if is_256m and use_aic_pilot:
        # Unclamped-chirp + independent per-symbol L/R 4x true-peak rail-riding (pas-256m symmetric -0.55;
        # pas-mlc asymmetric L=-0.60 / R=-1.10 dBFS @ -13.5 dBFS nominal RMS, overridable via --cal-pas):
        # Eliminates packet-length PAPR backoff while keeping every symbol strictly below Cubilux's analog knee,
        # preserving exact -109 dBc AIC notch & constant-amplitude 22.5 kHz pilot! Tracked at RX by 1-DOF scalar!
        spv1 = _get_shannon_phy()
        pil_start = CHIRP_LEN + CHIRP_GAP
        c_pk = float(np.max(np.abs(body[:CHIRP_LEN])) + 1e-12)
        body[:CHIRP_LEN] *= 0.45 / c_pk
        pil_amp = (10.0 ** (_PAS_256M_PILOT_DBFS / 20.0)) * math.sqrt(2.0)
        pk4_lim_l_tot = 10.0 ** ((_PAS_MLC_TX_PK4_L_DBFS if is_mlc else _PAS_256M_TX_PK4_LIMIT_DBFS) / 20.0)
        pk4_lim_r_tot = 10.0 ** ((_PAS_MLC_TX_PK4_R_DBFS if is_mlc else _PAS_256M_TX_PK4_LIMIT_DBFS) / 20.0)
        pk4_lim_l_data = max(0.25, pk4_lim_l_tot - pil_amp)
        pk4_lim_r_data = max(0.25, pk4_lim_r_tot - pil_amp)
        pk4_lim_ht_data = min(pk4_lim_l_data, pk4_lim_r_data)
        sym_step_pay = prof.n_fft + n_cp
        n_tr_extra = _dmt_train_count(prof) if prof.n_fft != N_FFT else 0
        pay_start = pil_start + (N_TRAIN + n_hdr_syms) * (N_FFT + n_cp) + n_tr_extra * sym_step_pay
        # Scale header + training cleanly to -13.5 dBFS (symmetrically capped by min(L,R) so Hadamard H_est is balanced!)
        hdr_tr_seg = body[pil_start:pay_start]
        if len(hdr_tr_seg) > 0:
            ht_rms = float(np.sqrt(np.mean(hdr_tr_seg * hdr_tr_seg)) + 1e-12)
            body[pil_start:pay_start] *= (10.0 ** (-13.5 / 20.0)) / ht_rms
            p_ht = spv1.true_peak_4x(body[pil_start:pay_start])
            if p_ht > pk4_lim_ht_data:
                body[pil_start:pay_start] *= pk4_lim_ht_data / p_ht
        # Scale each payload symbol independently on L and R to target RMS capped by exact per-symbol 4x peak!
        pay_seg = body[pay_start : -tail_guard]
        if len(pay_seg) > 0:
            pay_rms = float(np.sqrt(np.mean(pay_seg * pay_seg)) + 1e-12)
            rms_db = tx_rms_dbfs if tx_rms_dbfs is not None else (_PAS_MLC_TX_RMS_DBFS if is_mlc else _PAS_256M_TX_RMS_DBFS)
            body[pay_start : -tail_guard] *= (10.0 ** (rms_db / 20.0)) / pay_rms
            for ds_i in range(n_data_syms):
                sa = pay_start + ds_i * sym_step_pay
                sb = min(len(body) - tail_guard, sa + sym_step_pay)
                if sb > sa + 64:
                    pL_s = spv1.true_peak_4x(body[sa:sb, 0])
                    if pL_s > pk4_lim_l_data:
                        body[sa:sb, 0] *= pk4_lim_l_data / pL_s
                    pR_s = spv1.true_peak_4x(body[sa:sb, 1])
                    if pR_s > pk4_lim_r_data:
                        body[sa:sb, 1] *= pk4_lim_r_data / pR_s
        is_mlc_sr = _is_mlc_short_reuse(prof)
        pil_lead = min(224 * RATE_MULT, max(0, CHIRP_GAP - 32 * RATE_MULT)) if is_mlc_sr else 0
        pil_wave_start = pil_start - pil_lead
        pil_len = len(body) - pil_wave_start
        f_pil_hz = _PAS_256M_PILOT_HZ_BASE * RATE_MULT
        t_pil = np.arange(pil_len, dtype=np.float64) / float(FS)
        pil_wave = pil_amp * np.cos(2.0 * math.pi * f_pil_hz * t_pil)
        fade_n = min((64 if is_mlc_sr else 128) * RATE_MULT, pil_len // 4)
        if fade_n > 0:
            rc_in = 0.5 * (1.0 - np.cos(math.pi * np.arange(fade_n, dtype=np.float64) / float(fade_n)))
            pil_wave[:fade_n] *= rc_in
            pil_wave[-fade_n:] *= rc_in[::-1]
        body[pil_wave_start:, 0] += pil_wave
        body[pil_wave_start:, 1] += pil_wave
        pk4_l_cur = spv1.true_peak_4x(body[pil_wave_start:, 0])
        if pk4_l_cur > pk4_lim_l_tot:
            body[pil_wave_start:, 0] *= pk4_lim_l_tot / pk4_l_cur
            pk4_l_cur = pk4_lim_l_tot
        pk4_r_cur = spv1.true_peak_4x(body[pil_wave_start:, 1])
        if pk4_r_cur > pk4_lim_r_tot:
            body[pil_wave_start:, 1] *= pk4_lim_r_tot / pk4_r_cur
            pk4_r_cur = pk4_lim_r_tot
        tx_pk4_l_dbfs = round(float(20.0 * math.log10(pk4_l_cur + 1e-12)), 2)
        tx_pk4_r_dbfs = round(float(20.0 * math.log10(pk4_r_cur + 1e-12)), 2)
        tx_pk4_dbfs = max(tx_pk4_l_dbfs, tx_pk4_r_dbfs)
    else:
        peak = float(np.max(np.abs(body)) + 1e-12)
        scale = 0.7079 / peak
        # Wired high-order TX payload RMS cap (-17.5 dBFS 4M; -15.5 dBFS 64M; -15.0 dBFS 16M/>48k; -13.5/-13.8 dBFS mlc/256m)
        if prof.bits_per_sym >= 12 or prof.is_coded_ofdm:
            pay_seg = body[CHIRP_LEN + CHIRP_GAP : -tail_guard]
            if len(pay_seg) > 0:
                pay_rms = float(np.sqrt(np.mean(pay_seg * pay_seg)) + 1e-12)
                if tx_rms_dbfs is not None:
                    rms_db = tx_rms_dbfs
                elif is_mlc:
                    rms_db = _PAS_MLC_TX_RMS_DBFS
                elif is_256m:
                    rms_db = _PAS_256M_TX_RMS_DBFS
                elif prof.pas_mode == "64m":
                    rms_db = _PAS_SHANNON_TX_RMS_DBFS
                elif prof.pas_mode == "16m" or FS > 48_000:
                    rms_db = -15.0
                else:
                    rms_db = -17.5
                target_rms = 10.0 ** (rms_db / 20.0)
                scale = min(scale, target_rms / pay_rms)
        body = body * scale
        if use_aic_pilot:
            spv1 = _get_shannon_phy()
            pil_start = CHIRP_LEN + CHIRP_GAP
            pil_len = len(body) - pil_start
            f_pil_hz = _PAS_256M_PILOT_HZ_BASE * RATE_MULT
            t_pil = np.arange(pil_len, dtype=np.float64) / float(FS)
            pil_wave = (10.0 ** (_PAS_256M_PILOT_DBFS / 20.0)) * math.sqrt(2.0) * np.cos(2.0 * math.pi * f_pil_hz * t_pil)
            fade_n = min(128 * RATE_MULT, pil_len // 4)
            if fade_n > 0:
                rc_in = 0.5 * (1.0 - np.cos(math.pi * np.arange(fade_n, dtype=np.float64) / float(fade_n)))
                pil_wave[:fade_n] *= rc_in
                pil_wave[-fade_n:] *= rc_in[::-1]
            body[pil_start:, 0] += pil_wave
            body[pil_start:, 1] += pil_wave
            pk4_lim = 10.0 ** (_PAS_256M_TX_PK4_LIMIT_DBFS / 20.0)
            pk4_cur = spv1.true_peak_4x(body)
            if pk4_cur > pk4_lim:
                body *= pk4_lim / pk4_cur
                pk4_cur = pk4_lim
            tx_pk4_dbfs = round(float(20.0 * math.log10(pk4_cur + 1e-12)), 2)
    if tx_pk4_dbfs is None:
        tx_pk4_dbfs = _true_peak_4x_dbfs(body)
    wake_len = WARM_WAKE_TONE_LEN if warm_wake else WAKE_TONE_LEN
    wake = _to_ch(_build_wake_tone(stealth=stealth_mode, tone_samples=wake_len))
    wav = np.vstack([wake, body]) if stereo else np.concatenate([wake, body])

    encode_ms = (time.perf_counter() - t0) * 1000.0
    airtime_s = (len(wav) - len(wake)) / FS
    total_wav_s = len(wav) / FS
    payload_airtime_s = max(1e-6, (n_data_syms * (prof.n_fft + n_cp)) / FS)
    df_eff = FS / prof.n_fft
    net_wire_kbps = round((len(comp_bytes) * 8.0) / (airtime_s * 1000.0), 2)
    meta = {
        "profile": f"{prof.name}-stereo" if stereo else prof.name,
        "stereo_mimo": stereo,
        "channels": 2 if stereo else 1,
        "filename": clean_name,
        "codec": CODEC_NAMES[codec],
        "n_fft": prof.n_fft,
        "n_cp": n_cp,
        "max_qam": f"{1 << int(np.max(prof.data_bits_vec)):,}-QAM",
        "band_bins": [prof.bin_lo, prof.bin_hi],
        "band_hz": [round(prof.bin_lo * df_eff, 1), round(prof.bin_hi * df_eff, 1)],
        "raw_bytes": len(raw_bytes),
        "compressed_bytes": len(comp_bytes),
        "compression_ratio": round(len(raw_bytes) / max(1, len(comp_bytes)), 2),
        "rs_blocks": n_rs_blocks,
        "rs_stream_bytes": rs_stream_bytes_len,
        "ofdm_data_symbols": n_data_syms,
        "airtime_s": round(airtime_s, 3),
        "payload_airtime_s": round(payload_airtime_s, 3),
        "total_wav_s": round(total_wav_s, 3),
        "steady_kbps": round((len(comp_bytes) * 8.0) / (payload_airtime_s * 1000.0), 2),
        "effective_raw_kbps": round((len(raw_bytes) * 8.0) / (airtime_s * 1000.0), 2),
        "net_wire_kbps": net_wire_kbps,
        "net_air_kbps": net_wire_kbps,
        "net_wall_kbps": round((len(comp_bytes) * 8.0) / (total_wav_s * 1000.0), 2),
        "encode_ms": round(encode_ms, 1),
        "sha256": sha.hex(),
        "tx_pk4_dbfs": tx_pk4_dbfs,
        "tx_peak_4x_dbfs": tx_pk4_dbfs,
    }
    if tx_pk4_l_dbfs is not None and tx_pk4_r_dbfs is not None:
        meta["tx_pk4_l_dbfs"] = tx_pk4_l_dbfs
        meta["tx_pk4_r_dbfs"] = tx_pk4_r_dbfs
    if prof.notched_bins:
        meta["notched_bins"] = list(prof.notched_bins)
    meta["delta_mode"] = (codec == CODEC_ZSTD_DELTA)
    meta["delta_base_tag"] = delta_base_tag
    meta["delta_base_prefix"] = comp_bytes[:DELTA_PREFIX_BYTES].hex() if codec == CODEC_ZSTD_DELTA else None
    if codec == CODEC_ZSTD and _zstd_available():
        meta["zstd_dict_id"] = _zstd_frame_dict_id(comp_bytes)
    if delta_cache is not None and clean_name != "__ping__.txt":
        delta_cache.put(raw_bytes)
    return wav, meta


# =============================================================================
# 9. Receiver (Bandpassed Chirp Sync, Auto-N_CP / Band Lock, 2nd-Order PI PLL)
# =============================================================================

_CHIRP_BP_STD = signal.butter(4, [1400.0 / (FS / 2), 15000.0 / (FS / 2)], btype="bandpass", output="sos")
_CHIRP_BP_STEALTH = signal.butter(4, [14500.0 / (FS / 2), 20500.0 / (FS / 2)], btype="bandpass", output="sos")


def _find_chirp_start(rx: np.ndarray, chirp_ref: np.ndarray, stealth: bool = False) -> tuple[int, float]:
    """Bandpassed matched-filter chirp detector (immune to HVAC/fan/desk rumble)."""
    sos = _CHIRP_BP_STEALTH if stealth else _CHIRP_BP_STD
    rx_f = signal.sosfilt(sos, rx)
    corr = signal.correlate(rx_f, chirp_ref, mode="valid")
    env = np.abs(signal.hilbert(corr))
    peak_idx = int(np.argmax(env))
    peak_val = float(env[peak_idx])
    med_val = float(np.median(env) + 1e-12)
    snr_ratio = peak_val / med_val

    search_lo = max(0, peak_idx - 160 * RATE_MULT)
    pre_seg = env[search_lo : peak_idx + 1]
    hits = np.where(pre_seg >= 0.45 * peak_val)[0]
    if len(hits) > 0:
        first_hit = int(hits[0])
        loc_end = min(len(pre_seg), first_hit + 12 * RATE_MULT)
        direct_idx = search_lo + first_hit + int(np.argmax(pre_seg[first_hit:loc_end]))
    else:
        direct_idx = peak_idx
    return direct_idx, snr_ratio


def _refine_chirp_local(
    rx_mono: np.ndarray,
    approx_idx: int,
    chirp_ref: np.ndarray,
    stealth: bool = False,
    radius: int = 80,
) -> tuple[int, float]:
    """Re-detect chirp in a tight local window after coarse SCO resampling to remove Range-Doppler bias."""
    eff_rad = radius * RATE_MULT
    pad = 256 * RATE_MULT
    lo = max(0, approx_idx - eff_rad - pad)
    hi = min(len(rx_mono), approx_idx + CHIRP_LEN + eff_rad + pad)
    if hi - lo < CHIRP_LEN + 64 * RATE_MULT:
        return approx_idx, 10.0
    rel_idx, snr = _find_chirp_start(rx_mono[lo:hi], chirp_ref, stealth=stealth)
    cand = lo + rel_idx
    if abs(cand - approx_idx) <= eff_rad and snr >= 6.0:
        return cand, snr
    return approx_idx, snr


def _cp_pullback(n_cp: int) -> int:
    # Center default CP (64*RATE_MULT) at 28*RATE_MULT anti-causal samples to isolate 96-tap Kaiser-sinc SCO resampler!
    if n_cp == 64 * RATE_MULT:
        return 28 * RATE_MULT
    return min(32 * RATE_MULT, n_cp // 4)


def _extract_fft(
    rx: np.ndarray,
    sym_start: float,
    active_bins: np.ndarray,
    n_cp: int,
    n_fft: Optional[int] = None,
    pb_override: Optional[int] = None,
) -> tuple[np.ndarray, int]:
    if n_fft is None:
        n_fft = N_FFT
    pb_use = _cp_pullback(n_cp) if pb_override is None else pb_override
    fft_start = sym_start + (n_cp - pb_use)
    i0 = int(round(fft_start))
    if i0 < 0 or i0 + n_fft > len(rx):
        raise ValueError(f"RX buffer underrun at sample {i0} (len={len(rx)}, n_fft={n_fft})")
    seg = rx[i0 : i0 + n_fft]
    if n_fft in (1024, 2048, 4096, 8192, 16384, 32768):
        try:
            X = _get_shannon_phy().vdsp_rfft_c128(seg, n_fft)
        except Exception:
            X = np.fft.rfft(seg, n=n_fft)
    else:
        X = np.fft.rfft(seg, n=n_fft)
    return X[active_bins], i0


_ML_TAU_KERNEL_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _ml_fit_tau(
    obs: np.ndarray,
    weights: np.ndarray,
    k_vec: np.ndarray,
    tau_init: float,
    n_fft: Optional[int] = None,
    search_radius: float = 2.0,
) -> float:
    if n_fft is None:
        n_fft = N_FFT
    scale = 2.0 * math.pi / n_fft
    n_grid = max(81, int(round(search_radius * 40)) + 1)
    k_c = np.ascontiguousarray(k_vec, dtype=np.float64)
    ck = (int(n_fft), float(search_radius), int(k_c.shape[0]), k_c.tobytes())
    kern = _ML_TAU_KERNEL_CACHE.get(ck)
    if kern is None:
        d_grid = np.linspace(-search_radius, search_radius, n_grid)
        E = np.exp(-1j * scale * np.outer(d_grid, k_c))
        kern = (d_grid, np.ascontiguousarray(E.real), np.ascontiguousarray(E.imag))
        if len(_ML_TAU_KERNEL_CACHE) >= 32:
            _ML_TAU_KERNEL_CACHE.pop(next(iter(_ML_TAU_KERNEL_CACHE)))
        _ML_TAU_KERNEL_CACHE[ck] = kern
    d_grid, E_re, E_im = kern
    z0 = weights * obs
    if tau_init != 0.0:
        z0 = z0 * np.exp(-1j * (scale * tau_init) * k_c)
    scores = E_re @ z0.real - E_im @ z0.imag
    tau = float(tau_init + d_grid[int(np.argmax(scores))])
    wk2 = float(np.sum(weights * (k_c * k_c)) + 1e-12)
    for _ in range(3):
        res = obs * np.exp(-1j * (scale * tau) * k_c)
        ang = np.angle(res)
        d_alpha = float(np.sum(weights * k_c * ang)) / wk2
        tau += d_alpha / scale
    return tau


def _align_training_symbols(
    rx: np.ndarray,
    train_start: float,
    bins: np.ndarray,
    n_cp: int,
    n_fft: Optional[int] = None,
    pb_override: Optional[int] = None,
) -> tuple[np.ndarray, float, list[float]]:
    """Align N_TRAIN identical OFDM training symbols with progressive drift seeding (handles +-600 ppm!).
    Returns (averaged_Y_train, estimated_sample_slip_per_symbol, per_symbol_taus)."""
    if n_fft is None:
        n_fft = N_FFT
    n_sym = n_fft + n_cp
    k_vec = bins.astype(np.float64)
    Y_trains = [_extract_fft(rx, train_start + m * n_sym, bins, n_cp, n_fft=n_fft, pb_override=pb_override)[0] for m in range(N_TRAIN)]
    Y_aligned = [Y_trains[0]]
    w_tr = np.abs(Y_trains[0]) ** 2
    taus = [0.0]
    tau_step = 0.0
    for m in range(1, N_TRAIN):
        r_m = Y_trains[m] * np.conj(Y_trains[0])
        tau_m = _ml_fit_tau(r_m, w_tr, k_vec, m * tau_step, n_fft=n_fft)
        taus.append(tau_m)
        tau_step = tau_m / float(m)
        Y_aligned.append(Y_trains[m] * np.exp(-1j * (2.0 * math.pi / n_fft) * tau_m * k_vec))
    ms = np.arange(N_TRAIN, dtype=np.float64)
    slope = float(np.polyfit(ms, np.array(taus, dtype=np.float64), 1)[0])
    return np.mean(Y_aligned, axis=0), slope, taus


def _align_training_symbols_mimo(
    rx_st: np.ndarray,
    train_start: float,
    bins: np.ndarray,
    n_cp: int,
    n_fft: Optional[int] = None,
    pb_override: Optional[int] = None,
    n_tr: int = N_TRAIN,
    notched_bins: tuple[int, ...] = (),
    spur_mask_out: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, list[float]]:
    """Hadamard 2x2 MIMO channel estimation from n_tr=4 ([+T,+T]x2, [+T,-T]x2) or n_tr=2 ([+T,+T], [+T,-T]) symbols.
    Tracks individual timing offsets under low crosstalk (< -25 dB) to prevent start-of-track
    clock curvature from leaking H_LL/H_RR into H_LR/H_RL!
    Returns (H_LL, H_LR, H_RL, H_RR, tau_step, crosstalk_db, tau_tr)."""
    if n_fft is None:
        n_fft = N_FFT
    n_sym = n_fft + n_cp
    k_vec = bins.astype(np.float64)
    scale = 2.0 * math.pi / n_fft
    Y_L = [_extract_fft(rx_st[:, 0], train_start + m * n_sym, bins, n_cp, n_fft=n_fft, pb_override=pb_override)[0] for m in range(n_tr)]
    Y_R = [_extract_fft(rx_st[:, 1], train_start + m * n_sym, bins, n_cp, n_fft=n_fft, pb_override=pb_override)[0] for m in range(n_tr)]
    T = _train_freq_vector(bins, n_fft=n_fft)
    notched_loc = np.flatnonzero(np.isin(bins, notched_bins)).astype(np.int32) if notched_bins else np.empty(0, dtype=np.int32)
    valid_m = np.ones(len(bins), dtype=bool)
    if len(notched_loc) > 0:
        valid_m[notched_loc] = False

    if n_tr == 2:
        def _solve_H2(tau_vec: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
            YL0 = Y_L[0] * np.exp(-1j * scale * tau_vec[0] * k_vec)
            YL1 = Y_L[1] * np.exp(-1j * scale * tau_vec[1] * k_vec)
            YR0 = Y_R[0] * np.exp(-1j * scale * tau_vec[0] * k_vec)
            YR1 = Y_R[1] * np.exp(-1j * scale * tau_vec[1] * k_vec)
            HLL = 0.5 * (YL0 + YL1) / T
            HLR = 0.5 * (YL0 - YL1) / T
            HRL = 0.5 * (YR0 + YR1) / T
            HRR = 0.5 * (YR0 - YR1) / T
            sp = float(np.mean(np.abs(HLL[valid_m]) ** 2) + np.mean(np.abs(HRR[valid_m]) ** 2) + 1e-18)
            xp = float(np.mean(np.abs(HLR[valid_m]) ** 2) + np.mean(np.abs(HRL[valid_m]) ** 2) + 1e-18)
            return HLL, HLR, HRL, HRR, round(float(10.0 * math.log10(xp / sp)), 2)

        tau_tr = [0.0, 0.0]
        H_LL, H_LR, H_RL, H_RR, xtalk_db = _solve_H2(tau_tr)
        z_slip = Y_L[0] * np.conj(Y_L[1]) - Y_R[0] * np.conj(Y_R[1])
        if len(notched_loc) > 0:
            z_slip = z_slip.copy()
            z_slip[notched_loc] = 0.0
        grid = np.linspace(-0.5, 0.5, 201)
        scores = np.real(np.exp(1j * scale * np.outer(grid, k_vec)) @ z_slip)
        d_slip = float(grid[int(np.argmax(scores))])
        w_sl = np.abs(z_slip)
        wk2_sl = float(np.sum(w_sl * k_vec * k_vec) + 1e-12)
        for _ in range(4):
            ang_sl = np.angle(z_slip * np.exp(1j * scale * d_slip * k_vec))
            d_slip -= float(np.sum(w_sl * k_vec * ang_sl)) / (wk2_sl * scale)
        if abs(d_slip) >= 0.0005:
            tau_c = [-d_slip, 0.0]
            H_LL_c, H_LR_c, H_RL_c, H_RR_c, xt_c = _solve_H2(tau_c)
            if (xtalk_db - xt_c) >= 2.0:
                H_LL, H_LR, H_RL, H_RR, xtalk_db, tau_tr = H_LL_c, H_LR_c, H_RL_c, H_RR_c, xt_c, tau_c
        # SavGol across +-100 Hz (win=35 @ N=8192 [205 Hz], win=17 @ N=4096 [199 Hz], win=9 @ N=2048 [211 Hz]) denoises 2-sym training by +10.5 dB!
        if n_fft >= 2048 * RATE_MULT:
            sg_2tr = 35 if n_fft >= 8192 * RATE_MULT else (17 if n_fft >= 4096 * RATE_MULT else 9)
            sp_L = spur_mask_out[0] if (spur_mask_out is not None and spur_mask_out.shape == (2, len(k_vec))) else None
            sp_R = spur_mask_out[1] if (spur_mask_out is not None and spur_mask_out.shape == (2, len(k_vec))) else None
            H_LL = _smooth_channel_savgol(H_LL, k_vec, win=sg_2tr, notched_local=notched_loc, spur_mask_out=sp_L)
            H_LR = _smooth_channel_savgol(H_LR, k_vec, win=sg_2tr, notched_local=notched_loc)
            H_RL = _smooth_channel_savgol(H_RL, k_vec, win=sg_2tr, notched_local=notched_loc)
            H_RR = _smooth_channel_savgol(H_RR, k_vec, win=sg_2tr, notched_local=notched_loc, spur_mask_out=sp_R)
        return H_LL, H_LR, H_RL, H_RR, float(tau_tr[1] - tau_tr[0]), xtalk_db, tau_tr

    w01 = np.abs(Y_L[0]) ** 2 + np.abs(Y_R[0]) ** 2
    r01 = Y_L[1] * np.conj(Y_L[0]) + Y_R[1] * np.conj(Y_R[0])
    tau_01 = _ml_fit_tau(r01, w01, k_vec, 0.0, n_fft=n_fft)
    w23 = np.abs(Y_L[2]) ** 2 + np.abs(Y_R[2]) ** 2
    r23 = Y_L[3] * np.conj(Y_L[2]) + Y_R[3] * np.conj(Y_R[2])
    tau_23 = _ml_fit_tau(r23, w23, k_vec, tau_01, n_fft=n_fft)
    tau_step = 0.5 * (tau_01 + tau_23)

    def _solve_H(tau_vec: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        YL_a = [Y_L[m] * np.exp(-1j * scale * tau_vec[m] * k_vec) for m in range(N_TRAIN)]
        YR_a = [Y_R[m] * np.exp(-1j * scale * tau_vec[m] * k_vec) for m in range(N_TRAIN)]
        YLp, YLn = 0.5 * (YL_a[0] + YL_a[1]), 0.5 * (YL_a[2] + YL_a[3])
        YRp, YRn = 0.5 * (YR_a[0] + YR_a[1]), 0.5 * (YR_a[2] + YR_a[3])
        HLL = 0.5 * (YLp + YLn) / T
        HLR = 0.5 * (YLp - YLn) / T
        HRL = 0.5 * (YRp + YRn) / T
        HRR = 0.5 * (YRp - YRn) / T
        sp = float(np.mean(np.abs(HLL) ** 2) + np.mean(np.abs(HRR) ** 2) + 1e-18)
        xp = float(np.mean(np.abs(HLR) ** 2) + np.mean(np.abs(HRL) ** 2) + 1e-18)
        return HLL, HLR, HRL, HRR, round(float(10.0 * math.log10(xp / sp)), 2)

    # Exact degree-2 (constant velocity + constant acceleration) trajectory across m=0..3 using ONLY
    # identical-symbol pairs (m=0->1 and m=2->3), giving ZERO crosstalk bias at any XT level!
    # For e(m) = a*m + b*m^2: e(1)-e(0) = tau_01, e(3)-e(2) = tau_23 => e(2)-e(1) = 0.5*(tau_01 + tau_23).
    tau_tr = [0.0, tau_01, 1.5 * tau_01 + 0.5 * tau_23, 1.5 * tau_01 + 1.5 * tau_23]
    H_LL, H_LR, H_RL, H_RR, xtalk_db = _solve_H(tau_tr)

    # v0.6.5 Exact Common-Mode m=1->2 Training-Slip Solver:
    # A USB SOF clock glitch hitting specifically between m=0,1 ([+T,+T]) and m=2,3 ([+T,-T]) creates a common-mode
    # linear phase ramp e^{+j*scale*d*k} on both L and R, masquerading as -40..-25 dB crosstalk that passes untouched
    # through SavGol! Solving z = YLp*conj(YLn) - YRp*conj(YRn) recovers the exact fractional slip d to <1 ns;
    # gated strictly by >= 4.0 dB XT drop so real physical -20..-40 dB crosstalk is NEVER biased!
    YL_a = [Y_L[m] * np.exp(-1j * scale * tau_tr[m] * k_vec) for m in range(N_TRAIN)]
    YR_a = [Y_R[m] * np.exp(-1j * scale * tau_tr[m] * k_vec) for m in range(N_TRAIN)]
    YLp, YLn = 0.5 * (YL_a[0] + YL_a[1]), 0.5 * (YL_a[2] + YL_a[3])
    YRp, YRn = 0.5 * (YR_a[0] + YR_a[1]), 0.5 * (YR_a[2] + YR_a[3])
    z_slip = YLp * np.conj(YLn) - YRp * np.conj(YRn)
    grid = np.linspace(-0.5, 0.5, 201)
    scores = np.real(np.exp(1j * scale * np.outer(grid, k_vec)) @ z_slip)
    d_slip = float(grid[int(np.argmax(scores))])
    w_sl = np.abs(z_slip)
    wk2_sl = float(np.sum(w_sl * k_vec * k_vec) + 1e-12)
    for _ in range(4):
        ang_sl = np.angle(z_slip * np.exp(1j * scale * d_slip * k_vec))
        d_slip -= float(np.sum(w_sl * k_vec * ang_sl)) / (wk2_sl * scale)
    if abs(d_slip) >= 0.001:
        # Reference H to post-slip m=2,3 clock (matching header + payload!) by shifting pre-slip m=0,1 by -d_slip!
        tau_tr_cand = [tau_tr[0] - d_slip, tau_tr[1] - d_slip, tau_tr[2], tau_tr[3]]
        H_LL_c, H_LR_c, H_RL_c, H_RR_c, xt_c = _solve_H(tau_tr_cand)
        if (xtalk_db - xt_c) >= 4.0:
            H_LL, H_LR, H_RL, H_RR, xtalk_db, tau_tr = H_LL_c, H_LR_c, H_RL_c, H_RR_c, xt_c, tau_tr_cand

    return H_LL, H_LR, H_RL, H_RR, tau_step, xtalk_db, tau_tr


def _probe_header_at_cp(
    rx: np.ndarray,
    chirp_idx: int,
    n_cp: int,
    stealth: bool,
) -> tuple[dict, float, int, float]:
    """Decode only the RS-protected BPSK header assuming candidate n_cp (handles mono & stereo!).

    Returns (hdr_dict, expected_total_samples_from_chirp, n_hdr_syms, pos_after_hdr).
    """
    n_sym = N_FFT + n_cp
    hdr_prof = PROFILES["stealth"] if stealth else PROFILES["robust"]
    hdr_bins = hdr_prof.active_bins
    pilot_local = np.arange(0, len(hdr_bins), hdr_prof.pilot_step)
    data_local = np.array([i for i in range(len(hdr_bins)) if i % hdr_prof.pilot_step != 0], dtype=np.int32)
    n_data = len(data_local)
    n_pilots = len(pilot_local)
    k_abs = hdr_bins.astype(np.float64)
    k_pil = k_abs[pilot_local]

    train_start = float(chirp_idx + CHIRP_LEN + CHIRP_GAP)
    train_vec = _train_freq_vector(hdr_bins)

    # Detect stereo Hadamard training ([+T,+T] on m=0,1; [+T,-T] on m=2,3) automatically!
    # When present, header is sent [+X,+X] so exact matched channel on rx_sum = 0.5*(L+R) is Y_sum_pos / T!
    if rx.ndim == 2 and rx.shape[1] >= 2:
        rx_mono = 0.5 * (rx[:, 0] + rx[:, 1])
        Y_R0 = _extract_fft(rx[:, 1], train_start, hdr_bins, n_cp)[0]
        Y_R2 = _extract_fft(rx[:, 1], train_start + 2 * n_sym, hdr_bins, n_cp)[0]
        is_hadamard = float(np.real(np.sum(Y_R2 * np.conj(Y_R0)))) < 0.0
        if is_hadamard:
            Y_s0 = _extract_fft(rx_mono, train_start, hdr_bins, n_cp)[0]
            Y_s1 = _extract_fft(rx_mono, train_start + n_sym, hdr_bins, n_cp)[0]
            w0 = np.abs(Y_s0) ** 2
            tau_step = _ml_fit_tau(Y_s1 * np.conj(Y_s0), w0, k_abs, 0.0)
            Y_train = 0.5 * (Y_s0 + Y_s1 * np.exp(-1j * (2.0 * math.pi / N_FFT) * tau_step * k_abs))
        else:
            Y_train, tau_step, _ = _align_training_symbols(rx_mono, train_start, hdr_bins, n_cp)
    else:
        rx_mono = rx[:, 0] if rx.ndim == 2 else rx
        Y_train, tau_step, _ = _align_training_symbols(rx_mono, train_start, hdr_bins, n_cp)

    H_est = Y_train / train_vec
    H_pow_data = np.abs(H_est[data_local]) ** 2
    w_pilot = np.abs(H_est[pilot_local]) ** 2
    w_pilot_sum = float(np.sum(w_pilot) + 1e-12)

    n_hdr_syms = math.ceil((HEADER_TOTAL_BYTES * 8) / n_data)
    v_seed = float(np.clip(-tau_step, -1.2, 1.2))
    pos = train_start + N_TRAIN * (n_sym + v_seed)
    hdr_bits_list = []
    hdr_rel_list = []
    pb = _cp_pullback(n_cp)
    for sym_idx in range(n_hdr_syms):
        Y, i0_cur = _extract_fft(rx_mono, pos, hdr_bins, n_cp)
        eq = Y / (H_est + 1e-12)
        pred_tau = float(i0_cur) - (pos + (n_cp - pb))
        p_obs = eq[pilot_local] * _pilot_symbols(n_pilots, sym_idx)
        tau_ml = _ml_fit_tau(p_obs, w_pilot, k_pil, pred_tau)
        alpha_tot = 2.0 * math.pi * tau_ml / N_FFT
        p_aligned = p_obs * np.exp(-1j * alpha_tot * k_pil)
        c_est = complex(np.sum(w_pilot * p_aligned) / w_pilot_sum)
        if not (0.4 < abs(c_est) < 2.5):
            c_est = 1.0 + 0.0j
        eq_corr = (eq * np.exp(-1j * alpha_tot * k_abs)) / c_est
        evm_s = float(np.sum(w_pilot * np.abs(p_aligned / c_est - 1.0) ** 2) / w_pilot_sum)
        c_w = H_pow_data / (max(evm_s, 1e-5) * float(np.mean(w_pilot)) + 1e-12)
        b, r, _ = qam_to_bits_soft(eq_corr[data_local], 1, c_w)
        hdr_bits_list.append(b)
        hdr_rel_list.append(r)
        pos += n_sym + v_seed + float(np.clip(-(tau_ml - pred_tau), -1.5, 1.5)) * 0.5

    n_hdr_bits = HEADER_TOTAL_BYTES * 8
    hdr_bits = np.concatenate(hdr_bits_list)[:n_hdr_bits]
    hdr_rel = np.concatenate(hdr_rel_list)[:n_hdr_bits].reshape(HEADER_TOTAL_BYTES, 8).min(axis=1)
    hdr = unpack_header(np.packbits(hdr_bits).tobytes(), byte_rel=hdr_rel)
    if hdr["n_cp"] != n_cp:
        raise ValueError(f"Header CP mismatch: decoded {hdr['n_cp']} != probe {n_cp}")

    prof: ModemProfile = hdr["profile"]
    framed_len = hdr["comp_len"] + 32
    if prof.rs_nsym == 0:
        if not prof.is_pas:
            raise ValueError(f"Header profile {prof.name!r} uses rs_nsym=0 without PAS outer code")
        layout = _pas_packet_layout(prof, hdr["stereo"], framed_len)
        n_sym_dmt = prof.n_fft + n_cp
        dmt_extra_tr = _dmt_train_count(prof)
        tail_pad = (
            int(0.010 * FS) if (_is_mlc_short_reuse(prof) and hdr.get("short_tail"))
            else (int(0.05 * FS) if hdr.get("short_tail") else int(0.10 * FS))
        )
        total_needed = (
            CHIRP_LEN + CHIRP_GAP
            + (N_TRAIN + n_hdr_syms) * n_sym
            + (dmt_extra_tr + layout["n_syms"]) * n_sym_dmt
            + tail_pad
        )
    else:
        _, _, cw_lens = _rs_layout(framed_len, prof.rs_nsym)
        rs_stream_len = sum(cw_lens)
        if prof.is_coded_ofdm:
            layout = _pas_packet_layout(prof, hdr["stereo"], rs_stream_len) if prof.is_pas else _dmt_packet_layout(prof, hdr["stereo"], rs_stream_len)
            n_sym_dmt = prof.n_fft + n_cp
            dmt_extra_tr = _dmt_train_count(prof)
            total_needed = (
                CHIRP_LEN + CHIRP_GAP
                + (N_TRAIN + n_hdr_syms) * n_sym
                + (dmt_extra_tr + layout["n_syms"]) * n_sym_dmt
                + int(0.10 * FS)
            )
        else:
            n_pay_data = len(prof.data_bins)
            lanes = 2 if hdr["stereo"] else 1
            n_data_syms = math.ceil((rs_stream_len * 8) / (lanes * n_pay_data * prof.bits_per_sym))
            total_needed = CHIRP_LEN + CHIRP_GAP + (N_TRAIN + n_hdr_syms + n_data_syms) * n_sym + int(0.10 * FS)
    return hdr, float(total_needed), n_hdr_syms, pos


_SINC_OFF: Optional[np.ndarray] = None
_SINC_LUT: Optional[np.ndarray] = None


def _resample_poly_sinc_numpy(x: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Pure-NumPy 96-tap 256-phase polyphase Kaiser-sinc reference/fallback."""
    global _SINC_OFF, _SINC_LUT
    if _SINC_LUT is None:
        hw, n_ph, beta = 48, 256, 10.0
        _SINC_OFF = np.arange(-hw + 1, hw + 1, dtype=np.int64)
        phases = np.linspace(0.0, 1.0, n_ph + 1, dtype=np.float64)
        u = phases[:, None] - _SINC_OFF[None, :]
        w_arg = np.clip(1.0 - (u / hw) ** 2, 0.0, 1.0)
        win = np.i0(beta * np.sqrt(w_arg)) / float(np.i0(beta))
        lut = np.sinc(u) * win
        lut /= np.sum(lut, axis=1, keepdims=True)
        _SINC_LUT = lut
    assert _SINC_OFF is not None
    hw = len(_SINC_OFF) // 2
    n_ph = _SINC_LUT.shape[0] - 1
    xp = np.pad(x, (hw, hw + 2), mode="constant")
    out = np.empty(len(t_query), dtype=np.float64)
    chunk = 16384
    for s in range(0, len(t_query), chunk):
        tq = t_query[s : s + chunk]
        base = np.floor(tq).astype(np.int64)
        frac = (tq - base) * n_ph
        p0 = frac.astype(np.int64)
        pf = (frac - p0)[:, None]
        kern = _SINC_LUT[p0] * (1.0 - pf) + _SINC_LUT[p0 + 1] * pf
        idx = (base + hw)[:, None] + _SINC_OFF[None, :]
        out[s : s + chunk] = np.einsum("ij,ij->i", xp[idx], kern)
    return out


def _resample_poly_sinc(
    x: np.ndarray,
    t_query: np.ndarray,
    n_taps: int = 96,
    n_phases: int = 256,
    beta: float = 10.0,
) -> np.ndarray:
    """96-tap 256-phase polyphase Kaiser-sinc resampler (C99 NEON+pthread fast path, <1e-14 parity)."""
    try:
        return _get_shannon_phy().kaiser_sinc_warp_f64(
            x, t_query, n_taps=n_taps, n_phases=n_phases, beta=beta
        )
    except Exception:
        if n_taps == 96 and n_phases == 256 and abs(beta - 10.0) < 1e-9:
            return _resample_poly_sinc_numpy(x, t_query)
        raise


def _resample_poly_sinc_stereo(
    x_lr: np.ndarray,
    t_query: np.ndarray,
    n_taps: int = 96,
    n_phases: int = 256,
    beta: float = 10.0,
) -> np.ndarray:
    """Single-pass stereo (N,2) C99 NEON+pthread polyphase Kaiser-sinc resampler (~180x faster than NumPy)."""
    try:
        return _get_shannon_phy().kaiser_sinc_warp_stereo_f64(
            x_lr, t_query, n_taps=n_taps, n_phases=n_phases, beta=beta
        )
    except Exception:
        return np.column_stack([
            _resample_poly_sinc(x_lr[:, 0], t_query, n_taps=n_taps, n_phases=n_phases, beta=beta),
            _resample_poly_sinc(x_lr[:, 1], t_query, n_taps=n_taps, n_phases=n_phases, beta=beta),
        ])


def _resample_sco(rx: np.ndarray, chirp_idx: int, ppm: float) -> tuple[np.ndarray, int]:
    """Invert constant sampling-clock offset (SCO) via 96-tap Kaiser-sinc on mono or stereo (N,2) captures!"""
    pre = min(chirp_idx, 2048 * RATE_MULT)
    seg = rx[chirp_idx - pre :]
    scale = 1.0 + ppm * 1e-6
    n_out = int(math.floor((len(seg) - 1) / scale))
    t_q = np.arange(n_out, dtype=np.float64) * scale
    if seg.ndim == 2 and seg.shape[1] == 2:
        res = _resample_poly_sinc_stereo(seg, t_q)
    elif seg.ndim == 2:
        res = np.column_stack([_resample_poly_sinc(seg[:, c], t_q) for c in range(seg.shape[1])])
    else:
        res = _resample_poly_sinc(seg, t_q)
    new_chirp_idx = int(round(pre / scale))
    return res, new_chirp_idx


def _fit_whittaker_warp(
    timing_pts: list[tuple[float, float, float]],
    sym_step: int,
    cutoff_hz: float = 6.5,
    nl_floor_samples: float = 0.0025,
    high_ppm_hint: bool = False,
) -> tuple[float, float, Optional[interpolate.CubicSpline], float, float, tuple[float, float]]:
    """Fit weighted linear trend + optional bang-bang hinge + adaptive Whittaker cubic smoothing spline.
    Stays byte-faithful at cutoff_hz=6.5 Hz on smooth crystal links; opens smoothly up to 18 Hz on high-wander
    RC USB DACs and extracts exact piecewise-linear hinge c*max(0, t - t_k) at >180 ppm/sym bang-bang flips!
    timing_pts entries: (t_rel_chirp_samples, err_samples, weight).
    Returns (slope, intercept, cs_or_none, lin_res_rms, est_ppm, (hinge_t, hinge_slope))."""
    no_hinge = (0.0, 0.0)
    if len(timing_pts) < 2:
        return 0.0, 0.0, None, 0.0, 0.0, no_hinge
    arr = np.asarray(timing_pts, dtype=np.float64)
    order = np.argsort(arr[:, 0])
    t = arr[order, 0]
    y = arr[order, 1]
    w = arr[order, 2]
    w = np.clip(w / (float(np.median(w)) + 1e-12), 0.05, 5.0)

    # Deduplicate any overlapping timestamps (keep first)
    keep = np.concatenate([[True], np.diff(t) > 1.0])
    t, y, w = t[keep], y[keep], w[keep]
    if len(t) < 2 or float(t[-1] - t[0]) < 1.0:
        return 0.0, 0.0, None, 0.0, 0.0, no_hinge

    # Weighted linear trend
    sw = np.sqrt(w)
    A_lin = np.column_stack([t * sw, sw])
    coef, _, _, _ = np.linalg.lstsq(A_lin, y * sw, rcond=None)
    slope, intercept = float(coef[0]), float(coef[1])
    est_ppm = slope * 1e6
    r = y - (slope * t + intercept)

    # 3-point running median separates smooth DPLL clock wander from isolated 1-symbol USB glitches/knocks!
    d2_raw_all = np.diff(r, n=2) if len(r) >= 4 else np.zeros(1)
    has_kink = len(r) >= 5 and float(np.max(np.abs(d2_raw_all))) > 0.18
    if len(r) >= 5:
        r_pad = np.pad(r, (1, 1), mode="edge")
        r_med3 = np.median(np.vstack([r_pad[:-2], r_pad[1:-1], r_pad[2:]]), axis=0)
        jump = np.abs(r - r_med3)
        mad_j = 1.4826 * float(np.median(jump)) + 1e-9
        spike_mask = jump > max(5.0 * mad_j, 0.008)
        if has_kink:
            spike_mask[:] = False
        else:
            spike_mask[0] = False
            spike_mask[-1] = False
        lin_res_rms = float(np.sqrt(np.mean(r_med3 ** 2)))
        if np.any(spike_mask):
            w = np.where(spike_mask, 0.0, w)
            if int(np.sum(w > 0)) >= 4:
                sw2 = np.sqrt(w)
                coef2, _, _, _ = np.linalg.lstsq(np.column_stack([t * sw2, sw2]), y * sw2, rcond=None)
                slope, intercept = float(coef2[0]), float(coef2[1])
                est_ppm = slope * 1e6
                r = y - (slope * t + intercept)
                r_pad = np.pad(r, (1, 1), mode="edge")
                r_med3 = np.median(np.vstack([r_pad[:-2], r_pad[1:-1], r_pad[2:]]), axis=0)
                lin_res_rms = float(np.sqrt(np.mean(r_med3 ** 2)))
    else:
        med_r = float(np.median(r))
        mad_r = 1.4826 * float(np.median(np.abs(r - med_r))) + 1e-9
        inliers = np.abs(r - med_r) <= max(5.0 * mad_r, 0.025)
        lin_res_rms = float(np.sqrt(np.mean(r[inliers] ** 2))) if np.any(inliers) else float(np.sqrt(np.mean(r ** 2)))

    if len(t) < 5 or lin_res_rms < nl_floor_samples:
        return slope, intercept, None, lin_res_rms, est_ppm, no_hinge

    # Exact piecewise-linear bang-bang hinge extraction: y(t) = a + b*t + c*max(0, t - t_k) + smooth(t)
    # Dormant on crystal links (only runs when |d2| > 0.18 samp/sym^2 = >180 ppm/sym rate step!).
    hinge_t, hinge_slope = 0.0, 0.0
    if has_kink:
        w_h = np.where(w > 0, np.maximum(w, 0.5), 0.0)
        swh = np.sqrt(w_h)
        base_sse = float(np.sum(w_h * (r ** 2)))
        best_sse = base_sse
        best_h = None
        cands = np.linspace(float(t[1]), float(t[-2]), min(160, max(12, 4 * len(t))))
        for tk in cands:
            h_feat = np.maximum(0.0, t - tk)
            if float(np.max(h_feat)) <= 1.0 or int(np.sum(t > tk)) < 2 or int(np.sum(t < tk)) < 2:
                continue
            Ah = np.column_stack([t * swh, swh, h_feat * swh])
            ch, _, _, _ = np.linalg.lstsq(Ah, y * swh, rcond=None)
            rh = y - (ch[0] * t + ch[1] + ch[2] * h_feat)
            sse = float(np.sum(w_h * (rh ** 2)))
            if sse < best_sse:
                best_sse = sse
                best_h = (float(ch[0]), float(ch[1]), float(tk), float(ch[2]), rh)
        if best_h is not None and best_sse < 0.25 * base_sse and abs(best_h[3]) * 1e6 > 400.0:
            # Fine-refine breakpoint tk excluding the 1 symbol straddling tk (whose FFT blends pre+post rates!)
            tk0 = best_h[2]
            fine_lo = max(float(t[1]), tk0 - 1.5 * float(sym_step))
            fine_hi = min(float(t[-2]), tk0 + 1.5 * float(sym_step))
            best_ref_sse = float("inf")
            for tk in np.linspace(fine_lo, fine_hi, 61):
                h_feat = np.maximum(0.0, t - tk)
                pure_lo = t < (tk - 0.55 * float(sym_step))
                pure_hi = t > (tk + 0.55 * float(sym_step))
                if int(np.sum(pure_lo)) < 2 or int(np.sum(pure_hi)) < 2:
                    continue
                w_ref = np.where(pure_lo | pure_hi, w_h, 0.02 * w_h)
                swr = np.sqrt(w_ref)
                Ah = np.column_stack([t * swr, swr, h_feat * swr])
                ch, _, _, _ = np.linalg.lstsq(Ah, y * swr, rcond=None)
                rh = y - (ch[0] * t + ch[1] + ch[2] * h_feat)
                sse = float(np.sum(w_ref * (rh ** 2)))
                if sse < best_ref_sse:
                    best_ref_sse = sse
                    best_h = (float(ch[0]), float(ch[1]), float(tk), float(ch[2]), rh)
            slope, intercept, hinge_t, hinge_slope, r = best_h
            est_ppm = slope * 1e6
            # Return razor-sharp pure hinge on this pass (zero Whittaker corner smearing!);
            # next warp pass removes any remaining smooth DPLL wander cleanly on the straightened signal!
            t_grid = np.linspace(float(t[0]), float(t[-1]), 5)
            cs_zero = interpolate.CubicSpline(t_grid, np.zeros(5, dtype=np.float64), bc_type="natural")
            return slope, intercept, cs_zero, lin_res_rms, est_ppm, (hinge_t, hinge_slope)

    # Self-tuning cutoff: stay at 6.5 Hz on crystal links; open smoothly up to 18 Hz on high-wander RC DACs!
    eff_cut = cutoff_hz
    if high_ppm_hint and lin_res_rms > 0.003:
        eff_cut = max(eff_cut, 18.0)
    elif lin_res_rms > 0.008:
        inlier_r = r[w > 0] if int(np.sum(w > 0)) >= 4 else r
        if len(inlier_r) >= 4:
            curv_rms = float(np.sqrt(np.mean(np.diff(inlier_r, n=2) ** 2)))
            if curv_rms > 0.012:
                eff_cut = max(eff_cut, min(18.0, 6.5 + 11.5 * min(1.0, (curv_rms - 0.012) / 0.040)))

    # Pentadiagonal O(G) Whittaker smoother on uniform grid (exact -3 dB cutoff at eff_cut!)
    t0, t1 = float(t[0]), float(t[-1])
    G = int(np.clip(round((t1 - t0) / max(1.0, float(sym_step))) + 1, 5, 600))
    t_grid = np.linspace(t0, t1, G)
    dt_samp = (t1 - t0) / (G - 1)
    dt_s = dt_samp / FS
    eff_cut = min(eff_cut, 0.42 / max(dt_s, 1e-6))

    u = np.clip((t - t0) / dt_samp, 0.0, G - 1.0 - 1e-9)
    idx0 = np.floor(u).astype(np.int64)
    frac = u - idx0
    b0 = 1.0 - frac
    b1 = frac

    s_cut = math.sin(min(math.pi * eff_cut * dt_s, 1.35))
    lam_base = 1.0 / (16.0 * (s_cut ** 4))

    d2_u2 = np.zeros(G, dtype=np.float64)
    d2_u1 = np.zeros(G, dtype=np.float64)
    d2_d0 = np.zeros(G, dtype=np.float64)
    d2_d0[0 : G - 2] += 1.0
    d2_d0[1 : G - 1] += 4.0
    d2_d0[2 : G] += 1.0
    d2_u1[1 : G - 1] += -2.0
    d2_u1[2 : G] += -2.0
    d2_u2[2 : G] += 1.0

    w_cur = w.copy()
    z = np.zeros(G, dtype=np.float64)
    for _ in range(2):
        lam = lam_base * (float(np.sum(w_cur)) / G)
        diag0 = lam * d2_d0.copy()
        up1 = lam * d2_u1.copy()
        up2 = lam * d2_u2.copy()
        rhs = np.zeros(G, dtype=np.float64)

        np.add.at(diag0, idx0, w_cur * b0 * b0)
        np.add.at(diag0, idx0 + 1, w_cur * b1 * b1)
        np.add.at(up1, idx0 + 1, w_cur * b0 * b1)
        np.add.at(rhs, idx0, w_cur * b0 * r)
        np.add.at(rhs, idx0 + 1, w_cur * b1 * r)

        diag0 += 1e-9
        ab = np.vstack([up2, up1, diag0])
        z = linalg.solveh_banded(ab, rhs, lower=False)

        fit_obs = b0 * z[idx0] + b1 * z[idx0 + 1]
        res_fit = r - fit_obs
        sig = max(1.4826 * float(np.median(np.abs(res_fit))), 0.0015)
        h = np.minimum(1.0, (2.5 * sig) / (np.abs(res_fit) + 1e-12))
        w_cur = w * h

    cs = interpolate.CubicSpline(t_grid, z, bc_type="natural")
    return slope, intercept, cs, lin_res_rms, est_ppm, (hinge_t, hinge_slope)


def _resample_sco_warp(
    rx: np.ndarray,
    chirp_idx: int,
    timing_pts: list[tuple[float, float, float]],
    sym_step: int,
    fallback_ppm: float = 0.0,
    cutoff_hz: float = 6.5,
    nl_floor_samples: float = 0.0025,
    high_ppm_hint: bool = False,
) -> tuple[np.ndarray, int, float, float, bool]:
    """Invert linear + bang-bang hinge + smooth nonlinear USB DPLL clock wander via Whittaker spline + Kaiser-sinc!
    Falls back cleanly to exact linear `_resample_sco` when residual nonlinearity < nl_floor_samples.
    Returns (resampled_rx, new_chirp_idx, est_ppm, lin_res_rms, used_nonlinear)."""
    slope, intercept, cs, lin_rms, est_ppm, (hinge_t, hinge_slope) = _fit_whittaker_warp(
        timing_pts, sym_step=sym_step, cutoff_hz=cutoff_hz,
        nl_floor_samples=nl_floor_samples, high_ppm_hint=high_ppm_hint,
    )
    if len(timing_pts) < 4 and abs(fallback_ppm) > 1e-6:
        est_ppm = fallback_ppm
    if cs is None and abs(hinge_slope) < 1e-12:
        res, nc = _resample_sco(rx, chirp_idx, est_ppm)
        return res, nc, est_ppm, lin_rms, False

    pre = min(chirp_idx, 2048 * RATE_MULT)
    seg = rx[chirp_idx - pre :]
    t0, t1 = float(cs.x[0]), float(cs.x[-1])
    z0, z1 = float(cs(t0)), float(cs(t1))
    s0, s1 = float(cs(t0, 1)), float(cs(t1, 1))

    def _eval_err(t_arr: np.ndarray) -> np.ndarray:
        out = slope * t_arr + intercept
        if abs(hinge_slope) > 1e-12:
            out = out + hinge_slope * np.maximum(0.0, t_arr - hinge_t)
        mid = (t_arr >= t0) & (t_arr <= t1)
        lo = t_arr < t0
        hi = t_arr > t1
        if np.any(mid):
            out[mid] += cs(t_arr[mid])
        if np.any(lo):
            out[lo] += z0 + s0 * (t_arr[lo] - t0)
        if np.any(hi):
            out[hi] += z1 + s1 * (t_arr[hi] - t1)
        return out

    e_at_chirp = float(_eval_err(np.array([0.0]))[0])
    n_grid = np.arange(len(seg), dtype=np.float64)
    t_q = n_grid + (_eval_err(n_grid - pre) - e_at_chirp)

    valid_hi = np.where(t_q <= len(seg) - 2.0)[0]
    if len(valid_hi) < pre + N_FFT:
        res, nc = _resample_sco(rx, chirp_idx, est_ppm)
        return res, nc, est_ppm, lin_rms, False
    n_out = int(valid_hi[-1]) + 1
    t_q = t_q[:n_out]
    t_q[:pre] = np.clip(t_q[:pre], 0.0, len(seg) - 2.0)

    # Physical monotonicity & slope guard (reject non-physical >10,000 ppm swings)
    dtq = np.diff(t_q[pre:])
    if len(dtq) == 0 or float(np.min(dtq)) < 0.99 or float(np.max(dtq)) > 1.01:
        res, nc = _resample_sco(rx, chirp_idx, est_ppm)
        return res, nc, est_ppm, lin_rms, False

    if seg.ndim == 2 and seg.shape[1] == 2:
        res = _resample_poly_sinc_stereo(seg, t_q)
    elif seg.ndim == 2:
        res = np.column_stack([_resample_poly_sinc(seg[:, c], t_q) for c in range(seg.shape[1])])
    else:
        res = _resample_poly_sinc(seg, t_q)
    return res, pre, est_ppm, lin_rms, True


def _estimate_wide_ppm_candidates(rx_mono: np.ndarray, chirp_idx: int, n_cp: int, stealth: bool) -> list[float]:
    """Estimate coarse clock drift up to +-4500 ppm from m=0 -> m=1 training symbol slip!"""
    n_sym = N_FFT + n_cp
    hdr_prof = PROFILES["stealth"] if stealth else PROFILES["robust"]
    hdr_bins = hdr_prof.active_bins
    k_abs = hdr_bins.astype(np.float64)
    train_start = float(chirp_idx + CHIRP_LEN + CHIRP_GAP)
    try:
        Y0, _ = _extract_fft(rx_mono, train_start, hdr_bins, n_cp)
        Y1, _ = _extract_fft(rx_mono, train_start + n_sym, hdr_bins, n_cp)
    except ValueError:
        return []
    r01 = Y1 * np.conj(Y0)
    w01 = np.abs(Y0) ** 2
    scale = 2.0 * math.pi / N_FFT
    # +-6.0 samples/symbol covers +-4680 ppm @ CP=256 and +-5680 ppm @ CP=32!
    grid = np.linspace(-6.0, 6.0, 241)
    scores = np.real(np.exp(-1j * scale * np.outer(grid, k_abs)) @ (w01 * r01))
    tau = float(grid[int(np.argmax(scores))])
    wk2 = float(np.sum(w01 * (k_abs * k_abs)) + 1e-12)
    for _ in range(3):
        ang = np.angle(r01 * np.exp(-1j * scale * tau * k_abs))
        tau += float(np.sum(w01 * k_abs * ang)) / (wk2 * scale)
    ppm = (-tau / n_sym) * 1e6
    return [ppm] if 200.0 <= abs(ppm) <= 4500.0 else []


def _probe_header_any_cp(
    rx: np.ndarray,
    chirp_idx: int,
    cp_candidates: list[int],
    stealth: bool,
    allow_wide_ppm: bool = True,
) -> tuple[dict, float, int, float, int, float]:
    """Probe header across candidate N_CPs, with automatic +-4500 ppm hardened fallback!
    Returns (hdr, needed, n_hdr_syms, pos_after_hdr, n_cp, coarse_ppm_needed)."""
    last_err: Optional[Exception] = None
    for cand_cp in cp_candidates:
        try:
            hdr, needed, n_hs, pos_h = _probe_header_at_cp(rx, chirp_idx, cand_cp, stealth=stealth)
            return hdr, needed, n_hs, pos_h, cand_cp, 0.0
        except Exception as e:
            last_err = e
    if allow_wide_ppm:
        rx_mono = rx.mean(axis=1) if rx.ndim > 1 else rx
        chirp_ref = _build_chirp(15200.0, 19500.0) if stealth else _build_chirp(CHIRP_F0, CHIRP_F1)
        # Slice only first ~1.5s post-chirp for fast header rescue!
        end_s = min(len(rx), chirp_idx + int(1.8 * FS))
        rx_head = rx[:end_s]
        resampled_cache: list[tuple[float, np.ndarray, int]] = []
        for cand_cp in cp_candidates:
            seen_for_cp: list[float] = []
            for ppm_c in _estimate_wide_ppm_candidates(rx_mono, chirp_idx, cand_cp, stealth):
                if any(abs(ppm_c - p) < 150.0 for p in seen_for_cp):
                    continue
                seen_for_cp.append(ppm_c)
                hit = next((item for item in resampled_cache if abs(ppm_c - item[0]) < 40.0), None)
                if hit is not None:
                    use_ppm, rx_fix, new_c = hit
                else:
                    rx_fix, new_c = _resample_sco(rx_head, chirp_idx, ppm_c)
                    rx_fix_m = rx_fix.mean(axis=1) if rx_fix.ndim > 1 else rx_fix
                    new_c, _ = _refine_chirp_local(rx_fix_m, new_c, chirp_ref, stealth=stealth)
                    use_ppm = ppm_c
                    resampled_cache.append((use_ppm, rx_fix, new_c))
                try:
                    hdr, needed, n_hs, pos_h = _probe_header_at_cp(rx_fix, new_c, cand_cp, stealth=stealth)
                    # Scale needed length back into original RX timebase (+1% safety)
                    needed_orig = needed * (1.0 + abs(use_ppm) * 1e-6) + float(int(0.05 * FS))
                    return hdr, needed_orig, n_hs, pos_h, cand_cp, use_ppm
                except Exception as e:
                    last_err = e
    raise ValueError(f"Failed to decode header across N_CP={tuple(cp_candidates)}: {last_err}")


def _extract_header_timing_pts(
    rx: np.ndarray,
    is_stereo: bool,
    train_start: float,
    n_cp: int,
    n_hdr_syms: int,
    chirp_idx: int,
    stealth: bool,
    H_mono: Optional[np.ndarray] = None,
    H_mimo: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    h_bins: Optional[np.ndarray] = None,
    v_seed: float = 0.0,
) -> list[tuple[float, float, float]]:
    """Measure header symbol pilot timing right between training m=3 and data ds=0 (crucial for short clips!)."""
    if h_bins is None or n_hdr_syms <= 0:
        return []
    hdr_prof = PROFILES["stealth"] if stealth else PROFILES["robust"]
    hdr_bins = hdr_prof.active_bins
    if int(hdr_bins[0]) < int(h_bins[0]) or int(hdr_bins[-1]) > int(h_bins[-1]):
        return []
    off = int(hdr_bins[0]) - int(h_bins[0])
    sl = slice(off, off + len(hdr_bins))
    h_pil_loc = np.arange(0, len(hdr_bins), hdr_prof.pilot_step)
    k_pil = hdr_bins[h_pil_loc].astype(np.float64)
    n_sym = N_FFT + n_cp
    pb = _cp_pullback(n_cp)
    i0_ref = int(round(train_start + (n_cp - pb)))
    scale = 2.0 * math.pi / N_FFT
    out: list[tuple[float, float, float]] = []
    pos = train_start + N_TRAIN * (n_sym + v_seed)
    try:
        if is_stereo and H_mimo is not None:
            HLL, HLR, HRL, HRR = (arr[sl] for arr in H_mimo)
            det = HLL * HRR - HLR * HRL
            det = np.where(np.abs(det) < 1e-12, 1e-12 + 0.0j, det)
            W00, W01, W10, W11 = HRR / det, -HLR / det, -HRL / det, HLL / det
            wL = (1.0 / (np.abs(W00) ** 2 + np.abs(W01) ** 2 + 1e-18))[h_pil_loc]
            wR = (1.0 / (np.abs(W10) ** 2 + np.abs(W11) ** 2 + 1e-18))[h_pil_loc]
            w_tot = wL + wR
            for hs in range(n_hdr_syms):
                YL, i0_cur = _extract_fft(rx[:, 0], pos, hdr_bins, n_cp)
                YR, _ = _extract_fft(rx[:, 1], pos, hdr_bins, n_cp)
                pred_tau = float(i0_cur) - (pos + (n_cp - pb))
                p_ref = _pilot_symbols(len(h_pil_loc), hs)
                pL = (W00 * YL + W01 * YR)[h_pil_loc] * p_ref
                pR = (W10 * YL + W11 * YR)[h_pil_loc] * p_ref
                p_j = (wL * pL + wR * pR) / (w_tot + 1e-18)
                tau_ml = _ml_fit_tau(p_j, w_tot, k_pil, pred_tau)
                rot = np.exp(-1j * scale * tau_ml * k_pil)
                cL = complex(np.sum(wL * pL * rot) / (float(np.sum(wL)) + 1e-12))
                cR = complex(np.sum(wR * pR * rot) / (float(np.sum(wR)) + 1e-12))
                if not (0.4 < abs(cL) < 2.5):
                    cL = 1.0 + 0.0j
                if not (0.4 < abs(cR) < 2.5):
                    cR = 1.0 + 0.0j
                evm_h = 0.5 * (
                    float(np.sum(wL * np.abs((pL * rot) / cL - 1.0) ** 2) / (float(np.sum(wL)) + 1e-12))
                    + float(np.sum(wR * np.abs((pR * rot) / cR - 1.0) ** 2) / (float(np.sum(wR)) + 1e-12))
                )
                if evm_h < 0.35 and abs(tau_ml - pred_tau) <= 1.5:
                    exp_i0 = float(i0_ref) + (N_TRAIN + hs) * n_sym
                    out.append(((exp_i0 + 0.5 * N_FFT) - float(chirp_idx), (float(i0_cur) - tau_ml) - exp_i0, 1.0 / max(evm_h, 1e-4)))
                pos += n_sym + v_seed + float(np.clip(-(tau_ml - pred_tau), -1.5, 1.5)) * 0.5
        elif H_mono is not None:
            rx_m = rx.mean(axis=1) if rx.ndim > 1 else rx
            Hm = H_mono[sl]
            w_p = np.abs(Hm[h_pil_loc]) ** 2
            w_sum = float(np.sum(w_p) + 1e-12)
            for hs in range(n_hdr_syms):
                Y, i0_cur = _extract_fft(rx_m, pos, hdr_bins, n_cp)
                pred_tau = float(i0_cur) - (pos + (n_cp - pb))
                p_obs = (Y / (Hm + 1e-12))[h_pil_loc] * _pilot_symbols(len(h_pil_loc), hs)
                tau_ml = _ml_fit_tau(p_obs, w_p, k_pil, pred_tau)
                rot = np.exp(-1j * scale * tau_ml * k_pil)
                c_e = complex(np.sum(w_p * p_obs * rot) / w_sum)
                if not (0.4 < abs(c_e) < 2.5):
                    c_e = 1.0 + 0.0j
                evm_h = float(np.sum(w_p * np.abs((p_obs * rot) / c_e - 1.0) ** 2) / w_sum)
                if evm_h < 0.35 and abs(tau_ml - pred_tau) <= 1.5:
                    exp_i0 = float(i0_ref) + (N_TRAIN + hs) * n_sym
                    out.append(((exp_i0 + 0.5 * N_FFT) - float(chirp_idx), (float(i0_cur) - tau_ml) - exp_i0, 1.0 / max(evm_h, 1e-4)))
                pos += n_sym + v_seed + float(np.clip(-(tau_ml - pred_tau), -1.5, 1.5)) * 0.5
    except ValueError:
        pass
    return out


def _interp_from_pilots_mimo(
    H_p: np.ndarray,
    k_p: np.ndarray,
    k_all: np.ndarray,
    ref_dphi: Optional[float] = None,
) -> np.ndarray:
    """Delay-de-rotated natural cubic spline interpolation of a 2x2 MIMO matrix entry from pilot bins -> all bins.
    Recovers smooth wired crosstalk H_LR / H_RL to <-75 dB purely from orthogonal data pilots (zero training/data bias!).
    Optional ref_dphi (rad/bin from dense H_LL) prevents phase-wrapping aliasing when dk >= 32 (e.g. pilot_step=64)."""
    if ref_dphi is not None:
        dphi = float(ref_dphi)
    else:
        w = np.abs(H_p[:-1]) * np.abs(H_p[1:])
        dk = float(k_p[1] - k_p[0])
        dphi = float(np.angle(np.sum(w * H_p[1:] * np.conj(H_p[:-1])))) / max(dk, 1.0)
    rot_p = np.exp(-1j * dphi * (k_p - k_all[0]))
    rot_a = np.exp(-1j * dphi * (k_all - k_all[0]))
    Hf = H_p * rot_p
    cs_re = interpolate.CubicSpline(k_p, np.real(Hf), bc_type="natural", extrapolate=True)
    cs_im = interpolate.CubicSpline(k_p, np.imag(Hf), bc_type="natural", extrapolate=True)
    return (cs_re(k_all) + 1j * cs_im(k_all)) * np.conj(rot_a)


def _interp_notched_derotated(
    H: np.ndarray, k_abs: np.ndarray, notched_local: Optional[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Delay-de-rotate H and interpolate notched bins strictly after de-rotation (zero spur smear & zero phase-chord sag)."""
    n_h = len(H)
    has_notch = notched_local is not None and len(notched_local) > 0
    w = np.abs(H[:-1]) * np.abs(H[1:])
    if has_notch:
        valid = np.ones(n_h, dtype=bool)
        valid[notched_local] = False
        w = np.where(valid[:-1] & valid[1:], w, 0.0)
    dphi = float(np.angle(np.sum(w * H[1:] * np.conj(H[:-1]))))
    rot = np.exp(-1j * dphi * (k_abs - k_abs[0]))
    Hf = (H * rot).copy()
    if has_notch:
        v_idx = np.flatnonzero(valid)
        if len(v_idx) >= 2:
            kn_n = k_abs[notched_local]
            kn_v = k_abs[v_idx]
            Hf[notched_local] = (
                np.interp(kn_n, kn_v, np.real(Hf[v_idx]))
                + 1j * np.interp(kn_n, kn_v, np.imag(Hf[v_idx]))
            )
    return Hf, rot


def _smooth_channel_savgol(
    H: np.ndarray,
    k_abs: np.ndarray,
    win: int = 7,
    notched_local: Optional[np.ndarray] = None,
    spur_mask_out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Delay-de-rotated quadratic Savitzky-Golay frequency denoiser for wired Line-IN channels.
    Removes bulk linear phase slope (delay) first, interpolates any notched spur bins strictly
    after de-rotation, pre-screens isolated single-bin tonal spur spikes (>= -30.5 dBc) via
    5-bin local median before SavGol (prevents win=17 smearing across +-16 neighbors while
    staying 100% bit-exact on clean channels), and applies polyorder=2 SavGol preserving
    amplitude & group delay to <-70 dB!"""
    if len(H) < max(win + 2, 16):
        return H
    Hf, rot = _interp_notched_derotated(H, k_abs, notched_local)
    # Median pre-screen against isolated un-notched tonal spurs (zero-op on clean channels!)
    if len(Hf) >= 16:
        re_f = np.real(Hf)
        im_f = np.imag(Hf)
        med_re = signal.medfilt(re_f, kernel_size=5)
        med_im = signal.medfilt(im_f, kernel_size=5)
        med_h = med_re + 1j * med_im
        dev = np.abs(Hf - med_h)
        med_abs = np.abs(med_h)
        mad = float(np.median(dev[2:-2]))
        thr = np.maximum(9.0 * mad, 0.03 * med_abs)
        spur_ix = np.flatnonzero(dev > thr)
        # Never mask interior band edges (first/last 2 bins) or >2% of band (avoids masking real passband edges)
        spur_ix = spur_ix[(spur_ix >= 2) & (spur_ix < len(Hf) - 2)]
        if 0 < len(spur_ix) <= max(4, len(Hf) // 50):
            if spur_mask_out is not None and len(spur_mask_out) == len(Hf):
                spur_mask_out[spur_ix] = True
            valid = np.ones(len(Hf), dtype=bool)
            valid[spur_ix] = False
            v_idx = np.flatnonzero(valid)
            if len(v_idx) >= 2:
                Hf = Hf.copy()
                kn_v = k_abs[v_idx]
                kn_s = k_abs[spur_ix]
                Hf[spur_ix] = (
                    np.interp(kn_s, kn_v, re_f[v_idx])
                    + 1j * np.interp(kn_s, kn_v, im_f[v_idx])
                )
    re_s = signal.savgol_filter(np.real(Hf), window_length=win, polyorder=2)
    im_s = signal.savgol_filter(np.imag(Hf), window_length=win, polyorder=2)
    return (re_s + 1j * im_s) * np.conj(rot)


def _dd_hermite_nlc(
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
    n_hdr_syms: int,
    n_fft: Optional[int] = None,
    mem_taps: tuple[int, ...] = (-1, 0, 1),
    pre_teq_YL: Optional[list[np.ndarray]] = None,
    pre_teq_YR: Optional[list[np.ndarray]] = None,
    W_teq_L: Optional[np.ndarray] = None,
    W_teq_R: Optional[np.ndarray] = None,
    include_cross_mem: bool = False,
    extra_YL: Optional[list[np.ndarray]] = None,
    extra_YR: Optional[list[np.ndarray]] = None,
    extra_pre_YL: Optional[list[np.ndarray]] = None,
    extra_pre_YR: Optional[list[np.ndarray]] = None,
    extra_out: Optional[list] = None,
    pre_out: Optional[list] = None,
    slm_pil_L: Optional[list[np.ndarray]] = None,
    slm_pil_R: Optional[list[np.ndarray]] = None,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Data-Free 4x Anti-Aliased Pilot-Fit Orthogonal Hermite Memory-Polynomial NLC (RX-only).
    - Evaluates He2..He5 (+ L/R cross-IMD) at 4x oversampling (alias-free up to 5th order inside pay_bins,
      exact fractional-sample shift invariance after SCO resampling!).
    - When pre-FFT TEQ is active (pre_teq_YL/YR + W_teq_L/R supplied), evaluates the ADC polynomial on the
      exact pre-TEQ waveform and propagates through W_teq(f) so a deep TEQ DC notch never breaks ADC NLC!
    - Fits strictly on the known orthogonal pilot bins in frequency domain (zero hard-slicing self-cancellation
      even when 0/N LDPC codewords decoded!).
    - Evaluates basis only on <=32 fit symbols first (P1 work elimination: <6 ms on linear hardware!),
      applying full-packet cancellation only if pilot residual drops >= 0.35 dB."""
    if n_fft is None:
        n_fft = N_FFT
    n_syms = len(raw_YL)
    if n_syms < 12:
        return raw_YL, raw_YR, 0.0

    med_e = max(float(np.median(evms)), 1e-8)
    clean_ds = [ds for ds in range(n_syms) if evms[ds] <= max(3.0 * med_e, 1e-4)]
    if len(clean_ds) < 10:
        return raw_YL, raw_YR, 0.0
    n_pil = len(pilot_local)
    pil_bins = pay_bins[pilot_local]
    max_fit = (64 if n_pil < 16 else 32) if n_fft <= 1024 else 20
    if len(clean_ds) > max_fit:
        step = len(clean_ds) / float(max_fit)
        fit_ds = [clean_ds[int(i * step)] for i in range(max_fit)]
    else:
        fit_ds = clean_ds

    os_fac = 4 if n_fft <= 2048 else 2
    n_os = n_fft * os_fac
    n_fit = len(fit_ds)
    eff_mem_taps = (0,) if (n_pil < 16 and (include_cross_mem or (pre_teq_YL is not None))) else mem_taps

    def _to_os_td(raw_Y_list: list[np.ndarray], idxs: list[int]) -> np.ndarray:
        F_pad = np.zeros((len(idxs), n_os // 2 + 1), dtype=np.complex128)
        for ii, ds in enumerate(idxs):
            F_pad[ii, pay_bins] = raw_Y_list[ds] * float(os_fac)
        return np.fft.irfft(F_pad, n=n_os, axis=1)

    use_teq_src = (pre_teq_YL is not None) and (pre_teq_YR is not None) and (W_teq_L is not None) and (W_teq_R is not None)
    src_YL = pre_teq_YL if use_teq_src else raw_YL
    src_YR = pre_teq_YR if use_teq_src else raw_YR
    assert src_YL is not None and src_YR is not None

    y_fit_L = _to_os_td(src_YL, fit_ds)
    y_fit_R = _to_os_td(src_YR, fit_ds)
    res_pL = np.empty((n_fit, n_pil), dtype=np.complex128)
    res_pR = np.empty((n_fit, n_pil), dtype=np.complex128)
    pL_fit = np.empty((n_fit, n_pil), dtype=np.float64)
    pR_fit = np.empty((n_fit, n_pil), dtype=np.float64)
    rot_fit = np.empty((n_fit, n_pil), dtype=np.complex128)
    for fi, ds in enumerate(fit_ds):
        s_i = n_hdr_syms + ds
        pL = _pilot_symbols(n_pil, s_i * 2)
        pR = _pilot_symbols(n_pil, s_i * 2 + 1)
        if slm_pil_L is not None and slm_pil_R is not None:
            pL = pL * slm_pil_L[ds]
            pR = pR * slm_pil_R[ds]
        pL_fit[fi] = pL
        pR_fit[fi] = pR
        rot_fit[fi] = rots[ds][pilot_local]
        rot_p = np.conj(rot_fit[fi])
        res_pL[fi] = raw_YL[ds][pilot_local] - (HLL[pilot_local] * pL + HLR[pilot_local] * pR) * cL[ds] * rot_p
        res_pR[fi] = raw_YR[ds][pilot_local] - (HRL[pilot_local] * pL + HRR[pilot_local] * pR) * cR[ds] * rot_p

    sig_L = float(np.std(y_fit_L) + 1e-12)
    sig_R = float(np.std(y_fit_R) + 1e-12)
    k_pil_f = pil_bins.astype(np.float64)

    def _hermite_basis(u_m: np.ndarray, u_c: np.ndarray) -> np.ndarray:
        cols = []
        for m in eff_mem_taps:
            um = np.roll(u_m, m * os_fac, axis=-1) if m != 0 else u_m
            um2 = um * um
            cols.append((um2 - 1.0) / math.sqrt(2.0))
            cols.append((um * (um2 - 3.0)) / math.sqrt(6.0))
            cols.append((um2 * um2 - 6.0 * um2 + 3.0) / math.sqrt(24.0))
            cols.append((um * (um2 * um2 - 10.0 * um2 + 15.0)) / math.sqrt(120.0))
        if use_teq_src or include_cross_mem:
            # Include 4x cross-memory Volterra terms so hot-drive cross-memory IMD cancels on known pilots too!
            u0 = u_m
            u0_2 = u0 * u0
            um1 = np.roll(u0, -os_fac, axis=-1)
            up1 = np.roll(u0, +os_fac, axis=-1)
            cols.append(u0 * (um1 * um1 - 1.0) / math.sqrt(2.0))
            cols.append(u0 * (up1 * up1 - 1.0) / math.sqrt(2.0))
            cols.append(um1 * (u0_2 - 1.0) / math.sqrt(2.0))
            cols.append(up1 * (u0_2 - 1.0) / math.sqrt(2.0))
        cols.append(u_m * u_c)
        cols.append(((u_m * u_m - 1.0) * u_c) / math.sqrt(2.0))
        return np.stack(cols, axis=-1)

    def _fit_lane(
        u_m_fit: np.ndarray, u_c_fit: np.ndarray, res_pil: np.ndarray,
        H_p: np.ndarray, p_fit: np.ndarray, c_list: list[complex], W_pil: Optional[np.ndarray],
    ) -> tuple[Optional[np.ndarray], float]:
        Phi_fit = _hermite_basis(u_m_fit, u_c_fit)
        P = Phi_fit.shape[-1]
        Phi_f = np.fft.rfft(Phi_fit, n=n_os, axis=1)[:, pil_bins, :] / float(os_fac)
        if W_pil is not None:
            Phi_f = Phi_f * W_pil[None, :, None]
        if n_pil < 16:
            # Exact (I - P_c,tau) orthogonal projection on sparse pilots eliminates 2.5/(2*n_pil) ~16% shrinkage!
            w_p = np.abs(H_p) ** 2
            w_sum = float(np.sum(w_p) + 1e-18)
            kc = k_pil_f - float(np.sum(w_p * k_pil_f)) / w_sum
            wk2 = float(np.sum(w_p * kc * kc) + 1e-18)
            c_arr = np.asarray([c_list[ds] for ds in fit_ds], dtype=np.complex128)[:, None]
            scale_e = (rot_fit * p_fit) / (H_p[None, :] * c_arr + 1e-18)
            b_eq = res_pil * scale_e
            A_eq = Phi_f * scale_e[:, :, None]

            def _proj_ct(Z: np.ndarray) -> np.ndarray:
                Z = Z - np.sum(w_p[None, :] * Z, axis=1, keepdims=True) / w_sum
                sl = np.sum((w_p * kc)[None, :] * Z.imag, axis=1, keepdims=True) / wk2
                return Z - 1j * sl * kc[None, :]

            b_p = _proj_ct(b_eq)
            A_p = np.stack([_proj_ct(A_eq[:, :, pi]) for pi in range(P)], axis=-1)
            sw = np.sqrt(w_p)[None, :]
            A_c = (A_p * sw[:, :, None]).reshape(-1, P)
            b_c = (b_p * sw).reshape(-1)
        else:
            A_c = Phi_f.reshape(-1, P)
            b_c = res_pil.reshape(-1)
        A_r = np.vstack([A_c.real, A_c.imag])
        b_r = np.concatenate([b_c.real, b_c.imag])
        AtA = A_r.T @ A_r
        reg_scale = 1e-5 if (use_teq_src or include_cross_mem) else 1e-3
        reg = reg_scale * float(np.mean(np.diag(AtA)) + 1e-18)
        theta = np.linalg.solve(AtA + reg * np.eye(P), A_r.T @ b_r)
        var_b = float(np.mean(b_r * b_r) + 1e-18)
        var_a = float(np.mean((b_r - A_r @ theta) ** 2) + 1e-18)
        g_db = 10.0 * math.log10(var_b / var_a)
        if g_db < 0.35:
            return None, 0.0
        return theta, g_db

    thL, gL = _fit_lane(
        y_fit_L / sig_L, y_fit_R / sig_R, res_pL, HLL[pilot_local], pL_fit, cL,
        W_teq_L[pilot_local] if use_teq_src and W_teq_L is not None else None,
    )
    thR, gR = _fit_lane(
        y_fit_R / sig_R, y_fit_L / sig_L, res_pR, HRR[pilot_local], pR_fit, cR,
        W_teq_R[pilot_local] if use_teq_src and W_teq_R is not None else None,
    )
    if thL is None and thR is None:
        return raw_YL, raw_YR, 0.0

    # Apply fitted anti-aliased Hermite polynomial cancellation across all symbols
    all_idx = list(range(n_syms))
    y_all_L = _to_os_td(src_YL, all_idx)
    y_all_R = _to_os_td(src_YR, all_idx)
    uL_all = y_all_L / sig_L
    uR_all = y_all_R / sig_R

    pre_new_L = list(src_YL) if (use_teq_src and pre_out is not None) else None
    pre_new_R = list(src_YR) if (use_teq_src and pre_out is not None) else None

    if thL is not None:
        nl_L = np.einsum("ijp,p->ij", _hermite_basis(uL_all, uR_all), thL)
        NL_fL_raw = np.fft.rfft(nl_L, n=n_os, axis=1)[:, pay_bins] / float(os_fac)
        if use_teq_src and W_teq_L is not None:
            NL_fL = NL_fL_raw * W_teq_L[None, :]
            if pre_new_L is not None:
                pre_new_L = [src_YL[ds] - NL_fL_raw[ds] for ds in range(n_syms)]
        else:
            NL_fL = NL_fL_raw
        new_YL = [raw_YL[ds] - NL_fL[ds] for ds in range(n_syms)]
    else:
        new_YL = raw_YL

    if thR is not None:
        nl_R = np.einsum("ijp,p->ij", _hermite_basis(uR_all, uL_all), thR)
        NL_fR_raw = np.fft.rfft(nl_R, n=n_os, axis=1)[:, pay_bins] / float(os_fac)
        if use_teq_src and W_teq_R is not None:
            NL_fR = NL_fR_raw * W_teq_R[None, :]
            if pre_new_R is not None:
                pre_new_R = [src_YR[ds] - NL_fR_raw[ds] for ds in range(n_syms)]
        else:
            NL_fR = NL_fR_raw
        new_YR = [raw_YR[ds] - NL_fR[ds] for ds in range(n_syms)]
    else:
        new_YR = raw_YR

    if use_teq_src and pre_out is not None and pre_new_L is not None and pre_new_R is not None:
        pre_out[:] = [pre_new_L, pre_new_R]

    if extra_YL is not None and extra_YR is not None and extra_out is not None and len(extra_YL) > 0:
        n_ex = len(extra_YL)
        ex_src_L = extra_pre_YL if (use_teq_src and extra_pre_YL is not None and len(extra_pre_YL) == n_ex) else extra_YL
        ex_src_R = extra_pre_YR if (use_teq_src and extra_pre_YR is not None and len(extra_pre_YR) == n_ex) else extra_YR
        ex_idx = list(range(n_ex))
        uL_ex = _to_os_td(ex_src_L, ex_idx) / sig_L
        uR_ex = _to_os_td(ex_src_R, ex_idx) / sig_R
        out_ex_preL = list(ex_src_L)
        out_ex_preR = list(ex_src_R)
        if thL is not None:
            nl_exL = np.einsum("ijp,p->ij", _hermite_basis(uL_ex, uR_ex), thL)
            NL_exfL_raw = np.fft.rfft(nl_exL, n=n_os, axis=1)[:, pay_bins] / float(os_fac)
            if use_teq_src and W_teq_L is not None:
                NL_exfL = NL_exfL_raw * W_teq_L[None, :]
                out_ex_preL = [ex_src_L[i] - NL_exfL_raw[i] for i in range(n_ex)]
            else:
                NL_exfL = NL_exfL_raw
            out_exL = [extra_YL[i] - NL_exfL[i] for i in range(n_ex)]
        else:
            out_exL = list(extra_YL)
        if thR is not None:
            nl_exR = np.einsum("ijp,p->ij", _hermite_basis(uR_ex, uL_ex), thR)
            NL_exfR_raw = np.fft.rfft(nl_exR, n=n_os, axis=1)[:, pay_bins] / float(os_fac)
            if use_teq_src and W_teq_R is not None:
                NL_exfR = NL_exfR_raw * W_teq_R[None, :]
                out_ex_preR = [ex_src_R[i] - NL_exfR_raw[i] for i in range(n_ex)]
            else:
                NL_exfR = NL_exfR_raw
            out_exR = [extra_YR[i] - NL_exfR[i] for i in range(n_ex)]
        else:
            out_exR = list(extra_YR)
        extra_out[:] = [out_exL, out_exR, out_ex_preL, out_ex_preR]

    return new_YL, new_YR, round(0.5 * (gL + gR), 2)


def _estimate_calibrated_nvar(
    pil_e2: np.ndarray,
    gl_flags: np.ndarray,
    evm_lane: np.ndarray,
    k_pil: np.ndarray,
    k_data: np.ndarray,
    fallback_nvar: np.ndarray,
    n_fft: Optional[int] = None,
    H_pow_pil: Optional[np.ndarray] = None,
    H_pow_data: Optional[np.ndarray] = None,
    pilots_frozen: bool = False,
) -> np.ndarray:
    """Calibrated post-EQ per-symbol per-carrier noise variance with upward-only per-band spike guard.
    - Fixes 1/|H|^2 double-counting by interpolating true post-EQ pilot MSE directly (exact physical units).
    - On sparse pilots (pilot_step >= 32) with H_pow supplied, interpolates pre-EQ noise PSD (sm * H_pow_pil)
      in log domain and divides by dense H_pow_data so sharp 14-26 dB TEQ edge rolloffs are tracked exactly!
    - Computes unbiased clean spectral floor over non-glitch, non-burst symbols (<= 2.0 * median MSE).
    - Applies an upward-only per-symbol, per-band spike multiplier max(1.0, row_slice_ratio) across
      frequency slices so 2-3 pilot chi^2 downward swings never make LLRs overconfident, while low-frequency
      transients and both-lane -51 dB bursts cleanly soft-erase the affected band!
    """
    if n_fft is None:
        n_fft = N_FFT
    _, n_pil = pil_e2.shape
    clean_idx = np.flatnonzero(~gl_flags)
    if len(clean_idx) < 4:
        out = fallback_nvar.copy()
        if np.any(gl_flags):
            out[gl_flags] = 1.0
        return out

    med_evm = max(float(np.median(evm_lane[clean_idx])), 1e-8)
    base_idx = clean_idx[evm_lane[clean_idx] <= max(2.0 * med_evm, 1e-6)]
    if len(base_idx) < 4:
        base_idx = clean_idx
    # Unbiased Bessel DOF correction for sparse pilots (<16 pilots/ch: cL/cR + tau_ml consume ~2.5 of 2*n_pil real DOFs;
    # when Pass-1 AIC-warped pas-256m froze timing & phase and only tracked 1 real gain scalar per lane, only 1.0 DOF!).
    dof_used = 1.0 if pilots_frozen else 2.5
    dof_corr = (2.0 * n_pil) / max(2.0 * n_pil - dof_used, 1.0) if n_pil < 16 else 1.0
    prof_p = np.maximum(np.mean(pil_e2[base_idx], axis=0) * dof_corr, 1e-8)
    is_sparse_p = (len(k_pil) >= 2) and (float(k_pil[1] - k_pil[0]) >= 32.0)
    is_ultra_sparse = (len(k_pil) >= 2) and (float(k_pil[1] - k_pil[0]) >= 128.0)
    if n_pil >= 3 and not is_sparse_p:
        kern = np.array([0.25, 0.50, 0.25], dtype=np.float64)
        sm = np.convolve(np.pad(prof_p, 1, mode="edge"), kern, mode="valid")[:n_pil]
    else:
        sm = prof_p
    if is_sparse_p and n_pil >= 2:
        # When 1-pole IIR + TEQ is active on ultra-sparse pilots (e.g. N=8192 pstep=512 -> 3 kHz pilot spacing),
        # IIR+TEQ scales signal and noise identically so post-EQ sm is smooth (+-1.5 dB), whereas |H|^2 swings 12+ dB
        # across the 3 kHz gap and would create a -9 dB fake erasure cliff if divided out!
        # Also interpolate in log(k) so 1/f + AC-coupling edge noise at pilot 0 (187.5 Hz) follows physical log-f slope
        # instead of linearly dragging 0.75-3.0 kHz down by -3 dB, with empirical-Bayes shrinkage on short packets!
        if H_pow_pil is not None and H_pow_data is not None and not is_ultra_sparse:
            # Interpolate smooth pre-EQ noise PSD in log domain, then divide by exact dense |H_eff(f)|^2!
            pre_p = np.maximum(sm * H_pow_pil, 1e-18)
            clean_f = np.maximum(np.exp(np.interp(k_data, k_pil, np.log(pre_p))) / (H_pow_data + 1e-18), 1e-8)
        elif is_ultra_sparse:
            med_in = float(np.median(sm[1:])) if n_pil >= 3 else float(np.median(sm))
            w_emp = float(len(base_idx)) / (float(len(base_idx)) + 12.0)
            sm_eb = np.clip(w_emp * sm + (1.0 - w_emp) * med_in, 0.70 * med_in, 2.20 * med_in)
            clean_f = np.maximum(np.exp(np.interp(np.log(np.maximum(k_data, 1.0)), np.log(np.maximum(k_pil, 1.0)), np.log(sm_eb))), 1e-8)
            sm = sm_eb
        else:
            clean_f = np.maximum(np.exp(np.interp(k_data, k_pil, np.log(sm))), 1e-8)
    else:
        clean_f = np.maximum(np.interp(k_data, k_pil, sm), 1e-8)

    ratios = (pil_e2 * dof_corr) / (sm[None, :] + 1e-12)
    whole_r = np.maximum(1.0, np.mean(ratios, axis=1))
    out = clean_f[None, :] * whole_r[:, None]

    if FS >= 192_000:
        cuts_hz = (3000.0, 22000.0, 45000.0, 70000.0)
    elif FS >= 96_000:
        cuts_hz = (3000.0, 22000.0, 36000.0)
    else:
        cuts_hz = (3000.0, 17250.0)
    k_cuts = [0.0] + [hz * n_fft / FS for hz in cuts_hz] + [float(n_fft)]
    slices = tuple(
        (
            (k_pil >= k_cuts[i]) & (k_pil < k_cuts[i + 1]),
            (k_data >= k_cuts[i]) & (k_data < k_cuts[i + 1]),
        )
        for i in range(len(k_cuts) - 1)
    )
    for p_mask, d_mask in slices:
        if int(np.sum(p_mask)) >= 2 and bool(np.any(d_mask)):
            r_sl = np.maximum(1.0, np.mean(ratios[:, p_mask], axis=1))
            out[:, d_mask] = clean_f[None, d_mask] * r_sl[:, None]

    if np.any(gl_flags):
        out[gl_flags] = 1.0
    return out


def _estimate_calibrated_nvar_vpil(
    all_e2: np.ndarray,
    pil_e2: np.ndarray,
    gl_flags: np.ndarray,
    evm_lane: np.ndarray,
    k_abs: np.ndarray,
    k_pil: np.ndarray,
    data_local: np.ndarray,
    fallback_nvar: np.ndarray,
    n_fft: Optional[int] = None,
    verified: bool = False,
    H_pow_pil: Optional[np.ndarray] = None,
    H_pow_data: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pass-2 all-bin virtual-pilot noise variance estimator for sparse pilots (pilot_step >= 32).
    Resolves sharp band-edge SNR transitions (e.g. 187-750 Hz AC-pole skirt & 22.1-22.9 kHz Nyquist rolloff)
    that 8 sparse pilots cannot interpolate, while preserving upward-only true-pilot burst/knock gating
    and guarding unverified hard-sliced passes with the pre-EQ H_pow-scaled pilot floor."""
    if n_fft is None:
        n_fft = N_FFT
    clean_idx = np.flatnonzero(~gl_flags)
    if len(clean_idx) < 4:
        out = fallback_nvar.copy()
        if np.any(gl_flags):
            out[gl_flags] = 1.0
        return out

    med_evm = max(float(np.median(evm_lane[clean_idx])), 1e-8)
    base_idx = clean_idx[evm_lane[clean_idx] <= max(2.0 * med_evm, 1e-6)]
    if len(base_idx) < 4:
        base_idx = clean_idx

    # Cushion when X_vp includes unverified hard-sliced CWs; anchor median to unbiased true pilots (pil_e2)
    # including 2x2 MIMO DD-CE in-sample DOF loss (n/(n-2)) + sparse-pilot DOF so 256M-QAM / 64M-QAM half-cell
    # decision-boundary censoring never creates +2.1 dB overconfident LLRs on short packets!
    trunc_pad = 1.00 if verified else 1.35
    dd_dof = float(len(base_idx)) / max(float(len(base_idx)) - 2.0, 1.0) if (not verified and len(base_idx) < 40) else 1.0
    dof_p = (2.0 * len(k_pil)) / max(2.0 * len(k_pil) - 2.5, 1.0) if len(k_pil) < 16 else 1.0
    prof_all = np.maximum(np.mean(all_e2[base_idx], axis=0) * trunc_pad * dd_dof, 1e-8)
    prof_p = np.maximum(np.mean(pil_e2[base_idx], axis=0) * dd_dof * dof_p, 1e-8)
    if not verified:
        pil_true_med = float(np.median(prof_p))
        all_raw_med = float(np.median(prof_all)) + 1e-18
        if pil_true_med > all_raw_med:
            prof_all = prof_all * min(3.5, pil_true_med / all_raw_med)
    if len(prof_all) >= 5:
        kern5 = np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float64)
        sm_all = np.convolve(np.pad(prof_all, 2, mode="edge"), kern5, mode="valid")[: len(prof_all)]
    else:
        sm_all = prof_all
    clean_d = np.maximum(sm_all[data_local], 1e-8)

    is_ultra_sparse = (len(k_pil) >= 2) and (float(k_pil[1] - k_pil[0]) >= 128.0)
    if not verified and len(k_pil) >= 2 and H_pow_pil is not None and H_pow_data is not None and not is_ultra_sparse:
        dof_p = (2.0 * len(k_pil)) / max(2.0 * len(k_pil) - 2.5, 1.0) if len(k_pil) < 16 else 1.0
        pre_p = np.maximum(prof_p * dof_p * H_pow_pil, 1e-18)
        pil_floor = np.maximum(np.exp(np.interp(k_abs[data_local], k_pil, np.log(pre_p))) / (H_pow_data + 1e-18), 1e-8)
        clean_d = np.maximum(clean_d, pil_floor * 0.85)
    pil_ratios = pil_e2 / (prof_p[None, :] + 1e-12)
    all_ratios = (all_e2 * trunc_pad) / (sm_all[None, :] + 1e-12)
    whole_r = np.maximum(1.0, np.maximum(np.mean(all_ratios, axis=1), np.mean(pil_ratios, axis=1)))
    out = clean_d[None, :] * whole_r[:, None]

    k_data = k_abs[data_local]
    if FS >= 192_000:
        cuts_hz = (3000.0, 22000.0, 45000.0, 70000.0)
    elif FS >= 96_000:
        cuts_hz = (3000.0, 22000.0, 36000.0)
    else:
        cuts_hz = (3000.0, 17250.0)
    k_cuts = [0.0] + [hz * n_fft / FS for hz in cuts_hz] + [float(n_fft)]
    for i in range(len(k_cuts) - 1):
        a_mask = (k_abs >= k_cuts[i]) & (k_abs < k_cuts[i + 1])
        p_mask = (k_pil >= k_cuts[i]) & (k_pil < k_cuts[i + 1])
        d_mask = (k_data >= k_cuts[i]) & (k_data < k_cuts[i + 1])
        if int(np.sum(a_mask)) >= 4 and bool(np.any(d_mask)):
            r_all_sl = np.mean(all_ratios[:, a_mask], axis=1)
            if int(np.sum(p_mask)) >= 2:
                r_sl = np.maximum(1.0, np.maximum(r_all_sl, np.mean(pil_ratios[:, p_mask], axis=1)))
            else:
                r_sl = np.maximum(1.0, r_all_sl)
            out[:, d_mask] = clean_d[None, d_mask] * r_sl[:, None]

    if np.any(gl_flags):
        out[gl_flags] = 1.0
    return out


def _decode_dmt_payload(
    rx: np.ndarray,
    rx_mono_view: np.ndarray,
    prof: ModemProfile,
    is_stereo: bool,
    n_cp: int,
    train_start: float,
    train_bins: np.ndarray,
    pay_offset: int,
    dmt_train_start: float,
    chirp_idx: int,
    n_hdr_syms: int,
    rs_stream_len: int,
    allow_sco_abort: bool = False,
    sco_pass: int = 0,
    stealth: bool = False,
    high_ppm_hint: bool = False,
    aic_pilot: bool = False,
    frozen_cws_ext: Optional[dict[int, tuple]] = None,
) -> tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    float,
    float,
    list[tuple[float, float, float]],
    list[float],
    Optional[float],
    int,
    float,
    Optional[tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], list[float], int, Optional[float], Optional[tuple[int, int, float]]]],
    Optional[np.ndarray],
    Optional[tuple[int, int, float]],
    float,
    int,
    float,
]:
    """Decode v1.1a+ Coded OFDM (DMT-MLCM OR 4M/16M/64M/256M Prefix-PAS + C99 QC-LDPC) with 32-tap TEQ + Auto-pb + Virtual-Pilot DD-CE + 187.5 Hz MF Warp + Volterra NLC!"""
    n_fft = prof.n_fft
    n_sym = n_fft + n_cp
    pay_bins = prof.active_bins
    pilot_local = np.arange(0, len(pay_bins), prof.pilot_step)
    data_local = prof.data_local_idx
    notched_local = prof.notched_local_idx
    valid_non_notch_local = (
        np.flatnonzero(~np.isin(np.arange(len(pay_bins), dtype=np.int32), notched_local)).astype(np.int32)
        if len(notched_local) > 0
        else np.arange(len(pay_bins), dtype=np.int32)
    )
    n_pay_data = len(data_local)
    n_pay_pilots = len(pilot_local)
    k_abs = pay_bins.astype(np.float64)
    k_pil = k_abs[pilot_local]
    scale_k = 2.0 * math.pi / n_fft
    pb = _cp_pullback(n_cp)

    is_mlc = prof.is_mlc
    is_256m = prof.pas_mode in ("256m", "mlc", "mlc2")
    is_v1_sp = prof.pas_mode in ("64m", "256m", "mlc", "mlc2")
    reuse_tr = (n_fft == N_FFT)
    reuse_2x = _is_mlc_short_reuse(prof)
    tr_fft = N_FFT if reuse_2x else n_fft
    tr_n_sym = tr_fft + n_cp
    n_tr_dmt = N_TRAIN if (reuse_tr or reuse_2x) else _dmt_train_count(prof)
    can_reuse_or_256m = reuse_tr or is_256m
    eff_tr_start = train_start if (reuse_tr or reuse_2x) else dmt_train_start
    data_sym_offset = 0 if reuse_2x else ((N_TRAIN + n_hdr_syms) if reuse_tr else n_tr_dmt)
    i0_ref = int(round(eff_tr_start + (n_cp - pb)))
    i0_ref_data = int(round(dmt_train_start + (n_cp - pb))) if reuse_2x else i0_ref
    tr_notched_bins = tuple(sorted(set(b // 2 for b in prof.notched_bins))) if (reuse_2x and prof.notched_bins) else prof.notched_bins

    layout = (
        dict(_pas_packet_layout(prof, is_stereo, rs_stream_len))
        if prof.is_pas
        else _dmt_packet_layout(prof, is_stereo, rs_stream_len)
    )
    if prof.is_pas:
        layout.pop("mlc2_spur_mask", None)
    n_data_syms = layout["n_syms"]
    g_pre = _dmt_bin_power_gain(prof) if prof.is_dmt else np.ones(len(pay_bins), dtype=np.float64)
    g_tr_mult = g_pre if reuse_tr else np.ones(len(pay_bins), dtype=np.float64)
    if reuse_tr:
        T_vec = _train_freq_vector(train_bins)[pay_offset : pay_offset + len(pay_bins)]
    else:
        T_vec = _train_freq_vector(pay_bins, n_fft=n_fft)

    frozen_cws: Optional[dict[int, tuple]] = (
        frozen_cws_ext if (frozen_cws_ext is not None and prof.is_pas) else ({} if prof.is_pas else None)
    )

    def _decode_grid(eq_g: np.ndarray, nv_g: np.ndarray, max_iter: int = 30, need_xhat: bool = True):
        if prof.is_pas:
            d_loc: dict = {}
            b, r, c, er, xh, ok_c, av_it = _pas_decode_symbols(
                eq_g, nv_g, layout, max_iter=max_iter, frozen_cws=frozen_cws,
                diag_out=d_loc, need_xhat=need_xhat,
            )
            return b, r, c, er, xh, (
                ok_c, layout["n_cws"], round(av_it, 1),
                int(d_loc.get("chase1_salvaged", 0)),
                d_loc.get("chase1_band_hist"),
                int(d_loc.get("rs_s2_fixes", 0)),
                int(d_loc.get("s2_erased_bins", 0)),
                int(d_loc.get("s2_erased_syms", 0)),
            )
        b, r, c, xh = _dmt_mlcm_decode_symbols(eq_g, nv_g, layout)
        return b, r, c, None, xh, None

    def _assemble_timing_pts(
        tau_tr: list[float],
        data_pts: list[tuple[float, float, float]],
        hdr_pts: Optional[list[tuple[float, float, float]]] = None,
    ) -> list[tuple[float, float, float]]:
        w_med = float(np.median([p[2] for p in data_pts])) if data_pts else 1.0
        # If Hadamard m=1->2 slip recovery caught a step jump, omit pre-slip m=0,1 so Whittaker never smears a step!
        m_start = 0
        if len(tau_tr) >= 4:
            step_jump = abs((tau_tr[2] - tau_tr[1]) - 0.5 * ((tau_tr[1] - tau_tr[0]) + (tau_tr[3] - tau_tr[2])))
            if step_jump > 0.005:
                m_start = 2
        tr_pts = [
            ((float(i0_ref) + m * tr_n_sym + 0.5 * tr_fft) - float(chirp_idx), -float(tau_tr[m]), 1.5 * w_med)
            for m in range(m_start, len(tau_tr))
        ]
        return tr_pts + (hdr_pts or []) + data_pts

    ppm_abort_thr = 0.8 if sco_pass == 0 else 1.2
    nl_abort_thr = 0.0025 if sco_pass == 0 else 0.0008

    def _tr_boundary_res(tau_tr: list[float]) -> float:
        """Peak residual timing error on the (post-slip) training block — catches Whittaker left-boundary
        curvature lag that gets diluted in global lin_res_rms on long 1 MB+ packets!"""
        if len(tau_tr) < 4:
            return 0.0
        step_jump = abs((tau_tr[2] - tau_tr[1]) - 0.5 * ((tau_tr[1] - tau_tr[0]) + (tau_tr[3] - tau_tr[2])))
        if step_jump > 0.005:
            return abs(tau_tr[3] - tau_tr[2])
        return max(abs(x) for x in tau_tr)

    if not is_stereo:
        Y_tr_raw = [_extract_fft(rx_mono_view, eff_tr_start + m * n_sym, pay_bins, n_cp, n_fft=n_fft)[0] for m in range(N_TRAIN)]
        Y_tr_avg, tau_step, tau_tr = _align_training_symbols(rx_mono_view, eff_tr_start, pay_bins, n_cp, n_fft=n_fft)
        Y_tr_al = [Y_tr_raw[m] * np.exp(-1j * scale_k * tau_tr[m] * k_abs) for m in range(N_TRAIN)]
        H_est = (Y_tr_avg / T_vec) * g_tr_mult
        v_pll = float(np.clip(-tau_step, -1.5, 1.5))
        pos = dmt_train_start if reuse_tr else (eff_tr_start + N_TRAIN * (n_sym + v_pll))
        sym_idx = n_hdr_syms
        raw_Y: list[np.ndarray] = []
        raw_i0: list[int] = []
        raw_pred_tau: list[float] = []
        data_timing_pts: list[tuple[float, float, float]] = []

        slm_tbl_m = _mlc_slm_tables(prof)
        slm_idx_m: list[int] = [0] * n_data_syms

        def _eq_pass_mono(H_cur: np.ndarray, collect_raw: bool) -> tuple[np.ndarray, np.ndarray, list[float], list[np.ndarray], list[complex], int]:
            nonlocal pos, v_pll, sym_idx
            H_pow = np.abs(H_cur) ** 2
            w_pil = H_pow[pilot_local]
            w_pil_sum = float(np.sum(w_pil) + 1e-12)
            H_pow_d = H_pow[data_local]
            eq_arr = np.empty((n_data_syms, n_pay_data), dtype=np.complex128)
            nvar_arr = np.empty((n_data_syms, n_pay_data), dtype=np.float64)
            pil_e2_all = np.empty((n_data_syms, n_pay_pilots), dtype=np.float64)
            gl_flags = np.zeros(n_data_syms, dtype=bool)
            evm_lane = np.empty(n_data_syms, dtype=np.float64)
            evms: list[float] = []
            rots: list[np.ndarray] = []
            cs_list: list[complex] = []
            knocks = 0
            evm_base: Optional[float] = None
            for ds in range(n_data_syms):
                s_i = n_hdr_syms + ds
                if collect_raw:
                    Y, i0_cur = _extract_fft(rx_mono_view, pos, pay_bins, n_cp, n_fft=n_fft)
                    pred_tau = float(i0_cur) - (pos + (n_cp - pb))
                    raw_Y.append(Y)
                    raw_i0.append(i0_cur)
                    raw_pred_tau.append(pred_tau)
                else:
                    Y, i0_cur, pred_tau = raw_Y[ds], raw_i0[ds], raw_pred_tau[ds]
                eq = Y / (H_cur + 1e-12)
                p_obs = eq[pilot_local] * _pilot_symbols(n_pay_pilots, s_i)
                m_slm = 0
                if slm_tbl_m is not None:
                    m_slm = _detect_slm_idx(p_obs, w_pil, k_pil, pred_tau, scale_k, slm_tbl_m[0])
                    p_obs = p_obs * slm_tbl_m[0][m_slm]
                    slm_idx_m[ds] = m_slm
                tau_ml = _ml_fit_tau(p_obs, w_pil, k_pil, pred_tau, n_fft=n_fft)
                d_dt = tau_ml - pred_tau
                rot_pil = np.exp(-1j * scale_k * tau_ml * k_pil)
                rot_all = np.exp(-1j * scale_k * tau_ml * k_abs)
                p_al = p_obs * rot_pil
                c_est = complex(np.sum(w_pil * p_al) / w_pil_sum)
                if not (0.4 < abs(c_est) < 2.5):
                    c_est = 1.0 + 0.0j
                p_err2 = np.abs(p_al / c_est - 1.0) ** 2
                evm_s = float(np.sum(w_pil * p_err2) / w_pil_sum)
                evms.append(evm_s)
                pil_e2_all[ds] = p_err2
                evm_lane[ds] = evm_s
                is_gl = False
                if evm_base is None:
                    evm_base = max(evm_s, 1e-6)
                elif evm_s > max(5.0 * evm_base, 0.0001) or abs(d_dt) > 1.5:
                    is_gl = True
                    knocks += 1
                else:
                    evm_base = 0.85 * evm_base + 0.15 * max(evm_s, 1e-6)
                gl_flags[ds] = is_gl
                if collect_raw:
                    is_cat = (evm_s >= 0.65) or (abs(d_dt) > 1.5)
                    if not is_cat:
                        exp_i0 = float(i0_ref) + (data_sym_offset + ds) * n_sym
                        t_rel = (exp_i0 + 0.5 * n_fft) - float(chirp_idx)
                        data_timing_pts.append((t_rel, (float(i0_cur) - tau_ml) - exp_i0, 1.0 / max(evm_s, 1e-4)))
                    if is_cat or (is_gl and sco_pass > 0):
                        pos += n_sym + v_pll
                    else:
                        err_p = float(np.clip(-d_dt, -1.5, 1.5))
                        v_pll = float(np.clip(v_pll + 0.06 * err_p, -1.5, 1.5))
                        pos = pos + 0.45 * err_p + n_sym + v_pll
                eq_c = (eq * rot_all) / c_est
                eq_arr[ds] = (eq_c[data_local] * np.conj(slm_tbl_m[1][m_slm])) if slm_tbl_m is not None else eq_c[data_local]
                nv_sym = max(evm_s, 1e-7) * (float(np.mean(w_pil)) / (H_pow_d + 1e-12))
                nvar_arr[ds] = nv_sym * (1000.0 if is_gl else 1.0)
                rots.append(rot_all)
                cs_list.append(c_est)
            nvar_arr = _estimate_calibrated_nvar(
                pil_e2_all, gl_flags, evm_lane, k_pil, k_abs[data_local], nvar_arr, n_fft=n_fft,
                H_pow_pil=w_pil, H_pow_data=H_pow_d,
            )
            return eq_arr, nvar_arr, evms, rots, cs_list, knocks

        eq1, nv1, evms1, rots1, cs1, knocks = _eq_pass_mono(H_est, collect_raw=True)
        hdr_pts_m = (
            _extract_header_timing_pts(
                rx, False, train_start, n_cp, n_hdr_syms, chirp_idx, stealth,
                H_mono=(Y_tr_avg / T_vec), h_bins=pay_bins, v_seed=float(np.clip(-tau_step, -1.5, 1.5)),
            )
            if reuse_tr
            else []
        )
        timing_pts = _assemble_timing_pts(tau_tr, data_timing_pts, hdr_pts=hdr_pts_m)
        _, _, _, lin_res_rms, est_ppm, _ = _fit_whittaker_warp(timing_pts, sym_step=n_sym, high_ppm_hint=high_ppm_hint)
        if len(timing_pts) < 5 and abs(tau_step) > 1e-6:
            est_ppm = (-tau_step / n_sym) * 1e6
        if allow_sco_abort and (abs(est_ppm) > ppm_abort_thr or lin_res_rms >= nl_abort_thr or _tr_boundary_res(tau_tr) >= 0.0025):
            return None, None, None, est_ppm, lin_res_rms, timing_pts, evms1, None, knocks, 0.0, None, None, None, 0.0, pb, 0.0

        p1_it_m = 40 if is_v1_sp else 20
        p2_it_m = 80 if is_v1_sp else 35
        bits, rel, csi, erased, X_hat, ldpc_meta = _decode_grid(eq1, nv1, max_iter=p1_it_m)
        dd_gain_db = 0.0
        pre_dd_fb = None
        if n_data_syms >= 4:
            med_e1 = max(float(np.median(evms1)), 1e-7)
            num = np.zeros(len(pay_bins), dtype=np.complex128)
            den = np.zeros(len(pay_bins), dtype=np.float64)
            w_tr = 1.0 / med_e1
            for m in range(N_TRAIN):
                num += w_tr * Y_tr_al[m] * np.conj(T_vec)
                den += w_tr * (np.abs(T_vec) ** 2)
            for ds in range(n_data_syms):
                if evms1[ds] > max(5.0 * med_e1, 0.0001):
                    continue
                w_d = 1.0 / max(evms1[ds], 1e-7)
                Xf = np.zeros(len(pay_bins), dtype=np.complex128)
                if slm_tbl_m is not None:
                    m_dm = slm_idx_m[ds]
                    Xf[pilot_local] = _pilot_symbols(n_pay_pilots, n_hdr_syms + ds) * slm_tbl_m[0][m_dm]
                    Xf[data_local] = X_hat[ds] * slm_tbl_m[1][m_dm]
                else:
                    Xf[pilot_local] = _pilot_symbols(n_pay_pilots, n_hdr_syms + ds)
                    Xf[data_local] = X_hat[ds]
                Xf = Xf * g_tr_mult
                Ya = (raw_Y[ds] * rots1[ds]) / cs1[ds]
                num += w_d * Ya * np.conj(Xf)
                den += w_d * (np.abs(Xf) ** 2)
            H_ch_dd = _smooth_channel_savgol(num / (den + 1e-18), k_abs, notched_local=notched_local) if reuse_tr else (num / (den + 1e-18))
            H_dd = H_ch_dd * g_tr_mult
            eq2, nv2, evms2, _, _, knocks2 = _eq_pass_mono(H_dd, collect_raw=False)
            if float(np.median(evms2)) <= float(np.median(evms1)) * 1.05:
                pre_dd_fb = (bits, rel, csi, erased, evms1, knocks, None, ldpc_meta)
                dd_gain_db = round(float(10.0 * math.log10((float(np.median(evms1)) + 1e-12) / (float(np.median(evms2)) + 1e-12))), 2)
                bits, rel, csi, erased, _, ldpc_meta = _decode_grid(eq2, nv2, max_iter=p2_it_m)
                evms1 = evms2
                knocks = knocks2
        return bits, rel, csi, est_ppm, lin_res_rms, timing_pts, evms1, None, knocks, dd_gain_db, pre_dd_fb, erased, ldpc_meta, 0.0, pb, 0.0

    # True Stereo 2x2 MIMO DMT-MLCM / PAS-LDPC + 32-tap TEQ + Auto-pb + Virtual-Pilot DD-CE + 187.5 Hz MF Warp + Volterra NLC!
    rx_work = rx
    teq_gain_db = 0.0
    if is_256m and not reuse_tr:
        # Fine +-24 sample integer alignment on first training symbol removes causal _CHIRP_BP_STD group-delay offset!
        if reuse_2x:
            T_al0 = _train_freq_vector(train_bins, n_fft=N_FFT)
            F_t0 = np.zeros(N_FFT // 2 + 1, dtype=np.complex128)
            F_t0[train_bins] = T_al0
            t0_u = np.fft.irfft(F_t0, n=N_FFT)
        else:
            F_t0 = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
            F_t0[pay_bins] = T_vec
            t0_u = np.fft.irfft(F_t0, n=n_fft)
        t0_ref = np.concatenate([t0_u[-n_cp:], t0_u])
        rad_t = 48 * RATE_MULT
        c_base = int(round(eff_tr_start))
        s_lo = max(0, c_base - rad_t)
        s_hi = min(len(rx_work), c_base + tr_n_sym + rad_t)
        if s_hi - s_lo >= tr_n_sym + 2:
            cL0 = np.abs(signal.correlate(rx_work[s_lo:s_hi, 0], t0_ref, mode="valid"))
            cR0 = np.abs(signal.correlate(rx_work[s_lo:s_hi, 1], t0_ref, mode="valid"))
            c_tot = cL0 + cR0
            pk_i = int(np.argmax(c_tot))
            if float(c_tot[pk_i]) > 6.0 * (float(np.median(c_tot)) + 1e-12):
                delta_t = (s_lo + pk_i) - c_base
                if abs(delta_t) <= rad_t:
                    eff_tr_start = float(c_base + delta_t)
                    if reuse_2x:
                        dmt_train_start = float(dmt_train_start + delta_t)
                    i0_ref = int(round(eff_tr_start + (n_cp - pb)))
                    i0_ref_data = int(round(dmt_train_start + (n_cp - pb))) if reuse_2x else i0_ref

    tr_bins_call = train_bins if (reuse_tr or reuse_2x) else pay_bins

    def _align_mimo_tr_pay(rx_src: np.ndarray, pb_ov: Optional[int] = None):
        tr_sp_m = np.zeros((2, len(tr_bins_call)), dtype=bool) if (prof.pas_mode == "mlc2" and not reuse_2x and not reuse_tr) else None
        HLL_f, HLR_f, HRL_f, HRR_f, t_step_c, xt_c, t_tr_c = _align_training_symbols_mimo(
            rx_src, eff_tr_start, tr_bins_call, n_cp, n_fft=tr_fft, pb_override=pb_ov,
            n_tr=n_tr_dmt, notched_bins=tr_notched_bins, spur_mask_out=tr_sp_m,
        )
        if prof.pas_mode == "mlc2":
            if tr_sp_m is not None and np.any(tr_sp_m):
                layout["mlc2_spur_mask"] = tr_sp_m[:, data_local].copy()
            else:
                layout.pop("mlc2_spur_mask", None)
        if reuse_2x:
            hLL, hLR, hRL, hRR = _interp_h_1024_to_2048_mimo(
                HLL_f, HLR_f, HRL_f, HRR_f, tr_bins_call, pay_bins,
                notched_bins_2=prof.notched_bins, scale_mag=math.sqrt(float(n_fft) / float(N_FFT)),
            )
            hLL = hLL * g_tr_mult
            hLR = hLR * g_tr_mult
            hRL = hRL * g_tr_mult
            hRR = hRR * g_tr_mult
        elif reuse_tr:
            sl_tr = slice(pay_offset, pay_offset + len(pay_bins))
            hLL = HLL_f[sl_tr] * g_tr_mult
            hLR = HLR_f[sl_tr] * g_tr_mult
            hRL = HRL_f[sl_tr] * g_tr_mult
            hRR = HRR_f[sl_tr] * g_tr_mult
        else:
            hLL, hLR, hRL, hRR = HLL_f, HLR_f, HRL_f, HRR_f
        return HLL_f, HLR_f, HRL_f, HRR_f, hLL, hLR, hRL, hRR, t_step_c, xt_c, t_tr_c

    if reuse_2x:
        Y_L_tr_raw = []
        Y_R_tr_raw = []
    else:
        Y_L_tr_raw = [_extract_fft(rx_work[:, 0], eff_tr_start + m * n_sym, pay_bins, n_cp, n_fft=n_fft)[0] for m in range(n_tr_dmt)]
        Y_R_tr_raw = [_extract_fft(rx_work[:, 1], eff_tr_start + m * n_sym, pay_bins, n_cp, n_fft=n_fft)[0] for m in range(n_tr_dmt)]
    H_LL_f, H_LR_f, H_RL_f, H_RR_f, H_LL, H_LR, H_RL, H_RR, tau_step, xtalk_db, tau_tr = _align_mimo_tr_pay(rx_work)
    Y_L_tr_al = [] if reuse_2x else [Y_L_tr_raw[m] * np.exp(-1j * scale_k * tau_tr[m] * k_abs) for m in range(n_tr_dmt)]
    Y_R_tr_al = [] if reuse_2x else [Y_R_tr_raw[m] * np.exp(-1j * scale_k * tau_tr[m] * k_abs) for m in range(n_tr_dmt)]

    v_pll = (
        0.0
        if (is_256m and aic_pilot and abs(tau_step) < 0.005)
        else float(np.clip(-tau_step * (float(n_sym) / float(tr_n_sym)), -1.5, 1.5))
    )
    pos = dmt_train_start if (reuse_tr or reuse_2x) else (eff_tr_start + n_tr_dmt * (n_sym + v_pll))
    raw_YL: list[np.ndarray] = []
    raw_YR: list[np.ndarray] = []
    raw_i0: list[int] = []
    raw_pred_tau: list[float] = []
    data_timing_pts = []
    wide_max_rad = min(8.0, 0.45 * n_fft / max(prof.pilot_step, 1))

    def _eq_pass_mimo(
        HLL: np.ndarray, HLR: np.ndarray, HRL: np.ndarray, HRR: np.ndarray, collect_raw: bool,
        yL_override: Optional[list[np.ndarray]] = None,
        yR_override: Optional[list[np.ndarray]] = None,
        X_vp: Optional[np.ndarray] = None,
        vp_verified: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[float], list[np.ndarray], list[complex], list[complex], int]:
        nonlocal pos, v_pll
        det = HLL * HRR - HLR * HRL
        det = np.where(np.abs(det) < 1e-12, 1e-12 + 0.0j, det)
        W00, W01, W10, W11 = HRR / det, -HLR / det, -HRL / det, HLL / det
        H_pow_L = 1.0 / (np.abs(W00) ** 2 + np.abs(W01) ** 2 + 1e-18)
        H_pow_R = 1.0 / (np.abs(W10) ** 2 + np.abs(W11) ** 2 + 1e-18)
        w_pL, w_pR = H_pow_L[pilot_local], H_pow_R[pilot_local]
        w_pL_sum, w_pR_sum = float(np.sum(w_pL) + 1e-12), float(np.sum(w_pR) + 1e-12)
        w_p_tot = w_pL + w_pR
        H_pow_Ld, H_pow_Rd = H_pow_L[data_local], H_pow_R[data_local]
        mean_pL, mean_pR = float(np.mean(w_pL)), float(np.mean(w_pR))

        use_vpil = (X_vp is not None) and (not collect_raw) and (prof.pilot_step >= 32)
        eq_arr = np.empty((n_data_syms * 2, n_pay_data), dtype=np.complex128)
        nvar_arr = np.empty((n_data_syms * 2, n_pay_data), dtype=np.float64)
        pil_e2_L = np.empty((n_data_syms, n_pay_pilots), dtype=np.float64)
        pil_e2_R = np.empty((n_data_syms, n_pay_pilots), dtype=np.float64)
        all_e2_L = np.empty((n_data_syms, len(pay_bins)), dtype=np.float64) if use_vpil else None
        all_e2_R = np.empty((n_data_syms, len(pay_bins)), dtype=np.float64) if use_vpil else None
        gl_flags = np.zeros(n_data_syms, dtype=bool)
        evm_L_arr = np.empty(n_data_syms, dtype=np.float64)
        evm_R_arr = np.empty(n_data_syms, dtype=np.float64)
        evms: list[float] = []
        rots: list[np.ndarray] = []
        cL_list: list[complex] = []
        cR_list: list[complex] = []
        knocks = 0
        evm_base: Optional[float] = None
        consec_slips = 0

        n_frozen_syms = 0
        raw_dt_froz = np.zeros(n_data_syms, dtype=np.float64)
        froz_mask = np.zeros(n_data_syms, dtype=bool)
        pL_raw_froz: list[Optional[np.ndarray]] = [None] * n_data_syms
        pR_raw_froz: list[Optional[np.ndarray]] = [None] * n_data_syms
        slm_tbl_loc = _mlc_slm_tables(prof)
        # Track-1 C99 vDSP_fft_zroptD + NEON 12T batch RFFT+MIMO precompute when symbol grid is fixed
        # (falls back seamlessly per-symbol if PLL ever shifts pos away from the precomputed i0!).
        pre_i0_arr: Optional[np.ndarray] = None
        pre_eq_lr: Optional[np.ndarray] = None
        pre_yl_all: Optional[np.ndarray] = None
        pre_yr_all: Optional[np.ndarray] = None
        if (
            collect_raw
            and n_data_syms >= 8
            and abs(v_pll) < 1e-12
            and n_fft in (1024, 2048, 4096, 8192, 16384, 32768)
            and rx_work.ndim == 2
            and rx_work.shape[1] == 2
        ):
            try:
                spv1_v = _get_shannon_phy()
                lib_v = spv1_v.load_vdsp_stream_rx_lib()
                cand_i0 = np.array(
                    [int(round(pos + ds_i * n_sym + (n_cp - pb))) for ds_i in range(n_data_syms)],
                    dtype=np.int64,
                )
                if len(cand_i0) == n_data_syms and int(cand_i0[0]) >= 0 and int(cand_i0[-1]) + n_fft <= len(rx_work):
                    rx_c = np.ascontiguousarray(rx_work, dtype=np.float64)
                    bins_i32 = np.ascontiguousarray(pay_bins, dtype=np.int32)
                    w00_c = np.ascontiguousarray(W00, dtype=np.complex128)
                    w01_c = np.ascontiguousarray(W01, dtype=np.complex128)
                    w10_c = np.ascontiguousarray(W10, dtype=np.complex128)
                    w11_c = np.ascontiguousarray(W11, dtype=np.complex128)
                    eq_tmp = np.empty((n_data_syms * 2, len(pay_bins)), dtype=np.complex128)
                    yl_tmp = np.empty((n_data_syms, len(pay_bins)), dtype=np.complex128)
                    yr_tmp = np.empty((n_data_syms, len(pay_bins)), dtype=np.complex128)
                    c_f64p = ctypes.POINTER(ctypes.c_double)
                    c_i64p = ctypes.POINTER(ctypes.c_int64)
                    c_i32p = ctypes.POINTER(ctypes.c_int32)
                    nt_v = min(12, os.cpu_count() or 8, n_data_syms)
                    rc_v = int(lib_v.vdsp_batch_rfft_mimo_eq_f64(
                        rx_c.ctypes.data_as(c_f64p), ctypes.c_int64(len(rx_c)),
                        cand_i0.ctypes.data_as(c_i64p), ctypes.c_int32(n_data_syms), ctypes.c_int32(n_fft),
                        bins_i32.ctypes.data_as(c_i32p), ctypes.c_int32(len(pay_bins)),
                        w00_c.ctypes.data_as(c_f64p), w01_c.ctypes.data_as(c_f64p),
                        w10_c.ctypes.data_as(c_f64p), w11_c.ctypes.data_as(c_f64p),
                        c_i32p(), ctypes.c_int32(0),
                        c_f64p(), c_f64p(), c_f64p(),
                        ctypes.c_int32(nt_v),
                        eq_tmp.ctypes.data_as(c_f64p), c_f64p(),
                        yl_tmp.ctypes.data_as(c_f64p), yr_tmp.ctypes.data_as(c_f64p),
                    ))
                    if rc_v == 0:
                        pre_i0_arr = cand_i0
                        pre_eq_lr = eq_tmp
                        pre_yl_all = yl_tmp
                        pre_yr_all = yr_tmp
            except Exception:
                pass
        for ds in range(n_data_syms):
            s_i = n_hdr_syms + ds
            if collect_raw:
                i0_want = int(round(pos + (n_cp - pb)))
                if pre_i0_arr is not None and i0_want == int(pre_i0_arr[ds]):
                    assert pre_yl_all is not None and pre_yr_all is not None and pre_eq_lr is not None
                    i0_cur = i0_want
                    YL = pre_yl_all[ds]
                    YR = pre_yr_all[ds]
                    eqL = pre_eq_lr[ds * 2]
                    eqR = pre_eq_lr[ds * 2 + 1]
                    pred_tau = float(i0_cur) - (pos + (n_cp - pb))
                    raw_YL.append(YL)
                    raw_YR.append(YR)
                    raw_i0.append(i0_cur)
                    raw_pred_tau.append(pred_tau)
                else:
                    YL, i0_cur = _extract_fft(rx_work[:, 0], pos, pay_bins, n_cp, n_fft=n_fft, pb_override=pb)
                    YR, _ = _extract_fft(rx_work[:, 1], pos, pay_bins, n_cp, n_fft=n_fft, pb_override=pb)
                    pred_tau = float(i0_cur) - (pos + (n_cp - pb))
                    raw_YL.append(YL)
                    raw_YR.append(YR)
                    raw_i0.append(i0_cur)
                    raw_pred_tau.append(pred_tau)
                    eqL = W00 * YL + W01 * YR
                    eqR = W10 * YL + W11 * YR
            else:
                YL = (yL_override if yL_override is not None else raw_YL)[ds]
                YR = (yR_override if yR_override is not None else raw_YR)[ds]
                i0_cur, pred_tau = raw_i0[ds], raw_pred_tau[ds]
                eqL = W00 * YL + W01 * YR
                eqR = W10 * YL + W11 * YR
            pL_ref = _pilot_symbols(n_pay_pilots, s_i * 2)
            pR_ref = _pilot_symbols(n_pay_pilots, s_i * 2 + 1)
            pL = eqL[pilot_local] * pL_ref
            pR = eqR[pilot_local] * pR_ref
            mL_slm = 0
            mR_slm = 0
            if slm_tbl_loc is not None:
                mL_slm = _detect_slm_idx(pL, w_pL, k_pil, pred_tau, scale_k, slm_tbl_loc[0])
                mR_slm = _detect_slm_idx(pR, w_pR, k_pil, pred_tau, scale_k, slm_tbl_loc[0])
                pL = pL * slm_tbl_loc[0][mL_slm]
                pR = pR * slm_tbl_loc[0][mR_slm]
                slm_idx_L[ds] = mL_slm
                slm_idx_R[ds] = mR_slm
            p_joint = (w_pL * pL + w_pR * pR) / (w_p_tot + 1e-18)
            s_rad = min(6.0, wide_max_rad) if (collect_raw and consec_slips >= 1) else 2.0
            tau_ml = _ml_fit_tau(p_joint, w_p_tot, k_pil, pred_tau, n_fft=n_fft, search_radius=s_rad)
            d_dt = tau_ml - pred_tau
            rot_pil = np.exp(-1j * scale_k * tau_ml * k_pil)
            rot_all = np.exp(-1j * scale_k * tau_ml * k_abs)
            pL_al, pR_al = pL * rot_pil, pR * rot_pil
            cL = complex(np.sum(w_pL * pL_al) / w_pL_sum)
            cR = complex(np.sum(w_pR * pR_al) / w_pR_sum)
            if not (0.4 < abs(cL) < 2.5):
                cL = 1.0 + 0.0j
            if not (0.4 < abs(cR) < 2.5):
                cR = 1.0 + 0.0j
            # Pass-1 8-pilot timing+phase freeze on AIC-pilot-warped pas-256m: when 22.5 kHz pilot already locked
            # timing (<0.0025 samp) & phase (<0.025 rad), freeze tau_ml=pred_tau & imag(cL)=imag(cR)=0 and track
            # ONLY the 1-DOF real amplitude scalar per lane (supports independent per-symbol pk4 rail-riding at 0.26 dB cost!).
            if (
                is_256m and aic_pilot and not use_vpil
                and abs(d_dt) < 0.0025
                and abs(math.atan2(cL.imag, cL.real)) < 0.025
                and abs(math.atan2(cR.imag, cR.real)) < 0.025
            ):
                raw_dt_froz[ds] = d_dt
                froz_mask[ds] = True
                pL_raw_froz[ds] = pL
                pR_raw_froz[ds] = pR
                tau_ml = pred_tau
                d_dt = 0.0
                rot_pil = np.exp(-1j * scale_k * tau_ml * k_pil)
                rot_all = np.exp(-1j * scale_k * tau_ml * k_abs)
                pL_al, pR_al = pL * rot_pil, pR * rot_pil
                gL_r = float(np.real(np.sum(w_pL * pL_al)) / w_pL_sum)
                gR_r = float(np.real(np.sum(w_pR * pR_al)) / w_pR_sum)
                cL = complex(gL_r if (0.4 < gL_r < 2.5) else 1.0, 0.0)
                cR = complex(gR_r if (0.4 < gR_r < 2.5) else 1.0, 0.0)
                n_frozen_syms += 1
            pL_e2 = np.abs(pL_al / cL - 1.0) ** 2
            pR_e2 = np.abs(pR_al / cR - 1.0) ** 2
            evm_L = float(np.sum(w_pL * pL_e2) / w_pL_sum)
            evm_R = float(np.sum(w_pR * pR_e2) / w_pR_sum)
            evm_s = 0.5 * (evm_L + evm_R)
            wide_lock = False
            if collect_raw and (evm_s > 0.25 or abs(d_dt) > 1.3):
                # Re-probe +-wide_max_rad samples on low-band pilots (<4.5 kHz, immune to +-4100 ppm high-bin ICI taper!):
                # normalized phase coherence > 0.78 catches sudden bang-bang flips on symbol 1 while rejecting knocks!
                lo_m = k_pil < (4500.0 * n_fft / FS)
                kp_lo = k_pil[lo_m] if int(np.sum(lo_m)) >= 4 else k_pil[:6]
                pj_lo = p_joint[lo_m] if int(np.sum(lo_m)) >= 4 else p_joint[:6]
                wt_lo = w_p_tot[lo_m] if int(np.sum(lo_m)) >= 4 else w_p_tot[:6]
                t_w = _ml_fit_tau(pj_lo, wt_lo, kp_lo, pred_tau, n_fft=n_fft, search_radius=wide_max_rad)
                rp_w = np.exp(-1j * scale_k * t_w * k_pil)
                pLw, pRw = pL * rp_w, pR * rp_w
                wL_lo = w_pL[lo_m] if int(np.sum(lo_m)) >= 4 else w_pL[:6]
                wR_lo = w_pR[lo_m] if int(np.sum(lo_m)) >= 4 else w_pR[:6]
                pLw_lo = pLw[lo_m] if int(np.sum(lo_m)) >= 4 else pLw[:6]
                pRw_lo = pRw[lo_m] if int(np.sum(lo_m)) >= 4 else pRw[:6]
                coh_L = abs(complex(np.sum(wL_lo * pLw_lo))) / (float(np.sum(wL_lo * np.abs(pLw_lo))) + 1e-12)
                coh_R = abs(complex(np.sum(wR_lo * pRw_lo))) / (float(np.sum(wR_lo * np.abs(pRw_lo))) + 1e-12)
                cLw = complex(np.sum(wL_lo * pLw_lo) / (float(np.sum(wL_lo)) + 1e-12))
                cRw = complex(np.sum(wR_lo * pRw_lo) / (float(np.sum(wR_lo)) + 1e-12))
                if min(coh_L, coh_R) > 0.78 and 0.35 < abs(cLw) < 2.5 and 0.35 < abs(cRw) < 2.5 and abs(t_w - pred_tau) > 0.8:
                    eLw_v = np.abs(pLw / cLw - 1.0) ** 2
                    eRw_v = np.abs(pRw / cRw - 1.0) ** 2
                    eLw = float(np.sum(w_pL * eLw_v) / w_pL_sum)
                    eRw = float(np.sum(w_pR * eRw_v) / w_pR_sum)
                    tau_ml, d_dt = t_w, t_w - pred_tau
                    rot_pil, rot_all = rp_w, np.exp(-1j * scale_k * tau_ml * k_abs)
                    pL_al, pR_al, cL, cR = pLw, pRw, cLw, cRw
                    pL_e2, pR_e2, evm_L, evm_R, evm_s = eLw_v, eRw_v, eLw, eRw, 0.5 * (eLw + eRw)
                    wide_lock = True

            # Pass-2+ Sparse-Pilot Virtual-Pilot Tracking (+17.8 dB tracker SNR across all active bins!):
            # Refines (tau_ml, cL, cR) using exact Fisher-weighted ML over (X_hat + pilots), while scoring EVM
            # strictly on the TRUE orthogonal pilots (zero hard-decision self-fitting bias!).
            xL_vp = None
            xR_vp = None
            if use_vpil:
                assert X_vp is not None
                xL_vp = np.zeros(len(pay_bins), dtype=np.complex128)
                xR_vp = np.zeros(len(pay_bins), dtype=np.complex128)
                if slm_tbl_loc is not None:
                    xL_vp[pilot_local] = pL_ref * slm_tbl_loc[0][mL_slm]
                    xR_vp[pilot_local] = pR_ref * slm_tbl_loc[0][mR_slm]
                    xL_vp[data_local] = X_vp[ds * 2] * slm_tbl_loc[1][mL_slm]
                    xR_vp[data_local] = X_vp[ds * 2 + 1] * slm_tbl_loc[1][mR_slm]
                else:
                    xL_vp[pilot_local] = pL_ref
                    xR_vp[pilot_local] = pR_ref
                    xL_vp[data_local] = X_vp[ds * 2]
                    xR_vp[data_local] = X_vp[ds * 2 + 1]
                if evm_s < 0.15:
                    obsL_vp = eqL * np.conj(xL_vp)
                    obsR_vp = eqR * np.conj(xR_vp)
                    wL_vp = H_pow_L * (np.abs(xL_vp) ** 2)
                    wR_vp = H_pow_R * (np.abs(xR_vp) ** 2)
                    wTot_vp = wL_vp + wR_vp
                    obsJ_vp = (H_pow_L * obsL_vp + H_pow_R * obsR_vp) / (wTot_vp + 1e-18)
                    tau_vp = _ml_fit_tau(obsJ_vp, wTot_vp, k_abs, tau_ml, n_fft=n_fft, search_radius=0.5)
                    if abs(tau_vp - tau_ml) <= 0.5:
                        rot_vp = np.exp(-1j * scale_k * tau_vp * k_abs)
                        cL_vp = complex(np.sum(H_pow_L * obsL_vp * rot_vp) / (float(np.sum(wL_vp)) + 1e-18))
                        cR_vp = complex(np.sum(H_pow_R * obsR_vp * rot_vp) / (float(np.sum(wR_vp)) + 1e-18))
                        if 0.4 < abs(cL_vp) < 2.5 and 0.4 < abs(cR_vp) < 2.5:
                            tau_ml = tau_vp
                            d_dt = tau_ml - pred_tau
                            rot_all = rot_vp
                            rot_pil = rot_vp[pilot_local]
                            cL, cR = cL_vp, cR_vp
                            pL_al, pR_al = pL * rot_pil, pR * rot_pil
                            pL_e2 = np.abs(pL_al / cL - 1.0) ** 2
                            pR_e2 = np.abs(pR_al / cR - 1.0) ** 2
                            evm_L = float(np.sum(w_pL * pL_e2) / w_pL_sum)
                            evm_R = float(np.sum(w_pR * pR_e2) / w_pR_sum)
                            evm_s = 0.5 * (evm_L + evm_R)

            evms.append(evm_s)
            pil_e2_L[ds] = pL_e2
            pil_e2_R[ds] = pR_e2
            evm_L_arr[ds] = evm_L
            evm_R_arr[ds] = evm_R

            is_gl = False
            if evm_base is None:
                evm_base = max(evm_s, 1e-6)
            elif wide_lock:
                evm_base = 0.85 * evm_base + 0.15 * max(evm_s, 1e-6)
            elif evm_s > max(5.0 * evm_base, 0.0001) or abs(d_dt) > 1.5:
                is_gl = True
                knocks += 1
            else:
                evm_base = 0.85 * evm_base + 0.15 * max(evm_s, 1e-6)
            gl_flags[ds] = is_gl

            if collect_raw:
                is_slip = wide_lock or (abs(d_dt) > 1.2) or (evm_s >= 0.65)
                consec_slips = (consec_slips + 1) if is_slip else 0
                is_rate_flip = (wide_lock or (consec_slips >= 2 and evm_s < 0.65)) and (abs(d_dt) <= 8.0)
                is_cat = ((evm_s >= 0.65) or (abs(d_dt) > 1.5)) and not is_rate_flip
                if not is_cat:
                    exp_i0 = float(i0_ref_data) + (data_sym_offset + ds) * n_sym
                    t_rel = (exp_i0 + 0.5 * n_fft) - float(chirp_idx)
                    data_timing_pts.append((t_rel, (float(i0_cur) - tau_ml) - exp_i0, 5000.0 if wide_lock else (1.0 / max(evm_s, 1e-4))))
                if is_rate_flip:
                    err_p = float(np.clip(-d_dt, -8.0, 8.0))
                    v_pll = float(np.clip(v_pll + 0.70 * err_p, -6.0, 6.0))
                    pos = pos + 0.90 * err_p + n_sym + v_pll
                elif is_cat or (is_gl and sco_pass > 0):
                    pos += n_sym + v_pll
                else:
                    err_p = float(np.clip(-d_dt, -1.5, 1.5))
                    v_lim = 6.0 if abs(v_pll) > 1.5 else 1.5
                    v_pll = float(np.clip(v_pll + 0.06 * err_p, -v_lim, v_lim))
                    pos = pos + 0.45 * err_p + n_sym + v_pll

            eqL_c = (eqL * rot_all) / cL
            eqR_c = (eqR * rot_all) / cR
            if slm_tbl_loc is not None:
                eq_arr[ds * 2] = eqL_c[data_local] * np.conj(slm_tbl_loc[1][mL_slm])
                eq_arr[ds * 2 + 1] = eqR_c[data_local] * np.conj(slm_tbl_loc[1][mR_slm])
            else:
                eq_arr[ds * 2] = eqL_c[data_local]
                eq_arr[ds * 2 + 1] = eqR_c[data_local]
            if use_vpil and all_e2_L is not None and all_e2_R is not None and xL_vp is not None and xR_vp is not None:
                all_e2_L[ds] = np.abs(eqL_c - xL_vp) ** 2
                all_e2_R[ds] = np.abs(eqR_c - xR_vp) ** 2
                if len(notched_local) > 0 and len(valid_non_notch_local) >= 2:
                    kn_n = k_abs[notched_local]
                    kn_v = k_abs[valid_non_notch_local]
                    all_e2_L[ds, notched_local] = np.interp(kn_n, kn_v, all_e2_L[ds, valid_non_notch_local])
                    all_e2_R[ds, notched_local] = np.interp(kn_n, kn_v, all_e2_R[ds, valid_non_notch_local])
            gl_mult = 1000.0 if is_gl else 1.0
            nvar_arr[ds * 2] = max(evm_L, 1e-7) * (mean_pL / (H_pow_Ld + 1e-12)) * gl_mult
            nvar_arr[ds * 2 + 1] = max(evm_R, 1e-7) * (mean_pR / (H_pow_Rd + 1e-12)) * gl_mult
            rots.append(rot_all)
            cL_list.append(cL)
            cR_list.append(cR)

        k_data_abs = k_abs[data_local]
        # Smooth slow-drift residual timing compensation on long AIC-warped pas-256m packets (>15s):
        # Tracks 1-2 ns slow drift across 40s with 15-sym moving average (240 pilots -> 0.04 ns noise!)
        # without injecting per-symbol 8-pilot jitter (+3.1 dB Pass-1 gain on 5.00 MB / 40s!).
        if is_256m and aic_pilot and not use_vpil and n_frozen_syms >= 8 and n_frozen_syms * 2 >= n_data_syms:
            win_dt = min(15, n_data_syms if (n_data_syms & 1) else max(1, n_data_syms - 1))
            if win_dt >= 5:
                hw_dt = win_dt // 2
                froz_f = froz_mask.astype(np.float64)
                k_dt = np.ones(win_dt, dtype=np.float64)
                num_dt = np.convolve(np.pad(raw_dt_froz * froz_f, hw_dt, mode="edge"), k_dt, mode="valid")[:n_data_syms]
                den_dt = np.convolve(np.pad(froz_f, hw_dt, mode="edge"), k_dt, mode="valid")[:n_data_syms]
                dt_sm = num_dt / np.maximum(den_dt, 1.0)
                if float(np.max(np.abs(dt_sm))) > 1e-5:
                    for ds in range(n_data_syms):
                        if not froz_mask[ds] or pL_raw_froz[ds] is None or pR_raw_froz[ds] is None:
                            continue
                        dts = float(dt_sm[ds])
                        drot_all = np.exp(-1j * scale_k * dts * k_abs)
                        rots[ds] = rots[ds] * drot_all
                        rot_p_new = rots[ds][pilot_local]
                        pL_new = pL_raw_froz[ds] * rot_p_new
                        pR_new = pR_raw_froz[ds] * rot_p_new
                        gL_n = float(np.real(np.sum(w_pL * pL_new)) / w_pL_sum)
                        gR_n = float(np.real(np.sum(w_pR * pR_new)) / w_pR_sum)
                        cL_n = complex(gL_n if (0.4 < gL_n < 2.5) else 1.0, 0.0)
                        cR_n = complex(gR_n if (0.4 < gR_n < 2.5) else 1.0, 0.0)
                        eq_arr[ds * 2] = eq_arr[ds * 2] * drot_all[data_local] * (cL_list[ds] / cL_n)
                        eq_arr[ds * 2 + 1] = eq_arr[ds * 2 + 1] * drot_all[data_local] * (cR_list[ds] / cR_n)
                        cL_list[ds] = cL_n
                        cR_list[ds] = cR_n
                        pL_e2_n = np.abs(pL_new / cL_n - 1.0) ** 2
                        pR_e2_n = np.abs(pR_new / cR_n - 1.0) ** 2
                        pil_e2_L[ds] = pL_e2_n
                        pil_e2_R[ds] = pR_e2_n
                        evm_L_arr[ds] = float(np.sum(w_pL * pL_e2_n) / w_pL_sum)
                        evm_R_arr[ds] = float(np.sum(w_pR * pR_e2_n) / w_pR_sum)
                        evms[ds] = 0.5 * (evm_L_arr[ds] + evm_R_arr[ds])
        if use_vpil and all_e2_L is not None and all_e2_R is not None:
            nvar_arr[0::2] = _estimate_calibrated_nvar_vpil(
                all_e2_L, pil_e2_L, gl_flags, evm_L_arr, k_abs, k_pil, data_local,
                nvar_arr[0::2], n_fft=n_fft, verified=vp_verified,
                H_pow_pil=w_pL, H_pow_data=H_pow_Ld,
            )
            nvar_arr[1::2] = _estimate_calibrated_nvar_vpil(
                all_e2_R, pil_e2_R, gl_flags, evm_R_arr, k_abs, k_pil, data_local,
                nvar_arr[1::2], n_fft=n_fft, verified=vp_verified,
                H_pow_pil=w_pR, H_pow_data=H_pow_Rd,
            )
        else:
            p_froz = (n_frozen_syms * 2 >= n_data_syms)
            nvar_arr[0::2] = _estimate_calibrated_nvar(
                pil_e2_L, gl_flags, evm_L_arr, k_pil, k_data_abs, nvar_arr[0::2], n_fft=n_fft,
                H_pow_pil=w_pL, H_pow_data=H_pow_Ld, pilots_frozen=p_froz,
            )
            nvar_arr[1::2] = _estimate_calibrated_nvar(
                pil_e2_R, gl_flags, evm_R_arr, k_pil, k_data_abs, nvar_arr[1::2], n_fft=n_fft,
                H_pow_pil=w_pR, H_pow_data=H_pow_Rd, pilots_frozen=p_froz,
            )

        return eq_arr, nvar_arr, evms, rots, cL_list, cR_list, knocks

    slm_tbl_rx = _mlc_slm_tables(prof)
    slm_idx_L: list[int] = [0] * n_data_syms
    slm_idx_R: list[int] = [0] * n_data_syms
    eq1, nv1, evms1, rots1, cL1, cR1, knocks = _eq_pass_mimo(H_LL, H_LR, H_RL, H_RR, collect_raw=True)
    hdr_pts_st = (
        _extract_header_timing_pts(
            rx_work, True, train_start, n_cp, n_hdr_syms, chirp_idx, stealth,
            H_mimo=(H_LL_f, H_LR_f, H_RL_f, H_RR_f), h_bins=tr_bins_call, v_seed=float(np.clip(-tau_step, -1.5, 1.5)),
        )
        if reuse_tr
        else []
    )
    timing_pts = _assemble_timing_pts(tau_tr, data_timing_pts, hdr_pts=hdr_pts_st)
    _, _, _, lin_res_rms, est_ppm, _ = _fit_whittaker_warp(timing_pts, sym_step=n_sym, high_ppm_hint=high_ppm_hint)
    if len(timing_pts) < 5 and abs(tau_step) > 1e-6:
        est_ppm = (-tau_step / n_sym) * 1e6
    if allow_sco_abort and (abs(est_ppm) > ppm_abort_thr or lin_res_rms >= nl_abort_thr or _tr_boundary_res(tau_tr) >= 0.0025):
        return None, None, None, est_ppm, lin_res_rms, timing_pts, evms1, xtalk_db, knocks, 0.0, None, None, None, 0.0, pb, 0.0

    # v1.0 Adaptive Zero-ISI CP Pullback Selection + 32-Tap RX MMSE-TEQ (strictly zero-downside gated!):
    # - Probes candidate pullbacks for CP=64/32/16 on training + <=16 clean data symbols (<1.5 ms).
    # - On pas-shannon (64m) across CP=64/32/16: fits spectral-flatness anchored 32-tap RX MMSE-TEQ
    #   (cancels both the 46 Hz AC-coupling RC pole and causal anti-aliasing tails!), applies identically
    #   on L/R with zero-shift c_mid = len(w)//2 slice, runs post-TEQ adaptive pb probe across the full
    #   post-TEQ plateau, and activates ONLY if pilot EVM strictly improves vs best pre-TEQ pullback!
    def _probe_pb_scores_mimo(
        rx_cand: np.ndarray,
        pb_cands: tuple[int, ...],
        probe_ds: list[int],
        pb_base: int,
    ) -> dict[int, float]:
        scores: dict[int, float] = {}
        for pb_c in pb_cands:
            try:
                _, _, _, _, hLL, hLR, hRL, hRR, _, _, _ = _align_mimo_tr_pay(rx_cand, pb_ov=pb_c)
                det_c = hLL * hRR - hLR * hRL
                det_c = np.where(np.abs(det_c) < 1e-12, 1e-12 + 0.0j, det_c)
                w00, w01, w10, w11 = hRR / det_c, -hLR / det_c, -hRL / det_c, hLL / det_c
                hpL = 1.0 / (np.abs(w00) ** 2 + np.abs(w01) ** 2 + 1e-18)
                hpR = 1.0 / (np.abs(w10) ** 2 + np.abs(w11) ** 2 + 1e-18)
                wpL, wpR = hpL[pilot_local], hpR[pilot_local]
                wpL_s, wpR_s = float(np.sum(wpL) + 1e-12), float(np.sum(wpR) + 1e-12)
                wp_tot = wpL + wpR
                shift_s = pb_base - pb_c
                ev_list = []
                i0_probe = [raw_i0[ds] + shift_s for ds in probe_ds]
                if any(i0_c < 0 or i0_c + n_fft > len(rx_cand) for i0_c in i0_probe):
                    raise ValueError("pb probe bounds")
                yl_probe_arr = yr_probe_arr = None
                if n_fft in (1024, 2048, 4096, 8192, 16384, 32768) and rx_cand.ndim == 2 and rx_cand.shape[1] == 2:
                    try:
                        yl_probe_arr, yr_probe_arr = _get_shannon_phy().vdsp_batch_rfft_stereo_bins(
                            rx_cand, np.asarray(i0_probe, dtype=np.int64), n_fft, pay_bins, n_threads=min(8, len(i0_probe))
                        )
                    except Exception:
                        yl_probe_arr = yr_probe_arr = None
                for p_j, ds in enumerate(probe_ds):
                    if yl_probe_arr is not None and yr_probe_arr is not None:
                        YL_c = yl_probe_arr[p_j]
                        YR_c = yr_probe_arr[p_j]
                    else:
                        i0_c = i0_probe[p_j]
                        YL_c = np.fft.rfft(rx_cand[i0_c : i0_c + n_fft, 0], n=n_fft)[pay_bins]
                        YR_c = np.fft.rfft(rx_cand[i0_c : i0_c + n_fft, 1], n=n_fft)[pay_bins]
                    eqL_c = w00 * YL_c + w01 * YR_c
                    eqR_c = w10 * YL_c + w11 * YR_c
                    s_i = n_hdr_syms + ds
                    pL_c = eqL_c[pilot_local] * _pilot_symbols(n_pay_pilots, s_i * 2)
                    pR_c = eqR_c[pilot_local] * _pilot_symbols(n_pay_pilots, s_i * 2 + 1)
                    if slm_tbl_rx is not None:
                        mL_p = _detect_slm_idx(pL_c, wpL, k_pil, raw_pred_tau[ds], scale_k, slm_tbl_rx[0])
                        mR_p = _detect_slm_idx(pR_c, wpR, k_pil, raw_pred_tau[ds], scale_k, slm_tbl_rx[0])
                        pL_c = pL_c * slm_tbl_rx[0][mL_p]
                        pR_c = pR_c * slm_tbl_rx[0][mR_p]
                    pj_c = (wpL * pL_c + wpR * pR_c) / (wp_tot + 1e-18)
                    tau_c = _ml_fit_tau(pj_c, wp_tot, k_pil, raw_pred_tau[ds], n_fft=n_fft)
                    rot_c = np.exp(-1j * scale_k * tau_c * k_pil)
                    pLa, pRa = pL_c * rot_c, pR_c * rot_c
                    cLc = complex(np.sum(wpL * pLa) / wpL_s)
                    cRc = complex(np.sum(wpR * pRa) / wpR_s)
                    if not (0.4 < abs(cLc) < 2.5):
                        cLc = 1.0 + 0.0j
                    if not (0.4 < abs(cRc) < 2.5):
                        cRc = 1.0 + 0.0j
                    eLc = float(np.sum(wpL * np.abs(pLa / cLc - 1.0) ** 2) / wpL_s)
                    eRc = float(np.sum(wpR * np.abs(pRa / cRc - 1.0) ** 2) / wpR_s)
                    ev_list.append(0.5 * (eLc + eRc))
                scores[pb_c] = float(np.median(ev_list))
            except ValueError:
                continue
        return scores

    def _recollect_mimo_at_pb(pb_new: int) -> None:
        nonlocal pb, i0_ref, i0_ref_data, Y_L_tr_raw, Y_R_tr_raw, H_LL_f, H_LR_f, H_RL_f, H_RR_f
        nonlocal tau_step, xtalk_db, tau_tr, H_LL, H_LR, H_RL, H_RR, Y_L_tr_al, Y_R_tr_al
        nonlocal v_pll, pos, eq1, nv1, evms1, rots1, cL1, cR1, knocks
        pb = pb_new
        i0_ref = int(round(eff_tr_start + (n_cp - pb)))
        i0_ref_data = int(round(dmt_train_start + (n_cp - pb))) if reuse_2x else i0_ref
        if reuse_2x:
            Y_L_tr_raw = []
            Y_R_tr_raw = []
        else:
            Y_L_tr_raw = [_extract_fft(rx_work[:, 0], eff_tr_start + m * n_sym, pay_bins, n_cp, n_fft=n_fft, pb_override=pb)[0] for m in range(n_tr_dmt)]
            Y_R_tr_raw = [_extract_fft(rx_work[:, 1], eff_tr_start + m * n_sym, pay_bins, n_cp, n_fft=n_fft, pb_override=pb)[0] for m in range(n_tr_dmt)]
        H_LL_f, H_LR_f, H_RL_f, H_RR_f, H_LL, H_LR, H_RL, H_RR, tau_step, xtalk_db, tau_tr = _align_mimo_tr_pay(rx_work, pb_ov=pb)
        Y_L_tr_al = [] if reuse_2x else [Y_L_tr_raw[m] * np.exp(-1j * scale_k * tau_tr[m] * k_abs) for m in range(n_tr_dmt)]
        Y_R_tr_al = [] if reuse_2x else [Y_R_tr_raw[m] * np.exp(-1j * scale_k * tau_tr[m] * k_abs) for m in range(n_tr_dmt)]
        v_pll = (
            0.0
            if (is_256m and aic_pilot and abs(tau_step) < 0.005)
            else float(np.clip(-tau_step * (float(n_sym) / float(tr_n_sym)), -1.5, 1.5))
        )
        pos = dmt_train_start if (reuse_tr or reuse_2x) else (eff_tr_start + n_tr_dmt * (n_sym + v_pll))
        raw_YL.clear()
        raw_YR.clear()
        raw_i0.clear()
        raw_pred_tau.clear()
        data_timing_pts.clear()
        eq1, nv1, evms1, rots1, cL1, cR1, knocks = _eq_pass_mimo(H_LL, H_LR, H_RL, H_RR, collect_raw=True)

    pb_cand_map: dict[int, tuple[int, ...]] = {
        128 * RATE_MULT: (8 * RATE_MULT, 16 * RATE_MULT, 24 * RATE_MULT, 32 * RATE_MULT, 48 * RATE_MULT, 64 * RATE_MULT, 80 * RATE_MULT),
        64 * RATE_MULT: (4 * RATE_MULT, 8 * RATE_MULT, 14 * RATE_MULT, 20 * RATE_MULT, 24 * RATE_MULT, 28 * RATE_MULT, 32 * RATE_MULT, 36 * RATE_MULT, 44 * RATE_MULT)
        if is_256m
        else (
            (8 * RATE_MULT, 14 * RATE_MULT, 20 * RATE_MULT, 24 * RATE_MULT, 28 * RATE_MULT)
            if is_v1_sp
            else (8 * RATE_MULT, 14 * RATE_MULT, 20 * RATE_MULT, 28 * RATE_MULT)
        ),
        32 * RATE_MULT: (4 * RATE_MULT, 8 * RATE_MULT, 12 * RATE_MULT, 16 * RATE_MULT, 20 * RATE_MULT),
        16 * RATE_MULT: (2 * RATE_MULT, 4 * RATE_MULT, 6 * RATE_MULT, 8 * RATE_MULT, 10 * RATE_MULT, 12 * RATE_MULT)
        if is_256m
        else (2 * RATE_MULT, 4 * RATE_MULT, 6 * RATE_MULT, 8 * RATE_MULT, 10 * RATE_MULT),
    }
    want_pb_probe = can_reuse_or_256m and n_data_syms >= 8 and (
        (n_cp == 64 * RATE_MULT) or (is_v1_sp and n_cp in pb_cand_map)
    )
    probe_ds_cached: list[int] = []
    if want_pb_probe:
        pb_cands = pb_cand_map[n_cp]
        med_e_def = float(np.median(evms1))
        evm_gate_hi = 0.25 if is_v1_sp else 1e-2
        if 0.0 < med_e_def < evm_gate_hi:
            clean_ds = [ds for ds in range(n_data_syms) if evms1[ds] <= max(3.0 * med_e_def, 1e-5)]
            if len(clean_ds) >= 6:
                if len(clean_ds) > 16:
                    step_p = len(clean_ds) / 16.0
                    probe_ds_cached = [clean_ds[int(i * step_p)] for i in range(16)]
                else:
                    probe_ds_cached = clean_ds
                pb_default = pb
                pb_scores = _probe_pb_scores_mimo(rx_work, pb_cands, probe_ds_cached, pb_default)
                if pb_scores and pb_default in pb_scores:
                    pb_best = min(pb_scores, key=lambda k: pb_scores[k])
                    if pb_best != pb_default and pb_scores[pb_best] < pb_scores[pb_default] * 0.92:
                        _recollect_mimo_at_pb(pb_best)

    # Pre-FFT 32-Tap Anchored RX MMSE-TEQ (+ zero-downside gated 1-pole AC-coupling IIR pre-shortener for pas-256m!)
    rx_pre_teq: Optional[np.ndarray] = None
    W_teq_L: Optional[np.ndarray] = None
    W_teq_R: Optional[np.ndarray] = None
    if can_reuse_or_256m and is_v1_sp and n_cp in pb_cand_map and n_data_syms >= 8 and len(probe_ds_cached) >= 6:
        try:
            spv1 = _get_shannon_phy()
            h_len_teq = max(96 * RATE_MULT, min(160 * RATE_MULT, n_cp + 64 * RATE_MULT)) if is_256m else (96 * RATE_MULT)
            n_taps_teq = min(64, 32 * RATE_MULT)
            c_mid = n_taps_teq // 2
            n_rx_s = len(rx_work)
            tw_teq = (
                min(
                    h_len_teq // 2,
                    (16 * RATE_MULT)
                    if n_cp <= 64 * RATE_MULT
                    else max(12 * RATE_MULT, min(n_cp - 4 * RATE_MULT, 64 * RATE_MULT)),
                )
                if is_256m
                else min(h_len_teq // 2, (24 if n_cp >= 64 * RATE_MULT else 12) * RATE_MULT)
            )
            reg_teq = 1e-3 if (is_256m and n_cp <= 64 * RATE_MULT) else 3e-4
            evm_pre_probe = float(np.median([evms1[ds] for ds in probe_ds_cached]))
            probe_thr = 0.94 if is_mlc else (0.88 if is_256m else 0.75)
            full_thr = 0.94 if is_mlc else (0.88 if is_256m else 0.70)

            teq_candidates: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray, float, float, Optional[tuple[np.ndarray, np.ndarray]]]] = []

            def _eval_teq_cand(rx_base: np.ndarray, H_L_c: np.ndarray, H_R_c: np.ndarray, iir_ba: Optional[tuple[np.ndarray, np.ndarray]]) -> None:
                wL_c, gL_c = spv1.fit_mmse_teq(
                    H_L_c, pay_bins, n_fft, n_taps=n_taps_teq, target_win=tw_teq, h_len=h_len_teq, reg=reg_teq,
                )
                wR_c, gR_c = spv1.fit_mmse_teq(
                    H_R_c, pay_bins, n_fft, n_taps=n_taps_teq, target_win=tw_teq, h_len=h_len_teq, reg=reg_teq,
                )
                if max(gL_c, gR_c) < 2.0 and iir_ba is None:
                    return
                if is_256m and n_cp <= 64 * RATE_MULT:
                    # Apply the stronger common TEQ identically to L & R so fractional stereo skew
                    # cannot pick different anchor taps and inject artificial L/R group-delay skew.
                    if gL_c >= gR_c:
                        wR_c, gR_c = wL_c, gL_c
                    else:
                        wL_c, gL_c = wR_c, gR_c
                if n_taps_teq <= 64 and rx_base.ndim == 2 and rx_base.shape[1] == 2:
                    try:
                        rx_t = spv1.vdsp_apply_iir_teq_stereo(
                            rx_base,
                            use_iir=False,
                            wL_fir=(wL_c if gL_c >= 2.0 else None),
                            wR_fir=(wR_c if gR_c >= 2.0 else None),
                        )
                    except Exception:
                        rx_t = np.empty_like(rx_base)
                        rx_t[:, 0] = np.convolve(rx_base[:, 0], wL_c)[c_mid : c_mid + n_rx_s] if gL_c >= 2.0 else rx_base[:, 0]
                        rx_t[:, 1] = np.convolve(rx_base[:, 1], wR_c)[c_mid : c_mid + n_rx_s] if gR_c >= 2.0 else rx_base[:, 1]
                else:
                    rx_t = np.empty_like(rx_base)
                    rx_t[:, 0] = np.convolve(rx_base[:, 0], wL_c)[c_mid : c_mid + n_rx_s] if gL_c >= 2.0 else rx_base[:, 0]
                    rx_t[:, 1] = np.convolve(rx_base[:, 1], wR_c)[c_mid : c_mid + n_rx_s] if gR_c >= 2.0 else rx_base[:, 1]
                sc_t = _probe_pb_scores_mimo(rx_t, pb_cand_map[n_cp], probe_ds_cached, pb)
                if sc_t:
                    pb_b = min(sc_t, key=lambda k: sc_t[k])
                    teq_candidates.append((sc_t[pb_b], pb_b, rx_t, wL_c, wR_c, gL_c, gR_c, iir_ba))

            _eval_teq_cand(rx_work, H_LL / g_tr_mult, H_RR / g_tr_mult, None)

            if is_256m:
                # Gate 1-pole AC-coupling pole-shifter on actual low-frequency RC phase lead for CP<=64
                # so flat/linear-phase channels never get a spurious -20 dB B0 attenuation notch!
                has_rc_pole = True
                if n_cp <= 64 * RATE_MULT and len(pay_bins) >= 128:
                    _ph_l = np.unwrap(np.angle(H_LL / g_tr_mult))
                    _i_lo = len(k_abs) // 5
                    _i_hi = (len(k_abs) * 3) // 4
                    _pm = np.polyfit(k_abs[_i_lo:_i_hi], _ph_l[_i_lo:_i_hi], 1)
                    _lead_lo = float(np.mean((_ph_l - np.polyval(_pm, k_abs))[:8]))
                    has_rc_pole = abs(_lead_lo) > 0.03
                if has_rc_pole:
                    # 1-pole AC-coupling pole-shifter: shifts 46 Hz RC pole (a=0.994 @ 48k -> ~167-tap tail) to a=0.75 (~12 taps)
                    # then lets 32-tap TEQ crush the residual anti-aliasing tail!
                    a_ac = 0.994 ** (1.0 / float(RATE_MULT))
                    a_sh = 0.75 ** (1.0 / float(RATE_MULT))
                    b_iir = np.array([1.0, -a_ac], dtype=np.float64)
                    a_iir = np.array([1.0, -a_sh], dtype=np.float64)
                    try:
                        rx_iir = spv1.vdsp_apply_iir_teq_stereo(
                            rx_work, use_iir=True, b0=float(b_iir[0]), b1=float(b_iir[1]), a1=float(a_iir[1])
                        )
                    except Exception:
                        rx_iir = np.column_stack([
                            signal.lfilter(b_iir, a_iir, rx_work[:, 0]),
                            signal.lfilter(b_iir, a_iir, rx_work[:, 1]),
                        ])
                    _, _, _, _, hLL_i, _, _, hRR_i, _, _, _ = _align_mimo_tr_pay(rx_iir, pb_ov=pb)
                    _eval_teq_cand(rx_iir, hLL_i / g_tr_mult, hRR_i / g_tr_mult, (b_iir, a_iir))

            if teq_candidates:
                best_sc, pb_teq_best, rx_teq, w_teq_L, w_teq_R, g_teq_L, g_teq_R, iir_win = min(
                    teq_candidates, key=lambda x: x[0]
                )
                if best_sc < evm_pre_probe * probe_thr:
                    med_pre_full = float(np.median(evms1))
                    bak = (
                        rx_work, pb, i0_ref, list(Y_L_tr_raw), list(Y_R_tr_raw),
                        H_LL_f, H_LR_f, H_RL_f, H_RR_f, tau_step, xtalk_db, list(tau_tr),
                        H_LL, H_LR, H_RL, H_RR, list(Y_L_tr_al), list(Y_R_tr_al),
                        v_pll, pos, list(raw_YL), list(raw_YR), list(raw_i0), list(raw_pred_tau),
                        list(data_timing_pts), eq1, nv1, list(evms1), list(rots1), list(cL1), list(cR1), knocks,
                    )
                    rx_work = rx_teq
                    _recollect_mimo_at_pb(pb_teq_best)
                    med_post_full = float(np.median(evms1))
                    if med_post_full < med_pre_full * full_thr:
                        teq_gain_db = round(float(10.0 * math.log10((med_pre_full + 1e-12) / (med_post_full + 1e-12))), 2)
                        rx_pre_teq = bak[0]
                        ph_teq = np.exp(1j * scale_k * c_mid * k_abs)
                        H_iir_f = np.ones(len(pay_bins), dtype=np.complex128)
                        if iir_win is not None:
                            z_inv = np.exp(-1j * scale_k * k_abs)
                            H_iir_f = (iir_win[0][0] + iir_win[0][1] * z_inv) / (iir_win[1][0] + iir_win[1][1] * z_inv)
                        W_teq_L = ((np.fft.rfft(w_teq_L, n=n_fft)[pay_bins] * ph_teq) if g_teq_L >= 2.0 else np.ones(len(pay_bins), dtype=np.complex128)) * H_iir_f
                        W_teq_R = ((np.fft.rfft(w_teq_R, n=n_fft)[pay_bins] * ph_teq) if g_teq_R >= 2.0 else np.ones(len(pay_bins), dtype=np.complex128)) * H_iir_f
                    else:
                        (
                            rx_work, pb, i0_ref, Y_L_tr_raw, Y_R_tr_raw,
                            H_LL_f, H_LR_f, H_RL_f, H_RR_f, tau_step, xtalk_db, tau_tr,
                            H_LL, H_LR, H_RL, H_RR, Y_L_tr_al, Y_R_tr_al,
                            v_pll, pos, raw_YL_b, raw_YR_b, raw_i0_b, raw_pt_b,
                            dtp_b, eq1, nv1, evms1, rots1, cL1, cR1, knocks,
                        ) = bak
                        i0_ref_data = int(round(dmt_train_start + (n_cp - pb))) if reuse_2x else i0_ref
                        raw_YL[:] = raw_YL_b
                        raw_YR[:] = raw_YR_b
                        raw_i0[:] = raw_i0_b
                        raw_pred_tau[:] = raw_pt_b
                        data_timing_pts[:] = dtp_b
        except Exception:
            pass

    # v0.7.1 Data-Free Pilot-Only 2x2 MIMO Bootstrap (2-iteration, defeats catastrophic training-window DPLL hiccups!):
    # Skip on clean AIC-warped pas-256m (2-sym SavGol-35 is already -80.3 dB vs 8-pilot noise!) unless training glitched.
    if can_reuse_or_256m and (not reuse_2x) and n_data_syms >= 12 and not (is_256m and aic_pilot and float(np.median(evms1)) < 1e-4):
        tr_signs_R_p = (1.0, -1.0) if n_tr_dmt == 2 else (1.0, 1.0, -1.0, -1.0)
        sg_boot = (
            35 if (n_tr_dmt == 2 and n_fft >= 8192 * RATE_MULT)
            else (17 if (n_tr_dmt == 2 and n_fft >= 4096 * RATE_MULT) else (9 if (n_tr_dmt == 2 and n_fft >= 2048 * RATE_MULT) else 7))
        )
        T_pil = T_vec[pilot_local]
        g_pil = g_tr_mult[pilot_local]
        for _pm_it in range(2):
            med_e0 = max(float(np.median(evms1)), 1e-7)
            pa11 = np.zeros(n_pay_pilots, dtype=np.complex128)
            pa22 = np.zeros(n_pay_pilots, dtype=np.complex128)
            pa12 = np.zeros(n_pay_pilots, dtype=np.complex128)
            pbL1 = np.zeros(n_pay_pilots, dtype=np.complex128)
            pbL2 = np.zeros(n_pay_pilots, dtype=np.complex128)
            pbR1 = np.zeros(n_pay_pilots, dtype=np.complex128)
            pbR2 = np.zeros(n_pay_pilots, dtype=np.complex128)
            n_pil_clean = 0
            for ds in range(n_data_syms):
                if evms1[ds] > max(5.0 * med_e0, 0.001):
                    continue
                w_d = 1.0 / max(evms1[ds], 1e-7)
                s_i = n_hdr_syms + ds
                pL = _pilot_symbols(n_pay_pilots, s_i * 2) * g_pil
                pR = _pilot_symbols(n_pay_pilots, s_i * 2 + 1) * g_pil
                if slm_tbl_rx is not None:
                    pL = pL * slm_tbl_rx[0][slm_idx_L[ds]]
                    pR = pR * slm_tbl_rx[0][slm_idx_R[ds]]
                yLp = (raw_YL[ds][pilot_local] * rots1[ds][pilot_local]) / cL1[ds]
                yRp = (raw_YR[ds][pilot_local] * rots1[ds][pilot_local]) / cR1[ds]
                pa11 += w_d * (np.abs(pL) ** 2)
                pa22 += w_d * (np.abs(pR) ** 2)
                pa12 += w_d * (pL * np.conj(pR))
                pbL1 += w_d * (yLp * np.conj(pL))
                pbL2 += w_d * (yLp * np.conj(pR))
                pbR1 += w_d * (yRp * np.conj(pL))
                pbR2 += w_d * (yRp * np.conj(pR))
                n_pil_clean += 1
            if n_pil_clean < 10:
                break
            pa21 = np.conj(pa12)
            pdet = pa11 * pa22 - pa12 * pa21 + 1e-18
            HLL_p = (pa22 * pbL1 - pa21 * pbL2) / pdet
            HLR_p = (-pa12 * pbL1 + pa11 * pbL2) / pdet
            HRL_p = (pa22 * pbR1 - pa21 * pbR2) / pdet
            HRR_p = (-pa12 * pbR1 + pa11 * pbR2) / pdet
            if prof.pilot_step >= 32:
                # On sparse pilots (dk=64), factor out dense TEQ/band-edge response (H_LL/H_RR) before splining
                # smooth cable crosstalk ratios alpha_LR = HLR/HLL and alpha_RL = HRL/HRR (preserves its own delay!).
                H_LL_base = H_LL / (g_tr_mult + 1e-18)
                H_RR_base = H_RR / (g_tr_mult + 1e-18)
                alpha_LR = _interp_from_pilots_mimo(HLR_p / (HLL_p + 1e-18), k_pil, k_abs)
                alpha_RL = _interp_from_pilots_mimo(HRL_p / (HRR_p + 1e-18), k_pil, k_abs)
                HLR_pil = alpha_LR * H_LL_base
                HRL_pil = alpha_RL * H_RR_base
            else:
                HLR_pil = _interp_from_pilots_mimo(HLR_p, k_pil, k_abs)
                HRL_pil = _interp_from_pilots_mimo(HRL_p, k_pil, k_abs)

            w_mL = np.abs(HLL_p) ** 2
            w_mR = np.abs(HRR_p) ** 2
            w_mTot = w_mL + w_mR
            HLL_cands: list[np.ndarray] = []
            HRR_cands: list[np.ndarray] = []
            tr_errs: list[float] = []
            tr_al_L: list[np.ndarray] = []
            tr_al_R: list[np.ndarray] = []
            for m in range(n_tr_dmt):
                sR = tr_signs_R_p[m]
                # Match against full 2x2 MIMO training sum (HLL + sR*HLR, HRL + sR*HRR) so delayed crosstalk
                # produces ZERO linear phase bias in tau_m even when good_m weights sR=+1 and sR=-1 unequally!
                refL_m = HLL_p + sR * HLR_p
                refR_m = HRL_p + sR * HRR_p
                w_mL_i = np.abs(refL_m) ** 2
                w_mR_i = np.abs(refR_m) ** 2
                w_mTot_i = w_mL_i + w_mR_i
                zL = (Y_L_tr_raw[m][pilot_local] / T_pil) * np.conj(refL_m)
                zR = (Y_R_tr_raw[m][pilot_local] / T_pil) * np.conj(refR_m)
                tau_m = _ml_fit_tau((zL + zR) / (w_mTot_i + 1e-18), w_mTot_i, k_pil, tau_tr[m], n_fft=n_fft)
                rot_m = np.exp(-1j * scale_k * tau_m * k_abs)
                yLm = Y_L_tr_raw[m] * rot_m
                yRm = Y_R_tr_raw[m] * rot_m
                hL_m = (yLm - sR * HLR_pil * T_vec) / T_vec
                hR_m = (sR * (yRm - HRL_pil * T_vec)) / T_vec
                cLm = complex(np.sum(w_mL * hL_m[pilot_local] * np.conj(HLL_p)) / (np.sum(w_mL ** 2) + 1e-18))
                cRm = complex(np.sum(w_mR * hR_m[pilot_local] * np.conj(HRR_p)) / (np.sum(w_mR ** 2) + 1e-18))
                if 0.7 < abs(cLm) < 1.4:
                    hL_m = hL_m / cLm
                    yLm = yLm / cLm
                if 0.7 < abs(cRm) < 1.4:
                    hR_m = hR_m / cRm
                    yRm = yRm / cRm
                e_m = float(
                    np.mean(np.abs(hL_m[pilot_local] - HLL_p) ** 2) / (float(np.mean(w_mL)) + 1e-18)
                    + np.mean(np.abs(hR_m[pilot_local] - HRR_p) ** 2) / (float(np.mean(w_mR)) + 1e-18)
                ) * 0.5
                HLL_cands.append(hL_m)
                HRR_cands.append(hR_m)
                tr_errs.append(e_m)
                tr_al_L.append(yLm)
                tr_al_R.append(yRm)

            min_e = max(min(tr_errs), 1e-8)
            good_m = [m for m in range(n_tr_dmt) if tr_errs[m] <= max(3.0 * min_e, 1e-5)]
            if not good_m:
                good_m = [int(np.argmin(tr_errs))]
            wts_m = [1.0 / max(tr_errs[m], 1e-8) for m in good_m]
            w_sum_m = sum(wts_m)
            HLL_clean = _smooth_channel_savgol(
                sum(w * HLL_cands[m] for w, m in zip(wts_m, good_m)) / w_sum_m,
                k_abs, win=sg_boot, notched_local=notched_local,
            )
            HRR_clean = _smooth_channel_savgol(
                sum(w * HRR_cands[m] for w, m in zip(wts_m, good_m)) / w_sum_m,
                k_abs, win=sg_boot, notched_local=notched_local,
            )
            if prof.pilot_step >= 32:
                HLR_pil = alpha_LR * HLL_clean
                HRL_pil = alpha_RL * HRR_clean

            eq_p, nv_p, evms_p, rots_p, cL_p, cR_p, kn_p = _eq_pass_mimo(
                HLL_clean * g_tr_mult, HLR_pil * g_tr_mult, HRL_pil * g_tr_mult, HRR_clean * g_tr_mult, collect_raw=False
            )
            if float(np.median(evms_p)) < float(np.median(evms1)) * 0.99:
                eq1, nv1, evms1, rots1, cL1, cR1, knocks = eq_p, nv_p, evms_p, rots_p, cL_p, cR_p, kn_p
                H_LL = HLL_clean * g_tr_mult
                H_LR = HLR_pil * g_tr_mult
                H_RL = HRL_pil * g_tr_mult
                H_RR = HRR_clean * g_tr_mult
                Y_L_tr_al = tr_al_L
                Y_R_tr_al = tr_al_R
                sig_pp = float(np.mean(np.abs(HLL_clean) ** 2) + np.mean(np.abs(HRR_clean) ** 2) + 1e-18)
                xt_pp = float(np.mean(np.abs(HLR_pil) ** 2) + np.mean(np.abs(HRL_pil) ** 2) + 1e-18)
                xtalk_db = round(float(10.0 * math.log10(xt_pp / sig_pp)), 2)
            else:
                break

    p1_it_st = 100 if is_mlc else (40 if is_v1_sp else 20)
    dd_it_st = 100 if is_mlc else (80 if is_v1_sp else 60)
    bits, rel, csi, erased, X_hat, ldpc_meta = _decode_grid(
        eq1, nv1, max_iter=p1_it_st, need_xhat=(not is_mlc),
    )
    dd_gain_db = 0.0
    nlc_gain_db = 0.0
    pre_dd_fb = None
    if n_data_syms >= 4:
        # Pass 2 (and optional Pass 3 for PAS when Pass 2 unlocks clean LDPC symbols!):
        # Weighted 2x2 MIMO DD-CE on flat physical channel H_ch + 7-tap delay-de-rotated SavGol denoising!
        def _run_mimo_dd_ce(
            X_cur: np.ndarray, evms_cur: list[float], rots_cur: list[np.ndarray],
            cL_cur: list[complex], cR_cur: list[complex], xt_cur: Optional[float], max_it_dd: int,
            yL_src: Optional[list[np.ndarray]] = None,
            yR_src: Optional[list[np.ndarray]] = None,
            H_pre: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
            vp_verified: bool = False,
        ):
            yL_use = yL_src if yL_src is not None else raw_YL
            yR_use = yR_src if yR_src is not None else raw_YR
            # On sparse-pilot pas-shannon (pilot_step >= 32), refine (rots_cur, cL_cur, cR_cur) across ALL active bins
            # via virtual pilots BEFORE estimating H_ch so 8-pilot CPE/SFO jitter does not blur DD-CE!
            if prof.pilot_step >= 32 and H_pre is not None:
                _, _, evms_vp, rots_vp, cL_vp, cR_vp, _ = _eq_pass_mimo(
                    H_pre[0] * g_tr_mult, H_pre[1] * g_tr_mult, H_pre[2] * g_tr_mult, H_pre[3] * g_tr_mult,
                    collect_raw=False, yL_override=yL_src, yR_override=yR_src,
                    X_vp=X_cur, vp_verified=vp_verified,
                )
                if float(np.median(evms_vp)) < float(np.median(evms_cur)):
                    evms_cur, rots_cur, cL_cur, cR_cur = evms_vp, rots_vp, cL_vp, cR_vp
            med_e = max(float(np.median(evms_cur)), 1e-7)
            K_b = len(pay_bins)
            a11 = np.zeros(K_b, dtype=np.complex128)
            a22 = np.zeros(K_b, dtype=np.complex128)
            a12 = np.zeros(K_b, dtype=np.complex128)
            bL1 = np.zeros(K_b, dtype=np.complex128)
            bL2 = np.zeros(K_b, dtype=np.complex128)
            bR1 = np.zeros(K_b, dtype=np.complex128)
            bR2 = np.zeros(K_b, dtype=np.complex128)
            dd_thr = max(3.5 * med_e, 5e-6) if prof.is_pas else max(5.0 * med_e, 0.0001)
            n_clean_d = sum(1 for e in evms_cur if e <= dd_thr)
            if n_clean_d < 16:
                dd_thr = max(5.0 * med_e, 0.0001)
                n_clean_d = sum(1 for e in evms_cur if e <= dd_thr)
            # When we have >=12 clean data symbols, weight training lightly (or 0) so clean data dominates!
            w_tr = 0.0 if (reuse_2x or n_clean_d >= (10 if is_256m else 16)) else (1.0 / med_e)
            tr_signs_R = (1.0, -1.0) if n_tr_dmt == 2 else (1.0, 1.0, -1.0, -1.0)
            if w_tr > 0.0:
                for m in range(n_tr_dmt):
                    xL = T_vec
                    xR = tr_signs_R[m] * T_vec
                    yL = Y_L_tr_al[m]
                    yR = Y_R_tr_al[m]
                    a11 += w_tr * (np.abs(xL) ** 2)
                    a22 += w_tr * (np.abs(xR) ** 2)
                    a12 += w_tr * (xL * np.conj(xR))
                    bL1 += w_tr * (yL * np.conj(xL))
                    bL2 += w_tr * (yL * np.conj(xR))
                    bR1 += w_tr * (yR * np.conj(xL))
                    bR2 += w_tr * (yR * np.conj(xR))
            for ds in range(n_data_syms):
                if evms_cur[ds] > dd_thr:
                    continue
                w_d = 1.0 / max(evms_cur[ds], 1e-7)
                s_i = n_hdr_syms + ds
                xL = np.zeros(K_b, dtype=np.complex128)
                xR = np.zeros(K_b, dtype=np.complex128)
                if slm_tbl_rx is not None:
                    mL_d, mR_d = slm_idx_L[ds], slm_idx_R[ds]
                    xL[pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2) * slm_tbl_rx[0][mL_d]
                    xR[pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2 + 1) * slm_tbl_rx[0][mR_d]
                    xL[data_local] = X_cur[ds * 2] * slm_tbl_rx[1][mL_d]
                    xR[data_local] = X_cur[ds * 2 + 1] * slm_tbl_rx[1][mR_d]
                else:
                    xL[pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2)
                    xR[pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2 + 1)
                    xL[data_local] = X_cur[ds * 2]
                    xR[data_local] = X_cur[ds * 2 + 1]
                if is_256m and aic_pilot:
                    # Exact MIMO algebra for per-symbol independent L/R TX amplitude scaling:
                    # move |cL|, |cR| onto TX side (xL, xR) and keep only phase exp(j*phi) on RX side!
                    aL_c = max(abs(cL_cur[ds]), 1e-6)
                    aR_c = max(abs(cR_cur[ds]), 1e-6)
                    xL *= g_tr_mult * aL_c
                    xR *= g_tr_mult * aR_c
                    yL = (yL_use[ds] * rots_cur[ds]) / (cL_cur[ds] / aL_c)
                    yR = (yR_use[ds] * rots_cur[ds]) / (cR_cur[ds] / aR_c)
                else:
                    xL *= g_tr_mult
                    xR *= g_tr_mult
                    yL = (yL_use[ds] * rots_cur[ds]) / cL_cur[ds]
                    yR = (yR_use[ds] * rots_cur[ds]) / cR_cur[ds]
                a11 += w_d * (np.abs(xL) ** 2)
                a22 += w_d * (np.abs(xR) ** 2)
                a12 += w_d * (xL * np.conj(xR))
                bL1 += w_d * (yL * np.conj(xL))
                bL2 += w_d * (yL * np.conj(xR))
                bR1 += w_d * (yR * np.conj(xL))
                bR2 += w_d * (yR * np.conj(xR))
            a21 = np.conj(a12)
            det_a = a11 * a22 - a12 * a21 + 1e-18
            H_LL_ch = (a22 * bL1 - a21 * bL2) / det_a
            H_LR_ch = (-a12 * bL1 + a11 * bL2) / det_a
            H_RL_ch = (a22 * bR1 - a21 * bR2) / det_a
            H_RR_ch = (-a12 * bR1 + a11 * bR2) / det_a
            if is_256m and (n_clean_d >= 20 or (vp_verified and n_clean_d >= 10)):
                # Empirical live win (+0.35..0.5 dB!): skip SavGol on diagonal H_LL/H_RR when >=20 clean symbols
                # (or >=10 verified symbols) eliminate estimation noise, avoiding group-delay curvature bias! Keep SavGol-5 on XT.
                if len(notched_local) > 0:
                    Hf_ll, r_ll = _interp_notched_derotated(H_LL_ch, k_abs, notched_local)
                    H_LL_ch = Hf_ll * np.conj(r_ll)
                    Hf_rr, r_rr = _interp_notched_derotated(H_RR_ch, k_abs, notched_local)
                    H_RR_ch = Hf_rr * np.conj(r_rr)
                H_LR_ch = _smooth_channel_savgol(H_LR_ch, k_abs, win=5, notched_local=notched_local)
                H_RL_ch = _smooth_channel_savgol(H_RL_ch, k_abs, win=5, notched_local=notched_local)
            elif can_reuse_or_256m:
                sg_w = 17 if (is_256m and n_fft >= 4096) else (9 if (is_256m and n_fft >= 2048) else 7)
                H_LL_ch = _smooth_channel_savgol(H_LL_ch, k_abs, win=sg_w, notched_local=notched_local)
                H_LR_ch = _smooth_channel_savgol(H_LR_ch, k_abs, win=sg_w, notched_local=notched_local)
                H_RL_ch = _smooth_channel_savgol(H_RL_ch, k_abs, win=sg_w, notched_local=notched_local)
                H_RR_ch = _smooth_channel_savgol(H_RR_ch, k_abs, win=sg_w, notched_local=notched_local)
            elif len(notched_local) > 0:
                for H_arr_name, H_arr in (("LL", H_LL_ch), ("LR", H_LR_ch), ("RL", H_RL_ch), ("RR", H_RR_ch)):
                    Hf_a, r_a = _interp_notched_derotated(H_arr, k_abs, notched_local)
                    H_arr[:] = Hf_a * np.conj(r_a)
            eq_n, nv_n, evms_n, rots_n, cL_n, cR_n, kn_n = _eq_pass_mimo(
                H_LL_ch * g_tr_mult, H_LR_ch * g_tr_mult, H_RL_ch * g_tr_mult, H_RR_ch * g_tr_mult,
                collect_raw=False, yL_override=yL_src, yR_override=yR_src,
                X_vp=(X_cur if prof.pilot_step >= 32 else None), vp_verified=vp_verified,
            )
            sig_p = float(np.mean(np.abs(H_LL_ch) ** 2) + np.mean(np.abs(H_RR_ch) ** 2) + 1e-18)
            xt_p = float(np.mean(np.abs(H_LR_ch) ** 2) + np.mean(np.abs(H_RL_ch) ** 2) + 1e-18)
            xt_n = round(float(10.0 * math.log10(xt_p / sig_p)), 2)
            b_n, r_n, c_n, er_n, xh_n, lm_n = _decode_grid(eq_n, nv_n, max_iter=max_it_dd)
            return b_n, r_n, c_n, er_n, xh_n, lm_n, evms_n, rots_n, cL_n, cR_n, kn_n, xt_n, (H_LL_ch, H_LR_ch, H_RL_ch, H_RR_ch)

        p1_ok = ldpc_meta[0] if ldpc_meta is not None else 0
        p1_ver = (ldpc_meta is not None and ldpc_meta[0] == ldpc_meta[1])
        p1_done = p1_ver or _pas_cauchy_recoverable(prof, rs_stream_len, erased)
        H_best = (H_LL / g_tr_mult, H_LR / g_tr_mult, H_RL / g_tr_mult, H_RR / g_tr_mult)
        rots_best, cL_best, cR_best = rots1, cL1, cR1
        # P1 work elimination on pas-256m: if Pass-1 already hit 100% or Cauchy-recoverable CWs, skip redundant passes!
        if not (is_256m and p1_done):
            if X_hat is None and is_mlc:
                X_hat = _reconstruct_mlc_xhat(eq1, layout, bits, erased)
            b2, r2, c2, er2, xh2, lm2, evms2, rots2, cL2, cR2, knocks2, xt2, H2 = _run_mimo_dd_ce(
                X_hat, evms1, rots1, cL1, cR1, xtalk_db, dd_it_st, H_pre=H_best, vp_verified=p1_ver,
            )
            if (lm2 is not None and lm2[0] > p1_ok) or float(np.median(evms2)) <= float(np.median(evms1)) * 1.05:
                pre_dd_fb = (bits, rel, csi, erased, evms1, knocks, xtalk_db, ldpc_meta)
                dd_gain_db = round(float(10.0 * math.log10((float(np.median(evms1)) + 1e-12) / (float(np.median(evms2)) + 1e-12))), 2)
                bits, rel, csi, erased, X_hat, ldpc_meta, evms1, knocks, xtalk_db = b2, r2, c2, er2, xh2, lm2, evms2, knocks2, xt2
                H_best, rots_best, cL_best, cR_best = H2, rots2, cL2, cR2
                p2_done = (lm2 is not None and lm2[0] == lm2[1]) or _pas_cauchy_recoverable(prof, rs_stream_len, er2)
                if prof.is_pas and lm2 is not None and (lm2[0] > p1_ok or lm2[0] < lm2[1]) and not (is_256m and p2_done):
                    p2_ver = (lm2[0] == lm2[1])
                    b3, r3, c3, er3, xh3, lm3, evms3, rots3, cL3, cR3, knocks3, xt3, H3 = _run_mimo_dd_ce(
                        X_hat, evms1, rots2, cL2, cR2, xtalk_db, dd_it_st, H_pre=H_best, vp_verified=p2_ver,
                    )
                    if lm3 is not None and (lm3[0] > lm2[0] or (lm3[0] == lm2[0] and float(np.median(evms3)) < float(np.median(evms1)))):
                        dd_gain_db = round(float(10.0 * math.log10((float(np.median(pre_dd_fb[4])) + 1e-12) / (float(np.median(evms3)) + 1e-12))), 2)
                        bits, rel, csi, erased, X_hat, ldpc_meta, evms1, knocks, xtalk_db = b3, r3, c3, er3, xh3, lm3, evms3, knocks3, xt3
                        H_best, rots_best, cL_best, cR_best = H3, rots3, cL3, cR3

        # SF1 Pass-2 187.5 Hz Joint L+R All-Data Time-Domain Matched-Filter Warp (fires ONLY if not recoverable!
        # On long clean-EVM pas-mlc bursts (>48 syms with EVM <= -55 dB), skip to avoid 150s wasted CPU when AIC pilot is locked!)
        is_256m_rec = is_256m and (
            (ldpc_meta is not None and ldpc_meta[0] == ldpc_meta[1])
            or _pas_cauchy_recoverable(prof, rs_stream_len, erased)
        )
        allow_mf_mlc = (not is_mlc) or (n_data_syms <= 48) or (float(np.median(evms1)) > 3.2e-6)
        if is_256m and aic_pilot and ldpc_meta is not None and not is_256m_rec and n_data_syms >= 8 and allow_mf_mlc:
            try:
                spv1 = _get_shannon_phy()
                f_pil_hz = _PAS_256M_PILOT_HZ_BASE * RATE_MULT
                g_half_aic = max(8, 16 * (n_fft // (2048 * RATE_MULT))) if n_fft >= 2048 * RATE_MULT else 8
                f_notch_aic = (175.0 if n_fft >= 4096 * RATE_MULT else 130.0) * RATE_MULT
                n_notch_aic = 101 if n_fft >= 8192 * RATE_MULT else (77 if n_fft >= 4096 * RATE_MULT else 45)
                well_rx = spv1.build_aic_guard_well(
                    n_fft, n_cp, pay_bins, fs=FS, f_pil=f_pil_hz,
                    g_half=g_half_aic, f_notch_half=f_notch_aic, n_notch=n_notch_aic, ridge=1e-8,
                )
                g_bins_rx = well_rx["guard_bins"]
                n_tr_mf = 0 if (reuse_tr or reuse_2x) else n_tr_dmt
                n_tot_mf = n_tr_mf + n_data_syms
                X_mf_L = np.zeros((n_tot_mf, len(pay_bins)), dtype=np.complex128)
                X_mf_R = np.zeros((n_tot_mf, len(pay_bins)), dtype=np.complex128)
                if n_tr_mf > 0:
                    tr_sr_mf = (1.0, -1.0) if n_tr_mf == 2 else (1.0, 1.0, -1.0, -1.0)
                    for m_t, s_r in enumerate(tr_sr_mf):
                        X_mf_L[m_t] = T_vec
                        X_mf_R[m_t] = s_r * T_vec
                for ds in range(n_data_syms):
                    s_i = n_hdr_syms + ds
                    scL_mf = float(np.real(cL_best[ds])) if is_256m else 1.0
                    scR_mf = float(np.real(cR_best[ds])) if is_256m else 1.0
                    if slm_tbl_rx is not None:
                        mL_mf, mR_mf = slm_idx_L[ds], slm_idx_R[ds]
                        X_mf_L[n_tr_mf + ds, pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2) * slm_tbl_rx[0][mL_mf] * scL_mf
                        X_mf_R[n_tr_mf + ds, pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2 + 1) * slm_tbl_rx[0][mR_mf] * scR_mf
                        X_mf_L[n_tr_mf + ds, data_local] = X_hat[ds * 2] * slm_tbl_rx[1][mL_mf] * scL_mf
                        X_mf_R[n_tr_mf + ds, data_local] = X_hat[ds * 2 + 1] * slm_tbl_rx[1][mR_mf] * scR_mf
                    else:
                        X_mf_L[n_tr_mf + ds, pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2) * scL_mf
                        X_mf_R[n_tr_mf + ds, pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2 + 1) * scR_mf
                        X_mf_L[n_tr_mf + ds, data_local] = X_hat[ds * 2] * scL_mf
                        X_mf_R[n_tr_mf + ds, data_local] = X_hat[ds * 2 + 1] * scR_mf
                G_mf_L = spv1.apply_aic_guard_well_batch(X_mf_L, well_rx)
                G_mf_R = spv1.apply_aic_guard_well_batch(X_mf_R, well_rx)
                sym_sc_mf = 0.20 / (math.sqrt(2.0 * len(pay_bins)) / float(n_fft))
                tL_parts, tR_parts = [], []
                for bi_s in range(n_tot_mf):
                    FL = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
                    FR = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
                    FL[pay_bins] = X_mf_L[bi_s]; FL[g_bins_rx] = G_mf_L[bi_s]
                    FR[pay_bins] = X_mf_R[bi_s]; FR[g_bins_rx] = G_mf_R[bi_s]
                    tL = np.fft.irfft(FL, n=n_fft) * sym_sc_mf
                    tR = np.fft.irfft(FR, n=n_fft) * sym_sc_mf
                    tL_parts.append(np.concatenate([tL[-n_cp:], tL]))
                    tR_parts.append(np.concatenate([tR[-n_cp:], tR]))
                x_mf_L = np.concatenate(tL_parts)
                x_mf_R = np.concatenate(tR_parts)
                seg_lo_mf = int(round(eff_tr_start)) if n_tr_mf > 0 else int(round(dmt_train_start))
                seg_hi_mf = min(len(rx_work), seg_lo_mf + len(x_mf_L))
                if seg_lo_mf >= 0 and (seg_hi_mf - seg_lo_mf) >= max(4096, len(x_mf_L) - n_sym):
                    # Strip narrowband continuous 22.5 kHz clock pilot from rx segment before MF-warp so it never masks residual!
                    rx_mf_in = rx_work[seg_lo_mf:seg_hi_mf].copy()
                    n_mfi = len(rx_mf_in)
                    mix_mf = np.exp(-1j * 2.0 * math.pi * f_pil_hz * np.arange(n_mfi, dtype=np.float64) / float(FS))
                    f_mfi = np.abs(np.fft.fftfreq(n_mfi, 1.0 / float(FS)))
                    for ch_m in range(2):
                        F_zm = np.fft.fft(rx_mf_in[:, ch_m] * mix_mf)
                        F_zm[f_mfi > 160.0 * RATE_MULT] = 0.0
                        rx_mf_in[:, ch_m] -= 2.0 * np.real(np.fft.ifft(F_zm) * np.conj(mix_mf))
                    rx_mf_seg, mf_g_db, _ = spv1.subsymbol_matched_filter_warp(
                        rx_mf_in, x_mf_L, x_mf_R, spv1.kaiser_sinc_warp_f64,
                        win=256 * RATE_MULT, fir_len=257, n_passes=3,
                    )
                    if mf_g_db >= 0.20:
                        rx_mf_full = rx_work.copy()
                        rx_mf_full[seg_lo_mf:seg_hi_mf] = rx_mf_seg
                        yL_mf = [np.fft.rfft(rx_mf_full[raw_i0[ds] : raw_i0[ds] + n_fft, 0], n=n_fft)[pay_bins] for ds in range(n_data_syms)]
                        yR_mf = [np.fft.rfft(rx_mf_full[raw_i0[ds] : raw_i0[ds] + n_fft, 1], n=n_fft)[pay_bins] for ds in range(n_data_syms)]
                        bm, rm, cm, erm, xhm, lmm, evmsm, rots_m, cL_m, cR_m, knocksm, xtm, Hm = _run_mimo_dd_ce(
                            X_hat, evms1, rots_best, cL_best, cR_best, xtalk_db, dd_it_st,
                            yL_src=yL_mf, yR_src=yR_mf, H_pre=H_best,
                            vp_verified=(ldpc_meta[0] == ldpc_meta[1]),
                        )
                        cur_ok_m = ldpc_meta[0]
                        new_ok_m = lmm[0] if lmm is not None else 0
                        if new_ok_m > cur_ok_m or (new_ok_m == cur_ok_m and float(np.median(evmsm)) < float(np.median(evms1)) * 0.97):
                            if pre_dd_fb is None:
                                pre_dd_fb = (bits, rel, csi, erased, evms1, knocks, xtalk_db, ldpc_meta)
                            bits, rel, csi, erased, X_hat, ldpc_meta, evms1, knocks, xtalk_db = bm, rm, cm, erm, xhm, lmm, evmsm, knocksm, xtm
                            H_best, rots_best, cL_best, cR_best = Hm, rots_m, cL_m, cR_m
                            raw_YL[:] = yL_mf
                            raw_YR[:] = yR_mf
                            rx_work = rx_mf_full
                            dd_gain_db = round(float(10.0 * math.log10((float(np.median(pre_dd_fb[4])) + 1e-12) / (float(np.median(evms1)) + 1e-12))), 2)
                            # One extra DD-CE polish if Pass-2 MF warp unlocked more CWs (skip if Cauchy already recovers!)
                            if (
                                lmm is not None
                                and new_ok_m > cur_ok_m
                                and new_ok_m < lmm[1]
                                and not (is_256m and _pas_cauchy_recoverable(prof, rs_stream_len, erm))
                            ):
                                bm2, rm2, cm2, erm2, xhm2, lmm2, evmsm2, rots_m2, cL_m2, cR_m2, knocksm2, xtm2, Hm2 = _run_mimo_dd_ce(
                                    X_hat, evms1, rots_best, cL_best, cR_best, xtalk_db, dd_it_st,
                                    yL_src=yL_mf, yR_src=yR_mf, H_pre=H_best, vp_verified=False,
                                )
                                if lmm2 is not None and lmm2[0] > new_ok_m:
                                    bits, rel, csi, erased, X_hat, ldpc_meta, evms1, knocks, xtalk_db = bm2, rm2, cm2, erm2, xhm2, lmm2, evmsm2, knocksm2, xtm2
                                    H_best, rots_best, cL_best, cR_best = Hm2, rots_m2, cL_m2, cR_m2
            except Exception:
                pass

        # v0.8 RX-Only Data-Free 4x Anti-Aliased Pilot-Fit Hermite NLC (strictly zero-downside gated!)
        # FL1 work elimination: skip NLC completely on pas-256m when CWs already converged or Cauchy-recoverable!
        is_256m_rec2 = is_256m and (
            (ldpc_meta is not None and ldpc_meta[0] == ldpc_meta[1])
            or _pas_cauchy_recoverable(prof, rs_stream_len, erased)
        )
        run_nlc_gate = prof.is_pas and n_data_syms >= 12 and not is_256m_rec2
        if run_nlc_gate:
            yL_cur, yR_cur = raw_YL, raw_YR
            # Clean raw untouched training symbols (never pre-NLC pilot-bootstrap-rotated Y_L_tr_al!)
            trL_cur, trR_cur = list(Y_L_tr_raw), list(Y_R_tr_raw)
            H_nlc = H_best
            rots_nlc, cL_nlc, cR_nlc = rots_best, cL_best, cR_best
            evms_nlc, xh_nlc = evms1, X_hat
            evm_pre_nlc = float(np.median(evms1))
            pre_teq_YL: Optional[list[np.ndarray]] = None
            pre_teq_YR: Optional[list[np.ndarray]] = None
            pre_teq_trL: Optional[list[np.ndarray]] = None
            pre_teq_trR: Optional[list[np.ndarray]] = None
            if rx_pre_teq is not None and W_teq_L is not None and W_teq_R is not None:
                pre_teq_YL = [np.fft.rfft(rx_pre_teq[raw_i0[ds] : raw_i0[ds] + n_fft, 0], n=n_fft)[pay_bins] for ds in range(n_data_syms)]
                pre_teq_YR = [np.fft.rfft(rx_pre_teq[raw_i0[ds] : raw_i0[ds] + n_fft, 1], n=n_fft)[pay_bins] for ds in range(n_data_syms)]
                pre_teq_trL = [] if reuse_2x else [
                    _extract_fft(rx_pre_teq[:, 0], eff_tr_start + m * n_sym, pay_bins, n_cp, n_fft=n_fft, pb_override=pb)[0]
                    for m in range(n_tr_dmt)
                ]
                pre_teq_trR = [] if reuse_2x else [
                    _extract_fft(rx_pre_teq[:, 1], eff_tr_start + m * n_sym, pay_bins, n_cp, n_fft=n_fft, pb_override=pb)[0]
                    for m in range(n_tr_dmt)
                ]
            n_nlc_iters = 3 if is_v1_sp else 2
            for _nlc_it in range(n_nlc_iters):
                tr_out_nlc: list = []
                pre_out_nlc: list = []
                yL_nlc, yR_nlc, g_nlc = _dd_hermite_nlc(
                    yL_cur, yR_cur, rots_nlc, cL_nlc, cR_nlc,
                    H_nlc[0] * g_tr_mult, H_nlc[1] * g_tr_mult, H_nlc[2] * g_tr_mult, H_nlc[3] * g_tr_mult,
                    xh_nlc, evms_nlc, pay_bins, pilot_local, data_local, n_hdr_syms, n_fft=n_fft,
                    pre_teq_YL=pre_teq_YL, pre_teq_YR=pre_teq_YR, W_teq_L=W_teq_L, W_teq_R=W_teq_R,
                    include_cross_mem=is_v1_sp,
                    extra_YL=(trL_cur if (n_pay_pilots < 16 and len(trL_cur) > 0) else None),
                    extra_YR=(trR_cur if (n_pay_pilots < 16 and len(trR_cur) > 0) else None),
                    extra_pre_YL=(pre_teq_trL if (pre_teq_trL is not None and len(pre_teq_trL) > 0) else None),
                    extra_pre_YR=(pre_teq_trR if (pre_teq_trR is not None and len(pre_teq_trR) > 0) else None),
                    extra_out=(tr_out_nlc if (n_pay_pilots < 16 and len(trL_cur) > 0) else None),
                    pre_out=(pre_out_nlc if pre_teq_YL is not None else None),
                    slm_pil_L=([slm_tbl_rx[0][m] for m in slm_idx_L] if slm_tbl_rx is not None else None),
                    slm_pil_R=([slm_tbl_rx[0][m] for m in slm_idx_R] if slm_tbl_rx is not None else None),
                )
                if g_nlc < 0.35:
                    break
                # Rebuild a distortion-free, data-free 2x2 MIMO H:
                # - Dense pilots (>=16): spline across cleaned data pilots
                # - Sparse pilots (<16, e.g. pas-shannon): clean the 4 Hadamard training symbols directly (all 484 bins!)
                H_seed = H_nlc
                if reuse_tr and n_data_syms >= 12 and n_pay_pilots >= 16:
                    pa11 = np.zeros(n_pay_pilots, dtype=np.complex128)
                    pa22 = np.zeros(n_pay_pilots, dtype=np.complex128)
                    pa12 = np.zeros(n_pay_pilots, dtype=np.complex128)
                    pbL1 = np.zeros(n_pay_pilots, dtype=np.complex128)
                    pbL2 = np.zeros(n_pay_pilots, dtype=np.complex128)
                    pbR1 = np.zeros(n_pay_pilots, dtype=np.complex128)
                    pbR2 = np.zeros(n_pay_pilots, dtype=np.complex128)
                    med_en = max(float(np.median(evms_nlc)), 1e-7)
                    g_pil_n = g_tr_mult[pilot_local]
                    n_pc = 0
                    for ds in range(n_data_syms):
                        if evms_nlc[ds] > max(4.0 * med_en, 1e-4):
                            continue
                        w_d = 1.0 / max(evms_nlc[ds], 1e-7)
                        s_i = n_hdr_syms + ds
                        pL = _pilot_symbols(n_pay_pilots, s_i * 2) * g_pil_n
                        pR = _pilot_symbols(n_pay_pilots, s_i * 2 + 1) * g_pil_n
                        yLp = (yL_nlc[ds][pilot_local] * rots_nlc[ds][pilot_local]) / cL_nlc[ds]
                        yRp = (yR_nlc[ds][pilot_local] * rots_nlc[ds][pilot_local]) / cR_nlc[ds]
                        pa11 += w_d * (np.abs(pL) ** 2)
                        pa22 += w_d * (np.abs(pR) ** 2)
                        pa12 += w_d * (pL * np.conj(pR))
                        pbL1 += w_d * (yLp * np.conj(pL))
                        pbL2 += w_d * (yLp * np.conj(pR))
                        pbR1 += w_d * (yRp * np.conj(pL))
                        pbR2 += w_d * (yRp * np.conj(pR))
                        n_pc += 1
                    if n_pc >= 10:
                        pa21 = np.conj(pa12)
                        pdet = pa11 * pa22 - pa12 * pa21 + 1e-18
                        H_seed = (
                            _interp_from_pilots_mimo((pa22 * pbL1 - pa21 * pbL2) / pdet, k_pil, k_abs),
                            _interp_from_pilots_mimo((-pa12 * pbL1 + pa11 * pbL2) / pdet, k_pil, k_abs),
                            _interp_from_pilots_mimo((pa22 * pbR1 - pa21 * pbR2) / pdet, k_pil, k_abs),
                            _interp_from_pilots_mimo((-pa12 * pbR1 + pa11 * pbR2) / pdet, k_pil, k_abs),
                        )
                elif can_reuse_or_256m and n_pay_pilots < 16 and len(tr_out_nlc) >= 2:
                    trL_c, trR_c = tr_out_nlc[0], tr_out_nlc[1]
                    if len(trL_c) == 2:
                        YLp_c, YLn_c = trL_c[0], trL_c[1]
                        YRp_c, YRn_c = trR_c[0], trR_c[1]
                    else:
                        # Re-align cleaned raw training symbols across all active bins (eliminates pre-NLC even-order slip & 8-pilot jitter!)
                        w01_c = np.abs(trL_c[0]) ** 2 + np.abs(trR_c[0]) ** 2
                        t01_c = _ml_fit_tau(trL_c[1] * np.conj(trL_c[0]) + trR_c[1] * np.conj(trR_c[0]), w01_c, k_abs, 0.0, n_fft=n_fft)
                        w23_c = np.abs(trL_c[2]) ** 2 + np.abs(trR_c[2]) ** 2
                        t23_c = _ml_fit_tau(trL_c[3] * np.conj(trL_c[2]) + trR_c[3] * np.conj(trR_c[2]), w23_c, k_abs, t01_c, n_fft=n_fft)
                        tau_c = (0.0, t01_c, 1.5 * t01_c + 0.5 * t23_c, 1.5 * t01_c + 1.5 * t23_c)
                        trL_a = [trL_c[m] * np.exp(-1j * scale_k * tau_c[m] * k_abs) for m in range(N_TRAIN)]
                        trR_a = [trR_c[m] * np.exp(-1j * scale_k * tau_c[m] * k_abs) for m in range(N_TRAIN)]
                        YLp_c, YLn_c = 0.5 * (trL_a[0] + trL_a[1]), 0.5 * (trL_a[2] + trL_a[3])
                        YRp_c, YRn_c = 0.5 * (trR_a[0] + trR_a[1]), 0.5 * (trR_a[2] + trR_a[3])
                    H_seed = (
                        _smooth_channel_savgol(0.5 * (YLp_c + YLn_c) / T_vec, k_abs, notched_local=notched_local),
                        _smooth_channel_savgol(0.5 * (YLp_c - YLn_c) / T_vec, k_abs, notched_local=notched_local),
                        _smooth_channel_savgol(0.5 * (YRp_c + YRn_c) / T_vec, k_abs, notched_local=notched_local),
                        _smooth_channel_savgol(0.5 * (YRp_c - YRn_c) / T_vec, k_abs, notched_local=notched_local),
                    )
                # Equalize NLC-cleaned symbols with distortion-free H_seed, then refine full-band H via DD-CE!
                # Only use X_vp on eq_n1 if at least one CW was already verified (avoids dragging clean symbols
                # toward old distorted hard-sliced decisions!).
                has_ok_prev = (ldpc_meta is not None and ldpc_meta[0] > 0)
                eq_n1, nv_n1, evms_n1, rots_n1, cL_n1, cR_n1, kn_n1 = _eq_pass_mimo(
                    H_seed[0] * g_tr_mult, H_seed[1] * g_tr_mult, H_seed[2] * g_tr_mult, H_seed[3] * g_tr_mult,
                    collect_raw=False, yL_override=yL_nlc, yR_override=yR_nlc,
                    X_vp=(xh_nlc if (prof.pilot_step >= 32 and has_ok_prev) else None),
                    vp_verified=(ldpc_meta is not None and ldpc_meta[0] == ldpc_meta[1]),
                )
                bn1, rn1, cn1, ern1, xhn1, lmn1 = _decode_grid(eq_n1, nv_n1, max_iter=dd_it_st)
                n1_rec_256m = is_256m and (
                    (lmn1 is not None and lmn1[0] == lmn1[1])
                    or _pas_cauchy_recoverable(prof, rs_stream_len, ern1)
                )
                if n1_rec_256m:
                    bn, rn, cn, ern, xhn, lmn, evmsn, knocksn, xtn = bn1, rn1, cn1, ern1, xhn1, lmn1, evms_n1, kn_n1, xtalk_db
                    rots_n2, cL_n2, cR_n2, H_n2 = rots_n1, cL_n1, cR_n1, H_seed
                else:
                    bn, rn, cn, ern, xhn, lmn, evmsn, rots_n2, cL_n2, cR_n2, knocksn, xtn, H_n2 = _run_mimo_dd_ce(
                        xhn1, evms_n1, rots_n1, cL_n1, cR_n1, xtalk_db, dd_it_st,
                        yL_src=yL_nlc, yR_src=yR_nlc, H_pre=H_seed,
                        vp_verified=(lmn1 is not None and lmn1[0] == lmn1[1]),
                    )
                    n1_ok = lmn1[0] if lmn1 is not None else 0
                    n2_ok = lmn[0] if lmn is not None else 0
                    # On sparse-pilot 64m, never let 0/N hard-sliced DD-CE overwrite clean 484-bin H_seed!
                    if n1_ok > n2_ok or (n1_ok == n2_ok and (n2_ok == 0 and prof.pas_mode == "64m" or float(np.median(evms_n1)) < float(np.median(evmsn)))):
                        bn, rn, cn, ern, xhn, lmn, evmsn, knocksn, xtn = bn1, rn1, cn1, ern1, xhn1, lmn1, evms_n1, kn_n1, xtalk_db
                        rots_n2, cL_n2, cR_n2, H_n2 = rots_n1, cL_n1, cR_n1, H_seed
                cur_ok = ldpc_meta[0] if ldpc_meta is not None else 0
                new_ok = lmn[0] if lmn is not None else 0
                if new_ok > cur_ok or (new_ok == cur_ok and float(np.median(evmsn)) < float(np.median(evms1)) * 0.98):
                    if pre_dd_fb is None:
                        pre_dd_fb = (bits, rel, csi, erased, evms1, knocks, xtalk_db, ldpc_meta)
                    bits, rel, csi, erased, X_hat, ldpc_meta, evms1, knocks, xtalk_db = bn, rn, cn, ern, xhn, lmn, evmsn, knocksn, xtn
                    nlc_gain_db = round(float(10.0 * math.log10((evm_pre_nlc + 1e-12) / (float(np.median(evms1)) + 1e-12))), 2)
                    dd_gain_db = round(float(10.0 * math.log10((float(np.median(pre_dd_fb[4])) + 1e-12) / (float(np.median(evms1)) + 1e-12))), 2)
                    yL_cur, yR_cur = yL_nlc, yR_nlc
                    if len(pre_out_nlc) == 2:
                        pre_teq_YL, pre_teq_YR = pre_out_nlc[0], pre_out_nlc[1]
                    if len(tr_out_nlc) >= 2:
                        trL_cur, trR_cur = tr_out_nlc[0], tr_out_nlc[1]
                        if len(tr_out_nlc) == 4 and pre_teq_trL is not None:
                            pre_teq_trL, pre_teq_trR = tr_out_nlc[2], tr_out_nlc[3]
                    H_nlc, rots_nlc, cL_nlc, cR_nlc, evms_nlc, xh_nlc = H_n2, rots_n2, cL_n2, cR_n2, evms1, X_hat
                    H_best, rots_best, cL_best, cR_best = H_n2, rots_n2, cL_n2, cR_n2
                    if lmn is not None and (lmn[0] == lmn[1] or (is_256m and _pas_cauchy_recoverable(prof, rs_stream_len, ern))):
                        break
                else:
                    break

            # v1.0/v1.1 Pass-2 Full-Band 4x Anti-Aliased Volterra + Cross-Memory + TX/DAC Wiener-Hammerstein NLC:
            # FL1 clean-link gating: fires ONLY when CWs haven't converged, Hermite detected distortion, or rx_peak > -2.5 dBFS!
            cur_ok_v = ldpc_meta[0] if ldpc_meta is not None else 0
            tot_cws_v = ldpc_meta[1] if ldpc_meta is not None else 0
            rx_pk_db = float(20.0 * math.log10(float(np.max(np.abs(rx_work))) + 1e-12))
            is_256m_rec3 = is_256m and (cur_ok_v == tot_cws_v or _pas_cauchy_recoverable(prof, rs_stream_len, erased))
            if is_v1_sp and not is_256m_rec3 and (cur_ok_v < tot_cws_v or nlc_gain_db > 0.0 or (not is_256m and rx_pk_db > -2.5)):
                try:
                    spv1 = _get_shannon_phy()
                    v_src_L = yL_cur
                    v_src_R = yR_cur
                    for _v_it in range(2):
                        if slm_tbl_rx is not None:
                            X_hat_v = np.empty_like(X_hat)
                            for ds_v in range(n_data_syms):
                                X_hat_v[ds_v * 2] = X_hat[ds_v * 2] * slm_tbl_rx[1][slm_idx_L[ds_v]]
                                X_hat_v[ds_v * 2 + 1] = X_hat[ds_v * 2 + 1] * slm_tbl_rx[1][slm_idx_R[ds_v]]

                            def _pilot_fn_v(n_p: int, p_idx: int) -> np.ndarray:
                                ds_p = (p_idx // 2) - n_hdr_syms
                                base_p = _pilot_symbols(n_p, p_idx)
                                if 0 <= ds_p < n_data_syms:
                                    m_p = slm_idx_L[ds_p] if ((p_idx & 1) == 0) else slm_idx_R[ds_p]
                                    return base_p * slm_tbl_rx[0][m_p]
                                return base_p
                        else:
                            X_hat_v = X_hat
                            _pilot_fn_v = _pilot_symbols
                        yL_v, yR_v, g_v = spv1.volterra_4x_data_aided_nlc(
                            v_src_L, v_src_R, rots_best, cL_best, cR_best,
                            H_best[0] * g_tr_mult, H_best[1] * g_tr_mult, H_best[2] * g_tr_mult, H_best[3] * g_tr_mult,
                            X_hat_v, evms1, pay_bins, pilot_local, data_local, _pilot_fn_v, n_hdr_syms, n_fft=n_fft,
                        )
                        if g_v < 0.15:
                            break
                        v_ver = (ldpc_meta is not None and ldpc_meta[0] == ldpc_meta[1])
                        eq_v1, nv_v1, evms_v1, rots_v1, cL_v1, cR_v1, kn_v1 = _eq_pass_mimo(
                            H_best[0] * g_tr_mult, H_best[1] * g_tr_mult, H_best[2] * g_tr_mult, H_best[3] * g_tr_mult,
                            collect_raw=False, yL_override=yL_v, yR_override=yR_v,
                            X_vp=(X_hat if prof.pilot_step >= 32 else None), vp_verified=v_ver,
                        )
                        bv1, rv1, cv1, erv1, xhv1, lmv1 = _decode_grid(eq_v1, nv_v1, max_iter=dd_it_st)
                        v1_rec_256m = is_256m and (
                            (lmv1 is not None and lmv1[0] == lmv1[1])
                            or _pas_cauchy_recoverable(prof, rs_stream_len, erv1)
                        )
                        if v1_rec_256m:
                            bv, rv, cv, erv, xhv, lmv, evmsv, knocksv, xtv = bv1, rv1, cv1, erv1, xhv1, lmv1, evms_v1, kn_v1, xtalk_db
                            rots_v2, cL_v2, cR_v2, H_v2 = rots_v1, cL_v1, cR_v1, H_best
                        else:
                            bv, rv, cv, erv, xhv, lmv, evmsv, rots_v2, cL_v2, cR_v2, knocksv, xtv, H_v2 = _run_mimo_dd_ce(
                                xhv1, evms_v1, rots_v1, cL_v1, cR_v1, xtalk_db, dd_it_st,
                                yL_src=yL_v, yR_src=yR_v, H_pre=H_best,
                                vp_verified=(lmv1 is not None and lmv1[0] == lmv1[1]),
                            )
                            v1_ok = lmv1[0] if lmv1 is not None else 0
                            v2_ok = lmv[0] if lmv is not None else 0
                            if v1_ok > v2_ok or (v1_ok == v2_ok and float(np.median(evms_v1)) < float(np.median(evmsv))):
                                bv, rv, cv, erv, xhv, lmv, evmsv, knocksv, xtv = bv1, rv1, cv1, erv1, xhv1, lmv1, evms_v1, kn_v1, xtalk_db
                                rots_v2, cL_v2, cR_v2, H_v2 = rots_v1, cL_v1, cR_v1, H_best
                        cur_ok_now = ldpc_meta[0] if ldpc_meta is not None else 0
                        new_ok_v = lmv[0] if lmv is not None else 0
                        if new_ok_v > cur_ok_now or (new_ok_v == cur_ok_now and float(np.median(evmsv)) < float(np.median(evms1)) * 0.98):
                            if pre_dd_fb is None:
                                pre_dd_fb = (bits, rel, csi, erased, evms1, knocks, xtalk_db, ldpc_meta)
                            bits, rel, csi, erased, X_hat, ldpc_meta, evms1, knocks, xtalk_db = bv, rv, cv, erv, xhv, lmv, evmsv, knocksv, xtv
                            nlc_gain_db = round(float(10.0 * math.log10((evm_pre_nlc + 1e-12) / (float(np.median(evms1)) + 1e-12))), 2)
                            dd_gain_db = round(float(10.0 * math.log10((float(np.median(pre_dd_fb[4])) + 1e-12) / (float(np.median(evms1)) + 1e-12))), 2)
                            H_best, rots_best, cL_best, cR_best = H_v2, rots_v2, cL_v2, cR_v2
                            if lmv is not None and (
                                (is_256m and (lmv[0] == lmv[1] or _pas_cauchy_recoverable(prof, rs_stream_len, erv)))
                                or (lmv[0] == lmv[1] and _v_it == 0 and cur_ok_now == lmv[1])
                            ):
                                break
                        else:
                            break
                except Exception:
                    pass

    return bits, rel, csi, est_ppm, lin_res_rms, timing_pts, evms1, xtalk_db, knocks, dd_gain_db, pre_dd_fb, erased, ldpc_meta, nlc_gain_db, pb, teq_gain_db


def _crc_verified_frozen(frz: Optional[dict[int, tuple]]) -> Optional[dict[int, tuple]]:
    """Extract strictly CRC-32-verified frozen CWs for safe forwarding across _sco_pass restarts."""
    if not frz:
        return None
    out = {ci: v for ci, v in frz.items() if len(v) >= 5 and bool(v[4])}
    return out if out else None


def decode_audio_to_bytes(
    rx: np.ndarray,
    stealth: bool = False,
    cal_overrides: Optional[dict] = None,
    chirp_hint: Optional[tuple[int, float]] = None,
    diag: bool = False,
    delta_base: Optional[bytes] = None,
    delta_cache: Optional[DeltaBaseCache] = None,
    _sco_ppm_applied: float = 0.0,
    _sco_pass: int = 0,
    _warp_applied: bool = False,
    _coarse_done: bool = False,
    _aic_wide_pilot: bool = False,
    _rx_pk4_dbfs: Optional[float] = None,
    _rx_pk1_dbfs: Optional[float] = None,
    _frozen_seed: Optional[dict[int, tuple]] = None,
) -> tuple[bytes, dict]:
    t0 = time.perf_counter()
    rx = np.asarray(rx, dtype=np.float64)
    rx_mono_view = rx.mean(axis=1) if rx.ndim > 1 else rx

    chirp_ref = _build_chirp(15200.0, 19500.0) if stealth else _build_chirp(CHIRP_F0, CHIRP_F1)
    if chirp_hint is not None:
        chirp_idx, chirp_snr = chirp_hint
    else:
        chirp_idx, chirp_snr = _find_chirp_start(rx_mono_view, chirp_ref, stealth=stealth)
    if chirp_snr < 6.0:
        raise ValueError(f"No valid chirp preamble detected (peak/median={chirp_snr:.1f})")

    cp_candidates = list(CP_TABLE)
    if cal_overrides and cal_overrides["n_cp"] in cp_candidates:
        cp_candidates.remove(cal_overrides["n_cp"])
        cp_candidates.insert(0, cal_overrides["n_cp"])

    hdr, _, _, pos_after_hdr, n_cp, coarse_ppm = _probe_header_any_cp(
        rx, chirp_idx, cp_candidates, stealth=stealth, allow_wide_ppm=(_sco_pass == 0 and not _coarse_done)
    )
    if _rx_pk1_dbfs is None:
        pk1_val = float(np.max(np.abs(rx))) if rx.size > 0 else 0.0
        _rx_pk1_dbfs = round(float(20.0 * math.log10(pk1_val + 1e-12)), 2)
    if diag and _rx_pk4_dbfs is None:
        _rx_pk4_dbfs = _true_peak_4x_dbfs(rx)
    if coarse_ppm != 0.0 and not _coarse_done:
        rx_fix, new_c = _resample_sco(rx, chirp_idx, coarse_ppm)
        rx_fix_m = rx_fix.mean(axis=1) if rx_fix.ndim > 1 else rx_fix
        new_c, new_snr = _refine_chirp_local(rx_fix_m, new_c, chirp_ref, stealth=stealth)
        return decode_audio_to_bytes(
            rx_fix, stealth=stealth, cal_overrides=cal_overrides,
            chirp_hint=(new_c, max(chirp_snr, new_snr)),
            diag=diag, delta_base=delta_base, delta_cache=delta_cache,
            _sco_ppm_applied=_sco_ppm_applied + coarse_ppm,
            _sco_pass=0, _warp_applied=False, _coarse_done=True,
            _aic_wide_pilot=_aic_wide_pilot,
            _rx_pk4_dbfs=_rx_pk4_dbfs, _rx_pk1_dbfs=_rx_pk1_dbfs,
            _frozen_seed=_crc_verified_frozen(_frozen_seed),
        )
    high_ppm_hint = _coarse_done or abs(_sco_ppm_applied) > 200.0

    n_sym = N_FFT + n_cp
    prof: ModemProfile = hdr["profile"]
    codec: int = hdr["codec"]
    raw_len: int = hdr["raw_len"]
    comp_len: int = hdr["comp_len"]
    is_stereo: bool = hdr["stereo"]

    if prof.is_mlc and not is_stereo:
        raise ValueError("pas-mlc requires stereo=True (2x2 MIMO Line-IN)")
    if is_stereo and (rx.ndim < 2 or rx.shape[1] < 2):
        raise ValueError("Stereo 2x2 MIMO packet received on a 1-channel mono capture! Use a 2-ch stereo Line-IN device.")

    hdr_prof = PROFILES["stealth"] if stealth else PROFILES["robust"]
    hdr_bins = hdr_prof.active_bins
    pay_bins = prof.active_bins
    if _is_mlc_short_reuse(prof):
        train_bins = np.arange(prof.bin_lo // 2, prof.bin_hi // 2 + 1, dtype=np.int32)
    elif prof.is_coded_ofdm and prof.n_fft != N_FFT:
        train_bins = hdr_bins
    elif not stealth:
        train_lo = min(int(hdr_bins[0]), prof.bin_lo)
        train_hi = max(int(hdr_bins[-1]) + 1, prof.bin_hi)
        train_bins = np.arange(train_lo, train_hi, dtype=np.int32)
    else:
        train_bins = pay_bins

    train_start = float(chirp_idx + CHIRP_LEN + CHIRP_GAP)
    pay_offset = int(pay_bins[0]) - int(train_bins[0])

    pilot_local = np.arange(0, len(pay_bins), prof.pilot_step)
    data_local = prof.data_local_idx
    n_pay_data = len(data_local)
    n_pay_pilots = len(pilot_local)
    k_abs = pay_bins.astype(np.float64)
    k_pil = k_abs[pilot_local]

    n_hdr_data = len(hdr_prof.data_bins)
    n_hdr_syms = math.ceil((HEADER_TOTAL_BYTES * 8) / n_hdr_data)
    pb = _cp_pullback(n_cp)
    i0_ref = int(round(train_start + (n_cp - pb)))

    framed_len = comp_len + 32
    outer_info: Optional[dict] = None
    if prof.rs_nsym == 0:
        if not prof.is_pas:
            raise ValueError(f"Profile {prof.name!r} uses rs_nsym=0 without PAS outer code")
        outer_info = _pas_outer_layout(prof, framed_len)
        n_blocks = outer_info["n_cws"]
        rs_stream_len = framed_len  # Passed directly into _pas_packet_layout for rs_nsym == 0
        lanes = 2 if is_stereo else 1
        n_data_syms = 0
    else:
        n_blocks, _, cw_lens = _rs_layout(framed_len, prof.rs_nsym)
        rs_stream_len = sum(cw_lens)
        lanes = 2 if is_stereo else 1
        bits_per_ofdm = lanes * n_pay_data * prof.bits_per_sym
        n_data_syms = math.ceil((rs_stream_len * 8) / bits_per_ofdm)

    data_timing_pts: list[tuple[float, float, float]] = []
    timing_pts: list[tuple[float, float, float]] = []
    tau_tr_full: list[float] = [0.0] * N_TRAIN
    evm_samples: list[float] = []
    knocks_detected = 0
    xtalk_db: Optional[float] = None
    dd_ce_gain_db = 0.0
    nlc_gain_db = 0.0
    teq_gain_db = 0.0
    pb_used = pb
    lin_res_rms = 0.0
    data_bits_chunks = []
    data_rel_chunks = []
    data_csi_chunks = []
    dmt_direct_bits: Optional[np.ndarray] = None
    dmt_direct_rel: Optional[np.ndarray] = None
    dmt_direct_csi: Optional[np.ndarray] = None
    # Saved stereo legacy buffers for optional 2-pass weighted DD-CE on final pass
    leg_raw_YL: list[np.ndarray] = []
    leg_raw_YR: list[np.ndarray] = []
    leg_raw_i0: list[int] = []
    leg_raw_pred_tau: list[float] = []
    leg_rots: list[np.ndarray] = []
    leg_cL: list[complex] = []
    leg_cR: list[complex] = []
    leg_bL: list[np.ndarray] = []
    leg_bR: list[np.ndarray] = []
    leg_Y_L_tr_al: list[np.ndarray] = []
    leg_Y_R_tr_al: list[np.ndarray] = []
    leg_T_pay: Optional[np.ndarray] = None

    dmt_pre_dd_fb = None
    dmt_direct_erased: Optional[np.ndarray] = None
    ldpc_meta: Optional[tuple[int, int, float]] = None
    hdr_timing_pts: list[tuple[float, float, float]] = []
    aic_pil_floor_ns: Optional[float] = None
    has_aic_pilot = bool(hdr.get("aic_pilot", False))
    rx_raw_p1 = rx
    chirp_idx_raw_p1 = chirp_idx

    # SF1 Pass-1 100% Data-Free Brickwall 22.5 kHz Clock-Pilot Pre-Warp (zero slow Whittaker restarts!):
    if has_aic_pilot and is_stereo and not _warp_applied and prof.is_pas:
        try:
            spv1 = _get_shannon_phy()
            f_pil_hz = _PAS_256M_PILOT_HZ_BASE * RATE_MULT
            layout_p1 = _pas_packet_layout(prof, is_stereo, rs_stream_len)
            n_sym_pay = prof.n_fft + n_cp
            dmt_tr_p1 = _dmt_train_count(prof)
            is_mlc_sr_p1 = _is_mlc_short_reuse(prof)
            tail_g_p1 = int(0.010 * FS) if (is_mlc_sr_p1 and hdr.get("short_tail")) else int(0.05 * FS)
            fade_s = 128 * RATE_MULT
            pil_lo = chirp_idx + CHIRP_LEN + CHIRP_GAP
            tot_pil_span = (N_TRAIN + n_hdr_syms) * n_sym + (dmt_tr_p1 + layout_p1["n_syms"]) * n_sym_pay + tail_g_p1
            if is_mlc_sr_p1:
                pil_lead_rx = min(128 * RATE_MULT, CHIRP_GAP // 2)
                s_start_p = max(0, pil_lo - pil_lead_rx)
                clean_len_p = min(len(rx) - s_start_p, max(512, tot_pil_span + (pil_lo - s_start_p) - 96 * RATE_MULT))
                ref_off_p1 = min(clean_len_p - 1, max(0, (pil_lo - s_start_p) + (N_TRAIN + n_hdr_syms) * n_sym))
            else:
                pil_lead_rx = -fade_s
                s_start_p = pil_lo + fade_s
                clean_len_p = min(len(rx) - s_start_p, max(512, tot_pil_span - 2 * fade_s))
                ref_off_p1 = min(clean_len_p - 1, max(0, (N_TRAIN + n_hdr_syms) * n_sym - fade_s))
            if clean_len_p >= 2048:
                fp_pil = (140.0 if _aic_wide_pilot else 90.0) * RATE_MULT
                fs_pil = (168.0 if _aic_wide_pilot else 118.0) * RATE_MULT
                d_pil, pil_ns, ppm_p1, pil_rx_db = spv1.extract_brickwall_clock_pilot(
                    rx, s_start_p, clean_len_p, fs=FS, f_pil=f_pil_hz,
                    f_pass=fp_pil, f_stop=fs_pil,
                    ref_offset=ref_off_p1,
                )
                if pil_rx_db > -55.0 and pil_ns < 25.0:
                    aic_pil_floor_ns = pil_ns
                    in_lo = min(len(d_pil) // 3, max(2048 * RATE_MULT, (N_TRAIN + n_hdr_syms) * n_sym))
                    in_hi = max(in_lo + 64, len(d_pil) - min(len(d_pil) // 4, 2048 * RATE_MULT))
                    d_rms_in = float(np.std(d_pil[in_lo:in_hi] - np.mean(d_pil[in_lo:in_hi])))
                    # Skip resampling on literal 0-ppm / 0-wander digital loopback (zero interpolation loss!)
                    if abs(ppm_p1) < 0.3 and d_rms_in < 0.0005:
                        _warp_applied = True
                    else:
                        pre_p = min(chirp_idx, 2048 * RATE_MULT)
                        seg_p = rx[chirp_idx - pre_p :]
                        n_seg_p = len(seg_p)
                        s_p0 = pre_p + CHIRP_LEN + CHIRP_GAP - pil_lead_rx
                        L_p = min(len(d_pil), n_seg_p - s_p0)
                        if L_p >= 2048:
                            n_g = np.arange(n_seg_p, dtype=np.float64)
                            sl_rate = ppm_p1 * 1e-6
                            d_full = np.empty(n_seg_p, dtype=np.float64)
                            d_full[s_p0 : s_p0 + L_p] = d_pil[:L_p]
                            if s_p0 > 0:
                                d_full[:s_p0] = d_pil[0] + sl_rate * (n_g[:s_p0] - float(s_p0))
                            if s_p0 + L_p < n_seg_p:
                                d_full[s_p0 + L_p :] = d_pil[L_p - 1] + sl_rate * (n_g[s_p0 + L_p :] - float(s_p0 + L_p - 1))
                            # Anchor exact chirp index (d_full[pre_p] == 0.0 -> chirp stays at pre_p!)
                            d_full -= d_full[pre_p]
                            t_q = n_g + d_full
                            t_q = n_g + np.interp(t_q, n_g, d_full)
                            valid_hi = np.where(t_q <= float(n_seg_p) - 2.0)[0]
                            if len(valid_hi) >= pre_p + tot_pil_span - tail_g_p1:
                                n_out_p = int(valid_hi[-1]) + 1
                                t_q = t_q[:n_out_p]
                                t_q[:pre_p] = np.clip(t_q[:pre_p], 0.0, float(n_seg_p) - 2.0)
                                dtq_p = np.diff(t_q[pre_p:])
                                if len(dtq_p) > 0 and float(np.min(dtq_p)) >= 0.99 and float(np.max(dtq_p)) <= 1.01:
                                    rx = _resample_poly_sinc_stereo(seg_p, t_q)
                                    rx_mono_view = rx.mean(axis=1)
                                    chirp_idx = pre_p
                                    train_start = float(chirp_idx + CHIRP_LEN + CHIRP_GAP)
                                    pos_after_hdr = float(chirp_idx + CHIRP_LEN + CHIRP_GAP + (N_TRAIN + n_hdr_syms) * n_sym)
                                    i0_ref = int(round(train_start + (n_cp - pb)))
                                    _sco_ppm_applied += ppm_p1
                                    _warp_applied = True
                                    _sco_pass = max(_sco_pass, 1)
        except Exception:
            pass

    if prof.is_coded_ofdm:
        pas_frozen_cws: Optional[dict[int, tuple]] = (
            dict(_frozen_seed) if (_frozen_seed is not None and prof.is_pas) else ({} if prof.is_pas else None)
        )
        (
            dmt_b, dmt_r, dmt_c, est_ppm, lin_res_rms, timing_pts,
            evm_samples, xtalk_db, knocks_detected, dd_ce_gain_db, dmt_pre_dd_fb,
            dmt_direct_erased, ldpc_meta, nlc_gain_db, pb_used, teq_gain_db,
        ) = _decode_dmt_payload(
            rx, rx_mono_view, prof, is_stereo, n_cp, train_start, train_bins, pay_offset,
            pos_after_hdr, chirp_idx, n_hdr_syms, rs_stream_len,
            allow_sco_abort=(_sco_pass < 2 and not (has_aic_pilot and _warp_applied)),
            sco_pass=_sco_pass,
            stealth=stealth, high_ppm_hint=high_ppm_hint, aic_pilot=has_aic_pilot,
            frozen_cws_ext=pas_frozen_cws,
        )
        if dmt_b is None and _sco_pass < 2:
            crc_frz_sco = _crc_verified_frozen(pas_frozen_cws)
            if abs(est_ppm) > 200.0 and not _coarse_done:
                # Remove bulk >200 ppm linear drift + Range-Doppler chirp bias BEFORE any nonlinear spline warp!
                rx_fix, new_c = _resample_sco(rx, chirp_idx, est_ppm)
                rx_fix_m = rx_fix.mean(axis=1) if rx_fix.ndim > 1 else rx_fix
                new_c, new_snr = _refine_chirp_local(rx_fix_m, new_c, chirp_ref, stealth=stealth)
                return decode_audio_to_bytes(
                    rx_fix, stealth=stealth, cal_overrides=cal_overrides,
                    chirp_hint=(new_c, max(chirp_snr, new_snr)),
                    diag=diag, delta_base=delta_base, delta_cache=delta_cache,
                    _sco_ppm_applied=_sco_ppm_applied + est_ppm,
                    _sco_pass=0, _warp_applied=False, _coarse_done=True,
                    _aic_wide_pilot=_aic_wide_pilot,
                    _rx_pk4_dbfs=_rx_pk4_dbfs, _rx_pk1_dbfs=_rx_pk1_dbfs,
                    _frozen_seed=crc_frz_sco,
                )
            rx_fix, new_c, warp_ppm, _, used_nl = _resample_sco_warp(
                rx, chirp_idx, timing_pts, sym_step=prof.n_fft + n_cp, fallback_ppm=est_ppm,
                cutoff_hz=(12.0 if prof.pas_mode == "64m" else 6.5),
                nl_floor_samples=(0.0005 if _sco_pass >= 1 else 0.0025),
                high_ppm_hint=(high_ppm_hint or abs(est_ppm) > 200.0),
            )
            return decode_audio_to_bytes(
                rx_fix, stealth=stealth, cal_overrides=cal_overrides,
                chirp_hint=(new_c, chirp_snr),
                diag=diag, delta_base=delta_base, delta_cache=delta_cache,
                _sco_ppm_applied=_sco_ppm_applied + warp_ppm,
                _sco_pass=_sco_pass + 1,
                _warp_applied=_warp_applied or used_nl,
                _coarse_done=_coarse_done,
                _aic_wide_pilot=_aic_wide_pilot,
                _rx_pk4_dbfs=_rx_pk4_dbfs, _rx_pk1_dbfs=_rx_pk1_dbfs,
                _frozen_seed=crc_frz_sco,
            )
        # Pass-1B Wideband 185 Hz Data-Free Pilot Retry: if narrow 90/118 Hz pilot missed 120..180 Hz DPLL
        # excursions on N>=4096 (where the +-185 Hz AIC guard well is -109 dBc deep), re-warp 100% data-free!
        if (
            has_aic_pilot
            and not _aic_wide_pilot
            and prof.n_fft >= 4096 * RATE_MULT
            and ldpc_meta is not None
            and ldpc_meta[0] < ldpc_meta[1]
            and not _pas_cauchy_recoverable(prof, rs_stream_len, dmt_direct_erased)
        ):
            crc_frozen = _crc_verified_frozen(pas_frozen_cws)
            try:
                return decode_audio_to_bytes(
                    rx_raw_p1, stealth=stealth, cal_overrides=cal_overrides,
                    chirp_hint=(chirp_idx_raw_p1, chirp_snr),
                    diag=diag, delta_base=delta_base, delta_cache=delta_cache,
                    _aic_wide_pilot=True,
                    _rx_pk4_dbfs=_rx_pk4_dbfs, _rx_pk1_dbfs=_rx_pk1_dbfs,
                    _frozen_seed=crc_frozen,
                )
            except DeltaBaseMismatchError:
                raise
            except Exception:
                pass
        dmt_direct_bits, dmt_direct_rel, dmt_direct_csi = dmt_b, dmt_r, dmt_c
        tau_step_full = 0.0
    elif not is_stereo:
        train_vec_full = _train_freq_vector(train_bins)
        Y_train_full, tau_step_full, tau_tr_full = _align_training_symbols(rx_mono_view, train_start, train_bins, n_cp)
        H_full = Y_train_full / train_vec_full
        H_est = H_full[pay_offset : pay_offset + len(pay_bins)]
        hdr_timing_pts = _extract_header_timing_pts(
            rx, False, train_start, n_cp, n_hdr_syms, chirp_idx, stealth,
            H_mono=H_full, h_bins=train_bins, v_seed=float(np.clip(-tau_step_full, -1.2, 1.2)),
        )
        H_pow_data = np.abs(H_est[data_local]) ** 2
        w_pilot = np.abs(H_est[pilot_local]) ** 2
        w_pilot_sum = float(np.sum(w_pilot) + 1e-12)

        v_pll = float(np.clip(-tau_step_full, -1.2, 1.2))
        pos = pos_after_hdr
        sym_idx = n_hdr_syms
        evm_baseline: Optional[float] = None

        for _ in range(n_data_syms):
            Y, i0_cur = _extract_fft(rx_mono_view, pos, pay_bins, n_cp)
            eq = Y / (H_est + 1e-12)

            pred_fft_pos = pos + (n_cp - pb)
            pred_tau = float(i0_cur) - pred_fft_pos

            p_obs = eq[pilot_local] * _pilot_symbols(n_pay_pilots, sym_idx)
            tau_ml = _ml_fit_tau(p_obs, w_pilot, k_pil, pred_tau)
            d_dt = tau_ml - pred_tau
            alpha_tot = 2.0 * math.pi * tau_ml / N_FFT

            p_aligned = p_obs * np.exp(-1j * alpha_tot * k_pil)
            c_est = complex(np.sum(w_pilot * p_aligned) / w_pilot_sum)
            if not (0.4 < abs(c_est) < 2.5):
                c_est = 1.0 + 0.0j
            p_norm = p_aligned / c_est

            pilot_err2 = np.abs(p_norm - 1.0) ** 2
            evm_s = float(np.sum(w_pilot * pilot_err2) / w_pilot_sum)
            evm_samples.append(evm_s)

            is_knock = False
            if evm_baseline is None:
                evm_baseline = max(evm_s, 1e-5)
            else:
                if evm_s > max(6.0 * evm_baseline, 0.55) or abs(d_dt) > 1.5:
                    is_knock = True
                    knocks_detected += 1
                else:
                    evm_baseline = 0.85 * evm_baseline + 0.15 * max(evm_s, 1e-5)

            if is_knock:
                alpha_use = 2.0 * math.pi * pred_tau / N_FFT
                eq_corr = eq * np.exp(-1j * alpha_use * k_abs)
                pos += n_sym + v_pll
                sym_noise = max(evm_s, 2.0) * float(np.mean(w_pilot))
            else:
                eq_corr = (eq * np.exp(-1j * alpha_tot * k_abs)) / c_est
                err_pos = float(np.clip(-d_dt, -1.5, 1.5))
                v_pll = float(np.clip(v_pll + 0.06 * err_pos, -1.5, 1.5))
                pos = pos + 0.45 * err_pos + n_sym + v_pll

                true_i0 = float(i0_cur) - tau_ml
                expected_i0 = float(i0_ref) + (N_TRAIN + sym_idx) * n_sym
                t_rel = (expected_i0 + 0.5 * N_FFT) - float(chirp_idx)
                data_timing_pts.append((t_rel, true_i0 - expected_i0, 1.0 / max(evm_s, 1e-4)))
                sym_noise = max(evm_s, 1e-6) * float(np.mean(w_pilot))

            c_w = H_pow_data / (sym_noise + 1e-12)
            b, r, csi = qam_to_bits_soft(eq_corr[data_local], prof.bits_per_sym, c_w)
            data_bits_chunks.append(b)
            data_rel_chunks.append(r)
            data_csi_chunks.append(csi)
            sym_idx += 1
    else:
        # True Stereo 2x2 MIMO-OFDM: exact per-subcarrier ZF crosstalk cancellation!
        H_LL_f, H_LR_f, H_RL_f, H_RR_f, tau_step_full, xtalk_db, tau_tr_full = _align_training_symbols_mimo(
            rx, train_start, train_bins, n_cp
        )
        sl = slice(pay_offset, pay_offset + len(pay_bins))
        H_LL, H_LR, H_RL, H_RR = H_LL_f[sl], H_LR_f[sl], H_RL_f[sl], H_RR_f[sl]
        if prof.bits_per_sym >= 10:
            H_LL = _smooth_channel_savgol(H_LL, k_abs)
            H_LR = _smooth_channel_savgol(H_LR, k_abs)
            H_RL = _smooth_channel_savgol(H_RL, k_abs)
            H_RR = _smooth_channel_savgol(H_RR, k_abs)
        hdr_timing_pts = _extract_header_timing_pts(
            rx, True, train_start, n_cp, n_hdr_syms, chirp_idx, stealth,
            H_mimo=(H_LL_f, H_LR_f, H_RL_f, H_RR_f), h_bins=train_bins, v_seed=float(np.clip(-tau_step_full, -1.5, 1.5)),
        )
        want_dd_ce = (prof.bits_per_sym >= 12) and (n_data_syms >= 4)
        if want_dd_ce:
            scale_leg = 2.0 * math.pi / N_FFT
            leg_T_pay = _train_freq_vector(train_bins)[sl]
            leg_Y_L_tr_al = [
                _extract_fft(rx[:, 0], train_start + m * n_sym, pay_bins, n_cp)[0] * np.exp(-1j * scale_leg * tau_tr_full[m] * k_abs)
                for m in range(N_TRAIN)
            ]
            leg_Y_R_tr_al = [
                _extract_fft(rx[:, 1], train_start + m * n_sym, pay_bins, n_cp)[0] * np.exp(-1j * scale_leg * tau_tr_full[m] * k_abs)
                for m in range(N_TRAIN)
            ]

        def _stereo_eq_pass(
            HLL: np.ndarray, HLR: np.ndarray, HRL: np.ndarray, HRR: np.ndarray, collect_raw: bool
        ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float], int]:
            det = HLL * HRR - HLR * HRL
            det = np.where(np.abs(det) < 1e-12, 1e-12 + 0.0j, det)
            W_00, W_01, W_10, W_11 = HRR / det, -HLR / det, -HRL / det, HLL / det
            H_pow_L = 1.0 / (np.abs(W_00) ** 2 + np.abs(W_01) ** 2 + 1e-18)
            H_pow_R = 1.0 / (np.abs(W_10) ** 2 + np.abs(W_11) ** 2 + 1e-18)
            w_pil_L = H_pow_L[pilot_local]
            w_pil_R = H_pow_R[pilot_local]
            w_pil_L_sum = float(np.sum(w_pil_L) + 1e-12)
            w_pil_R_sum = float(np.sum(w_pil_R) + 1e-12)
            w_pil_tot = w_pil_L + w_pil_R
            H_pow_L_data = H_pow_L[data_local]
            H_pow_R_data = H_pow_R[data_local]

            v_pll = float(np.clip(-tau_step_full, -1.5, 1.5))
            pos = pos_after_hdr
            sym_idx = n_hdr_syms
            evm_baseline: Optional[float] = None
            bits_out, rel_out, csi_out, evm_out = [], [], [], []
            kn_cnt = 0
            consec_slips = 0
            k_data_abs = k_abs[data_local]
            mean_pL = float(np.mean(w_pil_L))
            mean_pR = float(np.mean(w_pil_R))

            def _freq_shaped_weights(p_e2: np.ndarray, evm_sc: float, H_pow_d: np.ndarray, mean_p: float, is_kn: bool) -> np.ndarray:
                if is_kn:
                    return H_pow_d / (max(evm_sc, 2.0) * mean_p + 1e-12)
                nv_flat = max(evm_sc, 1e-6) * (mean_p / (H_pow_d + 1e-12))
                if len(p_e2) >= 5:
                    kern = np.array([0.25, 0.50, 0.25], dtype=np.float64)
                    sm_p = np.convolve(np.pad(p_e2, 1, mode="edge"), kern, mode="valid")[: len(p_e2)]
                    sm_p = np.convolve(np.pad(sm_p, 1, mode="edge"), kern, mode="valid")[: len(p_e2)]
                    nv_p = np.interp(k_data_abs, k_pil, np.maximum(sm_p, 0.25 * max(evm_sc, 1e-7)))
                    nv_eff = np.maximum(0.5 * nv_flat, nv_p)
                else:
                    nv_eff = nv_flat
                return 1.0 / (nv_eff + 1e-12)

            for ds in range(n_data_syms):
                if collect_raw:
                    Y_L, i0_cur = _extract_fft(rx[:, 0], pos, pay_bins, n_cp)
                    Y_R, _ = _extract_fft(rx[:, 1], pos, pay_bins, n_cp)
                    pred_fft_pos = pos + (n_cp - pb)
                    pred_tau = float(i0_cur) - pred_fft_pos
                    if want_dd_ce:
                        leg_raw_YL.append(Y_L)
                        leg_raw_YR.append(Y_R)
                        leg_raw_i0.append(i0_cur)
                        leg_raw_pred_tau.append(pred_tau)
                else:
                    Y_L, Y_R, i0_cur, pred_tau = leg_raw_YL[ds], leg_raw_YR[ds], leg_raw_i0[ds], leg_raw_pred_tau[ds]

                eq_L = W_00 * Y_L + W_01 * Y_R
                eq_R = W_10 * Y_L + W_11 * Y_R

                p_obs_L = eq_L[pilot_local] * _pilot_symbols(n_pay_pilots, sym_idx * 2)
                p_obs_R = eq_R[pilot_local] * _pilot_symbols(n_pay_pilots, sym_idx * 2 + 1)
                p_joint = (w_pil_L * p_obs_L + w_pil_R * p_obs_R) / (w_pil_tot + 1e-18)
                s_rad = 6.0 if (collect_raw and consec_slips >= 1) else 2.0
                tau_ml = _ml_fit_tau(p_joint, w_pil_tot, k_pil, pred_tau, search_radius=s_rad)
                d_dt = tau_ml - pred_tau
                alpha_tot = 2.0 * math.pi * tau_ml / N_FFT

                rot_pil = np.exp(-1j * alpha_tot * k_pil)
                rot_all = np.exp(-1j * alpha_tot * k_abs)
                p_al_L = p_obs_L * rot_pil
                p_al_R = p_obs_R * rot_pil
                c_L = complex(np.sum(w_pil_L * p_al_L) / w_pil_L_sum)
                c_R = complex(np.sum(w_pil_R * p_al_R) / w_pil_R_sum)
                if not (0.4 < abs(c_L) < 2.5):
                    c_L = 1.0 + 0.0j
                if not (0.4 < abs(c_R) < 2.5):
                    c_R = 1.0 + 0.0j

                pL_e2 = np.abs(p_al_L / c_L - 1.0) ** 2
                pR_e2 = np.abs(p_al_R / c_R - 1.0) ** 2
                evm_L = float(np.sum(w_pil_L * pL_e2) / w_pil_L_sum)
                evm_R = float(np.sum(w_pil_R * pR_e2) / w_pil_R_sum)
                evm_s = 0.5 * (evm_L + evm_R)
                wide_lock = False
                if collect_raw and (evm_s > 0.25 or abs(d_dt) > 1.3):
                    # Re-probe +-8 samples on low-band pilots (<4.5 kHz, immune to +-4100 ppm high-bin ICI taper!):
                    # normalized phase coherence > 0.78 catches sudden bang-bang flips on symbol 1 while rejecting knocks!
                    lo_m = k_pil < (4500.0 * N_FFT / FS)
                    kp_lo = k_pil[lo_m] if int(np.sum(lo_m)) >= 4 else k_pil[:6]
                    pj_lo = p_joint[lo_m] if int(np.sum(lo_m)) >= 4 else p_joint[:6]
                    wt_lo = w_pil_tot[lo_m] if int(np.sum(lo_m)) >= 4 else w_pil_tot[:6]
                    t_w = _ml_fit_tau(pj_lo, wt_lo, kp_lo, pred_tau, search_radius=8.0)
                    a_w = 2.0 * math.pi * t_w / N_FFT
                    rp_w = np.exp(-1j * a_w * k_pil)
                    pLw, pRw = p_obs_L * rp_w, p_obs_R * rp_w
                    wL_lo = w_pil_L[lo_m] if int(np.sum(lo_m)) >= 4 else w_pil_L[:6]
                    wR_lo = w_pil_R[lo_m] if int(np.sum(lo_m)) >= 4 else w_pil_R[:6]
                    pLw_lo = pLw[lo_m] if int(np.sum(lo_m)) >= 4 else pLw[:6]
                    pRw_lo = pRw[lo_m] if int(np.sum(lo_m)) >= 4 else pRw[:6]
                    coh_L = abs(complex(np.sum(wL_lo * pLw_lo))) / (float(np.sum(wL_lo * np.abs(pLw_lo))) + 1e-12)
                    coh_R = abs(complex(np.sum(wR_lo * pRw_lo))) / (float(np.sum(wR_lo * np.abs(pRw_lo))) + 1e-12)
                    cLw = complex(np.sum(wL_lo * pLw_lo) / (float(np.sum(wL_lo)) + 1e-12))
                    cRw = complex(np.sum(wR_lo * pRw_lo) / (float(np.sum(wR_lo)) + 1e-12))
                    if min(coh_L, coh_R) > 0.78 and 0.35 < abs(cLw) < 2.5 and 0.35 < abs(cRw) < 2.5 and abs(t_w - pred_tau) > 0.8:
                        eLw_v = np.abs(pLw / cLw - 1.0) ** 2
                        eRw_v = np.abs(pRw / cRw - 1.0) ** 2
                        eLw = float(np.sum(w_pil_L * eLw_v) / w_pil_L_sum)
                        eRw = float(np.sum(w_pil_R * eRw_v) / w_pil_R_sum)
                        tau_ml, d_dt, alpha_tot = t_w, t_w - pred_tau, a_w
                        rot_pil, rot_all = rp_w, np.exp(-1j * alpha_tot * k_abs)
                        p_al_L, p_al_R, c_L, c_R = pLw, pRw, cLw, cRw
                        pL_e2, pR_e2, evm_L, evm_R, evm_s = eLw_v, eRw_v, eLw, eRw, 0.5 * (eLw + eRw)
                        wide_lock = True
                evm_out.append(evm_s)

                is_slip = wide_lock or (abs(d_dt) > 1.2) or (evm_s >= 0.55)
                if collect_raw:
                    consec_slips = (consec_slips + 1) if is_slip else 0
                is_rate_flip = collect_raw and (wide_lock or (consec_slips >= 2 and evm_s < 0.55)) and (abs(d_dt) <= 8.0)

                is_knock = False
                if evm_baseline is None:
                    evm_baseline = max(evm_s, 1e-5)
                elif is_rate_flip:
                    evm_baseline = 0.85 * evm_baseline + 0.15 * max(evm_s, 1e-5)
                else:
                    if evm_s > max(6.0 * evm_baseline, 0.55) or abs(d_dt) > 1.5:
                        is_knock = True
                        kn_cnt += 1
                    else:
                        evm_baseline = 0.85 * evm_baseline + 0.15 * max(evm_s, 1e-5)

                if is_knock:
                    rot_u = np.exp(-1j * (2.0 * math.pi * pred_tau / N_FFT) * k_abs)
                    eq_L_c = eq_L * rot_u
                    eq_R_c = eq_R * rot_u
                    if collect_raw:
                        pos += n_sym + v_pll
                else:
                    eq_L_c = (eq_L * rot_all) / c_L
                    eq_R_c = (eq_R * rot_all) / c_R
                    if collect_raw:
                        if is_rate_flip:
                            err_pos = float(np.clip(-d_dt, -8.0, 8.0))
                            v_pll = float(np.clip(v_pll + 0.70 * err_pos, -6.0, 6.0))
                            pos = pos + 0.90 * err_pos + n_sym + v_pll
                        else:
                            err_pos = float(np.clip(-d_dt, -1.5, 1.5))
                            v_lim = 6.0 if abs(v_pll) > 1.5 else 1.5
                            v_pll = float(np.clip(v_pll + 0.06 * err_pos, -v_lim, v_lim))
                            pos = pos + 0.45 * err_pos + n_sym + v_pll
                        true_i0 = float(i0_cur) - tau_ml
                        expected_i0 = float(i0_ref) + (N_TRAIN + sym_idx) * n_sym
                        t_rel = (expected_i0 + 0.5 * N_FFT) - float(chirp_idx)
                        data_timing_pts.append((t_rel, true_i0 - expected_i0, 5000.0 if wide_lock else (1.0 / max(evm_s, 1e-4))))

                w_L_d = _freq_shaped_weights(pL_e2, evm_L, H_pow_L_data, mean_pL, is_knock)
                w_R_d = _freq_shaped_weights(pR_e2, evm_R, H_pow_R_data, mean_pR, is_knock)
                b_l, r_l, csi_l = qam_to_bits_soft(eq_L_c[data_local], prof.bits_per_sym, w_L_d)
                b_r, r_r, csi_r = qam_to_bits_soft(eq_R_c[data_local], prof.bits_per_sym, w_R_d)
                bits_out.append(np.concatenate([b_l, b_r]))
                rel_out.append(np.concatenate([r_l, r_r]))
                csi_out.append(np.concatenate([csi_l, csi_r]))
                if collect_raw and want_dd_ce:
                    leg_rots.append(rot_all)
                    leg_cL.append(c_L)
                    leg_cR.append(c_R)
                    leg_bL.append(b_l)
                    leg_bR.append(b_r)
                sym_idx += 1
            return bits_out, rel_out, csi_out, evm_out, kn_cnt

        data_bits_chunks, data_rel_chunks, data_csi_chunks, evm_samples, knocks_detected = _stereo_eq_pass(
            H_LL, H_LR, H_RL, H_RR, collect_raw=True
        )

    # Compute exact full-packet linear + nonlinear SCO drift BEFORE RS decode (for non-coded-OFDM)!
    if not prof.is_coded_ofdm:
        w_med_tr = float(np.median([p[2] for p in data_timing_pts])) if data_timing_pts else 1.0
        tr_pts = [
            ((float(i0_ref) + m * n_sym + 0.5 * N_FFT) - float(chirp_idx), -float(tau_tr_full[m]), 1.5 * w_med_tr)
            for m in range(N_TRAIN)
        ]
        timing_pts = tr_pts + hdr_timing_pts + data_timing_pts
        _, _, _, lin_res_rms, est_ppm, _ = _fit_whittaker_warp(timing_pts, sym_step=n_sym, high_ppm_hint=high_ppm_hint)
        if len(timing_pts) < 5 and abs(tau_step_full) > 1e-6:
            est_ppm = (-tau_step_full / n_sym) * 1e6

        sco_thresh = 1.5 if prof.bits_per_sym >= 12 else 4.0
        nl_thresh = 0.0025 if prof.bits_per_sym >= 12 else 0.008
        if _sco_pass == 1:
            sco_thresh *= 1.5
            nl_thresh = 0.0015 if prof.bits_per_sym >= 16 else nl_thresh * 1.2
        if _sco_pass < 2 and prof.bits_per_sym >= 8 and (abs(est_ppm) > sco_thresh or lin_res_rms >= nl_thresh):
            if abs(est_ppm) > 200.0 and not _coarse_done:
                # Remove bulk >200 ppm linear drift + Range-Doppler chirp bias BEFORE fitting nonlinear warp
                # (prevents fitting spline to ICI-biased timing points on 1000-1850 ppm links!).
                rx_fix, new_c = _resample_sco(rx, chirp_idx, est_ppm)
                rx_fix_m = rx_fix.mean(axis=1) if rx_fix.ndim > 1 else rx_fix
                new_c, new_snr = _refine_chirp_local(rx_fix_m, new_c, chirp_ref, stealth=stealth)
                return decode_audio_to_bytes(
                    rx_fix, stealth=stealth, cal_overrides=cal_overrides,
                    chirp_hint=(new_c, max(chirp_snr, new_snr)),
                    diag=diag, delta_base=delta_base, delta_cache=delta_cache,
                    _sco_ppm_applied=_sco_ppm_applied + est_ppm,
                    _sco_pass=0, _warp_applied=False, _coarse_done=True,
                    _aic_wide_pilot=_aic_wide_pilot,
                    _rx_pk4_dbfs=_rx_pk4_dbfs, _rx_pk1_dbfs=_rx_pk1_dbfs,
                )
            rx_fix, new_c, warp_ppm, _, used_nl = _resample_sco_warp(
                rx, chirp_idx, timing_pts, sym_step=n_sym, fallback_ppm=est_ppm,
                nl_floor_samples=(0.0012 if _sco_pass >= 1 else 0.0025),
                high_ppm_hint=(high_ppm_hint or abs(est_ppm) > 200.0),
            )
            return decode_audio_to_bytes(
                rx_fix, stealth=stealth, cal_overrides=cal_overrides,
                chirp_hint=(new_c, chirp_snr),
                diag=diag, delta_base=delta_base, delta_cache=delta_cache,
                _sco_ppm_applied=_sco_ppm_applied + warp_ppm,
                _sco_pass=_sco_pass + 1,
                _warp_applied=_warp_applied or used_nl,
                _coarse_done=_coarse_done,
                _aic_wide_pilot=_aic_wide_pilot,
                _rx_pk4_dbfs=_rx_pk4_dbfs, _rx_pk1_dbfs=_rx_pk1_dbfs,
            )

        # Final-pass 2-Pass Weighted 2x2 MIMO DD-CE for Stereo 4K/16K/64K-QAM (keep pre-DD fallback for uncoded 64K!)
        pre_dd_fallback: Optional[tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float], int, Optional[float]]] = None
        if is_stereo and prof.bits_per_sym >= 12 and n_data_syms >= 4 and leg_T_pay is not None:
            med_e1 = max(float(np.median(evm_samples)), 1e-7)
            K_b = len(pay_bins)
            a11 = np.zeros(K_b, dtype=np.complex128)
            a22 = np.zeros(K_b, dtype=np.complex128)
            a12 = np.zeros(K_b, dtype=np.complex128)
            bL1 = np.zeros(K_b, dtype=np.complex128)
            bL2 = np.zeros(K_b, dtype=np.complex128)
            bR1 = np.zeros(K_b, dtype=np.complex128)
            bR2 = np.zeros(K_b, dtype=np.complex128)
            w_tr = 1.0 / med_e1
            tr_signs_R = (1.0, 1.0, -1.0, -1.0)
            for m in range(N_TRAIN):
                xL = leg_T_pay
                xR = tr_signs_R[m] * leg_T_pay
                yL = leg_Y_L_tr_al[m]
                yR = leg_Y_R_tr_al[m]
                a11 += w_tr * (np.abs(xL) ** 2)
                a22 += w_tr * (np.abs(xR) ** 2)
                a12 += w_tr * (xL * np.conj(xR))
                bL1 += w_tr * (yL * np.conj(xL))
                bL2 += w_tr * (yL * np.conj(xR))
                bR1 += w_tr * (yR * np.conj(xL))
                bR2 += w_tr * (yR * np.conj(xR))
            for ds in range(n_data_syms):
                if evm_samples[ds] > max(5.0 * med_e1, 0.001):
                    continue
                w_d = 1.0 / max(evm_samples[ds], 1e-7)
                s_i = n_hdr_syms + ds
                xL = np.zeros(K_b, dtype=np.complex128)
                xR = np.zeros(K_b, dtype=np.complex128)
                xL[pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2)
                xR[pilot_local] = _pilot_symbols(n_pay_pilots, s_i * 2 + 1)
                xL[data_local] = bits_to_qam(leg_bL[ds], prof.bits_per_sym)
                xR[data_local] = bits_to_qam(leg_bR[ds], prof.bits_per_sym)
                yL = (leg_raw_YL[ds] * leg_rots[ds]) / leg_cL[ds]
                yR = (leg_raw_YR[ds] * leg_rots[ds]) / leg_cR[ds]
                a11 += w_d * (np.abs(xL) ** 2)
                a22 += w_d * (np.abs(xR) ** 2)
                a12 += w_d * (xL * np.conj(xR))
                bL1 += w_d * (yL * np.conj(xL))
                bL2 += w_d * (yL * np.conj(xR))
                bR1 += w_d * (yR * np.conj(xL))
                bR2 += w_d * (yR * np.conj(xR))
            a21 = np.conj(a12)
            det_a = a11 * a22 - a12 * a21 + 1e-18
            H_LL_dd = _smooth_channel_savgol((a22 * bL1 - a21 * bL2) / det_a, k_abs)
            H_LR_dd = _smooth_channel_savgol((-a12 * bL1 + a11 * bL2) / det_a, k_abs)
            H_RL_dd = _smooth_channel_savgol((a22 * bR1 - a21 * bR2) / det_a, k_abs)
            H_RR_dd = _smooth_channel_savgol((-a12 * bR1 + a11 * bR2) / det_a, k_abs)
            b2, r2, c2, evms2, kn2 = _stereo_eq_pass(H_LL_dd, H_LR_dd, H_RL_dd, H_RR_dd, collect_raw=False)
            if float(np.median(evms2)) <= float(np.median(evm_samples)) * 1.00:
                pre_dd_fallback = (data_bits_chunks, data_rel_chunks, data_csi_chunks, evm_samples, knocks_detected, xtalk_db)
                dd_ce_gain_db = round(float(10.0 * math.log10((float(np.median(evm_samples)) + 1e-12) / (float(np.median(evms2)) + 1e-12))), 2)
                data_bits_chunks, data_rel_chunks, data_csi_chunks, evm_samples, knocks_detected = b2, r2, c2, evms2, kn2
                sig_p = float(np.mean(np.abs(H_LL_dd) ** 2) + np.mean(np.abs(H_RR_dd) ** 2) + 1e-18)
                xt_p = float(np.mean(np.abs(H_LR_dd) ** 2) + np.mean(np.abs(H_RL_dd) ** 2) + 1e-18)
                xtalk_db = round(float(10.0 * math.log10(xt_p / sig_p)), 2)
    else:
        pre_dd_fallback = None

    if prof.rs_nsym == 0:
        assert dmt_direct_bits is not None
        try:
            framed_rx, total_rs_corr, total_erasures, max_cw_errs = _pas_outer_decode_bits(
                dmt_direct_bits, dmt_direct_erased, prof, framed_len
            )
        except ValueError as rs_err:
            if dmt_pre_dd_fb is not None:
                fb_b, _, _, fb_er, fb_evms, fb_kn, fb_xt, fb_ldpc = dmt_pre_dd_fb
                try:
                    framed_rx, total_rs_corr, total_erasures, max_cw_errs = _pas_outer_decode_bits(
                        fb_b, fb_er, prof, framed_len
                    )
                    evm_samples, knocks_detected, xtalk_db, dd_ce_gain_db, ldpc_meta = fb_evms, fb_kn, fb_xt, 0.0, fb_ldpc
                    rs_err = None  # type: ignore[assignment]
                except ValueError:
                    pass
            if rs_err is not None:
                can_retry_warp = (
                    (_sco_pass == 0 and (abs(est_ppm) > 15.0 or lin_res_rms >= 0.02))
                    or (_sco_pass == 1 and (abs(est_ppm) > 2.0 or lin_res_rms >= 0.0015))
                )
                if can_retry_warp:
                    rx_fix, new_c, warp_ppm, _, used_nl = _resample_sco_warp(
                        rx, chirp_idx, timing_pts, sym_step=prof.n_fft + n_cp, fallback_ppm=est_ppm,
                        cutoff_hz=(12.0 if prof.pas_mode == "64m" else 6.5),
                        nl_floor_samples=(0.0010 if _sco_pass >= 1 else 0.0025),
                        high_ppm_hint=(high_ppm_hint or abs(est_ppm) > 200.0),
                    )
                    if abs(warp_ppm) > 250.0:
                        rx_fix_m = rx_fix.mean(axis=1) if rx_fix.ndim > 1 else rx_fix
                        new_c, _ = _refine_chirp_local(rx_fix_m, new_c, chirp_ref, stealth=stealth)
                    return decode_audio_to_bytes(
                        rx_fix, stealth=stealth, cal_overrides=cal_overrides,
                        chirp_hint=(new_c, chirp_snr),
                        diag=diag, delta_base=delta_base, delta_cache=delta_cache,
                        _sco_ppm_applied=_sco_ppm_applied + warp_ppm,
                        _sco_pass=_sco_pass + 1,
                        _warp_applied=_warp_applied or used_nl,
                        _coarse_done=_coarse_done,
                        _aic_wide_pilot=_aic_wide_pilot,
                        _rx_pk4_dbfs=_rx_pk4_dbfs, _rx_pk1_dbfs=_rx_pk1_dbfs,
                        _frozen_seed=_crc_verified_frozen(pas_frozen_cws if prof.is_coded_ofdm else None),
                    )
                evm_fail_db = round(float(10.0 * math.log10(max(float(np.median(evm_samples)), 1e-12))), 2) if evm_samples else None
                xt_note = f" XT={xtalk_db}dB" if xtalk_db is not None else ""
                tot_ppm = est_ppm + _sco_ppm_applied
                w_note = f" W{_sco_pass}(res={lin_res_rms:.4f})" if (_warp_applied or lin_res_rms >= 0.003) else ""
                raise ValueError(
                    f"{rs_err} [profile={prof.name}{'-stereo' if is_stereo else ''} CP={n_cp} "
                    f"EVM={evm_fail_db}dB{xt_note} ppm={tot_ppm:+.1f}{w_note}]"
                ) from rs_err
    else:
        n_stream_bits = rs_stream_len * 8
        if dmt_direct_bits is not None:
            all_bits = dmt_direct_bits[:n_stream_bits]
            all_rel = dmt_direct_rel[:n_stream_bits]
            all_csi = dmt_direct_csi[:n_stream_bits]
        else:
            all_bits = np.concatenate(data_bits_chunks)[:n_stream_bits]
            all_rel = np.concatenate(data_rel_chunks)[:n_stream_bits]
            all_csi = np.concatenate(data_csi_chunks)[:n_stream_bits]
        byte_rel = all_rel.reshape(rs_stream_len, 8).min(axis=1)
        byte_csi = all_csi.reshape(rs_stream_len, 8).min(axis=1)
        byte_erased = (
            dmt_direct_erased[:n_stream_bits].reshape(rs_stream_len, 8).any(axis=1)
            if dmt_direct_erased is not None
            else None
        )
        rs_rx_bytes = np.packbits(all_bits).tobytes()

        try:
            framed_rx, total_rs_corr, total_erasures, max_cw_errs = rs_decode_stream(
                rs_rx_bytes, framed_len, prof.rs_nsym, byte_rel=byte_rel, byte_csi=byte_csi,
                byte_erased=byte_erased, strided=prof.is_pas,
            )
        except ValueError as rs_err:
            # Zero-downside fallback: if DD-CE poisoned data bins despite better pilot EVM, retry pre-DD H_tr!
            if dmt_pre_dd_fb is not None:
                fb_b, fb_r, fb_c, fb_er, fb_evms, fb_kn, fb_xt, fb_ldpc = dmt_pre_dd_fb
                fb_bits = fb_b[:n_stream_bits]
                fb_rel = fb_r[:n_stream_bits].reshape(rs_stream_len, 8).min(axis=1)
                fb_csi = fb_c[:n_stream_bits].reshape(rs_stream_len, 8).min(axis=1)
                fb_be = fb_er[:n_stream_bits].reshape(rs_stream_len, 8).any(axis=1) if fb_er is not None else None
                try:
                    framed_rx, total_rs_corr, total_erasures, max_cw_errs = rs_decode_stream(
                        np.packbits(fb_bits).tobytes(), framed_len, prof.rs_nsym,
                        byte_rel=fb_rel, byte_csi=fb_csi, byte_erased=fb_be, strided=prof.is_pas,
                    )
                    evm_samples, knocks_detected, xtalk_db, dd_ce_gain_db, ldpc_meta = fb_evms, fb_kn, fb_xt, 0.0, fb_ldpc
                    rs_err = None  # type: ignore[assignment]
                except ValueError:
                    pass
            if rs_err is not None and pre_dd_fallback is not None:
                fb_b, fb_r, fb_c, fb_evms, fb_kn, fb_xt = pre_dd_fallback
                fb_bits = np.concatenate(fb_b)[:n_stream_bits]
                fb_rel = np.concatenate(fb_r)[:n_stream_bits].reshape(rs_stream_len, 8).min(axis=1)
                fb_csi = np.concatenate(fb_c)[:n_stream_bits].reshape(rs_stream_len, 8).min(axis=1)
                try:
                    framed_rx, total_rs_corr, total_erasures, max_cw_errs = rs_decode_stream(
                        np.packbits(fb_bits).tobytes(), framed_len, prof.rs_nsym, byte_rel=fb_rel, byte_csi=fb_csi
                    )
                    evm_samples, knocks_detected, xtalk_db, dd_ce_gain_db = fb_evms, fb_kn, fb_xt, 0.0
                    rs_err = None  # type: ignore[assignment]
                except ValueError:
                    pass
            if rs_err is not None:
                can_retry_warp = (
                    (_sco_pass == 0 and (abs(est_ppm) > 15.0 or lin_res_rms >= 0.02))
                    or (_sco_pass == 1 and (abs(est_ppm) > 2.0 or lin_res_rms >= 0.0015))
                )
                if can_retry_warp:
                    rx_fix, new_c, warp_ppm, _, used_nl = _resample_sco_warp(
                        rx, chirp_idx, timing_pts, sym_step=prof.n_fft + n_cp, fallback_ppm=est_ppm,
                        cutoff_hz=(12.0 if prof.pas_mode == "64m" else 6.5),
                        nl_floor_samples=(0.0010 if _sco_pass >= 1 else 0.0025),
                        high_ppm_hint=(high_ppm_hint or abs(est_ppm) > 200.0),
                    )
                    if abs(warp_ppm) > 250.0:
                        rx_fix_m = rx_fix.mean(axis=1) if rx_fix.ndim > 1 else rx_fix
                        new_c, _ = _refine_chirp_local(rx_fix_m, new_c, chirp_ref, stealth=stealth)
                    return decode_audio_to_bytes(
                        rx_fix, stealth=stealth, cal_overrides=cal_overrides,
                        chirp_hint=(new_c, chirp_snr),
                        diag=diag, delta_base=delta_base, delta_cache=delta_cache,
                        _sco_ppm_applied=_sco_ppm_applied + warp_ppm,
                        _sco_pass=_sco_pass + 1,
                        _warp_applied=_warp_applied or used_nl,
                        _coarse_done=_coarse_done,
                        _aic_wide_pilot=_aic_wide_pilot,
                        _rx_pk4_dbfs=_rx_pk4_dbfs, _rx_pk1_dbfs=_rx_pk1_dbfs,
                        _frozen_seed=_crc_verified_frozen(pas_frozen_cws if prof.is_coded_ofdm else None),
                    )
                evm_fail_db = round(float(10.0 * math.log10(max(float(np.median(evm_samples)), 1e-12))), 2) if evm_samples else None
                xt_note = f" XT={xtalk_db}dB" if xtalk_db is not None else ""
                tot_ppm = est_ppm + _sco_ppm_applied
                w_note = f" W{_sco_pass}(res={lin_res_rms:.4f})" if (_warp_applied or lin_res_rms >= 0.003) else ""
                raise ValueError(
                    f"{rs_err} [profile={prof.name}{'-stereo' if is_stereo else ''} CP={n_cp} "
                    f"EVM={evm_fail_db}dB{xt_note} ppm={tot_ppm:+.1f}{w_note}]"
                ) from rs_err

    comp_rx = framed_rx[:comp_len]
    sha_expected = framed_rx[comp_len : comp_len + 32]
    inner_rx = decompress_payload(
        codec,
        comp_rx,
        delta_base=delta_base,
        delta_cache=delta_cache,
        expected_base_tag=hdr.get("delta_base_tag"),
    )
    rx_filename: Optional[str] = None
    if hdr.get("named", False):
        if len(inner_rx) < 2:
            raise ValueError("Truncated named payload envelope")
        (n_len,) = struct.unpack(">H", inner_rx[:2])
        if len(inner_rx) < 2 + n_len:
            raise ValueError("Truncated embedded filename")
        rx_filename = Path(inner_rx[2 : 2 + n_len].decode("utf-8", errors="replace")).name
        raw_rx = inner_rx[2 + n_len :]
    else:
        raw_rx = inner_rx
    if len(raw_rx) != raw_len:
        raise ValueError(f"Decompressed length mismatch: {len(raw_rx)} != {raw_len}")
    sha_actual = hashlib.sha256(raw_rx).digest()
    if sha_actual != sha_expected:
        raise ValueError("SHA-256 mismatch after decompression!")
    if delta_cache is not None and rx_filename != "__ping__.txt":
        delta_cache.put(raw_rx)

    decode_ms = (time.perf_counter() - t0) * 1000.0
    total_ppm = _sco_ppm_applied + est_ppm
    med_evm_db = round(float(10.0 * math.log10(max(float(np.median(evm_samples)), 1e-12))), 1) if evm_samples else None

    stats = {
        "profile": f"{prof.name}-stereo" if is_stereo else prof.name,
        "stereo_mimo": is_stereo,
        "filename": rx_filename,
        "codec": CODEC_NAMES[codec],
        "delta_mode": bool(hdr.get("delta_mode", False)),
        "delta_base_tag": hdr.get("delta_base_tag"),
        "n_fft": prof.n_fft,
        "n_cp": n_cp,
        "cp_pullback": pb_used,
        "band_bins": [prof.bin_lo, prof.bin_hi],
        "chirp_start_sample": chirp_idx,
        "chirp_peak_snr": round(chirp_snr, 1),
        "pilot_evm_db": med_evm_db,
        "evm_db": med_evm_db,
        "teq_gain_db": teq_gain_db,
        "dd_ce_gain_db": dd_ce_gain_db,
        "nlc_gain_db": nlc_gain_db,
        "crosstalk_db": xtalk_db,
        "xtalk_db": xtalk_db,
        "rx_peak_1x_dbfs": _rx_pk1_dbfs,
        "rx_clipped": bool(_rx_pk1_dbfs is not None and _rx_pk1_dbfs >= -0.01),
        "rx_pk4_dbfs": _rx_pk4_dbfs,
        "rx_peak_4x_dbfs": _rx_pk4_dbfs,
        "header_rs_errs": hdr["header_rs_errs"],
        "payload_rs_corrected_bytes": total_rs_corr,
        "payload_rs_erasures_declared": total_erasures,
        "max_rs_cw_errs": max_cw_errs,
        "rs_max_t": outer_info["n_par"] if outer_info is not None else (prof.rs_nsym // 2),
        "knocks_gated": knocks_detected,
        "rs_blocks": n_blocks,
        "est_clock_drift_ppm": round(total_ppm, 1),
        "timing_res_rms": round(lin_res_rms, 4),
        "sco_resampled": _sco_pass > 0,
        "warp_passes": _sco_pass,
        "nonlinear_warp": _warp_applied,
        "raw_bytes": len(raw_rx),
        "sha256": sha_actual.hex(),
        "sha256_ok": True,
        "decode_ms": round(decode_ms, 1),
    }
    if outer_info is not None:
        stats["outer_cw_recovered"] = total_rs_corr
        stats["outer_cw_parity"] = outer_info["n_par"]
        stats["outer_cw_margin"] = max(0, int(outer_info["n_par"]) - int(total_rs_corr))
        stats["cauchy_used"] = int(total_rs_corr)
    if ldpc_meta is not None:
        stats["ldpc_cw_ok"] = ldpc_meta[0]
        stats["ldpc_cws"] = ldpc_meta[1]
        stats["ldpc_avg_iters"] = ldpc_meta[2]
        if prof.is_mlc or (len(ldpc_meta) >= 4 and ldpc_meta[3] > 0):
            stats["chase1_salvaged"] = int(ldpc_meta[3]) if len(ldpc_meta) >= 4 else 0
        if prof.is_mlc and len(ldpc_meta) >= 5 and ldpc_meta[4] is not None:
            stats["chase1_band_hist"] = [int(x) for x in ldpc_meta[4]]
        if prof.is_mlc:
            stats["rs_s2_fixes"] = int(ldpc_meta[5]) if len(ldpc_meta) >= 6 else 0
            stats["s2_erased_bins"] = int(ldpc_meta[6]) if len(ldpc_meta) >= 7 else 0
            stats["s2_erased_syms"] = int(ldpc_meta[7]) if len(ldpc_meta) >= 8 else 0
    if aic_pil_floor_ns is not None:
        stats["aic_pil_floor_ns"] = aic_pil_floor_ns
    return raw_rx, stats


# =============================================================================
# 10. WAV I/O & Header-Locked Live CoreAudio Capture (Mac B `ffmpeg -f avfoundation`)
# =============================================================================

def write_wav_pcm(path: Path, audio: np.ndarray, fs: Optional[int] = None, sampwidth: int = 2) -> None:
    """Write 1-D mono or 2-D stereo (N,2) float64 audio to 16-bit or 24-bit WAV."""
    if fs is None:
        fs = FS
    arr = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    ch = 2 if (arr.ndim == 2 and arr.shape[1] == 2) else 1
    flat = arr.reshape(-1)
    if sampwidth == 3:
        # Vectorized signed 24-bit little-endian PCM (<i4 truncated to low 3 bytes)
        i32 = np.round(flat * 8388607.0).astype("<i4")
        raw = i32.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    else:
        sampwidth = 2
        raw = np.round(flat * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(sampwidth)
        wf.setframerate(fs)
        wf.writeframes(raw)


def write_wav_pcm16(path: Path, audio: np.ndarray, fs: Optional[int] = None) -> None:
    write_wav_pcm(path, audio, fs=fs, sampwidth=2)


def read_wav_48k(path: Path) -> np.ndarray:
    """Read WAV/M4A at 48 kHz, preserving stereo (N,2) when 2 channels are present (supports 16-bit & 24-bit!)."""
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sr == FS and sw in (2, 3):
            if sw == 2:
                x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
            else:
                b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
                # Sign-extend 24-bit little-endian to int32
                sign = np.where((b[:, 2] & 0x80) != 0, np.uint8(0xFF), np.uint8(0x00))
                i32 = np.column_stack([b, sign]).reshape(-1).view("<i4")
                x = i32.astype(np.float64) / 8388608.0
            if ch == 2:
                return x.reshape(-1, 2)
            if ch > 2:
                return x.reshape(-1, ch)[:, :2]
            return x
    # Universal ffmpeg fallback: probe channel count so stereo M4A/FLAC stays 2-channel!
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    ch_out = 2 if probe.returncode == 0 and probe.stdout.strip().isdigit() and int(probe.stdout.strip()) >= 2 else 1
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-ac", str(ch_out), "-ar", str(FS), "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    arr = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64)
    return arr.reshape(-1, 2) if ch_out == 2 else arr


def read_wav_mono48k(path: Path) -> np.ndarray:
    x = read_wav_48k(path)
    return x.mean(axis=1) if x.ndim > 1 else x


def list_avfoundation_devices() -> int:
    try:
        import sounddevice as sd
        print("=== PortAudio / CoreAudio Inputs (recommended: --backend sounddevice) ===")
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f"  [{i}] {d['name']} (ch={d['max_input_channels']}, default_sr={d['default_samplerate']})")
        print()
    except ImportError:
        pass
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found in PATH", file=sys.stderr)
        return 1
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    print(p.stderr)
    return 0


def _resolve_sounddevice_input(device: str) -> tuple[Optional[int], str]:
    import sounddevice as sd
    devs = sd.query_devices()
    spec = (device or "").strip()
    if not spec or spec in (":0", "default"):
        idx = sd.default.device[0]
        if idx is not None and idx >= 0:
            return int(idx), str(devs[int(idx)]["name"])
        return None, "default"
    if spec.isdigit():
        idx = int(spec)
        return idx, str(devs[idx]["name"])
    # Match substring (e.g. "Line IN", "CUBILUX", "MacBook Pro Microphone")
    for i, d in enumerate(devs):
        if d["max_input_channels"] > 0 and spec.lower() in str(d["name"]).lower():
            return i, str(d["name"])
    raise ValueError(f"No PortAudio input device matching {device!r}; run `speedcast_modem.py devices` to list inputs.")


def _iter_live_chunks(
    device: str,
    backend: str,
    chunk_samples: int,
    max_seconds: float,
    ctrl: Optional[dict] = None,
):
    """Yield 48 kHz float64 chunks via native C99 CoreAudio HAL (preferred on macOS),
    PortAudio sounddevice fallback, or ffmpeg avfoundation."""
    use_ca = False
    use_sd = False
    is_avf_idx = bool(device.startswith(":") and device[1:].isdigit())
    if backend == "coreaudio":
        use_ca = True
    elif backend == "sounddevice":
        use_sd = True
    elif backend == "auto":
        if sys.platform == "darwin" and not is_avf_idx:
            try:
                _get_shannon_phy().load_coreaudio_hal_lib()
                use_ca = True
            except Exception:
                use_ca = False
        if not use_ca:
            try:
                import sounddevice  # noqa: F401
                if not is_avf_idx:
                    use_sd = True
                else:
                    print(
                        f"[live] Note: device {device!r} is an avfoundation index; pass a name like --device 'Line IN' "
                        "to use zero-drop native CoreAudio HAL (recommended for USB adapters).",
                        file=sys.stderr,
                    )
            except ImportError:
                use_sd = False

    if use_ca:
        spv1 = _get_shannon_phy()
        yielded = 0
        limit_samples = int(max_seconds * FS) if max_seconds > 0 else 0
        t_lbl = "continuous" if max_seconds <= 0 else f"timeout {max_seconds:.0f}s"
        first_open = True

        while limit_samples <= 0 or yielded < limit_samples:
            ca_rx = spv1.CoreAudioRxStream(
                device_query=device,
                sample_rate=float(FS),
                buf_frames=512 * RATE_MULT,
                ring_cap_frames=262144 * RATE_MULT,
            )
            opened_mono = time.monotonic()
            info = ca_rx.info
            n_ch = 2 if int(info.get("channels", 2)) >= 2 else 1
            if ctrl is not None:
                ctrl["faults"] = 0
                ctrl["adc_jumps"] = 0
                ctrl["hal_slips"] = 0
                ctrl["hal_overloads"] = 0
                ctrl["ring_drops"] = 0
                ctrl["last_status"] = ""
                ctrl["opened_at"] = opened_mono
                ctrl["reopen_reason"] = None
                ctrl["stream_reopened"] = not first_open
                ctrl["backend"] = "coreaudio"
            if first_open:
                print(
                    f"[live] Listening on native CoreAudio HAL [id={info.get('device_id')}] {info.get('device_name')!r} "
                    f"@ {FS // 1000} kHz {info.get('channels')}ch PCM (buf={info.get('buf_frames')}, "
                    f"planar={info.get('is_planar')}, {t_lbl})...",
                    file=sys.stderr,
                    flush=True,
                )
                first_open = False

            buf_parts: list[np.ndarray] = []
            buf_len = 0
            last_data_mono = opened_mono
            reopen_reason: Optional[str] = None
            try:
                while limit_samples <= 0 or yielded < limit_samples:
                    avail = ca_rx.available
                    if avail <= 0:
                        if (time.monotonic() - last_data_mono) >= 3.0:
                            reopen_reason = "CoreAudio HAL callback stall (3s)"
                            break
                        time.sleep(0.002)
                        continue
                    need = max(1, chunk_samples - buf_len)
                    blk = ca_rx.read_f64(min(avail, max(need, 1024 * RATE_MULT)))
                    if len(blk) == 0:
                        time.sleep(0.001)
                        continue
                    last_data_mono = time.monotonic()
                    buf_parts.append(blk if n_ch == 2 else blk[:, 0])
                    buf_len += len(blk)
                    if buf_len >= chunk_samples:
                        full = np.vstack(buf_parts) if n_ch == 2 else np.concatenate(buf_parts)
                        buf_parts.clear()
                        if len(full) > chunk_samples:
                            chunk = full[:chunk_samples]
                            rem = full[chunk_samples:]
                            buf_parts.append(rem)
                            buf_len = len(rem)
                        else:
                            chunk = full
                            buf_len = 0
                        yielded += len(chunk)
                        st_ca = ca_rx.stats()
                        slips_n = int(st_ca.get("hal_slips", 0))
                        ovl_n = int(st_ca.get("hal_overloads", 0))
                        rdrop_n = int(st_ca.get("ring_dropped_frames", 0))
                        if ctrl is not None:
                            ctrl["hal_slips"] = slips_n
                            ctrl["hal_overloads"] = ovl_n
                            ctrl["ring_drops"] = rdrop_n
                            ctrl["adc_jumps"] = slips_n
                            ctrl["faults"] = ovl_n
                            ctrl["last_status"] = (
                                f"hal_slips={slips_n} overloads={ovl_n} ring_drops={rdrop_n}"
                                if (slips_n or ovl_n or rdrop_n)
                                else ""
                            )
                            ctrl["stream_age_s"] = time.monotonic() - opened_mono
                        yield chunk
                        if ctrl is not None and ctrl.get("reopen_reason"):
                            reopen_reason = str(ctrl["reopen_reason"])
                            ctrl["reopen_reason"] = None
                            break
            finally:
                ca_rx.close()
            if reopen_reason is not None and max_seconds <= 0:
                ts_r = time.strftime("%H:%M:%S")
                print(f"[{ts_r}] [live] Refreshing native CoreAudio HAL stream ({reopen_reason})...", file=sys.stderr, flush=True)
                time.sleep(0.02)
                continue
            break
        return

    if use_sd:
        import sounddevice as sd
        yielded = 0
        limit_samples = int(max_seconds * FS) if max_seconds > 0 else 0
        t_lbl = "continuous" if max_seconds <= 0 else f"timeout {max_seconds:.0f}s"
        first_open = True

        while limit_samples <= 0 or yielded < limit_samples:
            dev_idx, dev_name = _resolve_sounddevice_input(device)
            devs = sd.query_devices()
            max_ch = int(devs[dev_idx]["max_input_channels"]) if dev_idx is not None else 1
            n_ch = 2 if max_ch >= 2 else 1
            q: queue.Queue[np.ndarray] = queue.Queue()
            fault_state = {"count": 0, "adc_jumps": 0, "last_status": "", "prev_adc": 0.0}
            opened_mono = time.monotonic()
            if ctrl is not None:
                ctrl["faults"] = 0
                ctrl["adc_jumps"] = 0
                ctrl["last_status"] = ""
                ctrl["opened_at"] = opened_mono
                ctrl["reopen_reason"] = None
                ctrl["stream_reopened"] = not first_open

            def cb(indata, frames, time_info, status):
                if status:
                    fault_state["count"] += 1
                    fault_state["last_status"] = str(status).strip()
                adc_t = float(getattr(time_info, "inputBufferAdcTime", 0.0) or 0.0)
                if adc_t > 0.0:
                    prev = fault_state["prev_adc"]
                    if prev > 0.0 and abs((adc_t - prev) - (frames / FS)) > 0.025:
                        fault_state["adc_jumps"] += 1
                    fault_state["prev_adc"] = adc_t
                if n_ch == 2:
                    q.put(indata[:, :2].astype(np.float64, copy=True))
                else:
                    q.put(indata[:, 0].astype(np.float64, copy=True))

            if first_open:
                print(
                    f"[live] Listening on CoreAudio/sounddevice [{dev_idx}] {dev_name!r} @ {FS // 1000} kHz {n_ch}ch PCM ({t_lbl})...",
                    file=sys.stderr,
                    flush=True,
                )
                first_open = False
            buf_parts: list[np.ndarray] = []
            buf_len = 0
            empty_timeouts = 0
            reopen_reason: Optional[str] = None
            with sd.InputStream(device=dev_idx, samplerate=FS, channels=n_ch, dtype="float32", blocksize=1024 * RATE_MULT, callback=cb):
                while limit_samples <= 0 or yielded < limit_samples:
                    try:
                        blk = q.get(timeout=1.0)
                        empty_timeouts = 0
                    except queue.Empty:
                        empty_timeouts += 1
                        if empty_timeouts >= 3 and max_seconds <= 0:
                            reopen_reason = "CoreAudio callback stall (3s)"
                            break
                        continue
                    buf_parts.append(blk)
                    buf_len += len(blk)
                    if buf_len >= chunk_samples:
                        chunk = np.vstack(buf_parts) if n_ch == 2 else np.concatenate(buf_parts)
                        buf_parts.clear()
                        buf_len = 0
                        yielded += len(chunk)
                        if ctrl is not None:
                            ctrl["faults"] = fault_state["count"]
                            ctrl["adc_jumps"] = fault_state["adc_jumps"]
                            ctrl["last_status"] = fault_state["last_status"]
                            ctrl["stream_age_s"] = time.monotonic() - opened_mono
                        elif fault_state["count"] > 0:
                            print(
                                f"[live] WARNING: CoreAudio status={fault_state['last_status']!r} count={fault_state['count']}",
                                file=sys.stderr,
                            )
                            fault_state["count"] = 0
                        yield chunk
                        if ctrl is not None and ctrl.get("reopen_reason"):
                            reopen_reason = str(ctrl["reopen_reason"])
                            ctrl["reopen_reason"] = None
                            break
            if reopen_reason is not None and max_seconds <= 0:
                ts_r = time.strftime("%H:%M:%S")
                print(f"[{ts_r}] [live] Refreshing CoreAudio stream ({reopen_reason})...", file=sys.stderr, flush=True)
                time.sleep(0.02)
                continue
            break
        return

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH for --live capture.")
    cmd = [
        "ffmpeg", "-v", "error", "-f", "avfoundation", "-i", device,
        "-ac", "1", "-ar", str(FS), "-f", "s16le", "pipe:1",
    ]
    t_lbl = "continuous" if max_seconds <= 0 else f"timeout {max_seconds:.0f}s"
    print(f"[live] Listening on avfoundation {device!r} @ {FS // 1000} kHz PCM ({t_lbl})...", file=sys.stderr, flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    yielded = 0
    limit_samples = int(max_seconds * FS) if max_seconds > 0 else 0
    try:
        assert proc.stdout is not None
        while limit_samples <= 0 or yielded < limit_samples:
            raw = proc.stdout.read(chunk_samples * 2)
            if not raw:
                break
            x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
            yielded += len(x)
            yield x
    finally:
        proc.terminate()
        proc.wait(timeout=2)


CLIP_FILENAME = "__clip__.txt"
CLIP_PREFIX = "__clip__."


def validate_clip_payload(payload: bytes, stats: dict) -> str:
    """Enforce strict RAM-only UTF-8 clipboard contract (zero arbitrary file transfer)."""
    fname = stats.get("filename") or ""
    if not fname.startswith(CLIP_PREFIX):
        raise ValueError(f"clip-only mode rejected non-clip packet (filename={fname!r})")
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"clip-only mode rejected non-UTF-8 binary payload ({exc})") from exc


def _build_pas_cw_gather_maps(layout: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute flat C99 gather maps for eq_grid (complex128 -> float64[rows*n_data*2])
    and nvar_grid (float64[rows*n_data]), plus Bresenham per-CW symbol spans [s_min, s_max]."""
    n_cws = int(layout["n_cws"])
    n_syms = int(layout["n_syms"])
    lanes = int(layout["lanes"])
    n_data = int(layout["n_data"])
    m_code = int(layout["codec"].m_code)
    car_idxs = layout["car_idxs"]
    alloc = layout["alloc"]
    perms = layout["perms"]

    flat_eq = np.empty((n_cws, m_code), dtype=np.int32)
    flat_nv = np.empty((n_cws, m_code), dtype=np.int32)
    cw_sym_min = np.full(n_cws, n_syms, dtype=np.int32)
    cw_sym_max = np.full(n_cws, -1, dtype=np.int32)

    off = 0
    for bi, ix in enumerate(car_idxs):
        nb = int(alloc[bi])
        n_car = len(ix)
        need_n = n_cws * nb
        p_act = perms[bi][:need_n].reshape(n_cws, nb)
        ri = p_act & 1
        q = p_act >> 1
        car_loc = q % n_car
        row = q // n_car
        sym_idx = row // lanes
        d_col = ix[car_loc]
        flat_eq[:, off : off + nb] = ((row * n_data + d_col) * 2 + ri).astype(np.int32)
        flat_nv[:, off : off + nb] = (row * n_data + d_col).astype(np.int32)
        cw_sym_min = np.minimum(cw_sym_min, np.min(sym_idx, axis=1))
        cw_sym_max = np.maximum(cw_sym_max, np.max(sym_idx, axis=1))
        off += nb

    return (
        np.ascontiguousarray(flat_eq, dtype=np.int32),
        np.ascontiguousarray(flat_nv, dtype=np.int32),
        cw_sym_min,
        cw_sym_max,
    )


def _fit_causal_iir_teq_mimo(
    lib: ctypes.CDLL,
    rx_cal: np.ndarray,
    dmt_tr_pos: float,
    pay_pos0: float,
    prof: ModemProfile,
    n_cp: int,
    n_probe_syms: int,
    pL_ref_probe: np.ndarray,
    pR_ref_probe: np.ndarray,
    slm_W8: Optional[np.ndarray],
    slm_masks: Optional[np.ndarray],
    use_1024_reuse: bool = False,
    tr1024_pos: float = 0.0,
    disable_iir_teq: bool = False,
    spur_mask_out: Optional[np.ndarray] = None,
) -> tuple[
    bool,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    np.ndarray,
    np.ndarray,
    int,
]:
    """Causal startup calibration: evaluates raw vs 32-tap TEQ vs (1-pole AC-coupling IIR + 32-tap TEQ)
    strictly on already-arrived training + first `n_probe_syms` data symbols.
    Honors v2.0.1 Cubilux rules: `abs(_lead_lo) > 0.03` RC gate & common L/R TEQ lock for CP <= 64.
    Returns (use_iir, b_iir, a_iir, wL_teq, wR_teq, pb, W00, W01, W10, W11, H_pow_L, H_pow_R,
             teq_gain_db, xtalk_db, seed_pil_sum_L, seed_pil_sum_R, seed_pil_cnt)."""
    spv1 = _get_shannon_phy()
    n_fft = prof.n_fft
    n_sym = n_fft + n_cp
    pay_bins = np.ascontiguousarray(prof.active_bins, dtype=np.int32)
    pilot_local = np.ascontiguousarray(np.arange(0, len(pay_bins), prof.pilot_step, dtype=np.int32), dtype=np.int32)
    data_local = np.ascontiguousarray(prof.data_local_idx, dtype=np.int32)
    n_bins, n_pil, n_data = len(pay_bins), len(pilot_local), len(data_local)
    k_abs = pay_bins.astype(np.float64)
    notched_loc = (
        np.flatnonzero(np.isin(pay_bins, prof.notched_bins)).astype(np.int32)
        if prof.notched_bins
        else np.empty(0, dtype=np.int32)
    )
    sg_w = 35 if n_fft >= 8192 * RATE_MULT else (17 if n_fft >= 4096 * RATE_MULT else 9)

    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    dp = lambda a: a.ctypes.data_as(c_dp) if a is not None else c_dp()
    i32p = lambda a: a.ctypes.data_as(c_i32p) if a is not None else c_i32p()
    i64p = lambda a: a.ctypes.data_as(c_i64p) if a is not None else c_i64p()

    def _est_h_at(rx_buf: np.ndarray, pb_c: int):
        if not use_1024_reuse:
            n_tr = _dmt_train_count(prof)
            T = _train_freq_vector(pay_bins, n_fft=n_fft)
            i0_tr = np.ascontiguousarray(
                [int(round(dmt_tr_pos + m * n_sym + (n_cp - pb_c))) for m in range(n_tr)],
                dtype=np.int64,
            )
            YL = np.empty((n_tr, n_bins), dtype=np.complex128)
            YR = np.empty((n_tr, n_bins), dtype=np.complex128)
            if int(lib.vdsp_batch_rfft_stereo_bins_f64(
                dp(rx_buf), len(rx_buf), i64p(i0_tr), n_tr, n_fft,
                i32p(pay_bins), n_bins, 1, dp(YL), dp(YR),
            )) != 0:
                raise ValueError("vdsp_batch_rfft_stereo_bins_f64 failed on dmt_train")
            if n_tr == 2:
                YLp, YLn = YL[0], YL[1]
                YRp, YRn = YR[0], YR[1]
            else:
                YLp, YLn = 0.5 * (YL[0] + YL[1]), 0.5 * (YL[2] + YL[3])
                YRp, YRn = 0.5 * (YR[0] + YR[1]), 0.5 * (YR[2] + YR[3])
            sp_tr_L = np.zeros(n_bins, dtype=bool) if (spur_mask_out is not None) else None
            sp_tr_R = np.zeros(n_bins, dtype=bool) if (spur_mask_out is not None) else None
            H_LL = _smooth_channel_savgol(0.5 * (YLp + YLn) / T, k_abs, win=sg_w, notched_local=notched_loc, spur_mask_out=sp_tr_L)
            H_LR = _smooth_channel_savgol(0.5 * (YLp - YLn) / T, k_abs, win=sg_w, notched_local=notched_loc)
            H_RL = _smooth_channel_savgol(0.5 * (YRp + YRn) / T, k_abs, win=sg_w, notched_local=notched_loc)
            H_RR = _smooth_channel_savgol(0.5 * (YRp - YRn) / T, k_abs, win=sg_w, notched_local=notched_loc, spur_mask_out=sp_tr_R)
            if spur_mask_out is not None and sp_tr_L is not None and sp_tr_R is not None and spur_mask_out.shape == (2, n_data):
                spur_mask_out[0] |= sp_tr_L[data_local]
                spur_mask_out[1] |= sp_tr_R[data_local]
        else:
            tr_bins_1 = np.ascontiguousarray(np.arange(prof.bin_lo // 2, prof.bin_hi // 2 + 1, dtype=np.int32), dtype=np.int32)
            T1 = _train_freq_vector(tr_bins_1, n_fft=N_FFT)
            n_sym_1 = N_FFT + n_cp
            i0_tr = np.ascontiguousarray(
                [int(round(tr1024_pos + m * n_sym_1 + (n_cp - pb_c))) for m in range(N_TRAIN)],
                dtype=np.int64,
            )
            YL1 = np.empty((N_TRAIN, len(tr_bins_1)), dtype=np.complex128)
            YR1 = np.empty((N_TRAIN, len(tr_bins_1)), dtype=np.complex128)
            if int(lib.vdsp_batch_rfft_stereo_bins_f64(
                dp(rx_buf), len(rx_buf), i64p(i0_tr), N_TRAIN, N_FFT,
                i32p(tr_bins_1), len(tr_bins_1), 1, dp(YL1), dp(YR1),
            )) != 0:
                raise ValueError("vdsp_batch_rfft_stereo_bins_f64 failed on 1024 train")
            YLp, YLn = 0.5 * (YL1[0] + YL1[1]), 0.5 * (YL1[2] + YL1[3])
            YRp, YRn = 0.5 * (YR1[0] + YR1[1]), 0.5 * (YR1[2] + YR1[3])
            H_LL, H_LR, H_RL, H_RR = _interp_h_1024_to_2048_mimo(
                0.5 * (YLp + YLn) / T1,
                0.5 * (YLp - YLn) / T1,
                0.5 * (YRp + YRn) / T1,
                0.5 * (YRp - YRn) / T1,
                tr_bins_1, pay_bins, notched_bins_2=prof.notched_bins,
                scale_mag=math.sqrt(float(n_fft) / float(N_FFT)),
            )
        det = H_LL * H_RR - H_LR * H_RL
        det = np.where(np.abs(det) < 1e-12, 1e-12 + 0.0j, det)
        W00 = np.ascontiguousarray(H_RR / det, dtype=np.complex128)
        W01 = np.ascontiguousarray(-H_LR / det, dtype=np.complex128)
        W10 = np.ascontiguousarray(-H_RL / det, dtype=np.complex128)
        W11 = np.ascontiguousarray(H_LL / det, dtype=np.complex128)
        H_pow_L = 1.0 / (np.abs(W00) ** 2 + np.abs(W01) ** 2 + 1e-18)
        H_pow_R = 1.0 / (np.abs(W10) ** 2 + np.abs(W11) ** 2 + 1e-18)
        sig_p = float(np.mean(np.abs(H_LL) ** 2) + np.mean(np.abs(H_RR) ** 2) + 1e-18)
        xt_p = float(np.mean(np.abs(H_LR) ** 2) + np.mean(np.abs(H_RL) ** 2) + 1e-18)
        xt_db = round(float(10.0 * math.log10(xt_p / sig_p)), 2)
        return W00, W01, W10, W11, H_pow_L, H_pow_R, H_LL, H_RR, xt_db

    def _score_cand(rx_buf: np.ndarray, pb_c: int):
        h_tup = _est_h_at(rx_buf, pb_c)
        W00, W01, W10, W11, H_pow_L, H_pow_R = h_tup[:6]
        w_pL = np.ascontiguousarray(H_pow_L[pilot_local], dtype=np.float64)
        w_pR = np.ascontiguousarray(H_pow_R[pilot_local], dtype=np.float64)
        sym_pos = pay_pos0 + np.arange(n_probe_syms, dtype=np.float64) * n_sym
        sym_i0 = np.ascontiguousarray(np.round(sym_pos + (n_cp - pb_c)).astype(np.int64), dtype=np.int64)
        if int(sym_i0[0]) < 0 or int(sym_i0[-1]) + n_fft > len(rx_buf):
            raise ValueError("probe window out of bounds")
        pred_tau = np.ascontiguousarray(sym_i0.astype(np.float64) - (sym_pos + (n_cp - pb_c)), dtype=np.float64)
        eq_p = np.empty((n_probe_syms * 2, n_data), dtype=np.complex128)
        peL = np.empty((n_probe_syms, n_pil), dtype=np.float64)
        peR = np.empty((n_probe_syms, n_pil), dtype=np.float64)
        evL = np.empty(n_probe_syms, dtype=np.float64)
        evR = np.empty(n_probe_syms, dtype=np.float64)
        if int(lib.vdsp_batch_rfft_mimo_eq_tracked_f64(
            dp(rx_buf), len(rx_buf), i64p(sym_i0), dp(pred_tau), n_probe_syms, n_fft,
            i32p(pay_bins), n_bins, i32p(pilot_local), n_pil, i32p(data_local), n_data,
            dp(W00), dp(W01), dp(W10), dp(W11), dp(w_pL), dp(w_pR),
            dp(pL_ref_probe), dp(pR_ref_probe), dp(slm_W8), dp(slm_masks), 1, 1,
            dp(eq_p), dp(peL), dp(peR), dp(evL), dp(evR),
            c_dp(), c_dp(), c_dp(), c_i32p(), c_i32p(),
        )) != 0:
            raise ValueError("vdsp_batch_rfft_mimo_eq_tracked_f64 failed on probe")
        sc = float(np.median(0.5 * (evL + evR)))
        clean_m = (evL < 0.05) & (evR < 0.05)
        cnt_c = int(np.sum(clean_m))
        p_sum_L = np.sum(peL[clean_m], axis=0) if cnt_c > 0 else np.zeros(n_pil, dtype=np.float64)
        p_sum_R = np.sum(peR[clean_m], axis=0) if cnt_c > 0 else np.zeros(n_pil, dtype=np.float64)
        eq_clean_L = eq_p[0::2][clean_m] if cnt_c > 0 else np.empty((0, n_data), dtype=np.complex128)
        eq_clean_R = eq_p[1::2][clean_m] if cnt_c > 0 else np.empty((0, n_data), dtype=np.complex128)
        # Blend H_pow-weighted median EVM with 8% unweighted per-pilot median error:
        # prevents H_pow-attenuated Pilot 0 (bin 8 after RC IIR, -28.5 dB weight) from hiding -44 dB
        # Band-0/Band-5 ISI blowouts on CP=64 while preserving mid-band accuracy against 1/f hum on live N=8192!
        sc_unw = 0.5 * (float(np.mean(np.median(peL, axis=0))) + float(np.mean(np.median(peR, axis=0))))
        sc_sel = sc + 0.08 * sc_unw
        return sc_sel, sc, h_tup, p_sum_L, p_sum_R, cnt_c, eq_clean_L, eq_clean_R

    if n_cp >= 128 * RATE_MULT:
        pb_cands = [16 * RATE_MULT, 24 * RATE_MULT, 32 * RATE_MULT, 48 * RATE_MULT, 64 * RATE_MULT]
    elif n_cp >= 64 * RATE_MULT:
        pb_cands = [20 * RATE_MULT, 24 * RATE_MULT, 28 * RATE_MULT, 32 * RATE_MULT, 36 * RATE_MULT]
    else:
        pb_cands = [max(2, n_cp // 4), max(4, n_cp // 2), max(4, (3 * n_cp) // 4)]
    pb_base = min(n_cp // 2, 48 * RATE_MULT) if n_cp >= 96 * RATE_MULT else min(n_cp // 2, 32 * RATE_MULT)
    sc_base_sel, sc_base, h_base, psL_base, psR_base, pc_base, eqL_base, eqR_base = _score_cand(rx_cal, pb_base)
    best_raw = (sc_base_sel, sc_base, False, np.array([1.0, 0.0]), np.array([1.0, 0.0]), None, None, pb_base, h_base, psL_base, psR_base, pc_base, eqL_base, eqR_base)

    if not disable_iir_teq and sc_base_sel >= 1e-6:
        for pbc in pb_cands:
            if pbc == pb_base:
                continue
            try:
                sc_p_sel, sc_p, h_p, psL_p, psR_p, pc_p, eqL_p, eqR_p = _score_cand(rx_cal, pbc)
                if sc_p_sel < best_raw[0]:
                    best_raw = (sc_p_sel, sc_p, False, np.array([1.0, 0.0]), np.array([1.0, 0.0]), None, None, pbc, h_p, psL_p, psR_p, pc_p, eqL_p, eqR_p)
            except ValueError:
                continue

        n_taps_teq = min(64, 32 * RATE_MULT)
        h_len_teq = max(96 * RATE_MULT, min(160 * RATE_MULT, n_cp + 64 * RATE_MULT))
        tw_teq = (16 * RATE_MULT) if n_cp <= 64 * RATE_MULT else max(12 * RATE_MULT, min(n_cp - 4 * RATE_MULT, 64 * RATE_MULT))
        reg_teq = 1e-3 if n_cp <= 64 * RATE_MULT else 3e-4
        rx_tmp = np.empty_like(rx_cal)
        teq_cands: list[tuple] = []

        def _try_teq(rx_src: np.ndarray, H_L_c: np.ndarray, H_R_c: np.ndarray, use_iir_c: bool, b_c: np.ndarray, a_c: np.ndarray) -> None:
            wL_c, gL_c = spv1.fit_mmse_teq(H_L_c, pay_bins, n_fft, n_taps=n_taps_teq, target_win=tw_teq, h_len=h_len_teq, reg=reg_teq)
            wR_c, gR_c = spv1.fit_mmse_teq(H_R_c, pay_bins, n_fft, n_taps=n_taps_teq, target_win=tw_teq, h_len=h_len_teq, reg=reg_teq)
            if max(gL_c, gR_c) < 2.0 and not use_iir_c:
                return
            if n_cp <= 64 * RATE_MULT:
                if gL_c >= gR_c:
                    wR_c, gR_c = wL_c, gL_c
                else:
                    wL_c, gL_c = wR_c, gR_c
            wL_use = np.ascontiguousarray(wL_c, dtype=np.float64) if gL_c >= 2.0 else None
            wR_use = np.ascontiguousarray(wR_c, dtype=np.float64) if gR_c >= 2.0 else None
            if int(lib.vdsp_apply_iir_teq_stereo_f64(
                dp(rx_src), len(rx_src), 0, 1.0, 0.0, 0.0, dp(wL_use), dp(wR_use), n_taps_teq, dp(rx_tmp)
            )) != 0:
                return
            for pbc in pb_cands:
                try:
                    sc_t_sel, sc_t, h_t, psL_t, psR_t, pc_t, eqL_t, eqR_t = _score_cand(rx_tmp, pbc)
                    teq_cands.append((sc_t_sel, sc_t, use_iir_c, b_c, a_c, wL_use, wR_use, pbc, h_t, psL_t, psR_t, pc_t, eqL_t, eqR_t))
                except ValueError:
                    continue

        _try_teq(rx_cal, h_base[6], h_base[7], False, np.array([1.0, 0.0]), np.array([1.0, 0.0]))

        has_rc_pole = True
        if n_cp <= 64 * RATE_MULT and len(pay_bins) >= 128:
            _ph_l = np.unwrap(np.angle(h_base[6]))
            _i_lo, _i_hi = len(k_abs) // 5, (len(k_abs) * 3) // 4
            _pm = np.polyfit(k_abs[_i_lo:_i_hi], _ph_l[_i_lo:_i_hi], 1)
            _lead_lo = float(np.mean((_ph_l - np.polyval(_pm, k_abs))[:8]))
            has_rc_pole = abs(_lead_lo) > 0.03
        if has_rc_pole:
            a_ac = 0.994 ** (1.0 / float(RATE_MULT))
            a_sh = 0.75 ** (1.0 / float(RATE_MULT))
            b_ac = np.array([1.0, -a_ac], dtype=np.float64)
            a_ac_v = np.array([1.0, -a_sh], dtype=np.float64)
            rx_iir = np.empty_like(rx_cal)
            if int(lib.vdsp_apply_iir_teq_stereo_f64(
                dp(rx_cal), len(rx_cal), 1, float(b_ac[0]), float(b_ac[1]), float(a_ac_v[1]),
                c_dp(), c_dp(), 0, dp(rx_iir),
            )) == 0:
                try:
                    _, _, h_iir, _, _, _, _, _ = _score_cand(rx_iir, pb_base)
                    _try_teq(rx_iir, h_iir[6], h_iir[7], True, b_ac, a_ac_v)
                except ValueError:
                    pass

        # Compare use_iir=False vs use_iir=True head-to-head and gate ONLY against best_raw * 0.94!
        best = best_raw
        if teq_cands:
            best_teq = min(teq_cands, key=lambda c: c[0])
            if best_teq[0] < best_raw[0] * 0.94:
                best = best_teq
    else:
        best = best_raw

    teq_gain_db = round(max(0.0, float(10.0 * math.log10((sc_base + 1e-12) / (best[1] + 1e-12)))), 2)
    W00, W01, W10, W11, H_pow_L, H_pow_R, _, _, xt_db = best[8]
    return (
        bool(best[2]), best[3], best[4], best[5], best[6], int(best[7]),
        W00, W01, W10, W11, H_pow_L, H_pow_R, teq_gain_db, xt_db,
        best[9], best[10], int(best[11]), best[12], best[13],
    )


class StreamRxSession:
    """Track-1 Live Streaming RX Session (C11 SPSC StereoRing + Causal 22.5 kHz Pilot +
    vDSP_fft_zroptD MIMO EQ + Incremental Bresenham MLC CW Decode + Mandatory Full-Burst Rescue).

    Directly callable by CoreAudio `sounddevice.InputStream` callbacks (`push_f32` / `push_f64`,
    lock-free zero-GIL-blocking C11 SPSC ring push) AND wired into `listen_daemon_mac_b`.
    Supports BOTH `N=8192/CP=128` and `N=2048/CP=64` (`pas-mlc`), `pas-256m` (`diag_5mb_live.npy`),
    and seamless fallback to `decode_audio_to_bytes` for legacy profiles.
    """

    def __init__(
        self,
        *,
        stealth: bool = False,
        cal_overrides: Optional[dict] = None,
        ring_cap_frames: int = 131072,
        diag: bool = False,
        chirp_hint: Optional[tuple[int, float]] = None,
        disable_causal_teq: bool = False,
        force_rescue: bool = False,
        delta_base: Optional[bytes] = None,
        delta_cache: Optional[DeltaBaseCache] = None,
    ):
        self.spv1 = _get_shannon_phy()
        self.lib = self.spv1.load_vdsp_stream_rx_lib()
        self.ring = self.spv1.StereoRing(cap_frames=ring_cap_frames)
        self.stealth = bool(stealth)
        self.cal_overrides = cal_overrides
        self.diag = bool(diag)
        self._chirp_hint = chirp_hint
        self._disable_causal_teq = bool(disable_causal_teq)
        self._force_rescue = bool(force_rescue)
        self._delta_base = delta_base
        self._delta_cache = delta_cache

        # Public telemetry attributes (also mirrored in returned stats dict)
        self.cws_decoded_before_eos: int = 0
        self.post_airtime_ms: float = 0.0
        self.dsp_post_airtime_ms: float = 0.0
        self.ring_drops: int = 0
        self._burst_drops_locked: bool = False
        self.causal_pass1_ok: bool = False
        self.rescue_triggered: bool = False

        self._last_push_time: float = 0.0
        self._eos_wr_pos: int = 0
        self._eos_event = threading.Event()
        self._stop_event = threading.Event()
        self._done_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._result: Optional[tuple[bytes, dict]] = None
        self._error: Optional[BaseException] = None
        self._closed = False

    def push_f64(self, frames_lr: np.ndarray) -> int:
        n = self.ring.push_f64(frames_lr)
        self._last_push_time = time.perf_counter()
        return n

    def push_f32(self, frames_lr: np.ndarray) -> int:
        n = self.ring.push_f32(frames_lr)
        self._last_push_time = time.perf_counter()
        return n

    def mark_eos(self) -> None:
        self._eos_wr_pos = self.ring.wr_pos
        if self._last_push_time <= 0.0:
            self._last_push_time = time.perf_counter()
        self._eos_event.set()

    def start(self) -> None:
        if self._worker is not None:
            return
        self._worker = threading.Thread(target=self._worker_entry, name="speedcast-stream-rx", daemon=True)
        self._worker.start()

    def wait_result(self, timeout: Optional[float] = None) -> tuple[bytes, dict]:
        if self._worker is None:
            self.start()
        if not self._done_event.wait(timeout=timeout):
            raise TimeoutError(f"StreamRxSession timed out after {timeout} s waiting for packet")
        if self._worker is not None:
            self._worker.join(timeout=5.0)
        if not self._burst_drops_locked:
            self.ring_drops = self.ring.dropped_frames
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result

    def finish(self, timeout: Optional[float] = 120.0) -> tuple[bytes, dict]:
        self.mark_eos()
        return self.wait_result(timeout=timeout)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        self._eos_event.set()
        if self._worker is not None and self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout=2.0)
        self.ring.close()

    def __enter__(self) -> "StreamRxSession":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _worker_entry(self) -> None:
        pinned = False
        try:
            self.ring.pin_producer()
            pinned = True
            self._result = self._run_consumer()
        except BaseException as exc:
            self._error = exc
        finally:
            if not self._burst_drops_locked:
                try:
                    self.ring_drops = self.ring.dropped_frames
                except Exception:
                    pass
            if pinned:
                self.ring.unpin_producer()
            self._done_event.set()

    def _run_consumer(self) -> tuple[bytes, dict]:
        lib = self.lib
        ring_ptr = self.ring._ptr
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        dp = lambda a: a.ctypes.data_as(c_dp) if a is not None else c_dp()
        fp = lambda a: a.ctypes.data_as(c_fp) if a is not None else c_fp()
        i32p = lambda a: a.ctypes.data_as(c_i32p) if a is not None else c_i32p()
        i64p = lambda a: a.ctypes.data_as(c_i64p) if a is not None else c_i64p()

        chirp_ref = _build_chirp(15200.0, 19500.0) if self.stealth else _build_chirp(CHIRP_F0, CHIRP_F1)
        chirp_analytic = signal.hilbert(chirp_ref)
        chirp_norm = float(np.linalg.norm(chirp_ref)) + 1e-12
        cp_candidates = list(CP_TABLE)
        if self.cal_overrides and self.cal_overrides.get("n_cp") in cp_candidates:
            cp_candidates.remove(self.cal_overrides["n_cp"])
            cp_candidates.insert(0, self.cal_overrides["n_cp"])

        # -----------------------------------------------------------------
        # Stage 0: Lock Chirp Preamble (either from hint or blind live scan)
        # -----------------------------------------------------------------
        chirp_abs = -1
        chirp_snr = 0.0
        idle_keep = min(int(1.2 * FS), self.ring.cap_frames // 2)
        last_scan_wr = 0
        if self._chirp_hint is not None:
            chirp_abs = int(self._chirp_hint[0])
            chirp_snr = float(self._chirp_hint[1])
        else:
            min_scan = CHIRP_LEN + 4096 * RATE_MULT
            scan_overlap = CHIRP_LEN + 2048 * RATE_MULT
            max_scan_win = max(min_scan, min(idle_keep + 8192 * RATE_MULT, self.ring.cap_frames - 2048 * RATE_MULT))
            while not self._stop_event.is_set():
                wr_now = self.ring.wr_pos
                rd_now = self.ring.rd_pos
                avail = wr_now - rd_now
                eos_now = self._eos_event.is_set() and (wr_now >= self._eos_wr_pos)
                if avail >= min_scan and (wr_now > last_scan_wr or avail > max_scan_win or eos_now):
                    # Strictly scan forward from rd_now so preloaded or lagged audio never skips the chirp!
                    win_lo = rd_now
                    win_len = min(avail, max_scan_win)
                    scan_buf = self.ring.read_abs_window(win_lo, win_len)
                    last_scan_wr = win_lo + win_len
                    if scan_buf is not None:
                        scan_m = scan_buf.mean(axis=1)
                        if float(np.max(np.abs(scan_m))) >= 1e-3:
                            c_idx, snr = _find_chirp_start(scan_m, chirp_ref, stealth=self.stealth)
                            if snr >= 10.0 and (c_idx + CHIRP_LEN + int(0.05 * FS)) <= win_len:
                                w_seg = scan_m[c_idx : c_idx + CHIRP_LEN]
                                nc = abs(complex(np.vdot(chirp_analytic, w_seg))) / (
                                    float(np.linalg.norm(w_seg)) * chirp_norm + 1e-12
                                )
                                if nc >= 0.08:
                                    chirp_abs = win_lo + c_idx
                                    chirp_snr = snr
                                    break
                    if win_lo + win_len < wr_now:
                        adv_to = max(rd_now + 1, win_lo + win_len - scan_overlap)
                        self.ring.advance_to(adv_to)
                        continue
                    if avail > idle_keep + 4096 * RATE_MULT:
                        self.ring.advance_to(wr_now - idle_keep)
                if eos_now:
                    raise ValueError("No valid chirp preamble detected before end-of-stream")
                time.sleep(0.0005)
            if self._stop_event.is_set():
                raise RuntimeError("StreamRxSession stopped")

        # -----------------------------------------------------------------
        # Stage 1: Probe Header (~320 ms after chirp, retries up to 2.5 s)
        # -----------------------------------------------------------------
        rd_at_lock = self.ring.rd_pos
        pre_p = min(max(0, chirp_abs - rd_at_lock), 2048 * RATE_MULT)
        burst_base_abs = chirp_abs - pre_p
        hdr = None
        needed = 0.0
        n_hdr_syms = 0
        pos_after_hdr = 0.0
        n_cp = 0
        coarse_ppm = 0.0
        last_hdr_err: Optional[Exception] = None
        last_probe_wr = 0

        while not self._stop_event.is_set():
            wr_now = self.ring.wr_pos
            eos_now = self._eos_event.is_set() and (wr_now >= self._eos_wr_pos)
            have_post = wr_now - chirp_abs
            if (have_post >= int(0.32 * FS) and wr_now >= last_probe_wr + 2048 * RATE_MULT) or eos_now:
                read_len = min(wr_now - burst_base_abs, pre_p + int(2.6 * FS))
                if read_len >= pre_p + CHIRP_LEN + CHIRP_GAP + 4 * (N_FFT + 16):
                    head_buf = self.ring.read_abs_window(burst_base_abs, read_len)
                    last_probe_wr = wr_now
                    if head_buf is not None:
                        try:
                            hdr, needed, n_hdr_syms, pos_after_hdr, n_cp, coarse_ppm = _probe_header_any_cp(
                                head_buf, pre_p, cp_candidates, stealth=self.stealth, allow_wide_ppm=True
                            )
                            break
                        except Exception as exc:
                            last_hdr_err = exc
            if eos_now or have_post >= int(2.5 * FS):
                raise ValueError(f"Header probe failed (chirp SNR={chirp_snr:.1f}): {last_hdr_err}")
            time.sleep(0.0005)

        if self._stop_event.is_set() or hdr is None:
            raise RuntimeError("StreamRxSession stopped during header probe")

        prof: ModemProfile = hdr["profile"]
        codec_id: int = int(hdr["codec"])
        raw_len: int = int(hdr["raw_len"])
        comp_len: int = int(hdr["comp_len"])
        is_stereo: bool = bool(hdr["stereo"])
        has_aic_pilot: bool = bool(hdr.get("aic_pilot", False))
        framed_len = comp_len + 32
        target_abs = chirp_abs + int(math.ceil(needed))

        # Non-streaming fallback path (legacy / mono / non-AIC / extreme >200 ppm)
        can_stream_causal = (
            prof.is_pas
            and prof.pas_mode in ("mlc", "mlc2", "256m")
            and is_stereo
            and has_aic_pilot
            and abs(coarse_ppm) <= 200.0
        )
        if not can_stream_causal:
            cap_len = max(1, (target_abs - burst_base_abs) + 4096 * RATE_MULT)
            capture_f32 = np.zeros((cap_len, 2), dtype=np.float32)
            cur_c = ctypes.c_size_t(burst_base_abs)
            t_eos = 0.0
            while not self._stop_event.is_set():
                wr_now = self.ring.wr_pos
                eos_now = (wr_now >= target_abs) or (self._eos_event.is_set() and wr_now >= self._eos_wr_pos)
                lim = min(wr_now, burst_base_abs + cap_len)
                if lim > int(cur_c.value):
                    take = lim - int(cur_c.value)
                    lib.stream_rx_ingest_from_ring(
                        ring_ptr, None, ctypes.byref(cur_c), ctypes.c_size_t(take),
                        c_dp(), ctypes.c_size_t(0), c_i64p(),
                        fp(capture_f32), ctypes.c_size_t(burst_base_abs), ctypes.c_size_t(cap_len),
                    )
                    if int(cur_c.value) > 1024:
                        self.ring.advance_to(int(cur_c.value) - 1024)
                if eos_now:
                    t_eos = self._last_push_time if self._last_push_time > 0.0 else time.perf_counter()
                    break
                time.sleep(0.0005)
            n_cap = max(0, int(cur_c.value) - burst_base_abs)
            self.ring_drops = self.ring.dropped_frames
            self._burst_drops_locked = True
            raw_rx, stats = decode_audio_to_bytes(
                capture_f32[:n_cap].astype(np.float64),
                stealth=self.stealth, cal_overrides=self.cal_overrides,
                chirp_hint=(pre_p, chirp_snr), diag=self.diag,
                delta_base=self._delta_base, delta_cache=self._delta_cache,
            )
            post_ms = round(max(0.0, (time.perf_counter() - t_eos) * 1000.0), 2)
            self.post_airtime_ms = post_ms
            self.dsp_post_airtime_ms = post_ms
            self.causal_pass1_ok = False
            self.rescue_triggered = False
            stats.update({
                "streaming_rx": False,
                "cws_decoded_before_eos": 0,
                "post_airtime_ms": post_ms,
                "dsp_post_airtime_ms": post_ms,
                "ring_drops": self.ring_drops,
                "causal_pass1_ok": False,
                "rescue_triggered": False,
            })
            return raw_rx, stats

        # -----------------------------------------------------------------
        # Stage 2: Full Track-1 Causal Streaming (pas-mlc N=8192 & N=2048, + pas-256m)
        # -----------------------------------------------------------------
        is_mlc = prof.is_mlc
        is_mlc2 = prof.is_mlc2
        reuse_2x = _is_mlc_short_reuse(prof)
        n_fft = prof.n_fft
        n_sym_pay = n_fft + n_cp
        dmt_tr = 0 if reuse_2x else _dmt_train_count(prof)
        # Use exact 0-ppm post-warp nominal header span (matches decode_audio_to_bytes after pilot warp;
        # avoids +-1 sample unwarped pos_after_hdr drift offset vs tr1024_rel at +-100 ppm!).
        dmt_tr_start_rel = CHIRP_LEN + CHIRP_GAP + (N_TRAIN + n_hdr_syms) * (N_FFT + n_cp)
        pay_start_rel = dmt_tr_start_rel + dmt_tr * n_sym_pay
        tr1024_rel = CHIRP_LEN + CHIRP_GAP
        layout = _pas_packet_layout(prof, True, framed_len)
        outer_info = _pas_outer_layout(prof, framed_len)
        codec = layout["codec"]
        n_syms = int(layout["n_syms"])
        n_cws = int(layout["n_cws"])
        k_cw = int(codec.k_info_cw)
        cw_bytes_packed = (k_cw + 7) // 8
        tail_g = int(0.010 * FS) if (reuse_2x and hdr.get("short_tail")) else int(0.05 * FS)

        fade_s = 128 * RATE_MULT
        pil_lead_rx = min(128 * RATE_MULT, CHIRP_GAP // 2) if reuse_2x else -fade_s
        pil_body_start = max(burst_base_abs, chirp_abs + CHIRP_LEN + CHIRP_GAP - pil_lead_rx)
        pil_body_end = chirp_abs + pay_start_rel + n_syms * n_sym_pay + tail_g
        burst_cap_len = max(
            (target_abs - burst_base_abs) + 4096 * RATE_MULT,
            (pil_body_end - burst_base_abs) + 4096 * RATE_MULT,
        )

        pay_bins = np.ascontiguousarray(prof.active_bins, dtype=np.int32)
        pilot_local = np.ascontiguousarray(np.arange(0, len(pay_bins), prof.pilot_step, dtype=np.int32), dtype=np.int32)
        data_local = np.ascontiguousarray(prof.data_local_idx, dtype=np.int32)
        n_bins, n_pil, n_data = len(pay_bins), len(pilot_local), len(data_local)
        k_pil = pay_bins[pilot_local].astype(np.float64)
        k_data = pay_bins[data_local].astype(np.float64)
        pL_ref_all = np.ascontiguousarray(
            np.vstack([_pilot_symbols(n_pil, (n_hdr_syms + ds) * 2) for ds in range(n_syms)]), dtype=np.float64
        )
        pR_ref_all = np.ascontiguousarray(
            np.vstack([_pilot_symbols(n_pil, (n_hdr_syms + ds) * 2 + 1) for ds in range(n_syms)]), dtype=np.float64
        )
        slm_tbl = _mlc_slm_tables(prof)
        slm_W8 = np.ascontiguousarray(slm_tbl[0], dtype=np.float64) if slm_tbl is not None else None
        slm_masks = np.ascontiguousarray(slm_tbl[1], dtype=np.complex128) if slm_tbl is not None else None

        flat_eq_map = flat_nv_map = None
        sym_to_cws: list[list[int]] = [[] for _ in range(n_syms)]
        prbs_all: Optional[np.ndarray] = None
        if is_mlc:
            flat_eq_map, flat_nv_map, _, cw_sym_max = _build_pas_cw_gather_maps(layout)
            for ci in range(n_cws):
                sym_to_cws[int(cw_sym_max[ci])].append(ci)
            prbs_all = np.ascontiguousarray(layout["prbs_masks_all"], dtype=np.uint8)
            codec._ensure_ess_slots()

        f_pil_hz = _PAS_256M_PILOT_HZ_BASE * RATE_MULT
        pt = self.spv1.CausalPilotTracker(
            fs=float(FS), f_pil=f_pil_hz, f_pass=90.0 * RATE_MULT, f_stop=118.0 * RATE_MULT
        )
        try:
            capture_f32 = np.zeros((burst_cap_len, 2), dtype=np.float32)
            pre_cur = ctypes.c_size_t(burst_base_abs)
            pre_take = pil_body_start - burst_base_abs
            if pre_take > 0:
                got_pre = int(lib.stream_rx_ingest_from_ring(
                    ring_ptr, None, ctypes.byref(pre_cur), ctypes.c_size_t(pre_take),
                    c_dp(), ctypes.c_size_t(0), c_i64p(),
                    fp(capture_f32), ctypes.c_size_t(burst_base_abs), ctypes.c_size_t(burst_cap_len),
                ))
                if got_pre != pre_take:
                    raise RuntimeError(f"Pre-pilot ring ingest short ({got_pre} != {pre_take})")

            iir_pad = 160 * RATE_MULT
            teq_post = 32 * RATE_MULT
            # Safely free leading frames before BOTH pil_body_start and calibration window (prevents 65k ring overflow at 10x pace!)
            tr_anchor_rel0 = tr1024_rel if reuse_2x else dmt_tr_start_rel
            rd_hdr_safe = min(pil_body_start, chirp_abs + tr_anchor_rel0 - iir_pad - 512 * RATE_MULT)
            if rd_hdr_safe > 512 * RATE_MULT:
                self.ring.advance_to(rd_hdr_safe - 512 * RATE_MULT)

            pil_cur = ctypes.c_size_t(pil_body_start)
            tau_cap = max(8192, (pil_body_end - pil_body_start) + 8192 * RATE_MULT)
            tau_buf = np.empty(tau_cap, dtype=np.float64)
            tau_len = 0
            tau_chunk = np.empty(16384 * RATE_MULT, dtype=np.float64)
            has_tau_anchor = False
            tau_anchor_val = 0.0
            pil_flushed = False
            t_eos: float = 0.0
            s_p0 = pil_body_start - burst_base_abs

            def _get_d_vec(rel_idx: np.ndarray, slope_cur: float) -> np.ndarray:
                p_idx = rel_idx - float(s_p0)
                v = np.empty_like(rel_idx, dtype=np.float64)
                m_lo = p_idx < 0.0
                m_hi = p_idx >= float(tau_len - 1)
                m_mid = (~m_lo) & (~m_hi)
                if np.any(m_mid):
                    pm = p_idx[m_mid]
                    i0 = pm.astype(np.int64)
                    f = pm - i0
                    v[m_mid] = tau_buf[i0] * (1.0 - f) + tau_buf[i0 + 1] * f
                if np.any(m_lo):
                    v[m_lo] = tau_buf[0] + slope_cur * p_idx[m_lo]
                if np.any(m_hi):
                    v[m_hi] = tau_buf[tau_len - 1] + slope_cur * (p_idx[m_hi] - float(tau_len - 1))
                return v - tau_anchor_val

            cal_locked = False
            use_iir = False
            b_iir = np.array([1.0, 0.0], dtype=np.float64)
            a_iir = np.array([1.0, 0.0], dtype=np.float64)
            wL_teq: Optional[np.ndarray] = None
            wR_teq: Optional[np.ndarray] = None
            pb = _cp_pullback(n_cp)
            teq_gain_db = 0.0
            xtalk_db: Optional[float] = None
            dmt_tr_delta = 0
            W00 = W01 = W10 = W11 = w_pL = w_pR = H_pow_Ld = H_pow_Rd = None

            eq_data = np.zeros((n_syms * 2, n_data), dtype=np.complex128)
            nvar_arr = np.zeros((n_syms * 2, n_data), dtype=np.float64)
            pil_e2_L = np.zeros((n_syms, n_pil), dtype=np.float64)
            pil_e2_R = np.zeros((n_syms, n_pil), dtype=np.float64)
            evm_L_arr = np.zeros(n_syms, dtype=np.float64)
            evm_R_arr = np.zeros(n_syms, dtype=np.float64)
            tau_raw_hist: list[float] = []

            bits_packed = np.zeros((n_cws, cw_bytes_packed), dtype=np.uint8) if is_mlc else None
            erased_cw = np.ones(n_cws, dtype=bool)
            crc_frozen: dict[int, tuple] = {}
            cw_ok = 0
            iter_sum = 0
            chase1_salvaged = 0
            chase1_band_hist = [0] * int(codec.n_bands) if is_mlc else None
            rs_s2_fixes_tot = 0
            s2_erased_syms_cw = np.zeros(n_cws, dtype=np.int32)
            h_spur_data_mask = np.zeros((2, n_data), dtype=bool) if is_mlc2 else None
            s2_erased_bin_mask = np.zeros((2, n_data), dtype=bool) if is_mlc2 else None
            rs_s2_1 = np.zeros(1, dtype=np.int32)
            s2_er_1 = np.zeros(1, dtype=np.int32)

            pil_sum_L = np.zeros(n_pil, dtype=np.float64)
            pil_sum_R = np.zeros(n_pil, dtype=np.float64)
            pil_cnt_clean = 0
            dof_corr = (2.0 * n_pil) / max(2.0 * n_pil - 1.0, 1.0)
            log_k_pil = np.log(np.maximum(k_pil, 1.0))
            log_k_data = np.log(np.maximum(k_data, 1.0))

            # Causal online blind PAS characteristic-function noise floor for incremental pas-mlc CW decode
            # (resolves sharp Band-0/Band-5 TEQ noise floors; masks unused tail carriers identically to batch CF!).
            s2_cf = math.sqrt(2.0)
            kern5_cf = np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float64)
            cf_k_vec = np.zeros(n_data, dtype=np.float64)
            cf_c_vec = np.zeros(n_data, dtype=np.float64)
            cf_band_ixs: list[np.ndarray] = []
            cf_tail_by_row: dict[int, list[tuple[int, int]]] = {}
            if is_mlc and hasattr(codec, "bands"):
                alloc_cf = layout["alloc"]
                perms_cf = layout["perms"]
                for bi_cf, ix_cf in enumerate(layout["car_idxs"]):
                    if bi_cf < len(codec.bands):
                        ds_cf = float(codec.bands[bi_cf]["d_scale"])
                        if ds_cf > 0.0:
                            cf_k_vec[ix_cf] = math.pi / ds_cf
                            cf_c_vec[ix_cf] = 2.0 * ds_cf * ds_cf / (math.pi * math.pi)
                            cf_band_ixs.append(ix_cf)
                            need_cf = n_cws * int(alloc_cf[bi_cf])
                            tail_cf = perms_cf[bi_cf][need_cf:]
                            if len(tail_cf) > 0:
                                n_car_cf = len(ix_cf)
                                t_ri_cf = tail_cf & 1
                                t_q_cf = tail_cf >> 1
                                t_rows_cf = t_q_cf // n_car_cf
                                t_cols_cf = t_q_cf - t_rows_cf * n_car_cf
                                for r_v, c_v, ri_v in zip(t_rows_cf.tolist(), t_cols_cf.tolist(), t_ri_cf.tolist()):
                                    cf_tail_by_row.setdefault(r_v, []).append((int(ix_cf[c_v]), ri_v))
            cf_cos_L = np.zeros(n_data, dtype=np.float64)
            cf_cos_R = np.zeros(n_data, dtype=np.float64)
            cf_cnt_L = np.zeros(n_data, dtype=np.int32)
            cf_cnt_R = np.zeros(n_data, dtype=np.int32)
            cf_seeded_n = 0
            pil_seeded_n = 0

            def _accum_cf_sym(ds_idx: int, eq_l_v: np.ndarray, eq_r_v: np.ndarray) -> None:
                c_lr = -np.cos(cf_k_vec * (eq_l_v.real * s2_cf))
                c_li = -np.cos(cf_k_vec * (eq_l_v.imag * s2_cf))
                c_rr = -np.cos(cf_k_vec * (eq_r_v.real * s2_cf))
                c_ri = -np.cos(cf_k_vec * (eq_r_v.imag * s2_cf))
                tl_list = cf_tail_by_row.get(ds_idx * 2)
                if tl_list is not None:
                    mlr = np.ones(n_data, dtype=np.int32)
                    mli = np.ones(n_data, dtype=np.int32)
                    for d_i, ri_v in tl_list:
                        if ri_v == 0:
                            c_lr[d_i] = 0.0
                            mlr[d_i] = 0
                        else:
                            c_li[d_i] = 0.0
                            mli[d_i] = 0
                    cf_cos_L[:] += c_lr + c_li
                    cf_cnt_L[:] += mlr + mli
                else:
                    cf_cos_L[:] += c_lr + c_li
                    cf_cnt_L[:] += 2
                tr_list = cf_tail_by_row.get(ds_idx * 2 + 1)
                if tr_list is not None:
                    mrr = np.ones(n_data, dtype=np.int32)
                    mri = np.ones(n_data, dtype=np.int32)
                    for d_i, ri_v in tr_list:
                        if ri_v == 0:
                            c_rr[d_i] = 0.0
                            mrr[d_i] = 0
                        else:
                            c_ri[d_i] = 0.0
                            mri[d_i] = 0
                    cf_cos_R[:] += c_rr + c_ri
                    cf_cnt_R[:] += mrr + mri
                else:
                    cf_cos_R[:] += c_rr + c_ri
                    cf_cnt_R[:] += 2

            y_1 = np.empty((1, int(codec.m_code)), dtype=np.float32) if is_mlc else None
            s2_1 = np.empty((1, int(codec.m_code)), dtype=np.float32) if is_mlc else None
            xhat_1 = np.empty((1, int(codec.m_code)), dtype=np.float32) if is_mlc else None
            crc_1 = np.ones(1, dtype=np.uint8)
            sym_win = np.empty((n_fft + iir_pad + teq_post + 512, 2), dtype=np.float64)
            eq_1 = np.empty((2, n_data), dtype=np.complex128)
            peL_1 = np.empty((1, n_pil), dtype=np.float64)
            peR_1 = np.empty((1, n_pil), dtype=np.float64)
            evL_1 = np.empty(1, dtype=np.float64)
            evR_1 = np.empty(1, dtype=np.float64)
            tau_raw_1 = np.empty(1, dtype=np.float64)
            pt_1 = np.empty(1, dtype=np.float64)
            cL_1 = np.empty(1, dtype=np.complex128)
            cR_1 = np.empty(1, dtype=np.complex128)
            slmL_1 = np.empty(1, dtype=np.int32)
            slmR_1 = np.empty(1, dtype=np.int32)

            # Causal Online DD-CE + Retroactive Early-CW Salvage (pas-mlc, n_syms >= 16):
            # Closes the 2-sym Hadamard / 2x-interp static training gap (+0.5..+2.0 dB) strictly
            # during airtime using 100%-CRC-32-verified symbols with zero extra FFTs (M = W_new @ H_old)!
            dd_enabled = is_mlc and (n_syms >= 16) and (flat_eq_map is not None)
            dd_max_syms = min(n_syms, 64) if dd_enabled else 0
            dd_stage = 0  # 0: waiting >=8 syms, 1: waiting >=20 syms (if n_syms>=32), 2: done & freed
            dd_n_accum = 0
            dd_ce_gain_db = 0.0
            dd_sym_expected = (
                np.bincount(flat_eq_map.ravel() // (4 * n_data), minlength=n_syms).astype(np.int32)
                if dd_enabled and flat_eq_map is not None
                else None
            )
            dd_sym_filled = np.zeros(dd_max_syms, dtype=np.int32) if dd_enabled else None
            dd_sym_used = np.zeros(dd_max_syms, dtype=bool) if dd_enabled else None
            dd_cw_scattered = np.zeros(n_cws, dtype=bool) if dd_enabled else None
            dd_xhat: Optional[np.ndarray] = (
                np.zeros((dd_max_syms * 2, n_data), dtype=np.complex64) if dd_enabled else None
            )
            inv_s2 = 1.0 / math.sqrt(2.0)
            if dd_enabled and dd_xhat is not None:
                # Pre-fill deterministic unused tail_vals into dd_xhat (tail dims are permuted across
                # all symbols; leaving them 0.0 causes -15..-24 dB MSE mismatch on tail carriers!).
                dd_xhat_f32 = dd_xhat.view(np.float32).ravel()
                _alloc_dd = layout["alloc"]
                _perms_dd = layout["perms"]
                _tvals_dd = layout["tail_vals"]
                _max_rows_dd = dd_max_syms * 2
                for _bi_dd, _ix_dd in enumerate(layout["car_idxs"]):
                    _need_dd = n_cws * int(_alloc_dd[_bi_dd])
                    _tp_dd = _perms_dd[_bi_dd][_need_dd:]
                    _tv_dd = _tvals_dd[_bi_dd]
                    if len(_tp_dd) > 0 and len(_tv_dd) == len(_tp_dd):
                        _nc_dd = len(_ix_dd)
                        _tri_dd = _tp_dd & 1
                        _tq_dd = _tp_dd >> 1
                        _tr_dd = _tq_dd // _nc_dd
                        _tc_dd = _tq_dd - _tr_dd * _nc_dd
                        _mt_dd = _tr_dd < _max_rows_dd
                        if np.any(_mt_dd):
                            _ft_dd = (_tr_dd[_mt_dd] * n_data + _ix_dd[_tc_dd[_mt_dd]]) * 2 + _tri_dd[_mt_dd]
                            dd_xhat_f32[_ft_dd] = (_tv_dd[_mt_dd] * inv_s2).astype(np.float32, copy=False)
            dd_cL: Optional[np.ndarray] = np.ones(dd_max_syms, dtype=np.complex128) if dd_enabled else None
            dd_cR: Optional[np.ndarray] = np.ones(dd_max_syms, dtype=np.complex128) if dd_enabled else None
            dd_slmL: Optional[np.ndarray] = np.zeros(dd_max_syms, dtype=np.int32) if dd_enabled else None
            dd_slmR: Optional[np.ndarray] = np.zeros(dd_max_syms, dtype=np.int32) if dd_enabled else None
            dd_tau: Optional[np.ndarray] = np.zeros(dd_max_syms, dtype=np.float64) if dd_enabled else None
            # v2.1.1 Causal Online Tiled Pre-TEQ Volterra NLC (pas-mlc, n_syms >= 32):
            # Stores <=dd_max_syms float32 pre-TEQ symbols (<=4 MB, freed right after Stage 2!), fits
            # 4-term He2..He5 via tiled 1-sym Gram on 12 CRC-verified symbols, strictly gated on >=0.15 dB
            # held-out eq gain on >=8 disjoint CRC-verified symbols (~0.47 ms/sym causal apply).
            nlc_enabled = dd_enabled and (n_syms >= 32)
            nlc_pre_td: Optional[np.ndarray] = (
                np.empty((dd_max_syms, n_fft, 2), dtype=np.float32) if nlc_enabled else None
            )
            nlc_model: Optional[tuple[np.ndarray, np.ndarray, float, float, int]] = None
            nlc_gain_db = 0.0
            WtL_d: Optional[np.ndarray] = None
            WtR_d: Optional[np.ndarray] = None
            dat_bins_nlc = np.ascontiguousarray(pay_bins[data_local], dtype=np.int32)
            dd_a11: Optional[np.ndarray] = np.zeros(n_data, dtype=np.complex128) if dd_enabled else None
            dd_a22: Optional[np.ndarray] = np.zeros(n_data, dtype=np.complex128) if dd_enabled else None
            dd_a12: Optional[np.ndarray] = np.zeros(n_data, dtype=np.complex128) if dd_enabled else None
            dd_bL1: Optional[np.ndarray] = np.zeros(n_data, dtype=np.complex128) if dd_enabled else None
            dd_bL2: Optional[np.ndarray] = np.zeros(n_data, dtype=np.complex128) if dd_enabled else None
            dd_bR1: Optional[np.ndarray] = np.zeros(n_data, dtype=np.complex128) if dd_enabled else None
            dd_bR2: Optional[np.ndarray] = np.zeros(n_data, dtype=np.complex128) if dd_enabled else None
            k_abs_pay = pay_bins.astype(np.float64)
            notched_loc_dd = (
                np.flatnonzero(np.isin(pay_bins, prof.notched_bins)).astype(np.int32)
                if prof.notched_bins
                else np.empty(0, dtype=np.int32)
            )
            dd_missing_loc = notched_loc_dd
            H_LL_d = H_LR_d = H_RL_d = H_RR_d = None
            H_LL_p0 = H_LR_p0 = H_RL_p0 = H_RR_p0 = None

            def _sync_H_d_from_W() -> None:
                nonlocal H_LL_d, H_LR_d, H_RL_d, H_RR_d, H_LL_p0, H_LR_p0, H_RL_p0, H_RR_p0
                assert W00 is not None and W01 is not None and W10 is not None and W11 is not None
                w00d, w01d = W00[data_local], W01[data_local]
                w10d, w11d = W10[data_local], W11[data_local]
                det_w = w00d * w11d - w01d * w10d
                det_w = np.where(np.abs(det_w) < 1e-18, 1e-18 + 0.0j, det_w)
                H_LL_d = w11d / det_w
                H_LR_d = -w01d / det_w
                H_RL_d = -w10d / det_w
                H_RR_d = w00d / det_w
                if H_LL_p0 is None:
                    w00p, w01p = W00[pilot_local], W01[pilot_local]
                    w10p, w11p = W10[pilot_local], W11[pilot_local]
                    det_wp = w00p * w11p - w01p * w10p
                    det_wp = np.where(np.abs(det_wp) < 1e-18, 1e-18 + 0.0j, det_wp)
                    H_LL_p0 = w11p / det_wp
                    H_LR_p0 = -w01p / det_wp
                    H_RL_p0 = -w10p / det_wp
                    H_RR_p0 = w00p / det_wp

            def _dd_scatter_cw(ci_sc: int, xh_arr: np.ndarray) -> None:
                if (not dd_enabled) or dd_xhat is None or dd_sym_filled is None or dd_cw_scattered is None:
                    return
                if dd_cw_scattered[ci_sc]:
                    return
                assert flat_eq_map is not None
                em_sl = flat_eq_map[ci_sc] if flat_eq_map.ndim == 2 else flat_eq_map[ci_sc * int(codec.m_code) : (ci_sc + 1) * int(codec.m_code)]
                lim_d = dd_max_syms * 4 * n_data
                m_in = em_sl < lim_d
                if np.any(m_in):
                    em_in = em_sl[m_in]
                    dd_xhat.view(np.float32).ravel()[em_in] = (xh_arr[0][m_in] * inv_s2).astype(np.float32, copy=False)
                    np.add.at(dd_sym_filled, em_in // (4 * n_data), 1)
                dd_cw_scattered[ci_sc] = True

            def _dd_accum_ready_syms(ds_cur: int) -> None:
                nonlocal dd_n_accum
                if (
                    (not dd_enabled)
                    or dd_stage >= 2
                    or dd_xhat is None
                    or dd_sym_filled is None
                    or dd_sym_expected is None
                    or dd_sym_used is None
                    or dd_cL is None
                    or dd_cR is None
                    or dd_slmL is None
                    or dd_slmR is None
                    or dd_a11 is None
                    or dd_a22 is None
                    or dd_a12 is None
                    or dd_bL1 is None
                    or dd_bL2 is None
                    or dd_bR1 is None
                    or dd_bR2 is None
                    or H_LL_d is None
                    or H_LR_d is None
                    or H_RL_d is None
                    or H_RR_d is None
                ):
                    return
                s_hi = min(ds_cur + 1, dd_max_syms)
                for s_i in range(s_hi):
                    if dd_sym_used[s_i]:
                        continue
                    exp_i = int(dd_sym_expected[s_i])
                    if exp_i < 2 * n_data or int(dd_sym_filled[s_i]) < exp_i:
                        continue
                    if evm_L_arr[s_i] >= 0.05 or evm_R_arr[s_i] >= 0.05:
                        continue
                    cL_s = dd_cL[s_i]
                    cR_s = dd_cR[s_i]
                    aL_s = max(abs(cL_s), 1e-6)
                    aR_s = max(abs(cR_s), 1e-6)
                    mL_s = slm_masks[int(dd_slmL[s_i])] if (slm_masks is not None and int(dd_slmL[s_i]) > 0) else 1.0
                    mR_s = slm_masks[int(dd_slmR[s_i])] if (slm_masks is not None and int(dd_slmR[s_i]) > 0) else 1.0
                    uL = eq_data[s_i * 2] * mL_s * cL_s
                    uR = eq_data[s_i * 2 + 1] * mR_s * cR_s
                    yL_rot = H_LL_d * uL + H_LR_d * uR
                    yR_rot = H_RL_d * uL + H_RR_d * uR
                    xL = dd_xhat[s_i * 2].astype(np.complex128) * mL_s * aL_s
                    xR = dd_xhat[s_i * 2 + 1].astype(np.complex128) * mR_s * aR_s
                    yL = yL_rot / (cL_s / aL_s)
                    yR = yR_rot / (cR_s / aR_s)
                    w_d = 1.0 / max(0.5 * (float(evm_L_arr[s_i]) + float(evm_R_arr[s_i])), 1e-7)
                    dd_a11[:] += w_d * (np.abs(xL) ** 2)
                    dd_a22[:] += w_d * (np.abs(xR) ** 2)
                    dd_a12[:] += w_d * (xL * np.conj(xR))
                    dd_bL1[:] += w_d * (yL * np.conj(xL))
                    dd_bL2[:] += w_d * (yL * np.conj(xR))
                    dd_bR1[:] += w_d * (yR * np.conj(xL))
                    dd_bR2[:] += w_d * (yR * np.conj(xR))
                    dd_sym_used[s_i] = True
                    dd_n_accum += 1

            def _dd_try_refresh(ds_cur: int) -> None:
                nonlocal dd_stage, dd_ce_gain_db, dd_xhat, dd_cL, dd_cR, dd_slmL, dd_slmR, dd_tau
                nonlocal dd_a11, dd_a22, dd_a12, dd_bL1, dd_bL2, dd_bR1, dd_bR2
                nonlocal nlc_pre_td, nlc_model, nlc_gain_db
                nonlocal W00, W01, W10, W11, w_pL, w_pR, H_pow_Ld, H_pow_Rd, xtalk_db
                nonlocal cw_ok, iter_sum, chase1_salvaged, rs_s2_fixes_tot
                if (
                    (not dd_enabled)
                    or dd_stage >= 2
                    or dd_xhat is None
                    or dd_sym_used is None
                    or dd_cL is None
                    or dd_cR is None
                    or dd_slmL is None
                    or dd_slmR is None
                    or dd_a11 is None
                    or dd_a22 is None
                    or dd_a12 is None
                    or dd_bL1 is None
                    or dd_bL2 is None
                    or dd_bR1 is None
                    or dd_bR2 is None
                    or H_LL_d is None
                    or H_LR_d is None
                    or H_RL_d is None
                    or H_RR_d is None
                ):
                    return
                need_thr = 8 if dd_stage == 0 else 20
                if dd_n_accum < need_thr:
                    return
                if dd_stage == 1 and n_syms < 32:
                    dd_stage = 2
                    dd_xhat = dd_cL = dd_cR = dd_slmL = dd_slmR = dd_tau = None
                    nlc_pre_td = None
                    dd_a11 = dd_a22 = dd_a12 = dd_bL1 = dd_bL2 = dd_bR1 = dd_bR2 = None
                    return

                a21 = np.conj(dd_a12)
                det_a = dd_a11 * dd_a22 - dd_a12 * a21 + 1e-18
                H_LL_f = np.zeros(n_bins, dtype=np.complex128)
                H_LR_f = np.zeros(n_bins, dtype=np.complex128)
                H_RL_f = np.zeros(n_bins, dtype=np.complex128)
                H_RR_f = np.zeros(n_bins, dtype=np.complex128)
                H_LL_f[data_local] = (dd_a22 * dd_bL1 - a21 * dd_bL2) / det_a
                H_LR_f[data_local] = (-dd_a12 * dd_bL1 + dd_a11 * dd_bL2) / det_a
                H_RL_f[data_local] = (dd_a22 * dd_bR1 - a21 * dd_bR2) / det_a
                H_RR_f[data_local] = (-dd_a12 * dd_bR1 + dd_a11 * dd_bR2) / det_a
                # Populate pilot bins from exact training H before SavGol (avoids 7.6% edge-clamp bias at bin 0!)
                assert H_LL_p0 is not None and H_LR_p0 is not None and H_RL_p0 is not None and H_RR_p0 is not None
                H_LL_f[pilot_local] = H_LL_p0
                H_LR_f[pilot_local] = H_LR_p0
                H_RL_f[pilot_local] = H_RL_p0
                H_RR_f[pilot_local] = H_RR_p0

                # Always keep SavGol smoothing during causal DD-CE (at n_acc=8..20, unsmoothed LS
                # overfits 1/20 noise per bin; SavGol win=17/9 gives ~110 effective symbols with zero bias!).
                sg_dd = 17 if n_fft >= 4096 * RATE_MULT else 9
                H_LL_f = _smooth_channel_savgol(H_LL_f, k_abs_pay, win=sg_dd, notched_local=dd_missing_loc)
                H_LR_f = _smooth_channel_savgol(H_LR_f, k_abs_pay, win=sg_dd, notched_local=dd_missing_loc)
                H_RL_f = _smooth_channel_savgol(H_RL_f, k_abs_pay, win=sg_dd, notched_local=dd_missing_loc)
                H_RR_f = _smooth_channel_savgol(H_RR_f, k_abs_pay, win=sg_dd, notched_local=dd_missing_loc)

                det_n = H_LL_f * H_RR_f - H_LR_f * H_RL_f
                det_n = np.where(np.abs(det_n) < 1e-12, 1e-12 + 0.0j, det_n)
                W00_n = np.ascontiguousarray(H_RR_f / det_n, dtype=np.complex128)
                W01_n = np.ascontiguousarray(-H_LR_f / det_n, dtype=np.complex128)
                W10_n = np.ascontiguousarray(-H_RL_f / det_n, dtype=np.complex128)
                W11_n = np.ascontiguousarray(H_LL_f / det_n, dtype=np.complex128)
                # Keep pilot bins pinned to calibrated training W so pilot EVM / timing / CPE never drift!
                assert W00 is not None and W01 is not None and W10 is not None and W11 is not None
                W00_n[pilot_local] = W00[pilot_local]
                W01_n[pilot_local] = W01[pilot_local]
                W10_n[pilot_local] = W10[pilot_local]
                W11_n[pilot_local] = W11[pilot_local]

                # Exact 2x2 basis-change matrix M = W_new[data_local] @ H_old_d (zero FFTs!)
                w00nd, w01nd = W00_n[data_local], W01_n[data_local]
                w10nd, w11nd = W10_n[data_local], W11_n[data_local]
                M00 = w00nd * H_LL_d + w01nd * H_RL_d
                M01 = w00nd * H_LR_d + w01nd * H_RR_d
                M10 = w10nd * H_LL_d + w11nd * H_RL_d
                M11 = w10nd * H_LR_d + w11nd * H_RR_d

                # Self-check guard on strictly CRC-32-verified symbols: accept ONLY if MSE drops!
                used_ix = np.flatnonzero(dd_sym_used[: min(ds_cur + 1, dd_max_syms)])
                mse_old = 0.0
                mse_new = 0.0
                for s_u in used_ix.tolist():
                    cL_s = dd_cL[s_u]
                    cR_s = dd_cR[s_u]
                    mL_s = slm_masks[int(dd_slmL[s_u])] if (slm_masks is not None and int(dd_slmL[s_u]) > 0) else 1.0
                    mR_s = slm_masks[int(dd_slmR[s_u])] if (slm_masks is not None and int(dd_slmR[s_u]) > 0) else 1.0
                    eL_o = eq_data[s_u * 2]
                    eR_o = eq_data[s_u * 2 + 1]
                    uL_s = eL_o * mL_s * cL_s
                    uR_s = eR_o * mR_s * cR_s
                    eL_n = ((M00 * uL_s + M01 * uR_s) / cL_s) * np.conj(mL_s)
                    eR_n = ((M10 * uL_s + M11 * uR_s) / cR_s) * np.conj(mR_s)
                    xL_u = dd_xhat[s_u * 2].astype(np.complex128)
                    xR_u = dd_xhat[s_u * 2 + 1].astype(np.complex128)
                    mse_old += float(np.mean(np.abs(eL_o - xL_u) ** 2) + np.mean(np.abs(eR_o - xR_u) ** 2))
                    mse_new += float(np.mean(np.abs(eL_n - xL_u) ** 2) + np.mean(np.abs(eR_n - xR_u) ** 2))

                if mse_new > 0.0 and mse_new < mse_old:
                    gain_step = float(10.0 * math.log10((mse_old + 1e-18) / (mse_new + 1e-18)))
                    dd_ce_gain_db = round(dd_ce_gain_db + gain_step, 2)
                    # Re-equalize all arrived symbols 0..min(ds_cur, dd_max_syms-1) in-place (zero FFTs!)
                    s_lim_re = min(ds_cur + 1, dd_max_syms)
                    for s_r in range(s_lim_re):
                        cL_s = dd_cL[s_r]
                        cR_s = dd_cR[s_r]
                        mL_s = slm_masks[int(dd_slmL[s_r])] if (slm_masks is not None and int(dd_slmL[s_r]) > 0) else 1.0
                        mR_s = slm_masks[int(dd_slmR[s_r])] if (slm_masks is not None and int(dd_slmR[s_r]) > 0) else 1.0
                        uL_s = eq_data[s_r * 2] * mL_s * cL_s
                        uR_s = eq_data[s_r * 2 + 1] * mR_s * cR_s
                        eq_data[s_r * 2] = ((M00 * uL_s + M01 * uR_s) / cL_s) * np.conj(mL_s)
                        eq_data[s_r * 2 + 1] = ((M10 * uL_s + M11 * uR_s) / cR_s) * np.conj(mR_s)
                    W00, W01, W10, W11 = W00_n, W01_n, W10_n, W11_n
                    _sync_H_d_from_W()
                    H_pow_L_n = 1.0 / (np.abs(W00) ** 2 + np.abs(W01) ** 2 + 1e-18)
                    H_pow_R_n = 1.0 / (np.abs(W10) ** 2 + np.abs(W11) ** 2 + 1e-18)
                    w_pL = np.ascontiguousarray(H_pow_L_n[pilot_local], dtype=np.float64)
                    w_pR = np.ascontiguousarray(H_pow_R_n[pilot_local], dtype=np.float64)
                    H_pow_Ld = H_pow_L_n[data_local]
                    H_pow_Rd = H_pow_R_n[data_local]
                    sig_p_dd = float(np.mean(np.abs(H_LL_f) ** 2) + np.mean(np.abs(H_RR_f) ** 2) + 1e-18)
                    xt_p_dd = float(np.mean(np.abs(H_LR_f) ** 2) + np.mean(np.abs(H_RL_f) ** 2) + 1e-18)
                    xtalk_db = round(float(10.0 * math.log10(xt_p_dd / sig_p_dd)), 2)

                    # Re-calibrate CF floor from the freshly re-equalized early symbols (keep pil_sum
                    # unscaled since W_n[pilot_local] stays pinned to training W!)
                    if cf_band_ixs:
                        cf_cos_L[:] = 0.0
                        cf_cos_R[:] = 0.0
                        cf_cnt_L[:] = 0
                        cf_cnt_R[:] = 0
                        for s_r in range(s_lim_re):
                            if evm_L_arr[s_r] < 0.05 and evm_R_arr[s_r] < 0.05:
                                _accum_cf_sym(s_r, eq_data[s_r * 2], eq_data[s_r * 2 + 1])
                    if pil_cnt_clean >= 2:
                        sm_L_n = np.maximum((pil_sum_L / float(pil_cnt_clean)) * dof_corr, 1e-8)
                        sm_R_n = np.maximum((pil_sum_R / float(pil_cnt_clean)) * dof_corr, 1e-8)
                        med_L_n = float(np.median(sm_L_n[1:])) if n_pil >= 3 else float(np.median(sm_L_n))
                        med_R_n = float(np.median(sm_R_n[1:])) if n_pil >= 3 else float(np.median(sm_R_n))
                        w_eb_n = float(pil_cnt_clean) / (float(pil_cnt_clean) + 12.0)
                        sm_L_n = np.clip(w_eb_n * sm_L_n + (1.0 - w_eb_n) * med_L_n, 0.70 * med_L_n, 2.20 * med_L_n)
                        sm_R_n = np.clip(w_eb_n * sm_R_n + (1.0 - w_eb_n) * med_R_n, 0.70 * med_R_n, 2.20 * med_R_n)
                        base_L_n = np.maximum(np.exp(np.interp(log_k_data, log_k_pil, np.log(sm_L_n))), 1e-8)
                        base_R_n = np.maximum(np.exp(np.interp(log_k_data, log_k_pil, np.log(sm_R_n))), 1e-8)
                        if cf_band_ixs and int(cf_cnt_L[0]) >= 6:
                            for ix_cf in cf_band_ixs:
                                n_c_cf = len(ix_cf)
                                cL_n = cf_cnt_L[ix_cf]
                                cR_n = cf_cnt_R[ix_cf]
                                cvL_raw = np.where(cL_n > 0, cf_cos_L[ix_cf] / np.maximum(cL_n, 1), 1.0)
                                cvR_raw = np.where(cR_n > 0, cf_cos_R[ix_cf] / np.maximum(cR_n, 1), 1.0)
                                if n_c_cf >= 5:
                                    cvL = np.convolve(np.pad(cvL_raw, 2, mode="edge"), kern5_cf, mode="valid")[:n_c_cf]
                                    cvR = np.convolve(np.pad(cvR_raw, 2, mode="edge"), kern5_cf, mode="valid")[:n_c_cf]
                                else:
                                    cvL, cvR = cvL_raw, cvR_raw
                                cf_L = -cf_c_vec[ix_cf] * np.log(np.clip(cvL, 0.10, 0.999999))
                                cf_R = -cf_c_vec[ix_cf] * np.log(np.clip(cvR, 0.10, 0.999999))
                                if is_mlc2:
                                    pL = h_spur_data_mask[0, ix_cf] if h_spur_data_mask is not None else None
                                    pR = h_spur_data_mask[1, ix_cf] if h_spur_data_mask is not None else None
                                    cf_L, spL = _apply_mlc2_cf_outlier_erasure(cvL_raw, cvL, cL_n, cf_c_vec[ix_cf], cf_L, prior_spur=pL)
                                    cf_R, spR = _apply_mlc2_cf_outlier_erasure(cvR_raw, cvR, cR_n, cf_c_vec[ix_cf], cf_R, prior_spur=pR)
                                    if s2_erased_bin_mask is not None:
                                        if np.any(spL): s2_erased_bin_mask[0, ix_cf[spL]] = True
                                        if np.any(spR): s2_erased_bin_mask[1, ix_cf[spR]] = True
                                base_L_n[ix_cf] = np.maximum(base_L_n[ix_cf], cf_L / 1.05)
                                base_R_n[ix_cf] = np.maximum(base_R_n[ix_cf], cf_R / 1.05)
                        for s_r in range(s_lim_re):
                            _rLs = float(np.median((pil_e2_L[s_r] * dof_corr) / (sm_L_n + 1e-12)))
                            _rRs = float(np.median((pil_e2_R[s_r] * dof_corr) / (sm_R_n + 1e-12)))
                            nvar_arr[s_r * 2] = base_L_n * (_rLs if _rLs > 2.2 else 1.0)
                            nvar_arr[s_r * 2 + 1] = base_R_n * (_rRs if _rRs > 2.2 else 1.0)

                    # Retroactively salvage ONLY failed early CWs (<= ds_cur) during airtime!
                    assert flat_eq_map is not None and flat_nv_map is not None
                    assert y_1 is not None and s2_1 is not None and bits_packed is not None and prbs_all is not None
                    want_xh_salv = (dd_stage == 0 and n_syms >= 32 and xhat_1 is not None)
                    for s_e in range(s_lim_re):
                        for ci_e in sym_to_cws[s_e]:
                            if not erased_cw[ci_e]:
                                continue
                            if int(lib.vdsp_gather_pas_cws_f32(
                                dp(eq_data), dp(nvar_arr),
                                ctypes.c_int64(eq_data.size * 2), ctypes.c_int64(nvar_arr.size),
                                i32p(flat_eq_map), i32p(flat_nv_map),
                                ctypes.c_int32(ci_e), ctypes.c_int32(1), ctypes.c_int32(int(codec.m_code)),
                                ctypes.c_double(1.05), fp(y_1), fp(s2_1),
                            )) != 0:
                                continue
                            rs_s2_1[0] = 0
                            s2_er_1[0] = 0
                            _, _, s0_e, s1_e, ee_e, _, co_e, ch1_e, ch1_b_e, _ = codec.decode_cws_packed_batch_diag(
                                y_1, s2_1,
                                max_iter_l0=100, damp_l0=0.90,
                                max_iter_l1=80, damp_l1=0.85,
                                crc_mode=1, crc_check_mask=crc_1,
                                prbs_masks_all=prbs_all[ci_e : ci_e + 1],
                                n_threads=1, need_xhat=want_xh_salv,
                                info_bytes_out=bits_packed[ci_e : ci_e + 1],
                                x_hat_out=(xhat_1 if want_xh_salv else None),
                                rs_s2_fixes_out=rs_s2_1,
                                s2_erased_syms_out=s2_er_1,
                            )
                            st0_ev = int(s0_e[0])
                            st1_ev = int(s1_e[0])
                            ee_ev = int(ee_e[0])
                            co_ev = int(co_e[0])
                            ch1_ev = int(ch1_e[0])
                            rs2_ev = int(rs_s2_1[0])
                            s2_erased_syms_cw[ci_e] = int(s2_er_1[0])
                            if st0_ev > 0 and st1_ev > 0 and ee_ev == 0 and co_ev == 1:
                                st_tot_e = st0_ev + st1_ev
                                cw_ok += 1
                                iter_sum += st_tot_e
                                rs_s2_fixes_tot += rs2_ev
                                erased_cw[ci_e] = False
                                salv_b_e: tuple[int, ...] = ()
                                if ch1_ev > 0:
                                    chase1_salvaged += 1
                                    s_le: list[int] = []
                                    for b_r in (int(ch1_b_e[0, 0]), int(ch1_b_e[0, 1])):
                                        if chase1_band_hist is not None and 0 <= b_r < len(chase1_band_hist):
                                            chase1_band_hist[b_r] += 1
                                            s_le.append(b_r)
                                    salv_b_e = tuple(s_le)
                                b_ro_e = bits_packed[ci_e].view()
                                b_ro_e.setflags(write=False)
                                crc_frozen[ci_e] = (b_ro_e, st_tot_e, None, 0.0, True, ch1_ev, salv_b_e, rs2_ev)
                                if want_xh_salv and xhat_1 is not None:
                                    _dd_scatter_cw(ci_e, xhat_1)

                dd_stage += 1
                # After DD-CE Stage 2 (n_dd >= 20), fit Causal Online Tiled Pre-TEQ Volterra NLC on
                # 12 CRC-32-verified symbols with strict >=0.15 dB disjoint held-out validation!
                if (
                    dd_stage >= 2
                    and nlc_enabled
                    and nlc_model is None
                    and nlc_pre_td is not None
                    and dd_xhat is not None
                    and dd_tau is not None
                    and WtL_d is not None
                    and WtR_d is not None
                    and W00 is not None
                    and W01 is not None
                    and W10 is not None
                    and W11 is not None
                    and H_LL_d is not None
                    and H_LR_d is not None
                    and H_RL_d is not None
                    and H_RR_d is not None
                ):
                    used_nlc = np.flatnonzero(dd_sym_used[: min(ds_cur + 1, dd_max_syms)])
                    if len(used_nlc) >= 16:
                        n_fit_v = min(12, len(used_nlc) - 4)
                        fit_v = used_nlc[:n_fit_v]
                        val_v = used_nlc[n_fit_v:]
                        W00_d = W00[data_local]
                        W01_d = W01[data_local]
                        W10_d = W10[data_local]
                        W11_d = W11[data_local]
                        nlc_fit = self.spv1.fit_causal_preteq_volterra_tiled(
                            nlc_pre_td, eq_data, dd_xhat, fit_v, val_v,
                            n_fft, dat_bins_nlc, WtL_d, WtR_d,
                            W00_d, W01_d, W10_d, W11_d,
                            H_LL_d, H_LR_d, H_RL_d, H_RR_d,
                            dd_cL, dd_cR, dd_slmL, dd_slmR, dd_tau,
                            slm_masks, min_heldout_gain_db=0.15,
                        )
                        if nlc_fit is not None:
                            thL_v, thR_v, sigL_v, sigR_v, os_v, g_nlc_v = nlc_fit
                            nlc_model = (thL_v, thR_v, sigL_v, sigR_v, os_v)
                            nlc_gain_db = g_nlc_v
                            s_lim_nlc = min(ds_cur + 1, dd_max_syms)
                            for s_n in range(s_lim_nlc):
                                mL_n = slm_masks[int(dd_slmL[s_n])] if (slm_masks is not None and int(dd_slmL[s_n]) > 0) else 1.0
                                mR_n = slm_masks[int(dd_slmR[s_n])] if (slm_masks is not None and int(dd_slmR[s_n]) > 0) else 1.0
                                d_eL, d_eR = self.spv1.apply_causal_preteq_volterra_1sym(
                                    nlc_pre_td[s_n], n_fft, os_v, dat_bins_nlc, WtL_d, WtR_d,
                                    W00_d, W01_d, W10_d, W11_d, thL_v, thR_v, sigL_v, sigR_v,
                                    float(dd_tau[s_n]), complex(dd_cL[s_n]), complex(dd_cR[s_n]), mL_n, mR_n,
                                )
                                eq_data[s_n * 2] -= d_eL
                                eq_data[s_n * 2 + 1] -= d_eR
                            if cf_band_ixs:
                                cf_cos_L[:] = 0.0
                                cf_cos_R[:] = 0.0
                                cf_cnt_L[:] = 0
                                cf_cnt_R[:] = 0
                                for s_n in range(s_lim_nlc):
                                    if evm_L_arr[s_n] < 0.05 and evm_R_arr[s_n] < 0.05:
                                        _accum_cf_sym(s_n, eq_data[s_n * 2], eq_data[s_n * 2 + 1])
                            if pil_cnt_clean >= 2:
                                sm_L_v = np.maximum((pil_sum_L / float(pil_cnt_clean)) * dof_corr, 1e-8)
                                sm_R_v = np.maximum((pil_sum_R / float(pil_cnt_clean)) * dof_corr, 1e-8)
                                med_L_v = float(np.median(sm_L_v[1:])) if n_pil >= 3 else float(np.median(sm_L_v))
                                med_R_v = float(np.median(sm_R_v[1:])) if n_pil >= 3 else float(np.median(sm_R_v))
                                w_eb_v = float(pil_cnt_clean) / (float(pil_cnt_clean) + 12.0)
                                sm_L_v = np.clip(w_eb_v * sm_L_v + (1.0 - w_eb_v) * med_L_v, 0.70 * med_L_v, 2.20 * med_L_v)
                                sm_R_v = np.clip(w_eb_v * sm_R_v + (1.0 - w_eb_v) * med_R_v, 0.70 * med_R_v, 2.20 * med_R_v)
                                base_L_v = np.maximum(np.exp(np.interp(log_k_data, log_k_pil, np.log(sm_L_v))), 1e-8)
                                base_R_v = np.maximum(np.exp(np.interp(log_k_data, log_k_pil, np.log(sm_R_v))), 1e-8)
                                if cf_band_ixs and int(cf_cnt_L[0]) >= 6:
                                    for ix_cf in cf_band_ixs:
                                        n_c_cf = len(ix_cf)
                                        cL_n = cf_cnt_L[ix_cf]
                                        cR_n = cf_cnt_R[ix_cf]
                                        cvL_raw = np.where(cL_n > 0, cf_cos_L[ix_cf] / np.maximum(cL_n, 1), 1.0)
                                        cvR_raw = np.where(cR_n > 0, cf_cos_R[ix_cf] / np.maximum(cR_n, 1), 1.0)
                                        if n_c_cf >= 5:
                                            cvL = np.convolve(np.pad(cvL_raw, 2, mode="edge"), kern5_cf, mode="valid")[:n_c_cf]
                                            cvR = np.convolve(np.pad(cvR_raw, 2, mode="edge"), kern5_cf, mode="valid")[:n_c_cf]
                                        else:
                                            cvL, cvR = cvL_raw, cvR_raw
                                        cf_L = -cf_c_vec[ix_cf] * np.log(np.clip(cvL, 0.10, 0.999999))
                                        cf_R = -cf_c_vec[ix_cf] * np.log(np.clip(cvR, 0.10, 0.999999))
                                        if is_mlc2:
                                            pL = h_spur_data_mask[0, ix_cf] if h_spur_data_mask is not None else None
                                            pR = h_spur_data_mask[1, ix_cf] if h_spur_data_mask is not None else None
                                            cf_L, spL = _apply_mlc2_cf_outlier_erasure(cvL_raw, cvL, cL_n, cf_c_vec[ix_cf], cf_L, prior_spur=pL)
                                            cf_R, spR = _apply_mlc2_cf_outlier_erasure(cvR_raw, cvR, cR_n, cf_c_vec[ix_cf], cf_R, prior_spur=pR)
                                            if s2_erased_bin_mask is not None:
                                                if np.any(spL): s2_erased_bin_mask[0, ix_cf[spL]] = True
                                                if np.any(spR): s2_erased_bin_mask[1, ix_cf[spR]] = True
                                        base_L_v[ix_cf] = np.maximum(base_L_v[ix_cf], cf_L / 1.05)
                                        base_R_v[ix_cf] = np.maximum(base_R_v[ix_cf], cf_R / 1.05)
                                for s_n in range(s_lim_nlc):
                                    _rLs = float(np.median((pil_e2_L[s_n] * dof_corr) / (sm_L_v + 1e-12)))
                                    _rRs = float(np.median((pil_e2_R[s_n] * dof_corr) / (sm_R_v + 1e-12)))
                                    nvar_arr[s_n * 2] = base_L_v * (_rLs if _rLs > 2.2 else 1.0)
                                    nvar_arr[s_n * 2 + 1] = base_R_v * (_rRs if _rRs > 2.2 else 1.0)
                            # Retroactively salvage any remaining failed early CWs after NLC!
                            assert flat_eq_map is not None and flat_nv_map is not None
                            assert y_1 is not None and s2_1 is not None and bits_packed is not None and prbs_all is not None
                            for s_e in range(s_lim_nlc):
                                for ci_e in sym_to_cws[s_e]:
                                    if not erased_cw[ci_e]:
                                        continue
                                    if int(lib.vdsp_gather_pas_cws_f32(
                                        dp(eq_data), dp(nvar_arr),
                                        ctypes.c_int64(eq_data.size * 2), ctypes.c_int64(nvar_arr.size),
                                        i32p(flat_eq_map), i32p(flat_nv_map),
                                        ctypes.c_int32(ci_e), ctypes.c_int32(1), ctypes.c_int32(int(codec.m_code)),
                                        ctypes.c_double(1.05), fp(y_1), fp(s2_1),
                                    )) != 0:
                                        continue
                                    rs_s2_1[0] = 0
                                    s2_er_1[0] = 0
                                    _, _, s0_e, s1_e, ee_e, _, co_e, ch1_e, ch1_b_e, _ = codec.decode_cws_packed_batch_diag(
                                        y_1, s2_1,
                                        max_iter_l0=100, damp_l0=0.90,
                                        max_iter_l1=80, damp_l1=0.85,
                                        crc_mode=1, crc_check_mask=crc_1,
                                        prbs_masks_all=prbs_all[ci_e : ci_e + 1],
                                        n_threads=1, need_xhat=False,
                                        info_bytes_out=bits_packed[ci_e : ci_e + 1],
                                        rs_s2_fixes_out=rs_s2_1,
                                        s2_erased_syms_out=s2_er_1,
                                    )
                                    s2_erased_syms_cw[ci_e] = int(s2_er_1[0])
                                    if int(s0_e[0]) > 0 and int(s1_e[0]) > 0 and int(ee_e[0]) == 0 and int(co_e[0]) == 1:
                                        st_tot_e = int(s0_e[0]) + int(s1_e[0])
                                        rs2_ev = int(rs_s2_1[0])
                                        cw_ok += 1
                                        iter_sum += st_tot_e
                                        rs_s2_fixes_tot += rs2_ev
                                        erased_cw[ci_e] = False
                                        ch1_ev = int(ch1_e[0])
                                        salv_b_e: tuple[int, ...] = ()
                                        if ch1_ev > 0:
                                            chase1_salvaged += 1
                                            s_le: list[int] = []
                                            for b_r in (int(ch1_b_e[0, 0]), int(ch1_b_e[0, 1])):
                                                if chase1_band_hist is not None and 0 <= b_r < len(chase1_band_hist):
                                                    chase1_band_hist[b_r] += 1
                                                    s_le.append(b_r)
                                            salv_b_e = tuple(s_le)
                                        b_ro_e = bits_packed[ci_e].view()
                                        b_ro_e.setflags(write=False)
                                        crc_frozen[ci_e] = (b_ro_e, st_tot_e, None, 0.0, True, ch1_ev, salv_b_e, rs2_ev)
                if dd_stage >= 2 or (dd_stage == 1 and n_syms < 32):
                    dd_stage = 2
                    dd_xhat = dd_cL = dd_cR = dd_slmL = dd_slmR = dd_tau = None
                    nlc_pre_td = None
                    dd_a11 = dd_a22 = dd_a12 = dd_bL1 = dd_bL2 = dd_bR1 = dd_bR2 = None

            next_sym = 0
            eos_reached = False
            while next_sym < n_syms and not self._stop_event.is_set():
                wr_now = self.ring.wr_pos
                if not eos_reached:
                    if (wr_now >= pil_body_end) or (self._eos_event.is_set() and wr_now >= self._eos_wr_pos):
                        eos_reached = True
                        t_eos = self._last_push_time if self._last_push_time > 0.0 else time.perf_counter()

                # Zero-copy ring drain -> CausalPilotTracker + float32 rescue archive
                feed_lim = min(wr_now, pil_body_end)
                if feed_lim > int(pil_cur.value):
                    avail = feed_lim - int(pil_cur.value)
                    while avail > 0:
                        take = min(avail, 4096 * RATE_MULT)
                        em_c = ctypes.c_int64(0)
                        got = int(lib.stream_rx_ingest_from_ring(
                            ring_ptr, pt._ptr, ctypes.byref(pil_cur), ctypes.c_size_t(take),
                            dp(tau_chunk), ctypes.c_size_t(len(tau_chunk)), ctypes.byref(em_c),
                            fp(capture_f32), ctypes.c_size_t(burst_base_abs), ctypes.c_size_t(burst_cap_len),
                        ))
                        if got <= 0:
                            break
                        if em_c.value > 0:
                            need_t = tau_len + int(em_c.value)
                            if need_t > len(tau_buf):
                                new_tb = np.empty(max(need_t + 4096, len(tau_buf) * 2), dtype=np.float64)
                                new_tb[:tau_len] = tau_buf[:tau_len]
                                tau_buf = new_tb
                            tau_buf[tau_len : tau_len + int(em_c.value)] = tau_chunk[: int(em_c.value)]
                            tau_len += int(em_c.value)
                        avail -= got

                if eos_reached and not pil_flushed:
                    em_f = int(lib.pilot_tracker_flush(pt._ptr, dp(tau_chunk), ctypes.c_size_t(len(tau_chunk))))
                    if em_f > 0:
                        need_t = tau_len + em_f
                        if need_t > len(tau_buf):
                            new_tb = np.empty(max(need_t + 4096, len(tau_buf) * 2), dtype=np.float64)
                            new_tb[:tau_len] = tau_buf[:tau_len]
                            tau_buf = new_tb
                        tau_buf[tau_len : tau_len + em_f] = tau_chunk[:em_f]
                        tau_len += em_f
                    pil_flushed = True

                eppm_c = ctypes.c_double(0.0)
                lib.pilot_tracker_get_stats(pt._ptr, c_dp(), ctypes.byref(eppm_c), c_dp(), c_i32p(), ctypes.POINTER(ctypes.c_uint64)(), c_i64p())
                slope_cur = float(eppm_c.value) * 1e-6

                if (not has_tau_anchor) and (tau_len >= 1200 or (pil_flushed and tau_len >= 1)):
                    # Anchor on settled post-mirror-startup interior sample (t >= 1200 -> < 0.2 ns error even at +-100 ppm!)
                    ref_a = min(tau_len - 1, 1200 * RATE_MULT)
                    tau_anchor_val = tau_buf[ref_a] + slope_cur * float(pre_p - (s_p0 + ref_a))
                    has_tau_anchor = True
                if not has_tau_anchor:
                    if pil_flushed:
                        break
                    time.sleep(0.0002)
                    continue

                # Causal startup calibration (training + first <=4 data symbols)
                if not cal_locked:
                    n_probe = min(2 if (n_fft >= 8192 * RATE_MULT and self.ring.cap_frames < 131072) else 4, n_syms)
                    tr_anchor_rel = tr1024_rel if reuse_2x else dmt_tr_start_rel
                    cal_rel_lo = max(0, pre_p + tr_anchor_rel - iir_pad - 64 * RATE_MULT)
                    cal_rel_hi = pre_p + pay_start_rel + n_probe * n_sym_pay + 128 * RATE_MULT
                    need_tau_cal = (cal_rel_hi - s_p0) + 128 * RATE_MULT
                    need_raw_cal = burst_base_abs + cal_rel_hi + 256 * RATE_MULT
                    if (wr_now >= need_raw_cal and tau_len >= need_tau_cal) or pil_flushed:
                        raw_lo = max(self.ring.rd_pos, burst_base_abs + cal_rel_lo - 96 * RATE_MULT)
                        raw_hi = min(wr_now, need_raw_cal)
                        cal_raw = self.ring.read_abs_window(raw_lo, raw_hi - raw_lo)
                        if cal_raw is None or len(cal_raw) < n_fft:
                            if pil_flushed:
                                break
                            time.sleep(0.0002)
                            continue
                        # Free training frames from ring immediately after copying cal_raw (keep payload symbol 0!)
                        rd_pay_safe = min(int(pil_cur.value), burst_base_abs + pre_p + pay_start_rel - iir_pad - 512 * RATE_MULT)
                        if rd_pay_safe > 512 * RATE_MULT:
                            self.ring.advance_to(rd_pay_safe - 512 * RATE_MULT)
                        rel_g = np.arange(cal_rel_lo, cal_rel_hi, dtype=np.float64)
                        d1 = _get_d_vec(rel_g, slope_cur)
                        d2 = _get_d_vec(rel_g + d1, slope_cur)
                        tq_loc = np.clip(float(burst_base_abs) + rel_g + d2 - float(raw_lo), 0.0, float(len(cal_raw) - 2))
                        cal_w = self.spv1.kaiser_sinc_warp_stereo_f64(
                            cal_raw, tq_loc, n_taps=96, n_phases=256, beta=10.0, n_threads=4
                        )
                        if not reuse_2x:
                            F_t0 = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
                            F_t0[pay_bins] = _train_freq_vector(pay_bins, n_fft=n_fft)
                            t0_u = np.fft.irfft(F_t0, n=n_fft)
                            t0_ref = np.concatenate([t0_u[-n_cp:], t0_u])
                            tr_in_cal = (pre_p + dmt_tr_start_rel) - cal_rel_lo
                            rad_t = 48 * RATE_MULT
                            s_lo_c = max(0, tr_in_cal - rad_t)
                            s_hi_c = min(len(cal_w), tr_in_cal + n_sym_pay + rad_t)
                            if s_hi_c - s_lo_c >= n_sym_pay + 2:
                                c_tot = (
                                    np.abs(signal.correlate(cal_w[s_lo_c:s_hi_c, 0], t0_ref, mode="valid"))
                                    + np.abs(signal.correlate(cal_w[s_lo_c:s_hi_c, 1], t0_ref, mode="valid"))
                                )
                                pk_i = int(np.argmax(c_tot))
                                if float(c_tot[pk_i]) > 6.0 * (float(np.median(c_tot)) + 1e-12):
                                    dmt_tr_delta = (s_lo_c + pk_i) - tr_in_cal
                            (
                                use_iir, b_iir, a_iir, wL_teq, wR_teq, pb,
                                W00, W01, W10, W11, H_pow_L, H_pow_R,
                                teq_gain_db, xtalk_db, seed_L, seed_R, seed_cnt, seed_eqL, seed_eqR,
                            ) = _fit_causal_iir_teq_mimo(
                                lib, cal_w, float(tr_in_cal + dmt_tr_delta),
                                float(tr_in_cal + dmt_tr_delta + dmt_tr * n_sym_pay),
                                prof, n_cp, n_probe,
                                pL_ref_all[:n_probe], pR_ref_all[:n_probe], slm_W8, slm_masks,
                                use_1024_reuse=False, disable_iir_teq=self._disable_causal_teq,
                                spur_mask_out=h_spur_data_mask,
                            )
                            if s2_erased_bin_mask is not None and h_spur_data_mask is not None:
                                s2_erased_bin_mask |= h_spur_data_mask
                        else:
                            # Fine +-48 sample integer alignment on warped tr1024[0] removes +-100 ppm Range-Doppler
                            # chirp bias (exact match to batch _decode_dmt_payload:5365)!
                            tr_bins_al = np.arange(prof.bin_lo // 2, prof.bin_hi // 2 + 1, dtype=np.int32)
                            F_t0 = np.zeros(N_FFT // 2 + 1, dtype=np.complex128)
                            F_t0[tr_bins_al] = _train_freq_vector(tr_bins_al, n_fft=N_FFT)
                            t0_u = np.fft.irfft(F_t0, n=N_FFT)
                            t0_ref = np.concatenate([t0_u[-n_cp:], t0_u])
                            tr_sym_1 = N_FFT + n_cp
                            tr_in_cal_i = (pre_p + tr1024_rel) - cal_rel_lo
                            rad_t = 48 * RATE_MULT
                            s_lo_c = max(0, tr_in_cal_i - rad_t)
                            s_hi_c = min(len(cal_w), tr_in_cal_i + tr_sym_1 + rad_t)
                            if s_hi_c - s_lo_c >= tr_sym_1 + 2:
                                c_tot = (
                                    np.abs(signal.correlate(cal_w[s_lo_c:s_hi_c, 0], t0_ref, mode="valid"))
                                    + np.abs(signal.correlate(cal_w[s_lo_c:s_hi_c, 1], t0_ref, mode="valid"))
                                )
                                pk_i = int(np.argmax(c_tot))
                                if float(c_tot[pk_i]) > 6.0 * (float(np.median(c_tot)) + 1e-12):
                                    dmt_tr_delta = (s_lo_c + pk_i) - tr_in_cal_i
                            tr_in_cal = float(tr_in_cal_i + dmt_tr_delta)
                            pay_in_cal = float((pre_p + pay_start_rel) - cal_rel_lo + dmt_tr_delta)
                            (
                                use_iir, b_iir, a_iir, wL_teq, wR_teq, pb,
                                W00, W01, W10, W11, H_pow_L, H_pow_R,
                                teq_gain_db, xtalk_db, seed_L, seed_R, seed_cnt, seed_eqL, seed_eqR,
                            ) = _fit_causal_iir_teq_mimo(
                                lib, cal_w, 0.0, pay_in_cal,
                                prof, n_cp, n_probe,
                                pL_ref_all[:n_probe], pR_ref_all[:n_probe], slm_W8, slm_masks,
                                use_1024_reuse=True, tr1024_pos=tr_in_cal,
                                disable_iir_teq=self._disable_causal_teq,
                            )
                        w_pL = np.ascontiguousarray(H_pow_L[pilot_local], dtype=np.float64)
                        w_pR = np.ascontiguousarray(H_pow_R[pilot_local], dtype=np.float64)
                        H_pow_Ld = H_pow_L[data_local]
                        H_pow_Rd = H_pow_R[data_local]
                        if dd_enabled:
                            _sync_H_d_from_W()
                        if nlc_enabled:
                            scale_k_nlc = 2.0 * math.pi / float(n_fft)
                            H_iir_nlc = np.ones(n_bins, dtype=np.complex128)
                            if use_iir:
                                z_inv_nlc = np.exp(-1j * scale_k_nlc * k_abs_pay)
                                H_iir_nlc = (float(b_iir[0]) + float(b_iir[1]) * z_inv_nlc) / (float(a_iir[0]) + float(a_iir[1]) * z_inv_nlc)
                            c_mid_nlc = (len(wL_teq) // 2) if wL_teq is not None else ((len(wR_teq) // 2) if wR_teq is not None else 0)
                            ph_teq_nlc = np.exp(1j * scale_k_nlc * float(c_mid_nlc) * k_abs_pay)
                            WtL_d = np.ascontiguousarray(
                                ((np.fft.rfft(wL_teq, n=n_fft)[pay_bins] * ph_teq_nlc if wL_teq is not None else np.ones(n_bins, dtype=np.complex128)) * H_iir_nlc)[data_local],
                                dtype=np.complex128,
                            )
                            WtR_d = np.ascontiguousarray(
                                ((np.fft.rfft(wR_teq, n=n_fft)[pay_bins] * ph_teq_nlc if wR_teq is not None else np.ones(n_bins, dtype=np.complex128)) * H_iir_nlc)[data_local],
                                dtype=np.complex128,
                            )
                        if seed_cnt > 0:
                            pil_sum_L[:] = seed_L
                            pil_sum_R[:] = seed_R
                            pil_cnt_clean = seed_cnt
                            if seed_cnt == n_probe:
                                pil_seeded_n = n_probe
                            if cf_band_ixs and len(seed_eqL) == n_probe:
                                for j_s in range(n_probe):
                                    _accum_cf_sym(j_s, seed_eqL[j_s], seed_eqR[j_s])
                                cf_seeded_n = n_probe
                        cal_locked = True
                    else:
                        time.sleep(0.0002)
                        continue

                # Process every ready OFDM data symbol immediately!
                progressed = False
                need_filter = use_iir or (wL_teq is not None) or (wR_teq is not None)
                pad_l = iir_pad if need_filter else 0
                pad_r = teq_post if need_filter else 0
                i0_1 = np.array([pad_l], dtype=np.int64)
                n_taps_use = int(len(wL_teq) if wL_teq is not None else (len(wR_teq) if wR_teq is not None else 0))

                while next_sym < n_syms:
                    ds = next_sym
                    sym_pos_rel = float(pre_p + pay_start_rel + dmt_tr_delta + ds * n_sym_pay)
                    i0_rel = int(round(sym_pos_rel + (n_cp - pb)))
                    pred_tau_ds = float(i0_rel) - (sym_pos_rel + (n_cp - pb))
                    need_tau_s = (i0_rel + n_fft + pad_r + 64 * RATE_MULT) - s_p0
                    approx_raw_hi = (
                        burst_base_abs + i0_rel + n_fft + pad_r
                        + int(abs(slope_cur) * (i0_rel + n_fft)) + 160 * RATE_MULT
                    )
                    if not pil_flushed:
                        if tau_len < need_tau_s or wr_now < approx_raw_hi:
                            break

                    rel_grid = np.arange(i0_rel - pad_l, i0_rel + n_fft + pad_r, dtype=np.float64)
                    d1 = _get_d_vec(rel_grid, slope_cur)
                    d2 = _get_d_vec(rel_grid + d1, slope_cur)
                    tq_abs = float(burst_base_abs) + rel_grid + d2
                    raw_lo = max(self.ring.rd_pos, int(math.floor(float(tq_abs[0]))) - 64)
                    need_raw_hi = int(math.ceil(float(tq_abs[-1]))) + 64
                    if (not pil_flushed) and (need_raw_hi > wr_now):
                        break
                    raw_hi = min(wr_now, need_raw_hi)
                    if raw_hi <= raw_lo + 4:
                        break
                    win_len = raw_hi - raw_lo
                    if win_len > len(sym_win):
                        sym_win = np.empty((win_len + 256, 2), dtype=np.float64)
                    got_w = int(lib.ring_read_abs_window(
                        ring_ptr, ctypes.c_size_t(raw_lo), ctypes.c_size_t(win_len), dp(sym_win)
                    ))
                    if got_w != win_len:
                        break

                    safe_rd = min(raw_lo, int(pil_cur.value))
                    if safe_rd > 1024 * RATE_MULT:
                        self.ring.advance_to(safe_rd - 1024 * RATE_MULT)

                    tq_loc = np.clip(tq_abs - float(raw_lo), 0.0, float(win_len - 2))
                    sym_w = self.spv1.kaiser_sinc_warp_stereo_f64(
                        sym_win[:win_len], tq_loc, n_taps=96, n_phases=256, beta=10.0, n_threads=1
                    )
                    pre_td_cur: Optional[np.ndarray] = None
                    if nlc_enabled and (nlc_model is not None or (nlc_pre_td is not None and ds < dd_max_syms)):
                        pre_td_cur = sym_w[pad_l : pad_l + n_fft].copy()
                        if nlc_pre_td is not None and ds < dd_max_syms:
                            nlc_pre_td[ds] = pre_td_cur.astype(np.float32, copy=False)
                    if need_filter:
                        if int(lib.vdsp_apply_iir_teq_stereo_f64(
                            dp(sym_w), len(sym_w), int(use_iir),
                            float(b_iir[0]), float(b_iir[1]), float(a_iir[1]),
                            dp(wL_teq), dp(wR_teq), n_taps_use, dp(sym_w),
                        )) != 0:
                            raise RuntimeError("vdsp_apply_iir_teq_stereo_f64 failed in StreamRxSession")

                    # Engage causal timing residual SMA as soon as 3 clean symbols settle (not only n_syms>=80):
                    # tracks +2-3 ns hardware crystal wander on short/medium N=8192 & N=2048 bursts while keeping
                    # 15-symbol averaging smooth on long 40s bursts.
                    pred_sma = (float(np.mean(tau_raw_hist[-15:])) if len(tau_raw_hist) >= 3 else 0.0)
                    pt_1[0] = pred_tau_ds + pred_sma
                    if int(lib.vdsp_batch_rfft_mimo_eq_tracked_f64(
                        dp(sym_w), len(sym_w), i64p(i0_1), dp(pt_1), 1, n_fft,
                        i32p(pay_bins), n_bins, i32p(pilot_local), n_pil, i32p(data_local), n_data,
                        dp(W00), dp(W01), dp(W10), dp(W11), dp(w_pL), dp(w_pR),
                        dp(pL_ref_all[ds : ds + 1]), dp(pR_ref_all[ds : ds + 1]),
                        dp(slm_W8), dp(slm_masks), 2, 1,
                        dp(eq_1), dp(peL_1), dp(peR_1), dp(evL_1), dp(evR_1),
                        dp(tau_raw_1), dp(cL_1), dp(cR_1), i32p(slmL_1), i32p(slmR_1),
                    )) != 0:
                        raise RuntimeError("vdsp_batch_rfft_mimo_eq_tracked_f64 failed in StreamRxSession")

                    # Exact tau_ml used inside C tracked EQ (frozen to pt_1 when |d_dt|<0.0025 & |phi|<0.025)
                    tau_eq_cur = (
                        float(pt_1[0])
                        if (
                            abs(float(tau_raw_1[0]) - float(pt_1[0])) < 0.0025
                            and abs(math.atan2(cL_1[0].imag, cL_1[0].real)) < 0.025
                            and abs(math.atan2(cR_1[0].imag, cR_1[0].real)) < 0.025
                        )
                        else float(tau_raw_1[0])
                    )
                    if nlc_model is not None and pre_td_cur is not None and WtL_d is not None and WtR_d is not None:
                        thL_v, thR_v, sigL_v, sigR_v, os_v = nlc_model
                        mL_cur = slm_masks[int(slmL_1[0])] if (slm_masks is not None and int(slmL_1[0]) > 0) else 1.0
                        mR_cur = slm_masks[int(slmR_1[0])] if (slm_masks is not None and int(slmR_1[0]) > 0) else 1.0
                        d_eL_c, d_eR_c = self.spv1.apply_causal_preteq_volterra_1sym(
                            pre_td_cur, n_fft, os_v, dat_bins_nlc, WtL_d, WtR_d,
                            W00[data_local], W01[data_local], W10[data_local], W11[data_local],
                            thL_v, thR_v, sigL_v, sigR_v,
                            tau_eq_cur, complex(cL_1[0]), complex(cR_1[0]), mL_cur, mR_cur,
                        )
                        eq_1[0] -= d_eL_c
                        eq_1[1] -= d_eR_c

                    eq_data[ds * 2] = eq_1[0]
                    eq_data[ds * 2 + 1] = eq_1[1]
                    if dd_stage < 2 and dd_cL is not None and ds < dd_max_syms:
                        dd_cL[ds] = cL_1[0]
                        assert dd_cR is not None and dd_slmL is not None and dd_slmR is not None and dd_tau is not None
                        dd_cR[ds] = cR_1[0]
                        dd_slmL[ds] = int(slmL_1[0])
                        dd_slmR[ds] = int(slmR_1[0])
                        dd_tau[ds] = tau_eq_cur
                    pil_e2_L[ds] = peL_1[0]
                    pil_e2_R[ds] = peR_1[0]
                    evm_L_arr[ds] = evL_1[0]
                    evm_R_arr[ds] = evR_1[0]
                    if evL_1[0] < 0.05 and evR_1[0] < 0.05:
                        dt_raw = float(tau_raw_1[0]) - pred_tau_ds
                        if abs(dt_raw - pred_sma) < 0.0025:
                            tau_raw_hist.append(dt_raw)
                        if ds >= pil_seeded_n:
                            pil_sum_L += peL_1[0]
                            pil_sum_R += peR_1[0]
                            pil_cnt_clean += 1
                        if cf_band_ixs and ds >= cf_seeded_n:
                            _accum_cf_sym(ds, eq_1[0], eq_1[1])

                    if pil_cnt_clean >= 2:
                        sm_L = np.maximum((pil_sum_L / float(pil_cnt_clean)) * dof_corr, 1e-8)
                        sm_R = np.maximum((pil_sum_R / float(pil_cnt_clean)) * dof_corr, 1e-8)
                        med_L = float(np.median(sm_L[1:])) if n_pil >= 3 else float(np.median(sm_L))
                        med_R = float(np.median(sm_R[1:])) if n_pil >= 3 else float(np.median(sm_R))
                        w_eb = float(pil_cnt_clean) / (float(pil_cnt_clean) + 12.0)
                        sm_L = np.clip(w_eb * sm_L + (1.0 - w_eb) * med_L, 0.70 * med_L, 2.20 * med_L)
                        sm_R = np.clip(w_eb * sm_R + (1.0 - w_eb) * med_R, 0.70 * med_R, 2.20 * med_R)
                        clean_L = np.maximum(np.exp(np.interp(log_k_data, log_k_pil, np.log(sm_L))), 1e-8)
                        clean_R = np.maximum(np.exp(np.interp(log_k_data, log_k_pil, np.log(sm_R))), 1e-8)
                        # Median-based spike-only noise inflation (matches batch _estimate_calibrated_nvar):
                        # avoids +2.4..+3.0 dB upward chi-square mean bias on 7-8 pilots!
                        _rL_m = float(np.median((peL_1[0] * dof_corr) / (sm_L + 1e-12)))
                        _rR_m = float(np.median((peR_1[0] * dof_corr) / (sm_R + 1e-12)))
                        rL = _rL_m if _rL_m > 2.2 else 1.0
                        rR = _rR_m if _rR_m > 2.2 else 1.0
                        nv_L_cur = clean_L * rL
                        nv_R_cur = clean_R * rR
                        if cf_band_ixs and int(cf_cnt_L[0]) >= 6:
                            for ix_cf in cf_band_ixs:
                                n_c_cf = len(ix_cf)
                                cL_n = cf_cnt_L[ix_cf]
                                cR_n = cf_cnt_R[ix_cf]
                                cvL_raw = np.where(cL_n > 0, cf_cos_L[ix_cf] / np.maximum(cL_n, 1), 1.0)
                                cvR_raw = np.where(cR_n > 0, cf_cos_R[ix_cf] / np.maximum(cR_n, 1), 1.0)
                                if n_c_cf >= 5:
                                    cvL = np.convolve(np.pad(cvL_raw, 2, mode="edge"), kern5_cf, mode="valid")[:n_c_cf]
                                    cvR = np.convolve(np.pad(cvR_raw, 2, mode="edge"), kern5_cf, mode="valid")[:n_c_cf]
                                else:
                                    cvL, cvR = cvL_raw, cvR_raw
                                cf_L = -cf_c_vec[ix_cf] * np.log(np.clip(cvL, 0.10, 0.999999))
                                cf_R = -cf_c_vec[ix_cf] * np.log(np.clip(cvR, 0.10, 0.999999))
                                if is_mlc2:
                                    pL = h_spur_data_mask[0, ix_cf] if h_spur_data_mask is not None else None
                                    pR = h_spur_data_mask[1, ix_cf] if h_spur_data_mask is not None else None
                                    cf_L, spL = _apply_mlc2_cf_outlier_erasure(cvL_raw, cvL, cL_n, cf_c_vec[ix_cf], cf_L, prior_spur=pL)
                                    cf_R, spR = _apply_mlc2_cf_outlier_erasure(cvR_raw, cvR, cR_n, cf_c_vec[ix_cf], cf_R, prior_spur=pR)
                                    if s2_erased_bin_mask is not None:
                                        if np.any(spL): s2_erased_bin_mask[0, ix_cf[spL]] = True
                                        if np.any(spR): s2_erased_bin_mask[1, ix_cf[spR]] = True
                                nv_L_cur[ix_cf] = np.maximum(nv_L_cur[ix_cf], (cf_L / 1.05) * rL)
                                nv_R_cur[ix_cf] = np.maximum(nv_R_cur[ix_cf], (cf_R / 1.05) * rR)
                        elif is_mlc2 and h_spur_data_mask is not None and cf_band_ixs:
                            for ix_cf in cf_band_ixs:
                                spL = h_spur_data_mask[0, ix_cf]
                                spR = h_spur_data_mask[1, ix_cf]
                                if np.any(spL):
                                    nv_L_cur[ix_cf[spL]] = np.maximum(nv_L_cur[ix_cf[spL]], (24.76 * cf_c_vec[ix_cf[spL]] / 1.05) * rL)
                                if np.any(spR):
                                    nv_R_cur[ix_cf[spR]] = np.maximum(nv_R_cur[ix_cf[spR]], (24.76 * cf_c_vec[ix_cf[spR]] / 1.05) * rR)
                        nvar_arr[ds * 2] = nv_L_cur
                        nvar_arr[ds * 2 + 1] = nv_R_cur
                    else:
                        nvar_arr[ds * 2] = max(float(evL_1[0]), 1e-7) * (float(np.mean(w_pL)) / (H_pow_Ld + 1e-12)) * dof_corr
                        nvar_arr[ds * 2 + 1] = max(float(evR_1[0]), 1e-7) * (float(np.mean(w_pR)) / (H_pow_Rd + 1e-12)) * dof_corr

                    # Incremental Bresenham CW Decode BEFORE EOS (pas-mlc / pas-mlc-v2)!
                    if is_mlc and sym_to_cws[ds]:
                        assert flat_eq_map is not None and flat_nv_map is not None
                        assert y_1 is not None and s2_1 is not None and bits_packed is not None and prbs_all is not None
                        want_xh_dd = dd_enabled and (dd_stage < 2) and (ds < dd_max_syms) and (xhat_1 is not None)
                        for ci in sym_to_cws[ds]:
                            if int(lib.vdsp_gather_pas_cws_f32(
                                dp(eq_data), dp(nvar_arr),
                                ctypes.c_int64(eq_data.size * 2), ctypes.c_int64(nvar_arr.size),
                                i32p(flat_eq_map), i32p(flat_nv_map),
                                ctypes.c_int32(ci), ctypes.c_int32(1), ctypes.c_int32(int(codec.m_code)),
                                ctypes.c_double(1.05), fp(y_1), fp(s2_1),
                            )) != 0:
                                raise RuntimeError("vdsp_gather_pas_cws_f32 failed in StreamRxSession")
                            rs_s2_1[0] = 0
                            s2_er_1[0] = 0
                            _, _, s0_1, s1_1, ee_1, _, co_1, ch1_1, ch1_b_1, _ = codec.decode_cws_packed_batch_diag(
                                y_1, s2_1,
                                max_iter_l0=100, damp_l0=0.90,
                                max_iter_l1=80, damp_l1=0.85,
                                crc_mode=1, crc_check_mask=crc_1,
                                prbs_masks_all=prbs_all[ci : ci + 1],
                                n_threads=1, need_xhat=want_xh_dd,
                                info_bytes_out=bits_packed[ci : ci + 1],
                                x_hat_out=(xhat_1 if want_xh_dd else None),
                                rs_s2_fixes_out=rs_s2_1,
                                s2_erased_syms_out=s2_er_1,
                            )
                            st0_v = int(s0_1[0])
                            st1_v = int(s1_1[0])
                            ee_v = int(ee_1[0])
                            co_v = int(co_1[0])
                            ch1_v = int(ch1_1[0])
                            rs2_v = int(rs_s2_1[0])
                            s2_erased_syms_cw[ci] = int(s2_er_1[0])
                            if not eos_reached:
                                self.cws_decoded_before_eos += 1
                            if st0_v > 0 and st1_v > 0 and ee_v == 0 and co_v == 1:
                                st_tot = st0_v + st1_v
                                cw_ok += 1
                                iter_sum += st_tot
                                rs_s2_fixes_tot += rs2_v
                                erased_cw[ci] = False
                                salv_bands: tuple[int, ...] = ()
                                if ch1_v > 0:
                                    chase1_salvaged += 1
                                    s_l: list[int] = []
                                    for b_r in (int(ch1_b_1[0, 0]), int(ch1_b_1[0, 1])):
                                        if chase1_band_hist is not None and 0 <= b_r < len(chase1_band_hist):
                                            chase1_band_hist[b_r] += 1
                                            s_l.append(b_r)
                                    salv_bands = tuple(s_l)
                                b_ro = bits_packed[ci].view()
                                b_ro.setflags(write=False)
                                crc_frozen[ci] = (b_ro, st_tot, None, 0.0, True, ch1_v, salv_bands, rs2_v)
                                if want_xh_dd and xhat_1 is not None:
                                    _dd_scatter_cw(ci, xhat_1)
                            else:
                                erased_cw[ci] = True
                        if dd_enabled and dd_stage < 2:
                            _dd_accum_ready_syms(ds)
                            _dd_try_refresh(ds)
                            if dd_stage < 2 and dd_xhat is not None:
                                _dd_accum_ready_syms(ds)
                                _dd_try_refresh(ds)
                            if dd_stage < 2 and ds + 1 >= dd_max_syms:
                                dd_stage = 2
                                dd_xhat = dd_cL = dd_cR = dd_slmL = dd_slmR = dd_tau = None
                                nlc_pre_td = None
                                dd_a11 = dd_a22 = dd_a12 = dd_bL1 = dd_bL2 = dd_bR1 = dd_bR2 = None

                    next_sym += 1
                    progressed = True

                if not progressed:
                    if pil_flushed:
                        break
                    time.sleep(0.0002)

            if t_eos <= 0.0:
                t_eos = self._last_push_time if self._last_push_time > 0.0 else time.perf_counter()
            self.dsp_post_airtime_ms = round(max(0.0, (time.perf_counter() - t_eos) * 1000.0), 2)

            # For pas-256m (packet-wide strided interleaving, e.g. diag_5mb_live.npy), run batch LDPC at EOS
            bits_out_final: Optional[np.ndarray] = bits_packed
            erased_final: np.ndarray = erased_cw
            avg_it = float(iter_sum) / max(cw_ok, 1)
            if not is_mlc and next_sym == n_syms and W00 is not None:
                gl_f = np.zeros(n_syms, dtype=bool)
                fb_L = np.maximum(evm_L_arr, 1e-7)[:, None] * (float(np.mean(w_pL)) / (H_pow_Ld[None, :] + 1e-12))
                fb_R = np.maximum(evm_R_arr, 1e-7)[:, None] * (float(np.mean(w_pR)) / (H_pow_Rd[None, :] + 1e-12))
                nvar_arr[0::2] = _estimate_calibrated_nvar(
                    pil_e2_L, gl_f, evm_L_arr, k_pil, k_data, fb_L,
                    n_fft=n_fft, H_pow_pil=w_pL, H_pow_data=H_pow_Ld, pilots_frozen=True,
                )
                nvar_arr[1::2] = _estimate_calibrated_nvar(
                    pil_e2_R, gl_f, evm_R_arr, k_pil, k_data, fb_R,
                    n_fft=n_fft, H_pow_pil=w_pR, H_pow_data=H_pow_Rd, pilots_frozen=True,
                )
                bits_out_final, _, _, erased_final, _, cw_ok, avg_it = _pas_decode_symbols(
                    eq_data, nvar_arr, layout, max_iter=40, frozen_cws=crc_frozen, need_xhat=False
                )

            # Try fast causal Pass-1 outer unframe + decompress + SHA-256!
            causal_ok = (
                (not self._force_rescue)
                and next_sym == n_syms
                and bits_out_final is not None
                and _pas_cauchy_recoverable(prof, framed_len, erased_final)
            )
            if causal_ok:
                try:
                    framed_rx, total_rec, total_er, max_cw_errs = _pas_outer_decode_bits(
                        bits_out_final, erased_final, prof, framed_len, prbs_masks_all=prbs_all
                    )
                    comp_rx = framed_rx[:comp_len]
                    sha_expected = framed_rx[comp_len : comp_len + 32]
                    inner_rx = decompress_payload(
                        codec_id,
                        comp_rx,
                        delta_base=self._delta_base,
                        delta_cache=self._delta_cache,
                        expected_base_tag=hdr.get("delta_base_tag"),
                    )
                    rx_filename: Optional[str] = None
                    if hdr.get("named", False):
                        if len(inner_rx) < 2:
                            raise ValueError("Truncated named payload envelope")
                        (n_len,) = struct.unpack(">H", inner_rx[:2])
                        if len(inner_rx) < 2 + n_len:
                            raise ValueError("Truncated embedded filename")
                        rx_filename = Path(inner_rx[2 : 2 + n_len].decode("utf-8", errors="replace")).name
                        raw_rx = inner_rx[2 + n_len :]
                    else:
                        raw_rx = inner_rx
                    if len(raw_rx) != raw_len:
                        raise ValueError(f"Decompressed length mismatch: {len(raw_rx)} != {raw_len}")
                    sha_actual = hashlib.sha256(raw_rx).digest()
                    if sha_actual != sha_expected:
                        raise ValueError("SHA-256 mismatch on causal Pass-1!")
                    if self._delta_cache is not None and rx_filename != "__ping__.txt":
                        self._delta_cache.put(raw_rx)

                    post_ms = round(max(0.0, (time.perf_counter() - t_eos) * 1000.0), 2)
                    self.post_airtime_ms = post_ms
                    self.causal_pass1_ok = True
                    self.rescue_triggered = False
                    self.ring_drops = self.ring.dropped_frames
                    self._burst_drops_locked = True

                    pns_v = ctypes.c_double(0.0)
                    ppm_v = ctypes.c_double(0.0)
                    lib.pilot_tracker_get_stats(
                        pt._ptr, ctypes.byref(pns_v), ctypes.byref(ppm_v),
                        c_dp(), c_i32p(), ctypes.POINTER(ctypes.c_uint64)(), c_i64p(),
                    )
                    n_cap_now = max(0, min(burst_cap_len, int(pil_cur.value) - burst_base_abs))
                    pk1_val = float(np.max(np.abs(capture_f32[:n_cap_now]))) if n_cap_now > 0 else 0.0
                    rx_pk1_db = round(float(20.0 * math.log10(pk1_val + 1e-12)), 2)
                    rx_pk4_db = _true_peak_4x_dbfs(capture_f32[:n_cap_now]) if (self.diag and n_cap_now > 0) else None
                    med_evm_db = round(float(10.0 * math.log10(max(float(np.median(0.5 * (evm_L_arr + evm_R_arr))), 1e-12))), 1)

                    stats = {
                        "profile": f"{prof.name}-stereo",
                        "stereo_mimo": True,
                        "filename": rx_filename,
                        "codec": CODEC_NAMES[codec_id],
                        "delta_mode": bool(hdr.get("delta_mode", False)),
                        "delta_base_tag": hdr.get("delta_base_tag"),
                        "n_fft": prof.n_fft,
                        "n_cp": n_cp,
                        "cp_pullback": pb,
                        "band_bins": [prof.bin_lo, prof.bin_hi],
                        "chirp_start_sample": chirp_abs,
                        "chirp_peak_snr": round(chirp_snr, 1),
                        "pilot_evm_db": med_evm_db,
                        "evm_db": med_evm_db,
                        "teq_gain_db": teq_gain_db,
                        "dd_ce_gain_db": dd_ce_gain_db,
                        "nlc_gain_db": nlc_gain_db,
                        "crosstalk_db": xtalk_db,
                        "xtalk_db": xtalk_db,
                        "rx_peak_1x_dbfs": rx_pk1_db,
                        "rx_clipped": bool(rx_pk1_db >= -0.01),
                        "rx_pk4_dbfs": rx_pk4_db,
                        "rx_peak_4x_dbfs": rx_pk4_db,
                        "header_rs_errs": hdr["header_rs_errs"],
                        "payload_rs_corrected_bytes": total_rec,
                        "payload_rs_erasures_declared": total_er,
                        "max_rs_cw_errs": max_cw_errs,
                        "rs_max_t": outer_info["n_par"],
                        "knocks_gated": 0,
                        "rs_blocks": outer_info["n_cws"],
                        "est_clock_drift_ppm": round(float(ppm_v.value), 1),
                        "timing_res_rms": 0.0,
                        "sco_resampled": True,
                        "warp_passes": 1,
                        "nonlinear_warp": True,
                        "raw_bytes": len(raw_rx),
                        "sha256": sha_actual.hex(),
                        "sha256_ok": True,
                        "decode_ms": post_ms,
                        "outer_cw_recovered": total_rec,
                        "outer_cw_parity": outer_info["n_par"],
                        "outer_cw_margin": max(0, int(outer_info["n_par"]) - int(total_rec)),
                        "cauchy_used": int(total_rec),
                        "ldpc_cw_ok": cw_ok,
                        "ldpc_cws": n_cws,
                        "ldpc_avg_iters": round(avg_it, 1),
                        "aic_pil_floor_ns": round(float(pns_v.value), 3),
                        "streaming_rx": True,
                        "cws_decoded_before_eos": self.cws_decoded_before_eos,
                        "post_airtime_ms": post_ms,
                        "dsp_post_airtime_ms": self.dsp_post_airtime_ms,
                        "ring_drops": self.ring_drops,
                        "causal_pass1_ok": True,
                        "rescue_triggered": False,
                        "frozen_cws_reused": 0,
                    }
                    if is_mlc:
                        stats["chase1_salvaged"] = chase1_salvaged
                        if chase1_band_hist is not None:
                            stats["chase1_band_hist"] = [int(x) for x in chase1_band_hist]
                        stats["rs_s2_fixes"] = int(rs_s2_fixes_tot)
                        stats["s2_erased_bins"] = int(np.sum(s2_erased_bin_mask)) if s2_erased_bin_mask is not None else 0
                        stats["s2_erased_syms"] = int(np.sum(s2_erased_syms_cw))
                    return raw_rx, stats
                except DeltaBaseMismatchError:
                    # Guardrail #1: deterministic fail-fast without wasting rescue pass or mutating delta_cache
                    self.ring_drops = self.ring.dropped_frames
                    self._burst_drops_locked = True
                    raise
                except Exception:
                    pass

            # -----------------------------------------------------------------
            # Mandatory Full-Burst Non-Causal Rescue (DD-CE / MF-Warp / NLC / TEQ / Cauchy)
            # Reuses ALL CRC-32-verified frozen CWs from the causal pass (skip_mask[ci] = 1)!
            # -----------------------------------------------------------------
            while not self._stop_event.is_set():
                wr_now = self.ring.wr_pos
                lim = min(wr_now, burst_base_abs + burst_cap_len)
                if lim > int(pil_cur.value):
                    take = lim - int(pil_cur.value)
                    got_r = int(lib.stream_rx_ingest_from_ring(
                        ring_ptr, None, ctypes.byref(pil_cur), ctypes.c_size_t(take),
                        c_dp(), ctypes.c_size_t(0), c_i64p(),
                        fp(capture_f32), ctypes.c_size_t(burst_base_abs), ctypes.c_size_t(burst_cap_len),
                    ))
                    if got_r > 0 and int(pil_cur.value) > 1024 * RATE_MULT:
                        self.ring.advance_to(int(pil_cur.value) - 1024 * RATE_MULT)
                if (wr_now >= target_abs) or (self._eos_event.is_set() and wr_now >= self._eos_wr_pos):
                    break
                time.sleep(0.0002)

            n_cap = max(0, min(burst_cap_len, int(pil_cur.value) - burst_base_abs))
            # Snapshot ring drops right at burst EOS BEFORE synchronous rescue runs so live post-burst
            # silence pushed into StereoRing during a 2-4 s rescue never inflates burst ring_drops!
            self.ring_drops = self.ring.dropped_frames
            self._burst_drops_locked = True
            crc_seed = _crc_verified_frozen(crc_frozen)
            n_reused = len(crc_seed) if crc_seed is not None else 0
            raw_rx, stats = decode_audio_to_bytes(
                capture_f32[:n_cap].astype(np.float64),
                stealth=self.stealth, cal_overrides=self.cal_overrides,
                chirp_hint=(pre_p, chirp_snr), diag=self.diag,
                delta_base=self._delta_base, delta_cache=self._delta_cache,
                _frozen_seed=crc_seed,
            )
            post_ms = round(max(0.0, (time.perf_counter() - t_eos) * 1000.0), 2)
            self.post_airtime_ms = post_ms
            self.causal_pass1_ok = False
            self.rescue_triggered = True
            stats.update({
                "streaming_rx": True,
                "cws_decoded_before_eos": self.cws_decoded_before_eos,
                "post_airtime_ms": post_ms,
                "dsp_post_airtime_ms": self.dsp_post_airtime_ms,
                "ring_drops": self.ring_drops,
                "causal_pass1_ok": False,
                "rescue_triggered": True,
                "frozen_cws_reused": n_reused,
            })
            return raw_rx, stats
        finally:
            pt.close()


def listen_daemon_mac_b(
    device: str,
    stealth: bool = False,
    backend: str = "auto",
    max_clip_kb: int = 512,
    diag: bool = False,
) -> None:
    """Continuous low-latency RAM-only clipboard receiver: stays open, routes valid UTF-8
    `__clip__.*` envelopes straight to macOS `pbcopy` in RAM with zero disk writes, prints
    non-destructive `__ping__.txt` calibration lines, and rejects all non-clip/binary payloads."""
    if not shutil.which("pbcopy"):
        raise RuntimeError("pbcopy not found on PATH; clip-only receiver requires macOS pbcopy.")
    try:
        import resource as _res
        _res.setrlimit(_res.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    max_bytes = max(1, int(max_clip_kb)) * 1024
    # 64 ms chunks (3 CoreAudio callbacks) cut chirp-lock and packet-tail latency by ~7.8x vs 500 ms.
    chunk_samples = 3072 * RATE_MULT
    scan_keep = int(1.2 * FS)
    chirp_ref = _build_chirp(15200.0, 19500.0) if stealth else _build_chirp(CHIRP_F0, CHIRP_F1)
    chirp_analytic = signal.hilbert(chirp_ref)
    chirp_norm = float(np.linalg.norm(chirp_ref)) + 1e-12
    ring_buf: Optional[np.ndarray] = None
    ring_fill = 0
    locked = False
    locked_chunks: list[np.ndarray] = []
    locked_len = 0
    chirp_rel_idx = 0
    chirp_snr = 0.0
    target_samples: Optional[int] = None
    stream_sess: Optional[StreamRxSession] = None
    stream_tail: Optional[np.ndarray] = None
    delta_cache = DeltaBaseCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    rx_count = 0
    consec_fails = 0
    last_active_mono = time.monotonic()
    last_clip_sha: Optional[str] = None
    last_clip_ts = 0.0
    stream_ctrl: dict = {"faults": 0, "adc_jumps": 0, "last_status": "", "stream_age_s": 0.0, "reopen_reason": None, "stream_reopened": False}

    def _cat(arrs: list[np.ndarray]) -> np.ndarray:
        return np.vstack(arrs) if arrs[0].ndim == 2 else np.concatenate(arrs)

    def _ring_reset(tail_arr: Optional[np.ndarray] = None) -> None:
        nonlocal ring_buf, ring_fill
        if tail_arr is None or len(tail_arr) == 0:
            ring_fill = 0
            return
        t_cut = tail_arr[-scan_keep:]
        shape = (scan_keep, t_cut.shape[1]) if t_cut.ndim == 2 else (scan_keep,)
        if ring_buf is None or ring_buf.shape != shape:
            ring_buf = np.zeros(shape, dtype=np.float64)
        n_t = len(t_cut)
        ring_buf[:n_t] = t_cut
        ring_fill = n_t

    def _ring_append(x_arr: np.ndarray) -> np.ndarray:
        nonlocal ring_buf, ring_fill
        shape = (scan_keep, x_arr.shape[1]) if x_arr.ndim == 2 else (scan_keep,)
        if ring_buf is None or ring_buf.shape != shape:
            ring_buf = np.zeros(shape, dtype=np.float64)
            ring_fill = 0
        n_x = len(x_arr)
        if n_x >= scan_keep:
            ring_buf[:] = x_arr[-scan_keep:]
            ring_fill = scan_keep
        elif ring_fill + n_x <= scan_keep:
            ring_buf[ring_fill : ring_fill + n_x] = x_arr
            ring_fill += n_x
        else:
            keep_old = scan_keep - n_x
            ring_buf[:keep_old] = ring_buf[ring_fill - keep_old : ring_fill]
            ring_buf[keep_old:] = x_arr
            ring_fill = scan_keep
        return ring_buf[:ring_fill]

    print(
        f"[listen] Ready @ {FS} Hz (clip-only RAM pbcopy, zero disk writes, max={max_clip_kb} KB; Ctrl+C to stop)",
        file=sys.stderr,
        flush=True,
    )
    try:
        for x in _iter_live_chunks(device, backend, chunk_samples, max_seconds=0.0, ctrl=stream_ctrl):
            if stream_ctrl.get("stream_reopened"):
                stream_ctrl["stream_reopened"] = False
                if stream_sess is not None:
                    stream_sess.close()
                    stream_sess = None
                stream_tail = None
                locked = False
                _ring_reset(None)
                last_active_mono = time.monotonic()

            if not locked:
                ring = _ring_append(x)
                # Fast idle energy gate: near-0% CPU when cable is silent, zero latency loss on signal!
                x_peak = float(np.max(np.abs(x)))
                now_m = time.monotonic()
                if x_peak >= 1e-3:
                    last_active_mono = now_m
                else:
                    # Self-healing CoreAudio stream supervision strictly during quiet idle windows
                    # (~25 ms reopen << 500 ms cold wake tone, zero chance of clipping any live packet!).
                    if stream_ctrl["faults"] > 0 or stream_ctrl["adc_jumps"] > 0:
                        detail = stream_ctrl["last_status"] or f"adc_jumps={stream_ctrl['adc_jumps']}"
                        stream_ctrl["reopen_reason"] = f"CoreAudio fault: {detail}"
                        _ring_reset(None)
                        continue
                    if stream_ctrl["stream_age_s"] >= 300.0 and (now_m - last_active_mono) >= 30.0:
                        stream_ctrl["reopen_reason"] = "5-min idle stream health refresh"
                        _ring_reset(None)
                        continue
                if len(ring) < CHIRP_LEN + 4096 * RATE_MULT:
                    continue
                ring_mono = ring.mean(axis=1) if ring.ndim == 2 else ring
                if float(np.max(np.abs(ring_mono[-(CHIRP_LEN + chunk_samples + 512 * RATE_MULT) :]))) < 1e-3:
                    continue
                c_idx, snr = _find_chirp_start(ring_mono, chirp_ref, stealth=stealth)
                if snr >= 10.0 and (c_idx + CHIRP_LEN + int(0.05 * FS)) <= len(ring):
                    # Phase-invariant normalized chirp check: rejects 500 Hz wake-tone onset steps
                    # on quiet -90 dBFS line-in (nc ~ 0.0001) while passing real chirps (nc >= 0.45).
                    w_seg = ring_mono[c_idx : c_idx + CHIRP_LEN]
                    nc = abs(complex(np.vdot(chirp_analytic, w_seg))) / (float(np.linalg.norm(w_seg)) * chirp_norm + 1e-12)
                    if nc < 0.08:
                        continue
                    pre = max(0, c_idx - int(0.10 * FS))
                    locked_buf = ring[pre:].copy()
                    locked_chunks = [locked_buf]
                    locked_len = len(locked_buf)
                    chirp_rel_idx = c_idx - pre
                    chirp_snr = snr
                    locked = True
                    target_samples = None
                continue

            if stream_sess is not None:
                assert target_samples is not None
                rem_s = target_samples - locked_len
                if rem_s > 0:
                    if len(x) <= rem_s:
                        stream_sess.push_f64(x)
                        stream_tail = None
                    else:
                        stream_sess.push_f64(x[:rem_s])
                        stream_tail = x[rem_s:]
                else:
                    stream_tail = x
                locked_len += len(x)
                last_active_mono = time.monotonic()
            else:
                locked_chunks.append(x)
                locked_len += len(x)
                last_active_mono = time.monotonic()

            # Probe header early (~320 ms covers chirp + 4 train + hdr for CP<=256; retries cleanly up to 2.5 s)
            if target_samples is None and (locked_len - chirp_rel_idx) >= int(0.32 * FS):
                buf = _cat(locked_chunks)
                hdr_err: Optional[Exception] = None
                try:
                    hdr, needed, _, _, cand_cp, coarse_ppm_l = _probe_header_any_cp(
                        buf, chirp_rel_idx, list(CP_TABLE), stealth=stealth, allow_wide_ppm=True
                    )
                    target_samples = chirp_rel_idx + int(math.ceil(needed))
                    prof_l: ModemProfile = hdr["profile"]
                    if (
                        buf.ndim == 2
                        and buf.shape[1] == 2
                        and prof_l.is_pas
                        and prof_l.pas_mode in ("mlc", "mlc2", "256m")
                        and hdr.get("stereo")
                        and hdr.get("aic_pilot")
                        and abs(coarse_ppm_l) <= 200.0
                    ):
                        try:
                            stream_sess = StreamRxSession(
                                stealth=stealth, diag=diag, chirp_hint=(chirp_rel_idx, chirp_snr),
                                delta_cache=delta_cache,
                            )
                            if len(buf) <= target_samples:
                                stream_sess.push_f64(buf)
                                stream_tail = None
                            else:
                                stream_sess.push_f64(buf[:target_samples])
                                stream_tail = buf[target_samples:]
                            stream_sess.start()
                            locked_chunks.clear()
                        except Exception:
                            if stream_sess is not None:
                                stream_sess.close()
                                stream_sess = None
                except Exception as e:
                    hdr_err = e
                if target_samples is None and (locked_len - chirp_rel_idx) >= int(2.5 * FS):
                    ts = time.strftime("%H:%M:%S")
                    consec_fails += 1
                    print(f"[{ts}] HDR FAIL (chirp SNR={chirp_snr:.1f}): {hdr_err}", file=sys.stderr, flush=True)
                    locked = False
                    _ring_reset(None)
                    if consec_fails >= 2:
                        consec_fails = 0
                        stream_ctrl["reopen_reason"] = "2 consecutive HDR/decode failures"
                    continue

            if target_samples is not None and locked_len >= target_samples:
                buf = None if stream_sess is not None else _cat(locked_chunks)
                rx_count += 1
                ts = time.strftime("%H:%M:%S")
                try:
                    if stream_sess is not None:
                        try:
                            payload, stats = stream_sess.finish(timeout=120.0)
                        finally:
                            stream_sess.close()
                            stream_sess = None
                    else:
                        assert buf is not None
                        payload, stats = decode_audio_to_bytes(
                            buf, stealth=stealth, chirp_hint=(chirp_rel_idx, chirp_snr), diag=diag,
                            delta_cache=delta_cache,
                        )
                    consec_fails = 0
                    raw_name = stats.get("filename") or ""
                    is_ping_envelope = raw_name == "__ping__.txt" or (
                        not raw_name and payload.startswith(b"WIRECAST_PING|")
                    )
                    if is_ping_envelope and buf is not None:
                        p_lo = min(len(buf), chirp_rel_idx + CHIRP_LEN + CHIRP_GAP)
                        p_hi = max(p_lo + 1, min(len(buf), target_samples - int(0.05 * FS)))
                        seg = buf[p_lo:p_hi]
                        rms_db = float(20.0 * math.log10(float(np.sqrt(np.mean(seg * seg))) + 1e-12))
                        zone_lbl = "LOW" if rms_db < -24.0 else ("HOT" if rms_db > -15.0 else "IDEAL")
                        kv: dict[str, str] = {}
                        try:
                            txt = payload.decode("utf-8", errors="replace").strip()
                            for part in txt.split("|")[1:]:
                                if "=" in part:
                                    k, v = part.split("=", 1)
                                    kv[k.strip()] = v.strip()
                        except Exception:
                            pass
                        xt_part = f" · XT {stats['crosstalk_db']} dB" if stats["crosstalk_db"] is not None else ""
                        ppm_val = float(stats.get("est_clock_drift_ppm", 0.0))
                        ppm_part = f" · ppm {ppm_val:+.1f}" + (" (HIGH DRIFT — use 1K-QAM)" if abs(ppm_val) > 200.0 else "")
                        vol_part = f" · Vol {kv['vol']}" if "vol" in kv else ""
                        route_part = f" · {kv['route']}" if "route" in kv else ""
                        max_s = f"(max={stats['max_rs_cw_errs']}/{stats['rs_max_t']})" if "max_rs_cw_errs" in stats else ""
                        print(
                            f"[{ts}] PING OK · {rms_db:.1f} dBFS ({zone_lbl}) · "
                            f"EVM {stats['pilot_evm_db']} dB{xt_part}{ppm_part} · "
                            f"RS {stats['payload_rs_corrected_bytes']}/{stats['payload_rs_erasures_declared']}{max_s}"
                            f"{vol_part}{route_part} [{stats['profile']}]",
                            flush=True,
                        )
                        tail = buf[target_samples:]
                        locked = False
                        _ring_reset(tail)
                        continue

                    if len(payload) > max_bytes:
                        raise ValueError(f"clip-only mode rejected oversized payload ({len(payload):,} B > {max_bytes:,} B)")
                    text = validate_clip_payload(payload, stats)
                    now_m = time.monotonic()
                    if stats["sha256"] == last_clip_sha and (now_m - last_clip_ts) < 3.0:
                        clip_note = " (deduped)"
                    else:
                        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
                        last_clip_sha = stats["sha256"]
                        last_clip_ts = now_m
                        clip_note = " -> pbcopy(RAM)"

                    label = f"CLIP ({raw_name})"
                    xt_s = f" XT={stats['crosstalk_db']}dB" if stats["crosstalk_db"] is not None else ""
                    teq_s = f" TEQ={stats['teq_gain_db']:+.1f}dB" if stats.get("teq_gain_db") else ""
                    dd_s = f" DD={stats['dd_ce_gain_db']:+.1f}dB" if stats.get("dd_ce_gain_db") else ""
                    nlc_s = f" NLC={stats['nlc_gain_db']:+.1f}dB" if stats.get("nlc_gain_db") else ""
                    ldpc_s = f" LDPC={stats['ldpc_cw_ok']}/{stats['ldpc_cws']}({stats['ldpc_avg_iters']}it)" if "ldpc_cws" in stats else ""
                    max_s = f"(max={stats['max_rs_cw_errs']}/{stats['rs_max_t']})" if "max_rs_cw_errs" in stats else ""
                    wp_s = (
                        f" W{stats['warp_passes']}({stats['timing_res_rms']:.4f})"
                        if stats.get("nonlinear_warp")
                        else (f" res={stats['timing_res_rms']:.4f}" if stats.get("timing_res_rms", 0.0) >= 0.001 else "")
                    )
                    stream_s = ""
                    if stats.get("streaming_rx"):
                        s_tag = "rescue" if stats.get("rescue_triggered") else "stream"
                        stream_s = f" [{s_tag} tail={stats.get('post_airtime_ms', 0.0):.1f}ms pre={stats.get('cws_decoded_before_eos', 0)} drops={stats.get('ring_drops', 0)}]"
                    print(
                        f"[{ts}] OK #{rx_count}: {label} ({len(payload):,} B){clip_note} | "
                        f"{stats['profile']} CP={stats['n_cp']} | EVM={stats['pilot_evm_db']}dB{teq_s}{dd_s}{nlc_s}{xt_s}{ldpc_s} | "
                        f"RS={stats['payload_rs_corrected_bytes']}/{stats['payload_rs_erasures_declared']}{max_s} | "
                        f"ppm={stats['est_clock_drift_ppm']:+.1f}{wp_s} | {stats['decode_ms']:.0f}ms{stream_s} | sha256={stats['sha256'][:12]}",
                        flush=True,
                    )
                except DeltaBaseMismatchError as e_dm:
                    # Guardrail #1: missing/mismatched delta base is NOT a CoreAudio fault;
                    # never mutate delta_cache, never wedge/reopen audio stream, cleanly await next cold burst.
                    print(
                        f"[{ts}] DELTA MISS #{rx_count}: {e_dm} (awaiting cold burst)",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception as e:
                    consec_fails += 1
                    print(f"[{ts}] FAIL/REJECT #{rx_count}: {e}", file=sys.stderr, flush=True)
                    if consec_fails >= 2:
                        consec_fails = 0
                        stream_ctrl["reopen_reason"] = "2 consecutive decode failures"
                # Keep trailing tail samples beyond this packet in case a second packet starts immediately!
                tail = stream_tail if buf is None else buf[target_samples:]
                stream_tail = None
                locked = False
                _ring_reset(None if stream_ctrl.get("reopen_reason") else tail)
    except KeyboardInterrupt:
        if stream_sess is not None:
            stream_sess.close()
        print(f"\n[listen] Stopped after {rx_count} packet(s).", file=sys.stderr)


# =============================================================================
# 11. Synthetic Acoustic Channel Simulator & Kill-Test Harness
# =============================================================================

def simulate_air_channel(
    tx: np.ndarray,
    snr_db: float = 20.0,
    ppm_drift: float = 50.0,
    rir_seed: int = 42,
    speaker_drive: float = 1.35,
    add_desk_knock: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(rir_seed)
    y = tx.copy()

    if speaker_drive > 0:
        y = np.tanh(speaker_drive * y) / math.tanh(speaker_drive)

    sos_hp = signal.butter(4, 450.0 / (FS / 2), btype="highpass", output="sos")
    sos_lp = signal.butter(2, 19800.0 / (FS / 2), btype="lowpass", output="sos")
    y = signal.sosfilt(sos_hp, y)
    y = signal.sosfilt(sos_lp, y)

    rir_len = int(0.012 * FS)
    rir = np.zeros(rir_len, dtype=np.float64)
    rir[0] = 1.0
    rir[int(0.0009 * FS)] += -0.53
    rir[int(0.0017 * FS)] += 0.28
    rir[int(0.0025 * FS)] += -0.22
    tail_idx = np.arange(int(0.0015 * FS), rir_len)
    decay = np.exp(-tail_idx / (0.0025 * FS))
    rir[tail_idx] += 0.06 * decay * rng.standard_normal(len(tail_idx))
    rir /= np.sqrt(np.sum(rir * rir))
    y = signal.fftconvolve(y, rir, mode="full")

    pre_pad = int(rng.integers(1500, 6000))
    post_pad = int(rng.integers(2000, 5000))
    y = np.concatenate([np.zeros(pre_pad), y, np.zeros(post_pad)])

    if abs(ppm_drift) > 1e-6:
        rate_scale = 1.0 + ppm_drift * 1e-6
        n_out = int(len(y) * rate_scale)
        t_in = np.arange(len(y), dtype=np.float64)
        t_query = np.arange(n_out, dtype=np.float64) / rate_scale
        valid = t_query <= (len(y) - 1)
        f_interp = interpolate.CubicSpline(t_in, y, extrapolate=False)
        y = np.nan_to_num(f_interp(t_query[valid]), nan=0.0)

    sig_pow = float(np.mean(tx[GUARD_LEAD : -int(0.05 * FS)] ** 2) + 1e-12)
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    w = rng.standard_normal(len(y))
    b_p, a_p = signal.butter(1, 800.0 / (FS / 2), btype="lowpass")
    p = signal.lfilter(b_p, a_p, rng.standard_normal(len(y)))
    p /= float(np.std(p) + 1e-12)
    noise = 0.707 * w + 0.707 * p
    noise *= math.sqrt(noise_pow) / (float(np.std(noise)) + 1e-12)
    y = y + noise

    if add_desk_knock:
        k_pos = len(y) // 2
        k_len = int(0.004 * FS)
        knock = rng.standard_normal(k_len) * signal.windows.hann(k_len)
        knock *= 3.0 * math.sqrt(sig_pow) / (float(np.std(knock)) + 1e-12)
        y[k_pos : k_pos + k_len] += knock

    return y


def _unit_test_rs_erasures() -> None:
    rs = get_rs(64)
    rng = np.random.default_rng(2026)
    for blen in (40, 120, 191):
        msg = bytes(rng.integers(0, 256, size=blen, dtype=np.uint8).tolist())
        cw = rs.encode_block(msg)
        for v, e in ((0, 32), (24, 20), (44, 10), (64, 0)):
            bad = bytearray(cw)
            idxs = rng.choice(len(cw), size=v + e, replace=False).tolist()
            er_pos = idxs[:v]
            err_pos = idxs[v:]
            for p in er_pos + err_pos:
                bad[p] ^= int(rng.integers(1, 256))
            dec, n_fix, n_er = rs.decode_block(bytes(bad), erase_pos=er_pos)
            assert dec == msg and n_fix == v + e and n_er == v, f"RS failed blen={blen} v={v} e={e}"


def _unit_test_clip_only_gate() -> None:
    """Verify strict RAM-only UTF-8 clipboard enforcement rejects files and binary payloads."""
    cp_t = PROFILE_DEFAULT_CP["linein-max"]
    for fname in (CLIP_FILENAME, "__clip__.code.py.txt"):
        good_text = f"wireclip hello 🌍 ({fname})"
        wav_ok, _ = encode_bytes_to_audio(
            good_text.encode("utf-8"), profile_name="linein-max", n_cp=cp_t, stereo=True, filename=fname, warm_wake=True
        )
        dec_ok, st_ok = decode_audio_to_bytes(wav_ok)
        assert validate_clip_payload(dec_ok, st_ok) == good_text

    # Non-clip filename must be rejected
    wav_file, _ = encode_bytes_to_audio(
        b"should not write to disk", profile_name="linein-max", n_cp=cp_t, stereo=True, filename="secret.md", warm_wake=True
    )
    dec_file, st_file = decode_audio_to_bytes(wav_file)
    try:
        validate_clip_payload(dec_file, st_file)
        raise AssertionError("Non-clip filename was not rejected!")
    except ValueError:
        pass

    # Non-UTF-8 binary disguised as __clip__.txt must be rejected
    wav_bin, _ = encode_bytes_to_audio(
        b"\x89PNG\r\n\x1a\n\xff\xfe\xfd", profile_name="linein-max", n_cp=cp_t, stereo=True, filename=CLIP_FILENAME, warm_wake=True
    )
    dec_bin, st_bin = decode_audio_to_bytes(wav_bin)
    try:
        validate_clip_payload(dec_bin, st_bin)
        raise AssertionError("Non-UTF-8 binary payload was not rejected!")
    except ValueError:
        pass


def _unit_test_pas_shannon_v1() -> None:
    """Verify pas-shannon (id=15) CP=16 header, Cauchy 2-CW + corrupt-parity + multi-stripe outer code, and cal JSON hot-load."""
    prof = PROFILES["pas-shannon"]
    assert prof.id == 15 and prof.rs_nsym == 0 and prof.pas_mode == "64m"
    assert prof.bin_lo == 4 and prof.bin_hi == 488 and prof.pilot_step == 64

    # 1) CP=16 (cp_id=7) + prof.id=15 HEADER_V1 roundtrip
    hdr35 = pack_header(prof, CODEC_ZSTD, 123_456, 98_765, n_cp=16 * RATE_MULT, stereo=True, named=True)
    dec_h = unpack_header(hdr35)
    assert dec_h["profile"].id == 15 and dec_h["n_cp"] == 16 * RATE_MULT and dec_h["stereo"] and dec_h["named"]

    # 2) Strict 1-to-1 CW byte-alignment + 2-CW erasure + silent corrupt parity fallback + multi-stripe (>240 data CWs)
    rng = np.random.default_rng(20261222)
    info_1 = _pas_outer_layout(prof, 410_000)
    assert info_1["k_data_cws"] >= 51 and info_1["n_par"] == 2
    blob = rng.bytes(410_000)
    bits_tx, _ = _pas_outer_encode_bits(blob, prof)
    k_cw = info_1["k_info_cw"]
    n_cws = info_1["n_cws"]
    assert len(bits_tx) == n_cws * k_cw

    # 0 erasures
    rec0, nrec0, ner0, _ = _pas_outer_decode_bits(bits_tx, np.zeros(len(bits_tx), dtype=bool), prof, len(blob))
    assert rec0 == blob and nrec0 == 0 and ner0 == 0

    # 2 totally wiped data CWs (flips all bits + marks erased)
    bits_bad2 = bits_tx.copy()
    er_bad2 = np.zeros(len(bits_tx), dtype=bool)
    for kill in (5, 37):
        sl = slice(kill * k_cw, (kill + 1) * k_cw)
        bits_bad2[sl] ^= 1
        er_bad2[sl] = True
    rec2, nrec2, ner2, _ = _pas_outer_decode_bits(bits_bad2, er_bad2, prof, len(blob))
    assert rec2 == blob and nrec2 == 2 and ner2 == 2

    # 1 wiped data CW + 1 silently corrupted parity CW #0 (ldpc_ok=True on corrupt parity #0 -> recovers via parity #1!)
    bits_cp = bits_tx.copy()
    er_cp = np.zeros(len(bits_tx), dtype=bool)
    sl_d = slice(12 * k_cw, 13 * k_cw)
    bits_cp[sl_d] = 0
    er_cp[sl_d] = True
    par0_idx = info_1["k_data_cws"]
    bits_cp[par0_idx * k_cw : par0_idx * k_cw + 64] ^= 1
    rec_cp, nrec_cp, ner_cp, _ = _pas_outer_decode_bits(bits_cp, er_cp, prof, len(blob))
    assert rec_cp == blob and nrec_cp == 1 and ner_cp == 1

    # Multi-stripe (>240 data CWs -> k_s + p_s <= 255)
    big_len = 245 * info_1["data_bytes_per_cw"] + 77
    info_big = _pas_outer_layout(prof, big_len)
    assert len(info_big["stripes"]) == 2 and all((k_s + p_s) <= 255 for k_s, p_s, _ in info_big["stripes"])
    big_blob = rng.bytes(big_len)
    bits_big, _ = _pas_outer_encode_bits(big_blob, prof)
    er_big = np.zeros(len(bits_big), dtype=bool)
    k0, p0, _ = info_big["stripes"][0]
    for kill in (3, k0 + p0 + 7):
        sl = slice(kill * k_cw, (kill + 1) * k_cw)
        bits_big[sl] ^= 1
        er_big[sl] = True
    rec_big, nrec_big, _, _ = _pas_outer_decode_bits(bits_big, er_big, prof, big_len)
    assert rec_big == big_blob and nrec_big == 2

    # Real C PasLdpcV1 -> ldpc_ok erasure flags -> Cauchy GF(2^8) 2-CW end-to-end recovery check
    lay_c = _pas_packet_layout(prof, stereo=True, rs_stream_len=len(blob))
    X_c = _pas_encode_symbols(bits_tx, lay_c)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for bi_c, (ix_c, perm_c, al_c) in enumerate(zip(lay_c["car_idxs"], lay_c["perms"], lay_c["alloc"])):
        blk_c = np.empty((X_c.shape[0], len(ix_c), 2), dtype=np.float64)
        blk_c[:, :, 0] = X_c[:, ix_c].real / inv_s2
        blk_c[:, :, 1] = X_c[:, ix_c].imag / inv_s2
        v_c = blk_c.reshape(-1)
        for kill_cw in (7, 41):
            sl_c = perm_c[kill_cw * al_c : (kill_cw + 1) * al_c]
            v_c[sl_c] += rng.normal(0.0, 2.0, size=len(sl_c))
        blk2_c = v_c.reshape(X_c.shape[0], len(ix_c), 2)
        X_c[:, ix_c] = (blk2_c[:, :, 0] + 1j * blk2_c[:, :, 1]) * inv_s2
    X_c = X_c + (rng.normal(0.0, math.sqrt(0.5e-7), X_c.shape) + 1j * rng.normal(0.0, math.sqrt(0.5e-7), X_c.shape))
    nv_c = np.full(X_c.shape, 10.0 ** (-72.0 / 10.0), dtype=np.float64)
    b_ldpc, _, _, er_ldpc, _, ok_ldpc, _ = _pas_decode_symbols(X_c, nv_c, lay_c, max_iter=30)
    assert ok_ldpc == lay_c["n_cws"] - 2
    rec_ldpc, nrec_ldpc, ner_ldpc, _ = _pas_outer_decode_bits(b_ldpc, er_ldpc, prof, len(blob))
    assert rec_ldpc == blob and nrec_ldpc == 2 and ner_ldpc == 2

    # 3) cal_pas JSON parsing (both top-level and nested sweep-analyze best_linear_drive format)
    b64_ov = [[4, 32, 2.5], [32, 240, 6.0], [240, 488, 4.8]]
    _, _, _, out_top, cp_top, _, _, rms_top = _apply_cal_pas_dict(
        {"pas_bands_64m": b64_ov, "n_cp": 32 * RATE_MULT, "tx_rms_dbfs": -15.0},
        _PAS_BANDS_4M, _PAS_BANDS_TURBO, _PAS_BANDS_16M_48K, _PAS_BANDS_SHANNON_48K,
        64 * RATE_MULT, N_FFT, 64, -15.5,
    )
    assert out_top == ((4, 32, 2.5), (32, 240, 6.0), (240, 488, 4.8)) and cp_top == 32 * RATE_MULT and rms_top == -15.0
    _, _, _, out_nest, _, _, _, _ = _apply_cal_pas_dict(
        {"best_linear_drive": {"pas_bands_64m": b64_ov}},
        _PAS_BANDS_4M, _PAS_BANDS_TURBO, _PAS_BANDS_16M_48K, _PAS_BANDS_SHANNON_48K,
        64 * RATE_MULT, N_FFT, 64, -15.5,
    )
    assert out_nest == out_top

    # 4) v1.1a+ pas-256m (id=16, HEADER_V3, N_FFT=8192 @ 48k, CP=128, AIC pilot + exact-int band alloc + 251+4 Cauchy)
    p256 = PROFILES["pas-256m"]
    exp_nfft_256 = 8192 if FS == 48_000 else (2048 * RATE_MULT)
    assert p256.id == 16 and p256.rs_nsym == 0 and p256.pas_mode == "256m" and p256.n_fft == exp_nfft_256
    hdr_v3 = pack_header(
        p256, CODEC_ZSTD, 1_005_237, 251_000, n_cp=64 * RATE_MULT,
        stereo=True, named=True, aic_pilot=True, short_tail=True,
    )
    dec_v3 = unpack_header(hdr_v3)
    assert (
        dec_v3["header_ver"] == HEADER_V3
        and dec_v3["profile"].id == 16
        and dec_v3["profile"].n_fft == exp_nfft_256
        and dec_v3["n_cp"] == 64 * RATE_MULT
        and dec_v3["stereo"] and dec_v3["named"]
        and dec_v3["aic_pilot"] and dec_v3["short_tail"]
        and dec_v3["raw_len"] == 1_005_237 and dec_v3["comp_len"] == 251_000
    )
    _, alloc256, _, codec256 = _pas_band_specs(p256)
    assert sum(alloc256) == 8192 and codec256.m_code == 8192
    lay256 = _pas_outer_layout(p256, 1_250_000)
    assert len(lay256["stripes"]) == 1 and lay256["n_par"] == 2 and lay256["n_cws"] <= 255

    # 5) v2.0 pas-mlc (id=17, HEADER_V3 dual-granularity N=8192 M_CW=16384 vs N=2048 M_CW=9216, notch & Chase-1!)
    pmlc = PROFILES["pas-mlc"]
    assert pmlc.id == 17 and pmlc.rs_nsym == 0 and pmlc.pas_mode == "mlc"
    for nf_t, exp_mc, exp_nb, exp_notch in [
        (8192, 16384, 64, _PAS_MLC_NOTCH_8192 if FS == 48_000 else ()),
        (2048,  9216, 36, _PAS_MLC_NOTCH_2048 if FS == 48_000 else ()),
    ]:
        pr_t = _resolve_mlc_profile(pmlc, nf_t)
        assert pr_t.n_fft == nf_t and pr_t.notched_bins == exp_notch
        # Confirm zero pilot/notch overlap & notched bins excluded from data_bins
        assert len(np.intersect1d(pr_t.pilot_bins, np.array(pr_t.notched_bins, dtype=np.int32))) == 0
        assert len(np.intersect1d(pr_t.data_bins, np.array(pr_t.notched_bins, dtype=np.int32))) == 0
        h_mlc = pack_header(
            pr_t, CODEC_LZMA, 1_005_237, 195_836, n_cp=128 * RATE_MULT,
            stereo=True, named=True, aic_pilot=True, short_tail=True,
        )
        d_mlc = unpack_header(h_mlc)
        assert (
            d_mlc["header_ver"] == HEADER_V3
            and d_mlc["profile"].id == 17
            and d_mlc["profile"].n_fft == nf_t
            and d_mlc["profile"].notched_bins == exp_notch
            and d_mlc["aic_pilot"] and d_mlc["short_tail"]
        )
        _, al_m, bs_m, cd_m = _pas_band_specs(pr_t)
        assert sum(al_m) == exp_mc and cd_m.m_code == exp_mc and sum(x[0] for x in bs_m) == exp_nb

    # Verify exact 15+1 short-burst & 202+3 long-burst Cauchy layouts + Bresenham maxHit<=2 + M=8 SLM!
    p_mlc_l = _resolve_mlc_profile(pmlc, 8192)
    p_mlc_s = _resolve_mlc_profile(pmlc, 2048)
    ol_l = _pas_outer_layout(p_mlc_l, 5_000_032)
    assert len(ol_l["stripes"]) == 1 and ol_l["k_data_cws"] == 202 and ol_l["n_par"] == 3
    ol_s = _pas_outer_layout(p_mlc_s, 195_868)
    assert len(ol_s["stripes"]) == 1 and ol_s["k_data_cws"] == 15 and ol_s["n_par"] == 1
    # Verify Bresenham cross-band synchronized time-localized mapping guarantees <=2 CWs hit by ANY single dead symbol!
    lay_5m = _pas_packet_layout(p_mlc_l, stereo=True, rs_stream_len=5_000_032)
    for s_chk in (0, 1, 50, 104, lay_5m["n_syms"] - 1):
        touched_cws: set[int] = set()
        for bi_c, ix_c in enumerate(lay_5m["car_idxs"]):
            sym_sl = 4 * len(ix_c)
            al_c = lay_5m["alloc"][bi_c]
            need_c = lay_5m["n_cws"] * al_c
            p_act = lay_5m["perms"][bi_c][:need_c]
            in_sym = np.flatnonzero((p_act >= s_chk * sym_sl) & (p_act < (s_chk + 1) * sym_sl))
            for idx_p in in_sym:
                touched_cws.add(int(idx_p) // al_c)
        assert len(touched_cws) <= 2, f"Time-localized CW bleed >2 at sym {s_chk}: {touched_cws}"
    slm_l = _mlc_slm_tables(p_mlc_l)
    assert slm_l is not None and np.allclose(slm_l[0] @ slm_l[0].T, 8.0 * np.eye(8))

    # End-to-end _pas_decode_symbols Chase-1 salvage (1-slip on data CW 1, 2-slip on data CW 2, AND 1-slip on PARITY CW!)
    blob_m = rng.bytes(80_000)
    bits_m, _ = _pas_outer_encode_bits(blob_m, p_mlc_s)
    lay_m = _pas_packet_layout(p_mlc_s, stereo=True, rs_stream_len=len(blob_m))
    X_m = _pas_encode_symbols(bits_m, lay_m)
    cd_s = lay_m["codec"]
    s2_m = np.full(X_m.shape, 10.0 ** (-78.0 / 10.0), dtype=np.float64)
    X_n = X_m + (rng.normal(0.0, math.sqrt(0.5 * 10.0 ** (-78.0 / 10.0)), X_m.shape)
                 + 1j * rng.normal(0.0, math.sqrt(0.5 * 10.0 ** (-78.0 / 10.0)), X_m.shape))
    # Inject deterministic Stage-2 boundary slips (+4.18*d_scale) on data CW 1 (1 slip), CW 2 (2 slips), AND parity CW (1 slip)!
    par_ci = lay_m["n_cws"] - 1
    bi_inj = 2
    ix_inj = lay_m["car_idxs"][bi_inj]
    al_inj = lay_m["alloc"][bi_inj]
    perm_inj = lay_m["perms"][bi_inj]
    ds_inj = float(cd_s.bands[bi_inj]["d_scale"])
    inv_s2_m = 1.0 / math.sqrt(2.0)
    blk_m = np.empty((X_n.shape[0], len(ix_inj), 2), dtype=np.float64)
    blk_m[:, :, 0] = X_n[:, ix_inj].real / inv_s2_m
    blk_m[:, :, 1] = X_n[:, ix_inj].imag / inv_s2_m
    flat_m = blk_m.reshape(-1)
    for ci_i, offs in ((1, [100]), (2, [100, 900]), (par_ci, [250])):
        for off_s in offs:
            p_idx = int(perm_inj[ci_i * al_inj + off_s])
            ai = int(round(flat_m[p_idx] / ds_inj))
            flat_m[p_idx] = (ai + (4.18 if ai < 0 else -4.18)) * ds_inj
    blk2_m = flat_m.reshape(X_n.shape[0], len(ix_inj), 2)
    X_n[:, ix_inj] = (blk2_m[:, :, 0] + 1j * blk2_m[:, :, 1]) * inv_s2_m
    frz_m: dict[int, tuple] = {}
    diag_m: dict = {}
    bm_dec, _, _, er_m, _, ok_m, _ = _pas_decode_symbols(X_n, s2_m, lay_m, max_iter=100, frozen_cws=frz_m, diag_out=diag_m)
    assert ok_m == lay_m["n_cws"] and diag_m.get("chase1_salvaged", 0) >= 3 and len(frz_m) == lay_m["n_cws"]
    hist_m = diag_m.get("chase1_band_hist")
    assert isinstance(hist_m, list) and len(hist_m) == len(cd_s.bands) and hist_m[bi_inj] >= 4
    # Re-decode with ALL CWs frozen -> verify Chase-1 salvage count & band histogram survive skip_mask!
    diag_m2: dict = {}
    _, _, _, _, _, ok_m2, _ = _pas_decode_symbols(X_n, s2_m, lay_m, max_iter=100, frozen_cws=frz_m, diag_out=diag_m2)
    assert ok_m2 == lay_m["n_cws"] and diag_m2.get("chase1_band_hist") == hist_m and diag_m2.get("chase1_salvaged") == diag_m["chase1_salvaged"]
    # Verify C99 pthread Kaiser-sinc mono & stereo warper parity (< 1e-12 vs NumPy reference)
    x_w = rng.standard_normal((2048, 2))
    tq_w = np.clip(np.arange(1900, dtype=np.float64) * 1.00019 + 12.37, 0.0, 2046.0)
    y_w_c = _resample_poly_sinc_stereo(x_w, tq_w)
    y_w_m = _resample_poly_sinc(x_w[:, 0], tq_w)
    y_w_ref0 = _resample_poly_sinc_numpy(x_w[:, 0], tq_w)
    y_w_ref1 = _resample_poly_sinc_numpy(x_w[:, 1], tq_w)
    assert float(np.max(np.abs(y_w_m - y_w_ref0))) < 1e-12
    assert float(np.max(np.abs(y_w_c[:, 0] - y_w_ref0))) < 1e-12 and float(np.max(np.abs(y_w_c[:, 1] - y_w_ref1))) < 1e-12
    rec_m, nrec_m, _, _ = _pas_outer_decode_bits(bm_dec, er_m, p_mlc_s, len(blob_m))
    assert rec_m == blob_m and nrec_m == 0
    # Verify an unrecoverable 5-slip on the PARITY CW is rejected by CRC-32 and NEVER frozen!
    X_badp = X_m.copy()
    blk_bp = np.empty((X_badp.shape[0], len(ix_inj), 2), dtype=np.float64)
    blk_bp[:, :, 0] = X_badp[:, ix_inj].real / inv_s2_m
    blk_bp[:, :, 1] = X_badp[:, ix_inj].imag / inv_s2_m
    flat_bp = blk_bp.reshape(-1)
    for off_s in (50, 150, 250, 350, 450):
        p_idx = int(perm_inj[par_ci * al_inj + off_s])
        ai = int(round(flat_bp[p_idx] / ds_inj))
        flat_bp[p_idx] = (ai + (4.5 if ai < 0 else -4.5)) * ds_inj
    blk_bp2 = flat_bp.reshape(X_badp.shape[0], len(ix_inj), 2)
    X_badp[:, ix_inj] = (blk_bp2[:, :, 0] + 1j * blk_bp2[:, :, 1]) * inv_s2_m
    frz_bp: dict[int, tuple] = {}
    _, _, _, er_bp, _, ok_bp, _ = _pas_decode_symbols(X_badp, s2_m, lay_m, max_iter=100, frozen_cws=frz_bp)
    er_bp_par = bool(er_bp[par_ci]) if (er_bp.ndim == 1 and len(er_bp) == lay_m["n_cws"]) else bool(er_bp[par_ci * cd_s.k_info_cw])
    assert ok_bp == lay_m["n_cws"] - 1 and (par_ci not in frz_bp) and er_bp_par
    # Verify delay-de-rotated SavGol notch masking blocks a huge +60 dB in-notch spur with < -100 dB smear!
    k_nt = p_mlc_l.active_bins.astype(np.float64)
    H_clean_nt = np.exp(-1j * 2.0 * math.pi * 0.35 * k_nt / 8192.0)
    H_spur_nt = H_clean_nt.copy()
    H_spur_nt[p_mlc_l.notched_local_idx] += 10.0 + 7.0j
    H_sm_nt = _smooth_channel_savgol(H_spur_nt, k_nt, win=35, notched_local=p_mlc_l.notched_local_idx)
    max_smear = float(np.max(np.abs(H_sm_nt[p_mlc_l.data_local_idx] - H_clean_nt[p_mlc_l.data_local_idx])))
    assert max_smear < 1e-6, f"SavGol smeared in-notch spur onto active bins: {max_smear:.3e}"
    # Verify --cal-pas MLC JSON override helper
    b8_ov, b2_ov, cp_mo, rms_mo, pkl_mo, pkr_mo, nf_mo, sig_mo = _apply_cal_mlc_dict(
        {"pas_mlc_tx_rms_dbfs": -13.2, "pas_mlc_pk4_l_dbfs": -0.70, "pas_mlc_pk4_r_dbfs": -1.20, "pas_mlc_n_fft": 2048},
        _PAS_MLC_BANDS_8192, _PAS_MLC_BANDS_2048, 128 * RATE_MULT, -14.1, -1.75, -1.75, None, 0.646,
    )
    assert rms_mo == -13.2 and pkl_mo == -0.70 and pkr_mo == -1.20 and nf_mo == 2048 and sig_mo == 0.646 and b8_ov == _PAS_MLC_BANDS_8192 and b2_ov == _PAS_MLC_BANDS_2048
    # Verify mid-size p_s >= 3 Cauchy margin (2.50 MB -> 101+3=104, 5.00 MB -> 202+3=205, 1.005 MB -> 15+1=16)
    o_25m = _pas_outer_layout(p_mlc_l, 2_500_032)
    o_50m = _pas_outer_layout(p_mlc_l, 5_000_032)
    o_1m = _pas_outer_layout(p_mlc_s, 195_868)
    assert o_25m["k_data_cws"] == 101 and o_25m["n_par"] == 3 and o_25m["n_cws"] == 104
    assert o_50m["k_data_cws"] == 202 and o_50m["n_par"] == 3 and o_50m["n_cws"] == 205
    assert o_1m["k_data_cws"] == 15 and o_1m["n_par"] == 1 and o_1m["n_cws"] == 16
    # Verify 2x 1024->2048 MIMO interpolation masks bin-453 spur (< -100 dB smear onto active bins)
    tb1_t = np.arange(4, 472, dtype=np.int32)
    H_clean1 = np.exp(-1j * 2.0 * math.pi * 12.3 * tb1_t / 1024.0)
    H_spur1 = H_clean1.copy()
    H_spur1[453 - 4] += 10.0 + 7.0j
    HLL_2t, _, _, _ = _interp_h_1024_to_2048_mimo(
        H_spur1, H_spur1 * 1e-3, H_spur1 * 1e-3, H_spur1,
        tb1_t, p_mlc_s.active_bins, notched_bins_2=p_mlc_s.notched_bins, scale_mag=1.0,
    )
    H_ref2 = np.exp(-1j * 2.0 * math.pi * 12.3 * p_mlc_s.active_bins / 2048.0)
    assert float(np.max(np.abs(HLL_2t[p_mlc_s.data_local_idx] - H_ref2[p_mlc_s.data_local_idx]))) < 1e-6
    # Verify mono guard on pas-mlc (id=17) across TX encode & RX header unpack
    for _fn_mono in (
        lambda: encode_bytes_to_audio(b"mono-guard-test", profile_name="pas-mlc", stereo=False),
        lambda: unpack_header(
            pack_header(p_mlc_l, CODEC_RAW, 1024, 1024, n_cp=128 * RATE_MULT, stereo=False, aic_pilot=False, short_tail=True)
        ),
    ):
        try:
            _fn_mono()
            raise AssertionError("pas-mlc mono guard failed to raise ValueError")
        except ValueError as exc_m:
            assert "pas-mlc requires stereo=True" in str(exc_m), f"Unexpected mono guard msg: {exc_m}"

    # Verify FL4 wire-compat: V1/V2/V3 id=16 & id=17 round-trip AND unknown ver=4 rejection!
    h_v1 = pack_header(PROFILES["desk"], CODEC_ZSTD, 2048, 1024, n_cp=128 * RATE_MULT, stereo=False)
    h_v2 = pack_header(PROFILES["desk"], CODEC_ZSTD, 2048, 1024, n_cp=128 * RATE_MULT, stereo=False, custom_band=True)
    h_v3_16 = pack_header(PROFILES["pas-256m"], CODEC_RAW, 4096, 4096, n_cp=128 * RATE_MULT, stereo=True, aic_pilot=True)
    h_v3_17 = pack_header(p_mlc_l, CODEC_ZSTD, 8192, 4096, n_cp=128 * RATE_MULT, stereo=True, aic_pilot=True, short_tail=True)
    assert unpack_header(h_v1)["header_ver"] == HEADER_V1 and unpack_header(h_v2)["header_ver"] == HEADER_V2
    u_16 = unpack_header(h_v3_16)
    u_17 = unpack_header(h_v3_17)
    assert u_16["header_ver"] == HEADER_V3 and u_16["profile"].id == 16
    assert u_17["header_ver"] == HEADER_V3 and u_17["profile"].id == 17 and u_17["short_tail"] is True
    body_v4 = HEADER_MAGIC + bytes([(4 << 4)]) + b"\x00" * 10
    hdr15_v4 = body_v4 + struct.pack(">H", zlib.crc32(body_v4) & 0xFFFF)
    cw35_v4 = get_rs(HEADER_RS_NSYM).encode_block(hdr15_v4)
    raw_v4 = bytes(a ^ b for a, b in zip(cw35_v4, _prbs_bytes(len(cw35_v4), seed=0x48445231)))
    try:
        unpack_header(raw_v4)
        raise AssertionError("ver=4 header was not rejected")
    except ValueError as exc_v4:
        assert "Unsupported header version=4" in str(exc_v4), f"Unexpected ver=4 msg: {exc_v4}"

    # Verify FL3: concurrent multi-thread _ensure_ess_slots() + packed n_cws=1 inline decode & <= 10 MB ESS RAM!
    cd_l = lay_l["codec"] if "lay_l" in locals() else _pas_band_specs(p_mlc_l)[3]
    assert cd_l.ess_allocated_bytes() <= 10_000_000, f"FL3 ESS RAM {cd_l.ess_allocated_bytes()} > 10 MB"
    rng_fl = np.random.default_rng(0xF13F11)
    ib_l1 = rng_fl.integers(0, 2, size=(1, cd_l.k_info_cw), dtype=np.uint8)
    x_l1 = cd_l.encode_cws_batch(ib_l1)
    y_l1 = (x_l1 + rng_fl.normal(0.0, 1e-4, size=x_l1.shape)).astype(np.float32)
    s2_l1 = np.full_like(y_l1, 1e-8, dtype=np.float32)
    ref_l1 = np.packbits(ib_l1[0])
    ib_s1 = rng_fl.integers(0, 2, size=(1, cd_s.k_info_cw), dtype=np.uint8)
    x_s1 = cd_s.encode_cws_batch(ib_s1)
    y_s1 = (x_s1 + rng_fl.normal(0.0, 1e-4, size=x_s1.shape)).astype(np.float32)
    s2_s1 = np.full_like(y_s1, 1e-8, dtype=np.float32)
    ref_s1 = np.packbits(ib_s1[0])
    fl3_errs: list[BaseException] = []

    def _fl3_worker(tid: int) -> None:
        try:
            for r_i in range(4):
                if (tid + r_i) & 1:
                    out_p, _, st0_p, st1_p, ee_p, _, co_p, _, _, _ = cd_l.decode_cws_packed_batch_diag(
                        y_l1, s2_l1, crc_mode=0, n_threads=1, need_xhat=False
                    )
                    assert int(st0_p[0]) > 0 and int(st1_p[0]) > 0 and int(ee_p[0]) == 0 and int(co_p[0]) == 2
                    assert np.array_equal(out_p[0], ref_l1)
                else:
                    out_p, _, st0_p, st1_p, ee_p, _, co_p, _, _, _ = cd_s.decode_cws_packed_batch_diag(
                        y_s1, s2_s1, crc_mode=0, n_threads=1, need_xhat=False
                    )
                    assert int(st0_p[0]) > 0 and int(st1_p[0]) > 0 and int(ee_p[0]) == 0 and int(co_p[0]) == 2
                    assert np.array_equal(out_p[0], ref_s1)
        except BaseException as exc_t:
            fl3_errs.append(exc_t)

    fl3_threads = [threading.Thread(target=_fl3_worker, args=(ti,)) for ti in range(8)]
    for th in fl3_threads:
        th.start()
    for th in fl3_threads:
        th.join()
    assert not fl3_errs, f"FL3 concurrent view decode error: {fl3_errs[0]}"
    assert cd_l.ess_allocated_bytes() <= 10_000_000

    # Verify FL1: <= 20 MB tracemalloc peak inside _pas_decode_symbols (need_xhat=False) on real 5.00 MB pas-mlc!
    import tracemalloc as _tm
    framed_5m = rng_fl.bytes(5_000_032)
    lay_5m = _pas_packet_layout(p_mlc_l, True, len(framed_5m))
    bits_5m, _ = _pas_outer_encode_bits(framed_5m, p_mlc_l)
    X_5m = _pas_encode_symbols(bits_5m, lay_5m)
    s2_5m = 10.0 ** (-78.0 / 10.0)
    eq_5m = X_5m + (rng_fl.standard_normal(X_5m.shape) + 1j * rng_fl.standard_normal(X_5m.shape)) * math.sqrt(s2_5m / 2.0)
    nv_5m = np.full(X_5m.shape, s2_5m, dtype=np.float64)
    frz_5m: dict[int, tuple] = {}
    _tm.start()
    try:
        b5_dec, r5_dec, c5_dec, er5_dec, xh5_dec, ok5_dec, _ = _pas_decode_symbols(
            eq_5m, nv_5m, lay_5m, max_iter=100, frozen_cws=frz_5m, need_xhat=False
        )
        _, peak_5m = _tm.get_traced_memory()
    finally:
        _tm.stop()
    assert peak_5m <= 20_000_000, f"FL1 5.00 MB _decode_grid peak {peak_5m / 1e6:.2f} MB > 20.0 MB!"
    assert xh5_dec is None and b5_dec.ndim == 2 and r5_dec.dtype == np.float32 and er5_dec.shape == (lay_5m["n_cws"],)
    rec_5m, _, _, _ = _pas_outer_decode_bits(b5_dec, er5_dec, p_mlc_l, len(framed_5m), prbs_masks_all=lay_5m.get("prbs_masks_all"))
    assert rec_5m == framed_5m and ok5_dec >= lay_5m["n_cws"] - 3

    # Verify FL1 --diag RX 4x peak gating (default None, diag=True real float; 1x peak always populated!)
    wav_dg, _ = encode_bytes_to_audio(b"diag-peak-gate-check" * 80, profile_name="linein-max", stereo=True, warm_wake=True)
    _, st_dg0 = decode_audio_to_bytes(wav_dg, diag=False)
    _, st_dg1 = decode_audio_to_bytes(wav_dg, diag=True)
    assert st_dg0["rx_pk4_dbfs"] is None and isinstance(st_dg0["rx_peak_1x_dbfs"], float)
    assert isinstance(st_dg1["rx_pk4_dbfs"], float) and st_dg1["rx_pk4_dbfs"] >= st_dg1["rx_peak_1x_dbfs"] - 0.1


def _unit_test_v21b_source_router_and_delta() -> None:
    """Verify v2.1b Classical Rate-Aware Source Router, clean public dict integrity,
    ctypes libzstd interop, legacy zlib/zstd RX compat, HEADER_V3._resv FL2 rolling delta,
    and Guardrail #1 DeltaBaseCache non-mutation & mismatch safety."""
    rng_v = np.random.default_rng(0x21B02026)

    # 1. Entropy gate: H0 > 7.90 b/B -> immediate CODEC_RAW (skips zstd & lzma!)
    raw_hi = rng_v.bytes(65_536)
    assert _shannon_entropy_sample(raw_hi) > ENTROPY_RAW_CUTOFF_BPB
    t0_e = time.perf_counter()
    c_hi, b_hi = compress_payload(raw_hi)
    dt_hi_ms = (time.perf_counter() - t0_e) * 1000.0
    assert c_hi == CODEC_RAW and b_hi == raw_hi and dt_hi_ms < 50.0, f"Entropy gate failed: c={c_hi} dt={dt_hi_ms:.1f}ms"
    assert decompress_payload(c_hi, b_hi) == raw_hi

    # 2. Pinned clean public dict integrity + <= 150 KiB routing + ctypes libzstd cross-interop
    src_full = Path(__file__).resolve().read_bytes()
    s16k = src_full[:16_384]
    dstate = _load_verified_code_dict(require=True)
    assert dstate is not None and dstate["dict_id"] == ZSTD_DICT_ID and dstate["sha256"] == ZSTD_DICT_SHA256
    c_16k, b_16k = compress_payload(s16k)
    assert c_16k == CODEC_ZSTD and _zstd_frame_dict_id(b_16k) == ZSTD_DICT_ID
    assert len(b_16k) < len(_zstd_compress_plain(s16k)), "Pinned public dict did not beat plain zstd-19 on 16 KB code!"
    assert decompress_payload(CODEC_ZSTD, b_16k) == s16k

    # Cross-check ctypes libzstd backend parity if libzstd is installed
    clib = _get_ctypes_zstd()
    if clib is not None:
        assert clib.get_dict_id_from_dict(dstate["raw"]) == ZSTD_DICT_ID
        assert clib.get_dict_id_from_frame(b_16k) == ZSTD_DICT_ID
        dd_c = clib.create_ddict(dstate["raw"])
        try:
            assert clib.decompress_with_ddict(b_16k, dd_c) == s16k
        finally:
            clib.lib.ZSTD_freeDDict(dd_c)
        cd_c = clib.create_cdict(dstate["raw"], level=19)
        try:
            b_16k_c = clib.compress_with_cdict(s16k, cd_c)
        finally:
            clib.lib.ZSTD_freeCDict(cd_c)
        assert decompress_payload(CODEC_ZSTD, b_16k_c) == s16k

    # 3. Legacy plain zstd (dict_id == 0) + legacy zlib RX + unknown dict_id rejection
    z_plain = _zstd_compress_plain(s16k)
    assert _zstd_frame_dict_id(z_plain) == 0 and decompress_payload(CODEC_ZSTD, z_plain) == s16k
    z_lib = zlib.compress(s16k, level=9)
    assert decompress_payload(CODEC_ZLIB, z_lib) == s16k
    # Craft valid zstd frame with unknown dict_id (replace 4-byte little-endian dict_id in b_16k frame header!)
    b_bad_did = bytearray(b_16k)
    did_pos = b_16k.find(struct.pack("<I", ZSTD_DICT_ID))
    assert did_pos >= 5
    b_bad_did[did_pos : did_pos + 4] = struct.pack("<I", 0x13572468)
    try:
        decompress_payload(CODEC_ZSTD, bytes(b_bad_did))
        raise AssertionError("Unknown zstd dict_id was not rejected")
    except ValueError as exc_did:
        assert "Unknown zstd dictionary ID" in str(exc_did), f"Unexpected dict_id msg: {exc_did}"

    # 4. > 150 KiB routing -> direct single-pass lzma-6 (never zlib on TX!)
    s451 = src_full[:451_000]
    c_451, b_451 = compress_payload(s451)
    assert c_451 == CODEC_LZMA and decompress_payload(c_451, b_451) == s451
    for probe_b in (b"short text " * 8, s16k, s451):
        c_p, _ = compress_payload(probe_b)
        assert c_p != CODEC_ZLIB, "TX must never emit CODEC_ZLIB in v2.1b!"

    # 5. FL2 Zero-Header Rolling Delta (HEADER_V3._resv strictly 15 B + 50 B edit on 451 KB < 100 B, > 4,500x!)
    edit_pos = 220_000
    s451_v2 = s451[:edit_pos] + (b" " * 25 + b"# v2.1b_delta_edit_50B\n  ") + s451[edit_pos + 50 :]
    assert len(s451_v2) == len(s451)
    c_d, b_d = compress_payload(s451_v2, delta_base=s451)
    assert c_d == CODEC_ZSTD_DELTA and len(b_d) < 100, f"FL2 50B delta expected <100 B, got {len(b_d)} B (c={c_d})"
    assert len(s451_v2) / float(len(b_d)) > 4500.0
    p1_hex = hashlib.sha256(s451).digest()[:DELTA_PREFIX_BYTES].hex()
    tag1 = hashlib.sha256(s451).digest()[0] & 0x7F
    assert b_d[:DELTA_PREFIX_BYTES].hex() == p1_hex
    assert decompress_payload(CODEC_ZSTD_DELTA, b_d, delta_base=s451, expected_base_tag=tag1) == s451_v2
    if clib is not None:
        assert clib.decompress_raw_dict(b_d[DELTA_PREFIX_BYTES:], s451) == s451_v2
    # Guard against C pointer aliasing when re-sending identical Python bytes object (data is base_bytes)
    c_same, b_same = compress_payload(s451, delta_base=s451)
    assert c_same == CODEC_ZSTD_DELTA and len(b_same) < 120, f"FL2 identical-obj bloat: {len(b_same)} B (c={c_same})"
    assert decompress_payload(CODEC_ZSTD_DELTA, b_same, delta_base=s451, expected_base_tag=tag1) == s451
    # Guard against unrelated self-compressible payloads falsely triggering FL2 delta short-circuit!
    for _lbl_u, _pay_u in (
        ("50K_zeros", b"A" * 50_000),
        ("94K_json", ("[" + ",".join(f'{{"id":{i},"k":"val_{i:04d}","ok":true}}' for i in range(1300)) + "]").encode()),
        ("291K_json", ("[" + ",".join(f'{{"id":{i},"k":"val_{i:04d}","ok":true}}' for i in range(4000)) + "]").encode()),
        ("239K_csv", ("col_a,col_b,col_c,col_d\n" + "".join(f"{i},item_{i%97},123.45,true\n" for i in range(4500))).encode()),
    ):
        _c_cold, _b_cold = compress_payload(_pay_u)
        _c_unr, _b_unr = compress_payload(_pay_u, delta_base=s451)
        assert _c_unr != CODEC_ZSTD_DELTA, f"Unrelated {_lbl_u} emitted bogus CODEC_ZSTD_DELTA ({len(_b_unr)} B vs cold {len(_b_cold)} B)"
        assert len(_b_unr) <= len(_b_cold), f"Unrelated {_lbl_u} bloated: {len(_b_unr)} B > cold {len(_b_cold)} B"
        assert decompress_payload(_c_unr, _b_unr, delta_base=s451) == _pay_u

    # Verify HEADER_V3._resv delta signaling (strictly 15 data bytes / 35 RS bytes) & mismatch guards
    p_mlc_s = _resolve_mlc_profile(PROFILES["pas-mlc"], 2048 * RATE_MULT)
    h_del = pack_header(
        p_mlc_s, CODEC_ZSTD_DELTA, len(s451_v2), len(b_d),
        n_cp=64 * RATE_MULT, stereo=True, aic_pilot=True, short_tail=True, delta_base_tag=tag1,
    )
    assert len(h_del) == HEADER_TOTAL_BYTES
    u_del = unpack_header(h_del)
    assert u_del["header_ver"] == HEADER_V3 and u_del["codec"] == CODEC_ZSTD_DELTA
    assert u_del["delta_mode"] is True and u_del["delta_base_tag"] == tag1
    assert u_del["header_resv"] == (HEADER_V3_RESV_DELTA_BIT | tag1)

    # 6. DeltaBaseCache bounded LRU + Guardrail #1 non-mutation on DeltaBaseMismatchError
    dc = DeltaBaseCache(max_entries=2, max_bytes=1_000_000)
    dc.put(b"A" * 400_000)
    dc.put(b"B" * 400_000)
    assert len(dc) == 2 and dc.total_bytes == 800_000
    dc.put(b"C" * 400_000)  # evicts A by both max_entries and max_bytes!
    assert len(dc) == 2 and dc.total_bytes == 800_000
    snap_prefs = dc.prefixes_hex()
    try:
        decompress_payload(CODEC_ZSTD_DELTA, b_d, delta_cache=dc, expected_base_tag=tag1)
        raise AssertionError("DeltaBaseMismatchError not raised on missing base")
    except DeltaBaseMismatchError as exc_dm:
        assert exc_dm.expected_prefix_hex == p1_hex and exc_dm.available_prefixes == snap_prefs
    assert dc.prefixes_hex() == snap_prefs, "DeltaBaseCache mutated on mismatch!"

    # 7. Regression guards for #124: 0xEC30A437-prefixed raw delta base, 256 MB OOM fcs ceiling, & 8T concurrent zstd
    dict_raw_v1 = dstate["raw"]
    assert dict_raw_v1[:4] == b"\x37\xa4\x30\xec"
    dict_raw_v2 = dict_raw_v1[:65_536] + (b"Z" * 50) + dict_raw_v1[65_586:]
    c_dm, b_dm = compress_payload(dict_raw_v2, delta_base=dict_raw_v1)
    assert c_dm == CODEC_ZSTD_DELTA and decompress_payload(c_dm, b_dm, delta_base=dict_raw_v1) == dict_raw_v2
    if clib is not None:
        b_dm_c = clib.compress_raw_dict(dict_raw_v2, dict_raw_v1, level=19)
        assert clib.decompress_raw_dict(b_dm_c, dict_raw_v1) == dict_raw_v2
        assert clib.decompress_raw_dict(b_dm[DELTA_PREFIX_BYTES:], dict_raw_v1) == dict_raw_v2
        # Crafted 256 MB fcs zstd frame header must be rejected before allocating!
        crafted_oom = struct.pack("<IBQ", 0xFD2FB528, 0xE0, 256 * 1024 * 1024) + b"\x00\x00\x00"
        try:
            clib.decompress_plain(crafted_oom)
            raise AssertionError("Crafted 256 MB fcs frame was not rejected by ctypes libzstd")
        except ValueError as exc_oom:
            assert "exceeds" in str(exc_oom) and "safety ceiling" in str(exc_oom)
        try:
            decompress_payload(CODEC_ZSTD, crafted_oom)
            raise AssertionError("Crafted 256 MB fcs frame was not rejected by decompress_payload")
        except ValueError as exc_oom2:
            assert "exceeds" in str(exc_oom2) and "safety ceiling" in str(exc_oom2)

    z_mt_errs: list[BaseException] = []
    def _z_mt_worker(tid: int) -> None:
        try:
            for k in range(3):
                c_t, b_t = compress_payload(s16k)
                assert c_t == CODEC_ZSTD and decompress_payload(c_t, b_t) == s16k
        except BaseException as exc_z:
            z_mt_errs.append(exc_z)
    z_ths = [threading.Thread(target=_z_mt_worker, args=(ti,)) for ti in range(8)]
    for th in z_ths:
        th.start()
    for th in z_ths:
        th.join()
    assert not z_mt_errs, f"Concurrent zstd TLS error: {z_mt_errs[0]}"


def run_selftest(bundle_zip: Optional[Path] = None) -> int:
    _unit_test_rs_erasures()
    _unit_test_clip_only_gate()
    _unit_test_pas_shannon_v1()
    _unit_test_v21b_source_router_and_delta()

    strata: list[tuple[str, bytes]] = []
    if bundle_zip and bundle_zip.exists():
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            for name in ["S1_prose.md", "S2_technical.md", "S3_torture.md"]:
                entry = f"handoff_pack/golden_eval/{name}"
                if entry in zf.namelist():
                    strata.append((name, zf.read(entry)))
    if not strata:
        strata = [
            ("S1_synthetic.md", b"# Speedcast Test\n" + b"The quick brown fox jumps over the lazy dog. " * 20),
            ("S2_synthetic.md", b"src/net/frame_codec.py:120-185 a1b2c3d4 TASK-101 QUEUE_ALPHA_MAIN\n" * 180),
        ]

    print("=" * 118)
    print(f"SPEEDCAST-MODEM v1.1a+ ({FS} Hz) — 4M/16M/64M/256M-QAM PAS-LDPC + AIC 22.5k PILOT + 187.5Hz WARP + 32t TEQ + VOLTERRA")
    print("=" * 118)
    print(f"RS(255,191) (2e+v=64): PASS | Cauchy 2-CW+MultiStripe: PASS | Clip-Only Gate: PASS | Wake+Gap: {GUARD_LEAD/FS*1000:.0f} ms | Codec: {'zstd -19' if _zstd else 'stdlib'}")
    print()

    scenarios = [
        ("Clean Digital Loopback",      "close",      60.0,     0.0, 0.00, False, None, False),
        ("Close Desk +50 PPM + RIR",    "close",      28.0,   +50.0, 1.20, False, None, False),
        ("Normal Desk +50 PPM + RIR",   "desk",       20.0,   +50.0, 1.35, False, None, False),
        ("Normal Desk -85 PPM + Knock", "desk",       20.0,   -85.0, 1.35, True,  None, False),
        ("Harsh Room +100 PPM + Knock", "robust",     14.0,  +100.0, 1.50, True,  None, False),
        ("Extreme Low-SNR +50 PPM",     "robust",     10.0,   +50.0, 1.35, False, None, False),
        ("Near-Inaudible 15-20 kHz",    "stealth",    22.0,   +50.0, 1.15, False, None, False),
        ("Cal-Band + N_cp=512 Auto-RX", "desk",       20.0,   +50.0, 1.35, True,  {"n_cp": 512, "bin_lo": 24, "bin_hi": 400, "recommended_profile": "desk"}, False),
        ("256-QAM LineIN +50ppm Gate",  "linein",     42.0,   +50.0, 0.00, False, None, False),
        ("1024-QAM LineIN -100p Gate",  "linein-max", 58.0,  -100.0, 0.00, False, None, False),
        ("Wide Drift +460ppm Rescue",   "desk",       25.0,  +460.0, 0.00, False, None, False),
        ("Extreme +3000ppm Hdr Rescue", "desk",       35.0, +3000.0, 0.00, False, None, False),
        ("256-QAM 2x2 MIMO -15dB XT",   "linein",     45.0,   +50.0, 0.00, False, None, True),
        ("1024-QAM 2x2 MIMO -15dB XT",  "linein-max", 58.0,  -100.0, 0.00, False, None, True),
        ("4096-QAM 2x2 MIMO -15dB XT",  "linein-4k",  55.0,   +50.0, 0.00, False, None, True),
        ("16384-QAM 2x2 MIMO -20dB XT", "linein-16k", 64.0,   -50.0, 0.00, False, None, True),
        ("65536-QAM 2x2 MIMO -35dB XT", "linein-64k", 58.0,   +15.0, 0.00, False, None, True),
        ("DMT-262K 2x2MIMO +24ns Jit",  "dmt",        58.0,   +19.0, 0.00, False, None, True),
        ("DMT-1M (1M-QAM!) +24ns Jit",  "dmt-1m",     61.0,   +18.0, 0.00, False, None, True),
        ("DMT-262K +USB Glitch Erasure", "dmt",        58.0,   +19.0, 0.00, True,  None, True),
        ("16384-QAM +120ppm DPLL Warp", "linein-16k", 64.0,   +25.0, -1.0, False, None, True),
        ("DMT-1M (1M!) +120ppm Warp",   "dmt-1m",     64.0,   +25.0, -1.0, False, None, True),
        ("PAS-4M (4M-QAM!) CubiluxHw",  "pas-4m",     64.0,   +19.0, 0.00, False, None, True),
        ("PAS-4M (4M!) +USB Knock",     "pas-4m",     64.0,   +19.0, 0.00, True,  None, True),
        ("PAS-4M (4M!) +120ppm Warp",   "pas-4m",     64.0,   +25.0, -1.0, False, None, True),
        ("PAS-4M +m=1->2 Train Slip!",  "pas-4m",     64.0,   +19.0, -2.0, False, None, True),
        ("PAS-Turbo (4M!) CubiluxHw",   "pas-turbo",  64.5,   +19.0, 0.00, False, None, True),
        ("PAS-4M +200ms Row87 1/f",     "pas-4m",     64.0,   +19.0, -3.0, False, None, True),
        ("PAS-4M +3x180ms Dual -51dB",  "pas-4m",     64.0,   +19.0, -4.0, False, None, True),
        ("PAS-Turbo +200ms Row87 1/f",  "pas-turbo",  64.5,   +19.0, -3.0, False, None, True),
        ("PAS-Turbo +3x180ms Dual-51d", "pas-turbo",  64.5,   +19.0, -4.0, False, None, True),
        ("1024-QAM +2800ppm +DPLL",     "linein-max", 45.0, +2800.0, -1.0, False, None, True),
        ("4096-QAM +3000ppm CP=32",     "linein-4k",  55.0, +3000.0,  0.0, False, None, True),
        ("16384-QAM +3000ppm CP=32",    "linein-16k", 64.0, +3000.0,  0.0, False, None, True),
        ("PAS-4M +ADC Knee (-14dB NLC)","pas-4m",     66.0,   +19.0, -5.0, False, None, True),
        ("PAS-16M (16M-QAM! R=11/12)",  "pas-16m",    78.0,   +15.0, 0.00, False, None, True),
        ("PAS-Shannon CP=64 46HzRC+TEQ","pas-shannon",74.0,   +19.0, -6.0, False, None, True),
        ("PAS-Shannon CP=16 + 32t TEQ", "pas-shannon",74.0,   +19.0, -7.0, False, None, True),
        ("PAS-Shannon 2-CW CauchyKnk",  "pas-shannon",74.0,   +19.0, -8.0, True,  None, True),
        ("PAS-Shannon 1/64p+120p DPLL", "pas-shannon",74.0,   +25.0, -1.0, False, None, True),
        ("PAS-Shannon Hot-Drive Volt",  "pas-shannon",76.5,   +19.0, -9.0, False, None, True),
        ("PAS-256M N8192 CP=128 +35Hz", "pas-256m",   80.5,   +19.0,-10.0, False, None, True),
        ("PAS-256M +130Hz WidePil!",    "pas-256m",   80.5,   +19.0,-11.0, False, None, True),
        ("PAS-MLC Long N8192 +Notch",   "pas-mlc",    80.5,   +19.0,-12.0, False, None, True),
        ("PAS-MLC Short N2048 196KB",   "pas-mlc",    80.5,   +19.0,-13.0, False, None, True),
        ("PAS-MLC 1-Sym -58dB Knock",   "pas-mlc",    80.5,   +19.0,-14.0, True,  None, True),
    ]

    header_fmt = "{:<15} {:<28} {:<11} {:>6} {:>7} {:>9} {:>10} {:>7} {:>5} {:>8}"
    print(header_fmt.format(
        "Stratum", "Scenario", "Prof", "Air(s)", "RawKb/s", "Enc/Dec", "RS(Fix/Er)", "PPM_Rx", "Knock", "Verdict"
    ))
    print("-" * 118)

    passed = 0
    total = 0

    for s_idx, (sname, payload) in enumerate(strata):
        for sc_idx, (sc_name, prof, snr_db, ppm, drive, knock, cal_ov, is_st) in enumerate(scenarios):
            if not sname.startswith("S2_") and sc_idx not in (1, 2, 4, 5, 6):
                continue
            total += 1
            n_cp_tx = PROFILE_DEFAULT_CP.get(prof, DEFAULT_N_CP)
            is_dpll_warp = (drive == -1.0)
            is_train_slip = (drive == -2.0)
            is_row87_1f = (drive == -3.0)
            is_dual_dips = (drive == -4.0)
            is_adc_knee = (drive == -5.0)
            is_shannon_rc = (drive == -6.0)
            is_shannon_cp16 = (drive == -7.0)
            is_shannon_cauchy = (drive == -8.0)
            is_shannon_volt = (drive == -9.0)
            is_256m_aic = (drive == -10.0)
            is_256m_mf = (drive == -11.0)
            is_mlc_long = (drive == -12.0)
            is_mlc_short = (drive == -13.0)
            is_mlc_knock = (drive == -14.0)
            if is_shannon_cp16:
                n_cp_tx = 16 * RATE_MULT
            elif is_mlc_short:
                n_cp_tx = None
            is_coded_prof = prof.startswith(("dmt", "pas"))
            # For DMT / PAS / DPLL-warp / transient scenarios, test on realistic non-repeating payloads (~0.8-4.5s!)
            if (is_coded_prof or is_dpll_warp or is_train_slip or is_row87_1f or is_dual_dips or is_adc_knee) and len(payload) < 50_000:
                rng_p = np.random.default_rng(0xD1170000 + sc_idx)
                if is_shannon_cauchy:
                    # 415 KB incompressible payload -> k_data_cws=52, n_par=2 Cauchy parity CWs!
                    pay_use = payload + bytes(rng_p.integers(0, 256, size=415_000, dtype=np.uint8).tolist()) + payload
                elif is_mlc_long or is_mlc_knock:
                    # 420 KB incompressible wire payload (>= 400 KB) -> auto Long-Burst N=8192, M_CW=16,384!
                    pay_use = bytes(rng_p.integers(0, 256, size=420_000, dtype=np.uint8).tolist())
                elif is_mlc_short:
                    # 194 KB incompressible wire payload (< 400 KB) -> auto Short-Burst N=2048, M_CW=9,216 (14+1 CWs)!
                    pay_use = bytes(rng_p.integers(0, 256, size=194_000, dtype=np.uint8).tolist())
                elif is_256m_aic or is_256m_mf:
                    # 194 KB incompressible payload -> exact 16 256M-QAM Z=1024 data CWs + 1 Cauchy CW (10 N=8192 syms!)
                    pay_use = bytes(rng_p.integers(0, 256, size=194_000, dtype=np.uint8).tolist())
                elif is_dual_dips:
                    # 196 KB incompressible wire payload -> exact ~2.7-2.9 s airtime matching 1.005 MB fail_005!
                    pay_use = payload + bytes(rng_p.integers(0, 256, size=192_000, dtype=np.uint8).tolist()) + payload
                elif prof == "pas-shannon":
                    # 80 KB incompressible payload -> ~10-11 64M-QAM CWs (~28-36 OFDM symbols, realistic sparse-pilot + TEQ + Volterra!)
                    pay_use = payload + bytes(rng_p.integers(0, 256, size=80_000, dtype=np.uint8).tolist()) + payload
                else:
                    n_rand = 135_000 if (knock or is_row87_1f) else 42_000
                    pay_use = payload + bytes(rng_p.integers(32, 126, size=n_rand, dtype=np.uint8).tolist()) + payload
            else:
                pay_use = payload
            tx_rms_ov = -14.5 if is_adc_knee else (-13.0 if is_shannon_volt else None)
            orig_shannon_prof = PROFILES["pas-shannon"] if is_shannon_cp16 else None
            if is_shannon_cp16 and orig_shannon_prof is not None:
                # Apply @hil-scout Option C CP=16 empirically-locked 64M bands (restored in finally below)
                cp16_bands = ((4, 32, 2.25), (32, 240, 5.85), (240, 368, 5.40), (368, 472, 3.60), (472, 488, 0.50))
                p_cp16 = ModemProfile(
                    orig_shannon_prof.id, orig_shannon_prof.name, orig_shannon_prof.bin_lo, orig_shannon_prof.bin_hi,
                    orig_shannon_prof.pilot_step, orig_shannon_prof.bits_per_sym, orig_shannon_prof.rs_nsym,
                    orig_shannon_prof.n_fft, orig_shannon_prof.bit_profile, cp16_bands, orig_shannon_prof.pas_mode,
                )
                PROFILES["pas-shannon"] = p_cp16
                PROFILE_BY_ID[p_cp16.id] = p_cp16
            tx, tx_meta = encode_bytes_to_audio(
                pay_use, profile_name=prof, n_cp=n_cp_tx, cal_overrides=cal_ov, stereo=is_st, filename=sname,
                tx_rms_dbfs=tx_rms_ov,
            )
            if snr_db >= 59.0 and not is_st:
                rx = tx.copy()
            elif drive <= 0.0 and is_st:
                # Brutal Stereo TRS cable: asymmetric delayed crosstalk + 0.35-samp L/R skew + 320 ms gate + PPM/DPLL-wander + AWGN
                # For PAS profiles, also inject measured Cubilux 1/f low-end AC-coupling noise (50.7 dB @ 0.75-1.5 kHz)
                # or real 46 Hz AC-coupling RC pole / causal 4th-order IIR / 4x cross-memory Volterra distortion!
                rng_li = np.random.default_rng(300 + s_idx * 13 + sc_idx)
                L, R = tx[:, 0].copy(), tx[:, 1].copy()
                nz = np.where(np.maximum(np.abs(L), np.abs(R)) > 0.005)[0]
                if len(nz) > 0:
                    g_end = min(len(L), int(nz[0]) + int(0.32 * FS))
                    L[:g_end] = 0.0
                    R[:g_end] = 0.0
                    r_len = min(240, len(L) - g_end)
                    if r_len > 0:
                        rmp = np.linspace(0.0, 1.0, r_len)
                        L[g_end : g_end + r_len] *= rmp
                        R[g_end : g_end + r_len] *= rmp
                R_sk = _resample_poly_sinc(R, np.arange(len(R), dtype=np.float64) - 0.35)
                if is_train_slip:
                    # Real Cubilux -74 dB physical XT + 0.06-sample abrupt USB clock step right between m=1 and m=2!
                    xt_a, xt_b = 0.0002, -0.0002
                elif is_coded_prof or is_dpll_warp:
                    xt_a, xt_b = 0.010, -0.008
                elif prof == "linein-64k":
                    xt_a, xt_b = 0.015, -0.012
                elif prof == "linein-16k":
                    xt_a, xt_b = 0.10, -0.08
                else:
                    xt_a, xt_b = 0.18, -0.12
                yL = 1.00 * L + xt_a * np.roll(R_sk, 2)
                yR = 0.78 * R_sk + xt_b * np.roll(L, 1)
                if is_shannon_cp16:
                    # Causal 2nd-order bandpass IIR tail >> CP=16 (forces +35 dB 32-tap RX MMSE-TEQ + adaptive post-TEQ pb!)
                    sos_bp = signal.butter(2, [80.0 / (FS / 2), 22600.0 / (FS / 2)], btype="bandpass", output="sos")
                    yL = signal.sosfilt(sos_bp, yL)
                    yR = signal.sosfilt(sos_bp, yR)
                elif is_shannon_volt:
                    # Clean linear-phase 31-tap 22.8 kHz anti-aliasing FIR (verifies honest TEQ stays OFF on flat
                    # nonlinear channels while 4x Volterra + cross-memory NLC delivers +20+ dB hot-drive cancellation!)
                    fir_lp = signal.firwin(31, 22800.0 / (FS / 2), window=("kaiser", 8.0))
                    yL = signal.lfilter(fir_lp, [1.0], yL)
                    yR = signal.lfilter(fir_lp, [1.0], yR)
                elif prof in ("pas-256m", "pas-mlc"):
                    # Measured Mac A -> Cubilux 46 Hz 1st-order AC-coupling RC pole (a=0.994, 167-sample tail >> CP=128!)
                    # + sharp 129-tap linear-phase 23.6 kHz sigma-delta AA FIR (matches real Cubilux flat passband to 23.25 kHz!)
                    fir_lp = signal.firwin(129, 23600.0 / (FS / 2), window=("kaiser", 6.0))
                    yL = signal.lfilter(fir_lp, [1.0], signal.lfilter([1.0, -1.0], [1.0, -0.994], yL))
                    yR = signal.lfilter(fir_lp, [1.0], signal.lfilter([1.0, -1.0], [1.0, -0.994], yR))
                elif prof == "pas-shannon":
                    # Measured Mac A -> Cubilux 46 Hz 1st-order AC-coupling RC pole (a=0.994, 167-sample tail >> CP=16/64!)
                    # + 31-tap linear-phase 22.8 kHz anti-aliasing FIR LPF
                    fir_lp = signal.firwin(31, 22800.0 / (FS / 2), window=("kaiser", 8.0))
                    yL = signal.lfilter(fir_lp, [1.0], signal.lfilter([1.0, -1.0], [1.0, -0.994], yL))
                    yR = signal.lfilter(fir_lp, [1.0], signal.lfilter([1.0, -1.0], [1.0, -0.994], yR))
                elif prof.startswith("pas"):
                    # Realistic Cubilux sigma-delta passband: 10 Hz AC-coupling HPF + linear-phase 31-tap 22.8 kHz FIR LPF
                    hp = signal.butter(1, 10.0 / (FS / 2), btype="highpass", output="sos")
                    fir_lp = signal.firwin(31, 22800.0 / (FS / 2), window=("kaiser", 8.0))
                    yL = signal.lfilter(fir_lp, [1.0], signal.sosfilt(hp, yL))
                    yR = signal.lfilter(fir_lp, [1.0], signal.sosfilt(hp, yR))
                elif not is_coded_prof:
                    hp = signal.butter(2, 40.0 / (FS / 2), btype="highpass", output="sos")
                    lp = signal.butter(4, 22600.0 / (FS / 2), btype="lowpass", output="sos")
                    yL = signal.sosfilt(lp, signal.sosfilt(hp, yL))
                    yR = signal.sosfilt(lp, signal.sosfilt(hp, yR))
                else:
                    # Realistic Cubilux passband (mild 10 Hz HPF + 23.0 kHz LPF)
                    hp = signal.butter(1, 10.0 / (FS / 2), btype="highpass", output="sos")
                    lp = signal.butter(4, 23000.0 / (FS / 2), btype="lowpass", output="sos")
                    yL = signal.sosfilt(lp, signal.sosfilt(hp, yL))
                    yR = signal.sosfilt(lp, signal.sosfilt(hp, yR))
                y_st = np.column_stack([
                    np.concatenate([np.zeros(4000), yL, np.zeros(4000)]),
                    np.concatenate([np.zeros(4000), yR, np.zeros(4000)]),
                ])
                if is_dpll_warp:
                    # Brutal time-varying USB audio DPLL wander (~120 ppm p-p + 0.14s start-of-track transient + jitter!)
                    n_in = len(y_st)
                    t_s = np.arange(n_in, dtype=np.float64) / FS
                    ppm_t = (
                        ppm
                        + 42.0 * np.sin(2.0 * math.pi * 0.9 * t_s + 0.4)
                        + 28.0 * np.cos(2.0 * math.pi * 2.4 * t_s)
                        + 45.0 * np.exp(-np.maximum(t_s - 0.08, 0.0) / 0.14)
                    )
                    n_tx_g = np.arange(n_in, dtype=np.float64)
                    n_rx_g = n_tx_g + np.cumsum(ppm_t * 1e-6)
                    n_out_li = int(math.floor(n_rx_g[-1])) - 2
                    tq = np.interp(np.arange(n_out_li, dtype=np.float64), n_rx_g, n_tx_g)
                    jt_s = rng_li.normal(0.0, 1.0, size=n_out_li)
                    jt_s = signal.sosfilt(signal.butter(2, 600.0 / (FS / 2), btype="lowpass", output="sos"), jt_s)
                    jt_warp_ns = 1.5 if prof == "pas-shannon" else (7.0 if prof.startswith("pas") else 20.0)
                    jt_s *= (jt_warp_ns * 1e-9 * FS) / (float(np.std(jt_s)) + 1e-12)
                    tq = np.clip(tq + jt_s, 0.0, n_in - 2.0)
                    y_st = _resample_poly_sinc_stereo(y_st, tq)
                elif is_256m_aic or is_256m_mf or is_mlc_long or is_mlc_short or is_mlc_knock:
                    # Realistic Cubilux +19 ppm SCO + 35 Hz 150 ns p-p DPLL wander (+ brutal 130 Hz for MF-Warp!)
                    sc_li = 1.0 + ppm * 1e-6
                    n_out_li = int(math.floor((len(y_st) - 1) * sc_li))
                    t_s2 = np.arange(n_out_li, dtype=np.float64) / FS
                    tq = np.arange(n_out_li, dtype=np.float64) / sc_li
                    tq -= (75e-9 * FS) * np.sin(2.0 * math.pi * 35.0 * t_s2 + 0.4)
                    if is_256m_mf:
                        tq -= (25e-9 * FS) * np.sin(2.0 * math.pi * 130.0 * t_s2 + 1.1)
                    tq = np.clip(tq, 0.0, len(y_st) - 2.0)
                    y_st = _resample_poly_sinc_stereo(y_st, tq)
                    if is_mlc_long or is_mlc_short or is_mlc_knock:
                        # Inject live-measured wandering f-df poison spur at 21,249.4 Hz (bin 3626.6 / 906.6, ~52 dB bin SNR)!
                        t_sp = np.arange(len(y_st), dtype=np.float64) / FS
                        spur_amp = (10.0 ** (-88.0 / 20.0)) * float(np.sqrt(np.mean(y_st ** 2) + 1e-12)) * math.sqrt(2.0)
                        spur_w = spur_amp * np.cos(2.0 * math.pi * (21_249.4 * RATE_MULT) * t_sp + 0.7)
                        y_st[:, 0] += spur_w
                        y_st[:, 1] += spur_w
                    if is_mlc_knock:
                        # Inject brutal 1-symbol -58 dB modulator-overload burst on L strictly inside ONE N=8192 payload symbol!
                        sym_step_k = 8192 * RATE_MULT + n_cp_tx
                        n_s_k = int(tx_meta["ofdm_data_symbols"])
                        ps_k = len(tx) - int(0.05 * FS) - n_s_k * sym_step_k
                        k_lo = int((4000 + ps_k + (n_s_k // 2) * sym_step_k) * sc_li)
                        k_hi = min(len(y_st) - 4000, k_lo + sym_step_k)
                        sp_k = float(np.mean(y_st[len(y_st) // 4 : 3 * len(y_st) // 4, 0] ** 2) + 1e-12)
                        y_st[k_lo:k_hi, 0] += rng_li.normal(0.0, math.sqrt(sp_k / (10.0 ** (58.0 / 10.0))), k_hi - k_lo)
                elif abs(ppm) > 1e-6 or is_coded_prof or is_train_slip or is_row87_1f or is_dual_dips or is_adc_knee:
                    sc_li = 1.0 + ppm * 1e-6
                    n_out_li = int(math.floor((len(y_st) - 1) * sc_li))
                    tq = np.arange(n_out_li, dtype=np.float64) / sc_li
                    if is_coded_prof:
                        # Realistic colored sampling-clock jitter (0.5 ns studio for pas-16m, 3 ns pas-shannon, 7 ns pas-4m, 24 ns dmt)
                        jit_ns = 0.5 if prof == "pas-16m" else (3.0 if prof == "pas-shannon" else (7.0 if prof.startswith("pas") else 24.0))
                        jt_s = rng_li.normal(0.0, 1.0, size=n_out_li)
                        jt_s = signal.sosfilt(signal.butter(2, 600.0 / (FS / 2), btype="lowpass", output="sos"), jt_s)
                        jt_s *= (jit_ns * 1e-9 * FS) / (float(np.std(jt_s)) + 1e-12)
                        tq = tq + jt_s
                        if is_train_slip:
                            # Inject a 0.06-sample (1.25 us) USB clock step right between m=1 and m=2 of Hadamard training!
                            slip_pos = 4000 + GUARD_LEAD + CHIRP_LEN + CHIRP_GAP + 2 * (N_FFT + n_cp_tx)
                            tq[slip_pos:] += 0.06
                        if knock:
                            # Inject an 18 ms momentary USB clock-step glitch right in the middle of the payload!
                            gl_mid = int(len(tq) * 0.60)
                            gl_len = int(0.018 * FS)
                            tq[gl_mid : gl_mid + gl_len] += 0.08 * np.hanning(gl_len)
                            if is_shannon_cauchy:
                                # Second 18 ms USB knock at 30% of the payload to stress-test 2-CW Cauchy recovery!
                                gl_mid2 = int(len(tq) * 0.30)
                                tq[gl_mid2 : gl_mid2 + gl_len] -= 0.08 * np.hanning(gl_len)
                        tq = np.clip(tq, 0.0, len(y_st) - 2.0)
                    y_st = _resample_poly_sinc_stereo(y_st, tq)
                if is_adc_knee:
                    # Realistic continuous-time analog DAC/ADC distortion knee (~-46 dB IMD before sigma-delta anti-alias filter!)
                    n_ak = len(y_st)
                    n_p = 1 << (n_ak - 1).bit_length()
                    for ch_k in range(2):
                        F_ak = np.fft.rfft(y_st[:, ch_k], n=n_p)
                        F4 = np.zeros(2 * n_p + 1, dtype=np.complex128)
                        F4[: len(F_ak)] = F_ak * 4.0
                        y4 = np.fft.irfft(F4, n=4 * n_p)
                        y4 = y4 + 0.012 * (y4 ** 2) - 0.085 * (y4 ** 3)
                        y_st[:, ch_k] = np.fft.irfft(np.fft.rfft(y4, n=4 * n_p)[: len(F_ak)] / 4.0, n=n_p)[:n_ak]
                elif is_shannon_volt:
                    # Brutal continuous-time 4x ADC polynomial + cross-memory + stereo rail cross-IMD (~-40 dB knee!)
                    n_ak = len(y_st)
                    n_p = 1 << (n_ak - 1).bit_length()
                    F_L = np.fft.rfft(y_st[:, 0], n=n_p)
                    F_R = np.fft.rfft(y_st[:, 1], n=n_p)
                    F4_L = np.zeros(2 * n_p + 1, dtype=np.complex128); F4_L[: len(F_L)] = F_L * 4.0
                    F4_R = np.zeros(2 * n_p + 1, dtype=np.complex128); F4_R[: len(F_R)] = F_R * 4.0
                    y4_L = np.fft.irfft(F4_L, n=4 * n_p)
                    y4_R = np.fft.irfft(F4_R, n=4 * n_p)
                    y4_L_nl = y4_L + 0.018 * (y4_L ** 2) - 0.095 * (y4_L ** 3) + 0.030 * y4_L * (np.roll(y4_L, -4) ** 2) + 0.015 * y4_L * y4_R
                    y4_R_nl = y4_R - 0.016 * (y4_R ** 2) - 0.085 * (y4_R ** 3) + 0.025 * y4_R * (np.roll(y4_R, +4) ** 2) + 0.015 * y4_R * y4_L
                    y_st[:, 0] = np.fft.irfft(np.fft.rfft(y4_L_nl, n=4 * n_p)[: len(F_L)] / 4.0, n=n_p)[:n_ak]
                    y_st[:, 1] = np.fft.irfft(np.fft.rfft(y4_R_nl, n=4 * n_p)[: len(F_R)] / 4.0, n=n_p)[:n_ak]
                if prof.startswith("pas") and prof not in ("pas-16m", "pas-shannon", "pas-256m", "pas-mlc"):
                    # Exact measured Cubilux 7-slice hardware noise model (50.7 / 55.8 / 60.1 / 61.8 / 61.1 / 59.7 / 58.6 dB)
                    pay_off = GUARD_LEAD + CHIRP_LEN + CHIRP_GAP + 6 * (N_FFT + n_cp_tx)
                    sp_pay = float(np.mean(tx[pay_off : -int(0.05 * FS)] ** 2) + 1e-12)
                    rx = y_st.copy()
                    sos_1f = signal.butter(1, 350.0 / (FS / 2), btype="lowpass", output="sos")
                    for ch_i, ch_gain in ((0, 1.00), (1, 0.78)):
                        ch_p = sp_pay * (ch_gain ** 2)
                        rx[:, ch_i] += rng_li.normal(0.0, math.sqrt(ch_p / (10.0 ** (snr_db / 10.0))), len(rx))
                        w1f = signal.sosfilt(sos_1f, rng_li.normal(0.0, 1.0, size=len(rx)))
                        psd_1k = float(np.mean(np.abs(np.fft.rfft(w1f[:4096]))[64:128] ** 2) / 4096.0 + 1e-18)
                        sig_psd = ch_p / (456.0 / 512.0)
                        rx[:, ch_i] += w1f * math.sqrt((sig_psd / (10.0 ** (51.0 / 10.0))) / psd_1k)
                    pay_start_s = 4000 + pay_off
                    pay_len_s = max(1, len(rx) - 4000 - pay_start_s)
                    if is_row87_1f:
                        # 200 ms single-lane 1/f Row-87 transient on R channel (36.7 dB @ 0.75-1.5k -> 56.3 dB @ 20-22k!)
                        b_lo = pay_start_s + int(pay_len_s * 0.42)
                        b_len = int(0.200 * FS)
                        b_hi = min(len(rx) - 4000, b_lo + b_len)
                        if b_hi > b_lo:
                            w_r87 = signal.sosfilt(sos_1f, rng_li.normal(0.0, 1.0, size=b_hi - b_lo))
                            psd_1k = float(np.mean(np.abs(np.fft.rfft(w_r87[:4096]))[64:128] ** 2) / 4096.0 + 1e-18)
                            sig_psd = (sp_pay * (0.78 ** 2)) / (456.0 / 512.0)
                            rx[b_lo:b_hi, 1] += w_r87 * math.sqrt((sig_psd / (10.0 ** (36.7 / 10.0))) / psd_1k)
                    if is_dual_dips:
                        # 3 spaced 180 ms BOTH-LANE -51 dB dips (matching fail_005's 3 failure runs at rows 54-61, 104-115, 158-165!)
                        d_len = int(0.180 * FS)
                        for frac in (0.22, 0.48, 0.74):
                            d_lo = pay_start_s + int(pay_len_s * frac)
                            d_hi = min(len(rx) - 4000, d_lo + d_len)
                            if d_hi > d_lo:
                                for ch_i, ch_gain in ((0, 1.00), (1, 0.78)):
                                    rx[d_lo:d_hi, ch_i] += rng_li.normal(
                                        0.0, math.sqrt((sp_pay * (ch_gain ** 2)) / (10.0 ** (51.0 / 10.0))), size=d_hi - d_lo
                                    )
                else:
                    sp_li = float(np.mean(tx[GUARD_LEAD : -int(0.05 * FS)] ** 2) + 1e-12)
                    rx = y_st + rng_li.normal(0.0, math.sqrt(sp_li / (10.0 ** (snr_db / 10.0))), y_st.shape)
            elif drive == 0.0:
                rng_li = np.random.default_rng(200 + s_idx * 13 + sc_idx)
                y_li = tx.copy()
                nz = np.where(np.abs(y_li) > 0.005)[0]
                if len(nz) > 0:
                    g_end = min(len(y_li), int(nz[0]) + int(0.32 * FS))
                    y_li[:g_end] = 0.0
                    r_len = min(240, len(y_li) - g_end)
                    if r_len > 0:
                        y_li[g_end : g_end + r_len] *= np.linspace(0.0, 1.0, r_len)
                y_li = signal.sosfilt(signal.butter(2, 40.0 / (FS / 2), btype="highpass", output="sos"), y_li)
                y_li = signal.sosfilt(signal.butter(4, 22000.0 / (FS / 2), btype="lowpass", output="sos"), y_li)
                y_li = np.concatenate([np.zeros(4000), y_li, np.zeros(4000)])
                if abs(ppm) > 1e-6:
                    sc_li = 1.0 + ppm * 1e-6
                    y_li = _resample_poly_sinc(y_li, np.arange(int(math.floor((len(y_li) - 1) * sc_li)), dtype=np.float64) / sc_li)
                sp_li = float(np.mean(tx[GUARD_LEAD:-2400] ** 2) + 1e-12)
                rx = y_li + rng_li.normal(0.0, math.sqrt(sp_li / (10.0 ** (snr_db / 10.0))), len(y_li))
            else:
                rx = simulate_air_channel(
                    tx,
                    snr_db=snr_db,
                    ppm_drift=ppm,
                    rir_seed=100 + s_idx * 17 + sc_idx,
                    speaker_drive=drive,
                    add_desk_knock=knock,
                )
            stealth = prof == "stealth"
            try:
                dec, rx_meta = decode_audio_to_bytes(rx, stealth=stealth)
                ok = (dec == pay_use) and rx_meta["sha256_ok"] and (rx_meta["stereo_mimo"] == is_st)
                if cal_ov:
                    ok = ok and (rx_meta["n_cp"] == cal_ov["n_cp"]) and (rx_meta["band_bins"] == [cal_ov["bin_lo"], cal_ov["bin_hi"]])
                if is_shannon_rc or is_shannon_cp16:
                    ok = ok and (rx_meta.get("teq_gain_db", 0.0) >= 2.0) and (rx_meta["n_cp"] == n_cp_tx)
                if is_shannon_volt:
                    ok = ok and (rx_meta.get("nlc_gain_db", 0.0) >= 2.0) and (rx_meta.get("teq_gain_db", 0.0) == 0.0)
                if is_256m_aic or is_256m_mf:
                    ok = ok and (rx_meta.get("aic_pil_floor_ns", 99.0) < 5.0) and (tx_meta.get("steady_kbps", 0.0) >= 880.0)
                if is_mlc_long or is_mlc_knock:
                    ok = (
                        ok
                        and (rx_meta["n_fft"] == 8192 * RATE_MULT)
                        and (rx_meta.get("aic_pil_floor_ns", 99.0) < 5.0)
                        and (tx_meta.get("steady_kbps", 0.0) >= 920.0)
                        and (tx_meta.get("tx_pk4_l_dbfs", 0.0) <= -1.58)
                        and (tx_meta.get("tx_pk4_r_dbfs", 0.0) <= -1.58)
                        and ("chase1_salvaged" in rx_meta)
                        and isinstance(rx_meta.get("chase1_band_hist"), list)
                        and (len(rx_meta.get("chase1_band_hist", [])) == 6)
                        and ("outer_cw_margin" in rx_meta)
                    )
                    if is_mlc_knock:
                        ok = ok and (rx_meta.get("outer_cw_recovered", 0) >= 1) and (rx_meta.get("outer_cw_recovered", 99) <= 2)
                if is_mlc_short:
                    ok = (
                        ok
                        and (rx_meta["n_fft"] == 2048 * RATE_MULT)
                        and (rx_meta["n_cp"] == 64 * RATE_MULT)
                        and (tx_meta["airtime_s"] <= 2.00)
                        and (rx_meta.get("aic_pil_floor_ns", 99.0) < 5.0)
                        and (tx_meta.get("steady_kbps", 0.0) >= 850.0)
                        and (tx_meta.get("tx_pk4_l_dbfs", 0.0) <= -1.58)
                        and (tx_meta.get("tx_pk4_r_dbfs", 0.0) <= -1.58)
                        and ("chase1_salvaged" in rx_meta)
                        and isinstance(rx_meta.get("chase1_band_hist"), list)
                        and (len(rx_meta.get("chase1_band_hist", [])) == 6)
                        and ("outer_cw_margin" in rx_meta)
                    )
                verdict = "PASS" if ok else "FAIL-META"
                if ok:
                    passed += 1
                rs_fix = f"{rx_meta['payload_rs_corrected_bytes']}/{rx_meta['payload_rs_erasures_declared']}"
                ppm_rx = f"{rx_meta['est_clock_drift_ppm']:+.1f}"
                knk = str(rx_meta["knocks_gated"])
                lat = f"{tx_meta['encode_ms']:.0f}/{rx_meta['decode_ms']:.0f}ms"
            except Exception as e:
                verdict = "FAIL"
                rs_fix = "-"
                ppm_rx = "-"
                knk = "-"
                lat = f"{tx_meta['encode_ms']:.0f}/ERR"
                print(f"   [ERR {sname} / {sc_name}]: {e}")
            finally:
                if orig_shannon_prof is not None:
                    PROFILES["pas-shannon"] = orig_shannon_prof
                    PROFILE_BY_ID[orig_shannon_prof.id] = orig_shannon_prof

            print(header_fmt.format(
                sname[:15],
                sc_name[:28],
                tx_meta["profile"][:11],
                f"{tx_meta['airtime_s']:.2f}",
                f"{tx_meta['effective_raw_kbps']:.1f}",
                lat,
                rs_fix,
                ppm_rx,
                knk,
                verdict,
            ))

    # Track-1 StreamRxSession live paced streaming (< 50 ms post-airtime on N=8192 & N=2048) + Forced-Glitch Rescue!
    def _run_paced_stream(sess: StreamRxSession, rx_lr: np.ndarray, pace: float, cb_frames: int = 2048) -> tuple[bytes, dict]:
        sess.start()
        cb_period = (cb_frames / float(FS)) / pace if pace > 0.0 else 0.0

        def _prod() -> None:
            t0_p = time.perf_counter()
            pos_p = 0
            cb_i = 0
            n_tot = len(rx_lr)
            while pos_p < n_tot:
                if cb_period > 0.0:
                    rem_p = (t0_p + cb_i * cb_period) - time.perf_counter()
                    if rem_p > 0.0:
                        time.sleep(rem_p)
                blk_p = min(cb_frames, n_tot - pos_p)
                sess.push_f32(rx_lr[pos_p : pos_p + blk_p].astype(np.float32))
                pos_p += blk_p
                cb_i += 1
            sess.mark_eos()

        tp = threading.Thread(target=_prod, name="selftest-stream-prod")
        tp.start()
        try:
            return sess.wait_result(timeout=60.0)
        finally:
            tp.join()
            sess.close()

    rng_st = np.random.default_rng(0x21A02026)
    spv1_st = _get_shannon_phy()
    # (54) StreamRx pas-mlc N=8192/CP=128 (22 CWs, +19 ppm + 35 Hz DPLL, -26 dB XT, 78 dB AWGN)
    raw_st8 = rng_st.bytes(520_000)
    wav_st8, m_st8 = encode_bytes_to_audio(raw_st8, profile_name="pas-mlc", prefer_zstd=False, stereo=True, warm_wake=True)
    t_s8 = np.arange(len(wav_st8), dtype=np.float64)
    d_s8 = 19e-6 * t_s8 + (75e-9 * FS) * np.sin(2.0 * math.pi * 35.0 * t_s8 / FS)
    rx_s8w = spv1_st.kaiser_sinc_warp_stereo_f64(wav_st8, np.clip(t_s8 - d_s8, 0.0, len(wav_st8) - 2.0), n_taps=256, n_phases=256, beta=8.5)
    rx_s8 = np.empty_like(rx_s8w)
    rx_s8[:, 0] = 0.94 * rx_s8w[:, 0] + 0.045 * rx_s8w[:, 1]
    rx_s8[:, 1] = -0.038 * rx_s8w[:, 0] + 0.91 * rx_s8w[:, 1]
    rms_s8 = float(np.sqrt(np.mean(rx_s8[30000:-2400] ** 2)))
    rx_s8 = np.ascontiguousarray(rx_s8 + rng_st.normal(0.0, rms_s8 * (10.0 ** (-78.0 / 20.0)), rx_s8.shape), dtype=np.float64)
    total += 1
    try:
        dec_s8, st_s8 = _run_paced_stream(StreamRxSession(ring_cap_frames=65536), rx_s8, pace=10.0)
        ok_s8 = (
            dec_s8 == raw_st8
            and st_s8["sha256_ok"]
            and st_s8["post_airtime_ms"] < 50.0
            and st_s8["ring_drops"] == 0
            and st_s8["causal_pass1_ok"]
            and (not st_s8["rescue_triggered"])
            and st_s8["cws_decoded_before_eos"] >= st_s8["ldpc_cws"] - 2
        )
        if ok_s8:
            passed += 1
        print(header_fmt.format(
            "StreamRx_v2.1a", "StreamRx N8192 +35Hz (<50ms)", m_st8["profile"][:11], f"{m_st8['airtime_s']:.2f}",
            f"{m_st8['effective_raw_kbps']:.1f}", f"{m_st8['encode_ms']:.0f}/{st_s8['post_airtime_ms']:.1f}ms",
            f"{st_s8['payload_rs_corrected_bytes']}/{st_s8['payload_rs_erasures_declared']}",
            f"{st_s8['est_clock_drift_ppm']:+.1f}", "0", "PASS" if ok_s8 else "FAIL-META",
        ))
    except Exception as e_s8:
        print(f"   [ERR StreamRx N8192]: {e_s8}")
        print(header_fmt.format("StreamRx_v2.1a", "StreamRx N8192 +35Hz (<50ms)", m_st8["profile"][:11], f"{m_st8['airtime_s']:.2f}", f"{m_st8['effective_raw_kbps']:.1f}", f"{m_st8['encode_ms']:.0f}/ERR", "-", "-", "-", "FAIL"))

    # (55) StreamRx pas-mlc N=2048/CP=64 Cubilux RC+FIR (10 ms short tail, < 50 ms post-airtime!)
    raw_st2 = rng_st.bytes(180_000)
    wav_st2, m_st2 = encode_bytes_to_audio(raw_st2, profile_name="pas-mlc", prefer_zstd=False, stereo=True, warm_wake=True)
    t_s2 = np.arange(len(wav_st2), dtype=np.float64)
    d_s2 = 19e-6 * t_s2 + (75e-9 * FS) * np.sin(2.0 * math.pi * 35.0 * t_s2 / FS)
    rx_s2w = spv1_st.kaiser_sinc_warp_stereo_f64(wav_st2, np.clip(t_s2 - d_s2, 0.0, len(wav_st2) - 2.0), n_taps=256, n_phases=256, beta=8.5)
    h_aa_st = signal.firwin(129, 22900.0 / (0.5 * FS), window=("kaiser", 6.0))
    rx_s2f = np.column_stack([
        signal.lfilter([1.0, -1.0], [1.0, -0.994], np.convolve(rx_s2w[:, 0], h_aa_st)[64 : 64 + len(wav_st2)]),
        signal.lfilter([1.0, -1.0], [1.0, -0.994], np.convolve(rx_s2w[:, 1], h_aa_st)[64 : 64 + len(wav_st2)]),
    ])
    rx_s2 = np.empty_like(rx_s2f)
    rx_s2[:, 0] = 0.93 * rx_s2f[:, 0] + 0.036 * rx_s2f[:, 1]
    rx_s2[:, 1] = -0.032 * rx_s2f[:, 0] + 0.91 * rx_s2f[:, 1]
    rms_s2 = float(np.sqrt(np.mean(rx_s2[15000:-480] ** 2)))
    rx_s2 = np.ascontiguousarray(rx_s2 + rng_st.normal(0.0, rms_s2 * (10.0 ** (-80.0 / 20.0)), rx_s2.shape), dtype=np.float64)
    total += 1
    try:
        dec_s2, st_s2 = _run_paced_stream(StreamRxSession(ring_cap_frames=65536), rx_s2, pace=4.0)
        ok_s2 = (
            dec_s2 == raw_st2
            and st_s2["sha256_ok"]
            and st_s2["post_airtime_ms"] < 50.0
            and st_s2["ring_drops"] == 0
            and st_s2["causal_pass1_ok"]
            and (not st_s2["rescue_triggered"])
            and st_s2["teq_gain_db"] > 5.0
            and st_s2["cws_decoded_before_eos"] >= st_s2["ldpc_cws"] - 2
        )
        if ok_s2:
            passed += 1
        print(header_fmt.format(
            "StreamRx_v2.1a", "StreamRx N2048 Cubilux(<50m)", m_st2["profile"][:11], f"{m_st2['airtime_s']:.2f}",
            f"{m_st2['effective_raw_kbps']:.1f}", f"{m_st2['encode_ms']:.0f}/{st_s2['post_airtime_ms']:.1f}ms",
            f"{st_s2['payload_rs_corrected_bytes']}/{st_s2['payload_rs_erasures_declared']}",
            f"{st_s2['est_clock_drift_ppm']:+.1f}", "0", "PASS" if ok_s2 else "FAIL-META",
        ))
    except Exception as e_s2:
        print(f"   [ERR StreamRx N2048]: {e_s2}")
        print(header_fmt.format("StreamRx_v2.1a", "StreamRx N2048 Cubilux(<50m)", m_st2["profile"][:11], f"{m_st2['airtime_s']:.2f}", f"{m_st2['effective_raw_kbps']:.1f}", f"{m_st2['encode_ms']:.0f}/ERR", "-", "-", "-", "FAIL"))

    # (56) StreamRx Forced-Glitch / Full-Burst Rescue Fallback (no-TEQ miss + frozen-CW reuse!)
    total += 1
    try:
        dec_r1, st_r1 = _run_paced_stream(StreamRxSession(ring_cap_frames=65536, disable_causal_teq=True), rx_s2, pace=4.0)
        dec_r2, st_r2 = _run_paced_stream(StreamRxSession(ring_cap_frames=65536, force_rescue=True), rx_s2, pace=4.0)
        ok_sr = (
            dec_r1 == raw_st2 and st_r1["sha256_ok"]
            and (not st_r1["causal_pass1_ok"]) and st_r1["rescue_triggered"] and st_r1["ring_drops"] == 0
            and dec_r2 == raw_st2 and st_r2["sha256_ok"]
            and (not st_r2["causal_pass1_ok"]) and st_r2["rescue_triggered"]
            and st_r2["frozen_cws_reused"] >= st_r2["ldpc_cws"] - 1 and st_r2["ring_drops"] == 0
        )
        if ok_sr:
            passed += 1
        print(header_fmt.format(
            "StreamRx_v2.1a", "StreamRx Forced-Miss Rescue!", m_st2["profile"][:11], f"{m_st2['airtime_s']:.2f}",
            f"{m_st2['effective_raw_kbps']:.1f}", f"{m_st2['encode_ms']:.0f}/{st_r1['post_airtime_ms']:.0f}ms",
            f"{st_r1['payload_rs_corrected_bytes']}/{st_r1['payload_rs_erasures_declared']}",
            f"{st_r1['est_clock_drift_ppm']:+.1f}", "0", "PASS" if ok_sr else "FAIL-META",
        ))
    except Exception as e_sr:
        print(f"   [ERR StreamRx Rescue]: {e_sr}")
        print(header_fmt.format("StreamRx_v2.1a", "StreamRx Forced-Miss Rescue!", m_st2["profile"][:11], f"{m_st2['airtime_s']:.2f}", f"{m_st2['effective_raw_kbps']:.1f}", f"{m_st2['encode_ms']:.0f}/ERR", "-", "-", "-", "FAIL"))

    # (57) StreamRx Preloaded Burst (>66k frames before start(), f32 & f64 — regression guard for Stage-0 forward scan)
    total += 1
    try:
        rx_pre_2 = np.vstack([np.zeros((2048, 2), dtype=np.float64), rx_s2])
        s_pre_32 = StreamRxSession(ring_cap_frames=131072)
        s_pre_32.push_f32(rx_pre_2.astype(np.float32))
        s_pre_32.mark_eos()
        s_pre_32.start()
        dec_p32, st_p32 = s_pre_32.wait_result(timeout=30.0)
        s_pre_32.close()
        s_pre_64 = StreamRxSession(ring_cap_frames=131072)
        s_pre_64.push_f64(rx_pre_2)
        s_pre_64.mark_eos()
        s_pre_64.start()
        dec_p64, st_p64 = s_pre_64.wait_result(timeout=30.0)
        s_pre_64.close()
        ok_pre = (
            dec_p32 == raw_st2 and st_p32["sha256_ok"] and st_p32["causal_pass1_ok"]
            and (not st_p32["rescue_triggered"]) and st_p32["ring_drops"] == 0
            and dec_p64 == raw_st2 and st_p64["sha256_ok"] and st_p64["causal_pass1_ok"]
            and (not st_p64["rescue_triggered"]) and st_p64["ring_drops"] == 0
        )
        if ok_pre:
            passed += 1
        print(header_fmt.format(
            "StreamRx_v2.1a", "StreamRx Preload f32/f64", m_st2["profile"][:11], f"{m_st2['airtime_s']:.2f}",
            f"{m_st2['effective_raw_kbps']:.1f}", f"{m_st2['encode_ms']:.0f}/{st_p32['post_airtime_ms']:.1f}ms",
            f"{st_p32['payload_rs_corrected_bytes']}/{st_p32['payload_rs_erasures_declared']}",
            f"{st_p32['est_clock_drift_ppm']:+.1f}", "0", "PASS" if ok_pre else "FAIL-META",
        ))
    except Exception as e_pre:
        print(f"   [ERR StreamRx Preload]: {e_pre}")
        print(header_fmt.format("StreamRx_v2.1a", "StreamRx Preload f32/f64", m_st2["profile"][:11], f"{m_st2['airtime_s']:.2f}", f"{m_st2['effective_raw_kbps']:.1f}", f"{m_st2['encode_ms']:.0f}/ERR", "-", "-", "-", "FAIL"))

    # (58) StreamRx N=2048/CP=64 Cubilux -100 ppm + 76 dB AWGN (causal Pass-1 TEQ anti-notch + t0_ref alignment guard)
    total += 1
    try:
        rng_m100 = np.random.default_rng(900)
        xt_m100 = 10.0 ** (-28.0 / 20.0)
        yL_m100 = 1.00 * wav_st2[:, 0] + xt_m100 * np.roll(wav_st2[:, 1], 2)
        yR_m100 = 0.85 * wav_st2[:, 1] - xt_m100 * np.roll(wav_st2[:, 0], 1)
        h_aa_m100 = signal.firwin(129, 23600.0 / (0.5 * FS), window=("kaiser", 6.0))
        yL_m100 = signal.lfilter(h_aa_m100, [1.0], signal.lfilter([1.0, -1.0], [1.0, -0.994], yL_m100))
        yR_m100 = signal.lfilter(h_aa_m100, [1.0], signal.lfilter([1.0, -1.0], [1.0, -0.994], yR_m100))
        y_m100 = np.column_stack([
            np.concatenate([np.zeros(2048), yL_m100, np.zeros(2048)]),
            np.concatenate([np.zeros(2048), yR_m100, np.zeros(2048)]),
        ])
        sc_m100 = 1.0 - 100.0e-6
        n_m100 = int(math.floor((len(y_m100) - 1) * sc_m100))
        ts_m100 = np.arange(n_m100, dtype=np.float64) / FS
        tq_m100 = np.clip(
            np.arange(n_m100, dtype=np.float64) / sc_m100 - (75e-9 * FS) * np.sin(2.0 * math.pi * 35.0 * ts_m100 + 0.4),
            0.0, len(y_m100) - 2.0,
        )
        rx_m100 = _resample_poly_sinc_stereo(y_m100, tq_m100)
        rms_m100 = float(np.sqrt(np.mean(rx_m100[2048:-2048] ** 2)))
        rx_m100 = np.ascontiguousarray(rx_m100 + rng_m100.normal(0.0, rms_m100 * (10.0 ** (-76.0 / 20.0)), rx_m100.shape), dtype=np.float64)
        dec_m100, st_m100 = _run_paced_stream(StreamRxSession(ring_cap_frames=131072), rx_m100, pace=4.0, cb_frames=1024)
        ok_m100 = (
            dec_m100 == raw_st2 and st_m100["sha256_ok"]
            and st_m100["causal_pass1_ok"] and (not st_m100["rescue_triggered"])
            and st_m100["ring_drops"] == 0 and st_m100["post_airtime_ms"] < 50.0
            and st_m100["teq_gain_db"] > 5.0
        )
        if ok_m100:
            passed += 1
        print(header_fmt.format(
            "StreamRx_v2.1a", "StreamRx N2048 -100p+76dB", m_st2["profile"][:11], f"{m_st2['airtime_s']:.2f}",
            f"{m_st2['effective_raw_kbps']:.1f}", f"{m_st2['encode_ms']:.0f}/{st_m100['post_airtime_ms']:.1f}ms",
            f"{st_m100['payload_rs_corrected_bytes']}/{st_m100['payload_rs_erasures_declared']}",
            f"{st_m100['est_clock_drift_ppm']:+.1f}", "0", "PASS" if ok_m100 else "FAIL-META",
        ))
    except Exception as e_m100:
        print(f"   [ERR StreamRx -100p]: {e_m100}")
        print(header_fmt.format("StreamRx_v2.1a", "StreamRx N2048 -100p+76dB", m_st2["profile"][:11], f"{m_st2['airtime_s']:.2f}", f"{m_st2['effective_raw_kbps']:.1f}", f"{m_st2['encode_ms']:.0f}/ERR", "-", "-", "-", "FAIL"))

    # (59) Source_v2.1b: <=150 KiB zstd + clean public dict full-modem round-trip
    total += 1
    try:
        src_self = Path(__file__).resolve().read_bytes()
        s16_tx = src_self[:16_384]
        wav_d16, m_d16 = encode_bytes_to_audio(s16_tx, profile_name="pas-mlc", stereo=True, warm_wake=True)
        dec_d16, st_d16 = decode_audio_to_bytes(wav_d16)
        ok_d16 = (
            dec_d16 == s16_tx and st_d16["sha256_ok"]
            and m_d16["codec"] == "zstd" and m_d16.get("zstd_dict_id") == ZSTD_DICT_ID
            and (not m_d16["delta_mode"]) and (not st_d16["delta_mode"])
        )
        if ok_d16:
            passed += 1
        print(header_fmt.format(
            "Source_v2.1b", "zstd+pubDict <=150KB", m_d16["profile"][:11], f"{m_d16['airtime_s']:.2f}",
            f"{m_d16['effective_raw_kbps']:.1f}", f"{m_d16['encode_ms']:.0f}/{st_d16['decode_ms']:.0f}ms",
            f"{st_d16['payload_rs_corrected_bytes']}/{st_d16['payload_rs_erasures_declared']}",
            f"{st_d16['est_clock_drift_ppm']:+.1f}", "0", "PASS" if ok_d16 else "FAIL-META",
        ))
    except Exception as e_d16:
        print(f"   [ERR Source zstd+dict]: {e_d16}")
        print(header_fmt.format("Source_v2.1b", "zstd+pubDict <=150KB", "pas-mlc-ste", "-", "-", "-", "-", "-", "-", "FAIL"))

    # (60) Source_v2.1b: FL2 50B Rolling Delta on 451KB + Guardrail #1 Missed-Burst / Restart Recovery in StreamRxSession
    total += 1
    try:
        def _stream_once(wav_in: np.ndarray, d_cache: DeltaBaseCache) -> tuple[bytes, dict]:
            rx_pad = np.vstack([np.zeros((1024, 2), dtype=np.float64), wav_in, np.zeros((1024, 2), dtype=np.float64)])
            sx = StreamRxSession(ring_cap_frames=262144, delta_cache=d_cache)
            sx.push_f64(rx_pad)
            sx.mark_eos()
            sx.start()
            try:
                return sx.wait_result(timeout=30.0)
            finally:
                sx.close()

        v1 = src_self[:451_000]
        v2 = v1[:220_000] + (b" " * 25 + b"# v2.1b_delta_edit_v2\n   ") + v1[220_050:]
        v3 = v2[:220_000] + (b" " * 25 + b"# v2.1b_delta_edit_v3\n   ") + v2[220_050:]
        v4 = v3[:220_000] + (b" " * 25 + b"# v2.1b_delta_edit_v4\n   ") + v3[220_050:]
        p1_hex = hashlib.sha256(v1).digest()[:DELTA_PREFIX_BYTES].hex()
        p2_hex = hashlib.sha256(v2).digest()[:DELTA_PREFIX_BYTES].hex()

        # Burst 1 (cold v1 -> populates rx_cache)
        w_v1, m_v1 = encode_bytes_to_audio(v1, profile_name="pas-mlc", stereo=True, warm_wake=True)
        rx_cache = DeltaBaseCache()
        d_v1, st_v1 = _stream_once(w_v1, rx_cache)
        assert d_v1 == v1 and st_v1["causal_pass1_ok"] and (not m_v1["delta_mode"]) and (not st_v1["delta_mode"])

        # Burst 2 (50 B delta v1 -> v2, < 100 B wire payload, > 4,500x!)
        w_v2, m_v2 = encode_bytes_to_audio(v2, profile_name="pas-mlc", stereo=True, warm_wake=True, delta_base=v1)
        assert m_v2["codec"] == "zstd-delta" and m_v2["delta_mode"] and m_v2["compressed_bytes"] < 100
        d_v2, st_v2 = _stream_once(w_v2, rx_cache)
        assert d_v2 == v2 and st_v2["causal_pass1_ok"] and st_v2["delta_mode"] and st_v2["codec"] == "zstd-delta"

        # Burst 3 (delta v2 -> v3) fed to (a) fresh restart cache & (b) stale missed-burst cache (only v1)
        w_v3_d, m_v3_d = encode_bytes_to_audio(v3, profile_name="pas-mlc", stereo=True, warm_wake=True, delta_base=v2)
        fresh_cache = DeltaBaseCache()
        stale_cache = DeltaBaseCache()
        stale_cache.put(v1)
        for c_test, exp_avail in ((fresh_cache, ()), (stale_cache, (p1_hex,))):
            try:
                _stream_once(w_v3_d, c_test)
                raise AssertionError("Guardrail #1: StreamRxSession failed to raise DeltaBaseMismatchError")
            except DeltaBaseMismatchError as exc_g1:
                assert exc_g1.expected_prefix_hex == p2_hex and exc_g1.available_prefixes == exp_avail
            assert c_test.prefixes_hex() == exp_avail, "Guardrail #1: delta_cache mutated on mismatch!"

        # Burst 4 (cold v3 recovers BOTH fresh_cache and stale_cache cleanly!)
        w_v3_c, m_v3_c = encode_bytes_to_audio(v3, profile_name="pas-mlc", stereo=True, warm_wake=True)
        d_v3f, st_v3f = _stream_once(w_v3_c, fresh_cache)
        d_v3s, st_v3s = _stream_once(w_v3_c, stale_cache)
        assert d_v3f == v3 and d_v3s == v3 and st_v3f["causal_pass1_ok"] and (not st_v3f["delta_mode"])

        # Burst 5 (rolling delta v3 -> v4 immediately succeeds after cold recovery!)
        w_v4_d, m_v4_d = encode_bytes_to_audio(v4, profile_name="pas-mlc", stereo=True, warm_wake=True, delta_base=v3)
        d_v4f, st_v4f = _stream_once(w_v4_d, fresh_cache)
        ok_g1 = (
            d_v4f == v4 and st_v4f["causal_pass1_ok"] and st_v4f["delta_mode"]
            and m_v2["compressed_bytes"] < 100 and m_v4_d["compressed_bytes"] < 100
        )
        if ok_g1:
            passed += 1
        print(header_fmt.format(
            "Source_v2.1b", "FL2 Delta + Guardrail #1", m_v2["profile"][:11], f"{m_v2['airtime_s']:.2f}",
            f"{m_v2['effective_raw_kbps']:.1f}", f"{m_v2['encode_ms']:.0f}/{st_v2['post_airtime_ms']:.1f}ms",
            f"{st_v2['payload_rs_corrected_bytes']}/{st_v2['payload_rs_erasures_declared']}",
            f"{st_v2['est_clock_drift_ppm']:+.1f}", "0", "PASS" if ok_g1 else "FAIL-META",
        ))
    except Exception as e_g1:
        print(f"   [ERR FL2 Delta+Guardrail #1]: {e_g1}")
        print(header_fmt.format("Source_v2.1b", "FL2 Delta + Guardrail #1", "pas-mlc-ste", "-", "-", "-", "-", "-", "-", "FAIL"))

    # (61) v2.2 pas-mlc-v2 (id=18) N=8192 + N=2048: Pre-ESS Stage-2 RS + Widened 3620..3632 / 905..908 Notches
    #      + Un-notched Tonal Spur Recovery + CoreAudio HAL Buffer-Layout Selftest!
    total += 1
    try:
        spv1_v22 = _get_shannon_phy()
        if sys.platform == "darwin":
            ca_lib = spv1_v22.load_coreaudio_hal_lib()
            assert int(ca_lib.ca_selftest_buffer_layouts()) == 0, "coreaudio_hal layout selftest failed"
        p_v22_l = PROFILES["pas-mlc-v2"]
        p_v22_s = _resolve_mlc_profile(p_v22_l, 2048 * RATE_MULT)
        assert p_v22_l.id == 18 and p_v22_l.pas_mode == "mlc2"
        assert p_v22_l.notched_bins == tuple(range(3620, 3633))
        assert p_v22_s.notched_bins == (905, 906, 907, 908)
        rng_v22 = np.random.default_rng(20261224)
        # N=8192 Long with simultaneous cold-start bin 3623 + un-notched bin 1500 spur + +12 ppm + 76.5 dB AWGN
        raw_v22_l = rng_v22.integers(0, 256, size=460_000, dtype=np.uint8).tobytes()
        wav_v22_l, m_v22_l = encode_bytes_to_audio(raw_v22_l, profile_name="pas-mlc-v2", stereo=True, warm_wake=False)
        assert m_v22_l["n_fft"] == 8192 * RATE_MULT
        y_v22 = np.vstack([np.zeros((2048, 2)), wav_v22_l, np.zeros((2048, 2))])
        t_v22 = np.arange(len(y_v22), dtype=np.float64) / float(FS)
        y_v22[:, 0] += 1.8e-5 * np.sin(2.0 * math.pi * (3623.0 * FS / (8192.0 * RATE_MULT)) * t_v22 + 0.3)
        y_v22[:, 1] += 1.6e-5 * np.cos(2.0 * math.pi * (3623.0 * FS / (8192.0 * RATE_MULT)) * t_v22 + 1.1)
        y_v22[:, 0] += 8.0e-6 * np.sin(2.0 * math.pi * (1500.0 * FS / (8192.0 * RATE_MULT)) * t_v22 + 0.7)
        y_v22[:, 1] += 7.2e-6 * np.cos(2.0 * math.pi * (1500.0 * FS / (8192.0 * RATE_MULT)) * t_v22 + 1.4)
        sc_v22 = 1.0 + 12.0e-6
        tq_v22 = np.arange(int(math.floor((len(y_v22) - 1) * sc_v22)), dtype=np.float64) / sc_v22
        y_v22 = _resample_poly_sinc_stereo(y_v22, tq_v22)
        rms_v22 = float(np.sqrt(np.mean(wav_v22_l[GUARD_LEAD : -int(0.05 * FS)] ** 2)))
        y_v22 += rng_v22.normal(0.0, rms_v22 * 10.0 ** (-76.5 / 20.0), y_v22.shape)
        dec_v22_l, st_v22_l = _run_paced_stream(StreamRxSession(ring_cap_frames=262144), y_v22, pace=8.0, cb_frames=2048)

        # N=2048 Short with cold-start bin 3623 (905.75) spur -> must clear causal Pass-1!
        raw_v22_s = rng_v22.integers(0, 256, size=60_000, dtype=np.uint8).tobytes()
        wav_v22_s, m_v22_s = encode_bytes_to_audio(raw_v22_s, profile_name="pas-mlc-v2", stereo=True, warm_wake=False)
        assert m_v22_s["n_fft"] == 2048 * RATE_MULT
        y_v22s = np.vstack([np.zeros((2048, 2)), wav_v22_s, np.zeros((2048, 2))])
        t_v22s = np.arange(len(y_v22s), dtype=np.float64) / float(FS)
        y_v22s[:, 0] += 3.6e-5 * np.sin(2.0 * math.pi * (3623.0 * FS / (8192.0 * RATE_MULT)) * t_v22s + 0.2)
        y_v22s[:, 1] += 3.2e-5 * np.cos(2.0 * math.pi * (3623.0 * FS / (8192.0 * RATE_MULT)) * t_v22s + 0.9)
        rms_v22s = float(np.sqrt(np.mean(wav_v22_s[GUARD_LEAD : -int(0.01 * FS)] ** 2)))
        y_v22s += rng_v22.normal(0.0, rms_v22s * 10.0 ** (-76.5 / 20.0), y_v22s.shape)
        dec_v22_s, st_v22_s = _run_paced_stream(StreamRxSession(ring_cap_frames=131072), y_v22s, pace=8.0, cb_frames=1024)

        ok_v22 = (
            dec_v22_l == raw_v22_l and st_v22_l["sha256_ok"]
            and st_v22_l["causal_pass1_ok"] and (not st_v22_l["rescue_triggered"])
            and st_v22_l.get("rs_s2_fixes", 0) > 0 and st_v22_l.get("cauchy_used", -1) == 0
            and dec_v22_s == raw_v22_s and st_v22_s["sha256_ok"]
            and st_v22_s["causal_pass1_ok"] and (not st_v22_s["rescue_triggered"])
        )
        if ok_v22:
            passed += 1
        print(header_fmt.format(
            "MLC_v2.2_id18", "id=18 Pre-ESS RS+Notch", m_v22_l["profile"][:11], f"{m_v22_l['airtime_s']:.2f}",
            f"{m_v22_l['net_wire_kbps']:.1f}w", f"{m_v22_l['encode_ms']:.0f}/{st_v22_l['post_airtime_ms']:.1f}ms",
            f"s2={st_v22_l.get('rs_s2_fixes',0)}/c={st_v22_l.get('cauchy_used',0)}",
            f"{st_v22_l['est_clock_drift_ppm']:+.1f}", "0", "PASS" if ok_v22 else "FAIL-META",
        ))
    except Exception as e_v22:
        print(f"   [ERR MLC_v2.2_id18]: {e_v22}")
        print(header_fmt.format("MLC_v2.2_id18", "id=18 Pre-ESS RS+Notch", "pas-mlc-v2-", "-", "-", "-", "-", "-", "-", "FAIL"))

    # Multi-rate 96 kHz & 192 kHz PAS-16M ultrasonic water-filling smoke tests (restores original FS after!)
    orig_fs = FS
    try:
        for mr_fs in (96_000, 192_000):
            total += 1
            configure_sample_rate(mr_fs)
            rng_mr = np.random.default_rng(0x192000 + mr_fs)
            pay_mr = bytes(rng_mr.integers(32, 126, size=180_000, dtype=np.uint8).tolist())
            tx_mr, tx_mr_meta = encode_bytes_to_audio(
                pay_mr, profile_name="pas-16m", n_cp=PROFILE_DEFAULT_CP["pas-16m"], stereo=True, filename="mr.txt"
            )
            pad_mr = 4000 * RATE_MULT
            Lm = 1.00 * tx_mr[:, 0] + 0.010 * np.roll(tx_mr[:, 1], 2)
            Rm = 0.82 * tx_mr[:, 1] - 0.008 * np.roll(tx_mr[:, 0], 1)
            ym = np.column_stack([
                np.concatenate([np.zeros(pad_mr), Lm, np.zeros(pad_mr)]),
                np.concatenate([np.zeros(pad_mr), Rm, np.zeros(pad_mr)]),
            ])
            sc_m = 1.0 + 15.0 * 1e-6
            tq_m = np.arange(int(math.floor((len(ym) - 1) * sc_m)), dtype=np.float64) / sc_m
            ym = _resample_poly_sinc_stereo(ym, tq_m)
            sp_m = float(np.mean(tx_mr[GUARD_LEAD : -int(0.05 * FS)] ** 2) + 1e-12)
            rx_mr = ym + rng_mr.normal(0.0, math.sqrt(sp_m / (10.0 ** (78.0 / 10.0))), ym.shape)
            sc_lbl = f"PAS-16M {mr_fs // 1000}kHz (N={N_FFT})"
            try:
                dec_m, rx_m_meta = decode_audio_to_bytes(rx_mr)
                ok_m = (dec_m == pay_mr) and rx_m_meta["sha256_ok"]
                verdict_m = "PASS" if ok_m else "FAIL-META"
                if ok_m:
                    passed += 1
                rs_m = f"{rx_m_meta['payload_rs_corrected_bytes']}/{rx_m_meta['payload_rs_erasures_declared']}"
                ppm_m = f"{rx_m_meta['est_clock_drift_ppm']:+.1f}"
                knk_m = str(rx_m_meta["knocks_gated"])
                lat_m = f"{tx_mr_meta['encode_ms']:.0f}/{rx_m_meta['decode_ms']:.0f}ms"
            except Exception as e:
                verdict_m, rs_m, ppm_m, knk_m, lat_m = "FAIL", "-", "-", "-", f"{tx_mr_meta['encode_ms']:.0f}/ERR"
                print(f"   [ERR MR_{mr_fs // 1000}k / {sc_lbl}]: {e}")
            print(header_fmt.format(
                f"MR_{mr_fs // 1000}k",
                sc_lbl[:28],
                tx_mr_meta["profile"][:11],
                f"{tx_mr_meta['airtime_s']:.2f}",
                f"{tx_mr_meta['net_wire_kbps']:.1f}w",
                lat_m,
                rs_m,
                ppm_m,
                knk_m,
                verdict_m,
            ))
    finally:
        configure_sample_rate(orig_fs)

    print("-" * 118)
    print(f"KILL-TEST SUMMARY: {passed}/{total} PASSED (100% bit-exact SHA-256 verification)")
    return 0 if passed == total else 1


# =============================================================================
# 12. CLI Entrypoint
# =============================================================================

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Wirecast Clip-Only Multi-Rate (48/96/192 kHz) Stereo 2x2 MIMO PAS-LDPC OFDM Modem v1.0 (RAM-only UTF-8 pbcopy)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser(
        "listen",
        help="Continuous RAM-only clipboard daemon: receives UTF-8 __clip__.* into pbcopy (zero disk writes)",
    )
    p_ls.add_argument("--device", default="Line IN", help="CoreAudio input substring/index (default 'Line IN')")
    p_ls.add_argument("--backend", choices=["auto", "coreaudio", "sounddevice", "ffmpeg"], default="auto")
    p_ls.add_argument("--stealth", action="store_true")
    p_ls.add_argument("--clip-only", action="store_true", help="(Always enabled; kept for CLI compatibility)")
    p_ls.add_argument("--max-clip-kb", type=int, default=512, help="Max accepted UTF-8 clipboard size in KB (default 512)")
    p_ls.add_argument("--fs", type=int, choices=[48000, 96000, 192000], default=48000, help="Sample rate in Hz (48000/96000/192000)")
    p_ls.add_argument("--cal-pas", type=Path, default=None, help="Optional hardware-calibrated PAS band JSON")
    p_ls.add_argument("--diag", action="store_true", help="Compute full-capture 4x RX true peak telemetry")

    sub.add_parser("devices", help="List macOS CoreAudio / avfoundation audio input devices")

    p_st = sub.add_parser(
        "selftest",
        help="Run synthetic DSP + clip-only enforcement kill-test (in-memory only, zero disk writes)",
    )
    p_st.add_argument("--bundle", type=Path, default=Path("speedcast_engineer_handoff_bundle.zip"))
    p_st.add_argument("--fs", type=int, choices=[48000, 96000, 192000], default=48000, help="Base sample rate in Hz")
    p_st.add_argument("--cal-pas", type=Path, default=None, help="Optional hardware-calibrated PAS band JSON")

    args = ap.parse_args(argv)
    if hasattr(args, "fs"):
        configure_sample_rate(args.fs, cal_pas_path=getattr(args, "cal_pas", None))
    if args.cmd == "devices":
        return list_avfoundation_devices()
    if args.cmd == "listen":
        listen_daemon_mac_b(
            args.device,
            stealth=args.stealth,
            backend=args.backend,
            max_clip_kb=args.max_clip_kb,
            diag=args.diag,
        )
        return 0
    if args.cmd == "selftest":
        return run_selftest(args.bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""bench_mlx_rans.py — Chunk-Parallel MLX Neural rANS Codec & Kill-Test Benchmark.

Benchmarks zstd -19, repo-trained 128 KB zstd dictionary, lzma -6, and step-matched
batched MLX + C99 rans32.c on real source code / text payloads, reporting:
  - Wire (B), Ratio, bits/B
  - Enc(ms) [GPU / C99], Dec(ms) [GPU / C99]
  - Air48k(s), Eff48k(Mbps), Wall48k(Mbps), PipelinedWall48k(Mbps)
  - Exact SHA-256 bit-exactness and cross-Mac deterministic logit-q verification.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import lzma
import math
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from mlx_rans_codec import (
    NativeZstd,
    load_mlx_model,
    load_rans_lib,
    mlx_rans_decode,
    mlx_rans_encode,
)


# =============================================================================
# 1. C99 rANS Self-Test (Bijectivity, Escapes, Non-Finite Guards, Quant Tie-Break)
# =============================================================================

def run_rans_selftest() -> int:
    lib = load_rans_lib()
    u8p, u16p, u32p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint32)
    i32p, f32p = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)

    rng = np.random.default_rng(20261223)
    B, T, K, V = 64, 160, 512, 151_936
    chunk_lens = np.array([T if b < 48 else T - 1 for b in range(B)], dtype=np.int32)

    base_logits = -1.15 * np.log1p(np.arange(K, dtype=np.float32))
    sym_start = np.zeros((B, T), dtype=np.uint16)
    sym_freq = np.zeros((B, T), dtype=np.uint16)
    esc_tok = np.full((B, T), -1, dtype=np.int32)
    esc_cnt_tx = np.zeros(B, dtype=np.int32)

    step_ids_list, step_lg_list, step_lse_list, step_tgt_list = [], [], [], []
    entropy_bits = 0.0
    total_toks = int(chunk_lens.sum())

    t0 = time.perf_counter()
    for t in range(T):
        active = (t < chunk_lens).astype(np.uint8)
        top_ids = np.vstack([rng.choice(V, size=K, replace=False).astype(np.int32) for _ in range(B)])
        top_lg = np.ascontiguousarray(base_logits[None, :] + rng.normal(0.0, 0.35, size=(B, K)).astype(np.float32))
        if t == 7:
            top_lg[0, 3] = np.nan
        p_raw = np.exp(np.nan_to_num(top_lg.astype(np.float64), nan=-50.0))
        sum_p = np.sum(p_raw, axis=1)
        lse = np.log(sum_p / 0.98).astype(np.float32)

        tgts = np.empty(B, dtype=np.int32)
        for b in range(B):
            if not active[b]:
                tgts[b] = 0
                continue
            if rng.random() < 0.02:
                tgts[b] = int(rng.integers(0, V))
                entropy_bits += -math.log2(0.02 / V)
            else:
                pb = p_raw[b] / sum_p[b]
                idx = int(rng.choice(K, p=pb))
                tgts[b] = int(top_ids[b, idx])
                entropy_bits += -math.log2(max(float(pb[idx]) * 0.98, 1e-12))

        rc = int(lib.rans_tx_record_step_batch(
            B, K, t, T,
            active.ctypes.data_as(u8p), tgts.ctypes.data_as(i32p),
            top_ids.ctypes.data_as(i32p), top_lg.ctypes.data_as(f32p), lse.ctypes.data_as(f32p),
            sym_start.ctypes.data_as(u16p), sym_freq.ctypes.data_as(u16p),
            esc_tok.ctypes.data_as(i32p), esc_cnt_tx.ctypes.data_as(i32p),
        ))
        assert rc == 0
        step_ids_list.append(top_ids)
        step_lg_list.append(top_lg)
        step_lse_list.append(lse)
        step_tgt_list.append(tgts)

    stride = 3 * T + 8
    batch_u16 = np.empty((B, stride), dtype=np.uint16)
    lens_u16 = np.empty(B, dtype=np.int32)
    assert int(lib.rans_tx_finalize_batch(
        B, T, V,
        chunk_lens.ctypes.data_as(i32p),
        sym_start.ctypes.data_as(u16p), sym_freq.ctypes.data_as(u16p),
        esc_tok.ctypes.data_as(i32p),
        batch_u16.ctypes.data_as(u16p), stride, lens_u16.ctypes.data_as(i32p),
    )) == 0
    chunks_u16 = [batch_u16[b, : int(lens_u16[b])].copy() for b in range(B)]
    enc_ms = (time.perf_counter() - t0) * 1000.0

    all_u16 = np.ascontiguousarray(np.concatenate(chunks_u16), dtype=np.uint16)
    offsets = np.ascontiguousarray(np.cumsum([0] + lens_u16[:-1].tolist()), dtype=np.int32)
    states = np.zeros(B, dtype=np.uint32)
    read_pos = np.zeros(B, dtype=np.int32)
    esc_cnt_rx = np.zeros(B, dtype=np.int32)

    t1 = time.perf_counter()
    assert int(lib.rans_rx_init_batch(
        B, all_u16.ctypes.data_as(u16p), offsets.ctypes.data_as(i32p), lens_u16.ctypes.data_as(i32p),
        states.ctypes.data_as(u32p), read_pos.ctypes.data_as(i32p),
    )) == 0

    for t in range(T):
        active = (t < chunk_lens).astype(np.uint8)
        out_tok = np.zeros(B, dtype=np.int32)
        rc = int(lib.rans_rx_decode_step_batch(
            B, K, V,
            active.ctypes.data_as(u8p),
            step_ids_list[t].ctypes.data_as(i32p),
            step_lg_list[t].ctypes.data_as(f32p),
            step_lse_list[t].ctypes.data_as(f32p),
            all_u16.ctypes.data_as(u16p), offsets.ctypes.data_as(i32p), lens_u16.ctypes.data_as(i32p),
            states.ctypes.data_as(u32p), read_pos.ctypes.data_as(i32p),
            out_tok.ctypes.data_as(i32p), esc_cnt_rx.ctypes.data_as(i32p),
        ))
        assert rc == 0
        for b in range(B):
            if active[b]:
                assert out_tok[b] == step_tgt_list[t][b], f"Mismatch at b={b}, t={t}: {out_tok[b]} != {step_tgt_list[t][b]}"

    bad = int(lib.rans_rx_verify_batch(
        B, states.ctypes.data_as(u32p), read_pos.ctypes.data_as(i32p), lens_u16.ctypes.data_as(i32p)
    ))
    dec_ms = (time.perf_counter() - t1) * 1000.0
    assert bad == 0 and np.array_equal(esc_cnt_tx, esc_cnt_rx)

    # Verify deterministic quantized-logit tie-break immunity under synthetic +/-0.004 nat ULP noise
    # (1000x larger than 1-ULP float32 Metal drift!)
    try:
        import mlx.core as mx
        from mlx_rans_codec import _make_topk_extractor
        ext_q = _make_topk_extractor(mx, top_k=64, vocab_size=4096, logit_q=32, use_compile=True)
        # Construct logits sitting on exact 1/32 grid centers with intentional ties at rank 64
        grid_vals = (rng.integers(-120, 1, size=(16, 4096)).astype(np.float32)) / 32.0
        # Inject random +/- 0.004 nat perturbation (<< half-step 0.015625, >> Metal ULP ~1e-6)
        noise = rng.uniform(-0.004, 0.004, size=grid_vals.shape).astype(np.float32)
        l1, i1, g1 = ext_q(mx.array(grid_vals))
        l2, i2, g2 = ext_q(mx.array(grid_vals + noise))
        mx.eval(l1, i1, g1, l2, i2, g2)
        # Sets of top-K IDs sorted must be 100% identical despite massive ties and +/-0.004 nat noise!
        s1 = np.sort(np.asarray(i1), axis=-1)
        s2 = np.sort(np.asarray(i2), axis=-1)
        assert np.array_equal(s1, s2), "Quantized top-K tie-break diverged under sub-step perturbation!"
        assert np.array_equal(np.asarray(l1), np.asarray(l2)), "Quantized LSE diverged!"
        q_note = "PASS (16x4096 ties + +/-0.004 nat noise -> 100% identical top-K & LSE)"
    except ImportError:
        q_note = "SKIP (MLX not in this venv)"

    coded_bits = int(all_u16.size) * 16 - B * 32
    b_per_tok = coded_bits / float(total_toks)
    h_per_tok = entropy_bits / float(total_toks)
    print(f"[rans32.c SELFTEST] PASS | {B} chunks x {T} steps ({total_toks:,} toks, V={V:,}, K={K})")
    print(f"  Escapes={int(esc_cnt_tx.sum())} ({100.0 * esc_cnt_tx.sum() / total_toks:.2f}%) | "
          f"Rate={b_per_tok:.4f} vs H={h_per_tok:.4f} b/tok (overhead={b_per_tok - h_per_tok:+.4f} b/tok)")
    print(f"  C99 enc={enc_ms:.1f} ms | C99 dec={dec_ms:.1f} ms | Terminal state verify: {B}/{B} EXACT")
    print(f"  Deterministic logit-q=32 tie-break check: {q_note}")
    return 0


# =============================================================================
# 2. Honest v2.0.1 48 kHz Airtime & Streaming Pipeline Models
# =============================================================================

def airtime_v201_48k(wire_bytes: int) -> float:
    """Modeled v2.0.1 pas-mlc 48 kHz airtime (short-burst N=2048 <400 KB, long N=8192 >=400 KB)."""
    if wire_bytes < 400_000:
        return 0.35 + (wire_bytes * 8.0) / 864_000.0
    return 0.60 + (wire_bytes * 8.0) / 1_021_000.0


def compute_metrics(
    raw_bytes_len: int,
    wire_bytes: int,
    enc_ms: float,
    dec_ms: float,
    n_waves: int = 1,
) -> dict[str, float]:
    """Compute Eff48k, unpipelined Wall48k, and honest RX-overlapped PipelinedWall48k."""
    air_s = airtime_v201_48k(wire_bytes)
    enc_s = enc_ms / 1000.0
    dec_s = dec_ms / 1000.0

    eff_mbps = (raw_bytes_len * 8.0) / (air_s * 1e6)
    wall_s = enc_s + air_s + dec_s
    wall_mbps = (raw_bytes_len * 8.0) / (wall_s * 1e6)

    # Honest PipelinedWall48k (Track 1 streaming RX overlap):
    # - Single wave (step-interleaved u16 wire framing): RX starts decoding after preamble + 1st CW (~0.47 s).
    #   TX still encodes upfront (LIFO rANS needs chunk completion), then wire + RX decode overlap:
    #   T_pipe_rx = T_enc + max(T_air, T_first_cw + T_dec)
    # - Multi-wave (W >= 2 waves): Wave 0 finishes TX encode in T_enc/W, transmits immediately while Wave 1 encodes,
    #   and RX decodes Wave w while Wave w+1 arrives:
    #   T_pipe_multi = (T_enc / W) + max(T_enc * (W - 1) / W, T_air) + (T_dec / W)
    #   (We report the conservative RX-overlapped time when W == 1, and BOTH when W >= 2!)
    first_cw_s = min(air_s, 0.35 + 0.12)  # preamble 0.35 s + ~13 KB first CW
    pipe_rx_s = enc_s + max(air_s, first_cw_s + dec_s)
    pipe_rx_mbps = (raw_bytes_len * 8.0) / (pipe_rx_s * 1e6)

    if n_waves >= 2:
        w = float(n_waves)
        # Wave-pipelined TX+Wire+RX steady-state schedule
        pipe_wave_s = (enc_s / w) + max(enc_s * (w - 1.0) / w, air_s, dec_s * (w - 1.0) / w) + (dec_s / w)
    else:
        pipe_wave_s = pipe_rx_s
    pipe_wave_mbps = (raw_bytes_len * 8.0) / (pipe_wave_s * 1e6)

    return {
        "air_48k_s": round(air_s, 3),
        "eff_48k_mbps": round(eff_mbps, 2),
        "wall_48k_s": round(wall_s, 3),
        "wall_48k_mbps": round(wall_mbps, 2),
        "pipe_rx_48k_s": round(pipe_rx_s, 3),
        "pipe_rx_48k_mbps": round(pipe_rx_mbps, 2),
        "pipe_wave_48k_s": round(pipe_wave_s, 3),
        "pipe_wave_48k_mbps": round(pipe_wave_mbps, 2),
    }


# =============================================================================
# 3. Head-to-Head Wire & Wall-Clock Benchmark
# =============================================================================

def run_benchmark(args: argparse.Namespace) -> int:
    raw = args.input.read_bytes()
    sha_in = hashlib.sha256(raw).hexdigest()
    lib = load_rans_lib()
    zstd = NativeZstd()

    rows: list[dict[str, Any]] = []

    print("=" * 134)
    print(f"MLX NEURAL rANS BENCHMARK | File: {args.input.name} ({len(raw):,} B, sha256={sha_in[:12]})")
    print("=" * 134)
    fmt = "{:<36} {:>9} {:>6} {:>8} {:>8} {:>7} {:>8} {:>8} {:>9} {:>6}"
    print(fmt.format("Codec", "Wire (B)", "Ratio", "Enc(ms)", "Dec(ms)", "Air48k", "Eff48k", "Wall48k", "Pipe48k", "SHA256"))
    print("-" * 134)

    def _record_row(
        name: str,
        wire_b: int,
        enc_ms: float,
        dec_ms: float,
        ok: bool,
        extra: Optional[dict[str, Any]] = None,
        n_waves: int = 1,
    ) -> None:
        m = compute_metrics(len(raw), wire_b, enc_ms, dec_ms, n_waves=n_waves)
        pipe_show = m["pipe_rx_48k_mbps"] if n_waves == 1 else m["pipe_wave_48k_mbps"]
        print(fmt.format(
            name[:36], f"{wire_b:,}", f"{len(raw) / wire_b:.2f}x",
            f"{enc_ms:.1f}", f"{dec_ms:.1f}", f"{m['air_48k_s']:.2f}s",
            f"{m['eff_48k_mbps']:.2f}M", f"{m['wall_48k_mbps']:.2f}M",
            f"{pipe_show:.2f}M", "EXACT" if ok else "FAIL",
        ))
        rec_row: dict[str, Any] = {
            "codec": name,
            "file": args.input.name,
            "raw_bytes": len(raw),
            "wire_bytes": wire_b,
            "ratio": round(len(raw) / wire_b, 3),
            "bits_per_byte": round((wire_b * 8.0) / len(raw), 4),
            "enc_ms": round(enc_ms, 2),
            "dec_ms": round(dec_ms, 2),
            "sha256_exact": ok,
            **m,
        }
        if extra:
            rec_row.update(extra)
        rows.append(rec_row)

    # 1) zstd -19 baseline & optional repo-trained dictionary
    if zstd.available:
        zb, zr, em, dm = zstd.compress_and_decompress(raw, level=19)
        _record_row("zstd -19", len(zb), em, dm, zr == raw)
        if args.zstd_dict and args.zstd_dict.exists():
            db = args.zstd_dict.read_bytes()
            zdb, zdr, em, dm = zstd.compress_and_decompress(raw, level=19, dict_bytes=db)
            _record_row(f"zstd -19 + {len(db) // 1024}KB dict", len(zdb), em, dm, zdr == raw, {"dict_bytes": len(db)})

    # 2) lzma -6 baseline
    t0 = time.perf_counter()
    lzb = lzma.compress(raw, preset=6)
    em = (time.perf_counter() - t0) * 1e3
    t1 = time.perf_counter()
    lzr = lzma.decompress(lzb)
    dm = (time.perf_counter() - t1) * 1e3
    _record_row("lzma -6 (v2.0.1 baseline)", len(lzb), em, dm, lzr == raw)

    # 3) Batched MLX + C99 rANS models
    for model_name in args.models:
        short = model_name.split("/")[-1]
        mx, model, tok, make_cache = load_mlx_model(model_name)
        blob, es = mlx_rans_encode(
            raw, model_name, lib, mx, model, tok, make_cache,
            batch_size=args.batch,
            top_k=args.top_k,
            max_chunk_toks=args.max_chunk_toks,
            logit_q=args.logit_q,
            kv_bits=args.kv_bits,
            use_compile=not args.no_compile,
            async_pipe=not args.no_async_pipe,
            prefix_toks=args.prefix_toks,
            align_newlines=not args.no_align_newlines,
            bucket_m=args.bucket_m,
        )
        rec, ds = mlx_rans_decode(
            blob, model_name, lib, mx, model, tok, make_cache,
            use_compile=not args.no_compile,
        )
        ok = (rec == raw)
        tag = f"mlx:{short[:18]} B{args.batch}K{args.top_k}"
        if args.logit_q:
            tag += f"q{args.logit_q}"
        if args.kv_bits:
            tag += f"kv{args.kv_bits}"
        if args.prefix_toks:
            tag += f"p{args.prefix_toks}"
        if args.bucket_m:
            tag += f"m{args.bucket_m}"
        _record_row(
            tag, len(blob), es["enc_total_ms"], ds["dec_total_ms"], ok,
            extra={
                "model": model_name,
                "enc": es,
                "dec": ds,
            },
            n_waves=es["n_waves"],
        )
        print(
            f"   -> {es['n_tokens']:,} toks | {es['n_chunks']} chunks ({es['n_waves']}w, B={args.batch}, K={args.top_k}, "
            f"q={args.logit_q}, kv={args.kv_bits}, pre={es['prefix_toks']}) | "
            f"esc={es['escape_pct']:.2f}% | {es['bits_per_byte']:.3f} b/B | "
            f"enc(GPU/C99)={es['enc_gpu_ms']:.0f}/{es['enc_c99_ms']:.0f}ms ({es['enc_tok_per_s']:,.0f} tok/s) | "
            f"dec(GPU/C99)={ds['dec_gpu_ms']:.0f}/{ds['dec_c99_ms']:.0f}ms ({ds['dec_tok_per_s']:,.0f} tok/s)"
        )
        # Release GPU memory between models
        del model, tok
        mx.clear_cache()

    print("-" * 134)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"input": str(args.input), "sha256": sha_in, "rows": rows}, indent=2))
        print(f"Saved JSON results -> {args.json_out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Chunk-Parallel MLX Neural rANS Codec & Kill-Test Benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Verify rans32.c compilation, bijectivity, escapes, and entropy overhead")

    p_b = sub.add_parser("bench", help="Benchmark zstd, lzma, and batched MLX-rANS on a file")
    p_b.add_argument("input", type=Path)
    p_b.add_argument("--models", nargs="*", default=["mlx-community/SmolLM2-135M-Instruct-8bit"])
    p_b.add_argument("--batch", type=int, default=128)
    p_b.add_argument("--top-k", type=int, default=512)
    p_b.add_argument("--max-chunk-toks", type=int, default=1024)
    p_b.add_argument("--logit-q", type=int, default=0, help="Quantize logits to 1/q nats with deterministic tie-breaking (e.g. 32)")
    p_b.add_argument("--kv-bits", type=int, default=0, help="KV-cache quantization bits (0=fp16/bf16, 8=8-bit)")
    p_b.add_argument("--prefix-toks", type=int, default=0, help="Shared file-header prefix tokens for warm-start")
    p_b.add_argument("--bucket-m", type=int, default=2048, help="O(V) strided bucket-argmax candidate count (0=exact full-V)")
    p_b.add_argument("--no-compile", action="store_true")
    p_b.add_argument("--no-async-pipe", action="store_true")
    p_b.add_argument("--no-align-newlines", action="store_true")
    p_b.add_argument("--zstd-dict", type=Path, default=None)
    p_b.add_argument("--json-out", type=Path, default=None)

    p_e = sub.add_parser("encode", help="Encode file to cross-Mac verifiable .mr01/.mr02 blob")
    p_e.add_argument("input", type=Path)
    p_e.add_argument("-o", "--out", type=Path, required=True)
    p_e.add_argument("--model", required=True)
    p_e.add_argument("--batch", type=int, default=128)
    p_e.add_argument("--top-k", type=int, default=512)
    p_e.add_argument("--max-chunk-toks", type=int, default=1024)
    p_e.add_argument("--logit-q", type=int, default=32)
    p_e.add_argument("--kv-bits", type=int, default=0)
    p_e.add_argument("--prefix-toks", type=int, default=0)
    p_e.add_argument("--bucket-m", type=int, default=2048)
    p_e.add_argument("--no-compile", action="store_true")
    p_e.add_argument("--no-async-pipe", action="store_true")
    p_e.add_argument("--no-align-newlines", action="store_true")

    p_d = sub.add_parser("decode", help="Decode .mr01/.mr02 blob and verify SHA-256")
    p_d.add_argument("blob", type=Path)
    p_d.add_argument("-o", "--out", type=Path, required=True)
    p_d.add_argument("--model", required=True)
    p_d.add_argument("--no-compile", action="store_true")

    args = ap.parse_args()
    if args.cmd == "selftest":
        return run_rans_selftest()
    if args.cmd == "bench":
        return run_benchmark(args)
    if args.cmd == "encode":
        lib = load_rans_lib()
        mx, model, tok, make_cache = load_mlx_model(args.model)
        raw = args.input.read_bytes()
        blob, st = mlx_rans_encode(
            raw, args.model, lib, mx, model, tok, make_cache,
            batch_size=args.batch, top_k=args.top_k, max_chunk_toks=args.max_chunk_toks,
            logit_q=args.logit_q, kv_bits=args.kv_bits,
            use_compile=not args.no_compile, async_pipe=not args.no_async_pipe,
            prefix_toks=args.prefix_toks, align_newlines=not args.no_align_newlines,
            bucket_m=args.bucket_m,
        )
        args.out.write_bytes(blob)
        print(f"Encoded {args.input} -> {args.out} (raw_sha256={hashlib.sha256(raw).hexdigest()}): {st}")
        return 0
    if args.cmd == "decode":
        lib = load_rans_lib()
        mx, model, tok, make_cache = load_mlx_model(args.model)
        raw, st = mlx_rans_decode(
            args.blob.read_bytes(), args.model, lib, mx, model, tok, make_cache,
            use_compile=not args.no_compile,
        )
        args.out.write_bytes(raw)
        print(f"Decoded {args.blob} -> {args.out} (sha256={hashlib.sha256(raw).hexdigest()}): {st}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

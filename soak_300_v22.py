#!/usr/bin/env -S uv run -q --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""soak_300_v22.py — Two-Mac 300-Burst Physical Hardware Soak Harness for SpeedCast v2.2 (id=18).

Zero PortAudio / sounddevice required on macOS: runs native C99 CoreAudio HAL TX (`CoreAudioTxStream`)
on Mac A and native C99 CoreAudio HAL RX (`CoreAudioRxStream`) -> `StreamRxSession` (`StereoRing` +
`vDSP_fft_zroptD` + Pre-ESS Stage-2 `RS(255,251)`) on Mac B.

Guardrails enforced by construction:
  1. `id=18` (`pas-mlc-v2`): pre-ESS systematic reverse-concatenation `RS(255,251)` with Gray-plane
     bijection (repairs `0<->63` ESS boundary wraps BEFORE `ess_decode`), `-0.60 dB` global shift,
     widened `3620..3632` (`N=8192`) & `905..908` (`N=2048`) notches, and `p_s=6` Cauchy parity.
  2. Full `500 ms` wake tone (`warm_wake=False`) kept intact on BOTH QPSK control markers AND data
     bursts so Apple USB-C DAC hardware anti-pop never swallows preamble energy.
  3. Full Guardrail #4 per-burst telemetry logged to JSONL: `rs_s2_fixes`, `s2_erased_bins`,
     `s2_erased_syms`, `cauchy_used`, `hal_slips`, `hal_overloads`, `ring_drops`, `tx_underflows`,
     `ldpc_cw_ok`, `ldpc_cws`, `chase1_salvaged`, `chase1_band_hist`, `evm_db`, `nlc_gain_db`,
     `dd_ce_gain_db`, `teq_gain_db`, `ppm`, `rx_pk1_dbfs`, `rx_pk4_dbfs`, `post_airtime_ms`,
     `causal_pass1_ok`, `rescue_triggered`, `sha256_ok`.

Usage:
  Self-check (offline deterministic round-trip + CoreAudio HAL layout check):
    uv run --script soak_300_v22.py --role selfcheck

  Mac B (Receiver — start first):
    uv run --script soak_300_v22.py --role rx --device "CUBILUX" --out soak_v22_rx.jsonl --save-fail-pcm /tmp/soak_v22_fails

  Mac A (Transmitter — start after Mac B says LISTENING):
    uv run --script soak_300_v22.py --role tx --device "USB-C" --n-bursts 300 --out soak_v22_tx.jsonl

  Analyze completed JSONL (including post-soak slack audit for tightening id=18 toward ~990-1000 kbps):
    uv run --script soak_300_v22.py --role analyze --rx-log soak_v22_rx.jsonl [--tx-log soak_v22_tx.jsonl]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import signal as py_signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy import signal

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import shannon_phy_v1 as spv1  # noqa: E402
import speedcast_modem as sm  # noqa: E402

CTRL_PREFIX = "SC_SOAK22|"
LONG_BYTES = 5_000_000
SHORT_BYTES = 85_000


def _burst_spec(idx: int, mix_short_every: int, long_bytes: int, short_bytes: int) -> tuple[str, int]:
    """Deterministic burst schedule: mix N=2048 short bursts every `mix_short_every` shots (0 = all 5 MB)."""
    if mix_short_every > 0 and ((idx + 1) % mix_short_every == 0):
        return "short_n2048", short_bytes
    return "long_5mb", long_bytes


def _make_payload(burst_idx: int, n_bytes: int, seed_base: int) -> tuple[bytes, str]:
    rng = np.random.default_rng(seed_base + burst_idx * 7919)
    raw = rng.integers(0, 256, size=n_bytes, dtype=np.uint8).tobytes()
    return raw, hashlib.sha256(raw).hexdigest()


def _encode_ctrl(kind: str, burst_idx: int, mode: str, n_bytes: int, sha_hex: str, n_total: int) -> np.ndarray:
    msg = f"{CTRL_PREFIX}{kind}|idx={burst_idx}|mode={mode}|bytes={n_bytes}|sha={sha_hex[:16]}|total={n_total}\n".encode("utf-8")
    wav, _ = sm.encode_bytes_to_audio(
        msg,
        profile_name="robust",
        n_cp=64,
        stereo=False,
        filename="__soak_ctrl__.txt",
        warm_wake=False,  # Guardrail #3: full 500 ms wake on every control burst!
    )
    return np.column_stack([wav, wav]).astype(np.float32)


def _parse_ctrl(payload: bytes) -> dict | None:
    try:
        txt = payload.decode("utf-8", errors="strict").strip()
    except UnicodeDecodeError:
        return None
    if not txt.startswith(CTRL_PREFIX):
        return None
    parts = txt.split("|")
    out: dict = {"kind": parts[1] if len(parts) > 1 else ""}
    for p in parts[2:]:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k.strip()] = v.strip()
    return out


# =============================================================================
# Role 1: Mac A Transmitter (Persistent CoreAudio HAL TX + Pipelined Encoder)
# =============================================================================

def run_tx(args: argparse.Namespace) -> int:
    n_bursts = int(args.n_bursts)
    mix_every = int(args.mix_short_every)
    out_path = Path(args.out) if args.out else Path(f"soak_v22_tx_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tx_stream = spv1.CoreAudioTxStream(
        device_query=args.device,
        sample_rate=float(sm.FS),
        buf_frames=512 * sm.RATE_MULT,
        ring_cap_frames=262144 * sm.RATE_MULT,
        allow_blocked_speakers=args.force_speakers,
    )
    info = tx_stream.info
    print(
        f"[soak-tx] Native CoreAudio HAL TX [id={info['device_id']}] {info['device_name']!r} @ "
        f"{info['sample_rate']} Hz {info['channels']}ch (buf={info['buf_frames']}, planar={info['is_planar']})",
        flush=True,
    )
    print(
        f"[soak-tx] Profile=pas-mlc-v2 (id=18) | bursts={n_bursts} | long={args.long_bytes:,}B | "
        f"short={args.short_bytes:,}B (every {mix_every if mix_every > 0 else 'never'}) | gap={args.gap_s:.2f}s | wake=500ms",
        flush=True,
    )

    # Background 1-ahead encoder thread so TX stays completely smooth with zero inter-burst encode lag
    enc_q: queue.Queue = queue.Queue(maxsize=2)
    stop_ev = threading.Event()

    def _encoder_worker() -> None:
        try:
            for idx in range(n_bursts):
                if stop_ev.is_set():
                    return
                mode, n_bytes = _burst_spec(idx, mix_every, args.long_bytes, args.short_bytes)
                raw, sha_hex = _make_payload(idx, n_bytes, args.seed)
                t0 = time.perf_counter()
                wav, meta = sm.encode_bytes_to_audio(
                    raw,
                    profile_name="pas-mlc-v2",
                    stereo=True,
                    filename=f"soak_{idx:04d}.bin",
                    warm_wake=False,  # Guardrail #3: full 500 ms wake intact!
                )
                enc_ms = (time.perf_counter() - t0) * 1000.0
                pcm_f32 = np.ascontiguousarray(wav, dtype=np.float32)
                ctrl_wav = _encode_ctrl("META", idx, mode, n_bytes, sha_hex, n_bursts)
                enc_q.put((idx, mode, n_bytes, sha_hex, meta, enc_ms, ctrl_wav, pcm_f32))
            done_wav = _encode_ctrl("DONE", n_bursts, "done", 0, "0" * 16, n_bursts)
            enc_q.put(("DONE", done_wav))
        except BaseException as exc:
            enc_q.put(("ERR", exc))

    th = threading.Thread(target=_encoder_worker, daemon=True)
    th.start()

    t_run0 = time.monotonic()
    try:
        with out_path.open("a", encoding="utf-8") as logf:
            while True:
                item = enc_q.get()
                if item[0] == "ERR":
                    raise item[1]
                if item[0] == "DONE":
                    tx_stream.play_f32(item[1], post_pad_ms=200)
                    time.sleep(0.3)
                    tx_stream.play_f32(item[1], post_pad_ms=200)
                    break
                idx, mode, n_bytes, sha_hex, meta, enc_ms, ctrl_wav, pcm_f32 = item
                st_before = tx_stream.stats()
                t_b0 = time.monotonic()
                tx_stream.play_f32(ctrl_wav, post_pad_ms=150)
                time.sleep(0.20)
                tx_stream.play_f32(pcm_f32, post_pad_ms=100)
                t_b1 = time.monotonic()
                st_after = tx_stream.stats()
                d_slips = int(st_after["hal_slips"] - st_before["hal_slips"])
                d_ovl = int(st_after["hal_overloads"] - st_before["hal_overloads"])
                d_uf = int(st_after["tx_underflows"] - st_before["tx_underflows"])
                rec = {
                    "role": "tx",
                    "burst_idx": idx,
                    "n_total": n_bursts,
                    "mode": mode,
                    "raw_bytes": n_bytes,
                    "sha256": sha_hex,
                    "profile": meta["profile"],
                    "n_fft": meta["n_fft"],
                    "n_cp": meta["n_cp"],
                    "airtime_s": meta["airtime_s"],
                    "net_wire_kbps": meta["net_wire_kbps"],
                    "encode_ms": round(enc_ms, 1),
                    "wall_s": round(t_b1 - t_b0, 3),
                    "tx_hal_slips": d_slips,
                    "tx_hal_overloads": d_ovl,
                    "tx_underflows": d_uf,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(
                    f"[soak-tx {idx + 1:3d}/{n_bursts}] {mode:11s} {n_bytes:>9,}B | N={meta['n_fft']} | "
                    f"air={meta['airtime_s']:.2f}s ({meta['net_wire_kbps']:.1f}k) | enc={enc_ms:.0f}ms | "
                    f"slips={d_slips} ovl={d_ovl} uf={d_uf} | sha={sha_hex[:10]}",
                    flush=True,
                )
                if args.gap_s > 0.0 and idx + 1 < n_bursts:
                    time.sleep(args.gap_s)
        tot_min = (time.monotonic() - t_run0) / 60.0
        st_fin = tx_stream.stats()
        print(
            f"[soak-tx] COMPLETE: {n_bursts}/{n_bursts} sent in {tot_min:.1f} min | "
            f"total_hal_slips={st_fin['hal_slips']} total_overloads={st_fin['hal_overloads']} "
            f"total_underflows={st_fin['tx_underflows']} | log={out_path}",
            flush=True,
        )
        return 0
    except KeyboardInterrupt:
        stop_ev.set()
        print("\n[soak-tx] Interrupted by user.", file=sys.stderr)
        return 130
    finally:
        stop_ev.set()
        tx_stream.close()


# =============================================================================
# Role 2: Mac B Receiver (Native CoreAudio HAL RX -> StreamRxSession)
# =============================================================================

def run_rx(args: argparse.Namespace) -> int:
    out_path = Path(args.out) if args.out else Path(f"soak_v22_rx_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fail_dir = Path(args.save_fail_pcm) if args.save_fail_pcm else None
    if fail_dir is not None:
        fail_dir.mkdir(parents=True, exist_ok=True)

    chunk_samples = 3072 * sm.RATE_MULT
    scan_keep = int(1.2 * sm.FS)
    chirp_ref = sm._build_chirp(sm.CHIRP_F0, sm.CHIRP_F1)
    chirp_analytic = signal.hilbert(chirp_ref)
    chirp_norm = float(np.linalg.norm(chirp_ref)) + 1e-12

    ctrl: dict = {
        "faults": 0, "adc_jumps": 0, "hal_slips": 0, "hal_overloads": 0,
        "ring_drops": 0, "last_status": "", "stream_age_s": 0.0,
        "reopen_reason": None, "stream_reopened": False,
    }

    ring_buf: np.ndarray | None = None
    ring_fill = 0
    locked = False
    locked_chunks: list[np.ndarray] = []
    locked_len = 0
    chirp_rel_idx = 0
    chirp_snr = 0.0
    target_samples: int | None = None
    stream_sess: sm.StreamRxSession | None = None
    stream_tail: np.ndarray | None = None
    burst_capture: list[np.ndarray] = []
    burst_hal_start = (0, 0, 0)
    pending_meta: dict | None = None
    n_ok = 0
    n_fail = 0
    n_seen = 0

    def _ring_reset(tail_arr: np.ndarray | None = None) -> None:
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

    def _concat_capture(chunks: list[np.ndarray]) -> np.ndarray:
        if not chunks:
            return np.empty((0, 2), dtype=np.float32)
        return np.vstack(chunks) if chunks[0].ndim == 2 else np.concatenate(chunks)

    print(
        f"[soak-rx] LISTENING via backend={args.backend} device={args.device!r} @ {sm.FS} Hz | "
        f"log={out_path} | fail_pcm={fail_dir or 'disabled'}",
        flush=True,
    )

    try:
        with out_path.open("a", encoding="utf-8") as logf:
            hdr_is_ctrl = False
            for x in sm._iter_live_chunks(args.device, args.backend, chunk_samples, max_seconds=0.0, ctrl=ctrl):
                if ctrl.get("stream_reopened"):
                    ctrl["stream_reopened"] = False
                    if stream_sess is not None:
                        try:
                            stream_sess.close()
                        except Exception:
                            pass
                        stream_sess = None
                    locked = False
                    target_samples = None
                    hdr_is_ctrl = False
                    locked_chunks.clear()
                    burst_capture.clear()
                    stream_tail = None
                    _ring_reset(None)
                    burst_hal_start = (0, 0, 0)
                    print("[soak-rx] Stream reopened after HAL stall; reset capture & HAL delta baseline.", flush=True)

                if not locked:
                    ring = _ring_append(x)
                    if len(ring) < sm.CHIRP_LEN + 4096 * sm.RATE_MULT:
                        continue
                    ring_mono = ring.mean(axis=1) if ring.ndim == 2 else ring
                    if float(np.max(np.abs(ring_mono[-(sm.CHIRP_LEN + chunk_samples + 512 * sm.RATE_MULT) :]))) < 1e-3:
                        continue
                    c_idx, snr = sm._find_chirp_start(ring_mono, chirp_ref, stealth=False)
                    if snr >= 10.0 and (c_idx + sm.CHIRP_LEN + int(0.05 * sm.FS)) <= len(ring):
                        w_seg = ring_mono[c_idx : c_idx + sm.CHIRP_LEN]
                        nc = abs(complex(np.vdot(chirp_analytic, w_seg))) / (
                            float(np.linalg.norm(w_seg)) * chirp_norm + 1e-12
                        )
                        if nc < 0.08:
                            continue
                        pre = max(0, c_idx - int(0.10 * sm.FS))
                        locked_buf = ring[pre:].copy()
                        locked_chunks = [locked_buf]
                        burst_capture = [locked_buf.astype(np.float32)] if fail_dir is not None else []
                        locked_len = len(locked_buf)
                        chirp_rel_idx = c_idx - pre
                        chirp_snr = snr
                        locked = True
                        target_samples = None
                        hdr_is_ctrl = False
                        burst_hal_start = (
                            int(ctrl.get("hal_slips", 0)),
                            int(ctrl.get("hal_overloads", 0)),
                            int(ctrl.get("ring_drops", 0)),
                        )
                    continue

                if fail_dir is not None and (target_samples is None or locked_len < target_samples + 4096):
                    burst_capture.append(x.astype(np.float32))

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
                else:
                    locked_chunks.append(x)
                    locked_len += len(x)

                if target_samples is None and (locked_len - chirp_rel_idx) >= int(0.32 * sm.FS):
                    buf = np.vstack(locked_chunks) if locked_chunks[0].ndim == 2 else np.concatenate(locked_chunks)
                    hdr_err: Exception | None = None
                    try:
                        hdr, needed, _, _, _, coarse_ppm_l = sm._probe_header_any_cp(
                            buf, chirp_rel_idx, list(sm.CP_TABLE), stealth=False, allow_wide_ppm=True
                        )
                        target_samples = chirp_rel_idx + int(math.ceil(needed))
                        prof_l: sm.ModemProfile = hdr["profile"]
                        hdr_is_ctrl = (prof_l.name == "robust" and not hdr.get("stereo"))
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
                                sess_cand = sm.StreamRxSession(
                                    stealth=False, diag=bool(args.diag), chirp_hint=(chirp_rel_idx, chirp_snr)
                                )
                                if len(buf) <= target_samples:
                                    sess_cand.push_f64(buf)
                                    stream_tail = None
                                else:
                                    sess_cand.push_f64(buf[:target_samples])
                                    stream_tail = buf[target_samples:]
                                sess_cand.start()
                                stream_sess = sess_cand
                                locked_chunks.clear()
                            except Exception as sess_exc:
                                print(f"[soak-rx] StreamRxSession init fallback ({sess_exc}); using offline decode.", flush=True)
                                stream_sess = None
                    except Exception as exc:
                        hdr_err = exc
                    if target_samples is None and (locked_len - chirp_rel_idx) >= int(2.5 * sm.FS):
                        n_seen += 1
                        n_fail += 1
                        d_slips = max(0, int(ctrl.get("hal_slips", 0)) - burst_hal_start[0])
                        d_ovl = max(0, int(ctrl.get("hal_overloads", 0)) - burst_hal_start[1])
                        d_rd = max(0, int(ctrl.get("ring_drops", 0)) - burst_hal_start[2])
                        b_idx = int(pending_meta["idx"]) if pending_meta and "idx" in pending_meta else n_seen - 1
                        rec_f = {
                            "role": "rx", "ok": False, "err_type": "HDR_FAIL", "err": str(hdr_err),
                            "burst_idx": b_idx, "expected_meta": pending_meta,
                            "chirp_snr": round(chirp_snr, 1),
                            "hal_slips": d_slips, "hal_overloads": d_ovl, "ca_ring_drops": d_rd,
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        }
                        if fail_dir is not None and burst_capture:
                            fp = fail_dir / f"fail_b{b_idx:04d}_hdr.npy"
                            np.save(fp, _concat_capture(burst_capture))
                            rec_f["fail_pcm"] = str(fp)
                        logf.write(json.dumps(rec_f) + "\n")
                        logf.flush()
                        print(f"[soak-rx] FAIL HDR b={b_idx}: {hdr_err} (slips={d_slips} ovl={d_ovl})", flush=True)
                        locked = False
                        burst_capture.clear()
                        _ring_reset(None)
                        continue

                if target_samples is not None and locked_len >= target_samples:
                    buf = None if stream_sess is not None else (
                        np.vstack(locked_chunks) if locked_chunks[0].ndim == 2 else np.concatenate(locked_chunks)
                    )
                    hal_slips_d = max(0, int(ctrl.get("hal_slips", 0)) - burst_hal_start[0])
                    hal_ovl_d = max(0, int(ctrl.get("hal_overloads", 0)) - burst_hal_start[1])
                    ca_rd_d = max(0, int(ctrl.get("ring_drops", 0)) - burst_hal_start[2])
                    try:
                        if stream_sess is not None:
                            try:
                                payload, stats = stream_sess.finish(timeout=120.0)
                            finally:
                                stream_sess.close()
                                stream_sess = None
                        else:
                            assert buf is not None
                            payload, stats = sm.decode_audio_to_bytes(
                                buf, stealth=False, chirp_hint=(chirp_rel_idx, chirp_snr), diag=bool(args.diag)
                            )

                        cm = _parse_ctrl(payload)
                        if cm is not None:
                            if cm["kind"] == "DONE":
                                print(
                                    f"[soak-rx] DONE marker received! Total OK={n_ok} FAIL={n_fail} | "
                                    f"total_hal_slips={ctrl.get('hal_slips', 0)} overloads={ctrl.get('hal_overloads', 0)}",
                                    flush=True,
                                )
                                return 0 if n_fail == 0 else 1
                            pending_meta = cm
                            print(
                                f"[soak-rx] CTRL META b={cm.get('idx')} mode={cm.get('mode')} "
                                f"bytes={cm.get('bytes')} sha={cm.get('sha')} (EVM={stats.get('evm_db')}dB)",
                                flush=True,
                            )
                        else:
                            n_seen += 1
                            sha_act = stats["sha256"]
                            b_idx = int(pending_meta["idx"]) if pending_meta and "idx" in pending_meta else n_seen - 1
                            exp_sha = pending_meta.get("sha") if pending_meta else None
                            ctrl_missing = exp_sha is None
                            sha_match = bool(stats.get("sha256_ok")) and (not ctrl_missing and sha_act.startswith(exp_sha))
                            sha_ok = bool(stats.get("sha256_ok")) and (ctrl_missing or sha_match)
                            if sha_ok:
                                n_ok += 1
                            else:
                                n_fail += 1
                            rec = {
                                "role": "rx",
                                "ok": sha_ok,
                                "burst_idx": b_idx,
                                "mode": (pending_meta.get("mode") if pending_meta else "unknown"),
                                "profile": stats.get("profile"),
                                "n_fft": stats.get("n_fft"),
                                "n_cp": stats.get("n_cp"),
                                "raw_bytes": stats.get("raw_bytes"),
                                "sha256": sha_act,
                                "sha_match_ctrl": sha_match,
                                "ctrl_meta_missing": ctrl_missing,
                                "causal_pass1_ok": bool(stats.get("causal_pass1_ok", False)),
                                "rescue_triggered": bool(stats.get("rescue_triggered", False)),
                                "post_airtime_ms": stats.get("post_airtime_ms", stats.get("decode_ms")),
                                "dsp_post_airtime_ms": stats.get("dsp_post_airtime_ms"),
                                "cws_decoded_before_eos": stats.get("cws_decoded_before_eos"),
                                "ldpc_cw_ok": stats.get("ldpc_cw_ok"),
                                "ldpc_cws": stats.get("ldpc_cws"),
                                "ldpc_avg_iters": stats.get("ldpc_avg_iters"),
                                # Guardrail #4 mandatory telemetry:
                                "rs_s2_fixes": int(stats.get("rs_s2_fixes", 0)),
                                "s2_erased_bins": int(stats.get("s2_erased_bins", 0)),
                                "s2_erased_syms": int(stats.get("s2_erased_syms", 0)),
                                "cauchy_used": int(stats.get("cauchy_used", stats.get("outer_cw_recovered", 0))),
                                "outer_cw_parity": stats.get("outer_cw_parity"),
                                "outer_cw_margin": stats.get("outer_cw_margin"),
                                "chase1_salvaged": int(stats.get("chase1_salvaged", 0)),
                                "chase1_band_hist": stats.get("chase1_band_hist"),
                                "hal_slips": hal_slips_d,
                                "hal_overloads": hal_ovl_d,
                                "ca_ring_drops": ca_rd_d,
                                "ring_drops": int(stats.get("ring_drops", 0)),
                                "evm_db": stats.get("evm_db"),
                                "xtalk_db": stats.get("xtalk_db"),
                                "teq_gain_db": stats.get("teq_gain_db"),
                                "dd_ce_gain_db": stats.get("dd_ce_gain_db"),
                                "nlc_gain_db": stats.get("nlc_gain_db"),
                                "ppm": stats.get("est_clock_drift_ppm"),
                                "rx_pk1_dbfs": stats.get("rx_peak_1x_dbfs"),
                                "rx_pk4_dbfs": stats.get("rx_pk4_dbfs"),
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            }
                            logf.write(json.dumps(rec) + "\n")
                            logf.flush()
                            tag = "C1" if rec["causal_pass1_ok"] else "RSQ"
                            ppm_s = f"{rec['ppm']:+.1f}" if isinstance(rec["ppm"], (int, float)) else "n/a"
                            tail_s = f"{rec['post_airtime_ms']:.1f}ms" if isinstance(rec["post_airtime_ms"], (int, float)) else "n/a"
                            print(
                                f"[soak-rx {n_seen:3d} ok={n_ok}/{n_seen}] b={b_idx:03d} {tag} | "
                                f"N={rec['n_fft']} CWs={rec['ldpc_cw_ok']}/{rec['ldpc_cws']} "
                                f"cauchy={rec['cauchy_used']}/{rec['outer_cw_parity']} "
                                f"rs_s2={rec['rs_s2_fixes']} er_bins={rec['s2_erased_bins']} er_syms={rec['s2_erased_syms']} ch1={rec['chase1_salvaged']} | "
                                f"EVM={rec['evm_db']}dB nlc={rec['nlc_gain_db']}dB ppm={ppm_s} | "
                                f"tail={tail_s} | hal_slips={hal_slips_d} ovl={hal_ovl_d}",
                                flush=True,
                            )
                            pending_meta = None
                    except Exception as exc:
                        if hdr_is_ctrl:
                            rec_c = {
                                "role": "rx_ctrl", "ok": False, "err_type": "CTRL_FAIL", "err": str(exc),
                                "hal_slips": hal_slips_d, "hal_overloads": hal_ovl_d, "ca_ring_drops": ca_rd_d,
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            }
                            logf.write(json.dumps(rec_c) + "\n")
                            logf.flush()
                            print(f"[soak-rx] WARN CTRL_FAIL (non-data QPSK marker): {exc}", flush=True)
                        else:
                            n_seen += 1
                            n_fail += 1
                            b_idx = int(pending_meta["idx"]) if pending_meta and "idx" in pending_meta else n_seen - 1
                            rec_e = {
                                "role": "rx", "ok": False, "err_type": "DECODE_FAIL", "err": str(exc),
                                "burst_idx": b_idx, "expected_meta": pending_meta,
                                "hal_slips": hal_slips_d, "hal_overloads": hal_ovl_d, "ca_ring_drops": ca_rd_d,
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            }
                            if fail_dir is not None and burst_capture:
                                fp = fail_dir / f"fail_b{b_idx:04d}_dec.npy"
                                np.save(fp, _concat_capture(burst_capture))
                                rec_e["fail_pcm"] = str(fp)
                            logf.write(json.dumps(rec_e) + "\n")
                            logf.flush()
                            print(f"[soak-rx] FAIL DEC b={b_idx}: {exc} (slips={hal_slips_d} ovl={hal_ovl_d})", flush=True)
                            pending_meta = None

                    tail = stream_tail if buf is None else buf[target_samples:]
                    stream_tail = None
                    locked = False
                    hdr_is_ctrl = False
                    burst_capture.clear()
                    _ring_reset(tail)
    except KeyboardInterrupt:
        if stream_sess is not None:
            stream_sess.close()
        print(f"\n[soak-rx] Stopped: OK={n_ok} FAIL={n_fail}", file=sys.stderr)
        return 0 if n_fail == 0 else 1
    return 0 if n_fail == 0 else 1


# =============================================================================
# Role 3: Analyze Soak JSONL + Guardrail #4 Post-Soak Slack Audit
# =============================================================================

def run_analyze(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.rx_log).read_text(encoding="utf-8").splitlines() if line.strip()]
    data_rows = [r for r in rows if r.get("role") == "rx"]
    n_tot = len(data_rows)
    ok_rows = [r for r in data_rows if r.get("ok")]
    fail_rows = [r for r in data_rows if not r.get("ok")]

    # Optional TX log cross-check (catches silently missed bursts & SHA mismatches!)
    n_tx = 0
    n_missed = 0
    n_tx_sha_mismatch = 0
    if args.tx_log:
        tx_rows = [
            json.loads(line)
            for line in Path(args.tx_log).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tx_data = [r for r in tx_rows if r.get("role") == "tx"]
        n_tx = len(tx_data)
        rx_by_idx = {int(r["burst_idx"]): r for r in data_rows if "burst_idx" in r}
        for tr in tx_data:
            b_i = int(tr.get("burst_idx", -1))
            rr = rx_by_idx.get(b_i)
            if rr is None:
                n_missed += 1
            elif rr.get("ok") and tr.get("sha256") and rr.get("sha256"):
                if not str(rr["sha256"]).startswith(str(tr["sha256"])[:16]):
                    n_tx_sha_mismatch += 1

    slips = sum(int(r.get("hal_slips", 0)) for r in data_rows)
    ovls = sum(int(r.get("hal_overloads", 0)) for r in data_rows)
    rdrops = sum(int(r.get("ring_drops", 0)) + int(r.get("ca_ring_drops", 0)) for r in data_rows)

    print(f"=== SpeedCast v2.2 (id=18) Soak Summary ({args.rx_log}) ===")
    denom = max(n_tx, n_tot, 1)
    if args.tx_log:
        print(
            f"  Bursts: {len(ok_rows)}/{n_tx} TX-verified PASS ({100.0 * len(ok_rows) / denom:.2f}%) | "
            f"rx_seen={n_tot}, fail={len(fail_rows)}, missed={n_missed}, tx_sha_mismatch={n_tx_sha_mismatch}"
        )
    else:
        print(f"  Bursts: {len(ok_rows)}/{n_tot} PASS ({100.0 * len(ok_rows) / max(n_tot, 1):.2f}%), {len(fail_rows)} FAIL")
    print(f"  HAL Health:    hal_slips={slips} | hal_overloads={ovls} | ring_drops={rdrops}")
    if not ok_rows:
        print("  SLACK VERDICT: FAIL — 0 passing bursts.")
        return 1

    c1 = sum(1 for r in ok_rows if r.get("causal_pass1_ok"))
    rsq = sum(1 for r in ok_rows if r.get("rescue_triggered"))
    rs2 = [int(r.get("rs_s2_fixes", 0)) for r in ok_rows]
    erb = [int(r.get("s2_erased_bins", 0)) for r in ok_rows]
    ers = [int(r.get("s2_erased_syms", 0)) for r in ok_rows]
    cau = [int(r.get("cauchy_used", 0)) for r in ok_rows]
    ch1 = [int(r.get("chase1_salvaged", 0)) for r in ok_rows]
    tails = [float(r["post_airtime_ms"]) for r in ok_rows if isinstance(r.get("post_airtime_ms"), (int, float))]
    evms = [float(r["evm_db"]) for r in ok_rows if isinstance(r.get("evm_db"), (int, float))]

    print(f"  Causal Pass-1: {c1}/{len(ok_rows)} | Rescue: {rsq}/{len(ok_rows)}")
    print(f"  Guardrail #4 Telemetry:")
    print(f"    rs_s2_fixes:    sum={sum(rs2)} med={int(np.median(rs2))} p95={int(np.percentile(rs2, 95))} max={max(rs2)}")
    print(f"    s2_erased_bins: sum={sum(erb)} max={max(erb)}")
    print(f"    s2_erased_syms: sum={sum(ers)} med={int(np.median(ers))} max={max(ers)}")
    print(f"    cauchy_used:    sum={sum(cau)} med={int(np.median(cau))} p95={int(np.percentile(cau, 95))} max={max(cau)}")
    print(f"    chase1_salv:    sum={sum(ch1)} max={max(ch1)}")
    if tails:
        print(f"    post_airtime:   med={np.median(tails):.1f}ms p95={np.percentile(tails, 95):.1f}ms max={max(tails):.1f}ms")
    if evms:
        print(f"    pilot EVM:      med={np.median(evms):.2f}dB min={min(evms):.2f}dB max={max(evms):.2f}dB")

    all_clean = (len(fail_rows) == 0 and n_missed == 0 and n_tx_sha_mismatch == 0)
    hal_clean = (slips == 0 and ovls == 0 and rdrops == 0)
    # Post-soak slack assessment (strictly gated on 0 fails, 0 missed, 0 HAL anomalies, 0 rescues!)
    if all_clean and hal_clean and rsq == 0 and max(cau) <= 2 and max(rs2) <= 20:
        print("  SLACK VERDICT: HIGH SLACK — 0 fails/missed/slips/overloads/drops/rescues, max cauchy<=2; safe to tighten id=18 toward ~990-1000 kbps!")
    elif all_clean and hal_clean:
        print("  SLACK VERDICT: IRONCLAD — 0 fails/missed/slips/overloads/drops; keep triple-armor parameters locked.")
    else:
        print("  SLACK VERDICT: INVESTIGATE FAILURES/MISSED/SLIPS/OVERLOADS before tightening.")
    return 0 if all_clean else 1


# =============================================================================
# Role 4: Offline Self-Check (Zero Hardware Required)
# =============================================================================

def run_selfcheck() -> int:
    if sys.platform == "darwin":
        ca_lib = spv1.load_coreaudio_hal_lib()
        assert int(ca_lib.ca_selftest_buffer_layouts()) == 0
        devs = spv1.list_coreaudio_devices()
        print(f"[selfcheck] CoreAudio HAL layout selftest=PASS, enumerated {len(devs)} macOS audio devices.")
    # Test control burst + N=8192 + N=2048 id=18 round-trip with cold-start bin 3623 spur + un-notched spur!
    ctrl_wav = _encode_ctrl("META", 0, "short_n2048", 60_000, "abcdef0123456789", 300)
    dec_c, st_c = sm.decode_audio_to_bytes(ctrl_wav[:, 0])
    parsed = _parse_ctrl(dec_c)
    assert parsed is not None and parsed["kind"] == "META" and parsed["idx"] == "0"
    print(f"[selfcheck] Control burst QPSK + 500ms wake round-trip=PASS (EVM={st_c['evm_db']}dB).")

    rng = np.random.default_rng(77)
    for label, n_bytes in [("long_n8192", 450_000), ("short_n2048", 60_000)]:
        raw, sha_hex = _make_payload(0, n_bytes, 12345)
        wav, meta = sm.encode_bytes_to_audio(raw, profile_name="pas-mlc-v2", stereo=True, warm_wake=False)
        y = np.vstack([np.zeros((2048, 2)), wav, np.zeros((2048, 2))])
        t = np.arange(len(y), dtype=np.float64) / float(sm.FS)
        # Inject cold-start bin 3623 spur (notched in both N=8192 and N=2048!)
        y[:, 0] += 2.5e-5 * np.sin(2.0 * math.pi * (3623.0 * 48000.0 / 8192.0) * t + 0.4)
        y[:, 1] += 2.2e-5 * np.cos(2.0 * math.pi * (3623.0 * 48000.0 / 8192.0) * t + 1.0)
        rms = float(np.sqrt(np.mean(wav[sm.GUARD_LEAD : -2400] ** 2)))
        y += rng.normal(0.0, rms * 10.0 ** (-76.5 / 20.0), y.shape)
        sess = sm.StreamRxSession(ring_cap_frames=262144)
        sess.start()
        for i in range(0, len(y), 4096):
            sess.push_f64(y[i : i + 4096])
        dec, st = sess.finish(timeout=30.0)
        sess.close()
        assert dec == raw and st["sha256"] == sha_hex and st["causal_pass1_ok"]
        print(
            f"[selfcheck] {label:11s} (N={meta['n_fft']}): PASS causal=True post={st['post_airtime_ms']:.1f}ms "
            f"CWs={st['ldpc_cw_ok']}/{st['ldpc_cws']} rs_s2={st['rs_s2_fixes']} cauchy={st['cauchy_used']}"
        )
    print("[selfcheck] ALL soak_300_v22.py CHECKS PASSED.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SpeedCast v2.2 (id=18) 300-Burst Two-Mac Soak Harness")
    ap.add_argument("--role", required=True, choices=["tx", "rx", "analyze", "selfcheck"])
    ap.add_argument("--device", default="auto", help="CoreAudio device substring or numeric ID")
    ap.add_argument("--backend", choices=["coreaudio", "sounddevice", "auto"], default="coreaudio")
    ap.add_argument("--n-bursts", type=int, default=300)
    ap.add_argument("--long-bytes", type=int, default=LONG_BYTES)
    ap.add_argument("--short-bytes", type=int, default=SHORT_BYTES)
    ap.add_argument("--mix-short-every", type=int, default=10, help="Insert an 85 KB N=2048 burst every K bursts (0=all 5 MB)")
    ap.add_argument("--gap-s", type=float, default=0.5, help="Quiet gap between bursts on TX")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default=None, help="Output JSONL log path")
    ap.add_argument("--save-fail-pcm", default=None, help="Directory to save float32 stereo PCM on any RX failure")
    ap.add_argument("--diag", action="store_true", help="Also compute 4x true-peak RX diagnostic")
    ap.add_argument("--force-speakers", action="store_true")
    ap.add_argument("--rx-log", default=None, help="RX JSONL log path for --role analyze")
    ap.add_argument("--tx-log", default=None, help="Optional TX JSONL log path for --role analyze")
    args = ap.parse_args()

    def _handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM received")

    py_signal.signal(py_signal.SIGTERM, _handle_sigterm)

    if args.role == "selfcheck":
        return run_selfcheck()
    if args.role == "tx":
        return run_tx(args)
    if args.role == "rx":
        return run_rx(args)
    if args.role == "analyze":
        if not args.rx_log:
            ap.error("--role analyze requires --rx-log")
        return run_analyze(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

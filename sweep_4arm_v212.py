#!/usr/bin/env -S uv run -q --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "sounddevice"]
# ///
"""Two-Mac 4-Arm Interleaved Physical Margin Sweep for SpeedCast v2.1.1 -> v2.1.2.

Strictly read-only against `speedcast-recv` (`main@197805d`, v2.1.1): applies each arm's
`(band_shift_db, n_par)` in RAM only (clearing `_PAS_PACKET_LAYOUT_CACHE` on every switch)
and coordinates Mac A -> Mac B unilaterally over the 3.5 mm TRS audio cable via tiny
`~0.30 s` `linein-max` (`__sweep_arm__.json`) in-band control bursts (zero LAN required).

4-Arm Matrix (5,000,000 B incompressible raw payload, N=8192/CP=128 stereo pas-mlc):
  1. arm1_0db_p4   :  0.00 dB shift, p=4 parity CWs (k=202, n=206, 227 syms, 39.949 s, 1,001.28 kbps)
  2. arm2_m035_p3  : -0.35 dB shift, p=3 parity CWs (k=203, n=206, 227 syms, 39.949 s, 1,001.28 kbps)
  3. arm3_m030_p4  : -0.30 dB shift, p=4 parity CWs (k=203, n=207, 228 syms, 40.122 s,   996.96 kbps)
  4. arm4_m060_p4  : -0.60 dB shift, p=4 parity CWs (k=204, n=208, 229 syms, 40.295 s,   992.67 kbps)

Subcommands (`--role`):
  selfcheck : Offline zero-CoreAudio verification of all 4 arms, control protocol, failed-CW telemetry & analyzer.
  rx        : Run on Mac B first (Cubilux Line IN). Captures all bursts + writes per-burst JSONL + auto-analyzes.
  tx        : Run on Mac A second (USB-C / 3.5mm OUT). Plays interleaved schedule + writes TX JSONL.
  analyze   : Summarize any RX JSONL file with per-arm failed-CW histograms, paired block tests, and winner pick.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import signal


# =============================================================================
# 1. Canonical 4-Arm Matrix & Schedule
# =============================================================================

@dataclasses.dataclass(frozen=True)
class SweepArm:
    arm_id: str
    label: str
    band_shift_db: float
    n_par: int
    expected_k_5mb: int
    expected_n_5mb: int
    expected_syms_5mb: int
    expected_air_s_5mb: float
    expected_net_kbps_5mb: float


SWEEP_ARMS: tuple[SweepArm, ...] = (
    SweepArm("arm1_0db_p4",  "0.00 dB + 4p",  0.00, 4, 202, 206, 227, 39.949, 1001.28),
    SweepArm("arm2_m035_p3", "-0.35 dB + 3p", -0.35, 3, 203, 206, 227, 39.949, 1001.28),
    SweepArm("arm3_m030_p4", "-0.30 dB + 4p", -0.30, 4, 203, 207, 228, 40.122,  996.96),
    SweepArm("arm4_m060_p4", "-0.60 dB + 4p", -0.60, 4, 204, 208, 229, 40.295,  992.67),
)
ARM_BY_ID: dict[str, SweepArm] = {a.arm_id: a for a in SWEEP_ARMS}

CTRL_ARM_FILENAME = "__sweep_arm__.json"
CTRL_DONE_FILENAME = "__sweep_done__.json"
DEFAULT_PAYLOAD_BYTES = 5_000_000
DEFAULT_BLOCKS = 15
DEFAULT_SEED = 20261224
DEFAULT_TARGET_VOL_PCT = 88


def build_schedule(blocks: int, seed: int) -> list[tuple[int, int, SweepArm]]:
    """Build deterministic randomized-block schedule: [(burst_idx, block_idx, SweepArm), ...]."""
    sched: list[tuple[int, int, SweepArm]] = []
    burst_idx = 0
    for blk in range(blocks):
        rng = random.Random((seed ^ ((blk + 1) * 0x9E3779B1)) & 0xFFFFFFFFFFFFFFFF)
        order = list(SWEEP_ARMS)
        rng.shuffle(order)
        for arm in order:
            sched.append((burst_idx, blk, arm))
            burst_idx += 1
    return sched


def make_burst_payload(seed: int, burst_idx: int, arm_id: str, payload_bytes: int) -> tuple[bytes, str]:
    """Deterministic incompressible raw payload (H0 ~ 8.000 b/B -> CODEC_RAW gate)."""
    tag = f"speedcast-sweep-v212|seed={seed}|burst={burst_idx}|arm={arm_id}|len={payload_bytes}".encode("utf-8")
    raw = hashlib.shake_256(tag).digest(payload_bytes)
    sha = hashlib.sha256(raw).hexdigest()
    return raw, sha


def make_burst_filename(burst_idx: int, arm_id: str) -> str:
    return f"__swp_{burst_idx:03d}_{arm_id}__.bin"


# =============================================================================
# 2. Modem Discovery, Provenance & Safe In-RAM Arm Patching
# =============================================================================

def discover_modem_dir(explicit_dir: Optional[str]) -> Path:
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir).expanduser().resolve())
    candidates.extend([
        Path(__file__).resolve().parent,
        Path.cwd().resolve(),
        Path.home() / "projects" / "speedcast-recv",
        Path.home() / "projects" / "wirecast",
    ])
    for cand in candidates:
        if (cand / "speedcast_modem.py").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate speedcast_modem.py. Pass --modem-dir /path/to/speedcast-recv."
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info(repo_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"git_head": None, "git_dirty": None}
    if not shutil.which("git"):
        return info
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_dir), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        info["git_head"] = head
        info["git_dirty"] = dirty
    except Exception:
        pass
    return info


def collect_provenance(modem_dir: Path) -> dict[str, Any]:
    sm_path = modem_dir / "speedcast_modem.py"
    sp_path = modem_dir / "shannon_phy_v1.py"
    prov = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "modem_dir": str(modem_dir),
        "speedcast_modem_sha256": _file_sha256(sm_path)[:16] if sm_path.is_file() else None,
        "shannon_phy_sha256": _file_sha256(sp_path)[:16] if sp_path.is_file() else None,
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    prov.update(_git_info(modem_dir))
    return prov


class ModemRuntime:
    """Holds imported speedcast_modem plus clean in-RAM arm switching & non-mutating telemetry spies."""

    def __init__(self, modem_dir: Path):
        self.modem_dir = modem_dir
        if str(modem_dir) not in sys.path:
            sys.path.insert(0, str(modem_dir))
        import speedcast_modem as sm  # type: ignore

        self.sm = sm
        self.base_bands_8192 = tuple(sm._PAS_MLC_BANDS_8192)
        self.orig_outer_layout = sm._pas_outer_layout
        self.orig_outer_decode_bits = sm._pas_outer_decode_bits
        self.orig_decode_audio_to_bytes = sm.decode_audio_to_bytes
        self.current_arm: Optional[SweepArm] = None
        self._obs_lock = threading.Lock()
        self._active_obs: Optional[dict[str, Any]] = None
        self._rec_tls = threading.local()
        self._install_rx_guards()

    def _install_rx_guards(self) -> None:
        sm = self.sm
        orig_outer_dec = self.orig_outer_decode_bits
        orig_decode = self.orig_decode_audio_to_bytes
        rt = self

        def _spied_outer_decode_bits(bits_full, erased_full, prof, framed_len, prbs_masks_all=None):
            # Non-mutating observer: extracts exact erased CW count & indices even when Cauchy fails.
            info = sm._pas_outer_layout(prof, framed_len)
            n_cws = int(info["n_cws"])
            k_cw = int(info["k_info_cw"])
            erased_idx: list[int] = []
            if erased_full is not None:
                if erased_full.ndim == 1 and len(erased_full) == n_cws:
                    erased_idx = [int(i) for i in range(n_cws) if bool(erased_full[i])]
                elif len(erased_full) >= n_cws * k_cw:
                    erased_idx = [int(i) for i in range(n_cws) if bool(erased_full[i * k_cw])]
            with rt._obs_lock:
                obs = rt._active_obs
                if obs is not None:
                    obs["outer_decode_calls"] = obs.get("outer_decode_calls", 0) + 1
                    rec = {
                        "n_cws": n_cws,
                        "n_par": int(info["n_par"]),
                        "erased_cws": len(erased_idx),
                        "erased_idx": erased_idx,
                    }
                    if "first_outer_attempt" not in obs:
                        obs["first_outer_attempt"] = rec
                    obs["last_outer_attempt"] = rec
            return orig_outer_dec(bits_full, erased_full, prof, framed_len, prbs_masks_all=prbs_masks_all)

        def _guarded_decode_audio_to_bytes(rx, *args, **kwargs):
            # Guard unmodified main@197805d against unbounded _aic_wide_pilot recursion on damaged bursts,
            # and record rescue _frozen_seed count + optional PCM capture for offline forensics.
            depth = getattr(rt._rec_tls, "depth", 0)
            wide_seen = getattr(rt._rec_tls, "wide_seen", False)
            if depth >= 6:
                raise ValueError("Sweep guard: aborted decode_audio_to_bytes recursion depth >= 6")
            if kwargs.get("_aic_wide_pilot"):
                wide_seen = True
            elif wide_seen:
                kwargs["_aic_wide_pilot"] = True

            if depth == 0:
                fseed = kwargs.get("_frozen_seed")
                with rt._obs_lock:
                    obs = rt._active_obs
                    if obs is not None:
                        obs["decode_audio_called"] = True
                        if fseed is not None:
                            obs["frozen_seed_count"] = len(fseed)
                        if obs.get("capture_rescue_pcm") and obs.get("rescue_pcm") is None:
                            arr = np.asarray(rx, dtype=np.float32)
                            obs["rescue_pcm"] = arr.copy()

            prev_depth = depth
            prev_wide = getattr(rt._rec_tls, "wide_seen", False)
            rt._rec_tls.depth = depth + 1
            rt._rec_tls.wide_seen = wide_seen
            try:
                return orig_decode(rx, *args, **kwargs)
            finally:
                rt._rec_tls.depth = prev_depth
                rt._rec_tls.wide_seen = prev_wide

        sm._pas_outer_decode_bits = _spied_outer_decode_bits
        sm.decode_audio_to_bytes = _guarded_decode_audio_to_bytes

    def begin_burst_obs(self, capture_rescue_pcm: bool = False) -> dict[str, Any]:
        obs: dict[str, Any] = {
            "capture_rescue_pcm": bool(capture_rescue_pcm),
            "rescue_pcm": None,
            "decode_audio_called": False,
            "frozen_seed_count": None,
            "outer_decode_calls": 0,
        }
        with self._obs_lock:
            self._active_obs = obs
        return obs

    def end_burst_obs(self) -> dict[str, Any]:
        with self._obs_lock:
            obs = self._active_obs or {}
            self._active_obs = None
        return obs

    def apply_arm(self, arm: SweepArm) -> None:
        """Apply (band_shift_db, n_par) strictly in RAM and clear _PAS_PACKET_LAYOUT_CACHE."""
        sm = self.sm
        shifted = tuple(
            (int(row[0]), int(row[1]), round(float(row[2]) + arm.band_shift_db, 4), *row[3:])
            for row in self.base_bands_8192
        )
        sm._PAS_MLC_ACTIVE_BANDS_8192 = shifted

        orig_outer = self.orig_outer_layout
        target_npar = int(arm.n_par)

        def _patched_outer_layout(prof, framed_len: int) -> dict:
            info = orig_outer(prof, framed_len)
            if prof.pas_mode == "mlc" and prof.n_fft >= 8192 and int(info["k_data_cws"]) >= 80:
                k_total = int(info["k_data_cws"])
                if k_total + target_npar > 255:
                    raise ValueError(f"Single-stripe overflow: k={k_total} + p={target_npar} > 255")
                info = dict(info)
                info["n_par"] = target_npar
                info["n_cws"] = k_total + target_npar
                info["stripes"] = [(k_total, target_npar, int(framed_len))]
            return info

        sm._pas_outer_layout = _patched_outer_layout
        # CRITICAL: _PAS_PACKET_LAYOUT_CACHE does NOT key on n_par on main@197805d!
        sm._PAS_PACKET_LAYOUT_CACHE.clear()
        resolved = sm._resolve_mlc_profile(sm.PROFILES["pas-mlc"], 8192)
        sm.PROFILES["pas-mlc"] = resolved
        sm.PROFILE_BY_ID[resolved.id] = resolved
        self.current_arm = arm

    def expected_arm_geometry(self, arm: SweepArm, payload_bytes: int, filename: Optional[str]) -> dict[str, Any]:
        self.apply_arm(arm)
        sm = self.sm
        prof = sm._resolve_mlc_profile(sm.PROFILES["pas-mlc"], 8192)
        extra = (2 + len(filename.encode("utf-8"))) if filename else 0
        framed_len = int(payload_bytes) + extra + 32
        oi = sm._pas_outer_layout(prof, framed_len)
        layout = sm._pas_packet_layout(prof, True, framed_len)
        n_syms = int(layout["n_syms"])
        n_cp = 128
        n_hdr_syms = math.ceil((sm.HEADER_TOTAL_BYTES * 8) / len(sm.PROFILES["robust"].data_bins))
        air_samples = (
            sm.CHIRP_LEN
            + sm.CHIRP_GAP
            + (sm.N_TRAIN + n_hdr_syms) * (sm.N_FFT + n_cp)
            + (sm._dmt_train_count(prof) + n_syms) * (prof.n_fft + n_cp)
            + int(0.05 * sm.FS)
        )
        air_s = air_samples / float(sm.FS)
        net_kbps = (payload_bytes * 8.0) / (air_s * 1000.0)
        steady_kbps = (payload_bytes * 8.0) / ((n_syms * (prof.n_fft + n_cp) / float(sm.FS)) * 1000.0)
        return {
            "arm_id": arm.arm_id,
            "band_shift_db": arm.band_shift_db,
            "k_data_cws": int(oi["k_data_cws"]),
            "n_par": int(oi["n_par"]),
            "n_cws": int(oi["n_cws"]),
            "data_bytes_per_cw": int(oi["data_bytes_per_cw"]),
            "ofdm_data_symbols": n_syms,
            "airtime_s": round(air_s, 3),
            "net_wire_kbps": round(net_kbps, 2),
            "steady_kbps": round(steady_kbps, 2),
        }

    def prewarm_all_arms(self, payload_bytes: int) -> None:
        t0 = time.perf_counter()
        print("[sweep] Pre-warming all 4 MlcMsdCodec instances (zero cold ESS stalls)...", file=sys.stderr, flush=True)
        for arm in SWEEP_ARMS:
            g = self.expected_arm_geometry(arm, payload_bytes, make_burst_filename(0, arm.arm_id))
            print(
                f"  [warm] {arm.arm_id:13s} ({arm.label:13s}): "
                f"k={g['k_data_cws']} p={g['n_par']} n={g['n_cws']} syms={g['ofdm_data_symbols']} "
                f"air={g['airtime_s']:.3f}s net={g['net_wire_kbps']:.2f} kbps",
                file=sys.stderr,
                flush=True,
            )
        # Also warm AIC guard well + vdsp_stream_rx dylib
        self.sm._get_shannon_phy().load_vdsp_stream_rx_lib()
        print(f"[sweep] Pre-warm complete in {time.perf_counter() - t0:.2f} s.", file=sys.stderr, flush=True)


# =============================================================================
# 3. Audio Output Device & Volume Helpers (TX Mac A)
# =============================================================================

def _is_blocked_output_name(name: str) -> bool:
    low = (name or "").lower()
    if any(tok in low for tok in ("airpods", "bluetooth", "beats", "bose", "airplay")):
        return True
    if "speaker" in low and not any(ok in low for ok in ("external", "headphone", "cubilux", "line")):
        return True
    return False


def resolve_output_device(device_query: Optional[str]) -> dict[str, Any]:
    import sounddevice as sd

    devs = sd.query_devices()
    out_devs = [(i, d) for i, d in enumerate(devs) if int(d.get("max_output_channels", 0)) > 0]
    default_out = sd.default.device[1]

    def _pack(idx: int, d: dict) -> dict[str, Any]:
        return {
            "index": idx,
            "name": str(d.get("name", "Unknown")),
            "channels": int(d.get("max_output_channels", 0) or 0),
            "sample_rate": int(round(float(d.get("default_samplerate", 0) or 0))),
            "is_default": default_out is not None and int(default_out) == idx,
        }

    if device_query and device_query.lower() != "auto":
        if device_query.isdigit():
            idx = int(device_query)
            if 0 <= idx < len(devs) and int(devs[idx].get("max_output_channels", 0)) > 0:
                return _pack(idx, devs[idx])
        q = device_query.lower()
        for idx, d in out_devs:
            if q in str(d.get("name", "")).lower():
                return _pack(idx, d)
        raise RuntimeError(
            f"Wired output device matching {device_query!r} not found. "
            f"Available outputs: {[(i, str(d.get('name'))) for i, d in out_devs]}"
        )

    for tok in ("usb-c to 3.5mm", "external headphones", "cubilux", "line out", "usb audio", "headphones"):
        for idx, d in out_devs:
            name = str(d.get("name", ""))
            if tok in name.lower() and not _is_blocked_output_name(name):
                return _pack(idx, d)

    if default_out is not None and 0 <= int(default_out) < len(devs):
        return _pack(int(default_out), devs[int(default_out)])
    raise RuntimeError("No CoreAudio output device available.")


def get_macos_volume() -> tuple[Optional[int], Optional[bool]]:
    if not shutil.which("osascript"):
        return None, None
    try:
        out = subprocess.check_output(["osascript", "-e", "get volume settings"], text=True).strip()
        m_vol = re.search(r"output volume:(\d+)", out)
        m_mut = re.search(r"output muted:(true|false)", out)
        return (int(m_vol.group(1)) if m_vol else None), (m_mut.group(1) == "true" if m_mut else None)
    except Exception:
        return None, None


def set_macos_volume(pct: int) -> None:
    if not shutil.which("osascript"):
        raise RuntimeError("osascript not available to set macOS output volume.")
    subprocess.run(
        ["osascript", "-e", f"set volume output muted false output volume {int(pct)}"],
        check=True,
    )


class PersistentStereoPlayer:
    """Single persistent callback-driven CoreAudio OutputStream across the entire sweep.

    Eliminates the ~33% 240-sample (5.0 ms) PortAudio/CoreAudio stream-open drop observed on
    Apple USB-C 3.5mm DACs when closing/reopening one-shot `sd.play()` streams between bursts.
    Streams exact digital zeros continuously from the CoreAudio callback whenever idle (including
    during 0.8 s payload encoding between bursts) so CoreAudio never underflows or resets.
    """

    def __init__(self, dev_index: int, fs: int, blocksize: int = 2048):
        import queue as _q
        import sounddevice as sd

        self.dev_index = int(dev_index)
        self.fs = int(fs)
        self.blocksize = int(blocksize)
        self._q: "_q.Queue[tuple[np.ndarray, threading.Event]]" = _q.Queue()
        self._cur: Optional[np.ndarray] = None
        self._cur_pos: int = 0
        self._cur_done: Optional[threading.Event] = None
        self._status_count: int = 0
        self._last_status: str = ""

        def _cb(outdata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                self._status_count += 1
                self._last_status = str(status).strip()
            written = 0
            while written < frames:
                if self._cur is None:
                    try:
                        arr, ev = self._q.get_nowait()
                        self._cur = arr
                        self._cur_pos = 0
                        self._cur_done = ev
                    except _q.Empty:
                        outdata[written:].fill(0.0)
                        return
                rem_arr = len(self._cur) - self._cur_pos
                take = min(frames - written, rem_arr)
                outdata[written : written + take] = self._cur[self._cur_pos : self._cur_pos + take]
                written += take
                self._cur_pos += take
                if self._cur_pos >= len(self._cur):
                    done_ev = self._cur_done
                    self._cur = None
                    self._cur_pos = 0
                    self._cur_done = None
                    if done_ev is not None:
                        done_ev.set()

        self._stream = sd.OutputStream(
            device=self.dev_index,
            samplerate=self.fs,
            channels=2,
            dtype="float32",
            blocksize=self.blocksize,
            latency="high",
            callback=_cb,
        )
        self._stream.start()
        self.actual_latency_ms = round(float(self._stream.latency) * 1000.0, 2)
        # Settle CoreAudio & USB isochronous ring with 0.5 s of continuous callback silence once at startup
        time.sleep(0.5)

    def play_array(self, wav: np.ndarray) -> tuple[float, int]:
        pcm = np.ascontiguousarray(wav, dtype=np.float32)
        if pcm.ndim == 1:
            pcm = np.ascontiguousarray(np.column_stack([pcm, pcm]), dtype=np.float32)
        uf_before = self._status_count
        ev = threading.Event()
        t0 = time.perf_counter()
        self._q.put((pcm, ev))
        ev.wait()
        # Wait 1 block (~43 ms) so final samples clear hardware output buffer before returning
        time.sleep(self.blocksize / float(self.fs))
        return time.perf_counter() - t0, max(0, self._status_count - uf_before)

    def play_silence(self, seconds: float) -> int:
        if seconds <= 0:
            return 0
        uf_before = self._status_count
        time.sleep(float(seconds))
        return max(0, self._status_count - uf_before)

    def close(self) -> None:
        try:
            self._stream.stop()
        finally:
            self._stream.close()

    def __enter__(self) -> "PersistentStereoPlayer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# =============================================================================
# 4. In-Band Control Burst Encoding
# =============================================================================

def encode_control_burst(sm, filename: str, obj: dict[str, Any], warm_wake: bool = False) -> tuple[np.ndarray, dict]:
    """Encode bulletproof QPSK `robust` (10 dB SNR floor, RS(255,191), 500 ms cold wake by default)
    and mirror identically across L/R stereo channels so both DAC channels wake cleanly (+3 dB coherent RX)."""
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    wav_m, meta = sm.encode_bytes_to_audio(
        raw,
        profile_name="robust",
        n_cp=256,
        stereo=False,
        filename=filename,
        warm_wake=warm_wake,
    )
    wav_st = np.column_stack([wav_m, wav_m]) if wav_m.ndim == 1 else wav_m
    return wav_st, meta


# =============================================================================
# 5. Role: TX (Mac A)
# =============================================================================

def run_tx(args: argparse.Namespace) -> int:
    modem_dir = discover_modem_dir(args.modem_dir)
    prov = collect_provenance(modem_dir)
    rt = ModemRuntime(modem_dir)
    sm = rt.sm

    out_dev = resolve_output_device(args.device)
    if _is_blocked_output_name(out_dev["name"]) and not args.force_speakers:
        raise RuntimeError(
            f"Refusing to play sweep onto blocked/wireless/speaker output [{out_dev['index']}] {out_dev['name']!r}. "
            "Pass --device '<wired output name>' (or --force-speakers to override)."
        )
    if out_dev["channels"] < 2:
        raise RuntimeError(f"Output device [{out_dev['index']}] {out_dev['name']!r} is mono; stereo 2ch required.")

    if args.set_volume is not None:
        if not out_dev.get("is_default"):
            print(
                f"[tx] WARNING: [{out_dev['index']}] {out_dev['name']!r} is not macOS system default output; "
                "set its CoreAudio/Audio MIDI Setup volume manually.",
                file=sys.stderr,
                flush=True,
            )
        else:
            set_macos_volume(args.set_volume)
            print(f"[tx] Set system default output volume -> {args.set_volume}% (unmuted).", file=sys.stderr, flush=True)

    vol_pct, muted = get_macos_volume()
    if out_dev.get("is_default") and muted:
        raise RuntimeError("System default output is MUTED! Unmute or pass --set-volume 88.")
    if out_dev.get("is_default") and vol_pct is not None and abs(vol_pct - DEFAULT_TARGET_VOL_PCT) > 3:
        print(
            f"[tx] NOTE: macOS output volume is {vol_pct}% (baseline calibrated level is {DEFAULT_TARGET_VOL_PCT}%). "
            "Verify Audio MIDI Setup / volume matches your intended gain.",
            file=sys.stderr,
            flush=True,
        )

    sched = build_schedule(args.blocks, args.seed)
    total_bursts = len(sched)
    start_idx = max(0, int(args.start_burst))
    end_idx = total_bursts if args.max_bursts <= 0 else min(total_bursts, start_idx + int(args.max_bursts))
    run_id = args.run_id or f"swp_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    rt.prewarm_all_arms(args.payload_bytes)

    out_log = Path(args.log).expanduser().resolve() if args.log else Path(f"{run_id}_tx.jsonl").resolve()
    out_log.parent.mkdir(parents=True, exist_ok=True)

    est_s = (end_idx - start_idx) * (40.1 + 0.35 + args.arm_gap + args.post_burst_gap)
    print(
        f"[tx] Run {run_id} | bursts {start_idx}..{end_idx - 1} ({end_idx - start_idx}/{total_bursts}, "
        f"{args.blocks} blocks x 4 arms) | payload={args.payload_bytes:,} B | "
        f"device=[{out_dev['index']}] {out_dev['name']!r} | vol={vol_pct}% | est ~{est_s / 60.0:.1f} min",
        file=sys.stderr,
        flush=True,
    )
    print(f"[tx] Logging TX metadata -> {out_log}", file=sys.stderr, flush=True)

    with out_log.open("a", encoding="utf-8") as lf, PersistentStereoPlayer(out_dev["index"], sm.FS) as player:
        print(
            f"[tx] Persistent CoreAudio OutputStream open (blocksize={player.blocksize}, latency={player.actual_latency_ms:.1f} ms)",
            file=sys.stderr,
            flush=True,
        )
        lf.write(json.dumps({
            "type": "tx_header",
            "run_id": run_id,
            "blocks": args.blocks,
            "seed": args.seed,
            "payload_bytes": args.payload_bytes,
            "start_burst": start_idx,
            "end_burst": end_idx,
            "arm_gap_s": args.arm_gap,
            "post_burst_gap_s": args.post_burst_gap,
            "tx_device": out_dev,
            "tx_stream_blocksize": player.blocksize,
            "tx_stream_latency_ms": player.actual_latency_ms,
            "tx_volume_pct": vol_pct,
            "provenance": prov,
        }) + "\n")
        lf.flush()

        if args.countdown > 0:
            print(f"[tx] Starting in {args.countdown:.0f} s (make sure Mac B `--role rx` is already listening)...", file=sys.stderr, flush=True)
            player.play_silence(args.countdown)

        for burst_idx, block_idx, arm in sched[start_idx:end_idx]:
            # Pre-encode BOTH payload and control burst BEFORE playing control burst so the
            # gap between __sweep_arm__.json and the 5 MB burst is strictly `args.arm_gap`!
            # Use warm_wake=False (500 ms wake tone) on BOTH control and payload bursts (0% change
            # to airtime_s / net_wire_kbps, belt-and-suspenders protection against DAC anti-pop).
            rt.apply_arm(arm)
            raw_pay, pay_sha = make_burst_payload(args.seed, burst_idx, arm.arm_id, args.payload_bytes)
            fname = make_burst_filename(burst_idx, arm.arm_id)
            t_enc0 = time.perf_counter()
            wav_pay, meta_pay = sm.encode_bytes_to_audio(
                raw_pay,
                profile_name="pas-mlc",
                n_cp=128,
                stereo=True,
                filename=fname,
                warm_wake=False,
            )
            enc_ms = round((time.perf_counter() - t_enc0) * 1000.0, 1)

            ctrl_obj = {
                "run_id": run_id,
                "burst_idx": burst_idx,
                "total_bursts": total_bursts,
                "block_idx": block_idx,
                "arm_id": arm.arm_id,
                "band_shift_db": arm.band_shift_db,
                "n_par": arm.n_par,
                "payload_bytes": args.payload_bytes,
                "expected_sha256": pay_sha,
                "expected_filename": fname,
                "expected_cws": int(meta_pay["rs_blocks"]),
                "expected_syms": int(meta_pay["ofdm_data_symbols"]),
                "expected_airtime_s": float(meta_pay["airtime_s"]),
                "expected_net_kbps": float(meta_pay["net_wire_kbps"]),
                "tx_pk4_dbfs": meta_pay.get("tx_pk4_dbfs"),
                "tx_host": prov["host"],
                "tx_git": prov["git_head"],
                "tx_modem_sha256": prov["speedcast_modem_sha256"],
                "tx_dev": out_dev["name"],
                "tx_vol_pct": vol_pct,
                "tx_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            }
            wav_ctrl, _ = encode_control_burst(sm, CTRL_ARM_FILENAME, ctrl_obj, warm_wake=False)

            ts = time.strftime("%H:%M:%S")
            print(
                f"[{ts}] TX {burst_idx + 1:2d}/{total_bursts} (blk {block_idx + 1:2d}/{args.blocks}) "
                f"{arm.arm_id:13s} | cws={meta_pay['rs_blocks']} syms={meta_pay['ofdm_data_symbols']} "
                f"air={meta_pay['airtime_s']:.3f}s net={meta_pay['net_wire_kbps']:.2f}k "
                f"enc={enc_ms:.0f}ms sha={pay_sha[:10]}",
                flush=True,
            )

            # 1) Transmit arm control announcement continuously on persistent OutputStream
            ctrl_play_s, ctrl_uf = player.play_array(wav_ctrl)
            gap_uf = player.play_silence(args.arm_gap)
            # 2) Transmit 5.00 MB pas-mlc stereo payload burst on the SAME open stream
            pay_play_s, pay_uf = player.play_array(wav_pay)
            if ctrl_uf or gap_uf or pay_uf:
                print(
                    f"[{time.strftime('%H:%M:%S')}] [tx] WARN burst {burst_idx}: output underflows ctrl={ctrl_uf} gap={gap_uf} pay={pay_uf}",
                    file=sys.stderr,
                    flush=True,
                )

            lf.write(json.dumps({
                "type": "tx_burst",
                **ctrl_obj,
                "encode_ms": enc_ms,
                "ctrl_play_s": round(ctrl_play_s, 3),
                "pay_play_s": round(pay_play_s, 3),
                "tx_underflows": int(ctrl_uf + gap_uf + pay_uf),
                "codec": meta_pay["codec"],
                "tx_pk4_l_dbfs": meta_pay.get("tx_pk4_l_dbfs"),
                "tx_pk4_r_dbfs": meta_pay.get("tx_pk4_r_dbfs"),
            }) + "\n")
            lf.flush()

            # Free large float64 waveform while streaming exact zeros (keeps CoreAudio stream unbroken!)
            del wav_pay, raw_pay
            if burst_idx + 1 < end_idx:
                player.play_silence(args.post_burst_gap)

        # Send end-of-sweep marker after final burst settles
        player.play_silence(max(2.0, args.post_burst_gap))
        done_obj = {
            "run_id": run_id,
            "completed_bursts": end_idx - start_idx,
            "total_bursts": total_bursts,
            "tx_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        wav_done, _ = encode_control_burst(sm, CTRL_DONE_FILENAME, done_obj, warm_wake=False)
        player.play_array(wav_done)
        player.play_silence(1.0)
        wav_done_2, _ = encode_control_burst(sm, CTRL_DONE_FILENAME, done_obj, warm_wake=False)
        player.play_array(wav_done_2)
        player.play_silence(0.5)
        print(f"[tx] Sweep {run_id} complete ({end_idx - start_idx} bursts sent). Done marker transmitted.", flush=True)
    return 0


# =============================================================================
# 6. Per-Burst Telemetry Extraction Helper (Shared by RX & Selfcheck)
# =============================================================================

def build_burst_record(
    *,
    announced: Optional[dict[str, Any]],
    arm: Optional[SweepArm],
    stats: Optional[dict[str, Any]],
    payload: Optional[bytes],
    obs: dict[str, Any],
    error: Optional[str],
    xruns: int,
    adc_jumps: int,
    stream_reopened: bool,
    save_pcm_path: Optional[str],
) -> dict[str, Any]:
    """Assemble exact per-burst failed-CW & PHY telemetry record."""
    arm_id = announced["arm_id"] if announced else (arm.arm_id if arm else "unannounced")
    n_par = int(announced["n_par"]) if announced else (arm.n_par if arm else (int(stats["outer_cw_parity"]) if stats and "outer_cw_parity" in stats else None))
    n_cws = (
        int(stats["ldpc_cws"])
        if (stats and "ldpc_cws" in stats)
        else (
            int(obs["last_outer_attempt"]["n_cws"])
            if "last_outer_attempt" in obs
            else (int(announced["expected_cws"]) if announced and "expected_cws" in announced else None)
        )
    )

    ok = (stats is not None) and (error is None)
    causal_pass1_ok = bool(stats.get("causal_pass1_ok", False)) if stats else False
    rescue_triggered = bool(stats.get("rescue_triggered", False)) if stats else bool(obs.get("decode_audio_called", False))

    # Exact causal Pass-1 failed CW count:
    # - On causal Pass-1 success: ldpc_cws - ldpc_cw_ok (== outer_cw_recovered when all erased CWs were LDPC fails).
    # - On rescue or hard-fail: n_cws - frozen_cws_reused (from StreamRxSession's CRC-32-verified frozen_seed)
    #   or first_outer_attempt["erased_cws"] if frozen_seed wasn't passed.
    causal_failed_cws: Optional[int] = None
    final_failed_cws: Optional[int] = None
    causal_failed_idx: Optional[list[int]] = None
    final_failed_idx: Optional[list[int]] = None

    first_oa = obs.get("first_outer_attempt")
    last_oa = obs.get("last_outer_attempt")
    frozen_seed_n = (
        int(stats["frozen_cws_reused"])
        if (stats and rescue_triggered and "frozen_cws_reused" in stats)
        else obs.get("frozen_seed_count")
    )

    if ok and causal_pass1_ok and not rescue_triggered:
        assert stats is not None
        causal_failed_cws = int(stats["ldpc_cws"]) - int(stats["ldpc_cw_ok"])
        final_failed_cws = causal_failed_cws
        if first_oa is not None:
            causal_failed_idx = list(first_oa["erased_idx"])
            final_failed_idx = list(last_oa["erased_idx"]) if last_oa is not None else causal_failed_idx
    else:
        if n_cws is not None and frozen_seed_n is not None:
            causal_failed_cws = max(0, int(n_cws) - int(frozen_seed_n))
        elif first_oa is not None:
            causal_failed_cws = int(first_oa["erased_cws"])
        if first_oa is not None:
            causal_failed_idx = list(first_oa["erased_idx"])

        if ok and stats is not None and "ldpc_cws" in stats and "ldpc_cw_ok" in stats:
            final_failed_cws = int(stats["ldpc_cws"]) - int(stats["ldpc_cw_ok"])
        elif last_oa is not None:
            final_failed_cws = int(last_oa["erased_cws"])
        if last_oa is not None:
            final_failed_idx = list(last_oa["erased_idx"])

    causal_cw_margin = (int(n_par) - int(causal_failed_cws)) if (n_par is not None and causal_failed_cws is not None) else None
    final_cw_margin = (int(n_par) - int(final_failed_cws)) if (n_par is not None and final_failed_cws is not None) else None

    sha_match: Optional[bool] = None
    filename_match: Optional[bool] = None
    if ok and stats is not None and announced is not None:
        sha_match = (stats.get("sha256") == announced.get("expected_sha256"))
        filename_match = (stats.get("filename") == announced.get("expected_filename"))
        if not sha_match:
            ok = False
            error = f"SHA-256 mismatch vs announced: got {stats.get('sha256')} != {announced.get('expected_sha256')}"

    rec: dict[str, Any] = {
        "type": "burst",
        "rx_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "run_id": announced.get("run_id") if announced else None,
        "burst_idx": announced.get("burst_idx") if announced else None,
        "block_idx": announced.get("block_idx") if announced else None,
        "arm_id": arm_id,
        "band_shift_db": announced.get("band_shift_db") if announced else (arm.band_shift_db if arm else None),
        "n_par": n_par,
        "announced_sync_ok": announced is not None,
        "expected_airtime_s": announced.get("expected_airtime_s") if announced else None,
        "expected_net_kbps": announced.get("expected_net_kbps") if announced else None,
        "ok": ok,
        "sha_match": sha_match,
        "filename_match": filename_match,
        "error": error,
        "causal_pass1_ok": causal_pass1_ok,
        "rescue_triggered": rescue_triggered,
        "n_cws": n_cws,
        "causal_failed_cws": causal_failed_cws,
        "final_failed_cws": final_failed_cws,
        "causal_cw_margin": causal_cw_margin,
        "final_cw_margin": final_cw_margin,
        "causal_failed_cw_indices": causal_failed_idx,
        "final_failed_cw_indices": final_failed_idx,
        "ldpc_cw_ok": stats.get("ldpc_cw_ok") if stats else None,
        "frozen_cws_reused": frozen_seed_n,
        "outer_cw_recovered": stats.get("outer_cw_recovered") if stats else None,
        "outer_cw_margin": stats.get("outer_cw_margin") if stats else None,
        "chase1_salvaged": stats.get("chase1_salvaged") if stats else None,
        "chase1_band_hist": stats.get("chase1_band_hist") if stats else None,
        "ldpc_avg_iters": stats.get("ldpc_avg_iters") if stats else None,
        "cws_decoded_before_eos": stats.get("cws_decoded_before_eos") if stats else None,
        "post_airtime_ms": stats.get("post_airtime_ms") if stats else None,
        "dsp_post_airtime_ms": stats.get("dsp_post_airtime_ms") if stats else None,
        "evm_db": stats.get("evm_db") if stats else None,
        "teq_gain_db": stats.get("teq_gain_db") if stats else None,
        "dd_ce_gain_db": stats.get("dd_ce_gain_db") if stats else None,
        "nlc_gain_db": stats.get("nlc_gain_db") if stats else None,
        "xtalk_db": stats.get("xtalk_db") if stats else None,
        "est_clock_drift_ppm": stats.get("est_clock_drift_ppm") if stats else None,
        "aic_pil_floor_ns": stats.get("aic_pil_floor_ns") if stats else None,
        "rx_peak_1x_dbfs": stats.get("rx_peak_1x_dbfs") if stats else None,
        "rx_pk4_dbfs": stats.get("rx_pk4_dbfs") if stats else None,
        "rx_clipped": stats.get("rx_clipped") if stats else None,
        "ring_drops": stats.get("ring_drops") if stats else None,
        "xruns": int(xruns),
        "adc_jumps": int(adc_jumps),
        "stream_reopened": bool(stream_reopened),
        "raw_bytes": len(payload) if payload is not None else None,
        "tx_vol_pct": announced.get("tx_vol_pct") if announced else None,
        "tx_host": announced.get("tx_host") if announced else None,
        "tx_git": announced.get("tx_git") if announced else None,
        "tx_modem_sha256": announced.get("tx_modem_sha256") if announced else None,
        "saved_pcm": save_pcm_path,
    }
    return rec


# =============================================================================
# 7. Role: RX (Mac B)
# =============================================================================

def run_rx(args: argparse.Namespace) -> int:
    modem_dir = discover_modem_dir(args.modem_dir)
    prov = collect_provenance(modem_dir)
    rt = ModemRuntime(modem_dir)
    sm = rt.sm

    rt.prewarm_all_arms(args.payload_bytes)
    rt.apply_arm(SWEEP_ARMS[0])

    out_log = (
        Path(args.log).expanduser().resolve()
        if args.log
        else Path(f"sweep_v212_rx_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl").resolve()
    )
    out_log.parent.mkdir(parents=True, exist_ok=True)
    pcm_dir: Optional[Path] = Path(args.save_fail_pcm).expanduser().resolve() if args.save_fail_pcm else None
    if pcm_dir is not None:
        pcm_dir.mkdir(parents=True, exist_ok=True)

    chunk_samples = 3072 * sm.RATE_MULT
    scan_keep = int(1.2 * sm.FS)
    chirp_ref = sm._build_chirp(sm.CHIRP_F0, sm.CHIRP_F1)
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
    stream_sess: Optional[Any] = None
    stream_tail: Optional[np.ndarray] = None
    burst_obs: Optional[dict[str, Any]] = None
    faults_at_lock = 0
    jumps_at_lock = 0
    reopened_during_burst = False

    pending_announced: Optional[dict[str, Any]] = None
    bursts_logged = 0
    stop_requested = False

    stream_ctrl: dict[str, Any] = {
        "faults": 0,
        "adc_jumps": 0,
        "last_status": "",
        "stream_age_s": 0.0,
        "reopen_reason": None,
        "stream_reopened": False,
    }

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

    def _write_record(lf, rec: dict[str, Any]) -> None:
        lf.write(json.dumps(rec) + "\n")
        lf.flush()

    def _log_missed_announced(lf, ann: dict[str, Any], reason: str) -> None:
        nonlocal bursts_logged
        rec = build_burst_record(
            announced=ann,
            arm=ARM_BY_ID.get(ann.get("arm_id", "")),
            stats=None,
            payload=None,
            obs={},
            error=reason,
            xruns=0,
            adc_jumps=0,
            stream_reopened=False,
            save_pcm_path=None,
        )
        _write_record(lf, rec)
        bursts_logged += 1
        print(
            f"[{time.strftime('%H:%M:%S')}] MISS  burst={ann.get('burst_idx')} {ann.get('arm_id'):13s} | {reason}",
            file=sys.stderr,
            flush=True,
        )

    print(
        f"[rx] Listening on device={args.device!r} @ {sm.FS} Hz | diag=True (rx_pk4_dbfs ON) | "
        f"input_latency='high' (~100 ms CoreAudio buffer) | log -> {out_log}",
        file=sys.stderr,
        flush=True,
    )
    if pcm_dir is not None:
        print(f"[rx] Saving rescued/failed burst PCM captures -> {pcm_dir}", file=sys.stderr, flush=True)

    # Inject latency='high' into sd.InputStream in RAM (zero edits to speedcast_modem.py!) so
    # Mac B's direct USB Cubilux gets ~100 ms CoreAudio isochronous buffering instead of ~10 ms.
    import sounddevice as _sd_rx

    _orig_input_stream = _sd_rx.InputStream

    def _high_latency_input_stream(*s_args, **s_kwargs):
        s_kwargs.setdefault("latency", "high")
        st = _orig_input_stream(*s_args, **s_kwargs)
        print(
            f"[rx] CoreAudio InputStream opened with latency={float(st.latency) * 1000.0:.1f} ms "
            f"(blocksize={s_kwargs.get('blocksize')})",
            file=sys.stderr,
            flush=True,
        )
        return st

    _sd_rx.InputStream = _high_latency_input_stream  # type: ignore[assignment]

    with out_log.open("a", encoding="utf-8") as lf:
        _write_record(lf, {
            "type": "rx_header",
            "rx_device": args.device,
            "payload_bytes": args.payload_bytes,
            "save_fail_pcm": str(pcm_dir) if pcm_dir else None,
            "provenance": prov,
        })

        try:
            for x in sm._iter_live_chunks(args.device, "sounddevice", chunk_samples, max_seconds=0.0, ctrl=stream_ctrl):
                if stream_ctrl.get("stream_reopened"):
                    stream_ctrl["stream_reopened"] = False
                    if locked:
                        reopened_during_burst = True
                    if stream_sess is not None:
                        stream_sess.close()
                        stream_sess = None
                    stream_tail = None
                    locked = False
                    _ring_reset(None)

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
                        locked_len = len(locked_buf)
                        chirp_rel_idx = c_idx - pre
                        chirp_snr = snr
                        locked = True
                        target_samples = None
                        faults_at_lock = int(stream_ctrl.get("faults", 0))
                        jumps_at_lock = int(stream_ctrl.get("adc_jumps", 0))
                        reopened_during_burst = False
                    continue

                if stream_sess is not None:
                    assert target_samples is not None
                    rem_s = target_samples - locked_len
                    if rem_s > 0:
                        chunk_push = x if len(x) <= rem_s else x[:rem_s]
                        stream_tail = None if len(x) <= rem_s else x[rem_s:]
                        # Backpressure guard strictly for fast queue-drain catch-up after a rescue pass:
                        # during normal live CoreAudio pacing, occupancy is ~3072 << 524288 so this never waits.
                        t_bp = time.perf_counter()
                        while (
                            stream_sess.ring.wr_pos - stream_sess.ring.rd_pos + len(chunk_push) + 8192
                            > stream_sess.ring.cap_frames
                            and (time.perf_counter() - t_bp) < 2.0
                        ):
                            time.sleep(0.002)
                        stream_sess.push_f64(chunk_push)
                    else:
                        stream_tail = x
                    locked_len += len(x)
                else:
                    locked_chunks.append(x)
                    locked_len += len(x)

                # Probe header early
                if target_samples is None and (locked_len - chirp_rel_idx) >= int(0.32 * sm.FS):
                    buf = _cat(locked_chunks)
                    hdr_err: Optional[Exception] = None
                    try:
                        hdr, needed, _, _, _, coarse_ppm_l = sm._probe_header_any_cp(
                            buf, chirp_rel_idx, list(sm.CP_TABLE), stealth=False, allow_wide_ppm=True
                        )
                        target_samples = chirp_rel_idx + int(math.ceil(needed))
                        prof_l = hdr["profile"]
                        if (
                            buf.ndim == 2
                            and buf.shape[1] == 2
                            and prof_l.is_pas
                            and prof_l.pas_mode in ("mlc", "256m")
                            and hdr.get("stereo")
                            and hdr.get("aic_pilot")
                            and abs(coarse_ppm_l) <= 200.0
                        ):
                            burst_obs = rt.begin_burst_obs(capture_rescue_pcm=(pcm_dir is not None))
                            stream_sess = sm.StreamRxSession(
                                stealth=False,
                                ring_cap_frames=524288,
                                diag=True,
                                chirp_hint=(chirp_rel_idx, chirp_snr),
                            )
                            if len(buf) <= target_samples:
                                stream_sess.push_f64(buf)
                                stream_tail = None
                            else:
                                stream_sess.push_f64(buf[:target_samples])
                                stream_tail = buf[target_samples:]
                            stream_sess.start()
                            locked_chunks.clear()
                    except Exception as exc:
                        hdr_err = exc

                    if target_samples is None and (locked_len - chirp_rel_idx) >= int(2.5 * sm.FS):
                        ts = time.strftime("%H:%M:%S")
                        print(f"[{ts}] HDR FAIL (chirp SNR={chirp_snr:.1f}): {hdr_err}", file=sys.stderr, flush=True)
                        if pending_announced is not None:
                            _log_missed_announced(lf, pending_announced, f"HDR_FAIL: {hdr_err}")
                            pending_announced = None
                        locked = False
                        _ring_reset(None)
                        continue

                if target_samples is not None and locked_len >= target_samples:
                    buf = None if stream_sess is not None else _cat(locked_chunks)
                    ts = time.strftime("%H:%M:%S")
                    burst_xruns = max(0, int(stream_ctrl.get("faults", 0)) - faults_at_lock)
                    burst_jumps = max(0, int(stream_ctrl.get("adc_jumps", 0)) - jumps_at_lock)

                    if stream_sess is not None:
                        # 5.00 MB pas-mlc streaming burst!
                        payload_rx: Optional[bytes] = None
                        stats_rx: Optional[dict[str, Any]] = None
                        err_str: Optional[str] = None
                        try:
                            payload_rx, stats_rx = stream_sess.finish(timeout=args.burst_timeout)
                        except BaseException as exc:
                            err_str = f"{type(exc).__name__}: {exc}"
                        finally:
                            stream_sess.close()
                            stream_sess = None
                        obs_done = rt.end_burst_obs()
                        saved_pcm_str: Optional[str] = None
                        if pcm_dir is not None and obs_done.get("rescue_pcm") is not None:
                            is_rescued = bool(stats_rx.get("rescue_triggered")) if stats_rx else True
                            if err_str is not None or is_rescued:
                                b_tag = f"b{pending_announced['burst_idx']:03d}" if pending_announced else f"u{bursts_logged:03d}"
                                a_tag = pending_announced["arm_id"] if pending_announced else (rt.current_arm.arm_id if rt.current_arm else "unk")
                                p_out = pcm_dir / f"{b_tag}_{a_tag}_{'fail' if err_str else 'rescue'}.npy"
                                np.save(p_out, obs_done["rescue_pcm"])
                                saved_pcm_str = str(p_out)

                        rec = build_burst_record(
                            announced=pending_announced,
                            arm=rt.current_arm,
                            stats=stats_rx,
                            payload=payload_rx,
                            obs=obs_done,
                            error=err_str,
                            xruns=burst_xruns,
                            adc_jumps=burst_jumps,
                            stream_reopened=reopened_during_burst,
                            save_pcm_path=saved_pcm_str,
                        )
                        _write_record(lf, rec)
                        bursts_logged += 1
                        pending_announced = None

                        mode_lbl = "FAIL  " if not rec["ok"] else ("RESCUE" if rec["rescue_triggered"] else "CAUSAL")
                        b_num = rec["burst_idx"] if rec["burst_idx"] is not None else bursts_logged - 1
                        print(
                            f"[{ts}] {mode_lbl} #{b_num:02d} {rec['arm_id']:13s} | "
                            f"cFailCW={rec['causal_failed_cws']}/{rec['n_par']} "
                            f"fFailCW={rec['final_failed_cws']}/{rec['n_par']} "
                            f"tail={rec['post_airtime_ms']}ms EVM={rec['evm_db']}dB "
                            f"NLC={rec['nlc_gain_db']}dB pk4={rec['rx_pk4_dbfs']} "
                            f"ppm={rec['est_clock_drift_ppm']} xr={rec['xruns']} dr={rec['ring_drops']}"
                            + (f" ERR={rec['error']}" if rec["error"] else ""),
                            flush=True,
                        )
                    else:
                        # Non-streaming packet (expected: __sweep_arm__.json or __sweep_done__.json)
                        assert buf is not None
                        try:
                            payload_ctl, stats_ctl = sm.decode_audio_to_bytes(
                                buf, stealth=False, chirp_hint=(chirp_rel_idx, chirp_snr), diag=False
                            )
                            fname_ctl = stats_ctl.get("filename") or ""
                            if fname_ctl == CTRL_ARM_FILENAME:
                                ann = json.loads(payload_ctl.decode("utf-8"))
                                if pending_announced is not None:
                                    _log_missed_announced(
                                        lf,
                                        pending_announced,
                                        f"MISSED_BEFORE_NEXT_ANNOUNCEMENT (next burst_idx={ann.get('burst_idx')})",
                                    )
                                arm_id = str(ann["arm_id"])
                                if arm_id not in ARM_BY_ID:
                                    raise ValueError(f"Unknown arm_id in control burst: {arm_id!r}")
                                rt.apply_arm(ARM_BY_ID[arm_id])
                                pending_announced = ann
                                print(
                                    f"[{ts}] ARM   #{ann['burst_idx']:02d}/{ann['total_bursts']} "
                                    f"(blk {ann['block_idx'] + 1}) -> {arm_id:13s} "
                                    f"(shift={ann['band_shift_db']:+.2f} dB, p={ann['n_par']}, "
                                    f"tx_vol={ann.get('tx_vol_pct')}%)",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            elif fname_ctl == CTRL_DONE_FILENAME:
                                done_j = json.loads(payload_ctl.decode("utf-8"))
                                if pending_announced is not None:
                                    _log_missed_announced(lf, pending_announced, "MISSED_BEFORE_DONE_MARKER")
                                    pending_announced = None
                                _write_record(lf, {"type": "rx_done", "done_marker": done_j, "bursts_logged": bursts_logged})
                                print(
                                    f"[{ts}] DONE  run={done_j.get('run_id')} "
                                    f"(tx_completed={done_j.get('completed_bursts')}, rx_logged={bursts_logged})",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                if not args.stay_open:
                                    stop_requested = True
                            else:
                                print(
                                    f"[{ts}] OTHER packet {fname_ctl!r} ({len(payload_ctl):,} B, prof={stats_ctl['profile']}) ignored",
                                    file=sys.stderr,
                                    flush=True,
                                )
                        except Exception as exc_ctl:
                            print(f"[{ts}] CTRL/NON-STREAM DECODE FAIL: {exc_ctl}", file=sys.stderr, flush=True)

                    tail = stream_tail if buf is None else buf[target_samples:]
                    stream_tail = None
                    locked = False
                    _ring_reset(None if stream_ctrl.get("reopen_reason") else tail)
                    if stop_requested:
                        break
        except KeyboardInterrupt:
            if stream_sess is not None:
                stream_sess.close()
            print(f"\n[rx] Stopped by Ctrl+C after {bursts_logged} logged bursts.", file=sys.stderr, flush=True)
        finally:
            _sd_rx.InputStream = _orig_input_stream  # type: ignore[assignment]

    if bursts_logged > 0:
        print()
        analyze_log(out_log)
    return 0


# =============================================================================
# 8. Role: Analyze (Per-Arm Failed-CW Distribution, Paired Block Tests & Winner)
# =============================================================================

def _pct(vals: list[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _fmt(v: Optional[float], spec: str = ".2f") -> str:
    return "-" if v is None else format(v, spec)


def _exact_sign_test_p(diffs: list[int]) -> Optional[float]:
    """Two-sided exact binomial sign test on non-zero paired block differences."""
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = min(sum(1 for d in nz if d > 0), sum(1 for d in nz if d < 0))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def analyze_log(log_path: Path) -> int:
    bursts: list[dict[str, Any]] = []
    rx_header: Optional[dict[str, Any]] = None
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("type") == "rx_header":
                rx_header = obj
            elif obj.get("type") == "burst":
                bursts.append(obj)

    if not bursts:
        print(f"[analyze] No burst records found in {log_path}")
        return 1

    print("=" * 124)
    print(f"SPEEDCAST v2.1.2 4-ARM PHYSICAL MARGIN SWEEP ANALYSIS — {log_path.name}")
    print("=" * 124)
    if rx_header:
        rp = rx_header.get("provenance") or {}
        print(
            f"RX host={rp.get('host')} git={rp.get('git_head')} modem_sha={rp.get('speedcast_modem_sha256')} "
            f"dev={rx_header.get('rx_device')!r}"
        )
    tx_hosts = sorted({str(b.get("tx_host")) for b in bursts if b.get("tx_host")})
    tx_gits = sorted({str(b.get("tx_git")) for b in bursts if b.get("tx_git")})
    tx_shas = sorted({str(b.get("tx_modem_sha256")) for b in bursts if b.get("tx_modem_sha256")})
    tx_vols = sorted({b.get("tx_vol_pct") for b in bursts if b.get("tx_vol_pct") is not None})
    tot_xruns = sum(int(b.get("xruns") or 0) for b in bursts)
    tot_drops = sum(int(b.get("ring_drops") or 0) for b in bursts)
    tot_clipped = sum(1 for b in bursts if b.get("rx_clipped"))
    ppms = [float(b["est_clock_drift_ppm"]) for b in bursts if b.get("est_clock_drift_ppm") is not None]
    ppm_s = f"{_pct(ppms, 0.50):+.1f} (range {min(ppms):+.1f}..{max(ppms):+.1f})" if ppms else "-"
    print(
        f"TX host={tx_hosts} git={tx_gits} modem_sha={tx_shas} vol={tx_vols}% | "
        f"bursts={len(bursts)} | ppm={ppm_s} | total xruns={tot_xruns} ring_drops={tot_drops} clipped={tot_clipped}"
    )
    print()

    hdr = (
        f"{'Arm':<14} {'Shift':>6} {'p':>2} {'NetKb/s':>8} {'N':>3} {'OK':>3} {'C1':>3} {'Resc':>4} {'Fail':>4} | "
        f"{'cFailCW(sum/avg/p90/max)':>24} {'fFailCW(sum/max)':>16} {'MinCMrg':>7} | "
        f"{'TailMed':>7} {'EVM':>6} {'NLC':>6} {'pk4':>6}"
    )
    print(hdr)
    print("-" * 124)

    arm_stats: dict[str, dict[str, Any]] = {}
    arm_ids_present = [a.arm_id for a in SWEEP_ARMS] + sorted(
        {str(b.get("arm_id")) for b in bursts if str(b.get("arm_id")) not in ARM_BY_ID}
    )

    for aid in arm_ids_present:
        rows = [b for b in bursts if b.get("arm_id") == aid]
        if not rows:
            continue
        arm_def = ARM_BY_ID.get(aid)
        n = len(rows)
        n_ok = sum(1 for r in rows if r.get("ok"))
        n_c1 = sum(1 for r in rows if r.get("ok") and r.get("causal_pass1_ok") and not r.get("rescue_triggered"))
        n_resc = sum(1 for r in rows if r.get("ok") and r.get("rescue_triggered"))
        n_fail = n - n_ok

        # Treat a hard HDR/missed burst with unknown causal_failed_cws as worst-case (n_par + 1) in sum if needed,
        # while reporting measured counts cleanly.
        cfails = [int(r["causal_failed_cws"]) for r in rows if r.get("causal_failed_cws") is not None]
        ffails = [int(r["final_failed_cws"]) for r in rows if r.get("final_failed_cws") is not None]
        cmrgs = [int(r["causal_cw_margin"]) for r in rows if r.get("causal_cw_margin") is not None]
        tails = [float(r["post_airtime_ms"]) for r in rows if r.get("post_airtime_ms") is not None]
        evms = [float(r["evm_db"]) for r in rows if r.get("evm_db") is not None]
        nlcs = [float(r["nlc_gain_db"]) for r in rows if r.get("nlc_gain_db") is not None]
        pk4s = [float(r["rx_pk4_dbfs"]) for r in rows if r.get("rx_pk4_dbfs") is not None]

        cf_sum = sum(cfails) if cfails else 0
        cf_avg = (cf_sum / len(cfails)) if cfails else None
        cf_p90 = _pct([float(x) for x in cfails], 0.90)
        cf_max = max(cfails) if cfails else None
        ff_sum = sum(ffails) if ffails else 0
        ff_max = max(ffails) if ffails else None
        min_cmrg = min(cmrgs) if cmrgs else None

        net_k = arm_def.expected_net_kbps_5mb if arm_def else (rows[0].get("expected_net_kbps") or 0.0)
        sh_db = arm_def.band_shift_db if arm_def else (rows[0].get("band_shift_db") or 0.0)
        p_val = arm_def.n_par if arm_def else (rows[0].get("n_par") or 0)

        cf_str = f"{cf_sum:>3}/{_fmt(cf_avg, '.2f'):>5}/{_fmt(cf_p90, '.1f'):>4}/{str(cf_max if cf_max is not None else '-'):>3}"
        ff_str = f"{ff_sum:>4}/{str(ff_max if ff_max is not None else '-'):>3}"
        print(
            f"{aid:<14} {sh_db:>+6.2f} {p_val:>2} {net_k:>8.2f} {n:>3} {n_ok:>3} {n_c1:>3} {n_resc:>4} {n_fail:>4} | "
            f"{cf_str:>24} {ff_str:>16} {str(min_cmrg if min_cmrg is not None else '-'):>7} | "
            f"{_fmt(_pct(tails, 0.50), '.1f'):>7} {_fmt(_pct(evms, 0.50), '.1f'):>6} "
            f"{_fmt(_pct(nlcs, 0.50), '.2f'):>6} {_fmt(_pct(pk4s, 0.50), '.2f'):>6}"
        )

        arm_stats[aid] = {
            "n": n,
            "n_ok": n_ok,
            "n_c1": n_c1,
            "n_resc": n_resc,
            "n_fail": n_fail,
            "cfails": cfails,
            "ffails": ffails,
            "cf_sum": cf_sum,
            "cf_max": cf_max if cf_max is not None else 999,
            "ff_sum": ff_sum,
            "min_cmrg": min_cmrg if min_cmrg is not None else -999,
            "net_kbps": float(net_k),
        }

    print()
    print("Per-Arm Failed-CW Histograms (buckets: 0, 1, 2, 3, 4, 5+):")
    for aid in arm_ids_present:
        if aid not in arm_stats:
            continue
        def _hist(vals: list[int]) -> str:
            b = [0, 0, 0, 0, 0, 0]
            for v in vals:
                b[min(5, max(0, v))] += 1
            return f"[0:{b[0]:2d}, 1:{b[1]:2d}, 2:{b[2]:2d}, 3:{b[3]:2d}, 4:{b[4]:2d}, 5+:{b[5]:2d}]"
        st = arm_stats[aid]
        print(f"  {aid:<14} causal={_hist(st['cfails'])}   final={_hist(st['ffails'])}")

    # Block-paired comparison on causal_failed_cws across known arms
    known_present = [a.arm_id for a in SWEEP_ARMS if a.arm_id in arm_stats]
    by_blk: dict[int, dict[str, dict[str, Any]]] = {}
    for b in bursts:
        blk = b.get("block_idx")
        aid = b.get("arm_id")
        if blk is not None and aid in ARM_BY_ID:
            by_blk.setdefault(int(blk), {})[str(aid)] = b

    if len(known_present) >= 2 and by_blk:
        print()
        print("Paired Block-Level Comparison on causal_failed_cws (arm_A minus arm_B; negative favors arm_A):")
        for i in range(len(known_present)):
            for j in range(i + 1, len(known_present)):
                a1, a2 = known_present[i], known_present[j]
                diffs: list[int] = []
                for blk in sorted(by_blk):
                    r1, r2 = by_blk[blk].get(a1), by_blk[blk].get(a2)
                    if r1 and r2 and r1.get("causal_failed_cws") is not None and r2.get("causal_failed_cws") is not None:
                        diffs.append(int(r1["causal_failed_cws"]) - int(r2["causal_failed_cws"]))
                if diffs:
                    wins_1 = sum(1 for d in diffs if d < 0)
                    wins_2 = sum(1 for d in diffs if d > 0)
                    ties = sum(1 for d in diffs if d == 0)
                    p_sign = _exact_sign_test_p(diffs)
                    mean_d = statistics.mean(diffs)
                    print(
                        f"  {a1:<13} vs {a2:<13} (n_blk={len(diffs):2d}): "
                        f"mean_diff={mean_d:+.2f} CWs | wins {a1}={wins_1}, {a2}={wins_2}, tie={ties} | sign_p={_fmt(p_sign, '.4f')}"
                    )

    # Objective lexicographic ranking (tail-safety first, throughput last):
    # 1) fewest hard failures, 2) fewest rescues, 3) highest min_causal_margin (prefer >= +2),
    # 4) fewest total causal_failed_cws, 5) lowest max causal_failed_cws, 6) highest net_wire_kbps.
    if known_present:
        ranked = sorted(
            known_present,
            key=lambda aid: (
                arm_stats[aid]["n_fail"],
                arm_stats[aid]["n_resc"],
                -arm_stats[aid]["min_cmrg"],
                arm_stats[aid]["cf_sum"],
                arm_stats[aid]["cf_max"],
                -arm_stats[aid]["net_kbps"],
            ),
        )
        print()
        print("Objective Tail-Safety Ranking (hard_fails -> rescues -> min_causal_margin -> sum_cFailCW -> net_kbps):")
        for rank_i, aid in enumerate(ranked, start=1):
            s = arm_stats[aid]
            print(
                f"  #{rank_i}: {aid:<14} | fail={s['n_fail']} resc={s['n_resc']} "
                f"min_cMargin={s['min_cmrg']:+d} sum_cFailCW={s['cf_sum']} max_cFailCW={s['cf_max']} "
                f"net={s['net_kbps']:.2f} kbps"
            )
        if tot_xruns > 0 or tot_drops > 0 or tot_clipped > 0:
            print(
                f"  [WARN] Hardware anomaly detected (xruns={tot_xruns}, ring_drops={tot_drops}, clipped={tot_clipped}); "
                "inspect affected bursts before locking operating point!"
            )
    return 0


# =============================================================================
# 9. Role: Offline Zero-CoreAudio Selfcheck
# =============================================================================

def run_selfcheck(args: argparse.Namespace) -> int:
    """Zero-CoreAudio offline verification: exact 5 MB quantization, all 4 arms end-to-end
    through in-band control bursts + StreamRxSession(diag=True) + failed-CW telemetry + rescue + analyzer."""
    modem_dir = discover_modem_dir(args.modem_dir)
    rt = ModemRuntime(modem_dir)
    sm = rt.sm

    print("[selfcheck] 1/4 Verifying exact 5,000,000 B quantization across all 4 arms (main@197805d)...")
    for arm in SWEEP_ARMS:
        g = rt.expected_arm_geometry(arm, DEFAULT_PAYLOAD_BYTES, make_burst_filename(0, arm.arm_id))
        assert g["k_data_cws"] == arm.expected_k_5mb, f"{arm.arm_id}: k={g['k_data_cws']} != {arm.expected_k_5mb}"
        assert g["n_par"] == arm.n_par, f"{arm.arm_id}: p={g['n_par']} != {arm.n_par}"
        assert g["n_cws"] == arm.expected_n_5mb, f"{arm.arm_id}: n={g['n_cws']} != {arm.expected_n_5mb}"
        assert g["ofdm_data_symbols"] == arm.expected_syms_5mb, f"{arm.arm_id}: syms={g['ofdm_data_symbols']} != {arm.expected_syms_5mb}"
        assert abs(g["airtime_s"] - arm.expected_air_s_5mb) <= 0.002, f"{arm.arm_id}: air={g['airtime_s']}"
        assert abs(g["net_wire_kbps"] - arm.expected_net_kbps_5mb) <= 0.05, f"{arm.arm_id}: net={g['net_wire_kbps']}"
        print(
            f"  OK {arm.arm_id:<13s} | k={g['k_data_cws']} p={g['n_par']} n={g['n_cws']} "
            f"syms={g['ofdm_data_symbols']} air={g['airtime_s']:.3f}s net={g['net_wire_kbps']:.2f} kbps"
        )

    # Use 2,100,000 B (~85 data CWs >= 80) for fast ~8 s full encode/stream-RX verification of all 4 arms
    # while exercising the exact same single-stripe k_data_cws >= 80 Cauchy n_par patch!
    sim_bytes = 2_100_000
    sched = build_schedule(blocks=1, seed=args.seed)
    print(f"[selfcheck] 2/4 Running 1 full randomized block (4 arms x {sim_bytes:,} B) + in-band control bursts in RAM...")

    with tempfile.TemporaryDirectory(prefix="sweep_v212_selfcheck_") as td:
        td_path = Path(td)
        log_path = td_path / "selfcheck_rx.jsonl"
        pcm_dir = td_path / "fail_pcm"
        pcm_dir.mkdir()

        records: list[dict[str, Any]] = []
        with log_path.open("w", encoding="utf-8") as lf:
            lf.write(json.dumps({
                "type": "rx_header",
                "rx_device": "OFFLINE_SELFCHECK",
                "payload_bytes": sim_bytes,
                "provenance": collect_provenance(modem_dir),
            }) + "\n")

            for burst_idx, block_idx, arm in sched:
                rt.apply_arm(arm)
                raw_pay, pay_sha = make_burst_payload(args.seed, burst_idx, arm.arm_id, sim_bytes)
                fname = make_burst_filename(burst_idx, arm.arm_id)
                wav_pay, meta_pay = sm.encode_bytes_to_audio(
                    raw_pay, profile_name="pas-mlc", n_cp=128, stereo=True, filename=fname, warm_wake=True
                )
                assert meta_pay["codec"] == "raw", f"Expected raw codec, got {meta_pay['codec']}"
                # Verify n_par actually applied
                oi_check = sm._pas_outer_layout(
                    sm._resolve_mlc_profile(sm.PROFILES["pas-mlc"], 8192),
                    sim_bytes + 2 + len(fname.encode()) + 32,
                )
                assert oi_check["n_par"] == arm.n_par, f"n_par mismatch: {oi_check['n_par']} != {arm.n_par}"
                assert int(meta_pay["rs_blocks"]) == oi_check["n_cws"]

                # 1) Encode & decode in-band linein-max control announcement
                ctrl_obj = {
                    "run_id": "selfcheck_run",
                    "burst_idx": burst_idx,
                    "total_bursts": len(sched),
                    "block_idx": block_idx,
                    "arm_id": arm.arm_id,
                    "band_shift_db": arm.band_shift_db,
                    "n_par": arm.n_par,
                    "payload_bytes": sim_bytes,
                    "expected_sha256": pay_sha,
                    "expected_filename": fname,
                    "expected_cws": int(meta_pay["rs_blocks"]),
                    "expected_syms": int(meta_pay["ofdm_data_symbols"]),
                    "expected_airtime_s": float(meta_pay["airtime_s"]),
                    "expected_net_kbps": float(meta_pay["net_wire_kbps"]),
                    "tx_vol_pct": 88,
                    "tx_host": "selfcheck-tx",
                    "tx_git": "selfcheck",
                    "tx_modem_sha256": "selfcheck",
                }
                wav_ctrl, _ = encode_control_burst(sm, CTRL_ARM_FILENAME, ctrl_obj, warm_wake=True)
                pad_ctrl = np.vstack([np.zeros((1024, 2)), wav_ctrl, np.zeros((1024, 2))])
                ctl_pay, ctl_st = sm.decode_audio_to_bytes(pad_ctrl)
                assert ctl_st["filename"] == CTRL_ARM_FILENAME
                ann = json.loads(ctl_pay.decode("utf-8"))
                assert ann["arm_id"] == arm.arm_id and ann["n_par"] == arm.n_par

                # Switch arm strictly from decoded control burst (proving receiver lockstep!)
                rt.apply_arm(ARM_BY_ID[ann["arm_id"]])

                # 2) Build synthetic channel (burst 1 gets a short mid-burst glitch to force 1-2 CW Cauchy erasures;
                #    burst 2 tests force_rescue=True to verify rescue failed-CW + PCM capture!)
                rx_wav = np.vstack([np.zeros((2048, 2)), wav_pay, np.zeros((2048, 2))])
                rng_n = np.random.default_rng(7700 + burst_idx)
                rms_s = float(np.sqrt(np.mean(wav_pay * wav_pay)))
                rx_wav = rx_wav + rng_n.normal(0.0, rms_s * (10.0 ** (-82.0 / 20.0)), rx_wav.shape)
                if burst_idx == 1:
                    # Inject a sharp 400-sample mid-payload glitch (wipes 1 symbol -> 1-2 CWs erased, Cauchy recovers!)
                    g_pos = len(rx_wav) // 2
                    rx_wav[g_pos : g_pos + 400] += 0.35

                force_resc = (burst_idx == 2)
                rt.begin_burst_obs(capture_rescue_pcm=True)
                sess = sm.StreamRxSession(ring_cap_frames=131072, diag=True, force_rescue=force_resc)
                sess.start()
                step = 4096
                for off in range(0, len(rx_wav), step):
                    chunk_s = rx_wav[off : off + step]
                    while (sess.ring.wr_pos - sess.ring.rd_pos + len(chunk_s) + 8192) > sess.ring.cap_frames:
                        time.sleep(0.001)
                    sess.push_f64(chunk_s)
                dec_pay, dec_st = sess.finish(timeout=60.0)
                sess.close()
                obs_done = rt.end_burst_obs()

                assert dec_pay == raw_pay, f"Payload mismatch on {arm.arm_id}"
                assert dec_st["sha256_ok"] and dec_st["rx_pk4_dbfs"] is not None
                saved_pcm = None
                if obs_done.get("rescue_pcm") is not None:
                    p_out = pcm_dir / f"b{burst_idx:03d}_{arm.arm_id}.npy"
                    np.save(p_out, obs_done["rescue_pcm"])
                    saved_pcm = str(p_out)

                rec = build_burst_record(
                    announced=ann,
                    arm=rt.current_arm,
                    stats=dec_st,
                    payload=dec_pay,
                    obs=obs_done,
                    error=None,
                    xruns=0,
                    adc_jumps=0,
                    stream_reopened=False,
                    save_pcm_path=saved_pcm,
                )
                assert rec["ok"] and rec["sha_match"] and rec["filename_match"]
                if burst_idx == 1:
                    assert rec["causal_failed_cws"] is not None and rec["causal_failed_cws"] >= 1, (
                        f"Expected glitch to induce >=1 failed CW, got {rec['causal_failed_cws']}"
                    )
                    assert rec["causal_pass1_ok"] and not rec["rescue_triggered"]
                if burst_idx == 2:
                    assert rec["rescue_triggered"] and saved_pcm is not None
                records.append(rec)
                lf.write(json.dumps(rec) + "\n")
                print(
                    f"  OK burst={burst_idx} {arm.arm_id:<13s} | "
                    f"mode={'RESCUE' if rec['rescue_triggered'] else 'CAUSAL'} "
                    f"cFailCW={rec['causal_failed_cws']}/{rec['n_par']} "
                    f"fFailCW={rec['final_failed_cws']}/{rec['n_par']} "
                    f"pk4={rec['rx_pk4_dbfs']}dBFS tail={rec['post_airtime_ms']}ms"
                )

            # 3) Test hard failure path: wipe 50% of payload so Cauchy fails -> verify exact failed-CW capture
            #    AND zero infinite recursion under our in-RAM _aic_wide_pilot guard!
            print("[selfcheck] 3/4 Verifying hard-fail CW extraction + recursion guard (catastrophic 40% dropout)...")
            arm_f = SWEEP_ARMS[0]
            rt.apply_arm(arm_f)
            raw_f, sha_f = make_burst_payload(args.seed, 99, arm_f.arm_id, sim_bytes)
            wav_f, meta_f = sm.encode_bytes_to_audio(
                raw_f, profile_name="pas-mlc", n_cp=128, stereo=True, filename=make_burst_filename(99, arm_f.arm_id), warm_wake=True
            )
            rx_f = np.vstack([np.zeros((2048, 2)), wav_f, np.zeros((2048, 2))])
            # Zero out middle 20% of payload (header stays intact, >20 CWs fail -> Cauchy hard fail)
            i0 = int(len(rx_f) * 0.40)
            i1 = int(len(rx_f) * 0.60)
            rx_f[i0:i1] = 0.0
            rt.begin_burst_obs(capture_rescue_pcm=True)
            sess_f = sm.StreamRxSession(ring_cap_frames=131072, diag=True)
            sess_f.start()
            for off in range(0, len(rx_f), 4096):
                chunk_f = rx_f[off : off + 4096]
                while (sess_f.ring.wr_pos - sess_f.ring.rd_pos + len(chunk_f) + 8192) > sess_f.ring.cap_frames:
                    time.sleep(0.001)
                sess_f.push_f64(chunk_f)
            err_f: Optional[str] = None
            try:
                sess_f.finish(timeout=30.0)
            except BaseException as exc_f:
                err_f = f"{type(exc_f).__name__}: {exc_f}"
            finally:
                sess_f.close()
            obs_f = rt.end_burst_obs()
            assert err_f is not None, "Expected catastrophic dropout to fail decode!"
            rec_f = build_burst_record(
                announced={"run_id": "selfcheck_run", "burst_idx": 99, "block_idx": 99, "arm_id": arm_f.arm_id, "band_shift_db": arm_f.band_shift_db, "n_par": arm_f.n_par, "expected_cws": int(meta_f["rs_blocks"])},
                arm=arm_f,
                stats=None,
                payload=None,
                obs=obs_f,
                error=err_f,
                xruns=0,
                adc_jumps=0,
                stream_reopened=False,
                save_pcm_path=None,
            )
            assert (not rec_f["ok"]) and (rec_f["causal_failed_cws"] is not None and rec_f["causal_failed_cws"] > arm_f.n_par)
            assert rec_f["final_failed_cws"] is not None and rec_f["final_failed_cws"] > arm_f.n_par
            assert obs_f.get("rescue_pcm") is not None
            print(
                f"  OK hard-fail captured cleanly: cFailCW={rec_f['causal_failed_cws']}/{rec_f['n_par']} "
                f"fFailCW={rec_f['final_failed_cws']}/{rec_f['n_par']} "
                f"(first 5 dead CWs={rec_f['final_failed_cw_indices'][:5]})"
            )

        print("[selfcheck] 4/4 Running `--role analyze` on selfcheck JSONL...")
        analyze_log(log_path)

    print("[selfcheck] ALL 4/4 CHECKS PASSED (offline zero-CoreAudio verification complete).")
    return 0


def run_devices() -> int:
    import sounddevice as sd

    print(f"Host: {socket.gethostname()}")
    default_in, default_out = sd.default.device
    for i, d in enumerate(sd.query_devices()):
        ic = int(d.get("max_input_channels", 0) or 0)
        oc = int(d.get("max_output_channels", 0) or 0)
        sr = int(round(float(d.get("default_samplerate", 0) or 0)))
        flags: list[str] = []
        if default_in is not None and int(default_in) == i:
            flags.append("DEFAULT_IN")
        if default_out is not None and int(default_out) == i:
            flags.append("DEFAULT_OUT")
        flag_s = f" [{', '.join(flags)}]" if flags else ""
        print(f"  [{i:2d}] {d['name']} (in={ic}, out={oc}, sr={sr}){flag_s}")
    vol, muted = get_macos_volume()
    if vol is not None:
        print(f"macOS default output volume: {vol}%{' (MUTED)' if muted else ''}")
    return 0


# =============================================================================
# 10. CLI Entrypoint
# =============================================================================

def main() -> int:
    p = argparse.ArgumentParser(
        description="Two-Mac 4-arm interleaved physical margin sweep for SpeedCast v2.1.1 -> v2.1.2."
    )
    p.add_argument(
        "--role",
        choices=["tx", "rx", "analyze", "selfcheck", "devices"],
        required=True,
        help="Execution role: tx (Mac A), rx (Mac B), analyze (summary), selfcheck (offline verify), devices (list CoreAudio).",
    )
    p.add_argument("--modem-dir", default=None, help="Directory containing speedcast_modem.py (auto-detected if omitted).")
    p.add_argument("--device", default="auto", help="TX output or RX input CoreAudio device name/index (e.g. 'USB-C' / 'Line IN').")
    p.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS, help=f"Randomized blocks of 4 arms (default {DEFAULT_BLOCKS} = 60 bursts).")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Deterministic schedule & payload seed (default {DEFAULT_SEED}).")
    p.add_argument("--payload-bytes", type=int, default=DEFAULT_PAYLOAD_BYTES, help=f"Raw incompressible payload bytes (default {DEFAULT_PAYLOAD_BYTES:,}).")
    p.add_argument("--start-burst", type=int, default=0, help="TX resume offset burst index (0-based).")
    p.add_argument("--max-bursts", type=int, default=0, help="TX optional burst count limit (0 = all remaining).")
    p.add_argument("--run-id", default=None, help="Run identifier embedded in control bursts and logs.")
    p.add_argument("--log", default=None, help="JSONL log path (for tx, rx, or analyze).")
    p.add_argument("--arm-gap", type=float, default=1.0, help="TX quiet gap (s) between __sweep_arm__.json and 5 MB burst (default 1.0).")
    p.add_argument("--post-burst-gap", type=float, default=3.5, help="TX quiet gap (s) after each 5 MB burst before next control burst (default 3.5).")
    p.add_argument("--countdown", type=float, default=3.0, help="TX start countdown seconds (default 3.0).")
    p.add_argument("--set-volume", type=int, default=None, help="TX optionally set macOS default output volume pct (e.g. 88).")
    p.add_argument("--force-speakers", action="store_true", help="TX allow blocked/speaker output devices (not recommended).")
    p.add_argument("--burst-timeout", type=float, default=60.0, help="RX StreamRxSession finish timeout in seconds (default 60.0).")
    p.add_argument("--save-fail-pcm", default=None, help="RX directory to save float32 .npy PCM captures of any rescued or failed burst.")
    p.add_argument("--stay-open", action="store_true", help="RX keep listening after __sweep_done__.json instead of exiting.")

    args = p.parse_args()
    if args.role == "devices":
        return run_devices()
    if args.role == "selfcheck":
        return run_selfcheck(args)
    if args.role == "tx":
        return run_tx(args)
    if args.role == "rx":
        return run_rx(args)
    if args.role == "analyze":
        if not args.log:
            p.error("--role analyze requires --log <rx_log.jsonl>")
        return analyze_log(Path(args.log).expanduser().resolve())
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

# Frozen Wire Specification — Ultrasonic U5 SISO (`u5-siso-v1.0`)

**Status:** FROZEN · Canonical shipping ultrasonic OTA wire format for `wirecast --ultra`, `wireclip --ultra`, `tools/ultra_ofdm.py`, and Pairling iOS.  
**Reference implementation:** [tools/ultra_ofdm.py](file:///Users/mergimg0/projects/wirecast/tools/ultra_ofdm.py)  
**Golden fixtures & tables:** [tests/fixtures/ultra_u5/manifest.json](file:///Users/mergimg0/projects/wirecast/tests/fixtures/ultra_u5/manifest.json) and [tests/fixtures/ultra_u5/u5_tables.json](file:///Users/mergimg0/projects/wirecast/tests/fixtures/ultra_u5/u5_tables.json)

---

## 1. Physical Layer Grid (48 kHz Canonical, 96 kHz Invariant)

| Parameter | Value (`48 kHz` canonical) | Value (`96 kHz`) | Notes |
| --- | --- | --- | --- |
| Sample rate `fs` | `48,000 Hz` | `96,000 Hz` | Cross-rate `48k <-> 96k` interoperable |
| FFT size `N_fft` | `4096` | `8192` | `T_u = 85.3333 ms` |
| Subcarrier spacing `DF_V5` | `11.71875 Hz` | `11.71875 Hz` | `fs / N_fft` |
| Active bin range `BINS_V5` | `1554 .. 1833` (`280` bins) | `1554 .. 1833` (`280` bins) | `18,210.9375 – 21,492.1875 Hz` (`3,281.25 Hz` BW) |
| Pilot indices (in `0..279`) | `4, 12, 20, ..., 276` (`35` bins) | Same | `PILOT_STEP = 8` (`93.75 Hz` = `10.67 ms` span) |
| Data indices (in `0..279`) | Remaining `245` bins | Same | `DATA_LOC_V5` |
| Cyclic-suffix WOLA `n_fade` | `56` samples (`1.167 ms`) | `112` samples (`1.167 ms`) | Applied to `[0..n_fade)` of CP and post-`td` suffix |
| Desk CP `n_cp` (`cp_mode=0`) | `632` samples (`13.167 ms`) | `1264` samples (`13.167 ms`) | Exact **`12.00 ms`** (`576` samp) untouched clean CP |
| Reverb CP `n_cp` (`cp_mode=1`) | `800` samples (`16.667 ms`) | `1600` samples (`16.667 ms`) | Exact **`15.50 ms`** (`744` samp) untouched clean CP |
| Symbol step `sym_len` | `N_fft + n_cp` (`4728` / `4896`) | `9456` / `9792` | `98.50 ms` desk / `102.00 ms` reverb |
| Spatial / SLM / FEC flags | `(0, 0, 0)` SISO only | `(0, 0, 0)` | Single-tweeter default (`left`), `-24.0 dBFS` RMS |

### Cyclic-Suffix WOLA OFDM Symbol Synthesis

For each OFDM symbol with frequency-domain vector `F[0..279]`:
1. Place `F` into `spec[1554..1833]` of a zero-initialized `N_fft/2 + 1` real-FFT spectrum and compute `td = irfft(spec, n=N_fft)`.
2. Form the unwindowed extended symbol of length `n_cp + N_fft + n_fade`:
   `sym = [ td[-n_cp:], td, td[:n_fade] ]`
3. Overlap-add consecutive symbols with step `sym_len = N_fft + n_cp` using raised-cosine ramp `r[i] = 0.5 * (1 - cos(pi * i / n_fade))` for `i in 0..n_fade-1`: multiply the first `n_fade` samples by `r` and the last `n_fade` samples by `r[::-1]`. `td` itself is **100% unwindowed**.

---

## 2. Burst Framing & TX Filtering

Concatenate in exact order (all `float64` until final cast to `float32`):

1. `lead`: `0.04 s` (`1920` zeros @ 48 kHz)
2. `wake`: `0.08 s` (`3840` samples) of `0.4 * target_rms * sin(2*pi * 20250 * t) * tukey(N_wake, alpha=0.30)`
3. `gap_w`: `0.02 s` (`960` zeros)
4. `chirp`: `0.10 s` (`4800` samples) unit-RMS linear chirp `19,000 -> 21,450 Hz` multiplied by `tukey(N_chirp, alpha=0.12)`, scaled by `target_rms`
5. `gap_c`: `0.015 s` (`720` zeros, `CHIRP_GAP_V5`)
6. `ofdm_body`: WOLA concatenation of:
   - `3` distinct QPSK training symbols (`TRAIN_MAT_V5[0..2]`, exact signs in `u5_tables.json`)
   - `1` QPSK control symbol (`pilots = _pilot_vec_v5(0)`, `data = _qam_mod(ctl_bits_490, bps=2)`)
   - `N_data_syms` data symbols (`s = 0..N_data_syms-1`, `pilots = _pilot_vec_v5(s + 1)`, `data = _qam_mod(sym_bits, mode.bps)`)
   Normalized so `RMS(ofdm_body) == target_rms` (`10**(rms_dbfs / 20)`), soft peak guard `min(0.75, 4.5 * target_rms)`.
7. `tail`: `0.07 s` (`3360` zeros)

Apply linear-phase Kaiser FIR high-pass filter (`scipy.signal.firwin(169, 17850.0, pass_zero="highpass", window=("kaiser", 8.0), fs=48000)`, zero-phase `mode="same"` convolution; `337` taps at 96 kHz), then cast to IEEE-754 little-endian `float32`. Audible leakage below `17.5 kHz` is `<-82 dB` (`-87.6 dB` typical).

---

## 3. Control Symbol (48-bit Header -> 490 QPSK Bits)

6-byte big-endian control block (`ctl6`):

| Byte | Bits | Field | Frozen U5 SISO Value |
| --- | --- | --- | --- |
| `0` | `7..0` | `magic` | `0x56` (`'V'`) |
| `1` | `3..0` | `mode_id` | `0..6` (see Mode Table) |
| `1` | `4` | `cp_mode` | `0` = desk `12.00 ms`, `1` = reverb `15.50 ms` |
| `1` | `6..5` | `spatial_mode` | **`0`** (frozen SISO; non-zero rejected) |
| `1` | `7` | reserved | `0` |
| `2` | `3..0` | `slm_idx` | **`0`** (frozen no-SLM; non-zero rejected) |
| `2` | `7..4` | `fec_mode` | **`0`** (frozen K=7+RS; non-zero rejected) |
| `3..4` | `15..0` | `info_len` | `len(stream)` (`14..65535`, big-endian `uint16`) |
| `5` | `7..0` | `crc8` | CRC-8 poly `0x31`, init `0xFF`, MSB-first over `ctl6[0..4]` |

Encoding:
1. Unpack `ctl6` MSB-first to `48` bits -> tail-biting-free zero-terminated `K=7, R=1/2` convolutional encoder (`G0 = 0171` octal = `0x79`, `G1 = 0133` octal = `0x5B`, `6` flush zero bits) -> `2 * (48 + 6) = 108` coded bits.
2. Tile cyclically (`np.resize`) to `490` bits (`N_DATA_V5 * 2`, `4.54x` frequency diversity).
3. Permute by `ctl_perm_490` (exact array in `u5_tables.json`, seed `0x43544C35`) and XOR with `ctl_scr_490` (exact bytes in `u5_tables.json`, seed `0x43544C55`).
4. Map `490` bits to `245` Gray-QPSK symbols.

---

## 4. Payload Frame, Compression Codecs & Shortened RS(k+16, k)

14-byte big-endian frame header (`hdr`) prepended to compressed `body` to form `stream = hdr || body`:

| Offset | Size | Field | Description |
| --- | --- | --- | --- |
| `0` | `2` | `magic` | ASCII `"U5"` (`0x55 0x35`) |
| `2` | `1` | `mode_id` | Must match control symbol `mode_id` |
| `3` | `1` | `codec_id` | `0=raw`, `1=zstd`, `2=lzma`, `3=zlib` |
| `4` | `3` | `raw_len` | Uncompressed UTF-8 byte length (24-bit big-endian, `<= 524,288`) |
| `7` | `3` | `body_len` | Compressed `body` byte length (24-bit big-endian) |
| `10` | `4` | `crc32` | Standard IEEE CRC-32 (`zlib.crc32(raw) & 0xFFFFFFFF`) |

### Codec Interoperability (macOS <-> Pairling iOS)

- **`codec_id = 0` (`raw`)**: Exact UTF-8 bytes.
- **`codec_id = 1` (`zstd`)**: Standard Zstandard frame (plain `dict_id == 0` OR pinned dictionary `speedcast_code_128k.zdict`, `dict_id = 0x56A96442`, SHA-256 `4a3bb829...`).
- **`codec_id = 3` (`zlib`) — Native iOS Interop**: Standard **RFC 1950** zlib stream (`zlib.compress(raw, level=9)` — 2-byte zlib header e.g. `0x78 0xDA` + raw RFC 1951 deflate stream + 4-byte big-endian Adler-32 trailer).
  - **In Pairling iOS (Swift):**
    - *Easiest (zero wrapper code):* link Apple's built-in `libz` (`import zlib`) and call `compress2` / `uncompress` (or streaming `inflateInit` / `deflateInit`).
    - *Using Apple `Compression` framework (`COMPRESSION_ZLIB`):* Apple's `COMPRESSION_ZLIB` implements raw RFC 1951 deflate without header/trailer; strip the first `2` bytes and last `4` bytes before `compression_decode_buffer`, or prepend `0x78 0x9C` + append big-endian Adler-32 on encode.
- Receivers MUST accept `codec_id in {0, 1, 3}` (plus `2` when `lzma` is available) and validate strict UTF-8 + `raw_len` + `crc32`.

### Shortened Reed-Solomon `RS(k_i + 16, k_i)` (`t = 8` bytes/block)

- Field: `GF(2^8)` with primitive polynomial `x^8 + x^4 + x^3 + x^2 + 1` (`0x11D`), first consecutive root `alpha^0 = 1`, generator polynomial `rs_gen_poly` (`17` coefficients, exact list in `u5_tables.json`).
- Given `info_len = len(stream)`:
  - `n_blks = max(1, ceil(info_len / 239))`
  - Split evenly: `base, rem = divmod(info_len, n_blks)`; block `i` has `k_i = base + (1 if i < rem else 0)`.
  - For each block: prepend `pad = 239 - k_i` zero bytes, compute `RS(255, 239)` systematic parity (`16` bytes), and drop the `pad` leading zeros -> `k_i + 16` bytes.
  - Round-robin byte-interleave across blocks (`for pos in 0..max_n-1: for cw in cws: if pos < len(cw): emit cw[pos]`).

---

## 5. Multi-Lane Punctured K=7 Soft-BICM & Gray-QAM

### Modes & Profiles

| Profile | Default Mode | `mode_id` | `bps` | Code Rate | Puncture Pattern | Target Link |
| --- | --- | --- | --- | --- | --- | --- |
| `robust` | `qpsk-1/2` | `0` | `2` | `1/2` | `(1, 1)` | Degraded / noisy / off-axis / iPhone |
| `safe` *(default)* | `16qam-3/4` | `2` | `4` | `3/4` | `(1, 1, 1, 0, 0, 1)` | Daily Mac-to-Mac clipboard (high margin) |
| `fast` | `64qam-2/3` | `3` | `6` | `2/3` | `(1, 1, 1, 0)` | Clean desk link |
| *(opt-in `--mode`)* | `256qam-2/3` | `6` | `8` | `2/3` | `(1, 1, 1, 0)` | Max speed (`5.81 kbps` net / `10.0 kbps` eff) |

Additional wire modes supported by RX/TX: `16qam-1/2` (`id=1`, `bps=4`, `(1,1)`), `64qam-3/4` (`id=4`, `bps=6`, `(1,1,1,0,0,1)`), `256qam-3/4` (`id=5`, `bps=8`, `(1,1,1,0,0,1)`).

### BICM Interleaver & Deterministic PRNG

- `total_rs_bytes = len(rs_interleaved)`, `info_bits = total_rs_bytes * 8`.
- `b_lanes = 4` if `total_rs_bytes <= 512` else `8`, `l_lane = ceil(info_bits / b_lanes)`.
- Pad unpacked MSB-first bits with zeros to `b_lanes * l_lane`, stripe round-robin into `(b_lanes, l_lane)` (`bits.reshape(l_lane, b_lanes).T`).
- Encode each lane with zero-terminated `K=7, R=1/2` (`G0=0171, G1=0133`, `6` tail zero bits -> `2*(l_lane + 6)` bits), puncture by cycling `mode.puncture`, transpose and flatten (`punct_2d.T.reshape(-1)`).
- `bits_per_sym = 245 * mode.bps`, `n_data_syms = ceil(total_coded / bits_per_sym)`, `slot_bits = n_data_syms * bits_per_sym`.
- Diversity-pad tail slots by wrapping front coded bits (`flat[:slot_bits - total_coded]`).
- Interleave using `perm = default_rng(0x56354249 ^ (mode.id << 16) ^ total_rs_bytes).permutation(slot_bits)`.
- Scramble via XOR with `scr = default_rng(0x56355343 ^ (mode.id << 12) ^ (total_rs_bytes & 0xFFF)).integers(0, 2, size=slot_bits)`.
- Map each symbol's `bits_per_sym` bits into `245` unit-average-power Gray-coded QAM points (`I` from first `bps/2` bits, `Q` from last `bps/2` bits; exact normalized PAM levels in `u5_tables.json`).

> **Swift Porting Note (PCG64):** Python `numpy.random.default_rng(seed)` uses `SeedSequence(seed)` -> `PCG64` (`permutation` via Lemire bounded uint64 Fisher-Yates; `integers(0, 2)` via masked uint32/uint64 draws). All fixed tables (`TRAIN_MAT_V5`, `pilots[0..31]`, `ctl_perm_490`, `ctl_scr_490`, `rs_gen_poly`, `gray_pam_levels`) are exported directly in `tests/fixtures/ultra_u5/u5_tables.json`, and every golden vector `.json` records exact `rs_interleaved_hex`, `ctl_bits_hex`, `data_bits_sha256`, and `pcm_f32le_sha256` so a Swift `SeedSequence + PCG64` implementation can be verified bit-for-bit before touching audio hardware.

---

## 6. Reference Receiver Pipeline & Mission-Critical Repeat/Fallback

1. **Chirp Lock:** Zero-phase bandpass `17.5–22.4 kHz` matched filter against analytic chirp (`snr >= 25`, normalized correlation `nc >= 0.25`).
2. **Causal Demod HPF:** 6th-order `14 kHz` Butterworth applied causally (`sosfilt`, `0.00 ms` pre-ringing).
3. **Pre-FFT SRO Resampling:** Estimate coarse clock skew `delta` from the 3 training symbols and resample with 40-tap Kaiser (`beta=8`) sinc interpolator before OFDM FFT.
4. **CIR First-Arrival Alignment & DPSS Denoising:** Align FFT start `+0.50 ms` ahead of first arrival (`>= 25%` peak tap up to `3.5 ms` earlier), estimate unbiased `(H_est, sigma_k^2)` across the 3 distinct training symbols (`ddof=1` complex), and project `H_est` onto causal DPSS delay subspace `[-1.2 .. +12.5] ms` (`+16.0 ms` in reverb mode).
5. **Tracking:** Coupled 2-state Kalman filter on `[phi_0, omega_sym]` with `Delta_phi_k = phi_0 * (k / k_eff)` + confidence-gated 280-bin DD refinement + slow DPSS-projected DD-CE (`alpha = 0.08`).
6. **Soft Decoding & Dedupe:** Per-bin SNR-weighted max-log-MAP LLRs (SNR cap `2000` / `33 dB`, clip `±40.0`) -> descramble -> deinterleave -> soft-combine tail repeat slots -> depuncture -> `K=7` Soft Viterbi -> shortened `RS(k+16, k)` -> `U5` header & CRC-32 check -> decompress -> strict UTF-8 -> `10.0 s` `sha256` RAM dedupe (handles `--repeat N` and `--fallback` seamlessly).

---

## 7. Verification Commands

```bash
# Re-verify all golden vectors are 100% bit-exact and decode RS=0:
uv run --offline --with numpy --with scipy python3 tools/ultra_ofdm.py verify-vectors

# Full offline selftest suite (silence, 48k/96k, profiles, zstd/zlib/raw, repeat/fallback, vectors):
uv run --offline --with numpy --with scipy python3 tools/ultra_ofdm.py selftest
```

# wirecast

Unidirectional, bit-exact (`SHA-256` verified) **RAM-only UTF-8 clipboard** link over a standard 3.5mm TRS stereo cable (`48 kHz`, `2 ch`, `24-bit` / `float32`). **Clip-only by design: zero file transfer, zero disk writes.**

- **Unidirectional Mac A (send-only) → Mac B (receive-only)**, plus compatible with iOS USB-C DAC senders (`__clip__.*` and `__ping__.txt`).
- **Zero network sockets, zero daemons, zero Accessibility/Screen-Recording permissions, zero inbox directories.**
- **Direct `float32` CoreAudio TX (`wirecast` / `wireclip`):** targets your wired output (`External Headphones` / `Cubilux` / `Line Out`) explicitly at unity gain `1.0`, calibrates `External Headphones` to 75% when it is the default output, refuses built-in speakers/Bluetooth, and rejects file paths or binary bytes.
- **Low-latency RAM-only clipboard RX (`speedcast_modem.py listen`):** `64 ms` CoreAudio polling with a zero-CPU idle energy gate, `320 ms` early header lock, normalized wake-tone chirp rejection, valid UTF-8 `__clip__.*` envelopes piped straight into `pbcopy` in RAM (3 s SHA-256 dedup), and non-destructive `__ping__.txt` calibration lines (`PING OK · dBFS · EVM · XT · Vol`). Any non-clip or binary payload is rejected in RAM with zero disk writes.
- **High-order Stereo `2×2 MIMO` OFDM PHY (`v0.7.2`):** `linein-max` (`1024-QAM`, tiny clips `<= 1.2 KB` compressed), `dmt` (`262,144-QAM`), **`dmt-1m`** (`1,048,576-QAM` / `1M-QAM` default for larger clips), and C99 `pas-4m` (`4,194,304-QAM` QC-LDPC).

## Quickstart

### 1. Receiver — Mac B (Receive-Only, Analog Line-IN → RAM Clipboard)

Connect a 3.5mm TRS stereo cable from Mac A's headphone jack (or iOS USB-C DAC) into Mac B's USB Line-IN (for example, a Cubilux `Line IN` set to `2 ch 24-bit Integer 48.0 kHz` in Audio MIDI Setup).

Run the foreground RAM-only clipboard listener:

```bash
uv run --with numpy --with scipy --with sounddevice \
  python3 speedcast_modem.py listen --device "Line IN"
```

### 2. Sender — Mac A (Send-Only, Direct `float32` CoreAudio)

```bash
# Verify wired output device & 75% volume without playing audio (blocks built-in speakers & Bluetooth):
./wirecast --check

# Send current macOS clipboard (pbpaste) to Mac B clipboard (auto: linein-max <=1.2KB, dmt-1m larger):
./wirecast

# Stay resident in RAM and beam every new UTF-8 clipboard copy automatically (~0.35 s warm):
./wirecast --watch

# Beam inline UTF-8 text or stdin without touching Mac A's clipboard:
./wirecast --text "hello Mac B"
printf '%s' "$TEXT" | ./wirecast -

# Wireless Bluetooth A2DP Line-IN (auto-detected on B-10S, or explicit --bt; ~350-450 kbps eff):
./wirecast --bt --text "hello over Bluetooth"

# Silent 18.21-21.49 kHz Ultrasonic Over-the-Air (frozen U5 SISO v1.0, 48 kHz, zero cables/BT):
# Mac B listens on built-in mic: uv run --with numpy --with scipy --with sounddevice python3 tools/ultra_ofdm.py listen
./wirecast --ultra --text "hello silently through thin air"                         # --profile safe (default: 16qam-3/4)
./wirecast --ultra --profile robust --codec zlib --repeat 2 --text "iOS-ready"     # degraded air / Pairling iOS zlib
./wirecast --ultra --profile fast --fallback --text "fast with qpsk-1/2 backup"    # 64qam-2/3 + robust fallback
./wirecast --ultra --mode 256qam-2/3 --text "opt-in max speed"                     # explicit 256qam-2/3 opt-in
```

## Envelope Protocol (Clip-Only)

- `__clip__.txt` / `__clip__.code.<lang>.txt` (any `__clip__.*` with valid UTF-8): decoded in RAM and piped straight to `pbcopy` (zero disk writes).
- `__ping__.txt` (`WIRECAST_PING|vol=...|profile=...|route=...`): prints a single live calibration line (`PING OK · -17.5 dBFS (IDEAL) · EVM -58.1 dB · XT -75.4 dB`) without touching clipboard or disk.
- Any non-clip filename or binary/non-UTF-8 payload: **rejected in RAM, never written to disk.**

## Self-Test

```bash
uv run --with numpy --with scipy python3 speedcast_modem.py selftest
```

## License

MIT

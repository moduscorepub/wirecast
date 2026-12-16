# wirecast

Lightweight, bit-exact (`SHA-256` verified) analog audio copy-paste and file link over a standard 3.5mm TRS stereo cable (`48 kHz`, `2 ch`, `24-bit` / `float32`).

- **Zero network sockets, zero daemons, zero Accessibility/Screen-Recording permissions.**
- **Direct `float32` CoreAudio TX (`wirecast`):** targets your wired output (`External Headphones` / `Cubilux` / `Line Out`) explicitly at unity gain `1.0`, leaving macOS default speakers, AirPods, and system alerts untouched.
- **Low-latency RAM-only clipboard RX (`speedcast_modem.py listen`):** `64 ms` CoreAudio polling with a zero-CPU idle energy gate, `320 ms` early header lock, and `__clip__.*` envelopes piped straight into `pbcopy` in RAM with zero inbox files written.
- **High-order Stereo `2×2 MIMO` OFDM PHY (`v0.7.2`):** supports `linein-max` (`1024-QAM`), `linein-4k`–`linein-64k`, `dmt` (`262,144-QAM` MLCM + `RS(255,231)`), `dmt-1m` (`1,048,576-QAM` / `1M-QAM`), and C99 `pas-4m` (`4,194,304-QAM` QC-LDPC), with 2-pass Whittaker cubic-spline clock-wander de-drift.

## Quickstart

### 1. Receiver (Mac B — Pure Analog Line-IN → Clipboard)

Connect a 3.5mm TRS stereo cable from your sender (Mac A headphone jack or USB-C DAC on iPhone/Mac) into Mac B's USB Line-IN (for example, a Cubilux `Line IN` set to `2 ch 24-bit Integer 48.0 kHz` in Audio MIDI Setup).

Run the lightweight foreground listener:

```bash
# RAM-only clipboard mode (decodes UTF-8 text/code straight to pbcopy, writes 0 files):
uv run --with numpy --with scipy --with sounddevice \
  python3 speedcast_modem.py listen --device "Line IN" --clip-only

# Hybrid mode (__clip__.* goes to RAM pbcopy; named files save to ~/wirecast-inbox):
uv run --with numpy --with scipy --with sounddevice \
  python3 speedcast_modem.py listen --device "Line IN" --out-dir ~/wirecast-inbox --clipboard
```

### 2. Sender (Mac A — Direct `float32` CoreAudio)

```bash
# Verify wired output device without playing audio (blocks built-in speakers & Bluetooth):
./wirecast --check

# Send current macOS clipboard (auto: 1K-QAM for tiny clips, 262K-QAM DMT above; 40 ms warm wake):
./wirecast --clip

# Stay resident in RAM and beam every new text/code clipboard copy (~0.35 s warm):
./wirecast --watch-clip

# Send a file using 1,048,576-QAM (1M-QAM) DMT:
./wirecast path/to/file.py --profile dmt-1m

# Pipe stdin:
git diff | ./wirecast - patch.diff
```

## Clipboard Envelope Protocol

Clipboard transfers ride inside the standard `SHA-256` verified filename envelope with slash-free reserved names:

- `__clip__.txt` / `__clip__.code.<lang>.txt`: decoded in RAM and piped directly to `pbcopy` (pass `--save-clips` on `listen` to also archive clips to `--out-dir`).
- Any regular filename (`patch.diff`, `notes.md`): saved to `--out-dir` cleanly.
- Compatible with both Mac A (`./wirecast --clip`) and external `48 kHz` stereo `float32` transmitters (such as an iOS USB-C DAC encoder targeting `v0.6.4`+ profiles up to `dmt-1m`).

## Self-Test

```bash
uv run --with numpy --with scipy python3 speedcast_modem.py selftest
```

## License

MIT

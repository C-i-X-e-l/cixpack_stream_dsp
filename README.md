# cixpack_stream_dsp (Pure-Python Edition)

A real-time, **11-stage 7-band stream music processor** overlay for **Music Assistant (`2.10.16`)**, built as a **100% pure-Python + Numba** DSP core (`~3.7%` single-core CPU at 48 kHz stereo on x86_64/ARM64 using only `numpy` and `numba` already shipped in Music Assistant, with zero native compiler or binary artifacts) with macro-first native Music Assistant UI controls, live parameter morphing, and bidirectional JSON preset compatibility with the desktop CixPack Stream Processor.

> **Rust SIMD Edition:** The compiled Rust DSP edition (`~2.3%` CPU) is maintained on the [`main`](../../tree/main) branch.

---

## Architecture & 11-Stage Signal Chain

The processor runs **post-crossfade** on the continuous stream (once per source/queue feed, fanning out phase-locked to synced devices, while independent players/streams run concurrently across CPU cores via GIL-free Numba kernels) so crossfade detectors analyze untouched track tails while outgoing fade-outs and incoming tracks are glued seamlessly together without clicks or volume jumps. Mono (`1ch`), stereo (`2ch`), and multichannel surround streams (`3ch` up to `7.1 / 8ch`) receive full gain-linked 11-stage processing (preserving 360° bed imaging, ITU-R BS.1770-4 surround weighting, and phase-aligned LFE protection), while unsupported PCM encodings pass through transparently untouched.

1. **Input Trim + 25 Hz Subsonic Filter** — 2nd-order Butterworth high-pass filter strips DC offset and infrasonic rumble.
2. **4-Stage Allpass Phase Rotator** — makes asymmetrical vocal and horn waveforms symmetrical for 1–3 dB of cleaner loudness headroom without altering tone (toggleable).
3. **Independent Mono Bass (`40–300 Hz`)** — phase-aligned 4th-order Linkwitz-Riley crossover collapses low frequencies strictly to mono for tight, even whole-home bass, completely independent of stereo width.
4. **Pre-Leveler 3-Band Dynamic Transient Restorer** — dynamic upward expander (`160 Hz / 2.5 kHz` phase-aligned split) that restores drum snap and liveliness to heavily compressed modern masters while leaving dynamic recordings and silence untouched.
5. **Two-Band Dual-Threshold Gated Wideband Automatic Gain Control** — slow volume leveling across Bass (`< 180 Hz`) and Mid/High (`> 180 Hz`) with adjustable target level (`-20 dB` default), bass coupling, 4th-order detector bass roll-off + gentle treble roll-off, slow-gate zone (protects acoustic intros & crossfade fade-outs), hard silence freeze, hold timer, `±24 dB` max range cap, and smooth `0 dB` live bypass.
6. **4-Zone Musical Tone Shaper + Bass Impact, Punch & Harmonic Warmth** — `Deep Bass`, `Mid Bass / Punch`, `Presence`, and `Highs / Air` contours plus transient-driven **Bass Impact** (`40–100 Hz` deep kick thump), **Bass Punch** (`75–185 Hz` crisp upper-bass snap), and subtle band-limited `95–260 Hz` warm bass overtones so low end stays tangible on smaller speakers.
7. **Pre-Multiband Wideband Progressive Glue** — smooths incoming mix dynamics with a perceptually weighted detector (`220 Hz` bass roll-off) and program-dependent release ahead of the 7-band split.
8. **Phase-Aligned 7-Band Linkwitz-Riley (`24 dB/oct`, 64-bit SIMD internal precision) Multiband Engine** (`60 / 150 / 400 / 1200 / 3500 / 9000 Hz` default, customizable with `< ±0.01 dB` flat sum):
   - Decoupled per-band downward noise gate at true noise-floor thresholds (`-72` to `-80 dB` below full scale by default so quiet intros & fade tails keep full top air)
   - Per-band RMS compressor with **progressive nonlinear release**, **kick compressor attack delay**, and **bass-isolated inter-band gain coupling**
   - **Multiband adaptive target-width stereo imaging (`0–200%`, Bands 3–7)** with **Natural Pan** (preserves intentional hard-panned L/R mixes; optional Tightened Pan mode), per-zone width trims, and bounded max widening & max narrowing
   - Per-band fast peak limiters + **dedicated high-frequency de-harsh / brilliance limiter** (Bands 6–7 with adjustable speed preventing high-frequency intermodulation without dulling top-octave air)
9. **Post-Multiband Wideband Glue / Density Compressor** — perceptually weighted progressive-release glue (ignoring sub-bass below `220 Hz` in its detector) binding all 7 bands into one cohesive mix before peak control.
10. **4-Band Priority-Protected Distortion-Controlled Final Peak Stage** — phase-aligned 4-band Linkwitz-Riley split (`200 Hz / 900 Hz / 2.8 kHz`) with pre-armed High/Vocal priority headroom protection, **drive-invariant broadband headroom scaling**, **sustained-RMS intra-band intermodulation governors**, a **ceiling-tied harmonic-filtered bass clipper**, **phase-aligned 2×/4× half-band split-band clippers**, **independent 4-band smooth lookahead peak limiters**, and a **broadband-only 4× safety clipper**.
11. **Post-Clipper Treble Trim + 5 ms Smooth Lookahead True-Peak Limiter + Optional LUFS Target Lock** — gentle `6.5 kHz` brilliance shelf followed by an independent 4× oversampled true-peak ceiling limiter enforcing a strict `-1.0 dBTP` ceiling with zero splatter and zero inter-sample overs, plus optional ITU-R BS.1770 Output Loudness Target Lock (`-24` to `-6 LUFS`) or Output Unity Auto-Gain.

---

## Controls & Presets in Music Assistant

- **Global Tuning & Preset Library:** `Settings → System → Stream Server → Stream Processor`
  - **Macro-First Primary View + Full Advanced Controls:** Simple macro controls stay exposed on top (*Enable / Preset / Normalization*, *AGC On & Max Range*, *4 Tone Controls*, *Range / Power / Speed*, *Mono Bass & Adaptive Stereo Width 0–200%*, *Final Drive & Output Ceiling*). Toggling **Show advanced settings** expands deeper engineering controls directly inside each section: *AGC Target Level (`-20 dB` default)*, *Natural Pan*, *Section Toggles*, *De-Harsh Speed*, *Output Loudness Target Lock (LUFS)*, *Output Unity Auto-Gain*, *6 Custom 7-Band Crossover Frequencies*, *±12 dB 7-Band Output Trims*, and *Preset Library / JSON Import-Export*.
- **Per-Player Override:** `Settings → Players → <Player> → Audio → Stream processor` (`Use global settings`, `Off (Bypass)`, or pin any saved preset).

### Built-in Presets
| Preset | Character |
|---|---|
| **Studio Punch (Focused)** *(Default)* | Open, musical punch (`-20 dB` AGC target), mono bass `< 140 Hz`, Natural Pan multiband stereo (`92%`), `±12 dB` AGC range (up to `24 dB`), smooth natural highs |
| **Modern Radio (Dense)** | Crisp, dense, forward-presence stream sound (`-1.0 dBTP`) |
| **Classic FM (Balanced)** | Warm hit-radio polish with extra dynamic breathing room |
| **Punchy High Energy** | Maximum density, fast progressive release, tight kick & bass punch |
| **Warm Lounge / Smooth** | Slow velvety AGC, deep analog warmth, soft limiting only |
| **Transparent Leveler** | Minimal coloration; gated wideband leveling + pure S-curve true-peak limiter |
| **Late Night (Low Volume)** | High range + gentle loudness contour for clear quiet-hour listening |

---

## Docker Usage (Composable Layer)

```bash
# Stack on top of cixel_level_crossfade (default):
docker build -f docker/Dockerfile -t cixpack-stream-dsp:2.10.16 .

# Or stack directly on vanilla Music Assistant:
docker build -f docker/Dockerfile \
  --build-arg BASE_IMAGE=ghcr.io/music-assistant/server:2.10.16 \
  -t cixpack-stream-dsp:2.10.16 .
```

---

## Offline Auditioning & Metering CLI

```bash
python tools/audition.py track.wav --preset studio_punch -o out_studio_punch.wav
python tools/audition.py track.wav --all-presets
python tools/audition.py track.wav --preset studio_punch --compare-ref reference.wav
```

---

## Development & Tests

```bash
pytest -v
```

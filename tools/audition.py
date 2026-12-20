"""Offline audition & stream-metering CLI for cixpack_stream_dsp."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

# Allow running directly as `python tools/audition.py` without installing package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cixpack_stream_dsp.config import DEFAULT_PRESET, PRESETS, StreamDspConfig
from cixpack_stream_dsp.metering import analyze_audio, format_comparison_report
from cixpack_stream_dsp.native_bridge import StreamDspEngine
from cixpack_stream_dsp.pcm import decode_pcm, encode_pcm
from cixpack_stream_dsp.presets import PRESET_TITLES, parse_preset_json


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM or IEEE-float WAV files natively without requiring ffmpeg."""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) >= 44 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        # Parse chunks to support IEEE float (audio_format == 3) as well as standard PCM (1)
        pos = 12
        fmt_tag = None
        channels = 2
        sample_rate = 44100
        bits_per_sample = 16
        data_chunk: bytes | None = None
        while pos + 8 <= len(raw_bytes):
            chunk_id = raw_bytes[pos : pos + 4]
            chunk_size = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
            payload = raw_bytes[pos + 8 : pos + 8 + chunk_size]
            if chunk_id == b"fmt " and len(payload) >= 16:
                fmt_tag, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                    "<HHIIHH", payload, 0
                )
            elif chunk_id == b"data":
                data_chunk = payload
            pos += 8 + chunk_size + (chunk_size & 1)

        if fmt_tag == 3 and bits_per_sample == 32 and data_chunk is not None:
            return decode_pcm(data_chunk, "f32le", channels=channels), int(sample_rate)

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    fmt_map = {1: "u8", 2: "s16le", 3: "s24le", 4: "s32le"}
    if sampwidth not in fmt_map:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
    return decode_pcm(raw, fmt_map[sampwidth], channels), int(sample_rate)


def _read_with_ffmpeg(
    path: Path, sample_rate: int = 44100, channels: int = 2, ffmpeg_bin: str = "ffmpeg"
) -> tuple[np.ndarray, int]:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    return decode_pcm(proc.stdout, "f32le", channels), sample_rate


def _load_audio(path: Path, target_sr: int, ffmpeg_bin: str | None) -> tuple[np.ndarray, int]:
    if path.suffix.lower() == ".wav":
        return _read_wav(path)
    if ffmpeg_bin:
        return _read_with_ffmpeg(path, sample_rate=target_sr, channels=2, ffmpeg_bin=ffmpeg_bin)
    raise RuntimeError(
        f"Cannot decode {path.suffix} without ffmpeg on PATH. "
        "Convert to WAV or pass --ffmpeg <path-to-ffmpeg>."
    )


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int, bit_depth: int = 24) -> None:
    fmt = "s24le" if bit_depth == 24 else "s16le"
    sampwidth = 3 if bit_depth == 24 else 2
    pcm = encode_pcm(samples, fmt)
    channels = samples.shape[1] if samples.ndim > 1 else 1
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def _process_and_report(
    samples: np.ndarray,
    sr: int,
    cfg: StreamDspConfig,
    label: str,
    out_path: Path | None,
    bit_depth: int,
    ref_analysis=None,
    ref_label: str = "Reference",
) -> None:
    t0 = time.perf_counter()
    with StreamDspEngine(sample_rate=sr, config=cfg) as engine:
        # Process in realistic 1-second streaming chunks (mirrors MA flow stream)
        chunk_frames = sr
        out = np.empty((samples.shape[0], 2), dtype=np.float32)
        src_stereo = (
            np.repeat(samples, 2, axis=1)
            if samples.shape[1] == 1
            else np.ascontiguousarray(samples[:, :2], dtype=np.float32)
        )
        for start in range(0, src_stereo.shape[0], chunk_frames):
            end = min(start + chunk_frames, src_stereo.shape[0])
            out[start:end] = engine.process_array(src_stereo[start:end])
        metrics = engine.metrics()
        latency_ms = 1000.0 * engine.latency_samples / sr
    elapsed = time.perf_counter() - t0
    dur = src_stereo.shape[0] / float(sr)

    src_stats = analyze_audio(src_stereo, sr)
    proc_stats = analyze_audio(out, sr)

    print(format_comparison_report(src_stats, proc_stats, preset_name=label, ref=ref_analysis, ref_label=ref_label))
    print(
        f"\nEngine stats: processed {dur:.2f}s @ {sr} Hz in {elapsed:.3f}s "
        f"({100.0 * elapsed / max(dur, 1e-6):.2f}% 1-core CPU) | "
        f"latency={latency_ms:.2f} ms | "
        f"AGC={metrics.agc_gain_db:+.2f} dB (bass {metrics.agc_bass_gain_db:+.2f}) | "
        f"TR={metrics.transient_boost_db:+.2f} dB | "
        f"WB1={metrics.wb1_gr_db:+.2f} dB | "
        f"WB2={metrics.glue_gr_db:+.2f} dB | "
        f"limiter GR={metrics.final_limiter_gr_db:+.2f} dB | "
        f"clip={metrics.clip_activity_pct:.1f}%"
    )
    if out_path is not None:
        _write_wav(out_path, out, sr, bit_depth=bit_depth)
        print(f"Wrote: {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audition and meter cixpack_stream_dsp presets on real audio files."
    )
    parser.add_argument("input", type=Path, help="Input track (WAV natively; MP3/FLAC/M4A with ffmpeg)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output WAV path (default: audition_<preset>.wav)")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default=DEFAULT_PRESET, help=f"Built-in preset (default: {DEFAULT_PRESET})")
    parser.add_argument("--all-presets", action="store_true", help="Render and compare all built-in presets")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON preset file")
    parser.add_argument("--compare-ref", type=Path, default=None, help="Optional reference WAV to compare loudness & 7-band spectrum against")
    parser.add_argument("--drive", type=float, default=None, help="Override final_drive_db (-6..+6)")
    parser.add_argument("--range", dest="range_pct", type=float, default=None, help="Override range_pct (0..100)")
    parser.add_argument("--power", type=float, default=None, help="Override power_pct (0..100)")
    parser.add_argument("--speed", type=float, default=None, help="Override speed_pct (0..100)")
    parser.add_argument("--deep-bass", "--bass-boost", dest="deep_bass", type=float, default=None, help="Override deep_bass_db (-6..+9)")
    parser.add_argument("--mid-bass", type=float, default=None, help="Override mid_bass_db (-6..+9)")
    parser.add_argument("--presence", type=float, default=None, help="Override presence_db (-6..+6)")
    parser.add_argument("--highs", type=float, default=None, help="Override highs_db (-6..+6)")
    parser.add_argument("--bass-shape", type=float, default=None, help="Override bass_shape_pct (0..100)")
    parser.add_argument("--glue", type=float, default=None, help="Override glue_density_pct (0..100)")
    parser.add_argument("--wb1", type=float, default=None, help="Override wb1_density_pct (0..100)")
    parser.add_argument("--transient-restore", type=float, default=None, help="Override transient_restore_pct (0..100)")
    parser.add_argument("--agc-bass-coupling", type=float, default=None, help="Override agc_bass_coupling_pct (0..100)")
    parser.add_argument("--final-treble", type=float, default=None, help="Override final_treble_db (-6..+6)")
    parser.add_argument("--hf-limit", type=float, default=None, help="Override hf_limit_db (0..12)")
    parser.add_argument("--clip-balance", type=float, default=None, help="Override clip_vs_limit_pct (0..100)")
    parser.add_argument("--width", type=float, default=None, help="Override stereo_width_pct (0..200; 100 = balanced)")
    parser.add_argument("--no-natural-pan", action="store_true", help="Use Tightened Pan centering instead of Natural Pan")
    parser.add_argument("--no-width", action="store_true", help="Disable M/S stereo width stage")
    parser.add_argument("--no-bass-mono", action="store_true", help="Disable Mono Bass stage")
    parser.add_argument("--bass-mono-hz", type=float, default=None, help="Mono Bass max frequency (40..300 Hz)")
    parser.add_argument("--ceiling", type=float, default=None, help="Override output_ceiling_dbtp (-6..-0.1)")
    parser.add_argument("--no-agc", action="store_true", help="Disable wideband AGC stage")
    parser.add_argument("--agc-target", type=float, default=None, help="Override agc_target_db (-26..-8 dB, default -20)")
    parser.add_argument("--agc-max-range", type=float, default=None, help="Cap wideband AGC max range (0..24 dB)")
    parser.add_argument("--bits", type=int, choices=[16, 24], default=24, help="Output WAV bit depth (default: 24)")
    parser.add_argument("--ffmpeg", type=str, default=None, help="Explicit path to ffmpeg executable")
    parser.add_argument("--no-write", action="store_true", help="Print metrics only without writing WAV output")
    args = parser.parse_args()

    ffmpeg_bin = args.ffmpeg or shutil.which("ffmpeg")
    samples, sr = _load_audio(args.input, target_sr=44100, ffmpeg_bin=ffmpeg_bin)

    ref_analysis = None
    ref_label = "Reference"
    if args.compare_ref is not None:
        ref_samples, ref_sr = _load_audio(args.compare_ref, target_sr=sr, ffmpeg_bin=ffmpeg_bin)
        ref_analysis = analyze_audio(ref_samples, ref_sr)
        ref_label = args.compare_ref.stem[:12]

    if args.all_presets:
        for slug in sorted(PRESETS.keys()):
            cfg = StreamDspConfig.from_preset(slug)
            out_path = None if args.no_write else Path(f"audition_{slug}.wav")
            _process_and_report(
                samples,
                sr,
                cfg,
                PRESET_TITLES.get(slug, slug),
                out_path,
                args.bits,
                ref_analysis=ref_analysis,
                ref_label=ref_label,
            )
            print()
        return 0

    if args.config is not None:
        label, cfg = parse_preset_json(args.config.read_text(encoding="utf-8"), fallback_name=args.config.stem)
    else:
        cfg = StreamDspConfig.from_preset(args.preset)
        label = PRESET_TITLES.get(args.preset, args.preset)

    if args.drive is not None:
        cfg.final_drive_db = args.drive
    if args.range_pct is not None:
        cfg.range_pct = args.range_pct
    if args.power is not None:
        cfg.power_pct = args.power
    if args.speed is not None:
        cfg.speed_pct = args.speed
    if args.deep_bass is not None:
        cfg.deep_bass_db = args.deep_bass
    if args.mid_bass is not None:
        cfg.mid_bass_db = args.mid_bass
    if args.presence is not None:
        cfg.presence_db = args.presence
    if args.highs is not None:
        cfg.highs_db = args.highs
    if args.bass_shape is not None:
        cfg.bass_shape_pct = args.bass_shape
    if args.glue is not None:
        cfg.glue_density_pct = args.glue
    if args.wb1 is not None:
        cfg.wb1_density_pct = args.wb1
    if args.transient_restore is not None:
        cfg.transient_restore_pct = args.transient_restore
    if args.agc_bass_coupling is not None:
        cfg.agc_bass_coupling_pct = args.agc_bass_coupling
    if args.final_treble is not None:
        cfg.final_treble_db = args.final_treble
    if args.hf_limit is not None:
        cfg.hf_limit_db = args.hf_limit
    if args.clip_balance is not None:
        cfg.clip_vs_limit_pct = args.clip_balance
    if args.width is not None:
        cfg.stereo_width_pct = args.width
    if args.no_natural_pan:
        cfg.stereo_preserve_pan_enabled = False
    if args.no_width:
        cfg.stereo_width_enabled = False
    if args.no_bass_mono:
        cfg.bass_mono_enabled = False
    if args.bass_mono_hz is not None:
        cfg.bass_mono_freq_hz = args.bass_mono_hz
    if args.ceiling is not None:
        cfg.output_ceiling_dbtp = args.ceiling
    if args.no_agc:
        cfg.agc_enabled = False
    if args.agc_target is not None:
        cfg.agc_target_db = args.agc_target
    if args.agc_max_range is not None:
        cfg.agc_max_range_db = args.agc_max_range
    cfg = StreamDspConfig(**cfg.to_dict())

    out_path = None if args.no_write else (args.output or Path(f"audition_{cfg.preset}.wav"))
    _process_and_report(
        samples,
        sr,
        cfg,
        label,
        out_path,
        args.bits,
        ref_analysis=ref_analysis,
        ref_label=ref_label,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

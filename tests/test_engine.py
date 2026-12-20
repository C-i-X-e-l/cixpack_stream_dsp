"""Tests for the pure-Python/Numba 7-band stream DSP core and metering."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cixpack_stream_dsp import (
    DEFAULT_PRESET,
    PRESETS,
    StreamDspConfig,
    StreamDspEngine,
    warmup_jit,
)
from cixpack_stream_dsp.metering import analyze_audio, format_comparison_report
from cixpack_stream_dsp.pcm import decode_pcm, encode_pcm


def _make_music_like_stereo(sr: int = 44100, seconds: float = 3.0) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    rng = np.random.default_rng(123)
    env = 0.35 + 0.65 * np.exp(-((t % 0.5) / 0.08))
    l = env * (
        0.15 * np.sin(2.0 * math.pi * 55.0 * t)
        + 0.11 * np.sin(2.0 * math.pi * 120.0 * t)
        + 0.09 * np.sin(2.0 * math.pi * 500.0 * t)
        + 0.07 * np.sin(2.0 * math.pi * 2200.0 * t)
        + 0.03 * np.sin(2.0 * math.pi * 8000.0 * t)
        + 0.02 * rng.standard_normal(t.size)
    )
    r = env * (
        0.15 * np.sin(2.0 * math.pi * 55.0 * t)
        + 0.10 * np.sin(2.0 * math.pi * 120.0 * t)
        + 0.08 * np.sin(2.0 * math.pi * 505.0 * t)
        + 0.07 * np.sin(2.0 * math.pi * 2240.0 * t)
        + 0.03 * np.sin(2.0 * math.pi * 8100.0 * t)
        + 0.02 * rng.standard_normal(t.size)
    )
    return np.stack([l, r], axis=1).astype(np.float32)


@pytest.mark.parametrize("slug", sorted(PRESETS.keys()))
def test_all_builtin_presets_obey_true_peak_ceiling(slug: str) -> None:
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=2.5)
    cfg = StreamDspConfig.from_preset(slug)

    with StreamDspEngine(sr, cfg) as eng:
        out = eng.process_array(src)
        m = eng.metrics()

    assert out.shape == src.shape
    assert np.all(np.isfinite(out))
    stats = analyze_audio(out, sr)
    # Allow tiny 0.15 dB measurement tolerance between 48-tap polyphase and FFT true-peak
    assert stats.true_peak_dbtp <= cfg.output_ceiling_dbtp + 0.15, (
        f"Preset {slug} exceeded ceiling {cfg.output_ceiling_dbtp} dBTP: got {stats.true_peak_dbtp:.2f}"
    )
    assert m.output_true_peak_dbtp <= cfg.output_ceiling_dbtp + 0.1


def test_preset_loudness_hierarchy() -> None:
    """Denser stream presets should produce higher integrated loudness than transparent."""
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=3.5)
    lufs = {}
    for slug in ("transparent", "classic_fm", "modern_radio", "punchy_chr"):
        with StreamDspEngine(sr, StreamDspConfig.from_preset(slug)) as eng:
            lufs[slug] = analyze_audio(eng.process_array(src), sr).integrated_lufs

    assert lufs["transparent"] < lufs["classic_fm"] < lufs["modern_radio"] < lufs["punchy_chr"]


def test_bypass_mode_is_bit_transparent() -> None:
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=0.5)
    cfg = StreamDspConfig.from_preset("modern_radio", {"enabled": False})

    with StreamDspEngine(sr, cfg) as eng:
        lat = eng.latency_samples
        out = eng.process_array(src)

    # Latency-aligned dry bypass guarantees click-free mid-stream ON <-> OFF toggling
    assert lat > 0
    assert np.allclose(out[lat:], src[:-lat], atol=1e-6)


def test_live_parameter_morphing_has_no_clicks() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    tone = (0.15 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src = np.stack([tone, tone], axis=1)

    with StreamDspEngine(sr, StreamDspConfig.from_preset("transparent")) as eng:
        part1 = eng.process_array(src[:sr])
        eng.update_config(StreamDspConfig.from_preset("modern_radio"))
        part2 = eng.process_array(src[sr:])

    combined = np.concatenate([part1, part2], axis=0)
    assert np.all(np.isfinite(combined))
    # Boundary sample step across live preset update must remain smooth (no full-scale pop)
    boundary_jump = float(np.max(np.abs(part2[0] - part1[-1])))
    assert boundary_jump < 0.25


def test_stereo_enhancer_widens_narrow_mids_and_anchors_bass() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Narrow midrange stereo (1 kHz + slight stereo offset) + wide 60 Hz sub bass
    mid = 0.14 * np.sin(2.0 * math.pi * 1000.0 * t)
    side_mid = 0.02 * np.sin(2.0 * math.pi * 1020.0 * t)
    sub_l = 0.10 * np.sin(2.0 * math.pi * 60.0 * t)
    sub_r = -0.10 * np.sin(2.0 * math.pi * 60.0 * t)  # out-of-phase sub should be pulled mono

    # Case A: adaptive target-width stereo on narrow vs wide midrange (0..200% scale, 100% = balanced):
    # - stereo_width_enabled=False leaves raw stereo completely untouched
    # - 100% gently balances narrow tracks toward natural stereo
    # - 180% widens further; 60% tightens wide tracks cleanly; 0% collapses to full mono
    narrow = np.stack([mid + side_mid, mid - side_mid], axis=1).astype(np.float32)
    wide_side = 0.11 * np.sin(2.0 * math.pi * 1020.0 * t)
    wide = np.stack([mid + wide_side, mid - wide_side], axis=1).astype(np.float32)

    cfg_w100 = StreamDspConfig.from_preset(
        "transparent",
        {"stereo_width_enabled": True, "stereo_width_pct": 100.0, "bass_mono_enabled": False},
    )
    cfg_w180 = StreamDspConfig.from_preset(
        "transparent",
        {
            "stereo_width_enabled": True,
            "stereo_width_pct": 180.0,
            "stereo_max_boost_db": 6.0,
            "bass_mono_enabled": False,
        },
    )
    cfg_w180_off = StreamDspConfig.from_preset(
        "transparent",
        {"stereo_width_enabled": False, "stereo_width_pct": 180.0, "bass_mono_enabled": False},
    )
    cfg_w60 = StreamDspConfig.from_preset(
        "transparent",
        {
            "stereo_width_enabled": True,
            "stereo_width_pct": 60.0,
            "stereo_max_atten_db": 6.0,
            "bass_mono_enabled": False,
        },
    )
    cfg_mono = StreamDspConfig.from_preset(
        "transparent",
        {"stereo_width_enabled": True, "stereo_width_pct": 0.0, "bass_mono_enabled": False},
    )
    s_raw_narrow = analyze_audio(narrow, sr).side_to_mid_db
    s_raw_wide = analyze_audio(wide, sr).side_to_mid_db
    with (
        StreamDspEngine(sr, cfg_w100) as e100,
        StreamDspEngine(sr, cfg_w180) as e180,
        StreamDspEngine(sr, cfg_w180_off) as e180_off,
        StreamDspEngine(sr, cfg_w60) as e60,
        StreamDspEngine(sr, cfg_mono) as emono,
    ):
        s100 = analyze_audio(e100.process_array(narrow), sr).side_to_mid_db
        s180 = analyze_audio(e180.process_array(narrow), sr).side_to_mid_db
        s180_off = analyze_audio(e180_off.process_array(narrow), sr).side_to_mid_db
        s60_wide = analyze_audio(e60.process_array(wide), sr).side_to_mid_db
        smono_wide = analyze_audio(emono.process_array(wide)[sr:], sr).side_to_mid_db
        m180 = e180.metrics()
        m60 = e60.metrics()
    # Stereo width disabled bypasses adaptive imaging completely (matches raw input S/M)
    assert abs(s180_off - s_raw_narrow) < 0.1
    # Adaptive target-width imaging at 100% balances narrow tracks; 180% widens further;
    # 60% tightens wide tracks cleanly; 0% collapses to full mono
    assert s100 > s_raw_narrow + 1.5
    assert s180 > s100 + 1.5
    assert s60_wide < s_raw_wide - 2.5
    assert smono_wide < -35.0
    # Band 4 (400-1.2kHz -> stereo_band_gain_db[1]) reports positive boost when widened, negative when tightened
    assert m180.stereo_band_gain_db[1] > 1.0
    assert m60.stereo_band_gain_db[1] < -1.5

    # Case B: Multiband stereo trims act independently across zones (tighten low-mids, widen highs)
    low_mid_m = 0.08 * np.sin(2.0 * math.pi * 250.0 * t)
    low_mid_s = 0.07 * np.sin(2.0 * math.pi * 255.0 * t)  # very wide 250 Hz
    hi_m = 0.08 * np.sin(2.0 * math.pi * 6000.0 * t)
    hi_s = 0.015 * np.sin(2.0 * math.pi * 6030.0 * t)  # narrow 6 kHz
    mb_sig = np.stack([low_mid_m + low_mid_s + hi_m + hi_s, low_mid_m - low_mid_s + hi_m - hi_s], axis=1).astype(
        np.float32
    )
    cfg_mb = StreamDspConfig.from_preset(
        "transparent",
        {
            "stereo_width_enabled": True,
            "stereo_width_pct": 100.0,
            "stereo_band_trim_pct": [-30.0, 0.0, 0.0, 30.0],
            "stereo_max_boost_db": 6.0,
            "stereo_max_atten_db": 6.0,
            "bass_mono_enabled": False,
        },
    )
    with StreamDspEngine(sr, cfg_mb) as emb:
        _ = emb.process_array(mb_sig)
        mmb = emb.metrics()
    assert mmb.stereo_band_gain_db[0] < -0.8  # Band 3 (150-400 Hz) tightened
    assert mmb.stereo_band_gain_db[3] > 0.8   # Band 6 (3.5-9 kHz) widened

    # Case C: wide 60 Hz sub -> independent Mono Bass collapses side energy below cutoff even at width == 100%
    wide_sub = np.stack([sub_l, sub_r], axis=1).astype(np.float32)
    cfg_bm_off = StreamDspConfig.from_preset("transparent", {"stereo_width_pct": 100.0, "bass_mono_enabled": False})
    cfg_bm_on = StreamDspConfig.from_preset(
        "transparent", {"stereo_width_pct": 100.0, "bass_mono_enabled": True, "bass_mono_freq_hz": 150.0}
    )
    with StreamDspEngine(sr, cfg_bm_off) as e0, StreamDspEngine(sr, cfg_bm_on) as e1:
        out0 = e0.process_array(wide_sub)
        out1 = e1.process_array(wide_sub)
    side_rms_0 = float(np.sqrt(np.mean((0.5 * (out0[:, 0] - out0[:, 1])) ** 2)))
    side_rms_1 = float(np.sqrt(np.mean((0.5 * (out1[:, 0] - out1[:, 1])) ** 2)))
    assert side_rms_1 < side_rms_0 * 0.15


@pytest.mark.parametrize("pcm_fmt", ["f32le", "s16le", "s24le", "s32le"])
def test_pcm_bytes_roundtrip_all_formats(pcm_fmt: str) -> None:
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=0.25)
    raw_in = encode_pcm(src, pcm_fmt)
    with StreamDspEngine(sr, StreamDspConfig.from_preset("modern_radio")) as eng:
        raw_out = eng.process_pcm_bytes(raw_in, pcm_format=pcm_fmt, channels=2)
    assert len(raw_out) == len(raw_in)
    decoded = decode_pcm(raw_out, pcm_fmt, channels=2)
    assert decoded.shape == src.shape
    assert np.all(np.isfinite(decoded))


def test_mono_input_processing() -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    mono = (0.2 * np.sin(2.0 * math.pi * 440.0 * t))[:, None]
    with StreamDspEngine(sr, StreamDspConfig.from_preset("modern_radio")) as eng:
        out = eng.process_array(mono)
    assert out.shape == mono.shape
    assert np.all(np.isfinite(out))


def test_agc_disable_holds_zero_agc_gain() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    quiet = (0.03 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src = np.stack([quiet, quiet], axis=1)

    with StreamDspEngine(sr, StreamDspConfig.from_preset("modern_radio", {"agc_enabled": False})) as eng:
        _ = eng.process_array(src)
        assert abs(eng.metrics().agc_gain_db) < 0.05


def test_agc_max_range_db_caps_boost() -> None:
    sr = 44100
    t = np.arange(sr * 4, dtype=np.float64) / sr
    # -26 dBFS RMS: comfortably above slow-gate (-30 dBFS) so AGC tracks at full speed up to cap
    quiet = (0.07 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src = np.stack([quiet, quiet], axis=1)

    with StreamDspEngine(
        sr,
        StreamDspConfig.from_preset(
            "modern_radio",
            {"agc_enabled": True, "range_pct": 100.0, "agc_max_range_db": 3.0, "agc_speed_pct": 55.0},
        ),
    ) as eng:
        _ = eng.process_array(src)
        agc_db = eng.metrics().agc_gain_db
        assert 2.0 < agc_db <= 3.05


def test_dual_threshold_agc_slow_gate_and_freeze() -> None:
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float64) / sr
    # -36 dBFS RMS lies between slow_gate (-30 dB) and freeze (-42 dB)
    mid_quiet = (0.022 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src_slow = np.stack([mid_quiet, mid_quiet], axis=1)
    # -52 dBFS RMS lies below freeze (-42 dB)
    very_quiet = (0.0035 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src_freeze = np.stack([very_quiet, very_quiet], axis=1)

    cfg = StreamDspConfig.from_preset(
        "studio_punch",
        {
            "agc_enabled": True,
            "agc_gate_slow_db": -30.0,
            "agc_freeze_db": -42.0,
            "agc_max_range_db": 8.0,
            "agc_speed_pct": 45.0,
        },
    )
    with StreamDspEngine(sr, cfg) as e_slow, StreamDspEngine(sr, cfg) as e_freeze:
        _ = e_slow.process_array(src_slow)
        _ = e_freeze.process_array(src_freeze)
        g_slow = e_slow.metrics().agc_gain_db
        g_freeze = e_freeze.metrics().agc_gain_db
    # Frozen signal barely moves; slow-gated signal climbs gently but does not surge to full 8 dB
    assert abs(g_freeze) < 0.25
    assert 0.3 < g_slow < 4.5


def test_pure_python_engine_warmup_nan_safety_and_defaults() -> None:
    warmup_jit(48000)
    assert DEFAULT_PRESET == "studio_punch"
    cfg = StreamDspConfig()
    assert cfg.preset == "studio_punch"
    assert cfg.bass_mono_enabled is True
    assert cfg.bass_mono_freq_hz == pytest.approx(140.0)

    # Exact group-delay parity across standard Music Assistant sample rates
    for sr, expected_lat in ((44100, 481), (48000, 511), (96000, 871)):
        with StreamDspEngine(sr, cfg) as eng:
            assert eng.latency_samples == expected_lat

    # Non-finite input samples (NaN, +Inf, -Inf) must be sanitized cleanly
    dirty = _make_music_like_stereo(48000, seconds=0.1)
    dirty[10, 0] = np.nan
    dirty[25, 1] = np.inf
    dirty[40, 0] = -np.inf
    dirty[55, 1] = 1e6
    with StreamDspEngine(48000, cfg) as eng:
        out = eng.process_array(dirty)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0


def test_pro_core_v2_glue_and_hf_limiter() -> None:
    sr = 44100
    # Drive with normal-level (-14 dBFS) music-like signal ending near a beat crest so WB2 engages cleanly
    src = (_make_music_like_stereo(sr, seconds=2.08) * 2.2).astype(np.float32)
    with StreamDspEngine(sr, StreamDspConfig.from_preset("studio_punch")) as eng:
        _ = eng.process_array(src)
        m = eng.metrics()
    # Both WB1 (pre-multiband) and WB2 (post-multiband) glue stages engage smoothly on full-level music
    assert m.wb1_gr_db < -0.5
    assert m.glue_gr_db < -0.25

    # HF de-esser / brilliance limiter should tame strong 8 kHz energy when deharsh_enabled=True & hf_limit_db > 0
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sibilant = (0.35 * np.sin(2.0 * math.pi * 8000.0 * t)).astype(np.float32)
    sib_stereo = np.stack([sibilant, sibilant], axis=1)
    cfg_no_hf = StreamDspConfig.from_preset(
        "transparent", {"deharsh_enabled": False, "hf_limit_db": 0.0, "final_drive_db": 0.0}
    )
    cfg_hf = StreamDspConfig.from_preset(
        "transparent", {"deharsh_enabled": True, "hf_limit_db": 8.0, "final_drive_db": 0.0}
    )
    with StreamDspEngine(sr, cfg_no_hf) as e0, StreamDspEngine(sr, cfg_hf) as e1:
        rms0 = float(np.sqrt(np.mean(e0.process_array(sib_stereo)[sr // 2 :] ** 2)))
        rms1 = float(np.sqrt(np.mean(e1.process_array(sib_stereo)[sr // 2 :] ** 2)))
    assert rms1 < rms0 * 0.78


def test_pro_core_v3_split_band_imd_and_wb1_and_transient_restorer() -> None:
    sr = 48000
    t = np.arange(sr * 5, dtype=np.float64) / sr
    # Standard 4:1 two-tone IMD test: 60 Hz + 7 kHz (-6 dBFS peak) driven at +6 dB & 100% clip balance
    sig = (0.40095 * np.sin(2.0 * math.pi * 60.0 * t) + 0.10024 * np.sin(2.0 * math.pi * 7000.0 * t)).astype(
        np.float32
    )
    stereo = np.stack([sig, sig], axis=1)
    cfg = StreamDspConfig.from_preset(
        "studio_punch", {"final_drive_db": 6.0, "clip_vs_limit_pct": 100.0}
    )
    with StreamDspEngine(sr, cfg) as eng:
        out = eng.process_array(stereo)
        m = eng.metrics()

    seg = out[-sr * 2 :, 0].astype(np.float64)
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    spec = np.abs(np.fft.rfft(seg)) ** 2
    p7 = spec[int(np.argmin(np.abs(freqs - 7000.0)))]
    sidebands = sum(
        spec[int(np.argmin(np.abs(freqs - (7000.0 - df))))]
        + spec[int(np.argmin(np.abs(freqs - (7000.0 + df))))]
        for df in (60.0, 120.0, 180.0, 240.0)
    )
    imd_db = 10.0 * math.log10(max(sidebands / max(p7, 1e-24), 1e-20))
    assert imd_db < -70.0, f"Expected split-band two-tone IMD < -70 dB at +6 dB/100% clip, got {imd_db:.1f} dB"
    assert m.output_true_peak_dbtp <= cfg.output_ceiling_dbtp + 0.1

    # Verify WB1, 2-band AGC, and Dynamic Transient Restorer metrics populate cleanly on pulsed music
    src = (_make_music_like_stereo(sr, seconds=3.0) * 2.4).astype(np.float32)
    cfg_v3 = StreamDspConfig.from_preset(
        "studio_punch",
        {"transient_restore_pct": 75.0, "wb1_density_pct": 75.0, "agc_bass_coupling_pct": 40.0},
    )
    with StreamDspEngine(sr, cfg_v3) as eng:
        _ = eng.process_array(src)
        m3 = eng.metrics()
    assert m3.transient_boost_db > 0.2
    assert m3.wb1_gr_db < -0.2
    assert math.isfinite(m3.agc_bass_gain_db)


def test_metering_report_formatting() -> None:
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=2.0)
    with StreamDspEngine(sr, StreamDspConfig.from_preset("modern_radio")) as eng:
        out = eng.process_array(src)
    report = format_comparison_report(
        analyze_audio(src, sr),
        analyze_audio(out, sr),
        preset_name="Modern Radio (Dense)",
    )
    assert "Integrated Loudness (LUFS)" in report
    assert "True Peak 4x (dBTP)" in report
    assert "Band 7" in report


def test_stream_core_v4_crossovers_natural_pan_target_lock_and_toggles() -> None:
    sr = 48000
    src = _make_music_like_stereo(sr, seconds=2.5)

    # 1. Default Studio Punch uses open -20 dB AGC target & Natural Pan ON
    default_cfg = StreamDspConfig()
    assert default_cfg.agc_target_db == pytest.approx(-20.0)
    assert default_cfg.stereo_preserve_pan_enabled is True
    assert default_cfg.stereo_width_pct == pytest.approx(92.0)

    # 2. Custom crossovers + section toggles + Output Loudness Target Lock + reset_loudness_meters
    cfg_custom = StreamDspConfig.from_preset(
        "studio_punch",
        {
            "crossover_freqs_hz": [50.0, 140.0, 380.0, 1100.0, 3200.0, 8500.0],
            "agc_target_db": -18.0,
            "output_target_lock_enabled": True,
            "output_lufs_target_db": -16.0,
            "deharsh_speed_pct": 70.0,
            "band_trim_db": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
    )
    with StreamDspEngine(sr, cfg_custom) as eng:
        out = eng.process_array(src)
        eng.reset_loudness_meters()
        out2 = eng.process_array(src[: sr // 2])
    assert np.all(np.isfinite(out))
    assert np.all(np.isfinite(out2))

    # 3. Natural Pan preserves hard-panned L-only audio far better than Tightened Pan
    t = np.arange(sr * 2, dtype=np.float64) / sr
    left_only = (0.18 * np.sin(2.0 * math.pi * 800.0 * t)).astype(np.float32)
    hard_pan = np.stack([left_only, np.zeros_like(left_only)], axis=1)
    cfg_nat = StreamDspConfig.from_preset(
        "studio_punch",
        {
            "stereo_width_enabled": True,
            "stereo_width_pct": 85.0,
            "stereo_preserve_pan_enabled": True,
            "bass_mono_enabled": False,
        },
    )
    cfg_tight = StreamDspConfig.from_preset(
        "studio_punch",
        {
            "stereo_width_enabled": True,
            "stereo_width_pct": 85.0,
            "stereo_preserve_pan_enabled": False,
            "bass_mono_enabled": False,
        },
    )
    with StreamDspEngine(sr, cfg_nat) as e_nat, StreamDspEngine(sr, cfg_tight) as e_tight:
        o_nat = e_nat.process_array(hard_pan)[sr // 2 :]
        o_tight = e_tight.process_array(hard_pan)[sr // 2 :]
    leak_nat = float(np.sqrt(np.mean(o_nat[:, 1] ** 2))) / max(float(np.sqrt(np.mean(o_nat[:, 0] ** 2))), 1e-9)
    leak_tight = float(np.sqrt(np.mean(o_tight[:, 1] ** 2))) / max(float(np.sqrt(np.mean(o_tight[:, 0] ** 2))), 1e-9)
    assert leak_nat < leak_tight * 0.5


@pytest.mark.parametrize("channels", [3, 4, 6, 8])
def test_multichannel_surround_up_to_7_1_gain_linked_processing(channels: int) -> None:
    """3ch through 7.1 (8ch) surround signals receive full gain-linked 11-stage processing."""
    sr = 48000
    n = sr
    t = np.arange(n, dtype=np.float64) / sr
    env = 0.4 + 0.6 * np.exp(-((t % 0.4) / 0.08))
    base = env * (
        0.18 * np.sin(2.0 * math.pi * 90.0 * t)
        + 0.14 * np.sin(2.0 * math.pi * 650.0 * t)
        + 0.09 * np.sin(2.0 * math.pi * 2800.0 * t)
    )
    lfe = env * 0.35 * np.sin(2.0 * math.pi * 50.0 * t)
    scales = [0.75, 0.75, 1.0, 0.0, 0.40, 0.40, 0.30, 0.30]
    src = np.zeros((n, channels), dtype=np.float32)
    for c in range(channels):
        if channels >= 6 and c == 3:
            src[:, c] = lfe.astype(np.float32)
        else:
            src[:, c] = (base * scales[c]).astype(np.float32)

    cfg = StreamDspConfig.from_preset("modern_radio", {"final_drive_db": 3.0})
    with StreamDspEngine(sr, cfg) as eng:
        out = eng.process_array(src, in_place=False)
        m = eng.metrics()

    assert out.shape == src.shape
    assert np.all(np.isfinite(out))
    assert not np.array_equal(out, src)
    ceil_lin = 10.0 ** ((-1.0 + 0.12) / 20.0)
    tail = out[sr // 2 :]
    for c in range(channels):
        assert float(np.max(np.abs(tail[:, c]))) <= ceil_lin

    rms_c0 = float(np.sqrt(np.mean(tail[:, 0] ** 2)))
    rms_c2 = float(np.sqrt(np.mean(tail[:, 2] ** 2)))
    exp_db = 20.0 * math.log10(scales[0] / scales[2])
    act_db = 20.0 * math.log10(rms_c0 / max(rms_c2, 1e-12))
    assert abs(act_db - exp_db) < 0.40
    if channels >= 6:
        assert float(np.sqrt(np.mean(tail[:, 3] ** 2))) > 0.08
    assert m.output_true_peak_dbtp <= -0.8

    with StreamDspEngine(sr, StreamDspConfig.from_preset("modern_radio", {"enabled": False})) as eng_b:
        lat = eng_b.latency_samples
        out_b = eng_b.process_array(src[: lat + 256])
    assert np.allclose(out_b[lat:], src[:256], atol=1e-5)

    raw_in = encode_pcm(src[:512], "f32le")
    with StreamDspEngine(sr, cfg) as eng_pcm:
        raw_out = eng_pcm.process_pcm_bytes(raw_in, pcm_format="f32le", channels=channels)
    assert len(raw_out) == len(raw_in)
    assert np.all(np.isfinite(decode_pcm(raw_out, "f32le", channels=channels)))


def test_invalid_channel_counts_and_array_shapes_raise_value_error() -> None:
    sr = 48000
    with StreamDspEngine(sr, StreamDspConfig.from_preset("studio_punch")) as eng:
        with pytest.raises(ValueError):
            eng.process_array(np.zeros((64, 0), dtype=np.float32))
        with pytest.raises(ValueError):
            eng.process_array(np.zeros((64, 9), dtype=np.float32))
        with pytest.raises(ValueError):
            eng.process_array(np.zeros((4, 4, 2), dtype=np.float32))
        with pytest.raises(ValueError):
            eng.process_pcm_bytes(b"\x00" * 64, pcm_format="f32le", channels=0)
        with pytest.raises(ValueError):
            eng.process_pcm_bytes(b"\x00" * 72, pcm_format="f32le", channels=9)

    with pytest.raises(ValueError):
        decode_pcm(b"\x00" * 16, "f32le", channels=0)


def test_readonly_inplace_buffer_and_u8_nan_odd_bytes_and_extreme_rates() -> None:
    sr = 48000
    src = _make_music_like_stereo(sr, seconds=0.05)
    readonly_buf = src.copy()
    readonly_buf.setflags(write=False)

    with StreamDspEngine(sr, StreamDspConfig.from_preset("studio_punch")) as eng:
        out = eng.process_array(readonly_buf, in_place=True)
        assert out is not readonly_buf
        assert out.shape == readonly_buf.shape
        assert np.all(np.isfinite(out))

        # Odd-byte / sub-frame PCM payloads return empty bytes consistently across all formats
        for fmt in ("f32le", "s16le", "s24le", "s32le", "u8"):
            assert eng.process_pcm_bytes(b"\x01", pcm_format=fmt, channels=2) == b""

    # u8 PCM roundtrip + NaN/Inf sanitization before integer casts
    raw_u8 = encode_pcm(src[:128], "u8")
    with StreamDspEngine(sr, StreamDspConfig.from_preset("studio_punch")) as eng:
        out_u8 = eng.process_pcm_bytes(raw_u8, pcm_format="u8", channels=2)
    assert len(out_u8) == len(raw_u8)
    dec_u8 = decode_pcm(out_u8, "u8", channels=2)
    assert dec_u8.shape == (128, 2)
    assert np.all(np.isfinite(dec_u8))

    dirty = np.array([[np.nan, np.inf], [-np.inf, 0.5]], dtype=np.float32)
    for fmt in ("s16le", "s24le", "s32le", "u8"):
        enc = encode_pcm(dirty, fmt)
        dec = decode_pcm(enc, fmt, channels=2)
        assert np.all(np.isfinite(dec))
        assert abs(float(dec[0, 0])) < 0.02  # NaN sanitized to 0.0
        assert float(dec[0, 1]) > 0.95  # +Inf clamped to +1.0
        assert float(dec[1, 0]) < -0.95  # -Inf clamped to -1.0

    # Config _clamp must map NaN to safe defaults, never maximum boost/drive (`hi`)
    cfg_nan = StreamDspConfig.from_preset(
        "studio_punch",
        {"final_drive_db": float("nan"), "deep_bass_db": float("nan"), "output_gain_db": float("nan")},
    )
    assert math.isfinite(cfg_nan.final_drive_db) and cfg_nan.final_drive_db == pytest.approx(1.5)
    assert math.isfinite(cfg_nan.deep_bass_db) and cfg_nan.deep_bass_db == pytest.approx(2.2)
    assert math.isfinite(cfg_nan.output_gain_db) and cfg_nan.output_gain_db == pytest.approx(0.0)

    # Extreme supported sample rates (8 kHz and 192 kHz) run cleanly without OOB
    for extreme_sr in (8000, 192000):
        tiny = _make_music_like_stereo(extreme_sr, seconds=0.05)
        with StreamDspEngine(extreme_sr, StreamDspConfig.from_preset("studio_punch")) as eng:
            res = eng.process_array(tiny)
            assert res.shape == tiny.shape
            assert np.all(np.isfinite(res))


def test_concurrent_independent_stereo_streams_bit_exact() -> None:
    """Multiple independent StreamDspEngine instances run concurrently with zero cross-talk."""
    from concurrent.futures import ThreadPoolExecutor

    sr = 48000
    presets = ("studio_punch", "modern_radio", "warm_lounge", "punchy_chr")
    inputs = [
        (_make_music_like_stereo(sr, seconds=0.35) * (0.6 + 0.25 * idx)).astype(np.float32)
        for idx in range(len(presets))
    ]

    def _run_stream(args: tuple[str, np.ndarray]) -> np.ndarray:
        slug, buf = args
        with StreamDspEngine(sr, StreamDspConfig.from_preset(slug)) as eng:
            # Process in realistic ~20 ms chunks
            chunks = [eng.process_array(buf[i : i + 960]) for i in range(0, len(buf), 960)]
            return np.concatenate(chunks, axis=0)

    # Reference sequential outputs
    seq_outputs = [_run_stream((slug, buf)) for slug, buf in zip(presets, inputs, strict=True)]

    # Concurrent multi-stream execution across worker threads
    with ThreadPoolExecutor(max_workers=len(presets)) as pool:
        par_outputs = list(pool.map(_run_stream, zip(presets, inputs, strict=True)))

    for slug, seq, par in zip(presets, seq_outputs, par_outputs, strict=True):
        assert np.array_equal(seq, par), f"Concurrent stream mismatch on preset {slug}"


def test_lazy_import_avoids_numba_when_dsp_inactive() -> None:
    """Importing ma_config and ma_adapter must NOT eagerly import numba until an engine starts."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "import cixpack_stream_dsp.ma_config; "
        "import cixpack_stream_dsp.ma_adapter; "
        "assert 'numba' not in sys.modules, 'numba was eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr




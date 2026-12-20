"""7-band stream DSP configuration model and built-in factory presets."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

NUM_BANDS = 7
NUM_STEREO_ZONES = 4
NUM_CROSSOVERS = 6

CROSSOVER_DEFAULT_HZ: tuple[float, ...] = (60.0, 150.0, 400.0, 1200.0, 3500.0, 9000.0)
CROSSOVER_MIN_HZ: tuple[float, ...] = (35.0, 85.0, 220.0, 650.0, 1800.0, 5000.0)
CROSSOVER_MAX_HZ: tuple[float, ...] = (115.0, 310.0, 880.0, 2500.0, 6800.0, 14500.0)
CROSSOVER_MIN_RATIO = 1.25

BAND_LABELS: tuple[str, ...] = (
    "< 60 Hz (Sub)",
    "60 - 150 Hz (Punch Bass)",
    "150 - 400 Hz (Low-Mid)",
    "400 - 1.2 kHz (Core Mid)",
    "1.2 - 3.5 kHz (Presence)",
    "3.5 - 9 kHz (Brilliance)",
    "> 9 kHz (Air)",
)

DEFAULT_PRESET = "studio_punch"

# Shared defaults for v2 Stream Processor controls (inherited by presets unless overridden)
_COMMON_V2_DEFAULTS: dict[str, Any] = {
    "transient_restore_enabled": True,
    "deharsh_enabled": True,
    "deharsh_speed_pct": 50.0,
    "crossover_freqs_hz": list(CROSSOVER_DEFAULT_HZ),
    "output_gain_db": 0.0,
    "output_auto_gain_enabled": False,
    "multiband_enabled": True,
    "density_enabled": True,
    "punch_enabled": True,
    "low_end_enabled": True,
    "clarity_enabled": True,
    "final_limiter_enabled": True,
    "agc_target_db": -20.0,
    "output_target_lock_enabled": False,
    "output_lufs_target_db": -14.0,
    "stereo_preserve_pan_enabled": True,
}

# Built-in factory presets (100% parity with CixPack Stream Processor)
PRESETS: dict[str, dict[str, Any]] = {
    # Default baseline: open, musical punch with breathing room, mono bass < 140 Hz,
    # pan-preserving multiband stereo, +/- 12 dB AGC range (up to 24 dB), -20 dB AGC target
    "studio_punch": {
        **_COMMON_V2_DEFAULTS,
        "enabled": True,
        "keep_volume_normalization": True,
        "agc_enabled": True,
        "bass_mono_enabled": True,
        "stereo_width_enabled": True,
        "phase_rotator": False,
        "input_gain_db": 0.0,
        "final_drive_db": 1.5,
        "range_pct": 58.0,
        "power_pct": 60.0,
        "speed_pct": 42.0,
        "deep_bass_db": 2.2,
        "mid_bass_db": 1.3,
        "presence_db": 0.5,
        "highs_db": 0.5,
        "bass_shape_pct": 46.0,
        "bass_mono_freq_hz": 140.0,
        "stereo_width_pct": 92.0,
        "output_ceiling_dbtp": -1.0,
        "agc_gate_slow_db": -30.0,
        "agc_freeze_db": -42.0,
        "agc_gate_persist_ms": 450.0,
        "agc_max_range_db": 12.0,
        "agc_speed_pct": 30.0,
        "agc_sidechain_hpf_hz": 120.0,
        "band_coupling_pct": 68.0,
        "progressive_release_pct": 80.0,
        "glue_density_pct": 34.0,
        "noise_gate_depth_db": 9.0,
        "kick_punch_pct": 40.0,
        "bass_impact_pct": 28.0,
        "bass_punch_pct": 0.0,
        "bass_warmth_pct": 22.0,
        "hf_limit_db": 3.5,
        "bass_clip_pct": 42.0,
        "clip_vs_limit_pct": 40.0,
        "clipper_softness_pct": 52.0,
        "stereo_band_trim_pct": [-10.0, -6.0, 0.0, 6.0],
        "stereo_max_boost_db": 5.0,
        "stereo_max_atten_db": 6.0,
        "transient_restore_pct": 20.0,
        "agc_bass_coupling_pct": 65.0,
        "wb1_density_pct": 32.0,
        "noise_gate_thresh_db": -74.0,
        "final_treble_db": -0.3,
        "band_trim_db": [0.8, 0.7, -0.2, 0.2, 0.6, 0.4, 1.8],
        "agc_target_db": -20.0,
        "stereo_preserve_pan_enabled": True,
    },
    # Dense, crisp, forward-presence modern radio sound
    "modern_radio": {
        **_COMMON_V2_DEFAULTS,
        "enabled": True,
        "keep_volume_normalization": True,
        "agc_enabled": True,
        "bass_mono_enabled": True,
        "stereo_width_enabled": True,
        "phase_rotator": True,
        "input_gain_db": 0.0,
        "final_drive_db": 2.5,
        "range_pct": 72.0,
        "power_pct": 76.0,
        "speed_pct": 64.0,
        "deep_bass_db": 2.0,
        "mid_bass_db": 1.5,
        "presence_db": 0.6,
        "highs_db": 0.5,
        "bass_shape_pct": 55.0,
        "bass_mono_freq_hz": 120.0,
        "stereo_width_pct": 120.0,
        "output_ceiling_dbtp": -1.0,
        "agc_gate_slow_db": -30.0,
        "agc_freeze_db": -42.0,
        "agc_gate_persist_ms": 400.0,
        "agc_max_range_db": 12.0,
        "agc_speed_pct": 35.0,
        "agc_sidechain_hpf_hz": 120.0,
        "band_coupling_pct": 65.0,
        "progressive_release_pct": 75.0,
        "glue_density_pct": 45.0,
        "noise_gate_depth_db": 8.0,
        "kick_punch_pct": 35.0,
        "bass_impact_pct": 25.0,
        "bass_punch_pct": 20.0,
        "bass_warmth_pct": 22.0,
        "hf_limit_db": 3.0,
        "bass_clip_pct": 55.0,
        "clip_vs_limit_pct": 52.0,
        "clipper_softness_pct": 40.0,
        "stereo_band_trim_pct": [-10.0, -6.0, 4.0, 10.0],
        "stereo_max_boost_db": 6.0,
        "stereo_max_atten_db": 6.0,
        "transient_restore_pct": 25.0,
        "agc_bass_coupling_pct": 60.0,
        "wb1_density_pct": 45.0,
        "noise_gate_thresh_db": -74.0,
        "final_treble_db": 0.0,
        "band_trim_db": [0.6, 1.0, -0.4, 0.2, 0.8, 0.6, 0.8],
        "agc_target_db": -17.0,
        "stereo_preserve_pan_enabled": False,
    },
    # Warm, lively classic hit-radio balance with extra breathing room
    "classic_fm": {
        **_COMMON_V2_DEFAULTS,
        "enabled": True,
        "keep_volume_normalization": True,
        "agc_enabled": True,
        "bass_mono_enabled": True,
        "stereo_width_enabled": True,
        "phase_rotator": True,
        "input_gain_db": 0.0,
        "final_drive_db": 1.8,
        "range_pct": 62.0,
        "power_pct": 64.0,
        "speed_pct": 50.0,
        "deep_bass_db": 1.6,
        "mid_bass_db": 1.2,
        "presence_db": 0.4,
        "highs_db": 0.3,
        "bass_shape_pct": 42.0,
        "bass_mono_freq_hz": 110.0,
        "stereo_width_pct": 118.0,
        "output_ceiling_dbtp": -1.0,
        "agc_gate_slow_db": -32.0,
        "agc_freeze_db": -44.0,
        "agc_gate_persist_ms": 450.0,
        "agc_max_range_db": 12.0,
        "agc_speed_pct": 30.0,
        "agc_sidechain_hpf_hz": 110.0,
        "band_coupling_pct": 72.0,
        "progressive_release_pct": 65.0,
        "glue_density_pct": 38.0,
        "noise_gate_depth_db": 6.0,
        "kick_punch_pct": 30.0,
        "bass_impact_pct": 18.0,
        "bass_punch_pct": 10.0,
        "bass_warmth_pct": 28.0,
        "hf_limit_db": 2.5,
        "bass_clip_pct": 38.0,
        "clip_vs_limit_pct": 35.0,
        "clipper_softness_pct": 58.0,
        "stereo_band_trim_pct": [-8.0, -4.0, 4.0, 8.0],
        "stereo_max_boost_db": 5.0,
        "stereo_max_atten_db": 5.0,
        "transient_restore_pct": 15.0,
        "agc_bass_coupling_pct": 70.0,
        "wb1_density_pct": 35.0,
        "noise_gate_thresh_db": -76.0,
        "final_treble_db": 0.0,
        "band_trim_db": [0.6, 0.8, 0.1, 0.2, 0.5, 0.4, 0.5],
        "agc_target_db": -18.5,
        "stereo_preserve_pan_enabled": True,
    },
    # Maximum density and tight kick/bass impact for energetic pop/rock/dance
    "punchy_chr": {
        **_COMMON_V2_DEFAULTS,
        "enabled": True,
        "keep_volume_normalization": True,
        "agc_enabled": True,
        "bass_mono_enabled": True,
        "stereo_width_enabled": True,
        "phase_rotator": True,
        "input_gain_db": 0.5,
        "final_drive_db": 3.5,
        "range_pct": 82.0,
        "power_pct": 86.0,
        "speed_pct": 80.0,
        "deep_bass_db": 2.6,
        "mid_bass_db": 2.4,
        "presence_db": 1.0,
        "highs_db": 0.8,
        "bass_shape_pct": 64.0,
        "bass_mono_freq_hz": 130.0,
        "stereo_width_pct": 130.0,
        "output_ceiling_dbtp": -1.0,
        "agc_gate_slow_db": -28.0,
        "agc_freeze_db": -40.0,
        "agc_gate_persist_ms": 350.0,
        "agc_max_range_db": 14.0,
        "agc_speed_pct": 48.0,
        "agc_sidechain_hpf_hz": 130.0,
        "band_coupling_pct": 58.0,
        "progressive_release_pct": 90.0,
        "glue_density_pct": 62.0,
        "noise_gate_depth_db": 10.0,
        "kick_punch_pct": 55.0,
        "bass_impact_pct": 42.0,
        "bass_punch_pct": 38.0,
        "bass_warmth_pct": 30.0,
        "hf_limit_db": 4.5,
        "bass_clip_pct": 70.0,
        "clip_vs_limit_pct": 72.0,
        "clipper_softness_pct": 30.0,
        "stereo_band_trim_pct": [-12.0, -4.0, 8.0, 14.0],
        "stereo_max_boost_db": 7.0,
        "stereo_max_atten_db": 6.0,
        "transient_restore_pct": 30.0,
        "agc_bass_coupling_pct": 50.0,
        "wb1_density_pct": 55.0,
        "noise_gate_thresh_db": -72.0,
        "final_treble_db": -0.5,
        "band_trim_db": [0.9, 1.4, -0.7, 0.3, 1.0, 0.8, 1.0],
        "agc_target_db": -16.0,
        "stereo_preserve_pan_enabled": False,
    },
    # Velvety, open, deep-bass analog warmth with pure soft limiting
    "warm_lounge": {
        **_COMMON_V2_DEFAULTS,
        "enabled": True,
        "keep_volume_normalization": True,
        "agc_enabled": True,
        "bass_mono_enabled": True,
        "stereo_width_enabled": True,
        "phase_rotator": False,
        "input_gain_db": 0.0,
        "final_drive_db": 0.0,
        "range_pct": 50.0,
        "power_pct": 45.0,
        "speed_pct": 30.0,
        "deep_bass_db": 2.4,
        "mid_bass_db": 1.0,
        "presence_db": -0.2,
        "highs_db": 0.2,
        "bass_shape_pct": 25.0,
        "bass_mono_freq_hz": 100.0,
        "stereo_width_pct": 122.0,
        "output_ceiling_dbtp": -1.0,
        "agc_gate_slow_db": -34.0,
        "agc_freeze_db": -46.0,
        "agc_gate_persist_ms": 600.0,
        "agc_max_range_db": 10.0,
        "agc_speed_pct": 22.0,
        "agc_sidechain_hpf_hz": 100.0,
        "band_coupling_pct": 80.0,
        "progressive_release_pct": 45.0,
        "glue_density_pct": 24.0,
        "noise_gate_depth_db": 4.0,
        "kick_punch_pct": 20.0,
        "bass_impact_pct": 15.0,
        "bass_punch_pct": 0.0,
        "bass_warmth_pct": 38.0,
        "hf_limit_db": 2.0,
        "bass_clip_pct": 18.0,
        "clip_vs_limit_pct": 15.0,
        "clipper_softness_pct": 85.0,
        "stereo_band_trim_pct": [-6.0, 0.0, 6.0, 12.0],
        "stereo_max_boost_db": 5.0,
        "stereo_max_atten_db": 4.0,
        "transient_restore_pct": 10.0,
        "agc_bass_coupling_pct": 75.0,
        "wb1_density_pct": 22.0,
        "noise_gate_thresh_db": -78.0,
        "final_treble_db": -0.5,
        "band_trim_db": [0.9, 0.7, 0.3, 0.0, -0.2, -0.3, 0.2],
        "agc_target_db": -20.0,
        "stereo_preserve_pan_enabled": True,
    },
    # Audiophile transparent gated leveler + pure S-curve true-peak safety limiter
    "transparent": {
        **_COMMON_V2_DEFAULTS,
        "enabled": True,
        "keep_volume_normalization": True,
        "agc_enabled": True,
        "bass_mono_enabled": False,
        "stereo_width_enabled": False,
        "phase_rotator": False,
        "input_gain_db": 0.0,
        "final_drive_db": -1.5,
        "range_pct": 38.0,
        "power_pct": 28.0,
        "speed_pct": 25.0,
        "deep_bass_db": 0.0,
        "mid_bass_db": 0.0,
        "presence_db": 0.0,
        "highs_db": 0.0,
        "bass_shape_pct": 50.0,
        "bass_mono_freq_hz": 100.0,
        "stereo_width_pct": 100.0,
        "output_ceiling_dbtp": -1.0,
        "agc_gate_slow_db": -36.0,
        "agc_freeze_db": -48.0,
        "agc_gate_persist_ms": 600.0,
        "agc_max_range_db": 10.0,
        "agc_speed_pct": 20.0,
        "agc_sidechain_hpf_hz": 90.0,
        "band_coupling_pct": 90.0,
        "progressive_release_pct": 30.0,
        "glue_density_pct": 0.0,
        "noise_gate_depth_db": 0.0,
        "kick_punch_pct": 0.0,
        "bass_impact_pct": 0.0,
        "bass_punch_pct": 0.0,
        "bass_warmth_pct": 0.0,
        "hf_limit_db": 0.0,
        "deharsh_enabled": False,
        "bass_clip_pct": 0.0,
        "clip_vs_limit_pct": 0.0,
        "clipper_softness_pct": 90.0,
        "stereo_band_trim_pct": [0.0, 0.0, 0.0, 0.0],
        "stereo_max_boost_db": 3.0,
        "stereo_max_atten_db": 3.0,
        "transient_restore_enabled": False,
        "transient_restore_pct": 0.0,
        "agc_bass_coupling_pct": 100.0,
        "wb1_density_pct": 0.0,
        "noise_gate_thresh_db": -80.0,
        "final_treble_db": 0.0,
        "band_trim_db": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "agc_target_db": -20.0,
        "stereo_preserve_pan_enabled": True,
    },
    # Low-volume listening: high Range + subtle loudness contour for clarity at quiet levels
    "late_night": {
        **_COMMON_V2_DEFAULTS,
        "enabled": True,
        "keep_volume_normalization": True,
        "agc_enabled": True,
        "bass_mono_enabled": True,
        "stereo_width_enabled": True,
        "phase_rotator": True,
        "input_gain_db": 0.0,
        "final_drive_db": 0.5,
        "range_pct": 84.0,
        "power_pct": 70.0,
        "speed_pct": 48.0,
        "deep_bass_db": 3.0,
        "mid_bass_db": 1.8,
        "presence_db": 0.8,
        "highs_db": 0.9,
        "bass_shape_pct": 48.0,
        "bass_mono_freq_hz": 130.0,
        "stereo_width_pct": 110.0,
        "output_ceiling_dbtp": -1.5,
        "agc_gate_slow_db": -32.0,
        "agc_freeze_db": -44.0,
        "agc_gate_persist_ms": 450.0,
        "agc_max_range_db": 16.0,
        "agc_speed_pct": 38.0,
        "agc_sidechain_hpf_hz": 120.0,
        "band_coupling_pct": 70.0,
        "progressive_release_pct": 70.0,
        "glue_density_pct": 45.0,
        "noise_gate_depth_db": 8.0,
        "kick_punch_pct": 25.0,
        "bass_impact_pct": 20.0,
        "bass_punch_pct": 0.0,
        "bass_warmth_pct": 35.0,
        "hf_limit_db": 3.5,
        "bass_clip_pct": 32.0,
        "clip_vs_limit_pct": 30.0,
        "clipper_softness_pct": 70.0,
        "stereo_band_trim_pct": [-10.0, -6.0, 2.0, 6.0],
        "stereo_max_boost_db": 4.0,
        "stereo_max_atten_db": 5.0,
        "transient_restore_pct": 15.0,
        "agc_bass_coupling_pct": 65.0,
        "wb1_density_pct": 40.0,
        "noise_gate_thresh_db": -76.0,
        "final_treble_db": 0.0,
        "band_trim_db": [1.2, 1.1, -0.3, 0.2, 0.7, 0.6, 0.9],
        "agc_target_db": -18.5,
        "stereo_preserve_pan_enabled": True,
    },
}


def _clamp(val: float, lo: float, hi: float, default: float | None = None) -> float:
    f = float(val)
    if math.isnan(f):
        fallback = default if default is not None else max(lo, min(hi, 0.0))
        return max(lo, min(hi, fallback))
    return max(lo, min(hi, f))


def _clamp_list(vals: Any, length: int, default: float, lo: float, hi: float) -> list[float]:
    arr = list(vals) if isinstance(vals, (list, tuple)) else []
    while len(arr) < length:
        arr.append(default)
    return [_clamp(v, lo, hi, default) for v in arr[:length]]


def sanitize_crossovers(freqs: Any) -> list[float]:
    """Enforce non-overlapping strictly ascending crossover frequencies across all 6 band splits."""
    raw = list(freqs) if isinstance(freqs, (list, tuple)) else []
    out: list[float] = []
    for i in range(NUM_CROSSOVERS):
        val = float(raw[i]) if i < len(raw) else CROSSOVER_DEFAULT_HZ[i]
        out.append(_clamp(val, CROSSOVER_MIN_HZ[i], CROSSOVER_MAX_HZ[i], CROSSOVER_DEFAULT_HZ[i]))
    for i in range(1, NUM_CROSSOVERS):
        min_sep = out[i - 1] * CROSSOVER_MIN_RATIO
        if out[i] < min_sep:
            out[i] = min(min_sep, CROSSOVER_MAX_HZ[i])
    for i in range(NUM_CROSSOVERS - 2, -1, -1):
        max_sep = out[i + 1] / CROSSOVER_MIN_RATIO
        if out[i] > max_sep:
            out[i] = max(max_sep, CROSSOVER_MIN_HZ[i])
    return out


@dataclass
class StreamDspConfig:
    """Configuration for the 11-stage 7-band stream music processor."""

    # Core toggles
    enabled: bool = True
    preset: str = DEFAULT_PRESET
    keep_volume_normalization: bool = True
    agc_enabled: bool = True
    bass_mono_enabled: bool = True
    stereo_width_enabled: bool = True
    phase_rotator: bool = False

    # Primary musical macros (defaults match Studio Punch)
    input_gain_db: float = 0.0
    final_drive_db: float = 1.5
    range_pct: float = 58.0
    power_pct: float = 60.0
    speed_pct: float = 42.0
    deep_bass_db: float = 2.2
    mid_bass_db: float = 1.3
    presence_db: float = 0.5
    highs_db: float = 0.5
    bass_shape_pct: float = 46.0
    bass_mono_freq_hz: float = 140.0
    stereo_width_pct: float = 92.0
    output_ceiling_dbtp: float = -1.0

    # Advanced: Wideband AGC & Dual-Threshold Gating
    agc_target_db: float = -20.0
    agc_gate_slow_db: float = -30.0
    agc_freeze_db: float = -42.0
    agc_gate_persist_ms: float = 450.0
    agc_max_range_db: float = 12.0
    agc_speed_pct: float = 30.0
    agc_sidechain_hpf_hz: float = 120.0

    # Advanced: Multiband Dynamics, Glue & Bass Sculpting
    multiband_enabled: bool = True
    density_enabled: bool = True
    punch_enabled: bool = True
    low_end_enabled: bool = True
    clarity_enabled: bool = True
    band_coupling_pct: float = 68.0
    progressive_release_pct: float = 80.0
    glue_density_pct: float = 34.0
    noise_gate_depth_db: float = 9.0
    kick_punch_pct: float = 40.0
    bass_impact_pct: float = 28.0
    bass_punch_pct: float = 0.0
    bass_warmth_pct: float = 22.0

    # Advanced: Multiband Stereo Imaging (Bands 3-7)
    stereo_preserve_pan_enabled: bool = True
    stereo_band_trim_pct: list[float] = field(default_factory=lambda: [-10.0, -6.0, 0.0, 6.0])
    stereo_max_boost_db: float = 5.0
    stereo_max_atten_db: float = 6.0

    # Advanced: Final Stage, Clippers, De-Harsh & Output Loudness
    final_limiter_enabled: bool = True
    deharsh_enabled: bool = True
    hf_limit_db: float = 3.5
    deharsh_speed_pct: float = 50.0
    bass_clip_pct: float = 42.0
    clip_vs_limit_pct: float = 40.0
    clipper_softness_pct: float = 52.0
    final_treble_db: float = -0.3
    output_gain_db: float = 0.0
    output_auto_gain_enabled: bool = False
    output_target_lock_enabled: bool = False
    output_lufs_target_db: float = -14.0

    # Advanced: Source restoration, 2-band AGC, pre-multiband glue, and noise-gate floor
    transient_restore_enabled: bool = True
    transient_restore_pct: float = 20.0
    agc_bass_coupling_pct: float = 65.0
    wb1_density_pct: float = 32.0
    noise_gate_thresh_db: float = -74.0

    # Advanced: Custom 7-band crossovers, +/-12 dB output trims, & deep expert per-band JSON overrides
    crossover_freqs_hz: list[float] = field(default_factory=lambda: list(CROSSOVER_DEFAULT_HZ))
    band_trim_db: list[float] = field(default_factory=lambda: [0.8, 0.7, -0.2, 0.2, 0.6, 0.4, 1.8])
    band_attack_scale: list[float] = field(default_factory=lambda: [1.0] * NUM_BANDS)
    band_release_scale: list[float] = field(default_factory=lambda: [1.0] * NUM_BANDS)
    band_thresh_offset_db: list[float] = field(default_factory=lambda: [0.0] * NUM_BANDS)
    band_lim_offset_db: list[float] = field(default_factory=lambda: [0.0] * NUM_BANDS)

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.keep_volume_normalization = bool(self.keep_volume_normalization)
        self.agc_enabled = bool(self.agc_enabled)
        self.bass_mono_enabled = bool(self.bass_mono_enabled)
        self.stereo_width_enabled = bool(self.stereo_width_enabled)
        self.phase_rotator = bool(self.phase_rotator)
        self.transient_restore_enabled = bool(self.transient_restore_enabled)
        self.deharsh_enabled = bool(self.deharsh_enabled)
        self.output_auto_gain_enabled = bool(self.output_auto_gain_enabled)
        self.output_target_lock_enabled = bool(self.output_target_lock_enabled)
        self.multiband_enabled = bool(self.multiband_enabled)
        self.density_enabled = bool(self.density_enabled)
        self.punch_enabled = bool(self.punch_enabled)
        self.low_end_enabled = bool(self.low_end_enabled)
        self.clarity_enabled = bool(self.clarity_enabled)
        self.final_limiter_enabled = bool(self.final_limiter_enabled)
        self.stereo_preserve_pan_enabled = bool(self.stereo_preserve_pan_enabled)

        self.input_gain_db = _clamp(self.input_gain_db, -12.0, 12.0, 0.0)
        self.final_drive_db = _clamp(self.final_drive_db, -6.0, 6.0, 1.5)
        self.range_pct = _clamp(self.range_pct, 0.0, 100.0, 58.0)
        self.power_pct = _clamp(self.power_pct, 0.0, 100.0, 60.0)
        self.speed_pct = _clamp(self.speed_pct, 0.0, 100.0, 42.0)
        self.deep_bass_db = _clamp(self.deep_bass_db, -6.0, 9.0, 2.2)
        self.mid_bass_db = _clamp(self.mid_bass_db, -6.0, 9.0, 1.3)
        self.presence_db = _clamp(self.presence_db, -6.0, 6.0, 0.5)
        self.highs_db = _clamp(self.highs_db, -6.0, 6.0, 0.5)
        self.bass_shape_pct = _clamp(self.bass_shape_pct, 0.0, 100.0, 46.0)
        self.bass_mono_freq_hz = _clamp(self.bass_mono_freq_hz, 40.0, 300.0, 140.0)
        self.stereo_width_pct = _clamp(self.stereo_width_pct, 0.0, 200.0, 92.0)
        self.output_ceiling_dbtp = _clamp(self.output_ceiling_dbtp, -6.0, -0.1, -1.0)

        self.agc_target_db = _clamp(self.agc_target_db, -26.0, -8.0, -20.0)
        self.agc_freeze_db = _clamp(self.agc_freeze_db, -60.0, -25.0, -42.0)
        self.agc_gate_slow_db = _clamp(self.agc_gate_slow_db, -50.0, -15.0, -30.0)
        if self.agc_gate_slow_db < self.agc_freeze_db + 2.0:
            self.agc_gate_slow_db = min(-15.0, self.agc_freeze_db + 2.0)
        self.agc_gate_persist_ms = _clamp(self.agc_gate_persist_ms, 50.0, 1500.0, 450.0)
        self.agc_max_range_db = _clamp(self.agc_max_range_db, 0.0, 24.0, 12.0)
        self.agc_speed_pct = _clamp(self.agc_speed_pct, 0.0, 100.0, 30.0)
        self.agc_sidechain_hpf_hz = _clamp(self.agc_sidechain_hpf_hz, 20.0, 300.0, 120.0)

        self.band_coupling_pct = _clamp(self.band_coupling_pct, 0.0, 100.0, 68.0)
        self.progressive_release_pct = _clamp(self.progressive_release_pct, 0.0, 100.0, 80.0)
        self.glue_density_pct = _clamp(self.glue_density_pct, 0.0, 100.0, 34.0)
        self.noise_gate_depth_db = _clamp(self.noise_gate_depth_db, 0.0, 24.0, 9.0)
        self.kick_punch_pct = _clamp(self.kick_punch_pct, 0.0, 100.0, 40.0)
        self.bass_impact_pct = _clamp(self.bass_impact_pct, 0.0, 100.0, 28.0)
        self.bass_punch_pct = _clamp(self.bass_punch_pct, 0.0, 100.0, 0.0)
        self.bass_warmth_pct = _clamp(self.bass_warmth_pct, 0.0, 100.0, 22.0)

        self.stereo_band_trim_pct = _clamp_list(self.stereo_band_trim_pct, NUM_STEREO_ZONES, 0.0, -50.0, 50.0)
        self.stereo_max_boost_db = _clamp(self.stereo_max_boost_db, 0.0, 12.0, 5.0)
        self.stereo_max_atten_db = _clamp(self.stereo_max_atten_db, 0.0, 12.0, 6.0)

        self.hf_limit_db = _clamp(self.hf_limit_db, 0.0, 12.0, 3.5)
        self.deharsh_speed_pct = _clamp(self.deharsh_speed_pct, 0.0, 100.0, 50.0)
        self.bass_clip_pct = _clamp(self.bass_clip_pct, 0.0, 100.0, 42.0)
        self.clip_vs_limit_pct = _clamp(self.clip_vs_limit_pct, 0.0, 100.0, 40.0)
        self.clipper_softness_pct = _clamp(self.clipper_softness_pct, 0.0, 100.0, 52.0)
        self.final_treble_db = _clamp(self.final_treble_db, -6.0, 6.0, -0.3)
        self.output_gain_db = _clamp(self.output_gain_db, -12.0, 12.0, 0.0)
        self.output_lufs_target_db = _clamp(self.output_lufs_target_db, -24.0, -6.0, -14.0)

        self.transient_restore_pct = _clamp(self.transient_restore_pct, 0.0, 100.0, 20.0)
        self.agc_bass_coupling_pct = _clamp(self.agc_bass_coupling_pct, 0.0, 100.0, 65.0)
        self.wb1_density_pct = _clamp(self.wb1_density_pct, 0.0, 100.0, 32.0)
        self.noise_gate_thresh_db = _clamp(self.noise_gate_thresh_db, -90.0, -45.0, -74.0)

        self.crossover_freqs_hz = sanitize_crossovers(self.crossover_freqs_hz)
        self.band_trim_db = _clamp_list(self.band_trim_db, NUM_BANDS, 0.0, -12.0, 12.0)
        self.band_attack_scale = _clamp_list(self.band_attack_scale, NUM_BANDS, 1.0, 0.25, 4.0)
        self.band_release_scale = _clamp_list(self.band_release_scale, NUM_BANDS, 1.0, 0.25, 4.0)
        self.band_thresh_offset_db = _clamp_list(self.band_thresh_offset_db, NUM_BANDS, 0.0, -6.0, 6.0)
        self.band_lim_offset_db = _clamp_list(self.band_lim_offset_db, NUM_BANDS, 0.0, -6.0, 6.0)

    @classmethod
    def from_preset(
        cls, preset: str = DEFAULT_PRESET, overrides: dict[str, Any] | None = None
    ) -> StreamDspConfig:
        key = preset.strip().lower() if preset else DEFAULT_PRESET
        if key not in PRESETS:
            raise ValueError(f"Unknown built-in preset {preset!r}; expected one of {sorted(PRESETS)}")
        base = PRESETS[key]
        data: dict[str, Any] = {
            **base,
            "band_trim_db": list(base["band_trim_db"]),
            "stereo_band_trim_pct": list(base["stereo_band_trim_pct"]),
            "crossover_freqs_hz": list(base.get("crossover_freqs_hz", CROSSOVER_DEFAULT_HZ)),
            "preset": key,
        }
        if overrides:
            mapped = dict(overrides)
            if "phase_rotator_enabled" in mapped and "phase_rotator" not in mapped:
                mapped["phase_rotator"] = bool(mapped["phase_rotator_enabled"])
            for k, v in mapped.items():
                if k in cls.__dataclass_fields__:
                    data[k] = list(v) if isinstance(v, (list, tuple)) else v
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["crossover_freqs_hz"] = [round(float(v), 1) for v in self.crossover_freqs_hz]
        raw["band_trim_db"] = [round(float(v), 2) for v in self.band_trim_db]
        raw["stereo_band_trim_pct"] = [round(float(v), 1) for v in self.stereo_band_trim_pct]
        raw["band_attack_scale"] = [round(float(v), 3) for v in self.band_attack_scale]
        raw["band_release_scale"] = [round(float(v), 3) for v in self.band_release_scale]
        raw["band_thresh_offset_db"] = [round(float(v), 2) for v in self.band_thresh_offset_db]
        raw["band_lim_offset_db"] = [round(float(v), 2) for v in self.band_lim_offset_db]
        return raw

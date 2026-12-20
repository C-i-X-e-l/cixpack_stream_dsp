"""Native Music Assistant ConfigEntry definitions, macro-first Primary UI, and signal-flow grouped Advanced UI."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any

from .config import (
    CROSSOVER_MAX_HZ,
    CROSSOVER_MIN_HZ,
    DEFAULT_PRESET,
    StreamDspConfig,
    sanitize_crossovers,
)
from .presets import (
    CURRENT_PRESET_TITLE,
    PRESET_CURRENT,
    delete_preset_file,
    export_preset_json,
    list_presets,
    load_preset_by_slug,
    parse_preset_json,
    save_current_preset,
    save_preset_file,
)

LOGGER = logging.getLogger(__name__)

CONF_STREAMS = "streams"
CATEGORY_STREAM_DSP = "stream_dsp"

# Per-player Audio config entry key & sentinel values
CONF_PLAYER_STREAM_MODE = "stream_dsp_mode"
PLAYER_MODE_GLOBAL = "global"
PLAYER_MODE_OFF = "off"

# Primary Stream Server macro controls (always visible — simple, musical controls for everyday tuning)
CONF_STREAM_ENABLED = "stream_dsp_enabled"
CONF_STREAM_PRESET = "stream_dsp_preset"
CONF_STREAM_KEEP_NORM = "stream_dsp_keep_volume_normalization"
CONF_STREAM_AGC_ENABLED = "stream_dsp_agc_enabled"
CONF_STREAM_AGC_MAX_RANGE = "stream_dsp_agc_max_range_db"
CONF_STREAM_FINAL_DRIVE = "stream_dsp_final_drive_db"
CONF_STREAM_RANGE = "stream_dsp_range_pct"
CONF_STREAM_POWER = "stream_dsp_power_pct"
CONF_STREAM_SPEED = "stream_dsp_speed_pct"
CONF_STREAM_DEEP_BASS = "stream_dsp_deep_bass_db"
CONF_STREAM_MID_BASS = "stream_dsp_mid_bass_db"
CONF_STREAM_PRESENCE = "stream_dsp_presence_db"
CONF_STREAM_HIGHS = "stream_dsp_highs_db"
CONF_STREAM_BASS_MONO = "stream_dsp_bass_mono_enabled"
CONF_STREAM_BASS_MONO_FREQ = "stream_dsp_bass_mono_freq_hz"
CONF_STREAM_STEREO_WIDTH_ENABLED = "stream_dsp_stereo_width_enabled"
CONF_STREAM_STEREO_WIDTH = "stream_dsp_stereo_width_pct"
CONF_STREAM_CEILING = "stream_dsp_output_ceiling_dbtp"

# Section dividers (native labeled horizontal dividers in signal-flow order)
DIV_AGC = "stream_dsp_div_agc"
DIV_TONE = "stream_dsp_div_tone"
DIV_DYNAMICS = "stream_dsp_div_dynamics"
DIV_STEREO = "stream_dsp_div_stereo"
DIV_CLIPPERS = "stream_dsp_div_clippers"
DIV_CROSSOVERS = "stream_dsp_div_crossovers"
DIV_BANDS = "stream_dsp_div_bands"
DIV_PRESETS = "stream_dsp_div_presets"

# Advanced: Input Conditioning, Wideband AGC & Dual-Threshold Gating
CONF_STREAM_INPUT_GAIN = "stream_dsp_input_gain_db"
CONF_STREAM_TRANSIENT_RESTORE_ENABLED = "stream_dsp_transient_restore_enabled"
CONF_STREAM_TRANSIENT_RESTORE = "stream_dsp_transient_restore_pct"
CONF_STREAM_AGC_TARGET = "stream_dsp_agc_target_db"
CONF_STREAM_AGC_GATE_SLOW = "stream_dsp_agc_gate_slow_db"
CONF_STREAM_AGC_FREEZE = "stream_dsp_agc_freeze_db"
CONF_STREAM_AGC_PERSIST = "stream_dsp_agc_gate_persist_ms"
CONF_STREAM_AGC_SPEED = "stream_dsp_agc_speed_pct"
CONF_STREAM_AGC_SC_HPF = "stream_dsp_agc_sidechain_hpf_hz"
CONF_STREAM_AGC_BASS_COUPLING = "stream_dsp_agc_bass_coupling_pct"

# Advanced: Tone, Multiband Dynamics, Section Toggles, Glue & Bass Sculpting
CONF_STREAM_LOW_END_ENABLED = "stream_dsp_low_end_enabled"
CONF_STREAM_CLARITY_ENABLED = "stream_dsp_clarity_enabled"
CONF_STREAM_MULTIBAND_ENABLED = "stream_dsp_multiband_enabled"
CONF_STREAM_DENSITY_ENABLED = "stream_dsp_density_enabled"
CONF_STREAM_PUNCH_ENABLED = "stream_dsp_punch_enabled"
CONF_STREAM_WB1_DENSITY = "stream_dsp_wb1_density_pct"
CONF_STREAM_BAND_COUPLING = "stream_dsp_band_coupling_pct"
CONF_STREAM_PROG_RELEASE = "stream_dsp_progressive_release_pct"
CONF_STREAM_GLUE_DENSITY = "stream_dsp_glue_density_pct"
CONF_STREAM_NG_DEPTH = "stream_dsp_noise_gate_depth_db"
CONF_STREAM_NG_THRESH = "stream_dsp_noise_gate_thresh_db"
CONF_STREAM_KICK_PUNCH = "stream_dsp_kick_punch_pct"
CONF_STREAM_BASS_IMPACT = "stream_dsp_bass_impact_pct"
CONF_STREAM_BASS_PUNCH = "stream_dsp_bass_punch_pct"
CONF_STREAM_BASS_SHAPE = "stream_dsp_bass_shape_pct"
CONF_STREAM_BASS_WARMTH = "stream_dsp_bass_warmth_pct"

# Advanced: Multiband Stereo Imaging (Bands 3-7)
CONF_STREAM_STEREO_PRESERVE_PAN = "stream_dsp_stereo_preserve_pan_enabled"
CONF_STREAM_STEREO_ZONE_KEYS: tuple[str, ...] = (
    "stream_dsp_stereo_low_mid_pct",
    "stream_dsp_stereo_core_mid_pct",
    "stream_dsp_stereo_presence_pct",
    "stream_dsp_stereo_highs_pct",
)
CONF_STREAM_STEREO_MAX_BOOST = "stream_dsp_stereo_max_boost_db"
CONF_STREAM_STEREO_MAX_ATTEN = "stream_dsp_stereo_max_atten_db"

# Advanced: Final Peak Stage, De-Harsh, Clippers, Output Loudness Target & Phase
CONF_STREAM_PHASE_ROTATOR = "stream_dsp_phase_rotator"
CONF_STREAM_FINAL_LIMITER_ENABLED = "stream_dsp_final_limiter_enabled"
CONF_STREAM_DEHARSH_ENABLED = "stream_dsp_deharsh_enabled"
CONF_STREAM_HF_LIMIT = "stream_dsp_hf_limit_db"
CONF_STREAM_DEHARSH_SPEED = "stream_dsp_deharsh_speed_pct"
CONF_STREAM_BASS_CLIP = "stream_dsp_bass_clip_pct"
CONF_STREAM_CLIP_VS_LIMIT = "stream_dsp_clip_vs_limit_pct"
CONF_STREAM_CLIP_SOFTNESS = "stream_dsp_clipper_softness_pct"
CONF_STREAM_FINAL_TREBLE = "stream_dsp_final_treble_db"
CONF_STREAM_OUTPUT_GAIN = "stream_dsp_output_gain_db"
CONF_STREAM_OUTPUT_TARGET_LOCK = "stream_dsp_output_target_lock_enabled"
CONF_STREAM_OUTPUT_LUFS_TARGET = "stream_dsp_output_lufs_target_db"
CONF_STREAM_OUTPUT_AUTO_GAIN = "stream_dsp_output_auto_gain_enabled"

# Advanced: Custom 7-Band Crossover Frequencies
CONF_STREAM_CROSSOVER_KEYS: tuple[str, ...] = (
    "stream_dsp_xover1_hz",
    "stream_dsp_xover2_hz",
    "stream_dsp_xover3_hz",
    "stream_dsp_xover4_hz",
    "stream_dsp_xover5_hz",
    "stream_dsp_xover6_hz",
)

# Advanced: 7-Band Spectral Output Trims (+/- 12 dB)
CONF_STREAM_BAND_TRIM_KEYS: tuple[str, ...] = (
    "stream_dsp_band1_trim_db",
    "stream_dsp_band2_trim_db",
    "stream_dsp_band3_trim_db",
    "stream_dsp_band4_trim_db",
    "stream_dsp_band5_trim_db",
    "stream_dsp_band6_trim_db",
    "stream_dsp_band7_trim_db",
)

# Preset management & Import/Export controls
CONF_STREAM_PRESET_NAME = "stream_dsp_preset_name"
CONF_STREAM_PRESET_DATA = "stream_dsp_preset_data"
ACTION_LOAD_PRESET = "stream_dsp_load_preset"
ACTION_SAVE_PRESET = "stream_dsp_save_preset"
ACTION_DELETE_PRESET = "stream_dsp_delete_preset"
ACTION_EXPORT_PRESET = "stream_dsp_export_preset"
ACTION_IMPORT_PRESET = "stream_dsp_import_preset"

SLIDER_KEYS: tuple[str, ...] = (
    CONF_STREAM_AGC_MAX_RANGE,
    CONF_STREAM_AGC_TARGET,
    CONF_STREAM_FINAL_DRIVE,
    CONF_STREAM_RANGE,
    CONF_STREAM_POWER,
    CONF_STREAM_SPEED,
    CONF_STREAM_DEEP_BASS,
    CONF_STREAM_MID_BASS,
    CONF_STREAM_PRESENCE,
    CONF_STREAM_HIGHS,
    CONF_STREAM_LOW_END_ENABLED,
    CONF_STREAM_CLARITY_ENABLED,
    CONF_STREAM_MULTIBAND_ENABLED,
    CONF_STREAM_DENSITY_ENABLED,
    CONF_STREAM_PUNCH_ENABLED,
    CONF_STREAM_BASS_MONO,
    CONF_STREAM_BASS_MONO_FREQ,
    CONF_STREAM_STEREO_WIDTH_ENABLED,
    CONF_STREAM_STEREO_WIDTH,
    CONF_STREAM_STEREO_PRESERVE_PAN,
    CONF_STREAM_CEILING,
    CONF_STREAM_INPUT_GAIN,
    CONF_STREAM_TRANSIENT_RESTORE_ENABLED,
    CONF_STREAM_TRANSIENT_RESTORE,
    CONF_STREAM_AGC_GATE_SLOW,
    CONF_STREAM_AGC_FREEZE,
    CONF_STREAM_AGC_PERSIST,
    CONF_STREAM_AGC_SPEED,
    CONF_STREAM_AGC_SC_HPF,
    CONF_STREAM_AGC_BASS_COUPLING,
    CONF_STREAM_WB1_DENSITY,
    CONF_STREAM_BAND_COUPLING,
    CONF_STREAM_PROG_RELEASE,
    CONF_STREAM_GLUE_DENSITY,
    CONF_STREAM_NG_DEPTH,
    CONF_STREAM_NG_THRESH,
    CONF_STREAM_KICK_PUNCH,
    CONF_STREAM_BASS_IMPACT,
    CONF_STREAM_BASS_PUNCH,
    CONF_STREAM_BASS_SHAPE,
    CONF_STREAM_BASS_WARMTH,
    *CONF_STREAM_STEREO_ZONE_KEYS,
    CONF_STREAM_STEREO_MAX_BOOST,
    CONF_STREAM_STEREO_MAX_ATTEN,
    CONF_STREAM_PHASE_ROTATOR,
    CONF_STREAM_FINAL_LIMITER_ENABLED,
    CONF_STREAM_DEHARSH_ENABLED,
    CONF_STREAM_HF_LIMIT,
    CONF_STREAM_DEHARSH_SPEED,
    CONF_STREAM_BASS_CLIP,
    CONF_STREAM_CLIP_VS_LIMIT,
    CONF_STREAM_CLIP_SOFTNESS,
    CONF_STREAM_FINAL_TREBLE,
    CONF_STREAM_OUTPUT_GAIN,
    CONF_STREAM_OUTPUT_TARGET_LOCK,
    CONF_STREAM_OUTPUT_LUFS_TARGET,
    CONF_STREAM_OUTPUT_AUTO_GAIN,
    *CONF_STREAM_CROSSOVER_KEYS,
    *CONF_STREAM_BAND_TRIM_KEYS,
)

_CONFIG_GENERATION = 0


def get_config_generation() -> int:
    return _CONFIG_GENERATION


def bump_config_generation() -> int:
    global _CONFIG_GENERATION
    _CONFIG_GENERATION += 1
    return _CONFIG_GENERATION


_DEFAULT_CFG = StreamDspConfig.from_preset(DEFAULT_PRESET)

_STEREO_ZONE_UI_META: tuple[tuple[str, str], ...] = (
    (
        "Low-mid stereo width trim (150 to 400 Hz, %)",
        "Target stereo width adjustment for lower midrange (negative values keep bass guitar and room warmth centered).",
    ),
    (
        "Core midrange stereo width trim (400 to 1200 Hz, %)",
        "Target stereo width adjustment for lead vocals and core instruments (negative values keep vocals solidly centered).",
    ),
    (
        "Presence stereo width trim (1.2 to 3.5 kHz, %)",
        "Target stereo width adjustment for guitars, keyboards, and upper vocal clarity.",
    ),
    (
        "Highs and air stereo width trim (above 3.5 kHz, %)",
        "Target stereo width adjustment for cymbals, sparkle, and top-end spaciousness.",
    ),
)

_CROSSOVER_UI_META: tuple[tuple[str, str], ...] = (
    (
        "Crossover 1: Sub / Punch Bass split (Hz)",
        "Linkwitz-Riley 24 dB/oct split between Band 1 (Sub-bass) and Band 2 (Punch bass). Default 60 Hz.",
    ),
    (
        "Crossover 2: Punch Bass / Low-Mid split (Hz)",
        "Linkwitz-Riley 24 dB/oct split between Band 2 (Punch bass) and Band 3 (Low midrange). Default 150 Hz.",
    ),
    (
        "Crossover 3: Low-Mid / Core Mid split (Hz)",
        "Linkwitz-Riley 24 dB/oct split between Band 3 (Low midrange) and Band 4 (Core midrange). Default 400 Hz.",
    ),
    (
        "Crossover 4: Core Mid / Presence split (Hz)",
        "Linkwitz-Riley 24 dB/oct split between Band 4 (Core midrange) and Band 5 (Presence). Default 1200 Hz.",
    ),
    (
        "Crossover 5: Presence / Brilliance split (Hz)",
        "Linkwitz-Riley 24 dB/oct split between Band 5 (Presence) and Band 6 (Brilliance). Default 3500 Hz.",
    ),
    (
        "Crossover 6: Brilliance / Air split (Hz)",
        "Linkwitz-Riley 24 dB/oct split between Band 6 (Brilliance) and Band 7 (Air). Default 9000 Hz.",
    ),
)

_BAND_UI_META: tuple[tuple[str, str], ...] = (
    ("Band 1 trim (Sub-bass, dB)", "Output level trim (-12 to +12 dB) for sub-bass foundation below Crossover 1."),
    ("Band 2 trim (Punch bass, dB)", "Output level trim (-12 to +12 dB) for kick drum and mid-bass punch."),
    ("Band 3 trim (Low midrange, dB)", "Output level trim (-12 to +12 dB) for warmth and lower-midrange fullness."),
    ("Band 4 trim (Core midrange, dB)", "Output level trim (-12 to +12 dB) for vocal body and guitars."),
    ("Band 5 trim (Presence, dB)", "Output level trim (-12 to +12 dB) for vocal forwardness and clarity."),
    ("Band 6 trim (Brilliance, dB)", "Output level trim (-12 to +12 dB) for crisp detail and cymbal sheen."),
    ("Band 7 trim (Air, dB)", "Output level trim (-12 to +12 dB) for top-end air and openness."),
)

TRANSLATION_ENTRIES: dict[str, str] = {
    "common.config_categories.stream_dsp": "Stream Processor",
    # Per-player Audio override dropdown
    f"common.config_entries.{CONF_PLAYER_STREAM_MODE}.label": "Stream processor",
    f"common.config_entries.{CONF_PLAYER_STREAM_MODE}.description": (
        "Choose whether this player's stream uses the global Stream Server processor "
        "settings, bypasses it completely, or pins a specific saved preset."
    ),
    f"common.config_entries.{CONF_PLAYER_STREAM_MODE}.options.{PLAYER_MODE_GLOBAL}": "Use global settings",
    f"common.config_entries.{CONF_PLAYER_STREAM_MODE}.options.{PLAYER_MODE_OFF}": "Off (Bypass)",
    # Primary controls
    f"core.streams.config_entries.{CONF_STREAM_ENABLED}.label": "Enable stream processor",
    f"core.streams.config_entries.{CONF_STREAM_ENABLED}.description": (
        "Run the 7-band stream audio processor after crossfading on continuous player streams. "
        "Processes each source stream once and distributes it phase-locked to synced speakers."
    ),
    f"core.streams.config_entries.{CONF_STREAM_PRESET}.label": "Stream preset",
    f"core.streams.config_entries.{CONF_STREAM_PRESET}.description": (
        "Choose a preset from /data/stream_dsp_presets/. Editing any slider below and clicking "
        "Save stores your tweaks in the 'Current' working preset while keeping saved presets intact."
    ),
    f"core.streams.config_entries.{ACTION_LOAD_PRESET}.label": "Load selected preset into sliders",
    f"core.streams.config_entries.{ACTION_LOAD_PRESET}.description": (
        "Loads all sliders below with the selected preset's values so you can inspect or customize them."
    ),
    f"core.streams.config_entries.{CONF_STREAM_KEEP_NORM}.label": (
        "Keep volume normalization before processor"
    ),
    f"core.streams.config_entries.{CONF_STREAM_KEEP_NORM}.description": (
        "Recommended (on by default): feeds loudness-normalized audio into the processor for "
        "consistent volume from track to track. Turn off to bypass Music Assistant's volume "
        "normalization while the processor is active."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_ENABLED}.label": "Enable automatic gain control",
    f"core.streams.config_entries.{CONF_STREAM_AGC_ENABLED}.description": (
        "Slow front-end volume leveler ahead of the 7-band compressors. Smoothly holds at 0 dB "
        "when off so crossfade fade-outs pass through completely untouched."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_MAX_RANGE}.label": "Automatic gain max range (dB)",
    f"core.streams.config_entries.{CONF_STREAM_AGC_MAX_RANGE}.description": (
        "Hard plus/minus limit on how far the front-end volume leveler can boost or cut "
        "(independent of multiband Range). Use 3 to 6 dB for gentle leveling on pre-normalized "
        "streams, or 12 to 24 dB for un-normalized libraries and wide volume swings."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_TARGET}.label": "Automatic gain target level (dB)",
    f"core.streams.config_entries.{CONF_STREAM_AGC_TARGET}.description": (
        "Internal reference loudness target for the front-end automatic gain control (-26 to -8 dB). "
        "Default -20 dB keeps mixes open and natural; higher values (-18 to -16 dB) drive the 7-band "
        "dynamics harder for denser stream loudness."
    ),
    f"core.streams.config_entries.{CONF_STREAM_FINAL_DRIVE}.label": "Final drive (dB)",
    f"core.streams.config_entries.{CONF_STREAM_FINAL_DRIVE}.description": (
        "Overall loudness versus clarity drive into the 4x oversampled split-band clippers and "
        "smooth true-peak limiter."
    ),
    f"core.streams.config_entries.{CONF_STREAM_RANGE}.label": "Range (%)",
    f"core.streams.config_entries.{CONF_STREAM_RANGE}.description": (
        "Maximum gain window of the 7-band compressors. Lower keeps a more relaxed dynamic feel; "
        "higher gives tighter, more consistent stream loudness."
    ),
    f"core.streams.config_entries.{CONF_STREAM_POWER}.label": "Power (%)",
    f"core.streams.config_entries.{CONF_STREAM_POWER}.description": (
        "Overall compression strength and fullness across the 7 frequency bands "
        "(0% is nearly transparent; 100% is a dense modern stream sound)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_SPEED}.label": "Speed (%)",
    f"core.streams.config_entries.{CONF_STREAM_SPEED}.description": (
        "How fast the 7-band compressors and peak limiters react "
        "(lower sounds open and musical; higher sounds denser and punchier)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_DEEP_BASS}.label": "Deep bass (dB)",
    f"core.streams.config_entries.{CONF_STREAM_DEEP_BASS}.description": (
        "Sub-bass foundation (low shelf around 34 to 46 Hz plus Band 1 multiband weight)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_MID_BASS}.label": "Mid bass / punch (dB)",
    f"core.streams.config_entries.{CONF_STREAM_MID_BASS}.description": (
        "Kick drum thump and upper-bass punch (contour around 65 to 105 Hz plus Band 2 multiband weight)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_PRESENCE}.label": "Presence (dB)",
    f"core.streams.config_entries.{CONF_STREAM_PRESENCE}.description": (
        "Broad vocal clarity and forwardness contour centered around 2.4 kHz."
    ),
    f"core.streams.config_entries.{CONF_STREAM_HIGHS}.label": "Highs / air (dB)",
    f"core.streams.config_entries.{CONF_STREAM_HIGHS}.description": (
        "Silky top-end brightness and shimmer shelf above 8.5 kHz (protected by the high-frequency de-harsh limiter)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_BASS_MONO}.label": "Mono bass",
    f"core.streams.config_entries.{CONF_STREAM_BASS_MONO}.description": (
        "Combines low frequencies below the Mono bass cutoff into pure mono using a phase-aligned "
        "crossover for tight, even bass across rooms and speakers."
    ),
    f"core.streams.config_entries.{CONF_STREAM_BASS_MONO_FREQ}.label": "Mono bass max frequency (Hz)",
    f"core.streams.config_entries.{CONF_STREAM_BASS_MONO_FREQ}.description": (
        "Cutoff frequency (40 to 300 Hz) below which bass is summed to mono (120 to 150 Hz is the sweet spot)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_STEREO_WIDTH_ENABLED}.label": "Enable stereo width",
    f"core.streams.config_entries.{CONF_STREAM_STEREO_WIDTH_ENABLED}.description": (
        "Turn multiband adaptive stereo imaging (Bands 3 through 7) on or off without losing your slider settings."
    ),
    f"core.streams.config_entries.{CONF_STREAM_STEREO_WIDTH}.label": "Adaptive stereo width (%)",
    f"core.streams.config_entries.{CONF_STREAM_STEREO_WIDTH}.description": (
        "Overall adaptive stereo width target across Bands 3 through 7: 0% is full mono, "
        "100% balances to natural width, below 100% tightens overly wide mixes, and 101% to 200% widens narrow tracks."
    ),
    f"core.streams.config_entries.{CONF_STREAM_STEREO_PRESERVE_PAN}.label": "Preserve natural stereo panning (Natural Pan)",
    f"core.streams.config_entries.{CONF_STREAM_STEREO_PRESERVE_PAN}.description": (
        "On (recommended): keeps intentional hard-panned guitars and stereo drums in place instead of "
        "pulling them toward center. Turn off for Tightened Pan centering."
    ),
    f"core.streams.config_entries.{CONF_STREAM_CEILING}.label": "Output true-peak ceiling (dB true peak)",
    f"core.streams.config_entries.{CONF_STREAM_CEILING}.description": (
        "Strict oversampled output peak limit (-1.0 dB recommended to prevent distortion in "
        "streaming encoders and audio playback hardware)."
    ),
    # Section divider headings (rendered natively as <v-divider /> + bold section label)
    f"core.streams.config_entries.{DIV_AGC}.label": "Wideband Automatic Gain Control",
    f"core.streams.config_entries.{DIV_AGC}.description": (
        "Slow front-end volume leveler with an optional range limit, target reference level, "
        "two-stage quiet gating (slow release plus silence freeze), and detector bass filtering."
    ),
    f"core.streams.config_entries.{DIV_TONE}.label": "Tone & Bass Sculpting",
    f"core.streams.config_entries.{DIV_TONE}.description": (
        "Four-zone musical tone shaper (Deep Bass, Mid Bass, Presence, Highs) plus dynamic bass "
        "impact, upper-bass punch, kick compressor timing, bass contour shape, and harmonic warmth."
    ),
    f"core.streams.config_entries.{DIV_DYNAMICS}.label": "7-Band Multiband Dynamics",
    f"core.streams.config_entries.{DIV_DYNAMICS}.description": (
        "Core 7-band compression controls (Range, Power, Speed) plus pre- and post-multiband wideband "
        "glue, inter-band coupling, program-dependent release, and noise gating."
    ),
    f"core.streams.config_entries.{DIV_STEREO}.label": "Stereo Imaging & Mono Bass",
    f"core.streams.config_entries.{DIV_STEREO}.description": (
        "Phase-aligned mono bass below a chosen cutoff frequency plus multiband adaptive stereo "
        "width control across Bands 3 through 7."
    ),
    f"core.streams.config_entries.{DIV_CLIPPERS}.label": "Final Drive & Output Ceiling",
    f"core.streams.config_entries.{DIV_CLIPPERS}.description": (
        "Overall loudness drive, strict oversampled true-peak ceiling, high-frequency de-harsh, "
        "harmonic-filtered bass clipper, clipper-versus-limiter balance, and optional LUFS loudness lock."
    ),
    f"core.streams.config_entries.{DIV_CROSSOVERS}.label": "7-Band Crossover Frequencies",
    f"core.streams.config_entries.{DIV_CROSSOVERS}.description": (
        "Customize the 6 phase-aligned Linkwitz-Riley 24 dB/oct split frequencies dividing the 7 bands "
        "(minimum 1.25x spacing enforced automatically to prevent overlap)."
    ),
    f"core.streams.config_entries.{DIV_BANDS}.label": "7-Band Spectral Output Trims",
    f"core.streams.config_entries.{DIV_BANDS}.description": (
        "Fine plus/minus 12 dB graphic EQ output balance across each of the 7 phase-aligned frequency bands."
    ),
    f"core.streams.config_entries.{DIV_PRESETS}.label": "Preset Library & JSON Import / Export",
    f"core.streams.config_entries.{DIV_PRESETS}.description": (
        "Save your active settings to /data/stream_dsp_presets/ or copy and paste presets as "
        "JSON text (100% compatible with CixPack Stream Processor Copy JSON)."
    ),
    # Advanced: Input Conditioning & Automatic Gain Control
    f"core.streams.config_entries.{CONF_STREAM_INPUT_GAIN}.label": "Input trim (dB)",
    f"core.streams.config_entries.{CONF_STREAM_INPUT_GAIN}.description": (
        "Input volume adjustment applied before the 25 Hz subsonic rumble filter and automatic gain control."
    ),
    f"core.streams.config_entries.{CONF_STREAM_TRANSIENT_RESTORE_ENABLED}.label": "Enable transient restoration",
    f"core.streams.config_entries.{CONF_STREAM_TRANSIENT_RESTORE_ENABLED}.description": (
        "Turn the pre-AGC 3-band dynamic transient expander on or off without losing its percentage setting."
    ),
    f"core.streams.config_entries.{CONF_STREAM_TRANSIENT_RESTORE}.label": "Transient restoration (%)",
    f"core.streams.config_entries.{CONF_STREAM_TRANSIENT_RESTORE}.description": (
        "3-band dynamic expander ahead of the automatic leveler that detects heavily compressed modern "
        "recordings and restores drum snap and punch without affecting already-dynamic tracks."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_GATE_SLOW}.label": "Slow-gate threshold (dB below full scale)",
    f"core.streams.config_entries.{CONF_STREAM_AGC_GATE_SLOW}.description": (
        "When the audio drops below this level, upward volume boost slows down about 6 times so quiet "
        "acoustic intros and crossfade fade-outs stay natural instead of rushing louder."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_FREEZE}.label": "Silence freeze threshold (dB below full scale)",
    f"core.streams.config_entries.{CONF_STREAM_AGC_FREEZE}.description": (
        "When the audio drops below this level, the automatic gain control locks in place so silence "
        "and fade-out tails never pull up background noise."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_PERSIST}.label": "Gate hold time (ms)",
    f"core.streams.config_entries.{CONF_STREAM_AGC_PERSIST}.description": (
        "Wait time in milliseconds before the slow-gate engages during brief pauses between words or drum beats."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_SPEED}.label": "Automatic gain speed (%)",
    f"core.streams.config_entries.{CONF_STREAM_AGC_SPEED}.description": (
        "How fast the front-end volume leveler adjusts (lower feels like a slow, smooth hand on the "
        "volume fader; higher reacts more quickly to volume changes)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_SC_HPF}.label": "Level detector bass roll-off (Hz)",
    f"core.streams.config_entries.{CONF_STREAM_AGC_SC_HPF}.description": (
        "Filters deep bass and extreme highs out of the level detector only (never the audio you hear) "
        "so heavy sub-bass kicks and cymbals do not pull down vocal volume."
    ),
    f"core.streams.config_entries.{CONF_STREAM_AGC_BASS_COUPLING}.label": "Bass-to-midrange gain coupling (%)",
    f"core.streams.config_entries.{CONF_STREAM_AGC_BASS_COUPLING}.description": (
        "Links the bass and mid-to-high automatic levelers below 180 Hz: 100% acts as a single wideband "
        "leveler; 50 to 70% lets bass-shy tracks fill out slightly without heavy bass drops pulling down vocals."
    ),
    # Advanced: Section Toggles, Dynamics, Glue & Bass Sculpting
    f"core.streams.config_entries.{CONF_STREAM_LOW_END_ENABLED}.label": "Enable low-end tone shaping",
    f"core.streams.config_entries.{CONF_STREAM_LOW_END_ENABLED}.description": (
        "Toggle Deep Bass, Mid Bass, and Bass Harmonic Warmth on or off without losing slider values."
    ),
    f"core.streams.config_entries.{CONF_STREAM_CLARITY_ENABLED}.label": "Enable clarity and air tone shaping",
    f"core.streams.config_entries.{CONF_STREAM_CLARITY_ENABLED}.description": (
        "Toggle Presence, Highs / Air, and Post-Clipper Treble Trim on or off without losing slider values."
    ),
    f"core.streams.config_entries.{CONF_STREAM_MULTIBAND_ENABLED}.label": "Enable 7-band dynamics engine",
    f"core.streams.config_entries.{CONF_STREAM_MULTIBAND_ENABLED}.description": (
        "Master bypass for the 7-band compressors, limiters, gates, and wideband glue stages."
    ),
    f"core.streams.config_entries.{CONF_STREAM_DENSITY_ENABLED}.label": "Enable density and glue compression",
    f"core.streams.config_entries.{CONF_STREAM_DENSITY_ENABLED}.description": (
        "Toggle multiband compression, pre/post wideband glue, and downward noise gating without losing settings."
    ),
    f"core.streams.config_entries.{CONF_STREAM_PUNCH_ENABLED}.label": "Enable punch and impact dynamics",
    f"core.streams.config_entries.{CONF_STREAM_PUNCH_ENABLED}.description": (
        "Toggle dynamic Bass Impact, Bass Punch, and Kick Compressor Attack Delay without losing slider values."
    ),
    f"core.streams.config_entries.{CONF_STREAM_WB1_DENSITY}.label": "Pre-multiband wideband glue (%)",
    f"core.streams.config_entries.{CONF_STREAM_WB1_DENSITY}.description": (
        "Wideband leveler placed before the 7-band split that gently evens out incoming mix peaks "
        "for a cohesive, album-mastered feel."
    ),
    f"core.streams.config_entries.{CONF_STREAM_BAND_COUPLING}.label": "Inter-band coupling (%)",
    f"core.streams.config_entries.{CONF_STREAM_BAND_COUPLING}.description": (
        "Links compressor gain across neighboring bands so solo vocals or sparse instruments do not "
        "cause sudden tonal shifts."
    ),
    f"core.streams.config_entries.{CONF_STREAM_PROG_RELEASE}.label": "Progressive release (%)",
    f"core.streams.config_entries.{CONF_STREAM_PROG_RELEASE}.description": (
        "Program-dependent release curve that recovers quickly from sharp drum hits to avoid pumping, "
        "while staying smooth and steady on sustained notes."
    ),
    f"core.streams.config_entries.{CONF_STREAM_GLUE_DENSITY}.label": "Post-multiband wideband glue (%)",
    f"core.streams.config_entries.{CONF_STREAM_GLUE_DENSITY}.description": (
        "Wideband density compressor after the 7 bands recombine (ignoring sub-bass below 220 Hz in "
        "its detector) that blends all 7 bands into one cohesive, punchy mix before peak limiting."
    ),
    f"core.streams.config_entries.{CONF_STREAM_NG_DEPTH}.label": "Multiband noise gate depth (dB)",
    f"core.streams.config_entries.{CONF_STREAM_NG_DEPTH}.description": (
        "Maximum downward volume reduction in quiet frequency bands below the noise floor (active "
        "bands stay untouched so vocals never duck)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_NG_THRESH}.label": "Multiband noise gate threshold (dB below full scale)",
    f"core.streams.config_entries.{CONF_STREAM_NG_THRESH}.description": (
        "Quiet-floor threshold (-74 dB default, -80 dB on the top air band) so delicate acoustic intros "
        "and fade-out tails keep full sparkle while silence stays clean."
    ),
    f"core.streams.config_entries.{CONF_STREAM_KICK_PUNCH}.label": "Kick compressor attack delay (%)",
    f"core.streams.config_entries.{CONF_STREAM_KICK_PUNCH}.description": (
        "Slightly slows the attack on the two lowest bass compressors so kick-drum hits pass through "
        "cleanly before tightening."
    ),
    f"core.streams.config_entries.{CONF_STREAM_BASS_IMPACT}.label": "Bass impact (%)",
    f"core.streams.config_entries.{CONF_STREAM_BASS_IMPACT}.description": (
        "Adds tight, deep sub-bass thump (40 to 100 Hz) strictly on kick-drum and bass hits without "
        "making steady bass notes boomy."
    ),
    f"core.streams.config_entries.{CONF_STREAM_BASS_PUNCH}.label": "Bass punch (%)",
    f"core.streams.config_entries.{CONF_STREAM_BASS_PUNCH}.description": (
        "Adds energetic upper-bass snap and kick drive (75 to 185 Hz) on drum strikes so beats cut "
        "cleanly through dense mixes."
    ),
    f"core.streams.config_entries.{CONF_STREAM_BASS_SHAPE}.label": "Bass shape contour (%)",
    f"core.streams.config_entries.{CONF_STREAM_BASS_SHAPE}.description": (
        "Shifts the Deep Bass and Mid Bass tone frequencies from deep sub-bass warmth (0%) up to "
        "tighter mid-bass punch (100%)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_BASS_WARMTH}.label": "Bass harmonic warmth (%)",
    f"core.streams.config_entries.{CONF_STREAM_BASS_WARMTH}.description": (
        "Generates subtle warm overtones between 95 and 260 Hz from deep sub-bass notes so bass stays "
        "audible and rich on smaller speakers."
    ),
    # Advanced: Multiband Stereo Imaging
    f"core.streams.config_entries.{CONF_STREAM_STEREO_MAX_BOOST}.label": "Stereo max widening boost (dB)",
    f"core.streams.config_entries.{CONF_STREAM_STEREO_MAX_BOOST}.description": (
        "Limits how much each band's adaptive stereo controller can widen narrow or vintage recordings."
    ),
    f"core.streams.config_entries.{CONF_STREAM_STEREO_MAX_ATTEN}.label": "Stereo max narrowing reduction (dB)",
    f"core.streams.config_entries.{CONF_STREAM_STEREO_MAX_ATTEN}.description": (
        "Limits how much each band's adaptive stereo controller can tighten overly wide or hard-panned mixes."
    ),
    # Advanced: Final Stage, De-Harsh, Clippers, Output Loudness & Phase
    f"core.streams.config_entries.{CONF_STREAM_PHASE_ROTATOR}.label": "Phase rotator (waveform symmetrizer)",
    f"core.streams.config_entries.{CONF_STREAM_PHASE_ROTATOR}.description": (
        "Smoothly shifts phase across frequencies to make lopsided vocal and horn waveforms symmetrical, "
        "giving 1 to 3 dB of cleaner loudness headroom without changing tone."
    ),
    f"core.streams.config_entries.{CONF_STREAM_FINAL_LIMITER_ENABLED}.label": "Enable final peak limiter and clippers",
    f"core.streams.config_entries.{CONF_STREAM_FINAL_LIMITER_ENABLED}.description": (
        "Turn the final split-band clipper and 5 ms true-peak lookahead ceiling limiter on or off."
    ),
    f"core.streams.config_entries.{CONF_STREAM_DEHARSH_ENABLED}.label": "Enable high-frequency de-harsh",
    f"core.streams.config_entries.{CONF_STREAM_DEHARSH_ENABLED}.description": (
        "Turn dedicated high-frequency sibilance and brilliance limiting (Bands 6 and 7) on or off."
    ),
    f"core.streams.config_entries.{CONF_STREAM_HF_LIMIT}.label": "High-frequency de-esser / brilliance limit (dB)",
    f"core.streams.config_entries.{CONF_STREAM_HF_LIMIT}.description": (
        "Tightens fast peak limiting on Bands 6 and 7 (3.5 to 20 kHz) so bright cymbals and vocal "
        "'s' sounds never become harsh or shrill."
    ),
    f"core.streams.config_entries.{CONF_STREAM_DEHARSH_SPEED}.label": "High-frequency de-harsh speed (%)",
    f"core.streams.config_entries.{CONF_STREAM_DEHARSH_SPEED}.description": (
        "Response speed of the high-frequency brilliance limiter (0% smooths cymbals gently; 100% catches fast sibilance)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_BASS_CLIP}.label": "Harmonic-filtered bass clipper (%)",
    f"core.streams.config_entries.{CONF_STREAM_BASS_CLIP}.description": (
        "Trims extreme bass peaks below 200 Hz and filters out upper clipping distortion above 340 Hz "
        "using a phase-aligned low-pass filter."
    ),
    f"core.streams.config_entries.{CONF_STREAM_CLIP_VS_LIMIT}.label": "Final clipper vs. limiter balance (%)",
    f"core.streams.config_entries.{CONF_STREAM_CLIP_VS_LIMIT}.description": (
        "0% uses pure transparent lookahead limiting with zero clipping; 50% gives balanced punch; "
        "100% maximizes loudness through the split-band clippers."
    ),
    f"core.streams.config_entries.{CONF_STREAM_CLIP_SOFTNESS}.label": "Final clipper softness (%)",
    f"core.streams.config_entries.{CONF_STREAM_CLIP_SOFTNESS}.description": (
        "0% gives crisp split-band peak clipping; 100% gives a warmer, softer rounded saturation curve."
    ),
    f"core.streams.config_entries.{CONF_STREAM_FINAL_TREBLE}.label": "Post-clipper treble trim (dB)",
    f"core.streams.config_entries.{CONF_STREAM_FINAL_TREBLE}.description": (
        "High-frequency shelf at 6.5 kHz applied after the split-band clippers and before the final "
        "output ceiling. Use -0.5 to -2 dB to smooth bright clipper edge, or positive values for extra top-end air."
    ),
    f"core.streams.config_entries.{CONF_STREAM_OUTPUT_GAIN}.label": "Final output level trim (dB)",
    f"core.streams.config_entries.{CONF_STREAM_OUTPUT_GAIN}.description": (
        "Post-ceiling output level trim (-12 to +12 dB, default 0 dB)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_OUTPUT_TARGET_LOCK}.label": "Enable output loudness target lock",
    f"core.streams.config_entries.{CONF_STREAM_OUTPUT_TARGET_LOCK}.description": (
        "Automatically steers processed output loudness toward the chosen LUFS target using ITU-R BS.1770 K-weighting."
    ),
    f"core.streams.config_entries.{CONF_STREAM_OUTPUT_LUFS_TARGET}.label": "Output loudness target (LUFS)",
    f"core.streams.config_entries.{CONF_STREAM_OUTPUT_LUFS_TARGET}.description": (
        "Target output loudness in LUFS (-24 to -6 LUFS, default -14 LUFS) when Output loudness target lock is enabled."
    ),
    f"core.streams.config_entries.{CONF_STREAM_OUTPUT_AUTO_GAIN}.label": "Enable output unity auto-gain",
    f"core.streams.config_entries.{CONF_STREAM_OUTPUT_AUTO_GAIN}.description": (
        "Automatically matches processed output loudness back to the incoming input loudness (useful for A/B loudness matching)."
    ),
    # Preset actions
    f"core.streams.config_entries.{CONF_STREAM_PRESET_NAME}.label": "Preset name",
    f"core.streams.config_entries.{CONF_STREAM_PRESET_NAME}.description": (
        "Name for saving your active settings (enter a name to save 'Current' permanently, or "
        "leave blank to update the selected named preset)."
    ),
    f"core.streams.config_entries.{ACTION_SAVE_PRESET}.label": "Save current settings as preset",
    f"core.streams.config_entries.{ACTION_SAVE_PRESET}.description": (
        "Saves the active sliders into /data/stream_dsp_presets/. Click Save at the bottom first "
        "if you have unsaved slider edits."
    ),
    f"core.streams.config_entries.{ACTION_DELETE_PRESET}.label": "Delete selected preset",
    f"core.streams.config_entries.{ACTION_DELETE_PRESET}.description": (
        "Deletes the selected preset file from /data/stream_dsp_presets/ (protects the default "
        "Studio Punch preset and Current)."
    ),
    f"core.streams.config_entries.{CONF_STREAM_PRESET_DATA}.label": "Preset data (JSON)",
    f"core.streams.config_entries.{CONF_STREAM_PRESET_DATA}.description": (
        "Click Export to populate shareable JSON text for your active settings, or paste JSON text "
        "(including CixPack Stream Processor Copy JSON) and click Import."
    ),
    f"core.streams.config_entries.{ACTION_EXPORT_PRESET}.label": "Export current settings to JSON",
    f"core.streams.config_entries.{ACTION_EXPORT_PRESET}.description": (
        "Populates the Preset data field above with compact JSON text for your active settings."
    ),
    f"core.streams.config_entries.{ACTION_IMPORT_PRESET}.label": "Import preset from Preset data",
    f"core.streams.config_entries.{ACTION_IMPORT_PRESET}.description": (
        "Reads JSON text from Preset data, saves it to /data/stream_dsp_presets/, and loads it into the sliders."
    ),
}

for _zkey, (_zlabel, _zdesc) in zip(CONF_STREAM_STEREO_ZONE_KEYS, _STEREO_ZONE_UI_META):
    TRANSLATION_ENTRIES[f"core.streams.config_entries.{_zkey}.label"] = _zlabel
    TRANSLATION_ENTRIES[f"core.streams.config_entries.{_zkey}.description"] = _zdesc

for _xkey, (_xlabel, _xdesc) in zip(CONF_STREAM_CROSSOVER_KEYS, _CROSSOVER_UI_META):
    TRANSLATION_ENTRIES[f"core.streams.config_entries.{_xkey}.label"] = _xlabel
    TRANSLATION_ENTRIES[f"core.streams.config_entries.{_xkey}.description"] = _xdesc

for _bkey, (_blabel, _bdesc) in zip(CONF_STREAM_BAND_TRIM_KEYS, _BAND_UI_META):
    TRANSLATION_ENTRIES[f"core.streams.config_entries.{_bkey}.label"] = _blabel
    TRANSLATION_ENTRIES[f"core.streams.config_entries.{_bkey}.description"] = _bdesc


def _get_raw(mass: Any, key: str, default: Any) -> Any:
    if mass is None or not hasattr(mass, "config"):
        return default
    val = mass.config.get_raw_core_config_value(CONF_STREAMS, key, default)
    return default if val is None else val


def _persist_values(mass: Any, values: dict[str, Any]) -> None:
    for key, val in values.items():
        mass.config.set_raw_core_config_value(CONF_STREAMS, key, val)
    if hasattr(mass.config, "save"):
        mass.config.save(immediate=True)
    bump_config_generation()


def _cfg_to_slider_values(cfg: StreamDspConfig) -> dict[str, Any]:
    out: dict[str, Any] = {
        CONF_STREAM_KEEP_NORM: bool(cfg.keep_volume_normalization),
        CONF_STREAM_AGC_ENABLED: bool(cfg.agc_enabled),
        CONF_STREAM_AGC_MAX_RANGE: int(round(cfg.agc_max_range_db)),
        CONF_STREAM_AGC_TARGET: round(float(cfg.agc_target_db), 1),
        CONF_STREAM_FINAL_DRIVE: round(float(cfg.final_drive_db), 1),
        CONF_STREAM_RANGE: int(round(cfg.range_pct)),
        CONF_STREAM_POWER: int(round(cfg.power_pct)),
        CONF_STREAM_SPEED: int(round(cfg.speed_pct)),
        CONF_STREAM_DEEP_BASS: round(float(cfg.deep_bass_db), 1),
        CONF_STREAM_MID_BASS: round(float(cfg.mid_bass_db), 1),
        CONF_STREAM_PRESENCE: round(float(cfg.presence_db), 1),
        CONF_STREAM_HIGHS: round(float(cfg.highs_db), 1),
        CONF_STREAM_LOW_END_ENABLED: bool(cfg.low_end_enabled),
        CONF_STREAM_CLARITY_ENABLED: bool(cfg.clarity_enabled),
        CONF_STREAM_MULTIBAND_ENABLED: bool(cfg.multiband_enabled),
        CONF_STREAM_DENSITY_ENABLED: bool(cfg.density_enabled),
        CONF_STREAM_PUNCH_ENABLED: bool(cfg.punch_enabled),
        CONF_STREAM_BASS_MONO: bool(cfg.bass_mono_enabled),
        CONF_STREAM_BASS_MONO_FREQ: int(round(cfg.bass_mono_freq_hz)),
        CONF_STREAM_STEREO_WIDTH_ENABLED: bool(cfg.stereo_width_enabled),
        CONF_STREAM_STEREO_WIDTH: int(round(cfg.stereo_width_pct)),
        CONF_STREAM_STEREO_PRESERVE_PAN: bool(cfg.stereo_preserve_pan_enabled),
        CONF_STREAM_CEILING: round(float(cfg.output_ceiling_dbtp), 1),
        CONF_STREAM_INPUT_GAIN: round(float(cfg.input_gain_db), 1),
        CONF_STREAM_TRANSIENT_RESTORE_ENABLED: bool(cfg.transient_restore_enabled),
        CONF_STREAM_TRANSIENT_RESTORE: int(round(cfg.transient_restore_pct)),
        CONF_STREAM_AGC_GATE_SLOW: int(round(cfg.agc_gate_slow_db)),
        CONF_STREAM_AGC_FREEZE: int(round(cfg.agc_freeze_db)),
        CONF_STREAM_AGC_PERSIST: int(round(cfg.agc_gate_persist_ms)),
        CONF_STREAM_AGC_SPEED: int(round(cfg.agc_speed_pct)),
        CONF_STREAM_AGC_SC_HPF: int(round(cfg.agc_sidechain_hpf_hz)),
        CONF_STREAM_AGC_BASS_COUPLING: int(round(cfg.agc_bass_coupling_pct)),
        CONF_STREAM_WB1_DENSITY: int(round(cfg.wb1_density_pct)),
        CONF_STREAM_BAND_COUPLING: int(round(cfg.band_coupling_pct)),
        CONF_STREAM_PROG_RELEASE: int(round(cfg.progressive_release_pct)),
        CONF_STREAM_GLUE_DENSITY: int(round(cfg.glue_density_pct)),
        CONF_STREAM_NG_DEPTH: int(round(cfg.noise_gate_depth_db)),
        CONF_STREAM_NG_THRESH: int(round(cfg.noise_gate_thresh_db)),
        CONF_STREAM_KICK_PUNCH: int(round(cfg.kick_punch_pct)),
        CONF_STREAM_BASS_IMPACT: int(round(cfg.bass_impact_pct)),
        CONF_STREAM_BASS_PUNCH: int(round(cfg.bass_punch_pct)),
        CONF_STREAM_BASS_SHAPE: int(round(cfg.bass_shape_pct)),
        CONF_STREAM_BASS_WARMTH: int(round(cfg.bass_warmth_pct)),
        CONF_STREAM_STEREO_MAX_BOOST: round(float(cfg.stereo_max_boost_db), 1),
        CONF_STREAM_STEREO_MAX_ATTEN: round(float(cfg.stereo_max_atten_db), 1),
        CONF_STREAM_PHASE_ROTATOR: bool(cfg.phase_rotator),
        CONF_STREAM_FINAL_LIMITER_ENABLED: bool(cfg.final_limiter_enabled),
        CONF_STREAM_DEHARSH_ENABLED: bool(cfg.deharsh_enabled),
        CONF_STREAM_HF_LIMIT: round(float(cfg.hf_limit_db), 1),
        CONF_STREAM_DEHARSH_SPEED: int(round(cfg.deharsh_speed_pct)),
        CONF_STREAM_BASS_CLIP: int(round(cfg.bass_clip_pct)),
        CONF_STREAM_CLIP_VS_LIMIT: int(round(cfg.clip_vs_limit_pct)),
        CONF_STREAM_CLIP_SOFTNESS: int(round(cfg.clipper_softness_pct)),
        CONF_STREAM_FINAL_TREBLE: round(float(cfg.final_treble_db), 1),
        CONF_STREAM_OUTPUT_GAIN: round(float(cfg.output_gain_db), 1),
        CONF_STREAM_OUTPUT_TARGET_LOCK: bool(cfg.output_target_lock_enabled),
        CONF_STREAM_OUTPUT_LUFS_TARGET: round(float(cfg.output_lufs_target_db), 1),
        CONF_STREAM_OUTPUT_AUTO_GAIN: bool(cfg.output_auto_gain_enabled),
    }
    for i, key in enumerate(CONF_STREAM_STEREO_ZONE_KEYS):
        out[key] = int(round(cfg.stereo_band_trim_pct[i]))
    for i, key in enumerate(CONF_STREAM_CROSSOVER_KEYS):
        out[key] = int(round(cfg.crossover_freqs_hz[i]))
    for i, key in enumerate(CONF_STREAM_BAND_TRIM_KEYS):
        out[key] = round(float(cfg.band_trim_db[i]), 1)
    return out


def build_player_stream_entry() -> Any:
    """Build the per-player Audio dropdown ConfigEntry (Use Global / Off / <Saved Preset>)."""
    from music_assistant_models.config_entries import ConfigEntry, ConfigValueOption
    from music_assistant_models.enums import ConfigEntryType

    options = [
        ConfigValueOption(value=PLAYER_MODE_GLOBAL),
        ConfigValueOption(value=PLAYER_MODE_OFF),
    ]
    for slug, title in list_presets():
        options.append(ConfigValueOption(value=slug, title=f"Preset: {title}"))

    return ConfigEntry(
        key=CONF_PLAYER_STREAM_MODE,
        type=ConfigEntryType.STRING,
        options=options,
        default_value=PLAYER_MODE_GLOBAL,
        category="audio",
        immediate_apply=True,
        requires_reload=False,
    )


def build_stream_dsp_entries(mass: Any = None) -> list[Any]:
    """Build native Music Assistant ConfigEntry items: simple macros exposed, deep controls in Advanced."""
    from music_assistant_models.config_entries import ConfigEntry, ConfigValueOption
    from music_assistant_models.enums import ConfigEntryType

    presets = list_presets()
    if (
        mass is not None
        and str(_get_raw(mass, CONF_STREAM_PRESET, DEFAULT_PRESET)).strip().lower() == PRESET_CURRENT
        and not any(slug == PRESET_CURRENT for slug, _ in presets)
    ):
        presets.append((PRESET_CURRENT, CURRENT_PRESET_TITLE))
        presets.sort(key=lambda item: (item[1].lower(), item[0]))

    preset_options = [ConfigValueOption(value=slug, title=title) for slug, title in presets]

    common_enabled = {
        "category": CATEGORY_STREAM_DSP,
        "depends_on": CONF_STREAM_ENABLED,
        "depends_on_value": True,
        "requires_reload": False,
    }
    common_agc = {
        "category": CATEGORY_STREAM_DSP,
        "depends_on": CONF_STREAM_AGC_ENABLED,
        "depends_on_value": True,
        "requires_reload": False,
    }
    common_transient = {
        "category": CATEGORY_STREAM_DSP,
        "depends_on": CONF_STREAM_TRANSIENT_RESTORE_ENABLED,
        "depends_on_value": True,
        "requires_reload": False,
    }
    common_punch = {
        "category": CATEGORY_STREAM_DSP,
        "depends_on": CONF_STREAM_PUNCH_ENABLED,
        "depends_on_value": True,
        "requires_reload": False,
    }
    common_bass_mono = {
        "category": CATEGORY_STREAM_DSP,
        "depends_on": CONF_STREAM_BASS_MONO,
        "depends_on_value": True,
        "requires_reload": False,
    }
    common_stereo = {
        "category": CATEGORY_STREAM_DSP,
        "depends_on": CONF_STREAM_STEREO_WIDTH_ENABLED,
        "depends_on_value": True,
        "requires_reload": False,
    }
    common_deharsh = {
        "category": CATEGORY_STREAM_DSP,
        "depends_on": CONF_STREAM_DEHARSH_ENABLED,
        "depends_on_value": True,
        "requires_reload": False,
    }
    common_target_lock = {
        "category": CATEGORY_STREAM_DSP,
        "depends_on": CONF_STREAM_OUTPUT_TARGET_LOCK,
        "depends_on_value": True,
        "requires_reload": False,
    }

    def _section_divider(div_key: str, *, advanced: bool = False) -> Any:
        return ConfigEntry(
            key=div_key,
            type=ConfigEntryType.DIVIDER,
            required=False,
            advanced=advanced,
            **common_enabled,
        )

    entries: list[Any] = [
        # --- Master & Input Conditioning ---
        ConfigEntry(
            key=CONF_STREAM_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=False,
            category=CATEGORY_STREAM_DSP,
            immediate_apply=True,
            requires_reload=False,
        ),
        ConfigEntry(
            key=CONF_STREAM_PRESET,
            type=ConfigEntryType.STRING,
            options=preset_options,
            default_value=DEFAULT_PRESET,
            immediate_apply=True,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=ACTION_LOAD_PRESET,
            type=ConfigEntryType.ACTION,
            action=ACTION_LOAD_PRESET,
            immediate_apply=True,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_KEEP_NORM,
            type=ConfigEntryType.BOOLEAN,
            default_value=True,
            immediate_apply=True,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_INPUT_GAIN,
            type=ConfigEntryType.FLOAT,
            range=(-12.0, 12.0),
            default_value=_DEFAULT_CFG.input_gain_db,
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_TRANSIENT_RESTORE_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.transient_restore_enabled,
            immediate_apply=True,
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_TRANSIENT_RESTORE,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.transient_restore_pct)),
            advanced=True,
            **common_transient,
        ),
        ConfigEntry(
            key=CONF_STREAM_PHASE_ROTATOR,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.phase_rotator,
            advanced=True,
            **common_enabled,
        ),
        # --- Section 1: Wideband AGC & Dual-Threshold Gating ---
        _section_divider(DIV_AGC, advanced=False),
        ConfigEntry(
            key=CONF_STREAM_AGC_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=True,
            immediate_apply=True,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_AGC_MAX_RANGE,
            type=ConfigEntryType.INTEGER,
            range=(0, 24),
            default_value=int(round(_DEFAULT_CFG.agc_max_range_db)),
            advanced=False,
            **common_agc,
        ),
        ConfigEntry(
            key=CONF_STREAM_AGC_TARGET,
            type=ConfigEntryType.FLOAT,
            range=(-26.0, -8.0),
            default_value=_DEFAULT_CFG.agc_target_db,
            advanced=True,
            **common_agc,
        ),
        ConfigEntry(
            key=CONF_STREAM_AGC_GATE_SLOW,
            type=ConfigEntryType.INTEGER,
            range=(-50, -15),
            default_value=int(round(_DEFAULT_CFG.agc_gate_slow_db)),
            advanced=True,
            **common_agc,
        ),
        ConfigEntry(
            key=CONF_STREAM_AGC_FREEZE,
            type=ConfigEntryType.INTEGER,
            range=(-60, -25),
            default_value=int(round(_DEFAULT_CFG.agc_freeze_db)),
            advanced=True,
            **common_agc,
        ),
        ConfigEntry(
            key=CONF_STREAM_AGC_PERSIST,
            type=ConfigEntryType.INTEGER,
            range=(50, 1500),
            default_value=int(round(_DEFAULT_CFG.agc_gate_persist_ms)),
            advanced=True,
            **common_agc,
        ),
        ConfigEntry(
            key=CONF_STREAM_AGC_SPEED,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.agc_speed_pct)),
            advanced=True,
            **common_agc,
        ),
        ConfigEntry(
            key=CONF_STREAM_AGC_SC_HPF,
            type=ConfigEntryType.INTEGER,
            range=(20, 300),
            default_value=int(round(_DEFAULT_CFG.agc_sidechain_hpf_hz)),
            advanced=True,
            **common_agc,
        ),
        ConfigEntry(
            key=CONF_STREAM_AGC_BASS_COUPLING,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.agc_bass_coupling_pct)),
            advanced=True,
            **common_agc,
        ),
        # --- Section 2: Tone & Bass Sculpting ---
        _section_divider(DIV_TONE, advanced=False),
        ConfigEntry(
            key=CONF_STREAM_DEEP_BASS,
            type=ConfigEntryType.FLOAT,
            range=(-6.0, 9.0),
            default_value=_DEFAULT_CFG.deep_bass_db,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_MID_BASS,
            type=ConfigEntryType.FLOAT,
            range=(-6.0, 9.0),
            default_value=_DEFAULT_CFG.mid_bass_db,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_PRESENCE,
            type=ConfigEntryType.FLOAT,
            range=(-6.0, 6.0),
            default_value=_DEFAULT_CFG.presence_db,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_HIGHS,
            type=ConfigEntryType.FLOAT,
            range=(-6.0, 6.0),
            default_value=_DEFAULT_CFG.highs_db,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_LOW_END_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.low_end_enabled,
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_CLARITY_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.clarity_enabled,
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_PUNCH_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.punch_enabled,
            immediate_apply=True,
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_BASS_IMPACT,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.bass_impact_pct)),
            advanced=True,
            **common_punch,
        ),
        ConfigEntry(
            key=CONF_STREAM_BASS_PUNCH,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.bass_punch_pct)),
            advanced=True,
            **common_punch,
        ),
        ConfigEntry(
            key=CONF_STREAM_KICK_PUNCH,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.kick_punch_pct)),
            advanced=True,
            **common_punch,
        ),
        ConfigEntry(
            key=CONF_STREAM_BASS_SHAPE,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.bass_shape_pct)),
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_BASS_WARMTH,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.bass_warmth_pct)),
            advanced=True,
            **common_enabled,
        ),
        # --- Section 3: 7-Band Multiband Dynamics & Glue ---
        _section_divider(DIV_DYNAMICS, advanced=False),
        ConfigEntry(
            key=CONF_STREAM_RANGE,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.range_pct)),
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_POWER,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.power_pct)),
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_SPEED,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.speed_pct)),
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_MULTIBAND_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.multiband_enabled,
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_DENSITY_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.density_enabled,
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_WB1_DENSITY,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.wb1_density_pct)),
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_BAND_COUPLING,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.band_coupling_pct)),
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_PROG_RELEASE,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.progressive_release_pct)),
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_GLUE_DENSITY,
            type=ConfigEntryType.INTEGER,
            range=(0, 100),
            default_value=int(round(_DEFAULT_CFG.glue_density_pct)),
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_NG_DEPTH,
            type=ConfigEntryType.INTEGER,
            range=(0, 24),
            default_value=int(round(_DEFAULT_CFG.noise_gate_depth_db)),
            advanced=True,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_NG_THRESH,
            type=ConfigEntryType.INTEGER,
            range=(-90, -45),
            default_value=int(round(_DEFAULT_CFG.noise_gate_thresh_db)),
            advanced=True,
            **common_enabled,
        ),
        # --- Section 4: Stereo Imaging & Mono Bass ---
        _section_divider(DIV_STEREO, advanced=False),
        ConfigEntry(
            key=CONF_STREAM_BASS_MONO,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.bass_mono_enabled,
            immediate_apply=True,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_BASS_MONO_FREQ,
            type=ConfigEntryType.INTEGER,
            range=(40, 300),
            default_value=int(round(_DEFAULT_CFG.bass_mono_freq_hz)),
            advanced=False,
            **common_bass_mono,
        ),
        ConfigEntry(
            key=CONF_STREAM_STEREO_WIDTH_ENABLED,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.stereo_width_enabled,
            immediate_apply=True,
            advanced=False,
            **common_enabled,
        ),
        ConfigEntry(
            key=CONF_STREAM_STEREO_WIDTH,
            type=ConfigEntryType.INTEGER,
            range=(0, 200),
            default_value=int(round(_DEFAULT_CFG.stereo_width_pct)),
            advanced=False,
            **common_stereo,
        ),
        ConfigEntry(
            key=CONF_STREAM_STEREO_PRESERVE_PAN,
            type=ConfigEntryType.BOOLEAN,
            default_value=_DEFAULT_CFG.stereo_preserve_pan_enabled,
            advanced=True,
            **common_stereo,
        ),
    ]

    for i, key in enumerate(CONF_STREAM_STEREO_ZONE_KEYS):
        entries.append(
            ConfigEntry(
                key=key,
                type=ConfigEntryType.INTEGER,
                range=(-50, 50),
                default_value=int(round(_DEFAULT_CFG.stereo_band_trim_pct[i])),
                advanced=True,
                **common_stereo,
            )
        )

    entries.extend(
        [
            ConfigEntry(
                key=CONF_STREAM_STEREO_MAX_BOOST,
                type=ConfigEntryType.FLOAT,
                range=(0.0, 12.0),
                default_value=_DEFAULT_CFG.stereo_max_boost_db,
                advanced=True,
                **common_stereo,
            ),
            ConfigEntry(
                key=CONF_STREAM_STEREO_MAX_ATTEN,
                type=ConfigEntryType.FLOAT,
                range=(0.0, 12.0),
                default_value=_DEFAULT_CFG.stereo_max_atten_db,
                advanced=True,
                **common_stereo,
            ),
            # --- Section 5: Final Drive, Output & Ceiling ---
            _section_divider(DIV_CLIPPERS, advanced=False),
            ConfigEntry(
                key=CONF_STREAM_FINAL_DRIVE,
                type=ConfigEntryType.FLOAT,
                range=(-6.0, 6.0),
                default_value=_DEFAULT_CFG.final_drive_db,
                advanced=False,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_CEILING,
                type=ConfigEntryType.FLOAT,
                range=(-6.0, -0.1),
                default_value=_DEFAULT_CFG.output_ceiling_dbtp,
                advanced=False,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_FINAL_LIMITER_ENABLED,
                type=ConfigEntryType.BOOLEAN,
                default_value=_DEFAULT_CFG.final_limiter_enabled,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_DEHARSH_ENABLED,
                type=ConfigEntryType.BOOLEAN,
                default_value=_DEFAULT_CFG.deharsh_enabled,
                immediate_apply=True,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_HF_LIMIT,
                type=ConfigEntryType.FLOAT,
                range=(0.0, 12.0),
                default_value=_DEFAULT_CFG.hf_limit_db,
                advanced=True,
                **common_deharsh,
            ),
            ConfigEntry(
                key=CONF_STREAM_DEHARSH_SPEED,
                type=ConfigEntryType.INTEGER,
                range=(0, 100),
                default_value=int(round(_DEFAULT_CFG.deharsh_speed_pct)),
                advanced=True,
                **common_deharsh,
            ),
            ConfigEntry(
                key=CONF_STREAM_BASS_CLIP,
                type=ConfigEntryType.INTEGER,
                range=(0, 100),
                default_value=int(round(_DEFAULT_CFG.bass_clip_pct)),
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_CLIP_VS_LIMIT,
                type=ConfigEntryType.INTEGER,
                range=(0, 100),
                default_value=int(round(_DEFAULT_CFG.clip_vs_limit_pct)),
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_CLIP_SOFTNESS,
                type=ConfigEntryType.INTEGER,
                range=(0, 100),
                default_value=int(round(_DEFAULT_CFG.clipper_softness_pct)),
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_FINAL_TREBLE,
                type=ConfigEntryType.FLOAT,
                range=(-6.0, 6.0),
                default_value=_DEFAULT_CFG.final_treble_db,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_OUTPUT_GAIN,
                type=ConfigEntryType.FLOAT,
                range=(-12.0, 12.0),
                default_value=_DEFAULT_CFG.output_gain_db,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_OUTPUT_TARGET_LOCK,
                type=ConfigEntryType.BOOLEAN,
                default_value=_DEFAULT_CFG.output_target_lock_enabled,
                immediate_apply=True,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_OUTPUT_LUFS_TARGET,
                type=ConfigEntryType.FLOAT,
                range=(-24.0, -6.0),
                default_value=_DEFAULT_CFG.output_lufs_target_db,
                advanced=True,
                **common_target_lock,
            ),
            ConfigEntry(
                key=CONF_STREAM_OUTPUT_AUTO_GAIN,
                type=ConfigEntryType.BOOLEAN,
                default_value=_DEFAULT_CFG.output_auto_gain_enabled,
                advanced=True,
                **common_enabled,
            ),
            # --- Section 6: 7-Band Crossover Frequencies (Advanced) ---
            _section_divider(DIV_CROSSOVERS, advanced=True),
        ]
    )

    for i, key in enumerate(CONF_STREAM_CROSSOVER_KEYS):
        entries.append(
            ConfigEntry(
                key=key,
                type=ConfigEntryType.INTEGER,
                range=(int(CROSSOVER_MIN_HZ[i]), int(CROSSOVER_MAX_HZ[i])),
                default_value=int(round(_DEFAULT_CFG.crossover_freqs_hz[i])),
                advanced=True,
                **common_enabled,
            )
        )

    # --- Section 7: 7-Band Spectral Output Trims (+/- 12 dB, Advanced) ---
    entries.append(_section_divider(DIV_BANDS, advanced=True))
    for i, key in enumerate(CONF_STREAM_BAND_TRIM_KEYS):
        entries.append(
            ConfigEntry(
                key=key,
                type=ConfigEntryType.FLOAT,
                range=(-12.0, 12.0),
                default_value=_DEFAULT_CFG.band_trim_db[i],
                advanced=True,
                **common_enabled,
            )
        )

    # --- Section 8: Preset Library & JSON Import / Export (Advanced) ---
    entries.extend(
        [
            _section_divider(DIV_PRESETS, advanced=True),
            ConfigEntry(
                key=CONF_STREAM_PRESET_NAME,
                type=ConfigEntryType.STRING,
                default_value="",
                required=False,
                immediate_apply=True,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=ACTION_SAVE_PRESET,
                type=ConfigEntryType.ACTION,
                action=ACTION_SAVE_PRESET,
                immediate_apply=True,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=ACTION_DELETE_PRESET,
                type=ConfigEntryType.ACTION,
                action=ACTION_DELETE_PRESET,
                immediate_apply=True,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=CONF_STREAM_PRESET_DATA,
                type=ConfigEntryType.STRING,
                default_value="",
                required=False,
                immediate_apply=True,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=ACTION_EXPORT_PRESET,
                type=ConfigEntryType.ACTION,
                action=ACTION_EXPORT_PRESET,
                advanced=True,
                **common_enabled,
            ),
            ConfigEntry(
                key=ACTION_IMPORT_PRESET,
                type=ConfigEntryType.ACTION,
                action=ACTION_IMPORT_PRESET,
                immediate_apply=True,
                advanced=True,
                **common_enabled,
            ),
        ]
    )
    return entries


def global_config_from_mass(mass: Any) -> StreamDspConfig:
    """Build the global StreamDspConfig from the live Stream Server sliders."""
    enabled = bool(_get_raw(mass, CONF_STREAM_ENABLED, False))
    preset = str(_get_raw(mass, CONF_STREAM_PRESET, DEFAULT_PRESET)).strip().lower() or DEFAULT_PRESET

    # Inherit deep per-band expert arrays (band_attack_scale, etc.) from the selected JSON preset if present
    base_preset_cfg = load_preset_by_slug(preset) or _DEFAULT_CFG

    trims = [
        float(_get_raw(mass, key, _DEFAULT_CFG.band_trim_db[i]))
        for i, key in enumerate(CONF_STREAM_BAND_TRIM_KEYS)
    ]
    stereo_trims = [
        float(_get_raw(mass, key, _DEFAULT_CFG.stereo_band_trim_pct[i]))
        for i, key in enumerate(CONF_STREAM_STEREO_ZONE_KEYS)
    ]
    crossovers = sanitize_crossovers(
        [
            float(_get_raw(mass, key, _DEFAULT_CFG.crossover_freqs_hz[i]))
            for i, key in enumerate(CONF_STREAM_CROSSOVER_KEYS)
        ]
    )

    return StreamDspConfig(
        enabled=enabled,
        preset=preset,
        keep_volume_normalization=bool(_get_raw(mass, CONF_STREAM_KEEP_NORM, True)),
        agc_enabled=bool(_get_raw(mass, CONF_STREAM_AGC_ENABLED, True)),
        bass_mono_enabled=bool(_get_raw(mass, CONF_STREAM_BASS_MONO, _DEFAULT_CFG.bass_mono_enabled)),
        stereo_width_enabled=bool(
            _get_raw(mass, CONF_STREAM_STEREO_WIDTH_ENABLED, _DEFAULT_CFG.stereo_width_enabled)
        ),
        stereo_preserve_pan_enabled=bool(
            _get_raw(mass, CONF_STREAM_STEREO_PRESERVE_PAN, _DEFAULT_CFG.stereo_preserve_pan_enabled)
        ),
        phase_rotator=bool(_get_raw(mass, CONF_STREAM_PHASE_ROTATOR, _DEFAULT_CFG.phase_rotator)),
        input_gain_db=float(_get_raw(mass, CONF_STREAM_INPUT_GAIN, _DEFAULT_CFG.input_gain_db)),
        transient_restore_enabled=bool(
            _get_raw(mass, CONF_STREAM_TRANSIENT_RESTORE_ENABLED, _DEFAULT_CFG.transient_restore_enabled)
        ),
        transient_restore_pct=float(
            _get_raw(mass, CONF_STREAM_TRANSIENT_RESTORE, _DEFAULT_CFG.transient_restore_pct)
        ),
        final_drive_db=float(_get_raw(mass, CONF_STREAM_FINAL_DRIVE, _DEFAULT_CFG.final_drive_db)),
        range_pct=float(_get_raw(mass, CONF_STREAM_RANGE, _DEFAULT_CFG.range_pct)),
        power_pct=float(_get_raw(mass, CONF_STREAM_POWER, _DEFAULT_CFG.power_pct)),
        speed_pct=float(_get_raw(mass, CONF_STREAM_SPEED, _DEFAULT_CFG.speed_pct)),
        deep_bass_db=float(_get_raw(mass, CONF_STREAM_DEEP_BASS, _DEFAULT_CFG.deep_bass_db)),
        mid_bass_db=float(_get_raw(mass, CONF_STREAM_MID_BASS, _DEFAULT_CFG.mid_bass_db)),
        presence_db=float(_get_raw(mass, CONF_STREAM_PRESENCE, _DEFAULT_CFG.presence_db)),
        highs_db=float(_get_raw(mass, CONF_STREAM_HIGHS, _DEFAULT_CFG.highs_db)),
        low_end_enabled=bool(_get_raw(mass, CONF_STREAM_LOW_END_ENABLED, _DEFAULT_CFG.low_end_enabled)),
        clarity_enabled=bool(_get_raw(mass, CONF_STREAM_CLARITY_ENABLED, _DEFAULT_CFG.clarity_enabled)),
        multiband_enabled=bool(
            _get_raw(mass, CONF_STREAM_MULTIBAND_ENABLED, _DEFAULT_CFG.multiband_enabled)
        ),
        density_enabled=bool(_get_raw(mass, CONF_STREAM_DENSITY_ENABLED, _DEFAULT_CFG.density_enabled)),
        punch_enabled=bool(_get_raw(mass, CONF_STREAM_PUNCH_ENABLED, _DEFAULT_CFG.punch_enabled)),
        bass_shape_pct=float(_get_raw(mass, CONF_STREAM_BASS_SHAPE, _DEFAULT_CFG.bass_shape_pct)),
        bass_mono_freq_hz=float(_get_raw(mass, CONF_STREAM_BASS_MONO_FREQ, _DEFAULT_CFG.bass_mono_freq_hz)),
        stereo_width_pct=float(_get_raw(mass, CONF_STREAM_STEREO_WIDTH, _DEFAULT_CFG.stereo_width_pct)),
        output_ceiling_dbtp=float(_get_raw(mass, CONF_STREAM_CEILING, _DEFAULT_CFG.output_ceiling_dbtp)),
        agc_target_db=float(_get_raw(mass, CONF_STREAM_AGC_TARGET, _DEFAULT_CFG.agc_target_db)),
        agc_gate_slow_db=float(_get_raw(mass, CONF_STREAM_AGC_GATE_SLOW, _DEFAULT_CFG.agc_gate_slow_db)),
        agc_freeze_db=float(_get_raw(mass, CONF_STREAM_AGC_FREEZE, _DEFAULT_CFG.agc_freeze_db)),
        agc_gate_persist_ms=float(_get_raw(mass, CONF_STREAM_AGC_PERSIST, _DEFAULT_CFG.agc_gate_persist_ms)),
        agc_max_range_db=float(_get_raw(mass, CONF_STREAM_AGC_MAX_RANGE, _DEFAULT_CFG.agc_max_range_db)),
        agc_speed_pct=float(_get_raw(mass, CONF_STREAM_AGC_SPEED, _DEFAULT_CFG.agc_speed_pct)),
        agc_sidechain_hpf_hz=float(_get_raw(mass, CONF_STREAM_AGC_SC_HPF, _DEFAULT_CFG.agc_sidechain_hpf_hz)),
        agc_bass_coupling_pct=float(
            _get_raw(mass, CONF_STREAM_AGC_BASS_COUPLING, _DEFAULT_CFG.agc_bass_coupling_pct)
        ),
        wb1_density_pct=float(_get_raw(mass, CONF_STREAM_WB1_DENSITY, _DEFAULT_CFG.wb1_density_pct)),
        band_coupling_pct=float(_get_raw(mass, CONF_STREAM_BAND_COUPLING, _DEFAULT_CFG.band_coupling_pct)),
        progressive_release_pct=float(_get_raw(mass, CONF_STREAM_PROG_RELEASE, _DEFAULT_CFG.progressive_release_pct)),
        glue_density_pct=float(_get_raw(mass, CONF_STREAM_GLUE_DENSITY, _DEFAULT_CFG.glue_density_pct)),
        noise_gate_depth_db=float(_get_raw(mass, CONF_STREAM_NG_DEPTH, _DEFAULT_CFG.noise_gate_depth_db)),
        noise_gate_thresh_db=float(_get_raw(mass, CONF_STREAM_NG_THRESH, _DEFAULT_CFG.noise_gate_thresh_db)),
        kick_punch_pct=float(_get_raw(mass, CONF_STREAM_KICK_PUNCH, _DEFAULT_CFG.kick_punch_pct)),
        bass_impact_pct=float(_get_raw(mass, CONF_STREAM_BASS_IMPACT, _DEFAULT_CFG.bass_impact_pct)),
        bass_punch_pct=float(_get_raw(mass, CONF_STREAM_BASS_PUNCH, _DEFAULT_CFG.bass_punch_pct)),
        bass_warmth_pct=float(_get_raw(mass, CONF_STREAM_BASS_WARMTH, _DEFAULT_CFG.bass_warmth_pct)),
        stereo_band_trim_pct=stereo_trims,
        stereo_max_boost_db=float(_get_raw(mass, CONF_STREAM_STEREO_MAX_BOOST, _DEFAULT_CFG.stereo_max_boost_db)),
        stereo_max_atten_db=float(_get_raw(mass, CONF_STREAM_STEREO_MAX_ATTEN, _DEFAULT_CFG.stereo_max_atten_db)),
        final_limiter_enabled=bool(
            _get_raw(mass, CONF_STREAM_FINAL_LIMITER_ENABLED, _DEFAULT_CFG.final_limiter_enabled)
        ),
        deharsh_enabled=bool(_get_raw(mass, CONF_STREAM_DEHARSH_ENABLED, _DEFAULT_CFG.deharsh_enabled)),
        hf_limit_db=float(_get_raw(mass, CONF_STREAM_HF_LIMIT, _DEFAULT_CFG.hf_limit_db)),
        deharsh_speed_pct=float(_get_raw(mass, CONF_STREAM_DEHARSH_SPEED, _DEFAULT_CFG.deharsh_speed_pct)),
        bass_clip_pct=float(_get_raw(mass, CONF_STREAM_BASS_CLIP, _DEFAULT_CFG.bass_clip_pct)),
        clip_vs_limit_pct=float(_get_raw(mass, CONF_STREAM_CLIP_VS_LIMIT, _DEFAULT_CFG.clip_vs_limit_pct)),
        clipper_softness_pct=float(_get_raw(mass, CONF_STREAM_CLIP_SOFTNESS, _DEFAULT_CFG.clipper_softness_pct)),
        final_treble_db=float(_get_raw(mass, CONF_STREAM_FINAL_TREBLE, _DEFAULT_CFG.final_treble_db)),
        output_gain_db=float(_get_raw(mass, CONF_STREAM_OUTPUT_GAIN, _DEFAULT_CFG.output_gain_db)),
        output_target_lock_enabled=bool(
            _get_raw(mass, CONF_STREAM_OUTPUT_TARGET_LOCK, _DEFAULT_CFG.output_target_lock_enabled)
        ),
        output_lufs_target_db=float(
            _get_raw(mass, CONF_STREAM_OUTPUT_LUFS_TARGET, _DEFAULT_CFG.output_lufs_target_db)
        ),
        output_auto_gain_enabled=bool(
            _get_raw(mass, CONF_STREAM_OUTPUT_AUTO_GAIN, _DEFAULT_CFG.output_auto_gain_enabled)
        ),
        crossover_freqs_hz=crossovers,
        band_trim_db=trims,
        band_attack_scale=list(base_preset_cfg.band_attack_scale),
        band_release_scale=list(base_preset_cfg.band_release_scale),
        band_thresh_offset_db=list(base_preset_cfg.band_thresh_offset_db),
        band_lim_offset_db=list(base_preset_cfg.band_lim_offset_db),
    )


def _resolve_player_mode(mass: Any, player_id: str | None) -> str:
    if mass is None or not player_id or not hasattr(mass, "config"):
        return PLAYER_MODE_GLOBAL

    candidate_ids = [player_id]
    if hasattr(mass, "players"):
        player = mass.players.get_player(player_id)
        if player is not None:
            parent_id = getattr(player, "protocol_parent_id", None)
            if parent_id and parent_id not in candidate_ids:
                candidate_ids.insert(0, parent_id)

    for pid in candidate_ids:
        val = None
        if hasattr(mass.config, "get_raw_player_config_value"):
            val = mass.config.get_raw_player_config_value(pid, CONF_PLAYER_STREAM_MODE, None)
        if val is not None and str(val).strip():
            mode = str(val).strip().lower()
            if mode != PLAYER_MODE_GLOBAL:
                return mode
    return PLAYER_MODE_GLOBAL


def is_player_stream_enabled_fast(mass: Any, player_id: str | None = None) -> bool:
    """Fast 2-lookup check for whether stream DSP is enabled for a player (avoids config rebuild)."""
    if mass is None or not hasattr(mass, "config"):
        return False
    mode = _resolve_player_mode(mass, player_id)
    if mode == PLAYER_MODE_OFF:
        return False
    if mode == PLAYER_MODE_GLOBAL:
        return bool(_get_raw(mass, CONF_STREAM_ENABLED, False))
    if load_preset_by_slug(mode) is not None:
        return True
    return bool(_get_raw(mass, CONF_STREAM_ENABLED, False))


def resolve_player_stream_config(
    mass: Any, player_id: str | None = None
) -> StreamDspConfig:
    global_cfg = global_config_from_mass(mass)
    mode = _resolve_player_mode(mass, player_id)
    if mode == PLAYER_MODE_OFF:
        global_cfg.enabled = False
        return global_cfg
    if mode == PLAYER_MODE_GLOBAL:
        return global_cfg

    loaded = load_preset_by_slug(mode)
    if loaded is None:
        return global_cfg
    loaded.enabled = True
    loaded.keep_volume_normalization = global_cfg.keep_volume_normalization
    loaded.agc_enabled = global_cfg.agc_enabled
    loaded.agc_max_range_db = global_cfg.agc_max_range_db
    return loaded


def is_stream_dsp_active_for_players(mass: Any, players: Any) -> bool:
    if mass is None:
        return False
    player_list = list(players) if players is not None else []
    if not player_list:
        return global_config_from_mass(mass).enabled
    for player in player_list:
        pid = getattr(player, "player_id", None) if not isinstance(player, str) else player
        if resolve_player_stream_config(mass, pid).enabled:
            return True
    return False


def should_bypass_volume_normalization(mass: Any, player_or_queue_id: str | None) -> bool:
    if mass is None:
        return False
    cfg = resolve_player_stream_config(mass, player_or_queue_id)
    return bool(cfg.enabled and not cfg.keep_volume_normalization)


def on_stream_dsp_config_updated(mass: Any, changed_keys: set[str]) -> str | None:
    sliders_changed = any(f"values/{k}" in changed_keys for k in SLIDER_KEYS)
    preset_changed = f"values/{CONF_STREAM_PRESET}" in changed_keys
    any_stream = any(key.startswith("values/stream_dsp_") for key in changed_keys)

    if sliders_changed:
        cfg = global_config_from_mass(mass)
        cfg.preset = PRESET_CURRENT
        save_current_preset(cfg)
        _persist_values(mass, {CONF_STREAM_PRESET: PRESET_CURRENT})
        return PRESET_CURRENT

    if preset_changed:
        selected = str(_get_raw(mass, CONF_STREAM_PRESET, DEFAULT_PRESET)).strip().lower()
        loaded = load_preset_by_slug(selected)
        if loaded is None:
            bump_config_generation()
            return None
        vals = _cfg_to_slider_values(loaded)
        vals.pop(CONF_STREAM_KEEP_NORM, None)
        vals.pop(CONF_STREAM_AGC_ENABLED, None)
        vals.pop(CONF_STREAM_AGC_MAX_RANGE, None)
        _persist_values(mass, vals)
        return selected

    if any_stream:
        bump_config_generation()
        if f"values/{CONF_STREAM_ENABLED}" in changed_keys:
            state = "ENABLED" if bool(_get_raw(mass, CONF_STREAM_ENABLED, False)) else "DISABLED"
            LOGGER.info("Stream processor globally %s", state)
    return None


def _coerce_primitive(val: Any) -> Any:
    """Coerce StrEnum/Enum values to exact Python primitives for strict ConfigEntry serialization."""
    if isinstance(val, Enum):
        val = val.value
    if isinstance(val, str) and type(val) is not str:
        return str(val)
    if isinstance(val, list):
        return [_coerce_primitive(v) for v in val]
    return val


async def handle_stream_dsp_action(mass: Any, action: str) -> tuple[Any, ...]:
    """Execute Load / Save / Delete / Export / Import actions for StreamsController."""
    from copy import deepcopy

    try:
        from music_assistant_models.errors import InvalidDataError
    except ModuleNotFoundError:
        InvalidDataError = ValueError  # type: ignore[assignment,misc]

    if action == ACTION_LOAD_PRESET:
        selected = str(_get_raw(mass, CONF_STREAM_PRESET, DEFAULT_PRESET)).strip().lower()
        loaded = load_preset_by_slug(selected)
        if loaded is None:
            raise InvalidDataError(f"Stream preset '{selected}' not found.")
        slider_vals = _cfg_to_slider_values(loaded)
        slider_vals.pop(CONF_STREAM_KEEP_NORM, None)
        slider_vals.pop(CONF_STREAM_AGC_ENABLED, None)
        slider_vals.pop(CONF_STREAM_AGC_MAX_RANGE, None)
        updated_values: dict[str, Any] = {CONF_STREAM_PRESET: selected, **slider_vals}
        _persist_values(mass, updated_values)

    elif action == ACTION_SAVE_PRESET:
        cfg = global_config_from_mass(mass)
        selected = str(_get_raw(mass, CONF_STREAM_PRESET, DEFAULT_PRESET)).strip().lower()
        name_input = str(_get_raw(mass, CONF_STREAM_PRESET_NAME, "")).strip()
        if name_input:
            display_name = name_input
        elif selected in ("", "custom", PRESET_CURRENT):
            raise InvalidDataError(
                "Enter a Preset name above to save your Current tweaks as a named preset."
            )
        else:
            existing_titles = dict(list_presets())
            display_name = existing_titles.get(selected, selected.replace("_", " ").title())
        slug, _ = save_preset_file(cfg, display_name)
        exported = export_preset_json(cfg, display_name=display_name)
        slider_vals = _cfg_to_slider_values(cfg)
        updated_values = {
            CONF_STREAM_PRESET: slug,
            CONF_STREAM_PRESET_NAME: "",
            CONF_STREAM_PRESET_DATA: exported,
            **slider_vals,
        }
        _persist_values(mass, updated_values)

    elif action == ACTION_DELETE_PRESET:
        selected = str(_get_raw(mass, CONF_STREAM_PRESET, DEFAULT_PRESET)).strip().lower()
        try:
            delete_preset_file(selected)
        except Exception as err:
            raise InvalidDataError(str(err)) from err
        fallback_cfg = load_preset_by_slug(DEFAULT_PRESET) or StreamDspConfig.from_preset(
            DEFAULT_PRESET
        )
        slider_vals = _cfg_to_slider_values(fallback_cfg)
        slider_vals.pop(CONF_STREAM_KEEP_NORM, None)
        slider_vals.pop(CONF_STREAM_AGC_ENABLED, None)
        slider_vals.pop(CONF_STREAM_AGC_MAX_RANGE, None)
        updated_values = {
            CONF_STREAM_PRESET: DEFAULT_PRESET,
            CONF_STREAM_PRESET_NAME: "",
            CONF_STREAM_PRESET_DATA: "",
            **slider_vals,
        }
        _persist_values(mass, updated_values)

    elif action == ACTION_EXPORT_PRESET:
        cfg = global_config_from_mass(mass)
        selected = str(_get_raw(mass, CONF_STREAM_PRESET, DEFAULT_PRESET)).strip().lower()
        existing_titles = dict(list_presets())
        name_hint = (
            str(_get_raw(mass, CONF_STREAM_PRESET_NAME, "")).strip()
            or existing_titles.get(selected)
            or None
        )
        exported = export_preset_json(cfg, display_name=name_hint)
        updated_values = {CONF_STREAM_PRESET_DATA: exported}
        _persist_values(mass, updated_values)

    elif action == ACTION_IMPORT_PRESET:
        raw_text = str(_get_raw(mass, CONF_STREAM_PRESET_DATA, "")).strip()
        if not raw_text:
            raise InvalidDataError(
                "Paste a JSON preset into 'Preset data' before clicking Import."
            )
        name_override = str(_get_raw(mass, CONF_STREAM_PRESET_NAME, "")).strip()
        try:
            parsed_name, cfg = parse_preset_json(
                raw_text, fallback_name=name_override or "Imported Preset"
            )
        except Exception as err:
            raise InvalidDataError(f"Invalid preset JSON: {err}") from err
        final_name = name_override or parsed_name
        slug, _ = save_preset_file(cfg, final_name)
        exported = export_preset_json(cfg, display_name=final_name)
        slider_vals = _cfg_to_slider_values(cfg)
        slider_vals.pop(CONF_STREAM_KEEP_NORM, None)
        slider_vals.pop(CONF_STREAM_AGC_ENABLED, None)
        slider_vals.pop(CONF_STREAM_AGC_MAX_RANGE, None)
        updated_values = {
            CONF_STREAM_PRESET: slug,
            CONF_STREAM_PRESET_NAME: "",
            CONF_STREAM_PRESET_DATA: exported,
            **slider_vals,
        }
        _persist_values(mass, updated_values)

    else:
        raise InvalidDataError(f"Unknown stream DSP action: {action}")

    raw_entries = await mass.streams.get_config_entries()
    hydrated: list[Any] = []
    for raw_entry in raw_entries:
        entry = deepcopy(raw_entry)
        entry.default_value = _coerce_primitive(entry.default_value)
        if getattr(entry, "options", None):
            for opt in entry.options:
                opt.value = _coerce_primitive(opt.value)
        entry_type_val = getattr(getattr(entry, "type", None), "value", getattr(entry, "type", ""))
        if entry_type_val in ("divider", "label", "action"):
            entry.value = None
        elif entry.key in updated_values:
            entry.value = _coerce_primitive(updated_values[entry.key])
        else:
            stored = _get_raw(mass, entry.key, entry.default_value)
            entry.value = _coerce_primitive(stored)
        hydrated.append(entry)
    return tuple(hydrated)

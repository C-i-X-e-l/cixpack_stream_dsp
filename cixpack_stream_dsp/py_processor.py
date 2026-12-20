"""Complete 11-stage 7-band pure-Python/Numba Stream Music Processor.

Exact sample-accurate parity with Rust ``processor.rs`` and ``params.rs``:
1. Input trim + 25 Hz 2nd-order Butterworth subsonic HPF.
2. 4-stage allpass phase rotator (toggleable with 25 ms crossfade).
3. Phase-coherent LR4 Mono Bass (40-300 Hz).
4. Pre-AGC 3-band crest-aware Dynamic Transient Restorer.
5. Two-band dual-threshold gated Wideband AGC + perceptual sidechain + falling-program freeze.
6. 4-zone musical tone shaper + dynamic Bass Impact/Punch + Bass Harmonic Warmth.
7. WB1 pre-multiband progressive glue compressor.
8. Phase-aligned 7-band LR4 multiband engine (downward noise gate, progressive-release RMS
   compressor, kick punch, inter-band coupling, adaptive stereo imaging with pan preservation,
   per-band 2-pole RMS / peak limiters + HF De-Harsh).
9. WB2 post-multiband glue compressor.
10-11. 4-band priority-protected final peak stage + 5 ms 4x true-peak ceiling limiter +
   BS.1770-4 / EBU R128 loudness metering + Output Target Lock / Unity Auto-Gain.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import numpy.typing as npt

from ._jit import njit
from .config import (
    CROSSOVER_DEFAULT_HZ,
    CROSSOVER_MAX_HZ,
    CROSSOVER_MIN_HZ,
    CROSSOVER_MIN_RATIO,
    NUM_BANDS,
    NUM_CROSSOVERS,
    NUM_STEREO_ZONES,
    StreamDspConfig,
)
from .pcm import decode_pcm, encode_pcm
from .py_biquad import (
    biquad_bs1770_high_shelf,
    biquad_bs1770_rlb_hp_a,
    biquad_butterworth_hp,
    biquad_butterworth_lp,
    biquad_high_shelf,
    biquad_low_shelf,
    biquad_peaking_eq,
    crossover_3band_block,
    crossover_7band_block,
    flush_denormal,
    flush_state_array,
    hp2_coeffs,
    lr4_coeffs,
    make_lr4_coeffs_array,
    make_phase_rotator_coeffs,
    tick_biquad,
    tick_hp2,
    tick_lr4_lowpass,
    tick_lr4_split_lp_ap,
    tick_mono_bass,
    tick_phase_rotator,
    tick_rlb_hp2,
    tick_sidechain_weight,
)
from .py_limiter import (
    FC_LEN,
    FINAL_BLOCK_MAX,
    FS_CLIP_WIN,
    FS_LAST_GR_LIN,
    FS_LAST_TP_LIN,
    FinalStageState,
    compute_final_controls,
    final_stage_flush_denormals,
    final_stage_process_block,
    final_stage_update_treble_trim,
)

CTRL_DECIM = 4
NUM_STEREO_BANDS = 5

_LN10_OVER_20 = math.log(10.0) / 20.0
_LN10_OVER_10 = math.log(10.0) / 10.0

_BAND_BASE_TARGET_DB = np.array([-30.5, -26.0, -26.0, -25.5, -27.5, -32.0, -37.0], dtype=np.float64)
_BAND_BASE_ATTACK_S = np.array([0.032, 0.022, 0.015, 0.010, 0.007, 0.0045, 0.003], dtype=np.float64)
_BAND_BASE_RELEASE_S = np.array([0.340, 0.250, 0.190, 0.150, 0.120, 0.095, 0.080], dtype=np.float64)
_BAND_RMS_WINDOW_S = np.array([0.038, 0.026, 0.018, 0.013, 0.009, 0.007, 0.006], dtype=np.float64)
_BAND_NG_REL_DB = np.array([0.0, 2.0, 2.0, 2.0, 0.0, -2.0, -6.0], dtype=np.float64)
_BAND_PEAK_LIM_HEADROOM_DB = np.array([9.5, 9.5, 9.0, 9.0, 9.0, 9.5, 9.5], dtype=np.float64)
_LIM_CREST_K = np.array([2.0, 2.0, 2.4, 1.0, 1.0, 3.5, 3.5], dtype=np.float64)
_STEREO_BASE_TARGET_RATIO = np.array([0.42, 0.52, 0.62, 0.70, 0.78], dtype=np.float64)
_STEREO_BAND_TAU_S = np.array([0.220, 0.180, 0.150, 0.120, 0.100], dtype=np.float64)
_STEREO_ZONE_MAP = np.array([0, 1, 2, 3, 3], dtype=np.int64)

_XO_DEFAULT = np.array(CROSSOVER_DEFAULT_HZ, dtype=np.float32)
_XO_MIN = np.array(CROSSOVER_MIN_HZ, dtype=np.float32)
_XO_MAX = np.array(CROSSOVER_MAX_HZ, dtype=np.float32)

_LUFS_MINUS_38_PWR = 0.0001858232279629329
_LUFS_MINUS_42_PWR = 7.3977559507440745e-5
_LUFS_PLUS_12_PWR = 18.58232279629328
_REL_GATE_MINUS_4_5_DB_PWR = 0.35481338923357547
_TR_MED_MINUS_48_PWR = 1.5848931924611141e-5
_TR_SPIKE_HALF_DB_RATIO = 1.1220184543019633

_R128_HIST_BINS = 320
_R128_HIST_MIN_LUFS = -70.0
_R128_HIST_STEP_LU = 0.25
_R128_RING_BLOCKS = 30

# ============================================================================
# Flat Parameter Array Layouts (exact mirror of params.rs DspParams)
# ============================================================================
# Float32 params (PF_LEN = 87):
PF_INPUT_GAIN_DB = 0
PF_FINAL_DRIVE_DB = 1
PF_RANGE_PCT = 2
PF_POWER_PCT = 3
PF_SPEED_PCT = 4
PF_DEEP_BASS_DB = 5
PF_BASS_SHAPE_PCT = 6
PF_STEREO_WIDTH_PCT = 7
PF_BASS_MONO_FREQ_HZ = 8
PF_OUTPUT_CEILING_DBTP = 9
PF_AGC_FREEZE_DB = 10
PF_AGC_MAX_RANGE_DB = 11
PF_BAND_COUPLING_PCT = 12
PF_BASS_CLIP_PCT = 13
PF_CLIPPER_SOFTNESS_PCT = 14
PF_MID_BASS_DB = 15
PF_PRESENCE_DB = 16
PF_HIGHS_DB = 17
PF_AGC_GATE_SLOW_DB = 18
PF_AGC_GATE_PERSIST_MS = 19
PF_AGC_SPEED_PCT = 20
PF_AGC_SIDECHAIN_HPF_HZ = 21
PF_PROGRESSIVE_RELEASE_PCT = 22
PF_GLUE_DENSITY_PCT = 23
PF_NOISE_GATE_DEPTH_DB = 24
PF_KICK_PUNCH_PCT = 25
PF_BASS_WARMTH_PCT = 26
PF_HF_LIMIT_DB = 27
PF_CLIP_VS_LIMIT_PCT = 28
PF_STEREO_MAX_BOOST_DB = 29
PF_STEREO_MAX_ATTEN_DB = 30
PF_TRANSIENT_RESTORE_PCT = 31
PF_AGC_BASS_COUPLING_PCT = 32
PF_WB1_DENSITY_PCT = 33
PF_NOISE_GATE_THRESH_DB = 34
PF_FINAL_TREBLE_DB = 35
PF_BASS_IMPACT_PCT = 36
PF_BASS_PUNCH_PCT = 37
PF_DEHARSH_SPEED_PCT = 38
PF_OUTPUT_GAIN_DB = 39
PF_AGC_TARGET_DB = 40
PF_OUTPUT_LUFS_TARGET_DB = 41
PF_STEREO_TRIM_0 = 42  # 42..45 (4)
PF_XO_0 = 46  # 46..51 (6)
PF_BAND_TRIM_0 = 52  # 52..58 (7)
PF_BAND_ATT_0 = 59  # 59..65 (7)
PF_BAND_REL_0 = 66  # 66..72 (7)
PF_BAND_THRESH_0 = 73  # 73..79 (7)
PF_BAND_LIM_0 = 80  # 80..86 (7)
PF_LEN = 87

# Int64 toggle / mask params (PU_LEN = 18):
PU_ENABLED = 0
PU_PHASE_ROTATOR = 1
PU_AGC = 2
PU_BASS_MONO = 3
PU_STEREO_WIDTH = 4
PU_TRANSIENT_RESTORE = 5
PU_DEHARSH = 6
PU_OUTPUT_AUTO_GAIN = 7
PU_MULTIBAND = 8
PU_DENSITY = 9
PU_PUNCH = 10
PU_LOW_END = 11
PU_CLARITY = 12
PU_FINAL_LIMITER = 13
PU_BAND_MUTE_MASK = 14
PU_BAND_SOLO_MASK = 15
PU_OUTPUT_TARGET_LOCK = 16
PU_STEREO_PRESERVE_PAN = 17
PU_LEN = 18

# DerivedControls flat float64 scalars (DS_LEN = 53):
DS_IN_GAIN_LIN = 0
DS_OUT_GAIN_PRE_LIN = 1
DS_OUT_GAIN_POST_LIN = 2
DS_COUPLING_NORM = 3
DS_PROG_REL_NORM = 4
DS_NG_DEPTH_DB = 5
DS_NG_BASE_DB = 6
DS_BASS_WARMTH_NORM = 7
DS_BASS_IMPACT_NORM = 8
DS_BASS_PUNCH_NORM = 9
DS_TR_NORM = 10
DS_AGC_TARGET_DB = 11
DS_AGC_BASS_TARGET_DB = 12
DS_AGC_MAX_BOOST_DB = 13
DS_AGC_MAX_CUT_DB = 14
DS_AGC_STRENGTH = 15
DS_AGC_BASS_COUPLING = 16
DS_AGC_ATT_IN = 17
DS_AGC_ATT_OUT = 18
DS_AGC_REL_IN = 19
DS_AGC_REL_OUT = 20
DS_AGC_REL_SLOW_GATE = 21
DS_AGC_RELAX_C = 22
DS_AGC_PERSIST_TICKS = 23
DS_WB1_NORM = 24
DS_WB1_SLOPE = 25
DS_WB1_THRESH_DB = 26
DS_WB1_THRESH_PWR = 27
DS_WB1_MAX_CUT_DB = 28
DS_WB1_ATT_C = 29
DS_WB1_REL_C_BASE = 30
DS_WB1_REL_C_FAST = 31
DS_WB1_MAKEUP_LIN = 32
DS_MB_SLOPE = 33
DS_MB_UP_LIMIT = 34
DS_MB_MAX_CUT_DB = 35
DS_MB_UP_REL_C = 36
DS_MAKEUP_LIN = 37
DS_STEREO_ENABLED = 38
DS_STEREO_PRESERVE_PAN = 39
DS_STEREO_WIDTH_SCALE = 40
DS_STEREO_MIN_GAIN = 41
DS_STEREO_MAX_GAIN = 42
DS_DEHARSH_ENABLED = 43
DS_GLUE_NORM = 44
DS_GLUE_SLOPE = 45
DS_GLUE_THRESH_DB = 46
DS_GLUE_THRESH_PWR = 47
DS_GLUE_MAX_CUT_DB = 48
DS_GLUE_ATT_C = 49
DS_GLUE_REL_C_BASE = 50
DS_GLUE_REL_C_FAST = 51
DS_GLUE_MAKEUP_LIN = 52
DS_LEN = 53

# Derived per-band arrays: d_bands float64[7, 11]:
DB_ATT_C = 0
DB_REL_BASE = 1
DB_REL_FAST = 2
DB_TARGET_DB = 3
DB_LIM_THRESH_LIN = 4
DB_LIM_PWR_THRESH = 5
DB_LIM_DIV_SQRT_K = 6
DB_LIM_ATT_ALPHA = 7
DB_LIM_REL_ALPHA = 8
DB_POST_TRIM_LIN = 9
DB_AUDITION_TARGET = 10

# Processor scalar floats (PS_LEN):
PS_SAMPLE_RATE = 0
PS_BYPASS_MIX = 1
PS_PHASE_ROT_MIX = 2
PS_PARAM_SLEW_ALPHA = 3
PS_BLOCK_SLEW_A = 4
PS_BLOCK_SLEW_B = 5
PS_AUDIO_GAIN_SLEW_ALPHA = 6
PS_AUDITION_SLEW_ALPHA = 7
PS_CACHED_PRE_BOOST = 8
PS_CACHED_TOTAL_OUT_LIN = 9
PS_SMOOTH_IN_GAIN = 10
PS_SMOOTH_OUT_PRE = 11
PS_SMOOTH_OUT_POST = 12
PS_SMOOTH_MAKEUP = 13
PS_BASS_MONO_MIX = 14
PS_TR_PEAK_BOOST_DB = 15
PS_TR_METER_DECAY = 16
PS_AGC_RMS_SQ = 17
PS_AGC_RMS_ALPHA = 18
PS_AGC_FAST_SQ = 19
PS_AGC_FAST_ALPHA = 20
PS_AGC_MOM_SQ = 21
PS_AGC_MOM_ALPHA = 22
PS_AGC_SLOW3S_SQ = 23
PS_AGC_SLOW3S_ALPHA = 24
PS_LAST_AGC_MOM_DB = 25
PS_AGC_BYPASS_C = 26
PS_AGC_SLOPE_PREV_DB = 27
PS_AGC_SLOPE_DB_S = 28
PS_AGC_BASS_RMS_SQ = 29
PS_AGC_BASS_RMS_ALPHA = 30
PS_AGC_GAIN_DB = 31
PS_AGC_GAIN_LIN = 32
PS_AGC_BASS_GAIN_DB = 33
PS_AGC_BASS_GAIN_LIN = 34
PS_WB1_RMS_SQ = 35
PS_WB1_RMS_ALPHA = 36
PS_WB1_GAIN_DB = 37
PS_WB1_GAIN_LIN = 38
PS_LOW_BANDS_SIDE_GAIN = 39
PS_LOW_BANDS_SIDE_COEFF = 40
PS_GLUE_RMS_SQ = 41
PS_GLUE_RMS_ALPHA = 42
PS_GLUE_GAIN_DB = 43
PS_GLUE_GAIN_LIN = 44
PS_METER_IN_RMS_SQ = 45
PS_METER_OUT_RMS_SQ = 46
PS_METER_IN_PK_L = 47
PS_METER_IN_PK_R = 48
PS_METER_OUT_PK_L = 49
PS_METER_OUT_PK_R = 50
PS_METER_PK_DECAY = 51
PS_METER_ALPHA = 52
PS_PRE_TRIM_LUFS_PWR = 53
PS_LUFS_ALPHA = 54
PS_OUT_AG_IN_PWR = 55
PS_OUT_AG_WEIGHT = 56
PS_OUT_AG_PWR_COEFF = 57
PS_OUT_AUTO_GAIN_DB = 58
PS_OUT_AUTO_PRE_TGT = 59
PS_OUT_AUTO_POST_TGT = 60
PS_OUT_AUTO_PRE_LIN = 61
PS_OUT_AUTO_POST_LIN = 62
PS_OUT_AUTO_INT_K = 63
PS_OUT_AUTO_MAX_STEP = 64
PS_OUT_AUTO_SLEW_OFF = 65
PS_TL_GAIN_DB = 66
PS_TL_PRE_TGT = 67
PS_TL_POST_TGT = 68
PS_TL_PRE_LIN = 69
PS_TL_POST_LIN = 70
PS_TL_INT_K = 71
PS_TL_MAX_STEP = 72
PS_CORR_LL = 73
PS_CORR_RR = 74
PS_CORR_LR = 75
PS_CORR_ALPHA = 76
PS_LAST_BASS_MONO_HZ = 77
PS_LAST_SC_HPF_HZ = 78
PS_LEN = 79

# Processor integer state / flags (PI_LEN = 20):
PI_PARAMS_SETTLED = 0
PI_GAINS_SETTLED = 1
PI_DRY_DELAY_IDX = 2
PI_BLOCK_COUNTER = 3
PI_AGC_SILENCE_RELAX_TICKS = 4
PI_AGC_SLOPE_TICK = 5
PI_AGC_SLOPE_INTERVAL_TICKS = 6
PI_AGC_SLOPE_NEG_COUNT = 7
PI_FALLING_ACTIVE = 8
PI_FALLING_HOLD_TICKS = 9
PI_FALLING_HOLD_RESET_TICKS = 10
PI_AGC_FREEZE_OPEN = 11
PI_AGC_SLOW_GATE_ACTIVE = 12
PI_AGC_GATE_HOLD_TICKS = 13
PI_AGC_SILENCE_TICKS = 14
PI_EQ_SKIP_MASK = 15
PI_WARMTH_WAS_ACTIVE = 16
PI_OUT_R128_K_SYNCED = 17
PI_OUT_AG_BELOW_REL_TICKS = 18
PI_OUT_AG_REL_HOLD_TICKS = 19
PI_LEN = 20

# TransientBandState float64[3, 13] columns:
TR_FAST_SQ = 0
TR_MED_SQ = 1
TR_LONG_SQ = 2
TR_PEAK_ENV = 3
TR_BOOST_DB = 4
TR_GAIN_LIN = 5
TR_GAIN_STEP = 6
TR_FAST_ALPHA = 7
TR_MED_ALPHA = 8
TR_LONG_ALPHA = 9
TR_PEAK_REL_C = 10
TR_ATT_C = 11
TR_REL_C = 12

# BassTransientUnit float64[2, 17] columns (0=impact, 1=punch):
BT_FAST_SQ = 0
BT_SLOW_SQ = 1
BT_ENV = 2
BT_FAST_ALPHA = 3
BT_SLOW_ALPHA = 4
BT_ATT_ALPHA = 5
BT_REL_ALPHA = 6
BT_HP_B0 = 7
BT_HP_B1 = 8
BT_HP_B2 = 9
BT_HP_A1 = 10
BT_HP_A2 = 11
BT_LP_B0 = 12
BT_LP_B1 = 13
BT_LP_B2 = 14
BT_LP_A1 = 15
BT_LP_A2 = 16

# BandState float64[7, 11] columns:
BS_RMS_SQ = 0
BS_COMP_DB = 1
BS_GATE_DB = 2
BS_COMP_LIN = 3
BS_COMP_STEP = 4
BS_LIM_GAIN = 5
BS_AUDITION_GAIN = 6
BS_LIM_PWR1 = 7
BS_LIM_PWR2 = 8
BS_LIM_PWR_ALPHA = 9
BS_RMS_ALPHA = 10

# StereoBandState float64[5, 7] columns:
SB_SIDE_SQ = 0
SB_LL_SQ = 1
SB_RR_SQ = 2
SB_LR_COV = 3
SB_SIDE_GAIN = 4
SB_RMS_ALPHA = 5
SB_GAIN_COEFF = 6

# R128 scalar columns (float64[2, 10]) and int columns (int64[2, 8]):
R128F_MOM_EMA = 0
R128F_MOM_ALPHA = 1
R128F_INV_BLOCK = 2
R128F_CUR_SUM = 3
R128F_INT_PWR = 4
R128F_LRA_PWR = 5
R128F_ST_LUFS = 6
R128F_CTRL_LUFS = 7
R128F_INT_LUFS = 8
R128F_LRA_LU = 9

R128I_BLOCK_LEN = 0
R128I_CUR_COUNT = 1
R128I_BLOCK_HEAD = 2
R128I_BLOCKS_FILLED = 3
R128I_INT_TOTAL_N = 4
R128I_INT_MAX_BIN = 5
R128I_LRA_TOTAL_N = 6
R128I_LRA_MAX_BIN = 7


# ============================================================================
# @njit Helpers
# ============================================================================


@njit(cache=True, inline="always", error_model="numpy")
def _clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@njit(cache=True, inline="always", error_model="numpy")
def _db_to_lin(db: float) -> float:
    return math.exp(db * _LN10_OVER_20)


@njit(cache=True, inline="always", error_model="numpy")
def _db_to_pwr(db: float) -> float:
    return math.exp(db * _LN10_OVER_10)


@njit(cache=True, inline="always", error_model="numpy")
def _pwr_to_db(pwr: float) -> float:
    v = max(1e-24, pwr)
    return 10.0 * math.log10(v)


def _lin_to_db(lin: float) -> float:
    return 20.0 * math.log10(max(1e-12, lin))


@njit(cache=True, inline="always", error_model="numpy")
def _one_pole_coeff(fs: float, tau_sec: float) -> float:
    t = max(1e-05, tau_sec)
    return math.exp(-1.0 / (fs * t))


@njit(cache=True)
def _sanitize_f32(val: float, default: float, lo: float, hi: float) -> np.float32:
    if math.isfinite(val):
        return np.float32(_clamp(val, lo, hi))
    return np.float32(default)


@njit(cache=True)
def _sanitize_crossovers_inplace(arr: npt.NDArray[np.float32], offset: int) -> None:
    """Enforce strictly ascending non-overlapping crossover frequencies (exact params.rs)."""
    for i in range(6):
        arr[offset + i] = _sanitize_f32(
            float(arr[offset + i]),
            float(_XO_DEFAULT[i]),
            float(_XO_MIN[i]),
            float(_XO_MAX[i]),
        )
    for i in range(1, 6):
        min_sep = np.float32(arr[offset + i - 1] * np.float32(CROSSOVER_MIN_RATIO))
        if arr[offset + i] < min_sep:
            hi = _XO_MAX[i]
            arr[offset + i] = min(min_sep, hi)
    for i in range(4, -1, -1):
        max_sep = np.float32(arr[offset + i + 1] / np.float32(CROSSOVER_MIN_RATIO))
        if arr[offset + i] > max_sep:
            lo = _XO_MIN[i]
            arr[offset + i] = max(max_sep, lo)


@njit(cache=True, inline="always", error_model="numpy")
def _r128_power_to_lufs(pwr: float) -> float:
    if pwr > 1e-12:
        return _clamp(-0.691 + 10.0 * math.log10(pwr), -70.0, 12.0)
    return -70.0


@njit(cache=True)
def _r128_bin_for_lufs(lufs: float) -> int:
    b = math.floor((lufs - _R128_HIST_MIN_LUFS) * (1.0 / _R128_HIST_STEP_LU))
    if b < 0:
        return 0
    if b >= _R128_HIST_BINS:
        return _R128_HIST_BINS - 1
    return int(b)


@njit(cache=True)
def _r128_recompute_integrated(
    slot: int,
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    int_counts: npt.NDArray[np.int64],
    int_pwr_sum: npt.NDArray[np.float64],
) -> None:
    total_n = int(r128_i[slot, R128I_INT_TOTAL_N])
    total_pwr = r128_f[slot, R128F_INT_PWR]
    if total_n == 0 or total_pwr <= 1e-15:
        r128_f[slot, R128F_INT_LUFS] = -70.0
        return
    gamma_r = -0.691 + 10.0 * math.log10(total_pwr / float(total_n)) - 10.0
    sb = math.ceil((gamma_r - _R128_HIST_MIN_LUFS) * (1.0 / _R128_HIST_STEP_LU) - 0.5)
    start_b = 0 if sb < 0 else (_R128_HIST_BINS if sb > _R128_HIST_BINS else int(sb))
    max_b = int(r128_i[slot, R128I_INT_MAX_BIN])
    gated_n = 0
    gated_pwr = 0.0
    for b in range(start_b, max_b + 1):
        c = int(int_counts[slot, b])
        if c > 0:
            center = _R128_HIST_MIN_LUFS + (float(b) + 0.5) * _R128_HIST_STEP_LU
            if center >= gamma_r:
                gated_n += c
                gated_pwr += int_pwr_sum[slot, b]
    if gated_n > 0 and gated_pwr > 1e-15:
        r128_f[slot, R128F_INT_LUFS] = _r128_power_to_lufs(gated_pwr / float(gated_n))
    else:
        r128_f[slot, R128F_INT_LUFS] = -70.0


@njit(cache=True)
def _r128_recompute_lra(
    slot: int,
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    lra_counts: npt.NDArray[np.int64],
) -> None:
    total_n = int(r128_i[slot, R128I_LRA_TOTAL_N])
    total_pwr = r128_f[slot, R128F_LRA_PWR]
    if total_n < 2 or total_pwr <= 1e-15:
        r128_f[slot, R128F_LRA_LU] = 0.0
        return
    gamma_lra = -0.691 + 10.0 * math.log10(total_pwr / float(total_n)) - 20.0
    sb = math.ceil((gamma_lra - _R128_HIST_MIN_LUFS) * (1.0 / _R128_HIST_STEP_LU) - 0.5)
    start_b = 0 if sb < 0 else (_R128_HIST_BINS if sb > _R128_HIST_BINS else int(sb))
    max_b = int(r128_i[slot, R128I_LRA_MAX_BIN])
    gated_n = 0
    first_bin = _R128_HIST_BINS
    last_bin = 0
    for b in range(start_b, max_b + 1):
        c = int(lra_counts[slot, b])
        if c > 0:
            center = _R128_HIST_MIN_LUFS + (float(b) + 0.5) * _R128_HIST_STEP_LU
            if center >= gamma_lra:
                if first_bin == _R128_HIST_BINS:
                    first_bin = b
                last_bin = b
                gated_n += c
    if gated_n < 2 or first_bin >= last_bin:
        r128_f[slot, R128F_LRA_LU] = 0.0
        return
    t10 = 0.10 * float(gated_n)
    t95 = 0.95 * float(gated_n)
    p10 = _R128_HIST_MIN_LUFS + (float(last_bin) + 0.5) * _R128_HIST_STEP_LU
    p95 = p10
    got10 = False
    cum = 0.0
    for b in range(first_bin, last_bin + 1):
        cf = float(lra_counts[slot, b])
        if cf > 0.0:
            next_cum = cum + cf
            if (not got10) and next_cum >= t10:
                frac = _clamp((t10 - cum) / cf, 0.0, 1.0)
                p10 = _R128_HIST_MIN_LUFS + (float(b) + frac) * _R128_HIST_STEP_LU
                got10 = True
            if next_cum >= t95:
                frac = _clamp((t95 - cum) / cf, 0.0, 1.0)
                p95 = _R128_HIST_MIN_LUFS + (float(b) + frac) * _R128_HIST_STEP_LU
                break
            cum = next_cum
    r128_f[slot, R128F_LRA_LU] = _clamp(p95 - p10, 0.0, 40.0)


@njit(cache=True, error_model="numpy")
def _r128_commit_100ms_block(
    slot: int,
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    int_counts: npt.NDArray[np.int64],
    int_pwr_sum: npt.NDArray[np.float64],
    lra_counts: npt.NDArray[np.int64],
    lra_pwr_sum: npt.NDArray[np.float64],
) -> None:
    block_pwr = r128_f[slot, R128F_CUR_SUM] * r128_f[slot, R128F_INV_BLOCK]
    r128_f[slot, R128F_CUR_SUM] = 0.0
    r128_i[slot, R128I_CUR_COUNT] = 0

    head = int(r128_i[slot, R128I_BLOCK_HEAD])
    r128_blocks[slot, head] = block_pwr
    head = (head + 1) % _R128_RING_BLOCKS
    r128_i[slot, R128I_BLOCK_HEAD] = head
    filled = int(r128_i[slot, R128I_BLOCKS_FILLED])
    if filled < _R128_RING_BLOCKS:
        filled += 1
        r128_i[slot, R128I_BLOCKS_FILLED] = filled

    if filled >= 4:
        sum4 = 0.0
        for k in range(1, 5):
            idx = (head + _R128_RING_BLOCKS - k) % _R128_RING_BLOCKS
            sum4 += r128_blocks[slot, idx]
        m_pwr = sum4 * 0.25
        m_lufs = _r128_power_to_lufs(m_pwr)
        if m_lufs >= _R128_HIST_MIN_LUFS:
            b = _r128_bin_for_lufs(m_lufs)
            int_counts[slot, b] += 1
            r128_i[slot, R128I_INT_TOTAL_N] += 1
            int_pwr_sum[slot, b] += m_pwr
            r128_f[slot, R128F_INT_PWR] += m_pwr
            if b > int(r128_i[slot, R128I_INT_MAX_BIN]):
                r128_i[slot, R128I_INT_MAX_BIN] = b
            _r128_recompute_integrated(slot, r128_f, r128_i, int_counts, int_pwr_sum)

        sum_st = 0.0
        for k in range(1, filled + 1):
            idx = (head + _R128_RING_BLOCKS - k) % _R128_RING_BLOCKS
            sum_st += r128_blocks[slot, idx]
        st_pwr = sum_st / float(filled)
        st_lufs = _r128_power_to_lufs(st_pwr)
        r128_f[slot, R128F_CTRL_LUFS] = st_lufs
        r128_f[slot, R128F_ST_LUFS] = st_lufs
        if filled >= _R128_RING_BLOCKS and st_lufs >= _R128_HIST_MIN_LUFS:
            b = _r128_bin_for_lufs(st_lufs)
            lra_counts[slot, b] += 1
            r128_i[slot, R128I_LRA_TOTAL_N] += 1
            lra_pwr_sum[slot, b] += st_pwr
            r128_f[slot, R128F_LRA_PWR] += st_pwr
            if b > int(r128_i[slot, R128I_LRA_MAX_BIN]):
                r128_i[slot, R128I_LRA_MAX_BIN] = b
            _r128_recompute_lra(slot, r128_f, r128_i, lra_counts)


@njit(cache=True, inline="always", error_model="numpy")
def _r128_accumulate_power(
    slot: int,
    z: float,
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    int_counts: npt.NDArray[np.int64],
    int_pwr_sum: npt.NDArray[np.float64],
    lra_counts: npt.NDArray[np.int64],
    lra_pwr_sum: npt.NDArray[np.float64],
) -> None:
    r128_f[slot, R128F_MOM_EMA] += r128_f[slot, R128F_MOM_ALPHA] * (
        z - r128_f[slot, R128F_MOM_EMA]
    )
    r128_f[slot, R128F_CUR_SUM] += z
    cnt = int(r128_i[slot, R128I_CUR_COUNT]) + 1
    if cnt < int(r128_i[slot, R128I_BLOCK_LEN]):
        r128_i[slot, R128I_CUR_COUNT] = cnt
        return
    _r128_commit_100ms_block(
        slot, r128_f, r128_i, r128_blocks, int_counts, int_pwr_sum, lra_counts, lra_pwr_sum
    )


@njit(cache=True, inline="always", error_model="numpy")
def _r128_process(
    slot: int,
    l: float,
    r: float,
    r128_biquads: npt.NDArray[np.float64],
    k_shelf_c: npt.NDArray[np.float64],
    k_rlb_a: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    int_counts: npt.NDArray[np.int64],
    int_pwr_sum: npt.NDArray[np.float64],
    lra_counts: npt.NDArray[np.int64],
    lra_pwr_sum: npt.NDArray[np.float64],
) -> None:
    sl, sr = tick_biquad(
        r128_biquads,
        slot * 2,
        l,
        r,
        k_shelf_c[0],
        k_shelf_c[1],
        k_shelf_c[2],
        k_shelf_c[3],
        k_shelf_c[4],
    )
    kl, kr = tick_rlb_hp2(r128_biquads, slot * 2 + 1, sl, sr, k_rlb_a[0], k_rlb_a[1])
    _r128_accumulate_power(
        slot,
        kl * kl + kr * kr,
        r128_f,
        r128_i,
        r128_blocks,
        int_counts,
        int_pwr_sum,
        lra_counts,
        lra_pwr_sum,
    )


@njit(cache=True)
def _compute_derived_controls(
    fs: float,
    pf: npt.NDArray[np.float32],
    pu: npt.NDArray[np.int64],
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    d_stereo_tgt: npt.NDArray[np.float64],
    final_ctrl: npt.NDArray[np.float64],
) -> None:
    """Recompute all derived block-rate DSP controls (exact processor.rs parity)."""
    ctrl_fs = fs / float(CTRL_DECIM)
    range_norm = _clamp(float(pf[PF_RANGE_PCT]) / 100.0, 0.0, 1.0)
    power_norm = _clamp(float(pf[PF_POWER_PCT]) / 100.0, 0.0, 1.0)
    speed_norm = _clamp(float(pf[PF_SPEED_PCT]) / 100.0, 0.0, 1.0)
    agc_speed_norm = _clamp(float(pf[PF_AGC_SPEED_PCT]) / 100.0, 0.0, 1.0)
    width_scale = _clamp(float(pf[PF_STEREO_WIDTH_PCT]) / 100.0, 0.0, 2.0)
    coupling_norm = _clamp(float(pf[PF_BAND_COUPLING_PCT]) / 100.0, 0.0, 1.0)
    bass_clip_norm = _clamp(float(pf[PF_BASS_CLIP_PCT]) / 100.0, 0.0, 1.0)
    clip_softness = _clamp(float(pf[PF_CLIPPER_SOFTNESS_PCT]) / 100.0, 0.0, 1.0)
    prog_rel_norm = _clamp(float(pf[PF_PROGRESSIVE_RELEASE_PCT]) / 100.0, 0.0, 1.0)
    glue_norm = _clamp(float(pf[PF_GLUE_DENSITY_PCT]) / 100.0, 0.0, 1.0)
    kick_punch_norm = _clamp(float(pf[PF_KICK_PUNCH_PCT]) / 100.0, 0.0, 1.0)
    bass_warmth_norm = _clamp(float(pf[PF_BASS_WARMTH_PCT]) / 100.0, 0.0, 1.0)
    bass_impact_norm = _clamp(float(pf[PF_BASS_IMPACT_PCT]) / 100.0, 0.0, 1.0)
    bass_punch_norm = _clamp(float(pf[PF_BASS_PUNCH_PCT]) / 100.0, 0.0, 1.0)
    hf_limit_db = _clamp(float(pf[PF_HF_LIMIT_DB]), 0.0, 12.0)
    deharsh_active = hf_limit_db > 0.05
    deharsh_speed_norm = _clamp(float(pf[PF_DEHARSH_SPEED_PCT]) / 100.0, 0.0, 1.0)
    clip_vs_limit_norm = _clamp(float(pf[PF_CLIP_VS_LIMIT_PCT]) / 100.0, 0.0, 1.0)
    tr_norm = _clamp(float(pf[PF_TRANSIENT_RESTORE_PCT]) / 100.0, 0.0, 1.0)
    agc_bass_coupling = _clamp(float(pf[PF_AGC_BASS_COUPLING_PCT]) / 100.0, 0.0, 1.0)
    wb1_norm = _clamp(float(pf[PF_WB1_DENSITY_PCT]) / 100.0, 0.0, 1.0)
    deep_bass_db = float(pf[PF_DEEP_BASS_DB])
    mid_bass_db = float(pf[PF_MID_BASS_DB])
    ceiling_lin = _db_to_lin(float(pf[PF_OUTPUT_CEILING_DBTP]))

    # Stage 5: Two-band AGC
    agc_target_db = _clamp(float(pf[PF_AGC_TARGET_DB]), -26.0, -8.0)
    agc_ref_offset_db = agc_target_db + 18.0
    agc_bass_target_db = agc_target_db - 3.0
    agc_speed_mult = 2.0 * (0.20**agc_speed_norm)
    agc_limit_db = _clamp(float(pf[PF_AGC_MAX_RANGE_DB]), 0.0, 24.0)
    agc_persist_ticks = float(round((float(pf[PF_AGC_GATE_PERSIST_MS]) * 0.001) * ctrl_fs))

    # Stage 7: WB1
    wb1_ratio = 1.25 + 2.75 * wb1_norm
    wb1_slope = 1.0 - 1.0 / wb1_ratio
    wb1_thresh_db = (agc_target_db - 0.3) - 4.4 * wb1_norm
    wb1_thresh_pwr = _db_to_pwr(wb1_thresh_db)
    wb1_max_cut_db = -7.5 * wb1_norm
    wb1_rel_s = 0.340 * (1.35 - 0.65 * speed_norm)
    wb1_makeup_lin = _db_to_lin(2.0 * wb1_norm) if wb1_norm > 0.0 else 1.0

    # Stage 8: 7-band multiband
    p08 = power_norm**0.80
    mb_ratio = 1.0 + 13.0 * (p08 * p08)
    mb_slope = 1.0 - 1.0 / mb_ratio
    mb_max_boost_db = 8.5 * range_norm
    mb_up_limit = mb_max_boost_db * (0.30 + 0.70 * power_norm)
    mb_max_cut_db = -18.0 * (0.25 + 0.75 * range_norm)
    mb_time_scale = 2.4 * (0.145**speed_norm)
    mb_up_rel_c = _one_pole_coeff(ctrl_fs, 1.8 * (1.25 - 0.50 * speed_norm))
    makeup_db = 5.2 * p08
    makeup_lin = _db_to_lin(makeup_db)

    solo_mask = int(pu[PU_BAND_SOLO_MASK]) & 0x7F
    mute_mask = int(pu[PU_BAND_MUTE_MASK]) & 0x7F
    deharsh_time_mult = 2.5 * ((0.4 / 2.5) ** deharsh_speed_norm)
    dh_att_5 = _one_pole_coeff(fs, (0.0004 + 0.00025) * deharsh_time_mult)
    dh_att_6 = _one_pole_coeff(fs, 0.0004 * deharsh_time_mult)
    dh_rel_5 = _one_pole_coeff(fs, (0.030 + 0.008) * deharsh_time_mult)
    dh_rel_6 = _one_pole_coeff(fs, 0.030 * deharsh_time_mult)

    for b in range(NUM_BANDS):
        bit = 1 << b
        audible = ((solo_mask & bit) != 0) if solo_mask != 0 else ((mute_mask & bit) == 0)
        d_bands[b, DB_AUDITION_TARGET] = 1.0 if audible else 0.0

        punch_att_add = (0.018 * kick_punch_norm) if b == 0 else ((0.022 * kick_punch_norm) if b == 1 else 0.0)
        att_s = (_BAND_BASE_ATTACK_S[b] * mb_time_scale + punch_att_add) * float(pf[PF_BAND_ATT_0 + b])
        rel_s = _BAND_BASE_RELEASE_S[b] * mb_time_scale * float(pf[PF_BAND_REL_0 + b])
        d_bands[b, DB_ATT_C] = _one_pole_coeff(ctrl_fs, att_s)
        d_bands[b, DB_REL_BASE] = _one_pole_coeff(ctrl_fs, rel_s)
        d_bands[b, DB_REL_FAST] = _one_pole_coeff(ctrl_fs, rel_s / (1.0 + 2.6 * prog_rel_norm))

        bass_off = (deep_bass_db * 0.40) if b == 0 else ((mid_bass_db * 0.40) if b == 1 else 0.0)
        trim_db = float(pf[PF_BAND_TRIM_0 + b])
        d_bands[b, DB_TARGET_DB] = (
            _BAND_BASE_TARGET_DB[b]
            + agc_ref_offset_db
            + trim_db
            + float(pf[PF_BAND_THRESH_0 + b])
            + bass_off
        )
        d_bands[b, DB_POST_TRIM_LIN] = 1.0 if trim_db == 0.0 else _db_to_lin((1.0 - mb_slope) * trim_db)

        hf_tighten = (-0.55 * hf_limit_db) if b == 5 else ((-0.45 * hf_limit_db) if b == 6 else 0.0)
        if power_norm < 0.005 and not (b >= 5 and deharsh_active):
            lim_thresh_db = 24.0
        else:
            low_lift = (1.0 - power_norm) * (4.0 if (b >= 5 and deharsh_active) else 14.0)
            lim_thresh_db = (
                _BAND_BASE_TARGET_DB[b]
                + agc_ref_offset_db
                + mb_slope * (trim_db + bass_off)
                + _BAND_PEAK_LIM_HEADROOM_DB[b]
                + float(pf[PF_BAND_LIM_0 + b])
                + hf_tighten
                + low_lift
            )
        lim_lin = _db_to_lin(lim_thresh_db)
        lim_safe = max(1e-12, lim_lin)
        ck = _LIM_CREST_K[b]
        d_bands[b, DB_LIM_THRESH_LIN] = lim_lin
        d_bands[b, DB_LIM_PWR_THRESH] = (lim_safe * lim_safe) / ck
        d_bands[b, DB_LIM_DIV_SQRT_K] = lim_lin / math.sqrt(ck)

        if b >= 5 and deharsh_active:
            eff_att_c = dh_att_5 if b == 5 else dh_att_6
            eff_rel_c = dh_rel_5 if b == 5 else dh_rel_6
        else:
            if b == 0:
                la_s, lr_s = 0.0080, 0.110
            elif b == 1:
                la_s, lr_s = 0.0050, 0.085
            elif b == 2:
                la_s, lr_s = 0.0030, 0.070
            else:
                la_s = 0.0004 + 0.00025 * float(6 - b)
                lr_s = 0.030 + 0.008 * float(6 - b)
            eff_att_c = _one_pole_coeff(fs, la_s)
            eff_rel_c = _one_pole_coeff(fs, lr_s)
        d_bands[b, DB_LIM_ATT_ALPHA] = 1.0 - eff_att_c
        d_bands[b, DB_LIM_REL_ALPHA] = 1.0 - eff_rel_c

    # Stage 8b: Stereo targets
    for sb in range(NUM_STEREO_BANDS):
        z_idx = int(_STEREO_ZONE_MAP[sb])
        z_trim = _clamp(float(pf[PF_STEREO_TRIM_0 + z_idx]) / 100.0, -0.5, 0.5)
        scale = _clamp(width_scale * (1.0 + 0.85 * z_trim), 0.0, 2.5)
        d_stereo_tgt[sb] = _clamp(_STEREO_BASE_TARGET_RATIO[sb] * scale, 0.0, 1.45)

    # Stage 9: WB2 glue
    glue_ratio = 1.25 + 3.25 * glue_norm
    glue_slope = 1.0 - 1.0 / glue_ratio
    wb2_nom_db = agc_target_db + makeup_db
    glue_thresh_db = (wb2_nom_db - 2.95) - 4.2 * glue_norm
    glue_thresh_pwr = _db_to_pwr(glue_thresh_db)
    glue_max_cut_db = -7.5 * glue_norm
    glue_rel_s = 0.280 * (1.35 - 0.65 * speed_norm)
    glue_makeup_lin = _db_to_lin(2.2 * glue_norm) if glue_norm > 0.0 else 1.0

    in_gain_db = float(pf[PF_INPUT_GAIN_DB])
    out_gain_db = float(pf[PF_OUTPUT_GAIN_DB])
    ds[DS_IN_GAIN_LIN] = 1.0 if in_gain_db == 0.0 else _db_to_lin(in_gain_db)
    ds[DS_OUT_GAIN_PRE_LIN] = _db_to_lin(out_gain_db) if out_gain_db > 0.0 else 1.0
    ds[DS_OUT_GAIN_POST_LIN] = _db_to_lin(out_gain_db) if out_gain_db < 0.0 else 1.0
    ds[DS_COUPLING_NORM] = coupling_norm
    ds[DS_PROG_REL_NORM] = prog_rel_norm
    ds[DS_NG_DEPTH_DB] = _clamp(float(pf[PF_NOISE_GATE_DEPTH_DB]), 0.0, 24.0)
    ds[DS_NG_BASE_DB] = _clamp(float(pf[PF_NOISE_GATE_THRESH_DB]), -90.0, -45.0)
    ds[DS_BASS_WARMTH_NORM] = bass_warmth_norm
    ds[DS_BASS_IMPACT_NORM] = bass_impact_norm
    ds[DS_BASS_PUNCH_NORM] = bass_punch_norm
    ds[DS_TR_NORM] = tr_norm
    ds[DS_AGC_TARGET_DB] = agc_target_db
    ds[DS_AGC_BASS_TARGET_DB] = agc_bass_target_db
    ds[DS_AGC_MAX_BOOST_DB] = agc_limit_db
    ds[DS_AGC_MAX_CUT_DB] = -agc_limit_db
    ds[DS_AGC_STRENGTH] = 0.88
    ds[DS_AGC_BASS_COUPLING] = agc_bass_coupling
    ds[DS_AGC_ATT_IN] = _one_pole_coeff(ctrl_fs, 2.2 * agc_speed_mult)
    ds[DS_AGC_ATT_OUT] = _one_pole_coeff(ctrl_fs, 0.32 * agc_speed_mult)
    ds[DS_AGC_REL_IN] = _one_pole_coeff(ctrl_fs, 4.5 * agc_speed_mult)
    ds[DS_AGC_REL_OUT] = _one_pole_coeff(ctrl_fs, 1.05 * agc_speed_mult)
    ds[DS_AGC_REL_SLOW_GATE] = _one_pole_coeff(ctrl_fs, 7.5 * agc_speed_mult)
    ds[DS_AGC_RELAX_C] = _one_pole_coeff(ctrl_fs, 25.0)
    ds[DS_AGC_PERSIST_TICKS] = agc_persist_ticks
    ds[DS_WB1_NORM] = wb1_norm
    ds[DS_WB1_SLOPE] = wb1_slope
    ds[DS_WB1_THRESH_DB] = wb1_thresh_db
    ds[DS_WB1_THRESH_PWR] = wb1_thresh_pwr
    ds[DS_WB1_MAX_CUT_DB] = wb1_max_cut_db
    ds[DS_WB1_ATT_C] = _one_pole_coeff(ctrl_fs, 0.048)
    ds[DS_WB1_REL_C_BASE] = _one_pole_coeff(ctrl_fs, wb1_rel_s)
    ds[DS_WB1_REL_C_FAST] = _one_pole_coeff(ctrl_fs, wb1_rel_s / (1.0 + 2.4 * prog_rel_norm))
    ds[DS_WB1_MAKEUP_LIN] = wb1_makeup_lin
    ds[DS_MB_SLOPE] = mb_slope
    ds[DS_MB_UP_LIMIT] = mb_up_limit
    ds[DS_MB_MAX_CUT_DB] = mb_max_cut_db
    ds[DS_MB_UP_REL_C] = mb_up_rel_c
    ds[DS_MAKEUP_LIN] = makeup_lin
    ds[DS_STEREO_ENABLED] = 1.0 if pu[PU_STEREO_WIDTH] != 0 else 0.0
    ds[DS_STEREO_PRESERVE_PAN] = 1.0 if pu[PU_STEREO_PRESERVE_PAN] != 0 else 0.0
    ds[DS_STEREO_WIDTH_SCALE] = width_scale
    ds[DS_STEREO_MIN_GAIN] = _db_to_lin(-_clamp(float(pf[PF_STEREO_MAX_ATTEN_DB]), 0.0, 12.0))
    ds[DS_STEREO_MAX_GAIN] = _db_to_lin(_clamp(float(pf[PF_STEREO_MAX_BOOST_DB]), 0.0, 12.0))
    ds[DS_DEHARSH_ENABLED] = 1.0 if deharsh_active else 0.0
    ds[DS_GLUE_NORM] = glue_norm
    ds[DS_GLUE_SLOPE] = glue_slope
    ds[DS_GLUE_THRESH_DB] = glue_thresh_db
    ds[DS_GLUE_THRESH_PWR] = glue_thresh_pwr
    ds[DS_GLUE_MAX_CUT_DB] = glue_max_cut_db
    ds[DS_GLUE_ATT_C] = _one_pole_coeff(ctrl_fs, 0.024)
    ds[DS_GLUE_REL_C_BASE] = _one_pole_coeff(ctrl_fs, glue_rel_s)
    ds[DS_GLUE_REL_C_FAST] = _one_pole_coeff(ctrl_fs, glue_rel_s / (1.0 + 2.0 * prog_rel_norm))
    ds[DS_GLUE_MAKEUP_LIN] = glue_makeup_lin

    compute_final_controls(
        fs,
        pu[PU_FINAL_LIMITER] != 0,
        float(pf[PF_FINAL_DRIVE_DB]),
        ceiling_lin,
        clip_softness,
        speed_norm,
        clip_vs_limit_norm,
        bass_clip_norm,
        final_ctrl,
    )


@njit(cache=True)
def _update_eq_skip_mask(
    eq_is_id: npt.NDArray[np.int64],
    p_biquads: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
) -> None:
    mask = 0
    for k in range(4):
        idx = 15 + k
        if (
            eq_is_id[k] != 0
            and p_biquads[idx, 0] == 0.0
            and p_biquads[idx, 1] == 0.0
            and p_biquads[idx, 2] == 0.0
            and p_biquads[idx, 3] == 0.0
        ):
            mask |= 1 << k
    pi[PI_EQ_SKIP_MASK] = mask


@njit(cache=True)
def _refresh_tone_eq(
    fs: float,
    deep_bass_db: float,
    mid_bass_db: float,
    bass_shape_pct: float,
    presence_db: float,
    highs_db: float,
    last_eq_sig: npt.NDArray[np.float64],
    eq_coeffs: npt.NDArray[np.float64],
    eq_is_id: npt.NDArray[np.int64],
    pi: npt.NDArray[np.int64],
) -> None:
    p0, p1, p2, p3, p4 = (
        last_eq_sig[0],
        last_eq_sig[1],
        last_eq_sig[2],
        last_eq_sig[3],
        last_eq_sig[4],
    )
    changed = (
        (not math.isfinite(p0))
        or abs(deep_bass_db - p0) > 0.02
        or (deep_bass_db == 0.0 and p0 != 0.0)
        or (not math.isfinite(p1))
        or abs(mid_bass_db - p1) > 0.02
        or (mid_bass_db == 0.0 and p1 != 0.0)
        or (not math.isfinite(p2))
        or abs(bass_shape_pct - p2) > 0.02
        or (not math.isfinite(p3))
        or abs(presence_db - p3) > 0.02
        or (presence_db == 0.0 and p3 != 0.0)
        or (not math.isfinite(p4))
        or abs(highs_db - p4) > 0.02
        or (highs_db == 0.0 and p4 != 0.0)
    )
    if not changed:
        return

    last_eq_sig[0] = deep_bass_db
    last_eq_sig[1] = mid_bass_db
    last_eq_sig[2] = bass_shape_pct
    last_eq_sig[3] = presence_db
    last_eq_sig[4] = highs_db

    shape_changed = (not math.isfinite(p2)) or abs(bass_shape_pct - p2) > 0.02
    shape = _clamp(bass_shape_pct / 100.0, 0.0, 1.0)

    if shape_changed or (not math.isfinite(p0)) or abs(deep_bass_db - p0) > 0.02:
        g = deep_bass_db * 0.60
        is_id = abs(g) < 1e-4
        eq_is_id[0] = 1 if is_id else 0
        if not is_id:
            pi[PI_EQ_SKIP_MASK] &= ~(1 << 0)
        b0, b1, b2, a1, a2 = biquad_low_shelf(fs, 34.0 + 12.0 * shape, 0.70, g)
        eq_coeffs[0, 0], eq_coeffs[0, 1], eq_coeffs[0, 2], eq_coeffs[0, 3], eq_coeffs[0, 4] = (
            b0,
            b1,
            b2,
            a1,
            a2,
        )

    if shape_changed or (not math.isfinite(p1)) or abs(mid_bass_db - p1) > 0.02:
        g = mid_bass_db * 0.60
        is_id = abs(g) < 1e-4
        eq_is_id[1] = 1 if is_id else 0
        if not is_id:
            pi[PI_EQ_SKIP_MASK] &= ~(1 << 1)
        b0, b1, b2, a1, a2 = biquad_peaking_eq(
            fs, 65.0 + 40.0 * shape, 0.80 + 0.40 * shape, g
        )
        eq_coeffs[1, 0], eq_coeffs[1, 1], eq_coeffs[1, 2], eq_coeffs[1, 3], eq_coeffs[1, 4] = (
            b0,
            b1,
            b2,
            a1,
            a2,
        )

    if (not math.isfinite(p3)) or abs(presence_db - p3) > 0.02:
        is_id = abs(presence_db) < 1e-4
        eq_is_id[2] = 1 if is_id else 0
        if not is_id:
            pi[PI_EQ_SKIP_MASK] &= ~(1 << 2)
        b0, b1, b2, a1, a2 = biquad_peaking_eq(fs, 2400.0, 0.75, presence_db)
        eq_coeffs[2, 0], eq_coeffs[2, 1], eq_coeffs[2, 2], eq_coeffs[2, 3], eq_coeffs[2, 4] = (
            b0,
            b1,
            b2,
            a1,
            a2,
        )

    if (not math.isfinite(p4)) or abs(highs_db - p4) > 0.02:
        is_id = abs(highs_db) < 1e-4
        eq_is_id[3] = 1 if is_id else 0
        if not is_id:
            pi[PI_EQ_SKIP_MASK] &= ~(1 << 3)
        b0, b1, b2, a1, a2 = biquad_high_shelf(fs, 8500.0, 0.70, highs_db)
        eq_coeffs[3, 0], eq_coeffs[3, 1], eq_coeffs[3, 2], eq_coeffs[3, 3], eq_coeffs[3, 4] = (
            b0,
            b1,
            b2,
            a1,
            a2,
        )


@njit(cache=True)
def _slew_block_controls(
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    eff_tf: npt.NDArray[np.float32],
    eff_tu: npt.NDArray[np.int64],
    sm_f: npt.NDArray[np.float32],
    sm_u: npt.NDArray[np.int64],
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    d_stereo_tgt: npt.NDArray[np.float64],
    final_ctrl: npt.NDArray[np.float64],
    last_eq_sig: npt.NDArray[np.float64],
    eq_coeffs: npt.NDArray[np.float64],
    eq_is_id: npt.NDArray[np.int64],
    mono_bass_c: npt.NDArray[np.float64],
    agc_sc_hp_c: npt.NDArray[np.float64],
    last_xo_hz: npt.NDArray[np.float64],
    xo7_c: npt.NDArray[np.float64],
    f_scalars: npt.NDArray[np.float64],
    f_biquads: npt.NDArray[np.float64],
) -> None:
    """Slew parameter controls once every 64 samples (exact processor.rs f32 slew)."""
    a = np.float32(ps[PS_BLOCK_SLEW_A])
    b = np.float32(ps[PS_BLOCK_SLEW_B])
    changed = False

    for i in range(PU_LEN):
        if sm_u[i] != eff_tu[i]:
            sm_u[i] = eff_tu[i]
            changed = True

    for i in range(PF_LEN):
        if PF_XO_0 <= i < PF_XO_0 + 6:
            continue
        prev = sm_f[i]
        nxt = np.float32(a * prev + b * eff_tf[i])
        if nxt != prev:
            sm_f[i] = nxt
            changed = True

    xo_slewed = False
    prev_xo0 = sm_f[PF_XO_0]
    prev_xo1 = sm_f[PF_XO_0 + 1]
    prev_xo2 = sm_f[PF_XO_0 + 2]
    prev_xo3 = sm_f[PF_XO_0 + 3]
    prev_xo4 = sm_f[PF_XO_0 + 4]
    prev_xo5 = sm_f[PF_XO_0 + 5]
    for i in range(6):
        prev = sm_f[PF_XO_0 + i]
        nxt = np.float32(a * prev + b * eff_tf[PF_XO_0 + i])
        if nxt != prev:
            sm_f[PF_XO_0 + i] = nxt
            xo_slewed = True
    if xo_slewed:
        _sanitize_crossovers_inplace(sm_f, PF_XO_0)
        if (
            sm_f[PF_XO_0] != prev_xo0
            or sm_f[PF_XO_0 + 1] != prev_xo1
            or sm_f[PF_XO_0 + 2] != prev_xo2
            or sm_f[PF_XO_0 + 3] != prev_xo3
            or sm_f[PF_XO_0 + 4] != prev_xo4
            or sm_f[PF_XO_0 + 5] != prev_xo5
        ):
            changed = True

    if not changed:
        pi[PI_PARAMS_SETTLED] = 1
        return

    fs = ps[PS_SAMPLE_RATE]
    _compute_derived_controls(fs, sm_f, sm_u, ds, d_bands, d_stereo_tgt, final_ctrl)
    pi[PI_GAINS_SETTLED] = 0
    _refresh_tone_eq(
        fs,
        float(sm_f[PF_DEEP_BASS_DB]),
        float(sm_f[PF_MID_BASS_DB]),
        float(sm_f[PF_BASS_SHAPE_PCT]),
        float(sm_f[PF_PRESENCE_DB]),
        float(sm_f[PF_HIGHS_DB]),
        last_eq_sig,
        eq_coeffs,
        eq_is_id,
        pi,
    )
    final_stage_update_treble_trim(fs, float(sm_f[PF_FINAL_TREBLE_DB]), f_scalars, f_biquads)

    bm_hz = float(sm_f[PF_BASS_MONO_FREQ_HZ])
    if abs(bm_hz - ps[PS_LAST_BASS_MONO_HZ]) >= 0.5:
        ps[PS_LAST_BASS_MONO_HZ] = bm_hz
        c0, c1, c2 = lr4_coeffs(fs, bm_hz)
        mono_bass_c[0], mono_bass_c[1], mono_bass_c[2] = c0, c1, c2

    sc_hz = float(sm_f[PF_AGC_SIDECHAIN_HPF_HZ])
    if abs(sc_hz - ps[PS_LAST_SC_HPF_HZ]) >= 0.5:
        ps[PS_LAST_SC_HPF_HZ] = sc_hz
        c0, c1, c2 = hp2_coeffs(fs, sc_hz)
        agc_sc_hp_c[0], agc_sc_hp_c[1], agc_sc_hp_c[2] = c0, c1, c2

    xo_changed = False
    for i in range(6):
        if abs(float(sm_f[PF_XO_0 + i]) - last_xo_hz[i]) >= 0.5:
            xo_changed = True
            break
    if xo_changed:
        for i in range(6):
            fc = float(sm_f[PF_XO_0 + i])
            if fc != last_xo_hz[i]:
                last_xo_hz[i] = fc
                c0, c1, c2 = lr4_coeffs(fs, fc)
                xo7_c[i, 0], xo7_c[i, 1], xo7_c[i, 2] = c0, c1, c2


@njit(cache=True)
def _step_audio_gain_smoothers(
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    tu: npt.NDArray[np.int64],
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    sm_band_post_trim: npt.NDArray[np.float64],
    bands: npt.NDArray[np.float64],
) -> None:
    all_settled = True
    ps_a = ps[PS_PARAM_SLEW_ALPHA]
    ga = ps[PS_AUDIO_GAIN_SLEW_ALPHA]
    aa = ps[PS_AUDITION_SLEW_ALPHA]

    tgt_mix = 1.0 if tu[PU_ENABLED] != 0 else 0.0
    diff = tgt_mix - ps[PS_BYPASS_MIX]
    if abs(diff) <= 1e-13:
        ps[PS_BYPASS_MIX] = tgt_mix
    else:
        ps[PS_BYPASS_MIX] += ps_a * diff
        all_settled = False

    tgt_mono = 1.0 if tu[PU_BASS_MONO] != 0 else 0.0
    diff = tgt_mono - ps[PS_BASS_MONO_MIX]
    if abs(diff) <= 1e-13:
        ps[PS_BASS_MONO_MIX] = tgt_mono
    else:
        ps[PS_BASS_MONO_MIX] += ps_a * diff
        all_settled = False

    for cur_idx, tgt_val in (
        (PS_SMOOTH_IN_GAIN, ds[DS_IN_GAIN_LIN]),
        (PS_SMOOTH_OUT_PRE, ds[DS_OUT_GAIN_PRE_LIN]),
        (PS_SMOOTH_OUT_POST, ds[DS_OUT_GAIN_POST_LIN]),
        (PS_SMOOTH_MAKEUP, ds[DS_MAKEUP_LIN]),
        (PS_OUT_AUTO_PRE_LIN, ps[PS_OUT_AUTO_PRE_TGT]),
        (PS_OUT_AUTO_POST_LIN, ps[PS_OUT_AUTO_POST_TGT]),
        (PS_TL_PRE_LIN, ps[PS_TL_PRE_TGT]),
        (PS_TL_POST_LIN, ps[PS_TL_POST_TGT]),
    ):
        diff = tgt_val - ps[cur_idx]
        if abs(diff) <= 1e-13:
            ps[cur_idx] = tgt_val
        else:
            ps[cur_idx] += ga * diff
            all_settled = False

    for b in range(NUM_BANDS):
        diff = d_bands[b, DB_POST_TRIM_LIN] - sm_band_post_trim[b]
        if abs(diff) <= 1e-13:
            sm_band_post_trim[b] = d_bands[b, DB_POST_TRIM_LIN]
        else:
            sm_band_post_trim[b] += ga * diff
            all_settled = False

        diff = d_bands[b, DB_AUDITION_TARGET] - bands[b, BS_AUDITION_GAIN]
        if abs(diff) <= 1e-13:
            bands[b, BS_AUDITION_GAIN] = d_bands[b, DB_AUDITION_TARGET]
        else:
            bands[b, BS_AUDITION_GAIN] += aa * diff
            all_settled = False

    ps[PS_CACHED_PRE_BOOST] = (
        ps[PS_TL_PRE_LIN] * ps[PS_SMOOTH_OUT_PRE] * ps[PS_OUT_AUTO_PRE_LIN]
    )
    ps[PS_CACHED_TOTAL_OUT_LIN] = (
        ps[PS_SMOOTH_OUT_POST] * ps[PS_OUT_AUTO_POST_LIN] * ps[PS_TL_POST_LIN]
    )
    pi[PI_GAINS_SETTLED] = 1 if all_settled else 0


@njit(cache=True, error_model="numpy")
def _step_gains_block(
    n: int,
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    tu: npt.NDArray[np.int64],
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    sm_band_post_trim: npt.NDArray[np.float64],
    bands: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_post_aud: npt.NDArray[np.float64],
) -> None:
    """Step audio-rate gain smoothers across a <=64-sample block into schedule buffers."""
    for i in range(n):
        if pi[PI_GAINS_SETTLED] == 0:
            _step_audio_gain_smoothers(ps, pi, tu, ds, d_bands, sm_band_post_trim, bands)
        blk_gains[i, 0] = ps[PS_SMOOTH_IN_GAIN]
        blk_gains[i, 1] = ps[PS_BASS_MONO_MIX]
        blk_gains[i, 2] = ps[PS_SMOOTH_MAKEUP]
        blk_gains[i, 3] = ps[PS_CACHED_PRE_BOOST]
        blk_gains[i, 4] = ps[PS_CACHED_TOTAL_OUT_LIN]
        blk_gains[i, 5] = ps[PS_BYPASS_MIX]
        for b in range(NUM_BANDS):
            blk_post_aud[i, b] = sm_band_post_trim[b] * bands[b, BS_AUDITION_GAIN]


@njit(cache=True, error_model="numpy")
def _flush_all_denormals(
    p_biquads: npt.NDArray[np.float64],
    phase_rot_z1: npt.NDArray[np.float64],
    mono_bass_side: npt.NDArray[np.float64],
    bass_tu: npt.NDArray[np.float64],
    r128_biquads: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    eq_is_id: npt.NDArray[np.int64],
    f_scalars: npt.NDArray[np.float64],
    f_biquads: npt.NDArray[np.float64],
    lim_fstate: npt.NDArray[np.float64],
) -> None:
    flush_state_array(p_biquads)
    flush_state_array(phase_rot_z1)
    for i in range(4):
        mono_bass_side[i] = flush_denormal(mono_bass_side[i])
    for u in range(2):
        bass_tu[u, BT_FAST_SQ] = flush_denormal(bass_tu[u, BT_FAST_SQ])
        bass_tu[u, BT_SLOW_SQ] = flush_denormal(bass_tu[u, BT_SLOW_SQ])
        bass_tu[u, BT_ENV] = flush_denormal(bass_tu[u, BT_ENV])
    _update_eq_skip_mask(eq_is_id, p_biquads, pi)
    flush_state_array(r128_biquads)
    r128_f[0, R128F_MOM_EMA] = flush_denormal(r128_f[0, R128F_MOM_EMA])
    r128_f[1, R128F_MOM_EMA] = flush_denormal(r128_f[1, R128F_MOM_EMA])
    ps[PS_PRE_TRIM_LUFS_PWR] = flush_denormal(ps[PS_PRE_TRIM_LUFS_PWR])
    final_stage_flush_denormals(f_scalars, f_biquads, lim_fstate)


@njit(cache=True, inline="always", error_model="numpy")
def _update_transient_restorer(
    ds: npt.NDArray[np.float64],
    ps: npt.NDArray[np.float64],
    tr_bands: npt.NDArray[np.float64],
) -> None:
    amt = ds[DS_TR_NORM]
    max_b = 0.0
    for b in range(3):
        fast_sq = tr_bands[b, TR_FAST_SQ]
        med_sq = tr_bands[b, TR_MED_SQ]
        if amt < 0.005 or med_sq < _TR_MED_MINUS_48_PWR or fast_sq <= med_sq * _TR_SPIKE_HALF_DB_RATIO:
            desired = 0.0
        else:
            spike_db = _pwr_to_db(fast_sq / med_sq) - 0.5
            spike_db = min(spike_db, 6.0)
            long_sq = tr_bands[b, TR_LONG_SQ]
            long_sq = max(long_sq, 1e-12)
            pk = tr_bands[b, TR_PEAK_ENV]
            crest_db = _clamp(_pwr_to_db((pk * pk) / long_sq), 3.0, 24.0)
            squash = _clamp((13.5 - crest_db) * (1.0 / 7.5), 0.25, 1.0)
            desired = _clamp(spike_db * 0.72 * amt * squash, 0.0, 4.5)

        cur_b = tr_bands[b, TR_BOOST_DB]
        c = tr_bands[b, TR_ATT_C] if desired > cur_b else tr_bands[b, TR_REL_C]
        cur_b = c * cur_b + (1.0 - c) * desired
        tr_bands[b, TR_BOOST_DB] = cur_b
        next_lin = 1.0 if cur_b == 0.0 else _db_to_lin(cur_b)
        tr_bands[b, TR_GAIN_STEP] = (next_lin - tr_bands[b, TR_GAIN_LIN]) * (1.0 / float(CTRL_DECIM))
        max_b = max(max_b, cur_b)

    decayed = ps[PS_TR_PEAK_BOOST_DB] * ps[PS_TR_METER_DECAY]
    ps[PS_TR_PEAK_BOOST_DB] = max(decayed, max_b)


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _update_agc_control(
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    sm_f: npt.NDArray[np.float32],
    sm_u: npt.NDArray[np.int64],
    ds: npt.NDArray[np.float64],
) -> None:
    # Wideband falling-program detector (runs even when AGC is OFF for multiband upward hold)
    agc_in_db = _pwr_to_db(ps[PS_AGC_RMS_SQ])
    mom_db = _pwr_to_db(ps[PS_AGC_MOM_SQ])
    slow3s_db = _pwr_to_db(ps[PS_AGC_SLOW3S_SQ])
    ps[PS_LAST_AGC_MOM_DB] = mom_db
    freeze_db = float(sm_f[PF_AGC_FREEZE_DB])

    st_tick = int(pi[PI_AGC_SLOPE_TICK]) + 1
    if st_tick >= int(pi[PI_AGC_SLOPE_INTERVAL_TICKS]):
        pi[PI_AGC_SLOPE_TICK] = 0
        prev_db = ps[PS_AGC_SLOPE_PREV_DB]
        if prev_db > -90.0 and mom_db > -90.0:
            inst_slope = (mom_db - prev_db) * 5.0
            slp = 0.45 * ps[PS_AGC_SLOPE_DB_S] + 0.55 * inst_slope
            ps[PS_AGC_SLOPE_DB_S] = slp
            if slp < -1.35 and mom_db > freeze_db - 6.0:
                nc = int(pi[PI_AGC_SLOPE_NEG_COUNT])
                pi[PI_AGC_SLOPE_NEG_COUNT] = nc + 1 if nc < 255 else 255
            else:
                pi[PI_AGC_SLOPE_NEG_COUNT] = 0
        else:
            ps[PS_AGC_SLOPE_DB_S] = 0.0
            pi[PI_AGC_SLOPE_NEG_COUNT] = 0
        ps[PS_AGC_SLOPE_PREV_DB] = mom_db
    else:
        pi[PI_AGC_SLOPE_TICK] = st_tick

    sustained_drop = (mom_db < slow3s_db - 3.5) and (slow3s_db > freeze_db)
    cliff_drop = (
        (agc_in_db < mom_db - 4.5) and (agc_in_db < slow3s_db - 4.5) and (slow3s_db > freeze_db)
    )
    smooth_fade = (
        (ps[PS_AGC_SLOPE_DB_S] < -1.35)
        and (int(pi[PI_AGC_SLOPE_NEG_COUNT]) >= 2)
        and (mom_db < slow3s_db - 1.0)
        and (mom_db > freeze_db - 6.0)
    )
    if sustained_drop or cliff_drop or smooth_fade:
        pi[PI_FALLING_ACTIVE] = 1
        pi[PI_FALLING_HOLD_TICKS] = pi[PI_FALLING_HOLD_RESET_TICKS]
    elif pi[PI_FALLING_ACTIVE] != 0:
        if pi[PI_FALLING_HOLD_TICKS] > 0:
            pi[PI_FALLING_HOLD_TICKS] -= 1
        recovered = (mom_db >= slow3s_db - 1.5) and (ps[PS_AGC_SLOPE_DB_S] > -0.5)
        if pi[PI_FALLING_HOLD_TICKS] == 0 and (recovered or slow3s_db <= freeze_db):
            pi[PI_FALLING_ACTIVE] = 0

    if sm_u[PU_AGC] == 0:
        bc = ps[PS_AGC_BYPASS_C]
        if ps[PS_AGC_GAIN_DB] != 0.0:
            g = ps[PS_AGC_GAIN_DB] * bc
            if abs(g) < 1e-4:
                ps[PS_AGC_GAIN_DB] = 0.0
                ps[PS_AGC_GAIN_LIN] = 1.0
            else:
                ps[PS_AGC_GAIN_DB] = g
                ps[PS_AGC_GAIN_LIN] = _db_to_lin(g)
        if ps[PS_AGC_BASS_GAIN_DB] != 0.0:
            gb = ps[PS_AGC_BASS_GAIN_DB] * bc
            if abs(gb) < 1e-4:
                ps[PS_AGC_BASS_GAIN_DB] = 0.0
                ps[PS_AGC_BASS_GAIN_LIN] = 1.0
            else:
                ps[PS_AGC_BASS_GAIN_DB] = gb
                ps[PS_AGC_BASS_GAIN_LIN] = _db_to_lin(gb)
        return

    fast_db = _pwr_to_db(ps[PS_AGC_FAST_SQ])
    freeze_open_db = freeze_db + 2.5
    slow_gate_db = float(sm_f[PF_AGC_GATE_SLOW_DB])

    if pi[PI_AGC_FREEZE_OPEN] != 0:
        if fast_db < freeze_db:
            pi[PI_AGC_FREEZE_OPEN] = 0
    elif fast_db > freeze_open_db and agc_in_db > freeze_db:
        pi[PI_AGC_FREEZE_OPEN] = 1

    if fast_db >= slow_gate_db:
        pi[PI_AGC_GATE_HOLD_TICKS] = int(ds[DS_AGC_PERSIST_TICKS])
        pi[PI_AGC_SLOW_GATE_ACTIVE] = 0
    elif pi[PI_AGC_GATE_HOLD_TICKS] > 0:
        pi[PI_AGC_GATE_HOLD_TICKS] -= 1
        pi[PI_AGC_SLOW_GATE_ACTIVE] = 0
    else:
        pi[PI_AGC_SLOW_GATE_ACTIVE] = 1

    agc_target_db = ds[DS_AGC_TARGET_DB]
    agc_bass_target_db = ds[DS_AGC_BASS_TARGET_DB]

    if pi[PI_AGC_FREEZE_OPEN] != 0:
        pi[PI_AGC_SILENCE_TICKS] = 0
        raw_err = (agc_target_db - agc_in_db) * ds[DS_AGC_STRENGTH]
        desired_db = _clamp(raw_err, ds[DS_AGC_MAX_CUT_DB], ds[DS_AGC_MAX_BOOST_DB])
        freeze_up = (pi[PI_FALLING_ACTIVE] != 0) or (fast_db < agc_in_db - 3.5)

        cur_g = ps[PS_AGC_GAIN_DB]
        if not (freeze_up and desired_db > cur_g):
            in_win = abs((agc_in_db + cur_g) - agc_target_db) < 2.5
            if desired_db < cur_g:
                c = ds[DS_AGC_ATT_IN] if in_win else ds[DS_AGC_ATT_OUT]
            elif pi[PI_AGC_SLOW_GATE_ACTIVE] != 0:
                c = ds[DS_AGC_REL_SLOW_GATE]
            elif in_win:
                c = ds[DS_AGC_REL_IN]
            else:
                c = ds[DS_AGC_REL_OUT]
            cur_g = c * cur_g + (1.0 - c) * desired_db
            ps[PS_AGC_GAIN_DB] = cur_g
            ps[PS_AGC_GAIN_LIN] = _db_to_lin(cur_g)

        cpl = ds[DS_AGC_BASS_COUPLING]
        if cpl > 0.995:
            desired_bass = ps[PS_AGC_GAIN_DB]
        else:
            bass_in_db = _pwr_to_db(ps[PS_AGC_BASS_RMS_SQ])
            if bass_in_db < freeze_db - 4.0:
                desired_bass = ps[PS_AGC_GAIN_DB]
            else:
                indep = _clamp(
                    (agc_bass_target_db - bass_in_db) * ds[DS_AGC_STRENGTH],
                    ds[DS_AGC_MAX_CUT_DB],
                    ds[DS_AGC_MAX_BOOST_DB],
                )
                blended = cpl * ps[PS_AGC_GAIN_DB] + (1.0 - cpl) * indep
                max_delta = (1.0 - cpl) * 6.0
                desired_bass = _clamp(
                    _clamp(blended, ps[PS_AGC_GAIN_DB] - max_delta, ps[PS_AGC_GAIN_DB] + max_delta),
                    ds[DS_AGC_MAX_CUT_DB],
                    ds[DS_AGC_MAX_BOOST_DB],
                )

        cur_bg = ps[PS_AGC_BASS_GAIN_DB]
        if not (freeze_up and desired_bass > cur_bg):
            if desired_bass < cur_bg:
                cb = ds[DS_AGC_ATT_OUT]
            elif pi[PI_AGC_SLOW_GATE_ACTIVE] != 0:
                cb = ds[DS_AGC_REL_SLOW_GATE]
            else:
                cb = ds[DS_AGC_REL_IN]
            cur_bg = cb * cur_bg + (1.0 - cb) * desired_bass
            ps[PS_AGC_BASS_GAIN_DB] = cur_bg
            ps[PS_AGC_BASS_GAIN_LIN] = _db_to_lin(cur_bg)
    else:
        pi[PI_AGC_SILENCE_TICKS] += 1
        if pi[PI_AGC_SILENCE_TICKS] > pi[PI_AGC_SILENCE_RELAX_TICKS]:
            rc = ds[DS_AGC_RELAX_C]
            if abs(ps[PS_AGC_GAIN_DB]) > 1e-4:
                g = ps[PS_AGC_GAIN_DB] * rc
                if abs(g) < 1e-4:
                    ps[PS_AGC_GAIN_DB] = 0.0
                    ps[PS_AGC_GAIN_LIN] = 1.0
                else:
                    ps[PS_AGC_GAIN_DB] = g
                    ps[PS_AGC_GAIN_LIN] = _db_to_lin(g)
            if abs(ps[PS_AGC_BASS_GAIN_DB]) > 1e-4:
                gb = ps[PS_AGC_BASS_GAIN_DB] * rc
                if abs(gb) < 1e-4:
                    ps[PS_AGC_BASS_GAIN_DB] = 0.0
                    ps[PS_AGC_BASS_GAIN_LIN] = 1.0
                else:
                    ps[PS_AGC_BASS_GAIN_DB] = gb
                    ps[PS_AGC_BASS_GAIN_LIN] = _db_to_lin(gb)


@njit(cache=True, inline="always", error_model="numpy")
def _update_wb1_control(ps: npt.NDArray[np.float64], ds: npt.NDArray[np.float64]) -> None:
    if ds[DS_WB1_NORM] < 0.005:
        if ps[PS_WB1_GAIN_DB] != 0.0:
            g = ps[PS_WB1_GAIN_DB] * ds[DS_WB1_REL_C_FAST]
            if abs(g) < 1e-4:
                ps[PS_WB1_GAIN_DB] = 0.0
                ps[PS_WB1_GAIN_LIN] = 1.0
            else:
                ps[PS_WB1_GAIN_DB] = g
                ps[PS_WB1_GAIN_LIN] = _db_to_lin(g)
        else:
            ps[PS_WB1_GAIN_LIN] = 1.0
        return

    rms_sq = ps[PS_WB1_RMS_SQ]
    if rms_sq > ds[DS_WB1_THRESH_PWR]:
        lvl = _pwr_to_db(rms_sq)
        desired = _clamp((ds[DS_WB1_THRESH_DB] - lvl) * ds[DS_WB1_SLOPE], ds[DS_WB1_MAX_CUT_DB], 0.0)
    else:
        desired = 0.0
    cur = ps[PS_WB1_GAIN_DB]
    if desired < cur:
        c = ds[DS_WB1_ATT_C]
    else:
        depth = _clamp(-cur * 0.2, 0.0, 1.0) * ds[DS_PROG_REL_NORM]
        c = ds[DS_WB1_REL_C_BASE] * (1.0 - depth) + ds[DS_WB1_REL_C_FAST] * depth
    cur = c * cur + (1.0 - c) * desired
    ps[PS_WB1_GAIN_DB] = cur
    ps[PS_WB1_GAIN_LIN] = _db_to_lin(cur) * ds[DS_WB1_MAKEUP_LIN]


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _update_multiband_and_stereo_control(
    post_agc_wb_db: float,
    falling: bool,
    ps: npt.NDArray[np.float64],
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    d_stereo_tgt: npt.NDArray[np.float64],
    bands: npt.NDArray[np.float64],
    band_half_sg_m1: npt.NDArray[np.float64],
    stereo_bands: npt.NDArray[np.float64],
    coupled_scratch: npt.NDArray[np.float64],
    gate_scratch: npt.NDArray[np.float64],
) -> None:
    mb_slope = ds[DS_MB_SLOPE]
    mb_active = mb_slope >= 1e-4
    for b in range(NUM_BANDS):
        coupled_scratch[b] = 0.0
        gate_scratch[b] = 0.0

    if mb_active:
        wb_up_taper = 1.0 - _clamp(
            (ds[DS_AGC_TARGET_DB] - 6.0 - post_agc_wb_db) * (1.0 / 18.0), 0.0, 0.75
        )
        eff_mb_up_limit = ds[DS_MB_UP_LIMIT] * wb_up_taper
        ng_base = ds[DS_NG_BASE_DB]
        ng_depth = ds[DS_NG_DEPTH_DB]
        mb_max_cut = ds[DS_MB_MAX_CUT_DB]

        for b in range(NUM_BANDS):
            level_db = _pwr_to_db(bands[b, BS_RMS_SQ])
            exp_thresh = ng_base + _BAND_NG_REL_DB[b]
            if level_db < exp_thresh:
                coupled_scratch[b] = 0.0
                below = exp_thresh - level_db
                below = min(below, 24.0)
                ga = below * 0.65
                gate_scratch[b] = -(min(ga, ng_depth))
            else:
                up_taper = _clamp((level_db - exp_thresh) * (1.0 / 12.0), 0.0, 1.0)
                delta_db = d_bands[b, DB_TARGET_DB] - level_db
                coupled_scratch[b] = _clamp(
                    delta_db * mb_slope, mb_max_cut, eff_mb_up_limit * up_taper
                )

        cpl = ds[DS_COUPLING_NORM]
        if cpl > 0.001:
            bass_mean = 0.5 * (coupled_scratch[0] + coupled_scratch[1])
            upper_mean = (
                coupled_scratch[2]
                + coupled_scratch[3]
                + coupled_scratch[4]
                + coupled_scratch[5]
                + coupled_scratch[6]
            ) * 0.2
            mean_pull = 0.22 * cpl
            coupled_scratch[0] += (bass_mean - coupled_scratch[0]) * mean_pull
            coupled_scratch[1] += (bass_mean - coupled_scratch[1]) * mean_pull
            for b in range(2, NUM_BANDS):
                coupled_scratch[b] += (upper_mean - coupled_scratch[b]) * mean_pull

            max_step = 14.0 - 11.5 * cpl
            max_step_b2 = max(6.0, max_step)
            for b in range(1, NUM_BANDS):
                step = max_step_b2 if b == 2 else max_step
                diff = coupled_scratch[b] - coupled_scratch[b - 1]
                if diff > step:
                    excess = (diff - step) * 0.5
                    if b == 2:
                        coupled_scratch[b - 1] += excess
                    else:
                        coupled_scratch[b] -= excess
                        coupled_scratch[b - 1] += excess
                elif diff < -step:
                    excess = (-step - diff) * 0.5
                    coupled_scratch[b] += excess
                    coupled_scratch[b - 1] -= excess
            for b in range(NUM_BANDS - 1, 0, -1):
                step = max_step_b2 if b == 2 else max_step
                diff = coupled_scratch[b] - coupled_scratch[b - 1]
                if diff > step:
                    excess = (diff - step) * 0.5
                    if b == 2:
                        coupled_scratch[b - 1] += excess
                    else:
                        coupled_scratch[b] -= excess
                        coupled_scratch[b - 1] += excess
                elif diff < -step:
                    excess = (-step - diff) * 0.5
                    coupled_scratch[b] += excess
                    coupled_scratch[b - 1] -= excess

    prog_rel = ds[DS_PROG_REL_NORM]
    mb_up_rel = ds[DS_MB_UP_REL_C]
    inv_decim = 1.0 / float(CTRL_DECIM)

    for b in range(NUM_BANDS):
        target_g = coupled_scratch[b]
        comp_db = bands[b, BS_COMP_DB]
        if target_g < comp_db:
            c = d_bands[b, DB_ATT_C]
            comp_db = c * comp_db + (1.0 - c) * target_g
        elif comp_db < 0.0:
            step_target = (min(target_g, 0.0)) if (mb_active and falling) else target_g
            st_cl = min(step_target, 0.0)
            d1 = -comp_db * 0.1
            d2 = (st_cl - comp_db) * (1.0 / 6.0)
            depth = _clamp(max(d2, d1), 0.0, 1.0) * prog_rel
            c = d_bands[b, DB_REL_BASE] * (1.0 - depth) + d_bands[b, DB_REL_FAST] * depth
            nxt = c * comp_db + (1.0 - c) * step_target
            comp_db = 0.0 if (mb_active and target_g > 0.0 and nxt >= 0.0) else nxt
        elif mb_active and falling:
            pass
        elif mb_active:
            comp_db = mb_up_rel * comp_db + (1.0 - mb_up_rel) * target_g
        else:
            c = d_bands[b, DB_REL_FAST]
            comp_db = c * comp_db + (1.0 - c) * target_g
        bands[b, BS_COMP_DB] = comp_db

        g_tgt = gate_scratch[b]
        g_cur = bands[b, BS_GATE_DB]
        gc = d_bands[b, DB_REL_BASE] if g_tgt < g_cur else d_bands[b, DB_ATT_C]
        g_cur = gc * g_cur + (1.0 - gc) * g_tgt
        bands[b, BS_GATE_DB] = g_cur

        sum_db = comp_db + g_cur
        next_lin = 1.0 if sum_db == 0.0 else _db_to_lin(sum_db)
        bands[b, BS_COMP_STEP] = (next_lin - bands[b, BS_COMP_LIN]) * inv_decim

    # Stage 8b: Low-band mono collapse (Bands 1..2) + adaptive stereo imaging (Bands 3..7)
    st_en = ds[DS_STEREO_ENABLED] != 0.0
    ws = ds[DS_STEREO_WIDTH_SCALE]
    low_side_tgt = _clamp(ws, 0.0, 1.0) if st_en else 1.0
    lc = ps[PS_LOW_BANDS_SIDE_COEFF]
    low_sg = lc * ps[PS_LOW_BANDS_SIDE_GAIN] + (1.0 - lc) * low_side_tgt
    ps[PS_LOW_BANDS_SIDE_GAIN] = low_sg
    low_half = (0.5 * (low_sg - 1.0)) if abs(low_sg - 1.0) > 1e-4 else 0.0
    band_half_sg_m1[0] = low_half
    band_half_sg_m1[1] = low_half

    mono_floor_scale = _clamp(ws, 0.0, 1.0)
    eff_min = ds[DS_STEREO_MIN_GAIN] * mono_floor_scale
    st_max_gain = ds[DS_STEREO_MAX_GAIN]
    blend_strength = 0.65 + 0.35 * (1.0 - mono_floor_scale)
    width_allow = _clamp(ws * (1.0 / 0.35), 0.0, 1.0)
    preserve_pan = ds[DS_STEREO_PRESERVE_PAN] != 0.0

    for sb in range(NUM_STEREO_BANDS):
        if st_en:
            if ws < 1e-4:
                tgt_sg = 0.0
            else:
                ll = stereo_bands[sb, SB_LL_SQ]
                rr = stereo_bands[sb, SB_RR_SQ]
                lr_cov = stereo_bands[sb, SB_LR_COV]
                m_sq = 0.25 * (ll + rr + 2.0 * lr_cov)
                m_rms = math.sqrt(m_sq) if m_sq > 0.0 else 0.0
                s_rms = math.sqrt(stereo_bands[sb, SB_SIDE_SQ])
                if m_rms < 1e-5:
                    tgt_sg = eff_min if s_rms > 1e-6 else mono_floor_scale
                else:
                    m_safe = m_rms + 1e-9
                    if s_rms < 1e-6 * m_safe:
                        tgt_sg = mono_floor_scale
                    else:
                        desired = (d_stereo_tgt[sb] * m_safe) / s_rms
                        blended = 1.0 + blend_strength * (desired - 1.0)
                        clamped = _clamp(blended, eff_min, st_max_gain)
                        if preserve_pan:
                            ll_rr = ll * rr
                            not_antiphase = (
                                lr_cov >= 0.0
                                or ll_rr <= 1e-24
                                or (lr_cov * lr_cov) <= 0.0025 * ll_rr
                            )
                            if not_antiphase:
                                diff_lr = abs(ll - rr)
                                denom_lr = ll + rr + 1e-12
                                if diff_lr > 0.35 * denom_lr:
                                    lr_bal = diff_lr / denom_lr
                                    pan_dom = (
                                        _clamp((lr_bal - 0.35) * (1.0 / 0.45), 0.0, 1.0)
                                        * width_allow
                                    )
                                    clamped = 1.0 + (1.0 - pan_dom) * (clamped - 1.0)
                        if clamped > 1.0:
                            cur_ratio = s_rms / m_safe
                            conf = _clamp((cur_ratio - 0.015) * (1.0 / 0.060), 0.0, 1.0)
                            tgt_sg = 1.0 + conf * (clamped - 1.0)
                        else:
                            tgt_sg = clamped
        else:
            tgt_sg = 1.0

        gc = stereo_bands[sb, SB_GAIN_COEFF]
        sg = gc * stereo_bands[sb, SB_SIDE_GAIN] + (1.0 - gc) * tgt_sg
        stereo_bands[sb, SB_SIDE_GAIN] = sg
        band_half_sg_m1[sb + 2] = (0.5 * (sg - 1.0)) if abs(sg - 1.0) > 1e-4 else 0.0


@njit(cache=True, inline="always", error_model="numpy")
def _update_glue_control(ps: npt.NDArray[np.float64], ds: npt.NDArray[np.float64]) -> None:
    if ds[DS_GLUE_NORM] < 0.005:
        if ps[PS_GLUE_GAIN_DB] != 0.0:
            g = ps[PS_GLUE_GAIN_DB] * ds[DS_GLUE_REL_C_FAST]
            if abs(g) < 1e-4:
                ps[PS_GLUE_GAIN_DB] = 0.0
                ps[PS_GLUE_GAIN_LIN] = 1.0
            else:
                ps[PS_GLUE_GAIN_DB] = g
                ps[PS_GLUE_GAIN_LIN] = _db_to_lin(g)
        else:
            ps[PS_GLUE_GAIN_LIN] = 1.0
        return

    rms_sq = ps[PS_GLUE_RMS_SQ]
    if rms_sq > ds[DS_GLUE_THRESH_PWR]:
        lvl = _pwr_to_db(rms_sq)
        desired = _clamp(
            (ds[DS_GLUE_THRESH_DB] - lvl) * ds[DS_GLUE_SLOPE], ds[DS_GLUE_MAX_CUT_DB], 0.0
        )
    else:
        desired = 0.0
    cur = ps[PS_GLUE_GAIN_DB]
    if desired < cur:
        c = ds[DS_GLUE_ATT_C]
    else:
        depth = _clamp(-cur * 0.2, 0.0, 1.0) * ds[DS_PROG_REL_NORM]
        c = ds[DS_GLUE_REL_C_BASE] * (1.0 - depth) + ds[DS_GLUE_REL_C_FAST] * depth
    cur = c * cur + (1.0 - c) * desired
    ps[PS_GLUE_GAIN_DB] = cur
    ps[PS_GLUE_GAIN_LIN] = _db_to_lin(cur) * ds[DS_GLUE_MAKEUP_LIN]


@njit(cache=True, inline="always", error_model="numpy")
def _tick_bass_transient_unit(
    u: int,
    l: float,
    r: float,
    amount: float,
    saturate_boost: bool,
    p_biquads: npt.NDArray[np.float64],
    bass_tu: npt.NDArray[np.float64],
) -> tuple[float, float]:
    base = 19 + u * 2
    hl, hr = tick_biquad(
        p_biquads,
        base,
        l,
        r,
        bass_tu[u, BT_HP_B0],
        bass_tu[u, BT_HP_B1],
        bass_tu[u, BT_HP_B2],
        bass_tu[u, BT_HP_A1],
        bass_tu[u, BT_HP_A2],
    )
    bl, br = tick_biquad(
        p_biquads,
        base + 1,
        hl,
        hr,
        bass_tu[u, BT_LP_B0],
        bass_tu[u, BT_LP_B1],
        bass_tu[u, BT_LP_B2],
        bass_tu[u, BT_LP_A1],
        bass_tu[u, BT_LP_A2],
    )
    pwr = 0.5 * (bl * bl + br * br)
    fast_sq = bass_tu[u, BT_FAST_SQ] + bass_tu[u, BT_FAST_ALPHA] * (pwr - bass_tu[u, BT_FAST_SQ])
    slow_sq = bass_tu[u, BT_SLOW_SQ] + bass_tu[u, BT_SLOW_ALPHA] * (pwr - bass_tu[u, BT_SLOW_SQ])
    bass_tu[u, BT_FAST_SQ] = fast_sq
    bass_tu[u, BT_SLOW_SQ] = slow_sq

    if slow_sq > 1e-9 and fast_sq > slow_sq * 1.15:
        target = _clamp(math.sqrt(fast_sq / slow_sq) - 1.07, 0.0, 2.2)
    else:
        target = 0.0
    env = bass_tu[u, BT_ENV]
    a = bass_tu[u, BT_ATT_ALPHA] if target > env else bass_tu[u, BT_REL_ALPHA]
    env += a * (target - env)
    bass_tu[u, BT_ENV] = env

    gain = env * amount
    if gain <= 1e-5:
        return 0.0, 0.0
    if saturate_boost:
        sl = bl * gain
        sr = br * gain
        return sl / math.sqrt(1.0 + 0.65 * sl * sl), sr / math.sqrt(1.0 + 0.65 * sr * sr)
    return bl * gain, br * gain


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _stages_1_to_3_block(
    buf: npt.NDArray[np.float32],
    pos: int,
    n: int,
    gains_varying: bool,
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    tu: npt.NDArray[np.int64],
    dry_delay: npt.NDArray[np.float64],
    p_biquads: npt.NDArray[np.float64],
    sub_hp_c: npt.NDArray[np.float64],
    phase_rot_z1: npt.NDArray[np.float64],
    phase_rot_c: npt.NDArray[np.float64],
    mono_bass_c: npt.NDArray[np.float64],
    mono_bass_side: npt.NDArray[np.float64],
    k_shelf_c: npt.NDArray[np.float64],
    k_rlb_a: npt.NDArray[np.float64],
    r128_biquads: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    r128_int_counts: npt.NDArray[np.int64],
    r128_int_pwr: npt.NDArray[np.float64],
    r128_lra_counts: npt.NDArray[np.int64],
    r128_lra_pwr: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_dry: npt.NDArray[np.float64],
    blk_wet: npt.NDArray[np.float64],
    blk_in_mom: npt.NDArray[np.float64],
) -> None:
    """Input metering + Input R128 + Dry PDC delay + Stages 1-3 over <=64 samples."""
    d_len = dry_delay.shape[0]
    d_idx = int(pi[PI_DRY_DELAY_IDX])
    m_alpha = ps[PS_METER_ALPHA]
    pk_dec = ps[PS_METER_PK_DECAY]
    in_rms = ps[PS_METER_IN_RMS_SQ]
    in_pkl = ps[PS_METER_IN_PK_L]
    in_pkr = ps[PS_METER_IN_PK_R]
    in_g_const = ps[PS_SMOOTH_IN_GAIN]
    bm_mix_const = ps[PS_BASS_MONO_MIX]
    pr_en = tu[PU_PHASE_ROTATOR] != 0
    pr_mix = ps[PS_PHASE_ROT_MIX]
    pr_alpha = ps[PS_PARAM_SLEW_ALPHA]

    sh0, sh1, sh2 = sub_hp_c[0], sub_hp_c[1], sub_hp_c[2]
    mb0, mb1, mb2 = mono_bass_c[0], mono_bass_c[1], mono_bass_c[2]

    for i in range(n):
        raw_l = float(buf[pos + i, 0])
        raw_r = float(buf[pos + i, 1])
        if not (abs(raw_l) <= 100.0 and abs(raw_r) <= 100.0):
            raw_l = _clamp(raw_l, -100.0, 100.0) if math.isfinite(raw_l) else 0.0
            raw_r = _clamp(raw_r, -100.0, 100.0) if math.isfinite(raw_r) else 0.0

        in_pwr = 0.5 * (raw_l * raw_l + raw_r * raw_r)
        in_rms += m_alpha * (in_pwr - in_rms)
        il_d = in_pkl * pk_dec
        ir_d = in_pkr * pk_dec
        al = abs(raw_l)
        ar = abs(raw_r)
        in_pkl = max(il_d, al)
        in_pkr = max(ir_d, ar)

        _r128_process(
            0,
            raw_l,
            raw_r,
            r128_biquads,
            k_shelf_c,
            k_rlb_a,
            r128_f,
            r128_i,
            r128_blocks,
            r128_int_counts,
            r128_int_pwr,
            r128_lra_counts,
            r128_lra_pwr,
        )
        blk_in_mom[i] = r128_f[0, R128F_MOM_EMA]

        blk_dry[i, 0] = dry_delay[d_idx, 0]
        blk_dry[i, 1] = dry_delay[d_idx, 1]
        dry_delay[d_idx, 0] = raw_l
        dry_delay[d_idx, 1] = raw_r
        d_idx += 1
        if d_idx == d_len:
            d_idx = 0

        in_g = blk_gains[i, 0] if gains_varying else in_g_const
        l, r = tick_hp2(p_biquads, 0, raw_l * in_g, raw_r * in_g, sh0, sh1, sh2)

        if pr_en or pr_mix > 1e-4:
            tgt_rm = 1.0 if pr_en else 0.0
            pr_mix += pr_alpha * (tgt_rm - pr_mix)
            if pr_mix <= 1e-4 and (not pr_en):
                pr_mix = 0.0
                for k in range(4):
                    phase_rot_z1[k, 0] = 0.0
                    phase_rot_z1[k, 1] = 0.0
            else:
                rot_l, rot_r = tick_phase_rotator(phase_rot_z1, phase_rot_c, l, r)
                if pr_mix > 0.9999:
                    l, r = rot_l, rot_r
                else:
                    l += pr_mix * (rot_l - l)
                    r += pr_mix * (rot_r - r)

        bm_mix = blk_gains[i, 1] if gains_varying else bm_mix_const
        l, r = tick_mono_bass(p_biquads, 1, mono_bass_side, l, r, mb0, mb1, mb2, bm_mix)
        blk_wet[i, 0] = l
        blk_wet[i, 1] = r

    pi[PI_DRY_DELAY_IDX] = d_idx
    ps[PS_METER_IN_RMS_SQ] = in_rms
    ps[PS_METER_IN_PK_L] = in_pkl
    ps[PS_METER_IN_PK_R] = in_pkr
    ps[PS_PHASE_ROT_MIX] = pr_mix


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _stages_4_to_7_block(
    ctr0: int,
    n: int,
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    sm_f: npt.NDArray[np.float32],
    sm_u: npt.NDArray[np.int64],
    ds: npt.NDArray[np.float64],
    p_biquads: npt.NDArray[np.float64],
    tr_bands: npt.NDArray[np.float64],
    agc_split_c: npt.NDArray[np.float64],
    agc_sc_hp_c: npt.NDArray[np.float64],
    agc_sc_sh_c: npt.NDArray[np.float64],
    eq_coeffs: npt.NDArray[np.float64],
    bass_tu: npt.NDArray[np.float64],
    warmth_in_c: npt.NDArray[np.float64],
    warmth_hp_c: npt.NDArray[np.float64],
    warmth_lp_c: npt.NDArray[np.float64],
    wb1_sc_hp_c: npt.NDArray[np.float64],
    wb1_sc_sh_c: npt.NDArray[np.float64],
    blk_tr_l: npt.NDArray[np.float64],
    blk_tr_r: npt.NDArray[np.float64],
    blk_wet: npt.NDArray[np.float64],
    blk_falling: npt.NDArray[np.int64],
    blk_post_agc_wb: npt.NDArray[np.float64],
) -> None:
    """Stages 4-7 (Transient Restorer + 2-Band AGC + Tone/Bass/Warmth + WB1 Glue)."""
    eq_skip = int(pi[PI_EQ_SKIP_MASK])
    impact = ds[DS_BASS_IMPACT_NORM]
    punch = ds[DS_BASS_PUNCH_NORM]
    warmth = ds[DS_BASS_WARMTH_NORM]

    agc_hp0, agc_hp1, agc_hp2 = agc_sc_hp_c[0], agc_sc_hp_c[1], agc_sc_hp_c[2]
    agc_sh0, agc_sh1, agc_sh2, agc_sh3, agc_sh4 = (
        agc_sc_sh_c[0],
        agc_sc_sh_c[1],
        agc_sc_sh_c[2],
        agc_sc_sh_c[3],
        agc_sc_sh_c[4],
    )
    as0, as1, as2 = agc_split_c[0], agc_split_c[1], agc_split_c[2]
    w1_hp0, w1_hp1, w1_hp2 = wb1_sc_hp_c[0], wb1_sc_hp_c[1], wb1_sc_hp_c[2]
    w1_sh0, w1_sh1, w1_sh2, w1_sh3, w1_sh4 = (
        wb1_sc_sh_c[0],
        wb1_sc_sh_c[1],
        wb1_sc_sh_c[2],
        wb1_sc_sh_c[3],
        wb1_sc_sh_c[4],
    )
    a_rms_a = ps[PS_AGC_RMS_ALPHA]
    a_fast_a = ps[PS_AGC_FAST_ALPHA]
    a_mom_a = ps[PS_AGC_MOM_ALPHA]
    a_s3_a = ps[PS_AGC_SLOW3S_ALPHA]
    a_bass_a = ps[PS_AGC_BASS_RMS_ALPHA]
    w1_rms_a = ps[PS_WB1_RMS_ALPHA]

    for i in range(n):
        ctrl_tick = ((ctr0 + i) & (CTRL_DECIM - 1)) == 0

        # STAGE 4: Transient Restorer
        t0l, t0r = blk_tr_l[i, 0], blk_tr_r[i, 0]
        t1l, t1r = blk_tr_l[i, 1], blk_tr_r[i, 1]
        t2l, t2r = blk_tr_l[i, 2], blk_tr_r[i, 2]
        for b in range(3):
            bl = blk_tr_l[i, b]
            br = blk_tr_r[i, b]
            pwr = 0.5 * (bl * bl + br * br)
            pk = max(abs(bl), abs(br))
            tr_bands[b, TR_FAST_SQ] += tr_bands[b, TR_FAST_ALPHA] * (pwr - tr_bands[b, TR_FAST_SQ])
            tr_bands[b, TR_MED_SQ] += tr_bands[b, TR_MED_ALPHA] * (pwr - tr_bands[b, TR_MED_SQ])
            tr_bands[b, TR_LONG_SQ] += tr_bands[b, TR_LONG_ALPHA] * (pwr - tr_bands[b, TR_LONG_SQ])
            dec_pk = tr_bands[b, TR_PEAK_ENV] * tr_bands[b, TR_PEAK_REL_C]
            tr_bands[b, TR_PEAK_ENV] = max(dec_pk, pk)
        if ctrl_tick:
            _update_transient_restorer(ds, ps, tr_bands)
        g0 = tr_bands[0, TR_GAIN_LIN] + tr_bands[0, TR_GAIN_STEP]
        g1 = tr_bands[1, TR_GAIN_LIN] + tr_bands[1, TR_GAIN_STEP]
        g2 = tr_bands[2, TR_GAIN_LIN] + tr_bands[2, TR_GAIN_STEP]
        tr_bands[0, TR_GAIN_LIN] = g0
        tr_bands[1, TR_GAIN_LIN] = g1
        tr_bands[2, TR_GAIN_LIN] = g2
        l = t0l * g0 + t1l * g1 + t2l * g2
        r = t0r * g0 + t1r * g1 + t2r * g2

        # STAGE 5: Two-Band Gated Wideband AGC
        sc_l, sc_r = tick_sidechain_weight(
            p_biquads,
            12,
            l,
            r,
            agc_hp0,
            agc_hp1,
            agc_hp2,
            agc_sh0,
            agc_sh1,
            agc_sh2,
            agc_sh3,
            agc_sh4,
        )
        agc_pwr = 0.5 * (sc_l * sc_l + sc_r * sc_r)
        ps[PS_AGC_RMS_SQ] += a_rms_a * (agc_pwr - ps[PS_AGC_RMS_SQ])
        ps[PS_AGC_FAST_SQ] += a_fast_a * (agc_pwr - ps[PS_AGC_FAST_SQ])
        ps[PS_AGC_MOM_SQ] += a_mom_a * (agc_pwr - ps[PS_AGC_MOM_SQ])
        ps[PS_AGC_SLOW3S_SQ] += a_s3_a * (agc_pwr - ps[PS_AGC_SLOW3S_SQ])

        alo_l, alo_r, aap_l, aap_r = tick_lr4_split_lp_ap(p_biquads, 9, l, r, as0, as1, as2)
        agc_bass_pwr = 0.5 * (alo_l * alo_l + alo_r * alo_r)
        ps[PS_AGC_BASS_RMS_SQ] += a_bass_a * (agc_bass_pwr - ps[PS_AGC_BASS_RMS_SQ])
        if ctrl_tick:
            _update_agc_control(ps, pi, sm_f, sm_u, ds)
        blk_falling[i] = pi[PI_FALLING_ACTIVE]
        blk_post_agc_wb[i] = ps[PS_LAST_AGC_MOM_DB] + ps[PS_AGC_GAIN_DB]
        g_hi = ps[PS_AGC_GAIN_LIN]
        g_delta = ps[PS_AGC_BASS_GAIN_LIN] - g_hi
        l = aap_l * g_hi + alo_l * g_delta
        r = aap_r * g_hi + alo_r * g_delta

        # STAGE 6: 4-Zone Tone EQ + Bass Impact/Punch + Harmonic Warmth
        for k in range(4):
            if (eq_skip & (1 << k)) == 0:
                l, r = tick_biquad(
                    p_biquads,
                    15 + k,
                    l,
                    r,
                    eq_coeffs[k, 0],
                    eq_coeffs[k, 1],
                    eq_coeffs[k, 2],
                    eq_coeffs[k, 3],
                    eq_coeffs[k, 4],
                )
        if impact > 0.005:
            il, ir = _tick_bass_transient_unit(0, l, r, 0.45 * impact, False, p_biquads, bass_tu)
            l += il
            r += ir
        if punch > 0.005:
            pl, pr = _tick_bass_transient_unit(1, l, r, 0.52 * punch, True, p_biquads, bass_tu)
            l += pl
            r += pr
        if warmth > 1e-4:
            pi[PI_WARMTH_WAS_ACTIVE] = 1
            sub_l, sub_r = tick_biquad(
                p_biquads,
                23,
                l,
                r,
                warmth_in_c[0],
                warmth_in_c[1],
                warmth_in_c[2],
                warmth_in_c[3],
                warmth_in_c[4],
            )
            xcl = math.tanh(sub_l * 1.8)
            xcr = math.tanh(sub_r * 1.8)
            gl = (0.55 + 0.45 * xcl) * (xcl * xcl)
            gr = (0.55 + 0.45 * xcr) * (xcr * xcr)
            h1l, h1r = tick_biquad(
                p_biquads,
                24,
                gl,
                gr,
                warmth_hp_c[0],
                warmth_hp_c[1],
                warmth_hp_c[2],
                warmth_hp_c[3],
                warmth_hp_c[4],
            )
            hl, hr = tick_lr4_lowpass(
                p_biquads, 25, h1l, h1r, warmth_lp_c[0], warmth_lp_c[1], warmth_lp_c[2]
            )
            amt = 0.22 * warmth
            l += hl * amt
            r += hr * amt
        elif pi[PI_WARMTH_WAS_ACTIVE] != 0:
            pi[PI_WARMTH_WAS_ACTIVE] = 0
            for idx in range(23, 27):
                p_biquads[idx, 0] = 0.0
                p_biquads[idx, 1] = 0.0
                p_biquads[idx, 2] = 0.0
                p_biquads[idx, 3] = 0.0

        # STAGE 7: WB1 Pre-Multiband Wideband Progressive Glue
        w1_l, w1_r = tick_sidechain_weight(
            p_biquads, 27, l, r, w1_hp0, w1_hp1, w1_hp2, w1_sh0, w1_sh1, w1_sh2, w1_sh3, w1_sh4
        )
        w1_pwr = 0.5 * (w1_l * w1_l + w1_r * w1_r)
        ps[PS_WB1_RMS_SQ] += w1_rms_a * (w1_pwr - ps[PS_WB1_RMS_SQ])
        if ctrl_tick:
            _update_wb1_control(ps, ds)
        w1_g = ps[PS_WB1_GAIN_LIN]
        blk_wet[i, 0] = l * w1_g
        blk_wet[i, 1] = r * w1_g


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _stages_8_to_9_block(
    ctr0: int,
    n: int,
    gains_varying: bool,
    ps: npt.NDArray[np.float64],
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    d_stereo_tgt: npt.NDArray[np.float64],
    sm_band_post_trim: npt.NDArray[np.float64],
    p_biquads: npt.NDArray[np.float64],
    bands: npt.NDArray[np.float64],
    band_half_sg_m1: npt.NDArray[np.float64],
    stereo_bands: npt.NDArray[np.float64],
    glue_sc_hp_c: npt.NDArray[np.float64],
    glue_sc_sh_c: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_post_aud: npt.NDArray[np.float64],
    blk_b_l: npt.NDArray[np.float64],
    blk_b_r: npt.NDArray[np.float64],
    blk_wet: npt.NDArray[np.float64],
    blk_falling: npt.NDArray[np.int64],
    blk_post_agc_wb: npt.NDArray[np.float64],
    coupled_scratch: npt.NDArray[np.float64],
    gate_scratch: npt.NDArray[np.float64],
) -> None:
    """Stages 8-9 (7-Band Dynamics + Multiband Stereo + WB2 Glue + Pre-Boost)."""
    g_hp0, g_hp1, g_hp2 = glue_sc_hp_c[0], glue_sc_hp_c[1], glue_sc_hp_c[2]
    g_sh0, g_sh1, g_sh2, g_sh3, g_sh4 = (
        glue_sc_sh_c[0],
        glue_sc_sh_c[1],
        glue_sc_sh_c[2],
        glue_sc_sh_c[3],
        glue_sc_sh_c[4],
    )
    glue_rms_a = ps[PS_GLUE_RMS_ALPHA]
    makeup_const = ps[PS_SMOOTH_MAKEUP]
    pre_boost_const = ps[PS_CACHED_PRE_BOOST]

    for i in range(n):
        ctrl_tick = ((ctr0 + i) & (CTRL_DECIM - 1)) == 0
        for b in range(NUM_BANDS):
            bl = blk_b_l[i, b]
            br = blk_b_r[i, b]
            bl2 = bl * bl
            br2 = br * br
            pwr = 0.5 * (bl2 + br2)
            bands[b, BS_RMS_SQ] += bands[b, BS_RMS_ALPHA] * (pwr - bands[b, BS_RMS_SQ])
            if b >= 2:
                sb = b - 2
                a = stereo_bands[sb, SB_RMS_ALPHA]
                side = 0.5 * (bl - br)
                stereo_bands[sb, SB_SIDE_SQ] += a * (side * side - stereo_bands[sb, SB_SIDE_SQ])
                stereo_bands[sb, SB_LL_SQ] += a * (bl2 - stereo_bands[sb, SB_LL_SQ])
                stereo_bands[sb, SB_RR_SQ] += a * (br2 - stereo_bands[sb, SB_RR_SQ])
                stereo_bands[sb, SB_LR_COV] += a * (bl * br - stereo_bands[sb, SB_LR_COV])

        if ctrl_tick:
            _update_multiband_and_stereo_control(
                blk_post_agc_wb[i],
                blk_falling[i] != 0,
                ps,
                ds,
                d_bands,
                d_stereo_tgt,
                bands,
                band_half_sg_m1,
                stereo_bands,
                coupled_scratch,
                gate_scratch,
            )

        sum_l = 0.0
        sum_r = 0.0
        for b in range(NUM_BANDS):
            cg = bands[b, BS_COMP_LIN] + bands[b, BS_COMP_STEP]
            bands[b, BS_COMP_LIN] = cg
            bl = blk_b_l[i, b] * cg
            br = blk_b_r[i, b] * cg

            ms_d = (bl - br) * band_half_sg_m1[b]
            bl += ms_d
            br -= ms_d

            if b != 3 and b != 4:
                p = max(bl * bl, br * br)
                lpa = bands[b, BS_LIM_PWR_ALPHA]
                lp1 = bands[b, BS_LIM_PWR1] + lpa * (p - bands[b, BS_LIM_PWR1])
                lp2 = bands[b, BS_LIM_PWR2] + lpa * (lp1 - bands[b, BS_LIM_PWR2])
                bands[b, BS_LIM_PWR1] = lp1
                bands[b, BS_LIM_PWR2] = lp2
                if lp2 > d_bands[b, DB_LIM_PWR_THRESH]:
                    desired_lim = d_bands[b, DB_LIM_DIV_SQRT_K] / math.sqrt(lp2)
                else:
                    desired_lim = 1.0
            else:
                lt = d_bands[b, DB_LIM_THRESH_LIN]
                bp = max(abs(bl), abs(br))
                desired_lim = (lt / bp) if (bp > lt and bp > 1e-12) else 1.0

            lg = bands[b, BS_LIM_GAIN]
            la = (
                d_bands[b, DB_LIM_ATT_ALPHA]
                if desired_lim < lg
                else d_bands[b, DB_LIM_REL_ALPHA]
            )
            lg += la * (desired_lim - lg)
            bands[b, BS_LIM_GAIN] = lg

            pa = blk_post_aud[i, b] if gains_varying else (
                sm_band_post_trim[b] * bands[b, BS_AUDITION_GAIN]
            )
            post = lg * pa
            sum_l += bl * post
            sum_r += br * post

        mk = blk_gains[i, 2] if gains_varying else makeup_const
        sum_l *= mk
        sum_r *= mk

        # STAGE 9: WB2 Post-Multiband Glue Compressor
        gsc_l, gsc_r = tick_sidechain_weight(
            p_biquads, 56, sum_l, sum_r, g_hp0, g_hp1, g_hp2, g_sh0, g_sh1, g_sh2, g_sh3, g_sh4
        )
        glue_pwr = 0.5 * (gsc_l * gsc_l + gsc_r * gsc_r)
        ps[PS_GLUE_RMS_SQ] += glue_rms_a * (glue_pwr - ps[PS_GLUE_RMS_SQ])
        if ctrl_tick:
            _update_glue_control(ps, ds)
        gg = ps[PS_GLUE_GAIN_LIN]
        pb = blk_gains[i, 3] if gains_varying else pre_boost_const
        scale = gg * pb
        blk_wet[i, 0] = sum_l * scale
        blk_wet[i, 1] = sum_r * scale


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _stages_post_11_block(
    buf: npt.NDArray[np.float32],
    pos: int,
    ctr0: int,
    n: int,
    gains_varying: bool,
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    tu: npt.NDArray[np.int64],
    sm_f: npt.NDArray[np.float32],
    sm_u: npt.NDArray[np.int64],
    p_biquads: npt.NDArray[np.float64],
    k_shelf_c: npt.NDArray[np.float64],
    k_rlb_a: npt.NDArray[np.float64],
    r128_biquads: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    r128_int_counts: npt.NDArray[np.int64],
    r128_int_pwr: npt.NDArray[np.float64],
    r128_lra_counts: npt.NDArray[np.int64],
    r128_lra_pwr: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_dry: npt.NDArray[np.float64],
    blk_out: npt.NDArray[np.float64],
    blk_in_mom: npt.NDArray[np.float64],
    blk_falling: npt.NDArray[np.int64],
) -> None:
    """Pre-trim K-weight + Target Lock / Auto-Gain + Output Trim/Mix + Output Metering/R128."""
    ks0, ks1, ks2, ks3, ks4 = k_shelf_c[0], k_shelf_c[1], k_shelf_c[2], k_shelf_c[3], k_shelf_c[4]
    kr0, kr1 = k_rlb_a[0], k_rlb_a[1]
    lufs_a = ps[PS_LUFS_ALPHA]
    m_alpha = ps[PS_METER_ALPHA]
    pk_dec = ps[PS_METER_PK_DECAY]
    ca = ps[PS_CORR_ALPHA]
    out_rms = ps[PS_METER_OUT_RMS_SQ]
    out_pkl = ps[PS_METER_OUT_PK_L]
    out_pkr = ps[PS_METER_OUT_PK_R]
    corr_ll = ps[PS_CORR_LL]
    corr_rr = ps[PS_CORR_RR]
    corr_lr = ps[PS_CORR_LR]
    total_out_const = ps[PS_CACHED_TOTAL_OUT_LIN]
    mix_const = ps[PS_BYPASS_MIX]
    audition_active = (int(tu[PU_BAND_MUTE_MASK]) | int(tu[PU_BAND_SOLO_MASK])) != 0
    target_lock_on = sm_u[PU_OUTPUT_TARGET_LOCK] != 0
    auto_gain_on = sm_u[PU_OUTPUT_AUTO_GAIN] != 0

    for i in range(n):
        ctrl_tick = ((ctr0 + i) & (CTRL_DECIM - 1)) == 0
        pre_trim_l = blk_out[i, 0]
        pre_trim_r = blk_out[i, 1]
        total_out_lin = blk_gains[i, 4] if gains_varying else total_out_const
        mix = blk_gains[i, 5] if gains_varying else mix_const

        synced_now = (mix > 0.9999) and (total_out_lin == 1.0)
        if pi[PI_OUT_R128_K_SYNCED] != 0 and (not synced_now):
            for j in range(4):
                r128_biquads[2, j] = p_biquads[59, j]
                r128_biquads[3, j] = p_biquads[60, j]
            pi[PI_OUT_R128_K_SYNCED] = 0

        psl, psr = tick_biquad(p_biquads, 59, pre_trim_l, pre_trim_r, ks0, ks1, ks2, ks3, ks4)
        pkl, pkr = tick_rlb_hp2(p_biquads, 60, psl, psr, kr0, kr1)
        z_pre = pkl * pkl + pkr * pkr
        ps[PS_PRE_TRIM_LUFS_PWR] += lufs_a * (z_pre - ps[PS_PRE_TRIM_LUFS_PWR])

        if ctrl_tick:
            in_mom_pwr = blk_in_mom[i]
            gate_open = False
            if (
                (not audition_active)
                and mix > 0.999
                and in_mom_pwr > _LUFS_MINUS_38_PWR
                and ps[PS_PRE_TRIM_LUFS_PWR] > _LUFS_MINUS_38_PWR
            ):
                in_cl = min(_LUFS_PLUS_12_PWR, in_mom_pwr)
                ag_w = ps[PS_OUT_AG_WEIGHT]
                ag_p = ps[PS_OUT_AG_IN_PWR]
                above_rel = (not (ag_w > 1e-4 and ag_p > 1e-15)) or (
                    in_cl * ag_w >= ag_p * _REL_GATE_MINUS_4_5_DB_PWR
                )
                if above_rel:
                    pi[PI_OUT_AG_BELOW_REL_TICKS] = 0
                    gate_open = True
                else:
                    pi[PI_OUT_AG_BELOW_REL_TICKS] += 1
                    if pi[PI_OUT_AG_BELOW_REL_TICKS] >= pi[PI_OUT_AG_REL_HOLD_TICKS]:
                        gate_open = True
            if gate_open:
                pc = ps[PS_OUT_AG_PWR_COEFF]
                ps[PS_OUT_AG_IN_PWR] = pc * ps[PS_OUT_AG_IN_PWR] + (1.0 - pc) * in_mom_pwr
                ps[PS_OUT_AG_WEIGHT] = pc * ps[PS_OUT_AG_WEIGHT] + (1.0 - pc)

            # Priority 1: Output Loudness Target Lock
            if target_lock_on:
                prev_db = ps[PS_TL_GAIN_DB]
                if (
                    (not audition_active)
                    and mix > 0.999
                    and in_mom_pwr > _LUFS_MINUS_42_PWR
                    and r128_f[1, R128F_MOM_EMA] > _LUFS_MINUS_42_PWR
                ):
                    target_lufs = float(sm_f[PF_OUTPUT_LUFS_TARGET_DB])
                    out_ctrl_lufs = (
                        r128_f[1, R128F_CTRL_LUFS]
                        if int(r128_i[1, R128I_BLOCKS_FILLED]) >= 4
                        else _r128_power_to_lufs(r128_f[1, R128F_MOM_EMA])
                    )
                    og = float(sm_f[PF_OUTPUT_GAIN_DB])
                    pre_out_lufs = out_ctrl_lufs - (min(0.0, og))
                    err_db = target_lufs - pre_out_lufs
                    if abs(err_db) > 0.15:
                        step = _clamp(
                            err_db * ps[PS_TL_INT_K], -ps[PS_TL_MAX_STEP], ps[PS_TL_MAX_STEP]
                        )
                        ps[PS_TL_GAIN_DB] = _clamp(prev_db + step, -18.0, 12.0)
                if ps[PS_TL_GAIN_DB] != prev_db:
                    g = ps[PS_TL_GAIN_DB]
                    ps[PS_TL_PRE_TGT] = _db_to_lin(g) if g > 0.0 else 1.0
                    ps[PS_TL_POST_TGT] = _db_to_lin(g) if g < 0.0 else 1.0
                    pi[PI_GAINS_SETTLED] = 0
            elif abs(ps[PS_TL_GAIN_DB]) > 1e-4:
                g = ps[PS_TL_GAIN_DB] * ps[PS_OUT_AUTO_SLEW_OFF]
                if abs(g) <= 1e-4:
                    ps[PS_TL_GAIN_DB] = 0.0
                    ps[PS_TL_PRE_TGT] = 1.0
                    ps[PS_TL_POST_TGT] = 1.0
                else:
                    ps[PS_TL_GAIN_DB] = g
                    ps[PS_TL_PRE_TGT] = _db_to_lin(g) if g > 0.0 else 1.0
                    ps[PS_TL_POST_TGT] = _db_to_lin(g) if g < 0.0 else 1.0
                pi[PI_GAINS_SETTLED] = 0

            # Priority 2: Output Unity Auto-Gain ("Match In")
            if (not target_lock_on) and auto_gain_on:
                prev_db = ps[PS_OUT_AUTO_GAIN_DB]
                if gate_open and blk_falling[i] == 0:
                    post_lin = ps[PS_OUT_AUTO_POST_LIN]
                    post_match_pwr = ps[PS_PRE_TRIM_LUFS_PWR] * (post_lin * post_lin)
                    if post_match_pwr > 1e-12:
                        in_cl = min(_LUFS_PLUS_12_PWR, in_mom_pwr)
                        err_db = _pwr_to_db(in_cl / post_match_pwr)
                        if abs(err_db) > 0.12:
                            step = _clamp(
                                err_db * ps[PS_OUT_AUTO_INT_K],
                                -ps[PS_OUT_AUTO_MAX_STEP],
                                ps[PS_OUT_AUTO_MAX_STEP],
                            )
                            ps[PS_OUT_AUTO_GAIN_DB] = _clamp(prev_db + step, -24.0, 12.0)
                if ps[PS_OUT_AUTO_GAIN_DB] != prev_db:
                    g = ps[PS_OUT_AUTO_GAIN_DB]
                    ps[PS_OUT_AUTO_PRE_TGT] = _db_to_lin(g) if g > 0.0 else 1.0
                    ps[PS_OUT_AUTO_POST_TGT] = _db_to_lin(g) if g < 0.0 else 1.0
                    pi[PI_GAINS_SETTLED] = 0
            elif abs(ps[PS_OUT_AUTO_GAIN_DB]) > 1e-4:
                g = ps[PS_OUT_AUTO_GAIN_DB] * ps[PS_OUT_AUTO_SLEW_OFF]
                if abs(g) <= 1e-4:
                    ps[PS_OUT_AUTO_GAIN_DB] = 0.0
                    ps[PS_OUT_AUTO_PRE_TGT] = 1.0
                    ps[PS_OUT_AUTO_POST_TGT] = 1.0
                else:
                    ps[PS_OUT_AUTO_GAIN_DB] = g
                    ps[PS_OUT_AUTO_PRE_TGT] = _db_to_lin(g) if g > 0.0 else 1.0
                    ps[PS_OUT_AUTO_POST_TGT] = _db_to_lin(g) if g < 0.0 else 1.0
                pi[PI_GAINS_SETTLED] = 0

        wet_l = pre_trim_l * total_out_lin
        wet_r = pre_trim_r * total_out_lin
        if mix > 0.9999:
            out_l, out_r = wet_l, wet_r
        elif mix < 1e-5:
            out_l, out_r = blk_dry[i, 0], blk_dry[i, 1]
        else:
            dl = blk_dry[i, 0]
            dr = blk_dry[i, 1]
            out_l = dl + mix * (wet_l - dl)
            out_r = dr + mix * (wet_r - dr)

        out_l2 = out_l * out_l
        out_r2 = out_r * out_r
        out_pwr = 0.5 * (out_l2 + out_r2)
        out_rms += m_alpha * (out_pwr - out_rms)
        ol_d = out_pkl * pk_dec
        or_d = out_pkr * pk_dec
        aol = abs(out_l)
        aor = abs(out_r)
        out_pkl = max(ol_d, aol)
        out_pkr = max(or_d, aor)

        if pi[PI_OUT_R128_K_SYNCED] != 0:
            _r128_accumulate_power(
                1,
                z_pre,
                r128_f,
                r128_i,
                r128_blocks,
                r128_int_counts,
                r128_int_pwr,
                r128_lra_counts,
                r128_lra_pwr,
            )
        else:
            _r128_process(
                1,
                out_l,
                out_r,
                r128_biquads,
                k_shelf_c,
                k_rlb_a,
                r128_f,
                r128_i,
                r128_blocks,
                r128_int_counts,
                r128_int_pwr,
                r128_lra_counts,
                r128_lra_pwr,
            )

        corr_ll += ca * (out_l2 - corr_ll)
        corr_rr += ca * (out_r2 - corr_rr)
        corr_lr += ca * (out_l * out_r - corr_lr)

        buf[pos + i, 0] = np.float32(out_l)
        buf[pos + i, 1] = np.float32(out_r)

    ps[PS_METER_OUT_RMS_SQ] = out_rms
    ps[PS_METER_OUT_PK_L] = out_pkl
    ps[PS_METER_OUT_PK_R] = out_pkr
    ps[PS_CORR_LL] = corr_ll
    ps[PS_CORR_RR] = corr_rr
    ps[PS_CORR_LR] = corr_lr


@njit(nogil=True, cache=True, error_model="numpy")
def process_stereo_f32_kernel(
    buf: npt.NDArray[np.float32],
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    tu: npt.NDArray[np.int64],
    eff_tf: npt.NDArray[np.float32],
    eff_tu: npt.NDArray[np.int64],
    sm_f: npt.NDArray[np.float32],
    sm_u: npt.NDArray[np.int64],
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    d_stereo_tgt: npt.NDArray[np.float64],
    final_ctrl: npt.NDArray[np.float64],
    sm_band_post_trim: npt.NDArray[np.float64],
    dry_delay: npt.NDArray[np.float64],
    p_biquads: npt.NDArray[np.float64],
    sub_hp_c: npt.NDArray[np.float64],
    phase_rot_z1: npt.NDArray[np.float64],
    phase_rot_c: npt.NDArray[np.float64],
    mono_bass_c: npt.NDArray[np.float64],
    mono_bass_side: npt.NDArray[np.float64],
    tr_c_lo: npt.NDArray[np.float64],
    tr_c_hi: npt.NDArray[np.float64],
    tr_bands: npt.NDArray[np.float64],
    agc_split_c: npt.NDArray[np.float64],
    agc_sc_hp_c: npt.NDArray[np.float64],
    agc_sc_sh_c: npt.NDArray[np.float64],
    last_eq_sig: npt.NDArray[np.float64],
    eq_coeffs: npt.NDArray[np.float64],
    eq_is_id: npt.NDArray[np.int64],
    bass_tu: npt.NDArray[np.float64],
    warmth_in_c: npt.NDArray[np.float64],
    warmth_hp_c: npt.NDArray[np.float64],
    warmth_lp_c: npt.NDArray[np.float64],
    wb1_sc_hp_c: npt.NDArray[np.float64],
    wb1_sc_sh_c: npt.NDArray[np.float64],
    last_xo_hz: npt.NDArray[np.float64],
    xo7_c: npt.NDArray[np.float64],
    bands: npt.NDArray[np.float64],
    band_half_sg_m1: npt.NDArray[np.float64],
    stereo_bands: npt.NDArray[np.float64],
    glue_sc_hp_c: npt.NDArray[np.float64],
    glue_sc_sh_c: npt.NDArray[np.float64],
    k_shelf_c: npt.NDArray[np.float64],
    k_rlb_a: npt.NDArray[np.float64],
    r128_biquads: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    r128_int_counts: npt.NDArray[np.int64],
    r128_int_pwr: npt.NDArray[np.float64],
    r128_lra_counts: npt.NDArray[np.int64],
    r128_lra_pwr: npt.NDArray[np.float64],
    f_scalars: npt.NDArray[np.float64],
    f_ints: npt.NDArray[np.int64],
    f_biquads: npt.NDArray[np.float64],
    c4_lo: npt.NDArray[np.float64],
    c4_mid: npt.NDArray[np.float64],
    c4_hi: npt.NDArray[np.float64],
    hb1_pairs: npt.NDArray[np.float64],
    hb1_pairs2: npt.NDArray[np.float64],
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    h_noop_wings: npt.NDArray[np.float64],
    lm_fir_wings: npt.NDArray[np.float64],
    hm_fir_wings: npt.NDArray[np.float64],
    os4_up1_hist: npt.NDArray[np.float64],
    os4_up2_hist: npt.NDArray[np.float64],
    os4_d2_dly: npt.NDArray[np.float64],
    os4_d2_conv: npt.NDArray[np.float64],
    os4_d1_dly: npt.NDArray[np.float64],
    os4_d1_conv: npt.NDArray[np.float64],
    os4_idx: npt.NDArray[np.int64],
    os4_win: npt.NDArray[np.float64],
    os2_up_hist: npt.NDArray[np.float64],
    os2_down_dly: npt.NDArray[np.float64],
    os2_down_conv: npt.NDArray[np.float64],
    os2_idx: npt.NDArray[np.int64],
    tp_up1_hist: npt.NDArray[np.float64],
    tp_up2_hist: npt.NDArray[np.float64],
    tp_idx: npt.NDArray[np.int64],
    dly_buf: npt.NDArray[np.float64],
    dly_meta: npt.NDArray[np.int64],
    lm_fir_hist: npt.NDArray[np.float64],
    lm_fir_state: npt.NDArray[np.int64],
    hm_fir_hist: npt.NDArray[np.float64],
    hm_fir_state: npt.NDArray[np.int64],
    lim_delay: npt.NDArray[np.float64],
    lim_front: npt.NDArray[np.float64],
    lim_back: npt.NDArray[np.float64],
    lim_box1: npt.NDArray[np.float64],
    lim_box2: npt.NDArray[np.float64],
    lim_istate: npt.NDArray[np.int64],
    lim_fstate: npt.NDArray[np.float64],
    final_meta_delay: npt.NDArray[np.float64],
    fn_blk_s: npt.NDArray[np.float64],
    fn_blk_f: npt.NDArray[np.float64],
    fn_blk_flags: npt.NDArray[np.int64],
    blk_wet: npt.NDArray[np.float64],
    blk_dry: npt.NDArray[np.float64],
    blk_out: npt.NDArray[np.float64],
    blk_tr_l: npt.NDArray[np.float64],
    blk_tr_r: npt.NDArray[np.float64],
    blk_b_l: npt.NDArray[np.float64],
    blk_b_r: npt.NDArray[np.float64],
    blk_in_mom: npt.NDArray[np.float64],
    blk_falling: npt.NDArray[np.int64],
    blk_post_agc_wb: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_post_aud: npt.NDArray[np.float64],
    coupled_scratch: npt.NDArray[np.float64],
    gate_scratch: npt.NDArray[np.float64],
) -> None:
    """Process stereo ``(frames, 2)`` float32 buffer in-place via L1-cached 64-sample blocks."""
    n_frames = buf.shape[0]
    pos = 0
    while pos < n_frames:
        ctr0 = int(pi[PI_BLOCK_COUNTER])
        if (ctr0 & 63) == 0:
            _flush_all_denormals(
                p_biquads,
                phase_rot_z1,
                mono_bass_side,
                bass_tu,
                r128_biquads,
                r128_f,
                ps,
                pi,
                eq_is_id,
                f_scalars,
                f_biquads,
                lim_fstate,
            )
            if pi[PI_PARAMS_SETTLED] == 0:
                _slew_block_controls(
                    ps,
                    pi,
                    eff_tf,
                    eff_tu,
                    sm_f,
                    sm_u,
                    ds,
                    d_bands,
                    d_stereo_tgt,
                    final_ctrl,
                    last_eq_sig,
                    eq_coeffs,
                    eq_is_id,
                    mono_bass_c,
                    agc_sc_hp_c,
                    last_xo_hz,
                    xo7_c,
                    f_scalars,
                    f_biquads,
                )

        rem = n_frames - pos
        rem64 = 64 - (ctr0 & 63)
        chunk = min(rem64, rem)

        gains_varying = pi[PI_GAINS_SETTLED] == 0
        if gains_varying:
            _step_gains_block(
                chunk,
                ps,
                pi,
                tu,
                ds,
                d_bands,
                sm_band_post_trim,
                bands,
                blk_gains,
                blk_post_aud,
            )

        _stages_1_to_3_block(
            buf,
            pos,
            chunk,
            gains_varying,
            ps,
            pi,
            tu,
            dry_delay,
            p_biquads,
            sub_hp_c,
            phase_rot_z1,
            phase_rot_c,
            mono_bass_c,
            mono_bass_side,
            k_shelf_c,
            k_rlb_a,
            r128_biquads,
            r128_f,
            r128_i,
            r128_blocks,
            r128_int_counts,
            r128_int_pwr,
            r128_lra_counts,
            r128_lra_pwr,
            blk_gains,
            blk_dry,
            blk_wet,
            blk_in_mom,
        )

        crossover_3band_block(p_biquads, 2, tr_c_lo, tr_c_hi, blk_wet, blk_tr_l, blk_tr_r, chunk)

        _stages_4_to_7_block(
            ctr0,
            chunk,
            ps,
            pi,
            sm_f,
            sm_u,
            ds,
            p_biquads,
            tr_bands,
            agc_split_c,
            agc_sc_hp_c,
            agc_sc_sh_c,
            eq_coeffs,
            bass_tu,
            warmth_in_c,
            warmth_hp_c,
            warmth_lp_c,
            wb1_sc_hp_c,
            wb1_sc_sh_c,
            blk_tr_l,
            blk_tr_r,
            blk_wet,
            blk_falling,
            blk_post_agc_wb,
        )

        crossover_7band_block(p_biquads, 30, xo7_c, blk_wet, blk_b_l, blk_b_r, chunk)

        _stages_8_to_9_block(
            ctr0,
            chunk,
            gains_varying,
            ps,
            ds,
            d_bands,
            d_stereo_tgt,
            sm_band_post_trim,
            p_biquads,
            bands,
            band_half_sg_m1,
            stereo_bands,
            glue_sc_hp_c,
            glue_sc_sh_c,
            blk_gains,
            blk_post_aud,
            blk_b_l,
            blk_b_r,
            blk_wet,
            blk_falling,
            blk_post_agc_wb,
            coupled_scratch,
            gate_scratch,
        )

        final_stage_process_block(
            blk_wet,
            blk_out,
            chunk,
            final_ctrl,
            f_scalars,
            f_ints,
            f_biquads,
            c4_lo,
            c4_mid,
            c4_hi,
            hb1_pairs,
            hb1_pairs2,
            hb2_pairs,
            hb2_pairs2,
            h_noop_wings,
            lm_fir_wings,
            hm_fir_wings,
            os4_up1_hist,
            os4_up2_hist,
            os4_d2_dly,
            os4_d2_conv,
            os4_d1_dly,
            os4_d1_conv,
            os4_idx,
            os4_win,
            os2_up_hist,
            os2_down_dly,
            os2_down_conv,
            os2_idx,
            tp_up1_hist,
            tp_up2_hist,
            tp_idx,
            dly_buf,
            dly_meta,
            lm_fir_hist,
            lm_fir_state,
            hm_fir_hist,
            hm_fir_state,
            lim_delay,
            lim_front,
            lim_back,
            lim_box1,
            lim_box2,
            lim_istate,
            lim_fstate,
            final_meta_delay,
            fn_blk_s,
            fn_blk_f,
            fn_blk_flags,
        )

        _stages_post_11_block(
            buf,
            pos,
            ctr0,
            chunk,
            gains_varying,
            ps,
            pi,
            tu,
            sm_f,
            sm_u,
            p_biquads,
            k_shelf_c,
            k_rlb_a,
            r128_biquads,
            r128_f,
            r128_i,
            r128_blocks,
            r128_int_counts,
            r128_int_pwr,
            r128_lra_counts,
            r128_lra_pwr,
            blk_gains,
            blk_dry,
            blk_out,
            blk_in_mom,
            blk_falling,
        )

        pi[PI_BLOCK_COUNTER] = (ctr0 + chunk) & 0xFFFFFFFF
        pos += chunk


# ============================================================================
# Python Parameter Packing, Sanitization, Metrics, and Drop-in StreamDspEngine
# ============================================================================


@dataclass(frozen=True)
class DspMetricsSnapshot:
    """Real-time DSP telemetry snapshot."""

    input_rms_db: float
    output_rms_db: float
    output_true_peak_dbtp: float
    agc_gain_db: float
    band_gain_db: tuple[float, ...]
    final_limiter_gr_db: float
    clip_activity_pct: float
    glue_gr_db: float = 0.0
    stereo_band_gain_db: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    wb1_gr_db: float = 0.0
    agc_bass_gain_db: float = 0.0
    transient_boost_db: float = 0.0


def _pack_raw_params(cfg: StreamDspConfig) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    pf = np.zeros(PF_LEN, dtype=np.float32)
    pu = np.zeros(PU_LEN, dtype=np.int64)

    pu[PU_ENABLED] = 1 if cfg.enabled else 0
    pu[PU_PHASE_ROTATOR] = 1 if cfg.phase_rotator else 0
    pu[PU_AGC] = 1 if cfg.agc_enabled else 0
    pu[PU_BASS_MONO] = 1 if cfg.bass_mono_enabled else 0
    pu[PU_STEREO_WIDTH] = 1 if cfg.stereo_width_enabled else 0
    pu[PU_TRANSIENT_RESTORE] = 1 if cfg.transient_restore_enabled else 0
    pu[PU_DEHARSH] = 1 if cfg.deharsh_enabled else 0
    pu[PU_OUTPUT_AUTO_GAIN] = 1 if cfg.output_auto_gain_enabled else 0
    pu[PU_MULTIBAND] = 1 if cfg.multiband_enabled else 0
    pu[PU_DENSITY] = 1 if cfg.density_enabled else 0
    pu[PU_PUNCH] = 1 if cfg.punch_enabled else 0
    pu[PU_LOW_END] = 1 if cfg.low_end_enabled else 0
    pu[PU_CLARITY] = 1 if cfg.clarity_enabled else 0
    pu[PU_FINAL_LIMITER] = 1 if cfg.final_limiter_enabled else 0
    pu[PU_BAND_MUTE_MASK] = 0
    pu[PU_BAND_SOLO_MASK] = 0
    pu[PU_OUTPUT_TARGET_LOCK] = 1 if cfg.output_target_lock_enabled else 0
    pu[PU_STEREO_PRESERVE_PAN] = 1 if cfg.stereo_preserve_pan_enabled else 0

    pf[PF_INPUT_GAIN_DB] = np.float32(cfg.input_gain_db)
    pf[PF_FINAL_DRIVE_DB] = np.float32(cfg.final_drive_db)
    pf[PF_RANGE_PCT] = np.float32(cfg.range_pct)
    pf[PF_POWER_PCT] = np.float32(cfg.power_pct)
    pf[PF_SPEED_PCT] = np.float32(cfg.speed_pct)
    pf[PF_DEEP_BASS_DB] = np.float32(cfg.deep_bass_db)
    pf[PF_BASS_SHAPE_PCT] = np.float32(cfg.bass_shape_pct)
    pf[PF_STEREO_WIDTH_PCT] = np.float32(cfg.stereo_width_pct)
    pf[PF_BASS_MONO_FREQ_HZ] = np.float32(cfg.bass_mono_freq_hz)
    pf[PF_OUTPUT_CEILING_DBTP] = np.float32(cfg.output_ceiling_dbtp)
    pf[PF_AGC_FREEZE_DB] = np.float32(cfg.agc_freeze_db)
    pf[PF_AGC_MAX_RANGE_DB] = np.float32(cfg.agc_max_range_db)
    pf[PF_BAND_COUPLING_PCT] = np.float32(cfg.band_coupling_pct)
    pf[PF_BASS_CLIP_PCT] = np.float32(cfg.bass_clip_pct)
    pf[PF_CLIPPER_SOFTNESS_PCT] = np.float32(cfg.clipper_softness_pct)
    pf[PF_MID_BASS_DB] = np.float32(cfg.mid_bass_db)
    pf[PF_PRESENCE_DB] = np.float32(cfg.presence_db)
    pf[PF_HIGHS_DB] = np.float32(cfg.highs_db)
    pf[PF_AGC_GATE_SLOW_DB] = np.float32(cfg.agc_gate_slow_db)
    pf[PF_AGC_GATE_PERSIST_MS] = np.float32(cfg.agc_gate_persist_ms)
    pf[PF_AGC_SPEED_PCT] = np.float32(cfg.agc_speed_pct)
    pf[PF_AGC_SIDECHAIN_HPF_HZ] = np.float32(cfg.agc_sidechain_hpf_hz)
    pf[PF_PROGRESSIVE_RELEASE_PCT] = np.float32(cfg.progressive_release_pct)
    pf[PF_GLUE_DENSITY_PCT] = np.float32(cfg.glue_density_pct)
    pf[PF_NOISE_GATE_DEPTH_DB] = np.float32(cfg.noise_gate_depth_db)
    pf[PF_KICK_PUNCH_PCT] = np.float32(cfg.kick_punch_pct)
    pf[PF_BASS_WARMTH_PCT] = np.float32(cfg.bass_warmth_pct)
    pf[PF_HF_LIMIT_DB] = np.float32(cfg.hf_limit_db)
    pf[PF_CLIP_VS_LIMIT_PCT] = np.float32(cfg.clip_vs_limit_pct)
    pf[PF_STEREO_MAX_BOOST_DB] = np.float32(cfg.stereo_max_boost_db)
    pf[PF_STEREO_MAX_ATTEN_DB] = np.float32(cfg.stereo_max_atten_db)
    pf[PF_TRANSIENT_RESTORE_PCT] = np.float32(cfg.transient_restore_pct)
    pf[PF_AGC_BASS_COUPLING_PCT] = np.float32(cfg.agc_bass_coupling_pct)
    pf[PF_WB1_DENSITY_PCT] = np.float32(cfg.wb1_density_pct)
    pf[PF_NOISE_GATE_THRESH_DB] = np.float32(cfg.noise_gate_thresh_db)
    pf[PF_FINAL_TREBLE_DB] = np.float32(cfg.final_treble_db)
    pf[PF_BASS_IMPACT_PCT] = np.float32(cfg.bass_impact_pct)
    pf[PF_BASS_PUNCH_PCT] = np.float32(cfg.bass_punch_pct)
    pf[PF_DEHARSH_SPEED_PCT] = np.float32(cfg.deharsh_speed_pct)
    pf[PF_OUTPUT_GAIN_DB] = np.float32(cfg.output_gain_db)
    pf[PF_AGC_TARGET_DB] = np.float32(cfg.agc_target_db)
    pf[PF_OUTPUT_LUFS_TARGET_DB] = np.float32(cfg.output_lufs_target_db)

    for i in range(NUM_STEREO_ZONES):
        pf[PF_STEREO_TRIM_0 + i] = np.float32(cfg.stereo_band_trim_pct[i])
    for i in range(NUM_CROSSOVERS):
        pf[PF_XO_0 + i] = np.float32(cfg.crossover_freqs_hz[i])
    for i in range(NUM_BANDS):
        pf[PF_BAND_TRIM_0 + i] = np.float32(cfg.band_trim_db[i])
        pf[PF_BAND_ATT_0 + i] = np.float32(cfg.band_attack_scale[i])
        pf[PF_BAND_REL_0 + i] = np.float32(cfg.band_release_scale[i])
        pf[PF_BAND_THRESH_0 + i] = np.float32(cfg.band_thresh_offset_db[i])
        pf[PF_BAND_LIM_0 + i] = np.float32(cfg.band_lim_offset_db[i])

    return pf, pu


def _sanitize_params(
    raw_f: npt.NDArray[np.float32], raw_u: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    pf = raw_f.copy()
    pu = raw_u.copy()
    for i in range(PU_LEN):
        if i in (PU_BAND_MUTE_MASK, PU_BAND_SOLO_MASK):
            pu[i] = int(pu[i]) & 0x7F
        else:
            pu[i] = 1 if int(pu[i]) != 0 else 0

    bounds = (
        (PF_INPUT_GAIN_DB, 0.0, -12.0, 12.0),
        (PF_FINAL_DRIVE_DB, 0.0, -6.0, 6.0),
        (PF_RANGE_PCT, 60.0, 0.0, 100.0),
        (PF_POWER_PCT, 65.0, 0.0, 100.0),
        (PF_SPEED_PCT, 55.0, 0.0, 100.0),
        (PF_DEEP_BASS_DB, 0.0, -6.0, 9.0),
        (PF_BASS_SHAPE_PCT, 50.0, 0.0, 100.0),
        (PF_STEREO_WIDTH_PCT, 100.0, 0.0, 200.0),
        (PF_BASS_MONO_FREQ_HZ, 120.0, 40.0, 300.0),
        (PF_OUTPUT_CEILING_DBTP, -1.0, -6.0, -0.1),
        (PF_AGC_FREEZE_DB, -42.0, -60.0, -25.0),
        (PF_AGC_MAX_RANGE_DB, 12.0, 0.0, 24.0),
        (PF_BAND_COUPLING_PCT, 65.0, 0.0, 100.0),
        (PF_BASS_CLIP_PCT, 50.0, 0.0, 100.0),
        (PF_CLIPPER_SOFTNESS_PCT, 40.0, 0.0, 100.0),
        (PF_MID_BASS_DB, 0.0, -6.0, 9.0),
        (PF_PRESENCE_DB, 0.0, -6.0, 6.0),
        (PF_HIGHS_DB, 0.0, -6.0, 6.0),
        (PF_AGC_GATE_SLOW_DB, -30.0, -50.0, -15.0),
        (PF_AGC_GATE_PERSIST_MS, 400.0, 50.0, 1500.0),
        (PF_AGC_SPEED_PCT, 35.0, 0.0, 100.0),
        (PF_AGC_SIDECHAIN_HPF_HZ, 120.0, 20.0, 300.0),
        (PF_PROGRESSIVE_RELEASE_PCT, 75.0, 0.0, 100.0),
        (PF_GLUE_DENSITY_PCT, 45.0, 0.0, 100.0),
        (PF_NOISE_GATE_DEPTH_DB, 8.0, 0.0, 24.0),
        (PF_KICK_PUNCH_PCT, 35.0, 0.0, 100.0),
        (PF_BASS_WARMTH_PCT, 20.0, 0.0, 100.0),
        (PF_HF_LIMIT_DB, 3.0, 0.0, 12.0),
        (PF_CLIP_VS_LIMIT_PCT, 50.0, 0.0, 100.0),
        (PF_STEREO_MAX_BOOST_DB, 6.0, 0.0, 12.0),
        (PF_STEREO_MAX_ATTEN_DB, 6.0, 0.0, 12.0),
        (PF_TRANSIENT_RESTORE_PCT, 20.0, 0.0, 100.0),
        (PF_AGC_BASS_COUPLING_PCT, 65.0, 0.0, 100.0),
        (PF_WB1_DENSITY_PCT, 45.0, 0.0, 100.0),
        (PF_NOISE_GATE_THRESH_DB, -74.0, -90.0, -45.0),
        (PF_FINAL_TREBLE_DB, 0.0, -6.0, 6.0),
        (PF_BASS_IMPACT_PCT, 0.0, 0.0, 100.0),
        (PF_BASS_PUNCH_PCT, 0.0, 0.0, 100.0),
        (PF_DEHARSH_SPEED_PCT, 50.0, 0.0, 100.0),
        (PF_OUTPUT_GAIN_DB, 0.0, -12.0, 12.0),
        (PF_AGC_TARGET_DB, -20.0, -26.0, -8.0),
        (PF_OUTPUT_LUFS_TARGET_DB, -14.0, -24.0, -6.0),
    )
    for idx, default, lo, hi in bounds:
        val = float(pf[idx])
        pf[idx] = np.float32(max(lo, min(hi, val)) if math.isfinite(val) else default)

    if float(pf[PF_AGC_GATE_SLOW_DB]) < float(pf[PF_AGC_FREEZE_DB]) + 2.0:
        pf[PF_AGC_GATE_SLOW_DB] = np.float32(min(-15.0, float(pf[PF_AGC_FREEZE_DB]) + 2.0))

    for i in range(NUM_STEREO_ZONES):
        v = float(pf[PF_STEREO_TRIM_0 + i])
        pf[PF_STEREO_TRIM_0 + i] = np.float32(max(-50.0, min(50.0, v)) if math.isfinite(v) else 0.0)
    for i in range(NUM_BANDS):
        for off, default, lo, hi in (
            (PF_BAND_TRIM_0, 0.0, -12.0, 12.0),
            (PF_BAND_ATT_0, 1.0, 0.25, 4.0),
            (PF_BAND_REL_0, 1.0, 0.25, 4.0),
            (PF_BAND_THRESH_0, 0.0, -6.0, 6.0),
            (PF_BAND_LIM_0, 0.0, -6.0, 6.0),
        ):
            v = float(pf[off + i])
            pf[off + i] = np.float32(max(lo, min(hi, v)) if math.isfinite(v) else default)

    _sanitize_crossovers_inplace(pf, PF_XO_0)
    return pf, pu


def _effective_section_targets(
    pf: npt.NDArray[np.float32], pu: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    ef = pf.copy()
    eu = pu.copy()
    mb_on = eu[PU_MULTIBAND] != 0
    dens_on = mb_on and eu[PU_DENSITY] != 0
    punch_on = mb_on and eu[PU_PUNCH] != 0
    low_on = eu[PU_LOW_END] != 0
    clar_on = eu[PU_CLARITY] != 0
    lim_on = eu[PU_FINAL_LIMITER] != 0

    if not mb_on:
        ef[PF_BAND_TRIM_0 : PF_BAND_TRIM_0 + NUM_BANDS] = 0.0
    if not dens_on:
        ef[PF_RANGE_PCT] = 0.0
        ef[PF_POWER_PCT] = 0.0
        ef[PF_WB1_DENSITY_PCT] = 0.0
        ef[PF_GLUE_DENSITY_PCT] = 0.0
        ef[PF_NOISE_GATE_DEPTH_DB] = 0.0
    if not punch_on:
        ef[PF_BASS_IMPACT_PCT] = 0.0
        ef[PF_BASS_PUNCH_PCT] = 0.0
        ef[PF_KICK_PUNCH_PCT] = 0.0
    if not low_on:
        ef[PF_DEEP_BASS_DB] = 0.0
        ef[PF_MID_BASS_DB] = 0.0
        ef[PF_BASS_WARMTH_PCT] = 0.0
    if not clar_on:
        ef[PF_PRESENCE_DB] = 0.0
        ef[PF_HIGHS_DB] = 0.0
        ef[PF_FINAL_TREBLE_DB] = 0.0
    if eu[PU_TRANSIENT_RESTORE] == 0:
        ef[PF_TRANSIENT_RESTORE_PCT] = 0.0
    if eu[PU_DEHARSH] == 0:
        ef[PF_HF_LIMIT_DB] = 0.0
    if not lim_on:
        ef[PF_FINAL_DRIVE_DB] = 0.0
        ef[PF_BASS_CLIP_PCT] = 0.0
        ef[PF_CLIP_VS_LIMIT_PCT] = 0.0
    return ef, eu


class StreamDspEngine:
    """Stateful real-time 7-band stream processor backed by pure Python + Numba."""

    def __init__(self, sample_rate: int = 44100, config: StreamDspConfig | None = None) -> None:
        self.sample_rate = int(sample_rate)
        self.config = config if config is not None else StreamDspConfig()
        self._lock = threading.Lock()
        self._closed = False
        self._surround: Any | None = None
        self._last_used_surround = False
        self._fs = float(max(8000, min(192000, self.sample_rate)))
        self._ctrl_fs = self._fs / float(CTRL_DECIM)

        self._final = FinalStageState.create(self._fs)
        lat = max(1, self._final.latency_samples())

        self._ps = np.zeros(PS_LEN, dtype=np.float64)
        self._pi = np.zeros(PI_LEN, dtype=np.int64)
        self._ds = np.zeros(DS_LEN, dtype=np.float64)
        self._d_bands = np.zeros((NUM_BANDS, 11), dtype=np.float64)
        self._d_stereo_tgt = np.zeros(NUM_STEREO_BANDS, dtype=np.float64)
        self._final_ctrl = np.zeros(FC_LEN, dtype=np.float64)
        self._sm_band_post_trim = np.ones(NUM_BANDS, dtype=np.float64)
        self._dry_delay = np.zeros((lat, 2), dtype=np.float64)

        self._p_biquads = np.zeros((61, 4), dtype=np.float64)
        self._sub_hp_c = np.array(hp2_coeffs(self._fs, 25.0), dtype=np.float64)
        self._phase_rot_z1 = np.zeros((4, 2), dtype=np.float64)
        self._phase_rot_c = make_phase_rotator_coeffs(self._fs)
        self._mono_bass_c = np.zeros(3, dtype=np.float64)
        self._mono_bass_side = np.zeros(4, dtype=np.float64)

        self._tr_c_lo = np.array(lr4_coeffs(self._fs, 160.0), dtype=np.float64)
        self._tr_c_hi = np.array(lr4_coeffs(self._fs, 2500.0), dtype=np.float64)
        self._tr_bands = np.zeros((3, 13), dtype=np.float64)
        for i, (f_s, m_s, r_s) in enumerate(
            ((0.0045, 0.085, 0.055), (0.0030, 0.070, 0.045), (0.0022, 0.055, 0.035))
        ):
            self._tr_bands[i, TR_FAST_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * f_s))
            self._tr_bands[i, TR_MED_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * m_s))
            self._tr_bands[i, TR_LONG_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * 0.400))
            self._tr_bands[i, TR_PEAK_REL_C] = math.exp(-1.0 / (self._fs * 0.400))
            self._tr_bands[i, TR_ATT_C] = math.exp(-1.0 / (self._ctrl_fs * 0.0015))
            self._tr_bands[i, TR_REL_C] = math.exp(-1.0 / (self._ctrl_fs * r_s))

        self._agc_split_c = np.array(lr4_coeffs(self._fs, 180.0), dtype=np.float64)
        self._agc_sc_hp_c = np.zeros(3, dtype=np.float64)
        self._agc_sc_sh_c = np.array(
            biquad_high_shelf(self._fs, 3200.0, 0.7, -3.5), dtype=np.float64
        )

        self._last_eq_sig = np.full(5, np.nan, dtype=np.float64)
        self._eq_coeffs = np.zeros((4, 5), dtype=np.float64)
        self._eq_coeffs[:, 0] = 1.0
        self._eq_is_id = np.ones(4, dtype=np.int64)

        self._bass_tu = np.zeros((2, 17), dtype=np.float64)
        for u, (lo_hz, hi_hz, f_s, s_s, a_s, r_s) in enumerate(
            ((36.0, 105.0, 0.004, 0.115, 0.003, 0.055), (75.0, 185.0, 0.0025, 0.085, 0.002, 0.042))
        ):
            self._bass_tu[u, BT_FAST_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * f_s))
            self._bass_tu[u, BT_SLOW_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * s_s))
            self._bass_tu[u, BT_ATT_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * a_s))
            self._bass_tu[u, BT_REL_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * r_s))
            hp = biquad_butterworth_hp(self._fs, lo_hz)
            lp = biquad_butterworth_lp(self._fs, hi_hz)
            self._bass_tu[u, BT_HP_B0 : BT_HP_A2 + 1] = hp
            self._bass_tu[u, BT_LP_B0 : BT_LP_A2 + 1] = lp

        self._warmth_in_c = np.array(biquad_butterworth_lp(self._fs, 95.0), dtype=np.float64)
        self._warmth_hp_c = np.array(biquad_butterworth_hp(self._fs, 95.0), dtype=np.float64)
        self._warmth_lp_c = np.array(lr4_coeffs(self._fs, 250.0), dtype=np.float64)

        self._wb1_sc_hp_c = np.array(hp2_coeffs(self._fs, 220.0), dtype=np.float64)
        self._wb1_sc_sh_c = np.array(
            biquad_high_shelf(self._fs, 5000.0, 0.7, -3.0), dtype=np.float64
        )
        self._glue_sc_hp_c = np.array(hp2_coeffs(self._fs, 220.0), dtype=np.float64)
        self._glue_sc_sh_c = np.array(
            biquad_high_shelf(self._fs, 5500.0, 0.7, -3.0), dtype=np.float64
        )

        self._last_xo_hz = np.array(CROSSOVER_DEFAULT_HZ, dtype=np.float64)
        self._xo7_c = make_lr4_coeffs_array(self._fs, CROSSOVER_DEFAULT_HZ)

        self._bands = np.zeros((NUM_BANDS, 11), dtype=np.float64)
        for b in range(NUM_BANDS):
            lim_pwr_s = (0.0120, 0.0075, 0.0045, 0.0022, 0.0022, 0.0022, 0.0022)[b]
            self._bands[b, BS_LIM_PWR_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * lim_pwr_s))
            self._bands[b, BS_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * _BAND_RMS_WINDOW_S[b]))

        self._band_half_sg_m1 = np.zeros(NUM_BANDS, dtype=np.float64)
        self._stereo_bands = np.zeros((NUM_STEREO_BANDS, 7), dtype=np.float64)
        for sb in range(NUM_STEREO_BANDS):
            tau = float(_STEREO_BAND_TAU_S[sb])
            self._stereo_bands[sb, SB_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (self._fs * tau * 0.55))
            self._stereo_bands[sb, SB_GAIN_COEFF] = math.exp(-1.0 / (self._ctrl_fs * tau))

        self._k_shelf_c = np.array(biquad_bs1770_high_shelf(self._fs), dtype=np.float64)
        self._k_rlb_a = np.array(biquad_bs1770_rlb_hp_a(self._fs), dtype=np.float64)
        self._r128_biquads = np.zeros((4, 4), dtype=np.float64)
        self._r128_f = np.zeros((2, 10), dtype=np.float64)
        self._r128_i = np.zeros((2, 8), dtype=np.int64)
        self._r128_blocks = np.zeros((2, _R128_RING_BLOCKS), dtype=np.float64)
        self._r128_int_counts = np.zeros((2, _R128_HIST_BINS), dtype=np.int64)
        self._r128_int_pwr = np.zeros((2, _R128_HIST_BINS), dtype=np.float64)
        self._r128_lra_counts = np.zeros((2, _R128_HIST_BINS), dtype=np.int64)
        self._r128_lra_pwr = np.zeros((2, _R128_HIST_BINS), dtype=np.float64)

        self._init_static_constants()

        self._raw_tf = np.zeros(PF_LEN, dtype=np.float32)
        self._raw_tu = np.zeros(PU_LEN, dtype=np.int64)
        self._tf = np.zeros(PF_LEN, dtype=np.float32)
        self._tu = np.zeros(PU_LEN, dtype=np.int64)
        self._eff_tf = np.zeros(PF_LEN, dtype=np.float32)
        self._eff_tu = np.zeros(PU_LEN, dtype=np.int64)
        self._sm_f = np.zeros(PF_LEN, dtype=np.float32)
        self._sm_u = np.zeros(PU_LEN, dtype=np.int64)

        # Pre-allocated L1-cached block scratch buffers (zero heap allocation in process_array)
        self._blk_wet = np.zeros((FINAL_BLOCK_MAX, 2), dtype=np.float64)
        self._blk_dry = np.zeros((FINAL_BLOCK_MAX, 2), dtype=np.float64)
        self._blk_out = np.zeros((FINAL_BLOCK_MAX, 2), dtype=np.float64)
        self._blk_tr_l = np.zeros((FINAL_BLOCK_MAX, 3), dtype=np.float64)
        self._blk_tr_r = np.zeros((FINAL_BLOCK_MAX, 3), dtype=np.float64)
        self._blk_b_l = np.zeros((FINAL_BLOCK_MAX, NUM_BANDS), dtype=np.float64)
        self._blk_b_r = np.zeros((FINAL_BLOCK_MAX, NUM_BANDS), dtype=np.float64)
        self._blk_in_mom = np.zeros(FINAL_BLOCK_MAX, dtype=np.float64)
        self._blk_falling = np.zeros(FINAL_BLOCK_MAX, dtype=np.int64)
        self._blk_post_agc_wb = np.zeros(FINAL_BLOCK_MAX, dtype=np.float64)
        self._blk_gains = np.zeros((FINAL_BLOCK_MAX, 6), dtype=np.float64)
        self._blk_post_aud = np.zeros((FINAL_BLOCK_MAX, NUM_BANDS), dtype=np.float64)
        self._coupled_scratch = np.zeros(NUM_BANDS, dtype=np.float64)
        self._gate_scratch = np.zeros(NUM_BANDS, dtype=np.float64)

        self._reset_with_config(self.config)

    def _init_static_constants(self) -> None:
        fs = self._fs
        ctrl_fs = self._ctrl_fs
        ps = self._ps
        pi = self._pi

        param_slew_c = math.exp(-1.0 / (fs * 0.025))
        block_slew_a = float(np.float32(param_slew_c**64))
        ps[PS_SAMPLE_RATE] = fs
        ps[PS_PARAM_SLEW_ALPHA] = 1.0 - param_slew_c
        ps[PS_BLOCK_SLEW_A] = block_slew_a
        ps[PS_BLOCK_SLEW_B] = 1.0 - block_slew_a
        ps[PS_AUDIO_GAIN_SLEW_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.008))
        ps[PS_AUDITION_SLEW_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.012))
        ps[PS_TR_METER_DECAY] = math.exp(-1.0 / (ctrl_fs * 0.600))
        ps[PS_AGC_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.045))
        ps[PS_AGC_FAST_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.008))
        ps[PS_AGC_MOM_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.400))
        ps[PS_AGC_SLOW3S_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 3.0))
        ps[PS_AGC_BYPASS_C] = math.exp(-1.0 / (ctrl_fs * 0.030))
        ps[PS_AGC_BASS_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.055))
        ps[PS_WB1_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.085))
        ps[PS_LOW_BANDS_SIDE_COEFF] = math.exp(-1.0 / (ctrl_fs * 0.080))
        ps[PS_GLUE_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.065))
        ps[PS_METER_PK_DECAY] = math.exp(-1.0 / (fs * 0.220))
        ps[PS_METER_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.200))
        ps[PS_LUFS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.400))
        ps[PS_OUT_AG_PWR_COEFF] = math.exp(-1.0 / (ctrl_fs * 6.0))
        ps[PS_OUT_AUTO_INT_K] = (float(CTRL_DECIM) / fs) / 0.65
        ps[PS_OUT_AUTO_MAX_STEP] = (float(CTRL_DECIM) / fs) * 8.0
        ps[PS_OUT_AUTO_SLEW_OFF] = math.exp(-1.0 / (ctrl_fs * 0.060))
        ps[PS_TL_INT_K] = (float(CTRL_DECIM) / fs) / 4.0
        ps[PS_TL_MAX_STEP] = (float(CTRL_DECIM) / fs) * 3.0
        ps[PS_CORR_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.250))

        pi[PI_AGC_SILENCE_RELAX_TICKS] = int(ctrl_fs * 3.0)
        pi[PI_AGC_SLOPE_INTERVAL_TICKS] = max(1, round(ctrl_fs * 0.20))
        pi[PI_FALLING_HOLD_RESET_TICKS] = max(1, round(ctrl_fs * 0.25))
        pi[PI_OUT_AG_REL_HOLD_TICKS] = round(ctrl_fs * 6.0)

        blk_len = max(1, round(fs * 0.100))
        mom_alpha = 1.0 - math.exp(-1.0 / (fs * 0.400))
        for s in range(2):
            self._r128_i[s, R128I_BLOCK_LEN] = blk_len
            self._r128_f[s, R128F_INV_BLOCK] = 1.0 / float(blk_len)
            self._r128_f[s, R128F_MOM_ALPHA] = mom_alpha

    def _reset_with_config(self, cfg: StreamDspConfig) -> None:
        raw_f, raw_u = _pack_raw_params(cfg)
        tf, tu = _sanitize_params(raw_f, raw_u)
        ef, eu = _effective_section_targets(tf, tu)
        self._raw_tf[:] = raw_f
        self._raw_tu[:] = raw_u
        self._tf[:] = tf
        self._tu[:] = tu
        self._eff_tf[:] = ef
        self._eff_tu[:] = eu
        self._sm_f[:] = ef
        self._sm_u[:] = eu

        _compute_derived_controls(
            self._fs, self._sm_f, self._sm_u, self._ds, self._d_bands, self._d_stereo_tgt, self._final_ctrl
        )

        ps = self._ps
        pi = self._pi
        pi[PI_PARAMS_SETTLED] = 1
        pi[PI_GAINS_SETTLED] = 1
        pi[PI_DRY_DELAY_IDX] = 0
        pi[PI_BLOCK_COUNTER] = 0
        pi[PI_AGC_SLOPE_TICK] = 0
        pi[PI_AGC_SLOPE_NEG_COUNT] = 0
        pi[PI_FALLING_ACTIVE] = 0
        pi[PI_FALLING_HOLD_TICKS] = 0
        pi[PI_AGC_FREEZE_OPEN] = 0
        pi[PI_AGC_SLOW_GATE_ACTIVE] = 0
        pi[PI_AGC_GATE_HOLD_TICKS] = 0
        pi[PI_AGC_SILENCE_TICKS] = 0
        pi[PI_WARMTH_WAS_ACTIVE] = 0
        pi[PI_OUT_R128_K_SYNCED] = 1
        pi[PI_OUT_AG_BELOW_REL_TICKS] = 0

        ps[PS_BYPASS_MIX] = 1.0 if tu[PU_ENABLED] != 0 else 0.0
        ps[PS_PHASE_ROT_MIX] = 1.0 if tu[PU_PHASE_ROTATOR] != 0 else 0.0
        ps[PS_BASS_MONO_MIX] = 1.0 if tu[PU_BASS_MONO] != 0 else 0.0
        ps[PS_SMOOTH_IN_GAIN] = self._ds[DS_IN_GAIN_LIN]
        ps[PS_SMOOTH_OUT_PRE] = self._ds[DS_OUT_GAIN_PRE_LIN]
        ps[PS_SMOOTH_OUT_POST] = self._ds[DS_OUT_GAIN_POST_LIN]
        ps[PS_SMOOTH_MAKEUP] = self._ds[DS_MAKEUP_LIN]
        ps[PS_CACHED_PRE_BOOST] = self._ds[DS_OUT_GAIN_PRE_LIN]
        ps[PS_CACHED_TOTAL_OUT_LIN] = self._ds[DS_OUT_GAIN_POST_LIN]
        self._sm_band_post_trim[:] = self._d_bands[:, DB_POST_TRIM_LIN]

        self._dry_delay.fill(0.0)
        self._p_biquads.fill(0.0)
        self._phase_rot_z1.fill(0.0)
        self._mono_bass_side.fill(0.0)

        bm_hz = float(ef[PF_BASS_MONO_FREQ_HZ])
        ps[PS_LAST_BASS_MONO_HZ] = bm_hz
        self._mono_bass_c[:] = lr4_coeffs(self._fs, bm_hz)

        sc_hz = float(ef[PF_AGC_SIDECHAIN_HPF_HZ])
        ps[PS_LAST_SC_HPF_HZ] = sc_hz
        self._agc_sc_hp_c[:] = hp2_coeffs(self._fs, sc_hz)

        for i in range(3):
            self._tr_bands[i, TR_FAST_SQ] = 1e-8
            self._tr_bands[i, TR_MED_SQ] = 1e-8
            self._tr_bands[i, TR_LONG_SQ] = 1e-6
            self._tr_bands[i, TR_PEAK_ENV] = 1e-3
            self._tr_bands[i, TR_BOOST_DB] = 0.0
            self._tr_bands[i, TR_GAIN_LIN] = 1.0
            self._tr_bands[i, TR_GAIN_STEP] = 0.0
        ps[PS_TR_PEAK_BOOST_DB] = 0.0

        ps[PS_AGC_RMS_SQ] = 1e-4
        ps[PS_AGC_FAST_SQ] = 1e-4
        ps[PS_AGC_MOM_SQ] = 1e-12
        ps[PS_AGC_SLOW3S_SQ] = 1e-12
        ps[PS_LAST_AGC_MOM_DB] = -120.0
        ps[PS_AGC_SLOPE_PREV_DB] = -120.0
        ps[PS_AGC_SLOPE_DB_S] = 0.0
        ps[PS_AGC_BASS_RMS_SQ] = 1e-4
        ps[PS_AGC_GAIN_DB] = 0.0
        ps[PS_AGC_GAIN_LIN] = 1.0
        ps[PS_AGC_BASS_GAIN_DB] = 0.0
        ps[PS_AGC_BASS_GAIN_LIN] = 1.0

        self._last_eq_sig.fill(np.nan)
        _refresh_tone_eq(
            self._fs,
            float(ef[PF_DEEP_BASS_DB]),
            float(ef[PF_MID_BASS_DB]),
            float(ef[PF_BASS_SHAPE_PCT]),
            float(ef[PF_PRESENCE_DB]),
            float(ef[PF_HIGHS_DB]),
            self._last_eq_sig,
            self._eq_coeffs,
            self._eq_is_id,
            self._pi,
        )
        _update_eq_skip_mask(self._eq_is_id, self._p_biquads, self._pi)

        for u in range(2):
            self._bass_tu[u, BT_FAST_SQ] = 1e-7
            self._bass_tu[u, BT_SLOW_SQ] = 1e-7
            self._bass_tu[u, BT_ENV] = 0.0

        ps[PS_WB1_RMS_SQ] = 1e-4
        ps[PS_WB1_GAIN_DB] = 0.0
        ps[PS_WB1_GAIN_LIN] = 1.0

        xo_list = [float(ef[PF_XO_0 + i]) for i in range(6)]
        self._last_xo_hz[:] = xo_list
        self._xo7_c[:] = make_lr4_coeffs_array(self._fs, xo_list)

        for b in range(NUM_BANDS):
            self._bands[b, BS_RMS_SQ] = 0.0
            self._bands[b, BS_COMP_DB] = 0.0
            self._bands[b, BS_GATE_DB] = 0.0
            self._bands[b, BS_COMP_LIN] = 1.0
            self._bands[b, BS_COMP_STEP] = 0.0
            self._bands[b, BS_LIM_GAIN] = 1.0
            self._bands[b, BS_AUDITION_GAIN] = self._d_bands[b, DB_AUDITION_TARGET]
            self._bands[b, BS_LIM_PWR1] = 0.0
            self._bands[b, BS_LIM_PWR2] = 0.0

        for sb in range(NUM_STEREO_BANDS):
            self._stereo_bands[sb, SB_SIDE_SQ] = 1e-8
            self._stereo_bands[sb, SB_LL_SQ] = 1e-7
            self._stereo_bands[sb, SB_RR_SQ] = 1e-7
            self._stereo_bands[sb, SB_LR_COV] = 1e-7
            self._stereo_bands[sb, SB_SIDE_GAIN] = 1.0

        low_sg = (
            max(0.0, min(1.0, float(self._ds[DS_STEREO_WIDTH_SCALE])))
            if self._ds[DS_STEREO_ENABLED] != 0.0
            else 1.0
        )
        ps[PS_LOW_BANDS_SIDE_GAIN] = low_sg
        low_half = (0.5 * (low_sg - 1.0)) if abs(low_sg - 1.0) > 1e-4 else 0.0
        self._band_half_sg_m1[:] = [low_half, low_half, 0.0, 0.0, 0.0, 0.0, 0.0]

        ps[PS_GLUE_RMS_SQ] = 1e-4
        ps[PS_GLUE_GAIN_DB] = 0.0
        ps[PS_GLUE_GAIN_LIN] = 1.0

        self._final.reset()
        self._final.snap_controls(self._final_ctrl)
        final_stage_update_treble_trim(
            self._fs, float(ef[PF_FINAL_TREBLE_DB]), self._final.f_scalars, self._final.f_biquads
        )

        ps[PS_METER_IN_RMS_SQ] = 0.0
        ps[PS_METER_OUT_RMS_SQ] = 0.0
        ps[PS_METER_IN_PK_L] = 0.0
        ps[PS_METER_IN_PK_R] = 0.0
        ps[PS_METER_OUT_PK_L] = 0.0
        ps[PS_METER_OUT_PK_R] = 0.0
        ps[PS_PRE_TRIM_LUFS_PWR] = 0.0
        ps[PS_OUT_AG_IN_PWR] = 0.0
        ps[PS_OUT_AG_WEIGHT] = 0.0
        ps[PS_OUT_AUTO_GAIN_DB] = 0.0
        ps[PS_OUT_AUTO_PRE_TGT] = 1.0
        ps[PS_OUT_AUTO_POST_TGT] = 1.0
        ps[PS_OUT_AUTO_PRE_LIN] = 1.0
        ps[PS_OUT_AUTO_POST_LIN] = 1.0
        ps[PS_TL_GAIN_DB] = 0.0
        ps[PS_TL_PRE_TGT] = 1.0
        ps[PS_TL_POST_TGT] = 1.0
        ps[PS_TL_PRE_LIN] = 1.0
        ps[PS_TL_POST_LIN] = 1.0
        ps[PS_CORR_LL] = 1e-9
        ps[PS_CORR_RR] = 1e-9
        ps[PS_CORR_LR] = 1e-9

        self._r128_biquads.fill(0.0)
        self._r128_blocks.fill(0.0)
        for s in range(2):
            self._r128_f[s, R128F_MOM_EMA] = 0.0
            self._r128_f[s, R128F_CUR_SUM] = 0.0
            self._r128_f[s, R128F_ST_LUFS] = -70.0
            self._r128_f[s, R128F_CTRL_LUFS] = -70.0
            self._r128_i[s, R128I_CUR_COUNT] = 0
            self._r128_i[s, R128I_BLOCK_HEAD] = 0
            self._r128_i[s, R128I_BLOCKS_FILLED] = 0
        self.reset_loudness_meters()

    @property
    def latency_samples(self) -> int:
        """Exact end-to-end sample group delay."""
        if self._closed:
            return 0
        return self._final.latency_samples()

    def update_config(self, config: StreamDspConfig) -> None:
        """Smoothly apply updated DSP parameters mid-stream with zero clicks or resets."""
        with self._lock:
            self.config = config
            if self._closed:
                return
            raw_f, raw_u = _pack_raw_params(config)
            if np.array_equal(raw_f, self._raw_tf) and np.array_equal(raw_u, self._raw_tu):
                return
            self._raw_tf[:] = raw_f
            self._raw_tu[:] = raw_u
            tf, tu = _sanitize_params(raw_f, raw_u)
            if np.array_equal(tf, self._tf) and np.array_equal(tu, self._tu):
                return
            self._tf[:] = tf
            self._tu[:] = tu
            ef, eu = _effective_section_targets(tf, tu)
            self._eff_tf[:] = ef
            self._eff_tu[:] = eu
            self._pi[PI_PARAMS_SETTLED] = 0
            self._pi[PI_GAINS_SETTLED] = 0
            if self._surround is not None:
                self._surround.update_config(config)

    def reset(self) -> None:
        """Clear all filter, delay, AGC, and loudness states cleanly."""
        with self._lock:
            if not self._closed:
                self._reset_with_config(self.config)
                if self._surround is not None:
                    self._surround.reset_with_config(self.config)

    def reset_loudness_meters(self) -> None:
        """Clear Integrated (I) and Loudness Range (LRA) histograms."""
        with self._lock:
            if self._closed:
                return
            if self._surround is not None:
                self._surround.reset_loudness_meters()
            self._r128_int_counts.fill(0)
            self._r128_int_pwr.fill(0.0)
            self._r128_lra_counts.fill(0)
            self._r128_lra_pwr.fill(0.0)
            for s in range(2):
                self._r128_i[s, R128I_INT_TOTAL_N] = 0
                self._r128_i[s, R128I_INT_MAX_BIN] = 0
                self._r128_i[s, R128I_LRA_TOTAL_N] = 0
                self._r128_i[s, R128I_LRA_MAX_BIN] = 0
                self._r128_f[s, R128F_INT_PWR] = 0.0
                self._r128_f[s, R128F_LRA_PWR] = 0.0
                self._r128_f[s, R128F_INT_LUFS] = -70.0
                self._r128_f[s, R128F_LRA_LU] = 0.0

    def process_array(
        self, samples: npt.NDArray[np.float32], *, in_place: bool = False
    ) -> npt.NDArray[np.float32]:
        """Process a float32 audio array of shape ``(frames, channels)``.

        Supports 1-channel (mono), 2-channel (stereo), and full gain-linked 3-to-8-channel
        surround processing (up to 7.1) preserving 360-degree imaging and LFE phase alignment.
        """
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

        orig_channels = arr.shape[1]
        if orig_channels < 1 or orig_channels > 8:
            raise ValueError(
                f"StreamDspEngine supports 1 to 8 channels (mono through 7.1), got {orig_channels}"
            )
        if arr.shape[0] == 0:
            return arr.copy() if not in_place else arr

        # Full gain-linked multichannel surround processing for 3..8ch (5.1 / 7.1)
        if orig_channels > 2:
            if (
                in_place
                and arr.flags["C_CONTIGUOUS"]
                and arr.flags["WRITEABLE"]
                and arr.dtype == np.float32
            ):
                out_sur = arr
            else:
                out_sur = np.ascontiguousarray(arr, dtype=np.float32).copy()
            with self._lock:
                if self._closed:
                    raise RuntimeError("StreamDspEngine has been closed")
                if self._surround is None or self._surround.channels != orig_channels:
                    from .py_surround import SurroundDspState

                    self._surround = SurroundDspState(self.sample_rate, orig_channels, self.config)
                self._last_used_surround = True
                self._surround.process_inplace(out_sur)
            return out_sur

        if orig_channels == 1:
            stereo = np.ascontiguousarray(np.repeat(arr, 2, axis=1), dtype=np.float32)
        elif (
            in_place
            and arr.flags["C_CONTIGUOUS"]
            and arr.flags["WRITEABLE"]
            and arr.dtype == np.float32
        ):
            stereo = arr
        else:
            stereo = np.ascontiguousarray(arr, dtype=np.float32).copy()

        with self._lock:
            if self._closed:
                raise RuntimeError("StreamDspEngine has been closed")
            self._last_used_surround = False
            fn = self._final
            process_stereo_f32_kernel(
                stereo,
                self._ps,
                self._pi,
                self._tu,
                self._eff_tf,
                self._eff_tu,
                self._sm_f,
                self._sm_u,
                self._ds,
                self._d_bands,
                self._d_stereo_tgt,
                self._final_ctrl,
                self._sm_band_post_trim,
                self._dry_delay,
                self._p_biquads,
                self._sub_hp_c,
                self._phase_rot_z1,
                self._phase_rot_c,
                self._mono_bass_c,
                self._mono_bass_side,
                self._tr_c_lo,
                self._tr_c_hi,
                self._tr_bands,
                self._agc_split_c,
                self._agc_sc_hp_c,
                self._agc_sc_sh_c,
                self._last_eq_sig,
                self._eq_coeffs,
                self._eq_is_id,
                self._bass_tu,
                self._warmth_in_c,
                self._warmth_hp_c,
                self._warmth_lp_c,
                self._wb1_sc_hp_c,
                self._wb1_sc_sh_c,
                self._last_xo_hz,
                self._xo7_c,
                self._bands,
                self._band_half_sg_m1,
                self._stereo_bands,
                self._glue_sc_hp_c,
                self._glue_sc_sh_c,
                self._k_shelf_c,
                self._k_rlb_a,
                self._r128_biquads,
                self._r128_f,
                self._r128_i,
                self._r128_blocks,
                self._r128_int_counts,
                self._r128_int_pwr,
                self._r128_lra_counts,
                self._r128_lra_pwr,
                fn.f_scalars,
                fn.f_ints,
                fn.f_biquads,
                fn.c4_lo,
                fn.c4_mid,
                fn.c4_hi,
                fn.hb1_pairs,
                fn.hb1_pairs2,
                fn.hb2_pairs,
                fn.hb2_pairs2,
                fn.h_noop_wings,
                fn.lm_fir_wings,
                fn.hm_fir_wings,
                fn.os4_up1_hist,
                fn.os4_up2_hist,
                fn.os4_d2_dly,
                fn.os4_d2_conv,
                fn.os4_d1_dly,
                fn.os4_d1_conv,
                fn.os4_idx,
                fn.os4_win,
                fn.os2_up_hist,
                fn.os2_down_dly,
                fn.os2_down_conv,
                fn.os2_idx,
                fn.tp_up1_hist,
                fn.tp_up2_hist,
                fn.tp_idx,
                fn.dly_buf,
                fn.dly_meta,
                fn.lm_fir_hist,
                fn.lm_fir_state,
                fn.hm_fir_hist,
                fn.hm_fir_state,
                fn.lim_delay,
                fn.lim_front,
                fn.lim_back,
                fn.lim_box1,
                fn.lim_box2,
                fn.lim_istate,
                fn.lim_fstate,
                fn.final_meta_delay,
                fn.blk_s,
                fn.blk_f,
                fn.blk_flags,
                self._blk_wet,
                self._blk_dry,
                self._blk_out,
                self._blk_tr_l,
                self._blk_tr_r,
                self._blk_b_l,
                self._blk_b_r,
                self._blk_in_mom,
                self._blk_falling,
                self._blk_post_agc_wb,
                self._blk_gains,
                self._blk_post_aud,
                self._coupled_scratch,
                self._gate_scratch,
            )

        if orig_channels == 1:
            mono = (0.5 * (stereo[:, 0:1] + stereo[:, 1:2])).astype(np.float32, copy=False)
            if in_place and arr.shape[1] == 1 and arr.flags["WRITEABLE"]:
                arr[:] = mono
                return arr
            return mono
        return stereo

    def process_pcm_bytes(self, data: bytes, pcm_format: str = "f32le", channels: int = 2) -> bytes:
        """Process a chunk of raw interleaved PCM bytes and return processed bytes."""
        if channels < 1 or channels > 8:
            raise ValueError(
                f"StreamDspEngine supports 1 to 8 channels (mono through 7.1), got {channels}"
            )
        if not data:
            return b""
        fmt = pcm_format.lower()
        if fmt in ("f32le", "pcm_f32le") and channels >= 2:
            frame_bytes = 4 * channels
            frames = len(data) // frame_bytes
            if frames == 0:
                return b""
            arr = (
                np.frombuffer(data[: frames * frame_bytes], dtype="<f4")
                .copy()
                .reshape(frames, channels)
            )
            self.process_array(arr, in_place=True)
            return arr.tobytes()

        arr = decode_pcm(data, pcm_format, channels=channels)
        out = self.process_array(arr, in_place=True)
        return encode_pcm(out, pcm_format)

    def metrics(self) -> DspMetricsSnapshot:
        """Snapshot live DSP telemetry."""
        with self._lock:
            if self._closed:
                raise RuntimeError("StreamDspEngine has been closed")
            if self._last_used_surround and self._surround is not None:
                return self._surround.metrics()
            ps = self._ps
            fs_arr = self._final.f_scalars
            tp_lin = (
                float(fs_arr[FS_LAST_TP_LIN])
                * float(ps[PS_SMOOTH_OUT_POST])
                * float(ps[PS_OUT_AUTO_POST_LIN])
                * float(ps[PS_TL_POST_LIN])
            )
            return DspMetricsSnapshot(
                input_rms_db=float(_lin_to_db(math.sqrt(max(0.0, float(ps[PS_METER_IN_RMS_SQ]))))),
                output_rms_db=float(_lin_to_db(math.sqrt(max(0.0, float(ps[PS_METER_OUT_RMS_SQ]))))),
                output_true_peak_dbtp=float(_lin_to_db(tp_lin)),
                agc_gain_db=float(ps[PS_AGC_GAIN_DB]),
                band_gain_db=tuple(float(self._bands[i, BS_COMP_DB]) for i in range(NUM_BANDS)),
                final_limiter_gr_db=float(_lin_to_db(max(1e-6, float(fs_arr[FS_LAST_GR_LIN])))),
                clip_activity_pct=float(fs_arr[FS_CLIP_WIN]),
                glue_gr_db=float(ps[PS_GLUE_GAIN_DB]),
                stereo_band_gain_db=tuple(
                    float(_lin_to_db(float(self._stereo_bands[i, SB_SIDE_GAIN])))
                    for i in range(NUM_STEREO_BANDS)
                ),
                wb1_gr_db=float(ps[PS_WB1_GAIN_DB]),
                agc_bass_gain_db=float(ps[PS_AGC_BASS_GAIN_DB]),
                transient_boost_db=float(ps[PS_TR_PEAK_BOOST_DB]),
            )

    def close(self) -> None:
        """Mark engine closed safely (waits if an active worker call is in flight)."""
        with self._lock:
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


_JIT_WARMED = False
_JIT_WARMUP_LOCK = threading.Lock()


def warmup_jit(sample_rate: int = 48000) -> None:
    """Pre-compile or load cached Numba DSP kernels once before real-time playback.

    Thread-safe: concurrent calls serialize on ``_JIT_WARMUP_LOCK`` so Numba's lazy
    compiler is never entered from two threads simultaneously.
    """
    global _JIT_WARMED
    if _JIT_WARMED:
        return
    with _JIT_WARMUP_LOCK:
        if _JIT_WARMED:
            return
        eng = StreamDspEngine(
            sample_rate=sample_rate, config=StreamDspConfig.from_preset("studio_punch")
        )
        buf = np.zeros((64, 2), dtype=np.float32)
        eng.process_array(buf, in_place=True)
        eng.close()
        _JIT_WARMED = True

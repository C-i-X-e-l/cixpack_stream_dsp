"""Full gain-linked 11-stage 7-band multichannel surround processor (3..8 channels, up to 7.1).

Exact mathematical parity with Rust ``surround.rs`` using a 4-stage L1-cached 64-frame
block-pipelined Numba architecture (fast JIT compilation, zero per-sample allocations,
GIL-free multi-core concurrency):
- Standard SMPTE / ITU / WAV / FLAC / VST3 channel layout:
  3ch (L, R, C), 4ch (L, R, Ls, Rs), 5ch (L, R, C, Ls, Rs),
  6ch / 5.1 (L, R, C, LFE, Ls, Rs), 7ch / 6.1 (L, R, C, LFE, Cs, Ls, Rs),
  8ch / 7.1 (L, R, C, LFE, Lrs, Rrs, Lss, Rss).
- Identical phase-aligned filter banks across all active channel pairs (<= 4 pairs).
- Single shared gain-linked detector across all full-range bed channels for every dynamic
  stage, preserving 360-degree phantom imaging and ITU-R BS.1770-4 surround weighting.
- Dedicated phase-exact LFE path (channel index 3 when ``channels >= 6``) excluded from
  bed sidechain detectors & BS.1770-4 loudness sum, delayed to 0.000-sample alignment with
  the bed, and protected by the shared 4x true-peak safety ceiling limiter.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from ._jit import njit
from .config import CROSSOVER_DEFAULT_HZ, NUM_BANDS, StreamDspConfig
from .py_biquad import (
    biquad_allpass_2nd,
    biquad_bs1770_high_shelf,
    biquad_bs1770_rlb_hp_a,
    biquad_butterworth_hp,
    biquad_butterworth_lp,
    biquad_high_shelf,
    flush_denormal,
    flush_state_array,
    hp2_coeffs,
    lr4_coeffs,
    make_lr4_coeffs_array,
    make_phase_rotator_coeffs,
    tick_ap1,
    tick_ap2,
    tick_biquad,
    tick_hp2,
    tick_lr4_lowpass,
    tick_lr4_split,
    tick_lr4_split_lp_ap,
    tick_rlb_hp2,
    tick_sidechain_weight,
)
from .py_limiter import (
    ALIGN_DELAY_BUF,
    ALIGN_DELAY_MASK,
    FC_ACTIVE_THRESH_HALF,
    FC_BASS_CLIP_KNEE_RATIO,
    FC_BASS_CLIP_NORM,
    FC_BROAD_CEIL,
    FC_CAP_H,
    FC_CEILING_LIN,
    FC_CLIP_BALANCE,
    FC_CLIP_ENABLED,
    FC_CLIP_KNEE_RATIO,
    FC_CLIP_OFFSET_LIN,
    FC_DRIVE_LIN,
    FC_EFF_SPARSE,
    FC_GOV_RATIO,
    FC_IDLE_FLOOR,
    FC_INV_ACTIVE_THRESH,
    FC_LEN,
    FC_LIMITER_ENABLED,
    FC_REL_FINAL_FAST,
    FC_REL_FINAL_FAST_WIDE,
    FC_REL_FINAL_SLOW,
    FC_REL_FINAL_SLOW_WIDE,
    FC_REL_H_FAST,
    FC_REL_H_SLOW,
    FC_REL_HM_FAST,
    FC_REL_HM_SLOW,
    FC_REL_L_FAST,
    FC_REL_L_SLOW,
    FC_REL_LM_FAST,
    FC_REL_LM_SLOW,
    FC_SAFE_CEILING,
    FC_UPPER_CLIP_SCALE,
    FINAL_BLOCK_MAX,
    FS_AP480_A1,
    FS_AP480_A2,
    FS_AP480_B0,
    FS_AP480_B1,
    FS_AP480_B2,
    FS_BASS_LP_A1,
    FS_BASS_LP_A2,
    FS_BASS_LP_B0,
    FS_CLIP_SMOOTH,
    FS_CLIP_WIN,
    FS_ENV_C,
    FS_H_NOOP_CENTER,
    FS_HM_FIR_C0,
    FS_LAST_GR_LIN,
    FS_LAST_TP_LIN,
    FS_LAST_TREBLE_DB,
    FS_LEN,
    FS_LM_FIR_C0,
    FS_PWR_H1,
    FS_PWR_H2,
    FS_PWR_HM1,
    FS_PWR_HM2,
    FS_PWR_L1,
    FS_PWR_L2,
    FS_PWR_LM1,
    FS_PWR_LM2,
    FS_SLEW_FAST_C,
    FS_SMOOTH_BASS_CLIP,
    FS_SMOOTH_DRIVE,
    FS_SMOOTH_GOV_H,
    FS_SMOOTH_GOV_HM,
    FS_SMOOTH_GOV_LM,
    FS_TP_DECAY,
    FS_TREBLE_A1,
    FS_TREBLE_A2,
    FS_TREBLE_B0,
    FS_TREBLE_B1,
    FS_TREBLE_B2,
    FS_UP4_L1_BOUND,
    HB1_HALF,
    HB1_N,
    HB1_N2,
    HB1_PAIRS,
    HB1_UP_N2,
    HB2_HALF,
    HB2_N,
    HB2_N2,
    HB2_PAIRS,
    HM_FIR_HALF,
    HM_FIR_N,
    HM_FIR_N2,
    LF_B1_INV_LEN,
    LF_B1_SUM,
    LF_B2_INV_LEN,
    LF_B2_SUM,
    LF_BACK_MAX,
    LF_REL_FAST,
    LF_REL_SLOW,
    LI_B1_DRIFT,
    LI_B1_IDX,
    LI_B1_LEN,
    LI_B1_NON_UNITY,
    LI_B2_DRIFT,
    LI_B2_IDX,
    LI_B2_LEN,
    LI_B2_NON_UNITY,
    LI_BACK_LEN,
    LI_DELAY_LEN,
    LI_FRONT_LEN,
    LI_PEAK_WIN_LEN,
    LI_WINDOW_STALE,
    LI_WRITE_IDX,
    LM_FIR_HALF,
    LM_FIR_N,
    LM_FIR_N2,
    MAX_LOOKAHEAD_SAMPLES,
    OVERSAMPLER_2X_DELAY,
    OVERSAMPLER_4X_DELAY,
    STAGE6_ALIGN_DELAY,
    _compute_h_noop_ir,
    _hb_down_3d,
    _hb_up_eval_3d,
    _hb_up_push_3d,
    _lim_is_unity,
    _lim_push_window_peak,
    _lim_rebuild_from_meta,
    _os4_clip,
    _sym_dot_3d,
    build_fir_lpf_coeffs,
    build_halfband_pairs,
    soft_clip_sample,
)
from .py_processor import (
    _BAND_NG_REL_DB,
    _BAND_RMS_WINDOW_S,
    _LUFS_MINUS_38_PWR,
    _LUFS_MINUS_42_PWR,
    _LUFS_PLUS_12_PWR,
    _R128_HIST_BINS,
    _R128_RING_BLOCKS,
    _REL_GATE_MINUS_4_5_DB_PWR,
    BS_AUDITION_GAIN,
    BS_COMP_DB,
    BS_COMP_LIN,
    BS_COMP_STEP,
    BS_GATE_DB,
    BS_LIM_GAIN,
    BS_LIM_PWR1,
    BS_LIM_PWR2,
    BS_LIM_PWR_ALPHA,
    BS_RMS_ALPHA,
    BS_RMS_SQ,
    BT_ATT_ALPHA,
    BT_ENV,
    BT_FAST_ALPHA,
    BT_FAST_SQ,
    BT_HP_A1,
    BT_HP_A2,
    BT_HP_B0,
    BT_HP_B1,
    BT_HP_B2,
    BT_LP_A1,
    BT_LP_A2,
    BT_LP_B0,
    BT_LP_B1,
    BT_LP_B2,
    BT_REL_ALPHA,
    BT_SLOW_ALPHA,
    BT_SLOW_SQ,
    CTRL_DECIM,
    DB_ATT_C,
    DB_AUDITION_TARGET,
    DB_LIM_ATT_ALPHA,
    DB_LIM_DIV_SQRT_K,
    DB_LIM_PWR_THRESH,
    DB_LIM_REL_ALPHA,
    DB_LIM_THRESH_LIN,
    DB_POST_TRIM_LIN,
    DB_REL_BASE,
    DB_REL_FAST,
    DB_TARGET_DB,
    DS_AGC_TARGET_DB,
    DS_BASS_IMPACT_NORM,
    DS_BASS_PUNCH_NORM,
    DS_BASS_WARMTH_NORM,
    DS_COUPLING_NORM,
    DS_IN_GAIN_LIN,
    DS_LEN,
    DS_MAKEUP_LIN,
    DS_MB_MAX_CUT_DB,
    DS_MB_SLOPE,
    DS_MB_UP_LIMIT,
    DS_MB_UP_REL_C,
    DS_NG_BASE_DB,
    DS_NG_DEPTH_DB,
    DS_OUT_GAIN_POST_LIN,
    DS_OUT_GAIN_PRE_LIN,
    DS_PROG_REL_NORM,
    NUM_STEREO_BANDS,
    PF_AGC_SIDECHAIN_HPF_HZ,
    PF_BASS_SHAPE_PCT,
    PF_DEEP_BASS_DB,
    PF_FINAL_TREBLE_DB,
    PF_HIGHS_DB,
    PF_LEN,
    PF_MID_BASS_DB,
    PF_OUTPUT_GAIN_DB,
    PF_OUTPUT_LUFS_TARGET_DB,
    PF_PRESENCE_DB,
    PF_XO_0,
    PI_AGC_FREEZE_OPEN,
    PI_AGC_GATE_HOLD_TICKS,
    PI_AGC_SILENCE_RELAX_TICKS,
    PI_AGC_SILENCE_TICKS,
    PI_AGC_SLOPE_INTERVAL_TICKS,
    PI_AGC_SLOPE_NEG_COUNT,
    PI_AGC_SLOPE_TICK,
    PI_AGC_SLOW_GATE_ACTIVE,
    PI_BLOCK_COUNTER,
    PI_DRY_DELAY_IDX,
    PI_EQ_SKIP_MASK,
    PI_FALLING_ACTIVE,
    PI_FALLING_HOLD_RESET_TICKS,
    PI_FALLING_HOLD_TICKS,
    PI_GAINS_SETTLED,
    PI_LEN,
    PI_OUT_AG_BELOW_REL_TICKS,
    PI_OUT_AG_REL_HOLD_TICKS,
    PI_OUT_R128_K_SYNCED,
    PI_PARAMS_SETTLED,
    PI_WARMTH_WAS_ACTIVE,
    PS_AGC_BASS_GAIN_DB,
    PS_AGC_BASS_GAIN_LIN,
    PS_AGC_BASS_RMS_ALPHA,
    PS_AGC_BASS_RMS_SQ,
    PS_AGC_BYPASS_C,
    PS_AGC_FAST_ALPHA,
    PS_AGC_FAST_SQ,
    PS_AGC_GAIN_DB,
    PS_AGC_GAIN_LIN,
    PS_AGC_MOM_ALPHA,
    PS_AGC_MOM_SQ,
    PS_AGC_RMS_ALPHA,
    PS_AGC_RMS_SQ,
    PS_AGC_SLOPE_DB_S,
    PS_AGC_SLOPE_PREV_DB,
    PS_AGC_SLOW3S_ALPHA,
    PS_AGC_SLOW3S_SQ,
    PS_AUDIO_GAIN_SLEW_ALPHA,
    PS_AUDITION_SLEW_ALPHA,
    PS_BLOCK_SLEW_A,
    PS_BLOCK_SLEW_B,
    PS_BYPASS_MIX,
    PS_CACHED_PRE_BOOST,
    PS_CACHED_TOTAL_OUT_LIN,
    PS_CORR_ALPHA,
    PS_CORR_LL,
    PS_CORR_LR,
    PS_CORR_RR,
    PS_GLUE_GAIN_DB,
    PS_GLUE_GAIN_LIN,
    PS_GLUE_RMS_ALPHA,
    PS_GLUE_RMS_SQ,
    PS_LAST_AGC_MOM_DB,
    PS_LAST_SC_HPF_HZ,
    PS_LEN,
    PS_LUFS_ALPHA,
    PS_METER_ALPHA,
    PS_METER_IN_PK_L,
    PS_METER_IN_PK_R,
    PS_METER_IN_RMS_SQ,
    PS_METER_OUT_PK_L,
    PS_METER_OUT_PK_R,
    PS_METER_OUT_RMS_SQ,
    PS_METER_PK_DECAY,
    PS_OUT_AG_IN_PWR,
    PS_OUT_AG_PWR_COEFF,
    PS_OUT_AG_WEIGHT,
    PS_OUT_AUTO_GAIN_DB,
    PS_OUT_AUTO_INT_K,
    PS_OUT_AUTO_MAX_STEP,
    PS_OUT_AUTO_POST_LIN,
    PS_OUT_AUTO_POST_TGT,
    PS_OUT_AUTO_PRE_LIN,
    PS_OUT_AUTO_PRE_TGT,
    PS_OUT_AUTO_SLEW_OFF,
    PS_PARAM_SLEW_ALPHA,
    PS_PHASE_ROT_MIX,
    PS_PRE_TRIM_LUFS_PWR,
    PS_SAMPLE_RATE,
    PS_SMOOTH_IN_GAIN,
    PS_SMOOTH_MAKEUP,
    PS_SMOOTH_OUT_POST,
    PS_SMOOTH_OUT_PRE,
    PS_TL_GAIN_DB,
    PS_TL_INT_K,
    PS_TL_MAX_STEP,
    PS_TL_POST_LIN,
    PS_TL_POST_TGT,
    PS_TL_PRE_LIN,
    PS_TL_PRE_TGT,
    PS_TR_METER_DECAY,
    PS_TR_PEAK_BOOST_DB,
    PS_WB1_GAIN_DB,
    PS_WB1_GAIN_LIN,
    PS_WB1_RMS_ALPHA,
    PS_WB1_RMS_SQ,
    PU_BAND_MUTE_MASK,
    PU_BAND_SOLO_MASK,
    PU_ENABLED,
    PU_LEN,
    PU_OUTPUT_AUTO_GAIN,
    PU_OUTPUT_TARGET_LOCK,
    PU_PHASE_ROTATOR,
    R128F_CTRL_LUFS,
    R128F_CUR_SUM,
    R128F_INT_LUFS,
    R128F_INT_PWR,
    R128F_INV_BLOCK,
    R128F_LRA_LU,
    R128F_LRA_PWR,
    R128F_MOM_ALPHA,
    R128F_MOM_EMA,
    R128F_ST_LUFS,
    R128I_BLOCK_HEAD,
    R128I_BLOCK_LEN,
    R128I_BLOCKS_FILLED,
    R128I_CUR_COUNT,
    R128I_INT_MAX_BIN,
    R128I_INT_TOTAL_N,
    R128I_LRA_MAX_BIN,
    R128I_LRA_TOTAL_N,
    TR_ATT_C,
    TR_BOOST_DB,
    TR_FAST_ALPHA,
    TR_FAST_SQ,
    TR_GAIN_LIN,
    TR_GAIN_STEP,
    TR_LONG_ALPHA,
    TR_LONG_SQ,
    TR_MED_ALPHA,
    TR_MED_SQ,
    TR_PEAK_ENV,
    TR_PEAK_REL_C,
    TR_REL_C,
    DspMetricsSnapshot,
    _clamp,
    _compute_derived_controls,
    _db_to_lin,
    _effective_section_targets,
    _lin_to_db,
    _pack_raw_params,
    _pwr_to_db,
    _r128_accumulate_power,
    _refresh_tone_eq,
    _sanitize_crossovers_inplace,
    _sanitize_params,
    _update_agc_control,
    _update_glue_control,
    _update_transient_restorer,
    _update_wb1_control,
)

MAX_SURROUND_CH = 8
_SURROUND_BS1770_WEIGHT = 1.4125375446227544  # +1.5 dB per ITU-R BS.1770-4
_FRAC_1_SQRT_2 = math.sqrt(0.5)
_SQRT_2 = math.sqrt(2.0)

# Per-pair front biquad table layout (64 slots per pair)
_FBQ_STRIDE = 64
_FBQ_SUBSONIC = 0
_FBQ_TR_BASE = 1  # 7 slots (1..7)
_FBQ_AGC_SPLIT = 8  # 3 slots (8..10)
_FBQ_AGC_SC = 11  # 3 slots (11..13)
_FBQ_EQ_DEEP = 14
_FBQ_EQ_MID = 15
_FBQ_EQ_PRES = 16
_FBQ_EQ_HIGH = 17
_FBQ_IMP_HP = 18
_FBQ_IMP_LP = 19
_FBQ_PUN_HP = 20
_FBQ_PUN_LP = 21
_FBQ_WARM_IN = 22
_FBQ_WARM_HP = 23
_FBQ_WARM_LP = 24  # 2 slots (24..25)
_FBQ_WB1_SC = 26  # 3 slots (26..28)
_FBQ_XO7_BASE = 29  # 26 slots (29..54)
_FBQ_GLUE_SC = 55  # 3 slots (55..57)
_FBQ_IN_K_SH = 58
_FBQ_IN_K_HP = 59
_FBQ_PRE_K_SH = 60
_FBQ_PRE_K_HP = 61
_FBQ_OUT_K_SH = 62
_FBQ_OUT_K_HP = 63

_FIN_BQ_STRIDE = 17

_SI_FINAL_TP_IDX = 0
_SI_CLIP_WAS_ENABLED = 1
_SI_LFE_PRE_TP_LEN = 2
_SI_LFE_PRE_TP_IDX = 3

_SF_BAND0_COMP_ONLY_LIN = 0
_SF_INV_N_BED = 1


def _bs1770_channel_weights(channels: int) -> npt.NDArray[np.float64]:
    w = np.zeros(MAX_SURROUND_CH, dtype=np.float64)
    if channels == 3:
        w[0:3] = 1.0
    elif channels == 4:
        w[0:2] = 1.0
        w[2:4] = _SURROUND_BS1770_WEIGHT
    elif channels == 5:
        w[0:3] = 1.0
        w[3:5] = _SURROUND_BS1770_WEIGHT
    elif 6 <= channels <= 8:
        w[0:3] = 1.0
        w[3] = 0.0
        w[4:channels] = _SURROUND_BS1770_WEIGHT
    else:
        w[0 : min(channels, MAX_SURROUND_CH)] = 1.0
    return w


# ============================================================================
# Compact @njit Primitives
# ============================================================================


@njit(cache=True, inline="always", error_model="numpy")
def _bed_det_power_row(
    mat: npt.NDArray[np.float64],
    row: int,
    is_bed: npt.NDArray[np.int64],
    channels: int,
    inv_n_bed: float,
) -> float:
    sum_sq = 0.0
    max_sq = 0.0
    for ch in range(channels):
        if is_bed[ch] != 0:
            v = mat[row, ch]
            s = v * v
            sum_sq += s
            max_sq = max(max_sq, s)
    a = sum_sq * inv_n_bed
    b = 0.5 * max_sq
    return max(a, b)


@njit(cache=True, inline="always", error_model="numpy")
def _bed_det_power_1d(
    vec: npt.NDArray[np.float64],
    is_bed: npt.NDArray[np.int64],
    channels: int,
    inv_n_bed: float,
) -> float:
    sum_sq = 0.0
    max_sq = 0.0
    for ch in range(channels):
        if is_bed[ch] != 0:
            v = vec[ch]
            s = v * v
            sum_sq += s
            max_sq = max(max_sq, s)
    a = sum_sq * inv_n_bed
    b = 0.5 * max_sq
    return max(a, b)


@njit(cache=True, error_model="numpy")
def _boxcar_process(
    buf: npt.NDArray[np.float64],
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    slot: int,
    which: int,
    x: float,
) -> float:
    if which == 0:
        col_len, col_idx, col_drift, col_nu = LI_B1_LEN, LI_B1_IDX, LI_B1_DRIFT, LI_B1_NON_UNITY
        col_sum, col_inv = LF_B1_SUM, LF_B1_INV_LEN
    else:
        col_len, col_idx, col_drift, col_nu = LI_B2_LEN, LI_B2_IDX, LI_B2_DRIFT, LI_B2_NON_UNITY
        col_sum, col_inv = LF_B2_SUM, LF_B2_INV_LEN

    nu = int(istate[slot, col_nu])
    if x == 1.0 and nu == 0:
        return 1.0
    idx = int(istate[slot, col_idx])
    blen = int(istate[slot, col_len])
    old = buf[slot, idx]
    if old != 1.0:
        nu -= 1
    if x != 1.0:
        nu += 1
    buf[slot, idx] = x
    nxt = idx + 1
    if nxt == blen:
        nxt = 0
    istate[slot, col_idx] = nxt
    istate[slot, col_nu] = nu
    if nu == 0:
        fstate[slot, col_sum] = float(blen)
        istate[slot, col_drift] = 0
        return 1.0
    dc = int(istate[slot, col_drift]) + 1
    if dc >= 1024:
        s = 0.0
        for k in range(blen):
            s += buf[slot, k]
        fstate[slot, col_sum] = s
        istate[slot, col_drift] = 0
    else:
        s = fstate[slot, col_sum] + (x - old)
        fstate[slot, col_sum] = s
        istate[slot, col_drift] = dc
    return s * fstate[slot, col_inv]


@njit(cache=True, error_model="numpy")
def _mclim_rebuild_from_delay(
    lim_delay: npt.NDArray[np.float64],
    lim_front: npt.NDArray[np.float64],
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    slot: int,
    channels: int,
) -> None:
    d = int(istate[slot, LI_DELAY_LEN])
    w = int(istate[slot, LI_WRITE_IDX])
    idx = (d - 1) if w == 0 else (w - 1)
    m = 0.0
    for i in range(d):
        for ch in range(channels):
            v = abs(lim_delay[slot, idx, ch])
            m = max(m, v)
        lim_front[slot, i] = m
        idx = (d - 1) if idx == 0 else (idx - 1)
    lim_front[slot, d] = m
    istate[slot, LI_FRONT_LEN] = int(istate[slot, LI_PEAK_WIN_LEN])
    istate[slot, LI_BACK_LEN] = 0
    fstate[slot, LF_BACK_MAX] = 0.0
    istate[slot, LI_WINDOW_STALE] = 0


@njit(cache=True, error_model="numpy")
def _mclim_step(
    lim_delay: npt.NDArray[np.float64],
    lim_front: npt.NDArray[np.float64],
    lim_back: npt.NDArray[np.float64],
    lim_box1: npt.NDArray[np.float64],
    lim_box2: npt.NDArray[np.float64],
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    slot: int,
    channels: int,
    in_mat: npt.NDArray[np.float64],
    in_row: int,
    out_mat: npt.NDArray[np.float64],
    out_row: int,
    delay_only: bool,
    use_external_pk: bool,
    ext_pk: float,
    ceiling: float,
    rel_fast: float,
    rel_slow: float,
) -> float:
    w = int(istate[slot, LI_WRITE_IDX])
    d = int(istate[slot, LI_DELAY_LEN])
    if delay_only:
        for ch in range(channels):
            out_mat[out_row, ch] = lim_delay[slot, w, ch]
            lim_delay[slot, w, ch] = in_mat[in_row, ch]
        nxt = w + 1
        if nxt == d:
            nxt = 0
        istate[slot, LI_WRITE_IDX] = nxt
        istate[slot, LI_WINDOW_STALE] = 1
        return 1.0

    if (not use_external_pk) and istate[slot, LI_WINDOW_STALE] != 0:
        _mclim_rebuild_from_delay(lim_delay, lim_front, istate, fstate, slot, channels)

    inst_peak = ext_pk
    if not use_external_pk:
        inst_peak = 0.0
        for ch in range(channels):
            v = abs(in_mat[in_row, ch])
            inst_peak = max(inst_peak, v)

    for ch in range(channels):
        out_mat[out_row, ch] = lim_delay[slot, w, ch]
        lim_delay[slot, w, ch] = in_mat[in_row, ch]
    nxt = w + 1
    if nxt == d:
        nxt = 0
    istate[slot, LI_WRITE_IDX] = nxt

    window_pk = _lim_push_window_peak(lim_front, lim_back, istate, fstate, slot, inst_peak)
    if window_pk <= ceiling or window_pk <= 1e-12:
        if _lim_is_unity(istate, fstate, slot):
            return 1.0
        unity_snap = 1.0 - 1e-12
        nf = rel_fast * fstate[slot, LF_REL_FAST] + (1.0 - rel_fast)
        fstate[slot, LF_REL_FAST] = 1.0 if nf >= unity_snap else nf
        ns = rel_slow * fstate[slot, LF_REL_SLOW] + (1.0 - rel_slow)
        fstate[slot, LF_REL_SLOW] = 1.0 if ns >= unity_snap else ns
        g_rel = min(1.0, fstate[slot, LF_REL_FAST] * 0.65 + fstate[slot, LF_REL_SLOW] * 0.35)
        g_b1 = _boxcar_process(lim_box1, istate, fstate, slot, 0, g_rel)
        g_app = _clamp(_boxcar_process(lim_box2, istate, fstate, slot, 1, g_b1), 0.0, 1.0)
        for ch in range(channels):
            out_mat[out_row, ch] *= g_app
        return g_app

    g_min = ceiling / window_pk
    rf = fstate[slot, LF_REL_FAST]
    fstate[slot, LF_REL_FAST] = g_min if g_min < rf else (rel_fast * rf + (1.0 - rel_fast) * g_min)
    rs = fstate[slot, LF_REL_SLOW]
    fstate[slot, LF_REL_SLOW] = g_min if g_min < rs else (rel_slow * rs + (1.0 - rel_slow) * g_min)
    g_rel = min(g_min, fstate[slot, LF_REL_FAST] * 0.65 + fstate[slot, LF_REL_SLOW] * 0.35)
    g_b1 = _boxcar_process(lim_box1, istate, fstate, slot, 0, g_rel)
    g_app = _clamp(_boxcar_process(lim_box2, istate, fstate, slot, 1, g_b1), 0.0, 1.0)
    for ch in range(channels):
        out_mat[out_row, ch] *= g_app
    return g_app


@njit(cache=True, error_model="numpy")
def _os2_clip_3d(
    pair_idx: int,
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    up_hist3d: npt.NDArray[np.float64],
    down_dly3d: npt.NDArray[np.float64],
    down_conv3d: npt.NDArray[np.float64],
    os2_idx: npt.NDArray[np.int64],
    l: float,
    r: float,
    ceiling: float,
    knee: float,
    do_clip: bool,
) -> tuple[float, float, bool]:
    pos, next_up = _hb_up_push_3d(up_hist3d, pair_idx, int(os2_idx[pair_idx, 0]), HB2_N, l, r)
    os2_idx[pair_idx, 0] = next_up
    s0l, s0r, s1l, s1r = _hb_up_eval_3d(hb2_pairs2, up_hist3d, pair_idx, pos, HB2_N, HB2_PAIRS)
    clipped = False
    if do_clip:
        peak2 = max(max(abs(s0l), abs(s0r)), max(abs(s1l), abs(s1r)))
        if peak2 > knee:
            inv_hr = 1.0 / max(1e-6, ceiling - knee)
            s0l, c0 = soft_clip_sample(s0l, ceiling, knee, inv_hr)
            s0r, c1 = soft_clip_sample(s0r, ceiling, knee, inv_hr)
            s1l, c2 = soft_clip_sample(s1l, ceiling, knee, inv_hr)
            s1r, c3 = soft_clip_sample(s1r, ceiling, knee, inv_hr)
            clipped = c0 or c1 or c2 or c3
    out_l, out_r, next_dn = _hb_down_3d(
        hb2_pairs,
        down_dly3d,
        down_conv3d,
        pair_idx,
        int(os2_idx[pair_idx, 1]),
        HB2_N,
        HB2_PAIRS,
        0,
        s0l,
        s0r,
        s1l,
        s1r,
    )
    os2_idx[pair_idx, 1] = next_dn
    return out_l, out_r, clipped


@njit(cache=True, error_model="numpy")
def _fir_lpf_3d(
    pair_idx: int,
    c0: float,
    wings: npt.NDArray[np.float64],
    hist3d: npt.NDArray[np.float64],
    state: npt.NDArray[np.int64],
    half: int,
    n_ring: int,
    xl: float,
    xr: float,
) -> tuple[float, float]:
    idx = int(state[pair_idx, 0])
    zrun = int(state[pair_idx, 1])
    if xl == 0.0 and xr == 0.0:
        if zrun >= 2 * half + 1:
            return 0.0, 0.0
        zrun += 1
    else:
        zrun = 0
    state[pair_idx, 1] = zrun
    hist3d[pair_idx, idx, 0] = xl
    hist3d[pair_idx, idx, 1] = xr
    hist3d[pair_idx, idx + n_ring, 0] = xl
    hist3d[pair_idx, idx + n_ring, 1] = xr
    state[pair_idx, 0] = (idx + 1) & (n_ring - 1)
    center = idx + n_ring - half
    wl, wr = _sym_dot_3d(wings, hist3d, pair_idx, center + 1, center - 1, half)
    return c0 * hist3d[pair_idx, center, 0] + wl, c0 * hist3d[pair_idx, center, 1] + wr


@njit(cache=True, error_model="numpy")
def _surround_replay_split_clippers(
    num_pairs: int,
    hb1_pairs: npt.NDArray[np.float64],
    hb1_pairs2: npt.NDArray[np.float64],
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    h_noop_wings: npt.NDArray[np.float64],
    h_noop_center: float,
    up4_l1_bound: float,
    dly_buf: npt.NDArray[np.float64],
    dly_meta: npt.NDArray[np.int64],
    os2_up: npt.NDArray[np.float64],
    os2_ddly: npt.NDArray[np.float64],
    os2_dconv: npt.NDArray[np.float64],
    os2_idx: npt.NDArray[np.int64],
    os4_up1: npt.NDArray[np.float64],
    os4_up2: npt.NDArray[np.float64],
    os4_d2_dly: npt.NDArray[np.float64],
    os4_d2_conv: npt.NDArray[np.float64],
    os4_d1_dly: npt.NDArray[np.float64],
    os4_d1_conv: npt.NDArray[np.float64],
    os4_idx: npt.NDArray[np.int64],
    os4_win: npt.NDArray[np.float64],
) -> None:
    for p in range(num_pairs):
        os2_up[p, :, :] = 0.0
        os2_ddly[p, :, :] = 0.0
        os2_dconv[p, :, :] = 0.0
        os2_idx[p, 0] = 0
        os2_idx[p, 1] = 0
        d_lm = p * 5 + 0
        lm_w = int(dly_meta[d_lm, 1])
        for back in range(32, 0, -1):
            r = (lm_w - back) & ALIGN_DELAY_MASK
            _os2_clip_3d(
                p, hb2_pairs, hb2_pairs2, os2_up, os2_ddly, os2_dconv, os2_idx,
                dly_buf[d_lm, r, 0], dly_buf[d_lm, r, 1], 1.0e6, 1.0e6, False,
            )

        slot_hm = p * 3 + 0
        os4_up1[slot_hm, :, :] = 0.0
        os4_up2[slot_hm, :, :] = 0.0
        os4_d2_dly[slot_hm, :, :] = 0.0
        os4_d2_conv[slot_hm, :, :] = 0.0
        os4_d1_dly[slot_hm, :, :] = 0.0
        os4_d1_conv[slot_hm, :, :] = 0.0
        for j in range(8):
            os4_idx[slot_hm, j] = 0
        os4_win[slot_hm, 0] = 0.0
        os4_win[slot_hm, 1] = 0.0
        d_hm = p * 5 + 1
        hm_w = int(dly_meta[d_hm, 1])
        for back in range(112, 0, -1):
            r = (hm_w - back) & ALIGN_DELAY_MASK
            _os4_clip(
                slot_hm, hb1_pairs, hb1_pairs2, hb2_pairs, hb2_pairs2, h_noop_wings,
                h_noop_center, up4_l1_bound, os4_up1, os4_up2, os4_d2_dly, os4_d2_conv,
                os4_d1_dly, os4_d1_conv, os4_idx, os4_win,
                dly_buf[d_hm, r, 0], dly_buf[d_hm, r, 1], 1.0e6, 1.0e6, False,
            )


@njit(cache=True, error_model="numpy")
def _surround_update_treble_trim(
    fs: float,
    treble_db: float,
    num_pairs: int,
    f_scalars: npt.NDArray[np.float64],
    fin_bq: npt.NDArray[np.float64],
) -> None:
    target = 0.0 if abs(treble_db) < 0.01 else treble_db
    last = f_scalars[FS_LAST_TREBLE_DB]
    if abs(target - last) > 0.015 or (target == 0.0 and last != 0.0):
        f_scalars[FS_LAST_TREBLE_DB] = target
        if target == 0.0:
            f_scalars[FS_TREBLE_B0] = 1.0
            f_scalars[FS_TREBLE_B1] = 0.0
            f_scalars[FS_TREBLE_B2] = 0.0
            f_scalars[FS_TREBLE_A1] = 0.0
            f_scalars[FS_TREBLE_A2] = 0.0
            for p in range(num_pairs):
                idx = p * _FIN_BQ_STRIDE + 16
                fin_bq[idx, 0] = 0.0
                fin_bq[idx, 1] = 0.0
                fin_bq[idx, 2] = 0.0
                fin_bq[idx, 3] = 0.0
        else:
            b0, b1, b2, a1, a2 = biquad_high_shelf(fs, 6500.0, 0.75, target)
            f_scalars[FS_TREBLE_B0] = b0
            f_scalars[FS_TREBLE_B1] = b1
            f_scalars[FS_TREBLE_B2] = b2
            f_scalars[FS_TREBLE_A1] = a1
            f_scalars[FS_TREBLE_A2] = a2


@njit(cache=True, error_model="numpy")
def _surround_block_housekeeping(
    num_pairs: int,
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
    agc_sc_hp_c: npt.NDArray[np.float64],
    last_xo_hz: npt.NDArray[np.float64],
    xo7_c: npt.NDArray[np.float64],
    f_scalars: npt.NDArray[np.float64],
    fin_bq: npt.NDArray[np.float64],
    front_bq: npt.NDArray[np.float64],
    phase_rot_z1: npt.NDArray[np.float64],
    tr_bands: npt.NDArray[np.float64],
    bands: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    lim_fstate: npt.NDArray[np.float64],
) -> None:
    """64-sample block parameter slew, denormal flush, and identity EQ skip update."""
    if pi[PI_PARAMS_SETTLED] == 0:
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
        p0, p1, p2 = sm_f[PF_XO_0], sm_f[PF_XO_0 + 1], sm_f[PF_XO_0 + 2]
        p3, p4, p5 = sm_f[PF_XO_0 + 3], sm_f[PF_XO_0 + 4], sm_f[PF_XO_0 + 5]
        for i in range(6):
            prev = sm_f[PF_XO_0 + i]
            nxt = np.float32(a * prev + b * eff_tf[PF_XO_0 + i])
            if nxt != prev:
                sm_f[PF_XO_0 + i] = nxt
                xo_slewed = True
        if xo_slewed:
            _sanitize_crossovers_inplace(sm_f, PF_XO_0)
            if (
                sm_f[PF_XO_0] != p0
                or sm_f[PF_XO_0 + 1] != p1
                or sm_f[PF_XO_0 + 2] != p2
                or sm_f[PF_XO_0 + 3] != p3
                or sm_f[PF_XO_0 + 4] != p4
                or sm_f[PF_XO_0 + 5] != p5
            ):
                changed = True
        if not changed:
            pi[PI_PARAMS_SETTLED] = 1
        else:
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
            _surround_update_treble_trim(
                fs, float(sm_f[PF_FINAL_TREBLE_DB]), num_pairs, f_scalars, fin_bq
            )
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

    flush_state_array(front_bq)
    flush_state_array(phase_rot_z1)
    flush_state_array(fin_bq)
    for tb_i in range(3):
        tr_bands[tb_i, TR_FAST_SQ] = flush_denormal(tr_bands[tb_i, TR_FAST_SQ])
        tr_bands[tb_i, TR_MED_SQ] = flush_denormal(tr_bands[tb_i, TR_MED_SQ])
        tr_bands[tb_i, TR_LONG_SQ] = flush_denormal(tr_bands[tb_i, TR_LONG_SQ])
        tr_bands[tb_i, TR_PEAK_ENV] = flush_denormal(tr_bands[tb_i, TR_PEAK_ENV])
        tr_bands[tb_i, TR_BOOST_DB] = flush_denormal(tr_bands[tb_i, TR_BOOST_DB])
    ps[PS_TR_PEAK_BOOST_DB] = flush_denormal(ps[PS_TR_PEAK_BOOST_DB])
    ps[PS_AGC_RMS_SQ] = flush_denormal(ps[PS_AGC_RMS_SQ])
    ps[PS_AGC_FAST_SQ] = flush_denormal(ps[PS_AGC_FAST_SQ])
    ps[PS_AGC_MOM_SQ] = flush_denormal(ps[PS_AGC_MOM_SQ])
    ps[PS_AGC_SLOW3S_SQ] = flush_denormal(ps[PS_AGC_SLOW3S_SQ])
    ps[PS_AGC_BASS_RMS_SQ] = flush_denormal(ps[PS_AGC_BASS_RMS_SQ])
    ps[PS_WB1_RMS_SQ] = flush_denormal(ps[PS_WB1_RMS_SQ])
    ps[PS_GLUE_RMS_SQ] = flush_denormal(ps[PS_GLUE_RMS_SQ])
    ps[PS_PRE_TRIM_LUFS_PWR] = flush_denormal(ps[PS_PRE_TRIM_LUFS_PWR])
    r128_f[0, R128F_MOM_EMA] = flush_denormal(r128_f[0, R128F_MOM_EMA])
    r128_f[1, R128F_MOM_EMA] = flush_denormal(r128_f[1, R128F_MOM_EMA])
    for bi in range(NUM_BANDS):
        bands[bi, BS_RMS_SQ] = flush_denormal(bands[bi, BS_RMS_SQ])
        bands[bi, BS_LIM_PWR1] = flush_denormal(bands[bi, BS_LIM_PWR1])
        bands[bi, BS_LIM_PWR2] = flush_denormal(bands[bi, BS_LIM_PWR2])
    for k in (
        FS_PWR_L1,
        FS_PWR_L2,
        FS_PWR_LM1,
        FS_PWR_LM2,
        FS_PWR_HM1,
        FS_PWR_HM2,
        FS_PWR_H1,
        FS_PWR_H2,
        FS_LAST_TP_LIN,
        FS_CLIP_WIN,
        FS_SMOOTH_BASS_CLIP,
    ):
        f_scalars[k] = flush_denormal(f_scalars[k])
    for sl in range(5):
        lim_fstate[sl, LF_REL_FAST] = flush_denormal(lim_fstate[sl, LF_REL_FAST])
        lim_fstate[sl, LF_REL_SLOW] = flush_denormal(lim_fstate[sl, LF_REL_SLOW])
    for eq_i in range(4):
        if eq_is_id[eq_i] != 0 and (int(pi[PI_EQ_SKIP_MASK]) & (1 << eq_i)) == 0:
            for p in range(num_pairs):
                idx = p * _FBQ_STRIDE + _FBQ_EQ_DEEP + eq_i
                front_bq[idx, 0] = 0.0
                front_bq[idx, 1] = 0.0
                front_bq[idx, 2] = 0.0
                front_bq[idx, 3] = 0.0
            pi[PI_EQ_SKIP_MASK] |= 1 << eq_i


@njit(cache=True, error_model="numpy")
def _sur_step_gains_block(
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
    sa = ps[PS_PARAM_SLEW_ALPHA]
    ga = ps[PS_AUDIO_GAIN_SLEW_ALPHA]
    aa = ps[PS_AUDITION_SLEW_ALPHA]
    tgt_byp = 1.0 if tu[PU_ENABLED] != 0 else 0.0
    for i in range(n):
        if pi[PI_GAINS_SETTLED] == 0:
            max_err = 0.0
            d = tgt_byp - ps[PS_BYPASS_MIX]
            if abs(d) <= 1e-7:
                ps[PS_BYPASS_MIX] = tgt_byp
            else:
                ps[PS_BYPASS_MIX] += sa * d
                max_err = max(max_err, abs(d))

            # Unrolled scalar slews
            for idx_k in range(8):
                if idx_k == 0:
                    ci, tv = PS_SMOOTH_IN_GAIN, ds[DS_IN_GAIN_LIN]
                elif idx_k == 1:
                    ci, tv = PS_SMOOTH_OUT_PRE, ds[DS_OUT_GAIN_PRE_LIN]
                elif idx_k == 2:
                    ci, tv = PS_SMOOTH_OUT_POST, ds[DS_OUT_GAIN_POST_LIN]
                elif idx_k == 3:
                    ci, tv = PS_SMOOTH_MAKEUP, ds[DS_MAKEUP_LIN]
                elif idx_k == 4:
                    ci, tv = PS_OUT_AUTO_PRE_LIN, ps[PS_OUT_AUTO_PRE_TGT]
                elif idx_k == 5:
                    ci, tv = PS_OUT_AUTO_POST_LIN, ps[PS_OUT_AUTO_POST_TGT]
                elif idx_k == 6:
                    ci, tv = PS_TL_PRE_LIN, ps[PS_TL_PRE_TGT]
                else:
                    ci, tv = PS_TL_POST_LIN, ps[PS_TL_POST_TGT]
                d = tv - ps[ci]
                if abs(d) <= 1e-7:
                    ps[ci] = tv
                else:
                    ps[ci] += ga * d
                    max_err = max(max_err, abs(d))

            for b in range(NUM_BANDS):
                d = d_bands[b, DB_POST_TRIM_LIN] - sm_band_post_trim[b]
                if abs(d) <= 1e-7:
                    sm_band_post_trim[b] = d_bands[b, DB_POST_TRIM_LIN]
                else:
                    sm_band_post_trim[b] += ga * d
                    max_err = max(max_err, abs(d))
                d = d_bands[b, DB_AUDITION_TARGET] - bands[b, BS_AUDITION_GAIN]
                if abs(d) <= 1e-7:
                    bands[b, BS_AUDITION_GAIN] = d_bands[b, DB_AUDITION_TARGET]
                else:
                    bands[b, BS_AUDITION_GAIN] += aa * d
                    max_err = max(max_err, abs(d))

            ps[PS_CACHED_PRE_BOOST] = (
                ps[PS_SMOOTH_OUT_PRE] * ps[PS_OUT_AUTO_PRE_LIN] * ps[PS_TL_PRE_LIN]
            )
            ps[PS_CACHED_TOTAL_OUT_LIN] = (
                ps[PS_SMOOTH_OUT_POST] * ps[PS_OUT_AUTO_POST_LIN] * ps[PS_TL_POST_LIN]
            )
            if max_err <= 1e-7 and pi[PI_PARAMS_SETTLED] != 0:
                pi[PI_GAINS_SETTLED] = 1

        blk_gains[i, 0] = ps[PS_SMOOTH_IN_GAIN]
        blk_gains[i, 1] = ps[PS_SMOOTH_MAKEUP]
        blk_gains[i, 2] = ps[PS_CACHED_PRE_BOOST]
        blk_gains[i, 3] = ps[PS_CACHED_TOTAL_OUT_LIN]
        blk_gains[i, 4] = ps[PS_BYPASS_MIX]
        for b in range(NUM_BANDS):
            blk_post_aud[i, b] = sm_band_post_trim[b] * bands[b, BS_AUDITION_GAIN]


@njit(cache=True, error_model="numpy")
def _surround_update_multiband_control(
    post_agc_wb_db: float,
    falling: bool,
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    bands: npt.NDArray[np.float64],
    sf: npt.NDArray[np.float64],
    coupled: npt.NDArray[np.float64],
    gate_atten: npt.NDArray[np.float64],
) -> None:
    mb_slope = ds[DS_MB_SLOPE]
    mb_active = mb_slope >= 1e-4
    for b in range(NUM_BANDS):
        coupled[b] = 0.0
        gate_atten[b] = 0.0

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
                coupled[b] = 0.0
                below = min(exp_thresh - level_db, 24.0)
                gate_atten[b] = -min(below * 0.65, ng_depth)
            else:
                up_taper = _clamp((level_db - exp_thresh) * (1.0 / 12.0), 0.0, 1.0)
                delta_db = d_bands[b, DB_TARGET_DB] - level_db
                coupled[b] = _clamp(delta_db * mb_slope, mb_max_cut, eff_mb_up_limit * up_taper)

        cpl = ds[DS_COUPLING_NORM]
        if cpl > 0.001:
            bass_mean = 0.5 * (coupled[0] + coupled[1])
            upper_mean = (coupled[2] + coupled[3] + coupled[4] + coupled[5] + coupled[6]) * 0.2
            mean_pull = 0.22 * cpl
            coupled[0] += (bass_mean - coupled[0]) * mean_pull
            coupled[1] += (bass_mean - coupled[1]) * mean_pull
            for b in range(2, NUM_BANDS):
                coupled[b] += (upper_mean - coupled[b]) * mean_pull
            max_step = 14.0 - 11.5 * cpl
            max_step_b2 = max(max_step, 6.0)
            for b in range(1, NUM_BANDS):
                step = max_step_b2 if b == 2 else max_step
                diff = coupled[b] - coupled[b - 1]
                if diff > step:
                    excess = (diff - step) * 0.5
                    if b == 2:
                        coupled[b - 1] += excess
                    else:
                        coupled[b] -= excess
                        coupled[b - 1] += excess
                elif diff < -step:
                    excess = (-step - diff) * 0.5
                    coupled[b] += excess
                    coupled[b - 1] -= excess
            for b in range(NUM_BANDS - 1, 0, -1):
                step = max_step_b2 if b == 2 else max_step
                diff = coupled[b] - coupled[b - 1]
                if diff > step:
                    excess = (diff - step) * 0.5
                    if b == 2:
                        coupled[b - 1] += excess
                    else:
                        coupled[b] -= excess
                        coupled[b - 1] += excess
                elif diff < -step:
                    excess = (-step - diff) * 0.5
                    coupled[b] += excess
                    coupled[b - 1] -= excess

    prog_rel = ds[DS_PROG_REL_NORM]
    up_rel_c = ds[DS_MB_UP_REL_C]
    inv_decim = 1.0 / float(CTRL_DECIM)
    for b in range(NUM_BANDS):
        cur_c = bands[b, BS_COMP_DB]
        target_g = coupled[b]
        if target_g < cur_c:
            c = d_bands[b, DB_ATT_C]
            cur_c = c * cur_c + (1.0 - c) * target_g
        elif cur_c < 0.0:
            step_target = min(target_g, 0.0) if (mb_active and falling) else target_g
            depth = (
                _clamp(
                    max(-cur_c * 0.1, (min(step_target, 0.0) - cur_c) * (1.0 / 6.0)),
                    0.0,
                    1.0,
                )
                * prog_rel
            )
            c = d_bands[b, DB_REL_BASE] * (1.0 - depth) + d_bands[b, DB_REL_FAST] * depth
            nxt = c * cur_c + (1.0 - c) * step_target
            cur_c = 0.0 if (mb_active and target_g > 0.0 and nxt >= 0.0) else nxt
        elif mb_active and falling:
            pass
        elif mb_active:
            cur_c = up_rel_c * cur_c + (1.0 - up_rel_c) * target_g
        else:
            c = d_bands[b, DB_REL_FAST]
            cur_c = c * cur_c + (1.0 - c) * target_g
        bands[b, BS_COMP_DB] = cur_c

        cur_g = bands[b, BS_GATE_DB]
        tgt_gate = gate_atten[b]
        gc = d_bands[b, DB_REL_BASE] if tgt_gate < cur_g else d_bands[b, DB_ATT_C]
        cur_g = gc * cur_g + (1.0 - gc) * tgt_gate
        bands[b, BS_GATE_DB] = cur_g

        sum_db = cur_c + cur_g
        next_lin = 1.0 if sum_db == 0.0 else _db_to_lin(sum_db)
        bands[b, BS_COMP_STEP] = (next_lin - bands[b, BS_COMP_LIN]) * inv_decim
    sf[_SF_BAND0_COMP_ONLY_LIN] = _db_to_lin(bands[0, BS_COMP_DB])


# ============================================================================
# 4 Compact Block-Pipelined Stage Kernels (Fast Compile + L1-Resident Execution)
# ============================================================================


@njit(cache=True, error_model="numpy")
def _sur_stage1_to_6_block(
    buf: npt.NDArray[np.float32],
    pos: int,
    n: int,
    base_ctr: int,
    channels: int,
    num_pairs: int,
    has_lfe: bool,
    is_bed: npt.NDArray[np.int64],
    bs1770_w: npt.NDArray[np.float64],
    inv_n_bed: float,
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    tu: npt.NDArray[np.int64],
    sm_f: npt.NDArray[np.float32],
    sm_u: npt.NDArray[np.int64],
    ds: npt.NDArray[np.float64],
    dry_delay: npt.NDArray[np.float64],
    front_bq: npt.NDArray[np.float64],
    sub_hp_c: npt.NDArray[np.float64],
    phase_rot_z1: npt.NDArray[np.float64],
    phase_rot_c: npt.NDArray[np.float64],
    tr_c_lo: npt.NDArray[np.float64],
    tr_c_hi: npt.NDArray[np.float64],
    tr_bands: npt.NDArray[np.float64],
    agc_split_c: npt.NDArray[np.float64],
    agc_sc_hp_c: npt.NDArray[np.float64],
    agc_sc_sh_c: npt.NDArray[np.float64],
    eq_coeffs: npt.NDArray[np.float64],
    bass_tu: npt.NDArray[np.float64],
    warmth_in_c: npt.NDArray[np.float64],
    warmth_hp_c: npt.NDArray[np.float64],
    warmth_lp_c: npt.NDArray[np.float64],
    k_shelf_c: npt.NDArray[np.float64],
    k_rlb_a: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    r128_int_counts: npt.NDArray[np.int64],
    r128_int_pwr: npt.NDArray[np.float64],
    r128_lra_counts: npt.NDArray[np.int64],
    r128_lra_pwr: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_dry: npt.NDArray[np.float64],
    blk_s6: npt.NDArray[np.float64],
    blk_lfe: npt.NDArray[np.float64],
    blk_in_mom: npt.NDArray[np.float64],
    blk_post_agc_wb: npt.NDArray[np.float64],
    blk_falling: npt.NDArray[np.int64],
    tmp: npt.NDArray[np.float64],
) -> None:
    """Input metering + R128 + Dry delay + Stages 1..6 over <=64 surround frames."""
    dry_len = dry_delay.shape[0]
    d_idx = int(pi[PI_DRY_DELAY_IDX])
    pk_dec = ps[PS_METER_PK_DECAY]
    m_alpha = ps[PS_METER_ALPHA]
    ks0, ks1, ks2, ks3, ks4 = k_shelf_c[0], k_shelf_c[1], k_shelf_c[2], k_shelf_c[3], k_shelf_c[4]
    kr0, kr1 = k_rlb_a[0], k_rlb_a[1]
    sh0, sh1, sh2 = sub_hp_c[0], sub_hp_c[1], sub_hp_c[2]
    tlo0, tlo1, tlo2 = tr_c_lo[0], tr_c_lo[1], tr_c_lo[2]
    thi0, thi1, thi2 = tr_c_hi[0], tr_c_hi[1], tr_c_hi[2]
    as0, as1, as2 = agc_split_c[0], agc_split_c[1], agc_split_c[2]
    ah0, ah1, ah2 = agc_sc_hp_c[0], agc_sc_hp_c[1], agc_sc_hp_c[2]
    ash0, ash1, ash2, ash3, ash4 = (
        agc_sc_sh_c[0], agc_sc_sh_c[1], agc_sc_sh_c[2], agc_sc_sh_c[3], agc_sc_sh_c[4]
    )
    pr_en = tu[PU_PHASE_ROTATOR] != 0
    eq_skip = int(pi[PI_EQ_SKIP_MASK])
    impact = ds[DS_BASS_IMPACT_NORM]
    punch = ds[DS_BASS_PUNCH_NORM]
    warmth = ds[DS_BASS_WARMTH_NORM]

    # tmp rows: 0=raw, 1=s1, 2=tr0, 3=tr1, 4=tr2, 5=s4, 6=agc_sc, 7=agc_lo, 8=agc_ap, 9=s5, 10=bp
    for i in range(n):
        ctrl_tick = ((base_ctr + i) & (CTRL_DECIM - 1)) == 0
        for ch in range(channels):
            v = float(buf[pos + i, ch])
            tmp[0, ch] = _clamp(v, -16.0, 16.0) if math.isfinite(v) else 0.0
        for ch in range(channels, MAX_SURROUND_CH):
            tmp[0, ch] = 0.0

        in_pwr = _bed_det_power_row(tmp, 0, is_bed, channels, inv_n_bed)
        ps[PS_METER_IN_RMS_SQ] += m_alpha * (in_pwr - ps[PS_METER_IN_RMS_SQ])
        pk_l = 0.0
        pk_r = 0.0
        in_z = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            x0 = tmp[0, c0]
            x1 = tmp[0, c1] if c1 < channels else 0.0
            pb = p * _FBQ_STRIDE
            sl0, sl1 = tick_biquad(front_bq, pb + _FBQ_IN_K_SH, x0, x1, ks0, ks1, ks2, ks3, ks4)
            k0, k1 = tick_rlb_hp2(front_bq, pb + _FBQ_IN_K_HP, sl0, sl1, kr0, kr1)
            in_z += bs1770_w[c0] * k0 * k0
            if c1 < channels:
                in_z += bs1770_w[c1] * k1 * k1
            ax0 = abs(x0)
            if c0 == 2:
                pk_l = max(pk_l, ax0)
                pk_r = max(pk_r, ax0)
            else:
                pk_l = max(pk_l, ax0)
            if c1 < channels and not (has_lfe and c1 == 3):
                pk_r = max(pk_r, abs(x1))
        ps[PS_METER_IN_PK_L] = max(ps[PS_METER_IN_PK_L] * pk_dec, pk_l)
        ps[PS_METER_IN_PK_R] = max(ps[PS_METER_IN_PK_R] * pk_dec, pk_r)
        _r128_accumulate_power(
            0, in_z, r128_f, r128_i, r128_blocks, r128_int_counts, r128_int_pwr, r128_lra_counts, r128_lra_pwr
        )
        blk_in_mom[i] = r128_f[0, R128F_MOM_EMA]

        for ch in range(channels):
            blk_dry[i, ch] = dry_delay[d_idx, ch]
            dry_delay[d_idx, ch] = tmp[0, ch]
        d_idx += 1
        if d_idx == dry_len:
            d_idx = 0

        # Stage 1: Input trim + 25 Hz subsonic HPF
        in_g = blk_gains[i, 0]
        for ch in range(MAX_SURROUND_CH):
            tmp[1, ch] = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            y0, y1 = tick_hp2(
                front_bq, p * _FBQ_STRIDE + _FBQ_SUBSONIC, tmp[0, c0] * in_g, tmp[0, c1] * in_g, sh0, sh1, sh2
            )
            tmp[1, c0] = y0
            if c1 < channels:
                tmp[1, c1] = y1
        if has_lfe:
            lfe = tmp[1, 3]
            tmp[1, 3] = 0.0
        else:
            lfe = 0.0

        # Stage 2: Phase Rotator (bed only)
        if pr_en or ps[PS_PHASE_ROT_MIX] > 1e-4:
            tgt_pr = 1.0 if pr_en else 0.0
            rm = ps[PS_PHASE_ROT_MIX] + ps[PS_PARAM_SLEW_ALPHA] * (tgt_pr - ps[PS_PHASE_ROT_MIX])
            ps[PS_PHASE_ROT_MIX] = rm
            if rm <= 1e-4 and not pr_en:
                ps[PS_PHASE_ROT_MIX] = 0.0
                phase_rot_z1[:, :] = 0.0
            else:
                prc0, prc1, prc2, prc3 = phase_rot_c[0], phase_rot_c[1], phase_rot_c[2], phase_rot_c[3]
                for p in range(num_pairs):
                    c0 = p * 2
                    c1 = c0 + 1
                    prb = p * 4
                    r0, r1 = tick_ap1(phase_rot_z1, prb, tmp[1, c0], tmp[1, c1], prc0)
                    r0, r1 = tick_ap1(phase_rot_z1, prb + 1, r0, r1, prc1)
                    r0, r1 = tick_ap1(phase_rot_z1, prb + 2, r0, r1, prc2)
                    r0, r1 = tick_ap1(phase_rot_z1, prb + 3, r0, r1, prc3)
                    if rm > 0.9999:
                        tmp[1, c0] = r0
                        if c1 < channels and not (has_lfe and c1 == 3):
                            tmp[1, c1] = r1
                    else:
                        tmp[1, c0] += rm * (r0 - tmp[1, c0])
                        if c1 < channels and not (has_lfe and c1 == 3):
                            tmp[1, c1] += rm * (r1 - tmp[1, c1])

        # Stage 4: Linked 3-Band Transient Restorer
        for r_i in range(2, 5):
            for ch in range(channels):
                tmp[r_i, ch] = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            tb = p * _FBQ_STRIDE + _FBQ_TR_BASE
            lol, lor, upl, upr = tick_lr4_split(front_bq, tb, tmp[1, c0], tmp[1, c1], tlo0, tlo1, tlo2)
            b0l, b0r = tick_ap2(front_bq, tb + 3, lol, lor, thi1, thi2)
            b1l, b1r, b2l, b2r = tick_lr4_split(front_bq, tb + 4, upl, upr, thi0, thi1, thi2)
            tmp[2, c0] = b0l
            tmp[3, c0] = b1l
            tmp[4, c0] = b2l
            if c1 < channels and not (has_lfe and c1 == 3):
                tmp[2, c1] = b0r
                tmp[3, c1] = b1r
                tmp[4, c1] = b2r
        for b in range(3):
            row_b = 2 + b
            pwr = _bed_det_power_row(tmp, row_b, is_bed, channels, inv_n_bed)
            pk = 0.0
            for ch in range(channels):
                if is_bed[ch] != 0:
                    av = abs(tmp[row_b, ch])
                    pk = max(pk, av)
            tr_bands[b, TR_FAST_SQ] += tr_bands[b, TR_FAST_ALPHA] * (pwr - tr_bands[b, TR_FAST_SQ])
            tr_bands[b, TR_MED_SQ] += tr_bands[b, TR_MED_ALPHA] * (pwr - tr_bands[b, TR_MED_SQ])
            tr_bands[b, TR_LONG_SQ] += tr_bands[b, TR_LONG_ALPHA] * (pwr - tr_bands[b, TR_LONG_SQ])
            tr_bands[b, TR_PEAK_ENV] = max(tr_bands[b, TR_PEAK_ENV] * tr_bands[b, TR_PEAK_REL_C], pk)
        if ctrl_tick:
            _update_transient_restorer(ds, ps, tr_bands)
        for b in range(3):
            tr_bands[b, TR_GAIN_LIN] += tr_bands[b, TR_GAIN_STEP]
        tg0, tg1, tg2 = tr_bands[0, TR_GAIN_LIN], tr_bands[1, TR_GAIN_LIN], tr_bands[2, TR_GAIN_LIN]
        for ch in range(MAX_SURROUND_CH):
            if ch < channels and is_bed[ch] != 0:
                tmp[5, ch] = tmp[2, ch] * tg0 + tmp[3, ch] * tg1 + tmp[4, ch] * tg2
            else:
                tmp[5, ch] = 0.0

        # Stage 5: Linked Two-Band Gated AGC
        for r_i in range(6, 9):
            for ch in range(channels):
                tmp[r_i, ch] = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            pb = p * _FBQ_STRIDE
            sc0, sc1 = tick_sidechain_weight(
                front_bq, pb + _FBQ_AGC_SC, tmp[5, c0], tmp[5, c1], ah0, ah1, ah2, ash0, ash1, ash2, ash3, ash4
            )
            lo0, lo1, ap0, ap1 = tick_lr4_split_lp_ap(
                front_bq, pb + _FBQ_AGC_SPLIT, tmp[5, c0], tmp[5, c1], as0, as1, as2
            )
            tmp[6, c0] = sc0
            tmp[7, c0] = lo0
            tmp[8, c0] = ap0
            if c1 < channels and not (has_lfe and c1 == 3):
                tmp[6, c1] = sc1
                tmp[7, c1] = lo1
                tmp[8, c1] = ap1
        agc_pwr = _bed_det_power_row(tmp, 6, is_bed, channels, inv_n_bed)
        ps[PS_AGC_RMS_SQ] += ps[PS_AGC_RMS_ALPHA] * (agc_pwr - ps[PS_AGC_RMS_SQ])
        ps[PS_AGC_FAST_SQ] += ps[PS_AGC_FAST_ALPHA] * (agc_pwr - ps[PS_AGC_FAST_SQ])
        ps[PS_AGC_MOM_SQ] += ps[PS_AGC_MOM_ALPHA] * (agc_pwr - ps[PS_AGC_MOM_SQ])
        ps[PS_AGC_SLOW3S_SQ] += ps[PS_AGC_SLOW3S_ALPHA] * (agc_pwr - ps[PS_AGC_SLOW3S_SQ])
        agc_bpwr = _bed_det_power_row(tmp, 7, is_bed, channels, inv_n_bed)
        ps[PS_AGC_BASS_RMS_SQ] += ps[PS_AGC_BASS_RMS_ALPHA] * (agc_bpwr - ps[PS_AGC_BASS_RMS_SQ])
        if ctrl_tick:
            _update_agc_control(ps, pi, sm_f, sm_u, ds)
        blk_post_agc_wb[i] = ps[PS_LAST_AGC_MOM_DB] + ps[PS_AGC_GAIN_DB]
        blk_falling[i] = pi[PI_FALLING_ACTIVE]
        agc_hi = ps[PS_AGC_GAIN_LIN]
        agc_delta = ps[PS_AGC_BASS_GAIN_LIN] - agc_hi
        for ch in range(MAX_SURROUND_CH):
            if ch < channels and is_bed[ch] != 0:
                tmp[9, ch] = tmp[8, ch] * agc_hi + tmp[7, ch] * agc_delta
            else:
                tmp[9, ch] = 0.0
        if has_lfe:
            lfe *= ps[PS_AGC_BASS_GAIN_LIN]

        # Stage 6: 4-Zone Musical Tone Shaper + Bass Impact/Punch + Warmth
        for ch in range(MAX_SURROUND_CH):
            blk_s6[i, ch] = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            pb = p * _FBQ_STRIDE
            y0 = tmp[9, c0]
            y1 = lfe if (has_lfe and c1 == 3) else tmp[9, c1]
            if (eq_skip & 1) == 0:
                y0, y1 = tick_biquad(
                    front_bq, pb + _FBQ_EQ_DEEP, y0, y1,
                    eq_coeffs[0, 0], eq_coeffs[0, 1], eq_coeffs[0, 2], eq_coeffs[0, 3], eq_coeffs[0, 4],
                )
            if has_lfe and c1 == 3:
                lfe = y1
                y1 = 0.0
            if (eq_skip & 2) == 0:
                y0, y1 = tick_biquad(
                    front_bq, pb + _FBQ_EQ_MID, y0, y1,
                    eq_coeffs[1, 0], eq_coeffs[1, 1], eq_coeffs[1, 2], eq_coeffs[1, 3], eq_coeffs[1, 4],
                )
            if (eq_skip & 4) == 0:
                y0, y1 = tick_biquad(
                    front_bq, pb + _FBQ_EQ_PRES, y0, y1,
                    eq_coeffs[2, 0], eq_coeffs[2, 1], eq_coeffs[2, 2], eq_coeffs[2, 3], eq_coeffs[2, 4],
                )
            if (eq_skip & 8) == 0:
                y0, y1 = tick_biquad(
                    front_bq, pb + _FBQ_EQ_HIGH, y0, y1,
                    eq_coeffs[3, 0], eq_coeffs[3, 1], eq_coeffs[3, 2], eq_coeffs[3, 3], eq_coeffs[3, 4],
                )
            blk_s6[i, c0] = y0
            if c1 < channels and not (has_lfe and c1 == 3):
                blk_s6[i, c1] = y1

        if impact > 0.005:
            for p in range(num_pairs):
                c0 = p * 2
                c1 = c0 + 1
                pb = p * _FBQ_STRIDE
                h0, h1 = tick_biquad(
                    front_bq, pb + _FBQ_IMP_HP, blk_s6[i, c0], blk_s6[i, c1],
                    bass_tu[0, BT_HP_B0], bass_tu[0, BT_HP_B1], bass_tu[0, BT_HP_B2], bass_tu[0, BT_HP_A1], bass_tu[0, BT_HP_A2],
                )
                b0, b1 = tick_biquad(
                    front_bq, pb + _FBQ_IMP_LP, h0, h1,
                    bass_tu[0, BT_LP_B0], bass_tu[0, BT_LP_B1], bass_tu[0, BT_LP_B2], bass_tu[0, BT_LP_A1], bass_tu[0, BT_LP_A2],
                )
                tmp[10, c0] = b0
                if c1 < channels and not (has_lfe and c1 == 3):
                    tmp[10, c1] = b1
            pwr = _bed_det_power_row(tmp, 10, is_bed, channels, inv_n_bed)
            fsq = bass_tu[0, BT_FAST_SQ] + bass_tu[0, BT_FAST_ALPHA] * (pwr - bass_tu[0, BT_FAST_SQ])
            ssq = bass_tu[0, BT_SLOW_SQ] + bass_tu[0, BT_SLOW_ALPHA] * (pwr - bass_tu[0, BT_SLOW_SQ])
            bass_tu[0, BT_FAST_SQ], bass_tu[0, BT_SLOW_SQ] = fsq, ssq
            tgt = _clamp(math.sqrt(fsq / ssq) - 1.07, 0.0, 2.2) if (ssq > 1e-9 and fsq > ssq * 1.15) else 0.0
            env = bass_tu[0, BT_ENV]
            env += (bass_tu[0, BT_ATT_ALPHA] if tgt > env else bass_tu[0, BT_REL_ALPHA]) * (tgt - env)
            bass_tu[0, BT_ENV] = env
            gain_i = env * (0.45 * impact)
            if gain_i > 1e-5:
                for ch in range(channels):
                    if is_bed[ch] != 0:
                        blk_s6[i, ch] += tmp[10, ch] * gain_i

        if punch > 0.005:
            for p in range(num_pairs):
                c0 = p * 2
                c1 = c0 + 1
                pb = p * _FBQ_STRIDE
                h0, h1 = tick_biquad(
                    front_bq, pb + _FBQ_PUN_HP, blk_s6[i, c0], blk_s6[i, c1],
                    bass_tu[1, BT_HP_B0], bass_tu[1, BT_HP_B1], bass_tu[1, BT_HP_B2], bass_tu[1, BT_HP_A1], bass_tu[1, BT_HP_A2],
                )
                b0, b1 = tick_biquad(
                    front_bq, pb + _FBQ_PUN_LP, h0, h1,
                    bass_tu[1, BT_LP_B0], bass_tu[1, BT_LP_B1], bass_tu[1, BT_LP_B2], bass_tu[1, BT_LP_A1], bass_tu[1, BT_LP_A2],
                )
                tmp[10, c0] = b0
                if c1 < channels and not (has_lfe and c1 == 3):
                    tmp[10, c1] = b1
            pwr = _bed_det_power_row(tmp, 10, is_bed, channels, inv_n_bed)
            fsq = bass_tu[1, BT_FAST_SQ] + bass_tu[1, BT_FAST_ALPHA] * (pwr - bass_tu[1, BT_FAST_SQ])
            ssq = bass_tu[1, BT_SLOW_SQ] + bass_tu[1, BT_SLOW_ALPHA] * (pwr - bass_tu[1, BT_SLOW_SQ])
            bass_tu[1, BT_FAST_SQ], bass_tu[1, BT_SLOW_SQ] = fsq, ssq
            tgt = _clamp(math.sqrt(fsq / ssq) - 1.07, 0.0, 2.2) if (ssq > 1e-9 and fsq > ssq * 1.15) else 0.0
            env = bass_tu[1, BT_ENV]
            env += (bass_tu[1, BT_ATT_ALPHA] if tgt > env else bass_tu[1, BT_REL_ALPHA]) * (tgt - env)
            bass_tu[1, BT_ENV] = env
            gain_p = env * (0.52 * punch)
            if gain_p > 1e-5:
                for ch in range(channels):
                    if is_bed[ch] != 0:
                        sl = tmp[10, ch] * gain_p
                        blk_s6[i, ch] += sl / math.sqrt(1.0 + 0.65 * sl * sl)

        if warmth > 1e-4:
            pi[PI_WARMTH_WAS_ACTIVE] = 1
            amt = 0.22 * warmth
            for p in range(num_pairs):
                c0 = p * 2
                c1 = c0 + 1
                pb = p * _FBQ_STRIDE
                sub0, sub1 = tick_biquad(
                    front_bq, pb + _FBQ_WARM_IN, blk_s6[i, c0], blk_s6[i, c1],
                    warmth_in_c[0], warmth_in_c[1], warmth_in_c[2], warmth_in_c[3], warmth_in_c[4],
                )
                xc0 = math.tanh(sub0 * 1.8)
                xc1 = math.tanh(sub1 * 1.8)
                g0 = (0.55 + 0.45 * xc0) * (xc0 * xc0)
                g1 = (0.55 + 0.45 * xc1) * (xc1 * xc1)
                h0, h1 = tick_biquad(
                    front_bq, pb + _FBQ_WARM_HP, g0, g1,
                    warmth_hp_c[0], warmth_hp_c[1], warmth_hp_c[2], warmth_hp_c[3], warmth_hp_c[4],
                )
                h0, h1 = tick_lr4_lowpass(
                    front_bq, pb + _FBQ_WARM_LP, h0, h1, warmth_lp_c[0], warmth_lp_c[1], warmth_lp_c[2]
                )
                blk_s6[i, c0] += h0 * amt
                if c1 < channels and not (has_lfe and c1 == 3):
                    blk_s6[i, c1] += h1 * amt
        elif pi[PI_WARMTH_WAS_ACTIVE] != 0:
            pi[PI_WARMTH_WAS_ACTIVE] = 0
            for p in range(num_pairs):
                pb = p * _FBQ_STRIDE
                for off in range(4):
                    front_bq[pb + _FBQ_WARM_IN + off, :] = 0.0

        blk_lfe[i] = lfe
    pi[PI_DRY_DELAY_IDX] = d_idx


@njit(cache=True, error_model="numpy")
def _sur_stage7_to_9_block(
    n: int,
    base_ctr: int,
    channels: int,
    num_pairs: int,
    has_lfe: bool,
    is_bed: npt.NDArray[np.int64],
    inv_n_bed: float,
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    sf: npt.NDArray[np.float64],
    ds: npt.NDArray[np.float64],
    d_bands: npt.NDArray[np.float64],
    front_bq: npt.NDArray[np.float64],
    wb1_sc_hp_c: npt.NDArray[np.float64],
    wb1_sc_sh_c: npt.NDArray[np.float64],
    xo7_c: npt.NDArray[np.float64],
    bands: npt.NDArray[np.float64],
    glue_sc_hp_c: npt.NDArray[np.float64],
    glue_sc_sh_c: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_post_aud: npt.NDArray[np.float64],
    blk_s6: npt.NDArray[np.float64],
    blk_lfe: npt.NDArray[np.float64],
    blk_post_agc_wb: npt.NDArray[np.float64],
    blk_falling: npt.NDArray[np.int64],
    blk_s10: npt.NDArray[np.float64],
    sc_mb: npt.NDArray[np.float64],
    tmp: npt.NDArray[np.float64],
    coupled_scratch: npt.NDArray[np.float64],
    gate_scratch: npt.NDArray[np.float64],
) -> None:
    """Stages 7..9 (WB1 + 7-Band Multiband Dynamics + WB2) over <=64 surround frames."""
    w1h0, w1h1, w1h2 = wb1_sc_hp_c[0], wb1_sc_hp_c[1], wb1_sc_hp_c[2]
    w1s0, w1s1, w1s2, w1s3, w1s4 = (
        wb1_sc_sh_c[0], wb1_sc_sh_c[1], wb1_sc_sh_c[2], wb1_sc_sh_c[3], wb1_sc_sh_c[4]
    )
    gh0, gh1, gh2 = glue_sc_hp_c[0], glue_sc_hp_c[1], glue_sc_hp_c[2]
    gs0, gs1, gs2, gs3, gs4 = (
        glue_sc_sh_c[0], glue_sc_sh_c[1], glue_sc_sh_c[2], glue_sc_sh_c[3], glue_sc_sh_c[4]
    )
    c00, c01, c02 = xo7_c[0, 0], xo7_c[0, 1], xo7_c[0, 2]
    c10, c11, c12 = xo7_c[1, 0], xo7_c[1, 1], xo7_c[1, 2]
    c20, c21, c22 = xo7_c[2, 0], xo7_c[2, 1], xo7_c[2, 2]
    c30, c31, c32 = xo7_c[3, 0], xo7_c[3, 1], xo7_c[3, 2]
    c40, c41, c42 = xo7_c[4, 0], xo7_c[4, 1], xo7_c[4, 2]
    c50, c51, c52 = xo7_c[5, 0], xo7_c[5, 1], xo7_c[5, 2]

    # tmp rows: 0=wb1_sc, 1=s8, 2=glue_sc
    for i in range(n):
        ctrl_tick = ((base_ctr + i) & (CTRL_DECIM - 1)) == 0
        lfe = blk_lfe[i]

        # Stage 7: WB1
        for ch in range(channels):
            tmp[0, ch] = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            w0, w1 = tick_sidechain_weight(
                front_bq, p * _FBQ_STRIDE + _FBQ_WB1_SC, blk_s6[i, c0], blk_s6[i, c1],
                w1h0, w1h1, w1h2, w1s0, w1s1, w1s2, w1s3, w1s4,
            )
            tmp[0, c0] = w0
            if c1 < channels and not (has_lfe and c1 == 3):
                tmp[0, c1] = w1
        w1_pwr = _bed_det_power_row(tmp, 0, is_bed, channels, inv_n_bed)
        ps[PS_WB1_RMS_SQ] += ps[PS_WB1_RMS_ALPHA] * (w1_pwr - ps[PS_WB1_RMS_SQ])
        if ctrl_tick:
            _update_wb1_control(ps, ds)
        wb1_g = ps[PS_WB1_GAIN_LIN]
        for ch in range(channels):
            if is_bed[ch] != 0:
                blk_s6[i, ch] *= wb1_g
        if has_lfe:
            lfe *= wb1_g

        # Stage 8: 7-Band Crossover & Multiband Dynamics
        for b in range(NUM_BANDS):
            for ch in range(channels):
                sc_mb[b, ch] = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            xb = p * _FBQ_STRIDE + _FBQ_XO7_BASE
            low_gl, low_gr, high_gl, high_gr = tick_lr4_split(front_bq, xb, blk_s6[i, c0], blk_s6[i, c1], c30, c31, c32)
            low_al, low_ar = tick_ap2(front_bq, xb + 3, low_gl, low_gr, c41, c42)
            high_al, high_ar = tick_ap2(front_bq, xb + 5, high_gl, high_gr, c11, c12)
            low_al, low_ar = tick_ap2(front_bq, xb + 4, low_al, low_ar, c51, c52)
            high_al, high_ar = tick_ap2(front_bq, xb + 6, high_al, high_ar, c01, c02)
            sub_ll, sub_lr, lm_l, lm_r = tick_lr4_split(front_bq, xb + 8, low_al, low_ar, c10, c11, c12)
            high_al, high_ar = tick_ap2(front_bq, xb + 7, high_al, high_ar, c21, c22)
            sub_al, sub_ar = tick_ap2(front_bq, xb + 11, sub_ll, sub_lr, c21, c22)
            lm_al, lm_ar = tick_ap2(front_bq, xb + 12, lm_l, lm_r, c01, c02)
            b4_rl, b4_rr, top_l, top_r = tick_lr4_split(front_bq, xb + 19, high_al, high_ar, c40, c41, c42)
            b0l, b0r, b1l, b1r = tick_lr4_split(front_bq, xb + 13, sub_al, sub_ar, c00, c01, c02)
            b2l, b2r, b3l, b3r = tick_lr4_split(front_bq, xb + 16, lm_al, lm_ar, c20, c21, c22)
            b4l, b4r = tick_ap2(front_bq, xb + 22, b4_rl, b4_rr, c51, c52)
            b5l, b5r, b6l, b6r = tick_lr4_split(front_bq, xb + 23, top_l, top_r, c50, c51, c52)
            sc_mb[0, c0], sc_mb[1, c0], sc_mb[2, c0], sc_mb[3, c0] = b0l, b1l, b2l, b3l
            sc_mb[4, c0], sc_mb[5, c0], sc_mb[6, c0] = b4l, b5l, b6l
            if c1 < channels and not (has_lfe and c1 == 3):
                sc_mb[0, c1], sc_mb[1, c1], sc_mb[2, c1], sc_mb[3, c1] = b0r, b1r, b2r, b3r
                sc_mb[4, c1], sc_mb[5, c1], sc_mb[6, c1] = b4r, b5r, b6r

        for b in range(NUM_BANDS):
            pwr = _bed_det_power_row(sc_mb, b, is_bed, channels, inv_n_bed)
            bands[b, BS_RMS_SQ] += bands[b, BS_RMS_ALPHA] * (pwr - bands[b, BS_RMS_SQ])
        if ctrl_tick:
            _surround_update_multiband_control(
                blk_post_agc_wb[i],
                blk_falling[i] != 0,
                ds,
                d_bands,
                bands,
                sf,
                coupled_scratch,
                gate_scratch,
            )

        for ch in range(MAX_SURROUND_CH):
            tmp[1, ch] = 0.0
        for b in range(NUM_BANDS):
            cg = bands[b, BS_COMP_LIN] + bands[b, BS_COMP_STEP]
            bands[b, BS_COMP_LIN] = cg
            if b <= 2 or b >= 5:
                max_p = 0.0
                for ch in range(channels):
                    if is_bed[ch] != 0:
                        v = sc_mb[b, ch] * cg
                        vp = v * v
                        max_p = max(max_p, vp)
                lpa = bands[b, BS_LIM_PWR_ALPHA]
                p1 = bands[b, BS_LIM_PWR1] + lpa * (max_p - bands[b, BS_LIM_PWR1])
                p2 = bands[b, BS_LIM_PWR2] + lpa * (p1 - bands[b, BS_LIM_PWR2])
                bands[b, BS_LIM_PWR1], bands[b, BS_LIM_PWR2] = p1, p2
                desired_lim = (
                    (d_bands[b, DB_LIM_DIV_SQRT_K] / math.sqrt(p2))
                    if p2 > d_bands[b, DB_LIM_PWR_THRESH]
                    else 1.0
                )
            else:
                lim_thr = d_bands[b, DB_LIM_THRESH_LIN]
                b_pk = 0.0
                for ch in range(channels):
                    if is_bed[ch] != 0:
                        av = abs(sc_mb[b, ch] * cg)
                        b_pk = max(b_pk, av)
                desired_lim = (lim_thr / b_pk) if (b_pk > lim_thr and b_pk > 1e-12) else 1.0
            cur_lg = bands[b, BS_LIM_GAIN]
            la = d_bands[b, DB_LIM_ATT_ALPHA] if desired_lim < cur_lg else d_bands[b, DB_LIM_REL_ALPHA]
            cur_lg += la * (desired_lim - cur_lg)
            bands[b, BS_LIM_GAIN] = cur_lg
            tot_bg = cg * cur_lg * blk_post_aud[i, b]
            for ch in range(channels):
                if is_bed[ch] != 0:
                    tmp[1, ch] += sc_mb[b, ch] * tot_bg

        mk = blk_gains[i, 1]
        for ch in range(channels):
            if is_bed[ch] != 0:
                tmp[1, ch] *= mk
        if has_lfe:
            lfe *= sf[_SF_BAND0_COMP_ONLY_LIN] * bands[0, BS_LIM_GAIN] * blk_post_aud[i, 0] * mk

        # Stage 9: WB2 Glue
        for ch in range(channels):
            tmp[2, ch] = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            g0, g1 = tick_sidechain_weight(
                front_bq, p * _FBQ_STRIDE + _FBQ_GLUE_SC, tmp[1, c0], tmp[1, c1],
                gh0, gh1, gh2, gs0, gs1, gs2, gs3, gs4,
            )
            tmp[2, c0] = g0
            if c1 < channels and not (has_lfe and c1 == 3):
                tmp[2, c1] = g1
        glue_pwr = _bed_det_power_row(tmp, 2, is_bed, channels, inv_n_bed)
        ps[PS_GLUE_RMS_SQ] += ps[PS_GLUE_RMS_ALPHA] * (glue_pwr - ps[PS_GLUE_RMS_SQ])
        if ctrl_tick:
            _update_glue_control(ps, ds)
        s10_scale = ps[PS_GLUE_GAIN_LIN] * blk_gains[i, 2]
        for ch in range(MAX_SURROUND_CH):
            if ch < channels and is_bed[ch] != 0:
                blk_s10[i, ch] = tmp[1, ch] * s10_scale
            else:
                blk_s10[i, ch] = 0.0
        if has_lfe:
            blk_s10[i, 3] = lfe * s10_scale


@njit(cache=True, error_model="numpy")
def _sur_stage10_to_11_block(
    n: int,
    channels: int,
    num_pairs: int,
    has_lfe: bool,
    final_ctrl: npt.NDArray[np.float64],
    f_scalars: npt.NDArray[np.float64],
    si: npt.NDArray[np.int64],
    fin_bq: npt.NDArray[np.float64],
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
    os4_up1: npt.NDArray[np.float64],
    os4_up2: npt.NDArray[np.float64],
    os4_d2_dly: npt.NDArray[np.float64],
    os4_d2_conv: npt.NDArray[np.float64],
    os4_d1_dly: npt.NDArray[np.float64],
    os4_d1_conv: npt.NDArray[np.float64],
    os4_idx: npt.NDArray[np.int64],
    os4_win: npt.NDArray[np.float64],
    os2_up: npt.NDArray[np.float64],
    os2_ddly: npt.NDArray[np.float64],
    os2_dconv: npt.NDArray[np.float64],
    os2_idx: npt.NDArray[np.int64],
    tp_up1: npt.NDArray[np.float64],
    tp_up2: npt.NDArray[np.float64],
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
    lfe_pre_tp_delay: npt.NDArray[np.float64],
    final_meta_delay: npt.NDArray[np.float64],
    blk_s10: npt.NDArray[np.float64],
    blk_pre_trim: npt.NDArray[np.float64],
    tmp: npt.NDArray[np.float64],
) -> None:
    """Stages 10 & 11 (4-Band Priority Clippers + Linked Limiters + LFE + 4x TP) over <=64 frames."""
    lim_en = final_ctrl[FC_LIMITER_ENABLED] != 0.0
    clip_en = final_ctrl[FC_CLIP_ENABLED] != 0.0
    if clip_en and si[_SI_CLIP_WAS_ENABLED] == 0:
        _surround_replay_split_clippers(
            num_pairs, hb1_pairs, hb1_pairs2, hb2_pairs, hb2_pairs2, h_noop_wings,
            f_scalars[FS_H_NOOP_CENTER], f_scalars[FS_UP4_L1_BOUND], dly_buf, dly_meta,
            os2_up, os2_ddly, os2_dconv, os2_idx, os4_up1, os4_up2, os4_d2_dly, os4_d2_conv,
            os4_d1_dly, os4_d1_conv, os4_idx, os4_win,
        )
    si[_SI_CLIP_WAS_ENABLED] = 1 if clip_en else 0

    sc = f_scalars[FS_SLEW_FAST_C]
    one_m_sc = 1.0 - sc
    env_c = f_scalars[FS_ENV_C]
    one_m_env = 1.0 - env_c
    lo0, lo1, lo2 = c4_lo[0], c4_lo[1], c4_lo[2]
    md0, md1, md2 = c4_mid[0], c4_mid[1], c4_mid[2]
    hi0, hi1, hi2 = c4_hi[0], c4_hi[1], c4_hi[2]
    blp0, blp1, blp2 = f_scalars[FS_BASS_LP_B0], f_scalars[FS_BASS_LP_A1], f_scalars[FS_BASS_LP_A2]
    ap0, ap1, ap2, ap3, ap4 = (
        f_scalars[FS_AP480_B0], f_scalars[FS_AP480_B1], f_scalars[FS_AP480_B2],
        f_scalars[FS_AP480_A1], f_scalars[FS_AP480_A2],
    )
    h_noop_c = f_scalars[FS_H_NOOP_CENTER]
    up4_l1 = f_scalars[FS_UP4_L1_BOUND]
    lm_fir_c0 = f_scalars[FS_LM_FIR_C0]
    hm_fir_c0 = f_scalars[FS_HM_FIR_C0]
    lm_d2 = OVERSAMPLER_2X_DELAY + LM_FIR_HALF
    hm_d2 = OVERSAMPLER_4X_DELAY + HM_FIR_HALF
    has_treb = f_scalars[FS_LAST_TREBLE_DB] != 0.0
    tb0, tb1, tb2, ta1, ta2 = (
        f_scalars[FS_TREBLE_B0], f_scalars[FS_TREBLE_B1], f_scalars[FS_TREBLE_B2],
        f_scalars[FS_TREBLE_A1], f_scalars[FS_TREBLE_A2],
    )

    # tmp rows: 0=driven, 1=bl, 2=blm, 3=bhm, 4=bh, 5=s6_l, 6=s6_lm, 7=s6_hm, 8=s6_h,
    #           9=ol, 10=olm, 11=ohm, 12=oh, 13=pre_tp, 14=aligned
    for i in range(n):
        sm_drive = sc * f_scalars[FS_SMOOTH_DRIVE] + one_m_sc * final_ctrl[FC_DRIVE_LIN]
        sm_bc = sc * f_scalars[FS_SMOOTH_BASS_CLIP] + one_m_sc * final_ctrl[FC_BASS_CLIP_NORM]
        f_scalars[FS_SMOOTH_DRIVE], f_scalars[FS_SMOOTH_BASS_CLIP] = sm_drive, sm_bc

        for ch in range(channels):
            tmp[0, ch] = blk_s10[i, ch] * sm_drive
        for ch in range(channels, MAX_SURROUND_CH):
            tmp[0, ch] = 0.0
        if has_lfe:
            lfe_in = tmp[0, 3]
            tmp[0, 3] = 0.0
        else:
            lfe_in = 0.0

        for r_i in range(1, 9):
            for ch in range(MAX_SURROUND_CH):
                tmp[r_i, ch] = 0.0
        pl = plm = phm = ph = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            fb = p * _FIN_BQ_STRIDE
            d0 = tmp[0, c0]
            d1 = tmp[0, c1] if c1 < channels else 0.0
            lhl, lhr, hhl, hhr = tick_lr4_split(fin_bq, fb, d0, d1, md0, md1, md2)
            lal, lar = tick_ap2(fin_bq, fb + 3, lhl, lhr, hi1, hi2)
            hal, har = tick_ap2(fin_bq, fb + 4, hhl, hhr, lo1, lo2)
            bl0, bl1, blm0, blm1 = tick_lr4_split(fin_bq, fb + 5, lal, lar, lo0, lo1, lo2)
            bhm0, bhm1, bh0, bh1 = tick_lr4_split(fin_bq, fb + 8, hal, har, hi0, hi1, hi2)
            tmp[1, c0], tmp[2, c0], tmp[3, c0], tmp[4, c0] = bl0, blm0, bhm0, bh0
            pl = max(pl, bl0 * bl0)
            plm = max(plm, blm0 * blm0)
            phm = max(phm, bhm0 * bhm0)
            ph = max(ph, bh0 * bh0)
            if c1 < channels and not (has_lfe and c1 == 3):
                tmp[1, c1], tmp[2, c1], tmp[3, c1], tmp[4, c1] = bl1, blm1, bhm1, bh1
                pl = max(pl, bl1 * bl1)
                plm = max(plm, blm1 * blm1)
                phm = max(phm, bhm1 * bhm1)
                ph = max(ph, bh1 * bh1)

        pwr_l1 = env_c * f_scalars[FS_PWR_L1] + one_m_env * pl
        pwr_l2 = env_c * f_scalars[FS_PWR_L2] + one_m_env * pwr_l1
        pwr_lm1 = env_c * f_scalars[FS_PWR_LM1] + one_m_env * plm
        pwr_lm2 = env_c * f_scalars[FS_PWR_LM2] + one_m_env * pwr_lm1
        pwr_hm1 = env_c * f_scalars[FS_PWR_HM1] + one_m_env * phm
        pwr_hm2 = env_c * f_scalars[FS_PWR_HM2] + one_m_env * pwr_hm1
        pwr_h1 = env_c * f_scalars[FS_PWR_H1] + one_m_env * ph
        pwr_h2 = env_c * f_scalars[FS_PWR_H2] + one_m_env * pwr_h1
        f_scalars[FS_PWR_L1], f_scalars[FS_PWR_L2] = pwr_l1, pwr_l2
        f_scalars[FS_PWR_LM1], f_scalars[FS_PWR_LM2] = pwr_lm1, pwr_lm2
        f_scalars[FS_PWR_HM1], f_scalars[FS_PWR_HM2] = pwr_hm1, pwr_hm2
        f_scalars[FS_PWR_H1], f_scalars[FS_PWR_H2] = pwr_h1, pwr_h2

        if lim_en or clip_en or sm_bc > 1e-4 or (not _lim_is_unity(lim_istate, lim_fstate, 4)):
            r_l = math.sqrt(pwr_l2)
            r_lm = math.sqrt(pwr_lm2)
            r_hm = math.sqrt(pwr_hm2)
            r_h = math.sqrt(pwr_h2)
            pk_l4, pk_lm4, pk_hm4, pk_h4 = r_l * _SQRT_2, r_lm * _SQRT_2, r_hm * _SQRT_2, r_h * _SQRT_2
            gmean = math.sqrt(math.sqrt(r_l * r_lm * r_hm * r_h))
            qmean = max(math.sqrt(0.25 * (pwr_l2 + pwr_lm2 + pwr_hm2 + pwr_h2)), 1e-9)
            spread = _clamp((gmean / qmean - 0.52) * (1.0 / 0.34), 0.0, 1.0)
            eff_sp = final_ctrl[FC_EFF_SPARSE]
            idl = final_ctrl[FC_IDLE_FLOOR]
            ath, iat = final_ctrl[FC_ACTIVE_THRESH_HALF], final_ctrl[FC_INV_ACTIVE_THRESH]
            cap_h = final_ctrl[FC_CAP_H]
            res_h = min(pk_h4 * _clamp((pk_h4 - ath) * iat, 0.0, 1.0), cap_h)
            prio_h = _clamp(max(cap_h, eff_sp - (pk_l4 + pk_lm4 + pk_hm4)), idl, eff_sp)
            rem1 = max(eff_sp - res_h, idl)
            cap_hm = max(rem1 * 0.62, idl)
            res_hm = min(pk_hm4 * _clamp((pk_hm4 - ath) * iat, 0.0, 1.0), cap_hm)
            prio_hm = _clamp(max(cap_hm, rem1 - (pk_l4 + pk_lm4)), idl, rem1)
            rem2 = max(rem1 - res_hm, idl)
            rem2_over = rem2 / max(pk_l4 + pk_lm4, 1e-9)
            prio_l = _clamp(max(rem2 - pk_lm4, pk_l4 * rem2_over), idl, rem2)
            prio_lm = _clamp(max(rem2 - pk_l4, pk_lm4 * rem2_over), idl, rem2)
            bc4 = final_ctrl[FC_BROAD_CEIL]
            oms = 1.0 - spread
            budget_l = prio_l * oms + max(bc4, prio_l) * spread
            budget_lm = prio_lm * oms + max(bc4, prio_lm) * spread
            budget_hm = prio_hm * oms + max(bc4, prio_hm) * spread
            budget_h = prio_h * oms + max(bc4, prio_h) * spread
        else:
            r_lm = r_hm = r_h = spread = 0.0
            budget_l = budget_lm = budget_hm = budget_h = 1.0e6

        gov_ratio = final_ctrl[FC_GOV_RATIO]
        clip_bal = final_ctrl[FC_CLIP_BALANCE]
        if clip_en:
            cap_lm = budget_lm * gov_ratio
            raw_gov_lm = 1.0 - clip_bal * (1.0 - (cap_lm / r_lm if r_lm > cap_lm else 1.0))
            cap_hm2 = budget_hm * gov_ratio
            raw_gov_hm = 1.0 - clip_bal * (1.0 - (cap_hm2 / r_hm if r_hm > cap_hm2 else 1.0))
            cap_h2 = budget_h * gov_ratio
            raw_gov_h = 1.0 - clip_bal * (1.0 - (cap_h2 / r_h if r_h > cap_h2 else 1.0))
        else:
            raw_gov_lm = raw_gov_hm = raw_gov_h = 1.0
        sm_gov_lm = sc * f_scalars[FS_SMOOTH_GOV_LM] + one_m_sc * raw_gov_lm
        sm_gov_hm = sc * f_scalars[FS_SMOOTH_GOV_HM] + one_m_sc * raw_gov_hm
        sm_gov_h = sc * f_scalars[FS_SMOOTH_GOV_H] + one_m_sc * raw_gov_h
        f_scalars[FS_SMOOTH_GOV_LM], f_scalars[FS_SMOOTH_GOV_HM], f_scalars[FS_SMOOTH_GOV_H] = (
            sm_gov_lm, sm_gov_hm, sm_gov_h
        )

        b_ceil = max(budget_l * (1.06 - 0.12 * sm_bc), 1e-4)
        b_knee = b_ceil * final_ctrl[FC_BASS_CLIP_KNEE_RATIO]
        b_inv_hr = 1.0 / max(b_ceil - b_knee, 1e-6)
        lm_ceil = max(budget_lm * final_ctrl[FC_CLIP_OFFSET_LIN], 1e-4)
        lm_knee = lm_ceil * final_ctrl[FC_CLIP_KNEE_RATIO]
        hm_ceil = max(budget_hm * final_ctrl[FC_UPPER_CLIP_SCALE], 1e-4)
        hm_knee = hm_ceil * final_ctrl[FC_CLIP_KNEE_RATIO]
        h_ceil = max(budget_h * final_ctrl[FC_UPPER_CLIP_SCALE], 1e-4) if clip_en else 1.0e6
        h_knee = h_ceil * final_ctrl[FC_CLIP_KNEE_RATIO] if clip_en else 1.0e6

        clipped_any = False
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            fb = p * _FIN_BQ_STRIDE
            l0, l1 = tmp[1, c0], tmp[1, c1]
            if sm_bc > 1e-4 and max(abs(l0), abs(l1)) > b_knee:
                cl0, k0_c = soft_clip_sample(l0, b_ceil, b_knee, b_inv_hr)
                cl1, k1_c = soft_clip_sample(l1, b_ceil, b_knee, b_inv_hr)
                if k0_c or k1_c:
                    clipped_any = True
                one_m = 1.0 - sm_bc
                l0 = l0 * one_m + cl0 * sm_bc
                l1 = l1 * one_m + cl1 * sm_bc
            fl0, fl1 = tick_lr4_lowpass(fin_bq, fb + 11, l0, l1, blp0, blp1, blp2)
            flm0, flm1 = tick_biquad(fin_bq, fb + 13, tmp[2, c0], tmp[2, c1], ap0, ap1, ap2, ap3, ap4)
            fhm0, fhm1 = tick_biquad(fin_bq, fb + 14, tmp[3, c0], tmp[3, c1], ap0, ap1, ap2, ap3, ap4)
            fh0, fh1 = tick_biquad(fin_bq, fb + 15, tmp[4, c0], tmp[4, c1], ap0, ap1, ap2, ap3, ap4)

            dl_s = p * 5 + 2
            w_l = int(dly_meta[dl_s, 1])
            dly_buf[dl_s, w_l, 0], dly_buf[dl_s, w_l, 1] = fl0, fl1
            r_l = (w_l - int(dly_meta[dl_s, 0])) & ALIGN_DELAY_MASK
            dly_meta[dl_s, 1] = (w_l + 1) & ALIGN_DELAY_MASK
            tmp[5, c0] = dly_buf[dl_s, r_l, 0]
            if c1 < channels:
                tmp[5, c1] = dly_buf[dl_s, r_l, 1]

            lm_in0, lm_in1 = flm0 * sm_gov_lm, flm1 * sm_gov_lm
            dlm_s = p * 5 + 0
            w_lm = int(dly_meta[dlm_s, 1])
            dly_buf[dlm_s, w_lm, 0], dly_buf[dlm_s, w_lm, 1] = lm_in0, lm_in1
            r15 = (w_lm - int(dly_meta[dlm_s, 0])) & ALIGN_DELAY_MASK
            r54 = (w_lm - lm_d2) & ALIGN_DELAY_MASK
            dly_meta[dlm_s, 1] = (w_lm + 1) & ALIGN_DELAY_MASK
            if clip_en:
                r0_c, r1_c, clm_c = _os2_clip_3d(
                    p, hb2_pairs, hb2_pairs2, os2_up, os2_ddly, os2_dconv, os2_idx,
                    lm_in0, lm_in1, lm_ceil, lm_knee, True,
                )
                err_lm0 = r0_c - dly_buf[dlm_s, r15, 0]
                err_lm1 = r1_c - dly_buf[dlm_s, r15, 1]
            else:
                err_lm0, err_lm1, clm_c = 0.0, 0.0, False
            fe_lm0, fe_lm1 = _fir_lpf_3d(
                p, lm_fir_c0, lm_fir_wings, lm_fir_hist, lm_fir_state, LM_FIR_HALF, LM_FIR_N, err_lm0, err_lm1
            )
            dla_s = p * 5 + 3
            w_la = int(dly_meta[dla_s, 1])
            dly_buf[dla_s, w_la, 0] = dly_buf[dlm_s, r54, 0] + fe_lm0
            dly_buf[dla_s, w_la, 1] = dly_buf[dlm_s, r54, 1] + fe_lm1
            r_la = (w_la - int(dly_meta[dla_s, 0])) & ALIGN_DELAY_MASK
            dly_meta[dla_s, 1] = (w_la + 1) & ALIGN_DELAY_MASK
            tmp[6, c0] = dly_buf[dla_s, r_la, 0]
            if c1 < channels:
                tmp[6, c1] = dly_buf[dla_s, r_la, 1]

            hm_in0, hm_in1 = fhm0 * sm_gov_hm, fhm1 * sm_gov_hm
            dhm_s = p * 5 + 1
            w_hm = int(dly_meta[dhm_s, 1])
            dly_buf[dhm_s, w_hm, 0], dly_buf[dhm_s, w_hm, 1] = hm_in0, hm_in1
            r55 = (w_hm - int(dly_meta[dhm_s, 0])) & ALIGN_DELAY_MASK
            r70 = (w_hm - hm_d2) & ALIGN_DELAY_MASK
            dly_meta[dhm_s, 1] = (w_hm + 1) & ALIGN_DELAY_MASK
            if clip_en:
                r0_h, r1_h, chm_c = _os4_clip(
                    p * 3 + 0, hb1_pairs, hb1_pairs2, hb2_pairs, hb2_pairs2, h_noop_wings,
                    h_noop_c, up4_l1, os4_up1, os4_up2, os4_d2_dly, os4_d2_conv,
                    os4_d1_dly, os4_d1_conv, os4_idx, os4_win, hm_in0, hm_in1, hm_ceil, hm_knee, True,
                )
                err_hm0 = r0_h - dly_buf[dhm_s, r55, 0]
                err_hm1 = r1_h - dly_buf[dhm_s, r55, 1]
            else:
                err_hm0, err_hm1, chm_c = 0.0, 0.0, False
            fe_hm0, fe_hm1 = _fir_lpf_3d(
                p, hm_fir_c0, hm_fir_wings, hm_fir_hist, hm_fir_state, HM_FIR_HALF, HM_FIR_N, err_hm0, err_hm1
            )
            tmp[7, c0] = dly_buf[dhm_s, r70, 0] + fe_hm0
            if c1 < channels:
                tmp[7, c1] = dly_buf[dhm_s, r70, 1] + fe_hm1

            ch55_0, ch55_1, ch_c = _os4_clip(
                p * 3 + 1, hb1_pairs, hb1_pairs2, hb2_pairs, hb2_pairs2, h_noop_wings,
                h_noop_c, up4_l1, os4_up1, os4_up2, os4_d2_dly, os4_d2_conv,
                os4_d1_dly, os4_d1_conv, os4_idx, os4_win,
                fh0 * sm_gov_h, fh1 * sm_gov_h, h_ceil, h_knee, clip_en,
            )
            dha_s = p * 5 + 4
            w_ha = int(dly_meta[dha_s, 1])
            dly_buf[dha_s, w_ha, 0], dly_buf[dha_s, w_ha, 1] = ch55_0, ch55_1
            r_ha = (w_ha - int(dly_meta[dha_s, 0])) & ALIGN_DELAY_MASK
            dly_meta[dha_s, 1] = (w_ha + 1) & ALIGN_DELAY_MASK
            tmp[8, c0] = dly_buf[dha_s, r_ha, 0]
            if c1 < channels:
                tmp[8, c1] = dly_buf[dha_s, r_ha, 1]
            if clm_c or chm_c or ch_c:
                clipped_any = True

        # Linked 4-band 2.5 ms lookahead peak limiters (slots 0..3)
        gr_l = _mclim_step(
            lim_delay, lim_front, lim_back, lim_box1, lim_box2, lim_istate, lim_fstate,
            0, channels, tmp, 5, tmp, 9, (not lim_en) and _lim_is_unity(lim_istate, lim_fstate, 0),
            False, 0.0, budget_l if lim_en else 1.0e6, final_ctrl[FC_REL_L_FAST], final_ctrl[FC_REL_L_SLOW],
        )
        gr_lm = _mclim_step(
            lim_delay, lim_front, lim_back, lim_box1, lim_box2, lim_istate, lim_fstate,
            1, channels, tmp, 6, tmp, 10, (not lim_en) and _lim_is_unity(lim_istate, lim_fstate, 1),
            False, 0.0, budget_lm if lim_en else 1.0e6, final_ctrl[FC_REL_LM_FAST], final_ctrl[FC_REL_LM_SLOW],
        )
        gr_hm = _mclim_step(
            lim_delay, lim_front, lim_back, lim_box1, lim_box2, lim_istate, lim_fstate,
            2, channels, tmp, 7, tmp, 11, (not lim_en) and _lim_is_unity(lim_istate, lim_fstate, 2),
            False, 0.0, budget_hm if lim_en else 1.0e6, final_ctrl[FC_REL_HM_FAST], final_ctrl[FC_REL_HM_SLOW],
        )
        gr_h = _mclim_step(
            lim_delay, lim_front, lim_back, lim_box1, lim_box2, lim_istate, lim_fstate,
            3, channels, tmp, 8, tmp, 12, (not lim_en) and _lim_is_unity(lim_istate, lim_fstate, 3),
            False, 0.0, budget_h if lim_en else 1.0e6, final_ctrl[FC_REL_H_FAST], final_ctrl[FC_REL_H_SLOW],
        )

        # Re-sum bands -> broadband 4x safety clipper -> post-clipper treble trim
        safe_ceil = final_ctrl[FC_SAFE_CEILING]
        post_clip_active = clip_en and spread > 0.02
        if post_clip_active:
            x_sp = 1.0 - spread * clip_bal
            post_ceil = safe_ceil * (1.0 + x_sp * math.sqrt(x_sp) * 0.70)
            post_knee = post_ceil * final_ctrl[FC_CLIP_KNEE_RATIO]
        else:
            post_ceil = post_knee = 1.0e6

        for ch in range(MAX_SURROUND_CH):
            tmp[13, ch] = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            raw0 = tmp[9, c0] + tmp[10, c0] + tmp[11, c0] + tmp[12, c0]
            raw1 = (
                (tmp[9, c1] + tmp[10, c1] + tmp[11, c1] + tmp[12, c1])
                if (c1 < channels and not (has_lfe and c1 == 3))
                else 0.0
            )
            s0, s1_p, pc_c = _os4_clip(
                p * 3 + 2, hb1_pairs, hb1_pairs2, hb2_pairs, hb2_pairs2, h_noop_wings,
                h_noop_c, up4_l1, os4_up1, os4_up2, os4_d2_dly, os4_d2_conv,
                os4_d1_dly, os4_d1_conv, os4_idx, os4_win,
                raw0, raw1, post_ceil, post_knee, post_clip_active,
            )
            if pc_c:
                clipped_any = True
            if has_treb:
                s0, s1_p = tick_biquad(fin_bq, p * _FIN_BQ_STRIDE + 16, s0, s1_p, tb0, tb1, tb2, ta1, ta2)
            tmp[13, c0] = s0
            if c1 < channels and not (has_lfe and c1 == 3):
                tmp[13, c1] = s1_p

        if has_lfe:
            if sm_bc > 1e-4 and lim_en:
                lfe_ceil = max(safe_ceil * (1.04 - 0.08 * sm_bc), 1e-4)
                lfe_knee = lfe_ceil * final_ctrl[FC_BASS_CLIP_KNEE_RATIO]
                if abs(lfe_in) > lfe_knee:
                    cl_lfe, hit_lfe = soft_clip_sample(
                        lfe_in, lfe_ceil, lfe_knee, 1.0 / max(lfe_ceil - lfe_knee, 1e-6)
                    )
                    if hit_lfe:
                        clipped_any = True
                    lfe_shaped = lfe_in * (1.0 - sm_bc) + cl_lfe * sm_bc
                else:
                    lfe_shaped = lfe_in
            else:
                lfe_shaped = lfe_in
            lfe_idx = int(si[_SI_LFE_PRE_TP_IDX])
            tmp[13, 3] = lfe_pre_tp_delay[lfe_idx]
            lfe_pre_tp_delay[lfe_idx] = lfe_shaped
            lfe_idx += 1
            if lfe_idx == int(si[_SI_LFE_PRE_TP_LEN]):
                lfe_idx = 0
            si[_SI_LFE_PRE_TP_IDX] = lfe_idx

        # 4x True-Peak Detector across ALL channels (bed + LFE)
        inst_tp = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            in0 = tmp[13, c0]
            in1 = tmp[13, c1] if c1 < channels else 0.0
            p1, next_u1 = _hb_up_push_3d(tp_up1, p, int(tp_idx[p, 0]), HB1_N, in0, in1)
            tp_idx[p, 0] = next_u1
            m0l, m0r, m1l, m1r = _hb_up_eval_3d(hb1_pairs2, tp_up1, p, p1, HB1_N, HB1_PAIRS)
            u2i = int(tp_idx[p, 1])
            p2a, u2i = _hb_up_push_3d(tp_up2, p, u2i, HB2_N, m0l, m0r)
            q0l, q0r, q1l, q1r = _hb_up_eval_3d(hb2_pairs2, tp_up2, p, p2a, HB2_N, HB2_PAIRS)
            p2b, u2i = _hb_up_push_3d(tp_up2, p, u2i, HB2_N, m1l, m1r)
            q2l, q2r, q3l, q3r = _hb_up_eval_3d(hb2_pairs2, tp_up2, p, p2b, HB2_N, HB2_PAIRS)
            tp_idx[p, 1] = u2i
            tmp[14, c0] = q0l
            if c1 < channels:
                tmp[14, c1] = q0r
            tp_p = max(
                max(max(abs(q0l), abs(q0r)), max(abs(q1l), abs(q1r))),
                max(max(abs(q2l), abs(q2r)), max(abs(q3l), abs(q3r))),
            )
            inst_tp = max(inst_tp, tp_p)

        cur_hard_ceil = final_ctrl[FC_CEILING_LIN] if lim_en else 1.0e6
        final_byp = (not lim_en) and _lim_is_unity(lim_istate, lim_fstate, 4)
        tp_m_idx = int(si[_SI_FINAL_TP_IDX])
        if (not final_byp) and lim_istate[4, LI_WINDOW_STALE] != 0:
            _lim_rebuild_from_meta(final_meta_delay, tp_m_idx, lim_front, lim_istate, lim_fstate, 4)
        delayed_tp = final_meta_delay[tp_m_idx, 0]
        delayed_hard_ceil = final_meta_delay[tp_m_idx, 1]
        final_meta_delay[tp_m_idx, 0] = inst_tp
        final_meta_delay[tp_m_idx, 1] = cur_hard_ceil
        tp_m_idx += 1
        if tp_m_idx == int(lim_istate[4, LI_DELAY_LEN]):
            tp_m_idx = 0
        si[_SI_FINAL_TP_IDX] = tp_m_idx

        rf_fin = final_ctrl[FC_REL_FINAL_FAST] * (1.0 - spread) + final_ctrl[FC_REL_FINAL_FAST_WIDE] * spread
        rs_fin = final_ctrl[FC_REL_FINAL_SLOW] * (1.0 - spread) + final_ctrl[FC_REL_FINAL_SLOW_WIDE] * spread
        final_gr = _mclim_step(
            lim_delay, lim_front, lim_back, lim_box1, lim_box2, lim_istate, lim_fstate,
            4, channels, tmp, 14, blk_pre_trim, i, final_byp,
            True, inst_tp, safe_ceil if lim_en else 1.0e6, rf_fin, rs_fin,
        )

        max_out_abs = 0.0
        if delayed_hard_ceil < 1.0e5:
            for ch in range(channels):
                v = _clamp(blk_pre_trim[i, ch], -delayed_hard_ceil, delayed_hard_ceil)
                blk_pre_trim[i, ch] = v
                av = abs(v)
                max_out_abs = max(max_out_abs, av)
        else:
            for ch in range(channels):
                av = abs(blk_pre_trim[i, ch])
                max_out_abs = max(max_out_abs, av)

        post_tp = max(delayed_tp * final_gr, max_out_abs)
        f_scalars[FS_LAST_TP_LIN] = max(f_scalars[FS_LAST_TP_LIN] * f_scalars[FS_TP_DECAY], post_tp)
        cs = f_scalars[FS_CLIP_SMOOTH]
        f_scalars[FS_CLIP_WIN] = cs * f_scalars[FS_CLIP_WIN] + (1.0 - cs) * (100.0 if clipped_any else 0.0)
        gov_min = min(min(sm_gov_lm, sm_gov_hm), sm_gov_h)
        band_gr_min = min(min(gr_l, gr_lm), min(gr_hm, gr_h))
        f_scalars[FS_LAST_GR_LIN] = min(min(final_gr, band_gr_min), gov_min)


@njit(cache=True, error_model="numpy")
def _sur_output_block(
    buf: npt.NDArray[np.float32],
    pos: int,
    n: int,
    base_ctr: int,
    channels: int,
    num_pairs: int,
    has_lfe: bool,
    is_bed: npt.NDArray[np.int64],
    bs1770_w: npt.NDArray[np.float64],
    inv_n_bed: float,
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    tu: npt.NDArray[np.int64],
    sm_f: npt.NDArray[np.float32],
    sm_u: npt.NDArray[np.int64],
    front_bq: npt.NDArray[np.float64],
    k_shelf_c: npt.NDArray[np.float64],
    k_rlb_a: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    r128_int_counts: npt.NDArray[np.int64],
    r128_int_pwr: npt.NDArray[np.float64],
    r128_lra_counts: npt.NDArray[np.int64],
    r128_lra_pwr: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_dry: npt.NDArray[np.float64],
    blk_pre_trim: npt.NDArray[np.float64],
    blk_in_mom: npt.NDArray[np.float64],
    blk_falling: npt.NDArray[np.int64],
    out_row: npt.NDArray[np.float64],
) -> None:
    """Output Target Lock / Auto-Gain + Bypass Blend + Output R128 + Write f32 over <=64 frames."""
    ks0, ks1, ks2, ks3, ks4 = k_shelf_c[0], k_shelf_c[1], k_shelf_c[2], k_shelf_c[3], k_shelf_c[4]
    kr0, kr1 = k_rlb_a[0], k_rlb_a[1]
    pk_dec = ps[PS_METER_PK_DECAY]
    m_alpha = ps[PS_METER_ALPHA]
    ca = ps[PS_CORR_ALPHA]
    audition_active = (int(tu[PU_BAND_MUTE_MASK]) | int(tu[PU_BAND_SOLO_MASK])) != 0
    tl_on = sm_u[PU_OUTPUT_TARGET_LOCK] != 0
    ag_on = sm_u[PU_OUTPUT_AUTO_GAIN] != 0

    for i in range(n):
        ctrl_tick = ((base_ctr + i) & (CTRL_DECIM - 1)) == 0
        total_out_lin = blk_gains[i, 3]
        mix = blk_gains[i, 4]
        synced_now = mix > 0.9999 and total_out_lin == 1.0
        if pi[PI_OUT_R128_K_SYNCED] != 0 and (not synced_now):
            for p in range(num_pairs):
                pb = p * _FBQ_STRIDE
                for j in range(4):
                    front_bq[pb + _FBQ_OUT_K_SH, j] = front_bq[pb + _FBQ_PRE_K_SH, j]
                    front_bq[pb + _FBQ_OUT_K_HP, j] = front_bq[pb + _FBQ_PRE_K_HP, j]
            pi[PI_OUT_R128_K_SYNCED] = 0

        z_pre = 0.0
        for p in range(num_pairs):
            c0 = p * 2
            c1 = c0 + 1
            pb = p * _FBQ_STRIDE
            x0 = blk_pre_trim[i, c0]
            x1 = blk_pre_trim[i, c1] if c1 < channels else 0.0
            sl0, sl1 = tick_biquad(front_bq, pb + _FBQ_PRE_K_SH, x0, x1, ks0, ks1, ks2, ks3, ks4)
            k0, k1 = tick_rlb_hp2(front_bq, pb + _FBQ_PRE_K_HP, sl0, sl1, kr0, kr1)
            z_pre += bs1770_w[c0] * k0 * k0
            if c1 < channels:
                z_pre += bs1770_w[c1] * k1 * k1
        ps[PS_PRE_TRIM_LUFS_PWR] += ps[PS_LUFS_ALPHA] * (z_pre - ps[PS_PRE_TRIM_LUFS_PWR])

        if ctrl_tick:
            in_mom_pwr = blk_in_mom[i]
            gate_open = False
            if (
                (not audition_active)
                and mix > 0.999
                and in_mom_pwr > _LUFS_MINUS_38_PWR
                and ps[PS_PRE_TRIM_LUFS_PWR] > _LUFS_MINUS_38_PWR
            ):
                in_cl = min(in_mom_pwr, _LUFS_PLUS_12_PWR)
                above_rel = (
                    (not (ps[PS_OUT_AG_WEIGHT] > 1e-4 and ps[PS_OUT_AG_IN_PWR] > 1e-15))
                    or (in_cl * ps[PS_OUT_AG_WEIGHT] >= ps[PS_OUT_AG_IN_PWR] * _REL_GATE_MINUS_4_5_DB_PWR)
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

            if tl_on:
                prev_db = ps[PS_TL_GAIN_DB]
                if (
                    (not audition_active)
                    and mix > 0.999
                    and in_mom_pwr > _LUFS_MINUS_42_PWR
                    and r128_f[1, R128F_MOM_EMA] > _LUFS_MINUS_42_PWR
                ):
                    target_lufs = float(sm_f[PF_OUTPUT_LUFS_TARGET_DB])
                    pre_out_lufs = r128_f[1, R128F_CTRL_LUFS] - min(float(sm_f[PF_OUTPUT_GAIN_DB]), 0.0)
                    err_db = target_lufs - pre_out_lufs
                    if abs(err_db) > 0.15:
                        step = _clamp(err_db * ps[PS_TL_INT_K], -ps[PS_TL_MAX_STEP], ps[PS_TL_MAX_STEP])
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

            if (not tl_on) and ag_on:
                prev_db = ps[PS_OUT_AUTO_GAIN_DB]
                if gate_open and blk_falling[i] == 0:
                    post_match_pwr = ps[PS_PRE_TRIM_LUFS_PWR] * (
                        ps[PS_OUT_AUTO_POST_LIN] * ps[PS_OUT_AUTO_POST_LIN]
                    )
                    if post_match_pwr > 1e-12:
                        err_db = _pwr_to_db(min(in_mom_pwr, _LUFS_PLUS_12_PWR) / post_match_pwr)
                        if abs(err_db) > 0.12:
                            step = _clamp(
                                err_db * ps[PS_OUT_AUTO_INT_K], -ps[PS_OUT_AUTO_MAX_STEP], ps[PS_OUT_AUTO_MAX_STEP]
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

        if mix > 0.9999:
            for ch in range(channels):
                out_row[ch] = blk_pre_trim[i, ch] * total_out_lin
        elif mix < 1e-5:
            for ch in range(channels):
                out_row[ch] = blk_dry[i, ch]
        else:
            for ch in range(channels):
                wet = blk_pre_trim[i, ch] * total_out_lin
                out_row[ch] = blk_dry[i, ch] + mix * (wet - blk_dry[i, ch])

        out_pwr = _bed_det_power_1d(out_row, is_bed, channels, inv_n_bed)
        ps[PS_METER_OUT_RMS_SQ] += m_alpha * (out_pwr - ps[PS_METER_OUT_RMS_SQ])
        opk_l = 0.0
        opk_r = 0.0
        for ch in range(channels):
            if has_lfe and ch == 3:
                continue
            av = abs(out_row[ch])
            if ch == 2:
                opk_l = max(opk_l, av)
                opk_r = max(opk_r, av)
            elif (ch & 1) == 0:
                opk_l = max(opk_l, av)
            else:
                opk_r = max(opk_r, av)
        ps[PS_METER_OUT_PK_L] = max(ps[PS_METER_OUT_PK_L] * pk_dec, opk_l)
        ps[PS_METER_OUT_PK_R] = max(ps[PS_METER_OUT_PK_R] * pk_dec, opk_r)
        if pi[PI_OUT_R128_K_SYNCED] != 0:
            _r128_accumulate_power(
                1, z_pre, r128_f, r128_i, r128_blocks, r128_int_counts, r128_int_pwr, r128_lra_counts, r128_lra_pwr
            )
        else:
            out_z = 0.0
            for p in range(num_pairs):
                c0 = p * 2
                c1 = c0 + 1
                pb = p * _FBQ_STRIDE
                x0 = out_row[c0]
                x1 = out_row[c1] if c1 < channels else 0.0
                sl0, sl1 = tick_biquad(front_bq, pb + _FBQ_OUT_K_SH, x0, x1, ks0, ks1, ks2, ks3, ks4)
                k0, k1 = tick_rlb_hp2(front_bq, pb + _FBQ_OUT_K_HP, sl0, sl1, kr0, kr1)
                out_z += bs1770_w[c0] * k0 * k0
                if c1 < channels:
                    out_z += bs1770_w[c1] * k1 * k1
            _r128_accumulate_power(
                1, out_z, r128_f, r128_i, r128_blocks, r128_int_counts, r128_int_pwr, r128_lra_counts, r128_lra_pwr
            )
        ps[PS_CORR_LL] += ca * (out_row[0] * out_row[0] - ps[PS_CORR_LL])
        ps[PS_CORR_RR] += ca * (out_row[1] * out_row[1] - ps[PS_CORR_RR])
        ps[PS_CORR_LR] += ca * (out_row[0] * out_row[1] - ps[PS_CORR_LR])

        for ch in range(channels):
            buf[pos + i, ch] = np.float32(out_row[ch])


@njit(cache=True, nogil=True, error_model="numpy")
def process_surround_f32_kernel(
    buf: npt.NDArray[np.float32],
    channels: int,
    num_pairs: int,
    has_lfe: bool,
    is_bed: npt.NDArray[np.int64],
    bs1770_w: npt.NDArray[np.float64],
    ps: npt.NDArray[np.float64],
    pi: npt.NDArray[np.int64],
    sf: npt.NDArray[np.float64],
    si: npt.NDArray[np.int64],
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
    front_bq: npt.NDArray[np.float64],
    sub_hp_c: npt.NDArray[np.float64],
    phase_rot_z1: npt.NDArray[np.float64],
    phase_rot_c: npt.NDArray[np.float64],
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
    glue_sc_hp_c: npt.NDArray[np.float64],
    glue_sc_sh_c: npt.NDArray[np.float64],
    k_shelf_c: npt.NDArray[np.float64],
    k_rlb_a: npt.NDArray[np.float64],
    r128_f: npt.NDArray[np.float64],
    r128_i: npt.NDArray[np.int64],
    r128_blocks: npt.NDArray[np.float64],
    r128_int_counts: npt.NDArray[np.int64],
    r128_int_pwr: npt.NDArray[np.float64],
    r128_lra_counts: npt.NDArray[np.int64],
    r128_lra_pwr: npt.NDArray[np.float64],
    f_scalars: npt.NDArray[np.float64],
    fin_bq: npt.NDArray[np.float64],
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
    os4_up1: npt.NDArray[np.float64],
    os4_up2: npt.NDArray[np.float64],
    os4_d2_dly: npt.NDArray[np.float64],
    os4_d2_conv: npt.NDArray[np.float64],
    os4_d1_dly: npt.NDArray[np.float64],
    os4_d1_conv: npt.NDArray[np.float64],
    os4_idx: npt.NDArray[np.int64],
    os4_win: npt.NDArray[np.float64],
    os2_up: npt.NDArray[np.float64],
    os2_ddly: npt.NDArray[np.float64],
    os2_dconv: npt.NDArray[np.float64],
    os2_idx: npt.NDArray[np.int64],
    tp_up1: npt.NDArray[np.float64],
    tp_up2: npt.NDArray[np.float64],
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
    lfe_pre_tp_delay: npt.NDArray[np.float64],
    final_meta_delay: npt.NDArray[np.float64],
    blk_gains: npt.NDArray[np.float64],
    blk_post_aud: npt.NDArray[np.float64],
    blk_dry: npt.NDArray[np.float64],
    blk_s6: npt.NDArray[np.float64],
    blk_lfe: npt.NDArray[np.float64],
    blk_s10: npt.NDArray[np.float64],
    blk_pre_trim: npt.NDArray[np.float64],
    blk_in_mom: npt.NDArray[np.float64],
    blk_post_agc_wb: npt.NDArray[np.float64],
    blk_falling: npt.NDArray[np.int64],
    sc_mb: npt.NDArray[np.float64],
    tmp: npt.NDArray[np.float64],
    out_row: npt.NDArray[np.float64],
    coupled_scratch: npt.NDArray[np.float64],
    gate_scratch: npt.NDArray[np.float64],
) -> None:
    """Block-pipelined GIL-free surround kernel orchestrating 64-frame blocks."""
    n_frames = buf.shape[0]
    inv_n_bed = sf[_SF_INV_N_BED]
    pos = 0
    while pos < n_frames:
        ctr = int(pi[PI_BLOCK_COUNTER])
        rem_in_blk = 64 - (ctr & 63)
        n = min(n_frames - pos, rem_in_blk)
        if (ctr & 63) == 0:
            _surround_block_housekeeping(
                num_pairs, ps, pi, eff_tf, eff_tu, sm_f, sm_u, ds, d_bands, d_stereo_tgt,
                final_ctrl, last_eq_sig, eq_coeffs, eq_is_id, agc_sc_hp_c, last_xo_hz, xo7_c,
                f_scalars, fin_bq, front_bq, phase_rot_z1, tr_bands, bands, r128_f, lim_fstate,
            )
        _sur_step_gains_block(
            n, ps, pi, tu, ds, d_bands, sm_band_post_trim, bands, blk_gains, blk_post_aud
        )
        _sur_stage1_to_6_block(
            buf, pos, n, ctr, channels, num_pairs, has_lfe, is_bed, bs1770_w, inv_n_bed,
            ps, pi, tu, sm_f, sm_u, ds, dry_delay, front_bq, sub_hp_c, phase_rot_z1, phase_rot_c,
            tr_c_lo, tr_c_hi, tr_bands, agc_split_c, agc_sc_hp_c, agc_sc_sh_c, eq_coeffs,
            bass_tu, warmth_in_c, warmth_hp_c, warmth_lp_c, k_shelf_c, k_rlb_a,
            r128_f, r128_i, r128_blocks, r128_int_counts, r128_int_pwr, r128_lra_counts, r128_lra_pwr,
            blk_gains, blk_dry, blk_s6, blk_lfe, blk_in_mom, blk_post_agc_wb, blk_falling, tmp,
        )
        _sur_stage7_to_9_block(
            n, ctr, channels, num_pairs, has_lfe, is_bed, inv_n_bed,
            ps, pi, sf, ds, d_bands, front_bq, wb1_sc_hp_c, wb1_sc_sh_c, xo7_c, bands,
            glue_sc_hp_c, glue_sc_sh_c, blk_gains, blk_post_aud, blk_s6, blk_lfe,
            blk_post_agc_wb, blk_falling, blk_s10,
            sc_mb, tmp, coupled_scratch, gate_scratch,
        )
        _sur_stage10_to_11_block(
            n, channels, num_pairs, has_lfe, final_ctrl, f_scalars, si, fin_bq,
            c4_lo, c4_mid, c4_hi, hb1_pairs, hb1_pairs2, hb2_pairs, hb2_pairs2,
            h_noop_wings, lm_fir_wings, hm_fir_wings,
            os4_up1, os4_up2, os4_d2_dly, os4_d2_conv, os4_d1_dly, os4_d1_conv, os4_idx, os4_win,
            os2_up, os2_ddly, os2_dconv, os2_idx, tp_up1, tp_up2, tp_idx, dly_buf, dly_meta,
            lm_fir_hist, lm_fir_state, hm_fir_hist, hm_fir_state,
            lim_delay, lim_front, lim_back, lim_box1, lim_box2, lim_istate, lim_fstate,
            lfe_pre_tp_delay, final_meta_delay, blk_s10, blk_pre_trim, tmp,
        )
        _sur_output_block(
            buf, pos, n, ctr, channels, num_pairs, has_lfe, is_bed, bs1770_w, inv_n_bed,
            ps, pi, tu, sm_f, sm_u, front_bq, k_shelf_c, k_rlb_a,
            r128_f, r128_i, r128_blocks, r128_int_counts, r128_int_pwr, r128_lra_counts, r128_lra_pwr,
            blk_gains, blk_dry, blk_pre_trim, blk_in_mom, blk_falling, out_row,
        )
        pi[PI_BLOCK_COUNTER] = (ctr + n) & 0xFFFFFFFF
        pos += n


# ============================================================================
# Stateful Surround Processor Wrapper
# ============================================================================


class SurroundDspState:
    """Stateful 3..8-channel gain-linked surround DSP core (exact Rust ``surround.rs`` parity)."""

    def __init__(self, sample_rate: int, channels: int, config: StreamDspConfig) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = max(3, min(MAX_SURROUND_CH, int(channels)))
        self.num_pairs = (self.channels + 1) // 2
        self.has_lfe = self.channels >= 6
        self._fs = float(max(8000, min(192000, self.sample_rate)))
        self._ctrl_fs = self._fs / float(CTRL_DECIM)

        self._is_bed = np.zeros(MAX_SURROUND_CH, dtype=np.int64)
        n_bed = 0
        for ch in range(self.channels):
            if not (self.has_lfe and ch == 3):
                self._is_bed[ch] = 1
                n_bed += 1
        self._bs1770_w = _bs1770_channel_weights(self.channels)

        fs = self._fs
        band_half_win = max(6, min((MAX_LOOKAHEAD_SAMPLES // 4) - 4, round(fs * 0.00125)))
        final_half_win = max(8, min((MAX_LOOKAHEAD_SAMPLES // 2) - 4, round(fs * 0.0025)))
        self._band_delay_len = 2 * band_half_win - 1
        self._final_delay_len = 2 * final_half_win - 1
        self._band_half_win = band_half_win
        self._final_half_win = final_half_win
        self._lfe_pre_tp_len = min(
            MAX_LOOKAHEAD_SAMPLES - 1,
            STAGE6_ALIGN_DELAY + self._band_delay_len + OVERSAMPLER_4X_DELAY,
        )
        total_lat = max(1, self.latency_samples)

        self._c4_lo = np.array(lr4_coeffs(fs, 200.0), dtype=np.float64)
        self._c4_mid = np.array(lr4_coeffs(fs, 900.0), dtype=np.float64)
        self._c4_hi = np.array(lr4_coeffs(fs, 2800.0), dtype=np.float64)
        self._hb1_pairs = build_halfband_pairs(HB1_PAIRS, HB1_HALF, 6.2)
        self._hb1_pairs2 = self._hb1_pairs * 2.0
        self._hb2_pairs = build_halfband_pairs(HB2_PAIRS, HB2_HALF, 6.0)
        self._hb2_pairs2 = self._hb2_pairs * 2.0
        h_center, h_wings, up4_l1 = _compute_h_noop_ir(
            self._hb1_pairs, self._hb1_pairs2, self._hb2_pairs, self._hb2_pairs2
        )
        self._h_noop_wings = h_wings
        lm_c0, self._lm_fir_wings = build_fir_lpf_coeffs(fs, 1050.0, 5.0, LM_FIR_HALF)
        hm_c0, self._hm_fir_wings = build_fir_lpf_coeffs(fs, 3300.0, 5.0, HM_FIR_HALF)

        self._f_scalars = np.zeros(FS_LEN, dtype=np.float64)
        self._f_scalars[FS_ENV_C] = math.exp(-1.0 / (fs * 0.075))
        self._f_scalars[FS_SLEW_FAST_C] = math.exp(-1.0 / (fs * 0.005))
        self._f_scalars[FS_TP_DECAY] = math.exp(-1.0 / (fs * 0.5))
        self._f_scalars[FS_CLIP_SMOOTH] = math.exp(-1.0 / (fs * 0.25))
        self._f_scalars[FS_TREBLE_B0] = 1.0
        self._f_scalars[FS_BASS_LP_B0 : FS_BASS_LP_A2 + 1] = lr4_coeffs(fs, 480.0)
        self._f_scalars[FS_AP480_B0 : FS_AP480_A2 + 1] = biquad_allpass_2nd(fs, 480.0, _FRAC_1_SQRT_2)
        self._f_scalars[FS_H_NOOP_CENTER] = h_center
        self._f_scalars[FS_UP4_L1_BOUND] = up4_l1
        self._f_scalars[FS_LM_FIR_C0] = lm_c0
        self._f_scalars[FS_HM_FIR_C0] = hm_c0

        npairs = self.num_pairs
        self._fin_bq = np.zeros((npairs * _FIN_BQ_STRIDE, 4), dtype=np.float64)
        self._os4_up1 = np.zeros((npairs * 3, HB1_UP_N2, 2), dtype=np.float64)
        self._os4_up2 = np.zeros((npairs * 3, HB2_N2, 2), dtype=np.float64)
        self._os4_d2_dly = np.zeros((npairs * 3, HB2_N, 2), dtype=np.float64)
        self._os4_d2_conv = np.zeros((npairs * 3, HB2_N2, 2), dtype=np.float64)
        self._os4_d1_dly = np.zeros((npairs * 3, HB1_N, 2), dtype=np.float64)
        self._os4_d1_conv = np.zeros((npairs * 3, HB1_N2, 2), dtype=np.float64)
        self._os4_idx = np.zeros((npairs * 3, 8), dtype=np.int64)
        self._os4_win = np.zeros((npairs * 3, 2), dtype=np.float64)
        self._os2_up = np.zeros((npairs, HB2_N2, 2), dtype=np.float64)
        self._os2_ddly = np.zeros((npairs, HB2_N, 2), dtype=np.float64)
        self._os2_dconv = np.zeros((npairs, HB2_N2, 2), dtype=np.float64)
        self._os2_idx = np.zeros((npairs, 2), dtype=np.int64)
        self._tp_up1 = np.zeros((npairs, HB1_N2, 2), dtype=np.float64)
        self._tp_up2 = np.zeros((npairs, HB2_N2, 2), dtype=np.float64)
        self._tp_idx = np.zeros((npairs, 2), dtype=np.int64)
        self._dly_buf = np.zeros((npairs * 5, ALIGN_DELAY_BUF, 2), dtype=np.float64)
        self._dly_meta = np.zeros((npairs * 5, 2), dtype=np.int64)
        self._lm_fir_hist = np.zeros((npairs, LM_FIR_N2, 2), dtype=np.float64)
        self._lm_fir_state = np.zeros((npairs, 2), dtype=np.int64)
        self._hm_fir_hist = np.zeros((npairs, HM_FIR_N2, 2), dtype=np.float64)
        self._hm_fir_state = np.zeros((npairs, 2), dtype=np.int64)
        self._lim_delay = np.zeros((5, MAX_LOOKAHEAD_SAMPLES, MAX_SURROUND_CH), dtype=np.float64)
        self._lim_front = np.zeros((5, MAX_LOOKAHEAD_SAMPLES), dtype=np.float64)
        self._lim_back = np.zeros((5, MAX_LOOKAHEAD_SAMPLES), dtype=np.float64)
        self._lim_box1 = np.ones((5, MAX_LOOKAHEAD_SAMPLES), dtype=np.float64)
        self._lim_box2 = np.ones((5, MAX_LOOKAHEAD_SAMPLES), dtype=np.float64)
        self._lim_istate = np.zeros((5, 14), dtype=np.int64)
        self._lim_fstate = np.zeros((5, 7), dtype=np.float64)
        self._lfe_pre_tp_delay = np.zeros(MAX_LOOKAHEAD_SAMPLES, dtype=np.float64)
        self._final_meta_delay = np.zeros((MAX_LOOKAHEAD_SAMPLES, 2), dtype=np.float64)

        self._ps = np.zeros(PS_LEN, dtype=np.float64)
        self._pi = np.zeros(PI_LEN, dtype=np.int64)
        self._sf = np.zeros(2, dtype=np.float64)
        self._si = np.zeros(5, dtype=np.int64)
        self._sf[_SF_INV_N_BED] = 1.0 / float(max(1, n_bed))
        self._si[_SI_LFE_PRE_TP_LEN] = self._lfe_pre_tp_len

        self._ds = np.zeros(DS_LEN, dtype=np.float64)
        self._d_bands = np.zeros((NUM_BANDS, 11), dtype=np.float64)
        self._d_stereo_tgt = np.zeros(NUM_STEREO_BANDS, dtype=np.float64)
        self._final_ctrl = np.zeros(FC_LEN, dtype=np.float64)
        self._sm_band_post_trim = np.ones(NUM_BANDS, dtype=np.float64)
        self._dry_delay = np.zeros((total_lat, MAX_SURROUND_CH), dtype=np.float64)
        self._front_bq = np.zeros((npairs * _FBQ_STRIDE, 4), dtype=np.float64)
        self._sub_hp_c = np.array(hp2_coeffs(fs, 25.0), dtype=np.float64)
        self._phase_rot_z1 = np.zeros((npairs * 4, 2), dtype=np.float64)
        self._phase_rot_c = make_phase_rotator_coeffs(fs)

        self._tr_c_lo = np.array(lr4_coeffs(fs, 160.0), dtype=np.float64)
        self._tr_c_hi = np.array(lr4_coeffs(fs, 2500.0), dtype=np.float64)
        self._tr_bands = np.zeros((3, 13), dtype=np.float64)
        for idx, (f_s, m_s, r_s) in enumerate(
            ((0.0045, 0.085, 0.055), (0.0030, 0.070, 0.045), (0.0022, 0.055, 0.035))
        ):
            self._tr_bands[idx, TR_FAST_ALPHA] = 1.0 - math.exp(-1.0 / (fs * f_s))
            self._tr_bands[idx, TR_MED_ALPHA] = 1.0 - math.exp(-1.0 / (fs * m_s))
            self._tr_bands[idx, TR_LONG_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.400))
            self._tr_bands[idx, TR_PEAK_REL_C] = math.exp(-1.0 / (fs * 0.400))
            self._tr_bands[idx, TR_ATT_C] = math.exp(-1.0 / (self._ctrl_fs * 0.0015))
            self._tr_bands[idx, TR_REL_C] = math.exp(-1.0 / (self._ctrl_fs * r_s))

        self._agc_split_c = np.array(lr4_coeffs(fs, 180.0), dtype=np.float64)
        self._agc_sc_hp_c = np.zeros(3, dtype=np.float64)
        self._agc_sc_sh_c = np.array(biquad_high_shelf(fs, 3200.0, 0.7, -3.5), dtype=np.float64)
        self._last_eq_sig = np.full(5, np.nan, dtype=np.float64)
        self._eq_coeffs = np.zeros((4, 5), dtype=np.float64)
        self._eq_coeffs[:, 0] = 1.0
        self._eq_is_id = np.ones(4, dtype=np.int64)

        self._bass_tu = np.zeros((2, 17), dtype=np.float64)
        for u, (lo_hz, hi_hz, f_s, s_s, a_s, r_s) in enumerate(
            ((36.0, 105.0, 0.004, 0.115, 0.003, 0.055), (75.0, 185.0, 0.0025, 0.085, 0.002, 0.042))
        ):
            self._bass_tu[u, BT_FAST_ALPHA] = 1.0 - math.exp(-1.0 / (fs * f_s))
            self._bass_tu[u, BT_SLOW_ALPHA] = 1.0 - math.exp(-1.0 / (fs * s_s))
            self._bass_tu[u, BT_ATT_ALPHA] = 1.0 - math.exp(-1.0 / (fs * a_s))
            self._bass_tu[u, BT_REL_ALPHA] = 1.0 - math.exp(-1.0 / (fs * r_s))
            self._bass_tu[u, BT_HP_B0 : BT_HP_A2 + 1] = biquad_butterworth_hp(fs, lo_hz)
            self._bass_tu[u, BT_LP_B0 : BT_LP_A2 + 1] = biquad_butterworth_lp(fs, hi_hz)

        self._warmth_in_c = np.array(biquad_butterworth_lp(fs, 95.0), dtype=np.float64)
        self._warmth_hp_c = np.array(biquad_butterworth_hp(fs, 95.0), dtype=np.float64)
        self._warmth_lp_c = np.array(lr4_coeffs(fs, 250.0), dtype=np.float64)
        self._wb1_sc_hp_c = np.array(hp2_coeffs(fs, 220.0), dtype=np.float64)
        self._wb1_sc_sh_c = np.array(biquad_high_shelf(fs, 5000.0, 0.7, -3.0), dtype=np.float64)
        self._glue_sc_hp_c = np.array(hp2_coeffs(fs, 220.0), dtype=np.float64)
        self._glue_sc_sh_c = np.array(biquad_high_shelf(fs, 5500.0, 0.7, -3.0), dtype=np.float64)
        self._last_xo_hz = np.array(CROSSOVER_DEFAULT_HZ, dtype=np.float64)
        self._xo7_c = make_lr4_coeffs_array(fs, CROSSOVER_DEFAULT_HZ)

        self._bands = np.zeros((NUM_BANDS, 11), dtype=np.float64)
        for b in range(NUM_BANDS):
            lim_pwr_s = (0.0120, 0.0075, 0.0045, 0.0022, 0.0022, 0.0022, 0.0022)[b]
            self._bands[b, BS_LIM_PWR_ALPHA] = 1.0 - math.exp(-1.0 / (fs * lim_pwr_s))
            self._bands[b, BS_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * _BAND_RMS_WINDOW_S[b]))

        self._k_shelf_c = np.array(biquad_bs1770_high_shelf(fs), dtype=np.float64)
        self._k_rlb_a = np.array(biquad_bs1770_rlb_hp_a(fs), dtype=np.float64)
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

        # Pre-allocated L1-cached 64-frame block scratch buffers
        self._blk_gains = np.zeros((FINAL_BLOCK_MAX, 5), dtype=np.float64)
        self._blk_post_aud = np.zeros((FINAL_BLOCK_MAX, NUM_BANDS), dtype=np.float64)
        self._blk_dry = np.zeros((FINAL_BLOCK_MAX, MAX_SURROUND_CH), dtype=np.float64)
        self._blk_s6 = np.zeros((FINAL_BLOCK_MAX, MAX_SURROUND_CH), dtype=np.float64)
        self._blk_lfe = np.zeros(FINAL_BLOCK_MAX, dtype=np.float64)
        self._blk_s10 = np.zeros((FINAL_BLOCK_MAX, MAX_SURROUND_CH), dtype=np.float64)
        self._blk_pre_trim = np.zeros((FINAL_BLOCK_MAX, MAX_SURROUND_CH), dtype=np.float64)
        self._blk_in_mom = np.zeros(FINAL_BLOCK_MAX, dtype=np.float64)
        self._blk_post_agc_wb = np.zeros(FINAL_BLOCK_MAX, dtype=np.float64)
        self._blk_falling = np.zeros(FINAL_BLOCK_MAX, dtype=np.int64)
        self._sc_mb = np.zeros((NUM_BANDS, MAX_SURROUND_CH), dtype=np.float64)
        self._tmp = np.zeros((16, MAX_SURROUND_CH), dtype=np.float64)
        self._out_row = np.zeros(MAX_SURROUND_CH, dtype=np.float64)
        self._coupled_scratch = np.zeros(NUM_BANDS, dtype=np.float64)
        self._gate_scratch = np.zeros(NUM_BANDS, dtype=np.float64)

        self.reset_with_config(config, init_mode=True)

    @property
    def latency_samples(self) -> int:
        return (
            STAGE6_ALIGN_DELAY
            + OVERSAMPLER_4X_DELAY
            + self._band_delay_len
            + HB1_PAIRS
            + (HB2_PAIRS // 2)
            + self._final_delay_len
        )

    def _init_static_constants(self) -> None:
        fs = self._fs
        ctrl_fs = self._ctrl_fs
        ps = self._ps
        pi = self._pi

        param_slew_c = math.exp(-1.0 / (fs * 0.025))
        block_slew_a = float(np.float32(math.exp(-1.0 / ((fs / 64.0) * 0.025))))
        ps[PS_SAMPLE_RATE] = fs
        ps[PS_PARAM_SLEW_ALPHA] = 1.0 - param_slew_c
        ps[PS_BLOCK_SLEW_A] = block_slew_a
        ps[PS_BLOCK_SLEW_B] = 1.0 - block_slew_a
        ps[PS_AUDIO_GAIN_SLEW_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.012))
        ps[PS_AUDITION_SLEW_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.012))
        ps[PS_TR_METER_DECAY] = math.exp(-1.0 / (ctrl_fs * 0.600))
        ps[PS_AGC_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.045))
        ps[PS_AGC_FAST_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.008))
        ps[PS_AGC_MOM_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.400))
        ps[PS_AGC_SLOW3S_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 3.0))
        ps[PS_AGC_BYPASS_C] = math.exp(-1.0 / (ctrl_fs * 0.030))
        ps[PS_AGC_BASS_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.055))
        ps[PS_WB1_RMS_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.085))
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
        ps[PS_CORR_ALPHA] = 1.0 - math.exp(-1.0 / (fs * 0.20))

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

    def _reset_final_stage(self) -> None:
        self._fin_bq.fill(0.0)
        self._os4_up1.fill(0.0)
        self._os4_up2.fill(0.0)
        self._os4_d2_dly.fill(0.0)
        self._os4_d2_conv.fill(0.0)
        self._os4_d1_dly.fill(0.0)
        self._os4_d1_conv.fill(0.0)
        self._os4_idx.fill(0)
        self._os4_win.fill(0.0)
        self._os2_up.fill(0.0)
        self._os2_ddly.fill(0.0)
        self._os2_dconv.fill(0.0)
        self._os2_idx.fill(0)
        self._tp_up1.fill(0.0)
        self._tp_up2.fill(0.0)
        self._tp_idx.fill(0)
        self._dly_buf.fill(0.0)
        for p in range(self.num_pairs):
            self._dly_meta[p * 5 + 0, :] = (OVERSAMPLER_2X_DELAY, 0)
            self._dly_meta[p * 5 + 1, :] = (OVERSAMPLER_4X_DELAY, 0)
            self._dly_meta[p * 5 + 2, :] = (STAGE6_ALIGN_DELAY, 0)
            self._dly_meta[p * 5 + 3, :] = (STAGE6_ALIGN_DELAY - (OVERSAMPLER_2X_DELAY + LM_FIR_HALF), 0)
            self._dly_meta[p * 5 + 4, :] = (HM_FIR_HALF, 0)
        self._lm_fir_hist.fill(0.0)
        self._lm_fir_state.fill(0)
        self._lm_fir_state[:, 1] = 2 * LM_FIR_HALF + 1
        self._hm_fir_hist.fill(0.0)
        self._hm_fir_state.fill(0)
        self._hm_fir_state[:, 1] = 2 * HM_FIR_HALF + 1

        self._lim_delay.fill(0.0)
        self._lim_front.fill(0.0)
        self._lim_back.fill(0.0)
        self._lim_box1.fill(1.0)
        self._lim_box2.fill(1.0)
        for slot in range(5):
            hw = self._final_half_win if slot == 4 else self._band_half_win
            dl = 2 * hw - 1
            pw = 2 * hw
            self._lim_istate[slot, LI_DELAY_LEN] = dl
            self._lim_istate[slot, LI_PEAK_WIN_LEN] = pw
            self._lim_istate[slot, LI_WRITE_IDX] = 0
            self._lim_istate[slot, LI_FRONT_LEN] = pw
            self._lim_istate[slot, LI_BACK_LEN] = 0
            self._lim_istate[slot, LI_WINDOW_STALE] = 0
            self._lim_istate[slot, LI_B1_LEN] = hw
            self._lim_istate[slot, LI_B1_IDX] = 0
            self._lim_istate[slot, LI_B1_DRIFT] = 0
            self._lim_istate[slot, LI_B1_NON_UNITY] = 0
            self._lim_istate[slot, LI_B2_LEN] = hw
            self._lim_istate[slot, LI_B2_IDX] = 0
            self._lim_istate[slot, LI_B2_DRIFT] = 0
            self._lim_istate[slot, LI_B2_NON_UNITY] = 0
            self._lim_fstate[slot, LF_BACK_MAX] = 0.0
            self._lim_fstate[slot, LF_REL_FAST] = 1.0
            self._lim_fstate[slot, LF_REL_SLOW] = 1.0
            self._lim_fstate[slot, LF_B1_SUM] = float(hw)
            self._lim_fstate[slot, LF_B1_INV_LEN] = 1.0 / float(hw)
            self._lim_fstate[slot, LF_B2_SUM] = float(hw)
            self._lim_fstate[slot, LF_B2_INV_LEN] = 1.0 / float(hw)

        self._lfe_pre_tp_delay.fill(0.0)
        self._si[_SI_LFE_PRE_TP_IDX] = 0
        self._final_meta_delay[:, 0] = 0.0
        self._final_meta_delay[:, 1] = (
            float(self._final_ctrl[FC_CEILING_LIN])
            if self._final_ctrl[FC_LIMITER_ENABLED] != 0.0
            else 1.0e6
        )
        self._si[_SI_FINAL_TP_IDX] = 0
        self._si[_SI_CLIP_WAS_ENABLED] = 1 if self._final_ctrl[FC_CLIP_ENABLED] != 0.0 else 0
        for idx in (
            FS_PWR_L1, FS_PWR_L2, FS_PWR_LM1, FS_PWR_LM2, FS_PWR_HM1, FS_PWR_HM2, FS_PWR_H1, FS_PWR_H2
        ):
            self._f_scalars[idx] = 1e-6
        self._f_scalars[FS_SMOOTH_DRIVE] = self._final_ctrl[FC_DRIVE_LIN]
        self._f_scalars[FS_SMOOTH_BASS_CLIP] = self._final_ctrl[FC_BASS_CLIP_NORM]
        self._f_scalars[FS_SMOOTH_GOV_LM] = 1.0
        self._f_scalars[FS_SMOOTH_GOV_HM] = 1.0
        self._f_scalars[FS_SMOOTH_GOV_H] = 1.0
        self._f_scalars[FS_LAST_GR_LIN] = 1.0
        self._f_scalars[FS_LAST_TP_LIN] = 0.0
        self._f_scalars[FS_CLIP_WIN] = 0.0

    def reset_with_config(self, cfg: StreamDspConfig, *, init_mode: bool = False) -> None:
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
        pi[PI_EQ_SKIP_MASK] = 0x0F if init_mode else 0

        ps[PS_BYPASS_MIX] = 1.0 if tu[PU_ENABLED] != 0 else 0.0
        ps[PS_PHASE_ROT_MIX] = 1.0 if tu[PU_PHASE_ROTATOR] != 0 else 0.0
        ps[PS_SMOOTH_IN_GAIN] = self._ds[DS_IN_GAIN_LIN]
        ps[PS_SMOOTH_OUT_PRE] = self._ds[DS_OUT_GAIN_PRE_LIN]
        ps[PS_SMOOTH_OUT_POST] = self._ds[DS_OUT_GAIN_POST_LIN]
        ps[PS_SMOOTH_MAKEUP] = self._ds[DS_MAKEUP_LIN]
        ps[PS_CACHED_PRE_BOOST] = self._ds[DS_OUT_GAIN_PRE_LIN]
        ps[PS_CACHED_TOTAL_OUT_LIN] = self._ds[DS_OUT_GAIN_POST_LIN]
        self._sm_band_post_trim[:] = self._d_bands[:, DB_POST_TRIM_LIN]

        self._dry_delay.fill(0.0)
        self._front_bq.fill(0.0)
        self._phase_rot_z1.fill(0.0)

        sc_hz = float(ef[PF_AGC_SIDECHAIN_HPF_HZ])
        ps[PS_LAST_SC_HPF_HZ] = sc_hz
        self._agc_sc_hp_c[:] = hp2_coeffs(self._fs, sc_hz)

        for idx in range(3):
            self._tr_bands[idx, TR_FAST_SQ] = 1e-8
            self._tr_bands[idx, TR_MED_SQ] = 1e-8
            self._tr_bands[idx, TR_LONG_SQ] = 1e-6
            self._tr_bands[idx, TR_PEAK_ENV] = 1e-3
            self._tr_bands[idx, TR_BOOST_DB] = 0.0
            self._tr_bands[idx, TR_GAIN_LIN] = 1.0
            self._tr_bands[idx, TR_GAIN_STEP] = 0.0
        ps[PS_TR_PEAK_BOOST_DB] = 0.0

        init_sq = 1e-4 if init_mode else 1e-6
        ps[PS_AGC_RMS_SQ] = init_sq
        ps[PS_AGC_FAST_SQ] = init_sq
        ps[PS_AGC_MOM_SQ] = 1e-12 if init_mode else 1e-6
        ps[PS_AGC_SLOW3S_SQ] = 1e-12 if init_mode else 1e-6
        ps[PS_LAST_AGC_MOM_DB] = -120.0 if init_mode else -60.0
        ps[PS_AGC_SLOPE_PREV_DB] = -120.0
        ps[PS_AGC_SLOPE_DB_S] = 0.0
        ps[PS_AGC_BASS_RMS_SQ] = init_sq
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

        for u in range(2):
            self._bass_tu[u, BT_FAST_SQ] = 1e-7
            self._bass_tu[u, BT_SLOW_SQ] = 1e-7
            self._bass_tu[u, BT_ENV] = 0.0

        ps[PS_WB1_RMS_SQ] = init_sq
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
        self._sf[_SF_BAND0_COMP_ONLY_LIN] = 1.0

        ps[PS_GLUE_RMS_SQ] = init_sq
        ps[PS_GLUE_GAIN_DB] = 0.0
        ps[PS_GLUE_GAIN_LIN] = 1.0

        self._reset_final_stage()
        _surround_update_treble_trim(
            self._fs, float(ef[PF_FINAL_TREBLE_DB]), self.num_pairs, self._f_scalars, self._fin_bq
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
        ps[PS_CORR_LL] = 1e-9 if init_mode else 1e-6
        ps[PS_CORR_RR] = 1e-9 if init_mode else 1e-6
        ps[PS_CORR_LR] = 0.0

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

    def update_config(self, cfg: StreamDspConfig) -> None:
        raw_f, raw_u = _pack_raw_params(cfg)
        if np.array_equal(raw_f, self._raw_tf) and np.array_equal(raw_u, self._raw_tu):
            return
        self._raw_tf[:] = raw_f
        self._raw_tu[:] = raw_u
        tf, tu = _sanitize_params(raw_f, raw_u)
        ef, eu = _effective_section_targets(tf, tu)
        if not (
            np.array_equal(ef, self._eff_tf)
            and np.array_equal(eu, self._eff_tu)
            and np.array_equal(tf, self._tf)
            and np.array_equal(tu, self._tu)
        ):
            self._tf[:] = tf
            self._tu[:] = tu
            self._eff_tf[:] = ef
            self._eff_tu[:] = eu
            self._pi[PI_PARAMS_SETTLED] = 0
            self._pi[PI_GAINS_SETTLED] = 0

    def reset_loudness_meters(self) -> None:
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

    def process_inplace(self, arr: npt.NDArray[np.float32]) -> None:
        process_surround_f32_kernel(
            arr,
            self.channels,
            self.num_pairs,
            self.has_lfe,
            self._is_bed,
            self._bs1770_w,
            self._ps,
            self._pi,
            self._sf,
            self._si,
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
            self._front_bq,
            self._sub_hp_c,
            self._phase_rot_z1,
            self._phase_rot_c,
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
            self._glue_sc_hp_c,
            self._glue_sc_sh_c,
            self._k_shelf_c,
            self._k_rlb_a,
            self._r128_f,
            self._r128_i,
            self._r128_blocks,
            self._r128_int_counts,
            self._r128_int_pwr,
            self._r128_lra_counts,
            self._r128_lra_pwr,
            self._f_scalars,
            self._fin_bq,
            self._c4_lo,
            self._c4_mid,
            self._c4_hi,
            self._hb1_pairs,
            self._hb1_pairs2,
            self._hb2_pairs,
            self._hb2_pairs2,
            self._h_noop_wings,
            self._lm_fir_wings,
            self._hm_fir_wings,
            self._os4_up1,
            self._os4_up2,
            self._os4_d2_dly,
            self._os4_d2_conv,
            self._os4_d1_dly,
            self._os4_d1_conv,
            self._os4_idx,
            self._os4_win,
            self._os2_up,
            self._os2_ddly,
            self._os2_dconv,
            self._os2_idx,
            self._tp_up1,
            self._tp_up2,
            self._tp_idx,
            self._dly_buf,
            self._dly_meta,
            self._lm_fir_hist,
            self._lm_fir_state,
            self._hm_fir_hist,
            self._hm_fir_state,
            self._lim_delay,
            self._lim_front,
            self._lim_back,
            self._lim_box1,
            self._lim_box2,
            self._lim_istate,
            self._lim_fstate,
            self._lfe_pre_tp_delay,
            self._final_meta_delay,
            self._blk_gains,
            self._blk_post_aud,
            self._blk_dry,
            self._blk_s6,
            self._blk_lfe,
            self._blk_s10,
            self._blk_pre_trim,
            self._blk_in_mom,
            self._blk_post_agc_wb,
            self._blk_falling,
            self._sc_mb,
            self._tmp,
            self._out_row,
            self._coupled_scratch,
            self._gate_scratch,
        )

    def metrics(self) -> DspMetricsSnapshot:
        ps = self._ps
        fs_arr = self._f_scalars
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
            band_gain_db=tuple(
                float(
                    self._bands[i, BS_COMP_DB]
                    + self._bands[i, BS_GATE_DB]
                    + _lin_to_db(float(self._bands[i, BS_LIM_GAIN]))
                )
                for i in range(NUM_BANDS)
            ),
            final_limiter_gr_db=float(_lin_to_db(max(1e-6, float(fs_arr[FS_LAST_GR_LIN])))),
            clip_activity_pct=max(0.0, min(100.0, float(fs_arr[FS_CLIP_WIN]))),
            glue_gr_db=float(ps[PS_GLUE_GAIN_DB]),
            stereo_band_gain_db=(0.0, 0.0, 0.0, 0.0, 0.0),
            wb1_gr_db=float(ps[PS_WB1_GAIN_DB]),
            agc_bass_gain_db=float(ps[PS_AGC_BASS_GAIN_DB]),
            transient_boost_db=float(ps[PS_TR_PEAK_BOOST_DB]),
        )

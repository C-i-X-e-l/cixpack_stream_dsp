"""Stages 10-11: 4-band priority-protected final peak stage and 5 ms 4x true-peak limiter.

Exact mathematical parity with Rust ``limiter.rs``:
- Phase-coherent 200 / 900 / 2800 Hz LR4 4-band split.
- Ceiling-tied harmonic-filtered bass clipper (480 Hz LR4 LPF + matched AP2 on LM/HM/H).
- 2x (Band LM) and 4x (Bands HM, H, broadband safety) half-band Kaiser FIR clippers with
  exact 55-sample integer delay and collapsed ``h_noop`` fast bypass + 63-sample wakeup replay.
- Linear-phase symmetric Kaiser FIR harmonic filters on Band LM (79-tap) and Band HM (31-tap)
  clipper residuals with exact zero-activity gate and 70-sample total Stage-6 alignment.
- Independent 4-band (2.5 ms) and final (5.0 ms) C1 S-curve lookahead limiters using O(1)
  two-stack sliding-window maxima and unity-bypassed boxcar smoothers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ._jit import njit
from .py_biquad import (
    biquad_allpass_2nd,
    biquad_high_shelf,
    flush_denormal,
    flush_state_array,
    lr4_coeffs,
    tick_ap2,
    tick_biquad,
    tick_lr4_lowpass,
    tick_lr4_split,
)

MAX_LOOKAHEAD_SAMPLES = 1024

# Half-band FIR constants (identical to limiter.rs)
HB1_HALF = 47
HB1_PAIRS = 24
HB1_N = 64
HB1_N2 = 2 * HB1_N
HB1_UP_N = 128
HB1_UP_N2 = 2 * HB1_UP_N

HB2_HALF = 15
HB2_PAIRS = 8
HB2_N = 16
HB2_N2 = 2 * HB2_N

OVERSAMPLER_4X_DELAY = 55
OVERSAMPLER_2X_DELAY = 15
H_NOOP_WINGS = 48

LM_FIR_HALF = 39
LM_FIR_N = 128
LM_FIR_N2 = 2 * LM_FIR_N

HM_FIR_HALF = 15
HM_FIR_N = 32
HM_FIR_N2 = 2 * HM_FIR_N

STAGE6_ALIGN_DELAY = OVERSAMPLER_4X_DELAY + HM_FIR_HALF  # 70
ALIGN_DELAY_BUF = 128
ALIGN_DELAY_MASK = ALIGN_DELAY_BUF - 1
FINAL_BLOCK_MAX = 64

# Block-pipelined scratch slot indices (blk_s: float64[10, 64, 2])
BS_BL = 0
BS_BLM = 1
BS_BHM = 2
BS_BH = 3
BS_LM_DRY15 = 4
BS_LM_DRY54 = 5
BS_HM_DRY55 = 6
BS_HM_DRY70 = 7
BS_CLIP_OUT = 8
BS_SUM_RAW = 9
BS_SLOTS = 10

# Block-pipelined float scratch columns (blk_f: float64[64, 15])
BF_BUD_L = 0
BF_BUD_LM = 1
BF_BUD_HM = 2
BF_BUD_H = 3
BF_SPREAD = 4
BF_LM_CEIL = 5
BF_LM_KNEE = 6
BF_HM_CEIL = 7
BF_HM_KNEE = 8
BF_H_CEIL = 9
BF_H_KNEE = 10
BF_POST_CEIL = 11
BF_POST_KNEE = 12
BF_GOV_MIN = 13
BF_BAND_GR_MIN = 14
BF_COLS = 15

_FRAC_1_SQRT_2 = math.sqrt(0.5)
_SQRT_2 = math.sqrt(2.0)

# FinalStageControls flat float64[30] indices
FC_LIMITER_ENABLED = 0
FC_DRIVE_LIN = 1
FC_CEILING_LIN = 2
FC_CLIP_ENABLED = 3
FC_CLIP_BALANCE = 4
FC_CLIP_OFFSET_LIN = 5
FC_CLIP_KNEE_RATIO = 6
FC_BASS_CLIP_NORM = 7
FC_BASS_CLIP_KNEE_RATIO = 8
FC_REL_L_FAST = 9
FC_REL_L_SLOW = 10
FC_REL_LM_FAST = 11
FC_REL_LM_SLOW = 12
FC_REL_HM_FAST = 13
FC_REL_HM_SLOW = 14
FC_REL_H_FAST = 15
FC_REL_H_SLOW = 16
FC_REL_FINAL_FAST = 17
FC_REL_FINAL_SLOW = 18
FC_REL_FINAL_FAST_WIDE = 19
FC_REL_FINAL_SLOW_WIDE = 20
FC_EFF_SPARSE = 21
FC_IDLE_FLOOR = 22
FC_ACTIVE_THRESH_HALF = 23
FC_INV_ACTIVE_THRESH = 24
FC_CAP_H = 25
FC_BROAD_CEIL = 26
FC_SAFE_CEILING = 27
FC_GOV_RATIO = 28
FC_UPPER_CLIP_SCALE = 29
FC_LEN = 30

# FinalLimiterState scalar array indices (float64[38])
FS_ENV_C = 0
FS_PWR_L1 = 1
FS_PWR_L2 = 2
FS_PWR_LM1 = 3
FS_PWR_LM2 = 4
FS_PWR_HM1 = 5
FS_PWR_HM2 = 6
FS_PWR_H1 = 7
FS_PWR_H2 = 8
FS_SLEW_FAST_C = 9
FS_SMOOTH_DRIVE = 10
FS_SMOOTH_BASS_CLIP = 11
FS_SMOOTH_GOV_LM = 12
FS_SMOOTH_GOV_HM = 13
FS_SMOOTH_GOV_H = 14
FS_LAST_TREBLE_DB = 15
FS_TP_DECAY = 16
FS_CLIP_SMOOTH = 17
FS_LAST_GR_LIN = 18
FS_LAST_TP_LIN = 19
FS_CLIP_WIN = 20
FS_TREBLE_B0 = 21
FS_TREBLE_B1 = 22
FS_TREBLE_B2 = 23
FS_TREBLE_A1 = 24
FS_TREBLE_A2 = 25
FS_BASS_LP_B0 = 26
FS_BASS_LP_A1 = 27
FS_BASS_LP_A2 = 28
FS_AP480_B0 = 29
FS_AP480_B1 = 30
FS_AP480_B2 = 31
FS_AP480_A1 = 32
FS_AP480_A2 = 33
FS_H_NOOP_CENTER = 34
FS_UP4_L1_BOUND = 35
FS_LM_FIR_C0 = 36
FS_HM_FIR_C0 = 37
FS_LEN = 38

# f_ints indices (int64[2])
FI_FINAL_TP_IDX = 0
FI_CLIP_WAS_ENABLED = 1

# os4_idx columns (int64[3, 8])
OS4_UP1_IDX = 0
OS4_UP2_IDX = 1
OS4_D2_IDX = 2
OS4_D1_IDX = 3
OS4_COLLAPSED = 4
OS4_UNCLIPPED_RUN = 5
OS4_QUIET_RUN = 6
OS4_WIN_COUNT = 7

# lim_istate columns (int64[5, 14])
LI_DELAY_LEN = 0
LI_PEAK_WIN_LEN = 1
LI_WRITE_IDX = 2
LI_FRONT_LEN = 3
LI_BACK_LEN = 4
LI_WINDOW_STALE = 5
LI_B1_LEN = 6
LI_B1_IDX = 7
LI_B1_DRIFT = 8
LI_B1_NON_UNITY = 9
LI_B2_LEN = 10
LI_B2_IDX = 11
LI_B2_DRIFT = 12
LI_B2_NON_UNITY = 13

# lim_fstate columns (float64[5, 7])
LF_BACK_MAX = 0
LF_REL_FAST = 1
LF_REL_SLOW = 2
LF_B1_SUM = 3
LF_B1_INV_LEN = 4
LF_B2_SUM = 5
LF_B2_INV_LEN = 6


# ============================================================================
# Filter Design Helpers (pure Python startup-only)
# ============================================================================


def _bessel_i0(x: float) -> float:
    """Modified Bessel function of the first kind, order 0."""
    total = 1.0
    term = 1.0
    half_x_sq = 0.25 * x * x
    for k in range(1, 26):
        term *= half_x_sq / (k * k)
        total += term
        if term < 1e-16 * total:
            break
    return total


def build_halfband_pairs(pairs: int, half_len: int, beta: float) -> npt.NDArray[np.float64]:
    """Design symmetric odd-tap coefficients for a Kaiser-windowed half-band FIR."""
    coeffs = np.zeros(pairs, dtype=np.float64)
    denom = _bessel_i0(beta)
    half_sum = 0.0
    for k in range(pairs):
        offset = float(2 * k + 1)
        sign = 1.0 if (k % 2 == 0) else -1.0
        sinc = sign / (math.pi * offset)
        r = offset / float(half_len)
        arg = math.sqrt(max(0.0, 1.0 - r * r))
        v = sinc * (_bessel_i0(beta * arg) / denom)
        coeffs[k] = v
        half_sum += v
    coeffs *= 0.25 / half_sum
    return coeffs


def build_fir_lpf_coeffs(
    fs: float, cutoff_hz: float, beta: float, half: int
) -> tuple[float, npt.NDArray[np.float64]]:
    """Design symmetric Kaiser-windowed linear-phase FIR lowpass ``(c0, wings)``."""
    fn_norm = max(0.015, min(0.42, cutoff_hz / max(fs, 8000.0)))
    denom = _bessel_i0(beta)
    c0 = 2.0 * fn_norm
    wings = np.zeros(half, dtype=np.float64)
    total = c0
    for k in range(1, half + 1):
        kf = float(k)
        sinc = math.sin(2.0 * math.pi * fn_norm * kf) / (math.pi * kf)
        r = kf / float(half)
        w = _bessel_i0(beta * math.sqrt(max(0.0, 1.0 - r * r))) / denom
        tap = sinc * w
        wings[k - 1] = tap
        total += 2.0 * tap
    inv_sum = 1.0 / total if abs(total) > 1e-12 else 1.0
    c0 *= inv_sum
    wings *= inv_sum
    return c0, wings


# ============================================================================
# @njit Core Primitives
# ============================================================================


@njit(cache=True, inline="always", error_model="numpy")
def _clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@njit(cache=True, inline="always", error_model="numpy")
def soft_clip_sample(
    x: float, ceiling: float, knee: float, inv_headroom: float
) -> tuple[float, bool]:
    """Fast C1-continuous odd-symmetric soft clipper capped strictly at ``ceiling``."""
    ax = abs(x)
    if ax <= knee:
        return x, False
    u = (ax - knee) * inv_headroom
    u = min(u, 1.0e9)
    shaped = knee + (ceiling - knee) * (u / math.sqrt(1.0 + u * u))
    clamped = min(ceiling, shaped)
    return (clamped if x >= 0.0 else -clamped), True


@njit(cache=True, inline="always", error_model="numpy", fastmath={"contract", "nsz"})
def _sym_dot(
    coeffs: npt.NDArray[np.float64],
    hist: npt.NDArray[np.float64],
    fwd_start: int,
    bwd_end: int,
    pairs: int,
) -> tuple[float, float]:
    """4-way unrolled symmetric stereo FIR dot product (matches Rust ``sym_dot_4x``)."""
    al0 = 0.0
    ar0 = 0.0
    al1 = 0.0
    ar1 = 0.0
    al2 = 0.0
    ar2 = 0.0
    al3 = 0.0
    ar3 = 0.0
    k = 0
    lim = pairs - 3
    while k < lim:
        c0 = coeffs[k]
        c1 = coeffs[k + 1]
        c2 = coeffs[k + 2]
        c3 = coeffs[k + 3]
        f0 = fwd_start + k
        b0 = bwd_end - k
        al0 += c0 * (hist[f0, 0] + hist[b0, 0])
        ar0 += c0 * (hist[f0, 1] + hist[b0, 1])
        al1 += c1 * (hist[f0 + 1, 0] + hist[b0 - 1, 0])
        ar1 += c1 * (hist[f0 + 1, 1] + hist[b0 - 1, 1])
        al2 += c2 * (hist[f0 + 2, 0] + hist[b0 - 2, 0])
        ar2 += c2 * (hist[f0 + 2, 1] + hist[b0 - 2, 1])
        al3 += c3 * (hist[f0 + 3, 0] + hist[b0 - 3, 0])
        ar3 += c3 * (hist[f0 + 3, 1] + hist[b0 - 3, 1])
        k += 4
    acc_l = (al0 + al1) + (al2 + al3)
    acc_r = (ar0 + ar1) + (ar2 + ar3)
    while k < pairs:
        c = coeffs[k]
        fi = fwd_start + k
        bi = bwd_end - k
        acc_l += c * (hist[fi, 0] + hist[bi, 0])
        acc_r += c * (hist[fi, 1] + hist[bi, 1])
        k += 1
    return acc_l, acc_r


@njit(cache=True, inline="always", error_model="numpy", fastmath={"contract", "nsz"})
def _sym_dot_3d(
    coeffs: npt.NDArray[np.float64],
    hist3d: npt.NDArray[np.float64],
    slot: int,
    fwd_start: int,
    bwd_end: int,
    pairs: int,
) -> tuple[float, float]:
    """4-way unrolled symmetric stereo FIR dot product on 3D buffer (zero slice view)."""
    al0 = 0.0
    ar0 = 0.0
    al1 = 0.0
    ar1 = 0.0
    al2 = 0.0
    ar2 = 0.0
    al3 = 0.0
    ar3 = 0.0
    k = 0
    lim = pairs - 3
    while k < lim:
        c0 = coeffs[k]
        c1 = coeffs[k + 1]
        c2 = coeffs[k + 2]
        c3 = coeffs[k + 3]
        f0 = fwd_start + k
        b0 = bwd_end - k
        al0 += c0 * (hist3d[slot, f0, 0] + hist3d[slot, b0, 0])
        ar0 += c0 * (hist3d[slot, f0, 1] + hist3d[slot, b0, 1])
        al1 += c1 * (hist3d[slot, f0 + 1, 0] + hist3d[slot, b0 - 1, 0])
        ar1 += c1 * (hist3d[slot, f0 + 1, 1] + hist3d[slot, b0 - 1, 1])
        al2 += c2 * (hist3d[slot, f0 + 2, 0] + hist3d[slot, b0 - 2, 0])
        ar2 += c2 * (hist3d[slot, f0 + 2, 1] + hist3d[slot, b0 - 2, 1])
        al3 += c3 * (hist3d[slot, f0 + 3, 0] + hist3d[slot, b0 - 3, 0])
        ar3 += c3 * (hist3d[slot, f0 + 3, 1] + hist3d[slot, b0 - 3, 1])
        k += 4
    acc_l = (al0 + al1) + (al2 + al3)
    acc_r = (ar0 + ar1) + (ar2 + ar3)
    while k < pairs:
        c = coeffs[k]
        fi = fwd_start + k
        bi = bwd_end - k
        acc_l += c * (hist3d[slot, fi, 0] + hist3d[slot, bi, 0])
        acc_r += c * (hist3d[slot, fi, 1] + hist3d[slot, bi, 1])
        k += 1
    return acc_l, acc_r


@njit(cache=True, inline="always", error_model="numpy")
def _hb_up_push_only(
    hist: npt.NDArray[np.float64],
    idx: int,
    n_ring: int,
    l: float,
    r: float,
) -> tuple[int, int]:
    """Push one stereo frame into mirrored ring buffer; returns ``(pos, next_idx)``."""
    hist[idx, 0] = l
    hist[idx, 1] = r
    hist[idx + n_ring, 0] = l
    hist[idx + n_ring, 1] = r
    return idx, (idx + 1) & (n_ring - 1)


@njit(cache=True, inline="always", error_model="numpy")
def _hb_up_push_3d(
    hist3d: npt.NDArray[np.float64],
    slot: int,
    idx: int,
    n_ring: int,
    l: float,
    r: float,
) -> tuple[int, int]:
    """Push one stereo frame into mirrored 3D ring buffer without slicing."""
    hist3d[slot, idx, 0] = l
    hist3d[slot, idx, 1] = r
    hist3d[slot, idx + n_ring, 0] = l
    hist3d[slot, idx + n_ring, 1] = r
    return idx, (idx + 1) & (n_ring - 1)


@njit(cache=True, inline="always", error_model="numpy")
def _hb_up_eval_at(
    coeffs2: npt.NDArray[np.float64],
    hist: npt.NDArray[np.float64],
    pos: int,
    n_ring: int,
    pairs: int,
) -> tuple[float, float, float, float]:
    """Evaluate 2x half-band upsampler at historical slot ``pos`` -> ``(even_l, even_r, odd_l, odd_r)``."""
    center = pos + n_ring - pairs
    ev_l = hist[center, 0]
    ev_r = hist[center, 1]
    od_l, od_r = _sym_dot(coeffs2, hist, center + 1, center, pairs)
    return ev_l, ev_r, od_l, od_r


@njit(cache=True, inline="always", error_model="numpy")
def _hb_up_eval_3d(
    coeffs2: npt.NDArray[np.float64],
    hist3d: npt.NDArray[np.float64],
    slot: int,
    pos: int,
    n_ring: int,
    pairs: int,
) -> tuple[float, float, float, float]:
    """Evaluate 2x half-band upsampler directly on 3D history buffer without slicing."""
    center = pos + n_ring - pairs
    ev_l = hist3d[slot, center, 0]
    ev_r = hist3d[slot, center, 1]
    od_l, od_r = _sym_dot_3d(coeffs2, hist3d, slot, center + 1, center, pairs)
    return ev_l, ev_r, od_l, od_r


@njit(cache=True, inline="always", error_model="numpy")
def _hb_down_process(
    coeffs: npt.NDArray[np.float64],
    dly_hist: npt.NDArray[np.float64],
    conv_hist: npt.NDArray[np.float64],
    idx: int,
    n_ring: int,
    pairs: int,
    extra_delay: int,
    s0l: float,
    s0r: float,
    s1l: float,
    s1r: float,
) -> tuple[float, float, int]:
    """Polyphase 2x half-band decimator -> ``(out_l, out_r, next_idx)``."""
    mask = n_ring - 1
    if extra_delay == 0:
        dly_in_l, dly_in_r, conv_in_l, conv_in_r = s0l, s0r, s1l, s1r
        dly_off = pairs - 1
    else:
        dly_in_l, dly_in_r, conv_in_l, conv_in_r = s1l, s1r, s0l, s0r
        dly_off = pairs

    dly_hist[idx, 0] = dly_in_l
    dly_hist[idx, 1] = dly_in_r
    conv_hist[idx, 0] = conv_in_l
    conv_hist[idx, 1] = conv_in_r
    conv_hist[idx + n_ring, 0] = conv_in_l
    conv_hist[idx + n_ring, 1] = conv_in_r
    next_idx = (idx + 1) & mask

    d_slot = (idx - dly_off) & mask
    d_l = dly_hist[d_slot, 0]
    d_r = dly_hist[d_slot, 1]
    center = idx + n_ring - pairs
    w_l, w_r = _sym_dot(coeffs, conv_hist, center + 1, center, pairs)
    return 0.5 * d_l + w_l, 0.5 * d_r + w_r, next_idx


@njit(cache=True, inline="always", error_model="numpy")
def _hb_down_3d(
    coeffs: npt.NDArray[np.float64],
    dly_hist3d: npt.NDArray[np.float64],
    conv_hist3d: npt.NDArray[np.float64],
    slot: int,
    idx: int,
    n_ring: int,
    pairs: int,
    extra_delay: int,
    s0l: float,
    s0r: float,
    s1l: float,
    s1r: float,
) -> tuple[float, float, int]:
    """Polyphase 2x half-band decimator directly on 3D history buffers without slicing."""
    mask = n_ring - 1
    if extra_delay == 0:
        dly_in_l, dly_in_r, conv_in_l, conv_in_r = s0l, s0r, s1l, s1r
        dly_off = pairs - 1
    else:
        dly_in_l, dly_in_r, conv_in_l, conv_in_r = s1l, s1r, s0l, s0r
        dly_off = pairs

    dly_hist3d[slot, idx, 0] = dly_in_l
    dly_hist3d[slot, idx, 1] = dly_in_r
    conv_hist3d[slot, idx, 0] = conv_in_l
    conv_hist3d[slot, idx, 1] = conv_in_r
    conv_hist3d[slot, idx + n_ring, 0] = conv_in_l
    conv_hist3d[slot, idx + n_ring, 1] = conv_in_r
    next_idx = (idx + 1) & mask

    d_slot = (idx - dly_off) & mask
    d_l = dly_hist3d[slot, d_slot, 0]
    d_r = dly_hist3d[slot, d_slot, 1]
    center = idx + n_ring - pairs
    w_l, w_r = _sym_dot_3d(coeffs, conv_hist3d, slot, center + 1, center, pairs)
    return 0.5 * d_l + w_l, 0.5 * d_r + w_r, next_idx


@njit(cache=True)
def _compute_h_noop_ir(
    hb1_pairs: npt.NDArray[np.float64],
    hb1_pairs2: npt.NDArray[np.float64],
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
) -> tuple[float, npt.NDArray[np.float64], float]:
    """Compute exact unclipped 1x impulse response and 1x->4x polyphase L1 bound."""
    up1_h = np.zeros((HB1_UP_N2, 2), dtype=np.float64)
    up2_h = np.zeros((HB2_N2, 2), dtype=np.float64)
    d2_d = np.zeros((HB2_N, 2), dtype=np.float64)
    d2_c = np.zeros((HB2_N2, 2), dtype=np.float64)
    d1_d = np.zeros((HB1_N, 2), dtype=np.float64)
    d1_c = np.zeros((HB1_N2, 2), dtype=np.float64)
    u1i = 0
    u2i = 0
    d2i = 0
    d1i = 0

    ir_len = OVERSAMPLER_4X_DELAY + H_NOOP_WINGS + 2
    ir = np.zeros(ir_len, dtype=np.float64)
    l1_0 = 0.0
    l1_1 = 0.0
    l1_2 = 0.0
    l1_3 = 0.0

    for i in range(ir_len):
        x = 1.0 if i == 0 else 0.0
        p1, u1i = _hb_up_push_only(up1_h, u1i, HB1_UP_N, x, 0.0)
        m0l, m0r, m1l, m1r = _hb_up_eval_at(hb1_pairs2, up1_h, p1, HB1_UP_N, HB1_PAIRS)

        p2a, u2i = _hb_up_push_only(up2_h, u2i, HB2_N, m0l, m0r)
        q0l, q0r, q1l, q1r = _hb_up_eval_at(hb2_pairs2, up2_h, p2a, HB2_N, HB2_PAIRS)
        p2b, u2i = _hb_up_push_only(up2_h, u2i, HB2_N, m1l, m1r)
        q2l, q2r, q3l, q3r = _hb_up_eval_at(hb2_pairs2, up2_h, p2b, HB2_N, HB2_PAIRS)

        l1_0 += abs(q0l)
        l1_1 += abs(q1l)
        l1_2 += abs(q2l)
        l1_3 += abs(q3l)

        d20l, d20r, d2i = _hb_down_process(
            hb2_pairs, d2_d, d2_c, d2i, HB2_N, HB2_PAIRS, 0, q0l, q0r, q1l, q1r
        )
        d21l, d21r, d2i = _hb_down_process(
            hb2_pairs, d2_d, d2_c, d2i, HB2_N, HB2_PAIRS, 0, q2l, q2r, q3l, q3r
        )
        out_l, _, d1i = _hb_down_process(
            hb1_pairs, d1_d, d1_c, d1i, HB1_N, HB1_PAIRS, 1, d20l, d20r, d21l, d21r
        )
        ir[i] = out_l

    h_center = ir[OVERSAMPLER_4X_DELAY]
    wings = np.zeros(H_NOOP_WINGS, dtype=np.float64)
    for k in range(H_NOOP_WINGS):
        wings[k] = ir[OVERSAMPLER_4X_DELAY + 1 + k]
    l1_max = max(max(l1_0, l1_1), max(l1_2, l1_3))
    l1_max = max(l1_max, 2.72)
    return h_center, wings, l1_max * 1.001


@njit(cache=True, error_model="numpy")
def _os2_clip(
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    up_hist: npt.NDArray[np.float64],
    down_dly: npt.NDArray[np.float64],
    down_conv: npt.NDArray[np.float64],
    os2_idx: npt.NDArray[np.int64],
    l: float,
    r: float,
    ceiling: float,
    knee: float,
    do_clip: bool,
) -> tuple[float, float, bool]:
    """2x half-band oversampled clipper (exact 15-sample integer delay)."""
    pos, next_up = _hb_up_push_only(up_hist, int(os2_idx[0]), HB2_N, l, r)
    os2_idx[0] = next_up
    s0l, s0r, s1l, s1r = _hb_up_eval_at(hb2_pairs2, up_hist, pos, HB2_N, HB2_PAIRS)
    clipped = False
    if do_clip:
        peak2 = max(max(abs(s0l), abs(s0r)), max(abs(s1l), abs(s1r)))
        if peak2 > knee:
            hr = ceiling - knee
            inv_hr = 1.0 / (max(1e-06, hr))
            s0l, c0 = soft_clip_sample(s0l, ceiling, knee, inv_hr)
            s0r, c1 = soft_clip_sample(s0r, ceiling, knee, inv_hr)
            s1l, c2 = soft_clip_sample(s1l, ceiling, knee, inv_hr)
            s1r, c3 = soft_clip_sample(s1r, ceiling, knee, inv_hr)
            clipped = c0 or c1 or c2 or c3
    out_l, out_r, next_dn = _hb_down_process(
        hb2_pairs, down_dly, down_conv, int(os2_idx[1]), HB2_N, HB2_PAIRS, 0, s0l, s0r, s1l, s1r
    )
    os2_idx[1] = next_dn
    return out_l, out_r, clipped


@njit(cache=True, error_model="numpy")
def _os4_wakeup_replay(
    slot: int,
    hb1_pairs: npt.NDArray[np.float64],
    hb1_pairs2: npt.NDArray[np.float64],
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    os4_up1_hist: npt.NDArray[np.float64],
    os4_up2_hist: npt.NDArray[np.float64],
    os4_d2_dly: npt.NDArray[np.float64],
    os4_d2_conv: npt.NDArray[np.float64],
    os4_d1_dly: npt.NDArray[np.float64],
    os4_d1_conv: npt.NDArray[np.float64],
    os4_idx: npt.NDArray[np.int64],
) -> None:
    """Replay 63 historical samples on collapsed->active wakeup for 0-ULP state continuity."""
    os4_idx[slot, OS4_COLLAPSED] = 0
    os4_idx[slot, OS4_UNCLIPPED_RUN] = 0
    os4_idx[slot, OS4_QUIET_RUN] = 0
    pos_now = int(os4_idx[slot, OS4_UP1_IDX])
    u2i = int(os4_idx[slot, OS4_UP2_IDX])
    d2i = int(os4_idx[slot, OS4_D2_IDX])
    d1i = int(os4_idx[slot, OS4_D1_IDX])
    up1_h = os4_up1_hist[slot]
    up2_h = os4_up2_hist[slot]
    d2_d = os4_d2_dly[slot]
    d2_c = os4_d2_conv[slot]
    d1_d = os4_d1_dly[slot]
    d1_c = os4_d1_conv[slot]

    for back in range(63, 0, -1):
        p = (pos_now - back) & (HB1_UP_N - 1)
        m0l, m0r, m1l, m1r = _hb_up_eval_at(hb1_pairs2, up1_h, p, HB1_UP_N, HB1_PAIRS)
        p2a, u2i = _hb_up_push_only(up2_h, u2i, HB2_N, m0l, m0r)
        q0l, q0r, q1l, q1r = _hb_up_eval_at(hb2_pairs2, up2_h, p2a, HB2_N, HB2_PAIRS)
        p2b, u2i = _hb_up_push_only(up2_h, u2i, HB2_N, m1l, m1r)
        q2l, q2r, q3l, q3r = _hb_up_eval_at(hb2_pairs2, up2_h, p2b, HB2_N, HB2_PAIRS)
        d20l, d20r, d2i = _hb_down_process(
            hb2_pairs, d2_d, d2_c, d2i, HB2_N, HB2_PAIRS, 0, q0l, q0r, q1l, q1r
        )
        d21l, d21r, d2i = _hb_down_process(
            hb2_pairs, d2_d, d2_c, d2i, HB2_N, HB2_PAIRS, 0, q2l, q2r, q3l, q3r
        )
        _, _, d1i = _hb_down_process(
            hb1_pairs, d1_d, d1_c, d1i, HB1_N, HB1_PAIRS, 1, d20l, d20r, d21l, d21r
        )

    os4_idx[slot, OS4_UP2_IDX] = u2i
    os4_idx[slot, OS4_D2_IDX] = d2i
    os4_idx[slot, OS4_D1_IDX] = d1i


@njit(cache=True, error_model="numpy")
def _os4_clip(
    slot: int,
    hb1_pairs: npt.NDArray[np.float64],
    hb1_pairs2: npt.NDArray[np.float64],
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    h_noop_wings: npt.NDArray[np.float64],
    h_noop_center: float,
    up4_l1_bound: float,
    os4_up1_hist: npt.NDArray[np.float64],
    os4_up2_hist: npt.NDArray[np.float64],
    os4_d2_dly: npt.NDArray[np.float64],
    os4_d2_conv: npt.NDArray[np.float64],
    os4_d1_dly: npt.NDArray[np.float64],
    os4_d1_conv: npt.NDArray[np.float64],
    os4_idx: npt.NDArray[np.int64],
    os4_win: npt.NDArray[np.float64],
    l: float,
    r: float,
    ceiling: float,
    knee: float,
    do_clip: bool,
) -> tuple[float, float, bool]:
    """4x half-band oversampled clipper with exact collapsed ``h_noop`` fast path (zero slicing)."""
    in_peak = abs(l)
    ar = abs(r)
    in_peak = max(in_peak, ar)

    wc = int(os4_idx[slot, OS4_WIN_COUNT])
    if wc == 64:
        os4_win[slot, 1] = os4_win[slot, 0]
        os4_win[slot, 0] = in_peak
        os4_idx[slot, OS4_WIN_COUNT] = 1
    else:
        os4_win[slot, 0] = max(os4_win[slot, 0], in_peak)
        os4_idx[slot, OS4_WIN_COUNT] = wc + 1

    recent_peak = os4_win[slot, 0]
    recent_peak = max(recent_peak, os4_win[slot, 1])
    below_knee_bound = (recent_peak * up4_l1_bound) < knee

    if os4_idx[slot, OS4_COLLAPSED] != 0:
        if (not do_clip) or below_knee_bound:
            pos, next_u1 = _hb_up_push_3d(
                os4_up1_hist, slot, int(os4_idx[slot, OS4_UP1_IDX]), HB1_UP_N, l, r
            )
            os4_idx[slot, OS4_UP1_IDX] = next_u1
            c = pos + HB1_UP_N - OVERSAMPLER_4X_DELAY
            wl, wr = _sym_dot_3d(h_noop_wings, os4_up1_hist, slot, c + 1, c - 1, H_NOOP_WINGS)
            return (
                h_noop_center * os4_up1_hist[slot, c, 0] + wl,
                h_noop_center * os4_up1_hist[slot, c, 1] + wr,
                False,
            )
        _os4_wakeup_replay(
            slot,
            hb1_pairs,
            hb1_pairs2,
            hb2_pairs,
            hb2_pairs2,
            os4_up1_hist,
            os4_up2_hist,
            os4_d2_dly,
            os4_d2_conv,
            os4_d1_dly,
            os4_d1_conv,
            os4_idx,
        )

    pos1, next_u1 = _hb_up_push_3d(
        os4_up1_hist, slot, int(os4_idx[slot, OS4_UP1_IDX]), HB1_UP_N, l, r
    )
    os4_idx[slot, OS4_UP1_IDX] = next_u1
    m0l, m0r, m1l, m1r = _hb_up_eval_3d(hb1_pairs2, os4_up1_hist, slot, pos1, HB1_UP_N, HB1_PAIRS)

    u2i = int(os4_idx[slot, OS4_UP2_IDX])
    p2a, u2i = _hb_up_push_3d(os4_up2_hist, slot, u2i, HB2_N, m0l, m0r)
    q0l, q0r, q1l, q1r = _hb_up_eval_3d(hb2_pairs2, os4_up2_hist, slot, p2a, HB2_N, HB2_PAIRS)
    p2b, u2i = _hb_up_push_3d(os4_up2_hist, slot, u2i, HB2_N, m1l, m1r)
    q2l, q2r, q3l, q3r = _hb_up_eval_3d(hb2_pairs2, os4_up2_hist, slot, p2b, HB2_N, HB2_PAIRS)
    os4_idx[slot, OS4_UP2_IDX] = u2i

    clipped = False
    if do_clip:
        p0 = max(abs(q0l), abs(q0r))
        p1 = max(abs(q1l), abs(q1r))
        p2 = max(abs(q2l), abs(q2r))
        p3 = max(abs(q3l), abs(q3r))
        peak4 = max(max(p0, p1), max(p2, p3))
        if peak4 > knee:
            hr = ceiling - knee
            inv_hr = 1.0 / (max(1e-06, hr))
            q0l, c0 = soft_clip_sample(q0l, ceiling, knee, inv_hr)
            q0r, c1 = soft_clip_sample(q0r, ceiling, knee, inv_hr)
            q1l, c2 = soft_clip_sample(q1l, ceiling, knee, inv_hr)
            q1r, c3 = soft_clip_sample(q1r, ceiling, knee, inv_hr)
            q2l, c4 = soft_clip_sample(q2l, ceiling, knee, inv_hr)
            q2r, c5 = soft_clip_sample(q2r, ceiling, knee, inv_hr)
            q3l, c6 = soft_clip_sample(q3l, ceiling, knee, inv_hr)
            q3r, c7 = soft_clip_sample(q3r, ceiling, knee, inv_hr)
            clipped = c0 or c1 or c2 or c3 or c4 or c5 or c6 or c7

    d2i = int(os4_idx[slot, OS4_D2_IDX])
    d20l, d20r, d2i = _hb_down_3d(
        hb2_pairs, os4_d2_dly, os4_d2_conv, slot, d2i, HB2_N, HB2_PAIRS, 0, q0l, q0r, q1l, q1r
    )
    d21l, d21r, d2i = _hb_down_3d(
        hb2_pairs, os4_d2_dly, os4_d2_conv, slot, d2i, HB2_N, HB2_PAIRS, 0, q2l, q2r, q3l, q3r
    )
    os4_idx[slot, OS4_D2_IDX] = d2i

    out_l, out_r, d1i = _hb_down_3d(
        hb1_pairs,
        os4_d1_dly,
        os4_d1_conv,
        slot,
        int(os4_idx[slot, OS4_D1_IDX]),
        HB1_N,
        HB1_PAIRS,
        1,
        d20l,
        d20r,
        d21l,
        d21r,
    )
    os4_idx[slot, OS4_D1_IDX] = d1i

    if clipped:
        os4_idx[slot, OS4_UNCLIPPED_RUN] = 0
        os4_idx[slot, OS4_QUIET_RUN] = 0
    else:
        ur = int(os4_idx[slot, OS4_UNCLIPPED_RUN]) + 1
        os4_idx[slot, OS4_UNCLIPPED_RUN] = ur
        if below_knee_bound:
            qr = int(os4_idx[slot, OS4_QUIET_RUN]) + 1
            os4_idx[slot, OS4_QUIET_RUN] = qr
        else:
            qr = 0
            os4_idx[slot, OS4_QUIET_RUN] = 0
        if ((not do_clip) and ur >= 64) or (do_clip and ur >= 256 and qr >= 256):
            os4_idx[slot, OS4_COLLAPSED] = 1

    return out_l, out_r, clipped


@njit(cache=True, inline="always", error_model="numpy")
def _lim_is_unity(
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    slot: int,
) -> bool:
    return (
        fstate[slot, LF_REL_FAST] == 1.0
        and fstate[slot, LF_REL_SLOW] == 1.0
        and istate[slot, LI_B1_NON_UNITY] == 0
        and istate[slot, LI_B2_NON_UNITY] == 0
    )


@njit(cache=True, inline="always", error_model="numpy")
def _lim_push_window_peak(
    lim_front: npt.NDArray[np.float64],
    lim_back: npt.NDArray[np.float64],
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    slot: int,
    pk: float,
) -> float:
    """O(1)-amortized two-stack sliding-window maximum."""
    blen = int(istate[slot, LI_BACK_LEN])
    lim_back[slot, blen] = pk
    istate[slot, LI_BACK_LEN] = blen + 1
    bmax = fstate[slot, LF_BACK_MAX]
    if pk > bmax:
        bmax = pk
        fstate[slot, LF_BACK_MAX] = bmax

    flen = int(istate[slot, LI_FRONT_LEN]) - 1
    if flen == 0:
        w = int(istate[slot, LI_PEAK_WIN_LEN])
        m = 0.0
        for i in range(w):
            v = lim_back[slot, w - 1 - i]
            m = max(m, v)
            lim_front[slot, i] = m
        istate[slot, LI_FRONT_LEN] = w
        istate[slot, LI_BACK_LEN] = 0
        fstate[slot, LF_BACK_MAX] = 0.0
        return m

    istate[slot, LI_FRONT_LEN] = flen
    fmax = lim_front[slot, flen - 1]
    return max(bmax, fmax)


@njit(cache=True, error_model="numpy")
def _lim_rebuild_from_delay(
    lim_delay: npt.NDArray[np.float64],
    lim_front: npt.NDArray[np.float64],
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    slot: int,
) -> None:
    d = int(istate[slot, LI_DELAY_LEN])
    w = int(istate[slot, LI_WRITE_IDX])
    idx = (d - 1) if w == 0 else (w - 1)
    m = 0.0
    for i in range(d):
        pk = max(abs(lim_delay[slot, idx, 0]), abs(lim_delay[slot, idx, 1]))
        m = max(m, pk)
        lim_front[slot, i] = m
        idx = (d - 1) if idx == 0 else (idx - 1)
    lim_front[slot, d] = m
    istate[slot, LI_FRONT_LEN] = int(istate[slot, LI_PEAK_WIN_LEN])
    istate[slot, LI_BACK_LEN] = 0
    fstate[slot, LF_BACK_MAX] = 0.0
    istate[slot, LI_WINDOW_STALE] = 0


@njit(cache=True, error_model="numpy")
def _lim_rebuild_from_meta(
    meta_delay: npt.NDArray[np.float64],
    meta_idx: int,
    lim_front: npt.NDArray[np.float64],
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    slot: int,
) -> None:
    d = int(istate[slot, LI_DELAY_LEN])
    idx = (d - 1) if meta_idx == 0 else (meta_idx - 1)
    m = 0.0
    for i in range(d):
        v = meta_delay[idx, 0]
        m = max(m, v)
        lim_front[slot, i] = m
        idx = (d - 1) if idx == 0 else (idx - 1)
    lim_front[slot, d] = m
    istate[slot, LI_FRONT_LEN] = int(istate[slot, LI_PEAK_WIN_LEN])
    istate[slot, LI_BACK_LEN] = 0
    fstate[slot, LF_BACK_MAX] = 0.0
    istate[slot, LI_WINDOW_STALE] = 0


@njit(cache=True, error_model="numpy")
def _replay_split_clippers(
    hb1_pairs: npt.NDArray[np.float64],
    hb1_pairs2: npt.NDArray[np.float64],
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    h_noop_wings: npt.NDArray[np.float64],
    h_noop_center: float,
    up4_l1_bound: float,
    dly_buf: npt.NDArray[np.float64],
    dly_meta: npt.NDArray[np.int64],
    os2_up_hist: npt.NDArray[np.float64],
    os2_down_dly: npt.NDArray[np.float64],
    os2_down_conv: npt.NDArray[np.float64],
    os2_idx: npt.NDArray[np.int64],
    os4_up1_hist: npt.NDArray[np.float64],
    os4_up2_hist: npt.NDArray[np.float64],
    os4_d2_dly: npt.NDArray[np.float64],
    os4_d2_conv: npt.NDArray[np.float64],
    os4_d1_dly: npt.NDArray[np.float64],
    os4_d1_conv: npt.NDArray[np.float64],
    os4_idx: npt.NDArray[np.int64],
    os4_win: npt.NDArray[np.float64],
) -> None:
    """Replay historical dry delay buffers into clip_lm_2x and clip_hm_4x on clip_enabled OFF->ON."""
    os2_up_hist[:, :] = 0.0
    os2_down_dly[:, :] = 0.0
    os2_down_conv[:, :] = 0.0
    os2_idx[0] = 0
    os2_idx[1] = 0
    lm_idx = int(dly_meta[0, 1])
    for back in range(32, 0, -1):
        r = (lm_idx - back) & ALIGN_DELAY_MASK
        _os2_clip(
            hb2_pairs,
            hb2_pairs2,
            os2_up_hist,
            os2_down_dly,
            os2_down_conv,
            os2_idx,
            dly_buf[0, r, 0],
            dly_buf[0, r, 1],
            1.0e6,
            1.0e6,
            False,
        )

    os4_up1_hist[0, :, :] = 0.0
    os4_up2_hist[0, :, :] = 0.0
    os4_d2_dly[0, :, :] = 0.0
    os4_d2_conv[0, :, :] = 0.0
    os4_d1_dly[0, :, :] = 0.0
    os4_d1_conv[0, :, :] = 0.0
    for j in range(8):
        os4_idx[0, j] = 0
    os4_win[0, 0] = 0.0
    os4_win[0, 1] = 0.0
    hm_idx = int(dly_meta[1, 1])
    for back in range(112, 0, -1):
        r = (hm_idx - back) & ALIGN_DELAY_MASK
        _os4_clip(
            0,
            hb1_pairs,
            hb1_pairs2,
            hb2_pairs,
            hb2_pairs2,
            h_noop_wings,
            h_noop_center,
            up4_l1_bound,
            os4_up1_hist,
            os4_up2_hist,
            os4_d2_dly,
            os4_d2_conv,
            os4_d1_dly,
            os4_d1_conv,
            os4_idx,
            os4_win,
            dly_buf[1, r, 0],
            dly_buf[1, r, 1],
            1.0e6,
            1.0e6,
            False,
        )


@njit(cache=True, error_model="numpy")
def compute_final_controls(
    fs: float,
    limiter_enabled: bool,
    final_drive_db: float,
    ceiling_lin: float,
    clipper_softness: float,
    speed_norm: float,
    clip_vs_limit_norm: float,
    bass_clip_norm: float,
    out_ctrl: npt.NDArray[np.float64],
) -> None:
    """Populate precomputed ``FinalStageControls`` float64[30] array (exact limiter.rs parity)."""
    balance = _clamp(clip_vs_limit_norm, 0.0, 1.0) if limiter_enabled else 0.0
    clip_enabled = limiter_enabled and balance > 0.005
    drive_lin = (10.0 ** (final_drive_db / 20.0)) if limiter_enabled else 1.0

    clip_offset_db = ((1.0 - balance) ** 1.3) * 5.0
    clip_offset_lin = 10.0 ** (clip_offset_db / 20.0)
    clip_knee_ratio = 0.92 - 0.26 * _clamp(clipper_softness, 0.0, 1.0)

    bc_norm = _clamp(bass_clip_norm, 0.0, 1.0) if limiter_enabled else 0.0
    bass_clip_knee_ratio = 0.94 - 0.34 * bc_norm

    speed_scale = 1.4 - 0.75 * speed_norm
    neg_inv = -1.0 / (fs * speed_scale)
    rel_l_fast = math.exp(neg_inv * (1.0 / 0.115))
    rel_l_slow = math.exp(neg_inv * (1.0 / 0.280))
    rel_lm_fast = math.exp(neg_inv * (1.0 / 0.048))
    rel_lm_slow = math.exp(neg_inv * (1.0 / 0.180))
    rel_hm_fast = math.exp(neg_inv * (1.0 / 0.032))
    rel_hm_slow = math.exp(neg_inv * (1.0 / 0.145))
    rel_h_fast = math.exp(neg_inv * (1.0 / 0.024))
    rel_h_slow = rel_l_fast
    rel_final_fast = math.exp(neg_inv * (1.0 / 0.095))
    rel_final_slow = math.exp(neg_inv * (1.0 / 0.220))
    rel_final_fast_wide = rel_h_fast
    rel_final_slow_wide = math.exp(neg_inv * (1.0 / 0.075))

    eff_sparse = ceiling_lin * 0.955
    idle_floor = eff_sparse * 0.08
    active_thresh = eff_sparse * 0.035
    active_thresh_half = active_thresh * 0.5
    inv_active_thresh = (1.0 / active_thresh) if active_thresh > 0.0 else 0.0
    cap_h = eff_sparse * 0.68
    broad_ceil = ceiling_lin * (0.96 + 0.54 * balance)
    safe_ceiling = ceiling_lin * 0.978
    gov_ratio = 0.56 - 0.10 * balance
    upper_clip_scale = clip_offset_lin * 1.15

    out_ctrl[FC_LIMITER_ENABLED] = 1.0 if limiter_enabled else 0.0
    out_ctrl[FC_DRIVE_LIN] = drive_lin
    out_ctrl[FC_CEILING_LIN] = ceiling_lin
    out_ctrl[FC_CLIP_ENABLED] = 1.0 if clip_enabled else 0.0
    out_ctrl[FC_CLIP_BALANCE] = balance
    out_ctrl[FC_CLIP_OFFSET_LIN] = clip_offset_lin
    out_ctrl[FC_CLIP_KNEE_RATIO] = clip_knee_ratio
    out_ctrl[FC_BASS_CLIP_NORM] = bc_norm
    out_ctrl[FC_BASS_CLIP_KNEE_RATIO] = bass_clip_knee_ratio
    out_ctrl[FC_REL_L_FAST] = rel_l_fast
    out_ctrl[FC_REL_L_SLOW] = rel_l_slow
    out_ctrl[FC_REL_LM_FAST] = rel_lm_fast
    out_ctrl[FC_REL_LM_SLOW] = rel_lm_slow
    out_ctrl[FC_REL_HM_FAST] = rel_hm_fast
    out_ctrl[FC_REL_HM_SLOW] = rel_hm_slow
    out_ctrl[FC_REL_H_FAST] = rel_h_fast
    out_ctrl[FC_REL_H_SLOW] = rel_h_slow
    out_ctrl[FC_REL_FINAL_FAST] = rel_final_fast
    out_ctrl[FC_REL_FINAL_SLOW] = rel_final_slow
    out_ctrl[FC_REL_FINAL_FAST_WIDE] = rel_final_fast_wide
    out_ctrl[FC_REL_FINAL_SLOW_WIDE] = rel_final_slow_wide
    out_ctrl[FC_EFF_SPARSE] = eff_sparse
    out_ctrl[FC_IDLE_FLOOR] = idle_floor
    out_ctrl[FC_ACTIVE_THRESH_HALF] = active_thresh_half
    out_ctrl[FC_INV_ACTIVE_THRESH] = inv_active_thresh
    out_ctrl[FC_CAP_H] = cap_h
    out_ctrl[FC_BROAD_CEIL] = broad_ceil
    out_ctrl[FC_SAFE_CEILING] = safe_ceiling
    out_ctrl[FC_GOV_RATIO] = gov_ratio
    out_ctrl[FC_UPPER_CLIP_SCALE] = upper_clip_scale


@njit(cache=True, error_model="numpy")
def final_stage_update_treble_trim(
    fs: float,
    treble_db: float,
    f_scalars: npt.NDArray[np.float64],
    f_biquads: npt.NDArray[np.float64],
) -> None:
    """Update post-clipper 6.5 kHz treble trim shelf coefficients live."""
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
            f_biquads[16, 0] = 0.0
            f_biquads[16, 1] = 0.0
            f_biquads[16, 2] = 0.0
            f_biquads[16, 3] = 0.0
        else:
            b0, b1, b2, a1, a2 = biquad_high_shelf(fs, 6500.0, 0.75, target)
            f_scalars[FS_TREBLE_B0] = b0
            f_scalars[FS_TREBLE_B1] = b1
            f_scalars[FS_TREBLE_B2] = b2
            f_scalars[FS_TREBLE_A1] = a1
            f_scalars[FS_TREBLE_A2] = a2


@njit(cache=True, error_model="numpy")
def final_stage_flush_denormals(
    f_scalars: npt.NDArray[np.float64],
    f_biquads: npt.NDArray[np.float64],
    lim_fstate: npt.NDArray[np.float64],
) -> None:
    """Flush subnormals in final peak stage filters, power trackers, and release envelopes."""
    flush_state_array(f_biquads)
    for idx in (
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
        f_scalars[idx] = flush_denormal(f_scalars[idx])
    for slot in range(5):
        lim_fstate[slot, LF_REL_FAST] = flush_denormal(lim_fstate[slot, LF_REL_FAST])
        lim_fstate[slot, LF_REL_SLOW] = flush_denormal(lim_fstate[slot, LF_REL_SLOW])


# ============================================================================
# L1-Cached Block-Pipelined Stages 10 & 11 (Zero Per-Sample NRT Refcount Overhead)
# ============================================================================


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _final_front_block(
    in_buf: npt.NDArray[np.float64],
    n: int,
    ctrl: npt.NDArray[np.float64],
    f_scalars: npt.NDArray[np.float64],
    f_biquads: npt.NDArray[np.float64],
    c4_lo: npt.NDArray[np.float64],
    c4_mid: npt.NDArray[np.float64],
    c4_hi: npt.NDArray[np.float64],
    dly_buf: npt.NDArray[np.float64],
    dly_meta: npt.NDArray[np.int64],
    lim_istate: npt.NDArray[np.int64],
    lim_fstate: npt.NDArray[np.float64],
    blk_s: npt.NDArray[np.float64],
    blk_f: npt.NDArray[np.float64],
    blk_flags: npt.NDArray[np.int64],
) -> None:
    """Stages 10.1-10.5 + Band L delay + LM/HM/H governors over a <=64-sample block."""
    lim_enabled = ctrl[FC_LIMITER_ENABLED] != 0.0
    clip_enabled = ctrl[FC_CLIP_ENABLED] != 0.0
    drive_tgt = ctrl[FC_DRIVE_LIN]
    bc_tgt = ctrl[FC_BASS_CLIP_NORM]
    bc_knee_ratio = ctrl[FC_BASS_CLIP_KNEE_RATIO]
    eff_sparse = ctrl[FC_EFF_SPARSE]
    idle_floor = ctrl[FC_IDLE_FLOOR]
    active_thresh_half = ctrl[FC_ACTIVE_THRESH_HALF]
    inv_active_thresh = ctrl[FC_INV_ACTIVE_THRESH]
    cap_h = ctrl[FC_CAP_H]
    broad_ceil = ctrl[FC_BROAD_CEIL]
    safe_ceiling = ctrl[FC_SAFE_CEILING]
    gov_ratio = ctrl[FC_GOV_RATIO]
    clip_balance = ctrl[FC_CLIP_BALANCE]
    clip_offset_lin = ctrl[FC_CLIP_OFFSET_LIN]
    clip_knee_ratio = ctrl[FC_CLIP_KNEE_RATIO]
    upper_clip_scale = ctrl[FC_UPPER_CLIP_SCALE]

    sc = f_scalars[FS_SLEW_FAST_C]
    one_m_sc = 1.0 - sc
    sm_drive = f_scalars[FS_SMOOTH_DRIVE]
    sm_bc = f_scalars[FS_SMOOTH_BASS_CLIP]
    sm_gov_lm = f_scalars[FS_SMOOTH_GOV_LM]
    sm_gov_hm = f_scalars[FS_SMOOTH_GOV_HM]
    sm_gov_h = f_scalars[FS_SMOOTH_GOV_H]

    env_c = f_scalars[FS_ENV_C]
    one_m_env = 1.0 - env_c
    pwr_l1 = f_scalars[FS_PWR_L1]
    pwr_l2 = f_scalars[FS_PWR_L2]
    pwr_lm1 = f_scalars[FS_PWR_LM1]
    pwr_lm2 = f_scalars[FS_PWR_LM2]
    pwr_hm1 = f_scalars[FS_PWR_HM1]
    pwr_hm2 = f_scalars[FS_PWR_HM2]
    pwr_h1 = f_scalars[FS_PWR_H1]
    pwr_h2 = f_scalars[FS_PWR_H2]

    lo0, lo1, lo2 = c4_lo[0], c4_lo[1], c4_lo[2]
    md0, md1, md2 = c4_mid[0], c4_mid[1], c4_mid[2]
    hi0, hi1, hi2 = c4_hi[0], c4_hi[1], c4_hi[2]

    blp0 = f_scalars[FS_BASS_LP_B0]
    blp1 = f_scalars[FS_BASS_LP_A1]
    blp2 = f_scalars[FS_BASS_LP_A2]
    ap_b0 = f_scalars[FS_AP480_B0]
    ap_b1 = f_scalars[FS_AP480_B1]
    ap_b2 = f_scalars[FS_AP480_B2]
    ap_a1 = f_scalars[FS_AP480_A1]
    ap_a2 = f_scalars[FS_AP480_A2]

    lim4_not_unity = not _lim_is_unity(lim_istate, lim_fstate, 4)
    d0_d1 = int(dly_meta[0, 0])
    d0_w = int(dly_meta[0, 1])
    d1_d1 = int(dly_meta[1, 0])
    d1_w = int(dly_meta[1, 1])
    d2_d1 = int(dly_meta[2, 0])
    d2_w = int(dly_meta[2, 1])
    lm_d2 = OVERSAMPLER_2X_DELAY + LM_FIR_HALF
    hm_d2 = OVERSAMPLER_4X_DELAY + HM_FIR_HALF

    for i in range(n):
        sm_drive = sc * sm_drive + one_m_sc * drive_tgt
        sm_bc = sc * sm_bc + one_m_sc * bc_tgt
        dl = in_buf[i, 0] * sm_drive
        dr = in_buf[i, 1] * sm_drive

        # 4-band LR4 split (200 / 900 / 2800 Hz)
        lhl, lhr, hhl, hhr = tick_lr4_split(f_biquads, 0, dl, dr, md0, md1, md2)
        lal, lar = tick_ap2(f_biquads, 3, lhl, lhr, hi1, hi2)
        hal, har = tick_ap2(f_biquads, 4, hhl, hhr, lo1, lo2)
        bl_l, bl_r, blm_l, blm_r = tick_lr4_split(f_biquads, 5, lal, lar, lo0, lo1, lo2)
        bhm_l, bhm_r, bh_l, bh_r = tick_lr4_split(f_biquads, 8, hal, har, hi0, hi1, hi2)

        # Double-smoothed max-channel RMS per band
        pl = max(bl_l * bl_l, bl_r * bl_r)
        plm = max(blm_l * blm_l, blm_r * blm_r)
        phm = max(bhm_l * bhm_l, bhm_r * bhm_r)
        ph = max(bh_l * bh_l, bh_r * bh_r)

        pwr_l1 = env_c * pwr_l1 + one_m_env * pl
        pwr_l2 = env_c * pwr_l2 + one_m_env * pwr_l1
        pwr_lm1 = env_c * pwr_lm1 + one_m_env * plm
        pwr_lm2 = env_c * pwr_lm2 + one_m_env * pwr_lm1
        pwr_hm1 = env_c * pwr_hm1 + one_m_env * phm
        pwr_hm2 = env_c * pwr_hm2 + one_m_env * pwr_hm1
        pwr_h1 = env_c * pwr_h1 + one_m_env * ph
        pwr_h2 = env_c * pwr_h2 + one_m_env * pwr_h1

        if lim_enabled or clip_enabled or sm_bc > 1e-4 or lim4_not_unity:
            r_l = math.sqrt(pwr_l2)
            r_lm = math.sqrt(pwr_lm2)
            r_hm = math.sqrt(pwr_hm2)
            r_h = math.sqrt(pwr_h2)
            pk_l = r_l * _SQRT_2
            pk_lm = r_lm * _SQRT_2
            pk_hm = r_hm * _SQRT_2
            pk_h = r_h * _SQRT_2

            gmean = math.sqrt(math.sqrt(r_l * r_lm * r_hm * r_h))
            qmean = math.sqrt(0.25 * (pwr_l2 + pwr_lm2 + pwr_hm2 + pwr_h2))
            qmean = max(qmean, 1e-9)
            spread = _clamp((gmean / qmean - 0.52) * (1.0 / 0.34), 0.0, 1.0)

            ramp_h = _clamp((pk_h - active_thresh_half) * inv_active_thresh, 0.0, 1.0)
            res_h = min(pk_h * ramp_h, cap_h)
            prio_h = _clamp(max(cap_h, eff_sparse - (pk_l + pk_lm + pk_hm)), idle_floor, eff_sparse)

            rem1 = max(eff_sparse - res_h, idle_floor)
            cap_hm = max(rem1 * 0.62, idle_floor)
            ramp_hm = _clamp((pk_hm - active_thresh_half) * inv_active_thresh, 0.0, 1.0)
            res_hm = min(pk_hm * ramp_hm, cap_hm)
            prio_hm = _clamp(max(cap_hm, rem1 - (pk_l + pk_lm)), idle_floor, rem1)

            rem2 = max(rem1 - res_hm, idle_floor)
            sum_low = max(pk_l + pk_lm, 1e-9)
            rem2_over_sum = rem2 / sum_low
            prop_l = pk_l * rem2_over_sum
            prop_lm = pk_lm * rem2_over_sum
            prio_l = _clamp(max(rem2 - pk_lm, prop_l), idle_floor, rem2)
            prio_lm = _clamp(max(rem2 - pk_l, prop_lm), idle_floor, rem2)

            one_m_spread = 1.0 - spread
            budget_l = prio_l * one_m_spread + max(broad_ceil, prio_l) * spread
            budget_lm = prio_lm * one_m_spread + max(broad_ceil, prio_lm) * spread
            budget_hm = prio_hm * one_m_spread + max(broad_ceil, prio_hm) * spread
            budget_h = prio_h * one_m_spread + max(broad_ceil, prio_h) * spread
        else:
            r_lm = 0.0
            r_hm = 0.0
            r_h = 0.0
            spread = 0.0
            budget_l = 1.0e6
            budget_lm = 1.0e6
            budget_hm = 1.0e6
            budget_h = 1.0e6

        # Bass clipper + 480 Hz LPF / matched AP2
        clipped_b = 0
        pre_l = bl_l
        pre_r = bl_r
        if sm_bc > 1e-4:
            b_ceil = max(budget_l * (1.06 - 0.12 * sm_bc), 1e-4)
            b_knee = b_ceil * bc_knee_ratio
            if max(abs(bl_l), abs(bl_r)) > b_knee:
                b_inv_hr = 1.0 / max(b_ceil - b_knee, 1e-6)
                cl_l, c1 = soft_clip_sample(bl_l, b_ceil, b_knee, b_inv_hr)
                cl_r, c2 = soft_clip_sample(bl_r, b_ceil, b_knee, b_inv_hr)
                if c1 or c2:
                    clipped_b = 1
                one_m_bc = 1.0 - sm_bc
                pre_l = bl_l * one_m_bc + cl_l * sm_bc
                pre_r = bl_r * one_m_bc + cl_r * sm_bc

        bl_l, bl_r = tick_lr4_lowpass(f_biquads, 11, pre_l, pre_r, blp0, blp1, blp2)
        blm_l, blm_r = tick_biquad(f_biquads, 13, blm_l, blm_r, ap_b0, ap_b1, ap_b2, ap_a1, ap_a2)
        bhm_l, bhm_r = tick_biquad(f_biquads, 14, bhm_l, bhm_r, ap_b0, ap_b1, ap_b2, ap_a1, ap_a2)
        bh_l, bh_r = tick_biquad(f_biquads, 15, bh_l, bh_r, ap_b0, ap_b1, ap_b2, ap_a1, ap_a2)

        # Band L 70-sample delay (slot 2)
        dly_buf[2, d2_w, 0] = bl_l
        dly_buf[2, d2_w, 1] = bl_r
        r2 = (d2_w - d2_d1) & ALIGN_DELAY_MASK
        d2_w = (d2_w + 1) & ALIGN_DELAY_MASK
        blk_s[BS_BL, i, 0] = dly_buf[2, r2, 0]
        blk_s[BS_BL, i, 1] = dly_buf[2, r2, 1]

        # Governors + dual-tap delays for Band LM & HM + Band H governor
        if clip_enabled:
            cap_lm = budget_lm * gov_ratio
            g_lm = (cap_lm / r_lm) if r_lm > cap_lm else 1.0
            raw_gov_lm = 1.0 - clip_balance * (1.0 - g_lm)
            lm_ceil = max(budget_lm * clip_offset_lin, 1e-4)
            lm_knee = lm_ceil * clip_knee_ratio

            cap_hm2 = budget_hm * gov_ratio
            g_hm = (cap_hm2 / r_hm) if r_hm > cap_hm2 else 1.0
            raw_gov_hm = 1.0 - clip_balance * (1.0 - g_hm)
            hm_ceil = max(budget_hm * upper_clip_scale, 1e-4)
            hm_knee = hm_ceil * clip_knee_ratio

            cap_h2 = budget_h * gov_ratio
            g_h = (cap_h2 / r_h) if r_h > cap_h2 else 1.0
            raw_gov_h = 1.0 - clip_balance * (1.0 - g_h)
            h_ceil = max(budget_h * upper_clip_scale, 1e-4)
            h_knee = h_ceil * clip_knee_ratio
        else:
            raw_gov_lm = 1.0
            raw_gov_hm = 1.0
            raw_gov_h = 1.0
            lm_ceil = 1.0e6
            lm_knee = 1.0e6
            hm_ceil = 1.0e6
            hm_knee = 1.0e6
            h_ceil = 1.0e6
            h_knee = 1.0e6

        sm_gov_lm = sc * sm_gov_lm + one_m_sc * raw_gov_lm
        sm_gov_hm = sc * sm_gov_hm + one_m_sc * raw_gov_hm
        sm_gov_h = sc * sm_gov_h + one_m_sc * raw_gov_h

        lm_in_l = blm_l * sm_gov_lm
        lm_in_r = blm_r * sm_gov_lm
        dly_buf[0, d0_w, 0] = lm_in_l
        dly_buf[0, d0_w, 1] = lm_in_r
        r0a = (d0_w - d0_d1) & ALIGN_DELAY_MASK
        r0b = (d0_w - lm_d2) & ALIGN_DELAY_MASK
        d0_w = (d0_w + 1) & ALIGN_DELAY_MASK
        blk_s[BS_BLM, i, 0] = lm_in_l
        blk_s[BS_BLM, i, 1] = lm_in_r
        blk_s[BS_LM_DRY15, i, 0] = dly_buf[0, r0a, 0]
        blk_s[BS_LM_DRY15, i, 1] = dly_buf[0, r0a, 1]
        blk_s[BS_LM_DRY54, i, 0] = dly_buf[0, r0b, 0]
        blk_s[BS_LM_DRY54, i, 1] = dly_buf[0, r0b, 1]

        hm_in_l = bhm_l * sm_gov_hm
        hm_in_r = bhm_r * sm_gov_hm
        dly_buf[1, d1_w, 0] = hm_in_l
        dly_buf[1, d1_w, 1] = hm_in_r
        r1a = (d1_w - d1_d1) & ALIGN_DELAY_MASK
        r1b = (d1_w - hm_d2) & ALIGN_DELAY_MASK
        d1_w = (d1_w + 1) & ALIGN_DELAY_MASK
        blk_s[BS_BHM, i, 0] = hm_in_l
        blk_s[BS_BHM, i, 1] = hm_in_r
        blk_s[BS_HM_DRY55, i, 0] = dly_buf[1, r1a, 0]
        blk_s[BS_HM_DRY55, i, 1] = dly_buf[1, r1a, 1]
        blk_s[BS_HM_DRY70, i, 0] = dly_buf[1, r1b, 0]
        blk_s[BS_HM_DRY70, i, 1] = dly_buf[1, r1b, 1]

        blk_s[BS_BH, i, 0] = bh_l * sm_gov_h
        blk_s[BS_BH, i, 1] = bh_r * sm_gov_h

        blk_f[i, BF_BUD_L] = budget_l
        blk_f[i, BF_BUD_LM] = budget_lm
        blk_f[i, BF_BUD_HM] = budget_hm
        blk_f[i, BF_BUD_H] = budget_h
        blk_f[i, BF_SPREAD] = spread
        blk_f[i, BF_LM_CEIL] = lm_ceil
        blk_f[i, BF_LM_KNEE] = lm_knee
        blk_f[i, BF_HM_CEIL] = hm_ceil
        blk_f[i, BF_HM_KNEE] = hm_knee
        blk_f[i, BF_H_CEIL] = h_ceil
        blk_f[i, BF_H_KNEE] = h_knee
        if clip_enabled and spread > 0.02:
            x = 1.0 - spread * clip_balance
            pc = safe_ceiling * (1.0 + x * math.sqrt(x) * 0.70)
            blk_f[i, BF_POST_CEIL] = pc
            blk_f[i, BF_POST_KNEE] = pc * clip_knee_ratio
            blk_flags[i, 1] = 1
        else:
            blk_f[i, BF_POST_CEIL] = 1.0e6
            blk_f[i, BF_POST_KNEE] = 1.0e6
            blk_flags[i, 1] = 0
        blk_f[i, BF_GOV_MIN] = min(min(sm_gov_lm, sm_gov_hm), sm_gov_h)
        blk_f[i, BF_BAND_GR_MIN] = 1.0
        blk_flags[i, 0] = clipped_b

    f_scalars[FS_SMOOTH_DRIVE] = sm_drive
    f_scalars[FS_SMOOTH_BASS_CLIP] = sm_bc
    f_scalars[FS_SMOOTH_GOV_LM] = sm_gov_lm
    f_scalars[FS_SMOOTH_GOV_HM] = sm_gov_hm
    f_scalars[FS_SMOOTH_GOV_H] = sm_gov_h
    f_scalars[FS_PWR_L1] = pwr_l1
    f_scalars[FS_PWR_L2] = pwr_l2
    f_scalars[FS_PWR_LM1] = pwr_lm1
    f_scalars[FS_PWR_LM2] = pwr_lm2
    f_scalars[FS_PWR_HM1] = pwr_hm1
    f_scalars[FS_PWR_HM2] = pwr_hm2
    f_scalars[FS_PWR_H1] = pwr_h1
    f_scalars[FS_PWR_H2] = pwr_h2
    dly_meta[0, 1] = d0_w
    dly_meta[1, 1] = d1_w
    dly_meta[2, 1] = d2_w


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _band_lm_clip_fir_block(
    n: int,
    clip_enabled: bool,
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    os2_up_hist: npt.NDArray[np.float64],
    os2_down_dly: npt.NDArray[np.float64],
    os2_down_conv: npt.NDArray[np.float64],
    os2_idx: npt.NDArray[np.int64],
    lm_c0: float,
    lm_fir_wings: npt.NDArray[np.float64],
    lm_fir_hist: npt.NDArray[np.float64],
    lm_fir_state: npt.NDArray[np.int64],
    dly_buf: npt.NDArray[np.float64],
    dly_meta: npt.NDArray[np.int64],
    blk_s: npt.NDArray[np.float64],
    blk_f: npt.NDArray[np.float64],
    blk_flags: npt.NDArray[np.int64],
) -> None:
    """Band LM 2x half-band clipper + 79-tap linear-phase FIR + 16-sample delay."""
    u_idx = int(os2_idx[0])
    d_idx = int(os2_idx[1])
    f_pos = int(lm_fir_state[0])
    f_rem = int(lm_fir_state[1])
    f_dirty = int(lm_fir_state[2])
    d3_d = int(dly_meta[3, 0])
    d3_w = int(dly_meta[3, 1])

    for i in range(n):
        if clip_enabled:
            in_l = blk_s[BS_BLM, i, 0]
            in_r = blk_s[BS_BLM, i, 1]
            pos, u_idx = _hb_up_push_only(os2_up_hist, u_idx, HB2_N, in_l, in_r)
            s0l, s0r, s1l, s1r = _hb_up_eval_at(hb2_pairs2, os2_up_hist, pos, HB2_N, HB2_PAIRS)
            knee = blk_f[i, BF_LM_KNEE]
            peak2 = max(max(abs(s0l), abs(s0r)), max(abs(s1l), abs(s1r)))
            if peak2 > knee:
                ceil = blk_f[i, BF_LM_CEIL]
                hr = ceil - knee
                inv_hr = 1.0 / (max(1e-06, hr))
                s0l, c0 = soft_clip_sample(s0l, ceil, knee, inv_hr)
                s0r, c1 = soft_clip_sample(s0r, ceil, knee, inv_hr)
                s1l, c2 = soft_clip_sample(s1l, ceil, knee, inv_hr)
                s1r, c3 = soft_clip_sample(s1r, ceil, knee, inv_hr)
                if c0 or c1 or c2 or c3:
                    blk_flags[i, 0] = 1
            clm_l, clm_r, d_idx = _hb_down_process(
                hb2_pairs, os2_down_dly, os2_down_conv, d_idx, HB2_N, HB2_PAIRS, 0, s0l, s0r, s1l, s1r
            )
            err_l = clm_l - blk_s[BS_LM_DRY15, i, 0]
            err_r = clm_r - blk_s[BS_LM_DRY15, i, 1]
        else:
            err_l = 0.0
            err_r = 0.0

        # 79-tap linear-phase FIR with exact zero-activity gate
        if err_l == 0.0 and err_r == 0.0:
            if f_rem == 0:
                if f_dirty != 0:
                    for j in range(LM_FIR_N2):
                        lm_fir_hist[j, 0] = 0.0
                        lm_fir_hist[j, 1] = 0.0
                    f_dirty = 0
                flm_l = 0.0
                flm_r = 0.0
            else:
                f_rem -= 1
                lm_fir_hist[f_pos, 0] = 0.0
                lm_fir_hist[f_pos, 1] = 0.0
                lm_fir_hist[f_pos + LM_FIR_N, 0] = 0.0
                lm_fir_hist[f_pos + LM_FIR_N, 1] = 0.0
                c = f_pos + LM_FIR_N - LM_FIR_HALF
                f_pos = (f_pos + 1) & (LM_FIR_N - 1)
                wl, wr = _sym_dot(lm_fir_wings, lm_fir_hist, c + 1, c - 1, LM_FIR_HALF)
                flm_l = lm_c0 * lm_fir_hist[c, 0] + wl
                flm_r = lm_c0 * lm_fir_hist[c, 1] + wr
        else:
            f_rem = 2 * LM_FIR_HALF
            f_dirty = 1
            lm_fir_hist[f_pos, 0] = err_l
            lm_fir_hist[f_pos, 1] = err_r
            lm_fir_hist[f_pos + LM_FIR_N, 0] = err_l
            lm_fir_hist[f_pos + LM_FIR_N, 1] = err_r
            c = f_pos + LM_FIR_N - LM_FIR_HALF
            f_pos = (f_pos + 1) & (LM_FIR_N - 1)
            wl, wr = _sym_dot(lm_fir_wings, lm_fir_hist, c + 1, c - 1, LM_FIR_HALF)
            flm_l = lm_c0 * lm_fir_hist[c, 0] + wl
            flm_r = lm_c0 * lm_fir_hist[c, 1] + wr

        # 16-sample alignment delay (slot 3)
        dly_buf[3, d3_w, 0] = blk_s[BS_LM_DRY54, i, 0] + flm_l
        dly_buf[3, d3_w, 1] = blk_s[BS_LM_DRY54, i, 1] + flm_r
        r3 = (d3_w - d3_d) & ALIGN_DELAY_MASK
        d3_w = (d3_w + 1) & ALIGN_DELAY_MASK
        blk_s[BS_BLM, i, 0] = dly_buf[3, r3, 0]
        blk_s[BS_BLM, i, 1] = dly_buf[3, r3, 1]

    os2_idx[0] = u_idx
    os2_idx[1] = d_idx
    lm_fir_state[0] = f_pos
    lm_fir_state[1] = f_rem
    lm_fir_state[2] = f_dirty
    dly_meta[3, 1] = d3_w


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _os4_clip_block(
    slot: int,
    n: int,
    in_slot: int,
    out_slot: int,
    ceil_col: int,
    knee_col: int,
    const_do_clip: int,
    hb1_pairs: npt.NDArray[np.float64],
    hb1_pairs2: npt.NDArray[np.float64],
    hb2_pairs: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    h_noop_wings: npt.NDArray[np.float64],
    h_noop_center: float,
    up4_l1_bound: float,
    os4_up1_hist: npt.NDArray[np.float64],
    os4_up2_hist: npt.NDArray[np.float64],
    os4_d2_dly: npt.NDArray[np.float64],
    os4_d2_conv: npt.NDArray[np.float64],
    os4_d1_dly: npt.NDArray[np.float64],
    os4_d1_conv: npt.NDArray[np.float64],
    os4_idx: npt.NDArray[np.int64],
    os4_win: npt.NDArray[np.float64],
    blk_s: npt.NDArray[np.float64],
    blk_f: npt.NDArray[np.float64],
    blk_flags: npt.NDArray[np.int64],
) -> None:
    """Block-level 4x half-band clipper with collapsed ``h_noop`` fast path (zero NRT in loop).

    ``const_do_clip``: ``1`` always clip, ``0`` never clip, ``-1`` read per-sample ``blk_flags[i, 1]``.
    """
    u1i = int(os4_idx[slot, OS4_UP1_IDX])
    u2i = int(os4_idx[slot, OS4_UP2_IDX])
    d2i = int(os4_idx[slot, OS4_D2_IDX])
    d1i = int(os4_idx[slot, OS4_D1_IDX])
    collapsed = int(os4_idx[slot, OS4_COLLAPSED])
    ur = int(os4_idx[slot, OS4_UNCLIPPED_RUN])
    qr = int(os4_idx[slot, OS4_QUIET_RUN])
    wc = int(os4_idx[slot, OS4_WIN_COUNT])
    w0 = os4_win[slot, 0]
    w1 = os4_win[slot, 1]

    for i in range(n):
        l = blk_s[in_slot, i, 0]
        r = blk_s[in_slot, i, 1]
        in_peak = abs(l)
        ar = abs(r)
        in_peak = max(in_peak, ar)

        if wc == 64:
            w1 = w0
            w0 = in_peak
            wc = 1
        else:
            w0 = max(w0, in_peak)
            wc += 1

        recent_peak = max(w0, w1)
        do_clip = (
            (const_do_clip == 1)
            if const_do_clip >= 0
            else (blk_flags[i, 1] != 0)
        )
        knee = blk_f[i, knee_col]
        below_knee_bound = (recent_peak * up4_l1_bound) < knee

        if collapsed != 0:
            if (not do_clip) or below_knee_bound:
                pos, u1i = _hb_up_push_3d(os4_up1_hist, slot, u1i, HB1_UP_N, l, r)
                c = pos + HB1_UP_N - OVERSAMPLER_4X_DELAY
                wl, wr = _sym_dot_3d(h_noop_wings, os4_up1_hist, slot, c + 1, c - 1, H_NOOP_WINGS)
                blk_s[out_slot, i, 0] = h_noop_center * os4_up1_hist[slot, c, 0] + wl
                blk_s[out_slot, i, 1] = h_noop_center * os4_up1_hist[slot, c, 1] + wr
                continue
            # Wakeup replay (cold)
            os4_idx[slot, OS4_UP1_IDX] = u1i
            os4_idx[slot, OS4_UP2_IDX] = u2i
            os4_idx[slot, OS4_D2_IDX] = d2i
            os4_idx[slot, OS4_D1_IDX] = d1i
            _os4_wakeup_replay(
                slot,
                hb1_pairs,
                hb1_pairs2,
                hb2_pairs,
                hb2_pairs2,
                os4_up1_hist,
                os4_up2_hist,
                os4_d2_dly,
                os4_d2_conv,
                os4_d1_dly,
                os4_d1_conv,
                os4_idx,
            )
            collapsed = 0
            ur = 0
            qr = 0
            u2i = int(os4_idx[slot, OS4_UP2_IDX])
            d2i = int(os4_idx[slot, OS4_D2_IDX])
            d1i = int(os4_idx[slot, OS4_D1_IDX])

        pos1, u1i = _hb_up_push_3d(os4_up1_hist, slot, u1i, HB1_UP_N, l, r)
        m0l, m0r, m1l, m1r = _hb_up_eval_3d(hb1_pairs2, os4_up1_hist, slot, pos1, HB1_UP_N, HB1_PAIRS)

        p2a, u2i = _hb_up_push_3d(os4_up2_hist, slot, u2i, HB2_N, m0l, m0r)
        q0l, q0r, q1l, q1r = _hb_up_eval_3d(hb2_pairs2, os4_up2_hist, slot, p2a, HB2_N, HB2_PAIRS)
        p2b, u2i = _hb_up_push_3d(os4_up2_hist, slot, u2i, HB2_N, m1l, m1r)
        q2l, q2r, q3l, q3r = _hb_up_eval_3d(hb2_pairs2, os4_up2_hist, slot, p2b, HB2_N, HB2_PAIRS)

        clipped = False
        if do_clip:
            p0 = max(abs(q0l), abs(q0r))
            p1 = max(abs(q1l), abs(q1r))
            p2 = max(abs(q2l), abs(q2r))
            p3 = max(abs(q3l), abs(q3r))
            peak4 = max(max(p0, p1), max(p2, p3))
            if peak4 > knee:
                ceil = blk_f[i, ceil_col]
                hr = ceil - knee
                inv_hr = 1.0 / (max(1e-06, hr))
                q0l, c0 = soft_clip_sample(q0l, ceil, knee, inv_hr)
                q0r, c1 = soft_clip_sample(q0r, ceil, knee, inv_hr)
                q1l, c2 = soft_clip_sample(q1l, ceil, knee, inv_hr)
                q1r, c3 = soft_clip_sample(q1r, ceil, knee, inv_hr)
                q2l, c4 = soft_clip_sample(q2l, ceil, knee, inv_hr)
                q2r, c5 = soft_clip_sample(q2r, ceil, knee, inv_hr)
                q3l, c6 = soft_clip_sample(q3l, ceil, knee, inv_hr)
                q3r, c7 = soft_clip_sample(q3r, ceil, knee, inv_hr)
                clipped = c0 or c1 or c2 or c3 or c4 or c5 or c6 or c7

        d20l, d20r, d2i = _hb_down_3d(
            hb2_pairs, os4_d2_dly, os4_d2_conv, slot, d2i, HB2_N, HB2_PAIRS, 0, q0l, q0r, q1l, q1r
        )
        d21l, d21r, d2i = _hb_down_3d(
            hb2_pairs, os4_d2_dly, os4_d2_conv, slot, d2i, HB2_N, HB2_PAIRS, 0, q2l, q2r, q3l, q3r
        )
        out_l, out_r, d1i = _hb_down_3d(
            hb1_pairs, os4_d1_dly, os4_d1_conv, slot, d1i, HB1_N, HB1_PAIRS, 1, d20l, d20r, d21l, d21r
        )
        blk_s[out_slot, i, 0] = out_l
        blk_s[out_slot, i, 1] = out_r

        if clipped:
            blk_flags[i, 0] = 1
            ur = 0
            qr = 0
        else:
            ur += 1
            qr = (qr + 1) if below_knee_bound else 0
            if ((not do_clip) and ur >= 64) or (do_clip and ur >= 256 and qr >= 256):
                collapsed = 1

    os4_idx[slot, OS4_UP1_IDX] = u1i
    os4_idx[slot, OS4_UP2_IDX] = u2i
    os4_idx[slot, OS4_D2_IDX] = d2i
    os4_idx[slot, OS4_D1_IDX] = d1i
    os4_idx[slot, OS4_COLLAPSED] = collapsed
    os4_idx[slot, OS4_UNCLIPPED_RUN] = ur
    os4_idx[slot, OS4_QUIET_RUN] = qr
    os4_idx[slot, OS4_WIN_COUNT] = wc
    os4_win[slot, 0] = w0
    os4_win[slot, 1] = w1


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _band_hm_fir_and_h_delay_block(
    n: int,
    clip_enabled: bool,
    hm_c0: float,
    hm_fir_wings: npt.NDArray[np.float64],
    hm_fir_hist: npt.NDArray[np.float64],
    hm_fir_state: npt.NDArray[np.int64],
    dly_buf: npt.NDArray[np.float64],
    dly_meta: npt.NDArray[np.int64],
    blk_s: npt.NDArray[np.float64],
) -> None:
    """Band HM 31-tap linear-phase FIR residual + Band H 15-sample alignment delay."""
    f_pos = int(hm_fir_state[0])
    f_rem = int(hm_fir_state[1])
    f_dirty = int(hm_fir_state[2])
    d4_d = int(dly_meta[4, 0])
    d4_w = int(dly_meta[4, 1])

    for i in range(n):
        if clip_enabled:
            err_l = blk_s[BS_BHM, i, 0] - blk_s[BS_HM_DRY55, i, 0]
            err_r = blk_s[BS_BHM, i, 1] - blk_s[BS_HM_DRY55, i, 1]
        else:
            err_l = 0.0
            err_r = 0.0

        if err_l == 0.0 and err_r == 0.0:
            if f_rem == 0:
                if f_dirty != 0:
                    for j in range(HM_FIR_N2):
                        hm_fir_hist[j, 0] = 0.0
                        hm_fir_hist[j, 1] = 0.0
                    f_dirty = 0
                fhm_l = 0.0
                fhm_r = 0.0
            else:
                f_rem -= 1
                hm_fir_hist[f_pos, 0] = 0.0
                hm_fir_hist[f_pos, 1] = 0.0
                hm_fir_hist[f_pos + HM_FIR_N, 0] = 0.0
                hm_fir_hist[f_pos + HM_FIR_N, 1] = 0.0
                c = f_pos + HM_FIR_N - HM_FIR_HALF
                f_pos = (f_pos + 1) & (HM_FIR_N - 1)
                wl, wr = _sym_dot(hm_fir_wings, hm_fir_hist, c + 1, c - 1, HM_FIR_HALF)
                fhm_l = hm_c0 * hm_fir_hist[c, 0] + wl
                fhm_r = hm_c0 * hm_fir_hist[c, 1] + wr
        else:
            f_rem = 2 * HM_FIR_HALF
            f_dirty = 1
            hm_fir_hist[f_pos, 0] = err_l
            hm_fir_hist[f_pos, 1] = err_r
            hm_fir_hist[f_pos + HM_FIR_N, 0] = err_l
            hm_fir_hist[f_pos + HM_FIR_N, 1] = err_r
            c = f_pos + HM_FIR_N - HM_FIR_HALF
            f_pos = (f_pos + 1) & (HM_FIR_N - 1)
            wl, wr = _sym_dot(hm_fir_wings, hm_fir_hist, c + 1, c - 1, HM_FIR_HALF)
            fhm_l = hm_c0 * hm_fir_hist[c, 0] + wl
            fhm_r = hm_c0 * hm_fir_hist[c, 1] + wr

        blk_s[BS_BHM, i, 0] = blk_s[BS_HM_DRY70, i, 0] + fhm_l
        blk_s[BS_BHM, i, 1] = blk_s[BS_HM_DRY70, i, 1] + fhm_r

        # Band H 15-sample alignment delay (slot 4)
        dly_buf[4, d4_w, 0] = blk_s[BS_CLIP_OUT, i, 0]
        dly_buf[4, d4_w, 1] = blk_s[BS_CLIP_OUT, i, 1]
        r4 = (d4_w - d4_d) & ALIGN_DELAY_MASK
        d4_w = (d4_w + 1) & ALIGN_DELAY_MASK
        blk_s[BS_BH, i, 0] = dly_buf[4, r4, 0]
        blk_s[BS_BH, i, 1] = dly_buf[4, r4, 1]

    hm_fir_state[0] = f_pos
    hm_fir_state[1] = f_rem
    hm_fir_state[2] = f_dirty
    dly_meta[4, 1] = d4_w


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _lim_band_block(
    slot: int,
    bud_col: int,
    n: int,
    lim_enabled: bool,
    rel_fast: float,
    rel_slow: float,
    lim_delay: npt.NDArray[np.float64],
    lim_front: npt.NDArray[np.float64],
    lim_back: npt.NDArray[np.float64],
    lim_box1: npt.NDArray[np.float64],
    lim_box2: npt.NDArray[np.float64],
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    blk_s: npt.NDArray[np.float64],
    blk_f: npt.NDArray[np.float64],
) -> None:
    """Register-resident lookahead S-curve band limiter over <=64 samples (zero NRT in loop)."""
    d_len = int(istate[slot, LI_DELAY_LEN])
    w = int(istate[slot, LI_WRITE_IDX])
    b1_len = int(istate[slot, LI_B1_LEN])
    b1_inv = fstate[slot, LF_B1_INV_LEN]
    b2_len = int(istate[slot, LI_B2_LEN])
    b2_inv = fstate[slot, LF_B2_INV_LEN]
    rf = fstate[slot, LF_REL_FAST]
    rs = fstate[slot, LF_REL_SLOW]
    b1_idx = int(istate[slot, LI_B1_IDX])
    b1_drift = int(istate[slot, LI_B1_DRIFT])
    b1_non_u = int(istate[slot, LI_B1_NON_UNITY])
    b1_sum = fstate[slot, LF_B1_SUM]
    b2_idx = int(istate[slot, LI_B2_IDX])
    b2_drift = int(istate[slot, LI_B2_DRIFT])
    b2_non_u = int(istate[slot, LI_B2_NON_UNITY])
    b2_sum = fstate[slot, LF_B2_SUM]
    stale = int(istate[slot, LI_WINDOW_STALE])
    one_m_rf = 1.0 - rel_fast
    one_m_rs = 1.0 - rel_slow
    unity_snap = 1.0 - 1e-12

    for i in range(n):
        in_l = blk_s[slot, i, 0]
        in_r = blk_s[slot, i, 1]

        if (not lim_enabled) and rf == 1.0 and rs == 1.0 and b1_non_u == 0 and b2_non_u == 0:
            dl = lim_delay[slot, w, 0]
            dr = lim_delay[slot, w, 1]
            lim_delay[slot, w, 0] = in_l
            lim_delay[slot, w, 1] = in_r
            w += 1
            if w == d_len:
                w = 0
            stale = 1
            blk_s[slot, i, 0] = dl
            blk_s[slot, i, 1] = dr
            continue

        if stale != 0:
            istate[slot, LI_WRITE_IDX] = w
            _lim_rebuild_from_delay(lim_delay, lim_front, istate, fstate, slot)
            stale = 0

        dl = lim_delay[slot, w, 0]
        dr = lim_delay[slot, w, 1]
        lim_delay[slot, w, 0] = in_l
        lim_delay[slot, w, 1] = in_r
        w += 1
        if w == d_len:
            w = 0

        pk = abs(in_l)
        ar = abs(in_r)
        pk = max(pk, ar)
        window_pk = _lim_push_window_peak(lim_front, lim_back, istate, fstate, slot, pk)
        ceiling = blk_f[i, bud_col] if lim_enabled else 1.0e6

        if window_pk <= ceiling or window_pk <= 1e-12:
            if rf == 1.0 and rs == 1.0 and b1_non_u == 0 and b2_non_u == 0:
                blk_s[slot, i, 0] = dl
                blk_s[slot, i, 1] = dr
                continue
            nf = rel_fast * rf + one_m_rf
            rf = 1.0 if nf >= unity_snap else nf
            ns = rel_slow * rs + one_m_rs
            rs = 1.0 if ns >= unity_snap else ns
            g_rel = rf * 0.65 + rs * 0.35
            g_rel = min(g_rel, 1.0)
        else:
            g_min = ceiling / window_pk
            rf = g_min if g_min < rf else (rel_fast * rf + one_m_rf * g_min)
            rs = g_min if g_min < rs else (rel_slow * rs + one_m_rs * g_min)
            blend = rf * 0.65 + rs * 0.35
            g_rel = min(blend, g_min)

        # Boxcar 1
        if g_rel == 1.0 and b1_non_u == 0:
            g_b1 = 1.0
        else:
            old1 = lim_box1[slot, b1_idx]
            lim_box1[slot, b1_idx] = g_rel
            b1_idx += 1
            if b1_idx == b1_len:
                b1_idx = 0
            if g_rel != 1.0:
                b1_non_u = b1_len
                b1_sum += g_rel - old1
                b1_drift = (b1_drift + 1) & 0xFFFFFFFF
                if (b1_drift & 4095) == 0:
                    s = 0.0
                    for j in range(b1_len):
                        s += lim_box1[slot, j]
                    b1_sum = s
                g_b1 = b1_sum * b1_inv
            else:
                b1_non_u -= 1
                if b1_non_u == 0:
                    b1_sum = float(b1_len)
                    b1_drift = 0
                    g_b1 = 1.0
                else:
                    b1_sum += 1.0 - old1
                    b1_drift = (b1_drift + 1) & 0xFFFFFFFF
                    if (b1_drift & 4095) == 0:
                        s = 0.0
                        for j in range(b1_len):
                            s += lim_box1[slot, j]
                        b1_sum = s
                    g_b1 = b1_sum * b1_inv

        # Boxcar 2
        if g_b1 == 1.0 and b2_non_u == 0:
            applied = 1.0
        else:
            old2 = lim_box2[slot, b2_idx]
            lim_box2[slot, b2_idx] = g_b1
            b2_idx += 1
            if b2_idx == b2_len:
                b2_idx = 0
            if g_b1 != 1.0:
                b2_non_u = b2_len
                b2_sum += g_b1 - old2
                b2_drift = (b2_drift + 1) & 0xFFFFFFFF
                if (b2_drift & 4095) == 0:
                    s = 0.0
                    for j in range(b2_len):
                        s += lim_box2[slot, j]
                    b2_sum = s
                applied = b2_sum * b2_inv
            else:
                b2_non_u -= 1
                if b2_non_u == 0:
                    b2_sum = float(b2_len)
                    b2_drift = 0
                    applied = 1.0
                else:
                    b2_sum += 1.0 - old2
                    b2_drift = (b2_drift + 1) & 0xFFFFFFFF
                    if (b2_drift & 4095) == 0:
                        s = 0.0
                        for j in range(b2_len):
                            s += lim_box2[slot, j]
                        b2_sum = s
                    applied = b2_sum * b2_inv
            if applied < 0.0:
                applied = 0.0
            elif applied > 1.0:
                applied = 1.0

        blk_s[slot, i, 0] = dl * applied
        blk_s[slot, i, 1] = dr * applied
        blk_f[i, BF_BAND_GR_MIN] = min(blk_f[i, BF_BAND_GR_MIN], applied)

    istate[slot, LI_WRITE_IDX] = w
    istate[slot, LI_WINDOW_STALE] = stale
    fstate[slot, LF_REL_FAST] = rf
    fstate[slot, LF_REL_SLOW] = rs
    istate[slot, LI_B1_IDX] = b1_idx
    istate[slot, LI_B1_DRIFT] = b1_drift
    istate[slot, LI_B1_NON_UNITY] = b1_non_u
    fstate[slot, LF_B1_SUM] = b1_sum
    istate[slot, LI_B2_IDX] = b2_idx
    istate[slot, LI_B2_DRIFT] = b2_drift
    istate[slot, LI_B2_NON_UNITY] = b2_non_u
    fstate[slot, LF_B2_SUM] = b2_sum


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def _final_back_block(
    out_buf: npt.NDArray[np.float64],
    n: int,
    ctrl: npt.NDArray[np.float64],
    f_scalars: npt.NDArray[np.float64],
    f_ints: npt.NDArray[np.int64],
    f_biquads: npt.NDArray[np.float64],
    hb1_pairs2: npt.NDArray[np.float64],
    hb2_pairs2: npt.NDArray[np.float64],
    tp_up1_hist: npt.NDArray[np.float64],
    tp_up2_hist: npt.NDArray[np.float64],
    tp_idx: npt.NDArray[np.int64],
    lim_delay: npt.NDArray[np.float64],
    lim_front: npt.NDArray[np.float64],
    lim_back: npt.NDArray[np.float64],
    lim_box1: npt.NDArray[np.float64],
    lim_box2: npt.NDArray[np.float64],
    istate: npt.NDArray[np.int64],
    fstate: npt.NDArray[np.float64],
    final_meta_delay: npt.NDArray[np.float64],
    blk_s: npt.NDArray[np.float64],
    blk_f: npt.NDArray[np.float64],
    blk_flags: npt.NDArray[np.int64],
) -> None:
    """Post-clipper treble trim + 4x True-Peak detector + 5 ms Final Limiter + telemetry."""
    lim_enabled = ctrl[FC_LIMITER_ENABLED] != 0.0
    safe_ceiling = ctrl[FC_SAFE_CEILING] if lim_enabled else 1.0e6
    cur_hard_ceil = ctrl[FC_CEILING_LIN] if lim_enabled else 1.0e6
    rff_base = ctrl[FC_REL_FINAL_FAST]
    rff_wide = ctrl[FC_REL_FINAL_FAST_WIDE]
    rfs_base = ctrl[FC_REL_FINAL_SLOW]
    rfs_wide = ctrl[FC_REL_FINAL_SLOW_WIDE]

    treble_active = f_scalars[FS_LAST_TREBLE_DB] != 0.0
    tb0 = f_scalars[FS_TREBLE_B0]
    tb1 = f_scalars[FS_TREBLE_B1]
    tb2 = f_scalars[FS_TREBLE_B2]
    ta1 = f_scalars[FS_TREBLE_A1]
    ta2 = f_scalars[FS_TREBLE_A2]

    tp_decay = f_scalars[FS_TP_DECAY]
    cs = f_scalars[FS_CLIP_SMOOTH]
    one_m_cs = 1.0 - cs
    last_tp = f_scalars[FS_LAST_TP_LIN]
    clip_win = f_scalars[FS_CLIP_WIN]
    last_gr = f_scalars[FS_LAST_GR_LIN]

    tu1 = int(tp_idx[0])
    tu2 = int(tp_idx[1])
    ft_idx = int(f_ints[FI_FINAL_TP_IDX])

    d_len = int(istate[4, LI_DELAY_LEN])
    w = int(istate[4, LI_WRITE_IDX])
    b1_len = int(istate[4, LI_B1_LEN])
    b1_inv = fstate[4, LF_B1_INV_LEN]
    b2_len = int(istate[4, LI_B2_LEN])
    b2_inv = fstate[4, LF_B2_INV_LEN]
    rf = fstate[4, LF_REL_FAST]
    rs = fstate[4, LF_REL_SLOW]
    b1_idx = int(istate[4, LI_B1_IDX])
    b1_drift = int(istate[4, LI_B1_DRIFT])
    b1_non_u = int(istate[4, LI_B1_NON_UNITY])
    b1_sum = fstate[4, LF_B1_SUM]
    b2_idx = int(istate[4, LI_B2_IDX])
    b2_drift = int(istate[4, LI_B2_DRIFT])
    b2_non_u = int(istate[4, LI_B2_NON_UNITY])
    b2_sum = fstate[4, LF_B2_SUM]
    stale = int(istate[4, LI_WINDOW_STALE])
    unity_snap = 1.0 - 1e-12

    for i in range(n):
        sum_l = blk_s[BS_CLIP_OUT, i, 0]
        sum_r = blk_s[BS_CLIP_OUT, i, 1]
        if treble_active:
            sum_l, sum_r = tick_biquad(f_biquads, 16, sum_l, sum_r, tb0, tb1, tb2, ta1, ta2)

        # 4x Half-Band True-Peak Detector
        tp_p1, tu1 = _hb_up_push_only(tp_up1_hist, tu1, HB1_N, sum_l, sum_r)
        tm0l, tm0r, tm1l, tm1r = _hb_up_eval_at(hb1_pairs2, tp_up1_hist, tp_p1, HB1_N, HB1_PAIRS)
        tp_p2a, tu2 = _hb_up_push_only(tp_up2_hist, tu2, HB2_N, tm0l, tm0r)
        tq0l, tq0r, tq1l, tq1r = _hb_up_eval_at(hb2_pairs2, tp_up2_hist, tp_p2a, HB2_N, HB2_PAIRS)
        tp_p2b, tu2 = _hb_up_push_only(tp_up2_hist, tu2, HB2_N, tm1l, tm1r)
        tq2l, tq2r, tq3l, tq3r = _hb_up_eval_at(hb2_pairs2, tp_up2_hist, tp_p2b, HB2_N, HB2_PAIRS)

        aligned_l = tq0l
        aligned_r = tq0r
        inst_tp = max(
            max(max(abs(tq0l), abs(tq0r)), max(abs(tq1l), abs(tq1r))),
            max(max(abs(tq2l), abs(tq2r)), max(abs(tq3l), abs(tq3r))),
        )

        final_bypass = (
            (not lim_enabled) and rf == 1.0 and rs == 1.0 and b1_non_u == 0 and b2_non_u == 0
        )
        if (not final_bypass) and stale != 0:
            _lim_rebuild_from_meta(final_meta_delay, ft_idx, lim_front, istate, fstate, 4)
            stale = 0

        delayed_tp = final_meta_delay[ft_idx, 0]
        delayed_hard_ceil = final_meta_delay[ft_idx, 1]
        final_meta_delay[ft_idx, 0] = inst_tp
        final_meta_delay[ft_idx, 1] = cur_hard_ceil
        ft_idx += 1
        if ft_idx == d_len:
            ft_idx = 0

        dl = lim_delay[4, w, 0]
        dr = lim_delay[4, w, 1]
        lim_delay[4, w, 0] = aligned_l
        lim_delay[4, w, 1] = aligned_r
        w += 1
        if w == d_len:
            w = 0

        if final_bypass:
            stale = 1
            lim_l = dl
            lim_r = dr
            final_gr = 1.0
        else:
            spread = blk_f[i, BF_SPREAD]
            rel_ff = rff_base * (1.0 - spread) + rff_wide * spread
            rel_fs = rfs_base * (1.0 - spread) + rfs_wide * spread
            window_pk = _lim_push_window_peak(lim_front, lim_back, istate, fstate, 4, inst_tp)

            if window_pk <= safe_ceiling or window_pk <= 1e-12:
                if rf == 1.0 and rs == 1.0 and b1_non_u == 0 and b2_non_u == 0:
                    lim_l = dl
                    lim_r = dr
                    final_gr = 1.0
                else:
                    nf = rel_ff * rf + (1.0 - rel_ff)
                    rf = 1.0 if nf >= unity_snap else nf
                    ns = rel_fs * rs + (1.0 - rel_fs)
                    rs = 1.0 if ns >= unity_snap else ns
                    g_rel = rf * 0.65 + rs * 0.35
                    g_rel = min(g_rel, 1.0)

                    # Boxcar 1
                    if g_rel == 1.0 and b1_non_u == 0:
                        g_b1 = 1.0
                    else:
                        old1 = lim_box1[4, b1_idx]
                        lim_box1[4, b1_idx] = g_rel
                        b1_idx += 1
                        if b1_idx == b1_len:
                            b1_idx = 0
                        if g_rel != 1.0:
                            b1_non_u = b1_len
                            b1_sum += g_rel - old1
                            b1_drift = (b1_drift + 1) & 0xFFFFFFFF
                            if (b1_drift & 4095) == 0:
                                s = 0.0
                                for j in range(b1_len):
                                    s += lim_box1[4, j]
                                b1_sum = s
                            g_b1 = b1_sum * b1_inv
                        else:
                            b1_non_u -= 1
                            if b1_non_u == 0:
                                b1_sum = float(b1_len)
                                b1_drift = 0
                                g_b1 = 1.0
                            else:
                                b1_sum += 1.0 - old1
                                b1_drift = (b1_drift + 1) & 0xFFFFFFFF
                                if (b1_drift & 4095) == 0:
                                    s = 0.0
                                    for j in range(b1_len):
                                        s += lim_box1[4, j]
                                    b1_sum = s
                                g_b1 = b1_sum * b1_inv

                    # Boxcar 2
                    if g_b1 == 1.0 and b2_non_u == 0:
                        final_gr = 1.0
                    else:
                        old2 = lim_box2[4, b2_idx]
                        lim_box2[4, b2_idx] = g_b1
                        b2_idx += 1
                        if b2_idx == b2_len:
                            b2_idx = 0
                        if g_b1 != 1.0:
                            b2_non_u = b2_len
                            b2_sum += g_b1 - old2
                            b2_drift = (b2_drift + 1) & 0xFFFFFFFF
                            if (b2_drift & 4095) == 0:
                                s = 0.0
                                for j in range(b2_len):
                                    s += lim_box2[4, j]
                                b2_sum = s
                            final_gr = b2_sum * b2_inv
                        else:
                            b2_non_u -= 1
                            if b2_non_u == 0:
                                b2_sum = float(b2_len)
                                b2_drift = 0
                                final_gr = 1.0
                            else:
                                b2_sum += 1.0 - old2
                                b2_drift = (b2_drift + 1) & 0xFFFFFFFF
                                if (b2_drift & 4095) == 0:
                                    s = 0.0
                                    for j in range(b2_len):
                                        s += lim_box2[4, j]
                                    b2_sum = s
                                final_gr = b2_sum * b2_inv
                        final_gr = _clamp(final_gr, 0.0, 1.0)
                    lim_l = dl * final_gr
                    lim_r = dr * final_gr
            else:
                g_min = safe_ceiling / window_pk
                rf = g_min if g_min < rf else (rel_ff * rf + (1.0 - rel_ff) * g_min)
                rs = g_min if g_min < rs else (rel_fs * rs + (1.0 - rel_fs) * g_min)
                blend = rf * 0.65 + rs * 0.35
                g_rel = min(blend, g_min)

                # Boxcar 1
                if g_rel == 1.0 and b1_non_u == 0:
                    g_b1 = 1.0
                else:
                    old1 = lim_box1[4, b1_idx]
                    lim_box1[4, b1_idx] = g_rel
                    b1_idx += 1
                    if b1_idx == b1_len:
                        b1_idx = 0
                    if g_rel != 1.0:
                        b1_non_u = b1_len
                        b1_sum += g_rel - old1
                        b1_drift = (b1_drift + 1) & 0xFFFFFFFF
                        if (b1_drift & 4095) == 0:
                            s = 0.0
                            for j in range(b1_len):
                                s += lim_box1[4, j]
                            b1_sum = s
                        g_b1 = b1_sum * b1_inv
                    else:
                        b1_non_u -= 1
                        if b1_non_u == 0:
                            b1_sum = float(b1_len)
                            b1_drift = 0
                            g_b1 = 1.0
                        else:
                            b1_sum += 1.0 - old1
                            b1_drift = (b1_drift + 1) & 0xFFFFFFFF
                            if (b1_drift & 4095) == 0:
                                s = 0.0
                                for j in range(b1_len):
                                    s += lim_box1[4, j]
                                b1_sum = s
                            g_b1 = b1_sum * b1_inv

                # Boxcar 2
                if g_b1 == 1.0 and b2_non_u == 0:
                    final_gr = 1.0
                else:
                    old2 = lim_box2[4, b2_idx]
                    lim_box2[4, b2_idx] = g_b1
                    b2_idx += 1
                    if b2_idx == b2_len:
                        b2_idx = 0
                    if g_b1 != 1.0:
                        b2_non_u = b2_len
                        b2_sum += g_b1 - old2
                        b2_drift = (b2_drift + 1) & 0xFFFFFFFF
                        if (b2_drift & 4095) == 0:
                            s = 0.0
                            for j in range(b2_len):
                                s += lim_box2[4, j]
                            b2_sum = s
                        final_gr = b2_sum * b2_inv
                    else:
                        b2_non_u -= 1
                        if b2_non_u == 0:
                            b2_sum = float(b2_len)
                            b2_drift = 0
                            final_gr = 1.0
                        else:
                            b2_sum += 1.0 - old2
                            b2_drift = (b2_drift + 1) & 0xFFFFFFFF
                            if (b2_drift & 4095) == 0:
                                s = 0.0
                                for j in range(b2_len):
                                    s += lim_box2[4, j]
                                b2_sum = s
                            final_gr = b2_sum * b2_inv
                    final_gr = _clamp(final_gr, 0.0, 1.0)
                lim_l = dl * final_gr
                lim_r = dr * final_gr

        if delayed_hard_ceil < 1.0e5:
            out_l = _clamp(lim_l, -delayed_hard_ceil, delayed_hard_ceil)
            out_r = _clamp(lim_r, -delayed_hard_ceil, delayed_hard_ceil)
        else:
            out_l = lim_l
            out_r = lim_r
        out_buf[i, 0] = out_l
        out_buf[i, 1] = out_r

        # Telemetry trackers
        post_tp = max(delayed_tp * final_gr, max(abs(out_l), abs(out_r)))
        decayed_tp = last_tp * tp_decay
        last_tp = max(decayed_tp, post_tp)
        clip_win = cs * clip_win + one_m_cs * (100.0 if blk_flags[i, 0] != 0 else 0.0)
        last_gr = min(min(final_gr, blk_f[i, BF_BAND_GR_MIN]), blk_f[i, BF_GOV_MIN])

    tp_idx[0] = tu1
    tp_idx[1] = tu2
    f_ints[FI_FINAL_TP_IDX] = ft_idx
    istate[4, LI_WRITE_IDX] = w
    istate[4, LI_WINDOW_STALE] = stale
    fstate[4, LF_REL_FAST] = rf
    fstate[4, LF_REL_SLOW] = rs
    istate[4, LI_B1_IDX] = b1_idx
    istate[4, LI_B1_DRIFT] = b1_drift
    istate[4, LI_B1_NON_UNITY] = b1_non_u
    fstate[4, LF_B1_SUM] = b1_sum
    istate[4, LI_B2_IDX] = b2_idx
    istate[4, LI_B2_DRIFT] = b2_drift
    istate[4, LI_B2_NON_UNITY] = b2_non_u
    fstate[4, LF_B2_SUM] = b2_sum
    f_scalars[FS_LAST_TP_LIN] = last_tp
    f_scalars[FS_CLIP_WIN] = clip_win
    f_scalars[FS_LAST_GR_LIN] = last_gr


@njit(cache=True, error_model="numpy")
def final_stage_process_block(
    in_buf: npt.NDArray[np.float64],
    out_buf: npt.NDArray[np.float64],
    n: int,
    ctrl: npt.NDArray[np.float64],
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
    blk_s: npt.NDArray[np.float64],
    blk_f: npt.NDArray[np.float64],
    blk_flags: npt.NDArray[np.int64],
) -> None:
    """Process a <=64-sample stereo block through Stages 10 & 11 (bit-exact with sample path)."""
    lim_enabled = ctrl[FC_LIMITER_ENABLED] != 0.0
    clip_enabled = ctrl[FC_CLIP_ENABLED] != 0.0
    h_noop_center = f_scalars[FS_H_NOOP_CENTER]
    up4_l1_bound = f_scalars[FS_UP4_L1_BOUND]

    # Replay split clippers on OFF->ON transition BEFORE new samples push into dly_buf[0..1]
    if clip_enabled and f_ints[FI_CLIP_WAS_ENABLED] == 0:
        _replay_split_clippers(
            hb1_pairs,
            hb1_pairs2,
            hb2_pairs,
            hb2_pairs2,
            h_noop_wings,
            h_noop_center,
            up4_l1_bound,
            dly_buf,
            dly_meta,
            os2_up_hist,
            os2_down_dly,
            os2_down_conv,
            os2_idx,
            os4_up1_hist,
            os4_up2_hist,
            os4_d2_dly,
            os4_d2_conv,
            os4_d1_dly,
            os4_d1_conv,
            os4_idx,
            os4_win,
        )
    f_ints[FI_CLIP_WAS_ENABLED] = 1 if clip_enabled else 0

    # 1. Drive slew + 4-band split + RMS + Allocator + Bass Clip + 480 Hz LPF/AP2 + Governors + Delays
    _final_front_block(
        in_buf,
        n,
        ctrl,
        f_scalars,
        f_biquads,
        c4_lo,
        c4_mid,
        c4_hi,
        dly_buf,
        dly_meta,
        lim_istate,
        lim_fstate,
        blk_s,
        blk_f,
        blk_flags,
    )

    # 2. Band LM 2x Clipper + 79-tap FIR + 16-sample delay
    _band_lm_clip_fir_block(
        n,
        clip_enabled,
        hb2_pairs,
        hb2_pairs2,
        os2_up_hist,
        os2_down_dly,
        os2_down_conv,
        os2_idx,
        f_scalars[FS_LM_FIR_C0],
        lm_fir_wings,
        lm_fir_hist,
        lm_fir_state,
        dly_buf,
        dly_meta,
        blk_s,
        blk_f,
        blk_flags,
    )

    # 3. Band HM 4x Clipper (when clip_enabled) + Band H 4x Clipper
    if clip_enabled:
        _os4_clip_block(
            0,
            n,
            BS_BHM,
            BS_BHM,
            BF_HM_CEIL,
            BF_HM_KNEE,
            1,
            hb1_pairs,
            hb1_pairs2,
            hb2_pairs,
            hb2_pairs2,
            h_noop_wings,
            h_noop_center,
            up4_l1_bound,
            os4_up1_hist,
            os4_up2_hist,
            os4_d2_dly,
            os4_d2_conv,
            os4_d1_dly,
            os4_d1_conv,
            os4_idx,
            os4_win,
            blk_s,
            blk_f,
            blk_flags,
        )

    _os4_clip_block(
        1,
        n,
        BS_BH,
        BS_CLIP_OUT,
        BF_H_CEIL,
        BF_H_KNEE,
        1 if clip_enabled else 0,
        hb1_pairs,
        hb1_pairs2,
        hb2_pairs,
        hb2_pairs2,
        h_noop_wings,
        h_noop_center,
        up4_l1_bound,
        os4_up1_hist,
        os4_up2_hist,
        os4_d2_dly,
        os4_d2_conv,
        os4_d1_dly,
        os4_d1_conv,
        os4_idx,
        os4_win,
        blk_s,
        blk_f,
        blk_flags,
    )

    # 4. Band HM 31-tap FIR + Band H 15-sample delay
    _band_hm_fir_and_h_delay_block(
        n,
        clip_enabled,
        f_scalars[FS_HM_FIR_C0],
        hm_fir_wings,
        hm_fir_hist,
        hm_fir_state,
        dly_buf,
        dly_meta,
        blk_s,
    )

    # 5. Four independent 2.5 ms S-curve lookahead band limiters
    _lim_band_block(
        0,
        BF_BUD_L,
        n,
        lim_enabled,
        ctrl[FC_REL_L_FAST],
        ctrl[FC_REL_L_SLOW],
        lim_delay,
        lim_front,
        lim_back,
        lim_box1,
        lim_box2,
        lim_istate,
        lim_fstate,
        blk_s,
        blk_f,
    )
    _lim_band_block(
        1,
        BF_BUD_LM,
        n,
        lim_enabled,
        ctrl[FC_REL_LM_FAST],
        ctrl[FC_REL_LM_SLOW],
        lim_delay,
        lim_front,
        lim_back,
        lim_box1,
        lim_box2,
        lim_istate,
        lim_fstate,
        blk_s,
        blk_f,
    )
    _lim_band_block(
        2,
        BF_BUD_HM,
        n,
        lim_enabled,
        ctrl[FC_REL_HM_FAST],
        ctrl[FC_REL_HM_SLOW],
        lim_delay,
        lim_front,
        lim_back,
        lim_box1,
        lim_box2,
        lim_istate,
        lim_fstate,
        blk_s,
        blk_f,
    )
    _lim_band_block(
        3,
        BF_BUD_H,
        n,
        lim_enabled,
        ctrl[FC_REL_H_FAST],
        ctrl[FC_REL_H_SLOW],
        lim_delay,
        lim_front,
        lim_back,
        lim_box1,
        lim_box2,
        lim_istate,
        lim_fstate,
        blk_s,
        blk_f,
    )

    # 6. Re-sum phase-aligned bands -> Broadband 4x Safety Clipper
    for i in range(n):
        blk_s[BS_SUM_RAW, i, 0] = (
            blk_s[BS_BL, i, 0] + blk_s[BS_BLM, i, 0] + blk_s[BS_BHM, i, 0] + blk_s[BS_BH, i, 0]
        )
        blk_s[BS_SUM_RAW, i, 1] = (
            blk_s[BS_BL, i, 1] + blk_s[BS_BLM, i, 1] + blk_s[BS_BHM, i, 1] + blk_s[BS_BH, i, 1]
        )

    _os4_clip_block(
        2,
        n,
        BS_SUM_RAW,
        BS_CLIP_OUT,
        BF_POST_CEIL,
        BF_POST_KNEE,
        -1,
        hb1_pairs,
        hb1_pairs2,
        hb2_pairs,
        hb2_pairs2,
        h_noop_wings,
        h_noop_center,
        up4_l1_bound,
        os4_up1_hist,
        os4_up2_hist,
        os4_d2_dly,
        os4_d2_conv,
        os4_d1_dly,
        os4_d1_conv,
        os4_idx,
        os4_win,
        blk_s,
        blk_f,
        blk_flags,
    )

    # 7. Post-clipper treble trim + 4x True-Peak Detector + 5 ms Final Limiter + Telemetry
    _final_back_block(
        out_buf,
        n,
        ctrl,
        f_scalars,
        f_ints,
        f_biquads,
        hb1_pairs2,
        hb2_pairs2,
        tp_up1_hist,
        tp_up2_hist,
        tp_idx,
        lim_delay,
        lim_front,
        lim_back,
        lim_box1,
        lim_box2,
        lim_istate,
        lim_fstate,
        final_meta_delay,
        blk_s,
        blk_f,
        blk_flags,
    )


# ============================================================================
# Python State Container (zero @jitclass overhead, clean reset / snap / latency)
# ============================================================================


@dataclass
class FinalStageState:
    """Flat NumPy array state backing Stages 10 & 11."""

    sample_rate: float
    f_scalars: npt.NDArray[np.float64]
    f_ints: npt.NDArray[np.int64]
    f_biquads: npt.NDArray[np.float64]
    c4_lo: npt.NDArray[np.float64]
    c4_mid: npt.NDArray[np.float64]
    c4_hi: npt.NDArray[np.float64]
    hb1_pairs: npt.NDArray[np.float64]
    hb1_pairs2: npt.NDArray[np.float64]
    hb2_pairs: npt.NDArray[np.float64]
    hb2_pairs2: npt.NDArray[np.float64]
    h_noop_wings: npt.NDArray[np.float64]
    lm_fir_wings: npt.NDArray[np.float64]
    hm_fir_wings: npt.NDArray[np.float64]
    os4_up1_hist: npt.NDArray[np.float64]
    os4_up2_hist: npt.NDArray[np.float64]
    os4_d2_dly: npt.NDArray[np.float64]
    os4_d2_conv: npt.NDArray[np.float64]
    os4_d1_dly: npt.NDArray[np.float64]
    os4_d1_conv: npt.NDArray[np.float64]
    os4_idx: npt.NDArray[np.int64]
    os4_win: npt.NDArray[np.float64]
    os2_up_hist: npt.NDArray[np.float64]
    os2_down_dly: npt.NDArray[np.float64]
    os2_down_conv: npt.NDArray[np.float64]
    os2_idx: npt.NDArray[np.int64]
    tp_up1_hist: npt.NDArray[np.float64]
    tp_up2_hist: npt.NDArray[np.float64]
    tp_idx: npt.NDArray[np.int64]
    dly_buf: npt.NDArray[np.float64]
    dly_meta: npt.NDArray[np.int64]
    lm_fir_hist: npt.NDArray[np.float64]
    lm_fir_state: npt.NDArray[np.int64]
    hm_fir_hist: npt.NDArray[np.float64]
    hm_fir_state: npt.NDArray[np.int64]
    lim_delay: npt.NDArray[np.float64]
    lim_front: npt.NDArray[np.float64]
    lim_back: npt.NDArray[np.float64]
    lim_box1: npt.NDArray[np.float64]
    lim_box2: npt.NDArray[np.float64]
    lim_istate: npt.NDArray[np.int64]
    lim_fstate: npt.NDArray[np.float64]
    final_meta_delay: npt.NDArray[np.float64]
    blk_s: npt.NDArray[np.float64]
    blk_f: npt.NDArray[np.float64]
    blk_flags: npt.NDArray[np.int64]

    @classmethod
    def create(cls, sample_rate: float) -> FinalStageState:
        """Allocate and initialize all final-stage buffers for ``sample_rate`` Hz."""
        fs = max(float(sample_rate), 8000.0)
        band_hw = max(6, min((MAX_LOOKAHEAD_SAMPLES // 4) - 4, round(fs * 0.00125)))
        final_hw = max(8, min((MAX_LOOKAHEAD_SAMPLES // 2) - 4, round(fs * 0.0025)))

        hb1_pairs = build_halfband_pairs(HB1_PAIRS, HB1_HALF, 6.2)
        hb1_pairs2 = hb1_pairs * 2.0
        hb2_pairs = build_halfband_pairs(HB2_PAIRS, HB2_HALF, 6.0)
        hb2_pairs2 = hb2_pairs * 2.0
        h_noop_center, h_noop_wings, up4_l1_bound = _compute_h_noop_ir(
            hb1_pairs, hb1_pairs2, hb2_pairs, hb2_pairs2
        )
        lm_c0, lm_wings = build_fir_lpf_coeffs(fs, 1050.0, 5.0, LM_FIR_HALF)
        hm_c0, hm_wings = build_fir_lpf_coeffs(fs, 3300.0, 5.0, HM_FIR_HALF)

        f_scalars = np.zeros(FS_LEN, dtype=np.float64)
        f_scalars[FS_ENV_C] = math.exp(-1.0 / (fs * 0.075))
        f_scalars[FS_SLEW_FAST_C] = math.exp(-1.0 / (fs * 0.005))
        f_scalars[FS_TP_DECAY] = math.exp(-1.0 / (fs * 0.5))
        f_scalars[FS_CLIP_SMOOTH] = math.exp(-1.0 / (fs * 0.25))
        f_scalars[FS_TREBLE_B0] = 1.0

        bl_b0, bl_a1, bl_a2 = lr4_coeffs(fs, 480.0)
        f_scalars[FS_BASS_LP_B0] = bl_b0
        f_scalars[FS_BASS_LP_A1] = bl_a1
        f_scalars[FS_BASS_LP_A2] = bl_a2
        ap_b0, ap_b1, ap_b2, ap_a1, ap_a2 = biquad_allpass_2nd(fs, 480.0, _FRAC_1_SQRT_2)
        f_scalars[FS_AP480_B0] = ap_b0
        f_scalars[FS_AP480_B1] = ap_b1
        f_scalars[FS_AP480_B2] = ap_b2
        f_scalars[FS_AP480_A1] = ap_a1
        f_scalars[FS_AP480_A2] = ap_a2
        f_scalars[FS_H_NOOP_CENTER] = h_noop_center
        f_scalars[FS_UP4_L1_BOUND] = up4_l1_bound
        f_scalars[FS_LM_FIR_C0] = lm_c0
        f_scalars[FS_HM_FIR_C0] = hm_c0

        c4_lo = np.array(lr4_coeffs(fs, 200.0), dtype=np.float64)
        c4_mid = np.array(lr4_coeffs(fs, 900.0), dtype=np.float64)
        c4_hi = np.array(lr4_coeffs(fs, 2800.0), dtype=np.float64)

        dly_meta = np.zeros((5, 2), dtype=np.int64)
        dly_meta[0, 0] = OVERSAMPLER_2X_DELAY
        dly_meta[1, 0] = OVERSAMPLER_4X_DELAY
        dly_meta[2, 0] = STAGE6_ALIGN_DELAY
        dly_meta[3, 0] = STAGE6_ALIGN_DELAY - (OVERSAMPLER_2X_DELAY + LM_FIR_HALF)
        dly_meta[4, 0] = HM_FIR_HALF

        lim_istate = np.zeros((5, 14), dtype=np.int64)
        lim_fstate = np.zeros((5, 7), dtype=np.float64)
        lim_box1 = np.zeros((5, MAX_LOOKAHEAD_SAMPLES), dtype=np.float64)
        lim_box2 = np.zeros((5, MAX_LOOKAHEAD_SAMPLES), dtype=np.float64)
        for slot in range(5):
            hw = final_hw if slot == 4 else band_hw
            dlen = 2 * hw - 1
            plen = 2 * hw
            lim_istate[slot, LI_DELAY_LEN] = dlen
            lim_istate[slot, LI_PEAK_WIN_LEN] = plen
            lim_istate[slot, LI_B1_LEN] = hw
            lim_istate[slot, LI_B2_LEN] = hw
            lim_fstate[slot, LF_B1_INV_LEN] = 1.0 / float(hw)
            lim_fstate[slot, LF_B2_INV_LEN] = 1.0 / float(hw)

        st = cls(
            sample_rate=fs,
            f_scalars=f_scalars,
            f_ints=np.zeros(2, dtype=np.int64),
            f_biquads=np.zeros((18, 4), dtype=np.float64),
            c4_lo=c4_lo,
            c4_mid=c4_mid,
            c4_hi=c4_hi,
            hb1_pairs=hb1_pairs,
            hb1_pairs2=hb1_pairs2,
            hb2_pairs=hb2_pairs,
            hb2_pairs2=hb2_pairs2,
            h_noop_wings=h_noop_wings,
            lm_fir_wings=lm_wings,
            hm_fir_wings=hm_wings,
            os4_up1_hist=np.zeros((3, HB1_UP_N2, 2), dtype=np.float64),
            os4_up2_hist=np.zeros((3, HB2_N2, 2), dtype=np.float64),
            os4_d2_dly=np.zeros((3, HB2_N, 2), dtype=np.float64),
            os4_d2_conv=np.zeros((3, HB2_N2, 2), dtype=np.float64),
            os4_d1_dly=np.zeros((3, HB1_N, 2), dtype=np.float64),
            os4_d1_conv=np.zeros((3, HB1_N2, 2), dtype=np.float64),
            os4_idx=np.zeros((3, 8), dtype=np.int64),
            os4_win=np.zeros((3, 2), dtype=np.float64),
            os2_up_hist=np.zeros((HB2_N2, 2), dtype=np.float64),
            os2_down_dly=np.zeros((HB2_N, 2), dtype=np.float64),
            os2_down_conv=np.zeros((HB2_N2, 2), dtype=np.float64),
            os2_idx=np.zeros(2, dtype=np.int64),
            tp_up1_hist=np.zeros((HB1_N2, 2), dtype=np.float64),
            tp_up2_hist=np.zeros((HB2_N2, 2), dtype=np.float64),
            tp_idx=np.zeros(2, dtype=np.int64),
            dly_buf=np.zeros((5, ALIGN_DELAY_BUF, 2), dtype=np.float64),
            dly_meta=dly_meta,
            lm_fir_hist=np.zeros((LM_FIR_N2, 2), dtype=np.float64),
            lm_fir_state=np.zeros(3, dtype=np.int64),
            hm_fir_hist=np.zeros((HM_FIR_N2, 2), dtype=np.float64),
            hm_fir_state=np.zeros(3, dtype=np.int64),
            lim_delay=np.zeros((5, MAX_LOOKAHEAD_SAMPLES, 2), dtype=np.float64),
            lim_front=np.zeros((5, MAX_LOOKAHEAD_SAMPLES), dtype=np.float64),
            lim_back=np.zeros((5, MAX_LOOKAHEAD_SAMPLES), dtype=np.float64),
            lim_box1=lim_box1,
            lim_box2=lim_box2,
            lim_istate=lim_istate,
            lim_fstate=lim_fstate,
            final_meta_delay=np.zeros((MAX_LOOKAHEAD_SAMPLES, 2), dtype=np.float64),
            blk_s=np.zeros((BS_SLOTS, FINAL_BLOCK_MAX, 2), dtype=np.float64),
            blk_f=np.zeros((FINAL_BLOCK_MAX, BF_COLS), dtype=np.float64),
            blk_flags=np.zeros((FINAL_BLOCK_MAX, 2), dtype=np.int64),
        )
        st.reset()
        return st

    def latency_samples(self) -> int:
        """Exact end-to-end sample group delay of Stages 10 & 11."""
        return (
            STAGE6_ALIGN_DELAY
            + OVERSAMPLER_4X_DELAY
            + int(self.lim_istate[0, LI_DELAY_LEN])
            + HB1_PAIRS
            + (HB2_PAIRS // 2)
            + int(self.lim_istate[4, LI_DELAY_LEN])
        )

    def reset(self) -> None:
        """Clear all filter, delay, oversampler, limiter, and telemetry state."""
        self.f_biquads.fill(0.0)
        for idx in (
            FS_PWR_L1,
            FS_PWR_L2,
            FS_PWR_LM1,
            FS_PWR_LM2,
            FS_PWR_HM1,
            FS_PWR_HM2,
            FS_PWR_H1,
            FS_PWR_H2,
        ):
            self.f_scalars[idx] = 1e-6
        self.f_scalars[FS_SMOOTH_DRIVE] = 1.0
        self.f_scalars[FS_SMOOTH_BASS_CLIP] = 0.0
        self.f_scalars[FS_SMOOTH_GOV_LM] = 1.0
        self.f_scalars[FS_SMOOTH_GOV_HM] = 1.0
        self.f_scalars[FS_SMOOTH_GOV_H] = 1.0
        self.f_scalars[FS_LAST_GR_LIN] = 1.0
        self.f_scalars[FS_LAST_TP_LIN] = 0.0
        self.f_scalars[FS_CLIP_WIN] = 0.0

        self.f_ints.fill(0)
        self.os4_up1_hist.fill(0.0)
        self.os4_up2_hist.fill(0.0)
        self.os4_d2_dly.fill(0.0)
        self.os4_d2_conv.fill(0.0)
        self.os4_d1_dly.fill(0.0)
        self.os4_d1_conv.fill(0.0)
        self.os4_idx.fill(0)
        self.os4_win.fill(0.0)
        self.os2_up_hist.fill(0.0)
        self.os2_down_dly.fill(0.0)
        self.os2_down_conv.fill(0.0)
        self.os2_idx.fill(0)
        self.tp_up1_hist.fill(0.0)
        self.tp_up2_hist.fill(0.0)
        self.tp_idx.fill(0)
        self.dly_buf.fill(0.0)
        self.dly_meta[:, 1] = 0
        self.lm_fir_hist.fill(0.0)
        self.lm_fir_state.fill(0)
        self.hm_fir_hist.fill(0.0)
        self.hm_fir_state.fill(0)

        self.lim_delay.fill(0.0)
        self.lim_front.fill(0.0)
        self.lim_back.fill(0.0)
        for slot in range(5):
            hw = int(self.lim_istate[slot, LI_B1_LEN])
            plen = int(self.lim_istate[slot, LI_PEAK_WIN_LEN])
            self.lim_istate[slot, LI_WRITE_IDX] = 0
            self.lim_istate[slot, LI_FRONT_LEN] = plen
            self.lim_istate[slot, LI_BACK_LEN] = 0
            self.lim_istate[slot, LI_WINDOW_STALE] = 0
            self.lim_istate[slot, LI_B1_IDX] = 0
            self.lim_istate[slot, LI_B1_DRIFT] = 0
            self.lim_istate[slot, LI_B1_NON_UNITY] = 0
            self.lim_istate[slot, LI_B2_IDX] = 0
            self.lim_istate[slot, LI_B2_DRIFT] = 0
            self.lim_istate[slot, LI_B2_NON_UNITY] = 0
            self.lim_box1[slot, :hw] = 1.0
            self.lim_box2[slot, :hw] = 1.0
            self.lim_fstate[slot, LF_BACK_MAX] = 0.0
            self.lim_fstate[slot, LF_REL_FAST] = 1.0
            self.lim_fstate[slot, LF_REL_SLOW] = 1.0
            self.lim_fstate[slot, LF_B1_SUM] = float(hw)
            self.lim_fstate[slot, LF_B2_SUM] = float(hw)

        self.final_meta_delay[:, 0] = 0.0
        self.final_meta_delay[:, 1] = 1.0e6

    def snap_controls(self, ctrl: npt.NDArray[np.float64]) -> None:
        """Immediately snap smoothed drive, bass clip, and lookahead ceiling on init/reset."""
        self.f_scalars[FS_SMOOTH_DRIVE] = ctrl[FC_DRIVE_LIN]
        self.f_scalars[FS_SMOOTH_BASS_CLIP] = ctrl[FC_BASS_CLIP_NORM]
        self.f_scalars[FS_SMOOTH_GOV_LM] = 1.0
        self.f_scalars[FS_SMOOTH_GOV_HM] = 1.0
        self.f_scalars[FS_SMOOTH_GOV_H] = 1.0
        init_ceil = ctrl[FC_CEILING_LIN] if ctrl[FC_LIMITER_ENABLED] != 0.0 else 1.0e6
        self.final_meta_delay[:, 1] = init_ceil
        clip_en = ctrl[FC_CLIP_ENABLED] != 0.0
        if clip_en and self.f_ints[FI_CLIP_WAS_ENABLED] == 0:
            _replay_split_clippers(
                self.hb1_pairs,
                self.hb1_pairs2,
                self.hb2_pairs,
                self.hb2_pairs2,
                self.h_noop_wings,
                float(self.f_scalars[FS_H_NOOP_CENTER]),
                float(self.f_scalars[FS_UP4_L1_BOUND]),
                self.dly_buf,
                self.dly_meta,
                self.os2_up_hist,
                self.os2_down_dly,
                self.os2_down_conv,
                self.os2_idx,
                self.os4_up1_hist,
                self.os4_up2_hist,
                self.os4_d2_dly,
                self.os4_d2_conv,
                self.os4_d1_dly,
                self.os4_d1_conv,
                self.os4_idx,
                self.os4_win,
            )
        self.f_ints[FI_CLIP_WAS_ENABLED] = 1 if clip_en else 0

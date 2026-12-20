"""Double-precision Numba-JIT biquad filters, phase rotator, and LR4 crossovers.

Exact mathematical parity with the Rust SIMD ``biquad.rs`` core:
- Specialized 2- and 3-multiply DF2T kernels for Butterworth LP2/HP2, 1st/2nd-order
  allpasses, and ITU-R BS.1770-4 RLB high-pass filters.
- Exact bilinear identity ``HP4(z) == AP2(z) - LP4(z)`` for every Linkwitz-Riley
  4th-order split (3 biquads instead of 4 with shared coefficients).
- Flat NumPy ``float64`` state arrays so all sample loops run allocation-free inside
  ``@njit(nogil=True)`` kernels.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from ._jit import njit

NUM_BANDS = 7
CROSSOVER_FREQS_HZ: tuple[float, ...] = (60.0, 150.0, 400.0, 1200.0, 3500.0, 9000.0)
_FRAC_1_SQRT_2 = math.sqrt(0.5)
_PI = math.pi
_TWO_PI = 2.0 * math.pi


# ============================================================================
# Coefficient Designers (callable both from Python and inside @njit kernels)
# ============================================================================


@njit(cache=True)
def clamp_freq(fs: float, fc: float) -> float:
    """Clamp cutoff frequency safely below Nyquist."""
    hi = fs * 0.46
    if fc < 5.0:
        return 5.0
    if fc > hi:
        return hi
    return fc


@njit(cache=True)
def biquad_butterworth_lp(fs: float, fc: float) -> tuple[float, float, float, float, float]:
    """Design 2nd-order Butterworth low-pass coefficients ``(b0, b1, b2, a1, a2)``."""
    fc_c = clamp_freq(fs, fc)
    w0 = _TWO_PI * fc_c / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    alpha = sin_w0 / (2.0 * _FRAC_1_SQRT_2)
    inv_a0 = 1.0 / (1.0 + alpha)
    b0 = ((1.0 - cos_w0) * 0.5) * inv_a0
    return (
        b0,
        (1.0 - cos_w0) * inv_a0,
        b0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha) * inv_a0,
    )


@njit(cache=True)
def biquad_highpass_q(fs: float, fc: float, q: float) -> tuple[float, float, float, float, float]:
    """Design 2nd-order high-pass filter with configurable Q."""
    fc_c = clamp_freq(fs, fc)
    w0 = _TWO_PI * fc_c / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    q_c = max(0.1, q)
    alpha = sin_w0 / (2.0 * q_c)
    inv_a0 = 1.0 / (1.0 + alpha)
    b0 = ((1.0 + cos_w0) * 0.5) * inv_a0
    return (
        b0,
        (-(1.0 + cos_w0)) * inv_a0,
        b0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha) * inv_a0,
    )


@njit(cache=True)
def biquad_butterworth_hp(fs: float, fc: float) -> tuple[float, float, float, float, float]:
    """Design 2nd-order Butterworth high-pass coefficients ``(b0, b1, b2, a1, a2)``."""
    return biquad_highpass_q(fs, fc, _FRAC_1_SQRT_2)


@njit(cache=True)
def biquad_allpass_1st_c(fs: float, fc: float) -> float:
    """Design 1st-order allpass coefficient ``c`` for stream phase rotation."""
    fc_c = clamp_freq(fs, fc)
    t = math.tan(_PI * fc_c / fs)
    return (t - 1.0) / (t + 1.0)


@njit(cache=True)
def biquad_allpass_2nd(fs: float, fc: float, q: float) -> tuple[float, float, float, float, float]:
    """Design 2nd-order allpass filter coefficients ``(b0, b1, b2, a1, a2)``."""
    fc_c = clamp_freq(fs, fc)
    w0 = _TWO_PI * fc_c / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    q_c = max(0.1, q)
    alpha = sin_w0 / (2.0 * q_c)
    inv_a0 = 1.0 / (1.0 + alpha)
    return (
        (1.0 - alpha) * inv_a0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 + alpha) * inv_a0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha) * inv_a0,
    )


@njit(cache=True)
def biquad_peaking_eq(
    fs: float, fc: float, q: float, gain_db: float
) -> tuple[float, float, float, float, float]:
    """Design RBJ Audio EQ Cookbook peaking filter."""
    if abs(gain_db) < 1e-4:
        return (1.0, 0.0, 0.0, 0.0, 0.0)
    fc_c = clamp_freq(fs, fc)
    a = 10.0 ** (gain_db / 40.0)
    w0 = _TWO_PI * fc_c / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    q_c = max(0.15, q)
    alpha = sin_w0 / (2.0 * q_c)
    inv_a0 = 1.0 / (1.0 + alpha / a)
    return (
        (1.0 + alpha * a) * inv_a0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha * a) * inv_a0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha / a) * inv_a0,
    )


@njit(cache=True)
def biquad_low_shelf(
    fs: float, fc: float, slope: float, gain_db: float
) -> tuple[float, float, float, float, float]:
    """Design RBJ Audio EQ Cookbook low-shelf filter."""
    if abs(gain_db) < 1e-4:
        return (1.0, 0.0, 0.0, 0.0, 0.0)
    fc_c = clamp_freq(fs, fc)
    a = 10.0 ** (gain_db / 40.0)
    w0 = _TWO_PI * fc_c / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    s = 0.2 if slope < 0.2 else (min(slope, 2.0))
    rad = (a + 1.0 / a) * (1.0 / s - 1.0) + 2.0
    rad = max(rad, 0.01)
    alpha = (sin_w0 * 0.5) * math.sqrt(rad)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha
    a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    inv_a0 = 1.0 / a0
    return (
        (a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
        (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0,
        (a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
        (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0,
        ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
    )


@njit(cache=True)
def biquad_high_shelf(
    fs: float, fc: float, slope: float, gain_db: float
) -> tuple[float, float, float, float, float]:
    """Design RBJ Audio EQ Cookbook high-shelf filter."""
    if abs(gain_db) < 1e-4:
        return (1.0, 0.0, 0.0, 0.0, 0.0)
    fc_c = clamp_freq(fs, fc)
    a = 10.0 ** (gain_db / 40.0)
    w0 = _TWO_PI * fc_c / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    s = 0.2 if slope < 0.2 else (min(slope, 2.0))
    rad = (a + 1.0 / a) * (1.0 / s - 1.0) + 2.0
    rad = max(rad, 0.01)
    alpha = (sin_w0 * 0.5) * math.sqrt(rad)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    inv_a0 = 1.0 / a0
    return (
        (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
        (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0,
        (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
        (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0,
        ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
    )


@njit(cache=True)
def biquad_bs1770_high_shelf(fs: float) -> tuple[float, float, float, float, float]:
    """Design exact ITU-R BS.1770-4 Stage 1 K-weighting high-shelf pre-filter."""
    fs_c = max(8000.0, fs)
    f0 = 1681.974450955533
    g_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(_PI * f0 / fs_c)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh**0.4996667741545416
    k2 = k * k
    k_over_q = k / q
    inv_a0 = 1.0 / (1.0 + k_over_q + k2)
    return (
        (vh + vb * k_over_q + k2) * inv_a0,
        2.0 * (k2 - vh) * inv_a0,
        (vh - vb * k_over_q + k2) * inv_a0,
        2.0 * (k2 - 1.0) * inv_a0,
        (1.0 - k_over_q + k2) * inv_a0,
    )


@njit(cache=True)
def biquad_bs1770_rlb_hp_a(fs: float) -> tuple[float, float]:
    """Design exact ITU-R BS.1770-4 Stage 2 RLB high-pass poles ``(a1, a2)``."""
    fs_c = max(8000.0, fs)
    f0 = 38.13547087602444
    q = 0.5003270373238773
    k = math.tan(_PI * f0 / fs_c)
    k2 = k * k
    k_over_q = k / q
    inv_a0 = 1.0 / (1.0 + k_over_q + k2)
    return (
        2.0 * (k2 - 1.0) * inv_a0,
        (1.0 - k_over_q + k2) * inv_a0,
    )


@njit(cache=True)
def lr4_coeffs(fs: float, fc: float) -> tuple[float, float, float]:
    """Design shared Butterworth LP2 + matching AP2 coefficients ``(b0_lp, a1, a2)``."""
    fc_c = clamp_freq(fs, fc)
    w0 = _TWO_PI * fc_c / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    alpha = sin_w0 / (2.0 * _FRAC_1_SQRT_2)
    inv_a0 = 1.0 / (1.0 + alpha)
    return (
        ((1.0 - cos_w0) * 0.5) * inv_a0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha) * inv_a0,
    )


@njit(cache=True)
def hp2_coeffs(fs: float, fc: float) -> tuple[float, float, float]:
    """Design 2nd-order Butterworth HP2 coefficients ``(b0_hp, a1, a2)``."""
    fc_c = clamp_freq(fs, fc)
    w0 = _TWO_PI * fc_c / fs
    sin_w0 = math.sin(w0)
    cos_w0 = math.cos(w0)
    alpha = sin_w0 / (2.0 * _FRAC_1_SQRT_2)
    inv_a0 = 1.0 / (1.0 + alpha)
    return (
        ((1.0 + cos_w0) * 0.5) * inv_a0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha) * inv_a0,
    )


# ============================================================================
# Core @njit Stereo DF2T Filter Kernels (state layout: float64[N, 4] = z1L, z1R, z2L, z2R)
# ============================================================================


@njit(cache=True)
def flush_denormal(x: float) -> float:
    """Flush tiny subnormal values to zero at block rate."""
    if abs(x) < 1e-24:
        return 0.0
    return x


@njit(cache=True)
def flush_state_array(st: npt.NDArray[np.float64]) -> None:
    """Flush denormals across an entire 2D stereo biquad state table."""
    n = st.shape[0]
    m = st.shape[1]
    for i in range(n):
        for j in range(m):
            v = st[i, j]
            if abs(v) < 1e-24:
                st[i, j] = 0.0


@njit(cache=True, inline="always", error_model="numpy", fastmath={"contract", "nsz"})
def tick_biquad(
    st: npt.NDArray[np.float64],
    idx: int,
    xl: float,
    xr: float,
    b0: float,
    b1: float,
    b2: float,
    a1: float,
    a2: float,
) -> tuple[float, float]:
    """Process one stereo sample through a generic DF2T biquad at slot ``idx``."""
    yl = b0 * xl + st[idx, 0]
    st[idx, 0] = b1 * xl - a1 * yl + st[idx, 2]
    st[idx, 2] = b2 * xl - a2 * yl

    yr = b0 * xr + st[idx, 1]
    st[idx, 1] = b1 * xr - a1 * yr + st[idx, 3]
    st[idx, 3] = b2 * xr - a2 * yr
    return yl, yr


@njit(cache=True, inline="always", error_model="numpy", fastmath={"contract", "nsz"})
def tick_lp2(
    st: npt.NDArray[np.float64],
    idx: int,
    xl: float,
    xr: float,
    b0: float,
    a1: float,
    a2: float,
) -> tuple[float, float]:
    """3-multiply stereo Butterworth LP2 (``b0 == b2``, ``b1 == 2*b0``)."""
    bxl = b0 * xl
    yl = bxl + st[idx, 0]
    st[idx, 0] = (bxl + bxl) - a1 * yl + st[idx, 2]
    st[idx, 2] = bxl - a2 * yl

    bxr = b0 * xr
    yr = bxr + st[idx, 1]
    st[idx, 1] = (bxr + bxr) - a1 * yr + st[idx, 3]
    st[idx, 3] = bxr - a2 * yr
    return yl, yr


@njit(cache=True, inline="always", error_model="numpy", fastmath={"contract", "nsz"})
def tick_hp2(
    st: npt.NDArray[np.float64],
    idx: int,
    xl: float,
    xr: float,
    b0: float,
    a1: float,
    a2: float,
) -> tuple[float, float]:
    """3-multiply stereo Butterworth HP2 (``b0 == b2``, ``b1 == -2*b0``)."""
    bxl = b0 * xl
    yl = bxl + st[idx, 0]
    st[idx, 0] = st[idx, 2] - (bxl + bxl) - a1 * yl
    st[idx, 2] = bxl - a2 * yl

    bxr = b0 * xr
    yr = bxr + st[idx, 1]
    st[idx, 1] = st[idx, 3] - (bxr + bxr) - a1 * yr
    st[idx, 3] = bxr - a2 * yr
    return yl, yr


@njit(cache=True, inline="always", error_model="numpy", fastmath={"contract", "nsz"})
def tick_ap2(
    st: npt.NDArray[np.float64],
    idx: int,
    xl: float,
    xr: float,
    a1: float,
    a2: float,
) -> tuple[float, float]:
    """3-multiply stereo 2nd-order allpass (``b0 == a2``, ``b1 == a1``, ``b2 == 1``)."""
    yl = a2 * xl + st[idx, 0]
    st[idx, 0] = a1 * (xl - yl) + st[idx, 2]
    st[idx, 2] = xl - a2 * yl

    yr = a2 * xr + st[idx, 1]
    st[idx, 1] = a1 * (xr - yr) + st[idx, 3]
    st[idx, 3] = xr - a2 * yr
    return yl, yr


@njit(cache=True, inline="always", error_model="numpy", fastmath={"contract", "nsz"})
def tick_ap1(
    z1: npt.NDArray[np.float64],
    idx: int,
    xl: float,
    xr: float,
    c: float,
) -> tuple[float, float]:
    """2-multiply stereo 1st-order allpass (``b0 == a1 == c``, ``b1 == 1``)."""
    yl = c * xl + z1[idx, 0]
    z1[idx, 0] = xl - c * yl
    yr = c * xr + z1[idx, 1]
    z1[idx, 1] = xr - c * yr
    return yl, yr


@njit(cache=True, inline="always", error_model="numpy", fastmath={"contract", "nsz"})
def tick_rlb_hp2(
    st: npt.NDArray[np.float64],
    idx: int,
    xl: float,
    xr: float,
    a1: float,
    a2: float,
) -> tuple[float, float]:
    """2-multiply BS.1770-4 Stage 2 RLB high-pass (``b0=1, b1=-2, b2=1``)."""
    yl = xl + st[idx, 0]
    st[idx, 0] = st[idx, 2] - (xl + xl) - a1 * yl
    st[idx, 2] = xl - a2 * yl

    yr = xr + st[idx, 1]
    st[idx, 1] = st[idx, 3] - (xr + xr) - a1 * yr
    st[idx, 3] = xr - a2 * yr
    return yl, yr


@njit(cache=True, inline="always", error_model="numpy")
def tick_lr4_split(
    st: npt.NDArray[np.float64],
    base: int,
    xl: float,
    xr: float,
    b0: float,
    a1: float,
    a2: float,
) -> tuple[float, float, float, float]:
    """Evaluate LR4 split ``(low_l, low_r, high_l, high_r)`` using 3 state slots starting at ``base``."""
    l1l, l1r = tick_lp2(st, base, xl, xr, b0, a1, a2)
    apl, apr = tick_ap2(st, base + 2, xl, xr, a1, a2)
    lol, lor = tick_lp2(st, base + 1, l1l, l1r, b0, a1, a2)
    return lol, lor, apl - lol, apr - lor


@njit(cache=True, inline="always", error_model="numpy")
def tick_lr4_split_lp_ap(
    st: npt.NDArray[np.float64],
    base: int,
    xl: float,
    xr: float,
    b0: float,
    a1: float,
    a2: float,
) -> tuple[float, float, float, float]:
    """Evaluate ``(LP4_l, LP4_r, AP2_l, AP2_r)`` using 3 state slots starting at ``base``."""
    l1l, l1r = tick_lp2(st, base, xl, xr, b0, a1, a2)
    apl, apr = tick_ap2(st, base + 2, xl, xr, a1, a2)
    lol, lor = tick_lp2(st, base + 1, l1l, l1r, b0, a1, a2)
    return lol, lor, apl, apr


@njit(cache=True, inline="always", error_model="numpy")
def tick_lr4_lowpass(
    st: npt.NDArray[np.float64],
    base: int,
    xl: float,
    xr: float,
    b0: float,
    a1: float,
    a2: float,
) -> tuple[float, float]:
    """Evaluate LR4 low-pass using 2 state slots starting at ``base``."""
    s1l, s1r = tick_lp2(st, base, xl, xr, b0, a1, a2)
    return tick_lp2(st, base + 1, s1l, s1r, b0, a1, a2)


@njit(cache=True, inline="always", error_model="numpy")
def tick_mono_bass(
    ap_st: npt.NDArray[np.float64],
    ap_idx: int,
    side_st: npt.NDArray[np.float64],
    xl: float,
    xr: float,
    b0: float,
    a1: float,
    a2: float,
    mono_mix: float,
) -> tuple[float, float]:
    """Phase-exact Stage 3 Mono-Bass filter (``AP2(L,R) -/+ mix * LP4_mono(0.5*(L-R))``)."""
    apl, apr = tick_ap2(ap_st, ap_idx, xl, xr, a1, a2)

    s = 0.5 * (xl - xr)
    bs1 = b0 * s
    y1 = bs1 + side_st[0]
    side_st[0] = (bs1 + bs1) - a1 * y1 + side_st[1]
    side_st[1] = bs1 - a2 * y1

    bs2 = b0 * y1
    low_s = bs2 + side_st[2]
    side_st[2] = (bs2 + bs2) - a1 * low_s + side_st[3]
    side_st[3] = bs2 - a2 * low_s

    d = mono_mix * low_s
    return apl - d, apr + d


@njit(cache=True, inline="always", error_model="numpy")
def tick_phase_rotator(
    z1: npt.NDArray[np.float64],
    coeffs: npt.NDArray[np.float64],
    xl: float,
    xr: float,
) -> tuple[float, float]:
    """4-stage cascaded 1st-order allpass phase rotator."""
    xl, xr = tick_ap1(z1, 0, xl, xr, coeffs[0])
    xl, xr = tick_ap1(z1, 1, xl, xr, coeffs[1])
    xl, xr = tick_ap1(z1, 2, xl, xr, coeffs[2])
    return tick_ap1(z1, 3, xl, xr, coeffs[3])


@njit(cache=True, inline="always", error_model="numpy")
def tick_sidechain_weight(
    st: npt.NDArray[np.float64],
    base: int,
    xl: float,
    xr: float,
    hp_b0: float,
    hp_a1: float,
    hp_a2: float,
    sh_b0: float,
    sh_b1: float,
    sh_b2: float,
    sh_a1: float,
    sh_a2: float,
) -> tuple[float, float]:
    """Perceptual sidechain contour: 4th-order HPF + HF shelf (3 state slots at ``base``)."""
    s1l, s1r = tick_hp2(st, base, xl, xr, hp_b0, hp_a1, hp_a2)
    s2l, s2r = tick_hp2(st, base + 1, s1l, s1r, hp_b0, hp_a1, hp_a2)
    return tick_biquad(st, base + 2, s2l, s2r, sh_b0, sh_b1, sh_b2, sh_a1, sh_a2)


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def crossover_3band_block(
    st: npt.NDArray[np.float64],
    base: int,
    c_lo: npt.NDArray[np.float64],
    c_hi: npt.NDArray[np.float64],
    in_buf: npt.NDArray[np.float64],
    out_l: npt.NDArray[np.float64],
    out_r: npt.NDArray[np.float64],
    n: int,
) -> None:
    """Block-level phase-aligned 3-band LR4 crossover (zero per-sample NRT overhead)."""
    lo0, lo1, lo2 = c_lo[0], c_lo[1], c_lo[2]
    hi0, hi1, hi2 = c_hi[0], c_hi[1], c_hi[2]
    b_ap = base + 3
    b_hi = base + 4
    for i in range(n):
        xl = in_buf[i, 0]
        xr = in_buf[i, 1]
        lol, lor, upl, upr = tick_lr4_split(st, base, xl, xr, lo0, lo1, lo2)
        b0l, b0r = tick_ap2(st, b_ap, lol, lor, hi1, hi2)
        b1l, b1r, b2l, b2r = tick_lr4_split(st, b_hi, upl, upr, hi0, hi1, hi2)
        out_l[i, 0] = b0l
        out_r[i, 0] = b0r
        out_l[i, 1] = b1l
        out_r[i, 1] = b1r
        out_l[i, 2] = b2l
        out_r[i, 2] = b2r


@njit(cache=True, error_model="numpy", fastmath={"contract", "nsz"})
def crossover_7band_block(
    st: npt.NDArray[np.float64],
    base: int,
    c6: npt.NDArray[np.float64],
    in_buf: npt.NDArray[np.float64],
    out_l: npt.NDArray[np.float64],
    out_r: npt.NDArray[np.float64],
    n: int,
) -> None:
    """Block-level phase-aligned 7-band LR4 binary-tree crossover (zero per-sample NRT overhead)."""
    c00, c01, c02 = c6[0, 0], c6[0, 1], c6[0, 2]
    c10, c11, c12 = c6[1, 0], c6[1, 1], c6[1, 2]
    c20, c21, c22 = c6[2, 0], c6[2, 1], c6[2, 2]
    c30, c31, c32 = c6[3, 0], c6[3, 1], c6[3, 2]
    c40, c41, c42 = c6[4, 0], c6[4, 1], c6[4, 2]
    c50, c51, c52 = c6[5, 0], c6[5, 1], c6[5, 2]

    for i in range(n):
        xl = in_buf[i, 0]
        xr = in_buf[i, 1]
        low_gl, low_gr, high_gl, high_gr = tick_lr4_split(st, base, xl, xr, c30, c31, c32)

        low_al, low_ar = tick_ap2(st, base + 3, low_gl, low_gr, c41, c42)
        high_al, high_ar = tick_ap2(st, base + 5, high_gl, high_gr, c11, c12)

        low_al, low_ar = tick_ap2(st, base + 4, low_al, low_ar, c51, c52)
        high_al, high_ar = tick_ap2(st, base + 6, high_al, high_ar, c01, c02)

        sub_ll, sub_lr, lm_l, lm_r = tick_lr4_split(st, base + 8, low_al, low_ar, c10, c11, c12)
        high_al, high_ar = tick_ap2(st, base + 7, high_al, high_ar, c21, c22)

        sub_al, sub_ar = tick_ap2(st, base + 11, sub_ll, sub_lr, c21, c22)
        lm_al, lm_ar = tick_ap2(st, base + 12, lm_l, lm_r, c01, c02)
        b4_rl, b4_rr, top_l, top_r = tick_lr4_split(st, base + 19, high_al, high_ar, c40, c41, c42)

        b0l, b0r, b1l, b1r = tick_lr4_split(st, base + 13, sub_al, sub_ar, c00, c01, c02)
        b2l, b2r, b3l, b3r = tick_lr4_split(st, base + 16, lm_al, lm_ar, c20, c21, c22)
        b4l, b4r = tick_ap2(st, base + 22, b4_rl, b4_rr, c51, c52)
        b5l, b5r, b6l, b6r = tick_lr4_split(st, base + 23, top_l, top_r, c50, c51, c52)

        out_l[i, 0] = b0l
        out_r[i, 0] = b0r
        out_l[i, 1] = b1l
        out_r[i, 1] = b1r
        out_l[i, 2] = b2l
        out_r[i, 2] = b2r
        out_l[i, 3] = b3l
        out_r[i, 3] = b3r
        out_l[i, 4] = b4l
        out_r[i, 4] = b4r
        out_l[i, 5] = b5l
        out_r[i, 5] = b5r
        out_l[i, 6] = b6l
        out_r[i, 6] = b6r


def make_phase_rotator_coeffs(fs: float) -> npt.NDArray[np.float64]:
    """Precompute the 4 1st-order allpass phase rotator coefficients."""
    return np.array(
        [
            biquad_allpass_1st_c(fs, 160.0),
            biquad_allpass_1st_c(fs, 320.0),
            biquad_allpass_1st_c(fs, 640.0),
            biquad_allpass_1st_c(fs, 1280.0),
        ],
        dtype=np.float64,
    )


def make_lr4_coeffs_array(fs: float, freqs: tuple[float, ...] | list[float]) -> npt.NDArray[np.float64]:
    """Build a ``(len(freqs), 3)`` array of LR4 ``(b0_lp, a1, a2)`` rows."""
    out = np.empty((len(freqs), 3), dtype=np.float64)
    for i, fc in enumerate(freqs):
        c0, c1, c2 = lr4_coeffs(fs, float(fc))
        out[i, 0] = c0
        out[i, 1] = c1
        out[i, 2] = c2
    return out

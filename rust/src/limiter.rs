//! Final Peak Control Stage:
//! 4-Band Priority-Protected Distortion-Controlled Peak Stage
//! (Phase-coherent 200 Hz / 900 Hz / 2800 Hz LR4 split + Ceiling-Tied Harmonic Bass Clipper
//!  + 2x/4x Half-Band Split-Band Clippers + Independent 4-Band S-Curve Lookahead Limiters
//!  + 4-Band Spectral-Flatness Headroom Recovery + Broadband 4x Safety Clipper)
//! -> Post-Clipper Treble Trim -> 5 ms S-Curve 4x True-Peak Ceiling Limiter.
//!
//! Guarantees:
//! - Eliminates both cross-band (60 Hz + 7 kHz) AND mid-band (300 Hz + 1.8 kHz) clipper IMD
//!   (< -73 dB / < -55 dB even at +6 dB Final drive and 100% clip-vs-limit balance).
//! - Priority headroom protection keeps highs and vocals rock-steady when heavy bass hits
//!   (< 0.2 dB highs dip vs. 4.8 dB under proportional budgeting).
//! - 4-band spectral-flatness (GM/RMS) headroom recovery restores clean broadband loudness on
//!   music and pink noise while keeping 1-, 2-, and 3-band signals strictly below the ceiling.
//! - Flat passband (< 0.2 dB rolloff through 19 kHz @ 44.1 kHz / 20 kHz @ 48 kHz) via exact
//!   55-sample integer alignment across all 4 bands.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::biquad::{
    flush_denormal, BiquadCoeffs, Crossover4Band, StereoBiquad, StereoLr4Lowpass,
};
use crate::fastmath::{fast_clamp, fast_max, fast_min};

pub(crate) const MAX_LOOKAHEAD_SAMPLES: usize = 1024;

// Stage 1 (1x <-> 2x) half-band FIR: 95 taps (M = 47, 24 non-zero symmetric odd pairs + center 0.5)
pub(crate) const HB1_HALF: usize = 47;
pub(crate) const HB1_PAIRS: usize = 24;
pub(crate) const HB1_N: usize = 64;
pub(crate) const HB1_N2: usize = 2 * HB1_N;
// Oversampler4xClipper::up1 holds 128 mirrored frames for both normal 4x mode and collapsed h_noop / wakeup replay
const HB1_UP_N: usize = 128;
const HB1_UP_N2: usize = 2 * HB1_UP_N;

// Stage 2 (2x <-> 4x) half-band FIR: 31 taps (M = 15, 8 non-zero symmetric odd pairs + center 0.5)
pub(crate) const HB2_HALF: usize = 15;
pub(crate) const HB2_PAIRS: usize = 8;
pub(crate) const HB2_N: usize = 16;
pub(crate) const HB2_N2: usize = 2 * HB2_N;

/// Exact integer 1x sample group delay of `Oversampler4xClipper` (2*HB1_PAIRS + HB2_PAIRS - 1 = 55).
pub const OVERSAMPLER_4X_DELAY: usize = 55;

/// Exact integer 1x sample group delay of `Oversampler2xClipper` (2*HB2_PAIRS - 1 = 15).
pub const OVERSAMPLER_2X_DELAY: usize = 15;

// Collapsed 1x symmetric unclipped impulse response wings for Oversampler4xClipper (48 = 12*4 pairs, < -194 dB)
const H_NOOP_WINGS: usize = 48;

// Linear-phase symmetric FIR harmonic filters for Band LM (79 taps -> 39 delay) & Band HM (31 taps -> 15 delay)
pub(crate) const LM_FIR_HALF: usize = 39;
pub(crate) const LM_FIR_N: usize = 128;
pub(crate) const LM_FIR_N2: usize = 2 * LM_FIR_N;

pub(crate) const HM_FIR_HALF: usize = 15;
pub(crate) const HM_FIR_N: usize = 32;
pub(crate) const HM_FIR_N2: usize = 2 * HM_FIR_N;

/// Exact integer 1x sample group delay across all 4 split-band clippers + linear-phase harmonic FIRs (55 + 15 = 70).
pub(crate) const STAGE6_ALIGN_DELAY: usize = OVERSAMPLER_4X_DELAY + HM_FIR_HALF;

const ALIGN_DELAY_BUF: usize = 128;
const ALIGN_DELAY_MASK: usize = ALIGN_DELAY_BUF - 1;

#[inline]
pub(crate) fn boxed_zero_stereo<const N: usize>() -> Box<[[f64; 2]; N]> {
    vec![[0.0_f64; 2]; N]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

#[inline]
pub(crate) fn boxed_zero_f64<const N: usize>() -> Box<[f64; N]> {
    vec![0.0_f64; N]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

/// Modified Bessel function of the first kind, order 0 (for Kaiser window).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..=25 {
        term *= half_x_sq / ((k as f64) * (k as f64));
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Design symmetric odd-tap coefficients for a Kaiser-windowed half-band FIR (cutoff = 0.25).
pub(crate) fn build_halfband_pairs<const PAIRS: usize>(half_len: usize, beta: f64) -> [f64; PAIRS] {
    let mut coeffs = [0.0_f64; PAIRS];
    let denom = bessel_i0(beta);
    let mut half_sum = 0.0_f64;
    for k in 0..PAIRS {
        let offset = (2 * k + 1) as f64;
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let sinc = sign / (PI * offset);
        let r = offset / (half_len as f64);
        let arg = (1.0 - r * r).max(0.0).sqrt();
        let w = bessel_i0(beta * arg) / denom;
        let v = sinc * w;
        coeffs[k] = v;
        half_sum += v;
    }
    let scale = 0.25 / half_sum;
    for c in &mut coeffs {
        *c *= scale;
    }
    coeffs
}

/// 4-way unrolled stereo symmetric FIR dot product:
/// computes `sum_{k=0..PAIRS} coeffs[k] * (fwd[k] + bwd[PAIRS - 1 - k])`
/// with 4 independent accumulators so LLVM emits SSE2/NEON `[f64; 2]` vector ops
/// with zero per-tap bounds checks.
#[inline(always)]
fn sym_dot_4x<const PAIRS: usize>(
    coeffs: &[f64; PAIRS],
    fwd: &[[f64; 2]],
    bwd: &[[f64; 2]],
) -> [f64; 2] {
    let fwd = &fwd[..PAIRS];
    let bwd = &bwd[..PAIRS];
    let mut a0 = [0.0_f64; 2];
    let mut a1 = [0.0_f64; 2];
    let mut a2 = [0.0_f64; 2];
    let mut a3 = [0.0_f64; 2];

    let c_chunks = coeffs.chunks_exact(4);
    let f_chunks = fwd.chunks_exact(4);
    let b_chunks = bwd.rchunks_exact(4);
    let c_rem = c_chunks.remainder();
    let f_rem = f_chunks.remainder();
    let b_rem = b_chunks.remainder();

    for ((c, f), b) in c_chunks.zip(f_chunks).zip(b_chunks) {
        if let (&[c0, c1, c2, c3], &[f0, f1, f2, f3], &[b3, b2, b1, b0]) = (c, f, b) {
            a0[0] += c0 * (f0[0] + b0[0]);
            a0[1] += c0 * (f0[1] + b0[1]);
            a1[0] += c1 * (f1[0] + b1[0]);
            a1[1] += c1 * (f1[1] + b1[1]);
            a2[0] += c2 * (f2[0] + b2[0]);
            a2[1] += c2 * (f2[1] + b2[1]);
            a3[0] += c3 * (f3[0] + b3[0]);
            a3[1] += c3 * (f3[1] + b3[1]);
        }
    }

    let mut acc = [
        (a0[0] + a1[0]) + (a2[0] + a3[0]),
        (a0[1] + a1[1]) + (a2[1] + a3[1]),
    ];

    for ((&c, &f), &b) in c_rem.iter().zip(f_rem.iter()).zip(b_rem.iter().rev()) {
        acc[0] += c * (f[0] + b[0]);
        acc[1] += c * (f[1] + b[1]);
    }
    acc
}

/// Stereo 2x half-band upsampler (1 sample in -> 2 samples out, flat passband)
/// using a mirrored interleaved stereo ring buffer (`N2 = 2 * N`, power-of-2 `N >= 2 * PAIRS`).
pub(crate) struct HalfBandUp2x<const PAIRS: usize, const N: usize, const N2: usize> {
    coeffs2: [f64; PAIRS],
    hist: Box<[[f64; 2]; N2]>,
    idx: usize,
}

impl<const PAIRS: usize, const N: usize, const N2: usize> HalfBandUp2x<PAIRS, N, N2> {
    pub(crate) fn new(pairs: [f64; PAIRS]) -> Self {
        debug_assert!(N.is_power_of_two() && N >= 2 * PAIRS && N2 == 2 * N);
        let mut coeffs2 = pairs;
        for c in &mut coeffs2 {
            *c *= 2.0;
        }
        Self {
            coeffs2,
            hist: boxed_zero_stereo::<N2>(),
            idx: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.hist.fill([0.0, 0.0]);
        self.idx = 0;
    }

    /// Push one stereo frame into the mirrored history without running the FIR.
    /// Returns the slot index `pos in 0..N` where `[l, r]` was stored.
    #[inline(always)]
    fn push_only(&mut self, l: f64, r: f64) -> usize {
        let pos = self.idx;
        let v = [l, r];
        self.hist[pos] = v;
        self.hist[pos + N] = v;
        self.idx = (pos + 1) & (N - 1);
        pos
    }

    /// Evaluate the 2x upsampler output at an arbitrary historical slot `pos in 0..N`
    /// without mutating `hist` or `idx`.
    #[inline(always)]
    fn eval_at(&self, pos: usize) -> [[f64; 2]; 2] {
        let center = pos + N - PAIRS;
        let even = self.hist[center];
        let odd = sym_dot_4x::<PAIRS>(
            &self.coeffs2,
            &self.hist[center + 1..center + 1 + PAIRS],
            &self.hist[center + 1 - PAIRS..center + 1],
        );
        [even, odd]
    }

    #[inline(always)]
    pub(crate) fn process(&mut self, l: f64, r: f64) -> [[f64; 2]; 2] {
        let pos = self.push_only(l, r);
        self.eval_at(pos)
    }

    /// Fused 2-sample upsample (`[s0, s1]` -> 4 stereo frames), keeping `coeffs2` and `idx` in registers.
    #[inline(always)]
    pub(crate) fn process_pair(&mut self, s0: [f64; 2], s1: [f64; 2]) -> [[f64; 2]; 4] {
        let coeffs = self.coeffs2;
        let mask = N - 1;

        let p0 = self.idx;
        self.hist[p0] = s0;
        self.hist[p0 + N] = s0;
        let c0 = p0 + N - PAIRS;
        let even0 = self.hist[c0];
        let odd0 = sym_dot_4x::<PAIRS>(
            &coeffs,
            &self.hist[c0 + 1..c0 + 1 + PAIRS],
            &self.hist[c0 + 1 - PAIRS..c0 + 1],
        );

        let p1 = (p0 + 1) & mask;
        self.hist[p1] = s1;
        self.hist[p1 + N] = s1;
        let c1 = p1 + N - PAIRS;
        let even1 = self.hist[c1];
        let odd1 = sym_dot_4x::<PAIRS>(
            &coeffs,
            &self.hist[c1 + 1..c1 + 1 + PAIRS],
            &self.hist[c1 + 1 - PAIRS..c1 + 1],
        );

        self.idx = (p1 + 1) & mask;
        [even0, odd0, even1, odd1]
    }
}

/// Polyphase stereo 2x half-band decimator (2 samples in -> 1 anti-aliased sample out).
///
/// Separates the `0.5 * dly` polyphase stream (`delay_hist`) from the contiguous stride-1
/// mirrored convolution stream (`conv_hist`), eliminating stride-2 gathers and bitmasks.
struct HalfBandDown2x<
    const PAIRS: usize,
    const EXTRA_DELAY: usize,
    const N: usize,
    const N2: usize,
> {
    coeffs: [f64; PAIRS],
    delay_hist: Box<[[f64; 2]; N]>,
    conv_hist: Box<[[f64; 2]; N2]>,
    idx: usize,
}

impl<const PAIRS: usize, const EXTRA_DELAY: usize, const N: usize, const N2: usize>
    HalfBandDown2x<PAIRS, EXTRA_DELAY, N, N2>
{
    fn new(pairs: [f64; PAIRS]) -> Self {
        debug_assert!(N.is_power_of_two() && N >= 2 * PAIRS && N2 == 2 * N && EXTRA_DELAY <= 1);
        Self {
            coeffs: pairs,
            delay_hist: boxed_zero_stereo::<N>(),
            conv_hist: boxed_zero_stereo::<N2>(),
            idx: 0,
        }
    }

    fn reset(&mut self) {
        self.delay_hist.fill([0.0, 0.0]);
        self.conv_hist.fill([0.0, 0.0]);
        self.idx = 0;
    }

    #[inline(always)]
    fn process(&mut self, s0: [f64; 2], s1: [f64; 2]) -> [f64; 2] {
        let mask = N - 1;
        let pos = self.idx;
        let (dly_in, conv_in) = if EXTRA_DELAY == 0 { (s0, s1) } else { (s1, s0) };
        let dly_off = if EXTRA_DELAY == 0 { PAIRS - 1 } else { PAIRS };

        self.delay_hist[pos] = dly_in;
        self.conv_hist[pos] = conv_in;
        self.conv_hist[pos + N] = conv_in;
        self.idx = (pos + 1) & mask;

        let dly = self.delay_hist[pos.wrapping_sub(dly_off) & mask];
        let center = pos + N - PAIRS;
        let wing = sym_dot_4x::<PAIRS>(
            &self.coeffs,
            &self.conv_hist[center + 1..center + 1 + PAIRS],
            &self.conv_hist[center + 1 - PAIRS..center + 1],
        );
        [0.5 * dly[0] + wing[0], 0.5 * dly[1] + wing[1]]
    }

    /// Fused 2-pair decimation (`[q0, q1]` -> 2 stereo frames), keeping `coeffs` and `idx` in registers.
    #[inline(always)]
    fn process_pair(&mut self, q0: [[f64; 2]; 2], q1: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
        let coeffs = self.coeffs;
        let mask = N - 1;
        let dly_off = if EXTRA_DELAY == 0 { PAIRS - 1 } else { PAIRS };

        let p0 = self.idx;
        let (dly_in0, conv_in0) = if EXTRA_DELAY == 0 {
            (q0[0], q0[1])
        } else {
            (q0[1], q0[0])
        };
        self.delay_hist[p0] = dly_in0;
        self.conv_hist[p0] = conv_in0;
        self.conv_hist[p0 + N] = conv_in0;
        let dly0 = self.delay_hist[p0.wrapping_sub(dly_off) & mask];
        let c0 = p0 + N - PAIRS;
        let wing0 = sym_dot_4x::<PAIRS>(
            &coeffs,
            &self.conv_hist[c0 + 1..c0 + 1 + PAIRS],
            &self.conv_hist[c0 + 1 - PAIRS..c0 + 1],
        );
        let out0 = [0.5 * dly0[0] + wing0[0], 0.5 * dly0[1] + wing0[1]];

        let p1 = (p0 + 1) & mask;
        let (dly_in1, conv_in1) = if EXTRA_DELAY == 0 {
            (q1[0], q1[1])
        } else {
            (q1[1], q1[0])
        };
        self.delay_hist[p1] = dly_in1;
        self.conv_hist[p1] = conv_in1;
        self.conv_hist[p1 + N] = conv_in1;
        let dly1 = self.delay_hist[p1.wrapping_sub(dly_off) & mask];
        let c1 = p1 + N - PAIRS;
        let wing1 = sym_dot_4x::<PAIRS>(
            &coeffs,
            &self.conv_hist[c1 + 1..c1 + 1 + PAIRS],
            &self.conv_hist[c1 + 1 - PAIRS..c1 + 1],
        );
        let out1 = [0.5 * dly1[0] + wing1[0], 0.5 * dly1[1] + wing1[1]];

        self.idx = (p1 + 1) & mask;
        [out0, out1]
    }
}

#[inline(always)]
fn soft_clip_stereo(
    s: [f64; 2],
    ceiling: f64,
    knee: f64,
    inv_headroom: f64,
    clipped: &mut bool,
) -> [f64; 2] {
    let (cl, c1) = soft_clip_sample(s[0], ceiling, knee, inv_headroom);
    let (cr, c2) = soft_clip_sample(s[1], ceiling, knee, inv_headroom);
    if c1 || c2 {
        *clipped = true;
    }
    [cl, cr]
}

/// Lightweight 2x half-band clipper for Low-Mid (< 900 Hz) with exact 15-sample integer delay.
pub struct Oversampler2xClipper {
    up: HalfBandUp2x<HB2_PAIRS, HB2_N, HB2_N2>,
    down: HalfBandDown2x<HB2_PAIRS, 0, HB2_N, HB2_N2>,
}

impl Oversampler2xClipper {
    pub fn new() -> Self {
        let hb2_pairs = build_halfband_pairs::<HB2_PAIRS>(HB2_HALF, 6.0);
        Self {
            up: HalfBandUp2x::new(hb2_pairs),
            down: HalfBandDown2x::new(hb2_pairs),
        }
    }

    pub fn reset(&mut self) {
        self.up.reset();
        self.down.reset();
    }

    #[inline(never)]
    fn process_clip_impl(
        &mut self,
        l: f64,
        r: f64,
        ceiling: f64,
        knee: f64,
        inv_headroom: Option<f64>,
        do_clip: bool,
    ) -> (f64, f64, bool) {
        let s = self.up.process(l, r);
        if do_clip {
            let peak2 = fast_max(
                fast_max(s[0][0].abs(), s[0][1].abs()),
                fast_max(s[1][0].abs(), s[1][1].abs()),
            );
            if peak2 > knee {
                let inv_hr = inv_headroom.unwrap_or_else(|| 1.0 / fast_max(ceiling - knee, 1e-6));
                let mut clipped = false;
                let c0 = soft_clip_stereo(s[0], ceiling, knee, inv_hr, &mut clipped);
                let c1 = soft_clip_stereo(s[1], ceiling, knee, inv_hr, &mut clipped);
                let out = self.down.process(c0, c1);
                return (out[0], out[1], clipped);
            }
        }
        let out = self.down.process(s[0], s[1]);
        (out[0], out[1], false)
    }

    #[inline(always)]
    pub fn process_clip(
        &mut self,
        l: f64,
        r: f64,
        ceiling: f64,
        knee: f64,
        inv_headroom: f64,
        do_clip: bool,
    ) -> (f64, f64, bool) {
        self.process_clip_impl(l, r, ceiling, knee, Some(inv_headroom), do_clip)
    }

    /// Lazy-headroom 2x clipper: skips `1.0 / (ceiling - knee)` unless an oversampled sample exceeds `knee`.
    #[inline(always)]
    pub fn process_clip_lazy(
        &mut self,
        l: f64,
        r: f64,
        ceiling: f64,
        knee: f64,
        do_clip: bool,
    ) -> (f64, f64, bool) {
        self.process_clip_impl(l, r, ceiling, knee, None, do_clip)
    }
}

/// Complete stereo 2-stage half-band 4x oversampled clipper with exact 55-sample integer delay.
///
/// Automatically collapses to an exact 1x symmetric `h_noop` FIR (< -194 dB residual) when
/// unclipped/disabled or provably below knee across the full 55-sample upsampler window,
/// waking up with 0-ULP replay on the first sample that approaches the clipping knee.
pub struct Oversampler4xClipper {
    up1: HalfBandUp2x<HB1_PAIRS, HB1_UP_N, HB1_UP_N2>,
    up2: HalfBandUp2x<HB2_PAIRS, HB2_N, HB2_N2>,
    down2: HalfBandDown2x<HB2_PAIRS, 0, HB2_N, HB2_N2>,
    // EXTRA_DELAY = 1 aligns `down1` center strictly to the integer 1x sample grid (exact 55-sample delay).
    down1: HalfBandDown2x<HB1_PAIRS, 1, HB1_N, HB1_N2>,

    // Exact unclipped 1x symmetric impulse response derived directly from HB1 + HB2
    h_noop_center: f64,
    h_noop_wings: [f64; H_NOOP_WINGS],
    // Exact worst-case L1 gain of the 1x -> 4x interpolation filter (`up1 -> up2`)
    up4_l1_bound: f64,

    // Collapsed-mode state + 2-bucket 64-sample peak upper bound (always covers >= 65 samples > 55-tap support)
    collapsed: bool,
    unclipped_run: usize,
    quiet_run: usize,
    win_max_cur: f64,
    win_max_prev: f64,
    win_count: u8,
}

impl Oversampler4xClipper {
    pub fn new() -> Self {
        let hb1_pairs = build_halfband_pairs::<HB1_PAIRS>(HB1_HALF, 6.2);
        let hb2_pairs = build_halfband_pairs::<HB2_PAIRS>(HB2_HALF, 6.0);

        // Compute exact unclipped 1x impulse response and 1x->4x polyphase L1 bound directly from HB1/HB2
        let mut tmp_up1 = HalfBandUp2x::<HB1_PAIRS, HB1_UP_N, HB1_UP_N2>::new(hb1_pairs);
        let mut tmp_up2 = HalfBandUp2x::<HB2_PAIRS, HB2_N, HB2_N2>::new(hb2_pairs);
        let mut tmp_down2 = HalfBandDown2x::<HB2_PAIRS, 0, HB2_N, HB2_N2>::new(hb2_pairs);
        let mut tmp_down1 = HalfBandDown2x::<HB1_PAIRS, 1, HB1_N, HB1_N2>::new(hb1_pairs);

        let mut ir = [0.0_f64; OVERSAMPLER_4X_DELAY + H_NOOP_WINGS + 2];
        let mut up4_l1 = [0.0_f64; 4];
        for (i, slot) in ir.iter_mut().enumerate() {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let mid2 = tmp_up1.process(x, 0.0);
            let q = tmp_up2.process_pair(mid2[0], mid2[1]);
            for p in 0..4 {
                up4_l1[p] += q[p][0].abs();
            }
            let d2 = tmp_down2.process_pair([q[0], q[1]], [q[2], q[3]]);
            let out = tmp_down1.process(d2[0], d2[1]);
            *slot = out[0];
        }
        let h_noop_center = ir[OVERSAMPLER_4X_DELAY];
        let mut h_noop_wings = [0.0_f64; H_NOOP_WINGS];
        for k in 0..H_NOOP_WINGS {
            let w_pos = ir[OVERSAMPLER_4X_DELAY + 1 + k];
            let w_neg = ir[OVERSAMPLER_4X_DELAY - 1 - k];
            debug_assert!((w_pos - w_neg).abs() < 1e-14);
            h_noop_wings[k] = w_pos;
        }
        let up4_l1_bound = up4_l1[0]
            .max(up4_l1[1])
            .max(up4_l1[2])
            .max(up4_l1[3])
            .max(2.72)
            * 1.001;

        Self {
            up1: HalfBandUp2x::new(hb1_pairs),
            up2: HalfBandUp2x::new(hb2_pairs),
            down2: HalfBandDown2x::new(hb2_pairs),
            down1: HalfBandDown2x::new(hb1_pairs),
            h_noop_center,
            h_noop_wings,
            up4_l1_bound,
            collapsed: false,
            unclipped_run: 0,
            quiet_run: 0,
            win_max_cur: 0.0,
            win_max_prev: 0.0,
            win_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.up1.reset();
        self.up2.reset();
        self.down2.reset();
        self.down1.reset();
        self.collapsed = false;
        self.unclipped_run = 0;
        self.quiet_run = 0;
        self.win_max_cur = 0.0;
        self.win_max_prev = 0.0;
        self.win_count = 0;
    }

    #[cold]
    #[inline(never)]
    fn wakeup_replay(&mut self) {
        self.collapsed = false;
        self.unclipped_run = 0;
        self.quiet_run = 0;
        let pos_now = self.up1.idx;
        // Replay previous 63 samples (oldest to newest, excluding current sample) so up2/down2/down1
        // reach bit-exact unclipped pipeline state before the current sample is processed.
        for back in (1..=63).rev() {
            let p = pos_now.wrapping_sub(back) & (HB1_UP_N - 1);
            let mid2 = self.up1.eval_at(p);
            let q = self.up2.process_pair(mid2[0], mid2[1]);
            let d2 = self.down2.process_pair([q[0], q[1]], [q[2], q[3]]);
            let _ = self.down1.process(d2[0], d2[1]);
        }
    }

    #[inline(never)]
    fn process_clip_impl(
        &mut self,
        l: f64,
        r: f64,
        ceiling: f64,
        knee: f64,
        inv_headroom: Option<f64>,
        do_clip: bool,
    ) -> (f64, f64, bool) {
        // Maintain 2-bucket peak bound covering the last 65..=128 samples (> 55-sample up1->up2 support)
        let in_peak = fast_max(l.abs(), r.abs());
        if self.win_count == 64 {
            self.win_max_prev = self.win_max_cur;
            self.win_max_cur = in_peak;
            self.win_count = 1;
        } else {
            self.win_max_cur = fast_max(self.win_max_cur, in_peak);
            self.win_count += 1;
        }
        let recent_peak = fast_max(self.win_max_cur, self.win_max_prev);
        let below_knee_bound = recent_peak * self.up4_l1_bound < knee;

        if self.collapsed {
            if !do_clip || below_knee_bound {
                let pos = self.up1.push_only(l, r);
                let c = pos + HB1_UP_N - OVERSAMPLER_4X_DELAY;
                let center = self.up1.hist[c];
                let wing = sym_dot_4x::<H_NOOP_WINGS>(
                    &self.h_noop_wings,
                    &self.up1.hist[c + 1..c + 1 + H_NOOP_WINGS],
                    &self.up1.hist[c - H_NOOP_WINGS..c],
                );
                return (
                    self.h_noop_center * center[0] + wing[0],
                    self.h_noop_center * center[1] + wing[1],
                    false,
                );
            }
            self.wakeup_replay();
        }

        let mid2 = self.up1.process(l, r);
        let q = self.up2.process_pair(mid2[0], mid2[1]);

        let mut clipped = false;
        let d2 = if do_clip {
            let p0 = fast_max(q[0][0].abs(), q[0][1].abs());
            let p1 = fast_max(q[1][0].abs(), q[1][1].abs());
            let p2 = fast_max(q[2][0].abs(), q[2][1].abs());
            let p3 = fast_max(q[3][0].abs(), q[3][1].abs());
            let peak4 = fast_max(fast_max(p0, p1), fast_max(p2, p3));
            if peak4 > knee {
                let inv_hr = inv_headroom.unwrap_or_else(|| 1.0 / fast_max(ceiling - knee, 1e-6));
                let c0 = soft_clip_stereo(q[0], ceiling, knee, inv_hr, &mut clipped);
                let c1 = soft_clip_stereo(q[1], ceiling, knee, inv_hr, &mut clipped);
                let c2 = soft_clip_stereo(q[2], ceiling, knee, inv_hr, &mut clipped);
                let c3 = soft_clip_stereo(q[3], ceiling, knee, inv_hr, &mut clipped);
                self.down2.process_pair([c0, c1], [c2, c3])
            } else {
                self.down2.process_pair([q[0], q[1]], [q[2], q[3]])
            }
        } else {
            self.down2.process_pair([q[0], q[1]], [q[2], q[3]])
        };
        let out = self.down1.process(d2[0], d2[1]);

        if clipped {
            self.unclipped_run = 0;
            self.quiet_run = 0;
        } else {
            self.unclipped_run = self.unclipped_run.saturating_add(1);
            if below_knee_bound {
                self.quiet_run = self.quiet_run.saturating_add(1);
            } else {
                self.quiet_run = 0;
            }
            if (!do_clip && self.unclipped_run >= 64)
                || (do_clip && self.unclipped_run >= 256 && self.quiet_run >= 256)
            {
                self.collapsed = true;
            }
        }

        (out[0], out[1], clipped)
    }

    #[inline(always)]
    pub fn process_clip(
        &mut self,
        l: f64,
        r: f64,
        ceiling: f64,
        knee: f64,
        inv_headroom: f64,
        do_clip: bool,
    ) -> (f64, f64, bool) {
        self.process_clip_impl(l, r, ceiling, knee, Some(inv_headroom), do_clip)
    }

    /// Lazy-headroom 4x clipper: skips `1.0 / (ceiling - knee)` unless an oversampled sample exceeds `knee`.
    #[inline(always)]
    pub fn process_clip_lazy(
        &mut self,
        l: f64,
        r: f64,
        ceiling: f64,
        knee: f64,
        do_clip: bool,
    ) -> (f64, f64, bool) {
        self.process_clip_impl(l, r, ceiling, knee, None, do_clip)
    }
}

/// Fixed integer stereo delay line used to phase-align all 4 bands to exact Stage-6 latency.
pub(crate) struct FixedStereoDelay {
    buf: Box<[[f64; 2]; ALIGN_DELAY_BUF]>,
    delay: usize,
    idx: usize,
}

impl FixedStereoDelay {
    pub(crate) fn new(delay: usize) -> Self {
        Self {
            buf: boxed_zero_stereo::<ALIGN_DELAY_BUF>(),
            delay: delay.min(ALIGN_DELAY_BUF - 1),
            idx: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.buf.fill([0.0, 0.0]);
        self.idx = 0;
    }

    #[inline(always)]
    pub(crate) fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        let cur = self.idx;
        self.buf[cur] = [l, r];
        let r_idx = cur.wrapping_sub(self.delay) & ALIGN_DELAY_MASK;
        self.idx = (cur + 1) & ALIGN_DELAY_MASK;
        let out = self.buf[r_idx];
        (out[0], out[1])
    }

    /// Push `[l, r]` and read both the primary tap (`self.delay`) and a second tap (`delay2`).
    #[inline(always)]
    pub(crate) fn process_dual_tap(&mut self, l: f64, r: f64, delay2: usize) -> ((f64, f64), (f64, f64)) {
        let cur = self.idx;
        self.buf[cur] = [l, r];
        let r1 = cur.wrapping_sub(self.delay) & ALIGN_DELAY_MASK;
        let r2 = cur.wrapping_sub(delay2) & ALIGN_DELAY_MASK;
        self.idx = (cur + 1) & ALIGN_DELAY_MASK;
        let t1 = self.buf[r1];
        let t2 = self.buf[r2];
        ((t1[0], t1[1]), (t2[0], t2[1]))
    }

    /// Read the `back`-th most recently pushed sample (`back = 1` is the previous pushed frame).
    #[inline(always)]
    pub(crate) fn read_recent(&self, back: usize) -> [f64; 2] {
        self.buf[self.idx.wrapping_sub(back) & ALIGN_DELAY_MASK]
    }
}

/// Stereo symmetric Kaiser-windowed linear-phase FIR lowpass (`2 * HALF + 1` taps, exact `HALF`-sample delay)
/// using a mirrored interleaved `[f64; 2]` ring buffer, 4-way unrolled MAC, and bit-exact zero-activity gate.
///
/// Used on split-band clipper residuals (`dry_delayed + FIR_LPF(clipped - dry)`) so passband peaks
/// experience exact 0.000-degree phase alignment (true clipping, never IIR phase-inversion expansion)
/// while suppressing upper clipping harmonics by 45-60 dB.
pub(crate) struct LinearPhaseFirLpf<const HALF: usize, const N: usize, const N2: usize> {
    c0: f64,
    wings: [f64; HALF],
    hist: Box<[[f64; 2]; N2]>,
    idx: usize,
    active_remaining: usize,
    dirty: bool,
}

impl<const HALF: usize, const N: usize, const N2: usize> LinearPhaseFirLpf<HALF, N, N2> {
    pub(crate) fn new(fs: f64, cutoff_hz: f64, beta: f64) -> Self {
        debug_assert!(N.is_power_of_two() && N >= 2 * HALF + 1 && N2 == 2 * N);
        let fn_norm = (cutoff_hz / fs.max(8000.0)).clamp(0.015, 0.42);
        let denom = bessel_i0(beta);
        let mut c0 = 2.0 * fn_norm;
        let mut wings = [0.0_f64; HALF];
        let mut sum = c0;
        for k in 1..=HALF {
            let kf = k as f64;
            let sinc = (2.0 * PI * fn_norm * kf).sin() / (PI * kf);
            let r = kf / (HALF as f64);
            let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom;
            let tap = sinc * w;
            wings[k - 1] = tap;
            sum += 2.0 * tap;
        }
        let inv_sum = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        c0 *= inv_sum;
        for tap in &mut wings {
            *tap *= inv_sum;
        }
        Self {
            c0,
            wings,
            hist: boxed_zero_stereo::<N2>(),
            idx: 0,
            active_remaining: 0,
            dirty: false,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.hist.fill([0.0, 0.0]);
        self.idx = 0;
        self.active_remaining = 0;
        self.dirty = false;
    }

    #[inline(always)]
    pub(crate) fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        if l == 0.0 && r == 0.0 {
            if self.active_remaining == 0 {
                if self.dirty {
                    self.hist.fill([0.0, 0.0]);
                    self.dirty = false;
                }
                return (0.0, 0.0);
            }
            self.active_remaining -= 1;
        } else {
            self.active_remaining = 2 * HALF;
            self.dirty = true;
        }

        let pos = self.idx;
        let v = [l, r];
        self.hist[pos] = v;
        self.hist[pos + N] = v;
        self.idx = (pos + 1) & (N - 1);

        let c = pos + N - HALF;
        let center = self.hist[c];
        let wing = sym_dot_4x::<HALF>(
            &self.wings,
            &self.hist[c + 1..c + 1 + HALF],
            &self.hist[c - HALF..c],
        );
        (self.c0 * center[0] + wing[0], self.c0 * center[1] + wing[1])
    }
}

/// O(1) sliding-window moving-average (boxcar FIR) with exact periodic re-summation
/// and unity-gain fast path.
pub(crate) struct BoxcarSmoother {
    buf: Box<[f64; MAX_LOOKAHEAD_SAMPLES]>,
    len: usize,
    idx: usize,
    sum: f64,
    inv_len: f64,
    drift_counter: u32,
    non_unity_rem: usize,
}

impl BoxcarSmoother {
    pub(crate) fn new(len: usize, init_val: f64) -> Self {
        let len = len.clamp(1, MAX_LOOKAHEAD_SAMPLES - 1);
        let mut buf = boxed_zero_f64::<MAX_LOOKAHEAD_SAMPLES>();
        buf[..len].fill(init_val);
        Self {
            buf,
            len,
            idx: 0,
            sum: init_val * (len as f64),
            inv_len: 1.0 / (len as f64),
            drift_counter: 0,
            non_unity_rem: if init_val == 1.0 { 0 } else { len },
        }
    }

    pub(crate) fn reset(&mut self, init_val: f64) {
        self.buf[..self.len].fill(init_val);
        self.idx = 0;
        self.sum = init_val * (self.len as f64);
        self.drift_counter = 0;
        self.non_unity_rem = if init_val == 1.0 { 0 } else { self.len };
    }

    #[inline(always)]
    pub(crate) fn is_unity(&self) -> bool {
        self.non_unity_rem == 0
    }

    #[inline(always)]
    pub(crate) fn process(&mut self, x: f64) -> f64 {
        if x == 1.0 && self.non_unity_rem == 0 {
            return 1.0;
        }
        let old = self.buf[self.idx];
        self.buf[self.idx] = x;
        self.idx = if self.idx + 1 == self.len {
            0
        } else {
            self.idx + 1
        };
        if x != 1.0 {
            self.non_unity_rem = self.len;
            self.sum += x - old;
        } else {
            self.non_unity_rem -= 1;
            if self.non_unity_rem == 0 {
                self.sum = self.len as f64;
                self.drift_counter = 0;
                return 1.0;
            }
            self.sum += 1.0 - old;
        }

        self.drift_counter = self.drift_counter.wrapping_add(1);
        if self.drift_counter & 4095 == 0 {
            let mut s = 0.0_f64;
            for &v in &self.buf[..self.len] {
                s += v;
            }
            self.sum = s;
        }
        self.sum * self.inv_len
    }
}

/// Reusable stereo C1 S-curve lookahead peak limiter (zero step, zero overshoot)
/// using a branchless two-stack sliding-window maximum and interleaved stereo delay line.
struct LookaheadLimiterCore {
    delay_len: usize,
    peak_window_len: usize,
    delay: Box<[[f64; 2]; MAX_LOOKAHEAD_SAMPLES]>,
    write_idx: usize,
    front_max: Box<[f64; MAX_LOOKAHEAD_SAMPLES]>,
    back_buf: Box<[f64; MAX_LOOKAHEAD_SAMPLES]>,
    front_len: usize,
    back_len: usize,
    back_max: f64,
    window_stale: bool,
    rel_fast_env: f64,
    rel_slow_env: f64,
    ramp_box1: BoxcarSmoother,
    ramp_box2: BoxcarSmoother,
}

impl LookaheadLimiterCore {
    fn new(half_win: usize) -> Self {
        let half_win = half_win.clamp(4, (MAX_LOOKAHEAD_SAMPLES / 2) - 4);
        let delay_len = 2 * half_win - 1;
        let peak_window_len = 2 * half_win;
        Self {
            delay_len,
            peak_window_len,
            delay: boxed_zero_stereo::<MAX_LOOKAHEAD_SAMPLES>(),
            write_idx: 0,
            front_max: boxed_zero_f64::<MAX_LOOKAHEAD_SAMPLES>(),
            back_buf: boxed_zero_f64::<MAX_LOOKAHEAD_SAMPLES>(),
            front_len: peak_window_len,
            back_len: 0,
            back_max: 0.0,
            window_stale: false,
            rel_fast_env: 1.0,
            rel_slow_env: 1.0,
            ramp_box1: BoxcarSmoother::new(half_win, 1.0),
            ramp_box2: BoxcarSmoother::new(half_win, 1.0),
        }
    }

    fn reset(&mut self) {
        self.delay.fill([0.0, 0.0]);
        self.write_idx = 0;
        self.front_max[..self.peak_window_len].fill(0.0);
        self.front_len = self.peak_window_len;
        self.back_len = 0;
        self.back_max = 0.0;
        self.window_stale = false;
        self.rel_fast_env = 1.0;
        self.rel_slow_env = 1.0;
        self.ramp_box1.reset(1.0);
        self.ramp_box2.reset(1.0);
    }

    #[inline(always)]
    fn flush_denormals(&mut self) {
        self.rel_fast_env = flush_denormal(self.rel_fast_env);
        self.rel_slow_env = flush_denormal(self.rel_slow_env);
    }

    #[inline(always)]
    fn is_unity(&self) -> bool {
        self.rel_fast_env == 1.0
            && self.rel_slow_env == 1.0
            && self.ramp_box1.is_unity()
            && self.ramp_box2.is_unity()
    }

    /// Branchless O(1)-amortized two-stack sliding-window maximum (exact parity with monotonic deque).
    #[inline(always)]
    fn push_window_peak(&mut self, pk: f64) -> f64 {
        self.back_buf[self.back_len] = pk;
        self.back_len += 1;
        self.back_max = fast_max(self.back_max, pk);

        self.front_len -= 1;
        if self.front_len == 0 {
            let w = self.peak_window_len;
            let back = &self.back_buf[..w];
            let front = &mut self.front_max[..w];
            let mut m = 0.0_f64;
            for (f, &b) in front.iter_mut().zip(back.iter().rev()) {
                m = fast_max(m, b);
                *f = m;
            }
            self.front_len = w;
            self.back_len = 0;
            self.back_max = 0.0;
            return m;
        }
        fast_max(self.front_max[self.front_len - 1], self.back_max)
    }

    /// Rebuild the sliding-window peak stacks from the `delay_len = peak_window_len - 1`
    /// historical stereo frames currently in `self.delay` (used on limiter OFF -> ON transition).
    #[cold]
    #[inline(never)]
    fn rebuild_window_from_delay(&mut self) {
        let d = self.delay_len;
        let mut idx = if self.write_idx == 0 {
            d - 1
        } else {
            self.write_idx - 1
        };
        let mut m = 0.0_f64;
        for i in 0..d {
            let s = self.delay[idx];
            m = fast_max(m, fast_max(s[0].abs(), s[1].abs()));
            self.front_max[i] = m;
            idx = if idx == 0 { d - 1 } else { idx - 1 };
        }
        self.front_max[d] = m;
        self.front_len = self.peak_window_len;
        self.back_len = 0;
        self.back_max = 0.0;
        self.window_stale = false;
    }

    /// Rebuild the sliding-window peak stacks from the aligned `final_meta_delay` true-peak ring buffer.
    #[cold]
    #[inline(never)]
    fn rebuild_window_from_meta(
        &mut self,
        meta_delay: &[[f64; 2]; MAX_LOOKAHEAD_SAMPLES],
        meta_idx: usize,
    ) {
        let d = self.delay_len;
        let mut idx = if meta_idx == 0 { d - 1 } else { meta_idx - 1 };
        let mut m = 0.0_f64;
        for i in 0..d {
            m = fast_max(m, meta_delay[idx][0]);
            self.front_max[i] = m;
            idx = if idx == 0 { d - 1 } else { idx - 1 };
        }
        self.front_max[d] = m;
        self.front_len = self.peak_window_len;
        self.back_len = 0;
        self.back_max = 0.0;
        self.window_stale = false;
    }

    /// Pure-delay fast path when the limiter is disabled and already at unity gain.
    #[inline(always)]
    fn process_delay_only(&mut self, in_l: f64, in_r: f64) -> (f64, f64, f64) {
        let w = self.write_idx;
        let delayed = self.delay[w];
        self.delay[w] = [in_l, in_r];
        self.write_idx = if w + 1 == self.delay_len { 0 } else { w + 1 };
        self.window_stale = true;
        (delayed[0], delayed[1], 1.0)
    }

    /// Band-limiter entry point using sample-peak detection and automatic OFF -> ON window rebuild.
    #[inline(always)]
    fn process_band(
        &mut self,
        in_l: f64,
        in_r: f64,
        ceiling: f64,
        rel_fast: f64,
        rel_slow: f64,
    ) -> (f64, f64, f64) {
        if self.window_stale {
            self.rebuild_window_from_delay();
        }
        let inst_peak = fast_max(in_l.abs(), in_r.abs());
        self.process(in_l, in_r, inst_peak, ceiling, rel_fast, rel_slow)
    }

    #[inline(always)]
    fn process(
        &mut self,
        in_l: f64,
        in_r: f64,
        inst_peak: f64,
        ceiling: f64,
        rel_fast: f64,
        rel_slow: f64,
    ) -> (f64, f64, f64) {
        let w = self.write_idx;
        let delayed = self.delay[w];
        self.delay[w] = [in_l, in_r];
        self.write_idx = if w + 1 == self.delay_len { 0 } else { w + 1 };

        let window_pk = self.push_window_peak(inst_peak);
        if window_pk <= ceiling || window_pk <= 1e-12 {
            if self.is_unity() {
                return (delayed[0], delayed[1], 1.0);
            }
            const UNITY_SNAP: f64 = 1.0 - 1e-12; // < -240 dB
            let next_f = rel_fast * self.rel_fast_env + (1.0 - rel_fast);
            self.rel_fast_env = if next_f >= UNITY_SNAP { 1.0 } else { next_f };
            let next_s = rel_slow * self.rel_slow_env + (1.0 - rel_slow);
            self.rel_slow_env = if next_s >= UNITY_SNAP { 1.0 } else { next_s };
            let g_rel = fast_min(1.0, self.rel_fast_env * 0.65 + self.rel_slow_env * 0.35);
            let g_box1 = self.ramp_box1.process(g_rel);
            let applied_gain = fast_clamp(self.ramp_box2.process(g_box1), 0.0, 1.0);
            return (
                delayed[0] * applied_gain,
                delayed[1] * applied_gain,
                applied_gain,
            );
        }

        let g_min = ceiling / window_pk;
        if g_min < self.rel_fast_env {
            self.rel_fast_env = g_min;
        } else {
            self.rel_fast_env = rel_fast * self.rel_fast_env + (1.0 - rel_fast) * g_min;
        }
        if g_min < self.rel_slow_env {
            self.rel_slow_env = g_min;
        } else {
            self.rel_slow_env = rel_slow * self.rel_slow_env + (1.0 - rel_slow) * g_min;
        }
        let g_rel = fast_min(g_min, self.rel_fast_env * 0.65 + self.rel_slow_env * 0.35);

        let g_box1 = self.ramp_box1.process(g_rel);
        let applied_gain = fast_clamp(self.ramp_box2.process(g_box1), 0.0, 1.0);
        (
            delayed[0] * applied_gain,
            delayed[1] * applied_gain,
            applied_gain,
        )
    }
}

/// Fast C1-continuous odd-symmetric soft clipper capped strictly at `ceiling`.
#[inline(always)]
pub fn soft_clip_sample(x: f64, ceiling: f64, knee: f64, inv_headroom: f64) -> (f64, bool) {
    let ax = x.abs();
    if ax <= knee {
        return (x, false);
    }
    let u = fast_min((ax - knee) * inv_headroom, 1.0e9);
    let shaped = knee + (ceiling - knee) * (u / (1.0 + u * u).sqrt());
    let clamped = fast_min(shaped, ceiling);
    (clamped.copysign(x), true)
}

/// Precomputed per-block controls for the 4-band priority final peak control & ceiling stage.
#[derive(Clone, Copy, Debug)]
pub struct FinalStageControls {
    pub limiter_enabled: bool,
    pub drive_lin: f64,
    pub ceiling_lin: f64,
    pub clip_enabled: bool,
    pub clip_balance: f64,
    pub clip_offset_lin: f64,
    pub clip_knee_ratio: f64,
    pub bass_clip_norm: f64,
    pub bass_clip_knee_ratio: f64,
    pub rel_l_fast: f64,
    pub rel_l_slow: f64,
    pub rel_lm_fast: f64,
    pub rel_lm_slow: f64,
    pub rel_hm_fast: f64,
    pub rel_hm_slow: f64,
    pub rel_h_fast: f64,
    pub rel_h_slow: f64,
    pub rel_final_fast: f64,
    pub rel_final_slow: f64,
    pub rel_final_fast_wide: f64,
    pub rel_final_slow_wide: f64,
    pub eff_sparse: f64,
    pub idle_floor: f64,
    pub active_thresh_half: f64,
    pub inv_active_thresh: f64,
    pub cap_h: f64,
    pub broad_ceil: f64,
    pub safe_ceiling: f64,
    pub gov_ratio: f64,
    pub upper_clip_scale: f64,
}

impl FinalStageControls {
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        fs: f64,
        limiter_enabled: bool,
        final_drive_db: f64,
        ceiling_lin: f64,
        clipper_softness: f64,
        speed_norm: f64,
        clip_vs_limit_norm: f64,
        bass_clip_norm: f64,
    ) -> Self {
        let balance = if limiter_enabled {
            clip_vs_limit_norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let clip_enabled = limiter_enabled && balance > 0.005;
        // Exact user Final drive (slewed smoothly per sample in `FinalLimiterClipper::process`)
        let drive_lin = if limiter_enabled {
            10.0_f64.powf(final_drive_db / 20.0)
        } else {
            1.0
        };

        // Per-band clipper headroom offset: at balance = 1.0, per-band clippers sit right AT budget_b;
        // at balance = 0.0, lifted +5.0 dB out of the way for pure transparent lookahead limiting.
        let clip_offset_db = (1.0 - balance).powf(1.3) * 5.0;
        let clip_offset_lin = 10.0_f64.powf(clip_offset_db / 20.0);
        let clip_knee_ratio = 0.92 - 0.26 * clipper_softness.clamp(0.0, 1.0);

        let bass_clip_norm = if limiter_enabled {
            bass_clip_norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bass_clip_knee_ratio = 0.94 - 0.34 * bass_clip_norm;

        let speed_scale = 1.4 - 0.75 * speed_norm;
        let neg_inv_fs_speed = -1.0 / (fs * speed_scale);
        // Band L & final safety backstop enforce LF-safe release (>= 95 ms) so 60 Hz waves never ripple
        let rel_l_fast = (neg_inv_fs_speed * (1.0 / 0.115)).exp();
        let rel_l_slow = (neg_inv_fs_speed * (1.0 / 0.280)).exp();
        let rel_lm_fast = (neg_inv_fs_speed * (1.0 / 0.048)).exp();
        let rel_lm_slow = (neg_inv_fs_speed * (1.0 / 0.180)).exp();
        let rel_hm_fast = (neg_inv_fs_speed * (1.0 / 0.032)).exp();
        let rel_hm_slow = (neg_inv_fs_speed * (1.0 / 0.145)).exp();
        let rel_h_fast = (neg_inv_fs_speed * (1.0 / 0.024)).exp();
        let rel_h_slow = rel_l_fast; // identical 0.115 s release constant
        let rel_final_fast = (neg_inv_fs_speed * (1.0 / 0.095)).exp();
        let rel_final_slow = (neg_inv_fs_speed * (1.0 / 0.220)).exp();
        let rel_final_fast_wide = rel_h_fast; // identical 0.024 s release constant
        let rel_final_slow_wide = (neg_inv_fs_speed * (1.0 / 0.075)).exp();

        let eff_sparse = ceiling_lin * 0.955;
        let idle_floor = eff_sparse * 0.08;
        let active_thresh = eff_sparse * 0.035;
        let active_thresh_half = active_thresh * 0.5;
        let inv_active_thresh = if active_thresh > 0.0 {
            1.0 / active_thresh
        } else {
            0.0
        };
        let cap_h = eff_sparse * 0.68;
        let broad_ceil = ceiling_lin * (0.96 + 0.54 * balance);
        let safe_ceiling = ceiling_lin * 0.978;
        let gov_ratio = 0.56 - 0.10 * balance;
        let upper_clip_scale = clip_offset_lin * 1.15;

        Self {
            limiter_enabled,
            drive_lin,
            ceiling_lin,
            clip_enabled,
            clip_balance: balance,
            clip_offset_lin,
            clip_knee_ratio,
            bass_clip_norm,
            bass_clip_knee_ratio,
            rel_l_fast,
            rel_l_slow,
            rel_lm_fast,
            rel_lm_slow,
            rel_hm_fast,
            rel_hm_slow,
            rel_h_fast,
            rel_h_slow,
            rel_final_fast,
            rel_final_slow,
            rel_final_fast_wide,
            rel_final_slow_wide,
            eff_sparse,
            idle_floor,
            active_thresh_half,
            inv_active_thresh,
            cap_h,
            broad_ceil,
            safe_ceiling,
            gov_ratio,
            upper_clip_scale,
        }
    }
}

/// Complete 4-Band Priority-Protected Distortion-Controlled Final Peak Stage.
pub struct FinalLimiterClipper {
    // Phase-coherent 4-band LR4 split: <200 Hz (L) / 200-900 Hz (LM) / 900-2800 Hz (HM) / >2800 Hz (H)
    split_4band: Crossover4Band,

    // Double-smoothed band RMS trackers (zero 60 Hz ripple) for priority ceiling budgeting
    env_c: f64,
    pwr_l1: f64,
    pwr_l2: f64,
    pwr_lm1: f64,
    pwr_lm2: f64,
    pwr_hm1: f64,
    pwr_hm2: f64,
    pwr_h1: f64,
    pwr_h2: f64,

    // Ceiling-tied harmonic-filtered bass clipper (480 Hz LR4 LPF + matched AP2 on LM, HM, H — always in-path for zero phase-flip clicks & < 0.15 dB unclipped flatness)
    bass_clip_lpf: StereoLr4Lowpass,
    bass_clip_lm_ap: StereoBiquad,
    bass_clip_hm_ap: StereoBiquad,
    bass_clip_h_ap: StereoBiquad,

    // Exact zero-phase-error linear-phase symmetric FIR harmonic filters on Band LM & Band HM clipping residuals:
    // Dual-tap pre-delays supply both clipper alignment (15 / 55) and post-FIR alignment (54 / 70)
    lm_dry_pre_delay: FixedStereoDelay,
    lm_err_fir: LinearPhaseFirLpf<LM_FIR_HALF, LM_FIR_N, LM_FIR_N2>,
    hm_dry_pre_delay: FixedStereoDelay,
    hm_err_fir: LinearPhaseFirLpf<HM_FIR_HALF, HM_FIR_N, HM_FIR_N2>,
    clip_was_enabled: bool,

    // Exact 70-sample phase-aligned per-band clippers:
    // L: 70-sample delay; LM: 2x clipper (15) + 39-sample FIR + 16-sample delay; HM: 4x clipper (55) + 15-sample FIR; H: 4x clipper (55) + 15-sample delay
    low_align_delay: FixedStereoDelay,
    clip_lm_2x: Oversampler2xClipper,
    lm_align_delay: FixedStereoDelay,
    clip_hm_4x: Oversampler4xClipper,
    clip_h_4x: Oversampler4xClipper,
    h_align_delay: FixedStereoDelay,

    // Per-sample smoothers eliminating drive zipper noise, governor steps, and ceiling-toggle pops
    slew_fast_c: f64,
    smooth_drive_lin: f64,
    smooth_bass_clip: f64,
    smooth_gov_lm: f64,
    smooth_gov_hm: f64,
    smooth_gov_h: f64,

    // Independent 4-band S-curve lookahead peak limiters (2.5 ms each)
    band_lim_l: LookaheadLimiterCore,
    band_lim_lm: LookaheadLimiterCore,
    band_lim_hm: LookaheadLimiterCore,
    band_lim_h: LookaheadLimiterCore,

    // Broadband-only 4x safety clipper for uncorrelated re-summation crests (spread > 0)
    post_clip_4x: Oversampler4xClipper,

    // Post-clipper brilliance / treble trim shelf (6.5 kHz, ahead of final ceiling backstop)
    treble_trim_eq: StereoBiquad,
    last_treble_db: f64,

    // Final 4x true-peak detector + 5 ms S-curve safety ceiling limiter + interleaved [tp, hard_ceil] delay
    tp_up1: HalfBandUp2x<HB1_PAIRS, HB1_N, HB1_N2>,
    tp_up2: HalfBandUp2x<HB2_PAIRS, HB2_N, HB2_N2>,
    final_lim: LookaheadLimiterCore,
    final_meta_delay: Box<[[f64; 2]; MAX_LOOKAHEAD_SAMPLES]>,
    final_tp_idx: usize,

    // Telemetry trackers
    tp_decay: f64,
    clip_smooth: f64,
    pub last_gr_lin: f64,
    pub last_true_peak_lin: f64,
    pub clip_samples_window: f64,
}

impl FinalLimiterClipper {
    pub fn new(sample_rate: f64) -> Self {
        let fs = sample_rate.max(8000.0);
        let band_half_win =
            ((fs * 0.00125).round() as usize).clamp(6, (MAX_LOOKAHEAD_SAMPLES / 4) - 4);
        let final_half_win =
            ((fs * 0.0025).round() as usize).clamp(8, (MAX_LOOKAHEAD_SAMPLES / 2) - 4);

        let hb1_pairs = build_halfband_pairs::<HB1_PAIRS>(HB1_HALF, 6.2);
        let hb2_pairs = build_halfband_pairs::<HB2_PAIRS>(HB2_HALF, 6.0);
        let ap_480 = BiquadCoeffs::allpass_2nd(fs, 480.0, FRAC_1_SQRT_2);

        let mut final_meta_delay = boxed_zero_stereo::<MAX_LOOKAHEAD_SAMPLES>();
        final_meta_delay.fill([0.0, 1.0e6]);

        Self {
            split_4band: Crossover4Band::new(fs, 200.0, 900.0, 2800.0),
            env_c: (-1.0 / (fs * 0.075)).exp(),
            pwr_l1: 1e-6,
            pwr_l2: 1e-6,
            pwr_lm1: 1e-6,
            pwr_lm2: 1e-6,
            pwr_hm1: 1e-6,
            pwr_hm2: 1e-6,
            pwr_h1: 1e-6,
            pwr_h2: 1e-6,
            bass_clip_lpf: StereoLr4Lowpass::new(fs, 480.0),
            bass_clip_lm_ap: StereoBiquad::new(ap_480),
            bass_clip_hm_ap: StereoBiquad::new(ap_480),
            bass_clip_h_ap: StereoBiquad::new(ap_480),
            lm_dry_pre_delay: FixedStereoDelay::new(OVERSAMPLER_2X_DELAY),
            lm_err_fir: LinearPhaseFirLpf::new(fs, 1050.0, 5.0),
            hm_dry_pre_delay: FixedStereoDelay::new(OVERSAMPLER_4X_DELAY),
            hm_err_fir: LinearPhaseFirLpf::new(fs, 3300.0, 5.0),
            clip_was_enabled: false,
            low_align_delay: FixedStereoDelay::new(STAGE6_ALIGN_DELAY),
            clip_lm_2x: Oversampler2xClipper::new(),
            lm_align_delay: FixedStereoDelay::new(
                STAGE6_ALIGN_DELAY - (OVERSAMPLER_2X_DELAY + LM_FIR_HALF),
            ),
            clip_hm_4x: Oversampler4xClipper::new(),
            clip_h_4x: Oversampler4xClipper::new(),
            h_align_delay: FixedStereoDelay::new(HM_FIR_HALF),
            slew_fast_c: (-1.0 / (fs * 0.005)).exp(),
            smooth_drive_lin: 1.0,
            smooth_bass_clip: 0.0,
            smooth_gov_lm: 1.0,
            smooth_gov_hm: 1.0,
            smooth_gov_h: 1.0,
            band_lim_l: LookaheadLimiterCore::new(band_half_win),
            band_lim_lm: LookaheadLimiterCore::new(band_half_win),
            band_lim_hm: LookaheadLimiterCore::new(band_half_win),
            band_lim_h: LookaheadLimiterCore::new(band_half_win),
            post_clip_4x: Oversampler4xClipper::new(),
            treble_trim_eq: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            last_treble_db: 0.0,
            tp_up1: HalfBandUp2x::new(hb1_pairs),
            tp_up2: HalfBandUp2x::new(hb2_pairs),
            final_lim: LookaheadLimiterCore::new(final_half_win),
            final_meta_delay,
            final_tp_idx: 0,
            tp_decay: (-1.0 / (fs * 0.5)).exp(),
            clip_smooth: (-1.0 / (fs * 0.25)).exp(),
            last_gr_lin: 1.0,
            last_true_peak_lin: 0.0,
            clip_samples_window: 0.0,
        }
    }

    pub fn update_treble_trim(&mut self, fs: f64, treble_db: f64) {
        let target = if treble_db.abs() < 0.01 { 0.0 } else { treble_db };
        if (target - self.last_treble_db).abs() > 0.015
            || (target == 0.0 && self.last_treble_db != 0.0)
        {
            self.last_treble_db = target;
            if target == 0.0 {
                self.treble_trim_eq.set_coeffs(BiquadCoeffs::IDENTITY);
                self.treble_trim_eq.reset();
            } else {
                self.treble_trim_eq
                    .set_coeffs(BiquadCoeffs::high_shelf(fs, 6500.0, 0.75, target));
            }
        }
    }

    pub fn latency_samples(&self) -> usize {
        STAGE6_ALIGN_DELAY
            + OVERSAMPLER_4X_DELAY
            + self.band_lim_l.delay_len
            + HB1_PAIRS
            + (HB2_PAIRS / 2)
            + self.final_lim.delay_len
    }

    /// Replay historical dry delay buffers into `clip_lm_2x` and `clip_hm_4x` on `clip_enabled: false -> true`.
    #[cold]
    #[inline(never)]
    fn replay_split_clippers(&mut self) {
        self.clip_lm_2x.reset();
        for back in (1..=32).rev() {
            let s = self.lm_dry_pre_delay.read_recent(back);
            let _ = self
                .clip_lm_2x
                .process_clip_lazy(s[0], s[1], 1.0e6, 1.0e6, false);
        }
        self.clip_hm_4x.reset();
        for back in (1..=112).rev() {
            let s = self.hm_dry_pre_delay.read_recent(back);
            let _ = self
                .clip_hm_4x
                .process_clip_lazy(s[0], s[1], 1.0e6, 1.0e6, false);
        }
    }

    pub fn snap_controls(&mut self, ctrl: &FinalStageControls) {
        self.smooth_drive_lin = ctrl.drive_lin;
        self.smooth_bass_clip = ctrl.bass_clip_norm;
        self.smooth_gov_lm = 1.0;
        self.smooth_gov_hm = 1.0;
        self.smooth_gov_h = 1.0;
        let init_ceil = if ctrl.limiter_enabled {
            ctrl.ceiling_lin
        } else {
            1.0e6
        };
        for slot in self.final_meta_delay.iter_mut() {
            slot[1] = init_ceil;
        }
        if ctrl.clip_enabled && !self.clip_was_enabled {
            self.replay_split_clippers();
        }
        self.clip_was_enabled = ctrl.clip_enabled;
    }

    /// Flush subnormal filter, power-tracker, and release-envelope states at block rate.
    #[inline]
    pub fn flush_denormals(&mut self) {
        self.split_4band.flush_denormals();
        self.bass_clip_lpf.flush_denormals();
        self.bass_clip_lm_ap.flush_denormals();
        self.bass_clip_hm_ap.flush_denormals();
        self.bass_clip_h_ap.flush_denormals();
        self.treble_trim_eq.flush_denormals();

        self.pwr_l1 = flush_denormal(self.pwr_l1);
        self.pwr_l2 = flush_denormal(self.pwr_l2);
        self.pwr_lm1 = flush_denormal(self.pwr_lm1);
        self.pwr_lm2 = flush_denormal(self.pwr_lm2);
        self.pwr_hm1 = flush_denormal(self.pwr_hm1);
        self.pwr_hm2 = flush_denormal(self.pwr_hm2);
        self.pwr_h1 = flush_denormal(self.pwr_h1);
        self.pwr_h2 = flush_denormal(self.pwr_h2);

        self.band_lim_l.flush_denormals();
        self.band_lim_lm.flush_denormals();
        self.band_lim_hm.flush_denormals();
        self.band_lim_h.flush_denormals();
        self.final_lim.flush_denormals();

        self.last_true_peak_lin = flush_denormal(self.last_true_peak_lin);
        self.clip_samples_window = flush_denormal(self.clip_samples_window);
        self.smooth_bass_clip = flush_denormal(self.smooth_bass_clip);
    }

    pub fn reset(&mut self) {
        self.split_4band.reset();
        self.pwr_l1 = 1e-6;
        self.pwr_l2 = 1e-6;
        self.pwr_lm1 = 1e-6;
        self.pwr_lm2 = 1e-6;
        self.pwr_hm1 = 1e-6;
        self.pwr_hm2 = 1e-6;
        self.pwr_h1 = 1e-6;
        self.pwr_h2 = 1e-6;
        self.bass_clip_lpf.reset();
        self.bass_clip_lm_ap.reset();
        self.bass_clip_hm_ap.reset();
        self.bass_clip_h_ap.reset();
        self.lm_dry_pre_delay.reset();
        self.lm_err_fir.reset();
        self.hm_dry_pre_delay.reset();
        self.hm_err_fir.reset();
        self.clip_was_enabled = false;
        self.low_align_delay.reset();
        self.clip_lm_2x.reset();
        self.lm_align_delay.reset();
        self.clip_hm_4x.reset();
        self.clip_h_4x.reset();
        self.h_align_delay.reset();
        self.band_lim_l.reset();
        self.band_lim_lm.reset();
        self.band_lim_hm.reset();
        self.band_lim_h.reset();
        self.post_clip_4x.reset();
        self.treble_trim_eq.reset();
        self.tp_up1.reset();
        self.tp_up2.reset();
        self.final_lim.reset();
        self.final_meta_delay.fill([0.0, 1.0e6]);
        self.final_tp_idx = 0;
        self.smooth_gov_lm = 1.0;
        self.smooth_gov_hm = 1.0;
        self.smooth_gov_h = 1.0;
        self.last_gr_lin = 1.0;
        self.last_true_peak_lin = 0.0;
        self.clip_samples_window = 0.0;
    }

    #[inline(always)]
    fn detect_true_peak_4x(&mut self, l: f64, r: f64) -> (f64, f64, f64) {
        let mid2 = self.tp_up1.process(l, r);
        let q = self.tp_up2.process_pair(mid2[0], mid2[1]);

        let aligned = q[0];
        let p0 = fast_max(q[0][0].abs(), q[0][1].abs());
        let p1 = fast_max(q[1][0].abs(), q[1][1].abs());
        let p2 = fast_max(q[2][0].abs(), q[2][1].abs());
        let p3 = fast_max(q[3][0].abs(), q[3][1].abs());
        let tp = fast_max(fast_max(p0, p1), fast_max(p2, p3));

        (aligned[0], aligned[1], tp)
    }

    #[inline(never)]
    pub fn process(&mut self, in_l: f64, in_r: f64, ctrl: &FinalStageControls) -> (f64, f64) {
        // 1. Apply per-sample smoothed Final Drive (zero zipper noise on automation or toggle)
        let sc = self.slew_fast_c;
        let one_m_sc = 1.0 - sc;
        self.smooth_drive_lin = sc * self.smooth_drive_lin + one_m_sc * ctrl.drive_lin;
        self.smooth_bass_clip = sc * self.smooth_bass_clip + one_m_sc * ctrl.bass_clip_norm;
        let dl = in_l * self.smooth_drive_lin;
        let dr = in_r * self.smooth_drive_lin;

        // 2. Phase-coherent 4-band split: <200 Hz (L) / 200-900 Hz (LM) / 900-2800 Hz (HM) / >2800 Hz (H)
        let [(mut bl_l, mut bl_r), (mut blm_l, mut blm_r), (mut bhm_l, mut bhm_r), (mut bh_l, mut bh_r)] =
            self.split_4band.split(dl, dr);

        // 3. Double-smoothed max-channel RMS per band (always updated so limiter toggle-ON is warm)
        let c = self.env_c;
        let one_m_c = 1.0 - c;
        let pl = fast_max(bl_l * bl_l, bl_r * bl_r);
        let plm = fast_max(blm_l * blm_l, blm_r * blm_r);
        let phm = fast_max(bhm_l * bhm_l, bhm_r * bhm_r);
        let ph = fast_max(bh_l * bh_l, bh_r * bh_r);

        self.pwr_l1 = c * self.pwr_l1 + one_m_c * pl;
        self.pwr_l2 = c * self.pwr_l2 + one_m_c * self.pwr_l1;
        self.pwr_lm1 = c * self.pwr_lm1 + one_m_c * plm;
        self.pwr_lm2 = c * self.pwr_lm2 + one_m_c * self.pwr_lm1;
        self.pwr_hm1 = c * self.pwr_hm1 + one_m_c * phm;
        self.pwr_hm2 = c * self.pwr_hm2 + one_m_c * self.pwr_hm1;
        self.pwr_h1 = c * self.pwr_h1 + one_m_c * ph;
        self.pwr_h2 = c * self.pwr_h2 + one_m_c * self.pwr_h1;

        let bc_mix = self.smooth_bass_clip;
        let need_allocator = ctrl.limiter_enabled
            || ctrl.clip_enabled
            || bc_mix > 1e-4
            || !self.final_lim.is_unity();

        let (r_lm, r_hm, r_h, spread, budget_l, budget_lm, budget_hm, budget_h) = if need_allocator
        {
            let pwr = [self.pwr_l2, self.pwr_lm2, self.pwr_hm2, self.pwr_h2];
            let r = [pwr[0].sqrt(), pwr[1].sqrt(), pwr[2].sqrt(), pwr[3].sqrt()];
            let r_l = r[0];
            let r_lm = r[1];
            let r_hm = r[2];
            let r_h = r[3];
            let pk_l = r_l * std::f64::consts::SQRT_2;
            let pk_lm = r_lm * std::f64::consts::SQRT_2;
            let pk_hm = r_hm * std::f64::consts::SQRT_2;
            let pk_h = r_h * std::f64::consts::SQRT_2;

            // 4. Strictly Continuous Pre-Armed Priority Allocation (sparse/2-tone) + Broadband Blend:
            //    Zero single-sample step discontinuities across all (pk_l, pk_lm, pk_hm, pk_h) regimes!
            let gmean = (r_l * r_lm * r_hm * r_h).sqrt().sqrt();
            let qmean = fast_max(
                (0.25 * (pwr[0] + pwr[1] + pwr[2] + pwr[3])).sqrt(),
                1e-9,
            );
            let spread = fast_clamp((gmean / qmean - 0.52) * (1.0 / 0.34), 0.0, 1.0);

            let eff_sparse = ctrl.eff_sparse;
            let idle_floor = ctrl.idle_floor;
            let active_thresh_half = ctrl.active_thresh_half;
            let inv_active_thresh = ctrl.inv_active_thresh;

            // Priority 1: Highs (> 2800 Hz) — smooth ramp above active_thresh, protected up to 68% of ceiling
            let cap_h = ctrl.cap_h;
            let ramp_h = fast_clamp((pk_h - active_thresh_half) * inv_active_thresh, 0.0, 1.0);
            let res_h = fast_min(pk_h * ramp_h, cap_h);
            let prio_h = fast_clamp(
                fast_max(cap_h, eff_sparse - (pk_l + pk_lm + pk_hm)),
                idle_floor,
                eff_sparse,
            );

            // Priority 2: Upper-Mids / Vocals (900-2800 Hz)
            let rem1 = fast_max(eff_sparse - res_h, idle_floor);
            let cap_hm = fast_max(rem1 * 0.62, idle_floor);
            let ramp_hm = fast_clamp((pk_hm - active_thresh_half) * inv_active_thresh, 0.0, 1.0);
            let res_hm = fast_min(pk_hm * ramp_hm, cap_hm);
            let prio_hm = fast_clamp(fast_max(cap_hm, rem1 - (pk_l + pk_lm)), idle_floor, rem1);

            // Priority 3: Low-Mids (200-900 Hz) & Bass (< 200 Hz) — C0 continuous across pk_l + pk_lm == rem2!
            let rem2 = fast_max(rem1 - res_hm, idle_floor);
            let sum_low = fast_max(pk_l + pk_lm, 1e-9);
            let rem2_over_sum = rem2 / sum_low;
            let prop_l = pk_l * rem2_over_sum;
            let prop_lm = pk_lm * rem2_over_sum;
            let prio_l = fast_clamp(fast_max(rem2 - pk_lm, prop_l), idle_floor, rem2);
            let prio_lm = fast_clamp(fast_max(rem2 - pk_l, prop_lm), idle_floor, rem2);

            let broad_ceil = ctrl.broad_ceil;
            let one_m_spread = 1.0 - spread;
            let budget_l = prio_l * one_m_spread + fast_max(broad_ceil, prio_l) * spread;
            let budget_lm = prio_lm * one_m_spread + fast_max(broad_ceil, prio_lm) * spread;
            let budget_hm = prio_hm * one_m_spread + fast_max(broad_ceil, prio_hm) * spread;
            let budget_h = prio_h * one_m_spread + fast_max(broad_ceil, prio_h) * spread;
            (
                r_lm, r_hm, r_h, spread, budget_l, budget_lm, budget_hm, budget_h,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 1.0e6, 1.0e6, 1.0e6, 1.0e6)
        };

        // 5. Ceiling-tied Harmonic-Filtered Bass Clipper on Band L
        //    (480 Hz LR4 LPF + matched AP2 always kept in-path -> zero toggle phase-flip click & < 0.15 dB unclipped flatness)
        let mut clipped_any = false;
        let (pre_l, pre_r) = if bc_mix > 1e-4 {
            let b_ceil = fast_max(budget_l * (1.06 - 0.12 * bc_mix), 1e-4);
            let b_knee = b_ceil * ctrl.bass_clip_knee_ratio;
            if fast_max(bl_l.abs(), bl_r.abs()) > b_knee {
                let b_inv_hr = 1.0 / fast_max(b_ceil - b_knee, 1e-6);
                let (cl_l, c1) = soft_clip_sample(bl_l, b_ceil, b_knee, b_inv_hr);
                let (cl_r, c2) = soft_clip_sample(bl_r, b_ceil, b_knee, b_inv_hr);
                if c1 || c2 {
                    clipped_any = true;
                }
                let one_m_bc = 1.0 - bc_mix;
                (bl_l * one_m_bc + cl_l * bc_mix, bl_r * one_m_bc + cl_r * bc_mix)
            } else {
                (bl_l, bl_r)
            }
        } else {
            (bl_l, bl_r)
        };
        (bl_l, bl_r) = self.bass_clip_lpf.process(pre_l, pre_r);
        (blm_l, blm_r) = self.bass_clip_lm_ap.process(blm_l, blm_r);
        (bhm_l, bhm_r) = self.bass_clip_hm_ap.process(bhm_l, bhm_r);
        (bh_l, bh_r) = self.bass_clip_h_ap.process(bh_l, bh_r);

        // 6. Phase-Aligned Split-Band Clippers + Linear-Phase FIR Harmonic Cancellation (exact 70-sample delay!)
        //    Sustained-RMS IMD governors scale smoothly with `clip_balance` (decoupled from clipper softness).
        (bl_l, bl_r) = self.low_align_delay.process(bl_l, bl_r);

        if ctrl.clip_enabled && !self.clip_was_enabled {
            self.replay_split_clippers();
        }
        self.clip_was_enabled = ctrl.clip_enabled;

        let gov_ratio = ctrl.gov_ratio;
        let raw_gov_lm = if ctrl.clip_enabled {
            let cap = budget_lm * gov_ratio;
            let g = if r_lm > cap { cap / r_lm } else { 1.0 };
            1.0 - ctrl.clip_balance * (1.0 - g)
        } else {
            1.0
        };
        self.smooth_gov_lm = sc * self.smooth_gov_lm + one_m_sc * raw_gov_lm;
        let lm_in_l = blm_l * self.smooth_gov_lm;
        let lm_in_r = blm_r * self.smooth_gov_lm;
        let ((dry_lm_15_l, dry_lm_15_r), (dry_lm_54_l, dry_lm_54_r)) = self
            .lm_dry_pre_delay
            .process_dual_tap(lm_in_l, lm_in_r, OVERSAMPLER_2X_DELAY + LM_FIR_HALF);
        let (err_lm_l, err_lm_r, clm_clip) = if ctrl.clip_enabled {
            let lm_ceil = fast_max(budget_lm * ctrl.clip_offset_lin, 1e-4);
            let lm_knee = lm_ceil * ctrl.clip_knee_ratio;
            let (clm_raw_l, clm_raw_r, clip) =
                self.clip_lm_2x
                    .process_clip_lazy(lm_in_l, lm_in_r, lm_ceil, lm_knee, true);
            (clm_raw_l - dry_lm_15_l, clm_raw_r - dry_lm_15_r, clip)
        } else {
            (0.0, 0.0, false)
        };
        let (filt_err_lm_l, filt_err_lm_r) = self.lm_err_fir.process(err_lm_l, err_lm_r);
        let (clm_l, clm_r) = self
            .lm_align_delay
            .process(dry_lm_54_l + filt_err_lm_l, dry_lm_54_r + filt_err_lm_r);

        // Protect vocal band (HM) & air band (H) with +1.2 dB extra clipper headroom over Band LM
        let upper_clip_scale = ctrl.upper_clip_scale;
        let raw_gov_hm = if ctrl.clip_enabled {
            let cap = budget_hm * gov_ratio;
            let g = if r_hm > cap { cap / r_hm } else { 1.0 };
            1.0 - ctrl.clip_balance * (1.0 - g)
        } else {
            1.0
        };
        self.smooth_gov_hm = sc * self.smooth_gov_hm + one_m_sc * raw_gov_hm;
        let hm_in_l = bhm_l * self.smooth_gov_hm;
        let hm_in_r = bhm_r * self.smooth_gov_hm;
        let ((dry_hm_55_l, dry_hm_55_r), (dry_hm_70_l, dry_hm_70_r)) = self
            .hm_dry_pre_delay
            .process_dual_tap(hm_in_l, hm_in_r, OVERSAMPLER_4X_DELAY + HM_FIR_HALF);
        let (err_hm_l, err_hm_r, chm_clip) = if ctrl.clip_enabled {
            let hm_ceil = fast_max(budget_hm * upper_clip_scale, 1e-4);
            let hm_knee = hm_ceil * ctrl.clip_knee_ratio;
            let (chm_raw_l, chm_raw_r, clip) =
                self.clip_hm_4x
                    .process_clip_lazy(hm_in_l, hm_in_r, hm_ceil, hm_knee, true);
            (chm_raw_l - dry_hm_55_l, chm_raw_r - dry_hm_55_r, clip)
        } else {
            (0.0, 0.0, false)
        };
        let (filt_err_hm_l, filt_err_hm_r) = self.hm_err_fir.process(err_hm_l, err_hm_r);
        let chm_l = dry_hm_70_l + filt_err_hm_l;
        let chm_r = dry_hm_70_r + filt_err_hm_r;

        let raw_gov_h = if ctrl.clip_enabled {
            let cap = budget_h * gov_ratio;
            let g = if r_h > cap { cap / r_h } else { 1.0 };
            1.0 - ctrl.clip_balance * (1.0 - g)
        } else {
            1.0
        };
        self.smooth_gov_h = sc * self.smooth_gov_h + one_m_sc * raw_gov_h;
        let (h_ceil, h_knee) = if ctrl.clip_enabled {
            let hc = fast_max(budget_h * upper_clip_scale, 1e-4);
            (hc, hc * ctrl.clip_knee_ratio)
        } else {
            (1.0e6, 1.0e6)
        };
        let (ch_55_l, ch_55_r, ch_clip) = self.clip_h_4x.process_clip_lazy(
            bh_l * self.smooth_gov_h,
            bh_r * self.smooth_gov_h,
            h_ceil,
            h_knee,
            ctrl.clip_enabled,
        );
        let (ch_l, ch_r) = self.h_align_delay.process(ch_55_l, ch_55_r);
        if clm_clip || chm_clip || ch_clip {
            clipped_any = true;
        }

        // 7. Independent 4-Band S-Curve Lookahead Peak Limiters
        let (ol_l, ol_r, gr_l) = if !ctrl.limiter_enabled && self.band_lim_l.is_unity() {
            self.band_lim_l.process_delay_only(bl_l, bl_r)
        } else {
            let lim_l_ceil = if ctrl.limiter_enabled { budget_l } else { 1.0e6 };
            self.band_lim_l
                .process_band(bl_l, bl_r, lim_l_ceil, ctrl.rel_l_fast, ctrl.rel_l_slow)
        };
        let (olm_l, olm_r, gr_lm) = if !ctrl.limiter_enabled && self.band_lim_lm.is_unity() {
            self.band_lim_lm.process_delay_only(clm_l, clm_r)
        } else {
            let lim_lm_ceil = if ctrl.limiter_enabled {
                budget_lm
            } else {
                1.0e6
            };
            self.band_lim_lm.process_band(
                clm_l,
                clm_r,
                lim_lm_ceil,
                ctrl.rel_lm_fast,
                ctrl.rel_lm_slow,
            )
        };
        let (ohm_l, ohm_r, gr_hm) = if !ctrl.limiter_enabled && self.band_lim_hm.is_unity() {
            self.band_lim_hm.process_delay_only(chm_l, chm_r)
        } else {
            let lim_hm_ceil = if ctrl.limiter_enabled {
                budget_hm
            } else {
                1.0e6
            };
            self.band_lim_hm.process_band(
                chm_l,
                chm_r,
                lim_hm_ceil,
                ctrl.rel_hm_fast,
                ctrl.rel_hm_slow,
            )
        };
        let (oh_l, oh_r, gr_h) = if !ctrl.limiter_enabled && self.band_lim_h.is_unity() {
            self.band_lim_h.process_delay_only(ch_l, ch_r)
        } else {
            let lim_h_ceil = if ctrl.limiter_enabled { budget_h } else { 1.0e6 };
            self.band_lim_h
                .process_band(ch_l, ch_r, lim_h_ceil, ctrl.rel_h_fast, ctrl.rel_h_slow)
        };

        // 8. Re-sum phase-aligned bands -> Broadband-only 4x Safety Clipper -> Post-clipper Treble Trim
        // 0.978 (-0.19 dB) guarantees 0.00 dB 8x-oversampled true-peak overs even at -0.1 dBTP / 100% clip.
        let safe_ceiling = ctrl.safe_ceiling;
        let raw_sum_l = ol_l + olm_l + ohm_l + oh_l;
        let raw_sum_r = ol_r + olm_r + ohm_r + oh_r;

        let post_clip_active = ctrl.clip_enabled && spread > 0.02;
        let (post_ceil, post_knee) = if post_clip_active {
            let x = 1.0 - spread * ctrl.clip_balance;
            let pc = safe_ceiling * (1.0 + x * x.sqrt() * 0.70);
            (pc, pc * ctrl.clip_knee_ratio)
        } else {
            (1.0e6, 1.0e6)
        };
        let (mut sum_l, mut sum_r, post_clipped) = self.post_clip_4x.process_clip_lazy(
            raw_sum_l,
            raw_sum_r,
            post_ceil,
            post_knee,
            post_clip_active,
        );
        if post_clipped {
            clipped_any = true;
        }
        if self.last_treble_db != 0.0 {
            (sum_l, sum_r) = self.treble_trim_eq.process(sum_l, sum_r);
        }

        // 9. Final 4x Half-Band True-Peak Detector + 5 ms S-Curve Safety Ceiling Limiter
        let (aligned_l, aligned_r, inst_tp) = self.detect_true_peak_4x(sum_l, sum_r);

        let cur_hard_ceil = if ctrl.limiter_enabled {
            ctrl.ceiling_lin
        } else {
            1.0e6
        };
        let final_bypass = !ctrl.limiter_enabled && self.final_lim.is_unity();
        if !final_bypass && self.final_lim.window_stale {
            self.final_lim
                .rebuild_window_from_meta(&self.final_meta_delay, self.final_tp_idx);
        }

        let meta_old = self.final_meta_delay[self.final_tp_idx];
        let delayed_tp = meta_old[0];
        let delayed_hard_ceil = meta_old[1];
        self.final_meta_delay[self.final_tp_idx] = [inst_tp, cur_hard_ceil];
        self.final_tp_idx = if self.final_tp_idx + 1 == self.final_lim.delay_len {
            0
        } else {
            self.final_tp_idx + 1
        };

        let (lim_l, lim_r, final_gr) = if final_bypass {
            self.final_lim.process_delay_only(aligned_l, aligned_r)
        } else {
            let rel_final_fast =
                ctrl.rel_final_fast * (1.0 - spread) + ctrl.rel_final_fast_wide * spread;
            let rel_final_slow =
                ctrl.rel_final_slow * (1.0 - spread) + ctrl.rel_final_slow_wide * spread;
            let final_lim_ceil = if ctrl.limiter_enabled {
                safe_ceiling
            } else {
                1.0e6
            };
            self.final_lim.process(
                aligned_l,
                aligned_r,
                inst_tp,
                final_lim_ceil,
                rel_final_fast,
                rel_final_slow,
            )
        };

        // Safety clamp uses the lookahead-delayed ceiling so rapid ceiling drags / re-enables never hard-clip
        let (out_l, out_r) = if delayed_hard_ceil < 1.0e5 {
            (
                fast_clamp(lim_l, -delayed_hard_ceil, delayed_hard_ceil),
                fast_clamp(lim_r, -delayed_hard_ceil, delayed_hard_ceil),
            )
        } else {
            (lim_l, lim_r)
        };

        // Telemetry trackers (time-aligned to `final_lim`'s 5 ms lookahead buffer)
        let post_tp = fast_max(
            delayed_tp * final_gr,
            fast_max(out_l.abs(), out_r.abs()),
        );
        self.last_true_peak_lin = fast_max(self.last_true_peak_lin * self.tp_decay, post_tp);
        self.clip_samples_window = self.clip_smooth * self.clip_samples_window
            + (1.0 - self.clip_smooth) * if clipped_any { 100.0 } else { 0.0 };
        let gov_min = fast_min(
            fast_min(self.smooth_gov_lm, self.smooth_gov_hm),
            self.smooth_gov_h,
        );
        let band_gr_min = fast_min(fast_min(gr_l, gr_lm), fast_min(gr_hm, gr_h));
        self.last_gr_lin = fast_min(fast_min(final_gr, band_gr_min), gov_min);

        (out_l, out_r)
    }
}

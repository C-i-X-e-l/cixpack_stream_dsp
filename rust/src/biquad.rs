//! Double-precision SIMD (`F64x2`) biquad filters, phase rotator, and phase-aligned
//! Linkwitz-Riley 4th-order crossovers.
//!
//! Performance notes (strictly sound-neutral, < -200 dB vs scalar DF2T):
//! - Stereo L/R filter states are packed into 128-bit `F64x2` vectors (SSE2 `__m128d` on
//!   x86_64, NEON `float64x2_t` on aarch64), executing L & R in lockstep with 0 ULP drift.
//! - Specialized 2- and 3-multiply DF2T kernels exploit exact coefficient symmetries of
//!   Butterworth LP2/HP2, 1st/2nd-order allpasses, and BS.1770 RLB high-pass filters.
//! - `StereoLr4Split` uses the exact bilinear identity `HP4(z) == AP2(z) - LP4(z)`,
//!   reducing every LR4 split from 4 to 3 stereo biquads with shared coefficients.
//! - Per-sample software denormal checks are hoisted out of the hot loop; callers invoke
//!   `flush_denormals()` at block rate (every 64 frames) alongside hardware `DenormalGuard`.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::ops::{Add, Mul, Sub};

/// Number of multiband frequency bands.
pub const NUM_BANDS: usize = 7;

/// Default 7-band multiband crossover frequencies (Hz).
pub const CROSSOVER_FREQS_HZ: [f64; 6] = [60.0, 150.0, 400.0, 1200.0, 3500.0, 9000.0];

/// Flush tiny subnormal values to zero at block rate (every 64 samples).
#[inline(always)]
pub fn flush_denormal(x: f64) -> f64 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

// ============================================================================
// Portable 128-bit Stereo f64x2 SIMD Wrapper (SSE2 / NEON / Scalar Fallback)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct F64x2(core::arch::x86_64::__m128d);

#[cfg(target_arch = "aarch64")]
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct F64x2(core::arch::aarch64::float64x2_t);

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[repr(align(16))]
#[derive(Clone, Copy)]
pub struct F64x2([f64; 2]);

impl core::fmt::Debug for F64x2 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (l, r) = self.to_tuple();
        f.debug_tuple("F64x2").field(&l).field(&r).finish()
    }
}

impl F64x2 {
    #[inline(always)]
    pub fn zero() -> Self {
        Self::splat(0.0)
    }

    #[inline(always)]
    pub fn new(l: f64, r: f64) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            // _mm_set_pd(hi, lo) puts `l` in lane 0 and `r` in lane 1.
            Self(core::arch::x86_64::_mm_set_pd(r, l))
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let arr = [l, r];
            Self(core::arch::aarch64::vld1q_f64(arr.as_ptr()))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self([l, r])
        }
    }

    #[inline(always)]
    pub fn splat(v: f64) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self(core::arch::x86_64::_mm_set1_pd(v))
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self(core::arch::aarch64::vdupq_n_f64(v))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self([v, v])
        }
    }

    #[inline(always)]
    pub fn to_tuple(self) -> (f64, f64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let mut arr = [0.0_f64; 2];
            core::arch::x86_64::_mm_storeu_pd(arr.as_mut_ptr(), self.0);
            (arr[0], arr[1])
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let mut arr = [0.0_f64; 2];
            core::arch::aarch64::vst1q_f64(arr.as_mut_ptr(), self.0);
            (arr[0], arr[1])
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            (self.0[0], self.0[1])
        }
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        let (l, r) = self.to_tuple();
        *self = Self::new(flush_denormal(l), flush_denormal(r));
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        let (l, r) = self.to_tuple();
        l == 0.0 && r == 0.0
    }
}

impl Add for F64x2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self(core::arch::x86_64::_mm_add_pd(self.0, rhs.0))
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self(core::arch::aarch64::vaddq_f64(self.0, rhs.0))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1]])
        }
    }
}

impl Sub for F64x2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self(core::arch::x86_64::_mm_sub_pd(self.0, rhs.0))
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self(core::arch::aarch64::vsubq_f64(self.0, rhs.0))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self([self.0[0] - rhs.0[0], self.0[1] - rhs.0[1]])
        }
    }
}

impl Mul for F64x2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Self(core::arch::x86_64::_mm_mul_pd(self.0, rhs.0))
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self(core::arch::aarch64::vmulq_f64(self.0, rhs.0))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self([self.0[0] * rhs.0[0], self.0[1] * rhs.0[1]])
        }
    }
}

/// Compact 32-byte 16-byte-aligned stereo DF2T state (shared across specialized filter kernels).
#[derive(Clone, Copy, Debug)]
pub struct StereoState2 {
    pub z1: F64x2,
    pub z2: F64x2,
}

impl StereoState2 {
    #[inline(always)]
    pub fn zero() -> Self {
        Self {
            z1: F64x2::zero(),
            z2: F64x2::zero(),
        }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.z1 = F64x2::zero();
        self.z2 = F64x2::zero();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.z1.flush_denormals();
        self.z2.flush_denormals();
    }
}

/// 3-mul Butterworth LP2 (`b0 == b2`, `b1 == 2 * b0`; bit-exact vs generic DF2T).
#[inline(always)]
fn tick_lp2(s: &mut StereoState2, x: F64x2, b0: F64x2, a1: F64x2, a2: F64x2) -> F64x2 {
    let bx = b0 * x;
    let y = bx + s.z1;
    s.z1 = (bx + bx) - a1 * y + s.z2;
    s.z2 = bx - a2 * y;
    y
}

/// 3-mul Butterworth HP2 (`b0 == b2`, `b1 == -2 * b0`; bit-exact vs generic DF2T).
#[inline(always)]
fn tick_hp2(s: &mut StereoState2, x: F64x2, b0: F64x2, a1: F64x2, a2: F64x2) -> F64x2 {
    let bx = b0 * x;
    let y = bx + s.z1;
    s.z1 = s.z2 - (bx + bx) - a1 * y;
    s.z2 = bx - a2 * y;
    y
}

/// 3-mul 2nd-order Allpass (`b0 == a2`, `b1 == a1`, `b2 == 1.0`).
#[inline(always)]
fn tick_ap2(s: &mut StereoState2, x: F64x2, a1: F64x2, a2: F64x2) -> F64x2 {
    let y = a2 * x + s.z1;
    s.z1 = a1 * (x - y) + s.z2;
    s.z2 = x - a2 * y;
    y
}

/// 2-mul 1st-order Allpass (`b0 == a1 == c`, `b1 == 1.0`, `b2 == a2 == 0.0`).
#[inline(always)]
fn tick_ap1(z1: &mut F64x2, x: F64x2, c: F64x2) -> F64x2 {
    let y = c * x + *z1;
    *z1 = x - c * y;
    y
}

/// 2-mul BS.1770-4 RLB High-Pass (`b0 == 1.0`, `b1 == -2.0`, `b2 == 1.0`).
#[inline(always)]
fn tick_rlb_hp2(s: &mut StereoState2, x: F64x2, a1: F64x2, a2: F64x2) -> F64x2 {
    let y = x + s.z1;
    s.z1 = s.z2 - (x + x) - a1 * y;
    s.z2 = x - a2 * y;
    y
}

// ============================================================================
// Coefficients
// ============================================================================

/// Shared biquad coefficients (normalized so a0 == 1.0).
#[derive(Clone, Copy, Debug)]
pub struct BiquadCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl BiquadCoeffs {
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    #[inline]
    fn clamp_freq(fs: f64, fc: f64) -> f64 {
        fc.clamp(5.0, fs * 0.46)
    }

    /// 2nd-order Butterworth low-pass filter (Q = 1/sqrt(2)).
    pub fn butterworth_lp(fs: f64, fc: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * FRAC_1_SQRT_2);

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) * inv_a0,
            b1: (1.0 - cos_w0) * inv_a0,
            b2: ((1.0 - cos_w0) * 0.5) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }

    /// 2nd-order Butterworth high-pass filter (Q = 1/sqrt(2)).
    pub fn butterworth_hp(fs: f64, fc: f64) -> Self {
        Self::highpass_q(fs, fc, FRAC_1_SQRT_2)
    }

    /// 2nd-order high-pass filter with configurable Q (e.g. Q = 0.500327 for ITU-R BS.1770-4 RLB).
    pub fn highpass_q(fs: f64, fc: f64, q: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q.max(0.1));

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) * inv_a0,
            b1: (-(1.0 + cos_w0)) * inv_a0,
            b2: ((1.0 + cos_w0) * 0.5) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }

    /// 1st-order allpass filter for stream phase rotation.
    pub fn allpass_1st(fs: f64, fc: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let t = (PI * fc / fs).tan();
        let c = (t - 1.0) / (t + 1.0);
        Self {
            b0: c,
            b1: 1.0,
            b2: 0.0,
            a1: c,
            a2: 0.0,
        }
    }

    /// 2nd-order allpass filter (Q = 1/sqrt(2) matches LR4 LP4 + HP4 sum exactly).
    pub fn allpass_2nd(fs: f64, fc: f64, q: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q.max(0.1));

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (1.0 - alpha) * inv_a0,
            b1: (-2.0 * cos_w0) * inv_a0,
            b2: (1.0 + alpha) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }

    /// RBJ Audio EQ Cookbook peaking filter.
    pub fn peaking_eq(fs: f64, fc: f64, q: f64, gain_db: f64) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::IDENTITY;
        }
        let fc = Self::clamp_freq(fs, fc);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q.max(0.15));

        let a0 = 1.0 + alpha / a;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (1.0 + alpha * a) * inv_a0,
            b1: (-2.0 * cos_w0) * inv_a0,
            b2: (1.0 - alpha * a) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha / a) * inv_a0,
        }
    }

    /// RBJ Audio EQ Cookbook low-shelf filter.
    pub fn low_shelf(fs: f64, fc: f64, slope: f64, gain_db: f64) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::IDENTITY;
        }
        let fc = Self::clamp_freq(fs, fc);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let s = slope.clamp(0.2, 2.0);
        let alpha = (sin_w0 * 0.5) * ((a + 1.0 / a) * (1.0 / s - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
            b1: (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0,
            b2: (a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
            a1: (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0,
            a2: ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
        }
    }

    /// RBJ Audio EQ Cookbook high-shelf filter.
    pub fn high_shelf(fs: f64, fc: f64, slope: f64, gain_db: f64) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::IDENTITY;
        }
        let fc = Self::clamp_freq(fs, fc);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let s = slope.clamp(0.2, 2.0);
        let alpha = (sin_w0 * 0.5) * ((a + 1.0 / a) * (1.0 / s - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
        }
    }

    /// RBJ constant 0 dB peak-gain bandpass filter (exact unity gain & 0 deg phase at fc).
    pub fn bandpass_peak_gain(fs: f64, fc: f64, q: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q.max(0.25));
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: alpha * inv_a0,
            b1: 0.0,
            b2: -alpha * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }

    /// Exact ITU-R BS.1770-4 Stage 1 K-weighting pre-filter (head-shadow high-shelf)
    /// computed from the bilinear-transformed analog prototype with tan prewarping
    /// so accuracy holds at any sample rate (44.1 / 48 / 96 / 192 kHz).
    pub fn bs1770_high_shelf(fs: f64) -> Self {
        let fs = fs.max(8000.0);
        let f0 = 1681.974450955533_f64;
        let g_db = 3.999843853973347_f64;
        let q = 0.7071752369554196_f64;
        let k = (PI * f0 / fs).tan();
        let vh = 10.0_f64.powf(g_db / 20.0);
        let vb = vh.powf(0.4996667741545416);
        let k2 = k * k;
        let k_over_q = k / q;
        let a0 = 1.0 + k_over_q + k2;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (vh + vb * k_over_q + k2) * inv_a0,
            b1: 2.0 * (k2 - vh) * inv_a0,
            b2: (vh - vb * k_over_q + k2) * inv_a0,
            a1: 2.0 * (k2 - 1.0) * inv_a0,
            a2: (1.0 - k_over_q + k2) * inv_a0,
        }
    }

    /// Exact ITU-R BS.1770-4 Stage 2 RLB high-pass weighting filter (tan-prewarped
    /// bilinear transform matching BS.1770-4 Table 2 at 48 kHz and scaling cleanly
    /// to 44.1 / 96 / 192 kHz).
    pub fn bs1770_rlb_highpass(fs: f64) -> Self {
        let fs = fs.max(8000.0);
        let f0 = 38.13547087602444_f64;
        let q = 0.5003270373238773_f64;
        let k = (PI * f0 / fs).tan();
        let k2 = k * k;
        let k_over_q = k / q;
        let a0 = 1.0 + k_over_q + k2;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: 2.0 * (k2 - 1.0) * inv_a0,
            a2: (1.0 - k_over_q + k2) * inv_a0,
        }
    }
}

/// Shared 24-byte coefficient block for Butterworth LP2 + matching AP2 (`Q = 1/sqrt(2)`).
#[derive(Clone, Copy, Debug)]
pub struct Lr4Coeffs {
    pub b0_lp: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Lr4Coeffs {
    pub fn new(fs: f64, fc: f64) -> Self {
        let fc = BiquadCoeffs::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * FRAC_1_SQRT_2);
        let inv_a0 = 1.0 / (1.0 + alpha);
        Self {
            b0_lp: ((1.0 - cos_w0) * 0.5) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }
}

/// Shared 24-byte coefficient block for 2nd-order Butterworth HP2 (`b0 == b2`, `b1 == -2*b0`).
#[derive(Clone, Copy, Debug)]
pub struct Hp2Coeffs {
    pub b0_hp: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Hp2Coeffs {
    pub fn new(fs: f64, fc: f64) -> Self {
        let fc = BiquadCoeffs::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * FRAC_1_SQRT_2);
        let inv_a0 = 1.0 / (1.0 + alpha);
        Self {
            b0_hp: ((1.0 + cos_w0) * 0.5) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }
}

// ============================================================================
// Stereo Filter Primitives
// ============================================================================

/// Stereo Direct Form II Transposed biquad filter with SIMD `F64x2` internal state.
#[derive(Clone, Copy, Debug)]
pub struct StereoBiquad {
    c: BiquadCoeffs,
    z1: F64x2,
    z2: F64x2,
}

impl StereoBiquad {
    pub fn new(c: BiquadCoeffs) -> Self {
        Self {
            c,
            z1: F64x2::zero(),
            z2: F64x2::zero(),
        }
    }

    pub fn set_coeffs(&mut self, c: BiquadCoeffs) {
        self.c = c;
    }

    pub fn reset(&mut self) {
        self.z1 = F64x2::zero();
        self.z2 = F64x2::zero();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.z1.flush_denormals();
        self.z2.flush_denormals();
    }

    #[inline(always)]
    pub fn is_zero_state(&self) -> bool {
        self.z1.is_zero() && self.z2.is_zero()
    }

    #[inline(always)]
    pub fn process_vec(&mut self, x: F64x2) -> F64x2 {
        let c = self.c;
        let y = F64x2::splat(c.b0) * x + self.z1;
        self.z1 = F64x2::splat(c.b1) * x - F64x2::splat(c.a1) * y + self.z2;
        self.z2 = F64x2::splat(c.b2) * x - F64x2::splat(c.a2) * y;
        y
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.process_vec(F64x2::new(l, r)).to_tuple()
    }
}

/// Specialized 2-mul ITU-R BS.1770-4 Stage 2 RLB High-Pass filter (`b0=1, b1=-2, b2=1`).
#[derive(Clone, Copy, Debug)]
pub struct StereoRlbHighpass {
    a1: f64,
    a2: f64,
    state: StereoState2,
}

impl StereoRlbHighpass {
    pub fn new(fs: f64) -> Self {
        let c = BiquadCoeffs::bs1770_rlb_highpass(fs);
        Self {
            a1: c.a1,
            a2: c.a2,
            state: StereoState2::zero(),
        }
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.state.flush_denormals();
    }

    #[inline(always)]
    pub fn process_vec(&mut self, x: F64x2) -> F64x2 {
        tick_rlb_hp2(
            &mut self.state,
            x,
            F64x2::splat(self.a1),
            F64x2::splat(self.a2),
        )
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.process_vec(F64x2::new(l, r)).to_tuple()
    }
}

/// Specialized 3-mul stereo Butterworth HP2 (e.g. Stage 1 subsonic 25 Hz HPF).
#[derive(Clone, Copy, Debug)]
pub struct StereoButterworthHp2 {
    c: Hp2Coeffs,
    state: StereoState2,
}

impl StereoButterworthHp2 {
    pub fn new(fs: f64, fc: f64) -> Self {
        Self {
            c: Hp2Coeffs::new(fs, fc),
            state: StereoState2::zero(),
        }
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.state.flush_denormals();
    }

    #[inline(always)]
    pub fn process_vec(&mut self, x: F64x2) -> F64x2 {
        tick_hp2(
            &mut self.state,
            x,
            F64x2::splat(self.c.b0_hp),
            F64x2::splat(self.c.a1),
            F64x2::splat(self.c.a2),
        )
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.process_vec(F64x2::new(l, r)).to_tuple()
    }
}

/// Linkwitz-Riley 4th-order (24 dB/oct) stereo crossover pair.
///
/// Exploits the exact bilinear Butterworth identity `LP4(z) + HP4(z) == AP2(z)` so each
/// split runs 2× LP2 + 1× AP2 (3 stereo biquads instead of 4) sharing 24 bytes of coefficients.
#[derive(Clone, Copy, Debug)]
pub struct StereoLr4Split {
    pub(crate) c: Lr4Coeffs,
    lp1: StereoState2,
    lp2: StereoState2,
    ap: StereoState2,
}

impl StereoLr4Split {
    pub fn new(fs: f64, fc: f64) -> Self {
        Self {
            c: Lr4Coeffs::new(fs, fc),
            lp1: StereoState2::zero(),
            lp2: StereoState2::zero(),
            ap: StereoState2::zero(),
        }
    }

    /// Update crossover cutoff frequency live without resetting filter delay state.
    pub fn set_freq(&mut self, fs: f64, fc: f64) {
        self.c = Lr4Coeffs::new(fs, fc);
    }

    pub fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
        self.ap.reset();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.lp1.flush_denormals();
        self.lp2.flush_denormals();
        self.ap.flush_denormals();
    }

    #[inline(always)]
    pub fn split_vec(&mut self, x: F64x2) -> (F64x2, F64x2) {
        let b0 = F64x2::splat(self.c.b0_lp);
        let a1 = F64x2::splat(self.c.a1);
        let a2 = F64x2::splat(self.c.a2);
        // lp1 and ap consume x independently (dual-issue ILP)
        let l1 = tick_lp2(&mut self.lp1, x, b0, a1, a2);
        let ap = tick_ap2(&mut self.ap, x, a1, a2);
        let low = tick_lp2(&mut self.lp2, l1, b0, a1, a2);
        (low, ap - low)
    }

    /// Evaluate `(LP4(x), AP2(x))` directly so callers computing `g_hi*HP4 + g_lo*LP4`
    /// can write `g_hi*AP2 + (g_lo - g_hi)*LP4` with zero extra work.
    #[inline(always)]
    pub fn split_lp_ap_vec(&mut self, x: F64x2) -> (F64x2, F64x2) {
        let b0 = F64x2::splat(self.c.b0_lp);
        let a1 = F64x2::splat(self.c.a1);
        let a2 = F64x2::splat(self.c.a2);
        let l1 = tick_lp2(&mut self.lp1, x, b0, a1, a2);
        let ap = tick_ap2(&mut self.ap, x, a1, a2);
        let low = tick_lp2(&mut self.lp2, l1, b0, a1, a2);
        (low, ap)
    }

    #[inline(always)]
    pub fn split(&mut self, l: f64, r: f64) -> ((f64, f64), (f64, f64)) {
        let (low, high) = self.split_vec(F64x2::new(l, r));
        (low.to_tuple(), high.to_tuple())
    }
}

/// Phase-exact Stage 3 Mono-Bass filter (`AP2(x_L, x_R) -/+ mix * LP4_mono(0.5*(x_L - x_R))`).
///
/// Uses 1 stereo AP2 + 2 scalar mono LP2 = 4 mono biquads (half the cost of a full LR4 split)
/// while producing the exact same output and phase response as LR4 split + low-side attenuation.
#[derive(Clone, Copy, Debug)]
pub struct MonoBassFilter {
    c: Lr4Coeffs,
    ap: StereoState2,
    side_lp1_z1: f64,
    side_lp1_z2: f64,
    side_lp2_z1: f64,
    side_lp2_z2: f64,
}

impl MonoBassFilter {
    pub fn new(fs: f64, fc: f64) -> Self {
        Self {
            c: Lr4Coeffs::new(fs, fc),
            ap: StereoState2::zero(),
            side_lp1_z1: 0.0,
            side_lp1_z2: 0.0,
            side_lp2_z1: 0.0,
            side_lp2_z2: 0.0,
        }
    }

    pub fn set_freq(&mut self, fs: f64, fc: f64) {
        self.c = Lr4Coeffs::new(fs, fc);
    }

    pub fn reset(&mut self) {
        self.ap.reset();
        self.side_lp1_z1 = 0.0;
        self.side_lp1_z2 = 0.0;
        self.side_lp2_z1 = 0.0;
        self.side_lp2_z2 = 0.0;
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.ap.flush_denormals();
        self.side_lp1_z1 = flush_denormal(self.side_lp1_z1);
        self.side_lp1_z2 = flush_denormal(self.side_lp1_z2);
        self.side_lp2_z1 = flush_denormal(self.side_lp2_z1);
        self.side_lp2_z2 = flush_denormal(self.side_lp2_z2);
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64, mono_mix: f64) -> (f64, f64) {
        let a1 = self.c.a1;
        let a2 = self.c.a2;
        let b0 = self.c.b0_lp;

        let ap = tick_ap2(&mut self.ap, F64x2::new(l, r), F64x2::splat(a1), F64x2::splat(a2));

        // Mono side LP4
        let s = 0.5 * (l - r);
        let bs1 = b0 * s;
        let y1 = bs1 + self.side_lp1_z1;
        self.side_lp1_z1 = (bs1 + bs1) - a1 * y1 + self.side_lp1_z2;
        self.side_lp1_z2 = bs1 - a2 * y1;

        let bs2 = b0 * y1;
        let low_s = bs2 + self.side_lp2_z1;
        self.side_lp2_z1 = (bs2 + bs2) - a1 * low_s + self.side_lp2_z2;
        self.side_lp2_z2 = bs2 - a2 * low_s;

        let (ap_l, ap_r) = ap.to_tuple();
        let d = mono_mix * low_s;
        (ap_l - d, ap_r + d)
    }
}

/// Linkwitz-Riley 4th-order low-pass filter only (used for harmonic-filtered bass clipper
/// and bass warmth sub-extractor).
#[derive(Clone, Copy, Debug)]
pub struct StereoLr4Lowpass {
    c: Lr4Coeffs,
    lp1: StereoState2,
    lp2: StereoState2,
}

impl StereoLr4Lowpass {
    pub fn new(fs: f64, fc: f64) -> Self {
        Self {
            c: Lr4Coeffs::new(fs, fc),
            lp1: StereoState2::zero(),
            lp2: StereoState2::zero(),
        }
    }

    pub fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.lp1.flush_denormals();
        self.lp2.flush_denormals();
    }

    #[inline(always)]
    pub fn process_vec(&mut self, x: F64x2) -> F64x2 {
        let b0 = F64x2::splat(self.c.b0_lp);
        let a1 = F64x2::splat(self.c.a1);
        let a2 = F64x2::splat(self.c.a2);
        let s1 = tick_lp2(&mut self.lp1, x, b0, a1, a2);
        tick_lp2(&mut self.lp2, s1, b0, a1, a2)
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.process_vec(F64x2::new(l, r)).to_tuple()
    }
}

/// 4-stage cascaded 1st-order allpass phase rotator (waveform symmetrizer).
///
/// Specialized 2-mul 1st-order allpass kernel (96 B total vs 288 B generic biquads).
#[derive(Clone, Copy, Debug)]
pub struct PhaseRotator {
    c: [f64; 4],
    z1: [F64x2; 4],
}

impl PhaseRotator {
    pub fn new(fs: f64) -> Self {
        let freqs = [160.0, 320.0, 640.0, 1280.0];
        let coeff = |fc: f64| {
            let fc = BiquadCoeffs::clamp_freq(fs, fc);
            let t = (PI * fc / fs).tan();
            (t - 1.0) / (t + 1.0)
        };
        Self {
            c: [
                coeff(freqs[0]),
                coeff(freqs[1]),
                coeff(freqs[2]),
                coeff(freqs[3]),
            ],
            z1: [F64x2::zero(); 4],
        }
    }

    pub fn reset(&mut self) {
        self.z1 = [F64x2::zero(); 4];
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        for z in &mut self.z1 {
            z.flush_denormals();
        }
    }

    #[inline(always)]
    pub fn process_vec(&mut self, mut x: F64x2) -> F64x2 {
        x = tick_ap1(&mut self.z1[0], x, F64x2::splat(self.c[0]));
        x = tick_ap1(&mut self.z1[1], x, F64x2::splat(self.c[1]));
        x = tick_ap1(&mut self.z1[2], x, F64x2::splat(self.c[2]));
        x = tick_ap1(&mut self.z1[3], x, F64x2::splat(self.c[3]));
        x
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.process_vec(F64x2::new(l, r)).to_tuple()
    }
}

/// Phase-aligned 7-band Linkwitz-Riley 4th-order binary-tree crossover.
///
/// Splits stereo audio into 7 bands at `[60, 150, 400, 1200, 3500, 9000]` Hz (or user custom
/// splits). Uses 26 SIMD stereo biquads (down from 32) and shares split coefficients across
/// all 8 phase-alignment allpasses (976 B total, down from 2,304 B).
#[derive(Clone, Copy, Debug)]
pub struct Crossover7Band {
    last_freqs: [f64; 6],

    // Root split at f3 (1200 Hz)
    split_f3: StereoLr4Split,

    // Cross-branch phase alignment (state-only; shares (a1, a2) from split_f*)
    low_ap_f4: StereoState2,
    low_ap_f5: StereoState2,
    high_ap_f1: StereoState2,
    high_ap_f0: StereoState2,
    high_ap_f2: StereoState2,

    // Low subtree: split at f1 (150 Hz) -> SubLow (<150) & LowMid (150..1200)
    split_f1: StereoLr4Split,
    sub_ap_f2: StereoState2,
    lowmid_ap_f0: StereoState2,
    split_f0: StereoLr4Split, // 60 Hz -> Band 0, Band 1
    split_f2: StereoLr4Split, // 400 Hz -> Band 2, Band 3

    // High subtree: split at f4 (3500 Hz) -> Band 4 & TopGroup (>3500)
    split_f4: StereoLr4Split,
    band4_ap_f5: StereoState2,
    split_f5: StereoLr4Split, // 9000 Hz -> Band 5, Band 6
}

impl Crossover7Band {
    pub fn new(fs: f64) -> Self {
        Self::new_with_freqs(fs, CROSSOVER_FREQS_HZ)
    }

    pub fn new_with_freqs(fs: f64, freqs: [f64; 6]) -> Self {
        let [f0, f1, f2, f3, f4, f5] = freqs;
        Self {
            last_freqs: freqs,
            split_f3: StereoLr4Split::new(fs, f3),
            low_ap_f4: StereoState2::zero(),
            low_ap_f5: StereoState2::zero(),
            high_ap_f1: StereoState2::zero(),
            high_ap_f0: StereoState2::zero(),
            high_ap_f2: StereoState2::zero(),
            split_f1: StereoLr4Split::new(fs, f1),
            sub_ap_f2: StereoState2::zero(),
            lowmid_ap_f0: StereoState2::zero(),
            split_f0: StereoLr4Split::new(fs, f0),
            split_f2: StereoLr4Split::new(fs, f2),
            split_f4: StereoLr4Split::new(fs, f4),
            band4_ap_f5: StereoState2::zero(),
            split_f5: StereoLr4Split::new(fs, f5),
        }
    }

    /// Update only changed crossover split frequencies live (zero reset, 1 `sin_cos` per split).
    pub fn set_freqs(&mut self, fs: f64, freqs: [f64; 6]) {
        if freqs[0].to_bits() != self.last_freqs[0].to_bits() {
            self.split_f0.set_freq(fs, freqs[0]);
            self.last_freqs[0] = freqs[0];
        }
        if freqs[1].to_bits() != self.last_freqs[1].to_bits() {
            self.split_f1.set_freq(fs, freqs[1]);
            self.last_freqs[1] = freqs[1];
        }
        if freqs[2].to_bits() != self.last_freqs[2].to_bits() {
            self.split_f2.set_freq(fs, freqs[2]);
            self.last_freqs[2] = freqs[2];
        }
        if freqs[3].to_bits() != self.last_freqs[3].to_bits() {
            self.split_f3.set_freq(fs, freqs[3]);
            self.last_freqs[3] = freqs[3];
        }
        if freqs[4].to_bits() != self.last_freqs[4].to_bits() {
            self.split_f4.set_freq(fs, freqs[4]);
            self.last_freqs[4] = freqs[4];
        }
        if freqs[5].to_bits() != self.last_freqs[5].to_bits() {
            self.split_f5.set_freq(fs, freqs[5]);
            self.last_freqs[5] = freqs[5];
        }
    }

    pub fn reset(&mut self) {
        self.split_f3.reset();
        self.low_ap_f4.reset();
        self.low_ap_f5.reset();
        self.high_ap_f1.reset();
        self.high_ap_f0.reset();
        self.high_ap_f2.reset();
        self.split_f1.reset();
        self.sub_ap_f2.reset();
        self.lowmid_ap_f0.reset();
        self.split_f0.reset();
        self.split_f2.reset();
        self.split_f4.reset();
        self.band4_ap_f5.reset();
        self.split_f5.reset();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.split_f3.flush_denormals();
        self.low_ap_f4.flush_denormals();
        self.low_ap_f5.flush_denormals();
        self.high_ap_f1.flush_denormals();
        self.high_ap_f0.flush_denormals();
        self.high_ap_f2.flush_denormals();
        self.split_f1.flush_denormals();
        self.sub_ap_f2.flush_denormals();
        self.lowmid_ap_f0.flush_denormals();
        self.split_f0.flush_denormals();
        self.split_f2.flush_denormals();
        self.split_f4.flush_denormals();
        self.band4_ap_f5.flush_denormals();
        self.split_f5.flush_denormals();
    }

    #[inline(always)]
    pub fn split_vec(&mut self, x: F64x2) -> [F64x2; NUM_BANDS] {
        let (low_g, high_g) = self.split_f3.split_vec(x);

        // Interleave independent low & high cross-branch alignment allpasses for ILP
        let f4_a1 = F64x2::splat(self.split_f4.c.a1);
        let f4_a2 = F64x2::splat(self.split_f4.c.a2);
        let f1_a1 = F64x2::splat(self.split_f1.c.a1);
        let f1_a2 = F64x2::splat(self.split_f1.c.a2);
        let low_a = tick_ap2(&mut self.low_ap_f4, low_g, f4_a1, f4_a2);
        let high_a = tick_ap2(&mut self.high_ap_f1, high_g, f1_a1, f1_a2);

        let f5_a1 = F64x2::splat(self.split_f5.c.a1);
        let f5_a2 = F64x2::splat(self.split_f5.c.a2);
        let f0_a1 = F64x2::splat(self.split_f0.c.a1);
        let f0_a2 = F64x2::splat(self.split_f0.c.a2);
        let low_a = tick_ap2(&mut self.low_ap_f5, low_a, f5_a1, f5_a2);
        let high_a = tick_ap2(&mut self.high_ap_f0, high_a, f0_a1, f0_a2);

        let f2_a1 = F64x2::splat(self.split_f2.c.a1);
        let f2_a2 = F64x2::splat(self.split_f2.c.a2);
        let (sub_low, low_mid) = self.split_f1.split_vec(low_a);
        let high_a = tick_ap2(&mut self.high_ap_f2, high_a, f2_a1, f2_a2);

        // Interleave low-subtree alignment and high-subtree root split
        let sub_low_a = tick_ap2(&mut self.sub_ap_f2, sub_low, f2_a1, f2_a2);
        let low_mid_a = tick_ap2(&mut self.lowmid_ap_f0, low_mid, f0_a1, f0_a2);
        let (b4_raw, top_g) = self.split_f4.split_vec(high_a);

        // Leaf splits (all 4 independent!)
        let (b0, b1) = self.split_f0.split_vec(sub_low_a);
        let (b2, b3) = self.split_f2.split_vec(low_mid_a);
        let b4 = tick_ap2(&mut self.band4_ap_f5, b4_raw, f5_a1, f5_a2);
        let (b5, b6) = self.split_f5.split_vec(top_g);

        [b0, b1, b2, b3, b4, b5, b6]
    }

    #[inline(always)]
    pub fn split(&mut self, l: f64, r: f64) -> [(f64, f64); NUM_BANDS] {
        let b = self.split_vec(F64x2::new(l, r));
        [
            b[0].to_tuple(),
            b[1].to_tuple(),
            b[2].to_tuple(),
            b[3].to_tuple(),
            b[4].to_tuple(),
            b[5].to_tuple(),
            b[6].to_tuple(),
        ]
    }
}

/// Phase-aligned 3-band Linkwitz-Riley 4th-order crossover (Low / Mid / High).
///
/// Uses 7 SIMD stereo biquads (down from 9) and shared coefficients (272 B total).
#[derive(Clone, Copy, Debug)]
pub struct Crossover3Band {
    split_low: StereoLr4Split,
    low_ap_high: StereoState2,
    split_high: StereoLr4Split,
}

impl Crossover3Band {
    pub fn new(fs: f64, f_low: f64, f_high: f64) -> Self {
        Self {
            split_low: StereoLr4Split::new(fs, f_low),
            low_ap_high: StereoState2::zero(),
            split_high: StereoLr4Split::new(fs, f_high),
        }
    }

    pub fn reset(&mut self) {
        self.split_low.reset();
        self.low_ap_high.reset();
        self.split_high.reset();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.split_low.flush_denormals();
        self.low_ap_high.flush_denormals();
        self.split_high.flush_denormals();
    }

    #[inline(always)]
    pub fn split_vec(&mut self, x: F64x2) -> [F64x2; 3] {
        let (low_raw, upper) = self.split_low.split_vec(x);
        let a1 = F64x2::splat(self.split_high.c.a1);
        let a2 = F64x2::splat(self.split_high.c.a2);
        let low = tick_ap2(&mut self.low_ap_high, low_raw, a1, a2);
        let (mid, high) = self.split_high.split_vec(upper);
        [low, mid, high]
    }

    #[inline(always)]
    pub fn split(&mut self, l: f64, r: f64) -> [(f64, f64); 3] {
        let b = self.split_vec(F64x2::new(l, r));
        [b[0].to_tuple(), b[1].to_tuple(), b[2].to_tuple()]
    }
}

/// Phase-aligned 4-band Linkwitz-Riley 4th-order binary-tree crossover (Low / Low-Mid / High-Mid / High).
///
/// Uses 11 SIMD stereo biquads (down from 14) and shared coefficients (424 B total).
#[derive(Clone, Copy, Debug)]
pub struct Crossover4Band {
    split_mid: StereoLr4Split,
    low_ap_high: StereoState2,
    high_ap_low: StereoState2,
    split_low: StereoLr4Split,
    split_high: StereoLr4Split,
}

impl Crossover4Band {
    pub fn new(fs: f64, f_low: f64, f_mid: f64, f_high: f64) -> Self {
        Self {
            split_mid: StereoLr4Split::new(fs, f_mid),
            low_ap_high: StereoState2::zero(),
            high_ap_low: StereoState2::zero(),
            split_low: StereoLr4Split::new(fs, f_low),
            split_high: StereoLr4Split::new(fs, f_high),
        }
    }

    pub fn reset(&mut self) {
        self.split_mid.reset();
        self.low_ap_high.reset();
        self.high_ap_low.reset();
        self.split_low.reset();
        self.split_high.reset();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.split_mid.flush_denormals();
        self.low_ap_high.flush_denormals();
        self.high_ap_low.flush_denormals();
        self.split_low.flush_denormals();
        self.split_high.flush_denormals();
    }

    #[inline(always)]
    pub fn split_vec(&mut self, x: F64x2) -> [F64x2; 4] {
        let (low_half, high_half) = self.split_mid.split_vec(x);
        let low_aligned = tick_ap2(
            &mut self.low_ap_high,
            low_half,
            F64x2::splat(self.split_high.c.a1),
            F64x2::splat(self.split_high.c.a2),
        );
        let high_aligned = tick_ap2(
            &mut self.high_ap_low,
            high_half,
            F64x2::splat(self.split_low.c.a1),
            F64x2::splat(self.split_low.c.a2),
        );
        let (b0, b1) = self.split_low.split_vec(low_aligned);
        let (b2, b3) = self.split_high.split_vec(high_aligned);
        [b0, b1, b2, b3]
    }

    #[inline(always)]
    pub fn split(&mut self, l: f64, r: f64) -> [(f64, f64); 4] {
        let b = self.split_vec(F64x2::new(l, r));
        [
            b[0].to_tuple(),
            b[1].to_tuple(),
            b[2].to_tuple(),
            b[3].to_tuple(),
        ]
    }
}

/// Perceptually weighted sidechain contour (4th-order configurable HPF + gentle HF roll-off)
/// using shared 3-mul HP2 coefficients and `F64x2` SIMD state.
#[derive(Clone, Copy, Debug)]
pub struct SidechainWeightFilter {
    hp_c: Hp2Coeffs,
    hpf1: StereoState2,
    hpf2: StereoState2,
    hf_tilt: StereoBiquad,
}

impl SidechainWeightFilter {
    pub fn new(fs: f64, hpf_hz: f64, hf_shelf_hz: f64, hf_shelf_db: f64) -> Self {
        Self {
            hp_c: Hp2Coeffs::new(fs, hpf_hz),
            hpf1: StereoState2::zero(),
            hpf2: StereoState2::zero(),
            hf_tilt: StereoBiquad::new(BiquadCoeffs::high_shelf(fs, hf_shelf_hz, 0.7, hf_shelf_db)),
        }
    }

    pub fn set_hpf(&mut self, fs: f64, hpf_hz: f64) {
        self.hp_c = Hp2Coeffs::new(fs, hpf_hz);
    }

    pub fn reset(&mut self) {
        self.hpf1.reset();
        self.hpf2.reset();
        self.hf_tilt.reset();
    }

    #[inline(always)]
    pub fn flush_denormals(&mut self) {
        self.hpf1.flush_denormals();
        self.hpf2.flush_denormals();
        self.hf_tilt.flush_denormals();
    }

    #[inline(always)]
    pub fn process_vec(&mut self, x: F64x2) -> F64x2 {
        let b0 = F64x2::splat(self.hp_c.b0_hp);
        let a1 = F64x2::splat(self.hp_c.a1);
        let a2 = F64x2::splat(self.hp_c.a2);
        let s1 = tick_hp2(&mut self.hpf1, x, b0, a1, a2);
        let s2 = tick_hp2(&mut self.hpf2, s1, b0, a1, a2);
        self.hf_tilt.process_vec(s2)
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.process_vec(F64x2::new(l, r)).to_tuple()
    }
}

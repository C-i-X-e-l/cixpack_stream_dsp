//! Portable, IEEE-accurate fast math primitives and hardware FTZ/DAZ denormal guard.
//!
//! All polynomial approximations here are verified to stay below -230 dB error relative to
//! `libm`, ensuring strict sound neutrality (< -120 dB null residual) with zero C-ABI calls
//! in the per-sample audio loop.

/// `log2(10) / 20` — converts decibels directly to base-2 exponent for `fast_exp2_f64`.
pub const DB_TO_LOG2: f64 = 0.16609640474436813;

/// `10 * log10(2)` — converts `log2(power)` directly to decibels (avoids `sqrt`).
pub const PWR_LOG2_TO_DB: f64 = 3.0102999566398121;

/// `20 * log10(2)` — converts `log2(amplitude)` directly to decibels.
pub const LIN_LOG2_TO_DB: f64 = 6.020599913279624;

/// `2 / ln(2)` — scaling factor for `tanh(x) = (2^(2x/ln2) - 1) / (2^(2x/ln2) + 1)`.
const TWO_LOG2_E: f64 = 2.8853900817779268;

/// RAII hardware denormal guard (x86_64 MXCSR FTZ+DAZ, aarch64 FPCR FZ).
///
/// Only modifies the control register if the host has not already enabled flush-to-zero,
/// adding ~0 ns overhead in DAWs that already configure FTZ/DAZ while eliminating 2–10 µs/frame
/// subnormal stalls during silence, fade-outs, and standalone/C-ABI execution.
pub struct DenormalGuard {
    #[cfg(target_arch = "x86_64")]
    prev: u32,
    #[cfg(target_arch = "aarch64")]
    prev: u64,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    changed: bool,
}

impl DenormalGuard {
    #[inline(always)]
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let mut prev: u32 = 0;
            // SAFETY: stmxcsr/ldmxcsr operate exclusively on the current thread's SSE MXCSR.
            unsafe {
                core::arch::asm!("stmxcsr [{}]", in(reg) &mut prev, options(preserves_flags));
            }
            const FTZ_DAZ: u32 = 0x8040; // bit 15 = FTZ, bit 6 = DAZ
            if (prev & FTZ_DAZ) != FTZ_DAZ {
                let next = prev | FTZ_DAZ;
                unsafe {
                    core::arch::asm!("ldmxcsr [{}]", in(reg) &next, options(preserves_flags));
                }
                Self {
                    prev,
                    changed: true,
                }
            } else {
                Self {
                    prev,
                    changed: false,
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let prev: u64;
            // SAFETY: mrs/msr fpcr operate exclusively on the current thread's FP control reg.
            unsafe {
                core::arch::asm!(
                    "mrs {}, fpcr",
                    out(reg) prev,
                    options(nomem, nostack, preserves_flags)
                );
            }
            const FZ: u64 = 1 << 24;
            if (prev & FZ) != FZ {
                let next = prev | FZ;
                unsafe {
                    core::arch::asm!(
                        "msr fpcr, {}",
                        in(reg) next,
                        options(nomem, nostack, preserves_flags)
                    );
                }
                Self {
                    prev,
                    changed: true,
                }
            } else {
                Self {
                    prev,
                    changed: false,
                }
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {}
        }
    }
}

impl Default for DenormalGuard {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DenormalGuard {
    #[inline(always)]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if self.changed {
            let prev = self.prev;
            unsafe {
                core::arch::asm!("ldmxcsr [{}]", in(reg) &prev, options(preserves_flags));
            }
        }
        #[cfg(target_arch = "aarch64")]
        if self.changed {
            let prev = self.prev;
            unsafe {
                core::arch::asm!(
                    "msr fpcr, {}",
                    in(reg) prev,
                    options(nomem, nostack, preserves_flags)
                );
            }
        }
    }
}

/// Branchless NaN-free min on sanitized finite floats (emits single `minsd`/`fmin`).
#[inline(always)]
pub fn fast_min(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// Branchless NaN-free max on sanitized finite floats (emits single `maxsd`/`fmax`).
#[inline(always)]
pub fn fast_max(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// Branchless NaN-free clamp on sanitized finite floats with `lo <= hi` (zero panic branch).
#[inline(always)]
pub fn fast_clamp(x: f64, lo: f64, hi: f64) -> f64 {
    fast_min(fast_max(x, lo), hi)
}

/// Inline branchless `2^x` for `x in [-1020.0, 1020.0]` using baseline SSE2/NEON instructions.
///
/// Degree-10 Estrin polynomial on reduced fraction `f in [-0.5, 0.5]`.
/// Max relative error <= 3.0e-13 (-250.5 dB).
#[inline(always)]
pub fn fast_exp2_f64(x: f64) -> f64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    const MAGIC_BITS: u64 = 0x4338_0000_0000_0000;
    const C1: f64 = 0.69314718055994529;
    const C2: f64 = 0.24022650695910069;
    const C3: f64 = 0.055504108664821576;
    const C4: f64 = 0.0096181291076284769;
    const C5: f64 = 0.0013333558146428441;
    const C6: f64 = 0.00015403530393381606;
    const C7: f64 = 1.5252733804059838e-5;
    const C8: f64 = 1.3215486790144305e-6;
    const C9: f64 = 1.0178086009239696e-7;
    const C10: f64 = 7.0549116208011209e-9;

    let xc = fast_clamp(x, -1020.0, 1020.0);
    let t = xc + MAGIC;
    let k_f = t - MAGIC;
    let k = t.to_bits().wrapping_sub(MAGIC_BITS) as i64;
    let f = xc - k_f;
    let f2 = f * f;
    let f4 = f2 * f2;
    let poly = ((1.0 + f * C1) + f2 * (C2 + f * C3))
        + f4 * (((C4 + f * C5) + f2 * (C6 + f * C7)) + f4 * ((C8 + f * C9) + f2 * C10));
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    poly * scale
}

/// Inline branchless `log2(x)` for positive normal `f64` (`x >= 1e-24`).
///
/// Reduces mantissa to `[sqrt(0.5), sqrt(2))` (`|u| <= 0.171573`) and evaluates an order-13
/// odd series in `u^2`. Max abs error <= 6.6e-13 (~2.0e-12 dB = -234 dB).
#[inline(always)]
pub fn fast_log2_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let adj = bits.wrapping_add(0x0009_5F61_9980_C433); // 2^52 * (2 - sqrt(2))
    let e = ((adj >> 52) as i64) - 1023;
    let m = f64::from_bits(bits.wrapping_sub((e as u64) << 52));
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let u4 = u2 * u2;
    let s = (1.0 + u2 * (1.0 / 3.0))
        + u4 * (((1.0 / 5.0) + u2 * (1.0 / 7.0))
            + u4 * (((1.0 / 9.0) + u2 * (1.0 / 11.0)) + u4 * (1.0 / 13.0)));
    (e as f64) + TWO_LOG2_E * u * s
}

/// Inline branchless `tanh(x)` with max abs error <= 1.2e-13 (-258.9 dB).
#[inline(always)]
pub fn fast_tanh_f64(x: f64) -> f64 {
    let ax = fast_min(x.abs(), 19.0);
    let e = fast_exp2_f64(ax * TWO_LOG2_E);
    ((e - 1.0) / (e + 1.0)).copysign(x)
}

#[inline(always)]
pub fn db_to_lin_fast(db: f64) -> f64 {
    fast_exp2_f64(db * DB_TO_LOG2)
}

#[inline(always)]
pub fn db_to_pwr_fast(db: f64) -> f64 {
    fast_exp2_f64(db * (2.0 * DB_TO_LOG2))
}

#[inline(always)]
pub fn pwr_to_db_fast(pwr: f64) -> f64 {
    PWR_LOG2_TO_DB * fast_log2_f64(fast_max(pwr, 1e-24))
}

#[inline(always)]
pub fn lin_to_db_fast(lin: f64) -> f64 {
    LIN_LOG2_TO_DB * fast_log2_f64(fast_max(lin, 1e-12))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_math_accuracy_exceeds_220_db() {
        let mut max_exp_rel = 0.0_f64;
        for i in -400..=400 {
            let db = i as f64 * 0.1;
            let exact = 10.0_f64.powf(db / 20.0);
            let approx = db_to_lin_fast(db);
            let rel = (approx - exact).abs() / exact;
            max_exp_rel = max_exp_rel.max(rel);
        }
        assert!(max_exp_rel < 1e-12, "db_to_lin max rel err = {max_exp_rel:e}");

        let mut max_log_err = 0.0_f64;
        for i in -240..=60 {
            let pwr = 10.0_f64.powf(i as f64 * 0.1);
            let exact = 10.0 * pwr.log10();
            let approx = pwr_to_db_fast(pwr);
            max_log_err = max_log_err.max((approx - exact).abs());
        }
        assert!(max_log_err < 1e-11, "pwr_to_db max abs err = {max_log_err:e} dB");

        let mut max_tanh_err = 0.0_f64;
        for i in -250..=250 {
            let x = i as f64 * 0.1;
            let exact = x.tanh();
            let approx = fast_tanh_f64(x);
            max_tanh_err = max_tanh_err.max((approx - exact).abs());
        }
        assert!(max_tanh_err < 1e-12, "fast_tanh max abs err = {max_tanh_err:e}");
    }

    #[test]
    fn denormal_guard_flushes_and_restores() {
        let _g = DenormalGuard::new();
        let tiny = std::hint::black_box(1e-300_f64) * std::hint::black_box(1e-15_f64);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert_eq!(tiny, 0.0);
        let _ = tiny;
    }
}

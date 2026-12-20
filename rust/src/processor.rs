//! 11-stage 7-band Stream Music Processor engine.
//!
//! Signal chain:
//! 1. Input trim + 25 Hz 2nd-order Butterworth subsonic HPF
//! 2. 4-stage allpass phase rotator (waveform symmetrizer, toggleable)
//! 3. Independent Mono Bass (phase-coherent LR4 split, 40-300 Hz configurable)
//! 4. Pre-AGC 3-band Dynamic Transient Restorer (crest-aware upward expansion for hot masters)
//! 5. Two-band dual-threshold gated Wideband AGC (perceptual sidechain EQ + bass coupling + persistence)
//! 6. 4-zone musical tone shaper (Deep Bass, Mid Bass, Presence, Highs) + Bass Harmonic Warmth
//! 7. WB1 Pre-multiband wideband progressive glue compressor (perceptual sidechain)
//! 8. Phase-aligned 7-band LR4 multiband engine:
//!    - per-band configurable downward noise gate (true noise-floor thresholds: -72..-80 dBFS)
//!    - per-band RMS compressor with progressive nonlinear release + kick transient punch
//!    - inter-band gain coupling
//!    - TRUE multiband adaptive target-width stereo imaging (Bands 3..7, boost & attenuation)
//!    - per-band fast peak limiters + dedicated HF de-esser / brilliance limiter (Bands 6..7)
//! 9. Post-multiband wideband glue / density compressor (WB2) with perceptual sidechain
//! 10. 4-band priority-protected distortion-controlled final peak stage (200/900/2800 Hz LR4 +
//!     ceiling-tied harmonic bass clipper + sustained-RMS IMD governors + 2x/4x half-band clippers
//!     + independent 4-band S-curve lookahead limiters + broadband-only 4x safety clipper)
//! 11. Post-clipper treble trim shelf -> S-curve 5 ms lookahead 4x true-peak ceiling limiter

use crate::biquad::{
    flush_denormal, BiquadCoeffs, Crossover3Band, Crossover7Band, F64x2, MonoBassFilter,
    PhaseRotator, SidechainWeightFilter, StereoBiquad, StereoButterworthHp2, StereoLr4Lowpass,
    StereoLr4Split, StereoRlbHighpass, NUM_BANDS,
};
use crate::fastmath::{
    db_to_lin_fast, db_to_pwr_fast, fast_clamp, fast_max, fast_min, fast_tanh_f64, lin_to_db_fast,
    pwr_to_db_fast, DenormalGuard,
};
use crate::limiter::{FinalLimiterClipper, FinalStageControls};
use crate::params::{DspMetrics, DspParams, MeterFrame};

/// Control-rate decimation for slow AGC / multiband / stereo / transient gain computers (~0.08 ms @ 48 kHz).
pub(crate) const CTRL_DECIM: u32 = 4;

/// Number of stereo-managed upper bands (Bands 3..7 -> indices 2..7).
const NUM_STEREO_BANDS: usize = 5;

/// Compile-time RMS vs peak detector selector per band (Bands 1..3 and 6..7 use 2-pole RMS).
pub(crate) const LIM_USE_RMS: [bool; NUM_BANDS] = [true, true, true, false, false, true, true];

/// Per-band crest-factor squared multiplier for RMS peak limiters (Bands 1..2: 2.0, Band 3: 2.4, Bands 6..7: 3.5).
pub(crate) const LIM_CREST_K: [f64; NUM_BANDS] = [2.0, 2.0, 2.4, 1.0, 1.0, 3.5, 3.5];

/// Exact power-domain equivalents for BS.1770 LUFS thresholds (`10^((LUFS + 0.691) / 10)`).
pub(crate) const LUFS_MINUS_38_PWR: f64 = 0.0001858232279629329;
pub(crate) const LUFS_MINUS_42_PWR: f64 = 7.3977559507440745e-5;
pub(crate) const LUFS_PLUS_12_PWR: f64 = 18.58232279629328;
pub(crate) const REL_GATE_MINUS_4_5_DB_PWR: f64 = 0.35481338923357547;
pub(crate) const TR_MED_MINUS_48_PWR: f64 = 1.5848931924611141e-5; // 10^(-48/10)
pub(crate) const TR_SPIKE_HALF_DB_RATIO: f64 = 1.1220184543019633; // 10^(0.5/10)

#[inline(always)]
pub(crate) fn db_to_lin(db: f64) -> f64 {
    db_to_lin_fast(db)
}

#[inline(always)]
pub(crate) fn lin_to_db(lin: f64) -> f64 {
    lin_to_db_fast(lin)
}

#[inline(always)]
pub(crate) fn pwr_to_db(pwr: f64) -> f64 {
    pwr_to_db_fast(pwr)
}

#[inline(always)]
pub(crate) fn one_pole_coeff(fs: f64, tau_sec: f64) -> f64 {
    (-1.0 / (fs * tau_sec.max(1e-5))).exp()
}

/// Exact bitwise equality check across all 66 fields of `DspParams` (zero allocation, no UB padding).
#[inline]
pub(crate) fn params_bitwise_eq(a: &DspParams, b: &DspParams) -> bool {
    a.enabled == b.enabled
        && a.phase_rotator_enabled == b.phase_rotator_enabled
        && a.agc_enabled == b.agc_enabled
        && a.bass_mono_enabled == b.bass_mono_enabled
        && a.stereo_width_enabled == b.stereo_width_enabled
        && a.input_gain_db.to_bits() == b.input_gain_db.to_bits()
        && a.final_drive_db.to_bits() == b.final_drive_db.to_bits()
        && a.range_pct.to_bits() == b.range_pct.to_bits()
        && a.power_pct.to_bits() == b.power_pct.to_bits()
        && a.speed_pct.to_bits() == b.speed_pct.to_bits()
        && a.deep_bass_db.to_bits() == b.deep_bass_db.to_bits()
        && a.bass_shape_pct.to_bits() == b.bass_shape_pct.to_bits()
        && a.stereo_width_pct.to_bits() == b.stereo_width_pct.to_bits()
        && a.bass_mono_freq_hz.to_bits() == b.bass_mono_freq_hz.to_bits()
        && a.output_ceiling_dbtp.to_bits() == b.output_ceiling_dbtp.to_bits()
        && a.agc_freeze_db.to_bits() == b.agc_freeze_db.to_bits()
        && a.agc_max_range_db.to_bits() == b.agc_max_range_db.to_bits()
        && a.band_coupling_pct.to_bits() == b.band_coupling_pct.to_bits()
        && a.bass_clip_pct.to_bits() == b.bass_clip_pct.to_bits()
        && a.clipper_softness_pct.to_bits() == b.clipper_softness_pct.to_bits()
        && a.mid_bass_db.to_bits() == b.mid_bass_db.to_bits()
        && a.presence_db.to_bits() == b.presence_db.to_bits()
        && a.highs_db.to_bits() == b.highs_db.to_bits()
        && a.agc_gate_slow_db.to_bits() == b.agc_gate_slow_db.to_bits()
        && a.agc_gate_persist_ms.to_bits() == b.agc_gate_persist_ms.to_bits()
        && a.agc_speed_pct.to_bits() == b.agc_speed_pct.to_bits()
        && a.agc_sidechain_hpf_hz.to_bits() == b.agc_sidechain_hpf_hz.to_bits()
        && a.progressive_release_pct.to_bits() == b.progressive_release_pct.to_bits()
        && a.glue_density_pct.to_bits() == b.glue_density_pct.to_bits()
        && a.noise_gate_depth_db.to_bits() == b.noise_gate_depth_db.to_bits()
        && a.kick_punch_pct.to_bits() == b.kick_punch_pct.to_bits()
        && a.bass_warmth_pct.to_bits() == b.bass_warmth_pct.to_bits()
        && a.hf_limit_db.to_bits() == b.hf_limit_db.to_bits()
        && a.clip_vs_limit_pct.to_bits() == b.clip_vs_limit_pct.to_bits()
        && a.stereo_max_boost_db.to_bits() == b.stereo_max_boost_db.to_bits()
        && a.stereo_max_atten_db.to_bits() == b.stereo_max_atten_db.to_bits()
        && a.transient_restore_pct.to_bits() == b.transient_restore_pct.to_bits()
        && a.agc_bass_coupling_pct.to_bits() == b.agc_bass_coupling_pct.to_bits()
        && a.wb1_density_pct.to_bits() == b.wb1_density_pct.to_bits()
        && a.noise_gate_thresh_db.to_bits() == b.noise_gate_thresh_db.to_bits()
        && a.final_treble_db.to_bits() == b.final_treble_db.to_bits()
        && a.bass_impact_pct.to_bits() == b.bass_impact_pct.to_bits()
        && a.bass_punch_pct.to_bits() == b.bass_punch_pct.to_bits()
        && a.transient_restore_enabled == b.transient_restore_enabled
        && a.deharsh_enabled == b.deharsh_enabled
        && a.deharsh_speed_pct.to_bits() == b.deharsh_speed_pct.to_bits()
        && a.output_gain_db.to_bits() == b.output_gain_db.to_bits()
        && a.output_auto_gain_enabled == b.output_auto_gain_enabled
        && a.multiband_enabled == b.multiband_enabled
        && a.density_enabled == b.density_enabled
        && a.punch_enabled == b.punch_enabled
        && a.low_end_enabled == b.low_end_enabled
        && a.clarity_enabled == b.clarity_enabled
        && a.final_limiter_enabled == b.final_limiter_enabled
        && a.agc_target_db.to_bits() == b.agc_target_db.to_bits()
        && a.band_mute_mask == b.band_mute_mask
        && a.band_solo_mask == b.band_solo_mask
        && a.output_target_lock_enabled == b.output_target_lock_enabled
        && a.output_lufs_target_db.to_bits() == b.output_lufs_target_db.to_bits()
        && a.stereo_preserve_pan_enabled == b.stereo_preserve_pan_enabled
        && (0..4).all(|i| a.stereo_band_trim_pct[i].to_bits() == b.stereo_band_trim_pct[i].to_bits())
        && (0..6).all(|i| a.crossover_freqs_hz[i].to_bits() == b.crossover_freqs_hz[i].to_bits())
        && (0..NUM_BANDS).all(|i| {
            a.band_trim_db[i].to_bits() == b.band_trim_db[i].to_bits()
                && a.band_attack_scale[i].to_bits() == b.band_attack_scale[i].to_bits()
                && a.band_release_scale[i].to_bits() == b.band_release_scale[i].to_bits()
                && a.band_thresh_offset_db[i].to_bits() == b.band_thresh_offset_db[i].to_bits()
                && a.band_lim_offset_db[i].to_bits() == b.band_lim_offset_db[i].to_bits()
        })
}

/// Per-band nominal target levels (dBFS after -18.0 dB default wideband AGC, matching typical
/// music spectral tilt so bands center near 0 dB instead of riding in constant upward boost).
const BAND_BASE_TARGET_DB: [f64; NUM_BANDS] = [
    -30.5, // Band 1: < 60 Hz (sub foundation)
    -26.0, // Band 2: 60 - 150 Hz (kick/bass punch)
    -26.0, // Band 3: 150 - 400 Hz (warmth, controlled mud)
    -25.5, // Band 4: 400 - 1200 Hz (core vocal body)
    -27.5, // Band 5: 1200 - 3500 Hz (vocal presence)
    -32.0, // Band 6: 3500 - 9000 Hz (crisp detail)
    -37.0, // Band 7: > 9000 Hz (shimmering air)
];

/// Natural per-band base attack times (seconds).
const BAND_BASE_ATTACK_S: [f64; NUM_BANDS] = [0.032, 0.022, 0.015, 0.010, 0.007, 0.0045, 0.003];

/// Natural per-band base release times (seconds).
const BAND_BASE_RELEASE_S: [f64; NUM_BANDS] = [0.340, 0.250, 0.190, 0.150, 0.120, 0.095, 0.080];

/// Per-band RMS detector averaging windows (seconds).
const BAND_RMS_WINDOW_S: [f64; NUM_BANDS] = [0.038, 0.026, 0.018, 0.013, 0.009, 0.007, 0.006];

/// Per-band noise gate threshold offsets relative to `noise_gate_thresh_db` (default -74 dBFS -> -74..-80 dBFS).
pub(crate) const BAND_NG_REL_DB: [f64; NUM_BANDS] = [0.0, 2.0, 2.0, 2.0, 0.0, -2.0, -6.0];

/// Per-band fast peak limiter thresholds relative to nominal target (dB above target).
/// Bands 1..3 use ripple-free 2-pole RMS detection + 9.0-9.5 dB headroom so bass/low-mid punch
/// never buzzes; Bands 4..5 get 9.0 dB transient headroom; Bands 6..7 use 9.5 dB base headroom
/// (above +5.4 dB RMS crest factor) so De-Harsh gently trims only genuine harsh peaks/cymbals.
const BAND_PEAK_LIM_HEADROOM_DB: [f64; NUM_BANDS] = [9.5, 9.5, 9.0, 9.0, 9.0, 9.5, 9.5];

/// Natural target S/M stereo width ratios at 100% Adaptive Width for Bands 3..7.
const STEREO_BASE_TARGET_RATIO: [f64; NUM_STEREO_BANDS] = [
    0.42, // Band 3: 150 - 400 Hz (Low-Mid, warm & controlled)
    0.52, // Band 4: 400 - 1200 Hz (Core Vocal, natural stereo body)
    0.62, // Band 5: 1.2 - 3.5 kHz (Presence, balanced spread)
    0.70, // Band 6: 3.5 - 9 kHz (Brilliance, open stereo)
    0.78, // Band 7: > 9 kHz (Air, lush shimmer)
];

/// Per-band stereo controller attack/release smoothing windows (seconds).
const STEREO_BAND_TAU_S: [f64; NUM_STEREO_BANDS] = [0.220, 0.180, 0.150, 0.120, 0.100];

/// ITU-R BS.1770-4 / EBU R128 histogram layout: 320 bins covering [-70.0, +10.0) LUFS at 0.25 LU resolution.
const R128_HIST_BINS: usize = 320;
const R128_HIST_MIN_LUFS: f64 = -70.0;
const R128_HIST_STEP_LU: f64 = 0.25;
const R128_RING_BLOCKS: usize = 30; // 30 x 100 ms = 3.0 s Short-Term window

/// Zero-allocation ITU-R BS.1770-4 / EBU R128 / EBU Tech 3342 loudness meter.
/// Computes smooth Momentary (400 ms), Short-Term (3.0 s), dual-gated Integrated (-70 LUFS / -10 LU),
/// and Loudness Range LRA (P95 - P10 with -20 LU relative gate). Heap-boxed on `StreamProcessor`.
#[derive(Clone, Debug)]
pub(crate) struct EbuR128Meter {
    k_shelf: StereoBiquad,
    k_hpf: StereoRlbHighpass,
    mom_pwr_ema: f64,
    mom_ema_alpha: f64,
    block_len: usize,
    inv_block_len: f64,
    cur_sum: f64,
    cur_count: usize,
    blocks: [f64; R128_RING_BLOCKS],
    block_head: usize,
    blocks_filled: usize,
    int_counts: [u32; R128_HIST_BINS],
    int_power_sum: [f64; R128_HIST_BINS],
    int_total_n: u64,
    int_total_pwr: f64,
    int_max_bin: usize,
    lra_counts: [u32; R128_HIST_BINS],
    lra_power_sum: [f64; R128_HIST_BINS],
    lra_total_n: u64,
    lra_total_pwr: f64,
    lra_max_bin: usize,
    short_term_lufs: f64,
    control_lufs: f64,
    integrated_lufs: f64,
    lra_lu: f64,
}

impl EbuR128Meter {
    pub(crate) fn new(fs: f64) -> Self {
        let block_len = (fs * 0.100).round().max(1.0) as usize;
        Self {
            // Exact ITU-R BS.1770-4 K-weighting: tan-prewarped Stage 1 shelf + Stage 2 RLB HPF
            k_shelf: StereoBiquad::new(BiquadCoeffs::bs1770_high_shelf(fs)),
            k_hpf: StereoRlbHighpass::new(fs),
            mom_pwr_ema: 0.0,
            mom_ema_alpha: 1.0 - one_pole_coeff(fs, 0.400),
            block_len,
            inv_block_len: 1.0 / (block_len as f64),
            cur_sum: 0.0,
            cur_count: 0,
            blocks: [0.0; R128_RING_BLOCKS],
            block_head: 0,
            blocks_filled: 0,
            int_counts: [0; R128_HIST_BINS],
            int_power_sum: [0.0; R128_HIST_BINS],
            int_total_n: 0,
            int_total_pwr: 0.0,
            int_max_bin: 0,
            lra_counts: [0; R128_HIST_BINS],
            lra_power_sum: [0.0; R128_HIST_BINS],
            lra_total_n: 0,
            lra_total_pwr: 0.0,
            lra_max_bin: 0,
            short_term_lufs: -70.0,
            control_lufs: -70.0,
            integrated_lufs: -70.0,
            lra_lu: 0.0,
        }
    }

    /// Full transport reset: clears K-weighting filters, sliding ring buffer, and long-term histograms.
    pub(crate) fn reset(&mut self) {
        self.k_shelf.reset();
        self.k_hpf.reset();
        self.mom_pwr_ema = 0.0;
        self.cur_sum = 0.0;
        self.cur_count = 0;
        self.blocks.fill(0.0);
        self.block_head = 0;
        self.blocks_filled = 0;
        self.short_term_lufs = -70.0;
        self.control_lufs = -70.0;
        self.reset_integrated();
    }

    /// Clears long-term Integrated (I) and Loudness Range (LRA) histograms without disrupting live M/S.
    pub(crate) fn reset_integrated(&mut self) {
        self.int_counts.fill(0);
        self.int_power_sum.fill(0.0);
        self.int_total_n = 0;
        self.int_total_pwr = 0.0;
        self.int_max_bin = 0;
        self.lra_counts.fill(0);
        self.lra_power_sum.fill(0.0);
        self.lra_total_n = 0;
        self.lra_total_pwr = 0.0;
        self.lra_max_bin = 0;
        self.integrated_lufs = -70.0;
        self.lra_lu = 0.0;
    }

    #[inline(always)]
    pub(crate) fn flush_denormals(&mut self) {
        self.k_shelf.flush_denormals();
        self.k_hpf.flush_denormals();
        self.mom_pwr_ema = flush_denormal(self.mom_pwr_ema);
    }

    #[inline(always)]
    fn power_to_lufs(pwr: f64) -> f64 {
        if pwr > 1e-12 {
            (-0.691 + 10.0 * pwr.log10()).clamp(-70.0, 12.0)
        } else {
            -70.0
        }
    }

    #[inline(always)]
    fn bin_for_lufs(lufs: f64) -> usize {
        (((lufs - R128_HIST_MIN_LUFS) * (1.0 / R128_HIST_STEP_LU)).floor() as isize)
            .clamp(0, (R128_HIST_BINS - 1) as isize) as usize
    }

    #[inline(always)]
    pub(crate) fn accumulate_power(&mut self, z: f64) {
        self.mom_pwr_ema += self.mom_ema_alpha * (z - self.mom_pwr_ema);
        self.cur_sum += z;
        self.cur_count += 1;
        if self.cur_count >= self.block_len {
            let block_pwr = self.cur_sum * self.inv_block_len;
            self.cur_sum = 0.0;
            self.cur_count = 0;
            self.commit_block(block_pwr);
        }
    }

    #[inline(always)]
    fn process(&mut self, l: f64, r: f64) {
        let kv = self.k_hpf.process_vec(self.k_shelf.process_vec(F64x2::new(l, r)));
        let (kl, kr) = kv.to_tuple();
        self.accumulate_power(kl * kl + kr * kr);
    }

    #[cold]
    #[inline(never)]
    fn commit_block(&mut self, block_pwr: f64) {
        self.blocks[self.block_head] = block_pwr;
        self.block_head = (self.block_head + 1) % R128_RING_BLOCKS;
        if self.blocks_filled < R128_RING_BLOCKS {
            self.blocks_filled += 1;
        }

        // 1. Exact 400 ms Momentary block -> EBU R128 dual-gated Integrated histogram
        if self.blocks_filled >= 4 {
            let mut sum4 = 0.0_f64;
            for k in 1..=4 {
                let idx = (self.block_head + R128_RING_BLOCKS - k) % R128_RING_BLOCKS;
                sum4 += self.blocks[idx];
            }
            let m_pwr = sum4 * 0.25;
            let m_lufs = Self::power_to_lufs(m_pwr);
            if m_lufs >= R128_HIST_MIN_LUFS {
                let b = Self::bin_for_lufs(m_lufs);
                let prev = self.int_counts[b];
                self.int_counts[b] = prev.saturating_add(1);
                if self.int_counts[b] > prev {
                    self.int_total_n += 1;
                }
                self.int_power_sum[b] += m_pwr;
                self.int_total_pwr += m_pwr;
                if b > self.int_max_bin {
                    self.int_max_bin = b;
                }
                self.recompute_integrated();
            }
        }

        // 2. Short-Term loudness (grows smoothly from 400 ms -> exact 3.0 s window)
        let n_st = self.blocks_filled;
        if n_st >= 4 {
            let mut sum_st = 0.0_f64;
            for k in 1..=n_st {
                let idx = (self.block_head + R128_RING_BLOCKS - k) % R128_RING_BLOCKS;
                sum_st += self.blocks[idx];
            }
            let st_pwr = sum_st / (n_st as f64);
            let st_lufs = Self::power_to_lufs(st_pwr);
            self.control_lufs = st_lufs;
            self.short_term_lufs = st_lufs;

            // 3. Exact 3.0 s Short-Term block -> EBU Tech 3342 LRA histogram
            if n_st >= R128_RING_BLOCKS && st_lufs >= R128_HIST_MIN_LUFS {
                let b = Self::bin_for_lufs(st_lufs);
                let prev = self.lra_counts[b];
                self.lra_counts[b] = prev.saturating_add(1);
                if self.lra_counts[b] > prev {
                    self.lra_total_n += 1;
                }
                self.lra_power_sum[b] += st_pwr;
                self.lra_total_pwr += st_pwr;
                if b > self.lra_max_bin {
                    self.lra_max_bin = b;
                }
                self.recompute_lra();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn recompute_integrated(&mut self) {
        if self.int_total_n == 0 || self.int_total_pwr <= 1e-15 {
            self.integrated_lufs = -70.0;
            return;
        }
        let gamma_r = -0.691 + 10.0 * (self.int_total_pwr / (self.int_total_n as f64)).log10() - 10.0;
        let start_b = (((gamma_r - R128_HIST_MIN_LUFS) * (1.0 / R128_HIST_STEP_LU) - 0.5).ceil()
            as isize)
            .clamp(0, R128_HIST_BINS as isize) as usize;
        let mut gated_n = 0_u64;
        let mut gated_pwr = 0.0_f64;
        for b in start_b..=self.int_max_bin {
            let c = self.int_counts[b];
            if c > 0 {
                let center = R128_HIST_MIN_LUFS + ((b as f64) + 0.5) * R128_HIST_STEP_LU;
                if center >= gamma_r {
                    gated_n += c as u64;
                    gated_pwr += self.int_power_sum[b];
                }
            }
        }
        if gated_n > 0 && gated_pwr > 1e-15 {
            self.integrated_lufs = Self::power_to_lufs(gated_pwr / (gated_n as f64));
        } else {
            self.integrated_lufs = -70.0;
        }
    }

    #[cold]
    #[inline(never)]
    fn recompute_lra(&mut self) {
        if self.lra_total_n < 2 || self.lra_total_pwr <= 1e-15 {
            self.lra_lu = 0.0;
            return;
        }
        // EBU Tech 3342 relative gate: -20.0 LU below absolute-gated mean power
        let gamma_lra =
            -0.691 + 10.0 * (self.lra_total_pwr / (self.lra_total_n as f64)).log10() - 20.0;
        let start_b = (((gamma_lra - R128_HIST_MIN_LUFS) * (1.0 / R128_HIST_STEP_LU) - 0.5).ceil()
            as isize)
            .clamp(0, R128_HIST_BINS as isize) as usize;
        let mut gated_n = 0_u64;
        let mut first_bin = R128_HIST_BINS;
        let mut last_bin = 0_usize;
        for b in start_b..=self.lra_max_bin {
            let c = self.lra_counts[b];
            if c > 0 {
                let center = R128_HIST_MIN_LUFS + ((b as f64) + 0.5) * R128_HIST_STEP_LU;
                if center >= gamma_lra {
                    if first_bin == R128_HIST_BINS {
                        first_bin = b;
                    }
                    last_bin = b;
                    gated_n += c as u64;
                }
            }
        }
        if gated_n < 2 || first_bin >= last_bin {
            self.lra_lu = 0.0;
            return;
        }
        // Single-pass p10 + p95 interpolation across active bins
        let t10 = 0.10 * (gated_n as f64);
        let t95 = 0.95 * (gated_n as f64);
        let mut p10 = R128_HIST_MIN_LUFS + ((last_bin as f64) + 0.5) * R128_HIST_STEP_LU;
        let mut p95 = p10;
        let mut got10 = false;
        let mut cum = 0.0_f64;
        for b in first_bin..=last_bin {
            let c = self.lra_counts[b] as f64;
            if c > 0.0 {
                let next_cum = cum + c;
                if !got10 && next_cum >= t10 {
                    let frac_in_bin = ((t10 - cum) / c).clamp(0.0, 1.0);
                    p10 = R128_HIST_MIN_LUFS + ((b as f64) + frac_in_bin) * R128_HIST_STEP_LU;
                    got10 = true;
                }
                if next_cum >= t95 {
                    let frac_in_bin = ((t95 - cum) / c).clamp(0.0, 1.0);
                    p95 = R128_HIST_MIN_LUFS + ((b as f64) + frac_in_bin) * R128_HIST_STEP_LU;
                    break;
                }
                cum = next_cum;
            }
        }
        self.lra_lu = (p95 - p10).clamp(0.0, 40.0);
    }

    #[inline(always)]
    pub(crate) fn momentary_pwr(&self) -> f64 {
        self.mom_pwr_ema
    }

    #[inline(always)]
    pub(crate) fn momentary_lufs(&self) -> f64 {
        Self::power_to_lufs(self.mom_pwr_ema)
    }

    #[inline(always)]
    pub(crate) fn short_term_lufs(&self) -> f64 {
        if self.blocks_filled >= 4 {
            self.short_term_lufs
        } else {
            self.momentary_lufs()
        }
    }

    #[inline(always)]
    pub(crate) fn control_lufs(&self) -> f64 {
        if self.blocks_filled >= 4 {
            self.control_lufs
        } else {
            self.momentary_lufs()
        }
    }

    #[inline(always)]
    pub(crate) fn integrated_lufs(&self) -> f64 {
        self.integrated_lufs
    }

    #[inline(always)]
    pub(crate) fn lra_lu(&self) -> f64 {
        self.lra_lu
    }
}

/// Precomputed per-block derived scalars (refreshed every 64 samples).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DerivedControls {
    pub(crate) in_gain_lin: f64,
    pub(crate) out_gain_pre_lin: f64,
    pub(crate) out_gain_post_lin: f64,
    pub(crate) coupling_norm: f64,
    pub(crate) prog_rel_norm: f64,
    pub(crate) noise_gate_depth_db: f64,
    pub(crate) noise_gate_base_db: f64,
    pub(crate) bass_warmth_norm: f64,
    pub(crate) bass_impact_norm: f64,
    pub(crate) bass_punch_norm: f64,
    pub(crate) transient_restore_norm: f64,

    // Stage 5: Two-band dual-threshold AGC
    pub(crate) agc_target_db: f64,
    pub(crate) agc_bass_target_db: f64,
    pub(crate) agc_max_boost_db: f64,
    pub(crate) agc_max_cut_db: f64,
    pub(crate) agc_strength: f64,
    pub(crate) agc_bass_coupling: f64,
    pub(crate) agc_att_in: f64,
    pub(crate) agc_att_out: f64,
    pub(crate) agc_rel_in: f64,
    pub(crate) agc_rel_out: f64,
    pub(crate) agc_rel_slow_gate: f64,
    pub(crate) agc_relax_c: f64,
    pub(crate) agc_persist_ticks: u64,

    // Stage 7: Pre-multiband WB1 progressive glue
    pub(crate) wb1_norm: f64,
    pub(crate) wb1_slope: f64,
    pub(crate) wb1_thresh_db: f64,
    pub(crate) wb1_thresh_pwr: f64,
    pub(crate) wb1_max_cut_db: f64,
    pub(crate) wb1_att_c: f64,
    pub(crate) wb1_rel_c_base: f64,
    pub(crate) wb1_rel_c_fast: f64,
    pub(crate) wb1_makeup_lin: f64,

    // Stage 8: Multiband dynamics
    pub(crate) mb_slope: f64,
    pub(crate) mb_up_limit: f64,
    pub(crate) mb_max_cut_db: f64,
    pub(crate) mb_att_c: [f64; NUM_BANDS],
    pub(crate) mb_rel_c_base: [f64; NUM_BANDS],
    pub(crate) mb_rel_c_fast: [f64; NUM_BANDS],
    pub(crate) mb_up_rel_c: f64,
    pub(crate) mb_target_db: [f64; NUM_BANDS],
    pub(crate) mb_lim_thresh_lin: [f64; NUM_BANDS],
    pub(crate) mb_lim_pwr_thresh: [f64; NUM_BANDS],
    pub(crate) mb_lim_thresh_div_sqrt_k: [f64; NUM_BANDS],
    pub(crate) mb_eff_lim_att_alpha: [f64; NUM_BANDS],
    pub(crate) mb_eff_lim_rel_alpha: [f64; NUM_BANDS],
    pub(crate) band_post_trim_lin: [f64; NUM_BANDS],
    pub(crate) band_audition_target: [f64; NUM_BANDS],
    pub(crate) makeup_lin: f64,

    // Stage 8b: Multiband adaptive target-width stereo (Bands 3..7)
    stereo_enabled: bool,
    stereo_preserve_pan: bool,
    stereo_width_scale: f64,
    stereo_target_ratio: [f64; NUM_STEREO_BANDS],
    stereo_min_gain: f64,
    stereo_max_gain: f64,

    // Stage 8c: High-frequency De-Harsh speed overrides on Bands 6 & 7
    pub(crate) deharsh_enabled: bool,

    // Stage 9: Post-multiband wideband glue / density (WB2)
    pub(crate) glue_norm: f64,
    pub(crate) glue_slope: f64,
    pub(crate) glue_thresh_db: f64,
    pub(crate) glue_thresh_pwr: f64,
    pub(crate) glue_max_cut_db: f64,
    pub(crate) glue_att_c: f64,
    pub(crate) glue_rel_c_base: f64,
    pub(crate) glue_rel_c_fast: f64,
    pub(crate) glue_makeup_lin: f64,

    // Stages 10 & 11: Split-band distortion-controlled final clipper + ceiling-tied bass clipper + 5 ms TP limiter
    pub(crate) final_ctrl: FinalStageControls,
}

/// Zero gated numeric section parameters when their section toggles are disabled.
/// Used both at construction (preventing startup EQ/treble surges) and as slew targets
/// (allowing section toggles to crossfade smoothly over 25 ms with zero audio pops).
pub(crate) fn effective_section_targets(mut p: DspParams) -> DspParams {
    let mb_on = p.multiband_enabled != 0;
    let dens_on = mb_on && p.density_enabled != 0;
    let punch_on = mb_on && p.punch_enabled != 0;
    let low_on = p.low_end_enabled != 0;
    let clar_on = p.clarity_enabled != 0;
    let lim_on = p.final_limiter_enabled != 0;
    if !mb_on {
        p.band_trim_db = [0.0; NUM_BANDS];
    }
    if !dens_on {
        p.range_pct = 0.0;
        p.power_pct = 0.0;
        p.wb1_density_pct = 0.0;
        p.glue_density_pct = 0.0;
        p.noise_gate_depth_db = 0.0;
    }
    if !punch_on {
        p.bass_impact_pct = 0.0;
        p.bass_punch_pct = 0.0;
        p.kick_punch_pct = 0.0;
    }
    if !low_on {
        p.deep_bass_db = 0.0;
        p.mid_bass_db = 0.0;
        p.bass_warmth_pct = 0.0;
    }
    if !clar_on {
        p.presence_db = 0.0;
        p.highs_db = 0.0;
        p.final_treble_db = 0.0;
    }
    if p.transient_restore_enabled == 0 {
        p.transient_restore_pct = 0.0;
    }
    if p.deharsh_enabled == 0 {
        p.hf_limit_db = 0.0;
    }
    if !lim_on {
        p.final_drive_db = 0.0;
        p.bass_clip_pct = 0.0;
        p.clip_vs_limit_pct = 0.0;
    }
    p
}

impl DerivedControls {
    pub(crate) fn compute(fs: f64, p: &DspParams) -> Self {
        let ctrl_fs = fs / CTRL_DECIM as f64;
        // All gated numeric fields are already smoothly slewed toward 0.0 in `smooth_params`
        // whenever a section toggle is OFF — reading them directly guarantees click-free fades!
        let range_norm = (p.range_pct as f64 / 100.0).clamp(0.0, 1.0);
        let power_norm = (p.power_pct as f64 / 100.0).clamp(0.0, 1.0);
        let speed_norm = (p.speed_pct as f64 / 100.0).clamp(0.0, 1.0);
        let agc_speed_norm = (p.agc_speed_pct as f64 / 100.0).clamp(0.0, 1.0);
        let width_scale = (p.stereo_width_pct as f64 / 100.0).clamp(0.0, 2.0);
        let coupling_norm = (p.band_coupling_pct as f64 / 100.0).clamp(0.0, 1.0);
        let bass_clip_norm = (p.bass_clip_pct as f64 / 100.0).clamp(0.0, 1.0);
        let clip_softness = (p.clipper_softness_pct as f64 / 100.0).clamp(0.0, 1.0);
        let prog_rel_norm = (p.progressive_release_pct as f64 / 100.0).clamp(0.0, 1.0);
        let glue_norm = (p.glue_density_pct as f64 / 100.0).clamp(0.0, 1.0);
        let kick_punch_norm = (p.kick_punch_pct as f64 / 100.0).clamp(0.0, 1.0);
        let bass_warmth_norm = (p.bass_warmth_pct as f64 / 100.0).clamp(0.0, 1.0);
        let bass_impact_norm = (p.bass_impact_pct as f64 / 100.0).clamp(0.0, 1.0);
        let bass_punch_norm = (p.bass_punch_pct as f64 / 100.0).clamp(0.0, 1.0);
        let hf_limit_db = (p.hf_limit_db as f64).clamp(0.0, 12.0);
        let deharsh_active = hf_limit_db > 0.05;
        let deharsh_speed_norm = (p.deharsh_speed_pct as f64 / 100.0).clamp(0.0, 1.0);
        let clip_vs_limit_norm = (p.clip_vs_limit_pct as f64 / 100.0).clamp(0.0, 1.0);
        let transient_restore_norm = (p.transient_restore_pct as f64 / 100.0).clamp(0.0, 1.0);
        let agc_bass_coupling = (p.agc_bass_coupling_pct as f64 / 100.0).clamp(0.0, 1.0);
        let wb1_norm = (p.wb1_density_pct as f64 / 100.0).clamp(0.0, 1.0);
        let deep_bass_db = p.deep_bass_db as f64;
        let mid_bass_db = p.mid_bass_db as f64;
        let ceiling_lin = db_to_lin(p.output_ceiling_dbtp as f64);

        // Stage 5: Two-band AGC timings, target level & cap (independent of multiband Range, up to +/- 24 dB)
        let agc_target_db = (p.agc_target_db as f64).clamp(-26.0, -8.0);
        // Offset relative to -18.0 dB baseline so multiband targets, band limiters, WB1, and WB2
        // genuinely track `agc_target_db` (lowering AGC target creates true open headroom & higher PLR).
        let agc_ref_offset_db = agc_target_db + 18.0;
        let agc_bass_target_db = agc_target_db - 3.0;
        let agc_speed_mult = 2.0 * (0.20_f64).powf(agc_speed_norm);
        let agc_limit_db = (p.agc_max_range_db as f64).clamp(0.0, 24.0);
        let agc_persist_ticks = ((p.agc_gate_persist_ms as f64 * 0.001) * ctrl_fs).round() as u64;

        // Stage 7: Pre-multiband WB1 smooth progressive bus-glue compressor (accounts for ~3.5 dB 220 Hz SC HPF)
        let wb1_ratio = 1.25 + 2.75 * wb1_norm;
        let wb1_slope = 1.0 - 1.0 / wb1_ratio;
        let wb1_thresh_db = (agc_target_db - 0.3) - 4.4 * wb1_norm;
        let wb1_thresh_pwr = db_to_pwr_fast(wb1_thresh_db);
        let wb1_max_cut_db = -7.5 * wb1_norm;
        let wb1_rel_s = 0.340 * (1.35 - 0.65 * speed_norm);
        let wb1_makeup_lin = if wb1_norm > 0.0 {
            db_to_lin(2.0 * wb1_norm)
        } else {
            1.0
        };

        // Stage 8: 7-band multiband timings, kick punch, HF de-esser, and expert per-band scales
        let p08 = power_norm.powf(0.80);
        let mb_ratio = 1.0 + 13.0 * (p08 * p08);
        let mb_slope = 1.0 - 1.0 / mb_ratio;
        let mb_max_boost_db = 8.5 * range_norm;
        let mb_up_limit = mb_max_boost_db * (0.30 + 0.70 * power_norm);
        let mb_max_cut_db = -18.0 * (0.25 + 0.75 * range_norm);
        let mb_time_scale = 2.4 * (0.145_f64).powf(speed_norm);
        // Dedicated slow upward band boost release (1.35 - 2.25 s) prevents quiet bridges & fades from surging
        let mb_up_rel_c = one_pole_coeff(ctrl_fs, 1.8 * (1.25 - 0.50 * speed_norm));
        let makeup_db = 5.2 * p08;
        let makeup_lin = db_to_lin(makeup_db);

        let mut mb_att_c = [0.0_f64; NUM_BANDS];
        let mut mb_rel_c_base = [0.0_f64; NUM_BANDS];
        let mut mb_rel_c_fast = [0.0_f64; NUM_BANDS];
        let mut mb_target_db = [0.0_f64; NUM_BANDS];
        let mut mb_lim_thresh_lin = [1.0_f64; NUM_BANDS];
        let mut mb_lim_pwr_thresh = [1.0_f64; NUM_BANDS];
        let mut mb_lim_thresh_div_sqrt_k = [1.0_f64; NUM_BANDS];
        let mut mb_eff_lim_att_alpha = [0.0_f64; NUM_BANDS];
        let mut mb_eff_lim_rel_alpha = [0.0_f64; NUM_BANDS];
        let mut band_post_trim_lin = [1.0_f64; NUM_BANDS];
        let mut band_audition_target = [1.0_f64; NUM_BANDS];
        let solo_mask = p.band_solo_mask & 0x7F;
        let mute_mask = p.band_mute_mask & 0x7F;
        for b in 0..NUM_BANDS {
            let bit = 1_u32 << b;
            let audible = if solo_mask != 0 {
                (solo_mask & bit) != 0
            } else {
                (mute_mask & bit) == 0
            };
            band_audition_target[b] = if audible { 1.0 } else { 0.0 };
        }

        // Stage 8c: High-frequency De-Harsh limiter speed scaling on Bands 6 & 7
        // 50% = exact 1.0x reference timing; 0% = 2.5x smoother; 100% = 0.4x faster
        let deharsh_time_mult = 2.5 * (0.4 / 2.5_f64).powf(deharsh_speed_norm);
        let deharsh_att_c = [
            one_pole_coeff(fs, (0.0004 + 0.00025 * 1.0) * deharsh_time_mult),
            one_pole_coeff(fs, 0.0004 * deharsh_time_mult),
        ];
        let deharsh_rel_c = [
            one_pole_coeff(fs, (0.030 + 0.008 * 1.0) * deharsh_time_mult),
            one_pole_coeff(fs, 0.030 * deharsh_time_mult),
        ];

        for b in 0..NUM_BANDS {
            let punch_att_add = match b {
                0 => 0.018 * kick_punch_norm,
                1 => 0.022 * kick_punch_norm,
                _ => 0.0,
            };
            let att_s = (BAND_BASE_ATTACK_S[b] * mb_time_scale + punch_att_add)
                * p.band_attack_scale[b] as f64;
            let rel_s = BAND_BASE_RELEASE_S[b] * mb_time_scale * p.band_release_scale[b] as f64;
            mb_att_c[b] = one_pole_coeff(ctrl_fs, att_s);
            mb_rel_c_base[b] = one_pole_coeff(ctrl_fs, rel_s);
            mb_rel_c_fast[b] = one_pole_coeff(ctrl_fs, rel_s / (1.0 + 2.6 * prog_rel_norm));

            let bass_band_offset = match b {
                0 => deep_bass_db * 0.40,
                1 => mid_bass_db * 0.40,
                _ => 0.0,
            };
            let target_db = BAND_BASE_TARGET_DB[b]
                + agc_ref_offset_db
                + p.band_trim_db[b] as f64
                + p.band_thresh_offset_db[b] as f64
                + bass_band_offset;
            mb_target_db[b] = target_db;
            // Residual direct spectral EQ trim when multiband compression slope < 1.0,
            // so dragging the 7-band Graphic EQ handles gives full +/-12 dB shaping at any Density!
            // (`p.band_trim_db` slews cleanly to 0.0 when `multiband_enabled == 0`.)
            let trim_db = p.band_trim_db[b] as f64;
            band_post_trim_lin[b] = if trim_db == 0.0 {
                1.0
            } else {
                db_to_lin((1.0 - mb_slope) * trim_db)
            };

            let hf_tighten = match b {
                5 => -0.55 * hf_limit_db,
                6 => -0.45 * hf_limit_db,
                _ => 0.0,
            };
            // Bypass per-band peak limiters smoothly when multiband Density is off/zero
            // (except Bands 6 & 7 whenever De-Harsh is explicitly active).
            let lim_thresh_db = if power_norm < 0.005 && !(b >= 5 && deharsh_active) {
                24.0
            } else {
                let low_power_lift = if b >= 5 && deharsh_active {
                    (1.0 - power_norm) * 4.0
                } else {
                    (1.0 - power_norm) * 14.0
                };
                BAND_BASE_TARGET_DB[b]
                    + agc_ref_offset_db
                    + mb_slope * (trim_db + bass_band_offset)
                    + BAND_PEAK_LIM_HEADROOM_DB[b]
                    + p.band_lim_offset_db[b] as f64
                    + hf_tighten
                    + low_power_lift
            };
            let lim_lin = db_to_lin(lim_thresh_db);
            mb_lim_thresh_lin[b] = lim_lin;
            let lim_safe = lim_lin.max(1e-12);
            mb_lim_pwr_thresh[b] = (lim_safe * lim_safe) / LIM_CREST_K[b];
            mb_lim_thresh_div_sqrt_k[b] = lim_lin / LIM_CREST_K[b].sqrt();

            let (eff_att_c, eff_rel_c) = if b >= 5 && deharsh_active {
                (deharsh_att_c[b - 5], deharsh_rel_c[b - 5])
            } else {
                let (lim_att_s, lim_rel_s) = match b {
                    0 => (0.0080, 0.110),
                    1 => (0.0050, 0.085),
                    2 => (0.0030, 0.070),
                    _ => (
                        0.0004 + 0.00025 * (6 - b) as f64,
                        0.030 + 0.008 * (6 - b) as f64,
                    ),
                };
                (one_pole_coeff(fs, lim_att_s), one_pole_coeff(fs, lim_rel_s))
            };
            mb_eff_lim_att_alpha[b] = 1.0 - eff_att_c;
            mb_eff_lim_rel_alpha[b] = 1.0 - eff_rel_c;
        }

        // Stage 8b: Multiband adaptive target-width stereo targets for Bands 3..7
        // 0% = full mono, 100% = balanced natural stereo, 200% = maximum wide expansion
        let zone_map: [usize; NUM_STEREO_BANDS] = [0, 1, 2, 3, 3];
        let mut stereo_target_ratio = [0.5_f64; NUM_STEREO_BANDS];
        for sb in 0..NUM_STEREO_BANDS {
            let zone_trim = (p.stereo_band_trim_pct[zone_map[sb]] as f64 / 100.0).clamp(-0.5, 0.5);
            let scale = (width_scale * (1.0 + 0.85 * zone_trim)).clamp(0.0, 2.5);
            stereo_target_ratio[sb] = (STEREO_BASE_TARGET_RATIO[sb] * scale).clamp(0.0, 1.45);
        }
        let stereo_min_gain = db_to_lin(-(p.stereo_max_atten_db as f64).clamp(0.0, 12.0));
        let stereo_max_gain = db_to_lin((p.stereo_max_boost_db as f64).clamp(0.0, 12.0));

        // Stage 9: Post-multiband smooth wideband bus-glue compressor (WB2)
        // Referenced to nominal post-multiband sidechain level (`agc_target_db + makeup_db - 2.95 dB`)
        // so defaults yield smooth ~0.6-1.2 dB glue without fast transient pumping.
        let glue_ratio = 1.25 + 3.25 * glue_norm;
        let glue_slope = 1.0 - 1.0 / glue_ratio;
        let wb2_nom_db = agc_target_db + makeup_db;
        let glue_thresh_db = (wb2_nom_db - 2.95) - 4.2 * glue_norm;
        let glue_thresh_pwr = db_to_pwr_fast(glue_thresh_db);
        let glue_max_cut_db = -7.5 * glue_norm;
        let glue_rel_s = 0.280 * (1.35 - 0.65 * speed_norm);
        let glue_makeup_lin = if glue_norm > 0.0 {
            db_to_lin(2.2 * glue_norm)
        } else {
            1.0
        };

        let out_gain_db = p.output_gain_db as f64;
        Self {
            in_gain_lin: if p.input_gain_db == 0.0 {
                1.0
            } else {
                db_to_lin(p.input_gain_db as f64)
            },
            // Split manual Output Trim: positive boost feeds BEFORE Stage 10/11 (ceiling guaranteed!),
            // negative trim attenuates cleanly AFTER Stage 11 with zero extra limiting.
            out_gain_pre_lin: if out_gain_db > 0.0 {
                db_to_lin(out_gain_db)
            } else {
                1.0
            },
            out_gain_post_lin: if out_gain_db < 0.0 {
                db_to_lin(out_gain_db)
            } else {
                1.0
            },
            coupling_norm,
            prog_rel_norm,
            noise_gate_depth_db: (p.noise_gate_depth_db as f64).clamp(0.0, 24.0),
            noise_gate_base_db: (p.noise_gate_thresh_db as f64).clamp(-90.0, -45.0),
            bass_warmth_norm,
            bass_impact_norm,
            bass_punch_norm,
            transient_restore_norm,
            agc_target_db,
            agc_bass_target_db,
            agc_max_boost_db: agc_limit_db,
            agc_max_cut_db: -agc_limit_db,
            // Decoupled from multiband Power so Transparent Leveler and Multiband-OFF still level tracks cleanly
            agc_strength: 0.88,
            agc_bass_coupling,
            agc_att_in: one_pole_coeff(ctrl_fs, 2.2 * agc_speed_mult),
            agc_att_out: one_pole_coeff(ctrl_fs, 0.32 * agc_speed_mult),
            agc_rel_in: one_pole_coeff(ctrl_fs, 4.5 * agc_speed_mult),
            agc_rel_out: one_pole_coeff(ctrl_fs, 1.05 * agc_speed_mult),
            agc_rel_slow_gate: one_pole_coeff(ctrl_fs, 7.5 * agc_speed_mult),
            agc_relax_c: one_pole_coeff(ctrl_fs, 25.0),
            agc_persist_ticks,
            wb1_norm,
            wb1_slope,
            wb1_thresh_db,
            wb1_thresh_pwr,
            wb1_max_cut_db,
            wb1_att_c: one_pole_coeff(ctrl_fs, 0.048),
            wb1_rel_c_base: one_pole_coeff(ctrl_fs, wb1_rel_s),
            wb1_rel_c_fast: one_pole_coeff(ctrl_fs, wb1_rel_s / (1.0 + 2.4 * prog_rel_norm)),
            wb1_makeup_lin,
            mb_slope,
            mb_up_limit,
            mb_max_cut_db,
            mb_att_c,
            mb_rel_c_base,
            mb_rel_c_fast,
            mb_up_rel_c,
            mb_target_db,
            mb_lim_thresh_lin,
            mb_lim_pwr_thresh,
            mb_lim_thresh_div_sqrt_k,
            mb_eff_lim_att_alpha,
            mb_eff_lim_rel_alpha,
            band_post_trim_lin,
            band_audition_target,
            makeup_lin,
            stereo_enabled: p.stereo_width_enabled != 0,
            stereo_preserve_pan: p.stereo_preserve_pan_enabled != 0,
            stereo_width_scale: width_scale,
            stereo_target_ratio,
            stereo_min_gain,
            stereo_max_gain,
            deharsh_enabled: deharsh_active,
            glue_norm,
            glue_slope,
            glue_thresh_db,
            glue_thresh_pwr,
            glue_max_cut_db,
            glue_att_c: one_pole_coeff(ctrl_fs, 0.024),
            glue_rel_c_base: one_pole_coeff(ctrl_fs, glue_rel_s),
            glue_rel_c_fast: one_pole_coeff(ctrl_fs, glue_rel_s / (1.0 + 2.0 * prog_rel_norm)),
            glue_makeup_lin,
            final_ctrl: FinalStageControls::compute(
                fs,
                p.final_limiter_enabled != 0,
                p.final_drive_db as f64,
                ceiling_lin,
                clip_softness,
                speed_norm,
                clip_vs_limit_norm,
                bass_clip_norm,
            ),
        }
    }
}

/// Stage 4: Pre-AGC 3-band crest-aware dynamic transient restorer (source restoration).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TransientBandState {
    pub(crate) fast_sq: f64,
    pub(crate) med_sq: f64,
    pub(crate) long_rms_sq: f64,
    pub(crate) peak_env: f64,
    pub(crate) boost_db: f64,
    pub(crate) gain_lin: f64,
    pub(crate) gain_lin_step: f64,
    pub(crate) fast_alpha: f64,
    pub(crate) med_alpha: f64,
    pub(crate) long_alpha: f64,
    pub(crate) peak_rel_c: f64,
    pub(crate) att_c: f64,
    pub(crate) rel_c: f64,
}

impl TransientBandState {
    pub(crate) fn new(fs: f64, fast_s: f64, med_s: f64, rel_s: f64) -> Self {
        let ctrl_fs = fs / CTRL_DECIM as f64;
        Self {
            fast_sq: 1e-8,
            med_sq: 1e-8,
            long_rms_sq: 1e-6,
            peak_env: 1e-3,
            boost_db: 0.0,
            gain_lin: 1.0,
            gain_lin_step: 0.0,
            fast_alpha: 1.0 - one_pole_coeff(fs, fast_s),
            med_alpha: 1.0 - one_pole_coeff(fs, med_s),
            long_alpha: 1.0 - one_pole_coeff(fs, 0.400),
            peak_rel_c: one_pole_coeff(fs, 0.400),
            att_c: one_pole_coeff(ctrl_fs, 0.0015),
            rel_c: one_pole_coeff(ctrl_fs, rel_s),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.fast_sq = 1e-8;
        self.med_sq = 1e-8;
        self.long_rms_sq = 1e-6;
        self.peak_env = 1e-3;
        self.boost_db = 0.0;
        self.gain_lin = 1.0;
        self.gain_lin_step = 0.0;
    }
}

/// Dynamic low-end transient enhancer (used for Bass Impact 40-100 Hz and Bass Punch 75-185 Hz).
/// Strictly transient-driven (`fast > slow` energy ratio): 0.0 dB on steady tones, punchy bloom on drum hits.
#[derive(Clone, Copy, Debug)]
struct BassTransientUnit {
    hpf: StereoBiquad,
    lpf: StereoBiquad,
    fast_sq: f64,
    slow_sq: f64,
    env: f64,
    fast_alpha: f64,
    slow_alpha: f64,
    att_alpha: f64,
    rel_alpha: f64,
}

impl BassTransientUnit {
    fn new(fs: f64, lo_hz: f64, hi_hz: f64, fast_s: f64, slow_s: f64, att_s: f64, rel_s: f64) -> Self {
        Self {
            hpf: StereoBiquad::new(BiquadCoeffs::butterworth_hp(fs, lo_hz)),
            lpf: StereoBiquad::new(BiquadCoeffs::butterworth_lp(fs, hi_hz)),
            fast_sq: 1e-7,
            slow_sq: 1e-7,
            env: 0.0,
            fast_alpha: 1.0 - one_pole_coeff(fs, fast_s),
            slow_alpha: 1.0 - one_pole_coeff(fs, slow_s),
            att_alpha: 1.0 - one_pole_coeff(fs, att_s),
            rel_alpha: 1.0 - one_pole_coeff(fs, rel_s),
        }
    }

    fn reset(&mut self) {
        self.hpf.reset();
        self.lpf.reset();
        self.fast_sq = 1e-7;
        self.slow_sq = 1e-7;
        self.env = 0.0;
    }

    #[inline(always)]
    pub(crate) fn flush_denormals(&mut self) {
        self.hpf.flush_denormals();
        self.lpf.flush_denormals();
        self.fast_sq = flush_denormal(self.fast_sq);
        self.slow_sq = flush_denormal(self.slow_sq);
        self.env = flush_denormal(self.env);
    }

    #[inline(always)]
    fn process(&mut self, l: f64, r: f64, amount: f64, saturate_boost: bool) -> (f64, f64) {
        let bv = self.lpf.process_vec(self.hpf.process_vec(F64x2::new(l, r)));
        let (bl, br) = bv.to_tuple();
        let pwr = 0.5 * (bl * bl + br * br);
        self.fast_sq += self.fast_alpha * (pwr - self.fast_sq);
        self.slow_sq += self.slow_alpha * (pwr - self.slow_sq);

        let target = if self.slow_sq > 1e-9 && self.fast_sq > self.slow_sq * 1.15 {
            fast_clamp((self.fast_sq / self.slow_sq).sqrt() - 1.07, 0.0, 2.2)
        } else {
            0.0
        };
        let a = if target > self.env {
            self.att_alpha
        } else {
            self.rel_alpha
        };
        self.env += a * (target - self.env);

        let gain = self.env * amount;
        if gain <= 1e-5 {
            return (0.0, 0.0);
        }
        if saturate_boost {
            let sl = bl * gain;
            let sr = br * gain;
            (
                sl / (1.0 + 0.65 * sl * sl).sqrt(),
                sr / (1.0 + 0.65 * sr * sr).sqrt(),
            )
        } else {
            (bl * gain, br * gain)
        }
    }
}

/// Per-band dynamics state.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BandState {
    pub(crate) rms_sq: f64,
    pub(crate) comp_gain_db: f64,
    pub(crate) gate_gain_db: f64,
    pub(crate) comp_gain_lin: f64,
    pub(crate) comp_gain_lin_step: f64,
    pub(crate) lim_gain: f64,
    pub(crate) audition_gain: f64,
    pub(crate) lim_pwr1: f64,
    pub(crate) lim_pwr2: f64,
    pub(crate) lim_pwr_alpha: f64,
    pub(crate) rms_alpha: f64,
}

impl BandState {
    pub(crate) fn new(fs: f64, band_idx: usize) -> Self {
        // Bands 1..3 (< 400 Hz, customizable down to 85 Hz) use a smooth 2-pole cascaded RMS detector
        // so bass & low-mid waves are never half-cycle rectified into 500 Hz buzzing/fuzz harmonics.
        // Bands 6 & 7 (3.5-20 kHz) use a fast 2.2 ms 2-pole RMS detector (CCIF 19+20 kHz IMD < -90 dB).
        let lim_pwr_s = match band_idx {
            0 => 0.0120,
            1 => 0.0075,
            2 => 0.0045,
            _ => 0.0022,
        };
        Self {
            rms_sq: 0.0,
            comp_gain_db: 0.0,
            gate_gain_db: 0.0,
            comp_gain_lin: 1.0,
            comp_gain_lin_step: 0.0,
            lim_gain: 1.0,
            audition_gain: 1.0,
            lim_pwr1: 0.0,
            lim_pwr2: 0.0,
            lim_pwr_alpha: 1.0 - one_pole_coeff(fs, lim_pwr_s),
            rms_alpha: 1.0 - one_pole_coeff(fs, BAND_RMS_WINDOW_S[band_idx]),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.rms_sq = 0.0;
        self.comp_gain_db = 0.0;
        self.gate_gain_db = 0.0;
        self.comp_gain_lin = 1.0;
        self.comp_gain_lin_step = 0.0;
        self.lim_gain = 1.0;
        self.audition_gain = 1.0;
        self.lim_pwr1 = 0.0;
        self.lim_pwr2 = 0.0;
    }
}

/// Per-band adaptive target-width stereo imaging state (Bands 3..7).
/// `mid_rms_sq` is reconstructed algebraically as `0.25 * (ll_rms_sq + rr_rms_sq + 2 * lr_cov)`
/// (exact linear identity matching initial seeds `0.25 * (1e-7 + 1e-7 + 2e-7) == 1e-7` from sample 0).
#[derive(Clone, Copy, Debug)]
struct StereoBandState {
    side_rms_sq: f64,
    ll_rms_sq: f64,
    rr_rms_sq: f64,
    lr_cov: f64,
    side_gain: f64,
    rms_alpha: f64,
    gain_coeff: f64,
}

impl StereoBandState {
    fn new(fs: f64, sb_idx: usize) -> Self {
        let tau = STEREO_BAND_TAU_S[sb_idx];
        let ctrl_fs = fs / CTRL_DECIM as f64;
        Self {
            side_rms_sq: 1e-8,
            ll_rms_sq: 1e-7,
            rr_rms_sq: 1e-7,
            lr_cov: 1e-7,
            side_gain: 1.0,
            rms_alpha: 1.0 - one_pole_coeff(fs, tau * 0.55),
            gain_coeff: one_pole_coeff(ctrl_fs, tau),
        }
    }

    fn reset(&mut self) {
        self.side_rms_sq = 1e-8;
        self.ll_rms_sq = 1e-7;
        self.rr_rms_sq = 1e-7;
        self.lr_cov = 1e-7;
        self.side_gain = 1.0;
    }

    #[inline(always)]
    fn mid_rms_sq(&self) -> f64 {
        fast_max(0.25 * (self.ll_rms_sq + self.rr_rms_sq + 2.0 * self.lr_cov), 0.0)
    }
}

/// Complete stateful 11-stage 7-band Stream Music Processor.
pub struct StreamProcessor {
    sample_rate: f64,
    derived: DerivedControls,
    bypass_mix: f64,
    phase_rot_mix: f64,
    param_slew_alpha: f64,
    block_slew_a: f32,
    block_slew_b: f32,
    audio_gain_slew_alpha: f64,
    audition_slew_alpha: f64,
    params_settled: bool,
    gains_settled: bool,
    cached_pre_boost: f64,
    cached_total_out_lin: f64,
    smooth_in_gain_lin: f64,
    smooth_out_gain_pre_lin: f64,
    smooth_out_gain_post_lin: f64,
    smooth_makeup_lin: f64,
    smooth_band_post_trim_lin: [f64; NUM_BANDS],
    dry_delay: Box<[(f64, f64)]>,
    dry_delay_idx: usize,
    block_counter: u32,

    // Stage 1: Subsonic HPF (25 Hz)
    subsonic_hpf: StereoButterworthHp2,

    // Stage 2: 4-stage Allpass Phase Rotator
    phase_rotator: PhaseRotator,

    // Stage 3: Independent Mono Bass (configurable LR4 cutoff, 4 mono biquads)
    mono_bass: MonoBassFilter,
    bass_mono_mix: f64,

    // Stage 4: Pre-AGC 3-band Dynamic Transient Restorer
    tr_split: Crossover3Band,
    tr_bands: [TransientBandState; 3],
    tr_peak_boost_db: f64,
    tr_meter_decay: f64,

    // Stage 5: Two-Band Dual-Threshold Gated Wideband AGC + Perceptual Sidechain + Falling-Program Freeze
    agc_split: StereoLr4Split,
    agc_sc_filter: SidechainWeightFilter,
    agc_rms_sq: f64,
    agc_rms_alpha: f64,
    agc_fast_sq: f64,
    agc_fast_alpha: f64,
    agc_mom_sq: f64,
    agc_mom_alpha: f64,
    agc_slow3s_sq: f64,
    agc_slow3s_alpha: f64,
    last_agc_mom_db: f64,
    agc_bypass_c: f64,
    agc_silence_relax_ticks: u64,
    agc_slope_prev_db: f64,
    agc_slope_db_s: f64,
    agc_slope_tick: u32,
    agc_slope_interval_ticks: u32,
    agc_slope_neg_count: u8,
    falling_program_active: bool,
    falling_hold_ticks: u64,
    falling_hold_reset_ticks: u64,
    agc_bass_rms_sq: f64,
    agc_bass_rms_alpha: f64,
    agc_gain_db: f64,
    agc_gain_lin: f64,
    agc_bass_gain_db: f64,
    agc_bass_gain_lin: f64,
    agc_freeze_open: bool,
    agc_slow_gate_active: bool,
    agc_gate_hold_ticks: u64,
    agc_silence_ticks: u64,

    // Stage 6: 4-Zone Tone Shaper EQ + Bass Impact/Punch + Psychoacoustic Bass Harmonic Warmth
    eq_deep_bass: StereoBiquad,
    eq_mid_bass: StereoBiquad,
    eq_presence: StereoBiquad,
    eq_highs: StereoBiquad,
    eq_is_identity: [bool; 4],
    eq_skip_mask: u8,
    bass_impact_unit: BassTransientUnit,
    bass_punch_unit: BassTransientUnit,
    warmth_in_lpf: StereoBiquad,
    warmth_out_hpf: StereoBiquad,
    warmth_out_lpf: StereoLr4Lowpass,
    warmth_was_active: bool,

    // Stage 7: Pre-multiband WB1 wideband progressive glue compressor
    wb1_sc_filter: SidechainWeightFilter,
    wb1_rms_sq: f64,
    wb1_rms_alpha: f64,
    wb1_gain_db: f64,
    wb1_gain_lin: f64,

    // Stage 8: Phase-aligned 7-band LR4 crossover, dynamics, and multiband stereo (Bands 3..7 + low-band mono collapse)
    crossover: Crossover7Band,
    bands: [BandState; NUM_BANDS],
    band_half_sg_m1: [f64; NUM_BANDS],
    stereo_bands: [StereoBandState; NUM_STEREO_BANDS],
    low_bands_side_gain: f64,
    low_bands_side_coeff: f64,

    // Stage 9: Post-multiband wideband glue / density compressor (WB2) with perceptual sidechain
    glue_sc_filter: SidechainWeightFilter,
    glue_rms_sq: f64,
    glue_rms_alpha: f64,
    glue_gain_db: f64,
    glue_gain_lin: f64,

    // Stages 10 & 11: Split-band distortion-controlled clipper + bass clipper + post-clip treble + 5 ms TP limiter
    final_stage: FinalLimiterClipper,

    // Telemetry state
    meter_in_rms_sq: f64,
    meter_out_rms_sq: f64,
    meter_in_peak_l: f64,
    meter_in_peak_r: f64,
    meter_out_peak_l: f64,
    meter_out_peak_r: f64,
    meter_peak_decay: f64,
    meter_alpha: f64,
    // ITU-R BS.1770-4 / EBU R128 Loudness Meters (M / S / I / LRA) + Output Auto-Gain / Target Lock + Correlation
    in_r128: Box<EbuR128Meter>,
    out_r128: Box<EbuR128Meter>,
    pre_trim_lufs_shelf: StereoBiquad,
    pre_trim_lufs_hpf: StereoRlbHighpass,
    pre_trim_lufs_pwr_sum: f64,
    out_r128_k_synced: bool,
    lufs_alpha: f64,
    out_ag_in_pwr: f64,
    out_ag_weight: f64,
    out_ag_pwr_coeff: f64,
    out_ag_below_rel_ticks: u64,
    out_ag_rel_hold_ticks: u64,
    out_auto_gain_db: f64,
    out_auto_pre_target_lin: f64,
    out_auto_post_target_lin: f64,
    out_auto_pre_lin: f64,
    out_auto_post_lin: f64,
    out_auto_int_k: f64,
    out_auto_max_step_db: f64,
    out_auto_slew_off: f64,
    target_lock_gain_db: f64,
    target_lock_pre_target_lin: f64,
    target_lock_post_target_lin: f64,
    target_lock_pre_lin: f64,
    target_lock_post_lin: f64,
    target_lock_int_k: f64,
    target_lock_max_step_db: f64,
    corr_ll: f64,
    corr_rr: f64,
    corr_lr: f64,
    corr_alpha: f64,

    // Cold parameter blocks & EQ fingerprints (kept at end for L1d cache locality)
    raw_target_params: DspParams,
    target_params: DspParams,
    eff_target_params: DspParams,
    smooth_params: DspParams,
    last_eq_sig: [f64; 5],
    last_bass_mono_hz: f64,
    last_sc_hpf_hz: f64,
    last_crossover_hz: [f64; 6],
}

impl StreamProcessor {
    pub fn new(sample_rate: u32, params: DspParams) -> Self {
        let fs = (sample_rate as f64).clamp(8000.0, 192000.0);
        let p = params.sanitized();
        let eff_p = effective_section_targets(p);
        let derived = DerivedControls::compute(fs, &eff_p);
        let ctrl_fs = fs / CTRL_DECIM as f64;

        let mut bands = [BandState::new(fs, 0); NUM_BANDS];
        for (i, b) in bands.iter_mut().enumerate() {
            *b = BandState::new(fs, i);
            b.audition_gain = derived.band_audition_target[i];
        }
        let mut stereo_bands = [StereoBandState::new(fs, 0); NUM_STEREO_BANDS];
        for (i, sb) in stereo_bands.iter_mut().enumerate() {
            *sb = StereoBandState::new(fs, i);
        }

        let mut final_stage = FinalLimiterClipper::new(fs);
        final_stage.snap_controls(&derived.final_ctrl);
        final_stage.update_treble_trim(fs, eff_p.final_treble_db as f64);
        let lat = final_stage.latency_samples().max(1);

        let param_slew_c = one_pole_coeff(fs, 0.025);
        let block_slew_a = param_slew_c.powi(64) as f32;
        let low_bands_side_gain = if derived.stereo_enabled {
            derived.stereo_width_scale.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let low_half = if (low_bands_side_gain - 1.0).abs() > 1e-4 {
            0.5 * (low_bands_side_gain - 1.0)
        } else {
            0.0
        };
        let init_xo_f64 = eff_p.crossover_freqs_hz.map(|x| x as f64);
        let mut proc = Self {
            sample_rate: fs,
            derived,
            bypass_mix: if p.enabled != 0 { 1.0 } else { 0.0 },
            phase_rot_mix: if p.phase_rotator_enabled != 0 { 1.0 } else { 0.0 },
            param_slew_alpha: 1.0 - param_slew_c,
            block_slew_a,
            block_slew_b: 1.0 - block_slew_a,
            audio_gain_slew_alpha: 1.0 - one_pole_coeff(fs, 0.008),
            audition_slew_alpha: 1.0 - one_pole_coeff(fs, 0.012),
            params_settled: true,
            gains_settled: true,
            cached_pre_boost: derived.out_gain_pre_lin,
            cached_total_out_lin: derived.out_gain_post_lin,
            smooth_in_gain_lin: derived.in_gain_lin,
            smooth_out_gain_pre_lin: derived.out_gain_pre_lin,
            smooth_out_gain_post_lin: derived.out_gain_post_lin,
            smooth_makeup_lin: derived.makeup_lin,
            smooth_band_post_trim_lin: derived.band_post_trim_lin,
            dry_delay: vec![(0.0, 0.0); lat].into_boxed_slice(),
            dry_delay_idx: 0,
            block_counter: 0,
            subsonic_hpf: StereoButterworthHp2::new(fs, 25.0),
            phase_rotator: PhaseRotator::new(fs),
            mono_bass: MonoBassFilter::new(fs, eff_p.bass_mono_freq_hz as f64),
            bass_mono_mix: if p.bass_mono_enabled != 0 { 1.0 } else { 0.0 },
            tr_split: Crossover3Band::new(fs, 160.0, 2500.0),
            tr_bands: [
                TransientBandState::new(fs, 0.0045, 0.085, 0.055),
                TransientBandState::new(fs, 0.0030, 0.070, 0.045),
                TransientBandState::new(fs, 0.0022, 0.055, 0.035),
            ],
            tr_peak_boost_db: 0.0,
            tr_meter_decay: one_pole_coeff(ctrl_fs, 0.600),
            agc_split: StereoLr4Split::new(fs, 180.0),
            agc_sc_filter: SidechainWeightFilter::new(
                fs,
                eff_p.agc_sidechain_hpf_hz as f64,
                3200.0,
                -3.5,
            ),
            agc_rms_sq: 1e-4,
            agc_rms_alpha: 1.0 - one_pole_coeff(fs, 0.045),
            agc_fast_sq: 1e-4,
            agc_fast_alpha: 1.0 - one_pole_coeff(fs, 0.008),
            agc_mom_sq: 1e-12,
            agc_mom_alpha: 1.0 - one_pole_coeff(fs, 0.400),
            agc_slow3s_sq: 1e-12,
            agc_slow3s_alpha: 1.0 - one_pole_coeff(fs, 3.0),
            last_agc_mom_db: -120.0,
            agc_bypass_c: one_pole_coeff(ctrl_fs, 0.030),
            agc_silence_relax_ticks: (ctrl_fs * 3.0) as u64,
            agc_slope_prev_db: -120.0,
            agc_slope_db_s: 0.0,
            agc_slope_tick: 0,
            agc_slope_interval_ticks: (ctrl_fs * 0.20).round().max(1.0) as u32,
            agc_slope_neg_count: 0,
            falling_program_active: false,
            falling_hold_ticks: 0,
            falling_hold_reset_ticks: (ctrl_fs * 0.25).round().max(1.0) as u64,
            agc_bass_rms_sq: 1e-4,
            agc_bass_rms_alpha: 1.0 - one_pole_coeff(fs, 0.055),
            agc_gain_db: 0.0,
            agc_gain_lin: 1.0,
            agc_bass_gain_db: 0.0,
            agc_bass_gain_lin: 1.0,
            agc_freeze_open: false,
            agc_slow_gate_active: false,
            agc_gate_hold_ticks: 0,
            agc_silence_ticks: 0,
            eq_deep_bass: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_mid_bass: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_presence: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_highs: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_is_identity: [true; 4],
            eq_skip_mask: 0x0F,
            bass_impact_unit: BassTransientUnit::new(fs, 36.0, 105.0, 0.004, 0.115, 0.003, 0.055),
            bass_punch_unit: BassTransientUnit::new(fs, 75.0, 185.0, 0.0025, 0.085, 0.002, 0.042),
            warmth_in_lpf: StereoBiquad::new(BiquadCoeffs::butterworth_lp(fs, 95.0)),
            warmth_out_hpf: StereoBiquad::new(BiquadCoeffs::butterworth_hp(fs, 95.0)),
            warmth_out_lpf: StereoLr4Lowpass::new(fs, 250.0),
            warmth_was_active: false,
            // 220 Hz 4th-order sidechain HPF keeps WB1/WB2 focused on vocals & mids so deep bass
            // bursts and bass-warmth overtones (120-180 Hz) never pump highs or vocal presence!
            wb1_sc_filter: SidechainWeightFilter::new(fs, 220.0, 5000.0, -3.0),
            wb1_rms_sq: 1e-4,
            wb1_rms_alpha: 1.0 - one_pole_coeff(fs, 0.085),
            wb1_gain_db: 0.0,
            wb1_gain_lin: 1.0,
            crossover: Crossover7Band::new_with_freqs(fs, init_xo_f64),
            bands,
            band_half_sg_m1: [low_half, low_half, 0.0, 0.0, 0.0, 0.0, 0.0],
            stereo_bands,
            low_bands_side_gain,
            low_bands_side_coeff: one_pole_coeff(ctrl_fs, 0.080),
            glue_sc_filter: SidechainWeightFilter::new(fs, 220.0, 5500.0, -3.0),
            glue_rms_sq: 1e-4,
            glue_rms_alpha: 1.0 - one_pole_coeff(fs, 0.065),
            glue_gain_db: 0.0,
            glue_gain_lin: 1.0,
            final_stage,
            meter_in_rms_sq: 0.0,
            meter_out_rms_sq: 0.0,
            meter_in_peak_l: 0.0,
            meter_in_peak_r: 0.0,
            meter_out_peak_l: 0.0,
            meter_out_peak_r: 0.0,
            meter_peak_decay: one_pole_coeff(fs, 0.220),
            meter_alpha: 1.0 - one_pole_coeff(fs, 0.200),
            // Exact ITU-R BS.1770-4 / EBU R128 Loudness Meters + Split Pre/Post Loudness Target Lock & Match
            in_r128: Box::new(EbuR128Meter::new(fs)),
            out_r128: Box::new(EbuR128Meter::new(fs)),
            pre_trim_lufs_shelf: StereoBiquad::new(BiquadCoeffs::bs1770_high_shelf(fs)),
            pre_trim_lufs_hpf: StereoRlbHighpass::new(fs),
            pre_trim_lufs_pwr_sum: 0.0,
            out_r128_k_synced: true,
            lufs_alpha: 1.0 - one_pole_coeff(fs, 0.400),
            out_ag_in_pwr: 0.0,
            out_ag_weight: 0.0,
            out_ag_pwr_coeff: one_pole_coeff(ctrl_fs, 6.0),
            out_ag_below_rel_ticks: 0,
            out_ag_rel_hold_ticks: (ctrl_fs * 6.0).round() as u64,
            out_auto_gain_db: 0.0,
            out_auto_pre_target_lin: 1.0,
            out_auto_post_target_lin: 1.0,
            out_auto_pre_lin: 1.0,
            out_auto_post_lin: 1.0,
            // Critically damped closed-loop integral gain (tau = 0.65 s -> 63 deg phase margin vs 0.4 s EMA)
            out_auto_int_k: (CTRL_DECIM as f64 / fs) / 0.65,
            out_auto_max_step_db: (CTRL_DECIM as f64 / fs) * 8.0,
            out_auto_slew_off: one_pole_coeff(ctrl_fs, 0.060),
            target_lock_gain_db: 0.0,
            target_lock_pre_target_lin: 1.0,
            target_lock_post_target_lin: 1.0,
            target_lock_pre_lin: 1.0,
            target_lock_post_lin: 1.0,
            // Critically damped integral gain (tau = 4.0 s, 68.5 deg phase margin with 3.0 s window, max 3 dB/s)
            target_lock_int_k: (CTRL_DECIM as f64 / fs) / 4.0,
            target_lock_max_step_db: (CTRL_DECIM as f64 / fs) * 3.0,
            corr_ll: 1e-9,
            corr_rr: 1e-9,
            corr_lr: 1e-9,
            corr_alpha: 1.0 - one_pole_coeff(fs, 0.250),
            raw_target_params: params,
            target_params: p,
            eff_target_params: eff_p,
            smooth_params: eff_p,
            last_eq_sig: [f64::NAN; 5],
            last_bass_mono_hz: eff_p.bass_mono_freq_hz as f64,
            last_sc_hpf_hz: eff_p.agc_sidechain_hpf_hz as f64,
            last_crossover_hz: init_xo_f64,
        };
        proc.refresh_tone_eq(
            eff_p.deep_bass_db as f64,
            eff_p.mid_bass_db as f64,
            eff_p.bass_shape_pct as f64,
            eff_p.presence_db as f64,
            eff_p.highs_db as f64,
        );
        proc.update_eq_skip_mask();
        proc
    }

    pub fn update_params(&mut self, params: DspParams) {
        if params_bitwise_eq(&self.raw_target_params, &params) {
            return;
        }
        self.raw_target_params = params;
        let sanitized = params.sanitized();
        if params_bitwise_eq(&self.target_params, &sanitized) {
            return;
        }
        self.target_params = sanitized;
        self.eff_target_params = effective_section_targets(sanitized);
        self.params_settled = false;
        self.gains_settled = false;
    }

    pub fn reset(&mut self) {
        let p = self.target_params;
        self.reset_with_params(p);
    }

    /// Zero-allocation transport reset that clears all filter/delay/AGC states AND immediately
    /// snaps smoothed parameters, crossovers, EQs, and audition masks to `params` (no startup slew!).
    pub fn reset_with_params(&mut self, params: DspParams) {
        let p = params.sanitized();
        let eff_p = effective_section_targets(p);
        self.raw_target_params = params;
        self.target_params = p;
        self.eff_target_params = eff_p;
        self.smooth_params = eff_p;
        self.derived = DerivedControls::compute(self.sample_rate, &eff_p);
        self.params_settled = true;
        self.gains_settled = true;
        self.bypass_mix = if p.enabled != 0 { 1.0 } else { 0.0 };
        self.phase_rot_mix = if p.phase_rotator_enabled != 0 { 1.0 } else { 0.0 };
        self.bass_mono_mix = if p.bass_mono_enabled != 0 { 1.0 } else { 0.0 };
        self.smooth_in_gain_lin = self.derived.in_gain_lin;
        self.smooth_out_gain_pre_lin = self.derived.out_gain_pre_lin;
        self.smooth_out_gain_post_lin = self.derived.out_gain_post_lin;
        self.smooth_makeup_lin = self.derived.makeup_lin;
        self.smooth_band_post_trim_lin = self.derived.band_post_trim_lin;
        self.cached_pre_boost = self.derived.out_gain_pre_lin;
        self.cached_total_out_lin = self.derived.out_gain_post_lin;
        self.dry_delay.fill((0.0, 0.0));
        self.dry_delay_idx = 0;
        self.block_counter = 0;

        self.subsonic_hpf.reset();
        self.phase_rotator.reset();
        self.last_bass_mono_hz = eff_p.bass_mono_freq_hz as f64;
        self.mono_bass.set_freq(self.sample_rate, self.last_bass_mono_hz);
        self.mono_bass.reset();
        self.tr_split.reset();
        for tb in &mut self.tr_bands {
            tb.reset();
        }
        self.tr_peak_boost_db = 0.0;
        self.agc_split.reset();
        self.last_sc_hpf_hz = eff_p.agc_sidechain_hpf_hz as f64;
        self.agc_sc_filter.set_hpf(self.sample_rate, self.last_sc_hpf_hz);
        self.agc_sc_filter.reset();
        self.agc_rms_sq = 1e-4;
        self.agc_fast_sq = 1e-4;
        self.agc_mom_sq = 1e-12;
        self.agc_slow3s_sq = 1e-12;
        self.last_agc_mom_db = -120.0;
        self.agc_slope_prev_db = -120.0;
        self.agc_slope_db_s = 0.0;
        self.agc_slope_tick = 0;
        self.agc_slope_neg_count = 0;
        self.falling_program_active = false;
        self.falling_hold_ticks = 0;
        self.agc_bass_rms_sq = 1e-4;
        self.agc_gain_db = 0.0;
        self.agc_gain_lin = 1.0;
        self.agc_bass_gain_db = 0.0;
        self.agc_bass_gain_lin = 1.0;
        self.agc_freeze_open = false;
        self.agc_slow_gate_active = false;
        self.agc_gate_hold_ticks = 0;
        self.agc_silence_ticks = 0;
        self.last_eq_sig = [f64::NAN; 5];
        self.refresh_tone_eq(
            eff_p.deep_bass_db as f64,
            eff_p.mid_bass_db as f64,
            eff_p.bass_shape_pct as f64,
            eff_p.presence_db as f64,
            eff_p.highs_db as f64,
        );
        self.eq_deep_bass.reset();
        self.eq_mid_bass.reset();
        self.eq_presence.reset();
        self.eq_highs.reset();
        self.update_eq_skip_mask();
        self.bass_impact_unit.reset();
        self.bass_punch_unit.reset();
        self.warmth_in_lpf.reset();
        self.warmth_out_hpf.reset();
        self.warmth_out_lpf.reset();
        self.warmth_was_active = false;
        self.wb1_sc_filter.reset();
        self.wb1_rms_sq = 1e-4;
        self.wb1_gain_db = 0.0;
        self.wb1_gain_lin = 1.0;
        let xo_f64 = eff_p.crossover_freqs_hz.map(|x| x as f64);
        self.last_crossover_hz = xo_f64;
        self.crossover.set_freqs(self.sample_rate, xo_f64);
        self.crossover.reset();
        for (i, b) in self.bands.iter_mut().enumerate() {
            b.reset();
            b.audition_gain = self.derived.band_audition_target[i];
        }
        for sb in &mut self.stereo_bands {
            sb.reset();
        }
        self.low_bands_side_gain = if self.derived.stereo_enabled {
            self.derived.stereo_width_scale.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let low_half = if (self.low_bands_side_gain - 1.0).abs() > 1e-4 {
            0.5 * (self.low_bands_side_gain - 1.0)
        } else {
            0.0
        };
        self.band_half_sg_m1 = [low_half, low_half, 0.0, 0.0, 0.0, 0.0, 0.0];
        self.glue_sc_filter.reset();
        self.glue_rms_sq = 1e-4;
        self.glue_gain_db = 0.0;
        self.glue_gain_lin = 1.0;
        self.final_stage.reset();
        self.final_stage.snap_controls(&self.derived.final_ctrl);
        self.final_stage
            .update_treble_trim(self.sample_rate, eff_p.final_treble_db as f64);
        self.meter_in_rms_sq = 0.0;
        self.meter_out_rms_sq = 0.0;
        self.meter_in_peak_l = 0.0;
        self.meter_in_peak_r = 0.0;
        self.meter_out_peak_l = 0.0;
        self.meter_out_peak_r = 0.0;
        self.in_r128.reset();
        self.out_r128.reset();
        self.pre_trim_lufs_shelf.reset();
        self.pre_trim_lufs_hpf.reset();
        self.pre_trim_lufs_pwr_sum = 0.0;
        self.out_r128_k_synced = true;
        self.out_ag_in_pwr = 0.0;
        self.out_ag_weight = 0.0;
        self.out_ag_below_rel_ticks = 0;
        self.out_auto_gain_db = 0.0;
        self.out_auto_pre_target_lin = 1.0;
        self.out_auto_post_target_lin = 1.0;
        self.out_auto_pre_lin = 1.0;
        self.out_auto_post_lin = 1.0;
        self.target_lock_gain_db = 0.0;
        self.target_lock_pre_target_lin = 1.0;
        self.target_lock_post_target_lin = 1.0;
        self.target_lock_pre_lin = 1.0;
        self.target_lock_post_lin = 1.0;
        self.corr_ll = 1e-9;
        self.corr_rr = 1e-9;
        self.corr_lr = 1e-9;
    }

    /// Clear Integrated (I) and Loudness Range (LRA) accumulators on both Input and Output meters
    /// without interrupting audio playback or resetting filters/AGC states.
    pub fn reset_loudness_meters(&mut self) {
        self.in_r128.reset_integrated();
        self.out_r128.reset_integrated();
    }

    pub fn latency_samples(&self) -> usize {
        self.final_stage.latency_samples()
    }

    pub fn metrics(&self) -> DspMetrics {
        let mut band_gain_db = [0.0_f32; NUM_BANDS];
        for (i, b) in self.bands.iter().enumerate() {
            band_gain_db[i] = b.comp_gain_db as f32;
        }
        let mut stereo_band_gain_db = [0.0_f32; NUM_STEREO_BANDS];
        for (i, sb) in self.stereo_bands.iter().enumerate() {
            stereo_band_gain_db[i] = lin_to_db(sb.side_gain) as f32;
        }
        DspMetrics {
            input_rms_db: lin_to_db(self.meter_in_rms_sq.sqrt()) as f32,
            output_rms_db: lin_to_db(self.meter_out_rms_sq.sqrt()) as f32,
            output_true_peak_dbtp: lin_to_db(
                self.final_stage.last_true_peak_lin
                    * self.smooth_out_gain_post_lin
                    * self.out_auto_post_lin
                    * self.target_lock_post_lin,
            ) as f32,
            agc_gain_db: self.agc_gain_db as f32,
            band_gain_db,
            final_limiter_gr_db: lin_to_db(self.final_stage.last_gr_lin.max(1e-6)) as f32,
            clip_activity_pct: self.final_stage.clip_samples_window as f32,
            glue_gr_db: self.glue_gain_db as f32,
            stereo_band_gain_db,
            wb1_gr_db: self.wb1_gain_db as f32,
            agc_bass_gain_db: self.agc_bass_gain_db as f32,
            transient_boost_db: self.tr_peak_boost_db as f32,
        }
    }

    /// Rich 60 FPS telemetry frame for VST3 / Standalone / AAX metering canvases.
    pub fn meter_frame(&self) -> MeterFrame {
        let mut band_level_db = [-96.0_f32; NUM_BANDS];
        let mut band_comp_db = [0.0_f32; NUM_BANDS];
        let mut band_gate_db = [0.0_f32; NUM_BANDS];
        let mut band_lim_db = [0.0_f32; NUM_BANDS];
        for (i, b) in self.bands.iter().enumerate() {
            band_level_db[i] = lin_to_db(b.rms_sq.sqrt()).clamp(-96.0, 6.0) as f32;
            band_comp_db[i] = b.comp_gain_db as f32;
            band_gate_db[i] = b.gate_gain_db as f32;
            band_lim_db[i] = lin_to_db(b.lim_gain.max(1e-6)) as f32;
        }

        let mut stereo_in_width = [0.0_f32; NUM_STEREO_BANDS];
        let mut stereo_out_width = [0.0_f32; NUM_STEREO_BANDS];
        let mut stereo_band_gain_db = [0.0_f32; NUM_STEREO_BANDS];
        for (i, sb) in self.stereo_bands.iter().enumerate() {
            let m = sb.mid_rms_sq().sqrt();
            let s = sb.side_rms_sq.sqrt();
            let in_denom = m + s;
            let in_w = if in_denom > 1e-6 { (s / in_denom).clamp(0.0, 1.0) } else { 0.0 };
            let s_out = s * sb.side_gain;
            let out_denom = m + s_out;
            let out_w = if out_denom > 1e-6 {
                (s_out / out_denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            stereo_in_width[i] = in_w as f32;
            stereo_out_width[i] = out_w as f32;
            stereo_band_gain_db[i] = lin_to_db(sb.side_gain.max(1e-6)) as f32;
        }

        let agc_gate_state = if self.target_params.agc_enabled == 0 {
            0
        } else if !self.agc_freeze_open {
            3
        } else if self.agc_slow_gate_active {
            2
        } else {
            1
        };

        let lufs_m = self.out_r128.momentary_lufs().clamp(-70.0, 6.0) as f32;
        let corr_denom = (self.corr_ll * self.corr_rr).sqrt();
        let stereo_correlation = if corr_denom > 1e-10 {
            (self.corr_lr / corr_denom).clamp(-1.0, 1.0) as f32
        } else {
            1.0
        };
        let active_trim_db = if self.target_params.output_target_lock_enabled != 0 {
            self.target_lock_gain_db
        } else if self.target_params.output_auto_gain_enabled != 0 {
            self.out_auto_gain_db
        } else if self.target_lock_gain_db.abs() > self.out_auto_gain_db.abs() {
            self.target_lock_gain_db
        } else {
            self.out_auto_gain_db
        };

        MeterFrame {
            input_peak_l_db: lin_to_db(self.meter_in_peak_l).clamp(-96.0, 6.0) as f32,
            input_peak_r_db: lin_to_db(self.meter_in_peak_r).clamp(-96.0, 6.0) as f32,
            input_rms_db: lin_to_db(self.meter_in_rms_sq.sqrt()).clamp(-96.0, 6.0) as f32,
            output_peak_l_db: lin_to_db(self.meter_out_peak_l).clamp(-96.0, 6.0) as f32,
            output_peak_r_db: lin_to_db(self.meter_out_peak_r).clamp(-96.0, 6.0) as f32,
            output_rms_db: lin_to_db(self.meter_out_rms_sq.sqrt()).clamp(-96.0, 6.0) as f32,
            output_lufs_m: lufs_m,
            output_true_peak_dbtp: lin_to_db(
                self.final_stage.last_true_peak_lin
                    * self.smooth_out_gain_post_lin
                    * self.out_auto_post_lin
                    * self.target_lock_post_lin,
            )
            .clamp(-96.0, 12.0) as f32,
            agc_gain_db: self.agc_gain_db as f32,
            agc_bass_gain_db: self.agc_bass_gain_db as f32,
            agc_gate_state,
            wb1_gr_db: self.wb1_gain_db as f32,
            glue_gr_db: self.glue_gain_db as f32,
            transient_boost_db: self.tr_peak_boost_db as f32,
            final_limiter_gr_db: lin_to_db(self.final_stage.last_gr_lin.max(1e-6)) as f32,
            clip_activity_pct: self.final_stage.clip_samples_window as f32,
            stereo_correlation,
            band_level_db,
            band_comp_db,
            band_gate_db,
            band_lim_db,
            stereo_in_width,
            stereo_out_width,
            stereo_band_gain_db,
            deharsh_gr_db: if self.derived.deharsh_enabled {
                band_lim_db[5].min(band_lim_db[6]).clamp(-18.0, 0.0)
            } else {
                0.0
            },
            output_auto_gain_db: active_trim_db as f32,
            input_lufs_m: self.in_r128.momentary_lufs().clamp(-70.0, 6.0) as f32,
            input_lufs_s: self.in_r128.short_term_lufs().clamp(-70.0, 6.0) as f32,
            input_lufs_i: self.in_r128.integrated_lufs().clamp(-70.0, 6.0) as f32,
            input_lra_lu: self.in_r128.lra_lu().clamp(0.0, 40.0) as f32,
            output_lufs_s: self.out_r128.short_term_lufs().clamp(-70.0, 6.0) as f32,
            output_lufs_i: self.out_r128.integrated_lufs().clamp(-70.0, 6.0) as f32,
            output_lra_lu: self.out_r128.lra_lu().clamp(0.0, 40.0) as f32,
        }
    }

    /// Process a single stereo sample pair with zero allocations (used by real-time VST3/Standalone host).
    #[inline(never)]
    pub fn process_stereo_sample(&mut self, raw_l: f64, raw_r: f64) -> (f64, f64) {
        let (in_l, in_r) = if raw_l.abs() <= 100.0 && raw_r.abs() <= 100.0 {
            (raw_l, raw_r)
        } else {
            (
                if raw_l.is_finite() {
                    raw_l.clamp(-100.0, 100.0)
                } else {
                    0.0
                },
                if raw_r.is_finite() {
                    raw_r.clamp(-100.0, 100.0)
                } else {
                    0.0
                },
            )
        };
        self.process_frame(in_l, in_r)
    }

    /// Process a pre-sanitized finite stereo sample pair in `[-100.0, 100.0]`.
    #[inline(never)]
    pub fn process_stereo_sample_sanitized(&mut self, in_l: f64, in_r: f64) -> (f64, f64) {
        self.process_frame(in_l, in_r)
    }

    #[inline(always)]
    fn update_eq_skip_mask(&mut self) {
        let mut mask = 0u8;
        if self.eq_is_identity[0] && self.eq_deep_bass.is_zero_state() {
            mask |= 1 << 0;
        }
        if self.eq_is_identity[1] && self.eq_mid_bass.is_zero_state() {
            mask |= 1 << 1;
        }
        if self.eq_is_identity[2] && self.eq_presence.is_zero_state() {
            mask |= 1 << 2;
        }
        if self.eq_is_identity[3] && self.eq_highs.is_zero_state() {
            mask |= 1 << 3;
        }
        self.eq_skip_mask = mask;
    }

    /// Block-rate (every 64 samples) denormal flush across all IIR filters & envelopes.
    /// Keeps software denormal checks completely out of the per-sample SIMD biquad path.
    #[cold]
    #[inline(never)]
    fn flush_all_denormals(&mut self) {
        self.subsonic_hpf.flush_denormals();
        self.phase_rotator.flush_denormals();
        self.mono_bass.flush_denormals();
        self.tr_split.flush_denormals();
        self.agc_split.flush_denormals();
        self.agc_sc_filter.flush_denormals();
        self.eq_deep_bass.flush_denormals();
        self.eq_mid_bass.flush_denormals();
        self.eq_presence.flush_denormals();
        self.eq_highs.flush_denormals();
        self.update_eq_skip_mask();
        self.bass_impact_unit.flush_denormals();
        self.bass_punch_unit.flush_denormals();
        if self.warmth_was_active {
            self.warmth_in_lpf.flush_denormals();
            self.warmth_out_hpf.flush_denormals();
            self.warmth_out_lpf.flush_denormals();
        }
        self.wb1_sc_filter.flush_denormals();
        self.crossover.flush_denormals();
        self.glue_sc_filter.flush_denormals();
        self.final_stage.flush_denormals();
        self.in_r128.flush_denormals();
        self.out_r128.flush_denormals();
        self.pre_trim_lufs_shelf.flush_denormals();
        self.pre_trim_lufs_hpf.flush_denormals();
        self.pre_trim_lufs_pwr_sum = flush_denormal(self.pre_trim_lufs_pwr_sum);
    }

    #[cold]
    #[inline(never)]
    fn refresh_tone_eq(
        &mut self,
        deep_bass_db: f64,
        mid_bass_db: f64,
        bass_shape_pct: f64,
        presence_db: f64,
        highs_db: f64,
    ) {
        let sig = [deep_bass_db, mid_bass_db, bass_shape_pct, presence_db, highs_db];
        let prev = self.last_eq_sig;
        let changed = sig
            .iter()
            .zip(prev.iter())
            .any(|(a, b)| !b.is_finite() || (a - b).abs() > 0.02);
        if !changed {
            return;
        }
        self.last_eq_sig = sig;

        let shape_changed = !prev[2].is_finite() || (bass_shape_pct - prev[2]).abs() > 0.02;
        let shape = (bass_shape_pct / 100.0).clamp(0.0, 1.0);

        if shape_changed || !prev[0].is_finite() || (deep_bass_db - prev[0]).abs() > 0.02 {
            let g = deep_bass_db * 0.60;
            self.eq_is_identity[0] = g.abs() < 1e-4;
            if !self.eq_is_identity[0] {
                self.eq_skip_mask &= !(1 << 0);
            }
            let deep_hz = 34.0 + 12.0 * shape;
            self.eq_deep_bass.set_coeffs(BiquadCoeffs::low_shelf(
                self.sample_rate,
                deep_hz,
                0.70,
                g,
            ));
        }

        if shape_changed || !prev[1].is_finite() || (mid_bass_db - prev[1]).abs() > 0.02 {
            let g = mid_bass_db * 0.60;
            self.eq_is_identity[1] = g.abs() < 1e-4;
            if !self.eq_is_identity[1] {
                self.eq_skip_mask &= !(1 << 1);
            }
            let mid_hz = 65.0 + 40.0 * shape;
            let mid_q = 0.80 + 0.40 * shape;
            self.eq_mid_bass.set_coeffs(BiquadCoeffs::peaking_eq(
                self.sample_rate,
                mid_hz,
                mid_q,
                g,
            ));
        }

        if !prev[3].is_finite() || (presence_db - prev[3]).abs() > 0.02 {
            self.eq_is_identity[2] = presence_db.abs() < 1e-4;
            if !self.eq_is_identity[2] {
                self.eq_skip_mask &= !(1 << 2);
            }
            self.eq_presence.set_coeffs(BiquadCoeffs::peaking_eq(
                self.sample_rate,
                2400.0,
                0.75,
                presence_db,
            ));
        }

        if !prev[4].is_finite() || (highs_db - prev[4]).abs() > 0.02 {
            self.eq_is_identity[3] = highs_db.abs() < 1e-4;
            if !self.eq_is_identity[3] {
                self.eq_skip_mask &= !(1 << 3);
            }
            self.eq_highs.set_coeffs(BiquadCoeffs::high_shelf(
                self.sample_rate,
                8500.0,
                0.70,
                highs_db,
            ));
        }
    }

    #[cold]
    #[inline(never)]
    fn slew_block_controls(&mut self) {
        let a = self.block_slew_a;
        let b = self.block_slew_b;
        let t = self.eff_target_params;
        let s = &mut self.smooth_params;
        let mut changed = false;

        macro_rules! slew_f {
            ($cur:expr, $tgt:expr) => {{
                let prev = $cur;
                let next = a * prev + b * $tgt;
                if next.to_bits() != prev.to_bits() {
                    $cur = next;
                    changed = true;
                }
            }};
        }
        macro_rules! set_u {
            ($cur:expr, $tgt:expr) => {{
                if $cur != $tgt {
                    $cur = $tgt;
                    changed = true;
                }
            }};
        }

        set_u!(s.enabled, t.enabled);
        set_u!(s.phase_rotator_enabled, t.phase_rotator_enabled);
        set_u!(s.agc_enabled, t.agc_enabled);
        set_u!(s.bass_mono_enabled, t.bass_mono_enabled);
        set_u!(s.stereo_width_enabled, t.stereo_width_enabled);
        slew_f!(s.input_gain_db, t.input_gain_db);
        slew_f!(s.final_drive_db, t.final_drive_db);
        slew_f!(s.range_pct, t.range_pct);
        slew_f!(s.power_pct, t.power_pct);
        slew_f!(s.speed_pct, t.speed_pct);
        slew_f!(s.deep_bass_db, t.deep_bass_db);
        slew_f!(s.bass_shape_pct, t.bass_shape_pct);
        slew_f!(s.stereo_width_pct, t.stereo_width_pct);
        slew_f!(s.bass_mono_freq_hz, t.bass_mono_freq_hz);
        slew_f!(s.output_ceiling_dbtp, t.output_ceiling_dbtp);
        slew_f!(s.agc_freeze_db, t.agc_freeze_db);
        slew_f!(s.agc_max_range_db, t.agc_max_range_db);
        slew_f!(s.band_coupling_pct, t.band_coupling_pct);
        slew_f!(s.bass_clip_pct, t.bass_clip_pct);
        slew_f!(s.clipper_softness_pct, t.clipper_softness_pct);
        slew_f!(s.mid_bass_db, t.mid_bass_db);
        slew_f!(s.presence_db, t.presence_db);
        slew_f!(s.highs_db, t.highs_db);
        slew_f!(s.agc_gate_slow_db, t.agc_gate_slow_db);
        slew_f!(s.agc_gate_persist_ms, t.agc_gate_persist_ms);
        slew_f!(s.agc_speed_pct, t.agc_speed_pct);
        slew_f!(s.agc_sidechain_hpf_hz, t.agc_sidechain_hpf_hz);
        slew_f!(s.progressive_release_pct, t.progressive_release_pct);
        slew_f!(s.glue_density_pct, t.glue_density_pct);
        slew_f!(s.noise_gate_depth_db, t.noise_gate_depth_db);
        slew_f!(s.kick_punch_pct, t.kick_punch_pct);
        slew_f!(s.bass_warmth_pct, t.bass_warmth_pct);
        slew_f!(s.hf_limit_db, t.hf_limit_db);
        slew_f!(s.clip_vs_limit_pct, t.clip_vs_limit_pct);
        slew_f!(s.stereo_max_boost_db, t.stereo_max_boost_db);
        slew_f!(s.stereo_max_atten_db, t.stereo_max_atten_db);
        for i in 0..4 {
            slew_f!(s.stereo_band_trim_pct[i], t.stereo_band_trim_pct[i]);
        }
        for i in 0..NUM_BANDS {
            slew_f!(s.band_trim_db[i], t.band_trim_db[i]);
            slew_f!(s.band_attack_scale[i], t.band_attack_scale[i]);
            slew_f!(s.band_release_scale[i], t.band_release_scale[i]);
            slew_f!(s.band_thresh_offset_db[i], t.band_thresh_offset_db[i]);
            slew_f!(s.band_lim_offset_db[i], t.band_lim_offset_db[i]);
        }
        slew_f!(s.transient_restore_pct, t.transient_restore_pct);
        slew_f!(s.agc_bass_coupling_pct, t.agc_bass_coupling_pct);
        slew_f!(s.wb1_density_pct, t.wb1_density_pct);
        slew_f!(s.noise_gate_thresh_db, t.noise_gate_thresh_db);
        slew_f!(s.final_treble_db, t.final_treble_db);
        slew_f!(s.bass_impact_pct, t.bass_impact_pct);
        slew_f!(s.bass_punch_pct, t.bass_punch_pct);
        set_u!(s.transient_restore_enabled, t.transient_restore_enabled);
        set_u!(s.deharsh_enabled, t.deharsh_enabled);
        slew_f!(s.deharsh_speed_pct, t.deharsh_speed_pct);
        let prev_xo = s.crossover_freqs_hz;
        let mut xo_slewed = false;
        for i in 0..6 {
            let next = a * s.crossover_freqs_hz[i] + b * t.crossover_freqs_hz[i];
            if next.to_bits() != s.crossover_freqs_hz[i].to_bits() {
                s.crossover_freqs_hz[i] = next;
                xo_slewed = true;
            }
        }
        if xo_slewed {
            s.crossover_freqs_hz = crate::params::sanitize_crossovers(s.crossover_freqs_hz);
            if (0..6).any(|i| s.crossover_freqs_hz[i].to_bits() != prev_xo[i].to_bits()) {
                changed = true;
            }
        }
        slew_f!(s.output_gain_db, t.output_gain_db);
        set_u!(s.output_auto_gain_enabled, t.output_auto_gain_enabled);
        set_u!(s.multiband_enabled, t.multiband_enabled);
        set_u!(s.density_enabled, t.density_enabled);
        set_u!(s.punch_enabled, t.punch_enabled);
        set_u!(s.low_end_enabled, t.low_end_enabled);
        set_u!(s.clarity_enabled, t.clarity_enabled);
        set_u!(s.final_limiter_enabled, t.final_limiter_enabled);
        slew_f!(s.agc_target_db, t.agc_target_db);
        set_u!(s.band_mute_mask, t.band_mute_mask);
        set_u!(s.band_solo_mask, t.band_solo_mask);
        set_u!(s.output_target_lock_enabled, t.output_target_lock_enabled);
        slew_f!(s.output_lufs_target_db, t.output_lufs_target_db);
        set_u!(s.stereo_preserve_pan_enabled, t.stereo_preserve_pan_enabled);

        if !changed {
            self.params_settled = true;
            return;
        }

        let snap = *s;
        self.derived = DerivedControls::compute(self.sample_rate, &snap);
        self.gains_settled = false;
        self.refresh_tone_eq(
            snap.deep_bass_db as f64,
            snap.mid_bass_db as f64,
            snap.bass_shape_pct as f64,
            snap.presence_db as f64,
            snap.highs_db as f64,
        );
        self.final_stage
            .update_treble_trim(self.sample_rate, snap.final_treble_db as f64);

        let bass_mono_hz = snap.bass_mono_freq_hz as f64;
        if (bass_mono_hz - self.last_bass_mono_hz).abs() >= 0.5 {
            self.last_bass_mono_hz = bass_mono_hz;
            self.mono_bass.set_freq(self.sample_rate, bass_mono_hz);
        }
        let sc_hz = snap.agc_sidechain_hpf_hz as f64;
        if (sc_hz - self.last_sc_hpf_hz).abs() >= 0.5 {
            self.last_sc_hpf_hz = sc_hz;
            self.agc_sc_filter.set_hpf(self.sample_rate, sc_hz);
        }

        let xo_f64 = snap.crossover_freqs_hz.map(|x| x as f64);
        let xo_changed = xo_f64
            .iter()
            .zip(self.last_crossover_hz.iter())
            .any(|(n, o)| (n - o).abs() >= 0.5);
        if xo_changed {
            self.last_crossover_hz = xo_f64;
            self.crossover.set_freqs(self.sample_rate, xo_f64);
        }
    }

    /// Stage 4: Update 3-band crest-aware dynamic transient restorer gains (control rate).
    #[inline(always)]
    fn update_transient_restorer(&mut self) {
        let amt = self.derived.transient_restore_norm;
        let mut max_b = 0.0_f64;
        for tb in &mut self.tr_bands {
            let desired_boost = if amt < 0.005
                || tb.med_sq < TR_MED_MINUS_48_PWR
                || tb.fast_sq <= tb.med_sq * TR_SPIKE_HALF_DB_RATIO
            {
                0.0
            } else {
                let spike_db = fast_min(pwr_to_db(tb.fast_sq / tb.med_sq) - 0.5, 6.0);
                let crest_db = fast_clamp(
                    pwr_to_db((tb.peak_env * tb.peak_env) / fast_max(tb.long_rms_sq, 1e-12)),
                    3.0,
                    24.0,
                );
                // Brickwalled low-crest masters (~6 dB) receive full restoration; dynamic masters (~14+ dB) stay subtle
                let squash_factor = fast_clamp((13.5 - crest_db) * (1.0 / 7.5), 0.25, 1.0);
                fast_clamp(spike_db * 0.72 * amt * squash_factor, 0.0, 4.5)
            };
            let c = if desired_boost > tb.boost_db {
                tb.att_c
            } else {
                tb.rel_c
            };
            tb.boost_db = c * tb.boost_db + (1.0 - c) * desired_boost;
            let next_lin = if tb.boost_db == 0.0 {
                1.0
            } else {
                db_to_lin(tb.boost_db)
            };
            tb.gain_lin_step = (next_lin - tb.gain_lin) * (1.0 / CTRL_DECIM as f64);
            if tb.boost_db > max_b {
                max_b = tb.boost_db;
            }
        }
        self.tr_peak_boost_db = fast_max(self.tr_peak_boost_db * self.tr_meter_decay, max_b);
    }

    /// Wideband falling-program & quiet-passage detector (runs regardless of AGC toggle so
    /// Stage 5 AGC and Stage 8 7-Band upward boost both preserve fade-outs, endings, and quiet bridges
    /// without ever false-triggering on normal rhythmic drum beats).
    /// Returns `(agc_in_db, mom_db)` so Stage 5 & Stage 8 reuse them without duplicate logs.
    #[inline(always)]
    fn update_falling_program_detector(&mut self) -> (f64, f64) {
        let agc_in_db = pwr_to_db(self.agc_rms_sq);
        let mom_db = pwr_to_db(self.agc_mom_sq);
        let slow3s_db = pwr_to_db(self.agc_slow3s_sq);
        self.last_agc_mom_db = mom_db;
        let freeze_db = self.smooth_params.agc_freeze_db as f64;

        self.agc_slope_tick = self.agc_slope_tick.saturating_add(1);
        if self.agc_slope_tick >= self.agc_slope_interval_ticks {
            self.agc_slope_tick = 0;
            if self.agc_slope_prev_db > -90.0 && mom_db > -90.0 {
                let inst_slope = (mom_db - self.agc_slope_prev_db) * 5.0;
                self.agc_slope_db_s = 0.45 * self.agc_slope_db_s + 0.55 * inst_slope;
                if self.agc_slope_db_s < -1.35 && mom_db > freeze_db - 6.0 {
                    self.agc_slope_neg_count = self.agc_slope_neg_count.saturating_add(1);
                } else {
                    self.agc_slope_neg_count = 0;
                }
            } else {
                self.agc_slope_db_s = 0.0;
                self.agc_slope_neg_count = 0;
            }
            self.agc_slope_prev_db = mom_db;
        }

        // Engage on: (a) true sustained drop (> 3.5 dB below 3 s avg), (b) sudden cliff step-down
        // (> 4.5 dB below both 400 ms and 3 s avg, catching chorus->quiet-bridge transitions before AGC surges),
        // or (c) continuous multi-tick fade-out (>= 0.40 s falling < -1.35 dB/s and > 1.0 dB below 3 s avg).
        let sustained_drop = mom_db < slow3s_db - 3.5 && slow3s_db > freeze_db;
        let cliff_drop =
            agc_in_db < mom_db - 4.5 && agc_in_db < slow3s_db - 4.5 && slow3s_db > freeze_db;
        let smooth_fade = self.agc_slope_db_s < -1.35
            && self.agc_slope_neg_count >= 2
            && mom_db < slow3s_db - 1.0
            && mom_db > freeze_db - 6.0;

        if sustained_drop || cliff_drop || smooth_fade {
            self.falling_program_active = true;
            self.falling_hold_ticks = self.falling_hold_reset_ticks;
        } else if self.falling_program_active {
            if self.falling_hold_ticks > 0 {
                self.falling_hold_ticks -= 1;
            }
            let recovered = mom_db >= slow3s_db - 1.5 && self.agc_slope_db_s > -0.5;
            if self.falling_hold_ticks == 0 && (recovered || slow3s_db <= freeze_db) {
                self.falling_program_active = false;
            }
        }
        (agc_in_db, mom_db)
    }

    /// Stage 5: Two-Band Dual-Threshold Gated Wideband AGC with Bass Coupling & Smooth 0 dB Bypass.
    #[inline(never)]
    fn update_agc_control(&mut self) {
        let (agc_in_db, _mom_db) = self.update_falling_program_detector();

        if self.smooth_params.agc_enabled == 0 {
            if self.agc_gain_db != 0.0 {
                self.agc_gain_db *= self.agc_bypass_c;
                if self.agc_gain_db.abs() < 1e-4 {
                    self.agc_gain_db = 0.0;
                    self.agc_gain_lin = 1.0;
                } else {
                    self.agc_gain_lin = db_to_lin(self.agc_gain_db);
                }
            }
            if self.agc_bass_gain_db != 0.0 {
                self.agc_bass_gain_db *= self.agc_bypass_c;
                if self.agc_bass_gain_db.abs() < 1e-4 {
                    self.agc_bass_gain_db = 0.0;
                    self.agc_bass_gain_lin = 1.0;
                } else {
                    self.agc_bass_gain_lin = db_to_lin(self.agc_bass_gain_db);
                }
            }
            return;
        }

        let d = &self.derived;
        let fast_db = pwr_to_db(self.agc_fast_sq);

        let freeze_db = self.smooth_params.agc_freeze_db as f64;
        let freeze_open_db = freeze_db + 2.5;
        let slow_gate_db = self.smooth_params.agc_gate_slow_db as f64;

        // Hard freeze gate (fast-closing on fade-outs & silence)
        if self.agc_freeze_open {
            if fast_db < freeze_db {
                self.agc_freeze_open = false;
            }
        } else if fast_db > freeze_open_db && agc_in_db > freeze_db {
            self.agc_freeze_open = true;
        }

        // Intermediate slow-gate with persistence timer
        if fast_db >= slow_gate_db {
            self.agc_gate_hold_ticks = d.agc_persist_ticks;
            self.agc_slow_gate_active = false;
        } else if self.agc_gate_hold_ticks > 0 {
            self.agc_gate_hold_ticks -= 1;
            self.agc_slow_gate_active = false;
        } else {
            self.agc_slow_gate_active = true;
        }

        let agc_target_db = d.agc_target_db;
        let agc_bass_target_db = d.agc_bass_target_db;

        if self.agc_freeze_open {
            self.agc_silence_ticks = 0;
            let raw_err_db = (agc_target_db - agc_in_db) * d.agc_strength;
            let desired_gain_db = fast_clamp(raw_err_db, d.agc_max_cut_db, d.agc_max_boost_db);

            // Fade-out / quiet-passage decay hold: freeze upward AGC movement while program is falling
            let freeze_up = self.falling_program_active || fast_db < agc_in_db - 3.5;
            if !(freeze_up && desired_gain_db > self.agc_gain_db) {
                let post_level_err = ((agc_in_db + self.agc_gain_db) - agc_target_db).abs();
                let in_window = post_level_err < 2.5;
                let c = if desired_gain_db < self.agc_gain_db {
                    if in_window {
                        d.agc_att_in
                    } else {
                        d.agc_att_out
                    }
                } else if self.agc_slow_gate_active {
                    d.agc_rel_slow_gate
                } else if in_window {
                    d.agc_rel_in
                } else {
                    d.agc_rel_out
                };

                self.agc_gain_db = c * self.agc_gain_db + (1.0 - c) * desired_gain_db;
                self.agc_gain_lin = db_to_lin(self.agc_gain_db);
            }

            // Two-band Bass AGC with adjustable bass coupling (1.0 = classic wideband, 0.0 = independent)
            let cpl = d.agc_bass_coupling;
            let desired_bass_db = if cpl > 0.995 {
                self.agc_gain_db
            } else {
                let bass_in_db = pwr_to_db(self.agc_bass_rms_sq);
                if bass_in_db < freeze_db - 4.0 {
                    self.agc_gain_db
                } else {
                    let indep = fast_clamp(
                        (agc_bass_target_db - bass_in_db) * d.agc_strength,
                        d.agc_max_cut_db,
                        d.agc_max_boost_db,
                    );
                    let blended = cpl * self.agc_gain_db + (1.0 - cpl) * indep;
                    let max_delta = (1.0 - cpl) * 6.0;
                    fast_clamp(
                        fast_clamp(
                            blended,
                            self.agc_gain_db - max_delta,
                            self.agc_gain_db + max_delta,
                        ),
                        d.agc_max_cut_db,
                        d.agc_max_boost_db,
                    )
                }
            };
            if !(freeze_up && desired_bass_db > self.agc_bass_gain_db) {
                let cb = if desired_bass_db < self.agc_bass_gain_db {
                    d.agc_att_out
                } else if self.agc_slow_gate_active {
                    d.agc_rel_slow_gate
                } else {
                    d.agc_rel_in
                };
                self.agc_bass_gain_db = cb * self.agc_bass_gain_db + (1.0 - cb) * desired_bass_db;
                self.agc_bass_gain_lin = db_to_lin(self.agc_bass_gain_db);
            }
        } else {
            // Below freeze threshold: hold strictly frozen; after 3 s silence gently relax both boost and cut toward 0 dB
            self.agc_silence_ticks = self.agc_silence_ticks.saturating_add(1);
            if self.agc_silence_ticks > self.agc_silence_relax_ticks {
                if self.agc_gain_db.abs() > 1e-4 {
                    self.agc_gain_db *= d.agc_relax_c;
                    if self.agc_gain_db.abs() < 1e-4 {
                        self.agc_gain_db = 0.0;
                        self.agc_gain_lin = 1.0;
                    } else {
                        self.agc_gain_lin = db_to_lin(self.agc_gain_db);
                    }
                }
                if self.agc_bass_gain_db.abs() > 1e-4 {
                    self.agc_bass_gain_db *= d.agc_relax_c;
                    if self.agc_bass_gain_db.abs() < 1e-4 {
                        self.agc_bass_gain_db = 0.0;
                        self.agc_bass_gain_lin = 1.0;
                    } else {
                        self.agc_bass_gain_lin = db_to_lin(self.agc_bass_gain_db);
                    }
                }
            }
        }
    }

    /// Stage 7: Pre-Multiband Wideband Progressive Glue Compressor (WB1).
    #[inline(always)]
    fn update_wb1_control(&mut self) {
        let d = &self.derived;
        if d.wb1_norm < 0.005 {
            if self.wb1_gain_db != 0.0 {
                self.wb1_gain_db *= d.wb1_rel_c_fast;
                if self.wb1_gain_db.abs() < 1e-4 {
                    self.wb1_gain_db = 0.0;
                    self.wb1_gain_lin = 1.0;
                } else {
                    self.wb1_gain_lin = db_to_lin(self.wb1_gain_db);
                }
            } else {
                self.wb1_gain_lin = 1.0;
            }
            return;
        }
        let desired_gr = if self.wb1_rms_sq > d.wb1_thresh_pwr {
            let level_db = pwr_to_db(self.wb1_rms_sq);
            fast_clamp((d.wb1_thresh_db - level_db) * d.wb1_slope, d.wb1_max_cut_db, 0.0)
        } else {
            0.0
        };
        let c = if desired_gr < self.wb1_gain_db {
            d.wb1_att_c
        } else {
            let depth = fast_clamp(-self.wb1_gain_db * 0.2, 0.0, 1.0) * d.prog_rel_norm;
            d.wb1_rel_c_base * (1.0 - depth) + d.wb1_rel_c_fast * depth
        };
        self.wb1_gain_db = c * self.wb1_gain_db + (1.0 - c) * desired_gr;
        self.wb1_gain_lin = db_to_lin(self.wb1_gain_db) * d.wb1_makeup_lin;
    }

    /// Stage 8: 7-band coupled compressor (with progressive release & true noise-floor gate)
    /// + Bands 3..7 adaptive target-width stereo controller (control rate = fs / 4).
    #[inline(never)]
    fn update_multiband_and_stereo_control(&mut self) {
        let d = &self.derived;
        let mb_active = d.mb_slope >= 1e-4;
        let mut coupled = [0.0_f64; NUM_BANDS];
        let mut gate_atten_db = [0.0_f64; NUM_BANDS];

        if mb_active {
            // Scale multiband upward boost cap gently down when wideband level sits > 6 dB below AGC target
            let post_agc_wb_db = self.last_agc_mom_db + self.agc_gain_db;
            let wb_up_taper =
                1.0 - fast_clamp((d.agc_target_db - 6.0 - post_agc_wb_db) * (1.0 / 18.0), 0.0, 0.75);
            let eff_mb_up_limit = d.mb_up_limit * wb_up_taper;

            for b in 0..NUM_BANDS {
                let st = &self.bands[b];
                let level_db = pwr_to_db(st.rms_sq);
                let exp_thresh = d.noise_gate_base_db + BAND_NG_REL_DB[b];
                if level_db < exp_thresh {
                    // Below noise-floor threshold: release any negative GR back to unity (never freeze cuts!)
                    // and engage optional downward noise gate cleanly.
                    coupled[b] = 0.0;
                    let below = fast_min(exp_thresh - level_db, 24.0);
                    gate_atten_db[b] = -fast_min(below * 0.65, d.noise_gate_depth_db);
                } else {
                    // Soft 12 dB taper on upward boost approaching `exp_thresh` (eliminates +8..+12 dB gate chatter cliff)
                    let up_taper = fast_clamp((level_db - exp_thresh) * (1.0 / 12.0), 0.0, 1.0);
                    let delta_db = d.mb_target_db[b] - level_db;
                    coupled[b] =
                        fast_clamp(delta_db * d.mb_slope, d.mb_max_cut_db, eff_mb_up_limit * up_taper);
                }
            }

            // Inter-band coupling links ONLY compressor gains (silent noise-gated bands stay decoupled).
            // Compute upper-band mean (Bands 3..7) separately from bass (Bands 1..2) so heavy sub/kick
            // bursts never drag down top-end air via global mean pull!
            if d.coupling_norm > 0.001 {
                let bass_mean = 0.5 * (coupled[0] + coupled[1]);
                let upper_mean =
                    (coupled[2] + coupled[3] + coupled[4] + coupled[5] + coupled[6]) * 0.2;
                let mean_pull = 0.22 * d.coupling_norm;
                coupled[0] += (bass_mean - coupled[0]) * mean_pull;
                coupled[1] += (bass_mean - coupled[1]) * mean_pull;
                for g in &mut coupled[2..NUM_BANDS] {
                    *g += (upper_mean - *g) * mean_pull;
                }
                let max_step = 14.0 - 11.5 * d.coupling_norm;
                let max_step_b2 = fast_max(max_step, 6.0);
                // Only couple downward gently between Band 2 (kick) and Band 3 (low-mid) while letting
                // upper bands stay immune to heavy bass GR
                for b in 1..NUM_BANDS {
                    let step = if b == 2 { max_step_b2 } else { max_step };
                    let diff = coupled[b] - coupled[b - 1];
                    if diff > step {
                        let excess = (diff - step) * 0.5;
                        if b == 2 {
                            coupled[b - 1] += excess;
                        } else {
                            coupled[b] -= excess;
                            coupled[b - 1] += excess;
                        }
                    } else if diff < -step {
                        let excess = (-step - diff) * 0.5;
                        coupled[b] += excess;
                        coupled[b - 1] -= excess;
                    }
                }
                for b in (1..NUM_BANDS).rev() {
                    let step = if b == 2 { max_step_b2 } else { max_step };
                    let diff = coupled[b] - coupled[b - 1];
                    if diff > step {
                        let excess = (diff - step) * 0.5;
                        if b == 2 {
                            coupled[b - 1] += excess;
                        } else {
                            coupled[b] -= excess;
                            coupled[b - 1] += excess;
                        }
                    } else if diff < -step {
                        let excess = (-step - diff) * 0.5;
                        coupled[b] += excess;
                        coupled[b - 1] -= excess;
                    }
                }
            }
        }

        for b in 0..NUM_BANDS {
            let st = &mut self.bands[b];
            let target_g = coupled[b];
            if target_g < st.comp_gain_db {
                // Downward compression attack is always active
                let c = d.mb_att_c[b];
                st.comp_gain_db = c * st.comp_gain_db + (1.0 - c) * target_g;
            } else if st.comp_gain_db < 0.0 {
                // Recovering from negative compression GR back up toward 0 dB ALWAYS breathes freely
                let step_target = if mb_active && self.falling_program_active {
                    fast_min(target_g, 0.0)
                } else {
                    target_g
                };
                let depth = fast_clamp(
                    fast_max(
                        -st.comp_gain_db * 0.1,
                        (fast_min(step_target, 0.0) - st.comp_gain_db) * (1.0 / 6.0),
                    ),
                    0.0,
                    1.0,
                ) * d.prog_rel_norm;
                let c = d.mb_rel_c_base[b] * (1.0 - depth) + d.mb_rel_c_fast[b] * depth;
                let next = c * st.comp_gain_db + (1.0 - c) * step_target;
                st.comp_gain_db = if mb_active && target_g > 0.0 && next >= 0.0 {
                    0.0
                } else {
                    next
                };
            } else if mb_active && self.falling_program_active {
                // Above 0 dB: freeze ONLY positive upward band boost during true fade-outs & quiet steps
            } else if mb_active {
                // Above 0 dB: smooth dedicated upward boost release (1.35 - 2.25 s)
                let c = d.mb_up_rel_c;
                st.comp_gain_db = c * st.comp_gain_db + (1.0 - c) * target_g;
            } else {
                let c = d.mb_rel_c_fast[b];
                st.comp_gain_db = c * st.comp_gain_db + (1.0 - c) * target_g;
            }

            let gc = if gate_atten_db[b] < st.gate_gain_db {
                d.mb_rel_c_base[b]
            } else {
                d.mb_att_c[b]
            };
            st.gate_gain_db = gc * st.gate_gain_db + (1.0 - gc) * gate_atten_db[b];
            let sum_db = st.comp_gain_db + st.gate_gain_db;
            let next_lin = if sum_db == 0.0 { 1.0 } else { db_to_lin(sum_db) };
            st.comp_gain_lin_step = (next_lin - st.comp_gain_lin) * (1.0 / CTRL_DECIM as f64);
        }

        // Stage 8b: Full-band low-end mono collapse (Bands 1..2 collapse to 0.0x side at 0% Width)
        let low_side_target = if d.stereo_enabled {
            fast_clamp(d.stereo_width_scale, 0.0, 1.0)
        } else {
            1.0
        };
        self.low_bands_side_gain = self.low_bands_side_coeff * self.low_bands_side_gain
            + (1.0 - self.low_bands_side_coeff) * low_side_target;
        let low_half = if (self.low_bands_side_gain - 1.0).abs() > 1e-4 {
            0.5 * (self.low_bands_side_gain - 1.0)
        } else {
            0.0
        };
        self.band_half_sg_m1[0] = low_half;
        self.band_half_sg_m1[1] = low_half;

        // Stage 8b: Multiband Adaptive Target-Width Stereo Imaging (Bands 3..7)
        let ws = d.stereo_width_scale;
        let mono_floor_scale = fast_clamp(ws, 0.0, 1.0);
        let eff_min = d.stereo_min_gain * mono_floor_scale;
        let blend_strength = 0.65 + 0.35 * (1.0 - mono_floor_scale);
        let width_allow = fast_clamp(ws * (1.0 / 0.35), 0.0, 1.0);

        for sb in 0..NUM_STEREO_BANDS {
            let st = &mut self.stereo_bands[sb];
            let target_s_gain = if d.stereo_enabled {
                if ws < 1e-4 {
                    0.0
                } else {
                    let m_rms = st.mid_rms_sq().sqrt();
                    let s_rms = st.side_rms_sq.sqrt();
                    if m_rms < 1e-5 {
                        if s_rms > 1e-6 {
                            eff_min
                        } else {
                            mono_floor_scale
                        }
                    } else {
                        let m_safe = m_rms + 1e-9;
                        if s_rms < 1e-6 * m_safe {
                            mono_floor_scale
                        } else {
                            let desired = (d.stereo_target_ratio[sb] * m_safe) / s_rms;
                            let blended = 1.0 + blend_strength * (desired - 1.0);
                            let mut clamped = fast_clamp(blended, eff_min, d.stereo_max_gain);
                            if d.stereo_preserve_pan {
                                // Algebraic check for band_corr >= -0.05 without sqrt/div:
                                let ll = st.ll_rms_sq;
                                let rr = st.rr_rms_sq;
                                let lr_cov = st.lr_cov;
                                let not_antiphase = lr_cov >= 0.0 || {
                                    let ll_rr = ll * rr;
                                    ll_rr <= 1e-24 || (lr_cov * lr_cov) <= 0.0025 * ll_rr
                                };
                                if not_antiphase {
                                    let diff_lr = (ll - rr).abs();
                                    let denom_lr = ll + rr + 1e-12;
                                    if diff_lr > 0.35 * denom_lr {
                                        let lr_bal = diff_lr / denom_lr;
                                        let pan_dom = fast_clamp(
                                            (lr_bal - 0.35) * (1.0 / 0.45),
                                            0.0,
                                            1.0,
                                        ) * width_allow;
                                        clamped = 1.0 + (1.0 - pan_dom) * (clamped - 1.0);
                                    }
                                }
                            }
                            if clamped > 1.0 {
                                let cur_ratio = s_rms / m_safe;
                                let conf =
                                    fast_clamp((cur_ratio - 0.015) * (1.0 / 0.060), 0.0, 1.0);
                                1.0 + conf * (clamped - 1.0)
                            } else {
                                clamped
                            }
                        }
                    }
                }
            } else {
                1.0
            };
            st.side_gain = st.gain_coeff * st.side_gain + (1.0 - st.gain_coeff) * target_s_gain;
            self.band_half_sg_m1[sb + 2] = if (st.side_gain - 1.0).abs() > 1e-4 {
                0.5 * (st.side_gain - 1.0)
            } else {
                0.0
            };
        }
    }

    /// Stage 9: Post-Multiband Wideband Glue / Density Compressor (WB2) with Progressive Release.
    #[inline(always)]
    fn update_glue_control(&mut self) {
        let d = &self.derived;
        if d.glue_norm < 0.005 {
            if self.glue_gain_db != 0.0 {
                self.glue_gain_db *= d.glue_rel_c_fast;
                if self.glue_gain_db.abs() < 1e-4 {
                    self.glue_gain_db = 0.0;
                    self.glue_gain_lin = 1.0;
                } else {
                    self.glue_gain_lin = db_to_lin(self.glue_gain_db);
                }
            } else {
                self.glue_gain_lin = 1.0;
            }
            return;
        }
        let desired_gr = if self.glue_rms_sq > d.glue_thresh_pwr {
            let level_db = pwr_to_db(self.glue_rms_sq);
            fast_clamp(
                (d.glue_thresh_db - level_db) * d.glue_slope,
                d.glue_max_cut_db,
                0.0,
            )
        } else {
            0.0
        };
        let c = if desired_gr < self.glue_gain_db {
            d.glue_att_c
        } else {
            let depth = fast_clamp(-self.glue_gain_db * 0.2, 0.0, 1.0) * d.prog_rel_norm;
            d.glue_rel_c_base * (1.0 - depth) + d.glue_rel_c_fast * depth
        };
        self.glue_gain_db = c * self.glue_gain_db + (1.0 - c) * desired_gr;
        self.glue_gain_lin = db_to_lin(self.glue_gain_db) * d.glue_makeup_lin;
    }

    /// Process a buffer of interleaved stereo f32 samples in-place (`[L0, R0, L1, R1, ...]`).
    pub fn process_interleaved_f32(&mut self, buf: &mut [f32]) {
        let _denormal_guard = DenormalGuard::new();
        for pair in buf.chunks_exact_mut(2) {
            let raw_l = pair[0] as f64;
            let raw_r = pair[1] as f64;
            let (in_l, in_r) = if raw_l.abs() <= 100.0 && raw_r.abs() <= 100.0 {
                (raw_l, raw_r)
            } else {
                (
                    if raw_l.is_finite() {
                        raw_l.clamp(-100.0, 100.0)
                    } else {
                        0.0
                    },
                    if raw_r.is_finite() {
                        raw_r.clamp(-100.0, 100.0)
                    } else {
                        0.0
                    },
                )
            };

            let (out_l, out_r) = self.process_frame(in_l, in_r);
            pair[0] = out_l as f32;
            pair[1] = out_r as f32;
        }
    }

    #[cold]
    #[inline(never)]
    fn step_audio_gain_smoothers(&mut self) {
        let mut all_settled = true;
        let ps_a = self.param_slew_alpha;
        let ga = self.audio_gain_slew_alpha;
        let aa = self.audition_slew_alpha;

        macro_rules! step_one {
            ($cur:expr, $tgt:expr, $alpha:expr) => {{
                let diff = $tgt - $cur;
                if diff.abs() <= 1e-13 {
                    $cur = $tgt;
                } else {
                    $cur += $alpha * diff;
                    all_settled = false;
                }
            }};
        }

        let target_mix = if self.target_params.enabled != 0 { 1.0 } else { 0.0 };
        step_one!(self.bypass_mix, target_mix, ps_a);

        let target_mono_mix = if self.target_params.bass_mono_enabled != 0 { 1.0 } else { 0.0 };
        step_one!(self.bass_mono_mix, target_mono_mix, ps_a);

        step_one!(self.smooth_in_gain_lin, self.derived.in_gain_lin, ga);
        step_one!(self.smooth_out_gain_pre_lin, self.derived.out_gain_pre_lin, ga);
        step_one!(self.smooth_out_gain_post_lin, self.derived.out_gain_post_lin, ga);
        step_one!(self.smooth_makeup_lin, self.derived.makeup_lin, ga);
        step_one!(self.out_auto_pre_lin, self.out_auto_pre_target_lin, ga);
        step_one!(self.out_auto_post_lin, self.out_auto_post_target_lin, ga);
        step_one!(self.target_lock_pre_lin, self.target_lock_pre_target_lin, ga);
        step_one!(self.target_lock_post_lin, self.target_lock_post_target_lin, ga);

        for b in 0..NUM_BANDS {
            step_one!(
                self.smooth_band_post_trim_lin[b],
                self.derived.band_post_trim_lin[b],
                ga
            );
            step_one!(
                self.bands[b].audition_gain,
                self.derived.band_audition_target[b],
                aa
            );
        }

        self.cached_pre_boost =
            self.target_lock_pre_lin * self.smooth_out_gain_pre_lin * self.out_auto_pre_lin;
        self.cached_total_out_lin =
            self.smooth_out_gain_post_lin * self.out_auto_post_lin * self.target_lock_post_lin;
        self.gains_settled = all_settled;
    }

    #[inline]
    fn process_frame(&mut self, raw_l: f64, raw_r: f64) -> (f64, f64) {
        let ctr = self.block_counter;
        self.block_counter = ctr.wrapping_add(1);

        if ctr & 63 == 0 {
            self.flush_all_denormals();
            if !self.params_settled {
                self.slew_block_controls();
            }
        }
        if !self.gains_settled {
            self.step_audio_gain_smoothers();
        }

        let in_pwr = 0.5 * (raw_l * raw_l + raw_r * raw_r);
        self.meter_in_rms_sq += self.meter_alpha * (in_pwr - self.meter_in_rms_sq);
        self.meter_in_peak_l = fast_max(self.meter_in_peak_l * self.meter_peak_decay, raw_l.abs());
        self.meter_in_peak_r = fast_max(self.meter_in_peak_r * self.meter_peak_decay, raw_r.abs());
        self.in_r128.process(raw_l, raw_r);

        // Exact PDC latency-aligned interleaved dry delay line
        let d_len = self.dry_delay.len();
        let d_idx = self.dry_delay_idx;
        let slot = &mut self.dry_delay[d_idx];
        let (dry_l, dry_r) = *slot;
        *slot = (raw_l, raw_r);
        let next_d = d_idx + 1;
        self.dry_delay_idx = if next_d == d_len { 0 } else { next_d };

        let ctrl_tick = (ctr & (CTRL_DECIM - 1)) == 0;

        // =====================================================================
        // STAGE 1: Input trim + 25 Hz Subsonic HPF
        // =====================================================================
        let in_g = self.smooth_in_gain_lin;
        let (mut l, mut r) = self.subsonic_hpf.process(raw_l * in_g, raw_r * in_g);

        // =====================================================================
        // STAGE 2: 4-Stage Allpass Phase Rotator (skip completely when settled OFF)
        // =====================================================================
        if self.target_params.phase_rotator_enabled != 0 || self.phase_rot_mix > 1e-4 {
            let target_rot_mix = if self.target_params.phase_rotator_enabled != 0 {
                1.0
            } else {
                0.0
            };
            self.phase_rot_mix += self.param_slew_alpha * (target_rot_mix - self.phase_rot_mix);
            if self.phase_rot_mix <= 1e-4 && self.target_params.phase_rotator_enabled == 0 {
                self.phase_rot_mix = 0.0;
                self.phase_rotator.reset();
            } else {
                let (rot_l, rot_r) = self.phase_rotator.process(l, r);
                if self.phase_rot_mix > 0.9999 {
                    l = rot_l;
                    r = rot_r;
                } else {
                    let rm = self.phase_rot_mix;
                    l += rm * (rot_l - l);
                    r += rm * (rot_r - r);
                }
            }
        }

        // =====================================================================
        // STAGE 3: Independent Mono Bass (exact AP2 -/+ mix * LP4_mono(side), 4 mono biquads)
        // =====================================================================
        (l, r) = self.mono_bass.process(l, r, self.bass_mono_mix);

        // =====================================================================
        // STAGE 4: Pre-AGC 3-Band Dynamic Transient Restorer
        // =====================================================================
        let tr_sig = self.tr_split.split(l, r);
        for b in 0..3 {
            let (bl, br) = tr_sig[b];
            let pwr = 0.5 * (bl * bl + br * br);
            let pk = fast_max(bl.abs(), br.abs());
            let tb = &mut self.tr_bands[b];
            tb.fast_sq += tb.fast_alpha * (pwr - tb.fast_sq);
            tb.med_sq += tb.med_alpha * (pwr - tb.med_sq);
            tb.long_rms_sq += tb.long_alpha * (pwr - tb.long_rms_sq);
            tb.peak_env = fast_max(tb.peak_env * tb.peak_rel_c, pk);
        }
        if ctrl_tick {
            self.update_transient_restorer();
        }
        for tb in &mut self.tr_bands {
            tb.gain_lin += tb.gain_lin_step;
        }
        l = tr_sig[0].0 * self.tr_bands[0].gain_lin
            + tr_sig[1].0 * self.tr_bands[1].gain_lin
            + tr_sig[2].0 * self.tr_bands[2].gain_lin;
        r = tr_sig[0].1 * self.tr_bands[0].gain_lin
            + tr_sig[1].1 * self.tr_bands[1].gain_lin
            + tr_sig[2].1 * self.tr_bands[2].gain_lin;

        // =====================================================================
        // STAGE 5: Two-Band Dual-Threshold Gated Wideband AGC + Perceptual Sidechain
        // =====================================================================
        let x5 = F64x2::new(l, r);
        let (sc_l, sc_r) = self.agc_sc_filter.process_vec(x5).to_tuple();
        let agc_pwr = 0.5 * (sc_l * sc_l + sc_r * sc_r);
        self.agc_rms_sq += self.agc_rms_alpha * (agc_pwr - self.agc_rms_sq);
        self.agc_fast_sq += self.agc_fast_alpha * (agc_pwr - self.agc_fast_sq);
        self.agc_mom_sq += self.agc_mom_alpha * (agc_pwr - self.agc_mom_sq);
        self.agc_slow3s_sq += self.agc_slow3s_alpha * (agc_pwr - self.agc_slow3s_sq);

        let (agc_lo, agc_ap) = self.agc_split.split_lp_ap_vec(x5);
        let (agc_lo_l, agc_lo_r) = agc_lo.to_tuple();
        let agc_bass_pwr = 0.5 * (agc_lo_l * agc_lo_l + agc_lo_r * agc_lo_r);
        self.agc_bass_rms_sq += self.agc_bass_rms_alpha * (agc_bass_pwr - self.agc_bass_rms_sq);

        if ctrl_tick {
            self.update_agc_control();
        }
        let g_hi = F64x2::splat(self.agc_gain_lin);
        let g_delta = F64x2::splat(self.agc_bass_gain_lin - self.agc_gain_lin);
        let mut x6 = agc_ap * g_hi + agc_lo * g_delta;

        // =====================================================================
        // STAGE 6: 4-Zone Musical Tone Shaper + Bass Impact/Punch + Harmonic Warmth
        // =====================================================================
        let eq_skip = self.eq_skip_mask;
        if (eq_skip & (1 << 0)) == 0 {
            x6 = self.eq_deep_bass.process_vec(x6);
        }
        if (eq_skip & (1 << 1)) == 0 {
            x6 = self.eq_mid_bass.process_vec(x6);
        }
        if (eq_skip & (1 << 2)) == 0 {
            x6 = self.eq_presence.process_vec(x6);
        }
        if (eq_skip & (1 << 3)) == 0 {
            x6 = self.eq_highs.process_vec(x6);
        }
        (l, r) = x6.to_tuple();

        let impact = self.derived.bass_impact_norm;
        if impact > 0.005 {
            let (il, ir) = self.bass_impact_unit.process(l, r, 0.45 * impact, false);
            l += il;
            r += ir;
        }
        let punch = self.derived.bass_punch_norm;
        if punch > 0.005 {
            let (pl, pr) = self.bass_punch_unit.process(l, r, 0.52 * punch, true);
            l += pl;
            r += pr;
        }

        let warmth = self.derived.bass_warmth_norm;
        if warmth > 1e-4 {
            self.warmth_was_active = true;
            let (sub_l, sub_r) = self.warmth_in_lpf.process(l, r);
            // Smooth C-infinity soft saturation + 4th-order LR4 250 Hz LPF (inline fast_tanh_f64!)
            let xcl = fast_tanh_f64(sub_l * 1.8);
            let xcr = fast_tanh_f64(sub_r * 1.8);
            let gl = (0.55 + 0.45 * xcl) * (xcl * xcl);
            let gr = (0.55 + 0.45 * xcr) * (xcr * xcr);
            let hv = self
                .warmth_out_lpf
                .process_vec(self.warmth_out_hpf.process_vec(F64x2::new(gl, gr)));
            let (h_l, h_r) = hv.to_tuple();
            let amt = 0.22 * warmth;
            l += h_l * amt;
            r += h_r * amt;
        } else if self.warmth_was_active {
            self.warmth_was_active = false;
            self.warmth_in_lpf.reset();
            self.warmth_out_hpf.reset();
            self.warmth_out_lpf.reset();
        }

        // =====================================================================
        // STAGE 7: Pre-Multiband Wideband Progressive Glue Compressor (WB1)
        // =====================================================================
        let x7 = F64x2::new(l, r);
        let (w1_l, w1_r) = self.wb1_sc_filter.process_vec(x7).to_tuple();
        let w1_pwr = 0.5 * (w1_l * w1_l + w1_r * w1_r);
        self.wb1_rms_sq += self.wb1_rms_alpha * (w1_pwr - self.wb1_rms_sq);
        if ctrl_tick {
            self.update_wb1_control();
        }
        let x8 = x7 * F64x2::splat(self.wb1_gain_lin);

        // =====================================================================
        // STAGE 8: Phase-Aligned 7-Band LR4 Multiband Dynamics + Multiband Stereo
        // =====================================================================
        let band_sig = self.crossover.split_vec(x8);
        for b in 0..NUM_BANDS {
            let (bl, br) = band_sig[b].to_tuple();
            let bl2 = bl * bl;
            let br2 = br * br;
            let pwr = 0.5 * (bl2 + br2);
            let st = &mut self.bands[b];
            st.rms_sq += st.rms_alpha * (pwr - st.rms_sq);

            if b >= 2 {
                let sb = &mut self.stereo_bands[b - 2];
                let a = sb.rms_alpha;
                let side = 0.5 * (bl - br);
                sb.side_rms_sq += a * (side * side - sb.side_rms_sq);
                sb.ll_rms_sq += a * (bl2 - sb.ll_rms_sq);
                sb.rr_rms_sq += a * (br2 - sb.rr_rms_sq);
                sb.lr_cov += a * (bl * br - sb.lr_cov);
            }
        }
        if ctrl_tick {
            self.update_multiband_and_stereo_control();
        }

        let mut sum_l = 0.0_f64;
        let mut sum_r = 0.0_f64;

        for b in 0..NUM_BANDS {
            let st = &mut self.bands[b];
            st.comp_gain_lin += st.comp_gain_lin_step;
            let (raw_bl, raw_br) = band_sig[b].to_tuple();
            let mut bl = raw_bl * st.comp_gain_lin;
            let mut br = raw_br * st.comp_gain_lin;

            // Branchless M/S width transform (precomputed half*(sg - 1) at control rate)
            let ms_d = (bl - br) * self.band_half_sg_m1[b];
            bl += ms_d;
            br -= ms_d;

            let desired_lim = if LIM_USE_RMS[b] {
                let p = fast_max(bl * bl, br * br);
                st.lim_pwr1 += st.lim_pwr_alpha * (p - st.lim_pwr1);
                st.lim_pwr2 += st.lim_pwr_alpha * (st.lim_pwr1 - st.lim_pwr2);
                if st.lim_pwr2 > self.derived.mb_lim_pwr_thresh[b] {
                    self.derived.mb_lim_thresh_div_sqrt_k[b] / st.lim_pwr2.sqrt()
                } else {
                    1.0
                }
            } else {
                let lim_thresh_lin = self.derived.mb_lim_thresh_lin[b];
                let b_peak = fast_max(bl.abs(), br.abs());
                if b_peak > lim_thresh_lin && b_peak > 1e-12 {
                    lim_thresh_lin / b_peak
                } else {
                    1.0
                }
            };
            let la = if desired_lim < st.lim_gain {
                self.derived.mb_eff_lim_att_alpha[b]
            } else {
                self.derived.mb_eff_lim_rel_alpha[b]
            };
            st.lim_gain += la * (desired_lim - st.lim_gain);

            let post =
                st.lim_gain * self.smooth_band_post_trim_lin[b] * st.audition_gain;
            sum_l += bl * post;
            sum_r += br * post;
        }
        // Factor common multiband makeup_lin once outside the 7-band summation loop
        sum_l *= self.smooth_makeup_lin;
        sum_r *= self.smooth_makeup_lin;

        // =====================================================================
        // STAGE 9: Post-Multiband Wideband Glue / Density Compressor (WB2)
        // =====================================================================
        let (gsc_l, gsc_r) = self.glue_sc_filter.process(sum_l, sum_r);
        let glue_pwr = 0.5 * (gsc_l * gsc_l + gsc_r * gsc_r);
        self.glue_rms_sq += self.glue_rms_alpha * (glue_pwr - self.glue_rms_sq);
        if ctrl_tick {
            self.update_glue_control();
        }
        sum_l *= self.glue_gain_lin;
        sum_r *= self.glue_gain_lin;

        // =====================================================================
        // STAGES 10 & 11: Split-Band Final Peak Control + Ceiling-Tied Bass Clipper
        //                 + Post-Clipper Treble Trim + 5 ms S-Curve 4x True-Peak Ceiling
        //                 + Split Pre/Post Loudness Target Lock OR Output Unity Auto-Gain
        //                 + Manual Output Level Trim
        // =====================================================================
        let pre_boost = self.cached_pre_boost;
        let (pre_trim_l, pre_trim_r) = self.final_stage.process(
            sum_l * pre_boost,
            sum_r * pre_boost,
            &self.derived.final_ctrl,
        );

        let total_out_lin = self.cached_total_out_lin;
        let synced_now = self.bypass_mix > 0.9999 && total_out_lin == 1.0;
        if self.out_r128_k_synced && !synced_now {
            // Exact 0-ULP state handoff from sample n-1 before diverging
            self.out_r128.k_shelf = self.pre_trim_lufs_shelf;
            self.out_r128.k_hpf = self.pre_trim_lufs_hpf;
            self.out_r128_k_synced = false;
        }

        let kv = self
            .pre_trim_lufs_hpf
            .process_vec(self.pre_trim_lufs_shelf.process_vec(F64x2::new(pre_trim_l, pre_trim_r)));
        let (pkl, pkr) = kv.to_tuple();
        let z_pre = pkl * pkl + pkr * pkr;
        self.pre_trim_lufs_pwr_sum += self.lufs_alpha * (z_pre - self.pre_trim_lufs_pwr_sum);

        if ctrl_tick {
            let in_mom_pwr = self.in_r128.momentary_pwr();
            let audition_active =
                (self.target_params.band_mute_mask | self.target_params.band_solo_mask) != 0;
            let target_lock_on = self.smooth_params.output_target_lock_enabled != 0;

            // Exact power-domain relative gate (0 log10 & 0 fdiv when Auto-Gain/Target-Lock are OFF!)
            let mut gate_open = false;
            if !audition_active
                && self.bypass_mix > 0.999
                && in_mom_pwr > LUFS_MINUS_38_PWR
                && self.pre_trim_lufs_pwr_sum > LUFS_MINUS_38_PWR
            {
                let in_clamped_pwr = fast_min(in_mom_pwr, LUFS_PLUS_12_PWR);
                let above_rel = !(self.out_ag_weight > 1e-4 && self.out_ag_in_pwr > 1e-15)
                    || in_clamped_pwr * self.out_ag_weight
                        >= self.out_ag_in_pwr * REL_GATE_MINUS_4_5_DB_PWR;
                if above_rel {
                    self.out_ag_below_rel_ticks = 0;
                    gate_open = true;
                } else {
                    self.out_ag_below_rel_ticks = self.out_ag_below_rel_ticks.saturating_add(1);
                    if self.out_ag_below_rel_ticks >= self.out_ag_rel_hold_ticks {
                        gate_open = true;
                    }
                }
            }
            if gate_open {
                let pc = self.out_ag_pwr_coeff;
                self.out_ag_in_pwr = pc * self.out_ag_in_pwr + (1.0 - pc) * in_mom_pwr;
                self.out_ag_weight = pc * self.out_ag_weight + (1.0 - pc);
            }

            // Priority 1: Closed-loop Split Pre/Post Loudness Target Lock
            if target_lock_on {
                let prev_db = self.target_lock_gain_db;
                if !audition_active
                    && self.bypass_mix > 0.999
                    && in_mom_pwr > LUFS_MINUS_42_PWR
                    && self.out_r128.momentary_pwr() > LUFS_MINUS_42_PWR
                {
                    let target_lufs = self.smooth_params.output_lufs_target_db as f64;
                    let pre_out_lufs = self.out_r128.control_lufs()
                        - fast_min(self.smooth_params.output_gain_db as f64, 0.0);
                    let err_db = target_lufs - pre_out_lufs;
                    if err_db.abs() > 0.15 {
                        let step = fast_clamp(
                            err_db * self.target_lock_int_k,
                            -self.target_lock_max_step_db,
                            self.target_lock_max_step_db,
                        );
                        self.target_lock_gain_db =
                            fast_clamp(self.target_lock_gain_db + step, -18.0, 12.0);
                    }
                }
                if self.target_lock_gain_db != prev_db {
                    let g = self.target_lock_gain_db;
                    self.target_lock_pre_target_lin = if g > 0.0 { db_to_lin(g) } else { 1.0 };
                    self.target_lock_post_target_lin = if g < 0.0 { db_to_lin(g) } else { 1.0 };
                    self.gains_settled = false;
                }
            } else if self.target_lock_gain_db.abs() > 1e-4 {
                self.target_lock_gain_db *= self.out_auto_slew_off;
                if self.target_lock_gain_db.abs() <= 1e-4 {
                    self.target_lock_gain_db = 0.0;
                    self.target_lock_pre_target_lin = 1.0;
                    self.target_lock_post_target_lin = 1.0;
                } else {
                    let g = self.target_lock_gain_db;
                    self.target_lock_pre_target_lin = if g > 0.0 { db_to_lin(g) } else { 1.0 };
                    self.target_lock_post_target_lin = if g < 0.0 { db_to_lin(g) } else { 1.0 };
                }
                self.gains_settled = false;
            }

            // Priority 2: Closed-loop Split Pre/Post Output Unity Auto-Gain ("Match In")
            if !target_lock_on && self.smooth_params.output_auto_gain_enabled != 0 {
                let prev_db = self.out_auto_gain_db;
                if gate_open && !self.falling_program_active {
                    let post_match_pwr = self.pre_trim_lufs_pwr_sum
                        * (self.out_auto_post_lin * self.out_auto_post_lin);
                    if post_match_pwr > 1e-12 {
                        let err_db = pwr_to_db(fast_min(in_mom_pwr, LUFS_PLUS_12_PWR) / post_match_pwr);
                        if err_db.abs() > 0.12 {
                            let step = fast_clamp(
                                err_db * self.out_auto_int_k,
                                -self.out_auto_max_step_db,
                                self.out_auto_max_step_db,
                            );
                            self.out_auto_gain_db =
                                fast_clamp(self.out_auto_gain_db + step, -24.0, 12.0);
                        }
                    }
                }
                if self.out_auto_gain_db != prev_db {
                    let g = self.out_auto_gain_db;
                    self.out_auto_pre_target_lin = if g > 0.0 { db_to_lin(g) } else { 1.0 };
                    self.out_auto_post_target_lin = if g < 0.0 { db_to_lin(g) } else { 1.0 };
                    self.gains_settled = false;
                }
            } else if self.out_auto_gain_db.abs() > 1e-4 {
                self.out_auto_gain_db *= self.out_auto_slew_off;
                if self.out_auto_gain_db.abs() <= 1e-4 {
                    self.out_auto_gain_db = 0.0;
                    self.out_auto_pre_target_lin = 1.0;
                    self.out_auto_post_target_lin = 1.0;
                } else {
                    let g = self.out_auto_gain_db;
                    self.out_auto_pre_target_lin = if g > 0.0 { db_to_lin(g) } else { 1.0 };
                    self.out_auto_post_target_lin = if g < 0.0 { db_to_lin(g) } else { 1.0 };
                }
                self.gains_settled = false;
            }
        }

        let wet_l = pre_trim_l * total_out_lin;
        let wet_r = pre_trim_r * total_out_lin;

        let mix = self.bypass_mix;
        let (out_l, out_r) = if mix > 0.9999 {
            (wet_l, wet_r)
        } else if mix < 1e-5 {
            (dry_l, dry_r)
        } else {
            (dry_l + mix * (wet_l - dry_l), dry_r + mix * (wet_r - dry_r))
        };

        let out_l2 = out_l * out_l;
        let out_r2 = out_r * out_r;
        let out_pwr = 0.5 * (out_l2 + out_r2);
        self.meter_out_rms_sq += self.meter_alpha * (out_pwr - self.meter_out_rms_sq);
        self.meter_out_peak_l = fast_max(self.meter_out_peak_l * self.meter_peak_decay, out_l.abs());
        self.meter_out_peak_r = fast_max(self.meter_out_peak_r * self.meter_peak_decay, out_r.abs());
        if self.out_r128_k_synced {
            self.out_r128.accumulate_power(z_pre);
        } else {
            self.out_r128.process(out_l, out_r);
        }
        let ca = self.corr_alpha;
        self.corr_ll += ca * (out_l2 - self.corr_ll);
        self.corr_rr += ca * (out_r2 - self.corr_rr);
        self.corr_lr += ca * (out_l * out_r - self.corr_lr);
        (out_l, out_r)
    }
}

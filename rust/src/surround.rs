//! Full gain-linked 11-stage 7-band multichannel surround processor (`3..=8` channels, up to 7.1).
//!
//! Preserves 360-degree phantom imaging and LFE balance by running identical phase-aligned filter
//! banks across all active channel pairs while driving every dynamic stage (Transient Restorer,
//! 2-Band Gated AGC, WB1 Glue, 7-Band Multiband Dynamics + De-Harsh, WB2 Glue, 4-Band Priority
//! Final Limiter, 5 ms 4x True-Peak Ceiling Limiter, and ITU-R BS.1770-4 LUFS Target Lock) from
//! ONE shared linked detector and applying the exact same scalar gain to every channel.
//!
//! Standard SMPTE / ITU / WAV / FLAC / VST3 channel order is assumed:
//! - 3ch: L, R, C
//! - 4ch: L, R, Ls, Rs
//! - 5ch: L, R, C, Ls, Rs
//! - 6ch (5.1): L, R, C, **LFE**, Ls, Rs
//! - 7ch (6.1): L, R, C, **LFE**, Cs, Ls, Rs
//! - 8ch (7.1): L, R, C, **LFE**, Lrs, Rrs, Lss, Rss

use std::f64::consts::FRAC_1_SQRT_2;

use crate::biquad::{
    flush_denormal, BiquadCoeffs, Crossover3Band, Crossover4Band, Crossover7Band, F64x2,
    PhaseRotator, SidechainWeightFilter, StereoBiquad, StereoButterworthHp2, StereoLr4Lowpass,
    StereoLr4Split, StereoRlbHighpass, NUM_BANDS,
};
use crate::fastmath::{fast_clamp, fast_max, fast_min, fast_tanh_f64, DenormalGuard};
use crate::limiter::{
    boxed_zero_f64, boxed_zero_stereo, build_halfband_pairs, soft_clip_sample, BoxcarSmoother,
    FinalStageControls, FixedStereoDelay, HalfBandUp2x, LinearPhaseFirLpf, Oversampler2xClipper,
    Oversampler4xClipper, HB1_HALF, HB1_N, HB1_N2, HB1_PAIRS, HB2_HALF, HB2_N, HB2_N2, HB2_PAIRS,
    HM_FIR_HALF, HM_FIR_N, HM_FIR_N2, LM_FIR_HALF, LM_FIR_N, LM_FIR_N2, MAX_LOOKAHEAD_SAMPLES,
    OVERSAMPLER_2X_DELAY, OVERSAMPLER_4X_DELAY, STAGE6_ALIGN_DELAY,
};
use crate::params::{sanitize_crossovers, DspMetrics, DspParams, MeterFrame};
use crate::processor::{
    db_to_lin, effective_section_targets, lin_to_db, one_pole_coeff, params_bitwise_eq, pwr_to_db,
    BandState, DerivedControls, EbuR128Meter, TransientBandState, BAND_NG_REL_DB, CTRL_DECIM,
    LIM_USE_RMS, LUFS_MINUS_38_PWR, LUFS_MINUS_42_PWR, LUFS_PLUS_12_PWR, REL_GATE_MINUS_4_5_DB_PWR,
    TR_MED_MINUS_48_PWR, TR_SPIKE_HALF_DB_RATIO,
};

pub const MAX_SURROUND_CH: usize = 8;
const SURROUND_BS1770_WEIGHT: f64 = 1.412_537_544_622_754_4; // +1.5 dB per ITU-R BS.1770-4

#[inline]
fn boxed_zero_ch<const N: usize>() -> Box<[[f64; MAX_SURROUND_CH]; N]> {
    vec![[0.0_f64; MAX_SURROUND_CH]; N]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

#[inline]
fn is_lfe_channel(channels: usize, ch: usize) -> bool {
    channels >= 6 && ch == 3
}

fn bs1770_channel_weights(channels: usize) -> [f64; MAX_SURROUND_CH] {
    let mut w = [0.0_f64; MAX_SURROUND_CH];
    match channels {
        3 => {
            w[0] = 1.0;
            w[1] = 1.0;
            w[2] = 1.0;
        }
        4 => {
            w[0] = 1.0;
            w[1] = 1.0;
            w[2] = SURROUND_BS1770_WEIGHT;
            w[3] = SURROUND_BS1770_WEIGHT;
        }
        5 => {
            w[0] = 1.0;
            w[1] = 1.0;
            w[2] = 1.0;
            w[3] = SURROUND_BS1770_WEIGHT;
            w[4] = SURROUND_BS1770_WEIGHT;
        }
        6..=8 => {
            w[0] = 1.0;
            w[1] = 1.0;
            w[2] = 1.0;
            w[3] = 0.0; // LFE excluded per ITU-R BS.1770-4
            for ch in 4..channels {
                w[ch] = SURROUND_BS1770_WEIGHT;
            }
        }
        _ => {
            for ch in 0..channels.min(MAX_SURROUND_CH) {
                w[ch] = 1.0;
            }
        }
    }
    w
}

/// Multichannel linked C1 S-curve lookahead peak limiter (exact same O(1) sliding window and
/// dual-boxcar ramp as `LookaheadLimiterCore`, applied symmetrically across all channels).
struct MultichannelLookaheadCore {
    delay_len: usize,
    peak_window_len: usize,
    delay: Box<[[f64; MAX_SURROUND_CH]; MAX_LOOKAHEAD_SAMPLES]>,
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

impl MultichannelLookaheadCore {
    fn new(half_win: usize) -> Self {
        let half_win = half_win.clamp(4, (MAX_LOOKAHEAD_SAMPLES / 2) - 4);
        let delay_len = 2 * half_win - 1;
        let peak_window_len = 2 * half_win;
        Self {
            delay_len,
            peak_window_len,
            delay: boxed_zero_ch::<MAX_LOOKAHEAD_SAMPLES>(),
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
        self.delay.fill([0.0; MAX_SURROUND_CH]);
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

    #[cold]
    #[inline(never)]
    fn rebuild_window_from_delay(&mut self, channels: usize) {
        let d = self.delay_len;
        let mut idx = if self.write_idx == 0 {
            d - 1
        } else {
            self.write_idx - 1
        };
        let mut m = 0.0_f64;
        for i in 0..d {
            let s = &self.delay[idx];
            for ch in 0..channels {
                m = fast_max(m, s[ch].abs());
            }
            self.front_max[i] = m;
            idx = if idx == 0 { d - 1 } else { idx - 1 };
        }
        self.front_max[d] = m;
        self.front_len = self.peak_window_len;
        self.back_len = 0;
        self.back_max = 0.0;
        self.window_stale = false;
    }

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

    #[inline(always)]
    fn process_delay_only(
        &mut self,
        in_ch: &[f64; MAX_SURROUND_CH],
    ) -> ([f64; MAX_SURROUND_CH], f64) {
        let w = self.write_idx;
        let delayed = self.delay[w];
        self.delay[w] = *in_ch;
        self.write_idx = if w + 1 == self.delay_len { 0 } else { w + 1 };
        self.window_stale = true;
        (delayed, 1.0)
    }

    #[inline(always)]
    fn process_band(
        &mut self,
        in_ch: &[f64; MAX_SURROUND_CH],
        channels: usize,
        ceiling: f64,
        rel_fast: f64,
        rel_slow: f64,
    ) -> ([f64; MAX_SURROUND_CH], f64) {
        if self.window_stale {
            self.rebuild_window_from_delay(channels);
        }
        let mut inst_peak = 0.0_f64;
        for ch in 0..channels {
            inst_peak = fast_max(inst_peak, in_ch[ch].abs());
        }
        self.process(in_ch, channels, inst_peak, ceiling, rel_fast, rel_slow)
    }

    #[inline(always)]
    fn process(
        &mut self,
        in_ch: &[f64; MAX_SURROUND_CH],
        channels: usize,
        inst_peak: f64,
        ceiling: f64,
        rel_fast: f64,
        rel_slow: f64,
    ) -> ([f64; MAX_SURROUND_CH], f64) {
        let w = self.write_idx;
        let mut delayed = self.delay[w];
        self.delay[w] = *in_ch;
        self.write_idx = if w + 1 == self.delay_len { 0 } else { w + 1 };

        let window_pk = self.push_window_peak(inst_peak);
        if window_pk <= ceiling || window_pk <= 1e-12 {
            if self.is_unity() {
                return (delayed, 1.0);
            }
            const UNITY_SNAP: f64 = 1.0 - 1e-12;
            let next_f = rel_fast * self.rel_fast_env + (1.0 - rel_fast);
            self.rel_fast_env = if next_f >= UNITY_SNAP { 1.0 } else { next_f };
            let next_s = rel_slow * self.rel_slow_env + (1.0 - rel_slow);
            self.rel_slow_env = if next_s >= UNITY_SNAP { 1.0 } else { next_s };
            let g_rel = fast_min(1.0, self.rel_fast_env * 0.65 + self.rel_slow_env * 0.35);
            let g_box1 = self.ramp_box1.process(g_rel);
            let applied_gain = fast_clamp(self.ramp_box2.process(g_box1), 0.0, 1.0);
            for ch in 0..channels {
                delayed[ch] *= applied_gain;
            }
            return (delayed, applied_gain);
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
        for ch in 0..channels {
            delayed[ch] *= applied_gain;
        }
        (delayed, applied_gain)
    }
}

/// Linked per-pair filter bank for Stages 10 & 11 (4-band split clippers + 4x TP detector).
struct FinalPairFilters {
    split_4band: Crossover4Band,
    bass_clip_lpf: StereoLr4Lowpass,
    bass_clip_lm_ap: StereoBiquad,
    bass_clip_hm_ap: StereoBiquad,
    bass_clip_h_ap: StereoBiquad,
    lm_dry_pre_delay: FixedStereoDelay,
    lm_err_fir: LinearPhaseFirLpf<LM_FIR_HALF, LM_FIR_N, LM_FIR_N2>,
    hm_dry_pre_delay: FixedStereoDelay,
    hm_err_fir: LinearPhaseFirLpf<HM_FIR_HALF, HM_FIR_N, HM_FIR_N2>,
    low_align_delay: FixedStereoDelay,
    clip_lm_2x: Oversampler2xClipper,
    lm_align_delay: FixedStereoDelay,
    clip_hm_4x: Oversampler4xClipper,
    clip_h_4x: Oversampler4xClipper,
    h_align_delay: FixedStereoDelay,
    post_clip_4x: Oversampler4xClipper,
    treble_trim_eq: StereoBiquad,
    tp_up1: HalfBandUp2x<HB1_PAIRS, HB1_N, HB1_N2>,
    tp_up2: HalfBandUp2x<HB2_PAIRS, HB2_N, HB2_N2>,
}

impl FinalPairFilters {
    fn new(fs: f64, hb1_pairs: [f64; HB1_PAIRS], hb2_pairs: [f64; HB2_PAIRS]) -> Self {
        let ap_480 = BiquadCoeffs::allpass_2nd(fs, 480.0, FRAC_1_SQRT_2);
        Self {
            split_4band: Crossover4Band::new(fs, 200.0, 900.0, 2800.0),
            bass_clip_lpf: StereoLr4Lowpass::new(fs, 480.0),
            bass_clip_lm_ap: StereoBiquad::new(ap_480),
            bass_clip_hm_ap: StereoBiquad::new(ap_480),
            bass_clip_h_ap: StereoBiquad::new(ap_480),
            lm_dry_pre_delay: FixedStereoDelay::new(OVERSAMPLER_2X_DELAY),
            lm_err_fir: LinearPhaseFirLpf::new(fs, 1050.0, 5.0),
            hm_dry_pre_delay: FixedStereoDelay::new(OVERSAMPLER_4X_DELAY),
            hm_err_fir: LinearPhaseFirLpf::new(fs, 3300.0, 5.0),
            low_align_delay: FixedStereoDelay::new(STAGE6_ALIGN_DELAY),
            clip_lm_2x: Oversampler2xClipper::new(),
            lm_align_delay: FixedStereoDelay::new(
                STAGE6_ALIGN_DELAY - (OVERSAMPLER_2X_DELAY + LM_FIR_HALF),
            ),
            clip_hm_4x: Oversampler4xClipper::new(),
            clip_h_4x: Oversampler4xClipper::new(),
            h_align_delay: FixedStereoDelay::new(HM_FIR_HALF),
            post_clip_4x: Oversampler4xClipper::new(),
            treble_trim_eq: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            tp_up1: HalfBandUp2x::new(hb1_pairs),
            tp_up2: HalfBandUp2x::new(hb2_pairs),
        }
    }

    fn reset(&mut self) {
        self.split_4band.reset();
        self.bass_clip_lpf.reset();
        self.bass_clip_lm_ap.reset();
        self.bass_clip_hm_ap.reset();
        self.bass_clip_h_ap.reset();
        self.lm_dry_pre_delay.reset();
        self.lm_err_fir.reset();
        self.hm_dry_pre_delay.reset();
        self.hm_err_fir.reset();
        self.low_align_delay.reset();
        self.clip_lm_2x.reset();
        self.lm_align_delay.reset();
        self.clip_hm_4x.reset();
        self.clip_h_4x.reset();
        self.h_align_delay.reset();
        self.post_clip_4x.reset();
        self.treble_trim_eq.reset();
        self.tp_up1.reset();
        self.tp_up2.reset();
    }

    fn flush_denormals(&mut self) {
        self.split_4band.flush_denormals();
        self.bass_clip_lpf.flush_denormals();
        self.bass_clip_lm_ap.flush_denormals();
        self.bass_clip_hm_ap.flush_denormals();
        self.bass_clip_h_ap.flush_denormals();
        self.treble_trim_eq.flush_denormals();
    }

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
}

/// Gain-linked multichannel Final Peak Stage (4-band split clippers + linked 4-band lookahead
/// limiters + phase-aligned LFE delay + linked 5 ms 4x True-Peak ceiling limiter).
struct SurroundFinalStage {
    channels: usize,
    num_pairs: usize,
    has_lfe: bool,
    pairs: Vec<FinalPairFilters>,

    // Shared 4-band double-smoothed max-bed RMS trackers for priority headroom budgeting
    env_c: f64,
    pwr_l1: f64,
    pwr_l2: f64,
    pwr_lm1: f64,
    pwr_lm2: f64,
    pwr_hm1: f64,
    pwr_hm2: f64,
    pwr_h1: f64,
    pwr_h2: f64,

    clip_was_enabled: bool,
    slew_fast_c: f64,
    smooth_drive_lin: f64,
    smooth_bass_clip: f64,
    smooth_gov_lm: f64,
    smooth_gov_hm: f64,
    smooth_gov_h: f64,
    last_treble_db: f64,

    // Linked multichannel 4-band 2.5 ms S-curve lookahead limiters
    band_lim_l: MultichannelLookaheadCore,
    band_lim_lm: MultichannelLookaheadCore,
    band_lim_hm: MultichannelLookaheadCore,
    band_lim_h: MultichannelLookaheadCore,

    // Exact phase-alignment delay for LFE (`STAGE6_ALIGN_DELAY + band_lim_l.delay_len + OVERSAMPLER_4X_DELAY`)
    lfe_pre_tp_delay: Box<[f64; MAX_LOOKAHEAD_SAMPLES]>,
    lfe_pre_tp_len: usize,
    lfe_pre_tp_idx: usize,

    // Linked 5 ms 4x True-Peak safety ceiling limiter across ALL channels (bed + LFE)
    final_lim: MultichannelLookaheadCore,
    final_meta_delay: Box<[[f64; 2]; MAX_LOOKAHEAD_SAMPLES]>,
    final_tp_idx: usize,

    tp_decay: f64,
    clip_smooth: f64,
    last_gr_lin: f64,
    last_true_peak_lin: f64,
    clip_samples_window: f64,
}

impl SurroundFinalStage {
    fn new(sample_rate: f64, channels: usize) -> Self {
        let fs = sample_rate.max(8000.0);
        let num_pairs = (channels + 1) / 2;
        let has_lfe = channels >= 6;
        let band_half_win =
            ((fs * 0.00125).round() as usize).clamp(6, (MAX_LOOKAHEAD_SAMPLES / 4) - 4);
        let final_half_win =
            ((fs * 0.0025).round() as usize).clamp(8, (MAX_LOOKAHEAD_SAMPLES / 2) - 4);

        let hb1_pairs = build_halfband_pairs::<HB1_PAIRS>(HB1_HALF, 6.2);
        let hb2_pairs = build_halfband_pairs::<HB2_PAIRS>(HB2_HALF, 6.0);
        let mut pairs = Vec::with_capacity(num_pairs);
        for _ in 0..num_pairs {
            pairs.push(FinalPairFilters::new(fs, hb1_pairs, hb2_pairs));
        }

        let band_lim_l = MultichannelLookaheadCore::new(band_half_win);
        let band_lim_lm = MultichannelLookaheadCore::new(band_half_win);
        let band_lim_hm = MultichannelLookaheadCore::new(band_half_win);
        let band_lim_h = MultichannelLookaheadCore::new(band_half_win);
        let final_lim = MultichannelLookaheadCore::new(final_half_win);
        let lfe_pre_tp_len = (STAGE6_ALIGN_DELAY + band_lim_l.delay_len + OVERSAMPLER_4X_DELAY)
            .min(MAX_LOOKAHEAD_SAMPLES - 1);

        let mut final_meta_delay = boxed_zero_stereo::<MAX_LOOKAHEAD_SAMPLES>();
        final_meta_delay.fill([0.0, 1.0e6]);

        Self {
            channels,
            num_pairs,
            has_lfe,
            pairs,
            env_c: (-1.0 / (fs * 0.075)).exp(),
            pwr_l1: 1e-6,
            pwr_l2: 1e-6,
            pwr_lm1: 1e-6,
            pwr_lm2: 1e-6,
            pwr_hm1: 1e-6,
            pwr_hm2: 1e-6,
            pwr_h1: 1e-6,
            pwr_h2: 1e-6,
            clip_was_enabled: false,
            slew_fast_c: (-1.0 / (fs * 0.005)).exp(),
            smooth_drive_lin: 1.0,
            smooth_bass_clip: 0.0,
            smooth_gov_lm: 1.0,
            smooth_gov_hm: 1.0,
            smooth_gov_h: 1.0,
            last_treble_db: 0.0,
            band_lim_l,
            band_lim_lm,
            band_lim_hm,
            band_lim_h,
            lfe_pre_tp_delay: boxed_zero_f64::<MAX_LOOKAHEAD_SAMPLES>(),
            lfe_pre_tp_len,
            lfe_pre_tp_idx: 0,
            final_lim,
            final_meta_delay,
            final_tp_idx: 0,
            tp_decay: (-1.0 / (fs * 0.5)).exp(),
            clip_smooth: (-1.0 / (fs * 0.25)).exp(),
            last_gr_lin: 1.0,
            last_true_peak_lin: 0.0,
            clip_samples_window: 0.0,
        }
    }

    fn latency_samples(&self) -> usize {
        STAGE6_ALIGN_DELAY
            + OVERSAMPLER_4X_DELAY
            + self.band_lim_l.delay_len
            + HB1_PAIRS
            + (HB2_PAIRS / 2)
            + self.final_lim.delay_len
    }

    fn update_treble_trim(&mut self, fs: f64, treble_db: f64) {
        let target = if treble_db.abs() < 0.01 { 0.0 } else { treble_db };
        if (target - self.last_treble_db).abs() > 0.015
            || (target == 0.0 && self.last_treble_db != 0.0)
        {
            self.last_treble_db = target;
            if target == 0.0 {
                for p in &mut self.pairs {
                    p.treble_trim_eq.set_coeffs(BiquadCoeffs::IDENTITY);
                    p.treble_trim_eq.reset();
                }
            } else {
                let coeffs = BiquadCoeffs::high_shelf(fs, 6500.0, 0.75, target);
                for p in &mut self.pairs {
                    p.treble_trim_eq.set_coeffs(coeffs);
                }
            }
        }
    }

    fn snap_controls(&mut self, ctrl: &FinalStageControls) {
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
            for p in &mut self.pairs {
                p.replay_split_clippers();
            }
        }
        self.clip_was_enabled = ctrl.clip_enabled;
    }

    fn reset(&mut self) {
        for p in &mut self.pairs {
            p.reset();
        }
        self.pwr_l1 = 1e-6;
        self.pwr_l2 = 1e-6;
        self.pwr_lm1 = 1e-6;
        self.pwr_lm2 = 1e-6;
        self.pwr_hm1 = 1e-6;
        self.pwr_hm2 = 1e-6;
        self.pwr_h1 = 1e-6;
        self.pwr_h2 = 1e-6;
        self.clip_was_enabled = false;
        self.smooth_gov_lm = 1.0;
        self.smooth_gov_hm = 1.0;
        self.smooth_gov_h = 1.0;
        self.band_lim_l.reset();
        self.band_lim_lm.reset();
        self.band_lim_hm.reset();
        self.band_lim_h.reset();
        self.lfe_pre_tp_delay.fill(0.0);
        self.lfe_pre_tp_idx = 0;
        self.final_lim.reset();
        self.final_meta_delay.fill([0.0, 1.0e6]);
        self.final_tp_idx = 0;
        self.last_gr_lin = 1.0;
        self.last_true_peak_lin = 0.0;
        self.clip_samples_window = 0.0;
    }

    fn flush_denormals(&mut self) {
        for p in &mut self.pairs {
            p.flush_denormals();
        }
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

    fn process(
        &mut self,
        in_ch: &[f64; MAX_SURROUND_CH],
        ctrl: &FinalStageControls,
    ) -> [f64; MAX_SURROUND_CH] {
        let sc = self.slew_fast_c;
        let one_m_sc = 1.0 - sc;
        self.smooth_drive_lin = sc * self.smooth_drive_lin + one_m_sc * ctrl.drive_lin;
        self.smooth_bass_clip = sc * self.smooth_bass_clip + one_m_sc * ctrl.bass_clip_norm;

        let mut driven = [0.0_f64; MAX_SURROUND_CH];
        for ch in 0..self.channels {
            driven[ch] = in_ch[ch] * self.smooth_drive_lin;
        }

        // Preserve clean LFE ahead of the 4-band bed split (0.0 injected into LFE lane of pair 1)
        let lfe_in = if self.has_lfe {
            let v = driven[3];
            driven[3] = 0.0;
            v
        } else {
            0.0
        };

        // 2. Phase-coherent 4-band split across all bed channel pairs
        let mut bl = [0.0_f64; MAX_SURROUND_CH];
        let mut blm = [0.0_f64; MAX_SURROUND_CH];
        let mut bhm = [0.0_f64; MAX_SURROUND_CH];
        let mut bh = [0.0_f64; MAX_SURROUND_CH];

        let mut pl = 0.0_f64;
        let mut plm = 0.0_f64;
        let mut phm = 0.0_f64;
        let mut ph = 0.0_f64;

        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let d0 = driven[c0];
            let d1 = if c1 < self.channels { driven[c1] } else { 0.0 };
            let [(l0, l1), (lm0, lm1), (hm0, hm1), (h0, h1)] =
                self.pairs[p_idx].split_4band.split(d0, d1);
            bl[c0] = l0;
            blm[c0] = lm0;
            bhm[c0] = hm0;
            bh[c0] = h0;
            pl = fast_max(pl, l0 * l0);
            plm = fast_max(plm, lm0 * lm0);
            phm = fast_max(phm, hm0 * hm0);
            ph = fast_max(ph, h0 * h0);
            if c1 < self.channels && !(self.has_lfe && c1 == 3) {
                bl[c1] = l1;
                blm[c1] = lm1;
                bhm[c1] = hm1;
                bh[c1] = h1;
                pl = fast_max(pl, l1 * l1);
                plm = fast_max(plm, lm1 * lm1);
                phm = fast_max(phm, hm1 * hm1);
                ph = fast_max(ph, h1 * h1);
            }
        }

        // 3. Shared double-smoothed max-bed RMS per band
        let c = self.env_c;
        let one_m_c = 1.0 - c;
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
            let r_l = pwr[0].sqrt();
            let r_lm = pwr[1].sqrt();
            let r_hm = pwr[2].sqrt();
            let r_h = pwr[3].sqrt();
            let pk_l = r_l * std::f64::consts::SQRT_2;
            let pk_lm = r_lm * std::f64::consts::SQRT_2;
            let pk_hm = r_hm * std::f64::consts::SQRT_2;
            let pk_h = r_h * std::f64::consts::SQRT_2;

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

            let cap_h = ctrl.cap_h;
            let ramp_h = fast_clamp((pk_h - active_thresh_half) * inv_active_thresh, 0.0, 1.0);
            let res_h = fast_min(pk_h * ramp_h, cap_h);
            let prio_h = fast_clamp(
                fast_max(cap_h, eff_sparse - (pk_l + pk_lm + pk_hm)),
                idle_floor,
                eff_sparse,
            );

            let rem1 = fast_max(eff_sparse - res_h, idle_floor);
            let cap_hm = fast_max(rem1 * 0.62, idle_floor);
            let ramp_hm = fast_clamp((pk_hm - active_thresh_half) * inv_active_thresh, 0.0, 1.0);
            let res_hm = fast_min(pk_hm * ramp_hm, cap_hm);
            let prio_hm = fast_clamp(fast_max(cap_hm, rem1 - (pk_l + pk_lm)), idle_floor, rem1);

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

        if ctrl.clip_enabled && !self.clip_was_enabled {
            for p in &mut self.pairs {
                p.replay_split_clippers();
            }
        }
        self.clip_was_enabled = ctrl.clip_enabled;

        // Shared sustained-RMS IMD governors (identical scalar across all bed channels!)
        let gov_ratio = ctrl.gov_ratio;
        let raw_gov_lm = if ctrl.clip_enabled {
            let cap = budget_lm * gov_ratio;
            let g = if r_lm > cap { cap / r_lm } else { 1.0 };
            1.0 - ctrl.clip_balance * (1.0 - g)
        } else {
            1.0
        };
        let raw_gov_hm = if ctrl.clip_enabled {
            let cap = budget_hm * gov_ratio;
            let g = if r_hm > cap { cap / r_hm } else { 1.0 };
            1.0 - ctrl.clip_balance * (1.0 - g)
        } else {
            1.0
        };
        let raw_gov_h = if ctrl.clip_enabled {
            let cap = budget_h * gov_ratio;
            let g = if r_h > cap { cap / r_h } else { 1.0 };
            1.0 - ctrl.clip_balance * (1.0 - g)
        } else {
            1.0
        };
        self.smooth_gov_lm = sc * self.smooth_gov_lm + one_m_sc * raw_gov_lm;
        self.smooth_gov_hm = sc * self.smooth_gov_hm + one_m_sc * raw_gov_hm;
        self.smooth_gov_h = sc * self.smooth_gov_h + one_m_sc * raw_gov_h;

        let b_ceil = fast_max(budget_l * (1.06 - 0.12 * bc_mix), 1e-4);
        let b_knee = b_ceil * ctrl.bass_clip_knee_ratio;
        let b_inv_hr = 1.0 / fast_max(b_ceil - b_knee, 1e-6);
        let lm_ceil = fast_max(budget_lm * ctrl.clip_offset_lin, 1e-4);
        let lm_knee = lm_ceil * ctrl.clip_knee_ratio;
        let hm_ceil = fast_max(budget_hm * ctrl.upper_clip_scale, 1e-4);
        let hm_knee = hm_ceil * ctrl.clip_knee_ratio;
        let (h_ceil, h_knee) = if ctrl.clip_enabled {
            let hc = fast_max(budget_h * ctrl.upper_clip_scale, 1e-4);
            (hc, hc * ctrl.clip_knee_ratio)
        } else {
            (1.0e6, 1.0e6)
        };

        // 5 & 6. Per-pair harmonic-filtered bass clipper + exact 70-sample split-band clippers
        let mut clipped_any = false;
        let mut s6_l = [0.0_f64; MAX_SURROUND_CH];
        let mut s6_lm = [0.0_f64; MAX_SURROUND_CH];
        let mut s6_hm = [0.0_f64; MAX_SURROUND_CH];
        let mut s6_h = [0.0_f64; MAX_SURROUND_CH];

        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let p = &mut self.pairs[p_idx];

            let mut l0 = bl[c0];
            let mut l1 = bl[c1];
            if bc_mix > 1e-4 && fast_max(l0.abs(), l1.abs()) > b_knee {
                let (cl0, k0) = soft_clip_sample(l0, b_ceil, b_knee, b_inv_hr);
                let (cl1, k1) = soft_clip_sample(l1, b_ceil, b_knee, b_inv_hr);
                if k0 || k1 {
                    clipped_any = true;
                }
                let one_m = 1.0 - bc_mix;
                l0 = l0 * one_m + cl0 * bc_mix;
                l1 = l1 * one_m + cl1 * bc_mix;
            }
            let (fl0, fl1) = p.bass_clip_lpf.process(l0, l1);
            let (flm0, flm1) = p.bass_clip_lm_ap.process(blm[c0], blm[c1]);
            let (fhm0, fhm1) = p.bass_clip_hm_ap.process(bhm[c0], bhm[c1]);
            let (fh0, fh1) = p.bass_clip_h_ap.process(bh[c0], bh[c1]);

            let (al0, al1) = p.low_align_delay.process(fl0, fl1);
            s6_l[c0] = al0;
            if c1 < self.channels {
                s6_l[c1] = al1;
            }

            let lm_in0 = flm0 * self.smooth_gov_lm;
            let lm_in1 = flm1 * self.smooth_gov_lm;
            let ((dry15_0, dry15_1), (dry54_0, dry54_1)) = p
                .lm_dry_pre_delay
                .process_dual_tap(lm_in0, lm_in1, OVERSAMPLER_2X_DELAY + LM_FIR_HALF);
            let (err_lm0, err_lm1, clm_clip) = if ctrl.clip_enabled {
                let (r0, r1, cl) = p
                    .clip_lm_2x
                    .process_clip_lazy(lm_in0, lm_in1, lm_ceil, lm_knee, true);
                (r0 - dry15_0, r1 - dry15_1, cl)
            } else {
                (0.0, 0.0, false)
            };
            let (fe_lm0, fe_lm1) = p.lm_err_fir.process(err_lm0, err_lm1);
            let (clm0, clm1) = p.lm_align_delay.process(dry54_0 + fe_lm0, dry54_1 + fe_lm1);
            s6_lm[c0] = clm0;
            if c1 < self.channels {
                s6_lm[c1] = clm1;
            }

            let hm_in0 = fhm0 * self.smooth_gov_hm;
            let hm_in1 = fhm1 * self.smooth_gov_hm;
            let ((dry55_0, dry55_1), (dry70_0, dry70_1)) = p
                .hm_dry_pre_delay
                .process_dual_tap(hm_in0, hm_in1, OVERSAMPLER_4X_DELAY + HM_FIR_HALF);
            let (err_hm0, err_hm1, chm_clip) = if ctrl.clip_enabled {
                let (r0, r1, cl) = p
                    .clip_hm_4x
                    .process_clip_lazy(hm_in0, hm_in1, hm_ceil, hm_knee, true);
                (r0 - dry55_0, r1 - dry55_1, cl)
            } else {
                (0.0, 0.0, false)
            };
            let (fe_hm0, fe_hm1) = p.hm_err_fir.process(err_hm0, err_hm1);
            s6_hm[c0] = dry70_0 + fe_hm0;
            if c1 < self.channels {
                s6_hm[c1] = dry70_1 + fe_hm1;
            }

            let (ch55_0, ch55_1, ch_clip) = p.clip_h_4x.process_clip_lazy(
                fh0 * self.smooth_gov_h,
                fh1 * self.smooth_gov_h,
                h_ceil,
                h_knee,
                ctrl.clip_enabled,
            );
            let (ch0, ch1) = p.h_align_delay.process(ch55_0, ch55_1);
            s6_h[c0] = ch0;
            if c1 < self.channels {
                s6_h[c1] = ch1;
            }
            if clm_clip || chm_clip || ch_clip {
                clipped_any = true;
            }
        }

        // 7. Linked Multichannel 4-Band S-Curve Lookahead Peak Limiters
        let (ol, gr_l) = if !ctrl.limiter_enabled && self.band_lim_l.is_unity() {
            self.band_lim_l.process_delay_only(&s6_l)
        } else {
            let ceil = if ctrl.limiter_enabled { budget_l } else { 1.0e6 };
            self.band_lim_l
                .process_band(&s6_l, self.channels, ceil, ctrl.rel_l_fast, ctrl.rel_l_slow)
        };
        let (olm, gr_lm) = if !ctrl.limiter_enabled && self.band_lim_lm.is_unity() {
            self.band_lim_lm.process_delay_only(&s6_lm)
        } else {
            let ceil = if ctrl.limiter_enabled { budget_lm } else { 1.0e6 };
            self.band_lim_lm.process_band(
                &s6_lm,
                self.channels,
                ceil,
                ctrl.rel_lm_fast,
                ctrl.rel_lm_slow,
            )
        };
        let (ohm, gr_hm) = if !ctrl.limiter_enabled && self.band_lim_hm.is_unity() {
            self.band_lim_hm.process_delay_only(&s6_hm)
        } else {
            let ceil = if ctrl.limiter_enabled { budget_hm } else { 1.0e6 };
            self.band_lim_hm.process_band(
                &s6_hm,
                self.channels,
                ceil,
                ctrl.rel_hm_fast,
                ctrl.rel_hm_slow,
            )
        };
        let (oh, gr_h) = if !ctrl.limiter_enabled && self.band_lim_h.is_unity() {
            self.band_lim_h.process_delay_only(&s6_h)
        } else {
            let ceil = if ctrl.limiter_enabled { budget_h } else { 1.0e6 };
            self.band_lim_h
                .process_band(&s6_h, self.channels, ceil, ctrl.rel_h_fast, ctrl.rel_h_slow)
        };

        // 8. Re-sum bands -> Broadband 4x Safety Clipper -> Post-clipper Treble Trim
        let safe_ceiling = ctrl.safe_ceiling;
        let post_clip_active = ctrl.clip_enabled && spread > 0.02;
        let (post_ceil, post_knee) = if post_clip_active {
            let x = 1.0 - spread * ctrl.clip_balance;
            let pc = safe_ceiling * (1.0 + x * x.sqrt() * 0.70);
            (pc, pc * ctrl.clip_knee_ratio)
        } else {
            (1.0e6, 1.0e6)
        };

        let mut pre_tp = [0.0_f64; MAX_SURROUND_CH];
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let raw0 = ol[c0] + olm[c0] + ohm[c0] + oh[c0];
            let raw1 = if c1 < self.channels && !(self.has_lfe && c1 == 3) {
                ol[c1] + olm[c1] + ohm[c1] + oh[c1]
            } else {
                0.0
            };
            let p = &mut self.pairs[p_idx];
            let (mut s0, mut s1, pc) =
                p.post_clip_4x
                    .process_clip_lazy(raw0, raw1, post_ceil, post_knee, post_clip_active);
            if pc {
                clipped_any = true;
            }
            if self.last_treble_db != 0.0 {
                (s0, s1) = p.treble_trim_eq.process(s0, s1);
            }
            pre_tp[c0] = s0;
            if c1 < self.channels && !(self.has_lfe && c1 == 3) {
                pre_tp[c1] = s1;
            }
        }

        // Exact phase-aligned LFE injection right before the 4x True-Peak Detector & Final Limiter!
        if self.has_lfe {
            let lfe_shaped = if bc_mix > 1e-4 && ctrl.limiter_enabled {
                let lfe_ceil = fast_max(safe_ceiling * (1.04 - 0.08 * bc_mix), 1e-4);
                let lfe_knee = lfe_ceil * ctrl.bass_clip_knee_ratio;
                if lfe_in.abs() > lfe_knee {
                    let inv_hr = 1.0 / fast_max(lfe_ceil - lfe_knee, 1e-6);
                    let (cl, c_hit) = soft_clip_sample(lfe_in, lfe_ceil, lfe_knee, inv_hr);
                    if c_hit {
                        clipped_any = true;
                    }
                    lfe_in * (1.0 - bc_mix) + cl * bc_mix
                } else {
                    lfe_in
                }
            } else {
                lfe_in
            };
            let idx = self.lfe_pre_tp_idx;
            let delayed_lfe = self.lfe_pre_tp_delay[idx];
            self.lfe_pre_tp_delay[idx] = lfe_shaped;
            self.lfe_pre_tp_idx = if idx + 1 == self.lfe_pre_tp_len {
                0
            } else {
                idx + 1
            };
            pre_tp[3] = delayed_lfe;
        }

        // 9. Final 4x Half-Band True-Peak Detector across ALL channels (bed + LFE) + 5 ms Linked Ceiling Limiter
        let mut aligned = [0.0_f64; MAX_SURROUND_CH];
        let mut inst_tp = 0.0_f64;
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let in0 = pre_tp[c0];
            let in1 = if c1 < self.channels { pre_tp[c1] } else { 0.0 };
            let (a0, a1, tp_p) = self.pairs[p_idx].detect_true_peak_4x(in0, in1);
            aligned[c0] = a0;
            if c1 < self.channels {
                aligned[c1] = a1;
            }
            inst_tp = fast_max(inst_tp, tp_p);
        }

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

        let (mut out_ch, final_gr) = if final_bypass {
            self.final_lim.process_delay_only(&aligned)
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
                &aligned,
                self.channels,
                inst_tp,
                final_lim_ceil,
                rel_final_fast,
                rel_final_slow,
            )
        };

        let mut max_out_abs = 0.0_f64;
        if delayed_hard_ceil < 1.0e5 {
            for ch in 0..self.channels {
                let v = fast_clamp(out_ch[ch], -delayed_hard_ceil, delayed_hard_ceil);
                out_ch[ch] = v;
                max_out_abs = fast_max(max_out_abs, v.abs());
            }
        } else {
            for ch in 0..self.channels {
                max_out_abs = fast_max(max_out_abs, out_ch[ch].abs());
            }
        }

        let post_tp = fast_max(delayed_tp * final_gr, max_out_abs);
        self.last_true_peak_lin = fast_max(self.last_true_peak_lin * self.tp_decay, post_tp);
        self.clip_samples_window = self.clip_smooth * self.clip_samples_window
            + (1.0 - self.clip_smooth) * if clipped_any { 100.0 } else { 0.0 };
        let gov_min = fast_min(
            fast_min(self.smooth_gov_lm, self.smooth_gov_hm),
            self.smooth_gov_h,
        );
        let band_gr_min = fast_min(fast_min(gr_l, gr_lm), fast_min(gr_hm, gr_h));
        self.last_gr_lin = fast_min(fast_min(final_gr, band_gr_min), gov_min);

        out_ch
    }
}

/// Per-pair front-end & multiband filter bank (Stages 1..9 + BS.1770 K-weighting).
struct FrontPairFilters {
    subsonic_hpf: StereoButterworthHp2,
    phase_rotator: PhaseRotator,
    tr_split: Crossover3Band,
    agc_split: StereoLr4Split,
    agc_sc_filter: SidechainWeightFilter,
    eq_deep_bass: StereoBiquad,
    eq_mid_bass: StereoBiquad,
    eq_presence: StereoBiquad,
    eq_highs: StereoBiquad,
    impact_hpf: StereoBiquad,
    impact_lpf: StereoBiquad,
    punch_hpf: StereoBiquad,
    punch_lpf: StereoBiquad,
    warmth_in_lpf: StereoBiquad,
    warmth_out_hpf: StereoBiquad,
    warmth_out_lpf: StereoLr4Lowpass,
    wb1_sc_filter: SidechainWeightFilter,
    crossover: Crossover7Band,
    glue_sc_filter: SidechainWeightFilter,
    in_k_shelf: StereoBiquad,
    in_k_hpf: StereoRlbHighpass,
    pre_k_shelf: StereoBiquad,
    pre_k_hpf: StereoRlbHighpass,
    out_k_shelf: StereoBiquad,
    out_k_hpf: StereoRlbHighpass,
}

impl FrontPairFilters {
    fn new(fs: f64, sc_hpf_hz: f64, xo_hz: [f64; 6]) -> Self {
        let mut xo = Crossover7Band::new(fs);
        xo.set_freqs(fs, xo_hz);
        Self {
            subsonic_hpf: StereoButterworthHp2::new(fs, 25.0),
            phase_rotator: PhaseRotator::new(fs),
            tr_split: Crossover3Band::new(fs, 160.0, 2500.0),
            agc_split: StereoLr4Split::new(fs, 180.0),
            agc_sc_filter: SidechainWeightFilter::new(fs, sc_hpf_hz, 3200.0, -3.5),
            eq_deep_bass: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_mid_bass: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_presence: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_highs: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            impact_hpf: StereoBiquad::new(BiquadCoeffs::butterworth_hp(fs, 36.0)),
            impact_lpf: StereoBiquad::new(BiquadCoeffs::butterworth_lp(fs, 105.0)),
            punch_hpf: StereoBiquad::new(BiquadCoeffs::butterworth_hp(fs, 75.0)),
            punch_lpf: StereoBiquad::new(BiquadCoeffs::butterworth_lp(fs, 185.0)),
            warmth_in_lpf: StereoBiquad::new(BiquadCoeffs::butterworth_lp(fs, 95.0)),
            warmth_out_hpf: StereoBiquad::new(BiquadCoeffs::butterworth_hp(fs, 95.0)),
            warmth_out_lpf: StereoLr4Lowpass::new(fs, 250.0),
            wb1_sc_filter: SidechainWeightFilter::new(fs, 220.0, 5000.0, -3.0),
            crossover: xo,
            glue_sc_filter: SidechainWeightFilter::new(fs, 220.0, 5500.0, -3.0),
            in_k_shelf: StereoBiquad::new(BiquadCoeffs::bs1770_high_shelf(fs)),
            in_k_hpf: StereoRlbHighpass::new(fs),
            pre_k_shelf: StereoBiquad::new(BiquadCoeffs::bs1770_high_shelf(fs)),
            pre_k_hpf: StereoRlbHighpass::new(fs),
            out_k_shelf: StereoBiquad::new(BiquadCoeffs::bs1770_high_shelf(fs)),
            out_k_hpf: StereoRlbHighpass::new(fs),
        }
    }

    fn reset(&mut self) {
        self.subsonic_hpf.reset();
        self.phase_rotator.reset();
        self.tr_split.reset();
        self.agc_split.reset();
        self.agc_sc_filter.reset();
        self.eq_deep_bass.reset();
        self.eq_mid_bass.reset();
        self.eq_presence.reset();
        self.eq_highs.reset();
        self.impact_hpf.reset();
        self.impact_lpf.reset();
        self.punch_hpf.reset();
        self.punch_lpf.reset();
        self.warmth_in_lpf.reset();
        self.warmth_out_hpf.reset();
        self.warmth_out_lpf.reset();
        self.wb1_sc_filter.reset();
        self.crossover.reset();
        self.glue_sc_filter.reset();
        self.in_k_shelf.reset();
        self.in_k_hpf.reset();
        self.pre_k_shelf.reset();
        self.pre_k_hpf.reset();
        self.out_k_shelf.reset();
        self.out_k_hpf.reset();
    }

    fn flush_denormals(&mut self) {
        self.subsonic_hpf.flush_denormals();
        self.phase_rotator.flush_denormals();
        self.tr_split.flush_denormals();
        self.agc_split.flush_denormals();
        self.agc_sc_filter.flush_denormals();
        self.eq_deep_bass.flush_denormals();
        self.eq_mid_bass.flush_denormals();
        self.eq_presence.flush_denormals();
        self.eq_highs.flush_denormals();
        self.impact_hpf.flush_denormals();
        self.impact_lpf.flush_denormals();
        self.punch_hpf.flush_denormals();
        self.punch_lpf.flush_denormals();
        self.warmth_in_lpf.flush_denormals();
        self.warmth_out_hpf.flush_denormals();
        self.warmth_out_lpf.flush_denormals();
        self.wb1_sc_filter.flush_denormals();
        self.crossover.flush_denormals();
        self.glue_sc_filter.flush_denormals();
        self.in_k_shelf.flush_denormals();
        self.in_k_hpf.flush_denormals();
        self.pre_k_shelf.flush_denormals();
        self.pre_k_hpf.flush_denormals();
        self.out_k_shelf.flush_denormals();
        self.out_k_hpf.flush_denormals();
    }
}

/// Complete stateful 11-stage 7-band full gain-linked multichannel surround processor (`3..=8ch`).
pub struct SurroundProcessor {
    sample_rate: f64,
    channels: usize,
    num_pairs: usize,
    has_lfe: bool,
    is_bed: [bool; MAX_SURROUND_CH],
    inv_n_bed: f64,
    bs1770_w: [f64; MAX_SURROUND_CH],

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
    dry_delay: Box<[[f64; MAX_SURROUND_CH]]>,
    dry_delay_idx: usize,
    block_counter: u32,

    pairs: Vec<FrontPairFilters>,
    eq_is_identity: [bool; 4],
    eq_skip_mask: u8,
    warmth_was_active: bool,

    // Shared linked Stage 4 Transient Restorer
    tr_bands: [TransientBandState; 3],
    tr_peak_boost_db: f64,
    tr_meter_decay: f64,

    // Shared linked Stage 5 Two-Band AGC + Falling-Program Detector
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

    // Shared linked Stage 6 Bass Impact & Punch envelopes
    impact_fast_sq: f64,
    impact_slow_sq: f64,
    impact_env: f64,
    impact_fast_alpha: f64,
    impact_slow_alpha: f64,
    impact_att_alpha: f64,
    impact_rel_alpha: f64,
    punch_fast_sq: f64,
    punch_slow_sq: f64,
    punch_env: f64,
    punch_fast_alpha: f64,
    punch_slow_alpha: f64,
    punch_att_alpha: f64,
    punch_rel_alpha: f64,

    // Shared linked Stage 7 WB1 Glue
    wb1_rms_sq: f64,
    wb1_rms_alpha: f64,
    wb1_gain_db: f64,
    wb1_gain_lin: f64,

    // Shared linked Stage 8 7-Band Multiband Dynamics
    bands: [BandState; NUM_BANDS],
    band0_comp_only_lin: f64,

    // Shared linked Stage 9 WB2 Glue
    glue_rms_sq: f64,
    glue_rms_alpha: f64,
    glue_gain_db: f64,
    glue_gain_lin: f64,

    // Linked Stages 10 & 11 Final Stage
    final_stage: SurroundFinalStage,

    // Telemetry & BS.1770-4 Multichannel Loudness + Target Lock / Auto-Gain
    meter_in_rms_sq: f64,
    meter_out_rms_sq: f64,
    meter_in_peak_l: f64,
    meter_in_peak_r: f64,
    meter_out_peak_l: f64,
    meter_out_peak_r: f64,
    meter_peak_decay: f64,
    meter_alpha: f64,
    in_r128: Box<EbuR128Meter>,
    out_r128: Box<EbuR128Meter>,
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

    raw_target_params: DspParams,
    target_params: DspParams,
    eff_target_params: DspParams,
    smooth_params: DspParams,
    last_eq_sig: [f64; 5],
    last_sc_hpf_hz: f64,
    last_crossover_hz: [f64; 6],
}

impl SurroundProcessor {
    pub fn new(sample_rate: u32, channels: usize, params: DspParams) -> Self {
        let fs = (sample_rate.clamp(8000, 192_000)) as f64;
        let channels = channels.clamp(3, MAX_SURROUND_CH);
        let num_pairs = (channels + 1) / 2;
        let has_lfe = channels >= 6;
        let mut is_bed = [false; MAX_SURROUND_CH];
        let mut n_bed = 0usize;
        for ch in 0..channels {
            if !is_lfe_channel(channels, ch) {
                is_bed[ch] = true;
                n_bed += 1;
            }
        }
        let inv_n_bed = 1.0 / (n_bed.max(1) as f64);
        let bs1770_w = bs1770_channel_weights(channels);

        let sanitized = params.sanitized();
        let eff_init = effective_section_targets(sanitized);
        let derived = DerivedControls::compute(fs, &eff_init);

        let mut final_stage = SurroundFinalStage::new(fs, channels);
        final_stage.snap_controls(&derived.final_ctrl);
        final_stage.update_treble_trim(fs, eff_init.final_treble_db as f64);
        let total_lat = final_stage.latency_samples().max(1);

        let xo_f64 = eff_init.crossover_freqs_hz.map(|x| x as f64);
        let mut pairs = Vec::with_capacity(num_pairs);
        for _ in 0..num_pairs {
            pairs.push(FrontPairFilters::new(
                fs,
                eff_init.agc_sidechain_hpf_hz as f64,
                xo_f64,
            ));
        }

        let ctrl_fs = fs / (CTRL_DECIM as f64);
        let bands = [
            BandState::new(fs, 0),
            BandState::new(fs, 1),
            BandState::new(fs, 2),
            BandState::new(fs, 3),
            BandState::new(fs, 4),
            BandState::new(fs, 5),
            BandState::new(fs, 6),
        ];
        let tr_bands = [
            TransientBandState::new(fs, 0.0045, 0.085, 0.055),
            TransientBandState::new(fs, 0.0030, 0.070, 0.045),
            TransientBandState::new(fs, 0.0022, 0.055, 0.035),
        ];

        let block_slew_a = one_pole_coeff(fs / 64.0, 0.025) as f32;
        let block_slew_b = 1.0_f32 - block_slew_a;
        let mut proc = Self {
            sample_rate: fs,
            channels,
            num_pairs,
            has_lfe,
            is_bed,
            inv_n_bed,
            bs1770_w,
            derived,
            bypass_mix: if sanitized.enabled != 0 { 1.0 } else { 0.0 },
            phase_rot_mix: if sanitized.phase_rotator_enabled != 0 {
                1.0
            } else {
                0.0
            },
            param_slew_alpha: 1.0 - one_pole_coeff(fs, 0.025),
            block_slew_a,
            block_slew_b,
            audio_gain_slew_alpha: 1.0 - one_pole_coeff(fs, 0.012),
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
            dry_delay: vec![[0.0_f64; MAX_SURROUND_CH]; total_lat].into_boxed_slice(),
            dry_delay_idx: 0,
            block_counter: 0,
            pairs,
            eq_is_identity: [true; 4],
            eq_skip_mask: 0x0F,
            warmth_was_active: false,
            tr_bands,
            tr_peak_boost_db: 0.0,
            tr_meter_decay: one_pole_coeff(ctrl_fs, 0.600),
            agc_rms_sq: 1e-4,
            agc_rms_alpha: 1.0 - one_pole_coeff(fs, 0.045),
            agc_fast_sq: 1e-4,
            agc_fast_alpha: 1.0 - one_pole_coeff(fs, 0.008),
            agc_mom_sq: 1e-12,
            agc_mom_alpha: 1.0 - one_pole_coeff(fs, 0.400),
            agc_slow3s_sq: 1e-12,
            agc_slow3s_alpha: 1.0 - one_pole_coeff(fs, 3.000),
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
            impact_fast_sq: 1e-7,
            impact_slow_sq: 1e-7,
            impact_env: 0.0,
            impact_fast_alpha: 1.0 - one_pole_coeff(fs, 0.004),
            impact_slow_alpha: 1.0 - one_pole_coeff(fs, 0.115),
            impact_att_alpha: 1.0 - one_pole_coeff(fs, 0.003),
            impact_rel_alpha: 1.0 - one_pole_coeff(fs, 0.055),
            punch_fast_sq: 1e-7,
            punch_slow_sq: 1e-7,
            punch_env: 0.0,
            punch_fast_alpha: 1.0 - one_pole_coeff(fs, 0.0025),
            punch_slow_alpha: 1.0 - one_pole_coeff(fs, 0.085),
            punch_att_alpha: 1.0 - one_pole_coeff(fs, 0.002),
            punch_rel_alpha: 1.0 - one_pole_coeff(fs, 0.042),
            wb1_rms_sq: 1e-4,
            wb1_rms_alpha: 1.0 - one_pole_coeff(fs, 0.085),
            wb1_gain_db: 0.0,
            wb1_gain_lin: 1.0,
            bands,
            band0_comp_only_lin: 1.0,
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
            in_r128: Box::new(EbuR128Meter::new(fs)),
            out_r128: Box::new(EbuR128Meter::new(fs)),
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
            out_auto_int_k: (CTRL_DECIM as f64 / fs) / 0.65,
            out_auto_max_step_db: (CTRL_DECIM as f64 / fs) * 8.0,
            out_auto_slew_off: one_pole_coeff(ctrl_fs, 0.060),
            target_lock_gain_db: 0.0,
            target_lock_pre_target_lin: 1.0,
            target_lock_post_target_lin: 1.0,
            target_lock_pre_lin: 1.0,
            target_lock_post_lin: 1.0,
            target_lock_int_k: (CTRL_DECIM as f64 / fs) / 4.0,
            target_lock_max_step_db: (CTRL_DECIM as f64 / fs) * 3.0,
            corr_ll: 1e-9,
            corr_rr: 1e-9,
            corr_lr: 0.0,
            corr_alpha: 1.0 - one_pole_coeff(fs, 0.20),
            raw_target_params: params,
            target_params: sanitized,
            eff_target_params: eff_init,
            smooth_params: eff_init,
            last_eq_sig: [f64::NAN; 5],
            last_sc_hpf_hz: eff_init.agc_sidechain_hpf_hz as f64,
            last_crossover_hz: xo_f64,
        };
        proc.refresh_tone_eq(
            eff_init.deep_bass_db as f64,
            eff_init.mid_bass_db as f64,
            eff_init.bass_shape_pct as f64,
            eff_init.presence_db as f64,
            eff_init.highs_db as f64,
        );
        for b in 0..NUM_BANDS {
            proc.bands[b].audition_gain = proc.derived.band_audition_target[b];
        }
        proc
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn latency_samples(&self) -> usize {
        self.final_stage.latency_samples()
    }

    pub fn update_params(&mut self, params: DspParams) {
        if params_bitwise_eq(&params, &self.raw_target_params) {
            return;
        }
        self.raw_target_params = params;
        let sanitized = params.sanitized();
        let eff = effective_section_targets(sanitized);
        if !params_bitwise_eq(&eff, &self.eff_target_params)
            || !params_bitwise_eq(&sanitized, &self.target_params)
        {
            self.target_params = sanitized;
            self.eff_target_params = eff;
            self.params_settled = false;
            self.gains_settled = false;
        }
    }

    pub fn reset_loudness_meters(&mut self) {
        self.in_r128.reset_integrated();
        self.out_r128.reset_integrated();
    }

    pub fn reset(&mut self) {
        self.reset_with_params(self.target_params);
    }

    pub fn reset_with_params(&mut self, params: DspParams) {
        let sanitized = params.sanitized();
        let eff = effective_section_targets(sanitized);
        self.raw_target_params = params;
        self.target_params = sanitized;
        self.eff_target_params = eff;
        self.smooth_params = eff;
        self.params_settled = true;
        self.gains_settled = true;
        self.derived = DerivedControls::compute(self.sample_rate, &eff);
        self.bypass_mix = if sanitized.enabled != 0 { 1.0 } else { 0.0 };
        self.phase_rot_mix = if sanitized.phase_rotator_enabled != 0 {
            1.0
        } else {
            0.0
        };
        self.smooth_in_gain_lin = self.derived.in_gain_lin;
        self.smooth_out_gain_pre_lin = self.derived.out_gain_pre_lin;
        self.smooth_out_gain_post_lin = self.derived.out_gain_post_lin;
        self.smooth_makeup_lin = self.derived.makeup_lin;
        self.smooth_band_post_trim_lin = self.derived.band_post_trim_lin;
        self.cached_pre_boost = self.derived.out_gain_pre_lin;
        self.cached_total_out_lin = self.derived.out_gain_post_lin;
        self.dry_delay.fill([0.0; MAX_SURROUND_CH]);
        self.dry_delay_idx = 0;
        self.block_counter = 0;

        for p in &mut self.pairs {
            p.reset();
        }
        self.warmth_was_active = false;
        for tb in &mut self.tr_bands {
            tb.reset();
        }
        self.tr_peak_boost_db = 0.0;
        self.agc_rms_sq = 1e-6;
        self.agc_fast_sq = 1e-6;
        self.agc_mom_sq = 1e-6;
        self.agc_slow3s_sq = 1e-6;
        self.last_agc_mom_db = -60.0;
        self.agc_slope_prev_db = -120.0;
        self.agc_slope_db_s = 0.0;
        self.agc_slope_tick = 0;
        self.agc_slope_neg_count = 0;
        self.falling_program_active = false;
        self.falling_hold_ticks = 0;
        self.agc_bass_rms_sq = 1e-6;
        self.agc_gain_db = 0.0;
        self.agc_gain_lin = 1.0;
        self.agc_bass_gain_db = 0.0;
        self.agc_bass_gain_lin = 1.0;
        self.agc_freeze_open = false;
        self.agc_slow_gate_active = false;
        self.agc_gate_hold_ticks = 0;
        self.agc_silence_ticks = 0;
        self.impact_fast_sq = 1e-7;
        self.impact_slow_sq = 1e-7;
        self.impact_env = 0.0;
        self.punch_fast_sq = 1e-7;
        self.punch_slow_sq = 1e-7;
        self.punch_env = 0.0;
        self.wb1_rms_sq = 1e-6;
        self.wb1_gain_db = 0.0;
        self.wb1_gain_lin = 1.0;
        for b in 0..NUM_BANDS {
            self.bands[b].reset();
            self.bands[b].audition_gain = self.derived.band_audition_target[b];
        }
        self.band0_comp_only_lin = 1.0;
        self.glue_rms_sq = 1e-6;
        self.glue_gain_db = 0.0;
        self.glue_gain_lin = 1.0;
        self.final_stage.reset();
        self.final_stage.snap_controls(&self.derived.final_ctrl);
        self.final_stage
            .update_treble_trim(self.sample_rate, eff.final_treble_db as f64);

        self.meter_in_rms_sq = 0.0;
        self.meter_out_rms_sq = 0.0;
        self.meter_in_peak_l = 0.0;
        self.meter_in_peak_r = 0.0;
        self.meter_out_peak_l = 0.0;
        self.meter_out_peak_r = 0.0;
        self.in_r128.reset();
        self.out_r128.reset();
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
        self.corr_ll = 1e-6;
        self.corr_rr = 1e-6;
        self.corr_lr = 0.0;

        self.last_eq_sig = [f64::NAN; 5];
        self.eq_skip_mask = 0;
        self.refresh_tone_eq(
            eff.deep_bass_db as f64,
            eff.mid_bass_db as f64,
            eff.bass_shape_pct as f64,
            eff.presence_db as f64,
            eff.highs_db as f64,
        );
        self.last_sc_hpf_hz = eff.agc_sidechain_hpf_hz as f64;
        for p in &mut self.pairs {
            p.agc_sc_filter.set_hpf(self.sample_rate, self.last_sc_hpf_hz);
        }
        let xo_f64 = eff.crossover_freqs_hz.map(|x| x as f64);
        self.last_crossover_hz = xo_f64;
        for p in &mut self.pairs {
            p.crossover.set_freqs(self.sample_rate, xo_f64);
        }
    }

    pub fn metrics(&self) -> DspMetrics {
        let mut band_gain_db = [0.0_f32; NUM_BANDS];
        for b in 0..NUM_BANDS {
            band_gain_db[b] = (self.bands[b].comp_gain_db
                + self.bands[b].gate_gain_db
                + lin_to_db(self.bands[b].lim_gain)) as f32;
        }
        DspMetrics {
            input_rms_db: pwr_to_db(self.meter_in_rms_sq) as f32,
            output_rms_db: pwr_to_db(self.meter_out_rms_sq) as f32,
            output_true_peak_dbtp: lin_to_db(self.final_stage.last_true_peak_lin) as f32,
            agc_gain_db: self.agc_gain_db as f32,
            band_gain_db,
            final_limiter_gr_db: lin_to_db(self.final_stage.last_gr_lin) as f32,
            clip_activity_pct: self.final_stage.clip_samples_window.clamp(0.0, 100.0) as f32,
            glue_gr_db: self.glue_gain_db as f32,
            stereo_band_gain_db: [0.0_f32; 5],
            wb1_gr_db: self.wb1_gain_db as f32,
            agc_bass_gain_db: self.agc_bass_gain_db as f32,
            transient_boost_db: self.tr_peak_boost_db as f32,
        }
    }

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
        let corr_denom = (self.corr_ll * self.corr_rr).sqrt();
        let stereo_correlation = if corr_denom > 1e-10 {
            (self.corr_lr / corr_denom).clamp(-1.0, 1.0) as f32
        } else {
            1.0
        };
        let agc_gate_state = if self.target_params.agc_enabled == 0 {
            0
        } else if !self.agc_freeze_open {
            3
        } else if self.agc_slow_gate_active {
            2
        } else {
            1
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
        let out_tp_lin = self.final_stage.last_true_peak_lin
            * self.smooth_out_gain_post_lin
            * self.out_auto_post_lin
            * self.target_lock_post_lin;
        MeterFrame {
            input_peak_l_db: lin_to_db(self.meter_in_peak_l).clamp(-96.0, 6.0) as f32,
            input_peak_r_db: lin_to_db(self.meter_in_peak_r).clamp(-96.0, 6.0) as f32,
            input_rms_db: lin_to_db(self.meter_in_rms_sq.sqrt()).clamp(-96.0, 6.0) as f32,
            output_peak_l_db: lin_to_db(self.meter_out_peak_l).clamp(-96.0, 6.0) as f32,
            output_peak_r_db: lin_to_db(self.meter_out_peak_r).clamp(-96.0, 6.0) as f32,
            output_rms_db: lin_to_db(self.meter_out_rms_sq.sqrt()).clamp(-96.0, 6.0) as f32,
            output_lufs_m: self.out_r128.momentary_lufs().clamp(-70.0, 6.0) as f32,
            output_true_peak_dbtp: lin_to_db(out_tp_lin).clamp(-96.0, 12.0) as f32,
            agc_gain_db: self.agc_gain_db as f32,
            agc_bass_gain_db: self.agc_bass_gain_db as f32,
            agc_gate_state,
            wb1_gr_db: self.wb1_gain_db as f32,
            glue_gr_db: self.glue_gain_db as f32,
            transient_boost_db: self.tr_peak_boost_db as f32,
            final_limiter_gr_db: lin_to_db(self.final_stage.last_gr_lin.max(1e-6)) as f32,
            clip_activity_pct: self.final_stage.clip_samples_window.clamp(0.0, 100.0) as f32,
            stereo_correlation,
            band_level_db,
            band_comp_db,
            band_gate_db,
            band_lim_db,
            stereo_in_width: [0.0_f32; 5],
            stereo_out_width: [0.0_f32; 5],
            stereo_band_gain_db: [0.0_f32; 5],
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

    #[inline(always)]
    fn bed_det_power(&self, ch_vals: &[f64; MAX_SURROUND_CH]) -> f64 {
        let mut sum_sq = 0.0_f64;
        let mut max_sq = 0.0_f64;
        for ch in 0..self.channels {
            if self.is_bed[ch] {
                let s = ch_vals[ch] * ch_vals[ch];
                sum_sq += s;
                max_sq = fast_max(max_sq, s);
            }
        }
        fast_max(sum_sq * self.inv_n_bed, 0.5 * max_sq)
    }

    fn flush_denormals(&mut self) {
        for p in &mut self.pairs {
            p.flush_denormals();
        }
        for tb in &mut self.tr_bands {
            tb.fast_sq = flush_denormal(tb.fast_sq);
            tb.med_sq = flush_denormal(tb.med_sq);
            tb.long_rms_sq = flush_denormal(tb.long_rms_sq);
            tb.peak_env = flush_denormal(tb.peak_env);
            tb.boost_db = flush_denormal(tb.boost_db);
        }
        self.tr_peak_boost_db = flush_denormal(self.tr_peak_boost_db);
        self.agc_rms_sq = flush_denormal(self.agc_rms_sq);
        self.agc_fast_sq = flush_denormal(self.agc_fast_sq);
        self.agc_mom_sq = flush_denormal(self.agc_mom_sq);
        self.agc_slow3s_sq = flush_denormal(self.agc_slow3s_sq);
        self.agc_bass_rms_sq = flush_denormal(self.agc_bass_rms_sq);
        self.wb1_rms_sq = flush_denormal(self.wb1_rms_sq);
        for b in &mut self.bands {
            b.rms_sq = flush_denormal(b.rms_sq);
            b.lim_pwr1 = flush_denormal(b.lim_pwr1);
            b.lim_pwr2 = flush_denormal(b.lim_pwr2);
        }
        self.glue_rms_sq = flush_denormal(self.glue_rms_sq);
        self.final_stage.flush_denormals();
        self.in_r128.flush_denormals();
        self.out_r128.flush_denormals();
        self.pre_trim_lufs_pwr_sum = flush_denormal(self.pre_trim_lufs_pwr_sum);
    }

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
            let c = BiquadCoeffs::low_shelf(self.sample_rate, 34.0 + 12.0 * shape, 0.70, g);
            for p in &mut self.pairs {
                p.eq_deep_bass.set_coeffs(c);
            }
        }
        if shape_changed || !prev[1].is_finite() || (mid_bass_db - prev[1]).abs() > 0.02 {
            let g = mid_bass_db * 0.60;
            self.eq_is_identity[1] = g.abs() < 1e-4;
            if !self.eq_is_identity[1] {
                self.eq_skip_mask &= !(1 << 1);
            }
            let c = BiquadCoeffs::peaking_eq(
                self.sample_rate,
                65.0 + 40.0 * shape,
                0.80 + 0.40 * shape,
                g,
            );
            for p in &mut self.pairs {
                p.eq_mid_bass.set_coeffs(c);
            }
        }
        if !prev[3].is_finite() || (presence_db - prev[3]).abs() > 0.02 {
            self.eq_is_identity[2] = presence_db.abs() < 1e-4;
            if !self.eq_is_identity[2] {
                self.eq_skip_mask &= !(1 << 2);
            }
            let c = BiquadCoeffs::peaking_eq(self.sample_rate, 2400.0, 0.75, presence_db);
            for p in &mut self.pairs {
                p.eq_presence.set_coeffs(c);
            }
        }
        if !prev[4].is_finite() || (highs_db - prev[4]).abs() > 0.02 {
            self.eq_is_identity[3] = highs_db.abs() < 1e-4;
            if !self.eq_is_identity[3] {
                self.eq_skip_mask &= !(1 << 3);
            }
            let c = BiquadCoeffs::high_shelf(self.sample_rate, 8500.0, 0.70, highs_db);
            for p in &mut self.pairs {
                p.eq_highs.set_coeffs(c);
            }
        }
    }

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
            s.crossover_freqs_hz = sanitize_crossovers(s.crossover_freqs_hz);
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
        let sc_hz = snap.agc_sidechain_hpf_hz as f64;
        if (sc_hz - self.last_sc_hpf_hz).abs() >= 0.5 {
            self.last_sc_hpf_hz = sc_hz;
            for p in &mut self.pairs {
                p.agc_sc_filter.set_hpf(self.sample_rate, sc_hz);
            }
        }
        let xo_f64 = snap.crossover_freqs_hz.map(|x| x as f64);
        if xo_f64
            .iter()
            .zip(self.last_crossover_hz.iter())
            .any(|(n, o)| (n - o).abs() >= 0.5)
        {
            self.last_crossover_hz = xo_f64;
            for p in &mut self.pairs {
                p.crossover.set_freqs(self.sample_rate, xo_f64);
            }
        }
    }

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

        if self.agc_freeze_open {
            if fast_db < freeze_db {
                self.agc_freeze_open = false;
            }
        } else if fast_db > freeze_open_db && agc_in_db > freeze_db {
            self.agc_freeze_open = true;
        }

        if fast_db >= slow_gate_db {
            self.agc_gate_hold_ticks = d.agc_persist_ticks;
            self.agc_slow_gate_active = false;
        } else if self.agc_gate_hold_ticks > 0 {
            self.agc_gate_hold_ticks -= 1;
            self.agc_slow_gate_active = false;
        } else {
            self.agc_slow_gate_active = true;
        }

        if self.agc_freeze_open {
            self.agc_silence_ticks = 0;
            let desired_gain_db = fast_clamp(
                (d.agc_target_db - agc_in_db) * d.agc_strength,
                d.agc_max_cut_db,
                d.agc_max_boost_db,
            );
            let freeze_up = self.falling_program_active || fast_db < agc_in_db - 3.5;
            if !(freeze_up && desired_gain_db > self.agc_gain_db) {
                let post_level_err = ((agc_in_db + self.agc_gain_db) - d.agc_target_db).abs();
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

            let cpl = d.agc_bass_coupling;
            let desired_bass_db = if cpl > 0.995 {
                self.agc_gain_db
            } else {
                let bass_in_db = pwr_to_db(self.agc_bass_rms_sq);
                if bass_in_db < freeze_db - 4.0 {
                    self.agc_gain_db
                } else {
                    let indep = fast_clamp(
                        (d.agc_bass_target_db - bass_in_db) * d.agc_strength,
                        d.agc_max_cut_db,
                        d.agc_max_boost_db,
                    );
                    let blended = cpl * self.agc_gain_db + (1.0 - cpl) * indep;
                    let max_delta = (1.0 - cpl) * 6.0;
                    fast_clamp(
                        fast_clamp(blended, self.agc_gain_db - max_delta, self.agc_gain_db + max_delta),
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

    fn update_multiband_control(&mut self) {
        let d = &self.derived;
        let mb_active = d.mb_slope >= 1e-4;
        let mut coupled = [0.0_f64; NUM_BANDS];
        let mut gate_atten_db = [0.0_f64; NUM_BANDS];

        if mb_active {
            let post_agc_wb_db = self.last_agc_mom_db + self.agc_gain_db;
            let wb_up_taper =
                1.0 - fast_clamp((d.agc_target_db - 6.0 - post_agc_wb_db) * (1.0 / 18.0), 0.0, 0.75);
            let eff_mb_up_limit = d.mb_up_limit * wb_up_taper;

            for b in 0..NUM_BANDS {
                let st = &self.bands[b];
                let level_db = pwr_to_db(st.rms_sq);
                let exp_thresh = d.noise_gate_base_db + BAND_NG_REL_DB[b];
                if level_db < exp_thresh {
                    coupled[b] = 0.0;
                    let below = fast_min(exp_thresh - level_db, 24.0);
                    gate_atten_db[b] = -fast_min(below * 0.65, d.noise_gate_depth_db);
                } else {
                    let up_taper = fast_clamp((level_db - exp_thresh) * (1.0 / 12.0), 0.0, 1.0);
                    let delta_db = d.mb_target_db[b] - level_db;
                    coupled[b] =
                        fast_clamp(delta_db * d.mb_slope, d.mb_max_cut_db, eff_mb_up_limit * up_taper);
                }
            }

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
                let c = d.mb_att_c[b];
                st.comp_gain_db = c * st.comp_gain_db + (1.0 - c) * target_g;
            } else if st.comp_gain_db < 0.0 {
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
                // Hold positive boost on fade-out
            } else if mb_active {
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
        self.band0_comp_only_lin = db_to_lin(self.bands[0].comp_gain_db);
    }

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

    /// Process one multichannel frame `[ch0, ch1, ..., chN-1]` in-place (3..=8 channels).
    pub fn process_frame(&mut self, frame: &mut [f64]) {
        let ch_n = self.channels.min(frame.len());
        let mut raw = [0.0_f64; MAX_SURROUND_CH];
        for ch in 0..ch_n {
            let v = frame[ch];
            raw[ch] = if v.is_finite() {
                fast_clamp(v, -16.0, 16.0)
            } else {
                0.0
            };
        }

        let ctr = self.block_counter;
        self.block_counter = ctr.wrapping_add(1);
        if (ctr & 63) == 0 {
            if !self.params_settled {
                self.slew_block_controls();
            }
            self.flush_denormals();
            for i in 0..4 {
                if self.eq_is_identity[i] && (self.eq_skip_mask & (1 << i)) == 0 {
                    for p in &mut self.pairs {
                        match i {
                            0 => p.eq_deep_bass.reset(),
                            1 => p.eq_mid_bass.reset(),
                            2 => p.eq_presence.reset(),
                            _ => p.eq_highs.reset(),
                        }
                    }
                    self.eq_skip_mask |= 1 << i;
                }
            }
        }

        // Smooth per-sample gains & bypass blend
        if !self.gains_settled {
            let target_bypass = if self.target_params.enabled != 0 {
                1.0
            } else {
                0.0
            };
            let sa = self.param_slew_alpha;
            let ga = self.audio_gain_slew_alpha;
            let aa = self.audition_slew_alpha;
            let mut max_err = 0.0_f64;

            macro_rules! slew_g {
                ($cur:expr, $tgt:expr, $a:expr) => {{
                    let d = $tgt - $cur;
                    let ad = d.abs();
                    if ad <= 1e-7 {
                        $cur = $tgt;
                    } else {
                        $cur += $a * d;
                        max_err = fast_max(max_err, ad);
                    }
                }};
            }

            slew_g!(self.bypass_mix, target_bypass, sa);
            slew_g!(self.smooth_in_gain_lin, self.derived.in_gain_lin, ga);
            slew_g!(self.smooth_out_gain_pre_lin, self.derived.out_gain_pre_lin, ga);
            slew_g!(self.smooth_out_gain_post_lin, self.derived.out_gain_post_lin, ga);
            slew_g!(self.smooth_makeup_lin, self.derived.makeup_lin, ga);
            slew_g!(self.out_auto_pre_lin, self.out_auto_pre_target_lin, ga);
            slew_g!(self.out_auto_post_lin, self.out_auto_post_target_lin, ga);
            slew_g!(self.target_lock_pre_lin, self.target_lock_pre_target_lin, ga);
            slew_g!(self.target_lock_post_lin, self.target_lock_post_target_lin, ga);
            for b in 0..NUM_BANDS {
                slew_g!(self.smooth_band_post_trim_lin[b], self.derived.band_post_trim_lin[b], ga);
                slew_g!(self.bands[b].audition_gain, self.derived.band_audition_target[b], aa);
            }
            self.cached_pre_boost =
                self.smooth_out_gain_pre_lin * self.out_auto_pre_lin * self.target_lock_pre_lin;
            self.cached_total_out_lin =
                self.smooth_out_gain_post_lin * self.out_auto_post_lin * self.target_lock_post_lin;
            if max_err <= 1e-7 && self.params_settled {
                self.gains_settled = true;
            }
        }

        // Input metering + exact ITU-R BS.1770-4 multichannel K-weighted loudness
        let in_pwr = self.bed_det_power(&raw);
        self.meter_in_rms_sq += self.meter_alpha * (in_pwr - self.meter_in_rms_sq);
        let mut pk_l = 0.0_f64;
        let mut pk_r = 0.0_f64;
        let mut in_z = 0.0_f64;
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let x0 = raw[c0];
            let x1 = if c1 < ch_n { raw[c1] } else { 0.0 };
            let p = &mut self.pairs[p_idx];
            let kv = p
                .in_k_hpf
                .process_vec(p.in_k_shelf.process_vec(F64x2::new(x0, x1)));
            let (k0, k1) = kv.to_tuple();
            in_z += self.bs1770_w[c0] * k0 * k0;
            if c1 < ch_n {
                in_z += self.bs1770_w[c1] * k1 * k1;
            }
            // Map odd/even channels cleanly onto L/R summary peak meters (Center feeds both)
            if c0 == 2 {
                pk_l = fast_max(pk_l, x0.abs());
                pk_r = fast_max(pk_r, x0.abs());
            } else {
                pk_l = fast_max(pk_l, x0.abs());
            }
            if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                pk_r = fast_max(pk_r, x1.abs());
            }
        }
        self.meter_in_peak_l = fast_max(self.meter_in_peak_l * self.meter_peak_decay, pk_l);
        self.meter_in_peak_r = fast_max(self.meter_in_peak_r * self.meter_peak_decay, pk_r);
        self.in_r128.accumulate_power(in_z);

        // Exact latency-aligned dry delay line across all channels
        let d_len = self.dry_delay.len();
        let d_idx = self.dry_delay_idx;
        let dry = self.dry_delay[d_idx];
        self.dry_delay[d_idx] = raw;
        self.dry_delay_idx = if d_idx + 1 == d_len { 0 } else { d_idx + 1 };

        let ctrl_tick = (ctr & (CTRL_DECIM - 1)) == 0;

        // STAGE 1: Input trim + 25 Hz Subsonic HPF (all channels including LFE)
        let in_g = self.smooth_in_gain_lin;
        let mut s1 = [0.0_f64; MAX_SURROUND_CH];
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let (y0, y1) = self.pairs[p_idx]
                .subsonic_hpf
                .process(raw[c0] * in_g, raw[c1] * in_g);
            s1[c0] = y0;
            if c1 < ch_n {
                s1[c1] = y1;
            }
        }
        let mut lfe = if self.has_lfe {
            let v = s1[3];
            s1[3] = 0.0;
            v
        } else {
            0.0
        };

        // STAGE 2: 4-Stage Allpass Phase Rotator (bed channels only, phase-locked across bed)
        if self.target_params.phase_rotator_enabled != 0 || self.phase_rot_mix > 1e-4 {
            let tgt = if self.target_params.phase_rotator_enabled != 0 {
                1.0
            } else {
                0.0
            };
            self.phase_rot_mix += self.param_slew_alpha * (tgt - self.phase_rot_mix);
            if self.phase_rot_mix <= 1e-4 && self.target_params.phase_rotator_enabled == 0 {
                self.phase_rot_mix = 0.0;
                for p in &mut self.pairs {
                    p.phase_rotator.reset();
                }
            } else {
                let rm = self.phase_rot_mix;
                for p_idx in 0..self.num_pairs {
                    let c0 = p_idx * 2;
                    let c1 = c0 + 1;
                    let (r0, r1) = self.pairs[p_idx].phase_rotator.process(s1[c0], s1[c1]);
                    if rm > 0.9999 {
                        s1[c0] = r0;
                        if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                            s1[c1] = r1;
                        }
                    } else {
                        s1[c0] += rm * (r0 - s1[c0]);
                        if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                            s1[c1] += rm * (r1 - s1[c1]);
                        }
                    }
                }
            }
        }

        // STAGE 3: Mono Bass bypassed cleanly on >=3ch surround to preserve mastered surround bass layout

        // STAGE 4: Linked Pre-AGC 3-Band Dynamic Transient Restorer
        let mut tr_bands_ch = [[0.0_f64; MAX_SURROUND_CH]; 3];
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let sp = self.pairs[p_idx].tr_split.split(s1[c0], s1[c1]);
            for b in 0..3 {
                tr_bands_ch[b][c0] = sp[b].0;
                if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                    tr_bands_ch[b][c1] = sp[b].1;
                }
            }
        }
        for b in 0..3 {
            let pwr = self.bed_det_power(&tr_bands_ch[b]);
            let mut pk = 0.0_f64;
            for ch in 0..ch_n {
                if self.is_bed[ch] {
                    pk = fast_max(pk, tr_bands_ch[b][ch].abs());
                }
            }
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
        let mut s4 = [0.0_f64; MAX_SURROUND_CH];
        let g0 = self.tr_bands[0].gain_lin;
        let g1 = self.tr_bands[1].gain_lin;
        let g2 = self.tr_bands[2].gain_lin;
        for ch in 0..ch_n {
            if self.is_bed[ch] {
                s4[ch] = tr_bands_ch[0][ch] * g0 + tr_bands_ch[1][ch] * g1 + tr_bands_ch[2][ch] * g2;
            }
        }

        // STAGE 5: Linked Two-Band Dual-Threshold Gated Wideband AGC
        let mut agc_sc_ch = [0.0_f64; MAX_SURROUND_CH];
        let mut agc_lo_ch = [0.0_f64; MAX_SURROUND_CH];
        let mut agc_ap_ch = [0.0_f64; MAX_SURROUND_CH];
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let xv = F64x2::new(s4[c0], s4[c1]);
            let (sc0, sc1) = self.pairs[p_idx].agc_sc_filter.process_vec(xv).to_tuple();
            let (lo, ap) = self.pairs[p_idx].agc_split.split_lp_ap_vec(xv);
            let (lo0, lo1) = lo.to_tuple();
            let (ap0, ap1) = ap.to_tuple();
            agc_sc_ch[c0] = sc0;
            agc_lo_ch[c0] = lo0;
            agc_ap_ch[c0] = ap0;
            if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                agc_sc_ch[c1] = sc1;
                agc_lo_ch[c1] = lo1;
                agc_ap_ch[c1] = ap1;
            }
        }
        let agc_pwr = self.bed_det_power(&agc_sc_ch);
        self.agc_rms_sq += self.agc_rms_alpha * (agc_pwr - self.agc_rms_sq);
        self.agc_fast_sq += self.agc_fast_alpha * (agc_pwr - self.agc_fast_sq);
        self.agc_mom_sq += self.agc_mom_alpha * (agc_pwr - self.agc_mom_sq);
        self.agc_slow3s_sq += self.agc_slow3s_alpha * (agc_pwr - self.agc_slow3s_sq);
        let agc_bass_pwr = self.bed_det_power(&agc_lo_ch);
        self.agc_bass_rms_sq += self.agc_bass_rms_alpha * (agc_bass_pwr - self.agc_bass_rms_sq);

        if ctrl_tick {
            self.update_agc_control();
        }
        let agc_hi = self.agc_gain_lin;
        let agc_delta = self.agc_bass_gain_lin - agc_hi;
        let mut s5 = [0.0_f64; MAX_SURROUND_CH];
        for ch in 0..ch_n {
            if self.is_bed[ch] {
                s5[ch] = agc_ap_ch[ch] * agc_hi + agc_lo_ch[ch] * agc_delta;
            }
        }
        if self.has_lfe {
            lfe *= self.agc_bass_gain_lin;
        }

        // STAGE 6: 4-Zone Musical Tone Shaper + Linked Bass Impact/Punch + Harmonic Warmth
        let eq_skip = self.eq_skip_mask;
        let mut s6 = [0.0_f64; MAX_SURROUND_CH];
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let p = &mut self.pairs[p_idx];
            // Route LFE cleanly through deep_bass shelf ONLY (on lane 1 of pair 1)
            let in1 = if self.has_lfe && c1 == 3 { lfe } else { s5[c1] };
            let mut v = F64x2::new(s5[c0], in1);
            if (eq_skip & (1 << 0)) == 0 {
                v = p.eq_deep_bass.process_vec(v);
            }
            if self.has_lfe && c1 == 3 {
                let (v0, v_lfe) = v.to_tuple();
                lfe = v_lfe;
                v = F64x2::new(v0, 0.0);
            }
            if (eq_skip & (1 << 1)) == 0 {
                v = p.eq_mid_bass.process_vec(v);
            }
            if (eq_skip & (1 << 2)) == 0 {
                v = p.eq_presence.process_vec(v);
            }
            if (eq_skip & (1 << 3)) == 0 {
                v = p.eq_highs.process_vec(v);
            }
            let (y0, y1) = v.to_tuple();
            s6[c0] = y0;
            if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                s6[c1] = y1;
            }
        }

        // Linked Bass Impact (40-100 Hz)
        let impact = self.derived.bass_impact_norm;
        if impact > 0.005 {
            let mut imp_ch = [0.0_f64; MAX_SURROUND_CH];
            for p_idx in 0..self.num_pairs {
                let c0 = p_idx * 2;
                let c1 = c0 + 1;
                let p = &mut self.pairs[p_idx];
                let bv = p
                    .impact_lpf
                    .process_vec(p.impact_hpf.process_vec(F64x2::new(s6[c0], s6[c1])));
                let (b0, b1) = bv.to_tuple();
                imp_ch[c0] = b0;
                if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                    imp_ch[c1] = b1;
                }
            }
            let pwr = self.bed_det_power(&imp_ch);
            self.impact_fast_sq += self.impact_fast_alpha * (pwr - self.impact_fast_sq);
            self.impact_slow_sq += self.impact_slow_alpha * (pwr - self.impact_slow_sq);
            let tgt = if self.impact_slow_sq > 1e-9 && self.impact_fast_sq > self.impact_slow_sq * 1.15
            {
                fast_clamp((self.impact_fast_sq / self.impact_slow_sq).sqrt() - 1.07, 0.0, 2.2)
            } else {
                0.0
            };
            let a = if tgt > self.impact_env {
                self.impact_att_alpha
            } else {
                self.impact_rel_alpha
            };
            self.impact_env += a * (tgt - self.impact_env);
            let gain = self.impact_env * (0.45 * impact);
            if gain > 1e-5 {
                for ch in 0..ch_n {
                    if self.is_bed[ch] {
                        s6[ch] += imp_ch[ch] * gain;
                    }
                }
            }
        }

        // Linked Bass Punch (75-185 Hz)
        let punch = self.derived.bass_punch_norm;
        if punch > 0.005 {
            let mut pun_ch = [0.0_f64; MAX_SURROUND_CH];
            for p_idx in 0..self.num_pairs {
                let c0 = p_idx * 2;
                let c1 = c0 + 1;
                let p = &mut self.pairs[p_idx];
                let bv = p
                    .punch_lpf
                    .process_vec(p.punch_hpf.process_vec(F64x2::new(s6[c0], s6[c1])));
                let (b0, b1) = bv.to_tuple();
                pun_ch[c0] = b0;
                if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                    pun_ch[c1] = b1;
                }
            }
            let pwr = self.bed_det_power(&pun_ch);
            self.punch_fast_sq += self.punch_fast_alpha * (pwr - self.punch_fast_sq);
            self.punch_slow_sq += self.punch_slow_alpha * (pwr - self.punch_slow_sq);
            let tgt = if self.punch_slow_sq > 1e-9 && self.punch_fast_sq > self.punch_slow_sq * 1.15 {
                fast_clamp((self.punch_fast_sq / self.punch_slow_sq).sqrt() - 1.07, 0.0, 2.2)
            } else {
                0.0
            };
            let a = if tgt > self.punch_env {
                self.punch_att_alpha
            } else {
                self.punch_rel_alpha
            };
            self.punch_env += a * (tgt - self.punch_env);
            let gain = self.punch_env * (0.52 * punch);
            if gain > 1e-5 {
                for ch in 0..ch_n {
                    if self.is_bed[ch] {
                        let sl = pun_ch[ch] * gain;
                        s6[ch] += sl / (1.0 + 0.65 * sl * sl).sqrt();
                    }
                }
            }
        }

        // Subtle Bass Harmonic Warmth (bed channels only)
        let warmth = self.derived.bass_warmth_norm;
        if warmth > 1e-4 {
            self.warmth_was_active = true;
            let amt = 0.22 * warmth;
            for p_idx in 0..self.num_pairs {
                let c0 = p_idx * 2;
                let c1 = c0 + 1;
                let p = &mut self.pairs[p_idx];
                let (sub0, sub1) = p.warmth_in_lpf.process(s6[c0], s6[c1]);
                let xc0 = fast_tanh_f64(sub0 * 1.8);
                let xc1 = fast_tanh_f64(sub1 * 1.8);
                let g0 = (0.55 + 0.45 * xc0) * (xc0 * xc0);
                let g1 = (0.55 + 0.45 * xc1) * (xc1 * xc1);
                let hv = p
                    .warmth_out_lpf
                    .process_vec(p.warmth_out_hpf.process_vec(F64x2::new(g0, g1)));
                let (h0, h1) = hv.to_tuple();
                s6[c0] += h0 * amt;
                if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                    s6[c1] += h1 * amt;
                }
            }
        } else if self.warmth_was_active {
            self.warmth_was_active = false;
            for p in &mut self.pairs {
                p.warmth_in_lpf.reset();
                p.warmth_out_hpf.reset();
                p.warmth_out_lpf.reset();
            }
        }

        // STAGE 7: Linked Pre-Multiband Wideband Progressive Glue (WB1)
        let mut wb1_sc = [0.0_f64; MAX_SURROUND_CH];
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let (w0, w1) = self.pairs[p_idx]
                .wb1_sc_filter
                .process_vec(F64x2::new(s6[c0], s6[c1]))
                .to_tuple();
            wb1_sc[c0] = w0;
            if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                wb1_sc[c1] = w1;
            }
        }
        let w1_pwr = self.bed_det_power(&wb1_sc);
        self.wb1_rms_sq += self.wb1_rms_alpha * (w1_pwr - self.wb1_rms_sq);
        if ctrl_tick {
            self.update_wb1_control();
        }
        let wb1_g = self.wb1_gain_lin;
        for ch in 0..ch_n {
            if self.is_bed[ch] {
                s6[ch] *= wb1_g;
            }
        }
        if self.has_lfe {
            lfe *= wb1_g;
        }

        // STAGE 8: Linked Phase-Aligned 7-Band LR4 Multiband Dynamics + De-Harsh (M/S width neutral on surround)
        let mut band_ch = [[0.0_f64; MAX_SURROUND_CH]; NUM_BANDS];
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let sp = self.pairs[p_idx].crossover.split_vec(F64x2::new(s6[c0], s6[c1]));
            for b in 0..NUM_BANDS {
                let (b0, b1) = sp[b].to_tuple();
                band_ch[b][c0] = b0;
                if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                    band_ch[b][c1] = b1;
                }
            }
        }
        for b in 0..NUM_BANDS {
            let pwr = self.bed_det_power(&band_ch[b]);
            let st = &mut self.bands[b];
            st.rms_sq += st.rms_alpha * (pwr - st.rms_sq);
        }
        if ctrl_tick {
            self.update_multiband_control();
        }

        let mut s8 = [0.0_f64; MAX_SURROUND_CH];
        for b in 0..NUM_BANDS {
            let st = &mut self.bands[b];
            st.comp_gain_lin += st.comp_gain_lin_step;
            let cg = st.comp_gain_lin;

            let desired_lim = if LIM_USE_RMS[b] {
                let mut max_p = 0.0_f64;
                for ch in 0..ch_n {
                    if self.is_bed[ch] {
                        let v = band_ch[b][ch] * cg;
                        max_p = fast_max(max_p, v * v);
                    }
                }
                st.lim_pwr1 += st.lim_pwr_alpha * (max_p - st.lim_pwr1);
                st.lim_pwr2 += st.lim_pwr_alpha * (st.lim_pwr1 - st.lim_pwr2);
                if st.lim_pwr2 > self.derived.mb_lim_pwr_thresh[b] {
                    self.derived.mb_lim_thresh_div_sqrt_k[b] / st.lim_pwr2.sqrt()
                } else {
                    1.0
                }
            } else {
                let lim_thresh_lin = self.derived.mb_lim_thresh_lin[b];
                let mut b_peak = 0.0_f64;
                for ch in 0..ch_n {
                    if self.is_bed[ch] {
                        b_peak = fast_max(b_peak, (band_ch[b][ch] * cg).abs());
                    }
                }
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

            let total_band_g =
                cg * st.lim_gain * self.smooth_band_post_trim_lin[b] * st.audition_gain;
            for ch in 0..ch_n {
                if self.is_bed[ch] {
                    s8[ch] += band_ch[b][ch] * total_band_g;
                }
            }
        }
        let mk = self.smooth_makeup_lin;
        for ch in 0..ch_n {
            if self.is_bed[ch] {
                s8[ch] *= mk;
            }
        }
        // LFE inherits Band 1 compressor gain + trim + makeup (excluding downward bed noise gate!)
        if self.has_lfe {
            lfe *= self.band0_comp_only_lin
                * self.bands[0].lim_gain
                * self.smooth_band_post_trim_lin[0]
                * self.bands[0].audition_gain
                * mk;
        }

        // STAGE 9: Linked Post-Multiband Wideband Glue / Density Compressor (WB2)
        let mut glue_sc = [0.0_f64; MAX_SURROUND_CH];
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let (g0, g1) = self.pairs[p_idx].glue_sc_filter.process(s8[c0], s8[c1]);
            glue_sc[c0] = g0;
            if c1 < ch_n && !(self.has_lfe && c1 == 3) {
                glue_sc[c1] = g1;
            }
        }
        let glue_pwr = self.bed_det_power(&glue_sc);
        self.glue_rms_sq += self.glue_rms_alpha * (glue_pwr - self.glue_rms_sq);
        if ctrl_tick {
            self.update_glue_control();
        }
        let gg = self.glue_gain_lin;
        let pre_boost = self.cached_pre_boost;
        let stage10_scale = gg * pre_boost;
        let mut s10_in = [0.0_f64; MAX_SURROUND_CH];
        for ch in 0..ch_n {
            if self.is_bed[ch] {
                s10_in[ch] = s8[ch] * stage10_scale;
            }
        }
        if self.has_lfe {
            s10_in[3] = lfe * stage10_scale;
        }

        // STAGES 10 & 11: Linked 4-Band Priority Final Stage + Linked 5 ms 4x True-Peak Limiter
        let pre_trim = self.final_stage.process(&s10_in, &self.derived.final_ctrl);

        let total_out_lin = self.cached_total_out_lin;
        let synced_now = self.bypass_mix > 0.9999 && total_out_lin == 1.0;
        if self.out_r128_k_synced && !synced_now {
            for p in &mut self.pairs {
                p.out_k_shelf = p.pre_k_shelf;
                p.out_k_hpf = p.pre_k_hpf;
            }
            self.out_r128_k_synced = false;
        }

        let mut z_pre = 0.0_f64;
        for p_idx in 0..self.num_pairs {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let p = &mut self.pairs[p_idx];
            let kv = p
                .pre_k_hpf
                .process_vec(p.pre_k_shelf.process_vec(F64x2::new(pre_trim[c0], pre_trim[c1])));
            let (k0, k1) = kv.to_tuple();
            z_pre += self.bs1770_w[c0] * k0 * k0;
            if c1 < ch_n {
                z_pre += self.bs1770_w[c1] * k1 * k1;
            }
        }
        self.pre_trim_lufs_pwr_sum += self.lufs_alpha * (z_pre - self.pre_trim_lufs_pwr_sum);

        if ctrl_tick {
            let in_mom_pwr = self.in_r128.momentary_pwr();
            let audition_active =
                (self.target_params.band_mute_mask | self.target_params.band_solo_mask) != 0;
            let target_lock_on = self.smooth_params.output_target_lock_enabled != 0;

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

            if !target_lock_on && self.smooth_params.output_auto_gain_enabled != 0 {
                let prev_db = self.out_auto_gain_db;
                if gate_open && !self.falling_program_active {
                    let post_match_pwr = self.pre_trim_lufs_pwr_sum
                        * (self.out_auto_post_lin * self.out_auto_post_lin);
                    if post_match_pwr > 1e-12 {
                        let err_db =
                            pwr_to_db(fast_min(in_mom_pwr, LUFS_PLUS_12_PWR) / post_match_pwr);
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

        // Dry/wet latency-aligned bypass blend across ALL channels
        let mix = self.bypass_mix;
        let mut out_ch = [0.0_f64; MAX_SURROUND_CH];
        if mix > 0.9999 {
            for ch in 0..ch_n {
                out_ch[ch] = pre_trim[ch] * total_out_lin;
            }
        } else if mix < 1e-5 {
            out_ch = dry;
        } else {
            for ch in 0..ch_n {
                let wet = pre_trim[ch] * total_out_lin;
                out_ch[ch] = dry[ch] + mix * (wet - dry[ch]);
            }
        }

        // Output telemetry + BS.1770-4 multichannel loudness + front L/R phase correlation
        let out_pwr = self.bed_det_power(&out_ch);
        self.meter_out_rms_sq += self.meter_alpha * (out_pwr - self.meter_out_rms_sq);
        let mut opk_l = 0.0_f64;
        let mut opk_r = 0.0_f64;
        for ch in 0..ch_n {
            if self.has_lfe && ch == 3 {
                continue;
            }
            if ch == 2 {
                opk_l = fast_max(opk_l, out_ch[ch].abs());
                opk_r = fast_max(opk_r, out_ch[ch].abs());
            } else if ch % 2 == 0 {
                opk_l = fast_max(opk_l, out_ch[ch].abs());
            } else {
                opk_r = fast_max(opk_r, out_ch[ch].abs());
            }
        }
        self.meter_out_peak_l = fast_max(self.meter_out_peak_l * self.meter_peak_decay, opk_l);
        self.meter_out_peak_r = fast_max(self.meter_out_peak_r * self.meter_peak_decay, opk_r);
        if self.out_r128_k_synced {
            self.out_r128.accumulate_power(z_pre);
        } else {
            let mut out_z = 0.0_f64;
            for p_idx in 0..self.num_pairs {
                let c0 = p_idx * 2;
                let c1 = c0 + 1;
                let p = &mut self.pairs[p_idx];
                let kv = p
                    .out_k_hpf
                    .process_vec(p.out_k_shelf.process_vec(F64x2::new(out_ch[c0], out_ch[c1])));
                let (k0, k1) = kv.to_tuple();
                out_z += self.bs1770_w[c0] * k0 * k0;
                if c1 < ch_n {
                    out_z += self.bs1770_w[c1] * k1 * k1;
                }
            }
            self.out_r128.accumulate_power(out_z);
        }
        let ca = self.corr_alpha;
        self.corr_ll += ca * (out_ch[0] * out_ch[0] - self.corr_ll);
        self.corr_rr += ca * (out_ch[1] * out_ch[1] - self.corr_rr);
        self.corr_lr += ca * (out_ch[0] * out_ch[1] - self.corr_lr);

        for ch in 0..ch_n {
            frame[ch] = out_ch[ch];
        }
    }

    /// Process a buffer of interleaved multichannel `f32` samples (`channels * num_frames` floats) in-place.
    pub fn process_interleaved_f32(&mut self, buf: &mut [f32]) {
        let _denormal_guard = DenormalGuard::new();
        let ch_n = self.channels;
        let mut frame = [0.0_f64; MAX_SURROUND_CH];
        for chunk in buf.chunks_exact_mut(ch_n) {
            for ch in 0..ch_n {
                frame[ch] = chunk[ch] as f64;
            }
            self.process_frame(&mut frame[..ch_n]);
            for ch in 0..ch_n {
                chunk[ch] = frame[ch] as f32;
            }
        }
    }
}

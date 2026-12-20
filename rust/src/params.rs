//! C-ABI parameter and telemetry structures for CixPack Stream Processor.
//!
//! ABI discipline: field ordering must mirror `_CDspParams` / `_CDspMetrics` in Python,
//! verified at load time via `dsp_params_size()` and `dsp_metrics_size()`.

use crate::biquad::NUM_BANDS;

/// Safe crossover bounds and minimum ratio preventing any two adjacent bands from overlapping.
pub const CROSSOVER_DEFAULT_HZ: [f32; 6] = [60.0, 150.0, 400.0, 1200.0, 3500.0, 9000.0];
pub const CROSSOVER_MIN_HZ: [f32; 6] = [35.0, 85.0, 220.0, 650.0, 1800.0, 5000.0];
pub const CROSSOVER_MAX_HZ: [f32; 6] = [115.0, 310.0, 880.0, 2500.0, 6800.0, 14500.0];
pub const CROSSOVER_MIN_RATIO: f32 = 1.25;

/// Enforce non-overlapping strictly ascending crossover frequencies across all 6 band splits.
pub fn sanitize_crossovers(mut freqs: [f32; 6]) -> [f32; 6] {
    for i in 0..6 {
        freqs[i] = sanitize(
            freqs[i],
            CROSSOVER_DEFAULT_HZ[i],
            CROSSOVER_MIN_HZ[i],
            CROSSOVER_MAX_HZ[i],
        );
    }
    for i in 1..6 {
        let min_sep = freqs[i - 1] * CROSSOVER_MIN_RATIO;
        if freqs[i] < min_sep {
            freqs[i] = min_sep.min(CROSSOVER_MAX_HZ[i]);
        }
    }
    for i in (0..5).rev() {
        let max_sep = freqs[i + 1] / CROSSOVER_MIN_RATIO;
        if freqs[i] > max_sep {
            freqs[i] = max_sep.max(CROSSOVER_MIN_HZ[i]);
        }
    }
    freqs
}

/// Live DSP parameter block shared over the C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DspParams {
    // --- Core toggles and primary controls ---
    /// 0 = smooth bypass, 1 = active processing.
    pub enabled: u32,
    /// 0 = off, 1 = enable 4-stage allpass phase rotator.
    pub phase_rotator_enabled: u32,
    /// 0 = hold wideband AGC at 0 dB, 1 = enable gated dual-threshold wideband AGC.
    pub agc_enabled: u32,
    /// 0 = off, 1 = sum low frequencies below `bass_mono_freq_hz` strictly to mono.
    pub bass_mono_enabled: u32,
    /// 0 = bypass M/S stereo imaging (1.0x side), 1 = enable multiband adaptive stereo stage.
    pub stereo_width_enabled: u32,
    /// Input trim before processing (-12.0 .. +12.0 dB).
    pub input_gain_db: f32,
    /// Master loudness vs. clarity drive (-6.0 .. +6.0 dB).
    pub final_drive_db: f32,
    /// Multiband (+ coupled AGC) gain window (0.0 .. 100.0 %).
    pub range_pct: f32,
    /// Effective compression ratio and spectral density (0.0 .. 100.0 %).
    pub power_pct: f32,
    /// Attack/release responsiveness of multiband compressors & limiters (0.0 .. 100.0 %).
    pub speed_pct: f32,
    /// Deep bass enhancement (-6.0 .. +9.0 dB, ~38 Hz wide shelf/bell + Band 1 weight).
    pub deep_bass_db: f32,
    /// Low-end contour sweep (0.0 = deeper sub focus, 100.0 = tighter mid-bass focus).
    pub bass_shape_pct: f32,
    /// Master multiband stereo width macro (0.0 = mono, 100.0 = balanced, 200.0 = maximum wide).
    pub stereo_width_pct: f32,
    /// Maximum frequency (Hz) summed to mono when `bass_mono_enabled == 1` (40.0 .. 300.0 Hz).
    pub bass_mono_freq_hz: f32,
    /// Strict ITU-R BS.1770 true-peak output ceiling (-6.0 .. -0.1 dBTP).
    pub output_ceiling_dbtp: f32,
    /// Wideband AGC hard-freeze threshold (-60.0 .. -25.0 dBFS).
    pub agc_freeze_db: f32,
    /// Hard maximum gain range limit for wideband AGC (0.0 .. 24.0 dB).
    pub agc_max_range_db: f32,
    /// Adjacent-band gain coupling strength (0.0 .. 100.0 %).
    pub band_coupling_pct: f32,
    /// Harmonic-filtered bass clipper intensity (0.0 .. 100.0 %).
    pub bass_clip_pct: f32,
    /// Final clipper knee softness (0.0 = crisp clip, 100.0 = warm soft saturation).
    pub clipper_softness_pct: f32,
    /// Per-band spectral output trim offsets (-12.0 .. +12.0 dB) for bands 1..7.
    pub band_trim_db: [f32; NUM_BANDS],

    // --- Tone, gating, multiband dynamics, stereo imaging, and per-band expert arrays ---
    /// Mid-bass / kick punch enhancement (-6.0 .. +9.0 dB, ~82 Hz bell + Band 2 weight).
    pub mid_bass_db: f32,
    /// Broad vocal presence contour (-6.0 .. +6.0 dB, ~2.4 kHz bell).
    pub presence_db: f32,
    /// High-frequency air shelf (-6.0 .. +6.0 dB, ~8.5 kHz shelf).
    pub highs_db: f32,
    /// Wideband AGC intermediate slow-gate threshold (-50.0 .. -15.0 dBFS).
    pub agc_gate_slow_db: f32,
    /// Dual-threshold gate persistence / hold timer (50.0 .. 1500.0 ms).
    pub agc_gate_persist_ms: f32,
    /// Dedicated wideband AGC speed (0.0 = very slow/velvety, 100.0 = brisk).
    pub agc_speed_pct: f32,
    /// AGC sidechain high-pass cutoff (20.0 .. 300.0 Hz) so sub-bass doesn't duck vocals.
    pub agc_sidechain_hpf_hz: f32,
    /// Program-dependent nonlinear progressive release (0.0 .. 100.0 %).
    pub progressive_release_pct: f32,
    /// Post-multiband wideband glue/density compressor WB2 intensity (0.0 .. 100.0 %).
    pub glue_density_pct: f32,
    /// Multiband downward noise gate depth (0.0 .. 24.0 dB).
    pub noise_gate_depth_db: f32,
    /// Dynamic kick/bass transient punch (0.0 .. 100.0 %).
    pub kick_punch_pct: f32,
    /// Psychoacoustic even/odd bass harmonic warmth (0.0 .. 100.0 %).
    pub bass_warmth_pct: f32,
    /// Dedicated high-frequency de-esser / brilliance limiter intensity (0.0 .. 12.0 dB).
    pub hf_limit_db: f32,
    /// Final clipper vs. lookahead limiter balance (0.0 = pure limiter, 50.0 = balanced, 100.0 = heavy clip).
    pub clip_vs_limit_pct: f32,
    /// Per-zone multiband stereo target trims (-50.0 .. +50.0 %): [Low-Mid, Core Mid, Presence, Highs/Air].
    pub stereo_band_trim_pct: [f32; 4],
    /// Maximum adaptive stereo widening boost per band (0.0 .. 12.0 dB).
    pub stereo_max_boost_db: f32,
    /// Maximum adaptive stereo narrowing attenuation per band (0.0 .. 12.0 dB).
    pub stereo_max_atten_db: f32,
    /// Expert per-band attack time multipliers (0.25 .. 4.0, default 1.0).
    pub band_attack_scale: [f32; NUM_BANDS],
    /// Expert per-band release time multipliers (0.25 .. 4.0, default 1.0).
    pub band_release_scale: [f32; NUM_BANDS],
    /// Expert per-band compressor target threshold offsets (-6.0 .. +6.0 dB, default 0.0).
    pub band_thresh_offset_db: [f32; NUM_BANDS],
    /// Expert per-band peak limiter threshold offsets (-6.0 .. +6.0 dB, default 0.0).
    pub band_lim_offset_db: [f32; NUM_BANDS],

    // --- Source restoration, 2-band AGC coupling, pre-multiband glue, noise-gate floor, treble trim ---
    /// Pre-AGC multiband transient restorer for brickwalled masters (0.0 .. 100.0 %).
    pub transient_restore_pct: f32,
    /// Two-band AGC bass coupling (100.0 = classic wideband, 0.0 = fully independent bass AGC).
    pub agc_bass_coupling_pct: f32,
    /// Pre-multiband wideband progressive glue compressor WB1 intensity (0.0 .. 100.0 %).
    pub wb1_density_pct: f32,
    /// Multiband downward noise gate base threshold (-90.0 .. -45.0 dBFS, default -74.0).
    pub noise_gate_thresh_db: f32,
    /// Post-clipper brilliance / treble trim shelf (-6.0 .. +6.0 dB, ahead of final ceiling).
    pub final_treble_db: f32,

    // --- Dynamic bass impact and bass punch ---
    /// Dynamic deep-bass transient impact (40-100 Hz thump on bass strikes, 0.0 .. 100.0 %).
    pub bass_impact_pct: f32,
    /// Dynamic upper-bass transient punch (75-185 Hz snap on drum hits, 0.0 .. 100.0 %).
    pub bass_punch_pct: f32,

    // --- Transient restorer toggle, De-Harsh toggle & speed, and custom 7-band crossovers ---
    /// 0 = smoothly bypass transient restorer (preserves `transient_restore_pct`), 1 = active.
    pub transient_restore_enabled: u32,
    /// 0 = smoothly bypass high-frequency De-Harsh brilliance limiting (preserves settings), 1 = active.
    pub deharsh_enabled: u32,
    /// High-frequency De-Harsh response speed (0.0 = smooth cymbals, 50.0 = standard, 100.0 = fast).
    pub deharsh_speed_pct: f32,
    /// User-editable non-overlapping 7-band crossover split frequencies (Hz).
    pub crossover_freqs_hz: [f32; 6],
    /// Post-ceiling final output level / trim (-12.0 .. +12.0 dB, default 0.0 dB).
    pub output_gain_db: f32,
    /// 0 = off, 1 = Output Unity Auto-Gain (matches processed loudness to incoming input loudness).
    pub output_auto_gain_enabled: u32,
    /// 0 = bypass 7-band dynamics engine (compressors, gates, limiters, glue), 1 = active.
    pub multiband_enabled: u32,
    /// 0 = bypass Density (multiband compression + pre/post wideband glue + noise gates), 1 = active.
    pub density_enabled: u32,
    /// 0 = bypass Punch & Impact (dynamic Bass Impact, Bass Punch, Kick Attack Delay), 1 = active.
    pub punch_enabled: u32,
    /// 0 = bypass Low-End tone shaping (Deep Bass, Mid Bass, Bass Harmonic Warmth), 1 = active.
    pub low_end_enabled: u32,
    /// 0 = bypass Clarity & Air tone shaping (Presence, Highs/Air, Post-Clipper Treble Trim), 1 = active.
    pub clarity_enabled: u32,
    /// 0 = smoothly bypass final peak stage (clippers + 5 ms true-peak ceiling limiter), 1 = active.
    pub final_limiter_enabled: u32,
    /// Stage 5 AGC target reference level (-26.0 .. -8.0 dB, default -20.0 dB).
    pub agc_target_db: f32,
    /// Per-band monitoring Mute bitmask (bits 0..6 = Bands 1..7; audition only, not saved in presets).
    pub band_mute_mask: u32,
    /// Per-band monitoring Solo bitmask (bits 0..6 = Bands 1..7; overrides Mute, audition only).
    pub band_solo_mask: u32,
    /// 0 = off, 1 = Output Loudness Target Lock (steers processed loudness to `output_lufs_target_db`).
    pub output_target_lock_enabled: u32,
    /// Output Loudness Target reference (-24.0 .. -6.0 LUFS, default -14.0 LUFS).
    pub output_lufs_target_db: f32,
    /// 0 = tightened L/R pan-centering, 1 = preserve intentional hard-panned L/R mixes.
    pub stereo_preserve_pan_enabled: u32,
}

impl Default for DspParams {
    /// Studio Punch (Focused) baseline — open, musical punch with breathing room,
    /// mono bass < 140 Hz, pan-preserving multiband stereo, +/- 12 dB AGC range (up to 24 dB),
    /// and smooth natural highs.
    fn default() -> Self {
        Self {
            enabled: 1,
            phase_rotator_enabled: 0,
            agc_enabled: 1,
            bass_mono_enabled: 1,
            stereo_width_enabled: 1,
            input_gain_db: 0.0,
            final_drive_db: 1.5,
            range_pct: 58.0,
            power_pct: 60.0,
            speed_pct: 42.0,
            deep_bass_db: 2.2,
            bass_shape_pct: 46.0,
            stereo_width_pct: 92.0,
            bass_mono_freq_hz: 140.0,
            output_ceiling_dbtp: -1.0,
            agc_freeze_db: -42.0,
            agc_max_range_db: 12.0,
            band_coupling_pct: 68.0,
            bass_clip_pct: 42.0,
            clipper_softness_pct: 52.0,
            band_trim_db: [0.8, 0.7, -0.2, 0.2, 0.6, 0.4, 1.8],
            // Tone, gating, dynamics, and stereo defaults for Studio Punch
            mid_bass_db: 1.3,
            presence_db: 0.5,
            highs_db: 0.5,
            agc_gate_slow_db: -30.0,
            agc_gate_persist_ms: 450.0,
            agc_speed_pct: 30.0,
            agc_sidechain_hpf_hz: 120.0,
            progressive_release_pct: 80.0,
            glue_density_pct: 34.0,
            noise_gate_depth_db: 9.0,
            kick_punch_pct: 40.0,
            bass_warmth_pct: 22.0,
            hf_limit_db: 3.5,
            clip_vs_limit_pct: 40.0,
            stereo_band_trim_pct: [-10.0, -6.0, 0.0, 6.0],
            stereo_max_boost_db: 5.0,
            stereo_max_atten_db: 6.0,
            band_attack_scale: [1.0; NUM_BANDS],
            band_release_scale: [1.0; NUM_BANDS],
            band_thresh_offset_db: [0.0; NUM_BANDS],
            band_lim_offset_db: [0.0; NUM_BANDS],
            // Source restoration, 2-band AGC, pre-multiband glue, gate floor, and treble trim defaults
            transient_restore_pct: 20.0,
            agc_bass_coupling_pct: 65.0,
            wb1_density_pct: 32.0,
            noise_gate_thresh_db: -74.0,
            final_treble_db: -0.3,
            // Dynamic bass impact and punch defaults
            bass_impact_pct: 28.0,
            bass_punch_pct: 0.0,
            // Transient restorer toggle, De-Harsh toggle & speed, and default 7-band crossovers
            transient_restore_enabled: 1,
            deharsh_enabled: 1,
            deharsh_speed_pct: 50.0,
            crossover_freqs_hz: CROSSOVER_DEFAULT_HZ,
            output_gain_db: 0.0,
            output_auto_gain_enabled: 0,
            multiband_enabled: 1,
            density_enabled: 1,
            punch_enabled: 1,
            low_end_enabled: 1,
            clarity_enabled: 1,
            final_limiter_enabled: 1,
            agc_target_db: -20.0,
            band_mute_mask: 0,
            band_solo_mask: 0,
            output_target_lock_enabled: 0,
            output_lufs_target_db: -14.0,
            stereo_preserve_pan_enabled: 1,
        }
    }
}

impl DspParams {
    /// Clamp every field to safe numerical bounds so malformed inputs cannot destabilize DSP state.
    pub fn sanitized(mut self) -> Self {
        self.enabled = if self.enabled != 0 { 1 } else { 0 };
        self.phase_rotator_enabled = if self.phase_rotator_enabled != 0 { 1 } else { 0 };
        self.agc_enabled = if self.agc_enabled != 0 { 1 } else { 0 };
        self.bass_mono_enabled = if self.bass_mono_enabled != 0 { 1 } else { 0 };
        self.stereo_width_enabled = if self.stereo_width_enabled != 0 { 1 } else { 0 };
        self.input_gain_db = sanitize(self.input_gain_db, 0.0, -12.0, 12.0);
        self.final_drive_db = sanitize(self.final_drive_db, 0.0, -6.0, 6.0);
        self.range_pct = sanitize(self.range_pct, 60.0, 0.0, 100.0);
        self.power_pct = sanitize(self.power_pct, 65.0, 0.0, 100.0);
        self.speed_pct = sanitize(self.speed_pct, 55.0, 0.0, 100.0);
        self.deep_bass_db = sanitize(self.deep_bass_db, 0.0, -6.0, 9.0);
        self.bass_shape_pct = sanitize(self.bass_shape_pct, 50.0, 0.0, 100.0);
        self.stereo_width_pct = sanitize(self.stereo_width_pct, 100.0, 0.0, 200.0);
        self.bass_mono_freq_hz = sanitize(self.bass_mono_freq_hz, 120.0, 40.0, 300.0);
        self.output_ceiling_dbtp = sanitize(self.output_ceiling_dbtp, -1.0, -6.0, -0.1);
        self.agc_freeze_db = sanitize(self.agc_freeze_db, -42.0, -60.0, -25.0);
        self.agc_max_range_db = sanitize(self.agc_max_range_db, 12.0, 0.0, 24.0);
        self.band_coupling_pct = sanitize(self.band_coupling_pct, 65.0, 0.0, 100.0);
        self.bass_clip_pct = sanitize(self.bass_clip_pct, 50.0, 0.0, 100.0);
        self.clipper_softness_pct = sanitize(self.clipper_softness_pct, 40.0, 0.0, 100.0);
        for t in &mut self.band_trim_db {
            *t = sanitize(*t, 0.0, -12.0, 12.0);
        }

        self.mid_bass_db = sanitize(self.mid_bass_db, 0.0, -6.0, 9.0);
        self.presence_db = sanitize(self.presence_db, 0.0, -6.0, 6.0);
        self.highs_db = sanitize(self.highs_db, 0.0, -6.0, 6.0);
        self.agc_gate_slow_db = sanitize(self.agc_gate_slow_db, -30.0, -50.0, -15.0);
        // Ensure slow-gate always sits at least 2 dB above freeze threshold
        if self.agc_gate_slow_db < self.agc_freeze_db + 2.0 {
            self.agc_gate_slow_db = (self.agc_freeze_db + 2.0).min(-15.0);
        }
        self.agc_gate_persist_ms = sanitize(self.agc_gate_persist_ms, 400.0, 50.0, 1500.0);
        self.agc_speed_pct = sanitize(self.agc_speed_pct, 35.0, 0.0, 100.0);
        self.agc_sidechain_hpf_hz = sanitize(self.agc_sidechain_hpf_hz, 120.0, 20.0, 300.0);
        self.progressive_release_pct = sanitize(self.progressive_release_pct, 75.0, 0.0, 100.0);
        self.glue_density_pct = sanitize(self.glue_density_pct, 45.0, 0.0, 100.0);
        self.noise_gate_depth_db = sanitize(self.noise_gate_depth_db, 8.0, 0.0, 24.0);
        self.kick_punch_pct = sanitize(self.kick_punch_pct, 35.0, 0.0, 100.0);
        self.bass_warmth_pct = sanitize(self.bass_warmth_pct, 20.0, 0.0, 100.0);
        self.hf_limit_db = sanitize(self.hf_limit_db, 3.0, 0.0, 12.0);
        self.clip_vs_limit_pct = sanitize(self.clip_vs_limit_pct, 50.0, 0.0, 100.0);
        for st in &mut self.stereo_band_trim_pct {
            *st = sanitize(*st, 0.0, -50.0, 50.0);
        }
        self.stereo_max_boost_db = sanitize(self.stereo_max_boost_db, 6.0, 0.0, 12.0);
        self.stereo_max_atten_db = sanitize(self.stereo_max_atten_db, 6.0, 0.0, 12.0);
        for i in 0..NUM_BANDS {
            self.band_attack_scale[i] = sanitize(self.band_attack_scale[i], 1.0, 0.25, 4.0);
            self.band_release_scale[i] = sanitize(self.band_release_scale[i], 1.0, 0.25, 4.0);
            self.band_thresh_offset_db[i] = sanitize(self.band_thresh_offset_db[i], 0.0, -6.0, 6.0);
            self.band_lim_offset_db[i] = sanitize(self.band_lim_offset_db[i], 0.0, -6.0, 6.0);
        }
        self.transient_restore_pct = sanitize(self.transient_restore_pct, 20.0, 0.0, 100.0);
        self.agc_bass_coupling_pct = sanitize(self.agc_bass_coupling_pct, 65.0, 0.0, 100.0);
        self.wb1_density_pct = sanitize(self.wb1_density_pct, 45.0, 0.0, 100.0);
        self.noise_gate_thresh_db = sanitize(self.noise_gate_thresh_db, -74.0, -90.0, -45.0);
        self.final_treble_db = sanitize(self.final_treble_db, 0.0, -6.0, 6.0);
        self.bass_impact_pct = sanitize(self.bass_impact_pct, 0.0, 0.0, 100.0);
        self.bass_punch_pct = sanitize(self.bass_punch_pct, 0.0, 0.0, 100.0);
        self.transient_restore_enabled = if self.transient_restore_enabled != 0 { 1 } else { 0 };
        self.deharsh_enabled = if self.deharsh_enabled != 0 { 1 } else { 0 };
        self.deharsh_speed_pct = sanitize(self.deharsh_speed_pct, 50.0, 0.0, 100.0);
        self.crossover_freqs_hz = sanitize_crossovers(self.crossover_freqs_hz);
        self.output_gain_db = sanitize(self.output_gain_db, 0.0, -12.0, 12.0);
        self.output_auto_gain_enabled = if self.output_auto_gain_enabled != 0 { 1 } else { 0 };
        self.multiband_enabled = if self.multiband_enabled != 0 { 1 } else { 0 };
        self.density_enabled = if self.density_enabled != 0 { 1 } else { 0 };
        self.punch_enabled = if self.punch_enabled != 0 { 1 } else { 0 };
        self.low_end_enabled = if self.low_end_enabled != 0 { 1 } else { 0 };
        self.clarity_enabled = if self.clarity_enabled != 0 { 1 } else { 0 };
        self.final_limiter_enabled = if self.final_limiter_enabled != 0 { 1 } else { 0 };
        self.agc_target_db = sanitize(self.agc_target_db, -20.0, -26.0, -8.0);
        self.band_mute_mask &= 0x7F;
        self.band_solo_mask &= 0x7F;
        self.output_target_lock_enabled = if self.output_target_lock_enabled != 0 { 1 } else { 0 };
        self.output_lufs_target_db = sanitize(self.output_lufs_target_db, -14.0, -24.0, -6.0);
        self.stereo_preserve_pan_enabled = if self.stereo_preserve_pan_enabled != 0 { 1 } else { 0 };
        self
    }
}

#[inline]
fn sanitize(val: f32, default: f32, min: f32, max: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        default
    }
}

/// Live telemetry snapshot exposed over the C ABI for metering and offline auditioning.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DspMetrics {
    pub input_rms_db: f32,
    pub output_rms_db: f32,
    pub output_true_peak_dbtp: f32,
    pub agc_gain_db: f32,
    pub band_gain_db: [f32; NUM_BANDS],
    pub final_limiter_gr_db: f32,
    pub clip_activity_pct: f32,
    pub glue_gr_db: f32,
    pub stereo_band_gain_db: [f32; 5],
    // Pre-multiband glue, bass AGC, and transient restorer telemetry
    pub wb1_gr_db: f32,
    pub agc_bass_gain_db: f32,
    pub transient_boost_db: f32,
}

/// High-resolution real-time metering frame for native VST3/Standalone/AAX UIs (60 FPS).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MeterFrame {
    pub input_peak_l_db: f32,
    pub input_peak_r_db: f32,
    pub input_rms_db: f32,
    pub output_peak_l_db: f32,
    pub output_peak_r_db: f32,
    pub output_rms_db: f32,
    pub output_lufs_m: f32,
    pub output_true_peak_dbtp: f32,
    pub agc_gain_db: f32,
    pub agc_bass_gain_db: f32,
    /// 0 = OFF/HOLD, 1 = TRACKING, 2 = SLOW GATE, 3 = FROZEN.
    pub agc_gate_state: u32,
    pub wb1_gr_db: f32,
    pub glue_gr_db: f32,
    pub transient_boost_db: f32,
    pub final_limiter_gr_db: f32,
    pub clip_activity_pct: f32,
    pub stereo_correlation: f32,
    /// Post-crossover RMS level per band (dBFS).
    pub band_level_db: [f32; NUM_BANDS],
    /// Multiband compressor gain per band (dB, positive = boost, negative = cut).
    pub band_comp_db: [f32; NUM_BANDS],
    /// Downward noise-gate attenuation per band (dB, <= 0.0).
    pub band_gate_db: [f32; NUM_BANDS],
    /// Per-band fast peak limiter / HF de-esser cut (dB, <= 0.0).
    pub band_lim_db: [f32; NUM_BANDS],
    /// Input width ratio (side / (mid + side), 0.0 = mono, 1.0 = pure side) for Bands 3..7.
    pub stereo_in_width: [f32; 5],
    /// Output width ratio (0.0 .. 1.0) after adaptive imaging for Bands 3..7.
    pub stereo_out_width: [f32; 5],
    /// Adaptive side gain per band (dB, > 0 expanding, < 0 contracting) for Bands 3..7.
    pub stereo_band_gain_db: [f32; 5],
    /// High-frequency De-Harsh real-time brilliance reduction (dB, <= 0.0).
    pub deharsh_gr_db: f32,
    /// Active Output Unity Auto-Gain or Loudness Target Lock trim (dB, 0.0 when disabled).
    pub output_auto_gain_db: f32,
    /// Input ITU-R BS.1770-4 Momentary loudness (400 ms window, LUFS).
    pub input_lufs_m: f32,
    /// Input ITU-R BS.1770-4 Short-Term loudness (3.0 s sliding window, LUFS).
    pub input_lufs_s: f32,
    /// Input EBU R128 dual-gated Integrated loudness (-70 LUFS / -10 LU, LUFS).
    pub input_lufs_i: f32,
    /// Input EBU Tech 3342 Loudness Range (P95 - P10 with -20 LU gate, LU).
    pub input_lra_lu: f32,
    /// Output ITU-R BS.1770-4 Short-Term loudness (3.0 s sliding window, LUFS).
    pub output_lufs_s: f32,
    /// Output EBU R128 dual-gated Integrated loudness (-70 LUFS / -10 LU, LUFS).
    pub output_lufs_i: f32,
    /// Output EBU Tech 3342 Loudness Range (P95 - P10 with -20 LU gate, LU).
    pub output_lra_lu: f32,
}

impl Default for MeterFrame {
    fn default() -> Self {
        Self {
            input_peak_l_db: -96.0,
            input_peak_r_db: -96.0,
            input_rms_db: -96.0,
            output_peak_l_db: -96.0,
            output_peak_r_db: -96.0,
            output_rms_db: -96.0,
            output_lufs_m: -70.0,
            output_true_peak_dbtp: -96.0,
            agc_gain_db: 0.0,
            agc_bass_gain_db: 0.0,
            agc_gate_state: 0,
            wb1_gr_db: 0.0,
            glue_gr_db: 0.0,
            transient_boost_db: 0.0,
            final_limiter_gr_db: 0.0,
            clip_activity_pct: 0.0,
            stereo_correlation: 1.0,
            band_level_db: [-96.0; NUM_BANDS],
            band_comp_db: [0.0; NUM_BANDS],
            band_gate_db: [0.0; NUM_BANDS],
            band_lim_db: [0.0; NUM_BANDS],
            stereo_in_width: [0.0; 5],
            stereo_out_width: [0.0; 5],
            stereo_band_gain_db: [0.0; 5],
            deharsh_gr_db: 0.0,
            output_auto_gain_db: 0.0,
            input_lufs_m: -70.0,
            input_lufs_s: -70.0,
            input_lufs_i: -70.0,
            input_lra_lu: 0.0,
            output_lufs_s: -70.0,
            output_lufs_i: -70.0,
            output_lra_lu: 0.0,
        }
    }
}

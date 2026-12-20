//! Zero-dependency 11-stage 7-band Stream Music Processor core (C-ABI cdylib + Rust rlib).

pub mod biquad;
pub mod fastmath;
pub mod limiter;
pub mod params;
pub mod processor;
pub mod surround;

pub use fastmath::DenormalGuard;
pub use processor::StreamProcessor;
pub use surround::{SurroundProcessor, MAX_SURROUND_CH};

use std::mem::size_of;
use std::slice;

use params::{DspMetrics, DspParams, MeterFrame};

/// Opaque handle returned to C/Python callers.
pub struct DspHandle {
    sample_rate: u32,
    last_params: DspParams,
    inner: StreamProcessor,
    surround: Option<Box<SurroundProcessor>>,
    last_used_surround: bool,
}

/// Return `sizeof(DspParams)` in bytes so Python/C callers can assert exact ABI parity at load time.
#[no_mangle]
pub extern "C" fn dsp_params_size() -> u32 {
    size_of::<DspParams>() as u32
}

/// Return `sizeof(DspMetrics)` in bytes so Python/C callers can assert exact ABI parity at load time.
#[no_mangle]
pub extern "C" fn dsp_metrics_size() -> u32 {
    size_of::<DspMetrics>() as u32
}

/// Create a new stream processor instance for the given sample rate (Hz).
/// Passing `params == null` initializes the default Studio Punch (Focused) configuration.
#[no_mangle]
pub unsafe extern "C" fn dsp_new(sample_rate: u32, params: *const DspParams) -> *mut DspHandle {
    let cfg = if params.is_null() {
        DspParams::default()
    } else {
        *params
    };
    let handle = Box::new(DspHandle {
        sample_rate,
        last_params: cfg,
        inner: StreamProcessor::new(sample_rate, cfg),
        surround: None,
        last_used_surround: false,
    });
    Box::into_raw(handle)
}

/// Free a previously created processor handle. Safe to call with null.
#[no_mangle]
pub unsafe extern "C" fn dsp_free(handle: *mut DspHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Smoothly update DSP parameters on an active processor (zero audio dropouts).
#[no_mangle]
pub unsafe extern "C" fn dsp_update_params(handle: *mut DspHandle, params: *const DspParams) {
    if handle.is_null() || params.is_null() {
        return;
    }
    let h = &mut *handle;
    h.last_params = *params;
    h.inner.update_params(*params);
    if let Some(sur) = h.surround.as_mut() {
        sur.update_params(*params);
    }
}

/// Reset all filter, AGC, stereo, glue, and limiter internal states to silence.
#[no_mangle]
pub unsafe extern "C" fn dsp_reset(handle: *mut DspHandle) {
    if handle.is_null() {
        return;
    }
    let h = &mut *handle;
    h.inner.reset();
    if let Some(sur) = h.surround.as_mut() {
        sur.reset();
    }
}

/// Clear Integrated (I) and Loudness Range (LRA) histograms without resetting audio filters.
#[no_mangle]
pub unsafe extern "C" fn dsp_reset_loudness_meters(handle: *mut DspHandle) {
    if handle.is_null() {
        return;
    }
    let h = &mut *handle;
    h.inner.reset_loudness_meters();
    if let Some(sur) = h.surround.as_mut() {
        sur.reset_loudness_meters();
    }
}

/// Return processing latency in sample frames (identical for mono, stereo, and 3..8ch surround).
#[no_mangle]
pub unsafe extern "C" fn dsp_latency_samples(handle: *const DspHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    (*handle).inner.latency_samples() as u32
}

/// Process `num_frames` of interleaved stereo `f32` samples (`2 * num_frames` floats) in-place.
#[no_mangle]
pub unsafe extern "C" fn dsp_process_interleaved_f32(
    handle: *mut DspHandle,
    samples: *mut f32,
    num_frames: usize,
) {
    if handle.is_null() || samples.is_null() || num_frames == 0 {
        return;
    }
    let Some(total_samples) = num_frames.checked_mul(2) else {
        return;
    };
    if total_samples > (isize::MAX as usize) / size_of::<f32>() {
        return;
    }
    let h = &mut *handle;
    h.last_used_surround = false;
    let slice = slice::from_raw_parts_mut(samples, total_samples);
    h.inner.process_interleaved_f32(slice);
}

/// Process `num_frames` of interleaved `channels`-channel `f32` samples (`channels * num_frames` floats)
/// in-place (`1..=8` channels: mono, stereo, and full gain-linked 3.0..7.1 surround).
#[no_mangle]
pub unsafe extern "C" fn dsp_process_interleaved_f32_ch(
    handle: *mut DspHandle,
    samples: *mut f32,
    num_frames: usize,
    channels: u32,
) {
    let ch = channels as usize;
    if handle.is_null() || samples.is_null() || num_frames == 0 || ch < 1 || ch > MAX_SURROUND_CH {
        return;
    }
    let Some(total_samples) = num_frames.checked_mul(ch) else {
        return;
    };
    if total_samples > (isize::MAX as usize) / size_of::<f32>() {
        return;
    }
    let h = &mut *handle;
    let slice = slice::from_raw_parts_mut(samples, total_samples);
    if ch == 2 {
        h.last_used_surround = false;
        h.inner.process_interleaved_f32(slice);
    } else if ch == 1 {
        h.last_used_surround = false;
        let _guard = DenormalGuard::new();
        for s in slice.iter_mut() {
            let v = *s as f64;
            let (ol, or) = h.inner.process_stereo_sample(v, v);
            *s = (0.5 * (ol + or)) as f32;
        }
    } else {
        let need_new = h
            .surround
            .as_ref()
            .map(|s| s.channels() != ch)
            .unwrap_or(true);
        if need_new {
            h.surround = Some(Box::new(SurroundProcessor::new(
                h.sample_rate,
                ch,
                h.last_params,
            )));
        }
        h.last_used_surround = true;
        if let Some(sur) = h.surround.as_mut() {
            sur.process_interleaved_f32(slice);
        }
    }
}

/// Snapshot current real-time telemetry (RMS, true peak, AGC gain, 7-band GR, glue GR, stereo gains, limiter GR).
#[no_mangle]
pub unsafe extern "C" fn dsp_get_metrics(handle: *const DspHandle, out: *mut DspMetrics) {
    if handle.is_null() || out.is_null() {
        return;
    }
    let h = &*handle;
    *out = if h.last_used_surround {
        h.surround
            .as_ref()
            .map(|s| s.metrics())
            .unwrap_or_else(|| h.inner.metrics())
    } else {
        h.inner.metrics()
    };
}

/// Return `sizeof(MeterFrame)` in bytes for C/C++ AAX callers.
#[no_mangle]
pub extern "C" fn dsp_meter_frame_size() -> u32 {
    size_of::<MeterFrame>() as u32
}

/// Snapshot high-resolution 60 FPS telemetry frame (for native GUI / future AAX C++ wrapper).
#[no_mangle]
pub unsafe extern "C" fn dsp_get_meter_frame(handle: *const DspHandle, out: *mut MeterFrame) {
    if handle.is_null() || out.is_null() {
        return;
    }
    let h = &*handle;
    *out = if h.last_used_surround {
        h.surround
            .as_ref()
            .map(|s| s.meter_frame())
            .unwrap_or_else(|| h.inner.meter_frame())
    } else {
        h.inner.meter_frame()
    };
}

/// Return the default parameter struct (useful for verifying C-ABI struct layout).
#[no_mangle]
pub unsafe extern "C" fn dsp_default_params(out: *mut DspParams) {
    if !out.is_null() {
        *out = DspParams::default();
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::time::Instant;

    use crate::biquad::{Crossover7Band, CROSSOVER_FREQS_HZ, NUM_BANDS};
    use crate::limiter::{
        FinalLimiterClipper, FinalStageControls, Oversampler2xClipper, Oversampler4xClipper,
        OVERSAMPLER_2X_DELAY, OVERSAMPLER_4X_DELAY,
    };
    use crate::params::DspParams;
    use crate::processor::StreamProcessor;

    #[test]
    fn test_7band_lr4_crossover_flat_magnitude_sum() {
        let fs = 44100.0;
        let test_freqs = [
            25.0, 40.0, 60.0, 90.0, 150.0, 240.0, 400.0, 700.0, 1200.0, 2100.0, 3500.0, 6000.0,
            9000.0, 14000.0, 18000.0,
        ];
        for &fc in &test_freqs {
            let mut xo = Crossover7Band::new(fs);
            let warmup = 44100;
            let measure = 22050;
            let mut in_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;

            for n in 0..(warmup + measure) {
                let x = (2.0 * PI * fc * (n as f64) / fs).sin();
                let bands = xo.split(x, x);
                let mut sum = 0.0_f64;
                for b in 0..NUM_BANDS {
                    sum += bands[b].0;
                }
                if n >= warmup {
                    in_sq += x * x;
                    out_sq += sum * sum;
                }
            }
            let gain_db = 10.0 * (out_sq / in_sq).log10();
            assert!(
                gain_db.abs() < 0.01,
                "7-band LR4 crossover sum deviated at {fc} Hz: {gain_db:+.5} dB (crossovers={CROSSOVER_FREQS_HZ:?})"
            );
        }
    }

    #[test]
    fn test_strict_true_peak_ceiling_under_heavy_drive() {
        let fs = 48000;
        let mut p = DspParams::default();
        p.final_drive_db = 6.0;
        p.power_pct = 100.0;
        p.range_pct = 100.0;
        p.deep_bass_db = 8.0;
        p.mid_bass_db = 6.0;
        p.glue_density_pct = 90.0;
        p.clip_vs_limit_pct = 100.0;
        p.output_ceiling_dbtp = -1.0;

        let mut proc = StreamProcessor::new(fs, p);
        let ceiling_lin = 10.0_f64.powf(-1.0 / 20.0) as f32;

        let frames = fs as usize * 2;
        let mut buf = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let burst = if (i % 12000) < 200 { 2.5 } else { 0.8 };
            let l = burst
                * ((2.0 * PI * 55.0 * t).sin()
                    + 0.7 * (2.0 * PI * 440.0 * t).sin()
                    + 0.5 * (2.0 * PI * 5200.0 * t).sin());
            let r = burst
                * ((2.0 * PI * 65.0 * t).sin()
                    + 0.7 * (2.0 * PI * 660.0 * t).sin()
                    + 0.5 * (2.0 * PI * 8500.0 * t).sin());
            buf[i * 2] = l as f32;
            buf[i * 2 + 1] = r as f32;
        }

        proc.process_interleaved_f32(&mut buf);

        let max_sample = buf.iter().fold(0.0_f32, |acc, &v| {
            assert!(v.is_finite(), "Output contained NaN or Inf");
            acc.max(v.abs())
        });
        assert!(
            max_sample <= ceiling_lin + 1e-4,
            "Sample peak {max_sample} exceeded ceiling {ceiling_lin}"
        );
        let m = proc.metrics();
        assert!(
            m.output_true_peak_dbtp <= -0.95,
            "True peak {} dBTP exceeded -1.0 dBTP target",
            m.output_true_peak_dbtp
        );
    }

    #[test]
    fn test_agc_gate_freezes_during_fadeout_and_silence() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.range_pct = 90.0;
        p.agc_max_range_db = 12.0;
        p.agc_freeze_db = -42.0;
        p.agc_gate_slow_db = -30.0;

        let mut proc = StreamProcessor::new(fs, p);

        let mut active = vec![0.0_f32; fs as usize * 3];
        for i in 0..(fs as usize * 3 / 2) {
            let v = (0.178 * (2.0 * PI * 1000.0 * i as f64 / fs as f64).sin()) as f32;
            active[i * 2] = v;
            active[i * 2 + 1] = v;
        }
        proc.process_interleaved_f32(&mut active);
        let gain_before_silence = proc.metrics().agc_gain_db;

        let mut quiet = vec![0.0_f32; fs as usize * 4];
        for i in 0..(fs as usize * 2) {
            let v = (0.00056 * (2.0 * PI * 800.0 * i as f64 / fs as f64).sin()) as f32;
            quiet[i * 2] = v;
            quiet[i * 2 + 1] = v;
        }
        proc.process_interleaved_f32(&mut quiet);
        let gain_after_silence = proc.metrics().agc_gain_db;

        assert!(
            gain_after_silence <= gain_before_silence + 0.5,
            "AGC pumped up during below-gate silence: before={gain_before_silence:.2} dB, after={gain_after_silence:.2} dB"
        );
    }

    #[test]
    fn test_agc_sidechain_hpf_ignores_sub_bass_ducking() {
        let fs = 44100;
        let mut p_flat = DspParams::default();
        p_flat.agc_max_range_db = 12.0;
        p_flat.range_pct = 100.0;
        p_flat.agc_speed_pct = 80.0;
        p_flat.agc_sidechain_hpf_hz = 20.0;

        let mut p_hpf = p_flat;
        p_hpf.agc_sidechain_hpf_hz = 220.0;

        // Loud 45 Hz sub-bass + quiet 1 kHz vocal tone
        let frames = fs as usize * 2;
        let mut buf1 = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let v = (0.55 * (2.0 * PI * 45.0 * t).sin() + 0.08 * (2.0 * PI * 1000.0 * t).sin()) as f32;
            buf1[i * 2] = v;
            buf1[i * 2 + 1] = v;
        }
        let mut buf2 = buf1.clone();

        let mut proc_flat = StreamProcessor::new(fs, p_flat);
        let mut proc_hpf = StreamProcessor::new(fs, p_hpf);
        proc_flat.process_interleaved_f32(&mut buf1);
        proc_hpf.process_interleaved_f32(&mut buf2);

        // With 220 Hz sidechain HPF, the loud 45 Hz sub does NOT duck the AGC nearly as hard
        assert!(
            proc_hpf.metrics().agc_gain_db > proc_flat.metrics().agc_gain_db + 3.0,
            "Sidechain HPF failed to ignore 45 Hz sub: flat={:.2} dB, hpf={:.2} dB",
            proc_flat.metrics().agc_gain_db,
            proc_hpf.metrics().agc_gain_db
        );
    }

    #[test]
    fn test_multiband_stereo_widens_highs_while_tightening_low_mids() {
        let fs = 44100;
        let frames = fs as usize * 2;

        // Signal with identical moderate S/M ratio (0.45) at BOTH 250 Hz (Band 3 Low-Mid)
        // and 5 kHz (Band 6 Brilliance)
        let mut buf = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let m250 = 0.12 * (2.0 * PI * 250.0 * t).sin();
            let s250 = 0.06 * (2.0 * PI * 253.0 * t).sin(); // ratio = 0.50 (wider than Low-Mid target)
            let m5k = 0.08 * (2.0 * PI * 5000.0 * t).sin();
            let s5k = 0.012 * (2.0 * PI * 5020.0 * t).sin(); // ratio = 0.15 (narrower than Brilliance target)
            buf[i * 2] = (m250 + s250 + m5k + s5k) as f32;
            buf[i * 2 + 1] = (m250 - s250 + m5k - s5k) as f32;
        }

        let mut p = DspParams::default();
        p.stereo_width_enabled = 1;
        p.stereo_width_pct = 100.0;
        p.stereo_band_trim_pct = [-40.0, 0.0, 0.0, 35.0]; // tighten Low-Mid, open Highs
        p.stereo_max_boost_db = 8.0;
        p.stereo_max_atten_db = 8.0;

        let mut proc = StreamProcessor::new(fs, p);
        proc.process_interleaved_f32(&mut buf);
        let m = proc.metrics();

        // Band 3 (index 0 in stereo_band_gain_db) attenuated (tightened < 0 dB) while Band 6 (index 3) boosted (> 0 dB)!
        assert!(
            m.stereo_band_gain_db[0] < -1.0,
            "Expected Low-Mid stereo tightening < -1 dB, got {:+.2} dB",
            m.stereo_band_gain_db[0]
        );
        assert!(
            m.stereo_band_gain_db[3] > 1.5,
            "Expected Brilliance stereo widening > +1.5 dB, got {:+.2} dB",
            m.stereo_band_gain_db[3]
        );

        // At 200% Adaptive Width, even a wide 0.70 S/M Low-Mid signal widens cleanly (> +1.0 dB)
        let mut p_wide = DspParams::default();
        p_wide.stereo_width_enabled = 1;
        p_wide.stereo_width_pct = 200.0;
        p_wide.stereo_band_trim_pct = [0.0; 4];
        let mut buf_w = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let m250 = 0.12 * (2.0 * PI * 250.0 * t).sin();
            let s250 = 0.084 * (2.0 * PI * 253.0 * t).sin(); // wide S/M = 0.70
            buf_w[i * 2] = (m250 + s250) as f32;
            buf_w[i * 2 + 1] = (m250 - s250) as f32;
        }
        let mut proc_w = StreamProcessor::new(fs, p_wide);
        proc_w.process_interleaved_f32(&mut buf_w);
        assert!(
            proc_w.metrics().stereo_band_gain_db[0] > 0.8,
            "Expected 200% Adaptive Width to widen even a 0.70 S/M Low-Mid band, got {:+.2} dB",
            proc_w.metrics().stereo_band_gain_db[0]
        );
    }

    #[test]
    fn test_wb2_glue_stage_engages_smoothly() {
        let fs = 44100;
        let frames = fs as usize * 2;
        let mut buf = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let v = (0.35 * (2.0 * PI * 440.0 * t).sin() + 0.20 * (2.0 * PI * 1800.0 * t).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        let mut p = DspParams::default();
        p.glue_density_pct = 85.0;
        let mut proc = StreamProcessor::new(fs, p);
        proc.process_interleaved_f32(&mut buf);
        let glue_gr = proc.metrics().glue_gr_db;
        assert!(
            glue_gr < -0.5,
            "Expected WB2 glue compression GR < -0.5 dB, got {glue_gr:+.2} dB"
        );
    }

    #[test]
    fn test_split_clip_vs_limit_zero_clipping_at_zero_balance() {
        let fs = 48000.0_f64;
        let ceiling = 10.0_f64.powf(-1.0 / 20.0);
        let ctrl_pure_lim = FinalStageControls::compute(fs, true, 3.0, ceiling, 0.4, 0.6, 0.0, 0.0);
        assert!(!ctrl_pure_lim.clip_enabled);

        let mut stage = FinalLimiterClipper::new(fs);
        for n in 0..12000 {
            let x = 0.9 * (2.0 * PI * 440.0 * n as f64 / fs).sin();
            let (yl, _) = stage.process(x, x, &ctrl_pure_lim);
            assert!(yl.abs() <= ceiling + 1e-4);
        }
        assert!(
            stage.clip_samples_window < 0.01,
            "Expected 0% clip activity when clip_vs_limit == 0%, got {}",
            stage.clip_samples_window
        );
    }

    #[test]
    fn test_bypass_passes_signal_cleanly_and_no_nans_on_bad_inputs() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.enabled = 0;
        let mut proc = StreamProcessor::new(fs, p);
        let lat = proc.latency_samples();

        // Feed exact PDC latency + 6 test frames (including NaN, Inf, and extreme finite spikes)
        let mut buf = vec![0.0_f32; (lat + 6) * 2];
        buf[0] = 0.25;
        buf[1] = -0.5;
        buf[2] = f32::NAN;
        buf[3] = f32::INFINITY;
        buf[4] = 0.1;
        buf[5] = -0.1;
        buf[6] = f32::MAX;
        buf[7] = -f32::MAX;
        proc.process_interleaved_f32(&mut buf);

        assert!(buf.iter().all(|v| v.is_finite()));
        assert!(
            (buf[lat * 2] - 0.25).abs() < 1e-5,
            "Expected PDC-aligned dry L=0.25 at frame {lat}, got {}",
            buf[lat * 2]
        );
        assert!(
            (buf[lat * 2 + 1] + 0.5).abs() < 1e-5,
            "Expected PDC-aligned dry R=-0.5 at frame {lat}, got {}",
            buf[lat * 2 + 1]
        );
        assert!((buf[(lat + 1) * 2]).abs() < 1e-5);
        assert!((buf[(lat + 2) * 2] - 0.1).abs() < 1e-5);
        assert!((buf[(lat + 3) * 2] - 100.0).abs() < 1e-3);
    }

    #[test]
    fn test_realtime_cpu_budget_48khz_stereo() {
        let fs = 48000;
        let mut proc = StreamProcessor::new(fs, DspParams::default());
        let frames = fs as usize * 10;
        let mut buf = vec![0.15_f32; frames * 2];
        for i in 0..frames {
            let v = (0.2 * ((i as f64) * 0.05).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = -v;
        }

        let start = Instant::now();
        proc.process_interleaved_f32(&mut buf);
        let elapsed = start.elapsed().as_secs_f64();
        let realtime_ratio = elapsed / 10.0;
        eprintln!(
            "Stream engine processed 10.0s @ 48kHz stereo in {:.3}s ({:.2}% single-core CPU)",
            elapsed,
            realtime_ratio * 100.0
        );
        assert!(
            realtime_ratio < 0.8,
            "Processing too slow: {:.1}% of real-time",
            realtime_ratio * 100.0
        );
    }

    #[test]
    fn test_bass_clipper_zero_notch_around_130_150hz_when_not_clipping() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.agc_enabled = 0;
        p.range_pct = 0.0;
        p.power_pct = 0.0;
        p.deep_bass_db = 0.0;
        p.mid_bass_db = 0.0;
        p.presence_db = 0.0;
        p.highs_db = 0.0;
        p.bass_warmth_pct = 0.0;
        p.wb1_density_pct = 0.0;
        p.glue_density_pct = 0.0;
        p.transient_restore_pct = 0.0;
        p.final_treble_db = 0.0;
        p.stereo_width_enabled = 0;
        p.bass_mono_enabled = 0;
        p.final_drive_db = 2.0;
        p.bass_clip_pct = 85.0;
        p.band_trim_db = [0.0; NUM_BANDS];

        let measure_freq = |hz: f64| -> f64 {
            let mut proc = StreamProcessor::new(fs, p);
            let warmup = fs as usize;
            let meas = fs as usize / 2;
            let mut buf = vec![0.0_f32; (warmup + meas) * 2];
            for i in 0..(warmup + meas) {
                let v = (0.05 * (2.0 * PI * hz * i as f64 / fs as f64).sin()) as f32;
                buf[i * 2] = v;
                buf[i * 2 + 1] = v;
            }
            proc.process_interleaved_f32(&mut buf);
            let mut sum_sq = 0.0_f64;
            for i in warmup..(warmup + meas) {
                let v = buf[i * 2] as f64;
                sum_sq += v * v;
            }
            10.0 * (sum_sq / meas as f64).log10()
        };

        let ref_db = measure_freq(400.0);
        for &hz in &[80.0, 120.0, 130.0, 140.0, 150.0, 160.0, 200.0] {
            let db = measure_freq(hz);
            let delta = db - ref_db;
            assert!(
                delta.abs() < 0.35,
                "Unexpected bass clipper notch/bump at {hz} Hz: {delta:+.3} dB"
            );
        }
    }

    #[test]
    fn test_final_clipper_flat_high_frequency_response() {
        for &(fs, test_freqs) in &[
            (44100.0_f64, &[1000.0_f64, 15000.0, 18000.0, 19000.0][..]),
            (48000.0_f64, &[1000.0_f64, 15000.0, 18000.0, 19000.0, 20000.0][..]),
        ] {
            let ceiling = 10.0_f64.powf(-1.0 / 20.0);
            let ctrl = FinalStageControls::compute(fs, true, 2.0, ceiling, 0.4, 0.7, 0.55, 0.50);
            assert!(ctrl.clip_enabled);

            let measure_hf = |hz: f64| -> f64 {
                let mut stage = FinalLimiterClipper::new(fs);
                let warmup = 4096;
                let meas = 8192;
                let mut in_sq = 0.0_f64;
                let mut out_sq = 0.0_f64;
                for n in 0..(warmup + meas) {
                    let x = 0.1 * (2.0 * PI * hz * n as f64 / fs).sin();
                    let (yl, _) = stage.process(x, x, &ctrl);
                    if n >= warmup {
                        in_sq += (x * ctrl.drive_lin).powi(2);
                        out_sq += yl * yl;
                    }
                }
                10.0 * (out_sq / in_sq).log10()
            };

            let ref_db = measure_hf(1000.0);
            for &hz in test_freqs {
                let delta = measure_hf(hz) - ref_db;
                assert!(
                    delta.abs() < 0.25,
                    "Final clipper rolled off HF at {hz} Hz (fs={fs}): {delta:+.3} dB"
                );
            }
        }
    }

    #[test]
    fn test_lookahead_limiter_smooth_ramp_no_gain_step() {
        let fs = 48000.0_f64;
        let ceiling = 10.0_f64.powf(-1.0 / 20.0);
        let ctrl = FinalStageControls::compute(fs, true, -3.0, ceiling, 0.5, 0.7, 0.0, 0.0);
        assert!(!ctrl.clip_enabled);

        let mut stage = FinalLimiterClipper::new(fs);
        let mut prev_gr = 1.0_f64;
        let mut max_step = 0.0_f64;
        let mut max_out = 0.0_f64;

        for n in 0..24000 {
            let amp = if (9600..10200).contains(&n) { 4.0 } else { 0.1 };
            let x = amp * (2.0 * PI * 440.0 * n as f64 / fs).sin();
            let (yl, yr) = stage.process(x, x, &ctrl);
            let gr = stage.last_gr_lin;
            let step = (gr - prev_gr).abs();
            if step > max_step {
                max_step = step;
            }
            prev_gr = gr;
            max_out = max_out.max(yl.abs().max(yr.abs()));
        }

        assert!(
            max_step < 0.015,
            "Limiter stepped gain abruptly instead of ramping smoothly: max_step={max_step:.5}"
        );
        assert!(
            max_out <= ceiling + 1e-4,
            "Limiter overshot ceiling: max_out={max_out:.4} > ceiling={ceiling:.4}"
        );
    }

    #[test]
    fn test_agc_bypass_holds_zero_db_gain() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.agc_enabled = 0;
        p.range_pct = 90.0;
        let mut proc = StreamProcessor::new(fs, p);

        let mut buf = vec![0.0_f32; fs as usize * 4];
        for i in 0..(fs as usize * 2) {
            let v = (0.0316 * (2.0 * PI * 440.0 * i as f64 / fs as f64).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        proc.process_interleaved_f32(&mut buf);
        let agc_db = proc.metrics().agc_gain_db;
        assert!(
            agc_db.abs() < 0.01,
            "Expected 0.0 dB AGC gain when agc_enabled=0, got {agc_db:+.3} dB"
        );
    }

    #[test]
    fn test_agc_max_range_limit_strictly_caps_boost() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.agc_enabled = 1;
        p.range_pct = 100.0;
        p.agc_max_range_db = 3.0;
        p.agc_speed_pct = 85.0;
        p.agc_gate_slow_db = -40.0;
        let mut proc = StreamProcessor::new(fs, p);

        let mut buf = vec![0.0_f32; fs as usize * 8];
        for i in 0..(fs as usize * 4) {
            let v = (0.016 * (2.0 * PI * 440.0 * i as f64 / fs as f64).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        proc.process_interleaved_f32(&mut buf);
        let agc_db = proc.metrics().agc_gain_db;
        assert!(
            agc_db > 1.5 && agc_db <= 3.05,
            "Expected AGC gain capped at <= +3.0 dB, got {agc_db:+.3} dB"
        );
    }

    #[test]
    fn test_mono_bass_independent_cutoff_and_off_toggle() {
        let fs = 44100;
        let frames = fs as usize;
        let make_sig = |hz: f64| -> Vec<f32> {
            let mut b = vec![0.0_f32; frames * 2];
            for i in 0..frames {
                let s = (0.12 * (2.0 * PI * hz * i as f64 / fs as f64).sin()) as f32;
                b[i * 2] = s;
                b[i * 2 + 1] = -s;
            }
            b
        };
        let side_rms = |buf: &[f32]| -> f64 {
            let start = frames / 2;
            let mut sq = 0.0_f64;
            for i in start..frames {
                let s = 0.5 * (buf[i * 2] as f64 - buf[i * 2 + 1] as f64);
                sq += s * s;
            }
            (sq / (frames - start) as f64).sqrt()
        };

        let mut p_on = DspParams::default();
        p_on.range_pct = 0.0;
        p_on.power_pct = 0.0;
        p_on.stereo_width_enabled = 0;
        p_on.bass_mono_enabled = 1;
        p_on.bass_mono_freq_hz = 180.0;

        let mut p_off = p_on;
        p_off.bass_mono_enabled = 0;

        let mut b90_on = make_sig(90.0);
        let mut b90_off = make_sig(90.0);
        let mut b600_on = make_sig(600.0);
        let mut b600_off = make_sig(600.0);

        StreamProcessor::new(fs, p_on).process_interleaved_f32(&mut b90_on);
        StreamProcessor::new(fs, p_off).process_interleaved_f32(&mut b90_off);
        StreamProcessor::new(fs, p_on).process_interleaved_f32(&mut b600_on);
        StreamProcessor::new(fs, p_off).process_interleaved_f32(&mut b600_off);

        assert!(side_rms(&b90_on) < side_rms(&b90_off) * 0.12);
        assert!(side_rms(&b600_on) > side_rms(&b600_off) * 0.90);
    }

    #[test]
    fn test_oversampler_4x_exact_integer_group_delay() {
        let mut os = Oversampler4xClipper::new();
        let mut peak_idx = 0usize;
        let mut peak_val = 0.0_f64;
        let mut out = Vec::with_capacity(96);
        for n in 0..96 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let (yl, _, _) = os.process_clip(x, x, 10.0, 9.0, 1.0, false);
            out.push(yl);
            if yl.abs() > peak_val {
                peak_val = yl.abs();
                peak_idx = n;
            }
        }
        assert_eq!(
            peak_idx, OVERSAMPLER_4X_DELAY,
            "Oversampler4x impulse peak landed at {peak_idx} instead of exact integer {OVERSAMPLER_4X_DELAY}"
        );
        // Ideal band-limited impulse through a 0.97-Nyquist anti-aliasing half-band FIR has peak ~0.969
        assert!(
            peak_val > 0.95 && peak_val <= 1.01,
            "Oversampler4x impulse peak amplitude was {peak_val:.5}"
        );

        let mut os2 = Oversampler2xClipper::new();
        let mut p2_idx = 0usize;
        let mut p2_val = 0.0_f64;
        for n in 0..32 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let (yl, _, _) = os2.process_clip(x, x, 10.0, 9.0, 1.0, false);
            if yl.abs() > p2_val {
                p2_val = yl.abs();
                p2_idx = n;
            }
        }
        assert_eq!(
            p2_idx, OVERSAMPLER_2X_DELAY,
            "Oversampler2x impulse peak landed at {p2_idx} instead of exact integer {OVERSAMPLER_2X_DELAY}"
        );
    }

    #[test]
    fn test_smpte_two_tone_imd_60hz_7khz_stays_ultra_clean_at_plus_6db_drive() {
        // Standard 4:1 two-tone IMD test: 60 Hz + 7 kHz at -6 dBFS combined peak, measured over
        // last 2 s of 6 s @ 48 kHz. Summed sideband energy at 7 kHz ± {60, 120, 180, 240} Hz re 7 kHz.
        let fs = 48000_usize;
        let total_frames = fs * 6;
        let meas_frames = fs * 2;
        let start = total_frames - meas_frames;

        let measure_imd_db = |label: &str, p: DspParams| -> f64 {
            let mut proc = StreamProcessor::new(fs as u32, p);
            let mut buf = vec![0.0_f32; total_frames * 2];
            // 4:1 amplitude ratio scaled to -6 dBFS combined peak (~0.5012)
            let a_60 = 0.40095;
            let a_7k = 0.10024;
            for i in 0..total_frames {
                let t = i as f64 / fs as f64;
                let v = (a_60 * (2.0 * PI * 60.0 * t).sin() + a_7k * (2.0 * PI * 7000.0 * t).sin())
                    as f32;
                buf[i * 2] = v;
                buf[i * 2 + 1] = v;
            }
            proc.process_interleaved_f32(&mut buf);
            let m = proc.metrics();

            let bin_pwr = |freq_hz: f64| -> f64 {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let w = 2.0 * PI * freq_hz / fs as f64;
                for i in 0..meas_frames {
                    let s = buf[(start + i) * 2] as f64;
                    let ang = w * i as f64;
                    re += s * ang.cos();
                    im -= s * ang.sin();
                }
                re * re + im * im
            };

            let p_carrier = bin_pwr(7000.0).max(1e-24);
            let mut p_sidebands = 0.0_f64;
            let mut sbs = [0.0_f64; 4];
            for (k, &df) in [60.0, 120.0, 180.0, 240.0].iter().enumerate() {
                let ps = bin_pwr(7000.0 - df) + bin_pwr(7000.0 + df);
                sbs[k] = 10.0 * (ps / p_carrier).max(1e-20).log10();
                p_sidebands += ps;
            }
            let tot = 10.0 * (p_sidebands / p_carrier).max(1e-20).log10();
            eprintln!(
                "{label:24} | TOT={tot:+6.1} | ±60={:+5.1} ±120={:+5.1} ±180={:+5.1} ±240={:+5.1} | limGR={:+5.2} clip={:4.1}% wb1={:+5.2} wb2={:+5.2}",
                sbs[0], sbs[1], sbs[2], sbs[3], m.final_limiter_gr_db, m.clip_activity_pct, m.wb1_gr_db, m.glue_gr_db
            );
            tot
        };

        let mut p_drive6 = DspParams::default();
        p_drive6.final_drive_db = 6.0;
        let imd_drive6 = measure_imd_db("+6dB default", p_drive6);

        let mut p_noclip = p_drive6;
        p_noclip.clip_vs_limit_pct = 0.0;
        let imd_noclip = measure_imd_db("+6dB clip=0", p_noclip);

        let mut p_clip100 = DspParams::default();
        p_clip100.final_drive_db = 6.0;
        p_clip100.clip_vs_limit_pct = 100.0;
        let imd_clip100 = measure_imd_db("+6dB clip=100", p_clip100);

        eprintln!(
            "SMPTE 60Hz+7kHz IMD: +6dB={imd_drive6:+.1} dB, +6dB/clip=0={imd_noclip:+.1} dB, +6dB/clip=100={imd_clip100:+.1} dB"
        );
        assert!(
            imd_drive6 < -70.0,
            "Expected +6 dB drive IMD < -70 dB, got {imd_drive6:+.1} dB"
        );
        assert!(
            imd_noclip < -70.0,
            "Expected +6 dB pure-limiter IMD < -70 dB, got {imd_noclip:+.1} dB"
        );
        assert!(
            imd_clip100 < -70.0,
            "Expected +6 dB & clip=100% IMD < -70 dB, got {imd_clip100:+.1} dB"
        );
    }

    #[test]
    fn test_noise_gate_preserves_quiet_band7_air_down_to_minus_62dbfs() {
        let fs = 48000;
        let mut p_ng = DspParams::default();
        p_ng.noise_gate_depth_db = 12.0;
        p_ng.noise_gate_thresh_db = -74.0; // Band 7 gates at -80 dBFS
        p_ng.agc_enabled = 0;
        p_ng.wb1_density_pct = 0.0;
        p_ng.glue_density_pct = 0.0;
        p_ng.transient_restore_pct = 0.0;

        let mut p_no_ng = p_ng;
        p_no_ng.noise_gate_depth_db = 0.0;

        // Quiet -62 dBFS 12 kHz cymbal/air tail (previously gated by -56 dBFS threshold in v2!)
        let frames = fs as usize;
        let amp = 10.0_f64.powf(-62.0 / 20.0) * std::f64::consts::SQRT_2;
        let mut b1 = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let v = (amp * (2.0 * PI * 12000.0 * i as f64 / fs as f64).sin()) as f32;
            b1[i * 2] = v;
            b1[i * 2 + 1] = v;
        }
        let mut b2 = b1.clone();
        StreamProcessor::new(fs, p_ng).process_interleaved_f32(&mut b1);
        StreamProcessor::new(fs, p_no_ng).process_interleaved_f32(&mut b2);

        let rms = |b: &[f32]| -> f64 {
            let s = frames / 2;
            let sq: f64 = b[s * 2..].iter().map(|&x| (x as f64) * (x as f64)).sum();
            (sq / ((frames - s) * 2) as f64).sqrt()
        };
        let delta_db = 20.0 * (rms(&b1) / rms(&b2).max(1e-12)).log10();
        assert!(
            delta_db.abs() < 0.25,
            "Quiet -62 dBFS 12 kHz air was unexpectedly gated: {delta_db:+.2} dB"
        );
    }

    #[test]
    fn test_wb1_glue_and_two_band_agc_and_transient_restorer() {
        let fs = 48000;
        let frames = fs as usize * 3;
        // Brickwalled low-crest pulsed signal (steady bed + sharp periodic drum hits)
        let mut buf = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let phase = t % 0.4;
            let env = if phase < 0.015 { 0.45 } else { 0.20 };
            let v = (env
                * (0.65 * (2.0 * PI * 70.0 * t).sin()
                    + 0.45 * (2.0 * PI * 900.0 * t).sin()
                    + 0.25 * (2.0 * PI * 5000.0 * t).sin())) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }

        let mut p = DspParams::default();
        p.transient_restore_pct = 80.0;
        p.wb1_density_pct = 75.0;
        p.agc_bass_coupling_pct = 30.0;
        p.agc_max_range_db = 10.0;
        let mut proc = StreamProcessor::new(fs, p);
        proc.process_interleaved_f32(&mut buf);
        let m = proc.metrics();

        assert!(
            m.transient_boost_db > 0.3,
            "Expected transient restorer boost > 0.3 dB on pulsed hits, got {:+.2} dB",
            m.transient_boost_db
        );
        assert!(
            m.wb1_gr_db < -0.5,
            "Expected WB1 pre-multiband glue GR < -0.5 dB, got {:+.2} dB",
            m.wb1_gr_db
        );
        assert!(m.agc_bass_gain_db.is_finite());
    }

    #[test]
    fn test_post_clipper_treble_trim_shapes_highs_without_ceiling_overshoot() {
        let fs = 48000;
        let frames = fs as usize;
        let make_10k = |amp: f64| -> Vec<f32> {
            let mut b = vec![0.0_f32; frames * 2];
            for i in 0..frames {
                let v = (amp * (2.0 * PI * 10000.0 * i as f64 / fs as f64).sin()) as f32;
                b[i * 2] = v;
                b[i * 2 + 1] = v;
            }
            b
        };

        let mut p_cut = DspParams::default();
        p_cut.final_treble_db = -4.0;
        let mut p_boost = DspParams::default();
        p_boost.final_treble_db = 4.0;
        p_boost.final_drive_db = 4.0;

        let mut b_cut = make_10k(0.25);
        let mut b_boost = make_10k(0.25);
        let mut proc_cut = StreamProcessor::new(fs, p_cut);
        let mut proc_boost = StreamProcessor::new(fs, p_boost);
        proc_cut.process_interleaved_f32(&mut b_cut);
        proc_boost.process_interleaved_f32(&mut b_boost);

        let rms = |b: &[f32]| -> f64 {
            let s = frames / 2;
            let sq: f64 = b[s * 2..].iter().map(|&x| (x as f64) * (x as f64)).sum();
            (sq / ((frames - s) * 2) as f64).sqrt()
        };
        assert!(rms(&b_cut) < rms(&b_boost) * 0.72);
        assert!(
            proc_boost.metrics().output_true_peak_dbtp <= -0.95,
            "Positive final_treble_db overshot -1.0 dBTP ceiling: {:.2}",
            proc_boost.metrics().output_true_peak_dbtp
        );
    }

    #[test]
    fn test_v31_midband_imd_highs_dip_and_ccif_18khz() {
        let fs = 48000_usize;

        // 1. 300 Hz + 1.8 kHz (4:1 @ -6 dBFS) at +6 dB drive & 100% clip balance
        let total = fs * 6;
        let meas = fs * 2;
        let start = total - meas;
        let mut p = DspParams::default();
        p.final_drive_db = 6.0;
        p.clip_vs_limit_pct = 100.0;
        let mut buf = vec![0.0_f32; total * 2];
        for i in 0..total {
            let t = i as f64 / fs as f64;
            let v = (0.40095 * (2.0 * PI * 300.0 * t).sin()
                + 0.10024 * (2.0 * PI * 1800.0 * t).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        StreamProcessor::new(fs as u32, p).process_interleaved_f32(&mut buf);
        let bin_pwr = |data: &[f32], s0: usize, n: usize, hz: f64| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let w = 2.0 * PI * hz / fs as f64;
            for i in 0..n {
                let s = data[(s0 + i) * 2] as f64;
                let ang = w * i as f64;
                re += s * ang.cos();
                im -= s * ang.sin();
            }
            re * re + im * im
        };
        let p_1800 = bin_pwr(&buf, start, meas, 1800.0).max(1e-24);
        let mut sb_mid = 0.0_f64;
        for &df in &[300.0, 600.0, 900.0, 1200.0] {
            sb_mid += bin_pwr(&buf, start, meas, 1800.0 - df)
                + bin_pwr(&buf, start, meas, 1800.0 + df);
        }
        let mid_imd_db = 10.0 * (sb_mid / p_1800).max(1e-20).log10();

        // 2. Highs dip: steady 7 kHz while -4 dBFS 60 Hz burst switches on/off at +6 dB drive
        let mut p_dip = DspParams::default();
        p_dip.final_drive_db = 6.0;
        let n_dip = fs * 8;
        let mut b_dip = vec![0.0_f32; n_dip * 2];
        let b_amp = 10.0_f64.powf(-4.0 / 20.0);
        for i in 0..n_dip {
            let t = i as f64 / fs as f64;
            let burst = if (t % 2.0) >= 1.0 {
                b_amp * (2.0 * PI * 60.0 * t).sin()
            } else {
                0.0
            };
            let v = (burst + 0.08 * (2.0 * PI * 7000.0 * t).sin()) as f32;
            b_dip[i * 2] = v;
            b_dip[i * 2 + 1] = v;
        }
        StreamProcessor::new(fs as u32, p_dip).process_interleaved_f32(&mut b_dip);
        let p_off = bin_pwr(&b_dip, (4.3 * fs as f64) as usize, (0.6 * fs as f64) as usize, 7000.0);
        let p_on = bin_pwr(&b_dip, (5.3 * fs as f64) as usize, (0.6 * fs as f64) as usize, 7000.0);
        let highs_dip_db = 10.0 * (p_off / p_on.max(1e-24)).log10();

        // 3. CCIF 19 + 20 kHz -> 18 kHz product
        let n_ccif = fs * 4;
        let mut b_ccif = vec![0.0_f32; n_ccif * 2];
        for i in 0..n_ccif {
            let t = i as f64 / fs as f64;
            let v = (0.15 * (2.0 * PI * 19000.0 * t).sin()
                + 0.15 * (2.0 * PI * 20000.0 * t).sin()) as f32;
            b_ccif[i * 2] = v;
            b_ccif[i * 2 + 1] = v;
        }
        StreamProcessor::new(fs as u32, DspParams::default()).process_interleaved_f32(&mut b_ccif);
        let p_19k = bin_pwr(&b_ccif, fs * 2, fs * 2, 19000.0).max(1e-24);
        let p_18k = bin_pwr(&b_ccif, fs * 2, fs * 2, 18000.0);
        let ccif_18k_db = 10.0 * (p_18k / p_19k).max(1e-20).log10();

        eprintln!(
            "Mid-band/HF metrics: 300+1.8k IMD(+6/100)={mid_imd_db:+.1} dB | HighsDip(+6)={highs_dip_db:.2} dB | CCIF 18k={ccif_18k_db:+.1} dB"
        );
        assert!(
            mid_imd_db < -50.0,
            "Expected 300+1.8k IMD < -50 dB at +6dB/100% clip (was -17.6 dB in v2, -29.8 dB in v3), got {mid_imd_db:+.1} dB"
        );
        assert!(
            highs_dip_db.abs() < 0.8,
            "Expected bass-induced highs dip < 0.8 dB at +6dB drive (was 4.8 dB in v3), got {highs_dip_db:.2} dB"
        );
        assert!(
            ccif_18k_db < -70.0,
            "Expected CCIF 18 kHz product < -70 dB (was -40.6 dB in v3), got {ccif_18k_db:+.1} dB"
        );
    }

    #[test]
    fn test_v32_monotonic_drive_intraband_imd_burst_dip_and_bass_impact_punch() {
        let fs = 48000_usize;

        // 1. Final drive monotonicity (0..+6 dB) on broadband pseudo-pink noise at clip=48% & clip=100%
        let n_pink = fs * 5;
        let mut pink = vec![0.0_f32; n_pink * 2];
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) = (0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n_pink {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let w = ((seed >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0;
            // Paul Kellet pink filter
            b0 = 0.99886 * b0 + w * 0.0555179;
            b1 = 0.99332 * b1 + w * 0.0750759;
            b2 = 0.96900 * b2 + w * 0.1538520;
            b3 = 0.86650 * b3 + w * 0.3104856;
            b4 = 0.55000 * b4 + w * 0.5329522;
            b5 = -0.7616 * b5 - w * 0.0168980;
            let p = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.032;
            b6 = w * 0.115926;
            pink[i * 2] = p as f32;
            pink[i * 2 + 1] = p as f32;
        }
        for &clip_pct in &[48.0_f32, 100.0_f32] {
            let mut prev_rms_db = -99.0_f64;
            for &drv in &[0.0_f32, 2.0, 4.0, 5.0, 6.0] {
                let mut p = DspParams::default();
                p.final_drive_db = drv;
                p.clip_vs_limit_pct = clip_pct;
                let mut buf = pink.clone();
                let mut proc = StreamProcessor::new(fs as u32, p);
                proc.process_interleaved_f32(&mut buf);
                let tail = &buf[(fs * 2 * 2)..];
                let sq: f64 = tail.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let rms_db = 10.0 * (sq / tail.len() as f64).max(1e-18).log10();
                assert!(
                    rms_db >= prev_rms_db - 0.05,
                    "Final drive turned down at clip={clip_pct}% drive=+{drv} dB: {rms_db:.2} < {prev_rms_db:.2} dBFS"
                );
                assert!(
                    proc.metrics().output_true_peak_dbtp <= -0.95,
                    "True peak exceeded -1.0 dBTP at clip={clip_pct}% drive=+{drv}: {:.2}",
                    proc.metrics().output_true_peak_dbtp
                );
                prev_rms_db = rms_db;
            }
        }

        // 2. Intra-band two-tone IMD (1 + 2.4 kHz and 300 + 800 Hz at +6 dB / clip=100% & default)
        let bin_pwr = |data: &[f32], s0: usize, n: usize, hz: f64| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let w = 2.0 * PI * hz / fs as f64;
            for i in 0..n {
                let s = data[(s0 + i) * 2] as f64;
                let ang = w * i as f64;
                re += s * ang.cos();
                im -= s * ang.sin();
            }
            re * re + im * im
        };
        let measure_pair = |f1: f64, f2: f64, clip_pct: f32| -> f64 {
            let total = fs * 6;
            let meas = fs * 2;
            let start = total - meas;
            let mut p = DspParams::default();
            p.final_drive_db = 6.0;
            p.clip_vs_limit_pct = clip_pct;
            let mut buf = vec![0.0_f32; total * 2];
            for i in 0..total {
                let t = i as f64 / fs as f64;
                let v = (0.40095 * (2.0 * PI * f1 * t).sin()
                    + 0.10024 * (2.0 * PI * f2 * t).sin()) as f32;
                buf[i * 2] = v;
                buf[i * 2 + 1] = v;
            }
            StreamProcessor::new(fs as u32, p).process_interleaved_f32(&mut buf);
            let p2 = bin_pwr(&buf, start, meas, f2).max(1e-24);
            let mut sb = 0.0_f64;
            for k in 1..=4 {
                for &hz in &[f2 - (k as f64) * f1, f2 + (k as f64) * f1] {
                    if hz > 20.0 && hz < (fs as f64) * 0.48 && (hz - f1).abs() > 10.0 && (hz - f2).abs() > 10.0 {
                        sb += bin_pwr(&buf, start, meas, hz);
                    }
                }
            }
            10.0 * (sb / p2).max(1e-20).log10()
        };
        let imd_1_24 = measure_pair(1000.0, 2400.0, 100.0);
        let imd_300_800_def = measure_pair(300.0, 800.0, 48.0);
        let imd_300_800_100 = measure_pair(300.0, 800.0, 100.0);
        assert!(imd_1_24 < -65.0, "1 + 2.4 kHz (+6/100) IMD too high: {imd_1_24:+.1} dB");
        assert!(imd_300_800_def < -65.0, "300 + 800 Hz (+6/default) IMD too high: {imd_300_800_def:+.1} dB");
        assert!(imd_300_800_100 < -65.0, "300 + 800 Hz (+6/100) IMD too high: {imd_300_800_100:+.1} dB");

        // 3. Fast 250 ms -4 dBFS 60 Hz burst under steady -20 dBFS 7 kHz tone (full chain, +6 dB drive)
        let n_dip = fs * 6;
        let mut b_dip = vec![0.0_f32; n_dip * 2];
        let a60 = 10.0_f64.powf(-4.0 / 20.0);
        let a7k = 10.0_f64.powf(-20.0 / 20.0);
        for i in 0..n_dip {
            let t = i as f64 / fs as f64;
            let burst = if (t % 0.5) >= 0.25 { a60 * (2.0 * PI * 60.0 * t).sin() } else { 0.0 };
            let v = (burst + a7k * (2.0 * PI * 7000.0 * t).sin()) as f32;
            b_dip[i * 2] = v;
            b_dip[i * 2 + 1] = v;
        }
        let mut p_dip = DspParams::default();
        p_dip.final_drive_db = 6.0;
        StreamProcessor::new(fs as u32, p_dip).process_interleaved_f32(&mut b_dip);
        let win = fs / 40; // 25 ms windows
        let mut min_db = 999.0_f64;
        let mut max_db = -999.0_f64;
        let mut idx = fs * 2;
        while idx + win <= fs * 5 + fs / 2 {
            let p7 = bin_pwr(&b_dip, idx, win, 7000.0).max(1e-24);
            let db = 10.0 * p7.log10();
            min_db = min_db.min(db);
            max_db = max_db.max(db);
            idx += win;
        }
        let burst_swing_db = max_db - min_db;
        assert!(
            burst_swing_db < 0.9,
            "250 ms 60 Hz burst dipped steady 7 kHz too much at +6 dB: {burst_swing_db:.2} dB"
        );

        // 4. Bass Impact (40-100 Hz) & Bass Punch (75-185 Hz) boost kick transients cleanly
        let n_k = fs * 3;
        let mut kick_src = vec![0.0_f32; n_k * 2];
        for i in 0..n_k {
            let t = i as f64 / fs as f64;
            let env = (-((t % 0.5) / 0.035)).exp();
            let v = (0.22 * env * ((2.0 * PI * 60.0 * t).sin() + 0.7 * (2.0 * PI * 115.0 * t).sin())) as f32;
            kick_src[i * 2] = v;
            kick_src[i * 2 + 1] = v;
        }
        let mut p_base = DspParams::default();
        p_base.agc_enabled = 0;
        p_base.power_pct = 0.0;
        p_base.range_pct = 0.0;
        p_base.wb1_density_pct = 0.0;
        p_base.glue_density_pct = 0.0;
        p_base.transient_restore_pct = 0.0;
        p_base.final_drive_db = -3.0;
        p_base.bass_impact_pct = 0.0;
        p_base.bass_punch_pct = 0.0;
        let mut p_imp = p_base;
        p_imp.bass_impact_pct = 100.0;
        let mut p_pun = p_base;
        p_pun.bass_punch_pct = 100.0;

        let mut b_base = kick_src.clone();
        let mut b_imp = kick_src.clone();
        let mut b_pun = kick_src;
        StreamProcessor::new(fs as u32, p_base).process_interleaved_f32(&mut b_base);
        StreamProcessor::new(fs as u32, p_imp).process_interleaved_f32(&mut b_imp);
        StreamProcessor::new(fs as u32, p_pun).process_interleaved_f32(&mut b_pun);

        let rms_tail = |b: &[f32]| -> f64 {
            let sl = &b[fs * 2..];
            (sl.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / sl.len() as f64).sqrt()
        };
        let imp_gain_db = 20.0 * (rms_tail(&b_imp) / rms_tail(&b_base)).log10();
        let pun_gain_db = 20.0 * (rms_tail(&b_pun) / rms_tail(&b_base)).log10();
        eprintln!(
            "Final-stage metrics: 1+2.4k={imd_1_24:+.1} dB | 300+800(def/100)={imd_300_800_def:+.1}/{imd_300_800_100:+.1} dB | 250msDip(+6)={burst_swing_db:.2} dB | Impact={imp_gain_db:+.2} dB Punch={pun_gain_db:+.2} dB"
        );
        assert!(imp_gain_db > 1.0, "Bass impact failed to boost kick transients: {imp_gain_db:+.2} dB");
        assert!(pun_gain_db > 0.8, "Bass punch failed to boost kick transients: {pun_gain_db:+.2} dB");
    }

    #[test]
    fn test_meter_frame_gate_telemetry() {
        let fs = 48000;
        let mut gp = DspParams::default();
        gp.noise_gate_depth_db = 12.0;
        gp.noise_gate_thresh_db = -55.0;
        let mut proc = StreamProcessor::new(fs, gp);
        for _ in 0..(fs / 2) {
            proc.process_stereo_sample(1e-5, 1e-5);
        }
        let mf_quiet = proc.meter_frame();
        assert!(
            mf_quiet.band_gate_db[0] < -2.0,
            "Expected downward gate telemetry on near-silence, got {:?}",
            mf_quiet.band_gate_db
        );
        assert_eq!(mf_quiet.agc_gate_state, 3);
    }

    #[test]
    fn test_custom_crossovers_dedicated_deesser_and_transient_toggle() {
        // 1. Non-overlapping crossover guard guarantees strict monotonic spacing
        let scrambled = crate::params::sanitize_crossovers([115.0, 85.0, 220.0, 2500.0, 1800.0, 5000.0]);
        for i in 1..6 {
            assert!(
                scrambled[i] >= scrambled[i - 1] * (crate::params::CROSSOVER_MIN_RATIO - 1e-4),
                "Crossover overlap at index {i}: {:?}",
                scrambled
            );
        }

        // 2. Live shifted Crossover7Band preserves flat 0.000 dB magnitude sum across spectrum
        let fs = 48000.0;
        let custom_xo = [45.0, 110.0, 320.0, 950.0, 2900.0, 7800.0];
        let mut xo = Crossover7Band::new(fs);
        xo.set_freqs(fs, custom_xo);
        for &fc in &[30.0, 75.0, 200.0, 550.0, 1600.0, 4800.0, 12000.0] {
            xo.reset();
            let mut in_sq = 0.0;
            let mut out_sq = 0.0;
            for n in 0..32000 {
                let x = (2.0 * PI * fc * (n as f64) / fs).sin();
                let bands = xo.split(x, x);
                let sum: f64 = bands.iter().map(|b| b.0).sum();
                if n >= 16000 {
                    in_sq += x * x;
                    out_sq += sum * sum;
                }
            }
            let err_db = 10.0 * (out_sq / in_sq).log10();
            assert!(
                err_db.abs() < 0.02,
                "Shifted 7-band crossover sum deviated {err_db:+.4} dB at {fc} Hz"
            );
        }

        // 3. De-Harsh On/Off toggle actively limits Band 6/7 harshness when on and bypasses cleanly when off
        let mut p_on = DspParams::default();
        p_on.agc_enabled = 0;
        p_on.deharsh_enabled = 1;
        p_on.hf_limit_db = 10.0;
        p_on.deharsh_speed_pct = 75.0;

        let mut p_off = p_on;
        p_off.deharsh_enabled = 0;

        let mut proc_on = StreamProcessor::new(48000, p_on);
        let mut proc_off = StreamProcessor::new(48000, p_off);
        for n in 0..24000 {
            let t = n as f64 / fs;
            let s = 0.55 * (2.0 * PI * 6500.0 * t).sin();
            proc_on.process_stereo_sample(s, s);
            proc_off.process_stereo_sample(s, s);
        }
        let mf_on = proc_on.meter_frame();
        let mf_off = proc_off.meter_frame();
        assert!(
            mf_on.deharsh_gr_db < -1.5,
            "Expected active De-Harsh limiting on hot 6.5 kHz, got {:.2} dB",
            mf_on.deharsh_gr_db
        );
        assert!(
            mf_off.deharsh_gr_db.abs() < 0.05,
            "Expected 0 dB De-Harsh readout when disabled, got {:.2} dB",
            mf_off.deharsh_gr_db
        );

        // 4. Transient Restore toggle off yields zero boost while preserving slider value
        let mut p_tr_off = DspParams::default();
        p_tr_off.transient_restore_enabled = 0;
        p_tr_off.transient_restore_pct = 100.0;
        let mut proc_tr = StreamProcessor::new(48000, p_tr_off);
        for n in 0..16000 {
            let burst = if (n % 2400) < 120 { 0.4 } else { 0.05 };
            let x = burst * (2.0 * PI * 1000.0 * (n as f64) / fs).sin();
            proc_tr.process_stereo_sample(x, x);
        }
        assert!(
            proc_tr.meter_frame().transient_boost_db.abs() < 0.05,
            "Expected 0 dB transient boost when toggle is off"
        );
    }

    #[test]
    fn test_high_sample_rates_96khz_and_192khz_ceiling_and_stability() {
        for &sr in &[96000_u32, 192000_u32] {
            let fs = sr as f64;
            let mut p = DspParams::default();
            p.final_drive_db = 4.0;
            p.output_ceiling_dbtp = -1.0;
            let mut proc = StreamProcessor::new(sr, p);
            let lat = proc.latency_samples();
            assert!(lat > 100 && lat < 2048, "Unexpected latency {lat} at {sr} Hz");

            let ceiling_lin = 10.0_f64.powf(-1.0 / 20.0);
            let mut max_abs = 0.0_f64;
            let frames = (sr / 4) as usize; // 250 ms
            for n in 0..frames {
                let t = n as f64 / fs;
                let l = 0.45 * (2.0 * PI * 65.0 * t).sin()
                    + 0.35 * (2.0 * PI * 1200.0 * t).sin()
                    + 0.25 * (2.0 * PI * 8500.0 * t).sin();
                let r = 0.45 * (2.0 * PI * 65.0 * t).sin()
                    + 0.35 * (2.0 * PI * 1200.0 * t + 0.6).sin()
                    + 0.25 * (2.0 * PI * 8500.0 * t + 1.2).sin();
                let (ol, or) = proc.process_stereo_sample(l, r);
                assert!(ol.is_finite() && or.is_finite(), "Non-finite output at {sr} Hz");
                if n > lat + 512 {
                    max_abs = max_abs.max(ol.abs()).max(or.abs());
                }
            }
            assert!(
                max_abs > 0.3 && max_abs <= ceiling_lin * 1.005,
                "Peak {max_abs:.4} exceeded -1.0 dB ceiling ({ceiling_lin:.4}) at {sr} Hz"
            );
        }
    }

    #[test]
    fn test_agc_24db_range_decoupled_and_output_unity_auto_gain() {
        let sr = 48000_u32;
        let fs = sr as f64;

        // 1. AGC Range up to 24 dB works even when multiband Range/Density is low (25%)
        let mut p_agc = DspParams::default();
        p_agc.agc_enabled = 1;
        p_agc.agc_max_range_db = 20.0;
        p_agc.range_pct = 25.0; // previously would have capped AGC to 4.5 dB!
        p_agc.agc_speed_pct = 95.0;
        p_agc.agc_freeze_db = -55.0;
        p_agc.agc_gate_slow_db = -50.0;
        let mut proc_agc = StreamProcessor::new(sr, p_agc);
        // -34 dBFS RMS input -> ~16 dB below -18 dBFS AGC target
        let quiet_amp = 10.0_f64.powf(-31.0 / 20.0);
        for n in 0..(sr * 3) {
            let x = quiet_amp * (2.0 * PI * 600.0 * (n as f64) / fs).sin();
            proc_agc.process_stereo_sample(x, x);
        }
        let agc_db = proc_agc.meter_frame().agc_gain_db;
        assert!(
            agc_db > 8.0 && agc_db <= 20.05,
            "Expected AGC boost > 8 dB (decoupled from 25% range_pct), got {agc_db:.2} dB"
        );

        // 1b. Configurable AGC Target Level shifts AGC gain cleanly (-14 dB default vs -18 dB)
        let mut p_t14 = p_agc;
        p_t14.agc_target_db = -14.0;
        let mut p_t18 = p_agc;
        p_t18.agc_target_db = -18.0;
        let mut proc_t14 = StreamProcessor::new(sr, p_t14);
        let mut proc_t18 = StreamProcessor::new(sr, p_t18);
        let mid_amp = 10.0_f64.powf(-18.0 / 20.0);
        for n in 0..(sr * 3) {
            let x = mid_amp * (2.0 * PI * 600.0 * (n as f64) / fs).sin();
            proc_t14.process_stereo_sample(x, x);
            proc_t18.process_stereo_sample(x, x);
        }
        let g14 = proc_t14.meter_frame().agc_gain_db;
        let g18 = proc_t18.meter_frame().agc_gain_db;
        assert!(
            g14 > g18 + 2.0,
            "Higher AGC target (-14 dB) should yield > 2 dB higher AGC gain than -18 dB: g14={g14:+.2}, g18={g18:+.2}"
        );

        // 2. Output Unity Auto-Gain matches processed output loudness to input loudness
        let mut p_off = DspParams::default();
        p_off.final_drive_db = 4.0;
        p_off.output_auto_gain_enabled = 0;

        let mut p_on = p_off;
        p_on.output_auto_gain_enabled = 1;

        let mut proc_off = StreamProcessor::new(sr, p_off);
        let mut proc_on = StreamProcessor::new(sr, p_on);
        let in_amp = 10.0_f64.powf(-18.0 / 20.0); // ~-21 dBFS RMS -> ~-21 LUFS input
        let mut in_pwr = 0.0_f64;
        let mut off_pwr = 0.0_f64;
        let mut on_pwr = 0.0_f64;
        let total = (sr * 3) as usize;
        let meas_start = (sr * 2) as usize;
        for n in 0..total {
            let t = n as f64 / fs;
            let x = in_amp * (0.65 * (2.0 * PI * 440.0 * t).sin() + 0.35 * (2.0 * PI * 1400.0 * t).sin());
            let (ol_off, _) = proc_off.process_stereo_sample(x, x);
            let (ol_on, _) = proc_on.process_stereo_sample(x, x);
            if n >= meas_start {
                in_pwr += x * x;
                off_pwr += ol_off * ol_off;
                on_pwr += ol_on * ol_on;
            }
        }
        let in_db = 10.0 * (in_pwr / (total - meas_start) as f64).log10();
        let off_db = 10.0 * (off_pwr / (total - meas_start) as f64).log10();
        let on_db = 10.0 * (on_pwr / (total - meas_start) as f64).log10();
        assert!(
            off_db > in_db + 4.0,
            "Without Output Auto-Gain, processed output ({off_db:.1} dB) should be noticeably louder than input ({in_db:.1} dB)"
        );
        assert!(
            (on_db - in_db).abs() < 2.2,
            "With Output Unity Auto-Gain ON, output ({on_db:.1} dB) should match input ({in_db:.1} dB); trim={:.2} dB",
            proc_on.meter_frame().output_auto_gain_db
        );
        assert!(proc_on.meter_frame().output_auto_gain_db < -3.0);

        // 3. Relative-gated long-term Output Auto-Gain must NOT chase a 2-second quiet bridge
        //    and duck the loud chorus return! Let the 0.85 s slew finish settling first.
        for n in 0..(sr * 3) {
            let t = n as f64 / fs;
            let x = in_amp
                * (0.65 * (2.0 * PI * 440.0 * t).sin() + 0.35 * (2.0 * PI * 1400.0 * t).sin());
            proc_on.process_stereo_sample(x, x);
        }
        let pre_dip_trim = proc_on.meter_frame().output_auto_gain_db;
        let quiet_bridge_amp = in_amp * 10.0_f64.powf(-12.0 / 20.0);
        for n in 0..(sr * 2) {
            let t = n as f64 / fs;
            let x = quiet_bridge_amp
                * (0.65 * (2.0 * PI * 440.0 * t).sin() + 0.35 * (2.0 * PI * 1400.0 * t).sin());
            proc_on.process_stereo_sample(x, x);
        }
        let post_dip_trim = proc_on.meter_frame().output_auto_gain_db;
        assert!(
            (post_dip_trim - pre_dip_trim).abs() < 0.50,
            "Output Auto-Gain should hold steady during a 2 s -12 dB bridge instead of diving: pre={pre_dip_trim:.2} dB, post={post_dip_trim:.2} dB"
        );
    }

    #[test]
    fn test_multiband_and_macro_section_toggles_cleanly_bypass() {
        let sr = 48000_u32;
        let fs = sr as f64;
        let mut p_off = DspParams::default();
        p_off.multiband_enabled = 0;
        p_off.deharsh_enabled = 0;
        let mut proc_off = StreamProcessor::new(sr, p_off);
        for n in 0..(sr / 2) {
            let x = 0.25 * (2.0 * PI * 1000.0 * (n as f64) / fs).sin();
            proc_off.process_stereo_sample(x, x);
        }
        let mf = proc_off.meter_frame();
        assert!(mf.wb1_gr_db.abs() < 0.05, "WB1 should be 0 dB when multiband_enabled=0");
        assert!(mf.glue_gr_db.abs() < 0.05, "WB2 should be 0 dB when multiband_enabled=0");
        for b in 0..NUM_BANDS {
            assert!(
                mf.band_comp_db[b].abs() < 0.05,
                "Band {} comp should be 0 dB when multiband_enabled=0, got {:.2}",
                b + 1,
                mf.band_comp_db[b]
            );
        }

        // Verify Final Limiter toggle cleanly bypasses peak clamping & clipping (0 dB GR, 0% clip)
        let mut p_nolim = DspParams::default();
        p_nolim.final_limiter_enabled = 0;
        p_nolim.final_drive_db = 4.0;
        p_nolim.output_ceiling_dbtp = -6.0; // would heavily limit if enabled
        let mut proc_nolim = StreamProcessor::new(sr, p_nolim);
        let mut peak = 0.0_f64;
        for n in 0..(sr / 2) {
            let x = 0.55 * (2.0 * PI * 440.0 * (n as f64) / fs).sin();
            let (ol, _) = proc_nolim.process_stereo_sample(x, x);
            if (n as usize) > proc_nolim.latency_samples() + 256 {
                peak = peak.max(ol.abs());
            }
        }
        let mf_nl = proc_nolim.meter_frame();
        assert!(
            mf_nl.final_limiter_gr_db.abs() < 0.05,
            "Expected 0 dB limiter GR when final_limiter_enabled=0, got {:.2}",
            mf_nl.final_limiter_gr_db
        );
        assert!(
            mf_nl.clip_activity_pct < 0.1,
            "Expected 0% clip when final_limiter_enabled=0, got {:.2}%",
            mf_nl.clip_activity_pct
        );
        assert!(
            peak > 0.52,
            "Expected audio to pass freely above -6 dB ceiling (0.501) when Final Limiter is OFF, peak={peak:.3}"
        );

        // Verify 7-band Graphic EQ trim provides real spectral shaping even at 0% Density
        let measure_700hz = |b3: f32, b4: f32, b5: f32| -> f64 {
            let mut p = DspParams::default();
            p.agc_enabled = 0;
            p.multiband_enabled = 1;
            p.density_enabled = 1;
            p.range_pct = 0.0;
            p.power_pct = 0.0;
            p.wb1_density_pct = 0.0;
            p.glue_density_pct = 0.0;
            p.low_end_enabled = 0;
            p.clarity_enabled = 0;
            p.punch_enabled = 0;
            p.stereo_width_enabled = 0;
            p.final_limiter_enabled = 0;
            p.band_trim_db = [0.0; 7];
            p.band_trim_db[2] = b3;
            p.band_trim_db[3] = b4; // Band 4 (400-1200 Hz, center ~700 Hz)
            p.band_trim_db[4] = b5;
            let mut pr = StreamProcessor::new(sr, p);
            let mut sum_sq = 0.0_f64;
            let mut cnt = 0usize;
            for n in 0..(sr / 2) {
                let x = 0.15 * (2.0 * PI * 700.0 * (n as f64) / fs).sin();
                let (ol, _) = pr.process_stereo_sample(x, x);
                if (n as usize) > pr.latency_samples() + 4096 {
                    sum_sq += ol * ol;
                    cnt += 1;
                }
            }
            10.0 * (sum_sq / cnt as f64).log10()
        };
        let eq_flat = measure_700hz(0.0, 0.0, 0.0);
        let eq_boost_solo = measure_700hz(0.0, 4.0, 0.0);
        let eq_cut_solo = measure_700hz(0.0, -4.0, 0.0);
        let eq_boost_broad = measure_700hz(10.0, 10.0, 10.0);
        let eq_cut_broad = measure_700hz(-10.0, -10.0, -10.0);
        assert!(
            (eq_boost_solo - eq_flat) > 3.0 && (eq_boost_solo - eq_flat) < 4.2,
            "Expected solo Band 4 +4.0 dB Graphic EQ boost ~+3.4 dB at 700 Hz, got {:+.2} dB",
            eq_boost_solo - eq_flat
        );
        assert!(
            (eq_cut_solo - eq_flat) < -2.8 && (eq_cut_solo - eq_flat) > -4.2,
            "Expected solo Band 4 -4.0 dB Graphic EQ cut ~-3.1 dB at 700 Hz, got {:+.2} dB",
            eq_cut_solo - eq_flat
        );
        assert!(
            ((eq_boost_broad - eq_flat) - 10.0).abs() < 0.35,
            "Expected broad Bands 3-5 +10.0 dB Graphic EQ boost to reach +10.0 dB at 700 Hz, got {:+.2} dB",
            eq_boost_broad - eq_flat
        );
        assert!(
            ((eq_cut_broad - eq_flat) - (-10.0)).abs() < 0.35,
            "Expected broad Bands 3-5 -10.0 dB Graphic EQ cut to reach -10.0 dB at 700 Hz, got {:+.2} dB",
            eq_cut_broad - eq_flat
        );
    }

    #[test]
    fn test_band_mute_solo_audition_and_default_minus_20_agc_target() {
        // 1. Default Studio Punch starts open at -20.0 dB AGC target.
        assert!((DspParams::default().agc_target_db - (-20.0)).abs() < 1e-5);

        // 2. Two-tone test: 95 Hz (center of Band 2: 60-150 Hz) + 2050 Hz (center of Band 5: 1.2-3.5 kHz)
        let sr = 48000_u32;
        let fs = sr as f64;
        let n_frames = sr as usize; // 1 s (plenty past 12 ms audition slew)
        let measure_tones = |mute_mask: u32, solo_mask: u32, power_pct: f32| -> (f64, f64) {
            let mut p = DspParams::default();
            p.agc_enabled = 0;
            p.power_pct = power_pct;
            p.band_mute_mask = mute_mask;
            p.band_solo_mask = solo_mask;
            let mut proc = StreamProcessor::new(sr, p);
            let mut out = vec![0.0_f64; n_frames];
            for i in 0..n_frames {
                let t = i as f64 / fs;
                let x = 0.08 * (2.0 * PI * 95.0 * t).sin() + 0.08 * (2.0 * PI * 2050.0 * t).sin();
                let (ol, _) = proc.process_stereo_sample(x, x);
                out[i] = ol;
            }
            let tail = &out[(n_frames / 2)..];
            let tone_db = |hz: f64| -> f64 {
                let w = 2.0 * PI * hz / fs;
                let (mut re, mut im) = (0.0, 0.0);
                for (i, &s) in tail.iter().enumerate() {
                    let a = w * (i as f64);
                    re += s * a.cos();
                    im -= s * a.sin();
                }
                let amp = 2.0 * (re * re + im * im).sqrt() / (tail.len() as f64);
                20.0 * amp.max(1e-12).log10()
            };
            (tone_db(95.0), tone_db(2050.0))
        };

        // Mute Band 2 (bit 1 -> 95 Hz): analytical LR4 sum of Band 1 (<60 Hz) + Band 3 (>150 Hz) skirts is ~ -11.2 dB
        let (flat_95, flat_2k) = measure_tones(0, 0, 0.0);
        let (m2_95, m2_2k) = measure_tones(1 << 1, 0, 0.0);
        assert!(
            m2_95 < flat_95 - 10.5,
            "Muting Band 2 should attenuate 95 Hz by > 10.5 dB: base={flat_95:+.1}, muted={m2_95:+.1}"
        );
        assert!(
            (m2_2k - flat_2k).abs() < 1.0,
            "Muting Band 2 should keep 2050 Hz intact: base={flat_2k:+.1}, muted={m2_2k:+.1}"
        );

        // Solo Band 5 (bit 4 -> 2050 Hz): 95 Hz drops > 40 dB while 2050 Hz stays pure
        let (s5_flat_95, s5_flat_2k) = measure_tones(0, 1 << 4, 0.0);
        assert!(
            s5_flat_95 < flat_95 - 40.0,
            "Soloing Band 5 (flat) should attenuate 95 Hz by > 40 dB: base={flat_95:+.1}, solo={s5_flat_95:+.1}"
        );
        assert!(
            (s5_flat_2k - flat_2k).abs() < 2.5,
            "Soloing Band 5 (flat) should keep 2050 Hz intact (~-1.8 dB LR4 passband share): base={flat_2k:+.1}, solo={s5_flat_2k:+.1}"
        );

        let (base_95, base_2k) = measure_tones(0, 0, 80.0);
        let (s5_95, s5_2k) = measure_tones(0, 1 << 4, 80.0);
        assert!(
            s5_95 < base_95 - 40.0,
            "Soloing Band 5 should attenuate 95 Hz by > 40 dB: base={base_95:+.1}, solo={s5_95:+.1}"
        );
        assert!(
            (s5_2k - base_2k).abs() < 4.5,
            "Soloing Band 5 should keep 2050 Hz cleanly audible: base={base_2k:+.1}, solo={s5_2k:+.1}"
        );

        // Solo overrides Mute + multi-band Solo (Band 2 + Band 5 together) passes BOTH cleanly
        let (sb_95, sb_2k) = measure_tones(1 << 1, (1 << 1) | (1 << 4), 80.0);
        assert!(
            (sb_95 - base_95).abs() < 4.5 && (sb_2k - base_2k).abs() < 4.5,
            "Multi-band Solo (B2+B5) overriding Mute should pass both tones cleanly: 95Hz={sb_95:+.1} (base {base_95:+.1}), 2050Hz={sb_2k:+.1} (base {base_2k:+.1})"
        );

        // Muting all 7 bands produces deep silence (< -80 dBFS)
        let (all_95, all_2k) = measure_tones(0x7F, 0, 80.0);
        assert!(
            all_95 < -80.0 && all_2k < -80.0,
            "Muting all 7 bands should silence output (< -80 dBFS): 95Hz={all_95:+.1}, 2050Hz={all_2k:+.1}"
        );
    }

    #[test]
    fn test_qa_band2_clean_bass_thd_stereo_zero_mono_and_legacy_json() {
        let sr = 48000_u32;
        let fs = sr as f64;

        // 1. Band 2 (95 Hz) clean odd-harmonic THD (no bass peak-limiter crackle/buzz!)
        let mut p_b2 = DspParams::default();
        p_b2.band_solo_mask = 1 << 1;
        let mut proc = StreamProcessor::new(sr, p_b2);
        let n = sr as usize * 3;
        let start = sr as usize * 2;
        let mut out = vec![0.0_f64; n];
        for i in 0..n {
            let x = 0.35 * (2.0 * PI * 95.0 * i as f64 / fs).sin();
            out[i] = proc.process_stereo_sample(x, x).0;
        }
        let bin = |hz: f64| -> f64 {
            let w = 2.0 * PI * hz / fs;
            let (mut re, mut im) = (0.0, 0.0);
            for i in 0..(sr as usize) {
                let s = out[start + i];
                let a = w * i as f64;
                re += s * a.cos();
                im -= s * a.sin();
            }
            (re * re + im * im).sqrt()
        };
        let h1 = bin(95.0).max(1e-18);
        let h3_dbc = 20.0 * (bin(285.0) / h1).max(1e-12).log10();
        let h5_dbc = 20.0 * (bin(475.0) / h1).max(1e-12).log10();
        assert!(
            h3_dbc < -70.0 && h5_dbc < -85.0,
            "Band 2 bass harmonics too high (crackle regression!): H3={h3_dbc:+.1} dBc H5={h5_dbc:+.1} dBc"
        );

        // 2. Stereo Width 0% collapses Bands 3..7 strictly to mono (even with stereo_max_atten_db = 6 dB!)
        let mut p_mono = DspParams::default();
        p_mono.stereo_width_enabled = 1;
        p_mono.stereo_width_pct = 0.0;
        p_mono.stereo_max_atten_db = 6.0;
        let mut pr_mono = StreamProcessor::new(sr, p_mono);
        let mut side_sq = 0.0_f64;
        let mut mid_sq = 0.0_f64;
        for i in 0..(sr as usize * 2) {
            let t = i as f64 / fs;
            let m = 0.15 * (2.0 * PI * 1000.0 * t).sin();
            let s = 0.12 * (2.0 * PI * 1030.0 * t).sin();
            let (ol, or) = pr_mono.process_stereo_sample(m + s, m - s);
            if i >= sr as usize {
                let om = 0.5 * (ol + or);
                let os = 0.5 * (ol - or);
                mid_sq += om * om;
                side_sq += os * os;
            }
        }
        let side_rel_db = 10.0 * (side_sq / mid_sq.max(1e-18)).max(1e-18).log10();
        assert!(
            side_rel_db < -40.0,
            "Stereo Width 0% should collapse to mono (< -40 dB side/mid), got {side_rel_db:+.1} dB"
        );

        // 3. Band Solo freezes Output Auto-Gain (preventing +12 dB blast on un-solo!)
        let mut p_ag = DspParams::default();
        p_ag.output_auto_gain_enabled = 1;
        let mut pr_ag = StreamProcessor::new(sr, p_ag);
        for i in 0..(sr as usize * 2) {
            let t = i as f64 / fs;
            let x = 0.25 * (2.0 * PI * 600.0 * t).sin();
            pr_ag.process_stereo_sample(x, x);
        }
        let ag_before = pr_ag.meter_frame().output_auto_gain_db;
        p_ag.band_solo_mask = 1 << 6; // solo Band 7 (silent on 600 Hz tone!)
        pr_ag.update_params(p_ag);
        for i in 0..(sr as usize * 2) {
            let t = i as f64 / fs;
            let x = 0.25 * (2.0 * PI * 600.0 * t).sin();
            pr_ag.process_stereo_sample(x, x);
        }
        let ag_after = pr_ag.meter_frame().output_auto_gain_db;
        assert!(
            (ag_after - ag_before).abs() < 1.0,
            "Output Auto-Gain ran away while Band 7 was soloed: before={ag_before:+.2}, after={ag_after:+.2}"
        );

        // 4. AGC stays strong when Multiband is OFF (decoupled from power_norm) & relaxes negative cut in silence
        let mut p_mb_off = DspParams::default();
        p_mb_off.multiband_enabled = 0;
        p_mb_off.agc_enabled = 1;
        p_mb_off.agc_speed_pct = 90.0;
        p_mb_off.agc_max_range_db = 12.0;
        let mut pr_agc = StreamProcessor::new(sr, p_mb_off);
        for i in 0..(sr as usize * 3) {
            let x = 0.55 * (2.0 * PI * 800.0 * i as f64 / fs).sin(); // loud ~-8 dBFS RMS
            pr_agc.process_stereo_sample(x, x);
        }
        let cut_db = pr_agc.meter_frame().agc_gain_db;
        assert!(
            cut_db < -6.0,
            "Expected decoupled AGC to cut loud signal > 6 dB even with Multiband OFF, got {cut_db:+.2} dB"
        );
        // Feed 15 s silence -> negative AGC cut should relax back toward 0 dB
        for _ in 0..(sr as usize * 15) {
            pr_agc.process_stereo_sample(0.0, 0.0);
        }
        let relaxed_db = pr_agc.meter_frame().agc_gain_db;
        assert!(
            relaxed_db > cut_db + 2.0,
            "Expected negative AGC cut to relax during long silence: before={cut_db:+.2}, after={relaxed_db:+.2}"
        );

        // 6. Click-free section toggle: turning Density OFF mid-signal must not pop (> 0.08 sample jump)
        let mut p_tog = DspParams::default();
        let mut pr_tog = StreamProcessor::new(sr, p_tog);
        let mut prev = 0.0_f64;
        for i in 0..(sr as usize) {
            let x = 0.20 * (2.0 * PI * 440.0 * i as f64 / fs).sin();
            prev = pr_tog.process_stereo_sample(x, x).0;
        }
        p_tog.density_enabled = 0;
        pr_tog.update_params(p_tog);
        let mut max_jump = 0.0_f64;
        for i in 0..4096 {
            let x = 0.20 * (2.0 * PI * 440.0 * (sr as usize + i) as f64 / fs).sin();
            let y = pr_tog.process_stereo_sample(x, x).0;
            max_jump = max_jump.max((y - prev).abs());
            prev = y;
        }
        assert!(
            max_jump < 0.08,
            "Section toggle produced audible pop jump: max_jump={max_jump:.4}"
        );
    }

    #[test]
    fn test_ebu_r128_loudness_meters_and_split_pre_post_target_lock() {
        let sr = 48000_u32;
        let fs = sr as f64;

        // 1. EBU R128 Input M / S / I accuracy on a calibrated -18.0 dBFS RMS dual-mono 997 Hz tone
        // Dual-mono -18.0 dBFS RMS per channel -> L+R power sum is -15.0 dB; K-weight at 997 Hz ~ +0.68 dB;
        // -0.691 offset => exact ITU-R BS.1770 loudness is ~ -15.0 LUFS, LRA = 0.0 LU.
        let mut p_meas = DspParams::default();
        p_meas.enabled = 0; // bypassed so input & output match
        let mut pr = StreamProcessor::new(sr, p_meas);
        let amp = 10.0_f64.powf(-18.0 / 20.0) * std::f64::consts::SQRT_2;
        for i in 0..(sr as usize * 4) {
            let x = amp * (2.0 * PI * 997.0 * i as f64 / fs).sin();
            pr.process_stereo_sample(x, x);
        }
        let mf = pr.meter_frame();
        assert!(
            (mf.input_lufs_m - (-15.0)).abs() < 0.6,
            "Expected Input Momentary ~ -15.0 LUFS, got {:.2}",
            mf.input_lufs_m
        );
        assert!(
            (mf.input_lufs_s - (-15.0)).abs() < 0.6,
            "Expected Input Short-Term ~ -15.0 LUFS, got {:.2}",
            mf.input_lufs_s
        );
        assert!(
            (mf.input_lufs_i - (-15.0)).abs() < 0.6,
            "Expected Input Integrated ~ -15.0 LUFS, got {:.2}",
            mf.input_lufs_i
        );
        assert!(
            mf.input_lra_lu < 0.5,
            "Steady tone LRA should be ~0.0 LU, got {:.2}",
            mf.input_lra_lu
        );

        // 2. Two-level program (4 s @ -22 LUFS + 4 s @ -12 LUFS) produces LRA ~ 10 LU, and reset_loudness_meters clears I/LRA
        pr.reset_loudness_meters();
        assert_eq!(pr.meter_frame().input_lufs_i, -70.0);
        assert_eq!(pr.meter_frame().input_lra_lu, 0.0);
        let amp_lo = 10.0_f64.powf(-25.0 / 20.0) * std::f64::consts::SQRT_2;
        let amp_hi = 10.0_f64.powf(-15.0 / 20.0) * std::f64::consts::SQRT_2;
        for seg in 0..2 {
            let a = if seg == 0 { amp_lo } else { amp_hi };
            for i in 0..(sr as usize * 6) {
                let x = a * (2.0 * PI * 997.0 * i as f64 / fs).sin();
                pr.process_stereo_sample(x, x);
            }
        }
        let mf_dyn = pr.meter_frame();
        assert!(
            mf_dyn.input_lra_lu >= 7.0 && mf_dyn.input_lra_lu <= 12.0,
            "Expected 10 dB step program LRA in 7..12 LU, got {:.2} LU",
            mf_dyn.input_lra_lu
        );

        // 3. Target Lock on a HOT processed stream steers down transparently to -14.0 LUFS
        let mut p_hot = DspParams::default();
        p_hot.final_drive_db = 4.0;
        p_hot.output_target_lock_enabled = 1;
        p_hot.output_lufs_target_db = -14.0;
        p_hot.output_ceiling_dbtp = -1.0;
        let mut pr_hot = StreamProcessor::new(sr, p_hot);
        for i in 0..(sr as usize * 18) {
            let t = i as f64 / fs;
            let x = 0.35 * (2.0 * PI * 440.0 * t).sin() + 0.18 * (2.0 * PI * 1800.0 * t).sin();
            pr_hot.process_stereo_sample(x, x);
        }
        let mf_hot = pr_hot.meter_frame();
        assert!(
            (mf_hot.output_lufs_s - (-14.0)).abs() < 0.8,
            "Target Lock should pull hot stream to -14.0 LUFS, got S={:.2} LUFS (trim={:+.2} dB)",
            mf_hot.output_lufs_s,
            mf_hot.output_auto_gain_db
        );
        assert!(
            mf_hot.output_auto_gain_db < -0.5,
            "Expected negative post-limiter trim on hot stream, got {:+.2} dB",
            mf_hot.output_auto_gain_db
        );

        // 4. Target Lock on a QUIET processed stream boosts PRE-limiter to -14.0 LUFS while respecting -1.0 dBTP ceiling!
        let mut p_quiet = DspParams::default();
        p_quiet.agc_enabled = 0;
        p_quiet.multiband_enabled = 0;
        p_quiet.final_drive_db = 0.0;
        p_quiet.output_target_lock_enabled = 1;
        p_quiet.output_lufs_target_db = -14.0;
        p_quiet.output_ceiling_dbtp = -1.0;
        let mut pr_quiet = StreamProcessor::new(sr, p_quiet);
        let mut peak_out = 0.0_f64;
        for i in 0..(sr as usize * 18) {
            let t = i as f64 / fs;
            let x = 0.09 * (2.0 * PI * 600.0 * t).sin() + 0.05 * (2.0 * PI * 2200.0 * t).sin();
            let (yl, yr) = pr_quiet.process_stereo_sample(x, x);
            peak_out = peak_out.max(yl.abs()).max(yr.abs());
        }
        let mf_quiet = pr_quiet.meter_frame();
        let ceiling_lin = 10.0_f64.powf(-1.0 / 20.0);
        assert!(
            (mf_quiet.output_lufs_s - (-14.0)).abs() < 0.9,
            "Target Lock should boost quiet stream to -14.0 LUFS, got S={:.2} LUFS (trim={:+.2} dB)",
            mf_quiet.output_lufs_s,
            mf_quiet.output_auto_gain_db
        );
        assert!(
            mf_quiet.output_auto_gain_db > 1.0,
            "Expected positive pre-limiter trim on quiet stream, got {:+.2} dB",
            mf_quiet.output_auto_gain_db
        );
        assert!(
            peak_out <= ceiling_lin + 1e-3,
            "Target Lock pre-limiter boost exceeded -1.0 dBTP ceiling: peak={peak_out:.4} > {ceiling_lin:.4}"
        );
    }

    /// Independent 8x-oversampled Kaiser-windowed sinc true-peak reference detector (64-tap prototype).
    fn measure_true_peak_8x_dbtp(interleaved_stereo: &[f32], skip_frames: usize) -> f64 {
        const HALF: isize = 8; // 16 taps per phase (128-tap 8x prototype, Kaiser beta=7.5)
        const PHASES: usize = 8;
        let bessel_i0 = |x: f64| -> f64 {
            let mut sum = 1.0;
            let mut term = 1.0;
            let hx = 0.5 * x;
            let hx2 = hx * hx;
            for k in 1..=14 {
                let kf = k as f64;
                term *= hx2 / (kf * kf);
                sum += term;
            }
            sum
        };
        let beta = 7.5_f64;
        let inv_i0 = 1.0 / bessel_i0(beta);
        let mut kernels = [[0.0_f64; 16]; PHASES];
        for p in 0..PHASES {
            let frac = p as f64 / PHASES as f64;
            let mut sum = 0.0_f64;
            for k in 0..16 {
                let d = (k as isize - (HALF - 1)) as f64 - frac;
                let sinc = if d.abs() < 1e-12 {
                    1.0
                } else {
                    (PI * d).sin() / (PI * d)
                };
                let r = d / (HALF as f64);
                let w = if r.abs() < 1.0 {
                    bessel_i0(beta * (1.0 - r * r).sqrt()) * inv_i0
                } else {
                    0.0
                };
                kernels[p][k] = sinc * w;
                sum += kernels[p][k];
            }
            for k in 0..16 {
                kernels[p][k] /= sum;
            }
        }

        let frames = interleaved_stereo.len() / 2;
        if frames <= skip_frames + 16 {
            return -120.0;
        }
        let mut max_pk = 0.0_f64;
        for ch in 0..2 {
            for i in (skip_frames + 8)..(frames - 8) {
                let s0 = (interleaved_stereo[i * 2 + ch] as f64).abs();
                if s0 > max_pk {
                    max_pk = s0;
                }
                for p in 1..PHASES {
                    let mut acc = 0.0_f64;
                    let ker = &kernels[p];
                    for k in 0..16 {
                        let idx = (i as isize + k as isize - (HALF - 1)) as usize;
                        acc += ker[k] * (interleaved_stereo[idx * 2 + ch] as f64);
                    }
                    if acc.abs() > max_pk {
                        max_pk = acc.abs();
                    }
                }
            }
        }
        20.0 * max_pk.max(1e-12).log10()
    }

    /// Generate reproducible decorrelated stereo pink noise scaled to a target RMS (dBFS per channel).
    fn gen_stereo_pink(frames: usize, rms_dbfs: f64, seed_init: u64) -> Vec<f32> {
        let mut out = vec![0.0_f32; frames * 2];
        let mut sum_sq = 0.0_f64;
        for ch in 0..2 {
            let mut seed = seed_init ^ (if ch == 0 { 0xA5A5_1234_5678_9ABC } else { 0x5A5A_FEDC_BA98_7654 });
            let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) =
                (0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..frames {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let w = ((seed >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0;
                b0 = 0.99886 * b0 + w * 0.0555179;
                b1 = 0.99332 * b1 + w * 0.0750759;
                b2 = 0.96900 * b2 + w * 0.1538520;
                b3 = 0.86650 * b3 + w * 0.3104856;
                b4 = 0.55000 * b4 + w * 0.5329522;
                b5 = -0.7616 * b5 - w * 0.0168980;
                let p = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
                b6 = w * 0.115926;
                out[i * 2 + ch] = p as f32;
                sum_sq += p * p;
            }
        }
        let cur_rms = (sum_sq / (frames * 2) as f64).sqrt().max(1e-12);
        let gain = (10.0_f64.powf(rms_dbfs / 20.0) / cur_rms) as f32;
        for s in &mut out {
            *s *= gain;
        }
        out
    }

    #[test]
    fn test_audit_c1_fadeout_and_step_down_preservation() {
        let sr = 48000_usize;
        let settle = sr * 6;

        // 1. 8 s -40 dB fade-out (-5 dB/s) on -18 dBFS stereo pink noise:
        //    output drop must be >= 0.80x input drop over the first 4 s (-20 dB input drop -> <= -16.0 dB output drop).
        let fade_len = sr * 8;
        let mut pink = gen_stereo_pink(settle + fade_len, -18.0, 0xC101);
        for i in 0..fade_len {
            let db = -40.0 * (i as f64 / fade_len as f64);
            let g = 10.0_f64.powf(db / 20.0) as f32;
            pink[(settle + i) * 2] *= g;
            pink[(settle + i) * 2 + 1] *= g;
        }
        let mut proc = StreamProcessor::new(sr as u32, DspParams::default());
        proc.process_interleaved_f32(&mut pink);

        let win_rms_db = |buf: &[f32], center_sec: f64| -> f64 {
            let half = sr / 8; // 250 ms window
            let c = (center_sec * sr as f64) as usize;
            let lo = c.saturating_sub(half);
            let hi = (c + half).min(buf.len() / 2);
            let mut sq = 0.0_f64;
            for i in lo..hi {
                let l = buf[i * 2] as f64;
                let r = buf[i * 2 + 1] as f64;
                sq += 0.5 * (l * l + r * r);
            }
            10.0 * (sq / (hi - lo).max(1) as f64).max(1e-15).log10()
        };

        let base_db = win_rms_db(&pink, 5.5);
        let drop_10 = win_rms_db(&pink, 8.0) - base_db; // 2 s into fade = -10 dB input
        let drop_20 = win_rms_db(&pink, 10.0) - base_db; // 4 s into fade = -20 dB input
        let drop_30 = win_rms_db(&pink, 12.0) - base_db; // 6 s into fade = -30 dB input
        eprintln!(
            "C1 Fade-out drops (input -10/-20/-30 dB): output {drop_10:+.2} / {drop_20:+.2} / {drop_30:+.2} dB"
        );
        // Allow natural steady-state compressor GR release (~2.5 dB across WB1+7Band+WB2) at the onset
        // of the fade while enforcing >= 0.80x drop over the first 4 s (-20 dB) and 1:1 tracking afterward.
        assert!(
            drop_10 <= -6.5,
            "C1 fade-out pulled -10 dB fade back up: output drop was {drop_10:+.2} dB (need <= -6.5 dB)"
        );
        assert!(
            drop_20 <= -16.0,
            "C1 fade-out pulled -20 dB (4 s) fade back up: output drop was {drop_20:+.2} dB (need <= -16.0 dB)"
        );
        assert!(
            drop_30 <= -24.0,
            "C1 fade-out pulled -30 dB fade back up: output drop was {drop_30:+.2} dB (need <= -24.0 dB)"
        );

        // 2. -14 dB step down (loud chorus -> quiet acoustic passage): must still be >= 10 dB down after 1.0 s!
        let step_len = sr * 3;
        let mut step_buf = gen_stereo_pink(settle + step_len, -18.0, 0xC102);
        let step_g = 10.0_f64.powf(-14.0 / 20.0) as f32;
        for i in 0..step_len {
            step_buf[(settle + i) * 2] *= step_g;
            step_buf[(settle + i) * 2 + 1] *= step_g;
        }
        let mut proc2 = StreamProcessor::new(sr as u32, DspParams::default());
        proc2.process_interleaved_f32(&mut step_buf);

        let pre_step = win_rms_db(&step_buf, 5.5);
        let after_05s = win_rms_db(&step_buf, 6.5) - pre_step;
        let after_10s = win_rms_db(&step_buf, 7.0) - pre_step;
        eprintln!(
            "C1 -14 dB step retention: @0.5s={after_05s:+.2} dB, @1.0s={after_10s:+.2} dB"
        );
        assert!(
            after_10s <= -10.0,
            "C1 -14 dB step recovered too fast at 1.0 s: {after_10s:+.2} dB (need <= -10.0 dB)"
        );

        // 3. Steady rhythmic rock/pop groove must NEVER false-trigger falling-program hold or pulse/ratchet!
        let groove_len = sr * 10;
        let mut groove = gen_stereo_pink(groove_len, -12.0, 0xC103);
        for i in 0..groove_len {
            let t = i as f64 / sr as f64;
            let beat = t % 0.5; // 120 BPM kick
            let kick = 0.35 * (-beat / 0.040).exp() * (2.0 * PI * 60.0 * t).sin();
            let snare_t = (t + 0.25) % 0.5;
            let snare = 0.22 * (-snare_t / 0.028).exp() * (2.0 * PI * 220.0 * t).sin();
            groove[i * 2] = (groove[i * 2] as f64 + kick + snare) as f32;
            groove[i * 2 + 1] = (groove[i * 2 + 1] as f64 + kick + snare) as f32;
        }
        let mut proc3 = StreamProcessor::new(sr as u32, DspParams::default());
        let step_q = (sr / 4) * 2;
        let mut min_m = 99.0_f32;
        let mut max_m = -99.0_f32;
        for (idx, ch) in groove.chunks_mut(step_q).enumerate() {
            proc3.process_interleaved_f32(ch);
            if idx >= 8 {
                let m = proc3.meter_frame().output_lufs_m;
                min_m = min_m.min(m);
                max_m = max_m.max(m);
            }
        }
        let groove_swing = max_m - min_m;
        eprintln!(
            "C1 Steady groove OutM [2..10s]: min={min_m:.2}, max={max_m:.2}, swing={groove_swing:.2} LU"
        );
        assert!(
            groove_swing < 1.8,
            "C1 steady groove pulsed/ratcheted unexpectedly: OutM swing = {groove_swing:.2} LU (min={min_m:.2}, max={max_m:.2})"
        );
    }

    #[test]
    fn test_audit_c2_agc_target_controls_lufs_plr_and_i5_wb1_wb2_active() {
        let sr = 48000_usize;
        let frames = sr * 8;
        // Dynamic music-like mix: stereo pink bed + 2 Hz kick/snare transients
        let mut src = gen_stereo_pink(frames, -21.0, 0xC201);
        for i in 0..frames {
            let t = i as f64 / sr as f64;
            let beat = t % 0.5;
            let kick = 0.28 * (-beat / 0.045).exp() * (2.0 * PI * 62.0 * t).sin();
            let snare_t = (t + 0.25) % 0.5;
            let snare = 0.16 * (-snare_t / 0.030).exp() * (2.0 * PI * 210.0 * t).sin();
            src[i * 2] += (kick + snare) as f32;
            src[i * 2 + 1] += (kick + snare) as f32;
        }

        let measure = |agc_target: f32| -> (f64, f64, f32, f32) {
            let mut p = DspParams::default();
            p.agc_target_db = agc_target;
            let mut buf = src.clone();
            let mut proc = StreamProcessor::new(sr as u32, p);
            proc.process_interleaved_f32(&mut buf);
            let tp_dbtp = measure_true_peak_8x_dbtp(&buf, sr * 3);
            let mf = proc.meter_frame();
            let lufs_s = mf.output_lufs_s as f64;
            let plr = tp_dbtp - lufs_s;
            (lufs_s, plr, mf.wb1_gr_db, mf.glue_gr_db)
        };

        let (lufs_22, plr_22, _, _) = measure(-22.0);
        let (lufs_20, plr_20, wb1_20, wb2_20) = measure(-20.0);
        let (lufs_14, plr_14, _, _) = measure(-14.0);
        eprintln!(
            "C2/I5 Sweep: -22dB -> {lufs_22:.2} LUFS (PLR {plr_22:.2}) | -20dB def -> {lufs_20:.2} LUFS (PLR {plr_20:.2}, WB1={wb1_20:+.2}, WB2={wb2_20:+.2}) | -14dB -> {lufs_14:.2} LUFS (PLR {plr_14:.2})"
        );
        assert!(
            lufs_14 > lufs_22 + 3.5,
            "C2: AGC target -14 vs -22 must shift output loudness by > 3.5 LU: lufs_22={lufs_22:.2}, lufs_14={lufs_14:.2}"
        );
        assert!(
            plr_22 > plr_14 + 1.5,
            "C2: Lower AGC target (-22 vs -14) must increase output PLR by > 1.5 dB: plr_22={plr_22:.2}, plr_14={plr_14:.2}"
        );
        assert!(
            plr_20 >= 9.0 && lufs_20 <= -10.5 && lufs_20 >= -16.0,
            "C2: Default Studio Punch (-20 dB) should be open/musical (PLR >= 9 dB, -16..-10.5 LUFS): lufs={lufs_20:.2}, PLR={plr_20:.2}"
        );

        // I5: WB1 & WB2 must genuinely engage on nominal -18 dBFS program at default Studio Punch
        let mut nom = gen_stereo_pink(sr * 5, -18.0, 0x1501);
        let mut proc_nom = StreamProcessor::new(sr as u32, DspParams::default());
        proc_nom.process_interleaved_f32(&mut nom);
        let m_nom = proc_nom.metrics();
        eprintln!("I5 Nominal -18 dBFS default GR: WB1={:+.2} dB, WB2={:+.2} dB", m_nom.wb1_gr_db, m_nom.glue_gr_db);
        assert!(
            m_nom.wb1_gr_db < -0.35,
            "I5: WB1 was idle on nominal -18 dBFS program ({:+.2} dB)",
            m_nom.wb1_gr_db
        );
        assert!(
            m_nom.glue_gr_db < -0.35,
            "I5: WB2 was idle on nominal -18 dBFS program ({:+.2} dB)",
            m_nom.glue_gr_db
        );
    }

    #[test]
    fn test_audit_c3_and_i4_independent_8x_true_peak_ceiling() {
        let sr = 48000_usize;
        let frames = sr * 5;
        let base_pink = gen_stereo_pink(frames, -12.0, 0xC301);

        // Case 1 & 2 (I4): Heavy drive (+6 dB) & 100% clip at -1.0 dBTP and -0.1 dBTP
        for &ceil in &[-1.0_f32, -0.1_f32] {
            let mut p = DspParams::default();
            p.final_drive_db = 6.0;
            p.clip_vs_limit_pct = 100.0;
            p.power_pct = 90.0;
            p.output_ceiling_dbtp = ceil;
            let mut buf = base_pink.clone();
            StreamProcessor::new(sr as u32, p).process_interleaved_f32(&mut buf);
            let tp8 = measure_true_peak_8x_dbtp(&buf, sr);
            eprintln!("I4 8x True Peak (+6 drive / 100% clip @ {ceil:.1} dBTP): {tp8:+.3} dBTP");
            assert!(
                tp8 <= (ceil as f64) + 0.005,
                "I4: 8x true peak {tp8:+.3} dBTP exceeded {ceil:.1} dBTP ceiling"
            );
        }

        // Case 3 (C3): Positive manual Output Trim (+6.0 dB) must NEVER breach -1.0 dBTP ceiling
        {
            let mut p = DspParams::default();
            p.output_ceiling_dbtp = -1.0;
            p.output_gain_db = 6.0;
            let mut buf = base_pink.clone();
            StreamProcessor::new(sr as u32, p).process_interleaved_f32(&mut buf);
            let tp8 = measure_true_peak_8x_dbtp(&buf, sr);
            eprintln!("C3 8x True Peak (Output Trim +6.0 dB @ -1.0 dBTP): {tp8:+.3} dBTP");
            assert!(
                tp8 <= -1.0 + 0.005,
                "C3: Output Trim +6.0 dB breached -1.0 dBTP ceiling: {tp8:+.3} dBTP"
            );
        }

        // Case 4 (C3): Match ON with a hot -7.4 LUFS master must NEVER breach -1.0 dBTP ceiling
        {
            let mut hot = gen_stereo_pink(sr * 8, -9.0, 0xC304);
            for s in &mut hot {
                *s = (*s * 1.45).clamp(-0.98, 0.98);
            }
            let mut p = DspParams::default();
            p.output_ceiling_dbtp = -1.0;
            p.output_auto_gain_enabled = 1;
            let mut proc = StreamProcessor::new(sr as u32, p);
            proc.process_interleaved_f32(&mut hot);
            let tp8 = measure_true_peak_8x_dbtp(&hot, sr * 2);
            let mf = proc.meter_frame();
            eprintln!(
                "C3 8x True Peak (Match ON on hot {:.1} LUFS master @ -1.0 dBTP): {tp8:+.3} dBTP (Match trim={:+.2} dB)",
                mf.input_lufs_s, mf.output_auto_gain_db
            );
            assert!(
                tp8 <= -1.0 + 0.005,
                "C3: Match ON on hot master breached -1.0 dBTP ceiling: {tp8:+.3} dBTP"
            );
        }
    }

    #[test]
    fn test_audit_i1_exact_bs1770_k_weighting_all_sample_rates() {
        // ITU-R BS.1770-4 reference test: 997 Hz sine at -6.0 dBFS peak on LEFT channel only -> exact -9.03 LUFS
        let amp = 10.0_f64.powf(-6.0 / 20.0);
        for &sr in &[44100_u32, 48000_u32, 96000_u32, 192000_u32] {
            let fs = sr as f64;
            let mut p = DspParams::default();
            p.enabled = 0;
            let mut proc = StreamProcessor::new(sr, p);
            let frames = (sr as usize) * 4;
            for n in 0..frames {
                let x = amp * (2.0 * PI * 997.0 * (n as f64) / fs).sin();
                proc.process_stereo_sample(x, 0.0);
            }
            let mf = proc.meter_frame();
            eprintln!(
                "I1 BS.1770-4 @ {sr:6} Hz (997 Hz -6 dBFS L-only): M={:.3}, S={:.3}, I={:.3} LUFS (ref -9.03)",
                mf.input_lufs_m, mf.input_lufs_s, mf.input_lufs_i
            );
            assert!(
                (mf.input_lufs_m as f64 - (-9.03)).abs() <= 0.05,
                "I1 Momentary @ {sr} Hz out of tolerance: {:.3} LUFS",
                mf.input_lufs_m
            );
            assert!(
                (mf.input_lufs_s as f64 - (-9.03)).abs() <= 0.05,
                "I1 Short-Term @ {sr} Hz out of tolerance: {:.3} LUFS",
                mf.input_lufs_s
            );
            assert!(
                (mf.input_lufs_i as f64 - (-9.03)).abs() <= 0.05,
                "I1 Integrated @ {sr} Hz out of tolerance: {:.3} LUFS",
                mf.input_lufs_i
            );
        }
    }

    #[test]
    fn test_audit_i2_i3_p2_stereo_antiphase_hard_pan_and_fullband_mono() {
        let sr = 48000_u32;
        let fs = sr as f64;
        let frames = sr as usize * 2;

        // 1. I2: Exact anti-phase (L = -R) must be attenuated at BOTH 100% and 200% width
        for &w_pct in &[100.0_f32, 200.0_f32] {
            let mut p = DspParams::default();
            p.stereo_width_enabled = 1;
            p.stereo_width_pct = w_pct;
            p.stereo_max_atten_db = 6.0;
            let mut proc = StreamProcessor::new(sr, p);
            for i in 0..frames {
                let t = i as f64 / fs;
                let s = 0.14 * (2.0 * PI * 1000.0 * t).sin();
                proc.process_stereo_sample(s, -s);
            }
            let b4_gain = proc.metrics().stereo_band_gain_db[1]; // Band 4 (400-1200 Hz)
            eprintln!("I2 Anti-phase L=-R @ {w_pct:.0}% width: Band 4 side gain = {b4_gain:+.2} dB");
            assert!(
                b4_gain <= -5.0,
                "I2: Exact anti-phase at {w_pct:.0}% width was not attenuated: {b4_gain:+.2} dB"
            );
        }

        // 2. I3: Hard-panned left source (L = x, R = 0) preserved when Keep Pan = ON, centered when OFF
        let measure_hard_left_bleed_db = |keep_pan: u32, width_pct: f32| -> f64 {
            let mut p = DspParams::default();
            p.stereo_width_enabled = 1;
            p.stereo_width_pct = width_pct;
            p.stereo_preserve_pan_enabled = keep_pan;
            p.bass_mono_enabled = 0;
            let mut proc = StreamProcessor::new(sr, p);
            let (mut ll, mut rr) = (0.0_f64, 0.0_f64);
            for i in 0..frames {
                let t = i as f64 / fs;
                let l = 0.15 * (2.0 * PI * 1000.0 * t).sin() + 0.08 * (2.0 * PI * 4200.0 * t).sin();
                let (ol, or) = proc.process_stereo_sample(l, 0.0);
                if i >= sr as usize {
                    ll += ol * ol;
                    rr += or * or;
                }
            }
            10.0 * (rr / ll.max(1e-18)).max(1e-18).log10()
        };
        let bleed_on_88 = measure_hard_left_bleed_db(1, 88.0);
        let bleed_on_100 = measure_hard_left_bleed_db(1, 100.0);
        let bleed_on_200 = measure_hard_left_bleed_db(1, 200.0);
        let bleed_off_100 = measure_hard_left_bleed_db(0, 100.0);
        eprintln!(
            "I3 Hard-left R bleed: KeepPan=ON (88/100/200%) = {bleed_on_88:+.1}/{bleed_on_100:+.1}/{bleed_on_200:+.1} dB | KeepPan=OFF (100%) = {bleed_off_100:+.1} dB"
        );
        assert!(bleed_on_88 < -40.0, "I3 KeepPan=ON @ 88% leaked into R: {bleed_on_88:+.1} dB");
        assert!(bleed_on_100 < -40.0, "I3 KeepPan=ON @ 100% leaked into R: {bleed_on_100:+.1} dB");
        assert!(bleed_on_200 < -40.0, "I3 KeepPan=ON @ 200% leaked into R: {bleed_on_200:+.1} dB");
        assert!(bleed_off_100 > -16.0, "I3 KeepPan=OFF @ 100% should pan-center: {bleed_off_100:+.1} dB");

        // 3. P2: 0% Width must yield true full-band mono INCLUDING Band 2 (100 Hz) even with Mono Bass OFF!
        let mut p_mono = DspParams::default();
        p_mono.stereo_width_enabled = 1;
        p_mono.stereo_width_pct = 0.0;
        p_mono.bass_mono_enabled = 0;
        let mut proc_m = StreamProcessor::new(sr, p_mono);
        let (mut m_sq, mut s_sq) = (0.0_f64, 0.0_f64);
        for i in 0..frames {
            let t = i as f64 / fs;
            let l = 0.14 * (2.0 * PI * 100.0 * t).sin() + 0.12 * (2.0 * PI * 1000.0 * t).sin();
            let r = -0.05 * (2.0 * PI * 100.0 * t).sin() + 0.03 * (2.0 * PI * 1030.0 * t).sin();
            let (ol, or) = proc_m.process_stereo_sample(l, r);
            if i >= sr as usize {
                let om = 0.5 * (ol + or);
                let os = 0.5 * (ol - or);
                m_sq += om * om;
                s_sq += os * os;
            }
        }
        let side_db = 10.0 * (s_sq / m_sq.max(1e-18)).max(1e-18).log10();
        eprintln!("P2 0% Width (Mono Bass OFF, 100 Hz + 1 kHz) side/mid = {side_db:+.1} dB");
        assert!(
            side_db < -50.0,
            "P2: 0% Width left residual low-band side energy: {side_db:+.1} dB"
        );
    }

    #[test]
    fn test_surround_5_1_and_7_1_gain_linked_ceiling_latency_and_lfe() {
        use crate::surround::SurroundProcessor;

        // 1. Exact latency parity with stereo StreamProcessor across 44.1 / 48 / 96 kHz
        for sr in [44_100_u32, 48_000, 96_000] {
            let st = StreamProcessor::new(sr, DspParams::default());
            for ch in [3usize, 4, 5, 6, 7, 8] {
                let sur = SurroundProcessor::new(sr, ch, DspParams::default());
                assert_eq!(sur.latency_samples(), st.latency_samples());
            }
        }

        // 2. Bit-transparent latency-aligned dry bypass across all 8 channels (7.1 incl. LFE)
        let sr = 48_000_u32;
        let mut p_byp = DspParams::default();
        p_byp.enabled = 0;
        let mut sur_byp = SurroundProcessor::new(sr, 8, p_byp);
        let lat = sur_byp.latency_samples();
        let n_byp = lat + 512;
        let mut src_byp = vec![0.0_f32; n_byp * 8];
        for i in 0..n_byp {
            let t = i as f64 / sr as f64;
            for c in 0..8 {
                let freq = 60.0 + (c as f64) * 140.0;
                src_byp[i * 8 + c] = (0.15 * (2.0 * PI * freq * t).sin()) as f32;
            }
        }
        let mut out_byp = src_byp.clone();
        sur_byp.process_interleaved_f32(&mut out_byp);
        for i in lat..n_byp {
            for c in 0..8 {
                let diff = (out_byp[i * 8 + c] - src_byp[(i - lat) * 8 + c]).abs();
                assert!(diff < 1e-5, "7.1 bypass mismatch at frame {i} ch {c}: diff={diff}");
            }
        }

        // 3. Full gain-linked 7.1 surround processing: asymmetric bed channel gains MUST preserve
        //    exact relative balance (< 0.25 dB tilt) while obeying strict -1.0 dBTP ceiling on ALL 8 ch!
        let mut p = DspParams::default();
        p.final_drive_db = 4.0;
        p.power_pct = 80.0;
        p.range_pct = 75.0;
        p.output_ceiling_dbtp = -1.0;
        let ceil_lin = 10.0_f64.powf((-1.0 + 0.08) / 20.0);

        for ch in [6usize, 8] {
            let mut sur = SurroundProcessor::new(sr, ch, p);
            let frames = sr as usize * 2;
            // Same broadband source scaled by fixed panning weights on bed channels + 55 Hz on LFE (ch 3)
            let bed_scales: [f64; 8] = [0.70, 0.70, 1.00, 0.00, 0.35, 0.35, 0.25, 0.25];
            let mut buf = vec![0.0_f32; frames * ch];
            for i in 0..frames {
                let t = i as f64 / sr as f64;
                let env = 0.4 + 0.6 * (-((t % 0.4) / 0.08)).exp();
                let bed_sig = env
                    * (0.18 * (2.0 * PI * 90.0 * t).sin()
                        + 0.14 * (2.0 * PI * 650.0 * t).sin()
                        + 0.10 * (2.0 * PI * 2800.0 * t).sin()
                        + 0.05 * (2.0 * PI * 7500.0 * t).sin());
                let lfe_sig = env * 0.45 * (2.0 * PI * 50.0 * t).sin();
                for c in 0..ch {
                    buf[i * ch + c] = if c == 3 {
                        lfe_sig as f32
                    } else {
                        (bed_sig * bed_scales[c]) as f32
                    };
                }
            }
            sur.process_interleaved_f32(&mut buf);

            let mut rms = [0.0_f64; 8];
            let mut max_pk = [0.0_f64; 8];
            for i in (sr as usize)..frames {
                for c in 0..ch {
                    let v = buf[i * ch + c] as f64;
                    assert!(v.is_finite(), "Non-finite output on {ch}ch ch {c}");
                    rms[c] += v * v;
                    if v.abs() > max_pk[c] {
                        max_pk[c] = v.abs();
                    }
                }
            }
            for c in 0..ch {
                rms[c] = (rms[c] / (sr as f64)).sqrt();
                assert!(
                    max_pk[c] <= ceil_lin,
                    "{ch}ch channel {c} exceeded -1.0 dBTP ceiling: peak={:.4} (limit={ceil_lin:.4})",
                    max_pk[c]
                );
            }
            // Verify relative balance between Center (1.0) and Left Surround (0.35 -> -9.12 dB) stayed locked!
            let expected_ratio_db = 20.0 * (bed_scales[4] / bed_scales[2]).log10();
            let actual_ratio_db = 20.0 * (rms[4] / rms[2].max(1e-12)).log10();
            assert!(
                (actual_ratio_db - expected_ratio_db).abs() < 0.35,
                "{ch}ch surround image tilted! expected Ls/C={expected_ratio_db:+.2} dB, got {actual_ratio_db:+.2} dB"
            );
            // Verify LFE stayed energetic (not gated off or dropped)
            assert!(rms[3] > 0.10, "{ch}ch LFE dropped unexpectedly: rms={:.4}", rms[3]);
            // Verify active compression & loudness increase occurred
            let m = sur.metrics();
            assert!(m.output_true_peak_dbtp <= -0.9);
            assert!(m.output_rms_db.is_finite());
        }
    }
}

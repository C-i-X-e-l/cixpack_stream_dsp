"""Pure-NumPy stream audio analyzer (LUFS, LRA, 4x True Peak, 7-band spectrum, stereo)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import BAND_LABELS

BAND_EDGES_HZ: tuple[tuple[float, float], ...] = (
    (20.0, 60.0),
    (60.0, 150.0),
    (150.0, 400.0),
    (400.0, 1200.0),
    (1200.0, 3500.0),
    (3500.0, 9000.0),
    (9000.0, 20000.0),
)


@dataclass(frozen=True)
class AudioAnalysis:
    """Stream metering summary for an audio buffer."""

    duration_sec: float
    integrated_lufs: float
    short_term_max_lufs: float
    lra_lu: float
    rms_dbfs: float
    sample_peak_dbfs: float
    true_peak_dbtp: float
    crest_factor_db: float
    stereo_correlation: float
    side_to_mid_db: float
    band_rms_dbfs: tuple[float, ...]


def _k_weighting_mag_sq(freqs_hz: np.ndarray) -> np.ndarray:
    """
    Analytical ITU-R BS.1770-4 K-weighting power transfer function |H_pre(f) * H_rlb(f)|^2.

    Stage 1: High-shelf (+4 dB above ~1681.97 Hz, Q = 0.707175).
    Stage 2: Revised Low-frequency B-weighting (RLB) 2nd-order HPF (~38.135 Hz, Q = 0.500327).
    """
    f = np.maximum(freqs_hz.astype(np.float64), 1e-3)
    s = 1j * 2.0 * np.pi * f

    # Stage 1: Acoustic head-effect shelving filter (ITU-R BS.1770-4 analog prototype)
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh ** 0.4996667741545416
    w1 = 2.0 * np.pi * 1681.974450955533
    q1 = 0.7071752369554196
    h1 = (vh * (s**2) + (vb * w1 / q1) * s + (w1**2)) / (
        (s**2) + (w1 / q1) * s + (w1**2)
    )

    # Stage 2: RLB high-pass filter
    w2 = 2.0 * np.pi * 38.13547087602444
    q2 = 0.5003270373238773
    h2 = (s**2) / ((s**2) + (w2 / q2) * s + (w2**2))

    h = h1 * h2
    return np.real(h * np.conj(h))


def _k_weight_signal(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply ITU-R BS.1770 K-weighting in the frequency domain."""
    n = samples.shape[0]
    if n == 0:
        return samples.copy()
    n_fft = 1 << (n - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    mag = np.sqrt(_k_weighting_mag_sq(freqs))
    out = np.empty_like(samples, dtype=np.float64)
    for ch in range(samples.shape[1]):
        spec = np.fft.rfft(samples[:, ch].astype(np.float64), n=n_fft)
        spec *= mag
        out[:, ch] = np.fft.irfft(spec, n=n_fft)[:n]
    return out


def _estimate_true_peak_4x(samples: np.ndarray) -> float:
    """Estimate 4x oversampled inter-sample true peak via windowed FFT zero-padding."""
    n = samples.shape[0]
    if n == 0:
        return 0.0
    block = 8192
    hop = 6144
    peak = float(np.max(np.abs(samples)))
    for start in range(0, n, hop):
        seg = samples[start : start + block]
        m = seg.shape[0]
        if m < 16:
            break
        n_fft = 1 << (m - 1).bit_length()
        for ch in range(seg.shape[1]):
            spec = np.fft.rfft(seg[:, ch].astype(np.float64), n=n_fft)
            up_spec = np.zeros(n_fft * 2 + 1, dtype=np.complex128)
            up_spec[: spec.size] = spec
            up = np.fft.irfft(up_spec, n=n_fft * 4) * 4.0
            # Trim tiny circular edge effects except on single-block clips
            pad = 64 if m > 256 else 0
            seg_peak = float(np.max(np.abs(up[pad : m * 4 - pad]))) if m * 4 > 2 * pad else float(np.max(np.abs(up)))
            peak = max(peak, seg_peak)
    return peak


def _db(val: float, floor: float = -120.0) -> float:
    if val <= 1e-12:
        return floor
    return max(floor, 20.0 * math.log10(val))


def analyze_audio(samples: np.ndarray, sample_rate: int) -> AudioAnalysis:
    """Compute stream loudness, peak, spectral balance, and stereo metrics."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.repeat(arr[:, None], 2, axis=1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]

    n = arr.shape[0]
    duration = n / float(sample_rate) if sample_rate > 0 else 0.0
    if n == 0:
        return AudioAnalysis(
            duration_sec=0.0,
            integrated_lufs=-120.0,
            short_term_max_lufs=-120.0,
            lra_lu=0.0,
            rms_dbfs=-120.0,
            sample_peak_dbfs=-120.0,
            true_peak_dbtp=-120.0,
            crest_factor_db=0.0,
            stereo_correlation=1.0,
            side_to_mid_db=-120.0,
            band_rms_dbfs=(-120.0,) * len(BAND_EDGES_HZ),
        )

    # 1. RMS, sample peak, 4x true peak, crest factor
    rms_lin = float(np.sqrt(np.mean(arr * arr)))
    sample_peak_lin = float(np.max(np.abs(arr)))
    true_peak_lin = _estimate_true_peak_4x(arr)
    rms_db = _db(rms_lin)
    sample_peak_db = _db(sample_peak_lin)
    true_peak_db = _db(true_peak_lin)
    crest_db = max(0.0, sample_peak_db - rms_db)

    # 2. ITU-R BS.1770 K-weighted Integrated LUFS, Short-Term Max LUFS, and LRA
    kw = _k_weight_signal(arr, sample_rate)
    ch_pwr = kw[:, 0] ** 2 + kw[:, 1] ** 2  # stereo sum per ITU-R BS.1770

    # Momentary 400 ms blocks (100 ms step) for gated integrated loudness
    blk400 = max(1, int(round(0.400 * sample_rate)))
    hop100 = max(1, int(round(0.100 * sample_rate)))
    if n >= blk400:
        csum = np.concatenate(([0.0], np.cumsum(ch_pwr)))
        starts = np.arange(0, n - blk400 + 1, hop100)
        blk_means = (csum[starts + blk400] - csum[starts]) / blk400
    else:
        blk_means = np.array([float(np.mean(ch_pwr))])

    blk_lufs = -0.691 + 10.0 * np.log10(np.maximum(blk_means, 1e-12))
    abs_mask = blk_lufs > -70.0
    if np.any(abs_mask):
        ungated = -0.691 + 10.0 * math.log10(max(float(np.mean(blk_means[abs_mask])), 1e-12))
        rel_mask = abs_mask & (blk_lufs >= ungated - 10.0)
        if np.any(rel_mask):
            integrated_lufs = -0.691 + 10.0 * math.log10(
                max(float(np.mean(blk_means[rel_mask])), 1e-12)
            )
        else:
            integrated_lufs = ungated
    else:
        integrated_lufs = -120.0

    # Short-term 3.0 s blocks (100 ms step) for Short-Term Max & EBU R128 LRA
    blk3s = max(1, int(round(3.0 * sample_rate)))
    if n >= blk3s:
        csum = np.concatenate(([0.0], np.cumsum(ch_pwr)))
        starts3 = np.arange(0, n - blk3s + 1, hop100)
        st_means = (csum[starts3 + blk3s] - csum[starts3]) / blk3s
        st_lufs = -0.691 + 10.0 * np.log10(np.maximum(st_means, 1e-12))
        short_term_max = float(np.max(st_lufs))
        st_abs = st_lufs > -70.0
        if np.any(st_abs):
            st_mean_all = -0.691 + 10.0 * math.log10(max(float(np.mean(st_means[st_abs])), 1e-12))
            st_rel = st_abs & (st_lufs >= st_mean_all - 20.0)
            if np.count_nonzero(st_rel) >= 2:
                vals = st_lufs[st_rel]
                lra = float(np.percentile(vals, 95) - np.percentile(vals, 10))
            else:
                lra = 0.0
        else:
            lra = 0.0
    else:
        short_term_max = integrated_lufs
        lra = 0.0

    # 3. Stereo phase correlation & Side/Mid ratio
    l_ch = arr[:, 0]
    r_ch = arr[:, 1]
    denom = math.sqrt(float(np.sum(l_ch * l_ch) * np.sum(r_ch * r_ch)))
    corr = float(np.sum(l_ch * r_ch) / denom) if denom > 1e-12 else 1.0
    mid = 0.5 * (l_ch + r_ch)
    side = 0.5 * (l_ch - r_ch)
    m_rms = math.sqrt(float(np.mean(mid * mid)))
    s_rms = math.sqrt(float(np.mean(side * side)))
    sm_db = _db(s_rms / max(m_rms, 1e-12)) if m_rms > 1e-12 else -120.0

    # 4. 7-band Welch PSD RMS profile
    win_len = min(16384, n)
    n_fft = 1 << (win_len - 1).bit_length()
    win = np.hanning(win_len)
    win_norm = float(np.sum(win * win))
    hop_psd = max(1, win_len // 2)
    psd_acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, max(1, n - win_len + 1), hop_psd):
        seg = arr[start : start + win_len]
        if seg.shape[0] < win_len:
            break
        sl = np.fft.rfft(seg[:, 0] * win, n=n_fft)
        sr = np.fft.rfft(seg[:, 1] * win, n=n_fft)
        # Single-sided power scaling (Parseval)
        pwr = 0.5 * (np.abs(sl) ** 2 + np.abs(sr) ** 2) / (win_norm * n_fft)
        pwr[1:-1] *= 2.0
        psd_acc += pwr
        count += 1
    if count > 0:
        psd_acc /= count

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    band_dbs: list[float] = []
    for f_lo, f_hi in BAND_EDGES_HZ:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        band_pwr = float(np.sum(psd_acc[mask])) if np.any(mask) else 0.0
        band_dbs.append(_db(math.sqrt(max(band_pwr, 0.0))))

    return AudioAnalysis(
        duration_sec=duration,
        integrated_lufs=integrated_lufs,
        short_term_max_lufs=short_term_max,
        lra_lu=lra,
        rms_dbfs=rms_db,
        sample_peak_dbfs=sample_peak_db,
        true_peak_dbtp=true_peak_db,
        crest_factor_db=crest_db,
        stereo_correlation=corr,
        side_to_mid_db=sm_db,
        band_rms_dbfs=tuple(band_dbs),
    )


def format_comparison_report(
    src: AudioAnalysis,
    proc: AudioAnalysis,
    *,
    preset_name: str,
    ref: AudioAnalysis | None = None,
    ref_label: str = "Reference",
) -> str:
    """Format a readable side-by-side stream loudness & 7-band spectral report."""
    lines: list[str] = []
    header = f"=== Stream DSP Report ({preset_name}) ==="
    lines.append(header)
    if ref is not None:
        lines.append(f"{'Metric':<28} {'Input':>10} {'Processed':>10} {ref_label:>12} {'Delta(Ref)':>11}")
        lines.append("-" * 75)
    else:
        lines.append(f"{'Metric':<28} {'Input':>10} {'Processed':>10} {'Delta':>10}")
        lines.append("-" * 62)

    rows = [
        ("Integrated Loudness (LUFS)", src.integrated_lufs, proc.integrated_lufs, ref.integrated_lufs if ref else None),
        ("Short-Term Max (LUFS)", src.short_term_max_lufs, proc.short_term_max_lufs, ref.short_term_max_lufs if ref else None),
        ("Loudness Range (LRA, LU)", src.lra_lu, proc.lra_lu, ref.lra_lu if ref else None),
        ("RMS Level (dBFS)", src.rms_dbfs, proc.rms_dbfs, ref.rms_dbfs if ref else None),
        ("Sample Peak (dBFS)", src.sample_peak_dbfs, proc.sample_peak_dbfs, ref.sample_peak_dbfs if ref else None),
        ("True Peak 4x (dBTP)", src.true_peak_dbtp, proc.true_peak_dbtp, ref.true_peak_dbtp if ref else None),
        ("Crest Factor (dB)", src.crest_factor_db, proc.crest_factor_db, ref.crest_factor_db if ref else None),
        ("Stereo Correlation", src.stereo_correlation, proc.stereo_correlation, ref.stereo_correlation if ref else None),
        ("Side / Mid Ratio (dB)", src.side_to_mid_db, proc.side_to_mid_db, ref.side_to_mid_db if ref else None),
    ]
    for label, v_in, v_out, v_ref in rows:
        if v_ref is not None:
            lines.append(
                f"{label:<28} {v_in:>10.2f} {v_out:>10.2f} {v_ref:>12.2f} {v_out - v_ref:>+11.2f}"
            )
        else:
            lines.append(f"{label:<28} {v_in:>10.2f} {v_out:>10.2f} {v_out - v_in:>+10.2f}")

    lines.append("")
    lines.append("7-Band Spectral RMS Profile (dBFS):")
    for idx, blabel in enumerate(BAND_LABELS):
        b_in = src.band_rms_dbfs[idx]
        b_out = proc.band_rms_dbfs[idx]
        if ref is not None:
            b_ref = ref.band_rms_dbfs[idx]
            lines.append(
                f"  Band {idx + 1} {blabel:<24} {b_in:>8.2f} {b_out:>10.2f} {b_ref:>12.2f} {b_out - b_ref:>+11.2f}"
            )
        else:
            lines.append(f"  Band {idx + 1} {blabel:<24} {b_in:>8.2f} {b_out:>10.2f} {b_out - b_in:>+10.2f}")

    return "\n".join(lines)

"""ctypes FFI bridge to the zero-dependency Rust 7-band stream DSP cdylib."""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from .config import NUM_BANDS, NUM_CROSSOVERS, NUM_STEREO_ZONES, StreamDspConfig
from .pcm import decode_pcm, encode_pcm

ENV_NATIVE_LIB = "CIXPACK_STREAM_DSP_LIB"
NUM_STEREO_BANDS = 5


class _CDspParams(ctypes.Structure):
    """Exact mirror of Rust `#[repr(C)] struct DspParams` — verified at load time via `dsp_params_size()`."""

    _fields_ = [
        # Core toggles and primary controls
        ("enabled", ctypes.c_uint32),
        ("phase_rotator_enabled", ctypes.c_uint32),
        ("agc_enabled", ctypes.c_uint32),
        ("bass_mono_enabled", ctypes.c_uint32),
        ("stereo_width_enabled", ctypes.c_uint32),
        ("input_gain_db", ctypes.c_float),
        ("final_drive_db", ctypes.c_float),
        ("range_pct", ctypes.c_float),
        ("power_pct", ctypes.c_float),
        ("speed_pct", ctypes.c_float),
        ("deep_bass_db", ctypes.c_float),
        ("bass_shape_pct", ctypes.c_float),
        ("stereo_width_pct", ctypes.c_float),
        ("bass_mono_freq_hz", ctypes.c_float),
        ("output_ceiling_dbtp", ctypes.c_float),
        ("agc_freeze_db", ctypes.c_float),
        ("agc_max_range_db", ctypes.c_float),
        ("band_coupling_pct", ctypes.c_float),
        ("bass_clip_pct", ctypes.c_float),
        ("clipper_softness_pct", ctypes.c_float),
        ("band_trim_db", ctypes.c_float * NUM_BANDS),
        # Tone, gating, multiband dynamics, stereo imaging, and per-band expert arrays
        ("mid_bass_db", ctypes.c_float),
        ("presence_db", ctypes.c_float),
        ("highs_db", ctypes.c_float),
        ("agc_gate_slow_db", ctypes.c_float),
        ("agc_gate_persist_ms", ctypes.c_float),
        ("agc_speed_pct", ctypes.c_float),
        ("agc_sidechain_hpf_hz", ctypes.c_float),
        ("progressive_release_pct", ctypes.c_float),
        ("glue_density_pct", ctypes.c_float),
        ("noise_gate_depth_db", ctypes.c_float),
        ("kick_punch_pct", ctypes.c_float),
        ("bass_warmth_pct", ctypes.c_float),
        ("hf_limit_db", ctypes.c_float),
        ("clip_vs_limit_pct", ctypes.c_float),
        ("stereo_band_trim_pct", ctypes.c_float * NUM_STEREO_ZONES),
        ("stereo_max_boost_db", ctypes.c_float),
        ("stereo_max_atten_db", ctypes.c_float),
        ("band_attack_scale", ctypes.c_float * NUM_BANDS),
        ("band_release_scale", ctypes.c_float * NUM_BANDS),
        ("band_thresh_offset_db", ctypes.c_float * NUM_BANDS),
        ("band_lim_offset_db", ctypes.c_float * NUM_BANDS),
        # Source restoration, 2-band AGC coupling, pre-multiband glue, noise-gate floor, treble trim
        ("transient_restore_pct", ctypes.c_float),
        ("agc_bass_coupling_pct", ctypes.c_float),
        ("wb1_density_pct", ctypes.c_float),
        ("noise_gate_thresh_db", ctypes.c_float),
        ("final_treble_db", ctypes.c_float),
        # Dynamic bass impact and bass punch
        ("bass_impact_pct", ctypes.c_float),
        ("bass_punch_pct", ctypes.c_float),
        # Transient restorer toggle, De-Harsh toggle & speed, custom 7-band crossovers, output & section controls
        ("transient_restore_enabled", ctypes.c_uint32),
        ("deharsh_enabled", ctypes.c_uint32),
        ("deharsh_speed_pct", ctypes.c_float),
        ("crossover_freqs_hz", ctypes.c_float * NUM_CROSSOVERS),
        ("output_gain_db", ctypes.c_float),
        ("output_auto_gain_enabled", ctypes.c_uint32),
        ("multiband_enabled", ctypes.c_uint32),
        ("density_enabled", ctypes.c_uint32),
        ("punch_enabled", ctypes.c_uint32),
        ("low_end_enabled", ctypes.c_uint32),
        ("clarity_enabled", ctypes.c_uint32),
        ("final_limiter_enabled", ctypes.c_uint32),
        ("agc_target_db", ctypes.c_float),
        ("band_mute_mask", ctypes.c_uint32),
        ("band_solo_mask", ctypes.c_uint32),
        ("output_target_lock_enabled", ctypes.c_uint32),
        ("output_lufs_target_db", ctypes.c_float),
        ("stereo_preserve_pan_enabled", ctypes.c_uint32),
    ]


class _CDspMetrics(ctypes.Structure):
    """Exact mirror of Rust `#[repr(C)] struct DspMetrics` — verified at load time via `dsp_metrics_size()`."""

    _fields_ = [
        ("input_rms_db", ctypes.c_float),
        ("output_rms_db", ctypes.c_float),
        ("output_true_peak_dbtp", ctypes.c_float),
        ("agc_gain_db", ctypes.c_float),
        ("band_gain_db", ctypes.c_float * NUM_BANDS),
        ("final_limiter_gr_db", ctypes.c_float),
        ("clip_activity_pct", ctypes.c_float),
        ("glue_gr_db", ctypes.c_float),
        ("stereo_band_gain_db", ctypes.c_float * NUM_STEREO_BANDS),
        # Pre-multiband glue, bass AGC, and transient restorer telemetry
        ("wb1_gr_db", ctypes.c_float),
        ("agc_bass_gain_db", ctypes.c_float),
        ("transient_boost_db", ctypes.c_float),
    ]


@dataclass(frozen=True)
class DspMetricsSnapshot:
    """Real-time DSP telemetry snapshot."""

    input_rms_db: float
    output_rms_db: float
    output_true_peak_dbtp: float
    agc_gain_db: float
    band_gain_db: tuple[float, ...]
    final_limiter_gr_db: float
    clip_activity_pct: float
    glue_gr_db: float = 0.0
    stereo_band_gain_db: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    wb1_gr_db: float = 0.0
    agc_bass_gain_db: float = 0.0
    transient_boost_db: float = 0.0


_LIB_CACHE: ctypes.CDLL | None = None
_LIB_LOAD_LOCK = threading.Lock()


def _candidate_library_paths() -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    if sys.platform.startswith("win"):
        names = ["cixpack_stream_dsp.dll"]
    elif sys.platform == "darwin":
        names = ["libcixpack_stream_dsp.dylib", "cixpack_stream_dsp.dylib"]
    else:
        names = ["libcixpack_stream_dsp.so", "cixpack_stream_dsp.so"]

    candidates: list[Path] = []
    env_override = os.environ.get(ENV_NATIVE_LIB)
    if env_override:
        candidates.append(Path(env_override))
    for name in names:
        candidates.append(pkg_dir / "native" / name)
        candidates.append(repo_root / "rust" / "target" / "release" / name)
        candidates.append(repo_root / "rust" / "target" / "debug" / name)
    return candidates


def find_native_library() -> Path:
    """Locate the compiled Rust cdylib (.so / .dll / .dylib)."""
    candidates = _candidate_library_paths()
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Native cixpack_stream_dsp library not found (searched: {searched}). "
        "Build with `cargo build --release` inside rust/ and copy into cixpack_stream_dsp/native/."
    )


def load_native_library() -> ctypes.CDLL:
    """Load, bind, and ABI-size-verify the Rust DSP cdylib."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    with _LIB_LOAD_LOCK:
        if _LIB_CACHE is not None:
            return _LIB_CACHE

        lib_path = find_native_library()
        lib = ctypes.CDLL(str(lib_path))

        lib.dsp_params_size.argtypes = []
        lib.dsp_params_size.restype = ctypes.c_uint32

        lib.dsp_metrics_size.argtypes = []
        lib.dsp_metrics_size.restype = ctypes.c_uint32

        rust_params_sz = int(lib.dsp_params_size())
        py_params_sz = ctypes.sizeof(_CDspParams)
        if rust_params_sz != py_params_sz:
            raise RuntimeError(
                f"C-ABI DspParams size mismatch: Rust={rust_params_sz} bytes vs Python={py_params_sz} bytes"
            )

        rust_metrics_sz = int(lib.dsp_metrics_size())
        py_metrics_sz = ctypes.sizeof(_CDspMetrics)
        if rust_metrics_sz != py_metrics_sz:
            raise RuntimeError(
                f"C-ABI DspMetrics size mismatch: Rust={rust_metrics_sz} bytes vs Python={py_metrics_sz} bytes"
            )

        lib.dsp_new.argtypes = [ctypes.c_uint32, ctypes.POINTER(_CDspParams)]
        lib.dsp_new.restype = ctypes.c_void_p

        lib.dsp_free.argtypes = [ctypes.c_void_p]
        lib.dsp_free.restype = None

        lib.dsp_update_params.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CDspParams)]
        lib.dsp_update_params.restype = None

        lib.dsp_reset.argtypes = [ctypes.c_void_p]
        lib.dsp_reset.restype = None

        lib.dsp_reset_loudness_meters.argtypes = [ctypes.c_void_p]
        lib.dsp_reset_loudness_meters.restype = None

        lib.dsp_latency_samples.argtypes = [ctypes.c_void_p]
        lib.dsp_latency_samples.restype = ctypes.c_uint32

        lib.dsp_process_interleaved_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.dsp_process_interleaved_f32.restype = None

        lib.dsp_process_interleaved_f32_ch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint32,
        ]
        lib.dsp_process_interleaved_f32_ch.restype = None

        lib.dsp_get_metrics.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CDspMetrics)]
        lib.dsp_get_metrics.restype = None

        lib.dsp_default_params.argtypes = [ctypes.POINTER(_CDspParams)]
        lib.dsp_default_params.restype = None

        _LIB_CACHE = lib
        return lib


def config_to_c_params(cfg: StreamDspConfig) -> _CDspParams:
    def _arr(vals: list[float], n: int):
        return (ctypes.c_float * n)(*(float(v) for v in vals[:n]))

    return _CDspParams(
        enabled=1 if cfg.enabled else 0,
        phase_rotator_enabled=1 if cfg.phase_rotator else 0,
        agc_enabled=1 if cfg.agc_enabled else 0,
        bass_mono_enabled=1 if cfg.bass_mono_enabled else 0,
        stereo_width_enabled=1 if cfg.stereo_width_enabled else 0,
        input_gain_db=float(cfg.input_gain_db),
        final_drive_db=float(cfg.final_drive_db),
        range_pct=float(cfg.range_pct),
        power_pct=float(cfg.power_pct),
        speed_pct=float(cfg.speed_pct),
        deep_bass_db=float(cfg.deep_bass_db),
        bass_shape_pct=float(cfg.bass_shape_pct),
        stereo_width_pct=float(cfg.stereo_width_pct),
        bass_mono_freq_hz=float(cfg.bass_mono_freq_hz),
        output_ceiling_dbtp=float(cfg.output_ceiling_dbtp),
        agc_freeze_db=float(cfg.agc_freeze_db),
        agc_max_range_db=float(cfg.agc_max_range_db),
        band_coupling_pct=float(cfg.band_coupling_pct),
        bass_clip_pct=float(cfg.bass_clip_pct),
        clipper_softness_pct=float(cfg.clipper_softness_pct),
        band_trim_db=_arr(cfg.band_trim_db, NUM_BANDS),
        mid_bass_db=float(cfg.mid_bass_db),
        presence_db=float(cfg.presence_db),
        highs_db=float(cfg.highs_db),
        agc_gate_slow_db=float(cfg.agc_gate_slow_db),
        agc_gate_persist_ms=float(cfg.agc_gate_persist_ms),
        agc_speed_pct=float(cfg.agc_speed_pct),
        agc_sidechain_hpf_hz=float(cfg.agc_sidechain_hpf_hz),
        progressive_release_pct=float(cfg.progressive_release_pct),
        glue_density_pct=float(cfg.glue_density_pct),
        noise_gate_depth_db=float(cfg.noise_gate_depth_db),
        kick_punch_pct=float(cfg.kick_punch_pct),
        bass_warmth_pct=float(cfg.bass_warmth_pct),
        hf_limit_db=float(cfg.hf_limit_db),
        clip_vs_limit_pct=float(cfg.clip_vs_limit_pct),
        stereo_band_trim_pct=_arr(cfg.stereo_band_trim_pct, NUM_STEREO_ZONES),
        stereo_max_boost_db=float(cfg.stereo_max_boost_db),
        stereo_max_atten_db=float(cfg.stereo_max_atten_db),
        band_attack_scale=_arr(cfg.band_attack_scale, NUM_BANDS),
        band_release_scale=_arr(cfg.band_release_scale, NUM_BANDS),
        band_thresh_offset_db=_arr(cfg.band_thresh_offset_db, NUM_BANDS),
        band_lim_offset_db=_arr(cfg.band_lim_offset_db, NUM_BANDS),
        transient_restore_pct=float(cfg.transient_restore_pct),
        agc_bass_coupling_pct=float(cfg.agc_bass_coupling_pct),
        wb1_density_pct=float(cfg.wb1_density_pct),
        noise_gate_thresh_db=float(cfg.noise_gate_thresh_db),
        final_treble_db=float(cfg.final_treble_db),
        bass_impact_pct=float(cfg.bass_impact_pct),
        bass_punch_pct=float(cfg.bass_punch_pct),
        transient_restore_enabled=1 if cfg.transient_restore_enabled else 0,
        deharsh_enabled=1 if cfg.deharsh_enabled else 0,
        deharsh_speed_pct=float(cfg.deharsh_speed_pct),
        crossover_freqs_hz=_arr(cfg.crossover_freqs_hz, NUM_CROSSOVERS),
        output_gain_db=float(cfg.output_gain_db),
        output_auto_gain_enabled=1 if cfg.output_auto_gain_enabled else 0,
        multiband_enabled=1 if cfg.multiband_enabled else 0,
        density_enabled=1 if cfg.density_enabled else 0,
        punch_enabled=1 if cfg.punch_enabled else 0,
        low_end_enabled=1 if cfg.low_end_enabled else 0,
        clarity_enabled=1 if cfg.clarity_enabled else 0,
        final_limiter_enabled=1 if cfg.final_limiter_enabled else 0,
        agc_target_db=float(cfg.agc_target_db),
        band_mute_mask=0,
        band_solo_mask=0,
        output_target_lock_enabled=1 if cfg.output_target_lock_enabled else 0,
        output_lufs_target_db=float(cfg.output_lufs_target_db),
        stereo_preserve_pan_enabled=1 if cfg.stereo_preserve_pan_enabled else 0,
    )


class StreamDspEngine:
    """Stateful real-time 7-band stream processor instance backed by the Rust cdylib.

    Each instance holds its own Rust state and per-instance lock, so multiple independent
    stereo streams can run concurrently across CPU cores while preventing any FFI race
    between worker processing and ``close()`` on async cancellation.
    """

    def __init__(self, sample_rate: int = 44100, config: StreamDspConfig | None = None) -> None:
        self.sample_rate = int(sample_rate)
        self.config = config if config is not None else StreamDspConfig()
        self._lock = threading.Lock()
        self._lib = load_native_library()
        c_params = config_to_c_params(self.config)
        handle = self._lib.dsp_new(ctypes.c_uint32(self.sample_rate), ctypes.byref(c_params))
        if not handle:
            raise RuntimeError("dsp_new returned null handle")
        self._handle: int | None = int(handle)

    @property
    def latency_samples(self) -> int:
        with self._lock:
            if not self._handle:
                return 0
            return int(self._lib.dsp_latency_samples(ctypes.c_void_p(self._handle)))

    def update_config(self, config: StreamDspConfig) -> None:
        """Smoothly apply updated DSP parameters mid-stream with zero clicks or resets."""
        with self._lock:
            self.config = config
            if not self._handle:
                return
            c_params = config_to_c_params(config)
            self._lib.dsp_update_params(ctypes.c_void_p(self._handle), ctypes.byref(c_params))

    def reset(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.dsp_reset(ctypes.c_void_p(self._handle))

    def reset_loudness_meters(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.dsp_reset_loudness_meters(ctypes.c_void_p(self._handle))

    def process_array(self, samples: np.ndarray, *, in_place: bool = False) -> np.ndarray:
        """Process a float32 audio array of shape ``(frames, channels)``.

        - ``1ch`` (mono) and ``2ch`` (stereo): full 11-stage 7-band processing.
        - ``3..8ch`` (up to 7.1 surround): full 11-stage gain-linked multichannel surround
          processing with ITU-R BS.1770-4 bed weighting and phase-aligned LFE handling.
        - ``0ch``, ``>8ch``, or ``ndim > 2``: raises ``ValueError``.
        """
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

        orig_channels = int(arr.shape[1])
        if orig_channels < 1 or orig_channels > 8:
            raise ValueError(
                f"Unsupported channel count {orig_channels}; expected 1..8 channels (mono through 7.1)"
            )

        with self._lock:
            if not self._handle:
                raise RuntimeError("StreamDspEngine has been closed")
            if arr.shape[0] == 0:
                return arr if (in_place and arr.flags["WRITEABLE"]) else arr.copy()

            if orig_channels == 1:
                work = np.ascontiguousarray(np.repeat(arr, 2, axis=1), dtype=np.float32)
                frames = work.shape[0]
                ptr = work.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._lib.dsp_process_interleaved_f32(
                    ctypes.c_void_p(self._handle),
                    ptr,
                    ctypes.c_size_t(frames),
                )
            elif orig_channels == 2:
                if (
                    in_place
                    and arr.flags["C_CONTIGUOUS"]
                    and arr.flags["WRITEABLE"]
                    and arr.dtype == np.float32
                ):
                    work = arr
                else:
                    work = np.ascontiguousarray(arr, dtype=np.float32).copy()
                frames = work.shape[0]
                ptr = work.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._lib.dsp_process_interleaved_f32(
                    ctypes.c_void_p(self._handle),
                    ptr,
                    ctypes.c_size_t(frames),
                )
            else:
                if (
                    in_place
                    and arr.flags["C_CONTIGUOUS"]
                    and arr.flags["WRITEABLE"]
                    and arr.dtype == np.float32
                ):
                    work = arr
                else:
                    work = np.ascontiguousarray(arr, dtype=np.float32).copy()
                frames = work.shape[0]
                ptr = work.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._lib.dsp_process_interleaved_f32_ch(
                    ctypes.c_void_p(self._handle),
                    ptr,
                    ctypes.c_size_t(frames),
                    ctypes.c_uint32(orig_channels),
                )

        if orig_channels == 1:
            mono = 0.5 * (work[:, 0:1] + work[:, 1:2])
            if in_place and arr.shape[1] == 1 and arr.flags["WRITEABLE"]:
                arr[:] = mono
                return arr
            return mono
        return work

    def process_pcm_bytes(self, data: bytes, pcm_format: str = "f32le", channels: int = 2) -> bytes:
        """Process a chunk of raw interleaved PCM bytes and return processed bytes in the same format."""
        if channels < 1 or channels > 8:
            raise ValueError(
                f"Unsupported channel count {channels}; expected 1..8 channels (mono through 7.1)"
            )
        if not data:
            return b""
        fmt = pcm_format.lower()
        if fmt in ("f32le", "pcm_f32le") and channels >= 2:
            frame_bytes = 4 * channels
            frames = len(data) // frame_bytes
            if frames == 0:
                return b""
            arr = (
                np.frombuffer(data[: frames * frame_bytes], dtype="<f4")
                .copy()
                .reshape(frames, channels)
            )
            self.process_array(arr, in_place=True)
            return arr.tobytes()

        arr = decode_pcm(data, pcm_format, channels=channels)
        if arr.shape[0] == 0:
            return b""
        out = self.process_array(arr, in_place=True)
        return encode_pcm(out, pcm_format)

    def metrics(self) -> DspMetricsSnapshot:
        """Snapshot live DSP telemetry (RMS, true peak, AGC, 7-band GR, glue GR, stereo gains, limiter)."""
        with self._lock:
            if not self._handle:
                raise RuntimeError("StreamDspEngine has been closed")
            raw = _CDspMetrics()
            self._lib.dsp_get_metrics(ctypes.c_void_p(self._handle), ctypes.byref(raw))
        return DspMetricsSnapshot(
            input_rms_db=float(raw.input_rms_db),
            output_rms_db=float(raw.output_rms_db),
            output_true_peak_dbtp=float(raw.output_true_peak_dbtp),
            agc_gain_db=float(raw.agc_gain_db),
            band_gain_db=tuple(float(raw.band_gain_db[i]) for i in range(NUM_BANDS)),
            final_limiter_gr_db=float(raw.final_limiter_gr_db),
            clip_activity_pct=float(raw.clip_activity_pct),
            glue_gr_db=float(raw.glue_gr_db),
            stereo_band_gain_db=tuple(float(raw.stereo_band_gain_db[i]) for i in range(NUM_STEREO_BANDS)),
            wb1_gr_db=float(raw.wb1_gr_db),
            agc_bass_gain_db=float(raw.agc_bass_gain_db),
            transient_boost_db=float(raw.transient_boost_db),
        )

    def close(self) -> None:
        with self._lock:
            handle = self._handle
            if handle:
                self._handle = None
                self._lib.dsp_free(ctypes.c_void_p(handle))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

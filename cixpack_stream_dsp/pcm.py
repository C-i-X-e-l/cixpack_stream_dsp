"""PCM byte-buffer encode/decode helpers (s16le, s24le, s32le, f32le, u8)."""

from __future__ import annotations

import numpy as np

# Process 24-bit PCM in L2-cache-friendly chunks to avoid large peak allocations
_S24_CHUNK_SAMPLES = 65536

SUPPORTED_PCM_FORMATS: frozenset[str] = frozenset(
    {
        "f32le",
        "pcm_f32le",
        "s16le",
        "pcm_s16le",
        "s24le",
        "pcm_s24le",
        "s32le",
        "pcm_s32le",
        "u8",
        "pcm_u8",
    }
)


def bytes_per_sample(pcm_format: str) -> int:
    """Return byte width per channel sample for ``pcm_format``."""
    fmt = pcm_format.lower()
    if fmt in ("f32le", "pcm_f32le", "s32le", "pcm_s32le"):
        return 4
    if fmt in ("s24le", "pcm_s24le"):
        return 3
    if fmt in ("s16le", "pcm_s16le"):
        return 2
    if fmt in ("u8", "pcm_u8"):
        return 1
    raise ValueError(f"Unsupported PCM format: {pcm_format!r}")


def decode_pcm(data: bytes, pcm_format: str, channels: int = 2) -> np.ndarray:
    """Decode raw interleaved PCM bytes into a contiguous float32 array of shape ``(frames, channels)``."""
    if channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")
    fmt = pcm_format.lower()
    if not data:
        return np.zeros((0, channels), dtype=np.float32)

    if fmt in ("f32le", "pcm_f32le"):
        usable = (len(data) // (4 * channels)) * (4 * channels)
        if usable == 0:
            return np.zeros((0, channels), dtype=np.float32)
        arr = np.frombuffer(data, dtype="<f4", count=usable // 4).astype(np.float32, copy=True)
    elif fmt in ("s16le", "pcm_s16le"):
        usable = (len(data) // (2 * channels)) * (2 * channels)
        if usable == 0:
            return np.zeros((0, channels), dtype=np.float32)
        arr = np.frombuffer(data, dtype="<i2", count=usable // 2).astype(np.float32)
        arr *= np.float32(1.0 / 32768.0)
    elif fmt in ("s32le", "pcm_s32le"):
        usable = (len(data) // (4 * channels)) * (4 * channels)
        if usable == 0:
            return np.zeros((0, channels), dtype=np.float32)
        arr = np.frombuffer(data, dtype="<i4", count=usable // 4).astype(np.float32)
        arr *= np.float32(1.0 / 2147483648.0)
    elif fmt in ("s24le", "pcm_s24le"):
        usable = (len(data) // (3 * channels)) * (3 * channels)
        if usable == 0:
            return np.zeros((0, channels), dtype=np.float32)
        n_samples = usable // 3
        raw = np.frombuffer(data, dtype=np.uint8, count=usable).reshape(n_samples, 3)
        arr = np.empty(n_samples, dtype=np.float32)
        scale = np.float32(1.0 / 2147483648.0)
        packed = np.empty((min(n_samples, _S24_CHUNK_SAMPLES), 4), dtype=np.uint8)
        packed[:, 0] = 0
        for start in range(0, n_samples, _S24_CHUNK_SAMPLES):
            end = min(start + _S24_CHUNK_SAMPLES, n_samples)
            chunk = packed[: end - start]
            chunk[:, 1:4] = raw[start:end]
            np.multiply(chunk.view("<i4").reshape(-1), scale, out=arr[start:end], casting="unsafe")
    elif fmt in ("u8", "pcm_u8"):
        usable = (len(data) // channels) * channels
        if usable == 0:
            return np.zeros((0, channels), dtype=np.float32)
        arr = np.frombuffer(data, dtype=np.uint8, count=usable).astype(np.float32)
        arr -= np.float32(128.0)
        arr *= np.float32(1.0 / 128.0)
    else:
        raise ValueError(f"Unsupported PCM format: {pcm_format!r}")

    frames = arr.size // channels
    return arr[: frames * channels].reshape(frames, channels)


def encode_pcm(samples: np.ndarray, pcm_format: str) -> bytes:
    """Encode a float32 array of shape ``(frames, channels)`` back into raw interleaved PCM bytes."""
    fmt = pcm_format.lower()
    flat = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return b""

    if fmt in ("f32le", "pcm_f32le"):
        return flat.astype("<f4", copy=False).tobytes()
    clipped = np.clip(flat, np.float32(-1.0), np.float32(1.0))
    if not np.isfinite(clipped).all():
        np.nan_to_num(clipped, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    if fmt in ("s16le", "pcm_s16le"):
        clipped *= np.float32(32767.0)
        np.rint(clipped, out=clipped)
        return clipped.astype("<i2").tobytes()
    if fmt in ("s32le", "pcm_s32le"):
        # Use float64 only for 32-bit int full precision at extremes
        scaled = np.rint(clipped.astype(np.float64) * 2147483647.0).clip(
            -2147483648.0, 2147483647.0
        )
        return scaled.astype("<i4").tobytes()
    if fmt in ("s24le", "pcm_s24le"):
        n_samples = clipped.size
        out = bytearray(n_samples * 3)
        out_view = np.frombuffer(out, dtype=np.uint8).reshape(n_samples, 3)
        for start in range(0, n_samples, _S24_CHUNK_SAMPLES):
            end = min(start + _S24_CHUNK_SAMPLES, n_samples)
            chunk = clipped[start:end] * np.float32(8388607.0)
            np.rint(chunk, out=chunk)
            i32 = chunk.astype("<i4")
            out_view[start:end] = i32.view(np.uint8).reshape(-1, 4)[:, :3]
        return bytes(out)
    if fmt in ("u8", "pcm_u8"):
        clipped *= np.float32(127.0)
        clipped += np.float32(128.0)
        np.rint(clipped, out=clipped)
        return clipped.astype(np.uint8).tobytes()
    raise ValueError(f"Unsupported PCM format: {pcm_format!r}")

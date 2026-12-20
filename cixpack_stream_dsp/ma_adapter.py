"""Music Assistant post-crossfade PCM stream adapter with live parameter hot-reload."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .ma_config import is_player_stream_enabled_fast, resolve_player_stream_config
from .pcm import SUPPORTED_PCM_FORMATS, bytes_per_sample

if TYPE_CHECKING:
    from .py_processor import StreamDspEngine

LOGGER = logging.getLogger(__name__)

# Maximum lookahead + oversampler group delay across 8 kHz..192 kHz is 1029 frames
_MAX_DRY_TAIL_FRAMES = 1200


def _pcm_format_string(pcm_format: Any) -> str | None:
    """Normalize a Music Assistant AudioFormat or string into a supported PCM format ID.

    Returns ``None`` for unsupported formats (such as big-endian PCM, 64-bit float,
    or encoded streams) so the wrapper safely passes bytes through untouched instead
    of misinterpreting them as ``f32le``.
    """
    if isinstance(pcm_format, str):
        val_l = pcm_format.strip().lower()
        return val_l if val_l in SUPPORTED_PCM_FORMATS else None
    content_type = getattr(pcm_format, "content_type", None)
    if content_type is not None:
        val = getattr(content_type, "value", None)
        val_l = str(val if val is not None else content_type).strip().lower()
        if val_l in SUPPORTED_PCM_FORMATS:
            return val_l
        if val_l and val_l != "pcm":
            return None
    bit_depth = int(getattr(pcm_format, "bit_depth", 0) or 0)
    if bit_depth == 8:
        return "u8"
    if bit_depth == 16:
        return "s16le"
    if bit_depth == 24:
        return "s24le"
    if bit_depth == 32:
        return "f32le"
    return None


def _start_engine_sync(
    sample_rate: int,
    active_cfg: Any,
    fmt_str: str,
    channels: int,
    frame_bytes: int,
    player_id: str | None,
    *,
    ramp_from_dry: bool,
    prime_pcm: bytes,
) -> tuple[StreamDspEngine, int]:
    """Lazily import/warm JIT and construct a StreamDspEngine inside a worker thread."""
    from .py_processor import StreamDspEngine, warmup_jit

    warmup_jit(sample_rate)
    skip_frames = 0
    if ramp_from_dry:
        # Start with bypass_mix=0.0, prime internal filters/AGC/delay line with the dry tail,
        # then skip exactly `latency_samples` repeated dry outputs before ramping 0 -> 1 over 25 ms.
        dry_cfg = replace(active_cfg, enabled=False)
        eng = StreamDspEngine(sample_rate=sample_rate, config=dry_cfg)
        lat = eng.latency_samples
        if prime_pcm:
            max_prime = lat * frame_bytes
            tail = prime_pcm[-max_prime:] if len(prime_pcm) > max_prime else prime_pcm
            if tail:
                eng.process_pcm_bytes(tail, fmt_str, channels)
        skip_frames = lat
    else:
        eng = StreamDspEngine(sample_rate=sample_rate, config=active_cfg)

    LOGGER.info(
        "Activated 7-band stream processor for %s (preset=%s, drive=%+.1f dB, %d Hz %s %dch)",
        player_id or "stream",
        active_cfg.preset,
        active_cfg.final_drive_db,
        sample_rate,
        fmt_str,
        channels,
    )
    return eng, skip_frames


def _process_chunk_sync(
    eng: StreamDspEngine,
    payload: bytes,
    fmt_str: str,
    channels: int,
    frame_bytes: int,
    skip_frames_remaining: int,
    pending_enable_cfg: Any | None,
) -> tuple[bytes, int, Any | None]:
    """Process one frame-aligned PCM payload, draining mid-stream dry priming seamlessly."""
    if skip_frames_remaining <= 0:
        return (
            eng.process_pcm_bytes(payload, fmt_str, channels),
            0,
            pending_enable_cfg,
        )

    total_frames = len(payload) // frame_bytes
    n_skip = min(total_frames, skip_frames_remaining)
    skip_bytes = n_skip * frame_bytes
    if skip_bytes > 0:
        eng.process_pcm_bytes(payload[:skip_bytes], fmt_str, channels)
        skip_frames_remaining -= n_skip

    if skip_frames_remaining == 0 and pending_enable_cfg is not None:
        eng.update_config(pending_enable_cfg)
        pending_enable_cfg = None

    rest = payload[skip_bytes:]
    if not rest:
        return b"", skip_frames_remaining, pending_enable_cfg
    return (
        eng.process_pcm_bytes(rest, fmt_str, channels),
        skip_frames_remaining,
        pending_enable_cfg,
    )


async def wrap_stream_dsp_stream(
    mass: Any,
    player_id: str | None,
    audio_input: AsyncGenerator[bytes, None],
    pcm_format: Any,
    *,
    explicit_config: Any | None = None,
) -> AsyncGenerator[bytes, None]:
    """
    Wrap a post-crossfade raw PCM async generator with the stateful 7-band DSP engine.

    - Runs once per continuous queue/source stream so synced output groups receive an
      identical phase-locked, gain-locked stream feed at 1x CPU cost, while independent
      players/streams process concurrently across CPU cores via GIL-free Numba kernels.
    - Full gain-linked multichannel surround processing up to 7.1 (1..8ch), while
      unsupported PCM encodings pass through untouched without crashing.
    - Supports live mid-stream OFF <-> ON toggling and slider/preset morphing (~25 ms ramp)
      with zero silence dropout, zero clicks, and zero stream/AirPlay restarts.
    - Preserves exact PCM frame boundaries even if upstream chunks are unaligned.
    """
    # Short-circuit permanently when a static explicit_config is disabled (offline/test use)
    if explicit_config is not None and not explicit_config.enabled:
        async for chunk in audio_input:
            yield chunk
        return

    sample_rate = int(getattr(pcm_format, "sample_rate", 44100) or 44100)
    channels = int(getattr(pcm_format, "channels", 2) or 2)
    fmt_str = _pcm_format_string(pcm_format)

    # Transparent passthrough for unsupported PCM encodings, >7.1 channel counts,
    # or out-of-range sample rates — 1ch..8ch (mono through 7.1 surround) are processed in full.
    if fmt_str is None or not (1 <= channels <= 8) or not (8000 <= sample_rate <= 192000):
        should_log = (
            explicit_config.enabled
            if explicit_config is not None
            else is_player_stream_enabled_fast(mass, player_id)
        )
        if should_log:
            LOGGER.warning(
                "Bypassing stream processor for %s: unsupported format (%d Hz, %dch, %r)",
                player_id or "stream",
                sample_rate,
                channels,
                getattr(pcm_format, "content_type", pcm_format),
            )
        async for chunk in audio_input:
            yield chunk
        return

    frame_bytes = bytes_per_sample(fmt_str) * channels
    max_tail_bytes = _MAX_DRY_TAIL_FRAMES * frame_bytes

    engine: StreamDspEngine | None = None
    last_cfg: Any | None = None
    remainder = bytearray()
    dry_tail = bytearray()
    dry_total_bytes = 0
    yielded_dry = False
    skip_frames_remaining = 0
    pending_enable_cfg: Any | None = None

    try:
        # Initial enable check (avoids building StreamDspConfig or importing Numba when DSP is OFF)
        if explicit_config is not None:
            last_cfg = explicit_config
        elif is_player_stream_enabled_fast(mass, player_id):
            last_cfg = resolve_player_stream_config(mass, player_id)

        if last_cfg is not None and last_cfg.enabled:
            engine, skip_frames_remaining = await asyncio.to_thread(
                _start_engine_sync,
                sample_rate,
                last_cfg,
                fmt_str,
                channels,
                frame_bytes,
                player_id,
                ramp_from_dry=False,
                prime_pcm=b"",
            )

        async for chunk in audio_input:
            if not chunk:
                continue

            # Live parameter hot-reload (catches global toggle/sliders/preset AND per-player overrides)
            if explicit_config is None:
                if engine is None:
                    # Fast 2-lookup path while DSP is OFF (zero disk I/O, zero config rebuild)
                    if is_player_stream_enabled_fast(mass, player_id):
                        updated = resolve_player_stream_config(mass, player_id)
                        if updated.enabled:
                            last_cfg = updated
                            prime_pcm = (
                                bytes(dry_tail)
                                if yielded_dry and (dry_total_bytes % frame_bytes == 0)
                                else b""
                            )
                            dry_tail.clear()
                            engine, skip_frames_remaining = await asyncio.to_thread(
                                _start_engine_sync,
                                sample_rate,
                                updated,
                                fmt_str,
                                channels,
                                frame_bytes,
                                player_id,
                                ramp_from_dry=yielded_dry,
                                prime_pcm=prime_pcm,
                            )
                            if skip_frames_remaining > 0:
                                pending_enable_cfg = updated
                else:
                    updated = resolve_player_stream_config(mass, player_id)
                    if updated != last_cfg:
                        prev_enabled = last_cfg.enabled if last_cfg is not None else False
                        last_cfg = updated
                        if pending_enable_cfg is not None:
                            pending_enable_cfg = updated
                        else:
                            engine.update_config(updated)
                        if prev_enabled != updated.enabled:
                            LOGGER.info(
                                "Stream processor %s live for %s (preset=%s)",
                                "ENABLED" if updated.enabled else "BYPASSED",
                                player_id or "stream",
                                updated.preset,
                            )
                        else:
                            LOGGER.debug(
                                "Live-updated stream processor for %s (preset=%s, drive=%+.1f dB)",
                                player_id or "stream",
                                updated.preset,
                                updated.final_drive_db,
                            )

            # Zero-overhead passthrough while never yet enabled (keeps small rolling dry tail for click-free activation)
            if engine is None:
                yielded_dry = True
                dry_total_bytes += len(chunk)
                if len(chunk) >= max_tail_bytes:
                    dry_tail[:] = chunk[-max_tail_bytes:]
                else:
                    dry_tail.extend(chunk)
                    excess = len(dry_tail) - max_tail_bytes
                    if excess > 0:
                        del dry_tail[:excess]
                yield chunk
                continue

            if remainder:
                remainder.extend(chunk)
                data = bytes(remainder)
                remainder.clear()
            else:
                data = chunk

            usable = (len(data) // frame_bytes) * frame_bytes
            if usable < len(data):
                remainder.extend(data[usable:])
            if usable == 0:
                continue

            payload = data[:usable]
            # Numba @njit(nogil=True) kernel releases GIL inside worker thread so asyncio loop never stalls
            processed, skip_frames_remaining, pending_enable_cfg = await asyncio.to_thread(
                _process_chunk_sync,
                engine,
                payload,
                fmt_str,
                channels,
                frame_bytes,
                skip_frames_remaining,
                pending_enable_cfg,
            )
            if processed:
                yield processed
    finally:
        if engine is not None:
            engine.close()

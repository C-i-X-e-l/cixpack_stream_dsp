"""cixpack_stream_dsp — 7-band HD stream music processor for Music Assistant."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .config import DEFAULT_PRESET as DEFAULT_PRESET
from .config import PRESETS as PRESETS
from .config import StreamDspConfig as StreamDspConfig

if TYPE_CHECKING:
    from .native_bridge import DspMetricsSnapshot, StreamDspEngine

__all__ = [
    "DEFAULT_PRESET",
    "PRESETS",
    "DspMetricsSnapshot",
    "StreamDspEngine",
]


def __getattr__(name: str) -> Any:
    """Lazily import native cdylib bridge only when an engine is actually requested."""
    if name in ("DspMetricsSnapshot", "StreamDspEngine"):
        from . import native_bridge

        return getattr(native_bridge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

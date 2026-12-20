"""Container-safe Numba JIT decorator with automatic writable cache fallback.

When Music Assistant runs as a non-root user or with a read-only ``site-packages``
tree, Numba's default in-tree ``__pycache__`` locator fails writability checks and
raises ``RuntimeError: no locator available`` at import time if ``$HOME/.cache`` is
also unwritable. This module configures a writable ``NUMBA_CACHE_DIR`` before
importing ``numba`` (preferring persistent ``/data/numba_cache`` when available) and
gracefully falls back to in-memory compilation (``cache=False``) in strictly
read-only environments.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _dir_is_writable(path: Path) -> bool:
    """Return True if ``path`` exists (or can be created) and accepts temporary files."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            return True
    except OSError:
        return False


def _configure_numba_cache() -> bool:
    """Ensure Numba has a writable cache directory before import; return True if caching is safe."""
    explicit = os.environ.get("NUMBA_CACHE_DIR")
    if explicit:
        return _dir_is_writable(Path(explicit))

    pkg_pycache = Path(__file__).resolve().parent / "__pycache__"
    if _dir_is_writable(pkg_pycache):
        return True

    candidates: list[Path] = []
    data_root = Path("/data")
    if data_root.is_dir():
        candidates.append(data_root / "numba_cache")
    try:
        candidates.append(Path.home() / ".cache" / "cixpack_stream_dsp_numba")
    except RuntimeError:
        pass
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    candidates.append(Path(tempfile.gettempdir()) / f"cixpack_stream_dsp_numba_{uid}")

    for candidate in candidates:
        if _dir_is_writable(candidate):
            os.environ["NUMBA_CACHE_DIR"] = str(candidate)
            return True
    return False


CACHE_ENABLED: bool = _configure_numba_cache()

from numba import config as _numba_config
from numba import njit as _numba_njit

# If numba was already imported earlier (e.g. by librosa), sync CACHE_DIR into live numba.config
_configured_cache_dir = os.environ.get("NUMBA_CACHE_DIR")
if _configured_cache_dir and not getattr(_numba_config, "CACHE_DIR", None):
    setattr(_numba_config, "CACHE_DIR", _configured_cache_dir)


def njit(*args: Any, **kwargs: Any) -> Callable[[Any], Any]:
    """Drop-in ``numba.njit`` that falls back to ``cache=False`` if no disk locator is writable."""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return _numba_njit(args[0])
    if kwargs.get("cache"):
        kwargs["cache"] = CACHE_ENABLED

    def _decorator(fn: Any) -> Any:
        try:
            return _numba_njit(*args, **kwargs)(fn)
        except RuntimeError:
            if kwargs.get("cache"):
                fallback_kwargs = dict(kwargs)
                fallback_kwargs["cache"] = False
                return _numba_njit(*args, **fallback_kwargs)(fn)
            raise

    return _decorator

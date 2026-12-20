"""Idempotent build-time patcher that adds the 7-band Stream Processor to Music Assistant 2.10.16.

Hooks cleanly into:
1. controllers/streams/controller.py — native UI settings + preset actions under
   Settings -> System -> Stream Server -> Stream Processor, plus post-crossfade
   stream-level processing on queue flow, single-item, and direct-PCM streams.
2. controllers/streams/audio.py — guarantees f32le internal headroom when active and
   honors the 'Keep volume normalization before processor' option (default: ON).
3. controllers/config/players.py — adds per-player Audio dropdown (Use global / Off / Preset).
4. translations/en.json — registers all English UI labels, descriptions, options, and category.
"""

from __future__ import annotations

import json
import pathlib
import sys
import sysconfig

# Allow importing sibling cixpack_stream_dsp package when run directly during Docker build
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path and (_REPO_ROOT / "cixpack_stream_dsp").is_dir():
    sys.path.insert(0, str(_REPO_ROOT))

from cixpack_stream_dsp.ma_config import TRANSLATION_ENTRIES

MARKER = "# cixpack_stream_dsp hook"


# ---------------------------------------------------------------------------
# 1. streams/controller.py — ConfigEntries, actions, update_config, and stream wrappers
# ---------------------------------------------------------------------------
SC_CONFIG_ANCHOR = """            ConfigEntry(
                key=CONF_BACKGROUND_SCAN_CONCURRENCY,
                type=ConfigEntryType.INTEGER,
                range=(1, 16),
                default_value=DEFAULT_BACKGROUND_SCAN_CONCURRENCY,
                category="audio_analysis",
            ),
        )"""

SC_CONFIG_REPLACEMENT = f"""            ConfigEntry(
                key=CONF_BACKGROUND_SCAN_CONCURRENCY,
                type=ConfigEntryType.INTEGER,
                range=(1, 16),
                default_value=DEFAULT_BACKGROUND_SCAN_CONCURRENCY,
                category="audio_analysis",
            ),
            *__import__(
                "cixpack_stream_dsp.ma_config", fromlist=["build_stream_dsp_entries"]
            ).build_stream_dsp_entries(self.mass),  {MARKER}
        )

    async def handle_config_action(self, action: str):  {MARKER}
        \"\"\"Handle Stream Processor preset Load / Save / Delete / Export / Import actions.\"\"\"
        if action.startswith("stream_dsp_"):
            from cixpack_stream_dsp.ma_config import handle_stream_dsp_action

            return await handle_stream_dsp_action(self.mass, action)
        return await super().handle_config_action(action)

    async def update_config(self, config: CoreConfig, changed_keys: set[str]) -> None:  {MARKER}
        \"\"\"Synchronize Stream Processor presets and live-morph active streams.\"\"\"
        await super().update_config(config, changed_keys)
        if any(key.startswith("values/stream_dsp_") for key in changed_keys):
            from cixpack_stream_dsp.ma_config import on_stream_dsp_config_updated

            on_stream_dsp_config_updated(self.mass, changed_keys)"""

SC_ITEM_HTTP_ANCHOR_ALT = """                # so mix the audio overlay in here
                audio_input = self.audio.get_overlay_mixed_stream(queue, audio_input, pcm_format)"""

SC_ITEM_HTTP_REPLACEMENT_ALT = f"""                # so mix the audio overlay in here
                audio_input = self.audio.get_overlay_mixed_stream(queue, audio_input, pcm_format)
            if queue_item.media_type != MediaType.AUDIO_SOURCE:  {MARKER}
                from cixpack_stream_dsp.ma_adapter import wrap_stream_dsp_stream

                audio_input = wrap_stream_dsp_stream(
                    self.mass, player.player_id, audio_input, pcm_format
                )"""

SC_FLOW_HTTP_ANCHOR = """        if overlay_active(queue):
            flow_stream = self.audio.get_overlay_mixed_stream(queue, flow_stream, flow_pcm_format)"""

SC_FLOW_HTTP_REPLACEMENT = f"""        if overlay_active(queue):
            flow_stream = self.audio.get_overlay_mixed_stream(queue, flow_stream, flow_pcm_format)
        from cixpack_stream_dsp.ma_adapter import wrap_stream_dsp_stream  {MARKER}

        flow_stream = wrap_stream_dsp_stream(
            self.mass, player.player_id, flow_stream, flow_pcm_format
        )"""

SC_DIRECT_FLOW_ANCHOR = """                if overlay_active(queue):
                    flow_stream = self.audio.get_overlay_mixed_stream(
                        queue, flow_stream, pcm_format
                    )
                return self._count_as_output_stream(flow_stream)"""

SC_DIRECT_FLOW_REPLACEMENT = f"""                if overlay_active(queue):
                    flow_stream = self.audio.get_overlay_mixed_stream(
                        queue, flow_stream, pcm_format
                    )
                from cixpack_stream_dsp.ma_adapter import wrap_stream_dsp_stream  {MARKER}

                flow_stream = wrap_stream_dsp_stream(
                    self.mass,
                    protocol_player.player_id if protocol_player else (player_id or media.source_id),
                    flow_stream,
                    pcm_format,
                )
                return self._count_as_output_stream(flow_stream)"""

SC_DIRECT_ITEM_ANCHOR = """            if (
                queue is not None
                and queue_item.media_type == MediaType.RADIO
                and overlay_active(queue)
            ):
                # radio plays as a single long-lived stream, so mix the overlay in here
                inner_stream = self.audio.get_overlay_mixed_stream(queue, inner_stream, pcm_format)"""

SC_DIRECT_ITEM_REPLACEMENT = f"""            if (
                queue is not None
                and queue_item.media_type == MediaType.RADIO
                and overlay_active(queue)
            ):
                # radio plays as a single long-lived stream, so mix the overlay in here
                inner_stream = self.audio.get_overlay_mixed_stream(queue, inner_stream, pcm_format)
            if (
                queue_item.media_item is None
                or queue_item.media_item.media_type != MediaType.AUDIO_SOURCE
            ):  {MARKER}
                from cixpack_stream_dsp.ma_adapter import wrap_stream_dsp_stream

                inner_stream = wrap_stream_dsp_stream(
                    self.mass,
                    player_id or media.source_id,
                    inner_stream,
                    pcm_format,
                )"""


def patch_streams_controller_source(source: str) -> str:
    if MARKER in source:
        return source
    replaces = [
        ("streams config entries", SC_CONFIG_ANCHOR, SC_CONFIG_REPLACEMENT),
        ("HTTP item stream", SC_ITEM_HTTP_ANCHOR_ALT, SC_ITEM_HTTP_REPLACEMENT_ALT),
        ("HTTP flow stream", SC_FLOW_HTTP_ANCHOR, SC_FLOW_HTTP_REPLACEMENT),
        ("direct-PCM flow stream", SC_DIRECT_FLOW_ANCHOR, SC_DIRECT_FLOW_REPLACEMENT),
        ("direct-PCM single-item stream", SC_DIRECT_ITEM_ANCHOR, SC_DIRECT_ITEM_REPLACEMENT),
    ]
    patched = source
    for label, anchor, replacement in replaces:
        if anchor not in patched:
            raise RuntimeError(f"Could not find {label} anchor in streams/controller.py")
        patched = patched.replace(anchor, replacement, 1)
    return patched


# ---------------------------------------------------------------------------
# 2. streams/audio.py — f32le headroom + optional volume normalization bypass
# ---------------------------------------------------------------------------
AUDIO_BITDEPTH_ANCHOR = """            or any(self._resolve_player_dsp_config(player).enabled for player in players)
        )"""

AUDIO_BITDEPTH_REPLACEMENT = f"""            or any(self._resolve_player_dsp_config(player).enabled for player in players)
            or __import__(
                "cixpack_stream_dsp.ma_config", fromlist=["is_stream_dsp_active_for_players"]
            ).is_stream_dsp_active_for_players(self.mass, players)  {MARKER}
        )"""

AUDIO_NORM1_ANCHOR = """                volume_normalization_enabled = (
                    self.mass.config.get_effective_player_queue_config_value(
                        streamdetails.queue_id, CONF_VOLUME_NORMALIZATION, CONF_VALUE_ENABLED
                    )
                    != CONF_VALUE_DISABLED
                )"""

AUDIO_NORM1_REPLACEMENT = f"""                volume_normalization_enabled = (
                    self.mass.config.get_effective_player_queue_config_value(
                        streamdetails.queue_id, CONF_VOLUME_NORMALIZATION, CONF_VALUE_ENABLED
                    )
                    != CONF_VALUE_DISABLED
                )
                if volume_normalization_enabled:  {MARKER}
                    from cixpack_stream_dsp.ma_config import should_bypass_volume_normalization

                    if should_bypass_volume_normalization(self.mass, streamdetails.queue_id):
                        volume_normalization_enabled = False"""

AUDIO_NORM2_ANCHOR = """        volume_normalization_enabled = (
            mass.config.get_effective_player_queue_config_value(
                streamdetails.queue_id, CONF_VOLUME_NORMALIZATION, CONF_VALUE_ENABLED
            )
            != CONF_VALUE_DISABLED
        )"""

AUDIO_NORM2_REPLACEMENT = f"""        volume_normalization_enabled = (
            mass.config.get_effective_player_queue_config_value(
                streamdetails.queue_id, CONF_VOLUME_NORMALIZATION, CONF_VALUE_ENABLED
            )
            != CONF_VALUE_DISABLED
        )
        if volume_normalization_enabled:  {MARKER}
            from cixpack_stream_dsp.ma_config import should_bypass_volume_normalization

            if should_bypass_volume_normalization(mass, streamdetails.queue_id):
                volume_normalization_enabled = False"""


def patch_streams_audio_source(source: str) -> str:
    if MARKER in source:
        return source
    replaces = [
        ("_pick_pcm_bit_depth headroom", AUDIO_BITDEPTH_ANCHOR, AUDIO_BITDEPTH_REPLACEMENT),
        ("re-evaluated normalization bypass", AUDIO_NORM1_ANCHOR, AUDIO_NORM1_REPLACEMENT),
        ("initial normalization bypass", AUDIO_NORM2_ANCHOR, AUDIO_NORM2_REPLACEMENT),
    ]
    patched = source
    for label, anchor, replacement in replaces:
        if anchor not in patched:
            raise RuntimeError(f"Could not find {label} anchor in streams/audio.py")
        patched = patched.replace(anchor, replacement, 1)
    return patched


# ---------------------------------------------------------------------------
# 3. controllers/config/players.py — per-player Audio Stream Processor dropdown
# ---------------------------------------------------------------------------
PLAYERS_CFG_ANCHOR = """            default_entries = [
                # output channel is always configurable per player(protocol)
                CONF_ENTRY_OUTPUT_CHANNELS
            ]"""

PLAYERS_CFG_REPLACEMENT = f"""            from cixpack_stream_dsp.ma_config import build_player_stream_entry  {MARKER}

            default_entries = [
                # output channel is always configurable per player(protocol)
                CONF_ENTRY_OUTPUT_CHANNELS,
                build_player_stream_entry(),
            ]"""


def patch_config_players_source(source: str) -> str:
    if MARKER in source:
        return source
    if PLAYERS_CFG_ANCHOR not in source:
        raise RuntimeError("Could not find default_entries anchor in controllers/config/players.py")
    return source.replace(PLAYERS_CFG_ANCHOR, PLAYERS_CFG_REPLACEMENT, 1)


# ---------------------------------------------------------------------------
# 4. translations/en.json — add UI labels, descriptions, options, and category
# ---------------------------------------------------------------------------
def patch_translations_source(source: str) -> str:
    data = json.loads(source)
    changed = False
    for key, value in TRANSLATION_ENTRIES.items():
        if data.get(key) != value:
            data[key] = value
            changed = True
    if not changed:
        return source
    return json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------
# Driver & Verification
# ---------------------------------------------------------------------------
def _apply_file_patch(path: pathlib.Path, patch_fn) -> bool:
    if not path.is_file():
        raise FileNotFoundError(f"Expected upstream file not found: {path}")
    original = path.read_text(encoding="utf-8")
    patched = patch_fn(original)
    if patched == original:
        print(f"Already patched: {path}")
        return False
    path.write_text(patched, encoding="utf-8")
    print(f"Patched:         {path}")
    return True


def patch_site_packages(site_packages: pathlib.Path) -> list[pathlib.Path]:
    """Apply all cixpack_stream_dsp patches inside a Python site-packages directory."""
    targets: list[tuple[pathlib.Path, object]] = [
        (
            site_packages / "music_assistant" / "controllers" / "streams" / "controller.py",
            patch_streams_controller_source,
        ),
        (
            site_packages / "music_assistant" / "controllers" / "streams" / "audio.py",
            patch_streams_audio_source,
        ),
        (
            site_packages / "music_assistant" / "controllers" / "config" / "players.py",
            patch_config_players_source,
        ),
        (
            site_packages / "music_assistant" / "translations" / "en.json",
            patch_translations_source,
        ),
    ]
    modified: list[pathlib.Path] = []
    for path, fn in targets:
        if _apply_file_patch(path, fn):
            modified.append(path)
    return modified


def verify_overlay(site_packages: pathlib.Path) -> None:
    """Verify patched Music Assistant imports, pure-Python/Numba DSP engine, ConfigEntries, and translations."""
    import cixpack_stream_dsp
    import numpy as np
    from cixpack_stream_dsp import StreamDspConfig, StreamDspEngine, warmup_jit
    from cixpack_stream_dsp.ma_adapter import wrap_stream_dsp_stream
    from cixpack_stream_dsp.ma_config import (
        CONF_PLAYER_STREAM_MODE,
        build_player_stream_entry,
        build_stream_dsp_entries,
    )
    from music_assistant.controllers.config import players as _cfg_players  # type: ignore[import-not-found]
    from music_assistant.controllers.streams import audio as _streams_audio  # type: ignore[import-not-found]
    from music_assistant.controllers.streams import controller as _streams_ctrl  # type: ignore[import-not-found]

    pkg_file = pathlib.Path(cixpack_stream_dsp.__file__).resolve()
    assert pkg_file.is_relative_to(site_packages.resolve()), (
        f"Expected cixpack_stream_dsp to import from {site_packages}, got {pkg_file}"
    )

    assert callable(wrap_stream_dsp_stream)
    assert _cfg_players is not None and _streams_audio is not None and _streams_ctrl is not None
    assert hasattr(_streams_ctrl.StreamsController, "handle_config_action")

    # Verify pure-Python/Numba DSP engine compiles/warms disk cache inside site-packages cleanly
    warmup_jit(48000)
    with StreamDspEngine(48000, StreamDspConfig.from_preset("studio_punch")) as eng:
        test_in = np.zeros((4800, 2), dtype=np.float32)
        test_in[:, 0] = 0.2
        test_in[:, 1] = -0.2
        test_out = eng.process_array(test_in)
        assert test_out.shape == (4800, 2)
        assert np.all(np.isfinite(test_out))
        m = eng.metrics()
        assert m.output_true_peak_dbtp <= 0.0

    entries = build_stream_dsp_entries()
    assert len(entries) >= 70
    for entry in entries:
        entry.to_dict()
    player_entry = build_player_stream_entry()
    assert player_entry.key == CONF_PLAYER_STREAM_MODE

    tr = json.loads((site_packages / "music_assistant" / "translations" / "en.json").read_text(encoding="utf-8"))
    for key in TRANSLATION_ENTRIES:
        assert key in tr, f"Missing translation key: {key}"

    print(
        f"Verified cixpack_stream_dsp overlay OK "
        f"({len(entries)} core entries, {len(TRANSLATION_ENTRIES)} translations, pure-Python/Numba DSP verified)"
    )


def main(argv: list[str]) -> int:
    verify = False
    args = [a for a in argv[1:] if a != "--verify"]
    if len(args) != len(argv) - 1:
        verify = True
    site_packages = pathlib.Path(args[0]) if args else pathlib.Path(sysconfig.get_path("purelib"))
    if verify:
        verify_overlay(site_packages)
    else:
        patch_site_packages(site_packages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

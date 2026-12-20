"""Tests for Music Assistant 2.10.16 stream adapter, config/preset actions, and patcher."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cixpack_stream_dsp.config import DEFAULT_PRESET
from cixpack_stream_dsp.ma_adapter import wrap_stream_dsp_stream
from cixpack_stream_dsp.ma_config import (
    ACTION_DELETE_PRESET,
    ACTION_EXPORT_PRESET,
    ACTION_IMPORT_PRESET,
    ACTION_LOAD_PRESET,
    ACTION_SAVE_PRESET,
    CONF_PLAYER_STREAM_MODE,
    CONF_STREAM_AGC_BASS_COUPLING,
    CONF_STREAM_AGC_ENABLED,
    CONF_STREAM_AGC_MAX_RANGE,
    CONF_STREAM_AGC_TARGET,
    CONF_STREAM_BASS_IMPACT,
    CONF_STREAM_BASS_MONO,
    CONF_STREAM_BASS_MONO_FREQ,
    CONF_STREAM_BASS_PUNCH,
    CONF_STREAM_CLARITY_ENABLED,
    CONF_STREAM_CROSSOVER_KEYS,
    CONF_STREAM_DEEP_BASS,
    CONF_STREAM_DEHARSH_ENABLED,
    CONF_STREAM_DEHARSH_SPEED,
    CONF_STREAM_DENSITY_ENABLED,
    CONF_STREAM_ENABLED,
    CONF_STREAM_FINAL_DRIVE,
    CONF_STREAM_FINAL_LIMITER_ENABLED,
    CONF_STREAM_FINAL_TREBLE,
    CONF_STREAM_KEEP_NORM,
    CONF_STREAM_LOW_END_ENABLED,
    CONF_STREAM_MULTIBAND_ENABLED,
    CONF_STREAM_NG_THRESH,
    CONF_STREAM_OUTPUT_AUTO_GAIN,
    CONF_STREAM_OUTPUT_GAIN,
    CONF_STREAM_OUTPUT_LUFS_TARGET,
    CONF_STREAM_OUTPUT_TARGET_LOCK,
    CONF_STREAM_PRESET,
    CONF_STREAM_PRESET_DATA,
    CONF_STREAM_PRESET_NAME,
    CONF_STREAM_PUNCH_ENABLED,
    CONF_STREAM_STEREO_MAX_ATTEN,
    CONF_STREAM_STEREO_MAX_BOOST,
    CONF_STREAM_STEREO_PRESERVE_PAN,
    CONF_STREAM_STEREO_WIDTH,
    CONF_STREAM_STEREO_WIDTH_ENABLED,
    CONF_STREAM_STEREO_ZONE_KEYS,
    CONF_STREAM_TRANSIENT_RESTORE,
    CONF_STREAM_TRANSIENT_RESTORE_ENABLED,
    CONF_STREAM_WB1_DENSITY,
    CONF_STREAMS,
    DIV_AGC,
    DIV_CROSSOVERS,
    DIV_STEREO,
    PLAYER_MODE_GLOBAL,
    PLAYER_MODE_OFF,
    TRANSLATION_ENTRIES,
    build_stream_dsp_entries,
    global_config_from_mass,
    handle_stream_dsp_action,
    is_stream_dsp_active_for_players,
    on_stream_dsp_config_updated,
    resolve_player_stream_config,
    should_bypass_volume_normalization,
)
from cixpack_stream_dsp.pcm import decode_pcm, encode_pcm
from cixpack_stream_dsp.presets import ENV_PRESETS_DIR, PRESET_CURRENT
from docker.patch_ma import (
    patch_config_players_source,
    patch_streams_audio_source,
    patch_streams_controller_source,
    patch_translations_source,
)


@dataclass
class _FakeAudioFormat:
    sample_rate: int = 44100
    bit_depth: int = 32
    channels: int = 2
    content_type: Any = field(default_factory=lambda: SimpleNamespace(value="pcm_f32le"))


class _FakeConfig:
    def __init__(self) -> None:
        self.core: dict[tuple[str, str], Any] = {}
        self.players: dict[tuple[str, str], Any] = {}
        self.saved = 0

    def get_raw_core_config_value(self, domain: str, key: str, default: Any = None) -> Any:
        return self.core.get((domain, key), default)

    def set_raw_core_config_value(self, domain: str, key: str, value: Any) -> None:
        self.core[(domain, key)] = value

    def get_raw_player_config_value(self, player_id: str, key: str, default: Any = None) -> Any:
        return self.players.get((player_id, key), default)

    def set_raw_player_config_value(self, player_id: str, key: str, value: Any) -> None:
        self.players[(player_id, key)] = value

    def save(self, immediate: bool = False) -> None:
        self.saved += 1


class _FakePlayers:
    def __init__(self, mapping: dict[str, Any] | None = None) -> None:
        self._map = mapping or {}

    def get_player(self, player_id: str) -> Any:
        return self._map.get(player_id)


def _make_mass(players: dict[str, Any] | None = None) -> SimpleNamespace:
    cfg = _FakeConfig()
    return SimpleNamespace(config=cfg, players=_FakePlayers(players))


@pytest.mark.asyncio
async def test_stream_wrapper_processes_unaligned_chunks_and_live_hot_reloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_PRESETS_DIR, str(tmp_path / "presets"))
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET, "transparent")
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_FINAL_DRIVE, -3.0)

    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (0.15 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)
    raw = encode_pcm(stereo, "f32le")

    # Split into intentionally frame-unaligned chunks (not multiples of 8 bytes!)
    chunks = [raw[:10003], raw[10003:176405], raw[176405:]]

    async def source():
        for idx, c in enumerate(chunks):
            if idx == 2:
                # Live slider bump mid-stream!
                mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_FINAL_DRIVE, 3.0)
            yield c

    out_bytes = bytearray()
    async for chunk in wrap_stream_dsp_stream(mass, "player_1", source(), _FakeAudioFormat()):
        out_bytes.extend(chunk)

    assert len(out_bytes) == len(raw)
    decoded = decode_pcm(bytes(out_bytes), "f32le", channels=2)
    assert decoded.shape == stereo.shape
    assert np.all(np.isfinite(decoded))


@pytest.mark.asyncio
async def test_stream_wrapper_bypasses_cleanly_when_disabled() -> None:
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, False)

    payload = b"\x01\x02\x03\x04" * 64

    async def source():
        yield payload

    collected = bytearray()
    async for chunk in wrap_stream_dsp_stream(mass, "player_1", source(), _FakeAudioFormat()):
        collected.extend(chunk)
    assert bytes(collected) == payload


@pytest.mark.asyncio
async def test_stream_wrapper_activates_live_when_toggled_off_to_on_mid_stream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_PRESETS_DIR, str(tmp_path / "presets"))
    mass = _make_mass()
    # Playback starts with Stream Processor OFF
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, False)
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET, "modern_radio")

    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    tone = (0.12 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)
    c1 = encode_pcm(stereo[:sr], "f32le")
    c2 = encode_pcm(stereo[sr:], "f32le")

    async def source():
        yield c1
        # User flips Enable stream processor ON mid-song (immediate_apply)!
        mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
        yield c2

    out_chunks: list[bytes] = []
    async for chunk in wrap_stream_dsp_stream(mass, "player_1", source(), _FakeAudioFormat()):
        out_chunks.append(chunk)

    assert len(out_chunks) == 2
    # First chunk passed through untouched (bit-identical dry)
    assert out_chunks[0] == c1
    # Second chunk was actively processed by the stream engine!
    assert out_chunks[1] != c2
    a1 = decode_pcm(out_chunks[0], "f32le", channels=2)
    a2 = decode_pcm(out_chunks[1], "f32le", channels=2)
    assert np.all(np.isfinite(a2))
    # Smooth 25 ms fade-in means zero full-scale click at boundary
    assert float(np.max(np.abs(a2[0] - a1[-1]))) < 0.20
    # Processed RMS is noticeably louder under Modern Radio (Dense)
    assert float(np.sqrt(np.mean(a2[sr // 4 :] ** 2))) > float(np.sqrt(np.mean(a1 ** 2))) * 1.4


def test_per_player_override_and_universal_player_parent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_PRESETS_DIR, str(tmp_path / "presets"))
    parent_id = "up_main_zone"
    proto_id = "ap_airplay_child"
    mass = _make_mass({proto_id: SimpleNamespace(player_id=proto_id, protocol_parent_id=parent_id)})

    # Global enabled = True
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
    mass.config.set_raw_player_config_value(parent_id, CONF_PLAYER_STREAM_MODE, PLAYER_MODE_GLOBAL)
    assert resolve_player_stream_config(mass, proto_id).enabled is True

    # Parent set to Off -> child protocol player bypassed
    mass.config.set_raw_player_config_value(parent_id, CONF_PLAYER_STREAM_MODE, PLAYER_MODE_OFF)
    assert resolve_player_stream_config(mass, proto_id).enabled is False
    assert is_stream_dsp_active_for_players(mass, [SimpleNamespace(player_id=proto_id)]) is False

    # Parent pinned to specific preset even when global is False!
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, False)
    mass.config.set_raw_player_config_value(parent_id, CONF_PLAYER_STREAM_MODE, "warm_lounge")
    resolved = resolve_player_stream_config(mass, proto_id)
    assert resolved.enabled is True
    assert resolved.preset == "warm_lounge"
    assert is_stream_dsp_active_for_players(mass, [SimpleNamespace(player_id=proto_id)]) is True


def test_volume_normalization_keep_by_default_and_optional_bypass() -> None:
    mass = _make_mass()
    # Default: disabled -> never bypasses
    assert should_bypass_volume_normalization(mass, "p1") is False

    # Enabled with default keep_volume_normalization=True -> still keeps normalization ON
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
    assert should_bypass_volume_normalization(mass, "p1") is False

    # User explicitly turns keep_volume_normalization OFF -> bypasses MA normalization
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_KEEP_NORM, False)
    assert should_bypass_volume_normalization(mass, "p1") is True

    # If player overrides Stream DSP to Off -> does NOT bypass MA normalization
    mass.config.set_raw_player_config_value("p1", CONF_PLAYER_STREAM_MODE, PLAYER_MODE_OFF)
    assert should_bypass_volume_normalization(mass, "p1") is False


def test_config_update_syncs_current_and_presets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_PRESETS_DIR, str(tmp_path / "presets"))
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET, "modern_radio")
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_FINAL_DRIVE, 3.5)

    # Editing a slider auto-saves into Current
    res = on_stream_dsp_config_updated(mass, {f"values/{CONF_STREAM_FINAL_DRIVE}"})
    assert res == PRESET_CURRENT
    assert mass.config.get_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET) == PRESET_CURRENT

    # Switching preset dropdown loads that preset into sliders without clobbering keep_norm
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_KEEP_NORM, False)
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET, "warm_lounge")
    res2 = on_stream_dsp_config_updated(mass, {f"values/{CONF_STREAM_PRESET}"})
    assert res2 == "warm_lounge"
    assert mass.config.get_raw_core_config_value(CONF_STREAMS, CONF_STREAM_FINAL_DRIVE) == pytest.approx(0.0)
    assert mass.config.get_raw_core_config_value(CONF_STREAMS, CONF_STREAM_KEEP_NORM) is False


@pytest.mark.asyncio
async def test_handle_stream_dsp_action_coerces_strenum_and_hydrates_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from enum import StrEnum

    class _FakeBufferSize(StrEnum):
        MINIMAL = "minimal"
        BALANCED = "balanced"
        MAXIMUM = "maximum"

    @dataclass
    class _FakeOption:
        value: Any

    @dataclass
    class _FakeEntry:
        key: str
        default_value: Any
        value: Any = None
        options: list[_FakeOption] | None = None
        type: str = "string"

    monkeypatch.setenv(ENV_PRESETS_DIR, str(tmp_path / "presets"))
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET, "warm_lounge")
    mass.config.set_raw_core_config_value(CONF_STREAMS, "buffer_size", _FakeBufferSize.MAXIMUM)

    async def _fake_get_entries():
        return (
            _FakeEntry(
                key="buffer_size",
                default_value=_FakeBufferSize.MAXIMUM,
                options=[_FakeOption(_FakeBufferSize.BALANCED), _FakeOption(_FakeBufferSize.MAXIMUM)],
            ),
            _FakeEntry(key=CONF_STREAM_ENABLED, default_value=False, type="boolean"),
            _FakeEntry(key=CONF_STREAM_PRESET, default_value=DEFAULT_PRESET),
            _FakeEntry(key=CONF_STREAM_FINAL_DRIVE, default_value=1.5, type="float"),
            _FakeEntry(key=CONF_STREAM_DEEP_BASS, default_value=2.8, type="float"),
            _FakeEntry(key=DIV_AGC, default_value=None, type="divider"),
            _FakeEntry(key=ACTION_LOAD_PRESET, default_value=None, type="action"),
            _FakeEntry(key=CONF_STREAM_PRESET_NAME, default_value=""),
            _FakeEntry(key=CONF_STREAM_PRESET_DATA, default_value=""),
        )

    mass.streams = SimpleNamespace(get_config_entries=_fake_get_entries)

    # 1. Load preset action: must coerce StrEnum default_value/value/options to exact `str`,
    #    keep stream_dsp_enabled=True hydrated, and keep divider/action values as None!
    entries = await handle_stream_dsp_action(mass, ACTION_LOAD_PRESET)
    by_key = {e.key: e for e in entries}
    assert type(by_key["buffer_size"].default_value) is str
    assert by_key["buffer_size"].default_value == "maximum"
    assert type(by_key["buffer_size"].value) is str
    assert all(type(o.value) is str for o in by_key["buffer_size"].options)
    assert by_key[CONF_STREAM_ENABLED].value is True
    assert by_key[CONF_STREAM_FINAL_DRIVE].value == pytest.approx(0.0)
    assert by_key[DIV_AGC].value is None
    assert by_key[ACTION_LOAD_PRESET].value is None

    # 2. Export -> Save -> Delete -> Import all succeed cleanly with exact primitive types
    exp_entries = await handle_stream_dsp_action(mass, ACTION_EXPORT_PRESET)
    exp_json = {e.key: e for e in exp_entries}[CONF_STREAM_PRESET_DATA].value
    assert '"warm_lounge"' in exp_json

    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET_NAME, "Evening Test")
    saved_entries = await handle_stream_dsp_action(mass, ACTION_SAVE_PRESET)
    assert {e.key: e for e in saved_entries}[CONF_STREAM_PRESET].value == "evening_test"

    del_entries = await handle_stream_dsp_action(mass, ACTION_DELETE_PRESET)
    assert {e.key: e for e in del_entries}[CONF_STREAM_PRESET].value == DEFAULT_PRESET

    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET_DATA, exp_json)
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET_NAME, "Reimported")
    imp_entries = await handle_stream_dsp_action(mass, ACTION_IMPORT_PRESET)
    assert {e.key: e for e in imp_entries}[CONF_STREAM_PRESET].value == "reimported"


def test_sectioned_advanced_ui_entries_and_translations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types
    from enum import StrEnum

    class _EntryType(StrEnum):
        BOOLEAN = "boolean"
        STRING = "string"
        INTEGER = "integer"
        FLOAT = "float"
        ACTION = "action"
        DIVIDER = "divider"
        LABEL = "label"

    class _ValueOption:
        def __init__(self, title: str | None = None, value: Any = None) -> None:
            self.title = title
            self.value = value

    class _ConfigEntry:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    fake_pkg = types.ModuleType("music_assistant_models")
    fake_ce = types.ModuleType("music_assistant_models.config_entries")
    fake_ce.ConfigEntry = _ConfigEntry  # type: ignore[attr-defined]
    fake_ce.ConfigValueOption = _ValueOption  # type: ignore[attr-defined]
    fake_en = types.ModuleType("music_assistant_models.enums")
    fake_en.ConfigEntryType = _EntryType  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "music_assistant_models", fake_pkg)
    monkeypatch.setitem(sys.modules, "music_assistant_models.config_entries", fake_ce)
    monkeypatch.setitem(sys.modules, "music_assistant_models.enums", fake_en)
    monkeypatch.setenv(ENV_PRESETS_DIR, str(tmp_path / "presets"))

    entries = build_stream_dsp_entries()
    assert len(entries) >= 70

    dividers = [e for e in entries if e.type == _EntryType.DIVIDER]
    assert len(dividers) == 8

    by_key = {e.key: e for e in entries}
    keys = [e.key for e in entries]
    assert by_key[CONF_STREAM_PRESET].default_value == "studio_punch"
    assert by_key[CONF_STREAM_STEREO_WIDTH].range == (0, 200)
    assert by_key[CONF_STREAM_STEREO_WIDTH].default_value == 92
    assert by_key[DIV_CROSSOVERS].advanced is True

    # Sub-toggle controls must sit immediately under their parent toggle and depend on it
    assert by_key[CONF_STREAM_AGC_MAX_RANGE].depends_on == CONF_STREAM_AGC_ENABLED
    assert by_key[CONF_STREAM_AGC_TARGET].depends_on == CONF_STREAM_AGC_ENABLED
    assert by_key[CONF_STREAM_AGC_BASS_COUPLING].depends_on == CONF_STREAM_AGC_ENABLED
    assert by_key[CONF_STREAM_BASS_MONO_FREQ].depends_on == CONF_STREAM_BASS_MONO
    assert by_key[CONF_STREAM_TRANSIENT_RESTORE].depends_on == CONF_STREAM_TRANSIENT_RESTORE_ENABLED
    assert by_key[CONF_STREAM_DEHARSH_SPEED].depends_on == CONF_STREAM_DEHARSH_ENABLED
    assert by_key[CONF_STREAM_OUTPUT_LUFS_TARGET].depends_on == CONF_STREAM_OUTPUT_TARGET_LOCK

    # Keep top-level view macro-only: all deeper engineering & newly backported controls sit in Advanced
    for adv_key in (
        CONF_STREAM_TRANSIENT_RESTORE_ENABLED,
        CONF_STREAM_TRANSIENT_RESTORE,
        CONF_STREAM_AGC_TARGET,
        CONF_STREAM_AGC_BASS_COUPLING,
        CONF_STREAM_LOW_END_ENABLED,
        CONF_STREAM_CLARITY_ENABLED,
        CONF_STREAM_MULTIBAND_ENABLED,
        CONF_STREAM_DENSITY_ENABLED,
        CONF_STREAM_PUNCH_ENABLED,
        CONF_STREAM_WB1_DENSITY,
        CONF_STREAM_NG_THRESH,
        CONF_STREAM_STEREO_PRESERVE_PAN,
        CONF_STREAM_FINAL_LIMITER_ENABLED,
        CONF_STREAM_DEHARSH_ENABLED,
        CONF_STREAM_DEHARSH_SPEED,
        CONF_STREAM_FINAL_TREBLE,
        CONF_STREAM_OUTPUT_GAIN,
        CONF_STREAM_OUTPUT_TARGET_LOCK,
        CONF_STREAM_OUTPUT_LUFS_TARGET,
        CONF_STREAM_OUTPUT_AUTO_GAIN,
        CONF_STREAM_BASS_IMPACT,
        CONF_STREAM_BASS_PUNCH,
        *CONF_STREAM_CROSSOVER_KEYS,
    ):
        assert adv_key in by_key and by_key[adv_key].advanced is True

    stereo_children = (
        CONF_STREAM_STEREO_WIDTH,
        CONF_STREAM_STEREO_PRESERVE_PAN,
        *CONF_STREAM_STEREO_ZONE_KEYS,
        CONF_STREAM_STEREO_MAX_BOOST,
        CONF_STREAM_STEREO_MAX_ATTEN,
    )
    stereo_toggle_idx = keys.index(CONF_STREAM_STEREO_WIDTH_ENABLED)
    assert keys.index(DIV_STEREO) < stereo_toggle_idx
    for offset, skey in enumerate(stereo_children, start=1):
        assert keys[stereo_toggle_idx + offset] == skey
        assert by_key[skey].depends_on == CONF_STREAM_STEREO_WIDTH_ENABLED

    # Every entry (including labeled section dividers) must have matching English translation keys
    for entry in entries:
        assert f"core.streams.config_entries.{entry.key}.label" in TRANSLATION_ENTRIES
        assert f"core.streams.config_entries.{entry.key}.description" in TRANSLATION_ENTRIES

    # Stereo width uses the clean 0..200% standard scale directly
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_STEREO_WIDTH, 135)
    resolved_w = global_config_from_mass(mass)
    assert resolved_w.stereo_width_pct == pytest.approx(135.0)


def test_patchers_are_idempotent_on_minimal_fixtures() -> None:
    sc_fixture = """
            ConfigEntry(
                key=CONF_BACKGROUND_SCAN_CONCURRENCY,
                type=ConfigEntryType.INTEGER,
                range=(1, 16),
                default_value=DEFAULT_BACKGROUND_SCAN_CONCURRENCY,
                category="audio_analysis",
            ),
        )
                # so mix the audio overlay in here
                audio_input = self.audio.get_overlay_mixed_stream(queue, audio_input, pcm_format)
        if overlay_active(queue):
            flow_stream = self.audio.get_overlay_mixed_stream(queue, flow_stream, flow_pcm_format)
                if overlay_active(queue):
                    flow_stream = self.audio.get_overlay_mixed_stream(
                        queue, flow_stream, pcm_format
                    )
                return self._count_as_output_stream(flow_stream)
            if (
                queue is not None
                and queue_item.media_type == MediaType.RADIO
                and overlay_active(queue)
            ):
                # radio plays as a single long-lived stream, so mix the overlay in here
                inner_stream = self.audio.get_overlay_mixed_stream(queue, inner_stream, pcm_format)
"""
    sc_once = patch_streams_controller_source(sc_fixture)
    assert patch_streams_controller_source(sc_once) == sc_once
    assert "handle_config_action" in sc_once
    assert "wrap_stream_dsp_stream" in sc_once

    au_fixture = """
            or any(self._resolve_player_dsp_config(player).enabled for player in players)
        )
                volume_normalization_enabled = (
                    self.mass.config.get_effective_player_queue_config_value(
                        streamdetails.queue_id, CONF_VOLUME_NORMALIZATION, CONF_VALUE_ENABLED
                    )
                    != CONF_VALUE_DISABLED
                )
        volume_normalization_enabled = (
            mass.config.get_effective_player_queue_config_value(
                streamdetails.queue_id, CONF_VOLUME_NORMALIZATION, CONF_VALUE_ENABLED
            )
            != CONF_VALUE_DISABLED
        )
"""
    au_once = patch_streams_audio_source(au_fixture)
    assert patch_streams_audio_source(au_once) == au_once
    assert "is_stream_dsp_active_for_players" in au_once
    assert "should_bypass_volume_normalization" in au_once

    pl_fixture = """
            default_entries = [
                # output channel is always configurable per player(protocol)
                CONF_ENTRY_OUTPUT_CHANNELS
            ]
"""
    pl_once = patch_config_players_source(pl_fixture)
    assert patch_config_players_source(pl_once) == pl_once
    assert "build_player_stream_entry" in pl_once

    en_once = patch_translations_source("{}\n")
    assert patch_translations_source(en_once) == en_once
    assert "common.config_categories.stream_dsp" in en_once
    assert len(TRANSLATION_ENTRIES) >= 60


@pytest.mark.asyncio
@pytest.mark.parametrize("channels", [6, 8])
async def test_stream_wrapper_processes_5_1_and_7_1_surround_gain_linked(channels: int) -> None:
    """5.1 (6ch) and 7.1 (8ch) surround streams receive full gain-linked processing when DSP is ON."""
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET, "modern_radio")

    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = (0.15 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src = np.stack([sig * (0.4 + 0.1 * c) for c in range(channels)], axis=1).astype(np.float32)
    raw = encode_pcm(src, "f32le")
    fmt = _FakeAudioFormat(sample_rate=sr, bit_depth=32, channels=channels)

    async def source():
        yield raw[: len(raw) // 2]
        yield raw[len(raw) // 2 :]

    out = bytearray()
    async for chunk in wrap_stream_dsp_stream(mass, "player_surround", source(), fmt):
        out.extend(chunk)
    assert len(out) == len(raw)
    assert bytes(out) != raw
    decoded = decode_pcm(bytes(out), "f32le", channels=channels)
    assert decoded.shape == src.shape
    assert np.all(np.isfinite(decoded))
    assert float(np.max(np.abs(decoded))) <= 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type_val,bit_depth", [("pcm_s16be", 16), ("pcm_f64le", 64), ("flac", 16)])
@pytest.mark.parametrize("dsp_enabled", [False, True])
async def test_stream_wrapper_passes_through_unsupported_formats_safely(
    content_type_val: str, bit_depth: int, dsp_enabled: bool
) -> None:
    """Unsupported formats (s16be, f64le, encoded) must pass through untouched, never static or crash."""
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, dsp_enabled)

    payload = bytes(range(256)) * 16
    fmt = _FakeAudioFormat(
        sample_rate=48000,
        bit_depth=bit_depth,
        channels=2,
        content_type=SimpleNamespace(value=content_type_val),
    )

    async def source():
        yield payload

    out = bytearray()
    async for chunk in wrap_stream_dsp_stream(mass, "player_fmt", source(), fmt):
        out.extend(chunk)
    assert bytes(out) == payload


@pytest.mark.asyncio
async def test_stream_wrapper_midstream_off_to_on_has_zero_dropout_on_cosine_peak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Toggling OFF -> ON mid-stream at a non-zero waveform crest produces zero silence dropout and zero click."""
    monkeypatch.setenv(ENV_PRESETS_DIR, str(tmp_path / "presets"))
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, False)
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_PRESET, "studio_punch")

    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Cosine starts chunk 2 right at a non-zero peak (+0.18), exposing any zero-filled dropout immediately
    tone = (0.18 * np.cos(2.0 * math.pi * 400.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)
    c1 = encode_pcm(stereo[:sr], "f32le")
    c2 = encode_pcm(stereo[sr:], "f32le")

    async def source():
        yield c1
        mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
        yield c2

    out_chunks: list[bytes] = []
    async for chunk in wrap_stream_dsp_stream(
        mass, "player_cos", source(), _FakeAudioFormat(sample_rate=sr)
    ):
        out_chunks.append(chunk)

    assert len(out_chunks) == 2
    a1 = decode_pcm(out_chunks[0], "f32le", channels=2)
    a2 = decode_pcm(out_chunks[1], "f32le", channels=2)
    # Boundary transition must stay right at the cosine crest (+0.18), NOT drop to 0.0!
    assert float(a2[0, 0]) > 0.16
    assert float(np.max(np.abs(a2[0] - a1[-1]))) < 0.02
    # First 512 samples must contain no zero-filled silence dropout window
    assert float(np.sqrt(np.mean(a2[:64] ** 2))) > 0.10
    for off in range(0, 512, 64):
        assert float(np.sqrt(np.mean(a2[off : off + 64] ** 2))) > 0.02


@pytest.mark.asyncio
async def test_stream_wrapper_concurrent_multi_stream_and_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Multiple independent player streams run concurrently and handle cancellation cleanly."""
    import asyncio

    monkeypatch.setenv(ENV_PRESETS_DIR, str(tmp_path / "presets"))
    mass = _make_mass()
    mass.config.set_raw_core_config_value(CONF_STREAMS, CONF_STREAM_ENABLED, True)
    mass.config.set_raw_player_config_value("p_a", CONF_PLAYER_STREAM_MODE, "studio_punch")
    mass.config.set_raw_player_config_value("p_b", CONF_PLAYER_STREAM_MODE, "warm_lounge")

    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64) / sr
    sig = (0.15 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    raw = encode_pcm(np.stack([sig, sig], axis=1), "f32le")
    chunk_size = 960 * 8

    async def _run_player(pid: str) -> bytes:
        async def source():
            for off in range(0, len(raw), chunk_size):
                yield raw[off : off + chunk_size]

        out = bytearray()
        async for c in wrap_stream_dsp_stream(mass, pid, source(), _FakeAudioFormat(sample_rate=sr)):
            out.extend(c)
        return bytes(out)

    res_a, res_b = await asyncio.gather(_run_player("p_a"), _run_player("p_b"))
    assert len(res_a) == len(raw) and len(res_b) == len(raw)
    assert res_a != res_b  # Independent presets produced distinct processed outputs

    # Verify early generator close / cancellation cleans up cleanly without errors
    async def infinite_source():
        while True:
            yield raw[:chunk_size]

    gen = wrap_stream_dsp_stream(mass, "p_cancel", infinite_source(), _FakeAudioFormat(sample_rate=sr))
    first = await gen.__anext__()
    assert len(first) == chunk_size
    await gen.aclose()


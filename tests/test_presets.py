"""Tests for on-disk /data/stream_dsp_presets/ store and JSON import/export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from cixpack_stream_dsp.config import DEFAULT_PRESET, PRESETS, StreamDspConfig
from cixpack_stream_dsp.presets import (
    PRESET_CURRENT,
    delete_preset_file,
    ensure_default_presets,
    export_preset_json,
    list_presets,
    load_preset_by_slug,
    parse_preset_json,
    save_current_preset,
    save_preset_file,
)


def test_populate_and_list_presets_alphabetical(tmp_path: Path) -> None:
    pdir = tmp_path / "stream_dsp_presets"
    ensure_default_presets(pdir)
    files = sorted(p.name for p in pdir.glob("*.json"))
    assert len(files) == len(PRESETS)

    listed = list_presets(pdir)
    titles = [title for _, title in listed]
    assert titles == sorted(titles, key=str.lower)
    assert DEFAULT_PRESET == "studio_punch"
    assert any(slug == DEFAULT_PRESET for slug, _ in listed)


def test_ensure_defaults_never_overwrites_user_edits(tmp_path: Path) -> None:
    pdir = tmp_path / "presets"
    ensure_default_presets(pdir)
    mr = pdir / "modern_radio.json"
    raw = json.loads(mr.read_text(encoding="utf-8"))
    raw["final_drive_db"] = 4.2
    mr.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    ensure_default_presets(pdir)
    loaded = load_preset_by_slug("modern_radio", pdir)
    assert loaded is not None
    assert loaded.final_drive_db == pytest.approx(4.2)


def test_save_current_and_named_preset_and_delete(tmp_path: Path) -> None:
    pdir = tmp_path / "presets"
    ensure_default_presets(pdir)

    cfg = StreamDspConfig.from_preset("modern_radio", {"final_drive_db": 3.3, "deep_bass_db": 4.0})
    cur_path = save_current_preset(cfg, pdir)
    assert cur_path is not None and cur_path.name == "current.json"
    assert load_preset_by_slug(PRESET_CURRENT, pdir).final_drive_db == pytest.approx(3.3)

    slug, saved_path = save_preset_file(cfg, "My Radio Night", pdir)
    assert slug == "my_radio_night"
    assert saved_path.is_file()

    # Protected presets cannot be deleted
    with pytest.raises(ValueError):
        delete_preset_file(DEFAULT_PRESET, pdir)
    with pytest.raises(ValueError):
        delete_preset_file(PRESET_CURRENT, pdir)

    deleted = delete_preset_file(slug, pdir)
    assert deleted == saved_path
    assert not saved_path.exists()

    # Deleting a built-in preset must not cause ensure_default_presets to resurrect it
    delete_preset_file("warm_lounge", pdir)
    ensure_default_presets(pdir)
    assert not (pdir / "warm_lounge.json").exists()


def test_export_and_import_json_roundtrip() -> None:
    orig = StreamDspConfig.from_preset(
        "classic_fm",
        {
            "final_drive_db": 1.8,
            "bass_shape_pct": 68.0,
            "glue_density_pct": 52.0,
            "stereo_band_trim_pct": [-16.0, -10.0, 2.0, 8.0],
            "band_trim_db": [1.0, 0.5, -0.5, 0.0, 1.2, 0.8, 0.9],
            "band_attack_scale": [1.1, 1.0, 0.9, 1.0, 1.0, 0.85, 0.8],
            "band_release_scale": [1.2, 1.0, 1.0, 0.95, 0.9, 0.85, 0.8],
            "band_thresh_offset_db": [0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5],
            "band_lim_offset_db": [0.0, 0.5, 0.0, 0.0, -0.5, -1.0, -1.0],
        },
    )
    payload = export_preset_json(orig, display_name="Custom Evening FM")
    name, parsed = parse_preset_json(payload)
    assert name == "Custom Evening FM"
    assert parsed.final_drive_db == pytest.approx(1.8)
    assert parsed.bass_shape_pct == pytest.approx(68.0)
    assert parsed.glue_density_pct == pytest.approx(52.0)
    assert parsed.stereo_band_trim_pct == pytest.approx([-16.0, -10.0, 2.0, 8.0])
    assert parsed.band_trim_db == pytest.approx([1.0, 0.5, -0.5, 0.0, 1.2, 0.8, 0.9])
    assert parsed.band_attack_scale == pytest.approx([1.1, 1.0, 0.9, 1.0, 1.0, 0.85, 0.8])
    assert parsed.band_release_scale == pytest.approx([1.2, 1.0, 1.0, 0.95, 0.9, 0.85, 0.8])
    assert parsed.band_thresh_offset_db == pytest.approx([0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5])
    assert parsed.band_lim_offset_db == pytest.approx([0.0, 0.5, 0.0, 0.0, -0.5, -1.0, -1.0])


def test_partial_preset_json_inherits_base_preset() -> None:
    partial_payload = json.dumps(
        {
            "name": "Evening Custom",
            "preset": "modern_radio",
            "final_drive_db": 2.2,
            "deep_bass_db": 4.0,
            "stereo_width_pct": 88.0,
            "phase_rotator_enabled": True,
        }
    )
    name, parsed = parse_preset_json(partial_payload)
    assert name == "Evening Custom"
    assert parsed.final_drive_db == pytest.approx(2.2)
    assert parsed.deep_bass_db == pytest.approx(4.0)
    assert parsed.stereo_width_pct == pytest.approx(88.0)
    assert parsed.phase_rotator is True
    assert parsed.agc_gate_slow_db > parsed.agc_freeze_db


def test_desktop_stream_processor_json_import_roundtrip() -> None:
    """JSON exported from CixPack Stream Processor desktop/VST3 imports losslessly into Music Assistant."""
    desktop_json = json.dumps(
        {
            "name": "Studio Master",
            "preset": "studio_punch",
            "enabled": True,
            "agc_enabled": True,
            "agc_target_db": -19.5,
            "stereo_width_enabled": True,
            "stereo_width_pct": 92.0,
            "stereo_preserve_pan_enabled": True,
            "transient_restore_enabled": True,
            "deharsh_enabled": True,
            "deharsh_speed_pct": 65.0,
            "final_limiter_enabled": True,
            "output_gain_db": -0.5,
            "output_target_lock_enabled": True,
            "output_lufs_target_db": -14.5,
            "output_auto_gain_enabled": False,
            "multiband_enabled": True,
            "density_enabled": True,
            "punch_enabled": True,
            "low_end_enabled": True,
            "clarity_enabled": True,
            "crossover_freqs_hz": [55.0, 145.0, 380.0, 1150.0, 3400.0, 8800.0],
            "band_trim_db": [10.0, 1.2, -0.5, 0.0, 0.8, -1.0, 2.5],
        }
    )
    name, parsed = parse_preset_json(desktop_json)
    assert name == "Studio Master"
    assert parsed.stereo_width_pct == pytest.approx(92.0)
    assert parsed.agc_target_db == pytest.approx(-19.5)
    assert parsed.stereo_preserve_pan_enabled is True
    assert parsed.deharsh_speed_pct == pytest.approx(65.0)
    assert parsed.output_gain_db == pytest.approx(-0.5)
    assert parsed.output_target_lock_enabled is True
    assert parsed.output_lufs_target_db == pytest.approx(-14.5)
    assert parsed.crossover_freqs_hz == pytest.approx([55.0, 145.0, 380.0, 1150.0, 3400.0, 8800.0])
    assert parsed.band_trim_db[0] == pytest.approx(10.0)

    # Re-export uses flat standard JSON (no schema_version) and roundtrips cleanly
    re_exported = export_preset_json(parsed, display_name=name)
    raw = json.loads(re_exported)
    assert "schema_version" not in raw
    _, reparsed = parse_preset_json(re_exported)
    assert reparsed.stereo_width_pct == pytest.approx(92.0)
    assert reparsed.agc_target_db == pytest.approx(-19.5)
    assert reparsed.crossover_freqs_hz == pytest.approx([55.0, 145.0, 380.0, 1150.0, 3400.0, 8800.0])


@pytest.mark.parametrize(
    "bad_slug",
    ["../settings", "..\\settings", "../../etc/passwd", "/etc/passwd", "sub/preset", "a..b", "bad slug!"],
)
def test_preset_slug_rejects_path_traversal(tmp_path: Path, bad_slug: str) -> None:
    """Path traversal and non-slug strings must never read or delete files outside presets_dir."""
    parent_secret = tmp_path / "settings.json"
    parent_secret.write_text('{"secret": true}\n', encoding="utf-8")
    pdir = tmp_path / "presets"
    ensure_default_presets(pdir)

    assert load_preset_by_slug(bad_slug, pdir) is None
    with pytest.raises(ValueError):
        delete_preset_file(bad_slug, pdir)
    assert parent_secret.is_file()



"""Named brush presets per family in the user library (Phase 8 X8, M8
Decision 1), Qt-free: the file follows profiles.py's rules."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tededit import brush_presets, user_library
from tededit.brush_presets import MASK_KEYS, PRESET_KEYS, Preset, Presets

ROOT = Path(__file__).resolve().parents[1]

# The Qt-free modules M8 adds; each task extends the list with its own.
QT_FREE = ["tededit.brush_presets", "tededit.range_rings", "tededit.grid_lines", "tededit.compass",
           "tededit.checkpoints", "tededit.favourites", "tededit.terrain_surface"]


def full_height_values():
    return {"shape": "square", "radius": 37.0, "strength": 2.5, "falloff": "linear",
            "mask_height_min": -5.0, "mask_height_max": None, "mask_slope_min": 2.0, "mask_slope_max": 30.0,
            "mask_codes": frozenset({4, 1}), "mask_invert": True}


def test_round_trip_keeps_values_and_unknowns(tmp_path):
    path = tmp_path / brush_presets.FILE_NAME
    preset = brush_presets.capture("height", "Steep", full_height_values())
    assert tuple(key for key, _ in preset.values) == PRESET_KEYS["height"]
    assert brush_presets.decode(preset) == full_height_values()
    raw = {"format": 1, "theme": {"x": 1},
           "presets": [json.loads(json.dumps(brush_presets.to_json(Presets((preset,)))["presets"][0])),
                       {"name": "Later", "family": "sculpt", "values": {}}]}
    raw["presets"][0]["values"]["mask_future"] = [1, 2]
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded, messages = brush_presets.load(path)
    assert loaded.names("height") == ("Steep",) and messages == ("1 unreadable presets kept but not shown",)
    assert brush_presets.decode(loaded.get("height", "steep")) == full_height_values()
    assert brush_presets.unknown_keys(loaded.get("height", "Steep")) == ("mask_future",)
    brush_presets.save(loaded, path)
    again, _ = brush_presets.load(path)
    assert again.items == loaded.items
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["theme"] == {"x": 1}
    assert {"name": "Later", "family": "sculpt", "values": {}} in data["presets"]
    assert data["presets"][0]["values"]["mask_future"] == [1, 2]
    assert data["presets"][0]["values"]["mask_codes"] == [1, 4]
    assert b"\r\n" not in path.read_bytes()
    assert brush_presets.load(tmp_path / "missing.json") == (Presets(), ())


@pytest.mark.parametrize("content, reason", [
    (b"{not json", "could not be read"),
    (b'{"format": 2, "presets": []}', "newer TED-Edit"),
    (b'{"format": "1", "presets": []}', "could not be read"),
    (b'{"format": 1, "presets": {}}', "could not be read"),
])
def test_unreadable_files_are_never_rewritten(tmp_path, content, reason):
    path = tmp_path / brush_presets.FILE_NAME
    path.write_bytes(content)
    loaded, messages = brush_presets.load(path)
    assert not loaded.writable and reason in loaded.reason and messages == (loaded.reason,)
    preset = brush_presets.capture("height", "A", full_height_values())
    with pytest.raises(user_library.LibraryReadOnly):
        brush_presets.save(loaded, path)
    with pytest.raises(user_library.LibraryReadOnly):
        brush_presets.save(Presets((preset,)), path)
    with pytest.raises(user_library.LibraryReadOnly):
        brush_presets.update(lambda p: brush_presets.upsert(p, preset), path)
    assert path.read_bytes() == content


def test_update_keeps_another_windows_addition(tmp_path):
    path = tmp_path / brush_presets.FILE_NAME
    mine = brush_presets.capture("height", "Mine", full_height_values())
    theirs = brush_presets.capture("texture", "Theirs", {"shape": "circle", "radius": 5.0})
    brush_presets.save(Presets(), path)
    stale, _ = brush_presets.load(path)
    brush_presets.save(brush_presets.upsert(stale, theirs), path)        # another window, between read and write
    seen = []

    def change(current):
        seen.append(current.names("texture"))
        return brush_presets.upsert(current, mine)
    brush_presets.update(change, path)
    loaded, _ = brush_presets.load(path)
    assert seen == [("Theirs",)]
    assert loaded.names("texture") == ("Theirs",) and loaded.names("height") == ("Mine",)


def test_names_unique_per_family_casefold(tmp_path):
    first = brush_presets.capture("height", "Steep", full_height_values())
    second = brush_presets.capture("height", "STEEP", dict(full_height_values(), radius=9.0))
    other = brush_presets.capture("texture", "steep", {"shape": "circle", "radius": 5.0})
    presets = brush_presets.upsert(brush_presets.upsert(Presets((first,)), other), second)
    assert presets.names("height") == ("STEEP",) and presets.names("texture") == ("steep",)
    assert brush_presets.decode(presets.get("height", "steep"))["radius"] == 9.0
    assert brush_presets.removed(presets, "height", "Steep").names("height") == ()
    assert brush_presets.removed(presets, "height", "Steep").names("texture") == ("steep",)
    path = tmp_path / brush_presets.FILE_NAME
    path.write_text(json.dumps({"format": 1, "presets": [
        {"name": "A", "family": "height", "values": {}}, {"name": "a", "family": "height", "values": {}}]}),
        encoding="utf-8")
    loaded, messages = brush_presets.load(path)
    assert loaded.names("height") == ("A",) and len(loaded.kept) == 1


def test_passability_keys_have_no_strength():
    assert "strength" not in PRESET_KEYS["passability"] and "falloff" not in PRESET_KEYS["passability"]
    assert PRESET_KEYS["height"] == PRESET_KEYS["texture"] == ("shape", "radius", "strength", "falloff", *MASK_KEYS)
    assert "mask_slots" not in MASK_KEYS and "mask_zones" not in MASK_KEYS


def test_library_path_is_isolated():
    assert brush_presets.path_of() == user_library.library_dir() / "brush_presets.json"
    assert str(user_library.library_dir()) == os.environ["TEDEDIT_USER_LIBRARY"]


def test_import_loads_no_qt():
    code = f"import sys\nfor name in {QT_FREE!r}: __import__(name)\nprint('PySide6' in sys.modules)"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"

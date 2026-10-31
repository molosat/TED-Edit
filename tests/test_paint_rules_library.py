"""Auto-paint rule sets in the user library (Phase 8 X10, M10 Decision 6),
Qt-free: ``paint_rules.json`` follows brush_presets.py's file rules."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tededit import paint_rules, user_library
from tededit.paint_rules import Library, PaintRule

ROOT = Path(__file__).resolve().parents[1]
QT_FREE = ["tededit.progress", "tededit.erosion", "tededit.paint_rules", "tededit.generators"]

HILLS = (PaintRule("rock", height_min=-5.0, height_max=300.0, slope_min=2.0, slope_max=60.0,
                   codes=frozenset({0x2, 0x1}), on_textures=("grass", "Sand"), invert=True, blend=40.0),
         PaintRule("snow", height_min=250.0, blend=400.0))
COAST = (PaintRule("sand", height_max=0.0),)


def library_path(tmp_path):
    return tmp_path / paint_rules.FILE_NAME


def test_round_trip(tmp_path):
    path = library_path(tmp_path)
    hills, coast = paint_rules.capture("Hills", HILLS, 7), paint_rules.capture("Coast", COAST, 2**31 - 1)
    paint_rules.update(lambda lib: paint_rules.upsert(paint_rules.upsert(lib, hills), coast), path)
    loaded, messages = paint_rules.load(path)
    assert messages == () and loaded.writable and loaded.names() == ("Hills", "Coast")
    assert loaded.get("hills") == hills and loaded.get("COAST") == coast
    assert loaded.get("Hills").seed == 7 and loaded.get("Coast").seed == 2**31 - 1
    assert loaded.get("Hills").rules == HILLS
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == paint_rules.FORMAT == 1
    first = data["rule_sets"][0]["rules"][0]
    assert first["codes"] == [1, 2] and first["on_textures"] == ["grass", "Sand"]
    assert data["rule_sets"][0]["rules"][1]["slope_max"] is None
    assert b"\r\n" not in path.read_bytes()
    assert paint_rules.from_json(paint_rules.to_json(loaded)) == (loaded, ())
    removed = paint_rules.update(lambda lib: paint_rules.removed(lib, "hills"), path)
    assert removed.names() == ("Coast",) and paint_rules.load(path)[0].names() == ("Coast",)


def good_set(name="Good"):
    return paint_rules.to_json(Library((paint_rules.capture(name, COAST, 1),)))["rule_sets"][0]


UNREADABLE_SETS = [
    ("a set without a name", {"seed": 1, "rules": []}),
    ("an empty name", {"name": "  ", "seed": 1, "rules": []}),
    ("a duplicate name by case", {"name": "GOOD", "seed": 1, "rules": []}),
    ("a rule with min above max", {"name": "Bad", "seed": 1, "rules": [
        {"texture": "rock", "height_min": 10, "height_max": 5}]}),
    ("a rule of the wrong type", {"name": "Bad", "seed": 1, "rules": [{"texture": "rock", "blend": "wide"}]}),
    ("a string seed", {"name": "Bad", "seed": "1", "rules": []}),
    ("rules not a list", {"name": "Bad", "seed": 1, "rules": {}}),
    ("a rule with slope max 0", {"name": "Bad", "seed": 1, "rules": [{"texture": "rock", "slope_max": 0}]}),
    ("a height too large for a float", {"name": "Bad", "seed": 1, "rules": [
        {"texture": "rock", "height_min": 10 ** 400}]}),
    ("a blend too large for a float", {"name": "Bad", "seed": 1, "rules": [{"texture": "rock", "blend": 10 ** 400}]}),
    ("a seed too large", {"name": "Bad", "seed": 10 ** 400, "rules": []}),
    ("a code too large", {"name": "Bad", "seed": 1, "rules": [{"texture": "rock", "codes": [10 ** 400]}]}),
]


@pytest.mark.parametrize("label, item", UNREADABLE_SETS, ids=[c[0] for c in UNREADABLE_SETS])
def test_strict_read_keeps_what_it_cannot_show(tmp_path, label, item):
    path = library_path(tmp_path)
    raw = {"format": 1, "rule_sets": [good_set(), item]}
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded, messages = paint_rules.load(path)
    assert loaded.names() == ("Good",), label
    assert messages == ("1 unreadable rule sets kept but not shown",)
    assert loaded.writable
    extra = paint_rules.capture("Extra", COAST, 3)
    paint_rules.update(lambda lib: paint_rules.upsert(lib, extra), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["rule_sets"] == [good_set(), good_set("Extra") | {"seed": 3}, item]


def test_unknown_keys_survive_a_replace(tmp_path):
    path = library_path(tmp_path)
    item = good_set("Hills") | {"colour": "green"}
    item["rules"] = [dict(item["rules"][0], falloff="smooth")]
    path.write_text(json.dumps({"format": 1, "theme": {"x": 1}, "rule_sets": [item]}), encoding="utf-8")
    loaded, _ = paint_rules.load(path)
    stored = loaded.get("hills")
    assert stored.rules == COAST                        # unknown keys are not compared
    # Save the loaded rules again under the same name (a new seed): every
    # unknown key, top level, set and rule, is written back.
    paint_rules.update(lambda lib: paint_rules.upsert(lib, paint_rules.capture("HILLS", stored.rules, 9)), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["theme"] == {"x": 1}
    (saved,) = data["rule_sets"]
    assert saved["name"] == "HILLS" and saved["seed"] == 9 and saved["colour"] == "green"
    assert saved["rules"][0]["falloff"] == "smooth"
    assert paint_rules.load(path)[0].names() == ("HILLS",)


@pytest.mark.parametrize("content, reason", [
    (b"{not json", "paint_rules.json could not be read; fix or move it to save rule sets"),
    (b'{"format": 2, "rule_sets": []}', "paint_rules.json was written by a newer TED-Edit"),
    (b'{"format": "1", "rule_sets": []}', "paint_rules.json could not be read; fix or move it to save rule sets"),
    (b'{"format": 1, "rule_sets": {}}', "paint_rules.json could not be read; fix or move it to save rule sets"),
    (b'{"format": 1}', "paint_rules.json could not be read; fix or move it to save rule sets"),
])
def test_unreadable_or_newer_file_is_read_only(tmp_path, content, reason):
    path = library_path(tmp_path)
    path.write_bytes(content)
    loaded, messages = paint_rules.load(path)
    assert not loaded.writable and loaded.reason == reason and messages == (reason,)
    with pytest.raises(user_library.LibraryReadOnly):
        paint_rules.update(lambda lib: paint_rules.upsert(lib, paint_rules.capture("A", COAST, 1)), path)
    assert path.read_bytes() == content


def test_concurrent_update_keeps_both(tmp_path):
    path = library_path(tmp_path)
    errors = []

    def save(rule_set):
        def change(lib):
            time.sleep(0.05)
            return paint_rules.upsert(lib, rule_set)
        try:
            paint_rules.update(change, path)
        except Exception as exc:                        # reported below, never lost in the thread
            errors.append(exc)
    threads = [threading.Thread(target=save, args=(paint_rules.capture(name, COAST, 1),), daemon=True)
               for name in ("First", "Second")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert sorted(paint_rules.load(path)[0].names()) == ["First", "Second"]


def test_missing_file_is_empty_and_writable(tmp_path):
    path = library_path(tmp_path)
    assert paint_rules.load(path) == (Library(), ())
    assert paint_rules.update(lambda lib: None, path) is None and not path.exists()
    written = paint_rules.update(lambda lib: paint_rules.upsert(lib, paint_rules.capture("A", COAST, 1)), path)
    assert written.names() == ("A",) and paint_rules.load(path)[0] == written


def test_default_path_is_the_user_library(tmp_path, monkeypatch):
    monkeypatch.setenv(user_library.ENV, str(tmp_path))
    assert paint_rules.path_of() == tmp_path / "paint_rules.json"


def test_import_loads_no_qt():
    code = f"import sys\nfor name in {QT_FREE!r}: __import__(name)\nprint('PySide6' in sys.modules)"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"

"""Target-mod profiles in the user library (Phase 8 X6, Decisions 12-13), Qt-free."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tededit import prefabs, profiles, user_library
from tededit.profiles import DEFAULT, Profile, Profiles

ROOT = Path(__file__).resolve().parents[1]


def library_file():
    return user_library.library_dir() / profiles.FILE_NAME


def test_library_path_is_isolated():
    here = user_library.library_dir()
    assert str(here) == os.environ["TEDEDIT_USER_LIBRARY"]
    assert profiles.path_of() == here / "profiles.json"
    assert prefabs.library_dir is user_library.library_dir
    assert prefabs.LibraryReadOnly is user_library.LibraryReadOnly and prefabs.ENV == user_library.ENV
    out = subprocess.run([sys.executable, "-c", "import sys; import tededit.profiles, tededit.user_library; "
                          "print('PySide6' in sys.modules)"], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert out.stdout.strip() == "False", out.stderr


def test_round_trip(tmp_path):
    path = tmp_path / "profiles.json"
    stored = Profiles((Profile("Mod A", "C:/mods/a", "C:/game", "3"), Profile("Mod B", "", "", "")))
    profiles.save(stored, path)
    loaded, messages = profiles.load(path)
    assert loaded.items == stored.items and messages == ()
    raw = path.read_bytes()
    assert json.loads(raw)["format"] == 1 and b"\r\n" not in raw
    assert profiles.load(tmp_path / "missing.json") == (Profiles(), ())


@pytest.mark.parametrize("content, reason", [(b"{not json", "could not be read"),
                                             (b'{"format": 2, "profiles": []}', "newer TED-Edit")])
def test_unreadable_and_newer_never_rewritten(tmp_path, content, reason):
    path = tmp_path / "profiles.json"
    path.write_bytes(content)
    loaded, messages = profiles.load(path)
    assert not loaded.writable and reason in loaded.reason and messages == (loaded.reason,)
    with pytest.raises(user_library.LibraryReadOnly):
        profiles.save(loaded, path)
    with pytest.raises(user_library.LibraryReadOnly):
        profiles.save(Profiles((Profile("X"),)), path)
    with pytest.raises(user_library.LibraryReadOnly):
        profiles.update(lambda p: profiles.upsert(p, Profile("X")), path)
    assert path.read_bytes() == content


def test_unreadable_items_kept(tmp_path):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"format": 1, "profiles": [{"name": "A"}, {"name": 5}], "theme": {"x": 1}}),
                    encoding="utf-8")
    loaded, messages = profiles.load(path)
    assert loaded.names() == ("A",) and messages == ("1 unreadable profiles kept but not shown",)
    profiles.update(lambda p: profiles.upsert(p, Profile("B", game_folder="G")), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert {"name": 5} in data["profiles"] and data["theme"] == {"x": 1}
    assert [p["name"] for p in data["profiles"] if isinstance(p["name"], str)] == ["A", "B"]


def test_with_default_and_problems(tmp_path):
    current = Profile("ignored", "M", "G", "2")
    shown = profiles.with_default(Profiles(), current)
    assert shown.names() == (DEFAULT,) and shown.get(DEFAULT) == Profile(DEFAULT, "M", "G", "2")
    stored = Profiles((Profile("A"), Profile(DEFAULT, "x")))
    assert profiles.with_default(stored, current) is stored
    assert profiles.problems(Profile("E")) == ""
    assert profiles.problems(Profile("Ok", str(tmp_path), str(tmp_path))) == ""
    missing = str(tmp_path / "nope")
    assert profiles.problems(Profile("G", game_folder=missing)) == f"Game folder {missing} does not exist"
    assert profiles.problems(Profile("M", mod_folder=missing)) == f"Mod folder {missing} does not exist"


def test_default_cannot_be_removed():
    stored = Profiles((Profile(DEFAULT), Profile("A")))
    with pytest.raises(ValueError, match="The Default profile cannot be deleted"):
        profiles.removed(stored, DEFAULT)
    assert profiles.removed(stored, "A").names() == (DEFAULT,)
    with pytest.raises(ValueError):
        profiles.renamed(stored, "A", DEFAULT)
    with pytest.raises(ValueError):
        profiles.renamed(stored, "A", " ")
    assert profiles.renamed(stored, "A", "B").names() == (DEFAULT, "B")


def test_unknown_item_keys_are_kept(tmp_path):
    """Adversarial 4: a profile's unknown keys survive any write, its own
    update included."""
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"format": 1, "profiles": [{"name": "A", "color": "red", "notes": {"x": 1}}]}),
                    encoding="utf-8")
    profiles.update(lambda p: profiles.upsert(p, Profile("B")), path)
    profiles.update(lambda p: profiles.upsert(p, Profile("A", game_folder="G")), path)
    profiles.update(lambda p: profiles.renamed(p, "A", "C"), path)
    item = json.loads(path.read_text(encoding="utf-8"))["profiles"][0]
    assert item == {"name": "C", "mod_folder": "", "game_folder": "G", "test_slot": "", "color": "red",
                    "notes": {"x": 1}}
    assert profiles.load(path)[0].get("C") == Profile("C", game_folder="G")

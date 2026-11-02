"""Type favourites (Phase 8 X8, M8 Decision 9), Qt-free: one list per map
kind in the user library's favourites.json, following the profile and
prefab libraries' rules."""

import json

import pytest

from tededit import favourites, user_library
from tededit.favourites import Favourites


def test_round_trip_and_unknowns(tmp_path):
    path = tmp_path / favourites.FILE_NAME
    raw = {"format": 1, "land": ["PROP_A", 7, "PROP_B", "prop_a", ""], "space": ["SHIP"], "future": {"x": 1}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded, messages = favourites.load(path)
    assert loaded.writable and favourites.names(loaded, "land") == ("PROP_A", "PROP_B")
    assert favourites.names(loaded, "space") == ("SHIP",)
    assert messages == ("3 unreadable favourites kept but not shown",)
    changed = favourites.pinned(loaded, "land", "PROP_C")
    favourites.save(changed, path)
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["future"] == {"x": 1}
    assert written["land"] == ["PROP_A", "PROP_B", "PROP_C", 7, "prop_a", ""]       # the unreadable kept
    assert written["space"] == ["SHIP"] and written["format"] == 1
    assert favourites.names(favourites.load(path)[0], "land") == ("PROP_A", "PROP_B", "PROP_C")
    assert favourites.load(tmp_path / "missing.json") == (Favourites(), ())


@pytest.mark.parametrize("content, reason", [
    (b"{not json", "could not be read"),
    (b'{"format": 2, "land": []}', "newer TED-Edit"),
    (b'{"format": "1", "land": []}', "could not be read"),
    (b'{"format": 1, "land": {}}', "could not be read"),
])
def test_unreadable_files_are_never_rewritten(tmp_path, content, reason):
    path = tmp_path / favourites.FILE_NAME
    path.write_bytes(content)
    loaded, messages = favourites.load(path)
    assert not loaded.writable and reason in loaded.reason and messages == (loaded.reason,)
    with pytest.raises(user_library.LibraryReadOnly):
        favourites.save(loaded, path)
    with pytest.raises(user_library.LibraryReadOnly):
        favourites.save(Favourites(land=("A",)), path)
    with pytest.raises(user_library.LibraryReadOnly):
        favourites.update(lambda fav: favourites.pinned(fav, "land", "A"), path)
    assert path.read_bytes() == content


def test_update_keeps_another_windows_addition(tmp_path):
    path = tmp_path / favourites.FILE_NAME
    favourites.save(Favourites(), path)
    stale, _ = favourites.load(path)
    favourites.save(favourites.pinned(stale, "space", "THEIRS"), path)     # another window, between read and write
    seen = []

    def change(current):
        seen.append(favourites.names(current, "space"))
        return favourites.pinned(current, "land", "MINE")
    favourites.update(change, path)
    assert seen == [("THEIRS",)]
    final, _ = favourites.load(path)
    assert favourites.names(final, "land") == ("MINE",) and favourites.names(final, "space") == ("THEIRS",)
    assert favourites.update(lambda current: None, path) is None


def test_casefold_duplicates():
    fav = favourites.pinned(Favourites(), "land", "FOO")
    assert favourites.pinned(fav, "land", "foo") is fav
    assert favourites.is_pinned(fav, "land", "Foo") and not favourites.is_pinned(fav, "space", "FOO")
    assert favourites.names(favourites.pinned(fav, "space", "foo"), "space") == ("foo",)
    assert favourites.unpinned(fav, "land", "fOo") == Favourites()
    assert favourites.unpinned(fav, "land", "BAR") is fav
    with pytest.raises(ValueError):
        favourites.pinned(fav, "texture", "X")


def test_unpin_also_drops_a_case_duplicate_kept_verbatim(tmp_path):
    """Step-3 row 25: a case duplicate is kept verbatim (never shown), so
    Unpin of the shown name drops it too; else it comes back on reload."""
    path = tmp_path / favourites.FILE_NAME
    raw = {"format": 1, "land": ["PROP_A", "prop_a", 7, "PROP_B"], "space": ["prop_a"]}
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded, _messages = favourites.load(path)
    favourites.save(favourites.unpinned(loaded, "land", "Prop_A"), path)
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["land"] == ["PROP_B", 7] and written["space"] == ["prop_a"]
    assert not favourites.is_pinned(favourites.load(path)[0], "land", "PROP_A")

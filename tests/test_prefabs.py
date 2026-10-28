"""The prefab library (X5, P8-D5): versioned, atomic, never rewritten when
it cannot be read, isolated from the real profile in tests."""

import json
import os
from pathlib import Path

import pytest

from tededit import prefabs
from tededit.placement_tools import facing_angle
from tededit.prefabs import Library, LibraryReadOnly, Prefab, PrefabObject


def obj(type_name="PROP_A", x=0.0, y=0.0, z=0.0, h=0.0, **kw):
    return PrefabObject(type_name, x, y, z, (0.0, 0.0, h), **kw)


TRIO = Prefab("Trio", "land", (obj(x=-50.0, team_entry=False, fields=(("object.owner", 1), ("object.health", 0.5)),
                                   marker_hint="AttackHint", starting_object=3),
                               obj("PROP_B", x=50.0, h=90.0), obj(y=40.0, z=10.0)),
              thumbnail=b"\x89PNG\r\n\x1a\nfake")
SOLO = Prefab("Solo", "space", (obj("SHIP", z=-30.0),))


def test_library_dir_is_isolated(monkeypatch):
    here = prefabs.library_dir()
    assert here == Path(os.environ["TEDEDIT_USER_LIBRARY"])
    appdata = os.environ.get("APPDATA", "")
    real = Path(os.path.expanduser("~"))
    assert "library" in here.parts[-1] and real / "AppData" / "Roaming" != Path(appdata)
    monkeypatch.delenv("TEDEDIT_USER_LIBRARY")
    assert prefabs.library_dir() == Path(os.environ["APPDATA"]) / "tededit"


def test_round_trip():
    library = Library((TRIO, SOLO))
    prefabs.save(library)
    loaded, messages = prefabs.load()
    assert messages == () and loaded.prefabs == (TRIO, SOLO) and loaded.writable
    raw = (prefabs.library_dir() / prefabs.FILE_NAME).read_bytes()
    assert json.loads(raw)["format"] == 1 and raw.endswith(b"\n") and b"\r" not in raw


@pytest.mark.parametrize("text,reason", [("{not json", "could not be read"),
                                         ('{"format": 2, "prefabs": []}', "written by a newer TED-Edit"),
                                         ('[1, 2]', "could not be read")])
def test_unreadable_and_newer_files_are_never_rewritten(text, reason):
    path = prefabs.library_dir() / prefabs.FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    library, _ = prefabs.load()
    assert not library.writable and reason in library.reason
    with pytest.raises(LibraryReadOnly):
        prefabs.save(library)
    with pytest.raises(LibraryReadOnly):
        prefabs.save(Library((TRIO,)), base=library)
    assert path.read_text(encoding="utf-8") == text


def test_unreadable_items_are_kept():
    path = prefabs.library_dir() / prefabs.FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    good = prefabs.to_json(Library((TRIO,)))["prefabs"][0]
    bad = {"name": 3, "objects": "x", "future": True}
    path.write_text(json.dumps({"format": 1, "prefabs": [good, bad]}), encoding="utf-8")
    library, messages = prefabs.load()
    assert library.prefabs == (TRIO,) and messages == ("1 unreadable prefabs kept but not shown",)
    prefabs.save(prefabs.with_prefab(library, SOLO))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert bad in data["prefabs"] and [p["name"] for p in data["prefabs"] if isinstance(p["name"], str)] == [
        "Trio", "Solo"]


def test_save_is_atomic(monkeypatch):
    prefabs.save(Library((TRIO,)))
    path = prefabs.library_dir() / prefabs.FILE_NAME
    before = path.read_bytes()

    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        prefabs.save(Library((TRIO, SOLO)))
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.part"))


def test_capture_relative_to_the_centroid():
    rows = [("PROP_A", (100.0, 100.0, 30.0), (0, 0, 10.0), 30.0, None, (), None, None),
            ("PROP_A", (200.0, 100.0, 30.0), (0, 0, 20.0), 30.0, None, (), None, None),
            ("PROP_B", (150.0, 250.0, 40.0), (0, 0, 30.0), 30.0, True, (("object.owner", 1),), "Hint", 2)]
    prefab = prefabs.capture("P", "land", rows)
    assert [(o.x, o.y, o.z) for o in prefab.objects] == [(-50.0, -50.0, 0.0), (50.0, -50.0, 0.0), (0.0, 100.0, 10.0)]
    assert prefab.objects[2].fields == (("object.owner", 1),) and prefab.objects[2].marker_hint == "Hint"
    assert prefab.types == ("PROP_A", "PROP_B")
    space = prefabs.capture("S", "space", [(n, (x, y, z), r, None, None, (), None, None)
                                           for n, (x, y, z), r, *_ in rows])
    assert [o.z for o in space.objects] == pytest.approx([-10 / 3, -10 / 3, 20 / 3])


def test_layout_turns_counter_clockwise():
    prefab = Prefab("P", "land", (obj(x=100.0, y=0.0, h=0.0),))
    xy, headings = prefabs.layout(prefab, (500.0, 500.0), 90.0)
    assert xy[0] == pytest.approx((500.0, 600.0), abs=1e-9) and headings[0] == pytest.approx(90.0)
    xy15, h15 = prefabs.layout(prefab, (0.0, 0.0), 15.0)
    back, hb = prefabs.layout(Prefab("Q", "land", (obj(x=float(xy15[0][0]), y=float(xy15[0][1]),
                                                          h=float(h15[0])),)), (0.0, 0.0), 345.0)
    assert back[0] == pytest.approx((100.0, 0.0), abs=1e-9) and hb[0] == pytest.approx(0.0, abs=1e-9)


def test_starters():
    names = [p.name for p in prefabs.STARTERS]
    assert names == ["Base layout", "Build-pad ring", "Reinforcement cluster"]
    assert [len(p.objects) for p in prefabs.STARTERS] == [7, 8, 3]
    assert all(p.builtin and p.kind == "land" for p in prefabs.STARTERS)
    ring = prefabs.STARTERS[1]
    for o in ring.objects:
        assert o.rotation[2] == pytest.approx(facing_angle((0.0, 0.0), (o.x, o.y)), abs=1e-6)


HUGE = 10 ** 400        # valid JSON, too large for a float or a 32-bit field


@pytest.mark.parametrize("change", [{"x": HUGE}, {"rotation": [0.0, 0.0, HUGE]}, {"fields": {"Health": HUGE}},
                                    {"fields": {"Enable_Level": -2 ** 31 - 1}}, {"starting_object": 2 ** 32}])
def test_out_of_range_numbers_make_an_item_unreadable(change):
    # A hand-edited number the editor could never write is an unreadable
    # item, kept as written; never an exception (review finding).
    path = prefabs.library_dir() / prefabs.FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    bad = prefabs.to_json(Library((TRIO,)))["prefabs"][0]
    bad["objects"][0].update(change)
    path.write_text(json.dumps({"format": 1, "prefabs": [bad]}), encoding="utf-8")
    library, messages = prefabs.load()
    assert library.writable and library.prefabs == () and len(library.kept) == 1
    assert messages == ("1 unreadable prefabs kept but not shown",)


def test_a_save_from_a_stale_baseline_is_refused():
    """save() reread the file but never compared the
    baseline; another window's prefab was dropped."""
    prefabs.save(Library((TRIO,)))
    path = prefabs.library_dir() / prefabs.FILE_NAME
    mine, _ = prefabs.load()
    prefabs.save(prefabs.with_prefab(prefabs.load()[0], SOLO))      # another window, meanwhile
    with pytest.raises(Exception) as refused:
        prefabs.save(prefabs.with_prefab(mine, obj_prefab("Mine")), base=mine)
    assert type(refused.value).__name__ == "LibraryChanged"
    assert [p.name for p in prefabs.load(path)[0].prefabs] == ["Trio", "Solo"]


def obj_prefab(name):
    return Prefab(name, "land", (obj(),))


def test_interleaved_writers_serialise_and_keep_both():
    """Two writers that each read, modify and replace: the second waits
    for the first under the library's lock and applies its change to what
    the first wrote."""
    import threading
    prefabs.save(Library((TRIO,)))
    inside, release = threading.Event(), threading.Event()
    errors = []

    def slow(library):
        inside.set()
        assert release.wait(5)
        return prefabs.with_prefab(library, obj_prefab("First"))

    def first():
        try:
            prefabs.update(slow)
        except Exception as exc:          # reported below
            errors.append(exc)
    thread = threading.Thread(target=first)
    thread.start()
    assert inside.wait(5)
    second = threading.Thread(target=lambda: prefabs.update(lambda lib: prefabs.with_prefab(lib, obj_prefab("Second"))))
    second.start()
    second.join(0.3)
    assert second.is_alive()              # waiting for the lock, not writing over the first
    release.set()
    thread.join(5)
    second.join(5)
    assert not errors and not thread.is_alive() and not second.is_alive()
    assert [p.name for p in prefabs.load()[0].prefabs] == ["Trio", "First", "Second"]


def test_each_writer_stages_in_a_file_of_its_own(monkeypatch):
    staged = []
    real = os.replace

    def spy(source, target):
        staged.append(Path(source).name)
        return real(source, target)
    monkeypatch.setattr(os, "replace", spy)
    prefabs.save(Library((TRIO,)))
    prefabs.save(Library((TRIO, SOLO)))
    assert len(staged) == 2 and len(set(staged)) == 2
    assert all(name != prefabs.FILE_NAME + ".part" and name.endswith(".part") for name in staged)


def test_a_read_denied_while_a_writer_replaces_is_retried(monkeypatch):
    """Adversarial pass: on Windows a read can be denied while os.replace
    runs; the library must not read as unreadable (read-only) for that."""
    prefabs.save(Library((TRIO,)))
    real, denied = Path.read_bytes, []

    def read(self):
        if self.name == prefabs.FILE_NAME and len(denied) < 2:
            denied.append(self)
            raise PermissionError(13, "denied")
        return real(self)
    monkeypatch.setattr(Path, "read_bytes", read)
    library, messages = prefabs.load()
    assert library.writable and library.prefabs == (TRIO,) and messages == () and len(denied) == 2

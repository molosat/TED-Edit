"""The one library-file helper (Phase 8 M13 Decision 1): every user library
kind (brush presets, favourites, auto-paint rule sets, prefabs, profiles,
snippets) reads and writes through ``user_library.LibraryFile``. A bad file
is reported read-only and never blocks; a write is atomic and never loses
another window's change. Every path is under ``tmp_path``."""
import ast
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import pytest

from tededit import brush_presets, favourites, paint_rules, prefabs, profiles, snippets, user_library

ROOT = Path(__file__).resolve().parents[1]


def _preset(lib, name):
    return brush_presets.upsert(lib, brush_presets.capture("height", name, {"radius": 10.0}))


def _favourite(lib, name):
    return favourites.pinned(lib, "land", name)


def _rule_set(lib, name):
    return paint_rules.upsert(lib, paint_rules.capture(name, [paint_rules.PaintRule("grass")], 1))


def _prefab(lib, name):
    item = prefabs.Prefab(name, "land", (prefabs.PrefabObject("PROP_A", 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),))
    return prefabs.with_prefab(lib, item)


def _profile(lib, name):
    return profiles.upsert(lib, profiles.Profile(name, "mods", "game", "slot"))


def _snippet(lib, name):
    return snippets.upsert(lib, snippets.Snippet(name, "print(1)"))


# module, its list key, an unreadable item of that list, add(library, name), names(library)
KINDS = {
    "brush_presets": (brush_presets, "presets", {"family": "height"}, _preset,
                      lambda lib: lib.names("height")),
    "favourites": (favourites, "land", 5, _favourite, lambda lib: lib.land),
    "paint_rules": (paint_rules, "rule_sets", {"name": ""}, _rule_set, lambda lib: lib.names()),
    "prefabs": (prefabs, "prefabs", {"name": 3}, _prefab, lambda lib: tuple(p.name for p in lib.prefabs)),
    "profiles": (profiles, "profiles", {"name": ""}, _profile, lambda lib: lib.names()),
    "snippets": (snippets, "snippets", {"name": "x"}, _snippet, lambda lib: lib.names()),
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _seed(kind, path, *names):
    module, _key, _bad, add, _names = KINDS[kind]
    module.update(lambda lib: _add_all(add, lib, names), path)


def _add_all(add, lib, names):
    for name in names:
        lib = add(lib, name)
    return lib


def test_every_kind_uses_the_one_helper():
    """Each kind declares FILE, and no kind module reads, locks or writes a
    file itself (the six copies M5-M12 made are gone)."""
    banned = {"read_bytes", "atomic_write_text", "atomic_write_bytes", "locked", "_locked", "_read",
              "open", "write_text", "write_bytes"}
    found = []
    for kind, (module, *_rest) in KINDS.items():
        assert isinstance(module.FILE, user_library.LibraryFile), kind
        assert module.FILE.file_name == module.FILE_NAME, kind
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name in banned:
                    found.append((kind, name, node.lineno))
    assert not found, found


BAD = {
    "not json": (b"not json at all", "unreadable"),
    "invalid utf-8": (b"\xff\xfe\x00{", "unreadable"),
    "format 2 with the list": (None, "newer"),
    "format 2 without the list": (b'{"format": 2}', "newer"),
    "format text": (b'{"format": "1"}', "unreadable"),
    "format bool": (b'{"format": true}', "unreadable"),
    "not an object": (b"[1, 2]", "unreadable"),
    "list not a list": (None, "unreadable"),
    "nested too deep": (b"[" * 100_000, "unreadable"),
}


@pytest.mark.parametrize("case", BAD, ids=list(BAD))
@pytest.mark.parametrize("kind", KINDS, ids=list(KINDS))
def test_bad_files_are_read_only_and_never_block(tmp_path, kind, case):
    module, key, _bad, add, _names = KINDS[kind]
    path = tmp_path / module.FILE_NAME
    data, expected = BAD[case]
    if case == "format 2 with the list":
        data = json.dumps({"format": 2, key: []}).encode()
    elif case == "list not a list":
        data = json.dumps({"format": 1, key: 5}).encode()
    path.write_bytes(data)
    before = _sha(path)
    library, messages = module.load(path)
    reason = (f"{path.name} was written by a newer TED-Edit" if expected == "newer"
              else f"{path.name} could not be read; fix or move it to save {module.FILE.noun}")
    assert (library.writable, library.reason, messages) == (False, reason, (reason,))
    with pytest.raises(user_library.LibraryReadOnly):
        module.update(lambda lib: add(lib, "new"), path)
    with pytest.raises(user_library.LibraryReadOnly):      # even a change that ignores what it read
        module.update(lambda lib: add(module.FILE.empty(), "new"), path)
    assert _sha(path) == before


@pytest.mark.parametrize("kind", KINDS, ids=list(KINDS))
def test_unreadable_items_and_unknown_keys_survive_a_write(tmp_path, kind):
    module, key, bad, add, names = KINDS[kind]
    path = tmp_path / module.FILE_NAME
    _seed(kind, path, "first")
    data = json.loads(path.read_text(encoding="utf-8"))
    data[key].append(bad)
    data["zz_unknown"] = {"kept": [1, 2]}
    path.write_text(json.dumps(data), encoding="utf-8")
    library, messages = module.load(path)
    assert library.writable and len(messages) == 1 and "kept but not shown" in messages[0]
    module.update(lambda lib: add(lib, "second"), path)
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["zz_unknown"] == {"kept": [1, 2]} and bad in after[key]
    assert names(module.load(path)[0]) == ("first", "second")


@pytest.mark.parametrize("kind", KINDS, ids=list(KINDS))
def test_a_failed_write_keeps_the_old_bytes(tmp_path, kind, monkeypatch):
    module, _key, _bad, add, _names = KINDS[kind]
    path = tmp_path / module.FILE_NAME
    _seed(kind, path, "first")
    before = _sha(path)

    def refuse(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(user_library.os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        module.update(lambda lib: add(lib, "second"), path)
    assert _sha(path) == before
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("stage", ["write", "fsync"])
@pytest.mark.parametrize("kind", KINDS, ids=list(KINDS))
def test_a_failed_staging_keeps_the_old_bytes(tmp_path, kind, stage, monkeypatch):
    """a failure while staging (the write or the fsync, before
    the replace) leaves the old file as it was and no .part behind."""
    module, _key, _bad, add, _names = KINDS[kind]
    path = tmp_path / module.FILE_NAME
    _seed(kind, path, "first")
    before = _sha(path)

    def refuse(*_args, **_kwargs):
        raise OSError("disk full")
    if stage == "fsync":
        monkeypatch.setattr(user_library.os, "fsync", refuse)
    else:
        real_open = open

        class Torn:
            """The staged file is created, then its write fails part-way."""
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                self.stream.close()
            def write(self, data):
                self.stream.write(data[:3])
                raise OSError("disk full")

        def staged_open(file, *args, **kwargs):
            stream = real_open(file, *args, **kwargs)
            return Torn(stream) if str(file).endswith(".part") else stream
        monkeypatch.setattr(user_library, "open", staged_open, raising=False)
    with pytest.raises(OSError, match="disk full"):
        module.update(lambda lib: add(lib, "second"), path)
    assert _sha(path) == before
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("kind", KINDS, ids=list(KINDS))
def test_concurrent_updates_both_land(tmp_path, kind):
    module, _key, _bad, add, names = KINDS[kind]
    path = tmp_path / module.FILE_NAME

    def slow(name):
        def change(lib):
            time.sleep(0.05)
            return add(lib, name)
        module.update(change, path)
    threads = [threading.Thread(target=slow, args=(name,)) for name in ("one", "two")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert sorted(names(module.load(path)[0])) == ["one", "two"]


@pytest.mark.parametrize("kind", KINDS, ids=list(KINDS))
def test_a_change_returning_a_read_only_library_writes_nothing(tmp_path, kind):
    module, _key, _bad, _add, _names = KINDS[kind]
    path = tmp_path / module.FILE_NAME
    _seed(kind, path, "first")
    before = _sha(path)
    with pytest.raises(user_library.LibraryReadOnly):
        module.update(lambda lib: module.FILE.read_only("held"), path)
    assert _sha(path) == before


def test_tests_never_see_the_real_profile(tests_conftest):
    """conftest redirects the user library and APPDATA: the default path is
    under the test's own profile folder, never the user's."""
    default = user_library.library_dir()
    assert default == Path(os.environ[user_library.ENV])
    assert Path(os.environ["APPDATA"]).parent == default.parent
    if tests_conftest._PROFILE:
        roaming = Path(tests_conftest._PROFILE).parent / "Roaming"     # the user's APPDATA
        assert roaming not in default.parents and default != roaming / "tededit", default

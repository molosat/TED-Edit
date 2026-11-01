"""The snippet library (Phase 8 X12, M12 verification criteria), Qt-free: ``snippets.json``
follows paint_rules.py's file rules: strict reads, unreadable items and
unknown keys kept and written back, an unreadable or newer file never
rewritten, every write under the file's lock."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from script_helpers import sha
from tededit import snippets, user_library
from tededit.snippets import Library, Snippet

ROOT = Path(__file__).resolve().parents[1]
QT_FREE = ["tededit.snippets", "tededit.scripting", "tededit.batch", "tededit.batch_worker", "tededit.game_templates"]

UNREADABLE = "snippets.json could not be read; fix or move it to save snippets"
NEWER = "snippets.json was written by a newer TED-Edit"


def library_path(tmp_path):
    return tmp_path / "snippets.json"


def test_constants():
    assert (snippets.FORMAT, snippets.FILE_NAME, snippets.MAX_NAME, snippets.MAX_CODE) == (
        1, "snippets.json", 80, 1_000_000)


def test_round_trip(tmp_path):
    path = library_path(tmp_path)
    first = Snippet("Raise ridge", "for i in range(3):\n\tprint('héights — ü')\r\nx = 1\r\n", {})
    second = Snippet("Clear", "doc.layers  # 日本\n", {})
    snippets.update(lambda lib: snippets.upsert(snippets.upsert(lib, first), second), path)
    loaded, messages = snippets.load(path)
    assert messages == () and loaded.writable and loaded.reason == ""
    assert loaded.names() == ("Raise ridge", "Clear")
    assert loaded.items == (first, second)
    assert loaded.get("raise RIDGE").code == first.code          # tabs, non-ASCII and CRLF exactly
    assert loaded.get("clear").code == second.code
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"format": 1, "snippets": [{"name": "Raise ridge", "code": first.code},
                                              {"name": "Clear", "code": second.code}]}
    assert snippets.from_json(snippets.to_json(loaded)) == (loaded, ())
    after = snippets.update(lambda lib: snippets.removed(lib, "RAISE ridge"), path)
    assert after.names() == ("Clear",) and snippets.load(path)[0].names() == ("Clear",)


GOOD = {"name": "Good", "code": "print(1)\n"}

UNREADABLE_ITEMS = [
    ("no name", {"code": "x = 1"}),
    ("a blank name", {"name": "   ", "code": "x = 1"}),
    ("a name of 81 characters", {"name": "n" * 81, "code": "x = 1"}),
    ("a duplicate name by case", {"name": "  gOOD ", "code": "x = 2"}),
    ("a non-string code", {"name": "Bad", "code": 7}),
    ("a code of MAX_CODE + 1 characters", {"name": "Bad", "code": "#" * (snippets.MAX_CODE + 1)}),
    ("not an object", ["Bad", "x = 1"]),
]


@pytest.mark.parametrize("label, item", UNREADABLE_ITEMS, ids=[c[0] for c in UNREADABLE_ITEMS])
def test_strict_read_keeps_what_it_cannot_show(tmp_path, label, item):
    path = library_path(tmp_path)
    path.write_text(json.dumps({"format": 1, "snippets": [GOOD, item]}), encoding="utf-8")
    loaded, messages = snippets.load(path)
    assert loaded.names() == ("Good",), label
    assert messages == ("1 unreadable snippets kept but not shown",)
    assert loaded.writable
    snippets.update(lambda lib: snippets.upsert(lib, Snippet("Extra", "y = 2", {})), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["snippets"] == [GOOD, {"name": "Extra", "code": "y = 2"}, item]
    assert snippets.load(path)[1] == ("1 unreadable snippets kept but not shown",)


def test_limits_are_inclusive(tmp_path):
    path = library_path(tmp_path)
    name, code = " " + "n" * snippets.MAX_NAME + " ", "#" * snippets.MAX_CODE
    path.write_text(json.dumps({"format": 1, "snippets": [{"name": name, "code": code}]}), encoding="utf-8")
    loaded, messages = snippets.load(path)
    assert messages == () and loaded.names() == (name,) and loaded.get("N" * snippets.MAX_NAME).code == code


def test_unknown_keys_survive_a_replace(tmp_path):
    path = library_path(tmp_path)
    item = {"name": "Hills", "code": "old()", "colour": "green", "tags": ["a"]}
    path.write_text(json.dumps({"format": 1, "theme": {"x": 1}, "snippets": [item]}), encoding="utf-8")
    loaded, _ = snippets.load(path)
    stored = loaded.get("hills")
    assert stored == Snippet("Hills", "old()", {})                # extra is not compared
    assert stored.extra == {"colour": "green", "tags": ["a"]}
    snippets.update(lambda lib: snippets.upsert(lib, Snippet("HILLS", "new()", {})), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["theme"] == {"x": 1}
    assert data["snippets"] == [{"name": "HILLS", "code": "new()", "colour": "green", "tags": ["a"]}]
    assert snippets.load(path)[0].names() == ("HILLS",)


@pytest.mark.parametrize("content, reason", [
    (b"{not json", UNREADABLE),
    (b'{"format": 1, "snippets": [{"name": "\xff\xfe", "code": ""}]}', UNREADABLE),
    (b'{"format": 2, "snippets": []}', NEWER),
    (b'{"format": 1}', UNREADABLE),
    (b'{"format": 1, "snippets": {}}', UNREADABLE),
    (b'{"format": "1", "snippets": []}', UNREADABLE),
    (b'[]', UNREADABLE),
], ids=["not JSON", "invalid UTF-8", "format 2", "no list", "snippets not a list", "string format",
        "not an object"])
def test_unreadable_or_newer_file_is_read_only(tmp_path, content, reason):
    path = library_path(tmp_path)
    path.write_bytes(content)
    before = sha(path)
    loaded, messages = snippets.load(path)
    assert not loaded.writable and loaded.reason == reason and messages == (reason,)
    assert loaded.items == ()
    with pytest.raises(user_library.LibraryReadOnly, match=reason):
        snippets.update(lambda lib: snippets.upsert(lib, Snippet("A", "x", {})), path)
    assert sha(path) == before


def test_a_file_that_cannot_be_read_is_read_only(tmp_path, monkeypatch):
    path = library_path(tmp_path)
    path.write_bytes(b'{"format": 1, "snippets": []}')

    def denied(_path, **_kw):
        raise PermissionError("denied")
    monkeypatch.setattr(user_library, "read_bytes", denied)      # the one reader (M13)
    loaded, messages = snippets.load(path)
    assert not loaded.writable and loaded.reason == UNREADABLE and messages == (UNREADABLE,)


def test_concurrent_update_keeps_both(tmp_path):
    path = library_path(tmp_path)
    errors = []

    def save(snippet):
        def change(lib):
            time.sleep(0.05)
            return snippets.upsert(lib, snippet)
        try:
            snippets.update(change, path)
        except Exception as exc:                        # reported below, never lost in the thread
            errors.append(exc)
    threads = [threading.Thread(target=save, args=(Snippet(name, f"{name}()", {}),), daemon=True)
               for name in ("First", "Second")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert sorted(snippets.load(path)[0].names()) == ["First", "Second"]


def test_missing_file_is_empty_and_writable(tmp_path):
    path = library_path(tmp_path)
    assert snippets.load(path) == (Library(), ())
    assert snippets.signature(path) is None
    assert snippets.update(lambda lib: None, path) is None and not path.exists()
    written = snippets.update(lambda lib: snippets.upsert(lib, Snippet("A", "a()", {})), path)
    assert written.names() == ("A",) and snippets.load(path)[0] == written
    first = snippets.signature(path)
    stat = path.stat()
    assert first == (stat.st_mtime_ns, stat.st_size)
    snippets.update(lambda lib: snippets.upsert(lib, Snippet("B", "b()", {})), path)
    assert snippets.signature(path) != first


def test_default_path_is_the_user_library(tmp_path, monkeypatch):
    monkeypatch.setenv(user_library.ENV, str(tmp_path))
    assert snippets.path_of() == tmp_path / "snippets.json"


def test_import_loads_no_qt():
    code = f"import sys\nfor name in {QT_FREE!r}: __import__(name)\nprint('PySide6' in sys.modules)"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"

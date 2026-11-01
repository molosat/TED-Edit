"""The snippet library (Phase 8 X12, M12 Decision 7), Qt-free: named Python
snippets the console saves and Tools > Macros runs, in the user library's
``snippets.json``.

The file follows the user library's file rules (``user_library.LibraryFile``,
M13): versioned, an unreadable or newer file is never rewritten,
unknown keys and unreadable snippets are kept and written back, and every
write re-reads the file under its lock."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .user_library import LibraryFile, LibraryReadOnly, check_format

FORMAT = 1
FILE_NAME = "snippets.json"
MAX_NAME = 80
MAX_CODE = 1_000_000
SNIPPET_KEYS = ("name", "code")


def _key(name) -> str:
    """The one name comparison: stripped, ignoring case."""
    return str(name).strip().casefold()


@dataclass(frozen=True)
class Snippet:
    name: str
    code: str
    # Unknown keys of the stored snippet, written back as they were (not compared).
    extra: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Library:
    items: tuple[Snippet, ...] = ()
    extra: dict = field(default_factory=dict)   # unknown top-level keys
    kept: tuple[str, ...] = ()                  # unreadable snippets, JSON text, written back as they were
    writable: bool = True
    reason: str = ""

    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.items)

    def get(self, name) -> Snippet | None:
        folded = _key(name)
        return next((s for s in self.items if _key(s.name) == folded), None)


def _snippet(item) -> Snippet:
    if not isinstance(item, dict):
        raise ValueError("not a snippet")
    name, code = item.get("name"), item.get("code")
    if not isinstance(name, str) or not 0 < len(name.strip()) <= MAX_NAME:
        raise ValueError("name")
    if not isinstance(code, str) or len(code) > MAX_CODE:
        raise ValueError("code")
    return Snippet(name, code, {k: v for k, v in item.items() if k not in SNIPPET_KEYS})


def from_json(data) -> tuple[Library, tuple[str, ...]]:
    """A library from parsed JSON. Raises ValueError for a file-level fault."""
    check_format(data, FORMAT)          # first: a newer file reads as newer (M13 R1)
    if not isinstance(data.get("snippets"), list):
        raise ValueError("not a snippet library")
    items, kept, names = [], [], set()
    for item in data["snippets"]:
        try:
            snippet = _snippet(item)
            if _key(snippet.name) in names:
                raise ValueError("duplicate name")
        except ValueError:
            kept.append(json.dumps(item))
            continue
        names.add(_key(snippet.name))
        items.append(snippet)
    extra = {k: v for k, v in data.items() if k not in ("format", "snippets")}
    messages = (f"{len(kept)} unreadable snippets kept but not shown",) if kept else ()
    return Library(tuple(items), extra, tuple(kept)), messages


def to_json(library: Library) -> dict:
    def item(s):
        return {"name": s.name, "code": s.code, **s.extra}
    return {"format": FORMAT,
            "snippets": [item(s) for s in library.items] + [json.loads(k) for k in library.kept],
            **library.extra}


FILE = LibraryFile(FILE_NAME, "snippets", from_json, to_json, Library,
                   lambda reason: Library(writable=False, reason=reason))


def path_of(path=None) -> Path:
    return FILE.path(path)


def load(path=None) -> tuple[Library, tuple[str, ...]]:
    """The snippets at ``path`` (default: the user library's). A missing file
    is empty and writable; an unreadable or newer one is read-only."""
    return FILE.load(path)


def update(change, path=None) -> Library | None:
    """Apply ``change(library) -> library or None`` to the file as it is now
    and write the result, all under its lock (``LibraryFile.update``)."""
    return FILE.update(change, path)


def signature(path=None) -> tuple[int, int] | None:
    """(``st_mtime_ns``, ``st_size``) of the file, None when it is missing:
    a reader compares it with its last read to see another window's save."""
    return FILE.signature(path)


def upsert(library: Library, snippet: Snippet) -> Library:
    """``library`` with ``snippet`` added, or put in place of the one of its
    name (ignoring case): the stored snippet's unknown keys are kept when
    the new one has none, so a newer editor's fields survive a replace."""
    old = library.get(snippet.name)
    if old is None:
        return replace(library, items=library.items + (snippet,))
    merged = replace(snippet, extra=snippet.extra or old.extra)
    return replace(library, items=tuple(merged if s is old else s for s in library.items))


def removed(library: Library, name) -> Library:
    old = library.get(name)
    return replace(library, items=tuple(s for s in library.items if s is not old))

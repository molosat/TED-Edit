"""Type favourites (Phase 8 X8, M8 Decision 9), Qt-free: one list of type
names per map kind in the user library's ``favourites.json``, shared
across games and profiles (a name is the identity; a switch never edits
it).

The file follows the profile and prefab libraries' rules: versioned, an
unreadable or newer file is never rewritten, unknown keys and unreadable
items are kept, and every write re-reads the file under its lock so
another window's addition survives. Names are unique ignoring case."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from .user_library import LibraryFile, LibraryReadOnly, check_format

__all__ = ("FORMAT", "FILE_NAME", "KINDS", "Favourites", "LibraryReadOnly", "load", "save", "update",
           "pinned", "unpinned", "is_pinned", "names")

FORMAT = 1
FILE_NAME = "favourites.json"
KINDS = ("land", "space")


@dataclass(frozen=True)
class Favourites:
    land: tuple[str, ...] = ()
    space: tuple[str, ...] = ()
    extra: tuple[tuple[str, str], ...] = ()          # unknown top-level keys, JSON text
    kept: tuple[tuple[str, str], ...] = ()           # (kind, JSON text) of unreadable items, written back
    writable: bool = True
    reason: str = ""


def from_json(data) -> tuple[Favourites, tuple[str, ...]]:
    """Favourites from parsed JSON. Raises ValueError for a file-level fault."""
    check_format(data, FORMAT)          # first: a newer file reads as newer (M13 R1)
    if not all(isinstance(data.get(kind, []), list) for kind in KINDS):
        raise ValueError("not a favourites library")
    lists, kept = {}, []
    for kind in KINDS:
        found, seen = [], set()
        for item in data.get(kind, []):
            if not isinstance(item, str) or not item.strip() or item.casefold() in seen:
                kept.append((kind, json.dumps(item)))
                continue
            seen.add(item.casefold())
            found.append(item)
        lists[kind] = tuple(found)
    extra = tuple((k, json.dumps(v)) for k, v in data.items() if k not in ("format", *KINDS))
    messages = (f"{len(kept)} unreadable favourites kept but not shown",) if kept else ()
    return Favourites(lists["land"], lists["space"], extra, tuple(kept)), messages


def to_json(fav: Favourites) -> dict:
    data = {"format": FORMAT}
    for kind in KINDS:
        data[kind] = list(getattr(fav, kind)) + [json.loads(text) for k, text in fav.kept if k == kind]
    for key, value in fav.extra:
        data[key] = json.loads(value)
    return data


FILE = LibraryFile(FILE_NAME, "favourites", from_json, to_json, Favourites,
                   lambda reason: Favourites(writable=False, reason=reason))


def path_of(path=None) -> Path:
    return FILE.path(path)


def load(path=None) -> tuple[Favourites, tuple[str, ...]]:
    """The favourites at ``path`` (default: the user library's). A missing file
    is empty and writable; an unreadable or newer one is read-only."""
    return FILE.load(path)


def update(change, path=None) -> Favourites | None:
    """Apply ``change(library) -> library or None`` to the file as it is now
    and write the result, all under its lock (``LibraryFile.update``)."""
    return FILE.update(change, path)


def save(library: Favourites, path=None) -> None:
    """Write ``library`` under the file's lock; LibraryReadOnly when it, or
    the file on disk now, must not be rewritten (the file is untouched)."""
    FILE.save(library, path)


def _kind(kind):
    if kind not in KINDS:
        raise ValueError(f"no favourites for {kind!r} maps")
    return kind


def names(fav: Favourites, kind) -> tuple[str, ...]:
    return getattr(fav, _kind(kind))


def is_pinned(fav: Favourites, kind, name) -> bool:
    folded = str(name).casefold()
    return any(item.casefold() == folded for item in names(fav, kind))


def pinned(fav: Favourites, kind, name) -> Favourites:
    """``fav`` with ``name`` last in ``kind``'s list; ``fav`` itself when a
    name equal ignoring case is already there."""
    if is_pinned(fav, kind, name):
        return fav
    return replace(fav, **{kind: names(fav, kind) + (str(name),)})


def unpinned(fav: Favourites, kind, name) -> Favourites:
    """``fav`` without ``name`` (ignoring case); ``fav`` itself when absent.
    A case duplicate of it kept verbatim goes too, else it would be shown
    again on the next read."""
    if not is_pinned(fav, kind, name):
        return fav
    folded = str(name).casefold()

    def duplicate(item):
        value = json.loads(item[1])
        return item[0] == kind and isinstance(value, str) and value.casefold() == folded
    return replace(fav, **{kind: tuple(item for item in names(fav, kind) if item.casefold() != folded)},
                   kept=tuple(item for item in fav.kept if not duplicate(item)))

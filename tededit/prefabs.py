"""The prefab library (Phase 8 X5, P8-D5): named sets of objects saved by the
user, one JSON file under ``%APPDATA%/tededit``. Qt-free.

The file is versioned. A file this editor cannot read (bad JSON, not an
object, or a newer format) makes the library read-only and is never
rewritten; an item it cannot read is kept as its JSON text and written back
unchanged; unknown top-level keys are kept too.

Every write is one read, modify and replace under a lock on the file
(``prefabs.json.lock``), so two windows or two processes never interleave:
``update`` applies a change to the library as it is now; ``save`` refuses
(``LibraryChanged``) when the file no longer holds the library its caller
derived the new one from. Each writer stages its bytes in a file of its
own, then replaces the library atomically.

Positions are relative: x and y to the prefab's centroid; z to the ground
under each object on land, to the mean z on space."""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .placement_tools import facing_angle

FORMAT = 1
FILE_NAME = "prefabs.json"
ENV = "TEDEDIT_USER_LIBRARY"
THUMBNAIL = 128
KINDS = ("land", "space")


class LibraryReadOnly(Exception):
    """The library file could not be read; it is never rewritten."""


class LibraryChanged(Exception):
    """The library file changed since the caller read it (another window
    saved meanwhile); nothing was written."""


LOCK_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class PrefabObject:
    type_name: str
    x: float
    y: float
    z: float
    rotation: tuple[float, float, float]
    team_entry: bool | None = None
    fields: tuple[tuple[str, int | float], ...] = ()     # raw 0x4B0 values by kernel name
    marker_hint: str | None = None
    starting_object: int | None = None


@dataclass(frozen=True)
class Prefab:
    name: str
    kind: str
    objects: tuple[PrefabObject, ...]
    thumbnail: bytes | None = None
    builtin: bool = False

    @property
    def types(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(o.type_name for o in self.objects))


@dataclass(frozen=True)
class Library:
    prefabs: tuple[Prefab, ...] = ()
    extra: tuple[tuple[str, str], ...] = ()
    kept: tuple[str, ...] = ()
    writable: bool = True
    reason: str = ""


def library_dir() -> Path:
    override = os.environ.get(ENV)
    if override:
        return Path(override)
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "tededit"
    return Path.home() / ".tededit"


def _path(path) -> Path:
    return Path(path) if path is not None else library_dir() / FILE_NAME


# JSON.

def _object_json(o: PrefabObject) -> dict:
    return {"type": o.type_name, "x": o.x, "y": o.y, "z": o.z, "rotation": list(o.rotation),
            "team_entry": o.team_entry, "fields": dict(o.fields), "marker_hint": o.marker_hint,
            "starting_object": o.starting_object}


def _prefab_json(p: Prefab) -> dict:
    thumbnail = None if p.thumbnail is None else base64.b64encode(p.thumbnail).decode("ascii")
    return {"name": p.name, "kind": p.kind, "thumbnail": thumbnail,
            "objects": [_object_json(o) for o in p.objects]}


def to_json(library: Library) -> dict:
    data = {"format": FORMAT,
            "prefabs": [*(_prefab_json(p) for p in library.prefabs), *(json.loads(k) for k in library.kept)]}
    for key, text in library.extra:
        data[key] = json.loads(text)
    return data


_OBJECT_KEYS = frozenset(("type", "x", "y", "z", "rotation", "team_entry", "fields", "marker_hint",
                          "starting_object"))
_PREFAB_KEYS = frozenset(("name", "kind", "thumbnail", "objects"))


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(value)
    try:
        number = float(value)
    except OverflowError as error:   # an int too large for a float (a hand edit)
        raise ValueError(value) from error
    if not math.isfinite(number):
        raise ValueError(value)
    return number


# A carried raw value and a starting object are 32-bit in the map file.
_RAW_RANGE = range(-2 ** 31, 2 ** 32)


def _raw(value):
    """A carried 0x4B0 value as stored: an int, or a finite float (Health)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(value)
    if isinstance(value, int) and value not in _RAW_RANGE:
        raise ValueError(value)
    return value


def _integer(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in _RAW_RANGE:
        raise ValueError(value)
    return value


def _object_from_json(value) -> PrefabObject:
    if not isinstance(value, dict) or set(value) - _OBJECT_KEYS or "type" not in value:
        raise ValueError(value)
    name = value["type"]
    rotation = value.get("rotation", [0.0, 0.0, 0.0])
    fields = value.get("fields", {})
    team = value.get("team_entry")
    hint = value.get("marker_hint")
    start = value.get("starting_object")
    if (not isinstance(name, str) or not name or not isinstance(rotation, list) or len(rotation) != 3
            or not isinstance(fields, dict) or team not in (None, True, False)
            or not (hint is None or isinstance(hint, str))):
        raise ValueError(value)
    return PrefabObject(name, _number(value.get("x")), _number(value.get("y")), _number(value.get("z", 0.0)),
                        tuple(_number(r) for r in rotation), team,
                        tuple((str(k), _raw(v)) for k, v in fields.items()), hint,
                        None if start is None else _integer(start))


def _prefab_from_json(value) -> Prefab:
    if not isinstance(value, dict) or set(value) - _PREFAB_KEYS:
        raise ValueError(value)
    name, kind, objects = value.get("name"), value.get("kind"), value.get("objects")
    thumbnail = value.get("thumbnail")
    if (not isinstance(name, str) or not name.strip() or kind not in KINDS or not isinstance(objects, list)
            or not objects or not (thumbnail is None or isinstance(thumbnail, str))):
        raise ValueError(value)
    try:
        image = None if thumbnail is None else base64.b64decode(thumbnail, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(value) from error
    return Prefab(name, kind, tuple(_object_from_json(o) for o in objects), image)


def from_json(data) -> tuple[Library, tuple[str, ...]]:
    """A library from parsed JSON. Raises ValueError for a file-level fault
    (the caller makes the library read-only)."""
    if not isinstance(data, dict) or not isinstance(data.get("prefabs", []), list):
        raise ValueError("not a library")
    version = data.get("format")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("format")
    if version > FORMAT:
        raise _Newer()
    prefabs, kept, names = [], [], set()
    for item in data.get("prefabs", []):
        try:
            prefab = _prefab_from_json(item)
            if prefab.name in names:
                raise ValueError("duplicate name")
        except ValueError:
            kept.append(json.dumps(item))
            continue
        names.add(prefab.name)
        prefabs.append(prefab)
    extra = tuple((k, json.dumps(v)) for k, v in data.items() if k not in ("format", "prefabs"))
    messages = (f"{len(kept)} unreadable prefabs kept but not shown",) if kept else ()
    return Library(tuple(prefabs), extra, tuple(kept)), messages


class _Newer(ValueError):
    pass


def _read(path: Path, *, attempts=25) -> bytes:
    """The file's bytes. A writer replacing it can deny a read for a moment
    on Windows (PermissionError while os.replace runs): retried briefly,
    so a healthy library never reads as unreadable."""
    for attempt in range(attempts):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.02)


def load(path=None) -> tuple[Library, tuple[str, ...]]:
    """The library at ``path`` (default: the user's). A missing file is an
    empty writable library; an unreadable or newer one is read-only."""
    path = _path(path)
    try:
        raw = _read(path)
    except FileNotFoundError:
        return Library(), ()
    except OSError:
        reason = f"{path.name} could not be read; fix or move it to save prefabs"
        return Library(writable=False, reason=reason), (reason,)
    try:
        return from_json(json.loads(raw.decode("utf-8")))
    except _Newer:
        reason = f"{path.name} was written by a newer TED-Edit"
    except (ValueError, UnicodeDecodeError):
        reason = f"{path.name} could not be read; fix or move it to save prefabs"
    return Library(writable=False, reason=reason), (reason,)


@contextmanager
def _locked(path: Path):
    """Hold the library's lock file (``<name>.lock``) for one read, modify
    and replace: an OS byte-range lock, released when the handle closes,
    so a process that dies leaves no stale lock. Raises OSError after
    LOCK_TIMEOUT_S."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a+b") as handle:
        deadline = time.monotonic() + LOCK_TIMEOUT_S
        while True:
            try:
                _lock(handle)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise OSError(f"{path.name} is being saved by another TED-Edit; try again") from None
                time.sleep(0.02)
        try:
            yield
        finally:
            _unlock(handle)


if os.name == "nt":
    import msvcrt

    def _lock(handle):
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(handle):
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(handle):
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle):
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _replace(path: Path, library: Library):
    """Stage in a file of this writer's own, flush, fsync, replace."""
    raw = (json.dumps(to_json(library), indent=1) + "\n").encode("utf-8")
    part = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
    try:
        with open(part, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _writable(path):
    current, _ = load(path)
    if not current.writable:
        raise LibraryReadOnly(current.reason)
    return current


def save(library: Library, path=None, *, base: Library | None = None) -> None:
    """Write ``library`` under the file's lock. Raises LibraryReadOnly when
    ``library`` or ``base`` (the library this one was derived from) is
    read-only, or when the file on disk now is one this editor must not
    rewrite; LibraryChanged when ``base`` is given and the file no longer
    holds it. The file is then untouched."""
    path = _path(path)
    for checked in (library, base):
        if checked is not None and not checked.writable:
            raise LibraryReadOnly(checked.reason)
    with _locked(path):
        current = _writable(path)
        if base is not None and to_json(current) != to_json(base):
            raise LibraryChanged(f"{path.name} changed since it was read (another window saved); "
                                 "nothing was written")
        _replace(path, library)


def update(change, path=None) -> Library | None:
    """Apply ``change(library) -> library or None`` to the library as the
    file holds it now and write the result, all under the file's lock.
    Returns the library written, or None when ``change`` declined. Raises
    LibraryReadOnly when the file must not be rewritten."""
    path = _path(path)
    with _locked(path):
        current = _writable(path)
        updated = change(current)
        if updated is None:
            return None
        if not updated.writable:
            raise LibraryReadOnly(updated.reason)
        _replace(path, updated)
        return updated


def with_prefab(library: Library, prefab: Prefab) -> Library:
    """``library`` with ``prefab`` added, or replacing the one of its name."""
    kept = [p for p in library.prefabs if p.name != prefab.name]
    at = next((n for n, p in enumerate(library.prefabs) if p.name == prefab.name), len(kept))
    kept.insert(at, prefab)
    return replace(library, prefabs=tuple(kept))


def without_prefab(library: Library, name: str) -> Library:
    return replace(library, prefabs=tuple(p for p in library.prefabs if p.name != name))


def renamed(library: Library, old: str, new: str) -> Library:
    return replace(library, prefabs=tuple(replace(p, name=new) if p.name == old else p
                                          for p in library.prefabs))


# Capture and layout.

def capture(name: str, kind: str, rows) -> Prefab:
    """A prefab from ``rows`` of ``(type_name, (x, y, z), rotation, ground_z
    | None, team_entry, fields, marker_hint, starting_object)``: x and y
    relative to their mean; z minus the ground on land, minus the mean z
    on space."""
    rows = list(rows)
    if not rows:
        raise ValueError("no objects")
    cx = sum(r[1][0] for r in rows) / len(rows)
    cy = sum(r[1][1] for r in rows) / len(rows)
    cz = sum(r[1][2] for r in rows) / len(rows)
    objects = []
    for type_name, (x, y, z), rotation, ground, team, fields, hint, start in rows:
        dz = z - ground if kind == "land" and ground is not None else z - cz
        objects.append(PrefabObject(type_name, float(x - cx), float(y - cy), float(dz),
                                    tuple(float(r) for r in rotation), team, tuple(fields), hint, start))
    return Prefab(name, kind, tuple(objects))


def layout(prefab: Prefab, centre, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """``(xy (n, 2), headings (n,))``: the relative positions turned
    counter-clockwise by ``angle`` degrees about ``centre``; each heading
    ``(h + angle) % 360`` (the convention of ``facing_angle`` and Rotate)."""
    rel = np.array([(o.x, o.y) for o in prefab.objects], dtype=np.float64).reshape(-1, 2)
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    xy = np.empty_like(rel)
    xy[:, 0] = rel[:, 0] * c - rel[:, 1] * s + centre[0]
    xy[:, 1] = rel[:, 0] * s + rel[:, 1] * c + centre[1]
    headings = np.array([(o.rotation[2] + angle) % 360.0 for o in prefab.objects], dtype=np.float64)
    return xy, headings


# The starter prefabs: land, no owners or fields. Their types are checked
# against the shipped XML by a native test.

def _starter(name, points):
    cx = sum(p[1] for p in points) / len(points)
    cy = sum(p[2] for p in points) / len(points)
    objects = []
    for type_name, x, y, facing in points:
        rx, ry = x - cx, y - cy
        heading = facing_angle((0.0, 0.0), (rx, ry)) if facing else 0.0
        objects.append(PrefabObject(type_name, rx, ry, 0.0, (0.0, 0.0, heading)))
    return Prefab(name, "land", tuple(objects), builtin=True)


def _starters():
    pad, point = "Skirmish_Build_Pad", "Reinforcement_Point"
    grid = [(pad, (i - 1) * 160.0, j * 160.0, False) for j in range(2) for i in range(3)]
    base = _starter("Base layout", [*grid, (point, 0.0, 80.0 - 240.0, False)])
    ring = _starter("Build-pad ring", [(pad, 240.0 * math.cos(n * math.pi / 4), 240.0 * math.sin(n * math.pi / 4),
                                       True) for n in range(8)])
    cluster = _starter("Reinforcement cluster", [(point, 80.0 * math.cos(math.pi / 2 + n * 2 * math.pi / 3),
                                                  80.0 * math.sin(math.pi / 2 + n * 2 * math.pi / 3), False)
                                                 for n in range(3)])
    return base, ring, cluster


STARTERS: tuple[Prefab, ...] = _starters()

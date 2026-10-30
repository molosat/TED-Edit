"""Named brush presets per family (Phase 8 X8, P8-D5), Qt-free: the shape,
size, strength, falloff and the filters that mean the same on every map,
kept in the user library's ``brush_presets.json``.

The file follows profiles.py's rules: versioned, an unreadable or newer file
is never rewritten, unknown keys and unreadable items are kept and written
back, and every write re-reads the file under its lock so another window's
addition survives. Slot and zone filters are left out: their numbers mean
different things on another map."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .user_library import LibraryReadOnly, atomic_write_text, library_dir, locked, read_bytes

FORMAT = 1
FILE_NAME = "brush_presets.json"
FAMILIES = ("height", "texture", "passability")
MASK_KEYS = ("mask_height_min", "mask_height_max", "mask_slope_min", "mask_slope_max", "mask_codes", "mask_invert")
PRESET_KEYS = {
    "height": ("shape", "radius", "strength", "falloff", *MASK_KEYS),
    "texture": ("shape", "radius", "strength", "falloff", *MASK_KEYS),
    "passability": ("shape", "radius", *MASK_KEYS),     # Paint passability has no strength or falloff
}
KNOWN = ("name", "family", "values")


@dataclass(frozen=True)
class Preset:
    name: str
    family: str
    values: tuple[tuple[str, str], ...]        # (key, JSON text), known and unknown keys in file order
    # Unknown keys of the item, JSON text, written back as they were (not compared).
    extra: tuple = field(default=(), compare=False)


@dataclass(frozen=True)
class Presets:
    items: tuple[Preset, ...] = ()
    extra: tuple[tuple[str, str], ...] = ()     # unknown top-level keys, JSON text
    kept: tuple[str, ...] = ()                  # unreadable items, JSON text, written back as they were
    writable: bool = True
    reason: str = ""

    def names(self, family) -> tuple[str, ...]:
        return tuple(p.name for p in self.items if p.family == family)

    def get(self, family, name) -> Preset | None:
        folded = str(name).casefold()
        return next((p for p in self.items if p.family == family and p.name.casefold() == folded), None)


def path_of(path=None) -> Path:
    return Path(path) if path is not None else library_dir() / FILE_NAME


class _Newer(ValueError):
    pass


def _preset(item) -> Preset:
    if not isinstance(item, dict):
        raise ValueError("not a preset")
    name, family, values = item.get("name"), item.get("family"), item.get("values")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("no name")
    if family not in FAMILIES:
        raise ValueError("unknown family")
    if not isinstance(values, dict):
        raise ValueError("no values")
    return Preset(name, family, tuple((k, json.dumps(v)) for k, v in values.items()),
                  tuple((k, json.dumps(v)) for k, v in item.items() if k not in KNOWN))


def from_json(data) -> tuple[Presets, tuple[str, ...]]:
    """Presets from parsed JSON. Raises ValueError for a file-level fault."""
    if not isinstance(data, dict) or not isinstance(data.get("presets", []), list):
        raise ValueError("not a preset library")
    version = data.get("format")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("format")
    if version > FORMAT:
        raise _Newer()
    items, kept, names = [], [], set()
    for item in data.get("presets", []):
        try:
            preset = _preset(item)
            key = (preset.family, preset.name.casefold())
            if key in names:
                raise ValueError("duplicate name")
        except ValueError:
            kept.append(json.dumps(item))
            continue
        names.add(key)
        items.append(preset)
    extra = tuple((k, json.dumps(v)) for k, v in data.items() if k not in ("format", "presets"))
    messages = (f"{len(kept)} unreadable presets kept but not shown",) if kept else ()
    return Presets(tuple(items), extra, tuple(kept)), messages


def to_json(presets: Presets) -> dict:
    def item(p):
        out = {"name": p.name, "family": p.family, "values": {k: json.loads(v) for k, v in p.values}}
        for key, value in p.extra:
            out[key] = json.loads(value)
        return out
    data = {"format": FORMAT,
            "presets": [item(p) for p in presets.items] + [json.loads(k) for k in presets.kept]}
    for key, value in presets.extra:
        data[key] = json.loads(value)
    return data


def load(path=None) -> tuple[Presets, tuple[str, ...]]:
    """The presets at ``path`` (default: the user library's). A missing file
    is empty and writable; an unreadable or newer one is read-only."""
    path = path_of(path)
    try:
        raw = read_bytes(path)
    except FileNotFoundError:
        return Presets(), ()
    except OSError:
        reason = f"{path.name} could not be read; fix or move it to save brush presets"
        return Presets(writable=False, reason=reason), (reason,)
    try:
        return from_json(json.loads(raw.decode("utf-8")))
    except _Newer:
        reason = f"{path.name} was written by a newer TED-Edit"
    except (ValueError, UnicodeDecodeError):
        reason = f"{path.name} could not be read; fix or move it to save brush presets"
    return Presets(writable=False, reason=reason), (reason,)


def _write(path: Path, presets: Presets):
    atomic_write_text(path, json.dumps(to_json(presets), indent=1) + "\n")


def save(presets: Presets, path=None) -> None:
    """Write ``presets`` under the file's lock; LibraryReadOnly when it, or
    the file on disk now, must not be rewritten (the file is untouched)."""
    path = path_of(path)
    if not presets.writable:
        raise LibraryReadOnly(presets.reason)
    with locked(path):
        current, _ = load(path)
        if not current.writable:
            raise LibraryReadOnly(current.reason)
        _write(path, presets)


def update(change, path=None) -> Presets | None:
    """Apply ``change(presets) -> presets or None`` to the file as it is now
    and write the result, all under its lock. None when ``change`` declined;
    LibraryReadOnly when the file must not be rewritten."""
    path = path_of(path)
    with locked(path):
        current, _ = load(path)
        if not current.writable:
            raise LibraryReadOnly(current.reason)
        updated = change(current)
        if updated is None:
            return None
        _write(path, updated)
        return updated


def _stored(key, value):
    if key == "mask_codes":
        return sorted(int(v) for v in value)
    return value


def capture(family, name, values: dict) -> Preset:
    """A preset of ``family``'s PRESET_KEYS present in ``values``, in that order."""
    return Preset(name, family, tuple((key, json.dumps(_stored(key, values[key])))
                                      for key in PRESET_KEYS[family] if key in values))


def decode(preset: Preset) -> dict:
    """The preset's known values (``mask_codes`` back to a frozenset);
    keys of a newer build are left out (``unknown_keys``)."""
    known = PRESET_KEYS[preset.family]
    out = {}
    for key, text in preset.values:
        if key not in known:
            continue
        value = json.loads(text)
        out[key] = frozenset(value) if key == "mask_codes" and isinstance(value, list) else value
    return out


def unknown_keys(preset: Preset) -> tuple[str, ...]:
    known = PRESET_KEYS[preset.family]
    return tuple(key for key, _ in preset.values if key not in known)


def upsert(presets: Presets, preset: Preset) -> Presets:
    """``presets`` with ``preset`` added, or merged into the one of its
    family and name (ignoring case) in place: the known values are
    ``preset``'s, and the stored record's unknown value keys (after them)
    and item keys are kept, so a newer editor's fields survive a replace."""
    old = presets.get(preset.family, preset.name)
    if old is None:
        return replace(presets, items=presets.items + (preset,))
    known = PRESET_KEYS[preset.family]
    unknown = tuple((key, text) for key, text in old.values if key not in known)
    merged = replace(preset, values=preset.values + unknown, extra=preset.extra or old.extra)
    return replace(presets, items=tuple(merged if p is old else p for p in presets.items))


def removed(presets: Presets, family, name) -> Presets:
    old = presets.get(family, name)
    return replace(presets, items=tuple(p for p in presets.items if p is not old))

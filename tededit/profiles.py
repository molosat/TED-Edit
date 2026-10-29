"""Target-mod profiles (Phase 8 X6, P8-D5), Qt-free: named sets of the mod
folder, the game folder and the test slot, kept in the user library's
``profiles.json`` beside M5's ``prefabs.json``.

The live values stay in QSettings, which every existing reader uses; a
profile switch writes them. "Default" is built in memory from the current
settings until the user saves a profile change. The file follows the prefab
library's rules: versioned, an unreadable or newer file is never rewritten,
unknown keys and unreadable items are kept, and every write re-reads the
file under its lock so another window's addition survives."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .user_library import LibraryReadOnly, atomic_write_text, library_dir, locked, read_bytes

FORMAT = 1
FILE_NAME = "profiles.json"
DEFAULT = "Default"
DEFAULT_REASON = "The Default profile cannot be deleted"


@dataclass(frozen=True)
class Profile:
    name: str
    mod_folder: str = ""
    game_folder: str = ""
    test_slot: str = ""
    # Unknown keys of the item, JSON text, written back as they were (not compared).
    extra: tuple = field(default=(), compare=False)


KNOWN = ("name", "mod_folder", "game_folder", "test_slot")


@dataclass(frozen=True)
class Profiles:
    items: tuple[Profile, ...] = ()
    extra: tuple[tuple[str, str], ...] = ()     # unknown top-level keys, JSON text
    kept: tuple[str, ...] = ()                  # unreadable items, JSON text, written back as they were
    writable: bool = True
    reason: str = ""

    def names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.items)

    def get(self, name) -> Profile | None:
        return next((p for p in self.items if p.name == name), None)


def path_of(path=None) -> Path:
    return Path(path) if path is not None else library_dir() / FILE_NAME


class _Newer(ValueError):
    pass


def _text(value) -> str:
    if not isinstance(value, str):
        raise ValueError("not text")
    return value


def _profile(item) -> Profile:
    if not isinstance(item, dict):
        raise ValueError("not a profile")
    name = _text(item.get("name"))
    if not name.strip():
        raise ValueError("no name")
    return Profile(name, _text(item.get("mod_folder", "")), _text(item.get("game_folder", "")),
                   _text(item.get("test_slot", "")),
                   tuple((k, json.dumps(v)) for k, v in item.items() if k not in KNOWN))


def from_json(data) -> tuple[Profiles, tuple[str, ...]]:
    """Profiles from parsed JSON. Raises ValueError for a file-level fault."""
    if not isinstance(data, dict) or not isinstance(data.get("profiles", []), list):
        raise ValueError("not a profile library")
    version = data.get("format")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("format")
    if version > FORMAT:
        raise _Newer()
    items, kept, names = [], [], set()
    for item in data.get("profiles", []):
        try:
            profile = _profile(item)
            if profile.name in names:
                raise ValueError("duplicate name")
        except ValueError:
            kept.append(json.dumps(item))
            continue
        names.add(profile.name)
        items.append(profile)
    extra = tuple((k, json.dumps(v)) for k, v in data.items() if k not in ("format", "profiles"))
    messages = (f"{len(kept)} unreadable profiles kept but not shown",) if kept else ()
    return Profiles(tuple(items), extra, tuple(kept)), messages


def to_json(profiles: Profiles) -> dict:
    def item(p):
        out = {"name": p.name, "mod_folder": p.mod_folder, "game_folder": p.game_folder, "test_slot": p.test_slot}
        for key, value in p.extra:
            out[key] = json.loads(value)
        return out
    data = {"format": FORMAT,
            "profiles": [item(p) for p in profiles.items] + [json.loads(k) for k in profiles.kept]}
    for key, value in profiles.extra:
        data[key] = json.loads(value)
    return data


def load(path=None) -> tuple[Profiles, tuple[str, ...]]:
    """The profiles at ``path`` (default: the user library's). A missing
    file is empty and writable; an unreadable or newer one is read-only."""
    path = path_of(path)
    try:
        raw = read_bytes(path)
    except FileNotFoundError:
        return Profiles(), ()
    except OSError:
        reason = f"{path.name} could not be read; fix or move it to save profiles"
        return Profiles(writable=False, reason=reason), (reason,)
    try:
        return from_json(json.loads(raw.decode("utf-8")))
    except _Newer:
        reason = f"{path.name} was written by a newer TED-Edit"
    except (ValueError, UnicodeDecodeError):
        reason = f"{path.name} could not be read; fix or move it to save profiles"
    return Profiles(writable=False, reason=reason), (reason,)


def _write(path: Path, profiles: Profiles):
    atomic_write_text(path, json.dumps(to_json(profiles), indent=1) + "\n")


def save(profiles: Profiles, path=None) -> None:
    """Write ``profiles`` under the file's lock; LibraryReadOnly when it, or
    the file on disk now, must not be rewritten (the file is untouched)."""
    path = path_of(path)
    if not profiles.writable:
        raise LibraryReadOnly(profiles.reason)
    with locked(path):
        current, _ = load(path)
        if not current.writable:
            raise LibraryReadOnly(current.reason)
        _write(path, profiles)


def update(change, path=None) -> Profiles | None:
    """Apply ``change(profiles) -> profiles or None`` to the file as it is
    now and write the result, all under its lock. None when ``change``
    declined; LibraryReadOnly when the file must not be rewritten."""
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


def with_default(profiles: Profiles, current: Profile) -> Profiles:
    """``profiles`` with ``current`` (named Default) first when no stored
    profile is named Default, in memory only."""
    if profiles.get(DEFAULT) is not None:
        return profiles
    return replace(profiles, items=(replace(current, name=DEFAULT),) + profiles.items)


def problems(profile: Profile) -> str:
    """"" when every non-empty folder of ``profile`` is a directory, else why not."""
    for label, folder in (("Game", profile.game_folder), ("Mod", profile.mod_folder)):
        if folder and not Path(folder).is_dir():
            return f"{label} folder {folder} does not exist"
    return ""


def upsert(profiles: Profiles, profile: Profile) -> Profiles:
    """``profiles`` with ``profile`` added, or replacing the one of its name
    in place (keeping that one's unknown keys)."""
    old = profiles.get(profile.name)
    if old is None:
        return replace(profiles, items=profiles.items + (profile,))
    if not profile.extra:
        profile = replace(profile, extra=old.extra)
    return replace(profiles, items=tuple(profile if p.name == profile.name else p for p in profiles.items))


def renamed(profiles: Profiles, old: str, new: str) -> Profiles:
    if old == DEFAULT:
        raise ValueError("The Default profile cannot be renamed")
    if not new.strip() or (new != old and profiles.get(new) is not None):
        raise ValueError(f"A profile named {new} already exists" if new.strip() else "A profile needs a name")
    return replace(profiles, items=tuple(replace(p, name=new) if p.name == old else p for p in profiles.items))


def removed(profiles: Profiles, name: str) -> Profiles:
    if name == DEFAULT:
        raise ValueError(DEFAULT_REASON)
    return replace(profiles, items=tuple(p for p in profiles.items if p.name != name))

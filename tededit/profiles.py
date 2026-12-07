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
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import kernel
from .object_categories import CHIPS, RAW_TYPE_CRC
from .user_library import LibraryFile, LibraryReadOnly, check_format

FORMAT = 1
FILE_NAME = "profiles.json"
DEFAULT = "Default"
DEFAULT_REASON = "The Default profile cannot be deleted"
CATEGORY_OVERRIDES_KEY = "category_overrides"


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

    def categories_for_mod(self, mod: str | Path | None) -> dict[str, str]:
        saved = dict(self.extra).get(CATEGORY_OVERRIDES_KEY)
        if saved is None:
            return {}
        by_mod = json.loads(saved)
        overrides = by_mod.get(_mod_key(mod)) if isinstance(by_mod, dict) else None
        if not isinstance(overrides, dict):
            return {}
        return {name.upper(): category for name, category in overrides.items() if category in CHIPS}


def _mod_key(mod: str | Path | None) -> str:
    return os.path.normcase(str(Path(mod).resolve())) if mod else ""


def with_category_override(library: Profiles, mod: str | Path | None,
                           name: str, category: str | None) -> Profiles:
    if category is not None and category not in CHIPS:
        raise ValueError(f"Unknown category {category}")
    extra = dict(library.extra)
    # The library's additive key is shared by all named profiles of the same
    # mod, including a mod picked directly in Settings before it has a profile.
    by_mod = json.loads(extra.get(CATEGORY_OVERRIDES_KEY, "{}"))
    if not isinstance(by_mod, dict):
        raise ValueError("The profile library's category overrides are unreadable")
    key = _mod_key(mod)
    overrides = by_mod.get(key, {})
    if not isinstance(overrides, dict):
        raise ValueError("This mod's category overrides are unreadable")
    name = name.upper()
    if not RAW_TYPE_CRC.fullmatch(name) and any(RAW_TYPE_CRC.fullmatch(saved) for saved in overrides):
        # A named edit replaces a CRC-only override made before the type was named.
        crc = kernel.import_kernel_module("crc").eaw_crc32(name)
        overrides.pop(f"0X{crc:08X}", None)
    if category is None:
        overrides.pop(name, None)
    else:
        overrides[name] = category
    if overrides:
        by_mod[key] = overrides
    else:
        by_mod.pop(key, None)
    if by_mod:
        extra[CATEGORY_OVERRIDES_KEY] = json.dumps(by_mod, sort_keys=True)
    else:
        extra.pop(CATEGORY_OVERRIDES_KEY, None)
    return replace(library, extra=tuple(extra.items()))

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
    check_format(data, FORMAT)          # first: a newer file reads as newer (M13 R1)
    if not isinstance(data.get("profiles", []), list):
        raise ValueError("not a profile library")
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


FILE = LibraryFile(FILE_NAME, "profiles", from_json, to_json, Profiles,
                   lambda reason: Profiles(writable=False, reason=reason))


def path_of(path=None) -> Path:
    return FILE.path(path)


def load(path=None) -> tuple[Profiles, tuple[str, ...]]:
    """The profiles at ``path`` (default: the user library's). A missing file
    is empty and writable; an unreadable or newer one is read-only."""
    return FILE.load(path)


def update(change, path=None) -> Profiles | None:
    """Apply ``change(library) -> library or None`` to the file as it is now
    and write the result, all under its lock (``LibraryFile.update``)."""
    return FILE.update(change, path)


def save(library: Profiles, path=None) -> None:
    """Write ``library`` under the file's lock; LibraryReadOnly when it, or
    the file on disk now, must not be rewritten (the file is untouched)."""
    FILE.save(library, path)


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

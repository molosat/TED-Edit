"""Auto-paint rules and rule sets (Phase 8 X10, M10 Decisions 3 and 6), Qt-free.

A rule names a texture and the vertices it paints: a height range (world
units), a slope range (degrees), and a mask of passability codes and
current textures (by name, so a rule set works on any map) with Invert.
Rules run in order on the original planes and a later rule paints over an
earlier one. ``match`` is the one rule match: it judges through
``scatter.judge``, the criterion tests the scatter and the brush masks
share. A blend width dithers the rule's edge with a seeded probability
that falls linearly across the band (``claims``).

Rule sets live in the user library's ``paint_rules.json``, with
brush_presets.py's file rules: versioned, an unreadable or newer file is
never rewritten, unknown keys and unreadable sets are kept and written
back, and every write re-reads the file under its lock."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import openness, scatter, seeded
from .user_library import LibraryReadOnly, atomic_write_text, library_dir, locked, read_bytes

MAX_BLEND = 400.0
MAX_SLOPE = 90.0
KNOWN_CODES = frozenset(code for code, _ in scatter.CODE_NAMES)
MAX_SEED = 2**31 - 1


@dataclass(frozen=True)
class PaintRule:
    texture: str
    height_min: float | None = None
    height_max: float | None = None
    slope_min: float | None = None
    slope_max: float | None = None
    codes: frozenset | None = None
    on_textures: tuple[str, ...] | None = None
    invert: bool = False
    blend: float = 0.0
    # Unknown keys of the stored rule, JSON text, written back as they were (not compared).
    extra: tuple = field(default=(), compare=False)


class RuleRefusal(ValueError):
    """A rule the map cannot paint: its texture has no slot, or the slot is locked."""


_RANGES = (("height_min", "Height min"), ("height_max", "Height max"),
           ("slope_min", "Slope min"), ("slope_max", "Slope max"))


def rule_refusal(rule: PaintRule) -> str:
    """Why ``rule`` cannot run ("" when it can); the message names the field."""
    if not rule.texture or not rule.texture.strip():
        return "Texture must not be empty"
    for key, label in (*_RANGES, ("blend", "Blend")):
        value = getattr(rule, key)
        if value is not None and not math.isfinite(value):
            return f"{label} must be a finite number"
    for low, high in ((0, 1), (2, 3)):
        (lo_key, lo_label), (hi_key, hi_label) = _RANGES[low], _RANGES[high]
        lo, hi = getattr(rule, lo_key), getattr(rule, hi_key)
        if lo is not None and hi is not None and lo > hi:
            return f"{lo_label} is above {hi_label}"
    for key, label in _RANGES[2:]:
        value = getattr(rule, key)
        if value is not None and not 0.0 <= value <= MAX_SLOPE:
            return f"{label} must be between 0 and 90 degrees"
    if rule.slope_max == 0.0:
        return "Slope max must be above 0; leave it empty for no maximum"
    if not 0.0 <= rule.blend <= MAX_BLEND:
        return "Blend must be between 0 and 400 world units"
    unknown = sorted(set(rule.codes or ()) - KNOWN_CODES)
    if unknown:
        return f"Passability codes: 0x{unknown[0]:x} is not a known code"
    return ""


def slot_names(layer_names) -> dict[str, int]:
    """Each casefolded slot name to its lowest slot; unnamed slots are left out."""
    out = {}
    for slot, name in enumerate(layer_names):
        if name:
            out.setdefault(str(name).casefold(), slot)
    return out


def resolve(rules, layer_names, locked_slots) -> tuple[int, ...]:
    """Each rule's slot by its texture name (ignoring case; the lowest slot
    when a name repeats). Raises RuleRefusal for a texture with no slot or
    a locked slot; rules are numbered from 1."""
    slot_of = slot_names(layer_names)
    slots = []
    for number, rule in enumerate(rules, 1):
        slot = slot_of.get(rule.texture.casefold())
        if slot is None:
            raise RuleRefusal(f"Rule {number}: the texture {rule.texture} has no slot on this map "
                              "(give it a slot in Layer materials first)")
        if slot in locked_slots:
            raise RuleRefusal(f"Rule {number}: slot {slot} ({layer_names[slot]}) is locked")
        slots.append(slot)
    return tuple(slots)


def _has_mask(rule) -> bool:
    return rule.codes is not None or rule.on_textures is not None


def match(rule, height, slope, codes, slots, slot_of) -> np.ndarray:
    """bool per vertex: where ``rule`` applies, judged on the given planes
    (world heights, slope degrees, passability codes or None, slot indexes)
    through ``scatter.judge``. A slope maximum of 90 or None is off; a mask
    texture not on the map matches nothing; Invert alone is no mask."""
    ranges = scatter.Filters(max_slope=0.0 if rule.slope_max is None or rule.slope_max >= MAX_SLOPE
                             else float(rule.slope_max),
                             slope_min=rule.slope_min or 0.0, height_min=rule.height_min,
                             height_max=rule.height_max, codes=None, slots=None, zones=None,
                             skip_occupied=False)
    result = np.array(np.broadcast_to(scatter.judge(ranges, height=height, slope=slope), np.shape(height)),
                      dtype=bool)
    if not _has_mask(rule):
        return result
    if rule.codes is not None and codes is None:
        return np.zeros_like(result)                    # no passability to judge: an unknown never matches
    on_slots = None if rule.on_textures is None else frozenset(
        slot_of[name.casefold()] for name in rule.on_textures if name.casefold() in slot_of)
    mask = scatter.Filters(codes=None if rule.codes is None else frozenset(rule.codes), slots=on_slots,
                           zones=None, skip_occupied=False)
    inside = scatter.judge(mask, codes=None if rule.codes is None else codes,
                           slots=None if rule.on_textures is None else slots)
    if rule.invert:
        inside = ~inside
    return result & inside


def claims(hard, blend, rng) -> np.ndarray:
    """The vertices a rule takes: ``hard`` when ``blend`` is 0, else each
    vertex with the probability ``0.5 + (inside - outside) / blend`` (clipped
    to 0-1), from its chamfer distances to the rule's edge. The draw covers
    the whole grid, so a seed gives the same claims in any scope."""
    hard = np.asarray(hard, dtype=bool)
    if not blend:
        return hard.copy()
    inside = openness.chamfer(~hard).astype(np.float64)
    outside = openness.chamfer(hard).astype(np.float64)
    p = np.clip(0.5 + (inside - outside) / float(blend), 0.0, 1.0)
    return rng.random(hard.shape) < p


def plan(height, slope, codes, layers, rules, slots, slot_of, locked_slots, seed, editable, progress):
    """The new layer plane and each rule's final vertex count. ``slots`` is
    ``resolve``'s result. Every rule is judged on the original planes and a
    later one paints over an earlier one; vertices outside ``editable`` or
    holding a locked slot keep theirs. ``progress.step()`` runs at the start
    of each rule, so a cancelled job raises before any rule."""
    layers = np.asarray(layers)
    new = layers.copy()
    owner = np.full(layers.shape, -1, dtype=np.int64)
    locked_now = np.isin(layers, np.fromiter(locked_slots, dtype=np.int64, count=len(locked_slots)))
    open_ = np.asarray(editable, dtype=bool) & ~locked_now
    for i, rule in enumerate(rules):
        progress.step()
        hard = match(rule, height, slope, codes, layers, slot_of)
        take = claims(hard, rule.blend, seeded.rng_for_stream(seed, 0, f"autopaint:{i}")) & open_
        new[take] = slots[i]
        owner[take] = i
    return new, tuple(int(np.count_nonzero(owner == i)) for i in range(len(rules)))


# --- Rule sets in the user library -------------------------------------------

FORMAT = 1
FILE_NAME = "paint_rules.json"
RULE_KEYS = ("texture", "height_min", "height_max", "slope_min", "slope_max", "codes", "on_textures",
             "invert", "blend")
SET_KEYS = ("name", "seed", "rules")


@dataclass(frozen=True)
class RuleSet:
    name: str
    rules: tuple[PaintRule, ...]
    seed: int
    # Unknown keys of the item, JSON text, written back as they were (not compared).
    extra: tuple = field(default=(), compare=False)


@dataclass(frozen=True)
class Library:
    items: tuple[RuleSet, ...] = ()
    extra: tuple[tuple[str, str], ...] = ()     # unknown top-level keys, JSON text
    kept: tuple[str, ...] = ()                  # unreadable rule sets, JSON text, written back as they were
    writable: bool = True
    reason: str = ""

    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.items)

    def get(self, name) -> RuleSet | None:
        folded = str(name).casefold()
        return next((s for s in self.items if s.name.casefold() == folded), None)


def path_of(path=None) -> Path:
    return Path(path) if path is not None else library_dir() / FILE_NAME


class _Newer(ValueError):
    pass


def _number(value, *, optional=True):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    try:
        return float(value)
    except OverflowError:                               # an integer too large for a float
        raise ValueError("number out of range") from None


def _rule(item) -> PaintRule:
    if not isinstance(item, dict):
        raise ValueError("not a rule")
    texture, codes, on, invert = (item.get("texture"), item.get("codes"), item.get("on_textures"),
                                  item.get("invert", False))
    if not isinstance(texture, str):
        raise ValueError("no texture")
    if codes is not None and (not isinstance(codes, list)
                              or any(isinstance(c, bool) or not isinstance(c, int) for c in codes)):
        raise ValueError("codes")
    if on is not None and (not isinstance(on, list) or any(not isinstance(n, str) for n in on)):
        raise ValueError("on_textures")
    if not isinstance(invert, bool):
        raise ValueError("invert")
    rule = PaintRule(texture, *(_number(item.get(key)) for key in RULE_KEYS[1:5]),
                     codes=None if codes is None else frozenset(codes),
                     on_textures=None if on is None else tuple(on), invert=invert,
                     blend=_number(item.get("blend", 0.0), optional=False),
                     extra=tuple((k, json.dumps(v)) for k, v in item.items() if k not in RULE_KEYS))
    if rule_refusal(rule):
        raise ValueError(rule_refusal(rule))
    return rule


def _rule_set(item) -> RuleSet:
    if not isinstance(item, dict):
        raise ValueError("not a rule set")
    name, seed, rules = item.get("name"), item.get("seed"), item.get("rules")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("no name")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise ValueError("seed")
    if not isinstance(rules, list):
        raise ValueError("no rules")
    return RuleSet(name, tuple(_rule(r) for r in rules), seed,
                   tuple((k, json.dumps(v)) for k, v in item.items() if k not in SET_KEYS))


def from_json(data) -> tuple[Library, tuple[str, ...]]:
    """A library from parsed JSON. Raises ValueError for a file-level fault."""
    if not isinstance(data, dict) or not isinstance(data.get("rule_sets"), list):
        raise ValueError("not a rule-set library")
    version = data.get("format")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("format")
    if version > FORMAT:
        raise _Newer()
    items, kept, names = [], [], set()
    for item in data["rule_sets"]:
        try:
            rule_set = _rule_set(item)
            if rule_set.name.casefold() in names:
                raise ValueError("duplicate name")
        except ValueError:
            kept.append(json.dumps(item))
            continue
        names.add(rule_set.name.casefold())
        items.append(rule_set)
    extra = tuple((k, json.dumps(v)) for k, v in data.items() if k not in ("format", "rule_sets"))
    messages = (f"{len(kept)} unreadable rule sets kept but not shown",) if kept else ()
    return Library(tuple(items), extra, tuple(kept)), messages


def _rule_json(rule: PaintRule) -> dict:
    out = {"texture": rule.texture, "height_min": rule.height_min, "height_max": rule.height_max,
           "slope_min": rule.slope_min, "slope_max": rule.slope_max,
           "codes": None if rule.codes is None else sorted(int(c) for c in rule.codes),
           "on_textures": None if rule.on_textures is None else list(rule.on_textures),
           "invert": bool(rule.invert), "blend": rule.blend}
    for key, value in rule.extra:
        out[key] = json.loads(value)
    return out


def to_json(library: Library) -> dict:
    def item(s):
        out = {"name": s.name, "seed": int(s.seed), "rules": [_rule_json(r) for r in s.rules]}
        for key, value in s.extra:
            out[key] = json.loads(value)
        return out
    data = {"format": FORMAT,
            "rule_sets": [item(s) for s in library.items] + [json.loads(k) for k in library.kept]}
    for key, value in library.extra:
        data[key] = json.loads(value)
    return data


def load(path=None) -> tuple[Library, tuple[str, ...]]:
    """The rule sets at ``path`` (default: the user library's). A missing
    file is empty and writable; an unreadable or newer one is read-only."""
    path = path_of(path)
    try:
        raw = read_bytes(path)
    except FileNotFoundError:
        return Library(), ()
    except OSError:
        reason = f"{path.name} could not be read; fix or move it to save rule sets"
        return Library(writable=False, reason=reason), (reason,)
    try:
        return from_json(json.loads(raw.decode("utf-8")))
    except _Newer:
        reason = f"{path.name} was written by a newer TED-Edit"
    except (ValueError, UnicodeDecodeError):
        reason = f"{path.name} could not be read; fix or move it to save rule sets"
    return Library(writable=False, reason=reason), (reason,)


def _write(path: Path, library: Library):
    atomic_write_text(path, json.dumps(to_json(library), indent=1) + "\n")


def update(change, path=None) -> Library | None:
    """Apply ``change(library) -> library or None`` to the file as it is now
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


def capture(name, rules, seed) -> RuleSet:
    return RuleSet(name, tuple(rules), int(seed))


def upsert(library: Library, rule_set: RuleSet) -> Library:
    """``library`` with ``rule_set`` added, or put in place of the one of its
    name (ignoring case): the stored set's unknown keys are kept when the
    new one has none, so a newer editor's fields survive a replace. Each
    rule's unknown keys travel with the rule."""
    old = library.get(rule_set.name)
    if old is None:
        return replace(library, items=library.items + (rule_set,))
    merged = replace(rule_set, extra=rule_set.extra or old.extra)
    return replace(library, items=tuple(merged if s is old else s for s in library.items))


def removed(library: Library, name) -> Library:
    old = library.get(name)
    return replace(library, items=tuple(s for s in library.items if s is not old))

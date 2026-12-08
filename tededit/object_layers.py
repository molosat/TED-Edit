"""Groups, user layers and automatic layers with hide and lock (X5, P8-D11).
Qt-free.

Memberships live in the sidecar (P8-D4) under two versioned sections,
``groups`` and ``layers`` (registered in ``sidecar.SECTIONS``, which gives
them the rules every versioned section has). An object is in at most one
group and at most one user layer; a group has at least two members and
groups do not nest.

**Binding.** Object ids are reused (the kernel allocates the highest id + 1),
so an id alone cannot say that a membership still names the same object.
Each member is written as ``{"id", "proof"}``: the proof is a hash of the
object's whole record as the roster holds it (``record_proof``: id, type,
position, rotation, team entry, owner, health and every decoded field and
mini, the raw transform minis included). Each section also records ``map``,
the SHA-256 of the map bytes it was written beside. A member is used only
when the map read is the one the section names (its digest), or when its
own proof (written in its own section) matches the object that holds
its id now. Recovery checks the autosaved sidecar against the recovered
bytes the same way: a section an older build copied unchanged names other
bytes, so its own proofs decide. Any other member is **held** for good:
written with ``"held": reason`` beside its proof, it groups, hides and
locks nothing, claims nothing (the object may join another layer), and no
later digest or proof makes it used again; it is reported on every open
and goes when its layer or group does. ``harden`` holds every member the
same way, as path records are held: before a save installs a map, and
when recovery cannot prove the autosaved sidecar. Every later format of
these sections must keep a binding of the same strength.

**Unknowns.** A section whose format is newer, whose ``format`` is not an
integer, whose items are not a list, or which has keys this build does not
know, is kept verbatim (``Sidecar.extra``): its commands are disabled and it
hides, locks and groups nothing. An item this build cannot use (a bad
member, a member already claimed, a group of one, a duplicate layer name,
an automatic layer name it does not know, an unknown item key) is kept at
its position and not used.

**Inactive stays inactive.** Anything not proven active is written
inactive, so no later read can make it active: a held member carries
``"held"``, and every item kept unused is written with ``"held"`` added
(``hold_item``). No reader accepts an item with a ``held`` key, so the mark
is permanent and lossless (the item is otherwise as read). An item that is
not an object can never be read as an item, so it is written as read.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .object_categories import CATEGORY_COLOURS, CHIPS as AUTOMATIC, MARKERS, PROP_CATEGORIES, STRUCTURES, UNCATEGORISED, UNITS

if TYPE_CHECKING:
    from .document import MapDocument
    from .model import ObjectInfo
    from .sidecar import Sidecar

MIN_GROUP_MEMBERS = 2
# The sidecar section formats this editor writes and reads; a newer one is kept verbatim, unused.
GROUPS_FORMAT = 1
LEGACY_LAYERS_FORMAT = 1
LAYERS_FORMAT = 2
LEGACY_CATEGORIES = {"Props": PROP_CATEGORIES, "Gameplay markers": (MARKERS,),
                     UNITS: (UNITS,), STRUCTURES: (STRUCTURES,)}
USER_LAYER_COLOURS = tuple(CATEGORY_COLOURS.values())
COLOUR_PATTERN = re.compile(r"#[0-9a-fA-F]{6}")

GROUPS_UNREADABLE = "This map's groups were written by a newer TED-Edit"
LAYERS_UNREADABLE = "This map's layers were written by a newer TED-Edit"
SECTIONS = ("groups", "layers")
UNPROVEN = "it could not be proven against the map (changed without its sidecar, or gone)"
NOT_USED = "not used: unreadable, conflicting or not proven against the map"


@dataclass(frozen=True)
class Group:
    name: str
    members: tuple[int, ...]
    # Members that are not used (unproven, or held by ``harden``), as the
    # JSON text each was read with; written back after the used ones.
    held: tuple[str, ...] = ()


@dataclass(frozen=True)
class UserLayer:
    name: str
    members: tuple[int, ...] = ()
    hidden: bool = False
    locked: bool = False
    held: tuple[str, ...] = ()
    colour: str = USER_LAYER_COLOURS[0]


@dataclass(frozen=True)
class CopiedGroup:
    group: Group
    layer: UserLayer | None     # None for a group in no user layer or split across layers


@dataclass(frozen=True)
class AutoLayer:
    name: str
    hidden: bool = False
    locked: bool = False


@dataclass(frozen=True)
class LayerFocus:
    """One view snapshot. The type distinguishes records sharing an object id."""

    layers: frozenset[tuple[bool, str]]
    colours: Mapping[tuple[int, int], str]
    objects: tuple[ObjectInfo, ...]
    ids: frozenset[int]

    @property
    def active(self) -> bool:
        return bool(self.layers)


EMPTY_FOCUS = LayerFocus(frozenset(), MappingProxyType({}), (), frozenset())


def user_layer_colour(index: int) -> str:
    return USER_LAYER_COLOURS[index % len(USER_LAYER_COLOURS)]


def category_names(name: str) -> tuple[str, ...]:
    """Accept category labels and expand the names used by format 1."""
    for legacy, names in LEGACY_CATEGORIES.items():
        if legacy.casefold() == name.casefold():
            return names
    return tuple(category for category in AUTOMATIC if category.casefold() == name.casefold())


@dataclass(frozen=True, eq=False)
class LayerFilter:
    hidden: frozenset
    locked: frozenset


EMPTY_FILTER = LayerFilter(frozenset(), frozenset())


# --- Proofs -----------------------------------------------------------------

def record_proof(obj) -> str:
    """The proof of one roster object: a hash of its whole record as decoded
    (identity, transform, team entry, owner, health, every field and mini)."""
    record = (obj.objectid, obj.type_crc, tuple(obj.position), tuple(obj.rotation),
              getattr(obj, "has_team_entry", None), getattr(obj, "owner", None),
              getattr(obj, "health", None), getattr(obj, "fields", None))
    return hashlib.sha256(repr(record).encode("utf-8")).hexdigest()[:32]


def unique_ids(roster, ids) -> tuple[tuple[int, ...], int]:
    """(the ids of ``ids`` that name exactly one object of ``roster``, how
    many do not): only those can be bound, so only those join a group or a
    layer (open and recovery hold the others)."""
    found = _unique(roster)
    kept = tuple(oid for oid in ids if oid in found)
    return kept, len(tuple(ids)) - len(kept)


def _scope(proofs, section) -> dict:
    """{id: proof} of one section from a store keyed (section, id): a
    member is proven only by a proof written in its own section."""
    return {oid: proof for (key, oid), proof in proofs.items() if key == section}


def _unique(roster) -> dict:
    """{id: object} of the objects of ``roster`` whose id is unique."""
    found, twice = {}, set()
    for obj in roster:
        if obj.objectid in found:
            twice.add(obj.objectid)
        found[obj.objectid] = obj
    for oid in twice:
        del found[oid]
    return found


# --- JSON -------------------------------------------------------------------

def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_id(value):
    """An object id as the map file holds it (32 bits)."""
    return _is_int(value) and 0 <= value < 2 ** 32


def _is_proof(value):
    return isinstance(value, str) and 0 < len(value) <= 128 and all(c in "0123456789abcdef" for c in value)


def _member(value):
    """(id, proof or None, held reason or None) of one JSON member, or None
    when unusable. A bare id (hand-written) has no proof."""
    if _is_int(value):
        return (value, None, None) if _is_id(value) else None
    if not (isinstance(value, dict) and "id" in value and set(value) <= {"id", "proof", "held"}
            and _is_id(value["id"])):
        return None
    proof, held = value.get("proof"), value.get("held")
    if (proof is not None and not _is_proof(proof)) or (held is not None and not isinstance(held, str)):
        return None
    return value["id"], proof, held


def _members(values, claimed):
    """(used ids, their proofs, held texts) of a JSON member list, or None
    when any is unusable, or a used id repeats or was claimed by an earlier
    item of the same section."""
    if not isinstance(values, list):
        return None
    ids, proofs, held = [], [], []
    for value in values:
        found = _member(value)
        if found is None:
            return None
        oid, proof, reason = found
        if reason is not None:
            held.append(json.dumps(value, sort_keys=True))
            continue
        if oid in claimed or oid in ids:
            return None
        ids.append(oid)
        proofs.append((oid, proof))
    return tuple(ids), proofs, tuple(held)


def _bools(item):
    hidden, locked = item.get("hidden", False), item.get("locked", False)
    if not (isinstance(hidden, bool) and isinstance(locked, bool)):
        return None
    return hidden, locked


def _note_proofs(store, proofs):
    for oid, proof in proofs:
        if proof is None:
            continue
        if oid in store and store[oid] != proof:
            store[oid] = None            # two different proofs: neither holds
        else:
            store.setdefault(oid, proof)


def section_reason(key, value):
    """None when ``value`` is a readable ``key`` section, else the reason it
    is kept verbatim."""
    own = GROUPS_FORMAT if key == "groups" else LAYERS_FORMAT
    keys = {"format", "items", "map"} | ({"automatic"} if key == "layers" else set())
    version = value.get("format") if isinstance(value, dict) else None
    if _is_int(version) and version > own:
        return f"{key} format {version} is newer than this editor reads; kept but not used"
    if _is_int(version) and version < 1:
        return f"{key} format {version} is not a format this editor reads; kept but not used"
    if (not isinstance(value, dict) or not _is_int(version) or not isinstance(value.get("items"), list)
            or not set(value) <= keys or not isinstance(value.get("automatic", []), list)
            or not (value.get("map") is None or _is_proof(value["map"]))):
        return f"{key} are not readable; kept but not used"
    return None


def groups_from_json(value, proofs):
    """(groups, raw items as (position, text)) of a readable section."""
    groups, raw, claimed = [], [], set()
    for position, item in enumerate(value["items"]):
        found = None
        if isinstance(item, dict) and set(item) == {"name", "members"} and isinstance(item["name"], str):
            found = _members(item["members"], claimed)
        if found is None or len(found[0]) + len(found[2]) < 2:
            raw.append((position, json.dumps(item, sort_keys=True)))
            continue
        ids, member_proofs, held = found
        claimed.update(ids)
        _note_proofs(proofs, member_proofs)
        groups.append(Group(item["name"], ids, held))
    return tuple(groups), tuple(raw)


def layers_from_json(
    value: dict[str, Any], proofs: dict[int, str | None],
) -> tuple[tuple[UserLayer, ...], tuple[AutoLayer, ...], tuple[tuple[str, int, str], ...]]:
    """(user layers, automatic states, raw items as (list, position, text))."""
    legacy = value["format"] == LEGACY_LAYERS_FORMAT
    layer_keys = {"name", "members", "hidden", "locked"}
    if not legacy:
        layer_keys.add("colour")
    layers: list[UserLayer] = []
    autos: list[AutoLayer] = []
    raw: list[tuple[str, int, str]] = []
    claimed: set[int] = set()
    names: set[str] = set()
    for position, item in enumerate(value["items"]):
        found = flags = None
        fields = item if isinstance(item, dict) else {}
        name = fields.get("name")
        colour = fields.get("colour", user_layer_colour(len(layers)))
        valid_keys = {"name", "members"} <= fields.keys() <= layer_keys
        valid_name = isinstance(name, str) and bool(name.strip()) and name.casefold() not in names
        valid_colour = isinstance(colour, str) and COLOUR_PATTERN.fullmatch(colour)
        if valid_keys and valid_name and valid_colour:
            found, flags = _members(fields["members"], claimed), _bools(fields)
        if found is None or flags is None:
            raw.append(("layers", position, json.dumps(item, sort_keys=True)))
            continue
        ids, member_proofs, held = found
        claimed.update(ids)
        names.add(name.casefold())
        _note_proofs(proofs, member_proofs)
        layers.append(UserLayer(name, ids, *flags, held=held, colour=colour))
    seen: set[str] = set()
    valid_names = LEGACY_CATEGORIES if legacy else {name: (name,) for name in AUTOMATIC}
    expanded = 0
    for position, item in enumerate(value.get("automatic", [])):
        fields = item if isinstance(item, dict) else {}
        name = fields.get("name")
        valid_name = isinstance(name, str) and name in valid_names and name not in seen
        valid_keys = fields.keys() <= {"name", "hidden", "locked"}
        flags = _bools(fields) if valid_name and valid_keys else None
        if flags is None:
            raw.append(("automatic", position + expanded, json.dumps(item, sort_keys=True)))
            continue
        seen.add(name)
        if any(flags):
            categories = valid_names[name]
            autos.extend(AutoLayer(category, *flags) for category in categories)
            # A legacy Props row becomes one row per prop category, so unreadable rows after it keep their
            # place by shifting their stored position by the extra rows.
            expanded += len(categories) - 1
    return tuple(layers), tuple(autos), tuple(raw)


def hold_item(text: str, reason: str = NOT_USED) -> str:
    """An item kept unused, as written: with ``"held"`` added when it is an
    object without one (no reader accepts an item with a ``held`` key, so it
    is never used again); otherwise as read (it can never be read as an item)."""
    value = json.loads(text)
    if isinstance(value, dict) and "held" not in value:
        return json.dumps({**value, "held": reason}, sort_keys=True)
    return text


def _with_raw(items, raw):
    for position, text in sorted(raw):
        items.insert(min(position, len(items)), json.loads(hold_item(text)))
    return items


def _member_json(oid, proofs, held=None):
    proof = proofs.get(oid)
    if proof is None and held is None:
        return oid
    value = {"id": oid}
    if proof is not None:
        value["proof"] = proof
    if held is not None:
        value["held"] = held
    return value


def _members_json(item, proofs):
    """``proofs``: {id: proof} of the item's own section."""
    return [*(_member_json(oid, proofs) for oid in item.members), *(json.loads(text) for text in item.held)]


def _section(data, binding):
    if binding is not None:
        data["map"] = binding
    return data


def groups_to_json(sidecar, proofs, binding=None):
    """``proofs``: {(section, id): proof}."""
    proofs = _scope(proofs, "groups")
    items = [{"name": g.name, "members": _members_json(g, proofs)} for g in sidecar.groups]
    raw = [(position, text) for kind, position, text in sidecar.raw_members if kind == "groups"]
    return _section({"format": GROUPS_FORMAT, "items": _with_raw(items, raw)}, binding)


def layers_to_json(sidecar: Sidecar, proofs: dict[tuple[str, int], str | None],
                   binding: str | None = None) -> dict[str, object]:
    """``proofs``: {(section, id): proof}."""
    proofs = _scope(proofs, "layers")
    items = [{"name": layer.name, "members": _members_json(layer, proofs),
              "hidden": layer.hidden, "locked": layer.locked, "colour": layer.colour}
             for layer in sidecar.layers]
    autos = [{"name": auto.name, "hidden": auto.hidden, "locked": auto.locked} for auto in sidecar.auto_layers]
    data = {"format": LAYERS_FORMAT,
            "items": _with_raw(items, [(p, t) for kind, p, t in sidecar.raw_members if kind == "layers"])}
    automatic = _with_raw(autos, [(p, t) for kind, p, t in sidecar.raw_members if kind == "automatic"])
    if automatic:
        data["automatic"] = automatic
    return _section(data, binding)


def has_groups(sidecar) -> bool:
    return bool(sidecar.groups) or any(kind == "groups" for kind, _, _ in sidecar.raw_members)


def has_layers(sidecar) -> bool:
    return (bool(sidecar.layers) or bool(sidecar.auto_layers)
            or any(kind != "groups" for kind, _, _ in sidecar.raw_members))


def has_members(sidecar) -> bool:
    """True when the sidecar names an object in a group or user layer, used
    or held: data bound to the map it was written beside."""
    return (any(g.members or g.held for g in sidecar.groups)
            or any(layer.members or layer.held for layer in sidecar.layers)
            or bool(sidecar.raw_members))


def unreadable(sidecar, key) -> bool:
    """True while ``key`` (``"groups"`` or ``"layers"``) is kept verbatim
    because this build cannot read it, or the whole file could not be read."""
    from .sidecar import section_unreadable
    return section_unreadable(sidecar, key)


# --- Binding ------------------------------------------------------------------

def with_proofs(sidecar, roster):
    """``sidecar`` whose used members will be written with proofs from
    ``roster`` (the objects of the map written beside it); a member not
    there is written without one."""
    if not has_members(sidecar):
        return sidecar
    found = _unique(roster)
    keys = ({("groups", oid) for g in sidecar.groups for oid in g.members}
            | {("layers", oid) for la in sidecar.layers for oid in la.members})
    return replace(sidecar, member_proofs=tuple(sorted((key, record_proof(found[key[1]]))
                                                       for key in keys if key[1] in found)))


def check(sidecar, roster, *, map_digest=None) -> tuple[object, int, int]:
    """(sidecar, unproven, held) after binding every member to ``roster``,
    the objects of the map bytes whose SHA-256 is ``map_digest``. A member
    is used when its id names one object and either the section's ``map``
    is ``map_digest``, or its proof (written in its own section) is that
    object's ``record_proof``. Any other member is held
    (``unproven`` counts them); members already marked held stay held
    (``held`` counts them). A group left with under two used members is
    kept verbatim, whole, and not used. The loaded proofs and bindings are
    cleared."""
    cleared = replace(sidecar, member_proofs=(), member_maps=())
    if not has_members(sidecar):
        return (cleared if sidecar.member_proofs or sidecar.member_maps else sidecar), 0, 0
    found = _unique(roster)
    written = dict(sidecar.member_proofs)
    maps = dict(sidecar.member_maps)
    unproven = 0
    computed = {}

    def proven(section, oid):
        obj = found.get(oid)
        if obj is None:
            return False
        if map_digest is not None and maps.get(section) == map_digest:
            return True
        proof = written.get((section, oid))
        if proof is None:
            return False
        if oid not in computed:
            computed[oid] = record_proof(obj)
        return computed[oid] == proof

    def split(section, item):
        nonlocal unproven
        used, held = [], []
        for oid in item.members:
            if proven(section, oid):
                used.append(oid)
            else:
                unproven += 1
                held.append(json.dumps(_member_json(oid, _scope(written, section), UNPROVEN), sort_keys=True))
        return tuple(used), (*held, *item.held)

    groups, raw = [], list(sidecar.raw_members)
    for g in sidecar.groups:
        used, held = split("groups", g)
        if len(used) < 2:
            text = json.dumps({"name": g.name, "members": [*(_member_json(o, _scope(written, "groups"))
                                                              for o in used),
                                                            *(json.loads(t) for t in held)]}, sort_keys=True)
            raw.append(("groups", len(groups) + sum(k == "groups" for k, _, _ in raw), text))
            continue
        groups.append(Group(g.name, used, held))
    layers = []
    for la in sidecar.layers:
        used, held = split("layers", la)
        layers.append(replace(la, members=used, held=held))
    marked = sum(len(item.held) for item in (*sidecar.groups, *sidecar.layers))
    return (replace(cleared, groups=tuple(groups), layers=tuple(layers), raw_members=tuple(raw)),
            unproven, marked)


def check_messages(unproven, held) -> tuple[str, ...]:
    messages = []
    if unproven:
        messages.append(f"{unproven} group and layer entries could not be proven against this map "
                        "(it changed without its sidecar, or the objects are gone); kept but not used")
    if held:
        messages.append(f"{held} held group and layer entries kept but not used")
    return tuple(messages)


RAW_KINDS = {"groups": ("groups",), "layers": ("layers", "automatic")}


def harden_section(sidecar, key: str, reason: str):
    """``sidecar`` with every member representation of section ``key``
    (``"groups"`` or ``"layers"``) held for good (``reason``): each used
    member, and each item kept unused (``hold_item``); the section's map
    binding dropped. Stricter only. Applied to a sidecar as read (its proofs
    loaded) or as the document holds it."""
    items = getattr(sidecar, key)
    maps = tuple((k, v) for k, v in sidecar.member_maps if k != key)
    kinds = RAW_KINDS[key]
    raw = tuple((kind, position, hold_item(text, reason) if kind in kinds else text)
                for kind, position, text in sidecar.raw_members)
    if not any(item.members for item in items) and maps == sidecar.member_maps and raw == sidecar.raw_members:
        return sidecar
    proofs = _scope(dict(sidecar.member_proofs), key)

    def held(item):
        texts = tuple(json.dumps(_member_json(oid, proofs, reason), sort_keys=True) for oid in item.members)
        return replace(item, members=(), held=(*texts, *item.held))
    return replace(sidecar, **{key: tuple(held(item) for item in items)}, member_maps=maps, raw_members=raw)


# --- Edits ------------------------------------------------------------------

def remap(sidecar, mapping: dict):
    """Each used member in ``mapping`` replaced in place by its new id."""
    if not mapping or not has_members(sidecar):
        return sidecar

    def moved(ids):
        return tuple(mapping.get(oid, oid) for oid in ids)
    return replace(sidecar, groups=tuple(replace(g, members=moved(g.members)) for g in sidecar.groups),
                   layers=tuple(replace(la, members=moved(la.members)) for la in sidecar.layers))


def prune(sidecar, present: Collection[int]):
    """(sidecar, members removed) with the used members not in ``present``
    removed; a group left with under two used members dissolves. Returns
    ``sidecar`` itself when nothing changes."""
    if not has_members(sidecar):
        return sidecar, 0
    removed = 0
    groups, layers, changed = [], [], False
    for g in sidecar.groups:
        kept = tuple(oid for oid in g.members if oid in present)
        if len(kept) != len(g.members):
            removed += len(g.members) - len(kept)
            changed = True
            if len(kept) < 2:
                continue
            g = replace(g, members=kept)
        groups.append(g)
    for la in sidecar.layers:
        kept = tuple(oid for oid in la.members if oid in present)
        if len(kept) != len(la.members):
            removed += len(la.members) - len(kept)
            changed = True
            la = replace(la, members=kept)
        layers.append(la)
    if not changed:
        return sidecar, 0
    return replace(sidecar, groups=tuple(groups), layers=tuple(layers)), removed


_GROUP_INDEX = [None, {}]


def _group_index(groups):
    held = _GROUP_INDEX
    if held[0] is not groups:
        held[1] = {oid: g for g in groups for oid in g.members}
        held[0] = groups
    return held[1]


def index_groups(sidecar: Sidecar) -> None:
    """Build the group index of ``sidecar`` now (the objects controller does
    on every document or sidecar change), so a pick never pays for it."""
    _group_index(sidecar.groups)


def group_of(sidecar: Sidecar, oid: int) -> Group | None:
    return _group_index(sidecar.groups).get(oid)


def group_layer(sidecar: Sidecar, group: Group) -> UserLayer | None:
    """The shared user layer, or None for an unlayered or split group."""
    first: UserLayer | None = layer_of(sidecar, group.members[0]) if group.members else None
    if first is not None and all(layer_of(sidecar, oid) is first for oid in group.members):
        return first
    return None


def split_groups(sidecar: Sidecar) -> tuple[Group, ...]:
    return tuple(group for group in sidecar.groups if group_layer(sidecar, group) is None
                 and any(oid in sidecar.layer_index for oid in group.members))


def majority_layer(sidecar: Sidecar, ids: Collection[int]) -> str | None:
    counts: Counter[str | None] = Counter(layer_name_of(sidecar, oid) for oid in ids)
    # Ties follow sidecar layer order, with the no-layer bucket after all user layers.
    return max((*(layer.name for layer in sidecar.layers), None), key=counts.__getitem__)


def _next_group_number(names: set[str], number: int = 1) -> int:
    while f"Group {number}" in names:
        number += 1
    return number


def with_group(sidecar: Sidecar, ids: Collection[int], name: str | None = None) -> Sidecar:
    """Move members into one group, dissolving groups left too small."""
    if unreadable(sidecar, "groups"):
        raise ValueError(GROUPS_UNREADABLE)
    members: tuple[int, ...] = tuple(dict.fromkeys(ids))
    if len(members) < MIN_GROUP_MEMBERS:
        raise ValueError("Select at least 2 objects")
    chosen: set[int] = set(members)
    kept: list[Group] = []
    for group in sidecar.groups:
        remaining: tuple[int, ...] = tuple(oid for oid in group.members if oid not in chosen)
        if len(remaining) >= MIN_GROUP_MEMBERS:
            kept.append(group if remaining == group.members else replace(group, members=remaining))
    if name is None:
        names: set[str] = {group.name for group in kept}
        name = f"Group {_next_group_number(names)}"
    else:
        name = name.strip()
        if not name:
            raise ValueError("A group name is required")
    grouped: Sidecar = replace(sidecar, groups=(*kept, Group(name, members)))
    winner: str | None = majority_layer(sidecar, members)
    if all(layer_name_of(sidecar, oid) == winner for oid in members):
        return grouped
    return with_assignment(grouped, members, winner)


def assignment_ids(sidecar: Sidecar, ids: Collection[int]) -> tuple[int, ...]:
    return tuple(dict.fromkeys(expand_groups(sidecar, ids, lambda _object_id: True)))


def with_assignment(sidecar: Sidecar, ids: Collection[int], layer_name: str | None) -> Sidecar:
    """Move whole groups to an existing user layer, or to no layer with None."""
    if unreadable(sidecar, "layers"):
        raise ValueError(LAYERS_UNREADABLE)
    if layer_name is not None and not any(layer.name == layer_name for layer in sidecar.layers):
        raise ValueError(f"No user layer named {layer_name}")
    members_to_assign: tuple[int, ...] = tuple(oid for oid in assignment_ids(sidecar, ids)
                                             if layer_name_of(sidecar, oid) != layer_name)
    if not members_to_assign:
        return sidecar
    chosen: set[int] = set(members_to_assign)
    source_layers: set[str | None] = {layer_name_of(sidecar, oid) for oid in members_to_assign}
    layers: list[UserLayer] = []
    for layer in sidecar.layers:
        if layer.name == layer_name:
            layer = replace(layer, members=(*layer.members, *members_to_assign))
        elif layer.name in source_layers:
            layer = replace(layer, members=tuple(oid for oid in layer.members if oid not in chosen))
        layers.append(layer)
    return replace(sidecar, layers=tuple(layers))


def copied_groups(sidecar: Sidecar, ids: Collection[int]) -> dict[int, CopiedGroup]:
    """Capture complete groups once, keyed by their first member's id."""
    if not sidecar.groups or unreadable(sidecar, "groups"):
        return {}
    chosen: set[int] = set(ids)
    copies: dict[int, CopiedGroup] = {}
    for oid in ids:
        group: Group | None = group_of(sidecar, oid)
        if group is None or oid != group.members[0]:
            continue
        if chosen.issuperset(group.members):
            copies[oid] = CopiedGroup(group, group_layer(sidecar, group))
    return copies


def with_copied_groups(sidecar: Sidecar, copies: Iterable[CopiedGroup], mapping: Mapping[int, int]) -> Sidecar:
    """Install group copies whose members all survived placement."""
    if unreadable(sidecar, "groups"):
        # The objects can still be pasted when the destination has an opaque groups section.
        return sidecar
    groups: list[Group] = list(sidecar.groups)
    names: set[str] = {group.name for group in groups}
    layers: dict[str, UserLayer] = {layer.name.casefold(): layer for layer in sidecar.layers}
    additions: dict[str, list[int]] = {}
    are_layers_editable: bool = not unreadable(sidecar, "layers")
    number = 1
    for copy in copies:
        if not all(oid in mapping for oid in copy.group.members):
            continue
        members: tuple[int, ...] = tuple(mapping[oid] for oid in copy.group.members)
        # A copy gets a fresh Group N name so it never shares a name with its source or another copy.
        number = _next_group_number(names, number)
        groups.append(Group(f"Group {number}", members))
        number += 1
        if copy.layer is not None and are_layers_editable:
            key: str = copy.layer.name.casefold()
            if key not in layers:
                # A layer created in another map carries its colour without hiding or locking the paste.
                layers[key] = UserLayer(copy.layer.name, colour=copy.layer.colour)
            additions.setdefault(key, []).extend(members)
    if len(groups) == len(sidecar.groups):
        return sidecar
    return replace(sidecar, groups=tuple(groups), layers=tuple(
        replace(layer, members=(*layer.members, *additions[key])) if key in additions else layer
        for key, layer in layers.items()))


def layer_of(sidecar: Sidecar, oid: int) -> UserLayer | None:
    return sidecar.layer_index.get(oid)


def layer_name_of(sidecar: Sidecar, oid: int) -> str | None:
    layer: UserLayer | None = layer_of(sidecar, oid)
    return layer.name if layer is not None else None


def with_category_state(sidecar: Sidecar, names: Collection[str], *,
                        hidden: bool | None = None, locked: bool | None = None) -> Sidecar:
    states = {category.name: category for category in sidecar.auto_layers}
    for name in names:
        current = states.get(name, AutoLayer(name))
        states[name] = AutoLayer(name, current.hidden if hidden is None else hidden,
                                 current.locked if locked is None else locked)
    active = tuple(states[name] for name in AUTOMATIC
                   if name in states and (states[name].hidden or states[name].locked))
    return replace(sidecar, auto_layers=active)


def expand_groups(sidecar: Sidecar, ids: Iterable[int], pickable: Callable[[int], bool]) -> tuple[int, ...]:
    """Each id expanded to its group's pickable members, in group order with
    the picked id last; ids in no group come back alone. Nothing expands
    while the groups are unreadable."""
    if not sidecar.groups or unreadable(sidecar, "groups"):
        return tuple(ids)
    index: dict[int, Group] = _group_index(sidecar.groups)
    result: dict[int, None] = {}
    # A picked selection can already contain every member of a large group.
    expanded: set[int] = set()
    for oid in ids:
        group: Group | None = index.get(oid)
        if group is not None and group.members[0] not in expanded:
            expanded.add(group.members[0])
            for member in group.members:
                if member != oid and member not in result and pickable(member):
                    result[member] = None
        result.pop(oid, None)
        result[oid] = None
    return tuple(result)


# --- The filter -------------------------------------------------------------

def layer_filter(document: MapDocument) -> LayerFilter:
    """The hidden and locked ids of ``document``'s present objects: members
    of hidden (locked) user layers, and the objects whose type is in a
    hidden (locked) category. Types without a definition are Uncategorised. Memoised on the
    document while its layers, roster and automatic map are the same."""
    sidecar = document.sidecar
    if unreadable(sidecar, "layers"):
        return EMPTY_FILTER
    objects = document.objects
    automatic = document.automatic_layers if sidecar.auto_layers else None
    key = (sidecar.layers, sidecar.auto_layers)
    memo = getattr(document, "_layer_filter_memo", None)
    if memo is not None and memo[0] == key and memo[1] is objects and memo[2] is automatic:
        return memo[3]
    result = _compute_filter(sidecar, objects, automatic)
    document._layer_filter_memo = (key, objects, automatic, result)
    return result


def _compute_filter(sidecar: Sidecar, objects: tuple[ObjectInfo, ...],
                    automatic: Mapping[int, str] | None) -> LayerFilter:
    hidden: set[int] = set()
    locked: set[int] = set()
    for layer in sidecar.layers:
        if layer.hidden:
            hidden.update(layer.members)
        if layer.locked:
            locked.update(layer.members)
    autos = {auto.name: auto for auto in sidecar.auto_layers if auto.hidden or auto.locked}
    if not hidden and not locked and not autos:
        return EMPTY_FILTER
    present = set()
    for obj in objects:
        present.add(obj.objectid)
        if autos:
            category = automatic.get(obj.type_crc, UNCATEGORISED) if automatic is not None else UNCATEGORISED
            auto = autos.get(category)
            if auto is not None:
                if auto.hidden:
                    hidden.add(obj.objectid)
                if auto.locked:
                    locked.add(obj.objectid)
    hidden &= present
    locked &= present
    if not hidden and not locked:
        return EMPTY_FILTER
    return LayerFilter(frozenset(hidden), frozenset(locked))

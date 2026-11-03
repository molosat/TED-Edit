"""Pure synthesis of normalized, fresh editor c:44C object records.

DECOMPILED writers FUN_1402419d0 / FUN_1402113e0 and registration
FUN_14051a6b0; OBSERVED 22 byte-exact editor mints on 2026-10-13.
See the design notes and its read-only evidence oracle.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from collections.abc import Callable, Iterable, Mapping

from .crc import eaw_crc32
from . import ted_templates, xml_tolerant
from .ted_populate import TEAM_ASSIGNABLE_CLASSES
from .xmlsrc import Node

# DECOMPILED writers above; OBSERVED 15 land + 7 space normalized mints,
# 2026-10-13 (a local evidence script).
OBJECT_SYNTH_VERIFIED = True

UNIT_ABILITY_ENUM = (
    "NONE", "DEFEND", "DEPLOY", "INTERDICT", "HARASS", "BARRAGE", "HUNT",
    "SPREAD_OUT", "AFTERBURNER", "TURBO", "LURE", "ROCKET_ATTACK",
    "AVOID_DANGER", "FORCE_TELEKINESIS", "FORCE_WHIRLWIND", "FORCE_LIGHTNING",
    "FLAME_THROWER", "JET_PACK", "CAPTURE_VEHICLE", "TARGETED_INVULNERABILITY",
    "TARGETED_HACK", "TARGETED_REPAIR", "STICKY_BOMB", "AREA_EFFECT_STUN",
    "AREA_EFFECT_HEAL", "AREA_EFFECT_CONVERT", "DISTRACT", "CABLE_ATTACK",
    "FOW_REVEAL_PING", "POWER_TO_WEAPONS", "TRACTOR_BEAM", "ENERGY_WEAPON",
    "MISSILE_SHIELD", "INVULNERABILITY", "LUCKY_SHOT", "HARMONIC_BOMB",
    "UNTARGETED_STICKY_BOMB", "CONCENTRATE_FIRE", "DEPLOY_TROOPERS",
    "SELF_DESTRUCT", "SPRINT", "ION_CANNON_SHOT", "WEAKEN_ENEMY",
    "SPOILER_LOCK", "REPLENISH_WINGMEN", "MAXIMUM_FIREPOWER",
    "EJECT_VEHICLE_THIEF", "FIRE_LOBBING_SUPERWEAPON", "STEALTH", "STUN",
    "RADIOACTIVE_CONTAMINATE", "BERSERKER", "FORCE_SIGHT", "SABER_THROW",
    "FORCE_CLOAK", "SUPER_LASER", "LASER_DEFENSE", "FORCE_CONFUSE",
    "LEECH_SHIELDS", "TACTICAL_BRIBE", "SWAP_WEAPONS", "CLUSTER_BOMB",
    "FULL_SALVO", "SENSOR_JAMMING", "PLACE_REMOTE_BOMB", "DETONATE_REMOTE_BOMB",
    "INFECTION", "PROXIMITY_MINES", "STIM_PACK", "DRAIN_LIFE", "BLAST",
    "BUZZ_DROIDS", "SHIELD_FLARE", "SUMMON", "CORRUPT_SYSTEMS", "DEPLOY_SQUAD",
    "NONE",
)
_REGISTERED = frozenset(UNIT_ABILITY_ENUM[1:76])
_BUILD_BODY = bytes.fromhex(
    "00080000000000000000010800000000000000000204000000000304ffffffff"
    "040100050400000000060400000000")


def _chunk(type_id: int, body: bytes, container: bool = False) -> bytes:
    return struct.pack("<II", type_id, len(body) | (0x80000000 if container else 0)) + body


def _mini(mini_id: int, payload: bytes) -> bytes:
    return bytes((mini_id, len(payload))) + payload


def fresh_record(type_name: str, *, owner: int, abilities: Iterable[str],
                 behaviours: Iterable[str]) -> bytes:
    """Return a framed normalized record; unknown abilities have no slot.

    Names and behaviour tokens are case-insensitive. Owner is a u32 faction
    load-order index. This function reads no files and mutates no inputs.
    """
    abilities = {name.upper() for name in abilities}
    behaviours = {name.upper() for name in behaviours}
    u32 = lambda value: struct.pack("<I", value)
    fields = (
        (0x02, u32(owner)), (0x00, u32(0)), (0x01, u32(eaw_crc32(type_name))),
        (0x03, struct.pack("<f", 1.0)), (0x04, bytes(12)), (0x05, bytes(12)),
        (0x12, bytes(12)), (0x15, bytes(12)), (0x0B, b"\0"), (0x0C, u32(0)),
        (0x0F, b"\xff\xff\x3f\0"), (0x22, b"\xff"), (0x14, b"\xff"),
        (0x28, b"\x01"), (0x29, b"\0"), (0x2B, u32(0)), (0x06, bytes(8)),
        (0x09, u32(0)), (0x2A, b"\0"), (0x32, b"\xff"), (0x33, b"\xff" * 4),
        (0x34, b"\x03"), (0x35, b"\0"), (0x36, u32(0)), (0x37, u32(0)),
        (0x3B, u32(0)),
    )
    slots = b"".join(
        _chunk(0, _mini(1, (name if 0 < i < 76 and name in abilities else "NONE")
                       .encode("ascii") + b"\0") + _mini(0, b"\0") + _mini(2, b"\0"))
        for i, name in enumerate(UNIT_ABILITY_ENUM))
    body = _chunk(0x454, _mini(0, bytes(8)) + _mini(1, bytes(8)))
    body += _chunk(0x459, _chunk(0x4B0, b"".join(_mini(*field) for field in fields))
                   + _chunk(0x4B9, b"") + _chunk(0x4BA, slots, True), True)
    for behaviour, type_id in (("MARKER", 0x46E), ("HINT", 0x482),
                               ("TACTICAL_BUILD_OBJECTS", 0x476)):
        if behaviour in behaviours:
            leaf = (_chunk(1, _BUILD_BODY) if type_id == 0x476
                    else _chunk(0, _mini(1, b"\0")))
            body += _chunk(type_id, leaf, True)
    record = _chunk(0x44C, body, True)
    # normalize_record also parses the entire subtree and rejects degradation.
    assert ted_templates.normalize_record(record) == record
    return record


@dataclass(frozen=True)
class TypeFacts:
    name: str
    owner: int
    abilities: frozenset[str]
    behaviours: frozenset[str]
    team_entry: bool
    unknown_abilities: frozenset[str]


def _tag(element: Node, tag: str) -> Node | None:
    # OBSERVED 2026-10-13: SKIRMISH_BUILD_PAD has two Affiliation tags;
    # the later list supplies owner 0 in the editor mint, not Neutral (3).
    return next((child for child in reversed(element.children) if child.tag.upper() == tag), None)


def token_list(text: str) -> tuple[str, ...]:
    """The upper-cased tokens of a comma or space separated tag, in order and
    with repeats. ``Company_Units`` reads this way: the editor spawns one
    member per entry in list order (DECOMPILED FUN_140069f20, TED-Edit
    pass54 §1), so ``Trooper, Trooper`` is two members."""
    return tuple(token for token in re.split(r"[,\s]+", text.strip().upper()) if token)


def _tokens(text: str) -> frozenset[str]:
    return frozenset(token_list(text))


def _type_chain(definitions: Mapping[str, Node], type_name: str) -> list[Node]:
    chain = []
    seen = set()
    current = type_name.upper()
    while current:
        if current in seen:
            raise ValueError(f"Variant_Of_Existing_Type cycle at {current}")
        seen.add(current)
        element = definitions[current]
        chain.append(element)
        base = _tag(element, "VARIANT_OF_EXISTING_TYPE")
        current = base.text.strip().upper() if base is not None else ""
    return chain


def _nearest(chain: list[Node], tag: str) -> Node | None:
    return next((value for element in chain
                 if (value := _tag(element, tag)) is not None), None)


def editor_offers(definitions: Mapping[str, Node], type_name: str, kind: str) -> bool:
    """Return whether the editor offers this type in its Add Object tree.

    Missing types/bases raise KeyError; cycles and invalid kinds raise ValueError.
    """
    if kind not in ("land", "space"):
        raise ValueError("kind must be land or space")
    chain = _type_chain(definitions, type_name)
    category = definitions[type_name.upper()].tag.upper()
    # DECOMPILED FUN_1400a7c70; OBSERVED exact 2,219 land / 905 space,
    # 2026-10-13. Editor flag +0x12; category belongs to the type, not its base.
    placed = _nearest(chain, "IS_EDITOR_PLACED")
    if placed is not None and placed.text.strip().upper() in ("NO", "FALSE", "0"):
        return False
    if category in ("LANDPRIMARYSKYDOME", "LANDSECONDARYSKYDOME",
                    "SPACEPRIMARYSKYDOME", "SPACESECONDARYSKYDOME"):
        return False
    # DECOMPILED model/count: land +0x1f0/+0x960, space +0x210/+0x980.
    tags = (("LAND_MODEL_NAME", "COMPANY_UNITS") if kind == "land"
            else ("SPACE_MODEL_NAME", "SQUADRON_UNITS"))
    return any(value is not None and bool(value.text.strip())
               for value in (_nearest(chain, tag) for tag in tags))


def type_facts(definitions: Mapping[str, Node], factions: list[str],
               type_name: str, kind: str) -> TypeFacts:
    """Resolve tags independently along the full variant chain.

    An explicitly empty child tag overrides the base. Missing types/bases
    raise KeyError; cycles, invalid kinds, and a missing Neutral fallback
    raise ValueError. Unknown abilities are returned separately.
    """
    if kind not in ("land", "space"):
        raise ValueError("kind must be land or space")
    name = type_name.upper()
    chain = _type_chain(definitions, name)

    def nearest(tag):
        return _nearest(chain, tag)

    ability_data = nearest("UNIT_ABILITIES_DATA")
    names = set()
    if ability_data is not None:
        for ability in ability_data.children:
            value = _tag(ability, "TYPE")
            if ability.tag.upper() == "UNIT_ABILITY" and value is not None:
                names.add(value.text.strip().upper())
    behaviours = set()
    for tag in ("BEHAVIOR", "LANDBEHAVIOR" if kind == "land" else "SPACEBEHAVIOR"):
        value = nearest(tag)
        if value is not None:
            behaviours.update(_tokens(value.text))
    affiliation = nearest("AFFILIATION")
    affiliated = _tokens(affiliation.text) if affiliation is not None else frozenset()
    ordered = [faction.upper() for faction in factions]
    owner = next((i for i, faction in enumerate(ordered) if faction in affiliated), None)
    if owner is None:
        if "NEUTRAL" not in ordered:
            raise ValueError("no affiliated faction and no Neutral fallback")
        owner = ordered.index("NEUTRAL")
    return TypeFacts(name, owner, frozenset(names & _REGISTERED), frozenset(behaviours),
                     name in TEAM_ASSIGNABLE_CLASSES, frozenset(names - _REGISTERED))


GAME_OBJECT_FILES = "DATA/XML/GAMEOBJECTFILES.XML"


def _registered_paths(read: Callable[[str], bytes], registry: str | None) -> list[str] | None:
    """The paths ``registry`` lists, in ``<File>`` order, or None when it cannot be read."""
    if registry is None:
        return None
    try:
        data = read(registry)
    except (FileNotFoundError, KeyError):
        return None
    root, _warnings = xml_tolerant.parse_bytes(data)
    paths = []
    for entry in root.children:
        name = (entry.text or "").strip()
        if entry.tag.upper() == "FILE" and name:
            paths.append(("DATA/XML/" + name.replace("\\", "/")).upper())
    return paths


def load_definitions(read: Callable[[str], bytes],
                     list_xml: Callable[[], Iterable[str]], *,
                     registry: str | None = GAME_OBJECT_FILES) -> dict[str, Node]:
    """Index named direct root children of the registered GameObject files.

    Follows the engine's GameObject registry, as TED-Edit's shared parse
    does (tededit/definitions.py): when ``read(registry)`` succeeds, only the
    files that DATA/XML/GAMEOBJECTFILES.XML lists define types, in ``<File>``
    order (each entry becomes ``DATA/XML/<entry>``, backslashes as slashes,
    upper-cased), a file listed twice is read once, and a listed file that
    ``read`` cannot supply (FileNotFoundError or KeyError) is skipped. An
    unlisted file defines nothing. When the registry cannot be read, or
    ``registry`` is None, every path ``list_xml()`` returns counts, in
    listing order. Either way the first definition of a NAME wins
    (Variant_Of_Existing_Type included).

    ``list_xml()`` supplies game paths for the fallback; for GameData pass
    ``lambda: game.list('DATA/XML/*.XML')``. It is not called when the
    registry is read. XML dialect repairs use the existing tolerant reader.
    """
    paths = _registered_paths(read, registry)
    registered = paths is not None
    if not registered:
        paths = list(list_xml())
    definitions = {}
    seen = set()
    for path in paths:
        if path.upper() in seen:
            continue        # listed again: its names are registered already
        seen.add(path.upper())
        try:
            data = read(path)
        except (FileNotFoundError, KeyError):
            if not registered:
                raise
            continue        # listed but not supplied: skipped
        root, _warnings = xml_tolerant.parse_bytes(data)
        for element in root.children:
            name = next((value for key, value in element.attrib.items()
                         if key.upper() == "NAME"), None)
            if name:
                definitions.setdefault(name.upper(), element)
    return definitions


def load_factions(read: Callable[[str], bytes]) -> list[str]:
    """Read FACTIONFILES.XML and its files in declared element order."""
    root, _warnings = xml_tolerant.parse_bytes(read("DATA/XML/FACTIONFILES.XML"))
    factions = []
    for entry in root.children:
        path = entry.text.strip().replace("\\", "/")
        if not path:
            continue
        if not path.upper().startswith("DATA/"):
            path = "DATA/XML/" + path
        faction_root, _warnings = xml_tolerant.parse_bytes(read(path))
        for element in faction_root.children:
            if element.tag.upper() != "FACTION":
                continue
            name = next((value for key, value in element.attrib.items()
                         if key.upper() == "NAME"), None)
            if name:
                factions.append(name)
    return factions


def fresh_template(definitions: Mapping[str, Node], factions: list[str],
                   type_name: str, kind: str) -> ted_templates.Template:
    """Resolve XML facts and construct a template for an arbitrary type."""
    facts = type_facts(definitions, factions, type_name, kind)
    record = fresh_record(facts.name, owner=facts.owner, abilities=facts.abilities,
                          behaviours=facts.behaviours)
    return ted_templates.Template(facts.name, kind, record, facts.team_entry)

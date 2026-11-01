"""Gameplay markers (Phase 7 W6): the Team_NN name rules, the classification
of a map's gameplay objects and the marker report the Gameplay panel and
Check map's C5 show. Qt-free.

Classification (spec W6), in this order:

- Start: the type name is ``Team_NN_Base_Position_Marker`` (case-insensitive).
  OBSERVED (kernel): save regenerates the start positions (root c:3) from
  consecutive ``TEAM_%02d_BASE_POSITION_MARKER`` objects, the first of each
  type in list order, stopping at the first gap (``ted_base_positions``).
- Team family: any other ``Team_NN_<kind>`` type, grouped under team NN.
- Reinforcement point: the name starts ``REINFORCEMENT_POINT`` (every one of
  the kernel's ``TEAM_ASSIGNABLE_CLASSES`` reinforcement classes does); what
  the engine does with one by type is THEORY (E4).
- Build pad: the record carries a Starting Object leaf (0x476).
- Capture point: the type's behaviours (game XML) contain ``CAPTURE_POINT``.

Without the game XML only the name and pad rules apply (no behaviours, no
faction list), and the report says so in ``notes``.

Space maps (Phase 8 M9, X9 and E12) have their own rule list, first match
wins, names case-insensitive and whole:

1. Start: a Team_NN base marker, or ``Skirmish_(Rebel|Empire|Underworld)_
   Star_Base_1`` (the EaW layout's starbases).
2. Mining facility: ``Mineral_Extractor_Pad``, or a type whose Text_ID is
   TEXT_ASTEROID_MINING_FACILITY (a mod's mining type); before the pad rule.
3. Spawn or entry point: ``Team_NN_Spawn_Point_Marker``,
   ``Player_N_Spawn_Point_Marker`` or ``Attacker Entry Position``.
4. Defender setup: ``Defending Forces Position``.
5. Planet structure slot: ``Space Station Position``, ``Orbital Special
   Structure Position`` or ``Death_Star_Position``.
6. Team family: any other Team_NN type (``Team_NN_Space_Station`` is the
   start's station slot).
7. Build pad, 8. Capture point, as on land.

There is no reinforcement point on space: no shipped space map places one.
This module is the only one that matches marker names; every reader (the
Gameplay panel, Check map's C5, the balance report) reads its report, and
the opening cameras (tactical.openings) read ``start_markers``, which
matches by type CRC in object order.
"""

from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
import re

TEAM_PATTERN = re.compile(r"^Team_(\d\d)_", re.IGNORECASE)
START_PATTERN = re.compile(r"^Team_(\d\d)_Base_Position_Marker$", re.IGNORECASE)
REINFORCEMENT_PREFIX = "REINFORCEMENT_POINT"
CAPTURE_BEHAVIOUR = "CAPTURE_POINT"
SPACE_START_PATTERN = re.compile(r"^Skirmish_(Rebel|Empire|Underworld)_Star_Base_1$", re.IGNORECASE)
MINING_NAME = "MINERAL_EXTRACTOR_PAD"
MINING_TEXT_ID = "TEXT_ASTEROID_MINING_FACILITY"
TEAM_SPAWN_PATTERN = re.compile(r"^Team_(\d\d)_Spawn_Point_Marker$", re.IGNORECASE)
PLAYER_SPAWN_PATTERN = re.compile(r"^Player_\d_Spawn_Point_Marker$", re.IGNORECASE)
ENTRY_NAME = "ATTACKER ENTRY POSITION"
DEFENDER_NAME = "DEFENDING FORCES POSITION"
SLOT_NAMES = frozenset(("SPACE STATION POSITION", "ORBITAL SPECIAL STRUCTURE POSITION", "DEATH_STAR_POSITION"))
TEAM_STATION_PATTERN = re.compile(r"^Team_(\d\d)_Space_Station$", re.IGNORECASE)
SPACE_REINFORCEMENT_NOTE = ("Space maps have no reinforcement point markers: no shipped space map places one "
                            "(E12); where space reinforcements arrive is THEORY")


def team_of(name):
    """The team of a ``Team_NN_<kind>`` type name (case-insensitive), or None."""
    match = TEAM_PATTERN.match(name or "")
    return int(match.group(1)) if match else None


def team_type(name, team):
    """``name`` with its Team_NN prefix renumbered to ``team``; the prefix
    keeps its original case."""
    match = TEAM_PATTERN.match(name)
    if match is None:
        raise ValueError(f"{name} is not a Team_NN type")
    if not 0 <= int(team) <= 99:
        raise ValueError("team must be 00 to 99")
    return f"{name[:match.start(1)]}{int(team):02d}{name[match.end(1):]}"


class Kind(str, Enum):
    START = "start"
    TEAM = "team"
    REINFORCEMENT = "reinforcement"
    PAD = "pad"
    CAPTURE = "capture"
    # Space (M9, E12).
    SPAWN = "spawn"
    DEFENDER = "defender"
    SLOT = "slot"
    MINING = "mining"


LAND_KINDS = (Kind.START, Kind.TEAM, Kind.REINFORCEMENT, Kind.PAD, Kind.CAPTURE)
SPACE_KINDS = (Kind.START, Kind.SPAWN, Kind.DEFENDER, Kind.SLOT, Kind.MINING, Kind.TEAM, Kind.PAD, Kind.CAPTURE)


def kinds_for(map_kind):
    """The kinds a map of ``map_kind`` can hold, in the panel's order."""
    return SPACE_KINDS if map_kind == "space" else LAND_KINDS


KIND_LABELS = {Kind.START: "Start", Kind.TEAM: "Team family", Kind.REINFORCEMENT: "Reinforcement point",
               Kind.PAD: "Build pad", Kind.CAPTURE: "Capture point",
               Kind.SPAWN: "Spawn or entry point", Kind.DEFENDER: "Defender setup",
               Kind.SLOT: "Planet structure slot", Kind.MINING: "Mining facility"}
# The spec's tag for each rule (W6 classification table; E12 for space).
KIND_CONFIDENCE = {Kind.START: "OBSERVED (kernel)", Kind.TEAM: "OBSERVED",
                   Kind.REINFORCEMENT: "OBSERVED; behaviour THEORY (E4)",
                   Kind.PAD: "OBSERVED", Kind.CAPTURE: "OBSERVED",
                   Kind.SPAWN: "OBSERVED (E12); arrival THEORY", Kind.DEFENDER: "OBSERVED (E12)",
                   Kind.SLOT: "OBSERVED (E12)", Kind.MINING: "OBSERVED (E12)"}
# Warning codes (Decision 13; M9 Decision 1 for space) and their confidence.
WARNING_CONFIDENCE = {"start-gap": "OBSERVED", "start-duplicate": "OBSERVED", "player-count": "OBSERVED (E3)",
                      "owner-past-factions": "OBSERVED", "outside-bounds": "OBSERVED",
                      "team-station": "OBSERVED", "team-spawn": "OBSERVED", "spawn-without-start": "OBSERVED",
                      "arrival-blocked": "OBSERVED (XML flag); pathing THEORY (E10)",
                      "arrival-damaging": "OBSERVED (XML flag); effect THEORY (E10)"}


def classify(name: str, behaviours: frozenset, is_pad: bool, map_kind="land", text_id=None):
    """The gameplay Kind of an object, or None (first rule wins): the spec
    W6 table on land, Decision 1's list on space (``text_id`` is read only
    there)."""
    name = name or ""
    if map_kind == "space":
        return _classify_space(name, behaviours, is_pad, text_id)
    if START_PATTERN.match(name):
        return Kind.START
    if team_of(name) is not None:
        return Kind.TEAM
    if name.upper().startswith(REINFORCEMENT_PREFIX):
        return Kind.REINFORCEMENT
    if is_pad:
        return Kind.PAD
    if CAPTURE_BEHAVIOUR in (behaviours or ()):
        return Kind.CAPTURE
    return None


def _classify_space(name, behaviours, is_pad, text_id):
    upper = name.upper()
    if START_PATTERN.match(name) or SPACE_START_PATTERN.match(name):
        return Kind.START
    if upper == MINING_NAME or (text_id or "").strip().upper() == MINING_TEXT_ID:
        return Kind.MINING
    if TEAM_SPAWN_PATTERN.match(name) or PLAYER_SPAWN_PATTERN.match(name) or upper == ENTRY_NAME:
        return Kind.SPAWN
    if upper == DEFENDER_NAME:
        return Kind.DEFENDER
    if upper in SLOT_NAMES:
        return Kind.SLOT
    if team_of(name) is not None:
        return Kind.TEAM
    if is_pad:
        return Kind.PAD
    if CAPTURE_BEHAVIOUR in (behaviours or ()):
        return Kind.CAPTURE
    return None


@dataclass(frozen=True)
class Row:
    objectid: int
    kind: Kind
    name: str
    team: int | None
    owner: int | None
    position: tuple

    @property
    def player(self):
        """The row's group: ("team", NN) when the name has a team, else
        ("owner", owner index or None)."""
        return ("team", self.team) if self.team is not None else ("owner", self.owner)


@dataclass(frozen=True)
class Warning:
    code: str
    message: str
    objectids: tuple
    confidence: str


@dataclass(frozen=True)
class MarkerReport:
    rows: tuple
    teams: dict
    num_players: int | None
    consecutive_starts: int
    warnings: tuple
    notes: tuple = ()
    factions: tuple | None = None
    # M9: the map kind, the arrival guides (space_guides.Guide), the count
    # of objects whose asteroid flags are unknown and the flagged hazards
    # (space_guides.Hazard, every object's, hidden ones too), on space.
    kind: str = "land"
    guides: tuple = ()
    hazards_unknown: int = 0
    hazards: tuple = ()

    def row(self, objectid):
        return next((r for r in self.rows if r.objectid == objectid), None)


def player_label(player, factions=None):
    kind, value = player
    if kind == "team":
        return f"Team {value:02d}"
    if value is None:
        return "No owner"
    if factions and 0 <= value < len(factions):
        return f"Owner {value} ({factions[value]})"
    return f"Owner {value}"


def player_key(player):
    """Sort key of a group: teams by number, then owners by index, then no owner."""
    kind, value = player
    return (kind != "team", value is None, value if value is not None else 0)


def player_order(rows):
    """The groups of ``rows`` in player_key order."""
    return sorted({row.player for row in rows}, key=player_key)


class TypeTable:
    """Each type's name and behaviours, read once per catalogue: the
    provider's names, its template index and game templates, then the XML
    catalogue's definitions. A type no source names stays unnamed (None)."""

    def __init__(self, provider, kind):
        self.provider, self.kind = provider, kind
        self.xml = getattr(provider, "xml", None)
        self.factions = tuple(self.xml.factions) if self.xml is not None else None
        self._types = {}
        self._space = {}
        self._reverse = None

    def _names(self):
        if self._reverse is None:
            from . import kernel
            crc = kernel.import_kernel_module("crc").eaw_crc32
            reverse = {}
            provider = self.provider
            sources = []
            index = getattr(provider, "index", None)
            if index is not None:
                sources.append(index.templates)
            game = getattr(provider, "game", None) or {}
            if self.kind in game:
                sources.append(game[self.kind].templates)
            if self.xml is not None:
                sources.append(self.xml.definitions)
            for source in sources:
                for name in source:
                    reverse.setdefault(crc(name), name)
            self._reverse = reverse
        return self._reverse

    def _read(self, type_crc):
        """(name, behaviours, Text_ID) of a type: its variant chain is
        walked once for all three."""
        name = (getattr(self.provider, "names", None) or {}).get(type_crc) or self._names().get(type_crc)
        behaviours, text_id = frozenset(), None
        if name and self.xml is not None:
            from . import templates
            synth, chain = templates._type_chain(self.xml, name)
            if chain is not None:
                found = set()
                for tag in ("BEHAVIOR", "LANDBEHAVIOR" if self.kind == "land" else "SPACEBEHAVIOR"):
                    node = synth._nearest(chain, tag)
                    if node is not None:
                        found.update(synth._tokens(node.text or ""))
                behaviours = frozenset(found)
                node = synth._nearest(chain, "TEXT_ID")
                if node is not None:
                    text_id = (node.text or "").strip() or None
        return name, behaviours, text_id

    def catalogue_crcs(self):
        """The CRCs of every type the game XML defines (None without it)."""
        if self.xml is None:
            return None
        if getattr(self, "_xml_crcs", None) is None:
            from . import kernel
            crc = kernel.import_kernel_module("crc").eaw_crc32
            self._xml_crcs = frozenset(crc(name) for name in self.xml.definitions)
        return self._xml_crcs

    def _entry(self, type_crc):
        found = self._types.get(type_crc)
        if found is None:
            found = self._types[type_crc] = self._read(type_crc)
        return found

    def lookup(self, type_crc):
        """(name or None, behaviours) of a type."""
        return self._entry(type_crc)[:2]

    def text_id(self, type_crc):
        """The type's Text_ID along its variant chain (None without the game
        XML, for an unnamed type or without one), read with ``lookup``'s
        chain walk."""
        return self._entry(type_crc)[2]

    def space(self, type_crc):
        """The type's space facts (``space_props.read``), cached per CRC in
        this table (one table per catalogue state and map kind). None
        without the game XML, for an unnamed type or one the XML lacks."""
        if type_crc not in self._space:
            name = self._entry(type_crc)[0]
            props = None
            if name and self.xml is not None:
                from . import space_props
                props = space_props.read(self.xml, name)
            self._space[type_crc] = props
        return self._space[type_crc]


def _bounds(document):
    try:
        bounds = document.playable_bounds()
    except Exception:
        return None
    return bounds


def _num_players(document):
    try:
        return document.num_players()
    except Exception:
        return None


def classify_objects(document, types, pads):
    """Rows for the gameplay objects of ``document``, in list order."""
    rows = []
    map_kind = getattr(document, "kind", "land")
    space = map_kind == "space"
    for obj in document.objects:
        name, behaviours = types.lookup(obj.type_crc)
        if name is None:
            if obj.objectid not in pads:
                continue
            name = f"0x{obj.type_crc:08X}"
        kind = classify(name, behaviours, obj.objectid in pads, map_kind,
                        types.text_id(obj.type_crc) if space else None)
        if kind is None:
            continue
        rows.append(Row(obj.objectid, kind, name, team_of(name), obj.owner,
                        tuple(float(v) for v in obj.position)))
    return rows


_UNREAD = object()


def marker_report(document, provider, *, types=None, pads=None, bounds=_UNREAD, num_players=_UNREAD):
    """The marker report of ``document`` (Decision 13). ``types`` (a
    TypeTable), ``pads``, ``bounds`` and ``num_players`` may be passed
    already read (the panel's idle preparation); they are read here otherwise."""
    kind = getattr(document, "kind", "land")
    types = TypeTable(provider, kind) if types is None else types
    pads = document.pad_ids() if pads is None else pads
    bounds = _bounds(document) if bounds is _UNREAD else bounds
    num_players = _num_players(document) if num_players is _UNREAD else num_players
    rows = classify_objects(document, types, pads)
    report = build_report(rows, factions=types.factions, bounds=bounds, num_players=num_players,
                          xml=types.xml is not None, map_kind=kind)
    if kind == "space":
        report = _arrival(report, document, types, bounds)
    return report


def _arrival(report, document, types, bounds):
    """The arrival guides of a space report (M9 Decision 3): every object
    (hidden ones too, P8-D11) whose type's hazard is blocking or damaging
    is a Hazard; one whose type has no name, no space facts or an unknown
    hazard is counted, never shown clear. Each crossing is a warning naming
    the entry and the crossed objects."""
    from . import space_guides, space_props
    if not any(row.kind is Kind.SPAWN for row in report.rows):
        return report
    hazards, unknown = [], 0
    for obj in document.objects:
        name = types.lookup(obj.type_crc)[0]
        props = types.space(obj.type_crc) if name else None
        kind = space_props.hazard(props)
        if props is None or kind == "unknown":
            unknown += 1
        elif kind in (space_guides.BLOCKING, space_guides.DAMAGING):
            hazards.append(space_guides.Hazard(obj.objectid, name, float(obj.position[0]), float(obj.position[1]),
                                               float(props.radius), kind))
    centre = space_guides.centre_of(bounds, getattr(document, "space_extent", None))
    guides = space_guides.guides(report.rows, hazards, centre)
    by_id = {hazard.objectid: hazard for hazard in hazards}
    label = KIND_LABELS[Kind.SPAWN]
    warnings, notes = list(report.warnings), list(report.notes)
    for guide in guides:
        for code, ids, what, effect in (
                ("arrival-blocked", guide.blocking, ("impassable asteroid object", "impassable asteroid objects"),
                 "impassable by XML; whether pathing goes around is THEORY (E10)"),
                ("arrival-damaging", guide.damaging, ("asteroid field", "asteroid fields"),
                 "damaging, not blocking, until E10 is checked in game")):
            if not ids:
                continue
            names = ", ".join(dict.fromkeys(by_id[oid].name for oid in ids))
            warnings.append(Warning(
                code, f"{label} {guide.objectid}'s arrival line to the centre crosses {len(ids)} "
                      f"{what[len(ids) != 1]} ({names}): {effect}",
                (guide.objectid, *ids), WARNING_CONFIDENCE[code]))
    if unknown == 1:
        notes.append("1 object's asteroid flags are unknown (no game XML for its type, or an unreadable flag): "
                     "the arrival lines may cross it unflagged")
    elif unknown:
        notes.append(f"{unknown} objects' asteroid flags are unknown (no game XML for their types, or an "
                     f"unreadable flag): the arrival lines may cross them unflagged")
    return replace(report, warnings=tuple(warnings), notes=tuple(notes), guides=guides, hazards_unknown=unknown,
                   hazards=tuple(hazards))


def build_report(rows, *, factions, bounds, num_players, xml=True, map_kind="land"):
    """The report of classified rows: the teams, start counts and warnings.
    On space the player count is a THEORY note (ruling Q2), and the
    space layout warnings and notes are added."""
    space = map_kind == "space"
    rows = tuple(rows)
    teams = {}
    for row in rows:
        if row.team is not None:
            teams.setdefault(row.team, []).append(row.objectid)
    teams = {team: tuple(ids) for team, ids in sorted(teams.items())}
    starts = {}
    for row in rows:
        if row.kind is Kind.START and row.team is not None:     # a starbase has no team
            starts.setdefault(row.team, []).append(row.objectid)
    consecutive = 0
    while consecutive in starts:
        consecutive += 1
    warnings, notes = [], []
    for team, ids in sorted(starts.items()):
        if team > consecutive:
            warnings.append(Warning(
                "start-gap",
                f"Team_{team:02d} has a base marker but Team_{consecutive:02d} has none: save writes "
                f"{consecutive} start position{'s' if consecutive != 1 else ''} and stops at the gap",
                tuple(ids), WARNING_CONFIDENCE["start-gap"]))
        if len(ids) > 1:
            warnings.append(Warning(
                "start-duplicate",
                f"Team_{team:02d} has {len(ids)} base markers: save uses the first in the object list",
                tuple(ids), WARNING_CONFIDENCE["start-duplicate"]))
    if space:
        _space_checks(rows, starts, consecutive, num_players, warnings, notes)
    elif num_players is None:
        if starts:
            notes.append("The header has no num_players: the player count is not compared")
    elif num_players != consecutive:
        ids = tuple(oid for team in range(consecutive) for oid in starts[team][:1])
        # E3 (pass55, land skirmish lobby): the lobby lists a map by num_players,
        # not by its markers, opens that many player rows, and lists none below 2.
        if num_players < 2:
            lobby = "the skirmish lobby does not list a map whose num_players is below 2"
        else:
            lobby = f"the skirmish lobby lists it as ({num_players}) and opens {num_players} player rows"
            if num_players > consecutive:
                lobby += "; a game with more seats filled than markers is untested"
        warnings.append(Warning(
            "player-count",
            f"num_players is {num_players} but {consecutive} consecutive base marker"
            f"{'s' if consecutive != 1 else ''} start the map: {lobby} (E3)",
            ids or tuple(oid for ids_ in starts.values() for oid in ids_), WARNING_CONFIDENCE["player-count"]))
    if factions is None:
        notes.append("No game XML: only the name and build-pad rules apply (no capture points, "
                     "no faction list)")
    else:
        past = tuple(row.objectid for row in rows if row.owner is not None and row.owner >= len(factions))
        if past:
            warnings.append(Warning(
                "owner-past-factions",
                f"{len(past)} gameplay object{'s are' if len(past) != 1 else ' is'} owned past the "
                f"{len(factions)} factions of the game data",
                past, WARNING_CONFIDENCE["owner-past-factions"]))
    if bounds is not None:
        (x0, y0), (x1, y1) = bounds
        outside = tuple(row.objectid for row in rows
                        if not (min(x0, x1) <= row.position[0] <= max(x0, x1)
                                and min(y0, y1) <= row.position[1] <= max(y0, y1)))
        if outside:
            warnings.append(Warning(
                "outside-bounds",
                f"{len(outside)} gameplay object{'s lie' if len(outside) != 1 else ' lies'} outside the "
                f"playable bounds", outside, WARNING_CONFIDENCE["outside-bounds"]))
    return MarkerReport(rows, teams, num_players, consecutive, tuple(warnings), tuple(notes),
                        None if factions is None else tuple(factions), "space" if space else "land")


def _space_checks(rows, starts, consecutive, num_players, warnings, notes):
    """The space layout warnings (M9 Decision 1) and the player count note."""
    stations = {match.group(1) for row in rows if (match := TEAM_STATION_PATTERN.match(row.name))}
    spawns = {match.group(1) for row in rows if (match := TEAM_SPAWN_PATTERN.match(row.name))}
    for team, ids in sorted(starts.items()):
        nn = f"{team:02d}"
        if nn not in stations:
            warnings.append(Warning("team-station", f"Team_{nn} has a base marker but no Team_{nn}_Space_Station",
                                    tuple(ids), WARNING_CONFIDENCE["team-station"]))
        if nn not in spawns:
            warnings.append(Warning("team-spawn",
                                    f"Team_{nn} has a base marker but no Team_{nn}_Spawn_Point_Marker",
                                    tuple(ids), WARNING_CONFIDENCE["team-spawn"]))
    starbases = {row.owner for row in rows
                 if row.kind is Kind.START and SPACE_START_PATTERN.match(row.name) and row.owner is not None}
    orphans = {}
    for row in rows:
        # A spawn marker without an owner is grouped under "No owner" and
        # claimed for no starbase: it is never guessed.
        if PLAYER_SPAWN_PATTERN.match(row.name) and row.owner is not None and row.owner not in starbases:
            orphans.setdefault(row.owner, []).append(row.objectid)
    for owner, ids in sorted(orphans.items()):
        many = len(ids) != 1
        warnings.append(Warning(
            "spawn-without-start",
            f"{len(ids)} Player_K spawn marker{'s are' if many else ' is'} owned by owner {owner}, "
            f"which has no starbase", tuple(ids), WARNING_CONFIDENCE["spawn-without-start"]))
    # The space start count: the consecutive Team_NN base markers when the
    # map has any, else the starbases' distinct owners. E3 was measured on
    # land, so a difference is a THEORY note, not a warning (ruling Q2).
    count = consecutive if starts else len(starbases)
    if num_players is None:
        if starts or starbases:
            notes.append("The header has no num_players: the player count is not compared")
    elif num_players != count and (starts or starbases):     # no note on a map without space starts (GC)
        notes.append(f"num_players is {num_players} but the map has {count} space start{'s' if count != 1 else ''} "
                     f"(THEORY on space: the lobby rule E3 was measured on land)")
    notes.append(SPACE_REINFORCEMENT_NOTE)


# Start markers for the opening cameras (Phase 8 M11, X11 and E9). They are
# matched by type CRC in object order: never by a name a provider, the
# catalogue or the game XML gives, and never in object-id order.

@dataclass(frozen=True)
class MarkerAt:
    """One marker: its index in ``document.objects``, its id and its x/y."""

    index: int
    objectid: int
    x: float
    y: float


@dataclass(frozen=True)
class StartMarkers:
    """One start: ``key`` "team:NN" or "owner:K", ``layout`` "team" or
    "eaw", ``start`` its base marker or starbase and ``spawns`` its spawn
    markers, both in index order; ``campaign`` when the map holds a
    campaign marker (Attacker Entry Position, Defending Forces Position)."""

    key: str
    label: str
    layout: str
    start: MarkerAt
    spawns: tuple
    campaign: bool


_STARBASE_NAMES = ("Skirmish_Rebel_Star_Base_1", "Skirmish_Empire_Star_Base_1", "Skirmish_Underworld_Star_Base_1")


@lru_cache(maxsize=1)
def _marker_crcs():
    """eaw_crc32 of each canonical marker name -> (role, detail): ("base", NN),
    ("spawn", NN), ("player", N), ("starbase", name) or ("campaign", name)."""
    from . import kernel
    crc = kernel.import_kernel_module("crc").eaw_crc32
    table = {}
    for nn in range(100):
        table[crc(f"Team_{nn:02d}_Base_Position_Marker")] = ("base", nn)
        table[crc(f"Team_{nn:02d}_Spawn_Point_Marker")] = ("spawn", nn)
    for player in range(10):
        table[crc(f"Player_{player}_Spawn_Point_Marker")] = ("player", player)
    for name in _STARBASE_NAMES:
        table[crc(name)] = ("starbase", name)
    for name in ("Attacker Entry Position", "Defending Forces Position"):
        table[crc(name)] = ("campaign", name)
    return table


def start_markers(document) -> tuple:
    """The map's starts for the opening cameras, from one pass over
    ``document.objects``: the team layout (a Team_NN base marker; the first
    in index order is the start), else the EaW layout, the layout of maps
    with no Team_NN base marker (one entry per starbase owner; its Player_N
    spawn markers are those with that owner, and a marker with no owner is
    never claimed): a map holding both lists each start once. A team with
    spawn markers but no base marker is not a start."""
    crcs = _marker_crcs()
    bases, team_spawns, starbases, player_spawns = {}, {}, {}, {}
    campaign = False
    for index, obj in enumerate(document.objects):
        role = crcs.get(obj.type_crc)
        if role is None:
            continue
        kind, detail = role
        if kind == "campaign":
            campaign = True
            continue
        marker = MarkerAt(index, int(obj.objectid), float(obj.position[0]), float(obj.position[1]))
        if kind == "base":
            bases.setdefault(detail, marker)
        elif kind == "spawn":
            team_spawns.setdefault(detail, []).append(marker)
        elif obj.owner is None:
            continue  # an unowned starbase or player spawn belongs to no start
        elif kind == "starbase":
            starbases.setdefault(obj.owner, (marker, detail))
        else:
            player_spawns.setdefault(obj.owner, []).append(marker)
    if bases:
        return tuple(StartMarkers(f"team:{nn:02d}", f"Team {nn:02d}", "team", bases[nn],
                                  tuple(team_spawns.get(nn, ())), campaign) for nn in sorted(bases))
    entries = [StartMarkers(f"owner:{owner}", f"Owner {owner} ({starbases[owner][1]})", "eaw",
                             starbases[owner][0], tuple(player_spawns.get(owner, ())), campaign)
                for owner in sorted(starbases)]
    return tuple(entries)

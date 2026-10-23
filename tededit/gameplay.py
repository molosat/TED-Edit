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
"""

from dataclasses import dataclass
from enum import Enum
import re

TEAM_PATTERN = re.compile(r"^Team_(\d\d)_", re.IGNORECASE)
START_PATTERN = re.compile(r"^Team_(\d\d)_Base_Position_Marker$", re.IGNORECASE)
REINFORCEMENT_PREFIX = "REINFORCEMENT_POINT"
CAPTURE_BEHAVIOUR = "CAPTURE_POINT"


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


KIND_LABELS = {Kind.START: "Start", Kind.TEAM: "Team family", Kind.REINFORCEMENT: "Reinforcement point",
               Kind.PAD: "Build pad", Kind.CAPTURE: "Capture point"}
# The spec's tag for each rule (W6 classification table).
KIND_CONFIDENCE = {Kind.START: "OBSERVED (kernel)", Kind.TEAM: "OBSERVED",
                   Kind.REINFORCEMENT: "OBSERVED; behaviour THEORY (E4)",
                   Kind.PAD: "OBSERVED", Kind.CAPTURE: "OBSERVED"}
# Warning codes (Decision 13) and their confidence.
WARNING_CONFIDENCE = {"start-gap": "OBSERVED", "start-duplicate": "OBSERVED", "player-count": "OBSERVED (E3)",
                      "owner-past-factions": "OBSERVED", "outside-bounds": "OBSERVED"}


def classify(name: str, behaviours: frozenset, is_pad: bool):
    """The gameplay Kind of an object, or None (spec W6 table, first rule wins)."""
    name = name or ""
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
        name = (getattr(self.provider, "names", None) or {}).get(type_crc) or self._names().get(type_crc)
        behaviours = frozenset()
        if name and self.xml is not None:
            from . import kernel
            synth = kernel.import_kernel_module("ted_object_synth")
            try:
                chain = synth._type_chain(self.xml.definitions, name)
            except (KeyError, ValueError):
                chain = None
            if chain is not None:
                found = set()
                for tag in ("BEHAVIOR", "LANDBEHAVIOR" if self.kind == "land" else "SPACEBEHAVIOR"):
                    node = synth._nearest(chain, tag)
                    if node is not None:
                        found.update(synth._tokens(node.text or ""))
                behaviours = frozenset(found)
        return name, behaviours

    def catalogue_crcs(self):
        """The CRCs of every type the game XML defines (None without it)."""
        if self.xml is None:
            return None
        if getattr(self, "_xml_crcs", None) is None:
            from . import kernel
            crc = kernel.import_kernel_module("crc").eaw_crc32
            self._xml_crcs = frozenset(crc(name) for name in self.xml.definitions)
        return self._xml_crcs

    def lookup(self, type_crc):
        """(name or None, behaviours) of a type."""
        found = self._types.get(type_crc)
        if found is None:
            found = self._types[type_crc] = self._read(type_crc)
        return found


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
    for obj in document.objects:
        name, behaviours = types.lookup(obj.type_crc)
        if name is None:
            if obj.objectid not in pads:
                continue
            name = f"0x{obj.type_crc:08X}"
        kind = classify(name, behaviours, obj.objectid in pads)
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
    return build_report(rows, factions=types.factions, bounds=bounds, num_players=num_players,
                        xml=types.xml is not None)


def build_report(rows, *, factions, bounds, num_players, xml=True):
    """The report of classified rows: the teams, start counts and warnings."""
    rows = tuple(rows)
    teams = {}
    for row in rows:
        if row.team is not None:
            teams.setdefault(row.team, []).append(row.objectid)
    teams = {team: tuple(ids) for team, ids in sorted(teams.items())}
    starts = {}
    for row in rows:
        if row.kind is Kind.START:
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
    if num_players is None:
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
                        None if factions is None else tuple(factions))

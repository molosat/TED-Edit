"""Gameplay markers (Phase 7 W6): the Team_NN name rules, the classification
of a map's gameplay objects and the marker report the Gameplay panel and
Check map's C5 show. Qt-free.

Classification (spec W6), in this order:

- Start: the type name is ``Team_NN_Base_Position_Marker`` (case-insensitive).
  OBSERVED (kernel): save regenerates the start positions (root c:3) from
  consecutive ``TEAM_%02d_BASE_POSITION_MARKER`` objects, the first of each
  type in list order, stopping at the first gap (``ted_base_positions``).
- Reinforcement point (Team): ``Team_NN_Reinforcement_Point*``, the team's
  reinforcement point, grouped under team NN (ruling G4, E4: FoC
  places its faction points only through this marker).
- Team family: any other ``Team_NN_<kind>`` type, grouped under team NN.
- Reinforcement point: the name starts ``REINFORCEMENT_POINT`` (every one of
  the kernel's ``TEAM_ASSIGNABLE_CLASSES`` reinforcement classes does).
  OBSERVED in game (E4): the generic and Plus2_Cap points are capturable, a
  placed faction point is not, and the Team marker is the team's own point at
  start for Rebel, Empire and Consortium players; an enemy team's point did
  not change hands with six squads on it for 60 s. In-game session 2: a unit
  dragged from the reinforcement palette lands only within about 250 of an
  owned point (a hero dropped at the edge landed 245 +- 10 from it, OBSERVED).
  Session 3: with the generic and Plus2_Cap points both held the Unit
  Capacity cap stayed 9, and at 9/9 a bought 10th company could not be
  dropped, so a captured point adds no unit capacity in FoC land skirmish
  (OBSERVED).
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

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
import math
import re
from typing import TYPE_CHECKING, Any

from .templates import BROWSER_SOURCE_PREFERENCE, TemplateChoice

from . import kernel

if TYPE_CHECKING:
    from .templates import TemplateProvider

TEAM_PATTERN = re.compile(r"^Team_(\d\d)_", re.IGNORECASE)
START_PATTERN = re.compile(r"^Team_(\d\d)_Base_Position_Marker$", re.IGNORECASE)
REINFORCEMENT_PREFIX = "REINFORCEMENT_POINT"
TEAM_REINFORCEMENT_PATTERN = re.compile(r"^Team_\d\d_Reinforcement_Point", re.IGNORECASE)
CAPTURE_BEHAVIOUR = "CAPTURE_POINT"
STARTING_OBJECT_CHUNK_ID = 0x476
SPACE_START_PATTERN = re.compile(r"^Skirmish_(Rebel|Empire|Underworld)_Star_Base_1$", re.IGNORECASE)
MINING_NAME = "MINERAL_EXTRACTOR_PAD"
MINING_TEXT_ID = "TEXT_ASTEROID_MINING_FACILITY"
TEAM_SPAWN_PATTERN = re.compile(r"^Team_(\d\d)_Spawn_Point_Marker$", re.IGNORECASE)
TEAM_SPAWN_TYPE_NAME = "Team_NN_Spawn_Point_Marker"
PLAYER_SPAWN_PATTERN = re.compile(r"^Player_\d_Spawn_Point_Marker$", re.IGNORECASE)
ENTRY_NAME = "ATTACKER ENTRY POSITION"
DEFENDER_NAME = "DEFENDING FORCES POSITION"
GC_MARKER_TYPES: Mapping[str, str] = {
    "base_shield": "Base Shield Structure Position",
    "power_generator": "Power Generator Structure Position",
    "in_base_special": "In Base Special Structure Position",
    "out_base_special": "Out Base Special Structure Position",
    "turbolaser": "Turbolaser Structure Position",
    "garrison": "Garrison Position",
    "defender_position": "Defending Forces Position",
    "bunker": "Garrison_Bunker_Capturable",
    "build_pad": "Skirmish_Build_Pad",
    "retreat": "Land Defender Retreat Marker",
    "bombing_run": "In_Game_Bombing_Run_Marker",
}
REINFORCEMENT_CAP_TYPES: tuple[str, ...] = (
    "Reinforcement_Point_Plus2_Cap",
    "Reinforcement_Point_Plus3_Cap",
    "Reinforcement_Point_Plus4_Cap",
    "Reinforcement_Point_Plus5_Cap",
)
SLOT_NAMES = frozenset(("SPACE STATION POSITION", "ORBITAL SPECIAL STRUCTURE POSITION", "DEATH_STAR_POSITION"))
TEAM_STATION_PATTERN = re.compile(r"^Team_(\d\d)_Space_Station$", re.IGNORECASE)
SPACE_REINFORCEMENT_NOTE = ("Space maps have no reinforcement point markers: no shipped space map places one "
                            "(E12). The game refused arrival within about 2000 of an enemy station and 800 of "
                            "a merchant dock, and allowed it in open space, over an asteroid field and beside a "
                            "rock (OBSERVED, E12, one FoC space skirmish)")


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
                   Kind.REINFORCEMENT: ("OBSERVED; capture, Team ownership at start for Rebel, Empire and "
                                        "Consortium, and a drop radius of about 250, OBSERVED (E4); no unit capacity "
                                        "added, OBSERVED (session 3, FoC land)"),
                   Kind.PAD: "OBSERVED", Kind.CAPTURE: "OBSERVED",
                   Kind.SPAWN: "OBSERVED (E12)", Kind.DEFENDER: "OBSERVED (E12)",
                   Kind.SLOT: "OBSERVED (E12)", Kind.MINING: "OBSERVED (E12)"}
# A Team base marker without a Team_NN reinforcement point (land); Check map C5 and the agent blockers read it.
TEAM_REINFORCEMENT_CODE = "team-reinforcement"
# Warning codes (Decision 13; M9 Decision 1 for space) and their confidence.
WARNING_CONFIDENCE = {"start-gap": "OBSERVED", "start-duplicate": "OBSERVED", "player-count": "OBSERVED (E3)",
                      "owner-past-factions": "OBSERVED", "outside-bounds": "OBSERVED",
                      "team-station": "OBSERVED", "team-spawn": "OBSERVED", "spawn-without-start": "OBSERVED",
                      # an earlier run (FoC land skirmish, two agent maps without one): unit cap 0/0, and nothing bought
                      # could be dropped until the team captured a neutral reinforcement point.
                      TEAM_REINFORCEMENT_CODE: "OBSERVED (FoC land skirmish)",
                      "arrival-blocked": ("OBSERVED in FoC (XML flag; ships went round rocks at z 0, "
                                          "-140, -1140 and a fake field at z 0, E10)"),
                      "arrival-damaging": ("OBSERVED in FoC (XML flag; passable; damages "
                                           "ASTEROID_FIELD_DAMAGE ships while they move, E10)"),
                      # The owner warnings (ruling G1, 2026-11-01): E2 a and b, FoC land skirmish.
                      "team-owner": "OBSERVED (E2 a)", "team-spawn-owner": "OBSERVED (E2 a)",
                      "faction-start-object": "OBSERVED (E2 b)",
                      # An EaW-layout start with no Player_0 marker of its owner (E2 c, EaW land skirmish,
                      # in-game session 2): no starting units, the stored map camera.
                      "eaw-player-0": "OBSERVED (E2 c)"}
# E2 a was run on land: on space the Team owner warnings are THEORY. Session 3 (2026-11-03) could not build
# a space test map: TED-Edit's owner field is land-only, and Replace type refuses because the space marker
# cannot hold an owner.
SPACE_OWNER_CONFIDENCE = "THEORY on space (E2 a was run on land; TED-Edit cannot set a space owner to test it)"
SPACE_OWNER_SAID = "THEORY on space: E2 a was run on land, and TED-Edit cannot set a space owner to test it"
# E2 a made every spawn marker of the team non-Neutral; sessions 1 (2026-11-02) and 3 (2026-11-03, twice)
# ran one Empire marker first in file order and two Neutral after it: the team still got starting units,
# and in session 3 they and the opening camera were at the last Neutral marker, none at the other two.
MIXED_SPAWN_CONFIDENCE = ("partly OBSERVED (E2, sessions 1 and 3: the team still gets starting units; with an "
                          "Empire marker first in file order and two Neutral after it they arrived at the last "
                          "Neutral one and the Empire one went unused; other layouts THEORY)")
# E2 a owned the markers by the other side (Empire on a Rebel team); session 1 (2026-11-02) by the team's
# own faction (Rebel), with the same result.
OWNER_SPLIT = "OBSERVED (E2 a), whichever faction owns it"
OWNER_SPLIT_SAID = "OBSERVED, E2 a, whichever faction owns it"
# E2 ran on skirmish maps: on a FoC-layout campaign map the owner warnings are THEORY.
CAMPAIGN_OWNER_CONFIDENCE = "THEORY on a campaign map (E2 was run on skirmish maps)"
# E2 b: the faction-owned skirmish build pad's area was fogged; reinforcement points and the bunker pad were seen.
# Session 3 (2026-11-03): two TED-Edit copies of a shipped Skirmish_Build_Pad, one Rebel-owned and one Neutral,
# both failed to appear, near the edge of the player's sight (the type hides when fogged); as the Neutral one
# failed too, the copies or the fog, not the owner, may be at fault.
BUILD_PAD_CONFIDENCE = ("THEORY (E2 b: the faction-owned build pad's area was fogged; session 3: copied pads at the "
                        "edge of sight did not appear, Neutral or Rebel-owned)")
BUNKER_PAD_NAME = "BUNKER_PAD"
OWNER_CODES = ("team-owner", "team-spawn-owner", "faction-start-object", "eaw-player-0")
# E2 c was run on EaW land skirmish maps; session 3 (2026-11-03) on EaW space Hoth with the Rebel Player_0
# marker deleted: the Rebel station with no starting fleet, the opening at the stored map camera. On a
# campaign map the EaW-layout warning is THEORY.
EAW_SPACE_CONFIDENCE = "OBSERVED (E2 c; on space, session 3, EaW space skirmish)"
EAW_CAMPAIGN_CONFIDENCE = "THEORY on a campaign map (E2 c was run on skirmish maps)"
# Session 2 never placed a marker at a non-finite position (a corrupt record).
EAW_CORRUPT_CONFIDENCE = "THEORY (its Player_0 markers' positions are not finite; never tested in game)"
# What an EaW start's fallback anchor is, as the messages name it.
START_NOUNS = {"point": "reinforcement point", "spawn": "spawn marker", "starbase": "starbase", "base": "base marker"}


@dataclass(frozen=True)
class EawNoUnits:
    """An EaW-layout start whose owner owns no finite Player_0 spawn marker
    (``eaw_no_units``): ``why`` its reason, ``said`` and ``confidence`` the
    no-starting-units label, ``placement`` where its opening goes ("camera"
    for the stored map camera, the start's role for its start object, ""
    for nowhere) and ``placement_theory`` the THEORY reasons of that place
    (the one rule the eaw-player-0 warning and ``tactical.openings``
    share)."""

    why: str
    said: str
    confidence: str
    placement: str
    placement_theory: tuple


def eaw_no_units(entry, *, space, has_camera):
    """The no-units fallback of an EaW-layout ``entry`` (a StartMarkers),
    or None when its owner owns a finite Player_0 spawn marker. E2 c
    (in-game session 2, EaW land skirmish; session 3, EaW space skirmish):
    no starting units and the stored map camera, OBSERVED; THEORY on a
    campaign map, land or space, and when the markers exist with non-finite
    positions (never tested). With no stored camera the opening falls back
    to the start object (THEORY)."""
    finite = lambda m: math.isfinite(m.x) and math.isfinite(m.y)  # noqa: E731
    if any(finite(m) for m in entry.spawns):
        return None
    corrupt = bool(entry.spawns)
    why = "no finite Player_0 spawn marker" if corrupt else "no Player_0 spawn marker"
    if corrupt:
        said, confidence = ("THEORY: its Player_0 markers' positions are not finite, never tested in game",
                            EAW_CORRUPT_CONFIDENCE)
    elif entry.campaign:
        # Before space: E2 c and session 3 both ran skirmish maps, so a space campaign map is THEORY too.
        said, confidence = "THEORY on a campaign map: E2 c was run on skirmish maps", EAW_CAMPAIGN_CONFIDENCE
    elif space:
        said, confidence = "OBSERVED, E2 c; on space, session 3", EAW_SPACE_CONFIDENCE
    else:
        said, confidence = "OBSERVED, E2 c", WARNING_CONFIDENCE["eaw-player-0"]
    theory = []
    if corrupt:
        theory.append("Player_0 marker positions not finite, untested")
    if has_camera:
        placement = "camera"
    elif finite(entry.start):
        placement = entry.start_role
        theory.append(f"{why} and no stored map camera, {START_NOUNS[placement]} used")
    else:
        placement = ""
    return EawNoUnits(why, said, confidence, placement, tuple(theory))


def neutral_index(factions):
    """The index of the faction named Neutral (case-insensitive), or None
    without a faction list or without one so named."""
    return next((index for index, name in enumerate(factions or ()) if str(name).casefold() == "neutral"), None)


def spawn_usable(owner, neutral):
    """Whether a Team spawn marker owned by ``owner`` starts its team (E2 a,
    OBSERVED in game: a non-Neutral Team_NN_Spawn_Point_Marker is not used).
    With ``neutral`` None (no faction list, or none named Neutral) and for a
    marker with no owner the owner is not judged: the marker is usable. The
    one rule the owner warnings and ``tactical.openings`` read."""
    return neutral is None or owner is None or owner == neutral


def classify(name: str, behaviours: frozenset, is_pad: bool, map_kind="land", text_id=None):
    """The gameplay Kind of an object, or None (first rule wins): the spec
    W6 table on land, Decision 1's list on space (``text_id`` is read only
    there)."""
    name = name or ""
    if map_kind == "space":
        return _classify_space(name, behaviours, is_pad, text_id)
    if START_PATTERN.match(name):
        return Kind.START
    if TEAM_REINFORCEMENT_PATTERN.match(name):
        return Kind.REINFORCEMENT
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
        self._zones: dict[tuple[int | None, str | None], float | None] = {}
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
        walked once for all three. Text_ID is read on space only (the one
        classification that uses it); on land it stays None."""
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
                node = synth._nearest(chain, "TEXT_ID") if self.kind == "space" else None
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
        XML, for an unnamed type, without one, or on land, where nothing
        reads it), read with ``lookup``'s chain walk."""
        return self._entry(type_crc)[2]

    def zone_radius(self, type_crc: int | None, *, tag: str | None = None) -> float | None:
        """The type's zone radius for the given tag or this map kind's default
        (``drop_zones.radius``), cached per CRC and tag; None without the game XML,
        for an unnamed type or one without a readable radius."""
        key: tuple[int | None, str | None] = (type_crc, tag)
        if key not in self._zones:
            name: str | None = self._entry(type_crc)[0]
            value: float | None = None
            if name and self.xml is not None:
                from . import drop_zones
                value = drop_zones.radius(self.xml, name, self.kind, tag)
            self._zones[key] = value
        return self._zones[key]

    def capture_radius(self, type_crc: int | None) -> float | None:
        from .drop_zones import CAPTURE_TAG

        return self.zone_radius(type_crc, tag=CAPTURE_TAG)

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
                          xml=types.xml is not None, map_kind=kind, campaign=campaign_map(document),
                          starts=start_markers(document, types.factions), has_camera=_has_camera(document))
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
                 "impassable: in FoC, ships went round rocks at z 0, -140 and -1140 and a fake field at z 0, "
                 "outside the obstacle radius (E10)"),
                ("arrival-damaging", guide.damaging, ("asteroid field", "asteroid fields"),
                 "not blocking (a corvette crossed one in FoC); in FoC a Nebulon-B (ASTEROID_FIELD_DAMAGE) lost "
                 "shield and hull only while moving inside one and was routed round it (E10)")):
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


def _has_camera(document):
    from . import tactical
    return tactical.map_target(document) is not None


def build_report(rows, *, factions, bounds, num_players, xml=True, map_kind="land", campaign=False, starts=(),
                 has_camera=False):
    """The report of classified rows: the teams, start counts and warnings.
    On space the player count is a THEORY note (ruling Q2), and the
    space layout warnings and notes are added. ``campaign`` (the map holds a
    campaign marker, ``campaign_map``) makes the owner warnings THEORY.
    ``starts`` (``start_markers``'s entries) add the EaW-layout warning and,
    on land, the note listing the EaW starts; ``has_camera`` (the map stores
    a camera target) decides where that warning says the opening goes."""
    space = map_kind == "space"
    rows, entries = tuple(rows), tuple(starts)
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
        neutral = neutral_index(factions)
        if starts and neutral is not None:
            # The team layout (a Team base marker) is FoC's, as start_markers decides; the EaW
            # layout's faction-owned pads and points start held (E2 c, EaW land): no owner warning
            # for them; _eaw_starts warns on a start without a Player_0 marker.
            _owner_warnings(rows, tuple(factions), neutral, space, warnings, campaign)
    _eaw_starts(entries, space, has_camera, warnings, notes)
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


def find_team_reinforcement_gaps(report: MarkerReport) -> tuple[Warning, ...]:
    """Land: one warning per team whose Team base marker has no Team_NN reinforcement point beside it. At game start
    that point is the team's only drop point and its unit cap; every team of the 24 shipped land skirmish maps has
    one. Kept out of ``report.warnings`` so the Gameplay panel's warning list is unchanged; Check map C5 and the
    agent blockers add it."""
    if report.kind != "land":
        return ()
    teams_with_point: set[int] = {row.team for row in report.rows
                                  if row.team is not None and TEAM_REINFORCEMENT_PATTERN.match(row.name)}
    starts: dict[int, list[int]] = {}
    for row in report.rows:
        if row.kind is Kind.START and row.team is not None and row.team not in teams_with_point:
            starts.setdefault(row.team, []).append(row.objectid)
    return tuple(Warning(
        TEAM_REINFORCEMENT_CODE,
        f"Team_{team:02d} has a base marker but no Team_{team:02d}_Reinforcement_Point: the team starts with "
        f"a unit cap of 0 and can drop nothing it buys until it captures a neutral reinforcement point",
        tuple(ids), WARNING_CONFIDENCE[TEAM_REINFORCEMENT_CODE]) for team, ids in sorted(starts.items()))


def _owner_name(factions, owner):
    return factions[owner] if 0 <= owner < len(factions) else f"owner {owner}"


def _owner_warnings(rows, factions, neutral, space, warnings, campaign=False):
    """The owner warnings of a team-layout map (ruling G1): per team,
    its Team markers owned by a faction (rule 1) and its spawn markers that
    are not usable (rule 2; only spawn markers at a finite position count,
    as for ``tactical.openings``; the warning never says where the opening
    goes: ``tactical.openings`` alone places and labels it, a review);
    on land, each faction-owned
    reinforcement point or pad that is not a Team marker (rule 3). An owner
    past the faction list is the owner-past-factions warning, not rule 1's
    or rule 3's. Every label is THEORY on space and on a campaign map
    (rulings, 2026-11-01)."""
    if space:
        theory, theory_said = SPACE_OWNER_CONFIDENCE, SPACE_OWNER_SAID
    elif campaign:
        theory, theory_said = CAMPAIGN_OWNER_CONFIDENCE, "THEORY on a campaign map: E2 was run on skirmish maps"
    else:
        theory = theory_said = None
    said = theory_said or "OBSERVED, E2 a"
    team_confidence = theory or WARNING_CONFIDENCE["team-owner"]
    owned, spawns = {}, {}
    for row in rows:
        if row.team is None:
            continue
        if TEAM_SPAWN_PATTERN.match(row.name):
            if math.isfinite(row.position[0]) and math.isfinite(row.position[1]):
                spawns.setdefault(row.team, []).append(row)
        elif row.owner is not None and row.owner != neutral and row.owner < len(factions):
            owned.setdefault(row.team, []).append(row)
    for team, found in sorted(owned.items()):
        owners = ", ".join(dict.fromkeys(_owner_name(factions, row.owner) for row in found))
        many = len(found) != 1
        warnings.append(Warning(
            "team-owner",
            f"Team_{team:02d}: {len(found)} Team marker{'s are' if many else ' is'} owned by {owners}, not "
            f"Neutral: shipped maps keep every Team marker Neutral, and in game a faction-owned Team structure "
            f"marker still served its team ({said})",
            tuple(row.objectid for row in found), team_confidence))
    for team, markers in sorted(spawns.items()):
        unused = [row for row in markers if not spawn_usable(row.owner, neutral)]
        if not unused:
            continue
        owners = ", ".join(dict.fromkeys(_owner_name(factions, row.owner) for row in unused))
        if len(unused) == len(markers):
            which = "its spawn marker is" if len(markers) == 1 else f"all {len(markers)} spawn markers are"
            message = (f"Team_{team:02d}: {which} owned by {owners}, not Neutral: the game does not use a "
                       f"non-Neutral spawn marker, so the team gets no starting units "
                       f"({theory_said or OWNER_SPLIT_SAID})")
            confidence = theory or OWNER_SPLIT
        else:
            head = (f"Team_{team:02d}: {len(unused)} of {len(markers)} spawn markers "
                    f"{'is' if len(unused) == 1 else 'are'} owned by {owners}, not Neutral: ")
            if theory_said:
                # Both observations are FoC land skirmish ones; here they are not claimed.
                message = (f"{head}on FoC land skirmish maps the game used none with every spawn marker "
                           f"non-Neutral, and the team still got its starting units with some Neutral "
                           f"({theory_said})")
            else:
                message = (f"{head}with every spawn marker non-Neutral the game used none (OBSERVED, E2 a); with "
                           f"some Neutral the team still got its starting units (OBSERVED, E2, sessions 1 and 3); "
                           f"with an Empire marker first in file order and two Neutral after it they arrived at "
                           f"the last Neutral one and the Empire one went unused (OBSERVED, session 3); other "
                           f"layouts THEORY")
            confidence = theory or MIXED_SPAWN_CONFIDENCE
        warnings.append(Warning("team-spawn-owner", message, tuple(row.objectid for row in unused), confidence))
    if space:
        return
    for row in rows:
        if (row.team is None and row.kind in (Kind.REINFORCEMENT, Kind.PAD) and row.owner is not None
                and row.owner != neutral and row.owner < len(factions)):
            if row.kind is Kind.REINFORCEMENT:
                what, seen = "reinforcement point", True
            else:
                bunker = row.name.upper() == BUNKER_PAD_NAME
                what, seen = ("bunker pad" if bunker else "build pad"), bunker
            if theory:
                confidence, tag = theory, theory_said
            elif seen:
                confidence, tag = WARNING_CONFIDENCE["faction-start-object"], "OBSERVED, E2 b"
            else:
                confidence = BUILD_PAD_CONFIDENCE
                tag = ("THEORY for a build pad: its area was fogged in E2 b, and in session 3 copied pads at the "
                       "edge of sight did not appear, Neutral or Rebel-owned")
            warnings.append(Warning(
                "faction-start-object",
                f"{row.name} ({row.objectid}) is a {what} owned by {_owner_name(factions, row.owner)}, not "
                f"Neutral: on a FoC map a faction-owned reinforcement point or pad is not present at game start "
                f"({tag})", (row.objectid,), confidence))


def _eaw_starts(entries, space, has_camera, warnings, notes):
    """The EaW layout (``start_markers``): each start whose owner owns no
    finite Player_0 spawn marker warns that its player gets no starting
    units (``eaw_no_units``: E2 c, OBSERVED on EaW land skirmish with both
    Rebel markers Neutral or the Rebel Player_0 marker owned by Empire, and
    in session 3 on EaW space skirmish with the Rebel Player_0 marker
    deleted; THEORY on a campaign map and for non-finite markers) and where
    the opening goes, by the same fallback as ``tactical.openings``; an EaW
    land map notes its starts."""
    eaw = [entry for entry in entries if entry.layout == "eaw"]
    if not eaw:
        return
    for entry in eaw:
        fallback = eaw_no_units(entry, space=space, has_camera=has_camera)
        if fallback is None:
            continue
        if fallback.placement == "camera":
            where = "the game opens at the stored map camera"
        elif fallback.placement:
            where = (f"the map stores no camera, so the opening is placed at its "
                     f"{START_NOUNS[fallback.placement]} (THEORY)")
        else:
            where = "no opening can be placed"
        warnings.append(Warning(
            "eaw-player-0",
            f"{entry.label} has {fallback.why} of its own: on the EaW layout its player gets no starting units "
            f"({fallback.said}); {where}", (entry.start.objectid,), fallback.confidence))
    if not space:
        notes.append(f"EaW layout (no Team base marker): {len(eaw)} start{'s' if len(eaw) != 1 else ''} by owner, "
                     f"from Player_0 spawn markers and faction reinforcement points: "
                     + ", ".join(entry.label for entry in eaw))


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
    """One marker: its index in ``document.objects``, its id, its x/y and
    its owner (None when the record has none)."""

    index: int
    objectid: int
    x: float
    y: float
    owner: int | None = None


@dataclass(frozen=True)
class StartMarkers:
    """One start: ``key`` "team:NN" or "owner:K", ``layout`` "team" or
    "eaw", ``start`` its base marker, starbase or (EaW land) start object
    and ``spawns`` its spawn markers, both in index order; ``campaign`` when
    the map holds a campaign marker (Attacker Entry Position, Defending
    Forces Position); ``start_role`` what ``start`` is ("base", "starbase",
    "point" for a faction reinforcement point or "spawn")."""

    key: str
    label: str
    layout: str
    start: MarkerAt
    spawns: tuple
    campaign: bool
    start_role: str = "base"


_STARBASE_NAMES = ("Skirmish_Rebel_Star_Base_1", "Skirmish_Empire_Star_Base_1", "Skirmish_Underworld_Star_Base_1")
# The faction reinforcement points (MARKERS.XML: one faction each). Every shipped EaW land skirmish map
# places one per side, owned by it (Ryloth two for Rebel), and no GC or story land map places one
# (E4 census; a survey of every shipped land map, 2026-11-03).
FACTION_POINT_NAMES = tuple(f"Reinforcement_Point_{faction}{plus}"
                            for faction in ("Rebel", "Empire", "Underworld")
                            for plus in ("", *(f"_Plus{n}_Cap" for n in (1, 2, 3, 4, 5, 10))))


@lru_cache(maxsize=1)
def _marker_crcs():
    """eaw_crc32 of each canonical marker name -> (role, detail): ("base", NN),
    ("spawn", NN), ("player", N), ("starbase", name), ("point", name) or
    ("campaign", name)."""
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
    for name in FACTION_POINT_NAMES:
        table[crc(name)] = ("point", name)
    for name in ("Attacker Entry Position", "Defending Forces Position"):
        table[crc(name)] = ("campaign", name)
    return table


def campaign_map(document) -> bool:
    """Whether the map holds a campaign marker (Attacker Entry Position,
    Defending Forces Position), matched by type CRC as ``start_markers``."""
    crcs = _marker_crcs()
    return any(crcs.get(obj.type_crc, ("",))[0] == "campaign" for obj in document.objects)


def start_markers(document, factions=None) -> tuple:
    """The map's starts for the opening cameras, from one pass over
    ``document.objects``: the team layout (a Team_NN base marker; the first
    in index order is the start), else the EaW layout, the layout of maps
    with no Team_NN base marker: a map holding both lists each start once.
    A team with spawn markers but no base marker is not a start. An EaW
    start's spawn markers are the ``Player_0_Spawn_Point_Marker`` objects
    its owner owns, in index order; a marker with no owner is never claimed.
    In game (E2 c and E9 b, in-game session 2) EaW gives a faction's first
    player the Player_0 markers its faction owns: a Rebel-owned Player_1
    marker or a Neutral one was not used for a Rebel player, the Empire AI's
    units came at the last Empire-owned Player_0 marker in file order, and
    space Hoth opened at the Rebel Player_0 marker, not the last of its
    seven Rebel markers.

    On space an EaW start is a starbase owner (one entry per owner). On
    land, which has no starbase, it is an owner of a Player_0 spawn marker
    or of a faction reinforcement point (``FACTION_POINT_NAMES``): every
    shipped EaW land skirmish map places one of each per side and no GC or
    story land map places either, while faction-owned pads lie on GC maps
    and Pirates own some, so pads make no start. With ``factions`` the
    owner named Neutral makes no start (E2 c: Neutral Player_N markers gave
    the Rebel player nothing); without it no owner is judged. The land start
    object is the owner's first faction point in index order, else its
    first Player_0 marker. In game (E2 c, EaW Tatooine) a Rebel player with
    its pads and point but no Rebel Player_0 marker still started, held its
    base and got no starting units."""
    crcs = _marker_crcs()
    bases, team_spawns, starbases, player_spawns, points = {}, {}, {}, {}, {}
    campaign = False
    for index, obj in enumerate(document.objects):
        role = crcs.get(obj.type_crc)
        if role is None:
            continue
        kind, detail = role
        if kind == "campaign":
            campaign = True
            continue
        marker = MarkerAt(index, int(obj.objectid), float(obj.position[0]), float(obj.position[1]),
                          None if obj.owner is None else int(obj.owner))
        if kind == "base":
            bases.setdefault(detail, marker)
        elif kind == "spawn":
            team_spawns.setdefault(detail, []).append(marker)
        elif obj.owner is None:
            continue  # an unowned starbase, faction point or player spawn belongs to no start
        elif kind == "starbase":
            starbases.setdefault(obj.owner, (marker, detail))
        elif kind == "point":
            points.setdefault(obj.owner, []).append(marker)
        elif detail == 0:  # a faction's first player uses its Player_0 markers (E2 c, E9 b)
            player_spawns.setdefault(obj.owner, []).append(marker)
    if bases:
        return tuple(StartMarkers(f"team:{nn:02d}", f"Team {nn:02d}", "team", bases[nn],
                                  tuple(team_spawns.get(nn, ())), campaign) for nn in sorted(bases))
    if getattr(document, "kind", "land") == "space":
        return tuple(StartMarkers(f"owner:{owner}", f"Owner {owner} ({starbases[owner][1]})", "eaw",
                                  starbases[owner][0], tuple(player_spawns.get(owner, ())), campaign, "starbase")
                     for owner in sorted(starbases))
    neutral = neutral_index(factions)
    entries = []
    for owner in sorted((set(player_spawns) | set(points)) - {neutral}):
        label = (f"Owner {owner} ({factions[owner]})" if factions and 0 <= owner < len(factions)
                 else f"Owner {owner}")
        spawns = tuple(player_spawns.get(owner, ()))
        start, role = (points[owner][0], "point") if owner in points else (spawns[0], "spawn")
        entries.append(StartMarkers(f"owner:{owner}", label, "eaw", start, spawns, campaign, role))
    return tuple(entries)


def marker_type_name(provider: "TemplateProvider", map_kind: str, kind: str, player: int = 0) -> str:
    """Choose standard FoC names; capture types are selected by the existing XML classification."""
    canonical: dict[str, str] = {
        "start": f"Team_{player:02d}_Base_Position_Marker",
        "spawn": f"Team_{player:02d}_Spawn_Point_Marker",
        "reinforcement": f"Team_{player:02d}_Reinforcement_Point_Plus2_Cap",
        "pad": "Skirmish_Build_Pad",
        "defender": "Defending Forces Position",
        "slot": "Space Station Position",
        "mining": "Mineral_Extractor_Pad",
        "team": (f"Team_{player:02d}_Space_Station" if map_kind == "space"
                 else f"Team_{player:02d}_Buildpads_Position"),
    }
    if kind != Kind.CAPTURE.value:
        return canonical[kind]
    table: TypeTable = TypeTable(provider, map_kind)
    crc: Callable[[str], int] = kernel.import_kernel_module("crc").eaw_crc32
    templates: Any = kernel.import_kernel_module("ted_templates")
    candidates: list[str] = []
    seen: set[str] = set()
    choices: list[TemplateChoice] = sorted(
        provider.choices(), key=lambda choice: BROWSER_SOURCE_PREFERENCE.index(choice.source))
    for choice in choices:
        if choice.name.casefold() in seen:
            continue
        seen.add(choice.name.casefold())
        type_crc: int = crc(choice.name)
        name, behaviours = table.lookup(type_crc)
        if classify(name, behaviours, False, map_kind, table.text_id(type_crc)) != Kind.CAPTURE:
            continue
        template: Any
        _, template = provider.resolve(choice)
        record: Any
        _, record = templates.parse_record(template.record_bytes)
        # The report gives Starting Object records precedence over capture behaviour.
        is_pad: bool = any(child.type_id == STARTING_OBJECT_CHUNK_ID for child in record.body.children)
        if classify(name, behaviours, is_pad, map_kind, table.text_id(type_crc)) == Kind.CAPTURE:
            candidates.append(choice.name)
    if not candidates:
        raise ValueError("The catalogue has no capture point type (CAPTURE_POINT behaviour)")
    return min(candidates, key=str.casefold)

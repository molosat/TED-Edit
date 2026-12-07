"""Whether the stock skirmish AI can play a land map's opening: each Team spawn marker stands on ground its squads can
leave, each contestable pad is free of Team structures and has infantry ground beside it, and each team's spawns
reach a neutral reinforcement point and a free mineral pad on foot.
Why it matters: the stock land-skirmish AI runs only its emergency infantry build and its control-point plan until it
owns a neutral Reinforcement_Point (AI_EQUATIONS_EXPANSIONGENERIC_LANDSKIRMISH.XML, May_Lose_Land_Control_Game), and
that plan moves all of its infantry in one blocking order (SECUREVICTORYCONTROLPOINT.LUA): one stranded starting squad
stalls the AI for the whole game.
Measures only, from passability codes (objects are not obstacles here: spawn_inside_structure and pad_blocked judge
the structures); blockers.py reports the findings as check_map errors, save refusals and edit-guard refusals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tededit import balance, gameplay, shaping
from tededit.agent.authoring import district, relief_raster, sites
from tededit.document import MapDocument
from tededit.raster import PASSABILITY_NAMES
from tededit.templates import TemplateProvider

Point = tuple[float, float]
Vertex = tuple[int, int]

INFANTRY_CLASS = "ground-infantry"
VEHICLE_CLASS = "ground-vehicle"
MINERAL_PAD_NAME = "SKIRMISH_MINERAL_PROCESSOR_PAD"
SKIRMISH_PAD_PREFIX = "SKIRMISH_"
PAD_SUFFIX = "_PAD"
# A faction's own reinforcement point (EaW-layout maps) is never neutral.
FACTION_POINT_NAMES: frozenset[str] = frozenset(name.upper() for name in gameplay.FACTION_POINT_NAMES)
# A pad is covered when its whole model (about PAD_FALLBACK_SIZE_WORLD across) lies inside a structure footprint.
# Footprints are model bounds, larger than the building: shipped Ryloth stands a mineral pad 13 world units inside a
# Heavy Factory's (every other shipped contestable pad stands 22 or more outside); an earlier forest test stood one 82 inside its
# Barracks.
PAD_HALF_SIZE_WORLD = sites.PAD_FALLBACK_SIZE_WORLD * district.HALF_RATIO
UNLABELLED = 0


@dataclass(frozen=True)
class Place:
    object_id: int
    name: str
    team: int | None
    position: Point


@dataclass(frozen=True)
class OpeningPlaces:
    spawns: tuple[Place, ...]
    bases: dict[int, Place]                 # each team's first base marker
    neutral_points: tuple[Place, ...]
    contestable_pads: tuple[Place, ...]     # Skirmish_*_Pad, Bunker_Pad and the neutral points


@dataclass(frozen=True)
class StrandedSpawn:
    team: int
    spawn_id: int
    position: Point
    ground_code: int            # the passability code of the marker's own vertex; -1 off the map
    is_cut_from_base: bool
    is_cut_from_points: bool


@dataclass(frozen=True)
class BlockedPad:
    pad_id: int
    name: str
    position: Point
    covering_team: int | None   # the team whose structure footprint covers the pad
    has_infantry_ground: bool


@dataclass(frozen=True)
class CutOpening:
    team: int
    spawn_ids: tuple[int, ...]
    position: Point             # the team's first spawn marker
    reaches_neutral_point: bool
    reaches_mineral_pad: bool


def is_contestable_pad(name: str) -> bool:
    """A pad any player can take: never a Team_NN object or a faction's own turret pad."""
    upper: str = name.upper()
    if gameplay.team_of(upper) is not None:
        return False
    is_skirmish_pad: bool = upper.startswith(SKIRMISH_PAD_PREFIX) and upper.endswith(PAD_SUFFIX)
    is_neutral_point: bool = upper.startswith(gameplay.REINFORCEMENT_PREFIX) and upper not in FACTION_POINT_NAMES
    return is_skirmish_pad or upper == gameplay.BUNKER_PAD_NAME or is_neutral_point


def read_opening_places(document: MapDocument, provider: TemplateProvider) -> OpeningPlaces:
    spawns: list[Place] = []
    bases: dict[int, Place] = {}
    neutral_points: list[Place] = []
    pads: list[Place] = []
    for placed in document.objects:
        name: str = provider.type_name(placed).upper()
        team: int | None = gameplay.team_of(name)
        place: Place = Place(placed.objectid, name, team, (float(placed.position[0]), float(placed.position[1])))
        if team is not None and gameplay.TEAM_SPAWN_PATTERN.match(name):
            spawns.append(place)
        elif team is not None and gameplay.START_PATTERN.match(name):
            bases.setdefault(team, place)
        if not is_contestable_pad(name):
            continue
        pads.append(place)
        if name.startswith(gameplay.REINFORCEMENT_PREFIX):
            neutral_points.append(place)
    return OpeningPlaces(tuple(spawns), bases, tuple(neutral_points), tuple(pads))


def find_own_vertex(grid: np.ndarray, position: Point) -> Vertex | None:
    """The terrain vertex (row, column) of a per-vertex grid that a position stands on; None off the map."""
    if not np.isfinite(position).all():
        return None
    row: int = round(position[1] / shaping.CELL)
    column: int = round(position[0] / shaping.CELL)
    row_count, column_count = grid.shape
    if not (0 <= row < row_count and 0 <= column < column_count):
        return None
    return row, column


def read_attached_label(crossable: np.ndarray, labels: np.ndarray, position: Point) -> int:
    """The component a place joins through balance's attachment (the nearest crossable vertex within
    balance.ATTACH_RADIUS); UNLABELLED when none is near."""
    attached: tuple[int, int] | None = balance.attach(crossable, *position)
    # balance.attach returns (column, row).
    return UNLABELLED if attached is None else int(labels[attached[1], attached[0]])


def find_stranded_spawns(document: MapDocument, places: OpeningPlaces, *,
                         require_neutral_point: bool) -> tuple[StrandedSpawn, ...]:
    """Each Team spawn marker whose own vertex vehicles cannot cross (only Clear is crossable), or whose vehicle ground
    does not join its team's base marker (or, with require_neutral_point, any neutral reinforcement point). A team
    without a base marker, or a map without neutral points, is judged on the rest: those markers come later while a
    map is built."""
    if document.passability is None or not places.spawns:
        return ()
    passability: np.ndarray = np.asarray(document.passability)
    crossable: np.ndarray = balance.crossable(passability, VEHICLE_CLASS)
    labels: np.ndarray
    labels, _ = relief_raster.label_components(crossable)
    point_labels: set[int] = {read_attached_label(crossable, labels, point.position) for point in places.neutral_points}
    point_labels.discard(UNLABELLED)
    stranded: list[StrandedSpawn] = []
    for spawn in places.spawns:
        vertex: Vertex | None = find_own_vertex(passability, spawn.position)
        ground_code: int = -1 if vertex is None else int(passability[vertex])
        label: int = UNLABELLED if vertex is None else int(labels[vertex])
        base: Place | None = places.bases.get(spawn.team)
        is_cut_from_base: bool = (base is not None
                                  and label != read_attached_label(crossable, labels, base.position))
        is_cut_from_points: bool = require_neutral_point and bool(places.neutral_points) and label not in point_labels
        if label == UNLABELLED or is_cut_from_base or is_cut_from_points:
            stranded.append(StrandedSpawn(spawn.team, spawn.object_id, spawn.position, ground_code,
                                          is_cut_from_base, is_cut_from_points))
    return tuple(stranded)


def find_blocked_pads(document: MapDocument, provider: TemplateProvider,
                      places: OpeningPlaces) -> tuple[BlockedPad, ...]:
    """Each contestable pad under a Team structure footprint, or with no infantry-crossable vertex within
    balance.ATTACH_RADIUS. Its own vertex may be Steep: shipped maps stand pads on slopes their units reach."""
    if document.passability is None or not places.contestable_pads:
        return ()
    infantry: np.ndarray = balance.crossable(np.asarray(document.passability), INFANTRY_CLASS)
    structures: dict[int, tuple[district.Polygon, ...]] = sites.find_team_drop_footprints(document, provider)
    blocked: list[BlockedPad] = []
    for pad in places.contestable_pads:
        covering_team: int | None = next((team for team, footprints in sorted(structures.items())
                                          if any(measure_cover_depth_world(pad.position, footprint)
                                                 > PAD_HALF_SIZE_WORLD for footprint in footprints)), None)
        has_infantry_ground: bool = balance.attach(infantry, *pad.position) is not None
        if covering_team is not None or not has_infantry_ground:
            blocked.append(BlockedPad(pad.object_id, pad.name, pad.position, covering_team, has_infantry_ground))
    return tuple(blocked)


def measure_cover_depth_world(position: Point, footprint: district.Polygon) -> float:
    """How far inside the footprint a position lies (to its nearest edge); 0 outside."""
    if not district.contains_point(footprint, position):
        return 0.0
    return min(district.distance(position, *edge) for edge in district.edges(footprint))


def find_cut_openings(document: MapDocument, places: OpeningPlaces,
                      blocked_pad_ids: frozenset[int]) -> tuple[CutOpening, ...]:
    """Each team whose spawn markers reach no neutral reinforcement point, or (on a map with mineral pads) no free
    mineral pad, on foot. A map without neutral points or mineral pads is not judged on them."""
    if document.passability is None or not places.spawns:
        return ()
    infantry: np.ndarray = balance.crossable(np.asarray(document.passability), INFANTRY_CLASS)
    labels: np.ndarray
    labels, _ = relief_raster.label_components(infantry)
    minerals: list[Place] = [pad for pad in places.contestable_pads if pad.name == MINERAL_PAD_NAME]
    free_minerals: list[Place] = [pad for pad in minerals if pad.object_id not in blocked_pad_ids]
    point_labels: set[int] = {read_attached_label(infantry, labels, point.position) for point in places.neutral_points}
    mineral_labels: set[int] = {read_attached_label(infantry, labels, pad.position) for pad in free_minerals}
    point_labels.discard(UNLABELLED)
    mineral_labels.discard(UNLABELLED)
    cut: list[CutOpening] = []
    for team in sorted({spawn.team for spawn in places.spawns if spawn.team is not None}):
        spawns: list[Place] = [spawn for spawn in places.spawns if spawn.team == team]
        spawn_labels: set[int] = {int(labels[vertex]) for spawn in spawns
                                  if (vertex := find_own_vertex(infantry, spawn.position)) is not None}
        spawn_labels.discard(UNLABELLED)
        reaches_point: bool = not places.neutral_points or bool(spawn_labels & point_labels)
        reaches_mineral: bool = not minerals or bool(spawn_labels & mineral_labels)
        if not (reaches_point and reaches_mineral):
            cut.append(CutOpening(team, tuple(spawn.object_id for spawn in spawns), spawns[0].position, reaches_point,
                                  reaches_mineral))
    return tuple(cut)


def describe_ground_code(code: int) -> str:
    if code < 0:
        return "off the map"
    return PASSABILITY_NAMES.get(code, f"code {code:#x}")

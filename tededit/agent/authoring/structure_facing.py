"""Model-aware structure headings and access checks, shared by placement planners.
The catalogue is read-only; this module never moves buildings or changes terrain.
"""

from __future__ import annotations

import json
import math
import re
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

import numpy as np

from tededit import gameplay, paths, shaping, slope_rule
from tededit.object_categories import editor_category

if TYPE_CHECKING:
    from tededit.document import MapDocument
    from tededit.templates import TemplateProvider

FULL_TURN_DEGREES = 360.0
HALF_TURN_DEGREES = 180.0
RENDER_ROTATION_DEGREES = 90.0
CANDIDATE_STEP_DEGREES = 15.0
OUTBUILDING_RADIUS_WORLD = 800.0
NEIGHBOUR_RADIUS_WORLD = 500.0
FRONT_CLEARANCE_WORLD = 40.0
FACTORY_APRON_LENGTH_WORLD = 120.0
FACTORY_APRON_HALF_WIDTH_WORLD = 30.0
DEFAULT_STRUCTURE_RADIUS_WORLD = 60.0
MAX_ACCESS_SLOPE_DEGREES = 16.0
YARD_WEIGHT_RATIO = 1.0
NEIGHBOUR_WEIGHT_RATIO = 0.15
PRESENTATION_WEIGHT_RATIO = 2.0
HALF_RATIO = 0.5
# Team_01 and later reuse Team_00's catalogue entry: the models and fronts are the same.
CANONICAL_TEAM_PREFIX = "TEAM_00_"
LOW_CONFIDENCE = "low"
AXIS_OFFSETS = ((0, 1), (1, 0), (0, -1), (-1, 0))
STRUCTURE_NAME_PARTS = (
    "BARRACKS",
    "FACTORY",
    "RESEARCH",
    "COMMAND_CENTER",
    "COMMAND CENTER",
    "BUILD_PAD",
    "BUILDPAD",
    "BUILDING",
    "BUILDFACADE",
    "WALL",
    "TOWER",
    "TEMPLE",
    "PALACE",
    "BUNKER",
    "HOUSE",
    "POWER_GENERATOR",
    "COMMUNICATIONS_ARRAY",
    "ARMS_DEPOT",
    "DROID_WORKS",
)
STRUCTURE_CATEGORY_PARTS = ("STRUCTURE", "BUILDABLE")
# Shared with reference.BASE_PLATE_AREAS_KEY; importing agent.reference here would cycle through district.
BASE_PLATE_AREAS_KEY = "agent_base_plates_v1"
Point = tuple[float, float]
SymmetryKind = Literal["directed", "axial", "rotational"]


class FrontRecord(TypedDict):
    model: str
    local_front_degrees: float
    symmetry: SymmetryKind
    role: str
    source: str
    confidence: str
    preferred_heading_degrees: NotRequired[float]
    wall_axis_degrees: NotRequired[float]
    front_reach_world: NotRequired[float]
    radius_world: NotRequired[float]
    exit_local_degrees: NotRequired[float]
    shipped_headings_degrees: list[float]
    blocks_access: NotRequired[bool]


@dataclass(frozen=True)
class FrontProfile:
    local_front_degrees: float = -RENDER_ROTATION_DEGREES
    symmetry: SymmetryKind = "directed"
    preferred_heading_degrees: float | None = None
    wall_axis_degrees: float | None = None
    source: str = "unmeasured; target-facing convention"
    confidence: str = LOW_CONFIDENCE
    role: str = "structure"
    front_reach_world: float = DEFAULT_STRUCTURE_RADIUS_WORLD
    radius_world: float = DEFAULT_STRUCTURE_RADIUS_WORLD
    exit_local_degrees: float | None = None
    shipped_headings_degrees: tuple[float, ...] = ()
    blocks_access: bool = True


@dataclass(frozen=True)
class ExistingStructure:
    type_name: str
    position: Point
    heading_degrees: float
    radius_world: float = DEFAULT_STRUCTURE_RADIUS_WORLD


@dataclass(frozen=True)
class FacingContext:
    own_base: Point | None = None
    clearing_centre: Point | None = None
    enemy_base: Point | None = None
    nearest_road: Point | None = None
    approach: Point | None = None
    structures: tuple[ExistingStructure, ...] = ()
    passability: np.ndarray | None = None
    slope_degrees: np.ndarray | None = None
    backing: np.ndarray | None = None
    cell_world: float = shaping.CELL
    target_bearing_degrees: float | None = None
    wall_run_degrees: float | None = None
    yard_points: tuple[Point, ...] = ()
    # The planner grades a track from the structure's pad to its target itself (build_base_site's outbuildings), so
    # a factory's apron need not reach the target over ground that is already gentle.
    is_route_graded: bool = False


@lru_cache(maxsize=1)
def load_front_catalogue() -> dict[str, FrontProfile]:
    catalogue_path: Path = Path(__file__).with_name("structure_fronts.json")
    records: dict[str, FrontRecord] = json.loads(
        catalogue_path.read_text(encoding="utf-8")
    )["types"]
    return {
        name: FrontProfile(
            local_front_degrees=float(record["local_front_degrees"]),
            symmetry=cast(SymmetryKind, record["symmetry"]),
            preferred_heading_degrees=cast(
                float | None, record.get("preferred_heading_degrees")
            ),
            wall_axis_degrees=cast(float | None, record.get("wall_axis_degrees")),
            source=str(record["source"]),
            confidence=str(record["confidence"]),
            role=str(record.get("role", "structure")),
            front_reach_world=float(
                record.get("front_reach_world", DEFAULT_STRUCTURE_RADIUS_WORLD)
            ),
            radius_world=float(
                record.get("radius_world", DEFAULT_STRUCTURE_RADIUS_WORLD)
            ),
            exit_local_degrees=cast(float | None, record.get("exit_local_degrees")),
            shipped_headings_degrees=tuple(
                cast(list[float], record.get("shipped_headings_degrees", []))
            ),
            blocks_access=record.get("blocks_access", True),
        )
        for name, record in records.items()
    }


def read_front_profile(type_name: str) -> FrontProfile:
    name: str = type_name.upper()
    catalogue: dict[str, FrontProfile] = load_front_catalogue()
    if name in catalogue:
        return catalogue[name]
    # Team indices select ownership, not a different mesh.
    canonical: str = re.sub(r"^TEAM_\d\d_", CANONICAL_TEAM_PREFIX, name)
    return catalogue.get(name, catalogue.get(canonical, FrontProfile()))


def is_structure_type(type_name: str) -> bool:
    name: str = type_name.upper()
    return name in load_front_catalogue() or any(
        part in name for part in STRUCTURE_NAME_PARTS
    )


def is_semantic_structure(provider: TemplateProvider, type_name: str) -> bool:
    if is_structure_type(type_name):
        return True
    if provider.xml is None:
        return False
    category: str = editor_category(provider.xml.definitions, type_name).upper()
    return any(part in category for part in STRUCTURE_CATEGORY_PARTS)


def world_front_degrees(type_name: str, heading_degrees: float) -> float:
    return (
        heading_degrees
        + RENDER_ROTATION_DEGREES
        + read_front_profile(type_name).local_front_degrees
    ) % FULL_TURN_DEGREES


def stored_heading_degrees(type_name: str, world_bearing_degrees: float) -> float:
    return (
        world_bearing_degrees
        - RENDER_ROTATION_DEGREES
        - read_front_profile(type_name).local_front_degrees
    ) % FULL_TURN_DEGREES


def replacement_heading_degrees(
    old_type: str, new_type: str, heading_degrees: float
) -> float:
    return stored_heading_degrees(
        new_type, world_front_degrees(old_type, heading_degrees)
    )


def bearing_degrees(position: Point, target: Point) -> float:
    return (
        math.degrees(math.atan2(target[1] - position[1], target[0] - position[0]))
        % FULL_TURN_DEGREES
    )


def angular_error_degrees(
    first: float, second: float, symmetry: SymmetryKind = "directed"
) -> float:
    period_degrees: float = (
        HALF_TURN_DEGREES if symmetry == "axial" else FULL_TURN_DEGREES
    )
    return abs(
        (first - second + period_degrees * HALF_RATIO) % period_degrees
        - period_degrees * HALF_RATIO
    )


def select_facing_target(
    profile: FrontProfile, position: Point, context: FacingContext
) -> Point | None:
    if profile.role == "turret":
        return (
            context.approach
            or context.enemy_base
            or context.nearest_road
            or context.clearing_centre
        )
    is_outbuilding: bool = (
        context.own_base is not None
        and math.dist(position, context.own_base) > OUTBUILDING_RADIUS_WORLD
    )
    if is_outbuilding:
        local_yards: list[Point] = [
            locate_structure_yard(structure)
            for structure in context.structures
            if 0 < math.dist(position, structure.position) <= NEIGHBOUR_RADIUS_WORLD
        ]
        local_yards.extend(context.yard_points)
        if context.nearest_road is not None:
            local_yards.append(context.nearest_road)
        return (
            min(local_yards, key=lambda point: math.dist(position, point))
            if local_yards
            else None
        )
    return context.clearing_centre or context.own_base or context.nearest_road


def locate_structure_yard(structure: ExistingStructure) -> Point:
    angle: float = math.radians(
        world_front_degrees(structure.type_name, structure.heading_degrees)
    )
    distance_world: float = structure.radius_world + FRONT_CLEARANCE_WORLD
    return (
        structure.position[0] + math.cos(angle) * distance_world,
        structure.position[1] + math.sin(angle) * distance_world,
    )


def build_access_grid(
    context: FacingContext, position: Point, profile: FrontProfile
) -> np.ndarray | None:
    planes: list[np.ndarray] = [
        plane
        for plane in (context.passability, context.slope_degrees, context.backing)
        if plane is not None
    ]
    if not planes:
        return None
    accessible: np.ndarray = np.ones(planes[0].shape, dtype=bool)
    if context.passability is not None:
        accessible &= context.passability == slope_rule.CLEAR
    if context.slope_degrees is not None:
        accessible &= context.slope_degrees <= MAX_ACCESS_SLOPE_DEGREES
    if context.backing is not None:
        accessible &= ~context.backing
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(accessible.shape)
    for structure in context.structures:
        accessible &= (
            np.hypot(
                columns * context.cell_world - structure.position[0],
                rows * context.cell_world - structure.position[1],
            )
            > structure.radius_world
        )
    # A route through the building itself would falsely certify a sealed exit.
    accessible &= (
        np.hypot(
            columns * context.cell_world - position[0],
            rows * context.cell_world - position[1],
        )
        >= profile.front_reach_world
    )
    return accessible


def find_reachable_cells(
    accessible: np.ndarray, target: Point, cell_world: float
) -> np.ndarray:
    reached: np.ndarray = np.zeros_like(accessible)
    start: tuple[int, int] = (
        round(target[1] / cell_world),
        round(target[0] / cell_world),
    )
    if not (
        0 <= start[0] < accessible.shape[0] and 0 <= start[1] < accessible.shape[1]
    ):
        return reached
    if not accessible[start]:
        return reached
    pending: deque[tuple[int, int]] = deque([start])
    reached[start] = True
    while pending:
        row: int
        column: int
        row, column = pending.popleft()
        for row_step, column_step in AXIS_OFFSETS:
            neighbour: tuple[int, int] = (row + row_step, column + column_step)
            if not (
                0 <= neighbour[0] < accessible.shape[0]
                and 0 <= neighbour[1] < accessible.shape[1]
            ):
                continue
            if accessible[neighbour] and not reached[neighbour]:
                reached[neighbour] = True
                pending.append(neighbour)
    return reached


def is_open_point(
    point: Point, context: FacingContext, accessible: np.ndarray | None
) -> bool:
    if any(
        math.dist(point, other.position) <= other.radius_world
        for other in context.structures
    ):
        return False
    if accessible is None:
        return True
    row: int = round(point[1] / context.cell_world)
    column: int = round(point[0] / context.cell_world)
    return (
        0 <= row < accessible.shape[0]
        and 0 <= column < accessible.shape[1]
        and bool(accessible[row, column])
    )


def has_open_front(
    profile: FrontProfile,
    position: Point,
    heading_degrees: float,
    context: FacingContext,
    accessible: np.ndarray | None,
    reachable: np.ndarray | None,
) -> bool:
    if accessible is None and not context.structures:
        return True
    if profile.symmetry == "rotational" or profile.role == "wall":
        return True
    local_degrees: float = (
        profile.exit_local_degrees
        if profile.exit_local_degrees is not None
        else profile.local_front_degrees
    )
    angle: float = math.radians(
        heading_degrees + RENDER_ROTATION_DEGREES + local_degrees
    )
    direction: Point = (math.cos(angle), math.sin(angle))
    length_world: float = (
        FACTORY_APRON_LENGTH_WORLD
        if profile.role == "factory"
        else FRONT_CLEARANCE_WORLD
    )
    half_width_world: float = (
        FACTORY_APRON_HALF_WIDTH_WORLD if profile.role == "factory" else 0.0
    )
    for distance_world in np.arange(
        context.cell_world, length_world + context.cell_world, context.cell_world
    ):
        for lateral_world in np.arange(
            -half_width_world, half_width_world + context.cell_world, context.cell_world
        ):
            point: Point = (
                position[0]
                + direction[0] * (profile.front_reach_world + distance_world)
                - direction[1] * lateral_world,
                position[1]
                + direction[1] * (profile.front_reach_world + distance_world)
                + direction[0] * lateral_world,
            )
            if not is_open_point(point, context, accessible):
                return False
    exit_point: Point = (
        position[0] + direction[0] * (profile.front_reach_world + length_world),
        position[1] + direction[1] * (profile.front_reach_world + length_world),
    )
    return reachable is None or is_open_point(exit_point, context, reachable)


def rank_heading(
    profile: FrontProfile, heading: float, ideal: float, neighbours: tuple[float, ...]
) -> float:
    yard_error: float = (
        0.0
        if profile.symmetry == "rotational"
        else angular_error_degrees(heading, ideal, profile.symmetry)
    )
    neighbour_error: float = sum(
        angular_error_degrees(heading, other, profile.symmetry) for other in neighbours
    ) / max(1, len(neighbours))
    presentation_error: float = (
        angular_error_degrees(
            heading, profile.preferred_heading_degrees, profile.symmetry
        )
        if profile.preferred_heading_degrees is not None
        else 0.0
    )
    return (
        YARD_WEIGHT_RATIO * yard_error
        + NEIGHBOUR_WEIGHT_RATIO * neighbour_error
        + PRESENTATION_WEIGHT_RATIO * presentation_error
    )


def resolve_structure_heading(
    type_name: str,
    position: Point,
    context: FacingContext = FacingContext(),
    *,
    explicit_heading: float | None = None,
) -> float:
    if explicit_heading is not None:
        return explicit_heading
    profile: FrontProfile = read_front_profile(type_name)
    # A layout's requested alignment is more specific than a shipped camera preference.
    if context.target_bearing_degrees is not None:
        profile = replace(profile, preferred_heading_degrees=None)
    target: Point | None = select_facing_target(profile, position, context)
    desired_bearing: float | None = context.target_bearing_degrees
    if desired_bearing is None and target is not None and target != position:
        desired_bearing = bearing_degrees(position, target)
    ideal: float = (
        stored_heading_degrees(type_name, desired_bearing)
        if desired_bearing is not None
        else (
            profile.shipped_headings_degrees[0]
            if profile.shipped_headings_degrees
            else 0.0
        )
    )
    wall_run: float | None = context.wall_run_degrees
    if profile.wall_axis_degrees is not None and wall_run is None:
        walls: list[ExistingStructure] = [
            other
            for other in context.structures
            if read_front_profile(other.type_name).role == "wall"
            and 0 < math.dist(position, other.position) <= NEIGHBOUR_RADIUS_WORLD
        ]
        if walls:
            neighbour: ExistingStructure = min(
                walls, key=lambda other: math.dist(position, other.position)
            )
            wall_run = bearing_degrees(position, neighbour.position)
    if profile.wall_axis_degrees is not None and wall_run is not None:
        return (
            wall_run - RENDER_ROTATION_DEGREES - profile.wall_axis_degrees
        ) % FULL_TURN_DEGREES
    has_ground_constraints: bool = any(
        plane is not None
        for plane in (context.passability, context.slope_degrees, context.backing)
    )
    # Pure layout planners have no ground to check; the exact requested alignment already minimizes their score.
    if (
        not has_ground_constraints
        and not context.structures
        and profile.preferred_heading_degrees is None
    ):
        return ideal
    candidates: list[float] = [ideal, *profile.shipped_headings_degrees]
    if profile.preferred_heading_degrees is not None:
        candidates.insert(0, profile.preferred_heading_degrees)
    candidates.extend(
        (ideal + offset) % FULL_TURN_DEGREES
        for offset in np.arange(0.0, FULL_TURN_DEGREES, CANDIDATE_STEP_DEGREES)
    )
    neighbours: tuple[float, ...] = tuple(
        stored_heading_degrees(
            type_name, world_front_degrees(other.type_name, other.heading_degrees)
        )
        for other in context.structures
        if math.dist(position, other.position) <= NEIGHBOUR_RADIUS_WORLD
    )
    accessible: np.ndarray | None = build_access_grid(context, position, profile)
    reachable: np.ndarray | None = None
    has_remote_target: bool = (
        target is not None and math.dist(position, target) > profile.front_reach_world
    )
    needs_existing_route: bool = profile.role == "factory" and not context.is_route_graded
    if accessible is not None and has_remote_target and needs_existing_route:
        assert target is not None
        reachable = find_reachable_cells(accessible, target, context.cell_world)
    valid: list[float] = [
        heading
        for heading in dict.fromkeys(candidates)
        if has_open_front(profile, position, heading, context, accessible, reachable)
    ]
    if not valid:
        raise ValueError(
            f"No accessible front/apron for {type_name} at {position}; move the structure or supply an explicit heading"
        )
    return min(
        valid, key=lambda heading: rank_heading(profile, heading, ideal, neighbours)
    )


def project_to_route(position: Point, start: Point, end: Point) -> Point:
    direction: np.ndarray = np.subtract(end, start)
    squared_length: float = float(direction @ direction)
    if squared_length == 0:
        return start
    fraction: float = float(
        np.clip(
            np.dot(np.subtract(position, start), direction) / squared_length, 0.0, 1.0
        )
    )
    return (start[0] + fraction * direction[0], start[1] + fraction * direction[1])


def read_document_context(
    document: MapDocument, provider: TemplateProvider, type_name: str, position: Point
) -> FacingContext:

    bases: dict[int, Point] = {}
    structures: list[ExistingStructure] = []
    for placed in document.objects:
        name: str = provider.type_name(placed).upper()
        point: Point = (float(placed.position[0]), float(placed.position[1]))
        start_match: re.Match[str] | None = gameplay.START_PATTERN.fullmatch(name)
        if start_match is not None:
            bases[int(start_match.group(1))] = point
        elif (
            is_semantic_structure(provider, name)
            and read_front_profile(name).blocks_access
        ):
            structures.append(
                ExistingStructure(
                    name,
                    point,
                    float(placed.rotation[2]),
                    read_front_profile(name).radius_world,
                )
            )
    own_base: Point | None = bases.get(gameplay.team_of(type_name))
    if own_base is None and bases:
        own_base = min(bases.values(), key=lambda point: math.dist(position, point))
    enemies: list[Point] = [point for point in bases.values() if point != own_base]
    enemy: Point | None = (
        min(enemies, key=lambda point: math.dist(position, point)) if enemies else None
    )
    roads: list[Point] = [
        project_to_route(position, start, end)
        for path in document.sidecar.paths
        if paths.is_land_route(path.recipe)
        for start, end in zip(path.points, path.points[1:])
    ]
    nearest_road: Point | None = (
        min(roads, key=lambda point: math.dist(position, point)) if roads else None
    )
    polygons: list[list[list[float]]] = json.loads(
        dict(document.sidecar.extra).get(BASE_PLATE_AREAS_KEY, "[]")
    )
    centres: list[Point] = [
        (float(np.mean(polygon, axis=0)[0]), float(np.mean(polygon, axis=0)[1]))
        for polygon in polygons
        if polygon
    ]
    clearing: Point | None = (
        min(centres, key=lambda point: math.dist(own_base or position, point))
        if centres
        else own_base
    )
    return FacingContext(
        own_base=own_base,
        clearing_centre=clearing,
        enemy_base=enemy,
        nearest_road=nearest_road,
        structures=tuple(structures),
        passability=np.asarray(document.passability),
        slope_degrees=slope_rule.slope_plane(document.heights),
        yard_points=tuple(
            (float(point[0]), float(point[1]))
            for polygon in polygons
            for point in polygon
        ),
    )


def resolve_placement_heading(
    document: MapDocument,
    provider: TemplateProvider,
    type_name: str,
    position: Point,
    *,
    explicit_heading: float | None = None,
    fallback_heading: float = 0.0,
    target_bearing_degrees: float | None = None,
) -> float:
    if explicit_heading is not None:
        return explicit_heading
    if document.kind != "land" or not is_semantic_structure(provider, type_name):
        return fallback_heading
    context: FacingContext = read_document_context(
        document, provider, type_name, position
    )
    # Without a base, yard or road there is no authored target to auto-face toward.
    target: Point | None = select_facing_target(read_front_profile(type_name), position, context)
    if target_bearing_degrees is None and target is None:
        return fallback_heading
    if target_bearing_degrees is not None:
        context = replace(
            context,
            target_bearing_degrees=target_bearing_degrees,
            wall_run_degrees=target_bearing_degrees,
        )
    return resolve_structure_heading(type_name, position, context)

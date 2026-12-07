"""Seeded district streets, blocks and collision-safe placements; no Qt or document edits."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from tededit.scatter import PolygonShape, encloses_area
from tededit.agent.authoring.structure_facing import (
    FacingContext,
    angular_error_degrees,
    is_structure_type,
    read_front_profile,
    resolve_structure_heading,
)

Point = tuple[float, float]
Polygon = tuple[Point, ...]
Footprint = tuple[float, float, float, float]
DEFAULT_EDGE_RAGGEDNESS_RATIO = 0.75
DEFAULT_ORIENTATION_VARIATION_DEGREES = 0.0
STREET_AXIS_TOLERANCE_DEGREES = 1.0
FRONTAGE_AXIS_TOLERANCE_DEGREES = 1.0
# Corellia's repeated interiors reach 0.607 of its street walls; allow modest headroom.
MAX_INTERIOR_FACADE_HEIGHT_RATIO = 0.65
# Three grid cells plus alignment headroom, close to Mandalore's painted lanes.
DEFAULT_STREET_WIDTH_WORLD = 70.0
MAX_STREET_WIDTH_WORLD = 100.0
MAX_STREET_FACADE_DEPTH_RATIO = 2.5
MAX_FRONTAGE_GAP_RATIO = 0.25
# Taller stock decks have purpose-built retaining assemblies; automatic pads do not.
MAX_UNLINED_PAD_RELIEF_WORLD = 30.0
SECONDARY_STREET_WIDTH_RATIO = 0.35
SECONDARY_STREET_WIDTH_RANGE_WORLD = (40.0, 70.0)
DEFAULT_BLOCK_SIZE_WORLD = (300.0, 700.0)
DEFAULT_DENSITY_RATIO = 0.8
HALF_RATIO = 0.5
QUARTER_TURN_DEGREES = 90.0
SPLIT_OFFSET_RANGE_RATIO = (0.38, 0.62)
MAX_SUBDIVISION_DEPTH = 9
EDGE_OPEN_BLOCK_RATIO = 0.2
DOMINANT_TYPE_SHARE_RATIO = 0.7
BLOCK_GRAIN_RANGE_RATIO = (0.25, 1.0)
LARGEST_TYPE_CAP_PER_BLOCK = 2
COURTYARD_BLOCK_RATIO = 0.25
OPEN_BLOCK_RATIO = 0.25
PLAZA_RATIO = 0.45
ATTEMPTS_PER_BLOCK = 36
MAIN_STREET_DEPTH = 2
MIN_FRONTAGE_ROWS_PER_BLOCK = 2
# A/C visual aspect ratios are 2.719/2.194; square B/D models do not qualify.
FACADE_MIN_WIDTH_DEPTH_RATIO = 2.0
# Mandalore's wall modules nearly touch; positive seams preserve collision clearance.
FACADE_GAP_RANGE_WORLD = (1.0, 3.0)
FRONTAGE_SEARCH_STEP_WORLD = 4.0
FRONTAGE_SAMPLE_SPACING_WORLD = 10.0
# Stock assemblies cover about 99%; reserve one quarter for module ends and crossings.
MIN_FRONTAGE_COVERAGE_RATIO = 0.75
# The entrance's 18.11-unit painted-edge separation rounds to one texture grid cell.
FACADE_SETBACK_WORLD = 20.0
INTERIOR_ATTEMPTS_PER_FOOTPRINT = 24
MAX_INTERIOR_ATTEMPTS_PER_BLOCK = 1600
MIN_TYPE_SIZE_WEIGHT_RATIO = 0.15
FRONTAGE_SETBACK_VARIATION_WORLD = (3.0, 24.0)
HEADING_JITTER_DEGREES = 4.0
EDGE_BAND_RATIO = 0.22
DENSITY_EDGE_BAND_RATIO = 0.08
EDGE_BAND_BLOCK_SIZE_RATIO = 0.25
EDGE_BLOCK_SETBACK_RANGE_RATIO = (0.0, 0.0, 0.55, 0.85)
EDGE_BLOCK_MAX_DEPTH_RATIO = 0.6
EDGE_MIN_DENSITY_RATIO = 0.08
EDGE_MIN_SIZE_RATIO = 0.35
BLOCK_NOISE_RANGE_RATIO = (0.65, 1.0)
WALL_BLOCK_RATIO = 0.32
CLUTTER_BLOCK_RATIO = 0.6
MAX_CLUTTER_PER_BLOCK = 6
CLEARANCE_WORLD = 1.0
GEOMETRY_EPSILON_WORLD = 1e-7
MAX_BLOCKS = 512
LINE_CROSSING_COUNT = 2
AREA_DIMENSIONS = 2
DENSITY_FALLOFF_POWER = 2
MAX_ORIENTATION_VARIATION_DEGREES = 45.0
# Dense stock cities top out at Bespin's 207.67-world facade; allow rounding headroom.
MAX_DISTRICT_BUILDING_HEIGHT_WORLD = 210.0
# Composition: Mandalore's city hangs off two long axis roads, so the first split is a spine
# street placed off-centre across the district's long axis (or away from the map edge it touches).
AXIS_X = "x"
AXIS_Y = "y"
SPINE_OFFSET_RANGE_RATIO = (0.3, 0.7)
SPINE_SPLIT_ATTEMPTS = 9
# Blocks beside the spine stop splitting at this share of the block size range; the farthest use all of it,
# so fine-grained frontage lines the main road and large yards sit at the fringe.
SPINE_NEAR_BLOCK_SIZE_RATIO = 0.3
LANDMARK_BLOCK_USE = "landmark"
MIN_BLOCKS_FOR_LANDMARK_BLOCK = 3
LANDMARK_RING_RADIUS_RATIO = 0.3
LANDMARK_RING_PROP_COUNT = 8
FULL_TURN_DEGREES = 360.0
HALF_TURN_DEGREES = 180.0
# Blocks share street centrelines, so touching blocks (including across a junction corner) are within this gap.
ADJACENT_BLOCK_GAP_WORLD = 1.0
# W4-district census uses straight, nearly collinear footprint runs, not connected wall networks.
RUN_ALIGNMENT_TOLERANCE_DEGREES = 5.0
RUN_LATERAL_TOLERANCE_WORLD = 20.0
RUN_GAP_WORLD = 20.0
BUILDING_RUN_GAP_WORLD = 100.0
# Filled from the shipped land-map census in the recorded test results.
MAX_CONTINUOUS_WALL_RUN_WORLD = 3425.0
MAX_SAME_BUILDING_RUN_COUNT = 2
# Naboo is the narrowest shipped built-prop outline (0.535092).
MIN_DISTRICT_SHORT_LONG_SIDE_RATIO = 0.53
# A (113.881) and C (207.673) bracket this threshold. Bespin has 47 tall / 65
# facades; its tall modules are isolated under the same row-gap measurement.
TALL_FACADE_HEIGHT_WORLD = 150.0
SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO = (0.0, 47 / 65)
SHIPPED_TALL_FACADE_RUN_RANGE_COUNT = (0, 1)
# Composition "frontage" lines every street with facades and closes gaps with walls. "walled" is Mandalore's city
#: wall, half-wall and tunnel modules fence every block as continuous boundaries, facades line only
# the spine, and blocks have no interior fill.
COMPOSITION_FRONTAGE = "frontage"
COMPOSITION_WALLED = "walled"
COMPOSITIONS = (COMPOSITION_FRONTAGE, COMPOSITION_WALLED)
WALLED_BLOCK_WALL_SHARE_RATIO = 1.0
# Mandalore stands its square BUILDFACADE_D modules on rampart crests, never on streets.
TUNNEL_NAME_PART = "TUNNEL"
CREST_FACADE_NAME_PART = "BUILDFACADE"



@dataclass(frozen=True)
class Settings:
    street_width: float = DEFAULT_STREET_WIDTH_WORLD
    block_size: tuple[float, float] = DEFAULT_BLOCK_SIZE_WORLD
    edge_raggedness: float = DEFAULT_EDGE_RAGGEDNESS_RATIO
    orientation_variation: float = DEFAULT_ORIENTATION_VARIATION_DEGREES
    density: float = DEFAULT_DENSITY_RATIO
    seed: int = 0
    spine: bool = True
    # AXIS_X or AXIS_Y; None runs the spine along the district's longer extent.
    spine_axis: str | None = None
    landmark_block: bool = True
    composition: str = COMPOSITION_FRONTAGE


@dataclass(frozen=True)
class ObjectType:
    name: str
    footprint: Footprint
    weight: float = 1.0
    height_world: float = 0.0
    # LAND_OBSTACLE is an XML obstacle-cover proxy, not proof of projectile interception.
    has_obstacle_cover: bool | None = None


def is_facade(building: ObjectType) -> bool:
    width_world: float
    depth_world: float
    width_world, depth_world = sorted(building.footprint[:2], reverse=True)
    return depth_world > 0 and width_world / depth_world >= FACADE_MIN_WIDTH_DEPTH_RATIO


def is_crest_facade(building: ObjectType) -> bool:
    """A square BUILDFACADE module, which a walled city stands on its rampart crests."""
    return CREST_FACADE_NAME_PART in building.name.upper() and not is_facade(building)


def is_tunnel(type_name: str) -> bool:
    return TUNNEL_NAME_PART in type_name.upper()


def prefer_cover_facades(buildings: tuple[ObjectType, ...]) -> tuple[ObjectType, ...]:
    has_cover_facade: bool = any(
        is_facade(entry) and entry.has_obstacle_cover is True for entry in buildings
    )
    if not has_cover_facade:
        return buildings
    # Keep interior variety; only the street-wall palette needs obstacle-cover evidence.
    return tuple(
        entry for entry in buildings
        if not is_facade(entry) or entry.has_obstacle_cover is True
    )


def is_axis_aligned(start: Point, end: Point) -> bool:
    angle_degrees: float = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
    deviation_degrees: float = abs(
        (angle_degrees + QUARTER_TURN_DEGREES * HALF_RATIO) % QUARTER_TURN_DEGREES
        - QUARTER_TURN_DEGREES * HALF_RATIO
    )
    return deviation_degrees <= STREET_AXIS_TOLERANCE_DEGREES


def calculate_interior_height_limit(buildings: tuple[ObjectType, ...]) -> float:
    facade_height_world: float = max(
        (entry.height_world for entry in buildings if is_facade(entry)), default=0.0,
    )
    # Footprint-only contexts cannot measure a skyline; retain the absolute camera cap.
    return (
        facade_height_world * MAX_INTERIOR_FACADE_HEIGHT_RATIO
        if facade_height_world > 0 else MAX_DISTRICT_BUILDING_HEIGHT_WORLD
    )


@dataclass(frozen=True)
class EdgeSetback:
    start: Point
    end: Point
    depth_world: float


@dataclass(frozen=True)
class Block:
    polygon: Polygon
    use: str
    heading: float
    touches_boundary: bool = False
    setbacks: tuple[EdgeSetback, ...] = ()


@dataclass
class BlockCharacter:
    dominant: ObjectType
    largest: ObjectType | None
    grain: float
    courtyard: bool
    placed_count: int = 0
    dominant_count: int = 0
    largest_count: int = 0


@dataclass(frozen=True)
class Placement:
    type_name: str
    position: Point
    heading: float
    footprint: Polygon
    role: str


@dataclass(frozen=True)
class Street:
    points: Polygon
    width_world: float
    is_main: bool


@dataclass(frozen=True)
class FacadePalette:
    """The street-wall facade and interior type that dominate one buildings block."""

    facade: ObjectType | None
    interior: ObjectType | None


@dataclass(frozen=True)
class Layout:
    streets: tuple[Polygon, ...]
    blocks: tuple[Block, ...]
    placements: tuple[Placement, ...]
    main_street_count: int = 0
    street_widths_world: tuple[float, ...] = ()
    effective_min_block_size_world: float = 0.0
    rejected_placements: tuple[tuple[str, int], ...] = ()
    spine_index: int | None = None
    landmark_block_index: int | None = None
    block_palettes: tuple[tuple[int, FacadePalette], ...] = ()


def edges(points: Polygon) -> tuple[tuple[Point, Point], ...]:
    return tuple(zip(points, points[1:] + points[:1]))


def area(polygon: Polygon) -> float:
    return (
        abs(sum(start[0] * end[1] - end[0] * start[1] for start, end in edges(polygon)))
        * HALF_RATIO
    )


def project(point: Point, start: Point, end: Point) -> Point:
    delta_x: float = end[0] - start[0]
    delta_y: float = end[1] - start[1]
    length_squared: float = delta_x * delta_x + delta_y * delta_y
    fraction: float = (
        max(
            0.0,
            min(
                1.0,
                ((point[0] - start[0]) * delta_x + (point[1] - start[1]) * delta_y)
                / length_squared,
            ),
        )
        if length_squared
        else 0.0
    )
    return start[0] + fraction * delta_x, start[1] + fraction * delta_y


def distance(point: Point, start: Point, end: Point) -> float:
    return math.dist(point, project(point, start, end))


def contains_point(polygon: Polygon, point: Point) -> bool:
    inside = False
    for start, end in edges(polygon):
        if distance(point, start, end) <= GEOMETRY_EPSILON_WORLD:
            return True
        if (start[1] > point[1]) != (end[1] > point[1]):
            crossing_x: float = start[0] + (point[1] - start[1]) * (
                end[0] - start[0]
            ) / (end[1] - start[1])
            if point[0] < crossing_x:
                inside = not inside
    return inside


def bounds(polygon: Polygon) -> tuple[float, float, float, float]:
    return (
        min(point[0] for point in polygon),
        min(point[1] for point in polygon),
        max(point[0] for point in polygon),
        max(point[1] for point in polygon),
    )


def intersects(first: Polygon, second: Polygon) -> bool:
    first_min_x, first_min_y, first_max_x, first_max_y = bounds(first)
    second_min_x, second_min_y, second_max_x, second_max_y = bounds(second)
    if first_max_x < second_min_x or second_max_x < first_min_x:
        return False
    if first_max_y < second_min_y or second_max_y < first_min_y:
        return False
    # Separating axes test uses the complete obstacle rectangle, not occupancy samples.
    for polygon in (first, second):
        for start, end in edges(polygon):
            axis: np.ndarray = np.array((start[1] - end[1], end[0] - start[0]))
            left: np.ndarray = np.asarray(first) @ axis
            right: np.ndarray = np.asarray(second) @ axis
            if left.max() < right.min() or right.max() < left.min():
                return False
    return True


def crosses_street(rectangle: Polygon, street: Polygon, width: float) -> bool:
    min_x, min_y, max_x, max_y = bounds(rectangle)
    clearance_world: float = width * HALF_RATIO + CLEARANCE_WORLD
    for start, end in itertools.pairwise(street):
        if (
            max(start[0], end[0]) + clearance_world < min_x
            or min(start[0], end[0]) - clearance_world > max_x
        ):
            continue
        if (
            max(start[1], end[1]) + clearance_world < min_y
            or min(start[1], end[1]) - clearance_world > max_y
        ):
            continue
        if contains_point(rectangle, start) or contains_point(rectangle, end):
            return True
        for corner, following in edges(rectangle):
            if segments_cross(corner, following, start, end):
                return True
            separation: float = min(
                distance(corner, start, end),
                distance(start, corner, following),
                distance(end, corner, following),
            )
            if separation <= width * HALF_RATIO + CLEARANCE_WORLD:
                return True
    return False


def segments_cross(first: Point, second: Point, third: Point, fourth: Point) -> bool:
    def side(start: Point, end: Point, point: Point) -> float:
        return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (
            point[0] - start[0]
        )

    return (
        side(first, second, third) * side(first, second, fourth) < 0
        and side(third, fourth, first) * side(third, fourth, second) < 0
    )


def contains_rectangle(polygon: Polygon, rectangle: Polygon) -> bool:
    if not all(contains_point(polygon, point) for point in rectangle):
        return False
    return not any(
        segments_cross(*boundary, *edge)
        for boundary in edges(polygon)
        for edge in edges(rectangle)
    )


def rectangle(position: Point, heading: float, footprint: Footprint) -> Polygon:
    width, height, offset_x, offset_y = footprint
    angle: float = math.radians(heading)
    cosine: float = math.cos(angle)
    sine: float = math.sin(angle)
    return tuple(
        (position[0] + cosine * x - sine * y, position[1] + sine * x + cosine * y)
        for x, y in (
            (offset_x, offset_y),
            (offset_x + width, offset_y),
            (offset_x + width, offset_y + height),
            (offset_x, offset_y + height),
        )
    )


def _split(
    polygon: Polygon, angle: float, fraction: float, jog: float
) -> tuple[Polygon, Polygon, Polygon] | None:
    normal: np.ndarray = np.array((-math.sin(angle), math.cos(angle)))
    # Exact zero keeps a grid vertex on a generated axis edge after rasterization.
    normal[np.abs(normal) < GEOMETRY_EPSILON_WORLD] = 0.0
    values: np.ndarray = np.asarray(polygon) @ normal
    offset: float = float(values.min() + fraction * np.ptp(values))
    halves: list[list[Point]] = [[], []]
    crossings: list[Point] = []
    for start, end in edges(polygon):
        start_side: float = float(np.asarray(start) @ normal - offset)
        end_side: float = float(np.asarray(end) @ normal - offset)
        halves[int(start_side < 0)].append(start)
        if start_side * end_side < 0:
            crossing: Point = tuple(
                np.asarray(start)
                + start_side / (start_side - end_side) * np.subtract(end, start)
            )
            crossings.append(crossing)
            for half in halves:
                half.append(crossing)
    # A concave boundary can cross a line repeatedly; retain that block rather than bridge a gap.
    if len(crossings) != LINE_CROSSING_COUNT:
        return None
    midpoint: Point = tuple(
        np.mean(crossings, axis=0) + jog * math.dist(*crossings) * normal
    )
    if not PolygonShape(polygon).contains(np.asarray((midpoint,))).all():
        return None
    for half in halves:
        for index, start in enumerate(half):
            if start in crossings and half[(index + 1) % len(half)] in crossings:
                half.insert(index + 1, midpoint)
                break
    return tuple(halves[0]), tuple(halves[1]), (crossings[0], midpoint, crossings[1])


def _has_buildable_depth(polygon: Polygon, minimum_world: float) -> bool:
    # Area alone accepts thin slivers whose opposing street setbacks consume their depth.
    points: np.ndarray = np.asarray(polygon)
    for start, end in edges(polygon):
        direction: np.ndarray = np.subtract(end, start)
        length_world: float = float(np.linalg.norm(direction))
        if length_world <= GEOMETRY_EPSILON_WORLD:
            continue
        normal: np.ndarray = np.array((-direction[1], direction[0])) / length_world
        if float(np.ptp(points @ normal)) < minimum_world:
            return False
    return True


def choose_spine_axis(polygon: Polygon) -> str:
    span: np.ndarray = np.ptp(np.asarray(polygon), axis=0)
    return AXIS_X if span[0] >= span[1] else AXIS_Y


def _split_spine(
    polygon: Polygon, settings: Settings, rng: random.Random
) -> tuple[Polygon, Polygon, Polygon] | None:
    axis: str = settings.spine_axis or choose_spine_axis(polygon)
    # A street running along x is a split line of constant y (angle 0); along y it is vertical.
    angle: float = 0.0 if axis == AXIS_X else math.pi * HALF_RATIO
    for _ in range(SPINE_SPLIT_ATTEMPTS):
        split: tuple[Polygon, Polygon, Polygon] | None = _split(
            polygon, angle, rng.uniform(*SPINE_OFFSET_RANGE_RATIO), 0.0
        )
        if split is not None and all(
            _has_buildable_depth(half, settings.block_size[0]) for half in split[:2]
        ):
            return split
    return None


def _calculate_block_size_limit_world(
    boundary: Polygon, settings: Settings, spine: Street | None, reach_world: float
) -> float:
    if spine is None or reach_world <= GEOMETRY_EPSILON_WORLD:
        return settings.block_size[1]
    centre: Point = tuple(np.mean(boundary, axis=0))
    distance_ratio: float = min(1.0, distance(centre, spine.points[0], spine.points[-1]) / reach_world)
    share_ratio: float = SPINE_NEAR_BLOCK_SIZE_RATIO + (1.0 - SPINE_NEAR_BLOCK_SIZE_RATIO) * distance_ratio
    return settings.block_size[0] + (settings.block_size[1] - settings.block_size[0]) * share_ratio


def _subdivide(
    polygon: Polygon, settings: Settings, rng: random.Random, main_street_depth: int
) -> tuple[list[Polygon], list[Street], int, Street | None]:
    pending: list[tuple[Polygon, int]] = [(polygon, 0)]
    blocks: list[Polygon] = []
    streets: list[Street] = []
    main_street_count = 0
    spine: Street | None = None
    spine_split: tuple[Polygon, Polygon, Polygon] | None = (
        _split_spine(polygon, settings, rng) if settings.spine else None
    )
    if spine_split is not None:
        spine = Street(spine_split[2], settings.street_width, True)
        streets.append(spine)
        main_street_count += 1
        pending = [(spine_split[0], 1), (spine_split[1], 1)]
    reach_world: float = (
        max(distance(point, spine.points[0], spine.points[-1]) for point in polygon)
        if spine is not None else 0.0
    )
    while pending:
        boundary, depth = pending.pop()
        span: np.ndarray = np.ptp(np.asarray(boundary), axis=0)
        # Equivalent square size avoids endlessly splitting the bounding boxes of angled blocks.
        size_world: float = math.sqrt(area(boundary))
        size_limit_world: float = _calculate_block_size_limit_world(boundary, settings, spine, reach_world)
        if size_world <= size_limit_world or depth >= MAX_SUBDIVISION_DEPTH:
            blocks.append(boundary)
            continue
        base_angle: float = math.pi * HALF_RATIO if span[0] > span[1] else 0.0
        # Terrain paint resolves per vertex, so generated streets keep map-axis edges.
        angle: float = base_angle
        split: tuple[Polygon, Polygon, Polygon] | None = _split(
            boundary,
            angle,
            rng.uniform(*SPLIT_OFFSET_RANGE_RATIO),
            0.0,
        )
        if split is None:
            blocks.append(boundary)
            continue
        has_buildable_halves: bool = (
            min(area(split[0]), area(split[1]))
            >= settings.block_size[0] ** AREA_DIMENSIONS
            and all(
                _has_buildable_depth(half, settings.block_size[0]) for half in split[:2]
            )
        )
        if not has_buildable_halves:
            blocks.append(boundary)
            continue
        first, second, street = split
        is_main: bool = depth < main_street_depth
        streets.append(
            Street(
                street,
                settings.street_width if is_main else secondary_street_width(settings),
                is_main,
            )
        )
        main_street_count += int(depth < main_street_depth)
        pending.extend(((first, depth + 1), (second, depth + 1)))
        if len(pending) + len(blocks) > MAX_BLOCKS:
            raise ValueError("District has too many blocks; increase block_size_range")
    return blocks, streets, main_street_count, spine


def _choose_building_type(
    types: tuple[ObjectType, ...],
    taper: float,
    character: BlockCharacter,
    rng: random.Random,
    previous_large: bool = False,
) -> ObjectType | None:
    can_place_largest: bool = (
        character.largest_count < LARGEST_TYPE_CAP_PER_BLOCK and not previous_large
    )
    available: tuple[ObjectType, ...] = tuple(
        entry for entry in types if entry != character.largest or can_place_largest
    )
    if not available:
        return None
    # Dominance follows successful placements so rejected large footprints cannot dilute it.
    if (
        character.dominant_count
        < (character.placed_count + 1) * DOMINANT_TYPE_SHARE_RATIO
    ):
        if character.dominant in available:
            return character.dominant
    return _choose_type(available, taper * character.grain, rng)


def _record_building(character: BlockCharacter, selected: ObjectType) -> None:
    character.placed_count += 1
    character.dominant_count += int(selected == character.dominant)
    character.largest_count += int(selected == character.largest)


def edge_factor(
    point: Point, polygon: Polygon, settings: Settings, band_world: float | None = None
) -> float:
    if band_world is None:
        band_world = float(min(np.ptp(np.asarray(polygon), axis=0))) * EDGE_BAND_RATIO
    depth_ratio: float = min(
        1.0, min(distance(point, *edge) for edge in edges(polygon)) / band_world
    )
    return 1.0 - settings.edge_raggedness * (1.0 - depth_ratio)


def calculate_edge_band_world(polygon: Polygon, minimum_block_size_world: float) -> float:
    # Size can taper over several rows; density must recover within the outermost row.
    return min(
        float(min(np.ptp(np.asarray(polygon), axis=0))) * DENSITY_EDGE_BAND_RATIO,
        minimum_block_size_world * EDGE_BAND_BLOCK_SIZE_RATIO,
    )


def _density_factor(point: Point, polygon: Polygon, settings: Settings) -> float:
    return edge_factor(point, polygon, settings, calculate_edge_band_world(polygon, settings.block_size[0]))


def _choose_type(
    types: tuple[ObjectType, ...], taper: float, rng: random.Random
) -> ObjectType:
    largest_area_world: float = max(
        entry.footprint[0] * entry.footprint[1] for entry in types
    )
    weights: list[float] = []
    for entry in types:
        size_ratio: float = entry.footprint[0] * entry.footprint[1] / largest_area_world
        desired_ratio: float = max(EDGE_MIN_SIZE_RATIO, taper)
        weights.append(
            entry.weight
            * max(MIN_TYPE_SIZE_WEIGHT_RATIO, 1.0 - abs(size_ratio - desired_ratio))
        )
    return rng.choices(types, weights=weights)[0]


def _try_place_and_occupy(
    centre: Point,
    heading: float,
    selected: ObjectType,
    block: Block,
    streets: tuple[Street, ...],
    role: str,
    occupied: list[Polygon],
    rejection_counts: Counter[str] | None = None,
) -> Placement | None:
    # Footprints describe an offset from the model pivot, which need not be their centre.
    width: float
    height: float
    offset_x: float
    offset_y: float
    width, height, offset_x, offset_y = selected.footprint
    angle: float = math.radians(heading)
    centre_x: float = offset_x + width * HALF_RATIO
    centre_y: float = offset_y + height * HALF_RATIO
    position: Point = (
        centre[0] - math.cos(angle) * centre_x + math.sin(angle) * centre_y,
        centre[1] - math.sin(angle) * centre_x - math.cos(angle) * centre_y,
    )
    footprint: Polygon = rectangle(position, heading, selected.footprint)
    if any(
        min(distance(corner, setback.start, setback.end) for corner in footprint)
        < setback.depth_world
        for setback in block.setbacks
    ):
        if rejection_counts is not None:
            rejection_counts["boundary_setback"] += 1
        return None
    if not contains_rectangle(block.polygon, footprint):
        if rejection_counts is not None:
            rejection_counts["outside_block"] += 1
        return None
    if any(
        crosses_street(footprint, street.points, street.width_world) for street in streets
    ):
        if rejection_counts is not None:
            rejection_counts["street_corridor"] += 1
        return None
    if any(intersects(footprint, other) for other in occupied):
        if rejection_counts is not None:
            rejection_counts["occupied"] += 1
        return None
    occupied.append(footprint)
    return Placement(selected.name, position, heading, footprint, role)


def clip_street_runs(polygon: Polygon, street: Street) -> tuple[Street, ...]:
    """Keep separate in-block intervals so concave gaps cannot become frontage."""
    runs: list[Street] = []
    for start, end in itertools.pairwise(street.points):
        delta: np.ndarray = np.subtract(end, start)
        fractions: set[float] = {0.0, 1.0}
        for first, second in edges(polygon):
            edge: np.ndarray = np.subtract(second, first)
            offset: np.ndarray = np.subtract(first, start)
            determinant: float = float(delta[0] * edge[1] - delta[1] * edge[0])
            if abs(determinant) <= GEOMETRY_EPSILON_WORLD:
                continue
            along: float = float((offset[0] * edge[1] - offset[1] * edge[0]) / determinant)
            across: float = float((offset[0] * delta[1] - offset[1] * delta[0]) / determinant)
            if 0 <= along <= 1 and 0 <= across <= 1:
                fractions.add(along)
        for lower, upper in itertools.pairwise(sorted(fractions)):
            midpoint: Point = tuple(np.asarray(start) + delta * (lower + upper) * HALF_RATIO)
            if not contains_point(polygon, midpoint):
                continue
            points: Polygon = tuple(tuple(np.asarray(start) + delta * fraction) for fraction in (lower, upper))
            if math.dist(*points) > GEOMETRY_EPSILON_WORLD:
                runs.append(Street(points, street.width_world, street.is_main))
    return tuple(runs)


def _choose_non_repeating_type(selected: ObjectType, types: tuple[ObjectType, ...]) -> ObjectType | None:
    """The other type closest in size to ``selected``, or None when the palette has no other type."""
    alternatives: tuple[ObjectType, ...] = tuple(entry for entry in types if entry.name != selected.name)
    if not alternatives:
        return None
    return min(alternatives, key=lambda entry: (
        abs(max(entry.footprint[:2]) - max(selected.footprint[:2])), -entry.weight, entry.name,
    ))


def _measure_junction_clearance_world(point: Point, direction: np.ndarray, streets: tuple[Street, ...]) -> float:
    clearance_world = 0.0
    for street in streets:
        for start, end in itertools.pairwise(street.points):
            delta: np.ndarray = np.subtract(end, start)
            crossing: float = float(direction[0] * delta[1] - direction[1] * delta[0])
            if abs(crossing) <= GEOMETRY_EPSILON_WORLD:
                continue
            if distance(point, start, end) <= GEOMETRY_EPSILON_WORLD:
                clearance_world = max(clearance_world, street.width_world * HALF_RATIO + CLEARANCE_WORLD)
    return clearance_world


def _choose_frontage_heading(
    selected: ObjectType,
    position: Point,
    fallback_degrees: float,
    front_degrees: float,
    run_degrees: float,
) -> float:
    if not is_structure_type(selected.name):
        return fallback_degrees
    heading: float = resolve_structure_heading(
        selected.name,
        position,
        FacingContext(
            target_bearing_degrees=front_degrees, wall_run_degrees=run_degrees
        ),
    )
    if read_front_profile(selected.name).wall_axis_degrees is not None:
        return heading
    long_axis_degrees: float = _measure_long_axis_degrees(selected, heading)
    # A supplied catalogue can reuse a stock name with different geometry.
    # Keep its measured frontage along the street when that conflicts with the stock front.
    if (
        angular_error_degrees(long_axis_degrees, run_degrees, "axial")
        > FRONTAGE_AXIS_TOLERANCE_DEGREES
    ):
        return fallback_degrees
    return heading


def _measure_long_axis_degrees(selected: ObjectType, heading: float) -> float:
    # Footprints are (width, depth) at heading 0, so a deeper-than-wide model runs a quarter turn from its heading.
    return heading + (QUARTER_TURN_DEGREES if selected.footprint[1] > selected.footprint[0] else 0.0)


def _populate_frontages(
    block: Block,
    boundary: Polygon,
    streets: tuple[Street, ...],
    types: tuple[ObjectType, ...],
    settings: Settings,
    rng: random.Random,
    occupied: list[Polygon],
    character: BlockCharacter,
    rejection_counts: Counter[str] | None = None,
    *,
    role: str = "buildings",
    row_depth_world: float | None = None,
    dominant_facade: ObjectType | None = None,
    frontage_streets: tuple[Street, ...] | None = None,
) -> list[Placement]:
    if role == "buildings":
        types = tuple(entry for entry in types if is_facade(entry))
    if not types:
        return []
    smallest_type: ObjectType = min(types, key=lambda entry: max(entry.footprint[:2]))
    # Frontages have their own dominant facade; interior character cannot select towers here.
    # The block's assigned palette fixes it so neighbouring street walls change type.
    dominant: ObjectType = (
        dominant_facade if dominant_facade in types else _choose_type(types, character.grain, rng)
    )
    character = BlockCharacter(dominant, None, character.grain, False)
    result: list[Placement] = []
    lined_streets: tuple[Street, ...] = streets if frontage_streets is None else frontage_streets
    runs: tuple[Street, ...] = tuple(run for street in lined_streets for run in clip_street_runs(block.polygon, street))
    run: Street
    side: float
    for run, side in itertools.product(runs, (-1.0, 1.0)):
        start: Point
        end: Point
        start, end = run.points
        midpoint: Point = tuple(np.mean(run.points, axis=0))
        street_width_world: float = run.width_world
        length_world: float = math.dist(start, end)
        direction: np.ndarray = np.subtract(end, start) / length_world
        inward: np.ndarray = np.array((-direction[1], direction[0])) * side
        # A boundary street has one buildable side; a supplied lane can cross a block.
        probe: Point = tuple(np.asarray(midpoint) + inward * CLEARANCE_WORLD)
        if not contains_point(block.polygon, probe):
            continue
        # Density chooses complete runs, so accepted rows keep their street wall intact.
        density_ratio: float = settings.density
        if role == "buildings" and rng.random() > density_ratio:
            continue
        # Start after a crossing corridor rather than wasting the first full facade slot.
        cursor_world: float = _measure_junction_clearance_world(start, direction, streets) + rng.uniform(*FACADE_GAP_RANGE_WORLD)
        previous_large = False
        retry_smallest_wall = False
        previous_type_name = ""
        same_type_count = 0
        while cursor_world < length_world:
            frontage: np.ndarray = np.asarray(start) + direction * cursor_world
            taper: float = edge_factor(tuple(frontage), boundary, settings)
            selected: ObjectType | None = (
                _choose_building_type(types, taper, character, rng, previous_large)
                if role == "buildings" else _choose_type(types, taper, rng)
            )
            if retry_smallest_wall:
                selected = smallest_type
            if selected is None:
                break
            is_repeated_building: bool = (
                role == "buildings" and same_type_count >= MAX_SAME_BUILDING_RUN_COUNT
                and selected.name == previous_type_name
            )
            replacement: ObjectType | None = (
                _choose_non_repeating_type(selected, types) if is_repeated_building else selected
            )
            if replacement is None:
                # No other type fits, so a gap ends the run instead.
                cursor_world += BUILDING_RUN_GAP_WORLD + CLEARANCE_WORLD
                same_type_count = 0
                continue
            selected = replacement
            previous_large = selected == character.largest
            width_world: float
            depth_world: float
            width_world, depth_world = sorted(selected.footprint[:2], reverse=True)
            frontage = np.asarray(start) + direction * (cursor_world + width_world * HALF_RATIO)
            setback_world: float = (street_width_world + (row_depth_world or depth_world)) * HALF_RATIO + FACADE_SETBACK_WORLD
            position: Point = tuple(frontage + inward * setback_world)
            # The negative short axis faces the street; long sides follow the run exactly.
            heading: float = math.degrees(math.atan2(inward[1], inward[0]))
            if selected.footprint[0] >= selected.footprint[1]:
                heading -= QUARTER_TURN_DEGREES
            heading = _choose_frontage_heading(
                selected, position, heading,
                math.degrees(math.atan2(-inward[1], -inward[0])),
                math.degrees(math.atan2(direction[1], direction[0])))
            placed: Placement | None = _try_place_and_occupy(
                position, heading, selected, block, streets, role, occupied, rejection_counts,
            )
            can_retry_smallest_wall: bool = (
                role == "walls" and placed is None and selected != smallest_type
            )
            if can_retry_smallest_wall:
                # Short corner gaps must not be skipped when a larger random module fails.
                retry_smallest_wall = True
                continue
            retry_smallest_wall = False
            # A rejected module must not consume a whole shop-width of usable wall.
            cursor_world += (width_world + rng.uniform(*FACADE_GAP_RANGE_WORLD)
                             if placed is not None else FRONTAGE_SEARCH_STEP_WORLD)
            if placed is not None:
                result.append(placed)
                same_type_count = same_type_count + 1 if selected.name == previous_type_name else 1
                previous_type_name = selected.name
                _record_building(character, selected)
    return result


def nearest_street_heading(point: Point, streets: tuple[Street, ...]) -> float:
    start: Point
    end: Point
    start, end = min(
        (segment for street in streets for segment in itertools.pairwise(street.points)),
        key=lambda segment: distance(point, *segment),
    )
    return math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))


def _is_in_frontage_band(
    point: Point, selected: ObjectType, streets: tuple[Street, ...], facade_depth_world: float,
) -> bool:
    # Interiors cannot turn a deliberate frontage opening into a row of towers.
    building_radius_world: float = max(selected.footprint[:2]) * HALF_RATIO
    return any(
        distance(point, start, end)
        < street.width_world * HALF_RATIO + FACADE_SETBACK_WORLD + facade_depth_world + building_radius_world
        for street in streets
        for start, end in itertools.pairwise(street.points)
    )


def _populate_block(
    block: Block,
    boundary: Polygon,
    streets: tuple[Street, ...],
    types: tuple[ObjectType, ...],
    role: str,
    settings: Settings,
    rng: random.Random,
    occupied: list[Polygon],
    rejection_counts: Counter[str] | None = None,
    palette: FacadePalette | None = None,
    frontage_streets: tuple[Street, ...] | None = None,
) -> list[Placement]:
    result: list[Placement] = []
    character: BlockCharacter | None = None
    facade_depth_world: float = max((min(entry.footprint[:2]) for entry in types if is_facade(entry)), default=0.0)
    if role == "buildings":
        largest: ObjectType | None = (
            max(types, key=lambda entry: entry.footprint[0] * entry.footprint[1])
            if len(types) > 1
            else None
        )
        # A capped landmark cannot supply most of a block without breaking its cap.
        dominant_types: tuple[ObjectType, ...] = tuple(
            entry for entry in types if entry != largest
        )
        centre: Point = tuple(np.mean(block.polygon, axis=0))
        grain: float = rng.uniform(*BLOCK_GRAIN_RANGE_RATIO) * edge_factor(
            centre, boundary, settings
        )
        has_palette_interior: bool = palette is not None and palette.interior in dominant_types
        # Boundary blocks need interior fill so frontage cannot dictate the silhouette; walled blocks have none.
        is_courtyard: bool = settings.composition == COMPOSITION_WALLED or (
            rng.random() < COURTYARD_BLOCK_RATIO and not block.touches_boundary)
        character = BlockCharacter(
            palette.interior if has_palette_interior else _choose_type(dominant_types, grain, rng),
            largest,
            grain,
            is_courtyard,
        )
        result.extend(
            _populate_frontages(
                block, boundary, streets, types, settings, rng, occupied, character, rejection_counts,
                dominant_facade=palette.facade if palette is not None else None, frontage_streets=frontage_streets,
            )
        )
    if character is not None and character.courtyard:
        return result
    if role == "buildings":
        interior_types: tuple[ObjectType, ...] = tuple(entry for entry in types if not is_facade(entry))
        types = interior_types or types
        if character is not None and character.dominant not in types:
            dominant_types: tuple[ObjectType, ...] = tuple(entry for entry in types if entry != character.largest) or types
            character.dominant = _choose_type(dominant_types, character.grain, rng)
    lower: np.ndarray = np.min(block.polygon, axis=0)
    upper: np.ndarray = np.max(block.polygon, axis=0)
    smallest_area_world: float = min(
        entry.footprint[0] * entry.footprint[1] for entry in types
    )
    attempts: int = (
        max(
            ATTEMPTS_PER_BLOCK,
            min(
                MAX_INTERIOR_ATTEMPTS_PER_BLOCK,
                int(area(block.polygon) / smallest_area_world)
                * INTERIOR_ATTEMPTS_PER_FOOTPRINT,
            ),
        )
        if role == "buildings"
        else ATTEMPTS_PER_BLOCK
    )
    noise_ratio: float = rng.uniform(*BLOCK_NOISE_RANGE_RATIO)
    for _ in range(attempts):
        point: Point = (
            rng.uniform(lower[0], upper[0]),
            rng.uniform(lower[1], upper[1]),
        )
        if not contains_point(block.polygon, point):
            continue
        taper: float = edge_factor(point, boundary, settings)
        if (
            rng.random()
            > settings.density
            * max(
                EDGE_MIN_DENSITY_RATIO,
                _density_factor(point, boundary, settings) ** DENSITY_FALLOFF_POWER,
            )
            * noise_ratio
        ):
            continue
        selected: ObjectType | None = (
            _choose_building_type(types, taper, character, rng)
            if character is not None
            else _choose_type(types, taper, rng)
        )
        if selected is None:
            continue
        has_reserved_frontage: bool = role == "buildings" and facade_depth_world > 0 and not is_facade(selected)
        if has_reserved_frontage:
            if _is_in_frontage_band(point, selected, streets, facade_depth_world):
                continue
        heading: float = block.heading
        if role == "buildings":
            heading = nearest_street_heading(point, streets)
        if role == "walls":
            start, end = min(
                edges(block.polygon), key=lambda edge: distance(point, *edge)
            )
            frontage: Point = project(point, start, end)
            inward: np.ndarray = np.subtract(point, frontage)
            length_world: float = float(np.linalg.norm(inward))
            if length_world <= GEOMETRY_EPSILON_WORLD:
                continue
            heading = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
            if selected.footprint[1] > selected.footprint[0]:
                heading -= QUARTER_TURN_DEGREES
            nearest_street: Street = min(
                streets,
                key=lambda street: min(
                    distance(frontage, *segment)
                    for segment in itertools.pairwise(street.points)
                ),
            )
            setback_world: float = (
                nearest_street.width_world + min(selected.footprint[:2])
            ) * HALF_RATIO + rng.uniform(*FRONTAGE_SETBACK_VARIATION_WORLD)
            point = tuple(np.asarray(frontage) + inward / length_world * setback_world)
        jitter_degrees: float = (
            min(settings.orientation_variation, HEADING_JITTER_DEGREES)
            if role == "buildings" else HEADING_JITTER_DEGREES
        )
        heading += rng.uniform(-jitter_degrees, jitter_degrees)
        if is_structure_type(selected.name):
            heading = resolve_structure_heading(selected.name, point, FacingContext(
                target_bearing_degrees=heading,
                wall_run_degrees=_measure_long_axis_degrees(selected, heading) if role == "walls" else None))
        placed: Placement | None = _try_place_and_occupy(
            point, heading, selected, block, streets, role, occupied, rejection_counts
        )
        if placed is None:
            continue
        result.append(placed)
        if character is not None:
            _record_building(character, selected)
        if role == "walls" or (role == "clutter" and len(result) >= MAX_CLUTTER_PER_BLOCK):
            break
    return result


def _choose_boundary_setbacks(
    block: Polygon, boundary: Polygon, settings: Settings, rng: random.Random
) -> tuple[EdgeSetback, ...]:
    setbacks: list[EdgeSetback] = []
    for start, end in edges(boundary):
        if not any(
            distance(point, start, end) <= GEOMETRY_EPSILON_WORLD for point in block
        ):
            continue
        # Block-scale recesses break frontage alignment without hollowing out the core.
        depth_world: float = min(
            max(distance(point, start, end) for point in block),
            settings.block_size[0] * EDGE_BLOCK_MAX_DEPTH_RATIO,
        )
        setback_world: float = (
            depth_world
            * rng.choice(EDGE_BLOCK_SETBACK_RANGE_RATIO)
            * settings.edge_raggedness
        )
        if setback_world > GEOMETRY_EPSILON_WORLD:
            setbacks.append(EdgeSetback(start, end, setback_world))
    return tuple(setbacks)


def _populate_landmark_block(
    block: Block,
    streets: tuple[Street, ...],
    types: tuple[ObjectType, ...],
    rng: random.Random,
    occupied: list[Polygon],
    rejection_counts: Counter[str],
) -> list[Placement]:
    # The landmark block stays open as a plaza: one centrepiece ringed by smaller props.
    if not types:
        return []
    centrepiece: ObjectType = max(types, key=lambda entry: entry.footprint[0] * entry.footprint[1])
    ring_types: tuple[ObjectType, ...] = tuple(entry for entry in types if entry != centrepiece) or types
    centre: Point = tuple(np.mean(block.polygon, axis=0))
    result: list[Placement] = []
    centre_heading: float = (resolve_structure_heading(centrepiece.name, centre, FacingContext(target_bearing_degrees=block.heading))
                             if is_structure_type(centrepiece.name) else block.heading)
    placed: Placement | None = _try_place_and_occupy(
        centre, centre_heading, centrepiece, block, streets, LANDMARK_BLOCK_USE, occupied, rejection_counts,
    )
    if placed is not None:
        result.append(placed)
    ring_radius_world: float = float(min(np.ptp(np.asarray(block.polygon), axis=0))) * LANDMARK_RING_RADIUS_RATIO
    start_degrees: float = rng.uniform(0.0, FULL_TURN_DEGREES)
    for index in range(LANDMARK_RING_PROP_COUNT):
        angle_degrees: float = start_degrees + index * FULL_TURN_DEGREES / LANDMARK_RING_PROP_COUNT
        angle: float = math.radians(angle_degrees)
        point: Point = (centre[0] + ring_radius_world * math.cos(angle), centre[1] + ring_radius_world * math.sin(angle))
        selected: ObjectType = _choose_type(ring_types, 1.0, rng)
        # Ring props face the centrepiece.
        heading: float = angle_degrees + HALF_TURN_DEGREES
        if is_structure_type(selected.name):
            heading = resolve_structure_heading(selected.name, point, FacingContext(clearing_centre=centre))
        placed = _try_place_and_occupy(
            point, heading, selected, block, streets, LANDMARK_BLOCK_USE, occupied, rejection_counts,
        )
        if placed is not None:
            result.append(placed)
    return result


def _are_blocks_adjacent(first: Polygon, second: Polygon) -> bool:
    return any(
        distance(point, *edge) <= ADJACENT_BLOCK_GAP_WORLD
        for polygon, other in ((first, second), (second, first))
        for point in polygon
        for edge in edges(other)
    )


def _choose_landmark_block_index(blocks: list[Block], spine: Street | None) -> int | None:
    if len(blocks) < MIN_BLOCKS_FOR_LANDMARK_BLOCK:
        return None
    # A plaza on the spine reads as the city's centre of gravity; interior blocks keep it off the ragged fringe.
    touching_spine: list[int] = [
        index for index, block in enumerate(blocks)
        if spine is not None and any(
            distance(point, start, end) <= ADJACENT_BLOCK_GAP_WORLD
            for point in block.polygon
            for start, end in itertools.pairwise(spine.points)
        )
    ]
    interior: list[int] = [index for index in touching_spine if not blocks[index].touches_boundary]
    candidates: list[int] = interior or touching_spine or list(range(len(blocks)))
    median_area_world: float = float(np.median([area(blocks[index].polygon) for index in candidates]))
    return min(candidates, key=lambda index: abs(area(blocks[index].polygon) - median_area_world))


def list_facade_palettes(building_types: tuple[ObjectType, ...]) -> tuple[FacadePalette, ...]:
    facades: list[ObjectType | None] = [entry for entry in building_types if is_facade(entry)] or [None]
    interiors: list[ObjectType] = [entry for entry in building_types if not is_facade(entry)]
    largest: ObjectType | None = (
        max(building_types, key=lambda entry: entry.footprint[0] * entry.footprint[1])
        if len(building_types) > 1 else None
    )
    # The capped largest type cannot dominate a block, so it never names a palette.
    palette_interiors: list[ObjectType | None] = [entry for entry in interiors if entry != largest] or [None]
    return tuple(FacadePalette(facade, interior) for facade in facades for interior in palette_interiors)


def assign_block_palettes(
    blocks: list[Block], palettes: tuple[FacadePalette, ...], rng: random.Random
) -> dict[int, FacadePalette]:
    """Greedy colouring: no two touching buildings blocks share a palette while enough palettes exist."""
    assigned: dict[int, FacadePalette] = {}
    buildings: list[int] = [index for index, block in enumerate(blocks) if block.use == "buildings"]
    for index in buildings:
        neighbours: list[int] = [
            other for other in buildings
            if other in assigned and _are_blocks_adjacent(blocks[index].polygon, blocks[other].polygon)
        ]
        used: set[FacadePalette] = {assigned[other] for other in neighbours}
        free: list[FacadePalette] = [palette for palette in palettes if palette not in used]
        # Prefer a facade no neighbour shows, so the street wall changes type across a junction.
        neighbour_facades: set[ObjectType | None] = {palette.facade for palette in used}
        preferred: list[FacadePalette] = [
            palette for palette in free if palette.facade not in neighbour_facades
        ] or free or list(palettes)
        assigned[index] = rng.choice(preferred)
    return assigned


def secondary_street_width(settings: Settings) -> float:
    # Secondary lanes stay navigable without consuming the depth of gameplay avenues.
    width_world: float = max(
        SECONDARY_STREET_WIDTH_RANGE_WORLD[0],
        min(
            SECONDARY_STREET_WIDTH_RANGE_WORLD[1],
            settings.street_width * SECONDARY_STREET_WIDTH_RATIO,
        ),
    )
    return min(settings.street_width, width_world)


def effective_min_block_size(settings: Settings, types: tuple[ObjectType, ...]) -> float:
    if not types:
        return settings.block_size[0]
    smallest_depth_world: float = min(max(entry.footprint[:2]) for entry in types)
    # Opposing frontages need two building rows after corridor clearance and setbacks.
    buildable_size_world: float = (
        settings.street_width
        + MIN_FRONTAGE_ROWS_PER_BLOCK * smallest_depth_world
        + FRONTAGE_SETBACK_VARIATION_WORLD[1] / HALF_RATIO
    )
    return max(settings.block_size[0], buildable_size_world)


@dataclass(frozen=True)
class BlockPalettes:
    """The object types one block may draw from, with its assigned facade palette."""

    buildings: tuple[ObjectType, ...]
    walls: tuple[ObjectType, ...]
    clutter: tuple[ObjectType, ...]
    landmark: tuple[ObjectType, ...]
    facade_palette: FacadePalette | None


def _classify_blocks(
    boundaries: list[Polygon], polygon: Polygon, network: tuple[Street, ...], settings: Settings,
) -> list[Block]:
    blocks: list[Block] = []
    use_rng: random.Random = random.Random(settings.seed)
    edge_rng: random.Random = random.Random(f"{settings.seed}:edge_blocks")
    for boundary in boundaries:
        centre: Point = tuple(np.mean(boundary, axis=0))
        segment: tuple[Point, Point] = min(
            (
                segment
                for street in network
                for segment in itertools.pairwise(street.points)
            ),
            key=lambda segment: distance(centre, *segment),
        )
        heading: float = math.degrees(
            math.atan2(segment[1][1] - segment[0][1], segment[1][0] - segment[0][0])
        )
        taper: float = edge_factor(centre, polygon, settings)
        building_chance_ratio: float = 1.0 - OPEN_BLOCK_RATIO
        use: str = (
            "buildings"
            if use_rng.random() < building_chance_ratio
            else ("plaza" if use_rng.random() < PLAZA_RATIO * taper else "yard")
        )
        touches_boundary: bool = any(
            distance(point, *edge) <= GEOMETRY_EPSILON_WORLD
            for point in boundary
            for edge in edges(polygon)
        )
        is_boundary_building_block: bool = use == "buildings" and touches_boundary
        if (
            is_boundary_building_block
            and edge_rng.random() < settings.edge_raggedness * EDGE_OPEN_BLOCK_RATIO
        ):
            use = "yard"
        setbacks: tuple[EdgeSetback, ...] = (
            _choose_boundary_setbacks(boundary, polygon, settings, edge_rng)
            if touches_boundary and settings.edge_raggedness
            else ()
        )
        blocks.append(Block(boundary, use, heading, touches_boundary, setbacks))
    return blocks


def _fence_block(
    index: int,
    block: Block,
    polygon: Polygon,
    network: tuple[Street, ...],
    settings: Settings,
    rectangles: list[Polygon],
    rejection_counts: Counter[str],
    types: BlockPalettes,
) -> list[Placement]:
    """Wall modules along every street side of the block, in the facade row so they close facade gaps."""
    row_depth_world: float = min(
        (min(entry.footprint[:2]) for entry in types.buildings if is_facade(entry)),
        default=0.0,
    )
    wall_rng: random.Random = random.Random(f"{settings.seed}:frontage:{index + 1}")
    wall_character: BlockCharacter = BlockCharacter(types.walls[0], None, 1.0, False)
    return _populate_frontages(
        block, polygon, network, types.walls, settings, wall_rng, rectangles,
        wall_character, rejection_counts, role="walls", row_depth_world=row_depth_world,
    )


def _dress_block(
    index: int,
    block: Block,
    polygon: Polygon,
    network: tuple[Street, ...],
    settings: Settings,
    rng: random.Random,
    rectangles: list[Polygon],
    rejection_counts: Counter[str],
    types: BlockPalettes,
    facade_streets: tuple[Street, ...] | None = None,
) -> list[Placement]:
    placements: list[Placement] = []
    use: str = block.use
    dressing_rng: random.Random = random.Random(f"{settings.seed}:dressing:{index + 1}")
    is_open_block: bool = use not in ("buildings", LANDMARK_BLOCK_USE)
    is_walled: bool = settings.composition == COMPOSITION_WALLED
    wall_block_ratio: float = WALLED_BLOCK_WALL_SHARE_RATIO if is_walled else WALL_BLOCK_RATIO
    if types.walls and is_open_block and dressing_rng.random() < wall_block_ratio:
        if is_walled:
            placements.extend(_fence_block(index, block, polygon, network, settings, rectangles, rejection_counts, types))
        else:
            placements.extend(_populate_block(
                block, polygon, network, types.walls, "walls", settings, dressing_rng, rectangles, rejection_counts,
            ))
    if use == LANDMARK_BLOCK_USE:
        landmark_rng: random.Random = random.Random(f"{settings.seed}:landmark:{index + 1}")
        placements.extend(_populate_landmark_block(
            block, network, types.landmark, landmark_rng, rectangles, rejection_counts,
        ))
        return placements
    if use == "buildings" and types.buildings:
        placements.extend(_populate_block(
            block, polygon, network, types.buildings, use, settings, rng, rectangles, rejection_counts,
            types.facade_palette, frontage_streets=facade_streets if is_walled else None,
        ))
    if types.walls and use == "buildings":
        placements.extend(_fence_block(index, block, polygon, network, settings, rectangles, rejection_counts, types))
    can_add_clutter: bool = bool(types.clutter) and use != "plaza"
    if can_add_clutter and dressing_rng.random() < CLUTTER_BLOCK_RATIO:
        placements.extend(_populate_block(
            block, polygon, network, types.clutter, "clutter", settings, dressing_rng, rectangles, rejection_counts,
        ))
    return placements


def generate(
    polygon: Polygon,
    building_types: tuple[ObjectType, ...],
    settings: Settings,
    streets: tuple[Polygon, ...] = (),
    wall_types: tuple[ObjectType, ...] = (),
    clutter_types: tuple[ObjectType, ...] = (),
    occupied: tuple[Polygon, ...] = (),
    landmark_types: tuple[ObjectType, ...] = (),
) -> Layout:
    eligible_buildings: tuple[ObjectType, ...] = tuple(
        entry for entry in building_types if entry.height_world <= MAX_DISTRICT_BUILDING_HEIGHT_WORLD
    )
    if building_types and not eligible_buildings:
        measured_heights: str = ", ".join(f"{entry.name}={entry.height_world:.2f}" for entry in building_types)
        raise ValueError(f"All buildings too tall for the game camera: {measured_heights} world units; cap {MAX_DISTRICT_BUILDING_HEIGHT_WORLD:g}")
    eligible_buildings = prefer_cover_facades(eligible_buildings)
    height_limit_world: float = calculate_interior_height_limit(eligible_buildings)
    building_types = tuple(
        entry for entry in eligible_buildings
        if is_facade(entry) or entry.height_world <= height_limit_world
    )
    boundary_edges: tuple[tuple[Point, Point], ...] = edges(polygon)
    if any(
        segments_cross(*first, *second)
        for first in boundary_edges
        for second in boundary_edges
    ):
        raise ValueError("The district polygon must not intersect itself")
    if not encloses_area(polygon) or area(polygon) <= GEOMETRY_EPSILON_WORLD:
        raise ValueError("The district polygon must enclose an area")
    if settings.block_size[0] <= 0 or settings.block_size[0] > settings.block_size[1]:
        raise ValueError("block_size_range must be positive and ordered")
    if settings.composition not in COMPOSITIONS:
        raise ValueError(f"composition must be one of {', '.join(COMPOSITIONS)}")
    minimum_world: float = effective_min_block_size(settings, building_types)
    # Supplied gameplay lanes already form the city's axis, so they stand in for the generated spine.
    subdivision_settings: Settings = replace(
        settings,
        block_size=(minimum_world, max(minimum_world, settings.block_size[1])),
        spine=settings.spine and not streets,
    )
    rng: random.Random = random.Random(settings.seed)
    boundaries: list[Polygon]
    generated_streets: list[Street]
    main_street_count: int
    spine: Street | None
    boundaries, generated_streets, main_street_count, spine = _subdivide(
        polygon,
        subdivision_settings,
        rng,
        MAIN_STREET_DEPTH - int(bool(streets)),
    )
    # Supplied gameplay lanes replace one level of generated main roads.
    network: tuple[Street, ...] = tuple(
        Street(lane, settings.street_width, True) for lane in streets
    ) + tuple(sorted(generated_streets, key=lambda street: not street.is_main))
    if not network:
        centre: Point = tuple(np.mean(polygon, axis=0))
        min_x: float
        min_y: float
        max_x: float
        max_y: float
        min_x, min_y, max_x, max_y = bounds(polygon)
        axis_lane: Polygon = (
            ((min_x, centre[1]), (max_x, centre[1]))
            if max_x - min_x >= max_y - min_y
            else ((centre[0], min_y), (centre[0], max_y))
        )
        network = clip_street_runs(polygon, Street(axis_lane, settings.street_width, True))
    if settings.spine and streets:
        spine = max(network[:len(streets)], key=lambda lane: sum(
            math.dist(start, end) for start, end in itertools.pairwise(lane.points)))
    main_street_count = sum(street.is_main for street in network)
    blocks: list[Block] = _classify_blocks(boundaries, polygon, network, settings)
    landmark_index: int | None = (
        _choose_landmark_block_index(blocks, spine) if settings.landmark_block else None
    )
    if landmark_index is not None:
        blocks[landmark_index] = replace(blocks[landmark_index], use=LANDMARK_BLOCK_USE)
    palettes: dict[int, FacadePalette] = assign_block_palettes(
        blocks, list_facade_palettes(building_types), random.Random(f"{settings.seed}:palettes"),
    )
    placements: list[Placement] = []
    rectangles: list[Polygon] = list(occupied)
    rejection_counts: Counter[str] = Counter()
    # A walled city keeps facades on its spine; without a spine every street keeps them.
    facade_streets: tuple[Street, ...] | None = (spine,) if spine is not None else None
    for index, block in enumerate(blocks):
        placements.extend(_dress_block(
            index, block, polygon, network, settings, rng, rectangles, rejection_counts,
            BlockPalettes(building_types, wall_types, clutter_types, landmark_types, palettes.get(index)),
            facade_streets,
        ))
    return Layout(
        tuple(street.points for street in network),
        tuple(blocks),
        break_wall_runs(cap_tall_facades(cap_building_runs(tuple(placements), building_types), building_types)),
        main_street_count,
        tuple(street.width_world for street in network),
        minimum_world,
        tuple(sorted(rejection_counts.items())),
        network.index(spine) if spine is not None else None,
        landmark_index,
        tuple(sorted(palettes.items(), key=lambda item: item[0])),
    )


@dataclass(frozen=True)
class PlacementRun:
    indices: tuple[int, ...]
    length_world: float


@dataclass(frozen=True)
class TallFacadeMeasurement:
    facade_count: int
    tall_count: int
    share_ratio: float
    longest_run_count: int


def measure_tall_facades(placements: tuple[Placement, ...], building_types: tuple[ObjectType, ...]) -> TallFacadeMeasurement:
    facade_names: set[str] = {entry.name for entry in building_types if is_facade(entry)}
    tall_names: set[str] = {entry.name for entry in building_types
                            if is_facade(entry) and entry.height_world > TALL_FACADE_HEIGHT_WORLD}
    facade_count: int = sum(placed.role == "buildings" and placed.type_name in facade_names for placed in placements)
    # A shared label measures mixed-type slabs as one run; changing the model cannot break a shadow wall.
    tall: tuple[Placement, ...] = tuple(replace(placed, type_name="tall_facade") for placed in placements
                                       if placed.role == "buildings" and placed.type_name in tall_names)
    runs: tuple[PlacementRun, ...] = measure_placement_runs(tall, "buildings")
    return TallFacadeMeasurement(facade_count, len(tall), len(tall) / facade_count if facade_count else 0.0,
                                 max((len(run.indices) for run in runs), default=0))


def _would_exceed_same_type_run(kept: list[Placement], placed: Placement) -> bool:
    combined: tuple[Placement, ...] = (*kept, placed)
    runs: tuple[PlacementRun, ...] = measure_placement_runs(
        combined, "buildings", anchor_indices=_find_affected_run_anchors(combined))
    return any(len(run.indices) > MAX_SAME_BUILDING_RUN_COUNT for run in runs)


def _choose_low_facade_replacement(
    kept: list[Placement], placed: Placement, low: tuple[ObjectType, ...],
) -> Placement | None:
    """The first low facade that fits inside the tall one's footprint without breaking the same-type cap."""
    for entry in low:
        footprint: Polygon = rectangle(placed.position, placed.heading, entry.footprint)
        if not contains_rectangle(placed.footprint, footprint):
            continue
        replacement: Placement = replace(placed, type_name=entry.name, footprint=footprint)
        if not _would_exceed_same_type_run(kept, replacement):
            return replacement
    return None


def _drop_tall_facades_over_share(
    kept: list[Placement], tall_names: set[str], building_types: tuple[ObjectType, ...],
) -> None:
    # Missing fitting low models leave courtyards. Recompute the denominator after those gaps.
    while measure_tall_facades(tuple(kept), building_types).share_ratio > SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO[1]:
        index: int = next(index for index in reversed(range(len(kept)))
                          if kept[index].role == "buildings" and kept[index].type_name in tall_names)
        kept.pop(index)


def cap_tall_facades(placements: tuple[Placement, ...], building_types: tuple[ObjectType, ...]) -> tuple[Placement, ...]:
    """Keep tall facades within the shipped share and run length, swapping in low facades or leaving gaps.
    Swaps can lengthen a same-type run, so any building that would break that cap is dropped too."""
    low: tuple[ObjectType, ...] = tuple(sorted((entry for entry in building_types
        if is_facade(entry) and entry.height_world <= TALL_FACADE_HEIGHT_WORLD), key=lambda entry: (-entry.weight, entry.name)))
    tall_names: set[str] = {entry.name for entry in building_types
                            if is_facade(entry) and entry.height_world > TALL_FACADE_HEIGHT_WORLD}
    if not tall_names:
        return placements
    facade_count: int = measure_tall_facades(placements, building_types).facade_count
    tall_budget: int = math.floor(facade_count * SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO[1])
    kept: list[Placement] = []
    tall_count = 0
    for placed in placements:
        is_tall_building: bool = placed.role == "buildings" and placed.type_name in tall_names
        if not is_tall_building:
            if placed.role != "buildings" or not _would_exceed_same_type_run(kept, placed):
                kept.append(placed)
            continue
        candidate: tuple[Placement, ...] = (*kept, placed)
        can_keep_tall: bool = tall_count < tall_budget and measure_tall_facades(candidate, building_types).longest_run_count <= SHIPPED_TALL_FACADE_RUN_RANGE_COUNT[1]
        if can_keep_tall:
            kept.append(placed)
            tall_count += 1
            continue
        replacement: Placement | None = _choose_low_facade_replacement(kept, placed, low)
        if replacement is not None:
            kept.append(replacement)
    _drop_tall_facades_over_share(kept, tall_names, building_types)
    return tuple(kept)


def measure_placement_runs(
    placements: tuple[Placement, ...], role: str, *, anchor_indices: tuple[int, ...] | None = None,
) -> tuple[PlacementRun, ...]:
    """Measure straight footprint runs; perpendicular junctions do not extend a run."""
    runs: dict[tuple[int, ...], float] = {}
    gap_world: float = BUILDING_RUN_GAP_WORLD if role == "buildings" else RUN_GAP_WORLD
    anchors: tuple[Placement, ...] = placements if anchor_indices is None else tuple(placements[index] for index in anchor_indices)
    for anchor in anchors:
        if anchor.role != role:
            continue
        corners: np.ndarray = np.asarray(anchor.footprint)
        axes: tuple[np.ndarray, ...] = (corners[1] - corners[0], corners[-1] - corners[0])
        direction: np.ndarray = max(axes, key=np.linalg.norm)
        direction = direction / np.linalg.norm(direction)
        normal: np.ndarray = np.array((-direction[1], direction[0]))
        centre: np.ndarray = corners.mean(axis=0)
        intervals: list[tuple[float, float, int]] = []
        for index, placed in enumerate(placements):
            if placed.role != role:
                continue
            footprint: np.ndarray = np.asarray(placed.footprint)
            placed_axes: tuple[np.ndarray, ...] = (footprint[1] - footprint[0], footprint[-1] - footprint[0])
            placed_axis: np.ndarray = max(placed_axes, key=np.linalg.norm)
            alignment_ratio: float = abs(float(placed_axis @ direction)) / float(np.linalg.norm(placed_axis))
            if alignment_ratio < math.cos(math.radians(RUN_ALIGNMENT_TOLERANCE_DEGREES)):
                continue
            if abs(float((footprint.mean(axis=0) - centre) @ normal)) > RUN_LATERAL_TOLERANCE_WORLD:
                continue
            projected: np.ndarray = footprint @ direction
            intervals.append((float(projected.min()), float(projected.max()), index))
        current: list[int] = []
        start_world = 0.0
        end_world = 0.0
        previous_type = ""
        for lower_world, upper_world, index in sorted(intervals):
            type_name: str = placements[index].type_name
            type_changed: bool = role == "buildings" and type_name != previous_type
            if current and (lower_world - end_world > gap_world or type_changed):
                key: tuple[int, ...] = tuple(sorted(current))
                runs[key] = max(runs.get(key, 0.0), end_world - start_world)
                current = []
            if not current:
                start_world = lower_world
                end_world = upper_world
            current.append(index)
            end_world = max(end_world, upper_world)
            previous_type = type_name
        if current:
            key = tuple(sorted(current))
            runs[key] = max(runs.get(key, 0.0), end_world - start_world)
    return tuple(PlacementRun(indices, length_world) for indices, length_world in runs.items())


def _find_affected_run_anchors(placements: tuple[Placement, ...]) -> tuple[int, ...]:
    candidate: Placement = placements[-1]
    indices: tuple[int, ...] = tuple(index for index, placed in enumerate(placements) if placed.role == candidate.role)
    corners: np.ndarray = np.asarray([placements[index].footprint for index in indices])
    first_axes: np.ndarray = corners[:, 1] - corners[:, 0]
    second_axes: np.ndarray = corners[:, -1] - corners[:, 0]
    directions: np.ndarray = np.where(
        (np.linalg.norm(first_axes, axis=1) >= np.linalg.norm(second_axes, axis=1))[:, None], first_axes, second_axes,
    )
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    normals: np.ndarray = np.column_stack((-directions[:, 1], directions[:, 0]))
    centres: np.ndarray = corners.mean(axis=1)
    offsets: np.ndarray = centres[-1] - centres
    is_aligned: np.ndarray = np.abs(directions @ directions[-1]) >= math.cos(math.radians(RUN_ALIGNMENT_TOLERANCE_DEGREES))
    is_on_row: np.ndarray = np.abs(np.sum(offsets * normals, axis=1)) <= RUN_LATERAL_TOLERANCE_WORLD
    # A new module can join a run seen from an older anchor even when its own row misses that run.
    return tuple(index for index, affected in zip(indices, is_aligned & is_on_row) if affected)


def cap_building_runs(
    placements: tuple[Placement, ...], building_types: tuple[ObjectType, ...],
) -> tuple[Placement, ...]:
    """Use the closest fitting alternative before leaving a gap in a repeated row."""
    result: list[Placement] = []
    types_by_name: dict[str, ObjectType] = {entry.name: entry for entry in building_types}
    for placed in placements:
        if placed.role != "buildings":
            result.append(placed)
            continue
        candidates: list[Placement] = [placed]
        alternatives: list[ObjectType] = sorted(
            (entry for entry in building_types if entry.name != placed.type_name
             and is_facade(entry) == is_facade(types_by_name[placed.type_name])),
            key=lambda entry: (-entry.weight, abs(area(rectangle(placed.position, placed.heading, entry.footprint)) - area(placed.footprint)), entry.name),
        )
        for entry in alternatives:
            footprint: Polygon = rectangle(placed.position, placed.heading, entry.footprint)
            # Containment preserves all original block, street and collision guarantees.
            if contains_rectangle(placed.footprint, footprint):
                candidates.append(replace(placed, type_name=entry.name, footprint=footprint))
        for candidate in candidates:
            combined: tuple[Placement, ...] = (*result, candidate)
            runs: tuple[PlacementRun, ...] = measure_placement_runs(
                combined, "buildings", anchor_indices=_find_affected_run_anchors(combined),
            )
            if any(len(run.indices) > MAX_SAME_BUILDING_RUN_COUNT for run in runs):
                continue
            result.append(candidate)
            break
    return tuple(result)


def break_wall_runs(placements: tuple[Placement, ...]) -> tuple[Placement, ...]:
    """Remove modules at overlong straight runs to leave real openings."""
    result: list[Placement] = []
    for placed in placements:
        if placed.role != "walls":
            result.append(placed)
            continue
        candidate: tuple[Placement, ...] = (*result, placed)
        if any(run.length_world > MAX_CONTINUOUS_WALL_RUN_WORLD
               for run in measure_placement_runs(candidate, "walls", anchor_indices=_find_affected_run_anchors(candidate))):
            continue
        result.append(placed)
    return tuple(result)


@dataclass(frozen=True)
class FrontageCoverage:
    block_index: int
    available_world: float
    covered_world: float

    @property
    def ratio(self) -> float:
        return self.covered_world / self.available_world if self.available_world else 1.0


def measure_frontage_coverage(
    layout: Layout, facade_types: tuple[ObjectType, ...], *, include_walls: bool = False,
) -> tuple[FrontageCoverage, ...]:
    facades: tuple[ObjectType, ...] = tuple(entry for entry in facade_types if is_facade(entry))
    if not facades:
        return ()
    depth_world: float = min(min(entry.footprint[:2]) for entry in facades)
    network: tuple[Street, ...] = tuple(
        Street(points, width, True) for points, width in zip(layout.streets, layout.street_widths_world)
    )
    footprints: tuple[Polygon, ...] = tuple(
        placed.footprint for placed in layout.placements
        if (placed.role == "buildings" and placed.type_name in {entry.name for entry in facades})
        or (include_walls and placed.role == "walls")
    )
    result: list[FrontageCoverage] = []
    for block_index, block in enumerate(layout.blocks):
        if block.use != "buildings":
            continue
        result.append(_measure_block_frontage(block_index, block, network, footprints, depth_world))
    return tuple(result)


def _measure_block_frontage(
    block_index: int, block: Block, network: tuple[Street, ...], footprints: tuple[Polygon, ...], depth_world: float,
) -> FrontageCoverage:
    available_world = 0.0
    covered_world = 0.0
    runs: tuple[Street, ...] = tuple(run for street in network for run in clip_street_runs(block.polygon, street))
    for run, side in itertools.product(runs, (-1.0, 1.0)):
        start: Point = run.points[0]
        length_world: float = math.dist(*run.points)
        direction: np.ndarray = np.subtract(run.points[1], start) / length_world
        normal: np.ndarray = np.array((-direction[1], direction[0])) * side
        sample_count: int = math.ceil(length_world / FRONTAGE_SAMPLE_SPACING_WORLD)
        sample_width_world: float = length_world / sample_count
        strip: ObjectType = ObjectType("frontage sample", (
            sample_width_world, depth_world, -sample_width_world * HALF_RATIO, -depth_world * HALF_RATIO,
        ))
        heading: float = math.degrees(math.atan2(direction[1], direction[0]))
        for index in range(sample_count):
            centre: Point = tuple(np.asarray(start) + direction * (index + HALF_RATIO) * sample_width_world
                                  + normal * ((run.width_world + depth_world) * HALF_RATIO + FACADE_SETBACK_WORLD))
            # Exclude crossing corridors and deliberately recessed outer edges, never occupancy.
            if _try_place_and_occupy(centre, heading, strip, block, network, "sample", []) is None:
                continue
            available_world += sample_width_world
            if any(contains_point(footprint, centre) for footprint in footprints):
                covered_world += sample_width_world
    return FrontageCoverage(block_index, available_world, covered_world)

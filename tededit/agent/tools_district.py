"""Register the land district tool; layout is pure and registry agent steps own undo."""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, Required, TypedDict

import numpy as np

from tededit import (
    brushes,
    district,
    fields,
    kernel,
    masking,
    placement_tools,
    ramparts,
    shaping,
    sites,
    slope_rule,
    terrain_noise,
)
from tededit.document import MapDocument
from tededit.scatter import name_crc
from tededit.templates import TemplateChoice, XmlCatalogue

from . import census, compositions, playability, reference, regularity
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_objects import resolve_type
from .tools_paint import POINT_SCHEMA, POLYGON_SCHEMA, paint_texture
from .tools_terrain import _apply_window, _polygon_shape_warnings, plateau, require_land

GRID_SPACING_WORLD = 20.0
MIN_FOOTPRINT_SIZE_WORLD = 0.0
STREET_ENDPOINT_TOLERANCE_WORLD = 5.0
MAX_REPORTED_BLOCKING_OBJECTS = 8
MAX_RESULT_LIST_ITEMS = 64
MAX_RESULT_STREET_POINTS = 3
MIN_BUILDINGS_PER_BUILDINGS_BLOCK = 4.0
MIN_DISTRICT_NOTCH_COUNT = 2
MIN_SIGNIFICANT_NOTCH_SHORT_SIDE_RATIO = 0.18
MIN_NOTCHED_DISTRICT_AREA_MAP_RATIO = 0.025
MAX_REPORTED_FACADE_TYPES = 5
BUILDING_NAME_PARTS = ("BUILD", "FACADE", "STRUCTURE", "HOUSE", "SHOP", "HABITAT")
# The stock game's purpose-built street facades; other long props that pass the footprint test
# (walls, girders) read as fences, so an unmodded default palette keeps only this family.
STOCK_FACADE_NAME_PART = "BUILDFACADE"
WALL_NAME_PARTS = ("HALFWALL", "WALL", "TUNNEL", "_CORNER_")
CLUTTER_NAME_PARTS = ("GENERATOR", "CRATE", "ELECTRIC", "STEAMPIPES", "PIPE_")
LANDMARK_NAME_PARTS = ("STATUE",)
STOCK_URBAN_NAME_PREFIX = "PROP_URBAN_"
# Review item 10: a city centred on the map reads as a generated compound; Mandalore's sits in a corner.
MAX_CENTRED_DISTRICT_OFFSET_SIDE_RATIO = 0.15
# Utapau has the largest nearest-edge separation (62.22 world); allow one grid cell of headroom.
PLAYABLE_EDGE_CONTACT_WORLD = 80.0
# The spine leaves the district as a road this long (share of the map side), bending once like a lane.
SPINE_ROAD_LENGTH_SIDE_RATIO = 0.22
SPINE_ROAD_BEND_LENGTH_RATIO = 0.18
SPINE_ROAD_WIDTH_WORLD = 80.0
SPINE_ROAD_EDGE_MARGIN_WORLD = 60.0
ROLES = ("buildings", "walls", "clutter", district.LANDMARK_BLOCK_USE)
CENTROID_AREA_FACTOR = 6.0
# Target the upper shipped envelope without reproducing W4's fully painted interiors.
DISTRICT_PAVED_TARGET_SHARE_RATIO = 0.75
SHIPPED_PAVED_SHARE_RANGE_RATIO = (0.0, 0.811)
SHIPPED_WALL_RUN_RANGE_WORLD = (0.0, 3424.665)
SHIPPED_SAME_TYPE_RUN_RANGE_COUNT = (0, 2)
SHIPPED_FREE_STANDING_SHARE_RANGE_RATIO = (0.0, 1.0)
PAVING_NAME_PARTS = ("concrete", "street", "asphalt", "urban_tile", "kamino_walk", "kamino_path", "kamino_solid", "urban_simple", "urban_metal")
FRINGE_WIDTH_WORLD = 60.0
FRINGE_NOISE_SCALE_WORLD = 60.0
FRINGE_NOISE_AMPLITUDE_RATIO = 0.85
WORN_PAVING_SHARE_RATIO = 0.22
WORN_PAVING_SCALE_WORLD = 100.0
FRINGE_CLUTTER_SPACING_WORLD = 160.0
FRINGE_CLUTTER_SETBACK_WORLD = 40.0
FRINGE_CLUTTER_POSITION_JITTER_RATIO = 0.25
FRINGE_CLUTTER_SETBACK_JITTER_RATIO = 0.5
PLANTER_TEXTURE_NAME_PARTS = ("grass", "dirt", "soil", "earth", "ground", "mud", "sand", "gravel")
COURTYARD_PATCH_SCALE_WORLD = 100.0
# larger blocks were the only remedy the old hints offered, and a city of 9 blocks instead of 32
# lost most of its buildings. Every frontage or fill shortfall now points at smaller modules or blocks.
# The district record keeps its effective minimum block size; build_base_site sizes clearings inside it against this.
DISTRICT_MIN_BLOCK_SIZE_DETAIL = "effective_min_block_size_world"
# Walled-city fallbacks when the planet has no reference city, measured on shipped Mandalore (u31 report): ramparts
# 150 tall and 200 wide; ramparts.MANDALORE_RAMPART_LAYOUT holds its line layout.
DEFAULT_RAMPART_HEIGHT_WORLD = 150.0
DEFAULT_RAMPART_WIDTH_WORLD = 200.0
SMALLER_MODULES_HINT = ("add a smaller facade type or lower block_size_range; larger blocks lower the building "
                        "count.")


class SkippedType(TypedDict):
    name: str
    reason: str


class BuildingCoverSummary(TypedDict):
    classification: str
    is_facade: bool
    placed_count: int


class BlockSummary(TypedDict):
    centre: tuple[float, float]
    size: tuple[float, float]
    heading: float
    use: str


def _summarize_block(block: district.Block) -> BlockSummary:
    angle: float = np.radians(-block.heading)
    rotation: np.ndarray = np.array(
        ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle)))
    )
    points: np.ndarray = np.asarray(block.polygon)
    lower: np.ndarray = np.min(points @ rotation.T, axis=0)
    upper: np.ndarray = np.max(points @ rotation.T, axis=0)
    centre: np.ndarray = ((lower + upper) * district.HALF_RATIO) @ rotation
    return BlockSummary(
        centre=tuple(float(round(value)) for value in centre),
        size=tuple(float(round(value)) for value in upper - lower),
        heading=float(round(block.heading)),
        use=block.use,
    )


def _has_obstacle_cover(catalogue: XmlCatalogue, type_name: str) -> bool | None:
    definitions: Mapping[str, Any] = catalogue.definitions
    if not isinstance(definitions, Mapping) or type_name.upper() not in definitions:
        return None
    synth: Any = kernel.import_kernel_module("ted_object_synth")
    try:
        chain: list[Any] = synth._type_chain(definitions, type_name)
    except (KeyError, ValueError):
        # Unresolved variants must stay unknown in the result rather than lose the fallback.
        return None
    return any(
        "LAND_OBSTACLE" in synth._tokens(node.text)
        for tag in ("BEHAVIOR", "LANDBEHAVIOR")
        if (node := synth._nearest(chain, tag)) is not None
    )


def _record_resolved_types(
    context: AgentContext,
    entries: list[Any],
    choices: dict[str, TemplateChoice],
    skipped: list[SkippedType],
    *,
    limit_building_height: bool = False,
) -> tuple[district.ObjectType, ...]:
    resolved: list[district.ObjectType] = []
    for entry in entries:
        name: str = entry if isinstance(entry, str) else entry["type"]
        weight: float = (
            1.0 if isinstance(entry, str) else float(entry.get("weight", 1.0))
        )
        choice: TemplateChoice = resolve_type(context, name)
        height_world = 0.0
        extent: placement_tools.ModelExtent | None = None
        if limit_building_height and context.game is not None:
            try:
                extent = placement_tools.measure_model_extent(
                    context.game.data, context.game.catalogue, choice.name,
                )
                height_world = extent.size_z_world
            except ValueError as error:
                skipped.append(SkippedType(name=choice.name, reason=str(error)))
                continue
            if height_world > district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD:
                skipped.append(SkippedType(
                    name=choice.name,
                    reason=f"too tall for the game camera: {height_world:.2f} world units exceeds cap {district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD:g}",
                ))
                continue
        footprint: object = context.document.footprint_state(
            choice.type_crc if choice.type_crc is not None else name_crc(choice.name)
        )
        if extent is not None:
            # Rendering rotates ALO bounds by +90 degrees before the stored heading.
            # Visual bounds avoid the square obstacle proxy hiding facade C's shallow shape.
            footprint_width_world: float = extent.size_y_world
            footprint_depth_world: float = extent.size_x_world
            offset_x_world: float = -extent.centre_y_world - extent.size_y_world * district.HALF_RATIO
            offset_y_world: float = extent.centre_x_world - extent.size_x_world * district.HALF_RATIO
            footprint = (footprint_width_world, footprint_depth_world, offset_x_world, offset_y_world)
        if placement_tools.is_unresolved(footprint) or footprint is None:
            skipped.append(
                SkippedType(
                    name=choice.name,
                    reason="footprint unresolved"
                    if placement_tools.is_unresolved(footprint)
                    else "footprint absent",
                )
            )
            continue
        dimensions: district.Footprint = tuple(float(value) for value in footprint)
        if (
            not all(np.isfinite(dimensions))
            or min(dimensions[:2]) <= MIN_FOOTPRINT_SIZE_WORLD
        ):
            skipped.append(
                SkippedType(
                    name=choice.name,
                    reason="footprint has non-finite or non-positive dimensions",
                )
            )
            continue
        choices[choice.name] = choice
        has_obstacle_cover: bool | None = (
            _has_obstacle_cover(context.game.catalogue, choice.name)
            if limit_building_height and context.game is not None else None
        )
        resolved.append(district.ObjectType(choice.name, dimensions, weight, height_world, has_obstacle_cover))
    return tuple(resolved)


def _find_catalogue_buildings(context: AgentContext) -> tuple[district.ObjectType, ...]:
    names: list[str] = sorted({
        choice.name for choice in context.provider.choices()
        if any(part in choice.name.upper() for part in BUILDING_NAME_PARTS)
    })
    if context.game is not None:
        names = [name for name in names if "PROP" in context.game.catalogue.categories.get(name, "").upper()]
    choices: dict[str, TemplateChoice] = {}
    skipped: list[SkippedType] = []
    return _record_resolved_types(context, names, choices, skipped, limit_building_height=True)


def _find_catalogue_dressing(context: AgentContext, families: tuple[str, ...]) -> list[str]:
    # Prop categories exclude functional generators; measured bounds admit nonblocking dressing.
    names: list[str] = sorted({
        choice.name for choice in context.provider.choices()
        if choice.name.upper().startswith(("PROP_", "PROPONLY_"))
        and any(part in choice.name.upper() for part in families)
    })
    if context.game is not None:
        names = [name for name in names if "PROP" in context.game.catalogue.categories.get(name, "").upper()]
    is_stock_game: bool = context.game is not None and context.game.mod is None
    if is_stock_game and families == WALL_NAME_PARTS:
        # Keep the stock city coherent; Naboo scenery and girder walls belong to explicit palettes.
        urban_names: list[str] = [name for name in names if name.startswith("PROP_URBAN_")]
        names = urban_names or names
    return names


def _measure_pad_relief_world(
    document: MapDocument, layout: district.Layout, height_world: float,
) -> float:
    pads: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for block in layout.blocks:
        if block.use == "buildings":
            pads |= masking.polygon_plane(block.polygon, pads.shape)
    # Sample the first untouched terrain ring, including concave edges and map boundaries.
    expanded: np.ndarray = np.pad(pads, 1)
    neighbours: np.ndarray = (
        expanded[:-2, 1:-1] | expanded[2:, 1:-1]
        | expanded[1:-1, :-2] | expanded[1:-1, 2:]
    )
    outside: np.ndarray = neighbours & ~pads
    if not np.any(outside):
        return 0.0
    heights_world: np.ndarray = document.heights[outside].astype(float) * document.height_scale
    return float(np.max(np.abs(height_world - heights_world)))


def _format_facade_warning(candidates: tuple[district.ObjectType, ...]) -> str:
    facades: tuple[district.ObjectType, ...] = tuple(entry for entry in candidates if district.is_facade(entry))
    suggestions: str = "; ".join(
        f"{entry.name} ({max(entry.footprint[:2]):.2f} x {min(entry.footprint[:2]):.2f} world units)"
        for entry in facades[:MAX_REPORTED_FACADE_TYPES]
    )
    return (
        "No facade building types supplied. Shipped city streets are lined with facades; "
        "this build uses interior buildings only. Catalogue facades (frontage width x depth): "
        + (suggestions or "none with resolved geometry under the height cap")
    )


def _fill_texture(
    context: AgentContext,
    weight: np.ndarray,
    slot: int,
    label: str,
) -> None:
    document: MapDocument = context.document
    names: tuple[str, ...] = tuple(document.layer_names or ())
    if slot > kernel.layer_index_max() or slot >= len(names) or not names[slot]:
        raise AgentToolError(
            f"texture slot {slot} has no texture name or is out of range"
        )
    if fields.read_value(document, "terrain.layer_lock", {"slot": slot}):
        raise AgentToolError(f"Slot {slot} is locked")
    window: shaping.Window = shaping.Window(
        slice(0, document.height),
        slice(0, document.width),
        weight.astype(np.float32),
        np.zeros(weight.shape),
    )
    try:
        brushes.fill_window(document, window, "layers", slot, label=label)
    except brushes.BrushRefused as error:
        raise AgentToolError(str(error)) from error


def _street_plane(
    layout: district.Layout,
    shape: tuple[int, int],
    margin_world: float = 0.0,
    *,
    axis_only: bool = False,
) -> np.ndarray:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    points: np.ndarray = (
        np.stack((cols.ravel(), rows.ravel()), axis=1) * GRID_SPACING_WORLD
    )
    marked: np.ndarray = np.zeros(len(points), dtype=bool)
    for street, width_world in zip(layout.streets, layout.street_widths_world):
        for start, end in itertools.pairwise(street):
            if axis_only and not district.is_axis_aligned(start, end):
                continue
            if axis_only:
                # Snap tolerated measurement drift so painted edges remain straight.
                cross_axis: int = int(abs(end[0] - start[0]) >= abs(end[1] - start[1]))
                coordinate_world: float = (start[cross_axis] + end[cross_axis]) * district.HALF_RATIO
                start = tuple(coordinate_world if axis == cross_axis else value for axis, value in enumerate(start))
                end = tuple(coordinate_world if axis == cross_axis else value for axis, value in enumerate(end))
            delta: np.ndarray = np.subtract(end, start)
            length_squared: float = float(delta @ delta)
            if not length_squared:
                continue
            fractions: np.ndarray = np.clip(
                (points - start) @ delta / length_squared, 0, 1
            )
            distances: np.ndarray = np.linalg.norm(
                points - start - fractions[:, None] * delta, axis=1
            )
            marked |= distances <= width_world * district.HALF_RATIO + margin_world
    return marked.reshape(shape)


def is_paving_texture(name: str) -> bool:
    return any(part in name.casefold() for part in PAVING_NAME_PARTS)


def _plan_pavement(
    document: MapDocument, polygon: district.Polygon, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the plate solid and put the irregular transition outside its outline."""
    shape: tuple[int, int] = document.heights.shape
    interior: np.ndarray = masking.polygon_plane(polygon, shape)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    points: np.ndarray = np.stack((cols, rows), axis=-1) * GRID_SPACING_WORLD
    distances: np.ndarray = np.full(shape, np.inf)
    for start, end in district.edges(polygon):
        delta: np.ndarray = np.subtract(end, start)
        length_squared: float = float(delta @ delta)
        if not length_squared:
            continue
        fractions: np.ndarray = np.clip((points - start) @ delta / length_squared, 0, 1)
        distances = np.minimum(distances, np.linalg.norm(points - start - fractions[..., None] * delta, axis=-1))
    noise: np.ndarray = terrain_noise.value_noise(
        points[..., 0] / FRINGE_NOISE_SCALE_WORLD, points[..., 1] / FRINGE_NOISE_SCALE_WORLD, seed,
    )
    width_world: np.ndarray = FRINGE_WIDTH_WORLD * (1 + FRINGE_NOISE_AMPLITUDE_RATIO * noise)
    playable: tuple[district.Point, district.Point] | None = document.playable_bounds()
    lower: district.Point = playable[0] if playable else (0.0, 0.0)
    upper: district.Point = playable[1] if playable else (float(points[..., 0].max()), float(points[..., 1].max()))
    in_playable: np.ndarray = np.all((points >= lower) & (points <= upper), axis=-1)
    fringe: np.ndarray = ~interior & in_playable & (distances > district.GEOMETRY_EPSILON_WORLD) & (distances < width_world)
    return interior | fringe, fringe


def _paint_district_pavement(
    context: AgentContext, pavement: np.ndarray, slot: int, seed: int,
) -> int | None:
    _fill_texture(context, pavement, slot, "District pavement")
    names: tuple[str, ...] = tuple(context.document.layer_names or ())
    alternate: int | None = None
    for index, name in enumerate(names):
        is_distinct_paving: bool = name.casefold() != names[slot].casefold() and is_paving_texture(name)
        if not is_distinct_paving or "street" in name.casefold():
            continue
        if fields.read_value(context.document, "terrain.layer_lock", {"slot": index}):
            continue
        alternate = index
        break
    if alternate is None or not pavement.any():
        return None
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(pavement.shape)
    wear: np.ndarray = terrain_noise.value_noise(
        cols * GRID_SPACING_WORLD / WORN_PAVING_SCALE_WORLD,
        rows * GRID_SPACING_WORLD / WORN_PAVING_SCALE_WORLD, seed,
    )
    # A quantile selects broad worn patches without exposing the underlying soil.
    threshold: float = float(np.quantile(wear[pavement], WORN_PAVING_SHARE_RATIO))
    _fill_texture(context, pavement & (wear <= threshold), alternate, "District worn paving")
    return alternate


def _paint_district_courtyards(
    context: AgentContext, layout: district.Layout, interior: np.ndarray,
    paving_slots: list[int], seed: int,
) -> tuple[int | None, int]:
    document: MapDocument = context.document
    slots: list[int] = [slot for slot, name in enumerate(document.layer_names or ())
                        if name and slot not in paving_slots
                        and any(part in name.casefold() for part in PLANTER_TEXTURE_NAME_PARTS)
                        and not fields.read_value(document, "terrain.layer_lock", {"slot": slot})]
    if not slots or not interior.any():
        return None, 0
    streets: np.ndarray = _street_plane(layout, interior.shape, axis_only=False)
    available: np.ndarray = interior & ~streets
    if not available.any():
        return slots[0], 0
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(interior.shape) * GRID_SPACING_WORLD
    scores: np.ndarray = np.full(interior.shape, np.inf)
    for block in layout.blocks:
        centre: np.ndarray = np.mean(block.polygon, axis=0)
        distances: np.ndarray = np.hypot(columns - centre[0], rows - centre[1])
        scores = np.minimum(scores, distances / COURTYARD_PATCH_SCALE_WORLD)
    scores += terrain_noise.value_noise(columns / COURTYARD_PATCH_SCALE_WORLD,
                                        rows / COURTYARD_PATCH_SCALE_WORLD, seed)
    # Rank a coherent courtyard field, preserving streets and an exact global paint budget.
    target_count: int = math.floor(int(interior.sum()) * DISTRICT_PAVED_TARGET_SHARE_RATIO)
    paved: np.ndarray = np.isin(document.layers, paving_slots)
    wanted: int = max(0, int(np.count_nonzero(interior & paved)) - target_count)
    candidates: np.ndarray = np.flatnonzero(available & paved)
    selected: np.ndarray = np.zeros_like(interior)
    order: np.ndarray = np.argsort(scores.flat[candidates], kind="stable")
    selected.flat[candidates[order[:wanted]]] = True
    _fill_texture(context, selected, slots[0], "District overgrown courtyards")
    return slots[0], int(selected.sum())


def _add_fringe_clutter(
    layout: district.Layout, polygon: district.Polygon, clutter: tuple[district.ObjectType, ...],
    fringe: np.ndarray, existing_occupied: tuple[district.Polygon, ...], seed: int = 0,
) -> district.Layout:
    if not clutter or not fringe.any():
        return layout
    rng: np.random.Generator = np.random.default_rng(seed)
    placements: list[district.Placement] = list(layout.placements)
    occupied: list[district.Polygon] = [*existing_occupied, *(placed.footprint for placed in placements)]
    streets: tuple[district.Street, ...] = tuple(district.Street(points, width, True)
        for points, width in zip(layout.streets, layout.street_widths_world))
    for start, end in district.edges(polygon):
        length_world: float = math.dist(start, end)
        if length_world <= district.GEOMETRY_EPSILON_WORLD:
            continue
        steps: int = max(1, int(length_world / FRINGE_CLUTTER_SPACING_WORLD))
        for fraction in np.linspace(0, 1, steps, endpoint=False):
            # A fringe must not introduce another ruler-straight prop row beside the city.
            along_fraction: float = float(np.clip(
                fraction + rng.uniform(-FRINGE_CLUTTER_POSITION_JITTER_RATIO, FRINGE_CLUTTER_POSITION_JITTER_RATIO) / steps, 0, 1,
            ))
            boundary: np.ndarray = np.asarray(start) + np.subtract(end, start) * along_fraction
            normal: np.ndarray = np.array((start[1] - end[1], end[0] - start[0])) / length_world
            setback_world: float = FRINGE_CLUTTER_SETBACK_WORLD * rng.uniform(
                1 - FRINGE_CLUTTER_SETBACK_JITTER_RATIO, 1 + FRINGE_CLUTTER_SETBACK_JITTER_RATIO,
            )
            for side in (-1, 1):
                position: district.Point = tuple(boundary + normal * setback_world * side)
                selected: district.ObjectType = clutter[len(placements) % len(clutter)]
                placed: district.Placement | None = _try_place_fringe_clutter(position, selected, fringe, occupied, streets)
                if placed is not None:
                    placements.append(placed)
                    occupied.append(placed.footprint)
    return replace(layout, placements=tuple(placements))


def _try_place_fringe_clutter(
    position: district.Point, selected: district.ObjectType, fringe: np.ndarray,
    occupied: list[district.Polygon], streets: tuple[district.Street, ...],
) -> district.Placement | None:
    col, row = (round(value / GRID_SPACING_WORLD) for value in position)
    is_inside_fringe_grid: bool = 0 <= row < fringe.shape[0] and 0 <= col < fringe.shape[1]
    if not is_inside_fringe_grid or not fringe[row, col]:
        return None
    footprint: district.Polygon = district.rectangle(position, 0.0, selected.footprint)
    if any(district.intersects(footprint, other) for other in occupied):
        return None
    if any(district.crosses_street(footprint, lane.points, lane.width_world) for lane in streets):
        return None
    return district.Placement(selected.name, position, 0.0, footprint, "clutter")


def _district_shape_warnings(document: MapDocument, polygon: district.Polygon) -> list[str]:
    points: np.ndarray = np.asarray(polygon)
    warnings: list[str] = _polygon_shape_warnings(document, points)
    extent: np.ndarray = (np.asarray(document.heights.shape[::-1]) - 1) * GRID_SPACING_WORLD
    area_map_ratio: float = regularity.calculate_polygon_area(points) / float(np.prod(extent))
    spans: np.ndarray = np.ptp(points, axis=0)
    short_long_ratio: float = float(spans.min() / spans.max())
    if short_long_ratio < district.MIN_DISTRICT_SHORT_LONG_SIDE_RATIO:
        warnings.append(
            f"District is a thin strip: shorter/longer side {short_long_ratio:.3f} is below "
            f"MIN_DISTRICT_SHORT_LONG_SIDE_RATIO={district.MIN_DISTRICT_SHORT_LONG_SIDE_RATIO:g} "
            "(shipped built districts); widen it to leave broad plazas and yards."
        )
    if area_map_ratio < MIN_NOTCHED_DISTRICT_AREA_MAP_RATIO:
        return warnings
    min_depth_world: float = float(np.ptp(points, axis=0).min()) * MIN_SIGNIFICANT_NOTCH_SHORT_SIDE_RATIO
    signed_area: float = float(np.sum(
        points[:, 0] * np.roll(points[:, 1], -1)
        - points[:, 1] * np.roll(points[:, 0], -1)
    ))
    # Small outline wobbles must not satisfy the bays-and-spurs requirement.
    notch_count = 0
    for index, point in enumerate(polygon):
        previous: district.Point = polygon[index - 1]
        following: district.Point = polygon[(index + 1) % len(polygon)]
        incoming: np.ndarray = np.subtract(point, previous)
        outgoing: np.ndarray = np.subtract(following, point)
        turn: float = float(incoming[0] * outgoing[1] - incoming[1] * outgoing[0])
        if turn * signed_area < 0 and district.distance(point, previous, following) >= min_depth_world:
            notch_count += 1
    if notch_count < MIN_DISTRICT_NOTCH_COUNT:
        warnings.append(
            f"District outline has {notch_count} significant notches; needs at least {MIN_DISTRICT_NOTCH_COUNT} "
            f"with depth {min_depth_world:g} world units for its size. Draw a district outline with bays and spurs."
        )
    return warnings


def _nearest_boundary_point(
    polygon: district.Polygon, point: district.Point,
) -> district.Point:
    return min(
        (district.project(point, start, end) for start, end in district.edges(polygon)),
        key=lambda boundary: math.dist(point, boundary),
    )


def _boundary_fractions(
    polygon: district.Polygon, start: district.Point, end: district.Point,
) -> list[float]:
    delta: np.ndarray = np.subtract(end, start)
    fractions: set[float] = {0.0, 1.0}
    for first, second in district.edges(polygon):
        edge: np.ndarray = np.subtract(second, first)
        offset: np.ndarray = np.subtract(first, start)
        determinant: float = float(delta[0] * edge[1] - delta[1] * edge[0])
        if determinant == 0:
            continue
        along: float = float((offset[0] * edge[1] - offset[1] * edge[0]) / determinant)
        across: float = float((offset[0] * delta[1] - offset[1] * delta[0]) / determinant)
        if 0 <= along <= 1 and 0 <= across <= 1:
            fractions.add(along)
    return sorted(fractions)


def _outside_segment_point(
    polygon: district.Polygon, start: district.Point, end: district.Point, segment_index: int,
) -> tuple[district.Point | None, str]:
    if not district.contains_point(polygon, start):
        return start, f"point[{segment_index}]"
    if not district.contains_point(polygon, end):
        return end, f"point[{segment_index + 1}]"
    fractions: list[float] = _boundary_fractions(polygon, start, end)
    # Sampling between exact boundary crossings detects even narrow concave exits.
    for lower, upper in itertools.pairwise(fractions):
        fraction: float = (lower + upper) * district.HALF_RATIO
        sample: district.Point = (
            start[0] + fraction * (end[0] - start[0]),
            start[1] + fraction * (end[1] - start[1]),
        )
        if not district.contains_point(polygon, sample):
            return sample, f"segment[{segment_index}]"
    return None, ""


def _prepare_streets(
    polygon: district.Polygon, streets: tuple[district.Polygon, ...],
) -> tuple[tuple[district.Polygon, ...], list[str]]:
    prepared: list[district.Polygon] = []
    clipped: list[str] = []
    for street_index, lane in enumerate(streets):
        points: list[district.Point] = list(lane)
        for point_index in (0, len(points) - 1):
            point: district.Point = points[point_index]
            boundary: district.Point = _nearest_boundary_point(polygon, point)
            distance_world: float = math.dist(point, boundary)
            if distance_world > STREET_ENDPOINT_TOLERANCE_WORLD:
                continue
            if district.contains_point(polygon, point) and distance_world > district.GEOMETRY_EPSILON_WORLD:
                continue
            neighbour: district.Point = points[1 if point_index == 0 else -2]
            fractions: list[float] = _boundary_fractions(polygon, neighbour, point)
            # Keep the original direction when trimming a small endpoint overshoot.
            crossings: list[float] = [fraction for fraction in fractions if 0 < fraction < 1]
            if crossings and not district.contains_point(polygon, point):
                fraction: float = crossings[-1]
                boundary = (
                    neighbour[0] + fraction * (point[0] - neighbour[0]),
                    neighbour[1] + fraction * (point[1] - neighbour[1]),
                )
            points[point_index] = boundary
            clipped.append(f"street[{street_index}] point[{point_index}] clipped to {tuple(round(value) for value in boundary)}")
        for segment_index, (start, end) in enumerate(itertools.pairwise(points)):
            if start == end:
                raise AgentToolError("Supplied streets need distinct consecutive points")
            outside: district.Point | None
            location: str
            outside, location = _outside_segment_point(polygon, start, end, segment_index)
            if outside is not None:
                boundary = _nearest_boundary_point(polygon, outside)
                distance_world = math.dist(outside, boundary)
                raise AgentToolError(
                    f"Supplied streets must stay inside the district area: street[{street_index}] {location} "
                    f"at point {tuple(round(value) for value in outside)} is {distance_world:.0f} world units outside; "
                    f"nearest boundary point {tuple(round(value) for value in boundary)} "
                    f"(endpoint clipping tolerance {STREET_ENDPOINT_TOLERANCE_WORLD:g} world units)"
                )
        prepared.append(tuple(points))
    return tuple(prepared), clipped


def _find_landmark_dressing(context: AgentContext) -> list[str]:
    names: list[str] = _find_catalogue_dressing(context, LANDMARK_NAME_PARTS)
    # A city plaza takes the urban statues when the game has them.
    urban_names: list[str] = [name for name in names if name.startswith(STOCK_URBAN_NAME_PREFIX)]
    return urban_names or names


def _find_touched_edges(document: MapDocument, polygon: district.Polygon) -> tuple[str, ...]:
    """Playable edges ("left", "right", "bottom", "top") the district backs onto."""
    playable: tuple[district.Point, district.Point] | None = document.playable_bounds()
    xmin, xmax, ymin, ymax = document.placement_bounds()
    if playable is not None:
        (xmin, ymin), (xmax, ymax) = playable
    margin_world: float = PLAYABLE_EDGE_CONTACT_WORLD
    min_x, min_y, max_x, max_y = district.bounds(polygon)
    contacts: dict[str, bool] = {
        "left": min_x - xmin <= margin_world, "right": xmax - max_x <= margin_world,
        "bottom": min_y - ymin <= margin_world, "top": ymax - max_y <= margin_world,
    }
    return tuple(edge for edge, touches in contacts.items() if touches)


def choose_spine_axis_from_map_edges(document: MapDocument, polygon: district.Polygon) -> str:
    """Run the spine away from the edge the district stands against, so it leaves the city into open ground."""
    touched: tuple[str, ...] = _find_touched_edges(document, polygon)
    runs_along_x: bool = any(edge in touched for edge in ("left", "right"))
    runs_along_y: bool = any(edge in touched for edge in ("bottom", "top"))
    if runs_along_x == runs_along_y:
        return district.choose_spine_axis(polygon)
    return district.AXIS_X if runs_along_x else district.AXIS_Y


def plan_spine_road(document: MapDocument, spine: district.Polygon, seed: int) -> tuple[district.Point, ...]:
    """Control points of the road that continues the spine from its inner end into natural ground."""
    xmin, xmax, ymin, ymax = document.placement_bounds()
    side_world: float = min(xmax - xmin, ymax - ymin)

    def measure_edge_distance_world(point: district.Point) -> float:
        return min(point[0] - xmin, xmax - point[0], point[1] - ymin, ymax - point[1])

    inner: district.Point = max((spine[0], spine[-1]), key=measure_edge_distance_world)
    outer: district.Point = spine[-1] if inner == spine[0] else spine[0]
    direction: np.ndarray = np.subtract(inner, outer) / math.dist(inner, outer)
    normal: np.ndarray = np.array((-direction[1], direction[0]))
    length_world: float = side_world * SPINE_ROAD_LENGTH_SIDE_RATIO
    # The bend side follows the seed so roads from different seeds do not all veer the same way.
    bend_world: float = length_world * SPINE_ROAD_BEND_LENGTH_RATIO * (1.0 if seed % 2 == 0 else -1.0)
    points: list[np.ndarray] = [
        np.asarray(inner),
        np.asarray(inner) + direction * length_world * district.HALF_RATIO,
        np.asarray(inner) + direction * length_world + normal * bend_world,
    ]
    lower: np.ndarray = np.array((xmin, ymin)) + SPINE_ROAD_EDGE_MARGIN_WORLD
    upper: np.ndarray = np.array((xmax, ymax)) - SPINE_ROAD_EDGE_MARGIN_WORLD
    return tuple(tuple(float(value) for value in np.clip(point, lower, upper)) for point in points)


def _calculate_area_centroid(polygon: district.Polygon) -> np.ndarray:
    points: np.ndarray = np.asarray(polygon, dtype=np.float64)
    following: np.ndarray = np.roll(points, -1, axis=0)
    cross: np.ndarray = points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]
    # Shoelace centroid: each edge's triangle to the origin weighted by its signed area.
    return np.sum((points + following) * cross[:, None], axis=0) / (CENTROID_AREA_FACTOR * np.sum(cross) * district.HALF_RATIO)


def _composition_warnings(
    document: MapDocument, polygon: district.Polygon, layout: district.Layout, spine_road_slot: int | None,
) -> list[str]:
    warnings: list[str] = []
    xmin, xmax, ymin, ymax = document.placement_bounds()
    side_world: float = min(xmax - xmin, ymax - ymin)
    map_centre: np.ndarray = np.array((xmin + xmax, ymin + ymax)) * district.HALF_RATIO
    offset_world: float = float(np.linalg.norm(_calculate_area_centroid(polygon) - map_centre))
    if offset_world < side_world * MAX_CENTRED_DISTRICT_OFFSET_SIDE_RATIO:
        warnings.append(
            f"District centre is {offset_world:.0f} world units from the map centre, within "
            f"{MAX_CENTRED_DISTRICT_OFFSET_SIDE_RATIO:.0%} of the map side; a centred city reads as a generated compound. "
            "Move the district against one or two map edges.")
    if not _find_touched_edges(document, polygon):
        warnings.append(
            f"District touches no map edge (none within {PLAYABLE_EDGE_CONTACT_WORLD:g} world units of the playable edge); "
            "put it against one or two map edges, as Mandalore keeps its city to one corner.")
    # A walled city's rampart lines replace blocks and streets, so it has no spine or plaza to miss.
    if not layout.blocks:
        return warnings
    if layout.spine_index is None:
        warnings.append("No spine street fits this outline; supply one long axis-aligned street in streets or widen the district.")
    elif spine_road_slot is None:
        warnings.append("The spine street has no road out of the district; pass spine_road_slot (or street_slot) "
                        "or carve a road on from its inner end with carve_path.")
    if layout.landmark_block_index is None:
        warnings.append(f"No landmark block: the district needs at least {district.MIN_BLOCKS_FOR_LANDMARK_BLOCK} blocks "
                        "to leave one open as a plaza; enlarge the district or reduce block_size_range.")
    return warnings


def _find_reference_city(context: AgentContext) -> reference.UrbanModules | None:
    """The planet's largest reference city; None without a game, a planet name or an urban reference map."""
    if context.game is None:
        return None
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if not planet:
        return None
    try:
        profiles: tuple[reference.ReferenceProfile, ...] = reference.profile_document_planet(
            context.game, context.document, planet, "both" if context.game.mod else "stock")
    except ValueError:
        # A planet without reference maps has no city to learn from; the Mandalore fallbacks apply.
        return None
    cities: list[reference.UrbanModules] = [urban for profile in profiles if profile.kind == "land"
                                           for urban in profile.urban_modules]
    return max(cities, key=lambda urban: urban.module_count, default=None)


def _cache_reference_city(context: AgentContext, arguments: dict[str, object]) -> None:
    """build_district's prepare hook: profile the planet's reference maps before the undo step refuses to read them."""
    _find_reference_city(context)


@dataclass(frozen=True)
class WalledCityPlan:
    """Rampart size and line layout for composition walled, learned from the reference city."""

    rampart_height_world: float
    rampart_width_world: float
    layout: ramparts.RampartLayout


def _plan_walled_city(city: reference.UrbanModules | None, arguments: BuildDistrictArguments) -> WalledCityPlan:
    height_world: float = DEFAULT_RAMPART_HEIGHT_WORLD if city is None else city.rampart_height_world
    width_world: float = DEFAULT_RAMPART_WIDTH_WORLD
    layout: ramparts.RampartLayout = ramparts.MANDALORE_RAMPART_LAYOUT
    if city is not None:
        width_world = city.rampart_width_world or DEFAULT_RAMPART_WIDTH_WORLD
        layout = city.rampart_layout or layout
    return WalledCityPlan(arguments.get("rampart_height", height_world), arguments.get("rampart_width", width_world),
                          layout)


def _split_rampart_modules(walls: tuple[district.ObjectType, ...],
                           crest_facades: tuple[district.ObjectType, ...]) -> ramparts.RampartModules:
    """Half-walls for the parapets, walls for the centreline, tunnels for the gaps; other fence types are unused."""
    labels: list[str | None] = [reference.classify_urban_module(entry.name) for entry in walls]
    return ramparts.RampartModules(
        parapets=tuple(entry for entry, label in zip(walls, labels) if label == reference.URBAN_PARAPET_CLASS),
        # Crest facades also sit among the wall types; only plain walls share the centreline with them by the learned share.
        centres=tuple(entry for entry, label in zip(walls, labels) if label == reference.URBAN_WALL_CLASS),
        facades=crest_facades,
        tunnels=tuple(entry for entry, label in zip(walls, labels) if label == reference.URBAN_TUNNEL_CLASS))


def _is_in_gate(footprint: district.Polygon, gates: np.ndarray) -> bool:
    corners: np.ndarray = np.asarray(footprint)
    low: np.ndarray = np.clip(np.floor(corners.min(axis=0) / shaping.CELL).astype(int), 0, None)
    high: np.ndarray = np.ceil(corners.max(axis=0) / shaping.CELL).astype(int) + 1
    return bool(gates[low[1]:high[1], low[0]:high[0]].any())


def _open_route_gates(city: ramparts.RampartCity, gates: np.ndarray) -> ramparts.RampartCity:
    """The city without the crest and tunnel modules standing in a route gate."""
    return replace(city, placements=tuple(placement for placement in city.placements
                                          if not _is_in_gate(placement.footprint, gates)))


def _raise_ramparts(document: MapDocument, city: ramparts.RampartCity, area_plane: np.ndarray,
                    plan: WalledCityPlan, gates: np.ndarray) -> None:
    """Raise the rampart dashes in this district's undo step, before the props are placed onto them; route gates
    stay at the ground they had."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    floor_world: float = float(np.median(world[area_plane])) if area_plane.any() else 0.0
    window: shaping.Window | None = ramparts.plan_rampart_window(
        city, area_plane, floor_world, plan.rampart_height_world, plan.rampart_width_world)
    # No dash or a zero rampart_height keeps the district flat by request.
    if window is None:
        return
    gated_weight: np.ndarray = window.weight * ~gates[window.rows, window.cols]
    _apply_window(document, replace(window, weight=gated_weight.astype(np.float32)), "District ramparts")


def _measure_placed_ramparts(document: MapDocument, layout: district.Layout) -> tuple[float, float | None]:
    """(rampart_height_world, rampart_width_world) under the placed fence modules: crest terrain above tunnel terrain."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    crest_cells: list[tuple[int, int]] = []
    floor_cells: list[tuple[int, int]] = []
    for placed in layout.placements:
        if placed.role != "walls":
            continue
        cell: tuple[int, int] = (min(world.shape[0] - 1, max(0, round(placed.position[1] / shaping.CELL))),
                                 min(world.shape[1] - 1, max(0, round(placed.position[0] / shaping.CELL))))
        (floor_cells if district.is_tunnel(placed.type_name) else crest_cells).append(cell)
    # Without tunnels every fence module is crest and floor alike, so the city reads flat: tunnels mark the floor.
    return reference.measure_ramparts(world, crest_cells, floor_cells or crest_cells)


def _reference_city_warnings(document: MapDocument, polygon: district.Polygon,
                             city: reference.UrbanModules | None) -> list[str]:
    """Warn (never refuse) when the outline's map share or edge contact departs from the reference city's."""
    if city is None or city.district_area_share_ratio <= 0:
        return []
    xmin, xmax, ymin, ymax = document.placement_bounds()
    share_ratio: float = district.area(polygon) / ((xmax - xmin) * (ymax - ymin))
    lower_ratio: float = city.district_area_share_ratio / census.REFERENCE_DEPARTURE_FACTOR_RATIO
    upper_ratio: float = city.district_area_share_ratio * census.REFERENCE_DEPARTURE_FACTOR_RATIO
    warnings: list[str] = []
    if not lower_ratio <= share_ratio <= upper_ratio:
        warnings.append(
            f"District covers {share_ratio:.1%} of the map; reference city {city.map} covers "
            f"{city.district_area_share_ratio:.1%} (district_area_share_ratio). Size the outline within "
            f"{lower_ratio:.1%} to {upper_ratio:.1%}.")
    edge_contact: str = reference.classify_edge_contact(_find_touched_edges(document, polygon))
    if edge_contact != city.edge_contact:
        warnings.append(
            f"District edge contact is {edge_contact}; reference city {city.map} sits as {city.edge_contact} "
            f"(touching {', '.join(city.touched_edges) or 'no edge'}). Place the outline the same way.")
    return warnings


def _measure_district(
    document: MapDocument, polygon: district.Polygon, layout: district.Layout,
    buildings: tuple[district.ObjectType, ...], paved_share: float,
) -> dict[str, object]:
    """The built district's composition against the shipped ranges, as build_district reports it."""
    wall_runs: tuple[district.PlacementRun, ...] = district.measure_placement_runs(layout.placements, "walls")
    building_runs: tuple[district.PlacementRun, ...] = district.measure_placement_runs(layout.placements, "buildings")
    district_spans_world: np.ndarray = np.ptp(np.asarray(polygon), axis=0)
    short_long_side_ratio: float = float(district_spans_world.min() / district_spans_world.max())
    building_count: int = sum(placed.role == "buildings" for placed in layout.placements)
    facade_names: set[str] = {entry.name for entry in buildings if district.is_facade(entry)}
    assembly_count: int = building_count + sum(placed.role == "walls" for placed in layout.placements)
    free_standing_count: int = sum(placed.role == "buildings" and placed.type_name not in facade_names for placed in layout.placements)
    tall: district.TallFacadeMeasurement = district.measure_tall_facades(layout.placements, buildings)
    return {
        "short_long_side_ratio": short_long_side_ratio,
        "short_long_side_minimum_ratio": district.MIN_DISTRICT_SHORT_LONG_SIDE_RATIO,
        "paved_share_ratio": paved_share,
        "paved_target_share_ratio": DISTRICT_PAVED_TARGET_SHARE_RATIO,
        "shipped_paved_share_range_ratio": SHIPPED_PAVED_SHARE_RANGE_RATIO,
        "longest_wall_run_world": max((run.length_world for run in wall_runs), default=0.0),
        "shipped_wall_run_range_world": SHIPPED_WALL_RUN_RANGE_WORLD,
        "longest_same_type_run_count": max((len(run.indices) for run in building_runs), default=0),
        "shipped_same_type_run_range_count": SHIPPED_SAME_TYPE_RUN_RANGE_COUNT,
        "free_standing_tower_share_ratio": free_standing_count / assembly_count if assembly_count else None,
        "street_facade_share_ratio": 1 - free_standing_count / assembly_count if assembly_count else None,
        "shipped_free_standing_share_range_ratio": SHIPPED_FREE_STANDING_SHARE_RANGE_RATIO,
        "tall_facade_height_world": district.TALL_FACADE_HEIGHT_WORLD,
        "facade_count": tall.facade_count, "tall_facade_count": tall.tall_count,
        "tall_facade_share_ratio": tall.share_ratio,
        "longest_tall_facade_run_count": tall.longest_run_count,
        "shipped_tall_facade_share_range_ratio": district.SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO,
        "shipped_tall_facade_run_range_count": district.SHIPPED_TALL_FACADE_RUN_RANGE_COUNT,
        "building_share_basis": "non-facade building modules versus facade/wall/tunnel/corner modules (shape proxy)",
        "playable_edge_contacts": list(_find_touched_edges(document, polygon)),
    }


def build_district(context: AgentContext, arguments: BuildDistrictArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    polygon: district.Polygon = tuple(tuple(point) for point in arguments["area"])
    xmin, xmax, ymin, ymax = document.placement_bounds()
    if any(not (xmin <= x <= xmax and ymin <= y <= ymax) for x, y in polygon):
        raise AgentToolError("District area is outside the map extent")
    previous: list[compositions.CompositionRecord] = [record for record in compositions.read_compositions(document)
        if record["kind"] == "district" and compositions.polygons_overlap(
            polygon, tuple(tuple(point) for point in record["area"]))]
    replaced_ids: set[int] = compositions.remove_compositions(document, previous)
    layers_before: np.ndarray = document.layers.copy()
    areas_before: list[list[list[float]]] = json.loads(
        dict(document.sidecar.extra).get(regularity.DISTRICT_ROUTE_AREAS_KEY, "[]"))
    streets: tuple[district.Polygon, ...] = tuple(
        tuple(tuple(point) for point in lane) for lane in arguments.get("streets", ())
    )
    clipped: list[str]
    streets, clipped = _prepare_streets(polygon, streets)
    clear_ids: set[int] = set(arguments.get("clear_blocking_ids", ())) - replaced_ids
    existing_ids: set[int] = {placed.objectid for placed in document.objects}
    missing_ids: set[int] = clear_ids - existing_ids
    if missing_ids:
        raise AgentToolError(f"clear_blocking_ids not found: {sorted(missing_ids)}")
    choices: dict[str, TemplateChoice] = {}
    skipped: list[SkippedType] = []
    catalogue_buildings: tuple[district.ObjectType, ...] = ()
    building_entries: list[Any] | None = arguments.get("building_types")
    if building_entries is None:
        catalogue_buildings = _find_catalogue_buildings(context)
        facades: tuple[district.ObjectType, ...] = district.prefer_cover_facades(
            tuple(entry for entry in catalogue_buildings if district.is_facade(entry))
        )
        interiors: tuple[district.ObjectType, ...] = tuple(entry for entry in catalogue_buildings if not district.is_facade(entry))
        if context.game is not None and context.game.mod is None:
            stock_facades: tuple[district.ObjectType, ...] = tuple(entry for entry in facades if STOCK_FACADE_NAME_PART in entry.name)
            facades = stock_facades or facades
            interiors = tuple(sorted(interiors, key=lambda entry: (STOCK_FACADE_NAME_PART not in entry.name, entry.name)))
            # The square BUILDFACADE models fill interiors; all of them give block palettes room to rotate.
            stock_interiors: tuple[district.ObjectType, ...] = tuple(entry for entry in interiors if STOCK_FACADE_NAME_PART in entry.name)
            interiors = stock_interiors or interiors
        else:
            interiors = interiors[:1]
        building_entries = [entry.name for entry in facades + interiors]
        if not building_entries:
            raise AgentToolError("No catalogue building props have resolved footprints under the height cap; supply building_types")
    buildings: tuple[district.ObjectType, ...] = _record_resolved_types(
        context, building_entries, choices, skipped, limit_building_height=True,
    )
    added_low_facades: list[str] = []
    has_tall_facades: bool = any(district.is_facade(entry) and entry.height_world > district.TALL_FACADE_HEIGHT_WORLD for entry in buildings)
    has_low_facades: bool = any(district.is_facade(entry) and entry.height_world <= district.TALL_FACADE_HEIGHT_WORLD for entry in buildings)
    if has_tall_facades and not has_low_facades:
        catalogue_buildings = catalogue_buildings or _find_catalogue_buildings(context)
        low_facades: list[district.ObjectType] = sorted((entry for entry in catalogue_buildings
            if district.is_facade(entry) and entry.height_world <= district.TALL_FACADE_HEIGHT_WORLD),
            key=lambda entry: (entry.has_obstacle_cover is not True, STOCK_FACADE_NAME_PART not in entry.name, entry.name))
        if low_facades:
            added_low_facades = [low_facades[0].name]
            buildings += _record_resolved_types(context, added_low_facades, choices, skipped, limit_building_height=True)
    is_walled: bool = arguments.get("composition", district.COMPOSITION_FRONTAGE) == district.COMPOSITION_WALLED
    # A walled city stands its square BUILDFACADE modules on rampart crests in the fence rows, not in block interiors.
    crest_facades: tuple[district.ObjectType, ...] = tuple(
        entry for entry in buildings if is_walled and district.is_crest_facade(entry))
    buildings = tuple(entry for entry in buildings if entry not in crest_facades)
    reported_buildings: tuple[district.ObjectType, ...] = buildings
    buildings = district.prefer_cover_facades(buildings)
    height_limit_world: float = district.calculate_interior_height_limit(buildings)
    for entry in buildings:
        if not district.is_facade(entry) and entry.height_world > height_limit_world:
            skipped.append(SkippedType(
                name=entry.name,
                reason=f"interior height {entry.height_world:.2f} world units exceeds {district.MAX_INTERIOR_FACADE_HEIGHT_RATIO:g} times tallest facade ({height_limit_world:.2f} world units allowed)",
            ))
    buildings = tuple(
        entry for entry in buildings
        if district.is_facade(entry) or entry.height_world <= height_limit_world
    )
    facade_warnings: list[str] = []
    if added_low_facades:
        facade_warnings.append(f"Added loaded low facade {added_low_facades[0]} to keep the supplied tall palette within shipped skyline caps.")
    if not any(district.is_facade(entry) for entry in buildings) and not crest_facades:
        catalogue_buildings = catalogue_buildings or _find_catalogue_buildings(context)
        facade_warnings.append(_format_facade_warning(catalogue_buildings))
    if "building_types" in arguments and not crest_facades and not any(
        district.is_facade(entry) and entry.has_obstacle_cover is True for entry in buildings
    ):
        catalogue_buildings = catalogue_buildings or _find_catalogue_buildings(context)
        cover_names: list[str] = [
            entry.name for entry in catalogue_buildings
            if district.is_facade(entry) and entry.has_obstacle_cover is True
        ]
        facade_warnings.append(
            "No obstacle-cover facade building types supplied: no facade has LAND_OBSTACLE "
            "in LandBehavior/Behavior. Retaining footprint-based selection; cover is unknown "
            "without readable game XML. Catalogue obstacle-cover facades: "
            + ("; ".join(cover_names[:MAX_REPORTED_FACADE_TYPES]) or "none with resolved geometry under the height cap")
        )
    all_requested_buildings_are_too_tall: bool = not buildings and bool(skipped) and all(
        "too tall for the game camera" in entry["reason"] for entry in skipped
    )
    if all_requested_buildings_are_too_tall:
        raise AgentToolError("All requested buildings are too tall for the game camera: " + "; ".join(
            f"{entry['name']}: {entry['reason']}" for entry in skipped
        ))
    has_skipped_buildings: bool = bool(skipped)
    wall_entries: list[Any] | None = arguments.get("wall_types")
    if wall_entries is None:
        wall_entries = _find_catalogue_dressing(context, WALL_NAME_PARTS)
    clutter_entries: list[Any] | None = arguments.get("clutter_types")
    if clutter_entries is None:
        clutter_entries = _find_catalogue_dressing(context, CLUTTER_NAME_PARTS)
    walls: tuple[district.ObjectType, ...] = _record_resolved_types(
        context, wall_entries, choices, skipped, limit_building_height=True,
    ) + crest_facades
    reference_city: reference.UrbanModules | None = _find_reference_city(context)
    walled_plan: WalledCityPlan = _plan_walled_city(reference_city, arguments)
    clutter: tuple[district.ObjectType, ...] = _record_resolved_types(
        context, clutter_entries, choices, skipped, limit_building_height=True,
    )
    for entry in clutter:
        if entry.height_world > height_limit_world:
            skipped.append(SkippedType(
                name=entry.name,
                reason=f"clutter height {entry.height_world:.2f} exceeds interior height limit {height_limit_world:.2f} world units",
            ))
    clutter = tuple(entry for entry in clutter if entry.height_world <= height_limit_world)
    landmark_entries: list[Any] | None = arguments.get("landmark_types")
    if landmark_entries is None:
        landmark_entries = _find_landmark_dressing(context)
    landmark_props: tuple[district.ObjectType, ...] = _record_resolved_types(
        context, landmark_entries, choices, skipped, limit_building_height=True,
    )
    occupied: list[district.Polygon] = []
    footprints: dict[int, district.Polygon] = {}
    for placed in document.objects:
        footprint: district.Footprint | None = document.known_footprint(placed.type_crc)
        if footprint is not None:
            rectangle: district.Polygon = district.rectangle(
                placed.position[:2], placed.rotation[2], footprint
            )
            footprints[placed.objectid] = rectangle
            if placed.objectid not in clear_ids:
                occupied.append(rectangle)
    settings: district.Settings = district.Settings(
        street_width=arguments.get("street_width", district.DEFAULT_STREET_WIDTH_WORLD),
        block_size=tuple(
            arguments.get("block_size_range", district.DEFAULT_BLOCK_SIZE_WORLD)
        ),
        edge_raggedness=arguments.get(
            "edge_raggedness", district.DEFAULT_EDGE_RAGGEDNESS_RATIO
        ),
        orientation_variation=arguments.get(
            "orientation_variation", district.DEFAULT_ORIENTATION_VARIATION_DEGREES
        ),
        density=arguments.get("density", district.DEFAULT_DENSITY_RATIO),
        seed=arguments.get("seed", 0),
        spine=arguments.get("spine", True),
        spine_axis=choose_spine_axis_from_map_edges(document, polygon),
        landmark_block=arguments.get("landmark_block", True),
        composition=arguments.get("composition", district.COMPOSITION_FRONTAGE),
    )
    rampart_city: ramparts.RampartCity | None = None
    if is_walled:
        # A walled city is its rampart lines on an open floor: no blocks, streets or interior buildings (u31 report).
        # Ramparts leave a gate wherever a stored land route crosses: in the urban layer replay a rampart dash stood
        # across a trail and steepened it from 35 to 80 degrees.
        route_gates: np.ndarray = playability.rasterize_land_route_reach(document, 0.0)
        rampart_city = _open_route_gates(ramparts.plan_rampart_city(
            polygon, walled_plan.layout, _split_rampart_modules(walls, crest_facades), walled_plan.rampart_width_world,
            tuple(occupied), settings.seed), route_gates)
        layout: district.Layout = district.Layout(streets=(), blocks=(), placements=rampart_city.placements)
    else:
        try:
            layout = district.generate(
                polygon, buildings, settings, streets, walls, clutter, tuple(occupied), landmark_types=landmark_props,
            )
        except ValueError as error:
            raise AgentToolError(str(error)) from error
    blocking: dict[int, list[int]] = {
        object_id: [
            index for index, (lane, width_world) in enumerate(
                zip(layout.streets, layout.street_widths_world)
            ) if district.crosses_street(rectangle, lane, width_world)
        ]
        for object_id, rectangle in footprints.items()
    }
    non_blocking_ids: set[int] = {object_id for object_id in clear_ids if not blocking.get(object_id)}
    if non_blocking_ids:
        raise AgentToolError(f"clear_blocking_ids are not blocking a district street: {sorted(non_blocking_ids)}")
    remaining_ids: list[int] = [object_id for object_id, indices in blocking.items() if indices and object_id not in clear_ids]
    if remaining_ids:
        details: list[str] = []
        for object_id in remaining_ids[:MAX_REPORTED_BLOCKING_OBJECTS]:
            placed: Any = document.object(object_id)
            position: tuple[int, ...] = tuple(round(value) for value in placed.position)
            details.append(
                f"id {object_id}, type {context.provider.type_name(placed)}, position {position}, "
                f"street indices {blocking[object_id]} (zero-based)"
            )
        raise AgentToolError(
            f"An existing object blocks a district street; {len(remaining_ids)} blocking objects "
            f"(showing up to {MAX_REPORTED_BLOCKING_OBJECTS}): " + "; ".join(details)
            + ". Remove them with edit_objects or pass their ids in clear_blocking_ids to remove exactly those objects in the district undo step."
        )
    pad_relief_world = 0.0
    if "foundation_height" in arguments:
        pad_relief_world = _measure_pad_relief_world(document, layout, arguments["foundation_height"])
        if pad_relief_world > district.MAX_UNLINED_PAD_RELIEF_WORLD:
            raise AgentToolError(
                f"foundation_height exposes {pad_relief_world:.2f} world units at the pad edge; "
                f"unlined pad relief cap is {district.MAX_UNLINED_PAD_RELIEF_WORLD:g}. "
                "Omit foundation_height or keep pads near adjacent terrain. "
                "Build tall retaining-wall assemblies explicitly before using elevated decks."
            )
    if clear_ids:
        document.delete_objects(sorted(clear_ids))
    pavement_slot: int | None = arguments.get("pavement_slot")
    if pavement_slot is None:
        pavement_slot = next((index for index, name in enumerate(document.layer_names or ())
                              if is_paving_texture(name) and "street" not in name.casefold()), None)
    pavement_weight: np.ndarray
    fringe_plane: np.ndarray
    pavement_weight, fringe_plane = _plan_pavement(document, polygon, settings.seed)
    layout = _add_fringe_clutter(layout, polygon, clutter, fringe_plane, tuple(occupied), settings.seed)
    for block in layout.blocks:
        if context.check_cancelled is not None:
            context.check_cancelled()
        if "foundation_height" in arguments and block.use == "buildings":
            plateau(
                context,
                {
                    "polygon": block.polygon,
                    "height": arguments["foundation_height"],
                    "falloff": 0.0,
                    "edge_roughness": 0.0,
                },
            )
    area_plane: np.ndarray = masking.polygon_plane(polygon, document.heights.shape)
    # Pavement stays off steep ground the district leaves unlevelled, read before the ramparts rise: the urban replay's
    # walled corner paved 424 such cliff cells, 0.019 of Mandalore's rock share.
    pavement_weight &= slope_rule.slope_plane(document.heights) < reference.STEEP_SLOPE_MIN_DEGREES
    if rampart_city is not None:
        _raise_ramparts(document, rampart_city, area_plane, walled_plan, route_gates)
    worn_slot: int | None = None
    if pavement_slot is not None:
        worn_slot = _paint_district_pavement(context, pavement_weight, pavement_slot, settings.seed)
    if "street_slot" in arguments:
        weight = _street_plane(layout, document.heights.shape, axis_only=True) & area_plane
        _fill_texture(context, weight, arguments["street_slot"], "District streets")
    spine_road: tuple[district.Point, ...] = ()
    spine_road_slot: int | None = arguments.get("spine_road_slot", arguments.get("street_slot", pavement_slot))
    if layout.spine_index is not None and spine_road_slot is not None:
        spine_road = plan_spine_road(document, layout.streets[layout.spine_index], settings.seed)
        paint_texture(context, {
            "slot": spine_road_slot, "seed": settings.seed,
            "polygon": [list(point) for point in sites.plan_road_outline(spine_road, SPINE_ROAD_WIDTH_WORLD, settings.seed)],
        })
    diagonal_indices: list[int] = [
        index for index, lane in enumerate(layout.streets)
        if any(not district.is_axis_aligned(start, end) for start, end in itertools.pairwise(lane))
    ]
    street_warnings: list[str] = []
    facade_depth_world: float = min(
        (min(entry.footprint[:2]) for entry in buildings if district.is_facade(entry)), default=0.0,
    )
    if settings.street_width > district.MAX_STREET_WIDTH_WORLD:
        street_warnings.append(
            f"street_width {settings.street_width:g} exceeds the typical city street cap "
            f"{district.MAX_STREET_WIDTH_WORLD:g} world units; use the {district.DEFAULT_STREET_WIDTH_WORLD:g}-unit default."
        )
    if facade_depth_world and settings.street_width > facade_depth_world * district.MAX_STREET_FACADE_DEPTH_RATIO:
        street_warnings.append(
            f"street_width is {settings.street_width / facade_depth_world:.2f} times the shallowest facade depth "
            f"({facade_depth_world:.2f} world units), above {district.MAX_STREET_FACADE_DEPTH_RATIO:g}; reduce street_width."
        )
    if diagonal_indices:
        fallback: str = (
            "Diagonal segments use pavement_slot instead of street_slot."
            if "pavement_slot" in arguments else "Supply pavement_slot to paint diagonal segments as pavement; they receive no street paint."
        )
        street_warnings.append(
            f"Street indices {diagonal_indices} (zero-based) have segments more than "
            f"{district.STREET_AXIS_TOLERANCE_DEGREES:g} degrees from a map axis: "
            f"diagonal streets stair-step on the {GRID_SPACING_WORLD:g}-unit terrain grid. " + fallback
        )
    placements: tuple[district.Placement, ...] = layout.placements
    ids: list[int] = []
    if placements:
        ids = document.place_objects(
            context.provider,
            choices[placements[0].type_name],
            [item.position for item in placements],
            headings=[item.heading for item in placements],
            choices=[choices[item.type_name] for item in placements],
        )
    coverage: tuple[district.FrontageCoverage, ...] = district.measure_frontage_coverage(layout, buildings)
    available_world: float = sum(entry.available_world for entry in coverage)
    coverage_ratio: float = sum(entry.covered_world for entry in coverage) / available_world if available_world else 0.0
    # A walled city lines only its spine with facades, so its fences are judged by the frontage-gap check alone.
    coverage_warnings: list[str] = [] if is_walled else [
        f"Buildings block {entry.block_index} frontage coverage {entry.ratio:.1%} is below "
        f"{district.MIN_FRONTAGE_COVERAGE_RATIO:.0%}; {SMALLER_MODULES_HINT}"
        for entry in coverage if entry.ratio < district.MIN_FRONTAGE_COVERAGE_RATIO
    ]
    assembly_coverage: tuple[district.FrontageCoverage, ...] = district.measure_frontage_coverage(
        layout, buildings, include_walls=True,
    )
    coverage_warnings.extend(
        f"Block {entry.block_index} frontage_gap_ratio {1.0 - entry.ratio:.1%} exceeds "
        f"{district.MAX_FRONTAGE_GAP_RATIO:.0%}; supply smaller wall or corner modules."
        for entry in assembly_coverage if 1.0 - entry.ratio > district.MAX_FRONTAGE_GAP_RATIO
    )
    assembly_available_world: float = sum(entry.available_world for entry in assembly_coverage)
    frontage_gap_ratio: float = (
        1.0 - sum(entry.covered_world for entry in assembly_coverage) / assembly_available_world
        if assembly_available_world else 0.0
    )
    if frontage_gap_ratio > district.MAX_FRONTAGE_GAP_RATIO:
        coverage_warnings.append(
            f"frontage_gap_ratio {frontage_gap_ratio:.1%} exceeds {district.MAX_FRONTAGE_GAP_RATIO:.0%}; "
            "use smaller wall modules or narrower streets to close facade rows and corners."
        )
    paving_slots: list[int] = [index for index, name in enumerate(document.layer_names or ()) if is_paving_texture(name)]
    # Explicit slots remain supported for synthetic/custom catalogues whose names carry no material class.
    paving_slots.extend(slot for slot in (pavement_slot, arguments.get("street_slot")) if slot is not None)
    courtyard_slot: int | None = None
    courtyard_cells = 0
    if pavement_slot is not None:
        courtyard_slot, courtyard_cells = _paint_district_courtyards(context, layout, area_plane, paving_slots, settings.seed)
    paved_share: float = float(np.isin(document.layers[area_plane], paving_slots).mean()) if area_plane.any() else 0.0
    composition_warnings: list[str] = (_composition_warnings(document, polygon, layout, spine_road_slot)
                                       + _reference_city_warnings(document, polygon, reference_city))
    rampart_height_world: float
    rampart_width_world: float | None
    rampart_height_world, rampart_width_world = _measure_placed_ramparts(document, layout)
    if paved_share > SHIPPED_PAVED_SHARE_RANGE_RATIO[1]:
        composition_warnings.append(
            f"District paved share {paved_share:.1%} exceeds the shipped maximum {SHIPPED_PAVED_SHARE_RANGE_RATIO[1]:.1%}; "
            "load an unlocked grass/dirt texture for overgrown courtyards, or leave more space inside blocks away from streets."
        )
    result: ToolResult = _build_result(layout, ids, skipped, settings, has_skipped_buildings, reported_buildings)
    result.data["counts"]["frontage_coverage_ratio"] = coverage_ratio
    result.data["counts"]["frontage_gap_ratio"] = frontage_gap_ratio
    building_points: list[district.Point] = [placed.position for placed in layout.placements if placed.role == "buildings"]
    result.data["counts"]["blocks_with_buildings"] = sum(
        any(district.contains_point(block.polygon, point) for point in building_points) for block in layout.blocks)
    result.data["counts"]["buildings_per_hectare"] = (
        len(building_points) / (district.area(polygon) / reference.HECTARE_SQUARE_WORLD_UNITS))
    regularity.record_district_route_area(document, arguments["area"])
    compositions.record_composition(document, kind="district", owner="", area=[list(point) for point in polygon],
        object_ids=ids, layers_before=layers_before, area_key=regularity.DISTRICT_ROUTE_AREAS_KEY, areas_before=areas_before,
        details={DISTRICT_MIN_BLOCK_SIZE_DETAIL: layout.effective_min_block_size_world})
    return replace(
        result,
        summary=result.summary + ("; " + "; ".join(clipped) if clipped else ""),
        data={
            **result.data,
            "paved_polygon": [list(point) for point in polygon] if pavement_slot is not None else [],
            "pavement_slots": [slot for slot in (pavement_slot, worn_slot) if slot is not None],
            "courtyard_slot": courtyard_slot, "courtyard_cells": courtyard_cells,
            "low_facade_types_added": added_low_facades,
            "paving_fringe_cells": int(np.count_nonzero(fringe_plane & np.isin(document.layers, paving_slots))),
            "district_measurements": _measure_district(document, polygon, layout, buildings, paved_share),
            "frontage_gap_ratio": frontage_gap_ratio,
            "pad_treatment": "low unlined step" if "foundation_height" in arguments else "terrain unchanged",
            "pad_edge_relief_world": pad_relief_world,
            # Measured under the placed fence modules; the requested values come from the reference city.
            "rampart_height_world": rampart_height_world,
            "rampart_width_world": rampart_width_world,
            "requested_rampart_height_world": walled_plan.rampart_height_world if is_walled else 0.0,
            "requested_rampart_width_world": walled_plan.rampart_width_world if is_walled else None,
            "reference_city": None if reference_city is None else {
                "map": reference_city.map, "district_area_share_ratio": reference_city.district_area_share_ratio,
                "edge_contact": reference_city.edge_contact, "rampart_height_world": reference_city.rampart_height_world,
                "rampart_width_world": reference_city.rampart_width_world},
            "clipped_streets": clipped,
            "cleared_blocking_ids": sorted(clear_ids),
            "replaced_district_object_ids": sorted(replaced_ids),
            "warnings": _district_shape_warnings(document, polygon) + composition_warnings + facade_warnings + street_warnings + coverage_warnings,
            "spine_index": layout.spine_index,
            "spine_road": [[round(value) for value in point] for point in spine_road],
            "landmark_block_index": layout.landmark_block_index,
            "block_palettes": {
                index: [palette.facade.name if palette.facade else None, palette.interior.name if palette.interior else None]
                for index, palette in layout.block_palettes[:MAX_RESULT_LIST_ITEMS]
            },
            "rejected_placements": dict(layout.rejected_placements),
            "frontage_coverage": [
                {"block_index": entry.block_index, "frontage_coverage_ratio": entry.ratio,
                 "frontage_gap_ratio": 1.0 - assembly_entry.ratio,
                 "available_world": entry.available_world, "covered_world": entry.covered_world}
                for entry, assembly_entry in zip(coverage, assembly_coverage)
            ],
        },
    )


def _summarize_street(lane: district.Polygon) -> district.Polygon:
    indices: np.ndarray = np.linspace(
        0, len(lane) - 1, min(len(lane), MAX_RESULT_STREET_POINTS), dtype=int
    )
    return tuple(
        tuple(float(round(value)) for value in lane[index]) for index in indices
    )


def _build_result(
    layout: district.Layout,
    ids: list[int],
    skipped: list[SkippedType],
    settings: district.Settings,
    has_skipped_buildings: bool,
    building_types: tuple[district.ObjectType, ...],
) -> ToolResult:
    placements: tuple[district.Placement, ...] = layout.placements
    counts: dict[str, int | float] = {
        role: sum(item.role == role for item in placements)
        for role in ROLES
    }
    counts.update(
        edge_blocks_open=sum(
            block.touches_boundary and block.use == "yard" for block in layout.blocks
        ),
        buildings_blocks=sum(block.use == "buildings" for block in layout.blocks),
        objects=len(ids),
        blocks=len(layout.blocks),
        streets=len(layout.streets),
        main_streets=layout.main_street_count,
        secondary_streets=len(layout.streets) - layout.main_street_count,
    )
    per_type_counts: dict[str, int] = dict(
        sorted(Counter(item.type_name for item in placements).items())
    )
    building_counts: Counter[str] = Counter(
        item.type_name for item in placements if item.role == "buildings"
    )
    building_cover: dict[str, BuildingCoverSummary] = {
        entry.name: BuildingCoverSummary(
            classification=(
                "unknown" if entry.has_obstacle_cover is None
                else "land_obstacle" if entry.has_obstacle_cover else "no_land_obstacle"
            ),
            is_facade=district.is_facade(entry),
            placed_count=building_counts[entry.name],
        )
        for entry in sorted(building_types, key=lambda entry: entry.name)
    }
    facades: tuple[BuildingCoverSummary, ...] = tuple(
        summary for summary in building_cover.values() if summary["is_facade"]
    )
    facade_count: int = sum(summary["placed_count"] for summary in facades)
    cover_facade_count: int = sum(
        summary["placed_count"] for summary in facades if summary["classification"] == "land_obstacle"
    )
    counts.update(
        facades=facade_count,
        cover_facades=cover_facade_count,
        unknown_cover_facades=sum(
            summary["placed_count"] for summary in facades if summary["classification"] == "unknown"
        ),
        facade_cover_share_ratio=cover_facade_count / facade_count if facade_count else 0.0,
    )
    skipped = list({item["name"]: item for item in skipped}.values())
    collections: dict[str, int] = {
        "streets": len(layout.streets),
        "blocks": len(layout.blocks),
        "ids": len(ids),
        "skipped_types": len(skipped),
        "per_type_counts": len(per_type_counts),
        "building_cover_by_type": len(building_cover),
    }
    truncated: dict[str, int] = {
        name: count - MAX_RESULT_LIST_ITEMS
        for name, count in collections.items()
        if count > MAX_RESULT_LIST_ITEMS
    }
    simplified_streets: int = sum(
        len(lane) > MAX_RESULT_STREET_POINTS
        for lane in layout.streets[:MAX_RESULT_LIST_ITEMS]
    )
    if simplified_streets:
        truncated["street_points"] = simplified_streets
    truncation_summary: str = (
        "; result lists truncated (see truncated)" if truncated else ""
    )
    hints: list[str] = []
    if layout.effective_min_block_size_world > settings.block_size[0]:
        hints.append(f"Raised effective minimum block size to {layout.effective_min_block_size_world:g} world units to leave building depth after street setbacks.")
    # A walled city lines only its spine with buildings, so few buildings per block is its design, not a shortfall.
    is_low_fill: bool = counts["buildings"] / max(1, counts["buildings_blocks"]) < MIN_BUILDINGS_PER_BUILDINGS_BLOCK
    if is_low_fill and settings.composition != district.COMPOSITION_WALLED:
        if has_skipped_buildings:
            hints.append("Low building fill: skipped types reduce the usable palette; choose building types with resolved footprints.")
        elif settings.density < district.DEFAULT_DENSITY_RATIO:
            hints.append("Low building fill: density rejects too many candidates; increase density.")
        else:
            hints.append(f"Low building fill: street_width against block_size_range leaves little buildable depth; reduce street_width or {SMALLER_MODULES_HINT}")
    return ToolResult(
        f"Built district: {counts['buildings']} buildings, {counts['walls']} walls, {counts['clutter']} clutter; {counts['blocks']} blocks, {counts['streets']} streets; skipped {len(skipped)} types{truncation_summary}",
        {
            "streets": [
                _summarize_street(lane)
                for lane in layout.streets[:MAX_RESULT_LIST_ITEMS]
            ],
            "blocks": [
                _summarize_block(block)
                for block in layout.blocks[:MAX_RESULT_LIST_ITEMS]
            ],
            "ids": ids[:MAX_RESULT_LIST_ITEMS],
            "skipped_types": sorted(skipped, key=lambda item: item["name"])[
                :MAX_RESULT_LIST_ITEMS
            ],
            "per_type_counts": dict(
                list(per_type_counts.items())[:MAX_RESULT_LIST_ITEMS]
            ),
            "building_cover_by_type": dict(list(building_cover.items())[:MAX_RESULT_LIST_ITEMS]),
            "cover_property": "LAND_OBSTACLE in inherited LandBehavior/Behavior (obstacle-cover proxy; projectile blocking and garrison unverified)",
            "counts": counts,
            "main_street_width_world": settings.street_width,
            "secondary_street_width_world": district.secondary_street_width(settings),
            "street_widths_world": list(layout.street_widths_world[:MAX_RESULT_LIST_ITEMS]),
            "effective_min_block_size_world": layout.effective_min_block_size_world,
            "hint": " ".join(hints),
            "truncated": truncated,
        },
    )


class _WeightedTypeRequired(TypedDict):
    """The key every weighted type entry needs."""
    type: str


class WeightedType(_WeightedTypeRequired, total=False):
    """One entry of a tool's weighted type list: an object type and its relative weight (default 1)."""
    weight: float


class _BuildDistrictArgumentsRequired(TypedDict):
    """The keys build_district's schema requires."""
    area: list[list[float]]


class BuildDistrictArguments(_BuildDistrictArgumentsRequired, total=False):
    """The build_district tool's optional arguments, over the required base (schema in register_district_tools)."""
    building_types: list[WeightedType]
    wall_types: list[WeightedType]
    clutter_types: list[WeightedType]
    landmark_types: list[WeightedType]
    composition: Literal["frontage", "walled"]
    rampart_height: float
    rampart_width: float
    spine: bool
    landmark_block: bool
    spine_road_slot: int
    streets: list[list[list[float]]]
    clear_blocking_ids: list[int]
    street_width: float
    block_size_range: list[float]
    edge_raggedness: float
    orientation_variation: float
    density: float
    seed: int
    foundation_height: float
    pavement_slot: int
    street_slot: int


def register_district_tools() -> None:
    weighted_type: dict[str, object] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["type"],
        "properties": {
            "type": {
                "type": "string",
                "description": "Catalogue object type name; unknown names refuse with suggestions.",
            },
            "weight": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "Relative selection weight; default 1.",
            },
        },
    }
    # The registry's schema subset has no union types; weighted entries keep every caller unambiguous.
    type_list: dict[str, object] = {
        "type": "array",
        "items": weighted_type,
        "description": "Object type entries with optional relative weights; unknown footprints are skipped and reported.",
    }
    properties: dict[str, object] = {
        "area": {
            **POLYGON_SCHEMA,
            "description": "Required district boundary in world units. Cover part of the map, preferably to one side.",
        },
        "building_types": {
            **type_list, "minItems": 1,
            "description": f"Optional palette. Defaults to catalogue building facades plus at most one interior type (stock: every square BUILDFACADE interior, so block palettes rotate). Facades prefer inherited LAND_OBSTACLE in LandBehavior/Behavior when available; otherwise selection falls back to footprint shape. Cover classification is an obstacle proxy, not verified projectile blocking or garrison capability. Facades have measured long/short footprint ratio >= {district.FACADE_MIN_WIDTH_DEPTH_RATIO:g}; they line streets edge to edge. Other buildings fill interiors. A palette without facades still builds and warns with catalogue suggestions and footprints.",
        },
        "wall_types": {**type_list, "description": "Defaults to measured catalogue HALFWALL, WALL and TUNNEL props; [] disables walls. Gap fillers close facade rows and corners; with composition walled they fence every block."},
        "clutter_types": {**type_list, "description": "Defaults to measured catalogue generator, crate, electric-box and pipe props; [] disables clutter."},
        "landmark_types": {**type_list, "description": "Plaza props for the landmark block: the largest stands at its centre, the rest ring it. Defaults to catalogue statues (urban first); [] leaves an open plaza."},
        "composition": {
            "type": "string", "enum": list(district.COMPOSITIONS),
            "description": (f"'{district.COMPOSITION_FRONTAGE}' (default) lines every street with facades and closes gaps with walls. "
                            f"'{district.COMPOSITION_WALLED}' builds Mandalore's wall-and-tunnel city: long straight rampart lines "
                            "across an open floor, half-walls, walls and crest facades on raised dashes, tunnels in the gaps; no blocks or streets."),
        },
        "rampart_height": {
            "type": "number", "minimum": 0,
            "description": (f"Composition {district.COMPOSITION_WALLED} only: crest modules stand on raised earth ramparts this many "
                            "world units above the district floor, tunnels in floor-level gaps, streets at floor. Defaults to the "
                            "planet reference city's rampart_height_world, else "
                            f"{DEFAULT_RAMPART_HEIGHT_WORLD:g} (Mandalore); 0 keeps the district flat."),
        },
        "rampart_width": {
            "type": "number", "exclusiveMinimum": 0,
            "description": ("Rampart cross-section at half its height in world units; defaults to the planet reference city's "
                            f"rampart_width_world, else {DEFAULT_RAMPART_WIDTH_WORLD:g} (Mandalore)."),
        },
        "spine": {"type": "boolean", "description": "Split the district first with a long axis-aligned spine street running away from the map edge the district touches; default true."},
        "landmark_block": {"type": "boolean", "description": f"Leave one block beside the spine open as a landmark plaza (needs at least {district.MIN_BLOCKS_FOR_LANDMARK_BLOCK} blocks); default true."},
        "spine_road_slot": {"type": "integer", "minimum": 0, "description": f"Texture slot for the road continuing the spine {SPINE_ROAD_LENGTH_SIDE_RATIO:.0%} of the map side into natural ground; default street_slot, then pavement_slot."},
        "streets": {
            "type": "array",
            "items": {"type": "array", "minItems": 2, "items": POINT_SCHEMA},
            "description": f"Lanes in world units, indexed from zero; endpoints on or up to {STREET_ENDPOINT_TOLERANCE_WORLD:g} world units beyond the boundary are clipped and reported; additional branching lanes connect blocks.",
        },
        "clear_blocking_ids": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Delete exactly these existing street-blocking object ids in the same undo step. Unknown or non-blocking ids refuse.",
        },
        "street_width": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": f"Gameplay corridor width in world units; default {district.DEFAULT_STREET_WIDTH_WORLD:g}. Warns above {district.MAX_STREET_WIDTH_WORLD:g} or {district.MAX_STREET_FACADE_DEPTH_RATIO:g} times facade depth. Secondary streets use narrower lanes.",
        },
        "block_size_range": {
            **POINT_SCHEMA,
            "description": "[minimum, maximum] equivalent square block sides in world units; default [300, 700].",
        },
        "edge_raggedness": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "Boundary inset, open edge blocks and density/size falloff ratio; default 0.75.",
        },
        "orientation_variation": {
            "type": "number",
            "minimum": 0,
            "maximum": district.MAX_ORIENTATION_VARIATION_DEGREES,
            "description": f"Interior building angle variation in degrees; default 0. Generated streets and block splits follow map axes. Bounds interior building jitter around the nearest street direction, capped at {district.HEADING_JITTER_DEGREES:g} degrees; zero aligns exactly. Facade rows always align exactly.",
        },
        "density": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "Building acceptance ratio; default 0.8.",
        },
        "seed": {
            "type": "integer",
            "description": "Deterministic layout seed; default 0.",
        },
        "foundation_height": {
            "type": "number",
            "description": f"Optional absolute pad height in world units; omitted leaves terrain unchanged. Refuses exposed edge relief above {district.MAX_UNLINED_PAD_RELIEF_WORLD:g}; tall decks need explicit retaining assemblies.",
        },
        "pavement_slot": {
            "type": "integer",
            "minimum": 0,
            "description": f"Paving slot for blocks, plazas, yards and streets. Defaults to the first loaded paving slot. Targets {DISTRICT_PAVED_TARGET_SHARE_RATIO:.0%} paved share with coherent overgrown courtyards and planters inside blocks, within the shipped {SHIPPED_PAVED_SHARE_RANGE_RATIO[0]:.0%} to {SHIPPED_PAVED_SHARE_RANGE_RATIO[1]:.1%} range; requires an unlocked loaded grass/dirt texture. Mixes a second non-street paving texture for wear, with a ragged outer fringe and clutter. Returns paved_polygon for protection wiring.",
        },
        "street_slot": {
            "type": "integer",
            "minimum": 0,
            "description": f"Optional street paint, off by default. Only segments within {district.STREET_AXIS_TOLERANCE_DEGREES:g} degrees of a map axis are painted, snapped to that axis. Diagonal segments retain pavement_slot and warn with street indices; diagonal streets stair-step on the {GRID_SPACING_WORLD:g}-unit terrain grid.",
        },
    }
    register(
        ToolSpec(
            "build_district",
            regularity.BUILD_DISTRICT_TITLE,
            f"Build an irregular land city or industrial district in one undoable step. An area overlapping a recorded district replaces that district's own objects, paint and route record first; adjacent boundaries remain separate. Main streets default to {district.DEFAULT_STREET_WIDTH_WORLD:g} world units and warn above {district.MAX_STREET_WIDTH_WORLD:g} or {district.MAX_STREET_FACADE_DEPTH_RATIO:g} facade depths. Omitted wall/clutter palettes default to measured catalogue props; [] disables them. Walls and corners close residual frontage; frontage_gap_ratio above {district.MAX_FRONTAGE_GAP_RATIO:.0%} warns. Automatic pads refuse edge relief above {district.MAX_UNLINED_PAD_RELIEF_WORLD:g} world units. Counts include facade_cover_share_ratio and measured frontage_coverage_ratio; building_cover_by_type reports each resolved building type as land_obstacle, no_land_obstacle or unknown. A supplied palette without obstacle-cover facades warns with catalogue suggestions; buildings blocks below {district.MIN_FRONTAGE_COVERAGE_RATIO:.0%} usable facade coverage warn. Optional building_types defaults to catalogue facades plus at most one interior type (stock: every square BUILDFACADE interior). Measured long/short footprint ratio >= {district.FACADE_MIN_WIDTH_DEPTH_RATIO:g} defines facades; they line streets edge to edge and face the corridor. Other types fill interiors only up to {district.MAX_INTERIOR_FACADE_HEIGHT_RATIO:g} times the tallest measured facade in use; taller types are skipped with measured heights (without facades the absolute cap applies). A supplied palette without facades still builds and warns with up to {MAX_REPORTED_FACADE_TYPES} catalogue facade names and footprints. Interior buildings follow the nearest street; building models above {district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD:g} world units are skipped as too tall for the game camera (all too tall refuses). Returns rounded street samples, block centres/sizes/headings/uses, capped ids, skipped type reasons and per-type counts; truncated reports omitted items. Paving targets {DISTRICT_PAVED_TARGET_SHARE_RATIO:.0%} coverage, within the shipped {SHIPPED_PAVED_SHARE_RANGE_RATIO[0]:.0%} to {SHIPPED_PAVED_SHARE_RANGE_RATIO[1]:.1%} range, with coherent overgrown courtyard and planter patches inside blocks; streets stay paved. Uses pavement_slot or loaded paving; a second paving texture adds wear. Facades above {district.TALL_FACADE_HEIGHT_WORLD:g} world units are capped to {district.SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO[1]:.1%} of facade modules and {district.SHIPPED_TALL_FACADE_RUN_RANGE_COUNT[1]} per continuous tall run, using fitting low facades or courtyard gaps. A supplied all-tall palette receives a loaded low facade when available, reported in low_facade_types_added. Reports actual tall share and run against the shipped ranges. Returns paved_polygon and district_measurements against shipped ranges. Thin strips warn. Walls and repeated building runs are capped to shipped maxima. street_slot paint is optional and off by default; only axis-aligned segments are painted, with warnings and pavement fallback for diagonals beyond {district.STREET_AXIS_TOLERANCE_DEGREES:g} degrees. Generated streets and block splits follow map axes. Composition: the first split is a spine street that runs away from the map edge the district touches and continues as a painted road into natural ground; blocks grow with distance from the spine; one block beside the spine stays open as a landmark plaza; touching buildings blocks rotate (facade, interior) palettes. composition walled instead builds the reference city's rampart lines (reference_profile urban_modules rampart_layout: lines per axis, span, dash and gap lengths, module spacing) at new seeded positions on an open floor: straight earth dashes (rampart_height, rampart_width) crowned by half-wall parapets and a wall and square-BUILDFACADE centreline, tunnels in the floor-level gaps, no blocks or streets; rampart_height_world reports the measured result. Warns when the outline departs from the reference city's district_area_share_ratio by more than the census factor or from its edge_contact. Counts report blocks_with_buildings and buildings_per_hectare. Warns when the district is centred (within {MAX_CENTRED_DISTRICT_OFFSET_SIDE_RATIO:.0%} of the map side) or touches no map edge. Dress surrounding ground separately.",
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["area"],
                "properties": properties,
            },
            True,
            build_district,
            prepare=_cache_reference_city,
        )
    )

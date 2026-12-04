"""Build and judge terrain layers from a resolved GC brief and skeleton.
The caller owns document creation, marker placement, and saving.
Builders receive the style row through _STYLE_ROW because their signature is fixed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from functools import partial
import logging
from math import ceil, dist
from typing import Any, Literal, cast

import numpy as np

from tededit import canyon_measurements, forest_ground, headless, landmarks, paths, scatter, shaping
from tededit.canyon_generator import DrainageReach
from tededit.document import MapDocument
from tededit.forest_ground import ForestProfile
from tededit.gameplay import ENTRY_NAME, GC_MARKER_TYPES, REINFORCEMENT_CAP_TYPES
from tededit.layout_planner import Crossing
from tededit.sites import Point
from tededit.water_profile import WaterProfile

from . import (census, layer_profiles, reference, registry, river_crossings, tools_canyon, tools_objects,
               tools_reference, tools_review, tools_terrain, tools_water)
from .base_build_pads import BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
from .gc_skeleton import GcSkeleton
from .map_brief import LAYER_NAMES, Feature, ResolvedBrief, derive_seed
from .registry import AgentContext, AgentToolError
from .results import ToolResult
from .tools_relief import MAX_RELIEF_RERUNS, count_relief_calls, replay_with_relief_call_count
from .tools_water import REQUESTED_LAKE_COUNT_METRIC

MIDDLE_RATIO = 0.5
# Two samples per terrain cell so a diagonal site link cannot skip a one-cell wet strip.
SITE_LINK_SAMPLES_PER_CELL = 2
NEAR_SIDE_RATIO = 0.25
FAR_SIDE_RATIO = 0.75
COURSE_BEND_SIDE_RATIO = 0.12
COURSE_STEP_SIDE_RATIO = 0.025
COURSE_CLEARANCE_WORLD = 200.0
DRESSING_MIN_SPACING_WORLD = 30.0
# Dressing keeps the stand rule's clearance around every campaign marker.
DRESSING_MARKER_CLEARANCE_WORLD = BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
_CAMPAIGN_MARKER_NAMES: frozenset[str] = frozenset(
    name.casefold() for name in (ENTRY_NAME, *GC_MARKER_TYPES.values(), *REINFORCEMENT_CAP_TYPES)
)
# shape_reference_relief enforces this rerun cap per document.
MAX_LAYER_RERUNS = MAX_RELIEF_RERUNS
NEAREST_COURSE_NOTE = "used the nearest valid course."
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class FailingMeasure:
    metric: str
    value: float
    low: float | None
    high: float | None


@dataclass(frozen=True)
class LayerOutcome:
    layer: str
    status: Literal["passed", "short_of_bar"]
    attempts: int
    seeds: tuple[int, ...]
    failing: tuple[FailingMeasure, ...]
    notes: tuple[str, ...]
    rim_failing: tuple[FailingMeasure, ...] = ()


@dataclass(frozen=True)
class LayerAttempt:
    """Tool failures and whether a new seed can change them."""

    gates: tuple[FailingMeasure, ...]
    seed_dependent_failure: bool
    notes: tuple[str, ...] = ()


LayerBuilder = Callable[[AgentContext, ResolvedBrief, GcSkeleton, int], LayerAttempt]

# Keep the supplied census row across retries without sharing it with another build thread.
_STYLE_ROW: ContextVar[Mapping[str, Any] | None] = ContextVar("layer_style_row", default=None)


def read_style_row(context: AgentContext, resolved: ResolvedBrief) -> Mapping[str, Any]:
    style: Mapping[str, Any] | None = _STYLE_ROW.get()
    if style is not None and style["map"].casefold() == resolved.style_map.casefold():
        return style
    rows: list[Mapping[str, Any]] = layer_profiles.read_pool_rows(context.game, layer_profiles.ROLE_CAMPAIGN)
    for row in rows:
        if row["map"].casefold() == resolved.style_map.casefold():
            return row
    raise AgentToolError(f"No census profile for style map {resolved.style_map}")


def _read_tool_gates(result: ToolResult) -> tuple[FailingMeasure, ...]:
    gates: list[FailingMeasure] = []
    for field in ("gates", "forest_gate"):
        readings: Any = result.data.get(field, {})
        entries: Any = readings.items() if isinstance(readings, dict) else ((gate["metric"], gate) for gate in readings)
        for metric, gate in entries:
            # Relief, water and paint emit passed. close_forest_ground emits is_passing.
            if gate.get("passed", gate.get("is_passing")) is not False:
                continue
            value: object = gate["value"]
            low: float | None = gate.get("minimum")
            high: float | None = gate.get("maximum")
            if isinstance(value, (int, float)):
                gates.append(FailingMeasure(metric, float(value), low, high))
            elif isinstance(value, list):
                # Forest invariants list unreachable markers or each drop ring's free share.
                gates.append(FailingMeasure(metric, min(value, default=0.0), low, high)
                             if low is not None else FailingMeasure(metric, len(value), None, 0.0))
            elif isinstance(value, dict):
                gates.append(FailingMeasure(metric, 1.0, None, 0.0))
    return tuple(gates)


def run_layer_tool(
    context: AgentContext, name: str, arguments: dict[str, object], gates: list[FailingMeasure], notes: list[str],
) -> ToolResult | None:
    try:
        result: ToolResult = registry.run_tool(context, name, arguments)
    except AgentToolError as error:
        _record_tool_refusal(name, error, gates, notes)
        return None
    gates.extend(_read_tool_gates(result))
    return result


def _record_tool_refusal(name: str, error: AgentToolError, gates: list[FailingMeasure], notes: list[str]) -> None:
    notes.append(f"{name}: {error}")
    failures: tuple[FailingMeasure, ...] = _read_tool_gates(error.result) if error.result is not None else ()
    gates.extend(failures or (FailingMeasure(f"{name}_refused", 1.0, None, 0.0),))


def build_frame_canvas(context: AgentContext, resolved: ResolvedBrief, _skeleton: GcSkeleton | None,
                       _seed: int) -> LayerAttempt:
    if context.game is None:
        raise AgentToolError("Loading a style map's texture slots needs a configured game folder")
    stock: headless.Game = reference.stock_context(context.game)
    style: MapDocument = MapDocument.from_bytes(stock.data.read(resolved.style_map), persist_cache=False)
    inset: reference.PlayableInset | None = tools_reference.read_playable_inset_world(stock, resolved.style_map, style)
    document: MapDocument = context.document
    fields: list[dict[str, object]] = [{"name": "map.planet_name", "target": None, "value": resolved.planet_tag}]
    fields.extend({"name": "terrain.layer_color", "target": {"slot": slot}, "value": texture}
                  for slot, texture in enumerate(style.layer_names)
                  if texture != document.layer_names[slot])
    gates: list[FailingMeasure] = []
    notes: list[str] = []
    run_layer_tool(context, "set_map_fields", {"fields": fields}, gates, notes)
    if inset is not None:
        _, style_width, _, style_height = style.placement_bounds()
        _, width, _, height = document.placement_bounds()
        rect: list[list[float]] = [[inset.min_x / style_width * width, inset.min_y / style_height * height],
                                  [width - inset.max_x / style_width * width, height - inset.max_y / style_height * height]]
        run_layer_tool(
            context, "set_playable_bounds", {"rect": rect, "reference_map": resolved.style_map}, gates, notes,
        )
    return LayerAttempt(tuple(gates), False, tuple(notes))


def read_playable_corners(document: MapDocument) -> tuple[Point, Point]:
    corners: tuple[Point, Point] | None = document.playable_bounds()
    if corners is not None:
        return corners
    left, right, bottom, top = document.placement_bounds()
    return (left, bottom), (right, top)


def _find_ford_banks(
    document: MapDocument, entry: Point, site: Point,
) -> list[tuple[Point, Point]]:
    table_world: float | None = reference.read_water_level_world(document)
    if table_world is None or entry == site:
        return []
    sample_count: int = ceil(dist(entry, site) * SITE_LINK_SAMPLES_PER_CELL / shaping.CELL) + 1
    points: np.ndarray = np.linspace(entry, site, sample_count)
    columns, rows = np.rint(points.T / shaping.CELL).astype(int)
    is_wet: np.ndarray = document.heights[rows, columns] * document.height_scale < table_world
    edges: np.ndarray = np.flatnonzero(np.diff(is_wet))
    # Each wet run with dry ground at both ends needs its own ford, even when the river bends back.
    if is_wet[0]:
        edges = edges[1:]
    banks: list[tuple[Point, Point]] = []
    for first, last in zip(edges[::2], edges[1::2]):
        banks.append((tuple(points[first]), tuple(points[last + 1])))
    return banks


def _find_channel_intersections(entry: Point, site: Point, reach: DrainageReach) -> np.ndarray:
    """Arc positions where the straight site link cuts the stored canyon centreline."""
    link: np.ndarray = np.subtract(site, entry)
    segments: np.ndarray = np.diff(reach.points_world, axis=0)
    offsets: np.ndarray = reach.points_world[:-1] - entry
    normal: np.ndarray = np.array((-link[1], link[0]))
    divisors: np.ndarray = segments @ normal
    is_nonparallel: np.ndarray = divisors != 0
    along_reach: np.ndarray = -(offsets[is_nonparallel] @ normal) / divisors[is_nonparallel]
    contacts: np.ndarray = offsets[is_nonparallel] + along_reach[:, None] * segments[is_nonparallel]
    along_link: np.ndarray = contacts @ link
    is_on_link: np.ndarray = (0 <= along_link) & (along_link <= link @ link)
    is_on_reach: np.ndarray = (0 <= along_reach) & (along_reach <= 1)
    arc: np.ndarray = reach.along_world[:-1][is_nonparallel] + along_reach * np.diff(reach.along_world)[is_nonparallel]
    return arc[is_on_link & is_on_reach]


def _try_skeleton_crossings(
    context: AgentContext, candidates: Sequence[tuple[Point, Point]], *, is_ford: bool,
    placed: dict[tuple[Point, Point], int],
) -> None:
    last_error: AgentToolError | None = None
    for banks in candidates:
        if banks in placed:
            return
        try:
            placed[banks] = tools_terrain.place_skeleton_crossing(context, *banks, is_ford=is_ford)
        except AgentToolError as error:
            last_error = error
            continue
        return
    if last_error is not None:
        # Not raised: campaign lint C14 and the gameplay shortfall report the site that stays cut off.
        LOGGER.warning("No campaign crossing could be placed near %s: %s", candidates[0], last_error)


def _find_canyon_candidates(
    ground_world: np.ndarray, reach: DrainageReach, along_world: float,
) -> list[tuple[Point, Point]]:
    # Narrows already have room for a crossing and gentler approaches than the rest of the banks.
    narrows: list[float] = sorted(reach.narrows_along_world, key=lambda narrow: abs(narrow - along_world))
    sections: list[tuple[Point, Point]] = []
    for candidate_world in dict.fromkeys((*narrows, along_world)):
        candidate: canyon_measurements.CrossingSuggestion | None = canyon_measurements.measure_crossing_at(
            ground_world, reach, candidate_world)
        if candidate is not None:
            sections.append((candidate.start, candidate.end))
    return sections


def connect_skeleton_sites(document: MapDocument, skeleton: GcSkeleton) -> list[Crossing]:
    """Cross the terrain barriers on each straight link from the entry to a campaign site."""
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    records: dict[str, tools_canyon.CanyonRecord] = tools_canyon.read_canyon_records(document)
    reaches: list[DrainageReach] = []
    for path in document.sidecar.paths:
        if path.name not in records:
            continue
        reaches.append(tools_canyon.read_canyon_reach(document, path))
        for points in records[path.name]["tributaries"]:
            tributary: paths.StoredPath = replace(path, points=tuple(tuple(point) for point in points))
            reach: DrainageReach = tools_canyon.read_canyon_reach(document, tributary)
            reaches.append(replace(reach, narrows_along_world=()))
    ground_world: np.ndarray = document.heights.astype(float) * document.height_scale
    placed: dict[tuple[Point, Point], int] = {}
    for site in (skeleton.base_site, *skeleton.reinforcement_anchors):
        for banks in _find_ford_banks(document, skeleton.entry, site):
            _try_skeleton_crossings(context, (banks,), is_ford=True, placed=placed)
        for reach in reaches:
            for along_world in _find_channel_intersections(skeleton.entry, site, reach):
                candidates: list[tuple[Point, Point]] = _find_canyon_candidates(ground_world, reach, float(along_world))
                _try_skeleton_crossings(context, candidates, is_ford=False, placed=placed)
    recorded: dict[int | None, Crossing] = {
        crossing.deck_id: crossing for crossing in river_crossings.list_planner_crossings(document)
    }
    return [recorded[crossing_id] for crossing_id in placed.values()]


def _feature_target(document: MapDocument, feature: Feature, skeleton: GcSkeleton, seed: int) -> tuple[Point, int]:
    """Return the target and the axis the course crosses (0 = x, 1 = y)."""
    low, high = read_playable_corners(document)
    if feature.where == "between_entry_and_base":
        entry, base = skeleton.entry, skeleton.base_site
        return ((entry[0] + base[0]) * MIDDLE_RATIO, (entry[1] + base[1]) * MIDDLE_RATIO), int(
            abs(base[0] - entry[0]) < abs(base[1] - entry[1]))
    ratios: dict[str, Point] = {
        "centre": (MIDDLE_RATIO, MIDDLE_RATIO), "north": (MIDDLE_RATIO, NEAR_SIDE_RATIO),
        "south": (MIDDLE_RATIO, FAR_SIDE_RATIO), "east": (FAR_SIDE_RATIO, MIDDLE_RATIO),
        "west": (NEAR_SIDE_RATIO, MIDDLE_RATIO), "off_centre": (NEAR_SIDE_RATIO, FAR_SIDE_RATIO),
    }
    random: np.random.Generator = np.random.default_rng(seed)
    x_ratio, y_ratio = ratios.get(feature.where) or tuple(random.uniform(NEAR_SIDE_RATIO, FAR_SIDE_RATIO, size=2))
    return (low[0] + (high[0] - low[0]) * x_ratio, low[1] + (high[1] - low[1]) * y_ratio), int(
        feature.where in ("north", "south"))


def _find_clear_courses(target: Point, spans: Point, cross_axis: int,
                        protected: tuple[tuple[Point, float], ...]) -> list[list[list[float]]]:
    transverse_world: float = spans[cross_axis]
    length_world: float = spans[1 - cross_axis]
    bend_world: float = transverse_world * COURSE_BEND_SIDE_RATIO
    aim_world: float = target[cross_axis]
    positions: list[float] = np.arange(bend_world, transverse_world - bend_world,
                                       transverse_world * COURSE_STEP_SIDE_RATIO).tolist()
    if bend_world <= aim_world <= transverse_world - bend_world:
        positions.append(aim_world)
    through_world: float = target[1 - cross_axis]
    along: tuple[float, ...] = (0.0, through_world * MIDDLE_RATIO, through_world,
                               (through_world + length_world) * MIDDLE_RATIO, length_world)
    swing: tuple[float, ...] = (0.0, -1.0, 0.0, 1.0, 0.0)
    anchors: np.ndarray = np.asarray([point for point, _radius in protected])
    radii: np.ndarray = np.asarray([radius for _point, radius in protected])
    courses: list[list[list[float]]] = []
    for centre_world in dict.fromkeys(positions):
        course: np.ndarray = np.array([(centre_world + amount * bend_world, position_world)
                                      for amount, position_world in zip(swing, along, strict=True)])
        if cross_axis:
            course = course[:, ::-1]
        # A bend may clear an anchor even when the straight chord crosses its yard.
        segments: np.ndarray = np.diff(course, axis=0)
        offsets: np.ndarray = anchors[:, None, :] - course[:-1]
        progress: np.ndarray = np.clip((offsets * segments).sum(axis=2) / (segments ** 2).sum(axis=1), 0, 1)
        distances: np.ndarray = np.linalg.norm(offsets - progress[:, :, None] * segments, axis=2)
        if np.all(distances.min(axis=1) >= radii):
            courses.append(course.tolist())
    return courses


def _plan_courses(document: MapDocument, feature: Feature, skeleton: GcSkeleton, seed: int,
                  gates: list[FailingMeasure], notes: list[str]) -> list[list[list[float]]]:
    target, cross_axis = _feature_target(document, feature, skeleton, seed)
    _, width_world, _, height_world = document.placement_bounds()
    spans: Point = (width_world, height_world)
    protected: tuple[tuple[Point, float], ...] = (
        (skeleton.base_site, max(skeleton.base_radius_world, COURSE_CLEARANCE_WORLD)),
        (skeleton.entry, COURSE_CLEARANCE_WORLD),
    )
    if feature.kind != "canyon":
        protected += tuple((point, COURSE_CLEARANCE_WORLD) for point in skeleton.reinforcement_anchors)
    candidates: list[list[list[float]]] = _find_clear_courses(target, spans, cross_axis, protected)
    candidates.extend(_find_clear_courses(target, spans, 1 - cross_axis, protected))
    if not candidates:
        gates.append(FailingMeasure(f"{feature.kind}_course", 1.0, None, 0.0))
        notes.append(f"No {feature.kind} course near {feature.where} clears the skeleton.")
        return []
    middle: int = len(candidates[0]) // 2
    candidates.sort(key=lambda candidate: dist(target, candidate[middle]))
    is_displaced: bool = dist(target, candidates[0][middle]) > shaping.CELL and feature.where != "anywhere"
    if is_displaced:
        notes.append(f"{feature.kind} could not fit {feature.where}; {NEAREST_COURSE_NOTE}")
    return candidates


def _plan_course(document: MapDocument, feature: Feature, skeleton: GcSkeleton, seed: int,
                 gates: list[FailingMeasure], notes: list[str]) -> list[list[float]] | None:
    return next(iter(_plan_courses(document, feature, skeleton, seed, gates, notes)), None)


def _generate_canyon_on_clear_course(
    context: AgentContext, courses: list[list[list[float]]], landform: str, seed: int,
    gates: list[FailingMeasure], notes: list[str],
) -> None:
    for index, points in enumerate(courses):
        if context.check_cancelled is not None:
            context.check_cancelled()
        try:
            result: ToolResult = registry.run_tool(
                context, "generate_canyon", {"points": points, "landform_class": landform, "seed": seed})
        except AgentToolError as error:
            if tools_canyon.HELD_GROUND_AGENT_TEXT in str(error) and index < len(courses) - 1:
                continue
            _record_tool_refusal("generate_canyon", error, gates, notes)
            return
        gates.extend(_read_tool_gates(result))
        if index:
            notes.append(f"The first canyon course met held ground; {NEAREST_COURSE_NOTE}")
        return


def build_relief(context: AgentContext, resolved: ResolvedBrief, skeleton: GcSkeleton, seed: int) -> LayerAttempt:
    row: Mapping[str, Any] = read_style_row(context, resolved)
    profiles: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(row)
    assert profiles is not None, f"Missing relief class for {resolved.style_map}"
    gates: list[FailingMeasure] = []
    notes: list[str] = []
    has_relief: bool = profiles.relief_class != layer_profiles.RELIEF_CLASS_NONE
    if has_relief:
        tool: str = ("shape_reference_tiers" if profiles.relief_class == layer_profiles.RELIEF_CLASS_TIER
                     else "shape_reference_relief")
        run_layer_tool(context, tool, {"reference_map": resolved.style_map, "seed": seed}, gates, notes)
    canyons: tuple[Feature, ...] = tuple(feature for feature in resolved.brief.features if feature.kind == "canyon")
    style_family: str | None = landmarks.family_for_planet(layer_profiles.pool_planet(row))
    for feature in canyons:
        courses: list[list[list[float]]] = _plan_courses(context.document, feature, skeleton, seed, gates, notes)
        landform: str = ("stepped_canyon" if profiles.relief_class == layer_profiles.RELIEF_CLASS_TIER else
                         "broad_desert_valley" if style_family == landmarks.FAMILY_ARID else "narrow_bedrock_gorge")
        _generate_canyon_on_clear_course(context, courses, landform, seed, gates, notes)
    return LayerAttempt(tuple(gates), bool(gates), tuple(notes))


def build_rim(context: AgentContext, resolved: ResolvedBrief, _skeleton: GcSkeleton, seed: int) -> LayerAttempt:
    row: Mapping[str, Any] = read_style_row(context, resolved)
    frame_type: census.FrameType = census.infer_frame_type(row.get("terrain") or {})
    gates: list[FailingMeasure] = []
    notes: list[str] = []
    if frame_type != "none":
        run_layer_tool(context, "frame_map", {"reference_map": resolved.style_map, "frame_type": frame_type,
                                              "seed": seed}, gates, notes)
    return LayerAttempt(tuple(gates), bool(gates), tuple(notes))


def _river_recipe(document: MapDocument, profiles: layer_profiles.LayerProfiles) -> dict[str, object]:
    water: WaterProfile | None = profiles.water
    named_slots: tuple[str, ...] = tuple(name.casefold() for name in document.layer_names)
    preferred_textures: tuple[str, ...] = water.shore_slots if water else ()
    if profiles.paint is not None:
        preferred_textures += (profiles.paint.base_slot,)
    texture_slot: int = next((named_slots.index(name.casefold()) for name in preferred_textures
                              if name.casefold() in named_slots), 0)
    arguments: dict[str, object] = {"recipe": "River", "texture_slot": texture_slot}
    if water is not None and water.channel_width_world is not None:
        _, minimum, maximum = paths.RANGES["width"]
        arguments["width"] = min(maximum, max(minimum, sum(water.channel_width_world) * MIDDLE_RATIO))
    return arguments


def build_water(context: AgentContext, resolved: ResolvedBrief, skeleton: GcSkeleton, seed: int) -> LayerAttempt:
    row: Mapping[str, Any] = read_style_row(context, resolved)
    profiles: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(row)
    assert profiles is not None, f"Missing water profile for {resolved.style_map}"
    gates: list[FailingMeasure] = []
    notes: list[str] = []
    lake_requested = False
    water_features: tuple[Feature, ...] = tuple(feature for feature in resolved.brief.features
                                                if feature.kind in ("river", "lake"))
    for feature in water_features:
        if feature.kind == "river":
            points: list[list[float]] | None = _plan_course(context.document, feature, skeleton, seed, gates, notes)
            if points is None:
                continue
            recipe: dict[str, object] = _river_recipe(context.document, profiles)
            run_layer_tool(context, "carve_path", {**recipe, "points": points, "seed": seed}, gates, notes)
        if feature.kind == "lake":
            lake_requested = True
            centre, _ = _feature_target(context.document, feature, skeleton, seed)
            result: ToolResult | None = run_layer_tool(
                context, "sink_ponds", {"reference_map": resolved.style_map, "seed": seed, "lake_at": list(centre)},
                gates, notes)
            if result is not None and result.data.get("pond_count"):
                notes.append(f"Lake learned from {result.data['profile_source']}.")
    if not lake_requested:
        run_layer_tool(context, "sink_ponds", {"reference_map": resolved.style_map, "seed": seed}, gates, notes)
    document: MapDocument = context.document
    if reference.read_water_level_world(document) is not None and not tools_water.has_recorded_water(document):
        document.set_field("terrain.water_render_mode", None, tools_water.WATER_OFF_RENDER_MODE)
    can_resample: bool = bool(water_features) or bool(profiles.water and profiles.water.pond_count_per_km2)
    has_seed_failure: bool = can_resample and any(gate.metric != REQUESTED_LAKE_COUNT_METRIC for gate in gates)
    return LayerAttempt(tuple(gates), has_seed_failure, tuple(notes))


def build_paint(context: AgentContext, resolved: ResolvedBrief, _skeleton: GcSkeleton, seed: int) -> LayerAttempt:
    gates: list[FailingMeasure] = []
    notes: list[str] = []
    run_layer_tool(context, "paint_from_reference", {"reference_map": resolved.style_map, "seed": seed}, gates, notes)
    return LayerAttempt(tuple(gates), False, tuple(notes))


def _scatter_reference_dressing(context: AgentContext, style_map: str, arguments: dict[str, object],
                                gates: list[FailingMeasure], notes: list[str]) -> None:
    try:
        result: ToolResult = registry.run_tool(context, "scatter_objects", {
            **arguments, "preset": tools_objects.REFERENCE_DRESSING_PRESET})
    except AgentToolError as error:
        if not isinstance(error.__cause__, scatter.AreaTooLarge):
            _record_tool_refusal("scatter_objects", error, gates, notes)
            return
        dressing: tools_objects.ReferenceDressing | None = tools_objects.learn_reference_dressing(context, style_map)
        rock_density: float = sum(prop.reference_per_hectare for prop in dressing.types
            if tools_objects.classify_dressing_category(prop.type_name) == "rocks") if dressing is not None else 0.0
        if not rock_density:
            _record_tool_refusal("scatter_objects", error, gates, notes)
            return
        notes.append(f"Reference dressing exceeded the scatter budget. Used {style_map}'s rock density instead.")
        run_layer_tool(context, "scatter_objects", {**arguments, "preset": "rock_outcrop",
            "density_per_hectare": rock_density}, gates, notes)
        return
    gates.extend(_read_tool_gates(result))


def build_dressing(context: AgentContext, resolved: ResolvedBrief, _skeleton: GcSkeleton, seed: int) -> LayerAttempt:
    row: Mapping[str, Any] = read_style_row(context, resolved)
    profiles: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(row)
    assert profiles is not None, f"Missing dressing profile for {resolved.style_map}"
    (left, bottom), (right, top) = read_playable_corners(context.document)
    scatter_arguments: dict[str, object] = {"polygon": [[left, bottom], [right, bottom], [right, top], [left, top]],
        "seed": seed, "reference_map": resolved.style_map, "min_spacing": DRESSING_MIN_SPACING_WORLD}
    marker_positions: list[list[float]] = [list(placed.position[:2]) for placed in context.document.objects
                                           if context.provider.type_name(placed).casefold() in _CAMPAIGN_MARKER_NAMES]
    if marker_positions:
        scatter_arguments["exclusion_zones"] = {
            "centres": marker_positions, "radius_world": DRESSING_MARKER_CLEARANCE_WORLD,
        }
    gates: list[FailingMeasure] = []
    notes: list[str] = []
    forest: ForestProfile | None = profiles.forest
    has_forest: bool = (forest is not None and forest.forest_share >= forest_ground.FOREST_MIN_SHARE_RATIO
                        and forest.trees_per_forest_hectare > 0)
    if not has_forest:
        notes.append(f"Skipped woodland because {resolved.style_map} has no forest to reproduce.")
    else:
        assert forest is not None
        closed: ToolResult | None = run_layer_tool(context, "close_forest_ground",
            {"reference_map": resolved.style_map, "seed": seed}, gates, notes)
        if closed is not None and closed.data.get("forest_hectares", 0):
            run_layer_tool(context, "scatter_objects", {
                **scatter_arguments, "preset": "forest_stand", "in_forest": True,
                "density_per_hectare": forest.trees_per_forest_hectare,
            }, gates, notes)
        elif closed is not None:
            notes.append(closed.summary)
    _scatter_reference_dressing(context, resolved.style_map, scatter_arguments, gates, notes)
    return LayerAttempt(tuple(gates), bool(gates), tuple(notes))


def build_look(context: AgentContext, resolved: ResolvedBrief, _skeleton: GcSkeleton, _seed: int) -> LayerAttempt:
    gates: list[FailingMeasure] = []
    notes: list[str] = []
    run_layer_tool(context, "copy_environment", {"reference_map": resolved.style_map}, gates, notes)
    run_layer_tool(context, "bake_lighting", {"on": True}, gates, notes)
    return LayerAttempt(tuple(gates), False, tuple(notes))


def build_gameplay_layer(context: AgentContext, resolved: ResolvedBrief, skeleton: GcSkeleton,
                         seed: int) -> LayerAttempt:
    # gc_gameplay and gc_routes import this module for LayerAttempt, so they are imported when their layer runs.
    from .gc_gameplay import build_gameplay
    return build_gameplay(context, resolved, skeleton, seed)


def build_routes_layer(context: AgentContext, resolved: ResolvedBrief, skeleton: GcSkeleton,
                       seed: int) -> LayerAttempt:
    from .gc_routes import build_routes
    return build_routes(context, resolved, skeleton, seed)


LAYER_BUILDERS: Mapping[str, LayerBuilder] = dict(zip(LAYER_NAMES, (
    build_frame_canvas, build_relief, build_rim, build_water, build_paint, build_gameplay_layer, build_routes_layer,
    build_dressing, build_look,
), strict=True))


def _read_census_failures(comparison: census.CensusComparison, layer: str) -> tuple[FailingMeasure, ...]:
    # The older review names rim metrics "frame". The GC frame layer only prepares the canvas.
    metric_layer: str = "frame" if layer == "rim" else layer
    failures: list[FailingMeasure] = []
    for departure in comparison["far_outside_iqr"]:
        metric: str = departure["metric"]
        if tools_review.classify_metric_layer(metric) != metric_layer:
            continue
        reading: census.MetricComparison = comparison["metrics"][metric]
        failures.append(FailingMeasure(metric, reading.get("judged_value", reading["value"]),
            reading.get("reference_minimum_allowed", reading.get("minimum_allowed", reading.get("p25"))),
            reading.get("reference_maximum_allowed", reading.get("maximum_allowed", reading.get("p75")))))
    return tuple(failures)


def run_layer(context: AgentContext, layer: str, resolved: ResolvedBrief, skeleton: GcSkeleton | None,
              pool: Sequence[Mapping[str, Any]]) -> LayerOutcome:
    """Run one layer in build order. The rim outcome is provisional until water reads its census gates."""
    document: MapDocument = context.document
    layer_seed: int = resolved.layer_seeds[layer]
    seeds: list[int] = []
    notes: list[str] = []
    before: int = registry.count_history_entries(document)
    style_row: Mapping[str, Any] | None = next((row for row in pool
        if row["map"].casefold() == resolved.style_map.casefold()), None)
    should_compare: bool = layer not in ("frame", "rim", "gameplay", "routes")
    compare_options: dict[str, object] = {}
    # A brief may borrow style from outside its comparison pool.
    if should_compare and style_row is not None:
        compare_options["reference_map"] = resolved.style_map
        if style_row.get("terrain") is not None:
            compare_options["frame_type"] = census.infer_frame_type(style_row["terrain"])
    build_context: AgentContext = replace(context, campaign_pool=pool) if layer == "water" else context
    build_attempt: Callable[[int], LayerAttempt]
    if skeleton is None:
        assert layer == "frame", f"{layer} requires a campaign skeleton"
        build_attempt = partial(build_frame_canvas, build_context, resolved, None)
    else:
        build_attempt = partial(LAYER_BUILDERS[layer], build_context, resolved, skeleton)
    is_relief: bool = layer == "relief"
    best_score: tuple[float, int] | None = None
    best_idx = 0
    calls_before_best = 0
    is_replay = False
    while True:
        if context.check_cancelled is not None:
            context.check_cancelled()
        index: int = best_idx if is_replay else len(seeds)
        seed: int = derive_seed(layer_seed, layer, index) if index else layer_seed
        if not is_replay:
            seeds.append(seed)
        calls_before_attempt: int = count_relief_calls(document) if is_relief else 0
        replay_scope: AbstractContextManager[None] = (
            replay_with_relief_call_count(document, calls_before_best) if is_replay else nullcontext()
        )
        style_token: Token[Mapping[str, Any] | None] = _STYLE_ROW.set(style_row)
        try:
            attempt: LayerAttempt
            with replay_scope:
                attempt = build_attempt(seed)
        except AgentToolError as error:
            attempt = LayerAttempt((FailingMeasure(f"{layer}_refused", 1.0, None, 0.0),), False, (str(error),))
        finally:
            _STYLE_ROW.reset(style_token)
        is_best: bool = False
        if is_relief:
            comparison: census.CensusComparison = cast(
                census.CensusComparison, tools_reference.compare_to_census(context, compare_options, pool=pool).data)
            census_failures: tuple[FailingMeasure, ...] = _read_census_failures(comparison, layer)
            census_metrics: set[str] = {failure.metric for failure in census_failures}
            miss: float = sum(
                departure["distance_outside_iqr_ratio"] for departure in comparison["far_outside_iqr"]
                if departure["metric"] in census_metrics
            )
            # Relief keeps the seed with the smallest summed census miss, then the fewest tool gates; an attempt
            # with no gates always wins.
            score: tuple[float, int] = (miss, len({gate.metric for gate in attempt.gates} - census_metrics))
            can_retry: bool = attempt.seed_dependent_failure or (not attempt.gates and bool(census_failures))
            attempt = LayerAttempt(tuple(dict.fromkeys(attempt.gates + census_failures)), can_retry, attempt.notes)
            if is_replay:
                break
            is_best = best_score is None or not attempt.gates or score < best_score
            if is_best:
                best_score = score
                best_idx = index
                calls_before_best = calls_before_attempt
        elif layer == "gameplay":
            # A shortfall from a rolled-back attempt doesn't describe the placed markers.
            notes[:] = attempt.notes
        else:
            notes.extend(attempt.notes)
        is_last: bool = not attempt.gates or not attempt.seed_dependent_failure or index == MAX_LAYER_RERUNS
        # A relief run that ends on a worse seed than an earlier one rolls back and replays the best seed below.
        if is_last and (not is_relief or is_best):
            break
        # Own-transaction tools can commit individually; roll back every entry made by this attempt.
        edits: int = registry.count_history_entries(document) - before
        if edits > len(document.history.labels):
            notes.append("The undo history cannot restore all edits from this attempt.")
            break
        if is_relief and edits:
            # The sidecar follows history, so readers must reload the masks after a relief rollback.
            tools_terrain.GENERATED_HEAP_CELLS.pop(document, None)
            tools_terrain.GENERATED_VALLEY_SKELETONS.pop(document, None)
        for _ in range(edits):
            document.undo()
        if is_relief:
            before = registry.count_history_entries(document)
            # The replay rebuilds the best seed under the rerun count it first ran with, then stops.
            is_replay = is_last
    if is_relief:
        notes[:0] = attempt.notes
    failing: tuple[FailingMeasure, ...] = attempt.gates
    rim_failing: tuple[FailingMeasure, ...] = ()
    # Gameplay and routes already compare their own placements and paths against their gates.
    if should_compare and not is_relief:
        comparison = cast(
            census.CensusComparison, tools_reference.compare_to_census(context, compare_options, pool=pool).data)
        failing = tuple(dict.fromkeys(failing + _read_census_failures(comparison, layer)))
        if layer == "water":
            rim_failing = _read_census_failures(comparison, "rim")
    return LayerOutcome(layer, "short_of_bar" if failing else "passed", len(seeds), tuple(seeds),
                        failing, tuple(dict.fromkeys(notes)), rim_failing)


def complete_rim_outcome(rim: LayerOutcome, rim_failures: tuple[FailingMeasure, ...]) -> LayerOutcome:
    failing: tuple[FailingMeasure, ...] = tuple(dict.fromkeys(rim.failing + rim_failures))
    return replace(rim, failing=failing, status="short_of_bar" if failing else "passed")

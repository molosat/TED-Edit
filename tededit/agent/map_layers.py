"""Build and judge terrain layers from a resolved GC brief and skeleton.
The caller owns document creation, marker placement, and saving.
Builders receive the style row through _STYLE_ROW because their signature is fixed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from math import dist
from typing import Any, Literal, cast

import numpy as np

from tededit import forest_ground, headless, landmarks, paths, scatter, shaping
from tededit.document import MapDocument
from tededit.forest_ground import ForestProfile
from tededit.gameplay import ENTRY_NAME, GC_MARKER_TYPES, REINFORCEMENT_CAP_TYPES
from tededit.sites import Point
from tededit.water_profile import WaterProfile

from . import census, layer_profiles, reference, registry, tools_objects, tools_reference, tools_review
from .base_build_pads import BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
from .gc_skeleton import GcSkeleton
from .map_brief import LAYER_NAMES, Feature, ResolvedBrief, derive_seed
from .registry import AgentContext, AgentToolError
from .results import ToolResult
from .tools_relief import MAX_RELIEF_RERUNS
from .tools_water import REQUESTED_LAKE_COUNT_METRIC

MIDDLE_RATIO = 0.5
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


def _find_clear_course(target: Point, spans: Point, cross_axis: int,
                       protected: tuple[tuple[Point, float], ...]) -> list[list[float]] | None:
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
    for centre_world in sorted(positions, key=lambda position: abs(position - aim_world)):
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
            return course.tolist()
    return None


def _plan_course(document: MapDocument, feature: Feature, skeleton: GcSkeleton, seed: int,
                 gates: list[FailingMeasure], notes: list[str]) -> list[list[float]] | None:
    target, cross_axis = _feature_target(document, feature, skeleton, seed)
    _, width_world, _, height_world = document.placement_bounds()
    spans: Point = (width_world, height_world)
    protected: tuple[tuple[Point, float], ...] = (
        (skeleton.base_site, max(skeleton.base_radius_world, COURSE_CLEARANCE_WORLD)),
        *((point, COURSE_CLEARANCE_WORLD) for point in (skeleton.entry, *skeleton.reinforcement_anchors)),
    )
    candidates: list[list[list[float]]] = [course for axis in (cross_axis, 1 - cross_axis)
        if (course := _find_clear_course(target, spans, axis, protected)) is not None]
    if not candidates:
        gates.append(FailingMeasure(f"{feature.kind}_course", 1.0, None, 0.0))
        notes.append(f"No {feature.kind} course near {feature.where} clears the skeleton.")
        return None
    middle: int = len(candidates[0]) // 2
    course: list[list[float]] = min(candidates, key=lambda candidate: dist(target, candidate[middle]))
    is_displaced: bool = dist(target, course[middle]) > shaping.CELL and feature.where != "anywhere"
    if is_displaced:
        notes.append(f"{feature.kind} could not fit {feature.where}; {NEAREST_COURSE_NOTE}")
    return course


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
        points: list[list[float]] | None = _plan_course(context.document, feature, skeleton, seed, gates, notes)
        if points is None:
            continue
        landform: str = ("stepped_canyon" if profiles.relief_class == layer_profiles.RELIEF_CLASS_TIER else
                         "broad_desert_valley" if style_family == landmarks.FAMILY_ARID else "narrow_bedrock_gorge")
        run_layer_tool(context, "generate_canyon", {"points": points, "landform_class": landform, "seed": seed},
                        gates, notes)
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
            run_layer_tool(context, "sink_ponds", {"reference_map": resolved.style_map, "seed": seed,
                                                  "lake_at": list(centre)}, gates, notes)
    if not lake_requested:
        run_layer_tool(context, "sink_ponds", {"reference_map": resolved.style_map, "seed": seed}, gates, notes)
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
    build: LayerBuilder = LAYER_BUILDERS[layer]
    document: MapDocument = context.document
    layer_seed: int = resolved.layer_seeds[layer]
    seeds: list[int] = []
    notes: list[str] = []
    before: int = registry.count_history_entries(document)
    style_row: Mapping[str, Any] | None = next((row for row in pool
        if row["map"].casefold() == resolved.style_map.casefold()), None)
    build_context: AgentContext = replace(context, campaign_pool=pool) if layer == "water" else context
    for index in range(1 + MAX_LAYER_RERUNS):
        if context.check_cancelled is not None:
            context.check_cancelled()
        seed: int = derive_seed(layer_seed, layer, index) if index else layer_seed
        seeds.append(seed)
        style_token: Token[Mapping[str, Any] | None] = _STYLE_ROW.set(style_row)
        try:
            attempt: LayerAttempt
            if skeleton is None:
                assert layer == "frame", f"{layer} requires a campaign skeleton"
                attempt = build_frame_canvas(build_context, resolved, None, seed)
            else:
                attempt = build(build_context, resolved, skeleton, seed)
        except AgentToolError as error:
            attempt = LayerAttempt((FailingMeasure(f"{layer}_refused", 1.0, None, 0.0),), False, (str(error),))
        finally:
            _STYLE_ROW.reset(style_token)
        if layer == "gameplay":
            # A shortfall from a rolled-back attempt doesn't describe the placed markers.
            notes[:] = attempt.notes
        else:
            notes.extend(attempt.notes)
        if not attempt.gates or not attempt.seed_dependent_failure or index == MAX_LAYER_RERUNS:
            break
        # Own-transaction tools can commit individually; roll back every entry made by this attempt.
        edits: int = registry.count_history_entries(document) - before
        if edits > len(document.history.labels):
            notes.append("The undo history cannot restore all edits from this attempt.")
            break
        for _ in range(edits):
            document.undo()
    failing: tuple[FailingMeasure, ...] = attempt.gates
    rim_failing: tuple[FailingMeasure, ...] = ()
    # Gameplay and routes already compare their own placements and paths against their gates.
    if layer not in ("frame", "rim", "gameplay", "routes"):
        compare_options: dict[str, object] = {}
        # A brief may borrow style from outside its comparison pool.
        if style_row is not None:
            compare_options["reference_map"] = resolved.style_map
            if style_row.get("terrain") is not None:
                compare_options["frame_type"] = census.infer_frame_type(style_row["terrain"])
        comparison: census.CensusComparison = cast(
            census.CensusComparison, tools_reference.compare_to_census(context, compare_options, pool=pool).data)
        failing = tuple(dict.fromkeys(failing + _read_census_failures(comparison, layer)))
        if layer == "water":
            rim_failing = _read_census_failures(comparison, "rim")
    return LayerOutcome(layer, "short_of_bar" if failing else "passed", len(seeds), tuple(seeds),
                        failing, tuple(dict.fromkeys(notes)), rim_failing)


def complete_rim_outcome(rim: LayerOutcome, rim_failures: tuple[FailingMeasure, ...]) -> LayerOutcome:
    failing: tuple[FailingMeasure, ...] = tuple(dict.fromkeys(rim.failing + rim_failures))
    return replace(rim, failing=failing, status="short_of_bar" if failing else "passed")

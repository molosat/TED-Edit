# Plan and carve campaign routes from the gameplay markers on the document.
"""Keep route centre lines out of the defender yard and clear of placed slots. It neither places markers (gc_gameplay
does) nor registers itself as a layer (map_layers does)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
import math
import random

import numpy as np

from tededit import balance, fields, paint_rules, paths, shaping
from tededit.agent.authoring import paint_profile, relief_raster, sites
from tededit.document import MapDocument
from tededit.gameplay import GC_MARKER_TYPES, REINFORCEMENT_CAP_TYPES
from tededit.agent.authoring.sites import FULL_TURN_DEGREES, Point, bearing_degrees, point_at

from . import (census, layer_profiles, map_layers, reference, regularity, river_crossings, tools_paint_reference,
               tools_terrain)
from .base_build_pads import BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
from .gc_gameplay import REINFORCEMENT_KIND, GcPlacement
from .gc_skeleton import GcSkeleton
from .map_brief import ResolvedBrief
from .registry import AgentContext, AgentToolError
from .results import ToolResult

TRAIL_ROAD_RECIPE = "Dirt road"
_SLOT_KINDS = frozenset(("base_shield", "power_generator", "in_base_special", "out_base_special",
                         "turbolaser", "garrison", "build_pad"))
# More points give tighter detours but cost more segment checks.
_DETOUR_POINT_COUNT = 16
_PERIMETER_STEP_DEGREES = 5
_HALF_RATIO = 0.5
_CLEARANCE_TOLERANCE_WORLD = 1e-8
# Pads whose clearance rings touch (two clearances apart) share one approach.
_CLUSTER_SPACING_CLEARANCE_RATIO = 2.0


@dataclass(frozen=True)
class _Exclusion:
    centre: Point
    radius_world: float


@dataclass(frozen=True)
class _TrailQuota:
    slot: int
    playable_share_ratio: float


def _project_progress(start: Point, end: Point, position: Point) -> float:
    along_x, along_y = end[0] - start[0], end[1] - start[1]
    length_squared_world: float = along_x**2 + along_y**2
    if length_squared_world == 0:
        return 0.
    return ((position[0] - start[0]) * along_x + (position[1] - start[1]) * along_y) / length_squared_world


def _project_to_segment(start: Point, end: Point, position: Point) -> Point:
    progress: float = min(1., max(0., _project_progress(start, end, position)))
    return (start[0] + progress * (end[0] - start[0]), start[1] + progress * (end[1] - start[1]))


def _segment_clears_slots(start: Point, end: Point, exclusions: Sequence[_Exclusion]) -> bool:
    return all(math.dist(disk.centre, _project_to_segment(start, end, disk.centre))
               >= disk.radius_world - _CLEARANCE_TOLERANCE_WORLD for disk in exclusions)


def _perimeter_point(
    centre: Point, toward: Point, radius_world: float, exclusions: tuple[_Exclusion, ...],
) -> Point:
    distance_world: float = math.dist(centre, toward)
    ratio: float = radius_world / distance_world
    facing: Point = (centre[0] + (toward[0] - centre[0]) * ratio, centre[1] + (toward[1] - centre[1]) * ratio)
    if _segment_clears_slots(facing, facing, exclusions):
        return facing
    bearing_deg: float = bearing_degrees(centre, toward)
    half_turn_deg: int = int(FULL_TURN_DEGREES * _HALF_RATIO)
    for offset_deg in range(_PERIMETER_STEP_DEGREES, half_turn_deg + 1, _PERIMETER_STEP_DEGREES):
        for candidate_deg in (bearing_deg - offset_deg, bearing_deg + offset_deg):
            point: Point = point_at(centre, candidate_deg, radius_world)
            if _segment_clears_slots(point, point, exclusions):
                return point
    raise AgentToolError(f"GC base at {centre} has no perimeter point clear of slots")


def _route_exclusions(
    skeleton: GcSkeleton, placements: Sequence[GcPlacement], clearance_world: float,
) -> tuple[_Exclusion, ...]:
    return (_Exclusion(skeleton.base_site, skeleton.base_radius_world), *(
        _Exclusion(marker.position, clearance_world) for marker in placements if marker.kind in _SLOT_KINDS
    ))


def _walk_around_slots(
    start: Point, end: Point, exclusions: tuple[_Exclusion, ...], bounds: tuple[Point, Point] | None,
) -> tuple[Point, ...]:
    if _segment_clears_slots(start, end, exclusions):
        return (start,) if start == end else (start, end)
    if any(not _segment_clears_slots(point, point, exclusions) for point in (start, end)):
        raise AgentToolError(f"GC route from {start} to {end} has a waypoint inside the base or slot clearance")
    angle_deg: float = FULL_TURN_DEGREES / _DETOUR_POINT_COUNT
    # Circumscribe each disk so a straight chord between neighbouring detour points stays outside.
    radius_scale: float = 1 / math.cos(math.radians(angle_deg * _HALF_RATIO))
    candidates: set[Point] = {end}
    (left, bottom), (right, top) = bounds if bounds is not None else ((-math.inf, -math.inf), (math.inf, math.inf))
    for disk in exclusions:
        for index in range(_DETOUR_POINT_COUNT):
            point: Point = point_at(disk.centre, index * angle_deg, disk.radius_world * radius_scale)
            is_inside_bounds: bool = left <= point[0] <= right and bottom <= point[1] <= top
            if is_inside_bounds and _segment_clears_slots(point, point, exclusions):
                candidates.add(point)
    remaining: list[Point] = sorted(candidates - {start})
    queue: list[tuple[float, float, tuple[Point, ...]]] = [(math.dist(start, end), 0., (start,))]
    shortest: dict[Point, float] = {start: 0.}
    while queue:
        _, distance_world, route = heappop(queue)
        current: Point = route[-1]
        if current == end:
            return route
        if distance_world != shortest[current]:
            continue
        for point in remaining:
            next_distance_world: float = distance_world + math.dist(current, point)
            if next_distance_world >= shortest.get(point, math.inf):
                continue
            if _segment_clears_slots(current, point, exclusions):
                shortest[point] = next_distance_world
                heappush(queue, (next_distance_world + math.dist(point, end), next_distance_world, (*route, point)))
    raise AgentToolError(f"GC route from {start} to {end} cannot clear the base and slots")


def _nearest_route_point(route: tuple[Point, ...], target: Point) -> Point:
    return min((_project_to_segment(start, end, target) for start, end in zip(route, route[1:])),
               key=lambda point: math.dist(point, target), default=route[0])


def _group_pads(pads: Sequence[Point], clearance_world: float) -> list[list[Point]]:
    # Chains of neighbouring pads form one cluster.
    cluster_spacing_world: float = clearance_world * _CLUSTER_SPACING_CLEARANCE_RATIO
    remaining: list[Point] = sorted(pads)
    groups: list[list[Point]] = []
    while remaining:
        group: list[Point] = [remaining.pop(0)]
        for member in group:
            adjacent: list[Point] = [pad for pad in remaining if math.dist(member, pad) <= cluster_spacing_world]
            group.extend(adjacent)
            remaining = [pad for pad in remaining if pad not in adjacent]
        groups.append(group)
    return groups


def _plan_pad_spur(
    trunk: tuple[Point, ...], cluster: Sequence[Point], exclusions: tuple[_Exclusion, ...], clearance_world: float,
    bounds: tuple[Point, Point] | None,
) -> tuple[Point, ...]:
    choices: list[tuple[float, Point, Point]] = []
    for pad in cluster:
        nearest: Point = _nearest_route_point(trunk, pad)
        angle_deg: float = bearing_degrees(pad, nearest)
        for index in range(_DETOUR_POINT_COUNT):
            end: Point = point_at(pad, angle_deg + index * FULL_TURN_DEGREES / _DETOUR_POINT_COUNT, clearance_world)
            if _segment_clears_slots(end, end, exclusions):
                junction: Point = _nearest_route_point(trunk, end)
                choices.append((math.dist(junction, end), junction, end))
    if not choices:
        raise AgentToolError(f"GC build-pad cluster at {cluster[0]} has no approach outside slot clearance")
    _, junction, end = min(choices)
    return _walk_around_slots(junction, end, exclusions, bounds)


def plan_gc_routes(
    skeleton: GcSkeleton, placements: Sequence[GcPlacement], clearance_world: float,
    *, bounds: tuple[Point, Point] | None = None,
) -> tuple[tuple[Point, ...], ...]:
    exclusions: tuple[_Exclusion, ...] = _route_exclusions(skeleton, placements, clearance_world)
    # A marker inside the defender yard is reached through the yard itself, so it gets no road of its own; routing to
    # it would have to cross the yard exclusion and refuse the whole layer.
    outside_yard: list[GcPlacement] = [marker for marker in placements
                                       if math.dist(marker.position, skeleton.base_site) > skeleton.base_radius_world]
    chain: list[Point] = [marker.position for marker in outside_yard if marker.kind == REINFORCEMENT_KIND]
    chain.sort(key=lambda point: (_project_progress(skeleton.entry, skeleton.base_site, point), point))
    approach: Point = chain[-1] if chain else skeleton.entry
    perimeter: Point = _perimeter_point(skeleton.base_site, approach, skeleton.base_radius_world, exclusions)
    waypoints: tuple[Point, ...] = (skeleton.entry, *chain, perimeter)
    trunk: tuple[Point, ...] = (skeleton.entry,) + tuple(
        point for start, end in zip(waypoints, waypoints[1:])
        for point in _walk_around_slots(start, end, exclusions, bounds)[1:]
    )
    bunkers: list[Point] = sorted(marker.position for marker in outside_yard if marker.kind == "bunker")
    bunker_spurs: tuple[tuple[Point, ...], ...] = tuple(
        _walk_around_slots(_nearest_route_point(trunk, bunker), bunker, exclusions, bounds) for bunker in bunkers
    )
    pads: list[Point] = [marker.position for marker in outside_yard if marker.kind == "build_pad"]
    pad_spurs: tuple[tuple[Point, ...], ...] = tuple(
        _plan_pad_spur(trunk, cluster, exclusions, clearance_world, bounds)
        for cluster in _group_pads(pads, clearance_world)
    )
    return (trunk, *bunker_spurs, *pad_spurs)


def _read_placements(context: AgentContext) -> tuple[GcPlacement, ...]:
    kinds: dict[str, str] = {name.casefold(): kind for kind, name in GC_MARKER_TYPES.items()}
    kinds.update((name.casefold(), REINFORCEMENT_KIND) for name in REINFORCEMENT_CAP_TYPES)
    placements: list[GcPlacement] = []
    for placed in context.document.objects:
        type_name: str = context.provider.type_name(placed)
        kind: str | None = kinds.get(type_name.casefold())
        if kind is not None:
            x_world, y_world, _ = placed.position
            placements.append(GcPlacement(kind, type_name, (x_world, y_world), placed.rotation[-1]))
    return tuple(placements)


def _read_trail_slot(context: AgentContext, resolved: ResolvedBrief) -> int:
    profiles: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(
        map_layers.read_style_row(context, resolved),
    )
    paint: layer_profiles.PaintProfile | None = profiles.paint if profiles is not None else None
    loaded: dict[str, int] = paint_rules.slot_names(context.document.layer_names or ())
    if paint is not None:
        for texture in (paint.trail_slot, paint.plate_slot):
            if texture and texture.casefold() in loaded:
                return loaded[texture.casefold()]
        # Styles without a trail or plate can still paint roads with a secondary dirt or sand texture.
        for texture, _ in paint.slot_shares[1:]:
            if reference.is_trail_texture(texture) and texture.casefold() in loaded:
                return loaded[texture.casefold()]
    raise AgentToolError(f"No trail, plate or secondary road texture for {resolved.style_map} is loaded")


def _read_trail_quotas(
    context: AgentContext, resolved: ResolvedBrief,
) -> tuple[list[_TrailQuota], list[str]]:
    profiles: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(
        map_layers.read_style_row(context, resolved),
    )
    if profiles is None or profiles.paint is None:
        return [], []
    paint: paint_profile.PaintProfile = profiles.paint
    carriers: dict[str, str] = dict(paint.slot_carriers)
    loaded: dict[str, int] = paint_rules.slot_names(context.document.layer_names or ())
    quotas: list[_TrailQuota] = []
    notes: list[str] = []
    for texture, share_ratio in sorted(paint.slot_shares, key=lambda item: -item[1]):
        if carriers.get(texture) != paint_profile.CARRIER_TRAIL:
            continue
        slot: int | None = loaded.get(texture.casefold())
        if slot is None:
            notes.append(f"Skipped trail carrier {texture} because its texture is not loaded")
        elif fields.read_value(context.document, tools_paint_reference.LOCK_FIELD, {"slot": slot}):
            notes.append(f"Skipped trail carrier {texture} because its texture slot is locked")
        else:
            quotas.append(_TrailQuota(slot, share_ratio))
    return quotas, notes


def _rank_trail_vertices(eligible: np.ndarray, routes: Sequence[tuple[Point, ...]]) -> np.ndarray:
    """Rank flat vertex indices by distance to the same spline the carver uses."""
    indices: np.ndarray = np.flatnonzero(eligible)
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.unravel_index(indices, eligible.shape)
    x_world: np.ndarray = columns * shaping.CELL
    y_world: np.ndarray = rows * shaping.CELL
    nearest_squared_world: np.ndarray = np.full(indices.size, np.inf)
    for route in routes:
        curve: np.ndarray
        curve, _ = paths.curve_of(route)
        for (start_x, start_y), (end_x, end_y) in zip(curve, curve[1:]):
            along_x, along_y = end_x - start_x, end_y - start_y
            span_squared_world: float = along_x**2 + along_y**2
            if span_squared_world == 0:
                continue
            offset_x: np.ndarray = x_world - start_x
            offset_y: np.ndarray = y_world - start_y
            progress: np.ndarray = np.clip(
                (offset_x * along_x + offset_y * along_y) / span_squared_world, 0, 1,
            )
            squared_world: np.ndarray = (offset_x - progress * along_x)**2 + (offset_y - progress * along_y)**2
            np.minimum(nearest_squared_world, squared_world, out=nearest_squared_world)
    return indices[np.argsort(nearest_squared_world, kind="stable")]


def _paint_trail_carriers(
    document: MapDocument, routes: Sequence[tuple[Point, ...]], quotas: Sequence[_TrailQuota],
) -> None:
    if not routes or not quotas:
        return
    playable: np.ndarray = paint_profile.exclude_terrain_holes(document, reference.build_playable_mask(document))
    protected: np.ndarray = (tools_paint_reference.build_paint_hold(document) | census.rasterize_recorded_decks(document)
                             | river_crossings.rasterize_water(document))
    names: tuple[str, ...] = tuple(document.layer_names or ())
    canonical: np.ndarray = sites.canonical_texture_layers(document.layers, names)
    # Existing carrier paint counts toward its quota and stays in place as the other carriers claim their bands.
    existing: np.ndarray = np.isin(canonical, [quota.slot for quota in quotas])
    ranked: np.ndarray = _rank_trail_vertices(playable & ~protected & ~existing, routes)
    playable_count: int = int(np.count_nonzero(playable))
    counts: np.ndarray = np.bincount(canonical[playable], minlength=len(names))
    layers: np.ndarray = document.layers.copy()
    remaining: np.ndarray = ranked
    for quota in quotas:
        wanted: int = max(0, int(quota.playable_share_ratio * playable_count) - int(counts[quota.slot]))
        layers.flat[remaining[:wanted]] = quota.slot
        remaining = remaining[wanted:]
    if remaining.size == ranked.size:
        return
    with document.agent_step("Agent: Paint GC trail carriers"):
        document._apply_plane("layers", slice(0, document.height), slice(0, document.width), layers,
                              label="Paint GC trail carriers")


def _pin_spur_junctions(trunk: tuple[Point, ...], spurs: Sequence[tuple[Point, ...]]) -> tuple[Point, ...]:
    pinned: list[Point] = [trunk[0]]
    for start, end in zip(trunk, trunk[1:]):
        junctions: set[Point] = {end}
        for spur in spurs:
            junction: Point = spur[0]
            if junction != start and math.dist(
                junction, _project_to_segment(start, end, junction),
            ) <= _CLEARANCE_TOLERANCE_WORLD:
                junctions.add(junction)
        pinned.extend(sorted(junctions, key=lambda point: (math.dist(start, point), point)))
    return tuple(pinned)


def _bend_route(
    route: tuple[Point, ...], exclusions: tuple[_Exclusion, ...],
    bounds: tuple[Point, Point], generator: random.Random,
) -> tuple[Point, ...]:
    road: paths.Recipe = paths.PRESETS[TRAIL_ROAD_RECIPE]
    (left, bottom), (right, top) = bounds
    bent: list[Point] = [route[0]]
    for start, end in zip(route, route[1:]):
        length_world: float = math.dist(start, end)
        # Short links turn into sharp corners if bowed by a road width. Leave their pins in place.
        if length_world <= road.width:
            bent.append(end)
            continue
        bend_world: float = max(road.width * tools_terrain.MIN_WARNING_PATH_DEVIATION_WIDTH_RATIO,
                                length_world * tools_terrain.MAX_WARNING_PATH_DEVIATION_LENGTH_RATIO)
        middle: Point = (start[0] + (end[0] - start[0]) * _HALF_RATIO, start[1] + (end[1] - start[1]) * _HALF_RATIO)
        normal: Point = (-(end[1] - start[1]) / length_world, (end[0] - start[0]) / length_world)
        side: int = generator.choice((-1, 1))
        for direction in (side, -side):
            bend: Point = (middle[0] + direction * normal[0] * bend_world,
                           middle[1] + direction * normal[1] * bend_world)
            is_inside_bounds: bool = left <= bend[0] <= right and bottom <= bend[1] <= top
            if is_inside_bounds and _segment_clears_slots(start, bend, exclusions) and _segment_clears_slots(
                    bend, end, exclusions):
                bent.append(bend)
                break
        bent.append(end)
    return tuple(bent)


def _count_unreachable_ends(document: MapDocument, entry: Point, ends: Sequence[Point]) -> int:
    crossable: np.ndarray = (reference.find_crossable_mask(document, balance.DEFAULT_CLASS)
                             & reference.build_playable_mask(document))
    source: tuple[int, int] | None = balance.attach(crossable, *entry)
    if source is None:
        return len(ends)
    labels, _ = relief_raster.label_components(crossable)
    source_column, source_row = source
    component: int = int(labels[source_row, source_column])
    reachable: int = 0
    # Use the same nearest-crossable-cell attachment for the entry and each destination.
    for end in ends:
        cell: tuple[int, int] | None = balance.attach(crossable, *end)
        if cell is not None and labels[cell[1], cell[0]] == component:
            reachable += 1
    return len(ends) - reachable


def _count_straight_routes(context: AgentContext, routes: Sequence[tuple[Point, ...]]) -> int:
    document: MapDocument = context.document
    road: paths.Recipe = paths.PRESETS[TRAIL_ROAD_RECIPE]
    findings: list[regularity.Finding] = regularity.find_regular_shapes(
        document, check_cancelled=context.check_cancelled,
    )["findings"]
    # Match the traced edges and bands to the new roads so a remote straight edge cannot fail this layer.
    straight_edges: list[tuple[Point, Point, Point]] = []
    for finding in findings:
        is_straight_road: bool = (finding["kind"] in ("straight_edge", "straight_band")
                                  and finding["layer"] == "textures")
        if is_straight_road:
            start_x, start_y = finding["location"]["start_world_units"]
            end_x, end_y = finding["location"]["end_world_units"]
            middle: Point = ((start_x + end_x) * _HALF_RATIO, (start_y + end_y) * _HALF_RATIO)
            straight_edges.append(((start_x, start_y), middle, (end_x, end_y)))
    return sum(
        bool(tools_terrain.path_shape_warnings(document, np.asarray(route), road.width))
        or any(all(math.dist(point, _nearest_route_point(route, point)) <= road.width for point in edge)
               for edge in straight_edges)
        for route in routes if len(route) > 1
    )


def build_routes(
    context: AgentContext, resolved: ResolvedBrief, skeleton: GcSkeleton, seed: int,
) -> map_layers.LayerAttempt:
    placements: tuple[GcPlacement, ...] = _read_placements(context)
    clearance_world: float = BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
    bounds: tuple[Point, Point] = map_layers.read_playable_corners(context.document)
    try:
        trunk, *spurs = plan_gc_routes(skeleton, placements, clearance_world, bounds=bounds)
        trail_slot: int = _read_trail_slot(context, resolved)
    except AgentToolError as error:
        refused: map_layers.FailingMeasure = map_layers.FailingMeasure("routes_refused", 1., None, 0.)
        return map_layers.LayerAttempt((refused,), False, (str(error),))
    exclusions: tuple[_Exclusion, ...] = _route_exclusions(skeleton, placements, clearance_world)
    generator: random.Random = random.Random(seed)
    routes: list[tuple[Point, ...]] = []
    gates: list[map_layers.FailingMeasure] = []
    notes: list[str] = []
    road_width_world: float = paths.PRESETS[TRAIL_ROAD_RECIPE].width
    for route in (_pin_spur_junctions(trunk, spurs), *spurs):
        route_length_world: float = sum(math.dist(start, end) for start, end in zip(route, route[1:]))
        # A destination within a road width of its junction already stands on the road; the carver refuses a
        # route that short as off the map.
        if route_length_world < road_width_world:
            continue
        bent: tuple[Point, ...] = _bend_route(route, exclusions, bounds, generator)
        # The carver's unconstrained meander can move reinforcement pins and spur junctions.
        result: ToolResult | None = map_layers.run_layer_tool(context, "carve_path", {
            "points": [list(point) for point in bent], "recipe": TRAIL_ROAD_RECIPE,
            "texture_slot": trail_slot, "seed": seed, "meander": 0.,
        }, gates, notes)
        if result is not None:
            routes.append(bent)
    route_ends: list[Point] = [trunk[-1], *(spur[-1] for spur in spurs)]
    unreachable: int = _count_unreachable_ends(context.document, skeleton.entry, route_ends)
    straight: int = _count_straight_routes(context, routes)
    if unreachable:
        gates.append(map_layers.FailingMeasure("unreachable_route_ends", unreachable, None, 0.))
    if straight:
        gates.append(map_layers.FailingMeasure("ruler_straight_routes", straight, None, 0.))
    quotas: list[_TrailQuota]
    carrier_notes: list[str]
    quotas, carrier_notes = _read_trail_quotas(context, resolved)
    notes.extend(carrier_notes)
    _paint_trail_carriers(context.document, routes, quotas)
    return map_layers.LayerAttempt(tuple(gates), bool(gates), tuple(notes))

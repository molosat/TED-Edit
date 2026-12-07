# Plan and place the GC gameplay markers that follow the campaign skeleton.
"""Draw arrangements from campaign measurements and judge the snapped placements."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, cast

import numpy as np

from tededit import balance, shaping, slope_rule
from tededit.agent.authoring import landmarks, relief_raster
from tededit.document import MapDocument
from tededit.gameplay import GC_MARKER_TYPES
from tededit.lint import CAMPAIGN_REACHABILITY_KINDS
from tededit.agent.authoring.sites import FULL_TURN_DEGREES, Point, bearing_degrees, point_at
from tededit.templates import TemplateChoice

from . import layer_profiles, map_layers
from .base_build_pads import (
    BUILD_PAD_STRUCTURE_CLEARANCE_WORLD, MAX_BUILD_PAD_SLOPE_DEGREES, PadGround, find_standing_spot,
)
from .census import CensusRow
from .gc_layout import BETWEEN_SIDES_KINDS, GcArrangementProfile, GcKindPlacement, measure_gc_arrangement
from .gc_skeleton import CAMPAIGN_MARKER_OWNER, GcSkeleton
from .map_brief import ResolvedBrief
from .registry import AgentContext
from .tools_objects import resolve_type

if TYPE_CHECKING:
    from .map_layers import FailingMeasure, LayerAttempt

_MARKER_MIN_SPACING_WORLD = BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
# Keep the snap local to each sampled target, even when the wider yard has open ground.
_MARKER_SEARCH_RADIUS_WORLD = 120.0
# Try the smallest lateral shifts first so the chain keeps as much of its layout as possible.
_LATERAL_FALLBACK_RATIOS: tuple[float, ...] = (0.75, 0.5, 0.25, 0.0)
_RATIO_ROUNDING_TOLERANCE = 1e-9
_HALF_TURN_DEGREES = 180.0
_QUARTER_TURN_DEGREES = 90.0
_PAIR_SAMPLE_COUNT = 2
REINFORCEMENT_KIND = "reinforcement_point"
_BASE_KINDS = ("base_shield", "power_generator", "in_base_special", "turbolaser", "out_base_special", "garrison",
               "defender_position")
_STRUCTURE_KINDS = frozenset(("base_shield", "power_generator", "in_base_special", "turbolaser", "out_base_special"))
_BRIEF_KEYS = {
    "in_base_special": "building_slots",
    "garrison": "garrisons",
    "defender_position": "defender_positions",
    "bunker": "bunkers",
    "build_pad": "build_pads",
    REINFORCEMENT_KIND: "reinforcement_points",
}
# The skeleton places the base's Defending Forces Position before relief, so rim, water and paint can find the base;
# it counts as the first of the requested defender positions, and every campaign map keeps at least that one.
_PLACED_BY_SKELETON: Mapping[str, int] = {"defender_position": 1}


@dataclass(frozen=True)
class GcPlacement:
    kind: str
    type_name: str
    position: Point
    heading_deg: float | None


@dataclass(frozen=True)
class _GameplayPlan:
    placements: tuple[GcPlacement, ...]
    notes: tuple[str, ...]
    requested_counts: Mapping[str, int]


@dataclass(frozen=True)
class _PlacementGeometry:
    skeleton: GcSkeleton
    short_side_world: float

    def project_progress(self, position: Point) -> float:
        entry_x, entry_y = self.skeleton.entry
        base_x, base_y = self.skeleton.base_site
        along_x, along_y = base_x - entry_x, base_y - entry_y
        return ((position[0] - entry_x) * along_x + (position[1] - entry_y) * along_y) / (along_x**2 + along_y**2)


def plan_gc_gameplay(
    document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile, gameplay: Mapping[str, int], seed: int,
) -> tuple[tuple[GcPlacement, ...], tuple[str, ...]]:
    plan: _GameplayPlan = _plan_gameplay(document, _read_geometry(document, skeleton), profile, gameplay, seed)
    return plan.placements, plan.notes


def _read_geometry(document: MapDocument, skeleton: GcSkeleton) -> _PlacementGeometry:
    (left, bottom), (right, top) = map_layers.read_playable_corners(document)
    return _PlacementGeometry(skeleton, min(right - left, top - bottom))


def _plan_gameplay(
    document: MapDocument, geometry: _PlacementGeometry, profile: GcArrangementProfile,
    gameplay: Mapping[str, int], seed: int,
) -> _GameplayPlan:
    generator: np.random.Generator = np.random.default_rng(seed)
    ground: PadGround = PadGround.for_points(document, ())
    entry_ground: PadGround = _restrict_to_entry_ground(document, ground, geometry.skeleton.entry)
    placements: list[GcPlacement] = []
    notes: list[str] = []
    requested_counts: dict[str, int] = {}
    taken: list[Point] = [geometry.skeleton.entry, geometry.skeleton.base_site]
    for kind in (*_BASE_KINDS, REINFORCEMENT_KIND, *BETWEEN_SIDES_KINDS):
        measured: GcKindPlacement | None = profile.kinds.get(kind)
        brief_key: str = _BRIEF_KEYS.get(kind, kind)
        if brief_key in gameplay:
            count: int = gameplay[brief_key]
        elif kind == REINFORCEMENT_KIND:
            count = len(geometry.skeleton.reinforcement_anchors)
        else:
            count = int(generator.choice(measured.counts)) if measured is not None and measured.counts else 0
        to_place: int = max(count - _PLACED_BY_SKELETON.get(kind, 0), 0)
        if to_place == 0:
            continue
        label: str = kind.replace("_", " ")
        unplaceable_reason: str | None = _find_unplaceable_reason(kind, measured, geometry)
        if unplaceable_reason is not None:
            # No rerun can place this kind, so it is noted and left out of the seed-dependent gates.
            notes.append(f"placed 0 of {to_place} {label}: {unplaceable_reason} for the rest")
            continue
        requested_counts[kind] = count
        if kind == REINFORCEMENT_KIND:
            placed, reason = _plan_reinforcements(entry_ground, geometry, profile.cap_order, to_place, taken)
        else:
            # The kinds check_map's C14 needs reachable from the entry (with reinforcement points) snap to that ground.
            kind_ground: PadGround = entry_ground if kind in CAMPAIGN_REACHABILITY_KINDS else ground
            placed, reason = _plan_kind(kind, cast(GcKindPlacement, measured), to_place, generator, kind_ground,
                                        geometry, taken)
        placements.extend(placed)
        if len(placed) < to_place:
            notes.append(f"placed {len(placed)} of {to_place} {label}: {reason} for the rest")
    return _GameplayPlan(tuple(placements), tuple(notes), requested_counts)


def _find_unplaceable_reason(kind: str, measured: GcKindPlacement | None, geometry: _PlacementGeometry) -> str | None:
    if kind == REINFORCEMENT_KIND:
        return None
    is_between_sides: bool = kind in BETWEEN_SIDES_KINDS
    if measured is None or not (measured.progress_ratios if is_between_sides else measured.radius_ratios):
        return "no measured positions"
    if not is_between_sides and geometry.skeleton.base_radius_world == 0:
        return "no base radius to scale measured positions"
    return None


def _plan_kind(
    kind: str, measured: GcKindPlacement, count: int, generator: np.random.Generator,
    ground: PadGround, geometry: _PlacementGeometry, taken: list[Point],
) -> tuple[list[GcPlacement], str]:
    is_between_sides: bool = kind in BETWEEN_SIDES_KINDS
    placements: list[GcPlacement] = []
    for _ in range(count):
        target: Point = _draw_target(geometry, measured, generator, is_between_sides)
        position: Point | None = _claim_marker_spot(ground, target, taken)
        if position is None:
            continue
        heading_deg: float | None = None
        if kind == "turbolaser":
            heading_deg = bearing_degrees(position, geometry.skeleton.entry)
        elif kind in _STRUCTURE_KINDS:
            heading_deg = bearing_degrees(geometry.skeleton.base_site, position)
        placements.append(GcPlacement(kind, GC_MARKER_TYPES[kind], position, heading_deg))
    return placements, "no standable ground"


def _draw_target(
    geometry: _PlacementGeometry, measured: GcKindPlacement, generator: np.random.Generator, is_between_sides: bool,
) -> Point:
    skeleton: GcSkeleton = geometry.skeleton
    if is_between_sides:
        progress, offset = _draw_pair(generator, measured.progress_ratios, measured.offset_ratios)
        bearing_deg: float = bearing_degrees(skeleton.entry, skeleton.base_site)
        along: Point = point_at(skeleton.entry, bearing_deg, progress * math.dist(skeleton.entry, skeleton.base_site))
        return point_at(along, bearing_deg + _QUARTER_TURN_DEGREES, offset * geometry.short_side_world)
    radius, bearing_offset_deg = _draw_pair(generator, measured.radius_ratios, measured.bearing_offsets_deg,
                                            is_bearing=True)
    outward_deg: float = bearing_degrees(skeleton.base_site, skeleton.entry) + bearing_offset_deg
    return point_at(skeleton.base_site, outward_deg, radius * skeleton.base_radius_world)


def _draw_pair(
    generator: np.random.Generator, first_values: tuple[float, ...], second_values: tuple[float, ...],
    *, is_bearing: bool = False,
) -> Point:
    # Interpolate between paired observations so radius/bearing and progress/offset stay coupled.
    if len(first_values) == 1:
        return first_values[0], second_values[0]
    start, end = generator.choice(len(first_values), size=_PAIR_SAMPLE_COUNT, replace=False)
    fraction: float = generator.random()
    first_delta: float = first_values[end] - first_values[start]
    second_delta: float = second_values[end] - second_values[start]
    if is_bearing:
        second_delta = (second_delta + _HALF_TURN_DEGREES) % FULL_TURN_DEGREES - _HALF_TURN_DEGREES
    return first_values[start] + fraction * first_delta, second_values[start] + fraction * second_delta


def _claim_marker_spot(ground: PadGround, target: Point, taken: list[Point]) -> Point | None:
    position: Point | None = find_standing_spot(ground, target, taken, _MARKER_MIN_SPACING_WORLD,
                                               _MARKER_SEARCH_RADIUS_WORLD)
    if position is not None:
        taken.append(position)
    return position


def _plan_reinforcements(
    reachable_ground: PadGround, geometry: _PlacementGeometry, cap_order: tuple[str, ...],
    count: int, taken: list[Point],
) -> tuple[list[GcPlacement], str]:
    if not cap_order:
        return [], "no measured cap types"
    entry_x, entry_y = geometry.skeleton.entry
    base_x, base_y = geometry.skeleton.base_site
    anchors: list[Point] = sorted(geometry.skeleton.reinforcement_anchors, key=geometry.project_progress)[:count]
    # Reserve the original placements before a fallback can crowd out a reachable anchor.
    initial_positions: list[Point | None] = [_claim_marker_spot(reachable_ground, anchor, taken) for anchor in anchors]
    positions: list[Point] = []
    caps: list[str] = []
    for rank, (anchor, position) in enumerate(zip(anchors, initial_positions, strict=True)):
        progress_ratio: float = geometry.project_progress(anchor)
        axis_x: float = entry_x + progress_ratio * (base_x - entry_x)
        axis_y: float = entry_y + progress_ratio * (base_y - entry_y)
        for lateral_ratio in _LATERAL_FALLBACK_RATIOS:
            if position is not None:
                break
            target: Point = (axis_x + lateral_ratio * (anchor[0] - axis_x),
                             axis_y + lateral_ratio * (anchor[1] - axis_y))
            position = _claim_marker_spot(reachable_ground, target, taken)
        if position is not None:
            positions.append(position)
            # The innermost measured cap carries through when a brief asks for a longer chain.
            caps.append(cap_order[min(rank, len(cap_order) - 1)])
    positions.sort(key=geometry.project_progress)
    reason: str = (
        "no standable ground reachable from the entry" if len(anchors) == count else "too few skeleton anchors"
    )
    return [
        GcPlacement(REINFORCEMENT_KIND, cap, position, None)
        for cap, position in zip(caps, positions, strict=True)
    ], reason


def _restrict_to_entry_ground(document: MapDocument, ground: PadGround, entry: Point) -> PadGround:
    passability: np.ndarray = ground.passability if ground.passability is not None else np.full(
        ground.heights_world.shape, slope_rule.CLEAR, dtype=np.uint8,
    )
    (left, bottom), (right, top) = map_layers.read_playable_corners(document)
    row_count, column_count = passability.shape
    horizontal_world: np.ndarray = np.arange(column_count) * shaping.CELL
    vertical_world: np.ndarray = np.arange(row_count) * shaping.CELL
    # Use the actual frame even when it reaches the grid edge, where an entry can be close to the rim.
    playable_columns: np.ndarray = (left <= horizontal_world) & (horizontal_world <= right)
    playable_rows: np.ndarray = (bottom <= vertical_world) & (vertical_world <= top)
    crossable: np.ndarray = balance.crossable(passability, balance.DEFAULT_CLASS)
    crossable &= playable_rows[:, None] & playable_columns
    if ground.water_level_world is not None:
        crossable &= ground.heights_world >= ground.water_level_world
    # C6 attaches the source to the nearest crossable vertex and uses four-connected components.
    source: tuple[int, int] | None = balance.attach(crossable, *entry)
    reachable: np.ndarray = np.zeros_like(crossable)
    if source is not None:
        labels, _ = relief_raster.label_components(crossable)
        source_column, source_row = source
        reachable = labels == labels[source_row, source_column]
    restricted: PadGround = copy(ground)
    restricted.passability = np.where(reachable, passability, slope_rule.STEEP)
    return restricted


def build_gameplay(context: AgentContext, resolved: ResolvedBrief, skeleton: GcSkeleton, seed: int) -> LayerAttempt:
    profile: GcArrangementProfile = _read_profile(context, resolved)
    # ResolvedBrief also holds preview medians. Only keys from the original brief override arrangement draws.
    gameplay: dict[str, int] = {key: resolved.gameplay[key] for key in resolved.brief.gameplay}
    geometry: _PlacementGeometry = _read_geometry(context.document, skeleton)
    plan: _GameplayPlan = _plan_gameplay(context.document, geometry, profile, gameplay, seed)
    gates: tuple[FailingMeasure, ...] = _measure_failures(context.document, geometry, profile, gameplay, plan)
    if plan.placements:
        _place_markers(context, plan.placements)
    notes: tuple[str, ...] = tuple(f"Arrangement fallback for {fallback}" for fallback in profile.fallbacks)
    return map_layers.LayerAttempt(gates, bool(gates), notes + plan.notes)


def _read_profile(context: AgentContext, resolved: ResolvedBrief) -> GcArrangementProfile:
    rows: list[CensusRow] = cast(
        list[CensusRow], layer_profiles.read_pool_rows(context.game, layer_profiles.ROLE_CAMPAIGN))
    pool_paths: set[str] = set(resolved.pool_maps)
    primary: list[CensusRow] = [row for row in rows if row["map"] in pool_paths]
    scopes: list[tuple[str, Sequence[CensusRow]]] = [(resolved.pool_label, primary)]
    if resolved.family is not None:
        family: list[CensusRow] = [row for row in rows
                                   if landmarks.family_for_planet(layer_profiles.pool_planet(row)) == resolved.family]
        if family != primary:
            scopes.append((f"{resolved.family} family", family))
    scopes.append(("full campaign", rows))
    return measure_gc_arrangement(scopes)


def _measure_failures(
    document: MapDocument, geometry: _PlacementGeometry, profile: GcArrangementProfile,
    gameplay: Mapping[str, int], plan: _GameplayPlan,
) -> tuple[FailingMeasure, ...]:
    gates: list[FailingMeasure] = []
    placed_counts: Counter[str] = Counter(marker.kind for marker in plan.placements)
    for kind, requested in plan.requested_counts.items():
        measured: GcKindPlacement | None = profile.kinds.get(kind)
        brief_key: str = _BRIEF_KEYS.get(kind, kind)
        if brief_key in gameplay or measured is None or not measured.counts:
            low = high = requested
        else:
            low, high = min(measured.counts), max(measured.counts)
        placed: int = placed_counts[kind] + _PLACED_BY_SKELETON.get(kind, 0)
        if not low <= placed <= high:
            gates.append(map_layers.FailingMeasure(f"{kind}_count", placed, low, high))
    if not plan.placements:
        return tuple(gates)
    slopes_deg: np.ndarray = slope_rule.slope_plane(document.heights)
    for marker in plan.placements:
        gates.extend(_measure_marker_failures(marker, geometry, profile.kinds.get(marker.kind), slopes_deg))
    return tuple(gates)


def _measure_marker_failures(
    marker: GcPlacement, geometry: _PlacementGeometry, measured: GcKindPlacement | None, slopes_deg: np.ndarray,
) -> list[FailingMeasure]:
    failures: list[FailingMeasure] = []
    if measured is not None and measured.radius_ratios and geometry.skeleton.base_radius_world > 0:
        ratio: float = math.dist(marker.position, geometry.skeleton.base_site) / geometry.skeleton.base_radius_world
        radius_failure: FailingMeasure | None = _check_ratio(
            f"{marker.kind}_radius_ratio", ratio, measured.radius_ratios,
        )
        if radius_failure is not None:
            failures.append(radius_failure)
    if measured is not None and measured.progress_ratios:
        progress_failure: FailingMeasure | None = _check_ratio(
            f"{marker.kind}_progress_ratio", geometry.project_progress(marker.position), measured.progress_ratios,
        )
        if progress_failure is not None:
            failures.append(progress_failure)
    column, row = (round(coordinate / shaping.CELL) for coordinate in marker.position)
    slope_deg: float = float(slopes_deg[row, column])
    if slope_deg > MAX_BUILD_PAD_SLOPE_DEGREES:
        failures.append(map_layers.FailingMeasure(f"{marker.kind}_slope_degrees", slope_deg, None,
                                                  MAX_BUILD_PAD_SLOPE_DEGREES))
    return failures


def _check_ratio(metric: str, value: float, samples: tuple[float, ...]) -> FailingMeasure | None:
    low, high = min(samples), max(samples)
    if not low - _RATIO_ROUNDING_TOLERANCE <= value <= high + _RATIO_ROUNDING_TOLERANCE:
        return map_layers.FailingMeasure(metric, value, low, high)
    return None


def _place_markers(context: AgentContext, placements: tuple[GcPlacement, ...]) -> None:
    by_type: dict[str, TemplateChoice] = {
        name: resolve_type(context, name) for name in dict.fromkeys(marker.type_name for marker in placements)
    }
    choices: list[TemplateChoice] = [by_type[marker.type_name] for marker in placements]
    document: MapDocument = context.document
    with nullcontext() if document.script_running else document.agent_step("Agent: Place GC gameplay"):
        ids: list[int] = document.place_objects(
            context.provider, choices[0], [marker.position for marker in placements], choices=choices,
            headings=[marker.heading_deg if marker.heading_deg is not None else 0.0 for marker in placements],
        )
        document.set_object_fields(ids, "owner", CAMPAIGN_MARKER_OWNER)

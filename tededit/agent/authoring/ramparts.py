"""Plan a walled city as long straight rampart lines: dashed earth bands with crest modules, tunnels in the gaps.

Owns the learned line layout (RampartLayout), the seeded line, dash and module plan and the heights Window that
raises the dashes; pure numpy, no document edits. tools_district applies both in the district's undo step;
reference.measure_rampart_layout learns the layout from a shipped city's terrain and modules.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from tededit import shaping
from . import district
from tededit.agent.authoring.structure_facing import (
    FacingContext,
    read_front_profile,
    resolve_structure_heading,
)

# Mandalore's rampart cross-section is the same width from 10% to 90% of its height (u31 measurement): sheer sides,
# so the slope spans one grid cell and dash ends stay crisp.
RAMPART_FALLOFF_WORLD = shaping.CELL
# Cross-section, as Mandalore stands its modules: half-walls in two parapet rows on the band edges, walls and crest
# facades on the centreline, tunnels in three lanes across each gap.
PARAPET_LANE_COUNT = 2
TUNNEL_LANE_OFFSET_RATIOS = (-0.25, 0.0, 0.25)
AXIS_DIRECTIONS: tuple[district.Point, district.Point] = ((1.0, 0.0), (0.0, 1.0))


@dataclass(frozen=True)
class RampartLayout:
    """How a reference city's ramparts run: line counts per axis, span, dash rhythm and module spacing."""

    # Lines running along x, then lines running along y.
    line_counts: tuple[int, int]
    # Line span over the district's extent along the line.
    line_length_ratio: float
    dash_length_range_world: tuple[float, float]
    gap_length_world: float
    parapet_spacing_world: float
    centre_spacing_world: float
    tunnel_spacing_world: float
    # Crest facades among the centreline modules.
    centre_facade_share_ratio: float
    # Modules stacked on one spot (Mandalore doubles most tunnels and a third of its parapet half-walls).
    parapet_modules_per_spot: float = 1.0
    tunnel_modules_per_spot: float = 1.0


# Shipped Mandalore, measured by reference.measure_rampart_layout; the fallback for planets without a reference city.
MANDALORE_RAMPART_LAYOUT = RampartLayout(
    line_counts=(1, 1), line_length_ratio=0.93, dash_length_range_world=(540.0, 760.0), gap_length_world=260.0,
    parapet_spacing_world=89.0, centre_spacing_world=87.0, tunnel_spacing_world=60.0,
    centre_facade_share_ratio=0.33, parapet_modules_per_spot=1.33, tunnel_modules_per_spot=2.0)


@dataclass(frozen=True)
class RampartModules:
    parapets: tuple[district.ObjectType, ...]
    centres: tuple[district.ObjectType, ...]
    facades: tuple[district.ObjectType, ...]
    tunnels: tuple[district.ObjectType, ...]


@dataclass(frozen=True)
class RampartDash:
    """One raised stretch of a rampart line, as a rectangle of the line's band width."""

    centre: district.Point
    direction: district.Point
    half_length_world: float


@dataclass(frozen=True)
class RampartCity:
    dashes: tuple[RampartDash, ...]
    placements: tuple[district.Placement, ...]


@dataclass(frozen=True)
class _LineStretch:
    start_world: float
    end_world: float
    is_dash: bool


def _plan_stretches(span_world: float, layout: RampartLayout, rng: random.Random) -> list[_LineStretch]:
    """Dash, gap, dash ... along one line; it starts and ends on a dash so its ends stay raised."""
    stretches: list[_LineStretch] = []
    cursor_world: float = 0.0
    while cursor_world < span_world:
        dash_end_world: float = min(span_world, cursor_world + rng.uniform(*layout.dash_length_range_world))
        stretches.append(_LineStretch(cursor_world, dash_end_world, True))
        gap_end_world: float = dash_end_world + layout.gap_length_world
        if gap_end_world >= span_world:
            break
        stretches.append(_LineStretch(dash_end_world, gap_end_world, False))
        cursor_world = gap_end_world
    return stretches


def _pose_module(module: district.ObjectType, centre: np.ndarray, direction: district.Point) -> district.Placement:
    """The module centred on ``centre`` with its long side along the line."""
    width_world, height_world, offset_x_world, offset_y_world = module.footprint
    heading: float = math.degrees(math.atan2(direction[1], direction[0]))
    if width_world < height_world:
        heading -= district.QUARTER_TURN_DEGREES
    if read_front_profile(module.name).wall_axis_degrees is not None:
        heading = resolve_structure_heading(module.name, tuple(centre), FacingContext(
            wall_run_degrees=math.degrees(math.atan2(direction[1], direction[0]))))
    angle: float = math.radians(heading)
    local_x_world: float = offset_x_world + width_world * district.HALF_RATIO
    local_y_world: float = offset_y_world + height_world * district.HALF_RATIO
    position: district.Point = (centre[0] - math.cos(angle) * local_x_world + math.sin(angle) * local_y_world,
                                centre[1] - math.sin(angle) * local_x_world - math.cos(angle) * local_y_world)
    return district.Placement(module.name, position, heading, district.rectangle(position, heading, module.footprint),
                              "walls")


def _plan_lane(modules: tuple[district.ObjectType, ...], start: np.ndarray, direction: district.Point,
               stretch: _LineStretch, spacing_world: float) -> list[np.ndarray]:
    """Module centres evenly along the stretch on one lane, about ``spacing_world`` apart; none without modules.

    The count is stretch length over spacing, the inverse of how reference.measure_rampart_layout learns the spacing,
    so a generated city keeps the reference's modules per length of rampart."""
    if not modules:
        return []
    length_world: float = stretch.end_world - stretch.start_world
    count: int = max(1, round(length_world / spacing_world))
    stride_world: float = length_world / count
    return [start + np.asarray(direction) * (stretch.start_world + (index + district.HALF_RATIO) * stride_world)
            for index in range(count)]


def _is_on_dash(point: np.ndarray, dashes: list[RampartDash], width_world: float) -> bool:
    for dash in dashes:
        offset: np.ndarray = point - np.asarray(dash.centre)
        along_world: float = abs(float(offset @ np.asarray(dash.direction)))
        across_world: float = abs(float(offset[0] * dash.direction[1] - offset[1] * dash.direction[0]))
        if along_world <= dash.half_length_world and across_world <= width_world * district.HALF_RATIO:
            return True
    return False


def _choose_centre_module(modules: RampartModules, layout: RampartLayout, rng: random.Random) -> district.ObjectType:
    use_facade: bool = bool(modules.facades) and (not modules.centres or rng.random() < layout.centre_facade_share_ratio)
    return rng.choice(modules.facades if use_facade else modules.centres)


def _choose_stack(pool: tuple[district.ObjectType, ...], modules_per_spot: float,
                  rng: random.Random) -> tuple[district.ObjectType, ...]:
    """Modules for one spot: the whole part of ``modules_per_spot``, plus one more at its fractional chance."""
    whole_count: int = int(modules_per_spot)
    count: int = whole_count + int(rng.random() < modules_per_spot - whole_count)
    return tuple(rng.choice(pool) for _ in range(max(1, count)))


@dataclass(frozen=True)
class _PlannedModule:
    # The first module claims the spot; the rest stack on it, as the reference stacks them.
    stack: tuple[district.ObjectType, ...]
    centre: np.ndarray
    direction: district.Point
    is_crest: bool


@dataclass(frozen=True)
class _RampartLine:
    start: np.ndarray
    direction: district.Point

    @property
    def normal(self) -> np.ndarray:
        return np.array((-self.direction[1], self.direction[0]))


@dataclass(frozen=True)
class _CityPlan:
    """The fixed inputs every line of one city shares."""

    layout: RampartLayout
    modules: RampartModules
    width_world: float
    parapet_offset_world: float


def _plan_dash_modules(line: _RampartLine, stretch: _LineStretch, plan: _CityPlan,
                       rng: random.Random) -> list[_PlannedModule]:
    planned: list[_PlannedModule] = []
    for side in (-1.0, 1.0):
        lane_start: np.ndarray = line.start + line.normal * side * plan.parapet_offset_world
        planned.extend(_PlannedModule(_choose_stack(plan.modules.parapets, plan.layout.parapet_modules_per_spot, rng),
                                      centre, line.direction, True)
                       for centre in _plan_lane(plan.modules.parapets, lane_start, line.direction, stretch,
                                                plan.layout.parapet_spacing_world))
    planned.extend(_PlannedModule((_choose_centre_module(plan.modules, plan.layout, rng),), centre, line.direction, True)
                   for centre in _plan_lane(plan.modules.centres + plan.modules.facades, line.start, line.direction,
                                            stretch, plan.layout.centre_spacing_world))
    return planned


def _plan_gap_modules(line: _RampartLine, stretch: _LineStretch, plan: _CityPlan,
                      rng: random.Random) -> list[_PlannedModule]:
    planned: list[_PlannedModule] = []
    for offset_ratio in TUNNEL_LANE_OFFSET_RATIOS:
        lane_start: np.ndarray = line.start + line.normal * offset_ratio * plan.width_world
        planned.extend(_PlannedModule(_choose_stack(plan.modules.tunnels, plan.layout.tunnel_modules_per_spot, rng),
                                      centre, line.direction, False)
                       for centre in _plan_lane(plan.modules.tunnels, lane_start, line.direction, stretch,
                                                plan.layout.tunnel_spacing_world))
    return planned


def _plan_line(line: _RampartLine, span_world: float, plan: _CityPlan,
               rng: random.Random) -> tuple[list[RampartDash], list[_PlannedModule]]:
    """The line's dashes, and its crest modules on them and its tunnels in the gaps."""
    dashes: list[RampartDash] = []
    planned: list[_PlannedModule] = []
    for stretch in _plan_stretches(span_world, plan.layout, rng):
        if not stretch.is_dash:
            planned.extend(_plan_gap_modules(line, stretch, plan, rng))
            continue
        middle_world: float = (stretch.start_world + stretch.end_world) * district.HALF_RATIO
        dashes.append(RampartDash(tuple(line.start + np.asarray(line.direction) * middle_world), line.direction,
                                  (stretch.end_world - stretch.start_world) * district.HALF_RATIO))
        planned.extend(_plan_dash_modules(line, stretch, plan, rng))
    return dashes, planned


def _place_planned(planned: list[_PlannedModule], dashes: list[RampartDash], plan: _CityPlan,
                   polygon: district.Polygon, occupied: tuple[district.Polygon, ...]) -> list[district.Placement]:
    placements: list[district.Placement] = []
    for item in planned:
        # A crossing line's dash covers this line's gap there, so no tunnel stands on its crest.
        if not item.is_crest and _is_on_dash(item.centre, dashes, plan.width_world):
            continue
        stack: list[district.Placement] = [_pose_module(module, item.centre, item.direction) for module in item.stack]
        is_inside: bool = all(district.contains_rectangle(polygon, placed.footprint) for placed in stack)
        # Only objects already on the map block a module: the reference packs and stacks its own modules nose to tail.
        is_clear: bool = not any(district.intersects(stack[0].footprint, other) for other in occupied)
        if is_inside and is_clear:
            placements.extend(stack)
    return placements


def plan_rampart_city(polygon: district.Polygon, layout: RampartLayout, modules: RampartModules, width_world: float,
                      occupied: tuple[district.Polygon, ...], seed: int) -> RampartCity:
    """Long straight dashed rampart lines across the district at new seeded positions; crest modules on the dashes,
    tunnels in the gaps, open floor elsewhere."""
    rng: random.Random = random.Random(f"{seed}:ramparts")
    lower: np.ndarray = np.min(np.asarray(polygon), axis=0)
    upper: np.ndarray = np.max(np.asarray(polygon), axis=0)
    # Parapets sit on the flat top, inside the one-cell sheer edge.
    parapet_depth_world: float = max((min(module.footprint[:2]) for module in modules.parapets), default=0.0)
    plan: _CityPlan = _CityPlan(layout, modules, width_world,
                                (width_world - RAMPART_FALLOFF_WORLD - parapet_depth_world) * district.HALF_RATIO)
    dashes: list[RampartDash] = []
    planned: list[_PlannedModule] = []
    for axis, count in enumerate(layout.line_counts):
        across_axis: int = 1 - axis
        span_world: float = min(1.0, layout.line_length_ratio) * float(upper[axis] - lower[axis])
        # Parallel lines take one equal slice of the across extent each, at a random place inside it.
        slice_world: float = (float(upper[across_axis] - lower[across_axis]) - width_world) / max(1, count)
        for index in range(count):
            start: np.ndarray = np.zeros(2)
            start[axis] = rng.uniform(float(lower[axis]), float(upper[axis]) - span_world)
            start[across_axis] = (float(lower[across_axis]) + width_world * district.HALF_RATIO
                                  + slice_world * (index + rng.random()))
            line_dashes, line_planned = _plan_line(_RampartLine(start, AXIS_DIRECTIONS[axis]), span_world, plan, rng)
            dashes.extend(line_dashes)
            planned.extend(line_planned)
    return RampartCity(tuple(dashes), tuple(_place_planned(planned, dashes, plan, polygon, occupied)))


def plan_rampart_window(city: RampartCity, area_plane: np.ndarray, floor_world: float, height_world: float,
                        width_world: float) -> shaping.Window | None:
    """Heights Window raising every dash rectangle to floor_world + height_world inside ``area_plane``; None without
    dashes or height."""
    rows_inside: np.ndarray = np.flatnonzero(area_plane.any(axis=1))
    columns_inside: np.ndarray = np.flatnonzero(area_plane.any(axis=0))
    if not city.dashes or height_world <= 0 or not len(rows_inside):
        return None
    rows: slice = slice(int(rows_inside[0]), int(rows_inside[-1]) + 1)
    columns: slice = slice(int(columns_inside[0]), int(columns_inside[-1]) + 1)
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.mgrid[rows, columns].astype(np.float64) * shaping.CELL
    # The smoothstep falls through half height at half the falloff, so the flat top stops that far inside.
    top_half_width_world: float = (width_world - RAMPART_FALLOFF_WORLD) * district.HALF_RATIO
    weight: np.ndarray = np.zeros_like(grid_x)
    for dash in city.dashes:
        offset_x: np.ndarray = grid_x - dash.centre[0]
        offset_y: np.ndarray = grid_y - dash.centre[1]
        along_excess_world: np.ndarray = np.abs(offset_x * dash.direction[0] + offset_y * dash.direction[1]) \
            - (dash.half_length_world - RAMPART_FALLOFF_WORLD * district.HALF_RATIO)
        across_excess_world: np.ndarray = np.abs(offset_y * dash.direction[0] - offset_x * dash.direction[1]) \
            - top_half_width_world
        # The larger excess is the distance outside a rectangle's flat top along its own axes: square, crisp corners.
        weight = np.maximum(weight, shaping._smoothstep_falloff(np.maximum(along_excess_world, across_excess_world),
                                                                RAMPART_FALLOFF_WORLD))
    weight *= area_plane[rows, columns]
    target: np.ndarray = np.full(weight.shape, floor_world + height_world)
    return shaping.Window(rows, columns, weight.astype(np.float32), target)

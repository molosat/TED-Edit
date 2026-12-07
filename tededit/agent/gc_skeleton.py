# Plan campaign sites from shipped layouts before relief changes the ground.
"""Measure campaign layout ratios and place the two markers that relief reads."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import math

import numpy as np

from tededit import gameplay
from tededit.document import MapDocument
from tededit.agent.authoring.sites import BASE_STRUCTURE_TYPES, Point
from tededit.templates import TemplateChoice

from .census import CensusRow, LayoutPoint, PlayableInsetRow
from .map_brief import GAMEPLAY_LAYOUT_PREFIXES, ResolvedBrief, derive_seed
from .registry import AgentContext, AgentToolError
from .tools_objects import resolve_type

ENTRY_NAME = gameplay.ENTRY_NAME.title()
DEFENDER_NAME = gameplay.DEFENDER_NAME.title()
ENTRY_TYPE = ENTRY_NAME.casefold()
REINFORCEMENT_PREFIX = GAMEPLAY_LAYOUT_PREFIXES["reinforcement_points"]
# The shipped campaign markers use owner 3, regardless of the factions in the battle.
CAMPAIGN_MARKER_OWNER = 3
# Bound the search when sampled layouts cannot fit the playable bounds.
MAX_LAYOUT_ATTEMPTS = 256


@dataclass(frozen=True)
class GcMapLayout:
    entry_to_base_ratio: float
    base_to_edge_ratio: float
    base_radius_ratio: float
    reinforcement_progress_ratios: tuple[float, ...]
    reinforcement_offset_ratios: tuple[float, ...]


@dataclass(frozen=True)
class GcLayoutProfile:
    layouts: tuple[GcMapLayout, ...]


@dataclass(frozen=True)
class GcSkeleton:
    base_site: Point
    base_radius_world: float
    entry: Point
    reinforcement_anchors: tuple[Point, ...]


@dataclass(frozen=True)
class GcLayoutGeometry:
    entry_grid_ratio: np.ndarray
    base_ratio: np.ndarray
    spans_ratio: np.ndarray
    grid_scale_ratios: np.ndarray
    origin_ratio: np.ndarray
    direction: np.ndarray
    normal: np.ndarray
    distance_ratio: float
    base_radius_ratio: float

    def to_playable_ratio(self, position_ratio: Sequence[float]) -> np.ndarray:
        return np.asarray(position_ratio) * self.grid_scale_ratios - self.origin_ratio

    def project_from_entry(self, position_ratio: Sequence[float]) -> Point:
        delta: np.ndarray = (np.asarray(position_ratio) - self.entry_grid_ratio) * self.grid_scale_ratios
        return float(delta @ self.direction) / self.distance_ratio, float(delta @ self.normal)


def measure_gc_geometry(row: CensusRow) -> GcLayoutGeometry | None:
    points: list[LayoutPoint] = row["layout_points"]
    entry: list[float] | None = next(
        (point["position_ratio"] for point in points if point["type"] == ENTRY_TYPE), None,
    )
    structures: list[list[float]] = [
        point["position_ratio"] for point in points if point["type"] in BASE_STRUCTURE_TYPES
    ]
    # Without both ends a reference cannot describe an entry-to-base path.
    if entry is None or not structures:
        return None
    grid_spans_world: np.ndarray = np.asarray(row["size_world_units"])
    inset: PlayableInsetRow | None = row.get("playable_inset_world")
    origin_world: np.ndarray = (
        np.array((inset["min_x"], inset["min_y"])) if inset else np.zeros_like(grid_spans_world)
    )
    far_inset_world: np.ndarray = (
        np.array((inset["max_x"], inset["max_y"])) if inset else np.zeros_like(grid_spans_world)
    )
    spans_world: np.ndarray = grid_spans_world - origin_world - far_inset_world
    # Convert grid fractions to the same short-side scale the planner uses on the playable rectangle.
    scale_world: float = float(spans_world.min())
    grid_scale_ratios: np.ndarray = grid_spans_world / scale_world
    origin_ratio: np.ndarray = origin_world / scale_world
    structure_ratios: np.ndarray = np.asarray(structures) * grid_scale_ratios - origin_ratio
    base_ratio: np.ndarray = np.mean(structure_ratios, axis=0)
    entry_grid_ratio: np.ndarray = np.asarray(entry)
    entry_ratio: np.ndarray = entry_grid_ratio * grid_scale_ratios - origin_ratio
    path_ratio: np.ndarray = base_ratio - entry_ratio
    distance_ratio: float = float(np.linalg.norm(path_ratio))
    if distance_ratio == 0:
        return None
    direction: np.ndarray = path_ratio / distance_ratio
    return GcLayoutGeometry(
        entry_grid_ratio=entry_grid_ratio,
        base_ratio=base_ratio,
        spans_ratio=spans_world / scale_world,
        grid_scale_ratios=grid_scale_ratios,
        origin_ratio=origin_ratio,
        direction=direction,
        normal=np.array((-direction[1], direction[0])),
        distance_ratio=distance_ratio,
        base_radius_ratio=float(np.linalg.norm(structure_ratios - base_ratio, axis=1).max()),
    )


def measure_gc_layout(rows: Sequence[CensusRow]) -> GcLayoutProfile:
    layouts: list[GcMapLayout] = []
    for row in rows:
        geometry: GcLayoutGeometry | None = measure_gc_geometry(row)
        if geometry is None:
            continue
        anchor_projections: list[Point] = [
            geometry.project_from_entry(point["position_ratio"])
            for point in row["layout_points"] if point["type"].startswith(REINFORCEMENT_PREFIX)
        ]
        layouts.append(GcMapLayout(
            entry_to_base_ratio=geometry.distance_ratio,
            base_to_edge_ratio=float(np.minimum(geometry.base_ratio, geometry.spans_ratio - geometry.base_ratio).min()),
            base_radius_ratio=geometry.base_radius_ratio,
            reinforcement_progress_ratios=tuple(progress for progress, _ in anchor_projections),
            reinforcement_offset_ratios=tuple(offset for _, offset in anchor_projections),
        ))
    if not layouts:
        raise AgentToolError("The campaign pool has no layouts with an attacker entry and separate base structures")
    return GcLayoutProfile(tuple(layouts))


def plan_gc_skeleton(document: MapDocument, profile: GcLayoutProfile, anchor_count: int, seed: int) -> GcSkeleton:
    if anchor_count < 0:
        raise AgentToolError("The GC skeleton needs a nonnegative reinforcement anchor count")
    layouts: tuple[GcMapLayout, ...] = profile.layouts
    progress_ratios: list[float] = [ratio for layout in layouts for ratio in layout.reinforcement_progress_ratios]
    offset_ratios: list[float] = [ratio for layout in layouts for ratio in layout.reinforcement_offset_ratios]
    progress_range: Point = (max(0.0, min(progress_ratios, default=0.0)), min(1.0, max(progress_ratios, default=0.0)))
    if anchor_count and (not progress_ratios or progress_range[0] > progress_range[1]):
        raise AgentToolError("The campaign pool cannot place reinforcement anchors between the entry and base")
    if anchor_count > 1 and progress_range[0] == progress_range[1]:
        raise AgentToolError("The campaign pool has only one reinforcement progress value for the requested chain")

    min_x_world: float
    max_x_world: float
    min_y_world: float
    max_y_world: float
    bounds: tuple[Point, Point] | None = document.playable_bounds()
    if bounds is None or any(low >= high for low, high in zip(*bounds, strict=True)):
        # New maps store unset bounds as inverted corners.
        min_x_world, max_x_world, min_y_world, max_y_world = document.placement_bounds()
    else:
        (min_x_world, min_y_world), (max_x_world, max_y_world) = bounds
    origin_world: np.ndarray = np.array((min_x_world, min_y_world))
    limit_world: np.ndarray = np.array((max_x_world, max_y_world))
    spans_world: np.ndarray = limit_world - origin_world
    # A single scale keeps the radius circular and preserves anchor projections on rectangular maps.
    scale_world: float = float(spans_world.min())
    spans_ratio: np.ndarray = spans_world / scale_world
    generator: np.random.Generator = np.random.default_rng(seed)
    radius_world: float = _draw_ratio(generator, [layout.base_radius_ratio for layout in layouts]) * scale_world
    distance_ratios: list[float] = [layout.entry_to_base_ratio for layout in layouts]
    margin_ratios: list[float] = [layout.base_to_edge_ratio for layout in layouts]
    for _ in range(MAX_LAYOUT_ATTEMPTS):
        distance_ratio: float = _draw_ratio(generator, distance_ratios)
        margin_ratio: float = _draw_ratio(generator, margin_ratios)
        # Lateral offsets can change the distance to the base, so order anchors by progress along the entry-to-base line.
        along_ratios: np.ndarray = np.sort(generator.uniform(*progress_range, size=anchor_count))
        lateral_ratios: np.ndarray = generator.uniform(min(offset_ratios, default=0.0), max(offset_ratios, default=0.0),
                                                       size=anchor_count)
        if np.any(np.diff(along_ratios) <= 0):
            continue
        bearing_radians: float = generator.uniform(0, math.tau)
        cosine: float = math.cos(bearing_radians)
        sine: float = math.sin(bearing_radians)
        direction: np.ndarray = np.array((cosine, sine))
        normal: np.ndarray = np.array((-sine, cosine))
        relative_anchors: np.ndarray = ((along_ratios[:, None] - 1) * distance_ratio * direction
                                        + lateral_ratios[:, None] * normal)
        relative_points: np.ndarray = np.vstack((np.zeros_like(direction), -distance_ratio * direction,
                                                 relative_anchors))
        fitted: np.ndarray | None = _fit_at_margin(generator, relative_points, spans_ratio, margin_ratio)
        if fitted is not None:
            # Conversion back to world units can round a point at the boundary past it.
            positions_world: np.ndarray = np.clip(origin_world + fitted * scale_world, origin_world, limit_world)
            points_world: tuple[Point, ...] = tuple((float(horizontal), float(vertical))
                                                   for horizontal, vertical in positions_world)
            # Cap the yard at the base's distance from the playable edge.
            yard_radius_world: float = min(radius_world, margin_ratio * scale_world)
            return GcSkeleton(points_world[0], yard_radius_world, points_world[1], points_world[2:])
    raise AgentToolError("Could not fit a sampled campaign layout inside the map's playable bounds")


def _draw_ratio(generator: np.random.Generator, ratios: list[float]) -> float:
    return float(generator.uniform(min(ratios), max(ratios)))


def _fit_at_margin(generator: np.random.Generator, points_ratio: np.ndarray, spans_ratio: np.ndarray,
                   margin_ratio: float) -> np.ndarray | None:
    lower: np.ndarray = np.maximum(margin_ratio, -points_ratio.min(axis=0))
    upper: np.ndarray = np.minimum(spans_ratio - margin_ratio, spans_ratio - points_ratio.max(axis=0))
    if np.any(lower > upper):
        return None
    # Only put the base on an inset edge where the rest of the layout fits without clipping.
    near_edges: np.ndarray = lower == margin_ratio
    far_edges: np.ndarray = upper == spans_ratio - margin_ratio
    eligible_edges: np.ndarray = np.argwhere(np.stack((near_edges, far_edges)))
    if not eligible_edges.size:
        return None
    edge: np.ndarray = eligible_edges[generator.integers(len(eligible_edges))]
    side: int = int(edge[0])
    axis: int = int(edge[1])
    translation: np.ndarray = generator.uniform(lower, upper)
    translation[axis] = (lower, upper)[side][axis]
    return points_ratio + translation


def plan_brief_skeleton(document: MapDocument, brief: ResolvedBrief, rows: Sequence[CensusRow]) -> GcSkeleton:
    pool_maps: set[str] = set(brief.pool_maps)
    profile: GcLayoutProfile = measure_gc_layout([row for row in rows if row["map"] in pool_maps])
    seed: int = derive_seed(brief.brief.seed, "skeleton", 0)
    return plan_gc_skeleton(document, profile, brief.gameplay["reinforcement_points"], seed)


def place_skeleton_markers(context: AgentContext, skeleton: GcSkeleton) -> None:
    choices: tuple[TemplateChoice, ...] = (resolve_type(context, ENTRY_NAME), resolve_type(context, DEFENDER_NAME))
    document: MapDocument = context.document
    # A caller building the frame can include both markers in its existing undo step.
    with nullcontext() if document.script_running else document.agent_step("Agent: Place GC skeleton"):
        ids: list[int] = document.place_objects(context.provider, choices[0], (skeleton.entry, skeleton.base_site),
                                                choices=choices)
        document.set_object_fields(ids, "owner", CAMPAIGN_MARKER_OWNER)

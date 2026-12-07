"""Read-only land regularity analysis plus bounded district provenance.
The agent district adapter records area exemptions in its existing undo step.
Model sizes for the edge-overhang check come from the caller (build_model_extent_lookup); without one it is skipped."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING
from dataclasses import dataclass, replace
from itertools import product
import json
from typing import NotRequired, TypedDict

import numpy as np

from tededit.document import MapDocument
from tededit.history import CHANGED
from tededit.model import ObjectInfo
from tededit import fields, masking, paths, placement_tools, shaping
from tededit.agent.authoring import landmarks, relief_raster, water_profile
from tededit.agent.authoring.relief_raster import trace_boundaries
from .census_symmetry import SymmetryResult, compute_symmetry
from .reference import BASE_PLATE_AREAS_KEY, DISTRICT_ROUTE_AREAS_KEY, GRID_SPACING_WORLD_UNITS
from .registry import AgentContext

if TYPE_CHECKING:
    from tededit.headless import Game


MAX_TRACE_SIDE_VERTICES = 257
MIN_STRAIGHT_LENGTH_SIDE_RATIO = 0.30
# Recovers slab edges while 20 of the 24 stock maps remain unflagged.
STRAIGHT_RESIDUAL_SIDE_RATIO = 0.006
RASTER_TOLERANCE_CELLS = 0.8
# Recovers the dithered forest oval while warped synthetic roads still fail.
SMOOTH_KERNEL_WEIGHTS = (1, 6, 15, 20, 15, 6, 1)
# Half-coverage preserves the forest ring without flagging natural stock textures.
TEXTURE_COVERAGE_THRESHOLD_RATIO = 0.5
MIN_ARC_LENGTH_SIDE_RATIO = 0.65
MIN_ARC_ANGLE_RADIANS = np.pi / 2
MAX_ELLIPSE_RESIDUAL_RATIO = 0.018
MIN_ELLIPSE_AXIS_RATIO = 0.20
MIN_CONIC_EIGENVALUE_RATIO = 1e-9
MAX_ELLIPSE_RADIUS_SIDE_RATIO = 2.0
MIN_ARC_POINTS = 16
ARC_WINDOW_PARTS = (1, 2, 4)
# Across 24 stock maps heights peak at 0.960; the compound reaches 0.964.
HEIGHT_SYMMETRY_THRESHOLD_RATIO = 0.962
# Stock texture scores peak at 0.887; exact synthetic mirrors score 1.
TEXTURE_SYMMETRY_THRESHOLD_RATIO = 0.95
# Dense stock dressing reaches 0.962 without an authored mirror.
OBJECT_SYMMETRY_THRESHOLD_RATIO = 0.98
# The forest maps have painted straight rims within one sampled cell of the edge.
TERRAIN_RIM_CELLS = 1.5
MIN_OBJECT_ROW_COUNT = 5
OBJECT_LINE_TOLERANCE_SIDE_RATIO = 0.001
OBJECT_SPACING_TOLERANCE_RATIO = 0.06
MAX_ROW_ANCHORS = 64
MAX_ROW_NEIGHBOURS = 12
HEIGHT_CONTOUR_LEVELS_WORLD_UNITS = (0.0, 50.0, 150.0)
SLOPE_BAND_MIN_SLOPE_DEGREES = 20.0
SLOPE_BAND_AXIS_TOLERANCE_DEGREES = 20.0
RIGHT_ANGLE_DEGREES = 90.0
HALF_TURN_DEGREES: float = 2 * RIGHT_ANGLE_DEGREES
SLOPE_BAND_MIN_LENGTH_WORLD_UNITS = 600.0
SLOPE_BAND_MAX_GAP_CELLS = 1
# Pavement beside a terrace proves built geometry even on shipped maps without district records.
BUILT_TERRACE_RADIUS_WORLD_UNITS = 100.0
# Large shipped battlefields contain short straight terraces; require comparable visual reach.
SLOPE_BAND_MIN_LENGTH_SIDE_RATIO = 0.16
BUILT_TEXTURE_NAME_FAMILIES = ("concrete", "street", "asphalt", "urban", "kamino_walk", "kamino_path", "kamino_solid")
# Walls facing between the axis windows are traced along strips one cell wide at strikes this many degrees apart,
# from cells whose slope faces within SLOPE_BAND_OBLIQUE_FACING_TOLERANCE_DEGREES of the strip's normal (an earlier run
# straight canyon wall faced 23.6 degrees off an axis). On the 24 shipped land maps the 20-degree facing window the
# axes use gave runs to 0.19 of the map side on six maps; 10 degrees keeps all under 0.11 except Dathomir's diagonal
# ridge (0.188, 933 units), so oblique runs must reach SLOPE_BAND_OBLIQUE_MIN_LENGTH_SIDE_RATIO of the side.
SLOPE_BAND_OBLIQUE_HEADING_STEP_DEGREES = 5.0
SLOPE_BAND_OBLIQUE_FACING_TOLERANCE_DEGREES = 10.0
SLOPE_BAND_OBLIQUE_MIN_LENGTH_SIDE_RATIO = 0.2
# Hypori's power-box platform walls are painted W_Prop_PwrBox: built geometry, and a 2,277-unit diagonal wall.
SLOPE_BAND_BUILT_PROP_NAME_FAMILIES = ("prop_pwrbox",)
# A neighbouring strike's strip crossing a wall already reported shares most of its cells with that wall's run.
SLOPE_BAND_DUPLICATE_SHARE_RATIO = 0.5
# The border outside the playable bounds is read too, along single lines like the play area, but not its outermost
# cells: shipped maps drop at the map edge in a straight 1,100-2,140 unit wall within 2-4 cells of it (Alderaan,
# Ryloth, Tatooine, Yavin), and Bothawui keeps a 760-unit run 5 cells in. From 6 cells in, the 24 shipped maps' border
# runs stay under 0.145 of the side (Felucia), below SLOPE_BAND_MIN_LENGTH_SIDE_RATIO (measured 2026-11-17).
SLOPE_BAND_MAP_EDGE_MARGIN_CELLS = 6
# A face standing on the playable bounds wanders across a few lines (1,140 units along the east bound,
# best single line 860), so lines within SLOPE_BAND_BOUNDS_REACH_CELLS of a bound are read as bands of
# SLOPE_BAND_BOUNDS_LINES lines, and a run there needs only SLOPE_BAND_BOUNDS_MIN_LENGTH_WORLD_UNITS when that is
# shorter than the map-side length. Shipped bands there reach 740 (Felucia), 720 (Honoghr) and 680 (Utapau).
SLOPE_BAND_BOUNDS_REACH_CELLS = 2
SLOPE_BAND_BOUNDS_LINES = 3
SLOPE_BAND_BOUNDS_MIN_LENGTH_WORLD_UNITS = 800.0
SLOPE_BAND_HINT = ("a straight cut wall: bend the polyline by at least half its width "
                   "or break the wall into offset hills")
# relief tools hold the recorded frame_map footprint, so bending a band that lies mostly in it is not
# possible with them; only a rebuilt frame (and its border fill) moves that ground.
SLOPE_BAND_FRAME_HELD_MIN_RATIO = 0.5
SLOPE_BAND_FRAME_HINT = ("a straight face on ground the frame_map footprint holds, which relief tools do not move: "
                         "call frame_map again, which rebuilds the frame and lifts the border to meet the play edge")
XY_DIMENSIONS = 2
HEADING_ROTATION_INDEX = 2
MIN_POLYLINE_POINTS = 3
# Urban's closed street cycle is 0.960 sides after removing its dead-end spurs;
# the review's initial 1.2-side proposal misses that ring. Stock adds Bespin only.
MIN_CLOSED_ROUTE_LENGTH_SIDE_RATIO = 0.95
MIN_CLOSED_ROUTE_AREA_MAP_RATIO = 0.05
BUILD_DISTRICT_TITLE = "Build district"
# The agent registry labels each mutating step "Agent: <tool title>"; build_district registers with BUILD_DISTRICT_TITLE.
BUILD_DISTRICT_UNDO_LABEL = f"Agent: {BUILD_DISTRICT_TITLE}"
# A stored-path ring within two cells of a texture ring is the same route seen twice.
DUPLICATE_ROUTE_TOLERANCE_CELLS = 2
# A loop passing this close to two different team bases is a pair of base-to-base lanes, which
# plan_layout designs on purpose (split by a landform); only loops elsewhere are ring roads.
BASE_LANE_JUNCTION_RADIUS_WORLD_UNITS = 300.0
MIN_LANE_LOOP_BASE_COUNT = 2
SKELETON_MIN_NEIGHBOURS = 2
SKELETON_MAX_NEIGHBOURS = 6
SKELETON_NEIGHBOUR_COUNT = 8
# A cycle alone is not a defect: shipped Endor and Dagobah trails form a mesh. Only a ring-like cycle (a
# near-convex outline close to its fitted ellipse) or a large loop around flat ground reads as a ring road.
MIN_RING_CONVEXITY_RATIO = 0.85
MAX_RING_ELLIPSE_RESIDUAL_RATIO = 0.13
MIN_BARE_RING_AREA_MAP_RATIO = 0.10
# Relief (p95 - p5 heights) inside a loop at or above this is a landform the route goes around.
MIN_ENCLOSED_LANDFORM_RELIEF_WORLD_UNITS = 40.0
LANDFORM_RELIEF_PERCENTILES = (5.0, 95.0)
# Shipped Endor's substantial faces occupy 0.093/0.103 of playable ground;
# Yavin's largest individual face occupies 0.109 (outer composite faces excluded).
MAX_MESH_FACE_PLAYABLE_AREA_RATIO = 0.11
# Honoghr has a 0.326-playable-area face with convexity 0.857; its indented outline is not a compact ring.
MIN_OVERSIZED_FACE_CONVEXITY_RATIO = 0.90
# Midpoint between compact Endor/Yavin residuals (up to 0.094) and Honoghr's indented 0.144 face, rounded.
MAX_COMPACT_FACE_ELLIPSE_RESIDUAL_RATIO = 0.12
# Endor's smallest measured clearing face has three exits; its large landform faces have six or more.
MIN_MESH_EXIT_COUNT = 3
# Yavin's roundest substantial face has radius CV 0.116; Endor's two largest are 0.259/0.317.
MAX_CONSTANT_RADIUS_VARIATION_RATIO = 0.10
# Merge adjacent raster contacts, not separate routes: Endor's native trail sampling is 20 world units.
EXIT_CONTACT_MERGE_WORLD_UNITS = 20.0
CLOSED_ROUTE_HINT = ("Reshape this loop into smaller irregular clearing or landform faces with several exits; "
    "break a constant-radius circuit around a single hill. Streets generated by build_district inside its area are exempt.")
# 2,920-unit centreline, 1.94% deviation; no stock map gains a band.
MIN_BAND_LENGTH_SIDE_RATIO = 0.50
MAX_BAND_DEVIATION_LENGTH_RATIO = 0.025
MIN_BAND_WIDTH_SIDE_RATIO = 0.012
MAX_BAND_WIDTH_SIDE_RATIO = 0.075
MAX_BAND_GAP_SIDE_RATIO = 0.06
MIN_BAND_COVERAGE_RATIO = 0.85
# Coarse elongated outlines add one finding each on Corellia and Dantooine only.
MIN_BLOB_AREA_MAP_RATIO = 0.025
MIN_BLOB_CONVEXITY_RATIO = 0.94
MAX_BLOB_ELLIPSE_RESIDUAL_RATIO = 0.13
MIN_BLOB_AXIS_RATIO = 0.20
MAX_BLOB_AXIS_RATIO = 0.80
BLOB_OUTLINE_SMOOTH_SIDE_RATIO = 0.06
BLOB_OUTLINE_SAMPLE_COUNT = 256
HALF_RATIO = 0.5
MIN_ELONGATED_LENGTH_WIDTH_RATIO = 4.5
MIN_ELONGATED_LENGTH_SIDE_RATIO = 0.50
# A bent channel occupies little of its principal rectangle; edge zigzags do not.
MIN_ELONGATED_RECTANGLE_FILL_RATIO = 0.55
PARALLEL_BAND_ANGLE_TOLERANCE_DEGREES = 12.0
MIN_BAND_DUPLICATE_OVERLAP_RATIO = 0.65
# base plates unioned from padded structure rectangles read as parking lots in the top view.
RECT_MIN_AREA_MAP_RATIO = 0.015
# Lobed clearings fill up to 0.795 of their bounding box, so fill only drops thin bent shapes; the
# straight-side share below separates rectangles from clearings (at most 0.35).
RECT_MIN_FILL_RATIO = 0.6
RECT_MIN_STRAIGHT_SHARE_RATIO = 0.5
RECT_MIN_SIDE_WORLD_UNITS = 200.0
RECT_SIDE_TOLERANCE_WORLD_UNITS = 10.0
# Sides count when they lie within this angle of one pair of perpendicular axes at any rotation.
RECT_AXIS_TOLERANCE_DEGREES = 10.0
RECT_AXIS_SEARCH_STEP_DEGREES = 1.0
RIGHT_ANGLE_HALF_DEGREES = 45.0
RECTANGULAR_PATCH_HINT = ("A square plate or patch: rebuild the base with build_base_site (round lobed clearing) "
                          "or repaint the patch with paint_texture edge_roughness.")
# Pivots farther than this from the terrain edge cannot carry any stock prop model past it; skips measuring them.
EDGE_OVERHANG_SEARCH_WORLD_UNITS = 600.0
# Shipped rims carry overhanging canopies and rock forms: up to 0.81 objects per 1000 world units of terrain
# edge (Mandalore 20 on 24,800; natural maps peak at Bothawui's 0.74), so only a denser overhang is reported.
EDGE_OVERHANG_MAX_COUNT_PER_EDGE_KILO_WORLD_UNITS = 0.81
WORLD_UNITS_PER_KILO = 1000.0
EDGE_OVERHANG_HINT = ("Props hang past the terrain edge: move or delete them so each model stays inside the "
                      "terrain, or use smaller rocks near the rim.")
# Shipped natural river tracks of at least 600 world units (Naboo four, Bothawui, Dantooine), read by
# water_profile.measure_channel_course, bend with sinuosity 1.12-1.52 and excursion 13-34% of their chord; an earlier run forest
# river measured 1.02 and 2.6%, its desert canyon 1.02 and 3.4%. A stored channel under either floor reads as a
# ruler-straight cut. Mandalore's canals (1.00, under 1%) are built: urban is exempt. The sinuosity floor sits under a
# single broad arc's (a half-sine swinging 20% of its chord measures 1.09); the excursion floor judges single arcs.
MIN_NATURAL_CHANNEL_SINUOSITY_RATIO = 1.05
MIN_NATURAL_CHANNEL_EXCURSION_CHORD_RATIO = 0.10
# Dantooine's 430-unit river stub measures 1.03 and 7.6%; shorter channels are not judged.
MIN_JUDGED_CHANNEL_CHORD_WORLD = 600.0
STRAIGHT_CHANNEL_HINT = ("A river or carved channel this straight reads as a ruler cut; shipped rivers swing "
                         "13-34% of their length aside. Redraw it with carve_path recipe River along a polyline with "
                         "one or two broad bends, or let River's learned bends run (meander above 0).")
STRAIGHT_REACH_HINT = ("One reach of this river or carved channel runs ruler straight past the longest straight "
                       "reach of shipped rivers (longest_straight_reach_world_units against "
                       "max_natural_straight_reach_world_units). Re-carve it with carve_path recipe River and another "
                       "seed, or along a polyline with a bend in that reach.")
ELONGATED_BAND_HINT = ("Long thin raised or sunken bands read as artificial; break them into offset hills "
    "of different sizes or bend them substantially. Streets and blocks generated by build_district "
    "inside its area are intentional built geometry and are exempt from this finding.")


class FindingLocation(TypedDict):
    bounding_box_world_units: list[list[float]]
    start_world_units: NotRequired[list[float]]
    end_world_units: NotRequired[list[float]]
    centre_world_units: NotRequired[list[float]]
    radii_world_units: NotRequired[list[float]]
    axis_directions: NotRequired[list[list[float]]]
    type_crc: NotRequired[int]
    transform: NotRequired[str]


class FindingSize(TypedDict, total=False):
    length_world_units: float
    spacing_world_units: float
    width_world_units: float
    height_world_units: float
    count: int
    arc_angle_radians: float
    residual_ratio: float
    score_ratio: float
    area_map_ratio: float
    convexity_ratio: float
    axis_ratio: float
    length_width_ratio: float
    rectangle_fill_ratio: float
    straight_share_ratio: float
    sinuosity_ratio: float
    excursion_chord_ratio: float
    longest_straight_reach_world_units: float
    max_natural_straight_reach_world_units: float


class Finding(TypedDict):
    kind: str
    layer: str
    location: FindingLocation
    size: FindingSize
    hint: str
    members: NotRequired[list[Finding]]
    object_ids: NotRequired[list[int]]


# Visual model extent of a placed object, or None when its model cannot be measured.
ModelExtentLookup = Callable[[ObjectInfo], placement_tools.ModelExtent | None]


class RegularityMetrics(TypedDict):
    straight_edge_ratio: float
    regular_arc_ratio: float
    object_row_count: int
    straight_band_slope_count: int


class RegularityResult(TypedDict):
    findings: list[Finding]
    metrics: RegularityMetrics
    symmetry: SymmetryResult | None


def _location(points: np.ndarray) -> FindingLocation:
    return {"start_world_units": points[0].tolist(), "end_world_units": points[-1].tolist(),
            "bounding_box_world_units": [points.min(axis=0).tolist(), points.max(axis=0).tolist()]}


def _smooth_plane(plane: np.ndarray) -> np.ndarray:
    weights: np.ndarray = np.asarray(SMOOTH_KERNEL_WEIGHTS, dtype=float)
    weights /= weights.sum()
    radius_cells: int = len(weights) // 2
    smoothed: np.ndarray = plane.astype(float)
    for axis in (0, 1):
        padding: list[tuple[int, int]] = [(0, 0), (0, 0)]
        padding[axis] = (radius_cells, radius_cells)
        padded: np.ndarray = np.pad(smoothed, padding, mode="edge")
        smoothed = np.apply_along_axis(lambda values: np.convolve(values, weights, mode="valid"), axis, padded)
    return smoothed


def _interior_paths(points: np.ndarray, extent: np.ndarray, cell: float) -> Iterator[np.ndarray]:
    # Terrain rims are rectangular by construction, not evidence about the layout.
    interior: np.ndarray = np.all((points > cell * TERRAIN_RIM_CELLS) &
                                 (points < extent - cell * TERRAIN_RIM_CELLS), axis=1)
    changes: np.ndarray = np.flatnonzero(np.diff(np.r_[False, interior, False]))
    for start, end in changes.reshape(-1, XY_DIMENSIONS):
        if end - start >= MIN_POLYLINE_POINTS:
            yield points[start:end]


def _simplify_indices(points: np.ndarray, tolerance: float) -> list[int]:
    retained: set[int] = {0, len(points) - 1}
    pending: list[tuple[int, int]] = [(0, len(points) - 1)]
    while pending:
        start, end = pending.pop()
        direction: np.ndarray = points[end] - points[start]
        length: float = float(np.linalg.norm(direction))
        offsets: np.ndarray = points[start:end + 1] - points[start]
        distances: np.ndarray = (np.abs(offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0]) / length
                                 if length else np.linalg.norm(offsets, axis=1))
        split: int = start + int(np.argmax(distances))
        if distances[split - start] > tolerance:
            retained.add(split)
            pending.extend(((start, split), (split, end)))
    return sorted(retained)


def _fit_arc(points: np.ndarray, side: float, layer: str, *,
             max_residual_ratio: float = MAX_ELLIPSE_RESIDUAL_RATIO) -> Finding | None:
    if len(points) < MIN_ARC_POINTS:
        return None
    origin: np.ndarray = points.mean(axis=0)
    normalized: np.ndarray = (points - origin) / side
    horizontal: np.ndarray = normalized[:, 0]
    vertical: np.ndarray = normalized[:, 1]
    design: np.ndarray = np.column_stack((horizontal**2, horizontal * vertical, vertical**2, horizontal, vertical))
    coefficients: np.ndarray = np.linalg.lstsq(design, np.ones(len(points)), rcond=None)[0]
    quadratic: np.ndarray = np.array([[coefficients[0], coefficients[1] / 2],
                                     [coefficients[1] / 2, coefficients[2]]])
    eigenvalues: np.ndarray
    axes: np.ndarray
    eigenvalues, axes = np.linalg.eigh(quadratic)
    # A near-degenerate conic is a line, which the straight-edge test already covers;
    # solving it raises a singular-matrix error on nearly straight shipped boundaries.
    if eigenvalues.min() <= eigenvalues.max() * MIN_CONIC_EIGENVALUE_RATIO:
        return None
    centre: np.ndarray = -np.linalg.solve(quadratic, coefficients[-XY_DIMENSIONS:]) / 2
    radii: np.ndarray = np.sqrt((1 + centre @ quadratic @ centre) / eigenvalues)
    if radii.min() / radii.max() < MIN_ELLIPSE_AXIS_RATIO or radii.max() > MAX_ELLIPSE_RADIUS_SIDE_RATIO:
        return None
    radial: np.ndarray = ((normalized - centre) @ axes) / radii
    residual: float = float(np.sqrt(np.mean((np.linalg.norm(radial, axis=1) - 1)**2)))
    phases: np.ndarray = np.unwrap(np.arctan2(radial[:, 1], radial[:, 0]))
    angle: float = float(np.ptp(phases))
    length: float = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    if residual > max_residual_ratio or angle < MIN_ARC_ANGLE_RADIANS:
        return None
    if length < side * MIN_ARC_LENGTH_SIDE_RATIO:
        return None
    location: FindingLocation = {**_location(points), "centre_world_units": (origin + centre * side).tolist(),
        "radii_world_units": (radii * side).tolist(), "axis_directions": axes.tolist()}
    return Finding(kind="regular_arc", layer=layer, location=location,
        size={"length_world_units": length, "arc_angle_radians": angle, "residual_ratio": residual},
        hint="Wander this road with carve_path meander, or break this shoreline with paint_texture edge_roughness.")


def _find_polyline_shapes(points: np.ndarray, side: float, cell: float, layer: str) -> list[Finding]:
    findings: list[Finding] = []
    tolerance: float = max(side * STRAIGHT_RESIDUAL_SIDE_RATIO, cell * RASTER_TOLERANCE_CELLS)
    indices: list[int] = _simplify_indices(points, tolerance)
    for start, end in zip(indices, indices[1:]):
        length: float = float(np.linalg.norm(points[end] - points[start]))
        if length >= side * MIN_STRAIGHT_LENGTH_SIDE_RATIO:
            findings.append(Finding(kind="straight_edge", layer=layer, location=_location(points[start:end + 1]),
                size={"length_world_units": length},
                hint="Wander this edge with carve_path meander or paint_texture edge_roughness; soften square cliff ends."))
    # Prefer the longest accepted arc so nested windows do not inflate the census.
    for parts in ARC_WINDOW_PARTS:
        arcs: list[Finding] = []
        for window in np.array_split(points, parts):
            arc: Finding | None = _fit_arc(window, side, layer)
            if arc is not None:
                arcs.append(arc)
        if arcs:
            findings.extend(arcs)
            break
    return findings


def smooth_closed_outline(points: np.ndarray, side: float, *,
                          smoothing_side_ratio: float = BLOB_OUTLINE_SMOOTH_SIDE_RATIO) -> np.ndarray:
    closed: np.ndarray = np.vstack((points, points[0]))
    lengths: np.ndarray = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    perimeter: float = float(lengths[-1])
    distances: np.ndarray = np.linspace(0, perimeter, BLOB_OUTLINE_SAMPLE_COUNT, endpoint=False)
    samples: np.ndarray = np.column_stack([np.interp(distances, lengths, closed[:, axis]) for axis in (0, 1)])
    radius: int = max(1, round(side * smoothing_side_ratio / perimeter * BLOB_OUTLINE_SAMPLE_COUNT * HALF_RATIO))
    smoothed: np.ndarray = np.mean([np.roll(samples, shift, axis=0) for shift in range(-radius, radius + 1)], axis=0)
    return np.vstack((smoothed, smoothed[0]))


def calculate_polygon_area(points: np.ndarray) -> float:
    return float(abs(np.sum(points[:, 0] * np.roll(points[:, 1], -1) -
                            points[:, 1] * np.roll(points[:, 0], -1))) * HALF_RATIO)


def _build_convex_half(ordered: list[tuple[float, float]]) -> list[tuple[float, float]]:
    hull: list[tuple[float, float]] = []
    for point in ordered:
        while len(hull) >= XY_DIMENSIONS:
            first: np.ndarray = np.asarray(hull[-1]) - hull[-XY_DIMENSIONS]
            second: np.ndarray = np.asarray(point) - hull[-1]
            if first[0] * second[1] - first[1] * second[0] > 0:
                break
            hull.pop()
        hull.append(point)
    return hull[:-1]


def calculate_polygon_convexity(points: np.ndarray) -> float:
    ordered: list[tuple[float, float]] = sorted(set(map(tuple, points.tolist())))
    # A monotone hull avoids adding a geometry dependency for a single area ratio.
    hull: list[tuple[float, float]] = _build_convex_half(ordered) + _build_convex_half(ordered[::-1])
    hull_area: float = calculate_polygon_area(np.asarray(hull)) if len(hull) >= MIN_POLYLINE_POINTS else 0.0
    return calculate_polygon_area(points) / hull_area if hull_area else 0.0


def _find_convex_blob(points: np.ndarray, extent: np.ndarray, layer: str) -> Finding | None:
    if not np.array_equal(points[0], points[-1]):
        return None
    area_ratio: float = calculate_polygon_area(points) / float(np.prod(extent))
    if area_ratio < MIN_BLOB_AREA_MAP_RATIO:
        return None
    points = smooth_closed_outline(points, float(extent.min()))
    convexity: float = calculate_polygon_convexity(points)
    if convexity < MIN_BLOB_CONVEXITY_RATIO:
        return None
    ellipse: Finding | None = _fit_arc(points, float(extent.min()), layer,
                                      max_residual_ratio=MAX_BLOB_ELLIPSE_RESIDUAL_RATIO)
    if ellipse is None:
        return None
    radii: list[float] = ellipse["location"]["radii_world_units"]
    axis_ratio: float = min(radii) / max(radii)
    if not MIN_BLOB_AXIS_RATIO <= axis_ratio <= MAX_BLOB_AXIS_RATIO:
        return None
    return Finding(kind="convex_blob", layer=layer, location=ellipse["location"],
        size={"area_map_ratio": area_ratio, "convexity_ratio": convexity,
              "axis_ratio": axis_ratio, "residual_ratio": ellipse["size"]["residual_ratio"]},
        hint="This reads as an oval or lozenge; give it notches, lobes or an asymmetric outline.")


@dataclass(frozen=True)
class ElongatedRegion:
    length_world_units: float
    width_world_units: float
    length_width_ratio: float
    rectangle_fill_ratio: float
    axis: np.ndarray


def measure_elongated_region(points: np.ndarray, side_world_units: float) -> ElongatedRegion:
    # Equal perimeter samples keep uneven polygon corner spacing from rotating the axes.
    samples: np.ndarray = smooth_closed_outline(points, side_world_units, smoothing_side_ratio=0.0)[:-1]
    offsets: np.ndarray = samples - samples.mean(axis=0)
    axes: np.ndarray = np.linalg.svd(offsets, full_matrices=False)[2]
    spans: np.ndarray = np.ptp((points - samples.mean(axis=0)) @ axes.T, axis=0)
    long_axis: int = int(np.argmax(spans))
    length: float = float(spans.max())
    width: float = float(spans.min())
    return ElongatedRegion(length, width, length / width if width else 0.0,
        calculate_polygon_area(points) / (length * width) if width else 0.0, axes[long_axis])


def is_elongated_region(region: ElongatedRegion, side_world_units: float) -> bool:
    is_long_thin: bool = (region.length_width_ratio >= MIN_ELONGATED_LENGTH_WIDTH_RATIO and
        region.length_world_units >= side_world_units * MIN_ELONGATED_LENGTH_SIDE_RATIO)
    return is_long_thin and region.rectangle_fill_ratio >= MIN_ELONGATED_RECTANGLE_FILL_RATIO


def _find_elongated_band(points: np.ndarray, side: float, layer: str) -> Finding | None:
    if not np.array_equal(points[0], points[-1]):
        return None
    region: ElongatedRegion = measure_elongated_region(points, side)
    if not is_elongated_region(region, side):
        return None
    return Finding(kind="elongated_band", layer=layer,
        location={**_location(points), "axis_directions": [region.axis.tolist()]},
        size={"length_world_units": region.length_world_units, "width_world_units": region.width_world_units,
              "length_width_ratio": region.length_width_ratio, "rectangle_fill_ratio": region.rectangle_fill_ratio},
        hint=ELONGATED_BAND_HINT)


def _band_axes_are_parallel(first: Finding, second: Finding) -> bool:
    first_axis: np.ndarray = np.asarray(first["location"]["axis_directions"][0])
    second_axis: np.ndarray = np.asarray(second["location"]["axis_directions"][0])
    return bool(abs(first_axis @ second_axis) >= np.cos(np.deg2rad(PARALLEL_BAND_ANGLE_TOLERANCE_DEGREES)))


def _band_regions_overlap(first: Finding, second: Finding) -> bool:
    if not _band_axes_are_parallel(first, second):
        return False
    first_box: np.ndarray = np.asarray(first["location"]["bounding_box_world_units"])
    second_box: np.ndarray = np.asarray(second["location"]["bounding_box_world_units"])
    axis: np.ndarray = np.asarray(first["location"]["axis_directions"][0])
    centre_offset: np.ndarray = second_box.mean(axis=0) - first_box.mean(axis=0)
    across_distance: float = float(abs(centre_offset[0] * axis[1] - centre_offset[1] * axis[0]))
    # Separate diagonal bands can have almost identical axis-aligned boxes.
    smaller_width: float = min(first["size"]["width_world_units"], second["size"]["width_world_units"])
    if across_distance > smaller_width * HALF_RATIO:
        return False
    intersection: float = float(np.prod(np.maximum(0, np.minimum(first_box[1], second_box[1]) -
                                                   np.maximum(first_box[0], second_box[0]))))
    smaller_area: float = min(float(np.prod(first_box[1] - first_box[0])),
                              float(np.prod(second_box[1] - second_box[0])))
    return intersection >= smaller_area * MIN_BAND_DUPLICATE_OVERLAP_RATIO


def _group_elongated_bands(candidates: list[Finding]) -> list[Finding]:
    # One hill can cross multiple contour heights; retain its longest outline only.
    unique: list[Finding] = []
    for candidate in sorted(candidates, key=lambda item: -item["size"]["length_world_units"]):
        if not any(_band_regions_overlap(candidate, other) for other in unique):
            unique.append(candidate)
    findings: list[Finding] = []
    while unique:
        first: Finding = unique.pop(0)
        parallel: list[Finding] = [other for other in unique if _band_axes_are_parallel(first, other)]
        if not parallel:
            findings.append(first)
            continue
        members: list[Finding] = [first, *parallel]
        unique = [other for other in unique if not any(other is member for member in parallel)]
        boxes: np.ndarray = np.asarray([member["location"]["bounding_box_world_units"] for member in members])
        findings.append(Finding(kind="parallel_bands", layer="heights",
            location=_location(boxes.reshape(-1, XY_DIMENSIONS)), size={"count": len(members)},
            members=members, hint=ELONGATED_BAND_HINT))
    return findings


def _measure_band(centres: np.ndarray, widths: np.ndarray, side: float, layer: str) -> Finding | None:
    offsets: np.ndarray = centres - centres.mean(axis=0)
    axes: np.ndarray = np.linalg.svd(offsets, full_matrices=False)[2]
    along: np.ndarray = offsets @ axes[0]
    length: float = float(np.ptp(along))
    if length < side * MIN_BAND_LENGTH_SIDE_RATIO:
        return None
    residual: float = float(np.max(np.abs(offsets @ axes[1]))) / length
    if residual > MAX_BAND_DEVIATION_LENGTH_RATIO:
        return None
    return Finding(kind="straight_band", layer=layer, location=_location(centres),
        size={"length_world_units": length, "width_world_units": float(np.median(widths)),
              "residual_ratio": residual},
        hint="This lane reads ruler straight; add substantial bends to its centreline, not just small edge wiggles.")


def _trace_band_centres(coverage: np.ndarray, cell: np.ndarray, side: float,
                        check: Callable[[], None]) -> list[list[tuple[float, float, float]]]:
    tracks: list[list[tuple[float, float, float]]] = []
    for column in range(coverage.shape[1]):
        check()
        changes: np.ndarray = np.flatnonzero(np.diff(np.r_[False, coverage[:, column], False]))
        for start, end in changes.reshape(-1, XY_DIMENSIONS):
            width: float = float((end - start) * cell[1])
            if not side * MIN_BAND_WIDTH_SIDE_RATIO <= width <= side * MAX_BAND_WIDTH_SIDE_RATIO:
                continue
            centre: float = float((start + end - 1) * HALF_RATIO * cell[1])
            if start <= TERRAIN_RIM_CELLS or end >= coverage.shape[0] - TERRAIN_RIM_CELLS:
                continue
            position: float = float(column * cell[0])
            candidates: list[list[tuple[float, float, float]]] = [track for track in tracks
                if 0 < position - track[-1][0] <= side * MAX_BAND_GAP_SIDE_RATIO
                and abs(centre - track[-1][1]) <= side * MAX_BAND_GAP_SIDE_RATIO]
            if candidates:
                track: list[tuple[float, float, float]] = min(candidates, key=lambda item: abs(centre - item[-1][1]))
                track.append((position, centre, width))
            else:
                tracks.append([(position, centre, width)])
    return tracks


def _find_straight_bands(plane: np.ndarray, scale: np.ndarray, side: float,
                         layer: str, check: Callable[[], None]) -> list[Finding]:
    findings: list[Finding] = []
    for transposed in (False, True):
        coverage: np.ndarray = plane.T if transposed else plane
        cell: np.ndarray = scale[::-1] if transposed else scale
        tracks: list[list[tuple[float, float, float]]] = _trace_band_centres(coverage, cell, side, check)
        for track in tracks:
            samples: np.ndarray = np.asarray(track)
            span: float = float(samples[-1, 0] - samples[0, 0])
            if span < side * MIN_BAND_LENGTH_SIDE_RATIO / np.sqrt(XY_DIMENSIONS):
                continue
            if len(samples) * cell[0] / span < MIN_BAND_COVERAGE_RATIO:
                continue
            centres: np.ndarray = samples[:, :XY_DIMENSIONS]
            if transposed:
                centres = centres[:, ::-1]
            finding: Finding | None = _measure_band(centres, samples[:, XY_DIMENSIONS], side, layer)
            if finding is not None:
                findings.append(finding)
    return findings


def _claim_object_rows(points: np.ndarray, offsets: np.ndarray, direction: np.ndarray,
                       tolerance: float, type_crc: int, used: set[int]) -> list[Finding]:
    perpendicular: np.ndarray = np.abs(offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0])
    members: np.ndarray = np.flatnonzero(perpendicular <= tolerance)
    members = members[np.argsort(offsets[members] @ direction)]
    gaps: np.ndarray = np.diff(offsets[members] @ direction)
    if len(gaps) < MIN_OBJECT_ROW_COUNT - 1:
        return []
    spacing: float = float(np.median(gaps))
    breaks: np.ndarray = np.flatnonzero(np.abs(gaps - spacing) > spacing * OBJECT_SPACING_TOLERANCE_RATIO) + 1
    findings: list[Finding] = []
    for run in np.split(members, breaks):
        if len(run) < MIN_OBJECT_ROW_COUNT or used.intersection(run.tolist()):
            continue
        used.update(run.tolist())
        findings.append(Finding(kind="object_row", layer="objects",
            location={**_location(points[run]), "type_crc": int(type_crc)},
            size={"count": len(run), "spacing_world_units": spacing,
                  "length_world_units": float(np.linalg.norm(points[run[-1]] - points[run[0]]))},
            hint="Offset or vary these objects; vary spacing and mix compatible prop types."))
    return findings


def _claim_rows_from_anchor(points: np.ndarray, anchor: int, tolerance: float,
                            type_crc: int, used: set[int]) -> list[Finding]:
    offsets: np.ndarray = points - points[anchor]
    distances: np.ndarray = np.linalg.norm(offsets, axis=1)
    neighbours: np.ndarray = np.argsort(distances)[1:MAX_ROW_NEIGHBOURS + 1]
    findings: list[Finding] = []
    for neighbour in neighbours:
        if distances[neighbour] <= tolerance:
            continue
        direction: np.ndarray = offsets[neighbour] / distances[neighbour]
        findings.extend(_claim_object_rows(points, offsets, direction, tolerance, type_crc, used))
    return findings


def _find_object_rows(document: MapDocument, side: float, check_cancelled: Callable[[], None]) -> list[Finding]:
    groups: dict[int, list[tuple[float, float]]] = {}
    for placed in document.objects:
        groups.setdefault(placed.type_crc, []).append(placed.position[:XY_DIMENSIONS])
    findings: list[Finding] = []
    tolerance: float = side * OBJECT_LINE_TOLERANCE_SIDE_RATIO
    for type_crc, positions in groups.items():
        check_cancelled()
        if len(positions) < MIN_OBJECT_ROW_COUNT:
            continue
        points: np.ndarray = np.asarray(positions)
        used: set[int] = set()
        anchors: np.ndarray = np.linspace(0, len(points) - 1, min(len(points), MAX_ROW_ANCHORS), dtype=int)
        for anchor in anchors:
            check_cancelled()
            findings.extend(_claim_rows_from_anchor(points, int(anchor), tolerance, type_crc, used))
    return findings


def _describe_trace_grid(shape: tuple[int, int]) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """World extent, shorter side, sampled row and column indices, and world spacing of the traced grid."""
    height: int
    width: int
    height, width = shape
    extent: np.ndarray = np.array([width - 1, height - 1]) * GRID_SPACING_WORLD_UNITS
    row_indices: np.ndarray = np.linspace(0, height - 1, min(height, MAX_TRACE_SIDE_VERTICES), dtype=int)
    column_indices: np.ndarray = np.linspace(0, width - 1, min(width, MAX_TRACE_SIDE_VERTICES), dtype=int)
    scale: np.ndarray = extent / [len(column_indices) - 1, len(row_indices) - 1]
    return extent, float(extent.min()), row_indices, column_indices, scale


def _find_plane_shapes(layer: str, plane: np.ndarray, scale: np.ndarray, side: float, extent: np.ndarray,
                       check: Callable[[], None]) -> tuple[list[Finding], list[Finding]]:
    """Shapes traced on one coverage plane, plus elongated-band candidates that still need grouping."""
    check()
    findings: list[Finding] = _find_straight_bands(plane, scale, side, layer, check)
    elongated_bands: list[Finding] = []
    for points in trace_boundaries(plane.astype(np.int32)):
        check()
        if len(points) * float(scale.max()) < side * MIN_STRAIGHT_LENGTH_SIDE_RATIO:
            continue
        # Vertex interfaces terminate at the terrain edge, not half a cell outside it.
        world_points: np.ndarray = np.clip(points * scale, 0, extent)
        is_interior: bool = bool(np.all((world_points > scale * TERRAIN_RIM_CELLS) &
                                        (world_points < extent - scale * TERRAIN_RIM_CELLS)))
        if is_interior and layer.startswith("heights:"):
            band: Finding | None = _find_elongated_band(world_points, side, layer)
            if band is not None:
                elongated_bands.append(band)
        blob: Finding | None = _find_convex_blob(world_points, extent, layer) if is_interior else None
        if blob is not None:
            findings.append(blob)
        for interior_points in _interior_paths(world_points, extent, float(scale.max())):
            findings.extend(_find_polyline_shapes(interior_points, side, float(scale.max()), layer))
    return findings, elongated_bands


def find_height_contour_shapes(heights_world: np.ndarray,
                               check_cancelled: Callable[[], None] | None = None) -> list[Finding]:
    """Straight edges, arcs, blobs and bands traced on the height contours, exactly as find_regular_shapes reports them.

    frame_map runs this on trial terrain so it never writes a frame that find_regular_shapes would flag.
    """
    check: Callable[[], None] = check_cancelled if check_cancelled is not None else _keep_running
    extent: np.ndarray
    side: float
    row_indices: np.ndarray
    column_indices: np.ndarray
    scale: np.ndarray
    extent, side, row_indices, column_indices, scale = _describe_trace_grid(heights_world.shape)
    sampled_heights: np.ndarray = _smooth_plane(heights_world[np.ix_(row_indices, column_indices)])
    findings: list[Finding] = []
    elongated_bands: list[Finding] = []
    for level in HEIGHT_CONTOUR_LEVELS_WORLD_UNITS:
        plane: np.ndarray = (sampled_heights >= level).astype(np.int8)
        plane_findings: list[Finding]
        plane_bands: list[Finding]
        plane_findings, plane_bands = _find_plane_shapes(f"heights:{level:g}", plane, scale, side, extent, check)
        findings.extend(plane_findings)
        elongated_bands.extend(plane_bands)
    findings.extend(_group_elongated_bands(elongated_bands))
    return findings


def built_texture_mask(document: MapDocument,
                       families: tuple[str, ...] = BUILT_TEXTURE_NAME_FAMILIES) -> np.ndarray:
    # Frame trials (tools_frame.HeightsView) and terrain-only test documents carry no texture names.
    slots: list[int] = [slot for slot, name in enumerate(getattr(document, "layer_names", ()))
        if any(family in name.casefold() for family in families)]
    return np.isin(document.layers, slots) if slots else np.zeros(document.heights.shape, dtype=bool)


def _read_plate_outlines(document: MapDocument) -> list[np.ndarray]:
    serialized: str = dict(getattr(getattr(document, "sidecar", None), "extra", ())).get(BASE_PLATE_AREAS_KEY, "[]")
    return [np.asarray(polygon, dtype=float) for polygon in json.loads(serialized)]


def _slope_band_exemption_mask(document: MapDocument) -> np.ndarray:
    exempt: np.ndarray = _district_geometry_mask(document)
    # a recorded base plate is pavement on open ground, not a terrace, so its edge steps stay visible.
    # Other pavement keeps the exemption: Hypori's factory terraces have no district record and gain nine bands without it.
    built: np.ndarray = built_texture_mask(document, BUILT_TEXTURE_NAME_FAMILIES + SLOPE_BAND_BUILT_PROP_NAME_FAMILIES)
    for outline in _read_plate_outlines(document):
        built &= ~masking.polygon_plane(tuple(map(tuple, outline)), built.shape)
    radius_cells: int = round(BUILT_TERRACE_RADIUS_WORLD_UNITS / GRID_SPACING_WORLD_UNITS)
    # A local square dilation includes cliff faces immediately beside paved terraces, not entire cities.
    for axis in (0, 1):
        padding: list[tuple[int, int]] = [(0, 0), (0, 0)]
        padding[axis] = (radius_cells, radius_cells)
        padded: np.ndarray = np.pad(built, padding)
        built = np.logical_or.reduce(np.lib.stride_tricks.sliding_window_view(
            padded, radius_cells * 2 + 1, axis=axis), axis=-1)
    exempt |= built
    return exempt


def _split_line_runs(line: np.ndarray, allowed_line: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) indices of each run of occupied cells along one line; a run splits where a gap passes
    SLOPE_BAND_MAX_GAP_CELLS or a disallowed cell lies between."""
    occupied: np.ndarray = np.flatnonzero(line)
    if not occupied.size:
        return []
    blocked_prefix: np.ndarray = np.cumsum(~allowed_line)
    crosses_exemption: np.ndarray = blocked_prefix[occupied[1:]] > blocked_prefix[occupied[:-1]]
    splits: np.ndarray = np.flatnonzero((np.diff(occupied) > SLOPE_BAND_MAX_GAP_CELLS + 1) | crosses_exemption) + 1
    return [(int(run[0]), int(run[-1])) for run in np.split(occupied, splits)]


def _build_line_run_finding(line_index: int, start: int, end: int, transpose: bool) -> Finding:
    points: np.ndarray = np.array([[start, line_index], [end, line_index]], dtype=float)
    if transpose:
        points = points[:, ::-1]
    return Finding(kind="straight_band", layer="slopes", location=_location(points * GRID_SPACING_WORLD_UNITS),
                   size={"length_world_units": (end - start) * GRID_SPACING_WORLD_UNITS}, hint=SLOPE_BAND_HINT)


def _find_axis_slope_runs(mask: np.ndarray, allowed: np.ndarray, transpose: bool,
                          minimum_length_world_units: float, check: Callable[[], None]) -> list[Finding]:
    findings: list[Finding] = []
    line_index: int
    line: np.ndarray
    for line_index, line in enumerate(mask):
        check()
        for start, end in _split_line_runs(line, allowed[line_index]):
            if (end - start) * GRID_SPACING_WORLD_UNITS >= minimum_length_world_units:
                findings.append(_build_line_run_finding(line_index, start, end, transpose))
    return findings


def _find_bounds_face_runs(mask: np.ndarray, allowed: np.ndarray, bound_lines: tuple[int, int], span: slice,
                           transpose: bool, minimum_length_world_units: float) -> list[Finding]:
    """Runs along bands of SLOPE_BAND_BOUNDS_LINES lines centred on each line within SLOPE_BAND_BOUNDS_REACH_CELLS of
    a playable bound, inside the bound's span. Neighbouring bands see the same face, so per bound only the longest run
    over each stretch is reported."""
    half_band_lines: int = SLOPE_BAND_BOUNDS_LINES // 2
    findings: list[Finding] = []
    for bound_line in bound_lines:
        candidates: list[tuple[int, int, int]] = []
        first_line: int = max(bound_line - SLOPE_BAND_BOUNDS_REACH_CELLS, 0)
        last_line: int = min(bound_line + SLOPE_BAND_BOUNDS_REACH_CELLS, mask.shape[0] - 1)
        for line_index in range(first_line, last_line + 1):
            band: slice = slice(max(line_index - half_band_lines, 0), line_index + half_band_lines + 1)
            band_allowed: np.ndarray = allowed[band].all(axis=0)
            band_line: np.ndarray = np.zeros(mask.shape[1], dtype=bool)
            band_line[span] = mask[band, span].any(axis=0) & band_allowed[span]
            candidates.extend((line_index, start, end) for start, end in _split_line_runs(band_line, band_allowed)
                              if (end - start) * GRID_SPACING_WORLD_UNITS >= minimum_length_world_units)
        reported: list[tuple[int, int]] = []
        for line_index, start, end in sorted(candidates, key=lambda run: run[2] - run[1], reverse=True):
            if any(start <= kept_end and kept_start <= end for kept_start, kept_end in reported):
                continue
            reported.append((start, end))
            findings.append(_build_line_run_finding(line_index, start, end, transpose))
    return findings


def _find_strip_slope_runs(facing: np.ndarray, allowed: np.ndarray, strike_degrees: float,
                           minimum_length_world_units: float) -> list[tuple[np.ndarray, Finding]]:
    """Runs of facing cells along strips one cell wide at strike_degrees (from +x toward +y), each with its flat cell
    indices; a run splits where a gap passes SLOPE_BAND_MAX_GAP_CELLS or a disallowed cell lies between, as
    _find_axis_slope_runs splits rows."""
    facing_cells: np.ndarray = np.flatnonzero(facing)
    if not facing_cells.size:
        return []
    blocked_cells: np.ndarray = np.flatnonzero(~allowed)
    cells: np.ndarray = np.concatenate((facing_cells, blocked_cells))
    is_blocked: np.ndarray = np.arange(len(cells)) >= len(facing_cells)
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.divmod(cells, facing.shape[1])
    strike_radians: float = float(np.radians(strike_degrees))
    along_cells: np.ndarray = columns * np.cos(strike_radians) + rows * np.sin(strike_radians)
    strips: np.ndarray = np.rint(rows * np.cos(strike_radians) - columns * np.sin(strike_radians)).astype(int)
    order: np.ndarray = np.lexsort((along_cells, strips))
    cells, is_blocked, along_cells, strips = cells[order], is_blocked[order], along_cells[order], strips[order]
    starts_run: np.ndarray = np.r_[True, (np.diff(strips) != 0)
                                   | (np.diff(along_cells) > SLOPE_BAND_MAX_GAP_CELLS + 1)
                                   | is_blocked[1:] | is_blocked[:-1]]
    run_ids: np.ndarray = np.cumsum(starts_run)[~is_blocked]
    boundaries: np.ndarray = np.flatnonzero(np.diff(run_ids)) + 1
    runs: list[tuple[np.ndarray, Finding]] = []
    run_cells: np.ndarray
    run_along_cells: np.ndarray
    for run_cells, run_along_cells in zip(np.split(cells[~is_blocked], boundaries),
                                          np.split(along_cells[~is_blocked], boundaries)):
        length_world_units: float = float(run_along_cells[-1] - run_along_cells[0]) * GRID_SPACING_WORLD_UNITS
        if length_world_units < minimum_length_world_units:
            continue
        end_rows: np.ndarray
        end_columns: np.ndarray
        end_rows, end_columns = np.divmod(run_cells[[0, -1]], facing.shape[1])
        points: np.ndarray = np.column_stack((end_columns, end_rows)).astype(float)
        runs.append((run_cells, Finding(kind="straight_band", layer="slopes",
            location=_location(points * GRID_SPACING_WORLD_UNITS),
            size={"length_world_units": length_world_units}, hint=SLOPE_BAND_HINT)))
    return runs


def _find_oblique_slope_runs(steep: np.ndarray, facing_degrees: np.ndarray, allowed: np.ndarray,
                             minimum_length_world_units: float, check: Callable[[], None]) -> list[Finding]:
    """Straight runs of walls facing between the axis windows (facing_degrees in 0..180), one finding per wall: a
    run sharing SLOPE_BAND_DUPLICATE_SHARE_RATIO of its cells with a longer one already kept is dropped."""
    quadrant_headings: np.ndarray = np.arange(SLOPE_BAND_AXIS_TOLERANCE_DEGREES + SLOPE_BAND_OBLIQUE_HEADING_STEP_DEGREES,
                                              RIGHT_ANGLE_DEGREES - SLOPE_BAND_AXIS_TOLERANCE_DEGREES,
                                              SLOPE_BAND_OBLIQUE_HEADING_STEP_DEGREES)
    runs: list[tuple[np.ndarray, Finding]] = []
    facing_heading: float
    for facing_heading in np.concatenate((quadrant_headings, quadrant_headings + RIGHT_ANGLE_DEGREES)).tolist():
        check()
        offset_degrees: np.ndarray = np.abs((facing_degrees - facing_heading + RIGHT_ANGLE_DEGREES)
                                            % HALF_TURN_DEGREES - RIGHT_ANGLE_DEGREES)
        facing: np.ndarray = steep & allowed & (offset_degrees <= SLOPE_BAND_OBLIQUE_FACING_TOLERANCE_DEGREES)
        runs.extend(_find_strip_slope_runs(facing, allowed, facing_heading + RIGHT_ANGLE_DEGREES,
                                           minimum_length_world_units))
    runs.sort(key=lambda run: -run[1]["size"]["length_world_units"])
    claimed: np.ndarray = np.zeros(steep.size, dtype=bool)
    findings: list[Finding] = []
    for cells, finding in runs:
        if claimed[cells].mean() >= SLOPE_BAND_DUPLICATE_SHARE_RATIO:
            continue
        claimed[cells] = True
        findings.append(finding)
    return findings


def find_slope_straight_bands(document: MapDocument,
                             check: Callable[[], None] | None = None) -> list[Finding]:
    world: np.ndarray = document.heights.astype(float) * document.height_scale
    if min(world.shape) < XY_DIMENSIONS:
        return []
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(world, GRID_SPACING_WORLD_UNITS)
    steep: np.ndarray = np.degrees(np.arctan(np.hypot(gradient_x, gradient_y))) > SLOPE_BAND_MIN_SLOPE_DEGREES
    angle: np.ndarray = np.degrees(np.arctan2(np.abs(gradient_y), np.abs(gradient_x)))
    not_exempt: np.ndarray = ~_slope_band_exemption_mask(document)
    # Terrain-only test documents have no playable bounds; the whole grid is then searched as play area.
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = (
        document.playable_bounds() if hasattr(document, "playable_bounds") else None)
    inside: np.ndarray = np.ones(world.shape, dtype=bool)
    if bounds is not None:
        rows: np.ndarray
        columns: np.ndarray
        rows, columns = np.indices(world.shape) * GRID_SPACING_WORLD_UNITS
        inside = ((columns >= bounds[0][0]) & (columns <= bounds[1][0])
                  & (rows >= bounds[0][1]) & (rows <= bounds[1][1]))
    allowed: np.ndarray = not_exempt & inside
    check_running: Callable[[], None] = check if check is not None else _keep_running
    x_facing: np.ndarray = steep & (angle < SLOPE_BAND_AXIS_TOLERANCE_DEGREES)
    y_facing: np.ndarray = steep & (angle > RIGHT_ANGLE_DEGREES - SLOPE_BAND_AXIS_TOLERANCE_DEGREES)
    minimum_length: float = max(SLOPE_BAND_MIN_LENGTH_WORLD_UNITS,
        (min(world.shape) - 1) * GRID_SPACING_WORLD_UNITS * SLOPE_BAND_MIN_LENGTH_SIDE_RATIO)
    oblique_minimum_length: float = max(SLOPE_BAND_MIN_LENGTH_WORLD_UNITS,
        (min(world.shape) - 1) * GRID_SPACING_WORLD_UNITS * SLOPE_BAND_OBLIQUE_MIN_LENGTH_SIDE_RATIO)
    facing_degrees: np.ndarray = np.degrees(np.arctan2(gradient_y, gradient_x)) % HALF_TURN_DEGREES
    findings: list[Finding] = (
        _find_axis_slope_runs((x_facing & allowed).T, allowed.T, True, minimum_length, check_running)
        + _find_axis_slope_runs(y_facing & allowed, allowed, False, minimum_length, check_running)
        + _find_oblique_slope_runs(steep, facing_degrees, allowed, oblique_minimum_length, check_running))
    if bounds is None or not inside.any():
        return _hint_frame_held_bands(document, findings)
    border: np.ndarray = not_exempt & ~inside & _build_map_edge_margin_mask(world.shape)
    findings += (_find_axis_slope_runs((x_facing & border).T, border.T, True, minimum_length, check_running)
                 + _find_axis_slope_runs(y_facing & border, border, False, minimum_length, check_running))
    inside_rows: np.ndarray = np.flatnonzero(inside.any(axis=1))
    inside_columns: np.ndarray = np.flatnonzero(inside.any(axis=0))
    row_span: slice = slice(int(inside_rows[0]), int(inside_rows[-1]) + 1)
    column_span: slice = slice(int(inside_columns[0]), int(inside_columns[-1]) + 1)
    bounds_minimum_length: float = min(minimum_length, SLOPE_BAND_BOUNDS_MIN_LENGTH_WORLD_UNITS)
    return _hint_frame_held_bands(document, findings
            + _find_bounds_face_runs(x_facing.T, not_exempt.T, (column_span.start, column_span.stop - 1), row_span,
                                     True, bounds_minimum_length)
            + _find_bounds_face_runs(y_facing, not_exempt, (row_span.start, row_span.stop - 1), column_span,
                                     False, bounds_minimum_length))


def _hint_frame_held_bands(document: MapDocument, findings: list[Finding]) -> list[Finding]:
    """The findings with SLOPE_BAND_FRAME_HINT on each band whose cells lie mostly in the recorded frame_map
    footprint, which relief tools hold. Frame trials (tools_frame.HeightsView) carry no sidecar and no footprint."""
    if not findings or getattr(document, "sidecar", None) is None:
        return findings
    from .tools_frame import read_frame_footprint  # deferred: tools_frame imports this module
    footprint: np.ndarray = read_frame_footprint(document)
    if not footprint.any():
        return findings
    hinted: list[Finding] = []
    for finding in findings:
        start_cell: np.ndarray = np.asarray(finding["location"]["start_world_units"]) / GRID_SPACING_WORLD_UNITS
        end_cell: np.ndarray = np.asarray(finding["location"]["end_world_units"]) / GRID_SPACING_WORLD_UNITS
        sample_count: int = int(np.ceil(np.abs(end_cell - start_cell).max())) + 1
        columns: np.ndarray = np.rint(np.linspace(start_cell[0], end_cell[0], sample_count)).astype(int)
        rows: np.ndarray = np.rint(np.linspace(start_cell[1], end_cell[1], sample_count)).astype(int)
        is_frame_held: bool = footprint[rows, columns].mean() > SLOPE_BAND_FRAME_HELD_MIN_RATIO
        hinted.append({**finding, "hint": SLOPE_BAND_FRAME_HINT} if is_frame_held else finding)
    return hinted


def _build_map_edge_margin_mask(shape: tuple[int, int]) -> np.ndarray:
    """Every cell at least SLOPE_BAND_MAP_EDGE_MARGIN_CELLS from the map edge."""
    kept: np.ndarray = np.zeros(shape, dtype=bool)
    margin: int = SLOPE_BAND_MAP_EDGE_MARGIN_CELLS
    kept[margin:shape[0] - margin, margin:shape[1] - margin] = True
    return kept


def _label_components(mask: np.ndarray) -> Iterator[np.ndarray]:
    """(row, column) cells of each 4-connected component; numpy has no labeller and scipy is not a dependency."""
    seen: np.ndarray = np.zeros(mask.shape, dtype=bool)
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        pending: list[tuple[int, int]] = [start]
        cells: list[tuple[int, int]] = []
        while pending:
            row, column = pending.pop()
            cells.append((row, column))
            unvisited: list[tuple[int, int]] = [neighbour for neighbour in
                ((row + 1, column), (row - 1, column), (row, column + 1), (row, column - 1))
                if 0 <= neighbour[0] < mask.shape[0] and 0 <= neighbour[1] < mask.shape[1]
                and mask[neighbour] and not seen[neighbour]]
            for neighbour in unvisited:
                seen[neighbour] = True
            pending.extend(unvisited)
        yield np.asarray(cells)


def measure_axis_straight_share(outlines: list[np.ndarray], tolerance_world_units: float) -> float:
    """Share of the outline length on long straight sides that follow one pair of perpendicular axes."""
    total_length: float = 0.0
    side_vectors: list[np.ndarray] = []
    for points in outlines:
        total_length += float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        indices: list[int] = _simplify_indices(points, tolerance_world_units)
        side_vectors.extend(points[end] - points[start] for start, end in zip(indices, indices[1:]))
    sides: np.ndarray = np.asarray(side_vectors).reshape(-1, XY_DIMENSIONS)
    lengths: np.ndarray = np.linalg.norm(sides, axis=1)
    is_long: np.ndarray = lengths >= RECT_MIN_SIDE_WORLD_UNITS
    if not total_length or not np.any(is_long):
        return 0.0
    angles_degrees: np.ndarray = np.degrees(np.arctan2(sides[is_long, 1], sides[is_long, 0])) % RIGHT_ANGLE_DEGREES
    best_length: float = 0.0
    for axis_degrees in np.arange(0.0, RIGHT_ANGLE_DEGREES, RECT_AXIS_SEARCH_STEP_DEGREES):
        offsets_degrees: np.ndarray = np.abs((angles_degrees - axis_degrees + RIGHT_ANGLE_HALF_DEGREES)
                                             % RIGHT_ANGLE_DEGREES - RIGHT_ANGLE_HALF_DEGREES)
        best_length = max(best_length, float(lengths[is_long][offsets_degrees <= RECT_AXIS_TOLERANCE_DEGREES].sum()))
    return best_length / total_length


def _find_rectangular_patch(outlines: list[np.ndarray], area_world_units: float, map_area_world_units: float,
                               tolerance_world_units: float, layer: str) -> Finding | None:
    if area_world_units < map_area_world_units * RECT_MIN_AREA_MAP_RATIO:
        return None
    points: np.ndarray = np.vstack(outlines)
    box_size: np.ndarray = np.ptp(points, axis=0)
    fill_ratio: float = area_world_units / float(np.prod(box_size)) if np.all(box_size) else 0.0
    if fill_ratio < RECT_MIN_FILL_RATIO:
        return None
    straight_share_ratio: float = measure_axis_straight_share(outlines, tolerance_world_units)
    if straight_share_ratio < RECT_MIN_STRAIGHT_SHARE_RATIO:
        return None
    return Finding(kind="rectangular_patch", layer=layer, location=_location(points),
        size={"area_map_ratio": area_world_units / map_area_world_units, "rectangle_fill_ratio": fill_ratio,
              "straight_share_ratio": straight_share_ratio, "width_world_units": float(box_size[0]),
              "height_world_units": float(box_size[1])}, hint=RECTANGULAR_PATCH_HINT)


def _find_rectangular_plates(document: MapDocument, district_mask: np.ndarray, map_area_world_units: float) -> list[Finding]:
    """Recorded base plate outlines, whatever their texture; stock maps record none."""
    findings: list[Finding] = []
    for corners in _read_plate_outlines(document):
        plate_cells: np.ndarray = masking.polygon_plane(tuple(map(tuple, corners)), district_mask.shape)
        # Urban bases inside a build_district area sit on intentional street-block pavement.
        if plate_cells.any() and np.mean(district_mask[plate_cells]) > HALF_RATIO:
            continue
        finding: Finding | None = _find_rectangular_patch([np.vstack((corners, corners[0]))],
            calculate_polygon_area(corners), map_area_world_units, RECT_SIDE_TOLERANCE_WORLD_UNITS, "base_plates")
        if finding is not None:
            findings.append(finding)
    return findings


def _find_rectangular_texture_patches(document: MapDocument, slot_planes: dict[int, np.ndarray],
                                      scale: np.ndarray, district_mask: np.ndarray, extent: np.ndarray,
                                      check: Callable[[], None]) -> list[Finding]:
    """Large single-texture patches with square sides inside the playable area, outside districts.

    Built pavement slots are skipped: shipped Bespin streets and Kamino walkways are rectangular by design, and
    the agent's pavement plates are caught through their recorded outlines instead."""
    names: tuple[str, ...] = tuple(getattr(document, "layer_names", ()))
    built_slots: set[int] = {slot for slot, name in enumerate(names)
                             if any(family in name.casefold() for family in BUILT_TEXTURE_NAME_FAMILIES)}
    shape: tuple[int, int] = district_mask.shape
    playable: np.ndarray = np.ones(shape, dtype=bool)
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = (
        document.playable_bounds() if hasattr(document, "playable_bounds") else None)
    if bounds is not None:
        rows: np.ndarray
        columns: np.ndarray
        rows, columns = np.indices(shape)
        playable = ((columns * scale[0] >= bounds[0][0]) & (columns * scale[0] <= bounds[1][0])
                    & (rows * scale[1] >= bounds[0][1]) & (rows * scale[1] <= bounds[1][1]))
    tolerance_world_units: float = max(RECT_SIDE_TOLERANCE_WORLD_UNITS, float(scale.max()) * RASTER_TOLERANCE_CELLS)
    map_area_world_units: float = float(np.prod(extent))
    findings: list[Finding] = []
    for slot, plane in slot_planes.items():
        if slot in built_slots:
            continue
        check()
        coverage: np.ndarray = plane & ~district_mask
        for cells in _label_components(coverage):
            component: np.ndarray = np.zeros(coverage.shape, dtype=bool)
            component[cells[:, 0], cells[:, 1]] = True
            is_inside_playable: bool = bool(np.all(playable[component]))
            if not is_inside_playable:
                continue
            outlines: list[np.ndarray] = [points * scale for points in trace_boundaries(component.astype(np.int32))]
            area_world_units: float = len(cells) * float(np.prod(scale))
            finding: Finding | None = _find_rectangular_patch(outlines, area_world_units, map_area_world_units,
                                                                 tolerance_world_units, "textures")
            if finding is not None:
                findings.append(finding)
    return findings


def build_model_extent_lookup(context: AgentContext) -> ModelExtentLookup | None:
    """Per-type cached visual model extents for the edge-overhang check; None without game data."""
    if context.game is None:
        return None
    game: Game = context.game
    extents: dict[int, placement_tools.ModelExtent | None] = {}

    def look_up_extent(placed: ObjectInfo) -> placement_tools.ModelExtent | None:
        if placed.type_crc not in extents:
            try:
                extents[placed.type_crc] = placement_tools.measure_model_extent(
                    game.data, game.catalogue, context.provider.type_name(placed))
            except ValueError:
                # Markers and logic objects have no visual model; an unmeasured size cannot overhang visibly.
                extents[placed.type_crc] = None
        return extents[placed.type_crc]
    return look_up_extent


def measure_edge_overhang_world(placed: ObjectInfo, extent: placement_tools.ModelExtent,
                                terrain_extent: np.ndarray) -> float:
    """How far the object's heading-rotated model box reaches past the terrain rectangle, in world units."""
    half_size: np.ndarray = np.array((extent.size_x_world, extent.size_y_world)) * HALF_RATIO
    local_corners: np.ndarray = (np.array((extent.centre_x_world, extent.centre_y_world))
                                 + half_size * np.array(((-1, -1), (1, -1), (1, 1), (-1, 1))))
    heading_radians: float = float(np.radians(placed.rotation[HEADING_ROTATION_INDEX]))
    cosine: float = float(np.cos(heading_radians))
    sine: float = float(np.sin(heading_radians))
    rotation: np.ndarray = np.array(((cosine, -sine), (sine, cosine)))
    corners: np.ndarray = local_corners @ rotation.T + np.asarray(placed.position[:XY_DIMENSIONS])
    return float(max(0.0, -corners.min(), float(np.max(corners - terrain_extent))))


def find_edge_overhangs(document: MapDocument, look_up_extent: ModelExtentLookup) -> list[Finding]:
    """One finding listing every object whose model hangs past the terrain edge, when they outnumber shipped rims."""
    terrain_extent: np.ndarray = (np.asarray(document.heights.shape[::-1]) - 1) * GRID_SPACING_WORLD_UNITS
    overhanging: list[tuple[ObjectInfo, float]] = []
    for placed in document.objects:
        position: np.ndarray = np.asarray(placed.position[:XY_DIMENSIONS])
        edge_distance_world: float = float(min(position.min(), (terrain_extent - position).min()))
        if edge_distance_world > EDGE_OVERHANG_SEARCH_WORLD_UNITS:
            continue
        extent: placement_tools.ModelExtent | None = look_up_extent(placed)
        if extent is None:
            continue
        overhang_world: float = measure_edge_overhang_world(placed, extent, terrain_extent)
        if overhang_world > 0:
            overhanging.append((placed, overhang_world))
    edge_length_world: float = float(2 * terrain_extent.sum())
    allowed_count: float = edge_length_world / WORLD_UNITS_PER_KILO * EDGE_OVERHANG_MAX_COUNT_PER_EDGE_KILO_WORLD_UNITS
    if len(overhanging) <= allowed_count:
        return []
    positions: np.ndarray = np.asarray([placed.position[:XY_DIMENSIONS] for placed, _ in overhanging], dtype=float)
    return [Finding(kind="edge_overhang", layer="objects",
        location={"bounding_box_world_units": [positions.min(axis=0).tolist(), positions.max(axis=0).tolist()]},
        size={"count": len(overhanging), "length_world_units": max(overhang for _, overhang in overhanging)},
        hint=EDGE_OVERHANG_HINT, object_ids=[placed.objectid for placed, _ in overhanging])]


def _clip_segment_to_map(start: np.ndarray, end: np.ndarray, max_world: np.ndarray) -> tuple[float, float] | None:
    """The part of the segment start-end on the map [0, max_world] as (enter, leave) shares of its length
    (Liang-Barsky); None when it lies wholly off the map."""
    step: np.ndarray = end - start
    enter_ratio: float = 0.0
    leave_ratio: float = 1.0
    for axis in range(XY_DIMENSIONS):
        for edge_distance_world, direction_world in ((start[axis], -step[axis]),
                                                     (max_world[axis] - start[axis], step[axis])):
            if direction_world == 0.0:
                if edge_distance_world < 0.0:
                    return None
                continue
            crossing_ratio: float = edge_distance_world / direction_world
            if direction_world < 0.0:
                enter_ratio = max(enter_ratio, crossing_ratio)
            else:
                leave_ratio = min(leave_ratio, crossing_ratio)
    return (enter_ratio, leave_ratio) if enter_ratio <= leave_ratio else None


def clip_course_to_map(points_world: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The longest run of the polyline that lies on the map. Stored channels run past the map edge (carve_path's edge
    overrun), and judging that overrun lengthened the chord: an earlier forest test read excursion 0.092 on a 6,715-unit chord of
    a 6,200-unit map, where the course on the map swings 0.101."""
    max_world: np.ndarray = (np.asarray(shape[::-1], dtype=np.float64) - 1) * GRID_SPACING_WORLD_UNITS
    runs: list[list[np.ndarray]] = []
    is_run_open: bool = False
    for start, end in zip(points_world[:-1], points_world[1:]):
        span: tuple[float, float] | None = _clip_segment_to_map(start, end, max_world)
        if span is None:
            is_run_open = False
            continue
        enter_ratio, leave_ratio = span
        if not is_run_open:
            runs.append([start + (end - start) * enter_ratio])
        runs[-1].append(start + (end - start) * leave_ratio)
        is_run_open = leave_ratio == 1.0
    if not runs:
        return points_world[:1]
    lengths_world: list[float] = [float(np.linalg.norm(np.diff(run, axis=0), axis=1).sum()) for run in runs]
    return np.asarray(runs[int(np.argmax(lengths_world))])


def measure_stored_channel_course(points_world: np.ndarray, shape: tuple[int, int]) -> water_profile.ChannelCourse:
    """The one course judge: a stored channel's course clipped to the map. find_straight_channels, carve_path River
    and generate_canyon all read it, so a channel is judged by the same numbers when it is cut and when it is
    reviewed."""
    return water_profile.measure_channel_course(clip_course_to_map(np.asarray(points_world, dtype=np.float64), shape))


def describe_channel_course(course: water_profile.ChannelCourse) -> FindingSize:
    """The course numbers a straight_channel finding reports, for the tools that cut channels to return as well."""
    return {"length_world_units": course.chord_world, "sinuosity_ratio": course.sinuosity_ratio,
            "excursion_chord_ratio": course.excursion_chord_ratio,
            "longest_straight_reach_world_units": course.longest_straight_reach_world,
            "max_natural_straight_reach_world_units": water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD}


def is_straight_channel_course(course: water_profile.ChannelCourse) -> bool:
    """True when a judged-length channel falls under either shipped natural floor."""
    if course.chord_world < MIN_JUDGED_CHANNEL_CHORD_WORLD:
        return False
    return (course.sinuosity_ratio < MIN_NATURAL_CHANNEL_SINUOSITY_RATIO
            or course.excursion_chord_ratio < MIN_NATURAL_CHANNEL_EXCURSION_CHORD_RATIO)


def has_long_straight_reach(course: water_profile.ChannelCourse) -> bool:
    """True when a judged-length channel holds a straight reach, at any heading, longer than shipped natural rivers'."""
    if course.chord_world < MIN_JUDGED_CHANNEL_CHORD_WORLD:
        return False
    return course.longest_straight_reach_world > water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD


def find_straight_channels(document: MapDocument) -> list[Finding]:
    """Stored rivers and carved channels (corridors that are not land routes) under the natural course floors or
    holding a straight reach longer than shipped rivers'."""
    # Stand-in documents without a sidecar or fields hold no channels, as _rasterize_stored_corridors reads them.
    stored_paths: tuple[paths.StoredPath, ...] = getattr(getattr(document, "sidecar", None), "paths", ())
    channels: list[paths.StoredPath] = [
        path for path in stored_paths
        if path.recipe.kind == paths.CORRIDOR_KIND and not paths.is_land_route(path.recipe)]
    if not channels:
        return []
    planet: str = str(fields.read_value(document, "map.planet_name") or "")
    if landmarks.family_for_planet(planet) == landmarks.FAMILY_URBAN:
        return []
    findings: list[Finding] = []
    for path in channels:
        points: np.ndarray = np.asarray(path.points, dtype=np.float64)
        course: water_profile.ChannelCourse = measure_stored_channel_course(points, document.heights.shape)
        is_ruler_course: bool = is_straight_channel_course(course)
        if not is_ruler_course and not has_long_straight_reach(course):
            continue
        findings.append(Finding(kind="straight_channel", layer="stored_paths", location=_location(points),
            size={**describe_channel_course(course), "width_world_units": path.recipe.width},
            hint=STRAIGHT_CHANNEL_HINT if is_ruler_course else STRAIGHT_REACH_HINT))
    return findings


def find_regular_shapes(document: MapDocument, check_cancelled: Callable[[], None] | None = None,
                        symmetry: SymmetryResult | None = None,
                        team_base_positions: np.ndarray | None = None,
                        look_up_model_extent: ModelExtentLookup | None = None) -> RegularityResult:
    findings: list[Finding] = []
    metrics: RegularityMetrics = {"straight_edge_ratio": 0.0, "regular_arc_ratio": 0.0, "object_row_count": 0,
                                   "straight_band_slope_count": 0}
    if document.kind != "land":
        return {"findings": findings, "metrics": metrics, "symmetry": None}
    check: Callable[[], None] = check_cancelled if check_cancelled is not None else _keep_running
    check()
    extent: np.ndarray
    side: float
    row_indices: np.ndarray
    column_indices: np.ndarray
    scale: np.ndarray
    extent, side, row_indices, column_indices, scale = _describe_trace_grid(document.heights.shape)
    sampled_layers: np.ndarray = document.layers[np.ix_(row_indices, column_indices)]
    slots: np.ndarray
    counts: np.ndarray
    slots, counts = np.unique(sampled_layers, return_counts=True)
    background_slot: int = int(slots[np.argmax(counts)])
    # The background duplicates other slot interfaces and obscures intersecting roads.
    slot_planes: dict[int, np.ndarray] = {int(slot): _smooth_plane(sampled_layers == slot) >= TEXTURE_COVERAGE_THRESHOLD_RATIO
        for slot in slots if slot != background_slot}
    planes: list[tuple[str, np.ndarray]] = [("textures", plane) for plane in slot_planes.values()]
    district_mask: np.ndarray = _district_geometry_mask(document)[np.ix_(row_indices, column_indices)]
    sampled_heights_world: np.ndarray = (document.heights * document.height_scale)[np.ix_(row_indices, column_indices)]
    from .reference import build_playable_mask

    sampled_playable: np.ndarray = build_playable_mask(document)[np.ix_(row_indices, column_indices)]
    for _, coverage in planes:
        findings.extend(find_closed_routes(coverage, scale, check, exempt_mask=district_mask,
                                           team_base_positions=team_base_positions, heights_world=sampled_heights_world,
                                           playable_mask=sampled_playable))
    stored_roads: np.ndarray = _rasterize_stored_corridors(document, sampled_layers.shape, scale, check)
    for route in find_closed_routes(stored_roads, scale, check, exempt_mask=district_mask,
                                    team_base_positions=team_base_positions, heights_world=sampled_heights_world,
                                    playable_mask=sampled_playable):
        if not _is_duplicate_route(route, findings, scale):
            route["layer"] = "stored_paths"
            if any(path.recipe.passability != "Off" for path in document.sidecar.paths):
                route["hint"] += " Stored corridor topology includes water; verify actual traversability with choke_report."
            findings.append(route)
    for layer, plane in planes:
        layer_findings: list[Finding]
        # Elongated bands only matter on height contours, which find_height_contour_shapes reports.
        layer_findings, _ = _find_plane_shapes(layer, plane, scale, side, extent, check)
        findings.extend(layer_findings)
    findings.extend(_find_rectangular_texture_patches(document, slot_planes, scale, district_mask, extent, check))
    findings.extend(_find_rectangular_plates(document, _district_geometry_mask(document), float(np.prod(extent))))
    findings.extend(find_height_contour_shapes(document.heights * document.height_scale, check))
    findings.extend(find_slope_straight_bands(document, check))
    findings.extend(find_straight_channels(document))
    measured_symmetry: SymmetryResult = symmetry if symmetry is not None else compute_symmetry(document)
    active_layers: dict[str, bool] = {"heights": bool(np.ptp(document.heights)),
        "textures": bool(np.ptp(document.layers)), "objects": len(document.objects) >= MIN_OBJECT_ROW_COUNT}
    symmetry_thresholds: dict[str, float] = {"heights": HEIGHT_SYMMETRY_THRESHOLD_RATIO,
        "textures": TEXTURE_SYMMETRY_THRESHOLD_RATIO, "objects": OBJECT_SYMMETRY_THRESHOLD_RATIO}
    for layer, active in active_layers.items():
        if not active:
            continue
        best: str = max(measured_symmetry["axes"], key=lambda name: measured_symmetry["axes"][name][layer] or 0)
        score: float = measured_symmetry["axes"][best][layer] or 0
        if score >= symmetry_thresholds[layer]:
            findings.append(Finding(kind="mirrored_layout", layer=layer,
                location={"transform": best, "centre_world_units": (extent / 2).tolist(),
                          "start_world_units": [0.0, 0.0], "end_world_units": extent.tolist(),
                          "bounding_box_world_units": [[0.0, 0.0], extent.tolist()]},
                size={"score_ratio": score, "width_world_units": float(extent[0]),
                      "height_world_units": float(extent[1])}, hint="Break the mirrored layout with local terrain, texture or object offsets."))
    findings.extend(_find_object_rows(document, side, check))
    if look_up_model_extent is not None:
        findings.extend(find_edge_overhangs(document, look_up_model_extent))
    perimeter: float = float(2 * extent.sum())
    metrics["straight_edge_ratio"] = sum(item["size"]["length_world_units"] for item in findings if item["kind"] == "straight_edge") / perimeter
    metrics["regular_arc_ratio"] = sum(item["size"]["length_world_units"] for item in findings if item["kind"] == "regular_arc") / perimeter
    metrics["straight_band_slope_count"] = sum(item["layer"] == "slopes" for item in findings)
    metrics["object_row_count"] = sum(item["kind"] == "object_row" for item in findings)
    check()
    return {"findings": findings, "metrics": metrics, "symmetry": measured_symmetry}


def _keep_running() -> None:
    pass


def thin_road_mask(coverage: np.ndarray, check: Callable[[], None] = _keep_running) -> np.ndarray:
    """Preserve connectivity while reducing painted corridors to a one-cell graph."""
    skeleton: np.ndarray = np.pad(coverage.astype(bool), 1)
    changed = True
    while changed:
        check()
        changed = False
        for phase in (0, 1):
            neighbours: list[np.ndarray] = [skeleton[:-2, 1:-1], skeleton[:-2, 2:],
                skeleton[1:-1, 2:], skeleton[2:, 2:], skeleton[2:, 1:-1],
                skeleton[2:, :-2], skeleton[1:-1, :-2], skeleton[:-2, :-2]]
            count: np.ndarray = sum(item.astype(np.uint8) for item in neighbours)
            transitions: np.ndarray = sum((~neighbours[index] & neighbours[(index + 1) % SKELETON_NEIGHBOUR_COUNT]).astype(np.uint8)
                                         for index in range(SKELETON_NEIGHBOUR_COUNT))
            north, _, east, _, south, _, west, _ = neighbours
            protected: np.ndarray = ((north & east & south) | (east & south & west) if phase == 0 else
                                     (north & east & west) | (north & south & west))
            removed: np.ndarray = (skeleton[1:-1, 1:-1] & (count >= SKELETON_MIN_NEIGHBOURS) &
                (count <= SKELETON_MAX_NEIGHBOURS) & (transitions == 1) & ~protected)
            changed |= bool(removed.any())
            skeleton[1:-1, 1:-1][removed] = False
    return skeleton[1:-1, 1:-1]


def _build_road_graph(skeleton: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    cells: set[tuple[int, int]] = set(map(tuple, np.argwhere(skeleton)[:, ::-1].tolist()))
    adjacency: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for column, row in sorted(cells):
        neighbours: list[tuple[int, int]] = []
        for horizontal, vertical in product((-1, 0, 1), repeat=XY_DIMENSIONS):
            other: tuple[int, int] = (column + horizontal, row + vertical)
            if other == (column, row) or other not in cells:
                continue
            # Avoid tiny triangles where an orthogonal connection already exists.
            if horizontal and vertical and ((column + horizontal, row) in cells or (column, row + vertical) in cells):
                continue
            neighbours.append(other)
        adjacency[column, row] = sorted(neighbours, key=lambda point: np.arctan2(point[1] - row, point[0] - column))
    return adjacency


def _trace_road_faces(adjacency: dict[tuple[int, int], list[tuple[int, int]]]) -> Iterator[list[tuple[int, int]]]:
    visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for start, neighbours in adjacency.items():
        for neighbour in neighbours:
            if (start, neighbour) in visited:
                continue
            edge: tuple[tuple[int, int], tuple[int, int]] = (start, neighbour)
            points: list[tuple[int, int]] = []
            while edge not in visited:
                visited.add(edge)
                previous, current = edge
                points.append(previous)
                exits: list[tuple[int, int]] = adjacency[current]
                edge = (current, exits[(exits.index(previous) - 1) % len(exits)])
            if edge == (start, neighbour):
                yield points


def _split_face_cycles(points: list[tuple[int, int]]) -> Iterator[list[tuple[int, int]]]:
    # A face can visit a junction repeatedly via dead ends. Split there so spur
    # length cannot turn a small loop into a large-route finding.
    trail: list[tuple[int, int]] = []
    positions: dict[tuple[int, int], int] = {}
    for point in [*points, points[0]]:
        if point not in positions:
            positions[point] = len(trail)
            trail.append(point)
            continue
        offset: int = positions[point]
        if len(trail) - offset >= MIN_POLYLINE_POINTS:
            yield [*trail[offset:], point]
        for removed in trail[offset + 1:]:
            del positions[removed]
        trail = trail[:offset + 1]


def trace_road_cycles(skeleton: np.ndarray, *, bounded_only: bool = False) -> Iterator[np.ndarray]:
    # Planar face walks find rings even at junctions; the outside face also finds
    # the large loop when cross-links subdivide it into individually small blocks.
    emitted: set[frozenset[tuple[int, int]]] = set()
    for face in _trace_road_faces(_build_road_graph(skeleton)):
        outline: np.ndarray = np.asarray(face)
        signed_area: float = float(np.sum(outline[:, 0] * np.roll(outline[:, 1], -1)
                                          - outline[:, 1] * np.roll(outline[:, 0], -1)))
        # The face walk turns the same way at every junction, so each bounded face comes out with a positive
        # shoelace area and the unbounded outer face with a negative one; bounded_only drops the outer face.
        if bounded_only and signed_area <= 0:
            continue
        for ring in _split_face_cycles(face):
            identity: frozenset[tuple[int, int]] = frozenset(ring)
            if identity not in emitted:
                emitted.add(identity)
                yield np.asarray(ring, dtype=float)


def find_closed_routes(coverage: np.ndarray, scale: np.ndarray,
                       check: Callable[[], None] = _keep_running, *, exempt_mask: np.ndarray | None = None,
                       team_base_positions: np.ndarray | None = None,
                       heights_world: np.ndarray | None = None,
                       playable_mask: np.ndarray | None = None) -> list[Finding]:
    """Reject compact oversized or constant-radius rings while preserving connected shipped-style faces."""
    extent: np.ndarray = (np.asarray(coverage.shape[::-1]) - 1) * scale
    findings: list[Finding] = []
    skeleton: np.ndarray = thin_road_mask(coverage, check)
    bounded_cycles: set[frozenset[tuple[float, ...]]] = {
        frozenset(map(tuple, cycle)) for cycle in trace_road_cycles(skeleton, bounded_only=True)}
    playable_area_square_world_units: float = (float(playable_mask.sum() * np.prod(scale))
                                        if playable_mask is not None else float(np.prod(extent)))
    for cycle in trace_road_cycles(skeleton):
        check()
        cells: np.ndarray = cycle.astype(int)
        if exempt_mask is not None and np.all(exempt_mask[cells[:, 1], cells[:, 0]]):
            continue
        points: np.ndarray = cycle * scale
        length: float = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        area_ratio: float = calculate_polygon_area(points) / float(np.prod(extent))
        if length <= float(extent.min()) * MIN_CLOSED_ROUTE_LENGTH_SIDE_RATIO or area_ratio <= MIN_CLOSED_ROUTE_AREA_MAP_RATIO:
            continue
        if is_base_lane_loop(points, team_base_positions):
            continue
        shape: RingShape = measure_ring_shape(points, float(extent.min()))
        relief_world: float = measure_enclosed_relief_world(cycle, heights_world) if heights_world is not None else 0.0
        exits: int = count_loop_exits(cycle, skeleton, scale)
        radii_world: np.ndarray = np.linalg.norm(points - points.mean(axis=0), axis=1)
        radius_variation_ratio: float = float(radii_world.std() / radii_world.mean())
        playable_area_ratio: float = calculate_polygon_area(points) / playable_area_square_world_units
        is_bounded: bool = frozenset(map(tuple, cycle)) in bounded_cycles
        is_compact_face: bool = (shape.convexity_ratio >= MIN_OVERSIZED_FACE_CONVEXITY_RATIO
                                and shape.ellipse_residual_ratio <= MAX_COMPACT_FACE_ELLIPSE_RESIDUAL_RATIO)
        is_oversized_face: bool = (is_bounded and playable_area_ratio > MAX_MESH_FACE_PLAYABLE_AREA_RATIO
                                   and is_compact_face)
        is_constant_radius: bool = radius_variation_ratio <= MAX_CONSTANT_RADIUS_VARIATION_RATIO
        # A connected clearing is a purpose too: Endor has flat faces with three exits.
        is_shipped_mesh: bool = exits >= MIN_MESH_EXIT_COUNT and not is_constant_radius
        if is_shipped_mesh and not is_oversized_face:
            continue
        if not is_ring_road(shape, area_ratio, relief_world) and not is_oversized_face:
            continue
        findings.append(Finding(kind="closed_route", layer="textures", location=_location(points),
            size={"length_world_units": length, "area_map_ratio": area_ratio, "convexity_ratio": shape.convexity_ratio,
                  "residual_ratio": shape.ellipse_residual_ratio, "exit_count": exits,
                  "area_playable_ratio": playable_area_ratio, "radius_variation_ratio": radius_variation_ratio,
                  "enclosed_relief_world_units": relief_world}, hint=CLOSED_ROUTE_HINT))
    return findings


def count_loop_exits(cycle_cells: np.ndarray, skeleton: np.ndarray, scale: np.ndarray) -> int:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(skeleton.shape)
    inside: np.ndarray = shaping.inside_polygon([tuple(point) for point in cycle_cells], columns, rows)
    boundary: np.ndarray = np.zeros_like(skeleton)
    cells: np.ndarray = cycle_cells.astype(int)
    boundary[cells[:, 1], cells[:, 0]] = True
    contacts: np.ndarray = skeleton & ~inside & ~boundary & relief_raster.grow_mask(boundary, 1)
    merge_cells: int = max(1, round(EXIT_CONTACT_MERGE_WORLD_UNITS / float(scale.min())))
    labels: np.ndarray
    labels, _ = relief_raster.label_components(relief_raster.grow_mask(contacts, merge_cells))
    return len(np.unique(labels[contacts])) if contacts.any() else 0


@dataclass(frozen=True)
class RingShape:
    convexity_ratio: float
    # Infinite when no ellipse fits the outline at all (degenerate or very elongated).
    ellipse_residual_ratio: float


def measure_ring_shape(points: np.ndarray, map_short_side_world_units: float) -> RingShape:
    outline: np.ndarray = smooth_closed_outline(points[:-1] if np.array_equal(points[0], points[-1]) else points,
                                                map_short_side_world_units)
    perimeter_world_units: float = float(np.linalg.norm(np.diff(outline, axis=0), axis=1).sum())
    # The residual is scale-free; normalising by the loop's own perimeter keeps _fit_arc's map-side length and
    # radius gates (meant for shoreline arcs) from rejecting a small loop. A very thin loop still fits no ellipse.
    ellipse: Finding | None = _fit_arc(outline, perimeter_world_units, "routes", max_residual_ratio=np.inf)
    residual: float = ellipse["size"]["residual_ratio"] if ellipse is not None else np.inf
    return RingShape(calculate_polygon_convexity(outline), residual)


def measure_enclosed_relief_world(cycle_cells: np.ndarray, heights_world: np.ndarray) -> float:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(heights_world.shape)
    inside: np.ndarray = shaping.inside_polygon([tuple(point) for point in cycle_cells.tolist()], columns, rows)
    if not inside.any():
        return 0.0
    low, high = np.percentile(heights_world[inside], LANDFORM_RELIEF_PERCENTILES)
    return float(high - low)


def is_ring_road(shape: RingShape, area_map_ratio: float, enclosed_relief_world: float) -> bool:
    is_ring_outline: bool = (shape.convexity_ratio >= MIN_RING_CONVEXITY_RATIO
                             and shape.ellipse_residual_ratio <= MAX_RING_ELLIPSE_RESIDUAL_RATIO)
    is_bare_loop: bool = (area_map_ratio > MIN_BARE_RING_AREA_MAP_RATIO
                          and enclosed_relief_world < MIN_ENCLOSED_LANDFORM_RELIEF_WORLD_UNITS)
    return is_ring_outline or is_bare_loop


def is_base_lane_loop(points: np.ndarray, team_base_positions: np.ndarray | None) -> bool:
    if team_base_positions is None or len(team_base_positions) < MIN_LANE_LOOP_BASE_COUNT:
        return False
    distances: np.ndarray = np.linalg.norm(points[:, None, :] - team_base_positions[None, :, :], axis=2)
    touched_base_count: int = int(np.count_nonzero(distances.min(axis=0) <= BASE_LANE_JUNCTION_RADIUS_WORLD_UNITS))
    return touched_base_count >= MIN_LANE_LOOP_BASE_COUNT


def _is_duplicate_route(route: Finding, findings: list[Finding], scale: np.ndarray) -> bool:
    tolerance_world_units: float = float(scale.max()) * DUPLICATE_ROUTE_TOLERANCE_CELLS
    return any(item["kind"] == "closed_route" and np.allclose(
        item["location"]["bounding_box_world_units"], route["location"]["bounding_box_world_units"],
        atol=tolerance_world_units) for item in findings)


def _district_geometry_mask(document: MapDocument) -> np.ndarray:
    generated: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    serialized: str = dict(getattr(getattr(document, "sidecar", None), "extra", ())).get(DISTRICT_ROUTE_AREAS_KEY, "[]")
    for polygon in json.loads(serialized):
        generated |= masking.polygon_plane(tuple(tuple(point) for point in polygon), generated.shape)
    # Maps created before area provenance was stored can still prove generated
    # pixels through a retained undo entry (MapDocument.history._undo). Never exempt a surrounding rectangle.
    for entry in getattr(getattr(document, "history", None), "_undo", ()):
        if entry.label != BUILD_DISTRICT_UNDO_LABEL:
            continue
        change = entry.planes.get("layers")
        if change is not None and change.after is not None:
            generated[change.rows, change.columns] |= change.before != change.after
    return generated


def record_district_route_area(document: MapDocument, area: list[list[float]]) -> None:
    # Stored in the sidecar so undo, save and reopen keep the same bounded closed_route exemption.
    # Notifications/revision are held during an agent step. Use its byte verdict
    # so a layout-only/no-op district cannot gain an edit solely from metadata.
    if document._run is None or document._run.outcome(document) != CHANGED:
        return
    extra: dict[str, str] = dict(document.sidecar.extra)
    polygons: list[list[list[float]]] = json.loads(extra.get(DISTRICT_ROUTE_AREAS_KEY, "[]"))
    polygon: list[list[float]] = [list(point) for point in area]
    if polygon not in polygons:
        polygons.append(polygon)
    extra[DISTRICT_ROUTE_AREAS_KEY] = json.dumps(polygons)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="District route exemption")


def _rasterize_stored_corridors(document: MapDocument, shape: tuple[int, int], scale: np.ndarray,
                                check: Callable[[], None]) -> np.ndarray:
    # Stored corridors retain the layout after repainting. Include rivers: a
    # road returning via a river bank still encloses a visible layout ring, though
    # it is not evidence that units can drive the complete circuit.
    stored_roads: np.ndarray = np.zeros(shape, dtype=bool)
    for path in getattr(getattr(document, "sidecar", None), "paths", ()):
        if not path.recipe.texture or path.recipe.kind != "Corridor":
            continue
        check()
        path_mask: np.ndarray = np.zeros_like(stored_roads)
        for start, end in zip(path.points, path.points[1:]):
            first: np.ndarray = np.asarray(start) / scale
            last: np.ndarray = np.asarray(end) / scale
            sample_count: int = int(np.ceil(np.abs(last - first).max())) + 1
            samples: np.ndarray = np.rint(np.linspace(first, last, sample_count)).astype(int)
            samples = np.clip(samples, 0, np.asarray(stored_roads.shape[::-1]) - 1)
            path_mask[samples[:, 1], samples[:, 0]] = True
        # Joining at the shaped corridor width preserves real junctions where
        # control points stop short of a bank or another road's centreline.
        radius_world_units: float = (getattr(path.recipe, "width", 0.0) * HALF_RATIO +
                                     getattr(path.recipe, "bank", 0.0))
        radius_cells: int = int(np.ceil(radius_world_units / float(scale.min())))
        padded: np.ndarray = np.pad(path_mask, radius_cells)
        for row_offset, column_offset in product(range(-radius_cells, radius_cells + 1), repeat=XY_DIMENSIONS):
            if np.linalg.norm(np.array([column_offset, row_offset]) * scale) > radius_world_units:
                continue
            stored_roads |= padded[radius_cells + row_offset:radius_cells + row_offset + stored_roads.shape[0],
                               radius_cells + column_offset:radius_cells + column_offset + stored_roads.shape[1]]
    return stored_roads

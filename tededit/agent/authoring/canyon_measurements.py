"""Measure generated canyon sections and bridge candidates on the resulting surface.
Checks describe morphology; they never force terrain to match reference statistics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from tededit import shaping
from . import relief_raster, water_profile
from tededit.terrain import sample_heights

if TYPE_CHECKING:
    from .canyon_generator import CanyonResult, DrainageReach

SECTION_STEP_WORLD = 120.0
SECTION_EDGE_MARGIN_WORLD = 240.0
FLOOR_HEIGHT_RATIO = 0.1
RIM_HEIGHT_RATIO = 0.9
DECK_BANK_HEIGHT_RATIO = 0.995
DEPTH_MIN_WORLD = 10.0
BENCH_TOLERANCE_WORLD = 1.5
BENCH_MIN_WIDTH_WORLD = 40.0
BENCH_MAX_GRADE_RATIO = 0.04
MIN_WIDTH_VARIATION_WORLD = 40.0
MIN_DEPTH_VARIATION_WORLD = 15.0
MIN_NARROW_NEIGHBOURS = 2
APPROACH_LENGTH_WORLD = 160.0
MAX_APPROACH_GRADE_DEGREES = 12.0
DECK_LIFT_WORLD = 1.0
BED_CONNECTIVITY_TOLERANCE_WORLD = 2.0
DISTRIBUTION_PERCENTILES = (10.0, 50.0, 90.0)
MIDPOINT_DIVISOR = 2
TRIBUTARY_WIDTH_SAMPLE_RATIOS = (0.25, 0.75)
RIM_PAINT_BAND_EDGES_WORLD = (0.0, 40.0, 80.0, 140.0)
RIM_OUTLINE_INCISE_WORLD = 5.0
# Rims curve within the rim tolerance over 120 units on 60-70% of their length, so only reaches of 18 cells count
# toward the straight share: generated test canyons' rims then hold 6-20% of their length in them.
STRAIGHT_RIM_MIN_REACH_WORLD: float = 18 * shaping.CELL
# A rim traced along cell edges is a staircase. At 1.5 cells a rasterised 1,600-unit straight rim reads 1,588-1,616 at
# every heading; at one cell (water_profile's centreline tolerance) it read 156-1,610.
RIM_STRAIGHT_TOLERANCE_WORLD: float = 1.5 * shaping.CELL
OUTLET_WINDOW_CELLS = 12
OUTLET_FLOOR_RECOVERY_RATIO = 0.1
OUTLET_BANK_INCISE_RATIO = 0.5
BOX_NOTCH_MIN_BANK_RUN_CELLS = 6
BOX_NOTCH_MIN_WIDTH_STEP_CELLS = 8
CONTRAST_WALL_MIN_SLOPE_DEGREES = 32.0
CONTRAST_FLOOR_MAX_SLOPE_DEGREES = 18.0
CONTRAST_FLOOR_MIN_INCISE_WORLD = 45.0
CONTRAST_RIM_BAND_WORLD = 40.0
CONTRAST_PLATEAU_BAND_WORLD = 140.0
CUT_FACE_MIN_DROP_WORLD = 35.0
# Ground cut deeper than this counts toward a canyon's footprint; shallower ground is the fading edge of rim noise
# and reservation spurs. The diagnosis measured footprints with the same threshold.
FOOTPRINT_MIN_CUT_WORLD = 2.0
CUT_DEPTH_MEDIAN_PERCENT = 50.0
CUT_DEPTH_HIGH_PERCENT = 90.0
PLAYABLE_RANGE_LOW_PERCENT = 5.0
PLAYABLE_RANGE_HIGH_PERCENT = 95.0
PAINT_SLOPE_BANDS_DEGREES: tuple[tuple[str, float, float], ...] = (
    ("flat", 0.0, 10.0),
    ("rolling", 10.0, 25.0),
    ("steep", 25.0, 45.0),
    ("cliff", 45.0, 90.0),
)


@dataclass(frozen=True)
class CanyonSizeMeasurements:
    """How much of the play area a canyon takes and how deep it cuts into its parent, over its footprint."""

    footprint_share_of_play_ratio: float
    cut_depth_world_p50: float
    cut_depth_world_p90: float
    cut_depth_world_max: float


def measure_canyon_size(
    parent_world: np.ndarray, heights_world: np.ndarray, play_area: np.ndarray
) -> CanyonSizeMeasurements:
    cut_world: np.ndarray = parent_world - heights_world
    footprint: np.ndarray = cut_world > FOOTPRINT_MIN_CUT_WORLD
    if not footprint.any():
        return CanyonSizeMeasurements(0.0, 0.0, 0.0, 0.0)
    footprint_cut_world: np.ndarray = cut_world[footprint]
    return CanyonSizeMeasurements(
        float(np.mean(footprint[play_area])),
        float(np.percentile(footprint_cut_world, CUT_DEPTH_MEDIAN_PERCENT)),
        float(np.percentile(footprint_cut_world, CUT_DEPTH_HIGH_PERCENT)),
        float(np.max(footprint_cut_world)),
    )


def measure_playable_height_range_world(
    heights_world: np.ndarray, playable: np.ndarray
) -> float:
    """The p5-p95 spread of playable heights: a map's relief without its frame or a few peaks."""
    low_world: float
    high_world: float
    low_world, high_world = np.percentile(
        heights_world[playable], (PLAYABLE_RANGE_LOW_PERCENT, PLAYABLE_RANGE_HIGH_PERCENT)
    )
    return float(high_world - low_world)


@dataclass(frozen=True)
class SlopePaintMeasurements:
    band: str
    vertex_count: int
    rock_share_ratio: float | None
    texture_shares: dict[str, float]


def measure_paint_by_slope(
    slopes_degrees: np.ndarray,
    slots: np.ndarray,
    names: tuple[str, ...],
    rock_slots: tuple[int, ...],
    region: np.ndarray,
) -> tuple[SlopePaintMeasurements, ...]:
    measurements: list[SlopePaintMeasurements] = []
    for band, lower_degrees, upper_degrees in PAINT_SLOPE_BANDS_DEGREES:
        selected: np.ndarray = region & (slopes_degrees >= lower_degrees)
        selected &= slopes_degrees < upper_degrees
        count: int = int(selected.sum())
        shares: dict[str, float] = {}
        slot: np.integer
        for slot in np.unique(slots[selected]):
            name: str = names[slot].casefold()
            shares[name] = shares.get(name, 0.0) + float(
                np.count_nonzero(slots[selected] == slot) / count
            )
        measurements.append(
            SlopePaintMeasurements(
                band,
                count,
                float(np.mean(np.isin(slots[selected], rock_slots))) if count else None,
                shares,
            )
        )
    return tuple(measurements)


def find_cut_face_vertices(
    heights_world: np.ndarray, changed: np.ndarray
) -> np.ndarray:
    """Both ends of a tall cut edge need rock, including an unchanged crest or toe."""
    faces: np.ndarray = np.zeros_like(changed)
    for axis in range(heights_world.ndim):
        lower: list[slice] = [slice(None)] * heights_world.ndim
        upper: list[slice] = lower.copy()
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        first: tuple[slice, ...] = tuple(lower)
        second: tuple[slice, ...] = tuple(upper)
        cut: np.ndarray = changed[first] | changed[second]
        tall: np.ndarray = (
            np.abs(heights_world[first] - heights_world[second])
            > CUT_FACE_MIN_DROP_WORLD
        )
        faces[first] |= cut & tall
        faces[second] |= cut & tall
    return faces


@dataclass(frozen=True)
class RimOutlineMeasurements:
    longest_straight_rim_world: float
    straight_length_share_ratio: float
    rim_length_world: float


@dataclass(frozen=True)
class OutletMeasurements:
    longest_straight_bank_run_cells: int
    longest_parallel_bank_run_cells: int
    maximum_width_step_cells: int
    floor_continuity_ratio: float
    has_box_notch: bool


@dataclass(frozen=True)
class PaintContrastMeasurements:
    wall_minus_floor_rock_share_ratio: float | None
    rim_minus_plateau_rock_share_ratio: float | None


def _measure_true_runs(mask: np.ndarray) -> np.ndarray:
    transitions: np.ndarray = np.diff(np.r_[False, mask, False].astype(int))
    return np.flatnonzero(transitions == -1) - np.flatnonzero(transitions == 1)


def measure_rim_outline(incised: np.ndarray) -> RimOutlineMeasurements:
    """Rim straightness at any heading: the traced outline's longest straight reach and the share of its length in
    reaches of at least STRAIGHT_RIM_MIN_REACH_WORLD, within RIM_STRAIGHT_TOLERANCE_WORLD of their chords. The map
    frame is not rim. an earlier run oblique ruler canyon read 8 cells when only grid rows and columns were traced."""
    longest_world: float = 0.0
    straight_world: float = 0.0
    total_world: float = 0.0
    outline_cells: np.ndarray
    for outline_cells in relief_raster.trace_boundaries(incised.astype(np.int8)):
        outline_world: np.ndarray = outline_cells * shaping.CELL
        longest_world = max(
            longest_world,
            water_profile.find_longest_straight_reach(
                outline_world, RIM_STRAIGHT_TOLERANCE_WORLD
            ).length_world,
        )
        reach_lengths_world: np.ndarray = (
            water_profile.measure_straight_reach_lengths_world(
                outline_world, RIM_STRAIGHT_TOLERANCE_WORLD
            )
        )
        straight_world += float(
            np.sum(reach_lengths_world[reach_lengths_world >= STRAIGHT_RIM_MIN_REACH_WORLD])
        )
        total_world += float(
            np.sum(np.linalg.norm(np.diff(outline_world, axis=0), axis=1))
        )
    return RimOutlineMeasurements(
        longest_world,
        straight_world / total_world if total_world else 0.0,
        total_world,
    )


def measure_outlet_shape(
    result: CanyonResult, heights_world: np.ndarray
) -> OutletMeasurements:
    """Inspect mid-wall bank widths and bed recovery at the actual outlet edge."""
    outlet_world: np.ndarray = result.reaches[0].points_world[-1]
    maximum_world: np.ndarray = (
        np.asarray(heights_world.shape[::-1]) - 1
    ) * shaping.CELL
    axis: int = int(
        np.flatnonzero((outlet_world == 0) | (outlet_world == maximum_world))[0]
    )
    incision_world: np.ndarray = result.parent_world - heights_world
    surface_world: np.ndarray = heights_world
    if axis == 0:
        incision_world = incision_world.T
        surface_world = surface_world.T
    if outlet_world[axis] != 0:
        incision_world = incision_world[::-1]
        surface_world = surface_world[::-1]
    banks: list[tuple[int, int]] = []
    outlet_cell: int = round(outlet_world[1 - axis] / shaping.CELL)
    bank_incision_world: float = max(
        RIM_OUTLINE_INCISE_WORLD,
        float(incision_world[0, outlet_cell]) * OUTLET_BANK_INCISE_RATIO,
    )
    for line in incision_world[:OUTLET_WINDOW_CELLS]:
        transitions: np.ndarray = np.diff(
            np.r_[False, line > bank_incision_world, False].astype(int)
        )
        starts: np.ndarray = np.flatnonzero(transitions == 1)
        ends: np.ndarray = np.flatnonzero(transitions == -1) - 1
        if not len(starts):
            continue
        # Separate side gullies and isolated hollows must not inflate the main outlet's width.
        distance_cells: np.ndarray = np.maximum(starts - outlet_cell, 0) + np.maximum(
            outlet_cell - ends, 0
        )
        nearest: int = int(np.argmin(distance_cells))
        banks.append((int(starts[nearest]), int(ends[nearest])))
    if not banks:
        return OutletMeasurements(0, 0, 0, 0.0, False)
    bank_cells: np.ndarray = np.asarray(banks)
    widths_cells: np.ndarray = bank_cells[:, 1] - bank_cells[:, 0]
    straight_runs: list[int] = []
    for bank in bank_cells.T:
        straight_runs.extend((_measure_true_runs(np.diff(bank) == 0) + 1).tolist())
    bed_world: float = float(result.reaches[0].bed_world[-1])
    near_floor: np.ndarray = (
        surface_world[1] <= bed_world + OUTLET_FLOOR_RECOVERY_RATIO * incision_world[1]
    )
    edge_floor: np.ndarray = (
        surface_world[0] <= bed_world + OUTLET_FLOOR_RECOVERY_RATIO * incision_world[0]
    )
    # An angled floor can shift by one vertex between rows while remaining connected through triangles.
    padded_floor: np.ndarray = np.pad(edge_floor, 1)
    connected_floor: np.ndarray = (
        padded_floor[:-2] | padded_floor[1:-1] | padded_floor[2:]
    )
    longest_run_cells: int = max(straight_runs, default=1)
    parallel_runs: np.ndarray = _measure_true_runs(
        np.all(np.diff(bank_cells, axis=0) == 0, axis=1)
    )
    parallel_run_cells: int = int(np.max(parallel_runs, initial=0)) + 1
    maximum_step_cells: int = int(np.max(np.abs(np.diff(widths_cells)), initial=0))
    # Rasterized diagonal banks can stay fixed briefly; require an abrupt shoulder or a whole-window slot.
    has_box_notch: bool = parallel_run_cells >= BOX_NOTCH_MIN_BANK_RUN_CELLS and (
        maximum_step_cells >= BOX_NOTCH_MIN_WIDTH_STEP_CELLS
        or parallel_run_cells == OUTLET_WINDOW_CELLS
    )
    return OutletMeasurements(
        longest_run_cells,
        parallel_run_cells,
        maximum_step_cells,
        float(np.mean(connected_floor[near_floor])) if near_floor.any() else 0.0,
        has_box_notch,
    )


def measure_paint_contrast(
    result: CanyonResult,
    heights_world: np.ndarray,
    slots: np.ndarray,
    rock_slots: tuple[int, ...],
    held: np.ndarray,
) -> PaintContrastMeasurements:
    """Signed rock-role separation, not a claim about texture luminance or renderer lighting."""
    if not rock_slots:
        return PaintContrastMeasurements(None, None)
    gradients: tuple[np.ndarray, ...] = tuple(np.gradient(heights_world, shaping.CELL))
    slopes_degrees: np.ndarray = np.degrees(np.arctan(np.hypot(*gradients)))
    incision_world: np.ndarray = result.parent_world - heights_world
    wall: np.ndarray = (
        ~held & result.changed & (slopes_degrees >= CONTRAST_WALL_MIN_SLOPE_DEGREES)
    )
    floor: np.ndarray = (
        ~held
        & (incision_world >= CONTRAST_FLOOR_MIN_INCISE_WORLD)
        & (slopes_degrees <= CONTRAST_FLOOR_MAX_SLOPE_DEGREES)
    )
    distance_world: np.ndarray = (
        relief_raster.measure_distance_cells(result.changed) * shaping.CELL
    )
    rim: np.ndarray = (
        ~held & ~result.changed & (distance_world <= CONTRAST_RIM_BAND_WORLD)
    )
    plateau: np.ndarray = ~held & (distance_world > CONTRAST_PLATEAU_BAND_WORLD)
    rock: np.ndarray = np.isin(slots, rock_slots)
    return PaintContrastMeasurements(
        float(np.mean(rock[wall]) - np.mean(rock[floor]))
        if wall.any() and floor.any()
        else None,
        float(np.mean(rock[rim]) - np.mean(rock[plateau]))
        if rim.any() and plateau.any()
        else None,
    )


@dataclass(frozen=True)
class CanyonSection:
    along_world: float
    centre_world: tuple[float, float]
    normal: tuple[float, float]
    distance_world: np.ndarray
    height_world: np.ndarray
    depth_world: float
    floor_width_world: float
    rim_width_world: float
    rim_sharpness_degrees: float
    bank_asymmetry_ratio: float
    # Per sample, the ground's height above the bed as a share of the parent surface's height above the bed at that
    # same sample; None when the section was measured without a parent surface.
    parent_recovery_ratio: np.ndarray | None = None


@dataclass(frozen=True)
class CrossingSuggestion:
    start: tuple[float, float]
    end: tuple[float, float]
    bank_heights_world: tuple[float, float]
    width_at_deck_world: float
    deck_height_world: float
    approach_grade_degrees: float
    along_world: float


@dataclass(frozen=True)
class ReachMeasurements:
    depth_world_p10_p50_p90: tuple[float, ...]
    floor_width_world_p10_p50_p90: tuple[float, ...]
    rim_width_world_p10_p50_p90: tuple[float, ...]
    rim_sharpness_degrees_p10_p50_p90: tuple[float, ...]
    bank_asymmetry_ratio_p10_p50_p90: tuple[float, ...]
    section_count: int
    has_width_variation: bool
    has_depth_variation: bool
    rim_width_variation_ratio: float


@dataclass(frozen=True)
class TributaryMeasurements:
    parent_index: int
    sinuosity_ratio: float
    head_floor_width_world: float | None
    mouth_floor_width_world: float | None
    head_to_mouth_width_ratio: float | None


def _find_bank_indices(
    heights_world: np.ndarray, level_world: float
) -> tuple[int, int] | None:
    middle: int = len(heights_world) // MIDPOINT_DIVISOR
    left: np.ndarray = np.flatnonzero(heights_world[:middle] >= level_world)
    right: np.ndarray = np.flatnonzero(heights_world[middle:] >= level_world)
    if not len(left) or not len(right):
        return None
    return int(left[-1]), int(middle + right[0])


def _measure_section(
    heights_world: np.ndarray,
    point_world: np.ndarray,
    normal: np.ndarray,
    along_world: float,
    reach_world: float,
    parent_world: np.ndarray | None = None,
) -> CanyonSection | None:
    distances_world: np.ndarray = np.arange(
        -reach_world, reach_world + shaping.CELL, shaping.CELL
    )
    points_world: np.ndarray = point_world + distances_world[:, None] * normal
    maximum_world: np.ndarray = (
        np.asarray(heights_world.shape[::-1]) - 1
    ) * shaping.CELL
    if np.any(points_world < 0) or np.any(points_world > maximum_world):
        return None
    profile_world: np.ndarray = sample_heights(
        heights_world, points_world[:, 0], points_world[:, 1]
    )
    middle: int = len(profile_world) // MIDPOINT_DIVISOR
    bed_world: float = float(np.min(profile_world[middle - 1 : middle + 2]))
    left_world: float = float(np.max(profile_world[:middle]))
    right_world: float = float(np.max(profile_world[middle:]))
    depth_world: float = min(left_world, right_world) - bed_world
    parent_profile_world: np.ndarray | None = None
    if parent_world is not None:
        parent_profile_world = sample_heights(
            parent_world, points_world[:, 0], points_world[:, 1]
        )
        # Incision is relative to the surface that occupied this channel, not a distant massif.
        depth_world = float(parent_profile_world[middle]) - bed_world
    if depth_world < DEPTH_MIN_WORLD:
        return None
    floor: tuple[int, int] | None = _find_bank_indices(
        profile_world, bed_world + depth_world * FLOOR_HEIGHT_RATIO
    )
    rim: tuple[int, int] | None = _find_bank_indices(
        profile_world, bed_world + depth_world * RIM_HEIGHT_RATIO
    )
    recovered_ratio: np.ndarray | None = None
    if parent_profile_world is not None:
        recovered_ratio = (profile_world - bed_world) / np.maximum(
            parent_profile_world - bed_world, DEPTH_MIN_WORLD
        )
        rim = _find_bank_indices(recovered_ratio, RIM_HEIGHT_RATIO)
    if floor is None or rim is None:
        return None
    steps_degrees: np.ndarray = np.degrees(
        np.arctan(np.abs(np.diff(profile_world[rim[0] : rim[1] + 1])) / shaping.CELL)
    )
    left_run_world: float = abs(float(distances_world[rim[0]]))
    right_run_world: float = abs(float(distances_world[rim[1]]))
    return CanyonSection(
        along_world,
        tuple(point_world.tolist()),
        tuple(normal.tolist()),
        distances_world,
        profile_world,
        depth_world,
        float(distances_world[floor[1]] - distances_world[floor[0]]),
        float(distances_world[rim[1]] - distances_world[rim[0]]),
        float(np.max(steps_degrees)),
        abs(left_run_world - right_run_world) / (left_run_world + right_run_world),
        recovered_ratio,
    )


def measure_sections(
    heights_world: np.ndarray,
    reach: DrainageReach,
    parent_world: np.ndarray | None = None,
    along_positions_world: tuple[float, ...] | None = None,
) -> tuple[CanyonSection, ...]:
    sections: list[CanyonSection] = []
    maximum_world: np.ndarray = (
        np.asarray(heights_world.shape[::-1]) - 1
    ) * shaping.CELL
    positions_world: np.ndarray = (
        np.asarray(along_positions_world)
        if along_positions_world is not None
        else np.arange(
            SECTION_EDGE_MARGIN_WORLD,
            reach.along_world[-1] - SECTION_EDGE_MARGIN_WORLD,
            SECTION_STEP_WORLD,
        )
    )
    for along_world in positions_world:
        index: int = min(
            int(np.searchsorted(reach.along_world, along_world)),
            len(reach.points_world) - 2,
        )
        tangent: np.ndarray = (
            reach.points_world[index + 1] - reach.points_world[index - 1]
        )
        tangent /= np.linalg.norm(tangent)
        normal: np.ndarray = np.array((-tangent[1], tangent[0]))
        point_world: np.ndarray = reach.points_world[index]
        # Clip the transect symmetrically to the map, never clamp samples into repeated edge heights.
        limits_world: np.ndarray = np.minimum(
            point_world, maximum_world - point_world
        ) / np.maximum(np.abs(normal), np.finfo(float).eps)
        reach_world: float = (
            math.floor(float(np.min(limits_world)) / shaping.CELL) * shaping.CELL
        )
        if reach_world <= shaping.CELL:
            continue
        section: CanyonSection | None = _measure_section(
            heights_world,
            point_world,
            normal,
            float(along_world),
            reach_world,
            parent_world,
        )
        if section is not None:
            sections.append(section)
    return tuple(sections)


# Order matches the first ReachMeasurements fields, which summarize_sections fills positionally.
SECTION_DISTRIBUTION_ATTRIBUTES: tuple[str, ...] = (
    "depth_world",
    "floor_width_world",
    "rim_width_world",
    "rim_sharpness_degrees",
    "bank_asymmetry_ratio",
)


def summarize_sections(sections: tuple[CanyonSection, ...]) -> ReachMeasurements:
    distributions: dict[str, tuple[float, ...]] = {}
    for attribute in SECTION_DISTRIBUTION_ATTRIBUTES:
        values: list[float] = [getattr(section, attribute) for section in sections]
        distributions[attribute] = (
            tuple(np.percentile(values, DISTRIBUTION_PERCENTILES).tolist())
            if values
            else ()
        )
    depth: tuple[float, ...] = distributions["depth_world"]
    width: tuple[float, ...] = distributions["floor_width_world"]
    rim: tuple[float, ...] = distributions["rim_width_world"]
    # P90/P10 compares broad reaches with narrows without letting one clipped section set either extreme.
    return ReachMeasurements(
        *(distributions[attribute] for attribute in SECTION_DISTRIBUTION_ATTRIBUTES),
        len(sections),
        bool(width and width[-1] - width[0] >= MIN_WIDTH_VARIATION_WORLD),
        bool(depth and depth[-1] - depth[0] >= MIN_DEPTH_VARIATION_WORLD),
        rim[-1] / rim[0] if rim and rim[0] > 0 else 0.0,
    )


def measure_tributary_shapes(
    result: CanyonResult, heights_world: np.ndarray
) -> tuple[TributaryMeasurements, ...]:
    measurements: list[TributaryMeasurements] = []
    maximum_world: np.ndarray = (
        np.asarray(heights_world.shape[::-1]) - 1
    ) * shaping.CELL
    for reach in result.reaches[1:]:
        widths_world: list[float | None] = []
        for fraction in TRIBUTARY_WIDTH_SAMPLE_RATIOS:
            index: int = int(
                np.searchsorted(reach.along_world, fraction * reach.along_world[-1])
            )
            tangent: np.ndarray = (
                reach.points_world[index + 1] - reach.points_world[index - 1]
            )
            normal: np.ndarray = np.array((-tangent[1], tangent[0])) / np.linalg.norm(
                tangent
            )
            point_world: np.ndarray = reach.points_world[index]
            limits_world: np.ndarray = np.minimum(
                point_world, maximum_world - point_world
            ) / np.maximum(np.abs(normal), np.finfo(float).eps)
            extent_world: float = (
                math.floor(float(np.min(limits_world)) / shaping.CELL) * shaping.CELL
            )
            widths_world.append(
                _measure_floor_width(
                    heights_world,
                    result.parent_world,
                    point_world,
                    normal,
                    extent_world,
                )
            )
        head_world: float | None = widths_world[0]
        mouth_world: float | None = widths_world[1]
        chord_world: float = float(
            np.linalg.norm(reach.points_world[-1] - reach.points_world[0])
        )
        assert reach.parent_index is not None
        measurements.append(
            TributaryMeasurements(
                reach.parent_index,
                float(reach.along_world[-1]) / chord_world,
                head_world,
                mouth_world,
                head_world / mouth_world
                if head_world is not None and mouth_world
                else None,
            )
        )
    return tuple(measurements)


def _measure_floor_width(
    heights_world: np.ndarray,
    parent_world: np.ndarray,
    point_world: np.ndarray,
    normal: np.ndarray,
    extent_world: float,
) -> float | None:
    if extent_world < shaping.CELL:
        return None
    distances_world: np.ndarray = np.arange(
        -extent_world, extent_world + shaping.CELL, shaping.CELL
    )
    points_world: np.ndarray = point_world + distances_world[:, None] * normal
    profile_world: np.ndarray = sample_heights(heights_world, *points_world.T)
    bed_world: float = float(sample_heights(heights_world, *point_world))
    depth_world: float = float(sample_heights(parent_world, *point_world)) - bed_world
    if depth_world < DEPTH_MIN_WORLD:
        return None
    banks: tuple[int, int] | None = _find_bank_indices(
        profile_world, bed_world + FLOOR_HEIGHT_RATIO * depth_world
    )
    return (
        float(distances_world[banks[1]] - distances_world[banks[0]]) if banks else None
    )


def measure_bench_width_variation(
    result: CanyonResult, heights_world: np.ndarray
) -> tuple[float, ...]:
    """Per exposed hard stratum: coefficient of variation of longest bench runs, including pinch-outs."""
    sections: tuple[CanyonSection, ...] = measure_sections(
        heights_world, result.reaches[0], result.parent_world
    )
    widths: np.ndarray = np.zeros((len(result.layers), len(sections)))
    for column, section in enumerate(sections):
        points_world: np.ndarray = np.asarray(
            section.centre_world
        ) + section.distance_world[:, None] * np.asarray(section.normal)
        relative_world: np.ndarray = section.height_world - sample_heights(
            result.tilt_world, *points_world.T
        )
        exposed: np.ndarray = (
            sample_heights(result.parent_world, *points_world.T) - section.height_world
            > BENCH_TOLERANCE_WORLD
        )
        gentle: np.ndarray = (
            np.abs(np.gradient(section.height_world, shaping.CELL))
            <= BENCH_MAX_GRADE_RATIO
        )
        for index, layer in enumerate(result.layers):
            on_bench: np.ndarray = (
                exposed
                & gentle
                & (np.abs(relative_world - layer.upper_world) <= BENCH_TOLERANCE_WORLD)
            )
            boundaries: np.ndarray = np.diff(np.r_[False, on_bench, False].astype(int))
            lengths: np.ndarray = np.flatnonzero(boundaries == -1) - np.flatnonzero(
                boundaries == 1
            )
            widths[index, column] = float(np.max(lengths, initial=0)) * shaping.CELL
    return tuple(
        float(np.std(row) / np.mean(row))
        for layer, row in zip(result.layers, widths)
        if layer.is_hard and np.any(row >= BENCH_MIN_WIDTH_WORLD)
    )


def measure_rim_paint_coverage(
    changed_ground: np.ndarray,
    before_slots: np.ndarray,
    after_slots: np.ndarray,
    held: np.ndarray,
) -> tuple[float | None, ...]:
    """Actual repaint fractions in successive exterior rim bands; absent bands have no statistic."""
    distance_world: np.ndarray = (
        relief_raster.measure_distance_cells(changed_ground) * shaping.CELL
    )
    repainted: np.ndarray = before_slots != after_slots
    coverage: list[float | None] = []
    for lower_world, upper_world in pairwise(RIM_PAINT_BAND_EDGES_WORLD):
        band: np.ndarray = (
            ~held
            & ~changed_ground
            & (distance_world > lower_world)
            & (distance_world <= upper_world)
        )
        coverage.append(float(np.mean(repainted[band])) if band.any() else None)
    return tuple(coverage)


def measure_bench_persistence(
    result: CanyonResult, heights_world: np.ndarray
) -> tuple[float, ...]:
    sections: tuple[CanyonSection, ...] = measure_sections(
        heights_world, result.reaches[0], result.parent_world
    )
    counts: np.ndarray = np.zeros(len(result.layers), dtype=int)
    for section in sections:
        points_world: np.ndarray = np.asarray(
            section.centre_world
        ) + section.distance_world[:, None] * np.asarray(section.normal)
        tilt_world: np.ndarray = sample_heights(
            result.tilt_world, points_world[:, 0], points_world[:, 1]
        )
        relative_world: np.ndarray = section.height_world - tilt_world
        parent_world: np.ndarray = sample_heights(
            result.parent_world, points_world[:, 0], points_world[:, 1]
        )
        exposed: np.ndarray = (
            parent_world - section.height_world > BENCH_TOLERANCE_WORLD
        )
        gentle: np.ndarray = (
            np.abs(np.gradient(section.height_world, shaping.CELL))
            <= BENCH_MAX_GRADE_RATIO
        )
        for index, layer in enumerate(result.layers):
            on_bench: np.ndarray = (
                (np.abs(relative_world - layer.upper_world) <= BENCH_TOLERANCE_WORLD)
                & gentle
                & exposed
            )
            runs: np.ndarray = np.diff(np.r_[False, on_bench, False].astype(int))
            lengths: np.ndarray = np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)
            counts[index] += bool(
                len(lengths) and np.max(lengths) * shaping.CELL >= BENCH_MIN_WIDTH_WORLD
            )
    return tuple((counts / max(1, len(sections))).tolist())


def measure_tributary_connectivity(
    result: CanyonResult, heights_world: np.ndarray
) -> tuple[bool, ...]:
    connected: list[bool] = []
    for reach in result.reaches[1:]:
        sampled_world: np.ndarray = sample_heights(
            heights_world, reach.points_world[:, 0], reach.points_world[:, 1]
        )
        assert reach.parent_index is not None
        parent: DrainageReach = result.reaches[reach.parent_index]
        assert reach.junction_index is not None
        joins: bool = bool(
            np.array_equal(
                reach.points_world[-1], parent.points_world[reach.junction_index]
            )
        )
        descends: bool = bool(
            np.all(np.diff(sampled_world) <= BED_CONNECTIVITY_TOLERANCE_WORLD)
        )
        connected.append(joins and descends)
    return tuple(connected)


def _measure_crossing(
    section: CanyonSection, heights_world: np.ndarray
) -> CrossingSuggestion | None:
    middle: int = len(section.height_world) // MIDPOINT_DIVISOR
    bed_world: float = float(np.min(section.height_world[middle - 1 : middle + 2]))
    # Each bank is where the ground regains the parent surface on its own side; against the centre-line level a
    # parent sloping across the channel leaves the low bank short forever.
    banks: tuple[int, int] | None
    if section.parent_recovery_ratio is not None:
        banks = _find_bank_indices(
            section.parent_recovery_ratio, DECK_BANK_HEIGHT_RATIO
        )
    else:
        banks = _find_bank_indices(
            section.height_world,
            bed_world + DECK_BANK_HEIGHT_RATIO * section.depth_world,
        )
    if banks is None:
        return None
    normal: np.ndarray = np.asarray(section.normal)
    centre_world: np.ndarray = np.asarray(section.centre_world)
    start_world: np.ndarray = centre_world + section.distance_world[banks[0]] * normal
    end_world: np.ndarray = centre_world + section.distance_world[banks[1]] * normal
    bank_heights_world: tuple[float, float] = (
        float(section.height_world[banks[0]]),
        float(section.height_world[banks[1]]),
    )
    deck_world: float = max(bank_heights_world) + DECK_LIFT_WORLD
    maximum_world: np.ndarray = (
        np.asarray(heights_world.shape[::-1]) - 1
    ) * shaping.CELL
    grades_degrees: list[float] = []
    for bank_world, outward in ((start_world, -normal), (end_world, normal)):
        samples_world: np.ndarray = (
            bank_world
            + np.arange(0, APPROACH_LENGTH_WORLD + shaping.CELL, shaping.CELL)[:, None]
            * outward
        )
        if np.any(samples_world < 0) or np.any(samples_world > maximum_world):
            return None
        ground_world: np.ndarray = sample_heights(
            heights_world, samples_world[:, 0], samples_world[:, 1]
        )
        grades_degrees.extend(
            np.degrees(np.arctan(np.abs(np.diff(ground_world)) / shaping.CELL)).tolist()
        )
        grades_degrees.append(
            math.degrees(
                math.atan(abs(deck_world - ground_world[-1]) / APPROACH_LENGTH_WORLD)
            )
        )
    approach_degrees: float = max(grades_degrees)
    return CrossingSuggestion(
        tuple(start_world.tolist()),
        tuple(end_world.tolist()),
        bank_heights_world,
        float(np.linalg.norm(end_world - start_world)),
        deck_world,
        approach_degrees,
        section.along_world,
    )


def measure_crossing_at(
    heights_world: np.ndarray,
    reach: DrainageReach,
    along_world: float,
    parent_world: np.ndarray | None = None,
) -> CrossingSuggestion | None:
    sections: tuple[CanyonSection, ...] = measure_sections(
        heights_world, reach, parent_world, (along_world,)
    )
    return _measure_crossing(sections[0], heights_world) if sections else None


def suggest_crossings(
    heights_world: np.ndarray,
    reach: DrainageReach,
    parent_world: np.ndarray | None = None,
    bridge_usable_span_world: float | None = None,
) -> tuple[CrossingSuggestion, ...]:
    sections: tuple[CanyonSection, ...] = measure_sections(
        heights_world, reach, parent_world
    )
    candidates: list[CrossingSuggestion | None] = [
        _measure_crossing(section, heights_world) for section in sections
    ]
    # Generated narrows were shaped to the bridge span and graded on purpose, so they skip the approach-grade and
    # local-minimum tests the ordinary candidates below must pass.
    chosen: list[CrossingSuggestion] = []
    for section in measure_sections(
        heights_world, reach, parent_world, reach.narrows_along_world
    ):
        narrow: CrossingSuggestion | None = _measure_crossing(section, heights_world)
        if narrow is None:
            continue
        if (
            bridge_usable_span_world is None
            or narrow.width_at_deck_world <= bridge_usable_span_world
        ):
            chosen.append(narrow)
    for index in range(MIN_NARROW_NEIGHBOURS, len(candidates) - MIN_NARROW_NEIGHBOURS):
        candidate: CrossingSuggestion | None = candidates[index]
        if (
            candidate is None
            or candidate.approach_grade_degrees > MAX_APPROACH_GRADE_DEGREES
        ):
            continue
        if (
            bridge_usable_span_world is not None
            and candidate.width_at_deck_world > bridge_usable_span_world
        ):
            continue
        # A candidate within one section step of a narrow is the same crossing site.
        if any(
            abs(candidate.along_world - site.along_world) <= SECTION_STEP_WORLD
            for site in chosen
        ):
            continue
        neighbours: list[CrossingSuggestion] = [
            item
            for item in candidates[
                index - MIN_NARROW_NEIGHBOURS : index + MIN_NARROW_NEIGHBOURS + 1
            ]
            if item is not None
        ]
        if candidate.width_at_deck_world <= min(
            item.width_at_deck_world for item in neighbours
        ):
            chosen.append(candidate)
    return tuple(chosen)


def find_sealed_pockets(
    crossable_before: np.ndarray,
    crossable_after: np.ndarray,
    cut: np.ndarray,
    hubs: np.ndarray,
    min_vertex_count: int,
) -> list[np.ndarray]:
    """Uncut ground a cut sealed off from every hub, one vertex mask per pocket of at least min_vertex_count: the
    part of a crossable_after piece reaching no hub that lies off the cut and reached a hub before it. The canyon
    floor itself reaches no hub but is cut ground, and ground no hub reached before was never the cut's doing."""
    labels_before: np.ndarray
    labels_before, _ = relief_raster.label_components(crossable_before | hubs)
    hub_labels_before: list[int] = sorted(set(labels_before[hubs].tolist()) - {0})
    reached_before: np.ndarray = np.isin(labels_before, hub_labels_before)
    labels_after: np.ndarray
    labels_after, _ = relief_raster.label_components(crossable_after | hubs)
    hub_labels_after: list[int] = sorted(set(labels_after[hubs].tolist()))
    sealed_labels: np.ndarray = np.where(
        ~cut & reached_before & ~np.isin(labels_after, hub_labels_after), labels_after, 0
    )
    vertex_counts: np.ndarray = np.bincount(sealed_labels.ravel())
    return [
        sealed_labels == label
        for label in np.flatnonzero(vertex_counts >= min_vertex_count)
        if label != 0
    ]

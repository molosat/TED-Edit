"""Generate dry drainage networks by cutting a tilted, layered parent terrain.
Bridge narrows shape rock banks; document writes, roads and bridge objects belong to callers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from tededit import paths, shaping, terrain_noise
from . import canyon_measurements, relief_raster, water_profile
from tededit.terrain import sample_heights

HALF_RATIO = 0.5
MIN_CHANNEL_POINTS = 2
COORDINATE_DIMENSIONS = 2
BANK_SIDE_COUNT = 2
MIDPOINT_DIVISOR = 2
REACH_SAMPLE_WORLD = 40.0
CORRELATION_WORLD = 600.0
WIDTH_VARIATION_RATIO = 0.85
BANK_ASYMMETRY_RATIO = 0.65
GRADE_VARIATION_RATIO = 0.65
MIN_BED_GRADE_RATIO = 0.003
# The main bed sits at most this multiple of the depth below the local rim, under the 1.3 ceiling the cut is judged by
# (test_canyon_sizing.MAX_CUT_TO_DEPTH_RATIO): walls, talus and settling of overlapping beds deepen a few spots more.
BED_MAX_CUT_RATIO = 1.2
# Samples across the floor band when finding the local rim; more catch narrower crests at a higher cost.
RIM_BAND_SAMPLE_COUNT = 9
# A canyon over this share of the play area leaves too little open ground to fight over; an earlier run took a third.
MAX_FOOTPRINT_SHARE_OF_PLAY_RATIO = 0.25
RIM_RETREAT_VARIATION_RATIO = 0.65
RIM_CORRELATION_WORLD = 220.0
LAYER_THICKNESS_VARIATION_RATIO = 0.22
HARD_LAYER_SHARE_RATIO = 0.65
LAYER_STACK_PADDING_WORLD = 160.0
SEDIMENT_FILL_WORLD = 5.0
TALUS_HEIGHT_RATIO = 0.09
TALUS_REACH_WORLD = 80.0
FAN_REACH_WORLD = 180.0
FAN_HEIGHT_WORLD = 9.0
FAN_CENTRE_CLEARANCE_RATIO = 0.22
FLOOR_SMOOTH_BLEND_RATIO = 0.25
SMOOTH_NEIGHBOURS = 5
BED_HOLD_CELLS = 2
RESERVATION_FADE_WORLD = 240.0
HEAD_TAPER_WORLD = 260.0
TRIBUTARY_COUNT = 4
TRIBUTARY_JUNCTION_MIN_RATIO = 0.2
TRIBUTARY_JUNCTION_MAX_RATIO = 0.85
TRIBUTARY_ANGLE_RANGE_DEGREES = (35.0, 65.0)
TRIBUTARY_LENGTH_RANGE_WORLD = (650.0, 1200.0)
TRIBUTARY_WIDTH_RATIO = 0.38
TRIBUTARY_MIN_LENGTH_WORLD = 200.0
TRIBUTARY_RAMP_GRADE_RATIO = 0.14
REMNANT_CHANCE_RATIO = 0.35
REMNANT_RADIUS_WORLD = 65.0
REMNANT_CAP_DROP_WORLD = 8.0
MIN_INCISION_WORLD = 0.1
NOISE_SEED_STRIDE = 101
DEFAULT_SEED = 1
DRAINAGE_SETTLE_PASSES = 24
DRAINAGE_RISE_TOLERANCE_WORLD = 0.01
ENDPOINT_OVERLAP_WORLD: float = math.sqrt(COORDINATE_DIMENSIONS) * shaping.CELL
MIN_BEND_RADIUS_CELLS = 4
CENTRELINE_FAIRING_PASSES = 512
CENTRELINE_FAIRING_BLEND_RATIO = 0.25
CENTRELINE_CHANGE_TOLERANCE_WORLD = 0.1
FAIRING_NEIGHBOUR_COUNT = 2
TRIBUTARY_CURVE_LENGTH_RANGE_RATIO = (0.12, 0.3)
TRIBUTARY_HEAD_WIDTH_RATIO = 0.12
TRIBUTARY_MOUTH_MIN_WORLD = 140.0
TRIBUTARY_HEAD_INCISE_POWER = 1.6
TRIBUTARY_BRANCH_LENGTH_RATIO = 0.55
TRIBUTARY_PRIMARY_SHARE_RATIO = 0.5
TRIBUTARY_JUNCTION_JITTER_RATIO = 0.08
BENCH_VARIATION_RATIO = 1.6
BENCH_CORRELATION_WORLD = 320.0
CLIFF_CORRELATION_WORLD = 700.0
CLIFF_RETREAT_MIN_RATIO = 0.08
CLIFF_RETREAT_SPAN_RATIO = 1.4
CLIFF_RETREAT_BASE_RATIO = 0.8
CLIFF_RETREAT_MAX_RATIO = 1.8
TALUS_PATCH_VARIATION_RATIO = 0.9
SEDIMENT_PATCH_THRESHOLD_RATIO = -0.15
SEDIMENT_CHANNEL_CLEAR_RATIO = 0.28
RIM_WEATHERING_WORLD = 140.0
RIM_WEATHERING_COVERAGE_RATIO = 0.55
BENCH_DEBRIS_HEIGHT_WORLD = 28.0
BENCH_DEBRIS_THRESHOLD_RATIO = 0.55
RIM_DISPLACEMENT_SCALES_WORLD = (550.0, 230.0, 90.0)
RIM_DISPLACEMENT_AMPLITUDES_WORLD = (80.0, 50.0, 20.0)
RIM_DISPLACEMENT_FADE_WORLD = 80.0
RESERVATION_SPUR_MIN_WORLD = 30.0
RESERVATION_SPUR_VARIATION_WORLD = 70.0
RESERVATION_SPUR_SCALE_WORLD = 180.0
SMOOTHSTEP_CUBIC_FACTOR = 3
SMOOTHSTEP_QUADRATIC_FACTOR = 2
BENCH_EMERGENCE_HEIGHT_WORLD = 30.0
TOP_WALL_CAP_HEIGHT_WORLD = 35.0
OUTLET_FLARE_LENGTH_WORLD = 240.0
OUTLET_FLARE_WIDTH_WORLD = 60.0
OUTLET_WALL_SPREAD_RATIO = 2.5
BANK_PARAMETER_SMOOTH_PASSES = 16
BANK_PARAMETER_BLEND_WORLD = 80.0
MASSIF_ROUTE_MAX_SHIFT_WORLD = 80.0
MASSIF_ROUTE_BAND_SHARE_RATIO = 0.25
MASSIF_ROUTE_STEP_WORLD = 20.0
MASSIF_ROUTE_MIN_GAIN_WORLD = 8.0
MASSIF_ROUTE_SHIFT_COST_RATIO = 0.1
MASSIF_ROUTE_SMOOTH_PASSES = 24
MASSIF_TALUS_MAX_HEIGHT_WORLD = 65.0
DEFAULT_CROSSING_COUNT = 2
NARROW_END_MARGIN_WORLD = 600.0
NARROW_TAPER_LENGTH_WORLD = 280.0
NARROW_THROAT_HALF_LENGTH_WORLD = 40.0
NARROW_HALF_LENGTH_WORLD: float = (
    NARROW_TAPER_LENGTH_WORLD + NARROW_THROAT_HALF_LENGTH_WORLD
)
NARROW_APPROACH_CLEARANCE_WORLD: float = canyon_measurements.APPROACH_LENGTH_WORLD
NARROW_SPAN_MARGIN_WORLD = 20.0
NARROW_WALL_RUN_WORLD: float = shaping.CELL
# Bilinear terrain sampling and transect rounding can each add a grid diagonal to the full span.
NARROW_RASTER_ALLOWANCE_WORLD: float = math.sqrt(COORDINATE_DIMENSIONS) * shaping.CELL
# A narrow may slide along the course from its target at most the closest spacing two narrows may keep: further, it
# leaves the stretch it was aimed at and can reach a neighbour's target. Past it the narrow is left out and reported.
# a narrow aimed at along 1,481 slid 1,257 units, past the base axis, so both bridges stood on one flank.
NARROW_MAX_SLIDE_WORLD: float = BANK_SIDE_COUNT * NARROW_HALF_LENGTH_WORLD
# A canyon is a dry river course, so its centreline keeps under shipped natural rivers' longest straight reach.
# Shipped dry canyons give no comparable figure: a floor-skeleton probe read an earlier run own 2,814-unit ruler canyon as 551
# (the skeleton wanders with the rims), and shipped skeletons top out at 1,006 (Felucia) and 871 (Naboo).
MAX_CANYON_STRAIGHT_REACH_WORLD: float = water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD
# A course over that ceiling takes a river's meanders (terrain_noise.meander_curve with_river_meanders), redrawn with
# other seeds at most this many times in all. A river's broad bends are left out: they swing a map-side course by
# hundreds of units, off the line the agent placed between bases and holds. Retry seeds step by a large prime so they
# miss terrain_noise's seed offsets.
CANYON_BEND_ATTEMPTS = 8
CANYON_BEND_RETRY_SEED_STEP = 7919
MAIN_JUNCTION_TANGENT_HALF_SPAN_SAMPLES: int = round(
    terrain_noise.RIVER_MEANDER_WAVELENGTH_WORLD * HALF_RATIO / REACH_SAMPLE_WORLD
)


@dataclass(frozen=True)
class CanyonParameters:
    """Class priors in world units; callers may replace fields with measured statistics."""

    depth_world: float
    floor_width_world: float
    layer_thickness_world: float
    hard_slope_degrees: float
    soft_run_per_rise_ratio: float
    bench_width_world: float
    bed_grade_ratio: float


# These are morphological priors, not fits to shipped rasters or statistical gates. The gorge's floor was 360 wide
# until an earlier run, where its near-vertical walls left the floor as nearly all of a footprint of 0.23 of the play area.
CLASS_DEFAULTS: dict[str, CanyonParameters] = {
    "broad_desert_valley": CanyonParameters(
        depth_world=135.0, floor_width_world=380.0, layer_thickness_world=70.0, hard_slope_degrees=58.0,
        soft_run_per_rise_ratio=4.0, bench_width_world=90.0, bed_grade_ratio=0.012),
    "narrow_bedrock_gorge": CanyonParameters(
        depth_world=245.0, floor_width_world=300.0, layer_thickness_world=110.0, hard_slope_degrees=82.0,
        soft_run_per_rise_ratio=0.45, bench_width_world=20.0, bed_grade_ratio=0.018),
    "stepped_canyon": CanyonParameters(
        depth_world=210.0, floor_width_world=280.0, layer_thickness_world=90.0, hard_slope_degrees=80.0,
        soft_run_per_rise_ratio=1.4, bench_width_world=100.0, bed_grade_ratio=0.016),
}
# A default depth stays within this multiple of the reference's p5-p95 playable height range: an earlier run Tatooine spans
# 139 world units, and canyons 1.7-2.7 times that deep took a third of the play area.
DEFAULT_DEPTH_TO_REFERENCE_RANGE_RATIO = 1.5


def choose_class_parameters(
    landform_class: str, reference_height_range_world: float | None
) -> CanyonParameters:
    """The class priors with the depth capped by the reference's relief; None keeps the prior depth. Callers measure
    the range with canyon_measurements.measure_playable_height_range_world. Until an earlier run integration wires it in,
    tools_canyon.generate_canyon still reads CLASS_DEFAULTS directly."""
    prior: CanyonParameters = CLASS_DEFAULTS[landform_class]
    if reference_height_range_world is None:
        return prior
    depth_cap_world: float = DEFAULT_DEPTH_TO_REFERENCE_RANGE_RATIO * reference_height_range_world
    return replace(prior, depth_world=min(prior.depth_world, depth_cap_world))


@dataclass(frozen=True)
class RockLayer:
    lower_world: float
    upper_world: float
    is_hard: bool


@dataclass(frozen=True)
class DrainageReach:
    points_world: np.ndarray
    along_world: np.ndarray
    bed_world: np.ndarray
    width_world: np.ndarray
    parent_index: int | None
    junction_index: int | None
    narrows_along_world: tuple[float, ...] = ()


@dataclass(frozen=True)
class NarrowPlacement:
    """Where a bridge narrow was aimed along the main channel and where it was cut; placed is None when no site
    within NARROW_MAX_SLIDE_WORLD of the target fitted."""

    target_along_world: float
    placed_along_world: float | None

    @property
    def slide_world(self) -> float | None:
        if self.placed_along_world is None:
            return None
        return self.placed_along_world - self.target_along_world


@dataclass(frozen=True)
class CanyonResult:
    heights_world: np.ndarray
    changed: np.ndarray
    sediment: np.ndarray
    talus: np.ndarray
    fans: np.ndarray
    layer_indices: np.ndarray
    layers: tuple[RockLayer, ...]
    tilt_world: np.ndarray
    reaches: tuple[DrainageReach, ...]
    remnant_count: int
    parent_world: np.ndarray
    centreline_adjusted: bool
    rim_weathering: np.ndarray
    bridge_usable_span_world: float | None = None
    # Longest straight reaches of the faired drawn centreline and of the cut one; the course was bent when the drawn
    # one passed MAX_CANYON_STRAIGHT_REACH_WORLD.
    drawn_straight_reach_world: float = 0.0
    longest_straight_reach_world: float = 0.0
    narrow_placements: tuple[NarrowPlacement, ...] = ()
    size: canyon_measurements.CanyonSizeMeasurements | None = None
    warnings: tuple[str, ...] = ()
    # Per tributary (reaches[1:]), its number in _build_tributaries' draw order, as dropped_tributary_numbers names it.
    tributary_numbers: tuple[int, ...] = ()


def _sample_curve(points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lengths_world: np.ndarray = np.linalg.norm(np.diff(points_world, axis=0), axis=1)
    if np.any(lengths_world == 0):
        raise ValueError("Consecutive channel points must differ")
    arc_world: np.ndarray = np.r_[0.0, np.cumsum(lengths_world)]
    samples_world: np.ndarray = np.linspace(
        0, arc_world[-1], math.ceil(arc_world[-1] / REACH_SAMPLE_WORLD) + 1
    )
    curve_world: np.ndarray = np.column_stack(
        [
            np.interp(samples_world, arc_world, points_world[:, axis])
            for axis in range(COORDINATE_DIMENSIONS)
        ]
    )
    return curve_world, samples_world


def _fair_centreline(points_world: np.ndarray) -> tuple[np.ndarray, bool]:
    curve_world: np.ndarray
    _along_world: np.ndarray
    curve_world, _along_world = _sample_curve(points_world)
    original_world: np.ndarray = curve_world.copy()
    minimum_radius_world: float = MIN_BEND_RADIUS_CELLS * shaping.CELL
    for _ in range(CENTRELINE_FAIRING_PASSES):
        segments_world: np.ndarray = np.diff(curve_world, axis=0)
        lengths_world: np.ndarray = np.linalg.norm(segments_world, axis=1)
        tangents: np.ndarray = segments_world / lengths_world[:, None]
        curvature: np.ndarray = np.linalg.norm(np.diff(tangents, axis=0), axis=1)
        curvature /= HALF_RATIO * (lengths_world[:-1] + lengths_world[1:])
        if not np.any(curvature > 1 / minimum_radius_world):
            break
        # Fixed endpoints and convex averaging keep the outlet exact and the curve inside the map.
        curve_world[1:-1] += CENTRELINE_FAIRING_BLEND_RATIO * (
            curve_world[:-2]
            + curve_world[2:]
            - FAIRING_NEIGHBOUR_COUNT * curve_world[1:-1]
        )
    else:
        # A sub-grid hairpin has no resolvable bed; use its endpoint chord rather than reject the tool.
        curve_world = np.linspace(points_world[0], points_world[-1], len(curve_world))
    is_adjusted: bool = bool(
        np.max(np.linalg.norm(curve_world - original_world, axis=1))
        > CENTRELINE_CHANGE_TOLERANCE_WORLD
    )
    return curve_world, is_adjusted


def _bend_straight_course(
    points_world: np.ndarray, width_world: float, seed: int, maximum_world: np.ndarray
) -> np.ndarray:
    """The faired centreline with a river's meanders across it, redrawn with other seeds (CANYON_BEND_ATTEMPTS)
    until no reach runs straighter than MAX_CANYON_STRAIGHT_REACH_WORLD; both ends stay where they were drawn.
    Raises naming the drawn straight reach when no attempt gets under the ceiling."""
    shortest_world: float = math.inf
    for attempt in range(CANYON_BEND_ATTEMPTS):
        bent_world: np.ndarray
        bent_world, _ = terrain_noise.meander_curve(
            tuple(map(tuple, points_world)),
            width_world,
            meander_ratio=0.0,
            seed=seed + attempt * CANYON_BEND_RETRY_SEED_STEP,
            with_river_meanders=True,
        )
        # The bend offsets vanish at the ends only to rounding; an outlet must sit exactly on the map edge.
        bent_world[[0, -1]] = points_world[[0, -1]]
        faired_world: np.ndarray
        faired_world, _ = _fair_centreline(np.clip(bent_world, 0, maximum_world))
        reach_world: float = water_profile.measure_longest_straight_reach_world(faired_world)
        if reach_world <= MAX_CANYON_STRAIGHT_REACH_WORLD:
            return faired_world
        shortest_world = min(shortest_world, reach_world)
    drawn: water_profile.StraightReach = water_profile.find_longest_straight_reach(points_world)
    raise ValueError(
        f"The channel runs straight for {drawn.length_world:.0f} world units from "
        f"({drawn.start_world[0]:.0f}, {drawn.start_world[1]:.0f}) to ({drawn.end_world[0]:.0f}, "
        f"{drawn.end_world[1]:.0f}), past the {MAX_CANYON_STRAIGHT_REACH_WORLD:.0f}-unit ceiling of natural "
        f"channels, and bent redraws still kept {shortest_world:.0f}; draw a bend in that reach"
    )


def _build_drainage_field(
    reach: DrainageReach, shape: tuple[int, ...], radius_world: float
) -> paths.PathField:
    tangents: np.ndarray = np.array(
        (
            reach.points_world[1] - reach.points_world[0],
            reach.points_world[-1] - reach.points_world[-2],
        )
    )
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    maximum_world: np.ndarray = (np.asarray(shape[::-1]) - 1) * shaping.CELL
    extension_world: np.ndarray = np.full(BANK_SIDE_COUNT, ENDPOINT_OVERLAP_WORLD)
    for index, endpoint in enumerate(reach.points_world[[0, -1]]):
        if np.any((endpoint == 0) | (endpoint == maximum_world)):
            extension_world[index] = float(np.linalg.norm(maximum_world))
    # Boundary reaches continue beyond the frame; interior ends have round caps, not road-style end planes.
    extended_world: np.ndarray = np.vstack(
        (
            reach.points_world[0] - extension_world[0] * tangents[0],
            reach.points_world,
            reach.points_world[-1] + extension_world[-1] * tangents[1],
        )
    )
    along_world: np.ndarray = np.r_[
        -extension_world[0],
        reach.along_world,
        reach.along_world[-1] + extension_world[-1],
    ]
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(shape) * shaping.CELL
    distance_world: np.ndarray = np.full(shape, np.inf)
    nearest_along_world: np.ndarray = np.zeros(shape)
    side: np.ndarray = np.zeros(shape, dtype=np.int8)
    for index, (start_world, end_world) in enumerate(pairwise(extended_world)):
        direction_world: np.ndarray = end_world - start_world
        length_world: float = float(np.linalg.norm(direction_world))
        offset_x_world: np.ndarray = cols_world - start_world[0]
        offset_y_world: np.ndarray = rows_world - start_world[1]
        fraction: np.ndarray = np.clip(
            (offset_x_world * direction_world[0] + offset_y_world * direction_world[1])
            / np.square(length_world),
            0,
            1,
        )
        candidate_world: np.ndarray = np.hypot(
            offset_x_world - fraction * direction_world[0],
            offset_y_world - fraction * direction_world[1],
        )
        nearer: np.ndarray = candidate_world < distance_world
        distance_world[nearer] = candidate_world[nearer]
        nearest_along_world[nearer] = (along_world[index] + fraction * length_world)[
            nearer
        ]
        side[nearer] = np.sign(
            direction_world[0] * offset_y_world - direction_world[1] * offset_x_world
        )[nearer]
    return paths.PathField(
        slice(0, shape[0]),
        slice(0, shape[1]),
        distance_world,
        nearest_along_world,
        side,
        distance_world <= radius_world,
    )


def _correlated_series(along_world: np.ndarray, seed: int) -> np.ndarray:
    return terrain_noise.value_noise(
        along_world / CORRELATION_WORLD, np.zeros_like(along_world), seed
    )


def _fit_parent_tilt(heights_world: np.ndarray) -> np.ndarray:
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(heights_world.shape, dtype=float) * shaping.CELL
    design: np.ndarray = np.column_stack(
        (cols_world.ravel(), rows_world.ravel(), np.ones(heights_world.size))
    )
    coefficients: np.ndarray = np.linalg.lstsq(
        design, heights_world.ravel(), rcond=None
    )[0]
    # Keeping the intercept in the layer elevations makes their datum inspectable.
    return coefficients[0] * cols_world + coefficients[1] * rows_world


def _build_layers(
    parent_world: np.ndarray,
    tilt_world: np.ndarray,
    lowest_world: float,
    parameters: CanyonParameters,
    rng: np.random.Generator,
) -> tuple[RockLayer, ...]:
    lower_world: float = (
        lowest_world - float(np.max(tilt_world)) - LAYER_STACK_PADDING_WORLD
    )
    ceiling_world: float = (
        float(np.max(parent_world - tilt_world)) + LAYER_STACK_PADDING_WORLD
    )
    layers: list[RockLayer] = []
    while lower_world < ceiling_world:
        thickness_world: float = parameters.layer_thickness_world * float(
            rng.uniform(
                1 - LAYER_THICKNESS_VARIATION_RATIO, 1 + LAYER_THICKNESS_VARIATION_RATIO
            )
        )
        hard_top_world: float = lower_world + thickness_world * HARD_LAYER_SHARE_RATIO
        layers.extend(
            (
                RockLayer(lower_world, hard_top_world, True),
                RockLayer(hard_top_world, lower_world + thickness_world, False),
            )
        )
        lower_world += thickness_world
    return tuple(layers)


def _build_main_reach(
    parent_world: np.ndarray,
    points_world: np.ndarray,
    parameters: CanyonParameters,
    seed: int,
) -> DrainageReach:
    curve_world: np.ndarray
    along_world: np.ndarray
    curve_world, along_world = _sample_curve(points_world)
    widths_world: np.ndarray = parameters.floor_width_world * (
        1 + WIDTH_VARIATION_RATIO * _correlated_series(along_world, seed)
    )
    rim_world: np.ndarray = _sample_local_rim_world(
        parent_world, curve_world, HALF_RATIO * widths_world * (1 + BANK_ASYMMETRY_RATIO)
    )
    grades_ratio: np.ndarray = parameters.bed_grade_ratio * (
        1
        + GRADE_VARIATION_RATIO
        * _correlated_series(along_world, seed + NOISE_SEED_STRIDE)
    )
    drops_world: np.ndarray = np.r_[
        0.0, np.cumsum(np.diff(along_world) * grades_ratio[1:])
    ]
    target_bed_world: np.ndarray = rim_world - parameters.depth_world
    maximum_world: np.ndarray = (
        np.asarray(parent_world.shape[::-1]) - 1
    ) * shaping.CELL
    is_interior_head: bool = bool(
        np.all(curve_world[0] > 0) and np.all(curve_world[0] < maximum_world)
    )
    if is_interior_head:
        # An interior source meets its parent surface instead of ending in a rectangular excavation face.
        target_bed_world += parameters.depth_world * np.exp(-along_world / HEAD_TAPER_WORLD)
    # The bed descends at least by the grade. It follows upstream hollows downstream, so it incises a massif in the way,
    # but never sits more than BED_MAX_CUT_RATIO times the depth below any rim downstream: a massif too high for that
    # lifts the bed upstream of it, which then cuts shallower than asked.
    graded_target_world: np.ndarray = np.minimum.accumulate(target_bed_world + drops_world)
    deepest_world: np.ndarray = rim_world - BED_MAX_CUT_RATIO * parameters.depth_world
    graded_floor_world: np.ndarray = np.maximum.accumulate((deepest_world + drops_world)[::-1])[::-1]
    bed_world: np.ndarray = np.maximum(graded_target_world, graded_floor_world) - drops_world
    return DrainageReach(curve_world, along_world, bed_world, widths_world, None, None)


def _sample_local_rim_world(
    parent_world: np.ndarray, curve_world: np.ndarray, half_band_world: np.ndarray
) -> np.ndarray:
    """The highest parent ground across the channel floor band at each centreline sample. Depth is cut below it,
    not below the centreline, so a course along a valley side or over a crest is not cut deeper than asked."""
    tangents: np.ndarray = np.gradient(curve_world, axis=0)
    normals: np.ndarray = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    offsets_ratio: np.ndarray = np.linspace(-1, 1, RIM_BAND_SAMPLE_COUNT)
    maximum_world: np.ndarray = (np.asarray(parent_world.shape[::-1]) - 1) * shaping.CELL
    band_world: np.ndarray = np.clip(
        curve_world
        + offsets_ratio[:, None, None] * half_band_world[None, :, None] * normals,
        0,
        maximum_world,
    )
    return np.max(sample_heights(parent_world, band_world[..., 0], band_world[..., 1]), axis=0)


def _route_around_massifs(
    parent_world: np.ndarray, reach: DrainageReach, held: np.ndarray
) -> DrainageReach:
    tangents: np.ndarray = np.gradient(reach.points_world, axis=0)
    normals: np.ndarray = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    limit_world: np.ndarray = np.minimum(
        MASSIF_ROUTE_MAX_SHIFT_WORLD, reach.width_world * MASSIF_ROUTE_BAND_SHARE_RATIO
    )
    offsets_world: np.ndarray = np.arange(
        -MASSIF_ROUTE_MAX_SHIFT_WORLD,
        MASSIF_ROUTE_MAX_SHIFT_WORLD + MASSIF_ROUTE_STEP_WORLD,
        MASSIF_ROUTE_STEP_WORLD,
    )
    offsets_world = np.clip(offsets_world[:, None], -limit_world, limit_world)
    candidates_world: np.ndarray = (
        reach.points_world + offsets_world[:, :, None] * normals
    )
    maximum_world: np.ndarray = (
        np.asarray(parent_world.shape[::-1]) - 1
    ) * shaping.CELL
    candidates_world = np.clip(candidates_world, 0, maximum_world)
    candidate_heights_world: np.ndarray = sample_heights(
        parent_world, candidates_world[:, :, 0], candidates_world[:, :, 1]
    )
    cost_world: np.ndarray = (
        candidate_heights_world + MASSIF_ROUTE_SHIFT_COST_RATIO * np.abs(offsets_world)
    )
    best: np.ndarray = np.argmin(cost_world, axis=0)
    indices: np.ndarray = np.arange(len(reach.points_world))
    original_heights_world: np.ndarray = sample_heights(
        parent_world, *reach.points_world.T
    )
    gain_world: np.ndarray = original_heights_world - cost_world[best, indices]
    shifts_world: np.ndarray = np.where(
        gain_world >= MASSIF_ROUTE_MIN_GAIN_WORLD, offsets_world[best, indices], 0
    )
    shifts_world[[0, -1]] = 0
    for _ in range(MASSIF_ROUTE_SMOOTH_PASSES):
        shifts_world[1:-1] += CENTRELINE_FAIRING_BLEND_RATIO * (
            shifts_world[:-2]
            + shifts_world[2:]
            - FAIRING_NEIGHBOUR_COUNT * shifts_world[1:-1]
        )
    shifts_world = np.clip(shifts_world, -limit_world, limit_world)
    shifted_world: np.ndarray = np.clip(
        reach.points_world + shifts_world[:, None] * normals, 0, maximum_world
    )
    routed: DrainageReach = replace(reach, points_world=shifted_world)
    # Saddle seeking is optional; reservations retain priority over even a lower route.
    return reach if _intersects_reservation(routed, held) else routed


def _intersects_reservation(reach: DrainageReach, reserved: np.ndarray) -> bool:
    cells: np.ndarray = np.rint(reach.points_world / shaping.CELL).astype(int)
    distance_world: np.ndarray = (
        relief_raster.measure_distance_cells(reserved) * shaping.CELL
    )
    return (
        bool(
            np.any(
                distance_world[cells[:, 1], cells[:, 0]]
                < RESERVATION_FADE_WORLD + BED_HOLD_CELLS * shaping.CELL
            )
        )
        if reserved.any()
        else False
    )


def _build_tributaries(
    parent_world: np.ndarray,
    main: DrainageReach,
    reserved: np.ndarray,
    count: int,
    seed: int,
    dropped_numbers: frozenset[int],
) -> tuple[tuple[DrainageReach, ...], tuple[int, ...]]:
    """The tributaries and their numbers in draw order. A dropped number is drawn but left out, so every other
    tributary is drawn as it was."""
    rng: np.random.Generator = np.random.default_rng(seed)
    tributaries: list[DrainageReach] = []
    numbers: list[int] = []
    maximum_world: np.ndarray = (
        np.asarray(parent_world.shape[::-1]) - 1
    ) * shaping.CELL
    primary_count: int = math.ceil(count * TRIBUTARY_PRIMARY_SHARE_RATIO)
    junction_ratios: np.ndarray = np.linspace(
        TRIBUTARY_JUNCTION_MIN_RATIO, TRIBUTARY_JUNCTION_MAX_RATIO, primary_count
    )
    for number in range(count):
        parent_index: int = 0
        parent: DrainageReach = main
        ratio: float = float(junction_ratios[number % max(1, primary_count)])
        if number >= primary_count and tributaries:
            parent_index = 1 + (number - primary_count) % len(tributaries)
            parent = tributaries[parent_index - 1]
            ratio = HALF_RATIO
        ratio += float(
            rng.uniform(
                -TRIBUTARY_JUNCTION_JITTER_RATIO, TRIBUTARY_JUNCTION_JITTER_RATIO
            )
        )
        junction_index: int = round(ratio * (len(parent.points_world) - 1))
        junction_world: np.ndarray = parent.points_world[junction_index]
        # The main channel may carry meanders (_bend_straight_course) whose local tangent swings about 30 degrees,
        # which turned tributaries back along the main canyon; its course direction is read across one wavelength.
        tangent_reach: int = (
            MAIN_JUNCTION_TANGENT_HALF_SPAN_SAMPLES if parent_index == 0 else 1
        )
        downstream: np.ndarray = (
            parent.points_world[min(junction_index + tangent_reach, len(parent.points_world) - 1)]
            - parent.points_world[max(junction_index - tangent_reach, 0)]
        )
        downstream /= np.linalg.norm(downstream)
        normal: np.ndarray = np.array((-downstream[1], downstream[0]))
        angle_radians: float = math.radians(
            float(rng.uniform(*TRIBUTARY_ANGLE_RANGE_DEGREES))
        )
        side_sign: int = -1 if number % BANK_SIDE_COUNT else 1
        upstream: np.ndarray = -downstream * math.cos(
            angle_radians
        ) + side_sign * normal * math.sin(angle_radians)
        junction_bed_world: float = float(parent.bed_world[junction_index])
        junction_ground_world: float = float(
            sample_heights(parent_world, *junction_world)
        )
        ramp_length_world: float = (
            junction_ground_world - junction_bed_world
        ) / TRIBUTARY_RAMP_GRADE_RATIO
        length_world: float = max(
            float(rng.uniform(*TRIBUTARY_LENGTH_RANGE_WORLD)), ramp_length_world
        )
        if parent_index:
            length_world *= TRIBUTARY_BRANCH_LENGTH_RATIO
        head_world: np.ndarray = np.clip(
            junction_world + upstream * length_world, 0, maximum_world
        )
        if np.linalg.norm(head_world - junction_world) < TRIBUTARY_MIN_LENGTH_WORLD:
            continue
        curve_world: np.ndarray
        along_world: np.ndarray
        curve_world, along_world = _sample_curve(np.array((head_world, junction_world)))
        # Zero bow derivative at the mouth prevents a branch from overshooting downstream then draining uphill to its parent.
        chord_world: np.ndarray = junction_world - head_world
        bend_normal: np.ndarray = np.array(
            (-chord_world[1], chord_world[0])
        ) / np.linalg.norm(chord_world)
        progress_ratio: np.ndarray = along_world / along_world[-1]
        curve_world += (
            side_sign
            * float(
                np.random.default_rng(seed + number * NOISE_SEED_STRIDE).uniform(
                    *TRIBUTARY_CURVE_LENGTH_RANGE_RATIO
                )
            )
            * along_world[-1]
            * np.square(np.sin(math.pi * progress_ratio))[:, None]
            * bend_normal
        )
        curve_world = np.clip(curve_world, 0, maximum_world)
        curve_world, along_world = _sample_curve(curve_world)
        ground_world: np.ndarray = sample_heights(
            parent_world, curve_world[:, 0], curve_world[:, 1]
        )
        head_bed_world: float = float(ground_world[0])
        if head_bed_world <= junction_bed_world:
            continue
        progress_ratio = along_world / along_world[-1]
        bed_world: np.ndarray = (
            head_bed_world
            + (junction_bed_world - head_bed_world)
            * progress_ratio**TRIBUTARY_HEAD_INCISE_POWER
        )
        width_world: np.ndarray = (
            parent.width_world[junction_index]
            * TRIBUTARY_WIDTH_RATIO
            * (
                1
                + WIDTH_VARIATION_RATIO * _correlated_series(along_world, seed + number)
            )
        )
        width_world = np.maximum(TRIBUTARY_MOUTH_MIN_WORLD, width_world)
        width_world *= (
            TRIBUTARY_HEAD_WIDTH_RATIO
            + (1 - TRIBUTARY_HEAD_WIDTH_RATIO) * progress_ratio
        )
        width_world = np.maximum(shaping.CELL, width_world)
        reach: DrainageReach = DrainageReach(
            curve_world,
            along_world,
            bed_world,
            width_world,
            parent_index,
            junction_index,
        )
        if number not in dropped_numbers and not _intersects_reservation(reach, reserved):
            tributaries.append(reach)
            numbers.append(number)
    return tuple(tributaries), tuple(numbers)


def _cut_layered_section(
    parent_world: np.ndarray,
    tilt_world: np.ndarray,
    bed_world: np.ndarray,
    distance_world: np.ndarray,
    retreat_ratio: np.ndarray,
    layers: tuple[RockLayer, ...],
    parameters: CanyonParameters,
    cols_world: np.ndarray,
    rows_world: np.ndarray,
    seed: int,
) -> np.ndarray:
    surface_world: np.ndarray = bed_world.copy()
    used_run_world: np.ndarray = np.zeros_like(bed_world)
    for index, layer in enumerate(layers):
        lower_world: np.ndarray = np.maximum(bed_world, layer.lower_world + tilt_world)
        upper_world: np.ndarray = np.minimum(
            parent_world, layer.upper_world + tilt_world
        )
        rise_world: np.ndarray = np.maximum(0, upper_world - lower_world)
        cap_rise_world: np.ndarray = np.zeros_like(rise_world)
        if not layer.is_hard:
            # An exposed soft stratum still has a resistant crest: a sharp break reads from game height.
            cap_rise_world = np.where(
                upper_world == parent_world,
                np.minimum(rise_world, TOP_WALL_CAP_HEIGHT_WORLD),
                0,
            )
        rise_world -= cap_rise_world
        run_ratio: float = (
            1 / math.tan(math.radians(parameters.hard_slope_degrees))
            if layer.is_hard
            else parameters.soft_run_per_rise_ratio
        )
        run_world: np.ndarray = rise_world * run_ratio * retreat_ratio
        fraction: np.ndarray = np.clip(
            (distance_world - used_run_world)
            / np.maximum(run_world, MIN_INCISION_WORLD),
            0,
            1,
        )
        surface_world += rise_world * fraction
        used_run_world += run_world
        cap_run_world: np.ndarray = (
            cap_rise_world
            * retreat_ratio
            / math.tan(math.radians(parameters.hard_slope_degrees))
        )
        surface_world += cap_rise_world * np.clip(
            (distance_world - used_run_world)
            / np.maximum(cap_run_world, MIN_INCISION_WORLD),
            0,
            1,
        )
        used_run_world += cap_run_world
        if layer.is_hard:
            # Bench tops follow the same stratum even where the bed descends below a different layer.
            bench_ratio: np.ndarray = np.maximum(
                0,
                1
                + BENCH_VARIATION_RATIO
                * terrain_noise.value_noise(
                    cols_world / BENCH_CORRELATION_WORLD,
                    rows_world / BENCH_CORRELATION_WORLD,
                    seed + index * NOISE_SEED_STRIDE,
                ),
            )
            # A newly exposed layer grows its bench continuously instead of switching on a full-width shelf.
            used_run_world += (
                parameters.bench_width_world
                * retreat_ratio
                * bench_ratio
                * np.clip(rise_world / BENCH_EMERGENCE_HEIGHT_WORLD, 0, 1)
            )
    return np.minimum(parent_world, surface_world)


def _smooth_bank_parameter(
    values: np.ndarray, distance_world: np.ndarray
) -> np.ndarray:
    smoothed: np.ndarray = values.copy()
    for _ in range(BANK_PARAMETER_SMOOTH_PASSES):
        padded: np.ndarray = np.pad(smoothed, 1, mode="edge")
        smoothed = (
            smoothed
            + padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
        ) / SMOOTH_NEIGHBOURS
    blend: np.ndarray = np.clip(
        (distance_world - BED_HOLD_CELLS * shaping.CELL) / BANK_PARAMETER_BLEND_WORLD,
        0,
        1,
    )
    # Nearest-segment coordinates jump across bend bisectors; banks blend across them while beds stay exact.
    return values + blend * (smoothed - values)


def _cut_reach(
    parent_world: np.ndarray,
    tilt_world: np.ndarray,
    reach: DrainageReach,
    layers: tuple[RockLayer, ...],
    parameters: CanyonParameters,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A diagonal bounds every possible layer retreat without cropping large caller-supplied dimensions.
    reach_world: float = float(np.hypot(*parent_world.shape) * shaping.CELL)
    field: paths.PathField = _build_drainage_field(
        reach, parent_world.shape, reach_world
    )
    local_parent_world: np.ndarray = parent_world[field.rows, field.cols]
    local_tilt_world: np.ndarray = tilt_world[field.rows, field.cols]
    bank_along_world: np.ndarray = _smooth_bank_parameter(field.along, field.distance)
    bank_side: np.ndarray = _smooth_bank_parameter(
        field.side.astype(float), field.distance
    )
    bed_world: np.ndarray = np.interp(
        bank_along_world, reach.along_world, reach.bed_world
    )
    half_width_world: np.ndarray = HALF_RATIO * np.interp(
        bank_along_world, reach.along_world, reach.width_world
    )
    asymmetry_ratio: np.ndarray = BANK_ASYMMETRY_RATIO * _correlated_series(
        bank_along_world, seed + NOISE_SEED_STRIDE
    )
    half_width_world *= 1 + bank_side * asymmetry_ratio
    if reach.parent_index is None:
        outlet_progress_ratio: np.ndarray = np.clip(
            1 - (reach.along_world[-1] - bank_along_world) / OUTLET_FLARE_LENGTH_WORLD,
            0,
            1,
        )
        maximum_world: np.ndarray = (
            np.asarray(parent_world.shape[::-1]) - 1
        ) * shaping.CELL
        if np.any(
            (reach.points_world[0] == 0) | (reach.points_world[0] == maximum_world)
        ):
            # A boundary inlet is also an open canyon mouth; the camera can put either end in the foreground.
            outlet_progress_ratio = np.maximum(
                outlet_progress_ratio,
                np.clip(1 - bank_along_world / OUTLET_FLARE_LENGTH_WORLD, 0, 1),
            )
        half_width_world += (
            OUTLET_FLARE_WIDTH_WORLD * outlet_progress_ratio * outlet_progress_ratio
        )
    rows_world: np.ndarray
    cols_world: np.ndarray
    cols_world, rows_world = shaping._grid(field.rows, field.cols)
    retreat_ratio: np.ndarray = (
        1
        + RIM_RETREAT_VARIATION_RATIO
        * terrain_noise.value_noise(
            cols_world / RIM_CORRELATION_WORLD, rows_world / RIM_CORRELATION_WORLD, seed
        )
    )
    retreat_ratio *= 1 + bank_side * asymmetry_ratio
    # Shared collapse zones pinch several benches into one tall cliff; stratum elevations stay fixed.
    cliff_ratio: np.ndarray = terrain_noise.value_noise(
        cols_world / CLIFF_CORRELATION_WORLD,
        rows_world / CLIFF_CORRELATION_WORLD,
        seed + NOISE_SEED_STRIDE,
    )
    retreat_ratio *= np.clip(
        CLIFF_RETREAT_BASE_RATIO + CLIFF_RETREAT_SPAN_RATIO * cliff_ratio,
        CLIFF_RETREAT_MIN_RATIO,
        CLIFF_RETREAT_MAX_RATIO,
    )
    if reach.parent_index is None:
        # Spread the outlet shoulders into an apron so steep walls fade into the frame instead of a box notch.
        retreat_ratio *= 1 + OUTLET_WALL_SPREAD_RATIO * np.square(outlet_progress_ratio)
    outward_world: np.ndarray = field.distance - half_width_world
    displacement_world: np.ndarray = np.zeros_like(outward_world)
    for index, (scale_world, amplitude_world) in enumerate(
        zip(RIM_DISPLACEMENT_SCALES_WORLD, RIM_DISPLACEMENT_AMPLITUDES_WORLD)
    ):
        displacement_world += amplitude_world * terrain_noise.value_noise(
            cols_world / scale_world,
            rows_world / scale_world,
            seed + index * NOISE_SEED_STRIDE,
        )
    # Keep the navigable bed intact while breaking up even very narrow cliff retreats.
    outward_world -= displacement_world * np.clip(
        (field.distance - BED_HOLD_CELLS * shaping.CELL) / RIM_DISPLACEMENT_FADE_WORLD,
        0,
        1,
    )
    cut_world: np.ndarray = _cut_layered_section(
        local_parent_world,
        local_tilt_world,
        bed_world,
        outward_world,
        retreat_ratio,
        layers,
        parameters,
        cols_world,
        rows_world,
        seed,
    )
    sediment_world: np.ndarray = SEDIMENT_FILL_WORLD * (
        1 + _correlated_series(bank_along_world, seed)
    )
    floor_fraction: np.ndarray = np.clip(field.distance / half_width_world, 0, 1)
    apron_world: np.ndarray = (
        np.minimum(
            (local_parent_world - bed_world) * TALUS_HEIGHT_RATIO,
            MASSIF_TALUS_MAX_HEIGHT_WORLD,
        )
        * np.exp(-np.abs(outward_world) / TALUS_REACH_WORLD)
        * floor_fraction
        * floor_fraction
    )
    deposit_noise: np.ndarray = terrain_noise.value_noise(
        cols_world / BENCH_CORRELATION_WORLD,
        rows_world / BENCH_CORRELATION_WORLD,
        seed + NOISE_SEED_STRIDE,
    )
    apron_world *= 1 + TALUS_PATCH_VARIATION_RATIO * deposit_noise
    cut_world = np.minimum(
        local_parent_world,
        np.maximum(
            cut_world,
            bed_world + sediment_world * floor_fraction * floor_fraction + apron_world,
        ),
    )
    bench_debris_world: np.ndarray = BENCH_DEBRIS_HEIGHT_WORLD * np.maximum(
        0, deposit_noise - BENCH_DEBRIS_THRESHOLD_RATIO
    )
    cut_world = np.minimum(
        local_parent_world,
        cut_world + np.where(outward_world > 0, bench_debris_world, 0),
    )
    if reach.parent_index is not None:
        taper_ratio: np.ndarray = np.clip(bank_along_world / HEAD_TAPER_WORLD, 0, 1)
        cut_world = local_parent_world + (cut_world - local_parent_world) * taper_ratio
    surface_world: np.ndarray = parent_world.copy()
    surface_world[field.rows, field.cols] = np.where(
        field.inside, cut_world, local_parent_world
    )
    sediment: np.ndarray = np.zeros(parent_world.shape, dtype=bool)
    talus: np.ndarray = np.zeros_like(sediment)
    sediment[field.rows, field.cols] = (
        field.inside
        & (outward_world < 0)
        & (floor_fraction > SEDIMENT_CHANNEL_CLEAR_RATIO)
        & (deposit_noise > SEDIMENT_PATCH_THRESHOLD_RATIO)
    )
    talus[field.rows, field.cols] = field.inside & (
        np.abs(outward_world)
        < TALUS_REACH_WORLD * (1 + TALUS_PATCH_VARIATION_RATIO * deposit_noise)
    )
    return surface_world, sediment, talus


def _deposit_fans(
    surface_world: np.ndarray,
    parent_world: np.ndarray,
    reaches: tuple[DrainageReach, ...],
    sediment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    result_world: np.ndarray = surface_world.copy()
    fans: np.ndarray = np.zeros(surface_world.shape, dtype=bool)
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(surface_world.shape) * shaping.CELL
    for reach in reaches[1:]:
        mouth_world: np.ndarray = reach.points_world[-1]
        outward: np.ndarray = reach.points_world[-2] - mouth_world
        outward /= np.linalg.norm(outward)
        distance_world: np.ndarray = np.hypot(
            cols_world - mouth_world[0], rows_world - mouth_world[1]
        )
        projection_world: np.ndarray = (cols_world - mouth_world[0]) * outward[0] + (
            rows_world - mouth_world[1]
        ) * outward[1]
        fan_ratio: np.ndarray = np.clip(
            1 - distance_world / FAN_REACH_WORLD, 0, 1
        ) * np.clip(
            projection_world / (FAN_REACH_WORLD * FAN_CENTRE_CLEARANCE_RATIO), 0, 1
        )
        # Deposits can spread across bare channel rock, not only pre-existing sediment patches.
        fan_ratio *= parent_world - surface_world > MIN_INCISION_WORLD
        fans |= fan_ratio > 0
        result_world = np.minimum(
            parent_world, result_world + FAN_HEIGHT_WORLD * fan_ratio
        )
    return result_world, fans


def _leave_resistant_remnants(
    surface_world: np.ndarray,
    parent_world: np.ndarray,
    reaches: tuple[DrainageReach, ...],
    layers: tuple[RockLayer, ...],
    tilt_world: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, int]:
    rng: np.random.Generator = np.random.default_rng(seed)
    result_world: np.ndarray = surface_world.copy()
    count = 0
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(surface_world.shape) * shaping.CELL
    for reach in reaches[1:]:
        if rng.random() > REMNANT_CHANCE_RATIO:
            continue
        centre_world: np.ndarray = reach.points_world[
            len(reach.points_world) // MIDPOINT_DIVISOR
        ]
        tangent: np.ndarray = reach.points_world[-1] - reach.points_world[0]
        normal: np.ndarray = np.array((-tangent[1], tangent[0])) / np.linalg.norm(
            tangent
        )
        centre_world = centre_world + normal * (
            float(np.max(reach.width_world)) + REMNANT_RADIUS_WORLD
        )
        distance_world: np.ndarray = np.hypot(
            cols_world - centre_world[0], rows_world - centre_world[1]
        )
        cap_world: float = max(
            layer.upper_world
            for layer in layers
            if layer.is_hard
            and layer.upper_world < float(np.median(parent_world - tilt_world))
        )
        remnant_world: np.ndarray = cap_world + tilt_world - REMNANT_CAP_DROP_WORLD
        remnant_weight: np.ndarray = np.clip(
            (REMNANT_RADIUS_WORLD - distance_world) / shaping.CELL, 0, 1
        )
        raised_world: np.ndarray = np.maximum(result_world, remnant_world)
        candidate_world: np.ndarray = np.minimum(
            parent_world, result_world + remnant_weight * (raised_world - result_world)
        )
        if np.any(candidate_world > result_world):
            count += 1
        result_world = candidate_world
    return result_world, count


def _smooth_floor(surface_world: np.ndarray, sediment: np.ndarray) -> np.ndarray:
    padded_world: np.ndarray = np.pad(surface_world, 1, mode="edge")
    mean_world: np.ndarray = (
        surface_world
        + padded_world[:-2, 1:-1]
        + padded_world[2:, 1:-1]
        + padded_world[1:-1, :-2]
        + padded_world[1:-1, 2:]
    ) / SMOOTH_NEIGHBOURS
    return np.where(
        sediment,
        surface_world + FLOOR_SMOOTH_BLEND_RATIO * (mean_world - surface_world),
        surface_world,
    )


def _restore_drainage_beds(
    surface_world: np.ndarray, reaches: tuple[DrainageReach, ...]
) -> np.ndarray:
    result_world: np.ndarray = surface_world.copy()
    for reach in reversed(reaches):
        field: paths.PathField = _build_drainage_field(
            reach, result_world.shape, BED_HOLD_CELLS * shaping.CELL
        )
        bed_world: np.ndarray = np.interp(
            field.along, reach.along_world, reach.bed_world
        )
        local_world: np.ndarray = result_world[field.rows, field.cols]
        result_world[field.rows, field.cols] = np.where(
            field.inside, np.minimum(local_world, bed_world), local_world
        )
    return result_world


def _incise_connected_beds(
    surface_world: np.ndarray, reaches: tuple[DrainageReach, ...]
) -> tuple[np.ndarray, tuple[DrainageReach, ...]]:
    result_world: np.ndarray = surface_world.copy()
    settled: list[DrainageReach] = list(reaches)
    # Overlapping valleys can undercut an upstream bed; propagate that incision downstream, never fill a dam.
    for _ in range(DRAINAGE_SETTLE_PASSES):
        for index in reversed(range(len(settled))):
            reach: DrainageReach = settled[index]
            sampled_world: np.ndarray = sample_heights(
                result_world, reach.points_world[:, 0], reach.points_world[:, 1]
            )
            rises: np.ndarray = np.r_[
                False, np.diff(sampled_world) > DRAINAGE_RISE_TOLERANCE_WORLD
            ]
            if rises.any():
                cells: np.ndarray = (reach.points_world / shaping.CELL).astype(int)
                next_cells: np.ndarray = np.minimum(
                    cells + 1, np.asarray(result_world.shape[::-1]) - 1
                )
                # A bilinear average hides an upstream low corner. Cut below that corner
                # rather than approaching its elevation asymptotically; valid source contacts stay intact.
                lowest_world: np.ndarray = np.minimum.reduce(
                    (
                        result_world[cells[:, 1], cells[:, 0]],
                        result_world[cells[:, 1], next_cells[:, 0]],
                        result_world[next_cells[:, 1], cells[:, 0]],
                        result_world[next_cells[:, 1], next_cells[:, 0]],
                    )
                )
                upstream_floor_world: np.ndarray = np.r_[
                    lowest_world[0], lowest_world[:-1]
                ]
                sampled_world = np.where(rises, upstream_floor_world, sampled_world)
            bed_world: np.ndarray = np.minimum(reach.bed_world, sampled_world)
            drops_world: np.ndarray = MIN_BED_GRADE_RATIO * reach.along_world
            bed_world = np.minimum.accumulate(bed_world + drops_world) - drops_world
            settled[index] = replace(reach, bed_world=bed_world)
            if reach.junction_index is not None:
                assert reach.parent_index is not None
                parent: DrainageReach = settled[reach.parent_index]
                parent_bed_world: np.ndarray = parent.bed_world.copy()
                parent_bed_world[reach.junction_index] = min(
                    parent_bed_world[reach.junction_index], bed_world[-1]
                )
                settled[reach.parent_index] = replace(
                    parent, bed_world=parent_bed_world
                )
        result_world = _restore_drainage_beds(result_world, tuple(settled))
        if all(
            np.max(
                np.diff(
                    sample_heights(
                        result_world, reach.points_world[:, 0], reach.points_world[:, 1]
                    )
                )
            )
            <= DRAINAGE_RISE_TOLERANCE_WORLD
            for reach in settled
        ):
            return result_world, tuple(settled)
    raise ValueError(
        "Drainage overlaps cannot descend on this grid; use a channel with wider-spaced bends"
    )


def _leave_bridge_narrows(
    surface_world: np.ndarray,
    parent_world: np.ndarray,
    reaches: tuple[DrainageReach, ...],
    held: np.ndarray,
    crossing_count: int,
    bridge_usable_span_world: float | None,
    narrow_points_world: np.ndarray | None,
) -> tuple[np.ndarray, tuple[DrainageReach, ...], tuple[NarrowPlacement, ...]]:
    if crossing_count == 0 or bridge_usable_span_world is None:
        return surface_world, reaches, ()
    rim_radius_world: float = (
        HALF_RATIO * (bridge_usable_span_world - NARROW_SPAN_MARGIN_WORLD)
        - NARROW_RASTER_ALLOWANCE_WORLD
    )
    floor_radius_world: float = rim_radius_world - NARROW_WALL_RUN_WORLD
    main: DrainageReach = reaches[0]
    usable_length_world: float = (
        main.along_world[-1] - BANK_SIDE_COUNT * NARROW_END_MARGIN_WORLD
    )
    # Silence is fine here: tools_canyon.generate_canyon warns when fewer narrows come back than were requested.
    if floor_radius_world < BED_HOLD_CELLS * shaping.CELL or usable_length_world <= 0:
        return surface_world, reaches, ()
    field: paths.PathField = _build_drainage_field(
        main, surface_world.shape, float(np.hypot(*surface_world.shape) * shaping.CELL)
    )
    bed_world: np.ndarray = np.interp(field.along, main.along_world, main.bed_world)
    wall_ratio: np.ndarray = np.clip(
        (field.distance - floor_radius_world) / NARROW_WALL_RUN_WORLD, 0, 1
    )
    rock_world: np.ndarray = bed_world + wall_ratio * (
        parent_world[field.rows, field.cols] - bed_world
    )
    local_world: np.ndarray = surface_world[field.rows, field.cols]
    # Retain the original floor, including locally deeper tributary incision, without filling a dam.
    raised_world: np.ndarray = np.where(
        field.distance > floor_radius_world,
        np.maximum(local_world, rock_world),
        local_world,
    )
    protected: np.ndarray = held.copy()
    tributary: DrainageReach
    for tributary in reaches[1:]:
        tributary_field: paths.PathField = _build_drainage_field(
            tributary, surface_world.shape, BED_HOLD_CELLS * shaping.CELL
        )
        protected[tributary_field.rows, tributary_field.cols] |= tributary_field.inside
    forbidden: np.ndarray = protected[field.rows, field.cols] & (
        raised_world - local_world > MIN_INCISION_WORLD
    )
    forbidden |= held[field.rows, field.cols] & (
        field.distance <= rim_radius_world + NARROW_APPROACH_CLEARANCE_WORLD
    )
    targets_world: np.ndarray = (
        _spread_narrow_targets(main, crossing_count, usable_length_world)
        if narrow_points_world is None
        else _project_narrow_points(main, narrow_points_world)
    )
    chosen_world: list[float] = []
    placements: list[NarrowPlacement] = []
    result_world: np.ndarray = surface_world.copy()
    target_world: np.floating
    for target_world in targets_world:
        candidates: np.ndarray = np.argsort(np.abs(main.along_world - target_world))
        placed_world: float | None = None
        index: np.integer
        for index in candidates:
            along_world: float = float(main.along_world[index])
            # Candidates come nearest first, so every later one slides further.
            if abs(along_world - target_world) > NARROW_MAX_SLIDE_WORLD:
                break
            if (
                not NARROW_END_MARGIN_WORLD
                <= along_world
                <= main.along_world[-1] - NARROW_END_MARGIN_WORLD
            ):
                continue
            if any(
                abs(along_world - chosen) < BANK_SIDE_COUNT * NARROW_HALF_LENGTH_WORLD
                for chosen in chosen_world
            ):
                continue
            taper_ratio: np.ndarray = np.clip(
                1
                - np.maximum(
                    0,
                    np.abs(field.along - along_world) - NARROW_THROAT_HALF_LENGTH_WORLD,
                )
                / NARROW_TAPER_LENGTH_WORLD,
                0,
                1,
            )
            if np.any(forbidden & (taper_ratio > 0)):
                continue
            # Smoothstep leaves both the tight rock throat and its broad shoulders tangent-continuous.
            taper_ratio *= taper_ratio * (
                SMOOTHSTEP_CUBIC_FACTOR - SMOOTHSTEP_QUADRATIC_FACTOR * taper_ratio
            )
            candidate_world: np.ndarray = result_world.copy()
            candidate_world[field.rows, field.cols] += taper_ratio * (
                raised_world - local_world
            )
            candidate_world = np.minimum(candidate_world, parent_world)
            crossing: canyon_measurements.CrossingSuggestion | None = (
                canyon_measurements.measure_crossing_at(
                    candidate_world, main, along_world, parent_world
                )
            )
            if crossing is None:
                continue
            if (
                crossing.width_at_deck_world
                > bridge_usable_span_world - NARROW_SPAN_MARGIN_WORLD
            ):
                continue
            if (
                crossing.approach_grade_degrees
                > canyon_measurements.MAX_APPROACH_GRADE_DEGREES
            ):
                continue
            result_world = candidate_world
            chosen_world.append(along_world)
            placed_world = along_world
            break
        placements.append(NarrowPlacement(float(target_world), placed_world))
    return (
        result_world,
        (replace(main, narrows_along_world=tuple(sorted(chosen_world))), *reaches[1:]),
        tuple(placements),
    )


def _spread_narrow_targets(
    main: DrainageReach, crossing_count: int, usable_length_world: float
) -> np.ndarray:
    """Along-channel targets for crossing_count narrows spread evenly about the middle, as many as fit apart."""
    minimum_spacing_world: float = BANK_SIDE_COUNT * NARROW_HALF_LENGTH_WORLD
    fitting_count: int = min(
        crossing_count, int(usable_length_world / minimum_spacing_world) + 1
    )
    spacing_world: float = max(
        minimum_spacing_world, main.along_world[-1] / (fitting_count + 1)
    )
    half_spread_world: float = HALF_RATIO * (fitting_count - 1) * spacing_world
    return HALF_RATIO * main.along_world[-1] + np.linspace(
        -half_spread_world, half_spread_world, fitting_count
    )


def _project_narrow_points(main: DrainageReach, points_world: np.ndarray) -> np.ndarray:
    """The along-channel position of the course sample nearest each requested crossing point, in channel order;
    refuses a point farther from the course than a narrow may slide, which names no place on this canyon."""
    targets_world: list[float] = []
    point_world: np.ndarray
    for point_world in points_world:
        distances_world: np.ndarray = np.linalg.norm(main.points_world - point_world, axis=1)
        nearest: int = int(np.argmin(distances_world))
        if distances_world[nearest] > NARROW_MAX_SLIDE_WORLD:
            raise ValueError(
                f"The crossing point ({point_world[0]:.0f}, {point_world[1]:.0f}) lies {distances_world[nearest]:.0f} "
                f"world units from the canyon course, over {NARROW_MAX_SLIDE_WORLD:.0f}; choose a point on the course"
            )
        targets_world.append(float(main.along_world[nearest]))
    return np.sort(targets_world)


def generate_canyon(
    parent_world: np.ndarray,
    points_world: np.ndarray,
    landform_class: str,
    seed: int = DEFAULT_SEED,
    parameters: CanyonParameters | None = None,
    reserved: np.ndarray | None = None,
    tributary_count: int = TRIBUTARY_COUNT,
    crossing_count: int = DEFAULT_CROSSING_COUNT,
    bridge_usable_span_world: float | None = None,
    narrow_points_world: np.ndarray | None = None,
    play_area: np.ndarray | None = None,
    dropped_tributary_numbers: frozenset[int] = frozenset(),
) -> CanyonResult:
    """Return a new surface; the last channel point must drain to a map edge. narrow_points_world aims one narrow
    near each point instead of spreading crossing_count of them evenly, and must number crossing_count. The footprint
    is reported as a share of play_area, or of the whole map when it is None. dropped_tributary_numbers leaves those
    tributaries (CanyonResult.tributary_numbers) out of the network."""
    if landform_class not in CLASS_DEFAULTS:
        raise ValueError(f"Unknown canyon class: {landform_class}")
    is_valid_count: bool = type(crossing_count) is int and crossing_count >= 0
    if not is_valid_count:
        raise ValueError("crossing_count must be a non-negative integer")
    if narrow_points_world is not None and len(narrow_points_world) != crossing_count:
        raise ValueError("crossing_count must equal the number of crossing points")
    if bridge_usable_span_world is not None:
        is_valid_span: bool = (
            math.isfinite(bridge_usable_span_world) and bridge_usable_span_world > 0
        )
        if not is_valid_span:
            raise ValueError("bridge_usable_span_world must be finite and positive")
    parameters = parameters or CLASS_DEFAULTS[landform_class]
    points_world = np.asarray(points_world, dtype=float)
    if len(points_world) < MIN_CHANNEL_POINTS or not np.isfinite(points_world).all():
        raise ValueError("A channel needs at least two finite points")
    maximum_world: np.ndarray = (
        np.asarray(parent_world.shape[::-1]) - 1
    ) * shaping.CELL
    if np.any(points_world < 0) or np.any(points_world > maximum_world):
        raise ValueError(
            f"Channel points must lie inside the map: x 0..{maximum_world[0]:g}, y 0..{maximum_world[1]:g} world units"
        )
    if not np.any((points_world[-1] == 0) | (points_world[-1] == maximum_world)):
        raise ValueError("The last channel point must be an outlet at a map edge")
    if (
        parameters.bed_grade_ratio < MIN_BED_GRADE_RATIO
        or parameters.floor_width_world < shaping.CELL
    ):
        raise ValueError(
            "The bed grade or floor width is below the supported grid minimum"
        )
    held: np.ndarray = (
        np.zeros(parent_world.shape, dtype=bool) if reserved is None else reserved
    )
    centreline_adjusted: bool
    points_world, centreline_adjusted = _fair_centreline(points_world)
    drawn_straight_reach_world: float = (
        water_profile.measure_longest_straight_reach_world(points_world)
    )
    is_bent: bool = drawn_straight_reach_world > MAX_CANYON_STRAIGHT_REACH_WORLD
    if is_bent:
        points_world = _bend_straight_course(
            points_world, parameters.floor_width_world, seed, maximum_world
        )
    main: DrainageReach = _build_main_reach(
        parent_world, points_world, parameters, seed
    )
    if _intersects_reservation(main, held):
        raise ValueError(
            "The main channel intersects held ground; choose a channel around the reservation"
        )
    # Fairing tight user bends or adding meanders already spends the lateral slack; only gentle drawn curves
    # seek nearby saddles.
    routed: DrainageReach = (
        main
        if centreline_adjusted or is_bent
        else _route_around_massifs(parent_world, main, held)
    )
    if (
        np.max(np.linalg.norm(routed.points_world - main.points_world, axis=1))
        > CENTRELINE_CHANGE_TOLERANCE_WORLD
    ):
        main = _build_main_reach(parent_world, routed.points_world, parameters, seed)
        centreline_adjusted = True
    tributaries: tuple[DrainageReach, ...]
    tributary_numbers: tuple[int, ...]
    tributaries, tributary_numbers = _build_tributaries(
        parent_world, main, held, tributary_count, seed, dropped_tributary_numbers
    )
    reaches: tuple[DrainageReach, ...] = (main, *tributaries)
    tilt_world: np.ndarray = _fit_parent_tilt(parent_world)
    layers: tuple[RockLayer, ...] = _build_layers(
        parent_world,
        tilt_world,
        float(np.min(main.bed_world)),
        parameters,
        np.random.default_rng(seed),
    )
    surface_world: np.ndarray = parent_world.copy()
    sediment: np.ndarray = np.zeros(parent_world.shape, dtype=bool)
    talus: np.ndarray = np.zeros_like(sediment)
    for index, reach in enumerate(reaches):
        cut_world: np.ndarray
        reach_sediment: np.ndarray
        reach_talus: np.ndarray
        cut_world, reach_sediment, reach_talus = _cut_reach(
            parent_world,
            tilt_world,
            reach,
            layers,
            parameters,
            seed + index * NOISE_SEED_STRIDE,
        )
        wins: np.ndarray = cut_world < surface_world
        sediment = np.where(wins, reach_sediment, sediment)
        talus = np.where(wins, reach_talus, talus)
        surface_world = np.minimum(surface_world, cut_world)
    fans: np.ndarray
    surface_world, fans = _deposit_fans(surface_world, parent_world, reaches, sediment)
    remnant_count: int
    surface_world, remnant_count = _leave_resistant_remnants(
        surface_world, parent_world, reaches, layers, tilt_world, seed
    )
    surface_world, reaches = _incise_connected_beds(
        _smooth_floor(surface_world, sediment), reaches
    )
    if held.any():
        rows_world: np.ndarray
        cols_world: np.ndarray
        rows_world, cols_world = np.indices(held.shape) * shaping.CELL
        spur_world: np.ndarray = (
            RESERVATION_SPUR_MIN_WORLD
            + RESERVATION_SPUR_VARIATION_WORLD
            * HALF_RATIO
            * (
                1
                + terrain_noise.value_noise(
                    cols_world / RESERVATION_SPUR_SCALE_WORLD,
                    rows_world / RESERVATION_SPUR_SCALE_WORLD,
                    seed,
                )
            )
        )
        weight: np.ndarray = np.clip(
            (relief_raster.measure_distance_cells(held) * shaping.CELL - spur_world)
            / (RESERVATION_FADE_WORLD - spur_world),
            0,
            1,
        )
        # Zero slope at the held ground avoids a seam; the varying setback makes a rounded spur.
        weight = (
            weight
            * weight
            * (SMOOTHSTEP_CUBIC_FACTOR - SMOOTHSTEP_QUADRATIC_FACTOR * weight)
        )
        surface_world = parent_world + (surface_world - parent_world) * weight
    surface_world = np.minimum(parent_world, surface_world)
    surface_world[held] = parent_world[held]
    narrow_placements: tuple[NarrowPlacement, ...]
    surface_world, reaches, narrow_placements = _leave_bridge_narrows(
        surface_world,
        parent_world,
        reaches,
        held,
        crossing_count,
        bridge_usable_span_world,
        narrow_points_world,
    )
    changed: np.ndarray = parent_world - surface_world > MIN_INCISION_WORLD
    rim_distance_world: np.ndarray = (
        relief_raster.measure_distance_cells(changed) * shaping.CELL
    )
    rim_weathering: np.ndarray = RIM_WEATHERING_COVERAGE_RATIO * np.clip(
        1 - rim_distance_world / RIM_WEATHERING_WORLD, 0, 1
    )
    rim_weathering[changed | held] = 0
    layer_indices: np.ndarray = np.searchsorted(
        [layer.upper_world for layer in layers], surface_world - tilt_world
    )
    size: canyon_measurements.CanyonSizeMeasurements = canyon_measurements.measure_canyon_size(
        parent_world,
        surface_world,
        np.ones(parent_world.shape, dtype=bool) if play_area is None else play_area,
    )
    return CanyonResult(
        surface_world,
        changed,
        sediment & changed,
        talus & changed,
        fans & changed,
        layer_indices,
        layers,
        tilt_world,
        reaches,
        remnant_count,
        parent_world.copy(),
        centreline_adjusted,
        rim_weathering,
        bridge_usable_span_world,
        drawn_straight_reach_world,
        water_profile.measure_longest_straight_reach_world(main.points_world),
        narrow_placements,
        size,
        _list_size_warnings(size, landform_class, parameters),
        tributary_numbers,
    )


def _list_size_warnings(
    size: canyon_measurements.CanyonSizeMeasurements,
    landform_class: str,
    parameters: CanyonParameters,
) -> tuple[str, ...]:
    if size.footprint_share_of_play_ratio <= MAX_FOOTPRINT_SHARE_OF_PLAY_RATIO:
        return ()
    return (
        f"The canyon covers {size.footprint_share_of_play_ratio:.2f} of the play area, over "
        f"{MAX_FOOTPRINT_SHARE_OF_PLAY_RATIO:.2f}; lower floor_width_world (now {parameters.floor_width_world:.0f}) "
        f"or change landform_class (now {landform_class}): narrow_bedrock_gorge's steep walls take the least ground.",
    )

"""Map frame geometry: mountain rims built as fields of rounded hills sized from the play area and stepped toward
benches, or an escarpment plateau.

It returns a seeded height field in world units over the whole map and never touches a document (Qt-free);
measuring the interior, measuring the result against shipped maps, writing it and undo belong to the agent frame tool.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable, Literal

import numpy as np

from tededit import paths, shaping, terrain_noise

BuiltFrameType = Literal["mountain", "plateau", "dunes"]
DUNE_FRAME_MIN_AMPLITUDE_WORLD = 30.0
DUNE_FRAME_MAX_AMPLITUDE_WORLD = 50.0
DUNE_FRAME_FEATURE_SCALE_WORLD = 600.0
DUNE_FRAME_DIRECTION_DEGREES = 37.0
DUNE_FRAME_ENVELOPE_HEIGHT_WORLD = 80.0
DUNE_FRAME_MAX_SLOPE_DEGREES = 25.0
# Shipped mountain borders leave a third or more of the edge low (census: coverage 0.44-0.78, median 0.61);
# each layout draws the share of the perimeter its masses occupy from this range.
MIN_MASS_PERIMETER_COVERAGE_RATIO = 0.55
MAX_MASS_PERIMETER_COVERAGE_RATIO = 0.75
# An open exit is a valley, not a slot (a parallel slot with a 60-unit feather left 40-50 degree walls 720
# long). From the frame's innermost reach to the map edge each side moves out by up to OPEN_GAP_FLARE_WORLD, the
# centre bends by up to OPEN_GAP_BEND_WORLD and each side wanders by up to OPEN_GAP_SIDE_WANDER_WORLD (seeded noise),
# more than a wall's steep band is wide, so no grid line holds a wall for long. The flare grows at least as fast as
# bend and wander together, so the requested width stays open everywhere.
OPEN_GAP_FLARE_WORLD = 250.0
OPEN_GAP_BEND_WORLD = 150.0
OPEN_GAP_SIDE_WANDER_WORLD = 60.0
OPEN_GAP_BEND_SCALE_WORLD = 400.0
OPEN_GAP_SIDE_WANDER_SCALE_WORLD = 200.0
# Exit walls fall at the rim hills' own foot slope: a hill 1.0-1.5 times a 100-unit interior hill over a 200-350 unit
# radius stands at 20-35 degrees at its steepest. The feather widens with the frame's height to keep that slope.
OPEN_GAP_WALL_SLOPE_DEGREES = 25.0
MIN_OPEN_GAP_FEATHER_WORLD = 60.0
MAX_OPEN_GAP_FEATHER_WORLD = 400.0
# A smoothstep over a unit run is steepest at its middle, at 1.5 times its mean gradient.
SMOOTHSTEP_PEAK_GRADIENT_RATIO = 1.5
MIN_LENGTH_WEIGHT_RATIO = 0.6
MAX_LENGTH_WEIGHT_RATIO = 1.4
# Census samples rim width and crest only on this central stretch of each edge (its RIM_EDGE_SAMPLE_* ratios);
# layouts are rotated so roughly this share of that stretch lies under masses.
SAMPLED_EDGE_START_RATIO = 0.30
SAMPLED_EDGE_END_RATIO = 0.70
SAMPLED_MASS_TARGET_RATIO = 0.45
SAMPLED_MASS_TOLERANCE_RATIO = 0.1
ROTATION_CANDIDATES = 72
# Masses without a gap between them overlap by this much and merge.
JOINED_MASS_OVERLAP_WORLD = 200.0
# Shipped rims are made of the interior's own hills (rounded hills 100-200 high and 300-700
# across, the outer row densest, the playable rectangle drawn through their feet). Each mass peak is 1.0-1.5 times
# the interior hill height the agent tool measures, and smaller hills on top repeat the interior's finer hill scale
# with this share of each hill's height. The tool may raise every mass and spur hill together by one height ratio
# when the interior's relief asks for a more rugged rim.
MIN_MASS_HEIGHT_RATIO = 1.0
MAX_MASS_HEIGHT_RATIO = 1.5
RIM_DETAIL_SCALE_WORLD = 250.0
RIM_DETAIL_RATIO = 0.5
MIN_HILL_RADIUS_WORLD = 200.0
MAX_HILL_RADIUS_WORLD = 350.0
MAX_HILL_ELONGATION_RATIO = 1.5
MIN_HILL_SPACING_RATIO = 0.6
MAX_HILL_SPACING_RATIO = 1.0
# Hills also wander along the edge by up to this share of their along radius, so rows never read as a grid.
HILL_ALONG_JITTER_RATIO = 0.3
MASS_END_TAPER_RATIO = 0.25
MASS_END_HEIGHT_RATIO = 0.35
MASS_END_WIDTH_RATIO = 0.6
# Rows of hills by signed offset from the playable edge, in hill radii (positive = into the play area). The edge row
# straddles the playable edge and is always present; one sparse inner row reaches into play; outer rows step
# toward the map edge and thin out, so hill density rises toward the playable edge.
EDGE_ROW_OFFSET_RATIOS = (-0.3, 0.4)
# A layout kept to the border band (FrameRequest.keeps_to_band) has no inner row, and its edge row stands in the band
# with feet reaching at most half a radius past the playable edge (the straddling rows lifted 86% of the
# outer 200 world units of play and 29% of the whole play area, where Endor's border holds its own rim).
BAND_EDGE_ROW_OFFSET_RATIOS = (-1.0, -0.5)
EDGE_ROW_PEAK_RATIOS = (0.6, 1.0)
INNER_ROW_OFFSET_RATIOS = (0.4, 0.9)
INNER_ROW_CHANCE_RATIO = 0.45
INNER_ROW_PEAK_RATIOS = (0.4, 0.8)
OUTER_ROW_STEP_RATIO = 0.9
OUTER_ROW_SPREAD_RATIO = 0.4
OUTER_ROW_CHANCE_DROP_RATIO = 0.25
MIN_OUTER_ROW_CHANCE_RATIO = 0.25
OUTER_ROW_PEAK_RATIOS = (0.5, 0.9)
MIN_PLACED_HILL_RADIUS_WORLD = 60.0
# No hill foot reaches further into the play area than this share of the shorter map side.
MAX_HILL_PLAY_REACH_SIDE_RATIO = 0.12
# Nothing of the frame (hills, spurs) lifts ground further inside the playable edge than this; the lift fades out
# over the last PLAY_LIFT_FADE_WORLD.
MAX_PLAY_LIFT_DEPTH_WORLD = 300.0
PLAY_LIFT_FADE_WORLD = 100.0
# When the agent tool lowers the frame's play-area part (the edge strip's slope cap), the part fades from full height
# on a seeded line wandering PLAY_FADE_START_WORLD +- PLAY_FADE_WANDER_WORLD outside the playable edge to its kept
# share at a foot as far inside it, so no face stands on the bounds (the scaled-down part left a step along
# 56% of the east bound, Endor 2%).
PLAY_FADE_START_WORLD = 150.0
PLAY_FADE_WANDER_WORLD = 100.0
PLAY_FADE_WANDER_SCALE_WORLD = 400.0
# Overlapping hills merge by a smooth maximum: saddles between neighbours stay as dips, not a filled mesa.
SMOOTH_MAX_SOFTNESS_HEIGHT_RATIO = 0.15
# The foothill swell merges with this fixed softness, as low as the swell itself.
FOOTHILL_SOFTNESS_WORLD = 15.0
# Low stretches between masses keep a gentle swell that stays under census.RIM_HIGH_RISE_WORLD_UNITS.
MIN_FOOTHILL_PEAK_WORLD = 15.0
MAX_FOOTHILL_PEAK_WORLD = 40.0
# The swell stays flat ground, under the 10-degree rolling band, rather than a rolling apron.
FOOTHILL_MAX_SLOPE_DEGREES = 8.0
# Shipped mountain borders are benched: flat tops and floors with short steeper faces (Endor's
# border is 0.56-0.72 flat and 0.20-0.28 rolling by distance out, where rounded hills stood at 10-25 degrees over most
# of their flanks). bench_field steps the mass and spur hills into treads about BENCH_STEP_HEIGHT_WORLD apart, the
# step wandering by BENCH_STEP_WANDER_RATIO either way so no tread level runs round the whole rim, and each riser
# climbs its step over BENCH_RISER_SHARE_RATIO of the run a plain flank would take.
BENCH_STEP_HEIGHT_WORLD = 40.0
BENCH_STEP_WANDER_RATIO = 0.3
BENCH_STEP_WANDER_SCALE_WORLD = 800.0
BENCH_RISER_SHARE_RATIO = 0.3
# No bench stands within BENCH_BOUND_CLEARANCE_WORLD outside the playable bounds, and benches fade in over the next
# BENCH_BOUND_FADE_WORLD: risers at the bounds stood as steps across them (steps along 0.24-0.46 of the
# bounds after the frame, 0.06-0.21 before it).
BENCH_BOUND_CLEARANCE_WORLD = 40.0
BENCH_BOUND_FADE_WORLD = 80.0
# The agent tool bisects the hill radius scale between these bounds to meet its rim area target.
MIN_MASS_SCALE_RATIO = 0.5
MAX_MASS_SCALE_RATIO = 1.6
ALONG_NOISE_WAVELENGTH_WORLD = 700.0
FOOT_WARP_SCALE_WORLD = 500.0
FOOT_WARP_ROUGHNESS_RATIO = 1.0
# A second, finer warp crenellates hill outlines so a single hill never reads as a clean ellipse.
OUTLINE_WARP_SCALE_WORLD = 180.0
OUTLINE_WARP_ROUGHNESS_RATIO = 1.0
HILL_WARP_MAX_WORLD = terrain_noise.WARP_SCALE_RATIO * (FOOT_WARP_SCALE_WORLD * FOOT_WARP_ROUGHNESS_RATIO
                                                        + OUTLINE_WARP_SCALE_WORLD * OUTLINE_WARP_ROUGHNESS_RATIO)
# Frame faces are lowered until no step is steeper than this, comfortably under the census very steep slope (60).
MAX_FRAME_SLOPE_DEGREES = 50.0
FOOT_FADE_WORLD = 60.0
SPUR_REACH_SIDE_RATIO = 0.18
MIN_SPUR_REACH_RATIO = 0.6
SPUR_MAX_TURN_DEGREES = 35.0
SPUR_ORIGIN_DEPTH_RATIO = 0.3
SPUR_TIP_WIDTH_RATIO = 0.3
SPUR_ROOT_HEIGHT_RATIO = 0.55
SPUR_TAPER_POWER = 1.2
SPUR_HILL_SPACING_RATIO = 0.7
SPUR_HILL_ELONGATION_RATIO = 1.4
SPUR_BEND_RATIO = 0.12
SPUR_CONTROL_POINTS = 4
SPUR_MIN_POSITION_RATIO = 0.25
SPUR_MAX_POSITION_RATIO = 0.75
SPUR_SHORTEN_STEP_RATIO = 0.25
MIN_PLATEAU_HEIGHT_WORLD = 130.0
MAX_PLATEAU_HEIGHT_WORLD = 170.0
PLATEAU_ESCARPMENT_RUN_PER_RISE_RATIO = 1.2
MIN_PLATEAU_CREST_RATIO = 0.45
PLATEAU_EDGE_NOISE_RATIO = 0.25
PLATEAU_CREST_NOISE_RATIO = 1.0
PLATEAU_CREST_WAVELENGTH_WORLD = 1500.0
PLATEAU_TOP_RELIEF_RATIO = 0.12
PLATEAU_TOP_SCALE_WORLD = 600.0
SEED_OFFSET_WARP = 37
SEED_OFFSET_OUTLINE_WARP = 43
SEED_OFFSET_RIM_DETAIL = 47
SEED_OFFSET_PLATEAU = 67
SEED_OFFSET_PLATEAU_CREST = 71
SEED_OFFSET_PLATEAU_TOP = 73
SEED_OFFSET_GAP_BEND = 79
SEED_OFFSET_GAP_SIDE = 83
SEED_OFFSET_PLAY_FADE = 89
SEED_OFFSET_BENCH_STEP = 101
MIN_FIELD_WORLD = 0.5
HALF_RATIO = 0.5


@dataclass(frozen=True)
class PlayRect:
    """The playable rectangle in world units, as the census measures the rim band around it."""
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def contains(self, x: float, y: float) -> bool:
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y


@dataclass(frozen=True)
class OpenGap:
    position_world: float
    width_world: float


@dataclass(frozen=True)
class FrameRequest:
    frame_type: BuiltFrameType
    mass_count: int
    spur_count: int
    gap_count: int
    seed: int
    open_gaps: tuple[OpenGap, ...] = ()
    # Hill rows stand in the border band (BAND_EDGE_ROW_OFFSET_RATIOS) rather than straddling the playable edge.
    keeps_to_band: bool = False


@dataclass(frozen=True)
class MassPlan:
    start_world: float      # perimeter position, counter-clockwise from the (0, 0) corner
    length_world: float
    peak_world: float


@dataclass(frozen=True)
class HillPlan:
    """One rounded dome of a mass, foothill stretch or spur."""
    centre: tuple[float, float]
    normal: tuple[float, float]           # inward from the map edge (or along a spur), the across axis
    along_radius_world: float
    across_radius_world: float
    peak_world: float
    # Scaled radii never exceed these, so hills keep clear of markers and of the deep play area.
    max_along_radius_world: float
    max_across_radius_world: float
    # Rim hills follow the calibration scale both ways; spur hills only shrink.
    grows_with_scale: bool = True


@dataclass(frozen=True)
class SpurPlan:
    points: tuple[tuple[float, float], ...]
    root_height_world: float
    root_half_width_world: float
    reaches_play_area: bool


@dataclass(frozen=True)
class FrameLayout:
    masses: tuple[MassPlan, ...]
    hills: tuple[HillPlan, ...]           # mass hills, carrying the solved small-hill detail
    foothills: tuple[HillPlan, ...]       # low stretches, kept under the raised rise
    spurs: tuple[SpurPlan, ...]
    gap_centres: tuple[tuple[float, float], ...]
    plateau_height_world: float
    # The smooth-maximum softness that merges overlapping mass and spur hills, from the interior hill height.
    hill_softness_world: float
    open_gaps: tuple[OpenGap, ...] = ()


@dataclass(frozen=True)
class HillRow:
    """One row of rim hills: signed offset range from the playable edge in hill radii, chance and peak range."""
    min_offset_ratio: float
    max_offset_ratio: float
    chance_ratio: float
    min_peak_ratio: float
    max_peak_ratio: float


@dataclass(frozen=True, eq=False)
class MapGeometry:
    """Per-vertex distances from the map edge, warped so hill feet wander, and the edge each vertex faces."""
    shape: tuple[int, int]
    extent_x: float
    extent_y: float
    play: PlayRect
    grid_x: np.ndarray
    grid_y: np.ndarray
    # Hill coordinates: the grid under both warps; hills are evaluated here so their outlines wander.
    hill_x: np.ndarray
    hill_y: np.ndarray
    depth_world: np.ndarray
    perimeter_world: np.ndarray
    band_depth_world: np.ndarray
    outside_play_ratio: np.ndarray
    outside_play_world: np.ndarray
    # Seeded noise, drawn once per layout so calibration only rescales widths.
    rim_detail: np.ndarray
    shelf_noise: np.ndarray
    shelf_crest_noise: np.ndarray
    top_relief: np.ndarray
    gap_bend_noise: np.ndarray
    gap_side_noise: np.ndarray
    play_fade_noise: np.ndarray
    bench_step_noise: np.ndarray


def measure_perimeter_world(extent_x: float, extent_y: float) -> float:
    return 2.0 * (extent_x + extent_y)


def describe_geometry(shape: tuple[int, int], play: PlayRect, seed: int) -> MapGeometry:
    extent_x: float = (shape[1] - 1) * shaping.CELL
    extent_y: float = (shape[0] - 1) * shaping.CELL
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(shape, dtype=np.float64) * shaping.CELL
    warped_x: np.ndarray
    warped_y: np.ndarray
    warped_x, warped_y = terrain_noise.warp_domain(grid_x, grid_y, FOOT_WARP_SCALE_WORLD,
                                                   FOOT_WARP_ROUGHNESS_RATIO, seed + SEED_OFFSET_WARP)
    # Order: bottom (y = 0), right, top, left; the perimeter runs counter-clockwise from (0, 0).
    distances: np.ndarray = np.stack((warped_y, extent_x - warped_x, extent_y - warped_y, warped_x))
    edge: np.ndarray = np.argmin(distances, axis=0)
    perimeter_by_edge: np.ndarray = np.stack((
        grid_x, extent_x + grid_y, extent_x + extent_y + (extent_x - grid_x),
        2.0 * extent_x + extent_y + (extent_y - grid_y)))
    band_by_edge: np.ndarray = np.array((play.min_y, extent_x - play.max_x, extent_y - play.max_y, play.min_x))
    outside_x: np.ndarray = np.maximum(play.min_x - grid_x, grid_x - play.max_x)
    outside_y: np.ndarray = np.maximum(play.min_y - grid_y, grid_y - play.max_y)
    outside_world: np.ndarray = np.hypot(np.maximum(outside_x, 0), np.maximum(outside_y, 0))
    perimeter_world: np.ndarray = np.take_along_axis(perimeter_by_edge, edge[None], 0)[0]
    hill_x: np.ndarray
    hill_y: np.ndarray
    hill_x, hill_y = terrain_noise.warp_domain(warped_x, warped_y, OUTLINE_WARP_SCALE_WORLD,
                                               OUTLINE_WARP_ROUGHNESS_RATIO, seed + SEED_OFFSET_OUTLINE_WARP)
    return MapGeometry(
        shape=shape, extent_x=extent_x, extent_y=extent_y, play=play, grid_x=grid_x, grid_y=grid_y,
        hill_x=hill_x, hill_y=hill_y, depth_world=np.maximum(np.take_along_axis(distances, edge[None], 0)[0], 0.0),
        perimeter_world=perimeter_world, band_depth_world=band_by_edge[edge],
        outside_play_ratio=_smoothstep(np.clip(outside_world / FOOT_FADE_WORLD, 0, 1)), outside_play_world=outside_world,
        rim_detail=terrain_noise.fbm(grid_x / RIM_DETAIL_SCALE_WORLD, grid_y / RIM_DETAIL_SCALE_WORLD,
                                     seed + SEED_OFFSET_RIM_DETAIL),
        shelf_noise=_along_noise(perimeter_world, ALONG_NOISE_WAVELENGTH_WORLD, seed + SEED_OFFSET_PLATEAU),
        shelf_crest_noise=_along_noise(perimeter_world, PLATEAU_CREST_WAVELENGTH_WORLD,
                                       seed + SEED_OFFSET_PLATEAU_CREST),
        top_relief=terrain_noise.fbm(grid_x / PLATEAU_TOP_SCALE_WORLD, grid_y / PLATEAU_TOP_SCALE_WORLD,
                                     seed + SEED_OFFSET_PLATEAU_TOP),
        gap_bend_noise=terrain_noise.fbm(grid_x / OPEN_GAP_BEND_SCALE_WORLD, grid_y / OPEN_GAP_BEND_SCALE_WORLD,
                                         seed + SEED_OFFSET_GAP_BEND),
        gap_side_noise=terrain_noise.fbm(grid_x / OPEN_GAP_SIDE_WANDER_SCALE_WORLD,
                                         grid_y / OPEN_GAP_SIDE_WANDER_SCALE_WORLD, seed + SEED_OFFSET_GAP_SIDE),
        play_fade_noise=terrain_noise.fbm(grid_x / PLAY_FADE_WANDER_SCALE_WORLD, grid_y / PLAY_FADE_WANDER_SCALE_WORLD,
                                          seed + SEED_OFFSET_PLAY_FADE),
        bench_step_noise=terrain_noise.fbm(grid_x / BENCH_STEP_WANDER_SCALE_WORLD,
                                           grid_y / BENCH_STEP_WANDER_SCALE_WORLD, seed + SEED_OFFSET_BENCH_STEP))


def plan_frame(request: FrameRequest, geometry: MapGeometry, marker_points: tuple[tuple[float, float], ...],
               marker_clearance_world: float, hill_height_world: float) -> FrameLayout:
    """Seeded masses of hills, low foothill stretches and spurs; all stop short of gameplay markers.

    ``hill_height_world`` is the play area's own hill height, so the rim is built from the same hills.
    """
    rng: np.random.Generator = np.random.default_rng(request.seed)
    masses: tuple[MassPlan, ...]
    low_stretches: tuple[MassPlan, ...]
    masses, low_stretches = _plan_masses(request, rng, geometry, hill_height_world)
    gaps: tuple[tuple[float, float], ...] = tuple(
        _perimeter_point(geometry, stretch.start_world + stretch.length_world * HALF_RATIO)[0]
        for stretch in low_stretches)
    hills: list[HillPlan] = []
    for mass in masses:
        hills.extend(_plan_hills(rng, geometry, mass, True, request.keeps_to_band, marker_points,
                                 marker_clearance_world))
    foothills: list[HillPlan] = []
    for stretch in low_stretches:
        foothills.extend(_plan_hills(rng, geometry, stretch, False, request.keeps_to_band, marker_points,
                                     marker_clearance_world))
    spurs: tuple[SpurPlan, ...] = _plan_spurs(request, rng, geometry, masses, marker_points, marker_clearance_world)
    plateau_height_world: float = float(rng.uniform(MIN_PLATEAU_HEIGHT_WORLD, MAX_PLATEAU_HEIGHT_WORLD))
    return FrameLayout(masses, tuple(hills), tuple(foothills), spurs, gaps, plateau_height_world,
                       hill_height_world * SMOOTH_MAX_SOFTNESS_HEIGHT_RATIO, request.open_gaps)


def _plan_masses(request: FrameRequest, rng: np.random.Generator, geometry: MapGeometry,
                 hill_height_world: float) -> tuple[tuple[MassPlan, ...], tuple[MassPlan, ...]]:
    """Masses around the perimeter and the low foothill stretches (gaps) between them."""
    perimeter_world: float = measure_perimeter_world(geometry.extent_x, geometry.extent_y)
    count: int = request.mass_count
    length_weights: np.ndarray = rng.uniform(MIN_LENGTH_WEIGHT_RATIO, MAX_LENGTH_WEIGHT_RATIO, count)
    coverage_ratio: float = float(rng.uniform(MIN_MASS_PERIMETER_COVERAGE_RATIO, MAX_MASS_PERIMETER_COVERAGE_RATIO))
    mass_total_world: float = (coverage_ratio * perimeter_world if request.gap_count
                               else perimeter_world + count * JOINED_MASS_OVERLAP_WORLD)
    lengths_world: np.ndarray = length_weights / length_weights.sum() * mass_total_world
    gap_joints: np.ndarray = rng.choice(count, size=request.gap_count, replace=False)
    joined_count: int = count - request.gap_count
    gap_total_world: float = perimeter_world - float(lengths_world.sum()) + joined_count * JOINED_MASS_OVERLAP_WORLD
    gap_weights: np.ndarray = rng.uniform(MIN_LENGTH_WEIGHT_RATIO, MAX_LENGTH_WEIGHT_RATIO, request.gap_count)
    gap_lengths_world: dict[int, float] = {int(joint): float(weight / gap_weights.sum() * gap_total_world)
                                           for joint, weight in zip(gap_joints, gap_weights)}
    position_world: float = 0.0
    masses: list[MassPlan] = []
    low_stretches: list[MassPlan] = []
    for index in range(count):
        peak_world: float = hill_height_world * float(rng.uniform(MIN_MASS_HEIGHT_RATIO, MAX_MASS_HEIGHT_RATIO))
        masses.append(MassPlan(position_world % perimeter_world, float(lengths_world[index]), peak_world))
        position_world += float(lengths_world[index])
        if index in gap_lengths_world:
            low_stretches.append(MassPlan(position_world % perimeter_world, gap_lengths_world[index],
                                          float(rng.uniform(MIN_FOOTHILL_PEAK_WORLD, MAX_FOOTHILL_PEAK_WORLD))))
        position_world += gap_lengths_world.get(index, -JOINED_MASS_OVERLAP_WORLD)
    offset_world: float = _choose_rotation(rng, geometry, masses)
    return (tuple(replace(mass, start_world=(mass.start_world + offset_world) % perimeter_world) for mass in masses),
            tuple(replace(stretch, start_world=(stretch.start_world + offset_world) % perimeter_world)
                  for stretch in low_stretches))


def _choose_rotation(rng: np.random.Generator, geometry: MapGeometry, masses: list[MassPlan]) -> float:
    """A seeded perimeter offset that puts a mid-cohort share of mass on the edge centres the census samples.

    Census width and crest variation only sample the central stretch of each edge, so a layout whose masses all
    sit in the corners (or all on the centres) measures as no frame (or as a uniform tray) however it looks.
    """
    perimeter_world: float = measure_perimeter_world(geometry.extent_x, geometry.extent_y)
    positions_world: np.ndarray = np.arange(0.0, perimeter_world, shaping.CELL)
    is_sampled: np.ndarray = np.zeros(positions_world.shape, dtype=bool)
    edge_start_world: float = 0.0
    for edge_length_world in (geometry.extent_x, geometry.extent_y, geometry.extent_x, geometry.extent_y):
        along_ratio: np.ndarray = (positions_world - edge_start_world) / edge_length_world
        is_sampled |= (along_ratio >= SAMPLED_EDGE_START_RATIO) & (along_ratio <= SAMPLED_EDGE_END_RATIO)
        edge_start_world += edge_length_world
    first_world: float = float(rng.uniform(0, perimeter_world))
    candidates_world: np.ndarray = (first_world + np.arange(ROTATION_CANDIDATES) * perimeter_world
                                    / ROTATION_CANDIDATES) % perimeter_world
    shares: list[float] = []
    for offset_world in candidates_world:
        on_mass: np.ndarray = np.zeros(positions_world.shape, dtype=bool)
        for mass in masses:
            on_mass |= (positions_world - mass.start_world - offset_world) % perimeter_world < mass.length_world
        shares.append(float(on_mass[is_sampled].mean()))
    misfits: np.ndarray = np.abs(np.asarray(shares) - SAMPLED_MASS_TARGET_RATIO)
    suitable: np.ndarray = np.flatnonzero(misfits <= SAMPLED_MASS_TOLERANCE_RATIO)
    chosen: int = int(rng.choice(suitable)) if suitable.size else int(np.argmin(misfits))
    return float(candidates_world[chosen])


def list_hill_rows(band_depth_world: float, radius_world: float, is_mass: bool,
                   keeps_to_band: bool) -> tuple[HillRow, ...]:
    """The rows a station along the edge may fill: inner (masses straddling the edge only), edge, then outer rows to
    the map edge."""
    edge_offset_ratios: tuple[float, float] = BAND_EDGE_ROW_OFFSET_RATIOS if keeps_to_band else EDGE_ROW_OFFSET_RATIOS
    rows: list[HillRow] = [HillRow(*edge_offset_ratios, 1.0, *EDGE_ROW_PEAK_RATIOS)]
    if not is_mass:
        return tuple(rows)
    if not keeps_to_band:
        rows.append(HillRow(*INNER_ROW_OFFSET_RATIOS, INNER_ROW_CHANCE_RATIO, *INNER_ROW_PEAK_RATIOS))
    row_index: int = 1
    # Outer rows continue until a centre would lie beyond the map edge.
    while row_index * OUTER_ROW_STEP_RATIO * radius_world <= band_depth_world:
        offset_ratio: float = -row_index * OUTER_ROW_STEP_RATIO
        chance_ratio: float = max(MIN_OUTER_ROW_CHANCE_RATIO, 1.0 - row_index * OUTER_ROW_CHANCE_DROP_RATIO)
        rows.append(HillRow(offset_ratio - OUTER_ROW_SPREAD_RATIO, offset_ratio, chance_ratio, *OUTER_ROW_PEAK_RATIOS))
        row_index += 1
    return tuple(rows)


def _plan_hills(rng: np.random.Generator, geometry: MapGeometry, stretch: MassPlan, is_mass: bool,
                keeps_to_band: bool, marker_points: tuple[tuple[float, float], ...],
                marker_clearance_world: float) -> list[HillPlan]:
    """Rows of overlapping hills along one stretch of the perimeter; they shrink and drop toward the stretch ends."""
    markers: np.ndarray = np.asarray(marker_points, dtype=np.float64).reshape(-1, 2)
    play_reach_world: float = min(geometry.extent_x, geometry.extent_y) * MAX_HILL_PLAY_REACH_SIDE_RATIO
    hills: list[HillPlan] = []
    offset_world: float = 0.0
    while offset_world < stretch.length_world:
        along_ratio: float = offset_world / stretch.length_world
        taper: float = float(_smoothstep(np.clip(min(along_ratio, 1.0 - along_ratio) / MASS_END_TAPER_RATIO, 0, 1)))
        edge_point: tuple[float, float]
        normal: np.ndarray
        band_depth_world: float
        edge_point, normal, band_depth_world = _perimeter_point(geometry, stretch.start_world + offset_world)
        tangent: np.ndarray = np.array((normal[1], -normal[0]))
        radius_world: float = math.exp(float(rng.uniform(math.log(MIN_HILL_RADIUS_WORLD),
                                                         math.log(MAX_HILL_RADIUS_WORLD))))
        radius_world *= MASS_END_WIDTH_RATIO + (1 - MASS_END_WIDTH_RATIO) * taper
        along_world: float = radius_world * float(rng.uniform(1.0, MAX_HILL_ELONGATION_RATIO))
        height_taper: float = MASS_END_HEIGHT_RATIO + (1 - MASS_END_HEIGHT_RATIO) * taper
        for row in list_hill_rows(band_depth_world, radius_world, is_mass, keeps_to_band):
            if rng.random() >= row.chance_ratio:
                continue
            play_offset_world: float = radius_world * float(rng.uniform(row.min_offset_ratio, row.max_offset_ratio))
            shift_world: float = along_world * float(rng.uniform(-HILL_ALONG_JITTER_RATIO, HILL_ALONG_JITTER_RATIO))
            centre: np.ndarray = (np.asarray(edge_point) + normal * (band_depth_world + play_offset_world)
                                  + tangent * shift_world)
            peak_world: float = stretch.peak_world * height_taper * float(rng.uniform(row.min_peak_ratio,
                                                                                      row.max_peak_ratio))
            room_world: float = _measure_marker_room((float(centre[0]), float(centre[1])), markers,
                                                     marker_clearance_world)
            max_across_world: float = min(room_world, play_reach_world - play_offset_world)
            if min(room_world, max_across_world) < MIN_PLACED_HILL_RADIUS_WORLD:
                continue
            hills.append(HillPlan(centre=(float(centre[0]), float(centre[1])),
                                  normal=(float(normal[0]), float(normal[1])), along_radius_world=along_world,
                                  across_radius_world=radius_world, peak_world=peak_world,
                                  max_along_radius_world=room_world, max_across_radius_world=max_across_world))
        offset_world += along_world * float(rng.uniform(MIN_HILL_SPACING_RATIO, MAX_HILL_SPACING_RATIO))
    return hills


def _measure_marker_room(point: tuple[float, float], markers: np.ndarray, marker_clearance_world: float) -> float:
    """How far a hill may extend from this point and stay clear of every gameplay marker."""
    if not markers.size:
        return math.inf
    distances_world: np.ndarray = np.hypot(*(markers - np.asarray(point)).T)
    # Hills are drawn in warped coordinates, which can shift them by up to the warp displacement.
    return float(np.min(distances_world) - marker_clearance_world - HILL_WARP_MAX_WORLD)


def _perimeter_point(geometry: MapGeometry, perimeter_world: float) -> tuple[tuple[float, float], np.ndarray, float]:
    """The map-edge point at a perimeter position, its inward normal and the band depth there."""
    extent_x: float = geometry.extent_x
    extent_y: float = geometry.extent_y
    play: PlayRect = geometry.play
    position: float = perimeter_world % measure_perimeter_world(extent_x, extent_y)
    if position < extent_x:
        return (position, 0.0), np.array((0.0, 1.0)), play.min_y
    position -= extent_x
    if position < extent_y:
        return (extent_x, position), np.array((-1.0, 0.0)), extent_x - play.max_x
    position -= extent_y
    if position < extent_x:
        return (extent_x - position, extent_y), np.array((0.0, -1.0)), extent_y - play.max_y
    position -= extent_x
    return (0.0, extent_y - position), np.array((1.0, 0.0)), play.min_x


def _plan_spurs(request: FrameRequest, rng: np.random.Generator, geometry: MapGeometry,
                masses: tuple[MassPlan, ...], marker_points: tuple[tuple[float, float], ...],
                marker_clearance_world: float) -> tuple[SpurPlan, ...]:
    # Every mass gets one spur first; extra spurs go to the longest masses.
    owners: list[int] = list(range(len(masses)))
    by_length: list[int] = sorted(owners, key=lambda index: -masses[index].length_world)
    owners.extend(by_length[index % len(masses)] for index in range(max(0, request.spur_count - len(masses))))
    side_world: float = min(geometry.extent_x, geometry.extent_y)
    spurs: list[SpurPlan] = []
    for owner in owners[:max(request.spur_count, 0)]:
        mass: MassPlan = masses[owner]
        position_ratio: float = float(rng.uniform(SPUR_MIN_POSITION_RATIO, SPUR_MAX_POSITION_RATIO))
        edge_point, normal, band_depth_world = _perimeter_point(
            geometry, mass.start_world + position_ratio * mass.length_world)
        turn_radians: float = math.radians(float(rng.uniform(-SPUR_MAX_TURN_DEGREES, SPUR_MAX_TURN_DEGREES)))
        direction: np.ndarray = np.array((normal[0] * math.cos(turn_radians) - normal[1] * math.sin(turn_radians),
                                          normal[0] * math.sin(turn_radians) + normal[1] * math.cos(turn_radians)))
        origin: np.ndarray = np.asarray(edge_point) + normal * band_depth_world * SPUR_ORIGIN_DEPTH_RATIO
        band_crossing_world: float = band_depth_world * (1 - SPUR_ORIGIN_DEPTH_RATIO) / max(
            math.cos(turn_radians), math.cos(math.radians(SPUR_MAX_TURN_DEGREES)))
        reach_world: float = side_world * SPUR_REACH_SIDE_RATIO * float(rng.uniform(MIN_SPUR_REACH_RATIO, 1.0))
        bends: np.ndarray = rng.normal(0.0, SPUR_BEND_RATIO, SPUR_CONTROL_POINTS)
        spurs.append(_fit_spur(geometry, mass, origin, direction, band_crossing_world, reach_world, bends,
                               marker_points, marker_clearance_world))
    return tuple(spurs)


def _fit_spur(geometry: MapGeometry, mass: MassPlan, origin: np.ndarray, direction: np.ndarray,
              band_crossing_world: float, reach_world: float, bends: np.ndarray,
              marker_points: tuple[tuple[float, float], ...], marker_clearance_world: float) -> SpurPlan:
    """A bent spur polyline, shortened in steps until its tip clears every gameplay marker."""
    normal: np.ndarray = np.array((-direction[1], direction[0]))
    markers: np.ndarray = np.asarray(marker_points, dtype=np.float64).reshape(-1, 2)
    while True:
        length_world: float = band_crossing_world + reach_world
        fractions: np.ndarray = np.linspace(0.0, 1.0, SPUR_CONTROL_POINTS)
        # The root stays on the mass axis; bends grow toward the tip.
        offsets: np.ndarray = bends * length_world * fractions
        points: np.ndarray = origin + np.outer(fractions * length_world, direction) + np.outer(offsets, normal)
        points[:, 0] = np.clip(points[:, 0], 0.0, geometry.extent_x)
        points[:, 1] = np.clip(points[:, 1], 0.0, geometry.extent_y)
        tip_clear: bool = not markers.size or float(np.min(np.hypot(*(markers - points[-1]).T))) >= marker_clearance_world
        if tip_clear or reach_world <= 0:
            break
        reach_world = max(0.0, reach_world - band_crossing_world * SPUR_SHORTEN_STEP_RATIO
                          - reach_world * SPUR_SHORTEN_STEP_RATIO)
    # Spur hills are the rim's own hills: the root is a full-size hill, narrowing toward the tip.
    return SpurPlan(tuple((float(x), float(y)) for x, y in points), mass.peak_world * SPUR_ROOT_HEIGHT_RATIO,
                    MAX_HILL_RADIUS_WORLD, reach_world > 0)


def _smoothstep(ratio: np.ndarray) -> np.ndarray:
    return ratio * ratio * (3.0 - 2.0 * ratio)


def _along_noise(perimeter_world: np.ndarray, wavelength_world: float, seed: int) -> np.ndarray:
    return terrain_noise.fbm_1d(perimeter_world, wavelength_world, seed)


def build_mass_field(geometry: MapGeometry, layout: FrameLayout, width_scale_ratio: float) -> np.ndarray:
    """Mountain hills above the current ground in world units, before their small-hill detail.

    Hills may cross the playable edge up to their planned caps; ``width_scale_ratio`` scales every rim hill.
    """
    return _build_hill_field(geometry, layout.hills, width_scale_ratio, layout.hill_softness_world)


def build_foothill_field(geometry: MapGeometry, layout: FrameLayout, width_scale_ratio: float) -> np.ndarray:
    """The low swell of the gap stretches, kept without detail so it stays under the raised rise, and settled to
    FOOTHILL_MAX_SLOPE_DEGREES so it stays flat ground."""
    swell_world: np.ndarray = _build_hill_field(geometry, layout.foothills, width_scale_ratio, FOOTHILL_SOFTNESS_WORLD)
    return limit_slope(swell_world, FOOTHILL_MAX_SLOPE_DEGREES)


def _build_hill_field(geometry: MapGeometry, hills: Iterable[HillPlan], width_scale_ratio: float,
                      softness_world: float) -> np.ndarray:
    """Overlapping rounded hills merged by a smooth maximum: k * log(1 + sum(exp(h / k) - 1)), zero with no hill."""
    accumulated: np.ndarray = np.zeros(geometry.shape, dtype=np.float64)
    for hill in hills:
        rows: slice
        cols: slice
        membership: np.ndarray
        rows, cols, membership = _measure_hill_membership(geometry, hill, width_scale_ratio)
        accumulated[rows, cols] += np.expm1(hill.peak_world * membership / softness_world)
    return softness_world * np.log1p(accumulated)


def _measure_hill_membership(geometry: MapGeometry, hill: HillPlan,
                             width_scale_ratio: float) -> tuple[slice, slice, np.ndarray]:
    """The window a hill can touch and its rounded 0..1 profile there, flat-topped at the centre and the foot."""
    scale_ratio: float = width_scale_ratio if hill.grows_with_scale else min(width_scale_ratio, 1.0)
    along_world: float = min(hill.along_radius_world * scale_ratio, hill.max_along_radius_world)
    across_world: float = min(hill.across_radius_world * scale_ratio, hill.max_across_radius_world)
    normal: np.ndarray = np.asarray(hill.normal)
    centre: np.ndarray = np.asarray(hill.centre)
    rows: slice
    cols: slice
    rows, cols = _find_hill_window(geometry, centre, max(along_world, across_world))
    offset_x: np.ndarray = geometry.hill_x[rows, cols] - centre[0]
    offset_y: np.ndarray = geometry.hill_y[rows, cols] - centre[1]
    # The along axis is the normal turned clockwise, so it runs along the map edge (or across a spur).
    along_offset: np.ndarray = offset_x * normal[1] - offset_y * normal[0]
    across_offset: np.ndarray = offset_x * normal[0] + offset_y * normal[1]
    distance_ratio: np.ndarray = np.hypot(along_offset / along_world, across_offset / across_world)
    return rows, cols, _smoothstep(np.clip(1.0 - distance_ratio, 0, 1))


def _find_hill_window(geometry: MapGeometry, centre: np.ndarray, radius_world: float) -> tuple[slice, slice]:
    """Grid rows and columns that can fall inside a hill once the warp has moved them."""
    reach_world: float = radius_world + HILL_WARP_MAX_WORLD
    first_col: int = max(0, math.floor((centre[0] - reach_world) / shaping.CELL))
    last_col: int = min(geometry.shape[1], math.ceil((centre[0] + reach_world) / shaping.CELL) + 1)
    first_row: int = max(0, math.floor((centre[1] - reach_world) / shaping.CELL))
    last_row: int = min(geometry.shape[0], math.ceil((centre[1] + reach_world) / shaping.CELL) + 1)
    return slice(first_row, last_row), slice(first_col, last_col)


def build_plateau_field(geometry: MapGeometry, layout: FrameLayout, depth_scale_ratio: float) -> np.ndarray:
    """A raised shelf filling part of the band, its escarpment and crest height wandering; zero inside the play area."""
    shelf_depth_world: np.ndarray = np.minimum(
        geometry.band_depth_world * depth_scale_ratio * (1 + PLATEAU_EDGE_NOISE_RATIO * geometry.shelf_noise),
        geometry.band_depth_world)
    # Shipped plateau crests vary 0.21 (Felucia) to 0.83 (Utapau) of their mean height along the edges.
    crest_world: np.ndarray = layout.plateau_height_world * np.maximum(
        MIN_PLATEAU_CREST_RATIO, 1 + PLATEAU_CREST_NOISE_RATIO * geometry.shelf_crest_noise)
    # The escarpment widens with its height so the face stays under the very steep slope.
    escarpment_width_world: np.ndarray = crest_world * PLATEAU_ESCARPMENT_RUN_PER_RISE_RATIO
    escarpment: np.ndarray = _smoothstep(np.clip(
        (shelf_depth_world - geometry.depth_world) / escarpment_width_world, 0, 1))
    height: np.ndarray = crest_world * escarpment * (1 + PLATEAU_TOP_RELIEF_RATIO * geometry.top_relief)
    return height * geometry.outside_play_ratio


def build_spur_field(geometry: MapGeometry, layout: FrameLayout, width_scale_ratio: float) -> np.ndarray:
    """Chains of shrinking hills from the masses into the play area.

    Spurs narrow (never widen) with ``width_scale_ratio``, so small rim area targets stay reachable.
    """
    hills: list[HillPlan] = []
    for spur in layout.spurs:
        hills.extend(list_spur_hills(spur))
    return _build_hill_field(geometry, hills, width_scale_ratio, layout.hill_softness_world)


def list_spur_hills(spur: SpurPlan) -> list[HillPlan]:
    """Hills spaced along the spur curve, narrowing and dropping toward its tip."""
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(spur.points)
    if not len(arc):
        return []
    hills: list[HillPlan] = []
    spacing_world: float = spur.root_half_width_world * SPUR_HILL_SPACING_RATIO
    for along_world in np.arange(0.0, arc[-1], spacing_world):
        along_ratio: float = float(along_world / arc[-1])
        index: int = int(np.searchsorted(arc, along_world))
        heading: np.ndarray = curve[min(index + 1, len(curve) - 1)] - curve[max(index - 1, 0)]
        heading = heading / max(float(np.hypot(*heading)), np.finfo(np.float64).tiny)
        radius_world: float = spur.root_half_width_world * (1 - (1 - SPUR_TIP_WIDTH_RATIO) * along_ratio)
        peak_world: float = spur.root_height_world * (1 - along_ratio) ** SPUR_TAPER_POWER
        # The across axis lies along the spur heading, so each hill is stretched along the ridge.
        across_world: float = radius_world * SPUR_HILL_ELONGATION_RATIO
        hills.append(HillPlan(centre=(float(curve[index][0]), float(curve[index][1])),
                              normal=(float(heading[0]), float(heading[1])), along_radius_world=radius_world,
                              across_radius_world=across_world, peak_world=peak_world,
                              max_along_radius_world=radius_world, max_across_radius_world=across_world,
                              grows_with_scale=False))
    return hills


def limit_slope(field_world: np.ndarray, max_slope_degrees: float) -> np.ndarray:
    """The field lowered (never raised) until no step to a neighbour is steeper than the limit, like talus settling."""
    step_world: float = math.tan(math.radians(max_slope_degrees)) * shaping.CELL
    neighbour_steps: tuple[tuple[int, int, float], ...] = tuple(
        (row_shift, col_shift, step_world * math.hypot(row_shift, col_shift))
        for row_shift in (-1, 0, 1) for col_shift in (-1, 0, 1) if row_shift or col_shift)
    limited: np.ndarray = field_world.copy()
    # Each pass lowers a too-steep face by one step, so the tallest field needs at most this many passes.
    pass_count: int = math.ceil(float(field_world.max(initial=0.0)) / step_world) + 1
    for _ in range(pass_count):
        padded: np.ndarray = np.pad(limited, 1, mode="edge")
        ceiling: np.ndarray = limited.copy()
        for row_shift, col_shift, step in neighbour_steps:
            neighbour: np.ndarray = padded[1 + row_shift:padded.shape[0] - 1 + row_shift,
                                           1 + col_shift:padded.shape[1] - 1 + col_shift]
            np.minimum(ceiling, neighbour + step, out=ceiling)
        if np.array_equal(ceiling, limited):
            break
        limited = ceiling
    return limited


def cut_open_gaps(geometry: MapGeometry, layout: FrameLayout, field_world: np.ndarray) -> np.ndarray:
    """The field with every explicit road or river exit cut down to the current ground as a valley that flares and
    bends toward the map edge, its walls at OPEN_GAP_WALL_SLOPE_DEGREES."""
    perimeter_world: float = measure_perimeter_world(geometry.extent_x, geometry.extent_y)
    feather_world: np.ndarray = np.clip(
        field_world * SMOOTHSTEP_PEAK_GRADIENT_RATIO / math.tan(math.radians(OPEN_GAP_WALL_SLOPE_DEGREES)),
        MIN_OPEN_GAP_FEATHER_WORLD, MAX_OPEN_GAP_FEATHER_WORLD)
    # 0 at the frame's innermost reach into the play area, 1 at the map edge.
    reach_world: np.ndarray = geometry.band_depth_world + MAX_PLAY_LIFT_DEPTH_WORLD
    outward_ratio: np.ndarray = np.clip((reach_world - geometry.depth_world) / reach_world, 0, 1)
    cut_world: np.ndarray = field_world.copy()
    for gap in layout.open_gaps:
        offset_world: np.ndarray = ((geometry.perimeter_world - gap.position_world + perimeter_world * HALF_RATIO)
                                    % perimeter_world - perimeter_world * HALF_RATIO)
        bent_offset_world: np.ndarray = offset_world - OPEN_GAP_BEND_WORLD * outward_ratio * geometry.gap_bend_noise
        half_width_world: np.ndarray = (gap.width_world * HALF_RATIO + outward_ratio * (
            OPEN_GAP_FLARE_WORLD + OPEN_GAP_SIDE_WANDER_WORLD * geometry.gap_side_noise))
        cut_world *= _smoothstep(np.clip((np.abs(bent_offset_world) - half_width_world) / feather_world, 0, 1))
    return cut_world


def build_hill_relief_field(geometry: MapGeometry, layout: FrameLayout, scale_ratio: float,
                            spur_field: np.ndarray) -> np.ndarray:
    """Mass and spur hills with their small-hill detail and exits cut, before the slope limit.

    The frame scales this field by its height ratio, so the rim's neighbour relief is a closed-form function of the
    ratio; the agent tool solves the ratio on this field.
    """
    hills_world: np.ndarray = np.maximum(build_mass_field(geometry, layout, scale_ratio), spur_field)
    # Cut after joining spurs so a spur cannot close a deliberately open road or river exit.
    return cut_open_gaps(geometry, layout, hills_world * (1 + RIM_DETAIL_RATIO * geometry.rim_detail))


def bench_field(geometry: MapGeometry, field_world: np.ndarray, bench_ratio: float) -> np.ndarray:
    """The field moved bench_ratio of the way (0 = as built, 1 = level treads) toward its benched form: each height
    rounds to the nearer tread of its wandering step, and the riser between two treads is a smoothstep over the middle
    BENCH_RISER_SHARE_RATIO of the step. Rounding to the nearer tread keeps the rim's mean height; zero stays zero.
    Benches fade in outside the playable bounds (BENCH_BOUND_CLEARANCE_WORLD, BENCH_BOUND_FADE_WORLD)."""
    if bench_ratio <= 0:
        return field_world
    step_world: np.ndarray = BENCH_STEP_HEIGHT_WORLD * (1 + BENCH_STEP_WANDER_RATIO * geometry.bench_step_noise)
    steps: np.ndarray = field_world / step_world
    whole_steps: np.ndarray = np.floor(steps)
    riser_start_ratio: float = (1 - BENCH_RISER_SHARE_RATIO) * HALF_RATIO
    riser_ratio: np.ndarray = _smoothstep(np.clip((steps - whole_steps - riser_start_ratio) / BENCH_RISER_SHARE_RATIO,
                                                  0, 1))
    benched_world: np.ndarray = step_world * (whole_steps + riser_ratio)
    bench_weight: np.ndarray = _smoothstep(np.clip(
        (geometry.outside_play_world - BENCH_BOUND_CLEARANCE_WORLD) / BENCH_BOUND_FADE_WORLD, 0, 1))
    return field_world + bench_ratio * bench_weight * (benched_world - field_world)


def confine_to_edge_strip(geometry: MapGeometry, field_world: np.ndarray) -> np.ndarray:
    """The field faded out between MAX_PLAY_LIFT_DEPTH_WORLD - PLAY_LIFT_FADE_WORLD and MAX_PLAY_LIFT_DEPTH_WORLD
    inside the playable edge, and zero deeper in; the border band keeps all of it."""
    keep_ratio: np.ndarray = _smoothstep(np.clip(
        (MAX_PLAY_LIFT_DEPTH_WORLD - measure_play_inset_world(geometry)) / PLAY_LIFT_FADE_WORLD, 0, 1))
    return field_world * keep_ratio


def measure_play_inset_world(geometry: MapGeometry) -> np.ndarray:
    """Every vertex's distance inside the playable rectangle from its nearest edge; negative outside it."""
    play: PlayRect = geometry.play
    return np.minimum.reduce((geometry.grid_x - play.min_x, play.max_x - geometry.grid_x,
                              geometry.grid_y - play.min_y, play.max_y - geometry.grid_y))


def measure_play_fade_ratio(geometry: MapGeometry) -> np.ndarray:
    """How far each vertex lies into the fade of the frame's play-area part: 0 out past a seeded line wandering about
    PLAY_FADE_START_WORLD outside the playable edge, 1 at the mirrored foot as far inside it."""
    fade_half_world: np.ndarray = PLAY_FADE_START_WORLD + PLAY_FADE_WANDER_WORLD * geometry.play_fade_noise
    fade_width_world: np.ndarray = 2 * fade_half_world
    return _smoothstep(np.clip((measure_play_inset_world(geometry) + fade_half_world) / fade_width_world, 0, 1))


def build_frame_field(frame_type: BuiltFrameType, geometry: MapGeometry, layout: FrameLayout,
                      scale_ratio: float, spur_field: np.ndarray, height_ratio: float = 1.0,
                      hill_relief_field: np.ndarray | None = None, seed: int = 0,
                      held: np.ndarray | None = None, border_fill_world: np.ndarray | None = None,
                      bench_ratio: float = 0.0) -> np.ndarray:
    """The whole frame's height above the current ground.

    ``scale_ratio`` widens hills or deepens the shelf; ``height_ratio`` raises every mountain mass and spur hill
    (the plateau keeps its fixed shelf, and foothills their low swell), and ``bench_ratio`` steps them toward benches
    (bench_field). A caller that already built
    ``build_hill_relief_field`` for the same scale passes it to skip rebuilding every hill. ``border_fill_world`` is
    the least lift of each border vertex (tools_frame.build_border_fill_world: a raise toward the play edge's ground
    and the floor datum, eased in from the bound's own ground over BORDER_EDGE_EASE_WORLD, so it needs no fade of its
    own); open exits stay as they are. Nothing lifts ground past the edge strip (confine_to_edge_strip).
    ``held`` vertices (stored route beds and channels) get no field, and the frame eases down to them at its slope
    limit.
    """
    if frame_type == "dunes":
        lobes_world: np.ndarray = np.maximum(build_mass_field(geometry, layout, scale_ratio), spur_field)
        envelope: np.ndarray = np.clip(lobes_world / DUNE_FRAME_ENVELOPE_HEIGHT_WORLD, 0, 1)
        rng: np.random.Generator = np.random.default_rng(seed)
        amplitude_world: float = float(rng.uniform(DUNE_FRAME_MIN_AMPLITUDE_WORLD, DUNE_FRAME_MAX_AMPLITUDE_WORLD))
        spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
            "dunes", amplitude_world, DUNE_FRAME_FEATURE_SCALE_WORLD,
            terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO, seed, DUNE_FRAME_DIRECTION_DEGREES)
        # Lobes cross the playable bound; the dune field fades at their feet, never at a rectangular strip edge.
        dunes_world: np.ndarray = amplitude_world * terrain_noise.dune_relief(geometry.grid_x, geometry.grid_y, spec)
        field = cut_open_gaps(geometry, layout, lobes_world + envelope * dunes_world)
        field = limit_slope(field, DUNE_FRAME_MAX_SLOPE_DEGREES)
    elif frame_type == "plateau":
        field: np.ndarray = cut_open_gaps(geometry, layout,
                                          np.maximum(build_plateau_field(geometry, layout, scale_ratio), spur_field))
    else:
        if hill_relief_field is None:
            hill_relief_field = build_hill_relief_field(geometry, layout, scale_ratio, spur_field)
        field = np.maximum(bench_field(geometry, height_ratio * hill_relief_field, bench_ratio),
                           cut_open_gaps(geometry, layout, build_foothill_field(geometry, layout, scale_ratio)))
    if border_fill_world is not None:
        field = np.maximum(field, cut_open_gaps(geometry, layout, border_fill_world))
    field = confine_to_edge_strip(geometry, field)
    if held is not None:
        field = np.where(held, 0.0, field)
    # Exit feathers, held ground and narrow hills can still leave faces too steep; lower them rather than reject.
    field = limit_slope(field, MAX_FRAME_SLOPE_DEGREES)
    return np.where(field >= MIN_FIELD_WORLD, field, 0.0)

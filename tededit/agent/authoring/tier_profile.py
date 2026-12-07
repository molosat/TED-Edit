"""Learned tier relief (layered map method, layer 2 for tier planets): flat levels stacked by cliffs, plus mesas.

Owns the TierProfile numbers (levels, spacing, level area shares, cliff run, mesa count, size and rise), finding the
flat levels of a heightfield, measuring a profile from one map, the level area shares a generated map is gated on,
pooling several maps' profiles into a family profile, and the sunk basin a tier map's water may stand on
(SunkBasin). Shipped maps are measurement sources only: nothing here returns reference heights. Synthesis lives in
tier_generator; the tool in tededit.agent.tools_tiers.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tededit import shaping
from . import relief_raster
from .relief_profile import FLAT_SLOPE_DEGREES, ROLLING_SLOPE_MIN_DEGREES, SQUARE_WORLD_PER_HECTARE

# Tiers are flat levels: the heights of flat ground are binned, and a level is a bin whose neighbourhood of half a
# spacing holds at least TIER_MIN_PEAK_SHARE of the region, at least TIER_MIN_SPACING_WORLD from a stronger level.
# Calibrated on the 24 shipped land skirmish maps (table in tests/test_agent_layer_profiles.py): the weakest counted
# level is Ryloth's upper one (0.125), the strongest uncounted one Hoth's (0.101); Endor's reaches 0.087. A 60-unit
# spacing keeps Yavin's two levels (60 apart) separate; at 80 they merge.
TIER_HEIGHT_BIN_WORLD = 10.0
TIER_MIN_SPACING_WORLD = 60.0
TIER_MIN_PEAK_SHARE = 0.12
MIN_TIER_LEVELS = 2
# A cliff is read on the ground between two levels, in the middle half of their gap, that is steeper than rolling
# ground: gentle ramps and flats at in-between heights are not cliffs. The cliff's run is the gap over the tangent of
# the 90th percentile slope there, which reads the cliff faces rather than the ramps beside them (Mandalore 36, Yavin
# 59 world units; at the 75th percentile the ramps pulled Mandalore's run to 144 and generated cliffs read soft).
CLIFF_GAP_MARGIN_RATIO = 0.25
CLIFF_SLOPE_PERCENT = 90.0
# Mesas are flat-topped high plateaus: connected ground above the top level by more than half the top spacing,
# at least MESA_MIN_AREA_HECTARES, with at least MESA_MIN_FLAT_RATIO of it flat (rough peaks are not mesas). On
# Mandalore this keeps the ~290 plateaus a review measured, which hold 4% of the area as flat ground and so never count
# as a level of their own.
MESA_MIN_AREA_HECTARES = 5.0
MESA_MIN_FLAT_RATIO = 0.3
NO_MESA_AREA_HECTARES: tuple[float, float] = (0.0, 0.0)
# Level edges are read point by point on the outline of the ground nearest each upper level: within EDGE_WINDOW_WORLD
# of the point, the cliff's height is the 5th-95th percentile height spread and its run that height over the tangent
# of the steepest slope. Variation along an edge is the log-normal spread of those runs and heights; how far it holds
# is the distance at which the runs of two edge points stop correlating (below 1/e), read on up to
# EDGE_CORRELATION_SAMPLE_COUNT points in EDGE_CORRELATION_BIN_WORLD distance bins.
EDGE_WINDOW_WORLD = 80.0
EDGE_SPREAD_PERCENTS: tuple[float, float] = (5.0, 95.0)
EDGE_CORRELATION_SAMPLE_COUNT = 1500
EDGE_CORRELATION_BIN_WORLD = 20.0
EDGE_CORRELATION_MAX_WORLD = 1500.0
EDGE_CORRELATION_SEED = 0
# Two points make the first pair; the run counts as decorrelated once the mean product of pairs falls below 1/e.
MIN_CORRELATION_POINTS = 2
RUN_DECORRELATED_RATIO = math.exp(-1.0)
# A stretch of edge whose steepest slope stays under this is a ramp: a way up the level.
RAMP_MAX_SLOPE_DEGREES = 15.0
# A cliff's slope never reaches a flat tangent; this floor keeps a run finite on a flat edge point.
MIN_EDGE_SLOPE_DEGREES = 1.0
METRES_PER_KM = 1000.0
# Level surfaces are the heights left after removing each cell's nearest level, read on level ground at least
# SURFACE_EDGE_CLEARANCE_WORLD from any level edge, off mesas and above canyons (more than half the lowest spacing
# below the lowest level is the water layer's).
SURFACE_EDGE_CLEARANCE_WORLD = 150.0
# A tier map's water stands on a sunk basin level when its wet ground lies more than SUNK_BASIN_MIN_DEPTH_SPACINGS of
# the lowest spacing under the lowest level (shallower water is the lowest level's own shore: Bothawui 0.18, Kamino
# 0.06 spacings) and along the map edge, its median distance to the grid edge under
# SUNK_BASIN_MAX_EDGE_DISTANCE_WORLD. On the shipped wet maps Dantooine's basins read 380 (Bothawui 500, Kamino 460),
# while water canyons and inland ponds read 1080 to 1440 (Mandalore 1340, Felucia, Endor, Corellia): those are
# carve_path River's and sink_ponds', not a level.
SUNK_BASIN_MIN_DEPTH_SPACINGS = 0.5
SUNK_BASIN_MAX_EDGE_DISTANCE_WORLD = 800.0


@dataclass(frozen=True)
class TierProfile:
    """A tier map's levels and mesas. Level area shares are of the measured region without its mesas (they sum to
    1); spacing runs from each level to the next one up."""
    tier_count: int
    base_level_world: float                      # height of the lowest level
    tier_spacing_world: tuple[float, ...]        # tier_count - 1 gaps, lowest first
    level_area_shares: tuple[float, ...]         # tier_count shares, lowest first
    edge_falloff_world: float                    # horizontal run of a cliff between two levels
    mesa_count: int
    mesa_area_hectares: tuple[float, float]      # smallest and largest mesa; NO_MESA_AREA_HECTARES without mesas
    mesa_rise_world: float                       # median mesa top above the top level; 0 without mesas
    edge_run_log_sd: float                       # spread of the cliff run along level edges (natural log)
    edge_height_log_sd: float                    # spread of the cliff height along level edges (natural log)
    edge_run_correlation_world: float            # distance over which an edge's run holds
    ramps_per_edge_km: float
    surface_rms_world: float                     # relief left on the levels' surfaces

    @property
    def level_heights_world(self) -> tuple[float, ...]:
        return tuple(self.base_level_world + float(rise) for rise in np.cumsum((0.0, *self.tier_spacing_world)))


@dataclass(frozen=True)
class SunkBasin:
    """Water on a sunk level along the map edge, under a tier map's lowest level (see SUNK_BASIN_MIN_DEPTH_SPACINGS);
    the table stands water_depth_world over its floor and floods nothing else."""
    map_share: float               # wet ground's share of the whole map
    floor_depth_spacings: float    # the wet ground's median height under the lowest level, in lowest spacings
    water_depth_world: float       # median water depth over the wet ground
    region_share_ratio: float      # the part of the wet ground inside the measured region (the playable area)


@dataclass(frozen=True)
class FlatLevel:
    height_world: float
    peak_share: float          # flat ground within half a spacing of the level, as a share of the region


def find_flat_levels(heights_world: np.ndarray, region: np.ndarray) -> list[FlatLevel]:
    """The flat levels of region, lowest first (see TIER_MIN_PEAK_SHARE)."""
    slopes_degrees: np.ndarray = relief_raster.measure_slope_degrees(heights_world)
    flat_heights_world: np.ndarray = heights_world[region & (slopes_degrees < FLAT_SLOPE_DEGREES)]
    if not flat_heights_world.size:
        return []
    # One bin past the highest flat height, so np.arange's open end still closes the top bin around it.
    edges_world: np.ndarray = np.arange(flat_heights_world.min(), flat_heights_world.max() + 2 * TIER_HEIGHT_BIN_WORLD,
                                        TIER_HEIGHT_BIN_WORLD)
    counts: np.ndarray = np.histogram(flat_heights_world, edges_world)[0]
    shares: np.ndarray = counts / region.sum()
    centres_world: np.ndarray = edges_world[:-1] + TIER_HEIGHT_BIN_WORLD / 2
    levels: list[FlatLevel] = []
    # Strongest bins first, so a weaker bin near a counted level never counts as a level of its own.
    for index in np.argsort(-shares, kind="stable"):
        centre_world: float = float(centres_world[index])
        if any(abs(centre_world - level.height_world) < TIER_MIN_SPACING_WORLD for level in levels):
            continue
        level_share: float = float(shares[np.abs(centres_world - centre_world) < TIER_MIN_SPACING_WORLD / 2].sum())
        if level_share >= TIER_MIN_PEAK_SHARE:
            levels.append(FlatLevel(centre_world, level_share))
    return sorted(levels, key=lambda level: level.height_world)


def find_mesas(heights_world: np.ndarray, region: np.ndarray,
               level_heights_world: Sequence[float]) -> list[np.ndarray]:
    """Masks of the mesas standing above the top level (see MESA_MIN_AREA_HECTARES)."""
    top_world: float = level_heights_world[-1]
    floor_world: float = top_world + (top_world - level_heights_world[-2]) / 2
    flat: np.ndarray = relief_raster.measure_slope_degrees(heights_world) < FLAT_SLOPE_DEGREES
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(region & (heights_world >= floor_world))
    min_cells: float = MESA_MIN_AREA_HECTARES * SQUARE_WORLD_PER_HECTARE / shaping.CELL ** 2
    mesas: list[np.ndarray] = []
    for label in range(1, count + 1):
        component: np.ndarray = labels == label
        if component.sum() >= min_cells and flat[component].mean() >= MESA_MIN_FLAT_RATIO:
            mesas.append(component)
    return mesas


def measure_level_area_shares(heights_world: np.ndarray, region: np.ndarray, level_heights_world: Sequence[float],
                              mesa_mask: np.ndarray) -> tuple[float, ...]:
    """Each level's share of region without mesa_mask, every cell counted at its nearest level (canyons count at the
    lowest level, rough peaks at the top one)."""
    counted: np.ndarray = region & ~mesa_mask
    midpoints_world: np.ndarray = (np.asarray(level_heights_world[1:]) + np.asarray(level_heights_world[:-1])) / 2
    nearest: np.ndarray = np.searchsorted(midpoints_world, heights_world[counted])
    counts: np.ndarray = np.bincount(nearest, minlength=len(level_heights_world))
    return tuple(float(count) / max(int(counted.sum()), 1) for count in counts)


def measure_edge_falloff_world(heights_world: np.ndarray, region: np.ndarray,
                               level_heights_world: Sequence[float]) -> float:
    """The median cliff run over the level pairs that have cliffs (see CLIFF_SLOPE_PERCENT); 0 without any."""
    slopes_degrees: np.ndarray = relief_raster.measure_slope_degrees(heights_world)
    runs_world: list[float] = []
    for lower_world, upper_world in zip(level_heights_world[:-1], level_heights_world[1:]):
        gap_world: float = upper_world - lower_world
        margin_world: float = gap_world * CLIFF_GAP_MARGIN_RATIO
        is_between: np.ndarray = ((heights_world > lower_world + margin_world)
                                  & (heights_world < upper_world - margin_world))
        cliff_slopes_degrees: np.ndarray = slopes_degrees[region & is_between
                                                          & (slopes_degrees >= ROLLING_SLOPE_MIN_DEGREES)]
        if cliff_slopes_degrees.size:
            cliff_degrees: float = float(np.percentile(cliff_slopes_degrees, CLIFF_SLOPE_PERCENT))
            runs_world.append(gap_world / math.tan(math.radians(cliff_degrees)))
    return float(np.median(runs_world)) if runs_world else 0.0


def _find_nearest_levels(heights_world: np.ndarray, level_heights_world: Sequence[float]) -> np.ndarray:
    midpoints_world: np.ndarray = (np.asarray(level_heights_world[1:]) + np.asarray(level_heights_world[:-1])) / 2
    return np.searchsorted(midpoints_world, heights_world)


def find_level_edges(heights_world: np.ndarray, region: np.ndarray,
                     level_heights_world: Sequence[float]) -> np.ndarray:
    """Cells of region on the outline of the ground nearest each upper level (or above it)."""
    nearest: np.ndarray = _find_nearest_levels(heights_world, level_heights_world)
    edges: np.ndarray = np.zeros(region.shape, dtype=bool)
    for level in range(1, len(level_heights_world)):
        at_or_above: np.ndarray = nearest >= level
        edges |= at_or_above & ~relief_raster.shrink_mask(at_or_above, 1)
    return edges & region


@dataclass(frozen=True)
class EdgePoints:
    """Per level-edge cell: where it is, its cliff run and height, and its steepest slope."""
    rows: np.ndarray
    cols: np.ndarray
    runs_world: np.ndarray
    heights_world: np.ndarray
    steepest_degrees: np.ndarray

    @property
    def length_km(self) -> float:
        return self.rows.size * shaping.CELL / METRES_PER_KM


def measure_edge_points(heights_world: np.ndarray, edges: np.ndarray) -> EdgePoints:
    reach_cells: int = round(EDGE_WINDOW_WORLD / shaping.CELL)
    window_side: int = 2 * reach_cells + 1
    padded_heights: np.ndarray = np.pad(heights_world, reach_cells, mode="edge")
    padded_slopes: np.ndarray = np.pad(relief_raster.measure_slope_degrees(heights_world), reach_cells, mode="edge")
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(edges)
    # The window view at (row, col) of the padded grid starts there, so it is centred on (row, col) of the unpadded one.
    height_windows: np.ndarray = sliding_window_view(padded_heights, (window_side, window_side))[rows, cols]
    slope_windows: np.ndarray = sliding_window_view(padded_slopes, (window_side, window_side))[rows, cols]
    low_world: np.ndarray
    high_world: np.ndarray
    low_world, high_world = np.percentile(height_windows.reshape(rows.size, -1), EDGE_SPREAD_PERCENTS, axis=1)
    cliff_heights_world: np.ndarray = high_world - low_world
    steepest_degrees: np.ndarray = slope_windows.reshape(rows.size, -1).max(axis=1)
    tangents: np.ndarray = np.tan(np.radians(np.maximum(steepest_degrees, MIN_EDGE_SLOPE_DEGREES)))
    return EdgePoints(rows, cols, cliff_heights_world / tangents, cliff_heights_world, steepest_degrees)


def _measure_log_sd(values: np.ndarray) -> float:
    """Spread of the natural log of values, those under one world unit read as one."""
    return float(np.log(np.maximum(values, 1.0)).std()) if values.size else 0.0


def measure_run_correlation_world(points: EdgePoints) -> float:
    """The distance at which the log runs of two edge points stop correlating (below 1/e); 0 with too few points."""
    if points.rows.size < MIN_CORRELATION_POINTS:
        return 0.0
    generator: np.random.Generator = np.random.default_rng(EDGE_CORRELATION_SEED)
    sample: np.ndarray = generator.choice(points.rows.size, size=min(EDGE_CORRELATION_SAMPLE_COUNT, points.rows.size),
                                          replace=False)
    log_runs: np.ndarray = np.log(np.maximum(points.runs_world[sample], 1.0))
    standardized: np.ndarray = (log_runs - log_runs.mean()) / max(float(log_runs.std()), np.finfo(float).eps)
    rows: np.ndarray = points.rows[sample].astype(np.float64)
    cols: np.ndarray = points.cols[sample].astype(np.float64)
    distances_world: np.ndarray = np.hypot(rows[:, None] - rows[None, :], cols[:, None] - cols[None, :]) * shaping.CELL
    products: np.ndarray = standardized[:, None] * standardized[None, :]
    bin_index: np.ndarray = (distances_world / EDGE_CORRELATION_BIN_WORLD).astype(int)
    # Bin 0 holds each point paired with itself; real pairs start at bin 1.
    for index in range(1, int(EDGE_CORRELATION_MAX_WORLD / EDGE_CORRELATION_BIN_WORLD)):
        in_bin: np.ndarray = bin_index == index
        if in_bin.any() and products[in_bin].mean() < RUN_DECORRELATED_RATIO:
            return index * EDGE_CORRELATION_BIN_WORLD
    return EDGE_CORRELATION_MAX_WORLD


def count_ramps(points: EdgePoints, shape: tuple[int, int]) -> int:
    """Stretches of edge under RAMP_MAX_SLOPE_DEGREES; neighbouring ramp points are one ramp."""
    ramp_cells: np.ndarray = np.zeros(shape, dtype=bool)
    is_ramp: np.ndarray = points.steepest_degrees < RAMP_MAX_SLOPE_DEGREES
    ramp_cells[points.rows[is_ramp], points.cols[is_ramp]] = True
    return relief_raster.label_components(relief_raster.grow_mask(ramp_cells, 1))[1]


@dataclass(frozen=True)
class EdgeVariation:
    run_log_sd: float
    height_log_sd: float
    run_correlation_world: float
    ramps_per_km: float


def measure_edge_variation(heights_world: np.ndarray, region: np.ndarray,
                           level_heights_world: Sequence[float]) -> EdgeVariation:
    edges: np.ndarray = find_level_edges(heights_world, region, level_heights_world)
    points: EdgePoints = measure_edge_points(heights_world, edges)
    ramps_per_km: float = count_ramps(points, region.shape) / points.length_km if points.rows.size else 0.0
    return EdgeVariation(_measure_log_sd(points.runs_world), _measure_log_sd(points.heights_world),
                         measure_run_correlation_world(points), ramps_per_km)


def measure_level_surface(heights_world: np.ndarray, region: np.ndarray, level_heights_world: Sequence[float],
                          mesa_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(residual, surface): heights minus each cell's nearest level, and the level ground it is read on (see
    SURFACE_EDGE_CLEARANCE_WORLD)."""
    levels_world: np.ndarray = np.asarray(level_heights_world)
    residual_world: np.ndarray = heights_world - levels_world[_find_nearest_levels(heights_world, levels_world)]
    edges: np.ndarray = find_level_edges(heights_world, region, level_heights_world)
    clear_of_edges: np.ndarray = (relief_raster.measure_distance_cells(edges) * shaping.CELL
                                  > SURFACE_EDGE_CLEARANCE_WORLD)
    canyon_floor_world: float = float(levels_world[0] - (levels_world[1] - levels_world[0]) / 2)
    surface: np.ndarray = region & ~mesa_mask & clear_of_edges & (heights_world >= canyon_floor_world)
    return residual_world, surface


def measure_tier_profile(heights_world: np.ndarray, region: np.ndarray) -> TierProfile | None:
    """The tier profile of region, None when it has fewer than MIN_TIER_LEVELS flat levels."""
    levels: list[FlatLevel] = find_flat_levels(heights_world, region)
    if len(levels) < MIN_TIER_LEVELS:
        return None
    heights: list[float] = [level.height_world for level in levels]
    mesas: list[np.ndarray] = find_mesas(heights_world, region, heights)
    mesa_mask: np.ndarray = np.logical_or.reduce(mesas) if mesas else np.zeros(region.shape, dtype=bool)
    mesa_hectares: list[float] = [float(mesa.sum()) * shaping.CELL ** 2 / SQUARE_WORLD_PER_HECTARE
                                  for mesa in mesas]
    mesa_rises_world: list[float] = [float(np.median(heights_world[mesa])) - heights[-1] for mesa in mesas]
    variation: EdgeVariation = measure_edge_variation(heights_world, region, heights)
    residual_world: np.ndarray
    surface: np.ndarray
    residual_world, surface = measure_level_surface(heights_world, region, heights, mesa_mask)
    return TierProfile(
        len(levels), heights[0], tuple(float(gap) for gap in np.diff(heights)),
        measure_level_area_shares(heights_world, region, heights, mesa_mask),
        measure_edge_falloff_world(heights_world, region, heights), len(mesas),
        (min(mesa_hectares), max(mesa_hectares)) if mesas else NO_MESA_AREA_HECTARES,
        float(np.median(mesa_rises_world)) if mesas else 0.0,
        variation.run_log_sd, variation.height_log_sd, variation.run_correlation_world, variation.ramps_per_km,
        float(residual_world[surface].std()) if surface.any() else 0.0)


def measure_sunk_basin(heights_world: np.ndarray, region: np.ndarray, table_world: float | None,
                       level_heights_world: Sequence[float]) -> SunkBasin | None:
    """The map's sunk basin under its water table; None for a dry map or water that is no sunk level along the edge
    (see SUNK_BASIN_MIN_DEPTH_SPACINGS)."""
    if table_world is None:
        return None
    wet: np.ndarray = heights_world < table_world
    if not wet.any():
        return None
    lowest_spacing_world: float = level_heights_world[1] - level_heights_world[0]
    floor_world: float = float(np.median(heights_world[wet]))
    floor_depth_spacings: float = (level_heights_world[0] - floor_world) / lowest_spacing_world
    grid_edge: np.ndarray = np.zeros(wet.shape, dtype=bool)
    grid_edge[[0, -1], :] = True
    grid_edge[:, [0, -1]] = True
    edge_distance_world: float = float(np.median(relief_raster.measure_distance_cells(grid_edge)[wet])) * shaping.CELL
    is_sunk_level: bool = floor_depth_spacings > SUNK_BASIN_MIN_DEPTH_SPACINGS
    is_along_edge: bool = edge_distance_world < SUNK_BASIN_MAX_EDGE_DISTANCE_WORLD
    if not (is_sunk_level and is_along_edge):
        return None
    return SunkBasin(float(wet.mean()), floor_depth_spacings, float(np.median(table_world - heights_world[wet])),
                     float(np.count_nonzero(wet & region)) / float(np.count_nonzero(wet)))


def pool_tier_profiles(profiles: Sequence[TierProfile]) -> TierProfile:
    """One profile for a family: the most common tier count (ties to the fewer levels), and per field the median
    over the maps with that count; mesa fields over the maps with mesas, the count over all."""
    assert profiles, "pooling needs at least one tier profile"
    count_votes: Counter[int] = Counter(profile.tier_count for profile in profiles)
    tier_count: int = max(sorted(count_votes), key=lambda count: count_votes[count])
    same_count: list[TierProfile] = [profile for profile in profiles if profile.tier_count == tier_count]
    with_mesas: list[TierProfile] = [profile for profile in profiles if profile.mesa_count]
    spacing_world: np.ndarray = np.median([profile.tier_spacing_world for profile in same_count], axis=0)
    shares: np.ndarray = np.median([profile.level_area_shares for profile in same_count], axis=0)
    mesa_count: int = round(float(np.median([profile.mesa_count for profile in profiles])))
    mesa_area_hectares: tuple[float, float] = NO_MESA_AREA_HECTARES
    mesa_rise_world: float = 0.0
    if mesa_count and with_mesas:
        mesa_area_hectares = (float(np.median([profile.mesa_area_hectares[0] for profile in with_mesas])),
                              float(np.median([profile.mesa_area_hectares[1] for profile in with_mesas])))
        mesa_rise_world = float(np.median([profile.mesa_rise_world for profile in with_mesas]))
    def median_of(name: str) -> float:
        return float(np.median([getattr(profile, name) for profile in same_count]))

    return TierProfile(
        tier_count, median_of("base_level_world"), tuple(float(gap) for gap in spacing_world),
        tuple(float(share) for share in shares / shares.sum()), median_of("edge_falloff_world"),
        mesa_count if with_mesas else 0, mesa_area_hectares, mesa_rise_world, median_of("edge_run_log_sd"),
        median_of("edge_height_log_sd"), median_of("edge_run_correlation_world"), median_of("ramps_per_edge_km"),
        median_of("surface_rms_world"))


# Without any measured map: pool_tier_profiles over the 13 shipped tier-class land skirmish maps (2026-11-11), rounded.
DEFAULT_TIER_PROFILE = TierProfile(tier_count=2, base_level_world=25.0, tier_spacing_world=(90.0,),
                                   level_area_shares=(0.5, 0.5), edge_falloff_world=51.0, mesa_count=0,
                                   mesa_area_hectares=NO_MESA_AREA_HECTARES, mesa_rise_world=0.0,
                                   edge_run_log_sd=0.3, edge_height_log_sd=0.54, edge_run_correlation_world=140.0,
                                   ramps_per_edge_km=0.13, surface_rms_world=20.0)

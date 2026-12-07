"""Forest ground: the learned ForestProfile of a land map (gentle off-trail ground closed to vehicles under trees) and
the mask builder that lays it on a session. Pure numpy on planes the caller reads; it does not place objects, read a
document or write planes (census measures shipped maps with it, tools_forest writes the mask).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from tededit import shaping
from . import relief_raster, route_profile

# The kernel's InfantryOnly passability code (ted_movement_evidence): blocked for ground-vehicle and hover, crossed
# by ground-infantry. Shipped forest is mostly Steep, which stops infantry too; the rule is that infantry
# walk the woods, so this is the code forest ground takes. slope_rule.reset_region keeps it under height writes.
INFANTRY_ONLY_CODE = 0x80
# Shipped closed gentle ground lies within this of a tree or undergrowth prop (Endor 80 percent, Yavin 77).
FOREST_CANOPY_REACH_WORLD = 80.0
# One hectare: smaller closed pieces are not woods.
FOREST_MIN_PATCH_CELLS = 25
# Planets whose forest share of playable is under this close no forest ground.
FOREST_MIN_SHARE_RATIO = 0.03
# Gentle ground is the slope rule's Clear with no rule-Steep vertex within this many steps: closure beside a slope
# is the slope's, not the woods'.
GENTLE_STEEP_CLEARANCE_STEPS = 2
# A trail web bands its forest when shipped ground this far from the web is mostly closed (Endor 0.75, Yavin 0.82,
# Felucia 0.54; Honoghr's web 0.30 and Dantooine's 0.12 close relief or crates, not woods).
TRAIL_BAND_DISTANCE_WORLD: tuple[float, float] = (140.0, 300.0)
TRAIL_BAND_MIN_CLOSED_SHARE_RATIO = 0.5
SHOULDER_PERCENTILES: tuple[float, float, float] = (10.0, 50.0, 90.0)
WIDTH_PERCENTILE = 90.0
# A patch's width at a cell on its middle line is twice the distance to its edge.
WIDTH_PER_HALF_WIDTH_RATIO = 2.0
CELL_HECTARES: float = shaping.CELL ** 2 / route_profile.HECTARE_SQUARE_WORLD
CELL_SQUARE_KILOMETRES: float = shaping.CELL ** 2 / route_profile.SQUARE_KILOMETRE_SQUARE_WORLD
# The road shoulder kept open wanders along the roads between the learned p10 and p90 on noise this long; the
# nearest forest cell to a trail is wherever the shoulder is narrowest nearby, so shorter noise measures narrower.
SHOULDER_VARIATION_SCALE_WORLD = 800.0
# Rank knots of the shoulder field: the lowest tenth takes p10, the middle p50, the highest tenth p90.
SHOULDER_RANK_KNOTS: tuple[float, ...] = (0.0, 0.1, 0.5, 0.9, 1.0)
# Grove noise is this many times the side of the learned median patch, so groves come out about that size.
GROVE_NOISE_SCALE_PER_PATCH_SIDE_RATIO = 2.0
# Forest backs each base on its far half, within this angle either side of its back bearing: shipped approach
# rings are at most 63 percent open (playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO), and a 60-degree arc closes a
# third of the ring at best, less where a road crosses it (router bases stayed 0.77-0.84 open).
BACK_ARC_HALF_ANGLE_DEGREES = 90.0
# A lane opened through forest to a cut-off clearing: two cells each side of its centre, 100 world wide, over the
# 60 a vehicle column needs (playability.APPROACH_MIN_WIDTH_WORLD).
APPROACH_LANE_HALF_WIDTH_CELLS = 2
FOREST_MODE_BAND = "band"
FOREST_MODE_GROVE = "grove"
FOREST_MODE_NONE = "none"


@dataclass(frozen=True)
class ForestProfile:
    """A land map's forest ground: gentle, dry, named-slot playable ground that vehicles cannot cross, within
    FOREST_CANOPY_REACH_WORLD of vegetation."""
    forest_share: float                  # of the playable area
    infantry_share_of_forest: float
    # Trail edge to the nearest forest cell along the trail centre line; 0 without a trail network.
    shoulder_p10_world: float
    shoulder_p50_world: float
    shoulder_p90_world: float
    patch_area_p50_hectares: float       # over patches of FOREST_MIN_PATCH_CELLS or more
    patches_per_km2: float               # of the playable area
    closed_width_p90_world: float
    trees_per_forest_hectare: float
    has_trail_bands: bool                # forest lies in bands round a trail network, not in groves


NO_FOREST_PROFILE = ForestProfile(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)


@dataclass(frozen=True)
class ForestPlanes:
    """One map's planes the forest profile reads, all [row, col] of the passability plane's shape."""
    passability: np.ndarray
    rule_steep: np.ndarray               # the slope rule's Steep on a fresh plane, whatever code the map holds
    playable: np.ndarray
    wet: np.ndarray
    unnamed_slot: np.ndarray             # void texture slots (sinkholes, sky under platforms): never forest
    vegetation_cells: np.ndarray         # cells holding a tree or undergrowth prop
    tree_counts: np.ndarray              # trees per cell
    trail_web: np.ndarray                # the trail network; empty without one
    trail_centre: np.ndarray             # the web's pruned thin centre line
    vehicle_crossable: np.ndarray
    infantry_crossable: np.ndarray


def find_gentle_ground(rule_steep: np.ndarray, playable: np.ndarray, wet: np.ndarray) -> np.ndarray:
    """Dry playable cells with no rule-Steep vertex within GENTLE_STEEP_CLEARANCE_STEPS."""
    return ~relief_raster.grow_mask(rule_steep, GENTLE_STEEP_CLEARANCE_STEPS) & playable & ~wet


def measure_distance_world(targets: np.ndarray) -> np.ndarray:
    return relief_raster.measure_distance_cells(targets) * shaping.CELL


def measure_shoulders_world(trail_web: np.ndarray, trail_centre: np.ndarray,
                            forest: np.ndarray) -> tuple[float, float, float]:
    """SHOULDER_PERCENTILES of the distance from the trail edge to the nearest forest cell, read on the trail centre
    line; zeros without one. Forest cells only, on shipped maps and sessions alike: relief Steep beside a trail is
    the relief layer's, and counting it measured a session's drawn p50 of 95 as 55 (Endor seed 0)."""
    if not trail_centre.any() or not forest.any():
        return 0.0, 0.0, 0.0
    to_closed_world: np.ndarray = measure_distance_world(forest)
    half_width_world: np.ndarray = measure_distance_world(~trail_web)
    shoulder_world: np.ndarray = to_closed_world[trail_centre] - half_width_world[trail_centre]
    p10, p50, p90 = (float(value) for value in np.percentile(shoulder_world, SHOULDER_PERCENTILES))
    return p10, p50, p90


def measure_band_closed_share(trail_web: np.ndarray, gentle: np.ndarray, closed: np.ndarray) -> float:
    """Share of gentle ground TRAIL_BAND_DISTANCE_WORLD from the web that is closed; 0 without a web."""
    if not trail_web.any():
        return 0.0
    to_web_world: np.ndarray = measure_distance_world(trail_web)
    near_world, far_world = TRAIL_BAND_DISTANCE_WORLD
    band: np.ndarray = gentle & (to_web_world > near_world) & (to_web_world <= far_world)
    return float(closed[band].mean()) if band.any() else 0.0


def measure_patches(forest: np.ndarray, playable_cells: int) -> tuple[float, float, float]:
    """(patch_area_p50_hectares, patches_per_km2, closed_width_p90_world) of forest's pieces of
    FOREST_MIN_PATCH_CELLS or more; zeros without one."""
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(forest)
    sizes_cells: np.ndarray = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    patch_sizes_cells: np.ndarray = sizes_cells[sizes_cells >= FOREST_MIN_PATCH_CELLS]
    if not patch_sizes_cells.size:
        return 0.0, 0.0, 0.0
    area_p50_hectares: float = float(np.median(patch_sizes_cells)) * CELL_HECTARES
    per_km2: float = patch_sizes_cells.size / (playable_cells * CELL_SQUARE_KILOMETRES)
    inner_world: np.ndarray = measure_distance_world(~forest)
    middle_line: np.ndarray = forest & relief_raster.find_local_maxima(inner_world)
    width_p90_world: float = float(np.percentile(WIDTH_PER_HALF_WIDTH_RATIO * inner_world[middle_line],
                                                 WIDTH_PERCENTILE))
    return area_p50_hectares, per_km2, width_p90_world


def find_closed_gentle_ground(planes: ForestPlanes) -> tuple[np.ndarray, np.ndarray]:
    """(gentle ground, its cells vehicles cannot cross outside void slots)."""
    gentle: np.ndarray = find_gentle_ground(planes.rule_steep, planes.playable, planes.wet)
    return gentle, gentle & ~planes.vehicle_crossable & ~planes.unnamed_slot


def find_forest_cells(planes: ForestPlanes) -> np.ndarray:
    """Closed gentle ground within FOREST_CANOPY_REACH_WORLD of vegetation."""
    _, closed = find_closed_gentle_ground(planes)
    return closed & (measure_distance_world(planes.vegetation_cells) <= FOREST_CANOPY_REACH_WORLD)


def measure_forest_profile(planes: ForestPlanes) -> ForestProfile:
    """The ForestProfile of one map's planes."""
    assert planes.passability.shape == planes.playable.shape, "every plane must share the passability plane's shape"
    forest: np.ndarray = find_forest_cells(planes)
    playable_cells: int = int(np.count_nonzero(planes.playable))
    forest_cells: int = int(np.count_nonzero(forest))
    if not forest_cells:
        return NO_FOREST_PROFILE
    shoulder_p10, shoulder_p50, shoulder_p90 = measure_shoulders_world(planes.trail_web, planes.trail_centre, forest)
    area_p50_hectares, per_km2, width_p90_world = measure_patches(forest, playable_cells)
    gentle, closed = find_closed_gentle_ground(planes)
    band_closed_share: float = measure_band_closed_share(planes.trail_web, gentle, closed)
    has_trail_bands: bool = shoulder_p50 > 0 and band_closed_share >= TRAIL_BAND_MIN_CLOSED_SHARE_RATIO
    return ForestProfile(
        forest_share=forest_cells / playable_cells,
        infantry_share_of_forest=float(np.count_nonzero(forest & planes.infantry_crossable)) / forest_cells,
        shoulder_p10_world=shoulder_p10, shoulder_p50_world=shoulder_p50, shoulder_p90_world=shoulder_p90,
        patch_area_p50_hectares=area_p50_hectares, patches_per_km2=per_km2, closed_width_p90_world=width_p90_world,
        trees_per_forest_hectare=float(planes.tree_counts[forest].sum()) / (forest_cells * CELL_HECTARES),
        has_trail_bands=has_trail_bands)


@dataclass(frozen=True)
class KeepOpenDisc:
    """Ground round a place that forest never closes: a base yard, a drop ring, a marker or a trail end."""
    name: str
    position_world: tuple[float, float]
    radius_world: float


@dataclass(frozen=True)
class BackedBase:
    position_world: tuple[float, float]
    back_bearing_radians: float          # away from the enemy, as base_backing seats massifs


@dataclass(frozen=True)
class ApproachLanes:
    forest: np.ndarray                   # the forest with every lane cut out of it
    opened: tuple[str, ...]              # clearings a lane was opened to
    unreachable: tuple[str, ...]         # clearings no way through forest reaches


def choose_forest_mode(profile: ForestProfile) -> str:
    """FOREST_MODE_NONE under FOREST_MIN_SHARE_RATIO, else bands round a trail web or groves."""
    if profile.forest_share < FOREST_MIN_SHARE_RATIO:
        return FOREST_MODE_NONE
    return FOREST_MODE_BAND if profile.has_trail_bands else FOREST_MODE_GROVE


def measure_grid_distances_world(shape: tuple[int, int], position_world: tuple[float, float]) -> np.ndarray:
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(shape) * shaping.CELL
    return np.hypot(cols_world - position_world[0], rows_world - position_world[1])


def build_shoulder_field(trail_web: np.ndarray, profile: ForestProfile, generator: np.random.Generator) -> np.ndarray:
    """Per cell, the shoulder kept open beside a road: one-octave noise rank-mapped so that along the roads (the
    trail_web cells; the whole grid without a web) its p10, p50 and p90 are the learned ones, at least one cell."""
    noise: np.ndarray = relief_raster.fbm(trail_web.shape, SHOULDER_VARIATION_SCALE_WORLD, 1, generator)
    # The field is read beside the roads only, so its ranks are taken there; elsewhere it keeps the same mapping.
    along_roads: np.ndarray = np.sort(noise[trail_web] if trail_web.any() else noise.ravel())
    rank: np.ndarray = np.searchsorted(along_roads, noise) / along_roads.size
    learned_world: tuple[float, ...] = (profile.shoulder_p10_world, profile.shoulder_p10_world,
                                        profile.shoulder_p50_world, profile.shoulder_p90_world,
                                        profile.shoulder_p90_world)
    return np.maximum(np.interp(rank, SHOULDER_RANK_KNOTS, learned_world), shaping.CELL)


def build_keep_open(trail_web: np.ndarray, shoulder_world: np.ndarray, discs: list[KeepOpenDisc]) -> np.ndarray:
    """The roads grown by their shoulder, and every disc."""
    keep: np.ndarray = trail_web.copy()
    if trail_web.any():
        keep |= measure_distance_world(trail_web) <= shoulder_world
    for disc in discs:
        keep |= measure_grid_distances_world(trail_web.shape, disc.position_world) <= disc.radius_world
    return keep


def build_ring_sector(shape: tuple[int, int], centre_world: tuple[float, float], bearing_radians: float,
                      half_angle_radians: float, radii_world: tuple[float, float]) -> np.ndarray:
    """The cells round centre_world within half_angle_radians of bearing_radians (atan2 of world y, x, as
    playability's approach ring samples run) and beyond radii_world[0] out to radii_world[1]."""
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(shape) * shaping.CELL
    distance_world: np.ndarray = measure_grid_distances_world(shape, centre_world)
    bearing: np.ndarray = np.arctan2(rows_world - centre_world[1], cols_world - centre_world[0])
    # Wrapped to (-pi, pi], so a cell either side of the bearing compares by the size of its angle.
    off_bearing: np.ndarray = np.angle(np.exp(1j * (bearing - bearing_radians)))
    is_in_ring: np.ndarray = (distance_world > radii_world[0]) & (distance_world <= radii_world[1])
    return is_in_ring & (np.abs(off_bearing) <= half_angle_radians)


def build_back_arcs(shape: tuple[int, int], bases: list[BackedBase], inner_radius_world: float,
                    depth_world: float) -> np.ndarray:
    """Behind each base, the ring sector within BACK_ARC_HALF_ANGLE_DEGREES of its back bearing from
    inner_radius_world out by depth_world."""
    arcs: np.ndarray = np.zeros(shape, dtype=bool)
    for base in bases:
        arcs |= build_ring_sector(shape, base.position_world, base.back_bearing_radians,
                                  np.radians(BACK_ARC_HALF_ANGLE_DEGREES),
                                  (inner_radius_world, inner_radius_world + depth_world))
    return arcs


def build_separator_wedge(shape: tuple[int, int], base_world: tuple[float, float], bearing_radians: float,
                          width_world: float, ring_radius_world: float,
                          radii_world: tuple[float, float]) -> np.ndarray:
    """A woods arc that splits a base's approach: the sector centred on bearing_radians that spans width_world
    along the approach ring at ring_radius_world, from radii_world[0] out to radii_world[1]."""
    half_angle_radians: float = width_world / 2 / ring_radius_world
    return build_ring_sector(shape, base_world, bearing_radians, half_angle_radians, radii_world)


def trim_last_ranked(forest: np.ndarray, rank: np.ndarray, target_cells: int, protected: np.ndarray) -> np.ndarray:
    """forest cut back to target_cells by dropping its last-ranked cells outside protected (cells that are not
    candidates rank last, see rank_forest_candidates), then its unprotected pieces under FOREST_MIN_PATCH_CELLS: what
    the separator wedges added beyond the learned share comes off the far woods, so the share holds."""
    excess_cells: int = int(np.count_nonzero(forest)) - target_cells
    if excess_cells <= 0:
        return forest
    trimmable_cells: np.ndarray = np.flatnonzero(forest & ~protected)
    last_ranked: np.ndarray = trimmable_cells[np.argsort(rank.ravel()[trimmable_cells])[-excess_cells:]]
    trimmed: np.ndarray = forest.copy()
    trimmed.reshape(-1)[last_ranked] = False
    return relief_raster.drop_small_components(trimmed, FOREST_MIN_PATCH_CELLS) | (forest & protected)


def build_choke_flanks(shape: tuple[int, int], choke_positions_world: np.ndarray, reach_world: float) -> np.ndarray:
    """Cells within reach_world of a lane choke (an (n, 2) array of world x, y); the road and shoulder through it are
    kept open by the caller, so what closes here flanks the choke."""
    flanks: np.ndarray = np.zeros(shape, dtype=bool)
    for x_world, y_world in choke_positions_world:
        flanks |= measure_grid_distances_world(shape, (float(x_world), float(y_world))) <= reach_world
    return flanks


def build_band_fill_order(trail_web: np.ndarray, shoulder_world: np.ndarray) -> np.ndarray:
    """Band mode closes outward from the road shoulder: a cell's distance from the web beyond the shoulder drawn there."""
    return measure_distance_world(trail_web) - shoulder_world


def build_grove_fill_order(shape: tuple[int, int], profile: ForestProfile,
                           generator: np.random.Generator) -> np.ndarray:
    """Grove mode closes the lowest cells of one-octave noise twice the side of the learned median patch, so groves
    come out about that size."""
    patch_side_world: float = float(np.sqrt(profile.patch_area_p50_hectares * route_profile.HECTARE_SQUARE_WORLD))
    return relief_raster.fbm(shape, GROVE_NOISE_SCALE_PER_PATCH_SIDE_RATIO * patch_side_world, 1, generator)


def rank_forest_candidates(candidates: np.ndarray, purpose_masks: list[np.ndarray],
                           fill_order: np.ndarray) -> np.ndarray:
    """Per cell, its place in the order forest closes the candidates: every candidate of the first purpose mask
    before any of the next, the other candidates last, and lowest fill_order first within each. Cells that are not
    candidates rank past every candidate."""
    tier: np.ndarray = np.full(candidates.shape, len(purpose_masks), dtype=np.int64)
    for index in reversed(range(len(purpose_masks))):
        tier[purpose_masks[index]] = index
    cells: np.ndarray = np.flatnonzero(candidates)
    ordered_cells: np.ndarray = cells[np.lexsort((fill_order.ravel()[cells], tier.ravel()[cells]))]
    rank: np.ndarray = np.full(candidates.size, candidates.size, dtype=np.int64)
    rank[ordered_cells] = np.arange(ordered_cells.size)
    return rank.reshape(candidates.shape)


def close_ranked_cells(rank: np.ndarray, target_cells: int) -> np.ndarray:
    """The target_cells first-ranked cells (fewer when fewer are candidates), pieces under FOREST_MIN_PATCH_CELLS
    dropped: forest stops at the learned amount however much ground is eligible."""
    return relief_raster.drop_small_components(rank < target_cells, FOREST_MIN_PATCH_CELLS)


def keep_buildable_spread(forest: np.ndarray, rank: np.ndarray, buildable: np.ndarray,
                          base_reaches: list[np.ndarray]) -> np.ndarray:
    """forest trimmed so no base reach (the ground a team builds on) keeps less buildable ground, against the reach
    that keeps most, than before forest: a reach under (1 - the spread before) of the most loses its last-ranked
    forest until it is back at that floor, so the teams' buildable spread ratio cannot grow. Forest taken unevenly
    moved it from 0.18 to 0.47 (Endor seed 1); trimming every reach to the least loss also stripped the other
    bases' backing."""
    if len(base_reaches) < 2:
        return forest
    counts_before: list[int] = [int(np.count_nonzero(buildable & reach)) for reach in base_reaches]
    most_before: int = max(counts_before)
    if most_before == 0:
        return forest
    spread_before_ratio: float = (most_before - min(counts_before)) / most_before
    counts_left: list[int] = [int(np.count_nonzero(buildable & reach & ~forest)) for reach in base_reaches]
    floor_cells: int = math.ceil((1 - spread_before_ratio) * max(counts_left))
    trimmed: np.ndarray = forest.copy()
    flat_trimmed: np.ndarray = trimmed.reshape(-1)
    for reach, count_left in zip(base_reaches, counts_left):
        missing_cells: int = floor_cells - count_left
        if missing_cells <= 0:
            continue
        lost_cells: np.ndarray = np.flatnonzero(trimmed & buildable & reach)
        last_ranked: np.ndarray = lost_cells[np.argsort(rank.ravel()[lost_cells])[-missing_cells:]]
        flat_trimmed[last_ranked] = False
    return relief_raster.drop_small_components(trimmed, FOREST_MIN_PATCH_CELLS)


def refill_beyond_reaches(forest: np.ndarray, rank: np.ndarray, target_cells: int,
                          base_reaches: list[np.ndarray]) -> np.ndarray:
    """forest topped back up to target_cells with the next-ranked candidates outside every base reach: what
    keep_buildable_spread trimmed near the bases closes elsewhere, so the woods still come to the learned amount."""
    missing_cells: int = target_cells - int(np.count_nonzero(forest))
    if missing_cells <= 0:
        return forest
    near_a_base: np.ndarray = np.logical_or.reduce(base_reaches) if base_reaches else np.zeros_like(forest)
    # rank_forest_candidates ranks every non-candidate at the grid size, past every candidate.
    is_free_candidate: np.ndarray = (rank < rank.size) & ~forest & ~near_a_base
    free_cells: np.ndarray = np.flatnonzero(is_free_candidate)
    next_cells: np.ndarray = free_cells[np.argsort(rank.ravel()[free_cells])[:missing_cells]]
    refilled: np.ndarray = forest.copy()
    refilled.reshape(-1)[next_cells] = True
    return relief_raster.drop_small_components(refilled, FOREST_MIN_PATCH_CELLS)


def trace_shortest_way(sources: np.ndarray, targets: np.ndarray, allowed: np.ndarray) -> np.ndarray | None:
    """The cells of a shortest eight-neighbour way from any source cell to any target cell through allowed cells
    (sources and targets count as allowed); None when there is none."""
    passable: np.ndarray = allowed | sources | targets
    previous: dict[tuple[int, int], tuple[int, int] | None] = {}
    frontier: deque[tuple[int, int]] = deque()
    for row, col in zip(*np.nonzero(sources)):
        previous[(int(row), int(col))] = None
        frontier.append((int(row), int(col)))
    reached: tuple[int, int] | None = None
    while frontier:
        cell: tuple[int, int] = frontier.popleft()
        if targets[cell]:
            reached = cell
            break
        for row_step, col_step in route_profile.RING_STEPS:
            neighbour: tuple[int, int] = (cell[0] + row_step, cell[1] + col_step)
            is_on_grid: bool = 0 <= neighbour[0] < passable.shape[0] and 0 <= neighbour[1] < passable.shape[1]
            is_unvisited_passable: bool = is_on_grid and neighbour not in previous and bool(passable[neighbour])
            if is_unvisited_passable:
                previous[neighbour] = cell
                frontier.append(neighbour)
    if reached is None:
        return None
    way: np.ndarray = np.zeros_like(sources)
    step: tuple[int, int] | None = reached
    while step is not None:
        way[step] = True
        step = previous[step]
    return way


def find_home_region(vehicle_ground: np.ndarray, home_cell: tuple[int, int]) -> np.ndarray:
    labels: np.ndarray
    labels, _ = relief_raster.label_components(vehicle_ground)
    return labels == labels[home_cell]


def open_approach_lanes(forest: np.ndarray, vehicle_ground: np.ndarray, home_cell: tuple[int, int],
                        clearings: list[tuple[str, np.ndarray]]) -> ApproachLanes:
    """For each named clearing (a mask) whose vehicle ground forest cuts off from the home region (the vehicle
    ground holding home_cell), open the shortest way through forest to it, APPROACH_LANE_HALF_WIDTH_CELLS each side;
    a clearing with no vehicle ground or no way is unreachable.
    vehicle_ground is the ground vehicles cross once forest is written, so it holds no forest cell."""
    assert not (forest & vehicle_ground).any(), "vehicle ground must exclude the forest"
    assert vehicle_ground[home_cell], "the home cell must stand on vehicle ground"
    open_forest: np.ndarray = forest.copy()
    ground: np.ndarray = vehicle_ground.copy()
    home: np.ndarray = find_home_region(ground, home_cell)
    opened: list[str] = []
    unreachable: list[str] = []
    for name, clearing in clearings:
        open_clearing: np.ndarray = clearing & ground
        if (open_clearing & home).any():
            continue
        laned_forest: np.ndarray | None = (open_lane(open_forest, ground, open_clearing, home)
                                           if open_clearing.any() else None)
        if laned_forest is None:
            unreachable.append(name)
            continue
        ground |= open_forest & ~laned_forest
        open_forest = laned_forest
        home = find_home_region(ground, home_cell)
        opened.append(name)
    return ApproachLanes(open_forest, tuple(opened), tuple(unreachable))


def open_lane(forest: np.ndarray, vehicle_ground: np.ndarray, sources: np.ndarray,
              targets: np.ndarray) -> np.ndarray | None:
    """forest with the shortest way from sources to targets cut out of it, APPROACH_LANE_HALF_WIDTH_CELLS each side;
    None when no way through forest and vehicle ground reaches. The way may cross vehicle ground; only its forest
    cells open."""
    way: np.ndarray | None = trace_shortest_way(sources, targets, forest | vehicle_ground)
    if way is None:
        return None
    return forest & ~relief_raster.grow_mask(way, APPROACH_LANE_HALF_WIDTH_CELLS)

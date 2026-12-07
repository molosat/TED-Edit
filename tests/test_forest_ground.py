"""Forest ground (forest_ground.py), pure: the learned ForestProfile read on hand-built planes, where every share is
known by construction. No game or document is needed."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from tededit import shaping
from tededit.agent.authoring import forest_ground
from tededit.agent.authoring.forest_ground import ForestPlanes, ForestProfile

SIDE_CELLS = 101
PLAYABLE_INSET_CELLS = 5
# A straight road along the middle row, painted five cells wide; its centre line is the middle row.
ROAD_CENTRE_ROW = 50
ROAD_HALF_WIDTH_CELLS = 2
# Ground is closed from this far beyond the road's edge outward on both sides.
SHOULDER_WORLD = 100.0
# Of the closed ground, the rows nearest the top playable edge up to this row are Steep (infantry cannot cross);
# the rest is InfantryOnly.
STEEP_LAST_ROW = 23


def build_road_planes() -> ForestPlanes:
    """The road, closed ground SHOULDER_WORLD beyond its edge, vegetation over all of it."""
    shape: tuple[int, int] = (SIDE_CELLS, SIDE_CELLS)
    playable: np.ndarray = np.zeros(shape, dtype=bool)
    playable[PLAYABLE_INSET_CELLS:-PLAYABLE_INSET_CELLS, PLAYABLE_INSET_CELLS:-PLAYABLE_INSET_CELLS] = True
    rows: np.ndarray = np.indices(shape)[0]
    web: np.ndarray = np.abs(rows - ROAD_CENTRE_ROW) <= ROAD_HALF_WIDTH_CELLS
    centre: np.ndarray = rows == ROAD_CENTRE_ROW
    # The road's edge is the first unpainted row; closed ground starts SHOULDER_WORLD beyond it.
    first_closed_offset_cells: int = ROAD_HALF_WIDTH_CELLS + 1 + round(SHOULDER_WORLD / shaping.CELL)
    closed: np.ndarray = np.abs(rows - ROAD_CENTRE_ROW) >= first_closed_offset_cells
    steep: np.ndarray = closed & (rows <= STEEP_LAST_ROW)
    passability: np.ndarray = np.where(closed, forest_ground.INFANTRY_ONLY_CODE, 1).astype(np.uint16)
    passability[steep] = 2
    nowhere: np.ndarray = np.zeros(shape, dtype=bool)
    return ForestPlanes(passability=passability, rule_steep=nowhere, playable=playable, wet=nowhere,
                        unnamed_slot=nowhere, vegetation_cells=closed, tree_counts=closed.astype(np.int32),
                        trail_web=web, trail_centre=centre, vehicle_crossable=~closed,
                        infantry_crossable=~steep)


def test_shoulder_reads_from_the_road_edge() -> None:
    profile: ForestProfile = forest_ground.measure_forest_profile(build_road_planes())
    assert profile.shoulder_p50_world == pytest.approx(SHOULDER_WORLD, abs=shaping.CELL)
    assert profile.shoulder_p10_world == pytest.approx(SHOULDER_WORLD, abs=shaping.CELL)
    assert profile.has_trail_bands


def test_forest_and_infantry_shares_are_exact() -> None:
    planes: ForestPlanes = build_road_planes()
    profile: ForestProfile = forest_ground.measure_forest_profile(planes)
    forest: np.ndarray = (planes.passability != 1) & planes.playable
    assert profile.forest_share == pytest.approx(forest.sum() / planes.playable.sum())
    infantry_forest: np.ndarray = forest & (planes.passability == forest_ground.INFANTRY_ONLY_CODE)
    assert profile.infantry_share_of_forest == pytest.approx(infantry_forest.sum() / forest.sum())
    assert profile.trees_per_forest_hectare == pytest.approx(1.0 / forest_ground.CELL_HECTARES)


def test_no_trail_web_gives_zero_shoulders_and_groves() -> None:
    planes: ForestPlanes = build_road_planes()
    nowhere: np.ndarray = np.zeros_like(planes.playable)
    profile: ForestProfile = forest_ground.measure_forest_profile(replace(planes, trail_web=nowhere,
                                                                          trail_centre=nowhere))
    assert (profile.shoulder_p10_world, profile.shoulder_p50_world, profile.shoulder_p90_world) == (0.0, 0.0, 0.0)
    assert not profile.has_trail_bands
    assert profile.forest_share > 0


def test_closed_ground_without_vegetation_is_no_forest() -> None:
    planes: ForestPlanes = build_road_planes()
    bare: ForestPlanes = replace(planes, vegetation_cells=np.zeros_like(planes.playable))
    assert forest_ground.measure_forest_profile(bare) == forest_ground.NO_FOREST_PROFILE


# A flat square map for the mask builder: a road along the middle row, a marker disc and a base off the road.
MASK_SIDE_CELLS = 121
MARKER_DISC = forest_ground.KeepOpenDisc("Marker", (600.0, 600.0), 90.0)
BASE_POSITION_WORLD: tuple[float, float] = (1800.0, 1800.0)
BASE_YARD_WORLD = 400.0
# Back bearing pointing towards +x (east) from the base.
BASE_BACK_BEARING_RADIANS = 0.0
SEEDS: tuple[int, int] = (3, 4)
GROVE_PROFILE: ForestProfile = ForestProfile(
    forest_share=0.1, infantry_share_of_forest=0.0, shoulder_p10_world=0.0, shoulder_p50_world=0.0,
    shoulder_p90_world=0.0, patch_area_p50_hectares=4.0, patches_per_km2=1.5, closed_width_p90_world=160.0,
    trees_per_forest_hectare=0.8, has_trail_bands=False)
BAND_PROFILE: ForestProfile = replace(GROVE_PROFILE, shoulder_p10_world=20.0, shoulder_p50_world=95.0,
                                      shoulder_p90_world=180.0, has_trail_bands=True)


def build_mask_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(eligible, playable, trail_web) of the flat map: all of it eligible inside the playable inset."""
    shape: tuple[int, int] = (MASK_SIDE_CELLS, MASK_SIDE_CELLS)
    playable: np.ndarray = np.zeros(shape, dtype=bool)
    playable[PLAYABLE_INSET_CELLS:-PLAYABLE_INSET_CELLS, PLAYABLE_INSET_CELLS:-PLAYABLE_INSET_CELLS] = True
    web: np.ndarray = np.zeros(shape, dtype=bool)
    web[MASK_SIDE_CELLS // 2 - ROAD_HALF_WIDTH_CELLS:MASK_SIDE_CELLS // 2 + ROAD_HALF_WIDTH_CELLS + 1,
        PLAYABLE_INSET_CELLS:-PLAYABLE_INSET_CELLS] = True
    return playable & ~web, playable, web


def measure_target_cells(profile: ForestProfile, playable: np.ndarray) -> int:
    return round(profile.forest_share * np.count_nonzero(playable))


def build_band_mask(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(forest, shoulder field, trail_web, candidates) in band mode."""
    eligible, playable, web = build_mask_inputs()
    generator: np.random.Generator = np.random.default_rng(seed)
    shoulder_world: np.ndarray = forest_ground.build_shoulder_field(web, BAND_PROFILE, generator)
    keep_open: np.ndarray = forest_ground.build_keep_open(web, shoulder_world, [MARKER_DISC])
    candidates: np.ndarray = eligible & ~keep_open
    rank: np.ndarray = forest_ground.rank_forest_candidates(
        candidates, [], forest_ground.build_band_fill_order(web, shoulder_world))
    forest: np.ndarray = forest_ground.close_ranked_cells(rank, measure_target_cells(BAND_PROFILE, playable))
    return forest, shoulder_world, web, candidates


def test_band_forest_keeps_off_the_shoulder_and_every_disc() -> None:
    forest, shoulder_world, web, _ = build_band_mask(SEEDS[0])
    assert forest.any()
    from_road_world: np.ndarray = forest_ground.measure_distance_world(web)
    assert not (forest & (from_road_world <= shoulder_world)).any()
    in_disc: np.ndarray = (forest_ground.measure_grid_distances_world(web.shape, MARKER_DISC.position_world)
                           <= MARKER_DISC.radius_world)
    assert not (forest & in_disc).any()


def test_band_forest_stops_at_the_learned_share_beside_the_road() -> None:
    forest, shoulder_world, web, candidates = build_band_mask(SEEDS[0])
    _, playable, _ = build_mask_inputs()
    assert forest.sum() <= measure_target_cells(BAND_PROFILE, playable) < candidates.sum()
    beyond_shoulder_world: np.ndarray = forest_ground.build_band_fill_order(web, shoulder_world)
    assert beyond_shoulder_world[forest].max() <= beyond_shoulder_world[candidates & ~forest].min()


def test_shoulder_field_takes_the_learned_percentiles_along_the_roads() -> None:
    _, shoulder_world, web, _ = build_band_mask(SEEDS[0])
    learned_world: list[float] = [BAND_PROFILE.shoulder_p10_world, BAND_PROFILE.shoulder_p50_world,
                                  BAND_PROFILE.shoulder_p90_world]
    assert np.percentile(shoulder_world[web], forest_ground.SHOULDER_PERCENTILES) == pytest.approx(
        learned_world, abs=shaping.CELL)


def test_pieces_under_a_hectare_are_dropped() -> None:
    eligible, _, web = build_mask_inputs()
    small_piece: np.ndarray = np.zeros_like(eligible)
    small_piece[20:24, 20:24] = True
    large_piece: np.ndarray = np.zeros_like(eligible)
    large_piece[80:90, 80:90] = True
    pieces: np.ndarray = small_piece | large_piece
    rank: np.ndarray = forest_ground.rank_forest_candidates(pieces, [], np.zeros(web.shape))
    forest: np.ndarray = forest_ground.close_ranked_cells(rank, int(pieces.sum()))
    assert not (forest & small_piece).any()
    assert (forest == large_piece).all()


def test_a_seed_gives_one_mask() -> None:
    first: np.ndarray = build_band_mask(SEEDS[0])[0]
    assert (first == build_band_mask(SEEDS[0])[0]).all()
    assert (first != build_band_mask(SEEDS[1])[0]).any()


def test_groves_back_each_base_first() -> None:
    eligible, playable, web = build_mask_inputs()
    base: forest_ground.BackedBase = forest_ground.BackedBase(BASE_POSITION_WORLD, BASE_BACK_BEARING_RADIANS)
    arcs: np.ndarray = forest_ground.build_back_arcs(web.shape, [base], BASE_YARD_WORLD,
                                                     GROVE_PROFILE.closed_width_p90_world)
    yard: forest_ground.KeepOpenDisc = forest_ground.KeepOpenDisc("Team_00", BASE_POSITION_WORLD, BASE_YARD_WORLD)
    keep_open: np.ndarray = forest_ground.build_keep_open(web, np.full(web.shape, shaping.CELL), [yard])
    candidates: np.ndarray = eligible & ~keep_open
    fill_order: np.ndarray = forest_ground.build_grove_fill_order(web.shape, GROVE_PROFILE,
                                                                  np.random.default_rng(SEEDS[0]))
    rank: np.ndarray = forest_ground.rank_forest_candidates(candidates, [arcs], fill_order)
    target_cells: int = measure_target_cells(GROVE_PROFILE, playable)
    forest: np.ndarray = forest_ground.close_ranked_cells(rank, target_cells)
    behind_cell: tuple[int, int] = (round(BASE_POSITION_WORLD[1] / shaping.CELL),
                                    round((BASE_POSITION_WORLD[0] + BASE_YARD_WORLD) / shaping.CELL) + 2)
    assert (arcs & candidates).sum() < target_cells
    assert forest[behind_cell]
    assert (forest & arcs).sum() == (arcs & candidates).sum()
    assert forest.sum() <= target_cells


# Two base reaches above the road, one in the west half (all forest) and one in the east half (none).
REACH_NEAR_SIDE_RATIO = 0.25
REACH_SIDE_RATIO = 0.15


def test_no_base_falls_further_behind_in_buildable_ground() -> None:
    eligible, playable, web = build_mask_inputs()
    side_world: float = MASK_SIDE_CELLS * shaping.CELL
    reach_world: float = REACH_SIDE_RATIO * side_world
    west: np.ndarray = forest_ground.measure_grid_distances_world(
        web.shape, (REACH_NEAR_SIDE_RATIO * side_world, REACH_NEAR_SIDE_RATIO * side_world)) <= reach_world
    east: np.ndarray = forest_ground.measure_grid_distances_world(
        web.shape, ((1 - REACH_NEAR_SIDE_RATIO) * side_world, REACH_NEAR_SIDE_RATIO * side_world)) <= reach_world
    columns: np.ndarray = np.indices(web.shape)[1]
    forest: np.ndarray = eligible & (columns < MASK_SIDE_CELLS // 2)
    rank: np.ndarray = forest_ground.rank_forest_candidates(eligible, [], columns.astype(float))
    buildable: np.ndarray = playable & ~web
    trimmed: np.ndarray = forest_ground.keep_buildable_spread(forest, rank, buildable, [west, east])
    lost_shares: list[float] = [(trimmed & buildable & reach).sum() / (buildable & reach).sum()
                                for reach in (west, east)]
    assert lost_shares[0] == pytest.approx(lost_shares[1], abs=1.0 / (buildable & west).sum())
    assert not (trimmed & ~forest).any()
    refilled: np.ndarray = forest_ground.refill_beyond_reaches(trimmed, rank, int(forest.sum()), [west, east])
    assert refilled.sum() == forest.sum()
    assert not (refilled & ~trimmed & (west | east)).any()


def test_a_cut_off_clearing_gets_a_lane() -> None:
    eligible, playable, web = build_mask_inputs()
    clearing: np.ndarray = (forest_ground.measure_grid_distances_world(web.shape, MARKER_DISC.position_world)
                            <= MARKER_DISC.radius_world)
    forest: np.ndarray = eligible & ~clearing
    home_cell: tuple[int, int] = tuple(int(index) for index in np.argwhere(web)[0])
    lanes: forest_ground.ApproachLanes = forest_ground.open_approach_lanes(
        forest, (web | clearing) & playable, home_cell, [(MARKER_DISC.name, clearing)])
    assert lanes.opened == (MARKER_DISC.name,) and not lanes.unreachable
    reached: np.ndarray = forest_ground.find_home_region(playable & ~lanes.forest, home_cell)
    assert (reached & clearing).any()
    assert not (lanes.forest & ~forest).any()


# A separator wedge round the base: this wide along playability's 600-unit approach ring, from the yard out to here.
WEDGE_WIDTH_WORLD = 300.0
APPROACH_RING_RADIUS_WORLD = 600.0
WEDGE_OUTER_RADIUS_WORLD = 760.0
WEDGE_BEARING_RADIANS: float = math.pi / 2
# The map's centre, so the wedge's whole reach lies on the grid.
WEDGE_BASE_WORLD: tuple[float, float] = (1200.0, 1200.0)


def build_wedge() -> np.ndarray:
    return forest_ground.build_separator_wedge(
        (MASK_SIDE_CELLS, MASK_SIDE_CELLS), WEDGE_BASE_WORLD, WEDGE_BEARING_RADIANS, WEDGE_WIDTH_WORLD,
        APPROACH_RING_RADIUS_WORLD, (BASE_YARD_WORLD, WEDGE_OUTER_RADIUS_WORLD))


def test_a_separator_wedge_spans_its_width_along_the_ring() -> None:
    wedge: np.ndarray = build_wedge()
    distance_world: np.ndarray = forest_ground.measure_grid_distances_world(wedge.shape, WEDGE_BASE_WORLD)
    assert distance_world[wedge].min() > BASE_YARD_WORLD
    assert distance_world[wedge].max() <= WEDGE_OUTER_RADIUS_WORLD
    on_ring: np.ndarray = wedge & (np.abs(distance_world - APPROACH_RING_RADIUS_WORLD) < shaping.CELL / 2)
    cols: np.ndarray = np.nonzero(on_ring)[1]
    spanned_world: float = float(cols.max() - cols.min()) * shaping.CELL
    assert spanned_world == pytest.approx(WEDGE_WIDTH_WORLD, abs=2 * shaping.CELL)
    # Bearing pi/2 points to +y (rows grow), so the wedge lies on the base's high-row side.
    assert (np.nonzero(wedge)[0] * shaping.CELL > WEDGE_BASE_WORLD[1]).all()


def test_trimming_holds_the_share_and_keeps_the_wedges() -> None:
    eligible, _, _ = build_mask_inputs()
    wedge: np.ndarray = build_wedge()
    # Columns rank the woods: the eastmost close last, so they are the far woods trimming takes first.
    columns: np.ndarray = np.indices(eligible.shape)[1]
    candidates: np.ndarray = eligible & ~wedge
    rank: np.ndarray = forest_ground.rank_forest_candidates(candidates, [], columns.astype(float))
    target_cells: int = int(np.count_nonzero(candidates)) // 2
    forest: np.ndarray = forest_ground.close_ranked_cells(rank, target_cells)
    trimmed: np.ndarray = forest_ground.trim_last_ranked(forest | wedge, rank, target_cells, wedge)
    assert (trimmed & wedge).sum() == wedge.sum()
    assert trimmed.sum() <= target_cells
    assert not (trimmed & ~(forest | wedge)).any()
    removed: np.ndarray = forest & ~trimmed
    assert removed.any() and rank[removed].min() > rank[trimmed & ~wedge].max()

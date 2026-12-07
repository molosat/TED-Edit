"""Synthetic woodland geometry and agent integration; no installed game or renderer required."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from editing_helpers import make_editable_map, retype_provider

from tededit import scatter, shaping, slope_rule
from tededit.agent.authoring import forest_ground, woodland
from tededit.agent import (
    AgentContext,
    AgentToolError,
    census,
    layer_profiles,
    playability,
    reference,
    run_tool,
    tools_forest,
    tools_woodland,
)
from tededit.agent.results import ToolResult
from tededit.agent.tools_paint import record_base_plate_area
from tededit.document import MapDocument
from tededit.sidecar import Sidecar

GRID_CELLS = 101
SEED = 73
SPACING_WORLD = 80.0
PROFILE: woodland.WoodlandProfile = woodland.WoodlandProfile(
    interior_spacing_world=SPACING_WORLD,
    glade_radius_world=100.0,
    glade_share_ratio=0.04,
)
FOREST: forest_ground.ForestProfile = forest_ground.ForestProfile(
    0.4, 1.0, 40.0, 60.0, 80.0, 3.0, 10.0, 300.0, 1.0, True
)
LEARNED: tools_woodland.LearnedWoodland = tools_woodland.LearnedWoodland(
    "synthetic", PROFILE, FOREST, (("PROP_C", 1),)
)
EMPTY_POINTS: np.ndarray = np.empty((0, 2))
PLATE_WORLD = ((200.0, 200.0), (500.0, 200.0), (500.0, 500.0), (200.0, 500.0))
CAPTURE_WORLD = (1400.0, 1400.0)
CAPTURE_RADIUS_WORLD = 150.0
ROAD_WORLD = [[1000.0, 100.0], [1000.0, 1900.0]]
ROAD_WIDTH_WORLD = 100.0
EDGE_DENSITY_MARGIN_RATIO = 1.5
ROCK_HEIGHT_RAW = 10000
MAP_SCALE_RATIO = 2
AREA_TOLERANCE_RATIO = 0.2
SPATIAL_DIMENSIONS = 2
REFERENCE_TREES_PER_WOODLAND_HECTARE = 0.5
OUTER_TREES_PER_HECTARE = 0.05
OUTER_FALLOFF_REACH_FACTOR = 3
APPROACH_COUNT = 2
APPROACH_OPEN_SHARE_RATIO = 0.5
MIRRORED_HALF_MIN_TREE_COUNT_RATIO = 0.8
EXISTING_GRID_AXIS_COUNT = 10
EXISTING_EAST_X_RANGE_WORLD = (1100.0, 1800.0)
EXISTING_Y_RANGE_WORLD = (200.0, 1800.0)
BALANCE_SEEDS = (SEED, 9001, 11713)
# Raw height steps per column: 200 gives about 26 degrees (rule-Steep), 400 about 44 degrees.
FLANK_STEP_RAW = 200
CLIFF_STEP_RAW = 400
FLANK_COLUMNS = (58, 79)
GENTLE_FLANK_COLUMNS = (58, 69)
FLANK_ROWS = (10, 91)
# Dense enough that a 60 ha flank holds over a hundred trees, so sampling noise stays small.
FLANK_TREES_PER_HECTARE = 2.0
REFERENCE_MAX_PLANTED_SLOPE_DEGREES = 37.7
FLANK_DENSITY_TOLERANCE_RATIO = 0.3
FLANK_BAND_INDEX = 3
MIN_FLANK_REGION_SHARE_RATIO = 0.5
MIDDLE_COLUMN = GRID_CELLS // 2
SLOPED_PROFILE: woodland.WoodlandProfile = replace(
    PROFILE,
    glade_share_ratio=0.0,
    slope_band_trees_per_playable_hectare=(0.3, 0.4, 0.3, FLANK_TREES_PER_HECTARE, 0.1),
    planted_slope_max_degrees=REFERENCE_MAX_PLANTED_SLOPE_DEGREES,
)
SLOPED_LEARNED: tools_woodland.LearnedWoodland = replace(LEARNED, profile=SLOPED_PROFILE)
# A Tatooine-like reference: it closes no forest ground, yet stands of about 20 trees on 10 ha of canopy dot its open
# ground at 0.4 trees per playable hectare.
SPARSE_TREES_PER_PLAYABLE_HECTARE = 0.4
SPARSE_STAND_HECTARES = 10.0
SPARSE_TREES_PER_STAND_HECTARE = 2.0
SPARSE_PROFILE: woodland.WoodlandProfile = replace(
    PROFILE,
    glade_share_ratio=0.0,
    tree_count=1,
    region_p50_hectares=SPARSE_STAND_HECTARES,
    trees_per_woodland_hectare=SPARSE_TREES_PER_STAND_HECTARE,
    trees_per_playable_hectare=SPARSE_TREES_PER_PLAYABLE_HECTARE,
)
SPARSE_LEARNED: tools_woodland.LearnedWoodland = replace(
    LEARNED, profile=SPARSE_PROFILE, forest=forest_ground.NO_FOREST_PROFILE
)
# Stands, not scatter: at most this share of the trees stands alone at 100 world units (a 0.4/ha scatter, about 160
# apart, is mostly alone), and the trees reach at least this share of the reference's playable population.
MAX_SPARSE_ISOLATED_SHARE_RATIO = 0.3
MIN_SPARSE_POPULATION_RATIO = 0.5


@pytest.fixture
def woodland_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    heights: np.ndarray = np.zeros((GRID_CELLS, GRID_CELLS), dtype=np.int16)
    codes: np.ndarray = np.full_like(heights, forest_ground.INFANTRY_ONLY_CODE)
    codes[30:45, 30:45] = tools_woodland.WATER_CODE
    document: MapDocument = make_editable_map(tmp_path, heights, passability=codes)
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    monkeypatch.setattr(tools_woodland, "read_learned_woodland", lambda *_: LEARNED)
    monkeypatch.setattr(
        tools_forest,
        "build_marker_discs",
        lambda *_: [
            forest_ground.KeepOpenDisc("capture", CAPTURE_WORLD, CAPTURE_RADIUS_WORLD)
        ],
    )
    record_base_plate_area(document, PLATE_WORLD)
    run_tool(
        context,
        "carve_path",
        {
            "recipe": "Road",
            "points": ROAD_WORLD,
            "width": ROAD_WIDTH_WORLD,
            "texture_slot": 1,
        },
    )
    return context


def test_regions_and_trees_avoid_roads_plates_captures_and_water(
    woodland_context: AgentContext,
) -> None:
    regions: np.ndarray = tools_woodland.build_woodland_regions(
        woodland_context, LEARNED, SEED, False
    )
    assert not regions[10:26, 10:26].any()
    assert not regions[30:45, 30:45].any()
    assert not regions[10:90, 47:54].any()
    capture: np.ndarray = (
        forest_ground.measure_grid_distances_world(regions.shape, CAPTURE_WORLD)
        <= CAPTURE_RADIUS_WORLD
    )
    assert not regions[capture].any()
    plan: woodland.WoodlandPlan = woodland.build_woodland_plan(
        regions, PROFILE, SEED, EMPTY_POINTS
    )
    cells: np.ndarray = np.rint(plan.points_world / shaping.CELL).astype(int)
    assert len(cells) > 0
    assert regions[cells[:, 1], cells[:, 0]].all()


def test_feathered_edge_has_lower_density_than_interior() -> None:
    regions: np.ndarray = np.zeros((GRID_CELLS, GRID_CELLS), dtype=bool)
    regions[5:-5, 5:-5] = True
    plan: woodland.WoodlandPlan = woodland.build_woodland_plan(
        regions, PROFILE, SEED, EMPTY_POINTS
    )
    planted: np.ndarray = regions & ~plan.glades
    depth: np.ndarray = woodland.measure_interior_distance_world(planted)
    interior: np.ndarray = depth >= woodland.FEATHER_WIDTH_WORLD
    edge: np.ndarray = planted & ~interior
    cells: np.ndarray = np.rint(plan.points_world / shaping.CELL).astype(int)
    inside_count: int = int(interior[cells[:, 1], cells[:, 0]].sum())
    edge_count: int = len(cells) - inside_count
    assert (
        inside_count / interior.sum()
        > edge_count / edge.sum() * EDGE_DENSITY_MARGIN_RATIO
    )
    assert plan.glades.any()


def test_connectivity_exceeds_old_small_clusters_at_same_count() -> None:
    regions: np.ndarray = np.ones((GRID_CELLS, GRID_CELLS), dtype=bool)
    plan: woodland.WoodlandPlan = woodland.build_woodland_plan(
        regions, PROFILE, SEED, EMPTY_POINTS
    )
    extent_world: float = (GRID_CELLS - 1) * shaping.CELL
    shape: scatter.ClippedPolygon = scatter.ClippedPolygon(
        scatter.PolygonShape(
            (
                (0.0, 0.0),
                (extent_world, 0.0),
                (extent_world, extent_world),
                (0.0, extent_world),
            )
        ),
        (0.0, 0.0, extent_world, extent_world),
    )
    generator: np.random.Generator = np.random.default_rng(SEED)
    from tededit.agent.tools_objects import (
        PRESET_CLUSTER_OBJECTS_PER_CENTRE,
        PRESET_CLUSTER_RADIUS_RANGE_WORLD,
    )

    centre_count: int = int(
        np.ceil(len(plan.points_world) / PRESET_CLUSTER_OBJECTS_PER_CENTRE)
    )
    centres: np.ndarray = scatter.sample_cluster_centres(generator, shape, centre_count)
    sample: scatter.Sample = scatter.sample_and_claim_clustered_points(
        generator,
        shape,
        len(plan.points_world) * scatter.AREA_UNIT / shape.area_world_squared,
        scatter.SpacingIndex(),
        lambda points: np.ones(len(points), dtype=bool),
        centres,
        PRESET_CLUSTER_RADIUS_RANGE_WORLD[1],
        scatter.DEFAULT_CLUSTER_FALLOFF,
    )
    assert len(sample.points) == len(plan.points_world)
    continuous: woodland.Connectivity = woodland.measure_connectivity(
        plan.points_world, woodland.CONNECTION_DISTANCES_WORLD[1]
    )
    clustered: woodland.Connectivity = woodland.measure_connectivity(
        sample.points, woodland.CONNECTION_DISTANCES_WORLD[1]
    )
    assert continuous.components < clustered.components
    assert continuous.largest_share_ratio > clustered.largest_share_ratio


def test_seed_is_deterministic_and_changes_distribution() -> None:
    regions: np.ndarray = np.ones((GRID_CELLS, GRID_CELLS), dtype=bool)
    first: woodland.WoodlandPlan = woodland.build_woodland_plan(
        regions, PROFILE, SEED, EMPTY_POINTS
    )
    repeated: woodland.WoodlandPlan = woodland.build_woodland_plan(
        regions, PROFILE, SEED, EMPTY_POINTS
    )
    changed: woodland.WoodlandPlan = woodland.build_woodland_plan(
        regions, PROFILE, SEED + 1, EMPTY_POINTS
    )
    np.testing.assert_array_equal(first.points_world, repeated.points_world)
    np.testing.assert_array_equal(first.glades, repeated.glades)
    assert not np.array_equal(first.points_world, changed.points_world)


def test_tool_undo_restores_bytes_planes_and_sidecar(
    woodland_context: AgentContext,
) -> None:
    document: MapDocument = woodland_context.document
    before: bytes = document.preview_bytes
    codes: np.ndarray = np.asarray(document.passability).copy()
    sidecar: Sidecar = document.sidecar
    result: ToolResult = run_tool(woodland_context, "generate_woodland", {"seed": SEED})
    assert result.data["count"] > 0
    positions: list[tuple[float, ...]] = [
        document.object(object_id).position for object_id in result.data["ids"]
    ]
    np.testing.assert_array_equal(document.passability, codes)
    assert (
        document.undo()
        and document.preview_bytes == before
        and document.sidecar == sidecar
    )
    repeated: ToolResult = run_tool(
        woodland_context, "generate_woodland", {"seed": SEED}
    )
    assert positions == [
        document.object(object_id).position for object_id in repeated.data["ids"]
    ]


def test_census_profile_roundtrip_and_descriptive_metrics() -> None:
    points: np.ndarray = np.array(
        ((200.0, 200.0), (280.0, 200.0), (420.0, 200.0), (900.0, 900.0))
    )
    measured: woodland.WoodlandProfile = woodland.measure_woodland_profile(
        (GRID_CELLS, GRID_CELLS), points
    )
    assert measured.components_100 == 3
    assert measured.components_200 == 2
    layers: layer_profiles.LayerProfiles = layer_profiles.LayerProfiles(
        "none", woodland=measured
    )
    restored: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(
        {"layers": asdict(layers)}
    )
    assert restored == layers
    assert "forest_woodland_components_200" in layer_profiles.list_layer_metrics(layers)
    assert census.FOREST_METRIC_PREFIX in "forest_woodland_components_200"


def test_tiny_fragments_are_not_planted() -> None:
    closed: np.ndarray = np.zeros((GRID_CELLS, GRID_CELLS), dtype=bool)
    closed[10:12, 10:12] = True
    closed[20:50, 20:50] = True
    regions: np.ndarray = woodland.derive_regions(
        closed, np.zeros_like(closed), np.zeros_like(closed), np.ones_like(closed)
    )
    assert not regions[10:12, 10:12].any()
    assert regions[20:50, 20:50].all()


def test_reopened_approach_stays_clear_beside_closed_backing(
    woodland_context: AgentContext,
) -> None:
    document: MapDocument = woodland_context.document
    codes: np.ndarray = np.asarray(document.passability).copy()
    codes[50:55, :] = slope_rule.CLEAR
    codes[55:60, :] = slope_rule.STEEP
    tools_forest.write_passability(document, codes)
    regions: np.ndarray = tools_woodland.build_woodland_regions(
        woodland_context, LEARNED, SEED, False
    )
    assert not regions[50:55].any()
    assert regions[55:60].any()


def test_lost_approach_rolls_back_placement(
    woodland_context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    document: MapDocument = woodland_context.document
    before: bytes = document.preview_bytes
    object_count: int = len(document.objects)
    monkeypatch.setattr(
        tools_forest,
        "list_base_approaches",
        lambda context: [
            playability.BaseApproach(
                0,
                APPROACH_COUNT if len(context.document.objects) == object_count else 1,
                APPROACH_OPEN_SHARE_RATIO,
            )
        ],
    )
    with pytest.raises(AgentToolError, match="block a base approach"):
        run_tool(woodland_context, "generate_woodland", {"seed": SEED})
    assert document.preview_bytes == before


def test_broad_vehicle_opening_stays_clear(
    woodland_context: AgentContext,
) -> None:
    document: MapDocument = woodland_context.document
    codes: np.ndarray = np.asarray(document.passability).copy()
    codes[60:90, 10:40] = slope_rule.CLEAR
    tools_forest.write_passability(document, codes)
    regions: np.ndarray = tools_woodland.build_woodland_regions(
        woodland_context, LEARNED, SEED, False
    )
    assert not regions[65:85, 15:35].any()
    assert not regions[30:45, 30:45].any()


@pytest.mark.parametrize("seed", BALANCE_SEEDS)
def test_mirrored_halves_fill_local_population_deficits(seed: int) -> None:
    regions: np.ndarray = np.ones((GRID_CELLS, GRID_CELLS), dtype=bool)
    profile: woodland.WoodlandProfile = replace(
        PROFILE, trees_per_playable_hectare=REFERENCE_TREES_PER_WOODLAND_HECTARE,
        glade_radius_world=0.0, glade_share_ratio=0.0)
    east_columns: np.ndarray
    east_rows: np.ndarray
    east_columns, east_rows = np.meshgrid(
        np.linspace(*EXISTING_EAST_X_RANGE_WORLD, EXISTING_GRID_AXIS_COUNT),
        np.linspace(*EXISTING_Y_RANGE_WORLD, EXISTING_GRID_AXIS_COUNT))
    existing: np.ndarray = np.column_stack((east_columns.ravel(), east_rows.ravel()))
    plan: woodland.WoodlandPlan = woodland.build_woodland_plan(regions, profile, seed, existing, regions)
    after: np.ndarray = np.vstack((existing, plan.points_world))
    midpoint_world: float = (GRID_CELLS - 1) * shaping.CELL / MAP_SCALE_RATIO
    west_count: int = int(np.count_nonzero(after[:, 0] < midpoint_world))
    east_count: int = len(after) - west_count
    assert min(west_count, east_count) / max(west_count, east_count) >= MIRRORED_HALF_MIN_TREE_COUNT_RATIO


def test_actual_steep_rock_is_not_woodland(
    woodland_context: AgentContext,
) -> None:
    document: MapDocument = woodland_context.document
    heights: np.ndarray = document.heights.copy()
    heights[:, 20:40] = ROCK_HEIGHT_RAW
    document._apply_plane(
        "heights",
        slice(0, GRID_CELLS),
        slice(0, GRID_CELLS),
        heights,
        label="Rock wall",
    )
    rock: np.ndarray = slope_rule.steep_mask(
        document.heights, slice(0, GRID_CELLS), slice(0, GRID_CELLS)
    )
    regions: np.ndarray = tools_woodland.build_woodland_regions(
        woodland_context, LEARNED, SEED, False
    )
    assert rock.any()
    assert not regions[rock].any()


def test_tree_population_scales_with_area() -> None:
    profile: woodland.WoodlandProfile = replace(
        PROFILE, trees_per_playable_hectare=REFERENCE_TREES_PER_WOODLAND_HECTARE
    )
    small: np.ndarray = np.ones((GRID_CELLS, GRID_CELLS), dtype=bool)
    large: np.ndarray = np.ones(
        (GRID_CELLS * MAP_SCALE_RATIO, GRID_CELLS * MAP_SCALE_RATIO), dtype=bool
    )
    small_plan: woodland.WoodlandPlan = woodland.build_woodland_plan(
        small, profile, SEED, EMPTY_POINTS, small
    )
    large_plan: woodland.WoodlandPlan = woodland.build_woodland_plan(
        large, profile, SEED, EMPTY_POINTS, large
    )
    assert len(large_plan.points_world) / len(small_plan.points_world) == pytest.approx(
        MAP_SCALE_RATIO**SPATIAL_DIMENSIONS, rel=AREA_TOLERANCE_RATIO
    )


def test_density_metrics_use_measured_terrain_and_canopy_area() -> None:
    points: np.ndarray = np.array(((200.0, 200.0), (280.0, 200.0), (420.0, 200.0)))
    measured: woodland.WoodlandProfile = woodland.measure_woodland_profile(
        (GRID_CELLS, GRID_CELLS), points
    )
    terrain_hectares: float = (
        GRID_CELLS**SPATIAL_DIMENSIONS * forest_ground.CELL_HECTARES
    )
    assert measured.tree_count == len(points)
    assert measured.trees_per_terrain_hectare == pytest.approx(
        len(points) / terrain_hectares
    )
    assert measured.trees_per_woodland_hectare == pytest.approx(
        len(points) / (terrain_hectares * measured.woodland_share_ratio)
    )


def test_population_keeps_reference_interior_and_outer_densities() -> None:
    regions: np.ndarray = np.ones((GRID_CELLS, GRID_CELLS), dtype=bool)
    playable: np.ndarray = np.zeros_like(regions)
    playable[:, : GRID_CELLS // MAP_SCALE_RATIO] = True
    profile: woodland.WoodlandProfile = replace(
        PROFILE,
        trees_per_playable_hectare=REFERENCE_TREES_PER_WOODLAND_HECTARE,
        trees_per_outer_hectare=OUTER_TREES_PER_HECTARE,
    )
    plan: woodland.WoodlandPlan = woodland.build_woodland_plan(
        regions, profile, SEED, EMPTY_POINTS, playable
    )
    measured: woodland.WoodlandProfile = woodland.measure_woodland_profile(
        regions.shape, plan.points_world, playable
    )
    assert measured.trees_per_playable_hectare == pytest.approx(
        REFERENCE_TREES_PER_WOODLAND_HECTARE, rel=AREA_TOLERANCE_RATIO
    )
    assert measured.trees_per_outer_hectare == pytest.approx(
        OUTER_TREES_PER_HECTARE, rel=AREA_TOLERANCE_RATIO
    )


def test_outer_trees_extend_playable_stands() -> None:
    regions: np.ndarray = np.ones((GRID_CELLS, GRID_CELLS), dtype=bool)
    playable: np.ndarray = np.zeros_like(regions)
    playable[:, : GRID_CELLS // MAP_SCALE_RATIO] = True
    profile: woodland.WoodlandProfile = replace(
        PROFILE,
        trees_per_playable_hectare=REFERENCE_TREES_PER_WOODLAND_HECTARE,
        trees_per_outer_hectare=OUTER_TREES_PER_HECTARE,
        outer_tree_distance_p50_world=SPACING_WORLD,
    )
    plan: woodland.WoodlandPlan = woodland.build_woodland_plan(
        regions, profile, SEED, EMPTY_POINTS, playable
    )
    measured: woodland.WoodlandProfile = woodland.measure_woodland_profile(
        regions.shape, plan.points_world, playable
    )
    assert measured.trees_per_outer_hectare > 0
    assert (
        0
        < measured.outer_tree_distance_p50_world
        < SPACING_WORLD * OUTER_FALLOFF_REACH_FACTOR
    )


def test_treeless_reference_is_refused_with_its_own_reason(
    woodland_context: AgentContext,
) -> None:
    treeless: tools_woodland.LearnedWoodland = replace(
        LEARNED, profile=replace(PROFILE, tree_count=0), species=()
    )
    with pytest.raises(AgentToolError, match="has no trees"):
        tools_woodland.build_woodland_regions(woodland_context, treeless, SEED, False)


def raise_column_ramps(document: MapDocument, steps_raw: tuple[tuple[int, int, int], ...]) -> None:
    """Each (first column, end column, raw step) climbs by step per column; ground east of the last ramp stays level."""
    heights: np.ndarray = document.heights.astype(np.int32)
    level_raw: int = 0
    first: int
    end: int
    step_raw: int
    for first, end, step_raw in steps_raw:
        heights[:, first:end] = level_raw + np.arange(1, end - first + 1) * step_raw
        level_raw = int(heights[0, end - 1])
    heights[:, steps_raw[-1][1]:] = level_raw
    document._apply_plane("heights", slice(0, GRID_CELLS), slice(0, GRID_CELLS), heights.astype(np.int16),
                          label="Heap flank")


def find_tree_cells(document: MapDocument, ids: list[int]) -> np.ndarray:
    positions: np.ndarray = np.asarray([document.object(object_id).position[:SPATIAL_DIMENSIONS] for object_id in ids])
    return np.rint(positions / shaping.CELL).astype(int)


def test_woodland_plants_heap_flanks_at_reference_density(
    woodland_context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    document: MapDocument = woodland_context.document
    raise_column_ramps(document, ((*FLANK_COLUMNS, FLANK_STEP_RAW),))
    monkeypatch.setattr(tools_woodland, "read_learned_woodland", lambda *_: SLOPED_LEARNED)
    rock: np.ndarray = slope_rule.steep_mask(document.heights, slice(0, GRID_CELLS), slice(0, GRID_CELLS),
                                             border=False)
    flank: np.ndarray = np.zeros_like(rock)
    flank[slice(*FLANK_ROWS), slice(*FLANK_COLUMNS)] = True
    flank &= rock & tools_woodland.build_woodland_regions(woodland_context, SLOPED_LEARNED, SEED, False)
    flank_rock_cells: int = int(rock[slice(*FLANK_ROWS), slice(*FLANK_COLUMNS)].sum())
    assert flank.sum() > flank_rock_cells * MIN_FLANK_REGION_SHARE_RATIO
    result: ToolResult = run_tool(woodland_context, "generate_woodland", {"seed": SEED})
    cells: np.ndarray = find_tree_cells(document, result.data["ids"])
    flank_trees_per_hectare: float = float(flank[cells[:, 1], cells[:, 0]].sum()
                                           / (flank.sum() * forest_ground.CELL_HECTARES))
    assert flank_trees_per_hectare == pytest.approx(FLANK_TREES_PER_HECTARE, rel=FLANK_DENSITY_TOLERANCE_RATIO)


def test_woodland_plants_nothing_over_reference_max_slope(
    woodland_context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    document: MapDocument = woodland_context.document
    raise_column_ramps(document, ((*GENTLE_FLANK_COLUMNS, FLANK_STEP_RAW),
                                  (GENTLE_FLANK_COLUMNS[1], FLANK_COLUMNS[1], CLIFF_STEP_RAW)))
    monkeypatch.setattr(tools_woodland, "read_learned_woodland", lambda *_: SLOPED_LEARNED)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    assert (slopes_degrees > REFERENCE_MAX_PLANTED_SLOPE_DEGREES).any()
    result: ToolResult = run_tool(woodland_context, "generate_woodland", {"seed": SEED})
    cells: np.ndarray = find_tree_cells(document, result.data["ids"])
    tree_slopes_degrees: np.ndarray = slopes_degrees[cells[:, 1], cells[:, 0]]
    assert tree_slopes_degrees.max() <= REFERENCE_MAX_PLANTED_SLOPE_DEGREES
    flank_band_minimum_degrees: float = woodland.SLOPE_BAND_EDGES_DEGREES[FLANK_BAND_INDEX]
    assert (tree_slopes_degrees >= flank_band_minimum_degrees).any()


def test_slope_bands_learn_playable_tree_density_and_steepest_planted_slope() -> None:
    slopes_degrees: np.ndarray = np.zeros((GRID_CELLS, GRID_CELLS), dtype=np.float32)
    slopes_degrees[:, MIDDLE_COLUMN:] = REFERENCE_MAX_PLANTED_SLOPE_DEGREES
    playable: np.ndarray = np.ones_like(slopes_degrees, dtype=bool)
    flank_cell: int = MIDDLE_COLUMN
    points: np.ndarray = np.array(((flank_cell * shaping.CELL, 0.0), (0.0, 0.0), (shaping.CELL, 0.0)))
    densities: tuple[float, ...] = woodland.measure_slope_band_densities_per_hectare(points, slopes_degrees, playable)
    band_hectares: float = GRID_CELLS * (GRID_CELLS - MIDDLE_COLUMN) * forest_ground.CELL_HECTARES
    assert densities[-1] == pytest.approx(1 / band_hectares)
    assert sum(densities[1:-1]) == 0
    assert woodland.measure_planted_slope_degrees(points, slopes_degrees, playable) == pytest.approx(
        REFERENCE_MAX_PLANTED_SLOPE_DEGREES, rel=AREA_TOLERANCE_RATIO)


def open_forest_ground(document: MapDocument) -> None:
    passability: np.ndarray = document.passability
    passability[passability == forest_ground.INFANTRY_ONLY_CODE] = slope_rule.CLEAR


def test_woodland_plants_sparse_stands_without_closed_forest(
    woodland_context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    document: MapDocument = woodland_context.document
    open_forest_ground(document)
    monkeypatch.setattr(tools_woodland, "read_learned_woodland", lambda *_: SPARSE_LEARNED)
    result: ToolResult = run_tool(woodland_context, "generate_woodland", {"seed": SEED, "include_outer_margin": False})
    points_world: np.ndarray = np.asarray(
        [document.object(object_id).position[:SPATIAL_DIMENSIONS] for object_id in result.data["ids"]]
    )
    playable_hectares: float = float(reference.build_playable_mask(document).sum() * forest_ground.CELL_HECTARES)
    assert len(points_world) >= SPARSE_TREES_PER_PLAYABLE_HECTARE * playable_hectares * MIN_SPARSE_POPULATION_RATIO
    near: woodland.Connectivity = woodland.measure_connectivity(points_world, woodland.CONNECTION_DISTANCES_WORLD[0])
    assert near.isolated_share_ratio <= MAX_SPARSE_ISOLATED_SHARE_RATIO


def test_woodland_still_asks_for_closed_forest_on_forest_reference(woodland_context: AgentContext) -> None:
    open_forest_ground(woodland_context.document)
    with pytest.raises(AgentToolError, match="Call close_forest_ground before generate_woodland"):
        tools_woodland.build_woodland_regions(woodland_context, LEARNED, SEED, False)

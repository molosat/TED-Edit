"""Tier relief (layered map method, verification criteria): the TierProfile measurement, shape_reference_tiers and the relief-class
hint of shape_reference_relief. Synthetic census rows, the shipped default profile, polygon outlines and mesa merging
run without a game; the Mandalore and Yavin profiles, their level-share, edge, surface and novelty gates and the family
fallback need TEDEDIT_GAME_ROOT."""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from tededit import headless, kernel, shaping
from tededit.agent.authoring import relief_profile, relief_raster, tier_cliffs, tier_generator, tier_profile
from tededit.agent.authoring import water_profile
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import (AgentContext, AgentToolError, ToolResult, census, layer_profiles, reference, run_tool,
                           tools_tiers, tools_water)
from tededit.agent.layer_profiles import LayerProfiles
from tededit.agent.tools_terrain import open_planet_reference
from tededit.document import MapDocument
from tededit.gamedata import GameData
from gameplay_helpers import catalogue
from tededit.agent.authoring.tier_profile import TierProfile
from test_agent_compare_census import make_row
from test_agent_terrain_w7 import configured_game_root

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

# A fresh map the size of the shipped 6200-unit maps.
SHIPPED_SIZE_PATCHES = "10x10"
SMALL_PATCHES = "8x8"
SHIPPED_SIDE_WORLD = 6200.0
GATE_SEEDS: tuple[int, ...] = (0, 1, 2)
TIER_OUTLINE_SEEDS: tuple[int, ...] = (981531177, *range(9))
TIER_OUTLINE_GRID_CELLS = 280  # a 9-by-9 patch campaign canvas
# Rounded up from Mandalore's 622.90, the maximum across the shipped natural tier references
# Dantooine, Mandalore, Naboo and Yavin (_MP_LAND maps, contours at the midpoints between learned levels).
SHIPPED_TIER_MAX_STRAIGHT_RUN_WORLD = 623.0
CAMPAIGN_TIER_OUTLINE_MAPS: tuple[str, ...] = (
    "DATA/ART/MAPS/_LAND_PLANET_HOTH_02.TED", "DATA/ART/MAPS/_LAND_PLANET_YAVIN_02.TED",
)
SPACING_TOLERANCE_RATIO = 0.2
LEVEL_TOLERANCE_WORLD = 15.0
# a review Mandalore measurement (u31 report): levels near 45 and 145, plateaus near 275-290, so mesas stand about 130
# above the top level.
MANDALORE_LEVELS_WORLD: tuple[float, float] = (45.0, 145.0)
MANDALORE_MESA_RISE_WORLD = 130.0
MANDALORE_MIN_MESAS = 2
YAVIN_SPACING_WORLD = 60.0
ARID_MAP_A = "DATA/ART/MAPS/_MP_LAND_RYLOTH.TED"
ARID_MAP_B = "DATA/ART/MAPS/_MP_LAND_UTAPAU.TED"
HEAP_MAP = "DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"
TIER_MAP = "DATA/ART/MAPS/_MP_LAND_MANDALORE.TED"
# The planet references and the urban family (Bespin, Kamino, Mandalore) the shipped-map tests pool.
DESCRIBED_SHIPPED_MAPS: tuple[str, ...] = (TIER_MAP, HEAP_MAP, "DATA/ART/MAPS/_MP_LAND_YAVIN.TED",
                                           "DATA/ART/MAPS/_MP_LAND_BESPIN.TED", "DATA/ART/MAPS/_MP_LAND_KAMINO.TED")
# Three levels and mesas, so the offline tests cover a middle level and mesa placement; edges varying as Mandalore's.
SYNTHETIC_TIERS = TierProfile(tier_count=3, base_level_world=20.0, tier_spacing_world=(90.0, 110.0),
                              level_area_shares=(0.4, 0.3, 0.3), edge_falloff_world=60.0, mesa_count=3,
                              mesa_area_hectares=(10.0, 60.0), mesa_rise_world=120.0, edge_run_log_sd=0.4,
                              edge_height_log_sd=0.7, edge_run_correlation_world=300.0, ramps_per_edge_km=0.4,
                              surface_rms_world=13.0)
# Uniform edges without ramps or surface relief.
OTHER_SYNTHETIC_TIERS = TierProfile(tier_count=2, base_level_world=0.0, tier_spacing_world=(70.0,),
                                    level_area_shares=(0.6, 0.4), edge_falloff_world=80.0, mesa_count=0,
                                    mesa_area_hectares=tier_profile.NO_MESA_AREA_HECTARES, mesa_rise_world=0.0,
                                    edge_run_log_sd=0.0, edge_height_log_sd=0.0, edge_run_correlation_world=0.0,
                                    ramps_per_edge_km=0.0, surface_rms_world=0.0)
# Generated edges vary at least this share of the profile's run spread (the cell floor on the blur and the measuring
# window damp it: Mandalore 0.26 against 0.40), and the surface relief spread lands within this factor of the
# profile's (Mandalore seeds 0-2: 13-21 against 12.8).
MIN_RUN_SPREAD_SHARE_RATIO = 0.5
SURFACE_RMS_TOLERANCE_FACTOR = 2.0
# Learned on the shipped maps (2026-11-11): Mandalore and Yavin edges vary (run log-sd 0.40 and 0.28), have ramps
# (0.38 and 0.44 per km) and carry surface relief (12.8 and 12.4 rms).
MIN_LEARNED_RUN_LOG_SD = 0.2
MIN_LEARNED_RAMPS_PER_KM = 0.2
LEARNED_SURFACE_RMS_RANGE_WORLD: tuple[float, float] = (5.0, 30.0)
# Without surface relief the measured residual is only the cliff toes' rounding.
FLAT_SURFACE_MAX_RMS_WORLD = 2.0
# A rectangular polygon: the first upper level's outline near the border sits at the minimum ledge for 18-23% of its
# cells when the ledge only widens by clamped lobes, and 2-8% with log-normal widening jagged by the level's lobes.
POLYGON_GRID_CELLS = 256
POLYGON_INSET_CELLS = 40
POLYGON_NEAR_BORDER_WORLD = 1200.0
MAX_OUTLINE_AT_LEDGE_SHARE_RATIO = 0.12
LEDGE_TOLERANCE_CELLS = 2
# A mesa this many ledges from the top level's edge leaves a ledge narrow enough to merge, or wide enough to keep.
NARROW_LEDGE_GAP_LEDGES = 1.5
WIDE_LEDGE_GAP_LEDGES = 3.0
MESA_TEST_RADIUS_WORLD = 400.0
RIVER_POINTS_WORLD: list[list[float]] = [[600.0, 2400.0], [2400.0, 2600.0], [4400.0, 2300.0]]
RIVER_WIDTH_WORLD = 300.0
# A wet River's bed may stand one pond depth (default 20) under a table at most one pond depth under the floor
# (tools_water.plan_river_water).
RIVER_DEPTH_WORLD = 35.0
# Heaps on a tier map stay a minor share (shape_reference_relief mode add).
TIER_HEAP_STRENGTH_RATIO = 0.5
TEAM_BASES_WORLD: tuple[tuple[float, float], ...] = ((1240.0, 1488.0), (3720.0, 3472.0))
# Sunk basins: a synthetic map with a lowest level at 0, an upper one at 70 and water BASIN_SYNTHETIC_FLOOR_WORLD
# deep along one edge (or in an inland pit), and a learned basin shaped as shipped Dantooine's (6.6% of the map, one
# spacing down, 11 deep, half of it inside the playable area).
BASIN_GRID_CELLS = 311
BASIN_PLAYABLE_INSET_CELLS = 20
BASIN_STRIP_CELLS = 15
BASIN_SYNTHETIC_FLOOR_WORLD = -72.0
BASIN_SYNTHETIC_TABLE_WORLD = -61.0
DANTOOINE_LIKE_BASIN = tier_profile.SunkBasin(map_share=0.066, floor_depth_spacings=1.0, water_depth_world=11.0,
                                              region_share_ratio=0.5)
BASIN_SHARE_RANGE: tuple[float, float] = (0.04, 0.1)
BASIN_TEST_DISC_CENTRE_WORLD: tuple[float, float] = (900.0, 3100.0)
BASIN_TEST_DISC_RADIUS_WORLD = 600.0
# Shipped Dantooine keeps 0.999 of its water in pieces touching the map edge; a cut piece's narrow neck can leave a
# small pool of its own.
MIN_EDGE_WET_RATIO = 0.9
# Sealed compartments: a lower pocket ringed by a level CLIFF_RISE_WORLD higher, its wall one cell of blur, so steep.
RING_GRID_CELLS = 200
POCKET_RADIUS_CELLS = 30
RING_OUTER_RADIUS_CELLS = 50
CLIFF_RISE_WORLD = 70.0
CLIFF_BLUR_WORLD = 40.0
# A ramp's wobble is unit-std lattice noise times tier_cliffs.RAMP_WOBBLE_WORLD; three spreads cover its sides.
RAMP_WOBBLE_SPREADS = 3.0


def make_tier_row(map_path: str, planet: str, relief_class: str, tiers: TierProfile | None) -> census.CensusRow:
    return make_row(map=map_path, planet=planet, size_world_units=[SHIPPED_SIDE_WORLD, SHIPPED_SIDE_WORLD],
                    layers=asdict(LayerProfiles(relief_class, tiers=tiers)))


SYNTHETIC_ROWS: list[census.CensusRow] = [
    make_tier_row(ARID_MAP_A, "Ryloth", layer_profiles.RELIEF_CLASS_TIER, SYNTHETIC_TIERS),
    make_tier_row(ARID_MAP_B, "Utapau", layer_profiles.RELIEF_CLASS_TIER, OTHER_SYNTHETIC_TIERS),
    make_tier_row(HEAP_MAP, "Tatooine", layer_profiles.RELIEF_CLASS_HEAP, None),
    make_tier_row(TIER_MAP, "Mandalore", layer_profiles.RELIEF_CLASS_TIER, SYNTHETIC_TIERS),
]


def make_context(planet: str | None = None, patches: str = SMALL_PATCHES,
                 game: headless.Game | None = None) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=patches)
    if planet is not None:
        document.set_field("map.planet_name", None, planet)
    return AgentContext(document, game, headless.provider_for(document, game))


@pytest.fixture
def synthetic_rows(monkeypatch: pytest.MonkeyPatch) -> list[census.CensusRow]:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: SYNTHETIC_ROWS)
    return SYNTHETIC_ROWS


@pytest.fixture(scope="module")
def game() -> headless.Game:
    return headless.load_game(configured_game_root())


@pytest.fixture(scope="module")
def described_shipped_rows(game: headless.Game) -> list[census.CensusRow]:
    """Census rows of only the shipped maps these tests read. conftest gives every test an empty cache folder, so the
    full stock census (about 12 minutes cold) would rebuild inside one test and trip the hang guard."""
    stock: headless.Game = reference.stock_context(game)
    return [census.describe_map(stock, path) for path in DESCRIBED_SHIPPED_MAPS]


@pytest.fixture
def shipped_game(game: headless.Game, described_shipped_rows: list[census.CensusRow],
                 monkeypatch: pytest.MonkeyPatch) -> headless.Game:
    """The game, with layer_profiles seeing only DESCRIBED_SHIPPED_MAPS; a test reading another map adds it there."""
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: described_shipped_rows)
    return game


@pytest.fixture(scope="module", params=CAMPAIGN_TIER_OUTLINE_MAPS)
def campaign_outline_profile(request: pytest.FixtureRequest) -> TierProfile:
    stock: GameData = GameData(configured_game_root())
    document: MapDocument = MapDocument.from_bytes(stock.read(request.param), persist_cache=False)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    profile: TierProfile | None = tier_profile.measure_tier_profile(heights_world, census.build_relief_region(document))
    assert profile is not None, request.param
    return profile


@pytest.mark.parametrize("seed", TIER_OUTLINE_SEEDS)
def test_tier_outline_has_no_long_straight_runs(campaign_outline_profile: TierProfile, seed: int) -> None:
    region: np.ndarray = np.ones((TIER_OUTLINE_GRID_CELLS, TIER_OUTLINE_GRID_CELLS), dtype=bool)
    generated: tier_generator.GeneratedTiers = tier_generator.generate_tiers(
        region, campaign_outline_profile, seed, is_outline_warp_enabled=True)
    longest_world: float = max(
        water_profile.measure_longest_straight_reach_world(outline * shaping.CELL)
        for mask in generated.level_masks[1:]
        for outline in relief_raster.trace_boundaries(mask)
    )
    assert longest_world < SHIPPED_TIER_MAX_STRAIGHT_RUN_WORLD


def measure_document_shares(document: MapDocument, profile: TierProfile) -> tuple[float, ...]:
    """The level shares of the written map, measured as tier_profile measures a reference."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    region: np.ndarray = census.build_relief_region(document)
    levels_world: tuple[float, ...] = profile.level_heights_world
    mesas: list[np.ndarray] = tier_profile.find_mesas(heights_world, region, levels_world)
    mesa_mask: np.ndarray = np.logical_or.reduce(mesas) if mesas else np.zeros(region.shape, dtype=bool)
    return tier_profile.measure_level_area_shares(heights_world, region, levels_world, mesa_mask)


def assert_shares_match(document: MapDocument, profile: TierProfile) -> None:
    shares: tuple[float, ...] = measure_document_shares(document, profile)
    for share, target in zip(shares, profile.level_area_shares, strict=True):
        assert abs(share - target) <= tools_tiers.MAX_LEVEL_SHARE_DEPARTURE_RATIO, (shares, profile.level_area_shares)


def test_default_profile_without_game_writes_one_undo_entry() -> None:
    context: AgentContext = make_context()
    document: MapDocument = context.document
    heights_before: np.ndarray = document.heights.copy()
    entries_before: int = len(document.history.entries()[0])
    result: ToolResult = run_tool(context, "shape_reference_tiers", {"seed": 0})
    assert result.data["profile_source"] == tools_tiers.SOURCE_DEFAULT
    assert result.data["max_reference_correlation"] is None
    assert len(result.data["levels"]) == tier_profile.DEFAULT_TIER_PROFILE.tier_count
    assert result.data["terraces"]
    assert len(document.history.entries()[0]) == entries_before + 1
    assert_shares_match(document, tier_profile.DEFAULT_TIER_PROFILE)
    assert document.undo()
    np.testing.assert_array_equal(document.heights, heights_before)


@pytest.mark.parametrize("seed", GATE_SEEDS)
def test_synthetic_tiers_match_profile_with_mesas(synthetic_rows: list[census.CensusRow], seed: int) -> None:
    context: AgentContext = make_context("Ryloth", SHIPPED_SIZE_PATCHES)
    result: ToolResult = run_tool(context, "shape_reference_tiers", {"seed": seed})
    assert result.data["profile_source"].startswith(layer_profiles.SOURCE_PLANET_REFERENCE)
    assert result.data["mesa_count"] >= 1
    for level in result.data["levels"]:
        assert abs(level["share"] - level["target_share"]) <= tools_tiers.MAX_LEVEL_SHARE_DEPARTURE_RATIO
    assert_shares_match(context.document, SYNTHETIC_TIERS)
    assert_edges_and_surface_match(result.data, SYNTHETIC_TIERS)


def assert_edges_and_surface_match(result_data: dict[str, object], profile: TierProfile) -> None:
    generated: dict[str, float] = result_data["edge_variation"]["generated"]
    assert generated["run_log_sd"] >= MIN_RUN_SPREAD_SHARE_RATIO * profile.edge_run_log_sd, generated
    assert generated["ramps_per_km"] > 0, generated
    surface_rms_world: float = result_data["surface_rms_world"]["generated"]
    assert (profile.surface_rms_world / SURFACE_RMS_TOLERANCE_FACTOR <= surface_rms_world
            <= profile.surface_rms_world * SURFACE_RMS_TOLERANCE_FACTOR), surface_rms_world


def test_uniform_profile_has_no_ramps_or_surface(synthetic_rows: list[census.CensusRow]) -> None:
    """A profile without ramps gets none on its level edges; only connecting ramps, which join sealed compartments,
    may climb them."""
    result: ToolResult = run_tool(make_context("Utapau", SHIPPED_SIZE_PATCHES), "shape_reference_tiers", {"seed": 0})
    has_connecting_ramps: bool = bool(result.data["connecting_ramps"]["ramps_world"])
    assert has_connecting_ramps or result.data["edge_variation"]["generated"]["ramps_per_km"] == 0
    assert result.data["surface_rms_world"]["generated"] <= FLAT_SURFACE_MAX_RMS_WORLD


@pytest.mark.parametrize("seed", GATE_SEEDS)
def test_polygon_outline_does_not_trace_its_border(seed: int) -> None:
    region: np.ndarray = np.zeros((POLYGON_GRID_CELLS, POLYGON_GRID_CELLS), dtype=bool)
    region[POLYGON_INSET_CELLS:-POLYGON_INSET_CELLS, POLYGON_INSET_CELLS:-POLYGON_INSET_CELLS] = True
    first_level: np.ndarray = tier_generator.generate_tiers(region, SYNTHETIC_TIERS, seed).level_masks[1]
    depth_world: np.ndarray = relief_raster.measure_distance_cells(~region) * shaping.CELL
    outline_depths_world: np.ndarray = depth_world[tier_cliffs.find_outline_cells(first_level) & region
                                                   & (depth_world < POLYGON_NEAR_BORDER_WORLD)]
    at_ledge_share: float = float(np.mean(outline_depths_world <= tier_generator.LEDGE_MIN_WORLD
                                          + LEDGE_TOLERANCE_CELLS * shaping.CELL))
    assert at_ledge_share < MAX_OUTLINE_AT_LEDGE_SHARE_RATIO


@pytest.mark.parametrize(("gap_ledges", "merges"), ((NARROW_LEDGE_GAP_LEDGES, True), (WIDE_LEDGE_GAP_LEDGES, False)))
def test_mesa_merges_a_narrow_ledge_into_one_face(gap_ledges: float, merges: bool) -> None:
    """A mesa near the top level's edge fills the narrow ledge between them, so the two cliffs become one taller face
    instead of running side by side; a wide ledge stays."""
    top_level: np.ndarray = np.zeros((POLYGON_GRID_CELLS, POLYGON_GRID_CELLS), dtype=bool)
    top_level[:, POLYGON_GRID_CELLS // 2:] = True
    ledge_world: float = tier_generator.LEDGE_MIN_WORLD
    centre_col: int = POLYGON_GRID_CELLS // 2 + round((MESA_TEST_RADIUS_WORLD + gap_ledges * ledge_world)
                                                       / shaping.CELL)
    outline: tier_generator.MesaOutline = tier_generator.MesaOutline(
        MESA_TEST_RADIUS_WORLD, aspect_ratio=1.0, heading_radians=0.0, lobes=np.zeros(top_level.shape))
    depth_world: np.ndarray = relief_raster.measure_distance_cells(~top_level) * shaping.CELL
    mesa: np.ndarray = tier_generator.fit_mesa(outline, (POLYGON_GRID_CELLS // 2, centre_col), top_level, depth_world,
                                               tier_generator.MESA_MERGE_GAP_LEDGES * ledge_world)
    assert bool((mesa & tier_cliffs.find_outline_cells(top_level)).any()) == merges


def test_same_seed_is_deterministic_and_seeds_differ(synthetic_rows: list[census.CensusRow]) -> None:
    written: list[np.ndarray] = []
    for seed in (0, 0, 1):
        context: AgentContext = make_context("Ryloth")
        run_tool(context, "shape_reference_tiers", {"seed": seed})
        written.append(context.document.heights.copy())
    np.testing.assert_array_equal(written[0], written[1])
    assert not np.array_equal(written[0], written[2])


def measure_ramp_footprint(shape: tuple[int, int], ramps_world: list[list[list[int]]]) -> np.ndarray:
    """Cells a connecting ramp can reach: within its half width, side fade and three wobbles of its axis."""
    reach_world: float = (tier_cliffs.RAMP_HALF_WIDTH_WORLD + tier_cliffs.RAMP_SIDE_FADE_WORLD
                          + RAMP_WOBBLE_SPREADS * tier_cliffs.RAMP_WOBBLE_WORLD)
    rows, cols = np.indices(shape)
    points_world: np.ndarray = np.stack((cols * shaping.CELL, rows * shaping.CELL), axis=-1).astype(np.float64)
    footprint: np.ndarray = np.zeros(shape, dtype=bool)
    for foot_world, head_world in ramps_world:
        axis_world: np.ndarray = np.subtract(head_world, foot_world).astype(np.float64)
        along_ratio: np.ndarray = np.clip(((points_world - foot_world) @ axis_world) / (axis_world @ axis_world),
                                          0.0, 1.0)
        nearest_world: np.ndarray = np.asarray(foot_world) + along_ratio[..., None] * axis_world
        footprint |= np.hypot(*np.moveaxis(points_world - nearest_world, -1, 0)) <= reach_world
    return footprint


def test_team_markers_change_no_tier_height_and_report_both_bases(synthetic_rows: list[census.CensusRow]) -> None:
    """Tier relief seats no backing: the Team markers are read for the approach report and, since ground joined
    to the open map only through a base is sealed, for connecting ramps alone."""
    plain: AgentContext = make_context("Ryloth")
    plain_result: ToolResult = run_tool(plain, "shape_reference_tiers", {"seed": 0})
    marked: AgentContext = make_context("Ryloth")
    marker_types: tuple[str, ...] = tuple(f"Team_{team:02d}_Base_Position_Marker" for team in range(len(TEAM_BASES_WORLD)))
    marked.provider.xml = replace(catalogue(), offered={"land": marker_types, "space": ()})
    for team, position in enumerate(TEAM_BASES_WORLD):
        run_tool(marked, "place_marker", {"kind": "team", "player": team, "position": list(position)})
    result: ToolResult = run_tool(marked, "shape_reference_tiers", {"seed": 0})
    ramps_world: list[list[list[int]]] = (plain_result.data["connecting_ramps"]["ramps_world"]
                                          + result.data["connecting_ramps"]["ramps_world"])
    off_ramps: np.ndarray = ~measure_ramp_footprint(plain.document.heights.shape, ramps_world)
    np.testing.assert_array_equal(marked.document.heights[off_ramps], plain.document.heights[off_ramps])
    assert {row["team"] for row in result.data["base_backing"]} == set(range(len(TEAM_BASES_WORLD)))
    assert not any(row["seated"] or row["seating_attempted"] for row in result.data["base_backing"])
    json.dumps(result.data)


def build_basin_test_map(is_at_edge: bool) -> tuple[np.ndarray, np.ndarray]:
    """(heights, playable region): two levels, with water along the west edge or in an inland pit."""
    heights_world: np.ndarray = np.zeros((BASIN_GRID_CELLS, BASIN_GRID_CELLS))
    heights_world[:, BASIN_GRID_CELLS // 2:] = OTHER_SYNTHETIC_TIERS.tier_spacing_world[0]
    pit_start: int = 0 if is_at_edge else BASIN_GRID_CELLS // 4
    heights_world[:, pit_start:pit_start + BASIN_STRIP_CELLS] = BASIN_SYNTHETIC_FLOOR_WORLD
    region: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    region[BASIN_PLAYABLE_INSET_CELLS:-BASIN_PLAYABLE_INSET_CELLS,
           BASIN_PLAYABLE_INSET_CELLS:-BASIN_PLAYABLE_INSET_CELLS] = True
    return heights_world, region


def test_sunk_basin_is_measured_only_along_the_edge() -> None:
    """Water a spacing under the lowest level along the map edge is a sunk basin; the same water inland (a canyon or
    pond's place) and a dry map are not."""
    levels_world: tuple[float, ...] = OTHER_SYNTHETIC_TIERS.level_heights_world
    heights_world, region = build_basin_test_map(is_at_edge=True)
    basin: tier_profile.SunkBasin | None = tier_profile.measure_sunk_basin(heights_world, region,
                                                                          BASIN_SYNTHETIC_TABLE_WORLD, levels_world)
    assert basin is not None
    assert basin.floor_depth_spacings == pytest.approx(-BASIN_SYNTHETIC_FLOOR_WORLD / levels_world[1])
    assert basin.water_depth_world == pytest.approx(BASIN_SYNTHETIC_TABLE_WORLD - BASIN_SYNTHETIC_FLOOR_WORLD)
    assert tier_profile.measure_sunk_basin(heights_world, region, None, levels_world) is None
    inland_world, _ = build_basin_test_map(is_at_edge=False)
    assert tier_profile.measure_sunk_basin(inland_world, region, BASIN_SYNTHETIC_TABLE_WORLD, levels_world) is None


@pytest.mark.parametrize("seed", GATE_SEEDS)
def test_basin_floods_its_learned_share_along_the_edge_only(seed: int) -> None:
    shape: tuple[int, int] = (BASIN_GRID_CELLS, BASIN_GRID_CELLS)
    whole: np.ndarray = np.ones(shape, dtype=bool)
    playable: np.ndarray = build_basin_test_map(is_at_edge=True)[1]
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    disc: np.ndarray = (np.hypot(cols * shaping.CELL - BASIN_TEST_DISC_CENTRE_WORLD[0],
                                 rows * shaping.CELL - BASIN_TEST_DISC_CENTRE_WORLD[1])
                        <= BASIN_TEST_DISC_RADIUS_WORLD)
    generated: tier_generator.GeneratedTiers = tier_generator.generate_tiers(
        whole, OTHER_SYNTHETIC_TIERS, seed, playable, basin=DANTOOINE_LIKE_BASIN, base_discs=disc)
    assert generated.table_world is not None
    wet: np.ndarray = generated.heights_world < generated.table_world
    assert BASIN_SHARE_RANGE[0] <= wet.mean() <= BASIN_SHARE_RANGE[1], wet.mean()
    assert not (wet & disc).any()
    levels_world: np.ndarray = np.asarray(OTHER_SYNTHETIC_TIERS.level_heights_world)
    near_level: np.ndarray = (np.abs(generated.heights_world[..., None] - levels_world).min(axis=-1)
                              < OTHER_SYNTHETIC_TIERS.tier_spacing_world[0] / 2)
    assert not (wet & near_level).any()
    labels: np.ndarray = relief_raster.label_components(wet)[0]
    edge_labels: np.ndarray = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    edge_wet_ratio: float = float(np.isin(labels[wet], edge_labels).mean())
    assert edge_wet_ratio >= MIN_EDGE_WET_RATIO, edge_wet_ratio


def test_learned_basin_sets_its_table_in_the_one_undo_entry(synthetic_rows: list[census.CensusRow],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_tiers, "learn_sunk_basin", lambda _context, _learned: DANTOOINE_LIKE_BASIN)
    context: AgentContext = make_context("Utapau", SHIPPED_SIZE_PATCHES)
    document: MapDocument = context.document
    table_before: float | None = reference.read_water_level_world(document)
    entries_before: int = len(document.history.entries()[0])
    result: ToolResult = run_tool(context, "shape_reference_tiers", {"seed": 0})
    expected_table_world: float = (OTHER_SYNTHETIC_TIERS.base_level_world - OTHER_SYNTHETIC_TIERS.tier_spacing_world[0]
                                   * DANTOOINE_LIKE_BASIN.floor_depth_spacings + DANTOOINE_LIKE_BASIN.water_depth_world)
    assert reference.read_water_level_world(document) == pytest.approx(expected_table_world)
    assert tools_water.read_recorded_basin_table_world(document) == pytest.approx(expected_table_world)
    assert result.data["basin"]["wet_cells_on_levels"] == 0
    assert len(document.history.entries()[0]) == entries_before + 1
    assert document.undo()
    assert reference.read_water_level_world(document) == table_before
    assert tools_water.read_recorded_basin_table_world(document) is None


def test_no_basin_without_one_learned() -> None:
    generated: tier_generator.GeneratedTiers = tier_generator.generate_tiers(
        np.ones((BASIN_GRID_CELLS, BASIN_GRID_CELLS), dtype=bool), OTHER_SYNTHETIC_TIERS, 0)
    assert generated.table_world is None and generated.basin_mask is None


def build_ringed_pocket_world() -> np.ndarray:
    """Heights of a lower pocket inside a ring of upper level, on open lower ground."""
    rows, cols = np.indices((RING_GRID_CELLS, RING_GRID_CELLS))
    radius_cells: np.ndarray = np.hypot(rows - RING_GRID_CELLS / 2, cols - RING_GRID_CELLS / 2)
    ring: np.ndarray = (radius_cells > POCKET_RADIUS_CELLS) & (radius_cells < RING_OUTER_RADIUS_CELLS)
    return CLIFF_RISE_WORLD * relief_raster.low_pass_relief(ring.astype(np.float64), CLIFF_BLUR_WORLD)


def test_sealed_pocket_gets_a_connecting_ramp() -> None:
    """A lower pocket ringed by a cliff is joined to the open map by a ramp under the climb limit (the ring's flat
    top, a compartment of its own, gets one too)."""
    heights_world: np.ndarray = build_ringed_pocket_world()
    everywhere: np.ndarray = np.ones(heights_world.shape, dtype=bool)
    reading: tier_generator.OpenGroundReading = tier_generator.OpenGroundReading(
        everywhere, np.zeros(heights_world.shape, dtype=bool), None)
    centre: tuple[int, int] = (RING_GRID_CELLS // 2, RING_GRID_CELLS // 2)
    labels, open_label = tier_generator.label_open_ground(heights_world, reading)
    assert labels[centre] != open_label
    connected: tier_generator.ConnectedGround = tier_generator.connect_compartments(heights_world, reading, 0)
    assert connected.ramps and not connected.unjoined_hectares
    labels, open_label = tier_generator.label_open_ground(connected.heights_world, reading)
    assert labels[centre] == open_label


def test_ground_joined_only_through_a_base_is_sealed() -> None:
    """Base approaches read the ring beyond the base, so a pocket whose only way out is a base disc is sealed."""
    heights_world: np.ndarray = build_ringed_pocket_world()
    rows, cols = np.indices(heights_world.shape)
    gap: np.ndarray = (np.abs(rows - RING_GRID_CELLS / 2) < POCKET_RADIUS_CELLS / 2) & (cols > RING_GRID_CELLS / 2)
    heights_world = np.where(gap, 0.0, heights_world)
    disc: np.ndarray = (np.hypot(rows - RING_GRID_CELLS / 2, cols - (RING_GRID_CELLS / 2 + POCKET_RADIUS_CELLS
                                                                     + RING_OUTER_RADIUS_CELLS) / 2)
                        < RING_OUTER_RADIUS_CELLS - POCKET_RADIUS_CELLS)
    centre: tuple[int, int] = (RING_GRID_CELLS // 2, RING_GRID_CELLS // 2)
    everywhere: np.ndarray = np.ones(heights_world.shape, dtype=bool)
    open_without_disc: tier_generator.OpenGroundReading = tier_generator.OpenGroundReading(
        everywhere, np.zeros(heights_world.shape, dtype=bool), None)
    labels, open_label = tier_generator.label_open_ground(heights_world, open_without_disc)
    assert labels[centre] == open_label
    labels, open_label = tier_generator.label_open_ground(
        heights_world, tier_generator.OpenGroundReading(everywhere, disc, None))
    assert labels[centre] != open_label


def test_planet_without_map_pools_its_family(synthetic_rows: list[census.CensusRow]) -> None:
    """Hypori has no row here, so the arid family's two tier maps are pooled (Tatooine is heap and left out)."""
    result: ToolResult = run_tool(make_context("Hypori"), "shape_reference_tiers", {"seed": 0})
    assert result.data["profile_source"].startswith(f"{layer_profiles.SOURCE_FAMILY} arid")
    assert "2 tier maps" in result.data["profile_source"]


def test_heap_reference_refuses_with_hint(synthetic_rows: list[census.CensusRow]) -> None:
    with pytest.raises(AgentToolError, match="relief class heap.*shape_reference_relief"):
        run_tool(make_context("Tatooine"), "shape_reference_tiers", {"seed": 0})


def test_relief_tool_on_tier_reference_names_class_and_tier_tool(game: headless.Game) -> None:
    result: ToolResult = run_tool(make_context("Mandalore", SHIPPED_SIZE_PATCHES, game), "shape_reference_relief",
                                  {"seed": 0, "mode": "add", "strength_ratio": TIER_HEAP_STRENGTH_RATIO})
    assert result.data["relief_class"] == layer_profiles.RELIEF_CLASS_TIER
    assert any("shape_reference_tiers" in warning for warning in result.data["warnings"])


def test_river_carved_first_stays_a_canyon_through_the_tiers() -> None:
    context: AgentContext = make_context(patches=SHIPPED_SIZE_PATCHES)
    document: MapDocument = context.document
    run_tool(context, "carve_path", {"recipe": "River", "points": RIVER_POINTS_WORLD, "texture_slot": 0,
                                     "width": RIVER_WIDTH_WORLD, "carve_depth": RIVER_DEPTH_WORLD})
    corridor: np.ndarray = census.rasterize_path_corridors(document)
    bed_before: np.ndarray = document.heights[corridor].copy()
    run_tool(context, "shape_reference_tiers", {"seed": 0})
    np.testing.assert_array_equal(document.heights[corridor], bed_before)


def test_stored_tuples_survive_the_census_cache() -> None:
    stored: dict[str, object] = json.loads(json.dumps(SYNTHETIC_ROWS[0]))
    assert layer_profiles.read_row_layers(stored).tiers == SYNTHETIC_TIERS


def test_mandalore_tiers_learned(game: headless.Game) -> None:
    """Mandalore counts two levels about 100 apart at the 12% share rule; its third terrace (~275) holds 4% of the area
    as flat ground, so it is measured as mesas standing ~130 above the top level, not as a level."""
    found: tuple[str, MapDocument] | None = open_planet_reference(
        game, "Mandalore", ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None
    tiers: TierProfile | None = census.measure_layer_profiles(found[1]).tiers
    assert tiers is not None
    assert tiers.tier_count == len(MANDALORE_LEVELS_WORLD)
    for level_world, expected_world in zip(tiers.level_heights_world, MANDALORE_LEVELS_WORLD, strict=True):
        assert abs(level_world - expected_world) <= LEVEL_TOLERANCE_WORLD
    expected_spacing_world: float = MANDALORE_LEVELS_WORLD[1] - MANDALORE_LEVELS_WORLD[0]
    assert tiers.tier_spacing_world[0] == pytest.approx(expected_spacing_world, rel=SPACING_TOLERANCE_RATIO)
    assert tiers.mesa_count >= MANDALORE_MIN_MESAS
    assert tiers.mesa_rise_world == pytest.approx(MANDALORE_MESA_RISE_WORLD, rel=SPACING_TOLERANCE_RATIO)


def test_yavin_learns_its_own_tiers(shipped_game: headless.Game) -> None:
    found: tuple[str, MapDocument] | None = open_planet_reference(
        shipped_game, "Yavin", ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None
    tiers: TierProfile | None = census.measure_layer_profiles(found[1]).tiers
    assert tiers is not None
    assert tiers.tier_spacing_world[0] == pytest.approx(YAVIN_SPACING_WORLD, rel=SPACING_TOLERANCE_RATIO)
    result: ToolResult = run_tool(make_context("Yavin", SHIPPED_SIZE_PATCHES, shipped_game), "shape_reference_tiers",
                                  {"seed": 0})
    assert "YAVIN" in result.data["profile_source"].upper()
    assert result.data["profile"]["tier_spacing_world"] == tuple(round(gap, 3) for gap in tiers.tier_spacing_world)


# One seed per test: three seeds of surface relief and edge measuring on a 6200-unit map in one test risk the hang
# guard's limit.
@pytest.mark.parametrize("seed", GATE_SEEDS)
@pytest.mark.parametrize("planet", ("Mandalore", "Yavin"))
def test_tiers_match_profile_and_are_new(shipped_game: headless.Game, planet: str, seed: int) -> None:
    context: AgentContext = make_context(planet, SHIPPED_SIZE_PATCHES, shipped_game)
    result: ToolResult = run_tool(context, "shape_reference_tiers", {"seed": seed})
    profile: TierProfile = tools_tiers.read_learned_tiers(context, {}).profile
    assert_shares_match(context.document, profile)
    assert_edges_and_surface_match(result.data, profile)
    assert result.data["max_reference_correlation"] < relief_profile.NOVELTY_MAX_CORRELATION


@pytest.mark.parametrize("planet", ("Mandalore", "Yavin"))
def test_edge_variation_and_surface_learned(game: headless.Game, planet: str) -> None:
    """Shipped tier maps' cliffs vary along their edges, with ramps, and their levels carry heaps and swells."""
    found: tuple[str, MapDocument] | None = open_planet_reference(
        game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None
    tiers: TierProfile | None = census.measure_layer_profiles(found[1]).tiers
    assert tiers is not None
    assert tiers.edge_run_log_sd >= MIN_LEARNED_RUN_LOG_SD
    assert tiers.ramps_per_edge_km >= MIN_LEARNED_RAMPS_PER_KM
    assert tiers.edge_run_correlation_world > 0
    low_world: float
    high_world: float
    low_world, high_world = LEARNED_SURFACE_RMS_RANGE_WORLD
    assert low_world <= tiers.surface_rms_world <= high_world


def test_dantooine_learns_its_sunk_basin_and_mandalore_none(game: headless.Game) -> None:
    """Dantooine's water lies a spacing under its lowest level along the edge; Mandalore's water canyons run inland and
    are carve_path River's."""
    for planet, has_basin in (("Dantooine", True), ("Mandalore", False)):
        found: tuple[str, MapDocument] | None = open_planet_reference(
            game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
        assert found is not None
        document: MapDocument = found[1]
        heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
        region: np.ndarray = census.build_relief_region(document)
        tiers: TierProfile | None = tier_profile.measure_tier_profile(heights_world, region)
        assert tiers is not None
        basin: tier_profile.SunkBasin | None = tier_profile.measure_sunk_basin(
            heights_world, region, reference.read_water_level_world(document), tiers.level_heights_world)
        assert (basin is not None) == has_basin, planet


def test_shipped_heap_reference_refuses_with_hint(shipped_game: headless.Game) -> None:
    with pytest.raises(AgentToolError, match="shape_reference_relief"):
        run_tool(make_context("Tatooine", SHIPPED_SIZE_PATCHES, shipped_game), "shape_reference_tiers", {"seed": 0})


def test_planet_without_shipped_map_falls_back_to_family(shipped_game: headless.Game) -> None:
    """Coruscant has no shipped land skirmish map; its urban family (Bespin, Kamino, Mandalore) is all tier."""
    result: ToolResult = run_tool(make_context("Coruscant", SHIPPED_SIZE_PATCHES, shipped_game),
                                  "shape_reference_tiers", {"seed": 0})
    assert result.data["profile_source"].startswith(f"{layer_profiles.SOURCE_FAMILY} urban")
    assert result.data["max_reference_correlation"] < relief_profile.NOVELTY_MAX_CORRELATION
    assert result.data["region"] == tools_tiers.REGION_WHOLE_MAP

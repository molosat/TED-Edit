"""Water layer (layered map method, verification criteria): the learned WaterProfile and sink_ponds. Synthetic census rows carry an
Endor-like pond profile for the generator; learning from shipped maps and the novelty check need TEDEDIT_GAME_ROOT."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from typing import Any

import numpy as np
import pytest

from tededit import headless, kernel, masking, paths, shaping, slope_rule
from tededit.agent.authoring import relief_generator, relief_profile, relief_raster, water_profile
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import (AgentContext, AgentToolError, census, layer_profiles, reference, run_tool, tools_paint,
                           tools_paint_reference, tools_terrain, tools_water)
from tededit.agent.layer_profiles import LayerProfiles
from tededit.agent.results import ToolResult
from tededit.agent.tools_terrain import open_planet_reference
from tededit.document import MapDocument
from tededit.agent.authoring.water_profile import WaterProfile
from test_agent_compare_census import make_row
from test_agent_terrain_w7 import configured_game_root
from test_agent_relief_massifs import FELUCIA_PATCHES, FELUCIA_PLAYABLE_BOUNDS, FELUCIA_PROFILE

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

MAP_PATCHES = "10x10"
RIVER_TIER_PATCHES = "2x2"
RIVER_LOW_TIER_WORLD = 50.0
RIVER_HIGH_TIER_WORLD = 150.0
RIVER_TIER_POND_DEPTH_WORLD = 20.0
RIVER_LOW_TIER_COURSE_WORLD = ((0.0, 400.0), (1240.0, 400.0))
SHIPPED_SIDE_WORLD = 6200.0
SEEDS: tuple[int, ...] = (0, 1, 2)
ENDOR_MAP = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
TATOOINE_MAP = "DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"
MANDALORE_MAP = "DATA/ART/MAPS/_MP_LAND_MANDALORE.TED"
DAGOBAH_MAP = "DATA/ART/MAPS/_MP_LAND_DAGOBAH.TED"
FELUCIA_MAP = "DATA/ART/MAPS/_MP_LAND_FELUCIA.TED"
MUD_TEXTURE = "W_Mud00.tga"
SAND_TEXTURE = "W_Temperate_Sand00.tga"
SESSION_TEXTURES: tuple[str, ...] = ("W_GrndMoss00.tga", MUD_TEXTURE, SAND_TEXTURE)
# Shipped Endor as water_profile measures it (2026-11-11): 10 ponds over 1 ha in a 22.1 km2 playable area (a review
# twelve also counted two wet specks under 0.2 ha), 6.1-19.7 ha (p10-p90), 20 deep, shores 7.9 degrees (the ring's
# median, 2026-11-12); 16% of pond cells under 5 deep, Mud and Sand cover per 20-unit shore band and 74-92% of
# slope-Clear pond cells coded blocked per depth band (2026-11-18).
ENDOR_WATER = WaterProfile(pond_count_per_km2=0.4523, pond_area_hectares=(6.1, 19.7), pond_depth_world=20.2,
                           shore_slope_degrees=7.9, shore_slots=(MUD_TEXTURE, SAND_TEXTURE),
                           interior_pond_share=0.2, pond_bed_share=0.032, channel_width_world=None,
                           pond_shallow_share=0.161,
                           shore_cover=((MUD_TEXTURE, (0.478, 0.12, 0.016)), (SAND_TEXTURE, (0.088, 0.12, 0.087))),
                           wet_blocked_shares=(0.742, 0.866, 0.922))
ENDOR_POND_COUNT_RANGE: tuple[int, int] = (10, 12)
ENDOR_WATER_BED_SHARE = 0.032
GATE_FACTOR_RATIO = 1.3
MIN_POND_COUNT_RATIO = 0.5
# A circle's radii vary by 0; Endor's ponds wander by tens of percent around their centres.
MIN_OUTLINE_RADIUS_VARIATION_RATIO = 0.08
# New shores are soft away from existing massif flanks; each pond keeps a majority of gentle shore.
MAX_SHORE_SLOPE_DEGREES = 35.0
MIN_SOFT_SHORE_SHARE = 0.5
PLATE_SIDE_WORLD = 600.0
ROAD_WIDTH_WORLD = 60.0
ROAD_BEND_WORLD = 300.0
COPY_CORRELATION_TOLERANCE = 1e-6
# Shipped Endor's learned corridor width p50 (route_profile, test_agent_routes_layer's ENDOR_PURPOSE).
ENDOR_CORRIDOR_WIDTH_WORLD = 360.0
# Above a new map's flat ground at 0, so the default water floods it all.
FLOODING_TABLE_WORLD = 50.0
FELUCIA_WATER = WaterProfile(0.5781, (4.6, 38.7), 9.9609, 28.4852, (), 0.125, 0.0681, None)
MASSIF_POND_MIN_COUNT_RATIO = 0.75
# Safety can leave a reference-sized basin unfilled; catch the observed water collapse without forcing its area.
MASSIF_WATER_BED_FACTOR_RATIO = 2.0
SYNTHETIC_MASSIF_CENTRES_WORLD: tuple[float, ...] = (1600.0, 3100.0, 4600.0)
SYNTHETIC_MASSIF_RADIUS_WORLD = 400.0
SYNTHETIC_MASSIF_FLANK_WORLD = 150.0
SYNTHETIC_MASSIF_HEIGHT_WORLD = 180.0
SYNTHETIC_TILT_WORLD = 80.0
ACCESS_TEST_SHAPE: tuple[int, int] = (101, 151)
SMALL_HOLLOW_RADIUS_WORLD = 170.0
SMALL_HOLLOW_LARGE_POND_HECTARES = 40.0
SMALL_HOLLOW_MIN_POND_HECTARES = 4.6
# River water: the river sets its own table on a raised floor, so a table left at the new map's 0 is
# neither kept nor flooding.
RIVER_FLOOR_HEIGHT_WORLD = 60.0
RIVER_WIDTH_WORLD = 160.0
# Before an earlier run a 160-wide River stood about 256 wide in water; a wet River's water is now its declared width, so
# the tests that need that much water (a river share over Endor's, heaps levelled across the band, a bank widened
# onto the massif) declare it.
WIDE_RIVER_WIDTH_WORLD = 256.0
RIVER_EDGE_MARGIN_WORLD = 300.0
# an earlier forest test deepened its river carve to 150 and got 58-degree walls.
R47_RIVER_CARVE_DEPTH_WORLD = 150.0
# Ponds sunk after a river take flat ground for their own bowls and shores; an earlier run ponds under a hand-set table lost
# 0.29 of the playable area. Stopping at 0.017 of Endor's 0.032 pond share, seed 0 lost 0.072; sunk to the share
# it loses 0.133.
MAX_FLAT_SHARE_LOSS_AFTER_RIVER = 0.15
# an earlier run hand-set the table to -80 under a floor at 8.5. Under such a table capped hollows keep 0.75 of a flat map flat;
# uncapped ones tilted it to 0.55.
R47_TABLE_DROP_WORLD = 88.0
MIN_FLAT_SHARE_UNDER_R47_TABLE = 0.65
# A border this far under the flat floor stays dry under a River's table (at most one pond depth, 20.2, under the
# floor); a border past that floods however low the table goes.
BORDER_DROP_WITHIN_POND_DEPTH_WORLD = 10.0
BORDER_DROP_PAST_POND_DEPTH_WORLD = 40.0
# The rim rise test's play area: a plateau over the middle 53%, which a River along the middle line (its reach about
# 11% of the play area) leaves under half of the ground outside its channel; the stored limit sits half the plateau
# height over the rise before the River.
RIM_TEST_PLATEAU_SHARE = 0.53
RIM_TEST_PLATEAU_WORLD = 20.0
RIM_TEST_BORDER_RISE_WORLD = 50.0
RIM_TEST_LIMIT_PLATEAU_RATIO = 0.5
# r49b forest: the river held 4.1% of the map in water, the flood over the west border 3.2%.
R49B_RIVER_BED_SHARE = 0.041
R49B_BORDER_FLOOD_SHARE = 0.032
# An L-shaped channel at a diagonal heading, and a sine channel whose loops are shorter than any straight run.
DIAGONAL_HEADING_DEGREES = 37.0
LONG_LEG_WORLD = 1000.0
SHORT_LEG_WORLD = 400.0
# The reach is read on samples one STRAIGHT_REACH_SAMPLE_SPACING_WORLD apart, so its ends land within a sample or two.
REACH_SAMPLE_SLACK = 2.0
WAVE_LENGTH_WORLD = 500.0
WAVE_SWING_WORLD = 100.0
WAVE_SAMPLE_COUNT = 401

# Heaps for the River's evenness reading (test_agent_relief_w17's bumps): rough sinusoid bumps, well above the
# outcrop roughness threshold, in a band this far either side of carve_wet_river's line inside the inner third.
HEAP_BUMP_AMPLITUDE_WORLD = 40.0
HEAP_BUMP_WAVELENGTH_WORLD = 160.0
INNER_HEAP_HALF_WIDTH_WORLD = 300.0
# carve_path rounds its heap hectares to 0.1 and its evenness to 0.001.
REPORT_ROUNDING_HECTARES = 0.05
REPORT_ROUNDING_RATIO = 0.0005
# A rough massif north of the River, its foot inside the default bank's reach of the centreline: a plateau over a
# flank steeper than the bank limit, so the widened bank would grade it away.
MASSIF_FOOT_FROM_RIVER_WORLD = 100.0
MASSIF_DEPTH_WORLD = 1200.0
MASSIF_HALF_LENGTH_WORLD = 900.0
MASSIF_PLATEAU_WORLD = 100.0
MASSIF_FLANK_WIDTH_WORLD = 200.0
MASSIF_BUMP_AMPLITUDE_WORLD = 40.0
# The narrowed bank levels at most this share of the heap the widened bank levels.
MAX_NARROWED_HEAP_LOSS_RATIO = 0.5
# The top-up test fills the largest ponds this far over the table, enough to take the share under the reach ratio.
FILLED_POND_COUNT = 2
FILLED_POND_FREEBOARD_WORLD = 2.0
# Two causeways this far apart across the River close the reach between them into a short basin, as an earlier forest test's two
# bridge causeways did; each raises this wide a band back to the floor.
CAUSEWAY_GAP_WORLD = 600.0
CAUSEWAY_HALF_WIDTH_WORLD = 40.0
# Brief D: every generated pond stands at least half the learned depth at its median, and its share of cells
# under 5 deep exceeds the reference's by at most this much.
MIN_POND_MEDIAN_DEPTH_RATIO = 0.5
MAX_SHALLOW_SHARE_EXCESS = 0.15
# Pond cells at the first few distances a vertex grid puts from a shore, and how many lie at each.
BOWL_TEST_DISTANCES_WORLD: tuple[float, ...] = (20.0, 28.3, 40.0, 44.7, 56.6)
BOWL_TEST_CELL_COUNTS: tuple[int, ...] = (40, 30, 25, 20, 10)
BOWL_TEST_SHALLOW_SHARES: tuple[float, ...] = (0.1, 0.4, 0.75)
# Shore paint takes each band's learned share by count; slots competing for a band's cells lose a little.
SHORE_COVER_TOLERANCE_RATIO = 0.02
# Alderaan and Corellia leave most shallow water Clear.
SHALLOW_CLEAR_BLOCKED_SHARES: tuple[float, ...] = (0.29, 0.85, 0.92)


def make_layer_row(map_path: str, planet: str, water: WaterProfile) -> census.CensusRow:
    return make_row(map=map_path, planet=planet, size_world_units=[SHIPPED_SIDE_WORLD, SHIPPED_SIDE_WORLD],
                    layers=asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, water=water)))


SHIPPED_ROWS: list[census.CensusRow] = [
    make_layer_row(ENDOR_MAP, "Endor", ENDOR_WATER),
    make_layer_row(TATOOINE_MAP, "Tatooine", water_profile.DRY_WATER_PROFILE),
    make_layer_row(DAGOBAH_MAP, "Dagobah", ENDOR_WATER),
    make_layer_row(FELUCIA_MAP, "Felucia", ENDOR_WATER),
]


@pytest.fixture
def shipped_rows(monkeypatch: pytest.MonkeyPatch) -> list[census.CensusRow]:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: SHIPPED_ROWS)
    return SHIPPED_ROWS


def make_context(planet: str, game: headless.Game | None = None) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    document.set_field("map.planet_name", None, planet)
    for slot, name in enumerate(SESSION_TEXTURES):
        document.set_field("terrain.layer_color", {"slot": slot}, name)
    return AgentContext(document, game, headless.provider_for(document, game))


def make_relief_context(planet: str, seed: int, game: headless.Game | None = None) -> AgentContext:
    context: AgentContext = make_context(planet, game)
    run_tool(context, "shape_reference_relief", {"family": "temperate", "seed": seed})
    return context


def test_ponds_warn_when_no_team_markers_are_placed(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    assert any("no Team markers" in warning and "place the Team markers first" in warning
               for warning in result.data["warnings"])
    # The tool result must stay JSON-serializable with the new warning.
    json.dumps(result.data)


def _pond_masks(document: MapDocument) -> list[np.ndarray]:
    return [masking.polygon_plane(pond.outline_world, document.heights.shape)
            for pond in tools_water.read_recorded_ponds(document)]


@pytest.mark.parametrize("consumes_island", (False, True))
def test_pond_cannot_sever_a_neck_even_when_another_component_disappears(consumes_island: bool) -> None:
    passable: np.ndarray = np.zeros(ACCESS_TEST_SHAPE, dtype=bool)
    passable[20:80, 20:60] = True
    passable[20:80, 90:130] = True
    passable[45:55, 60:90] = True
    pond: np.ndarray = np.zeros(ACCESS_TEST_SHAPE, dtype=bool)
    pond[45:55, 70:80] = True
    if consumes_island:
        passable[:6, :6] = True
        pond[:6, :6] = True
    empty: np.ndarray = np.zeros(ACCESS_TEST_SHAPE, dtype=bool)
    distances: np.ndarray = np.full(ACCESS_TEST_SHAPE, np.inf)
    ground: tools_water.SiteGround = tools_water.SiteGround(
        passable, empty, distances, empty, ~empty, passable, distances)
    assert tools_water._is_severing(ground, pond, ())
    harmless: np.ndarray = np.zeros(ACCESS_TEST_SHAPE, dtype=bool)
    harmless[-1, -1] = True
    assert not tools_water._is_severing(ground, harmless, ())


def test_base_exit_exemption_removes_only_the_extra_leaf_band() -> None:
    passable: np.ndarray = np.zeros(ACCESS_TEST_SHAPE, dtype=bool)
    passable[20:80, 20:60] = True
    passable[20:80, 90:130] = True
    passable[45:47, 60:90] = True
    empty: np.ndarray = np.zeros(ACCESS_TEST_SHAPE, dtype=bool)
    distances: np.ndarray = np.full(ACCESS_TEST_SHAPE, np.inf)
    ground: tools_water.SiteGround = tools_water.SiteGround(
        passable, empty, distances, empty, ~empty, passable, distances, empty)
    pond: np.ndarray = empty.copy()
    pond[36, 75] = True
    assert not tools_water._is_severing(ground, pond, ())
    no_exemption: tools_water.SiteGround = tools_water.SiteGround(
        passable, empty, distances, empty, ~empty, passable, distances)
    assert tools_water._is_severing(no_exemption, pond, ())
    pond[44, 75] = True
    assert tools_water._is_severing(ground, pond, ())


def test_pond_count_on_tilted_synthetic_massif_ground(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(document.heights.shape) * shaping.CELL
    heights_world: np.ndarray = cols_world / SHIPPED_SIDE_WORLD * SYNTHETIC_TILT_WORLD
    heaps: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for centre_x in SYNTHETIC_MASSIF_CENTRES_WORLD:
        for centre_y in SYNTHETIC_MASSIF_CENTRES_WORLD:
            distance_world: np.ndarray = np.hypot(cols_world - centre_x, rows_world - centre_y)
            heaps |= distance_world <= SYNTHETIC_MASSIF_RADIUS_WORLD
            heights_world += SYNTHETIC_MASSIF_HEIGHT_WORLD * relief_raster.smoothstep(
                (SYNTHETIC_MASSIF_RADIUS_WORLD - distance_world) / SYNTHETIC_MASSIF_FLANK_WORLD)
    document.heights[:] = np.rint(heights_world / document.height_scale).astype(np.int16)
    tools_terrain.GENERATED_HEAP_CELLS[document] = heaps
    result = run_tool(context, "sink_ponds", {"seed": 0})
    assert result.data["pond_count"] >= result.data["requested_pond_count"] * MASSIF_POND_MIN_COUNT_RATIO
    for pond_mask in _pond_masks(document):
        assert not (pond_mask & heaps).any()
    assert all(gate["passed"] for gate in result.data["gates"].values())


@pytest.mark.parametrize("seed", (0, 1, 2, 3, 4))
def test_pond_count_on_felucia_profile_ground(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = MapDocument.new("land", patches=FELUCIA_PATCHES)
    document.set_playable_bounds(FELUCIA_PLAYABLE_BOUNDS)
    region: np.ndarray = census.build_relief_region(document)
    generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, FELUCIA_PROFILE, seed)
    document.heights[:] = np.rint(generated.heights_world / document.height_scale).astype(np.int16)
    tools_terrain.GENERATED_HEAP_CELLS[document] = generated.massif_mask
    learned: tools_water.LearnedWater = tools_water.LearnedWater(FELUCIA_WATER, "Felucia measured", None, None,
                                                                 FELUCIA_WATER.pond_bed_share, "Water")
    monkeypatch.setattr(tools_water, "read_learned_water", lambda _context, _arguments: learned)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    result = run_tool(context, "sink_ponds", {"seed": seed})
    assert result.data["pond_count"] >= result.data["requested_pond_count"] * MASSIF_POND_MIN_COUNT_RATIO
    assert result.data["gates"][census.POND_COUNT_METRIC]["passed"]
    assert (result.data["after"][census.WATER_BED_METRIC]
            >= FELUCIA_WATER.pond_bed_share / MASSIF_WATER_BED_FACTOR_RATIO), result.data["after"]


def test_missed_basin_reaches_a_fitting_size_in_a_small_hollow(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    region: np.ndarray = reference.build_playable_mask(document)
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(region.shape) * shaping.CELL
    centre: tuple[int, int] = (region.shape[0] // 2, region.shape[1] // 2)
    distance_world: np.ndarray = np.hypot(rows_world - centre[0] * shaping.CELL,
                                          cols_world - centre[1] * shaping.CELL)
    candidates: np.ndarray = np.zeros(region.shape, dtype=bool)
    candidates[centre] = True
    empty: np.ndarray = np.zeros(region.shape, dtype=bool)
    distances: np.ndarray = np.full(region.shape, np.inf)
    ground: tools_water.SiteGround = tools_water.SiteGround(
        candidates, empty, np.where(distance_world <= SMALL_HOLLOW_RADIUS_WORLD, np.inf, 0.0),
        empty, region, region, distances)
    monkeypatch.setattr(tools_water, "_find_site_ground", lambda *_arguments: ground)
    profile: WaterProfile = replace(
        ENDOR_WATER, pond_count_per_km2=0.01,
        pond_area_hectares=(SMALL_HOLLOW_MIN_POND_HECTARES, SMALL_HOLLOW_LARGE_POND_HECTARES),
        pond_bed_share=(SMALL_HOLLOW_LARGE_POND_HECTARES * water_profile.HECTARE_SQUARE_WORLD
                        / (document.heights.size * shaping.CELL ** 2)))
    requested: int = tools_water.count_requested_ponds(document, profile, region)
    plans: list[tools_water.PondPlan] = tools_water._plan_ponds(document, profile, profile.pond_bed_share, requested,
                                                                0.0, region, (), (), np.random.default_rng(0),
                                                                context.provider, 0.0).plans
    assert len(plans) == requested == 1
    assert not (plans[0].mask & (distance_world > SMALL_HOLLOW_RADIUS_WORLD)).any()


@pytest.mark.parametrize("seed", SEEDS)
def test_ponds_match_profile(shipped_rows: list[census.CensusRow], seed: int) -> None:
    context: AgentContext = make_relief_context("Endor", seed)
    document: MapDocument = context.document
    result = run_tool(context, "sink_ponds", {"seed": seed})
    assert result.data["profile_source"] == f"{layer_profiles.SOURCE_PLANET_REFERENCE} {ENDOR_MAP}"
    bed_share: float = reference.measure_water_bed_share(document)
    assert ENDOR_WATER_BED_SHARE / GATE_FACTOR_RATIO <= bed_share <= ENDOR_WATER_BED_SHARE * GATE_FACTOR_RATIO
    measured: WaterProfile = tools_water.measure_document_water(document)
    assert measured.pond_count_per_km2 >= ENDOR_WATER.pond_count_per_km2 * MIN_POND_COUNT_RATIO
    assert all(gate["passed"] for gate in result.data["gates"].values())
    assert result.data["shore_textures_painted"] == [MUD_TEXTURE, SAND_TEXTURE]
    assert document.history.entries()[0][-1] == "Agent: Sink ponds"


def test_ponds_keep_off_valley_floor(shipped_rows: list[census.CensusRow], monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic rows learn no purpose profile, so the learned water is given Endor's corridor width."""
    read_learned_water = tools_water.read_learned_water
    monkeypatch.setattr(tools_water, "read_learned_water", lambda context, arguments: replace(
        read_learned_water(context, arguments), corridor_width_world=ENDOR_CORRIDOR_WIDTH_WORLD))
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    document: MapDocument = context.document
    valley_floor: np.ndarray | None = tools_water._build_valley_floor(document, ENDOR_CORRIDOR_WIDTH_WORLD)
    assert valley_floor is not None and valley_floor.any()
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    assert result.data["pond_count"] > 0
    assert not any((mask & valley_floor).any() for mask in _pond_masks(document))
    empty: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    far_world: np.ndarray = np.full(document.heights.shape, np.inf)
    on_skeleton: np.ndarray = empty.copy()
    on_skeleton[tuple(np.argwhere(tools_terrain.read_generated_valley_skeleton(document))[0])] = True
    ground: tools_water.SiteGround = tools_water.SiteGround(
        on_skeleton, empty, far_world, empty, ~empty, ~empty, far_world, valley_floor=valley_floor)
    assert tools_water._find_rejecting_mask(ground, on_skeleton, far_world) == tools_water.LOST_TO_VALLEY_FLOOR


def test_one_undo_entry_records_and_paints(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    heights_before: np.ndarray = document.heights.copy()
    layers_before: np.ndarray = document.layers.copy()
    entries_before: tuple[str, ...] = document.history.entries()[0]
    run_tool(context, "sink_ponds", {})
    assert document.history.entries() == ((*entries_before, "Agent: Sink ponds"), ())
    ponds: tuple[tools_water.RecordedPond, ...] = tools_water.read_recorded_ponds(document)
    assert ponds
    mud_slot: int = SESSION_TEXTURES.index(MUD_TEXTURE)
    for mask in _pond_masks(document):
        assert np.mean(document.layers[mask] == mud_slot) > 0.9
    keep_off: np.ndarray = tools_water.rasterize_pond_keep_off(document)
    assert all(keep_off[mask].all() for mask in _pond_masks(document))
    assert keep_off.sum() > sum(mask.sum() for mask in _pond_masks(document))
    assert document.undo()
    np.testing.assert_array_equal(document.heights, heights_before)
    np.testing.assert_array_equal(document.layers, layers_before)
    assert tools_water.read_recorded_ponds(document) == ()


def test_ponds_are_irregular_basins_with_soft_shores(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    document: MapDocument = context.document
    before_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    before_slopes: np.ndarray = relief_raster.measure_slope_degrees(before_world)
    run_tool(context, "sink_ponds", {})
    for pond in tools_water.read_recorded_ponds(document):
        radii: np.ndarray = np.asarray([math.dist(point, pond.centre_world) for point in pond.outline_world])
        assert radii.std() / radii.mean() > MIN_OUTLINE_RADIUS_VARIATION_RATIO
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    ponds: np.ndarray = np.logical_or.reduce(_pond_masks(document))
    shore: np.ndarray = ~ponds & (relief_raster.measure_distance_cells(ponds) * shaping.CELL
                                  <= water_profile.SHORE_RING_WORLD)
    slopes: np.ndarray = relief_raster.measure_slope_degrees(heights_world)
    old_cliff_distance_world: np.ndarray = relief_raster.measure_distance_cells(
        before_slopes >= MAX_SHORE_SLOPE_DEGREES) * shaping.CELL
    # A dry massif flank may border a basin, as in the learned shores. Carving must not create a cliff elsewhere.
    new_shore: np.ndarray = shore & (old_cliff_distance_world > water_profile.SHORE_RING_WORLD)
    assert slopes[new_shore].max() < MAX_SHORE_SLOPE_DEGREES
    for pond_mask in _pond_masks(document):
        pond_shore: np.ndarray = ~ponds & (relief_raster.measure_distance_cells(pond_mask) * shaping.CELL
                                          <= water_profile.SHORE_RING_WORLD)
        assert np.mean(slopes[pond_shore] < MAX_SHORE_SLOPE_DEGREES) >= MIN_SOFT_SHORE_SHARE


def test_sink_ponds_reaches_reference_share(shipped_rows: list[census.CensusRow]) -> None:
    """an earlier forest test stopped at 0.0274 of Endor's 0.032; a rerun at the share sinks nothing and keeps the records."""
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    pond_share: float = tools_water.measure_pond_share_outside_rivers(context.document)
    assert pond_share >= ENDOR_WATER.pond_bed_share * tools_water.POND_SHARE_REACHED_RATIO, result.data
    assert result.data["pond_share_outside_rivers"] == round(pond_share, 4)
    recorded: tuple[tools_water.RecordedPond, ...] = tools_water.read_recorded_ponds(context.document)
    rerun: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[1]})
    assert rerun.data["pond_count"] == 0
    assert rerun.summary.startswith("No ponds sunk")
    assert tools_water.read_recorded_ponds(context.document) == recorded


def fill_pond(document: MapDocument, pond: tools_water.RecordedPond) -> None:
    """Raise the pond's outline, grown by its shore ring, over the water table, as a plate or smoothing over it did."""
    level_world: float | None = reference.read_water_level_world(document)
    assert level_world is not None
    outline: np.ndarray = masking.polygon_plane(pond.outline_world, document.heights.shape)
    filled: np.ndarray = relief_raster.measure_distance_cells(outline) * shaping.CELL <= water_profile.SHORE_RING_WORLD
    dry_height: int = math.ceil((level_world + FILLED_POND_FREEBOARD_WORLD) / document.height_scale)
    document.heights[filled] = np.maximum(document.heights[filled], dry_height)


def test_sink_ponds_again_tops_up_after_edits(shipped_rows: list[census.CensusRow]) -> None:
    """base plates and a whole-map smooth took the ponds from 0.0274 to 0.0235; a second sink_ponds tops
    them up with new ponds and keeps the old ones recorded."""
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    document: MapDocument = context.document
    run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    recorded: tuple[tools_water.RecordedPond, ...] = tools_water.read_recorded_ponds(document)
    for pond in sorted(recorded, key=lambda pond: pond.area_hectares, reverse=True)[:FILLED_POND_COUNT]:
        fill_pond(document, pond)
    assert not tools_water.is_pond_share_reached(tools_water.measure_pond_share_outside_rivers(document),
                                                 ENDOR_WATER.pond_bed_share)
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[1]})
    assert result.data["pond_count"] > 0
    topped_up: tuple[tools_water.RecordedPond, ...] = tools_water.read_recorded_ponds(document)
    assert topped_up[:len(recorded)] == recorded
    assert len(topped_up) == len(recorded) + result.data["pond_count"]
    assert tools_water.is_pond_share_reached(tools_water.measure_pond_share_outside_rivers(document),
                                             ENDOR_WATER.pond_bed_share), result.data


def test_dry_reference_sinks_nothing(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_context("Tatooine")
    heights_before: np.ndarray = context.document.heights.copy()
    result = run_tool(context, "sink_ponds", {})
    assert result.data["pond_count"] == 0
    assert "has no ponds" in result.summary
    np.testing.assert_array_equal(context.document.heights, heights_before)
    assert tools_water.read_recorded_ponds(context.document) == ()


@pytest.mark.parametrize(("planet", "arguments"), [("Tatooine", {}), ("Ord Mantell", {"family": "arid"})])
def test_dry_target_leaves_no_visible_water(shipped_rows: list[census.CensusRow], planet: str,
                                            arguments: dict[str, Any]) -> None:
    """A new map renders water; over a dry reference or a dry family median its table must not flood low relief
    (the arid layer replay ended at water bed share 0.62)."""
    context: AgentContext = make_context(planet)
    document: MapDocument = context.document
    document.set_field("terrain.water_table_height", None, FLOODING_TABLE_WORLD)
    assert reference.measure_water_bed_share(document) > 0
    heights_before: np.ndarray = document.heights.copy()
    result = run_tool(context, "sink_ponds", arguments)
    assert result.data["water_table"] == tools_water.TABLE_TURNED_OFF
    assert reference.read_water_level_world(document) is None
    assert reference.measure_water_bed_share(document) == 0.0
    np.testing.assert_array_equal(document.heights, heights_before)
    assert document.undo()
    assert reference.measure_water_bed_share(document) > 0


def test_dry_target_keeps_a_river_table(shipped_rows: list[census.CensusRow],
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Arid rivers are dry beds with no River track, so a stored River channel stands in for a mod's wet one."""
    context: AgentContext = make_context("Tatooine")
    document: MapDocument = context.document
    document.set_field("terrain.water_table_height", None, FLOODING_TABLE_WORLD)
    monkeypatch.setattr(tools_water, "_has_river_channels", lambda _document: True)
    result = run_tool(context, "sink_ponds", {})
    assert result.data["water_table"] == tools_water.TABLE_KEPT
    assert reference.read_water_level_world(document) == FLOODING_TABLE_WORLD


def test_has_river_channels_ignores_draped_streams() -> None:
    document: MapDocument = make_context("Tatooine").document
    recipe: paths.Recipe = paths.Recipe(track=paths.RIVER_TRACK, passability=census.DRAPED_STREAM_PASSABILITY)
    stream: paths.StoredPath = paths.StoredPath("Draped stream", (), recipe)
    document.set_sidecar(replace(document.sidecar, paths=(stream,)), label="Record draped stream")
    assert not tools_water._has_river_channels(document)


def test_family_fallback_without_reference(shipped_rows: list[census.CensusRow]) -> None:
    swamp: AgentContext = make_context("Ord Mantell")
    swamp_result = run_tool(swamp, "sink_ponds", {"family": "swamp"})
    assert swamp_result.data["profile_source"] == "family swamp (2 maps)"
    assert swamp_result.data["pond_count"] > 0
    assert "max_reference_correlation" not in swamp_result.data
    arid: AgentContext = make_context("Ord Mantell")
    arid_result = run_tool(arid, "sink_ponds", {"family": "arid"})
    assert arid_result.data["profile_source"].startswith("family arid")
    assert arid_result.data["pond_count"] == 0


def test_water_table_is_set_when_water_does_not_render(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    document.set_field("terrain.water_render_mode", None, "None")
    result = run_tool(context, "sink_ponds", {})
    assert result.data["water_table"] == tools_water.TABLE_SET
    level_world: float | None = reference.read_water_level_world(document)
    assert level_world is not None and level_world < 0
    assert reference.measure_water_bed_share(document) > 0


def test_ponds_avoid_plates_and_corridors(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    (min_x, min_y), (max_x, max_y) = document.playable_bounds()
    middle_x: float = (min_x + max_x) / 2
    middle_y: float = (min_y + max_y) / 2
    plate: tuple[tuple[float, float], ...] = (
        (middle_x - PLATE_SIDE_WORLD / 2, middle_y - PLATE_SIDE_WORLD / 2),
        (middle_x + PLATE_SIDE_WORLD / 2, middle_y - PLATE_SIDE_WORLD / 2),
        (middle_x + PLATE_SIDE_WORLD / 2, middle_y + PLATE_SIDE_WORLD / 2),
        (middle_x - PLATE_SIDE_WORLD / 2, middle_y + PLATE_SIDE_WORLD / 2))
    tools_paint.record_base_plate_area(document, plate)
    road_y: float = middle_y + PLATE_SIDE_WORLD
    run_tool(context, "carve_path", {"recipe": "Path carve", "width": ROAD_WIDTH_WORLD, "points": [
        [min_x, road_y], [middle_x, road_y + ROAD_BEND_WORLD], [max_x, road_y]]})
    kept: np.ndarray = tools_paint.protected_plate_mask(document) | census.rasterize_path_corridors(document)
    kept_heights: np.ndarray = document.heights[kept].copy()
    run_tool(context, "sink_ponds", {})
    near_kept: np.ndarray = relief_raster.measure_distance_cells(kept) * shaping.CELL < tools_water.POND_CLEARANCE_WORLD
    for mask in _pond_masks(document):
        assert not (mask & near_kept).any()
    np.testing.assert_array_equal(document.heights[kept], kept_heights)


def test_layout_correlation_catches_turned_copies(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_context("Endor")
    run_tool(context, "sink_ponds", {})
    depth_world: np.ndarray = tools_water.measure_depth_below_table_world(context.document)
    region: np.ndarray = reference.build_playable_mask(context.document)
    turned_copy: np.ndarray = np.rot90(depth_world)[:, ::-1]
    assert tools_water.measure_layout_correlation(turned_copy, np.rot90(region)[:, ::-1], depth_world,
                                                  region) == pytest.approx(1.0, abs=COPY_CORRELATION_TOLERANCE)
    other: AgentContext = make_context("Endor")
    run_tool(other, "sink_ponds", {"seed": 1})
    assert tools_water.measure_layout_correlation(tools_water.measure_depth_below_table_world(other.document),
                                                  region, depth_world, region) < relief_profile.NOVELTY_MAX_CORRELATION


def test_recorded_ponds_survive_json_and_layers_round_trip() -> None:
    row: dict[str, Any] = json.loads(json.dumps({"layers": asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP,
                                                                                water=ENDOR_WATER))}))
    assert layer_profiles.read_row_layers(row) == LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, water=ENDOR_WATER)


def _list_departing_metrics(comparison: census.CensusComparison) -> list[str]:
    return [item["metric"] for item in (*comparison["far_outside_iqr"], *comparison["near_outside_iqr"])]


def test_census_asks_for_ponds_only_against_a_pond_reference() -> None:
    dry_session: census.CensusRow = make_layer_row("session", "Endor", water_profile.DRY_WATER_PROFILE)
    against_endor: census.CensusComparison = census.compare_rows(dry_session, SHIPPED_ROWS, {})
    assert census.POND_COUNT_METRIC in _list_departing_metrics(against_endor)
    assert against_endor["metrics"][census.POND_COUNT_METRIC]["verdict"] == "below"
    dry_tatooine: census.CensusRow = make_layer_row("session", "Tatooine", water_profile.DRY_WATER_PROFILE)
    against_tatooine: census.CensusComparison = census.compare_rows(dry_tatooine, SHIPPED_ROWS, {})
    assert census.POND_COUNT_METRIC not in _list_departing_metrics(against_tatooine)
    assert against_tatooine["metrics"][census.POND_COUNT_METRIC]["verdict"] == "descriptive"


def raise_flat_floor(document: MapDocument, tilt_world: float = 0.0) -> None:
    """Flat ground at RIVER_FLOOR_HEIGHT_WORLD, tilted by tilt_world from the west edge to the east edge."""
    cols_world: np.ndarray = np.indices(document.heights.shape)[1] * shaping.CELL
    side_world: float = (document.width - 1) * shaping.CELL
    heights_world: np.ndarray = RIVER_FLOOR_HEIGHT_WORLD + cols_world / side_world * tilt_world
    document.heights[:] = np.rint(heights_world / document.height_scale).astype(np.int16)


def carve_wet_river(context: AgentContext, **overrides: float) -> ToolResult:
    """A straight west-east River across the middle of the map."""
    side_world: float = (context.document.width - 1) * shaping.CELL
    points: list[list[float]] = [[RIVER_EDGE_MARGIN_WORLD, side_world / 2],
                                 [side_world - RIVER_EDGE_MARGIN_WORLD, side_world / 2]]
    return run_tool(context, "carve_path", {"recipe": "River", "points": points, "texture_slot": 0,
                                            "width": RIVER_WIDTH_WORLD, "meander": 0, **overrides})


def measure_floor_world(document: MapDocument) -> float:
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return relief_profile.measure_floor_height_world(heights_world, reference.build_playable_mask(document))


def test_river_sets_table_at_floor_freeboard(shipped_rows: list[census.CensusRow]) -> None:
    """the new map's table stood 50 over a floor at 8.5, so its river had no water level of its own."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_flat_floor(document)
    table_before_world: float | None = reference.read_water_level_world(document)
    floor_world: float = measure_floor_world(document)
    result: ToolResult = carve_wet_river(context)
    table_world: float | None = reference.read_water_level_world(document)
    assert table_world == math.floor(floor_world - tools_water.POND_TABLE_FREEBOARD_WORLD)
    assert result.data["water_table_world"] == table_world
    bed_world: float = float(document.heights.min()) * document.height_scale
    assert bed_world == pytest.approx(table_world - ENDOR_WATER.pond_depth_world, abs=document.height_scale)
    assert document.undo()
    assert reference.read_water_level_world(document) == table_before_world


def test_river_refuses_a_carve_that_needs_a_table_under_the_floor(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_context("Endor")
    raise_flat_floor(context.document)
    heights_before: np.ndarray = context.document.heights.copy()
    with pytest.raises(AgentToolError, match="more than one pond depth.*Omit carve_depth"):
        carve_wet_river(context, carve_depth=R47_RIVER_CARVE_DEPTH_WORLD)
    np.testing.assert_array_equal(context.document.heights, heights_before)


def test_river_banks_stay_under_pond_bank_limit(shipped_rows: list[census.CensusRow]) -> None:
    """The level bed cuts deeper where the ground rises along the course; the bank widens to keep its walls gentle."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_flat_floor(document, SYNTHETIC_TILT_WORLD)
    heights_before: np.ndarray = document.heights.copy()
    result: ToolResult = carve_wet_river(context)
    changed: np.ndarray = document.heights != heights_before
    wall_slope_degrees: float = float(np.percentile(slope_rule.slope_plane(document.heights)[changed],
                                                    tools_terrain.RIVER_WALL_SLOPE_PERCENTILE))
    assert result.data["wall_slope_degrees"] <= tools_water.MAX_BANK_SLOPE_DEGREES
    assert wall_slope_degrees <= tools_water.MAX_BANK_SLOPE_DEGREES
    assert not any("River walls" in warning for warning in result.data.get("warnings", []))


def test_ponds_after_river_keep_flat_share(shipped_rows: list[census.CensusRow]) -> None:
    """ponds under a hand-set table 88 below the floor dropped the flat share from 0.38 to 0.09. Ponds
    after a River sink Endor's own pond share under the River's table."""
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    river: ToolResult = carve_wet_river(context)
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    assert result.data["water_table"] == tools_water.TABLE_KEPT
    assert result.data["water_table_world"] == river.data["water_table_world"]
    assert result.data["pond_count"] > 0
    flat_before: float = result.data["before"][tools_water.FLAT_SHARE_METRIC]
    flat_after: float = result.data["after"][tools_water.FLAT_SHARE_METRIC]
    assert flat_after >= flat_before - MAX_FLAT_SHARE_LOSS_AFTER_RIVER


def test_sink_ponds_budget_ignores_river_channel(shipped_rows: list[census.CensusRow]) -> None:
    """r49b forest: sink_ponds charged a river holding 4.1% of the map to Endor's 4.2% water share and sank no pond in
    four calls. The ponds now get the reference's own pond layer, less only water already standing in ponds; on a
    flat floor nothing floods beside the river, so the gate judging the water outside its channel passes too."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_flat_floor(document)
    carve_wet_river(context, width=WIDE_RIVER_WIDTH_WORLD)
    assert reference.measure_water_bed_share(document) > ENDOR_WATER_BED_SHARE
    existing_pond_share: float = tools_water.measure_pond_share_outside_rivers(document)
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    assert result.data["existing_pond_bed_share"] == round(existing_pond_share, 4)
    assert result.data["pond_bed_share_budget"] == round(ENDOR_WATER.pond_bed_share - existing_pond_share, 4)
    assert result.data["pond_count"] >= ENDOR_WATER.pond_count_per_km2 * MIN_POND_COUNT_RATIO
    assert result.data["gates"][census.WATER_BED_METRIC]["passed"], result.data["gates"]
    assert result.data["gates"][census.POND_COUNT_METRIC]["passed"], result.data["gates"]


def test_sink_ponds_ignores_river_reach_between_causeways(shipped_rows: list[census.CensusRow]) -> None:
    """a reach closed between two causeways read as 0.0033 of pond and came off the ponds' budget."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_flat_floor(document)
    carve_wet_river(context)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    cols_world: np.ndarray = np.indices(document.heights.shape)[1] * shaping.CELL
    middle_world: float = (document.width - 1) * shaping.CELL / 2
    for causeway_x_world in (middle_world - CAUSEWAY_GAP_WORLD / 2, middle_world + CAUSEWAY_GAP_WORLD / 2):
        causeway: np.ndarray = np.abs(cols_world - causeway_x_world) <= CAUSEWAY_HALF_WIDTH_WORLD
        heights_world[causeway] = np.maximum(heights_world[causeway], RIVER_FLOOR_HEIGHT_WORLD)
    document.heights[:] = np.rint(heights_world / document.height_scale).astype(np.int16)
    assert tools_water.measure_document_water(document).pond_bed_share > 0.0
    assert tools_water.measure_pond_share_outside_rivers(document) == 0.0
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    assert result.data["existing_pond_bed_share"] == 0.0
    assert result.data["pond_bed_share_budget"] == round(ENDOR_WATER.pond_bed_share, 4)


def lower_border(document: MapDocument, drop_world: float) -> None:
    """The ground outside the playable area drop_world under the flat floor, as shape_reference_relief left r49b's
    border at 0 under a play floor at 13.5."""
    border: np.ndarray = ~reference.build_playable_mask(document)
    border_world: float = RIVER_FLOOR_HEIGHT_WORLD - drop_world
    document.heights[border] = np.int16(round(border_world / document.height_scale))


def test_river_table_stays_under_border_ground(shipped_rows: list[census.CensusRow]) -> None:
    """r49b forest: the table read playable ground only and stood 2.0 over a border at 0, a 75.6 ha flood sheet."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_flat_floor(document)
    lower_border(document, BORDER_DROP_WITHIN_POND_DEPTH_WORLD)
    border_world: float = RIVER_FLOOR_HEIGHT_WORLD - BORDER_DROP_WITHIN_POND_DEPTH_WORLD
    result: ToolResult = carve_wet_river(context)
    assert result.data["water_table_world"] < border_world
    assert not any("floods" in warning for warning in result.data.get("warnings", []))


def test_river_warns_on_flooded_border(shipped_rows: list[census.CensusRow]) -> None:
    """A border lower than one pond depth under the floor cannot stay dry under the lowest table allowed: say so."""
    context: AgentContext = make_context("Endor")
    raise_flat_floor(context.document)
    lower_border(context.document, BORDER_DROP_PAST_POND_DEPTH_WORLD)
    result: ToolResult = carve_wet_river(context)
    assert any("floods" in warning and "outside the playable area" in warning
               for warning in result.data.get("warnings", [])), result.data


def raise_central_plateau(document: MapDocument) -> None:
    """The RIM_TEST_PLATEAU_SHARE of the play area nearest its west-east middle line raised RIM_TEST_PLATEAU_WORLD over
    the flat floor, so the play median stands on the plateau, and the border raised RIM_TEST_BORDER_RISE_WORLD."""
    play: np.ndarray = reference.build_playable_mask(document)
    rows_world: np.ndarray = np.indices(document.heights.shape)[0] * shaping.CELL
    middle_offset_world: np.ndarray = np.abs(rows_world - (document.heights.shape[0] - 1) * shaping.CELL / 2)
    plateau_half_world: float = float(np.quantile(middle_offset_world[play], RIM_TEST_PLATEAU_SHARE))
    floor_world: np.ndarray = np.where(play & (middle_offset_world <= plateau_half_world),
                                       RIVER_FLOOR_HEIGHT_WORLD + RIM_TEST_PLATEAU_WORLD, RIVER_FLOOR_HEIGHT_WORLD)
    floor_world = np.where(play, floor_world, RIVER_FLOOR_HEIGHT_WORLD + RIM_TEST_BORDER_RISE_WORLD)
    document.heights[:] = np.rint(floor_world / document.height_scale).astype(np.int16)


def test_river_warns_when_rim_rise_leaves_range(shipped_rows: list[census.CensusRow]) -> None:
    """ponds and the River took the play median 7.1 -> 3.3 and the rim rise past its reference limit, and
    no water tool said so. A River through the plateau the median stands on leaves the low ground the majority outside
    its channel, so the rise climbs past the limit frame_map stored."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_central_plateau(document)
    rise_before_world: float = census.measure_rim_rise_world_units(document)
    limit_world: float = rise_before_world + RIM_TEST_PLATEAU_WORLD * RIM_TEST_LIMIT_PLATEAU_RATIO
    extra: dict[str, str] = {**dict(document.sidecar.extra), census.RIM_RISE_LIMIT_SIDECAR_KEY: repr(limit_world)}
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Rim rise limit")
    result: ToolResult = carve_wet_river(context)
    assert census.measure_rim_rise_world_units(document) > limit_world
    assert any(f"raised {census.RIM_RISE_METRIC}" in warning and "frame_map" in warning
               for warning in result.data.get("warnings", [])), result.data


def test_water_gate_judges_ponds_apart_from_stored_river(monkeypatch: pytest.MonkeyPatch) -> None:
    """r49b forest: Endor's ponds and a requested river could not both pass the 4.2% water cap. With a River stored,
    the gate judges the water outside its channel and reports the channel apart."""
    reference_row: census.CensusRow = make_layer_row(ENDOR_MAP, "Endor", ENDOR_WATER)
    current: census.CensusRow = make_layer_row("session", "Endor", ENDOR_WATER)
    monkeypatch.setattr(census, "measure_row", lambda row: {census.WATER_BED_METRIC: ENDOR_WATER_BED_SHARE})

    def judge(water_share: float, channel_share: float | None) -> list[str]:
        metrics: dict[str, census.MetricComparison] = {census.WATER_BED_METRIC: dict(
            value=water_share, p25=None, p50=None, p75=None, verdict=None, comparison_count=0)}
        if channel_share is not None:
            metrics[census.CHANNEL_BED_METRIC] = dict(value=channel_share, p25=None, p50=None, p75=None,
                                                      verdict="descriptive", comparison_count=0)
        departures: list[census.MetricDeparture] = []
        census._apply_planet_reference(current, [reference_row], None, metrics, departures)
        return [item["metric"] for item in departures]

    with_river_share: float = ENDOR_WATER_BED_SHARE + R49B_RIVER_BED_SHARE
    assert judge(with_river_share, None) == [census.WATER_BED_METRIC]
    assert judge(with_river_share, R49B_RIVER_BED_SHARE) == []
    flooded_share: float = with_river_share + R49B_BORDER_FLOOD_SHARE
    assert judge(flooded_share, R49B_RIVER_BED_SHARE) == [census.WATER_BED_METRIC]


def test_channel_bed_share_measures_only_a_stored_river(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_context("Endor")
    raise_flat_floor(context.document)
    assert census.measure_river_channel_bed_share(context.document) == {}
    carve_wet_river(context)
    channel_share: float = census.measure_river_channel_bed_share(context.document)[census.CHANNEL_BED_METRIC]
    assert 0.0 < channel_share <= reference.measure_water_bed_share(context.document)


def test_ponds_under_a_table_far_below_dig_no_deeper_hollows_than_ponds(shipped_rows: list[census.CensusRow]) -> None:
    """ponds at a table 88 under the floor changed 74,366 vertices through their hollows."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_flat_floor(document, SYNTHETIC_TILT_WORLD)
    document.set_field("terrain.water_table_height", None, RIVER_FLOOR_HEIGHT_WORLD - R47_TABLE_DROP_WORLD)
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    assert result.data["pond_count"] > 0
    assert result.data["after"][tools_water.FLAT_SHARE_METRIC] >= MIN_FLAT_SHARE_UNDER_R47_TABLE


def test_river_floor_datum_unchanged_by_frame(shipped_rows: list[census.CensusRow]) -> None:
    """the first frame moved the floor datum 14.0 -> 66.9, and the default River was then refused."""
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    document: MapDocument = context.document
    floor_before_world: float = tools_water.plan_river_water(document, ENDOR_WATER.pond_depth_world, None).floor_world
    raw_floor_before_world: float = measure_floor_world(document)
    framed: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": SEEDS[0]})
    assert framed.data["hill_vertices_in_play_area"] + framed.data["spur_vertices_in_play_area"] > 0
    assert measure_floor_world(document) != raw_floor_before_world
    assert tools_water.plan_river_water(document, ENDOR_WATER.pond_depth_world, None).floor_world == floor_before_world


def test_river_table_uses_course_ground_on_lower_tier() -> None:
    document: MapDocument = MapDocument.new("land", patches=RIVER_TIER_PATCHES)
    rows_world: np.ndarray = np.arange(document.heights.shape[0]) * shaping.CELL
    low_tier: np.ndarray = rows_world <= RIVER_LOW_TIER_COURSE_WORLD[0][1]
    levels_world: np.ndarray = np.where(low_tier, RIVER_LOW_TIER_WORLD, RIVER_HIGH_TIER_WORLD)
    levels: np.ndarray = np.rint(levels_world[:, None] / document.height_scale)
    heights: np.ndarray = np.broadcast_to(levels, document.heights.shape).astype(document.heights.dtype)
    document._apply_plane("heights", slice(None), slice(None), heights, label="Test river tiers")

    map_water: tools_water.RiverWater = tools_water.plan_river_water(document, RIVER_TIER_POND_DEPTH_WORLD, None)
    course_water: tools_water.RiverWater = tools_water.plan_river_water(
        document, RIVER_TIER_POND_DEPTH_WORLD, None, course_points=RIVER_LOW_TIER_COURSE_WORLD)

    assert map_water.floor_world == pytest.approx(RIVER_HIGH_TIER_WORLD, abs=document.height_scale)
    assert course_water.floor_world == pytest.approx(RIVER_LOW_TIER_WORLD, abs=document.height_scale)
    assert course_water.table_world == pytest.approx(
        course_water.floor_world - RIVER_TIER_POND_DEPTH_WORLD, abs=1.0)


def measure_world(document: MapDocument) -> np.ndarray:
    return document.heights.astype(np.float64) * document.height_scale


def build_heap_bumps_world(shape: tuple[int, int], amplitude_world: float) -> np.ndarray:
    """Rough bumps all above the ground they stand on (a dip under the floor would move the River's table)."""
    radians_per_cell: float = 2 * np.pi * shaping.CELL / HEAP_BUMP_WAVELENGTH_WORLD
    grid_rows: np.ndarray
    grid_cols: np.ndarray
    grid_rows, grid_cols = np.indices(shape)
    return amplitude_world * np.abs(np.sin(grid_rows * radians_per_cell) * np.sin(grid_cols * radians_per_cell))


def raise_heaps_across_river(document: MapDocument) -> None:
    """The flat floor with heaps in a band across the middle of the play area, where carve_wet_river runs, and over
    its outer third, so the relief evenness reads the middle's heaps against the rim's."""
    raise_flat_floor(document)
    playable: np.ndarray = reference.build_playable_mask(document)
    radius_ratio: np.ndarray = relief_profile.measure_centre_radius_ratio(playable)
    side_world: float = (document.width - 1) * shaping.CELL
    rows_world: np.ndarray = np.indices(document.heights.shape)[0] * shaping.CELL
    is_river_band: np.ndarray = np.abs(rows_world - side_world / 2) <= INNER_HEAP_HALF_WIDTH_WORLD
    inner: np.ndarray = playable & (radius_ratio < census.RELIEF_EVENNESS_INNER_MAX_RADIUS_RATIO) & is_river_band
    outer: np.ndarray = playable & (radius_ratio >= census.RELIEF_EVENNESS_OUTER_MIN_RADIUS_RATIO)
    bumps_world: np.ndarray = build_heap_bumps_world(document.heights.shape, HEAP_BUMP_AMPLITUDE_WORLD)
    heights_world: np.ndarray = measure_world(document) + np.where(inner | outer, bumps_world, 0.0)
    document.heights[:] = np.rint(heights_world / document.height_scale).astype(np.int16)


def raise_massif_beside_river(document: MapDocument) -> None:
    """The flat floor with one rough massif north of carve_wet_river's line: a plateau over a steep flank, its foot
    MASSIF_FOOT_FROM_RIVER_WORLD from the River's centreline."""
    raise_flat_floor(document)
    side_world: float = (document.width - 1) * shaping.CELL
    grid_rows: np.ndarray
    grid_cols: np.ndarray
    grid_rows, grid_cols = np.indices(document.heights.shape)
    rows_world: np.ndarray = grid_rows * shaping.CELL
    cols_world: np.ndarray = grid_cols * shaping.CELL
    foot_world: float = side_world / 2 + MASSIF_FOOT_FROM_RIVER_WORLD
    footprint: np.ndarray = ((rows_world >= foot_world) & (rows_world <= foot_world + MASSIF_DEPTH_WORLD)
                             & (np.abs(cols_world - side_world / 2) <= MASSIF_HALF_LENGTH_WORLD))
    inset_world: np.ndarray = relief_raster.measure_distance_cells(~footprint) * shaping.CELL
    plateau_world: np.ndarray = MASSIF_PLATEAU_WORLD * relief_raster.smoothstep(
        np.clip(inset_world / MASSIF_FLANK_WIDTH_WORLD, 0.0, 1.0))
    bumps_world: np.ndarray = build_heap_bumps_world(document.heights.shape, MASSIF_BUMP_AMPLITUDE_WORLD)
    heights_world: np.ndarray = measure_world(document) + np.where(footprint, plateau_world + bumps_world, 0.0)
    document.heights[:] = np.rint(heights_world / document.height_scale).astype(np.int16)


def find_playable_heaps(document: MapDocument) -> np.ndarray:
    return relief_profile.find_outcrops(measure_world(document), reference.build_playable_mask(document))


def measure_levelled_heap_hectares(heaps_before: np.ndarray, document: MapDocument) -> float:
    levelled: np.ndarray = heaps_before & ~find_playable_heaps(document)
    return float(levelled.sum()) * shaping.CELL ** 2 / reference.HECTARE_SQUARE_WORLD_UNITS


def test_river_reports_heap_loss_and_evenness(shipped_rows: list[census.CensusRow]) -> None:
    """the River's graded corridor levelled 62 ha of the middle's heaps and took the inner third's heap
    share from 0.165 to 0.067, and carve_path said nothing about it."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_heaps_across_river(document)
    heaps_before: np.ndarray = find_playable_heaps(document)
    evenness_before: float | None = census.measure_relief_evenness_ratio(document)
    result: ToolResult = carve_wet_river(context)
    evenness_after: float | None = census.measure_relief_evenness_ratio(document)
    assert evenness_before is not None and evenness_after is not None
    levelled_hectares: float = measure_levelled_heap_hectares(heaps_before, document)
    assert levelled_hectares > 0.0
    assert result.data["heap_levelled_hectares"] == pytest.approx(levelled_hectares, abs=REPORT_ROUNDING_HECTARES)
    assert result.data["relief_evenness_before"] == pytest.approx(evenness_before, abs=REPORT_ROUNDING_RATIO)
    assert result.data["relief_evenness_after"] == pytest.approx(evenness_after, abs=REPORT_ROUNDING_RATIO)
    assert evenness_after < evenness_before
    # The synthetic rows hold no measured terrain, so there is no evenness band to warn against.
    assert not any("relief evenness" in warning for warning in result.data.get("warnings", []))


def test_river_warns_when_evenness_leaves_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the reference's evenness equal to the map's before the carve, a River through the middle's heaps takes it
    under the reference's band: carve_path names the band and the heap it levelled."""
    context: AgentContext = make_context("Endor")
    document: MapDocument = context.document
    raise_heaps_across_river(document)
    evenness_before: float | None = census.measure_relief_evenness_ratio(document)
    assert evenness_before is not None
    endor_row: census.CensusRow = make_layer_row(ENDOR_MAP, "Endor", ENDOR_WATER)
    endor_row["terrain"] = {census.RELIEF_EVENNESS_METRIC: evenness_before}
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: [endor_row, *SHIPPED_ROWS[1:]])
    result: ToolResult = carve_wet_river(context, width=WIDE_RIVER_WIDTH_WORLD)
    evenness_warnings: list[str] = [warning for warning in result.data.get("warnings", [])
                                    if "relief evenness" in warning]
    assert result.data["relief_evenness_after"] < evenness_before * census.RELIEF_EVENNESS_MIN_REFERENCE_RATIO
    assert len(evenness_warnings) == 1, result.data
    assert ENDOR_MAP in evenness_warnings[0] and "ha of heap" in evenness_warnings[0]


def test_river_bank_narrows_at_massif(shipped_rows: list[census.CensusRow], monkeypatch: pytest.MonkeyPatch) -> None:
    """Beside a massif the bank rises as a pond's shore, then as a wall under the bank limit until it meets the
    massif's own flank, instead of the bank widened to 3 x width grading the massif away."""
    narrowed_context: AgentContext = make_context("Endor")
    raise_massif_beside_river(narrowed_context.document)
    heaps_before: np.ndarray = find_playable_heaps(narrowed_context.document)
    narrowed: ToolResult = carve_wet_river(narrowed_context, width=WIDE_RIVER_WIDTH_WORLD)
    narrowed_hectares: float = measure_levelled_heap_hectares(heaps_before, narrowed_context.document)
    wide_context: AgentContext = make_context("Endor")
    raise_massif_beside_river(wide_context.document)
    monkeypatch.setattr(tools_terrain, "_narrow_bank_at_massifs", lambda _document, plan, *_rest: plan)
    carve_wet_river(wide_context, width=WIDE_RIVER_WIDTH_WORLD)
    wide_hectares: float = measure_levelled_heap_hectares(heaps_before, wide_context.document)
    assert narrowed_hectares <= wide_hectares * MAX_NARROWED_HEAP_LOSS_RATIO, (narrowed_hectares, wide_hectares)
    assert narrowed.data["wall_slope_degrees"] <= tools_water.MAX_BANK_SLOPE_DEGREES
    assert not any("River walls" in warning for warning in narrowed.data.get("warnings", [])), narrowed.data


@pytest.fixture(scope="module")
def shipped_game() -> headless.Game:
    return headless.load_game(configured_game_root())


def _measure_shipped(game: headless.Game, planet: str) -> WaterProfile:
    found: tuple[str, MapDocument] | None = open_planet_reference(
        game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None, planet
    return tools_water.measure_document_water(found[1])


def test_endor_water_learned(shipped_game: headless.Game) -> None:
    """Learned water (water_profile, 2026-11-11): Endor 10 ponds, 6.1-19.7 ha, depth 20.2, shore 7.9 degrees, bed
    Mud then Sand, pond bed share 0.032; Mandalore one 2 ha pond plus channels 179-322 wide (its water is
    channels); Dagobah a swamp channel over 65% of the map plus specks; Tatooine dry."""
    found: tuple[str, MapDocument] | None = open_planet_reference(
        shipped_game, "Endor", ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None
    endor: WaterProfile = tools_water.measure_document_water(found[1])
    playable_km2: float = (float(reference.build_playable_mask(found[1]).sum()) * shaping.CELL ** 2
                           / water_profile.SQUARE_KILOMETRE_SQUARE_WORLD)
    assert ENDOR_POND_COUNT_RANGE[0] <= round(endor.pond_count_per_km2 * playable_km2) <= ENDOR_POND_COUNT_RANGE[1]
    bed_share: float = reference.measure_water_bed_share(found[1])
    assert ENDOR_WATER_BED_SHARE / GATE_FACTOR_RATIO <= bed_share <= ENDOR_WATER_BED_SHARE * GATE_FACTOR_RATIO
    assert endor.pond_bed_share == pytest.approx(bed_share, abs=1e-3)
    assert endor.shore_slots[0] == MUD_TEXTURE
    assert endor.channel_width_world is None
    assert _measure_shipped(shipped_game, "Mandalore").channel_width_world is not None
    assert _measure_shipped(shipped_game, "Tatooine") == water_profile.DRY_WATER_PROFILE


@pytest.fixture(scope="module")
def measured_rows(shipped_game: headless.Game) -> list[census.CensusRow]:
    rows: list[census.CensusRow] = []
    for map_path, planet in ((ENDOR_MAP, "Endor"), (TATOOINE_MAP, "Tatooine")):
        found: tuple[str, MapDocument] | None = open_planet_reference(
            shipped_game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
        assert found is not None and found[0] == map_path
        rows.append(make_row(map=map_path, planet=planet, size_world_units=[SHIPPED_SIDE_WORLD, SHIPPED_SIDE_WORLD],
                             layers=asdict(census.measure_layer_profiles(found[1]))))
    return rows


@pytest.mark.parametrize("seed", SEEDS)
def test_ponds_are_new(shipped_game: headless.Game, measured_rows: list[census.CensusRow], seed: int,
                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: measured_rows)
    context: AgentContext = make_relief_context("Endor", seed, shipped_game)
    result = run_tool(context, "sink_ponds", {"seed": seed})
    assert result.data["max_reference_correlation"] < relief_profile.NOVELTY_MAX_CORRELATION
    assert all(gate["passed"] for gate in result.data["gates"].values())
    tatooine: AgentContext = make_context("Tatooine", shipped_game)
    assert run_tool(tatooine, "sink_ponds", {"seed": seed}).data["pond_count"] == 0


def test_channel_course_reports_longest_reach() -> None:
    heading: np.ndarray = np.array((math.cos(math.radians(DIAGONAL_HEADING_DEGREES)),
                                    math.sin(math.radians(DIAGONAL_HEADING_DEGREES))))
    corner: np.ndarray = heading * LONG_LEG_WORLD
    turned_end: np.ndarray = corner + np.array((-heading[1], heading[0])) * SHORT_LEG_WORLD
    course: water_profile.ChannelCourse = water_profile.measure_channel_course(
        np.array([(0.0, 0.0), corner, turned_end]))
    assert math.isclose(course.longest_straight_reach_world, LONG_LEG_WORLD,
                        abs_tol=water_profile.STRAIGHT_REACH_SAMPLE_SPACING_WORLD * REACH_SAMPLE_SLACK)
    along_world: np.ndarray = np.linspace(0.0, LONG_LEG_WORLD, WAVE_SAMPLE_COUNT)
    wave: np.ndarray = np.column_stack(
        (along_world, WAVE_SWING_WORLD * np.sin(2 * np.pi * along_world / WAVE_LENGTH_WORLD)))
    assert water_profile.measure_channel_course(wave).longest_straight_reach_world < WAVE_LENGTH_WORLD


def _sink_endor_ponds(seed: int) -> AgentContext:
    context: AgentContext = make_relief_context("Endor", seed)
    run_tool(context, "sink_ponds", {"seed": seed})
    return context


def _measure_pond_depths_world(document: MapDocument, mask: np.ndarray) -> np.ndarray:
    level_world: float | None = reference.read_water_level_world(document)
    assert level_world is not None
    depths_world: np.ndarray = level_world - document.heights[mask].astype(np.float64) * document.height_scale
    return depths_world[depths_world > 0]


@pytest.mark.parametrize("seed", SEEDS)
def test_pond_reaches_depth_like_reference(shipped_rows: list[census.CensusRow], seed: int) -> None:
    """an earlier forest test's ponds stood 2-4 deep at the median with 51-72% of their cells under 5 deep (Endor 13-22%)."""
    document: MapDocument = _sink_endor_ponds(seed).document
    for mask in _pond_masks(document):
        depths_world: np.ndarray = _measure_pond_depths_world(document, mask)
        assert np.median(depths_world) >= ENDOR_WATER.pond_depth_world * MIN_POND_MEDIAN_DEPTH_RATIO
    measured: WaterProfile = tools_water.measure_document_water(document)
    assert measured.pond_shallow_share <= ENDOR_WATER.pond_shallow_share + MAX_SHALLOW_SHARE_EXCESS


def test_bowl_run_keeps_learned_share_shallow() -> None:
    # A pond's cells lie at a few distances from its shore; the run puts the shallow edge between two of them.
    inside_world: np.ndarray = np.repeat(BOWL_TEST_DISTANCES_WORLD, BOWL_TEST_CELL_COUNTS)
    for shallow_share in BOWL_TEST_SHALLOW_SHARES:
        run_world: float = tools_water.choose_bowl_run_world(inside_world, ENDOR_WATER.pond_depth_world,
                                                             shallow_share)
        depths_world: np.ndarray = ENDOR_WATER.pond_depth_world * relief_raster.smoothstep(inside_world / run_world)
        reachable_shares: np.ndarray = np.concatenate(([0.0], np.cumsum(BOWL_TEST_CELL_COUNTS)
                                                       / sum(BOWL_TEST_CELL_COUNTS)))
        nearest_share: float = float(reachable_shares[np.argmin(np.abs(reachable_shares - shallow_share))])
        assert np.mean(depths_world < water_profile.POND_SHALLOW_DEPTH_WORLD) == pytest.approx(nearest_share)


def _measure_shore_band_shares(document: MapDocument, texture: str) -> list[float]:
    ponds: np.ndarray = np.logical_or.reduce(_pond_masks(document))
    distance_world: np.ndarray = relief_raster.measure_distance_cells(ponds) * shaping.CELL
    slot: int = SESSION_TEXTURES.index(texture)
    band_count: int = round(water_profile.SHORE_RING_WORLD / water_profile.SHORE_COVER_BAND_WORLD)
    shares: list[float] = []
    for index in range(band_count):
        band: np.ndarray = ((distance_world > index * water_profile.SHORE_COVER_BAND_WORLD)
                            & (distance_world <= (index + 1) * water_profile.SHORE_COVER_BAND_WORLD))
        shares.append(float(np.mean(document.layers[band] == slot)))
    return shares


def test_shore_paint_follows_learned_cover(shipped_rows: list[census.CensusRow]) -> None:
    """an earlier forest test painted its shores as solid bands, 95% bare within 40 of the water (Endor 30%)."""
    document: MapDocument = _sink_endor_ponds(SEEDS[0]).document
    for texture, learned_shares in ENDOR_WATER.shore_cover:
        assert _measure_shore_band_shares(document, texture) == pytest.approx(learned_shares, abs=SHORE_COVER_TOLERANCE_RATIO)
    # The shore the textures leave keeps its paint, and paint_from_reference may repaint it; the water stays held.
    hold: np.ndarray = tools_paint_reference.build_paint_hold(document)
    ponds: np.ndarray = np.logical_or.reduce(_pond_masks(document))
    ring: np.ndarray = ~ponds & (relief_raster.measure_distance_cells(ponds) * shaping.CELL
                                 <= water_profile.SHORE_RING_WORLD)
    shore_slots: tuple[int, ...] = tuple(SESSION_TEXTURES.index(name) for name, _ in ENDOR_WATER.shore_cover)
    is_shore_painted: np.ndarray = np.isin(document.layers, shore_slots)
    assert hold[tools_water.rasterize_pond_water(document)].all()
    assert hold[ring & is_shore_painted].all()
    assert not hold[ring & ~is_shore_painted].any()


def test_pond_water_blocks_vehicles(shipped_rows: list[census.CensusRow], monkeypatch: pytest.MonkeyPatch) -> None:
    """an earlier forest test stored every slope-Clear pond cell Clear, so vehicles drove through its ponds; Endor blocks 71-92%
    of them by depth band, Alderaan and Corellia leave shallow water Clear."""
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    document: MapDocument = context.document
    passability_before: np.ndarray = document.passability.copy()
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    pond_water: np.ndarray = tools_water.rasterize_pond_water(document)
    assert result.data["pond_water_code_cells"] == int(pond_water.sum())
    assert (document.passability[pond_water] == paths.WATER).all()
    assert document.undo()
    np.testing.assert_array_equal(document.passability, passability_before)
    shallow_clear_water: WaterProfile = replace(ENDOR_WATER, wet_blocked_shares=SHALLOW_CLEAR_BLOCKED_SHARES)
    learned: tools_water.LearnedWater = tools_water.LearnedWater(shallow_clear_water, "shallow water left Clear", None,
                                                                 None, ENDOR_WATER_BED_SHARE, "Water")
    monkeypatch.setattr(tools_water, "read_learned_water", lambda _context, _arguments: learned)
    run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    depths_world: np.ndarray = tools_water.measure_depth_below_table_world(document)
    pond_water = tools_water.rasterize_pond_water(document)
    shallow_edge_world: float = water_profile.WET_BLOCKED_DEPTH_BANDS_WORLD[0][1]
    assert not (document.passability[pond_water & (depths_world <= shallow_edge_world)] == paths.WATER).any()
    assert (document.passability[pond_water & (depths_world > shallow_edge_world)] == paths.WATER).all()

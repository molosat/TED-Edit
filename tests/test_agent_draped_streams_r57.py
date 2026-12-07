"""a River whose course spans more ground than a level bed holds is draped as a stream: a shallow
swale on dry ground under its ribbon, the water table untouched, slope-coded passability, one waterfall per tier drop,
ending in standing water or at a map edge. Synthetic maps; the learned stream is stubbed (no game data)."""
from __future__ import annotations

import numpy as np
import pytest
from test_agent_terrain_r46 import make_context

from tededit import paths, shaping, slope_rule
from tededit.agent.authoring import water_profile
from tededit.agent import AgentContext, AgentToolError, draped_streams, reference, river_crossings, tools_terrain
from tededit.agent.results import ToolResult
from tededit.document import MapDocument
from tededit.terrain import sample_heights

MAP_PATCHES = "10x10"
PLANET = "Dantooine"
RIVER_SLOT = 0
RIVER_SEED = 5
# Shipped Dantooine's two levels and its sunk basin one spacing under the lower one, the table 11 over the basin floor.
UPPER_LEVEL_WORLD = 16.3
LOWER_LEVEL_WORLD = -53.7
BASIN_FLOOR_WORLD = -124.0
TABLE_WORLD = -113.0
# The scarp between the levels runs east-west across the middle; the basin fills a strip along the south edge.
SCARP_Y_WORLD = 3100.0
SCARP_RUN_WORLD = 60.0
BASIN_EDGE_Y_WORLD = 600.0
# A north-to-south course down the middle of the map, crossing the scarp once and ending in the basin.
STREAM_POINTS: tuple[tuple[float, float], ...] = ((3100.0, 6200.0), (3200.0, 4600.0), (3000.0, 3100.0),
                                                  (3200.0, 1600.0), (3100.0, 0.0))
# The same course stopped on the lower level, mid-map.
STRANDED_POINTS: tuple[tuple[float, float], ...] = ((3100.0, 6200.0), (3200.0, 4600.0), (3000.0, 2400.0))
# Shipped Dantooine's ribbon (water_profile.measure_ribbon_profile, 2026-11-19) and one of its waterfall tracks.
DANTOOINE_RIBBON = water_profile.RibbonProfile(width_world=(44.0, 44.0, 122.0), swale_depths_world=(5.3, 13.0, 18.3),
                                               clear_share=0.91, lift_world=2.0)
DANTOOINE_WATERFALL = draped_streams.WaterfallStyle(
    "W_waterfall_01.tga", (17.0, 36.0, 40.0),
    {"u_scroll": -0.55, "v_scroll": 0.0, "opacity": 1.0, "start_opacity": 0.0, "end_opacity": 0.0, "z_adjust": 7.0,
     "u_stretch": 0.0, "edge1_opacity": 0.0, "edge2_opacity": 0.0, "segment_width": 18, "clamp_u": False,
     "clamp_v": False, "display_flags": 5}, 143.0)
# The brief's acceptance bands.
MIN_RIBBON_ABOVE_TABLE_SHARE = 0.9
MIN_CLEAR_SHARE = 0.8
SWALE_AT_80_BAND_WORLD: tuple[float, float] = (10.0, 20.0)
# the floor with heaps standing on a tenth of it.
FLOOR_WITH_HEAPS_WORLD: np.ndarray = np.concatenate((np.zeros(90), np.linspace(10.0, 78.0, 10)))
COURSE_SAMPLE_WORLD = 10.0
LEARNED_POND_DEPTH_WORLD = 20.2


def _learned_stream() -> draped_streams.LearnedStream:
    return draped_streams.LearnedStream(DANTOOINE_RIBBON, (DANTOOINE_WATERFALL, DANTOOINE_WATERFALL),
                                        (LOWER_LEVEL_WORLD, UPPER_LEVEL_WORLD), "test Dantooine")


def _make_tier_context(monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    """Two levels split by a scarp, a basin along the south edge under a table at TABLE_WORLD."""
    context: AgentContext = make_context(PLANET, MAP_PATCHES)
    document: MapDocument = context.document
    rows, _cols = np.indices(document.heights.shape)
    y_world: np.ndarray = rows * shaping.CELL
    scarp_ratio: np.ndarray = np.clip((y_world - (SCARP_Y_WORLD - SCARP_RUN_WORLD / 2)) / SCARP_RUN_WORLD, 0.0, 1.0)
    ground_world: np.ndarray = LOWER_LEVEL_WORLD + scarp_ratio * (UPPER_LEVEL_WORLD - LOWER_LEVEL_WORLD)
    ground_world = np.where(y_world < BASIN_EDGE_Y_WORLD, BASIN_FLOOR_WORLD, ground_world)
    document.heights[:] = np.rint(ground_world / document.height_scale).astype(document.heights.dtype)
    document.set_field("terrain.water_render_mode", None, "Water")
    document.set_field("terrain.water_table_height", None, TABLE_WORLD)
    monkeypatch.setattr(draped_streams, "read_learned_stream", lambda _context: _learned_stream())
    return context


def _carve_stream(context: AgentContext, points: tuple[tuple[float, float], ...]) -> ToolResult:
    return tools_terrain.carve_path(context, {"recipe": "River", "points": [list(point) for point in points],
                                              "texture_slot": RIVER_SLOT, "seed": RIVER_SEED})


def test_heaps_on_the_floor_keep_the_level_bed_and_tiers_drape() -> None:
    assert not draped_streams.is_course_beyond_level_bed(FLOOR_WITH_HEAPS_WORLD, LEARNED_POND_DEPTH_WORLD)
    two_levels_world: np.ndarray = np.concatenate((np.full(60, UPPER_LEVEL_WORLD), np.full(40, LOWER_LEVEL_WORLD)))
    assert draped_streams.is_course_beyond_level_bed(two_levels_world, LEARNED_POND_DEPTH_WORLD)


def test_one_fall_site_per_tier_drop_and_none_for_heaps_or_climbs() -> None:
    along_world: np.ndarray = np.arange(0.0, 6000.0, COURSE_SAMPLE_WORLD)
    ground_world: np.ndarray = np.where(along_world < 2000.0, UPPER_LEVEL_WORLD, LOWER_LEVEL_WORLD)
    ground_world = np.where((along_world > 4000.0) & (along_world < 5000.0), UPPER_LEVEL_WORLD, ground_world)
    heap: np.ndarray = (along_world > 800.0) & (along_world < 900.0)
    ground_world = np.where(heap, ground_world + 70.0, ground_world)
    sites: list[draped_streams.FallSite] = draped_streams.find_fall_sites(
        ground_world, along_world, (LOWER_LEVEL_WORLD, UPPER_LEVEL_WORLD))
    # The drops at 2000 and 5000; the heap's flank and the climb at 4000 are no tier drops.
    assert [round(site.top_along_world, -2) for site in sites] == [2000.0, 5000.0]
    assert draped_streams.find_fall_sites(ground_world, along_world, ()) == []


def test_swale_bank_meets_the_learned_rise_at_the_middle_offset() -> None:
    recipe: paths.OrganicRecipe = draped_streams.build_swale_recipe(paths.OrganicRecipe(track=paths.RIVER_TRACK),
                                                                             DANTOOINE_RIBBON)
    offset_world: float = water_profile.RIBBON_SWALE_OFFSETS_WORLD[draped_streams.SWALE_FIT_OFFSET_INDEX]
    t_ratio: float = 1.0 - (offset_world - recipe.width * paths.DIAMETER_TO_RADIUS_RATIO) / recipe.bank
    rise_world: float = recipe.carve * (1.0 - t_ratio * t_ratio * (3.0 - 2.0 * t_ratio))
    assert rise_world == pytest.approx(DANTOOINE_RIBBON.swale_depths_world[draped_streams.SWALE_FIT_OFFSET_INDEX],
                                       abs=0.1)
    assert recipe.carve == pytest.approx(DANTOOINE_RIBBON.swale_depths_world[-1])
    assert draped_streams.is_draped_stream(recipe)


def test_draped_stream_rides_dry_ground_and_never_moves_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = _make_tier_context(monkeypatch)
    document: MapDocument = context.document
    wet_before: np.ndarray = document.heights.astype(np.float64) * document.height_scale < TABLE_WORLD
    result: ToolResult = _carve_stream(context, STREAM_POINTS)
    assert "draped" in result.data
    assert reference.read_water_level_world(document) == TABLE_WORLD
    wet_after: np.ndarray = document.heights.astype(np.float64) * document.height_scale < TABLE_WORLD
    assert not (wet_after & ~wet_before).any()
    ribbon: water_profile.RibbonTrack = draped_streams.read_ribbon_tracks(document)[-1]
    curve, _arc = paths.curve_of(tuple(map(tuple, ribbon.points_world[:, :2])))
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    ground_world: np.ndarray = np.asarray(sample_heights(world, curve[:, 0], curve[:, 1]))
    assert float(np.mean(ground_world > TABLE_WORLD)) >= MIN_RIBBON_ABOVE_TABLE_SHARE
    assert float(ribbon.points_world[:, 2].min()) >= TABLE_WORLD
    laid: water_profile.RibbonProfile | None = water_profile.measure_ribbon_profile([ribbon], world,
                                                                                   document.passability)
    assert laid is not None
    assert laid.clear_share >= MIN_CLEAR_SHARE
    low_world, high_world = SWALE_AT_80_BAND_WORLD
    assert low_world <= laid.swale_depths_world[1] <= high_world
    assert draped_streams.is_draped_stream(document.sidecar.paths[-1].recipe)
    # The route layer crosses it anywhere: no water ribbon and no channel to bridge on dry ground.
    is_dry: np.ndarray = world >= TABLE_WORLD
    assert not (river_crossings.rasterize_water(document) & is_dry).any()
    assert not river_crossings.rasterize_channel_beds(document).any()


def test_draped_stream_lays_one_waterfall_per_tier_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = _make_tier_context(monkeypatch)
    _carve_stream(context, STREAM_POINTS)
    sites: tuple[draped_streams.RecordedWaterfallSite, ...] = draped_streams.read_recorded_waterfall_sites(
        context.document)
    # The scarp, then the fall from the lower level into the basin.
    assert len(sites) == 2
    waterfall_tracks: list[object] = [track for track in context.document.tracks
                                      if draped_streams.WATERFALL_TEXTURE_NAME_PART in track.texture.casefold()]
    assert len(waterfall_tracks) == len(_learned_stream().waterfalls) * len(sites)


def test_stream_ending_on_dry_ground_mid_map_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = _make_tier_context(monkeypatch)
    with pytest.raises(AgentToolError, match="ends on dry ground"):
        _carve_stream(context, STRANDED_POINTS)


def test_ribbon_profile_reads_a_swale_and_its_clear_ground() -> None:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    _rows, cols = np.indices(document.heights.shape)
    x_world: np.ndarray = cols * shaping.CELL
    swale_world: np.ndarray = np.minimum(np.abs(x_world - 3100.0) * 0.1, 20.0)
    track = water_profile.RibbonTrack(np.asarray([[3100.0, 1000.0, 0.0], [3100.0, 5000.0, 0.0]]), (44.0, 60.0), 2.0)
    passability: np.ndarray = np.full(document.heights.shape, slope_rule.CLEAR, dtype=np.uint16)
    profile: water_profile.RibbonProfile | None = water_profile.measure_ribbon_profile([track], swale_world,
                                                                                       passability)
    assert profile is not None
    assert profile.swale_depths_world == pytest.approx((4.0, 8.0, 20.0))
    assert profile.clear_share == 1.0
    assert profile.lift_world == 2.0

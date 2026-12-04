"""Exercise analytic symmetry and isolated census caches; no real user settings are used."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import shutil
from time import perf_counter
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest

from tededit import headless, kernel, paths, shaping
from tededit.agent import AgentContext, TOOLS, ToolResult, run_tool
from tededit.agent import census, reference, tools_frame
from tededit.agent.census_symmetry import compute_symmetry
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.progress import Cancelled, Progress
from test_agent_reference import reference_context as reference_context, write_virtual, LAND_PATH, MOD_PATH

FIXTURE_MAP_COUNT = 6
ESTIMATED_INSTALL_MAP_COUNT = 270
BOWL_SIDE_VERTICES = 101
BOWL_CELL_WORLD = 20.0
BOWL_HEIGHT_SCALE = 0.5
BOWL_INSET_WORLD = 200.0
BOWL_RISE_WORLD = 120.0
RELIEF_SIDE_VERTICES = 160
RIPPLE_AMPLITUDE_WORLD = 30.0
RIPPLE_ROW_PERIOD_VERTICES = 23.0
RIPPLE_COLUMN_PERIOD_VERTICES = 20.0
CANYON_X_WORLD = 1600.0
CANYON_DEPTH_WORLD = 150.0
CANYON_HALF_WIDTH_WORLD = 100.0
CANYON_CARVE_WORLD = 80.0
# The low-pass band smears the cut a little past the channel's reach, so the kept value sits near, not at, the
# uncut relief's; the cut itself triples it.
CANYON_LEFT_OUT_MAX_RATIO = 1.6
CANYON_COUNTED_MIN_RATIO = 3.0
# In the bowl's play area (200-1800): 30% low ground west of 680, a plateau east of it, and a channel reaching 260 from
# x 1300 cut to 0 through a third of the play area, so with the channel the low ground is the majority.
CHANNEL_TEST_LOW_EDGE_WORLD = 680.0
CHANNEL_TEST_PLATEAU_WORLD = 40.0
CHANNEL_TEST_X_WORLD = 1300.0
CHANNEL_TEST_WIDTH_WORLD = 280.0
CHANNEL_TEST_BANK_WORLD = 120.0
# Shipped Endor's water (test_agent_water ENDOR_WATER) and an earlier forest test's final pond share, under its floor of 0.0249.
ENDOR_REFERENCE_PATH = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
ENDOR_WATER_BED_SHARE = 0.032
ENDOR_POND_COUNT_PER_KM2 = 0.4523
SHORT_WATER_BED_SHARE = 0.0235
RIM_SHARE_BOUNDARY_OFFSET_RATIO = 0.0001
FRAME_WIDTH_VARIATION_RATIO = 0.8


@pytest.mark.parametrize(("rim_share_offset_ratio", "expected_frame_type"), (
    (-RIM_SHARE_BOUNDARY_OFFSET_RATIO, "none"),
    (RIM_SHARE_BOUNDARY_OFFSET_RATIO, "mountain"),
))
def test_frame_type_below_mountain_rim_share_is_none(rim_share_offset_ratio: float,
                                                     expected_frame_type: census.FrameType) -> None:
    minimum_rim_share_ratio, _ = tools_frame.SHIPPED_MOUNTAIN_EXTREMA["rim_area_share"]
    terrain: dict[str, float] = {
        "rim_area_share": minimum_rim_share_ratio + rim_share_offset_ratio,
        "rim_mean_width_world_units": BOWL_INSET_WORLD,
        "rim_width_variation_ratio": FRAME_WIDTH_VARIATION_RATIO,
    }
    assert census.infer_frame_type(terrain) == expected_frame_type


@pytest.mark.parametrize("full_bounds", [False, True])
@pytest.mark.parametrize("rise_world", [0., BOWL_RISE_WORLD])
def test_rim_rise_bowl_and_flat(full_bounds: bool, rise_world: float) -> None:
    side_world: float = (BOWL_SIDE_VERTICES - 1) * BOWL_CELL_WORLD
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices((BOWL_SIDE_VERTICES, BOWL_SIDE_VERTICES)) * BOWL_CELL_WORLD
    frame: np.ndarray = ((grid_x < BOWL_INSET_WORLD) | (grid_x > side_world - BOWL_INSET_WORLD)
                         | (grid_y < BOWL_INSET_WORLD) | (grid_y > side_world - BOWL_INSET_WORLD))
    heights: np.ndarray = np.where(frame, rise_world / BOWL_HEIGHT_SCALE, 0).astype(np.int16)
    bounds: tuple[tuple[float, float], tuple[float, float]] = (
        ((0., 0.), (side_world, side_world)) if full_bounds else
        ((BOWL_INSET_WORLD, BOWL_INSET_WORLD), (side_world - BOWL_INSET_WORLD, side_world - BOWL_INSET_WORLD)))
    document: MapDocument = cast(MapDocument, SimpleNamespace(heights=heights,
        height_scale=BOWL_HEIGHT_SCALE, playable_bounds=lambda: bounds))
    assert census.measure_rim_rise_world_units(document) == pytest.approx(rise_world)


def test_rim_rise_ignores_stored_channel() -> None:
    """the River's bed took the play median 7.1 -> 3.5 and the rim rise past its reference limit; the
    median is read outside stored channels, as playable slope is. Here the bowl's play area stands at
    CHANNEL_TEST_PLATEAU_WORLD east of CHANNEL_TEST_LOW_EDGE_WORLD, and a channel cut to 0 through the plateau would
    turn the median low."""
    side_world: float = (BOWL_SIDE_VERTICES - 1) * BOWL_CELL_WORLD
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices((BOWL_SIDE_VERTICES, BOWL_SIDE_VERTICES)) * BOWL_CELL_WORLD
    frame: np.ndarray = ((grid_x < BOWL_INSET_WORLD) | (grid_x > side_world - BOWL_INSET_WORLD)
                         | (grid_y < BOWL_INSET_WORLD) | (grid_y > side_world - BOWL_INSET_WORLD))
    channel: paths.StoredPath = paths.StoredPath(
        "River 1", ((CHANNEL_TEST_X_WORLD, 0.0), (CHANNEL_TEST_X_WORLD, side_world)),
        paths.Recipe(width=CHANNEL_TEST_WIDTH_WORLD, bank=CHANNEL_TEST_BANK_WORLD, carve=CANYON_CARVE_WORLD))
    in_channel: np.ndarray = np.abs(grid_x - CHANNEL_TEST_X_WORLD) <= census.measure_path_reach_world(channel.recipe)
    play_world: np.ndarray = np.where((grid_x < CHANNEL_TEST_LOW_EDGE_WORLD) | in_channel, 0.0,
                                      CHANNEL_TEST_PLATEAU_WORLD)
    heights: np.ndarray = (np.where(frame, BOWL_RISE_WORLD, play_world) / BOWL_HEIGHT_SCALE).astype(np.int16)
    bounds: tuple[tuple[float, float], tuple[float, float]] = (
        (BOWL_INSET_WORLD, BOWL_INSET_WORLD), (side_world - BOWL_INSET_WORLD, side_world - BOWL_INSET_WORLD))
    bare: MapDocument = cast(MapDocument, SimpleNamespace(heights=heights, height_scale=BOWL_HEIGHT_SCALE,
                                                          playable_bounds=lambda: bounds))
    stored: MapDocument = cast(MapDocument, SimpleNamespace(heights=heights, height_scale=BOWL_HEIGHT_SCALE,
                                                            playable_bounds=lambda: bounds,
                                                            sidecar=SimpleNamespace(paths=(channel,))))
    assert census.measure_rim_rise_world_units(bare) == pytest.approx(BOWL_RISE_WORLD)
    assert census.measure_rim_rise_world_units(stored) == pytest.approx(BOWL_RISE_WORLD - CHANNEL_TEST_PLATEAU_WORLD)



def relief_document(heights_world: np.ndarray, stored_paths: tuple[paths.StoredPath, ...]) -> MapDocument:
    return cast(MapDocument, SimpleNamespace(heights=heights_world, height_scale=1.0, playable_bounds=lambda: None,
                                             sidecar=SimpleNamespace(paths=stored_paths)))


def even_ripples_world() -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((RELIEF_SIDE_VERTICES, RELIEF_SIDE_VERTICES), dtype=np.float64)
    return (RIPPLE_AMPLITUDE_WORLD * np.sin(2 * np.pi * columns / RIPPLE_COLUMN_PERIOD_VERTICES)
            * np.sin(2 * np.pi * rows / RIPPLE_ROW_PERIOD_VERTICES))


def canyon_path(recipe: paths.Recipe) -> paths.StoredPath:
    end_y_world: float = (RELIEF_SIDE_VERTICES - 1) * shaping.CELL
    return paths.StoredPath("Path 1", ((CANYON_X_WORLD, 0.0), (CANYON_X_WORLD, end_y_world)), recipe)


def test_relief_blob_kurtosis_ignores_stored_canyon() -> None:
    """a requested canyon read as blobs, 9.60 against the Tatooine limit of 7.08; 5.02 without it."""
    ripples_world: np.ndarray = even_ripples_world()
    x_world: np.ndarray = np.indices(ripples_world.shape, dtype=np.float64)[1] * shaping.CELL
    canyon_world: np.ndarray = -CANYON_DEPTH_WORLD * np.clip(
        1 - np.abs(x_world - CANYON_X_WORLD) / CANYON_HALF_WIDTH_WORLD, 0.0, 1.0)
    cut_world: np.ndarray = ripples_world + canyon_world
    uncut: float = census.measure_relief_blob_kurtosis(relief_document(ripples_world, ()))
    counted: float = census.measure_relief_blob_kurtosis(relief_document(cut_world, ()))
    stored_canyon: paths.StoredPath = canyon_path(paths.Recipe(carve=CANYON_CARVE_WORLD))
    left_out: float = census.measure_relief_blob_kurtosis(relief_document(cut_world, (stored_canyon,)))
    assert counted > CANYON_COUNTED_MIN_RATIO * uncut
    assert left_out < CANYON_LEFT_OUT_MAX_RATIO * uncut


def test_relief_blob_kurtosis_unchanged_without_channels() -> None:
    ripples_world: np.ndarray = even_ripples_world()
    # A shipped map view carries no sidecar attribute at all.
    bare: MapDocument = cast(MapDocument, SimpleNamespace(heights=ripples_world, height_scale=1.0,
                                                          playable_bounds=lambda: None))
    road: paths.StoredPath = canyon_path(paths.Recipe())
    assert paths.is_land_route(road.recipe)
    expected: float = census.measure_relief_blob_kurtosis(bare)
    assert census.measure_relief_blob_kurtosis(relief_document(ripples_world, ())) == expected
    assert census.measure_relief_blob_kurtosis(relief_document(ripples_world, (road,))) == expected


@pytest.mark.parametrize(("reference_pond_count_per_km2", "expected_tool"),
                         ((ENDOR_POND_COUNT_PER_KM2, "sink_ponds"), (0.0, "carve_path recipe River")))
def test_water_bed_hint_names_sink_ponds(monkeypatch: pytest.MonkeyPatch, reference_pond_count_per_km2: float,
                                         expected_tool: str) -> None:
    """its ponds fell under the floor and the hint named carve_path River, the wrong tool for ponds."""
    from test_agent_compare_census import make_row  # deferred: test_agent_compare_census imports this module

    reference_row: census.CensusRow = make_row(map=ENDOR_REFERENCE_PATH, planet="Endor")
    current: census.CensusRow = make_row(map="session", planet="Endor")
    monkeypatch.setattr(census, "measure_row", lambda row: {
        census.WATER_BED_METRIC: ENDOR_WATER_BED_SHARE, census.POND_COUNT_METRIC: reference_pond_count_per_km2})
    metrics: dict[str, census.MetricComparison] = {census.WATER_BED_METRIC: dict(
        value=SHORT_WATER_BED_SHARE, p25=None, p50=None, p75=None, verdict=None, comparison_count=0)}
    departures: list[census.MetricDeparture] = []
    census._apply_planet_reference(current, [reference_row], None, metrics, departures)
    hints: list[str] = [item["hint"] for item in departures if item["metric"] == census.WATER_BED_METRIC]
    assert len(hints) == 1 and expected_tool in hints[0], hints


def test_analytic_symmetries() -> None:
    mirrored: np.ndarray = np.array([[0, 1, 4], [2, 3, 5], [0, 1, 4]])
    document: MapDocument = cast(MapDocument, SimpleNamespace(kind="land", heights=mirrored,
        layers=np.zeros_like(mirrored), objects=()))
    result: dict[str, object] = compute_symmetry(document)
    assert result["axes"]["x_axis"]["score"] == 1
    assert result["axes"]["x_axis"]["departure_ratio"] == 0
    document.heights = np.array([[0, 2, 4], [7, 1, 7], [4, 2, 0]])
    rotated: dict[str, object] = compute_symmetry(document)
    assert rotated["axes"]["rotation_180"]["heights"] == 1
    assert rotated["axes"]["x_axis"]["heights"] < 1
    document.heights = np.array([[0, 2, 6], [3, 8, 5], [9, 1, 4]])
    asymmetric: dict[str, object] = compute_symmetry(document)
    assert all(axis["heights"] < 1 for axis in asymmetric["axes"].values())


def test_typed_object_and_texture_symmetry() -> None:
    document: MapDocument = cast(MapDocument, SimpleNamespace(kind="space", objects=(
        SimpleNamespace(type_crc=1, position=(20., 10., 0.)),
        SimpleNamespace(type_crc=1, position=(20., 90., 500.))),
        placement_bounds=lambda: (0., 100., 0., 100.)))
    assert compute_symmetry(document)["axes"]["x_axis"]["score"] == 1
    document.objects[1].type_crc = 2
    assert compute_symmetry(document)["axes"]["x_axis"]["objects"] < 1
    assert compute_symmetry(document)["axes"]["x_axis"]["departure_ratio"] == 1
    document.kind = "land"
    document.heights = np.zeros((3, 3))
    document.layers = np.array([[0, 1, 2], [1, 1, 1], [0, 1, 2]])
    assert compute_symmetry(document)["axes"]["x_axis"]["textures"] == 1
    assert compute_symmetry(document)["axes"]["y_axis"]["textures"] < 1


@pytest.fixture
def configured_context(request: pytest.FixtureRequest) -> AgentContext:
    try:
        kernel.locate_kernel()
    except kernel.KernelNotFound:
        pytest.skip("Format kernel unavailable at configured TEDEDIT_FORMAT_DIR")
    return request.getfixturevalue("reference_context")


def test_census_cache_filters_invalidation_and_timing(configured_context: AgentContext,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    game: headless.Game = configured_context.game
    describe: Mock = Mock(wraps=census.describe_map)
    monkeypatch.setattr(census, "describe_map", describe)
    progress: Progress = Progress(0)
    started_seconds: float = perf_counter()
    rows: list[census.CensusRow] = census.build_census(game, "both", progress=progress).rows
    elapsed_seconds: float = perf_counter() - started_seconds
    print(f"\nCensus fixtures: {len(rows)} maps in {elapsed_seconds:.3f}s; 270-map linear estimate {elapsed_seconds * ESTIMATED_INSTALL_MAP_COUNT / len(rows):.2f}s")
    assert len(rows) == FIXTURE_MAP_COUNT
    assert progress.done == progress.total == len(rows)
    assert any(row["role"] == "campaign" for row in rows)
    assert {row["source"] for row in rows if row["map"] == LAND_PATH} == {"shipped", "mod"}
    assert census.build_census(game, "both").rows == rows
    assert describe.call_count == len(rows)
    query: dict[str, object] = census.search_census(rows, {"kind": "land", "planet": "Urban", "min_players": 2,
        "max_players": 2, "min_symmetry": 1, "min_size_world_units": 600,
        "max_size_world_units": 700, "descriptor": "urban", "limit": 1})
    assert len(query["maps"]) == 1
    assert query["summary"]["count"] == 2
    assert query["summary"]["capture_counts"] == {"0": 2}
    assert census.search_census(rows, {"planet": "missing"})["summary"]["count"] == 0
    assert census.search_census(rows, {"role": "campaign"})["summary"]["count"] == 1
    assert census.search_census(rows, {"min_density_per_hectare": 1})["maps"] == []
    assert census.search_census(rows, {"descriptor": "cliff"})["maps"] == []
    assert census.search_census(rows, {"descriptor": "flat"})["summary"]["count"] > 0
    document: MapDocument = MapDocument.from_bytes(game.data.read(MOD_PATH), persist_cache=False)
    document.set_field("map.num_players", None, 1)
    write_virtual(game.data.mods[0], MOD_PATH, document.preview_bytes)
    refreshed: headless.Game = replace(game, data=GameData(game.data.root, mods=game.data.mods,
                                                        cache_root=game.data.cache_root))
    updated: list[census.CensusRow] = census.build_census(refreshed, "mod").rows
    assert describe.call_count == len(rows) + 1
    assert next(row for row in updated if row["map"] == MOD_PATH)["role"] == "campaign"


def test_census_describes_uncached_maps_in_worker_processes(configured_context: AgentContext,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker processes write the same rows the serial build writes, and count progress once per map."""
    game: headless.Game = configured_context.game
    # Worker processes load the install from disk without this test's patches: give it empty object lists.
    for xml_list in ("DATA/XML/FACTIONFILES.XML", "DATA/XML/GAMEOBJECTFILES.XML"):
        write_virtual(game.data.root, xml_list, b"<Root/>")
    monkeypatch.setattr(census, "PARALLEL_MIN_UNCACHED_MAPS", 1)
    progress: Progress = Progress(0)
    parallel: list[census.CensusRow] = census.build_census(game, "both", progress=progress).rows
    assert progress.done == progress.total == len(parallel) == FIXTURE_MAP_COUNT
    shutil.rmtree(game.data.cache_root / "map-census")
    monkeypatch.setattr(census, "PARALLEL_MIN_UNCACHED_MAPS", FIXTURE_MAP_COUNT + 1)
    assert census.build_census(game, "both").rows == parallel


def test_census_cancellation_and_tool(configured_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    progress: Progress = Progress(0)
    progress.cancel()
    with pytest.raises(Cancelled):
        census.build_census(configured_context.game, progress=progress)
    cancelled: Mock = Mock(side_effect=Cancelled)
    with pytest.raises(Cancelled):
        census.build_census(configured_context.game, check_cancelled=cancelled)
    result: ToolResult = run_tool(configured_context, "map_census", {"role": "campaign"})
    assert result.data["summary"]["count"] == 1
    assert result.data["field_descriptions"]["departure_ratio"]
    assert TOOLS["map_census"].compute is not None
    assert not TOOLS["map_census"].mutates
    campaign: str = result.data["maps"][0]["map"]
    assert run_tool(configured_context, "reference_profile", {"map": campaign}).data["profiles"]
    stock: ToolResult = run_tool(configured_context, "reference_profile", {"map": LAND_PATH, "source": "stock"})
    assert stock.data["profiles"][0]["maps"][0]["planet"] == "Urban"
    both: ToolResult = run_tool(configured_context, "reference_profile", {"map": LAND_PATH, "source": "both"})
    assert {profile["source"] for profile in both.data["profiles"]} == {"shipped", "mod"}


def test_census_export_and_definition_invalidation(configured_context: AgentContext,
                                                   tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import sys

    game: headless.Game = configured_context.game
    rows: list[census.CensusRow] = census.build_census(game, "mod").rows
    describe: Mock = Mock(wraps=census.describe_map)
    monkeypatch.setattr(census, "describe_map", describe)
    # A timestamp-only rewrite should retain the content-addressed analysis.
    write_virtual(game.data.mods[0], MOD_PATH, game.data.read(MOD_PATH))
    refreshed: headless.Game = replace(game, data=GameData(game.data.root, mods=game.data.mods,
                                                        cache_root=game.data.cache_root))
    assert census.build_census(refreshed, "mod").rows == rows
    assert describe.call_count == 0
    write_virtual(game.data.mods[0], "DATA/XML/CENSUS_TEST.XML", b"<Root/>")
    refreshed = replace(game, data=GameData(game.data.root, mods=game.data.mods,
                                         cache_root=game.data.cache_root))
    assert census.build_census(refreshed, "mod").rows == rows
    assert describe.call_count == len(rows)
    exported: Path = tmp_path / "census.json"
    monkeypatch.setattr(headless, "load_game", lambda root, mod: refreshed)
    monkeypatch.setattr(sys, "argv", ["census", str(game.data.root), str(exported), "--source", "mod"])
    census.main()
    assert json.loads(exported.read_text(encoding="utf-8"))["summary"]["count"] == len(rows)


def test_census_cancel_during_analysis_keeps_completed_entries(configured_context: AgentContext,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    progress: Progress = Progress(0)
    original_describe: Callable[[headless.Game, str], census.CensusRow] = census.describe_map
    analyzed_paths: list[str] = []

    def describe_and_cancel(game: headless.Game, path: str) -> census.CensusRow:
        row: census.CensusRow = original_describe(game, path)
        analyzed_paths.append(path)
        progress.cancel()
        return row

    monkeypatch.setattr(census, "describe_map", describe_and_cancel)
    with pytest.raises(Cancelled):
        census.build_census(configured_context.game, progress=progress)
    assert len(analyzed_paths) == 1
    assert len(list((configured_context.game.data.cache_root / "map-census").glob("*.json"))) == 1


def test_census_reuses_profile_populations(configured_context: AgentContext,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from test_agent_reference import synthetic_land, MAP_SIDE_WORLD_UNITS
    from tededit.templates import TemplateProvider

    document: MapDocument
    provider: TemplateProvider
    metadata: reference.ReferenceMap
    document, provider, metadata = synthetic_land()
    document.placement_bounds = lambda: (0., MAP_SIDE_WORLD_UNITS, 0., MAP_SIDE_WORLD_UNITS)
    document.playable_bounds = lambda: ((0., 0.), (MAP_SIDE_WORLD_UNITS, MAP_SIDE_WORLD_UNITS))
    document.num_players = lambda: reference.MIN_SKIRMISH_PLAYERS
    monkeypatch.setattr(MapDocument, "from_bytes", lambda contents, persist_cache: document)
    monkeypatch.setattr(headless, "provider_for", lambda document, game: provider)
    row: census.CensusRow = census.describe_map(configured_context.game, LAND_PATH)
    assert row["texture_palette"] == [{"name": "paving.tga", "share": 0.5}, {"name": "cliff.tga", "share": 0.5}]
    assert row["categories"][0]["top_types"][0]["name"] == "URBAN_ROAD_PROP"
    assert row["categories"][0]["top_types"][0]["count"] == len(document.objects)
    assert row["categories"][0]["top_types"][0]["count_per_hectare"] == row["density_per_hectare"]


@pytest.mark.parametrize("refusal_kind", ["object", "bounds"])
def test_census_reports_a_map_the_kernel_refuses_and_keeps_the_rest(
    configured_context: AgentContext, monkeypatch: pytest.MonkeyPatch, refusal_kind: str,
) -> None:
    original: Callable[..., census.CensusRow] = census.describe_map

    def refuse_land(context: headless.Game, path: str) -> census.CensusRow:
        if path == LAND_PATH:
            if refusal_kind == "bounds":
                raise kernel.import_kernel_module("ted_canvas").CanvasRefusal("bounds-form", "c:460 invalid playable bounds")
            raise kernel.WriteRefusal("structure-ambiguous", "object list child is c:460, not c:44C")
        return original(context, path)

    monkeypatch.setattr(census, "describe_map", refuse_land)
    build: census.CensusBuild = census.build_census(configured_context.game, "stock")
    assert [item.map for item in build.skipped] == [LAND_PATH]
    assert "c:460" in build.skipped[0].reason
    assert build.rows and all(row["map"] != LAND_PATH for row in build.rows)
    result: ToolResult = run_tool(configured_context, "map_census", {})
    assert result.data["skipped"][0]["map"] == LAND_PATH

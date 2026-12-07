"""W5 base cores, material substitution and close dressing on isolated synthetic maps.
Shipped calibration reads game data only; no editor settings are written.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from editing_helpers import make_editable_map

from tededit import gameplay, headless, masking, placement_tools, shaping
from tededit.agent.authoring import district, sites
from tededit.agent import AgentContext, ToolResult, run_tool
from tededit.agent import tools_sites
from tededit.document import MapDocument
from tededit.templates import TemplateProvider
from test_agent_district_calibration import _read_shipped_placements
from test_agent_sites import site_context as site_context, stock_game as stock_game

TEST_CENTRE: sites.Point = (700.0, 700.0)
TEST_SHAPE = (100, 100)
TEST_SEED = 17
TEST_STRUCTURE: district.Polygon = district.rectangle(TEST_CENTRE, 0.0, (180.0, 220.0, -90.0, -110.0))
TEST_EXTENT: sites.Extent = (0.0, 0.0, 1980.0, 1980.0)
TEST_PROP_COUNT = 20
TEST_RADIUS_WORLD = 350.0
MID_CONTRAST_RATIO = 0.5
HIGH_CONTRAST_RATIO = 1.0
SHIPPED_LAND_MAP_COUNT = 24
TEST_LAYER_SLOT_COUNT = 64
TEST_LARGE_EXTENT_WORLD = 800.0
TEST_LARGE_WEIGHT = 1000.0
TEST_SMALL_FOOTPRINT: district.Footprint = (12.0, 12.0, -6.0, -6.0)


def _small_prop_names(game: headless.Game, names: set[str]) -> frozenset[str]:
    selected: set[str] = set()
    for name in names:
        extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(game.data, game.catalogue, name)
        if max(extent.size_x_world, extent.size_y_world) <= sites.CLOSE_DRESSING_MAX_EXTENT_WORLD:
            selected.add(name)
    return frozenset(selected)


@pytest.fixture
def contrast_context(tmp_path: Path, stock_game: headless.Game) -> AgentContext:
    names: list[str] = ["W_Grass00", "W_Concrete00", "W_Dirt00"] + [""] * (TEST_LAYER_SLOT_COUNT - 3)
    document: MapDocument = make_editable_map(tmp_path, np.zeros(TEST_SHAPE, dtype=np.int16), names=names,
                                              lock=[0] * TEST_LAYER_SLOT_COUNT)
    headless.attach_game(document, stock_game)
    context: AgentContext = AgentContext(document, stock_game, headless.provider_for(document, stock_game))
    run_tool(context, "place_marker", {"kind": "start", "position": list(TEST_CENTRE), "player": 0})
    return context


def test_core_share_and_edge_band_are_solid_over_seeds() -> None:
    for seed in range(TEST_PROP_COUNT):
        outline: district.Polygon = sites.plan_base_plate_outline(TEST_CENTRE, (TEST_STRUCTURE,), TEST_RADIUS_WORLD, seed)
        core: np.ndarray = sites.plate_core_mask(outline, TEST_SHAPE)
        area: np.ndarray = masking.polygon_plane(outline, TEST_SHAPE)
        assert core.sum() / area.sum() >= sites.PLATE_SOLID_CORE_SHARE_RATIO
        rows: np.ndarray
        columns: np.ndarray
        rows, columns = np.where(area & ~core)
        assert all(min(district.distance((column * shaping.CELL, row * shaping.CELL), *edge)
                       for edge in district.edges(outline)) <= sites.PLATE_EDGE_BAND_WIDTH_WORLD
                   for row, column in zip(rows, columns))


def test_exit_bands_are_single_connected_wedges_with_zero_width_tips() -> None:
    outline: district.Polygon = sites.plan_base_plate_outline(TEST_CENTRE, (TEST_STRUCTURE,), TEST_RADIUS_WORLD, TEST_SEED)
    exits: tuple[float, ...] = (0.0, 120.0, 240.0)
    tracks: tuple[district.Polygon, ...] = sites.plan_wheel_tracks(TEST_CENTRE, outline, exits)
    assert len(tracks) == len(exits)
    for track, bearing in zip(tracks, exits):
        assert len(track) == 3
        start: np.ndarray = np.mean((track[0], track[-1]), axis=0)
        assert math.dist(track[0], track[-1]) == pytest.approx(sites.WHEEL_TRACK_WIDTH_WORLD)
        midpoint: sites.Point = tuple((start + track[1]) * district.HALF_RATIO)
        assert district.contains_point(track, midpoint)
        assert math.dist(TEST_CENTRE, track[1]) > math.dist(TEST_CENTRE, start)
        assert sites.bearing_degrees(TEST_CENTRE, track[1]) == pytest.approx(bearing)


# Slot 1 is W_Concrete00: pavement is never an automatic pad on Tatooine (arid), so a locked dirt slot keeps slot 0.
@pytest.mark.parametrize(("preserve", "lock_best", "expected_slot"), [(False, False, 2), (True, False, 0), (False, True, 0)])
def test_zero_contrast_automatically_uses_best_loaded_ground_unless_preserved(
    contrast_context: AgentContext, monkeypatch: pytest.MonkeyPatch, preserve: bool, lock_best: bool, expected_slot: int,
) -> None:
    document: MapDocument = contrast_context.document
    if lock_best:
        document.set_field("terrain.layer_lock", {"slot": 2}, 1)
    colours: np.ndarray = np.zeros((len(document.layer_names), sites.PLATE_RGB_CHANNEL_COUNT))
    colours[1] = MID_CONTRAST_RATIO
    colours[2] = HIGH_CONTRAST_RATIO

    def read_colours(names: tuple[str, ...], data: object) -> np.ndarray:
        return colours

    monkeypatch.setattr(sites, "read_plate_colours", read_colours)
    result: ToolResult = run_tool(contrast_context, "build_base_site", {
        "team": 0, "pad_slot": 0, "preserve_pad_slot": preserve, "fringe_slot": 1,
        "dressing_count": 0, "planet": "Tatooine", "seed": TEST_SEED,
    })
    assert result.data["pad_slot_used"] == expected_slot
    assert result.data["pad_contrast"] == float(colours[expected_slot, 0])
    assert "shipped minimum" in result.data["pad_slot_reason"]
    column: int
    row: int
    column, row = (round(value / shaping.CELL) for value in TEST_CENTRE)
    assert document.layers[row, column] == result.data["pad_slot_used"]


def test_default_site_reports_actual_close_dressing_from_its_planet_palette(site_context: AgentContext) -> None:
    # Read before the build: the team build pads it places afterwards are not structures the dressing was planned round.
    structures: tuple[district.Polygon, ...] = sites.base_structure_footprints(
        site_context.document, site_context.provider, TEST_CENTRE, 0)
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": 1, "planet": "Tatooine", "seed": TEST_SEED})
    names: frozenset[str] = _small_prop_names(site_context.game, set(result.data["dressing_types"]))
    close_count: int = sum(site_context.provider.type_name(site_context.document.object(object_id)) in names
                           and sites.structure_distance_world(site_context.document.object(object_id).position[:2], structures)
                           <= sites.CLOSE_DRESSING_DISTANCE_WORLD for object_id in result.data["ids"])
    assert close_count == result.data["close_dressing_count"]
    assert close_count > 0
    assert result.data["close_dressing_target"] > 0
    if close_count < result.data["close_dressing_target"]:
        assert "Close dressing placed" in result.warning


def test_close_dressing_fills_plate_without_structures_or_exit_obstruction() -> None:
    outline: district.Polygon = sites.plan_base_plate_outline(TEST_CENTRE, (TEST_STRUCTURE,), TEST_RADIUS_WORLD, TEST_SEED)
    types: tuple[sites.DressingType, ...] = (
        sites.DressingType("PROP_CRATE", TEST_SMALL_FOOTPRINT, 1.0),
        sites.DressingType("PROP_BARREL", TEST_SMALL_FOOTPRINT, 1.0),
        sites.DressingType("PROP_GIANT_ROCK", None, TEST_LARGE_WEIGHT, TEST_LARGE_EXTENT_WORLD),
    )
    exits: tuple[float, ...] = (0.0, 120.0, 240.0)
    props: tuple[sites.PlannedProp, ...] = sites.plan_close_dressing(
        TEST_CENTRE, outline, (TEST_STRUCTURE,), types, TEST_PROP_COUNT, exits, (), TEST_EXTENT, TEST_SEED)
    assert len(props) == TEST_PROP_COUNT
    assert props == sites.plan_close_dressing(
        TEST_CENTRE, outline, (TEST_STRUCTURE,), types, TEST_PROP_COUNT, exits, (), TEST_EXTENT, TEST_SEED)
    assert {prop.type_name for prop in props} == {"PROP_CRATE", "PROP_BARREL"}
    for prop in props:
        assert district.contains_rectangle(outline, prop.footprint)
        assert not district.intersects(prop.footprint, TEST_STRUCTURE)
        assert 0 < sites.structure_distance_world(prop.position, (TEST_STRUCTURE,)) <= sites.CLOSE_DRESSING_DISTANCE_WORLD
        assert not sites.is_in_exit_gap(sites.bearing_degrees(TEST_CENTRE, prop.position), exits)


def test_every_shipped_land_map_passes_close_dressing_and_tall_facade_envelopes(stock_game: headless.Game) -> None:
    map_count = 0
    for path in stock_game.data.list("DATA/ART/MAPS/_MP_LAND_*.TED"):
        map_count += 1
        document: MapDocument = MapDocument.from_bytes(stock_game.data.read(path), persist_cache=False)
        provider: TemplateProvider = headless.provider_for(document, stock_game)
        for start in gameplay.start_markers(document):
            structures: tuple[district.Polygon, ...] = sites.base_structure_footprints(
                document, provider, (start.start.x, start.start.y), int(start.key.split(":")[-1]))
            nearby: list[str] = [provider.type_name(placed) for placed in document.objects
                if provider.type_name(placed).upper().startswith("PROP")
                and sites.structure_distance_world(placed.position[:2], structures) <= sites.CLOSE_DRESSING_DISTANCE_WORLD]
            small_names: frozenset[str] = _small_prop_names(stock_game, set(nearby))
            close: int = sum(name in small_names for name in nearby)
            assert tools_sites.SHIPPED_CLOSE_DRESSING_COUNT_RANGE[0] <= close <= tools_sites.SHIPPED_CLOSE_DRESSING_COUNT_RANGE[1], path
        placements: tuple[district.Placement, ...] = _read_shipped_placements(document, stock_game)
        types: list[district.ObjectType] = []
        for name in sorted({placed.type_name for placed in placements if placed.role == "buildings"}):
            extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(stock_game.data, stock_game.catalogue, name)
            types.append(district.ObjectType(name, (extent.size_y_world, extent.size_x_world, 0.0, 0.0), height_world=extent.size_z_world))
        measured: district.TallFacadeMeasurement = district.measure_tall_facades(placements, tuple(types))
        assert measured.share_ratio <= district.SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO[1], path
        assert measured.longest_run_count <= district.SHIPPED_TALL_FACADE_RUN_RANGE_COUNT[1], path
    assert map_count == SHIPPED_LAND_MAP_COUNT

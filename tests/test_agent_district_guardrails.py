"""City guard rails replay real agent inputs without modifying source maps or user state."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from editing_helpers import make_editable_map

from tededit import balance, headless
from tededit.agent.authoring import district
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.gamedata import find_game_roots
from tededit.document import MapDocument

MAP_SIDE_VERTICES = 249
R20_FOUNDATION_HEIGHT_WORLD = 45.0
RATIO_WARNING_STREET_WIDTH_WORLD = 210.0
# W5's added low facade changes block grain while keeping the historic input fixed.
R20_EXPECTED_BUILDING_COUNT = 50
R20_EXPECTED_WALL_COUNT = 15
R20_EXPECTED_CLUTTER_COUNT = 47
R20_EXPECTED_FRONTAGE_GAP_RATIO = 0.10461296846151436
FACILITY_HEIGHT_WORLD = 120.0
VEHICLE_GRID_CELL_WORLD = 20.0
PATH_SIDE_VERTICES = 7
MIN_VEHICLE_CORRIDOR_COLUMNS = 3
IMPASSABLE_CODE = 0x100
PATH_CENTRE_ROW = 3
CORNER_TEST_SIDE_WORLD = 1000.0
OVERSIZED_WALL_WEIGHT = 1_000_000.0
CORNER_TEST_AREA: district.Polygon = ((0, 0), (1000, 0), (1000, 1000), (0, 1000))
FLAT_TEST_AREA: list[list[float]] = [[160, 160], [1140, 160], [1140, 1140], [160, 1140]]


@pytest.fixture(scope="module")
def stock_game() -> headless.Game:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    return headless.load_game(roots[0])


@pytest.fixture
def city_context(tmp_path: Path, stock_game: headless.Game) -> AgentContext:
    document: MapDocument = make_editable_map(tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16))
    headless.attach_game(document, stock_game)
    return AgentContext(document, stock_game, headless.provider_for(document, stock_game))


def read_r20_call() -> dict[str, Any]:
    return json.loads((Path(__file__).parent / "fixtures/r20_district_call.json").read_text(encoding="utf-8"))


def test_r20_refuses_bare_pad_before_any_edit(city_context: AgentContext) -> None:
    before: bytes = city_context.document.preview_bytes
    arguments: dict[str, Any] = read_r20_call()
    assert "session" not in arguments
    assert arguments["foundation_height"] == R20_FOUNDATION_HEIGHT_WORLD
    with pytest.raises(AgentToolError, match="unlined pad relief cap"):
        run_tool(city_context, "build_district", arguments)
    assert city_context.document.preview_bytes == before
    assert city_context.document.history.entries() == ((), ())


def test_r20_on_level_terrain_defaults_to_walls_and_clutter(city_context: AgentContext) -> None:
    # The same absolute height is safe on elevated flat ground; relief is the constraint.
    document: MapDocument = city_context.document
    document.heights[:] = round(R20_FOUNDATION_HEIGHT_WORLD / document.height_scale)
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(city_context, "build_district", read_r20_call())
    assert result.data["counts"]["buildings"] == R20_EXPECTED_BUILDING_COUNT
    assert result.data["counts"]["walls"] == R20_EXPECTED_WALL_COUNT
    assert result.data["counts"]["clutter"] == R20_EXPECTED_CLUTTER_COUNT
    assert result.data["low_facade_types_added"] == ["PROP_URBAN_BUILDFACADE_A"]
    assert result.data["district_measurements"]["tall_facade_share_ratio"] <= district.SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO[1]
    assert result.data["district_measurements"]["longest_tall_facade_run_count"] <= district.SHIPPED_TALL_FACADE_RUN_RANGE_COUNT[1]
    assert any(name.startswith("PROP_URBAN_CORNER_") for name in result.data["per_type_counts"])
    assert any("typical city street cap" in warning for warning in result.data["warnings"])
    assert result.data["frontage_gap_ratio"] == pytest.approx(R20_EXPECTED_FRONTAGE_GAP_RATIO)
    assert result.data["frontage_gap_ratio"] <= district.MAX_FRONTAGE_GAP_RATIO
    assert result.data["frontage_gap_ratio"] < 1 - result.data["counts"]["frontage_coverage_ratio"]
    assert result.data["pad_treatment"] == "low unlined step"
    assert result.data["pad_edge_relief_world"] < document.height_scale
    assert document.undo()
    assert document.preview_bytes == before


def test_explicit_empty_dressing_palettes_disable_defaults(city_context: AgentContext) -> None:
    result: ToolResult = run_tool(city_context, "build_district", {
        "area": FLAT_TEST_AREA, "wall_types": [], "clutter_types": [],
        "street_width": district.DEFAULT_STREET_WIDTH_WORLD,
    })
    assert result.data["counts"]["walls"] == result.data["counts"]["clutter"] == 0
    assert result.data["pad_treatment"] == "terrain unchanged"
    assert not any("street_width" in warning for warning in result.data["warnings"])


def test_facade_depth_warning_uses_actual_shallow_palette(city_context: AgentContext) -> None:
    result: ToolResult = run_tool(city_context, "build_district", {
        "area": FLAT_TEST_AREA, "street_width": district.MAX_STREET_WIDTH_WORLD,
        "building_types": [{"type": "PROP_URBAN_BUILDFACADE_A"}],
        "wall_types": [], "clutter_types": [],
    })
    # 100 / 48.404 is below the ratio limit and exactly at the absolute cap.
    assert not any("street_width" in warning for warning in result.data["warnings"])
    result = run_tool(city_context, "build_district", {
        "area": [[2000, 160], [3000, 160], [3000, 1140], [2000, 1140]],
        "street_width": RATIO_WARNING_STREET_WIDTH_WORLD,
        "building_types": [{"type": "PROP_URBAN_BUILDFACADE_A"}],
        "wall_types": [], "clutter_types": [],
    })
    assert any("times the shallowest facade depth" in warning for warning in result.data["warnings"])


def test_gap_warning_and_wall_fill_are_measured(city_context: AgentContext) -> None:
    arguments: dict[str, Any] = {
        "area": FLAT_TEST_AREA, "density": 0,
        "building_types": [{"type": "PROP_URBAN_BUILDFACADE_A"}],
        "wall_types": [], "clutter_types": [],
        # density scales building fill only; the landmark plaza would still be dressed.
        "landmark_block": False,
    }
    result: ToolResult = run_tool(city_context, "build_district", arguments)
    assert result.data["frontage_gap_ratio"] == 1
    assert any("frontage_gap_ratio" in warning for warning in result.data["warnings"])
    assert city_context.document.history.entries() == ((), ())
    arguments.pop("wall_types")
    filled: ToolResult = run_tool(city_context, "build_district", arguments)
    assert filled.data["counts"]["walls"] > 0
    assert filled.data["frontage_gap_ratio"] < result.data["frontage_gap_ratio"]


@pytest.mark.parametrize("ground_world", (0.0, FACILITY_HEIGHT_WORLD))
def test_pad_cap_is_relative_and_inclusive(city_context: AgentContext, ground_world: float) -> None:
    document: MapDocument = city_context.document
    document.heights[:] = round(ground_world / document.height_scale)
    actual_ground_world: float = float(document.heights[0, 0]) * document.height_scale
    result: ToolResult = run_tool(city_context, "build_district", {
        "area": FLAT_TEST_AREA,
        "foundation_height": actual_ground_world + district.MAX_UNLINED_PAD_RELIEF_WORLD,
        "wall_types": [], "clutter_types": [],
    })
    assert result.data["pad_edge_relief_world"] == district.MAX_UNLINED_PAD_RELIEF_WORLD


def test_default_street_has_multiple_vehicle_grid_columns() -> None:
    # Balance searches cell centres without radius erosion; diagonal corner cutting is forbidden.
    assert balance.STEP == VEHICLE_GRID_CELL_WORLD
    assert district.DEFAULT_STREET_WIDTH_WORLD >= VEHICLE_GRID_CELL_WORLD * MIN_VEHICLE_CORRIDOR_COLUMNS
    rows: np.ndarray = np.indices((PATH_SIDE_VERTICES, PATH_SIDE_VERTICES))[0]
    corridor: np.ndarray = (
        np.abs(rows - PATH_CENTRE_ROW) * VEHICLE_GRID_CELL_WORLD
        <= district.DEFAULT_STREET_WIDTH_WORLD * district.HALF_RATIO
    )
    codes: np.ndarray = np.where(corridor, 1, IMPASSABLE_CODE).astype(np.uint16)
    mask: np.ndarray = balance.crossable(codes, "ground-vehicle")
    source_index: int = PATH_CENTRE_ROW * PATH_SIDE_VERTICES
    target_index: int = source_index + PATH_SIDE_VERTICES - 1
    search: balance.Search = balance.search(mask, source_index, targets={"exit": target_index})
    assert search.path("exit") is not None
    assert search.distance("exit") == (PATH_SIDE_VERTICES - 1) * VEHICLE_GRID_CELL_WORLD


def test_square_corner_modules_close_frontage_without_collisions() -> None:
    facade: district.ObjectType = district.ObjectType("FACADE", (120, 30, -60, -15))
    corner: district.ObjectType = district.ObjectType("CORNER", (40, 40, -20, -20))
    oversized_wall: district.ObjectType = district.ObjectType(
        "OVERSIZED_WALL", (CORNER_TEST_SIDE_WORLD, 10, -500, -5), weight=OVERSIZED_WALL_WEIGHT,
    )
    settings: district.Settings = district.Settings(
        block_size=(CORNER_TEST_SIDE_WORLD, CORNER_TEST_SIDE_WORLD),
        density=0, edge_raggedness=0, seed=1,
    )
    lane: district.Polygon = ((0, CORNER_TEST_SIDE_WORLD * district.HALF_RATIO),
                              (CORNER_TEST_SIDE_WORLD, CORNER_TEST_SIDE_WORLD * district.HALF_RATIO))
    layout: district.Layout = district.generate(
        CORNER_TEST_AREA, (facade,), settings, streets=(lane,), wall_types=(oversized_wall, corner),
    )
    assert layout.placements
    assert all(placed.type_name == corner.name for placed in layout.placements)
    coverage: tuple[district.FrontageCoverage, ...] = district.measure_frontage_coverage(
        layout, (facade,), include_walls=True,
    )
    assert min(entry.ratio for entry in coverage) >= 1 - district.MAX_FRONTAGE_GAP_RATIO
    for index, placed in enumerate(layout.placements):
        assert not district.crosses_street(placed.footprint, lane, settings.street_width)
        assert all(not district.intersects(placed.footprint, previous.footprint)
                   for previous in layout.placements[:index])

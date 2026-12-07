"""Calibrate agent districts against shipped geometry and exercise plate composition.
These tests keep all maps and settings isolated; shipped inputs are read only.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from editing_helpers import make_editable_map, retype_provider

from tededit import headless, masking, placement_tools
from tededit.agent.authoring import district
from tededit.agent import AgentContext, ToolResult, run_tool
from tededit.agent.tools_district import (
    FRINGE_WIDTH_WORLD,
    GRID_SPACING_WORLD,
    SHIPPED_PAVED_SHARE_RANGE_RATIO,
    DISTRICT_PAVED_TARGET_SHARE_RATIO,
    _add_fringe_clutter,
    _district_shape_warnings,
    _find_touched_edges,
    _plan_pavement,
    is_paving_texture,
)
from tededit.document import MapDocument
from tededit.gamedata import find_game_roots
from tededit.templates import TemplateProvider

MAP_SIDE_VERTICES = 129
MAP_SIDE_WORLD = (MAP_SIDE_VERTICES - 1) * GRID_SPACING_WORLD
AREA: district.Polygon = ((400, 400), (1800, 400), (1800, 1800), (400, 1800))
FOOTPRINT: district.Footprint = (80, 20, -40, -10)
PAVING_SLOTS = (1, 2)
MIN_SETTLEMENT_BUILDINGS = 3
MIN_FORTIFICATION_MODULES = 3
MIN_CENSUS_DISTRICTS = 12
ROW_MODULE_COUNT = 9
ROW_SPACING_WORLD = 82.0
WALL_MODULE_COUNT = 30
WALL_FOOTPRINT: district.Footprint = (200, 10, -100, -5)
WALL_SPACING_WORLD = 202.0
TEST_SEED = 17


@pytest.fixture
def paved_context(tmp_path: Path) -> AgentContext:
    names: list[str] = ["W_Grass00", "W_Concrete00", "W_Urban_Asphalt"] + [""] * 61
    document: MapDocument = make_editable_map(
        tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16), names=names,
    )
    document.obstacle_footprint = lambda type_crc: FOOTPRINT
    return AgentContext(document, None, retype_provider(document))


def test_whole_district_plate_wear_polygon_and_undo(paved_context: AgentContext) -> None:
    document: MapDocument = paved_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(paved_context, "build_district", {
        "area": [list(point) for point in AREA], "building_types": [{"type": "PROP_C"}],
        "wall_types": [], "clutter_types": [], "landmark_types": [],
        "pavement_slot": PAVING_SLOTS[0], "seed": TEST_SEED,
    })
    interior: np.ndarray = masking.polygon_plane(AREA, document.layers.shape)
    assert set(np.unique(document.layers[interior])) == {0, *PAVING_SLOTS}
    assert result.data["district_measurements"]["paved_share_ratio"] == pytest.approx(DISTRICT_PAVED_TARGET_SHARE_RATIO, abs=1 / interior.sum())
    assert result.data["courtyard_cells"] > 0
    assert result.data["paved_polygon"] == [list(point) for point in AREA]
    assert result.data["paving_fringe_cells"] > 0
    assert result.data["pavement_slots"] == list(PAVING_SLOTS)
    built: bytes = document.preview_bytes
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == built


def test_loaded_paving_is_used_without_explicit_slot(paved_context: AgentContext) -> None:
    result: ToolResult = run_tool(paved_context, "build_district", {
        "area": [list(point) for point in AREA], "building_types": [{"type": "PROP_C"}],
        "wall_types": [], "clutter_types": [], "landmark_types": [], "spine": False,
    })
    assert result.data["pavement_slots"] == list(PAVING_SLOTS)
    assert result.data["district_measurements"]["paved_share_ratio"] <= SHIPPED_PAVED_SHARE_RANGE_RATIO[1]


def test_fringe_is_ragged_outside_solid_plate_and_has_clutter(paved_context: AgentContext) -> None:
    document: MapDocument = paved_context.document
    pavement: np.ndarray
    fringe: np.ndarray
    pavement, fringe = _plan_pavement(document, AREA, TEST_SEED)
    interior: np.ndarray = masking.polygon_plane(AREA, pavement.shape)
    assert pavement[interior].all()
    assert not fringe[interior].any()
    # Perpendicular samples along one straight edge must not form an even frame.
    top_row: int = int(AREA[0][1] / GRID_SPACING_WORLD)
    left_col: int = int(AREA[0][0] / GRID_SPACING_WORLD)
    right_col: int = int(AREA[1][0] / GRID_SPACING_WORLD)
    assert np.ptp(fringe[:top_row, left_col:right_col].sum(axis=0)) > 0
    clutter: district.ObjectType = district.ObjectType("CRATE", (10, 10, -5, -5))
    layout: district.Layout = district.Layout((), (), ())
    dressed: district.Layout = _add_fringe_clutter(layout, AREA, (clutter,), fringe, ())
    assert dressed.placements
    assert dressed == _add_fringe_clutter(layout, AREA, (clutter,), fringe, ())
    offsets_world: list[float] = [min(district.distance(placed.position, *edge) for edge in district.edges(AREA))
                                  for placed in dressed.placements]
    assert np.ptp(offsets_world) > GRID_SPACING_WORLD
    assert all(not district.contains_point(AREA, placed.position) for placed in dressed.placements)
    assert all(min(district.distance(placed.position, *edge) for edge in district.edges(AREA)) <= FRINGE_WIDTH_WORLD
               for placed in dressed.placements)


def _placed(name: str, x_world: float, footprint: district.Footprint, role: str) -> district.Placement:
    position: district.Point = (x_world, 0.0)
    return district.Placement(name, position, 0.0, district.rectangle(position, 0.0, footprint), role)


def test_wall_run_breaking_leaves_real_gaps() -> None:
    placements: tuple[district.Placement, ...] = tuple(
        _placed("WALL", index * WALL_SPACING_WORLD, WALL_FOOTPRINT, "walls")
        for index in range(WALL_MODULE_COUNT)
    )
    assert max(run.length_world for run in district.measure_placement_runs(placements, "walls")) > district.MAX_CONTINUOUS_WALL_RUN_WORLD
    broken: tuple[district.Placement, ...] = district.break_wall_runs(placements)
    assert len(broken) < len(placements)
    assert max(run.length_world for run in district.measure_placement_runs(broken, "walls")) <= district.MAX_CONTINUOUS_WALL_RUN_WORLD
    assert any(math.dist(first.position, second.position) > WALL_SPACING_WORLD
               for first, second in zip(broken, broken[1:]))


def test_same_type_cap_chooses_next_best_fitting_type() -> None:
    placements: tuple[district.Placement, ...] = tuple(
        _placed("FACADE_A", index * ROW_SPACING_WORLD, FOOTPRINT, "buildings")
        for index in range(ROW_MODULE_COUNT)
    )
    types: tuple[district.ObjectType, ...] = (
        district.ObjectType("FACADE_A", FOOTPRINT), district.ObjectType("FACADE_B", FOOTPRINT),
    )
    capped: tuple[district.Placement, ...] = district.cap_building_runs(placements, types)
    assert len(capped) == len(placements)
    assert any(placed.type_name == "FACADE_B" for placed in capped)
    assert max(len(run.indices) for run in district.measure_placement_runs(capped, "buildings")) <= district.MAX_SAME_BUILDING_RUN_COUNT


def test_single_type_palette_leaves_a_gap_at_the_cap() -> None:
    placements: tuple[district.Placement, ...] = tuple(
        _placed("FACADE_A", index * ROW_SPACING_WORLD, FOOTPRINT, "buildings")
        for index in range(ROW_MODULE_COUNT)
    )
    capped: tuple[district.Placement, ...] = district.cap_building_runs(
        placements, (district.ObjectType("FACADE_A", FOOTPRINT),),
    )
    assert len(capped) < len(placements)
    assert max(len(run.indices) for run in district.measure_placement_runs(capped, "buildings")) <= district.MAX_SAME_BUILDING_RUN_COUNT


def test_thin_strip_warning_names_calibrated_fraction(paved_context: AgentContext) -> None:
    strip: district.Polygon = ((400, 400), (2000, 400), (2000, 600), (400, 600))
    warnings: list[str] = _district_shape_warnings(paved_context.document, strip)
    assert any("thin strip" in warning and "MIN_DISTRICT_SHORT_LONG_SIDE_RATIO" in warning for warning in warnings)
    assert not any("thin strip" in warning for warning in _district_shape_warnings(paved_context.document, AREA))


def _convex_hull(points: list[district.Point]) -> district.Polygon:
    ordered: list[district.Point] = sorted(set(points))
    chains: list[list[district.Point]] = []
    for sequence in (ordered, list(reversed(ordered))):
        chain: list[district.Point] = []
        for point in sequence:
            while len(chain) >= 2:
                previous: np.ndarray = np.subtract(chain[-1], chain[-2])
                following: np.ndarray = np.subtract(point, chain[-2])
                if previous[0] * following[1] - previous[1] * following[0] > 0:
                    break
                chain.pop()
            chain.append(point)
        chains.append(chain[:-1])
    return tuple(chains[0] + chains[1])


def _read_shipped_placements(document: MapDocument, game: headless.Game) -> tuple[district.Placement, ...]:
    provider: TemplateProvider = headless.provider_for(document, game)
    placements: list[district.Placement] = []
    for placed in document.objects:
        name: str = provider.type_name(placed)
        if not name.startswith("PROP_"):
            continue
        is_building: bool = any(part in name for part in ("BUILD", "CIV_STRUCTURE", "BLOCK_", "HOUSE", "_HUT", "TOWER", "TEMPLE"))
        is_wall: bool = any(part in name for part in ("WALL", "TUNNEL", "CORNER_"))
        is_platform: bool = any(part in name for part in ("SQUARE_", "WALK_"))
        if not (is_building or is_wall or is_platform):
            continue
        extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(game.data, game.catalogue, name)
        footprint: district.Footprint = (
            extent.size_y_world, extent.size_x_world,
            -extent.centre_y_world - extent.size_y_world * district.HALF_RATIO,
            extent.centre_x_world - extent.size_x_world * district.HALF_RATIO,
        )
        placements.append(district.Placement(name, placed.position[:2], placed.rotation[2],
            district.rectangle(placed.position[:2], placed.rotation[2], footprint),
            "buildings" if is_building else "walls" if is_wall else "platform"))
    return tuple(placements)


def test_all_shipped_built_districts_fit_calibrated_caps() -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: headless.Game = headless.load_game(roots[0])
    district_count = 0
    for path in game.data.list("DATA/ART/MAPS/_MP_LAND_*.TED"):
        document: MapDocument = MapDocument.from_bytes(game.data.read(path), persist_cache=False)
        placements: tuple[district.Placement, ...] = _read_shipped_placements(document, game)
        building_count: int = sum(placed.role == "buildings" for placed in placements)
        wall_count: int = sum(placed.role == "walls" for placed in placements)
        if building_count < MIN_SETTLEMENT_BUILDINGS and wall_count < MIN_FORTIFICATION_MODULES:
            continue
        district_count += 1
        polygon: district.Polygon = _convex_hull([corner for placed in placements for corner in placed.footprint])
        bounds: tuple[float, float, float, float] = district.bounds(polygon)
        spans: tuple[float, float] = (bounds[2] - bounds[0], bounds[3] - bounds[1])
        wall_run_world: float = max((run.length_world for run in district.measure_placement_runs(placements, "walls")), default=0.0)
        same_type_count: int = max((len(run.indices) for run in district.measure_placement_runs(placements, "buildings")), default=0)
        paving_slots: list[int] = [index for index, name in enumerate(document.layer_names) if is_paving_texture(name)]
        interior: np.ndarray = masking.polygon_plane(polygon, document.layers.shape)
        paved_share: float = float(np.isin(document.layers[interior], paving_slots).mean())
        print(Path(path).name, paved_share, wall_run_world, same_type_count, min(spans) / max(spans), _find_touched_edges(document, polygon))
        assert SHIPPED_PAVED_SHARE_RANGE_RATIO[0] <= paved_share <= SHIPPED_PAVED_SHARE_RANGE_RATIO[1], path
        assert wall_run_world <= district.MAX_CONTINUOUS_WALL_RUN_WORLD, path
        assert same_type_count <= district.MAX_SAME_BUILDING_RUN_COUNT, path
        assert min(spans) / max(spans) >= district.MIN_DISTRICT_SHORT_LONG_SIDE_RATIO, path
        assert _find_touched_edges(document, polygon), path
    assert district_count >= MIN_CENSUS_DISTRICTS


def test_staggered_rows_cannot_evade_the_same_type_cap() -> None:
    offsets_world: tuple[float, ...] = (-district.RUN_LATERAL_TOLERANCE_WORLD, 0.0, district.RUN_LATERAL_TOLERANCE_WORLD)
    placements: tuple[district.Placement, ...] = tuple(
        district.Placement("FACADE_A", (index * ROW_SPACING_WORLD, offset), 0.0,
            district.rectangle((index * ROW_SPACING_WORLD, offset), 0.0, FOOTPRINT), "buildings")
        for index, offset in enumerate(offsets_world)
    )
    capped: tuple[district.Placement, ...] = district.cap_building_runs(
        placements, (district.ObjectType("FACADE_A", FOOTPRINT),),
    )
    assert max(len(run.indices) for run in district.measure_placement_runs(capped, "buildings")) <= district.MAX_SAME_BUILDING_RUN_COUNT

"""W10-routes regressions: ring-like closed routes, acyclic base approach roads, forget_path, the plan_layout trail
mesh and the small-cluster scatter presets. Synthetic maps only; the base-site test skips without the stock game."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from tededit import paths, placement_tools, scatter
from tededit.agent.authoring import layout_planner
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import regularity, tools_objects
from tededit.agent.tools_objects import ScatterPreview, compute_scatter
from tededit.document import MapDocument
from tededit.templates import TemplateChoice
from test_agent_frame_layout import FRAME_SEED, MAP_SIZES, land_context, layout_arguments, shaped_land_context
from test_agent_objects import object_context as object_context, SCATTER_ARGUMENTS
from test_agent_sites import BASE_0, PAD_SLOT, PLANET, ROAD_COLUMN_WORLD, ROAD_HALF_WIDTH_WORLD, ROAD_SLOT
from test_agent_sites import site_context as site_context, stock_game as stock_game

# The fake planet reference's land area: wide enough that the preset tests' few objects stay under the
# density warning, which these tests do not exercise.
PROFILE_AREA_HECTARES = 1000.0
SIDE_VERTICES = 101
CELL_WORLD_UNITS = 20.0
RING_CENTRE_CELL = 50
RING_RADIUS_CELLS = 35
STAR_ARM_COUNT = 5
STAR_INNER_RADIUS_RATIO = 0.35
OUTLINE_SAMPLE_COUNT = 1600
BASE_SITE_SEED = 5
LANDFORM_HEIGHT_WORLD = 200.0
LANDFORM_RADIUS_CELLS = 10
ROAD_TOP_WORLD = 3200.0
PRESET_DENSITY_PER_HECTARE = 4.0
# Since W17 the share is measured at the painted width (Dirt road paints 70 of 80); at the default 80 every trail on
# this three-capture map unbalanced the teams and the chosen attempt kept none, so the mesh test carves 100.
MESH_TRAIL_WIDTH_WORLD = 100.0
PRESET_POLYGON_WORLD: list[list[float]] = [[100., 100.], [600., 100.], [600., 600.], [100., 600.]]


def draw_outline(radius_cells: np.ndarray, angles: np.ndarray) -> np.ndarray:
    road: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool)
    columns: np.ndarray = np.rint(RING_CENTRE_CELL + radius_cells * np.cos(angles)).astype(int)
    rows: np.ndarray = np.rint(RING_CENTRE_CELL + radius_cells * np.sin(angles)).astype(int)
    road[rows, columns] = True
    return road


def star_outline() -> np.ndarray:
    """A mesh-like loop: five deep notches make it concave and far from any ellipse."""
    angles: np.ndarray = np.linspace(0.0, 2 * np.pi, OUTLINE_SAMPLE_COUNT, endpoint=False)
    # Alternate full and inner radius every half arm, joined by straight-ish ramps.
    arm_phase: np.ndarray = np.abs(((angles * STAR_ARM_COUNT / np.pi) % 2) - 1)
    radius: np.ndarray = RING_RADIUS_CELLS * (STAR_INNER_RADIUS_RATIO + (1 - STAR_INNER_RADIUS_RATIO) * arm_phase)
    return draw_outline(radius, angles)


def central_landform_world() -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    is_hill: np.ndarray = np.hypot(rows - RING_CENTRE_CELL, columns - RING_CENTRE_CELL) <= LANDFORM_RADIUS_CELLS
    return np.where(is_hill, LANDFORM_HEIGHT_WORLD, 0.0)


def find_routes(road: np.ndarray, heights_world: np.ndarray | None) -> list[regularity.Finding]:
    return regularity.find_closed_routes(road, np.array([CELL_WORLD_UNITS] * 2), heights_world=heights_world)


def test_round_ring_flags_even_around_a_landform() -> None:
    angles: np.ndarray = np.linspace(0.0, 2 * np.pi, OUTLINE_SAMPLE_COUNT, endpoint=False)
    ring: np.ndarray = draw_outline(np.full(angles.shape, float(RING_RADIUS_CELLS)), angles)
    findings: list[regularity.Finding] = find_routes(ring, central_landform_world())
    assert len(findings) == 1
    assert findings[0]["size"]["convexity_ratio"] >= regularity.MIN_RING_CONVEXITY_RATIO
    assert findings[0]["size"]["residual_ratio"] <= regularity.MAX_RING_ELLIPSE_RESIDUAL_RATIO


def test_mesh_cycle_around_a_landform_is_not_a_ring_road() -> None:
    assert find_routes(star_outline(), central_landform_world()) == []


def test_large_mesh_cycle_around_nothing_still_flags() -> None:
    findings: list[regularity.Finding] = find_routes(star_outline(), np.zeros((SIDE_VERTICES, SIDE_VERTICES)))
    assert len(findings) == 1
    assert findings[0]["size"]["area_map_ratio"] > regularity.MIN_BARE_RING_AREA_MAP_RATIO
    assert findings[0]["size"]["convexity_ratio"] < regularity.MIN_RING_CONVEXITY_RATIO


def store_paths(document: MapDocument, polylines: list[list[tuple[float, float]]]) -> None:
    stored: tuple[paths.StoredPath, ...] = tuple(
        paths.StoredPath(f"Path {index + 1}", tuple(points), paths.PRESETS["Dirt road"])
        for index, points in enumerate(polylines))
    document.set_sidecar(replace(document.sidecar, paths=stored), label="Store test paths")


def paint_road_column(context: AgentContext) -> None:
    run_tool(context, "paint_texture", {"slot": ROAD_SLOT, "polygon": [
        [ROAD_COLUMN_WORLD - ROAD_HALF_WIDTH_WORLD, 0.0], [ROAD_COLUMN_WORLD + ROAD_HALF_WIDTH_WORLD, 0.0],
        [ROAD_COLUMN_WORLD + ROAD_HALF_WIDTH_WORLD, ROAD_TOP_WORLD], [ROAD_COLUMN_WORLD - ROAD_HALF_WIDTH_WORLD, ROAD_TOP_WORLD]],
        "edge_roughness": 0.0})


@pytest.mark.parametrize("is_linked_to_base", (False, True))
def test_approach_joins_only_when_the_road_graph_stays_acyclic(site_context: AgentContext, is_linked_to_base: bool) -> None:
    column: list[tuple[float, float]] = [(ROAD_COLUMN_WORLD, 0.0), (ROAD_COLUMN_WORLD, ROAD_TOP_WORLD)]
    spur: list[tuple[float, float]] = [(BASE_0[0], BASE_0[1]), (ROAD_COLUMN_WORLD, BASE_0[1])]
    store_paths(site_context.document, [column, spur] if is_linked_to_base else [column])
    paint_road_column(site_context)
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "road_slot": ROAD_SLOT, "planet": PLANET, "seed": BASE_SITE_SEED})
    # Desert when stored roads already reach the plate no stub is drawn (it was a spur before), so no loop
    # can close either way.
    assert result.data["approach_joined"]
    assert result.data["approach_drawn"] is not is_linked_to_base
    if is_linked_to_base:
        assert "no approach stub drawn" in result.data["approach_note"]
        assert not any("spur" in warning for warning in result.data["warnings"])
    else:
        assert result.data["approach_note"].startswith("joins")


def test_forget_path_removes_one_record_in_one_undo_step() -> None:
    context: AgentContext = land_context(MAP_SIZES[0])
    document: MapDocument = context.document
    store_paths(document, [[(100.0, 100.0), (900.0, 100.0)], [(100.0, 500.0), (900.0, 500.0)]])
    heights: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, "forget_path", {"name": "Path 1"})
    assert [path.name for path in document.sidecar.paths] == ["Path 2"] == result.data["stored_paths"]
    np.testing.assert_array_equal(document.heights, heights)
    assert document.history.entries()[0][-1] == "Agent: Forget path"
    assert document.undo()
    assert [path.name for path in document.sidecar.paths] == ["Path 1", "Path 2"]
    with pytest.raises(AgentToolError, match="Path 1, Path 2"):
        run_tool(context, "forget_path", {"name": "Path 9"})


@pytest.fixture(scope="module")
def mesh_plans() -> tuple[ToolResult, ToolResult, ToolResult]:
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    arguments: dict[str, Any] = layout_arguments(context.document)
    plain: ToolResult = run_tool(context, "plan_layout", arguments)
    mesh_arguments: dict[str, Any] = {**arguments, "trail_mesh": True, "trail_width": MESH_TRAIL_WIDTH_WORLD}
    mesh: ToolResult = run_tool(context, "plan_layout", mesh_arguments)
    again: ToolResult = run_tool(context, "plan_layout", mesh_arguments)
    return plain, mesh, again


def test_trail_mesh_adds_looping_trails_toward_the_share(mesh_plans: tuple[ToolResult, ToolResult, ToolResult]) -> None:
    plain, mesh, _ = mesh_plans
    trails: list[dict[str, Any]] = [route for route in mesh.data["routes"] if route["kind"] == "trail"]
    assert trails and not any(route["kind"] == "trail" for route in plain.data["routes"])
    assert mesh.data["trail_share_ratio"] > plain.data["trail_share_ratio"]
    reached: bool = mesh.data["trail_share_ratio"] >= layout_planner.TRAIL_SHARE_RATIO
    assert reached or len(trails) == layout_planner.MAX_TRAIL_COUNT or "Trail mesh reached" in str(mesh.warning)
    assert mesh.data["checks"]["loop_problems"] == []
    # Trails that would unbalance the teams' capture distances are skipped.
    assert plain.data["checks"]["is_balanced"] and mesh.data["checks"]["is_balanced"]


def test_trail_mesh_is_deterministic_per_seed(mesh_plans: tuple[ToolResult, ToolResult, ToolResult]) -> None:
    _, mesh, again = mesh_plans
    assert mesh.data == again.data


@pytest.fixture
def preset_context(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    names: tuple[str, ...] = ("BUSH_A", "GRASS_A", "ROCK_SMALL", "FALLEN_LOG", "TREE_SMALL",
                              *tools_objects.TEMPERATE_ROCK_FALLBACK_TYPES)
    choices: list[TemplateChoice] = object_context.provider.choices()
    replacements: dict[str, TemplateChoice] = {name: replace(choices[0], name=name) for name in names}
    monkeypatch.setattr(object_context.provider, "choices", lambda: list(replacements.values()))
    monkeypatch.setattr(placement_tools, "measure_model_extent", lambda game, catalogue, name:
        placement_tools.ModelExtent(20., 20., 0., 0., 20., 20.))
    object_context.game = Mock(mod=None)
    return object_context


def use_profile(monkeypatch: pytest.MonkeyPatch, planet: str, names: tuple[str, ...]) -> None:
    monkeypatch.setattr(tools_objects.fields, "read_value", lambda *args: planet)
    profile: SimpleNamespace = SimpleNamespace(kind="land", area_hectares=PROFILE_AREA_HECTARES,
                                               prop_types=tuple(SimpleNamespace(name=name, count=10) for name in names))
    monkeypatch.setattr(tools_objects.reference, "profile_planet", Mock(return_value=(profile,)))


def preset_arguments(preset: str) -> dict[str, object]:
    arguments: dict[str, object] = {key: value for key, value in SCATTER_ARGUMENTS.items()
                                    if key not in ("types_with_weights", "cluster_count")}
    return {**arguments, "preset": preset, "polygon": PRESET_POLYGON_WORLD,
            "density_per_hectare": PRESET_DENSITY_PER_HECTARE, "min_spacing": 0.}


@pytest.mark.parametrize(("preset", "expected"), (("desert_scrub", {"BUSH_A", "ROCK_SMALL"}),
                                                  ("forest_floor", {"GRASS_A", "FALLEN_LOG"})))
def test_floor_presets_use_small_clusters(preset_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
                                          preset: str, expected: set[str]) -> None:
    use_profile(monkeypatch, "TestPlanet", ("BUSH_A", "GRASS_A", "ROCK_SMALL", "FALLEN_LOG", "TREE_SMALL"))
    preview: ScatterPreview = compute_scatter(preset_context, preset_arguments(preset))
    used: set[str] = {choice.name for choice in preview.choices}
    assert "TREE_SMALL" not in used and used & expected
    area_hectares: float = regularity.calculate_polygon_area(np.asarray(PRESET_POLYGON_WORLD)) / scatter.AREA_UNIT
    expected_centres: int = int(np.ceil(area_hectares * PRESET_DENSITY_PER_HECTARE / tools_objects.PRESET_CLUSTER_OBJECTS_PER_CENTRE))
    assert len(preview.centres) == expected_centres
    low, high = tools_objects.PRESET_CLUSTER_RADIUS_RANGE_WORLD
    assert low <= preview.cluster_radius_world <= high


def test_temperate_rock_outcrop_falls_back_to_stock_rock_clusters(preset_context: AgentContext,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    use_profile(monkeypatch, "Endor", ("TREE_SMALL", "GRASS_A"))
    preview: ScatterPreview = compute_scatter(preset_context, preset_arguments("rock_outcrop"))
    used: set[str] = {choice.name for choice in preview.choices}
    assert used and used <= set(tools_objects.TEMPERATE_ROCK_FALLBACK_TYPES)
    use_profile(monkeypatch, "Tatooine", ("TREE_SMALL", "GRASS_A"))
    with pytest.raises(AgentToolError, match="no suitable rock_outcrop"):
        compute_scatter(preset_context, preset_arguments("rock_outcrop"))

"""Organic agent defaults and atomic history; fixtures never use real profile settings."""
from dataclasses import asdict

import numpy as np
import pytest

from tededit import paths, shaping, terrain_noise
from tededit.agent import AgentContext, AgentToolError, run_tool
from tededit.document import MapDocument, PathPlan
from test_agent_paint import paint_context  # noqa: F401
from test_agent_registry import land_context  # noqa: F401

SEED = 42
OTHER_SEED = 73
WIDTH_WORLD = 200.0
START_WORLD = (40.0, 300.0)
END_WORLD = (600.0, 300.0)
POINTS = (START_WORLD, END_WORLD)
# Bent past half the width so the straight-terrain refusal does not block repeat runs.
BENT_MIDPOINT_WORLD = (320.0, 420.0)
BENT_POINTS = (START_WORLD, BENT_MIDPOINT_WORLD, END_WORLD)
POLYGON = ((80.0, 80.0), (480.0, 80.0), (480.0, 480.0), (80.0, 480.0))
MIN_DEPARTURE_WORLD = 2.0
VARIATION_RATIO = 0.8
GRID_SIDE = 33
AMPLITUDE_WORLD = 80.0
FEATURE_SCALE_WORLD = 200.0
PLATEAU_FALLOFF_WORLD = 100.0
SAND_SLOT = 2


def test_meander_endpoints_seed_and_zero() -> None:
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = terrain_noise.meander_curve(POINTS, WIDTH_WORLD, VARIATION_RATIO, SEED)
    np.testing.assert_array_equal(curve[[0, -1]], POINTS)
    assert np.max(np.abs(curve[:, 1] - START_WORLD[1])) > MIN_DEPARTURE_WORLD
    np.testing.assert_array_equal(curve, terrain_noise.meander_curve(POINTS, WIDTH_WORLD, VARIATION_RATIO, SEED)[0])
    assert not np.array_equal(curve, terrain_noise.meander_curve(POINTS, WIDTH_WORLD, VARIATION_RATIO, OTHER_SEED)[0])
    np.testing.assert_array_equal(terrain_noise.meander_curve(POINTS, WIDTH_WORLD, 0, SEED)[0], paths.curve_of(POINTS)[0])
    factors: np.ndarray = terrain_noise.width_factors(arc, WIDTH_WORLD, VARIATION_RATIO, SEED)
    assert np.ptp(factors) > 0
    assert np.all(np.abs(factors - 1) <= VARIATION_RATIO)
    np.testing.assert_array_equal(terrain_noise.width_factors(arc, WIDTH_WORLD, 0, SEED), np.ones_like(arc))


def test_dirt_road_slot_refusal_and_history(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    arguments: dict[str, object] = {"points": list(map(list, POINTS)), "recipe": "Dirt road"}
    with pytest.raises(AgentToolError, match="available slots:.*sand"):
        run_tool(paint_context, "carve_path", arguments)
    plane: str = "layers"
    before: np.ndarray = document.layers.copy()
    run_tool(paint_context, "carve_path", {**arguments, "texture_slot": SAND_SLOT, "width": WIDTH_WORLD})
    assert np.any(document.layers == SAND_SLOT)
    stored: paths.StoredPath = document.sidecar.paths[-1]
    assert isinstance(stored.recipe, paths.OrganicRecipe)
    assert stored.recipe.width_variation > 0
    assert stored.recipe.width == WIDTH_WORLD
    decoded: paths.StoredPath | None = paths.path_from_json(paths.path_to_json(stored))[0]
    assert decoded is not None
    assert asdict(decoded.recipe) == asdict(stored.recipe)
    after: np.ndarray = document.layers.copy()
    assert document.history.entries() == (("Agent: Carve path",), ())
    assert document.undo()
    np.testing.assert_array_equal(getattr(document, plane), before)
    assert not document.sidecar.paths
    assert document.redo()
    np.testing.assert_array_equal(getattr(document, plane), after)
    assert document.sidecar.paths[-1] == stored


def test_polygon_roughness_and_seed() -> None:
    smooth: np.ndarray = terrain_noise.polygon_paint_weight(POLYGON, (GRID_SIDE, GRID_SIDE), 0, SEED)
    rough: np.ndarray = terrain_noise.polygon_paint_weight(POLYGON, (GRID_SIDE, GRID_SIDE), VARIATION_RATIO, SEED)
    assert np.any((smooth > 0) != (rough > 0))
    np.testing.assert_array_equal(rough, terrain_noise.polygon_paint_weight(POLYGON, (GRID_SIDE, GRID_SIDE), VARIATION_RATIO, SEED))
    assert not np.array_equal(rough, terrain_noise.polygon_paint_weight(POLYGON, (GRID_SIDE, GRID_SIDE), VARIATION_RATIO, OTHER_SEED))


@pytest.mark.parametrize("tool", ["paint_texture", "plateau", "shape_landform"])
def test_organic_defaults_undo_redo_and_seed(paint_context: AgentContext, tool: str) -> None:
    document: MapDocument = paint_context.document
    arguments: dict[str, object]
    if tool == "paint_texture":
        arguments = {"polygon": list(map(list, POLYGON)), "slot": SAND_SLOT, "seed": SEED}
    elif tool == "plateau":
        arguments = {"polygon": list(map(list, POLYGON)), "height": AMPLITUDE_WORLD, "falloff": PLATEAU_FALLOFF_WORLD, "seed": SEED}
    else:
        arguments = {"kind": "canyon", "points": list(map(list, BENT_POINTS)),
                     "width": WIDTH_WORLD, "amplitude": AMPLITUDE_WORLD, "feature_scale": FEATURE_SCALE_WORLD,
                     "edge_roughness": VARIATION_RATIO, "seed": SEED}
    plane: str = "layers" if tool == "paint_texture" else "heights"
    before: np.ndarray = getattr(document, plane).copy()
    run_tool(paint_context, tool, arguments)
    after: np.ndarray = getattr(document, plane).copy()
    assert np.any(after != before)
    assert len(document.history.entries()[0]) == 1
    assert document.undo()
    np.testing.assert_array_equal(getattr(document, plane), before)
    assert document.redo()
    np.testing.assert_array_equal(getattr(document, plane), after)
    assert document.undo()
    run_tool(paint_context, tool, arguments)
    np.testing.assert_array_equal(getattr(document, plane), after)
    if tool != "shape_landform":
        assert document.undo()
        run_tool(paint_context, tool, {**arguments, "edge_roughness": 0})
        assert np.any(getattr(document, plane) != after)


def test_three_point_canyon_tapers_and_meanders() -> None:
    points: tuple[tuple[float, float], ...] = (START_WORLD, (320.0, 300.0), END_WORLD)
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "canyon", AMPLITUDE_WORLD, FEATURE_SCALE_WORLD, VARIATION_RATIO, SEED)
    window: shaping.Window | None = terrain_noise.landform_window(
        np.zeros((GRID_SIDE, GRID_SIDE)), spec, points=points, width_world=WIDTH_WORLD)
    assert window is not None
    weight: np.ndarray = np.zeros((GRID_SIDE, GRID_SIDE))
    weight[window.rows, window.cols] = window.weight
    # Local tangent endcaps avoid the old control-box clipping of curved canyons.
    assert weight[int(START_WORLD[1] / shaping.CELL), int(START_WORLD[0] / shaping.CELL)] == 0
    assert weight[int(END_WORLD[1] / shaping.CELL), int(END_WORLD[0] / shaping.CELL)] == 0
    assert np.max(weight) > 0
    active_cols: np.ndarray = np.flatnonzero(np.any(weight > 0, axis=0))
    row_world: np.ndarray = np.arange(GRID_SIDE)[:, None] * shaping.CELL
    centres_world: np.ndarray = np.sum(weight[:, active_cols] * row_world, axis=0) / np.sum(weight[:, active_cols], axis=0)
    assert np.ptp(centres_world) > MIN_DEPARTURE_WORLD


def test_zero_variation_preserves_editor_plan(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    path: paths.StoredPath = paths.StoredPath("Straight", POINTS, paths.PRESETS["Path carve"])
    plan: PathPlan = document.plan_path(path, index=None)
    run_tool(land_context, "carve_path", {"recipe": "Path carve", "points": list(map(list, POINTS)),
                                         "meander": 0, "width_variation": 0})
    np.testing.assert_array_equal(document.heights[plan.rows, plan.cols], plan.final["heights"])
    assert document.sidecar.paths[-1].points == POINTS


def test_width_variation_changes_corridor_profile() -> None:
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(POINTS)
    recipe: paths.OrganicRecipe = paths.OrganicRecipe(width=WIDTH_WORLD, bank=0, texture=True,
        texture_width=WIDTH_WORLD, width_variation=VARIATION_RATIO, seed=SEED)
    field: paths.PathField | None = paths.path_field(curve, arc, (GRID_SIDE, GRID_SIDE), paths.reach_of(recipe))
    assert field is not None
    world: np.ndarray = np.zeros((GRID_SIDE, GRID_SIDE))
    centre: np.ndarray = np.zeros(len(arc))
    plan: paths.CorridorPlan = paths.corridor(field, world, recipe, centre, arc)
    active_cols: np.ndarray = np.flatnonzero(np.any(plan.texture, axis=0))
    assert np.ptp(np.sum(plan.texture[:, active_cols], axis=0)) > 0
    assert np.ptp(np.sum(plan.window.weight[:, active_cols] > 0, axis=0)) > 0
    assert paths.corridor_reach(recipe) >= WIDTH_WORLD / 2


def test_negative_path_seed_is_repeatable(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    arguments: dict[str, object] = {"recipe": "Dirt road", "texture_slot": SAND_SLOT,
        "points": list(map(list, BENT_POINTS)), "seed": -SEED}
    run_tool(paint_context, "carve_path", arguments)
    after: np.ndarray = document.layers.copy()
    assert document.undo()
    run_tool(paint_context, "carve_path", arguments)
    np.testing.assert_array_equal(document.layers, after)


def test_canyon_map_edge_ends_stay_open() -> None:
    map_max_world: float = (GRID_SIDE - 1) * shaping.CELL
    points: tuple[tuple[float, float], ...] = ((0.0, START_WORLD[1]), (map_max_world, START_WORLD[1]))
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "canyon", AMPLITUDE_WORLD, FEATURE_SCALE_WORLD, VARIATION_RATIO, SEED)
    window: shaping.Window | None = terrain_noise.landform_window(
        np.zeros((GRID_SIDE, GRID_SIDE)), spec, points=points, width_world=WIDTH_WORLD)
    assert window is not None
    assert np.any(window.weight[:, 0] > 0)
    assert np.any(window.weight[:, -1] > 0)

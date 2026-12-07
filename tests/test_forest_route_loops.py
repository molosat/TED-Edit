"""Measured forest loop regressions; synthetic geometry only, without shipped assets."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from tededit import shaping
from tededit.agent.authoring import layout_planner, route_profile
from tededit.agent import regularity, tools_layout
from test_agent_frame_layout import MAP_SIZES, layout_arguments, shaped_land_context
from tededit.agent.registry import AgentContext

SIDE_CELLS = 201
CENTRE_CELLS = SIDE_CELLS // 2
LOOP_RADIUS_CELLS = 37.0
ELLIPSE_STRETCH_RATIO = 1.8
OUTLINE_SAMPLES = 1600
FULL_TURN_RADIANS = 2 * np.pi
HILL_HEIGHT_WORLD = 80.0
HILL_RADIUS_CELLS = 15.0
EXIT_REACH_CELLS = 20
EXIT_COUNT = 6
SEED = 73
PAINTED_WIDTH_WORLD = 100.0
# A 14.5%-area synthetic face with about 0.126 ellipse residual exercises Honoghr-like indentation.
INDENTED_LOOP_RADIUS_SCALE_RATIO = 1.15
INDENTATION_RADIUS_RATIO = 0.19
INDENTATION_LOBE_COUNT = 3
INDENTED_EXIT_REACH_CELLS = 10


def build_loop(is_round: bool, *, is_indented: bool = False) -> tuple[np.ndarray, np.ndarray]:
    angles: np.ndarray = np.linspace(0, FULL_TURN_RADIANS, OUTLINE_SAMPLES)
    stretch: float = 1.0 if is_round else ELLIPSE_STRETCH_RATIO
    radius_cells: float = LOOP_RADIUS_CELLS / np.sqrt(stretch)
    indentation_ratio: float = INDENTATION_RADIUS_RATIO if is_indented else 0.0
    if is_indented:
        radius_cells *= INDENTED_LOOP_RADIUS_SCALE_RATIO
    outline_radii: np.ndarray = radius_cells * (1 + indentation_ratio * np.cos(INDENTATION_LOBE_COUNT * angles))
    columns: np.ndarray = CENTRE_CELLS + outline_radii * stretch * np.cos(angles)
    rows: np.ndarray = CENTRE_CELLS + outline_radii * np.sin(angles)
    road: np.ndarray = np.zeros((SIDE_CELLS, SIDE_CELLS), dtype=bool)
    road[np.rint(rows).astype(int), np.rint(columns).astype(int)] = True
    if not is_round:
        angle: float
        for angle in np.linspace(0, FULL_TURN_RADIANS, EXIT_COUNT, endpoint=False):
            exit_radius_cells: float = radius_cells * (1 + indentation_ratio * np.cos(INDENTATION_LOBE_COUNT * angle))
            exit_reach_cells: int = INDENTED_EXIT_REACH_CELLS if is_indented else EXIT_REACH_CELLS
            radii: np.ndarray = np.linspace(exit_radius_cells, exit_radius_cells + exit_reach_cells, OUTLINE_SAMPLES)
            exit_columns: np.ndarray = np.rint(CENTRE_CELLS + radii * stretch * np.cos(angle)).astype(int)
            exit_rows: np.ndarray = np.rint(CENTRE_CELLS + radii * np.sin(angle)).astype(int)
            road[exit_rows, exit_columns] = True
    grid_rows: np.ndarray
    grid_columns: np.ndarray
    grid_rows, grid_columns = np.indices(road.shape)
    hill: np.ndarray = np.hypot(grid_rows - CENTRE_CELLS, grid_columns - CENTRE_CELLS) < HILL_RADIUS_CELLS
    return road, hill * HILL_HEIGHT_WORLD


def test_round_road_around_one_hill_is_flagged() -> None:
    road: np.ndarray
    heights: np.ndarray
    road, heights = build_loop(True)
    findings: list[regularity.Finding] = regularity.find_closed_routes(
        road, np.asarray((shaping.CELL, shaping.CELL)), heights_world=heights)
    assert len(findings) == 1


def test_endor_sized_connected_landform_face_is_not_flagged() -> None:
    # A roughly 10% face with varying radius and six exits matches Endor's large-cell measurements.
    road: np.ndarray
    heights: np.ndarray
    road, heights = build_loop(False)
    assert not regularity.find_closed_routes(
        road, np.asarray((shaping.CELL, shaping.CELL)), heights_world=heights)


def test_large_indented_connected_face_is_not_a_compact_ring() -> None:
    road: np.ndarray
    heights: np.ndarray
    road, heights = build_loop(False, is_indented=True)
    assert not regularity.find_closed_routes(
        road, np.asarray((shaping.CELL, shaping.CELL)), heights_world=heights)


def test_planner_with_learned_loops_has_no_flagged_loop() -> None:
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    request: layout_planner.LayoutRequest = tools_layout.read_layout_request(context, layout_arguments(context.document))
    request = replace(request, seed=SEED, is_trail_mesh=True, trail_width_world=PAINTED_WIDTH_WORLD,
                      route_profile=replace(route_profile.NO_ROUTE_PROFILE, has_loops=True))
    terrain: layout_planner.Terrain = tools_layout.read_terrain(context.document, request)
    plan: layout_planner.LayoutPlan = layout_planner.plan_layout(terrain, request)
    grid: layout_planner.CoarseGrid = layout_planner.build_coarse_grid(terrain, request, SEED)
    assert plan.routes
    assert not layout_planner.find_route_loop_problems(grid, request, [route.cells for route in plan.routes])

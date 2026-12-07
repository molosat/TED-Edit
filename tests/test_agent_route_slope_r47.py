"""apply_layout regrades every stored road run over the climb limit, painted
tails included, without touching recorded plates; the playability report lists every over-limit run; regrade_route
clears an even incline that repeated smoothing cannot. a regrade keeps a neighbouring route under the
limit, and a steep hump with level ends is an incline, not a bump. Synthetic maps; the slope rule needs the format
kernel."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from gameplay_helpers import gameplay_map, provider_for, record
from generator_helpers import generator_map
from tededit import headless, paths, shaping, slope_map, slope_rule
from tededit.agent.authoring import layout_planner
from tededit.agent import AgentContext, ToolResult, playability, reference, river_crossings, run_tool, tools_layout
from tededit.document import MapDocument
from test_agent_frame_layout import FLAT_MAP_VERTICES, layout_arguments

SIDE_VERTICES = 101
FULL_BOUNDS_WORLD = ((20.0, 20.0), (1980.0, 1980.0))
LEFT_BASE_WORLD = (500.0, 1000.0)
RIGHT_BASE_WORLD = (1500.0, 1000.0)
ROUTE_ROW_WORLD = 1000.0
SECOND_ROUTE_ROW_WORLD = 1400.0
ROUTE_START_X_WORLD = 100.0
ROUTE_END_X_WORLD = 1900.0
# An even incline about 20 degrees steep (over the 16.26-degree climb limit) per incline in the report map.
INCLINE_GRADE_DEGREES = 20.0
# An incline across the rows has no fall across a route along a row; allow rounding.
FLAT_CROSS_FALL_MAX_DEGREES = 1.0
REPORT_INCLINE_COLUMNS: tuple[tuple[int, int], ...] = ((30, 40), (60, 66))
# The long incline of the smoothing test: 600 world units, too long for a 180-radius smooth to flatten.
LONG_INCLINE_COLUMNS = (35, 65)
SMOOTH_RADIUS_WORLD = 180.0
SMOOTH_STRENGTH_RATIO = 0.8
SMOOTH_ROUNDS = 6
# The plate-rim map (FLAT_MAP_VERTICES square, 2480 world units): a raised block in the north-east corner whose
# east edge is a rim between two recorded plates, the higher plate west of it and the lower one east of it.
RIM_RISE_WORLD = 35.0
BLOCK_X_WORLD = (1300.0, 1500.0, 1900.0, 2000.0)   # foot, top start, rim top, rim foot
BLOCK_Y_WORLD = (400.0, 600.0)                       # top end, foot
HIGH_PLATE_WORLD = ((1550.0, 100.0), (1850.0, 100.0), (1850.0, 300.0), (1550.0, 300.0))
LOW_PLATE_WORLD = ((2050.0, 100.0), (2400.0, 100.0), (2400.0, 300.0), (2050.0, 300.0))
TAIL_WORLD: tuple[tuple[float, float], ...] = ((1700.0, 200.0), (1975.0, 200.0), (2250.0, 200.0))
# a review Path 19 (neighbour test): a wall WALL_RISE_WORLD high from WALL_COLUMNS[0] to WALL_COLUMNS[1] that a
# route along ROUTE_ROW_WORLD climbs; regrading it ramps hundreds of units either side, across a second route that
# runs north-south over the wall's flat top at NEIGHBOUR_X_WORLD.
WALL_COLUMNS = (50, 52)
WALL_RISE_WORLD = 80.0
NEIGHBOUR_X_WORLD = 1100.0
NEIGHBOUR_START_Y_WORLD = 200.0
NEIGHBOUR_END_Y_WORLD = 1800.0
# a review Path 19 (bump test): a hump across the route, per column from HUMP_START_COLUMN: up 80 world units and
# nearly all the way down again within six cells, so the run's ends sit level while it climbs over 40 degrees.
HUMP_START_COLUMN = 50
HUMP_PROFILE_WORLD: tuple[float, ...] = (40.0, 80.0, 78.0, 40.0)
# an earlier forest test Path 25 beside Path 14 (parallel test): two Grade only roads (80 wide, 40 banks) this far apart, so the
# second's bank reaches the first's centre, over ground rising across them under the climb limit and waving along
# them. The old carve left 26 degrees on the first road's centre.
PARALLEL_ROUTE_GAP_WORLD = 80.0
PARALLEL_CROSS_SLOPE_DEGREES = 14.0
PARALLEL_WAVE_AMPLITUDE_WORLD = 30.0
PARALLEL_WAVE_WORLD_PER_RADIAN = 300.0
# Beds end in square steps down to the ungraded ground; the steps between neighbours lie inside this square
# window round the first road's middle.
MIDDLE_WINDOW_HALF_SIZE_WORLD = 600.0
# The junction test: a trail leaving the first road northward from its middle, up ground rising this steeply and
# waving this much along the road. The road keeps its bed, cut level into the slope, so the trail climbs out of the
# cut on its own grade, starting from the road's bed. Steeper slopes cut deeper: at 10 degrees the climb out of
# this 80-wide road's cut reached 16.6, over the limit.
TEE_CROSS_SLOPE_DEGREES = 8.0
TEE_WAVE_AMPLITUDE_WORLD = 20.0
TEE_WAVE_WORLD_PER_RADIAN = 250.0
TEE_TRAIL_LENGTH_WORLD = 800.0
HALF_RATIO = 0.5


def _read_height_scale() -> float:
    """World units per height count, the kernel's constant every test map shares."""
    return float(gameplay_map([]).height_scale)


def _incline_heights(columns: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Heights rising INCLINE_GRADE_DEGREES over each column span, flat between them, the same on every row."""
    rise_per_cell_counts: float = (np.tan(np.radians(INCLINE_GRADE_DEGREES)) * shaping.CELL
                                   / _read_height_scale())
    steps: np.ndarray = np.zeros(SIDE_VERTICES)
    for first, last in columns:
        steps[first:last] = rise_per_cell_counts
    profile: np.ndarray = np.concatenate(([0.0], np.cumsum(steps)[:-1]))
    return np.tile(np.rint(profile), (SIDE_VERTICES, 1)).astype(np.int16)


def _route_document(columns: tuple[tuple[int, int], ...], rows_world: tuple[float, ...]) -> MapDocument:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*LEFT_BASE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*RIGHT_BASE_WORLD, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD, heights=_incline_heights(columns))
    stored: tuple[paths.StoredPath, ...] = tuple(
        paths.StoredPath(f"Path {index}", ((ROUTE_START_X_WORLD, row), (ROUTE_END_X_WORLD, row)), paths.Recipe())
        for index, row in enumerate(rows_world, 1))
    document.sidecar = replace(document.sidecar, paths=stored)
    return document


def test_report_lists_every_over_limit_run() -> None:
    document: MapDocument = _route_document(REPORT_INCLINE_COLUMNS, (ROUTE_ROW_WORLD, SECOND_ROUTE_ROW_WORLD))
    runs: tuple[playability.RouteSlopeRun, ...] = playability.list_over_limit_route_runs(document)
    assert sorted(run.path_name for run in runs) == ["Path 1", "Path 1", "Path 2", "Path 2"]
    limit_degrees: float = slope_map.threshold_degrees()
    for run in runs:
        assert run.peak_slope_degrees > limit_degrees
        assert run.along_grade_degrees > limit_degrees and run.cross_fall_degrees < FLAT_CROSS_FALL_MAX_DEGREES
        assert run.arc_end_world > run.arc_start_world
        assert run.is_incline
    result: ToolResult = run_tool(AgentContext(document, None, provider_for(document)), "playability_report", {})
    warning: str = next(warning for warning in result.data["warnings"] if "climb limit" in warning)
    assert warning.count("'Path 1' arc") == 2 and warning.count("'Path 2' arc") == 2
    assert "regrade_route" in warning
    assert len(result.data["over_limit_route_runs"]) == len(runs)


def test_regrade_route_clears_incline_smoothing_cannot() -> None:
    document: MapDocument = _route_document((LONG_INCLINE_COLUMNS,), (ROUTE_ROW_WORLD,))
    context: AgentContext = AgentContext(document, None, provider_for(document))
    limit_degrees: float = slope_map.threshold_degrees()
    for _ in range(SMOOTH_ROUNDS):
        steepest: playability.SteepestRoutePoint | None = playability.find_steepest_route_point(document)
        assert steepest is not None
        run_tool(context, "sculpt", {"op": "smooth", "centre": list(steepest.position_world),
                                     "radius": SMOOTH_RADIUS_WORLD, "strength": SMOOTH_STRENGTH_RATIO})
    assert playability.measure_route_max_slope_degrees(document) > limit_degrees
    result: ToolResult = run_tool(context, "regrade_route", {"path": "Path 1"})
    assert not result.data["unregraded"]
    assert result.data["regraded_spans"]
    assert playability.measure_route_max_slope_degrees(document) <= limit_degrees
    assert document.history.entries()[0][-1] == "Agent: Regrade route"


def _rim_heights() -> np.ndarray:
    """The raised block: RIM_RISE_WORLD over its top, gentle (about 10 degrees) to the west and south, and a
    100-unit rim (about 19 degrees) on its east edge between the plates."""
    columns: np.ndarray = np.arange(FLAT_MAP_VERTICES) * shaping.CELL
    foot_x, top_x, rim_top_x, rim_foot_x = BLOCK_X_WORLD
    across: np.ndarray = np.interp(columns, (foot_x, top_x, rim_top_x, rim_foot_x), (0.0, 1.0, 1.0, 0.0))
    down: np.ndarray = np.interp(columns, BLOCK_Y_WORLD, (1.0, 0.0))
    return np.rint(np.outer(down, across) * RIM_RISE_WORLD / _read_height_scale()).astype(np.int16)


def _record_plates(document: MapDocument) -> None:
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[reference.BASE_PLATE_AREAS_KEY] = json.dumps([[list(point) for point in plate]
                                                        for plate in (HIGH_PLATE_WORLD, LOW_PLATE_WORLD)])
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Record plates")


def test_apply_layout_regrades_painted_tail_over_plate_rim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = generator_map(tmp_path, FLAT_MAP_VERTICES, heights=_rim_heights())
    _record_plates(document)
    document.save()
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    arguments: dict[str, Any] = layout_arguments(document, lane_count=1, choke_count=0)
    run_tool(context, "plan_layout", arguments)
    original_carve: Callable[..., tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]] = (
        tools_layout.carve_routes)

    def carve_with_painted_tail(*carve_arguments: Any) -> tuple[np.ndarray, np.ndarray, list[np.ndarray],
                                                                  list[np.ndarray]]:
        """The real carve plus one road whose whole curve is a painted tail over the rim: carved curves leave it
        out, as carve_routes leaves out a trail's tail into a clearing."""
        heights, painted, carved_curves, road_curves = original_carve(*carve_arguments)
        return heights, painted, carved_curves, [*road_curves, paths.curve_of(TAIL_WORLD)[0]]

    monkeypatch.setattr(tools_layout, "carve_routes", carve_with_painted_tail)
    plates: np.ndarray = reference.protected_plate_mask(document)
    plate_heights: np.ndarray = document.heights[plates].copy()
    assert playability.find_steepest_route_point(document) is None
    result: ToolResult = run_tool(context, "apply_layout", {**arguments, "recipe": tools_layout.GRADE_ONLY_RECIPE})
    tail_name: str = tools_layout.read_layout_path_names(document)[-1]
    assert not [run for run in playability.list_over_limit_route_runs(document) if run.path_name == tail_name]
    assert tail_name in {run["path_name"] for run in result.data["route_regrade"]["regraded_spans"]}
    np.testing.assert_array_equal(document.heights[plates], plate_heights)
    assert document.history.entries()[0][-1] == "Agent: Apply layout"


def _profile_document(column_heights_world: np.ndarray, extra_paths: tuple[paths.StoredPath, ...]) -> MapDocument:
    """The report map with the same height profile on every row, a route along ROUTE_ROW_WORLD and extra_paths."""
    heights: np.ndarray = np.tile(np.rint(column_heights_world / _read_height_scale()), (SIDE_VERTICES, 1))
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*LEFT_BASE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*RIGHT_BASE_WORLD, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD, heights=heights.astype(np.int16))
    route: paths.StoredPath = paths.StoredPath(
        "Path 1", ((ROUTE_START_X_WORLD, ROUTE_ROW_WORLD), (ROUTE_END_X_WORLD, ROUTE_ROW_WORLD)), paths.Recipe())
    document.sidecar = replace(document.sidecar, paths=(route, *extra_paths))
    return document


def test_regrade_keeps_neighbouring_route_under_limit() -> None:
    """a review Path 19 read 0 runs left, then 65 degrees after neighbouring trails were regraded across it. A ramp
    keeps the other routes' beds, and the neighbour stays under the limit."""
    columns: np.ndarray = np.arange(SIDE_VERTICES)
    wall_world: np.ndarray = np.interp(columns, WALL_COLUMNS, (0.0, WALL_RISE_WORLD))
    neighbour: paths.StoredPath = paths.StoredPath(
        "Path 2", ((NEIGHBOUR_X_WORLD, NEIGHBOUR_START_Y_WORLD), (NEIGHBOUR_X_WORLD, NEIGHBOUR_END_Y_WORLD)),
        paths.Recipe())
    document: MapDocument = _profile_document(wall_world, (neighbour,))
    assert [run.path_name for run in playability.list_over_limit_route_runs(document)] == ["Path 1"]
    run_tool(AgentContext(document, None, provider_for(document)), "regrade_route", {"path": "Path 1"})
    assert not [run for run in playability.list_over_limit_route_runs(document) if run.path_name == "Path 2"]


def test_steep_hump_is_not_called_a_bump() -> None:
    """a 77-unit wall climbed at 43 degrees along the route, with ends that sat nearly level, was
    filed a bump to smooth. A run whose grade along the route at its peak is over the limit is an incline."""
    column_heights_world: np.ndarray = np.zeros(SIDE_VERTICES)
    column_heights_world[HUMP_START_COLUMN:HUMP_START_COLUMN + len(HUMP_PROFILE_WORLD)] = HUMP_PROFILE_WORLD
    document: MapDocument = _profile_document(column_heights_world, ())
    runs: tuple[playability.RouteSlopeRun, ...] = playability.list_over_limit_route_runs(document)
    assert len(runs) == 1
    run: playability.RouteSlopeRun = runs[0]
    assert run.along_grade_degrees > slope_map.threshold_degrees()
    assert run.is_incline
    assert "regrade_route" in playability.describe_route_slope_run(run)


def _rolling_slope_heights(cross_slope_degrees: float, wave_amplitude_world: float,
                           wave_world_per_radian: float) -> np.ndarray:
    """Ground rising cross_slope_degrees northward, across roads along x, and waving along them (wave_amplitude_world
    one radian of its phase per wave_world_per_radian of x)."""
    positions_world: np.ndarray = np.arange(SIDE_VERTICES) * shaping.CELL
    across_world: np.ndarray = np.tan(np.radians(cross_slope_degrees)) * positions_world
    wave_world: np.ndarray = wave_amplitude_world * np.sin(positions_world / wave_world_per_radian)
    return np.rint((across_world[:, None] + wave_world[None, :]) / _read_height_scale()).astype(np.int16)


def _carve_steepest_middle_slopes_degrees(heights: np.ndarray, routes: tuple[layout_planner.Route, ...]
                                          ) -> list[float]:
    """Each route's steepest centre-line vertex inside the middle stretch, after carve_routes grades them in turn
    with the Grade only recipe over heights."""
    document: MapDocument = gameplay_map([], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD, heights=heights)
    recipe: paths.OrganicRecipe = tools_layout.build_road_recipe(document, {"recipe": tools_layout.GRADE_ONLY_RECIPE})
    no_holds: river_crossings.RouteHolds = river_crossings.RouteHolds(
        np.zeros(document.heights.shape, dtype=bool), np.zeros(document.heights.shape, dtype=bool))
    carved_heights: np.ndarray
    carved_curves: list[np.ndarray]
    carved_heights, _, carved_curves, _ = tools_layout.carve_routes(document, routes, recipe,
                                                                     meander_ratio=0.0, holds=no_holds)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(carved_heights)
    middle_world: np.ndarray = np.array(((ROUTE_START_X_WORLD + ROUTE_END_X_WORLD) * HALF_RATIO, ROUTE_ROW_WORLD))
    steepest_degrees: list[float] = []
    for curve in carved_curves:
        inner: np.ndarray = np.abs(curve - middle_world).max(axis=1) <= MIDDLE_WINDOW_HALF_SIZE_WORLD
        cells: np.ndarray = np.rint(curve[inner] / shaping.CELL).astype(int)
        steepest_degrees.append(float(slopes_degrees[cells[:, 1], cells[:, 0]].max()))
    return steepest_degrees


def _make_road(start_world: tuple[float, float], end_world: tuple[float, float]) -> layout_planner.Route:
    length_world: float = float(np.hypot(end_world[0] - start_world[0], end_world[1] - start_world[1]))
    return layout_planner.Route("lane", (), (start_world, end_world), length_world, "base")


def test_carving_a_parallel_route_leaves_no_step_across_the_earlier_one() -> None:
    """Path 25, graded after Path 14 and running beside it, raised its bank over Path 14's bed at y 4140,
    a step from 52 to 71 (37.8 degrees) across Path 14. A road beside earlier roads now grades only what they left
    ungraded."""
    routes: tuple[layout_planner.Route, ...] = tuple(
        _make_road((ROUTE_START_X_WORLD, row), (ROUTE_END_X_WORLD, row))
        for row in (ROUTE_ROW_WORLD, ROUTE_ROW_WORLD + PARALLEL_ROUTE_GAP_WORLD))
    heights: np.ndarray = _rolling_slope_heights(PARALLEL_CROSS_SLOPE_DEGREES, PARALLEL_WAVE_AMPLITUDE_WORLD,
                                                 PARALLEL_WAVE_WORLD_PER_RADIAN)
    steepest_degrees: list[float] = _carve_steepest_middle_slopes_degrees(heights, routes)
    assert max(steepest_degrees) <= slope_map.threshold_degrees()


def test_a_trail_leaving_a_road_climbs_out_of_its_cut_under_the_limit() -> None:
    middle_x_world: float = (ROUTE_START_X_WORLD + ROUTE_END_X_WORLD) * HALF_RATIO
    routes: tuple[layout_planner.Route, ...] = (
        _make_road((ROUTE_START_X_WORLD, ROUTE_ROW_WORLD), (ROUTE_END_X_WORLD, ROUTE_ROW_WORLD)),
        _make_road((middle_x_world, ROUTE_ROW_WORLD), (middle_x_world, ROUTE_ROW_WORLD + TEE_TRAIL_LENGTH_WORLD)))
    heights: np.ndarray = _rolling_slope_heights(TEE_CROSS_SLOPE_DEGREES, TEE_WAVE_AMPLITUDE_WORLD,
                                                 TEE_WAVE_WORLD_PER_RADIAN)
    steepest_degrees: list[float] = _carve_steepest_middle_slopes_degrees(heights, routes)
    assert max(steepest_degrees) <= slope_map.threshold_degrees()

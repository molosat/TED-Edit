"""Canyon curvature and talus, and wind-shaped dunes; no real profile writes."""

from dataclasses import replace

import numpy as np
import pytest

from tededit import paths, shaping, terrain_noise
from tededit.agent import AgentContext, ToolResult, run_tool
from tededit.agent.registry import AgentToolError
from tededit.document import MapDocument
from test_agent_registry import land_context  # noqa: F401

DESERT_SIDE_WORLD = 3720.0
DESERT_GRID_SIDE = 187
CANYON_WIDTH_WORLD = 350.0
CANYON_DEPTH_WORLD = 240.0
SEED = 57
OTHER_SEED = 41
ROUGHNESS_RATIO = 0.4
ROUGHNESS_RATIOS = (0.0, ROUGHNESS_RATIO, 1.0)
DUNE_AMPLITUDE_WORLD = 22.0
DUNE_FEATURE_SCALE_WORLD = 400.0
CANYON_FEATURE_SCALE_WORLD = 480.0
SMALL_MAP_SIDE_WORLD = 640.0
WIND_DIRECTIONS_DEGREES = (0.0, 32.0, 90.0)
MIN_RIDGE_ELONGATION_RATIO = 4.0
MIN_WIDTH_RANGE_RATIO = 0.02
MAX_WIDTH_STEP_RATIO = 0.01
FOOT_SLOPE_LIMIT_DEGREES = 35.0
MAX_FOOT_JOIN_SLOPE_DELTA_RATIO = 0.1
PROFILE_SAMPLE_COUNT = 1001
PROFILE_RADIUS_WORLD = 140.0
MEASUREMENT_TRIM_CELLS = 20
WIDTH_MEASUREMENT_DEPTH_RATIO = 0.5
WINDWARD_LEE_MIN_SLOPE_RATIO = 2.0
LOW_DUNE_SCALES_WORLD = (180.0, 290.0)
POLYGON_WORLD = ((0.0, 0.0), (DESERT_SIDE_WORLD, 0.0), (DESERT_SIDE_WORLD, DESERT_SIDE_WORLD), (0.0, DESERT_SIDE_WORLD))
CANYON_POINTS_WORLD = (
    (1740.0, 0.0), (1650.0, 450.0), (1890.0, 950.0), (1940.0, 1410.0),
    (1740.0, 1880.0), (1750.0, 2230.0), (1970.0, 2770.0), (1850.0, 3250.0), (2000.0, 3720.0))
SHARP_POINTS_WORLD = ((400.0, 400.0), (1400.0, 400.0), (1400.0, 1400.0), (2400.0, 1400.0))
BACKTRACKING_POINTS_WORLD = ((1000.0, 1000.0), (500.0, 1200.0), (500.0, 2000.0), (2000.0, 2000.0))
REVERSING_POINTS_WORLD = ((100.0, 500.0), (1100.0, 500.0), (600.0, 500.0), (2100.0, 500.0))
SMALL_CANYON_POINTS_WORLD: list[list[float]] = [[0., 300.], [320., 300.], [640., 300.]]
SMALL_CANYON_PROTECTED_POLYGON: list[list[float]] = [[280., 260.], [360., 260.], [360., 340.], [280., 340.]]
CANYON_REPEAT_COUNT = 2
BENT_REPEAT_CANYON_POINTS_WORLD: list[list[float]] = [[0., 300.], [320., 500.], [640., 300.]]


def measure_minimum_radius_world(curve: np.ndarray) -> float:
    before: np.ndarray = np.diff(curve, axis=0)
    chord: np.ndarray = curve[2:] - curve[:-2]
    cross: np.ndarray = np.abs(before[:-1, 0] * before[1:, 1] - before[:-1, 1] * before[1:, 0])
    product: np.ndarray = (np.linalg.norm(before[:-1], axis=1) * np.linalg.norm(before[1:], axis=1)
                           * np.linalg.norm(chord, axis=1))
    radii: np.ndarray = np.divide(product, 2 * cross, out=np.full_like(cross, np.inf), where=cross > 0)
    return float(radii.min())


def measure_elongation_ratio(relief: np.ndarray, wind_degrees: float) -> float:
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(relief)
    angle_radians: float = float(np.deg2rad(wind_degrees))
    downwind: np.ndarray = gradient_x * np.cos(angle_radians) + gradient_y * np.sin(angle_radians)
    crosswind: np.ndarray = -gradient_x * np.sin(angle_radians) + gradient_y * np.cos(angle_radians)
    # Equal-height ridges vary rapidly with wind and slowly along their crest.
    return float(np.sqrt(np.mean(downwind ** 2) / np.mean(crosswind ** 2)))


@pytest.mark.parametrize("points", (CANYON_POINTS_WORLD, SHARP_POINTS_WORLD, REVERSING_POINTS_WORLD))
@pytest.mark.parametrize("roughness", ROUGHNESS_RATIOS)
def test_canyon_has_no_bend_below_width_relative_radius(
    points: tuple[tuple[float, float], ...], roughness: float,
) -> None:
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = terrain_noise.canyon_curve(points, CANYON_WIDTH_WORLD, roughness, SEED)
    minimum_world: float = CANYON_WIDTH_WORLD * terrain_noise.CANYON_MIN_CORNER_RADIUS_WIDTHS
    assert measure_minimum_radius_world(curve) >= minimum_world
    segments: np.ndarray = np.diff(curve, axis=0)
    assert np.all(np.sum(segments[:-1] * segments[1:], axis=1) > 0)
    np.testing.assert_allclose(curve[[0, -1]], np.asarray(points)[[0, -1]])
    assert np.all(np.diff(arc) > 0)


def test_talus_foot_stays_under_35_degrees_and_upper_wall_is_steeper() -> None:
    distances_world: np.ndarray = np.linspace(0, PROFILE_RADIUS_WORLD, PROFILE_SAMPLE_COUNT)
    radius_world: np.ndarray = np.full_like(distances_world, PROFILE_RADIUS_WORLD)
    weight: np.ndarray = terrain_noise.canyon_profile(distances_world, radius_world, CANYON_DEPTH_WORLD)
    rise_world: np.ndarray = CANYON_DEPTH_WORLD * (1 - weight)
    slopes: np.ndarray = np.diff(rise_world) / np.diff(distances_world)
    foot: np.ndarray = distances_world[1:] <= PROFILE_RADIUS_WORLD * terrain_noise.CANYON_FOOT_RADIUS_RATIO
    assert np.rad2deg(np.arctan(slopes[foot].max())) < FOOT_SLOPE_LIMIT_DEGREES
    assert slopes[~foot].max() > slopes[foot].max()
    join_index: int = int(np.count_nonzero(foot))
    assert abs(slopes[join_index] - slopes[join_index - 1]) < MAX_FOOT_JOIN_SLOPE_DELTA_RATIO
    assert weight[0] == 1 and weight[-1] == 0


def test_canyon_width_varies_gently_and_repeatably() -> None:
    along_world: np.ndarray = np.arange(0, DESERT_SIDE_WORLD, paths.STEP)
    variation: np.ndarray = terrain_noise.width_factors(
        along_world, CANYON_WIDTH_WORLD, terrain_noise.CANYON_WIDTH_VARIATION_RATIO, SEED)
    np.testing.assert_array_equal(variation, terrain_noise.width_factors(
        along_world, CANYON_WIDTH_WORLD, terrain_noise.CANYON_WIDTH_VARIATION_RATIO, SEED))
    assert np.ptp(variation) > MIN_WIDTH_RANGE_RATIO
    assert np.max(np.abs(np.diff(variation))) < MAX_WIDTH_STEP_RATIO
    assert not np.array_equal(variation, terrain_noise.width_factors(
        along_world, CANYON_WIDTH_WORLD, terrain_noise.CANYON_WIDTH_VARIATION_RATIO, OTHER_SEED))


def test_carved_desert_has_varying_width_and_a_gentle_foot() -> None:
    points: tuple[tuple[float, float], ...] = (
        (0.0, DESERT_SIDE_WORLD / 2), (DESERT_SIDE_WORLD / 2, DESERT_SIDE_WORLD / 2),
        (DESERT_SIDE_WORLD, DESERT_SIDE_WORLD / 2))
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "canyon", CANYON_DEPTH_WORLD, CANYON_FEATURE_SCALE_WORLD, ROUGHNESS_RATIO, SEED)
    base: np.ndarray = np.zeros((DESERT_GRID_SIDE, DESERT_GRID_SIDE))
    window: shaping.Window = terrain_noise.landform_window(base, spec, points=points, width_world=CANYON_WIDTH_WORLD)
    carved: np.ndarray = base.copy()
    carved[window.rows, window.cols] = window.weight * window.target
    applied_depth_world: float = float(-window.target.min())
    widths_world: np.ndarray = (carved < -applied_depth_world * WIDTH_MEASUREMENT_DEPTH_RATIO).sum(axis=0) * shaping.CELL
    assert np.ptp(widths_world) >= shaping.CELL
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = terrain_noise.canyon_curve(points, CANYON_WIDTH_WORLD, spec.edge_roughness, SEED)
    field: paths.PathField = paths.path_field(curve, arc, base.shape, CANYON_WIDTH_WORLD / 2)
    radius_world: np.ndarray = ((CANYON_WIDTH_WORLD / 2 - terrain_noise.BOUNDARY_GUARD_CELLS * shaping.CELL)
        * terrain_noise.width_factors(field.along, CANYON_WIDTH_WORLD,
                                     terrain_noise.CANYON_WIDTH_VARIATION_RATIO * spec.edge_roughness, SEED)
        / (1 + terrain_noise.CANYON_WIDTH_VARIATION_RATIO))
    # Exclude cells whose finite-difference stencil crosses the upper-wall transition.
    foot: np.ndarray = field.distance < radius_world * terrain_noise.CANYON_FOOT_RADIUS_RATIO - shaping.CELL
    foot[:, :MEASUREMENT_TRIM_CELLS] = False
    foot[:, -MEASUREMENT_TRIM_CELLS:] = False
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(carved, shaping.CELL)
    slopes_degrees: np.ndarray = np.rad2deg(np.arctan(np.hypot(gradient_x, gradient_y)))
    assert np.any(foot)
    assert np.max(slopes_degrees[field.rows, field.cols][foot]) < FOOT_SLOPE_LIMIT_DEGREES


@pytest.mark.parametrize("points", (CANYON_POINTS_WORLD, SHARP_POINTS_WORLD, BACKTRACKING_POINTS_WORLD))
@pytest.mark.parametrize("roughness", ROUGHNESS_RATIOS)
def test_canyon_triangle_slopes_stay_below_shipped_arid_wall_tail(
    points: tuple[tuple[float, float], ...], roughness: float,
) -> None:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "canyon", CANYON_DEPTH_WORLD, CANYON_FEATURE_SCALE_WORLD, roughness, SEED)
    base: np.ndarray = np.zeros((DESERT_GRID_SIDE, DESERT_GRID_SIDE))
    window: shaping.Window = terrain_noise.canyon_window(base, spec, points, CANYON_WIDTH_WORLD)
    base[window.rows, window.cols] = window.weight * window.target
    gradient_x: np.ndarray = np.abs(np.diff(base, axis=1)) / shaping.CELL
    gradient_y: np.ndarray = np.abs(np.diff(base, axis=0)) / shaping.CELL
    slopes: np.ndarray = np.rad2deg(np.arctan(np.hypot(
        np.maximum(gradient_x[:-1], gradient_x[1:]), np.maximum(gradient_y[:, :-1], gradient_y[:, 1:]))))
    assert np.max(slopes) <= terrain_noise.CANYON_WALL_SLOPE_LIMIT_DEGREES
    assert 0 < -float(window.target.min()) < CANYON_DEPTH_WORLD


def test_canyon_has_a_slope_break_halfway_up_the_upper_wall() -> None:
    distances_world: np.ndarray = np.linspace(0, PROFILE_RADIUS_WORLD, PROFILE_SAMPLE_COUNT)
    weight: np.ndarray = terrain_noise.canyon_profile(
        distances_world, np.full_like(distances_world, PROFILE_RADIUS_WORLD), CANYON_DEPTH_WORLD)
    rise_world: np.ndarray = CANYON_DEPTH_WORLD * (1 - weight)
    slope: np.ndarray = np.gradient(rise_world, distances_world)
    terrace_ratio: float = (terrain_noise.CANYON_FOOT_RADIUS_RATIO
        + (1 - terrain_noise.CANYON_FOOT_RADIUS_RATIO) * terrain_noise.CANYON_TERRACE_WALL_RATIO)
    terrace_index: int = round(terrace_ratio * (PROFILE_SAMPLE_COUNT - 1))
    assert slope[terrace_index] < np.max(slope[:terrace_index]) * MAX_FOOT_JOIN_SLOPE_DELTA_RATIO
    assert slope[terrace_index] < np.max(slope[terrace_index:]) * MAX_FOOT_JOIN_SLOPE_DELTA_RATIO


def test_agent_caps_repeated_canyon_and_protected_edges_and_reports_dressing(
    land_context: AgentContext,
) -> None:
    document: MapDocument = land_context.document
    run_tool(land_context, "protect_region", {"polygon": SMALL_CANYON_PROTECTED_POLYGON, "on": True})
    original: np.ndarray = document.heights.copy()
    arguments: dict[str, object] = {"kind": "canyon", "points": BENT_REPEAT_CANYON_POINTS_WORLD,
        "width": CANYON_WIDTH_WORLD, "amplitude": CANYON_DEPTH_WORLD,
        "feature_scale": CANYON_FEATURE_SCALE_WORLD, "edge_roughness": 0.0, "seed": SEED}
    result: ToolResult = run_tool(land_context, "shape_landform", arguments)
    assert 0 < result.data["applied_depth_world_units"] < result.data["requested_depth_world_units"]
    assert result.data["dressed_length_world_units"] == 0
    assert any("no measured planet-family rock props" in warning for warning in result.data["warnings"])
    for iteration in range(CANYON_REPEAT_COUNT):
        # Once the wall slope cap holds, a repeat cuts nothing, and shape_landform refuses an edit that changes no
        # vertex; either way the walls and the protected edge must stay within their limits.
        try:
            run_tool(land_context, "shape_landform", {**arguments, "dress_walls": False})
        except AgentToolError as refusal:
            assert "changed no vertex" in str(refusal)
        heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
        gradient_x: np.ndarray = np.abs(np.diff(heights_world, axis=1)) / shaping.CELL
        gradient_y: np.ndarray = np.abs(np.diff(heights_world, axis=0)) / shaping.CELL
        slopes: np.ndarray = np.rad2deg(np.arctan(np.hypot(
            np.maximum(gradient_x[:-1], gradient_x[1:]), np.maximum(gradient_y[:, :-1], gradient_y[:, 1:]))))
        assert np.max(slopes) <= terrain_noise.CANYON_WALL_SLOPE_LIMIT_DEGREES
        np.testing.assert_array_equal(document.heights[document.protected], original[document.protected])


def test_backtracking_canyon_is_not_cut_by_the_endpoint_chord() -> None:
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = terrain_noise.canyon_curve(BACKTRACKING_POINTS_WORLD, CANYON_WIDTH_WORLD, 0.0, SEED)
    chord: np.ndarray = curve[-1] - curve[0]
    projection: np.ndarray = (curve - curve[0]) @ chord / np.linalg.norm(chord)
    returning: np.ndarray = np.flatnonzero((projection < 0) & (arc > CANYON_WIDTH_WORLD))
    assert returning.size > 0
    sample: np.ndarray = curve[returning[len(returning) // 2]]
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "canyon", CANYON_DEPTH_WORLD, CANYON_FEATURE_SCALE_WORLD, 0.0, SEED)
    base: np.ndarray = np.zeros((DESERT_GRID_SIDE, DESERT_GRID_SIDE))
    window: shaping.Window = terrain_noise.landform_window(
        base, spec, points=BACKTRACKING_POINTS_WORLD, width_world=CANYON_WIDTH_WORLD)
    weight: np.ndarray = np.zeros_like(base)
    weight[window.rows, window.cols] = window.weight
    sample_cell: np.ndarray = np.rint(sample / shaping.CELL).astype(int)
    assert weight[sample_cell[1], sample_cell[0]] > WIDTH_MEASUREMENT_DEPTH_RATIO


@pytest.mark.parametrize("direction_degrees", WIND_DIRECTIONS_DEGREES)
def test_dune_ridges_are_elongated_perpendicular_to_wind(direction_degrees: float) -> None:
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(slice(0, DESERT_GRID_SIDE), slice(0, DESERT_GRID_SIDE))
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "dunes", DUNE_AMPLITUDE_WORLD, DUNE_FEATURE_SCALE_WORLD, ROUGHNESS_RATIO, OTHER_SEED, direction_degrees)
    relief: np.ndarray = terrain_noise.dune_relief(grid_x, grid_y, spec)
    assert measure_elongation_ratio(relief, direction_degrees) >= MIN_RIDGE_ELONGATION_RATIO
    if direction_degrees == 0:
        slopes: np.ndarray = np.diff(relief, axis=1)
        assert abs(float(np.mean(slopes[slopes < 0]))) / float(np.mean(slopes[slopes > 0])) > WINDWARD_LEE_MIN_SLOPE_RATIO


@pytest.mark.parametrize("feature_scale_world", LOW_DUNE_SCALES_WORLD)
def test_dune_core_clamps_to_minimum(feature_scale_world: float) -> None:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "dunes", DUNE_AMPLITUDE_WORLD, feature_scale_world, ROUGHNESS_RATIO, OTHER_SEED)
    base: np.ndarray = np.zeros((DESERT_GRID_SIDE, DESERT_GRID_SIDE))
    low: shaping.Window = terrain_noise.landform_window(base, spec, POLYGON_WORLD)
    minimum: shaping.Window = terrain_noise.landform_window(
        base, replace(spec, feature_scale_world=terrain_noise.DUNES_MIN_FEATURE_SCALE_WORLD), POLYGON_WORLD)
    np.testing.assert_array_equal(low.target, minimum.target)
    np.testing.assert_array_equal(low.weight, minimum.weight)


def test_agent_reports_dune_minimum(land_context: AgentContext) -> None:
    result: ToolResult = run_tool(land_context, "shape_landform", {
        "kind": "dunes", "polygon": [[0, 0], [SMALL_MAP_SIDE_WORLD, 0],
            [SMALL_MAP_SIDE_WORLD, SMALL_MAP_SIDE_WORLD], [0, SMALL_MAP_SIDE_WORLD]],
        "amplitude": DUNE_AMPLITUDE_WORLD, "feature_scale": LOW_DUNE_SCALES_WORLD[0],
        "edge_roughness": ROUGHNESS_RATIO, "seed": OTHER_SEED})
    assert any(f"minimum {terrain_noise.DUNES_MIN_FEATURE_SCALE_WORLD:g} world units" in warning for warning in result.data["warnings"])

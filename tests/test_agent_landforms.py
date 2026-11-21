"""Landform noise geometry and document transactions; no UI or profile writes."""

from dataclasses import replace

import numpy as np
import pytest

from tededit import shaping, terrain_noise
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.document import MapDocument
from tededit.object_layers import UserLayer
from test_agent_objects import object_context  # noqa: F401
from test_agent_registry import land_context  # noqa: F401

GRID_SIDE = 129
REGION_MIN_WORLD = 200.0
REGION_MAX_WORLD = 2300.0
FEATURE_SCALE_WORLD = 400.0
AMPLITUDE_WORLD = 80.0
BASE_HEIGHT_WORLD = 100.0
ROUGHNESS_RATIO = 1.0
SEED = 42
OTHER_SEED = 73
CANYON_WIDTH_WORLD = 1000.0
CANYON_CENTRE_WORLD = 1280.0
EDGE_VARIATION_MIN_CELLS = 2
RIM_THRESHOLD_RATIO = 0.5
ENDCAP_TRIM_DIVISOR = 4
SMALL_REGION_MIN_WORLD = 40.0
SMALL_REGION_MAX_WORLD = 560.0
PROTECT_MIN_WORLD = 200.0
PROTECT_MAX_WORLD = 300.0
SMALL_FEATURE_SCALE_WORLD = 120.0
SMALL_CANYON_WIDTH_WORLD = 300.0
SMALL_CANYON_START_WORLD = 60.0
SMALL_CANYON_END_WORLD = 540.0
SMALL_CANYON_CENTRE_WORLD = 300.0
MAP_SIDE_WORLD = 640.0
CLAMP_AMPLITUDE_WORLD = 1e6
LONG_FEATURE_SCALE_WORLD = 4000.0
NARROW_CANYON_WIDTH_WORLD = 200.0
SMALL_REGION: list[list[float]] = [
    [SMALL_REGION_MIN_WORLD, SMALL_REGION_MIN_WORLD], [SMALL_REGION_MAX_WORLD, SMALL_REGION_MIN_WORLD],
    [SMALL_REGION_MAX_WORLD, SMALL_REGION_MAX_WORLD], [SMALL_REGION_MIN_WORLD, SMALL_REGION_MAX_WORLD]]
PROTECTED_REGION: list[list[float]] = [
    [PROTECT_MIN_WORLD, PROTECT_MIN_WORLD], [PROTECT_MAX_WORLD, PROTECT_MIN_WORLD],
    [PROTECT_MAX_WORLD, PROTECT_MAX_WORLD], [PROTECT_MIN_WORLD, PROTECT_MAX_WORLD]]
FULL_REGION: list[list[float]] = [[0., 0.], [MAP_SIDE_WORLD, 0.],
                                [MAP_SIDE_WORLD, MAP_SIDE_WORLD], [0., MAP_SIDE_WORLD]]
KINDS = ("hills", "ridges", "dunes", "mesa", "basin", "canyon")
POLYGON: tuple[tuple[float, float], ...] = ((REGION_MIN_WORLD, REGION_MIN_WORLD), (REGION_MAX_WORLD, REGION_MIN_WORLD),
           (REGION_MAX_WORLD, REGION_MAX_WORLD), (REGION_MIN_WORLD, REGION_MAX_WORLD))
POINTS: tuple[tuple[float, float], ...] = ((REGION_MIN_WORLD, CANYON_CENTRE_WORLD), (REGION_MAX_WORLD, CANYON_CENTRE_WORLD))


# These gates distinguish bays and notches from a merely inset square.
ORGANIC_ROUGHNESS_RATIO = 0.8
OUTLINE_IRREGULARITY_MIN_RATIO = 1.12
SMOOTH_OUTLINE_IRREGULARITY_MAX_RATIO = 1.06
OUTLINE_DEPARTURE_MIN_RATIO = 0.20
SMOOTH_OUTLINE_DEPARTURE_MAX_RATIO = 0.06
SPECTRAL_PEAK_MAX_POWER_RATIO = 0.15
MEASUREMENT_REGION_WIDTHS_WORLD = (1000.0, 1200.0, 2100.0)
MEASUREMENT_FEATURE_SCALE_WORLD = 300.0
MEASUREMENT_DIRECTION_DEGREES = 30.0
CONTOUR_DIAGONAL_LENGTH_CELLS = np.sqrt(0.5)
CONTOUR_DIAGONAL_PAIR_LENGTH_CELLS = np.sqrt(2.0)
CONTOUR_CORNER_COUNT = 4
CONTOUR_ADJACENT_COUNT = 2

SPECTRAL_POWER_EXPONENT = 2
CONJUGATE_PEAK_COUNT = 2
HULL_TURN_POINT_COUNT = 2
MEASUREMENT_CANYON_WIDTH_WORLD = 320.0
MEASUREMENT_CANYON_ROUGHNESS_RATIO = 0.7
CANYON_MEANDER_MIN_WORLD = 40.0
CONCAVE_REGION: tuple[tuple[float, float], ...] = (
    (200.0, 200.0), (2300.0, 200.0), (2300.0, 1000.0),
    (1000.0, 1000.0), (1000.0, 2300.0), (200.0, 2300.0))


# Ten percent isolates visible relief; runs may occupy at most fifteen percent of a side.
VISIBLE_CHANGE_MIN_AMPLITUDE_RATIO = 0.10
STRAIGHT_RUN_MAX_SIDE_RATIO = 0.15
BOUNDARY_CHANGE_MAX_AMPLITUDE_RATIO = 0.01
BOUNDARY_ADJACENCY_WORLD = shaping.CELL * np.sqrt(2.0)
OUTLINE_SAMPLE_STEP_WORLD = shaping.CELL
OUTLINE_RAY_STEP_WORLD = shaping.CELL / 2.0
OUTLINE_RAY_REACH_RATIO = 0.5
STRAIGHT_RUN_TOLERANCE_WORLD = shaping.CELL * 0.05
BILINEAR_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))
BOUNDARY_TEST_ROUGHNESS_RATIOS = (0.0, 0.5, 0.8, 1.0)
OUTLINE_TEST_ROUGHNESS_RATIOS = (0.5, 0.7, 0.8, 1.0)
OUTLINE_TEST_SEEDS = (0, SEED, OTHER_SEED)
MIN_POLYLINE_POINTS = 2
DEMO_REGION: tuple[tuple[float, float], ...] = (
    (200.0, 200.0), (1300.0, 200.0), (1300.0, 1300.0), (200.0, 1300.0))
IRREGULAR_DEMO_REGION: tuple[tuple[float, float], ...] = (
    (200.0, 240.0), (1260.0, 200.0), (1300.0, 920.0),
    (940.0, 1300.0), (300.0, 1200.0))
OUTLINE_TEST_REGIONS = (DEMO_REGION, IRREGULAR_DEMO_REGION, CONCAVE_REGION)


def make_window(kind: str, seed: int = SEED) -> shaping.Window:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        kind, AMPLITUDE_WORLD, FEATURE_SCALE_WORLD, ROUGHNESS_RATIO, seed)
    window: shaping.Window | None = terrain_noise.landform_window(
        np.full((GRID_SIDE, GRID_SIDE), BASE_HEIGHT_WORLD), spec,
        POLYGON if kind != "canyon" else None,
        POINTS if kind == "canyon" else None, CANYON_WIDTH_WORLD)
    assert window is not None
    return window


@pytest.mark.parametrize("kind", KINDS)
def test_noise_is_seeded_bounded_and_scoped(kind: str) -> None:
    window: shaping.Window = make_window(kind)
    repeat: shaping.Window = make_window(kind)
    other: shaping.Window = make_window(kind, OTHER_SEED)
    np.testing.assert_array_equal(window.target, repeat.target)
    np.testing.assert_array_equal(window.weight, repeat.weight)
    assert not np.array_equal(window.target * window.weight, other.target * other.weight)
    assert np.max(np.abs(window.target - BASE_HEIGHT_WORLD)) <= AMPLITUDE_WORLD
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(window.rows, window.cols)
    allowed: np.ndarray = (shaping.inside_polygon(list(POLYGON), grid_x, grid_y) if kind != "canyon"
                           else np.abs(grid_y - CANYON_CENTRE_WORLD) <= CANYON_WIDTH_WORLD * terrain_noise.DIAMETER_TO_RADIUS_RATIO)
    assert not np.any((window.weight > 0) & ~allowed)


@pytest.mark.parametrize("kind", ["mesa", "canyon"])
def test_warped_rims_are_irregular(kind: str) -> None:
    window: shaping.Window = make_window(kind)
    top: np.ndarray = window.weight > RIM_THRESHOLD_RATIO
    columns: np.ndarray = np.flatnonzero(np.any(top, axis=0))
    # Ignore rounded endcaps: a straight rim would have one identical crossing per column.
    middle: np.ndarray = columns[len(columns) // ENDCAP_TRIM_DIVISOR: -len(columns) // ENDCAP_TRIM_DIVISOR]
    crossings: np.ndarray = np.argmax(top[:, middle], axis=0)
    assert np.ptp(crossings) >= EDGE_VARIATION_MIN_CELLS


@pytest.mark.parametrize("kind", KINDS)
def test_agent_landform_protection_amplitude_and_undo(land_context: AgentContext, kind: str) -> None:
    document: MapDocument = land_context.document
    before: bytes = document.preview_bytes
    original: np.ndarray = document.heights.copy()
    run_tool(land_context, "protect_region", {"polygon": PROTECTED_REGION, "on": True})
    arguments: dict[str, object] = {"kind": kind, "amplitude": AMPLITUDE_WORLD,
        "feature_scale": SMALL_FEATURE_SCALE_WORLD, "edge_roughness": ROUGHNESS_RATIO, "seed": SEED}
    if kind == "canyon":
        arguments.update(points=[[SMALL_CANYON_START_WORLD, SMALL_CANYON_CENTRE_WORLD],
                                 [SMALL_CANYON_END_WORLD, SMALL_CANYON_CENTRE_WORLD]],
                         width=SMALL_CANYON_WIDTH_WORLD)
    else:
        arguments["polygon"] = SMALL_REGION
    run_tool(land_context, "shape_landform", arguments)
    assert np.any(document.heights != original)
    np.testing.assert_array_equal(document.heights[document.protected], original[document.protected])
    changed: np.ndarray = document.heights.astype(np.float64) - original
    assert np.max(np.abs(changed)) * document.height_scale <= AMPLITUDE_WORLD + document.height_scale
    assert document.history.entries()[0][-1] == "Agent: Shape landform"
    assert document.undo()
    assert document.preview_bytes == before


def test_plateau_roughness_is_opt_in_and_seeded() -> None:
    spec: shaping.PlateauSpec = shaping.PlateauSpec(POLYGON, AMPLITUDE_WORLD, FEATURE_SCALE_WORLD, "both")
    plain: shaping.Window = shaping.plateau_window(spec, (GRID_SIDE, GRID_SIDE))
    smooth: shaping.Window = terrain_noise.rough_plateau_window(spec, (GRID_SIDE, GRID_SIDE), 0., SEED)
    rough: shaping.Window = terrain_noise.rough_plateau_window(spec, (GRID_SIDE, GRID_SIDE), 1., SEED)
    repeat: shaping.Window = terrain_noise.rough_plateau_window(spec, (GRID_SIDE, GRID_SIDE), 1., SEED)
    np.testing.assert_array_equal(plain.weight, smooth.weight)
    np.testing.assert_array_equal(rough.weight, repeat.weight)
    assert not np.array_equal(rough.weight, plain.weight)


def test_absolute_mesa_height_obeys_amplitude() -> None:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "mesa", AMPLITUDE_WORLD, FEATURE_SCALE_WORLD, 1., SEED, height_world=CLAMP_AMPLITUDE_WORLD)
    window: shaping.Window = terrain_noise.landform_window(
        np.zeros((GRID_SIDE, GRID_SIDE)), spec, POLYGON)
    assert np.max(window.target) <= AMPLITUDE_WORLD


@pytest.mark.parametrize("extra", [{}, {"polygon": POLYGON, "points": POINTS}, {"points": POINTS}])
def test_invalid_region_is_refused(land_context: AgentContext, extra: dict[str, object]) -> None:
    arguments: dict[str, object] = {"kind": "mesa", "amplitude": AMPLITUDE_WORLD,
        "feature_scale": FEATURE_SCALE_WORLD, "edge_roughness": 1., "seed": SEED, **extra}
    with pytest.raises(AgentToolError):
        run_tool(land_context, "shape_landform", arguments)


@pytest.mark.parametrize("kind", ["mesa", "basin"])
def test_landform_clamps_to_editor_height_range(land_context: AgentContext, kind: str) -> None:
    document: MapDocument = land_context.document
    result: ToolResult = run_tool(land_context, "shape_landform", {
        "kind": kind, "polygon": FULL_REGION,
        "amplitude": CLAMP_AMPLITUDE_WORLD, "feature_scale": SMALL_FEATURE_SCALE_WORLD, "edge_roughness": 0., "seed": SEED})
    limit: int = np.iinfo(np.int16).max if kind == "mesa" else np.iinfo(np.int16).min
    assert np.any(document.heights == limit)
    assert result.data["clamps"] > 0
    assert document.undo()
    assert not np.any(document.heights)


def test_landform_keeps_locked_objects(object_context: AgentContext) -> None:
    document: MapDocument = object_context.document
    locked_id = 11
    original: tuple[float, float, float] = document.object(locked_id).position
    document.set_sidecar(replace(document.sidecar, layers=(UserLayer("Locked", (locked_id,), locked=True),)), label="Lock objects")
    run_tool(object_context, "shape_landform", {
        "kind": "mesa", "polygon": FULL_REGION,
        "amplitude": AMPLITUDE_WORLD, "feature_scale": SMALL_FEATURE_SCALE_WORLD, "edge_roughness": 0., "seed": SEED})
    assert document.object(locked_id).position == original


@pytest.mark.parametrize("kind", ["mesa", "canyon"])
def test_long_feature_scale_keeps_narrow_region(kind: str) -> None:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        kind, AMPLITUDE_WORLD, LONG_FEATURE_SCALE_WORLD, ROUGHNESS_RATIO, SEED)
    window: shaping.Window | None = terrain_noise.landform_window(
        np.zeros((GRID_SIDE, GRID_SIDE)), spec,
        POLYGON if kind == "mesa" else None,
        POINTS if kind == "canyon" else None, NARROW_CANYON_WIDTH_WORLD)
    assert window is not None
    assert np.any(window.weight > 0)




def build_half_hull(ordered_points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    # The monotone chain needs no optional geometry library in the test environment.
    half: list[tuple[float, float]] = []
    for point in ordered_points:
        while len(half) >= HULL_TURN_POINT_COUNT:
            start: tuple[float, float] = half[-2]
            end: tuple[float, float] = half[-1]
            cross: float = (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])
            if cross > 0:
                break
            half.pop()
        half.append(point)
    return half


def measure_outline(weight: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray,
                    polygon: tuple[tuple[float, float], ...]) -> tuple[float, float]:
    mask: np.ndarray = weight > RIM_THRESHOLD_RATIO
    padded: np.ndarray = np.pad(mask, 1)
    corners: np.ndarray = np.stack((padded[:-1, :-1], padded[:-1, 1:],
                                    padded[1:, 1:], padded[1:, :-1]))
    counts: np.ndarray = corners.sum(axis=0)
    diagonal: np.ndarray = (counts == CONTOUR_ADJACENT_COUNT) & (corners[0] == corners[2])
    # Marching squares avoids counting diagonal rims as Manhattan staircases.
    perimeter_cells: float = float(
        np.count_nonzero((counts == 1) | (counts == CONTOUR_CORNER_COUNT - 1)) * CONTOUR_DIAGONAL_LENGTH_CELLS
        + np.count_nonzero((counts == CONTOUR_ADJACENT_COUNT) & ~diagonal)
        + np.count_nonzero(diagonal) * CONTOUR_DIAGONAL_PAIR_LENGTH_CELLS)
    interior: np.ndarray = (padded[:-2, 1:-1] & padded[2:, 1:-1]
                            & padded[1:-1, :-2] & padded[1:-1, 2:])
    boundary: np.ndarray = mask & ~interior
    full_x: np.ndarray = np.broadcast_to(grid_x, mask.shape)
    full_y: np.ndarray = np.broadcast_to(grid_y, mask.shape)
    boundary_points: list[tuple[float, float]] = sorted(zip(full_x[boundary].tolist(), full_y[boundary].tolist()))
    hull: list[tuple[float, float]] = []
    for ordered_points in (boundary_points, list(reversed(boundary_points))):
        hull.extend(build_half_hull(ordered_points)[:-1])
    hull_points: np.ndarray = np.asarray(hull)
    hull_perimeter_world: float = float(np.linalg.norm(hull_points - np.roll(hull_points, 1, axis=0), axis=1).sum())
    departure_world: float = float(np.max(shaping._segment_distance(list(polygon), full_x[boundary], full_y[boundary])))
    return perimeter_cells * shaping.CELL / hull_perimeter_world, departure_world


@pytest.mark.parametrize("kind", ["mesa", "basin"])
@pytest.mark.parametrize("roughness", [0.0, ORGANIC_ROUGHNESS_RATIO])
@pytest.mark.parametrize("region_width_world", MEASUREMENT_REGION_WIDTHS_WORLD)
@pytest.mark.parametrize("seed", [SEED, OTHER_SEED])
def test_outline_has_multiscale_bays(kind: str, roughness: float, region_width_world: float,
                                    seed: int) -> None:
    polygon: tuple[tuple[float, float], ...] = (
        (REGION_MIN_WORLD, REGION_MIN_WORLD), (REGION_MIN_WORLD + region_width_world, REGION_MIN_WORLD),
        (REGION_MIN_WORLD + region_width_world, REGION_MIN_WORLD + region_width_world),
        (REGION_MIN_WORLD, REGION_MIN_WORLD + region_width_world))
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        kind, AMPLITUDE_WORLD, MEASUREMENT_FEATURE_SCALE_WORLD, roughness, seed)
    window: shaping.Window | None = terrain_noise.landform_window(np.zeros((GRID_SIDE, GRID_SIDE)), spec, polygon)
    assert window is not None
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(window.rows, window.cols)
    irregularity_ratio: float
    departure_world: float
    irregularity_ratio, departure_world = measure_outline(window.weight, grid_x, grid_y, polygon)
    departure_ratio: float = departure_world / region_width_world
    print(f"{kind} roughness={roughness} width={region_width_world} seed={seed}: "
          f"perimeter/hull={irregularity_ratio:.4f}, departure={departure_ratio:.4f}")
    if roughness == 0:
        assert irregularity_ratio <= SMOOTH_OUTLINE_IRREGULARITY_MAX_RATIO
        assert departure_ratio <= SMOOTH_OUTLINE_DEPARTURE_MAX_RATIO
    else:
        assert irregularity_ratio >= OUTLINE_IRREGULARITY_MIN_RATIO
        assert departure_ratio >= OUTLINE_DEPARTURE_MIN_RATIO


# Dunes now deliberately have a dominant crosswind crest spacing; test_agent_canyon_dunes checks their
# elongation and lee/windward asymmetry instead of requiring isotropic relief.
@pytest.mark.parametrize("kind", ["ridges", "hills"])
@pytest.mark.parametrize("seed", [SEED, OTHER_SEED])
@pytest.mark.parametrize("region_width_world", MEASUREMENT_REGION_WIDTHS_WORLD)
@pytest.mark.parametrize("feature_scale_world", [MEASUREMENT_FEATURE_SCALE_WORLD, FEATURE_SCALE_WORLD])
def test_relief_has_no_dominant_spatial_frequency(kind: str, seed: int,
                                                region_width_world: float, feature_scale_world: float) -> None:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        kind, AMPLITUDE_WORLD, feature_scale_world, ORGANIC_ROUGHNESS_RATIO, seed,
        direction_degrees=MEASUREMENT_DIRECTION_DEGREES)
    polygon: tuple[tuple[float, float], ...] = (
        (REGION_MIN_WORLD, REGION_MIN_WORLD), (REGION_MIN_WORLD + region_width_world, REGION_MIN_WORLD),
        (REGION_MIN_WORLD + region_width_world, REGION_MIN_WORLD + region_width_world),
        (REGION_MIN_WORLD, REGION_MIN_WORLD + region_width_world))
    window: shaping.Window | None = terrain_noise.landform_window(np.zeros((GRID_SIDE, GRID_SIDE)), spec, polygon)
    assert window is not None
    # Measure the relief separately from the region's low-frequency falloff envelope.
    relief: np.ndarray = window.target - np.mean(window.target)
    power: np.ndarray = np.abs(np.fft.fft2(relief)) ** SPECTRAL_POWER_EXPONENT
    # W12-terrain: base-octave relief (octave gain 0.5) puts most power in the few lobes longer than the feature
    # scale, which is the intended shape; a regular ripple sits at or below the feature scale, so only that band is
    # judged (worst case 0.146; the old fine-octave relief measured 0.093 there).
    frequency_rows: np.ndarray = np.fft.fftfreq(relief.shape[0], d=shaping.CELL)
    frequency_cols: np.ndarray = np.fft.fftfreq(relief.shape[1], d=shaping.CELL)
    frequency: np.ndarray = np.hypot(frequency_rows[:, None], frequency_cols[None, :])
    ripple_power: np.ndarray = power[frequency >= 1.0 / feature_scale_world]
    # A real wave has two conjugate peaks; count both toward the same frequency.
    peak_share_ratio: float = float(CONJUGATE_PEAK_COUNT * ripple_power.max() / ripple_power.sum())
    print(f"{kind} seed={seed} width={region_width_world} scale={feature_scale_world}: "
          f"spectral peak share={peak_share_ratio:.4f}")
    assert peak_share_ratio < SPECTRAL_PEAK_MAX_POWER_RATIO


@pytest.mark.parametrize("kind", ["mesa", "basin", "hills", "ridges", "dunes"])
def test_concave_region_remains_a_strict_boundary(kind: str) -> None:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        kind, AMPLITUDE_WORLD, MEASUREMENT_FEATURE_SCALE_WORLD, ORGANIC_ROUGHNESS_RATIO, SEED)
    window: shaping.Window | None = terrain_noise.landform_window(
        np.zeros((GRID_SIDE, GRID_SIDE)), spec, CONCAVE_REGION)
    assert window is not None
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(window.rows, window.cols)
    allowed: np.ndarray = shaping.inside_polygon(list(CONCAVE_REGION), grid_x, grid_y)
    assert not np.any(window.weight[~allowed])
    assert np.any(window.weight > RIM_THRESHOLD_RATIO)


def test_mesa_top_keeps_gentle_relief() -> None:
    window: shaping.Window = make_window("mesa")
    top_world: np.ndarray = window.target[window.weight == 1]
    assert 0 < np.ptp(top_world) <= AMPLITUDE_WORLD * terrain_noise.TOP_VARIATION_RATIO


def test_canyon_meander_at_demonstration_width() -> None:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        "canyon", AMPLITUDE_WORLD, MEASUREMENT_FEATURE_SCALE_WORLD,
        MEASUREMENT_CANYON_ROUGHNESS_RATIO, SEED)
    window: shaping.Window | None = terrain_noise.landform_window(
        np.zeros((GRID_SIDE, GRID_SIDE)), spec, points=POINTS, width_world=MEASUREMENT_CANYON_WIDTH_WORLD)
    assert window is not None
    top: np.ndarray = window.weight > RIM_THRESHOLD_RATIO
    columns: np.ndarray = np.flatnonzero(np.any(top, axis=0))
    middle: np.ndarray = columns[len(columns) // ENDCAP_TRIM_DIVISOR: -len(columns) // ENDCAP_TRIM_DIVISOR]
    meander_world: float = float(np.ptp(np.argmax(top[:, middle], axis=0)) * shaping.CELL)
    print(f"canyon width={MEASUREMENT_CANYON_WIDTH_WORLD}: rim meander={meander_world:.1f} world units")
    assert meander_world >= CANYON_MEANDER_MIN_WORLD


def measure_longest_side_run(change_world: np.ndarray,
                             polygon: tuple[tuple[float, float], ...]) -> float:
    longest_ratio = 0.0
    ray_distances_world: np.ndarray = np.arange(
        0, np.ptp(np.asarray(polygon), axis=0).min() * OUTLINE_RAY_REACH_RATIO,
        OUTLINE_RAY_STEP_WORLD)
    for start, end in zip(polygon, (*polygon[1:], polygon[0])):
        direction: np.ndarray = np.asarray(end) - start
        side_world: float = float(np.linalg.norm(direction))
        tangent: np.ndarray = direction / side_world
        normal: np.ndarray = np.asarray((-tangent[1], tangent[0]))
        along_world: np.ndarray = np.arange(0, side_world, OUTLINE_SAMPLE_STEP_WORLD)
        samples: np.ndarray = (np.asarray(start) + along_world[:, None, None] * tangent
                               + ray_distances_world[None, :, None] * normal)
        coordinates: np.ndarray = samples / shaping.CELL
        indices: np.ndarray = np.floor(coordinates).astype(int)
        fractions: np.ndarray = coordinates - indices
        sampled_change: np.ndarray = np.zeros(indices.shape[:-1])
        # Interpolation distinguishes a straight clipped edge from ordinary grid stair steps.
        for offset_y, offset_x in BILINEAR_CORNERS:
            blend_x: np.ndarray = fractions[..., 0] if offset_x else 1 - fractions[..., 0]
            blend_y: np.ndarray = fractions[..., 1] if offset_y else 1 - fractions[..., 1]
            sampled_change += (blend_x * blend_y
                               * np.abs(change_world[indices[..., 1] + offset_y, indices[..., 0] + offset_x]))
        threshold_world: float = AMPLITUDE_WORLD * VISIBLE_CHANGE_MIN_AMPLITUDE_RATIO
        visible: np.ndarray = sampled_change > threshold_world
        crossings: np.ndarray = visible.argmax(axis=1)
        previous: np.ndarray = np.maximum(0, crossings - 1)
        along_indices: np.ndarray = np.arange(len(crossings))
        lower: np.ndarray = sampled_change[along_indices, previous]
        upper: np.ndarray = sampled_change[along_indices, crossings]
        crossing_distances_world: np.ndarray = (previous + np.divide(
            threshold_world - lower, upper - lower, out=np.zeros_like(lower), where=upper > lower)) * OUTLINE_RAY_STEP_WORLD
        crossing_distances_world[~visible.any(axis=1)] = np.nan
        run_distances: list[float] = []
        for distance_world in crossing_distances_world:
            if np.isnan(distance_world):
                run_distances.clear()
                continue
            run_distances.append(float(distance_world))
            while max(run_distances) - min(run_distances) > STRAIGHT_RUN_TOLERANCE_WORLD:
                run_distances.pop(0)
            longest_ratio = max(longest_ratio, len(run_distances) * OUTLINE_SAMPLE_STEP_WORLD / side_world)
    return longest_ratio


@pytest.mark.parametrize("kind", ["mesa", "basin"])
@pytest.mark.parametrize("roughness", OUTLINE_TEST_ROUGHNESS_RATIOS)
@pytest.mark.parametrize("seed", OUTLINE_TEST_SEEDS)
@pytest.mark.parametrize("polygon", OUTLINE_TEST_REGIONS, ids=("square", "irregular", "concave"))
def test_visible_outline_has_no_long_polygon_side_runs(
        kind: str, roughness: float, seed: int, polygon: tuple[tuple[float, float], ...]) -> None:
    base: np.ndarray = np.zeros((GRID_SIDE, GRID_SIDE))
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        kind, AMPLITUDE_WORLD, MEASUREMENT_FEATURE_SCALE_WORLD, roughness, seed)
    window: shaping.Window | None = terrain_noise.landform_window(base, spec, polygon)
    assert window is not None
    change_world: np.ndarray = base.copy()
    change_world[window.rows, window.cols] = window.weight * window.target
    longest_ratio: float = measure_longest_side_run(change_world, polygon)
    print(f"{kind} roughness={roughness} seed={seed}: longest side run={longest_ratio:.4f}")
    assert np.any(np.abs(change_world) > AMPLITUDE_WORLD * VISIBLE_CHANGE_MIN_AMPLITUDE_RATIO)
    assert longest_ratio <= STRAIGHT_RUN_MAX_SIDE_RATIO


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("roughness", BOUNDARY_TEST_ROUGHNESS_RATIOS)
@pytest.mark.parametrize("seed", OUTLINE_TEST_SEEDS)
@pytest.mark.parametrize("polygon", OUTLINE_TEST_REGIONS, ids=("square", "irregular", "concave"))
def test_landforms_settle_before_region_boundary(
        kind: str, roughness: float, seed: int, polygon: tuple[tuple[float, float], ...]) -> None:
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        kind, AMPLITUDE_WORLD, MEASUREMENT_FEATURE_SCALE_WORLD, roughness, seed)
    corridor: tuple[tuple[float, float], ...] = polygon[:MIN_POLYLINE_POINTS]
    window: shaping.Window | None = terrain_noise.landform_window(
        np.full((GRID_SIDE, GRID_SIDE), BASE_HEIGHT_WORLD), spec,
        polygon if kind != "canyon" else None,
        corridor if kind == "canyon" else None, MEASUREMENT_CANYON_WIDTH_WORLD)
    assert window is not None
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(window.rows, window.cols)
    boundary_distance_world: np.ndarray
    if kind == "canyon":
        boundary_distance_world = (MEASUREMENT_CANYON_WIDTH_WORLD * terrain_noise.DIAMETER_TO_RADIUS_RATIO
                                   - terrain_noise._distance_to_polyline(list(corridor), grid_x, grid_y))
    else:
        boundary_distance_world = shaping._segment_distance(list(polygon), grid_x, grid_y)
    adjacent: np.ndarray = (boundary_distance_world >= 0) & (boundary_distance_world <= BOUNDARY_ADJACENCY_WORLD)
    change_world: np.ndarray = window.weight * (window.target - BASE_HEIGHT_WORLD)
    boundary_change_ratio: float = float(np.max(np.abs(change_world[adjacent])) / AMPLITUDE_WORLD)
    print(f"{kind} roughness={roughness} seed={seed}: boundary change={boundary_change_ratio:.6f}")
    assert boundary_change_ratio < BOUNDARY_CHANGE_MAX_AMPLITUDE_RATIO

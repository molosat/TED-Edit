"""Terrain agent edits over small documents; no UI settings or user folders are used."""
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tededit import generators, grey_images, headless, paths, shaping, terrain_noise
from tededit.agent.authoring import water_profile
from tededit.agent import AgentContext, AgentToolError, ToolResult, TOOLS, run_tool
from tededit.agent import census, regularity, tools_frame, tools_terrain, tools_water
from tededit.agent.tools_terrain import commit_erode, compute_erode
from tededit.document import MapDocument
from tededit.templates import TemplateProvider

from test_agent_frame_layout import FRAME_SEED, MAP_SIZES, shaped_land_context
from test_agent_registry import land_context as land_context

POLYGON_WORLD: list[list[float]] = [[0., 0.], [200., 0.], [200., 200.], [0., 200.]]
CENTRE_WORLD: list[float] = [80., 80.]
RADIUS_WORLD = 60.
RAISED_HEIGHT_WORLD = 30.
SPIKE_HEIGHT_COUNTS = 2000
ROUND_STEP_WORLD = 10.
EROSION_ITERATIONS = 4
CENTRE_VERTEX = (4, 4)
SCULPT_STRENGTH_WORLD = 4.0
NOISE_SEED_ZERO_CENTRE_RATIO = 0.18871724
TEST_HEIGHT_SCALES = (0.25, 0.5)
SMOOTH_NEIGHBOUR_COUNT = 9
RAMP_START_WORLD = (20., 80.)
RAMP_END_WORLD = (180., 80.)
RAMP_WIDTH_WORLD = 40.
SHORT_RAMP_LIMIT_RATIO = 0.5
RAMP_START_COUNTS = 40
RAMP_END_COUNTS = 200
HEIGHT_GRADIENT_COUNTS = 7
WARNING_MAP_PATCHES = "8x8"
REPLAY_TERRAIN_SHAPE = (249, 249)
MIN_EDGE_SAMPLE_COUNT = 2
FRAME_EDGE_SAMPLE_FRACTIONS = (0.25, 0.5, 0.75)
PROFILE_REACH_FALLOFFS = 3.0
BELOW_WARNING_THRESHOLD_RATIO = 0.99
ABOVE_WARNING_THRESHOLD_RATIO = 1.01
HALF_RATIO = 0.5
ROUND_12_SIDE_WORLD_UNITS = 4960.0
ROUND_8_SIDE_WORLD_UNITS = 6220.0
ROUND_12_LANE: list[list[float]] = [[950, 2480], [1700, 2450], [2320, 2520], [2680, 2420], [3300, 2480], [4010, 2480]]
ROUND_8_RIVER: list[list[float]] = [[3000, 0], [2800, 850], [3220, 1500], [3060, 2000], [2800, 2800], [3290, 3400], [3050, 4250], [3360, 5000], [3100, 6220]]
ROUND_12_ISLANDS: list[list[list[float]]] = [
    [[1450, 1790], [1950, 1700], [2360, 1880], [2850, 1730], [3480, 1850], [3540, 2130], [3100, 2250], [2500, 2160], [2050, 2280], [1500, 2100]],
    [[1440, 2840], [1990, 2730], [2470, 2910], [3060, 2760], [3510, 2870], [3390, 3180], [2880, 3260], [2390, 3140], [1850, 3270], [1490, 3110]]]
ROUND_8_MESA: list[list[float]] = [[1230, 1170], [1670, 1070], [2180, 1240], [2460, 1520], [2220, 1660], [1790, 1430], [1400, 1540]]
ROUND_9_SIDE_WORLD_UNITS = 3720.0
ROUND_9_HILL: list[list[float]] = [[300, 550], [1250, 400], [1520, 850], [1350, 1450], [970, 1460], [420, 1190]]
ROUND_12_LANE_WIDTH_WORLD_UNITS = 180.0
ROUND_12_MEANDER_RATIO = 0.12
ROUND_12_WIDTH_VARIATION_RATIO = 0.13
URBAN_SIDE_WORLD_UNITS = 4960.0
URBAN_BANDS_WORLD: list[list[list[float]]] = [
    [[1200, 1810], [1640, 1700], [2180, 1850], [2550, 1740], [3010, 1860], [3650, 1760],
     [3770, 1960], [3310, 2110], [2800, 1990], [2310, 2150], [1830, 2020], [1370, 2110]],
    [[1260, 2930], [1710, 2800], [2140, 2970], [2550, 2870], [3020, 2990], [3540, 2810],
     [3750, 3030], [3320, 3180], [2870, 3110], [2360, 3250], [1900, 3110], [1400, 3220]]]
WARNING_BAND_MARGIN_SIDE_RATIO = 0.10
# a near-straight north-south course over a 6,200 side, 130 wide.
R47_RIVER_POINTS: tuple[tuple[float, float], ...] = (
    (2200, 0), (2000, 1000), (2380, 2000), (2240, 3000), (2560, 4100), (2360, 5100), (2400, 6200))
R47_RIVER_WIDTH_WORLD = 130.0
R47_RIVER_MEANDER_RATIO = 0.65
# The excursion an earlier run asked of the bends, and two around it.
RIVER_BEND_EXCURSIONS_WORLD: tuple[float, ...] = (300.0, 1138.3, 2000.0)
RIVER_BEND_SEEDS: range = range(12)
RIVER_REACH_SEEDS: range = range(6)
RIVER_MAP_PATCHES = "10x10"
RATE_TOLERANCE_RATIO = 1e-9


@pytest.mark.parametrize("operation", ["smooth", "flatten", "raise"])
@pytest.mark.parametrize("area_ratio", [0.24, 0.26])
def test_wide_sculpt_warning(land_context: AgentContext, operation: str, area_ratio: float) -> None:
    document: MapDocument = land_context.document
    side_vertices: int = document.heights.shape[0]
    document.heights[:] = 0
    side_world: float = (side_vertices - 1) * shaping.CELL
    radius_world: float = float(np.sqrt(area_ratio * side_vertices * side_vertices / np.pi) * shaping.CELL)
    # A zero-change operation must still warn: repeated passes are the destructive pattern.
    result: ToolResult = tools_terrain.sculpt(land_context, {"op": operation,
        "centre": [side_world * HALF_RATIO, side_world * HALF_RATIO], "radius": radius_world, "strength": 0.0})
    should_warn: bool = operation in ("smooth", "flatten") and area_ratio > tools_terrain.WIDE_SMOOTH_MAP_AREA_RATIO
    assert bool(result.warning) == should_warn
    if should_warn:
        assert "wide smoothing erases relief" in result.warning
        assert "lanes or pads" in result.warning



def _seed_heights(context: AgentContext) -> np.ndarray:
    document: MapDocument = context.document
    heights: np.ndarray = document.heights
    heights[:] = np.arange(heights.size).reshape(heights.shape) * HEIGHT_GRADIENT_COUNTS
    heights[4, 4] = SPIKE_HEIGHT_COUNTS
    return heights.copy()


@pytest.mark.parametrize("height_scale", TEST_HEIGHT_SCALES)
@pytest.mark.parametrize("operation", ["raise", "lower", "smooth", "flatten", "set", "noise"])
def test_sculpt_semantics_and_undo(land_context: AgentContext, operation: str, height_scale: float) -> None:
    document: MapDocument = land_context.document
    document.height_scale = height_scale
    before: np.ndarray = _seed_heights(land_context)
    strength: float = SCULPT_STRENGTH_WORLD if operation in ("raise", "lower", "noise") else 1.0
    arguments: dict[str, object] = {"op": operation, "centre": CENTRE_WORLD, "radius": RADIUS_WORLD,
                                   "strength": strength, "target": RAISED_HEIGHT_WORLD}
    run_tool(land_context, "sculpt", arguments)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(before.shape)
    distance_world: np.ndarray = np.hypot(cols * shaping.CELL - CENTRE_WORLD[0],
                                         rows * shaping.CELL - CENTRE_WORLD[1])
    falloff: np.ndarray = np.clip(1 - distance_world / RADIUS_WORLD, 0, 1)
    weight: np.ndarray = (falloff * falloff * (3 - 2 * falloff)).astype(np.float32).astype(np.float64)
    expected: np.ndarray
    if operation in ("raise", "lower"):
        direction: int = 1 if operation == "raise" else -1
        expected = np.rint(before + direction * weight * strength / height_scale).astype(np.int16)
        np.testing.assert_array_equal(document.heights, expected)
    elif operation in ("flatten", "set"):
        target_counts: float = (float(before[CENTRE_VERTEX]) if operation == "flatten"
                                else RAISED_HEIGHT_WORLD / height_scale)
        expected = np.rint(before + (target_counts - before) * weight).astype(np.int16)
        np.testing.assert_array_equal(document.heights, expected)
    elif operation == "smooth":
        expected_centre: int = round(float(before[3:6, 3:6].sum()) / SMOOTH_NEIGHBOUR_COUNT)
        assert document.heights[CENTRE_VERTEX] == expected_centre
        assert document.heights[CENTRE_VERTEX] < before[CENTRE_VERTEX]
    else:
        delta: np.ndarray = document.heights.astype(np.int32) - before
        assert delta[CENTRE_VERTEX] == round(NOISE_SEED_ZERO_CENTRE_RATIO * strength / height_scale)
        assert np.all(np.abs(delta) <= np.ceil(weight * strength / height_scale))
    np.testing.assert_array_equal(document.heights[weight == 0], before[weight == 0])
    assert document.history.entries() == (("Agent: Sculpt",), ())
    after: np.ndarray = document.heights.copy()
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)
    if operation == "noise":
        run_tool(land_context, "sculpt", arguments)
        np.testing.assert_array_equal(document.heights, after)


def test_ramp_interpolates_endpoints_with_exact_width_and_undo(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    document.heights[:] = 0
    document.heights[4, 1] = RAMP_START_COUNTS
    document.heights[4, 9] = RAMP_END_COUNTS
    before: np.ndarray = document.heights.copy()
    run_tool(land_context, "ramp", {"start": list(RAMP_START_WORLD), "end": list(RAMP_END_WORLD),
                                     "width": RAMP_WIDTH_WORLD, "side_falloff": 0.})
    expected: np.ndarray = before.copy()
    expected[3:6, 1:10] = np.rint(np.linspace(RAMP_START_COUNTS, RAMP_END_COUNTS, 9)).astype(np.int16)
    np.testing.assert_array_equal(document.heights, expected)
    assert document.history.entries() == (("Agent: Ramp",), ())
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


def test_ramp_default_side_falloff_softens_the_edges(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    document.heights[:] = 0
    document.heights[4:6, [1, 9]] = RAMP_START_COUNTS
    # Centred between vertex rows 4 and 5, so rows 3 and 6 sit inside the default half-width border.
    centre_y_world: float = 90.
    run_tool(land_context, "ramp", {"start": [RAMP_START_WORLD[0], centre_y_world],
        "end": [RAMP_END_WORLD[0], centre_y_world], "width": RAMP_WIDTH_WORLD})
    assert (document.heights[4:6, 2:9] == RAMP_START_COUNTS).all()
    assert (0 < document.heights[[3, 6], 5]).all() and (document.heights[[3, 6], 5] < RAMP_START_COUNTS).all()
    assert document.heights[1, 5] == 0


def test_second_long_straight_ramp_is_refused(land_context: AgentContext) -> None:
    side_world: float = (min(land_context.document.heights.shape) - 1) * shaping.CELL
    long_world: float = side_world * tools_terrain.RAMP_WARNING_LENGTH_SIDE_RATIO * 2
    first: ToolResult = run_tool(land_context, "ramp", {"start": [RAMP_START_WORLD[0], 80.],
        "end": [RAMP_START_WORLD[0] + long_world, 80.], "width": RAMP_WIDTH_WORLD})
    assert "straight terrain band" in first.data["warnings"][0]
    with pytest.raises(AgentToolError, match="Straight ramp refused"):
        run_tool(land_context, "ramp", {"start": [RAMP_START_WORLD[0], 400.],
            "end": [RAMP_START_WORLD[0] + long_world, 400.], "width": RAMP_WIDTH_WORLD})
    short_world: float = side_world * tools_terrain.RAMP_WARNING_LENGTH_SIDE_RATIO * SHORT_RAMP_LIMIT_RATIO
    short: ToolResult = run_tool(land_context, "ramp", {"start": list(RAMP_START_WORLD),
        "end": [RAMP_START_WORLD[0] + short_world, RAMP_START_WORLD[1]], "width": RAMP_WIDTH_WORLD})
    assert "warnings" not in short.data


@pytest.mark.parametrize("levels,step,samples,targets", [
    ([100., 110.], 20., [100., 103., 108., 110.], [100., 100., 110., 110.]),
    ([10., 30., 100.], 20., [12., 26., 60., 80.], [10., 30., 30., 100.]),
    ([-100., -30., -10.], 20., [-98., -70., -26., -12.], [-100., -100., -30., -10.]),
    ([100., 110.], 20., [48., 65., 89., 121., 149., 172.], [40., 60., 80., 130., 150., 170.]),
    ([10.], 20., [-32., 6., 14., 51.], [-30., 10., 10., 50.]),
])
def test_terrace_uses_requested_world_levels_and_endpoint_extensions(
        land_context: AgentContext, levels: list[float], step: float,
        samples: list[float], targets: list[float]) -> None:
    document: MapDocument = land_context.document
    document.height_scale = TEST_HEIGHT_SCALES[1]
    document.heights[1, 1:1 + len(samples)] = np.rint(np.array(samples) / document.height_scale).astype(np.int16)
    before: np.ndarray = document.heights.copy()
    run_tool(land_context, "terrace", {"polygon": POLYGON_WORLD, "levels": levels, "step": step})
    np.testing.assert_array_equal(document.heights[1, 1:1 + len(samples)],
                                  np.rint(np.array(targets) / document.height_scale).astype(np.int16))
    np.testing.assert_array_equal(document.heights[10:], before[10:])
    assert document.history.entries() == (("Agent: Terrace",), ())
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


@pytest.mark.parametrize("tool,arguments,title", [
    ("plateau", {"polygon": POLYGON_WORLD, "height": RAISED_HEIGHT_WORLD, "falloff": 0.}, "Plateau"),
    ("round_heights", {"polygon": POLYGON_WORLD, "step": ROUND_STEP_WORLD}, "Round heights"),
    ("erode", {"preset": "light", "iterations": EROSION_ITERATIONS}, "Erode"),
])
def test_terrain_edit_has_one_undo(land_context: AgentContext, tool: str, arguments: dict[str, object],
                                  title: str) -> None:
    document: MapDocument = land_context.document
    before: np.ndarray = _seed_heights(land_context)
    run_tool(land_context, tool, arguments)
    assert np.any(document.heights != before)
    assert document.history.entries() == ((f"Agent: {title}",), ())
    if tool == "plateau":
        assert document.heights[4, 4] == round(RAISED_HEIGHT_WORLD / document.height_scale)
    if tool == "round_heights":
        expected: np.ndarray = shaping.round_heights(before, ROUND_STEP_WORLD, document.height_scale)
        assert document.heights[4, 4] == expected[4, 4]
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


def test_protect_and_unprotect_region_are_atomic(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    run_tool(land_context, "protect_region", {"polygon": POLYGON_WORLD, "on": True})
    assert document.protected[1, 1]
    assert document.history.entries() == (("Agent: Protect region",), ())
    run_tool(land_context, "protect_region", {"polygon": POLYGON_WORLD, "on": False})
    assert document.protected is None
    assert document.history.labels[-1] == "Agent: Protect region"
    assert document.undo()
    assert document.protected[1, 1]
    assert document.undo()
    assert document.protected is None


def test_import_height_map_uses_existing_mapping(land_context: AgentContext, tmp_path: Path) -> None:
    document: MapDocument = land_context.document
    path: Path = tmp_path / "heights.r16"
    samples: np.ndarray = np.array([[0, 0], [1, 1]], np.uint16)
    path.write_bytes(grey_images.encode_r16(samples))
    before: np.ndarray = document.heights.copy()
    run_tool(land_context, "import_height_map", {"path": str(path), "scale": RAISED_HEIGHT_WORLD})
    assert document.heights[0, 0] == round(RAISED_HEIGHT_WORLD / document.height_scale)
    assert document.heights[-1, -1] == 0
    assert document.history.entries() == (("Agent: Import height map",), ())
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


def test_carve_path_owns_one_transaction(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    before: np.ndarray = document.heights.copy()
    run_tool(land_context, "carve_path", {"points": [[20., 80.], [200., 80.]], "recipe": "Path carve"})
    assert np.any(document.heights < before)
    assert len(document.sidecar.paths) == 1
    assert document.history.entries() == (("Agent: Carve path",), ())
    assert TOOLS["carve_path"].transaction == "own"
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)
    assert not document.sidecar.paths


def test_erode_compute_reads_snapshot_only(land_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = land_context.document
    before: np.ndarray = _seed_heights(land_context)
    original_job: Any = generators.erosion_job

    def job(snapshot: generators.Snapshot, inputs: generators.JobInputs, progress: Any) -> generators.ErosionPreview:
        assert not snapshot.heights.flags.writeable
        assert not np.shares_memory(snapshot.heights, document.heights)
        return original_job(snapshot, inputs, progress)

    monkeypatch.setattr(generators, "erosion_job", job)
    preview: generators.ErosionPreview = compute_erode(land_context, {
        "preset": "light", "iterations": EROSION_ITERATIONS})
    np.testing.assert_array_equal(document.heights, before)
    assert document.history.undo_label is None
    commit_erode(land_context, preview)
    assert document.history.undo_label == "Agent: Erode"
    np.testing.assert_array_equal(document.heights, preview.heights)


def test_erode_refuses_stale_commit(land_context: AgentContext) -> None:
    _seed_heights(land_context)
    preview: generators.ErosionPreview = compute_erode(land_context, {
        "preset": "light", "iterations": EROSION_ITERATIONS})
    run_tool(land_context, "sculpt", {"op": "raise", "centre": CENTRE_WORLD,
                                     "radius": RADIUS_WORLD, "strength": RAISED_HEIGHT_WORLD})
    before: np.ndarray = land_context.document.heights.copy()
    with pytest.raises(AgentToolError, match="map changed"):
        commit_erode(land_context, preview)
    np.testing.assert_array_equal(land_context.document.heights, before)


@pytest.mark.parametrize("tool,arguments,refusal", [
    ("sculpt", {"op": "set", "centre": CENTRE_WORLD, "radius": RADIUS_WORLD, "strength": 1.}, "target is required"),
    ("ramp", {"start": CENTRE_WORLD, "end": CENTRE_WORLD, "width": RADIUS_WORLD}, "shape contains no map vertices"),
    ("plateau", {"polygon": POLYGON_WORLD, "height": 0., "falloff": -1.}, "at least 0"),
    ("terrace", {"polygon": POLYGON_WORLD, "levels": [], "step": 1.}, "too few items"),
    ("terrace", {"polygon": POLYGON_WORLD, "levels": [10., 10.], "step": 20.}, "strictly increasing"),
    ("terrace", {"polygon": POLYGON_WORLD, "levels": [30., 10.], "step": 20.}, "strictly increasing"),
    ("round_heights", {"step": 0.}, "must exceed 0"),
    ("erode", {"preset": "unknown", "iterations": 1}, "must be one of"),
    ("import_height_map", {"path": "missing-height-file.r16", "scale": 1.}, "file could not be read"),
    ("protect_region", {"polygon": [[0., 0.]] * 3, "on": True}, "three distinct corners"),
    ("carve_path", {"points": [[0., 0.], [100., 100.]], "recipe": "bogus"}, "must be one of"),
])
def test_bad_input_refuses_without_history(land_context: AgentContext, tool: str,
                                          arguments: dict[str, object], refusal: str) -> None:
    before: np.ndarray = land_context.document.heights.copy()
    with pytest.raises(AgentToolError, match=refusal):
        run_tool(land_context, tool, arguments)
    np.testing.assert_array_equal(land_context.document.heights, before)
    assert land_context.document.history.entries() == ((), ())


def test_terrain_requires_land() -> None:
    document: MapDocument = MapDocument.new("space")
    context: AgentContext = AgentContext(document, None, TemplateProvider(document))
    with pytest.raises(AgentToolError, match="editable land map"):
        run_tool(context, "round_heights", {"step": 1.})




@pytest.mark.parametrize("points,original_side,expected", (
    (ROUND_12_LANE, ROUND_12_SIDE_WORLD_UNITS, True),
    (ROUND_8_RIVER, ROUND_8_SIDE_WORLD_UNITS, False)))
def test_path_shape_warning_is_advisory(land_context: AgentContext, points: list[list[float]],
                                       original_side: float, expected: bool) -> None:
    document: MapDocument = land_context.document
    scale: float = (document.width - 1) * shaping.CELL / original_side
    arguments: dict[str, object] = {"points": (np.asarray(points) * scale).tolist(),
        "recipe": "Road", "texture_slot": 0, "width": max(shaping.CELL, ROUND_12_LANE_WIDTH_WORLD_UNITS * scale),
        "meander": ROUND_12_MEANDER_RATIO, "width_variation": ROUND_12_WIDTH_VARIATION_RATIO}
    before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(land_context, "carve_path", arguments)
    shape_warnings: list[str] = [warning for warning in result.data.get("warnings", [])
        if "steep_non_rock_share" not in warning]
    assert bool(shape_warnings) is expected
    assert document.sidecar.paths
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


@pytest.mark.parametrize("tool", ("plateau", "shape_landform"))
@pytest.mark.parametrize("polygon,original_side,expected", (
    (ROUND_12_ISLANDS[0], ROUND_12_SIDE_WORLD_UNITS, True),
    (ROUND_12_ISLANDS[1], ROUND_12_SIDE_WORLD_UNITS, True),
    (ROUND_8_MESA, ROUND_8_SIDE_WORLD_UNITS, False),
    (ROUND_9_HILL, ROUND_9_SIDE_WORLD_UNITS, False)))
def test_polygon_shape_warning_is_advisory(land_context: AgentContext, tool: str,
    polygon: list[list[float]], original_side: float, expected: bool) -> None:
    document: MapDocument = MapDocument.new("land", patches=WARNING_MAP_PATCHES)
    land_context = AgentContext(document, None, TemplateProvider(document))
    scale: float = (document.width - 1) * shaping.CELL / original_side
    arguments: dict[str, object] = {"polygon": (np.asarray(polygon) * scale).tolist(), "height": RAISED_HEIGHT_WORLD}
    if tool == "plateau":
        arguments["falloff"] = RAMP_WIDTH_WORLD
    else:
        arguments.update(kind="mesa", amplitude=RAISED_HEIGHT_WORLD, feature_scale=RADIUS_WORLD,
                         edge_roughness=0.0, seed=0)
    before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(land_context, tool, arguments)
    shape_warnings: list[str] = [warning for warning in result.data.get("warnings", [])
        if "steep_non_rock_share" not in warning]
    assert bool(shape_warnings) is expected
    assert result.data["changed"] > 0
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


@pytest.mark.parametrize("length_factor,bend_factor,expected", (
    (BELOW_WARNING_THRESHOLD_RATIO, 0.0, False),
    (ABOVE_WARNING_THRESHOLD_RATIO, BELOW_WARNING_THRESHOLD_RATIO, True),
    (ABOVE_WARNING_THRESHOLD_RATIO, ABOVE_WARNING_THRESHOLD_RATIO, False)))
def test_path_warning_thresholds(land_context: AgentContext, length_factor: float,
                                 bend_factor: float, expected: bool) -> None:
    side: float = (land_context.document.width - 1) * shaping.CELL
    length: float = side * tools_terrain.MIN_WARNING_PATH_LENGTH_SIDE_RATIO * length_factor
    deviation: float = length * tools_terrain.MAX_WARNING_PATH_DEVIATION_LENGTH_RATIO * bend_factor
    points: np.ndarray = np.array([[0.0, side * HALF_RATIO],
        [length * HALF_RATIO, side * HALF_RATIO + deviation], [length, side * HALF_RATIO]])
    assert bool(tools_terrain.path_shape_warnings(land_context.document, points)) is expected


@pytest.mark.parametrize("tool", ("plateau", "shape_landform"))
@pytest.mark.parametrize("polygon", URBAN_BANDS_WORLD)
def test_zigzag_band_warning_at_call_time(tool: str, polygon: list[list[float]]) -> None:
    document: MapDocument = MapDocument.new("land", patches=WARNING_MAP_PATCHES)
    context: AgentContext = AgentContext(document, None, TemplateProvider(document))
    scale: float = (document.width - 1) * shaping.CELL / URBAN_SIDE_WORLD_UNITS
    arguments: dict[str, object] = {"polygon": (np.asarray(polygon) * scale).tolist(),
                                    "height": RAISED_HEIGHT_WORLD}
    if tool == "plateau":
        arguments["falloff"] = RAMP_WIDTH_WORLD
    else:
        arguments.update(kind="mesa", amplitude=RAISED_HEIGHT_WORLD, feature_scale=RADIUS_WORLD,
                         edge_roughness=0.0, seed=0)
    before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, tool, arguments)
    assert "Long thin raised bands read as artificial" in result.data["warnings"][0]
    assert "offset hills of different sizes" in result.data["warnings"][0]
    assert result.data["changed"] > 0
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


@pytest.mark.parametrize("length_factor,ratio_factor,expected", (
    (BELOW_WARNING_THRESHOLD_RATIO, ABOVE_WARNING_THRESHOLD_RATIO, False),
    (ABOVE_WARNING_THRESHOLD_RATIO, BELOW_WARNING_THRESHOLD_RATIO, False),
    (ABOVE_WARNING_THRESHOLD_RATIO, ABOVE_WARNING_THRESHOLD_RATIO, True)))
def test_elongated_warning_thresholds(land_context: AgentContext, length_factor: float,
                                     ratio_factor: float, expected: bool) -> None:
    side: float = (land_context.document.width - 1) * shaping.CELL
    length: float = side * regularity.MIN_ELONGATED_LENGTH_SIDE_RATIO * length_factor
    width: float = length / (regularity.MIN_ELONGATED_LENGTH_WIDTH_RATIO * ratio_factor)
    origin: float = side * WARNING_BAND_MARGIN_SIDE_RATIO
    points: np.ndarray = np.array([[origin, origin], [origin + length, origin],
        [origin + length, origin + width], [origin, origin + width]])
    warnings: list[str] = tools_terrain._polygon_shape_warnings(land_context.document, points)
    assert any("Long thin raised bands" in warning for warning in warnings) is expected


@pytest.mark.parametrize("seed", (950, 951, 952, 971))
def test_r19_plateau_falloff_width_varies_along_frame(seed: int, tmp_path: Path) -> None:
    import json
    from pathlib import Path
    from tededit import terrain_noise
    from editing_helpers import make_editable_map

    calls: list[dict[str, Any]] = json.loads((Path(__file__).parent / "fixtures/r19_calls.json").read_text(encoding="utf-8"))
    arguments: dict[str, Any] = next(call["arguments"] for call in calls if call["tool"] == "plateau" and call["arguments"]["seed"] == seed)
    polygon: tuple[tuple[float, float], ...] = tuple(map(tuple, arguments["polygon"]))
    points: np.ndarray = np.concatenate([
        np.linspace(start, end, max(MIN_EDGE_SAMPLE_COUNT, int(np.linalg.norm(np.subtract(end, start)) / shaping.CELL)))
        for start, end in zip(polygon, polygon[1:] + polygon[:1])
    ])
    widths: np.ndarray = terrain_noise.calculate_plateau_falloff_world(
        arguments["falloff"], points[:, 0], points[:, 1], terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO, seed,
    )
    assert np.ptp(widths) / arguments["falloff"] >= terrain_noise.PLATEAU_FALLOFF_VARIATION_RATIO
    spec: shaping.PlateauSpec = shaping.PlateauSpec(polygon, arguments["height"], arguments["falloff"], "both")
    shape: tuple[int, int] = REPLAY_TERRAIN_SHAPE
    rough: shaping.Window = terrain_noise.rough_plateau_window(spec, shape, terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO, seed)
    assert np.any((rough.weight > 0) & (rough.weight < 1))
    document: MapDocument = make_editable_map(tmp_path, np.zeros(shape, dtype=np.int16))
    context: AgentContext = AgentContext(document, None, TemplateProvider(document))
    run_tool(context, "plateau", arguments)
    expected: np.ndarray = shaping.blend(
        np.zeros_like(document.heights[rough.rows, rough.cols]), rough, document.height_scale, "both",
    )[0]
    np.testing.assert_array_equal(document.heights[rough.rows, rough.cols], expected)
    measured_widths: list[float] = _measure_frame_slope_widths(document, polygon, arguments["height"], arguments["falloff"])
    assert np.ptp(measured_widths) / arguments["falloff"] >= terrain_noise.PLATEAU_FALLOFF_VARIATION_RATIO
    exact: shaping.Window = terrain_noise.rough_plateau_window(spec, shape, 0.0, seed)
    built: shaping.Window = shaping.plateau_window(spec, shape)
    assert exact.rows == built.rows and exact.cols == built.cols
    np.testing.assert_array_equal(exact.weight, built.weight)
    np.testing.assert_array_equal(exact.target, built.target)


def _measure_frame_slope_widths(
    document: MapDocument, polygon: tuple[tuple[float, float], ...], height_world: float, falloff_world: float,
) -> list[float]:
    widths_world: list[float] = []
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        delta: np.ndarray = np.subtract(end, start)
        normal: np.ndarray = np.array((-delta[1], delta[0])) / np.linalg.norm(delta)
        for fraction in FRAME_EDGE_SAMPLE_FRACTIONS:
            point: np.ndarray = np.asarray(start) + delta * fraction
            probe: np.ndarray = point + normal
            if shaping.inside_polygon(list(polygon), probe[0], probe[1]):
                normal = -normal
            offsets_world: np.ndarray = np.arange(-falloff_world, PROFILE_REACH_FALLOFFS * falloff_world, shaping.CELL)
            indices: np.ndarray = np.rint((point + offsets_world[:, None] * normal) / shaping.CELL).astype(int)
            if np.any(indices < 0) or np.any(indices >= np.asarray(document.heights.shape[::-1])):
                continue
            samples_world: np.ndarray = heights_world[indices[:, 1], indices[:, 0]]
            transition: np.ndarray = np.flatnonzero((samples_world > 0) & (samples_world < height_world))
            if transition.size:
                widths_world.append(float(transition[-1] - transition[0] + 1) * shaping.CELL)
    return widths_world


def test_river_bend_offset_rate_stays_under_one() -> None:
    arc_world: np.ndarray
    _, arc_world = paths.curve_of(R47_RIVER_POINTS)
    assert terrain_noise.RIVER_BEND_MAX_OFFSET_RATE_RATIO <= 1.0
    for excursion_world in RIVER_BEND_EXCURSIONS_WORLD:
        for seed in RIVER_BEND_SEEDS:
            offsets_world: np.ndarray = terrain_noise.compute_river_bend_offsets_world(arc_world, excursion_world, seed)
            rate_ratio: float = float(np.max(np.abs(np.gradient(offsets_world, arc_world))))
            assert rate_ratio <= terrain_noise.RIVER_BEND_MAX_OFFSET_RATE_RATIO + RATE_TOLERANCE_RATIO, (
                excursion_world, seed, rate_ratio)


def test_river_longest_straight_reach_under_shipped_ceiling() -> None:
    document: MapDocument = MapDocument.new("land", patches=RIVER_MAP_PATCHES)
    for seed in RIVER_REACH_SEEDS:
        recipe: paths.OrganicRecipe = paths.OrganicRecipe(width=R47_RIVER_WIDTH_WORLD, seed=seed)
        course: tools_terrain.RiverCourse = tools_terrain._bend_river_course(
            document, R47_RIVER_POINTS, recipe, R47_RIVER_MEANDER_RATIO,
            water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO, ())
        measured: water_profile.ChannelCourse = water_profile.measure_channel_course(np.asarray(course.points))
        assert course.added_excursion_world > 0
        assert measured.longest_straight_reach_world <= water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD, seed
        assert not regularity.is_straight_channel_course(measured)


# a whole-map smooth_relief took the frame's rim relief ratio 0.786 -> 0.466. These arguments flatten
# whatever is not held; with the frame held, only the play area's own smoothing moves the ratio (its denominator).
FLATTENING_SMOOTH_ARGUMENTS: dict[str, float] = {"blend": 1.0, "feature_scale": 1000.0}
MIN_KEPT_RIM_RELIEF_RATIO = 0.95
# Past POLYGON_WORLD's far corner by more than SCALE_FALLOFF_MIN_WORLD, and short of a sculpt at the 1x1 map's far
# corner.
HELD_FOOTPRINT_SIDE_WORLD = 400.0


def test_smooth_relief_keeps_frame_rim_relief() -> None:
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    document: MapDocument = context.document
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    footprint: np.ndarray = tools_frame.read_frame_footprint(document)
    frame_heights: np.ndarray = document.heights[footprint].copy()
    before_ratio: float = census.measure_rim_profile(document)["rim_relief_ratio"]
    run_tool(context, "smooth_relief", FLATTENING_SMOOTH_ARGUMENTS)
    assert footprint.any()
    np.testing.assert_array_equal(document.heights[footprint], frame_heights)
    assert census.measure_rim_profile(document)["rim_relief_ratio"] >= before_ratio * MIN_KEPT_RIM_RELIEF_RATIO


def record_frame_footprint_under_polygon(document: MapDocument) -> None:
    """A frame_map record whose footprint is every vertex within HELD_FOOTPRINT_SIDE_WORLD of the origin, which holds
    POLYGON_WORLD with its falloff, as if a frame had raised them."""
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(document.heights.shape) * shaping.CELL
    footprint: np.ndarray = (grid_x <= HELD_FOOTPRINT_SIDE_WORLD) & (grid_y <= HELD_FOOTPRINT_SIDE_WORLD)
    ground: np.ndarray = document.heights.copy()
    tools_frame.record_frame_ground(document, ground, np.where(footprint, ground + 1, ground).astype(ground.dtype))


def test_smooth_relief_names_frame_hold(land_context: AgentContext) -> None:
    """three smooth_relief calls over the frame-held east scarp moved it 0.1-0.3 world units, and no tool
    said the frame held it."""
    _seed_heights(land_context)
    record_frame_footprint_under_polygon(land_context.document)
    result: ToolResult = run_tool(land_context, "smooth_relief", {
        "polygon": POLYGON_WORLD, "falloff": tools_terrain.SCALE_FALLOFF_MIN_WORLD})
    assert result.data["held_vertex_share"] > tools_terrain.HELD_WINDOW_REPORT_MIN_RATIO
    assert result.data["held_by"] == "frame footprint"
    assert "frame_map" in result.data["held_by_fix"]
    assert any("frame footprint" in warning for warning in result.data["warnings"])


def test_sculpt_reports_held_share(land_context: AgentContext) -> None:
    record_frame_footprint_under_polygon(land_context.document)
    held: ToolResult = run_tool(land_context, "sculpt", {"op": "raise", "centre": CENTRE_WORLD,
                                                         "radius": RADIUS_WORLD, "strength": RAISED_HEIGHT_WORLD})
    assert held.data["held_vertex_share"] == 1.0
    assert held.data["held_by"] == "frame footprint"
    assert held.warning is not None and "frame_map" in held.warning
    far_corner_world: float = (land_context.document.heights.shape[0] - 1) * shaping.CELL - CENTRE_WORLD[0]
    open_ground: ToolResult = run_tool(land_context, "sculpt", {
        "op": "raise", "centre": [far_corner_world, far_corner_world], "radius": RADIUS_WORLD,
        "strength": RAISED_HEIGHT_WORLD})
    assert open_ground.data["held_vertex_share"] == 0.0
    assert "held_by" not in open_ground.data


# a whole-map smooth_relief filled pond beds, 0.0263 -> 0.0235 of the map under the water table. A bowl this
# deep under a table at 0 over ground this high stands in for a pond.
POND_TEST_PATCHES = "4x4"
POND_GROUND_WORLD = 10.0
POND_BOWL_RADIUS_WORLD = 200.0
POND_BOWL_DEPTH_WORLD = 20.0
POND_OUTLINE_VERTEX_COUNT = 32


def test_smooth_relief_holds_pond_beds() -> None:
    document: MapDocument = MapDocument.new("land", patches=POND_TEST_PATCHES)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(document.heights.shape) * shaping.CELL
    middle_world: float = (document.width - 1) * shaping.CELL / 2
    distance_world: np.ndarray = np.hypot(rows_world - middle_world, cols_world - middle_world)
    bowl_world: np.ndarray = POND_BOWL_DEPTH_WORLD * np.clip(1.0 - distance_world / POND_BOWL_RADIUS_WORLD, 0.0, 1.0)
    document.heights[:] = np.rint((POND_GROUND_WORLD - bowl_world) / document.height_scale).astype(np.int16)
    document.set_field("terrain.water_render_mode", None, "Water")
    document.set_field("terrain.water_table_height", None, 0.0)
    angles: np.ndarray = np.linspace(0.0, 2.0 * np.pi, POND_OUTLINE_VERTEX_COUNT, endpoint=False)
    outline_world: tuple[tuple[float, float], ...] = tuple(
        (middle_world + POND_BOWL_RADIUS_WORLD * float(np.cos(angle)),
         middle_world + POND_BOWL_RADIUS_WORLD * float(np.sin(angle))) for angle in angles)
    tools_water._record_ponds(document, [tools_water.PondPlan(
        outline_world, distance_world <= POND_BOWL_RADIUS_WORLD, (middle_world, middle_world), POND_BOWL_DEPTH_WORLD)], ())
    pond_water: np.ndarray = tools_water.rasterize_pond_water(document)
    pond_heights: np.ndarray = document.heights[pond_water].copy()
    assert pond_water.any()
    run_tool(context, "smooth_relief", FLATTENING_SMOOTH_ARGUMENTS)
    np.testing.assert_array_equal(document.heights[pond_water], pond_heights)
    np.testing.assert_array_equal(tools_water.rasterize_pond_water(document), pond_water)

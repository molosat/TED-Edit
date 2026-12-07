"""Exercise geometric detectors and live read-only analysis using isolated fixtures."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import get_ident
from types import SimpleNamespace
from typing import Callable, cast
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from tededit.agent import AgentContext, TOOLS, ToolResult, run_tool
from tededit.agent.registry import ToolSpec
from tededit.agent import census, regularity
from tededit.document import MapDocument
from tededit import paths, shaping
from tededit.agent.authoring import water_profile
from tededit.sidecar import Sidecar
from test_agent_terrain import URBAN_BANDS_WORLD, URBAN_SIDE_WORLD_UNITS
from tededit.progress import Cancelled
from tededit.agent.live import LiveSession
from tededit.ui.main_window import MainWindow
from test_agent_census import configured_context as configured_context
from test_agent_reference import reference_context as reference_context
from test_ui_agent_bridge import (app as app, fake_3d as fake_3d, make_window as make_window,
    bridge_window as bridge_window, client as client, worker as worker, finish)

SIDE_VERTICES = 201
SIDE_WORLD_UNITS = (SIDE_VERTICES - 1) * regularity.GRID_SPACING_WORLD_UNITS
RANDOM_SEED = 420
ROW_COUNT = 9
ROW_SPACING_WORLD_UNITS = 150.0
PREVIOUS_CACHE_VERSION = 4
ELLIPSE_HORIZONTAL_RADIUS_CELLS = 70.0
ELLIPSE_VERTICAL_RADIUS_CELLS = 45.0
ROAD_WIDTH_RATIO = 0.10
WARP_AMPLITUDE_CELLS = 12.0
WARP_FREQUENCY = 9.0
BAND_HALF_WIDTH_CELLS = 12.0
HEIGHT_STEP_WORLD_UNITS = 100.0
TEXTURE_SLOT_COUNT = 4
ROW_NEGATIVE_TYPE_COUNT = 3
ROW_JITTER_SPACING_RATIO = 0.25
SQUARE_PERIMETER_SIDE_COUNT = 4
TEXTURE_DITHER_RATIO = 0.18
HEIGHT_NOISE_WORLD_UNITS = 3.0
HEIGHT_RAMP_WORLD_UNITS_PER_CELL = 2.0
CENTRE_TOLERANCE_SIDE_RATIO = 0.05
RIM_TEST_WIDTH_CELLS = 2
BAND_TEST_SMALL_WIGGLE_SIDE_RATIO = 0.01
BAND_TEST_BEND_SIDE_RATIO = 0.10
BAND_TEST_HALF_WIDTH_SIDE_RATIO = 0.02
BAND_TEST_MARGIN_SIDE_RATIO = 0.10
FULL_TURN_RADIANS = 2 * np.pi
NATURAL_HILL_LOBE_AMPLITUDE_RATIO = 0.35
NATURAL_HILL_LOBE_COUNT = 3
HALF_RATIO = 0.5
DIAGONAL_BAND_HALF_LENGTH_SIDE_RATIO = 0.30
ELONGATED_TEST_LENGTH_SIDE_RATIO = 0.65
ELONGATED_TEST_HALF_WIDTH_SIDE_RATIO = 0.018
ELONGATED_TEST_CENTRES_SIDE_RATIO = (0.30, 0.65)
CHANNEL_BEND_SIDE_RATIO = 0.06
CHANNEL_HALF_WIDTH_SIDE_RATIO = 0.005
COMPACT_HILL_RADIUS_SIDE_RATIO = 0.20
MULTILEVEL_HEIGHT_WORLD_UNITS = 185.0
ANGLE_THRESHOLD_OFFSET_DEGREES = 0.1
PARALLEL_TEST_OFFSET_SIDE_RATIO = 0.08
# A V-shaped river whose legs run 1,200 units at 45 degrees: it bends past both natural course floors (sinuosity 1.41,
# excursion 50%), yet each leg is a ruler reach no grid-axis detector sees.
V_RIVER_POINTS: tuple[tuple[float, float], ...] = ((500.0, 500.0), (1349.0, 1349.0), (2198.0, 500.0))
CHANNEL_MAP_PATCHES = "6x6"
# doglegs at both ends carry the whole course past the natural floors (sinuosity 1.12, excursion 12%)
# while the 2,062-unit middle runs ruler straight at an oblique heading.
DOGLEG_CANYON_POINTS: tuple[tuple[float, float], ...] = (
    (300.0, 300.0), (900.0, 500.0), (1400.0, 2500.0), (2000.0, 2700.0))
DOGLEG_CANYON_RECIPE: paths.Recipe = paths.Recipe(width=96.0, carve=80.0, bank=20.0)


def make_document(side: int = SIDE_VERTICES) -> MapDocument:
    extent: float = (side - 1) * regularity.GRID_SPACING_WORLD_UNITS
    return cast(MapDocument, SimpleNamespace(kind="land", heights=np.zeros((side, side)),
        layers=np.zeros((side, side), dtype=np.uint8), height_scale=1.0, objects=(),
        placement_bounds=lambda: (0.0, extent, 0.0, extent), playable_bounds=lambda: None))


def shape_findings(document: MapDocument, kind: str, layer: str) -> list[regularity.Finding]:
    return [item for item in regularity.find_regular_shapes(document)["findings"]
            if item["kind"] == kind and item["layer"] == layer]


@pytest.mark.parametrize("layer", ("textures", "heights:50"))
def test_straight_band_and_warped_negative(layer: str) -> None:
    document: MapDocument = make_document()
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.layers.shape)
    centre: float = SIDE_VERTICES / 2
    for warped in (False, True):
        offset: np.ndarray | float = WARP_AMPLITUDE_CELLS * np.sin(columns / SIDE_VERTICES * WARP_FREQUENCY * np.pi) if warped else 0.0
        band: np.ndarray = np.abs(rows - centre - offset) < BAND_HALF_WIDTH_CELLS
        document.layers = band.astype(np.uint8) if layer == "textures" else np.zeros_like(document.layers)
        document.heights = band.astype(float) * HEIGHT_STEP_WORLD_UNITS if layer != "textures" else np.zeros_like(document.heights)
        findings: list[regularity.Finding] = shape_findings(document, "straight_edge", layer)
        assert bool(findings) is not warped
        if findings:
            assert findings[0]["size"]["length_world_units"] > SIDE_WORLD_UNITS * regularity.MIN_STRAIGHT_LENGTH_SIDE_RATIO
            assert findings[0]["location"]["bounding_box_world_units"]


@pytest.mark.parametrize("is_circle", (False, True))
@pytest.mark.parametrize("layer", ("textures", "heights:50"))
def test_ellipse_road_and_warped_negative(is_circle: bool, layer: str) -> None:
    document: MapDocument = make_document()
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.layers.shape)
    centre: float = (SIDE_VERTICES - 1) / 2
    vertical_radius: float = ELLIPSE_HORIZONTAL_RADIUS_CELLS if is_circle else ELLIPSE_VERTICAL_RADIUS_CELLS
    radial: np.ndarray = np.sqrt(((columns - centre) / ELLIPSE_HORIZONTAL_RADIUS_CELLS)**2 + ((rows - centre) / vertical_radius)**2)
    angle: np.ndarray = np.arctan2(rows - centre, columns - centre)
    for warped in (False, True):
        offset: np.ndarray | float = ROAD_WIDTH_RATIO * np.sin(angle * WARP_FREQUENCY) if warped else 0.0
        band: np.ndarray = (np.abs(radial - 1 - offset) < ROAD_WIDTH_RATIO).astype(np.uint8)
        document.layers = band if layer == "textures" else np.zeros_like(band)
        document.heights = band * HEIGHT_STEP_WORLD_UNITS if layer != "textures" else np.zeros_like(band)
        findings: list[regularity.Finding] = shape_findings(document, "regular_arc", layer)
        assert bool(findings) is not warped
        if findings:
            assert len(findings) == 2
            assert findings[0]["location"]["radii_world_units"]


@pytest.mark.parametrize("is_ring", (False, True))
def test_dithered_coverage_preserves_large_shapes(is_ring: bool) -> None:
    document: MapDocument = make_document()
    random: np.random.Generator = np.random.default_rng(RANDOM_SEED)
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.layers.shape)
    centre: float = (SIDE_VERTICES - 1) / 2
    if is_ring:
        radial: np.ndarray = np.sqrt(((columns - centre) / ELLIPSE_HORIZONTAL_RADIUS_CELLS)**2 +
                                    ((rows - centre) / ELLIPSE_VERTICAL_RADIUS_CELLS)**2)
        band: np.ndarray = np.abs(radial - 1) < ROAD_WIDTH_RATIO
    else:
        band = np.abs(rows - centre) < BAND_HALF_WIDTH_CELLS
    document.layers = band.astype(np.uint8)
    # Alternate slots interrupt the winning-slot boundary at brush-noise scale.
    document.layers[random.random(band.shape) < TEXTURE_DITHER_RATIO] = TEXTURE_SLOT_COUNT - 1
    kind: str = "regular_arc" if is_ring else "straight_edge"
    findings: list[regularity.Finding] = shape_findings(document, kind, "textures")
    assert findings
    if is_ring:
        assert any(np.allclose(item["location"]["centre_world_units"],
                               [SIDE_WORLD_UNITS / 2, SIDE_WORLD_UNITS / 2],
                               atol=SIDE_WORLD_UNITS * CENTRE_TOLERANCE_SIDE_RATIO) for item in findings)
    else:
        assert all(abs(item["location"]["start_world_units"][1] - SIDE_WORLD_UNITS / 2) <
                   BAND_HALF_WIDTH_CELLS * regularity.GRID_SPACING_WORLD_UNITS * regularity.XY_DIMENSIONS
                   for item in findings)


def test_noisy_height_contour_preserves_straight_edge() -> None:
    document: MapDocument = make_document()
    random: np.random.Generator = np.random.default_rng(RANDOM_SEED)
    rows: np.ndarray = np.indices(document.heights.shape)[0]
    document.heights = (HEIGHT_STEP_WORLD_UNITS / 2 +
                        (rows - SIDE_VERTICES // 2) * HEIGHT_RAMP_WORLD_UNITS_PER_CELL)
    document.heights += random.normal(0, HEIGHT_NOISE_WORLD_UNITS, document.heights.shape)
    assert shape_findings(document, "straight_edge", "heights:50")


def test_height_contour_shapes_match_the_full_scan() -> None:
    document: MapDocument = make_document()
    rows: np.ndarray = np.indices(document.heights.shape)[0]
    document.heights = (rows > SIDE_VERTICES // 2).astype(float) * HEIGHT_STEP_WORLD_UNITS
    full_scan: list[regularity.Finding] = [item for item in regularity.find_regular_shapes(document)["findings"]
                                           if item["layer"].startswith("heights:")]
    contour_only: list[regularity.Finding] = regularity.find_height_contour_shapes(document.heights)
    assert any(item["kind"] == "straight_edge" for item in contour_only)
    assert contour_only == full_scan


def test_terrain_rim_is_not_a_layout_finding() -> None:
    document: MapDocument = make_document()
    document.layers[:RIM_TEST_WIDTH_CELLS] = 1
    assert not shape_findings(document, "straight_edge", "textures")


@pytest.mark.parametrize("layer", ("heights", "textures", "objects"))
def test_mirrored_layers_and_noise_negative(layer: str) -> None:
    document: MapDocument = make_document()
    random: np.random.Generator = np.random.default_rng(RANDOM_SEED)
    half: np.ndarray = random.integers(0, TEXTURE_SLOT_COUNT, (SIDE_VERTICES // 2, SIDE_VERTICES))
    mirrored: np.ndarray = np.concatenate((half, np.zeros((1, SIDE_VERTICES)), half[::-1]))
    if layer == "heights":
        document.heights = mirrored
    elif layer == "textures":
        document.layers = mirrored.astype(np.uint8)
    else:
        half_points: np.ndarray = random.uniform(0, SIDE_WORLD_UNITS, (ROW_COUNT, 2))
        points: np.ndarray = np.concatenate((half_points, half_points * [1, -1] + [0, SIDE_WORLD_UNITS]))
        document.objects = tuple(SimpleNamespace(type_crc=1, position=tuple(point)) for point in points)
    findings: list[regularity.Finding] = shape_findings(document, "mirrored_layout", layer)
    assert findings and findings[0]["size"]["score_ratio"] == 1
    assert findings[0]["size"]["width_world_units"] == SIDE_WORLD_UNITS
    assert findings[0]["location"]["start_world_units"] == [0.0, 0.0]
    assert len(shape_findings(make_document(), "mirrored_layout", "heights")) == 0
    if layer == "objects":
        document.objects = tuple(SimpleNamespace(type_crc=1, position=tuple(point)) for point in random.uniform(0, SIDE_WORLD_UNITS, (ROW_COUNT, 2)))
    elif layer == "heights":
        document.heights = random.integers(0, TEXTURE_SLOT_COUNT, document.heights.shape)
    else:
        document.layers = random.integers(0, TEXTURE_SLOT_COUNT, document.layers.shape, dtype=np.uint8)
    assert not shape_findings(document, "mirrored_layout", layer)


def test_mirrored_heights_survive_small_local_variation() -> None:
    document: MapDocument = make_document()
    random: np.random.Generator = np.random.default_rng(RANDOM_SEED)
    half: np.ndarray = random.uniform(0, HEIGHT_STEP_WORLD_UNITS, (SIDE_VERTICES // 2, SIDE_VERTICES))
    document.heights = np.concatenate((half, np.zeros((1, SIDE_VERTICES)), half[::-1]))
    document.heights += random.uniform(-HEIGHT_NOISE_WORLD_UNITS, HEIGHT_NOISE_WORLD_UNITS, document.heights.shape)
    findings: list[regularity.Finding] = shape_findings(document, "mirrored_layout", "heights")
    assert findings
    assert regularity.HEIGHT_SYMMETRY_THRESHOLD_RATIO <= findings[0]["size"]["score_ratio"] < 1


def test_object_rows_clutter_types_and_jitter() -> None:
    document: MapDocument = make_document()
    random: np.random.Generator = np.random.default_rng(RANDOM_SEED)
    row: np.ndarray = np.column_stack((np.arange(ROW_COUNT) * ROW_SPACING_WORLD_UNITS, np.full(ROW_COUNT, SIDE_WORLD_UNITS / 2)))
    clutter: np.ndarray = random.uniform(0, SIDE_WORLD_UNITS, (ROW_COUNT, 2))
    document.objects = tuple(SimpleNamespace(type_crc=1, position=tuple(point)) for point in np.concatenate((row, clutter)))
    findings: list[regularity.Finding] = shape_findings(document, "object_row", "objects")
    assert len(findings) == 1 and findings[0]["size"]["count"] == ROW_COUNT
    assert regularity.find_regular_shapes(document)["metrics"]["object_row_count"] == 1
    document.objects = tuple(SimpleNamespace(type_crc=index % ROW_NEGATIVE_TYPE_COUNT, position=tuple(point)) for index, point in enumerate(row))
    assert not shape_findings(document, "object_row", "objects")
    row += random.uniform(-ROW_SPACING_WORLD_UNITS * ROW_JITTER_SPACING_RATIO, ROW_SPACING_WORLD_UNITS * ROW_JITTER_SPACING_RATIO, row.shape)
    document.objects = tuple(SimpleNamespace(type_crc=1, position=tuple(point)) for point in row)
    assert not shape_findings(document, "object_row", "objects")


def test_space_cancellation_schema_and_direct_tool() -> None:
    document: MapDocument = make_document()
    cancelled: Mock = Mock(side_effect=Cancelled)
    with pytest.raises(Cancelled):
        regularity.find_regular_shapes(document, cancelled)
    during_analysis: Mock = Mock(side_effect=(None, None, Cancelled))
    with pytest.raises(Cancelled):
        regularity.find_regular_shapes(document, during_analysis)
    document.kind = "space"
    assert regularity.find_regular_shapes(document)["findings"] == []
    specification: ToolSpec = TOOLS["find_regular_shapes"]
    assert not specification.mutates and specification.compute is not None and specification.commit is not None
    context: AgentContext = AgentContext(document, None, cast(object, None))
    result: ToolResult = run_tool(context, "find_regular_shapes", {})
    assert result.data["field_descriptions"]["location"]
    assert specification.input_schema["additionalProperties"] is False


def test_census_metrics_comparison_and_version_recompute(configured_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    assert census.CACHE_VERSION > PREVIOUS_CACHE_VERSION
    monkeypatch.setattr(census, "CACHE_VERSION", PREVIOUS_CACHE_VERSION)
    previous: census.CensusBuild = census.build_census(configured_context.game)
    monkeypatch.setattr(census, "CACHE_VERSION", PREVIOUS_CACHE_VERSION + 1)
    describe: Mock = Mock(wraps=census.describe_map)
    monkeypatch.setattr(census, "describe_map", describe)
    refreshed: census.CensusBuild = census.build_census(configured_context.game)
    assert describe.call_count == len(previous.rows)
    current: census.CensusRow = census.describe_document(configured_context.document, configured_context.provider)
    expected: regularity.RegularityMetrics = regularity.find_regular_shapes(configured_context.document)["metrics"]
    comparison: census.CensusComparison = census.compare_rows(current, refreshed.rows, {"match_size": False})
    for name, value in expected.items():
        assert current[name] == value
        assert comparison["metrics"][name]["value"] == value
    assert census.build_census(configured_context.game).rows == refreshed.rows
    assert describe.call_count == len(previous.rows)


def test_reported_lengths_use_terrain_perimeter() -> None:
    document: MapDocument = make_document()
    document.layers[SIDE_VERTICES // 2:] = 1
    result: regularity.RegularityResult = regularity.find_regular_shapes(document)
    lengths: float = sum(item["size"]["length_world_units"] for item in result["findings"] if item["kind"] == "straight_edge")
    assert len([item for item in result["findings"] if item["kind"] == "straight_edge"]) == 1
    assert SIDE_WORLD_UNITS * regularity.MIN_STRAIGHT_LENGTH_SIDE_RATIO < lengths < SIDE_WORLD_UNITS
    assert result["metrics"]["straight_edge_ratio"] == pytest.approx(lengths / (SIDE_WORLD_UNITS * SQUARE_PERIMETER_SIDE_COUNT))
    assert result["metrics"]["regular_arc_ratio"] == 0
    assert result["metrics"]["object_row_count"] == 0


def test_regular_shapes_uses_live_worker_snapshot(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch) -> None:
    original: Callable[..., regularity.RegularityResult] = regularity.find_regular_shapes
    threads: list[int] = []

    def inspect_snapshot(document: MapDocument, check_cancelled: Callable[[], None] | None = None,
                         symmetry: regularity.SymmetryResult | None = None,
                         team_base_positions: np.ndarray | None = None,
                         look_up_model_extent: regularity.ModelExtentLookup | None = None) -> regularity.RegularityResult:
        threads.append(get_ident())
        assert not document.heights.flags.writeable
        return original(document, check_cancelled, symmetry)

    monkeypatch.setattr(regularity, "find_regular_shapes", inspect_snapshot)
    before: bytes = bridge_window.document.preview_bytes
    history: tuple[str, ...] = tuple(bridge_window.document.history.labels)
    result: ToolResult = finish(app, worker.submit(client.call, "find_regular_shapes", {}))
    assert threads and all(thread != get_ident() for thread in threads)
    assert "metrics" in result.data
    assert bridge_window.document.preview_bytes == before
    assert tuple(bridge_window.document.history.labels) == history


def test_near_degenerate_conic_is_not_an_arc(monkeypatch: pytest.MonkeyPatch) -> None:
    # Shipped boundaries produced a positive but vanishing eigenvalue, and solving it raised Singular matrix.
    vanishing: np.ndarray = np.array([regularity.MIN_CONIC_EIGENVALUE_RATIO / 2, 1.])
    monkeypatch.setattr(regularity.np.linalg, "eigh", lambda _matrix: (vanishing, np.eye(2)))
    monkeypatch.setattr(regularity.np.linalg, "solve", Mock(side_effect=np.linalg.LinAlgError("Singular matrix")))
    angles: np.ndarray = np.linspace(0., np.pi, regularity.MIN_ARC_POINTS * 2)
    points: np.ndarray = np.column_stack((np.cos(angles), np.sin(angles))) * SIDE_WORLD_UNITS / 4
    assert regularity._fit_arc(points, SIDE_WORLD_UNITS, "textures") is None


@pytest.mark.parametrize("layer", ("textures", "heights:50"))
def test_band_centreline_ignores_small_wiggles_but_rejects_bends(layer: str) -> None:
    document: MapDocument = make_document()
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.layers.shape)
    centre: float = SIDE_VERTICES * HALF_RATIO
    for amplitude_ratio, expected in ((BAND_TEST_SMALL_WIGGLE_SIDE_RATIO, True), (BAND_TEST_BEND_SIDE_RATIO, False)):
        centreline: np.ndarray = centre + SIDE_VERTICES * amplitude_ratio * np.sin(columns / SIDE_VERTICES * FULL_TURN_RADIANS)
        band: np.ndarray = (np.abs(rows - centreline) < SIDE_VERTICES * BAND_TEST_HALF_WIDTH_SIDE_RATIO) & (columns > SIDE_VERTICES * BAND_TEST_MARGIN_SIDE_RATIO) & (columns < SIDE_VERTICES * (1 - BAND_TEST_MARGIN_SIDE_RATIO))
        document.layers = band.astype(np.uint8) if layer == "textures" else np.zeros_like(document.layers)
        document.heights = band * HEIGHT_STEP_WORLD_UNITS if layer != "textures" else np.zeros_like(document.heights)
        findings: list[regularity.Finding] = shape_findings(document, "straight_band", layer)
        assert bool(findings) is expected
        if findings:
            assert findings[0]["size"]["residual_ratio"] <= regularity.MAX_BAND_DEVIATION_LENGTH_RATIO


@pytest.mark.parametrize("layer", ("textures", "heights:50"))
def test_convex_oval_and_lobed_natural_hill(layer: str) -> None:
    document: MapDocument = make_document()
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.layers.shape)
    horizontal: np.ndarray = (columns - SIDE_VERTICES * HALF_RATIO) / ELLIPSE_HORIZONTAL_RADIUS_CELLS
    vertical: np.ndarray = (rows - SIDE_VERTICES * HALF_RATIO) / ELLIPSE_VERTICAL_RADIUS_CELLS
    radius: np.ndarray = np.hypot(horizontal, vertical)
    angle: np.ndarray = np.arctan2(vertical, horizontal)
    for lobed in (False, True):
        outline: np.ndarray | float = 1 + NATURAL_HILL_LOBE_AMPLITUDE_RATIO * np.sin(angle * NATURAL_HILL_LOBE_COUNT) if lobed else 1.0
        region: np.ndarray = radius < outline
        document.layers = region.astype(np.uint8) if layer == "textures" else np.zeros_like(document.layers)
        document.heights = region * HEIGHT_STEP_WORLD_UNITS if layer != "textures" else np.zeros_like(document.heights)
        findings: list[regularity.Finding] = shape_findings(document, "convex_blob", layer)
        assert bool(findings) is not lobed
        if findings:
            assert findings[0]["size"]["convexity_ratio"] >= regularity.MIN_BLOB_CONVEXITY_RATIO
            assert findings[0]["size"]["area_map_ratio"] >= regularity.MIN_BLOB_AREA_MAP_RATIO


@pytest.mark.parametrize("angle_radians", (0.0, np.pi / SQUARE_PERIMETER_SIDE_COUNT))
def test_diagonal_band_uses_principal_length(angle_radians: float) -> None:
    document: MapDocument = make_document()
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.layers.shape)
    horizontal: np.ndarray = columns - SIDE_VERTICES * HALF_RATIO
    vertical: np.ndarray = rows - SIDE_VERTICES * HALF_RATIO
    along: np.ndarray = horizontal * np.cos(angle_radians) + vertical * np.sin(angle_radians)
    across: np.ndarray = -horizontal * np.sin(angle_radians) + vertical * np.cos(angle_radians)
    document.layers = ((np.abs(along) < SIDE_VERTICES * DIAGONAL_BAND_HALF_LENGTH_SIDE_RATIO) &
                       (np.abs(across) < SIDE_VERTICES * BAND_TEST_HALF_WIDTH_SIDE_RATIO)).astype(np.uint8)
    assert shape_findings(document, "straight_band", "textures")


@pytest.mark.parametrize("band_count", (1, 2))
@pytest.mark.parametrize("sunken", (False, True))
def test_elongated_bands_group_parallel_regions_once(band_count: int, sunken: bool) -> None:
    document: MapDocument = make_document()
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.heights.shape) / (SIDE_VERTICES - 1)
    coverage: np.ndarray = np.zeros_like(document.heights, dtype=bool)
    for centre in ELONGATED_TEST_CENTRES_SIDE_RATIO[:band_count]:
        centreline: np.ndarray = centre + BAND_TEST_SMALL_WIGGLE_SIDE_RATIO * np.sin(columns * WARP_FREQUENCY)
        coverage |= ((np.abs(rows - centreline) < ELONGATED_TEST_HALF_WIDTH_SIDE_RATIO) &
                     (np.abs(columns - HALF_RATIO) < ELONGATED_TEST_LENGTH_SIDE_RATIO * HALF_RATIO))
    document.heights = (np.where(coverage, -HEIGHT_STEP_WORLD_UNITS, HEIGHT_STEP_WORLD_UNITS) if sunken else
                        coverage * MULTILEVEL_HEIGHT_WORLD_UNITS)
    findings: list[regularity.Finding] = [item for item in regularity.find_regular_shapes(document)["findings"]
        if item["kind"] in ("elongated_band", "parallel_bands")]
    assert len(findings) == 1
    assert "build_district" in findings[0]["hint"]
    if band_count == 1:
        assert findings[0]["kind"] == "elongated_band"
        assert findings[0]["size"]["length_width_ratio"] >= regularity.MIN_ELONGATED_LENGTH_WIDTH_RATIO
    else:
        assert findings[0]["kind"] == "parallel_bands"
        assert findings[0]["size"]["count"] == band_count
        assert len(findings[0]["members"]) == band_count


@pytest.mark.parametrize("channel", (False, True))
def test_bent_channel_and_compact_hill_are_not_elongated_bands(channel: bool) -> None:
    document: MapDocument = make_document()
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.heights.shape) / (SIDE_VERTICES - 1)
    if channel:
        centreline: np.ndarray = HALF_RATIO + CHANNEL_BEND_SIDE_RATIO * np.sin(columns * FULL_TURN_RADIANS)
        coverage: np.ndarray = ((np.abs(rows - centreline) < CHANNEL_HALF_WIDTH_SIDE_RATIO) &
            (np.abs(columns - HALF_RATIO) < ELONGATED_TEST_LENGTH_SIDE_RATIO * HALF_RATIO))
        document.heights = np.where(coverage, -HEIGHT_STEP_WORLD_UNITS, HEIGHT_STEP_WORLD_UNITS)
        contour: np.ndarray = regularity._smooth_plane(document.heights) >= HEIGHT_STEP_WORLD_UNITS * HALF_RATIO
        outline: np.ndarray = next(regularity.trace_boundaries(contour.astype(np.int32)))
        region: regularity.ElongatedRegion = regularity.measure_elongated_region(
            outline * regularity.GRID_SPACING_WORLD_UNITS, SIDE_WORLD_UNITS)
        # The channel would qualify without the bend exclusion, so this cannot pass by being too short.
        assert region.length_world_units >= SIDE_WORLD_UNITS * regularity.MIN_ELONGATED_LENGTH_SIDE_RATIO
        assert region.length_width_ratio >= regularity.MIN_ELONGATED_LENGTH_WIDTH_RATIO
        assert region.rectangle_fill_ratio < regularity.MIN_ELONGATED_RECTANGLE_FILL_RATIO
    else:
        coverage = np.hypot(rows - HALF_RATIO, columns - HALF_RATIO) < COMPACT_HILL_RADIUS_SIDE_RATIO
        document.heights = coverage * HEIGHT_STEP_WORLD_UNITS
    assert not any(item["kind"] in ("elongated_band", "parallel_bands")
                   for item in regularity.find_regular_shapes(document)["findings"])


def test_urban_zigzag_polygons_are_two_parallel_bands() -> None:
    document: MapDocument = make_document()
    scale: float = SIDE_WORLD_UNITS / URBAN_SIDE_WORLD_UNITS
    for polygon in URBAN_BANDS_WORLD:
        window: shaping.Window | None = shaping.polygon_window(
            tuple(map(tuple, np.asarray(polygon) * scale)), document.heights.shape)
        assert window is not None
        document.heights[window.rows, window.cols] += window.weight * MULTILEVEL_HEIGHT_WORLD_UNITS
    findings: list[regularity.Finding] = shape_findings(document, "parallel_bands", "heights")
    assert len(findings) == 1
    assert findings[0]["size"]["count"] == len(URBAN_BANDS_WORLD)


@pytest.mark.parametrize("angle_offset,expected", (
    (-ANGLE_THRESHOLD_OFFSET_DEGREES, True), (ANGLE_THRESHOLD_OFFSET_DEGREES, False)))
def test_parallel_axis_angle_tolerance(angle_offset: float, expected: bool) -> None:
    angle: float = np.deg2rad(regularity.PARALLEL_BAND_ANGLE_TOLERANCE_DEGREES + angle_offset)
    first: regularity.Finding = regularity.Finding(kind="elongated_band", layer="heights:50",
        location={"bounding_box_world_units": [], "axis_directions": [[1.0, 0.0]]}, size={}, hint="")
    second: regularity.Finding = {**first, "location": {"bounding_box_world_units": [],
        "axis_directions": [[float(-np.cos(angle)), float(-np.sin(angle))]]}}
    assert regularity._band_axes_are_parallel(first, second) is expected


def test_parallel_diagonal_regions_with_overlapping_boxes_stay_separate() -> None:
    document: MapDocument = make_document()
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.heights.shape) / (SIDE_VERTICES - 1) - HALF_RATIO
    along: np.ndarray = (columns + rows) / np.sqrt(regularity.XY_DIMENSIONS)
    across: np.ndarray = (rows - columns) / np.sqrt(regularity.XY_DIMENSIONS)
    coverage: np.ndarray = ((np.abs(along) < ELONGATED_TEST_LENGTH_SIDE_RATIO * HALF_RATIO) &
        (np.abs(np.abs(across) - PARALLEL_TEST_OFFSET_SIDE_RATIO) < ELONGATED_TEST_HALF_WIDTH_SIDE_RATIO))
    document.heights = coverage * MULTILEVEL_HEIGHT_WORLD_UNITS
    findings: list[regularity.Finding] = shape_findings(document, "parallel_bands", "heights")
    assert len(findings) == 1
    assert findings[0]["size"]["count"] == len(ELONGATED_TEST_CENTRES_SIDE_RATIO)


def test_straight_reach_reported_at_diagonal_heading() -> None:
    document: MapDocument = MapDocument.new("land", patches=CHANNEL_MAP_PATCHES)
    document.set_field("map.planet_name", None, "Naboo")
    document.set_sidecar(Sidecar(paths=(paths.StoredPath("V river", V_RIVER_POINTS, paths.PRESETS["River"]),)),
                         label="Record test channel")
    findings: list[regularity.Finding] = regularity.find_straight_channels(document)
    assert [finding["kind"] for finding in findings] == ["straight_channel"]
    size: dict[str, float] = findings[0]["size"]
    assert size["sinuosity_ratio"] > regularity.MIN_NATURAL_CHANNEL_SINUOSITY_RATIO
    assert size["longest_straight_reach_world_units"] > water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD
    assert findings[0]["hint"] == regularity.STRAIGHT_REACH_HINT


def test_straight_channel_flags_straight_reach_between_doglegs() -> None:
    document: MapDocument = MapDocument.new("land", patches=CHANNEL_MAP_PATCHES)
    document.set_field("map.planet_name", None, "Tatooine")
    document.set_sidecar(Sidecar(paths=(paths.StoredPath("Canyon", DOGLEG_CANYON_POINTS, DOGLEG_CANYON_RECIPE),)),
                         label="Record test canyon")
    findings: list[regularity.Finding] = regularity.find_straight_channels(document)
    assert [finding["kind"] for finding in findings] == ["straight_channel"]
    size: dict[str, float] = findings[0]["size"]
    assert size["sinuosity_ratio"] > regularity.MIN_NATURAL_CHANNEL_SINUOSITY_RATIO
    assert size["excursion_chord_ratio"] > regularity.MIN_NATURAL_CHANNEL_EXCURSION_CHORD_RATIO
    assert size["longest_straight_reach_world_units"] > water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD
    assert findings[0]["hint"] == regularity.STRAIGHT_REACH_HINT

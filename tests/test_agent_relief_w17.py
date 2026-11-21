"""W17 relief and water fixes: smooth_relief refuses to flatten most of the play area after shape_reference_relief
unless keep_heaps holds its heaps, the census relief evenness metric and its reference band, and the water bed share
the reference profile now measures. Synthetic maps only; no game install is needed."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tededit import headless, kernel, shaping
from tededit.agent import AgentContext, AgentToolError, census, reference, run_tool, tools_terrain
from tededit.document import MapDocument

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

MAP_PATCHES = "4x4"
SEED = 7
BASE_HEIGHT_WORLD = 100.0
# A polygon this share of the playable side across stays under the coverage limit with its falloff on a 4x4 map.
SMALL_POLYGON_SIDE_RATIO = 0.3
POLYGON_FALLOFF_WORLD = 160.0
# Heaps for the evenness metric: rough sinusoid bumps, well above the outcrop roughness threshold.
BUMP_AMPLITUDE_WORLD = 40.0
BUMP_WAVELENGTH_WORLD = 160.0
EVEN_REFERENCE_RATIO = 1.0
WATER_TABLE_WORLD = 0.0
BED_DEPTH_WORLD = -20.0


def _flat_context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    document.heights[:] = np.int16(round(BASE_HEIGHT_WORLD / document.height_scale))
    return AgentContext(document, None, headless.provider_for(document, None))


def _central_polygon(document: MapDocument, side_ratio: float) -> list[list[float]]:
    (min_x, min_y), (max_x, max_y) = document.playable_bounds()
    centre_x: float = (min_x + max_x) / 2
    centre_y: float = (min_y + max_y) / 2
    half_x: float = (max_x - min_x) * side_ratio / 2
    half_y: float = (max_y - min_y) * side_ratio / 2
    return [[centre_x - half_x, centre_y - half_y], [centre_x + half_x, centre_y - half_y],
            [centre_x + half_x, centre_y + half_y], [centre_x - half_x, centre_y + half_y]]


@pytest.fixture
def relief_context() -> AgentContext:
    context: AgentContext = _flat_context()
    run_tool(context, "shape_reference_relief", {"family": "temperate", "seed": SEED})
    return context


def test_shape_reference_relief_records_its_heaps(relief_context: AgentContext) -> None:
    heaps: np.ndarray | None = tools_terrain.read_generated_heaps(relief_context.document)
    assert heaps is not None and heaps.any()


def test_whole_map_smoothing_after_reference_relief_is_refused(relief_context: AgentContext) -> None:
    before: np.ndarray = relief_context.document.heights.copy()
    with pytest.raises(AgentToolError, match="keep_heaps"):
        run_tool(relief_context, "smooth_relief", {})
    np.testing.assert_array_equal(relief_context.document.heights, before)
    large: dict[str, Any] = {"polygon": _central_polygon(relief_context.document, 1.0), "falloff": POLYGON_FALLOFF_WORLD}
    with pytest.raises(AgentToolError, match="keep_heaps"):
        run_tool(relief_context, "smooth_relief", large)


def test_small_polygon_smoothing_is_allowed(relief_context: AgentContext) -> None:
    small: dict[str, Any] = {"polygon": _central_polygon(relief_context.document, SMALL_POLYGON_SIDE_RATIO),
                             "falloff": POLYGON_FALLOFF_WORLD}
    assert run_tool(relief_context, "smooth_relief", small).data["changed"]


def test_keep_heaps_holds_the_generated_heaps(relief_context: AgentContext) -> None:
    document: MapDocument = relief_context.document
    heaps: np.ndarray | None = tools_terrain.read_generated_heaps(document)
    assert heaps is not None
    before: np.ndarray = document.heights.copy()
    run_tool(relief_context, "smooth_relief", {"keep_heaps": True})
    np.testing.assert_array_equal(document.heights[heaps], before[heaps])
    assert (document.heights[~heaps] != before[~heaps]).any()


def test_keep_heaps_without_reference_relief_is_refused() -> None:
    with pytest.raises(AgentToolError, match="generated none"):
        run_tool(_flat_context(), "smooth_relief", {"keep_heaps": True})


def _bumped_document(region_name: str) -> MapDocument:
    """Heaps over the whole playable area ("even"), or only in its outer third ("outer")."""
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    playable: np.ndarray = census._build_rim_playable_mask(document)
    grid_rows: np.ndarray
    grid_cols: np.ndarray
    grid_rows, grid_cols = np.indices(playable.shape) * shaping.CELL
    radians_per_world: float = 2 * np.pi / BUMP_WAVELENGTH_WORLD
    bumps_world: np.ndarray = (BUMP_AMPLITUDE_WORLD * np.sin(grid_rows * radians_per_world)
                               * np.sin(grid_cols * radians_per_world))
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(playable)
    radius_ratio: np.ndarray = np.maximum(
        np.abs(np.indices(playable.shape)[0] - rows.mean()) / ((rows.max() - rows.min()) / 2),
        np.abs(np.indices(playable.shape)[1] - cols.mean()) / ((cols.max() - cols.min()) / 2))
    region: np.ndarray = (playable if region_name == "even"
                          else playable & (radius_ratio >= census.RELIEF_EVENNESS_OUTER_MIN_RADIUS_RATIO))
    world: np.ndarray = BASE_HEIGHT_WORLD + np.where(region, bumps_world, 0.0)
    document.heights[:] = np.round(world / document.height_scale).astype(np.int16)
    return document


def test_relief_evenness_reads_where_the_heaps_sit() -> None:
    even: float | None = census.measure_relief_evenness_ratio(_bumped_document("even"))
    outer: float | None = census.measure_relief_evenness_ratio(_bumped_document("outer"))
    assert even is not None and outer is not None
    assert census.RELIEF_EVENNESS_MIN_REFERENCE_RATIO <= even <= census.RELIEF_EVENNESS_MAX_REFERENCE_RATIO
    assert outer < census.RELIEF_EVENNESS_MIN_REFERENCE_RATIO * EVEN_REFERENCE_RATIO


@pytest.mark.parametrize(("value", "verdict"), [(0.2, "below"), (1.0, "within"), (2.0, "above")])
def test_relief_evenness_is_judged_in_the_reference_band(monkeypatch: pytest.MonkeyPatch, value: float,
                                                          verdict: str) -> None:
    reference_row: dict[str, Any] = {"map": "REFERENCE.TED"}
    monkeypatch.setattr(census, "_select_planet_reference", lambda *_: reference_row)
    monkeypatch.setattr(census, "measure_row", lambda row: {census.RELIEF_EVENNESS_METRIC: EVEN_REFERENCE_RATIO})
    metrics: dict[str, census.MetricComparison] = {census.RELIEF_EVENNESS_METRIC: dict(
        value=value, p25=None, p50=None, p75=None, verdict="descriptive", comparison_count=0)}
    departures: list[census.MetricDeparture] = []
    census._apply_tone_and_shape_rules({}, [], None, metrics, departures)
    assert metrics[census.RELIEF_EVENNESS_METRIC]["verdict"] == verdict
    assert [item["metric"] for item in departures] == ([] if verdict == "within" else [census.RELIEF_EVENNESS_METRIC])


def test_relief_evenness_needs_a_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(census, "_select_planet_reference", lambda *_: None)
    metrics: dict[str, census.MetricComparison] = {census.RELIEF_EVENNESS_METRIC: dict(
        value=0.1, p25=None, p50=None, p75=None, verdict="descriptive", comparison_count=0)}
    departures: list[census.MetricDeparture] = []
    census._apply_tone_and_shape_rules({}, [], None, metrics, departures)
    assert departures == [] and metrics[census.RELIEF_EVENNESS_METRIC]["verdict"] == "descriptive"


def test_reference_terrain_measures_its_water_beds(monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    world: np.ndarray = np.full(document.heights.shape, BASE_HEIGHT_WORLD)
    bed_columns: int = document.heights.shape[1] // 4
    world[:, :bed_columns] = BED_DEPTH_WORLD
    document.heights[:] = np.round(world / document.height_scale).astype(np.int16)
    monkeypatch.setattr(reference, "read_water_level_world", lambda _: None)
    assert reference.compute_terrain(document).water_bed_share == 0.0
    monkeypatch.setattr(reference, "read_water_level_world", lambda _: WATER_TABLE_WORLD)
    expected: float = bed_columns / document.heights.shape[1]
    assert reference.compute_terrain(document).water_bed_share == pytest.approx(expected)

"""Compare unsaved documents and synthetic census cohorts without user settings writes."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from time import perf_counter
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
from gameplay_helpers import provider_for, space_provider_for

from tededit.agent import AgentContext, TOOLS, ToolResult, run_tool
from tededit.agent import census, design_notes, guidance
from tededit.agent.census_symmetry import SymmetryResult
from tededit.document import MapDocument
from tededit.scripting import _write_plane
from tededit.templates import TemplateChoice, TemplateProvider
from test_agent_census import configured_context as configured_context
from test_agent_reference import reference_context as reference_context

COHORT_DENSITIES = (0.0, 2.0, 4.0, 6.0, 8.0)
TEST_SIDE_WORLD_UNITS = 600.0
LOWER_QUARTILE = 2.0
MEDIAN_DENSITY = 4.0
UPPER_QUARTILE = 6.0
OUTLIER_DENSITY = 10.0
MOD_MAP_COUNT = 2
BOTH_MAP_COUNT = 4
UNSAVED_HEIGHT_RAW = 1000
SKIRMISH_PLAYER_COUNT = 2
LARGER_PLAYER_COUNT = 4
LARGER_MAP_SIZE_RATIO = 2.0
FILTERED_BOTH_MAP_COUNT = 2
DEFAULT_COHORT_MAP_COUNT = 4
STOCK_COHORT_MAP_COUNT = 3
UNBOUNDED_COHORT_MAP_COUNT = 5
SPACE_OBJECT_Z_WORLD_UNITS = (-10.0, 10.0)
SPACE_Z_DEVIATION_WORLD_UNITS = 10.0
CLUSTERING_SAMPLE_COUNT = 5000
CLUSTERING_RANDOM_SEED = 42
CLUSTERING_GRID_SIDE_COUNT = 20
CLUSTERING_AREA_SQUARE_WORLD_UNITS = 1.0
CLUSTERING_CLUMP_SIDE_RATIO = 0.1
CLUSTERING_GRID_MIN_RATIO = 1.5
CLUSTERING_CLUMP_MAX_RATIO = 0.7
CLUSTERING_RANDOM_MIN_RATIO = 0.8
CLUSTERING_RANDOM_MAX_RATIO = 1.2
CLUSTERING_MAX_SECONDS = 1.0
SPLIT_FAR_DISTANCE_RATIOS = (3.0, 2.0)
SPLIT_NEAR_DISTANCE_RATIOS = (1.0, 0.5)
SPLIT_FAR_TYPE_COUNT = 3
SPLIT_FAR_CATEGORY_COUNT = 2
SPLIT_NEAR_SYMMETRY_SCORE = 0.5
GRID_CELL_CENTRE_OFFSET_RATIO = 0.5
POINT_DIMENSIONS = 2
PREVIOUS_CENSUS_CACHE_VERSION = 2
CLUSTERING_OBJECT_SPACING_WORLD_UNITS = 10.0
# a mixed-planet cohort's middle height band against the session's.
COHORT_MIDDLE_HEIGHT_SHARES: tuple[float, ...] = (0.17, 0.2, 0.25, 0.3, 0.34)
SESSION_MIDDLE_HEIGHT_SHARE = 0.847


def make_row(density: float = MEDIAN_DENSITY, **changes: object) -> census.CensusRow:
    row: census.CensusRow = dict(
        map=f"map-{density}", kind="land", planet="Urban", environments=[], skydomes=[], source="shipped",
        role="skirmish", size_world_units=[TEST_SIDE_WORLD_UNITS, TEST_SIDE_WORLD_UNITS],
        area_hectares=1.0, num_players=SKIRMISH_PLAYER_COUNT, terrain=None, gameplay_layout={"capture_point_count": 0},
        symmetry=cast(SymmetryResult, {"score": 1.0}), landform_descriptors=[], texture_palette=[],
        categories=[], field_types=[], backdrop_types=[], planet_types=[], density_per_hectare=density,
        distinct_type_count=0, object_clustering_ratio=None, object_clustering_by_category={},
        object_clustering_worst_ratio=None, space_metrics={})
    row.update(changes)
    return row


@pytest.mark.parametrize("value,verdict", [(0.0, "below"), (LOWER_QUARTILE, "within"),
    (UPPER_QUARTILE, "within"), (OUTLIER_DENSITY, "above")])
def test_linear_quartiles_and_inclusive_verdicts(value: float, verdict: str) -> None:
    result: census.CensusComparison = census.compare_rows(make_row(value),
        [make_row(density) for density in COHORT_DENSITIES], {})
    metric: census.MetricComparison = result["metrics"]["density_per_hectare"]
    assert (metric["p25"], metric["p50"], metric["p75"]) == (LOWER_QUARTILE, MEDIAN_DENSITY, UPPER_QUARTILE)
    assert metric["verdict"] == verdict
    interpolated: census.CensusComparison = census.compare_rows(make_row(), [make_row(0.0), make_row(MEDIAN_DENSITY)], {})
    assert interpolated["metrics"]["density_per_hectare"]["verdict"] == "unverified"


def test_filters_and_source_selection() -> None:
    rows: list[census.CensusRow] = [make_row(), make_row(source="mod"), make_row(kind="space"),
        make_row(role="campaign"), make_row(size_world_units=[TEST_SIDE_WORLD_UNITS * LARGER_MAP_SIZE_RATIO, 1.0]),
        make_row(num_players=LARGER_PLAYER_COUNT), make_row(planet="Snow")]
    assert census.compare_rows(make_row(), rows, {})["comparison_count"] == DEFAULT_COHORT_MAP_COUNT
    filtered: census.CensusComparison = census.compare_rows(make_row(), rows, {"num_players": SKIRMISH_PLAYER_COUNT, "planet": "uRbAn"})
    assert filtered["comparison_count"] == FILTERED_BOTH_MAP_COUNT
    assert {row["source"] for row in filtered["maps"]} == {"shipped", "mod"}
    assert census.compare_rows(make_row(), rows, {"source": "mod"})["comparison_count"] == 1
    assert census.compare_rows(make_row(), rows, {"source": "stock"})["comparison_count"] == STOCK_COHORT_MAP_COUNT
    assert census.compare_rows(make_row(), rows, {"match_size": False})["comparison_count"] == UNBOUNDED_COHORT_MAP_COUNT
    assert census.compare_rows(make_row(), rows, {"size_ratio": LARGER_MAP_SIZE_RATIO})["comparison_count"] == UNBOUNDED_COHORT_MAP_COUNT
    assert census.compare_rows(make_row(), rows, {"max_size_world_units": TEST_SIDE_WORLD_UNITS * LARGER_MAP_SIZE_RATIO})["comparison_count"] == UNBOUNDED_COHORT_MAP_COUNT
    assert census.compare_rows(make_row(), rows, {"role": "campaign"})["comparison_count"] == 1
    assert census.compare_rows(make_row(), rows, {"min_size_world_units": TEST_SIDE_WORLD_UNITS * LARGER_MAP_SIZE_RATIO,
        "max_size_world_units": TEST_SIDE_WORLD_UNITS * LARGER_MAP_SIZE_RATIO})["comparison_count"] == 1
    with pytest.raises(ValueError, match="size_ratio"):
        census.compare_rows(make_row(), rows, {"size_ratio": 0.0})
    with pytest.raises(ValueError, match="source"):
        census.compare_rows(make_row(), rows, {"source": "unknown"})


def test_empty_and_collapsed_cohorts_and_hint_ordering() -> None:
    empty: census.CensusComparison = census.compare_rows(make_row(), [], {})
    assert empty["comparison_count"] == 0 and empty["far_outside_iqr"] == empty["near_outside_iqr"] == []
    assert empty["metrics"]["density_per_hectare"]["verdict"] == "unverified"
    result: census.CensusComparison = census.compare_rows(make_row(OUTLIER_DENSITY, distinct_type_count=1),
        [make_row(1.0) for _ in range(census.MIN_COMPARISON_MAPS)], {})
    assert [item["metric"] for item in result["far_outside_iqr"]] == ["density_per_hectare"]
    assert [item["metric"] for item in result["near_outside_iqr"]] == ["distinct_type_count"]
    assert "fewer but more varied" in result["far_outside_iqr"][0]["hint"]
    assert "fewer categories and types" in result["near_outside_iqr"][0]["hint"]


def test_land_metric_table_threshold_and_bands() -> None:
    row: census.CensusRow = make_row(terrain={
        "texture_transition_share": 0.2, "neighbour_rms_delta_world_units": 8.0,
        "mean_slope_degrees": 12.0, "standard_deviation_world_units": 50.0, "rim_rise_world_units": 0.0,
        "slope_bands": [{"name": "cliff", "area_share": 0.05}],
        "height_bands": [{"name": "low", "area_share": 0.3}]},
        texture_palette=[{"share": 0.5}, {"share": 0.3}, {"share": 0.195},
                         {"share": census.TEXTURE_SLOT_MIN_SHARE_RATIO}])
    measured: dict[str, float] = census.measure_row(row)
    assert measured["texture_slots_above_min_share"] == census.TOP_TEXTURE_SLOT_COUNT
    assert measured["top_texture_share"] == 0.5
    assert measured["top_three_texture_share"] == pytest.approx(0.995)
    assert measured["slope_band_cliff_share"] == 0.05
    assert measured["height_band_low_share"] == 0.3
    assert measured["neighbour_rms_delta_world_units"] == 8.0


def test_unsaved_document_reuses_census_analysis(configured_context: AgentContext) -> None:
    context: AgentContext = configured_context
    document: MapDocument = context.document
    _write_plane(document, "heights", [[UNSAVED_HEIGHT_RAW]], slice(0, 1), slice(0, 1))
    before: bytes = document.preview_bytes
    row: census.CensusRow = census.describe_document(document, context.provider)
    result: ToolResult = run_tool(context, "compare_to_census", {})
    measurements: dict[str, float] = census.measure_row(row)
    assert {name: item["value"] for name, item in result.data["metrics"].items()} == measurements
    assert measurements["neighbour_rms_delta_world_units"] > 0
    assert "neighbour_rms_delta_world_units (above)" in result.summary
    assert "Soften abrupt neighbouring height changes" in result.summary
    assert document.preview_bytes == before
    assert result.data["source"] == "both" and result.data["comparison_count"] == BOTH_MAP_COUNT
    assert run_tool(context, "compare_to_census", {"source": "mod"}).data["comparison_count"] == MOD_MAP_COUNT
    stock_context: AgentContext = replace(context, game=replace(context.game,
        data=type(context.game.data)(context.game.data.root, cache_root=context.game.data.cache_root)))
    assert run_tool(stock_context, "compare_to_census", {}).data["source"] == "stock"
    assert not TOOLS["compare_to_census"].mutates and TOOLS["compare_to_census"].compute is not None


def test_space_metrics_keep_empty_z_unmeasured(configured_context: AgentContext) -> None:
    context: AgentContext = configured_context
    document: MapDocument = MapDocument.new("space", extent="1000x1000", persist_cache=False)
    row: census.CensusRow = census.describe_document(document, context.provider)
    assert row["terrain"] is None and row["space_metrics"]["field_count"] == 0
    measured: census.CensusRow = deepcopy(row)
    measured["space_metrics"]["z_standard_deviation_world_units"] = MEDIAN_DENSITY
    result: census.CensusComparison = census.compare_rows(measured, [row], {"match_size": False})
    assert result["metrics"]["z_standard_deviation_world_units"]["comparison_count"] == 0


def test_space_field_counts_and_pooled_z(configured_context: AgentContext) -> None:
    document: MapDocument = MapDocument.new("space", extent="1000x1000", persist_cache=False)
    provider: TemplateProvider = space_provider_for(document)
    names: tuple[str, ...] = ("ASTEROID FIELD SMALL", "NEBULA SMALL")
    for name, height in zip(names, SPACE_OBJECT_Z_WORLD_UNITS, strict=True):
        document.place_object(provider, TemplateChoice(name, "xml"), 0.0, 0.0, z=height)
    row: census.CensusRow = census.describe_document(document, provider)
    measured: dict[str, float] = census.measure_row(row)
    assert measured["field_count"] == len(names)
    assert measured["field_type_count"] == measured["distinct_type_count"] == len(names)
    assert measured["field_density_per_hectare"] == pytest.approx(len(names) / row["area_hectares"])
    assert measured["z_mean_world_units"] == 0.0
    assert measured["z_standard_deviation_world_units"] == SPACE_Z_DEVIATION_WORLD_UNITS
    assert measured["z_range_world_units"] == max(SPACE_OBJECT_Z_WORLD_UNITS) - min(SPACE_OBJECT_Z_WORLD_UNITS)


def test_space_guidance_requires_measured_g4() -> None:
    # The land prompt's per-layer census rules are checked in test_agent_guidance.
    text: str = guidance.get_prompt("make_space_map", {"description": "Map"}).messages[0].content.text
    step: str = " ".join(text.split("8. ")[1].split("9. ")[0].split())
    assert "compare_to_census" in step and "every" in step and "interquartile range" in step
    assert "requested design needs it" in step and "before claiming G4" in step
    assert f"fix every far departure (more than {census.FAR_OUTSIDE_IQR_RATIO} interquartile" in step
    assert "normal variation (shipped maps have several) and need no chasing" in step
    assert "0.63 to 0.90" in design_notes.LAND_NOTES
    assert "14.5 / 13" in design_notes.LAND_NOTES
    assert "0.40 / 0.54" in design_notes.LAND_NOTES


def test_far_near_boundary_and_ordering() -> None:
    current: census.CensusRow = make_row(
        density=UPPER_QUARTILE + (UPPER_QUARTILE - LOWER_QUARTILE) * census.FAR_OUTSIDE_IQR_RATIO,
        distinct_type_count=SPLIT_FAR_TYPE_COUNT, categories=[{}] * SPLIT_FAR_CATEGORY_COUNT,
        symmetry=cast(SymmetryResult, {"score": SPLIT_NEAR_SYMMETRY_SCORE}))
    comparison: census.CensusComparison = census.compare_rows(current,
        [make_row(density) for density in COHORT_DENSITIES], {})
    assert [item["metric"] for item in comparison["far_outside_iqr"]] == ["distinct_type_count", "category_count"]
    assert [item["distance_outside_iqr_ratio"] for item in comparison["far_outside_iqr"]] == list(SPLIT_FAR_DISTANCE_RATIOS)
    assert [item["metric"] for item in comparison["near_outside_iqr"]] == ["density_per_hectare", "symmetry_score"]
    assert [item["distance_outside_iqr_ratio"] for item in comparison["near_outside_iqr"]] == list(SPLIT_NEAR_DISTANCE_RATIOS)


def test_clustering_grid_clumps_random_and_cost() -> None:
    coordinates: np.ndarray = (np.arange(CLUSTERING_GRID_SIDE_COUNT) + GRID_CELL_CENTRE_OFFSET_RATIO) / CLUSTERING_GRID_SIDE_COUNT
    grid: np.ndarray = np.stack(np.meshgrid(coordinates, coordinates), axis=-1).reshape(-1, POINT_DIMENSIONS)
    assert census.reference.compute_clustering_ratio(grid, CLUSTERING_AREA_SQUARE_WORLD_UNITS) > CLUSTERING_GRID_MIN_RATIO
    random: np.random.Generator = np.random.default_rng(CLUSTERING_RANDOM_SEED)
    points: np.ndarray = random.random((CLUSTERING_SAMPLE_COUNT, POINT_DIMENSIONS))
    started_seconds: float = perf_counter()
    ratio: float | None = census.reference.compute_clustering_ratio(points, CLUSTERING_AREA_SQUARE_WORLD_UNITS)
    elapsed_seconds: float = perf_counter() - started_seconds
    assert ratio is not None and CLUSTERING_RANDOM_MIN_RATIO < ratio < CLUSTERING_RANDOM_MAX_RATIO
    assert elapsed_seconds < CLUSTERING_MAX_SECONDS
    assert census.reference.compute_clustering_ratio(points * CLUSTERING_CLUMP_SIDE_RATIO,
        CLUSTERING_AREA_SQUARE_WORLD_UNITS) < CLUSTERING_CLUMP_MAX_RATIO


def test_clustering_minimum_count() -> None:
    count: int
    for count in range(census.reference.MIN_CLUSTERING_OBJECTS):
        assert census.reference.compute_clustering_ratio(np.zeros((count, POINT_DIMENSIONS)), CLUSTERING_AREA_SQUARE_WORLD_UNITS) is None
    points: np.ndarray = np.zeros((census.reference.MIN_CLUSTERING_OBJECTS, POINT_DIMENSIONS))
    assert census.reference.compute_clustering_ratio(points, CLUSTERING_AREA_SQUARE_WORLD_UNITS) == 0.0


@pytest.mark.parametrize("kind", ("land", "space"))
def test_clustering_comparison_and_missing_samples(kind: str) -> None:
    current: census.CensusRow = make_row(kind=kind, object_clustering_ratio=1.0)
    rows: list[census.CensusRow] = [make_row(kind=kind, object_clustering_ratio=0.0), make_row(kind=kind)]
    comparison: census.CensusComparison = census.compare_rows(current, rows, {})
    assert comparison["metrics"]["object_clustering_ratio"]["comparison_count"] == 1
    assert comparison["metrics"]["object_clustering_ratio"]["verdict"] == "unverified"
    assert comparison["near_outside_iqr"] == []
    assert "object_clustering_ratio" not in census.measure_row(make_row(kind=kind))


def test_census_version_recomputes_rows(configured_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    current_version: int = census.CACHE_VERSION
    assert current_version > PREVIOUS_CENSUS_CACHE_VERSION
    monkeypatch.setattr(census, "CACHE_VERSION", current_version - 1)
    previous: census.CensusBuild = census.build_census(configured_context.game, "stock")
    describe: Mock = Mock(wraps=census.describe_map)
    monkeypatch.setattr(census, "describe_map", describe)
    monkeypatch.setattr(census, "CACHE_VERSION", current_version)
    refreshed: census.CensusBuild = census.build_census(configured_context.game, "stock")
    assert describe.call_count == len(previous.rows)
    assert all("object_clustering_ratio" in row for row in refreshed.rows)
    assert census.build_census(configured_context.game, "stock").rows == refreshed.rows
    assert describe.call_count == len(previous.rows)


def test_summary_lists_only_far_departures(configured_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    current: census.CensusRow = make_row(density=OUTLIER_DENSITY, distinct_type_count=SPLIT_FAR_TYPE_COUNT)
    monkeypatch.setattr(census, "describe_document", Mock(return_value=current))
    monkeypatch.setattr(census, "build_census", Mock(return_value=census.CensusBuild(
        [make_row(density) for density in COHORT_DENSITIES])))
    result: ToolResult = run_tool(configured_context, "compare_to_census", {})
    assert "1 far departures to fix" in result.summary
    assert "1 near departures are normal variation" in result.summary
    assert "distinct_type_count (above)" in result.summary
    assert "Use more varied object categories and types" not in result.summary
    assert "Concentrate dressing on fewer categories and types" in result.summary
    assert "density_per_hectare (above)" not in result.summary
    monkeypatch.setattr(census, "build_census", Mock(return_value=census.CensusBuild([])))
    assert "No comparison maps matched; broaden filters" in run_tool(
        configured_context, "compare_to_census", {}).summary


def test_document_clustering_excludes_markers(configured_context: AgentContext) -> None:
    document: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
    provider: TemplateProvider = provider_for(document)
    document.place_object(provider, TemplateChoice("Prop_Rock", "xml"), 0.0, 0.0)
    document.place_object(provider, TemplateChoice("Team_00_Base_Position_Marker", "xml"), 0.0, 0.0)
    assert census.describe_document(document, provider)["object_clustering_ratio"] is None
    document.place_object(provider, TemplateChoice("Prop_Rock", "xml"), CLUSTERING_OBJECT_SPACING_WORLD_UNITS, 0.0)
    width_world_units: float = document.placement_bounds()[1] - document.placement_bounds()[0]
    height_world_units: float = document.placement_bounds()[3] - document.placement_bounds()[2]
    points: np.ndarray = np.array([[0.0, 0.0], [CLUSTERING_OBJECT_SPACING_WORLD_UNITS, 0.0]])
    expected: float | None = census.reference.compute_clustering_ratio(points, width_world_units * height_world_units)
    assert census.describe_document(document, provider)["object_clustering_ratio"] == pytest.approx(expected)



def test_height_bands_only_describe_the_map() -> None:
    """the middle height band read 84.7% against a mixed-planet IQR of 17-34% (Tatooine itself 75.7%), a
    far departure set by the floor datum rather than the relief."""
    def make_banded_row(middle_share: float) -> census.CensusRow:
        return make_row(terrain={
            "texture_transition_share": 0.2, "neighbour_rms_delta_world_units": 8.0, "mean_slope_degrees": 12.0,
            "standard_deviation_world_units": 50.0, "rim_rise_world_units": 0.0, "slope_bands": [],
            "height_bands": [{"name": "middle", "area_share": middle_share}]})

    result: census.CensusComparison = census.compare_rows(
        make_banded_row(SESSION_MIDDLE_HEIGHT_SHARE),
        [make_banded_row(share) for share in COHORT_MIDDLE_HEIGHT_SHARES], {})
    assert result["metrics"]["height_band_middle_share"]["verdict"] == "descriptive"
    departures: list[census.MetricDeparture] = result["far_outside_iqr"] + result["near_outside_iqr"]
    assert all(not item["metric"].startswith(census.HEIGHT_BAND_METRIC_PREFIX) for item in departures)

"""Verify rim profiles, cliff-paint advice and layout-copy gates without user state."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from tededit.agent import AgentContext, ToolResult, census, run_tool, tools_terrain
from tededit.document import MapDocument
from tededit.templates import TemplateProvider
from tededit.agent import reference
from test_agent_compare_census import make_row
from test_agent_registry import land_context as land_context

RUGGED_SAMPLE_RATIO = 1.0
HALF_DISTANCE_RATIO = 0.5
NON_ROCK_STEEP_SAMPLE_COUNT = 3
SIZE_SCALE_RATIO = 2.0
CENTRE_TEST_VERTEX = 4
TEST_SPIKE_RAW_UNITS = 2000
SIDE_VERTICES = 101
BORDER_VERTICES = 10
HEIGHT_SCALE_WORLD_UNITS = 0.5
RIM_RISE_WORLD_UNITS = 120.0
STEEP_TEST_SLOPE_DEGREES = 50.0
TEXTURE_TEST_VERTICES = 20
LOW_PROFILE_SHARE_RATIO = 0.1
HIGH_PROFILE_SHARE_RATIO = 0.4
HIGH_RELIEF_RATIO = 1.5
LOW_RELIEF_RATIO = 0.5
TEST_POLYGON_WORLD_UNITS = [[20., 20.], [180., 20.], [180., 180.], [20., 180.]]
TEST_RAISED_WORLD_UNITS = 100.0
TEST_FALLOFF_WORLD_UNITS = 20.0
LAYOUT_POINTS: list[census.LayoutPoint] = [
    dict(family="marker", type="start", position_ratio=[0.1, 0.1]),
    dict(family="structure", type="bunker", position_ratio=[0.3, 0.4]),
    dict(family="field", type="asteroids", position_ratio=[0.6, 0.6]),
    dict(family="planet", type="bothawui", position_ratio=[0.9, 0.9]),
]


def rim_document() -> MapDocument:
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    interior: np.ndarray = ((grid_y >= BORDER_VERTICES) & (grid_x >= BORDER_VERTICES)
        & (grid_y < SIDE_VERTICES - BORDER_VERTICES) & (grid_x < SIDE_VERTICES - BORDER_VERTICES))
    heights: np.ndarray = np.where(interior, 0, RIM_RISE_WORLD_UNITS / HEIGHT_SCALE_WORLD_UNITS)
    max_world_units: float = (SIDE_VERTICES - 1) * census.shaping.CELL
    inset_world_units: float = BORDER_VERTICES * census.shaping.CELL
    return cast(MapDocument, SimpleNamespace(heights=heights, height_scale=HEIGHT_SCALE_WORLD_UNITS,
        playable_bounds=lambda: ((inset_world_units, inset_world_units),
            (max_world_units - inset_world_units, max_world_units - inset_world_units))))


def test_rim_profile_uniform_tray_has_zero_width_variation(monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = rim_document()
    monkeypatch.setattr(census.slope_rule, "slope_plane", lambda heights: np.zeros_like(heights))
    measured: dict[str, float] = census.measure_rim_profile(document)
    interior_side_vertices: int = SIDE_VERTICES - BORDER_VERTICES - BORDER_VERTICES
    assert measured["rim_area_share"] == pytest.approx(1 - (interior_side_vertices / SIDE_VERTICES) ** 2)
    assert measured["rim_width_variation_ratio"] == 0
    assert measured["rim_mean_width_world_units"] > 0
    assert measured["rim_very_steep_share"] == 0
    assert measured["rim_neighbour_rms_delta_world_units"] == 0


def test_rim_profile_spurs_change_width_and_relief(monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = rim_document()
    document.heights[:BORDER_VERTICES, SIDE_VERTICES // 2:] = 0
    monkeypatch.setattr(census.slope_rule, "slope_plane",
        lambda heights: np.full_like(heights, census.RIM_VERY_STEEP_SLOPE_DEGREES + 1))
    measured: dict[str, float] = census.measure_rim_profile(document)
    assert measured["rim_width_variation_ratio"] > 0
    assert measured["rim_neighbour_rms_delta_world_units"] > 0
    assert measured["rim_very_steep_share"] == 1


@pytest.mark.parametrize("name,value,expected", [
    ("rim_area_share", HIGH_PROFILE_SHARE_RATIO, True),
    ("rim_area_share", LOW_PROFILE_SHARE_RATIO, False),
    ("rim_width_variation_ratio", 0.0, True),
    ("rim_width_variation_ratio", HIGH_PROFILE_SHARE_RATIO, False),
    ("rim_relief_ratio", LOW_RELIEF_RATIO, True),
    # A rim far more rugged than the play area is the tray rim, so rim relief has an upper bound.
    ("rim_relief_ratio", HIGH_RELIEF_RATIO, True),
    ("rim_very_steep_share", HIGH_PROFILE_SHARE_RATIO, True),
    ("steep_non_rock_share", HIGH_PROFILE_SHARE_RATIO, True),
])
def test_profile_thresholds(name: str, value: float, expected: bool) -> None:
    samples: list[float] = ([RUGGED_SAMPLE_RATIO] if name == "rim_relief_ratio" else [LOW_PROFILE_SHARE_RATIO]) * census.MIN_COMPARISON_MAPS
    comparison: census.MetricComparison = dict(value=value, p25=None, p50=None, p75=None,
        verdict=None, comparison_count=len(samples))
    departures: list[census.MetricDeparture] = census._update_profile_comparison(name, value, samples, comparison)
    assert bool(departures) is expected
    if departures:
        assert departures[0]["distance_outside_iqr_ratio"] > census.FAR_OUTSIDE_IQR_RATIO
        expected_hint: str = "spurs"
        if name == "steep_non_rock_share":
            expected_hint = "auto_paint"
        elif name == "rim_relief_ratio" and value > RUGGED_SAMPLE_RATIO:
            expected_hint = "add interior hills"
        assert expected_hint in departures[0]["hint"]


def test_rim_cohort_ignores_planet_and_neighbour_relief() -> None:
    terrain: dict[str, Any] = dict(rim_area_share=LOW_PROFILE_SHARE_RATIO,
        rim_width_variation_ratio=HIGH_RELIEF_RATIO, rim_mean_width_world_units=TEST_RAISED_WORLD_UNITS,
        rim_relief_ratio=LOW_RELIEF_RATIO)
    local: census.CensusRow = make_row(map="local", planet="Endor", terrain=terrain)
    other: census.CensusRow = make_row(map="other", planet="Mandalore", terrain=deepcopy(terrain))
    current: census.CensusRow = deepcopy(local)
    expected: list[float] = [LOW_PROFILE_SHARE_RATIO, LOW_PROFILE_SHARE_RATIO]
    assert census._profile_samples(current, [local, other], "rim_area_share") == expected
    current["terrain"]["rim_relief_ratio"] = HIGH_RELIEF_RATIO
    assert census._profile_samples(current, [local, other], "rim_area_share") == expected


def test_cliff_texture_names_slope_cutoff_and_local_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    slopes: np.ndarray = np.array([[census.CLIFF_SLOPE_DEGREES, STEEP_TEST_SLOPE_DEGREES,
        STEEP_TEST_SLOPE_DEGREES, STEEP_TEST_SLOPE_DEGREES]])
    document: MapDocument = cast(MapDocument, SimpleNamespace(heights=np.zeros_like(slopes),
        layers=np.array([[0, 1, 2, 0]]), layer_names=("grass", "W_EndrRock00.tga", "W_TEMPERATE_CLIFF01")))
    monkeypatch.setattr(census.slope_rule, "slope_plane", lambda heights: slopes)
    assert census.measure_steep_non_rock_share(document) == pytest.approx(1 / NON_ROCK_STEEP_SAMPLE_COUNT)
    mask: np.ndarray = np.array([[False, False, False, True]])
    assert census.measure_steep_non_rock_share(document, mask) == 1
    assert census.measure_steep_non_rock_share(document, ~mask) == 0
    assert census.measure_steep_non_rock_share(document, np.zeros_like(mask)) == 0


def test_cliff_warning_threshold_and_remediation(monkeypatch: pytest.MonkeyPatch) -> None:
    layers: np.ndarray = np.zeros((1, TEXTURE_TEST_VERTICES), dtype=np.uint8)
    document: MapDocument = cast(MapDocument, SimpleNamespace(heights=np.zeros_like(layers), layers=layers,
        layer_names=("grass", "rock")))
    mask: np.ndarray = np.ones_like(layers, dtype=bool)
    monkeypatch.setattr(census.slope_rule, "slope_plane",
        lambda heights: np.full_like(heights, STEEP_TEST_SLOPE_DEGREES))
    layers[0, -1] = 1
    assert census.measure_steep_non_rock_share(document) == census.MAX_EDIT_STEEP_NON_ROCK_SHARE_RATIO
    assert tools_terrain._cliff_texture_warnings(document, mask) == []
    layers[0, -1] = 0
    assert tools_terrain._cliff_texture_warnings(document, mask) == []
    # A painted rock vertex outside the edit makes advice inside the edit actionable.
    layers[0, -1] = 1
    mask[0, -1] = False
    warning: str = tools_terrain._cliff_texture_warnings(document, mask)[0]
    assert "auto_paint a cliff texture" in warning and "rock props at the foot" in warning


@pytest.mark.parametrize("tool", ["plateau", "shape_landform", "carve_path", "erode"])
def test_terrain_results_check_only_edited_area(land_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
                                               tool: str) -> None:
    document: MapDocument = land_context.document
    document.heights[CENTRE_TEST_VERTEX, CENTRE_TEST_VERTEX] = TEST_SPIKE_RAW_UNITS
    seen_masks: list[np.ndarray] = []

    def warn_edited_area(edited_document: MapDocument, mask: np.ndarray) -> list[str]:
        assert edited_document is document
        seen_masks.append(mask.copy())
        return [census.CLIFF_TEXTURE_HINT]

    monkeypatch.setattr(tools_terrain, "_cliff_texture_warnings", warn_edited_area)
    arguments: dict[str, Any] = {"polygon": TEST_POLYGON_WORLD_UNITS, "height": TEST_RAISED_WORLD_UNITS,
        "falloff": TEST_FALLOFF_WORLD_UNITS}
    if tool == "shape_landform":
        arguments = dict(polygon=TEST_POLYGON_WORLD_UNITS, kind="mesa", amplitude=TEST_RAISED_WORLD_UNITS,
            feature_scale=TEST_RAISED_WORLD_UNITS, edge_roughness=0.0, seed=0)
    elif tool == "carve_path":
        arguments = dict(points=[[20., 80.], [180., 80.]], recipe="River", texture_slot=0, width=40., meander=0.0)
    elif tool == "erode":
        arguments = dict(polygon=TEST_POLYGON_WORLD_UNITS, preset="thermal", iterations=1)
    result: ToolResult = run_tool(land_context, tool, arguments)
    assert census.CLIFF_TEXTURE_HINT in result.data["warnings"]
    assert len(seen_masks) == 1 and seen_masks[0].any() and not seen_masks[0].all()


def test_layout_similarity_matches_types_and_all_families() -> None:
    first: census.CensusRow = make_row(layout_points=deepcopy(LAYOUT_POINTS))
    second: census.CensusRow = deepcopy(first)
    assert census.measure_layout_similarity(first, second) == 1
    for point in second["layout_points"]:
        point["position_ratio"][0] += census.LAYOUT_MATCH_DISTANCE_RATIO * HALF_DISTANCE_RATIO
    assert census.measure_layout_similarity(first, second) == pytest.approx(0.5)
    second["layout_points"][-1]["type"] = "another-planet"
    assert census.measure_layout_similarity(first, second) < 0.5
    assert census.measure_layout_similarity(make_row(), make_row()) == 0


def test_layout_copy_names_reference_and_shipped_maps_do_not_flag_each_other() -> None:
    first: census.CensusRow = make_row(map="Bothawui", kind="space", layout_points=deepcopy(LAYOUT_POINTS))
    second: census.CensusRow = deepcopy(first)
    second["map"] = "Other shipped"
    for point in second["layout_points"]:
        point["position_ratio"][0] += census.LAYOUT_MATCH_DISTANCE_RATIO
    current: census.CensusRow = deepcopy(first)
    current.update(map="new map", source="document")
    peers: list[census.CensusRow] = [first, second]
    for index in range(census.MIN_COMPARISON_MAPS - 1):
        peer: census.CensusRow = deepcopy(second)
        peer["map"] = f"Other shipped {index}"
        for point in peer["layout_points"]:
            point["position_ratio"][0] += (index + 1) * census.LAYOUT_MATCH_DISTANCE_RATIO
        peers.append(peer)
    result: census.CensusComparison = census.compare_rows(current, peers, {})
    copies: list[census.MetricDeparture] = [item for item in result["far_outside_iqr"] if item["metric"] == "layout_similarity"]
    assert len(copies) == 1 and "Bothawui" in copies[0]["hint"]
    for row in peers:
        assert not any(item["metric"] == "layout_similarity" for item in census.compare_rows(row, peers, {})["far_outside_iqr"])


def test_layout_count_mismatch_reduces_duplicate_match_score() -> None:
    first: census.CensusRow = make_row(layout_points=deepcopy(LAYOUT_POINTS))
    second: census.CensusRow = deepcopy(first)
    second["layout_points"].extend(deepcopy(LAYOUT_POINTS))
    assert census.measure_layout_similarity(first, second) < 1


def test_layout_positions_normalise_size_and_include_buildable_and_space_z() -> None:
    points: list[SimpleNamespace] = [SimpleNamespace(type_crc=1, position=(50.0, 100.0, -20.0)),
        SimpleNamespace(type_crc=2, position=(100.0, 50.0, -40.0))]
    document: MapDocument = cast(MapDocument, SimpleNamespace(kind="space", objects=points,
        placement_bounds=lambda: (0.0, 200.0, 0.0, 200.0)))
    names: dict[int, str] = {1: "mineral_pad", 2: "planet"}
    provider: TemplateProvider = cast(TemplateProvider, SimpleNamespace(
        type_name=lambda placed: names[placed.type_crc], category=lambda choice: "SpaceBuildable"))
    profile: reference.ReferenceProfile = cast(reference.ReferenceProfile,
        SimpleNamespace(field_types=(), planet_types=("planet",)))
    measured: list[census.LayoutPoint] = census.measure_layout_points(document, provider, profile)
    assert measured[0]["family"] == "structure"
    assert measured[0]["position_ratio"] == [0.25, 0.5, -0.1]
    assert measured[1]["family"] == "planet"
    for placed in points:
        placed.position = tuple(coordinate * SIZE_SCALE_RATIO for coordinate in placed.position)
    document.placement_bounds = lambda: (0.0, 400.0, 0.0, 400.0)
    assert census.measure_layout_points(document, provider, profile) == measured



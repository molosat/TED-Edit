"""District composition (review item 10): spine street, landmark block, block-size gradient, palette
rotation and the centred/edge warnings, over pure layouts and isolated synthetic land maps."""

from __future__ import annotations

import functools
import itertools
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from editing_helpers import make_editable_map, retype_provider

from tededit import masking
from tededit.agent.authoring import district
from tededit.agent import AgentContext, ToolResult, run_tool
from tededit.agent.tools_district import MAX_CENTRED_DISTRICT_OFFSET_SIDE_RATIO, choose_spine_axis_from_map_edges
from tededit.document import MapDocument

AREA: district.Polygon = ((100.0, 100.0), (2500.0, 100.0), (2500.0, 1700.0), (100.0, 1700.0))
FACADES: tuple[district.ObjectType, ...] = (
    district.ObjectType("FACADE_A", (132.0, 48.0, -66.0, -24.0)),
    district.ObjectType("FACADE_C", (120.0, 44.0, -60.0, -22.0)),
    district.ObjectType("FACADE_E", (140.0, 50.0, -70.0, -25.0)),
)
INTERIORS: tuple[district.ObjectType, ...] = (
    district.ObjectType("INTERIOR_B", (60.0, 60.0, -30.0, -30.0)),
    district.ObjectType("INTERIOR_D", (64.0, 64.0, -32.0, -32.0)),
    district.ObjectType("INTERIOR_TOWER", (90.0, 90.0, -45.0, -45.0)),
)
STATUES: tuple[district.ObjectType, ...] = (
    district.ObjectType("STATUE_LARGE", (30.0, 30.0, -15.0, -15.0)),
    district.ObjectType("STATUE_SMALL", (16.0, 16.0, -8.0, -8.0)),
)
SETTINGS: district.Settings = district.Settings(block_size=(300.0, 800.0), seed=11)
SEEDS: range = range(6)
# The spine crosses the whole district, so its length is the district's extent along that axis.
MIN_SPINE_SPAN_RATIO = 0.99
NEAR_SPINE_REACH_RATIO = 1.0 / 3.0
FAR_SPINE_REACH_RATIO = 2.0 / 3.0
MAP_SIDE_VERTICES = 129
BUILDING_FOOTPRINT: district.Footprint = (32.0, 24.0, -16.0, -12.0)
CENTRED_AREA: list[list[float]] = [[900.0, 900.0], [1660.0, 900.0], [1660.0, 1660.0], [900.0, 1660.0]]
EDGE_AREA: list[list[float]] = [[20.0, 20.0], [1300.0, 20.0], [1300.0, 900.0], [700.0, 900.0], [700.0, 1500.0], [20.0, 1500.0]]
ROAD_SLOT = 2
PAVEMENT_SLOT = 1


# Layouts are pure and several tests read the same seeds; generate each once.
@functools.cache
def _generate(seed: int, **changes: object) -> district.Layout:
    return district.generate(AREA, FACADES + INTERIORS, replace(SETTINGS, seed=seed, **changes), landmark_types=STATUES)


def _spine(layout: district.Layout) -> district.Polygon:
    assert layout.spine_index is not None
    return layout.streets[layout.spine_index]


def test_spine_is_a_long_axis_aligned_street_across_the_district() -> None:
    for seed in SEEDS:
        spine: district.Polygon = _spine(_generate(seed))
        assert all(district.is_axis_aligned(start, end) for start, end in itertools.pairwise(spine))
        # The district is wider than tall, so the default spine runs along x from edge to edge.
        span_world: float = abs(spine[-1][0] - spine[0][0])
        assert span_world >= (AREA[1][0] - AREA[0][0]) * MIN_SPINE_SPAN_RATIO


def test_spine_axis_follows_the_requested_axis() -> None:
    spine: district.Polygon = _spine(_generate(0, spine_axis=district.AXIS_Y))
    assert spine[0][0] == pytest.approx(spine[-1][0])
    assert abs(spine[-1][1] - spine[0][1]) >= (AREA[2][1] - AREA[1][1]) * MIN_SPINE_SPAN_RATIO


def test_blocks_grow_with_distance_from_the_spine() -> None:
    near_areas: list[float] = []
    far_areas: list[float] = []
    for seed in SEEDS:
        layout: district.Layout = _generate(seed)
        spine: district.Polygon = _spine(layout)
        reach_world: float = max(district.distance(point, spine[0], spine[-1]) for point in AREA)
        for block in layout.blocks:
            ratio: float = district.distance(tuple(np.mean(block.polygon, axis=0)), spine[0], spine[-1]) / reach_world
            if ratio < NEAR_SPINE_REACH_RATIO:
                near_areas.append(district.area(block.polygon))
            elif ratio > FAR_SPINE_REACH_RATIO:
                far_areas.append(district.area(block.polygon))
    assert near_areas and far_areas
    assert np.mean(near_areas) < np.mean(far_areas)


def test_landmark_block_is_an_open_plaza_beside_the_spine() -> None:
    for seed in SEEDS:
        layout: district.Layout = _generate(seed)
        assert layout.landmark_block_index is not None
        block: district.Block = layout.blocks[layout.landmark_block_index]
        assert block.use == district.LANDMARK_BLOCK_USE
        spine: district.Polygon = _spine(layout)
        assert any(district.distance(point, spine[0], spine[-1]) <= district.ADJACENT_BLOCK_GAP_WORLD for point in block.polygon)
        inside: list[district.Placement] = [
            placed for placed in layout.placements if district.contains_point(block.polygon, placed.position)
        ]
        assert inside and {placed.role for placed in inside} == {district.LANDMARK_BLOCK_USE}
        assert Counter(placed.type_name for placed in inside)["STATUE_LARGE"] >= 1


def test_touching_buildings_blocks_never_share_a_palette() -> None:
    for seed in SEEDS:
        layout: district.Layout = _generate(seed)
        palettes: dict[int, district.FacadePalette] = dict(layout.block_palettes)
        assert len(set(palettes.values())) > 1
        for first, second in itertools.combinations(palettes, 2):
            if district._are_blocks_adjacent(layout.blocks[first].polygon, layout.blocks[second].polygon):
                assert palettes[first] != palettes[second]


def test_frontage_follows_the_block_palette_facade() -> None:
    layout: district.Layout = _generate(2)
    for index, palette in layout.block_palettes:
        block: district.Block = layout.blocks[index]
        facades: Counter[str] = Counter(
            placed.type_name for placed in layout.placements
            if placed.role == "buildings" and placed.type_name.startswith("FACADE")
            and district.contains_point(block.polygon, placed.position)
        )
        if sum(facades.values()) >= len(FACADES):
            assert facades.most_common(1)[0][0] == palette.facade.name


def test_composition_can_be_switched_off() -> None:
    layout: district.Layout = _generate(0, spine=False, landmark_block=False)
    assert layout.spine_index is None
    assert layout.landmark_block_index is None
    assert all(block.use != district.LANDMARK_BLOCK_USE for block in layout.blocks)


@pytest.fixture
def map_context(tmp_path: Path) -> AgentContext:
    document: MapDocument = make_editable_map(tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16))
    document.obstacle_footprint = lambda type_crc: BUILDING_FOOTPRINT
    return AgentContext(document, None, retype_provider(document))


def _build(context: AgentContext, area: list[list[float]], **extra: object) -> ToolResult:
    return run_tool(context, "build_district", {
        "area": area, "building_types": [{"type": "PROP_C"}], "block_size_range": [150.0, 300.0],
        "landmark_types": [], "seed": 5, **extra,
    })


def test_centred_district_warns_and_edge_district_does_not(map_context: AgentContext) -> None:
    centred: list[str] = _build(map_context, CENTRED_AREA).data["warnings"]
    assert any("from the map centre" in warning for warning in centred)
    assert any("touches no map edge" in warning for warning in centred)
    assert map_context.document.undo()
    edge: list[str] = _build(map_context, EDGE_AREA).data["warnings"]
    assert not any("from the map centre" in warning or "touches no map edge" in warning for warning in edge)
    assert MAX_CENTRED_DISTRICT_OFFSET_SIDE_RATIO == pytest.approx(0.15)


def test_spine_runs_away_from_the_touched_edge(map_context: AgentContext) -> None:
    # Against the bottom edge only, the spine runs along y into the map.
    bottom_strip: district.Polygon = ((900.0, 20.0), (1700.0, 20.0), (1700.0, 1000.0), (900.0, 1000.0))
    assert choose_spine_axis_from_map_edges(map_context.document, bottom_strip) == district.AXIS_Y


def test_spine_continues_as_a_painted_road_outside_the_district(map_context: AgentContext) -> None:
    document: MapDocument = map_context.document
    result: ToolResult = _build(map_context, EDGE_AREA, pavement_slot=PAVEMENT_SLOT, spine_road_slot=ROAD_SLOT)
    assert result.data["spine_index"] is not None
    road: list[list[int]] = result.data["spine_road"]
    assert road
    inside: np.ndarray = masking.polygon_plane(tuple(map(tuple, EDGE_AREA)), document.heights.shape)
    assert np.any((document.layers == ROAD_SLOT) & ~inside)
    # The road leaves from the spine's inner end, the one farther from the map edges.
    assert math.dist(road[0], road[-1]) > 0
    assert result.data["landmark_block_index"] is not None
    assert result.data["counts"][district.LANDMARK_BLOCK_USE] == 0
    assert document.undo()
    assert not np.any(document.layers == ROAD_SLOT)

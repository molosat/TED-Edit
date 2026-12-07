"""District geometry and atomic agent edits over isolated synthetic land maps."""

import itertools
import json
import math
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from editing_helpers import (
    make_editable_map,
    object_map,
    retype_provider,
    selected_record,
)

from tededit import headless, kernel, masking, placement_tools, slope_rule
from tededit.agent.authoring import district
from tededit.agent import AgentContext, AgentToolError, ToolResult, reference, run_tool
from tededit.agent.regularity import Finding, find_regular_shapes
from tededit.agent.tools_district import (
    GRID_SPACING_WORLD,
    MAX_REPORTED_BLOCKING_OBJECTS,
    STREET_ENDPOINT_TOLERANCE_WORLD,
    MAX_RESULT_LIST_ITEMS,
    MAX_RESULT_STREET_POINTS,
    MIN_BUILDINGS_PER_BUILDINGS_BLOCK as MIN_DISTRICT_BUILDINGS_PER_BLOCK,
    _street_plane,
    _district_shape_warnings,
    _plan_pavement,
)
from tededit.document import MapDocument
from tededit.gamedata import find_game_roots
from tededit.scatter import name_crc

ROUND13_AREA: district.Polygon = (
    (720, 3160), (1380, 3220), (1840, 3180), (2290, 3320), (2850, 3230),
    (3370, 3120), (4300, 3210), (4460, 3940), (4210, 4440), (3350, 4510),
    (2710, 4350), (2000, 4470), (1290, 4350), (660, 4120),
)
BAY_AREA: district.Polygon = (
    (600, 3000), (1800, 3000), (1800, 3700), (2600, 3000), (4400, 3000),
    (4400, 4500), (3200, 4500), (3200, 3800), (2400, 4500), (600, 4500),
)
# Axis-aligned blocks pack more closely; the outer fringe must still leave ground exposed.
STREET_HEADING_TOLERANCE_DEGREES = 5.0
MIN_STREET_ALIGNED_BUILDINGS_SHARE_RATIO = 0.9
# The singleton r16 facade palette leaves openings after every calibrated same-type run.
MIN_FACADE_FRONTAGE_COVERAGE_RATIO = 0.45
HALF_TURN_DEGREES = 180.0
STOCK_CAMERA_HEIGHT_HEADROOM_WORLD = 3.0
PAINT_LANE_START_WORLD: district.Point = (300.0, 300.0)
PAINT_LANE_END_WORLD: district.Point = (900.0, 900.0)
SKYLINE_FACADE_HEIGHT_WORLD = 100.0
SKYLINE_FALLBACK_SIZE_WORLD: tuple[float, float] = (80.0, 80.0)
SKYLINE_FACADE_FOOTPRINT_WORLD: district.Footprint = (120.0, 30.0, -60.0, -15.0)



AREA: district.Polygon = (
    (160.0, 160.0),
    (1140.0, 180.0),
    (1120.0, 1060.0),
    (220.0, 1160.0),
)
BUILDING: district.ObjectType = district.ObjectType(
    "PROP_C", (32.0, 24.0, -16.0, -12.0)
)
SETTINGS: district.Settings = district.Settings(block_size=(150.0, 280.0), seed=19)
ARGUMENTS: dict[str, object] = {
    "area": AREA,
    "building_types": [{"type": "PROP_C"}],
    "block_size_range": [150.0, 280.0],
    "seed": 19,
}
MIN_OBJECT_COUNT = 15
# A cliff across the district area: these columns climb by CLIFF_STEP_RAW_UNITS each, far past the steep slope.
CLIFF_COLUMNS: slice = slice(30, 36)
CLIFF_STEP_RAW_UNITS = 400
MIN_BLOCK_COUNT = 8
QUARTER_TURN_DEGREES = 90.0
EDGE_BAND_WORLD = 200.0
FIXTURE_SIDE_VERTICES = 65
EDGE_TEST_SEEDS = 8
FIXTURE_SIDE_WORLD = 1200.0
INTERIOR_SIDE_WORLD = 800.0
AREA_DIMENSIONS = 2
SAMPLE_SPACING_WORLD = 20.0
SAMPLE_ROUNDING_ERROR_WORLD = (
    math.sqrt(2.0) * SAMPLE_SPACING_WORLD * district.HALF_RATIO
)
WIDE_STREET_WORLD = 80.0
MIN_BUILT_EDGE_SPREAD_WORLD = 25.0
BUILT_EDGE_BAND_COUNT = 8
MIN_DOMINANT_SHARE_RATIO = 0.6
MIN_DOMINANT_TYPE_COUNT = 2
CHARACTER_TYPE_SIZES_WORLD = (24.0, 36.0, 60.0, 90.0)
CHARACTER_AREA: district.Polygon = (
    (0.0, 0.0),
    (1600.0, 0.0),
    (1600.0, 1600.0),
    (0.0, 1600.0),
)


# Measured from the stock urban catalogue used in the lead's 8-patch smoke map.
REAL_BUILDING_SIZES_WORLD: dict[str, tuple[float, float] | None] = {
    "PROP_URBAN_ALDERAANBUILDING_A": (49.44, 98.62),
    "PROP_URBAN_ALDERAANBUILDING_B": (134.26, 183.43),
    "PROP_URBAN_ALDERAANBUILDING_C": (74.82, 89.95),
    "PROP_URBAN_CIV_STRUCTURE_A": (98.50, 81.31),
    "PROP_URBAN_CIV_STRUCTURE_B": (135.88, 63.64),
    "PROP_URBAN_CIV_STRUCTURE_C": (147.19, 63.64),
    "PROP_URBAN_BLOCK_A": None,
    "PROP_URBAN_BUILDFACADE_A": (48.40, 131.61),
}
REAL_WALL_SIZES_WORLD: dict[str, tuple[float, float]] = {
    "PROP_URBAN_HALFWALL_B": (16.18, 131.45),
    "PROP_URBAN_WALL_B": (274.23, 247.36),
}
SMOKE_AREA: district.Polygon = (
    (200.0, 300.0),
    (2600.0, 150.0),
    (3300.0, 900.0),
    (3000.0, 2600.0),
    (3600.0, 3900.0),
    (1800.0, 4700.0),
    (400.0, 3800.0),
    (700.0, 2200.0),
)
SMOKE_SIDE_VERTICES = 249
SMOKE_SEED = 7
# Smaller blocks along the spine raise the block and secondary street counts; the composition tests pin
# the size gradient itself.
SMOKE_BLOCK_COUNT_RANGE = (15, 60)
SMOKE_MAIN_STREET_COUNT_RANGE = (3, 6)
SMOKE_SECONDARY_STREET_COUNT_RANGE = (10, 60)
# Fine blocks along the spine hold fewer buildings each; MIN_SMOKE_BUILDINGS still guards the total.
MIN_BUILDINGS_PER_BUILDINGS_BLOCK = 9
MIN_SMOKE_BUILDINGS = 300
EDGE_TYPE_SAMPLE_BAND_WORLD = 450.0
CORE_TYPE_SAMPLE_DEPTH_WORLD = 700.0


# Exact stock footprints keep this regression equivalent to the live an earlier run call.
ROUND10_AREA: district.Polygon = (
    (2180, 780),
    (4180, 850),
    (4310, 1720),
    (4050, 2890),
    (4310, 4120),
    (3450, 4280),
    (2190, 4180),
)
ROUND10_STREETS: tuple[district.Polygon, ...] = (
    (
        (2240, 1240),
        (2450, 1360),
        (2750, 1240),
        (3240, 1390),
        (3740, 1810),
        (3950, 2130),
    ),
    (
        (2240, 2490),
        (2480, 2390),
        (2810, 2510),
        (3440, 2460),
        (3910, 2480),
    ),
    (
        (2240, 3700),
        (2510, 3580),
        (2900, 3710),
        (3300, 3550),
        (3760, 3110),
        (3900, 2800),
    ),
)
ROUND10_BUILDINGS: tuple[district.ObjectType, ...] = (
    district.ObjectType(
        "PROP_URBAN_CIV_STRUCTURE_A",
        (
            98.499755859375,
            81.31461524963379,
            -49.2498779296875,
            -40.657307624816895,
        ),
        2.0,
    ),
    district.ObjectType(
        "PROP_URBAN_CIV_STRUCTURE_B",
        (
            135.88196182250977,
            63.639610290527344,
            -67.94098091125488,
            -31.819805145263672,
        ),
        2.0,
    ),
    district.ObjectType(
        "PROP_URBAN_CIV_STRUCTURE_C",
        (
            147.18581771850586,
            63.639610290527344,
            -73.59290885925293,
            -31.819805145263672,
        ),
    ),
    district.ObjectType(
        "PROP_URBAN_CIV_STRUCTURE_E",
        (
            158.04621505737305,
            86.96067237854004,
            -79.02310752868652,
            -43.48033618927002,
        ),
    ),
    district.ObjectType(
        "PROP_URBAN_BUILDFACADE_D",
        (
            95.37291717529297,
            74.02245330810547,
            -47.686458587646484,
            -37.011226654052734,
        ),
    ),
)
ROUND10_WALLS: tuple[district.ObjectType, ...] = (
    district.ObjectType(
        "PROP_URBAN_HALFWALL_C",
        (
            16.18235206604004,
            131.45126342773438,
            -8.09117603302002,
            -65.72563171386719,
        ),
    ),
    district.ObjectType(
        "PROP_URBAN_WALL_B",
        (
            274.2301330566406,
            247.3594970703125,
            -137.1150665283203,
            -123.67974853515625,
        ),
    ),
)
ROUND10_SETTINGS: district.Settings = district.Settings(
    street_width=110.0,
    block_size=(460.0, 800.0),
    edge_raggedness=0.85,
    orientation_variation=32.0,
    density=0.95,
    seed=725,
)
MIN_ROUND10_BUILDINGS = 140
SILHOUETTE_BAND_WORLD = 250.0
MIN_SILHOUETTE_SPREAD_WORLD = 150.0
MIN_SILHOUETTE_RECESS_WORLD = 200.0
MAX_SILHOUETTE_REACH_WORLD = 60.0
# The agent's second recorded r19 call put the district area 24 world units outside the map.
REJECTED_R19_CALL_INDEX = 1


# Saved an earlier run arguments are embedded so CI never needs the acceptance scratch folder.
ROUND11_CALLS: list[dict[str, Any]] = [{'area': [[1180, 2780],
           [1730, 2700],
           [2320, 2800],
           [3000, 2680],
           [3870, 2870],
           [4050, 3980],
           [3590, 4320],
           [2660, 4230],
           [1820, 4320],
           [1260, 4020]],
  'block_size_range': [260, 530],
  'building_types': [{'type': 'PROP_URBAN_CIV_STRUCTURE_A', 'weight': 2},
                     {'type': 'PROP_URBAN_CIV_STRUCTURE_B', 'weight': 2},
                     {'type': 'PROP_URBAN_CIV_STRUCTURE_C'},
                     {'type': 'PROP_URBAN_CIV_STRUCTURE_D'},
                     {'type': 'PROP_URBAN_BUILDFACADE_C'},
                     {'type': 'PROP_URBAN_BUILDFACADE_D'}],
  'clutter_types': [{'type': 'PROP_CRATE02'},
                    {'type': 'PROP_CRATE17'},
                    {'type': 'PROP_URBAN_ANTENNA'},
                    {'type': 'PROP_URBAN_STEAMPIPES'}],
  'wall_types': [{'type': 'PROP_URBAN_HALFWALL_B'}, {'type': 'PROP_URBAN_WALL_B'}],
  'density': 0.82,
  'edge_raggedness': 0.7,
  'orientation_variation': 32,
  'street_slot': 11,
  'pavement_slot': 8,
  'street_width': 180,
  'streets': [[[1400, 3470],
               [1530, 3610],
               [1960, 3710],
               [2480, 3850],
               [3000, 3710],
               [3490, 3580],
               [3800, 3300]],
              [[1700, 2900], [1810, 3300], [1960, 3710], [2110, 4110]],
              [[3280, 2880], [3150, 3320], [3000, 3710], [2820, 4120]]],
  'seed': 238},
 {'area': [[1590, 740],
           [2170, 700],
           [2840, 760],
           [3520, 840],
           [3680, 1590],
           [2970, 1690],
           [2280, 1600],
           [1650, 1640]],
  'block_size_range': [260, 440],
  'building_types': [{'type': 'PROP_URBAN_BUILDFACADE_A'},
                     {'type': 'PROP_URBAN_BUILDFACADE_B'},
                     {'type': 'PROP_URBAN_BLOCK_A'},
                     {'type': 'PROP_URBAN_CIV_STRUCTURE_E'}],
  'clutter_types': [{'type': 'PROP_CRATE03'}, {'type': 'PROP_URBAN_STEAMPIPES'}],
  'wall_types': [{'type': 'PROP_URBAN_HALFWALL_C'}, {'type': 'PROP_URBAN_HALFWALL_D'}],
  'density': 0.58,
  'edge_raggedness': 0.85,
  'street_width': 190,
  'street_slot': 6,
  'pavement_slot': 9,
  'streets': [[[1700, 1290], [1960, 1250], [2480, 1120], [3000, 1250], [3400, 1380]]],
  'orientation_variation': 38,
  'seed': 312}]
ROUND11_SIZES_WORLD: dict[str, tuple[float, float] | None] = {
    "PROP_URBAN_CIV_STRUCTURE_D": (112.21206665039062, 63.639610290527344),
    "PROP_URBAN_BUILDFACADE_B": (150.552490234375, 162.0795440673828),
    "PROP_URBAN_BUILDFACADE_C": (174.19395446777344, 183.74578857421875),
    "PROP_CRATE02": (19.700950622558594, 10.069378852844238),
    "PROP_CRATE03": (14.884922981262207, 10.598381042480469),
    "PROP_CRATE17": (17.919404983520508, 11.524930953979492),
    "PROP_URBAN_ANTENNA": None,
    "PROP_URBAN_STEAMPIPES": None,
    "PROP_URBAN_HALFWALL_D": None,
}


def _clip_footprint_depths(
    footprint: district.Polygon, lower_world: float, upper_world: float
) -> list[float]:
    depths: list[float] = [
        depth for position, depth in footprint if lower_world <= position <= upper_world
    ]
    for first, second in district.edges(footprint):
        for limit_world in (lower_world, upper_world):
            if min(first[0], second[0]) < limit_world < max(first[0], second[0]):
                fraction: float = (limit_world - first[0]) / (second[0] - first[0])
                depths.append(first[1] + fraction * (second[1] - first[1]))
    return depths


def measure_edge_silhouette(
    footprints: tuple[district.Polygon, ...],
    side: tuple[district.Point, district.Point],
) -> tuple[float, ...]:
    """Measure occupied bands using footprint intersections, including buildings straddling bands."""
    start, end = side
    length_world: float = math.dist(start, end)
    along: np.ndarray = np.subtract(end, start) / length_world
    inward: np.ndarray = np.array((along[1], -along[0]))
    projected: tuple[district.Polygon, ...] = tuple(
        tuple(
            (
                float(np.dot(np.subtract(point, start), along)),
                float(np.dot(np.subtract(point, start), inward)),
            )
            for point in footprint
        )
        for footprint in footprints
    )
    outermost: list[float] = []
    for band in range(math.ceil(length_world / SILHOUETTE_BAND_WORLD)):
        lower_world: float = band * SILHOUETTE_BAND_WORLD
        upper_world: float = min(length_world, lower_world + SILHOUETTE_BAND_WORLD)
        depths: list[float] = []
        for footprint in projected:
            depths.extend(_clip_footprint_depths(footprint, lower_world, upper_world))
        if depths:
            outermost.append(min(depths))
    return tuple(outermost)


@pytest.fixture
def district_context(tmp_path: Path) -> AgentContext:
    document: MapDocument = make_editable_map(
        tmp_path,
        np.zeros((FIXTURE_SIDE_VERTICES, FIXTURE_SIDE_VERTICES), dtype=np.int16),
    )
    document.obstacle_footprint = lambda type_crc: BUILDING.footprint
    return AgentContext(document, None, retype_provider(document))


def test_seeded_layout_varies_blocks_with_axis_aligned_streets() -> None:
    first: district.Layout = district.generate(AREA, (BUILDING,), SETTINGS)
    assert first == district.generate(AREA, (BUILDING,), SETTINGS)
    second: district.Layout = district.generate(
        AREA, (BUILDING,), replace(SETTINGS, seed=20)
    )
    assert first != second
    assert len(first.placements) >= MIN_OBJECT_COUNT
    assert len(first.blocks) >= MIN_BLOCK_COUNT
    assert {block.use for block in first.blocks + second.blocks} >= {
        "buildings",
        "plaza",
        "yard",
    }
    assert all(
        district.is_axis_aligned(start, end)
        for street in first.streets for start, end in itertools.pairwise(street)
    )


def test_complete_rectangles_never_overlap_streets_or_other_objects() -> None:
    layout: district.Layout = district.generate(
        AREA, (BUILDING,), SETTINGS, wall_types=(BUILDING,), clutter_types=(BUILDING,)
    )
    for index, placed in enumerate(layout.placements):
        assert district.contains_rectangle(AREA, placed.footprint)
        assert not any(
            district.crosses_street(placed.footprint, street, width_world)
            for street, width_world in zip(layout.streets, layout.street_widths_world)
        )
        assert not any(
            district.intersects(placed.footprint, other.footprint)
            for other in layout.placements[:index]
        )
    assert any(item.role == "walls" for item in layout.placements)
    assert any(item.role == "clutter" for item in layout.placements)


def test_supplied_streets_are_kept() -> None:
    lanes: tuple[district.Polygon, ...] = (
        ((300.0, 300.0), (500.0, 650.0), (950.0, 800.0)),
    )
    layout: district.Layout = district.generate(
        AREA, (BUILDING,), SETTINGS, streets=lanes
    )
    assert layout.streets[: len(lanes)] == lanes
    assert not any(
        district.crosses_street(item.footprint, lanes[0], SETTINGS.street_width)
        for item in layout.placements
    )


def test_ragged_edge_reduces_density() -> None:
    boundary: district.Polygon = (
        (0.0, 0.0),
        (1200.0, 0.0),
        (1200.0, 1200.0),
        (0.0, 1200.0),
    )
    edge_count = 0
    interior_count = 0
    for seed in range(EDGE_TEST_SEEDS):
        # The landmark plaza would empty an interior block; this test isolates the edge falloff.
        layout: district.Layout = district.generate(
            boundary, (BUILDING, replace(BUILDING, name="ALTERNATE_BUILDING")),
            replace(SETTINGS, seed=seed, edge_raggedness=1.0, landmark_block=False)
        )
        for placed in layout.placements:
            depth: float = min(
                district.distance(placed.position, *edge)
                for edge in district.edges(boundary)
            )
            if depth < EDGE_BAND_WORLD:
                edge_count += 1
            else:
                interior_count += 1
    edge_area: float = (
        FIXTURE_SIDE_WORLD**AREA_DIMENSIONS - INTERIOR_SIDE_WORLD**AREA_DIMENSIONS
    )
    interior_area: float = INTERIOR_SIDE_WORLD**AREA_DIMENSIONS
    assert edge_count / edge_area < interior_count / interior_area


def test_agent_undo_redo_and_regularity(district_context: AgentContext) -> None:
    document: MapDocument = district_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(
        district_context,
        "build_district",
        {**ARGUMENTS, "area": [list(point) for point in AREA]},
    )
    assert result.data["counts"]["objects"] >= MIN_OBJECT_COUNT
    built: bytes = document.preview_bytes
    assert document.history.entries() == (("Agent: Build district",), ())
    findings: list[Finding] = find_regular_shapes(document)["findings"]
    assert not [
        item for item in findings if item["kind"] in ("mirrored_layout", "object_row")
    ]
    assert not [item for item in findings if item["kind"] == "straight_edge"]
    assert document.undo()
    assert document.preview_bytes == before
    assert document.redo()
    assert document.preview_bytes == built


def test_paint_foundation_and_objects_undo_together(
    district_context: AgentContext,
) -> None:
    document: MapDocument = district_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(
        district_context,
        "build_district",
        {
            **ARGUMENTS,
            "area": [list(point) for point in AREA],
            "pavement_slot": 1,
            "street_slot": 2,
            "foundation_height": district.MAX_UNLINED_PAD_RELIEF_WORLD,
        },
    )
    assert result.data["ids"]
    assert np.any(document.heights)
    assert np.any(document.layers == 2)
    after: bytes = document.preview_bytes
    assert document.undo()
    assert document.preview_bytes == before
    assert document.redo()
    assert document.preview_bytes == after


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"building_types": [{"type": "PROP_CX"}]}, "Unknown object type.*PROP_C"),
        (
            {"area": [[-1.0, 0.0], [200.0, 0.0], [200.0, 300.0]]},
            "outside the map extent",
        ),
        ({"block_size_range": [280.0, 150.0]}, "positive and ordered"),
    ],
)
def test_refusals_preserve_document(
    district_context: AgentContext, overrides: dict[str, object], message: str
) -> None:
    before: bytes = district_context.document.preview_bytes
    with pytest.raises(AgentToolError, match=message):
        run_tool(
            district_context,
            "build_district",
            {**ARGUMENTS, "area": [list(point) for point in AREA], **overrides},
        )
    assert district_context.document.preview_bytes == before
    assert district_context.document.history.entries() == ((), ())


def test_unknown_footprint_is_skipped(district_context: AgentContext) -> None:
    district_context.document.obstacle_footprint = lambda type_crc: (
        placement_tools.UNRESOLVED
    )
    result: ToolResult = run_tool(
        district_context,
        "build_district",
        {**ARGUMENTS, "area": [list(point) for point in AREA]},
    )
    assert result.data["skipped_types"] == [
        {"name": "PROP_C", "reason": "footprint unresolved"}
    ]
    assert not result.data["ids"]


def test_land_only() -> None:
    document: MapDocument = object_map(kind="space", count=0)
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    with pytest.raises(AgentToolError, match="land map"):
        run_tool(
            context,
            "build_district",
            {**ARGUMENTS, "area": [list(point) for point in AREA]},
        )


def test_unsplit_concave_area_keeps_a_street() -> None:
    boundary: district.Polygon = (
        (100.0, 100.0),
        (300.0, 100.0),
        (300.0, 300.0),
        (240.0, 300.0),
        (240.0, 160.0),
        (160.0, 160.0),
        (160.0, 300.0),
        (100.0, 300.0),
    )
    layout: district.Layout = district.generate(
        boundary, (BUILDING,), replace(SETTINGS, block_size=(300.0, 400.0))
    )
    assert layout.streets
    assert all(
        district.contains_rectangle(boundary, item.footprint)
        for item in layout.placements
    )


def test_supplied_streets_reach_the_agent_result(
    district_context: AgentContext,
) -> None:
    lanes: list[list[list[float]]] = [[list(AREA[0]), [500.0, 650.0], list(AREA[2])]]
    result: ToolResult = run_tool(
        district_context,
        "build_district",
        {
            **ARGUMENTS,
            "area": [list(point) for point in AREA],
            "streets": lanes,
            "street_width": WIDE_STREET_WORLD,
        },
    )
    assert result.data["streets"][0] == tuple(tuple(point) for point in lanes[0])
    assert result.data["ids"]
    for object_id in result.data["ids"]:
        placed: Any = district_context.document.object(object_id)
        # The existing footprint sampler independently checks document transforms against the lane.
        cells: set[tuple[int, int]] = placement_tools.footprint_cells(
            *placed.position[:2], placed.rotation[2], *BUILDING.footprint
        )
        assert all(
            district.distance(
                (x * SAMPLE_SPACING_WORLD, y * SAMPLE_SPACING_WORLD), start, end
            )
            > WIDE_STREET_WORLD * district.HALF_RATIO - SAMPLE_ROUNDING_ERROR_WORLD
            for x, y in cells
            for start, end in itertools.pairwise(lanes[0])
        )


def test_late_paint_refusal_rolls_back_foundations(
    district_context: AgentContext,
) -> None:
    document: MapDocument = district_context.document
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError, match="texture slot"):
        run_tool(
            district_context,
            "build_district",
            {
                **ARGUMENTS,
                "area": [list(point) for point in AREA],
                "foundation_height": district.MAX_UNLINED_PAD_RELIEF_WORLD,
                "street_slot": 999,
            },
        )
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())


@pytest.fixture
def realistic_context(tmp_path: Path) -> AgentContext:
    document: MapDocument = make_editable_map(
        tmp_path, np.zeros((SMOKE_SIDE_VERTICES, SMOKE_SIDE_VERTICES), dtype=np.int16)
    )
    provider: Any = retype_provider(document)
    template_module: Any = kernel.import_kernel_module("ted_templates")
    templates: dict[str, Any] = dict(provider.index.templates)
    footprints: dict[int, district.Footprint | None] = {}
    sizes: dict[str, tuple[float, float] | None] = {
        **REAL_BUILDING_SIZES_WORLD,
        **REAL_WALL_SIZES_WORLD,
        **ROUND11_SIZES_WORLD,
        **{entry.name: entry.footprint[:2] for entry in ROUND10_BUILDINGS + ROUND10_WALLS},
    }
    for name, size in sizes.items():
        type_crc: int = name_crc(name)
        templates[name] = template_module.Template(
            name,
            document.kind,
            template_module.normalize_record(
                selected_record(1, type_crc, (0, 0, 0), (0, 0, 0), 0)
            ),
            False,
        )
        footprints[type_crc] = (
            (
                size[0],
                size[1],
                -size[0] * district.HALF_RATIO,
                -size[1] * district.HALF_RATIO,
            )
            if size is not None
            else None
        )
    provider.index = template_module.TemplateIndex(
        template_module.E2_PROVEN_EDITOR_BUILD, templates
    )
    document.obstacle_footprint = footprints.get
    return AgentContext(document, None, provider)


def test_realistic_urban_footprints_fill_city_and_return_compact_json(
    realistic_context: AgentContext,
) -> None:
    result: ToolResult = run_tool(
        realistic_context,
        "build_district",
        {
            "area": [list(point) for point in SMOKE_AREA],
            "building_types": [{"type": name} for name in REAL_BUILDING_SIZES_WORLD],
            "wall_types": [{"type": name} for name in REAL_WALL_SIZES_WORLD],
            "seed": SMOKE_SEED,
        },
    )
    counts: dict[str, int] = result.data["counts"]
    assert SMOKE_BLOCK_COUNT_RANGE[0] <= counts["blocks"] <= SMOKE_BLOCK_COUNT_RANGE[1]
    assert (
        SMOKE_MAIN_STREET_COUNT_RANGE[0]
        <= counts["main_streets"]
        <= SMOKE_MAIN_STREET_COUNT_RANGE[1]
    )
    assert (
        SMOKE_SECONDARY_STREET_COUNT_RANGE[0]
        <= counts["secondary_streets"]
        <= SMOKE_SECONDARY_STREET_COUNT_RANGE[1]
    )
    buildings_blocks: int = sum(
        block["use"] == "buildings" for block in result.data["blocks"]
    )
    assert counts["buildings"] >= buildings_blocks * MIN_BUILDINGS_PER_BUILDINGS_BLOCK
    assert counts["buildings"] >= MIN_SMOKE_BUILDINGS
    assert counts["walls"] > 0
    assert sum(result.data["per_type_counts"].values()) == counts["objects"]
    assert result.data["skipped_types"] == [
        {"name": "PROP_URBAN_BLOCK_A", "reason": "footprint absent"},
        {"name": "PROP_URBAN_STEAMPIPES", "reason": "footprint absent"},
    ]
    assert len(result.data["ids"]) == MAX_RESULT_LIST_ITEMS
    assert result.data["truncated"] == {
        "ids": counts["objects"] - MAX_RESULT_LIST_ITEMS
    }
    assert len(result.summary.splitlines()) == 1
    assert "truncated" in result.summary
    for street in result.data["streets"]:
        assert len(street) <= MAX_RESULT_STREET_POINTS
        assert all(
            type(value) is float and value == round(value)
            for point in street
            for value in point
        )
    for block in result.data["blocks"]:
        assert set(block) == {"centre", "size", "heading", "use"}
        assert all(
            type(value) is float and value == round(value)
            for value in (*block["centre"], *block["size"], block["heading"])
        )
    json.dumps(result.data, allow_nan=False)
    building_crcs: set[int] = {name_crc(name) for name in REAL_BUILDING_SIZES_WORLD}
    edge_areas_world_squared: list[float] = []
    core_areas_world_squared: list[float] = []
    for placed in realistic_context.document.objects:
        if placed.type_crc not in building_crcs:
            continue
        footprint: district.Footprint | None = (
            realistic_context.document.known_footprint(placed.type_crc)
        )
        assert footprint is not None
        depth_world: float = min(
            district.distance(placed.position[:2], *edge)
            for edge in district.edges(SMOKE_AREA)
        )
        if depth_world < EDGE_TYPE_SAMPLE_BAND_WORLD:
            edge_areas_world_squared.append(footprint[0] * footprint[1])
        if depth_world > CORE_TYPE_SAMPLE_DEPTH_WORLD:
            core_areas_world_squared.append(footprint[0] * footprint[1])
    assert core_areas_world_squared and edge_areas_world_squared
    assert sum(core_areas_world_squared) / len(core_areas_world_squared) > sum(
        edge_areas_world_squared
    ) / len(edge_areas_world_squared)
    findings: list[Finding] = find_regular_shapes(realistic_context.document)[
        "findings"
    ]
    facade_crcs: set[int] = {
        name_crc(name) for name, size in REAL_BUILDING_SIZES_WORLD.items()
        if size is not None and district.is_facade(district.ObjectType(name, (*size, 0.0, 0.0)))
    }
    # Repeated facade rows are intentional street walls; freestanding rows still fail.
    assert not [item for item in findings if item["kind"] == "mirrored_layout"]
    assert all(item["location"]["type_crc"] in facade_crcs for item in findings if item["kind"] == "object_row")


def test_result_caps_long_supplied_streets(district_context: AgentContext) -> None:
    lane: list[list[float]] = [
        [300.0, 300.0],
        [400.0, 450.0],
        [500.0, 650.0],
        [700.0, 700.0],
        [950.0, 800.0],
    ]
    result: ToolResult = run_tool(
        district_context,
        "build_district",
        {
            **ARGUMENTS,
            "area": [list(point) for point in AREA],
            "streets": [lane],
        },
    )
    assert len(result.data["streets"][0]) == MAX_RESULT_STREET_POINTS
    assert result.data["truncated"]["street_points"] == 1


def test_offset_pivots_use_the_complete_footprint() -> None:
    offset_type: district.ObjectType = district.ObjectType(
        "OFFSET", (32.0, 24.0, 80.0, -60.0)
    )
    layout: district.Layout = district.generate(AREA, (offset_type,), SETTINGS)
    assert len(layout.placements) >= MIN_OBJECT_COUNT
    for placed in layout.placements:
        assert district.contains_rectangle(AREA, placed.footprint)
        assert placed.footprint == district.rectangle(
            placed.position, placed.heading, offset_type.footprint
        )


@pytest.mark.parametrize(
    "footprint", [(float("nan"), 24.0, 0.0, 0.0), (0.0, 24.0, 0.0, 0.0)]
)
def test_invalid_footprint_reports_why(
    district_context: AgentContext,
    footprint: district.Footprint,
) -> None:
    district_context.document.obstacle_footprint = lambda type_crc: footprint
    result: ToolResult = run_tool(
        district_context,
        "build_district",
        {
            **ARGUMENTS,
            "area": [list(point) for point in AREA],
        },
    )
    assert result.data["skipped_types"] == [
        {
            "name": "PROP_C",
            "reason": "footprint has non-finite or non-positive dimensions",
        }
    ]
    assert result.data["counts"]["objects"] == 0


def test_default_subdivision_stops_within_range_and_forms_t_junctions() -> None:
    within_range: district.Polygon = (
        (0.0, 0.0),
        (600.0, 0.0),
        (600.0, 600.0),
        (0.0, 600.0),
    )
    settings: district.Settings = district.Settings(seed=SMOKE_SEED)
    assert len(district.generate(within_range, (), settings).blocks) == 1
    layout: district.Layout = district.generate(SMOKE_AREA, (), settings)
    assert all(
        settings.block_size[0]
        <= math.sqrt(district.area(block.polygon))
        <= settings.block_size[1]
        for block in layout.blocks
    )
    assert len(layout.streets) == len(layout.blocks) - 1
    assert any(
        district.distance(endpoint, start, end) <= district.GEOMETRY_EPSILON_WORLD
        and min(math.dist(endpoint, start), math.dist(endpoint, end))
        > district.GEOMETRY_EPSILON_WORLD
        for index, street in enumerate(layout.streets)
        for endpoint in (street[0], street[-1])
        for other in layout.streets[:index]
        for start, end in itertools.pairwise(other)
    )


def test_straight_boundary_has_a_ragged_built_edge() -> None:
    layout: district.Layout = district.generate(
        CHARACTER_AREA,
        (BUILDING,),
        replace(SETTINGS, edge_raggedness=1.0),
    )
    side_world: float = max(point[1] for point in CHARACTER_AREA)
    band_world: float = side_world / BUILT_EDGE_BAND_COUNT
    outermost: list[float] = []
    for band in range(BUILT_EDGE_BAND_COUNT):
        distances: list[float] = [
            min(point[0] for point in placed.footprint)
            for placed in layout.placements
            if band * band_world <= placed.position[1] < (band + 1) * band_world
        ]
        if distances:
            outermost.append(min(distances))
    assert len(outermost) >= BUILT_EDGE_BAND_COUNT - 1
    assert np.std(outermost) > MIN_BUILT_EDGE_SPREAD_WORLD
    assert any(
        block.touches_boundary and block.use == "yard" for block in layout.blocks
    )
    assert all(
        district.contains_rectangle(CHARACTER_AREA, placed.footprint)
        for placed in layout.placements
    )


def test_blocks_have_dominant_types_and_cap_large_buildings() -> None:
    types: tuple[district.ObjectType, ...] = tuple(
        district.ObjectType(
            str(size),
            (size, size, -size * district.HALF_RATIO, -size * district.HALF_RATIO),
        )
        for size in CHARACTER_TYPE_SIZES_WORLD
    )
    layout: district.Layout = district.generate(CHARACTER_AREA, types, SETTINGS)
    assert layout == district.generate(CHARACTER_AREA, types, SETTINGS)
    shares: list[float] = []
    dominant_names: set[str] = set()
    for block in layout.blocks:
        placements: list[district.Placement] = [
            placed
            for placed in layout.placements
            if placed.role == "buildings"
            and district.contains_rectangle(block.polygon, placed.footprint)
        ]
        counts: Counter[str] = Counter(placed.type_name for placed in placements)
        assert counts[types[-1].name] <= district.LARGEST_TYPE_CAP_PER_BLOCK
        if counts:
            dominant: str
            count: int
            dominant, count = counts.most_common(1)[0]
            dominant_names.add(dominant)
            shares.append(count / len(placements))
    assert np.mean(shares) >= MIN_DOMINANT_SHARE_RATIO
    assert len(dominant_names) >= MIN_DOMINANT_TYPE_COUNT


def test_optional_street_paint_replaces_plate_without_kerb_gaps(
    district_context: AgentContext,
) -> None:
    document: MapDocument = district_context.document
    result: ToolResult = run_tool(
        district_context,
        "build_district",
        {
            **ARGUMENTS,
            "area": [list(point) for point in AREA],
            "pavement_slot": 1,
            "street_slot": 2,
        },
    )
    assert result.data["counts"]["edge_blocks_open"] > 0
    layout: district.Layout = district.generate(AREA, (BUILDING,), SETTINGS)
    pavement: np.ndarray = document.layers.ravel() == 1
    street: np.ndarray = document.layers.ravel() == 2
    assert pavement.any() and street.any()
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(document.heights.shape)
    points: np.ndarray = np.stack((cols.ravel(), rows.ravel()), axis=1) * SAMPLE_SPACING_WORLD
    clearances_world: np.ndarray = np.array([
        min(
            district.distance(tuple(point), start, end) - width_world * district.HALF_RATIO
            for lane, width_world in zip(layout.streets, layout.street_widths_world)
            for start, end in itertools.pairwise(lane)
        )
        for point in points
    ])
    # Measure each lane independently of the painter, including narrower secondary corridors.
    corridor: np.ndarray = masking.polygon_plane(AREA, document.heights.shape).ravel() & (clearances_world <= 0)
    assert not pavement[corridor].any()
    assert street[corridor].all()
    findings: list[Finding] = find_regular_shapes(document)["findings"]
    assert not [item for item in findings if item["kind"] in ("straight_edge", "elongated_band")]
    before: bytes = document.preview_bytes
    assert document.undo()
    repeated: ToolResult = run_tool(
        district_context,
        "build_district",
        {
            **ARGUMENTS,
            "area": [list(point) for point in AREA],
            "pavement_slot": 1,
            "street_slot": 2,
        },
    )
    assert repeated.data == result.data
    assert document.preview_bytes == before


def test_round10_city_density_and_block_scale_edge(
    realistic_context: AgentContext,
) -> None:
    result: ToolResult = run_tool(
        realistic_context,
        "build_district",
        {
            "area": [list(point) for point in ROUND10_AREA],
            "streets": [[list(point) for point in lane] for lane in ROUND10_STREETS],
            "building_types": [
                {"type": entry.name, "weight": entry.weight}
                for entry in ROUND10_BUILDINGS
            ],
            "wall_types": [{"type": entry.name} for entry in ROUND10_WALLS],
            "street_width": ROUND10_SETTINGS.street_width,
            "block_size_range": list(ROUND10_SETTINGS.block_size),
            "edge_raggedness": ROUND10_SETTINGS.edge_raggedness,
            "orientation_variation": ROUND10_SETTINGS.orientation_variation,
            "density": ROUND10_SETTINGS.density,
            "seed": ROUND10_SETTINGS.seed,
        },
    )
    assert result.data["counts"]["buildings"] >= MIN_ROUND10_BUILDINGS
    layout: district.Layout = district.generate(
        ROUND10_AREA,
        ROUND10_BUILDINGS,
        ROUND10_SETTINGS,
        ROUND10_STREETS,
        ROUND10_WALLS,
    )
    assert layout == district.generate(
        ROUND10_AREA,
        ROUND10_BUILDINGS,
        ROUND10_SETTINGS,
        ROUND10_STREETS,
        ROUND10_WALLS,
    )
    buildings: tuple[district.Placement, ...] = tuple(
        placed for placed in layout.placements if placed.role == "buildings"
    )
    assert len(buildings) == result.data["counts"]["buildings"]
    silhouette: tuple[float, ...] = measure_edge_silhouette(
        tuple(placed.footprint for placed in buildings),
        (ROUND10_AREA[0], ROUND10_AREA[-1]),
    )
    assert len(silhouette) == math.ceil(
        math.dist(ROUND10_AREA[0], ROUND10_AREA[-1]) / SILHOUETTE_BAND_WORLD
    )
    assert np.std(silhouette) >= MIN_SILHOUETTE_SPREAD_WORLD
    assert max(silhouette) >= MIN_SILHOUETTE_RECESS_WORLD
    assert min(silhouette) <= MAX_SILHOUETTE_REACH_WORLD
    largest: district.ObjectType = max(
        ROUND10_BUILDINGS,
        key=lambda entry: entry.footprint[0] * entry.footprint[1],
    )
    for block in layout.blocks:
        counts: Counter[str] = Counter(
            placed.type_name
            for placed in buildings
            if district.contains_rectangle(block.polygon, placed.footprint)
        )
        assert counts[largest.name] <= district.LARGEST_TYPE_CAP_PER_BLOCK
        # Facade and interior palettes each retain character; their combined share
        # need not have one dominant type now that towers cannot occupy frontages.
        for facade_palette in (False, True):
            palette_counts: Counter[str] = Counter({
                entry.name: counts[entry.name] for entry in ROUND10_BUILDINGS
                if district.is_facade(entry) is facade_palette and counts[entry.name]
            })
            if palette_counts:
                assert max(palette_counts.values()) / palette_counts.total() >= MIN_DOMINANT_SHARE_RATIO
    facade_crcs: set[int] = {name_crc(entry.name) for entry in ROUND10_BUILDINGS if district.is_facade(entry)}
    findings: list[Finding] = find_regular_shapes(realistic_context.document)["findings"]
    assert all(item["kind"] == "object_row" and item["location"]["type_crc"] in facade_crcs for item in findings)


def test_silhouette_counts_footprints_crossing_band_boundaries() -> None:
    side: tuple[district.Point, district.Point] = ((0.0, 0.0), (0.0, 500.0))
    footprint: district.Polygon = (
        (20.0, 240.0), (60.0, 240.0), (60.0, 260.0), (20.0, 260.0),
    )
    assert measure_edge_silhouette((footprint,), side) == (20.0, 20.0)


def test_density_taper_leaves_narrow_district_core_full() -> None:
    polygon: district.Polygon = (
        (0.0, 0.0), (800.0, 0.0), (800.0, 3200.0), (0.0, 3200.0),
    )
    point: district.Point = (
        ROUND10_SETTINGS.block_size[0] * district.EDGE_BAND_BLOCK_SIZE_RATIO, 1600.0,
    )
    assert district._density_factor(point, polygon, ROUND10_SETTINGS) == 1.0
    assert district._density_factor((0.0, 1600.0), polygon, ROUND10_SETTINGS) < 1.0


def _measure_street_heading_deviation(placed: district.Placement, selected: district.ObjectType, layout: district.Layout) -> float:
    centre: district.Point = tuple(np.mean(placed.footprint, axis=0))
    segments: tuple[tuple[district.Point, district.Point, float], ...] = tuple(
        (start, end, width) for lane, width in zip(layout.streets, layout.street_widths_world)
        for start, end in itertools.pairwise(lane)
    )
    start: district.Point
    end: district.Point
    width: float
    start, end, width = min(segments, key=lambda segment: district.distance(centre, segment[0], segment[1]))
    heading_degrees: float = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
    deviation_degrees: float = abs((placed.heading - heading_degrees + QUARTER_TURN_DEGREES) % HALF_TURN_DEGREES - QUARTER_TURN_DEGREES)
    if not district.is_facade(selected):
        return deviation_degrees
    if selected.footprint[1] > selected.footprint[0]:
        deviation_degrees = min(deviation_degrees, abs(QUARTER_TURN_DEGREES - deviation_degrees))
    frontage_distance_world: float = min(selected.footprint[:2]) * district.HALF_RATIO + district.FACADE_SETBACK_WORLD
    long_heading_degrees: float = placed.heading + (QUARTER_TURN_DEGREES if selected.footprint[1] > selected.footprint[0] else 0.0)
    # A facade at a junction may be nearer the crossing than its own frontage.
    for start, end, width in segments:
        if district.distance(centre, start, end) > width * district.HALF_RATIO + frontage_distance_world + district.CLEARANCE_WORLD:
            continue
        heading_degrees = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
        lane_deviation_degrees: float = abs((long_heading_degrees - heading_degrees + QUARTER_TURN_DEGREES) % HALF_TURN_DEGREES - QUARTER_TURN_DEGREES)
        deviation_degrees = min(deviation_degrees, lane_deviation_degrees)
    return deviation_degrees


@pytest.mark.parametrize("arguments", ROUND11_CALLS, ids=("south-city", "north-industry"))
def test_round11_wide_gameplay_lanes_keep_building_density(
    realistic_context: AgentContext, arguments: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    layouts: list[district.Layout] = []
    generate: Any = district.generate

    def record_layout(
        polygon: district.Polygon, buildings: tuple[district.ObjectType, ...], settings: district.Settings,
        streets: tuple[district.Polygon, ...], walls: tuple[district.ObjectType, ...],
        clutter: tuple[district.ObjectType, ...], occupied: tuple[district.Polygon, ...],
        landmark_types: tuple[district.ObjectType, ...],
    ) -> district.Layout:
        layout: district.Layout = generate(polygon, buildings, settings, streets, walls, clutter, occupied,
                                           landmark_types=landmark_types)
        layouts.append(layout)
        return layout

    monkeypatch.setattr(district, "generate", record_layout)
    result: ToolResult = run_tool(realistic_context, "build_district", arguments)
    layout: district.Layout = layouts[0]
    deviations_degrees: list[float] = []
    for placed in layout.placements:
        if placed.role != "buildings":
            continue
        footprint: district.Footprint | None = realistic_context.document.known_footprint(name_crc(placed.type_name))
        assert footprint is not None
        selected: district.ObjectType = district.ObjectType(placed.type_name, footprint)
        deviations_degrees.append(_measure_street_heading_deviation(placed, selected, layout))
    assert sum(value <= STREET_HEADING_TOLERANCE_DEGREES for value in deviations_degrees) / len(deviations_degrees) >= MIN_STREET_ALIGNED_BUILDINGS_SHARE_RATIO
    counts: dict[str, int] = result.data["counts"]
    assert counts["buildings_blocks"] > 0
    assert (
        counts["buildings"] / counts["buildings_blocks"]
        >= MIN_DISTRICT_BUILDINGS_PER_BLOCK
    )
    assert counts["secondary_streets"] > 0
    widths_world: list[float] = result.data["street_widths_world"]
    assert widths_world[:counts["main_streets"]] == (
        [arguments["street_width"]] * counts["main_streets"]
    )
    assert all(
        width < arguments["street_width"]
        for width in widths_world[counts["main_streets"]:]
    )
    assert result.data["effective_min_block_size_world"] > arguments["block_size_range"][0]
    assert "Raised effective minimum" in result.data["hint"]
    # Full calls paint their requested slots, rather than relying on later agent repair.
    assert np.any(realistic_context.document.layers == arguments["street_slot"])
    assert np.any(realistic_context.document.layers == arguments["pavement_slot"])


def test_tall_building_skipped_with_measured_reason(district_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    district_context.game = Mock()
    heights_world: dict[str, float] = {"PROP_BARE": district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD + 1, "PROP_C": district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD}

    def measure(game: object, catalogue: object, name: str) -> placement_tools.ModelExtent:
        height_world: float = heights_world[name]
        return placement_tools.ModelExtent(32.0, 24.0, 0.0, 0.0, height_world, height_world)

    monkeypatch.setattr(placement_tools, "measure_model_extent", measure)
    result: ToolResult = run_tool(district_context, "build_district", {**ARGUMENTS, "area": [list(point) for point in AREA], "building_types": [{"type": name} for name in heights_world]})
    assert result.data["ids"]
    assert "PROP_BARE" not in result.data["per_type_counts"]
    assert result.data["skipped_types"] == [{"name": "PROP_BARE", "reason": "too tall for the game camera: 211.00 world units exceeds cap 210"}]
    before: bytes = district_context.document.preview_bytes
    with pytest.raises(AgentToolError, match="All requested buildings.*PROP_BARE.*211.00.*210"):
        run_tool(district_context, "build_district", {**ARGUMENTS, "area": [list(point) for point in AREA], "building_types": [{"type": "PROP_BARE"}]})
    assert district_context.document.preview_bytes == before


def test_pure_layout_rejects_tall_buildings() -> None:
    tall: district.ObjectType = replace(BUILDING, name="TALL", height_world=district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD + 1)
    with pytest.raises(ValueError, match="too tall for the game camera.*TALL.*cap"):
        district.generate(AREA, (tall,), SETTINGS)
    layout: district.Layout = district.generate(AREA, (BUILDING, tall), SETTINGS)
    assert layout.placements
    assert all(placed.type_name != tall.name for placed in layout.placements)


def test_zero_orientation_variation_aligns_buildings_exactly() -> None:
    layout: district.Layout = district.generate(AREA, (BUILDING,), replace(SETTINGS, orientation_variation=0.0))
    streets: tuple[district.Street, ...] = tuple(district.Street(points, width, True) for points, width in zip(layout.streets, layout.street_widths_world))
    for placed in layout.placements:
        if placed.role == "buildings":
            centre: district.Point = tuple(np.mean(placed.footprint, axis=0))
            assert placed.heading == pytest.approx(district.nearest_street_heading(centre, streets))


def test_stock_dense_city_heights_calibrate_camera_cap() -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: headless.Game = headless.load_game(roots[0])
    heights_world: dict[str, float] = {
        name: placement_tools.measure_model_extent(game.data, game.catalogue, name).size_z_world
        for name in game.catalogue.definitions if name.startswith("PROP_URBAN_")
    }
    assert all(math.isfinite(height) and height >= 0 for height in heights_world.values())
    assert heights_world["PROP_URBAN_CIV_STRUCTURE_D"] > district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD
    placed_building_heights_world: list[float] = []
    for planet in ("MANDALORE", "BESPIN", "CORELLIA"):
        document: MapDocument = MapDocument.from_bytes(game.data.read(f"DATA/ART/MAPS/_MP_LAND_{planet}.TED"), persist_cache=False)
        provider: Any = headless.provider_for(document, game)
        low: district.Point
        high: district.Point
        low, high = document.playable_bounds()
        for placed in document.objects:
            name: str = provider.type_name(placed)
            is_building: bool = name.startswith(("PROP_URBAN_BUILDFACADE_", "PROP_URBAN_CIV_STRUCTURE_", "PROP_URBAN_ALDERAANBUILDING_", "PROP_URBAN_BLOCK_"))
            is_playable: bool = all(low[index] <= placed.position[index] <= high[index] for index in range(district.AREA_DIMENSIONS))
            if is_building and is_playable:
                placed_building_heights_world.append(heights_world[name])
    tallest_world: float = max(placed_building_heights_world)
    assert tallest_world <= district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD <= tallest_world + STOCK_CAMERA_HEIGHT_HEADROOM_WORLD


@pytest.mark.parametrize("arguments", ROUND11_CALLS, ids=("south-city", "north-industry"))
def test_round11_stock_height_filter_preserves_building_fill(realistic_context: AgentContext, arguments: dict[str, Any]) -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: headless.Game = headless.load_game(roots[0])
    realistic_context.game = game
    result: ToolResult = run_tool(realistic_context, "build_district", arguments)
    requested_names: set[str] = {entry["type"] for entry in arguments["building_types"]}
    for name in requested_names & result.data["per_type_counts"].keys():
        height_world: float = placement_tools.measure_model_extent(game.data, game.catalogue, name).size_z_world
        assert height_world <= district.MAX_DISTRICT_BUILDING_HEIGHT_WORLD
    assert result.data["counts"]["buildings"] / result.data["counts"]["buildings_blocks"] >= MIN_DISTRICT_BUILDINGS_PER_BLOCK


@pytest.mark.parametrize("has_skipped_types", (False, True), ids=("density", "skipped-types"))
def test_low_building_fill_reports_a_remedy(
    district_context: AgentContext, has_skipped_types: bool,
) -> None:
    district_context.document.obstacle_footprint = lambda type_crc: (
        BUILDING.footprint
        if type_crc == name_crc(BUILDING.name) and not has_skipped_types
        else None
    )
    result: ToolResult = run_tool(district_context, "build_district", {
        **ARGUMENTS,
        "area": [list(point) for point in AREA],
        "density": 1.0 if has_skipped_types else 0.0,
        "clutter_types": [{"type": "PROP_BARE"}],
    })
    hint: str = result.data["hint"]
    assert "Low building fill" in hint
    assert ("skipped types" if has_skipped_types else "density") in hint
    assert ("resolved footprints" if has_skipped_types else "increase density") in hint


def test_street_paint_uses_each_lanes_width() -> None:
    main_width_world: float = ROUND11_CALLS[0]["street_width"]
    secondary_width_world: float = district.secondary_street_width(
        replace(SETTINGS, street_width=main_width_world)
    )
    lane_x_world: float = FIXTURE_SIDE_WORLD * district.HALF_RATIO
    lane: district.Polygon = ((lane_x_world, 0.0), (lane_x_world, FIXTURE_SIDE_WORLD))
    shape: tuple[int, int] = (FIXTURE_SIDE_VERTICES, FIXTURE_SIDE_VERTICES)
    main: district.Layout = district.Layout((lane,), (), (), 1, (main_width_world,))
    secondary: district.Layout = replace(main, street_widths_world=(secondary_width_world,))
    main_paint: np.ndarray = _street_plane(main, shape)
    secondary_paint: np.ndarray = _street_plane(secondary, shape)
    assert np.all(main_paint[secondary_paint])
    assert np.any(main_paint & ~secondary_paint)
    assert np.any(secondary_paint)


REFUSAL_AREA: district.Polygon = (
    (200.0, 200.0), (1000.0, 200.0), (1000.0, 1000.0), (200.0, 1000.0),
)
REFUSAL_LANE: district.Polygon = ((200.0, 600.0), (1000.0, 600.0))
BLOCKING_POSITIONS: list[list[float]] = [[600.0, 600.0], [700.0, 600.0], [50.0, 50.0]]
UNKNOWN_OBJECT_ID = 999999


@pytest.mark.parametrize("overshoot_world", (0.0, STREET_ENDPOINT_TOLERANCE_WORLD))
def test_boundary_street_endpoints_are_clipped(
    district_context: AgentContext, overshoot_world: float,
) -> None:
    lane: list[list[float]] = [
        [REFUSAL_LANE[0][0] - overshoot_world, REFUSAL_LANE[0][1]],
        [REFUSAL_LANE[-1][0] + overshoot_world, REFUSAL_LANE[-1][1]],
    ]
    result: ToolResult = run_tool(district_context, "build_district", {
        **ARGUMENTS, "area": [list(point) for point in REFUSAL_AREA], "streets": [lane],
    })
    assert result.data["streets"][0] == REFUSAL_LANE
    assert len(result.data["clipped_streets"]) == len(lane)
    assert "street[0] point[0] clipped" in result.summary
    assert "street[0] point[1] clipped" in result.summary


def test_outside_street_refusal_identifies_point(district_context: AgentContext) -> None:
    outside_x_world: float = REFUSAL_LANE[-1][0] + STREET_ENDPOINT_TOLERANCE_WORLD + 1
    before: bytes = district_context.document.preview_bytes
    with pytest.raises(AgentToolError) as refusal:
        run_tool(district_context, "build_district", {
            **ARGUMENTS, "area": [list(point) for point in REFUSAL_AREA],
            "streets": [[list(REFUSAL_LANE[0]), [outside_x_world, REFUSAL_LANE[-1][1]]]],
        })
    message: str = str(refusal.value)
    assert "street[0] point[1]" in message
    assert "point (1006, 600)" in message
    assert "6 world units outside" in message
    assert "nearest boundary point (1000, 600)" in message
    assert district_context.document.preview_bytes == before
    assert district_context.document.history.entries() == ((), ())


def test_concave_street_refusal_identifies_outside_segment(district_context: AgentContext) -> None:
    area: list[list[float]] = [
        [200.0, 200.0], [1000.0, 200.0], [1000.0, 1000.0],
        [700.0, 1000.0], [700.0, 400.0], [500.0, 400.0],
        [500.0, 1000.0], [200.0, 1000.0],
    ]
    with pytest.raises(AgentToolError) as refusal:
        run_tool(district_context, "build_district", {
            **ARGUMENTS, "area": area, "streets": [[[300.0, 600.0], [900.0, 600.0]]],
        })
    message: str = str(refusal.value)
    assert "street[0] segment[0]" in message
    assert "point (600, 600)" in message
    assert "100 world units outside" in message
    assert "nearest boundary point" in message


@pytest.fixture
def blocking_context(district_context: AgentContext) -> tuple[AgentContext, list[int]]:
    result: ToolResult = run_tool(district_context, "place_objects", {
        "type": BUILDING.name, "positions": BLOCKING_POSITIONS,
    })
    ids: list[int] = result.data["ids"]
    return district_context, ids


def test_blocker_refusal_lists_objects_and_remedies(
    blocking_context: tuple[AgentContext, list[int]],
) -> None:
    context: AgentContext
    ids: list[int]
    context, ids = blocking_context
    before: bytes = context.document.preview_bytes
    with pytest.raises(AgentToolError) as refusal:
        run_tool(context, "build_district", {
            **ARGUMENTS, "area": [list(point) for point in REFUSAL_AREA],
            "streets": [[list(point) for point in REFUSAL_LANE]],
        })
    message: str = str(refusal.value)
    for object_id, position in zip(ids[:-1], BLOCKING_POSITIONS):
        assert f"id {object_id}, type {BUILDING.name}" in message
        assert f"position {tuple(round(value) for value in (*position, 0))}" in message
    assert "street indices [0" in message
    assert "edit_objects" in message and "clear_blocking_ids" in message
    assert context.document.preview_bytes == before


def test_clear_blockers_is_exact_and_undoes_with_build(
    blocking_context: tuple[AgentContext, list[int]],
) -> None:
    context: AgentContext
    ids: list[int]
    context, ids = blocking_context
    document: MapDocument = context.document
    before: bytes = document.preview_bytes
    history_before: tuple[tuple[str, ...], tuple[str, ...]] = document.history.entries()
    survivor: Any = document.object(ids[-1])
    result: ToolResult = run_tool(context, "build_district", {
        **ARGUMENTS, "area": [list(point) for point in REFUSAL_AREA],
        "streets": [[list(point) for point in REFUSAL_LANE]], "clear_blocking_ids": ids[:-1],
    })
    existing_ids: set[int] = {placed.objectid for placed in document.objects}
    assert not set(ids[:-1]) & existing_ids
    assert document.object(ids[-1]) == survivor
    assert result.data["cleared_blocking_ids"] == ids[:-1]
    assert result.data["ids"]
    assert document.history.entries() == (history_before[0] + ("Agent: Build district",), ())
    built: bytes = document.preview_bytes
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == built


@pytest.mark.parametrize("invalid_kind", ("unknown", "non-blocking", "partial", "late-paint"))
def test_clear_blockers_refusals_are_atomic(
    blocking_context: tuple[AgentContext, list[int]], invalid_kind: str,
) -> None:
    context: AgentContext
    ids: list[int]
    context, ids = blocking_context
    clear_ids: list[int] = ids[:-1]
    overrides: dict[str, Any] = {}
    message = "texture slot"
    if invalid_kind == "unknown":
        clear_ids = [ids[0], UNKNOWN_OBJECT_ID]
        message = f"not found.*{UNKNOWN_OBJECT_ID}"
    elif invalid_kind == "non-blocking":
        clear_ids = ids
        message = f"not blocking.*{ids[-1]}"
    elif invalid_kind == "partial":
        clear_ids = ids[:1]
        message = f"id {ids[1]}"
    else:
        overrides["street_slot"] = UNKNOWN_OBJECT_ID
    before: bytes = context.document.preview_bytes
    history_before: tuple[tuple[str, ...], tuple[str, ...]] = context.document.history.entries()
    with pytest.raises(AgentToolError, match=message):
        run_tool(context, "build_district", {
            **ARGUMENTS, "area": [list(point) for point in REFUSAL_AREA],
            "streets": [[list(point) for point in REFUSAL_LANE]],
            "clear_blocking_ids": clear_ids, **overrides,
        })
    assert context.document.preview_bytes == before
    assert context.document.history.entries() == history_before


def test_blocker_diagnostics_are_capped(district_context: AgentContext) -> None:
    result: ToolResult = run_tool(district_context, "place_objects", {
        "type": BUILDING.name,
        "positions": [BLOCKING_POSITIONS[0]] * (MAX_REPORTED_BLOCKING_OBJECTS + 1),
    })
    ids: list[int] = result.data["ids"]
    with pytest.raises(AgentToolError) as refusal:
        run_tool(district_context, "build_district", {
            **ARGUMENTS, "area": [list(point) for point in REFUSAL_AREA],
            "streets": [[list(point) for point in REFUSAL_LANE]],
        })
    message: str = str(refusal.value)
    assert f"showing up to {MAX_REPORTED_BLOCKING_OBJECTS}" in message
    assert message.count(", type ") == MAX_REPORTED_BLOCKING_OBJECTS
    assert f"id {ids[-1]}," not in message


def test_district_warns_for_round13_outline_but_not_bays(realistic_context: AgentContext) -> None:
    result: ToolResult = run_tool(realistic_context, "build_district", {
        "area": [list(point) for point in ROUND13_AREA],
        "building_types": [{"type": ROUND10_BUILDINGS[0].name}],
        "density": 0.0,
    })
    warnings: list[str] = result.data["warnings"]
    assert any("large convex blob" in warning for warning in warnings)
    assert any("significant notches" in warning and "bays and spurs" in warning for warning in warnings)
    assert not any("notches" in warning for warning in _district_shape_warnings(realistic_context.document, BAY_AREA))
    assert not any("notches" in warning for warning in _district_shape_warnings(realistic_context.document, tuple(reversed(BAY_AREA))))


def test_edge_blocks_and_open_yards_share_the_pavement_plate(district_context: AgentContext) -> None:
    layout: district.Layout = district.generate(AREA, (BUILDING,), SETTINGS)
    pavement: np.ndarray
    fringe: np.ndarray
    pavement, fringe = _plan_pavement(district_context.document, AREA, SETTINGS.seed)
    for block in layout.blocks:
        cells: np.ndarray = masking.polygon_plane(block.polygon, pavement.shape)
        assert pavement[cells].all()
    assert fringe.any()


@pytest.mark.parametrize("size,is_facade", [
    ((120.0, 30.0), True), ((30.0, 120.0), True),
    ((120.0, 60.0), True), ((119.0, 60.0), False), ((80.0, 80.0), False),
])
def test_facade_classification_uses_geometry(size: tuple[float, float], is_facade: bool) -> None:
    building: district.ObjectType = district.ObjectType("MOD_SHOP", (*size, 0.0, 0.0))
    assert district.is_facade(building) is is_facade


@pytest.mark.parametrize("street_y_world", [0.0, 500.0])
@pytest.mark.parametrize("long_axis_y", [False, True])
def test_facade_frontages_meet_edge_to_edge_and_face_street(street_y_world: float, long_axis_y: bool) -> None:
    footprint: district.Footprint = (30.0, 120.0, -5.0, -10.0) if long_axis_y else (120.0, 30.0, -5.0, -10.0)
    facade: district.ObjectType = district.ObjectType("MOD_SHOP", footprint)
    alternate: district.ObjectType = replace(facade, name="MOD_SHOP_ALTERNATE")
    interior: district.ObjectType = district.ObjectType("MOD_HOUSE", (80.0, 80.0, -40.0, -40.0))
    polygon: district.Polygon = ((0.0, 0.0), (1000.0, 0.0), (1000.0, 500.0), (0.0, 500.0))
    street: district.Street = district.Street(((0.0, street_y_world), (1000.0, street_y_world)), 40.0, True)
    block: district.Block = district.Block(polygon, "buildings", 0.0)
    character: district.BlockCharacter = district.BlockCharacter(interior, None, 1.0, False)
    placements: list[district.Placement] = district._populate_frontages(
        block, polygon, (street,), (facade, alternate, interior),
        district.Settings(density=1.0, edge_raggedness=0.0), random.Random(16), [], character,
    )
    assert len(placements) >= 7
    ordered: list[district.Placement] = sorted(placements, key=lambda placed: district.bounds(placed.footprint)[0])
    for placed in ordered:
        assert placed.type_name in (facade.name, alternate.name)
        lower_x: float
        lower_y: float
        upper_x: float
        upper_y: float
        lower_x, lower_y, upper_x, upper_y = district.bounds(placed.footprint)
        assert upper_x - lower_x == pytest.approx(120.0)
        setback_world: float = lower_y - street_y_world if street_y_world == 0 else street_y_world - upper_y
        assert setback_world == pytest.approx(street.width_world * district.HALF_RATIO + district.FACADE_SETBACK_WORLD)
        angle: float = math.radians(placed.heading)
        front: np.ndarray = np.array((-math.cos(angle), -math.sin(angle))) if long_axis_y else np.array((math.sin(angle), -math.cos(angle)))
        centre: np.ndarray = np.mean(placed.footprint, axis=0)
        assert np.dot(front, np.array((centre[0], street_y_world)) - centre) > 0
    for first, second in itertools.pairwise(ordered):
        gap_world: float = district.bounds(second.footprint)[0] - district.bounds(first.footprint)[2]
        assert district.FACADE_GAP_RANGE_WORLD[0] - district.GEOMETRY_EPSILON_WORLD <= gap_world <= district.FACADE_GAP_RANGE_WORLD[1] + district.GEOMETRY_EPSILON_WORLD


def test_no_facade_palette_warns_with_catalogue_footprints(realistic_context: AgentContext) -> None:
    result: ToolResult = run_tool(realistic_context, "build_district", {
        "area": [list(point) for point in AREA], "building_types": [{"type": "PROP_URBAN_CIV_STRUCTURE_A"}], "density": 0.0,
    })
    warning: str = next(warning for warning in result.data["warnings"] if "No facade" in warning)
    assert "Shipped city streets are lined with facades" in warning
    assert "PROP_URBAN_BUILDFACADE_A (131.61 x 48.40 world units)" in warning


def test_omitted_buildings_use_fake_catalogue_facades_and_one_interior(realistic_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    generate: Mock = Mock(wraps=district.generate)
    monkeypatch.setattr(district, "generate", generate)
    result: ToolResult = run_tool(realistic_context, "build_district", {"area": [list(point) for point in AREA], "density": 0.0})
    buildings: tuple[district.ObjectType, ...] = generate.call_args.args[1]
    expected_facades: set[str] = {
        name for name, size in {**REAL_BUILDING_SIZES_WORLD, **ROUND11_SIZES_WORLD, **{entry.name: entry.footprint[:2] for entry in ROUND10_BUILDINGS}}.items()
        if size is not None and any(part in name for part in ("BUILD", "FACADE", "STRUCTURE"))
        and max(size) / min(size) >= district.FACADE_MIN_WIDTH_DEPTH_RATIO
    }
    assert {entry.name for entry in buildings if district.is_facade(entry)} == expected_facades
    assert sum(not district.is_facade(entry) for entry in buildings) == 1
    assert not any("No facade" in warning for warning in result.data["warnings"])


def _measure_available_frontage_world(layout: district.Layout, facade_depth_world: float) -> float:
    network: tuple[district.Street, ...] = tuple(district.Street(points, width, True) for points, width in zip(layout.streets, layout.street_widths_world))
    available_world = 0.0
    for block in layout.blocks:
        if block.use != "buildings":
            continue
        runs: tuple[district.Street, ...] = tuple(run for street in network for run in district.clip_street_runs(block.polygon, street))
        run: district.Street
        side: float
        for run, side in itertools.product(runs, (-1.0, 1.0)):
            start: district.Point
            end: district.Point
            start, end = run.points
            length_world: float = math.dist(start, end)
            direction: np.ndarray = np.subtract(end, start) / length_world
            normal: np.ndarray = np.array((-direction[1], direction[0])) * side
            cell_count: int = math.ceil(length_world / SAMPLE_SPACING_WORLD)
            cell_width_world: float = length_world / cell_count
            footprint: district.Footprint = (cell_width_world, facade_depth_world, -cell_width_world * district.HALF_RATIO, -facade_depth_world * district.HALF_RATIO)
            heading_degrees: float = math.degrees(math.atan2(direction[1], direction[0]))
            setback_world: float = (run.width_world + facade_depth_world) * district.HALF_RATIO + district.FACADE_SETBACK_WORLD
            for index in range(cell_count):
                # Sample an independent thin frontage strip, without placement occupancy.
                centre: district.Point = tuple(np.asarray(start) + direction * (index + district.HALF_RATIO) * cell_width_world + normal * setback_world)
                rectangle: district.Polygon = district.rectangle(centre, heading_degrees, footprint)
                is_buildable: bool = district.contains_rectangle(block.polygon, rectangle) and not any(district.crosses_street(rectangle, street.points, street.width_world) for street in network)
                available_world += cell_width_world if is_buildable else 0.0
    return available_world


def test_urban_r16_street_envelope_replay_covers_frontage_with_facades(realistic_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    # Read-only r16 dominant asphalt bounds and the two broad corridor centre lines,
    # embedded because worker tests must never depend on an external scratch map.
    replay_area: district.Polygon = ((880.0, 3200.0), (4300.0, 3200.0), (4300.0, 4420.0), (880.0, 4420.0))
    replay_streets: tuple[district.Polygon, ...] = (
        ((980.0, 3660.0), (4260.0, 3660.0)),
        ((2940.0, 3200.0), (2940.0, 4420.0)),
    )
    generate_layout: Any = district.generate
    generate: Mock = Mock(wraps=generate_layout)
    monkeypatch.setattr(district, "generate", generate)
    run_tool(realistic_context, "build_district", {
        "area": [list(point) for point in replay_area], "streets": [[list(point) for point in street] for street in replay_streets],
        "building_types": [{"type": "PROP_URBAN_BUILDFACADE_A"}, {"type": "PROP_URBAN_CIV_STRUCTURE_E"}],
        "block_size_range": [460.0, 700.0], "street_width": 160.0,
        "density": 0.9, "edge_raggedness": 0.0, "seed": 16,
        # The replay pins r16's facade fill; a plaza block reshuffles the shared building draws of later blocks.
        "landmark_block": False,
    })
    palette: tuple[district.ObjectType, ...] = generate.call_args.args[1]
    layout: district.Layout = generate_layout(*generate.call_args.args)
    facades: dict[str, district.ObjectType] = {entry.name: entry for entry in palette if district.is_facade(entry)}
    facade_length_world = 0.0
    facade_depth_world: float = max(min(entry.footprint[:2]) for entry in facades.values())
    segments: list[tuple[district.Point, district.Point, float]] = [
        (start, end, width) for street, width in zip(layout.streets, layout.street_widths_world)
        for start, end in itertools.pairwise(street)
    ]
    frontage_length_world: float = _measure_available_frontage_world(layout, facade_depth_world)
    start: district.Point
    end: district.Point
    width: float
    for placed in layout.placements:
        if placed.type_name not in facades:
            continue
        centre: district.Point = tuple(np.mean(placed.footprint, axis=0))
        start, end, width = min(segments, key=lambda segment: district.distance(centre, segment[0], segment[1]))
        depth_world: float = min(facades[placed.type_name].footprint[:2])
        if district.distance(centre, start, end) > (width + depth_world) * district.HALF_RATIO + district.FACADE_SETBACK_WORLD + district.CLEARANCE_WORLD:
            continue
        facade_length_world += max(facades[placed.type_name].footprint[:2])
    assert frontage_length_world > 0
    assert facade_length_world / frontage_length_world >= MIN_FACADE_FRONTAGE_COVERAGE_RATIO


def test_supplied_lane_through_block_has_facades_on_both_sides() -> None:
    polygon: district.Polygon = ((0.0, 0.0), (1000.0, 0.0), (1000.0, 500.0), (0.0, 500.0))
    street: district.Street = district.Street(((-100.0, 250.0), (1100.0, 250.0)), 40.0, True)
    facade: district.ObjectType = district.ObjectType("MOD_SHOP", (120.0, 30.0, -60.0, -15.0))
    block: district.Block = district.Block(polygon, "buildings", 0.0)
    character: district.BlockCharacter = district.BlockCharacter(facade, None, 1.0, False)
    placements: list[district.Placement] = district._populate_frontages(
        block, polygon, (street,), (facade, replace(facade, name="MOD_SHOP_ALTERNATE")), district.Settings(density=1.0, edge_raggedness=0.0),
        random.Random(16), [], character,
    )
    centres_y_world: list[float] = [float(np.mean(placed.footprint, axis=0)[1]) for placed in placements]
    assert sum(value < 250.0 for value in centres_y_world) >= 7
    assert sum(value > 250.0 for value in centres_y_world) >= 7


def test_clipped_street_frontages_do_not_bridge_concave_gaps() -> None:
    polygon: district.Polygon = ((0.0, 0.0), (300.0, 0.0), (300.0, 300.0), (200.0, 300.0), (200.0, 100.0), (100.0, 100.0), (100.0, 300.0), (0.0, 300.0))
    street: district.Street = district.Street(((-100.0, 200.0), (400.0, 200.0)), 40.0, True)
    runs: tuple[district.Street, ...] = district.clip_street_runs(polygon, street)
    assert tuple(run.points for run in runs) == (((0.0, 200.0), (100.0, 200.0)), ((200.0, 200.0), (300.0, 200.0)))


def test_stock_default_uses_visual_facade_geometry_from_fake_catalogue(realistic_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    game: Mock = Mock()
    game.mod = None
    game.catalogue.categories = {choice.name: "Prop" for choice in realistic_context.provider.choices()}
    realistic_context.game = game
    extents: dict[str, placement_tools.ModelExtent] = {
        "PROP_URBAN_BUILDFACADE_A": placement_tools.ModelExtent(131.6, 48.4, 0.0, 0.0, 100.0, 100.0),
        "PROP_URBAN_BUILDFACADE_B": placement_tools.ModelExtent(161.7, 150.6, 0.0, 0.0, SKYLINE_FACADE_HEIGHT_WORLD * district.MAX_INTERIOR_FACADE_HEIGHT_RATIO, SKYLINE_FACADE_HEIGHT_WORLD * district.MAX_INTERIOR_FACADE_HEIGHT_RATIO),
        "PROP_URBAN_BUILDFACADE_C": placement_tools.ModelExtent(157.4, 71.7, 0.0, 0.0, 100.0, 100.0),
    }

    def measure(game_data: object, catalogue: object, name: str) -> placement_tools.ModelExtent:
        if name not in extents:
            raise ValueError("Fake catalogue has no model for " + name)
        return extents[name]

    monkeypatch.setattr(placement_tools, "measure_model_extent", measure)
    generate: Mock = Mock(wraps=district.generate)
    monkeypatch.setattr(district, "generate", generate)
    run_tool(realistic_context, "build_district", {"area": [list(point) for point in AREA], "density": 0.0})
    buildings: tuple[district.ObjectType, ...] = generate.call_args.args[1]
    assert {entry.name for entry in buildings} == set(extents)
    facade_names: set[str] = {entry.name for entry in buildings if district.is_facade(entry)}
    assert facade_names == {"PROP_URBAN_BUILDFACADE_A", "PROP_URBAN_BUILDFACADE_C"}
    facade_c: district.ObjectType = next(entry for entry in buildings if entry.name.endswith("BUILDFACADE_C"))
    assert facade_c.footprint == pytest.approx((71.7, 157.4, -35.85, -78.7))


def test_largest_interior_stays_capped_beside_facade_rows() -> None:
    facade: district.ObjectType = district.ObjectType("MOD_SHOP", (120.0, 30.0, -60.0, -15.0))
    interior: district.ObjectType = district.ObjectType("MOD_HOUSE", (100.0, 100.0, -50.0, -50.0))
    layout: district.Layout = district.generate(CHARACTER_AREA, (facade, interior), district.Settings(density=1.0, edge_raggedness=0.0, seed=16))
    for block in layout.blocks:
        interior_count: int = sum(placed.type_name == interior.name and district.contains_rectangle(block.polygon, placed.footprint) for placed in layout.placements)
        assert interior_count <= district.LARGEST_TYPE_CAP_PER_BLOCK


@pytest.mark.parametrize("seed", range(EDGE_TEST_SEEDS))
def test_generated_streets_follow_axes_even_with_legacy_variation(seed: int) -> None:
    layout: district.Layout = district.generate(
        AREA, (BUILDING,), replace(SETTINGS, seed=seed, orientation_variation=district.MAX_ORIENTATION_VARIATION_DEGREES),
    )
    assert layout.streets
    assert all(
        district.is_axis_aligned(start, end)
        for street in layout.streets for start, end in itertools.pairwise(street)
    )


def test_default_pavement_plate_has_no_street_paint(district_context: AgentContext) -> None:
    layout: district.Layout = district.generate(AREA, (BUILDING,), SETTINGS)
    run_tool(district_context, "build_district", {**ARGUMENTS, "area": [list(point) for point in AREA], "pavement_slot": 1})
    layers: np.ndarray = district_context.document.layers
    assert set(np.unique(layers)) == {0, 1}
    interior_count = 0
    for block in layout.blocks:
        if not block.touches_boundary:
            cells: np.ndarray = masking.polygon_plane(block.polygon, layers.shape)
            assert np.all(layers[cells] == 1)
            interior_count += 1
    assert interior_count > 0
    corridor: np.ndarray = _street_plane(layout, layers.shape) & masking.polygon_plane(AREA, layers.shape)
    assert np.all(layers[corridor] == 1)


def test_pavement_leaves_cliffs_it_does_not_level(tmp_path: Path) -> None:
    """Urban replay: the walled district paved 424 steep cells it never levelled, 0.019 of Mandalore's rock share."""
    heights: np.ndarray = np.zeros((FIXTURE_SIDE_VERTICES, FIXTURE_SIDE_VERTICES), dtype=np.int16)
    heights[:, CLIFF_COLUMNS] = np.arange(1, CLIFF_COLUMNS.stop - CLIFF_COLUMNS.start + 1) * CLIFF_STEP_RAW_UNITS
    heights[:, CLIFF_COLUMNS.stop:] = heights[:, CLIFF_COLUMNS.stop - 1:CLIFF_COLUMNS.stop]
    document: MapDocument = make_editable_map(tmp_path, heights)
    document.obstacle_footprint = lambda type_crc: BUILDING.footprint
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    before: np.ndarray = document.heights.copy()
    run_tool(context, "build_district", {**ARGUMENTS, "area": [list(point) for point in AREA], "pavement_slot": 1})
    cliff: np.ndarray = ((slope_rule.slope_plane(before) >= reference.STEEP_SLOPE_MIN_DEGREES)
                         & (document.heights == before) & masking.polygon_plane(AREA, before.shape))
    assert cliff.any(), "the fixture must put unlevelled cliff inside the district"
    assert not np.any(document.layers[cliff] == 1)


@pytest.mark.parametrize("paint_streets", (False, True))
def test_diagonal_street_warns_and_retains_pavement(
    district_context: AgentContext, monkeypatch: pytest.MonkeyPatch, paint_streets: bool,
) -> None:
    lane: district.Polygon = (PAINT_LANE_START_WORLD, PAINT_LANE_END_WORLD)
    layout: district.Layout = district.Layout((lane,), (), (), 1, (WIDE_STREET_WORLD,))
    monkeypatch.setattr(district, "generate", Mock(return_value=layout))
    result: ToolResult = run_tool(district_context, "build_district", {
        **ARGUMENTS, "area": [list(point) for point in AREA], "streets": [[list(point) for point in lane]], "pavement_slot": 1,
        **({"street_slot": 2} if paint_streets else {}),
    })
    warning: str = next(warning for warning in result.data["warnings"] if "stair-step" in warning)
    assert "Street indices [0]" in warning
    assert f"{GRID_SPACING_WORLD:g}-unit terrain grid" in warning
    assert f"{district.STREET_AXIS_TOLERANCE_DEGREES:g} degrees" in warning
    painted: np.ndarray = _street_plane(layout, district_context.document.layers.shape)
    assert np.all(district_context.document.layers[painted] == 1)
    assert not np.any(district_context.document.layers == 2)


@pytest.mark.parametrize("vertical", (False, True))
def test_axis_street_paint_rows_and_columns_are_contiguous(vertical: bool) -> None:
    lane: district.Polygon = (
        PAINT_LANE_START_WORLD,
        (PAINT_LANE_START_WORLD[0], PAINT_LANE_END_WORLD[1]) if vertical
        else (PAINT_LANE_END_WORLD[0], PAINT_LANE_START_WORLD[1]),
    )
    layout: district.Layout = district.Layout((lane,), (), (), 1, (WIDE_STREET_WORLD,))
    painted: np.ndarray = _street_plane(layout, (FIXTURE_SIDE_VERTICES, FIXTURE_SIDE_VERTICES), axis_only=True)
    assert painted.any()
    for lines in (painted, painted.T):
        for line in lines:
            indices: np.ndarray = np.flatnonzero(line)
            assert not len(indices) or np.all(np.diff(indices) == 1)


def test_interior_height_filter_reports_measured_skyline_limit(
    realistic_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    game: Mock = Mock()
    game.catalogue.categories = {}
    realistic_context.game = game
    facade_height_world: float = SKYLINE_FACADE_HEIGHT_WORLD
    limit_world: float = facade_height_world * district.MAX_INTERIOR_FACADE_HEIGHT_RATIO
    heights: dict[str, float] = {
        "PROP_URBAN_BUILDFACADE_A": facade_height_world,
        "PROP_URBAN_CIV_STRUCTURE_A": limit_world,
        "PROP_URBAN_CIV_STRUCTURE_E": limit_world + 1,
    }
    def measure(game_data: object, catalogue: object, name: str) -> placement_tools.ModelExtent:
        width_world: float
        depth_world: float
        width_world, depth_world = REAL_BUILDING_SIZES_WORLD.get(name) or SKYLINE_FALLBACK_SIZE_WORLD
        return placement_tools.ModelExtent(width_world, depth_world, 0.0, 0.0, heights[name], heights[name])
    monkeypatch.setattr(placement_tools, "measure_model_extent", measure)
    generate: Mock = Mock(wraps=district.generate)
    monkeypatch.setattr(district, "generate", generate)
    result: ToolResult = run_tool(realistic_context, "build_district", {
        "area": [list(point) for point in AREA], "building_types": [{"type": name} for name in heights], "density": 0.0,
    })
    assert {entry.name for entry in generate.call_args.args[1]} == set(heights) - {"PROP_URBAN_CIV_STRUCTURE_E"}
    reason: str = next(entry["reason"] for entry in result.data["skipped_types"] if entry["name"] == "PROP_URBAN_CIV_STRUCTURE_E")
    assert f"{limit_world + 1:.2f}" in reason and f"{limit_world:.2f}" in reason and "tallest facade" in reason
    facade: district.ObjectType = district.ObjectType("FACADE", SKYLINE_FACADE_FOOTPRINT_WORLD, height_world=facade_height_world)
    tower: district.ObjectType = replace(BUILDING, name="TOWER", height_world=facade_height_world + 1)
    layout: district.Layout = district.generate(AREA, (facade, tower), SETTINGS)
    assert all(placed.type_name != tower.name for placed in layout.placements)



def test_unsplit_boundary_yard_keeps_uniform_pavement_core(
    district_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    block: district.Block = district.Block(AREA, "yard", 0.0, touches_boundary=True)
    layout: district.Layout = district.Layout(
        (), (block,), (), effective_min_block_size_world=SETTINGS.block_size[0],
    )
    monkeypatch.setattr(district, "generate", Mock(return_value=layout))
    run_tool(district_context, "build_district", {
        **ARGUMENTS, "area": [list(point) for point in AREA], "pavement_slot": 1,
    })
    interior: np.ndarray = masking.polygon_plane(AREA, district_context.document.layers.shape)
    assert interior.any()
    assert np.all(district_context.document.layers[interior] == 1)


def test_r19_replay_frontage_coverage_and_warnings(realistic_context: AgentContext) -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    realistic_context.game = headless.load_game(roots[0])
    calls: list[dict[str, Any]] = json.loads((Path(__file__).parent / "fixtures/r19_calls.json").read_text(encoding="utf-8"))
    result: ToolResult | None = None
    for call_index, call in enumerate(calls):
        arguments: dict[str, Any] = call["arguments"].copy()
        # These are editing iterations; their session-local object ids were not preserved.
        arguments.pop("clear_blocking_ids", None)
        if call_index == REJECTED_R19_CALL_INDEX:
            with pytest.raises(AgentToolError, match="24 world units outside"):
                run_tool(realistic_context, call["tool"], arguments)
            continue
        if call["tool"] == "build_district":
            # Pad refusal has its own replay; keep these historical calls focused on frontage.
            arguments.pop("foundation_height", None)
        current: ToolResult = run_tool(realistic_context, call["tool"], arguments)
        if call["tool"] == "build_district":
            result = current
            assert realistic_context.document.undo()
    assert result is not None
    assert 0 < result.data["counts"]["frontage_coverage_ratio"] <= 1
    assert result.data["district_measurements"]["longest_same_type_run_count"] <= district.MAX_SAME_BUILDING_RUN_COUNT
    coverage: list[dict[str, Any]] = result.data["frontage_coverage"]
    assert len(coverage) == result.data["counts"]["buildings_blocks"]
    for entry in coverage:
        if entry["frontage_gap_ratio"] > district.MAX_FRONTAGE_GAP_RATIO:
            # This replay requests only long halfwalls; short residual gaps must be actionable.
            assert any(f"Block {entry['block_index']} frontage_gap_ratio" in warning for warning in result.data["warnings"])
        if entry["frontage_coverage_ratio"] < district.MIN_FRONTAGE_COVERAGE_RATIO:
            assert any(f"Buildings block {entry['block_index']} frontage coverage" in warning for warning in result.data["warnings"])
    assert result.data["rejected_placements"]["street_corridor"] > 0
    assert result.data["rejected_placements"]["boundary_setback"] > 0


def test_blocked_frontage_reports_actual_zero_coverage(realistic_context: AgentContext) -> None:
    result: ToolResult = run_tool(realistic_context, "build_district", {
        "area": [list(point) for point in AREA], "building_types": [{"type": "PROP_URBAN_BUILDFACADE_A"}],
        "density": 0.0,
    })
    assert result.data["counts"]["frontage_coverage_ratio"] == 0.0
    assert any("frontage coverage 0.0% is below" in warning for warning in result.data["warnings"])

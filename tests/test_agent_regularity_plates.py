"""Rectangular plates and patches, plate slope exemption and edge-overhanging props on synthetic documents."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tededit import placement_tools, shaping
from tededit.agent.authoring import sites
from tededit.agent import regularity, tools_paint
from tededit.document import MapDocument
from tededit.model import ObjectInfo

CELL_WORLD_UNITS = regularity.GRID_SPACING_WORLD_UNITS
# Shipped Tatooine's 3720 world-unit side, the size of an earlier run desert.
DESERT_SIDE_VERTICES = 187
SMALL_SIDE_VERTICES = 101
R25_FIXTURE = Path(__file__).parent / "fixtures" / "r25_base_plate_outlines.json"
CLEARING_RADII_WORLD_UNITS = (430.0, 600.0)
CLEARING_SEEDS = range(12)
SQUARE_CORNER_CELL = 20
SQUARE_SIDE_CELLS = 40
CLEARING_CENTRE_WORLD_UNITS = (1000.0, 1000.0)
CLEARING_RADIUS_WORLD_UNITS = 420.0
CUT_START_CELL = 30
CUT_END_CELL = 70
SLOPE_DEGREES = 30.0
PROP_SIZE_WORLD_UNITS = 200.0
ROTATED_HEADING_DEGREES = 90.0
HALF_RATIO = 0.5
TERRAIN_SIDE_COUNT = 4


def make_document(side: int, layer_names: tuple[str, ...] = ("W_Sand00", "W_Dirt00")) -> MapDocument:
    extent: float = (side - 1) * CELL_WORLD_UNITS
    return cast(MapDocument, SimpleNamespace(kind="land", heights=np.zeros((side, side)), height_scale=1.0,
        layers=np.zeros((side, side), dtype=np.uint8), layer_names=layer_names, objects=(),
        sidecar=SimpleNamespace(extra=()), playable_bounds=lambda: ((0.0, 0.0), (extent, extent)),
        placement_bounds=lambda: (0.0, extent, 0.0, extent)))


def record_plates(document: MapDocument, outlines: list[list[list[float]]]) -> None:
    document.sidecar = SimpleNamespace(extra=((regularity.BASE_PLATE_AREAS_KEY, json.dumps(outlines)),))


def kind_findings(document: MapDocument, kind: str) -> list[regularity.Finding]:
    return [item for item in regularity.find_regular_shapes(document)["findings"] if item["kind"] == kind]


def test_plate_key_matches_the_writer() -> None:
    assert regularity.BASE_PLATE_AREAS_KEY == tools_paint.BASE_PLATE_AREAS_KEY


def test_round_25_plate_outlines_are_rectangular_patches() -> None:
    outlines: list[list[list[float]]] = json.loads(R25_FIXTURE.read_text(encoding="utf-8"))["clearing_outlines"]
    document: MapDocument = make_document(DESERT_SIDE_VERTICES)
    record_plates(document, outlines)
    findings: list[regularity.Finding] = kind_findings(document, "rectangular_patch")
    assert len(findings) == len(outlines)
    assert all(item["layer"] == "base_plates" and item["hint"] == regularity.RECTANGULAR_PATCH_HINT for item in findings)


@pytest.mark.parametrize("radius_world_units", CLEARING_RADII_WORLD_UNITS)
def test_lobed_clearings_are_not_rectangular(radius_world_units: float) -> None:
    document: MapDocument = make_document(DESERT_SIDE_VERTICES)
    middle_world: float = (DESERT_SIDE_VERTICES - 1) * CELL_WORLD_UNITS * HALF_RATIO
    centre: tuple[float, float] = (middle_world, middle_world)
    record_plates(document, [[list(point) for point in sites.plan_clearing_outline(centre, radius_world_units, seed)]
                             for seed in CLEARING_SEEDS])
    assert not kind_findings(document, "rectangular_patch")


def test_plate_inside_a_recorded_district_is_exempt() -> None:
    outlines: list[list[list[float]]] = json.loads(R25_FIXTURE.read_text(encoding="utf-8"))["clearing_outlines"]
    document: MapDocument = make_document(DESERT_SIDE_VERTICES)
    extent: float = (DESERT_SIDE_VERTICES - 1) * CELL_WORLD_UNITS
    district: list[list[float]] = [[0.0, 0.0], [extent, 0.0], [extent, extent], [0.0, extent]]
    document.sidecar = SimpleNamespace(extra=((regularity.BASE_PLATE_AREAS_KEY, json.dumps(outlines)),
                                              (regularity.DISTRICT_ROUTE_AREAS_KEY, json.dumps([district]))))
    assert not kind_findings(document, "rectangular_patch")


@pytest.mark.parametrize("layer_names,expected", ((("W_Sand00", "W_Dirt00"), True),
                                                  (("W_Sand00", "W_Concrete00"), False)))
def test_square_texture_patch_is_found_unless_pavement(layer_names: tuple[str, ...], expected: bool) -> None:
    document: MapDocument = make_document(SMALL_SIDE_VERTICES, layer_names)
    square: slice = slice(SQUARE_CORNER_CELL, SQUARE_CORNER_CELL + SQUARE_SIDE_CELLS)
    document.layers[square, square] = 1
    findings: list[regularity.Finding] = kind_findings(document, "rectangular_patch")
    assert bool(findings) is expected
    assert all(item["layer"] == "textures" for item in findings)


def test_lobed_texture_clearing_is_not_a_patch() -> None:
    document: MapDocument = make_document(SMALL_SIDE_VERTICES)
    outline: tuple[tuple[float, float], ...] = sites.plan_clearing_outline(
        CLEARING_CENTRE_WORLD_UNITS, CLEARING_RADIUS_WORLD_UNITS, seed=0)
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.layers.shape) * CELL_WORLD_UNITS
    document.layers[shaping.inside_polygon(outline, columns, rows)] = 1
    assert not kind_findings(document, "rectangular_patch")


def test_recorded_plate_pavement_no_longer_hides_slope_bands() -> None:
    document: MapDocument = make_document(SMALL_SIDE_VERTICES, ("W_Grass00", "W_Concrete00"))
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.heights.shape) * CELL_WORLD_UNITS
    document.heights = columns * np.tan(np.radians(SLOPE_DEGREES))
    document.layers[:] = 1
    assert not regularity.find_slope_straight_bands(document)
    extent: float = (SMALL_SIDE_VERTICES - 1) * CELL_WORLD_UNITS
    record_plates(document, [[[0.0, 0.0], [extent, 0.0], [extent, extent], [0.0, extent]]])
    assert regularity.find_slope_straight_bands(document)


def place_prop(object_id: int, x_world: float, y_world: float, heading_degrees: float = 0.0) -> ObjectInfo:
    return ObjectInfo(object_id, 1, (x_world, y_world, 0.0), (0.0, 0.0, heading_degrees), False)


def square_prop_extent(_: ObjectInfo) -> placement_tools.ModelExtent:
    return placement_tools.ModelExtent(PROP_SIZE_WORLD_UNITS, PROP_SIZE_WORLD_UNITS, 0.0, 0.0, 1.0, 1.0)


def test_overhang_measures_the_rotated_model_box() -> None:
    extent: np.ndarray = np.array((1000.0, 1000.0))
    offset: placement_tools.ModelExtent = placement_tools.ModelExtent(
        PROP_SIZE_WORLD_UNITS, PROP_SIZE_WORLD_UNITS, PROP_SIZE_WORLD_UNITS, 0.0, 1.0, 1.0)
    # The model box centre sits 200 units along +x of the pivot; a quarter turn moves it to +y.
    assert regularity.measure_edge_overhang_world(place_prop(1, 900.0, 500.0), offset, extent) == pytest.approx(200.0)
    assert regularity.measure_edge_overhang_world(
        place_prop(1, 900.0, 500.0, ROTATED_HEADING_DEGREES), offset, extent) == pytest.approx(0.0)


def test_edge_overhang_reports_only_more_than_shipped_rims() -> None:
    document: MapDocument = make_document(SMALL_SIDE_VERTICES)
    side_world: float = (SMALL_SIDE_VERTICES - 1) * CELL_WORLD_UNITS
    allowed: int = int(TERRAIN_SIDE_COUNT * side_world / regularity.WORLD_UNITS_PER_KILO
                       * regularity.EDGE_OVERHANG_MAX_COUNT_PER_EDGE_KILO_WORLD_UNITS)
    rim: list[ObjectInfo] = [place_prop(index, CELL_WORLD_UNITS, index * CELL_WORLD_UNITS) for index in range(allowed)]
    document.objects = (*rim, place_prop(len(rim), side_world * HALF_RATIO, side_world * HALF_RATIO))
    assert not regularity.find_edge_overhangs(document, square_prop_extent)
    document.objects = (*document.objects, place_prop(len(rim) + 1, side_world - CELL_WORLD_UNITS, side_world * HALF_RATIO))
    findings: list[regularity.Finding] = regularity.find_edge_overhangs(document, square_prop_extent)
    assert len(findings) == 1
    assert findings[0]["size"]["count"] == allowed + 1
    assert len(rim) not in findings[0]["object_ids"]
    assert findings[0]["hint"] == regularity.EDGE_OVERHANG_HINT


def test_find_regular_shapes_skips_overhangs_without_a_lookup() -> None:
    document: MapDocument = make_document(SMALL_SIDE_VERTICES)
    document.objects = tuple(place_prop(index, 0.0, index * CELL_WORLD_UNITS) for index in range(SMALL_SIDE_VERTICES))
    assert not kind_findings(document, "edge_overhang")
    findings: list[regularity.Finding] = regularity.find_regular_shapes(
        document, look_up_model_extent=square_prop_extent)["findings"]
    assert any(item["kind"] == "edge_overhang" for item in findings)

"""Check slope-plane cuts and shipped calibration without changing editor or user state."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tededit.agent import census, regularity, tools_frame
from tededit.document import MapDocument
from tededit.sidecar import Sidecar
from tededit.gamedata import GameData, find_game_roots, type_names
from tededit.templates import TemplateProvider

SIDE_VERTICES = 101
SHORT_PLAYABLE_EXTENT_WORLD_UNITS = 400.0
BORDER_INSET_CELLS = 20
# A wall 12 cells in from the map edge: inside the border, past regularity.SLOPE_BAND_MAP_EDGE_MARGIN_CELLS.
BORDER_WALL_COLUMN = 12
WANDER_COLUMN_OFFSETS = (0, 1)
WANDER_STEP_ROWS = 2
DISTRICT_PADDING_WORLD_UNITS = 20.0
CELL_WORLD_UNITS = regularity.GRID_SPACING_WORLD_UNITS
CUT_HEIGHT_WORLD_UNITS = 160.0
CUT_START_CELL = 30
CUT_END_CELL = 70
ONE_GAP_CELL = 50
TWO_GAP_CELLS = (50, 51)
SHIPPED_MAP_COUNT = 24
ROUND_24_BAND_COUNT = 9
GENTLE_SLOPE_DEGREES = 19.0
# an earlier run straight canyon wall faced 23.6 degrees off the grid's y axis, so its strike ran 66.4 degrees from x.
OBLIQUE_WALL_STRIKE_DEGREES = 66.4
OBLIQUE_WALL_SLOPE_DEGREES = 60.0
OBLIQUE_WALL_HEIGHT_WORLD_UNITS = 160.0


def plane_document(angle_degrees: float = 0.0, slope_degrees: float = 30.0) -> MapDocument:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES)) * CELL_WORLD_UNITS
    angle_radians: float = np.radians(angle_degrees)
    heights: np.ndarray = (columns * np.cos(angle_radians) + rows * np.sin(angle_radians)) * np.tan(np.radians(slope_degrees))
    extent: float = (SIDE_VERTICES - 1) * CELL_WORLD_UNITS
    return cast(MapDocument, SimpleNamespace(kind="land", heights=heights, height_scale=1.0,
        layers=np.zeros(heights.shape, dtype=np.uint8), layer_names=(), objects=(),
        playable_bounds=lambda: ((0.0, 0.0), (extent, extent))))


@pytest.mark.parametrize("angle_degrees", (0.0, 90.0, 180.0, -90.0))
def test_axis_facing_planes_report_location_length_and_hint(angle_degrees: float) -> None:
    findings: list[regularity.Finding] = regularity.find_slope_straight_bands(plane_document(angle_degrees))
    assert findings
    finding: regularity.Finding
    for finding in findings:
        assert finding["kind"] == "straight_band" and finding["layer"] == "slopes"
        assert finding["size"]["length_world_units"] >= regularity.SLOPE_BAND_MIN_LENGTH_WORLD_UNITS
        assert finding["location"]["bounding_box_world_units"]
        assert finding["hint"] == regularity.SLOPE_BAND_HINT


@pytest.mark.parametrize("angle_degrees", (0.0, 45.0))
def test_gentle_planes_are_clean(angle_degrees: float) -> None:
    assert not regularity.find_slope_straight_bands(plane_document(angle_degrees, GENTLE_SLOPE_DEGREES))


def oblique_wall_document() -> MapDocument:
    """A cut wall OBLIQUE_WALL_HEIGHT_WORLD_UNITS tall across the grid, its strike OBLIQUE_WALL_STRIKE_DEGREES from x."""
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES)) * CELL_WORLD_UNITS
    centre: float = (SIDE_VERTICES - 1) * CELL_WORLD_UNITS / 2
    strike_radians: float = float(np.radians(OBLIQUE_WALL_STRIKE_DEGREES))
    across: np.ndarray = (rows - centre) * np.cos(strike_radians) - (columns - centre) * np.sin(strike_radians)
    heights: np.ndarray = np.clip(across * np.tan(np.radians(OBLIQUE_WALL_SLOPE_DEGREES)), 0.0,
                                  OBLIQUE_WALL_HEIGHT_WORLD_UNITS)
    document: MapDocument = plane_document()
    document.heights = heights
    return document


def test_slope_band_found_at_oblique_heading() -> None:
    findings: list[regularity.Finding] = regularity.find_slope_straight_bands(oblique_wall_document())
    assert findings
    finding: regularity.Finding
    for finding in findings:
        assert finding["kind"] == "straight_band" and finding["hint"] == regularity.SLOPE_BAND_HINT
        start: np.ndarray = np.asarray(finding["location"]["start_world_units"])
        end: np.ndarray = np.asarray(finding["location"]["end_world_units"])
        heading_degrees: float = float(np.degrees(np.arctan2(*(end - start)[::-1]))) % 180.0
        assert heading_degrees == pytest.approx(OBLIQUE_WALL_STRIKE_DEGREES,
                                                abs=regularity.SLOPE_BAND_OBLIQUE_HEADING_STEP_DEGREES)
    longest_world_units: float = max(finding["size"]["length_world_units"] for finding in findings)
    assert longest_world_units >= regularity.SLOPE_BAND_MIN_LENGTH_WORLD_UNITS


def test_recorded_district_is_exempt() -> None:
    document: MapDocument = plane_document()
    lower: float = -DISTRICT_PADDING_WORLD_UNITS
    upper: float = (SIDE_VERTICES - 1) * CELL_WORLD_UNITS + DISTRICT_PADDING_WORLD_UNITS
    polygon: list[list[float]] = [[lower, lower], [upper, lower], [upper, upper], [lower, upper]]
    document.sidecar = SimpleNamespace(extra=((regularity.DISTRICT_ROUTE_AREAS_KEY, json.dumps([polygon])),))
    assert not regularity.find_slope_straight_bands(document)


def inset_bounds_document() -> MapDocument:
    """A flat map whose playable bounds stand BORDER_INSET_CELLS inside every map edge."""
    document: MapDocument = plane_document(slope_degrees=0.0)
    lower: float = BORDER_INSET_CELLS * CELL_WORLD_UNITS
    upper: float = (SIDE_VERTICES - 1 - BORDER_INSET_CELLS) * CELL_WORLD_UNITS
    document.playable_bounds = lambda: ((lower, lower), (upper, upper))
    return document


def raise_west_of(document: MapDocument, wall_columns: np.ndarray, first_row: int, last_row: int) -> None:
    """A step CUT_HEIGHT_WORLD_UNITS tall: every vertex west of each row's wall column is raised."""
    for row, wall_column in zip(range(first_row, last_row + 1), wall_columns):
        document.heights[row, :wall_column] = CUT_HEIGHT_WORLD_UNITS


def test_straight_band_found_in_border() -> None:
    """the frame's exit slot wall stood 720 units straight in the border, which was never read, and a face
    on the east bound wandered across 3-4 columns (best single line 860 of 1,140)."""
    border: MapDocument = inset_bounds_document()
    raise_west_of(border, np.full(SIDE_VERTICES, BORDER_WALL_COLUMN), CUT_START_CELL, CUT_END_CELL)
    border_findings: list[regularity.Finding] = regularity.find_slope_straight_bands(border)
    assert any(finding["location"]["start_world_units"][0] < BORDER_INSET_CELLS * CELL_WORLD_UNITS
               for finding in border_findings)
    wandering: MapDocument = inset_bounds_document()
    # The face steps one column east and back every WANDER_STEP_ROWS rows, so no single line holds it for long.
    offsets: np.ndarray = np.resize(np.repeat(WANDER_COLUMN_OFFSETS, WANDER_STEP_ROWS), SIDE_VERTICES)
    raise_west_of(wandering, BORDER_INSET_CELLS + offsets, BORDER_INSET_CELLS, SIDE_VERTICES - 1 - BORDER_INSET_CELLS)
    single_line: list[regularity.Finding] = regularity._find_axis_slope_runs(
        np.abs(np.diff(wandering.heights, axis=1)).T > 0, np.ones((SIDE_VERTICES - 1, SIDE_VERTICES), dtype=bool),
        True, regularity.SLOPE_BAND_MIN_LENGTH_WORLD_UNITS, lambda: None)
    assert not single_line
    assert regularity.find_slope_straight_bands(wandering)


def test_band_in_frame_hints_frame_map() -> None:
    """the east scarp lay in the frame footprint, which relief tools hold, yet its finding said to bend the
    polyline; the agent spent nine edits on it."""
    document: MapDocument = inset_bounds_document()
    raise_west_of(document, np.full(SIDE_VERTICES, BORDER_WALL_COLUMN), CUT_START_CELL, CUT_END_CELL)
    document.sidecar = Sidecar()
    assert all(finding["hint"] == regularity.SLOPE_BAND_HINT
               for finding in regularity.find_slope_straight_bands(document))

    def store_sidecar(sidecar: Sidecar, label: str) -> None:
        document.sidecar = sidecar

    document.set_sidecar = store_sidecar
    ground: np.ndarray = document.heights.copy()
    written: np.ndarray = ground.copy()
    written[:, :BORDER_INSET_CELLS] += 1
    tools_frame.record_frame_ground(document, ground, written)
    border_findings: list[regularity.Finding] = [
        finding for finding in regularity.find_slope_straight_bands(document)
        if finding["location"]["start_world_units"][0] < BORDER_INSET_CELLS * CELL_WORLD_UNITS]
    assert border_findings
    assert all(finding["hint"] == regularity.SLOPE_BAND_FRAME_HINT for finding in border_findings)


def test_pavement_exemption_is_local() -> None:
    document: MapDocument = plane_document()
    document.layer_names = ("W_Grass00", "W_Concrete00")
    document.layers[:, :CUT_START_CELL] = 1
    findings: list[regularity.Finding] = regularity.find_slope_straight_bands(document)
    assert findings
    assert all(finding["location"]["start_world_units"][0] > CUT_START_CELL * CELL_WORLD_UNITS
        for finding in findings)


@pytest.mark.parametrize("gap_cells,expected", (((ONE_GAP_CELL,), True), (TWO_GAP_CELLS, False)))
def test_one_cell_gap_is_allowed_but_two_split_the_run(gap_cells: tuple[int, ...], expected: bool) -> None:
    mask: np.ndarray = np.zeros((1, SIDE_VERTICES), dtype=bool)
    mask[:, CUT_START_CELL:CUT_END_CELL] = True
    mask[:, gap_cells] = False
    findings: list[regularity.Finding] = regularity._find_axis_slope_runs(
        mask, np.ones_like(mask), False, regularity.SLOPE_BAND_MIN_LENGTH_WORLD_UNITS, lambda: None)
    assert bool(findings) is expected


def test_all_shipped_land_maps_are_clean_and_tatooine_cut_is_found(tmp_path: Path) -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Shipped game data unavailable")
    game: GameData = GameData(roots[0], cache_root=tmp_path / "game-cache")
    paths: list[str] = list(game.list("DATA/ART/MAPS/_MP_LAND_*.TED"))
    assert len(paths) == SHIPPED_MAP_COUNT
    names: dict[int, str] = type_names(game)
    path: str
    for path in paths:
        document: MapDocument = MapDocument.from_bytes(game.read(path), persist_cache=False)
        assert not regularity.find_slope_straight_bands(document), path
        profile: census.RimProfile = census.measure_rim_profile(document, TemplateProvider(document, names))
        old_profile: dict[str, float] = {name: value for name, value in profile.items()
            if name not in ("rim_built_texture_share", "rim_building_object_share")}
        inferred: census.FrameType = census.infer_frame_type(dict(profile))
        if "MANDALORE" in path:
            assert census.infer_frame_type(old_profile) == "mountain"
            assert inferred == "none"
        else:
            assert inferred == census.infer_frame_type(old_profile), path
        if "TATOOINE" in path:
            # A native game heightfield with an earlier run-style rectangular cliff must trigger the same detector.
            document.heights = np.zeros_like(document.heights)
            document.heights[:, CUT_START_CELL:CUT_END_CELL] = round(CUT_HEIGHT_WORLD_UNITS / document.height_scale)
            assert regularity.find_slope_straight_bands(document)
        del document
        gc.collect()


def test_saved_round_24_desert_bands() -> None:
    supplied_path: str | None = os.environ.get("TEDEDIT_W7_DESERT")
    if supplied_path is None:
        pytest.skip("Set TEDEDIT_W7_DESERT for the read-only desert fixture")
    document: MapDocument = MapDocument.from_bytes(Path(supplied_path).read_bytes(), persist_cache=False)
    assert len(regularity.find_slope_straight_bands(document)) == ROUND_24_BAND_COUNT


def test_district_cell_splits_instead_of_hiding_both_long_runs() -> None:
    mask: np.ndarray = np.ones((1, SIDE_VERTICES), dtype=bool)
    allowed: np.ndarray = np.ones_like(mask)
    allowed[:, ONE_GAP_CELL] = False
    mask &= allowed
    findings: list[regularity.Finding] = regularity._find_axis_slope_runs(
        mask, allowed, False, regularity.SLOPE_BAND_MIN_LENGTH_WORLD_UNITS, lambda: None)
    assert len(findings) == regularity.XY_DIMENSIONS


@pytest.mark.parametrize("use_objects", (False, True))
def test_frame_measurement_records_built_band_evidence(use_objects: bool) -> None:
    document: MapDocument = plane_document()
    extent: float = (SIDE_VERTICES - 1) * CELL_WORLD_UNITS
    document.playable_bounds = lambda: ((SHORT_PLAYABLE_EXTENT_WORLD_UNITS, SHORT_PLAYABLE_EXTENT_WORLD_UNITS),
        (extent - SHORT_PLAYABLE_EXTENT_WORLD_UNITS, extent - SHORT_PLAYABLE_EXTENT_WORLD_UNITS))
    provider: TemplateProvider | None = None
    if use_objects:
        document.objects = tuple(SimpleNamespace(position=(float(index) * CELL_WORLD_UNITS, CELL_WORLD_UNITS), type_crc=1)
            for index in range(census.BUILT_FRAME_MIN_BUILDING_COUNT))
        provider = cast(TemplateProvider, SimpleNamespace(type_name=lambda placed: "PROP_CITY_BUILDING"))
    else:
        document.layer_names = ("W_Concrete00",)
    profile: census.RimProfile = census.measure_rim_profile(document, provider)
    metric: str = "rim_building_object_share" if use_objects else "rim_built_texture_share"
    assert profile[metric] == 1.0
    assert census.infer_frame_type(dict(profile)) == "none"

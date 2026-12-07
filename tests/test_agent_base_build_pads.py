# Verify skirmish pad placement and shared ground searches on synthetic land maps.
"""Pad planning checks with no shipped maps or reference census."""

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from editing_helpers import make_editable_map, selected_record

from tededit import kernel, shaping, slope_rule
from tededit.agent import base_build_pads, reference
from tededit.agent.base_build_pads import (
    BuildPadProfile,
    PadGround,
    PadPlan,
    plan_build_pads,
)
from tededit.document import MapDocument
from tededit.agent.authoring.sites import Point
from tededit.templates import TemplateProvider

GRID_SIDE_VERTICES = 33
GRID_SHAPE = (GRID_SIDE_VERTICES, GRID_SIDE_VERTICES)
TARGET_WORLD: Point = (320.0, 320.0)
SEARCH_RADIUS_WORLD = 60.0
# A radius just short of the only clear cell's distance must not reach it.
JUST_SHORT_OF_RADIUS_WORLD = SEARCH_RADIUS_WORLD - 1.0
SPACING_WORLD = 40.0
TEAM_BASES_WORLD: tuple[Point, ...] = ((100.0, 320.0), (540.0, 320.0))
PAD_DISTANCES_WORLD = (20.0, 260.0)
LEGACY_PAD_POSITIONS_WORLD: tuple[Point, ...] = (
    (120.0, 320.0),
    (299.1715552109343, 487.1247785185002),
)
WATER_LEVEL_WORLD = 0.0
DRY_HEIGHT_SAMPLES = 1
CLIFF_HEIGHT_SAMPLES = 2000
DRY_CLIFF_RUN_CELLS = 2


@pytest.fixture
def flat_document(tmp_path: Path) -> MapDocument:
    return make_editable_map(tmp_path, np.zeros(GRID_SHAPE, dtype=np.int16))


def test_skirmish_pads_unchanged(tmp_path: Path) -> None:
    # Exercise build_base_site's pad planner with two starts, as in the reference dressing test.
    # The close pad fits even inside the base marker's 40-unit radius. The far pad has to turn away from Team 1.
    crc: Callable[[str], int] = kernel.import_kernel_module("crc").eaw_crc32
    marker_names: dict[int, str] = {}
    records: list[bytes] = []
    for team, position in enumerate(TEAM_BASES_WORLD):
        name: str = f"TEAM_{team:02d}_BASE_POSITION_MARKER"
        type_crc: int = crc(name)
        marker_names[type_crc] = name
        records.append(
            selected_record(team + 1, type_crc, (*position, 0.0), (0.0, 0.0, 0.0), team)
        )
    document: MapDocument = make_editable_map(
        tmp_path, np.zeros(GRID_SHAPE, dtype=np.int16), objects=records
    )
    profile: BuildPadProfile = BuildPadProfile(
        "synthetic", PAD_DISTANCES_WORLD, SPACING_WORLD
    )

    plan: PadPlan = plan_build_pads(
        profile,
        PadGround.for_team_bases(document, TemplateProvider(document, marker_names)),
        0,
        [],
        (),
    )

    assert plan == PadPlan(LEGACY_PAD_POSITIONS_WORLD, 0)


def test_spot_found_near_target_on_flat_ground(flat_document: MapDocument) -> None:
    ground: PadGround = PadGround.for_points(flat_document, ())
    assert (
        base_build_pads.find_standing_spot(
            ground, TARGET_WORLD, (), 0.0, SEARCH_RADIUS_WORLD
        )
        == TARGET_WORLD
    )


def test_spot_keeps_clear_of_structure_points(flat_document: MapDocument) -> None:
    ground: PadGround = PadGround.for_points(flat_document, (TARGET_WORLD,))
    spot: Point | None = base_build_pads.find_standing_spot(
        ground, TARGET_WORLD, (), 0.0, SEARCH_RADIUS_WORLD
    )
    assert spot is not None
    assert (
        math.dist(spot, TARGET_WORLD)
        == base_build_pads.BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
    )


def test_spot_skips_water_and_steep_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target_column: int = round(TARGET_WORLD[0] / shaping.CELL)
    cliff_column: int = target_column + DRY_CLIFF_RUN_CELLS
    heights: np.ndarray = np.full(GRID_SHAPE, -1, dtype=np.int16)
    # The first dry column and the cliff edge both have steep normals. Only the upper terrace is flat and dry.
    heights[:, target_column + 1 : cliff_column] = DRY_HEIGHT_SAMPLES
    heights[:, cliff_column:] = CLIFF_HEIGHT_SAMPLES
    document: MapDocument = make_editable_map(tmp_path, heights)
    monkeypatch.setattr(
        reference, "read_water_level_world", lambda _document: WATER_LEVEL_WORLD
    )
    ground: PadGround = PadGround.for_points(document, ())
    terrace_spot: Point = ((cliff_column + 1) * shaping.CELL, TARGET_WORLD[1])

    assert (
        base_build_pads.find_standing_spot(
            ground, TARGET_WORLD, (), 0.0, SEARCH_RADIUS_WORLD
        )
        == terrace_spot
    )


def test_spot_keeps_spacing_from_taken_points(flat_document: MapDocument) -> None:
    ground: PadGround = PadGround.for_points(flat_document, ())
    taken: tuple[Point, ...] = (
        TARGET_WORLD,
        (TARGET_WORLD[0] + SPACING_WORLD, TARGET_WORLD[1]),
    )

    spot: Point | None = base_build_pads.find_standing_spot(
        ground, TARGET_WORLD, taken, SPACING_WORLD, SEARCH_RADIUS_WORLD
    )

    assert spot is not None
    assert math.dist(spot, TARGET_WORLD) == SPACING_WORLD
    assert all(math.dist(spot, point) >= SPACING_WORLD for point in taken)


def test_no_spot_returns_none(tmp_path: Path) -> None:
    codes: np.ndarray = np.full(GRID_SHAPE, slope_rule.STEEP, dtype=np.uint16)
    target_row: int = round(TARGET_WORLD[1] / shaping.CELL)
    clear_column: int = round((TARGET_WORLD[0] + SEARCH_RADIUS_WORLD) / shaping.CELL)
    codes[target_row, clear_column] = slope_rule.CLEAR
    # The synthetic writer takes passability in on-disk column order.
    document: MapDocument = make_editable_map(
        tmp_path, np.zeros(GRID_SHAPE, dtype=np.int16), passability=codes.T
    )
    ground: PadGround = PadGround.for_points(document, ())

    assert (
        base_build_pads.find_standing_spot(
            ground, TARGET_WORLD, (), 0.0, JUST_SHORT_OF_RADIUS_WORLD
        )
        is None
    )
    assert base_build_pads.find_standing_spot(
        ground, TARGET_WORLD, (), 0.0, SEARCH_RADIUS_WORLD
    ) == (clear_column * shaping.CELL, TARGET_WORLD[1])

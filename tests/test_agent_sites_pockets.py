"""Base exit discovery and the measure-only pocket report: build_base_site warns about an open base but never raises
backing terrain. No game launch, except the build_base_site check, which needs stock game data."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from editing_helpers import make_editable_map
from gameplay_helpers import gameplay_map, provider_for, record
from tededit import headless, masking, paths, shaping
from tededit.agent.authoring import relief_generator, sites
from tededit.agent import AgentContext, ToolResult, playability, run_tool, tools_terrain
from tededit.agent.tools_sites_pockets import PocketReport, measure_base_pocket, read_base_exits
from tededit.document import MapDocument
from tededit.gamedata import find_game_roots

SIDE_VERTICES = 161
CENTRE_WORLD = (1600.0, 1600.0)
EXITS_DEGREES = (0.0, 120.0, 240.0)
ROAD_POINTS_WORLD = ((1600.0, 1600.0), (2600.0, 1600.0))
PLAYABLE_BOUNDS_WORLD = ((20.0, 20.0), (3180.0, 3180.0))
# A ring of impassable ground straddling the 600-unit approach ring, cut by one mouth per exit bearing.
BELT_INNER_WORLD = 500.0
BELT_OUTER_WORLD = 800.0
MOUTH_HALF_WIDTH_DEGREES = 8.0
BASE_0_WORLD = (700.0, 700.0)
BASE_1_WORLD = (2500.0, 2500.0)
PAD_SLOT = 1
PLANET = "Tatooine"
SEED = 3
HALF_TURN_DEGREES = sites.FULL_TURN_DEGREES / 2
BACKING_PATCHES = "8x8"
BACKING_POSITIONS_WORLD: tuple[tuple[float, float], ...] = ((1240.0, 1488.0), (3720.0, 3472.0))
BACKING_CLEARING_RADII_WORLD: tuple[float, ...] = (350.0, 700.0)
BACKING_SEED = 0
SEPARATOR_SEEDS: tuple[int, ...] = (0, 1)
# Shipped Tatooine's bases each have three approaches (playability calibration).
TATOOINE_APPROACH_COUNT = 3


def _base_map(codes: np.ndarray | None = None) -> MapDocument:
    return gameplay_map([record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0))],
                        size=SIDE_VERTICES, codes=codes, bounds=PLAYABLE_BOUNDS_WORLD)


def _belt_with_mouths(exits: tuple[float, ...]) -> np.ndarray:
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    horizontal: np.ndarray = columns * shaping.CELL - CENTRE_WORLD[0]
    vertical: np.ndarray = rows * shaping.CELL - CENTRE_WORLD[1]
    radius_world: np.ndarray = np.hypot(horizontal, vertical)
    bearings: np.ndarray = np.degrees(np.arctan2(vertical, horizontal)) % sites.FULL_TURN_DEGREES
    is_mouth: np.ndarray = np.zeros(radius_world.shape, dtype=bool)
    for exit_degrees in exits:
        offset_degrees: np.ndarray = np.abs((bearings - exit_degrees + HALF_TURN_DEGREES) % sites.FULL_TURN_DEGREES - HALF_TURN_DEGREES)
        is_mouth |= offset_degrees <= MOUTH_HALF_WIDTH_DEGREES
    is_belt: np.ndarray = (radius_world >= BELT_INNER_WORLD) & (radius_world <= BELT_OUTER_WORLD) & ~is_mouth
    return np.where(is_belt, paths.IMPASSABLE, 1).astype(np.uint32)


def test_enclosed_base_reports_its_approaches_without_a_warning() -> None:
    document: MapDocument = _base_map(_belt_with_mouths(EXITS_DEGREES))
    pocket: PocketReport = measure_base_pocket(document, provider_for(document), 0, CENTRE_WORLD)
    assert pocket["approach_count"] == len(EXITS_DEGREES)
    assert pocket["is_defensible"]
    assert pocket["warnings"] == []


def test_open_base_warns_with_its_numbers_and_points_at_the_relief_layer() -> None:
    document: MapDocument = _base_map()
    heights_before: np.ndarray = document.heights.copy()
    pocket: PocketReport = measure_base_pocket(document, provider_for(document), 0, CENTRE_WORLD)
    assert not pocket["is_defensible"]
    assert pocket["approach_ring_open_share"] == pytest.approx(1.0)
    [warning] = pocket["warnings"]
    assert f"{pocket['approach_count']} approaches" in warning and "100%" in warning
    assert "shape_reference_relief before routes" in warning
    assert json.loads(json.dumps(pocket)) == pocket
    assert np.array_equal(document.heights, heights_before)


def test_authored_road_crossing_is_the_base_exit() -> None:
    document: MapDocument = _base_map()
    document.sidecar = replace(document.sidecar, paths=(paths.StoredPath("lane", ROAD_POINTS_WORLD,
        paths.Recipe(width=200.0)),))
    assert read_base_exits(document, CENTRE_WORLD, EXITS_DEGREES) == (0.0,)


def test_applied_objective_branch_keeps_an_exit_alongside_the_layout_plan() -> None:
    document: MapDocument = _base_map()
    document._agent_layout_plan = SimpleNamespace(plan=SimpleNamespace(routes=(
        SimpleNamespace(points=ROAD_POINTS_WORLD),)))
    branch: tuple[sites.Point, ...] = (CENTRE_WORLD, (1600.0, 2600.0))
    document.sidecar = replace(document.sidecar, paths=(paths.StoredPath("branch", branch, paths.Recipe()),))
    assert read_base_exits(document, CENTRE_WORLD, EXITS_DEGREES) == (0.0, 90.0)


def test_base_site_on_flat_ground_leaves_heights_unchanged(tmp_path: Path) -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: headless.Game = headless.load_game(roots[0])
    document: MapDocument = make_editable_map(tmp_path, np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=np.int16))
    headless.attach_game(document, game)
    context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
    for player, position in enumerate((BASE_0_WORLD, BASE_1_WORLD)):
        run_tool(context, "place_marker", {"kind": "start", "position": list(position), "player": player})
    heights_before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, "build_base_site", {"team": 0, "pad_slot": PAD_SLOT, "planet": PLANET,
                                                               "seed": SEED})
    assert np.array_equal(document.heights, heights_before)
    pocket: PocketReport = result.data["pocket"]
    assert set(pocket["warnings"]) <= set(result.data["warnings"])
    assert all(math.isfinite(bearing) for bearing in result.data["exit_bearings_degrees"])
    json.dumps(result.data)


@pytest.mark.parametrize("radius_world", BACKING_CLEARING_RADII_WORLD)
def test_base_clearing_keeps_backing_heights_and_reports_backing(radius_world: float, tmp_path: Path) -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: headless.Game = headless.load_game(roots[0])
    blank: MapDocument = MapDocument.new("land", patches=BACKING_PATCHES)
    document: MapDocument = make_editable_map(tmp_path, blank.heights)
    headless.attach_game(document, game)
    context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
    for team, position in enumerate(BACKING_POSITIONS_WORLD):
        run_tool(context, "place_marker", {"kind": "team", "player": team, "position": list(position)})
    relief: ToolResult = run_tool(context, "shape_reference_relief", {"family": "arid", "seed": BACKING_SEED})
    assert relief.data["base_backing"][0]["seated"]
    before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, "build_base_site", {"team": 0, "pad_slot": PAD_SLOT, "planet": PLANET,
        "seed": BACKING_SEED, "radius": radius_world})
    clearing: np.ndarray = masking.polygon_plane(
        tuple(tuple(point) for point in result.data["clearing_outline"]), document.heights.shape)
    heaps: np.ndarray | None = tools_terrain.read_generated_heaps(document)
    assert heaps is not None
    backing_outside: np.ndarray = heaps & ~clearing
    np.testing.assert_array_equal(document.heights[backing_outside], before[backing_outside])
    pocket: PocketReport = result.data["pocket"]
    assert {"approach_count", "approach_ring_open_share", "road_exits_open", "backing_cut_cells"} <= pocket.keys()
    if radius_world <= relief_generator.BASE_YARD_RADIUS_WORLD:
        assert pocket["backing_cut_cells"] == 0
    else:
        assert pocket["backing_cut_cells"] > 0
        assert any("generated backing cells" in warning and "not_at_g4" in warning for warning in pocket["warnings"])
    json.dumps(result.data)


@pytest.mark.parametrize("seed", SEPARATOR_SEEDS)
def test_relief_separates_steep_class_bases_into_the_learned_approaches(seed: int) -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: headless.Game = headless.load_game(roots[0])
    # A new map carries the planet field (the minimal editable fixture has none) so relief reads Tatooine's rings.
    document: MapDocument = MapDocument.new("land", patches=BACKING_PATCHES)
    document.set_field("map.planet_name", None, PLANET)
    headless.attach_game(document, game)
    context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
    for team, position in enumerate(BACKING_POSITIONS_WORLD):
        run_tool(context, "place_marker", {"kind": "team", "player": team, "position": list(position)})
    relief: ToolResult = run_tool(context, "shape_reference_relief", {"family": "arid", "seed": seed})
    separators: dict[str, object] = relief.data["base_separators"]
    assert separators["separator_class"] == "steep"
    assert separators["seated_heaps"] > 0
    for backing in relief.data["base_backing"]:
        assert backing["approach_count"] == TATOOINE_APPROACH_COUNT
        assert backing["approach_ring_open_share"] <= playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO
    json.dumps(relief.data)

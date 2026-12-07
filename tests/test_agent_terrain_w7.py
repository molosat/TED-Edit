"""W7 agent terrain shape guards and seeded lane geometry; no editor settings or real profile writes."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from tededit import headless, shaping, terrain_noise
from tededit.agent.authoring import frame_builder, layout_planner
from tededit.agent import AgentContext, AgentToolError, ToolResult, census, reference, run_tool, tools_frame, tools_terrain
from tededit.document import MapDocument
from tededit.headless import Game
from tededit.gamedata import GameData

MAP_SIZE = "6x6"
SEED = 10
OTHER_SEED = 11
ROUND_24_CHORD_WORLD = 3740.0
ROUND_24_DEVIATION_WORLD = 115.0
ROUND_24_CANYON_WIDTHS_WORLD = (240.0, 1100.0)
ROUND_24_RIDGE_LENGTH_WORLD = 1800.0
ROUND_24_RIDGE_WIDTH_WORLD = 540.0
ROUND_24_RIDGES_WORLD = (
    ((300.0, 100.0), (2100.0, 100.0)), ((1500.0, 250.0), (3300.0, 250.0)),
    ((300.0, 3400.0), (2100.0, 3400.0)), ((1500.0, 3560.0), (3300.0, 3560.0)))
ROUND_24_CANYON_POINTS_WORLD = ((1800.0, 0.0), (1915.0, 1870.0), (1800.0, 3740.0))
# W12-terrain: base-octave relief is about a quarter as steep per amplitude, so the passes that exceed the Tatooine and
# Endor steep budgets grew from 140 and 55 world units; the broad pass is now limited near 225.
HILL_PASSES_WORLD = ((240.0, 740.0), (90.0, 250.0))
# The guidance interior (amplitude at most feature_scale / 10) under the dune frame: the budget-limited passes above
# now leave 225-unit hills in the border band, which the dune rim cannot clear (rim area 0.09-0.12 against 0.2).
DUNE_INTERIOR_PASSES_WORLD = ((74.0, 740.0), (25.0, 250.0))
REFERENCE_STEEP_SHARES_RATIO = (0.1373216277274157, 0.1341694151218453)
MAX_LIMITED_BROAD_AMPLITUDE_WORLD = 230.0
MAX_LIMITED_FINE_AMPLITUDE_WORLD = 30.0
LOW_AMPLITUDE_WORLD = 1.0
RIDGE_AMPLITUDE_WORLD = 180.0
EXCESSIVE_AMPLITUDE_WORLD = 1000.0
EXCESSIVE_HEIGHT_STEP_RAW_UNITS = 1000
CANYON_AMPLITUDE_WORLD = 125.0
FEATURE_SCALE_WORLD = 740.0
EDGE_ROUGHNESS_RATIO = 0.5
HALF_RATIO = 0.5
STEEP_THRESHOLD_DEGREES = reference.SLOPE_BAND_EDGES_DEGREES[2]
LONG_ROUTE_CELLS = 101
ROUTE_OFFSET_WORLD = 800.0
TURN_TOLERANCE_WORLD = 0.01
MAX_ROUTE_JITTER_WORLD = layout_planner.COARSE_STEP_WORLD * layout_planner.ROUTE_JITTER_MAX_CELLS


def run_capped_landform(context: AgentContext, arguments: dict[str, Any]) -> ToolResult | None:
    """shape_landform, or None when it refuses because the steep cap would keep under MIN_LANDFORM_AMPLITUDE_RATIO of
    the amplitude (R5a); a refusal must leave the heights untouched."""
    before: np.ndarray = context.document.heights.copy()
    try:
        return run_tool(context, "shape_landform", arguments)
    except AgentToolError as error:
        assert "shape_landform refused: playable steep ground" in str(error)
        np.testing.assert_array_equal(context.document.heights, before)
        return None


def make_context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_SIZE)
    return AgentContext(document, None, headless.provider_for(document, None))


def full_polygon(document: MapDocument) -> list[list[float]]:
    side_world: float = (document.width - 1) * shaping.CELL
    return [[0.0, 0.0], [side_world, 0.0], [side_world, side_world], [0.0, side_world]]


@pytest.mark.parametrize("width_world", ROUND_24_CANYON_WIDTHS_WORLD)
def test_round_24_canyon_warns_at_half_width(width_world: float) -> None:
    context: AgentContext = make_context()
    warnings: list[str] = tools_terrain.path_shape_warnings(
        context.document, np.asarray(ROUND_24_CANYON_POINTS_WORLD), width_world)
    assert warnings and "half the width" in warnings[0]


@pytest.mark.parametrize("points", ROUND_24_RIDGES_WORLD)
def test_round_24_border_ridges_warn(points: tuple[tuple[float, float], ...]) -> None:
    context: AgentContext = make_context()
    assert tools_terrain.path_shape_warnings(context.document, np.asarray(points), ROUND_24_RIDGE_WIDTH_WORLD)


@pytest.mark.parametrize("tool,kind", (("shape_landform", "ridges"), ("shape_landform", "canyon"), ("carve_path", "Cliff")))
def test_second_straight_polyline_refuses_even_across_tools_and_undo(tool: str, kind: str) -> None:
    context: AgentContext = make_context()
    points: list[list[float]] = [list(point) for point in ROUND_24_RIDGES_WORLD[0]]
    arguments: dict[str, Any] = {"points": points, "width": ROUND_24_RIDGE_WIDTH_WORLD}
    if tool == "shape_landform":
        arguments.update(kind=kind, amplitude=CANYON_AMPLITUDE_WORLD, feature_scale=FEATURE_SCALE_WORLD,
                         edge_roughness=EDGE_ROUGHNESS_RATIO, seed=SEED, dress_walls=False)
    else:
        arguments["recipe"] = kind
    result: ToolResult = run_tool(context, tool, arguments)
    assert any("ruler straight" in warning for warning in result.data["warnings"])
    assert context.document.undo()
    before: np.ndarray = context.document.heights.copy()
    with pytest.raises(AgentToolError, match="Bend it"):
        run_tool(context, "carve_path", {"points": points[::-1], "width": ROUND_24_RIDGE_WIDTH_WORLD, "recipe": "Cliff"})
    np.testing.assert_array_equal(context.document.heights, before)
    other: AgentContext = make_context()
    assert run_tool(other, tool, arguments).data["changed"] > 0


@pytest.mark.parametrize("steep_share_ratio", REFERENCE_STEEP_SHARES_RATIO)
def test_guidance_hills_use_reference_budget_before_the_transaction(
    monkeypatch: pytest.MonkeyPatch, steep_share_ratio: float,
) -> None:
    context: AgentContext = make_context()
    context.document.set_field("map.planet_name", None, "Tatooine")
    context.game = cast(Game, object())
    bands: tuple[reference.Band, ...] = (reference.Band("steep", 0.0, 1.0, steep_share_ratio),)
    profile: reference.ReferenceProfile = cast(reference.ReferenceProfile, SimpleNamespace(
        kind="land", terrain=SimpleNamespace(slope_bands=bands)))

    def profile_planet(game: Game, planet: str, source: str) -> tuple[reference.ReferenceProfile, ...]:
        assert not context.document.script_running
        assert planet == "Tatooine" and source == "stock"
        return (profile,)

    monkeypatch.setattr(reference, "profile_planet", profile_planet)
    for index, (amplitude_world, scale_world) in enumerate(HILL_PASSES_WORLD):
        result: ToolResult | None = run_capped_landform(context, {
            "kind": "hills", "polygon": full_polygon(context.document), "amplitude": amplitude_world,
            "feature_scale": scale_world, "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED + index})
        # The broad first pass keeps enough amplitude to apply; a later pass on a map at its limit may be refused.
        assert result is not None or index > 0
        if result is None:
            continue
        limit_ratio: float = steep_share_ratio + tools_terrain.LANDFORM_STEEP_MARGIN_RATIO
        assert result.data["steep_share"] <= limit_ratio
        assert result.data["applied_amplitude_world_units"] < amplitude_world
        assert any("amplitude limited from" in warning for warning in result.data["warnings"])
        maximum_world: float = MAX_LIMITED_BROAD_AMPLITUDE_WORLD if index == 0 else MAX_LIMITED_FINE_AMPLITUDE_WORLD
        assert result.data["applied_amplitude_world_units"] < maximum_world
        assert context.document.undo()
        assert context.document.redo()


@pytest.mark.parametrize("kind", ("hills", "dunes", "ridges"))
def test_all_additive_landforms_obey_fallback_steep_budget(kind: str) -> None:
    context: AgentContext = make_context()
    result: ToolResult | None = run_capped_landform(context, {
        "kind": kind, "polygon": full_polygon(context.document), "amplitude": EXCESSIVE_AMPLITUDE_WORLD,
        "feature_scale": FEATURE_SCALE_WORLD, "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED})
    # Refused (heights untouched) also keeps the budget.
    if result is None:
        return
    assert result.data["steep_share"] <= tools_terrain.SHIPPED_P75_STEEP_SHARE_RATIO + tools_terrain.LANDFORM_STEEP_MARGIN_RATIO
    assert result.data["applied_amplitude_world_units"] < EXCESSIVE_AMPLITUDE_WORLD


def test_low_amplitude_is_kept_and_protected_seams_are_measured() -> None:
    context: AgentContext = make_context()
    original: np.ndarray = context.document.heights.copy()
    run_tool(context, "protect_region", {"polygon": [[1600., 1600.], [2100., 1600.], [2100., 2100.], [1600., 2100.]], "on": True})
    for amplitude_world in (LOW_AMPLITUDE_WORLD, RIDGE_AMPLITUDE_WORLD):
        result: ToolResult = run_tool(context, "shape_landform", {
            "kind": "hills", "polygon": full_polygon(context.document), "amplitude": amplitude_world,
            "feature_scale": FEATURE_SCALE_WORLD, "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED})
        assert result.data["steep_share"] <= result.data["steep_limit_share"]
        if amplitude_world == LOW_AMPLITUDE_WORLD:
            assert result.data["applied_amplitude_world_units"] == amplitude_world
        np.testing.assert_array_equal(context.document.heights[context.document.protected], original[context.document.protected])


@pytest.mark.parametrize("axis", (0, 1))
@pytest.mark.parametrize("seed", (2, 3, 5, 7, SEED, OTHER_SEED))
def test_smoothing_breaks_long_straight_lanes_deterministically(axis: int, seed: int) -> None:
    cells: tuple[layout_planner.Cell, ...] = tuple((index, 20) if axis == 0 else (20, index)
                                                   for index in range(LONG_ROUTE_CELLS))
    start: layout_planner.Point = layout_planner.to_world(cells[0])
    end: layout_planner.Point = layout_planner.to_world(cells[-1])
    points: tuple[layout_planner.Point, ...] = layout_planner.smooth_route_points(cells, start, end, seed)
    assert points == layout_planner.smooth_route_points(cells, start, end, seed)
    assert points != layout_planner.smooth_route_points(cells, start, end, seed + 1)
    assert points[0] == start and points[-1] == end
    array: np.ndarray = np.rint(points)
    segments: np.ndarray = np.diff(array, axis=0)
    lengths_world: np.ndarray = np.linalg.norm(segments, axis=1)
    assert lengths_world.max() <= layout_planner.MAX_STRAIGHT_ROUTE_WORLD
    cross: np.ndarray = segments[:-1, 0] * segments[1:, 1] - segments[:-1, 1] * segments[1:, 0]
    deviations_world: np.ndarray = np.abs(cross) / np.linalg.norm(array[2:] - array[:-2], axis=1)
    run_world: float = float(lengths_world[0])
    for length_world, deviation_world in zip(lengths_world[1:], deviations_world):
        run_world = run_world + float(length_world) if deviation_world <= TURN_TOLERANCE_WORLD else float(length_world)
        assert run_world <= layout_planner.MAX_STRAIGHT_ROUTE_WORLD
    lateral_axis: int = 0 if axis == 0 else 1
    assert np.max(np.abs(array[:, lateral_axis] - ROUTE_OFFSET_WORLD)) <= np.ceil(MAX_ROUTE_JITTER_WORLD)


def test_existing_overbudget_ground_raises_the_limit_instead_of_refusing() -> None:
    context: AgentContext = make_context()
    heights: np.ndarray = np.indices(context.document.heights.shape)[1].astype(np.int16)
    heights *= EXCESSIVE_HEIGHT_STEP_RAW_UNITS
    window: shaping.Window = shaping.Window(slice(0, heights.shape[0]), slice(0, heights.shape[1]),
        np.ones(heights.shape, dtype=np.float32), heights.astype(np.float64) * context.document.height_scale)
    playable: np.ndarray = np.ones(heights.shape, dtype=bool)
    limited: terrain_noise.SteepShareLimit = terrain_noise.limit_landform_steep_share(
        heights, window, context.document.height_scale, tools_terrain.SHIPPED_P75_STEEP_SHARE_RATIO,
        STEEP_THRESHOLD_DEGREES, playable)
    assert limited.playable_steep_share_before > tools_terrain.SHIPPED_P75_STEEP_SHARE_RATIO
    assert limited.limit_share == limited.playable_steep_share_before
    assert limited.playable_steep_share_after <= limited.limit_share


@pytest.mark.parametrize("seed", (0, SEED))
def test_dune_frame_passes_rim_metrics_crosses_bounds_and_undoes(seed: int) -> None:
    context: AgentContext = make_context()
    for index, (amplitude_world, scale_world) in enumerate(DUNE_INTERIOR_PASSES_WORLD):
        run_tool(context, "shape_landform", {"kind": "hills", "polygon": full_polygon(context.document),
            "amplitude": amplitude_world, "feature_scale": scale_world, "edge_roughness": EDGE_ROUGHNESS_RATIO,
            "seed": SEED + index})
    before: np.ndarray = context.document.heights.copy()
    sidecar_before: object = context.document.sidecar
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "dunes", "seed": seed})
    assert result.data["cohort_misses"] == []
    assert result.data["hill_vertices_in_play_area"] > 0
    assert result.data["spur_vertices_in_play_area"] > 0
    assert result.data["play_area_edits_outside_frame"] == 0
    profile: census.RimProfile = census.measure_rim_profile(context.document)
    for name, bounds in tools_frame.COHORT_RANGES["dunes"].items():
        assert bounds.minimum is None or profile[name] >= bounds.minimum
        assert bounds.maximum is None or profile[name] <= bounds.maximum
    built: np.ndarray = context.document.heights.copy()
    revision_before: object = context.document.revision
    none: ToolResult = run_tool(context, "frame_map", {"frame_type": "none"})
    assert none.data["changed"] == 0 and context.document.revision == revision_before
    np.testing.assert_array_equal(context.document.heights, built)
    assert context.document.undo()
    np.testing.assert_array_equal(context.document.heights, before)
    assert context.document.sidecar == sidecar_before
    repeated: ToolResult = run_tool(context, "frame_map", {"frame_type": "dunes", "seed": seed})
    np.testing.assert_array_equal(context.document.heights, built)
    assert repeated.data["masses"] == result.data["masses"]


def test_dune_detail_has_bounded_amplitude_and_lobed_support() -> None:
    context: AgentContext = make_context()
    play: frame_builder.PlayRect = tools_frame.read_play_rect(context.document)[0]
    geometry: frame_builder.MapGeometry = frame_builder.describe_geometry(context.document.heights.shape, play, SEED)
    request: frame_builder.FrameRequest = frame_builder.FrameRequest("dunes", 3, 4, 3, SEED)
    layout: frame_builder.FrameLayout = frame_builder.plan_frame(request, geometry, (),
        tools_frame.MARKER_CLEARANCE_WORLD, tools_frame.MIN_RIM_HILL_HEIGHT_WORLD)
    lobes_world: np.ndarray = np.maximum(frame_builder.build_mass_field(geometry, layout, 1.0),
        frame_builder.build_spur_field(geometry, layout, 1.0))
    field_world: np.ndarray = frame_builder.build_frame_field("dunes", geometry, layout, 1.0,
        frame_builder.build_spur_field(geometry, layout, 1.0), seed=SEED)
    assert np.all(field_world[lobes_world == 0] == 0)
    assert np.max(field_world - lobes_world) <= frame_builder.DUNE_FRAME_MAX_AMPLITUDE_WORLD
    assert np.any(field_world[geometry.outside_play_ratio == 0] > 0)


def configured_game_root() -> Path:
    configured: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    if configured is None or not (Path(configured) / "Data").is_dir():
        pytest.skip("Set TEDEDIT_GAME_ROOT for shipped-map W7 calibration")
    return Path(configured)


@pytest.mark.parametrize("planet", ("Tatooine", "Endor"))
def test_shipped_planet_profile_limits_cumulative_hills(planet: str) -> None:
    game: Game = headless.load_game(configured_game_root())
    # Finish stock reads before creating the editable map, keeping calibration memory bounded.
    profile: reference.ReferenceProfile = next(profile for profile in reference.profile_planet(game, planet, "stock")
                                               if profile.kind == "land")
    assert profile.terrain is not None
    budget_ratio: float = sum(band.area_share for band in profile.terrain.slope_bands
                              if band.name in ("steep", "cliff")) + tools_terrain.LANDFORM_STEEP_MARGIN_RATIO
    context: AgentContext = make_context()
    context.game = game
    context.document.set_field("map.planet_name", None, planet)
    for index, (amplitude_world, scale_world) in enumerate(HILL_PASSES_WORLD):
        result: ToolResult | None = run_capped_landform(context, {
            "kind": "hills", "polygon": full_polygon(context.document), "amplitude": amplitude_world,
            "feature_scale": scale_world, "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED + index})
        assert result is not None or index > 0
        if result is None:
            continue
        assert result.data["steep_limit_share"] == pytest.approx(budget_ratio)
        assert result.data["steep_share"] <= budget_ratio
        assert result.data["applied_amplitude_world_units"] < amplitude_world


def test_all_shipped_land_maps_pass_their_own_steep_budget(tmp_path: Path) -> None:
    game: GameData = GameData(configured_game_root(), cache_root=tmp_path / "cache")
    map_paths: list[str] = game.list("DATA/ART/MAPS/_MP_LAND_*.TED")
    assert map_paths, "configured game must supply shipped land skirmish maps"
    for map_path in map_paths:
        document: MapDocument = MapDocument.from_bytes(game.read(map_path), persist_cache=False)
        terrain: reference.Terrain = reference.compute_terrain(document)
        budget_ratio: float = sum(band.area_share for band in terrain.slope_bands
                                  if band.name in ("steep", "cliff")) + tools_terrain.LANDFORM_STEEP_MARGIN_RATIO
        rows: slice = slice(0, document.heights.shape[0])
        cols: slice = slice(0, document.heights.shape[1])
        window: shaping.Window = shaping.Window(rows, cols, np.ones(document.heights.shape, dtype=np.float32),
            document.heights.astype(np.float64) * document.height_scale)
        limited: terrain_noise.SteepShareLimit = terrain_noise.limit_landform_steep_share(
            document.heights, window, document.height_scale, budget_ratio, STEEP_THRESHOLD_DEGREES,
            census._build_rim_playable_mask(document))
        # Felucia's playable area is steeper than its whole-map budget; the limit then starts from its own share.
        assert limited.limit_share == max(budget_ratio, limited.playable_steep_share_before), map_path
        assert limited.amplitude_ratio == 1.0 and limited.playable_steep_share_after <= limited.limit_share, map_path
        del document


@pytest.mark.parametrize("tool", ("shape_landform", "carve_path"))
def test_failed_edit_does_not_consume_an_undelivered_straight_warning(
    monkeypatch: pytest.MonkeyPatch, tool: str,
) -> None:
    context: AgentContext = make_context()
    points: list[list[float]] = [list(point) for point in ROUND_24_RIDGES_WORLD[0]]
    arguments: dict[str, Any] = {"points": points, "width": ROUND_24_RIDGE_WIDTH_WORLD}
    if tool == "shape_landform":
        arguments.update(kind="ridges", amplitude=RIDGE_AMPLITUDE_WORLD, feature_scale=FEATURE_SCALE_WORLD,
                         edge_roughness=EDGE_ROUGHNESS_RATIO, seed=SEED)
    else:
        arguments["recipe"] = "Cliff"

    def refuse_write(*arguments: object, **keywords: object) -> None:
        raise AgentToolError("synthetic edit failure")

    before: np.ndarray = context.document.heights.copy()
    with monkeypatch.context() as failure_patch:
        if tool == "shape_landform":
            failure_patch.setattr(tools_terrain, "_apply_window", refuse_write)
        else:
            failure_patch.setattr(context.document, "apply_path", refuse_write)
        with pytest.raises(AgentToolError, match="synthetic edit failure"):
            run_tool(context, tool, arguments)
    np.testing.assert_array_equal(context.document.heights, before)
    first: ToolResult = run_tool(context, tool, arguments)
    assert any("ruler straight" in warning for warning in first.data["warnings"])
    with pytest.raises(AgentToolError, match="Bend it"):
        run_tool(context, tool, arguments)

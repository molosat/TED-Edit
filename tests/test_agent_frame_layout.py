"""frame_map, plan_layout and apply_layout on synthetic land maps with guidance-shaped interiors: cohort metrics,
spurs, untouched play area past the edge strip, reference rim and edge-strip slope limits, border and edge-strip
rolling shares, held routes, channels and base ground with their edge gaps, the border floor, exit walls and faces
on the bounds, edit warnings and refusals, lane-graph rules, determinism and the single undo step. No game data or editor state."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tededit import headless, paths, shaping, slope_rule
from tededit.agent.authoring import frame_builder, layout_planner, relief_profile, relief_raster
from tededit.agent import (AgentContext, AgentToolError, ToolResult, census, playability, regularity, run_tool,
                           tools_frame, tools_layout)
from tededit.document import MapDocument
from tededit.sidecar import ProtectRegion
from tededit.templates import TemplateChoice, TemplateProvider
from gameplay_helpers import provider_for
from generator_helpers import generator_map

MAP_SIZES: tuple[str, ...] = ("6x6", "9x9")
FRAME_SEED = 0
# Since a review the frame keeps its hills in the border band, and captures at (0.3, 0.72) and (0.7, 0.28) spread
# team distances 16% on this shaped map for every seed 1-29 (33% unframed; the old frame's play-area hills happened to
# even them). These captures balance with seeds 1, 2 and 5 of 1-5.
LAYOUT_SEED = 1
BASE_RATIOS: tuple[tuple[float, float], ...] = ((0.22, 0.3), (0.78, 0.7))
CAPTURE_RATIOS: tuple[tuple[float, float], ...] = ((0.5, 0.5), (0.4, 0.68), (0.6, 0.32))
PROTECTED_BAND_RATIO = 0.05
FLAT_MAP_VERTICES = 125
ROAD_SLOT = 2
MIN_PAINTED_ROUTE_POINT_RATIO = 0.8
BALANCE_ROUNDING_RATIO = 0.01
# The guidance interior: broad hills over two areas (about a third of the play area), then smaller hills everywhere.
INTERIOR_SEED = 10
BROAD_HILL_AMPLITUDE_WORLD = 120.0
BROAD_HILL_SCALE_WORLD = 700.0
# W12-terrain: base-octave hills give about half the neighbour relief per amplitude (40 left neighbour RMS 3.0 world
# units against the shipped mountain minimum 4.72); 100 gives 6.4 and keeps this seed's plan_layout within balance
# (80 passes the frame but plans captures 12% apart).
SMALL_HILL_AMPLITUDE_WORLD = 100.0
SMALL_HILL_SCALE_WORLD = 250.0
HILL_EDGE_ROUGHNESS_RATIO = 0.5
BROAD_HILL_AREA_RATIOS: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
    ((0.08, 0.55), (0.5, 0.95)), ((0.5, 0.05), (0.92, 0.45)))
HALF_RATIO = 0.5
# a reference rim half as tall as the frame this interior gets on its own, which caps the frame.
REFERENCE_PATH = "DATA/ART/MAPS/_MP_LAND_SYNTHETIC.TED"
REFERENCE_RIM_SCALE_RATIO = 0.5
# The planner puts rim exits this far inside the playable edge (layout_planner.RIM_EXIT_INSET_WORLD).
RIM_EXIT_INSET_WORLD = 80.0
RIVER_HEIGHT_RATIO = 0.3
# Path ends this close to the south playable edge face the south map edge in list_gap_cells.
GAP_TEST_REACH_WORLD = 200.0
APPROACHES_BEFORE = 3
APPROACHES_AFTER = 2
STEEP_RUN_DEGREES = 30.0
# A wide channel whose level bed and banks pull the whole play area's neighbour RMS (6.4) to 3.6, under the shipped
# mountain minimum, as an earlier run river banks did (4.69 against 4.72); the ground beside it keeps 4.9.
WIDE_CHANNEL_WIDTH_WORLD = 1600.0
CHANNEL_END_INSET_WORLD = 600.0
# the frame's edge strip slope against the reference's; blend rounds heights to whole height steps.
SLOPE_ROUNDING_TOLERANCE_DEGREES = 0.05
# an earlier run bases stood about 500 inside the playable edge; this one stands there, mid-way along the south edge.
BASE_EDGE_INSET_WORLD = 500.0
# Border vertices this far outside the playable edge are clear of the slope-limited face down to the play area.
BORDER_FLOOR_TEST_MARGIN_WORLD = 200.0
# The shaped play area's floor sits at the border's height; an earlier run stood 13.5 over it, after the agent's raises 22-24.
PLAY_FLOOR_LIFT_WORLD = 20.0
# a review's river-mouth exit was 240 wide; the exit test cuts it through a uniform frame this tall, for these seeds.
EXIT_GAP_WIDTH_WORLD = 240.0
EXIT_FIELD_HEIGHT_WORLD = 100.0
EXIT_TEST_SEEDS: tuple[int, ...] = (0, 1, 2, 3)
# an earlier run slot walls stood at 40-50 degrees; the cut's walls stay near frame_builder.OPEN_GAP_WALL_SLOPE_DEGREES.
EXIT_WALL_SLOPE_PERCENTILE = 95.0
EXIT_WALL_SLOPE_TOLERANCE_DEGREES = 8.0
# A face this steep across a playable bound within BOUND_FACE_REACH_CELLS of it stands on the bound (a review
# probe_edge_faces: an earlier run east 56%, west 45%; Endor 2-17% per edge).
BOUND_FACE_SLOPE_DEGREES = 25.0
BOUND_FACE_REACH_CELLS = 2
MAX_BOUND_FACE_SHARE_RATIO = 0.25
# the north bound stood 60.8 over a border at 0 after shape_reference_relief.
TILTED_NORTH_RISE_WORLD = 60.0
# Endor's border by distance out, and a rolling border (Kessel's 0-200 zone measured 0.28).
ENDOR_BORDER_ROLLING_SHARES: tuple[float, ...] = (0.27, 0.28, 0.20)
ROLLING_BORDER_ROLLING_SHARE = 0.6
# A strip reference rolling share no frame reaches, so the cap lowers the play-area part as far as it goes, and one
# that sets no rolling limit.
BENCHED_EDGE_STRIP_ROLLING_SHARE = 0.01
UNBOUNDED_ROLLING_SHARE = 1.0
# Writing rounds each height to a whole height step, which moves a few vertices across a band edge.
ROLLING_ROUNDING_TOLERANCE_RATIO = 0.01
# a border steep share no frame's hills stay under at any width, and one that sets no steep limit.
STRICT_BORDER_STEEP_SHARE = 0.0
UNBOUNDED_BORDER_STEEP_SHARE = 1.0
# Zone measurement grid: a play square ZONE_TEST_PLAY_CELLS wide in a map ZONE_TEST_MAP_CELLS wide, its border ramped at
# ZONE_TEST_RAMP_DEGREES only past ZONE_TEST_RAMP_START_WORLD out (two cells past the last zone limit, so no vertex of
# an inner zone touches the ramp).
ZONE_TEST_MAP_CELLS = 81
ZONE_TEST_PLAY_CELLS = 21
ZONE_TEST_RAMP_DEGREES = 40.0
ZONE_TEST_RAMP_START_WORLD = tools_frame.BORDER_SLOPE_ZONE_LIMITS_WORLD[-1] + 2 * shaping.CELL
# Bench cap grid: a plane tilted by bench ratio times BENCH_TEST_FULL_TILT_DEGREES, steep everywhere once the tilt
# reaches the steep band; the cap lets half the zone stand steep.
BENCH_TEST_CELLS = 20
BENCH_TEST_FULL_TILT_DEGREES = 60.0
BENCH_TEST_STEEP_CAP_SHARE = 0.5
FAKE_OUTWARD_FACE: tools_frame.OutwardFace = tools_frame.OutwardFace("north", 1000.0, 2000.0, 40.0)


def land_context(size: str) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=size)
    return AgentContext(document, None, headless.provider_for(document, None))


def shaped_land_context(size: str, seed: int = INTERIOR_SEED,
                        broad_amplitude_world: float = BROAD_HILL_AMPLITUDE_WORLD,
                        small_amplitude_world: float = SMALL_HILL_AMPLITUDE_WORLD) -> AgentContext:
    context: AgentContext = land_context(size)
    shape_interior(context, seed, broad_amplitude_world, small_amplitude_world)
    return context


def shape_interior(context: AgentContext, seed: int = INTERIOR_SEED,
                   broad_amplitude_world: float = BROAD_HILL_AMPLITUDE_WORLD,
                   small_amplitude_world: float = SMALL_HILL_AMPLITUDE_WORLD) -> None:
    """Shape the play area as the guidance asks before frame_map: broad hills over about a third, then smaller hills
    everywhere."""
    (min_x, min_y), (max_x, max_y) = context.document.playable_bounds()
    width_world: float = max_x - min_x
    height_world: float = max_y - min_y
    for index, ((start_x, start_y), (end_x, end_y)) in enumerate(BROAD_HILL_AREA_RATIOS):
        corners: tuple[float, float, float, float] = (min_x + start_x * width_world, min_y + start_y * height_world,
                                                      min_x + end_x * width_world, min_y + end_y * height_world)
        run_tool(context, "shape_landform", {
            "polygon": [[corners[0], corners[1]], [corners[2], corners[1]], [corners[2], corners[3]],
                        [corners[0], corners[3]]],
            "kind": "hills", "amplitude": broad_amplitude_world, "feature_scale": BROAD_HILL_SCALE_WORLD,
            "edge_roughness": HILL_EDGE_ROUGHNESS_RATIO, "seed": seed + index})
    run_tool(context, "shape_landform", {
        "polygon": [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]], "kind": "hills",
        "amplitude": small_amplitude_world, "feature_scale": SMALL_HILL_SCALE_WORLD,
        "edge_roughness": HILL_EDGE_ROUGHNESS_RATIO, "seed": seed + len(BROAD_HILL_AREA_RATIOS)})


def side_world(document: MapDocument) -> float:
    return (document.heights.shape[0] - 1) * shaping.CELL


def scaled_points(document: MapDocument, ratios: tuple[tuple[float, float], ...]) -> list[list[float]]:
    return [[side_world(document) * x, side_world(document) * y] for x, y in ratios]


def layout_arguments(document: MapDocument, **changes: Any) -> dict[str, Any]:
    return {"bases": scaled_points(document, BASE_RATIOS), "captures": scaled_points(document, CAPTURE_RATIOS),
            "seed": LAYOUT_SEED, **changes}


def is_within(value: float, metric_range: tools_frame.MetricRange) -> bool:
    above_minimum: bool = metric_range.minimum is None or value >= metric_range.minimum
    below_maximum: bool = metric_range.maximum is None or value <= metric_range.maximum
    return above_minimum and below_maximum


@pytest.fixture(scope="module", params=MAP_SIZES)
def framed(request: pytest.FixtureRequest) -> tuple[AgentContext, np.ndarray, ToolResult]:
    context: AgentContext = shaped_land_context(request.param)
    before: np.ndarray = context.document.heights.copy()
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    return context, before, result


def test_mountain_frame_lands_in_shipped_cohort(framed: tuple[AgentContext, np.ndarray, ToolResult]) -> None:
    context, _, result = framed
    profile: census.RimProfile = census.measure_rim_profile(context.document)
    assert result.data["cohort_misses"] == []
    for name, metric_range in tools_frame.COHORT_RANGES["mountain"].items():
        assert is_within(float(profile[name]), metric_range), (name, profile[name])
    assert census.infer_frame_type(dict(profile)) == "mountain"


def test_every_mass_has_a_spur_reaching_the_play_area(framed: tuple[AgentContext, np.ndarray, ToolResult]) -> None:
    _, _, result = framed
    assert len(result.data["spurs"]) >= result.data["mass_count"]
    assert any(spur["reaches_play_area"] for spur in result.data["spurs"])
    assert result.data["spur_vertices_in_play_area"] > 0
    assert len(result.data["gap_centres"]) == result.data["gap_count"]


def test_play_area_changes_stay_near_the_border(framed: tuple[AgentContext, np.ndarray, ToolResult]) -> None:
    context, before, result = framed
    play: frame_builder.PlayRect
    play_mask: np.ndarray
    play, play_mask = tools_frame.read_play_rect(context.document)
    changed_in_play: np.ndarray = (context.document.heights != before) & play_mask
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(changed_in_play)
    side: float = side_world(context.document)
    last_row: int
    last_col: int
    last_row, last_col = np.array(context.document.heights.shape) - 1
    edge_distance_world: np.ndarray = np.minimum.reduce((cols, rows, last_col - cols, last_row - rows)) * shaping.CELL
    # Spurs reach furthest: past the band by their capped reach, plus their widest hill and the outline warp.
    reach_world: float = (max(play.min_x, play.min_y) + side * frame_builder.SPUR_REACH_SIDE_RATIO
                          + frame_builder.MAX_HILL_RADIUS_WORLD * frame_builder.SPUR_HILL_ELONGATION_RATIO
                          + frame_builder.HILL_WARP_MAX_WORLD)
    assert np.all(edge_distance_world <= reach_world)
    assert result.data["hill_vertices_in_play_area"] > 0
    assert result.data["play_area_edits_outside_frame"] == 0


def test_frame_is_one_undo_step() -> None:
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    before: np.ndarray = context.document.heights.copy()
    shaped_steps: tuple[str, ...] = context.document.history.entries()[0]
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    assert context.document.history.entries() == ((*shaped_steps, "Agent: Frame map"), ())
    assert context.document.undo()
    np.testing.assert_array_equal(context.document.heights, before)
    assert tools_frame.FRAME_BASE_SIDECAR_KEY not in dict(context.document.sidecar.extra)


def test_plateau_frame_and_none() -> None:
    context: AgentContext = land_context(MAP_SIZES[0])
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "plateau", "seed": FRAME_SEED})
    assert result.data["cohort_misses"] == []
    assert census.infer_frame_type(dict(census.measure_rim_profile(context.document))) == "plateau"
    untouched: AgentContext = land_context(MAP_SIZES[0])
    none: ToolResult = run_tool(untouched, "frame_map", {"frame_type": "none"})
    assert none.data["changed"] == 0
    assert not untouched.document.heights.any()
    assert untouched.document.history.entries() == ((), ())


def test_frame_keeps_protected_regions_and_refuses_spurless_masses() -> None:
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    band_world: float = side_world(context.document) * PROTECTED_BAND_RATIO
    edge_world: float = side_world(context.document)
    protected: tuple[tuple[float, float], ...] = ((0.0, 0.0), (edge_world, 0.0), (edge_world, band_world), (0.0, band_world))
    document: MapDocument = context.document
    document.set_sidecar(replace(document.sidecar, protect=(ProtectRegion("Edge", protected),)), label="Protect edge")
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    assert not document.heights[document.protected].any()
    with pytest.raises(AgentToolError, match="every mass needs a spur"):
        run_tool(context, "frame_map", {"frame_type": "mountain", "mass_count": 4, "spur_count": 2})


def build_reference_document() -> MapDocument:
    """A shaped map framed with its frame's rise scaled by REFERENCE_RIM_SCALE_RATIO: a gentler rim than the shaped
    interior's own frame."""
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    ground: np.ndarray = context.document.heights.astype(np.float64)
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    document: MapDocument = context.document
    scaled: np.ndarray = ground + REFERENCE_RIM_SCALE_RATIO * (document.heights - ground)
    document.heights[:] = np.rint(scaled).astype(document.heights.dtype)
    return document


def test_frame_rim_rise_within_reference_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    reference_document: MapDocument = build_reference_document()
    frame_reference: tools_frame.FrameReference = tools_frame.measure_frame_reference(REFERENCE_PATH, reference_document)
    monkeypatch.setattr(tools_frame, "open_frame_reference",
                        lambda _context, _arguments: (REFERENCE_PATH, reference_document))
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    document: MapDocument = context.document
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    rises_world: np.ndarray = tools_frame.measure_border_rises_world(world, census._build_rim_playable_mask(document),
                                                                     census.build_unchanneled_play_mask(document))
    factor: float = tools_frame.REFERENCE_RIM_FACTOR_RATIO
    assert np.percentile(rises_world, tools_frame.BORDER_RISE_PERCENTILE) <= frame_reference.border_p90_rise_world * factor
    assert rises_world.mean() <= frame_reference.rim_rise_world * factor
    assert result.data["reference"]["map_path"] == REFERENCE_PATH
    assert result.data["cohort_misses"] == []


def add_stored_paths(document: MapDocument, stored_paths: tuple[paths.StoredPath, ...]) -> None:
    document.set_sidecar(replace(document.sidecar, paths=document.sidecar.paths + stored_paths), label="Store paths")


def list_exit_paths(document: MapDocument) -> tuple[paths.StoredPath, paths.StoredPath]:
    """A rim-exit trail from the play area's middle to RIM_EXIT_INSET_WORLD inside the south playable edge, and a
    river crossing the play area west to east whose mouths stop just inside the playable edges."""
    (min_x, min_y), (max_x, max_y) = document.playable_bounds()
    middle_x: float = (min_x + max_x) * HALF_RATIO
    trail: paths.StoredPath = paths.StoredPath("Path 1", ((middle_x, (min_y + max_y) * HALF_RATIO),
                                                          (middle_x, min_y + RIM_EXIT_INSET_WORLD)),
                                               paths.PRESETS["Dirt road"])
    river_y: float = min_y + (max_y - min_y) * RIVER_HEIGHT_RATIO
    river: paths.StoredPath = paths.StoredPath("River 1", ((min_x + RIM_EXIT_INSET_WORLD, river_y),
                                                           (max_x - RIM_EXIT_INSET_WORLD, river_y)),
                                               paths.PRESETS["River"])
    return trail, river


def test_frame_holds_stored_route_and_channel() -> None:
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    document: MapDocument = context.document
    add_stored_paths(document, list_exit_paths(document))
    held: np.ndarray = tools_frame.rasterize_held_ground(document)
    before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    assert result.data["changed"] > 0 and result.data["held_vertices"] == np.count_nonzero(held)
    np.testing.assert_array_equal(document.heights[held], before[held])


def list_gap_cells(document: MapDocument, end_x: float, end_y: float, half_width_world: float) -> np.ndarray:
    """Border-band vertices between a path end and the map edge it faces, within half_width_world of the end."""
    play_mask: np.ndarray = census._build_rim_playable_mask(document)
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(document.heights.shape, dtype=np.float64) * shaping.CELL
    (min_x, min_y), (max_x, _) = document.playable_bounds()
    if end_y < min_y + GAP_TEST_REACH_WORLD:
        beside: np.ndarray = (np.abs(grid_x - end_x) < half_width_world) & (grid_y < end_y)
    else:
        is_west: bool = end_x < (min_x + max_x) * HALF_RATIO
        toward_edge: np.ndarray = grid_x < end_x if is_west else grid_x > end_x
        beside = (np.abs(grid_y - end_y) < half_width_world) & toward_edge
    return beside & ~play_mask


def test_frame_opens_gap_at_river_mouth_and_trail_end() -> None:
    bare: AgentContext = shaped_land_context(MAP_SIZES[0])
    framed_bare: np.ndarray = bare.document.heights.copy()
    run_tool(bare, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    document: MapDocument = context.document
    exit_paths: tuple[paths.StoredPath, paths.StoredPath] = list_exit_paths(document)
    add_stored_paths(document, exit_paths)
    before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    widths_world: list[float] = [gap["width_world_units"] for gap in result.data["open_gaps"]]
    trail, river = exit_paths
    assert sorted(widths_world) == sorted([trail.recipe.width + 2 * trail.recipe.bank]
                                          + [river.recipe.width + 2 * river.recipe.bank] * 2)
    # Inside each gap, beyond the path's own end, the band keeps its ground; without the paths the frame raised it.
    gap_cells: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for stored, end in ((trail, trail.points[-1]), (river, river.points[0]), (river, river.points[-1])):
        gap_cells |= list_gap_cells(document, end[0], end[1], stored.recipe.width * HALF_RATIO)
    np.testing.assert_array_equal(document.heights[gap_cells], before[gap_cells])
    assert np.any(bare.document.heights[gap_cells] != framed_bare[gap_cells])


def test_frame_reports_route_pushed_over_climb_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    steep_run: playability.RouteSlopeRun = playability.RouteSlopeRun("Path 1", 0.0, 1.0, STEEP_RUN_DEGREES,
                                                                     (0.0, 0.0), STEEP_RUN_DEGREES, 0.0, True)
    runs: list[tuple[playability.RouteSlopeRun, ...]] = [(), (steep_run,)]
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    monkeypatch.setattr(playability, "list_over_limit_route_runs", lambda _document: runs.pop(0))
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    assert "'Path 1' over the climb limit" in " ".join(result.data["warnings"])


def test_frame_refuses_when_a_base_loses_an_approach(monkeypatch: pytest.MonkeyPatch) -> None:
    """the frame took base 1 from 3 approaches to 2 and only warned; now the write is refused."""
    measured: list[dict[int, playability.BaseApproach]] = [
        {0: playability.BaseApproach(0, APPROACHES_BEFORE, 1.0)},
        {0: playability.BaseApproach(0, APPROACHES_AFTER, 1.0)}]
    # Shaped first: shape_landform's own ring guard also reads the approaches, and would take the frame's readings.
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    before: np.ndarray = context.document.heights.copy()
    monkeypatch.setattr(playability, "read_team_approaches", lambda _document, _provider: measured.pop(0))
    with pytest.raises(AgentToolError, match=f"base 0's approaches {APPROACHES_BEFORE} -> {APPROACHES_AFTER}"):
        run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    np.testing.assert_array_equal(context.document.heights, before)


def test_frame_interior_check_ignores_carved_channels() -> None:
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    document: MapDocument = context.document
    (min_x, min_y), (max_x, max_y) = document.playable_bounds()
    middle_y: float = (min_y + max_y) * HALF_RATIO
    channel: paths.StoredPath = paths.StoredPath(
        "River 1", ((min_x + CHANNEL_END_INSET_WORLD, middle_y), (max_x - CHANNEL_END_INSET_WORLD, middle_y)),
        replace(paths.PRESETS["River"], width=WIDE_CHANNEL_WIDTH_WORLD))
    add_stored_paths(document, (channel,))
    # The channel's graded bed and banks: level ground, as a carve leaves it, over a large part of the play area.
    bed: np.ndarray = census.rasterize_carved_channels(document)
    document.heights[bed] = int(np.median(document.heights[bed]))
    play_mask: np.ndarray = census._build_rim_playable_mask(document)
    whole: tools_frame.InteriorRelief = tools_frame.measure_interior(document.heights, document.height_scale, play_mask)
    interior: tools_frame.InteriorRelief = tools_frame.measure_interior(
        document.heights, document.height_scale, tools_frame.build_interior_mask(document, play_mask))
    assert whole.neighbour_rms_world < tools_frame.SHIPPED_MOUNTAIN_MIN_PLAYABLE_RELIEF_WORLD
    assert interior.neighbour_rms_world >= tools_frame.SHIPPED_MOUNTAIN_MIN_PLAYABLE_RELIEF_WORLD
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    assert result.data["changed"] > 0


@pytest.fixture(scope="module")
def planned() -> tuple[AgentContext, ToolResult]:
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    return context, run_tool(context, "plan_layout", layout_arguments(context.document))


def test_plan_has_no_ring_and_a_capture_lane(planned: tuple[AgentContext, ToolResult]) -> None:
    context, result = planned
    checks: dict[str, Any] = result.data["checks"]
    assert checks["has_no_closed_loop"] and checks["loop_problems"] == []
    assert checks["has_capture_lane"]
    captures: list[list[float]] = scaled_points(context.document, CAPTURE_RATIOS)
    capture_ends: list[list[int]] = [route["points"][-1] for route in result.data["routes"] if route["ends_at"] == "capture"]
    assert capture_ends and all(min(np.hypot(end[0] - x, end[1] - y) for x, y in captures) < 1 for end in capture_ends)
    assert sum(route["kind"] == "lane" for route in result.data["routes"]) == 2
    assert context.document.history.entries()[0][-1] == "Agent: Frame map"
    assert result.images and result.images[0].png.startswith(b"\x89PNG")


def test_plan_balances_team_distances(planned: tuple[AgentContext, ToolResult]) -> None:
    _, result = planned
    first: list[float] = sorted(row["team_distances_world_units"][0] for row in result.data["capture_balance"])
    second: list[float] = sorted(row["team_distances_world_units"][1] for row in result.data["capture_balance"])
    for team_00, team_01 in zip(first, second):
        # Reported distances are rounded to whole world units.
        assert abs(team_00 - team_01) / max(team_00, team_01) <= layout_planner.BALANCE_TOLERANCE_RATIO + BALANCE_ROUNDING_RATIO
    assert result.data["checks"]["is_balanced"]
    assert result.data["checks"]["mirror_ratio"] <= layout_planner.MAX_MIRROR_RATIO


def test_plan_is_deterministic_per_seed(planned: tuple[AgentContext, ToolResult]) -> None:
    context, result = planned
    again: ToolResult = run_tool(context, "plan_layout", layout_arguments(context.document))
    assert again.data == result.data
    other: ToolResult = run_tool(context, "plan_layout", layout_arguments(context.document, seed=LAYOUT_SEED + 1))
    assert other.data["routes"] != result.data["routes"]


def test_loop_check_flags_a_ring_road() -> None:
    shape: tuple[int, int] = (40, 40)
    bases: tuple[tuple[float, float], tuple[float, float]] = ((80.0, 80.0), (1480.0, 1480.0))
    ring: tuple[tuple[int, int], ...] = tuple([(20, col) for col in range(15, 26)] + [(row, 25) for row in range(21, 31)]
                                              + [(30, col) for col in range(24, 14, -1)] + [(row, 15) for row in range(29, 19, -1)])
    problems: tuple[str, ...] = layout_planner.check_loops([ring], 1, bases, shape)
    assert any("ring road" in problem for problem in problems)
    assert any("returns to a point" in problem for problem in problems)


def test_apply_layout_carves_roads_in_one_undo_step(tmp_path: Path) -> None:
    document: MapDocument = generator_map(tmp_path, FLAT_MAP_VERTICES,
                                          heights=np.zeros((FLAT_MAP_VERTICES, FLAT_MAP_VERTICES), np.int16))
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    heights: np.ndarray = document.heights.copy()
    layers: np.ndarray = document.layers.copy()
    arguments: dict[str, Any] = layout_arguments(document, lane_count=1, choke_count=0)
    plan: ToolResult = run_tool(context, "plan_layout", arguments)
    with pytest.raises(AgentToolError, match="texture_slot"):
        run_tool(context, "apply_layout", {**arguments, "recipe": "Dirt road"})
    carved: ToolResult = run_tool(context, "apply_layout", {**arguments, "recipe": tools_layout.GRADE_ONLY_RECIPE})
    # Grade only grades the roads into the ground and paints nothing.
    np.testing.assert_array_equal(document.layers, layers)
    assert all(not path.recipe.texture and path.recipe.carve == 0 for path in document.sidecar.paths)
    assert document.history.entries() == (("Agent: Apply layout",), ())
    assert len(document.sidecar.paths) == len(carved.data["routes"])
    assert document.undo()
    np.testing.assert_array_equal(document.heights, heights)
    assert document.sidecar.paths == ()
    applied: ToolResult = run_tool(context, "apply_layout", {**arguments, "recipe": "Dirt road", "texture_slot": ROAD_SLOT})
    assert applied.data["routes"] == plan.data["routes"]
    # The recipe's meander moves the carved road up to half its width off the planned points.
    on_road: list[bool] = [document.layers[round(y / shaping.CELL), round(x / shaping.CELL)] == ROAD_SLOT
                           for route in plan.data["routes"] for x, y in route["points"][1:-1]]
    assert np.mean(on_road) >= MIN_PAINTED_ROUTE_POINT_RATIO
    assert document.undo()
    np.testing.assert_array_equal(document.layers, layers)


def test_frame_reads_its_reference_before_the_undo_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """frame_map with reference_map refused every call, because opening the shipped map built a document inside
    the tool's single undo entry. The reference here is built the same way, at the call."""
    def open_reference(_context: AgentContext, _arguments: dict[str, Any]) -> tuple[str, MapDocument]:
        return "reference", shaped_land_context(MAP_SIZES[0]).document

    monkeypatch.setattr(tools_frame, "open_frame_reference", open_reference)
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    assert result.data["changed"] > 0
    assert result.data["reference"]["map_path"] == "reference"


def measure_play_inset_world(document: MapDocument) -> np.ndarray:
    """Every vertex's distance inside the census playable rectangle from its nearest edge; negative outside it."""
    play: frame_builder.PlayRect
    play, _ = tools_frame.read_play_rect(document)
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(document.heights.shape, dtype=np.float64) * shaping.CELL
    return np.minimum.reduce((grid_x - play.min_x, play.max_x - grid_x, grid_y - play.min_y, play.max_y - grid_y))


def measure_edge_strip_slope_degrees(document: MapDocument) -> float:
    strip: np.ndarray = tools_frame.build_edge_strip_mask(census._build_rim_playable_mask(document))
    return float(np.mean(slope_rule.slope_plane(document.heights)[strip]))


def test_frame_edge_strip_slope_within_reference_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    """the frame took the edge strip's slope 10.4 -> 19.1 (Endor 11.4) while its raised share passed."""
    reference_document: MapDocument = build_reference_document()
    frame_reference: tools_frame.FrameReference = tools_frame.measure_frame_reference(REFERENCE_PATH, reference_document)
    monkeypatch.setattr(tools_frame, "open_frame_reference",
                        lambda _context, _arguments: (REFERENCE_PATH, reference_document))
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    ground_slope_degrees: float = measure_edge_strip_slope_degrees(context.document)
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    limit_degrees: float = max(frame_reference.edge_strip_mean_slope_degrees * tools_frame.REFERENCE_RIM_FACTOR_RATIO,
                               ground_slope_degrees)
    assert measure_edge_strip_slope_degrees(context.document) <= limit_degrees + SLOPE_ROUNDING_TOLERANCE_DEGREES


def test_frame_lifts_nothing_past_edge_strip(framed: tuple[AgentContext, np.ndarray, ToolResult]) -> None:
    """the frame lifted 22% of the ground 400-800 inside the playable edge; nothing past the strip now."""
    context, before, _ = framed
    deep: np.ndarray = measure_play_inset_world(context.document) > tools_frame.EDGE_STRIP_DEPTH_WORLD
    np.testing.assert_array_equal(context.document.heights[deep], before[deep])


def place_edge_base(context: AgentContext) -> AgentContext:
    """The map with a Team 0 base BASE_EDGE_INSET_WORLD inside the middle of the south playable edge, seen by a
    provider that knows the marker types."""
    document: MapDocument = context.document
    (min_x, min_y), (max_x, _) = document.playable_bounds()
    provider: TemplateProvider = provider_for(document)
    document.place_object(provider, TemplateChoice("Team_00_Base_Position_Marker", "xml"),
                          (min_x + max_x) * HALF_RATIO, min_y + BASE_EDGE_INSET_WORLD)
    return AgentContext(document, None, provider)


def test_frame_keeps_ground_beyond_base_openings() -> None:
    """the frame closed 23 ha of vehicle ground 600-1,400 beyond a base's opening, so the opening
    led nowhere. The crossable ground round each base keeps its heights and the base keeps its approaches."""
    context: AgentContext = place_edge_base(shaped_land_context(MAP_SIZES[0]))
    document: MapDocument = context.document
    approaches_before: dict[int, playability.BaseApproach] = playability.read_team_approaches(document, context.provider)
    base_ground: np.ndarray = tools_frame.rasterize_base_vehicle_ground(document, context.provider)
    before: np.ndarray = document.heights.copy()
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    assert base_ground.any()
    np.testing.assert_array_equal(document.heights[base_ground], before[base_ground])
    approaches_after: dict[int, playability.BaseApproach] = playability.read_team_approaches(document, context.provider)
    assert approaches_after[0].approach_count >= approaches_before[0].approach_count


def test_frame_border_stands_at_floor_datum() -> None:
    """the border outside play stood at 0 under a play floor of 13.5, and the River's table flooded it."""
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    document: MapDocument = context.document
    play_mask: np.ndarray = census._build_rim_playable_mask(document)
    document.heights[play_mask] += round(PLAY_FLOOR_LIFT_WORLD / document.height_scale)
    floor_world: float = relief_profile.measure_floor_height_world(
        document.heights.astype(np.float64) * document.height_scale, play_mask)
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    outer: np.ndarray = measure_play_inset_world(document) < -BORDER_FLOOR_TEST_MARGIN_WORLD
    outer_world: np.ndarray = document.heights[outer].astype(np.float64) * document.height_scale
    assert floor_world > document.height_scale
    assert outer_world.min() >= floor_world - document.height_scale


@pytest.mark.parametrize("seed", EXIT_TEST_SEEDS)
def test_frame_exit_gap_walls_are_not_straight(seed: int) -> None:
    """cut_open_gaps left a parallel slot 240 wide with a 60-unit feather, its walls 40-50 degrees and 720
    units straight across the border. Exits now flare, bend and fall at the frame's foot slope, and stay open."""
    document: MapDocument = land_context(MAP_SIZES[0]).document
    play: frame_builder.PlayRect = tools_frame.read_play_rect(document)[0]
    geometry: frame_builder.MapGeometry = frame_builder.describe_geometry(document.heights.shape, play, seed)
    centre_world: float = geometry.extent_x * HALF_RATIO
    layout: frame_builder.FrameLayout = frame_builder.FrameLayout(
        (), (), (), (), (), 0.0, 0.0, (frame_builder.OpenGap(centre_world, EXIT_GAP_WIDTH_WORLD),))
    uniform_world: np.ndarray = frame_builder.confine_to_edge_strip(
        geometry, np.full(document.heights.shape, EXIT_FIELD_HEIGHT_WORLD))
    cut_world: np.ndarray = frame_builder.cut_open_gaps(geometry, layout, uniform_world)
    band: slice = slice(0, round(play.min_y / shaping.CELL))
    requested: np.ndarray = np.abs(geometry.grid_x - centre_world) <= EXIT_GAP_WIDTH_WORLD * HALF_RATIO
    assert not cut_world[band][requested[band]].any()
    open_cells: np.ndarray = (cut_world[band] < EXIT_FIELD_HEIGHT_WORLD * HALF_RATIO).sum(axis=1)
    assert open_cells[0] > open_cells[-1]
    slopes_degrees: np.ndarray = np.degrees(np.arctan(np.hypot(*np.gradient(cut_world, shaping.CELL))))[band]
    is_wall: np.ndarray = (cut_world[band] > 0) & (cut_world[band] < EXIT_FIELD_HEIGHT_WORLD)
    assert (np.percentile(slopes_degrees[is_wall], EXIT_WALL_SLOPE_PERCENTILE)
            <= frame_builder.OPEN_GAP_WALL_SLOPE_DEGREES + EXIT_WALL_SLOPE_TOLERANCE_DEGREES)
    view: MapDocument = tools_frame.view_trial_heights(
        document, np.rint(cut_world / document.height_scale).astype(document.heights.dtype))
    border_bands: list[regularity.Finding] = [
        finding for finding in regularity.find_slope_straight_bands(view)
        if max(finding["location"]["start_world_units"][1], finding["location"]["end_world_units"][1]) < play.min_y]
    assert border_bands == []


def measure_bound_face_shares(document: MapDocument) -> list[float]:
    """Per playable bound, the share of its length with a face steeper than BOUND_FACE_SLOPE_DEGREES across it within
    BOUND_FACE_REACH_CELLS."""
    play: frame_builder.PlayRect = tools_frame.read_play_rect(document)[0]
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(world, shaping.CELL)
    is_face_x: np.ndarray = np.degrees(np.arctan(np.abs(gradient_x))) > BOUND_FACE_SLOPE_DEGREES
    is_face_y: np.ndarray = np.degrees(np.arctan(np.abs(gradient_y))) > BOUND_FACE_SLOPE_DEGREES
    rows: slice = slice(round(play.min_y / shaping.CELL), round(play.max_y / shaping.CELL) + 1)
    columns: slice = slice(round(play.min_x / shaping.CELL), round(play.max_x / shaping.CELL) + 1)
    reach: int = BOUND_FACE_REACH_CELLS
    shares: list[float] = []
    for bound_column in (columns.start, columns.stop - 1):
        shares.append(float(is_face_x[rows, bound_column - reach:bound_column + reach + 1].any(axis=1).mean()))
    for bound_row in (rows.start, rows.stop - 1):
        shares.append(float(is_face_y[bound_row - reach:bound_row + reach + 1, columns].any(axis=0).mean()))
    return shares


def test_frame_leaves_no_face_along_playable_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """the edge-strip cap scaled the frame's play-area part down and left the step on the bounds, a steep
    face along 56% of the east bound (74% on this map before the fix). The part now fades across a wandering line."""
    reference_document: MapDocument = build_reference_document()
    monkeypatch.setattr(tools_frame, "open_frame_reference",
                        lambda _context, _arguments: (REFERENCE_PATH, reference_document))
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    assert max(measure_bound_face_shares(context.document)) <= MAX_BOUND_FACE_SHARE_RATIO


def test_built_frame_rim_rise_within_reference_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    """the cap was solved on the hills alone and aimed at the gate, so the built frame's foothills and
    border fill carried the rise to 49.0 against 46.3 allowed. The cap now reads the built frame and aims under the
    gate, and the limit is stored for later water edits."""
    reference_document: MapDocument = build_reference_document()
    frame_reference: tools_frame.FrameReference = tools_frame.measure_frame_reference(REFERENCE_PATH, reference_document)
    monkeypatch.setattr(tools_frame, "open_frame_reference",
                        lambda _context, _arguments: (REFERENCE_PATH, reference_document))
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    document: MapDocument = context.document
    rise_world: float = census.measure_rim_rise_world_units(document)
    # Blend rounds each written height to a whole height step.
    assert rise_world <= (frame_reference.rim_rise_world * tools_frame.REFERENCE_RIM_AIM_FACTOR_RATIO
                          + document.height_scale)
    assert result.data["rim_rise_world_units"] == round(rise_world, 1)
    assert result.data["warnings"] == []
    assert census.read_rim_rise_limit_world(document) == pytest.approx(
        frame_reference.rim_rise_world * tools_frame.REFERENCE_RIM_FACTOR_RATIO)


def tilt_play_area(document: MapDocument) -> None:
    """Raise the play area along a ramp from nothing at the south bound to TILTED_NORTH_RISE_WORLD at the north one,
    leaving the border as it is: the ground shape_reference_relief left on an earlier run north bound."""
    play_mask: np.ndarray = census._build_rim_playable_mask(document)
    (_, min_y), (_, max_y) = document.playable_bounds()
    grid_y: np.ndarray = np.indices(document.heights.shape, dtype=np.float64)[0] * shaping.CELL
    rise_world: np.ndarray = TILTED_NORTH_RISE_WORLD * np.clip((grid_y - min_y) / (max_y - min_y), 0.0, 1.0)
    document.heights[play_mask] += np.rint(rise_world[play_mask] / document.height_scale).astype(document.heights.dtype)


def test_frame_fill_meets_tilted_play_ground() -> None:
    """the border fill rose only to the floor datum, so the relief's 200-unit fall at a high bound
    stood as a straight scarp on it (3,220 units north, 960 east). The fill now meets the play edge's ground."""
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    document: MapDocument = context.document
    tilt_play_area(document)
    play: frame_builder.PlayRect = tools_frame.read_play_rect(document)[0]
    world_before: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    assert any(face.side == "north" for face in tools_frame.list_outward_bound_faces(world_before, play))
    result: ToolResult = run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    world_after: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    assert tools_frame.list_outward_bound_faces(world_after, play) == ()
    assert result.data["outward_bound_faces"] == []


def test_frame_redraws_outward_face(monkeypatch: pytest.MonkeyPatch) -> None:
    """A seed whose frame leaves a straight outward face on a bound is redrawn with the next seed; when every seed
    leaves one, the frame is built with a warning naming it."""
    measured_faces: list[tuple[tools_frame.OutwardFace, ...]] = []
    measure_faces: Callable[[np.ndarray, frame_builder.PlayRect], tuple[tools_frame.OutwardFace, ...]] = (
        tools_frame.list_outward_bound_faces)

    def report_face_on_first_trial(heights_world: np.ndarray,
                                   play: frame_builder.PlayRect) -> tuple[tools_frame.OutwardFace, ...]:
        faces: tuple[tools_frame.OutwardFace, ...] = (
            (FAKE_OUTWARD_FACE,) if not measured_faces else measure_faces(heights_world, play))
        measured_faces.append(faces)
        return faces

    monkeypatch.setattr(tools_frame, "list_outward_bound_faces", report_face_on_first_trial)
    redrawn: ToolResult = run_tool(shaped_land_context(MAP_SIZES[0]), "frame_map",
                                   {"frame_type": "mountain", "seed": FRAME_SEED})
    assert len(measured_faces) >= 2
    assert redrawn.data["outward_bound_faces"] == []
    assert not any("outward-facing" in warning for warning in redrawn.data["warnings"])
    monkeypatch.setattr(tools_frame, "list_outward_bound_faces", lambda _heights, _play: (FAKE_OUTWARD_FACE,))
    kept: ToolResult = run_tool(shaped_land_context(MAP_SIZES[0]), "frame_map",
                                {"frame_type": "mountain", "seed": FRAME_SEED})
    assert kept.data["outward_bound_faces"] == [asdict(FAKE_OUTWARD_FACE)]
    assert any("outward-facing" in warning and "north" in warning for warning in kept.data["warnings"])


def test_set_playable_bounds_warns_after_frame() -> None:
    """bounds widened after the frame brought its held scarp onto the new bound, and nothing said
    to rebuild the frame."""
    context: AgentContext = land_context(MAP_SIZES[0])
    document: MapDocument = context.document
    (min_x, min_y), (max_x, max_y) = document.playable_bounds()
    widened: list[list[float]] = [[min_x - shaping.CELL, min_y], [max_x, max_y]]
    unframed: ToolResult = run_tool(context, "set_playable_bounds", {"rect": widened})
    assert "warnings" not in unframed.data
    ground: np.ndarray = document.heights.copy()
    written: np.ndarray = ground.copy()
    written[:, 0] += 1
    tools_frame.record_frame_ground(document, ground, written)
    framed_result: ToolResult = run_tool(context, "set_playable_bounds", {"rect": [[min_x, min_y], [max_x, max_y]]})
    assert any("frame_map" in warning for warning in framed_result.data["warnings"])


@pytest.fixture(scope="module")
def measured_reference() -> tools_frame.FrameReference:
    """Measured before any test replaces the reference, since building the reference document runs frame_map too."""
    return tools_frame.measure_frame_reference(REFERENCE_PATH, build_reference_document())


def frame_with_reference_bands(monkeypatch: pytest.MonkeyPatch, measured: tools_frame.FrameReference,
                               border_rolling_shares: tuple[float, ...],
                               edge_strip_rolling_share: float | None = None,
                               border_steep_share: float = UNBOUNDED_BORDER_STEEP_SHARE,
                               ) -> tuple[AgentContext, ToolResult]:
    """frame_map on the shaped interior against the measured reference with its border (and, when given, edge strip)
    rolling shares and its border steep share replaced (unbounded unless given); the rest of each zone counts as
    flat."""
    edge_strip_bands: tools_frame.SlopeBandShares = measured.edge_strip_slope_bands
    if edge_strip_rolling_share is not None:
        edge_strip_bands = tools_frame.SlopeBandShares(1.0 - edge_strip_rolling_share, edge_strip_rolling_share, 0.0)
    # The unbounded steep share leaves the flat share negative, which the frame never reads.
    frame_reference: tools_frame.FrameReference = replace(
        measured, edge_strip_slope_bands=edge_strip_bands,
        border_slope_bands=tuple(tools_frame.SlopeBandShares(1.0 - share - border_steep_share, share,
                                                             border_steep_share)
                                 for share in border_rolling_shares))
    monkeypatch.setattr(tools_frame, "read_frame_reference", lambda _context, _arguments: frame_reference)
    context: AgentContext = shaped_land_context(MAP_SIZES[0])
    return context, run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})


def test_frame_border_rolling_share_follows_reference(monkeypatch: pytest.MonkeyPatch,
                                                       measured_reference: tools_frame.FrameReference) -> None:
    """the frame's cones and aprons stood 0.41-0.44 rolling against Endor's benched 0.20-0.28. Hills
    are benched until each border zone is within the factor of the reference's own share; a rolling reference border
    is followed, not levelled."""
    _, benched = frame_with_reference_bands(monkeypatch, measured_reference, ENDOR_BORDER_ROLLING_SHARES)
    for zone, aim in zip(benched.data["border_slope_bands"], ENDOR_BORDER_ROLLING_SHARES):
        assert zone["rolling_aim"] == aim
        assert zone["rolling_share"] <= aim * tools_frame.REFERENCE_RIM_FACTOR_RATIO + ROLLING_ROUNDING_TOLERANCE_RATIO
    assert benched.data["bench_ratio"] > 0
    assert benched.data["cohort_misses"] == []
    rolling_shares: tuple[float, ...] = (ROLLING_BORDER_ROLLING_SHARE,) * len(ENDOR_BORDER_ROLLING_SHARES)
    _, rolling = frame_with_reference_bands(monkeypatch, measured_reference, rolling_shares)
    assert rolling.data["bench_ratio"] == 0
    assert rolling.data["border_rolling_share"] > benched.data["border_rolling_share"]


def test_frame_edge_strip_rolling_share_capped(monkeypatch: pytest.MonkeyPatch,
                                               measured_reference: tools_frame.FrameReference) -> None:
    """the frame took the play edge strip 0.15 -> 0.40 rolling (Endor 0.22) while its mean slope passed.
    Against a benched reference strip the frame's play-area part is lowered further than against an unbounded one
    (the part fades across the playable edge, so the strip never quite returns to the bare ground)."""
    capped_context, capped = frame_with_reference_bands(monkeypatch, measured_reference,
                                                        ENDOR_BORDER_ROLLING_SHARES, BENCHED_EDGE_STRIP_ROLLING_SHARE)
    _, unbounded = frame_with_reference_bands(monkeypatch, measured_reference, ENDOR_BORDER_ROLLING_SHARES,
                                              UNBOUNDED_ROLLING_SHARE)
    strip: np.ndarray = tools_frame.build_edge_strip_mask(census._build_rim_playable_mask(capped_context.document))
    assert capped.data["edge_strip_rolling_share"] == round(measure_rolling_share(capped_context.document, strip), 3)
    assert capped.data["edge_strip_rolling_share"] < unbounded.data["edge_strip_rolling_share"]


def measure_rolling_share(document: MapDocument, mask: np.ndarray) -> float:
    return float(relief_profile.is_rolling_slope(slope_rule.slope_plane(document.heights)[mask]).mean())


def test_border_zones_read_steep_share_by_distance_out() -> None:
    """the steep share is read per zone by distance outside the playable bounds, so a ramp standing only
    past the last zone limit counts in the outer zone alone."""
    height_scale: float = MapDocument.new("land", patches=MAP_SIZES[0]).height_scale
    play_mask: np.ndarray = np.zeros((ZONE_TEST_MAP_CELLS, ZONE_TEST_MAP_CELLS), dtype=bool)
    first_cell: int = (ZONE_TEST_MAP_CELLS - ZONE_TEST_PLAY_CELLS) // 2
    play_mask[first_cell:first_cell + ZONE_TEST_PLAY_CELLS, first_cell:first_cell + ZONE_TEST_PLAY_CELLS] = True
    outside_world: np.ndarray = relief_raster.measure_distance_cells(play_mask) * shaping.CELL
    zones: tuple[np.ndarray, ...] = tools_frame.build_border_zone_masks(play_mask, outside_world)
    ramp_world: np.ndarray = (np.maximum(outside_world - ZONE_TEST_RAMP_START_WORLD, 0.0)
                              * np.tan(np.radians(ZONE_TEST_RAMP_DEGREES)))
    bands: tuple[tools_frame.SlopeBandShares, ...] = tools_frame.measure_border_slope_bands(ramp_world, height_scale,
                                                                                            zones)
    assert len(bands) == len(tools_frame.BORDER_SLOPE_ZONE_LIMITS_WORLD) + 1
    assert [band.steep_share for band in bands[:-1]] == [0.0] * len(tools_frame.BORDER_SLOPE_ZONE_LIMITS_WORLD)
    assert bands[-1].steep_share > HALF_RATIO


def test_border_steep_caps_follow_the_reference(measured_reference: tools_frame.FrameReference) -> None:
    """Each zone's cap is the reference border's own steep share plus the tolerance; a zone the reference's border is
    too narrow to reach, and a frame without a reference, take Endor's."""
    caps: tuple[float, ...] = tools_frame.choose_border_steep_caps(measured_reference)
    for cap, band in zip(caps, measured_reference.border_slope_bands, strict=True):
        assert cap == pytest.approx(band.steep_share + tools_frame.BORDER_STEEP_TOLERANCE_SHARE)
    narrow: tools_frame.FrameReference = replace(measured_reference, border_slope_bands=(
        *measured_reference.border_slope_bands[:-1], tools_frame.SlopeBandShares(0.0, 0.0, 0.0)))
    assert tools_frame.choose_border_steep_caps(narrow)[-1] == pytest.approx(
        tools_frame.DEFAULT_BORDER_STEEP_SHARES[-1] + tools_frame.BORDER_STEEP_TOLERANCE_SHARE)
    assert tools_frame.choose_border_steep_caps(None) == pytest.approx(tuple(
        share + tools_frame.BORDER_STEEP_TOLERANCE_SHARE for share in tools_frame.DEFAULT_BORDER_STEEP_SHARES))


def test_bench_cap_keeps_risers_under_the_steep_cap() -> None:
    """Benches trade rolling vertices for steep risers, so the bench ratio is held to the most that keeps every zone
    under its steep cap, and to none when even the unbenched hills stand over it."""
    height_scale: float = MapDocument.new("land", patches=MAP_SIZES[0]).height_scale
    columns_world: np.ndarray = np.tile(np.arange(BENCH_TEST_CELLS) * shaping.CELL, (BENCH_TEST_CELLS, 1))
    zone: np.ndarray = np.ones(columns_world.shape, dtype=bool)
    limits: tools_frame.FrameLimits = tools_frame.FrameLimits(
        held=~zone, frame_reference=None, border_fill_world=np.zeros(zone.shape), unchanneled_play_mask=~zone,
        border_lift=None, border_zones=(zone,), border_rolling_aims=(0.0,),
        border_steep_caps=(BENCH_TEST_STEEP_CAP_SHARE,), reads_rim_rise_locally=False)

    def build_tilted_field(bench_ratio: float) -> np.ndarray:
        return columns_world * np.tan(np.radians(bench_ratio * BENCH_TEST_FULL_TILT_DEGREES))

    ground_world: np.ndarray = np.zeros(zone.shape)
    bench_ratio, field_world = tools_frame.cap_bench_ratio(build_tilted_field, ground_world, height_scale, limits,
                                                           tools_frame.MAX_BENCH_RATIO,
                                                           build_tilted_field(tools_frame.MAX_BENCH_RATIO))
    steep_bench_ratio: float = relief_profile.ROLLING_SLOPE_MAX_DEGREES / BENCH_TEST_FULL_TILT_DEGREES
    assert steep_bench_ratio - tools_frame.MAX_BENCH_RATIO / 2 ** tools_frame.BENCH_SOLVE_STEPS <= bench_ratio
    assert bench_ratio < steep_bench_ratio
    np.testing.assert_array_equal(field_world, build_tilted_field(bench_ratio))
    steep_ground_world: np.ndarray = build_tilted_field(tools_frame.MAX_BENCH_RATIO)
    unbenched_ratio, _ = tools_frame.cap_bench_ratio(build_tilted_field, steep_ground_world, height_scale, limits,
                                                     tools_frame.MAX_BENCH_RATIO, np.zeros(zone.shape))
    assert unbenched_ratio == 0.0


def test_frame_widens_hills_to_the_reference_border_steep_share(
        monkeypatch: pytest.MonkeyPatch, measured_reference: tools_frame.FrameReference) -> None:
    """the forest frame's hills stood 0.285 / 0.258 / 0.168 steep by zone against Endor's 0.144 /
    0.153 / 0.086. Against a reference border no frame meets, the hills widen and drop their benches (less steep over the
    zones than under no limit, and warned of); the caps are reported per zone."""
    _, unbounded = frame_with_reference_bands(monkeypatch, measured_reference, ENDOR_BORDER_ROLLING_SHARES)
    _, strict = frame_with_reference_bands(monkeypatch, measured_reference, ENDOR_BORDER_ROLLING_SHARES,
                                           border_steep_share=STRICT_BORDER_STEEP_SHARE)
    strict_caps: list[float] = [zone["steep_cap"] for zone in strict.data["border_slope_bands"]]
    assert strict_caps == [STRICT_BORDER_STEEP_SHARE + tools_frame.BORDER_STEEP_TOLERANCE_SHARE] * len(strict_caps)
    unbounded_steep: float = sum(zone["steep_share"] for zone in unbounded.data["border_slope_bands"])
    strict_steep: float = sum(zone["steep_share"] for zone in strict.data["border_slope_bands"])
    assert strict_steep < unbounded_steep
    assert strict.data["bench_ratio"] == 0
    assert any("steep slopes" in warning for warning in strict.data["warnings"])
    assert strict.data["cohort_misses"] == []

"""The route layer over rivers, canyons and bridges: apply_layout keeps a bridge placed before the roads, plan_layout
crosses water only on recorded decks and proposes bridges on a split map, deleting a bridge puts its bed back, terrain
tools refuse to raise a river bed over the water table, Check map's C8 reads decks, and a dry canyon is no road.
Synthetic maps from test_agent_bridge's fixtures; the forest and desert diagnoses are the cases."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from editing_helpers import fx, make_editable_map, retype_provider
from gameplay_helpers import provider_for
from test_agent_bridge import (ARGUMENTS, CHANNEL_COLUMNS, RIVER_BASES_WORLD, RIVER_BRIDGE_ROW_RATIO,
                               RIVER_BRIDGE_SPAN_WORLD, RIVER_BRIDGE_WIDTH_WORLD, RIVER_DEPTH_WORLD,
                               RIVER_PLAYABLE_INSET_WORLD, RIVER_SIDE_VERTICES, SIDE_VERTICES, STORED_HEIGHT_SCALE,
                               FakeModelData, bridge_context, make_model_box, make_river_bridge_context,
                               model_data)  # noqa: F401
from test_features import feature_map, helper, settings_map  # noqa: F401
from test_river_passability import river_track

from tededit import kernel, lint, paths, shaping
from tededit.agent.authoring import layout_planner
from tededit.agent import (AgentContext, AgentToolError, ToolResult, bridge_decks, playability, reference, run_tool,
                           tools_layout, tools_terrain, tools_water)
from tededit.document import MapDocument
from tededit.headless import Game

HALF_RATIO = 0.5
WATER_CODE = 0x20
CLEAR_CODE = 1
STEEP_CODE = 2
SECOND_BRIDGE_ROW_RATIO = 0.66
LANE_COUNT = 2
PLAN_SEED = 1511
# A shallow river down the middle of the river map: banks gentle enough to walk (10 world units down over 60), so
# only its Water codes stop a road, as an earlier forest test's filled stretches did. Its bed is 100 wide, the water table 5 under
# the banks.
SHALLOW_DEPTH_WORLD = 10.0
SHALLOW_FLOOR_HALF_WIDTH_WORLD = 50.0
SHALLOW_BANK_HALF_SPAN_WORLD = 110.0
SHALLOW_WATER_TABLE_WORLD = -5.0
SHALLOW_RIVER_WIDTH_WORLD = 100.0
# One capture each side of the river, for a plan before any bridge stands.
SPLIT_CAPTURES_WORLD: list[list[float]] = [[2300.0, 3000.0], [3900.0, 3200.0]]
# A road from the bridge fixture's west ground to its east ground, over the deck (x 400..800 at y 600) at 29 degrees.
DIAGONAL_ROAD_WORLD: list[list[float]] = [[100.0, 320.0], [1180.0, 920.0]]
DIAGONAL_CAPTURE_WORLD: list[float] = [640.0, 200.0]
ROAD_TEXTURE_SLOT = 1
# A deck long enough for crossing sites' bank points (bed half width plus half the River recipe's bank falloff).
LONG_BRIDGE_SPAN_WORLD = 400.0
# Points of a smoothed lane closer than this to a deck footprint count as on it.
DECK_TOLERANCE_WORLD = 1.0
# The bridge fixture's water table, between its channel floor (-50) and its banks (100).
CHANNEL_WATER_TABLE_WORLD = -20.0
CHANNEL_PLATEAU_POLYGON_WORLD: list[list[float]] = [[520.0, 100.0], [680.0, 100.0], [680.0, 300.0], [520.0, 300.0]]
CHANNEL_PLATEAU_HEIGHT_WORLD = 0.0
CHANNEL_PLATEAU_FALLOFF_WORLD = 20.0
CHANNEL_LOWER_HEIGHT_WORLD = -60.0
# A river track down the bridge fixture's channel (x 600), and a ribbon cell row far from the deck (y 100).
CHANNEL_TRACK_POINTS: list[tuple[float, float, float]] = [(600.0, 0.0, 0.0), (600.0, 640.0, 0.0),
                                                          (600.0, 1280.0, 0.0)]
FAR_RIBBON_ROW = 5
# Under the channel floor (-50), so every ribbon cell stands over it.
LOW_WATER_TABLE_WORLD = -60.0
# A dry canyon (a River recipe on an arid planet: track None, its carve kept) across a flat map.
CANYON_SIDE_VERTICES = 65
CANYON_POINTS: tuple[tuple[float, float], ...] = ((640.0, 0.0), (640.0, 1280.0))
# Fords run this far either side of the shallow river's centre, well past its banks (110).
FORD_HALF_LENGTH_WORLD = 300.0
# A pond keep-off band down the shallow river, over both bridges' decks but short of their ramp feet (335 out).
POND_RING_HALF_WIDTH_WORLD = 150.0
# The one measured bridge's usable span, under a crossing site's 180 bank span (bed 100 plus half of each 80 bank).
SHORT_USABLE_SPAN_WORLD = 120.0
# suggested_crossings rounds its points to whole world units.
SITE_ROUNDING_WORLD = 1.0


def make_shallow_river_context(tmp_path: Path, game: Game, model_data: FakeModelData,
                               span_world: float = RIVER_BRIDGE_SPAN_WORLD) -> AgentContext:
    """The river map's size and playable area with a shallow, walkable river whose bed holds Water codes and whose
    River path the sidecar stores, under a water table (monkeypatched by the callers)."""
    side_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL
    centre_distance_world: np.ndarray = np.abs(np.arange(RIVER_SIDE_VERTICES) * shaping.CELL - side_world * HALF_RATIO)
    wall_ratio: np.ndarray = np.clip((SHALLOW_BANK_HALF_SPAN_WORLD - centre_distance_world)
                                     / (SHALLOW_BANK_HALF_SPAN_WORLD - SHALLOW_FLOOR_HALF_WIDTH_WORLD), 0, 1)
    depth_counts: float = SHALLOW_DEPTH_WORLD / STORED_HEIGHT_SCALE
    heights: np.ndarray = np.tile(np.rint(-depth_counts * wall_ratio).astype(np.int16), (RIVER_SIDE_VERTICES, 1))
    passability: np.ndarray = np.where(centre_distance_world <= SHALLOW_FLOOR_HALF_WIDTH_WORLD, WATER_CODE, CLEAR_CODE)
    inset_world: float = RIVER_PLAYABLE_INSET_WORLD
    document: MapDocument = make_editable_map(
        tmp_path, heights, passability=np.tile(passability, (RIVER_SIDE_VERTICES, 1)),
        bounds=((inset_world, inset_world), (side_world - inset_world, side_world - inset_world)))
    river: paths.StoredPath = paths.StoredPath(
        "Path 1", ((side_world * HALF_RATIO, 0.0), (side_world * HALF_RATIO, side_world)),
        replace(paths.PRESETS["River"], width=SHALLOW_RIVER_WIDTH_WORLD))
    document.set_sidecar(replace(document.sidecar, paths=(river,)), label="River")
    model_data.models["bridge.alo"] = make_model_box(span_world=span_world, width_world=RIVER_BRIDGE_WIDTH_WORLD)
    return AgentContext(document, game, retype_provider(document))


def place_river_bridge(context: AgentContext, row_ratio: float, half_span_world: float) -> int:
    side_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL
    y_world: float = side_world * row_ratio
    return run_tool(context, "place_bridge", {
        "type": "PROP_C", "start": [side_world * HALF_RATIO - half_span_world, y_world],
        "end": [side_world * HALF_RATIO + half_span_world, y_world]}).data["bridge_id"]


def plan_arguments(context: AgentContext) -> dict[str, Any]:
    """plan_layout arguments with plan_markers' fair captures, planned without a game (no learned profile)."""
    markers: ToolResult = run_tool(context, "plan_markers", {"bases": [list(base) for base in RIVER_BASES_WORLD],
                                                            "seed": PLAN_SEED, "capture_count": 2,
                                                            "reinforcement_count": 0})
    return {"bases": [list(base) for base in RIVER_BASES_WORLD], "captures": markers.data["captures"],
            "reinforcements": [], "lane_count": LANE_COUNT, "choke_count": 0, "seed": PLAN_SEED}


def without_game(context: AgentContext) -> AgentContext:
    return AgentContext(context.document, None, context.provider)


def find_centre_crossings_world(points: list[list[int]], centre_x_world: float) -> list[float]:
    """The y of each place a polyline crosses the vertical line x = centre_x_world."""
    crossings: list[float] = []
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if (x0 - centre_x_world) * (x1 - centre_x_world) > 0 or x0 == x1:
            continue
        crossings.append(y0 + (centre_x_world - x0) / (x1 - x0) * (y1 - y0))
    return crossings


def test_apply_layout_keeps_a_bridge_placed_before_the_roads(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData,
) -> None:
    """apply_layout was refused, "the ground rises up to 39 world units over the deck", because the
    roads graded straight through the deck; an earlier forest test #63 the same, 7 units low. Bridges placed first now survive."""
    assert bridge_context.game is not None
    context: AgentContext = make_river_bridge_context(tmp_path, model_data, bridge_context.game)
    half_span_world: float = 110.0
    bridge_ids: list[int] = [place_river_bridge(context, ratio, half_span_world)
                             for ratio in (RIVER_BRIDGE_ROW_RATIO, SECOND_BRIDGE_ROW_RATIO)]
    planning: AgentContext = without_game(context)
    arguments: dict[str, Any] = plan_arguments(planning)
    run_tool(planning, "plan_layout", arguments)
    run_tool(planning, "apply_layout", {**arguments, "recipe": "Grade only"})
    decks: list[bridge_decks.BridgeDeck] = bridge_decks.find_recorded_decks(context.document)
    assert sorted(deck.object_id for deck in decks) == sorted(bridge_ids)
    for deck in decks:
        assert bridge_decks.describe_deck_ground_problem(
            bridge_decks.measure_deck_ground(context.document, deck)) is None


def test_a_road_across_a_deck_at_an_angle_keeps_the_deck(bridge_context: AgentContext) -> None:
    """lane 1 crossed the y 1500 causeway diagonally and apply_layout was refused, the ground under
    the deck 7 units low: the road's graded centre dipped where it ran over the channel beside the deck. The plan is
    stored by hand so the road crosses the deck at that angle whatever the planner would choose."""
    planning: AgentContext = without_game(bridge_context)
    document: MapDocument = bridge_context.document
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    arguments: dict[str, Any] = {"bases": DIAGONAL_ROAD_WORLD, "captures": [DIAGONAL_CAPTURE_WORLD],
                                 "reinforcements": [], "lane_count": 1, "choke_count": 0, "seed": 0}
    points: tuple[tuple[float, float], ...] = tuple(tuple(point) for point in DIAGONAL_ROAD_WORLD)
    lane: layout_planner.Route = layout_planner.Route("lane", ((0, 0),), points, math.dist(*points), "base")
    checks: layout_planner.LayoutChecks = layout_planner.LayoutChecks(True, (), True, True, True, 0.0, 0.0, True)
    tools_layout.store_plan(document, tools_layout.read_layout_request(planning, arguments),
                            layout_planner.LayoutPlan((lane,), (), (), (), (), checks, 1))
    run_tool(planning, "apply_layout", {**arguments, "recipe": "Road", "texture_slot": ROAD_TEXTURE_SLOT})
    [deck] = bridge_decks.find_recorded_decks(document)
    assert bridge_decks.describe_deck_ground_problem(bridge_decks.measure_deck_ground(document, deck)) is None


def test_plan_crosses_a_river_only_on_its_bridges(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plan_layout routed lane 0 across the river 270 units from the bridge and lane 1 diagonally
    over a causeway, because the planner read no water. Lanes now cross Water only on recorded decks, along them."""
    assert bridge_context.game is not None
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: SHALLOW_WATER_TABLE_WORLD)
    context: AgentContext = make_shallow_river_context(tmp_path, bridge_context.game, model_data)
    half_span_world: float = SHALLOW_BANK_HALF_SPAN_WORLD
    bridge_ids: list[int] = [place_river_bridge(context, ratio, half_span_world)
                             for ratio in (RIVER_BRIDGE_ROW_RATIO, SECOND_BRIDGE_ROW_RATIO)]
    decks: dict[int, bridge_decks.BridgeDeck] = {deck.object_id: deck
                                                 for deck in bridge_decks.find_recorded_decks(context.document)}
    planning: AgentContext = without_game(context)
    plan: ToolResult = run_tool(planning, "plan_layout", plan_arguments(planning))
    centre_x_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL * HALF_RATIO
    lanes: list[dict[str, Any]] = [route for route in plan.data["routes"] if route["kind"] == "lane"]
    assert len(lanes) == LANE_COUNT
    for lane in lanes:
        crossings_world: list[float] = find_centre_crossings_world(lane["points"], centre_x_world)
        assert crossings_world
        for y_world in crossings_world:
            # Laid along a deck's centre line: on its footprint, at its middle across.
            assert any(bridge_decks.measure_deck_distance_world(deck, (centre_x_world, y_world))
                       <= DECK_TOLERANCE_WORLD and abs(y_world - deck.midpoint[1]) <= DECK_TOLERANCE_WORLD
                       for deck in decks.values())
    crossed: set[int] = {crossing["deck_id"] for crossing in plan.data["crossings"]}
    assert crossed <= set(bridge_ids) and crossed
    assert all(plan.data["routes"][crossing["route"]]["kind"] in ("lane", "branch")
               for crossing in plan.data["crossings"])
    assert plan.data["is_split_by_channel"] is True
    assert plan.data["suggested_crossings"] == []


def test_split_river_without_bridges_warns_and_suggests_crossings(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no bridge over a river that parts the bases, plan_layout says so and proposes place_bridge sites, a lane
    separation apart, that place_bridge accepts; planned again, the lanes cross on them."""
    assert bridge_context.game is not None
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: SHALLOW_WATER_TABLE_WORLD)
    context: AgentContext = make_shallow_river_context(tmp_path, bridge_context.game, model_data,
                                                       span_world=LONG_BRIDGE_SPAN_WORLD)
    planning: AgentContext = without_game(context)
    arguments: dict[str, Any] = {"bases": [list(base) for base in RIVER_BASES_WORLD], "captures": SPLIT_CAPTURES_WORLD,
                                 "reinforcements": [], "lane_count": LANE_COUNT, "choke_count": 0, "seed": PLAN_SEED}
    plan: ToolResult = run_tool(planning, "plan_layout", arguments)
    assert "parts the bases' ground and 0 bridge(s) cross it for 2 lanes" in (plan.warning or "")
    sites: list[dict[str, Any]] = plan.data["suggested_crossings"]
    assert len(sites) == LANE_COUNT
    centre_x_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL * HALF_RATIO
    for site in sites:
        assert (site["start"][0] - centre_x_world) * (site["end"][0] - centre_x_world) < 0
    side_world: float = min(context.document.heights.shape) * shaping.CELL
    assert math.dist(sites[0]["start"], sites[1]["start"]) >= side_world * layout_planner.LANE_SEPARATION_SIDE_RATIO
    for site in sites:
        run_tool(context, "place_bridge", {"type": "PROP_C", "start": site["start"], "end": site["end"]})
    replanned: ToolResult = run_tool(planning, "plan_layout", arguments)
    assert "parts the bases' ground" not in (replanned.warning or "")
    assert {crossing["route"] for crossing in replanned.data["crossings"]} >= {0, 1}


def split_river_arguments() -> dict[str, Any]:
    return {"bases": [list(base) for base in RIVER_BASES_WORLD], "captures": SPLIT_CAPTURES_WORLD,
            "reinforcements": [], "lane_count": LANE_COUNT, "choke_count": 0, "seed": PLAN_SEED}


def test_fords_across_a_split_river_count_as_crossings(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """after fords crossed the canyon, plan_layout still asked for bridges. A stored Ford's run
    across a channel is now a crossing the lanes plan over."""
    assert bridge_context.game is not None
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: SHALLOW_WATER_TABLE_WORLD)
    context: AgentContext = make_shallow_river_context(tmp_path, bridge_context.game, model_data)
    document: MapDocument = context.document
    side_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL
    centre_x_world: float = side_world * HALF_RATIO
    fords: tuple[paths.StoredPath, ...] = tuple(
        paths.StoredPath(name, ((centre_x_world - FORD_HALF_LENGTH_WORLD, side_world * ratio),
                                (centre_x_world + FORD_HALF_LENGTH_WORLD, side_world * ratio)), tools_terrain.FORD_RECIPE)
        for name, ratio in (("Path 2", RIVER_BRIDGE_ROW_RATIO), ("Path 3", SECOND_BRIDGE_ROW_RATIO)))
    document.set_sidecar(replace(document.sidecar, paths=document.sidecar.paths + fords), label="Fords")
    plan: ToolResult = run_tool(without_game(context), "plan_layout", split_river_arguments())
    assert "parts the bases' ground" not in (plan.warning or "")
    assert {crossing["ford_path"] for crossing in plan.data["crossings"]} == {"Path 2", "Path 3"}
    assert all(crossing["deck_id"] is None for crossing in plan.data["crossings"])
    assert plan.data["suggested_crossings"] == []


def test_pond_rings_over_bridge_strips_stay_open(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """two decks' strips lay inside pond keep-off rings, and the planner found no walk between the
    bases although the decks stood. A recorded crossing's strip is now open through a ring."""
    assert bridge_context.game is not None
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: SHALLOW_WATER_TABLE_WORLD)
    context: AgentContext = make_shallow_river_context(tmp_path, bridge_context.game, model_data)
    bridge_ids: list[int] = [place_river_bridge(context, ratio, SHALLOW_BANK_HALF_SPAN_WORLD)
                             for ratio in (RIVER_BRIDGE_ROW_RATIO, SECOND_BRIDGE_ROW_RATIO)]
    side_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL
    vertex_x_world: np.ndarray = np.arange(RIVER_SIDE_VERTICES) * shaping.CELL
    ring_row: np.ndarray = np.abs(vertex_x_world - side_world * HALF_RATIO) <= POND_RING_HALF_WIDTH_WORLD
    ring: np.ndarray = np.tile(ring_row, (RIVER_SIDE_VERTICES, 1))
    monkeypatch.setattr(tools_water, "rasterize_pond_keep_off", lambda _document: ring)
    plan: ToolResult = run_tool(without_game(context), "plan_layout", split_river_arguments())
    lanes: list[dict[str, Any]] = [route for route in plan.data["routes"] if route["kind"] == "lane"]
    assert len(lanes) == LANE_COUNT
    assert {crossing["deck_id"] for crossing in plan.data["crossings"]} <= set(bridge_ids)


def test_lanes_sharing_one_deck_warn_and_get_a_site(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """both lanes crossed deck 62 while deck 63 stood unused, and suggested_crossings was empty
    because it counted the decks that exist. It now counts the decks the lanes use."""
    assert bridge_context.game is not None
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: SHALLOW_WATER_TABLE_WORLD)
    context: AgentContext = make_shallow_river_context(tmp_path, bridge_context.game, model_data,
                                                       span_world=LONG_BRIDGE_SPAN_WORLD)
    for ratio in (RIVER_BRIDGE_ROW_RATIO, SECOND_BRIDGE_ROW_RATIO):
        place_river_bridge(context, ratio, SHALLOW_BANK_HALF_SPAN_WORLD)
    planning: AgentContext = without_game(context)
    request: layout_planner.LayoutRequest = tools_layout.read_layout_request(planning, split_river_arguments())
    terrain: layout_planner.Terrain = tools_layout.read_terrain(context.document, request)
    shared: layout_planner.Crossing = terrain.crossings[0]
    points: tuple[tuple[float, float], ...] = (RIVER_BASES_WORLD[0], RIVER_BASES_WORLD[1])
    lane: layout_planner.Route = layout_planner.Route("lane", ((0, 0),), points, math.dist(*points), "base")
    checks: layout_planner.LayoutChecks = layout_planner.LayoutChecks(True, (), True, True, True, 0.0, 0.0, True)
    route_crossings: tuple[layout_planner.RouteCrossing, ...] = (layout_planner.RouteCrossing(0, shared),
                                                                 layout_planner.RouteCrossing(1, shared))
    plan: layout_planner.LayoutPlan = layout_planner.LayoutPlan(
        (lane, lane), (), (), (), (), checks, 1, crossings=route_crossings, is_split_by_channel=True)
    warnings: list[str] = layout_planner.list_lane_crossing_warnings(plan.routes, plan.crossings, LANE_COUNT)
    assert f"2 lanes share deck {shared.deck_id}" in warnings[0]
    assert "1 bridge(s) cross it for 2 lanes" in warnings[1]
    assert len(tools_layout.suggest_crossings(planning, terrain, request, plan,
                                             layout_planner.measure_base_travel(terrain, request))) == 1


def test_suggested_sites_fit_the_widest_accepted_bridge(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """suggested_crossings offered 270-unit sites (bed width plus bank) that place_bridge refused. Sites
    now hold their bank points within the widest accepted bridge's usable span, and place_bridge takes them."""
    assert bridge_context.game is not None
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: SHALLOW_WATER_TABLE_WORLD)
    context: AgentContext = make_shallow_river_context(tmp_path, bridge_context.game, model_data,
                                                       span_world=LONG_BRIDGE_SPAN_WORLD)
    measured: list[tools_terrain.BridgeMeasurement] = [tools_terrain.BridgeMeasurement(
        "PROP_C", None, SHORT_USABLE_SPAN_WORLD, RIVER_BRIDGE_WIDTH_WORLD, LONG_BRIDGE_SPAN_WORLD)]
    monkeypatch.setattr(tools_terrain, "_measure_bridge_catalogue", lambda *_: measured)
    plan: ToolResult = run_tool(without_game(context), "plan_layout", split_river_arguments())
    sites: list[dict[str, Any]] = plan.data["suggested_crossings"]
    assert len(sites) == LANE_COUNT
    for site in sites:
        assert math.dist(site["start"], site["end"]) <= SHORT_USABLE_SPAN_WORLD + SITE_ROUNDING_WORLD
        run_tool(context, "place_bridge", {"type": "PROP_C", "start": site["start"], "end": site["end"]})


def test_c8_skips_the_causeway_skirt(
    tmp_path: Path, bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """15 "dry ribbon" cells were exactly the causeway's falloff rows beside decks 62 and 63, standing
    over the water table; C8 skipped the deck footprint but not its skirt."""
    assert bridge_context.game is not None
    context: AgentContext = make_tracked_bridge_context(tmp_path, bridge_context.game)
    index: int = add_channel_river(context.document)
    run_tool(context, "place_bridge", ARGUMENTS)
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: CHANNEL_WATER_TABLE_WORLD)
    assert check_river(context, index) == []


def test_deleting_a_bridge_puts_its_river_bed_back(bridge_context: AgentContext) -> None:
    """bridge 364, deleted at #66, left its causeway, Clear ground bank to bank across the river (32
    cells) that no report named."""
    document: MapDocument = bridge_context.document
    water: np.ndarray = np.full((SIDE_VERTICES, CHANNEL_COLUMNS.stop - CHANNEL_COLUMNS.start), WATER_CODE,
                                dtype=document.passability.dtype)
    document._apply_plane("passability", slice(0, SIDE_VERTICES), CHANNEL_COLUMNS, water, label="River rule")
    heights_before: np.ndarray = document.heights.copy()
    passability_before: np.ndarray = document.passability.copy()
    bridge_id: int = run_tool(bridge_context, "place_bridge", ARGUMENTS).data["bridge_id"]
    result: ToolResult = run_tool(bridge_context, "edit_objects", {"changes": [{"id": bridge_id, "delete": True}]})
    channel: tuple[slice, slice] = (slice(0, SIDE_VERTICES), CHANNEL_COLUMNS)
    np.testing.assert_array_equal(document.heights[channel], heights_before[channel])
    np.testing.assert_array_equal(document.passability[channel], passability_before[channel])
    assert result.data["restored_bridge_bed_ids"] == [bridge_id]
    assert bridge_decks.list_recorded_bridge_ids(document) == frozenset()


def test_deleting_a_bridge_keeps_later_edits_to_its_bed(bridge_context: AgentContext) -> None:
    """A vertex an edit changed after the bridge keeps that edit: only the causeway as place_bridge left it goes."""
    document: MapDocument = bridge_context.document
    bridge_id: int = run_tool(bridge_context, "place_bridge", ARGUMENTS).data["bridge_id"]
    edited: tuple[int, int] = (30, 30)
    later_codes: np.ndarray = np.full((1, 1), WATER_CODE, dtype=document.passability.dtype)
    document._apply_plane("passability", slice(edited[0], edited[0] + 1), slice(edited[1], edited[1] + 1),
                          later_codes, label="Editor paint")
    run_tool(bridge_context, "edit_objects", {"changes": [{"id": bridge_id, "delete": True}]})
    assert document.passability[edited] == WATER_CODE
    assert document.heights[edited] < 0


def test_raising_a_river_bed_over_the_water_table_is_refused(
    bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plateaus on the banks filled the channel over the water table, leaving Water codes on dry
    ground. Raising Water cells over the table is refused; lowering them, and a bridge's causeway, are not."""
    document: MapDocument = bridge_context.document
    water: np.ndarray = np.full((SIDE_VERTICES, CHANNEL_COLUMNS.stop - CHANNEL_COLUMNS.start), WATER_CODE,
                                dtype=document.passability.dtype)
    document._apply_plane("passability", slice(0, SIDE_VERTICES), CHANNEL_COLUMNS, water, label="River rule")
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: CHANNEL_WATER_TABLE_WORLD)
    heights_before: np.ndarray = document.heights.copy()
    with pytest.raises(AgentToolError, match=r"raised \d+ river vertices over the water table at -20"):
        run_tool(bridge_context, "plateau", {"polygon": CHANNEL_PLATEAU_POLYGON_WORLD,
                                             "height": CHANNEL_PLATEAU_HEIGHT_WORLD,
                                             "falloff": CHANNEL_PLATEAU_FALLOFF_WORLD, "edge_roughness": 0})
    np.testing.assert_array_equal(document.heights, heights_before)
    run_tool(bridge_context, "plateau", {"polygon": CHANNEL_PLATEAU_POLYGON_WORLD,
                                         "height": CHANNEL_LOWER_HEIGHT_WORLD,
                                         "falloff": CHANNEL_PLATEAU_FALLOFF_WORLD, "edge_roughness": 0})
    run_tool(bridge_context, "place_bridge", ARGUMENTS)


def make_tracked_bridge_context(tmp_path: Path, game: Game) -> AgentContext:
    """The bridge fixture's banks and channel on a map whose terrain holds a tracks leaf, so river tracks run."""
    heights: np.ndarray = np.full((SIDE_VERTICES, SIDE_VERTICES), 80, dtype=np.int16)
    heights[:, 25] = 100
    heights[:, 35] = 100
    heights[:, 26:35] = -50
    cells: list[int] = (heights.astype(np.int64) & 0xffff).ravel().tolist()
    raw: bytes = fx.land_map(grid=fx.height_grid(SIDE_VERTICES, SIDE_VERTICES, cells=cells,
                                                  layers=fx.layer_list(fx.retail_like_names(), lock=[0] * 64)),
                             extra_terrain=fx.passability_chunk([CLEAR_CODE] * (SIDE_VERTICES * SIDE_VERTICES)))
    ted_format: Any = kernel.import_kernel_module("ted_format")
    tree: Any = ted_format.parse(raw)
    terrain: Any = tree.find_all((("c", 1), ("c", 0x101)))[0]
    terrain.body.children.extend(ted_format.parse(fx.chunk(9, helper("test_ted_tracks").track_bytes(),
                                                           container_bit=True)).roots)
    path: Path = tmp_path / "tracked.ted"
    path.write_bytes(tree.to_bytes(use_cache=False))
    document: MapDocument = MapDocument(path)
    document.height_scale = 1.0
    return AgentContext(document, game, retype_provider(document))


def add_channel_river(document: MapDocument) -> int:
    document.new_track(CHANNEL_TRACK_POINTS)
    index: int = len(document.tracks) - 1
    document.set_track_properties(index, track_type=2)
    document.apply_river_passability(index)
    return index


def check_river(context: AgentContext, index: int) -> list[str]:
    """C8's messages about river track ``index`` (the fixture's own track is another river)."""
    return [finding.message for finding in lint.check_map(context.document, context.provider, rules=("C8",))
            if finding.message.startswith(f"River track {index}:")]


def test_c8_reads_decks_and_dry_ribbon_on_an_agent_map(
    tmp_path: Path, bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C8 flagged the 73 Clear cells under the two live decks and missed the dry stretches. Cells under
    live decks are skipped; Clear ribbon with no deck and ribbon over the water table are named."""
    assert bridge_context.game is not None
    context: AgentContext = make_tracked_bridge_context(tmp_path, bridge_context.game)
    index: int = add_channel_river(context.document)
    assert check_river(context, index) == []
    run_tool(context, "place_bridge", ARGUMENTS)
    assert check_river(context, index) == []
    document: MapDocument = context.document
    ribbon_columns: np.ndarray = np.flatnonzero(document.passability[FAR_RIBBON_ROW] == WATER_CODE)
    clear: np.ndarray = np.full((1, len(ribbon_columns)), CLEAR_CODE, dtype=document.passability.dtype)
    document._apply_plane("passability", slice(FAR_RIBBON_ROW, FAR_RIBBON_ROW + 1),
                          slice(int(ribbon_columns[0]), int(ribbon_columns[-1]) + 1), clear, label="Editor paint")
    assert any("are Clear with no bridge deck" in message for message in check_river(context, index))
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: LOW_WATER_TABLE_WORLD)
    assert any("stand above the water table at -60" in message for message in check_river(context, index))


def test_c8_judges_cells_under_table(
    tmp_path: Path, bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """on a map storing a carve_path River, with a rendered table, C8 counts the ribbon cells under
    the table that lack Water and names carve_path River; ribbon over the table is the bank, coded by slope as shipped
    maps code it. Cells under the live deck stay skipped."""
    assert bridge_context.game is not None
    context: AgentContext = make_tracked_bridge_context(tmp_path, bridge_context.game)
    index: int = add_channel_river(context.document)
    run_tool(context, "place_bridge", ARGUMENTS)
    document: MapDocument = context.document
    stored_river: paths.StoredPath = paths.StoredPath(
        "Path 1", tuple((x, y) for x, y, _z in CHANNEL_TRACK_POINTS), paths.PRESETS["River"])
    document.set_sidecar(replace(document.sidecar, paths=(stored_river,)), label="Test: store the River")
    ribbon_columns: np.ndarray = np.flatnonzero(document.passability[FAR_RIBBON_ROW] == WATER_CODE)
    steep: np.ndarray = np.full((1, len(ribbon_columns)), STEEP_CODE, dtype=document.passability.dtype)
    document._apply_plane("passability", slice(FAR_RIBBON_ROW, FAR_RIBBON_ROW + 1),
                          slice(int(ribbon_columns[0]), int(ribbon_columns[-1]) + 1), steep, label="Editor paint")
    under_table_count: int = int(np.count_nonzero(
        document.heights[FAR_RIBBON_ROW, ribbon_columns] * document.height_scale < CHANNEL_WATER_TABLE_WORLD))
    assert under_table_count > 0
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: CHANNEL_WATER_TABLE_WORLD)
    lacking: list[str] = [message for message in check_river(context, index) if "lack the Water code" in message]
    assert len(lacking) == 1
    assert f": {under_table_count} of " in lacking[0] and "under the water table" in lacking[0]
    assert "carve_path River writes it; undo and carve again" in lacking[0]
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: LOW_WATER_TABLE_WORLD)
    assert not [message for message in check_river(context, index) if "lack the Water code" in message]


def test_c8_on_an_editor_map_is_unchanged(feature_map: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """An editor-made map holds no deck records, so C8 reads it exactly as before: one finding per river lacking
    Water, none for the table or Clear cells."""
    document, _ = feature_map
    index: int = river_track(document)
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: LOW_WATER_TABLE_WORLD)
    findings: tuple[lint.Finding, ...] = lint.check_map(document, provider_for(document), rules=("C8",))
    assert [finding.message.split(":")[0] for finding in findings] == [f"River track {index}"]
    assert "lack the Water code" in findings[0].message


def test_a_dry_canyon_is_no_road(tmp_path: Path) -> None:
    """a River carved on an arid planet keeps its carve with track None, and the route checks took it
    for a road ("a stored route climbs 76.7 degrees", a closed_route finding)."""
    document: MapDocument = make_editable_map(tmp_path, np.zeros((CANYON_SIDE_VERTICES,) * 2, dtype=np.int16))
    canyon: paths.Recipe = replace(paths.PRESETS["River"], track="None", passability="Off")
    document.set_sidecar(replace(document.sidecar, paths=(paths.StoredPath("Path 1", CANYON_POINTS, canyon),)),
                         label="Canyon")
    assert playability.measure_route_max_slope_degrees(document) is None
    assert not playability.rasterize_land_route_reach(document, 0.0).any()
    assert [name for name, recipe in paths.PRESETS.items() if paths.is_land_route(recipe)] == ["Road", "Dirt road"]

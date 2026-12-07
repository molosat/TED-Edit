"""W17 layout and choke fixes: apply_layout paints the width it carves, plan_layout measures the trail share at that
painted width and defaults it to the reference's learned trail web, the trail web measurement itself, and
choke_report counting cover from obstacle footprints, and no clearing destination on a recorded base plate. a review
gap 1: rim exits follow the reference's density on open road ground, the purpose gate judges the ones the plan chose,
and a dead-end tip climbing a rim mass is cut back. trails close cells toward the learned mesh
density within the learned trail share, and pads placed before routes get trails. Synthetic maps; the learned-share
test needs the stock game and the regrade test the format kernel."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from editing_helpers import make_editable_map
from gameplay_helpers import gameplay_map, provider_for, record
from tededit import headless, paths, shaping, slope_map
from tededit.agent.authoring import layout_planner, relief_raster, route_profile
from tededit.agent import (TOOLS, AgentContext, ToolResult, census, guidance, layer_profiles, playability, reference,
                           run_tool, tools_layout)
from tededit.document import MapDocument
from tededit.agent.authoring.route_profile import NO_ROUTE_PROFILE
from test_agent_base_exits_r46 import make_exit_request, make_flat_terrain
from test_agent_routes_layer import ENDOR_PURPOSE, ENDOR_ROUTES, plan_with_fair_markers
from test_agent_sites import stock_game as stock_game

# its bases, captures and arguments.
R32_PATCHES = "9x9"
R32_BASES: list[list[float]] = [[1200., 1800.], [4400., 3800.]]
R32_CAPTURES: list[list[float]] = [[2050., 1120.], [2390., 2040.], [3370., 1480.], [3900., 2390.], [1610., 3510.],
                                   [2390., 4300.], [3220., 3600.], [3100., 4520.]]
# Reinforcement points beside the captures: a reference that has them (Endor) has its routes serve them.
R32_REINFORCEMENTS: list[list[float]] = [[2600., 1400.], [1500., 2700.], [3000., 4200.], [4100., 3000.]]
R32_PLAN_ARGUMENTS: dict[str, Any] = {"bases": R32_BASES, "captures": R32_CAPTURES,
                                      "reinforcements": R32_REINFORCEMENTS, "lane_count": 2, "choke_count": 2,
                                      "seed": 1444, "trail_mesh": True, "trail_width": 170, "trail_share_ratio": 0.14}
R32_APPLY_ARGUMENTS: dict[str, Any] = {**R32_PLAN_ARGUMENTS, "recipe": "Dirt road", "width": 170}
TRAIL_SLOT = 2
TRAIL_TEXTURE = "W_SmoothDirt00.tga"
# the painted trail slot covers at least this share of the planned trail share.
MIN_PAINTED_SHARE_OF_TARGET_RATIO = 0.9
ENDOR_PLANET = "Endor"
ENDOR_REFERENCE = "_MP_LAND_ENDOR.TED"

WEB_SIDE_VERTICES = 101
WEB_BOUNDS_WORLD = ((100., 100.), (1900., 1900.))
WEB_SLOT_NAMES: list[str] = ["W_GrndMoss00.tga", "W_SmoothDirt00.tga", "W_DirtRock00.tga", "W_Temperate_Sand00.tga"]
WEB_BASE_SLOT = 0
WEB_DIRT_SLOT = 1
WEB_ROCK_DIRT_SLOT = 2
WEB_SAND_SLOT = 3
WEB_LINE_SPACING_CELLS = 20
WEB_LINE_WIDTH_CELLS = 3
SCATTER_PATCH_SPACING_CELLS = 12
SCATTER_PATCH_SIDE_CELLS = 3
# Two ramps between the web's lines: the network rule reads the paint across them, the share only its gentle part.
RAMP_START_ROWS: tuple[int, ...] = (30, 70)
RAMP_RISE_PER_ROW_HEIGHT_UNITS = 200
LEDGE_ROWS = 1
CLIMB_ROWS = 8

CHOKE_SIDE_VERTICES = 101
IMPASSABLE_CODE = 0x100
ROCK_TYPE = "Rock_Obstacle"
TREE_TYPE = "Tree_Obstacle"
DECAL_TYPE = "Ground_Decal"
# A tree trunk 30 world units wide: its footprint reaches just past the choke section from where it stands.
TREE_FOOTPRINT_WORLD: tuple[float, float, float, float] = (30., 30., 0., 0.)
ROCK_FOOTPRINT_WORLD: tuple[float, float, float, float] = (80., 60., 0., 0.)
# the planner took team 1's structure plate pan as a clearing. One clearing on a recorded base
# plate, one on open ground.
PLATE_POLYGON_WORLD: list[list[float]] = [[400., 400.], [800., 400.], [800., 800.], [400., 800.]]
ON_PLATE_CLEARING_WORLD = (600., 600.)
OPEN_CLEARING_WORLD = (1400., 1400.)
CLEARING_REACH_WORLD = 150.
# Rim exits: a reference measured on half this map's playable area wants twice its rim exits here.
RIM_EXIT_REFERENCE_AREA_RATIO = 0.5
RIM_EXIT_SEED = 0
# A rim mass along the low-row edge of the flat exit map: from RIM_MASS_FOOT_ROW out to the edge the ground climbs
# this much per row (45 degrees), so the strip from the inset line out to the edge crosses it.
RIM_MASS_FOOT_ROW = 10
RIM_MASS_RISE_PER_ROW_WORLD = 20.0
# The spur map: a route along SPUR_ROW_WORLD ends on a ramp of RAMP_RISE_PER_CELL_COUNTS (about 26 degrees) that
# rises from RAMP_START_COLUMN to the playable edge, a rim mass.
SPUR_SIDE_VERTICES = 101
SPUR_BOUNDS_WORLD = ((20.0, 20.0), (1980.0, 1980.0))
SPUR_BASES_WORLD: tuple[tuple[float, float], ...] = ((500.0, 1000.0), (1500.0, 1000.0))
SPUR_ROW_WORLD = 1000.0
SPUR_START_X_WORLD = 200.0
SPUR_END_X_WORLD = 1760.0
RAMP_START_COLUMN = 86
RAMP_RISE_PER_CELL_COUNTS = 200
SPUR_NAME = "Spur"
# The mesh map: flat ground with a lattice of heaps MESH_HEAP_SPACING_WORLD apart and a clearing
# between every four, bar those near a base, so spurs alone grow a tree and the mesh pass's rings close cells. Each
# heap is 12.6 ha, over a quarter of Endor's p50 cell, so the mesh pass rings it (layout_planner.list_mesh_islands).
MESH_SIDE_VERTICES = 257
MESH_PLAYABLE_INSET_VERTICES = 8
MESH_HEAP_SPACING_WORLD = 700.0
MESH_HEAP_RADIUS_WORLD = 200.0
MESH_CLEARING_REACH_WORLD = 150.0
MESH_CLEARING_EDGE_CLEARANCE_WORLD = 300.0
MESH_CLEARING_BASE_CLEARANCE_WORLD = 900.0
MESH_BASE_INSET_RATIO = 0.25
MESH_SEED = 0
# A learned share the spurs alone come near, so the mesh pass stops at it, short of the learned cell density.
MESH_LOW_TRAIL_SHARE_RATIO = 0.158
# Build pads between the heaps, placed before routes.
MESH_PAD_POSITIONS_WORLD: tuple[tuple[float, float], ...] = ((2100.0, 1050.0), (2800.0, 4550.0))


def _r32_context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=R32_PATCHES)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    run_tool(context, "set_map_fields", {"fields": [{"name": "terrain.layer_color", "target": {"slot": TRAIL_SLOT},
                                                     "value": TRAIL_TEXTURE}]})
    return context


def _painted_share(document: MapDocument) -> float:
    playable: np.ndarray = census._build_rim_playable_mask(document)
    return float(np.mean(document.layers[playable] == TRAIL_SLOT))


def test_round_32_trail_plan_paints_its_planned_share() -> None:
    context: AgentContext = _r32_context()
    plan: ToolResult = run_tool(context, "plan_layout", R32_PLAN_ARGUMENTS)
    assert plan.data["trail_share_target"] == {"ratio": 0.14, "source": tools_layout.TRAIL_SHARE_SOURCE_ARGUMENT}
    run_tool(context, "apply_layout", {**R32_APPLY_ARGUMENTS, "texture_slot": TRAIL_SLOT})
    # Before W17 the 170-wide trails painted the preset's 70-wide ribbon: 6% of the playable area against 14%.
    assert _painted_share(context.document) >= MIN_PAINTED_SHARE_OF_TARGET_RATIO * R32_PLAN_ARGUMENTS["trail_share_ratio"]


def test_texture_width_argument_overrides_the_proportional_paint() -> None:
    context: AgentContext = _r32_context()
    run_tool(context, "plan_layout", R32_PLAN_ARGUMENTS)
    narrow_width_world: float = 40.0
    run_tool(context, "apply_layout", {**R32_APPLY_ARGUMENTS, "texture_slot": TRAIL_SLOT,
                                       "texture_width": narrow_width_world})
    assert _painted_share(context.document) < MIN_PAINTED_SHARE_OF_TARGET_RATIO * R32_PLAN_ARGUMENTS["trail_share_ratio"]


def test_painted_width_follows_the_preset_proportion() -> None:
    assert tools_layout.calculate_painted_width_world("Dirt road", 170.0) == pytest.approx(170.0 * 70.0 / 80.0)
    assert tools_layout.calculate_painted_width_world("Road", 120.0) == pytest.approx(100.0)


def test_trail_mesh_defaults_to_the_reference_trail_web(stock_game: headless.Game,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    # plan_layout reads the learned route profile from the shipped census; conftest's empty cache folder would
    # rebuild the whole stock census (about 12 minutes cold), so the census sees only Endor.
    endor_path: str = f"DATA/ART/MAPS/{ENDOR_REFERENCE}"
    endor_rows: list[census.CensusRow] = [census.describe_map(reference.stock_context(stock_game), endor_path)]
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: endor_rows)
    context: AgentContext = _r32_context()
    context = AgentContext(context.document, stock_game, headless.provider_for(context.document, stock_game))
    run_tool(context, "set_map_fields", {"fields": [{"name": "map.planet_name", "target": None, "value": ENDOR_PLANET}]})
    arguments: dict[str, Any] = {key: value for key, value in R32_PLAN_ARGUMENTS.items() if key != "trail_share_ratio"}
    # The routes serve plan_markers' fair captures and reinforcement points, chosen before routes.
    plan: ToolResult
    arguments, plan = plan_with_fair_markers(context, arguments)
    target: dict[str, Any] = plan.data["trail_share_target"]
    assert target["source"].upper().endswith(ENDOR_REFERENCE)
    endor: MapDocument = MapDocument.from_bytes(reference.stock_context(stock_game).data.read(target["source"]),
                                                persist_cache=False)
    assert target["ratio"] == pytest.approx(reference.measure_trail_web_share(endor))
    run_tool(context, "apply_layout", {**arguments, "recipe": "Dirt road", "width": 170, "texture_slot": TRAIL_SLOT})
    assert _painted_share(context.document) >= MIN_PAINTED_SHARE_OF_TARGET_RATIO * plan.data["trail_share_ratio"]
    # Without a trail mesh the learned share is not consulted.
    plain: ToolResult = run_tool(context, "plan_layout", {**arguments, "trail_mesh": False})
    assert plain.data["trail_share_target"]["source"] == tools_layout.TRAIL_SHARE_SOURCE_DEFAULT


def _web_document(tmp_path: Path, layers: np.ndarray, heights: np.ndarray | None = None) -> MapDocument:
    names: list[str] = WEB_SLOT_NAMES + [""] * (64 - len(WEB_SLOT_NAMES))
    if heights is None:
        heights = np.zeros((WEB_SIDE_VERTICES, WEB_SIDE_VERTICES), dtype=np.int16)
    return make_editable_map(tmp_path, heights, layers=layers, names=names, bounds=WEB_BOUNDS_WORLD)


def _grid_lines(slot: int) -> np.ndarray:
    layers: np.ndarray = np.full((WEB_SIDE_VERTICES, WEB_SIDE_VERTICES), WEB_BASE_SLOT, dtype=np.int16)
    for start in range(0, WEB_SIDE_VERTICES, WEB_LINE_SPACING_CELLS):
        layers[start:start + WEB_LINE_WIDTH_CELLS, :] = slot
        layers[:, start:start + WEB_LINE_WIDTH_CELLS] = slot
    return layers


@pytest.mark.parametrize("slot", (WEB_DIRT_SLOT, WEB_SAND_SLOT))
def test_trail_web_counts_connected_dirt_and_sand(tmp_path: Path, slot: int) -> None:
    document: MapDocument = _web_document(tmp_path, _grid_lines(slot))
    playable: np.ndarray = census._build_rim_playable_mask(document)
    expected: float = float(np.mean(document.layers[playable] == slot))
    assert reference.measure_trail_web_share(document) == pytest.approx(expected)


def test_trail_web_skips_rock_named_dirt_and_the_base_ground(tmp_path: Path) -> None:
    assert reference.measure_trail_web_share(_web_document(tmp_path, _grid_lines(WEB_ROCK_DIRT_SLOT))) == 0.0
    # A dirt slot that is most of the playable area is the base ground, not a trail.
    inverted: np.ndarray = np.where(_grid_lines(WEB_SAND_SLOT) == WEB_SAND_SLOT, WEB_BASE_SLOT, WEB_DIRT_SLOT)
    assert reference.measure_trail_web_share(_web_document(tmp_path, inverted)) == 0.0


def test_scattered_patches_are_no_web(tmp_path: Path) -> None:
    layers: np.ndarray = np.full((WEB_SIDE_VERTICES, WEB_SIDE_VERTICES), WEB_BASE_SLOT, dtype=np.int16)
    for row in range(0, WEB_SIDE_VERTICES, SCATTER_PATCH_SPACING_CELLS):
        for col in range(0, WEB_SIDE_VERTICES, SCATTER_PATCH_SPACING_CELLS):
            layers[row:row + SCATTER_PATCH_SIDE_CELLS, col:col + SCATTER_PATCH_SIDE_CELLS] = WEB_DIRT_SLOT
    assert reference.measure_trail_web_share(_web_document(tmp_path, layers)) == 0.0


@pytest.mark.parametrize("ramp_rows", (LEDGE_ROWS, CLIMB_ROWS))
def test_trail_network_reads_paint_at_any_slope(tmp_path: Path, ramp_rows: int) -> None:
    """One network rule (reference.find_trail_network) reads the trail slots at any slope, so ledges and climbs alike
    leave the web a network; the trail share (find_trail_web) keeps only its gentle paint."""
    rises: np.ndarray = np.zeros(WEB_SIDE_VERTICES, dtype=np.int64)
    for start in RAMP_START_ROWS:
        rises[start:start + ramp_rows] = RAMP_RISE_PER_ROW_HEIGHT_UNITS
    heights: np.ndarray = np.repeat(np.cumsum(rises)[:, None], WEB_SIDE_VERTICES, axis=1).astype(np.int16)
    document: MapDocument = _web_document(tmp_path, _grid_lines(WEB_DIRT_SLOT), heights)
    network: np.ndarray = reference.find_trail_network(document)
    gentle: np.ndarray = reference.find_trail_web(document)
    assert network.any() and gentle.any()
    assert not (gentle & ~network).any() and gentle.sum() < network.sum()


def _choke_document() -> MapDocument:
    codes: np.ndarray = np.ones((CHOKE_SIDE_VERTICES, CHOKE_SIDE_VERTICES), dtype=np.uint32)
    codes[:48, 45:56] = IMPASSABLE_CODE
    codes[52:, 45:56] = IMPASSABLE_CODE
    return gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (200., 1000., 0.)),
        record(2, "Team_01_Base_Position_Marker", (1800., 1000., 0.)),
        record(3, "Skirmish_Build_Pad", (1000., 1100., 0.), pad=True),
        record(4, ROCK_TYPE, (1000., 1060., 0.)),
        # Beyond the section's half length from where it stands; its footprint reaches back into it.
        record(5, TREE_TYPE, (1110., 1000., 0.)),
        record(6, DECAL_TYPE, (1000., 940., 0.)),
    ], size=CHOKE_SIDE_VERTICES, codes=codes)


def test_choke_cover_reads_obstacle_footprints_before_occupancy_resolves() -> None:
    document: MapDocument = _choke_document()
    names: tuple[str, ...] = (ROCK_TYPE, TREE_TYPE, DECAL_TYPE)
    provider = provider_for(document, names=names)
    # The provider names types in upper case, as the catalogue does.
    footprints: dict[str, tuple[float, float, float, float]] = {ROCK_TYPE.upper(): ROCK_FOOTPRINT_WORLD,
                                                                TREE_TYPE.upper(): TREE_FOOTPRINT_WORLD}
    by_id: dict[int, str] = {placed.objectid: provider.type_name(placed) for placed in document.objects}
    crc_names: dict[int, str] = {placed.type_crc: by_id[placed.objectid] for placed in document.objects}
    # Rounds 31 and 32: the runtime occupancy of newly placed rocks and trees was still resolving (no cells).
    document.object_cells = lambda objectid: frozenset()
    document.obstacle_footprint = lambda type_crc: footprints.get(crc_names.get(type_crc, ""))
    result: ToolResult = run_tool(AgentContext(document, None, provider), "choke_report", {})
    assert [lane["cover_object_count"] for lane in result.data["lanes"]] == [2, 2]
    assert all("choke_without_cover" not in lane["design_flags"] for lane in result.data["lanes"])


def test_path_carve_is_no_apply_layout_recipe() -> None:
    """Path carve's 40-unit bed trenched every route; apply_layout no longer offers it."""
    schema: dict[str, Any] = TOOLS["apply_layout"].input_schema
    assert "Path carve" not in schema["properties"]["recipe"]["enum"]
    assert "recipe" not in schema.get("required", ())
    assert all(tools_layout.ROAD_RECIPE_PRESETS[name].carve == 0 for name in tools_layout.ROAD_RECIPES)


@pytest.mark.parametrize("trail_share,expected", [(0.0, tools_layout.GRADE_ONLY_RECIPE),
                                                   (0.1, tools_layout.TRAIL_RECIPE)])
def test_default_road_recipe_follows_the_learned_trails(monkeypatch: pytest.MonkeyPatch, trail_share: float,
                                                       expected: str) -> None:
    """Shipped Tatooine paints no trails (trail_share 0), so its roads are graded and left unpainted."""
    learned: tools_layout.LearnedRoutes = tools_layout.LearnedRoutes(replace(NO_ROUTE_PROFILE, trail_share=trail_share),
                                                                     "test")
    monkeypatch.setattr(tools_layout, "read_learned_routes", lambda _context, _arguments: learned)
    context: Any = object()
    assert tools_layout.choose_road_recipe(context, {}) == expected
    assert tools_layout.choose_road_recipe(context, {"recipe": "Road"}) == "Road"


def test_base_plate_is_not_a_clearing_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = _web_document(tmp_path, np.zeros((WEB_SIDE_VERTICES, WEB_SIDE_VERTICES), np.uint8))
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[reference.BASE_PLATE_AREAS_KEY] = json.dumps([PLATE_POLYGON_WORLD])
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Record plate")
    clearings: tuple[route_profile.Destination, ...] = tuple(
        route_profile.Destination(route_profile.PLACE_CLEARING, position, np.zeros((0, 2), dtype=int),
                                  CLEARING_REACH_WORLD) for position in (ON_PLATE_CLEARING_WORLD, OPEN_CLEARING_WORLD))
    everywhere: np.ndarray = np.ones(document.heights.shape, dtype=bool)
    destination_map: route_profile.DestinationMap = route_profile.DestinationMap(
        clearings, {route_profile.PLACE_CLEARING: everywhere}, everywhere, np.zeros(everywhere.shape),
        np.zeros(everywhere.shape))
    monkeypatch.setattr(reference, "read_destination_map", lambda *_arguments: destination_map)
    monkeypatch.setattr(reference, "find_corridor_skeleton", lambda _document: None)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    places: tuple[layout_planner.Place, ...] = tools_layout.read_session_places(context)
    assert [place.position for place in places] == [OPEN_CLEARING_WORLD]


def _plan_rim_exits(terrain: layout_planner.Terrain,
                    profile: route_profile.PurposeProfile) -> list[layout_planner.PlannedDestination]:
    """The rim exits plan_destinations serves on terrain for a request with no session places of its own."""
    request: layout_planner.LayoutRequest = replace(make_exit_request(RIM_EXIT_SEED), purpose_profile=profile)
    travel: layout_planner.BaseTravel = layout_planner.measure_base_travel(terrain, request)
    destinations: tuple[layout_planner.PlannedDestination, ...] = layout_planner.plan_destinations(
        terrain, request, profile, np.random.default_rng(RIM_EXIT_SEED), travel)
    return [item for item in destinations if item.kind == route_profile.PLACE_RIM_EXIT]


def test_rim_exit_count_follows_reference_density() -> None:
    """the comb offered a candidate every 400 units and all 41 were required, since Endor reaches all 3 of
    its own. The plan serves the reference's rim exits scaled by playable area, as a quota."""
    terrain: layout_planner.Terrain = make_flat_terrain()
    session_km2: float = (np.count_nonzero(terrain.play_mask) * shaping.CELL ** 2
                          / route_profile.SQUARE_KILOMETRE_SQUARE_WORLD)
    profile: route_profile.PurposeProfile = replace(ENDOR_PURPOSE,
                                                    playable_km2=session_km2 * RIM_EXIT_REFERENCE_AREA_RATIO)
    rim_exits: list[layout_planner.PlannedDestination] = _plan_rim_exits(terrain, profile)
    reference_count: int = ENDOR_PURPOSE.destination_counts[route_profile.PLACE_RIM_EXIT]
    assert len(rim_exits) == round(reference_count / RIM_EXIT_REFERENCE_AREA_RATIO)
    assert len(layout_planner.list_rim_exit_places(terrain, make_exit_request(RIM_EXIT_SEED))) > len(rim_exits)
    assert all(item.role == layout_planner.ROLE_QUOTA for item in rim_exits)


def test_rim_exit_candidates_stand_on_road_ground() -> None:
    """only 14 of the comb's 41 stood on open road ground; the frame buried 28. A candidate stands on open
    road ground, and its strip out to the playable edge, here up a rim mass, stays under the climb limit."""
    flat: layout_planner.Terrain = make_flat_terrain()
    rows: np.ndarray = np.arange(flat.heights_world.shape[0], dtype=np.float64)
    rise_world: np.ndarray = np.maximum(RIM_MASS_FOOT_ROW - rows, 0.0) * RIM_MASS_RISE_PER_ROW_WORLD
    heights_world: np.ndarray = np.repeat(rise_world[:, None], flat.heights_world.shape[1], axis=1)
    terrain: layout_planner.Terrain = replace(flat, heights_world=heights_world,
                                              slope_degrees=relief_raster.measure_slope_degrees(heights_world))
    request: layout_planner.LayoutRequest = make_exit_request(RIM_EXIT_SEED)
    flat_places: list[layout_planner.Place] = layout_planner.list_rim_exit_places(flat, request)
    candidate_row: int = min(round(place.position[1] / shaping.CELL) for place in flat_places)
    # The candidates' own row is road ground: only their strip out to the edge climbs the rim mass.
    assert terrain.slope_degrees[candidate_row - 1:candidate_row + 2].max() <= slope_map.threshold_degrees()
    places: list[layout_planner.Place] = layout_planner.list_rim_exit_places(terrain, request)
    assert places and all(round(place.position[1] / shaping.CELL) != candidate_row for place in places)
    road_ground: np.ndarray = layout_planner.find_open_road_ground(terrain.slope_degrees, terrain.play_mask)
    assert all(road_ground[layout_planner.to_cell(place.position, road_ground.shape)] for place in places)


def test_purpose_gate_judges_planned_rim_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    """reach_rim_exit read 0.0 while the plan served 24 rim exits, because the gate read the session's own
    rim exits (none) instead of the plan's. It judges every required rim exit and each quota one a route reached."""
    def make_rim_exit(position: tuple[float, float], role: str) -> layout_planner.PlannedDestination:
        return layout_planner.PlannedDestination(route_profile.PLACE_RIM_EXIT, position,
                                                 layout_planner.RIM_EXIT_REACH_WORLD, role)

    required: layout_planner.PlannedDestination = make_rim_exit((400.0, 200.0), layout_planner.ROLE_REQUIRED)
    reached: layout_planner.PlannedDestination = make_rim_exit((800.0, 200.0), layout_planner.ROLE_QUOTA)
    dropped: layout_planner.PlannedDestination = make_rim_exit((1200.0, 200.0), layout_planner.ROLE_QUOTA)
    plan: Any = SimpleNamespace(destinations=(required, reached, dropped), unserved=(dropped,), landmark_sites=())
    request: layout_planner.LayoutRequest = replace(make_exit_request(RIM_EXIT_SEED), destinations=())
    judged_cells: list[tuple[tuple[int, int], ...]] = []

    def measure_purpose(*arguments: Any) -> route_profile.PurposeProfile:
        judged_cells.append(arguments[4])
        return replace(ENDOR_PURPOSE, has_trail_network=False)

    monkeypatch.setattr(census, "measure_route_purpose_layer", measure_purpose)
    context: AgentContext = cast(AgentContext, SimpleNamespace(document=None, provider=None))
    stored: tools_layout.StoredLayoutPlan = cast(tools_layout.StoredLayoutPlan,
                                                 SimpleNamespace(request=request, plan=plan))
    tools_layout.judge_purpose_gate(context, stored, False, 0.0)
    expected: tuple[tuple[int, int], ...] = tuple(
        (round(item.position[1] / shaping.CELL), round(item.position[0] / shaping.CELL)) for item in (required, reached))
    assert judged_cells == [expected]


def _spur_on_rim_mass_document() -> MapDocument:
    ramp_cells: np.ndarray = np.maximum(0, np.arange(SPUR_SIDE_VERTICES) - RAMP_START_COLUMN)
    heights: np.ndarray = np.tile(ramp_cells * RAMP_RISE_PER_CELL_COUNTS, (SPUR_SIDE_VERTICES, 1)).astype(np.int16)
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*SPUR_BASES_WORLD[0], 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*SPUR_BASES_WORLD[1], 0.0)),
    ], size=SPUR_SIDE_VERTICES, bounds=SPUR_BOUNDS_WORLD, heights=heights)
    spur: paths.StoredPath = paths.StoredPath(
        SPUR_NAME, ((SPUR_START_X_WORLD, SPUR_ROW_WORLD), (SPUR_END_X_WORLD, SPUR_ROW_WORLD)), paths.Recipe())
    document.sidecar = replace(document.sidecar, paths=(spur,))
    return document


def test_unregradable_spur_tip_is_trimmed() -> None:
    """a rim-exit spur climbed a rim mass and regrade ramped it up the mass. A dead-end tip on a
    rim mass is not ramped; it is cut back to its last sample under the climb limit, as a pocket tip is."""
    document: MapDocument = _spur_on_rim_mass_document()
    heights_before: np.ndarray = document.heights.copy()
    assert [run.path_name for run in playability.list_over_limit_route_runs(document)] == [SPUR_NAME]
    result: ToolResult = run_tool(AgentContext(document, None, provider_for(document)), "regrade_route",
                                  {"path": SPUR_NAME})
    assert not playability.list_over_limit_route_runs(document)
    assert not result.data["unregraded"] and result.data["trimmed_tips"]
    spur: paths.StoredPath = next(path for path in document.sidecar.paths if path.name == SPUR_NAME)
    assert spur.points[0] == (SPUR_START_X_WORLD, SPUR_ROW_WORLD)
    assert spur.points[-1][0] <= (RAMP_START_COLUMN + 1) * shaping.CELL
    np.testing.assert_array_equal(document.heights, heights_before)
    assert "cut back" in (result.warning or "")


def make_mesh_terrain() -> layout_planner.Terrain:
    heights_world: np.ndarray = np.zeros((MESH_SIDE_VERTICES, MESH_SIDE_VERTICES))
    play_mask: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    inset: int = MESH_PLAYABLE_INSET_VERTICES
    play_mask[inset:-inset, inset:-inset] = True
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(heights_world.shape)
    heap_mask: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    side_world: float = (MESH_SIDE_VERTICES - 1) * shaping.CELL
    for centre_x in np.arange(MESH_HEAP_SPACING_WORLD / 2, side_world, MESH_HEAP_SPACING_WORLD):
        for centre_y in np.arange(MESH_HEAP_SPACING_WORLD / 2, side_world, MESH_HEAP_SPACING_WORLD):
            distance_world: np.ndarray = np.hypot(cols * shaping.CELL - centre_x, rows * shaping.CELL - centre_y)
            heap_mask |= distance_world <= MESH_HEAP_RADIUS_WORLD
    return layout_planner.Terrain(heights_world, relief_raster.measure_slope_degrees(heights_world), play_mask, 0.0,
                                  heap_mask=heap_mask)


def make_mesh_request(learned: route_profile.RouteProfile,
                      pads: tuple[tuple[float, float], ...] = ()) -> layout_planner.LayoutRequest:
    side_world: float = (MESH_SIDE_VERTICES - 1) * shaping.CELL
    middle_world: float = side_world / 2
    bases: tuple[tuple[float, float], tuple[float, float]] = (
        (side_world * MESH_BASE_INSET_RATIO, middle_world), (side_world * (1 - MESH_BASE_INSET_RATIO), middle_world))
    lattice_world: np.ndarray = np.arange(MESH_HEAP_SPACING_WORLD, side_world - MESH_CLEARING_EDGE_CLEARANCE_WORLD,
                                          MESH_HEAP_SPACING_WORLD)
    clearings: tuple[layout_planner.Place, ...] = tuple(
        layout_planner.Place(route_profile.PLACE_CLEARING, (float(x), float(y)), MESH_CLEARING_REACH_WORLD)
        for x in lattice_world for y in lattice_world
        if min(math.dist((x, y), base) for base in bases) > MESH_CLEARING_BASE_CLEARANCE_WORLD)
    return layout_planner.LayoutRequest(bases, (), tools_layout.DEFAULT_LANE_COUNT, 0, MESH_SEED, is_trail_mesh=True,
                                        pads=pads, trail_width_world=learned.width_p50_world, route_profile=learned,
                                        purpose_profile=ENDOR_PURPOSE, destinations=clearings)


def measure_planned_cells_per_km2(plan: layout_planner.LayoutPlan, terrain: layout_planner.Terrain) -> float:
    assert plan.network_shape is not None, "a trail web plan measures its network"
    playable_km2: float = (float(np.count_nonzero(terrain.play_mask)) * shaping.CELL ** 2
                           / route_profile.SQUARE_KILOMETRE_SQUARE_WORLD)
    return plan.network_shape.cell_count / playable_km2


def test_trail_mesh_reaches_reference_cell_density() -> None:
    """plan_purpose_routes added one spur per destination and stopped, a tree with one enclosed cell
    where Endor's lattice holds 0.407 per km2. Rings round heaps (plan_mesh_cells) now close cells until the plan
    reaches the learned density, without passing the census's upper bound."""
    terrain: layout_planner.Terrain = make_mesh_terrain()
    plan: layout_planner.LayoutPlan = layout_planner.plan_layout(terrain, make_mesh_request(ENDOR_ROUTES))
    cells_per_km2: float = measure_planned_cells_per_km2(plan, terrain)
    upper_per_km2: float = ENDOR_ROUTES.enclosed_cells_per_km2 * census.REFERENCE_DEPARTURE_FACTOR_RATIO
    assert ENDOR_ROUTES.enclosed_cells_per_km2 <= cells_per_km2 <= upper_per_km2, plan.network_shape
    assert not plan.checks.loop_problems and plan.checks.is_balanced, plan.checks


def test_mesh_stops_at_learned_trail_share() -> None:
    """A ring or shortcut never paints the web past the learned trail share: under a share the spurs alone nearly
    fill, they stop at it, short of the learned cell density."""
    terrain: layout_planner.Terrain = make_mesh_terrain()
    learned: route_profile.RouteProfile = replace(ENDOR_ROUTES, trail_share=MESH_LOW_TRAIL_SHARE_RATIO)
    plan: layout_planner.LayoutPlan = layout_planner.plan_layout(terrain, make_mesh_request(learned))
    links: list[layout_planner.Route] = [route for route in plan.routes
                                         if route.ends_at == layout_planner.ROUTE_END_ROAD]
    assert links, "the spurs leave room for at least one link between roads under the share"
    assert plan.trail_share_ratio <= MESH_LOW_TRAIL_SHARE_RATIO
    assert measure_planned_cells_per_km2(plan, terrain) < learned.enclosed_cells_per_km2, plan.network_shape


def test_pad_trails_planned_when_pads_precede_routes() -> None:
    """the agent placed its 22 pads after apply_layout, so no pad trail was planned (6 of Endor's 31 dead
    ends are pads). The guidance places pads before plan_layout, and a pad standing then gets its pad trail."""
    routes_layer: str = " ".join(guidance.LAND_LAYERS.split()).split("4. Routes.")[1].split("5. Paint.")[0]
    assert routes_layer.index("Place build pads") < routes_layer.index("plan_layout (seed")
    plan: layout_planner.LayoutPlan = layout_planner.plan_layout(
        make_mesh_terrain(), make_mesh_request(ENDOR_ROUTES, MESH_PAD_POSITIONS_WORLD))
    pad_ends: list[tuple[float, float]] = [route.points[-1] for route in plan.routes
                                           if route.ends_at == route_profile.PLACE_PAD]
    assert sorted(pad_ends) == sorted(MESH_PAD_POSITIONS_WORLD), pad_ends


"""Base sites and landmarks on isolated synthetic land maps with the stock game's catalogue and shipped
reference maps; skips when the game is not installed. Nothing outside the temporary map is written. Landmark types
and captures belong to the map's planet."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from editing_helpers import make_editable_map

from tededit import balance, gameplay, headless, masking, placement_tools
from tededit.agent.authoring import district, landmarks, relief_raster, sites
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import tools_gameplay, tools_paint, tools_sites, tools_render, tools_terrain
from tededit.agent.views import AUTHORED_LANDMARKS_KEY
from tededit.document import MapDocument
from tededit.gamedata import find_game_roots

MAP_SIDE_VERTICES = 161
CELL_WORLD = 20.0
HILL_AMPLITUDE_WORLD = 40.0
HILL_WAVELENGTH_WORLD = 900.0
BASE_0: list[float] = [700.0, 700.0]
BASE_1: list[float] = [2500.0, 2500.0]
PAD_OFFSET_WORLD: list[float] = [380.0, 60.0]
REINFORCEMENT_OFFSET_WORLD: list[float] = [-40.0, 400.0]
PAD_SLOT = 1
ROAD_SLOT = 2
ROAD_COLUMN_WORLD = 1500.0
ROAD_HALF_WIDTH_WORLD = 40.0
ROAD_JOIN_TOLERANCE_WORLD = 60.0
PLANET = "Tatooine"
# Shipped Hoth (frozen) has one capture, a mercenary outfitter.
FROZEN_PLANET = "Hoth"
HOTH_CAPTURE_TYPE = "SECONDARY_MERCENARY_OUTFITTER"
OTHER_PLANET_PART = "GEONOSIS"
IMPASSABLE_CODE = 0x100
CLEAR_CODE = 1
LANE_ROW_WORLD = 1600.0
LANE_HALF_WIDTH_WORLD = 40.0
LANE_BASE_0: list[float] = [500.0, LANE_ROW_WORLD]
LANE_BASE_1: list[float] = [2700.0, LANE_ROW_WORLD]
LANDMARK_ON_LANE: list[float] = [1600.0, LANE_ROW_WORLD]
LANDMARK_OFF_AXIS: list[float] = [1700.0, 900.0]
MIN_CLEARING_RADIUS_SPREAD_RATIO = 1.4
CANYON_DRESSING_POINTS: list[list[float]] = [[200., 1600.], [1600., 2000.], [3000., 1600.]]
CANYON_DRESSING_WIDTH_WORLD = 700.0
CANYON_DRESSING_DEPTH_WORLD = 180.0
CANYON_DRESSING_FEATURE_SCALE_WORLD = 480.0
CANYON_DRESSING_SEED = 57
CANYON_DRESSING_ROUGHNESS_RATIO = 0.4
CANYON_OFFSET_PROP_SPAN_WORLD = 80.0
CANYON_OFFSET_PROP_PIVOT_WORLD = 5000.0
# A dirt road passing base 0 through its plate's worn edge band.
PASSING_ROAD_POINTS: list[list[float]] = [[1030.0, 100.0], [1030.0, 1400.0]]
# Two flat levels: 0 below this row, TIER_UPPER_LEVEL_WORLD above it after a cliff of this run; base 0 sits on the
# lower level with its plate reaching the cliff foot.
TIER_EDGE_ROW_WORLD = 1600.0
TIER_EDGE_RUN_WORLD = 60.0
TIER_UPPER_LEVEL_WORLD = 150.0
TIER_BASE_0: list[float] = [700.0, 1350.0]
# The old falloff (0.6 x 350) and its roughness reached well past this; the learned edge run stays inside it.
UNCHANGED_BEYOND_PLATE_WORLD = 160.0


@pytest.fixture(scope="module")
def stock_game() -> headless.Game:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    return headless.load_game(roots[0])


def _context(document: MapDocument, game: headless.Game) -> AgentContext:
    headless.attach_game(document, game)
    return AgentContext(document, game, headless.provider_for(document, game))


def _hilly_heights(scale_world: float) -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES)) * CELL_WORLD
    world: np.ndarray = HILL_AMPLITUDE_WORLD * (1.0 + np.sin(columns * 2 * math.pi / HILL_WAVELENGTH_WORLD)
                                                * np.cos(rows * 2 * math.pi / HILL_WAVELENGTH_WORLD))
    return np.round(world / scale_world).astype(np.int16)


@pytest.fixture
def site_context(tmp_path: Path, stock_game: headless.Game) -> AgentContext:
    probe: MapDocument = make_editable_map(tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16))
    document: MapDocument = make_editable_map(tmp_path, _hilly_heights(probe.height_scale))
    context: AgentContext = _context(document, stock_game)
    for player, position in enumerate((BASE_0, BASE_1)):
        run_tool(context, "place_marker", {"kind": "start", "position": position, "player": player})
    run_tool(context, "place_marker", {"kind": "pad", "position": [float(value) for value in np.add(BASE_0, PAD_OFFSET_WORLD)]})
    run_tool(context, "place_marker", {"kind": "reinforcement", "position": [float(value) for value in np.add(BASE_0, REINFORCEMENT_OFFSET_WORLD)]})
    return context


def test_base_site_frames_a_level_clearing_and_leaves_pads_and_exits_clear(site_context: AgentContext) -> None:
    document: MapDocument = site_context.document
    before_ids: set[int] = {placed.objectid for placed in document.objects}
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "road_slot": ROAD_SLOT, "planet": PLANET, "seed": 3})
    radius_world: float = tools_sites.DEFAULT_BASE_RADIUS_WORLD
    assert result.data["dressing_source"].startswith(f"shipped {PLANET}")
    assert 0 < result.data["dressing_count"] <= tools_sites.MAX_BASE_DRESSING_COUNT
    assert result.data["close_dressing_target"] > 0
    assert result.data["relief_before_world"] > tools_sites.MAX_CLEARING_RELIEF_WORLD
    assert result.data["relief_after_world"] <= tools_sites.MAX_CLEARING_RELIEF_WORLD
    column: int = round(BASE_0[0] / CELL_WORLD)
    row: int = round(BASE_0[1] / CELL_WORLD)
    assert document.layers[row, column] == result.data["pad_slot_used"]
    keep_clear: list[tuple[float, float]] = [tuple(np.add(BASE_0, PAD_OFFSET_WORLD)), tuple(np.add(BASE_0, REINFORCEMENT_OFFSET_WORLD))]
    # The team build pads are checked in test_agent_dressing_reference; this counts the dressing.
    pad_ids: set[int] = set(result.data["build_pads"]["ids"])
    new_objects: list[object] = [placed for placed in document.objects
                                 if placed.objectid not in before_ids | pad_ids]
    assert len(new_objects) == result.data["dressing_count"]
    outline: tuple[tuple[float, float], ...] = tuple(tuple(point) for point in result.data["clearing_outline"])
    radii_world: list[float] = [math.dist(point, BASE_0) for point in outline]
    # The clearing is not a disc: its radius swings well beyond the outline's fine detail.
    assert max(radii_world) / min(radii_world) >= MIN_CLEARING_RADIUS_SPREAD_RATIO
    for placed in new_objects:
        position: tuple[float, float] = tuple(placed.position[:2])
        assert sites.structure_distance_world(position, sites.base_structure_footprints(
            document, site_context.provider, tuple(BASE_0), 0)) > 0.0
        assert all(math.dist(position, marker) >= tools_sites.GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD for marker in keep_clear)
    report: balance.BalanceReport = balance.report(document, site_context.provider, tools_sites.REACHABILITY_CLASS)
    assert not report.unreachable
    probe_world: float = radius_world * tools_sites.EXIT_PROBE_RADIUS_RATIO
    probes: tuple[tuple[float, float], ...] = tuple(
        sites.point_at(tuple(BASE_0), bearing, probe_world) for bearing in result.data["exit_bearings_degrees"])
    distances_world: np.ndarray = tools_sites._measure_probe_distances(
        document, tuple(BASE_0), probes, tools_sites._occupied_cells(document),
        probe_world + tools_sites.REACHABILITY_WINDOW_MARGIN_WORLD)
    assert np.all(tools_sites._open_probes(distances_world, probe_world))


def test_base_site_keeps_stored_road_paint_outside_its_solid_core(site_context: AgentContext) -> None:
    """The temperate layer replay: the worn plate edge and wheel tracks painted the fringe slot over a trail passing
    the plate, and each base merged two of the trail web's cells."""
    document: MapDocument = site_context.document
    run_tool(site_context, "carve_path", {"recipe": "Dirt road", "points": PASSING_ROAD_POINTS,
                                          "texture_slot": ROAD_SLOT})
    road_paint: np.ndarray = tools_paint.protected_road_mask(document)
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "planet": PLANET, "seed": 3})
    outline: tuple[tuple[float, float], ...] = tuple(tuple(point) for point in result.data["clearing_outline"])
    structures: np.ndarray = sites.plate_footprint_mask(road_paint.shape, sites.base_structure_footprints(
        document, site_context.provider, tuple(BASE_0), 0), margin_world=0.0)
    kept: np.ndarray = road_paint & ~sites.plate_core_mask(outline, road_paint.shape) & ~structures
    assert (road_paint & masking.polygon_plane(outline, road_paint.shape)).any(), "the road must reach the plate"
    assert np.all(document.layers[kept] == ROAD_SLOT)


def _two_level_heights(scale_world: float) -> np.ndarray:
    rows: np.ndarray = np.indices((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES))[0] * CELL_WORLD
    rise_ratio: np.ndarray = np.clip((rows - TIER_EDGE_ROW_WORLD) / TIER_EDGE_RUN_WORLD, 0.0, 1.0)
    return np.round(rise_ratio * TIER_UPPER_LEVEL_WORLD / scale_world).astype(np.int16)


def test_base_site_on_a_tier_map_keeps_the_levels_beyond_its_plate(tmp_path: Path, stock_game: headless.Game) -> None:
    """The urban layer replay: a falloff of 0.6 times the radius dragged the upper level down beyond the plate until
    it no longer counted as a level. On a tier map the clearing joins its level over the map's own edge run."""
    probe: MapDocument = make_editable_map(tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16))
    document: MapDocument = make_editable_map(tmp_path, _two_level_heights(probe.height_scale))
    context: AgentContext = _context(document, stock_game)
    for player, position in enumerate((TIER_BASE_0, BASE_1)):
        run_tool(context, "place_marker", {"kind": "start", "position": position, "player": player})
    level: tools_sites.ClearingLevel = tools_sites.choose_clearing_level(
        document, tools_sites.DEFAULT_BASE_RADIUS_WORLD, 0.0)
    assert level.height_world < TIER_UPPER_LEVEL_WORLD / 2
    assert level.falloff_world < tools_sites.DEFAULT_BASE_RADIUS_WORLD * tools_sites.CLEARING_FALLOFF_RADIUS_RATIO
    heights_before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, "build_base_site", {"team": 0, "pad_slot": PAD_SLOT, "planet": PLANET,
                                                               "seed": 3})
    outline: tuple[tuple[float, float], ...] = tuple(tuple(point) for point in result.data["clearing_outline"])
    plate: np.ndarray = masking.polygon_plane(outline, document.heights.shape)
    beyond_world: np.ndarray = relief_raster.measure_distance_cells(plate) * CELL_WORLD
    far: np.ndarray = beyond_world > UNCHANGED_BEYOND_PLATE_WORLD
    assert far.any()
    assert np.array_equal(document.heights[far], heights_before[far])


def test_clearing_on_rolling_ground_keeps_the_radius_falloff(site_context: AgentContext) -> None:
    level: tools_sites.ClearingLevel = tools_sites.choose_clearing_level(
        site_context.document, tools_sites.DEFAULT_BASE_RADIUS_WORLD, HILL_AMPLITUDE_WORLD)
    assert level == tools_sites.ClearingLevel(
        HILL_AMPLITUDE_WORLD, tools_sites.DEFAULT_BASE_RADIUS_WORLD * tools_sites.CLEARING_FALLOFF_RADIUS_RATIO)


def test_base_site_is_one_undo_step(site_context: AgentContext) -> None:
    document: MapDocument = site_context.document
    before: bytes = document.preview_bytes
    entries_before: int = len(document.history.entries()[0])
    run_tool(site_context, "build_base_site", {"team": 1, "pad_slot": PAD_SLOT, "planet": PLANET, "seed": 4})
    undo_labels: tuple[str, ...] = document.history.entries()[0]
    assert len(undo_labels) == entries_before + 1
    assert "Build base site" in undo_labels[-1]
    assert document.undo()
    assert document.preview_bytes == before


def test_approach_road_joins_the_nearest_painted_road(site_context: AgentContext) -> None:
    run_tool(site_context, "paint_texture", {"slot": ROAD_SLOT, "polygon": [
        [ROAD_COLUMN_WORLD - ROAD_HALF_WIDTH_WORLD, 0.0], [ROAD_COLUMN_WORLD + ROAD_HALF_WIDTH_WORLD, 0.0],
        [ROAD_COLUMN_WORLD + ROAD_HALF_WIDTH_WORLD, 3200.0], [ROAD_COLUMN_WORLD - ROAD_HALF_WIDTH_WORLD, 3200.0]],
        "edge_roughness": 0.0})
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "road_slot": ROAD_SLOT, "planet": PLANET, "seed": 5})
    assert f"texture slot {ROAD_SLOT}" in result.data["approach_note"]
    assert abs(result.data["approach"][-1][0] - ROAD_COLUMN_WORLD) <= ROAD_JOIN_TOLERANCE_WORLD
    assert not any("no road" in warning for warning in result.data["warnings"])


def test_base_site_without_a_base_marker_refuses(tmp_path: Path, stock_game: headless.Game) -> None:
    context: AgentContext = _context(
        make_editable_map(tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16)), stock_game)
    with pytest.raises(AgentToolError, match="No matching team base marker"):
        run_tool(context, "build_base_site", {"team": 0, "pad_slot": PAD_SLOT, "planet": PLANET})


def test_list_landmark_kinds_reports_the_family_catalogue(site_context: AgentContext) -> None:
    result: ToolResult = run_tool(site_context, "list_landmark_kinds", {"family": "arid"})
    assert {"ruin_field", "crashed_ship", "rock_formation", "fortress"} <= set(result.data["available"])
    assert "monument" not in result.data["available"]


def test_landmark_types_belong_to_the_planet(site_context: AgentContext) -> None:
    hoth_fortress: landmarks.LandmarkRecipe = tools_sites._available_recipes(
        site_context, landmarks.FAMILY_FROZEN, FROZEN_PLANET)["fortress"]
    unplaced_fortress: landmarks.LandmarkRecipe = tools_sites._available_recipes(
        site_context, landmarks.FAMILY_FROZEN, None)["fortress"]
    assert hoth_fortress.centre_types
    assert not any(OTHER_PLANET_PART in name for name in hoth_fortress.centre_types + hoth_fortress.satellite_types)
    assert any(OTHER_PLANET_PART in name for name in unplaced_fortress.centre_types)


def test_capture_takes_the_planet_reference_type(site_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic map holds no planet name, so the planet's shipped map is opened as the tool opens it."""
    side_world: float = (MAP_SIDE_VERTICES - 1) * CELL_WORLD
    monkeypatch.setattr(tools_gameplay, "_open_playability_reference", lambda context, arguments: (
        tools_gameplay.open_planet_reference(
            context.game, FROZEN_PLANET, ROLE_SKIRMISH, side_world=side_world)))
    result: ToolResult = run_tool(site_context, "place_marker", {"kind": "capture", "position": LANDMARK_OFF_AXIS})
    assert result.data["type"].upper() == HOTH_CAPTURE_TYPE


def test_unavailable_landmark_kind_refuses_with_the_available_list(site_context: AgentContext) -> None:
    before: bytes = site_context.document.preview_bytes
    with pytest.raises(AgentToolError, match="available: ruin_field, crashed_ship, rock_formation, monument"):
        run_tool(site_context, "place_landmark", {"kind": "fortress", "position": LANDMARK_OFF_AXIS, "family": "temperate"})
    assert site_context.document.preview_bytes == before


def test_landmark_reads_as_a_composed_feature_and_undoes(site_context: AgentContext, tmp_path: Path) -> None:
    document: MapDocument = site_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(site_context, "place_landmark", {
        "kind": "rock_formation", "position": LANDMARK_OFF_AXIS, "planet": PLANET, "seed": 2})
    counts: dict[str, int] = result.data["per_type_counts"]
    assert result.data["centrepiece"] in counts
    assert sum(counts.values()) >= 4
    assert result.data["radius_world"] >= 200.0
    assert not result.data["warnings"]
    report: balance.BalanceReport = balance.report(document, site_context.provider, tools_sites.REACHABILITY_CLASS)
    assert not report.unreachable
    recorded: tuple[tuple[str, str], ...] = document.sidecar.extra
    assert AUTHORED_LANDMARKS_KEY in dict(recorded)
    target: tools_render.ReviewTarget = next(target for target in tools_render.default_game_targets(site_context)
                                            if target.label == "largest landmark")
    assert target.selection_reason.startswith("placed landmark: rock_formation")
    assert document.undo()
    assert document.preview_bytes == before
    assert AUTHORED_LANDMARKS_KEY not in dict(document.sidecar.extra)
    assert document.redo()
    assert document.sidecar.extra == recorded
    saved_path: Path = tmp_path / "landmark.ted"
    document.save(saved_path)
    reopened: MapDocument = MapDocument.open(saved_path)
    assert reopened.sidecar.extra == recorded
    reopened_context: AgentContext = _context(reopened, site_context.game)
    assert next(target for target in tools_render.default_game_targets(reopened_context)
                if target.label == "largest landmark").selection_reason.startswith("placed landmark: rock_formation")


@pytest.mark.parametrize("dress_walls", [None, False])
def test_canyon_dressing_is_measured_family_scoped_and_one_undo(
    site_context: AgentContext, dress_walls: bool | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = site_context.document
    # The synthetic fixture deliberately omits the optional planet setting.
    monkeypatch.setattr(tools_terrain.fields, "read_value", lambda *_: PLANET)
    before: bytes = document.preview_bytes
    entries_before: int = len(document.history.entries()[0])
    arguments: dict[str, object] = {"kind": "canyon", "points": CANYON_DRESSING_POINTS,
        "width": CANYON_DRESSING_WIDTH_WORLD, "amplitude": CANYON_DRESSING_DEPTH_WORLD,
        "feature_scale": CANYON_DRESSING_FEATURE_SCALE_WORLD, "edge_roughness": CANYON_DRESSING_ROUGHNESS_RATIO, "seed": CANYON_DRESSING_SEED}
    if dress_walls is not None:
        arguments["dress_walls"] = dress_walls
    result: ToolResult = run_tool(site_context, "shape_landform", arguments)
    after: bytes = document.preview_bytes
    if dress_walls is False:
        assert result.data["dressing_ids"] == []
        assert result.data["dressed_length_world_units"] == 0
    else:
        assert result.data["dressing_ids"]
        assert result.data["dressed_length_world_units"] > 0
        for object_id in result.data["dressing_ids"]:
            name: str = site_context.provider.type_name(document.object(object_id)).upper()
            assert "TATOOINE" in name or name.startswith("PROP_ROCK_CLUSTER_")
    assert len(document.history.entries()[0]) == entries_before + 1
    assert document.undo()
    assert document.preview_bytes == before
    assert document.redo()
    assert all(document.object(object_id) for object_id in result.data["dressing_ids"])
    assert document.undo()
    repeated: ToolResult = run_tool(site_context, "shape_landform", arguments)
    assert document.preview_bytes == after
    assert repeated.data["dressed_length_world_units"] == result.data["dressed_length_world_units"]


def test_failed_canyon_dressing_rolls_back_terrain_and_redo(
    site_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = site_context.document
    monkeypatch.setattr(tools_terrain.fields, "read_value", lambda *_: PLANET)
    before: bytes = document.preview_bytes
    history: tuple[tuple[str, ...], tuple[str, ...]] = document.history.entries()

    def refuse_placement(*arguments: object, **keywords: object) -> list[int]:
        raise AgentToolError("injected wall dressing refusal")

    monkeypatch.setattr(document, "place_objects", refuse_placement)
    with pytest.raises(AgentToolError, match="injected wall dressing refusal"):
        run_tool(site_context, "shape_landform", {"kind": "canyon", "points": CANYON_DRESSING_POINTS,
            "width": CANYON_DRESSING_WIDTH_WORLD, "amplitude": CANYON_DRESSING_DEPTH_WORLD,
            "feature_scale": CANYON_DRESSING_FEATURE_SCALE_WORLD, "edge_roughness": CANYON_DRESSING_ROUGHNESS_RATIO, "seed": CANYON_DRESSING_SEED})
    assert document.preview_bytes == before
    assert document.history.entries() == history


def test_offcentre_rock_cannot_cross_checked_map_boundaries(
    site_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools_terrain.fields, "read_value", lambda *_: PLANET)
    extent: placement_tools.ModelExtent = placement_tools.ModelExtent(
        CANYON_OFFSET_PROP_SPAN_WORLD, CANYON_OFFSET_PROP_SPAN_WORLD,
        CANYON_OFFSET_PROP_PIVOT_WORLD, 0., CANYON_OFFSET_PROP_SPAN_WORLD, CANYON_OFFSET_PROP_SPAN_WORLD)
    monkeypatch.setattr(placement_tools, "measure_model_extent", lambda *_: extent)
    result: ToolResult = run_tool(site_context, "shape_landform", {"kind": "canyon", "points": CANYON_DRESSING_POINTS,
        "width": CANYON_DRESSING_WIDTH_WORLD, "amplitude": CANYON_DRESSING_DEPTH_WORLD,
        "feature_scale": CANYON_DRESSING_FEATURE_SCALE_WORLD, "edge_roughness": CANYON_DRESSING_ROUGHNESS_RATIO,
        "seed": CANYON_DRESSING_SEED})
    assert result.data["changed"] > 0
    assert result.data["dressing_ids"] == []
    assert result.data["dressed_length_world_units"] == 0


def test_landmark_on_the_base_axis_warns(site_context: AgentContext) -> None:
    middle: list[float] = [float(value) for value in np.mean([BASE_0, BASE_1], axis=0)]
    result: ToolResult = run_tool(site_context, "place_landmark", {
        "kind": "ruin_field", "position": middle, "planet": PLANET, "seed": 1})
    assert any("base-to-base axis" in warning for warning in result.data["warnings"])


def test_landmark_that_closes_the_only_lane_is_refused(tmp_path: Path, stock_game: headless.Game) -> None:
    codes: np.ndarray = np.full((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), IMPASSABLE_CODE, dtype=np.int64)
    lane_rows: slice = slice(round((LANE_ROW_WORLD - LANE_HALF_WIDTH_WORLD) / CELL_WORLD),
                             round((LANE_ROW_WORLD + LANE_HALF_WIDTH_WORLD) / CELL_WORLD) + 1)
    # make_editable_map takes passability indexed [x, y]; the document reads it back as [y, x].
    codes[:, lane_rows] = CLEAR_CODE
    document: MapDocument = make_editable_map(
        tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16), passability=codes)
    context: AgentContext = _context(document, stock_game)
    for player, position in enumerate((LANE_BASE_0, LANE_BASE_1)):
        run_tool(context, "place_marker", {"kind": "start", "position": position, "player": player})
    assert math.isfinite(balance.report(document, context.provider, tools_sites.REACHABILITY_CLASS).start_pairs[(0, 1)])
    before: bytes = document.preview_bytes
    # Most rock and ruin props occupy no cells in the engine; the Massassi temple's footprint spans the lane.
    with pytest.raises(AgentToolError, match="would block ground paths"):
        run_tool(context, "place_landmark", {"kind": "monument", "position": LANDMARK_ON_LANE,
                                             "family": "temperate", "seed": 0})
    assert document.preview_bytes == before
    rows: list[gameplay.Row] = gameplay.marker_report(document, context.provider).rows
    assert len(rows) == 2

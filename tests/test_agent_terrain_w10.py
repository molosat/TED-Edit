"""W10 terrain: the playable steep cap, corridor holds and depths, Ford and river tracks, short ramps, track
texture edits, rock shelves and their steep budget, and playable slope outside carved channels. Synthetic maps only;
no game data."""
from __future__ import annotations

import numpy as np
import pytest

from tededit import headless, lint, paths, shaping, slope_rule
from tededit.agent.authoring import relief_profile
from tededit.agent import (AgentContext, AgentToolError, ToolResult, bridge_decks, census, reference, run_tool,
                           tools_layout, tools_relief, tools_shelves, tools_terrain)
from tededit.document import MapDocument
from tededit.templates import TemplateChoice
from tededit.terrain import sample_heights

MAP_PATCHES = "6x6"
SEED = 7
RIVER_POINTS_WORLD = [[400.0, 400.0], [2200.0, 1100.0], [3000.0, 3300.0]]
RIVER_WIDTH_WORLD = 260.0
# a River this wide stores a bed over the canyon rule's 300.
WIDE_RIVER_WIDTH_WORLD = 700.0
# Rows either side of the map's middle row whose under-table cells a C8 test recodes Steep; the river crosses them.
C8_STRIP_HALF_ROWS = 2
RIVER_DEPTH_WORLD = 120.0
# A wet River's bed stands one pond depth (default 20) under a table at most one pond depth under the floor
# (tools_water.plan_river_water), so the 120 carve these tests used before an earlier run is now refused on wet planets; dry canyons keep it.
WET_RIVER_DEPTH_WORLD = 35.0
CANYON_POINTS_WORLD = [[1800.0, 200.0], [2100.0, 1800.0], [1800.0, 3500.0]]
FORD_POINTS_WORLD = [[1300.0, 1500.0], [1950.0, 1950.0], [2700.0, 1700.0]]
HOLD_TOLERANCE_WORLD = 2.0
SCALE_FACTOR = 0.5
HILL_AMPLITUDE_WORLD = 80.0
HILL_FEATURE_SCALE_WORLD = 700.0
SCULPT_RADIUS_WORLD = 300.0
SCULPT_STRENGTH_WORLD = 80.0
EDGE_ROUGHNESS_RATIO = 0.5
WALL_STEP_RAW_UNITS = 2000
SHELF_POLYGON_WORLD = [[600.0, 600.0], [3100.0, 600.0], [3100.0, 3100.0], [600.0, 3100.0]]
SHELF_COUNT = 6
LONG_RAMP_LIMIT_RATIO = 1.1
MIN_FORD_RAISE_WORLD = 60.0
# A wet River's shoulder is sampled on its bank top, its bed half-width plus its bank, so it reads near the carve.
MIN_RIVER_DEPTH_WORLD = 15.0
# A wet River's shoulder, at its bed half-width plus its bank, stands about 2 under the uncarved ground (the bank's
# smoothstep tail and the bed's width variation); at 0.75 x its stored bed width it stood 23 under, on the wall.
MAX_BANK_TOP_DROP_WORLD = 5.0
MIN_ROCK_FACE_SHARE_RATIO = 0.5
RAMP_WIDTH_WORLD = 200.0
# an earlier run forest asked for 65 shelves on Endor and reached 6.4 per 100 ha against 2.3.
R29_ENDOR_SHELF_COUNT = 65
R29_ENDOR_SHELVES_PER_100_HECTARES = 6.4
CARVE_POINTS_WORLD: list[list[float]] = [[500.0, 900.0], [1500.0, 1150.0], [2600.0, 900.0]]
PATH_SPACING_WORLD = 900.0
# Kernel track_type values: 0 shoreline, 1 road, 2 river.
RIVER_TRACK_TYPE = 2
# Flat ground around a carved dry canyon holds no steep cell; only the channel's walls are steep.
MAX_OPEN_GROUND_STEEP_SHARE = 0.0
# One shelf face steepens about 0.05-0.1% of this map's playable area, so this budget is spent after a few shelves.
SMALL_STEEP_BUDGET_SHARE = 0.002
# The first shelves raise this flat map's fine relief RMS from 0 by about 0.2-0.5 each, so this is spent after a few.
SMALL_FINE_RELIEF_BUDGET_WORLD = 0.5
# A budget no shelf count reaches, so only the other budget can stop the shelves.
UNREACHED_STEEP_SHARE = 1.0
UNREACHED_FINE_RELIEF_WORLD = 1000.0
# A deck 200 long and 60 wide along x at (1000, 1000), and a rock form reaching 30 from its pivot.
DECK_MIDPOINT_WORLD = (1000.0, 1000.0)
DECK_SPAN_WORLD = 200.0
DECK_WIDTH_WORLD = 60.0
DECK_SURFACE_WORLD = 50.0
ROCK_REACH_WORLD = 30.0


def make_context(planet: str | None = None) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    if planet is not None:
        document.set_field("map.planet_name", None, planet)
    return AgentContext(document, None, headless.provider_for(document, None))


def full_polygon(document: MapDocument) -> list[list[float]]:
    side_world: float = (document.width - 1) * shaping.CELL
    return [[0.0, 0.0], [side_world, 0.0], [side_world, side_world], [0.0, side_world]]


def carve_river(context: AgentContext, points: list[list[float]] = RIVER_POINTS_WORLD) -> ToolResult:
    is_wet: bool = tools_terrain._read_river_track_texture(context.document) is not None
    depth_world: float = WET_RIVER_DEPTH_WORLD if is_wet else RIVER_DEPTH_WORLD
    return run_tool(context, "carve_path", {"recipe": "River", "points": points, "texture_slot": 0,
                                            "width": RIVER_WIDTH_WORLD, "carve_depth": depth_world})


def read_depth_world(document: MapDocument) -> float:
    return tools_terrain.measure_carved_corridor_depths(document)[0].depth_world_units


def test_hills_beside_existing_walls_are_measured_on_the_playable_area() -> None:
    context: AgentContext = make_context()
    # A steep wall already on the map pushes the playable share over the fallback limit.
    context.document.heights[:, : context.document.width // 2] = WALL_STEP_RAW_UNITS
    before: float = float(np.mean(slope_rule.slope_plane(context.document.heights)[
        census._build_rim_playable_mask(context.document)] > reference.STEEP_SLOPE_MIN_DEGREES))
    result: ToolResult = run_tool(context, "shape_landform", {
        "kind": "hills", "polygon": full_polygon(context.document), "amplitude": HILL_AMPLITUDE_WORLD,
        "feature_scale": HILL_FEATURE_SCALE_WORLD, "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED})
    assert result.data["playable_steep_share_before"] == pytest.approx(before)
    assert result.data["steep_limit_share"] >= before
    assert result.data["playable_steep_share_after"] <= result.data["steep_limit_share"]
    assert result.data["changed"]


def test_river_water_code_covers_wet_width() -> None:
    """a wet River codes Water on every cell under its table, not only on the bed-wide ribbon
    apply_path's River rule marks, in the carve's own undo step; a dry bed writes no Water."""
    for width_world in (RIVER_WIDTH_WORLD, WIDE_RIVER_WIDTH_WORLD):
        context: AgentContext = make_context("Naboo")
        document: MapDocument = context.document
        run_tool(context, "carve_path", {"recipe": "River", "points": RIVER_POINTS_WORLD, "texture_slot": 0,
                                         "width": width_world})
        level_world: float | None = reference.read_water_level_world(document)
        assert level_world is not None
        wet: np.ndarray = read_world_heights(document) < level_world
        assert np.count_nonzero(wet) > 0
        assert not np.any(wet & (document.passability != paths.WATER)), width_world
        document.undo()
        assert not np.any(document.passability == paths.WATER)
    dry: AgentContext = make_context("Tatooine")
    carve_river(dry)
    assert not np.any(dry.document.passability == paths.WATER)


def read_c8_water_messages(context: AgentContext) -> list[str]:
    return [finding.message for finding in lint.check_map(context.document, context.provider, rules=("C8",))
            if "lack the Water code" in finding.message]


def test_c8_judges_wet_river_without_bridge() -> None:
    """a map storing a carve_path River is judged on the ribbon under its table, with no bridge on
    it: a fresh carve passes, and under-table ribbon recoded Steep names carve_path River."""
    context: AgentContext = make_context("Naboo")
    document: MapDocument = context.document
    run_tool(context, "carve_path", {"recipe": "River", "points": RIVER_POINTS_WORLD, "texture_slot": 0,
                                     "width": RIVER_WIDTH_WORLD})
    assert read_c8_water_messages(context) == []
    level_world: float | None = reference.read_water_level_world(document)
    assert level_world is not None
    middle_row: int = document.heights.shape[0] // 2
    strip: slice = slice(middle_row - C8_STRIP_HALF_ROWS, middle_row + C8_STRIP_HALF_ROWS + 1)
    codes: np.ndarray = document.passability[strip].copy()
    codes[read_world_heights(document)[strip] < level_world] = slope_rule.STEEP
    document._apply_plane("passability", strip, slice(0, document.width), codes, label="Editor paint")
    [message] = read_c8_water_messages(context)
    assert "under the water table" in message and "carve_path River writes it; undo and carve again" in message


def test_carved_depth_is_reported_per_stored_path() -> None:
    context: AgentContext = make_context("Naboo")
    carve_river(context)
    depths: list[tools_terrain.CorridorDepth] = tools_terrain.measure_carved_corridor_depths(context.document)
    assert [depth.path_name for depth in depths] == ["Path 1"]
    # A wet River stores its bed width; its declared width is the water's.
    assert depths[0].width_world_units == context.document.sidecar.paths[0].recipe.width
    assert depths[0].depth_world_units > MIN_RIVER_DEPTH_WORLD


def read_world_heights(document: MapDocument) -> np.ndarray:
    return document.heights.astype(np.float64) * document.height_scale


def read_shoulder_heights_world(world: np.ndarray, path: paths.StoredPath, offset_world: float) -> np.ndarray:
    """Heights on the two lines offset_world either side of the path's centreline, averaged per course sample."""
    curve: np.ndarray
    curve, _arc = paths.curve_of(path.points)
    return np.mean([sample_heights(world, *paths.offset_polyline(curve, side_offset_world).T)
                    for side_offset_world in (-offset_world, offset_world)], axis=0)


def test_wet_river_shoulder_sits_on_the_bank_top() -> None:
    """A wet River stores its bed width, so its shoulder is read past the bed half-width plus its bank,
    on the uncarved ground, rather than at 0.75 x that width on the wall under the water."""
    context: AgentContext = make_context("Naboo")
    before_world: np.ndarray = read_world_heights(context.document)
    carve_river(context)
    after_world: np.ndarray = read_world_heights(context.document)
    path: paths.StoredPath = context.document.sidecar.paths[0]
    bank_top_world: float = path.recipe.width * tools_terrain.HALF_RATIO + path.recipe.bank
    wall_world: float = path.recipe.width * tools_terrain.CORRIDOR_SHOULDER_WIDTH_RATIO
    for offset_world, is_on_bank_top in ((bank_top_world, True), (wall_world, False)):
        drop_world: float = float(np.median(read_shoulder_heights_world(before_world, path, offset_world)
                                            - read_shoulder_heights_world(after_world, path, offset_world)))
        assert (drop_world <= MAX_BANK_TOP_DROP_WORLD) == is_on_bank_top, (offset_world, drop_world)
    depth: tools_terrain.CorridorDepth = tools_terrain.measure_carved_corridor_depths(context.document)[0]
    assert depth.depth_world_units >= path.recipe.carve - MAX_BANK_TOP_DROP_WORLD


def test_dry_corridor_depth_keeps_its_shoulder_ratio() -> None:
    """Only a wet River moves its shoulder: a carved Path on the same wet planet still reads its shoulder at
    CORRIDOR_SHOULDER_WIDTH_RATIO x width."""
    context: AgentContext = make_context("Naboo")
    run_tool(context, "carve_path", {"recipe": "Path carve", "points": CARVE_POINTS_WORLD})
    path: paths.StoredPath = context.document.sidecar.paths[0]
    world: np.ndarray = read_world_heights(context.document)
    curve: np.ndarray
    curve, _arc = paths.curve_of(path.points)
    bed_world: np.ndarray = np.asarray(sample_heights(world, *curve.T))
    shoulder_world: np.ndarray = read_shoulder_heights_world(
        world, path, path.recipe.width * tools_terrain.CORRIDOR_SHOULDER_WIDTH_RATIO)
    depth: tools_terrain.CorridorDepth = tools_terrain.measure_carved_corridor_depths(context.document)[0]
    assert depth.depth_world_units == pytest.approx(float(np.median(shoulder_world - bed_world)))


def test_dry_river_bed_keeps_its_shoulder_ratio_after_a_planet_change() -> None:
    """Wetness is read from the stored path (carve_path stores the River track only on a wet River), not the planet
    now set, so a dry bed keeps CORRIDOR_SHOULDER_WIDTH_RATIO x width on a planet that has a river texture."""
    context: AgentContext = make_context("Tatooine")
    carve_river(context)
    context.document.set_field("map.planet_name", None, "Naboo")
    recipe: paths.Recipe = context.document.sidecar.paths[0].recipe
    assert tools_terrain._choose_shoulder_offset_world(recipe) == (
        recipe.width * tools_terrain.CORRIDOR_SHOULDER_WIDTH_RATIO)


@pytest.mark.parametrize("tool,arguments", [
    ("scale_heights", {"factor": SCALE_FACTOR, "pivot_height": 0.0}),
    ("shape_landform", {"kind": "hills", "amplitude": HILL_AMPLITUDE_WORLD, "feature_scale": HILL_FEATURE_SCALE_WORLD,
                        "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED}),
    ("sculpt", {"op": "raise", "centre": RIVER_POINTS_WORLD[1], "radius": SCULPT_RADIUS_WORLD,
                "strength": SCULPT_STRENGTH_WORLD}),
])
def test_relief_tools_hold_carved_corridors(tool: str, arguments: dict[str, object]) -> None:
    context: AgentContext = make_context("Naboo")
    carve_river(context)
    bed_mask: np.ndarray = census.rasterize_path_corridors(context.document)
    bed_before: np.ndarray = context.document.heights[bed_mask].copy()
    if tool == "shape_landform":
        arguments = {**arguments, "polygon": full_polygon(context.document)}
    run_tool(context, tool, arguments)
    changed_world: np.ndarray = np.abs(context.document.heights[bed_mask].astype(np.float64) - bed_before) \
        * context.document.height_scale
    assert changed_world.max() <= HOLD_TOLERANCE_WORLD


def test_temperate_river_gets_a_naboo_track_in_one_undo_step() -> None:
    context: AgentContext = make_context("Naboo")
    result: ToolResult = carve_river(context)
    track: object = context.document.tracks[result.data["track"]]
    properties: dict[str, object] = dict(track.properties)
    assert track.texture == "W_River_07.tga"
    assert properties["display_flags"] == tools_terrain.RIVER_TRACK_DISPLAY_FLAGS
    assert properties["u_scroll"] == pytest.approx(tools_terrain.RIVER_TRACK_PROPERTIES["u_scroll"])
    assert properties["track_type"] == RIVER_TRACK_TYPE
    assert track.widths == pytest.approx([RIVER_WIDTH_WORLD * tools_terrain.RIVER_TRACK_WIDTH_RATIO] * len(track.widths))
    record_track: paths.TrackRef = context.document.sidecar.paths[-1].record.track
    assert paths.resolve_track(context.document.tracks, record_track) == result.data["track"]
    assert context.document.undo()
    assert not context.document.tracks and not context.document.sidecar.paths


def test_arid_river_is_a_dry_bed_without_track_or_water() -> None:
    context: AgentContext = make_context("Tatooine")
    result: ToolResult = carve_river(context)
    assert result.data["dry_bed"] is True and "track" not in result.data
    assert not context.document.tracks
    assert not np.any(context.document.passability == paths.WATER)


def test_ford_raises_a_canyon_bed_without_water() -> None:
    context: AgentContext = make_context("Tatooine")
    run_tool(context, "carve_path", {"recipe": "Path carve", "points": CANYON_POINTS_WORLD,
                                     "width": RIVER_WIDTH_WORLD, "carve_depth": RIVER_DEPTH_WORLD})
    before: np.ndarray = context.document.heights.copy()
    result: ToolResult = run_tool(context, "carve_path", {"recipe": "Ford", "points": FORD_POINTS_WORLD, "texture_slot": 0})
    assert result.data["changed"]
    raised_world: np.ndarray = (context.document.heights.astype(np.float64) - before) * context.document.height_scale
    assert raised_world.max() > MIN_FORD_RAISE_WORLD
    assert not np.any(context.document.passability == paths.WATER)
    assert not tools_terrain._is_carved_path(context.document.sidecar.paths[-1].recipe)
    with pytest.raises(AgentToolError, match="no carve_depth"):
        run_tool(context, "carve_path", {"recipe": "Ford", "points": FORD_POINTS_WORLD, "texture_slot": 0,
                                         "carve_depth": RIVER_DEPTH_WORLD})


def test_ramp_warns_from_eighteen_percent_of_the_side() -> None:
    context: AgentContext = make_context()
    side_world: float = (min(context.document.heights.shape) - 1) * shaping.CELL
    length_world: float = side_world * tools_terrain.RAMP_WARNING_LENGTH_SIDE_RATIO * LONG_RAMP_LIMIT_RATIO
    first: ToolResult = run_tool(context, "ramp", {"start": [200.0, 500.0], "end": [200.0 + length_world, 500.0],
                                                   "width": RAMP_WIDTH_WORLD})
    assert "carve_path recipe Ford" in first.data["warnings"][0]
    with pytest.raises(AgentToolError, match="Straight ramp refused"):
        run_tool(context, "ramp", {"start": [200.0, 2500.0], "end": [200.0 + length_world, 2500.0], "width": RAMP_WIDTH_WORLD})


def test_edit_track_sets_the_texture() -> None:
    context: AgentContext = make_context()
    run_tool(context, "create_track", {"points": [[100.0, 100.0], [500.0, 300.0], [900.0, 200.0]]})
    run_tool(context, "edit_track", {"track": 0, "changes": [{"action": "set_track_texture", "texture": "W_River_07.tga"}]})
    assert context.document.tracks[0].texture == "W_River_07.tga"


def test_rock_shelves_add_steep_shelves_and_paint_their_faces() -> None:
    context: AgentContext = make_context("Tatooine")
    rock_slot: int = 0
    result: ToolResult = run_tool(context, "place_rock_shelves", {
        "polygon": SHELF_POLYGON_WORLD, "count": SHELF_COUNT, "texture_slot": rock_slot, "seed": SEED})
    assert result.data["shelves_placed"] == SHELF_COUNT
    assert result.data["shelves_per_100_hectares_after"] > result.data["shelves_per_100_hectares_before"]
    steep: np.ndarray = slope_rule.slope_plane(context.document.heights) >= reference.STEEP_SLOPE_MIN_DEGREES
    assert np.mean(context.document.layers[steep] == rock_slot) > MIN_ROCK_FACE_SHARE_RATIO
    repeat: AgentContext = make_context("Tatooine")
    run_tool(repeat, "place_rock_shelves", {
        "polygon": SHELF_POLYGON_WORLD, "count": SHELF_COUNT, "texture_slot": rock_slot, "seed": SEED})
    np.testing.assert_array_equal(repeat.document.heights, context.document.heights)
    assert context.document.undo()
    assert not np.any(context.document.heights)


def test_rock_shelves_default_to_the_planet_density() -> None:
    context: AgentContext = make_context("Tatooine")
    result: ToolResult = run_tool(context, "place_rock_shelves", {
        "polygon": SHELF_POLYGON_WORLD, "texture_slot": 0, "seed": SEED})
    assert result.data["target_shelves_per_100_hectares"] == tools_shelves.REFERENCE_SHELVES_PER_100_HECTARES["tatooine"]
    with pytest.raises(AgentToolError, match="not both"):
        run_tool(context, "place_rock_shelves", {"polygon": SHELF_POLYGON_WORLD, "texture_slot": 0, "count": 1,
                                                 "shelves_per_100_hectares": 1.0})


@pytest.mark.parametrize("request_arguments", [{"count": R29_ENDOR_SHELF_COUNT},
                                               {"shelves_per_100_hectares": R29_ENDOR_SHELVES_PER_100_HECTARES}])
def test_rock_shelves_refuse_a_density_far_past_the_reference(request_arguments: dict[str, float]) -> None:
    context: AgentContext = make_context("Endor")
    heights: np.ndarray = context.document.heights.copy()
    with pytest.raises(AgentToolError, match="planet reference is 2.3 and the limit is 4.6"):
        run_tool(context, "place_rock_shelves", {"polygon": SHELF_POLYGON_WORLD, "texture_slot": 0,
                                                 **request_arguments})
    np.testing.assert_array_equal(context.document.heights, heights)
    dagobah_limit: float = (tools_shelves.REFERENCE_SHELVES_PER_100_HECTARES["dagobah"]
                            * tools_shelves.SHELF_MAX_REFERENCE_RATIO)
    assert dagobah_limit > tools_shelves.SHELF_MAX_SHIPPED_PER_100_HECTARES
    with pytest.raises(AgentToolError, match="limit is 6.5"):
        run_tool(make_context("Dagobah"), "place_rock_shelves", {"polygon": SHELF_POLYGON_WORLD, "texture_slot": 0,
                                                                 "shelves_per_100_hectares": dagobah_limit})


def test_shelf_foot_dressing_stays_off_bridge_decks(monkeypatch: pytest.MonkeyPatch) -> None:
    """a shelf's foot rock form stood on bridge 3's deck and check_map refused the whole edit."""
    deck: bridge_decks.BridgeDeck = bridge_decks.BridgeDeck(
        object_id=3, midpoint=DECK_MIDPOINT_WORLD, direction=(1.0, 0.0), span_world=DECK_SPAN_WORLD,
        usable_span_world=DECK_SPAN_WORLD, width_world=DECK_WIDTH_WORLD, surface_world=DECK_SURFACE_WORLD)
    monkeypatch.setattr(bridge_decks, "find_recorded_decks", lambda document: [deck])
    monkeypatch.setattr(tools_shelves, "measure_model_reach_world", lambda context, name, cache: ROCK_REACH_WORLD)
    rock: TemplateChoice = TemplateChoice("PROP_GEONOSIS_ROCKFORM00", "test")
    on_deck: tuple[float, float] = DECK_MIDPOINT_WORLD
    reaching_over_edge: tuple[float, float] = (DECK_MIDPOINT_WORLD[0],
                                               DECK_MIDPOINT_WORLD[1] + DECK_WIDTH_WORLD / 2 + ROCK_REACH_WORLD / 2)
    clear_of_deck: tuple[float, float] = (DECK_MIDPOINT_WORLD[0],
                                          DECK_MIDPOINT_WORLD[1] + DECK_WIDTH_WORLD / 2 + ROCK_REACH_WORLD * 2)
    kept: list[tuple[TemplateChoice, tuple[float, float]]] = tools_shelves._drop_dressing_over_decks(
        make_context(), [(rock, on_deck), (rock, reaching_over_edge), (rock, clear_of_deck)])
    assert kept == [(rock, clear_of_deck)]


def test_new_path_names_stay_unique_after_forget_path() -> None:
    context: AgentContext = make_context()
    for offset_world in (0.0, PATH_SPACING_WORLD):
        points: list[list[float]] = [[x_world, y_world + offset_world] for x_world, y_world in CARVE_POINTS_WORLD]
        run_tool(context, "carve_path", {"recipe": "Path carve", "points": points})
    run_tool(context, "forget_path", {"name": "Path 1"})
    result: ToolResult = run_tool(context, "carve_path", {"recipe": "Path carve", "points": CARVE_POINTS_WORLD})
    assert result.data["path"] == "Path 3"
    curve: np.ndarray = np.asarray(CARVE_POINTS_WORLD)
    tools_layout.store_layout_paths(context.document, [curve, curve], context.document.sidecar.paths[0].recipe)
    names: list[str] = [path.name for path in context.document.sidecar.paths]
    assert names[-2:] == ["Path 4", "Path 5"]
    assert len(names) == len(set(names))


def test_playable_slope_is_measured_outside_carved_channels() -> None:
    """a requested canyon held 5 points of steep share the reference has no counterpart for."""
    context: AgentContext = make_context("Tatooine")
    carve_river(context)
    playable: np.ndarray = census._build_rim_playable_mask(context.document)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(context.document.heights)[playable]
    assert np.mean(slopes_degrees >= reference.STEEP_SLOPE_MIN_DEGREES) > MAX_OPEN_GROUND_STEEP_SHARE
    measured: dict[str, float] = census.measure_playable_slope(context.document)
    assert measured["playable_steep_share"] == MAX_OPEN_GROUND_STEEP_SHARE
    assert measured[census.CARVED_CHANNEL_SHARE_METRIC] >= float(
        census.rasterize_carved_channels(context.document)[playable].mean())
    assert census.CARVED_CHANNEL_SHARE_METRIC not in census.measure_playable_slope(make_context().document)


def learn_shelf_budgets(monkeypatch: pytest.MonkeyPatch, steep_share: float, fine_relief_world: float) -> None:
    """A synthetic planet reference with these playable steep share and fine relief RMS."""
    metrics: tools_relief.ReliefMetrics = tools_relief.ReliefMetrics(
        playable_mean_slope_degrees=1.0, playable_steep_share=steep_share, playable_flat_share=1.0,
        playable_rolling_share=0.0, fine_relief_rms_world_units=fine_relief_world, relief_blob_kurtosis=0.0,
        playable_standard_deviation_world_units=0.0, playable_cliff_share=0.0)
    learned: tools_relief.LearnedRelief = tools_relief.LearnedRelief(
        relief_profile.FAMILY_RELIEF_PROFILES["arid"], "SYNTHETIC.TED", "none", metrics, None, None,
        shelf_ground_fine_relief_rms_world=fine_relief_world)
    monkeypatch.setattr(tools_relief, "read_learned_relief", lambda *_arguments: learned)


def test_rock_shelves_stop_at_the_reference_steep_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """30 shelves over relief and a canyon left the steep share at 0.172 against the reference's 0.087."""
    # The fine relief budget is set out of reach (it was 0, which now reads as spent before the first shelf).
    learn_shelf_budgets(monkeypatch, SMALL_STEEP_BUDGET_SHARE, UNREACHED_FINE_RELIEF_WORLD)
    context: AgentContext = make_context("Tatooine")
    result: ToolResult = run_tool(context, "place_rock_shelves", {
        "polygon": SHELF_POLYGON_WORLD, "count": SHELF_COUNT, "texture_slot": 0, "seed": SEED})
    assert result.data["steep_budget_reached"]
    assert 0 < result.data["shelves_placed"] < SHELF_COUNT
    assert any(f"of {SHELF_COUNT} shelves, steep budget reached" in warning for warning in result.data["warnings"])
    assert census.measure_playable_slope(context.document)["playable_steep_share"] >= SMALL_STEEP_BUDGET_SHARE


def test_shelves_stop_at_reference_fine_relief(monkeypatch: pytest.MonkeyPatch) -> None:
    """relief alone matched Endor's fine relief (3.54 against 3.59) and its shelves added 1.1."""
    learn_shelf_budgets(monkeypatch, UNREACHED_STEEP_SHARE, SMALL_FINE_RELIEF_BUDGET_WORLD)
    context: AgentContext = make_context("Endor")
    result: ToolResult = run_tool(context, "place_rock_shelves", {
        "polygon": SHELF_POLYGON_WORLD, "count": SHELF_COUNT, "texture_slot": 0, "seed": SEED})
    assert result.data["fine_relief_budget_reached"] and not result.data["steep_budget_reached"]
    assert 0 < result.data["shelves_placed"] < SHELF_COUNT
    assert any(f"of {SHELF_COUNT} shelves, fine relief budget reached" in warning
               for warning in result.data["warnings"])
    assert tools_shelves.measure_session_fine_relief_rms_world(context.document) >= SMALL_FINE_RELIEF_BUDGET_WORLD

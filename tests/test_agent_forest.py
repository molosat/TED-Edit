"""close_forest_ground (layer 6, forest ground): on the purpose router's Endor and Yavin sessions, the woods beyond
the road shoulder close to vehicles with InfantryOnly up to the learned share, every forest_gate invariant holds
(no base is left with fewer approaches or a more open ring), the buildable spread stays under its gate, the purpose
gate's corridor agreement is passing or unjudged and one undo restores the plane. Shipped forest readings, markers
placed by type and the census need TEDEDIT_GAME_ROOT; the sessions themselves are headless (test_agent_route_router)."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pytest

from tededit import balance, headless, shaping
from tededit.agent.authoring import forest_ground, relief_generator, sites
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import (AgentContext, AgentToolError, base_backing, census, layer_profiles, playability, reference,
                           run_tool, tools_forest)
from tededit.agent.results import ToolResult
from tededit.agent.tools_terrain import BRIDGE_BEARING_OVERLAP_WORLD, open_planet_reference
from tededit.document import MapDocument
from tededit.agent.authoring.forest_ground import ForestProfile
from test_agent_bridge import ARGUMENTS, DECK_CENTRE_ROW, bridge_context, model_data  # noqa: F401 (fixtures)
from test_agent_route_router import ROUTER_ROWS, WEB_PLANETS, AppliedSession, apply_session
from test_agent_routes_layer import SEEDS, make_session
from test_agent_terrain_w7 import configured_game_root

SHIPPED_SIDE_WORLD = 6200.0
MARKERLESS_FIXTURE_PATCHES = "4x4"
MARKERLESS_HOME_WORLD: tuple[float, float] = (1260.0, 1260.0)
# Shipped forest ground (forest_ground.measure_forest_profile on the stock maps, 2026-11-14): forest share of
# playable, the share of it infantry cross, and the road shoulder p50 (trail edge to forest), as ranges round
# Endor 0.129 / 0.093 / 112. Shipped Yavin has no trail bands: its dirt web is ground-zone paint.
SHIPPED_FOREST_SHARE_RANGES: dict[str, tuple[float, float]] = {"Endor": (0.10, 0.16)}
SHIPPED_INFANTRY_SHARE_RANGES: dict[str, tuple[float, float]] = {"Endor": (0.06, 0.12)}
SHIPPED_SHOULDER_P50_RANGES_WORLD: dict[str, tuple[float, float]] = {"Endor": (95.0, 130.0)}
# The same profiles, rounded, in the router's synthetic census rows.
ROUTER_FOREST_PROFILES: dict[str, ForestProfile] = {
    "Endor": ForestProfile(0.129, 0.093, 33.3, 112.3, 211.8, 3.08, 1.945, 144.2, 0.924, True),
    "Yavin": ForestProfile(0.248, 0.17, 8.6, 98.8, 200.7, 3.44, 2.575, 162.5, 0.741, True)}
# A forest cell at least this far from any open ground stands well inside the woods.
DEEP_FOREST_WORLD = 100.0
# The reinforcement point stands this far from the Team_00 base, on its side of the map.
REINFORCEMENT_OFFSET_WORLD: tuple[float, float] = (700.0, 0.0)
SCULPT_RADIUS_WORLD = 200.0
# build pads placed in the woods round a base after forest closed; this many, this far apart.
LATE_PAD_COUNT = 6
LATE_PAD_SPACING_WORLD = 250.0
# A later call re-closes the learned share elsewhere: it ends within two steps of the reported share's rounding
# (3 digits) of the first call's.
HELD_SHARE_TOLERANCE_RATIO = 0.002
SCULPT_RISE_WORLD = 40.0


def add_forest_layers(rows: list[census.CensusRow]) -> list[census.CensusRow]:
    """ROUTER_ROWS with each planet's forest layer (none for the planets without one)."""
    forested: list[census.CensusRow] = []
    for row in rows:
        copy: census.CensusRow = json.loads(json.dumps(row))
        profile: ForestProfile = ROUTER_FOREST_PROFILES.get(copy["planet"], forest_ground.NO_FOREST_PROFILE)
        copy["layers"]["forest"] = asdict(profile)
        forested.append(copy)
    return forested


FOREST_ROWS: list[census.CensusRow] = add_forest_layers(ROUTER_ROWS)


@pytest.fixture
def forest_rows(monkeypatch: pytest.MonkeyPatch) -> list[census.CensusRow]:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: FOREST_ROWS)
    return FOREST_ROWS


@pytest.fixture(scope="module")
def shipped_game() -> headless.Game:
    return headless.load_game(configured_game_root())


@dataclass(frozen=True)
class ForestCall:
    """One close_forest_ground call on a router session, read before the call was undone."""
    data: dict[str, Any]
    vehicle_share_before: float
    vehicle_share_after: float
    infantry_share_before: float
    infantry_share_after: float
    buildable_spread_before: float | None
    buildable_spread_after: float | None
    is_restored_by_undo: bool


def measure_share(document: MapDocument, mobility: str) -> float:
    playable: np.ndarray = reference.build_playable_mask(document)
    return float(np.count_nonzero(balance.crossable(np.asarray(document.passability), mobility) & playable)
                 / np.count_nonzero(playable))


# Each (planet, seed) call is made once per test process and undone, so the shared router session stays as built.
_FOREST_CALLS: dict[tuple[str, int], ForestCall] = {}


def close_and_undo(planet: str, seed: int) -> ForestCall:
    key: tuple[str, int] = (planet, seed)
    if key in _FOREST_CALLS:
        return _FOREST_CALLS[key]
    session: AppliedSession = apply_session(planet, seed)
    document: MapDocument = session.context.document
    before: np.ndarray = np.asarray(document.passability).copy()
    shares_before: tuple[float, float] = (measure_share(document, "ground-vehicle"),
                                          measure_share(document, "ground-infantry"))
    spread_before: float | None = playability.measure_playability(
        document, session.context.provider).buildable_area_spread_ratio
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: FOREST_ROWS)
        result: ToolResult = run_tool(session.context, "close_forest_ground", {"seed": seed})
    shares_after: tuple[float, float] = (measure_share(document, "ground-vehicle"),
                                         measure_share(document, "ground-infantry"))
    spread_after: float | None = playability.measure_playability(
        document, session.context.provider).buildable_area_spread_ratio
    assert document.undo()
    _FOREST_CALLS[key] = ForestCall(result.data, shares_before[0], shares_after[0], shares_before[1], shares_after[1],
                                    spread_before, spread_after,
                                    np.array_equal(np.asarray(document.passability), before))
    return _FOREST_CALLS[key]


@pytest.mark.parametrize("planet", SHIPPED_FOREST_SHARE_RANGES)
def test_shipped_forest_ground_reads_as_measured(shipped_game: headless.Game, planet: str) -> None:
    """Stage 0: the shipped band maps' forest share, infantry share and road shoulder."""
    found: tuple[str, MapDocument] | None = open_planet_reference(
        shipped_game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None, planet
    stock: headless.Game = reference.stock_context(shipped_game)
    profile: ForestProfile | None = census.measure_forest_layer(found[1], headless.provider_for(found[1], stock))
    assert profile is not None and profile.has_trail_bands, profile
    low, high = SHIPPED_FOREST_SHARE_RANGES[planet]
    assert low <= profile.forest_share <= high, profile
    low, high = SHIPPED_INFANTRY_SHARE_RANGES[planet]
    assert low <= profile.infantry_share_of_forest <= high, profile
    low, high = SHIPPED_SHOULDER_P50_RANGES_WORLD[planet]
    assert low <= profile.shoulder_p50_world <= high, profile


@pytest.mark.parametrize("planet", WEB_PLANETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_forest_closes_vehicles_only_and_keeps_every_invariant(planet: str, seed: int) -> None:
    call: ForestCall = close_and_undo(planet, seed)
    print(planet, seed, json.dumps(call.data["forest_gate"]))
    assert call.data["mode"] == forest_ground.FOREST_MODE_BAND
    for name, entry in call.data["forest_gate"].items():
        if entry["check"] == "invariant":
            assert entry["is_passing"] is True, (name, entry)
    assert call.data["forest_gate"]["corridor_agreement"]["is_passing"] in (True, None), call.data["forest_gate"]
    assert call.data["forest_gate"]["forest_share"]["is_passing"] is True, call.data["forest_gate"]
    # Forest never leaves a base worse; the learned range and ring cap belong to relief and base backing.
    before_by_team: dict[int, dict[str, Any]] = {base["team"]: base for base in call.data["base_approaches_before"]}
    for base in call.data["base_approaches_after"]:
        before: dict[str, Any] = before_by_team[base["team"]]
        assert base["count"] >= before["count"] and base["open_share"] <= before["open_share"], (base, before)
        learned_entry: dict[str, Any] = call.data["forest_gate"][f"base_approach_learned_team_{base['team']:02d}"]
        assert learned_entry["is_passing"] is None, learned_entry
    assert call.buildable_spread_after is not None
    assert call.buildable_spread_after <= playability.MAX_BUILDABLE_AREA_SPREAD_RATIO, call.buildable_spread_after
    assert call.infantry_share_after == call.infantry_share_before
    assert call.vehicle_share_after < call.vehicle_share_before
    assert call.is_restored_by_undo


def place_marker_with_types(session: AppliedSession, game: headless.Game, kind: str,
                            position: tuple[float, float], player: int = 0) -> AgentContext:
    """The session's map seen with the game's marker types, and a marker of kind placed on it."""
    document: MapDocument = session.context.document
    headless.attach_game(document, game)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, game))
    run_tool(context, "place_marker", {"kind": kind, "position": list(position), "player": player})
    return context


def find_deep_forest_world(document: MapDocument) -> tuple[float, float]:
    """A forest cell far from open ground, in world units."""
    forest: np.ndarray = (np.asarray(document.passability) == forest_ground.INFANTRY_ONLY_CODE)
    depth_world: np.ndarray = forest_ground.measure_distance_world(~forest)
    row, col = np.argwhere(depth_world >= DEEP_FOREST_WORLD)[0]
    return float(col * shaping.CELL), float(row * shaping.CELL)


def test_a_pad_placed_in_the_forest_is_reached_and_the_share_re_closes_elsewhere(
        shipped_game: headless.Game, forest_rows: list[census.CensusRow]) -> None:
    session: AppliedSession = apply_session("Endor", SEEDS[0])
    document: MapDocument = session.context.document
    first: ToolResult = run_tool(session.context, "close_forest_ground", {"seed": SEEDS[0]})
    context: AgentContext = place_marker_with_types(session, shipped_game, "pad", find_deep_forest_world(document))
    again: ToolResult = run_tool(context, "close_forest_ground", {"seed": SEEDS[0]})
    for _ in range(3):
        assert document.undo()
    assert again.data["later_call"] and again.data["reopened_cells"] > 0 and again.data["reclosed_cells"] > 0
    assert again.data["forest_gate"]["markers_reachable"]["is_passing"] is True, again.data["forest_gate"]
    assert again.data["forest_share"] >= first.data["forest_share"] - HELD_SHARE_TOLERANCE_RATIO, (
        first.data["forest_share"], again.data["forest_share"])


def find_deep_forest_near_world(document: MapDocument, centre_world: tuple[float, float]) -> list[tuple[float, float]]:
    """LATE_PAD_COUNT deep forest points nearest centre_world, LATE_PAD_SPACING_WORLD apart."""
    forest: np.ndarray = (np.asarray(document.passability) == forest_ground.INFANTRY_ONLY_CODE)
    deep_cells: np.ndarray = np.argwhere(forest_ground.measure_distance_world(~forest) >= DEEP_FOREST_WORLD)
    points_world: np.ndarray = deep_cells[:, ::-1].astype(float) * shaping.CELL
    chosen: list[tuple[float, float]] = []
    for point in points_world[np.argsort(np.hypot(*(points_world - centre_world).T))]:
        if all(np.hypot(*(point - other)) >= LATE_PAD_SPACING_WORLD for other in chosen):
            chosen.append((float(point[0]), float(point[1])))
        if len(chosen) == LATE_PAD_COUNT:
            break
    return chosen


def test_pads_placed_round_a_base_after_forest_keep_its_share_and_approaches(
        shipped_game: headless.Game, forest_rows: list[census.CensusRow]) -> None:
    """a second call after build pads went into the woods round the bases only reopened (308 ->
    236 ha, Team_01 3 -> 2 approaches). It now plans again with the old woods first and re-closes elsewhere."""
    session: AppliedSession = apply_session("Endor", SEEDS[1])
    document: MapDocument = session.context.document
    history_before: tuple[str, ...] = document.history.labels
    layers_before: np.ndarray = document.layers.copy()
    passability_before: np.ndarray = np.asarray(document.passability).copy()
    trail_slots_before: dict[int, str] = reference.find_trail_slots(document)
    try:
        first: ToolResult = run_tool(session.context, "close_forest_ground", {"seed": SEEDS[1]})
        home: tuple[float, float] = next(marker.position_world for marker in base_backing.read_team_markers(
            document, session.context.provider) if marker.team == 0)
        context: AgentContext = session.context
        for position in find_deep_forest_near_world(document, home):
            context = place_marker_with_types(session, shipped_game, "pad", position)
        again: ToolResult = run_tool(context, "close_forest_ground", {"seed": SEEDS[1]})
    finally:
        # The woods may fit fewer pads than requested; a fixed undo count can erase the shared session's routes.
        while len(document.history.labels) > len(history_before):
            assert document.undo()
    assert document.history.labels == history_before
    np.testing.assert_array_equal(document.layers, layers_before)
    np.testing.assert_array_equal(np.asarray(document.passability), passability_before)
    assert reference.find_trail_slots(document) == trail_slots_before
    assert again.data["reopened_cells"] > 0
    assert again.data["forest_share"] >= first.data["forest_share"] - HELD_SHARE_TOLERANCE_RATIO, (
        first.data["forest_share"], again.data["forest_share"])
    counts_before: dict[int, int] = {base["team"]: base["count"] for base in again.data["base_approaches_before"]}
    for base in again.data["base_approaches_after"]:
        assert base["count"] >= counts_before[base["team"]], again.data["base_approaches_after"]
    assert again.data["forest_gate"]["markers_reachable"]["is_passing"] is True, again.data["forest_gate"]


def test_a_later_call_that_would_merge_a_base_s_approaches_is_refused(
        forest_rows: list[census.CensusRow], monkeypatch: pytest.MonkeyPatch) -> None:
    """Where kept-open places on a base's approach ring merge its openings, no re-closing elsewhere restores them
   ; the later call refuses and names the remedy."""
    session: AppliedSession = apply_session("Endor", SEEDS[2])
    document: MapDocument = session.context.document
    run_tool(session.context, "close_forest_ground", {"seed": SEEDS[2]})
    passability_before: np.ndarray = np.asarray(document.passability).copy()
    measured: list[playability.BaseApproach] = tools_forest.list_base_approaches(session.context)
    none_left: list[playability.BaseApproach] = [
        playability.BaseApproach(base.team, 0, base.approach_ring_open_share) for base in measured]
    # Each call measures twice: before (as measured) and after (no approach left, farther from any learned range).
    readings: list[list[playability.BaseApproach]] = [measured, none_left]
    monkeypatch.setattr(tools_forest, "list_base_approaches", lambda _context, *_: readings.pop(0) if readings
                        else measured)
    try:
        with pytest.raises(AgentToolError, match="close_forest_ground refused, nothing changed"):
            run_tool(session.context, "close_forest_ground", {"seed": SEEDS[2]})
        assert np.array_equal(np.asarray(document.passability), passability_before)
    finally:
        assert document.undo()


def test_a_reference_without_forest_closes_nothing(forest_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_session("Tatooine", SEEDS[0])
    before: np.ndarray = np.asarray(context.document.passability).copy()
    result: ToolResult = run_tool(context, "close_forest_ground", {"seed": SEEDS[0]})
    assert result.data["mode"] == forest_ground.FOREST_MODE_NONE and result.data["changed"] is False
    assert np.array_equal(np.asarray(context.document.passability), before)


@pytest.fixture
def markerless_forest_context(monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    yavin: census.CensusRow = next(row for row in FOREST_ROWS if row["planet"] == "Yavin")
    grove: ForestProfile = replace(ROUTER_FOREST_PROFILES["Yavin"], has_trail_bands=False)
    row: census.CensusRow = {**yavin, "layers": {**yavin["layers"], "forest": asdict(grove)}}
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: [row])
    document: MapDocument = MapDocument.new("land", patches=MARKERLESS_FIXTURE_PATCHES)
    document.set_field("map.planet_name", None, "Yavin")
    return AgentContext(document, None, headless.provider_for(document, None))


def test_close_forest_ground_takes_home_argument_without_team_marker(markerless_forest_context: AgentContext) -> None:
    result: ToolResult = run_tool(markerless_forest_context, "close_forest_ground", {
        "seed": SEEDS[0], "home": list(MARKERLESS_HOME_WORLD)})

    assert result.data.get("forest_hectares", 0) > 0, result.summary


def test_close_forest_ground_still_refuses_without_home_or_marker(markerless_forest_context: AgentContext) -> None:
    document: MapDocument = markerless_forest_context.document
    passability_before: np.ndarray = document.passability.copy()
    result: ToolResult = run_tool(markerless_forest_context, "close_forest_ground", {"seed": SEEDS[0]})

    assert result.summary == "No forest ground closed: no Team_00 base marker: place the Team markers (layer 1) first"
    assert result.data["changed"] is False
    np.testing.assert_array_equal(document.passability, passability_before)


def test_a_reinforcement_ring_stays_free(shipped_game: headless.Game, forest_rows: list[census.CensusRow]) -> None:
    session: AppliedSession = apply_session("Yavin", SEEDS[1])
    document: MapDocument = session.context.document
    home: tuple[float, float] = next(marker.position_world for marker in base_backing.read_team_markers(
        document, session.context.provider) if marker.team == 0)
    position: tuple[float, float] = (home[0] + REINFORCEMENT_OFFSET_WORLD[0], home[1] + REINFORCEMENT_OFFSET_WORLD[1])
    context: AgentContext = place_marker_with_types(session, shipped_game, "reinforcement", position)
    rings_before: list[float] = [ring.free_share_ratio for ring in sites.measure_team_drop_rings(document,
                                                                                               context.provider)]
    run_tool(context, "close_forest_ground", {"seed": SEEDS[1]})
    rings_after: list[float] = [ring.free_share_ratio for ring in sites.measure_team_drop_rings(document,
                                                                                              context.provider)]
    for _ in range(2):
        assert document.undo()
    assert rings_before and rings_after == rings_before


def test_a_height_write_keeps_forest_ground(forest_rows: list[census.CensusRow]) -> None:
    session: AppliedSession = apply_session("Endor", SEEDS[2])
    document: MapDocument = session.context.document
    run_tool(session.context, "close_forest_ground", {"seed": SEEDS[2]})
    forest_before: np.ndarray = np.asarray(document.passability) == forest_ground.INFANTRY_ONLY_CODE
    centre: tuple[float, float] = find_deep_forest_world(document)
    run_tool(session.context, "sculpt", {"op": "raise", "centre": list(centre), "radius": SCULPT_RADIUS_WORLD,
                                         "strength": SCULPT_RISE_WORLD})
    forest_after: np.ndarray = np.asarray(document.passability) == forest_ground.INFANTRY_ONLY_CODE
    for _ in range(2):
        assert document.undo()
    assert np.array_equal(forest_after, forest_before)


# A flat open grid round one base at its centre: woods back it over WEDGE_BACK_HALF_ANGLE_DEGREES either side of
# WEDGE_BACK_BEARING_DEGREES, and three straight roads leave it at WEDGE_EXIT_BEARINGS_DEGREES across its front.
WEDGE_GRID_SIDE_CELLS = 141
WEDGE_BACK_BEARING_DEGREES = 270.0
WEDGE_BACK_HALF_ANGLE_DEGREES = 60.0
WEDGE_EXIT_BEARINGS_DEGREES: tuple[float, ...] = (0.0, 90.0, 180.0)
WEDGE_ROAD_HALF_WIDTH_WORLD = 30.0
# Shipped Endor's p10 shoulder (ROUTER_FOREST_PROFILES) and widest woods, as close_forest_ground reads them.
WEDGE_ROAD_SHOULDER_WORLD = 33.3
WEDGE_OUTER_REACH_WORLD = 144.2
# The reference's fewest approaches per base (shipped Endor reads 3 at both bases).
WEDGE_TARGET_COUNT = 3
WEDGE_RADII_WORLD: tuple[float, float] = (relief_generator.BASE_YARD_RADIUS_WORLD,
                                          playability.BASE_APPROACH_RADIUS_WORLD + WEDGE_OUTER_REACH_WORLD)
WEDGE_RULE = tools_forest.WedgeRule(tools_forest.ENDOR_SEPARATORS, WEDGE_TARGET_COUNT, WEDGE_RADII_WORLD)


def build_wedge_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, base_backing.TeamMarker]:
    """(crossable, back woods, roads, the base) of the flat grid."""
    shape: tuple[int, int] = (WEDGE_GRID_SIDE_CELLS, WEDGE_GRID_SIDE_CELLS)
    centre_world: float = (WEDGE_GRID_SIDE_CELLS - 1) / 2 * shaping.CELL
    marker: base_backing.TeamMarker = base_backing.TeamMarker(0, (centre_world, centre_world))
    back_woods: np.ndarray = forest_ground.build_ring_sector(
        shape, marker.position_world, math.radians(WEDGE_BACK_BEARING_DEGREES),
        math.radians(WEDGE_BACK_HALF_ANGLE_DEGREES), WEDGE_RADII_WORLD)
    rows_world, cols_world = np.indices(shape) * shaping.CELL
    offsets_world: np.ndarray = np.stack((cols_world - centre_world, rows_world - centre_world))
    roads: np.ndarray = np.zeros(shape, dtype=bool)
    for bearing_degrees in WEDGE_EXIT_BEARINGS_DEGREES:
        direction: np.ndarray = np.array([math.cos(math.radians(bearing_degrees)),
                                          math.sin(math.radians(bearing_degrees))])
        along_world: np.ndarray = np.tensordot(direction, offsets_world, axes=1)
        across_world: np.ndarray = np.abs(direction[0] * offsets_world[1] - direction[1] * offsets_world[0])
        roads |= (along_world >= 0) & (across_world <= WEDGE_ROAD_HALF_WIDTH_WORLD)
    return np.ones(shape, dtype=bool), back_woods, roads, marker


def test_wedges_between_three_exit_roads_give_the_base_three_approaches() -> None:
    """Gap 2: forest that only backed the bases left each front one opening 2,346 wide; shipped Endor's three
    approaches per base are parted by woods arcs. Wedges between the three roads restore three, every opening at
    least the learned narrowest, and no wedge cell on a road or its p10 shoulder."""
    crossable, back_woods, roads, marker = build_wedge_fixture()
    road_reach: np.ndarray = forest_ground.measure_distance_world(roads) <= WEDGE_ROAD_SHOULDER_WORLD
    before: playability.BaseApproach = playability.measure_base_approach(crossable & ~back_woods, marker.team,
                                                                         marker.position_world)
    forest: np.ndarray = tools_forest.separate_base_approaches(crossable, back_woods, ~road_reach & ~back_woods,
                                                               marker, WEDGE_EXIT_BEARINGS_DEGREES, WEDGE_RULE)
    after: playability.BaseApproach = playability.measure_base_approach(crossable & ~forest, marker.team,
                                                                        marker.position_world)
    assert before.approach_count == 1
    assert after.approach_count == WEDGE_TARGET_COUNT
    assert after.approach_ring_open_share <= playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO
    assert not (forest & ~back_woods & road_reach).any()
    ring: np.ndarray = playability.sample_base_approach_ring(crossable & ~forest, marker.position_world)
    sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / ring.size
    for _, length in playability.list_ring_runs(ring):
        assert length * sample_world >= tools_forest.ENDOR_MIN_OPENING_WIDTH_WORLD - sample_world, length


def test_an_opening_with_one_road_is_not_split() -> None:
    """Every opening keeps a road: a run that holds a single exit gets no wedge."""
    crossable, back_woods, roads, marker = build_wedge_fixture()
    forest: np.ndarray = tools_forest.separate_base_approaches(crossable, back_woods, ~roads & ~back_woods, marker,
                                                               WEDGE_EXIT_BEARINGS_DEGREES[:1], WEDGE_RULE)
    assert np.array_equal(forest, back_woods)


def test_a_base_already_at_the_reference_count_gets_no_wedge() -> None:
    """Relief seats the reference's separators first; woods only make up a shortfall, never split a base past the
    reference's count."""
    crossable, back_woods, roads, marker = build_wedge_fixture()
    road_reach: np.ndarray = forest_ground.measure_distance_world(roads) <= WEDGE_ROAD_SHOULDER_WORLD
    wedge_ground: np.ndarray = ~road_reach & ~back_woods
    separated: np.ndarray = tools_forest.separate_base_approaches(crossable, back_woods, wedge_ground, marker,
                                                                  WEDGE_EXIT_BEARINGS_DEGREES, WEDGE_RULE)
    assert playability.measure_base_approach(crossable & ~separated, marker.team,
                                             marker.position_world).approach_count == WEDGE_TARGET_COUNT
    again: np.ndarray = tools_forest.separate_base_approaches(crossable, separated, wedge_ground, marker,
                                                              WEDGE_EXIT_BEARINGS_DEGREES, WEDGE_RULE)
    assert np.array_equal(again, separated)


def test_wedges_stop_at_the_reference_s_fewest_approaches() -> None:
    crossable, back_woods, roads, marker = build_wedge_fixture()
    road_reach: np.ndarray = forest_ground.measure_distance_world(roads) <= WEDGE_ROAD_SHOULDER_WORLD
    fewer_rule: tools_forest.WedgeRule = replace(WEDGE_RULE, target_count=WEDGE_TARGET_COUNT - 1)
    separated: np.ndarray = tools_forest.separate_base_approaches(crossable, back_woods, ~road_reach & ~back_woods,
                                                                  marker, WEDGE_EXIT_BEARINGS_DEGREES, fewer_rule)
    assert playability.measure_base_approach(crossable & ~separated, marker.team,
                                             marker.position_world).approach_count == fewer_rule.target_count


# Three approaches 600 wide and a sliver 100 wide on the flat grid's ring (Endor's slivers are under 481 / 2).
SLIVER_RING_OPENINGS: tuple[tuple[float, float], ...] = ((30.0, 600.0), (90.0, 100.0), (150.0, 600.0),
                                                         (270.0, 600.0))
SLIVER_BEARING_DEGREES = 90.0
SLIVER_WIDTH_WORLD = 100.0
SLIVER_BELT_RADII_WORLD: tuple[float, float] = (500.0, 800.0)
ENDOR_SLIVER_MAX_WIDTH_WORLD = tools_forest.ENDOR_MIN_OPENING_WIDTH_WORLD / 2
# A road out through the 30-degree approach, beyond the ring, so reopening has a web to open lanes to.
OUTER_ROAD_BEARING_DEGREES = 30.0
OUTER_ROAD_RADII_WORLD: tuple[float, float] = (900.0, 1300.0)


def build_sliver_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, base_backing.TeamMarker]:
    """(crossable, woods over the sliver, the outer road, the base) of the flat grid with SLIVER_RING_OPENINGS."""
    shape: tuple[int, int] = (WEDGE_GRID_SIDE_CELLS, WEDGE_GRID_SIDE_CELLS)
    centre_world: float = (WEDGE_GRID_SIDE_CELLS - 1) / 2 * shaping.CELL
    marker: base_backing.TeamMarker = base_backing.TeamMarker(0, (centre_world, centre_world))
    full_turn_radians: float = math.tau
    belt: np.ndarray = forest_ground.build_ring_sector(shape, marker.position_world, 0.0, full_turn_radians,
                                                       SLIVER_BELT_RADII_WORLD)
    for bearing_degrees, width_world in SLIVER_RING_OPENINGS:
        belt &= ~forest_ground.build_ring_sector(
            shape, marker.position_world, math.radians(bearing_degrees),
            width_world / 2 / playability.BASE_APPROACH_RADIUS_WORLD, SLIVER_BELT_RADII_WORLD)
    sliver_woods: np.ndarray = forest_ground.build_ring_sector(
        shape, marker.position_world, math.radians(SLIVER_BEARING_DEGREES),
        SLIVER_WIDTH_WORLD / playability.BASE_APPROACH_RADIUS_WORLD, WEDGE_RADII_WORLD)
    outer_road: np.ndarray = forest_ground.build_ring_sector(
        shape, marker.position_world, math.radians(OUTER_ROAD_BEARING_DEGREES),
        WEDGE_ROAD_HALF_WIDTH_WORLD / OUTER_ROAD_RADII_WORLD[0], OUTER_ROAD_RADII_WORLD)
    return ~belt, sliver_woods, outer_road, marker


def test_forest_does_not_keep_sliver_for_count() -> None:
    """close_forest_ground's invariant (count at least the count before) kept two 60-80 wide openings
    open beside the real ones. Slivers are not counted, so the woods may close one, and reopening never opens one
    whatever count it is asked for."""
    crossable, sliver_woods, outer_road, marker = build_sliver_fixture()
    before: playability.BaseApproach = playability.measure_base_approach(crossable, marker.team,
                                                                         marker.position_world,
                                                                         ENDOR_SLIVER_MAX_WIDTH_WORLD)
    after: playability.BaseApproach = playability.measure_base_approach(crossable & ~sliver_woods, marker.team,
                                                                        marker.position_world,
                                                                        ENDOR_SLIVER_MAX_WIDTH_WORLD)
    assert len(before.sliver_widths_world) == 1
    assert before.approach_count == after.approach_count == 3
    reopened, names = tools_forest.reopen_base_approaches(crossable, sliver_woods, marker, len(SLIVER_RING_OPENINGS),
                                                          outer_road, ENDOR_SLIVER_MAX_WIDTH_WORLD)
    assert names == []
    assert np.array_equal(reopened, sliver_woods)


@pytest.mark.parametrize(("count_before", "count_after", "is_kept"), [
    (3, 3, True), (4, 3, True), (5, 4, True), (2, 3, True), (3, 2, False), (3, 4, False)])
def test_approach_count_kept_inside_or_toward_the_learned_range(count_before: int, count_after: int,
                                                               is_kept: bool) -> None:
    assert tools_forest.is_approach_count_kept(count_before, count_after, (3, 3)) is is_kept


# the woods closed its east strip 250 past the deck end while the forest held only 212 (the
# learned shoulder) round the deck. A long ramp here ends farther from the deck than this hold.
LONG_RAMP_WORLD = 240.0
DECK_HOLD_WORLD = 40.0
# The ramp's smoothstep leaves the vertices nearest its foot at their own height, so grading starts this far in.
RAMP_FOOT_UNGRADED_VERTICES = 2


def test_forest_keeps_ramp_feet_open(bridge_context: AgentContext) -> None:
    result: ToolResult = run_tool(bridge_context, "place_bridge", {**ARGUMENTS, "approach_length": LONG_RAMP_WORLD})
    midpoint_x_world: float = (ARGUMENTS["start"][0] + ARGUMENTS["end"][0]) / 2
    west_foot_x_world: float = (midpoint_x_world - result.data["deck_span"] / 2 - BRIDGE_BEARING_OVERLAP_WORLD
                                - result.data["approach_lengths"][0])
    held: np.ndarray = tools_forest.find_bridge_ground(bridge_context.document, DECK_HOLD_WORLD)
    inside_foot_column: int = round(west_foot_x_world / shaping.CELL) + RAMP_FOOT_UNGRADED_VERTICES
    assert held[DECK_CENTRE_ROW, inside_foot_column]

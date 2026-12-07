"""Crossings fit the planet: place_bridge's bridge-or-natural choice, the land bridge over a dry
channel, the ford across a wet one, and the natural-crossing record round trip, over test_agent_bridge's synthetic
channel."""

from typing import Any

import numpy as np
import pytest
from test_agent_bridge import (ARGUMENTS, BANK_HEIGHT_WORLD, CHANNEL_COLUMNS, DECK_EAST_END_POLYGON_WORLD,
                               DECK_FOOTPRINT_COLUMNS, DECK_FOOTPRINT_ROWS, FAR_FROM_DECK_ROW, OFFSET_FALLOFF_WORLD,
                               RAISE_WORLD, SIDE_VERTICES, WATER_CODE, bridge_context, model_data)
from test_agent_bridge import DECK_CENTRE_ROW, HALF_RATIO
from tededit.agent.tools_terrain import BRIDGE_BEARING_OVERLAP_WORLD

from tededit import shaping, slope_map, slope_rule
from tededit.agent.authoring import water_profile
from tededit.agent import AgentContext, AgentToolError, ToolResult, bridge_decks, census, planet_crossings, reference
from tededit.agent import run_tool
from tededit.document import MapDocument

# Re-exported fixtures from test_agent_bridge, named so pytest finds them here.
__all__ = ["bridge_context", "model_data"]

PLANET = "Tatooine"
OWN_BRIDGE = "PROP_TATOOINE_BRIDGE"
FOREIGN_BRIDGE = "PROP_DATHOMIR_BRIDGE"
NARROW_SPAN_WORLD = 200.0
WIDE_SPAN_WORLD = 300.0
# Slots of the fixture's retail-like palette standing in for the reference's ground and rock carriers.
GROUND_CARRIER_SLOT = 3
ROCK_CARRIER_SLOT = 4
# A water table over the channel floor (-50) and under the banks (100): the crossing's midpoint is wet.
WATER_TABLE_WORLD = 95.0
# A water table 40 under the banks (100) and 20 under the ground past them (80): a deep ford whose ramps climb out
# of the channel to both.
DEEP_WATER_TABLE_WORLD = 60.0
# The fixture's deck runs along x, centred on x 600.
CROSSING_MIDDLE_X_WORLD = 600.0
# Columns x 360..380 on the west abutment pad, past the causeway's end at x 400.
PAD_MARGIN_COLUMNS: slice = slice(18, 20)


def make_evidence(document: MapDocument, bridge_types: frozenset[str]) -> planet_crossings.PlanetCrossingEvidence:
    names: tuple[str, ...] = tuple(document.layer_names)
    return planet_crossings.PlanetCrossingEvidence(PLANET, bridge_types, names[GROUND_CARRIER_SLOT],
                                                   names[ROCK_CARRIER_SLOT])


@pytest.fixture
def tatooine_context(bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    """The bridge fixture on a planet whose own maps place no bridge."""
    evidence: planet_crossings.PlanetCrossingEvidence = make_evidence(bridge_context.document, frozenset())
    monkeypatch.setattr(planet_crossings, "read_planet_crossing_evidence", lambda _context: evidence)
    return bridge_context


def test_list_planet_bridge_types_reads_the_planets_own_maps() -> None:
    rows: list[dict[str, Any]] = [
        {"kind": "land", "planet": " Dathomir", "layout_points": [{"family": "structure", "type": "prop_dathomir_bridge"}]},
        {"kind": "land", "planet": "Tatooine", "layout_points": [{"family": "structure", "type": "e_ground_barracks"}]},
        {"kind": "space", "planet": "Endor", "layout_points": [{"family": "structure", "type": "prop_endor_bridge"}]}]
    assert planet_crossings.list_planet_bridge_types(rows, "DATHOMIR") == {FOREIGN_BRIDGE}
    assert planet_crossings.list_planet_bridge_types(rows, "Tatooine") == frozenset()
    assert planet_crossings.list_planet_bridge_types(rows, "Endor") is None


@pytest.mark.parametrize("requested,planet_types,expected", [
    (FOREIGN_BRIDGE, frozenset(), planet_crossings.CrossingChoice(None, FOREIGN_BRIDGE)),
    (OWN_BRIDGE, frozenset({OWN_BRIDGE}), planet_crossings.CrossingChoice(OWN_BRIDGE, None)),
    (None, frozenset({OWN_BRIDGE}), planet_crossings.CrossingChoice(OWN_BRIDGE, None)),
    (None, frozenset(), planet_crossings.CrossingChoice(None, None)),
    (FOREIGN_BRIDGE, None, planet_crossings.CrossingChoice(FOREIGN_BRIDGE, None)),
    (None, None, planet_crossings.CrossingChoice(None, None))])
def test_a_crossing_uses_only_the_planets_own_bridge_types(
        requested: str | None, planet_types: frozenset[str] | None, expected: planet_crossings.CrossingChoice) -> None:
    spans_world: dict[str, float] = {FOREIGN_BRIDGE: WIDE_SPAN_WORLD, OWN_BRIDGE: NARROW_SPAN_WORLD}
    assert planet_crossings.choose_crossing(requested, planet_types, spans_world) == expected


def test_off_planet_type_builds_a_land_bridge_over_a_dry_channel(tatooine_context: AgentContext) -> None:
    document: MapDocument = tatooine_context.document
    result: ToolResult = run_tool(tatooine_context, "place_bridge", ARGUMENTS)
    assert result.data["crossing"] == bridge_decks.LAND_BRIDGE_CROSSING
    assert result.data["bridge_id"] is None
    assert not document.objects
    assert PLANET in result.warning and "own bridge types" in result.warning
    np.testing.assert_array_equal(document.heights[DECK_FOOTPRINT_ROWS, DECK_FOOTPRINT_COLUMNS], BANK_HEIGHT_WORLD)
    np.testing.assert_array_equal(document.passability[DECK_FOOTPRINT_ROWS, DECK_FOOTPRINT_COLUMNS], slope_rule.CLEAR)
    np.testing.assert_array_equal(document.layers[DECK_FOOTPRINT_ROWS, DECK_FOOTPRINT_COLUMNS], GROUND_CARRIER_SLOT)
    flank_row: int = DECK_FOOTPRINT_ROWS.stop
    assert np.all(document.layers[flank_row, CHANNEL_COLUMNS] == ROCK_CARRIER_SLOT)


def test_ford_raises_the_bed_to_a_shallow_passable_strip(tatooine_context: AgentContext,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = tatooine_context.document
    document._apply_plane("passability", slice(0, SIDE_VERTICES), CHANNEL_COLUMNS,
                          np.full((SIDE_VERTICES, CHANNEL_COLUMNS.stop - CHANNEL_COLUMNS.start), WATER_CODE,
                                  dtype=document.passability.dtype), label="River rule")
    # A wet River codes its margins under the table Water, here past the causeway on the west abutment pad.
    document._apply_plane("passability", slice(0, SIDE_VERTICES), PAD_MARGIN_COLUMNS,
                          np.full((SIDE_VERTICES, PAD_MARGIN_COLUMNS.stop - PAD_MARGIN_COLUMNS.start), WATER_CODE,
                                  dtype=document.passability.dtype), label="River margin rule")
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: WATER_TABLE_WORLD)
    result: ToolResult = run_tool(tatooine_context, "place_bridge", {key: value for key, value in ARGUMENTS.items()
                                                                     if key != "type"})
    assert result.data["crossing"] == bridge_decks.FORD_CROSSING
    assert not result.warning
    ford_bed_world: np.ndarray = document.heights[DECK_FOOTPRINT_ROWS, CHANNEL_COLUMNS] * document.height_scale
    assert np.all(ford_bed_world < WATER_TABLE_WORLD)
    assert np.all(ford_bed_world >= WATER_TABLE_WORLD - water_profile.POND_SHALLOW_DEPTH_WORLD)
    # The footprint's edge rows are its causeway's falloff start; the strip inside them is filled Clear.
    strip_rows: slice = slice(DECK_FOOTPRINT_ROWS.start + 1, DECK_FOOTPRINT_ROWS.stop - 1)
    np.testing.assert_array_equal(document.passability[strip_rows, CHANNEL_COLUMNS], slope_rule.CLEAR)
    np.testing.assert_array_equal(document.passability[FAR_FROM_DECK_ROW, CHANNEL_COLUMNS], WATER_CODE)
    assert not np.any(document.passability[strip_rows, PAD_MARGIN_COLUMNS] == WATER_CODE)
    np.testing.assert_array_equal(document.passability[FAR_FROM_DECK_ROW, PAD_MARGIN_COLUMNS], WATER_CODE)


def test_natural_crossing_record_round_trip(tatooine_context: AgentContext) -> None:
    """The record keeps the crossing in the census route web and the blockers guard, and removing it puts back the
    ground it graded and painted."""
    document: MapDocument = tatooine_context.document
    heights_before: np.ndarray = document.heights.copy()
    layers_before: np.ndarray = document.layers.copy()
    crossing_id: int = run_tool(tatooine_context, "place_bridge", ARGUMENTS).data["crossing_id"]
    crossings: list[bridge_decks.RecordedCrossing] = bridge_decks.find_recorded_crossings(document)
    assert [(crossing.deck.object_id, crossing.kind) for crossing in crossings] == [
        (crossing_id, bridge_decks.LAND_BRIDGE_CROSSING)]
    assert crossing_id < 0
    assert census.rasterize_recorded_decks(document)[DECK_FOOTPRINT_ROWS, DECK_FOOTPRINT_COLUMNS].all()
    with pytest.raises(AgentToolError, match=r"rises up to \d+ world units over the deck"):
        run_tool(tatooine_context, "offset_heights", {"polygon": DECK_EAST_END_POLYGON_WORLD, "delta": RAISE_WORLD,
                                                      "falloff": OFFSET_FALLOFF_WORLD})
    result: ToolResult = run_tool(tatooine_context, "remove_crossing", {"crossing_id": crossing_id})
    assert result.data["crossing"] == bridge_decks.LAND_BRIDGE_CROSSING
    np.testing.assert_array_equal(document.heights, heights_before)
    np.testing.assert_array_equal(document.layers, layers_before)
    assert not bridge_decks.find_recorded_crossings(document)


def test_ford_walk_lane_stays_under_the_climb_limit(tatooine_context: AgentContext,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """a ford replaces a bridge whose ramps keep under the climb limit, so its own walk lane, bed,
    pads and ramps from foot to foot, must too, though it climbs out of the water rather than down from a deck."""
    document: MapDocument = tatooine_context.document
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: DEEP_WATER_TABLE_WORLD)
    result: ToolResult = run_tool(tatooine_context, "place_bridge", ARGUMENTS)
    assert result.data["crossing"] == bridge_decks.FORD_CROSSING
    half_reach_world: float = result.data["deck_span"] * HALF_RATIO + BRIDGE_BEARING_OVERLAP_WORLD
    west_foot_world: float = CROSSING_MIDDLE_X_WORLD - half_reach_world - result.data["approach_lengths"][0]
    east_foot_world: float = CROSSING_MIDDLE_X_WORLD + half_reach_world + result.data["approach_lengths"][1]
    lane_columns: slice = slice(round(west_foot_world / shaping.CELL), round(east_foot_world / shaping.CELL) + 1)
    lane_slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)[DECK_CENTRE_ROW, lane_columns]
    assert lane_slopes_degrees.max() <= slope_map.threshold_degrees()

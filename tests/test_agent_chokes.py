"""Planned lane coverage and actionable cover diagnostics, distinct from engine obstruction claims."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gameplay_helpers import gameplay_map, provider_for, record
from tededit import placement_tools
from tededit.agent import AgentContext, bridge_decks, run_tool, tools_chokes
from tededit.document import MapDocument

SIDE_VERTICES = 101
LANE_ROWS_WORLD = (700.0, 1300.0)
BASE_POSITIONS_WORLD = ((200.0, 1000.0, 0.0), (1800.0, 1000.0, 0.0))
ROCK_TYPE = "Prop_EndrRock_Cluster_00"
GRASS_TYPE = "Prop_Groundcover_A"
DECAL_TYPE = "Prop_Rock_Decal"
RUINS_TYPE = "Prop_Ruins_C"
LANDFORM_TYPE = "Prop_Tatooine_Rockform00"
# Grass is credited by its measured height, never by its name: below MIN_VISUAL_COVER_HEIGHT_WORLD.
GRASS_HEIGHT_WORLD = 5.0
# a rock form reaching 183 from its pivot; past MAX_REPAIR_COVER_REACH_WORLD, never a named repair type.
LANDFORM_SIDE_WORLD = 260.0
# One planned lane along y 1000 through a band of open ground rows 45-55 (y 900-1100); everything else is closed.
NARROW_LANE_Y_WORLD = 1000.0
NARROW_OPEN_ROWS = slice(45, 56)
CLOSED_CODE = 0x100
# A small rock: its 20 x 20 model reaches about 14 world units from its pivot.
SMALL_ROCK_SIDE_WORLD = 20.0
SMALL_ROCK_HEIGHT_WORLD = 60.0
# Forest a deck beside the choke, 120-180 north of the lane, under where the left repair used to stand.
SIDE_DECK = bridge_decks.BridgeDeck(7, (1000.0, 1150.0), (1.0, 0.0), 200.0, 180.0, 60.0, 0.0)
# Desert the choke is the deck itself, 300 long along the lane.
LANE_DECK = bridge_decks.BridgeDeck(8, (1000.0, NARROW_LANE_Y_WORLD), (1.0, 0.0), 300.0, 280.0, 80.0, 0.0)


def _context() -> AgentContext:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", BASE_POSITIONS_WORLD[0]),
        record(2, "Team_01_Base_Position_Marker", BASE_POSITIONS_WORLD[1]),
    ], size=SIDE_VERTICES)
    return AgentContext(document, None, provider_for(document))


def _store_lanes(document: MapDocument) -> None:
    document._agent_layout_plan = SimpleNamespace(plan=SimpleNamespace(routes=tuple(
        SimpleNamespace(kind="lane", points=((200.0, y_world), (1800.0, y_world)))
        for y_world in LANE_ROWS_WORLD)))


def test_every_planned_lane_is_measured_for_each_unit_class() -> None:
    context: AgentContext = _context()
    _store_lanes(context.document)
    result = run_tool(context, "choke_report", {})
    lanes = result.data["lanes"]
    assert len(lanes) == 4
    assert {lane["lane_id"] for lane in lanes} == {"lane:0", "lane:1"}
    assert {lane["position_world_units"][1] for lane in lanes} == set(LANE_ROWS_WORLD)
    for lane in lanes:
        assert lane["source"] == "layout_plan" and lane["reachable"]
        assert lane["missing_cover_banks"] == ["left", "right"]
        assert {repair["bank"] for repair in lane["cover_repairs"]} == {"left", "right"}
    json.dumps(result.data, allow_nan=False)


def test_blocked_planned_lane_is_not_silently_replaced_by_shortest_lane() -> None:
    context: AgentContext = _context()
    _store_lanes(context.document)
    context.document.passability[29:42, 50] = 0x100
    lanes = run_tool(context, "choke_report", {}).data["lanes"]
    assert all(not lane["reachable"] and "planned_lane_blocked" in lane["design_flags"]
               for lane in lanes if lane["lane_id"] == "lane:0")
    assert all(lane["position_world_units"] is not None for lane in lanes)
    assert all(lane["reachable"] for lane in lanes if lane["lane_id"] == "lane:1")


def test_blocked_planned_endpoint_is_reported_with_coordinates() -> None:
    context: AgentContext = _context()
    _store_lanes(context.document)
    context.document.passability[29:42, 15] = 0x100
    lanes = run_tool(context, "choke_report", {}).data["lanes"]
    for lane in (row for row in lanes if row["lane_id"] == "lane:0"):
        assert not lane["reachable"]
        assert [300.0, 700.0] in lane["blocked_positions_world_units"]


def test_planned_lane_walks_around_a_prop_without_switching_to_another_lane() -> None:
    context: AgentContext = _context()
    _store_lanes(context.document)
    context.document.passability[35, 50] = 0x100
    lanes = run_tool(context, "choke_report", {}).data["lanes"]
    assert len(lanes) == 4
    assert all(lane["reachable"] for lane in lanes)
    assert all(abs(lane["position_world_units"][1] - LANE_ROWS_WORLD[int(lane["lane_id"][-1])]) <= 100.0
               for lane in lanes)


def test_visual_shipped_rocks_count_but_grass_and_flat_decals_do_not(monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", BASE_POSITIONS_WORLD[0]),
        record(2, "Team_01_Base_Position_Marker", BASE_POSITIONS_WORLD[1]),
        record(3, ROCK_TYPE, (1000.0, 1080.0, 0.0)),
        record(4, GRASS_TYPE, (1000.0, 920.0, 0.0)),
        record(5, DECAL_TYPE, (1000.0, 920.0, 0.0)),
    ], size=SIDE_VERTICES)
    provider = provider_for(document, names=(ROCK_TYPE, GRASS_TYPE, DECAL_TYPE))
    context: AgentContext = AgentContext(document, SimpleNamespace(data=None, catalogue=None), provider)
    def measure_extent(data: object, catalogue: object, name: str) -> placement_tools.ModelExtent:
        # The provider hands over type names in upper case.
        height_world: float = {DECAL_TYPE.upper(): 0.0, GRASS_TYPE.upper(): GRASS_HEIGHT_WORLD}.get(name, 60.0)
        return placement_tools.ModelExtent(100.0, 100.0, 0.0, 0.0, 60.0, height_world)
    monkeypatch.setattr(placement_tools, "measure_model_extent", measure_extent)
    lanes = run_tool(context, "choke_report", {}).data["lanes"]
    for lane in lanes:
        assert lane["cover_object_count"] == 1
        assert lane["physical_cover_object_count"] == 0
        assert lane["cover_objects"][0]["objectid"] == 3
        assert lane["cover_objects"][0]["evidence"] == "visual_model_only"
        assert lane["missing_cover_banks"] == ["right"]


def _narrow_lane_context(monkeypatch: pytest.MonkeyPatch, deck: bridge_decks.BridgeDeck,
                         rocks_world: tuple[tuple[float, float], ...]) -> AgentContext:
    rock_records: list[bytes] = [record(10 + index, ROCK_TYPE, (x_world, y_world, 0.0))
                                 for index, (x_world, y_world) in enumerate(rocks_world)]
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", BASE_POSITIONS_WORLD[0]),
        record(2, "Team_01_Base_Position_Marker", BASE_POSITIONS_WORLD[1]),
        *rock_records,
    ], size=SIDE_VERTICES)
    document.passability[:] = CLOSED_CODE
    document.passability[NARROW_OPEN_ROWS, :] = 1
    document._agent_layout_plan = SimpleNamespace(plan=SimpleNamespace(routes=(
        SimpleNamespace(kind="lane", points=((200.0, NARROW_LANE_Y_WORLD), (1800.0, NARROW_LANE_Y_WORLD))),)))
    provider = provider_for(document, names=(ROCK_TYPE,))
    context: AgentContext = AgentContext(document, SimpleNamespace(data=None, catalogue=None), provider)

    def measure_extent(data: object, catalogue: object, name: str) -> placement_tools.ModelExtent:
        return placement_tools.ModelExtent(SMALL_ROCK_SIDE_WORLD, SMALL_ROCK_SIDE_WORLD, 0.0, 0.0,
                                           SMALL_ROCK_HEIGHT_WORLD, SMALL_ROCK_HEIGHT_WORLD)
    monkeypatch.setattr(placement_tools, "measure_model_extent", measure_extent)
    monkeypatch.setattr(bridge_decks, "find_recorded_decks", lambda _document: [deck])
    return context


def test_cover_repair_is_off_the_deck(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = _narrow_lane_context(monkeypatch, SIDE_DECK, ())
    for lane in run_tool(context, "choke_report", {}).data["lanes"]:
        assert lane["position_world_units"] == [1000.0, NARROW_LANE_Y_WORLD]
        left = next(repair for repair in lane["cover_repairs"] if repair["bank"] == "left")
        assert bridge_decks.measure_deck_distance_world(SIDE_DECK, tuple(left["position_world_units"])) >= (
            tools_chokes.REPAIR_DECK_CLEARANCE_WORLD)


def test_cover_past_the_deck_counts_out_to_the_repair_point(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forest the rock placed past the deck stood beyond the old cover margin and was not counted."""
    probe: AgentContext = _narrow_lane_context(monkeypatch, SIDE_DECK, ())
    probe_lane = run_tool(probe, "choke_report", {}).data["lanes"][0]
    left_y_world: float = next(repair["position_world_units"][1] for repair in probe_lane["cover_repairs"]
                               if repair["bank"] == "left")
    old_reach_y_world: float = (NARROW_LANE_Y_WORLD + probe_lane["width_world_units"] * tools_chokes.HALF_RATIO
                                + tools_chokes.CHOKE_COVER_MARGIN_WORLD_UNITS)
    assert left_y_world > old_reach_y_world
    context: AgentContext = _narrow_lane_context(monkeypatch, SIDE_DECK, ((1000.0, left_y_world),))
    for lane in run_tool(context, "choke_report", {}).data["lanes"]:
        assert "left" not in lane["missing_cover_banks"]


def test_bridge_choke_counts_cover_at_deck_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    one_end: AgentContext = _narrow_lane_context(monkeypatch, LANE_DECK, ((840.0, 1090.0),))
    for lane in run_tool(one_end, "choke_report", {}).data["lanes"]:
        assert lane["missing_cover_banks"] == ["deck_end"]
        assert "choke_bank_without_cover" in lane["design_flags"]
        repair = lane["cover_repairs"][0]
        assert repair["bank"] == "deck_end"
        assert bridge_decks.measure_deck_distance_world(LANE_DECK, tuple(repair["position_world_units"])) >= (
            tools_chokes.REPAIR_DECK_CLEARANCE_WORLD)
    both_ends: AgentContext = _narrow_lane_context(monkeypatch, LANE_DECK, ((840.0, 1090.0), (1160.0, 910.0)))
    for lane in run_tool(both_ends, "choke_report", {}).data["lanes"]:
        assert lane["missing_cover_banks"] == []
        assert "choke_bank_without_cover" not in lane["design_flags"]
        assert lane["cover_repairs"] == []


def test_unlisted_ruins_count_and_repairs_name_bank_sized_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """ruins named no listed cover part and went uncredited, and the agent placed a rock form reaching 183 at a
    bare repair point, pinching a 120-wide choke to 20. Cover is credited by measured size; a repair names the
    map's bank-sized cover types, each at a point its reach off the lane."""
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", BASE_POSITIONS_WORLD[0]),
        record(2, "Team_01_Base_Position_Marker", BASE_POSITIONS_WORLD[1]),
        record(3, RUINS_TYPE, (1000.0, 1150.0, 0.0)),
        record(4, ROCK_TYPE, (1700.0, 300.0, 0.0)),
        record(5, LANDFORM_TYPE, (300.0, 300.0, 0.0)),
    ], size=SIDE_VERTICES)
    document.passability[:] = CLOSED_CODE
    document.passability[NARROW_OPEN_ROWS, :] = 1
    document._agent_layout_plan = SimpleNamespace(plan=SimpleNamespace(routes=(
        SimpleNamespace(kind="lane", points=((200.0, NARROW_LANE_Y_WORLD), (1800.0, NARROW_LANE_Y_WORLD))),)))
    provider = provider_for(document, names=(RUINS_TYPE, ROCK_TYPE, LANDFORM_TYPE))
    context: AgentContext = AgentContext(document, SimpleNamespace(data=None, catalogue=None), provider)
    sizes_world: dict[str, tuple[float, float, float]] = {
        RUINS_TYPE.upper(): (51.0, 66.0, 8.8),
        ROCK_TYPE.upper(): (SMALL_ROCK_SIDE_WORLD, SMALL_ROCK_SIDE_WORLD, SMALL_ROCK_HEIGHT_WORLD),
        LANDFORM_TYPE.upper(): (LANDFORM_SIDE_WORLD, LANDFORM_SIDE_WORLD, LANDFORM_SIDE_WORLD)}

    def measure_extent(data: object, catalogue: object, name: str) -> placement_tools.ModelExtent:
        side_x_world, side_y_world, height_world = sizes_world[name.upper()]
        return placement_tools.ModelExtent(side_x_world, side_y_world, 0.0, 0.0, height_world, height_world)
    monkeypatch.setattr(placement_tools, "measure_model_extent", measure_extent)
    monkeypatch.setattr(bridge_decks, "find_recorded_decks", lambda _document: [])
    for lane in run_tool(context, "choke_report", {}).data["lanes"]:
        assert [row["type"].upper() for row in lane["cover_objects"]] == [RUINS_TYPE.upper()]
        assert lane["missing_cover_banks"] == ["right"]
        (repair,) = lane["cover_repairs"]
        assert {row["type"].upper() for row in repair["types"]} == {RUINS_TYPE.upper(), ROCK_TYPE.upper()}
        lane_edge_world: float = lane["width_world_units"] * tools_chokes.HALF_RATIO
        for row in repair["types"]:
            offset_world: float = NARROW_LANE_Y_WORLD - row["position_world_units"][1]
            # reach_world_units is rounded to whole units.
            assert offset_world >= lane_edge_world + row["reach_world_units"] - 1

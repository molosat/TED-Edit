"""Team marker insets (marker_inset): the nearest allowed position toward the playable centre, each team's required
inset, the tolerance learned from the shipped cohort, and place_marker refusing on a walled reference (Hoth) but only
warning elsewhere."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tededit import headless, shaping
from tededit.agent.authoring import sites
from tededit.agent import base_backing, marker_inset, reference
from tededit.agent.registry import AgentContext, AgentToolError, run_tool
from tededit.agent.results import ToolResult
from tededit.document import MapDocument
from test_agent_sites import _context, stock_game as stock_game  # noqa: F401

BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((400.0, 400.0), (3960.0, 3960.0))
# 7 x 7 patches, played within BOUNDS, its Team markers 540 inside two edges.
HOTH_PATCHES = "7x7"
R57_TEAM_0_MARKER: sites.Point = (940.0, 960.0)
INSET_QUARTILE_PERCENTS: tuple[float, float] = (25.0, 75.0)
REQUIRED_INSET_WORLD = 900.0
# Past half the playable side: no point on the map stands this far in.
UNREACHABLE_INSET_WORLD = 2000.0
STEP_BACK_WORLD = 2.0
# Shipped Hoth's and Tatooine's Team marker insets, and the room Hoth Team_00's ring yard needs, as marker_inset
# measures them.
HOTH_TEAM_INSETS_WORLD: tuple[float, float] = (1085.0, 328.0)
HOTH_RING_ROOM_WORLD = 686.0
TATOOINE_TEAM_INSETS_WORLD: tuple[float, float] = (406.0, 430.0)
NEAR_EDGE_INSET_WORLD = 100.0


def test_the_nearest_allowed_position_lies_toward_the_centre_at_the_required_inset() -> None:
    allowed: sites.Point | None = marker_inset.find_nearest_allowed_position(BOUNDS, R57_TEAM_0_MARKER,
                                                                            REQUIRED_INSET_WORLD)
    assert allowed is not None
    assert marker_inset.measure_marker_inset_world(BOUNDS, allowed) >= REQUIRED_INSET_WORLD
    centre: sites.Point = ((BOUNDS[0][0] + BOUNDS[1][0]) / 2.0, (BOUNDS[0][1] + BOUNDS[1][1]) / 2.0)
    assert math.dist(allowed, centre) < math.dist(R57_TEAM_0_MARKER, centre)
    # A step back toward the marker falls short: it is the nearest allowed point on the line.
    back_ratio: float = STEP_BACK_WORLD / math.dist(allowed, R57_TEAM_0_MARKER)
    nearer: sites.Point = (allowed[0] + (R57_TEAM_0_MARKER[0] - allowed[0]) * back_ratio,
                           allowed[1] + (R57_TEAM_0_MARKER[1] - allowed[1]) * back_ratio)
    assert marker_inset.measure_marker_inset_world(BOUNDS, nearer) < REQUIRED_INSET_WORLD
    assert marker_inset.find_nearest_allowed_position(BOUNDS, R57_TEAM_0_MARKER, UNREACHABLE_INSET_WORLD) is None


def test_a_ring_team_requires_its_ring_room_and_the_learned_inset_less_the_tolerance() -> None:
    # A ring team whose learned inset is shorter than its ring room, beside a team that is not ringed.
    ringed: marker_inset.MarkerInsetProfile = marker_inset.MarkerInsetProfile(
        "ref", (HOTH_TEAM_INSETS_WORLD[1], HOTH_TEAM_INSETS_WORLD[1]), (HOTH_RING_ROOM_WORLD, None))
    assert ringed.has_ring_team
    assert ringed.read_required_inset_world(0) == HOTH_RING_ROOM_WORLD
    assert (ringed.read_required_inset_world(1)
            == HOTH_TEAM_INSETS_WORLD[1] - marker_inset.MARKER_INSET_TOLERANCE_WORLD)
    assert ringed.read_required_inset_world(2) == ringed.read_required_inset_world(0)
    open_yards: marker_inset.MarkerInsetProfile = marker_inset.MarkerInsetProfile("ref", TATOOINE_TEAM_INSETS_WORLD,
                                                                                  (None, None))
    assert not open_yards.has_ring_team
    assert (open_yards.read_required_inset_world(1)
            == TATOOINE_TEAM_INSETS_WORLD[1] - marker_inset.MARKER_INSET_TOLERANCE_WORLD)


def test_the_tolerance_is_the_shipped_cohort_s_robust_inset_spread(stock_game: headless.Game) -> None:  # noqa: F811
    stock: headless.Game = reference.stock_context(stock_game)
    insets_world: list[float] = []
    for found in reference.list_reference_maps(stock.data, kind="land"):
        document: MapDocument = MapDocument.from_bytes(stock.data.read(found.map), persist_cache=False)
        if (document.num_players() or 0) < reference.MIN_SKIRMISH_PLAYERS:
            continue
        measured: tuple[float, ...] | None = marker_inset.measure_team_marker_insets(
            document, headless.provider_for(document, stock))
        insets_world.extend(measured or ())
    lower_world: float
    upper_world: float
    lower_world, upper_world = np.percentile(insets_world, INSET_QUARTILE_PERCENTS)
    spread_world: float = (upper_world - lower_world) / base_backing.NORMAL_INTERQUARTILE_SD_RATIO
    # The tolerance is the spread rounded down to whole cells.
    assert 0.0 <= spread_world - marker_inset.MARKER_INSET_TOLERANCE_WORLD < shaping.CELL


def _hoth_context(stock_game: headless.Game, planet: str) -> AgentContext:  # noqa: F811
    document: MapDocument = MapDocument.new("land", patches=HOTH_PATCHES, persist_cache=False)
    document.set_playable_bounds(BOUNDS)
    document.set_field("map.planet_name", None, planet)
    return _context(document, stock_game)


def test_place_marker_refuses_a_hoth_ring_marker_short_of_its_inset(stock_game: headless.Game) -> None:  # noqa: F811
    context: AgentContext = _hoth_context(stock_game, "Hoth")
    with pytest.raises(AgentToolError, match="nearest allowed position toward the map centre is") as refused:
        run_tool(context, "place_marker", {"kind": "team", "player": 0, "position": list(R57_TEAM_0_MARKER)})
    assert not marker_inset.read_team_markers(context.document, context.provider)
    allowed: list[int] = [int(value) for value in
                          str(refused.value).split("is [")[1].split("]")[0].split(", ")]
    run_tool(context, "place_marker", {"kind": "team", "player": 0, "position": allowed})
    assert len(marker_inset.read_team_markers(context.document, context.provider)) == 1


def test_place_marker_only_warns_on_a_reference_without_walled_yards(stock_game: headless.Game) -> None:  # noqa: F811
    context: AgentContext = _hoth_context(stock_game, "Tatooine")
    near_edge: list[float] = [BOUNDS[0][0] + NEAR_EDGE_INSET_WORLD, (BOUNDS[0][1] + BOUNDS[1][1]) / 2.0]
    result: ToolResult = run_tool(context, "place_marker", {"kind": "team", "player": 0, "position": near_edge})
    assert len(result.data["warnings"]) == 1
    assert "nearest allowed position" in result.data["warnings"][0]

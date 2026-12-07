"""The Team reinforcement point gap: agent maps shipped with no Team_NN reinforcement point beside either base,
so in game each team started at unit cap 0/0 and could drop nothing it bought. Census completeness, Check map C5, the
agent blockers and build_base_site must each catch or fix it. The build_base_site cases need the stock game."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from editing_helpers import make_editable_map, retype_provider
from gameplay_helpers import gameplay_map, provider_for, record
from test_agent_blockers import add_index_types
from test_agent_compare_census import make_row
from test_agent_sites import BASE_0, BASE_1, PAD_SLOT, PLANET, site_context, stock_game  # noqa: F401

from tededit import gameplay, lint
from tededit.agent.authoring import sites
from tededit.agent import AgentContext, AgentToolError, ToolResult, blockers, census, reference, run_tool
from tededit.agent import team_reinforcement
from tededit.document import MapDocument

SHIPPED_TEAM_POINT_COUNT = 1
TEAM_KEYS: tuple[str, ...] = ("team:00", "team:01")
SIDE_VERTICES = 65
START_0 = "TEAM_00_BASE_POSITION_MARKER"
START_1 = "TEAM_01_BASE_POSITION_MARKER"
POINT_0 = "TEAM_00_REINFORCEMENT_POINT_PLUS2_CAP"
POINT_1 = "TEAM_01_REINFORCEMENT_POINT_PLUS2_CAP"
START_0_WORLD: list[float] = [300.0, 300.0]
START_1_WORLD: list[float] = [900.0, 900.0]
OPEN_POINT_OFFSET_WORLD = 150.0
# The point faces the field: within a quarter turn of the bearing to the other base.
MAX_FIELD_OFFSET_DEGREES = 90.0


def team_row(counts: tuple[int, ...]) -> census.CensusRow:
    teams: list[dict[str, Any]] = [asdict(reference.TeamLayout(key, (), 1.0, float(count), 0.0))
                                   for key, count in zip(TEAM_KEYS, counts)]
    return make_row(gameplay_layout={"capture_point_count": 0, "objects": [], "teams": teams})


def shipped_cohort() -> list[census.CensusRow]:
    return [team_row((SHIPPED_TEAM_POINT_COUNT, SHIPPED_TEAM_POINT_COUNT)) for _ in range(census.MIN_COMPARISON_MAPS)]


def test_census_requires_each_teams_own_reinforcement_point() -> None:
    """both teams without a point, yet gameplay_completeness.is_complete was true."""
    result: census.CensusComparison = census.compare_rows(team_row((0, 0)), shipped_cohort(), {})
    completeness: census.GameplayComparison = result["gameplay_completeness"]
    assert not completeness["is_complete"]
    requirements: dict[str, census.GameplayRequirement] = {item["category"]: item for item in completeness["requirements"]}
    for team in (0, 1):
        requirement: census.GameplayRequirement = requirements[f"team_{team:02d}_reinforcement_points"]
        assert requirement["missing_count"] == SHIPPED_TEAM_POINT_COUNT and not requirement["optional"]
        assert requirement["type_names"] == [f"Team_{team:02d}_Reinforcement_Point_Plus2_Cap"]
    far: set[str] = {departure["metric"] for departure in result["far_outside_iqr"]}
    assert {"gameplay_team_00_reinforcement_points", "gameplay_team_01_reinforcement_points"} <= far


def test_census_is_complete_once_each_team_has_its_point() -> None:
    assert census.compare_gameplay(team_row((1, 1)), shipped_cohort())["is_complete"]
    assert not census.compare_gameplay(team_row((1, 0)), shipped_cohort())["is_complete"]


def test_check_map_c5_warns_a_team_base_without_its_point() -> None:
    """The editor's Check panel: an editor-made map missing a point is warned too."""
    bases: list[bytes] = [record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
                          record(2, "Team_01_Base_Position_Marker", (500, 500, 0)),
                          record(3, "Team_00_Reinforcement_Point_Plus2_Cap", (200, 100, 0))]
    document: MapDocument = gameplay_map(bases, num_players=2)
    [finding] = lint.check_map(document, provider_for(document), rules=("C5",))
    assert finding.severity == "warning" and finding.objectids == (2,)
    assert finding.message.startswith("Team_01 has a base marker but no Team_01_Reinforcement_Point")
    assert finding.confidence == gameplay.WARNING_CONFIDENCE[gameplay.TEAM_REINFORCEMENT_CODE]


@pytest.fixture
def marker_context(tmp_path: Path) -> AgentContext:
    document: MapDocument = make_editable_map(tmp_path, np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=np.int16))
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    add_index_types(context, (START_0, START_1, POINT_0, POINT_1))
    return context


def place(context: AgentContext, type_name: str, point: list[float]) -> int:
    return run_tool(context, "place_objects", {"type": type_name, "positions": [point]}).data["ids"][0]


def test_check_map_and_save_report_a_team_base_without_its_point(marker_context: AgentContext) -> None:
    """Placing a base marker first is allowed (a map is built that way), but check_map lists the missing point as an
    error and saving refuses until each team has one."""
    place(marker_context, START_0, START_0_WORLD)
    start_1_id: int = place(marker_context, START_1, START_1_WORLD)
    place(marker_context, POINT_0, [START_0_WORLD[0] + OPEN_POINT_OFFSET_WORLD, START_0_WORLD[1]])
    result: ToolResult = run_tool(marker_context, "check_map", {})
    rows: list[dict[str, Any]] = [row for row in result.data["findings"] if row["rule"] == blockers.RULE_TEAM_WITHOUT_POINT]
    assert len(rows) == 1 and rows[0]["severity"] == "error" and rows[0]["objectids"] == [start_1_id]
    with pytest.raises(AgentToolError, match="Not saved: 1 defects would stop play in game.*Team_01 has a base marker"):
        blockers.refuse_saving_over_blockers(marker_context)
    place(marker_context, POINT_1, [START_1_WORLD[0] - OPEN_POINT_OFFSET_WORLD, START_1_WORLD[1]])
    blockers.refuse_saving_over_blockers(marker_context)


def test_base_site_places_the_missing_team_point_facing_the_field(site_context: AgentContext) -> None:  # noqa: F811
    """site_context gives team 0 a point by place_marker and team 1 none: build_base_site keeps the first and stands
    team 1's on open base-edge ground, and calling it again keeps that point."""
    document: MapDocument = site_context.document
    kept: ToolResult = run_tool(site_context, "build_base_site", {"team": 0, "pad_slot": PAD_SLOT, "planet": PLANET,
                                                                  "seed": 3})
    assert not kept.data["team_reinforcement_point"]["placed"]
    result: ToolResult = run_tool(site_context, "build_base_site", {"team": 1, "pad_slot": PAD_SLOT, "planet": PLANET,
                                                                    "seed": 4})
    point: dict[str, Any] = result.data["team_reinforcement_point"]
    assert point["placed"] and point["type"].casefold() == POINT_1.casefold() and point["warning"] is None
    [ring] = [ring for ring in sites.measure_team_drop_rings(document, site_context.provider) if ring.point_id == point["id"]]
    assert ring.team == 1 and not ring.is_crowded
    assert ring.free_share_ratio >= team_reinforcement.SHIPPED_MIN_TEAM_POINT_FREE_SHARE_RATIO
    field_bearing: float = sites.bearing_degrees(tuple(BASE_1), tuple(BASE_0))
    half_turn: float = team_reinforcement.HALF_TURN_DEGREES
    offset_degrees: float = abs((sites.bearing_degrees(tuple(BASE_1), ring.position) - field_bearing + half_turn)
                                % sites.FULL_TURN_DEGREES - half_turn)
    assert offset_degrees <= MAX_FIELD_OFFSET_DEGREES
    assert not [finding for finding in blockers.list_blocker_findings(site_context)
                if finding["rule"] == blockers.RULE_TEAM_WITHOUT_POINT]
    again: ToolResult = run_tool(site_context, "build_base_site", {"team": 1, "pad_slot": PAD_SLOT, "planet": PLANET,
                                                                   "seed": 5})
    assert again.data["team_reinforcement_point"]["id"] == point["id"]
    assert not again.data["team_reinforcement_point"]["placed"]

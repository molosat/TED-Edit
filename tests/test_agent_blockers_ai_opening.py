"""AI-opening blockers (three Team_01 spawn markers on a Steep knoll and a mineral pad under the Barracks;
the stock AI never left its base): spawn ground, blocked pads and each team's reach to a neutral point and a free
mineral pad, on synthetic maps (the edit guard, check_map, the save refusal and Check map C6); the shipped calibration
check needs TEDEDIT_GAME_ROOT."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from editing_helpers import make_editable_map, retype_provider, selected_record
from test_agent_blockers import SHIPPED_LAND_MAP_GLOB, add_index_types

from tededit import headless, kernel, lint, slope_rule
from tededit.agent import AgentContext, AgentToolError, ToolResult, ai_opening, blockers, run_tool
from tededit.document import MapDocument
from tededit.templates import TemplateChoice

SIDE_VERTICES = 65
BASE = "TEAM_00_BASE_POSITION_MARKER"
SPAWN = "TEAM_00_SPAWN_POINT_MARKER"
BARRACKS = "TEAM_00_BARRACKS"
NEUTRAL_POINT = "REINFORCEMENT_POINT"
MINERAL_PAD = "SKIRMISH_MINERAL_PROCESSOR_PAD"
BUILD_PAD = "SKIRMISH_BUILD_PAD"
TYPES: tuple[str, ...] = (BASE, SPAWN, BARRACKS, MINERAL_PAD)
# Classes the kernel marks team-assignable need templates that carry a team entry.
TEAM_ASSIGNABLE_TYPES: tuple[str, ...] = (NEUTRAL_POINT, BUILD_PAD)
# A Steep wall down column 40 (x 800) splits the map into a west field, holding the base, and an east one.
WALL_COLUMN = 40
EAST_WORLD: list[float] = [1000.0, 300.0]
BASE_WORLD: list[float] = [300.0, 300.0]
OPEN_SPAWNS_WORLD: tuple[list[float], ...] = ([400.0, 300.0], [300.0, 400.0])
NEUTRAL_POINT_WORLD: list[float] = [600.0, 300.0]
FREE_MINERAL_WORLD: list[float] = [600.0, 500.0]
# a Steep knoll (rows and columns 45-55 here) with a spawn marker on its top.
KNOLL_ROWS = slice(45, 56)
KNOLL_COLUMNS = slice(10, 21)
KNOLL_TOP_WORLD: list[float] = [300.0, 1000.0]
# a Clear pocket ringed by Steep.
POCKET_ROWS = slice(45, 56)
POCKET_COLUMNS = slice(25, 36)
POCKET_WORLD: list[float] = [600.0, 1000.0]
# the mineral pad 10 world units from the Barracks centre.
BARRACKS_WORLD: list[float] = [300.0, 700.0]
PAD_UNDER_BARRACKS_WORLD: list[float] = [300.0, 710.0]
# Check map C6: a Steep patch three vertices across, its centre 40 world units from Clear ground.
SMALL_KNOLL_ROWS = slice(19, 22)
SMALL_KNOLL_COLUMNS = slice(9, 12)
SMALL_KNOLL_TOP_WORLD: list[float] = [200.0, 400.0]


def build_passability(*, has_knolls: bool) -> np.ndarray:
    codes: np.ndarray = np.full((SIDE_VERTICES, SIDE_VERTICES), slope_rule.CLEAR, dtype=np.int64)
    codes[:, WALL_COLUMN] = slope_rule.STEEP
    if has_knolls:
        codes[KNOLL_ROWS, KNOLL_COLUMNS] = slope_rule.STEEP
        codes[POCKET_ROWS, POCKET_COLUMNS] = slope_rule.STEEP
        pocket_inside: tuple[slice, slice] = (slice(POCKET_ROWS.start + 1, POCKET_ROWS.stop - 1),
                                              slice(POCKET_COLUMNS.start + 1, POCKET_COLUMNS.stop - 1))
        codes[pocket_inside] = slope_rule.CLEAR
        codes[SMALL_KNOLL_ROWS, SMALL_KNOLL_COLUMNS] = slope_rule.STEEP
    return codes


def make_context(tmp_path: Path, *, has_knolls: bool) -> AgentContext:
    # make_editable_map writes the codes column by column, and the document reads them back as [row, column].
    document: MapDocument = make_editable_map(tmp_path, np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=np.int16),
                                              passability=build_passability(has_knolls=has_knolls).T)
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    add_index_types(context, TYPES)
    add_team_assignable_types(context, TEAM_ASSIGNABLE_TYPES)
    return context


def add_team_assignable_types(context: AgentContext, names: tuple[str, ...]) -> None:
    crc: Any = kernel.import_kernel_module("crc").eaw_crc32
    module: Any = kernel.import_kernel_module("ted_templates")
    templates: dict[str, Any] = dict(context.provider.index.templates)
    for name in names:
        templates[name] = module.Template(name, "land", module.normalize_record(
            selected_record(1, crc(name), (0, 0, 0), (0, 0, 0), 0)), True)
    context.provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)


@pytest.fixture
def knoll_context(tmp_path: Path) -> AgentContext:
    return make_context(tmp_path, has_knolls=True)


@pytest.fixture
def walled_context(tmp_path: Path) -> AgentContext:
    return make_context(tmp_path, has_knolls=False)


def place(context: AgentContext, type_name: str, point: list[float]) -> int:
    return run_tool(context, "place_objects", {"type": type_name, "positions": [point]}).data["ids"][0]


def place_unguarded(context: AgentContext, type_name: str, point: list[float]) -> int:
    """Places as the editor would, past the edit guard (a map made outside the agent tools)."""
    choice: TemplateChoice = next(choice for choice in context.provider.choices() if choice.name == type_name)
    return context.document.place_objects(context.provider, choice, [tuple(point)])[0]


def place_open_opening(context: AgentContext) -> list[int]:
    """The base, two spawn markers on open ground and a neutral point, all joined by Clear ground."""
    place_unguarded(context, BASE, BASE_WORLD)
    spawn_ids: list[int] = [place_unguarded(context, SPAWN, point) for point in OPEN_SPAWNS_WORLD]
    place_unguarded(context, NEUTRAL_POINT, NEUTRAL_POINT_WORLD)
    return spawn_ids


def list_rule_rows(context: AgentContext, rules: tuple[str, ...]) -> list[dict[str, Any]]:
    result: ToolResult = run_tool(context, "check_map", {})
    return [row for row in result.data["findings"] if row["rule"] in rules]


def test_check_map_and_save_report_the_r41_stranded_opening(knoll_context: AgentContext) -> None:
    """spawn markers on a Steep knoll and in a Clear pocket ringed by Steep, and a mineral pad under the
    Barracks, are errors that refuse saving; the open spawns and the free mineral pad are not."""
    place_open_opening(knoll_context)
    knoll_spawn_id: int = place_unguarded(knoll_context, SPAWN, KNOLL_TOP_WORLD)
    pocket_spawn_id: int = place_unguarded(knoll_context, SPAWN, POCKET_WORLD)
    place_unguarded(knoll_context, BARRACKS, BARRACKS_WORLD)
    covered_pad_id: int = place_unguarded(knoll_context, MINERAL_PAD, PAD_UNDER_BARRACKS_WORLD)
    place_unguarded(knoll_context, MINERAL_PAD, FREE_MINERAL_WORLD)
    rows: list[dict[str, Any]] = list_rule_rows(knoll_context, (blockers.RULE_SPAWN_OFF_GROUND,
                                                               blockers.RULE_PAD_BLOCKED, blockers.RULE_AI_OPENING))
    assert {(row["rule"], tuple(row["objectids"])) for row in rows} == {
        (blockers.RULE_SPAWN_OFF_GROUND, (knoll_spawn_id,)), (blockers.RULE_SPAWN_OFF_GROUND, (pocket_spawn_id,)),
        (blockers.RULE_PAD_BLOCKED, (covered_pad_id,))}
    assert all(row["severity"] == "error" for row in rows)
    messages: dict[int, str] = {row["objectids"][0]: row["message"] for row in rows}
    assert "stands on Steep ground (not Clear)" in messages[knoll_spawn_id]
    assert "not joined to its team's base marker" in messages[pocket_spawn_id]
    assert "lies under a Team_00 structure footprint" in messages[covered_pad_id]
    refusal: str = rf"Not saved: .*spawn marker {knoll_spawn_id} .*{MINERAL_PAD} {covered_pad_id}"
    with pytest.raises(AgentToolError, match=refusal):
        blockers.refuse_saving_over_blockers(knoll_context)


def test_moving_a_spawn_marker_onto_a_knoll_is_refused(knoll_context: AgentContext) -> None:
    """an edit_objects base move carried three spawn markers onto a Steep knoll."""
    place(knoll_context, BASE, BASE_WORLD)
    spawn_id: int = place(knoll_context, SPAWN, OPEN_SPAWNS_WORLD[0])
    with pytest.raises(AgentToolError, match="rolled back.*stands on Steep ground"):
        run_tool(knoll_context, "edit_objects", {"changes": [{"id": spawn_id, "move": KNOLL_TOP_WORLD}]})
    with pytest.raises(AgentToolError, match="rolled back.*not joined to its team's base marker"):
        run_tool(knoll_context, "edit_objects", {"changes": [{"id": spawn_id, "move": POCKET_WORLD}]})


def test_moving_a_structure_onto_a_pad_is_refused(knoll_context: AgentContext) -> None:
    """the same base move landed the Barracks on a mineral pad placed beside the base."""
    place(knoll_context, MINERAL_PAD, PAD_UNDER_BARRACKS_WORLD)
    barracks_id: int = place(knoll_context, BARRACKS, FREE_MINERAL_WORLD)
    with pytest.raises(AgentToolError, match="rolled back.*lies under a Team_00 structure footprint"):
        run_tool(knoll_context, "edit_objects", {"changes": [{"id": barracks_id, "move": BARRACKS_WORLD}]})


def test_pad_without_infantry_ground_is_refused(knoll_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="has no infantry-crossable ground within 60 world units"):
        place(knoll_context, BUILD_PAD, KNOLL_TOP_WORLD)


def test_markers_placed_before_their_base_and_points_are_not_refused(knoll_context: AgentContext) -> None:
    """A map is built in steps: a spawn marker before its base marker, a neutral point beyond a river before its
    bridge. The edit guard allows both; check_map and the save hold the finished map to them."""
    spawn_id: int = place(knoll_context, SPAWN, POCKET_WORLD)
    place(knoll_context, NEUTRAL_POINT, EAST_WORLD)
    rows: list[dict[str, Any]] = list_rule_rows(knoll_context, (blockers.RULE_SPAWN_OFF_GROUND,
                                                               blockers.RULE_AI_OPENING))
    assert {(row["rule"], tuple(row["objectids"])) for row in rows} == {
        (blockers.RULE_SPAWN_OFF_GROUND, (spawn_id,)), (blockers.RULE_AI_OPENING, (spawn_id,))}
    assert "not joined to any neutral reinforcement point" in rows[0]["message"] + rows[1]["message"]


def test_spawns_cut_from_every_free_mineral_pad_refuse_saving(walled_context: AgentContext) -> None:
    """The stock AI needs a refinery after its first neutral point: spawns that reach a point but no free mineral pad
    on foot stall it too."""
    spawn_ids: list[int] = place_open_opening(walled_context)
    place_unguarded(walled_context, MINERAL_PAD, EAST_WORLD)
    rows: list[dict[str, Any]] = list_rule_rows(walled_context, (blockers.RULE_AI_OPENING,))
    assert len(rows) == 1 and rows[0]["objectids"] == spawn_ids
    assert f"cannot reach a free {MINERAL_PAD} on foot" in rows[0]["message"]
    with pytest.raises(AgentToolError, match="Not saved: .*Team_00's spawn markers"):
        blockers.refuse_saving_over_blockers(walled_context)
    place_unguarded(walled_context, MINERAL_PAD, FREE_MINERAL_WORLD)
    assert list_rule_rows(walled_context, (blockers.RULE_AI_OPENING,)) == []


def test_check_map_c6_judges_a_spawn_marker_on_its_own_vertex(knoll_context: AgentContext) -> None:
    """The editor's Check panel: a spawn marker on Steep ground is unreachable even with Clear ground within the
    60-unit attachment that pads and capture points keep."""
    place_unguarded(knoll_context, BASE, BASE_WORLD)
    spawn_id: int = place_unguarded(knoll_context, SPAWN, SMALL_KNOLL_TOP_WORLD)
    findings: list[lint.Finding] = lint.check_map(knoll_context.document, knoll_context.provider, rules=("C6",))
    assert [(finding.objectids, finding.severity) for finding in findings] == [((spawn_id,), "warning")]
    assert findings[0].message.startswith(f"Team_00 spawn marker {spawn_id} stands on ground its squads cannot cross")


def test_shipped_land_maps_keep_their_opening_playable() -> None:
    """Every Team spawn marker of the 24 shipped land skirmish maps stands on Clear ground joined to its base and a
    neutral point, every contestable pad is free and has infantry ground beside it, and every team reaches a neutral
    point and a free mineral pad (2026-11-14); no rule, nor Check map C6, may flag them."""
    configured: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    root: Path | None = Path(configured) if configured else None
    if root is None or not (root / "Data").is_dir():
        pytest.skip("No game folder configured; set TEDEDIT_GAME_ROOT to check the shipped land maps")
    game: headless.Game = headless.load_game(root)
    paths: list[str] = game.data.list(SHIPPED_LAND_MAP_GLOB)
    if not paths:
        pytest.skip("Configured game folder contains no shipped land skirmish maps")
    flagged: list[str] = []
    for path in paths:
        document: MapDocument = MapDocument.from_bytes(game.data.read(path), persist_cache=False)
        if document.kind != "land":
            continue
        provider: Any = headless.provider_for(document, game)
        places: ai_opening.OpeningPlaces = ai_opening.read_opening_places(document, provider)
        blocked: tuple[ai_opening.BlockedPad, ...] = ai_opening.find_blocked_pads(document, provider, places)
        found: list[object] = [*ai_opening.find_stranded_spawns(document, places, require_neutral_point=True), *blocked,
                               *ai_opening.find_cut_openings(document, places, frozenset(pad.pad_id for pad in blocked))]
        found += [finding for finding in lint.check_map(document, provider, rules=("C6",))
                  if "spawn marker" in finding.message]
        flagged += [f"{path}: {item}" for item in found]
    assert flagged == []

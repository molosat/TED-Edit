"""generate_canyon keeps its suggested crossings and tributaries from sealing ground off from the bases (a review
item 4); synthetic flat maps in tmp_path, no game install."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_canyon_generator import SEED, main_points, make_context, make_parent

from tededit import paths, shaping
from tededit.agent.authoring import canyon_generator, canyon_measurements
from tededit.agent import AgentContext, tools_canyon
from tededit.agent.authoring.canyon_generator import CanyonResult, DrainageReach
from tededit.agent.authoring.canyon_measurements import CrossingSuggestion

# A Water channel runs down x 1560-1640 of the 3200-unit square; a Steep box east of it closes a pocket.
STEEP_CODE = 2
CHANNEL_COLUMNS = slice(78, 83)
POCKET_ROWS = slice(118, 143)
POCKET_COLUMNS = slice(83, 111)
BASES_WORLD = ((600.0, 1600.0), (2600.0, 1600.0))
OPEN_CROSSING_ROW_WORLD = 800.0
POCKET_CROSSING_ROW_WORLD = 2600.0
WEST_BANK_WORLD = 1500.0
EAST_BANK_WORLD = 1700.0
# A Steep box at x 2000-2600, y 200-800 (33.6 ha inside) whose west wall is tributary 1's cut.
BOX_ROWS = slice(10, 41)
BOX_COLUMNS = slice(100, 131)
SEALING_TRIBUTARY = 1
FAR_TRIBUTARY_X_WORLD = 400.0
FAR_TRIBUTARY_Y_RANGE_WORLD = (2800.0, 3100.0)
TRIBUTARY_WIDTH_WORLD = 40.0


def make_crossing(row_world: float) -> CrossingSuggestion:
    span_world: float = EAST_BANK_WORLD - WEST_BANK_WORLD
    return CrossingSuggestion((WEST_BANK_WORLD, row_world), (EAST_BANK_WORLD, row_world), (0.0, 0.0), span_world,
                              0.0, 0.0, 0.0)


def make_channel_with_pocket(tmp_path: Path) -> AgentContext:
    context: AgentContext = make_context(tmp_path)
    passability: np.ndarray = context.document.passability
    passability[:, CHANNEL_COLUMNS] = paths.WATER
    wall: np.ndarray = np.zeros(passability.shape, dtype=bool)
    wall[POCKET_ROWS, POCKET_COLUMNS] = True
    wall[POCKET_ROWS.start + 1:POCKET_ROWS.stop - 1, POCKET_COLUMNS.start:POCKET_COLUMNS.stop - 1] = False
    passability[wall] = STEEP_CODE
    return context


def test_canyon_crossing_banks_reach_a_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """the second suggestion's far ramp landed between the gorge and a tributary, reaching no base."""
    context: AgentContext = make_channel_with_pocket(tmp_path)
    monkeypatch.setattr(tools_canyon, "read_team_bases", lambda _context: np.asarray(BASES_WORLD))
    open_crossing: CrossingSuggestion = make_crossing(OPEN_CROSSING_ROW_WORLD)
    pocket_crossing: CrossingSuggestion = make_crossing(POCKET_CROSSING_ROW_WORLD)
    reached, warnings = tools_canyon._drop_cut_off_crossings(context, (open_crossing, pocket_crossing))
    assert reached == [open_crossing]
    assert len(warnings) == 1
    assert f"[{round(WEST_BANK_WORLD)}, {round(POCKET_CROSSING_ROW_WORLD)}]" in warnings[0]
    assert "reaches no team base" in warnings[0]


def make_tributary(x_world: float, y_range_world: tuple[float, float]) -> DrainageReach:
    along_world: np.ndarray = np.arange(*y_range_world, shaping.CELL) - y_range_world[0]
    points_world: np.ndarray = np.column_stack((np.full(len(along_world), x_world), along_world + y_range_world[0]))
    return DrainageReach(points_world, along_world, np.zeros(len(along_world)),
                         np.full(len(along_world), TRIBUTARY_WIDTH_WORLD), 0, 0)


def test_tributary_seals_no_pocket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """a tributary and the gorge closed a pocket off from both bases. Here tributary 1's cut is the west
    wall of a Steep box, tributary 0 runs far off; generate_canyon leaves out tributary 1, and tries it first."""
    context: AgentContext = make_context(tmp_path)
    monkeypatch.setattr(tools_canyon, "read_team_bases", lambda _context: np.asarray(BASES_WORLD))
    generated: CanyonResult = canyon_generator.generate_canyon(make_parent(), main_points(), "stepped_canyon", SEED,
                                                               tributary_count=0)
    box_walls: np.ndarray = np.zeros(context.document.heights.shape, dtype=bool)
    box_walls[BOX_ROWS, BOX_COLUMNS] = True
    box_walls[BOX_ROWS.start + 1:BOX_ROWS.stop - 1, BOX_COLUMNS.start + 1:BOX_COLUMNS.stop - 1] = False
    tributary_wall: np.ndarray = np.zeros_like(box_walls)
    tributary_wall[BOX_ROWS, BOX_COLUMNS.start] = True
    tributaries: tuple[DrainageReach, ...] = (
        make_tributary(FAR_TRIBUTARY_X_WORLD, FAR_TRIBUTARY_Y_RANGE_WORLD),
        make_tributary(BOX_COLUMNS.start * shaping.CELL, (BOX_ROWS.start * shaping.CELL, BOX_ROWS.stop * shaping.CELL)))
    tried: list[frozenset[int]] = []

    def cut_with_dropped(dropped: frozenset[int]) -> tools_canyon.CutCanyon:
        tried.append(dropped)
        walls: np.ndarray = box_walls & ~tributary_wall if SEALING_TRIBUTARY in dropped else box_walls
        passability: np.ndarray = context.document.passability.copy()
        passability[walls] = STEEP_CODE
        kept: list[int] = [number for number in (0, SEALING_TRIBUTARY) if number not in dropped]
        cut_ground: np.ndarray = np.zeros_like(tributary_wall) if SEALING_TRIBUTARY in dropped else tributary_wall
        result: CanyonResult = replace(generated, changed=cut_ground,
                                       reaches=(generated.reaches[0], *(tributaries[number] for number in kept)),
                                       tributary_numbers=tuple(kept))
        return tools_canyon.CutCanyon(result, None, None, context.document.heights, passability)

    cut, dropped, pockets = tools_canyon._drop_sealing_tributaries(context, cut_with_dropped)
    assert dropped == frozenset({SEALING_TRIBUTARY})
    assert tried == [frozenset(), frozenset({SEALING_TRIBUTARY})], "the tributary nearest the pocket is tried first"
    assert cut.result.tributary_numbers == (0,)
    assert not pockets


def test_sealed_pocket_is_found_off_the_cut() -> None:
    """Ground the cut parts from every hub is a pocket; the cut floor and ground no hub reached before are not."""
    crossable_before: np.ndarray = np.ones((40, 40), dtype=bool)
    crossable_before[30:, 30:] = False
    crossable_before[34:38, 34:38] = True
    # A floor two columns wide between two steep walls splits the square from top to bottom.
    cut: np.ndarray = np.zeros_like(crossable_before)
    cut[:, 19:23] = True
    crossable_after: np.ndarray = crossable_before.copy()
    crossable_after[:, 19] = crossable_after[:, 22] = False
    hubs: np.ndarray = np.zeros_like(crossable_before)
    hubs[5, 5] = True
    pockets: list[np.ndarray] = canyon_measurements.find_sealed_pockets(
        crossable_before, crossable_after, cut, hubs, 1)
    assert len(pockets) == 1
    assert pockets[0][10, 30]
    assert not pockets[0][36, 36], "ground no hub reached before the cut is not the cut's pocket"
    assert not np.any(pockets[0] & cut), "the cut floor is cut ground, not a pocket"

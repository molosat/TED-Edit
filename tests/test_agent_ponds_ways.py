"""sink_ponds against routes: a pond keeps every way the planner's climb grid holds between the bases
and the bridge ends, clears the dressing it covers but not markers or structures, and names the masks its missing
ponds were lost to. Synthetic grids drive the guards directly; the dressing test sinks ponds on a relief map."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from tededit import kernel, masking, shaping
from tededit.agent.authoring import layout_planner, relief_raster, water_profile
from tededit.agent import AgentContext, census, run_tool, tools_water
from tededit.agent.results import ToolResult
from tededit.document import MapDocument
from tededit.agent.authoring.water_profile import WaterProfile
from editing_helpers import selected_record
from test_agent_water import (ENDOR_WATER, FILLED_POND_COUNT, SEEDS, fill_pond, make_context, make_relief_context,
                              shipped_rows)

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

__all__ = ["shipped_rows"]  # a fixture this module's tests take by name

# Vertex grid of the synthetic tests (make_context's 10x10-patch map, so _plan_ponds reads the synthetic ground against
# a real document) and the climb grid it steps down to (layout_planner.COARSE_STEP_VERTICES).
VERTEX_SHAPE: tuple[int, int] = (311, 311)
STEP: int = layout_planner.COARSE_STEP_VERTICES
# Two open fields on the climb grid joined by one neck row, as a valley between massifs joins a base to a bridge.
LEFT_FIELD_COLS: slice = slice(5, 30)
RIGHT_FIELD_COLS: slice = slice(46, 71)
FIELD_ROWS: slice = slice(5, 45)
NECK_ROW: int = 25
NECK_COLS: slice = slice(30, 46)
# A base disc in the left field and a bridge-end disc in the right one, in climb-grid cells.
LEFT_TERMINAL_CELL: tuple[int, int] = (25, 15)
RIGHT_TERMINAL_CELL: tuple[int, int] = (25, 60)
TERMINAL_RADIUS_CELLS = 3
# A pond in the middle of the neck, and one in the far corner of the right field, in vertices.
NECK_POND_VERTEX: tuple[int, int] = (NECK_ROW * STEP, 38 * STEP)
FAR_POND_VERTEX: tuple[int, int] = (12 * STEP, 66 * STEP)
POND_HALF_SIDE_VERTICES = 1
# Trees stand this far apart over the whole map, so no ground lies POND_CLEARANCE_WORLD off a tree.
TREE_SPACING_WORLD = 120.0
TREE_TYPE = "TREE_ENDOR_TEST"
# A structure (not dressing, not team-assignable): it still holds its ground against ponds.
STRUCTURE_TYPE = "PROP_GENERATOR_TEST"
STRUCTURE_POSITION_WORLD: tuple[float, float] = (3100.0, 3100.0)


def _build_neck_ways(has_crossing_on_neck: bool) -> tools_water.TerminalWays:
    coarse_shape: tuple[int, int] = ((VERTEX_SHAPE[0] + STEP - 1) // STEP, (VERTEX_SHAPE[1] + STEP - 1) // STEP)
    passable: np.ndarray = np.zeros(coarse_shape, dtype=bool)
    passable[FIELD_ROWS, LEFT_FIELD_COLS] = True
    passable[FIELD_ROWS, RIGHT_FIELD_COLS] = True
    passable[NECK_ROW, NECK_COLS] = True
    crossing: np.ndarray = np.zeros(coarse_shape, dtype=bool)
    if has_crossing_on_neck:
        crossing[NECK_ROW, NECK_COLS] = True
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(coarse_shape)
    terminals: tuple[np.ndarray, ...] = tuple(
        np.hypot(rows - row, cols - col) <= TERMINAL_RADIUS_CELLS for row, col in (LEFT_TERMINAL_CELL,
                                                                                  RIGHT_TERMINAL_CELL))
    return tools_water.TerminalWays(passable, crossing, terminals)


def _build_open_ground(ways: tools_water.TerminalWays) -> tools_water.SiteGround:
    """Vertex ground open everywhere, as _is_severing reads a map whose River bed joins the banks."""
    everywhere: np.ndarray = np.ones(VERTEX_SHAPE, dtype=bool)
    empty: np.ndarray = np.zeros(VERTEX_SHAPE, dtype=bool)
    distances: np.ndarray = np.full(VERTEX_SHAPE, np.inf)
    return tools_water.SiteGround(everywhere, empty, distances, empty, everywhere, everywhere, distances,
                                  terminal_ways=ways)


def _build_square_pond(centre: tuple[int, int]) -> np.ndarray:
    pond: np.ndarray = np.zeros(VERTEX_SHAPE, dtype=bool)
    pond[centre[0] - POND_HALF_SIDE_VERTICES:centre[0] + POND_HALF_SIDE_VERTICES + 1,
         centre[1] - POND_HALF_SIDE_VERTICES:centre[1] + POND_HALF_SIDE_VERTICES + 1] = True
    return pond


def test_pond_keeps_base_to_bridge_way() -> None:
    ground: tools_water.SiteGround = _build_open_ground(_build_neck_ways(has_crossing_on_neck=False))
    access: tools_water.PondAccess = tools_water._build_pond_access(ground, ())
    assert access.joined_pairs == ((0, 1),)
    neck_pond: np.ndarray = _build_square_pond(NECK_POND_VERTEX)
    # The vertex ground stays in one piece (a River bed counts as ground there), so only the terminal check sees it.
    assert not tools_water._is_severing(ground, neck_pond, (), access)
    assert tools_water._is_cutting_terminal_way(ground, neck_pond, access)
    assert not tools_water._is_cutting_terminal_way(ground, _build_square_pond(FAR_POND_VERTEX), access)


def test_deck_cells_stay_passable_beside_a_pond() -> None:
    ground: tools_water.SiteGround = _build_open_ground(_build_neck_ways(has_crossing_on_neck=True))
    access: tools_water.PondAccess = tools_water._build_pond_access(ground, ())
    assert not tools_water._is_cutting_terminal_way(ground, _build_square_pond(NECK_POND_VERTEX), access)


def test_pond_shortfall_names_its_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every outline round the neck would part the terminals, so every requested pond is lost to terminal_ways."""
    ways: tools_water.TerminalWays = _build_neck_ways(has_crossing_on_neck=False)
    candidates: np.ndarray = np.zeros(VERTEX_SHAPE, dtype=bool)
    candidates[NECK_POND_VERTEX] = True
    ground: tools_water.SiteGround = replace(_build_open_ground(ways), candidates=candidates)
    monkeypatch.setattr(tools_water, "_find_site_ground", lambda *_arguments: ground)
    context: AgentContext = make_context("Endor")
    region: np.ndarray = np.ones(VERTEX_SHAPE, dtype=bool)
    profile: WaterProfile = replace(ENDOR_WATER, pond_area_hectares=(water_profile.MIN_WET_COMPONENT_HECTARES,
                                                                     water_profile.MIN_WET_COMPONENT_HECTARES))
    planning: tools_water.PondPlanning = tools_water._plan_ponds(
        context.document, profile, profile.pond_bed_share, len(SEEDS), 0.0, region, (), (),
        np.random.default_rng(SEEDS[0]), context.provider, 0.0)
    assert planning.plans == []
    assert planning.lost_by_mask == {tools_water.LOST_TO_TERMINAL_WAYS: len(SEEDS)}


def test_held_ground_loss_is_charged_to_its_mask() -> None:
    empty: np.ndarray = np.zeros(VERTEX_SHAPE, dtype=bool)
    everywhere: np.ndarray = ~empty
    near_marker_world: np.ndarray = np.zeros(VERTEX_SHAPE)
    far_world: np.ndarray = np.full(VERTEX_SHAPE, np.inf)
    ground: tools_water.SiteGround = tools_water.SiteGround(
        everywhere, empty, near_marker_world, empty, everywhere, everywhere, far_world,
        held_distances_world=((tools_water.LOST_TO_PLATES, far_world),
                              (tools_water.LOST_TO_OBJECTS, near_marker_world)))
    lost_to: str | None = tools_water._find_rejecting_mask(ground, _build_square_pond(FAR_POND_VERTEX), far_world)
    assert lost_to == tools_water.LOST_TO_OBJECTS


def _add_types(context: AgentContext, names: tuple[str, ...]) -> None:
    """Index templates for names, so place_objects can place them on a map without game data."""
    crc: Any = kernel.import_kernel_module("crc").eaw_crc32
    module: Any = kernel.import_kernel_module("ted_templates")
    index: Any = context.provider.index
    templates: dict[str, Any] = dict(index.templates) if index is not None else {}
    for name in names:
        record: Any = module.normalize_record(selected_record(1, crc(name), (0, 0, 0), (0, 0, 0), 0))
        templates[name] = module.Template(name, context.document.kind, record, False)
    context.provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)


def _plant_trees_everywhere(context: AgentContext) -> int:
    (min_x, min_y), (max_x, max_y) = context.document.playable_bounds()
    positions: list[list[float]] = [[float(x), float(y)] for x in np.arange(min_x, max_x, TREE_SPACING_WORLD)
                                    for y in np.arange(min_y, max_y, TREE_SPACING_WORLD)]
    return len(run_tool(context, "place_objects", {"type": TREE_TYPE, "positions": positions}).data["ids"])


def _count_type(context: AgentContext, name: str) -> int:
    return sum(context.provider.type_name(placed) == name for placed in context.document.objects)


def test_top_up_clears_dressing_not_markers(shipped_rows: list[census.CensusRow]) -> None:
    """after dressing every point lay within 100 world units of a tree and the top-up refused.
    Trees no longer hold ground; the ponds clear the ones they cover, listed so an undo restores them; a
    structure, held like markers and pads, still holds its ground."""
    context: AgentContext = make_relief_context("Endor", SEEDS[0])
    document: MapDocument = context.document
    run_tool(context, "sink_ponds", {"seed": SEEDS[0]})
    recorded: tuple[tools_water.RecordedPond, ...] = tools_water.read_recorded_ponds(document)
    for pond in sorted(recorded, key=lambda pond: pond.area_hectares, reverse=True)[:FILLED_POND_COUNT]:
        fill_pond(document, pond)
    _add_types(context, (TREE_TYPE, STRUCTURE_TYPE))
    tree_count: int = _plant_trees_everywhere(context)
    run_tool(context, "place_objects", {"type": STRUCTURE_TYPE, "positions": [list(STRUCTURE_POSITION_WORLD)]})
    result: ToolResult = run_tool(context, "sink_ponds", {"seed": SEEDS[1]})
    assert result.data["pond_count"] > 0, result.data
    cleared_ids: list[int] = result.data["cleared_dressing_ids"]
    assert cleared_ids
    assert _count_type(context, TREE_TYPE) == tree_count - len(cleared_ids)
    assert _count_type(context, STRUCTURE_TYPE) == 1
    new_ponds: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for pond in tools_water.read_recorded_ponds(document)[len(recorded):]:
        new_ponds |= masking.polygon_plane(pond.outline_world, document.heights.shape)
    structure_vertex: tuple[int, int] = (round(STRUCTURE_POSITION_WORLD[1] / shaping.CELL),
                                         round(STRUCTURE_POSITION_WORLD[0] / shaping.CELL))
    structure_distance_world: float = float(
        relief_raster.measure_distance_cells(new_ponds)[structure_vertex]) * shaping.CELL
    assert structure_distance_world >= tools_water.POND_CLEARANCE_WORLD
    assert document.undo()
    assert _count_type(context, TREE_TYPE) == tree_count

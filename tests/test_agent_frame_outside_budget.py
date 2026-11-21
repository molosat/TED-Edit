"""The check_map C1 budget: frame_map's fill counts, generate_woodland's outer margin and scatter_objects
outside the playable bounds share the planet reference's outside objects per length of playable edge. Synthetic maps;
the reference counts are remembered directly, so no game is read."""
from __future__ import annotations

import math

import numpy as np
import pytest

from test_agent_frame_borders import FRAME_SEED, FRAME_SIZE
from test_agent_frame_layout import shaped_land_context
from test_agent_objects import SCATTER_ARGUMENTS, object_context as object_context
from test_woodland_regions import SEED, woodland_context as woodland_context

from tededit import shaping
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool, tools_frame, tools_review
from tededit.document import MapDocument

REFERENCE_MAP = "DATA/ART/MAPS/_MP_LAND_TEST.TED"
REFERENCE_OBJECT_COUNT = 1000
REFERENCE_OUTSIDE_TYPES: tuple[tuple[str, int], ...] = (("PROP_CANOPY", 30), ("PROP_BUSH", 8), ("PROP_ROCK", 2),
                                                         ("PROP_LOG", 1))
FRAME_REFERENCE_OUTSIDE_COUNT = 41
# A woodland reference allowing far fewer outside trees than an unbudgeted outer margin plants.
WOODLAND_REFERENCE_OUTSIDE_COUNT = 12
WOODLAND_BOUNDS_WORLD = ((300.0, 300.0), (1700.0, 1700.0))
SCATTER_BOUNDS_WORLD = ((200.0, 200.0), (440.0, 440.0))
SCATTER_REFERENCE_OUTSIDE_COUNT = 1
DENSE_SCATTER_PER_HECTARE = 400.0
DENSE_SCATTER_SPACING_WORLD = 5.0
# allot_fill_counts: three stretches wanting 30 objects together against 12 left.
STRETCH_LENGTHS_WORLD = [1000.0, 1500.0, 500.0]
STRETCH_DENSITY_PER_WORLD = 0.01
STRETCH_BUDGET_LIMIT = 20
STRETCH_ALREADY_OUTSIDE = 8


def remember_reference(document: MapDocument, outside_count: int) -> None:
    """A reference whose playable edge is as long as this map's, so the C1 limit is its own outside count."""
    state: tools_review.ReviewState = tools_review.ensure_review_state(document)
    state.has_read_reference_checks = True
    state.reference_checks = tools_review.ReferenceCheckCounts(
        REFERENCE_MAP, REFERENCE_OBJECT_COUNT, {tools_review.OUTSIDE_BOUNDS_RULE: outside_count},
        tools_review.measure_playable_perimeter_world(document), REFERENCE_OUTSIDE_TYPES)


def count_outside(document: MapDocument, object_ids: list[int]) -> int:
    return sum(not tools_review.is_inside_playable(document, *document.object(object_id).position[:2])
               for object_id in object_ids)


def test_frame_fill_counts_fit_outside_budget() -> None:
    context: AgentContext = shaped_land_context(FRAME_SIZE)
    remember_reference(context.document, FRAME_REFERENCE_OUTSIDE_COUNT)
    result: ToolResult = run_tool(context, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED))
    stretches: list[tools_frame.UncoveredStretch] = result.data["uncovered_stretches"]
    budget: dict[str, int] = result.data["outside_bounds_budget"]
    assert stretches and budget["limit"] == FRAME_REFERENCE_OUTSIDE_COUNT
    assert budget["frame_fill_count"] == sum(stretch["fill_count"] for stretch in stretches) <= budget["limit"]
    assert budget["left_after_fills"] == budget["limit"] - budget["outside_now"] - budget["frame_fill_count"] >= 0
    density_per_world: float = (FRAME_REFERENCE_OUTSIDE_COUNT
                                / tools_review.measure_playable_perimeter_world(context.document))
    for stretch in stretches:
        assert stretch["fill_count"] == math.floor(density_per_world * stretch["length_world_units"])
        assert stretch["fill_types"] == [name for name, _ in REFERENCE_OUTSIDE_TYPES[:tools_frame.FILL_TYPE_COUNT]]
        assert f"at most {stretch['fill_count']} objects" in stretch["suggested_fill"]


def test_fill_counts_scale_down_to_the_budget_left() -> None:
    budget: tools_review.OutsideBoundsBudget = tools_review.OutsideBoundsBudget(
        STRETCH_BUDGET_LIMIT, STRETCH_ALREADY_OUTSIDE, STRETCH_DENSITY_PER_WORLD, REFERENCE_OUTSIDE_TYPES)
    counts: list[int | None] = tools_frame.allot_fill_counts(STRETCH_LENGTHS_WORLD, budget)
    assert sum(counts) <= budget.left_count
    # Scaled by one ratio, the longest stretch keeps the largest share.
    assert counts.index(max(counts)) == STRETCH_LENGTHS_WORLD.index(max(STRETCH_LENGTHS_WORLD))
    assert tools_frame.allot_fill_counts(STRETCH_LENGTHS_WORLD, None) == [None] * len(STRETCH_LENGTHS_WORLD)


def test_woodland_margin_shares_outside_budget(woodland_context: AgentContext,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = woodland_context.document
    monkeypatch.setattr(document, "playable_bounds", lambda: WOODLAND_BOUNDS_WORLD)
    unbudgeted: ToolResult = run_tool(woodland_context, "generate_woodland", {"seed": SEED})
    assert unbudgeted.data["outside_bounds_budget"] is None
    unbudgeted_outside: int = count_outside(document, unbudgeted.data["ids"])
    assert unbudgeted_outside > WOODLAND_REFERENCE_OUTSIDE_COUNT
    document.undo()
    remember_reference(document, WOODLAND_REFERENCE_OUTSIDE_COUNT)
    result: ToolResult = run_tool(woodland_context, "generate_woodland", {"seed": SEED})
    report: dict[str, int] = result.data["outside_bounds_budget"]
    reserve: int = tools_frame.count_frame_fill_reserve(
        document, woodland_context.provider, tools_review.read_outside_bounds_budget(document))
    assert report["frame_fill_reserve"] == reserve
    assert report["outer_margin_count"] == count_outside(document, result.data["ids"]) <= report["outer_margin_limit"]
    assert report["outer_margin_limit"] == max(report["limit"] - report["outside_before"] - reserve, 0)
    assert report["outer_margin_dropped"] == unbudgeted_outside - report["outer_margin_count"]
    assert report["left_after_margin"] >= reserve


def test_scatter_refuses_past_outside_budget(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = object_context.document
    monkeypatch.setattr(document, "playable_bounds", lambda: SCATTER_BOUNDS_WORLD)
    remember_reference(document, SCATTER_REFERENCE_OUTSIDE_COUNT)
    budget: tools_review.OutsideBoundsBudget | None = tools_review.read_outside_bounds_budget(document)
    assert budget is not None
    extent_x_world: float = (document.heights.shape[1] - 1) * shaping.CELL
    extent_y_world: float = (document.heights.shape[0] - 1) * shaping.CELL
    whole_map: list[list[float]] = [[0.0, 0.0], [extent_x_world, 0.0], [extent_x_world, extent_y_world],
                                    [0.0, extent_y_world]]
    object_count: int = len(document.objects)
    with pytest.raises(AgentToolError, match=f"over the {budget.left_count} the check_map C1 budget has left"):
        run_tool(object_context, "scatter_objects", {
            **SCATTER_ARGUMENTS, "polygon": whole_map, "density_per_hectare": DENSE_SCATTER_PER_HECTARE,
            "min_spacing": DENSE_SCATTER_SPACING_WORLD, "allow_outside_playable": True})
    assert len(document.objects) == object_count
    inside_only: ToolResult = run_tool(object_context, "scatter_objects", {
        **SCATTER_ARGUMENTS, "density_per_hectare": DENSE_SCATTER_PER_HECTARE,
        "min_spacing": DENSE_SCATTER_SPACING_WORLD})
    assert inside_only.data["count"] > 0 and count_outside(document, inside_only.data["ids"]) == 0

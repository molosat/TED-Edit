"""W8 overview numbers: per-team plate facts and the edge-overhang count under compare_views' whole-area pair.
Synthetic maps; find_regular_shapes is faked where only its counts matter."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tededit.agent.authoring import paint_profile, sites
from tededit.agent import AgentContext, census, regularity, run_tool, tools_render, views
from test_agent_sites import stock_game as stock_game
from test_agent_sites_city import TEST_SEED, contrast_context as contrast_context

DIRT_SLOT = 2
OVERHANG_FINDING: regularity.Finding = {"kind": views.EDGE_OVERHANG_FINDING_KIND, "layer": "objects",
    "location": {"bounding_box_world_units": [[0.0, 0.0], [60.0, 60.0]]}, "size": {}, "hint": "Move it inward",
    "object_ids": [7, 9]}


def test_overview_reports_plate_facts_and_edge_overhangs(contrast_context: AgentContext,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    run_tool(contrast_context, "build_base_site", {"team": 0, "pad_slot": DIRT_SLOT, "planet": "Tatooine",
                                                   "dressing_count": 0, "seed": TEST_SEED})
    monkeypatch.setattr(regularity, "find_regular_shapes", lambda *_, **__: {
        "findings": [OVERHANG_FINDING], "metrics": {"straight_band_slope_count": 0}})
    # Without a context there is no model-extent lookup, so overhangs are unmeasured rather than zero.
    unmeasured: views.OverviewMetrics = views.measure_overview(contrast_context.document, None)
    assert unmeasured.edge_overhang_count is None
    monkeypatch.setattr(views, "find_model_extent_lookup", lambda *_: lambda *__: None)
    metrics: views.OverviewMetrics = views.measure_overview(contrast_context.document, None, contrast_context)
    assert metrics.edge_overhang_count == len(OVERHANG_FINDING["object_ids"])
    assert [(plate.team_key, plate.pad_texture) for plate in metrics.base_plates] == [("team:00", "W_Dirt00")]
    strip: str = tools_render.describe_base_plates(metrics.base_plates)
    assert strip.startswith("team:00 W_Dirt00 (fits family, straight ")
    assert views.measure_overview(contrast_context.document).base_plates == ()


def test_plate_strip_names_pavement_and_square_plates() -> None:
    plate: sites.BasePlateFacts = sites.BasePlateFacts("team:01", "W_Concrete00", "arid", True,
                                                       sites.PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO)
    assert tools_render.describe_base_plates((plate,)) == (
        f"team:01 W_Concrete00 (pavement on arid planet, straight {sites.PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO:.2f} square)")
    assert tools_render.describe_base_plates(()) == "none measured"


def test_overview_rock_slots_follow_the_rock_carrier_role(contrast_context: AgentContext,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """Rock share counts the slots the paint layer reads as rock carriers, as census rock_texture_share does, not
    rock-named slots; by name only without game data."""
    names: tuple[str, ...] = tuple(contrast_context.document.layer_names)
    carriers: tuple[tuple[str, str], ...] = ((names[0], paint_profile.CARRIER_ROCK),
                                             (names[2], paint_profile.CARRIER_TRAIL))
    monkeypatch.setattr(census, "measure_paint_layer", lambda *_: SimpleNamespace(slot_carriers=carriers))
    assert views.find_rock_slots(contrast_context.document, contrast_context) == [0]
    assert views.find_rock_slots(contrast_context.document, None) == []

"""W8 review honesty: base rows checked against plate facts, finding kinds that name a defect, and the
stop rule's fix-tool requirement. Background sessions only; nothing is saved."""
from __future__ import annotations

import pytest

from tededit.agent.authoring import sites
from tededit.agent import AgentToolError, regularity, tools_review
from tededit.agent.background import BackgroundSession
from tededit.agent.registry import TOOLS
from test_agent_review import LOW_SCORE, review_rows, session as session

PAVEMENT_FACTS = sites.BasePlateFacts("team:01", "W_Concrete00", "arid", True, 0.2)
SQUARE_FACTS = sites.BasePlateFacts("team:01", "W_Dirt00", "arid", False, 0.73)
HONEST_FACTS = sites.BasePlateFacts("team:01", "W_Dirt00", "arid", False, 0.2)
SCULPT_CENTRE_WORLD = [300.0, 300.0]
SCULPT_RADIUS_WORLD = 120.0
SCULPT_STRENGTH_WORLD = 10.0
RECTANGLE_FINDING: regularity.Finding = {"kind": "rectangular_patch", "layer": "textures",
    "location": {"bounding_box_world_units": [[556.0, 1329.0], [1318.0, 2330.0]]}, "size": {}, "hint": "Rebuild the base"}


def test_every_defect_names_registered_fix_tools() -> None:
    assert set(tools_review.REVIEW_DEFECT_FIX_TOOLS) == set(tools_review.REVIEW_DEFECTS) - {"none"}
    assert all(name in TOOLS for tools in tools_review.REVIEW_DEFECT_FIX_TOOLS.values() for name in tools)


@pytest.mark.parametrize(("facts", "defect"), [(PAVEMENT_FACTS, "foreign pavement"), (SQUARE_FACTS, "square base plate")])
def test_base_rows_cannot_pass_a_measured_plate_defect(
    session: BackgroundSession, monkeypatch: pytest.MonkeyPatch, facts: sites.BasePlateFacts, defect: str,
) -> None:
    monkeypatch.setattr(sites, "measure_base_plate_facts", lambda *_: (facts,))
    with pytest.raises(AgentToolError, match=f"base 1 cannot score 4 or 5.*Record the defect: {defect}"):
        session.call("record_review", {"rows": review_rows()})
    assert session.call("record_review", {"rows": review_rows(LOW_SCORE, defect)}).data["rows"][0]["worst_defect"] == defect


def test_honest_plate_passes_base_rows(session: BackgroundSession, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sites, "measure_base_plate_facts", lambda *_: (HONEST_FACTS,))
    session.call("record_review", {"rows": review_rows()})


def test_overview_refusal_names_the_defect_of_a_rectangular_patch(
    session: BackgroundSession, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(regularity, "find_regular_shapes", lambda *_, **__: {"findings": [RECTANGLE_FINDING]})
    rows: list[dict[str, object]] = review_rows()
    rows[0]["view_label"] = "whole playable area (top)"
    with pytest.raises(AgentToolError, match="rectangular_patch.*Record the defect: square base plate"):
        session.call("record_review", {"rows": rows})


def test_repeated_defect_needs_an_edit_with_a_fixing_tool(session: BackgroundSession) -> None:
    session.call("record_review", {"rows": review_rows(LOW_SCORE, "busy relief")})
    session.call("offset_heights", {"delta": 5.0})
    session.call("offset_heights", {"delta": 5.0})
    with pytest.raises(AgentToolError, match=r"last edits \(Offset heights x2\) do not address busy relief; fix it with shape_reference_relief, smooth_relief"):
        session.call("record_review", {"rows": review_rows(LOW_SCORE, "busy relief")})
    session.call("sculpt", {"op": "raise", "centre": SCULPT_CENTRE_WORLD, "radius": SCULPT_RADIUS_WORLD,
                            "strength": SCULPT_STRENGTH_WORLD})
    with pytest.raises(AgentToolError, match="do not address busy relief"):
        session.call("record_review", {"rows": review_rows(LOW_SCORE, "busy relief")})
    session.call("smooth_relief", {})
    session.call("record_review", {"rows": review_rows(LOW_SCORE, "busy relief")})
